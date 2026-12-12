//! Loop lifecycle over a [`StateMetaStore`]: set/pause/resume/clear,
//! CAS tick claim (`fire_tick` / `complete_tick` / `abandon_tick`),
//! and session migration.
//!
//! Ports `LoopManager` in `hermes_cli/loops.py` as a stateless facade
//! (fresh read per operation; the raw row is the CAS token, where
//! Python caches `_state`/`_raw` in the manager). Tick completion
//! order matches Python exactly: LOOP_COMPLETE marker → `--until`
//! judge → `--times` cap → `max_ticks` pause → reschedule. The judge
//! is an injected closure (fail-open on error), never an LLM call
//! from this crate.

use hermes_session_rules::sha256_hex;
use serde_json::{Map, Value};

use crate::error::{GoalsError, Result};
use crate::judge::JudgeVerdict;
use crate::loop_state::{LoopMode, LoopState, LoopStatus, format_interval};
use crate::runner::JudgeFn;
use crate::store::{StateMetaStore, loop_key};

/// Floor for fixed intervals (Python `DEFAULT_MIN_INTERVAL_SECONDS`);
/// Claude Code parity, config `loops.min_interval_seconds` clamped ≥5.
pub const DEFAULT_MIN_INTERVAL_SECONDS: i64 = 30;
/// Backstop tick budget (Python `DEFAULT_MAX_TICKS`); 0 = unlimited.
pub const DEFAULT_MAX_TICKS: i64 = 100;
/// Self-paced start delay (Python floor).
pub const DEFAULT_SELF_PACED_FLOOR_SECONDS: i64 = 60;
/// Self-paced delay ceiling (Python 15 minutes).
pub const DEFAULT_SELF_PACED_CEILING_SECONDS: i64 = 15 * 60;

/// Completion sentinel (Python `LOOP_COMPLETE_MARKER`).
pub const LOOP_COMPLETE_MARKER: &str = "LOOP_COMPLETE";

/// Tunables mirroring `loops.*` config keys, with Python defaults and
/// clamps applied at construction.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopSettings {
    pub min_interval_seconds: i64,
    pub default_max_ticks: i64,
    pub self_paced_floor_seconds: i64,
    pub self_paced_ceiling_seconds: i64,
}

impl Default for LoopSettings {
    fn default() -> Self {
        Self {
            min_interval_seconds: DEFAULT_MIN_INTERVAL_SECONDS,
            default_max_ticks: DEFAULT_MAX_TICKS,
            self_paced_floor_seconds: DEFAULT_SELF_PACED_FLOOR_SECONDS,
            self_paced_ceiling_seconds: DEFAULT_SELF_PACED_CEILING_SECONDS,
        }
    }
}

impl LoopSettings {
    /// Clamp like Python `_config_int`: min_interval ≥5, floor ≥10,
    /// ceiling ≥ floor, max_ticks ≥0.
    pub fn clamped(mut self) -> Self {
        self.min_interval_seconds = self.min_interval_seconds.max(5);
        self.default_max_ticks = self.default_max_ticks.max(0);
        self.self_paced_floor_seconds = self.self_paced_floor_seconds.max(10);
        self.self_paced_ceiling_seconds = self
            .self_paced_ceiling_seconds
            .max(self.self_paced_floor_seconds);
        self
    }
}

/// How a loop becomes due.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoopCadence {
    /// Fixed wall-clock interval (seconds, clamped to the floor).
    IntervalSeconds(f64),
    /// Agent-paced: delay doubles on unchanged replies (Python
    /// self-paced mode).
    SelfPaced,
    /// Wave 4 runner cadence: due after every N observed turns.
    EveryNTurns(i64),
}

/// Definition passed to [`LoopStore::set_loop`].
#[derive(Debug, Clone)]
pub struct LoopDefinition {
    pub prompt: String,
    pub cadence: LoopCadence,
    /// User run cap; 0 = unset.
    pub times: i64,
    /// Judge stop-condition text; empty = unset.
    pub until: String,
    /// Drop the `max_ticks` backstop (Python `--forever`).
    pub forever: bool,
    /// Hold the first run one interval (Python `--later`;
    /// time cadences only — documented no-op for `EveryNTurns`).
    pub later: bool,
    pub route: Map<String, Value>,
}

impl LoopDefinition {
    pub fn new(prompt: impl Into<String>, cadence: LoopCadence) -> Self {
        Self {
            prompt: prompt.into(),
            cadence,
            times: 0,
            until: String::new(),
            forever: false,
            later: false,
            route: Map::new(),
        }
    }
}

/// Why a tick completed terminally (mirrors Python complete order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompleteStop {
    LoopComplete,
    UntilDone,
    UntilBlocked,
    TimesReached,
    MaxTicksPaused,
}

/// Result of [`LoopStore::complete_tick`].
#[derive(Debug, Clone, PartialEq)]
pub struct CompleteOutcome {
    pub status: Option<LoopStatus>,
    pub stopped: bool,
    pub reason: String,
    pub message: String,
    /// The row changed under the claim; nothing was written.
    pub claim_lost: bool,
    pub stop: Option<CompleteStop>,
}

impl CompleteOutcome {
    fn no_tick(status: Option<LoopStatus>) -> Self {
        Self {
            status,
            stopped: false,
            reason: "no tick in flight".into(),
            message: String::new(),
            claim_lost: false,
            stop: None,
        }
    }

    fn claim_lost(status: Option<LoopStatus>) -> Self {
        Self {
            status,
            stopped: false,
            reason: "tick claim lost".into(),
            message: String::new(),
            claim_lost: true,
            stop: None,
        }
    }
}

/// Fresh tick claim token (uuid4 hex, Python `uuid.uuid4().hex`).
pub fn new_claim_token() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

/// True when the reply ends with the LOOP_COMPLETE marker on its own
/// line (case-insensitive, optional trailing `.`/`!`), per Python
/// `_LOOP_COMPLETE_RE`.
pub fn response_signals_complete(response: &str) -> bool {
    if response.is_empty() {
        return false;
    }
    response.lines().any(|line| {
        let mut t = line.trim();
        if let Some(stripped) = t.strip_suffix('.').or_else(|| t.strip_suffix('!')) {
            t = stripped.trim_end();
        }
        t.eq_ignore_ascii_case(LOOP_COMPLETE_MARKER)
    })
}

const DURATION_UNITS: [&str; 14] = [
    "s", "sec", "secs", "second", "seconds", "m", "min", "mins", "minute", "minutes", "h", "hr",
    "hrs", "hour",
];

/// Token with surrounding punctuation stripped, for classification
/// (`"seconds,"` classifies as the unit `seconds`).
fn class_token(token: &str) -> &str {
    token.trim_matches(|c: char| !c.is_ascii_alphanumeric())
}

fn is_unit_word(token: &str) -> bool {
    DURATION_UNITS.contains(&class_token(token))
}

fn is_number_token(token: &str) -> bool {
    let t = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
    if t.is_empty() {
        return false;
    }
    let mut dots = 0;
    for c in t.chars() {
        if c == '.' {
            dots += 1;
        } else if !c.is_ascii_digit() {
            return false;
        }
    }
    dots <= 1 && t.chars().any(|c| c.is_ascii_digit())
}

/// Split a token into (number prefix, unit suffix) for combined
/// duration spellings like `90s`, `1.5h`, `10min`.
fn duration_suffix(token: &str) -> bool {
    let t = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
    let num_len = t
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(t.len());
    if num_len == 0 || num_len == t.len() {
        return false;
    }
    let (num, unit) = t.split_at(num_len);
    is_number_token(num) && is_unit_word(unit)
}

fn is_clock_token(token: &str) -> bool {
    let t = token.trim_matches(|c: char| !c.is_ascii_digit() && c != ':');
    let parts: Vec<&str> = t.split(':').collect();
    (parts.len() == 2 || parts.len() == 3)
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
        && parts[0].len() <= 2
        && parts[1..].iter().all(|p| p.len() == 2)
}

fn is_date_token(token: &str) -> bool {
    let t = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '-');
    let b = t.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

/// Digest for self-paced change detection (Python `_digest_response`):
/// lowercase, whitespace-normalized, clock/date/duration tokens
/// stripped, SHA-256 hex. Hand-rolled token scrub approximating the
/// Python regexes; vectors are pinned in tests.
pub fn digest_response(response: &str) -> String {
    let lower = response.to_ascii_lowercase();
    let tokens: Vec<&str> = lower.split_whitespace().collect();
    let mut kept: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let t = tokens[i];
        if is_clock_token(t) || is_date_token(t) {
            i += 1;
            continue;
        }
        if is_number_token(t) && i + 1 < tokens.len() && is_unit_word(tokens[i + 1]) {
            i += 2;
            continue;
        }
        if duration_suffix(t) {
            i += 1;
            continue;
        }
        kept.push(t);
        i += 1;
    }
    sha256_hex(kept.join(" ").as_bytes())
}

/// Wakeup prompt templates (verbatim from `hermes_cli/loops.py`).
const WAKEUP_PROMPT_TEMPLATE: &str = "[/loop wakeup #{tick}{cadence}]\nRecurring task: {prompt}\n\nThis is an automatic wakeup from the /loop the user set. Perform the task now against the CURRENT state (re-check files, processes, or services fresh — do not assume anything from earlier iterations still holds). Report concisely what you found or did this iteration.\nIf the task is now complete, no longer applicable, or the thing you were watching has finished, say so and end your reply with LOOP_COMPLETE on its own line — that stops the loop.";

const WAKEUP_PROMPT_WITH_UNTIL_TEMPLATE: &str = "[/loop wakeup #{tick}{cadence}]\nRecurring task: {prompt}\n\nStop condition: {until}\n\nThis is an automatic wakeup from the /loop the user set. Perform the task now against the CURRENT state (re-check files, processes, or services fresh — do not assume anything from earlier iterations still holds). Report concisely what you found or did this iteration, and show concrete evidence of the stop condition's status.\nIf the stop condition is met, or the task is no longer applicable, say so and end your reply with LOOP_COMPLETE on its own line — that stops the loop.";

fn render_template(template: &str, tick: i64, cadence: &str, prompt: &str, until: &str) -> String {
    template
        .replace("{tick}", &tick.to_string())
        .replace("{cadence}", cadence)
        .replace("{prompt}", prompt)
        .replace("{until}", until)
}

/// Stateless loop manager facade over a [`StateMetaStore`].
#[derive(Debug, Clone)]
pub struct LoopStore<S: StateMetaStore> {
    store: S,
    settings: LoopSettings,
}

impl<S: StateMetaStore> LoopStore<S> {
    pub fn new(store: S) -> Self {
        Self::with_settings(store, LoopSettings::default())
    }

    pub fn with_settings(store: S, settings: LoopSettings) -> Self {
        Self {
            store,
            settings: settings.clamped(),
        }
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn settings(&self) -> &LoopSettings {
        &self.settings
    }

    // --- raw access ---------------------------------------------------

    pub fn get_loop_raw(&self, session_id: &str) -> Result<Option<(LoopState, String)>> {
        let key = loop_key(session_id)?;
        let Some(raw) = self.store.get_meta(&key)? else {
            return Ok(None);
        };
        if raw.trim().is_empty() {
            return Ok(None);
        }
        let state = LoopState::from_json_with_key(&key, &raw)?;
        Ok(Some((state, raw)))
    }

    pub fn get_loop(&self, session_id: &str) -> Result<Option<LoopState>> {
        Ok(self.get_loop_raw(session_id)?.map(|(s, _)| s))
    }

    /// Single-attempt CAS update over the row read. Returns the new
    /// state, or `None` when no row exists (callers map that to
    /// their Python-parity no-op).
    fn update_loop(
        &self,
        session_id: &str,
        mutate: impl FnOnce(&mut LoopState) -> Result<()>,
    ) -> Result<Option<LoopState>> {
        let key = loop_key(session_id)?;
        let Some((mut state, raw)) = self.get_loop_raw(session_id)? else {
            return Ok(None);
        };
        mutate(&mut state)?;
        let new_raw = state.to_json()?;
        if self.store.replace_meta(&key, Some(&raw), &new_raw)? {
            Ok(Some(state))
        } else {
            Err(GoalsError::conflict(key))
        }
    }

    /// CAS-claimed write used by the tick lifecycle: lands only over
    /// the exact raw row read; on loss the caller reloads (Python
    /// `_save_claimed` + refresh).
    fn save_claimed(&self, key: &str, raw: &str, state: &LoopState) -> Result<bool> {
        let new_raw = state.to_json()?;
        Ok(self.store.replace_meta(key, Some(raw), &new_raw)?)
    }

    // --- user controls --------------------------------------------------

    /// Start (or replace) a loop. Replacement is an unconditional
    /// write, mirroring Python `save_loop` in `set()`; tick-lifecycle
    /// writers are the CAS-guarded ones.
    pub fn set_loop(&self, session_id: &str, def: &LoopDefinition, now: f64) -> Result<LoopState> {
        let prompt = def.prompt.trim();
        if prompt.is_empty() {
            return Err(GoalsError::InvalidInput("loop prompt is empty".into()));
        }
        let key = loop_key(session_id)?;
        let (mode, interval, delay, every_n) = match def.cadence {
            LoopCadence::IntervalSeconds(secs) => {
                let interval = (secs as i64).max(self.settings.min_interval_seconds) as f64;
                (LoopMode::Interval, interval, interval, 0)
            }
            LoopCadence::SelfPaced => (
                LoopMode::SelfPaced,
                0.0,
                self.settings.self_paced_floor_seconds as f64,
                0,
            ),
            LoopCadence::EveryNTurns(n) => {
                if n <= 0 {
                    return Err(GoalsError::InvalidInput(
                        "every-n-turns cadence must be positive".into(),
                    ));
                }
                (LoopMode::EveryNTurns, 0.0, 0.0, n)
            }
        };
        let mut next_due_at = now;
        if def.later && mode != LoopMode::EveryNTurns {
            next_due_at = now + delay;
        }
        let state = LoopState {
            prompt: prompt.to_owned(),
            status: LoopStatus::Active,
            mode,
            interval_seconds: interval,
            current_delay: delay,
            times: def.times.max(0),
            until: def.until.trim().to_owned(),
            max_ticks: if def.forever {
                0
            } else {
                self.settings.default_max_ticks
            },
            ticks_fired: 0,
            created_at: now,
            last_fired_at: 0.0,
            next_due_at,
            awaiting_response: false,
            last_response_digest: String::new(),
            paused_reason: None,
            last_stop_reason: None,
            route: def.route.clone(),
            queued_turn: String::new(),
            quiet: def.forever && def.later,
            cadence_every_n_turns: every_n,
            turns_observed: 0,
            next_due_turn: every_n,
            extra: Map::new(),
        };
        self.store.set_meta(&key, &state.to_json()?)?;
        Ok(state)
    }

    /// Pause an active|paused loop (clears any in-flight claim).
    /// Missing/done/cleared → `Ok(None)` (Python parity).
    pub fn pause_loop(&self, session_id: &str, reason: &str) -> Result<Option<LoopState>> {
        self.pause_loop_inner(session_id, reason, None)
    }

    /// Claim-fenced [`Self::pause_loop`]: the pause lands only
    /// while the row still carries THIS caller's `claim` as its
    /// in-flight tick ([`Self::owns_tick_state`], checked against
    /// the row the CAS write is fenced on). A stale claim (tick
    /// settled, abandoned, paused, or re-fired under a new claim)
    /// refuses without writing and returns `Ok(None)` — the same
    /// "nothing paused" outcome as a missing/done/cleared row.
    pub fn pause_loop_claimed(
        &self,
        session_id: &str,
        claim: &str,
        reason: &str,
    ) -> Result<Option<LoopState>> {
        self.pause_loop_inner(session_id, reason, Some(claim))
    }

    fn pause_loop_inner(
        &self,
        session_id: &str,
        reason: &str,
        claim: Option<&str>,
    ) -> Result<Option<LoopState>> {
        let key = loop_key(session_id)?;
        let Some((mut s, raw)) = self.get_loop_raw(session_id)? else {
            return Ok(None);
        };
        if !s.status.has_loop() {
            return Ok(None);
        }
        if let Some(claim) = claim
            && !Self::owns_tick_state(&s, claim)
        {
            return Ok(None);
        }
        s.status = LoopStatus::Paused;
        s.paused_reason = Some(reason.to_owned());
        s.awaiting_response = false;
        s.queued_turn = String::new();
        if self.save_claimed(&key, &raw, &s)? {
            Ok(Some(s))
        } else {
            Err(GoalsError::conflict(key))
        }
    }

    /// Resume a loop, re-arming near-term (Python `resume`). Cleared
    /// or missing → `Ok(None)`. Done loops resume too, as in Python.
    pub fn resume_loop(&self, session_id: &str, now: f64) -> Result<Option<LoopState>> {
        match self.get_loop(session_id)? {
            None => Ok(None),
            Some(s) if s.status == LoopStatus::Cleared => Ok(None),
            Some(_) => {
                let floor = self.settings.self_paced_floor_seconds as f64;
                self.update_loop(session_id, move |s| {
                    s.status = LoopStatus::Active;
                    s.paused_reason = None;
                    s.awaiting_response = false;
                    s.queued_turn = String::new();
                    let delay = if s.current_delay != 0.0 {
                        s.current_delay
                    } else if s.interval_seconds != 0.0 {
                        s.interval_seconds
                    } else {
                        floor
                    };
                    s.next_due_at = now + delay.min(5.0);
                    Ok(())
                })
            }
        }
    }

    /// Mark cleared (audit row retained). Returns false when there
    /// was nothing to clear.
    pub fn clear_loop(&self, session_id: &str) -> Result<bool> {
        match self.get_loop(session_id)? {
            None => Ok(false),
            Some(s) if s.status == LoopStatus::Cleared => Ok(false),
            Some(_) => {
                let updated = self.update_loop(session_id, |s| {
                    s.status = LoopStatus::Cleared;
                    Ok(())
                })?;
                Ok(updated.is_some())
            }
        }
    }

    /// Count one observed turn for every-n-turns cadence accounting.
    /// Checked increment; CAS conflict surfaces to the caller.
    pub fn note_turn_completed(&self, session_id: &str) -> Result<()> {
        match self.update_loop(session_id, |s| {
            s.turns_observed =
                s.turns_observed
                    .checked_add(1)
                    .ok_or(GoalsError::CounterOverflow {
                        counter: "turns_observed",
                    })?;
            Ok(())
        })? {
            Some(_) => Ok(()),
            None => Err(GoalsError::LoopNotFound {
                session: session_id.trim().to_owned(),
            }),
        }
    }

    /// Claim-fenced [`Self::note_turn_completed`]: the cadence
    /// increment lands only while the row still carries THIS
    /// caller's `claim` as its in-flight tick (checked against
    /// the row the CAS write is fenced on). Returns `true` when
    /// the turn was counted; `false` when the claim is stale
    /// (tick settled, paused, or re-fired under a new claim) or
    /// the CAS lost — nothing is written on a refusal.
    pub fn note_turn_completed_claimed(&self, session_id: &str, claim: &str) -> Result<bool> {
        let key = loop_key(session_id)?;
        let Some((mut s, raw)) = self.get_loop_raw(session_id)? else {
            return Ok(false);
        };
        if !Self::owns_tick_state(&s, claim) {
            return Ok(false);
        }
        s.turns_observed = s
            .turns_observed
            .checked_add(1)
            .ok_or(GoalsError::CounterOverflow {
                counter: "turns_observed",
            })?;
        self.save_claimed(&key, &raw, &s)
    }

    // --- tick lifecycle -------------------------------------------------

    /// Due check (Python `is_due`, plus the every-n-turns extension):
    /// active, not mid-wakeup, and the cadence threshold reached.
    pub fn is_due_state(state: &LoopState, now: f64) -> bool {
        if !state.is_active() || state.awaiting_response {
            return false;
        }
        if state.mode == LoopMode::EveryNTurns {
            state.cadence_every_n_turns > 0 && state.turns_observed >= state.next_due_turn
        } else {
            now >= state.next_due_at
        }
    }

    pub fn is_due(&self, session_id: &str, now: f64) -> Result<bool> {
        match self.get_loop(session_id)? {
            Some(s) => Ok(Self::is_due_state(&s, now)),
            None => Ok(false),
        }
    }

    /// The in-flight tick claim is `claim` (Python `owns_tick`).
    pub fn owns_tick_state(state: &LoopState, claim: &str) -> bool {
        !claim.is_empty()
            && state.is_active()
            && state.awaiting_response
            && state.queued_turn == claim
    }

    fn fallback_delay(&self, s: &LoopState) -> f64 {
        if s.current_delay != 0.0 {
            s.current_delay
        } else if s.interval_seconds != 0.0 {
            s.interval_seconds
        } else {
            self.settings.self_paced_floor_seconds as f64
        }
    }

    /// Claim a due tick; returns the message to inject, or `None`
    /// when not due or the CAS claim was lost to another writer.
    /// Slash prompts pass through raw (Python `fire_tick`).
    pub fn fire_tick(
        &self,
        session_id: &str,
        now: f64,
        claim_token: &str,
    ) -> Result<Option<String>> {
        let key = loop_key(session_id)?;
        let Some((mut s, raw)) = self.get_loop_raw(session_id)? else {
            return Ok(None);
        };
        if !Self::is_due_state(&s, now) {
            return Ok(None);
        }
        s.ticks_fired = s
            .ticks_fired
            .checked_add(1)
            .ok_or(GoalsError::CounterOverflow {
                counter: "ticks_fired",
            })?;
        s.last_fired_at = now;
        s.awaiting_response = true;
        s.queued_turn = claim_token.to_owned();
        let delay = self.fallback_delay(&s);
        s.next_due_at = now + delay;
        if s.mode == LoopMode::EveryNTurns && s.cadence_every_n_turns > 0 {
            s.next_due_turn = s
                .turns_observed
                .checked_add(s.cadence_every_n_turns)
                .ok_or(GoalsError::CounterOverflow {
                    counter: "next_due_turn",
                })?;
        }
        if !self.save_claimed(&key, &raw, &s)? {
            return Ok(None);
        }
        if s.prompt.trim_start().starts_with('/') {
            return Ok(Some(s.prompt.trim().to_owned()));
        }
        let cadence = match s.mode {
            LoopMode::Interval => format!(", every {}", format_interval(s.interval_seconds)),
            LoopMode::EveryNTurns => format!(", every {} turns", s.cadence_every_n_turns),
            LoopMode::SelfPaced => ", self-paced".to_owned(),
        };
        let template = if s.until.is_empty() {
            WAKEUP_PROMPT_TEMPLATE
        } else {
            WAKEUP_PROMPT_WITH_UNTIL_TEMPLATE
        };
        Ok(Some(render_template(
            template,
            s.ticks_fired,
            &cadence,
            &s.prompt,
            &s.until,
        )))
    }

    /// Roll back a fired tick whose injection failed (Python
    /// `abandon_tick`). Returns whether a rollback landed.
    pub fn abandon_tick(&self, session_id: &str) -> Result<bool> {
        self.abandon_tick_inner(session_id, None)
    }

    /// Tick-token-fenced rollback: lands only when the row still
    /// carries THIS caller's `claim` as `queued_turn`. A stale
    /// token (tick already settled, abandoned, paused, or
    /// re-fired under a new claim) refuses without writing, so a
    /// slow driver can never roll back a newer tick.
    pub fn abandon_tick_claimed(&self, session_id: &str, claim: &str) -> Result<bool> {
        self.abandon_tick_inner(session_id, Some(claim))
    }

    fn abandon_tick_inner(&self, session_id: &str, claim: Option<&str>) -> Result<bool> {
        let key = loop_key(session_id)?;
        let Some((mut s, raw)) = self.get_loop_raw(session_id)? else {
            return Ok(false);
        };
        if !s.awaiting_response {
            return Ok(false);
        }
        if let Some(claim) = claim
            && !Self::owns_tick_state(&s, claim)
        {
            return Ok(false);
        }
        s.awaiting_response = false;
        s.queued_turn = String::new();
        s.ticks_fired = (s.ticks_fired - 1).max(0);
        self.save_claimed(&key, &raw, &s)
    }

    // Private helper: the eight parameters are the claim context plus
    // the terminal outcome; bundling them would obscure call sites.
    #[allow(clippy::too_many_arguments)]
    fn stop_claimed(
        &self,
        key: &str,
        raw: &str,
        s: &mut LoopState,
        status: LoopStatus,
        reason: &str,
        message: String,
        stop: CompleteStop,
    ) -> Result<CompleteOutcome> {
        s.status = status;
        if status == LoopStatus::Done {
            s.last_stop_reason = Some(reason.to_owned());
        } else {
            s.paused_reason = Some(reason.to_owned());
        }
        if !self.save_claimed(key, raw, s)? {
            return Ok(CompleteOutcome::claim_lost(Some(s.status)));
        }
        Ok(CompleteOutcome {
            status: Some(status),
            stopped: true,
            reason: reason.to_owned(),
            message,
            claim_lost: false,
            stop: Some(stop),
        })
    }

    /// Evaluate the finished wakeup turn and schedule the next tick
    /// (Python `complete_tick`, same order). `judge` grades the
    /// `--until` text; errors fail open to continue. No judge
    /// injected → the until step is skipped.
    pub fn complete_tick(
        &self,
        session_id: &str,
        last_response: &str,
        now: f64,
        judge: Option<&JudgeFn<'_>>,
    ) -> Result<CompleteOutcome> {
        self.complete_tick_inner(session_id, None, last_response, now, judge)
    }

    /// Tick-token-fenced settle: complete only when the row
    /// still carries THIS caller's `claim` as `queued_turn`
    /// (checked against the freshly reloaded row, inside the
    /// same CAS-guarded write). A stale token settles nothing
    /// and reports `claim_lost` — a slow driver's late reply can
    /// never complete a newer tick (or a paused/resumed loop's
    /// fresh tick) with its stale response.
    pub fn complete_tick_claimed(
        &self,
        session_id: &str,
        claim: &str,
        last_response: &str,
        now: f64,
        judge: Option<&JudgeFn<'_>>,
    ) -> Result<CompleteOutcome> {
        self.complete_tick_inner(session_id, Some(claim), last_response, now, judge)
    }

    fn complete_tick_inner(
        &self,
        session_id: &str,
        claim: Option<&str>,
        last_response: &str,
        now: f64,
        judge: Option<&JudgeFn<'_>>,
    ) -> Result<CompleteOutcome> {
        let key = loop_key(session_id)?;
        let Some((mut s, raw)) = self.get_loop_raw(session_id)? else {
            return Ok(CompleteOutcome::no_tick(None));
        };
        if !s.awaiting_response {
            return Ok(CompleteOutcome::no_tick(Some(s.status)));
        }
        if let Some(claim) = claim
            && !Self::owns_tick_state(&s, claim)
        {
            return Ok(CompleteOutcome::claim_lost(Some(s.status)));
        }
        s.awaiting_response = false;
        s.queued_turn = String::new();
        let ticks = s.ticks_fired;

        // 1. Agent self-stop marker.
        if response_signals_complete(last_response) {
            return self.stop_claimed(
                &key,
                &raw,
                &mut s,
                LoopStatus::Done,
                "agent signaled the task is complete",
                format!(
                    "✓ Loop finished after {ticks} tick{} — task complete.",
                    if ticks == 1 { "" } else { "s" }
                ),
                CompleteStop::LoopComplete,
            );
        }

        // 2. Evidence-based --until judge (fail-open on Err).
        if !s.until.is_empty()
            && !last_response.trim().is_empty()
            && let Some(judge_fn) = judge
            && let Ok(parsed) = judge_fn(&s.until.clone(), last_response)
        {
            match parsed.verdict {
                JudgeVerdict::Done => {
                    let reason = format!("stop condition met: {}", parsed.reason);
                    return self.stop_claimed(
                        &key,
                        &raw,
                        &mut s,
                        LoopStatus::Done,
                        &reason,
                        format!("✓ Loop finished after {ticks} — {}", parsed.reason),
                        CompleteStop::UntilDone,
                    );
                }
                JudgeVerdict::Blocked => {
                    let why = format!("stop condition judged unachievable: {}", parsed.reason);
                    return self.stop_claimed(
                                &key,
                                &raw,
                                &mut s,
                                LoopStatus::Paused,
                                &why,
                                format!(
                                    "⏸ Loop paused — {why}. /loop resume to keep going, /loop stop to end it."
                                ),
                                CompleteStop::UntilBlocked,
                            );
                }
                _ => {}
            }
        }

        // 3. --times user cap.
        if s.times > 0 && s.ticks_fired >= s.times {
            let times_cap = s.times;
            let reason = format!("completed the requested {times_cap} runs");
            let message = format!("✓ Loop finished — ran {times_cap}/{times_cap}.");
            return self.stop_claimed(
                &key,
                &raw,
                &mut s,
                LoopStatus::Done,
                &reason,
                message,
                CompleteStop::TimesReached,
            );
        }

        // 4. Config backstop budget -> pause (recoverable), not done.
        if s.max_ticks > 0 && s.ticks_fired >= s.max_ticks {
            let fired = s.ticks_fired;
            let budget = s.max_ticks;
            let reason = format!("tick budget exhausted ({fired}/{budget})");
            let message = format!(
                "⏸ Loop paused — {fired}/{budget} ticks used (loops.max_ticks). /loop resume to keep going, /loop stop to end it."
            );
            return self.stop_claimed(
                &key,
                &raw,
                &mut s,
                LoopStatus::Paused,
                &reason,
                message,
                CompleteStop::MaxTicksPaused,
            );
        }

        // 5. Still looping — reschedule from turn end.
        match s.mode {
            LoopMode::SelfPaced => {
                let digest = digest_response(last_response);
                let floor = self.settings.self_paced_floor_seconds as f64;
                if !digest.is_empty() && digest == s.last_response_digest {
                    let doubled = (s.current_delay.max(floor) * 2.0)
                        .min(self.settings.self_paced_ceiling_seconds as f64);
                    s.current_delay = doubled;
                } else {
                    s.current_delay = floor;
                }
                s.last_response_digest = digest;
            }
            LoopMode::Interval => {
                s.current_delay = s.interval_seconds;
            }
            LoopMode::EveryNTurns => {
                s.current_delay = 0.0;
            }
        }
        s.next_due_at = now + s.current_delay;
        if !self.save_claimed(&key, &raw, &s)? {
            return Ok(CompleteOutcome::claim_lost(Some(s.status)));
        }
        Ok(CompleteOutcome {
            status: Some(LoopStatus::Active),
            stopped: false,
            reason: "loop continues".into(),
            message: String::new(),
            claim_lost: false,
            stop: None,
        })
    }

    // --- listing / migration ---------------------------------------------

    /// Every ACTIVE loop (Python `list_active_loops` scan). Corrupt
    /// rows surface as errors (documented deviation: Python skips
    /// them with a warning).
    pub fn list_active_loops(&self) -> Result<Vec<(String, LoopState)>> {
        let prefix = crate::store::LOOP_KEY_PREFIX;
        let mut out = Vec::new();
        for (key, raw) in self.store.list_meta_prefix(prefix)? {
            let session_id = key[prefix.len()..].to_owned();
            if session_id.is_empty() || raw.trim().is_empty() {
                continue;
            }
            let state = LoopState::from_json_with_key(&key, &raw)?;
            if state.status == LoopStatus::Active {
                out.push((session_id, state));
            }
        }
        Ok(out)
    }

    /// True when the store holds an ACTIVE `loop:*` row — or a row
    /// that cannot be parsed (unknown, so the caller keeps its full
    /// scan), mirroring Python `store_has_active_loop`.
    pub fn has_active_loop(&self) -> Result<bool> {
        let prefix = crate::store::LOOP_KEY_PREFIX;
        for (key, raw) in self.store.list_meta_prefix(prefix)? {
            if raw.trim().is_empty() {
                continue;
            }
            match LoopState::from_json_with_key(&key, &raw) {
                Ok(s) => {
                    if s.status == LoopStatus::Active {
                        return Ok(true);
                    }
                }
                Err(_) => return Ok(true),
            }
        }
        Ok(false)
    }

    /// Carry a loop parent→child on compression rotation (Python
    /// `migrate_loop_to_session`): copy when the old row is live and
    /// the child has no row, then archive the parent as cleared.
    pub fn migrate_loop(&self, old_session: &str, new_session: &str) -> Result<bool> {
        if old_session.trim() == new_session.trim() || old_session.trim().is_empty() {
            return Ok(false);
        }
        let Some((state, old_raw)) = self.get_loop_raw(old_session)? else {
            return Ok(false);
        };
        if state.status == LoopStatus::Cleared {
            return Ok(false);
        }
        if self.get_loop_raw(new_session)?.is_some() {
            return Ok(false);
        }
        let new_key = loop_key(new_session)?;
        let inserted = self.store.replace_meta(&new_key, None, &state.to_json()?)?;
        if !inserted {
            return Ok(false);
        }
        let old_key = loop_key(old_session)?;
        let mut cleared = state.clone();
        cleared.status = LoopStatus::Cleared;
        match self.save_claimed(&old_key, &old_raw, &cleared) {
            Ok(true) => Ok(true),
            _ => {
                let _ = self.store.delete_meta(&new_key);
                Ok(false)
            }
        }
    }
}
