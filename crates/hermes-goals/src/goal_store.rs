//! Goal CRUD, status transitions, wait barrier, and judge counters
//! over a [`StateMetaStore`].
//!
//! Every mutation is a read-modify-write guarded by the raw-value CAS
//! token (Python's `state_meta.replace`): the write lands only if the
//! row is still the one this caller read. A lost race is a typed
//! [`GoalsError::Conflict`] — never a silent overwrite. Counter
//! updates additionally retry within a caller-supplied bound, since
//! interleaved judge writes are expected under concurrency.
//!
//! Python parity notes: `clear` persists a `cleared` row (audit
//! retained, never deleted); `pause`/`resume` clear the wait barrier;
//! `resume` resets the turn budget by default; subgoal/gate mutations
//! require an active-or-paused goal ("no active goal" in Python).

use hermes_session_rules::automation::GoalGate;

use crate::error::{GoalsError, Result};
use crate::goal_state::{GoalGeneration, GoalState, GoalStatus};
use crate::judge::{self, JudgeOutcome};
use crate::probes::SessionProbe;
use crate::store::{StateMetaStore, goal_key};

/// Max pid/session barrier park before lazy expiry (Python
/// `_MAX_BARRIER_WAIT_S`). Timed (`waiting_until`) barriers are exempt.
pub const MAX_BARRIER_WAIT_SECONDS: f64 = 1800.0;

/// Default CAS retry bound for counter increments.
pub const DEFAULT_COUNTER_RETRIES: u32 = 8;

/// Outcome of [`GoalStore::record_judge_outcome`].
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeRecord {
    /// State after the update (counters applied, maybe paused).
    pub state: GoalState,
    /// Set when a failure cap auto-paused the goal.
    pub paused_by_cap: Option<judge::CapHit>,
}

/// Stateless facade: construct per call site over a shared store.
#[derive(Debug, Clone)]
pub struct GoalStore<S: StateMetaStore> {
    store: S,
}

impl<S: StateMetaStore> GoalStore<S> {
    pub fn new(store: S) -> Self {
        Self { store }
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    // --- raw access ---------------------------------------------------

    /// Load the goal and its raw CAS token. Corrupt rows surface as
    /// [`GoalsError::Corrupt`] with the real key — never `Ok(None)`.
    pub fn get_goal_raw(&self, session_id: &str) -> Result<Option<(GoalState, String)>> {
        let key = goal_key(session_id)?;
        let Some(raw) = self.store.get_meta(&key)? else {
            return Ok(None);
        };
        if raw.trim().is_empty() {
            return Ok(None);
        }
        let state = GoalState::from_json_with_key(&key, &raw)?;
        Ok(Some((state, raw)))
    }

    pub fn get_goal(&self, session_id: &str) -> Result<Option<GoalState>> {
        Ok(self.get_goal_raw(session_id)?.map(|(s, _)| s))
    }

    /// CAS-write `state` over the row this caller read (`raw_token`),
    /// or insert-if-absent when `raw_token` is `None`. Lost race →
    /// [`GoalsError::Conflict`].
    fn cas_write(&self, key: &str, raw_token: Option<&str>, state: &GoalState) -> Result<()> {
        state.validate()?;
        let new_raw = state.to_json()?;
        let landed = self.store.replace_meta(key, raw_token, &new_raw)?;
        if landed {
            Ok(())
        } else {
            Err(GoalsError::conflict(key.to_owned()))
        }
    }

    /// Single-attempt CAS update: read, mutate, write. Conflicts are
    /// returned to the caller (no hidden retry) so interleavings stay
    /// visible. `mutate` errors abort the write.
    pub fn update_goal(
        &self,
        session_id: &str,
        mutate: impl FnOnce(&mut GoalState) -> Result<()>,
    ) -> Result<GoalState> {
        let key = goal_key(session_id)?;
        let (mut state, raw) =
            self.get_goal_raw(session_id)?
                .ok_or_else(|| GoalsError::GoalNotFound {
                    session: session_id.trim().to_owned(),
                })?;
        mutate(&mut state)?;
        self.cas_write(&key, Some(&raw), &state)?;
        Ok(state)
    }

    /// Bounded-retry CAS update for hot counters: each conflict
    /// re-reads and re-applies `mutate` (which must be re-runnable on
    /// fresh state). Exhaustion → [`GoalsError::RetryExhausted`].
    pub fn update_goal_with_retry(
        &self,
        session_id: &str,
        max_attempts: u32,
        mut mutate: impl FnMut(&mut GoalState) -> Result<()>,
    ) -> Result<GoalState> {
        let key = goal_key(session_id)?;
        let attempts = max_attempts.max(1);
        let mut last_conflict: Option<GoalsError> = None;
        for _ in 0..attempts {
            let (mut state, raw) =
                self.get_goal_raw(session_id)?
                    .ok_or_else(|| GoalsError::GoalNotFound {
                        session: session_id.trim().to_owned(),
                    })?;
            mutate(&mut state)?;
            match self.cas_write(&key, Some(&raw), &state) {
                Ok(()) => return Ok(state),
                Err(e @ GoalsError::Conflict { .. }) => last_conflict = Some(e),
                Err(e) => return Err(e),
            }
        }
        let _ = last_conflict;
        Err(GoalsError::RetryExhausted { key, attempts })
    }

    // --- create / replace --------------------------------------------

    /// Persist a goal state with CAS semantics: insert-if-absent when
    /// no row exists, otherwise replace only the exact row read.
    /// Unlike Python `save_goal` (unconditional), a racing writer
    /// surfaces as [`GoalsError::Conflict`].
    pub fn set_goal(&self, session_id: &str, state: &GoalState) -> Result<()> {
        let key = goal_key(session_id)?;
        match self.get_goal_raw(session_id)? {
            None => self.cas_write(&key, None, state),
            Some((_, raw)) => self.cas_write(&key, Some(&raw), state),
        }
    }

    /// Create a fresh active goal (Python `GoalManager.set`).
    /// Empty text is an error; `max_turns` 0 falls back to the
    /// default, as in Python.
    pub fn create_goal(
        &self,
        session_id: &str,
        text: &str,
        max_turns: i64,
        now: f64,
    ) -> Result<GoalState> {
        let text = text.trim();
        if text.is_empty() {
            return Err(GoalsError::InvalidInput("goal text is empty".into()));
        }
        let state = GoalState::new(text.to_owned(), max_turns, now);
        self.set_goal(session_id, &state)?;
        Ok(state)
    }

    /// Generation fence: when `expected` is carried, the write
    /// lands only while the stored goal is still the incarnation
    /// the caller captured it from. A replaced goal (cleared +
    /// re-created mid-turn) fails typed [`GoalsError::Conflict`]
    /// before any mutation is applied.
    fn require_generation(
        state: &GoalState,
        expected: Option<&GoalGeneration>,
        session_id: &str,
    ) -> Result<()> {
        if let Some(expected) = expected
            && state.generation() != *expected
        {
            return Err(GoalsError::conflict(goal_key(session_id)?));
        }
        Ok(())
    }

    // --- transitions --------------------------------------------------

    /// Active|Paused → Paused with reason; clears the wait barrier.
    pub fn pause_goal(&self, session_id: &str, reason: &str, _now: f64) -> Result<GoalState> {
        self.pause_goal_inner(session_id, reason, _now, None)
    }

    /// Generation-fenced [`Self::pause_goal`]: refuses with
    /// [`GoalsError::Conflict`] when the stored goal is no longer
    /// the incarnation the caller captured.
    pub fn pause_goal_fenced(
        &self,
        session_id: &str,
        reason: &str,
        now: f64,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.pause_goal_inner(session_id, reason, now, Some(expected))
    }

    fn pause_goal_inner(
        &self,
        session_id: &str,
        reason: &str,
        _now: f64,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        let reason = reason.to_owned();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            s.transition_to(GoalStatus::Paused)?;
            s.paused_reason = Some(reason.clone());
            s.clear_wait();
            Ok(())
        })
    }

    /// Paused|Active → Active; clears pause reason + wait barrier;
    /// resets `turns_used` unless `reset_budget` is false (Python
    /// `resume(reset_budget=True)`). Terminal goals cannot resume —
    /// a documented tightening over Python, which reactivates any
    /// non-missing row.
    pub fn resume_goal(
        &self,
        session_id: &str,
        reset_budget: bool,
        _now: f64,
    ) -> Result<GoalState> {
        self.update_goal(session_id, move |s| {
            s.transition_to(GoalStatus::Active)?;
            s.paused_reason = None;
            s.clear_wait();
            if reset_budget {
                s.turns_used = 0;
            }
            Ok(())
        })
    }

    /// Active|Paused → Done, recording verdict/reason.
    pub fn mark_done(&self, session_id: &str, reason: &str) -> Result<GoalState> {
        self.mark_done_inner(session_id, reason, None)
    }

    /// Generation-fenced [`Self::mark_done`].
    pub fn mark_done_fenced(
        &self,
        session_id: &str,
        reason: &str,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.mark_done_inner(session_id, reason, Some(expected))
    }

    fn mark_done_inner(
        &self,
        session_id: &str,
        reason: &str,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        let reason = reason.to_owned();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            s.transition_to(GoalStatus::Done)?;
            s.last_verdict = Some("done".into());
            s.last_reason = Some(reason.clone());
            Ok(())
        })
    }

    /// Active|Paused → Failed (terminal), recording the reason.
    pub fn mark_failed(&self, session_id: &str, reason: &str) -> Result<GoalState> {
        self.mark_failed_inner(session_id, reason, None)
    }

    /// Generation-fenced [`Self::mark_failed`].
    pub fn mark_failed_fenced(
        &self,
        session_id: &str,
        reason: &str,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.mark_failed_inner(session_id, reason, Some(expected))
    }

    fn mark_failed_inner(
        &self,
        session_id: &str,
        reason: &str,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        let reason = reason.to_owned();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            s.transition_to(GoalStatus::Failed)?;
            s.last_verdict = Some("failed".into());
            s.last_reason = Some(reason.clone());
            s.paused_reason = Some(reason);
            Ok(())
        })
    }

    /// Persist `cleared` (audit row retained). Already-cleared is a
    /// typed transition error; missing is [`GoalsError::GoalNotFound`]
    /// (Python `clear()` silently no-ops in both cases).
    pub fn clear_goal(&self, session_id: &str) -> Result<GoalState> {
        self.update_goal(session_id, |s| s.transition_to(GoalStatus::Cleared))
    }

    // --- turn + judge counters ----------------------------------------

    /// Count one evaluated turn (Python `evaluate_after_turn` head):
    /// checked `turns_used + 1`, stamp `last_turn_at`. Only valid on
    /// an active goal.
    pub fn bump_turn(&self, session_id: &str, now: f64) -> Result<GoalState> {
        self.bump_turn_inner(session_id, now, None)
    }

    /// Generation-fenced [`Self::bump_turn`]: the count lands only
    /// on the incarnation the caller captured before its turn ran.
    pub fn bump_turn_fenced(
        &self,
        session_id: &str,
        now: f64,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.bump_turn_inner(session_id, now, Some(expected))
    }

    fn bump_turn_inner(
        &self,
        session_id: &str,
        now: f64,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            if !s.is_active() {
                return Err(GoalsError::InvalidTransition {
                    from: s.status.to_string(),
                    to: "active".into(),
                });
            }
            s.turns_used = s
                .turns_used
                .checked_add(1)
                .ok_or(GoalsError::CounterOverflow {
                    counter: "turns_used",
                })?;
            s.last_turn_at = now;
            Ok(())
        })
    }

    /// Record one judge outcome with bounded CAS retries. Applies
    /// [`judge::apply_judge_outcome`] (checked, cross-resetting) and
    /// auto-pauses an active goal when a failure cap is hit.
    pub fn record_judge_outcome(
        &self,
        session_id: &str,
        outcome: JudgeOutcome,
        now: f64,
    ) -> Result<JudgeRecord> {
        self.record_judge_outcome_bounded(session_id, outcome, now, DEFAULT_COUNTER_RETRIES)
    }

    pub fn record_judge_outcome_bounded(
        &self,
        session_id: &str,
        outcome: JudgeOutcome,
        _now: f64,
        max_attempts: u32,
    ) -> Result<JudgeRecord> {
        self.record_judge_outcome_inner(session_id, outcome, max_attempts, None)
    }

    /// Generation-fenced [`Self::record_judge_outcome`]: counters
    /// (and any cap pause) land only on the captured incarnation;
    /// a replaced goal refuses with [`GoalsError::Conflict`]
    /// instead of absorbing the stale verdict.
    pub fn record_judge_outcome_fenced(
        &self,
        session_id: &str,
        outcome: JudgeOutcome,
        _now: f64,
        expected: &GoalGeneration,
    ) -> Result<JudgeRecord> {
        self.record_judge_outcome_inner(
            session_id,
            outcome,
            DEFAULT_COUNTER_RETRIES,
            Some(expected),
        )
    }

    fn record_judge_outcome_inner(
        &self,
        session_id: &str,
        outcome: JudgeOutcome,
        max_attempts: u32,
        expected: Option<&GoalGeneration>,
    ) -> Result<JudgeRecord> {
        let expected = expected.cloned();
        let session = session_id.to_owned();
        let mut paused_by_cap: Option<judge::CapHit> = None;
        let state = self.update_goal_with_retry(session_id, max_attempts, |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            judge::apply_judge_outcome(s, outcome)?;
            paused_by_cap = judge::cap_hit(s);
            if let Some(cap) = paused_by_cap
                && s.is_active()
            {
                    let reason = match cap {
                        judge::CapHit::ParseFailures => format!(
                            "judge model returned unparseable output {} turns in a row",
                            s.consecutive_parse_failures
                        ),
                        judge::CapHit::TransportFailures => format!(
                            "judge API unreachable {} turns in a row (check auxiliary.goal_judge provider/key in config.yaml)",
                            s.consecutive_transport_failures
                        ),
                    };
                    s.transition_to(GoalStatus::Paused)?;
                    s.paused_reason = Some(reason);
                    s.clear_wait();
            }
            Ok(())
        })?;
        Ok(JudgeRecord {
            state,
            paused_by_cap,
        })
    }

    // --- subgoals / gates ---------------------------------------------

    fn require_has_goal(state: &GoalState) -> Result<()> {
        if !state.status.has_goal() {
            return Err(GoalsError::InvalidInput("no active goal".into()));
        }
        Ok(())
    }

    /// Append a user criterion (requires active|paused goal).
    pub fn add_subgoal(&self, session_id: &str, text: &str) -> Result<GoalState> {
        let text = text.trim().to_owned();
        if text.is_empty() {
            return Err(GoalsError::InvalidInput("subgoal text is empty".into()));
        }
        self.update_goal(session_id, move |s| {
            Self::require_has_goal(s)?;
            s.subgoals.push(text.clone());
            Ok(())
        })
    }

    /// Remove the 1-based subgoal; returns the updated state.
    pub fn remove_subgoal(&self, session_id: &str, index_1based: usize) -> Result<GoalState> {
        self.update_goal(session_id, move |s| {
            Self::require_has_goal(s)?;
            let idx = index_1based.checked_sub(1).ok_or_else(|| {
                GoalsError::IndexOutOfRange(format!("subgoal index {index_1based}"))
            })?;
            if idx >= s.subgoals.len() {
                return Err(GoalsError::IndexOutOfRange(format!(
                    "subgoal index {index_1based}"
                )));
            }
            s.subgoals.remove(idx);
            Ok(())
        })
    }

    /// Clear all subgoals; returns how many were removed.
    pub fn clear_subgoals(&self, session_id: &str) -> Result<usize> {
        let removed = std::cell::Cell::new(0usize);
        self.update_goal(session_id, |s| {
            Self::require_has_goal(s)?;
            removed.set(s.subgoals.len());
            s.subgoals.clear();
            Ok(())
        })?;
        Ok(removed.get())
    }

    /// Append a quality gate (validated; requires active|paused).
    /// Freeze-digest computation at add time (Python `add_gate`
    /// hashes the workspace tree) is a filesystem seam owned by the
    /// caller: pass a gate whose `frozen` digests are already set.
    pub fn add_gate(&self, session_id: &str, gate: GoalGate) -> Result<GoalState> {
        gate.validate().map_err(GoalsError::from)?;
        self.update_goal(session_id, move |s| {
            Self::require_has_goal(s)?;
            s.gates.push(gate.clone());
            Ok(())
        })
    }

    /// Remove the 1-based gate.
    pub fn remove_gate(&self, session_id: &str, index_1based: usize) -> Result<GoalState> {
        self.update_goal(session_id, move |s| {
            Self::require_has_goal(s)?;
            let idx = index_1based
                .checked_sub(1)
                .ok_or_else(|| GoalsError::IndexOutOfRange(format!("gate index {index_1based}")))?;
            if idx >= s.gates.len() {
                return Err(GoalsError::IndexOutOfRange(format!(
                    "gate index {index_1based}"
                )));
            }
            s.gates.remove(idx);
            Ok(())
        })
    }

    /// Clear all gates; returns the updated state.
    pub fn clear_gates(&self, session_id: &str) -> Result<GoalState> {
        self.update_goal(session_id, |s| {
            Self::require_has_goal(s)?;
            s.gates.clear();
            Ok(())
        })
    }

    /// Persist driver-recorded gate results (attempts, last exit
    /// code/tail) over the stored gate list. The driver runs
    /// [`crate::gates::check_gates`] on a cloned state and lands
    /// the outcome here on every path (Continue, Pause, Pass) —
    /// upstream `_save()` discipline. Bounded CAS retries like
    /// the judge counters; invalid gate rows are refused typed.
    pub fn record_gate_results(&self, session_id: &str, gates: &[GoalGate]) -> Result<GoalState> {
        self.record_gate_results_inner(session_id, gates, None)
    }

    /// Generation-fenced [`Self::record_gate_results`].
    pub fn record_gate_results_fenced(
        &self,
        session_id: &str,
        gates: &[GoalGate],
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.record_gate_results_inner(session_id, gates, Some(expected))
    }

    fn record_gate_results_inner(
        &self,
        session_id: &str,
        gates: &[GoalGate],
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        for gate in gates {
            gate.validate().map_err(GoalsError::from)?;
        }
        let gates = gates.to_vec();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal_with_retry(session_id, DEFAULT_COUNTER_RETRIES, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            s.gates.clone_from(&gates);
            Ok(())
        })
    }

    // --- wait barrier ---------------------------------------------------

    fn require_active(state: &GoalState) -> Result<()> {
        if !state.is_active() {
            return Err(GoalsError::InvalidInput("no active goal to park".into()));
        }
        Ok(())
    }

    /// Early generation check for fenced wait parks. The fenced
    /// inners re-check inside the CAS update closure; this read
    /// only preserves error precedence (a stale generation
    /// refuses as [`GoalsError::Conflict`] before pid/session
    /// validation, matching the evaluate driver's previous
    /// pre-check order). Missing row → `GoalNotFound`, as in
    /// [`Self::update_goal`].
    fn require_generation_now(&self, session_id: &str, expected: &GoalGeneration) -> Result<()> {
        let state = self
            .get_goal(session_id)?
            .ok_or_else(|| GoalsError::GoalNotFound {
                session: session_id.trim().to_owned(),
            })?;
        Self::require_generation(&state, Some(expected), session_id)
    }

    fn park(state: &mut GoalState, reason: &str, now: f64) {
        state.clear_wait();
        state.waiting_reason = {
            let r = reason.trim();
            if r.is_empty() {
                None
            } else {
                Some(r.to_owned())
            }
        };
        state.waiting_since = now;
    }

    /// Park until `pid` exits. `pid_alive` is injected (host process
    /// probing stays outside this crate); a dead/unobservable pid is
    /// refused, mirroring Python `wait_on`.
    pub fn wait_on_pid(
        &self,
        session_id: &str,
        pid: i64,
        reason: &str,
        now: f64,
        pid_alive: impl Fn(i64) -> bool,
    ) -> Result<GoalState> {
        self.wait_on_pid_inner(session_id, pid, reason, now, pid_alive, None)
    }

    /// Generation-fenced [`Self::wait_on_pid`]: the park lands
    /// only while the stored goal is still the incarnation the
    /// caller captured (checked inside the CAS update); a goal
    /// replaced mid-turn refuses with [`GoalsError::Conflict`]
    /// and its row is left untouched.
    pub fn wait_on_pid_fenced(
        &self,
        session_id: &str,
        pid: i64,
        reason: &str,
        now: f64,
        pid_alive: impl Fn(i64) -> bool,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.wait_on_pid_inner(session_id, pid, reason, now, pid_alive, Some(expected))
    }

    fn wait_on_pid_inner(
        &self,
        session_id: &str,
        pid: i64,
        reason: &str,
        now: f64,
        pid_alive: impl Fn(i64) -> bool,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        if let Some(expected) = expected {
            self.require_generation_now(session_id, expected)?;
        }
        if pid <= 0 {
            return Err(GoalsError::InvalidInput(
                "pid must be a positive integer".into(),
            ));
        }
        if !pid_alive(pid) {
            return Err(GoalsError::InvalidInput(
                "pid is not alive on this host".into(),
            ));
        }
        let reason = reason.to_owned();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            Self::require_active(s)?;
            Self::park(s, &reason, now);
            s.waiting_on_pid = Some(pid);
            Ok(())
        })
    }

    /// Park on a background-session trigger (exit or watch match).
    pub fn wait_on_session(
        &self,
        session_id: &str,
        waiting_session: &str,
        reason: &str,
        now: f64,
    ) -> Result<GoalState> {
        self.wait_on_session_inner(session_id, waiting_session, reason, now, None)
    }

    /// Generation-fenced [`Self::wait_on_session`]: the park lands
    /// only while the stored goal is still the incarnation the
    /// caller captured (checked inside the CAS update); a goal
    /// replaced mid-turn refuses with [`GoalsError::Conflict`]
    /// and its row is left untouched.
    pub fn wait_on_session_fenced(
        &self,
        session_id: &str,
        waiting_session: &str,
        reason: &str,
        now: f64,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.wait_on_session_inner(session_id, waiting_session, reason, now, Some(expected))
    }

    fn wait_on_session_inner(
        &self,
        session_id: &str,
        waiting_session: &str,
        reason: &str,
        now: f64,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        if let Some(expected) = expected {
            self.require_generation_now(session_id, expected)?;
        }
        let waiting_session = waiting_session.trim().to_owned();
        if waiting_session.is_empty() {
            return Err(GoalsError::InvalidInput(
                "session_id must be a non-empty string".into(),
            ));
        }
        let reason = reason.to_owned();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            Self::require_active(s)?;
            Self::park(s, &reason, now);
            s.waiting_on_session = Some(waiting_session.clone());
            Ok(())
        })
    }

    /// Park until `now + seconds`; optionally lift early when live
    /// delegations drop below `on_delegations`.
    pub fn wait_for_seconds(
        &self,
        session_id: &str,
        seconds: i64,
        reason: &str,
        now: f64,
        on_delegations: i64,
    ) -> Result<GoalState> {
        self.wait_for_seconds_inner(session_id, seconds, reason, now, on_delegations, None)
    }

    /// Generation-fenced [`Self::wait_for_seconds`]: the park
    /// lands only while the stored goal is still the incarnation
    /// the caller captured (checked inside the CAS update); a
    /// goal replaced mid-turn refuses with
    /// [`GoalsError::Conflict`] and its row is left untouched.
    pub fn wait_for_seconds_fenced(
        &self,
        session_id: &str,
        seconds: i64,
        reason: &str,
        now: f64,
        on_delegations: i64,
        expected: &GoalGeneration,
    ) -> Result<GoalState> {
        self.wait_for_seconds_inner(
            session_id,
            seconds,
            reason,
            now,
            on_delegations,
            Some(expected),
        )
    }

    fn wait_for_seconds_inner(
        &self,
        session_id: &str,
        seconds: i64,
        reason: &str,
        now: f64,
        on_delegations: i64,
        expected: Option<&GoalGeneration>,
    ) -> Result<GoalState> {
        if let Some(expected) = expected {
            self.require_generation_now(session_id, expected)?;
        }
        if seconds <= 0 {
            return Err(GoalsError::InvalidInput(
                "seconds must be a positive integer".into(),
            ));
        }
        let reason = reason.to_owned();
        let expected = expected.cloned();
        let session = session_id.to_owned();
        self.update_goal(session_id, move |s| {
            Self::require_generation(s, expected.as_ref(), &session)?;
            Self::require_active(s)?;
            Self::park(s, &reason, now);
            s.waiting_until = now + seconds as f64;
            s.waiting_on_delegations = on_delegations.max(0);
            Ok(())
        })
    }

    /// Clear any barrier; returns whether one was cleared.
    pub fn stop_waiting(&self, session_id: &str) -> Result<bool> {
        let (state, raw) = match self.get_goal_raw(session_id)? {
            Some(pair) => pair,
            None => return Ok(false),
        };
        if !state.has_wait_barrier() {
            return Ok(false);
        }
        let key = goal_key(session_id)?;
        let mut next = state.clone();
        next.clear_wait();
        self.cas_write(&key, Some(&raw), &next)?;
        Ok(true)
    }

    /// Whether a barrier is set and unsatisfied at `now`, with lazy
    /// clear (Python `is_waiting`): a satisfied/expired barrier is
    /// cleared via CAS best-effort — a lost race still reports the
    /// computed verdict without rewriting. Probes are injected:
    /// `pid_alive`, `session_probe`, `live_delegations`.
    pub fn is_waiting(
        &self,
        session_id: &str,
        now: f64,
        pid_alive: impl Fn(i64) -> bool,
        session_probe: &dyn SessionProbe,
        live_delegations: impl Fn() -> i64,
    ) -> Result<bool> {
        let Some((state, raw)) = self.get_goal_raw(session_id)? else {
            return Ok(false);
        };
        let still =
            Self::barrier_still_waiting(&state, now, &pid_alive, session_probe, &live_delegations);
        if !still && state.has_wait_barrier() {
            let key = goal_key(session_id)?;
            let mut next = state.clone();
            next.clear_wait();
            // Best-effort lazy clear: conflict means another writer
            // already moved the row; the verdict stands.
            let _ = self.cas_write(&key, Some(&raw), &next);
        }
        Ok(still)
    }

    /// Pure barrier evaluation (Python `is_waiting` body).
    pub fn barrier_still_waiting(
        state: &GoalState,
        now: f64,
        pid_alive: &dyn Fn(i64) -> bool,
        session_probe: &dyn SessionProbe,
        live_delegations: &dyn Fn() -> i64,
    ) -> bool {
        let mut still = if let Some(sess) = &state.waiting_on_session {
            session_probe.session_waiting(sess)
        } else if let Some(pid) = state.waiting_on_pid {
            pid_alive(pid)
        } else if state.waiting_until != 0.0 {
            let mut s = now < state.waiting_until;
            if s && state.waiting_on_delegations > 0
                && live_delegations() < state.waiting_on_delegations
            {
                s = false;
            }
            s
        } else {
            return false;
        };
        if still
            && state.waiting_since != 0.0
            && state.waiting_until == 0.0
            && now - state.waiting_since > MAX_BARRIER_WAIT_SECONDS
        {
            still = false;
        }
        still
    }

    // --- migration ------------------------------------------------------

    /// Carry a goal parent→child on compression rotation (Python
    /// `migrate_goal_to_session`): copies an active|paused row to the
    /// child only when the child has no row, then marks the parent
    /// cleared, so exactly one live row exists. Corruption surfaces
    /// as an error (Python swallows it into `False`).
    pub fn migrate_goal(&self, old_session: &str, new_session: &str) -> Result<bool> {
        if old_session.trim() == new_session.trim() || old_session.trim().is_empty() {
            return Ok(false);
        }
        let Some((state, old_raw)) = self.get_goal_raw(old_session)? else {
            return Ok(false);
        };
        if !state.status.has_goal() {
            return Ok(false);
        }
        if self.get_goal_raw(new_session)?.is_some() {
            return Ok(false);
        }
        let new_key = goal_key(new_session)?;
        // Insert-if-absent on the child.
        let inserted = self.store.replace_meta(&new_key, None, &state.to_json()?)?;
        if !inserted {
            return Ok(false);
        }
        // Archive the parent over the exact row read; on conflict,
        // roll the child back best-effort and report no migration.
        let old_key = goal_key(old_session)?;
        let mut cleared = state.clone();
        cleared.status = GoalStatus::Cleared;
        match self.cas_write(&old_key, Some(&old_raw), &cleared) {
            Ok(()) => Ok(true),
            Err(_) => {
                let _ = self.store.delete_meta(&new_key);
                Ok(false)
            }
        }
    }
}
