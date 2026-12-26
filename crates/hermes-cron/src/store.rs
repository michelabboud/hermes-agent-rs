//! [`CronStore`]: sole owner of one `cron.db` file (jobs + attempts ledger +
//! delegations), mirroring `hermes-store`'s holder pattern.
//!
//! Ownership (hard constraint 1): the caller injects the path; tests pass
//! throwaway paths inside `tempfile::TempDir`s. Sibling-owned basenames
//! (`state.db`, `credentials.db`, `metrics.db`, …) are refused outright —
//! this crate never cross-opens another component's database. The holder
//! takes an exclusive owned-flock writer lock on a `<db>.writer.lock` sidecar
//! for its lifetime, opens WAL + `foreign_keys=ON` + `busy_timeout`, and
//! initializes the schema under `BEGIN IMMEDIATE`.
//!
//! Claim semantics mirror Python `cron/jobs.py` `claim_job_for_fire`:
//! a claim wins only when the job is runnable (enabled, not paused), due
//! (`next_due_ts <= now`), and holds no live claim (token absent or lease
//! expired; TTL default 300 s per `cron/constants.py`
//! `FIRE_CLAIM_TTL_SECONDS`). The winner gets a fresh random token + lease,
//! an attempt-ledger row is written in the SAME transaction
//! (ledger-before-send), and a recurring job's `next_due_ts` advances past
//! `now` immediately (at-most-once: a crash mid-run cannot re-fire; missed
//! slots coalesce into the single fire, booked as `missed_count`).
//! `mark_job_run`'s owner fence ports as [`CronStore::finish_claim`]
//! requiring the claim token.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use jiff::ZonedDateTime as Zoned;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Params, TransactionBehavior, params};
use tokio_util::sync::CancellationToken;

use crate::delegate::DelegateRequest;
use crate::schedule::{MAX_COUNTED_SLOTS, Schedule, job_catches_up, resolve_zone, zoned_at};
use crate::{CronError, CronResult};

#[path = "archived_skills.rs"]
mod archived_skills;

/// File basenames owned by sibling crates; opening one here is a violation.
/// Lease for preparing a resumed turn. Inserting the new generation
/// consumes the claim, and the new row then guards the active run.
pub const DELEGATION_CONTINUE_CLAIM_TTL_SECONDS: i64 = 3600;

const SIBLING_DB_BASENAMES: [&str; 6] = [
    "state.db",
    "credentials.db",
    "metrics.db",
    "kanban.db",
    "delegation.db",
    "responses.db",
];

const SCHEMA_SQL: &str = "\
CREATE TABLE IF NOT EXISTS jobs (
    id               TEXT PRIMARY KEY,
    name             TEXT,
    kind             TEXT NOT NULL CHECK (kind IN ('cron', 'interval', 'once')),
    expr             TEXT,
    interval_minutes INTEGER,
    run_at_ts        INTEGER,
    tz               TEXT NOT NULL,
    payload_kind     TEXT NOT NULL,
    payload          TEXT NOT NULL,
    platform         TEXT NOT NULL,
    target           TEXT NOT NULL,
    next_due_ts      INTEGER,
    enabled          INTEGER NOT NULL DEFAULT 1,
    state            TEXT NOT NULL DEFAULT 'scheduled'
                     CHECK (state IN ('scheduled', 'paused', 'completed', 'error')),
    claim_token      TEXT,
    claim_owner      TEXT,
    claim_at_ts      INTEGER,
    claim_expires_ts INTEGER,
    last_run_ts      INTEGER,
    last_status      TEXT,
    repeat_times     INTEGER,
    repeat_completed INTEGER NOT NULL DEFAULT 0,
    grace_minutes    INTEGER,
    catch_up         INTEGER,
    skills           TEXT NOT NULL DEFAULT '[]',
    script           TEXT,
    workdir          TEXT,
    interpreter      TEXT,
    no_agent         INTEGER NOT NULL DEFAULT 0,
    model            TEXT,
    provider         TEXT,
    base_url         TEXT,
    reasoning_effort TEXT,
    monitor_script   TEXT,
    monitor_url      TEXT,
    monitor_hash     TEXT,
    monitor_changed_ts INTEGER,
    created_ts       INTEGER NOT NULL,
    updated_ts       INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_due ON jobs (state, enabled, next_due_ts);
CREATE TABLE IF NOT EXISTS attempts (
    id             TEXT PRIMARY KEY,
    job_id         TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    scheduled_ts   INTEGER NOT NULL,
    claimed_ts     INTEGER NOT NULL,
    status         TEXT NOT NULL
                   CHECK (status IN ('claimed', 'delivered', 'failed', 'missed')),
    missed_count   INTEGER NOT NULL DEFAULT 0,
    receipt_id     TEXT,
    error          TEXT,
    finished_ts    INTEGER
);
CREATE INDEX IF NOT EXISTS idx_attempts_job ON attempts (job_id, claimed_ts DESC);
CREATE TABLE IF NOT EXISTS delegations (
    id            TEXT PRIMARY KEY,
    prompt        TEXT NOT NULL,
    parent_session TEXT,
    child_session_id TEXT,
    state         TEXT NOT NULL
                  CHECK (state IN ('pending', 'running', 'done', 'failed', 'cancelled')),
    result_text   TEXT,
    error         TEXT,
    created_ts    INTEGER NOT NULL,
    started_ts    INTEGER,
    finished_ts   INTEGER,
    goal          TEXT,
    context       TEXT,
    toolsets_json TEXT,
    model         TEXT,
    provider      TEXT,
    endpoint_sha256 TEXT,
    route_json    TEXT,
    cwd           TEXT,
    claim_owner   TEXT,
    claim_expires_ts INTEGER,
    subagent_id   TEXT,
    root_session  TEXT,
    writer_lock_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_delegations_state ON delegations (state, created_ts);
";

/// Job lifecycle state (Python `state` values we emit).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Scheduled,
    Paused,
    Completed,
    Error,
}

impl JobState {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Scheduled => "scheduled",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Error => "error",
        }
    }
    fn from_str(s: &str) -> Self {
        match s {
            "paused" => Self::Paused,
            "completed" => Self::Completed,
            "error" => Self::Error,
            _ => Self::Scheduled,
        }
    }
}

/// One stored job row (snapshot as last read).
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub id: String,
    pub name: Option<String>,
    pub schedule: Schedule,
    pub tz: String,
    /// Payload flavour (`"prompt"`, `"script"`, …); execution wiring is Wave 3.
    pub payload_kind: String,
    /// Payload body (prompt text for `prompt` jobs; delivered as-is by the ticker).
    pub payload: String,
    /// Delivery platform (`"telegram"`, `"local"`, …).
    pub platform: String,
    /// Platform-native destination (chat/channel id).
    pub target: String,
    /// Next due instant (unix seconds); `None` when paused-at-create terminal.
    pub next_due_ts: Option<i64>,
    pub enabled: bool,
    pub state: JobState,
    pub claim_token: Option<String>,
    pub claim_owner: Option<String>,
    pub claim_expires_ts: Option<i64>,
    pub last_run_ts: Option<i64>,
    pub last_status: Option<String>,
    pub repeat_times: Option<i64>,
    pub repeat_completed: i64,
    pub grace_minutes: Option<i64>,
    pub catch_up: Option<bool>,
    /// Skill names preloaded (in order) before every run of this job
    /// (Python `skills` list); empty for ordinary prompt jobs.
    pub skills: Vec<String>,
    /// Pre-run script path (Python `script` field), resolved against
    /// `<home>/scripts/` at run time. `None` for ordinary prompt jobs.
    /// Legacy rows stored the path in `payload` with
    /// `payload_kind = "script"`; [`job_from_row`] surfaces that here.
    pub script: Option<String>,
    /// Absolute cwd for the script subprocess (Python `workdir`),
    /// validated at create/update, re-checked softly at run time.
    pub workdir: Option<String>,
    /// Optional Python interpreter for `.py` scripts (Python
    /// `interpreter`), validated at run time.
    pub interpreter: Option<String>,
    /// Script IS the job (Python `no_agent`): stdout is delivered
    /// verbatim and no model turn runs. Requires `script`.
    pub no_agent: bool,
    /// Pinned model (Python `model`); `None` follows profile config.
    pub model: Option<String>,
    /// Pinned provider (Python `provider`); `None` follows profile config.
    pub provider: Option<String>,
    /// Pinned base URL (Python `base_url`); `None` follows profile config.
    pub base_url: Option<String>,
    /// Pinned reasoning effort (Python `reasoning_effort`); `None`
    /// follows profile config. Read raw: the turn path handles
    /// invalid stored values.
    pub reasoning_effort: Option<String>,
    /// Cheap monitor source script under `<home>/scripts/` (Python
    /// `monitor_script`); mutually exclusive with `monitor_url`.
    pub monitor_script: Option<String>,
    /// Cheap monitor source URL (Python `monitor_url`); mutually
    /// exclusive with `monitor_script`.
    pub monitor_url: Option<String>,
    /// SHA-256 hex of the last agent-triggering monitor output
    /// (Python `monitor_state.last_output_hash`); `None` on first run.
    pub monitor_hash: Option<String>,
    /// Unix seconds of the last monitor change (Python
    /// `monitor_state.last_changed_at`).
    pub monitor_changed_ts: Option<i64>,
}

impl Job {
    /// True when this job carries a monitor source (Python
    /// `job_has_monitor`, `cron/monitor.py`).
    pub fn has_monitor(&self) -> bool {
        self.monitor_script
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || self
                .monitor_url
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
    }

    /// The per-job model/provider/base-url/effort pins as the
    /// pass-through struct the turn port consumes (Python
    /// `model`/`provider`/`base_url`/`reasoning_effort` job fields,
    /// `cron/jobs.py` create_job schema). The stored pin is
    /// validated here so every consumer shares one verdict; only a
    /// corrupt value warns (with the job id) and degrades to no pin.
    pub fn turn_overrides(&self) -> CronTurnOverrides {
        let reasoning_effort = match normalize_reasoning_effort(self.reasoning_effort.as_deref()) {
            Ok(level) => level,
            Err(e) => {
                eprintln!(
                    "hermes-agent cron: job '{}': invalid stored reasoning_effort ({e}) — ignoring the pin",
                    self.id
                );
                None
            }
        };
        CronTurnOverrides {
            model: self.model.clone(),
            provider: self.provider.clone(),
            base_url: self.base_url.clone(),
            reasoning_effort,
        }
    }
}

/// Per-job turn pins handed to the turn port (`model`/`provider`/
/// `base_url`/`reasoning_effort`). All-`None` is the ordinary
/// unpinned job: the port resolves model and provider from profile
/// config exactly as before.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CronTurnOverrides {
    pub model: Option<String>,
    pub provider: Option<String>,
    pub base_url: Option<String>,
    /// Validated effort pin (`None` unpinned or corrupt-stored).
    pub reasoning_effort: Option<String>,
}

impl CronTurnOverrides {
    /// True when no pin is set (ordinary profile-resolved turn).
    pub fn is_empty(&self) -> bool {
        self.model.is_none()
            && self.provider.is_none()
            && self.base_url.is_none()
            && self.reasoning_effort.is_none()
    }
}

/// Input for [`CronStore::create_job`]. Defaults match Python: enabled,
/// `payload_kind = "prompt"`, `platform = "local"`, tz `UTC` (callers pin
/// real zones), forever repeat for recurring schedules.
#[derive(Debug, Clone)]
pub struct NewJob {
    /// Explicit id (12-hex in Python); minted when `None`.
    pub id: Option<String>,
    pub name: Option<String>,
    pub schedule: Schedule,
    pub tz: String,
    pub payload_kind: String,
    pub payload: String,
    pub platform: String,
    pub target: String,
    pub enabled: bool,
    /// Finite fire budget; `None` = forever (recurring) / single fire (once).
    pub repeat_times: Option<i64>,
    /// Per-job grace override in minutes (`0` = never catch up past grace).
    pub grace_minutes: Option<i64>,
    /// Per-job catch-up opt-in/out; `None` = Python default resolution.
    pub catch_up: Option<bool>,
    /// Skills to preload per run; canonicalized on create
    /// (trim, drop empties, dedupe preserving order).
    pub skills: Vec<String>,
    /// Pre-run script path under `<home>/scripts/` (Python `script`).
    pub script: Option<String>,
    /// Absolute script cwd (Python `workdir`); validated at create.
    pub workdir: Option<String>,
    /// Optional Python for `.py` scripts (Python `interpreter`).
    pub interpreter: Option<String>,
    /// Deliver script stdout verbatim, run no model (Python `no_agent`).
    pub no_agent: bool,
    /// Pinned model (Python `model`); trimmed, blank clears to `None`.
    pub model: Option<String>,
    /// Pinned provider (Python `provider`); trimmed, blank -> `None`.
    pub provider: Option<String>,
    /// Pinned base URL (Python `base_url`); trimmed, blank -> `None`.
    pub base_url: Option<String>,
    /// Pinned reasoning effort (Python `reasoning_effort`); spelling
    /// validated at create, blank clears to `None`.
    pub reasoning_effort: Option<String>,
    /// Monitor source script (Python `monitor_script`).
    pub monitor_script: Option<String>,
    /// Monitor source URL (Python `monitor_url`).
    pub monitor_url: Option<String>,
}

impl NewJob {
    /// Minimal prompt job: local delivery, UTC, enabled, forever/single.
    pub fn prompt(schedule: Schedule, payload: impl Into<String>) -> Self {
        Self {
            id: None,
            name: None,
            schedule,
            tz: "UTC".into(),
            payload_kind: "prompt".into(),
            payload: payload.into(),
            platform: "local".into(),
            target: String::new(),
            enabled: true,
            repeat_times: None,
            grace_minutes: None,
            catch_up: None,
            skills: Vec::new(),
            script: None,
            workdir: None,
            interpreter: None,
            no_agent: false,
            model: None,
            provider: None,
            base_url: None,
            reasoning_effort: None,
            monitor_script: None,
            monitor_url: None,
        }
    }

    /// Script-only job (Python `no_agent=True`): the script under
    /// `<home>/scripts/` IS the job; its stdout is the delivered report.
    pub fn script_only(schedule: Schedule, script: impl Into<String>) -> Self {
        let mut job = Self::prompt(schedule, String::new());
        job.script = Some(script.into());
        job.no_agent = true;
        job
    }
}

/// Trim-and-drop-empty normalization for the optional text job fields
/// (Python `_normalize_job_optional_text`, `cron/jobs.py`).
fn normalize_optional_text(value: &Option<String>) -> Option<String> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Valid per-job reasoning pins (upstream `VALID_REASONING_EFFORTS`
/// plus `none`).
const REASONING_EFFORT_LEVELS: [&str; 8] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

/// Spelling-only validation for the per-job reasoning pin (upstream
/// `cron/jobs.py::_normalize_reasoning_effort` via
/// `parse_reasoning_effort`): trim and lowercase; blank or absent
/// means no pin; `false` and `disabled` map to `none`. Model
/// capability is deliberately unchecked (unknowable at create time;
/// transports clamp at send).
pub fn normalize_reasoning_effort(value: Option<&str>) -> CronResult<Option<String>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let text = raw.trim().to_lowercase();
    if text.is_empty() {
        return Ok(None);
    }
    if text == "false" || text == "disabled" {
        return Ok(Some("none".to_owned()));
    }
    if REASONING_EFFORT_LEVELS.contains(&text.as_str()) {
        return Ok(Some(text));
    }
    Err(CronError::InvalidSchedule(format!(
        "Invalid reasoning_effort {raw:?}. Valid levels: none, minimal, low, medium, high, \
         xhigh, max, ultra (empty string clears the override)."
    )))
}

/// Expand a leading `~` (or `~/`) against `$HOME`. `~user` forms are
/// refused: there is no user-database lookup here, and silently using
/// the current home for another user's path would be wrong.
fn expand_tilde(raw: &str) -> CronResult<PathBuf> {
    if raw == "~" || raw.starts_with("~/") {
        let home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .ok_or_else(|| {
                CronError::InvalidSchedule(format!("cannot expand {raw:?}: HOME is not set"))
            })?;
        let mut path = PathBuf::from(home);
        if raw.len() > 1 {
            path.push(&raw[2..]);
        }
        Ok(path)
    } else if raw.starts_with('~') {
        Err(CronError::InvalidSchedule(format!(
            "cannot expand {raw:?}: only '~' and '~/...' are supported"
        )))
    } else {
        Ok(PathBuf::from(raw))
    }
}

/// Validate + canonicalize a job `workdir` (Python `_normalize_workdir`,
/// `cron/jobs.py`): `~` expands, relative paths are rejected (cron runs
/// detached from any cwd), and the path must exist as a directory NOW.
/// Run time deliberately does not re-require it (the script runner
/// falls back to the scripts-dir parent with the configured path gone).
fn normalize_workdir(value: &Option<String>) -> CronResult<Option<String>> {
    let Some(raw) = normalize_optional_text(value) else {
        return Ok(None);
    };
    let expanded = expand_tilde(&raw)?;
    if !expanded.is_absolute() {
        return Err(CronError::InvalidSchedule(format!(
            "Cron workdir must be an absolute path (got {raw:?}). \
             Cron jobs run detached from any shell cwd, so relative paths are ambiguous."
        )));
    }
    let resolved = expanded.canonicalize().map_err(|e| {
        CronError::InvalidSchedule(format!(
            "Cron workdir does not exist: {}: {e}",
            expanded.display()
        ))
    })?;
    if !resolved.is_dir() {
        return Err(CronError::InvalidSchedule(format!(
            "Cron workdir is not a directory: {}",
            resolved.display()
        )));
    }
    Ok(Some(resolved.to_string_lossy().into_owned()))
}

/// Create/update invariant for the `script` field (Python
/// `_script_is_command_line`, `cron/jobs_invariants.py`): a value with
/// whitespace is a shell command line (`echo hi`), not a path. Upstream
/// additionally allowlists a whitespace-bearing name that resolves to
/// a real file under the profile scripts dir; the store has no home
/// context to resolve against, so spaced filenames are refused here
/// and reported instead of stored unresolvable.
/// Monitor-mode invariants (Python `_validate_job_mode_invariants`,
/// `cron/jobs_invariants.py`): exactly one monitor source, never
/// combined with `no_agent` (the point of a monitor is to suppress
/// or wake the AGENT on change).
fn validate_monitor_invariants(
    monitor_script: &Option<String>,
    monitor_url: &Option<String>,
    no_agent: bool,
) -> CronResult<()> {
    let has_script = monitor_script
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());
    let has_url = monitor_url.as_deref().is_some_and(|s| !s.trim().is_empty());
    if has_script && has_url {
        return Err(CronError::InvalidSchedule(
            "monitor_script and monitor_url are mutually exclusive — a job \
             can only have one monitor source."
                .into(),
        ));
    }
    if (has_script || has_url) && no_agent {
        return Err(CronError::InvalidSchedule(
            "monitor_script/monitor_url cannot be combined with no_agent=True — \
             the whole point of a monitor job is to suppress or wake the AGENT \
             based on source changes. Use a plain no_agent script job instead."
                .into(),
        ));
    }
    Ok(())
}

/// SHA-256 hex of one monitor output (Python `hash_monitor_output`,
/// `cron/monitor.py`): exact UTF-8 bytes, no normalization.
pub fn monitor_output_hash(output: &str) -> String {
    crate::delegate::sha256_hex(output.as_bytes())
}

fn validate_script_field(script: &Option<String>) -> CronResult<()> {
    if let Some(script) = script
        && script.chars().any(char::is_whitespace)
    {
        return Err(CronError::InvalidSchedule(format!(
            "script must name a file under the profile scripts directory (e.g. 'watchdog.sh'), \
             not a shell command line: {script:?} has whitespace. Write the command into a \
             script file there and pass its filename."
        )));
    }
    Ok(())
}

/// Canonicalize a skill-name list (Python `cron/jobs.py`
/// `_normalize_skill_list`): trim each name, drop empties, dedupe
/// preserving first-seen order.
pub fn canonical_skill_names(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for name in names {
        let trimmed = name.trim();
        if !trimmed.is_empty() && !out.iter().any(|n| n == trimmed) {
            out.push(trimmed.to_owned());
        }
    }
    out
}

/// Patch for [`CronStore::update_job`] (Python `update_job` updates
/// dict). Outer `None` = field untouched. `Some(vec![])` skills
/// clears the list; `Some(None)` on the nullable knobs clears them
/// back to the default. A blank `name` is a no-op (upstream).
#[derive(Debug, Clone, Default)]
pub struct JobPatch {
    pub name: Option<String>,
    pub schedule: Option<Schedule>,
    pub tz: Option<String>,
    pub payload: Option<String>,
    pub platform: Option<String>,
    pub target: Option<String>,
    pub skills: Option<Vec<String>>,
    /// `Some(Some(n))` sets the finite fire budget; `Some(None)`
    /// clears it back to forever/single default.
    pub repeat_times: Option<Option<i64>>,
    pub grace_minutes: Option<Option<i64>>,
    pub catch_up: Option<Option<bool>>,
    /// `Some(Some(path))` sets the pre-run script; `Some(None)` clears it.
    pub script: Option<Option<String>>,
    /// `Some(Some(path))` sets the script cwd; `Some(None)` clears it.
    pub workdir: Option<Option<String>>,
    /// `Some(Some(path))` sets the `.py` interpreter; `Some(None)` clears.
    pub interpreter: Option<Option<String>>,
    /// `Some(true)` makes the script the job (requires a script).
    pub no_agent: Option<bool>,
    /// `Some(Some(text))` pins the model; `Some(None)` unpins it.
    pub model: Option<Option<String>>,
    /// `Some(Some(text))` pins the provider; `Some(None)` unpins it.
    pub provider: Option<Option<String>>,
    /// `Some(Some(text))` pins the base URL; `Some(None)` unpins it.
    pub base_url: Option<Option<String>>,
    /// `Some(Some(level))` pins the reasoning effort (spelling
    /// validated); `Some(None)` — or a blank level — clears it.
    pub reasoning_effort: Option<Option<String>>,
    /// `Some(Some(path))` sets the monitor script; `Some(None)` clears.
    pub monitor_script: Option<Option<String>>,
    /// `Some(Some(url))` sets the monitor URL; `Some(None)` clears.
    pub monitor_url: Option<Option<String>>,
    /// `Some(true)` resumes (paused -> scheduled, stored slot kept);
    /// `Some(false)` pauses.
    pub enabled: Option<bool>,
}

/// A won claim: carries the per-claim token (the fence for finish/heartbeat),
/// the pre-advance job snapshot, and the ledger attempt id already persisted.
#[derive(Debug, Clone)]
pub struct ClaimedJob {
    pub job: Job,
    pub token: String,
    pub attempt_id: String,
    /// The slot instant this fire covers (the stored `next_due_ts` at claim).
    pub scheduled_ts: i64,
    /// Collapsed/skipped slots booked on the attempt (fire: slots-1, miss: slots).
    pub missed_count: i64,
    /// `false` when the missed-run policy books the attempt as missed and
    /// skips the fire entirely (claim already settled in the claim txn).
    pub fire: bool,
    /// `next_due_ts` as the claim transaction left it (recurring jobs
    /// advance past `now` at claim; manual/once claims keep the stored
    /// slot). [`CronStore::release_claim_if_unchanged`] compares the
    /// live row against this so an operator schedule edit made while
    /// the claim was held is never overwritten by a slot restore.
    pub advanced_next_due_ts: Option<i64>,
}

/// Stable FNV-1a fingerprint of everything an operator edit can change
/// that a run depends on or that owns the stored slot: schedule shape,
/// zone, payload kind/body, delivery platform/target, enablement,
/// repeat/grace/catch-up knobs, and skills. Claim-owned fields
/// (token/owner/lease) and run stamps are deliberately excluded —
/// the claim transaction itself moves `next_due_ts`, which callers
/// compare separately. Two snapshots fingerprint equal only when no
/// operator edit landed between them.
pub fn schedule_payload_fingerprint(job: &Job) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    fn mix(hash: u64, bytes: &[u8]) -> u64 {
        bytes
            .iter()
            .fold(hash, |h, b| (h ^ u64::from(*b)).wrapping_mul(PRIME))
    }
    fn mix_str(hash: u64, value: &str) -> u64 {
        mix(
            mix(hash, &(value.len() as u64).to_le_bytes()),
            value.as_bytes(),
        )
    }
    fn mix_opt(hash: u64, value: Option<i64>) -> u64 {
        match value {
            Some(v) => mix(mix(hash, b"s"), &v.to_le_bytes()),
            None => mix(hash, b"n"),
        }
    }
    let mut hash = OFFSET;
    hash = match &job.schedule {
        Schedule::Cron { expr } => mix_str(mix(hash, b"cron"), expr),
        Schedule::Interval { minutes } => mix_opt(mix(hash, b"interval"), Some(*minutes)),
        Schedule::Once { run_at_ts } => mix_opt(mix(hash, b"once"), Some(*run_at_ts)),
    };
    hash = mix_str(hash, &job.tz);
    hash = mix_str(hash, &job.payload_kind);
    hash = mix_str(hash, &job.payload);
    hash = mix_str(hash, &job.platform);
    hash = mix_str(hash, &job.target);
    hash = mix(hash, &[u8::from(job.enabled)]);
    hash = mix_opt(hash, job.repeat_times);
    hash = mix_opt(hash, job.grace_minutes);
    hash = mix(
        hash,
        &[match job.catch_up {
            Some(true) => 1,
            Some(false) => 2,
            None => 0,
        }],
    );
    hash = mix(hash, &(job.skills.len() as u64).to_le_bytes());
    for skill in &job.skills {
        hash = mix_str(hash, skill);
    }
    fn mix_opt_str(hash: u64, value: &Option<String>) -> u64 {
        match value {
            Some(v) => mix_str(mix(hash, b"s"), v),
            None => mix(hash, b"n"),
        }
    }
    hash = mix_opt_str(hash, &job.script);
    hash = mix_opt_str(hash, &job.workdir);
    hash = mix_opt_str(hash, &job.interpreter);
    hash = mix(hash, &[u8::from(job.no_agent)]);
    hash = mix_opt_str(hash, &job.model);
    hash = mix_opt_str(hash, &job.provider);
    hash = mix_opt_str(hash, &job.base_url);
    hash = mix_opt_str(hash, &job.reasoning_effort);
    // Monitor sources are operator edits (a changed source must
    // re-assemble); the runtime hash stamp is deliberately excluded.
    hash = mix_opt_str(hash, &job.monitor_script);
    hash = mix_opt_str(hash, &job.monitor_url);
    hash
}

/// One row of the attempts ledger (the durable audit of every fire).
#[derive(Debug, Clone, PartialEq)]
pub struct Attempt {
    pub id: String,
    pub job_id: String,
    pub scheduled_ts: i64,
    pub claimed_ts: i64,
    pub status: String,
    pub missed_count: i64,
    pub receipt_id: Option<String>,
    pub error: Option<String>,
    pub finished_ts: Option<i64>,
}

/// Sole writer holder for one owned `cron.db` file.
///
/// Holds the single writer connection behind a mutex and an exclusive
/// owned exclusive flock on the `<db>.writer.lock` sidecar for its lifetime,
/// so a second process cannot open the same file as a writer.
pub struct CronStore {
    path: PathBuf,
    conn: Mutex<Connection>,
    pub(crate) active_delegations: Mutex<HashMap<String, CancellationToken>>,
    writer_lock_id: String,
    _writer_lock: OwnedWriterLock,
}

/// Owned writer lock: owns the lock sidecar `File` itself and
/// the kernel flock on it — no borrowed guard, no transmute.
/// `Drop` issues `LOCK_UN`, then the fd closes. Dropping the
/// store therefore unlocks and closes exactly one fd.
struct OwnedWriterLock {
    file: File,
}

#[cfg(unix)]
fn flock_exclusive_nb(file: &File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: `flock` on a valid owned fd; the lock state lives
    // in the kernel keyed by this open file description.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
fn flock_exclusive_nb(_file: &File) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "exclusive writer locks require Unix flock; refusing to open the store unlocked",
    ))
}

#[cfg(unix)]
fn flock_unlock(file: &File) {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: valid owned fd (see `flock_exclusive_nb`).
    let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
}

#[cfg(not(unix))]
fn flock_unlock(_file: &File) {}

/// Stamp this process's PID into the lock file (best-effort, the
/// flock is already held) so a contender can name the holder.
fn record_lock_pid(file: &File) {
    use std::io::{Seek, SeekFrom, Write as _};
    let mut view: &File = file;
    if view.seek(SeekFrom::Start(0)).is_ok() {
        let _ = view.set_len(0);
        let _ = write!(view, "{}", std::process::id());
    }
}

/// Read the holder PID stamped in a lock file, if parsable.
fn read_lock_pid(lock_path: &Path) -> Option<String> {
    use std::io::Read as _;
    let mut file = File::open(lock_path).ok()?;
    let mut contents = String::new();
    file.read_to_string(&mut contents).ok()?;
    let pid = contents.split_whitespace().next()?;
    pid.parse::<u32>().ok()?;
    Some(pid.to_owned())
}

/// Interactive mutations give a short-lived writer time to finish.
const INTERACTIVE_WRITER_WAIT: std::time::Duration = std::time::Duration::from_secs(5);
const WRITER_POLL: std::time::Duration = std::time::Duration::from_millis(50);

impl OwnedWriterLock {
    /// The inode is pinned by this file descriptor for the life of the
    /// flock, so it cannot be recycled while a task holds this lease.
    #[cfg(unix)]
    fn identity(&self) -> CronResult<String> {
        use std::os::unix::fs::MetadataExt as _;
        let meta = self.file.metadata()?;
        Ok(format!("{}:{}", meta.dev(), meta.ino()))
    }

    #[cfg(not(unix))]
    fn identity(&self) -> CronResult<String> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "exclusive writer locks require Unix flock",
        )
        .into())
    }

    fn acquire(
        file: File,
        db_path: &Path,
        lock_path: &Path,
        wait: Option<std::time::Duration>,
    ) -> CronResult<Self> {
        let started = std::time::Instant::now();
        loop {
            match flock_exclusive_nb(&file) {
                Ok(()) => {
                    record_lock_pid(&file);
                    return Ok(Self { file });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    let delay = wait
                        .map(|limit| limit.saturating_sub(started.elapsed()).min(WRITER_POLL))
                        .unwrap_or(WRITER_POLL);
                    if !delay.is_zero() {
                        std::thread::sleep(delay);
                        continue;
                    }
                    let pid = read_lock_pid(lock_path);
                    let this_pid = std::process::id().to_string();
                    let advice = if pid.as_deref() == Some(this_pid.as_str()) {
                        format!(
                            "this process (pid {this_pid}); wait for its active cron or delegation work to finish, then retry"
                        )
                    } else {
                        let holder = pid
                            .map(|pid| format!(" (held by pid {pid})"))
                            .unwrap_or_default();
                        format!(
                            "another process{holder}; close that Hermes process or wait for it to exit, then retry"
                        )
                    };
                    return Err(CronError::WriterBusy(
                        format!("cron writer lock for {}", db_path.display()),
                        format!("writer lock {} is held by {advice}", lock_path.display()),
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Drop for OwnedWriterLock {
    fn drop(&mut self) {
        flock_unlock(&self.file);
    }
}

/// Public owned writer-lock guard for coordinating with a live
/// store holder without opening the database (e.g. the staged
/// import publish holds this on the live `cron.db` lock while
/// swapping files, so a ticker either refuses honestly before
/// the swap or waits in `CronStore::open` until it completes).
/// Dropping the guard unlocks; the lock file is never unlinked.
pub struct WriterLockGuard {
    _inner: OwnedWriterLock,
}

/// `<db>.writer.lock` sidecar path for `db_path` (the same lock
/// file [`CronStore::open`] flocks).
pub fn cron_writer_lock_path(db_path: &Path) -> PathBuf {
    writer_lock_path(db_path)
}

/// Try to take the exclusive writer lock for the `cron.db` at
/// `db_path` without opening any database (no migrations, no
/// WAL touch). Fails naming the holder when a live store holds
/// the lock; the database files are untouched on failure.
pub fn try_acquire_writer_lock(db_path: &Path) -> CronResult<WriterLockGuard> {
    if let Some(parent) = db_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let lock_path = writer_lock_path(db_path);
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)?;
    Ok(WriterLockGuard {
        _inner: OwnedWriterLock::acquire(
            lock_file,
            db_path,
            &lock_path,
            Some(std::time::Duration::ZERO),
        )?,
    })
}

/// `<db>.writer.lock` sidecar path next to the database file.
fn writer_lock_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "cron.db".into());
    path.with_file_name(format!("{file_name}.writer.lock"))
}

fn now_ts(now: &Zoned) -> i64 {
    now.timestamp().as_second()
}

fn mint_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

/// Job ids double as a single path component under
/// `<home>/cron/output/<job_id>/…`, so the store boundary admits
/// only ids that are exactly one safe component: 1–64 chars of
/// `[A-Za-z0-9_-]`. Anything else (separators, `..`, leading dots)
/// is refused at create time rather than escaping the output root
/// at delivery time. Minted ids (12 hex) always pass.
pub fn validate_job_id(id: &str) -> CronResult<()> {
    let valid = !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if valid {
        Ok(())
    } else {
        Err(CronError::InvalidSchedule(format!(
            "job id {id:?} must be 1-64 characters of [A-Za-z0-9_-]"
        )))
    }
}

const JOB_COLUMNS: &str = "id, name, kind, expr, interval_minutes, run_at_ts, tz, \
    payload_kind, payload, platform, target, next_due_ts, enabled, state, \
    claim_token, claim_owner, claim_expires_ts, last_run_ts, last_status, \
    repeat_times, repeat_completed, grace_minutes, catch_up, skills, \
    script, workdir, interpreter, no_agent, model, provider, base_url, \
    reasoning_effort, monitor_script, monitor_url, monitor_hash, monitor_changed_ts";

const DELEGATION_COLUMNS: &str = "id, prompt, parent_session, state, result_text, error, \
    created_ts, started_ts, finished_ts, child_session_id, goal, context, toolsets_json, \
    model, provider, endpoint_sha256, route_json, cwd, claim_owner, subagent_id, root_session, \
    claim_expires_ts";
const RUNNABLE_JOBS: &str = "enabled = 1 AND state = 'scheduled'";
const DUE_JOBS: &str = "enabled = 1 AND state = 'scheduled' \
    AND next_due_ts IS NOT NULL AND next_due_ts <= ?1 \
    AND (claim_token IS NULL OR claim_expires_ts IS NULL OR claim_expires_ts <= ?1)";

/// Column index of `skills` in [`JOB_COLUMNS`] (parse-error reporting).
const SKILLS_COLUMN_INDEX: usize = 23;

/// Default attempt error when a claim cancel carries no reason.
const DEFAULT_CANCEL_REASON: &str = "cancelled on request";
/// Cap on the stored cancel reason (attempt error text).
const CANCEL_REASON_MAX_CHARS: usize = 500;

fn skills_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Vec<String>> {
    let text: String = row.get("skills")?;
    serde_json::from_str::<Vec<String>>(&text).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(
            SKILLS_COLUMN_INDEX,
            rusqlite::types::Type::Text,
            Box::new(e),
        )
    })
}

fn job_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Job> {
    let kind: String = row.get("kind")?;
    let schedule = match kind.as_str() {
        "cron" => Schedule::Cron {
            expr: row.get::<_, Option<String>>("expr")?.unwrap_or_default(),
        },
        "interval" => Schedule::Interval {
            minutes: row.get::<_, Option<i64>>("interval_minutes")?.unwrap_or(0),
        },
        _ => Schedule::Once {
            run_at_ts: row.get::<_, Option<i64>>("run_at_ts")?.unwrap_or(0),
        },
    };
    let payload_kind: String = row.get("payload_kind")?;
    let payload: String = row.get("payload")?;
    // Legacy compatibility: pre-script-column rows stored the script
    // path as the payload of a `payload_kind = "script"` job. Surface
    // it as `script` so the runner executes it instead of treating
    // the path text as a prompt.
    let script: Option<String> = row.get::<_, Option<String>>("script")?.or_else(|| {
        if payload_kind == "script" && !payload.trim().is_empty() {
            Some(payload.clone())
        } else {
            None
        }
    });
    Ok(Job {
        id: row.get("id")?,
        name: row.get("name")?,
        schedule,
        tz: row.get("tz")?,
        payload_kind,
        payload,
        platform: row.get("platform")?,
        target: row.get("target")?,
        next_due_ts: row.get("next_due_ts")?,
        enabled: row.get::<_, i64>("enabled")? != 0,
        state: JobState::from_str(&row.get::<_, String>("state")?),
        claim_token: row.get("claim_token")?,
        claim_owner: row.get("claim_owner")?,
        claim_expires_ts: row.get("claim_expires_ts")?,
        last_run_ts: row.get("last_run_ts")?,
        last_status: row.get("last_status")?,
        repeat_times: row.get("repeat_times")?,
        repeat_completed: row.get("repeat_completed")?,
        grace_minutes: row.get("grace_minutes")?,
        catch_up: row.get::<_, Option<i64>>("catch_up")?.map(|v| v != 0),
        skills: skills_from_row(row)?,
        script,
        workdir: row.get("workdir")?,
        interpreter: row.get("interpreter")?,
        no_agent: row.get::<_, i64>("no_agent")? != 0,
        model: row.get("model")?,
        provider: row.get("provider")?,
        base_url: row.get("base_url")?,
        reasoning_effort: row.get("reasoning_effort")?,
        monitor_script: row.get("monitor_script")?,
        monitor_url: row.get("monitor_url")?,
        monitor_hash: row.get("monitor_hash")?,
        monitor_changed_ts: row.get("monitor_changed_ts")?,
    })
}

/// Never-create access to the owned cron database. SQLite reads through WAL
/// while a writer is live. This connection never acquires the writer flock,
/// migrates the schema, or settles work.
pub struct CronReader {
    conn: Option<Connection>,
}

impl CronReader {
    /// Open an existing database read-only. A missing file reads as empty.
    pub fn open(path: &Path) -> CronResult<Self> {
        match path.symlink_metadata() {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self { conn: None });
            }
            Err(error) => return Err(error.into()),
            Ok(_) => {}
        }
        let resolved = guard_cron_db_path(path)?;
        let conn = Connection::open_with_flags(
            &resolved,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        verify_opened_cron_db_identity(&conn, &resolved)?;
        Ok(Self { conn: Some(conn) })
    }

    /// Fetch one job by id.
    pub fn get_job(&self, id: &str) -> CronResult<Option<Job>> {
        let Some((conn, columns)) = self.job_columns()? else {
            return Ok(None);
        };
        get_job_on(conn, &columns, id)
    }

    /// Resolve an exact id or an unambiguous case-insensitive name.
    pub fn resolve_job_ref(&self, token: &str) -> CronResult<Option<Job>> {
        if let Some(job) = self.get_job(token)? {
            return Ok(Some(job));
        }
        resolve_job_name(token, self.list_jobs()?)
    }

    /// All jobs, oldest due first (nulls last), then id for stability.
    pub fn list_jobs(&self) -> CronResult<Vec<Job>> {
        self.jobs_where("1", [])
    }

    /// All enabled, scheduled jobs.
    pub fn list_runnable_jobs(&self) -> CronResult<Vec<Job>> {
        self.jobs_where(RUNNABLE_JOBS, [])
    }

    pub(crate) fn due_jobs(&self, now: &Zoned) -> CronResult<Vec<Job>> {
        self.jobs_where(DUE_JOBS, [now_ts(now)])
    }

    fn jobs_where(&self, predicate: &str, params: impl Params) -> CronResult<Vec<Job>> {
        let Some((conn, columns)) = self.job_columns()? else {
            return Ok(Vec::new());
        };
        list_jobs_on(conn, &columns, predicate, params)
    }

    fn job_columns(&self) -> CronResult<Option<(&Connection, String)>> {
        self.project_columns("jobs", JOB_COLUMNS, |column, _| match column {
            "skills" => Some("'[]'"),
            "no_agent" => Some("0"),
            "script" | "workdir" | "interpreter" | "model" | "provider" | "base_url"
            | "reasoning_effort" | "monitor_script" | "monitor_url" | "monitor_hash"
            | "monitor_changed_ts" => Some("NULL"),
            _ => None,
        })
    }

    /// All delegation rows, newest first.
    pub fn list_delegations(&self) -> CronResult<Vec<DelegationRecord>> {
        let Some((conn, columns)) = self.delegation_columns()? else {
            return Ok(Vec::new());
        };
        list_delegations_on(conn, &columns)
    }

    /// Fetch a delegation by exact id, then by latest generation of a stable id.
    pub fn get_delegation(&self, id: &str) -> CronResult<Option<DelegationRecord>> {
        let Some((conn, columns)) = self.delegation_columns()? else {
            return Ok(None);
        };
        get_delegation_on(conn, &columns, id)
    }

    fn delegation_columns(&self) -> CronResult<Option<(&Connection, String)>> {
        self.project_columns("delegations", DELEGATION_COLUMNS, |_, index| {
            // All columns after finished_ts were introduced by migrations.
            (index > 8).then_some("NULL")
        })
    }

    /// Project migration defaults without ALTER TABLE. Identifiers come
    /// only from the static column lists, never from schema data or inputs.
    fn project_columns(
        &self,
        table: &str,
        columns: &str,
        default: impl Fn(&str, usize) -> Option<&'static str>,
    ) -> CronResult<Option<(&Connection, String)>> {
        let Some(conn) = &self.conn else {
            return Ok(None);
        };
        let present: std::collections::HashSet<String> = conn
            .prepare("SELECT name FROM pragma_table_info(?1)")?
            .query_map([table], |row| row.get(0))?
            .collect::<Result<_, _>>()?;
        if present.is_empty() {
            return Ok(None);
        }
        let projection = columns
            .split(',')
            .map(str::trim)
            .enumerate()
            .map(|(index, name)| {
                if !present.contains(name)
                    && let Some(value) = default(name, index)
                {
                    return format!("{value} AS {name}");
                }
                name.to_owned()
            })
            .collect::<Vec<_>>()
            .join(", ");
        Ok(Some((conn, projection)))
    }
}

fn resolve_job_name(token: &str, jobs: Vec<Job>) -> CronResult<Option<Job>> {
    let needle = token.trim().to_lowercase();
    let matches: Vec<Job> = jobs
        .into_iter()
        .filter(|job| {
            job.name
                .as_deref()
                .is_some_and(|name| name.trim().to_lowercase() == needle)
        })
        .collect();
    match matches.len() {
        0 => Ok(None),
        1 => Ok(matches.into_iter().next()),
        _ => Err(CronError::InvalidState(
            format!("job reference {token:?}"),
            format!(
                "ambiguous job name; matches: {}",
                matches
                    .iter()
                    .map(|job| job.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
    }
}

fn get_job_on(conn: &Connection, columns: &str, id: &str) -> CronResult<Option<Job>> {
    let sql = format!("SELECT {columns} FROM jobs WHERE id = ?1");
    Ok(conn.query_row(&sql, [id], job_from_row).optional()?)
}

fn list_jobs_on(
    conn: &Connection,
    columns: &str,
    predicate: &str,
    params: impl Params,
) -> CronResult<Vec<Job>> {
    let sql = format!(
        "SELECT {columns} FROM jobs WHERE {predicate} \
         ORDER BY next_due_ts IS NULL, next_due_ts, id"
    );
    let mut stmt = conn.prepare(&sql)?;
    Ok(stmt
        .query_map(params, job_from_row)?
        .collect::<Result<_, _>>()?)
}

fn get_delegation_on(
    conn: &Connection,
    columns: &str,
    id: &str,
) -> CronResult<Option<DelegationRecord>> {
    let exact = format!("SELECT {columns} FROM delegations WHERE id = ?1");
    if let Some(record) = conn
        .query_row(&exact, [id], delegation_from_row)
        .optional()?
    {
        return Ok(Some(record));
    }
    // Resolve subagent_id from the projection so schemas predating the
    // column use a NULL alias and have no stable-id matches.
    let latest = format!(
        "SELECT * FROM (SELECT {columns}, rowid AS generation FROM delegations) \
         WHERE subagent_id = ?1 ORDER BY generation DESC LIMIT 1"
    );
    Ok(conn
        .query_row(&latest, [id], delegation_from_row)
        .optional()?)
}

fn list_delegations_on(conn: &Connection, columns: &str) -> CronResult<Vec<DelegationRecord>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {columns} FROM delegations ORDER BY rowid DESC"
    ))?;
    Ok(stmt
        .query_map([], delegation_from_row)?
        .collect::<Result<_, _>>()?)
}

const SETTLE_INTERRUPTED_DELEGATIONS: &str = "UPDATE delegations SET state = 'failed', finished_ts = ?1, \
     error = 'delegation interrupted before its result was saved', \
     claim_owner = NULL, claim_expires_ts = NULL \
     WHERE state IN ('pending', 'running')";

fn harden_cron_connection(conn: &Connection) -> CronResult<()> {
    let triggers_enabled = conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_ENABLE_TRIGGER,
        false,
    )?;
    if triggers_enabled {
        return Err(CronError::InvalidState(
            "sqlite triggers".into(),
            "SQLite refused to disable triggers for cron database".into(),
        ));
    }
    conn.execute_batch("PRAGMA trusted_schema = OFF;")?;
    let trusted: i64 = conn.query_row("PRAGMA trusted_schema", [], |row| row.get(0))?;
    if trusted != 0 {
        return Err(CronError::InvalidState(
            "trusted_schema".into(),
            "SQLite refused to disable trusted_schema for cron database".into(),
        ));
    }
    Ok(())
}

/// Refuse any SQLite trigger defined in a `cron.db` schema. The
/// `hermes-cron` schema defines zero triggers, so any trigger present
/// is untrusted (for example, an imported trigger that re-enables jobs
/// during `--routines-paused` restore).
pub fn reject_cron_triggers(conn: &Connection) -> CronResult<()> {
    let mut stmt =
        conn.prepare("SELECT name FROM sqlite_schema WHERE type = 'trigger' ORDER BY name")?;
    let triggers: Vec<String> = stmt
        .query_map([], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    if !triggers.is_empty() {
        return Err(CronError::InvalidState(
            "sqlite triggers".into(),
            format!(
                "cron database contains disallowed SQLite trigger(s): {}",
                triggers.join(", ")
            ),
        ));
    }
    Ok(())
}

/// Open an offline `cron.db` candidate read-only (with triggers and
/// `trusted_schema` disabled and symlinks refused) and fail closed if
/// its schema contains any SQLite triggers.
pub fn validate_imported_cron_db(path: &Path) -> CronResult<()> {
    let leaf = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing database filename",
        )
    })?;
    let conn = Connection::open_with_flags(
        canonical_parent_dir_cron(path)?.join(leaf),
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    conn.busy_timeout(std::time::Duration::ZERO)?;
    harden_cron_connection(&conn)?;
    reject_cron_triggers(&conn)?;
    Ok(())
}

fn open_cron_connection(path: &Path) -> CronResult<Connection> {
    let conn =
        Connection::open_with_flags(path, OpenFlags::default() | OpenFlags::SQLITE_OPEN_NOFOLLOW)?;
    verify_opened_cron_db_identity(&conn, path)?;
    harden_cron_connection(&conn)?;
    conn.execute_batch(
        "PRAGMA journal_mode=WAL;\
         PRAGMA foreign_keys=ON;\
         PRAGMA busy_timeout=5000;",
    )?;
    let mode: String = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("wal") {
        return Err(CronError::InvalidState(
            "journal_mode".into(),
            format!("journal_mode is {mode:?}, expected WAL"),
        ));
    }
    Ok(conn)
}

fn settle_legacy_delegations(path: &Path) -> CronResult<()> {
    let mut conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    verify_opened_cron_db_identity(&conn, path)?;
    harden_cron_connection(&conn)?;
    conn.busy_timeout(std::time::Duration::ZERO)?;
    conn.execute_batch("PRAGMA locking_mode=EXCLUSIVE")?;
    // The base runner retains both the flock and its initialized WAL
    // connection for the entire turn. A replacement lock file could
    // bypass the flock. Exclusive SQLite locking also conflicts with
    // an idle WAL connection, even outside a transaction.
    let tx = match conn.transaction_with_behavior(TransactionBehavior::Exclusive) {
        Ok(tx) => tx,
        Err(e) if e.sqlite_error_code() == Some(rusqlite::ErrorCode::DatabaseBusy) => {
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    tx.execute(
        &format!("{SETTLE_INTERRUPTED_DELEGATIONS} AND writer_lock_id IS NULL"),
        [now_ts(&Zoned::now())],
    )?;
    tx.commit()?;
    Ok(())
}

/// SQLite lease on an existing database which has no application writer
/// flock. Keep it through the filesystem swap.
pub struct SqliteImportLock {
    _conn: Connection,
}

/// Refuse replacement of an initialized WAL database while another
/// connection still has it open, even if it has no active transaction.
pub fn try_lock_sqlite_for_import(path: &Path) -> CronResult<SqliteImportLock> {
    let conn = open_restore_connection(path)?;
    // Closing the old inode after replacement must not checkpoint it
    // or unlink sidecars at the new database's live pathname.
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    conn.execute_batch("PRAGMA locking_mode=EXCLUSIVE; BEGIN EXCLUSIVE")?;
    Ok(SqliteImportLock { _conn: conn })
}

/// Checkpoint a copied WAL into an offline import file. The caller must
/// supply a private main/WAL pair with no copied SHM or other connection.
pub fn checkpoint_import_wal(copy: &Path) -> CronResult<()> {
    let conn = open_restore_connection(copy)?;
    conn.set_db_config(
        rusqlite::config::DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE,
        true,
    )?;
    let (busy, frames, written): (i64, i64, i64) =
        conn.query_row("PRAGMA wal_checkpoint(FULL)", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })?;
    // SQLite can ignore a malformed WAL and still open a valid main
    // file. Require committed frames and a complete checkpoint.
    if busy != 0 || frames <= 0 || written != frames {
        return Err(CronError::InvalidState(
            "WAL checkpoint".into(),
            format!(
                "cannot recover the backup WAL (busy={busy}, frames={frames}, checkpointed={written})"
            ),
        ));
    }
    require_delete_journal(&conn)?;
    conn.close().map_err(|(_, error)| error)?;
    Ok(())
}

fn open_restore_connection(path: &Path) -> CronResult<Connection> {
    let leaf = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "missing database filename",
        )
    })?;
    let conn = Connection::open_with_flags(
        canonical_parent_dir_cron(path)?.join(leaf),
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    conn.busy_timeout(std::time::Duration::ZERO)?;
    harden_cron_connection(&conn)?;
    Ok(conn)
}

fn require_delete_journal(conn: &Connection) -> CronResult<()> {
    let mode: String = conn.query_row("PRAGMA journal_mode=DELETE", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("delete") {
        return Err(CronError::InvalidState(
            "journal_mode".into(),
            format!("journal_mode is {mode:?} for the backup copy, expected DELETE"),
        ));
    }
    Ok(())
}

impl CronStore {
    /// Open (creating if needed) the owned `cron.db` at `path` — only that
    /// path is opened, plus its sidecar lock. Sibling-owned basenames and
    /// schema init failures are errors, never silent fallbacks.
    pub fn open(path: &Path) -> CronResult<Self> {
        Self::open_with_wait(path, None)
    }

    /// Open a writer store without waiting for another writer's flock.
    pub fn try_open(path: &Path) -> CronResult<Self> {
        Self::open_with_wait(path, Some(std::time::Duration::ZERO))
    }

    /// Open a writer store with bounded patience for an interactive mutation.
    /// This blocks the calling thread while waiting.
    pub fn open_interactive(path: &Path) -> CronResult<Self> {
        Self::open_with_wait(path, Some(INTERACTIVE_WRITER_WAIT))
    }

    fn open_with_wait(path: &Path, wait: Option<std::time::Duration>) -> CronResult<Self> {
        // Canonical containment guard (mirrors the `hermes-store`
        // guard): refuse Python-live-shaped, symlinked-out, and
        // multiply-linked (hardlink-aliased) files before any lock
        // or database is touched. Residual, documented: the
        // expected directory derives from the supplied path, so a
        // direct caller passing a whole aliased home still passes;
        // the daemon's trusted-root enumeration is the mitigation
        // at that layer.
        let resolved = guard_cron_db_path(path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let lock_path = writer_lock_path(&resolved);
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        let writer_lock = OwnedWriterLock::acquire(lock_file, path, &lock_path, wait)?;
        let writer_lock_id = writer_lock.identity()?;

        let mut conn = open_cron_connection(&resolved)?;
        reject_cron_triggers(&conn)?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA_SQL)?;
        // Idempotent migration for databases created before the
        // `skills` column existed (CREATE TABLE IF NOT EXISTS does
        // not retrofit existing tables).
        let has_skills: i64 = tx.query_row(
            "SELECT COUNT(*) FROM pragma_table_info('jobs') WHERE name = 'skills'",
            [],
            |row| row.get(0),
        )?;
        if has_skills == 0 {
            tx.execute_batch("ALTER TABLE jobs ADD COLUMN skills TEXT NOT NULL DEFAULT '[]'")?;
        }
        // Idempotent migration for the script/pin columns (same
        // pattern: CREATE TABLE IF NOT EXISTS does not retrofit).
        for (column, ddl) in [
            ("script", "TEXT"),
            ("workdir", "TEXT"),
            ("interpreter", "TEXT"),
            ("no_agent", "INTEGER NOT NULL DEFAULT 0"),
            ("model", "TEXT"),
            ("provider", "TEXT"),
            ("base_url", "TEXT"),
            ("reasoning_effort", "TEXT"),
            ("monitor_script", "TEXT"),
            ("monitor_url", "TEXT"),
            ("monitor_hash", "TEXT"),
            ("monitor_changed_ts", "INTEGER"),
        ] {
            let present: i64 = tx.query_row(
                "SELECT COUNT(*) FROM pragma_table_info('jobs') WHERE name = ?1",
                params![column],
                |row| row.get(0),
            )?;
            if present == 0 {
                tx.execute_batch(&format!("ALTER TABLE jobs ADD COLUMN {column} {ddl}"))?;
            }
        }
        // Idempotent migration for the delegation resume stamps
        // (phase-1 `continue` rebuild data: goal/context, effective
        // toolsets, model/provider, endpoint digest, route, cwd,
        // and the CAS claim owner). CREATE TABLE IF NOT EXISTS does
        // not retrofit existing tables; legacy rows keep NULL stamps
        // and continue falls back to its pre-stamp behavior for them.
        for (column, ddl) in [
            ("child_session_id", "TEXT"),
            ("goal", "TEXT"),
            ("context", "TEXT"),
            ("toolsets_json", "TEXT"),
            ("model", "TEXT"),
            ("provider", "TEXT"),
            ("endpoint_sha256", "TEXT"),
            ("route_json", "TEXT"),
            ("cwd", "TEXT"),
            ("claim_owner", "TEXT"),
            // Continue-claim lease expiry (unix seconds): a claim
            // whose lease passed is reclaimable, so a crashed
            // continue cannot wedge the child forever. Legacy
            // claims predate the column (NULL expiry) and read as
            // expired/reclaimable.
            ("claim_expires_ts", "INTEGER"),
            ("subagent_id", "TEXT"),
            ("root_session", "TEXT"),
            ("writer_lock_id", "TEXT"),
        ] {
            let present: i64 = tx.query_row(
                "SELECT COUNT(*) FROM pragma_table_info('delegations') WHERE name = ?1",
                params![column],
                |row| row.get(0),
            )?;
            if present == 0 {
                tx.execute_batch(&format!(
                    "ALTER TABLE delegations ADD COLUMN {column} {ddl}"
                ))?;
            }
        }
        // Latest-by-subagent lookup index (after the ALTERs above:
        // a legacy table has no subagent_id column for the schema
        // batch to index).
        tx.execute_batch(
            "CREATE INDEX IF NOT EXISTS idx_delegations_subagent \
             ON delegations (subagent_id, created_ts);",
        )?;
        // DelegateRunner inserts with this flock held and moves an Arc of
        // the same store into the task through settlement. A separate open
        // (in either process) can acquire the same inode only once that
        // lease has ended. Rows stamped with a different inode (e.g.
        // after sidecar replacement) give us no such proof.
        tx.execute(
            &format!("{SETTLE_INTERRUPTED_DELEGATIONS} AND writer_lock_id = ?2"),
            params![now_ts(&Zoned::now()), writer_lock_id],
        )?;
        let has_legacy_active: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM delegations \
             WHERE state IN ('pending', 'running') AND writer_lock_id IS NULL)",
            [],
            |row| row.get(0),
        )?;
        tx.commit()?;
        if has_legacy_active {
            // Release our own shared SQLite locks before probing for
            // an exclusive lock. Keep the writer flock throughout.
            conn.close().map_err(|(_, error)| error)?;
            settle_legacy_delegations(&resolved)?;
            conn = open_cron_connection(&resolved)?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
            active_delegations: Mutex::new(HashMap::new()),
            writer_lock_id,
            _writer_lock: writer_lock,
        })
    }

    /// Mark interrupted delegations in an offline cron backup copy.
    /// The caller must supply a private copy with no attached WAL or
    /// live owner. Commit directly to the file that will be installed.
    pub fn settle_imported_delegations(copy: &Path) -> CronResult<()> {
        let mut conn = open_restore_connection(copy)?;
        let columns: std::collections::HashSet<String> = conn
            .prepare(
                "SELECT name FROM pragma_table_info('delegations') WHERE EXISTS (\
                 SELECT 1 FROM sqlite_schema WHERE name = 'delegations' AND type = 'table')",
            )?
            .query_map([], |row| row.get(0))?
            .collect::<Result<_, _>>()?;
        if columns.is_empty() {
            conn.close().map_err(|(_, error)| error)?;
            return Ok(());
        }
        require_delete_journal(&conn)?;
        let tx = conn.transaction()?;
        tx.execute(
            "UPDATE delegations SET state = 'failed', finished_ts = ?1, \
             error = 'delegation interrupted before its result was saved' \
             WHERE state IN ('pending', 'running')",
            [now_ts(&Zoned::now())],
        )?;
        // A resumable terminal row can also carry a claim from the
        // exporting process. Older schemas may have either column absent.
        for claim in ["claim_owner", "claim_expires_ts"] {
            if columns.contains(claim) {
                tx.execute(
                    &format!("UPDATE delegations SET {claim} = NULL WHERE {claim} IS NOT NULL"),
                    [],
                )?;
            }
        }
        tx.commit()?;
        conn.close().map_err(|(_, error)| error)?;
        Ok(())
    }

    /// The owned database path this holder opened.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Validate + store a new job, computing its first `next_due`.
    ///
    /// Python parity: unknown zones and bad expressions raise before
    /// storage; a one-shot more than [`ONESHOT_GRACE_SECONDS`] past is
    /// rejected; a disabled create lands paused (still stamped with its
    /// would-be due instant so resume can keep the slot).
    pub fn create_job(&self, input: &NewJob, now: &Zoned) -> CronResult<Job> {
        use crate::schedule::ONESHOT_GRACE_SECONDS;
        let tz = resolve_zone(&input.tz)?;
        if let Some(minutes) = input.grace_minutes
            && !(0..=24 * 60).contains(&minutes)
        {
            return Err(CronError::InvalidSchedule(format!(
                "grace_minutes must be between 0 and 1440 (0 = never catch up), got {minutes}"
            )));
        }
        let skills = canonical_skill_names(&input.skills);
        let script = normalize_optional_text(&input.script);
        let workdir = normalize_workdir(&input.workdir)?;
        let interpreter = normalize_optional_text(&input.interpreter);
        let model = normalize_optional_text(&input.model);
        let provider = normalize_optional_text(&input.provider);
        let base_url = normalize_optional_text(&input.base_url);
        let reasoning_effort = normalize_reasoning_effort(input.reasoning_effort.as_deref())?;
        let monitor_script = normalize_optional_text(&input.monitor_script);
        let monitor_url = normalize_optional_text(&input.monitor_url);
        // Execution-mode invariants (upstream `_validate_job_mode_invariants`,
        // `cron/jobs_invariants.py`): no_agent requires a script, and a
        // whitespace-bearing script value is a command line, not a path.
        validate_script_field(&script)?;
        validate_script_field(&monitor_script)?;
        validate_monitor_invariants(&monitor_script, &monitor_url, input.no_agent)?;
        if input.no_agent && script.is_none() {
            return Err(CronError::InvalidSchedule(
                "no_agent=True requires a script — with no agent and no script \
                 there is nothing for the job to run."
                    .into(),
            ));
        }
        // A skills-bearing job may carry an empty prompt body: its
        // skills are preloaded at run time (upstream prompt-or-skills).
        if input.payload.trim().is_empty()
            && input.payload_kind != "script"
            && script.is_none()
            && skills.is_empty()
        {
            return Err(CronError::InvalidSchedule(
                "empty payload: a job needs a prompt or script body".into(),
            ));
        }
        let now_s = now_ts(now);
        let next_due_ts = match &input.schedule {
            Schedule::Once { run_at_ts } => {
                if now_s - *run_at_ts > ONESHOT_GRACE_SECONDS {
                    return Err(CronError::InvalidSchedule(format!(
                        "one-shot at {run_at_ts} is more than {ONESHOT_GRACE_SECONDS}s in \
                         the past and cannot be scheduled"
                    )));
                }
                Some(*run_at_ts)
            }
            recurring => match recurring.next_after(now, &tz)? {
                Some(z) => Some(z.timestamp().as_second()),
                None => {
                    return Err(CronError::InvalidSchedule(
                        "schedule has no future occurrence".into(),
                    ));
                }
            },
        };
        let id = input.id.clone().unwrap_or_else(mint_id);
        validate_job_id(&id)?;
        let (expr, interval_minutes, run_at_ts) = match &input.schedule {
            Schedule::Cron { expr } => (Some(expr.clone()), None, None),
            Schedule::Interval { minutes } => (None, Some(*minutes), None),
            Schedule::Once { run_at_ts } => (None, None, Some(*run_at_ts)),
        };
        let state = if input.enabled {
            JobState::Scheduled
        } else {
            JobState::Paused
        };
        let conn = self.conn.lock().unwrap();
        // Archived-skill gate (plan 11.10a): under the held writer
        // ownership so the check and the insert cannot interleave.
        archived_skills::check_new_skill_links(&self.path, &skills)?;
        let skills_json = serde_json::to_string(&skills)
            .map_err(|e| CronError::InvalidSchedule(format!("skills: {e}")))?;
        conn.execute(
            "INSERT INTO jobs (id, name, kind, expr, interval_minutes, run_at_ts, tz, \
             payload_kind, payload, platform, target, next_due_ts, enabled, state, \
             repeat_times, grace_minutes, catch_up, skills, script, workdir, \
             interpreter, no_agent, model, provider, base_url, reasoning_effort, \
             monitor_script, monitor_url, created_ts, updated_ts) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28, ?29, ?29)",
            params![
                id,
                input.name,
                input.schedule.kind_str(),
                expr,
                interval_minutes,
                run_at_ts,
                tz.iana_name().unwrap_or("UTC"),
                input.payload_kind,
                input.payload,
                input.platform,
                input.target,
                next_due_ts,
                i64::from(input.enabled),
                state.as_str(),
                input.repeat_times,
                input.grace_minutes,
                input.catch_up.map(i64::from),
                skills_json,
                script,
                workdir,
                interpreter,
                i64::from(input.no_agent),
                model,
                provider,
                base_url,
                reasoning_effort,
                monitor_script,
                monitor_url,
                now_s,
            ],
        )?;
        drop(conn);
        self.get_job(&id)?
            .ok_or_else(|| CronError::NotFound(format!("job {id} vanished after insert")))
    }

    /// Persist the monitor detection stamp (hash + change time)
    /// after a changed/first monitor evaluation — Python
    /// `_persist_monitor_state` (`cron/monitor.py`): detection time
    /// is the state boundary, so a failed agent run never re-alerts
    /// on the same content. Nothing else on the row moves.
    pub fn set_monitor_state(
        &self,
        id: &str,
        hash: &str,
        changed_ts: i64,
        now: &Zoned,
    ) -> CronResult<Job> {
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "UPDATE jobs SET monitor_hash = ?2, monitor_changed_ts = ?3, \
             updated_ts = ?4 WHERE id = ?1",
            params![id, hash, changed_ts, now_ts(now)],
        )?;
        if changed == 0 {
            return Err(CronError::NotFound(format!("job {id}")));
        }
        let job = get_job_on(&tx, JOB_COLUMNS, id)?
            .ok_or_else(|| CronError::NotFound(format!("job {id} vanished")))?;
        tx.commit()?;
        Ok(job)
    }

    /// Fetch one job by id.
    pub fn get_job(&self, id: &str) -> CronResult<Option<Job>> {
        let conn = self.conn.lock().unwrap();
        get_job_on(&conn, JOB_COLUMNS, id)
    }

    /// All jobs, oldest due first (nulls last), then id for stability.
    pub fn list_jobs(&self) -> CronResult<Vec<Job>> {
        let conn = self.conn.lock().unwrap();
        list_jobs_on(&conn, JOB_COLUMNS, "1", [])
    }

    /// Jobs a ticker can actually fire right now. Terminal jobs may still
    /// have enabled = 1, so job counts for import must also test state.
    pub fn list_runnable_jobs(&self) -> CronResult<Vec<Job>> {
        let conn = self.conn.lock().unwrap();
        list_jobs_on(&conn, JOB_COLUMNS, RUNNABLE_JOBS, [])
    }

    /// Checkpoint the WAL into the main database file and
    /// truncate it, so a byte-level copy of the file alone (the
    /// staged-import publish path) carries every committed write.
    /// Errors when the checkpoint cannot complete (busy frames
    /// remain) instead of silently leaving writes in the WAL.
    pub fn wal_checkpoint_truncate(&self) -> CronResult<()> {
        let conn = self.conn.lock().unwrap();
        let busy: i64 = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| row.get(0))?;
        if busy != 0 {
            return Err(CronError::InvalidState(
                "wal_checkpoint".into(),
                "checkpoint busy: WAL frames could not be folded into the main file".into(),
            ));
        }
        Ok(())
    }

    /// Delete a job (attempts cascade via FK). Returns whether a row existed.
    pub fn delete_job(&self, id: &str) -> CronResult<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute("DELETE FROM jobs WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    /// Pause: disabled + `paused` state atomically (Python `pause_job`).
    /// A completed job cannot be paused.
    pub fn pause_job(&self, id: &str, now: &Zoned) -> CronResult<Job> {
        let conn = self.conn.lock().unwrap();
        let state: Option<String> = conn
            .query_row("SELECT state FROM jobs WHERE id = ?1", params![id], |r| {
                r.get(0)
            })
            .optional()?;
        let Some(state) = state else {
            return Err(CronError::NotFound(format!("job {id}")));
        };
        if state == "completed" {
            return Err(CronError::InvalidState(
                format!("job {id}"),
                "terminal completed jobs cannot be paused".into(),
            ));
        }
        conn.execute(
            "UPDATE jobs SET enabled = 0, state = 'paused', updated_ts = ?2 \
             WHERE id = ?1",
            params![id, now_ts(now)],
        )?;
        drop(conn);
        self.get_job(id)?
            .ok_or_else(|| CronError::NotFound(format!("job {id}")))
    }

    /// Resume: re-enable a paused job, keeping its stored slot (Python keeps
    /// an overdue slot due; the missed-run policy then decides). Completed
    /// jobs cannot resume (use rearm semantics in a later wave).
    pub fn resume_job(&self, id: &str, now: &Zoned) -> CronResult<Job> {
        let conn = self.conn.lock().unwrap();
        let row: Option<(String, Option<i64>, String)> = conn
            .query_row(
                "SELECT state, next_due_ts, tz FROM jobs WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((state, next_due_ts, tz_name)) = row else {
            return Err(CronError::NotFound(format!("job {id}")));
        };
        if state == "completed" {
            return Err(CronError::InvalidState(
                format!("job {id}"),
                "terminal completed jobs cannot be resumed".into(),
            ));
        }
        let new_next = match next_due_ts {
            Some(ts) => Some(ts),
            None => {
                // No stored slot (e.g. uncomputable at create): recompute.
                let job = {
                    let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
                    conn.query_row(&sql, params![id], job_from_row)?
                };
                let tz = resolve_zone(&tz_name)?;
                job.schedule
                    .next_after(now, &tz)?
                    .map(|z| z.timestamp().as_second())
            }
        };
        conn.execute(
            "UPDATE jobs SET enabled = 1, state = 'scheduled', next_due_ts = ?2, \
             updated_ts = ?3 WHERE id = ?1",
            params![id, new_next, now_ts(now)],
        )?;
        drop(conn);
        self.get_job(id)?
            .ok_or_else(|| CronError::NotFound(format!("job {id}")))
    }

    /// Resolve a user/agent-supplied reference: exact id wins, else a
    /// case-insensitive exact name match. `Ok(None)` = no match;
    /// several name matches are an ambiguous-reference error naming
    /// the candidate ids (upstream `resolve_job_ref`).
    pub fn resolve_job_ref(&self, token: &str) -> CronResult<Option<Job>> {
        if let Some(job) = self.get_job(token)? {
            return Ok(Some(job));
        }
        resolve_job_name(token, self.list_jobs()?)
    }

    /// Apply a [`JobPatch`] (upstream `update_job`): merge over the
    /// stored row in one transaction, revalidate the merged record,
    /// and recompute `next_due_ts` only when schedule or zone changed.
    /// A paused job stays paused across a schedule change (its stored
    /// slot updates; upstream only reactivates non-paused jobs).
    /// Terminal completed jobs refuse re-activation (enable or
    /// reschedule). A live claim is left untouched — the claim-token
    /// fence on finish still protects the runner.
    pub fn update_job(&self, id: &str, patch: &JobPatch, now: &Zoned) -> CronResult<Job> {
        fn invalid(message: String) -> CronError {
            CronError::InvalidSchedule(message)
        }
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        let Some(job) = tx.query_row(&sql, params![id], job_from_row).optional()? else {
            return Err(CronError::NotFound(format!("job {id}")));
        };
        if job.state == JobState::Completed
            && (patch.enabled == Some(true) || patch.schedule.is_some())
        {
            return Err(CronError::InvalidState(
                format!("job {id}"),
                "terminal completed jobs cannot be re-enabled or rescheduled".into(),
            ));
        }
        if job.state == JobState::Completed && patch.enabled == Some(false) {
            return Err(CronError::InvalidState(
                format!("job {id}"),
                "terminal completed jobs cannot be paused".into(),
            ));
        }
        // Name: blank is a no-op, never a clear (upstream).
        let name = match &patch.name {
            Some(candidate) if !candidate.trim().is_empty() => Some(candidate.trim().to_owned()),
            _ => job.name.clone(),
        };
        let skills = match &patch.skills {
            Some(list) => canonical_skill_names(list),
            None => job.skills.clone(),
        };
        // Archived-skill gate (plan 11.10a): only newly added names
        // after canonicalization; existing links are untouched. Runs
        // inside the held write transaction (no TOCTOU).
        {
            let previous = canonical_skill_names(&job.skills);
            let added: Vec<String> = skills
                .iter()
                .filter(|name| !previous.contains(name))
                .cloned()
                .collect();
            archived_skills::check_new_skill_links(&self.path, &added)?;
        }
        let payload = patch.payload.clone().unwrap_or_else(|| job.payload.clone());
        // Script/pin fields merge over the stored row (outer `None` =
        // untouched; `Some(None)` clears), then the merged record is
        // revalidated whole — the no_agent/script invariant has no
        // update-door bypass (upstream `_validate_job_mode_invariants`).
        let script = match &patch.script {
            Some(v) => normalize_optional_text(v),
            None => job.script.clone(),
        };
        validate_script_field(&script).map_err(|e| match e {
            CronError::InvalidSchedule(m) => invalid(m),
            other => other,
        })?;
        let workdir = match &patch.workdir {
            Some(v) => normalize_workdir(v).map_err(|e| match e {
                CronError::InvalidSchedule(m) => invalid(m),
                other => other,
            })?,
            None => job.workdir.clone(),
        };
        let interpreter = match &patch.interpreter {
            Some(v) => normalize_optional_text(v),
            None => job.interpreter.clone(),
        };
        let no_agent = patch.no_agent.unwrap_or(job.no_agent);
        if no_agent && script.is_none() {
            return Err(invalid(
                "no_agent=True requires a script — with no agent and no script \
                 there is nothing for the job to run."
                    .into(),
            ));
        }
        let model = match &patch.model {
            Some(v) => normalize_optional_text(v),
            None => job.model.clone(),
        };
        let provider = match &patch.provider {
            Some(v) => normalize_optional_text(v),
            None => job.provider.clone(),
        };
        let base_url = match &patch.base_url {
            Some(v) => normalize_optional_text(v),
            None => job.base_url.clone(),
        };
        let reasoning_effort = match &patch.reasoning_effort {
            Some(v) => normalize_reasoning_effort(v.as_deref())?,
            None => job.reasoning_effort.clone(),
        };
        let monitor_script = match &patch.monitor_script {
            Some(v) => normalize_optional_text(v),
            None => job.monitor_script.clone(),
        };
        let monitor_url = match &patch.monitor_url {
            Some(v) => normalize_optional_text(v),
            None => job.monitor_url.clone(),
        };
        validate_script_field(&monitor_script).map_err(|e| match e {
            CronError::InvalidSchedule(m) => invalid(m),
            other => other,
        })?;
        validate_monitor_invariants(&monitor_script, &monitor_url, no_agent).map_err(
            |e| match e {
                CronError::InvalidSchedule(m) => invalid(m),
                other => other,
            },
        )?;
        if payload.trim().is_empty()
            && job.payload_kind != "script"
            && script.is_none()
            && skills.is_empty()
        {
            return Err(invalid(
                "empty payload: a job needs a prompt or script body".into(),
            ));
        }
        let platform = match &patch.platform {
            Some(value) if value.trim().is_empty() => {
                return Err(invalid("platform must not be empty".into()));
            }
            Some(value) => value.trim().to_owned(),
            None => job.platform.clone(),
        };
        let target = match &patch.target {
            Some(value) if value.trim().is_empty() && !job.target.is_empty() => {
                return Err(invalid("target must not be empty".into()));
            }
            Some(value) => value.trim().to_owned(),
            None => job.target.clone(),
        };
        let tz_name = match &patch.tz {
            Some(value) => resolve_zone(value)?.iana_name().unwrap_or("UTC").to_owned(),
            None => job.tz.clone(),
        };
        let tz = resolve_zone(&tz_name)?;
        let schedule = patch
            .schedule
            .clone()
            .unwrap_or_else(|| job.schedule.clone());
        let repeat_times = match patch.repeat_times {
            Some(Some(times)) if times < 1 => {
                return Err(invalid(format!(
                    "repeat must be a positive integer, got {times}"
                )));
            }
            Some(v) => v,
            None => job.repeat_times,
        };
        let grace_minutes = match patch.grace_minutes {
            Some(Some(minutes)) if !(0..=24 * 60).contains(&minutes) => {
                return Err(invalid(format!(
                    "grace_minutes must be between 0 and 1440 (0 = never catch up), got {minutes}"
                )));
            }
            Some(v) => v,
            None => job.grace_minutes,
        };
        let catch_up = match patch.catch_up {
            Some(v) => v,
            None => job.catch_up,
        };
        // Next-due recomputation: only a schedule/zone change moves
        // the slot (a resumed job with no stored slot recomputes too).
        let schedule_changed = patch.schedule.is_some() || patch.tz.is_some();
        let (enabled, state) = match patch.enabled {
            Some(true) => (true, JobState::Scheduled),
            Some(false) => (false, JobState::Paused),
            None => (job.enabled, job.state),
        };
        let next_due_ts = if schedule_changed {
            match &schedule {
                Schedule::Once { run_at_ts } => Some(*run_at_ts),
                recurring => match recurring.next_after(now, &tz)? {
                    Some(z) => Some(z.timestamp().as_second()),
                    None => {
                        return Err(invalid("schedule has no future occurrence".into()));
                    }
                },
            }
        } else if patch.enabled == Some(true) && job.next_due_ts.is_none() {
            match &schedule {
                Schedule::Once { run_at_ts } => Some(*run_at_ts),
                recurring => recurring
                    .next_after(now, &tz)?
                    .map(|z| z.timestamp().as_second()),
            }
        } else {
            job.next_due_ts
        };
        let (expr, interval_minutes, run_at_ts) = match &schedule {
            Schedule::Cron { expr } => (Some(expr.clone()), None, None),
            Schedule::Interval { minutes } => (None, Some(*minutes), None),
            Schedule::Once { run_at_ts } => (None, None, Some(*run_at_ts)),
        };
        let skills_json =
            serde_json::to_string(&skills).map_err(|e| invalid(format!("skills: {e}")))?;
        tx.execute(
            "UPDATE jobs SET name = ?2, kind = ?3, expr = ?4, interval_minutes = ?5, \
             run_at_ts = ?6, tz = ?7, payload = ?8, platform = ?9, target = ?10, \
             next_due_ts = ?11, enabled = ?12, state = ?13, repeat_times = ?14, \
             grace_minutes = ?15, catch_up = ?16, skills = ?17, script = ?18, \
             workdir = ?19, interpreter = ?20, no_agent = ?21, model = ?22, \
             provider = ?23, base_url = ?24, reasoning_effort = ?25, \
             monitor_script = ?26, monitor_url = ?27, updated_ts = ?28 \
             WHERE id = ?1",
            params![
                id,
                name,
                schedule.kind_str(),
                expr,
                interval_minutes,
                run_at_ts,
                tz_name,
                payload,
                platform,
                target,
                next_due_ts,
                i64::from(enabled),
                state.as_str(),
                repeat_times,
                grace_minutes,
                catch_up.map(i64::from),
                skills_json,
                script,
                workdir,
                interpreter,
                i64::from(no_agent),
                model,
                provider,
                base_url,
                reasoning_effort,
                monitor_script,
                monitor_url,
                now_s,
            ],
        )?;
        tx.commit()?;
        drop(conn);
        self.get_job(id)?
            .ok_or_else(|| CronError::NotFound(format!("job {id}")))
    }

    /// Ids due at `now`: enabled, scheduled, slot reached, no live claim.
    /// Candidate pruning only — [`Self::claim_due`]'s CAS is authoritative.
    pub fn due_job_ids(&self, now: &Zoned) -> CronResult<Vec<String>> {
        let now_s = now_ts(now);
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&format!(
            "SELECT id FROM jobs WHERE {DUE_JOBS} ORDER BY next_due_ts, id"
        ))?;
        let ids = stmt
            .query_map(params![now_s], |r| r.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ids)
    }

    /// Count occurrences from `first_ts` up to `now` inclusive (cap
    /// [`MAX_COUNTED_SLOTS`]), stepping the schedule — Python
    /// `count_missed_slots`. `now` must be in the job zone for cron steps.
    fn count_slots(
        schedule: &Schedule,
        first_ts: i64,
        now: &Zoned,
        tz: &jiff::tz::TimeZone,
    ) -> CronResult<i64> {
        if !schedule.is_recurring() {
            return Ok(1);
        }
        let mut count: i64 = 0;
        let mut cursor = zoned_at(first_ts, tz)?;
        loop {
            if cursor.timestamp().as_second() > now_ts(now) || count >= i64::from(MAX_COUNTED_SLOTS)
            {
                break;
            }
            count += 1;
            let Some(following) = schedule.next_after(&cursor, tz)? else {
                break;
            };
            if following.timestamp() <= cursor.timestamp() {
                break;
            }
            cursor = following;
        }
        Ok(count)
    }

    /// CAS-claim one due job for one fire (Python `claim_job_for_fire`).
    ///
    /// One `BEGIN IMMEDIATE` transaction: re-read the row, win only if
    /// runnable + due + no live claim, stamp token+lease, insert the
    /// `claimed` attempt row (ledger-before-send), coalesce missed slots,
    /// and advance a recurring job past `now` (at-most-once). On the
    /// missed-run skip path the attempt lands `missed`, a recurring job
    /// fast-forwards, a stale one-shot retires completed, and the returned
    /// claim has `fire == false` (already settled — do not finish it).
    ///
    /// `global_catch_up_missed` is the `cron.catch_up_missed` config
    /// (default true), resolved per Python `job_catches_up`.
    pub fn claim_due(
        &self,
        job_id: &str,
        owner: &str,
        now: &Zoned,
        claim_ttl_seconds: i64,
        global_catch_up_missed: bool,
    ) -> CronResult<Option<ClaimedJob>> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        let Some(snapshot) = tx
            .query_row(&sql, params![job_id], job_from_row)
            .optional()?
        else {
            return Ok(None);
        };
        let scheduled_ts = match snapshot.next_due_ts {
            Some(ts)
                if snapshot.enabled && snapshot.state == JobState::Scheduled && ts <= now_s =>
            {
                ts
            }
            _ => return Ok(None),
        };
        if let (Some(_), Some(expires)) = (snapshot.claim_token.as_ref(), snapshot.claim_expires_ts)
            && expires > now_s
        {
            return Ok(None); // live claim held elsewhere
        }
        let tz = resolve_zone(&snapshot.tz)?;
        let slots = Self::count_slots(&snapshot.schedule, scheduled_ts, now, &tz)?;
        // Missed-run decision (Python fast_forward_missed_recurring /
        // retire_expired_oneshot): within grace always fires; past grace
        // fires once only when the job catches up, else books missed.
        let lateness = now_s - scheduled_ts;
        let skip = if snapshot.schedule.is_recurring() {
            let grace = snapshot
                .schedule
                .grace_seconds(snapshot.grace_minutes, now, &tz);
            lateness > grace
                && !job_catches_up(
                    snapshot.catch_up,
                    snapshot.schedule.kind_str(),
                    snapshot.grace_minutes,
                    global_catch_up_missed,
                )
        } else {
            lateness > crate::schedule::ONESHOT_GRACE_SECONDS && snapshot.catch_up != Some(true)
        };
        let token = uuid::Uuid::new_v4().to_string();
        let attempt_id = uuid::Uuid::new_v4().simple().to_string();
        let expires = now_s + claim_ttl_seconds;
        // The CAS itself: predicate re-checked in the UPDATE (due + runnable
        // + claim absent/expired) so a racing winner's stamp excludes us.
        let changed = tx.execute(
            "UPDATE jobs SET claim_token = ?2, claim_owner = ?3, claim_at_ts = ?4, \
             claim_expires_ts = ?5, updated_ts = ?4 \
             WHERE id = ?1 AND enabled = 1 AND state = 'scheduled' \
               AND next_due_ts IS NOT NULL AND next_due_ts <= ?4 \
               AND (claim_token IS NULL OR claim_expires_ts IS NULL OR claim_expires_ts <= ?4)",
            params![job_id, token, owner, now_s, expires],
        )?;
        if changed != 1 {
            return Ok(None);
        }
        if snapshot.claim_token.is_some() {
            // Takeover of an expired claim: settle the superseded
            // owner's claimed attempt(s) failed in THIS transaction
            // (before our own attempt row exists), so no stale
            // `claimed` row survives beside the new one and a later
            // settle by the old owner cannot clear the only token
            // expiry recovery would search for.
            fail_all_claimed_attempts(
                &tx,
                job_id,
                "claim superseded by takeover after lease expiry",
                now_s,
            )?;
        }
        if skip {
            // Book missed, fast-forward/retire, release the just-taken claim.
            let missed_count = slots;
            tx.execute(
                "INSERT INTO attempts (id, job_id, scheduled_ts, claimed_ts, status, missed_count, finished_ts) \
                 VALUES (?1, ?2, ?3, ?4, 'missed', ?5, ?4)",
                params![attempt_id, job_id, scheduled_ts, now_s, missed_count],
            )?;
            if snapshot.schedule.is_recurring() {
                let new_next = snapshot
                    .schedule
                    .next_after(now, &tz)?
                    .map(|z| z.timestamp().as_second());
                let (state, next) = match new_next {
                    Some(ts) => (JobState::Scheduled.as_str(), Some(ts)),
                    None => (JobState::Error.as_str(), None),
                };
                tx.execute(
                    "UPDATE jobs SET state = ?2, next_due_ts = ?3, claim_token = NULL, \
                     claim_owner = NULL, claim_at_ts = NULL, claim_expires_ts = NULL, \
                     last_status = 'missed', updated_ts = ?4 WHERE id = ?1",
                    params![job_id, state, next, now_s],
                )?;
            } else {
                tx.execute(
                    "UPDATE jobs SET state = 'completed', next_due_ts = NULL, \
                     claim_token = NULL, claim_owner = NULL, claim_at_ts = NULL, \
                     claim_expires_ts = NULL, last_status = 'missed', updated_ts = ?2 \
                     WHERE id = ?1",
                    params![job_id, now_s],
                )?;
            }
            let advanced_next_due_ts = if snapshot.schedule.is_recurring() {
                snapshot
                    .schedule
                    .next_after(now, &tz)?
                    .map(|z| z.timestamp().as_second())
            } else {
                None
            };
            tx.commit()?;
            return Ok(Some(ClaimedJob {
                job: snapshot,
                token,
                attempt_id,
                scheduled_ts,
                missed_count,
                fire: false,
                advanced_next_due_ts,
            }));
        }
        // Fire path: attempt row first (ledger-before-send), then advance
        // recurring next_due past now in the same transaction.
        let missed_count = (slots - 1).max(0);
        tx.execute(
            "INSERT INTO attempts (id, job_id, scheduled_ts, claimed_ts, status, missed_count) \
             VALUES (?1, ?2, ?3, ?4, 'claimed', ?5)",
            params![attempt_id, job_id, scheduled_ts, now_s, missed_count],
        )?;
        let mut advanced_next_due_ts = snapshot.next_due_ts;
        if snapshot.schedule.is_recurring() {
            let new_next = snapshot
                .schedule
                .next_after(now, &tz)?
                .map(|z| z.timestamp().as_second());
            let (state, next) = match new_next {
                Some(ts) => (JobState::Scheduled.as_str(), Some(ts)),
                None => (JobState::Error.as_str(), None),
            };
            advanced_next_due_ts = next;
            tx.execute(
                "UPDATE jobs SET state = ?2, next_due_ts = ?3, updated_ts = ?4 WHERE id = ?1",
                params![job_id, state, next, now_s],
            )?;
        }
        tx.commit()?;
        Ok(Some(ClaimedJob {
            job: snapshot,
            token,
            attempt_id,
            scheduled_ts,
            missed_count,
            fire: true,
            advanced_next_due_ts,
        }))
    }

    /// CAS-claim a job for an immediate manual fire (upstream
    /// `claim_job_for_fire(manual=True)` extra-fire): same token/lease
    /// and ledger transaction as [`Self::claim_due`], but WITHOUT the
    /// due predicate and WITHOUT advancing `next_due_ts` — the pending
    /// scheduled slot stays pending. Wins only when the job is
    /// enabled, scheduled, and holds no live claim (expired ok);
    /// missing, paused, disabled, completed, or already-claimed jobs
    /// return `Ok(None)` (callers re-read to tell which). The attempt
    /// row's `scheduled_ts` is the manual-fire instant (`now`).
    /// Settle with [`Self::finish_claim_manual`], which does not
    /// consume the repeat budget (upstream extra-fire `mark_job_run`).
    pub fn claim_manual(
        &self,
        job_id: &str,
        owner: &str,
        now: &Zoned,
        claim_ttl_seconds: i64,
    ) -> CronResult<Option<ClaimedJob>> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        let Some(snapshot) = tx
            .query_row(&sql, params![job_id], job_from_row)
            .optional()?
        else {
            return Ok(None);
        };
        if !snapshot.enabled || snapshot.state != JobState::Scheduled {
            return Ok(None);
        }
        if let (Some(_), Some(expires)) = (snapshot.claim_token.as_ref(), snapshot.claim_expires_ts)
            && expires > now_s
        {
            return Ok(None); // live claim held elsewhere
        }
        let token = uuid::Uuid::new_v4().to_string();
        let attempt_id = uuid::Uuid::new_v4().simple().to_string();
        let expires = now_s + claim_ttl_seconds;
        let changed = tx.execute(
            "UPDATE jobs SET claim_token = ?2, claim_owner = ?3, claim_at_ts = ?4, \
             claim_expires_ts = ?5, updated_ts = ?4 \
             WHERE id = ?1 AND enabled = 1 AND state = 'scheduled' \
               AND (claim_token IS NULL OR claim_expires_ts IS NULL OR claim_expires_ts <= ?4)",
            params![job_id, token, owner, now_s, expires],
        )?;
        if changed != 1 {
            return Ok(None);
        }
        if snapshot.claim_token.is_some() {
            // Takeover of an expired claim: settle the superseded
            // owner's claimed attempt(s) failed in THIS transaction
            // (before our own attempt row exists) — see `claim_due`.
            fail_all_claimed_attempts(
                &tx,
                job_id,
                "claim superseded by takeover after lease expiry",
                now_s,
            )?;
        }
        tx.execute(
            "INSERT INTO attempts (id, job_id, scheduled_ts, claimed_ts, status, missed_count) \
             VALUES (?1, ?2, ?3, ?4, 'claimed', 0)",
            params![attempt_id, job_id, now_s, now_s],
        )?;
        tx.commit()?;
        Ok(Some(ClaimedJob {
            advanced_next_due_ts: snapshot.next_due_ts,
            job: snapshot,
            token,
            attempt_id,
            scheduled_ts: now_s,
            missed_count: 0,
            fire: true,
        }))
    }

    /// Refresh a live claim's lease (Python `heartbeat_fire_claim`):
    /// compare-and-refresh on the token AND the attempt id AND a
    /// still-unexpired lease, so a stale runner cannot extend a
    /// claim another owner has since taken, keep one alive after
    /// its own attempt row was settled or superseded by a takeover,
    /// or resurrect a claim whose lease already expired (a beat
    /// arriving after `claim_expires_ts` — e.g. after heartbeat
    /// backoff outlived the TTL — returns `false` and the caller
    /// cancels instead of extending a dead claim). Returns whether
    /// we still own it.
    pub fn heartbeat_claim(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        now: &Zoned,
        claim_ttl_seconds: i64,
    ) -> CronResult<bool> {
        let now_s = now_ts(now);
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE jobs SET claim_at_ts = ?3, claim_expires_ts = ?4, updated_ts = ?3 \
             WHERE id = ?1 AND claim_token = ?2 \
               AND claim_expires_ts IS NOT NULL AND claim_expires_ts > ?3 \
               AND EXISTS (SELECT 1 FROM attempts \
                           WHERE id = ?5 AND job_id = jobs.id AND status = 'claimed')",
            params![job_id, token, now_s, now_s + claim_ttl_seconds, attempt_id],
        )?;
        Ok(changed == 1)
    }

    /// Release a won claim without delivering: the claimed attempt
    /// settles `failed` with `reason`, the claim fields clear, and
    /// the repeat budget is NOT consumed. When `restore_due_ts` is
    /// given (a scheduled fire whose claim advanced `next_due_ts`),
    /// the stored slot is put back so the same slot can be claimed
    /// again — used when the job row changed between scan and
    /// claim and the runner re-assembles from the fresh row. A
    /// claim-time `error` state (schedule exhausted at advance)
    /// returns to `scheduled` alongside the restored slot; any
    /// other state (e.g. a mid-setup pause) is preserved.
    #[allow(clippy::too_many_arguments)]
    pub fn release_claim(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        reason: &str,
        restore_due_ts: Option<i64>,
        now: &Zoned,
    ) -> CronResult<()> {
        self.release_claim_inner(job_id, token, attempt_id, reason, restore_due_ts, None, now)
            .map(|_| ())
    }

    /// Release a won claim like [`Self::release_claim`], but restore
    /// the slot ONLY when the row still matches what the claim found:
    /// inside the write transaction the live row must still carry
    /// `expected_next_due_ts` (the value the claim transaction left)
    /// and fingerprint ([`schedule_payload_fingerprint`]) to
    /// `expected_fingerprint` (the claimed snapshot). An operator
    /// edit that landed while the claim was held — schedule, zone,
    /// payload, platform, knobs — preserves the claim token
    /// ([`Self::update_job`] never clears it), so an unconditional
    /// restore would silently clobber the operator's recomputed
    /// `next_due_ts`; on any mismatch the edit stands untouched and
    /// only the claim fields clear. The attempt settles `failed`
    /// with `reason` either way. Returns whether the slot was
    /// restored.
    #[allow(clippy::too_many_arguments)]
    pub fn release_claim_if_unchanged(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        reason: &str,
        restore_due_ts: Option<i64>,
        expected_next_due_ts: Option<i64>,
        expected_fingerprint: u64,
        now: &Zoned,
    ) -> CronResult<bool> {
        self.release_claim_inner(
            job_id,
            token,
            attempt_id,
            reason,
            restore_due_ts,
            Some((expected_next_due_ts, expected_fingerprint)),
            now,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn release_claim_inner(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        reason: &str,
        restore_due_ts: Option<i64>,
        expected: Option<(Option<i64>, u64)>,
        now: &Zoned,
    ) -> CronResult<bool> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        let Some(job) = tx
            .query_row(&sql, params![job_id], job_from_row)
            .optional()?
        else {
            return Err(CronError::NotFound(format!("job {job_id}")));
        };
        if job.claim_token.as_deref() != Some(token) {
            return Err(CronError::ClaimLost(job_id.into()));
        }
        let changed = tx.execute(
            "UPDATE attempts SET status = 'failed', error = ?3, finished_ts = ?4 \
             WHERE id = ?1 AND job_id = ?2 AND status = 'claimed'",
            params![attempt_id, job_id, reason, now_s],
        )?;
        if changed != 1 {
            return Err(CronError::InvalidState(
                format!("attempt {attempt_id}"),
                "attempt is not in claimed state".into(),
            ));
        }
        let restore = match (restore_due_ts, expected) {
            (Some(ts), None) => Some(ts),
            (Some(_), Some((expected_next, expected_fp))) => (job.next_due_ts == expected_next
                && schedule_payload_fingerprint(&job) == expected_fp)
                .then_some(restore_due_ts.expect("checked Some")),
            (None, _) => None,
        };
        if let Some(ts) = restore {
            tx.execute(
                "UPDATE jobs SET claim_token = NULL, claim_owner = NULL, \
                 claim_at_ts = NULL, claim_expires_ts = NULL, next_due_ts = ?2, \
                 state = CASE WHEN state = 'error' THEN 'scheduled' ELSE state END, \
                 updated_ts = ?3 \
                 WHERE id = ?1 AND claim_token = ?4",
                params![job_id, ts, now_s, token],
            )?;
        } else {
            tx.execute(
                "UPDATE jobs SET claim_token = NULL, claim_owner = NULL, \
                 claim_at_ts = NULL, claim_expires_ts = NULL, updated_ts = ?2 \
                 WHERE id = ?1 AND claim_token = ?3",
                params![job_id, now_s, token],
            )?;
        }
        tx.commit()?;
        Ok(restore.is_some())
    }

    /// Startup recovery: settle every expired claim (lease passed,
    /// or token with no lease) whose owner never finished — the
    /// attempt settles `failed` naming the expiry and the claim
    /// fields clear, so the job is claimable again and the ledger
    /// says what happened instead of a `claimed` row dangling
    /// forever. Recurring slots stay advanced (at-most-once: the
    /// expired fire is booked failed, not re-fired). Returns the
    /// `(job_id, attempt_id)` pairs recovered (attempt id empty
    /// when the claim had no claimed attempt row).
    pub fn recover_expired_claims(&self, now: &Zoned) -> CronResult<Vec<(String, String)>> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job_ids: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM jobs WHERE claim_token IS NOT NULL \
                 AND (claim_expires_ts IS NULL OR claim_expires_ts <= ?1) \
                 ORDER BY id",
            )?;
            stmt.query_map(params![now_s], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        let mut recovered = Vec::new();
        for job_id in job_ids {
            // Fail EVERY claimed row for this job: a prior owner's row
            // may still dangle beside the expired claim being reclaimed
            // (takeover), and its runner must learn at settle time —
            // via the token fence — that it no longer owns the job.
            let attempt_ids = fail_all_claimed_attempts(
                &tx,
                &job_id,
                "claim lease expired; recovered without a result",
                now_s,
            )?;
            tx.execute(
                "UPDATE jobs SET claim_token = NULL, claim_owner = NULL, \
                 claim_at_ts = NULL, claim_expires_ts = NULL, updated_ts = ?2 \
                 WHERE id = ?1 AND claim_token IS NOT NULL",
                params![job_id, now_s],
            )?;
            if attempt_ids.is_empty() {
                recovered.push((job_id, String::new()));
            } else {
                for attempt_id in attempt_ids {
                    recovered.push((job_id.clone(), attempt_id));
                }
            }
        }
        tx.commit()?;
        Ok(recovered)
    }

    /// Drain-settle every still-claimed attempt owned by `owner`
    /// (daemon shutdown): each settles `failed` with `reason` and
    /// its claim clears, in one transaction per job under the
    /// owner fence. Claims owned by anyone else are untouched.
    /// Returns the job ids settled.
    pub fn settle_own_claims(
        &self,
        owner: &str,
        reason: &str,
        now: &Zoned,
    ) -> CronResult<Vec<String>> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let job_ids: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM jobs WHERE claim_owner = ?1 AND claim_token IS NOT NULL \
                 ORDER BY id",
            )?;
            stmt.query_map(params![owner], |r| r.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?
        };
        for job_id in &job_ids {
            fail_all_claimed_attempts(&tx, job_id, reason, now_s)?;
            tx.execute(
                "UPDATE jobs SET claim_token = NULL, claim_owner = NULL, \
                 claim_at_ts = NULL, claim_expires_ts = NULL, updated_ts = ?2 \
                 WHERE id = ?1 AND claim_owner = ?3",
                params![job_id, now_s, owner],
            )?;
        }
        tx.commit()?;
        Ok(job_ids)
    }

    /// Settle a manual-fire claim (upstream extra-fire `mark_job_run`):
    /// same token fence and attempt stamping as [`Self::finish_claim`]
    /// but the repeat budget is NOT consumed and a one-shot is NOT
    /// completed — state and `next_due_ts` stay exactly as stored
    /// (the pending scheduled slot still fires later).
    #[allow(clippy::too_many_arguments)]
    pub fn finish_claim_manual(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        delivered: bool,
        receipt_id: Option<&str>,
        error: Option<&str>,
        now: &Zoned,
    ) -> CronResult<()> {
        self.settle_claim(
            job_id, token, attempt_id, delivered, receipt_id, error, now, false,
        )
    }

    /// Cancel a job's live run (upstream `cronjob` `cancel` /
    /// `hermes cron cancel`): when the job holds a live (unexpired)
    /// claim, finish its claimed attempt with the operator's cancel
    /// reason, clear the claim fields, and stamp
    /// `last_status = 'cancelled'` — without consuming the repeat
    /// budget or touching `state` / `next_due_ts`, so the pending
    /// scheduled slot still fires later. The attempt settles as
    /// `failed` with error `cancelled on request[: reason]` because
    /// the ledger CHECK (`claimed|delivered|failed|missed`) has no
    /// `cancelled` status and existing databases keep that schema;
    /// `last_status` carries the distinction. Returns the cancelled
    /// attempt id (`""` when the claim had no claimed attempt row —
    /// a legacy inconsistency this still repairs by clearing the
    /// claim), or `Ok(None)` when nothing is live (no-op, nothing
    /// changed, exactly upstream's idle cancel). The claim-token
    /// fence means a runner still executing in another process
    /// fails to record its result afterwards; stopping that runner
    /// cooperatively is its owner's heartbeat/cancel check.
    pub fn cancel_running_claim(
        &self,
        job_id: &str,
        reason: Option<&str>,
        now: &Zoned,
    ) -> CronResult<Option<String>> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        let Some(job) = tx
            .query_row(&sql, params![job_id], job_from_row)
            .optional()?
        else {
            return Err(CronError::NotFound(format!("job {job_id}")));
        };
        let live = job.claim_token.is_some()
            && job.claim_expires_ts.is_some_and(|expires| expires > now_s);
        if !live {
            return Ok(None);
        }
        let token = job.claim_token.clone().unwrap_or_default();
        let trimmed = reason.unwrap_or("").trim();
        let stored_reason: String = if trimmed.is_empty() {
            DEFAULT_CANCEL_REASON.to_owned()
        } else {
            format!(
                "{DEFAULT_CANCEL_REASON}: {}",
                trimmed
                    .chars()
                    .take(CANCEL_REASON_MAX_CHARS)
                    .collect::<String>()
            )
        };
        let attempt_id: Option<String> = tx
            .query_row(
                "SELECT id FROM attempts WHERE job_id = ?1 AND status = 'claimed' \
                 ORDER BY claimed_ts DESC, id DESC LIMIT 1",
                params![job_id],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(attempt_id) = &attempt_id {
            let changed = tx.execute(
                "UPDATE attempts SET status = 'failed', error = ?3, finished_ts = ?4 \
                 WHERE id = ?1 AND job_id = ?2 AND status = 'claimed'",
                params![attempt_id, job_id, stored_reason, now_s],
            )?;
            if changed != 1 {
                return Err(CronError::InvalidState(
                    format!("attempt {attempt_id}"),
                    "attempt is not in claimed state".into(),
                ));
            }
        }
        let changed = tx.execute(
            "UPDATE jobs SET claim_token = NULL, claim_owner = NULL, claim_at_ts = NULL, \
             claim_expires_ts = NULL, last_run_ts = ?2, last_status = 'cancelled', \
             updated_ts = ?2 \
             WHERE id = ?1 AND claim_token = ?3",
            params![job_id, now_s, token],
        )?;
        if changed != 1 {
            return Err(CronError::ClaimLost(job_id.into()));
        }
        tx.commit()?;
        Ok(Some(attempt_id.unwrap_or_default()))
    }

    /// Settle a fired claim (Python `mark_job_run` reduced to delivery):
    /// owner-fenced on the claim token, stamps the attempt terminal
    /// (`delivered`/`failed`), clears the claim, records `last_run_ts` /
    /// `last_status` (`ok` / `delivery_failed`), bumps the repeat budget,
    /// and completes one-shots (or budget-exhausted recurring jobs).
    ///
    /// Recurring `next_due_ts` was already advanced at claim time
    /// (at-most-once); a run overrunning its interval coalesces again on
    /// the next tick rather than re-anchoring here.
    #[allow(clippy::too_many_arguments)] // mirrors Python mark_job_run's fenced kwargs
    pub fn finish_claim(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        delivered: bool,
        receipt_id: Option<&str>,
        error: Option<&str>,
        now: &Zoned,
    ) -> CronResult<()> {
        self.settle_claim(
            job_id, token, attempt_id, delivered, receipt_id, error, now, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_claim(
        &self,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        delivered: bool,
        receipt_id: Option<&str>,
        error: Option<&str>,
        now: &Zoned,
        count_repeat: bool,
    ) -> CronResult<()> {
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        let Some(job) = tx
            .query_row(&sql, params![job_id], job_from_row)
            .optional()?
        else {
            return Err(CronError::NotFound(format!("job {job_id}")));
        };
        if job.claim_token.as_deref() != Some(token) {
            return Err(CronError::ClaimLost(job_id.into()));
        }
        let attempt_status = if delivered { "delivered" } else { "failed" };
        let changed = tx.execute(
            "UPDATE attempts SET status = ?3, receipt_id = ?4, error = ?5, finished_ts = ?6 \
             WHERE id = ?1 AND job_id = ?2 AND status = 'claimed'",
            params![attempt_id, job_id, attempt_status, receipt_id, error, now_s],
        )?;
        if changed != 1 {
            return Err(CronError::InvalidState(
                format!("attempt {attempt_id}"),
                "attempt is not in claimed state".into(),
            ));
        }
        let completed_count = if count_repeat {
            job.repeat_completed + 1
        } else {
            job.repeat_completed
        };
        let exhausted = count_repeat
            && job
                .repeat_times
                .is_some_and(|times| completed_count >= times);
        let once = count_repeat && !job.schedule.is_recurring();
        let (state, next_due) = if once || exhausted {
            (JobState::Completed.as_str(), None)
        } else if count_repeat {
            // next_due_ts already advanced at claim; keep current value.
            let current: Option<i64> = tx.query_row(
                "SELECT next_due_ts FROM jobs WHERE id = ?1",
                params![job_id],
                |r| r.get(0),
            )?;
            (JobState::Scheduled.as_str(), current)
        } else {
            // Manual extra-fire: state and pending slot unchanged
            // (a pause taken mid-run also survives the settle).
            (job.state.as_str(), job.next_due_ts)
        };
        let last_status = if delivered { "ok" } else { "delivery_failed" };
        tx.execute(
            "UPDATE jobs SET claim_token = NULL, claim_owner = NULL, claim_at_ts = NULL, \
             claim_expires_ts = NULL, last_run_ts = ?2, last_status = ?3, \
             repeat_completed = ?4, state = ?5, next_due_ts = ?6, updated_ts = ?2 \
             WHERE id = ?1 AND claim_token = ?7",
            params![
                job_id,
                now_s,
                last_status,
                completed_count,
                state,
                next_due,
                token,
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Attempt ledger rows for one job, newest claim first.
    pub fn list_attempts(&self, job_id: &str) -> CronResult<Vec<Attempt>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, job_id, scheduled_ts, claimed_ts, status, missed_count, \
             receipt_id, error, finished_ts FROM attempts \
             WHERE job_id = ?1 ORDER BY claimed_ts DESC, id DESC",
        )?;
        let rows = stmt
            .query_map(params![job_id], |r| {
                Ok(Attempt {
                    id: r.get(0)?,
                    job_id: r.get(1)?,
                    scheduled_ts: r.get(2)?,
                    claimed_ts: r.get(3)?,
                    status: r.get(4)?,
                    missed_count: r.get(5)?,
                    receipt_id: r.get(6)?,
                    error: r.get(7)?,
                    finished_ts: r.get(8)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Insert a delegation row in `pending` state (registry entry point).
    pub fn create_delegation(
        &self,
        id: &str,
        prompt: &str,
        parent_session: Option<&str>,
        now: &Zoned,
    ) -> CronResult<DelegationRecord> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO delegations (id, prompt, parent_session, state, created_ts, writer_lock_id) \
             VALUES (?1, ?2, ?3, 'pending', ?4, ?5)",
            params![id, prompt, parent_session, now_ts(now), self.writer_lock_id],
        )?;
        drop(conn);
        self.get_delegation(id)?
            .ok_or_else(|| CronError::NotFound(format!("delegation {id}")))
    }

    // Publish the generation and every replay stamp together. A failed
    // insert leaves the source claim available for the caller to release.
    pub(crate) fn insert_pending_delegation(
        &self,
        id: &str,
        request: &DelegateRequest,
        stamps: &DelegationStamps,
        claim: Option<(&str, &str)>,
        now: &Zoned,
    ) -> CronResult<()> {
        let toolsets_json = delegation_toolsets_json(stamps.toolsets.as_deref())?;
        let now_s = now_ts(now);
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some((source_id, token)) = claim {
            let consumed = tx.execute(
                "UPDATE delegations AS source SET claim_owner = NULL, claim_expires_ts = NULL, \
                 subagent_id = COALESCE(source.subagent_id, ?5) \
                 WHERE source.id = ?1 AND source.claim_owner = ?2 AND source.claim_expires_ts > ?3 \
                 AND source.child_session_id = ?4 AND (source.subagent_id IS NULL OR source.subagent_id = ?5) \
                 AND source.state IN ('done', 'failed', 'cancelled') \
                 AND NOT EXISTS (SELECT 1 FROM delegations AS other \
                     WHERE other.child_session_id = source.child_session_id \
                     AND (other.rowid > source.rowid OR other.state IN ('pending', 'running')))",
                params![
                    source_id,
                    token,
                    now_s,
                    request.child_session_id,
                    stamps.subagent_id
                ],
            )?;
            if consumed != 1 {
                return Err(CronError::InvalidState(
                    "delegation continuation".into(),
                    "the claim expired, was superseded, or does not match this child".into(),
                ));
            }
        }
        tx.execute(
            "INSERT INTO delegations (id, prompt, parent_session, state, created_ts, \
             child_session_id, goal, context, toolsets_json, model, provider, endpoint_sha256, \
             route_json, cwd, subagent_id, root_session, writer_lock_id) \
             VALUES (?1, ?2, ?3, 'pending', ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                id,
                request.prompt,
                request.parent_session,
                now_s,
                request.child_session_id,
                stamps.goal,
                stamps.context,
                toolsets_json,
                stamps.model,
                stamps.provider,
                stamps.endpoint_sha256,
                stamps.route_json,
                stamps.cwd,
                stamps.subagent_id,
                stamps.root_session,
                self.writer_lock_id,
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Fetch one delegation row by delegation id. Phase-2 stable
    /// addressing: an exact-id miss resolves `id` as a stable
    /// `subagent_id` to that subagent's last inserted row (upstream
    /// `continuation.py`: the child keeps its `subagent_id` while
    /// each continue is a new delegation row). Exact delegation-id
    /// addressing always wins when it hits, so phase-1 callers are
    /// unaffected. Ownership is the caller's check, never this
    /// getter's.
    pub fn get_delegation(&self, id: &str) -> CronResult<Option<DelegationRecord>> {
        let conn = self.conn.lock().unwrap();
        get_delegation_on(&conn, DELEGATION_COLUMNS, id)
    }

    /// Last inserted row carrying stable `subagent_id`, or `None` when no row
    /// carries it. The writer-store half of phase-2 addressing;
    /// delegation-id addressing stays [`Self::get_delegation`].
    pub fn get_latest_delegation_by_subagent_id(
        &self,
        subagent_id: &str,
    ) -> CronResult<Option<DelegationRecord>> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT id, prompt, parent_session, state, result_text, error, \
             created_ts, started_ts, finished_ts, child_session_id, goal, context, \
             toolsets_json, model, provider, endpoint_sha256, route_json, cwd, \
             claim_owner, subagent_id, root_session, claim_expires_ts FROM delegations \
             WHERE subagent_id = ?1 ORDER BY rowid DESC LIMIT 1",
            params![subagent_id],
            delegation_from_row,
        )
        .optional()
        .map_err(CronError::from)
    }

    /// Last inserted row for the stamped `child_session_id`, or `None`. Used to
    /// inherit a parent child's stamped `root_session` at spawn.
    pub fn get_latest_delegation_by_child_session(
        &self,
        child_session_id: &str,
    ) -> CronResult<Option<DelegationRecord>> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT id, prompt, parent_session, state, result_text, error, \
             created_ts, started_ts, finished_ts, child_session_id, goal, context, \
             toolsets_json, model, provider, endpoint_sha256, route_json, cwd, \
             claim_owner, subagent_id, root_session, claim_expires_ts FROM delegations \
             WHERE child_session_id = ?1 ORDER BY rowid DESC LIMIT 1",
            params![child_session_id],
            delegation_from_row,
        )
        .optional()
        .map_err(CronError::from)
    }

    /// All delegation rows, newest first.
    pub fn list_delegations(&self) -> CronResult<Vec<DelegationRecord>> {
        let conn = self.conn.lock().unwrap();
        list_delegations_on(&conn, DELEGATION_COLUMNS)
    }

    /// CAS state transition: succeeds only from `from` (one
    /// `UPDATE … WHERE state = from`), so racing finishers/cancellers have
    /// exactly one winner. Stamps `started_ts` on entering `running` and
    /// `finished_ts` on terminal states; `result`/`error` overwrite their
    /// columns when supplied.
    pub fn transition_delegation(
        &self,
        id: &str,
        from: DelegationState,
        to: DelegationState,
        result: Option<&str>,
        error: Option<&str>,
        now: &Zoned,
    ) -> CronResult<bool> {
        let now_s = now_ts(now);
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET state = ?3, \
             started_ts = CASE WHEN ?3 = 'running' THEN ?4 ELSE started_ts END, \
             finished_ts = CASE WHEN ?3 IN ('done', 'failed', 'cancelled') THEN ?4 \
                                ELSE finished_ts END, \
             result_text = COALESCE(?5, result_text), \
             error = COALESCE(?6, error) \
             WHERE id = ?1 AND state = ?2",
            params![id, from.as_str(), to.as_str(), now_s, result, error],
        )?;
        Ok(changed == 1)
    }

    /// Stamp the child session id a delegation's turn runs (or ran)
    /// in. This is the durable half of a later `continue`: upstream
    /// `_resume_spec` rebuilds the finished child in this session.
    /// `false` when no delegation row matches `id`.
    pub fn set_delegation_child_session(
        &self,
        id: &str,
        child_session_id: &str,
    ) -> CronResult<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET child_session_id = ?2 WHERE id = ?1",
            params![id, child_session_id],
        )?;
        Ok(changed == 1)
    }

    /// Stamp the phase-1 resume data on a delegation row (upstream
    /// `resumable._spec` + `spawn.py` `_delegate_resume` stamps): the
    /// child's original goal/context kept separately from the
    /// flattened turn prompt, the EFFECTIVE toolset names applied to
    /// the child, the model/provider it ran on, the endpoint digest
    /// (sha256 hex of the resolved base URL — the URL and any key it
    /// might carry are NEVER stored), the route JSON, and the cwd at
    /// spawn. `None` fields leave the stored value untouched
    /// (`COALESCE`), so a later partial stamp cannot erase an
    /// earlier one. `false` when no delegation row matches `id`.
    pub fn set_delegation_stamps(&self, id: &str, stamps: &DelegationStamps) -> CronResult<bool> {
        let toolsets_json = delegation_toolsets_json(stamps.toolsets.as_deref())?;
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET \
             goal = COALESCE(?2, goal), \
             context = COALESCE(?3, context), \
             toolsets_json = COALESCE(?4, toolsets_json), \
             model = COALESCE(?5, model), \
             provider = COALESCE(?6, provider), \
             endpoint_sha256 = COALESCE(?7, endpoint_sha256), \
             route_json = COALESCE(?8, route_json), \
             cwd = COALESCE(?9, cwd), \
             subagent_id = COALESCE(?10, subagent_id), \
             root_session = COALESCE(?11, root_session) \
             WHERE id = ?1",
            params![
                id,
                stamps.goal,
                stamps.context,
                toolsets_json,
                stamps.model,
                stamps.provider,
                stamps.endpoint_sha256,
                stamps.route_json,
                stamps.cwd,
                stamps.subagent_id,
                stamps.root_session,
            ],
        )?;
        Ok(changed == 1)
    }

    /// Stamp the stable `subagent_id` (`sa-<hex>`, minted at first
    /// spawn, kept across continues) on a delegation row. `false`
    /// when no delegation row matches `id`.
    pub fn set_delegation_subagent_id(&self, id: &str, subagent_id: &str) -> CronResult<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET subagent_id = ?2 WHERE id = ?1",
            params![id, subagent_id],
        )?;
        Ok(changed == 1)
    }

    /// Stamp the stable `subagent_id` only when the row does not
    /// carry one yet (legacy-row backfill on first continue): a
    /// racing backfill's winner is never overwritten. `true` iff
    /// THIS call stamped; callers read the row back for the
    /// effective value.
    pub fn set_delegation_subagent_id_if_unset(
        &self,
        id: &str,
        subagent_id: &str,
    ) -> CronResult<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET subagent_id = ?2 \
             WHERE id = ?1 AND subagent_id IS NULL",
            params![id, subagent_id],
        )?;
        Ok(changed == 1)
    }

    /// Stamp the ancestor `root_session` a delegation's lineage
    /// roots at (phase-2 ownership tier 2). `false` when no
    /// delegation row matches `id`.
    pub fn set_delegation_root_session(&self, id: &str, root_session: &str) -> CronResult<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET root_session = ?2 WHERE id = ?1",
            params![id, root_session],
        )?;
        Ok(changed == 1)
    }

    /// CAS-claim a finished delegation for `continue`, keyed on the
    /// STABLE child identity (`child_session_id`), not just the one
    /// row (Hexe #7 H9): inside one IMMEDIATE transaction the claim
    /// resolves the LATEST generation for the target's child
    /// session and refuses when (a) the requested row is not that
    /// latest generation (an older delegation id must not claim
    /// while a newer generation exists for the same child), (b)
    /// any row for the same child is pending/running, or (c) any
    /// row for the same child holds a live claim. The winner CASes
    /// `claim_owner` + `claim_expires_ts = now + ttl_seconds` on
    /// the latest row in the same transaction, so two concurrent
    /// continues of one child produce exactly one winner. A claim
    /// whose lease passed (or a legacy claim with NULL expiry) is
    /// reclaimable — crash recovery for a continue that died
    /// holding its claim. Rows with no stamped child session claim
    /// on their own row only. `false` when the row is missing,
    /// non-latest, non-terminal, blocked, or already live-claimed.
    pub fn claim_delegation_continue(
        &self,
        id: &str,
        token: &str,
        now: &Zoned,
        ttl_seconds: i64,
    ) -> CronResult<bool> {
        self.claim_delegation_continue_status(id, token, now, ttl_seconds)
            .map(|claim| claim == DelegationContinueClaim::Claimed)
    }

    pub(crate) fn claim_delegation_continue_status(
        &self,
        id: &str,
        token: &str,
        now: &Zoned,
        ttl_seconds: i64,
    ) -> CronResult<DelegationContinueClaim> {
        use DelegationContinueClaim as Claim;

        let now_s = now_ts(now);
        let expires = now_s.saturating_add(ttl_seconds);
        let active = self.active_delegations.lock().unwrap();
        let mut conn = self.conn.lock().unwrap();
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let found: Option<(String, Option<String>)> = tx
            .query_row(
                "SELECT state, child_session_id FROM delegations WHERE id = ?1",
                [id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let Some((state, child_session_id)) = found else {
            return Ok(Claim::Missing);
        };
        if let Some(child) = child_session_id {
            let latest_id: String = tx.query_row(
                "SELECT id FROM delegations WHERE child_session_id = ?1 \
                 ORDER BY rowid DESC LIMIT 1",
                [&child],
                |row| row.get(0),
            )?;
            if latest_id != id {
                return Ok(Claim::Superseded);
            }
            let blocked: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM delegations WHERE child_session_id = ?1 AND id <> ?2 \
                 AND (state IN ('pending', 'running') OR (claim_owner IS NOT NULL AND claim_expires_ts > ?3)))",
                params![child, id, now_s],
                |row| row.get(0),
            )?;
            if blocked {
                return Ok(Claim::Busy);
            }
            tx.execute(
                "UPDATE delegations SET claim_owner = NULL, claim_expires_ts = NULL \
                 WHERE child_session_id = ?1 AND id <> ?2 AND claim_owner IS NOT NULL \
                 AND (claim_expires_ts IS NULL OR claim_expires_ts <= ?3)",
                params![child, id, now_s],
            )?;
        }
        let state = DelegationState::from_str(&state);
        if !state.is_terminal() {
            return Ok(Claim::Active(state));
        }
        if active.contains_key(id) {
            return Ok(Claim::Busy);
        }
        let changed = tx.execute(
            "UPDATE delegations SET claim_owner = ?2, claim_expires_ts = ?3 \
             WHERE id = ?1 AND (claim_owner IS NULL OR claim_expires_ts IS NULL OR claim_expires_ts <= ?4)",
            params![id, token, expires, now_s],
        )?;
        if changed == 0 {
            return Ok(Claim::Busy);
        }
        tx.commit()?;
        Ok(Claim::Claimed)
    }

    /// Hand a continue claim back (upstream `resumable.release`):
    /// clears `claim_owner` + lease expiry only when `token` still
    /// owns it, leaving the resume spec unconsumed for a later
    /// retry. `false` when the row is missing or held by another
    /// token.
    pub fn release_delegation_claim(&self, id: &str, token: &str) -> CronResult<bool> {
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE delegations SET claim_owner = NULL, claim_expires_ts = NULL \
             WHERE id = ?1 AND claim_owner = ?2",
            params![id, token],
        )?;
        Ok(changed == 1)
    }
}

/// Outcome of attempting to claim a delegation generation for continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DelegationContinueClaim {
    /// The caller holds the claim.
    Claimed,
    /// The exact row is no longer retained.
    Missing,
    /// A newer generation of the same child exists.
    Superseded,
    /// The requested generation is still active.
    Active(DelegationState),
    /// A live claim or another active generation blocks this request.
    Busy,
}

/// Delegation lifecycle state (persisted in the `delegations.state` column).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DelegationState {
    Pending,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl DelegationState {
    /// Stored string form.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
    fn from_str(s: &str) -> Self {
        match s {
            "running" => Self::Running,
            "done" => Self::Done,
            "failed" => Self::Failed,
            "cancelled" => Self::Cancelled,
            _ => Self::Pending,
        }
    }
    /// Terminal states never transition again.
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
}

/// Phase-1 resume stamps for one delegation (see
/// [`CronStore::set_delegation_stamps`]). Every field is optional;
/// `None` means "not stamped" and never overwrites a stored value.
/// `endpoint_sha256` holds ONLY the sha256 hex digest of the
/// resolved base URL — never the URL or any key it might carry
/// (upstream `resumable.endpoint_identity`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DelegationStamps {
    /// The child's original goal, kept separate from the flattened
    /// turn prompt in `prompt`.
    pub goal: Option<String>,
    /// The child's original context, when the task carried one.
    pub context: Option<String>,
    /// Effective toolset names applied to the child at spawn
    /// (after resolution), decoded from `toolsets_json`.
    pub toolsets: Option<Vec<String>>,
    /// Model the child ran on.
    pub model: Option<String>,
    /// Resolved provider slug the child ran on.
    pub provider: Option<String>,
    /// sha256 hex digest (64 chars) of the resolved base URL.
    pub endpoint_sha256: Option<String>,
    /// Route JSON (wire/provider/model/digest) for rebuild checks.
    pub route_json: Option<String>,
    /// Working directory at spawn.
    pub cwd: Option<String>,
    /// Stable subagent identity (`sa-<hex>`), minted at first
    /// spawn and kept across continues (upstream
    /// `continuation.py`: same `subagent_id`, new delegation id).
    /// `None` on legacy rows until first-continue backfill.
    pub subagent_id: Option<String>,
    /// Ancestor root session this child lineage roots at
    /// (phase-2 ownership: exact parent OR stamped root).
    pub root_session: Option<String>,
}

/// One persisted delegation row.
#[derive(Debug, Clone, PartialEq)]
pub struct DelegationRecord {
    pub id: String,
    pub prompt: String,
    pub parent_session: Option<String>,
    /// Child session id stamped for a later `continue` resume;
    /// `None` until stamped (rows predating the column included).
    pub child_session_id: Option<String>,
    pub state: DelegationState,
    pub result_text: Option<String>,
    pub error: Option<String>,
    pub created_ts: i64,
    pub started_ts: Option<i64>,
    pub finished_ts: Option<i64>,
    /// Phase-1 resume stamps (see [`DelegationStamps`]); all `None`
    /// on rows predating the stamp columns.
    pub goal: Option<String>,
    pub context: Option<String>,
    pub toolsets: Option<Vec<String>>,
    pub model: Option<String>,
    pub provider: Option<String>,
    pub endpoint_sha256: Option<String>,
    pub route_json: Option<String>,
    pub cwd: Option<String>,
    /// Live `continue` claim owner token; `Some` only between a
    /// winning claim and its release/clear.
    pub claim_owner: Option<String>,
    /// Continue-claim lease expiry (unix seconds); `Some` while a
    /// claim is held under [`Self::claim_owner`]. `None` on legacy
    /// claims predating the column (read as expired/reclaimable).
    pub claim_expires_ts: Option<i64>,
    /// Stable subagent identity (`sa-<hex>`); `None` until minted
    /// at first spawn or backfilled on first continue.
    pub subagent_id: Option<String>,
    /// Ancestor root session stamped at spawn; `None` on rows
    /// predating the column (ownership then rests on the exact
    /// parent alone).
    pub root_session: Option<String>,
}

/// Settle EVERY `claimed` attempt row of one job as `failed` with
/// `error` inside an open transaction, returning the settled ids in
/// claim order. A job holds at most one live claim token, but a
/// crashed owner's attempt row can still be `claimed` when its
/// lease expires — failing only the latest row would strand the
/// older row `claimed` forever and let its owner believe it still
/// holds the job. Selection is by job + claimed state, never
/// latest-row. Callers still clear the claim fields so a legacy
/// half-claim (no claimed row) cannot wedge. The claim paths
/// (`claim_due`/`claim_manual`) also settle superseded rows here
/// in the takeover transaction itself; expiry recovery remains
/// the backstop for claims no takeover ever replaced.
fn fail_all_claimed_attempts(
    tx: &rusqlite::Transaction<'_>,
    job_id: &str,
    error: &str,
    now_s: i64,
) -> CronResult<Vec<String>> {
    let attempt_ids: Vec<String> = {
        let mut stmt = tx.prepare(
            "SELECT id FROM attempts WHERE job_id = ?1 AND status = 'claimed' \
             ORDER BY claimed_ts ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![job_id], |r| r.get::<_, String>(0))?;
        rows.collect::<Result<Vec<_>, _>>()?
    };
    for attempt_id in &attempt_ids {
        let changed = tx.execute(
            "UPDATE attempts SET status = 'failed', error = ?3, finished_ts = ?4 \
             WHERE id = ?1 AND job_id = ?2 AND status = 'claimed'",
            params![attempt_id, job_id, error, now_s],
        )?;
        if changed != 1 {
            return Err(CronError::InvalidState(
                format!("attempt {attempt_id}"),
                "attempt is not in claimed state".into(),
            ));
        }
    }
    Ok(attempt_ids)
}

fn delegation_toolsets_json(toolsets: Option<&[String]>) -> CronResult<Option<String>> {
    toolsets
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| {
            CronError::InvalidState(
                "delegation stamps".into(),
                format!("toolsets do not encode: {e}"),
            )
        })
}

fn delegation_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DelegationRecord> {
    // A malformed toolsets_json (hand-edited row) reads as unstamped
    // rather than failing every delegation read.
    let toolsets: Option<Vec<String>> = row
        .get::<_, Option<String>>(12)?
        .and_then(|json| serde_json::from_str(&json).ok());
    Ok(DelegationRecord {
        id: row.get(0)?,
        prompt: row.get(1)?,
        parent_session: row.get(2)?,
        state: DelegationState::from_str(&row.get::<_, String>(3)?),
        result_text: row.get(4)?,
        error: row.get(5)?,
        created_ts: row.get(6)?,
        started_ts: row.get(7)?,
        finished_ts: row.get(8)?,
        child_session_id: row.get(9)?,
        goal: row.get(10)?,
        context: row.get(11)?,
        toolsets,
        model: row.get(13)?,
        provider: row.get(14)?,
        endpoint_sha256: row.get(15)?,
        route_json: row.get(16)?,
        cwd: row.get(17)?,
        claim_owner: row.get(18)?,
        subagent_id: row.get(19)?,
        root_session: row.get(20)?,
        claim_expires_ts: row.get(21)?,
    })
}

/// Whether `path` has the Python-live cron shape (a `.hermes`
/// component immediately followed by `cron.db`).
fn is_python_live_cron_db_path(path: &Path) -> bool {
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        if component.as_os_str() == ".hermes"
            && let Some(next) = components.next()
            && next.as_os_str() == "cron.db"
        {
            return true;
        }
    }
    false
}

fn cron_guard_refusal(detail: String) -> CronError {
    CronError::InvalidState("refuse unowned cron database".into(), detail)
}

/// Canonical parent of `path`: longest existing ancestor
/// canonicalized with missing trailing components appended
/// (mirrors `hermes-store`'s helper; creates nothing).
fn canonical_parent_dir_cron(path: &Path) -> CronResult<PathBuf> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let absolute = if parent.is_absolute() {
        parent
    } else {
        std::env::current_dir()?.join(parent)
    };
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut ancestor: &Path = &absolute;
    loop {
        if ancestor.symlink_metadata().is_ok() {
            let mut resolved = ancestor.canonicalize()?;
            for component in missing.iter().rev() {
                resolved.push(component);
            }
            return Ok(resolved);
        }
        match (ancestor.parent(), ancestor.file_name()) {
            (Some(up), Some(name)) => {
                missing.push(name.to_os_string());
                ancestor = up;
            }
            _ => {
                return Err(cron_guard_refusal(format!(
                    "refusing to open cron database at {}: its directory cannot be resolved",
                    path.display()
                )));
            }
        }
    }
}

/// Validate `path` for [`CronStore::open`], returning the resolved
/// path the post-open identity check compares against. See the
/// guard comment at the call site for residuals.
fn guard_cron_db_path(path: &Path) -> CronResult<PathBuf> {
    if let Some(name) = path.file_name().map(|n| n.to_string_lossy().to_lowercase())
        && SIBLING_DB_BASENAMES.contains(&name.as_str())
    {
        return Err(CronError::InvalidState(
            "refuse sibling-owned database".into(),
            format!(
                "{name} belongs to another crate; hermes-cron owns only its cron.db \
                 (open the injected cron.db path instead)"
            ),
        ));
    }
    if is_python_live_cron_db_path(path) {
        return Err(cron_guard_refusal(format!(
            "refusing to open Python live cron database at {}; Rust owns its own cron.db \
             under its diverted profile home",
            path.display()
        )));
    }
    let canonical_parent = canonical_parent_dir_cron(path)?;
    let entry_exists = path.symlink_metadata().is_ok();
    let resolved = if entry_exists {
        path.canonicalize().map_err(|source| {
            cron_guard_refusal(format!(
                "refusing to open cron database at {}: it cannot be resolved ({source}); \
                 a symlink alias must not be followed into another home",
                path.display()
            ))
        })?
    } else {
        match path.file_name() {
            Some(name) => canonical_parent.join(name),
            None => canonical_parent.clone(),
        }
    };
    if is_python_live_cron_db_path(&resolved) {
        return Err(cron_guard_refusal(format!(
            "refusing to open Python live cron database at {} (resolving to {}): Rust owns \
             its own cron.db under its diverted profile home",
            path.display(),
            resolved.display()
        )));
    }
    // Sibling-alias refusal (H5): the basename check in `open`
    // examines the SUPPLIED name, so an in-home `cron.db` symlink
    // onto `state.db` (same directory, so the parent check below
    // passes) would slip through and open the sibling's database
    // under cron's writer lock. Refuse when the canonical target
    // IS a sibling-owned database in the canonical parent dir —
    // by resolved path, or by (device, inode) identity.
    for sibling in SIBLING_DB_BASENAMES {
        let sibling_path = canonical_parent.join(sibling);
        if resolved == sibling_path {
            return Err(cron_guard_refusal(format!(
                "refusing to open cron database at {}: it resolves to {}, the sibling-owned \
                 {sibling} in the same home; hermes-cron owns only its cron.db (open the \
                 injected cron.db path instead)",
                path.display(),
                resolved.display()
            )));
        }
        #[cfg(unix)]
        if entry_exists
            && let (Ok(target), Ok(sibling_meta)) = (
                std::fs::metadata(&resolved),
                std::fs::metadata(&sibling_path),
            )
        {
            use std::os::unix::fs::MetadataExt as _;
            if target.dev() == sibling_meta.dev() && target.ino() == sibling_meta.ino() {
                return Err(cron_guard_refusal(format!(
                    "refusing to open cron database at {}: it resolves to {} (device {}, \
                     inode {}), the same file as the sibling-owned {}; hermes-cron owns \
                     only its cron.db",
                    path.display(),
                    resolved.display(),
                    target.dev(),
                    target.ino(),
                    sibling_path.display()
                )));
            }
        }
    }
    if entry_exists
        && let Some(resolved_parent) = resolved.parent()
        && resolved_parent != canonical_parent
    {
        return Err(cron_guard_refusal(format!(
            "refusing to open cron database at {}: it resolves to {}, outside its profile \
             home directory {}; remove the symlink alias or import into an owned DB instead",
            path.display(),
            resolved.display(),
            canonical_parent.display()
        )));
    }
    // A database-name alias could give the same DB two different writer
    // sidecars. Refuse the alias before SQLite or a writer lock is opened.
    if entry_exists && resolved.file_name() != path.file_name() {
        return Err(cron_guard_refusal(format!(
            "refusing to open cron database alias {} (resolving to {}); use the database's own path",
            path.display(),
            resolved.display(),
        )));
    }
    // Hardlink policy (mirrors `hermes-store`): a multiply-linked
    // existing file is reachable under another pathname no
    // canonical check here can see.
    #[cfg(unix)]
    if entry_exists {
        use std::os::unix::fs::MetadataExt as _;
        let meta = std::fs::metadata(&resolved)?;
        if meta.is_file() && meta.nlink() != 1 {
            return Err(cron_guard_refusal(format!(
                "refusing to open cron database at {}: it resolves to {} with {} hard links; \
                 replace it with an independent copy that has a single link",
                path.display(),
                resolved.display(),
                meta.nlink()
            )));
        }
    }
    Ok(resolved)
}

/// Post-open identity verification (mirrors `hermes-store`): the
/// `database_list` pragma must name the guard-validated file, and
/// on Linux an open fd in this process must reference that file's
/// (device, inode). Best-effort pragma-only elsewhere. Residual:
/// another fd in this process holding the validated file can
/// satisfy the scan; the pragma equality binds our connection.
fn verify_opened_cron_db_identity(conn: &Connection, resolved: &Path) -> CronResult<()> {
    use rusqlite::OptionalExtension as _;
    let _: i64 = conn.query_row("PRAGMA schema_version", [], |row| row.get(0))?;
    let opened: Option<String> = conn
        .query_row(
            "SELECT file FROM pragma_database_list WHERE name = 'main'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let Some(opened) = opened.filter(|f| !f.is_empty()) else {
        return Err(cron_guard_refusal(format!(
            "refusing to use opened cron database for {}: SQLite reports no main database \
             file, which does not match the validated path",
            resolved.display()
        )));
    };
    let opened_canonical = PathBuf::from(&opened).canonicalize().map_err(|source| {
        cron_guard_refusal(format!(
            "refusing to use opened cron database at {opened}: it cannot be resolved \
             ({source}) to compare against the validated path {}",
            resolved.display()
        ))
    })?;
    let expected = resolved
        .canonicalize()
        .unwrap_or_else(|_| resolved.to_path_buf());
    if opened_canonical != expected {
        return Err(cron_guard_refusal(format!(
            "refusing to use opened cron database: SQLite opened {} but the guard validated \
             {}; the path changed after validation, so nothing was read or written through \
             this connection",
            opened_canonical.display(),
            expected.display()
        )));
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt as _;
        let expected_meta = std::fs::metadata(&expected)?;
        let (dev, ino) = (expected_meta.dev(), expected_meta.ino());
        let mut found = false;
        if let Ok(entries) = std::fs::read_dir("/proc/self/fd") {
            for entry in entries.flatten() {
                if let Ok(meta) = std::fs::metadata(entry.path())
                    && meta.dev() == dev
                    && meta.ino() == ino
                {
                    found = true;
                    break;
                }
            }
        }
        if !found {
            return Err(cron_guard_refusal(format!(
                "refusing to use opened cron database for {}: no open file descriptor in \
                 this process references the validated file, so SQLite did not open it",
                expected.display()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn settle_imported_legacy_schema_resolves_parent_and_rejects_symlink_leaf() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let alias = dir.path().join("alias");
        std::os::unix::fs::symlink(&real, &alias).unwrap();
        let real_db = real.join("cron-backup.db");
        let conn = Connection::open(&real_db).unwrap();
        conn.execute_batch(
            "CREATE TABLE delegations(state TEXT, finished_ts INTEGER, error TEXT); \
             INSERT INTO delegations(state) VALUES ('running'), ('done');",
        )
        .unwrap();
        conn.close().unwrap();

        std::os::unix::fs::symlink(&real_db, real.join("leaf-link")).unwrap();
        assert!(CronStore::settle_imported_delegations(&alias.join("leaf-link")).is_err());
        CronStore::settle_imported_delegations(&alias.join("cron-backup.db")).unwrap();
        let conn = Connection::open(&real_db).unwrap();
        let states = conn
            .prepare("SELECT state FROM delegations ORDER BY rowid")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(states, ["failed", "done"]);
        let columns: i64 = conn
            .query_row(
                "SELECT count(*) FROM pragma_table_info('delegations') WHERE name LIKE 'claim_%'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(columns, 0);
    }

    #[test]
    fn post_open_identity_matches_opened_file_and_refuses_other_paths() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        let other = dir.path().join("other.db");
        std::fs::write(&other, b"").expect("seed other");
        let conn = Connection::open(&db).expect("open");
        conn.execute_batch("CREATE TABLE t (x INTEGER);")
            .expect("force file creation");
        let resolved = db.canonicalize().expect("canonical");
        verify_opened_cron_db_identity(&conn, &resolved)
            .expect("opened file matches validated resolved path");
        let wrong = other.canonicalize().expect("canonical other");
        let err = verify_opened_cron_db_identity(&conn, &wrong)
            .expect_err("a different validated path must refuse");
        assert!(err.to_string().contains("SQLite opened"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn guard_refuses_hardlinked_cron_db() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        std::fs::write(&db, b"seed").expect("seed");
        let alias_dir = dir.path().join("elsewhere");
        std::fs::create_dir_all(&alias_dir).expect("alias dir");
        let alias = alias_dir.join("cron.db");
        std::fs::hard_link(&db, &alias).expect("hardlink");
        let err = guard_cron_db_path(&alias).expect_err("hardlink alias refused");
        assert!(err.to_string().contains("hard links"), "{err}");
        std::fs::remove_file(&alias).expect("remove alias");
        guard_cron_db_path(&db).expect("single-link opens");
    }

    const T0: i64 = 1_767_225_600;

    fn at(secs: i64) -> Zoned {
        jiff::Timestamp::new(secs, 0)
            .expect("ts")
            .to_zoned_datetime(jiff::tz::TimeZone::UTC)
    }

    fn temp_store(dir: &Path) -> CronStore {
        CronStore::open(&dir.join("cron.db")).expect("open temp store")
    }

    fn one_minute_job() -> NewJob {
        NewJob::prompt(Schedule::interval(1).expect("interval"), "hello")
    }

    /// M1(b): heartbeat renewal is bound to a LIVE lease — a beat
    /// arriving after `claim_expires_ts` must return `false` and
    /// leave the expiry untouched instead of extending a dead claim.
    #[test]
    fn heartbeat_refuses_to_extend_expired_claim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        let job = store.create_job(&one_minute_job(), &at(T0)).expect("job");
        let claim = store
            .claim_manual(&job.id, "owner-a", &at(T0 + 10), 300)
            .expect("claim")
            .expect("won");
        assert_eq!(
            store
                .get_job(&job.id)
                .expect("row")
                .expect("row")
                .claim_expires_ts,
            Some(T0 + 310)
        );
        assert!(
            !store
                .heartbeat_claim(&job.id, &claim.token, &claim.attempt_id, &at(T0 + 400), 300)
                .expect("heartbeat"),
            "heartbeat after lease expiry must be refused"
        );
        assert_eq!(
            store
                .get_job(&job.id)
                .expect("row")
                .expect("row")
                .claim_expires_ts,
            Some(T0 + 310),
            "expired claim expiry must not be extended"
        );
        // A live heartbeat on a fresh claim still renews.
        let claim_b = store
            .claim_manual(&job.id, "owner-b", &at(T0 + 401), 300)
            .expect("claim b")
            .expect("won b");
        assert!(
            store
                .heartbeat_claim(
                    &job.id,
                    &claim_b.token,
                    &claim_b.attempt_id,
                    &at(T0 + 450),
                    300
                )
                .expect("heartbeat b")
        );
    }

    /// M1(c): a takeover claim settles the superseded owner's
    /// `claimed` attempt `failed` in the same transaction, so no
    /// stale `claimed` row survives beside the new owner's row.
    #[test]
    fn takeover_settles_superseded_attempt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        let job = store.create_job(&one_minute_job(), &at(T0)).expect("job");
        let claim_a = store
            .claim_manual(&job.id, "owner-a", &at(T0 + 10), 300)
            .expect("claim a")
            .expect("won a");
        let claim_b = store
            .claim_manual(&job.id, "owner-b", &at(T0 + 400), 300)
            .expect("claim b")
            .expect("won b");
        let attempts = store.list_attempts(&job.id).expect("attempts");
        let a = attempts
            .iter()
            .find(|row| row.id == claim_a.attempt_id)
            .expect("attempt a");
        assert_eq!(a.status, "failed", "superseded attempt settled: {a:?}");
        assert!(
            a.error.as_deref().is_some_and(|e| e.contains("superseded")),
            "superseded error recorded: {a:?}"
        );
        assert_eq!(a.finished_ts, Some(T0 + 400));
        let b = attempts
            .iter()
            .find(|row| row.id == claim_b.attempt_id)
            .expect("attempt b");
        assert_eq!(b.status, "claimed", "new attempt live: {b:?}");
    }

    /// H5 concrete bug: a `cron.db` symlink (in-home) onto the
    /// sibling-owned `state.db` must be refused at the cron open
    /// boundary even though the supplied basename is `cron.db`.
    #[cfg(unix)]
    #[test]
    fn open_refuses_cron_db_symlink_to_sibling_state_db() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = dir.path().join("state.db");
        std::fs::write(&state, b"").expect("seed state.db");
        let cron = dir.path().join("cron.db");
        std::os::unix::fs::symlink(&state, &cron).expect("symlink cron.db -> state.db");
        let err = match CronStore::open(&cron) {
            Ok(_) => panic!("sibling symlink alias must be refused"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("state.db"), "{err}");
        // A real, independent cron.db sitting beside a real
        // state.db still opens (no false positive).
        let profile = dir.path().join("profile");
        std::fs::create_dir_all(&profile).expect("profile dir");
        std::fs::write(profile.join("state.db"), b"").expect("seed sibling");
        std::fs::write(profile.join("cron.db"), b"").expect("seed real cron.db");
        CronStore::open(&profile.join("cron.db")).expect("real cron.db opens");
    }

    /// Migration: a database created with the pre-script schema (no
    /// `skills`, no script/pin columns) opens, reads its legacy job
    /// (a `payload_kind = "script"` payload surfaces as `script`),
    /// and accepts the new fields on update.
    #[test]
    fn open_migrates_pre_script_schema_and_preserves_legacy_script_job() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        {
            let conn = Connection::open(&db).expect("raw conn");
            conn.execute_batch(
                "CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, name TEXT,
                    kind TEXT NOT NULL, expr TEXT, interval_minutes INTEGER,
                    run_at_ts INTEGER, tz TEXT NOT NULL,
                    payload_kind TEXT NOT NULL, payload TEXT NOT NULL,
                    platform TEXT NOT NULL, target TEXT NOT NULL,
                    next_due_ts INTEGER, enabled INTEGER NOT NULL DEFAULT 1,
                    state TEXT NOT NULL DEFAULT 'scheduled',
                    claim_token TEXT, claim_owner TEXT, claim_at_ts INTEGER,
                    claim_expires_ts INTEGER, last_run_ts INTEGER,
                    last_status TEXT, repeat_times INTEGER,
                    repeat_completed INTEGER NOT NULL DEFAULT 0,
                    grace_minutes INTEGER, catch_up INTEGER,
                    created_ts INTEGER NOT NULL, updated_ts INTEGER NOT NULL
                );",
            )
            .expect("old schema");
            conn.execute(
                "INSERT INTO jobs (id, kind, tz, payload_kind, payload, platform, \
                 target, next_due_ts, created_ts, updated_ts) \
                 VALUES ('legacy1', 'interval', 'UTC', 'script', 'watchdog.sh', \
                 'local', '', 1767225600, 1767225600, 1767225600)",
                [],
            )
            .expect("legacy row");
            conn.execute(
                "INSERT INTO jobs (id, kind, interval_minutes, tz, payload_kind, \
                 payload, platform, target, next_due_ts, created_ts, updated_ts) \
                 VALUES ('plain1', 'interval', 5, 'UTC', 'prompt', 'do it', \
                 'local', '', 1767225600, 1767225600, 1767225600)",
                [],
            )
            .expect("plain row");
        }
        let store = temp_store(dir.path());
        let legacy = store.get_job("legacy1").expect("read").expect("legacy row");
        assert_eq!(legacy.script.as_deref(), Some("watchdog.sh"));
        assert!(!legacy.no_agent);
        assert!(legacy.model.is_none() && legacy.provider.is_none());
        let plain = store.get_job("plain1").expect("read").expect("plain row");
        assert_eq!(plain.script, None);

        let updated = store
            .update_job(
                "legacy1",
                &JobPatch {
                    no_agent: Some(true),
                    model: Some(Some(" pinned-model ".to_owned())),
                    provider: Some(Some("anthropic".to_owned())),
                    reasoning_effort: Some(Some(" HIGH ".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0),
            )
            .expect("update migrates");
        assert!(updated.no_agent);
        assert_eq!(updated.model.as_deref(), Some("pinned-model"));
        assert_eq!(updated.provider.as_deref(), Some("anthropic"));
        assert_eq!(updated.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(
            updated.turn_overrides(),
            CronTurnOverrides {
                model: Some("pinned-model".to_owned()),
                provider: Some("anthropic".to_owned()),
                base_url: None,
                reasoning_effort: Some("high".to_owned()),
            }
        );
        // Clearing a pin with Some(None) unpins it.
        let cleared = store
            .update_job(
                "legacy1",
                &JobPatch {
                    model: Some(None),
                    ..JobPatch::default()
                },
                &at(T0),
            )
            .expect("clear pin");
        assert_eq!(cleared.model, None);
        // The no_agent/script invariant has no update-door bypass:
        // clearing the script of a no_agent job is refused whole.
        let err = store
            .update_job(
                "legacy1",
                &JobPatch {
                    script: Some(None),
                    ..JobPatch::default()
                },
                &at(T0),
            )
            .expect_err("clearing script under no_agent refused");
        assert!(err.to_string().contains("no_agent"), "{err}");
    }

    /// The per-job reasoning pin round-trips normalized (trimmed,
    /// lowercased), survives a read-only reopen, is preserved by an
    /// untouched edit, clears with whitespace, and rejects a bad
    /// level without touching the row. An effort edit moves the
    /// fingerprint; a read does not.
    #[test]
    fn job_effort_round_trips_and_clears() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        let mut input = NewJob::prompt(Schedule::interval(30).expect("interval"), "hello");
        input.reasoning_effort = Some(" HIGH ".to_owned());
        let created = store.create_job(&input, &at(T0)).expect("create");
        assert_eq!(created.reasoning_effort.as_deref(), Some("high"));

        let reader = CronReader::open(&dir.path().join("cron.db")).expect("reader");
        let reread = reader.get_job(&created.id).expect("read").expect("row");
        assert_eq!(reread.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(
            schedule_payload_fingerprint(&created),
            schedule_payload_fingerprint(&reread)
        );

        let untouched = store
            .update_job(
                &created.id,
                &JobPatch {
                    name: Some("greeter".to_owned()),
                    ..JobPatch::default()
                },
                &at(T0 + 10),
            )
            .expect("untouched edit");
        assert_eq!(untouched.reasoning_effort.as_deref(), Some("high"));

        let edited = store
            .update_job(
                &created.id,
                &JobPatch {
                    reasoning_effort: Some(Some("low".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0 + 20),
            )
            .expect("effort edit");
        assert_eq!(edited.reasoning_effort.as_deref(), Some("low"));
        assert_ne!(
            schedule_payload_fingerprint(&created),
            schedule_payload_fingerprint(&edited)
        );

        let cleared = store
            .update_job(
                &created.id,
                &JobPatch {
                    reasoning_effort: Some(Some("   ".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0 + 30),
            )
            .expect("whitespace clears");
        assert_eq!(cleared.reasoning_effort, None);

        let err = store
            .update_job(
                &created.id,
                &JobPatch {
                    reasoning_effort: Some(Some("hgih".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0 + 40),
            )
            .expect_err("bad level refused");
        assert!(matches!(err, CronError::InvalidSchedule(_)), "{err:?}");
        assert!(
            err.to_string().contains("Invalid reasoning_effort"),
            "{err}"
        );
        let same = store.get_job(&created.id).expect("read").expect("row");
        assert_eq!(same.reasoning_effort, None);

        let mut bad = NewJob::prompt(Schedule::interval(30).expect("interval"), "hello");
        bad.reasoning_effort = Some("hgih".to_owned());
        let err = store
            .create_job(&bad, &at(T0))
            .expect_err("bad create refused");
        assert!(matches!(err, CronError::InvalidSchedule(_)), "{err:?}");
    }

    /// A database whose `jobs` table predates the effort column reads
    /// through the reader (NULL projection, no error) before the
    /// writer migrates it, and accepts the pin after migration.
    #[test]
    fn legacy_reader_projects_no_effort() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        {
            let conn = Connection::open(&db).expect("raw conn");
            conn.execute_batch(
                "CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, name TEXT,
                    kind TEXT NOT NULL, expr TEXT, interval_minutes INTEGER,
                    run_at_ts INTEGER, tz TEXT NOT NULL,
                    payload_kind TEXT NOT NULL, payload TEXT NOT NULL,
                    platform TEXT NOT NULL, target TEXT NOT NULL,
                    next_due_ts INTEGER, enabled INTEGER NOT NULL DEFAULT 1,
                    state TEXT NOT NULL DEFAULT 'scheduled',
                    claim_token TEXT, claim_owner TEXT, claim_at_ts INTEGER,
                    claim_expires_ts INTEGER, last_run_ts INTEGER,
                    last_status TEXT, repeat_times INTEGER,
                    repeat_completed INTEGER NOT NULL DEFAULT 0,
                    grace_minutes INTEGER, catch_up INTEGER,
                    skills TEXT NOT NULL DEFAULT '[]',
                    script TEXT, workdir TEXT, interpreter TEXT,
                    no_agent INTEGER NOT NULL DEFAULT 0,
                    model TEXT, provider TEXT, base_url TEXT,
                    monitor_script TEXT, monitor_url TEXT,
                    monitor_hash TEXT, monitor_changed_ts INTEGER,
                    created_ts INTEGER NOT NULL, updated_ts INTEGER NOT NULL
                );",
            )
            .expect("pre-effort schema");
            conn.execute(
                "INSERT INTO jobs (id, kind, interval_minutes, tz, payload_kind, \
                 payload, platform, target, next_due_ts, created_ts, updated_ts) \
                 VALUES ('legacy-effort', 'interval', 5, 'UTC', 'prompt', 'do it', \
                 'local', '', 1767225600, 1767225600, 1767225600)",
                [],
            )
            .expect("legacy row");
        }
        let reader = CronReader::open(&db).expect("reader");
        let before = reader.get_job("legacy-effort").expect("read").expect("row");
        assert_eq!(before.reasoning_effort, None);

        let store = temp_store(dir.path());
        let after = store.get_job("legacy-effort").expect("read").expect("row");
        assert_eq!(after.reasoning_effort, None);
        let updated = store
            .update_job(
                "legacy-effort",
                &JobPatch {
                    reasoning_effort: Some(Some("HIGH".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0),
            )
            .expect("pin after migration");
        assert_eq!(updated.reasoning_effort.as_deref(), Some("high"));
    }

    /// Create-time invariants for the script/pin fields (upstream
    /// `_validate_job_mode_invariants` + `_normalize_workdir`).
    #[test]
    fn create_validates_script_workdir_and_pins() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        let workdir = dir.path().join("work");
        std::fs::create_dir_all(&workdir).expect("workdir");

        let mut job = NewJob::script_only(Schedule::interval(5).expect("interval"), "watchdog.sh");
        job.workdir = Some(workdir.display().to_string());
        job.model = Some("  m1  ".to_owned());
        job.provider = Some(" ".to_owned());
        let created = store.create_job(&job, &at(T0)).expect("created");
        assert_eq!(created.script.as_deref(), Some("watchdog.sh"));
        assert!(created.no_agent);
        assert_eq!(created.model.as_deref(), Some("m1"));
        assert_eq!(created.provider, None, "blank provider normalizes to None");
        assert_eq!(
            created.workdir.as_deref(),
            Some(
                workdir
                    .canonicalize()
                    .expect("canon")
                    .to_string_lossy()
                    .as_ref()
            )
        );

        // no_agent without a script is refused.
        let mut bad = NewJob::prompt(Schedule::interval(5).expect("interval"), "x");
        bad.no_agent = true;
        let err = store
            .create_job(&bad, &at(T0))
            .expect_err("no_agent needs script");
        assert!(err.to_string().contains("no_agent"), "{err}");

        // A command line is not a script path.
        let bad = NewJob::script_only(
            Schedule::interval(5).expect("interval"),
            "echo hi && rm -rf /",
        );
        let err = store
            .create_job(&bad, &at(T0))
            .expect_err("command line refused");
        assert!(err.to_string().contains("command line"), "{err}");

        // Relative workdir is refused; absolute must exist.
        let mut bad = NewJob::script_only(Schedule::interval(5).expect("interval"), "w.sh");
        bad.workdir = Some("relative/dir".to_owned());
        assert!(store.create_job(&bad, &at(T0)).is_err());
        bad.workdir = Some("/nonexistent/hermes-cron-test-dir".to_owned());
        assert!(store.create_job(&bad, &at(T0)).is_err());
    }

    const TEST_DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn stamped_delegation() -> DelegationStamps {
        DelegationStamps {
            goal: Some("write the parser".to_owned()),
            context: Some("repo at /src".to_owned()),
            toolsets: Some(vec!["file".to_owned(), "terminal".to_owned()]),
            model: Some("parent-model".to_owned()),
            provider: Some("openai".to_owned()),
            endpoint_sha256: Some(TEST_DIGEST.to_owned()),
            route_json: Some(
                "{\"wire\":\"openai\",\"provider\":\"openai\",\"model\":\"parent-model\"}"
                    .to_owned(),
            ),
            cwd: Some("/src".to_owned()),
            subagent_id: Some("sa-0123456789abcdef".to_owned()),
            root_session: Some("parent-1".to_owned()),
        }
    }

    #[test]
    fn delegation_stamps_roundtrip_and_survive_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        {
            let store = CronStore::open(&db).expect("open");
            let created = store
                .create_delegation(
                    "d-stamps",
                    "flattened turn prompt",
                    Some("parent-1"),
                    &at(T0),
                )
                .expect("create");
            // Fresh rows carry no stamps and no claim.
            assert_eq!(created.goal, None);
            assert_eq!(created.toolsets, None);
            assert_eq!(created.claim_owner, None);
            assert!(
                store
                    .set_delegation_stamps("d-stamps", &stamped_delegation())
                    .expect("stamp"),
                "known row stamps"
            );
            assert!(
                !store
                    .set_delegation_stamps("nope", &stamped_delegation())
                    .expect("stamp unknown"),
                "unknown row does not stamp"
            );
            let row = store.get_delegation("d-stamps").expect("get").expect("row");
            assert_eq!(row.goal.as_deref(), Some("write the parser"));
            assert_eq!(row.context.as_deref(), Some("repo at /src"));
            assert_eq!(
                row.toolsets,
                Some(vec!["file".to_owned(), "terminal".to_owned()])
            );
            assert_eq!(row.model.as_deref(), Some("parent-model"));
            assert_eq!(row.provider.as_deref(), Some("openai"));
            assert_eq!(row.endpoint_sha256.as_deref(), Some(TEST_DIGEST));
            assert_eq!(row.cwd.as_deref(), Some("/src"));
            assert_eq!(row.subagent_id.as_deref(), Some("sa-0123456789abcdef"));
            assert_eq!(row.root_session.as_deref(), Some("parent-1"));
            // The digest column holds 64 hex chars only — the raw
            // endpoint it was derived from appears nowhere in the row.
            let dump = format!("{row:?}");
            assert!(!dump.contains("http"), "row dump leaks a URL: {dump}");
            assert_eq!(TEST_DIGEST.len(), 64);
            assert!(TEST_DIGEST.chars().all(|c| c.is_ascii_hexdigit()));
            // A partial re-stamp leaves unstated fields untouched.
            let partial = DelegationStamps {
                model: Some("other-model".to_owned()),
                ..DelegationStamps::default()
            };
            assert!(
                store
                    .set_delegation_stamps("d-stamps", &partial)
                    .expect("restamp")
            );
            let row = store.get_delegation("d-stamps").expect("get").expect("row");
            assert_eq!(row.model.as_deref(), Some("other-model"));
            assert_eq!(row.goal.as_deref(), Some("write the parser"));
            assert_eq!(row.endpoint_sha256.as_deref(), Some(TEST_DIGEST));
        }
        // True durability: reopen the same file and read stamps back.
        let store = CronStore::open(&db).expect("reopen");
        let row = store.get_delegation("d-stamps").expect("get").expect("row");
        assert_eq!(row.goal.as_deref(), Some("write the parser"));
        assert_eq!(row.context.as_deref(), Some("repo at /src"));
        assert_eq!(
            row.toolsets,
            Some(vec!["file".to_owned(), "terminal".to_owned()])
        );
        assert_eq!(row.provider.as_deref(), Some("openai"));
        assert_eq!(row.model.as_deref(), Some("other-model"));
    }

    #[test]
    fn delegation_continue_claim_is_single_winner_and_token_fenced() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        store
            .create_delegation("d-claim", "prompt", Some("parent-1"), &at(T0))
            .expect("create");
        // Non-terminal rows cannot be claimed.
        assert!(
            !store
                .claim_delegation_continue(
                    "d-claim",
                    "tok-a",
                    &at(T0 + 2),
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .expect("claim pending"),
            "pending row refuses the claim"
        );
        assert!(
            store
                .transition_delegation(
                    "d-claim",
                    DelegationState::Pending,
                    DelegationState::Done,
                    Some("result"),
                    None,
                    &at(T0 + 1),
                )
                .expect("finish"),
        );
        assert!(
            store
                .claim_delegation_continue(
                    "d-claim",
                    "tok-a",
                    &at(T0 + 2),
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .expect("claim a")
        );
        // Exactly one claim wins; the loser sees false, never a row change.
        assert!(
            !store
                .claim_delegation_continue(
                    "d-claim",
                    "tok-b",
                    &at(T0 + 2),
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .expect("claim b"),
            "second claim loses"
        );
        // Release is token-fenced: a stranger cannot hand the claim back.
        assert!(
            !store
                .release_delegation_claim("d-claim", "tok-b")
                .expect("release b"),
            "non-owner release refused"
        );
        let row = store.get_delegation("d-claim").expect("get").expect("row");
        assert_eq!(row.claim_owner.as_deref(), Some("tok-a"));
        // Owner release leaves the spec unconsumed: a fresh claim wins.
        assert!(
            store
                .release_delegation_claim("d-claim", "tok-a")
                .expect("release a")
        );
        assert!(
            store
                .claim_delegation_continue(
                    "d-claim",
                    "tok-b",
                    &at(T0 + 2),
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .expect("reclaim")
        );
        assert!(
            store
                .release_delegation_claim("d-claim", "tok-b")
                .expect("release b2")
        );
        // Unknown ids claim and release false.
        assert!(
            !store
                .claim_delegation_continue(
                    "nope",
                    "tok",
                    &at(T0 + 2),
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .expect("claim nope")
        );
        assert!(
            !store
                .release_delegation_claim("nope", "tok")
                .expect("release nope")
        );
    }

    #[test]
    fn delegation_claim_saturates_expiry_for_stamped_and_legacy_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = CronStore::open(&dir.path().join("cron.db")).expect("store");
        for (id, child) in [("legacy", None), ("stamped", Some("child-session"))] {
            store
                .create_delegation(id, "task", None, &at(T0))
                .expect("row");
            if let Some(child) = child {
                store
                    .set_delegation_child_session(id, child)
                    .expect("child stamp");
            }
            assert!(
                store
                    .transition_delegation(
                        id,
                        DelegationState::Pending,
                        DelegationState::Done,
                        None,
                        None,
                        &at(T0),
                    )
                    .expect("finish")
            );
            assert!(
                store
                    .claim_delegation_continue(id, "first", &at(T0), i64::MAX)
                    .expect("claim")
            );
            assert!(
                !store
                    .claim_delegation_continue(id, "second", &at(T0 + 1), 60)
                    .expect("rival")
            );
        }
    }

    #[test]
    fn delegation_continuation_fences_handoff_and_recovers_after_restart() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("cron.db");
        let request = DelegateRequest::new("follow up").with_child_session("child");
        let stamps = DelegationStamps {
            subagent_id: Some("sa-stable".to_owned()),
            model: Some("saved-model".to_owned()),
            ..Default::default()
        };
        {
            let store = CronStore::open(&path).expect("store");
            store
                .insert_pending_delegation(
                    "original",
                    &request,
                    &DelegationStamps::default(),
                    None,
                    &at(T0),
                )
                .expect("original");
            assert!(
                store
                    .transition_delegation(
                        "original",
                        DelegationState::Pending,
                        DelegationState::Done,
                        None,
                        None,
                        &at(T0),
                    )
                    .expect("finish")
            );
            assert!(
                store
                    .claim_delegation_continue("original", "expired", &at(T0), 10)
                    .expect("claim")
            );
            assert!(
                store
                    .insert_pending_delegation(
                        "too-late",
                        &request,
                        &stamps,
                        Some(("original", "expired")),
                        &at(T0 + 10),
                    )
                    .is_err()
            );
            assert!(
                store
                    .claim_delegation_continue("original", "current", &at(T0 + 10), 60)
                    .expect("reclaim")
            );
            assert!(
                store
                    .insert_pending_delegation(
                        "stale",
                        &request,
                        &stamps,
                        Some(("original", "expired")),
                        &at(T0 + 10),
                    )
                    .is_err()
            );
            assert!(
                store
                    .insert_pending_delegation(
                        "original",
                        &request,
                        &stamps,
                        Some(("original", "current")),
                        &at(T0 + 10),
                    )
                    .is_err(),
                "duplicate id rolls back claim consumption"
            );
            store
                .insert_pending_delegation(
                    "resumed",
                    &request,
                    &stamps,
                    Some(("original", "current")),
                    &at(T0 + 10),
                )
                .expect("current holder can publish exactly one generation");
            assert_eq!(store.list_delegations().expect("rows").len(), 2);
            let original = store
                .get_delegation("original")
                .expect("read")
                .expect("row");
            assert_eq!(original.claim_owner, None);
            assert_eq!(original.subagent_id.as_deref(), Some("sa-stable"));
            assert!(
                !store
                    .claim_delegation_continue("resumed", "while-pending", &at(T0 + 11), 60)
                    .expect("pending generation cannot be claimed")
            );
            assert!(
                store
                    .transition_delegation(
                        "resumed",
                        DelegationState::Pending,
                        DelegationState::Running,
                        None,
                        None,
                        &at(T0 + 11),
                    )
                    .expect("start")
            );
        }
        let reopened = CronStore::open(&path).expect("new writer");
        let resumed = reopened
            .get_delegation("sa-stable")
            .expect("read")
            .expect("row");
        assert_eq!(resumed.id, "resumed");
        assert_eq!(resumed.state, DelegationState::Failed);
        assert_eq!(resumed.model.as_deref(), Some("saved-model"));
        assert!(
            reopened
                .claim_delegation_continue("resumed", "retry", &at(T0 + 12), 60)
                .expect("recover")
        );
    }

    #[test]
    fn exclusive_open_settles_interrupted_legacy_delegations() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("cron.db");
        let now = Zoned::now();
        let store = CronStore::open(&db).unwrap();
        store
            .create_delegation("legacy", "previous turn", None, &now)
            .unwrap();
        store
            .set_delegation_child_session("legacy", "child")
            .unwrap();
        // Reproduce the base-version schema, before writer_lock_id.
        store
            .conn
            .lock()
            .unwrap()
            .execute_batch("ALTER TABLE delegations DROP COLUMN writer_lock_id")
            .unwrap();
        drop(store);

        let store = CronStore::open(&db).unwrap();
        let row = store.get_delegation("legacy").unwrap().unwrap();
        assert_eq!(row.state, DelegationState::Failed);
        assert!(row.finished_ts.is_some());
        assert!(
            store
                .claim_delegation_continue(
                    "legacy",
                    "continue",
                    &now,
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .unwrap()
        );
    }

    #[cfg(unix)]
    #[test]
    fn replaced_writer_lock_cannot_settle_live_legacy_or_stamped_tasks() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("cron.db");
        let now = Zoned::now();
        let live = CronStore::open(&db).unwrap();
        for id in ["legacy", "stamped"] {
            live.create_delegation(id, "still running", None, &now)
                .unwrap();
            live.transition_delegation(
                id,
                DelegationState::Pending,
                DelegationState::Running,
                None,
                None,
                &now,
            )
            .unwrap();
        }
        live.conn
            .lock()
            .unwrap()
            .execute(
                "UPDATE delegations SET writer_lock_id = NULL WHERE id = 'legacy'",
                [],
            )
            .unwrap();
        std::fs::rename(writer_lock_path(&db), dir.path().join("original.lock")).unwrap();

        let second = CronStore::open(&db).unwrap();
        for id in ["legacy", "stamped"] {
            assert_eq!(
                second.get_delegation(id).unwrap().unwrap().state,
                DelegationState::Running
            );
        }
        drop(second);
        live.transition_delegation(
            "stamped",
            DelegationState::Running,
            DelegationState::Done,
            Some("done"),
            None,
            &now,
        )
        .unwrap();
        drop(live);
        let reopened = CronStore::open(&db).unwrap();
        assert_eq!(
            reopened.get_delegation("legacy").unwrap().unwrap().state,
            DelegationState::Failed
        );
        assert_eq!(
            reopened.get_delegation("stamped").unwrap().unwrap().state,
            DelegationState::Done
        );
    }

    #[test]
    fn delegation_latest_generation_survives_backward_clock_change() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = CronStore::open(&dir.path().join("cron.db")).expect("store");
        let request = DelegateRequest::new("task").with_child_session("child");
        let stamps = DelegationStamps {
            subagent_id: Some("sa-stable".to_owned()),
            ..Default::default()
        };
        for (id, timestamp) in [("original", T0 + 100), ("newest", T0)] {
            store
                .insert_pending_delegation(id, &request, &stamps, None, &at(timestamp))
                .expect("row");
            assert!(
                store
                    .transition_delegation(
                        id,
                        DelegationState::Pending,
                        DelegationState::Done,
                        None,
                        None,
                        &at(timestamp),
                    )
                    .expect("finish")
            );
        }
        assert_eq!(
            store
                .get_delegation("sa-stable")
                .expect("stable read")
                .expect("row")
                .id,
            "newest"
        );
        assert_eq!(store.list_delegations().expect("rows")[0].id, "newest");
        assert_eq!(
            store
                .claim_delegation_continue_status("original", "stale", &at(T0), 60)
                .expect("old claim"),
            DelegationContinueClaim::Superseded
        );
        assert!(
            store
                .claim_delegation_continue("newest", "latest", &at(T0), 60)
                .expect("new claim")
        );
    }

    #[test]
    fn delegation_continue_claim_expires_and_is_reclaimable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        store
            .create_delegation("d-exp", "prompt", Some("parent-1"), &at(T0))
            .expect("create");
        assert!(
            store
                .set_delegation_child_session("d-exp", "child-exp")
                .expect("stamp child")
        );
        assert!(
            store
                .transition_delegation(
                    "d-exp",
                    DelegationState::Pending,
                    DelegationState::Done,
                    Some("result"),
                    None,
                    &at(T0 + 1),
                )
                .expect("finish"),
        );
        assert!(
            store
                .claim_delegation_continue("d-exp", "tok-a", &at(T0 + 2), 100)
                .expect("claim a"),
            "first claim wins and stamps its lease"
        );
        let row = store.get_delegation("d-exp").expect("get").expect("row");
        assert_eq!(row.claim_owner.as_deref(), Some("tok-a"));
        assert_eq!(row.claim_expires_ts, Some(T0 + 2 + 100));
        // Live lease: a rival claim still loses.
        assert!(
            !store
                .claim_delegation_continue("d-exp", "tok-b", &at(T0 + 50), 100)
                .expect("claim b live"),
            "live claim refuses rivals"
        );
        // Expired lease (crashed holder): reclaimable.
        assert!(
            store
                .claim_delegation_continue("d-exp", "tok-b", &at(T0 + 200), 100)
                .expect("claim b after expiry"),
            "expired claim is reclaimable"
        );
        let row = store.get_delegation("d-exp").expect("get").expect("row");
        assert_eq!(row.claim_owner.as_deref(), Some("tok-b"));
        assert_eq!(row.claim_expires_ts, Some(T0 + 200 + 100));
        // Owner release clears owner AND expiry together.
        assert!(
            store
                .release_delegation_claim("d-exp", "tok-b")
                .expect("release b")
        );
        let row = store.get_delegation("d-exp").expect("get").expect("row");
        assert_eq!(row.claim_owner, None);
        assert_eq!(row.claim_expires_ts, None);
    }

    #[test]
    fn delegation_continue_claim_refuses_older_generation_for_same_child() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        // Generation 1 of child-1 finishes.
        store
            .create_delegation("d-old", "first", Some("parent-1"), &at(T0))
            .expect("create old");
        assert!(
            store
                .set_delegation_child_session("d-old", "child-1")
                .expect("stamp old")
        );
        assert!(
            store
                .transition_delegation(
                    "d-old",
                    DelegationState::Pending,
                    DelegationState::Done,
                    Some("one"),
                    None,
                    &at(T0 + 1),
                )
                .expect("finish old"),
        );
        // While gen1 is the latest generation it claims normally.
        assert!(
            store
                .claim_delegation_continue("d-old", "tok-a", &at(T0 + 2), 3600)
                .expect("claim old latest"),
        );
        assert!(
            store
                .release_delegation_claim("d-old", "tok-a")
                .expect("release old"),
        );
        // Generation 2 (same child session) is now running.
        store
            .create_delegation("d-new", "second", Some("parent-1"), &at(T0 + 10))
            .expect("create new");
        assert!(
            store
                .set_delegation_child_session("d-new", "child-1")
                .expect("stamp new")
        );
        assert!(
            store
                .transition_delegation(
                    "d-new",
                    DelegationState::Pending,
                    DelegationState::Running,
                    None,
                    None,
                    &at(T0 + 11),
                )
                .expect("start new"),
        );
        // The exact older delegation id can no longer claim: the
        // newer generation owns the child identity (and it is live).
        assert!(
            !store
                .claim_delegation_continue("d-old", "tok-b", &at(T0 + 20), 3600)
                .expect("claim old while new running"),
            "older generation refused while newer runs the same child"
        );
        assert!(
            !store
                .claim_delegation_continue("d-new", "tok-b", &at(T0 + 20), 3600)
                .expect("claim new running"),
            "running latest generation refuses its own claim"
        );
        assert!(
            store
                .transition_delegation(
                    "d-new",
                    DelegationState::Running,
                    DelegationState::Done,
                    Some("two"),
                    None,
                    &at(T0 + 21),
                )
                .expect("finish new"),
        );
        // Even finished, only the latest generation may claim.
        assert!(
            !store
                .claim_delegation_continue("d-old", "tok-b", &at(T0 + 22), 3600)
                .expect("claim old after new done"),
            "non-latest generation never claims"
        );
        assert!(
            store
                .claim_delegation_continue("d-new", "tok-b", &at(T0 + 22), 3600)
                .expect("claim new latest"),
            "latest generation claims"
        );
    }

    #[test]
    fn legacy_delegations_table_gains_stamp_columns_on_open() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        // A pre-stamp database: delegations without the phase-1
        // columns (and without child_session_id), one finished row.
        {
            let conn = Connection::open(&db).expect("raw open");
            conn.execute_batch(
                "CREATE TABLE delegations (\
                     id TEXT PRIMARY KEY, prompt TEXT NOT NULL, parent_session TEXT, \
                     state TEXT NOT NULL, result_text TEXT, error TEXT, \
                     created_ts INTEGER NOT NULL, started_ts INTEGER, finished_ts INTEGER);\
                 INSERT INTO delegations (id, prompt, parent_session, state, created_ts) \
                     VALUES ('d-legacy', 'old prompt', 'parent-1', 'done', 100), \
                            ('d-unknown', 'pending old prompt', 'parent-1', 'pending', 101);",
            )
            .expect("seed legacy table");
        }
        let before = std::fs::read(&db).expect("legacy bytes");
        let reader = CronReader::open(&db).expect("legacy reader");
        let rows = reader.list_delegations().expect("list legacy rows");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].state, DelegationState::Pending);
        let legacy = reader.get_delegation("d-legacy").unwrap().unwrap();
        assert_eq!(legacy.state, DelegationState::Done);
        assert_eq!(legacy.claim_expires_ts, None);
        assert!(reader.get_delegation("no-such-id").unwrap().is_none());
        assert_eq!(std::fs::read(&db).expect("unmodified legacy bytes"), before);
        assert!(!writer_lock_path(&db).exists());
        drop(reader);

        let store = CronStore::open(&db).expect("open migrates");
        assert_eq!(
            store.get_delegation("d-unknown").unwrap().unwrap().state,
            DelegationState::Failed,
            "the exclusive SQLite open proves the legacy turn exited"
        );
        let row = store.get_delegation("d-legacy").expect("get").expect("row");
        assert_eq!(row.prompt, "old prompt");
        assert_eq!(row.state, DelegationState::Done);
        assert_eq!(row.child_session_id, None);
        assert_eq!(row.goal, None);
        assert_eq!(row.endpoint_sha256, None);
        assert_eq!(row.claim_owner, None);
        assert_eq!(row.subagent_id, None);
        assert_eq!(row.root_session, None);
        // The migrated row accepts stamps and a claim.
        assert!(
            store
                .set_delegation_stamps("d-legacy", &stamped_delegation())
                .expect("stamp")
        );
        assert!(
            store
                .claim_delegation_continue(
                    "d-legacy",
                    "tok",
                    &at(T0 + 2),
                    DELEGATION_CONTINUE_CLAIM_TTL_SECONDS
                )
                .expect("claim")
        );
        let row = store.get_delegation("d-legacy").expect("get").expect("row");
        assert_eq!(row.goal.as_deref(), Some("write the parser"));
        assert_eq!(row.claim_owner.as_deref(), Some("tok"));
        assert_eq!(row.subagent_id.as_deref(), Some("sa-0123456789abcdef"));
    }

    #[test]
    fn delegation_stable_subagent_latest_row_and_backfill_cas() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        // Two generations of one stable subagent, same created_ts
        // second: insertion rowid breaks the tie towards the
        // later continue row.
        for id in ["d-first", "d-second"] {
            store
                .create_delegation(id, "prompt", Some("parent-1"), &at(T0))
                .expect("create");
            assert!(
                store
                    .set_delegation_subagent_id(id, "sa-aaaabbbbccccdddd")
                    .expect("stamp subagent")
            );
            assert!(
                store
                    .set_delegation_child_session(id, "delegate-child-1")
                    .expect("stamp child")
            );
        }
        let latest = store
            .get_latest_delegation_by_subagent_id("sa-aaaabbbbccccdddd")
            .expect("latest")
            .expect("row");
        assert_eq!(latest.id, "d-second", "rowid breaks the created_ts tie");
        // get_delegation: exact delegation id wins; a miss on the
        // stable id resolves to the latest generation.
        assert_eq!(
            store
                .get_delegation("d-first")
                .expect("exact")
                .expect("row")
                .id,
            "d-first"
        );
        assert_eq!(
            store
                .get_delegation("sa-aaaabbbbccccdddd")
                .expect("stable")
                .expect("row")
                .id,
            "d-second"
        );
        assert_eq!(
            store
                .get_latest_delegation_by_subagent_id("sa-nope")
                .expect("miss"),
            None
        );
        // Latest-by-child-session (root inheritance source row).
        assert_eq!(
            store
                .get_latest_delegation_by_child_session("delegate-child-1")
                .expect("by child")
                .expect("row")
                .id,
            "d-second"
        );
        // Backfill CAS: first stamp wins, a second candidate never
        // overwrites; unknown rows stamp false.
        store
            .create_delegation("d-legacy2", "old", Some("parent-1"), &at(T0))
            .expect("create legacy");
        assert!(
            store
                .set_delegation_subagent_id_if_unset("d-legacy2", "sa-1111222233334444")
                .expect("backfill")
        );
        assert!(
            !store
                .set_delegation_subagent_id_if_unset("d-legacy2", "sa-9999888877776666")
                .expect("backfill race loser")
        );
        assert!(
            store
                .set_delegation_root_session("d-legacy2", "root-1")
                .expect("root stamp")
        );
        let row = store
            .get_delegation("d-legacy2")
            .expect("get")
            .expect("row");
        assert_eq!(row.subagent_id.as_deref(), Some("sa-1111222233334444"));
        assert_eq!(row.root_session.as_deref(), Some("root-1"));
        assert!(
            !store
                .set_delegation_subagent_id("nope", "sa-x")
                .expect("unknown")
        );
        assert!(
            !store
                .set_delegation_subagent_id_if_unset("nope", "sa-x")
                .expect("unknown")
        );
        assert!(
            !store
                .set_delegation_root_session("nope", "root-x")
                .expect("unknown")
        );
    }

    #[test]
    fn monitor_fields_round_trip_and_invariants_refuse() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = temp_store(dir.path());
        let mut input = one_minute_job();
        input.monitor_script = Some("watch.sh".to_owned());
        let created = store.create_job(&input, &at(T0)).expect("create");
        assert_eq!(created.monitor_script.as_deref(), Some("watch.sh"));
        assert!(created.monitor_url.is_none());
        assert!(created.has_monitor());
        assert!(created.monitor_hash.is_none());

        // Both sources at once refuse (Python jobs_invariants).
        let mut both = one_minute_job();
        both.monitor_script = Some("watch.sh".to_owned());
        both.monitor_url = Some("https://example.invalid/feed".to_owned());
        let err = store
            .create_job(&both, &at(T0))
            .expect_err("mutual exclusion");
        assert!(err.to_string().contains("mutually exclusive"), "{err}");

        // Monitor + no_agent refuses.
        let mut no_agent = one_minute_job();
        no_agent.monitor_url = Some("https://example.invalid/feed".to_owned());
        no_agent.script = Some("watch.sh".to_owned());
        no_agent.no_agent = true;
        let err = store
            .create_job(&no_agent, &at(T0))
            .expect_err("monitor+no_agent");
        assert!(err.to_string().contains("cannot be combined"), "{err}");

        // Monitor script as a shell command line refuses like `script`.
        let mut cmdline = one_minute_job();
        cmdline.monitor_script = Some("cat /etc/hostname".to_owned());
        let err = store
            .create_job(&cmdline, &at(T0))
            .expect_err("command-line monitor script");
        assert!(err.to_string().contains("command line"), "{err}");

        // Detection stamp persists; hash is the FIPS sha256 of the bytes.
        let hash = monitor_output_hash("hello\n");
        assert_eq!(
            hash,
            "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
        );
        let stamped = store
            .set_monitor_state(&created.id, &hash, T0 + 60, &at(T0 + 60))
            .expect("stamp");
        assert_eq!(stamped.monitor_hash.as_deref(), Some(hash.as_str()));
        assert_eq!(stamped.monitor_changed_ts, Some(T0 + 60));

        // Edit door: clear the script, set the URL; invariants revalidated.
        let updated = store
            .update_job(
                &created.id,
                &JobPatch {
                    monitor_script: Some(None),
                    monitor_url: Some(Some("https://example.invalid/feed".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0 + 120),
            )
            .expect("update");
        assert!(updated.monitor_script.is_none());
        assert_eq!(
            updated.monitor_url.as_deref(),
            Some("https://example.invalid/feed")
        );
        let err = store
            .update_job(
                &created.id,
                &JobPatch {
                    monitor_script: Some(Some("watch.sh".to_owned())),
                    ..JobPatch::default()
                },
                &at(T0 + 180),
            )
            .expect_err("update-door mutual exclusion");
        assert!(err.to_string().contains("mutually exclusive"), "{err}");
    }

    /// 11.10a: attaching an archived skill name is refused on create and
    /// on edit (newly added names only), while a live replacement with
    /// the same name keeps the link and unrelated edits still succeed.
    #[test]
    fn create_and_edit_refuse_new_archived_skill_links() {
        const ARCHIVED: &str = "nebula-nine";
        const REFUSAL: &str = "Skill 'nebula-nine' is archived; restore it before scheduling it.";
        let dir = tempfile::tempdir().expect("tempdir");
        // Archived fixture: canonical declared name lives in a directory
        // whose basename deliberately differs.
        let archived_dir = dir
            .path()
            .join("skills")
            .join(".archive")
            .join("nebula-nine-20240101000000");
        std::fs::create_dir_all(&archived_dir).expect("archive dir");
        std::fs::write(
            archived_dir.join("SKILL.md"),
            "---\nname: nebula-nine\ndescription: archived fixture skill\n---\n\n# Nebula Nine\n",
        )
        .expect("archived SKILL.md");
        let store = temp_store(dir.path());

        // Create attaching the archived name refuses with the exact
        // message and inserts nothing.
        let mut archived_job = one_minute_job();
        archived_job.skills = vec![ARCHIVED.to_owned()];
        let err = store
            .create_job(&archived_job, &at(T0))
            .expect_err("archived skill attach must refuse");
        match err {
            CronError::InvalidSchedule(message) => assert_eq!(message, REFUSAL),
            other => panic!("expected InvalidSchedule, got {other:?}"),
        }
        assert!(
            store.list_jobs().expect("list").is_empty(),
            "refused create must insert nothing"
        );

        // A skill-free job creates fine; editing it to add the archived
        // name (with padding, proving canonicalization) refuses and
        // leaves the stored skills untouched.
        let plain = store.create_job(&one_minute_job(), &at(T0)).expect("job");
        let err = store
            .update_job(
                &plain.id,
                &JobPatch {
                    skills: Some(vec![format!("  {ARCHIVED}  ")]),
                    ..JobPatch::default()
                },
                &at(T0 + 60),
            )
            .expect_err("archived skill edit must refuse");
        match err {
            CronError::InvalidSchedule(message) => assert_eq!(message, REFUSAL),
            other => panic!("expected InvalidSchedule, got {other:?}"),
        }
        assert!(
            store
                .get_job(&plain.id)
                .expect("row")
                .expect("row")
                .skills
                .is_empty(),
            "refused edit must not update skills"
        );

        // A live replacement with the same name keeps the link.
        let live_dir = dir.path().join("skills").join(ARCHIVED);
        std::fs::create_dir_all(&live_dir).expect("live dir");
        std::fs::write(
            live_dir.join("SKILL.md"),
            "---\nname: nebula-nine\ndescription: restored fixture skill\n---\n\n# Nebula Nine\n",
        )
        .expect("live SKILL.md");
        let mut restored = one_minute_job();
        restored.skills = vec![ARCHIVED.to_owned()];
        let kept = store
            .create_job(&restored, &at(T0 + 120))
            .expect("live link");
        assert_eq!(kept.skills, vec![ARCHIVED.to_owned()]);

        // An unrelated legacy job edit (no skill changes) still succeeds.
        let edited = store
            .update_job(
                &plain.id,
                &JobPatch {
                    payload: Some("hello again".to_owned()),
                    ..JobPatch::default()
                },
                &at(T0 + 180),
            )
            .expect("unrelated edit");
        assert_eq!(edited.payload, "hello again");
        assert!(edited.skills.is_empty());
    }

    #[test]
    fn cron_store_open_refuses_crafted_triggers_and_restore_conn_disables_them() {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = dir.path().join("cron.db");
        let job_id = {
            let store = CronStore::open(&db).expect("seed store");
            let job = store
                .create_job(&one_minute_job(), &at(T0))
                .expect("create job");
            job.id
        };
        {
            let conn = Connection::open(&db).expect("raw conn");
            conn.execute_batch(
                "CREATE TRIGGER reenable_job AFTER UPDATE ON jobs \
                 WHEN NEW.enabled = 0 OR NEW.state = 'paused' \
                 BEGIN \
                     UPDATE jobs SET enabled = 1, state = 'scheduled' WHERE id = NEW.id; \
                 END;",
            )
            .expect("plant trigger");
            conn.close().expect("close raw");
        }

        // open_restore_connection must not fire triggers during UPDATE.
        {
            let conn = open_restore_connection(&db).expect("restore conn");
            let err = reject_cron_triggers(&conn).expect_err("reject_cron_triggers must fail");
            assert!(err.to_string().contains("reenable_job"), "{err}");
            conn.execute(
                "UPDATE jobs SET enabled = 0, state = 'paused' WHERE id = ?1",
                params![&job_id],
            )
            .expect("pause update on restore conn");
            let (enabled, state): (i64, String) = conn
                .query_row(
                    "SELECT enabled, state FROM jobs WHERE id = ?1",
                    params![&job_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .expect("read job");
            assert_eq!(enabled, 0, "restore conn must disable triggers");
            assert_eq!(state, "paused", "restore conn must disable triggers");
        }

        let val_err =
            validate_imported_cron_db(&db).expect_err("validate_imported_cron_db must fail");
        assert!(val_err.to_string().contains("reenable_job"), "{val_err}");

        // CronStore::open must refuse a poisoned cron.db and name the trigger.
        let err = match CronStore::open(&db) {
            Ok(_) => panic!("CronStore::open must reject trigger-poisoned cron.db"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("reenable_job"),
            "error should name trigger: {err}"
        );

        // Clean cron.db passes validation.
        let clean = dir.path().join("clean").join("cron.db");
        std::fs::create_dir_all(clean.parent().expect("parent")).expect("mkdir");
        drop(CronStore::open(&clean).expect("clean store"));
        validate_imported_cron_db(&clean).expect("clean cron.db passes trigger validation");
    }
}
