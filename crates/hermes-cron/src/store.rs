//! [`CronStore`]: sole owner of one `cron.db` file (jobs + attempts ledger +
//! delegations), mirroring `hermes-store`'s holder pattern.
//!
//! Ownership (hard constraint 1): the caller injects the path; tests pass
//! throwaway paths inside `tempfile::TempDir`s. Sibling-owned basenames
//! (`state.db`, `credentials.db`, `metrics.db`, …) are refused outright —
//! this crate never cross-opens another component's database. The holder
//! takes an exclusive `fd-lock` writer lock on a `<db>.writer.lock` sidecar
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

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use jiff::ZonedDateTime as Zoned;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use crate::schedule::{MAX_COUNTED_SLOTS, Schedule, job_catches_up, resolve_zone, zoned_at};
use crate::{CronError, CronResult};

/// File basenames owned by sibling crates; opening one here is a violation.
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
    state         TEXT NOT NULL
                  CHECK (state IN ('pending', 'running', 'done', 'failed', 'cancelled')),
    result_text   TEXT,
    error         TEXT,
    created_ts    INTEGER NOT NULL,
    started_ts    INTEGER,
    finished_ts   INTEGER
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
        }
    }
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
/// `fd-lock` writer lock on the `<db>.writer.lock` sidecar for its lifetime,
/// so a second process cannot open the same file as a writer.
pub struct CronStore {
    path: PathBuf,
    conn: Mutex<Connection>,
    _writer_guard: fd_lock::RwLockWriteGuard<'static, File>,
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

const JOB_COLUMNS: &str = "id, name, kind, expr, interval_minutes, run_at_ts, tz, \
    payload_kind, payload, platform, target, next_due_ts, enabled, state, \
    claim_token, claim_owner, claim_expires_ts, last_run_ts, last_status, \
    repeat_times, repeat_completed, grace_minutes, catch_up";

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
    Ok(Job {
        id: row.get("id")?,
        name: row.get("name")?,
        schedule,
        tz: row.get("tz")?,
        payload_kind: row.get("payload_kind")?,
        payload: row.get("payload")?,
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
    })
}

impl CronStore {
    /// Open (creating if needed) the owned `cron.db` at `path` — only that
    /// path is opened, plus its sidecar lock. Sibling-owned basenames and
    /// schema init failures are errors, never silent fallbacks.
    pub fn open(path: &Path) -> CronResult<Self> {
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
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(writer_lock_path(path))?;
        let lock: &'static mut fd_lock::RwLock<File> =
            Box::leak(Box::new(fd_lock::RwLock::new(lock_file)));
        let writer_guard: fd_lock::RwLockWriteGuard<'static, File> = lock.write()?;

        let mut conn = Connection::open(path)?;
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
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(SCHEMA_SQL)?;
        tx.commit()?;
        Ok(Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
            _writer_guard: writer_guard,
        })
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
        if input.payload.trim().is_empty() && input.payload_kind != "script" {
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
        conn.execute(
            "INSERT INTO jobs (id, name, kind, expr, interval_minutes, run_at_ts, tz, \
             payload_kind, payload, platform, target, next_due_ts, enabled, state, \
             repeat_times, grace_minutes, catch_up, created_ts, updated_ts) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?18)",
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
                now_s,
            ],
        )?;
        drop(conn);
        self.get_job(&id)?
            .ok_or_else(|| CronError::NotFound(format!("job {id} vanished after insert")))
    }

    /// Fetch one job by id.
    pub fn get_job(&self, id: &str) -> CronResult<Option<Job>> {
        let conn = self.conn.lock().unwrap();
        let sql = format!("SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?1");
        conn.query_row(&sql, params![id], job_from_row)
            .optional()
            .map_err(CronError::from)
    }

    /// All jobs, oldest due first (nulls last), then id for stability.
    pub fn list_jobs(&self) -> CronResult<Vec<Job>> {
        let conn = self.conn.lock().unwrap();
        let sql = format!(
            "SELECT {JOB_COLUMNS} FROM jobs \
             ORDER BY next_due_ts IS NULL, next_due_ts, id"
        );
        let mut stmt = conn.prepare(&sql)?;
        let jobs = stmt
            .query_map([], job_from_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(jobs)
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

    /// Ids due at `now`: enabled, scheduled, slot reached, no live claim.
    /// Candidate pruning only — [`Self::claim_due`]'s CAS is authoritative.
    pub fn due_job_ids(&self, now: &Zoned) -> CronResult<Vec<String>> {
        let now_s = now_ts(now);
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id FROM jobs \
             WHERE enabled = 1 AND state = 'scheduled' \
               AND next_due_ts IS NOT NULL AND next_due_ts <= ?1 \
               AND (claim_token IS NULL OR claim_expires_ts IS NULL OR claim_expires_ts <= ?1) \
             ORDER BY next_due_ts, id",
        )?;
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
            tx.commit()?;
            return Ok(Some(ClaimedJob {
                job: snapshot,
                token,
                attempt_id,
                scheduled_ts,
                missed_count,
                fire: false,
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
        }))
    }

    /// Refresh a live claim's lease (Python `heartbeat_fire_claim`):
    /// compare-and-refresh on the token, so a stale runner cannot extend a
    /// claim another owner has since taken. Returns whether we still own it.
    pub fn heartbeat_claim(
        &self,
        job_id: &str,
        token: &str,
        now: &Zoned,
        claim_ttl_seconds: i64,
    ) -> CronResult<bool> {
        let now_s = now_ts(now);
        let conn = self.conn.lock().unwrap();
        let changed = conn.execute(
            "UPDATE jobs SET claim_at_ts = ?3, claim_expires_ts = ?4, updated_ts = ?3 \
             WHERE id = ?1 AND claim_token = ?2",
            params![job_id, token, now_s, now_s + claim_ttl_seconds],
        )?;
        Ok(changed == 1)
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
        let completed_count = job.repeat_completed + 1;
        let exhausted = job
            .repeat_times
            .is_some_and(|times| completed_count >= times);
        let once = !job.schedule.is_recurring();
        let (state, next_due) = if once || exhausted {
            (JobState::Completed.as_str(), None)
        } else {
            // next_due_ts already advanced at claim; keep current value.
            let current: Option<i64> = tx.query_row(
                "SELECT next_due_ts FROM jobs WHERE id = ?1",
                params![job_id],
                |r| r.get(0),
            )?;
            (JobState::Scheduled.as_str(), current)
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
            "INSERT INTO delegations (id, prompt, parent_session, state, created_ts) \
             VALUES (?1, ?2, ?3, 'pending', ?4)",
            params![id, prompt, parent_session, now_ts(now)],
        )?;
        drop(conn);
        self.get_delegation(id)?
            .ok_or_else(|| CronError::NotFound(format!("delegation {id}")))
    }

    /// Fetch one delegation row.
    pub fn get_delegation(&self, id: &str) -> CronResult<Option<DelegationRecord>> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT id, prompt, parent_session, state, result_text, error, \
             created_ts, started_ts, finished_ts FROM delegations WHERE id = ?1",
            params![id],
            delegation_from_row,
        )
        .optional()
        .map_err(CronError::from)
    }

    /// All delegation rows, newest first.
    pub fn list_delegations(&self) -> CronResult<Vec<DelegationRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, prompt, parent_session, state, result_text, error, \
             created_ts, started_ts, finished_ts FROM delegations \
             ORDER BY created_ts DESC, id DESC",
        )?;
        let rows = stmt
            .query_map([], delegation_from_row)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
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

/// One persisted delegation row.
#[derive(Debug, Clone, PartialEq)]
pub struct DelegationRecord {
    pub id: String,
    pub prompt: String,
    pub parent_session: Option<String>,
    pub state: DelegationState,
    pub result_text: Option<String>,
    pub error: Option<String>,
    pub created_ts: i64,
    pub started_ts: Option<i64>,
    pub finished_ts: Option<i64>,
}

fn delegation_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<DelegationRecord> {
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
    })
}
