//! The owned-database holder: one caller-supplied `kanban.db` path,
//! WAL mode, `BEGIN IMMEDIATE` write transactions with busy retry.
//!
//! Single-writer discipline comes from SQLite itself (WAL +
//! `BEGIN IMMEDIATE` + CAS `UPDATE ... WHERE status = expected` with
//! row-count checks), not from an advisory file lock — so two holders
//! (two dispatchers, threads or processes) racing on the same file can
//! never double-claim: exactly one CAS updates a row. Python reaches
//! the same invariant with a per-board dispatch lock plus CAS; the
//! lock only serializes ticks, the CAS is the correctness mechanism.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rusqlite::{
    Connection, ErrorCode, OpenFlags, OptionalExtension, Transaction, TransactionBehavior,
};

use crate::error::{KanbanError, KanbanResult};
use crate::types::{BlockKind, Task, TaskEvent, TaskRun, TaskStatus};

/// File names this crate must always refuse (hard constraint 1): they
/// belong to `hermes-store`, `hermes-secrets`, `hermes-cron`, and
/// `hermes-observe`.
const FOREIGN_DB_NAMES: [&str; 4] = ["state.db", "credentials.db", "cron.db", "metrics.db"];

/// SQLite busy timeout per attempt (ms). Python's default is 120 s
/// (`DEFAULT_BUSY_TIMEOUT_MS`); the write helper additionally retries
/// whole transactions, so a shorter per-attempt wait composes to the
/// same patience without hiding a wedged writer for two minutes.
const BUSY_TIMEOUT_MS: u64 = 10_000;

/// Total patience for acquiring the write lock, seconds.
const WRITE_PATIENCE_S: f64 = 30.0;

/// Sole holder for one owned `kanban.db` file.
pub struct KanbanDb {
    path: PathBuf,
    conn: Mutex<Connection>,
}

impl KanbanDb {
    /// Open (creating if absent) the owned database at `path` and apply
    /// the schema idempotently.
    ///
    /// Refuses foreign database names (`state.db`, `credentials.db`,
    /// `cron.db`, `metrics.db`) before touching the filesystem.
    /// Callers must pass a path inside this component's own profile
    /// home (tests pass throwaway `tempfile::TempDir` paths); the
    /// expected file name is `kanban.db`.
    pub fn open(path: &Path) -> KanbanResult<Self> {
        refuse_foreign(path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        // Serialize with a forced restore swapping this same path:
        // the guard is held through setup and schema migration, so a
        // board that opens mid-restore waits (or refuses after the
        // busy budget) instead of creating the file in a rename gap.
        let _open_guard = acquire_board_open_guard(path)?;
        Self::initialize(path, Connection::open(path)?)
    }

    /// Open an already-published database read-write and apply the
    /// schema idempotently, like [`Self::open`], but never create it:
    /// no directories and no file are made, and a missing path is an
    /// error. The dashboard opens named boards this way so a board
    /// removed between selection and open is not re-initialized as an
    /// empty one.
    pub fn open_existing(path: &Path) -> KanbanResult<Self> {
        refuse_foreign(path)?;
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        Self::initialize(path, conn)
    }

    /// Shared tail of the read-write opens: WAL, pragmas, schema, and
    /// the dashboard board identity.
    fn initialize(path: &Path, conn: Connection) -> KanbanResult<Self> {
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA foreign_keys=ON;\
             PRAGMA synchronous=FULL;",
        )?;
        conn.busy_timeout(Duration::from_millis(BUSY_TIMEOUT_MS))?;
        let mode: String = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(KanbanError::InvalidInput(format!(
                "journal_mode is {mode:?} for {}, expected WAL",
                path.display()
            )));
        }
        let db = Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
        };
        // Minted once per open, outside the retried callback, so a
        // replayed transaction inserts the same candidate. `OR IGNORE`
        // keeps an existing identity: it is minted exactly once per
        // database file and survives every later open.
        let candidate_id = uuid::Uuid::new_v4().to_string();
        db.write_txn(|tx| {
            crate::schema::migrate(tx)?;
            tx.execute(
                "INSERT OR IGNORE INTO kanban_meta(key,value) VALUES ('dashboard_board_id',?1)",
                [candidate_id.as_str()],
            )?;
            Ok(())
        })?;
        Ok(db)
    }

    /// The dashboard identity of this board database: a UUID minted
    /// when the schema was first initialized. A board directory whose
    /// database was replaced (deleted and re-created, or swapped for
    /// another file) carries a different identity, which is how a
    /// pinned dashboard operation detects the swap.
    pub fn board_identity(&self) -> KanbanResult<String> {
        self.with_connection(|conn| {
            let id: Option<String> = conn
                .query_row(
                    "SELECT value FROM kanban_meta WHERE key = 'dashboard_board_id'",
                    [],
                    |row| row.get(0),
                )
                .optional()?;
            id.filter(|value| !value.trim().is_empty()).ok_or_else(|| {
                KanbanError::InvalidInput(format!(
                    "kanban database {} has no dashboard board identity",
                    self.path.display()
                ))
            })
        })
    }

    /// Open an existing database read-only, for board-wide reads over
    /// a snapshot another process owns. Refuses foreign database
    /// names before touching the filesystem, creates no directories
    /// or file, changes no journal mode, and runs no migrations: a
    /// missing path is an error and the existing schema is used as-is.
    pub fn open_existing_read_only(path: &Path) -> KanbanResult<Self> {
        refuse_foreign(path)?;
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        conn.busy_timeout(Duration::from_millis(BUSY_TIMEOUT_MS))?;
        Ok(Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
        })
    }

    /// The owned database path this holder opened.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Run `f` against the connection (reads/inspection hook).
    pub fn with_connection<R>(
        &self,
        f: impl FnOnce(&Connection) -> KanbanResult<R>,
    ) -> KanbanResult<R> {
        let conn = self.conn.lock().map_err(|_| KanbanError::LockPoisoned)?;
        f(&conn)
    }

    /// Current stamped schema version (0 when the meta row is absent).
    pub fn schema_version(&self) -> KanbanResult<i64> {
        self.with_connection(|conn| {
            let v: Option<String> = conn
                .query_row(
                    "SELECT value FROM kanban_meta WHERE key = 'schema_version'",
                    [],
                    |row| row.get(0),
                )
                .optional()?;
            Ok(v.and_then(|s| s.trim().parse().ok()).unwrap_or(0))
        })
    }

    /// Highest board-wide event id, or 0 when the board has no
    /// events. The cursor unit is this integer id alone: task
    /// timestamps may tie or regress, so ordering never keys on them.
    pub fn latest_event_id(&self) -> KanbanResult<i64> {
        self.with_connection(|conn| {
            Ok(
                conn.query_row("SELECT COALESCE(MAX(id), 0) FROM task_events", [], |row| {
                    row.get(0)
                })?,
            )
        })
    }

    /// One ascending page of board-wide events after cursor `id`
    /// (at most 200). An empty page is just empty: no artificial
    /// cursor update is invented for the caller to apply.
    pub fn events_after(&self, id: i64) -> KanbanResult<Vec<TaskEvent>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, task_id, run_id, kind, payload, created_at FROM task_events \
                 WHERE id > ?1 ORDER BY id ASC LIMIT 200",
            )?;
            let mut rows = stmt.query([id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(event_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// Run `f` inside `BEGIN IMMEDIATE`, retrying the whole callback
    /// under lock contention until the patience budget expires.
    /// `f` must be idempotent under replay (a rolled-back attempt
    /// re-runs from scratch; every kernel write here is).
    pub(crate) fn write_txn<R>(
        &self,
        f: impl Fn(&Transaction<'_>) -> KanbanResult<R>,
    ) -> KanbanResult<R> {
        enum Attempt<R> {
            Done(R),
            Busy,
            Fatal(KanbanError),
        }
        let started = Instant::now();
        loop {
            let outcome = {
                let mut conn = self.conn.lock().map_err(|_| KanbanError::LockPoisoned)?;
                (|| -> Attempt<R> {
                    let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
                        Ok(tx) => tx,
                        Err(e) if is_busy_error(&e) => return Attempt::Busy,
                        Err(e) => return Attempt::Fatal(e.into()),
                    };
                    match f(&tx) {
                        Ok(value) => match tx.commit() {
                            Ok(()) => Attempt::Done(value),
                            Err(e) if is_busy_error(&e) => Attempt::Busy,
                            Err(e) => Attempt::Fatal(e.into()),
                        },
                        Err(err) => {
                            let _ = tx.rollback();
                            if matches!(&err, KanbanError::Sqlite(e) if is_busy_error(e)) {
                                Attempt::Busy
                            } else {
                                Attempt::Fatal(err)
                            }
                        }
                    }
                })()
            };
            match outcome {
                Attempt::Done(v) => return Ok(v),
                Attempt::Fatal(e) => return Err(e),
                Attempt::Busy => {
                    if started.elapsed().as_secs_f64() >= WRITE_PATIENCE_S {
                        return Err(KanbanError::WriteBusy {
                            waited_s: started.elapsed().as_secs_f64(),
                        });
                    }
                    std::thread::sleep(Duration::from_millis(retry_sleep_ms()));
                }
            }
        }
    }
}

/// Advisory open-serialization lock file for a board database
/// path: the DB file name gains the `.open.lock` suffix
/// (`kanban.db` -> `kanban.db.open.lock`), so staged-import
/// filtering already excludes it from publication. The lock is the
/// open file description itself (kernel flock): holding the
/// returned `File` holds the lock, dropping it releases it, and the
/// lock file is never unlinked. A forced restore holds this same
/// guard from before it probes any kanban destination until after
/// publish (and any rollback), so a board that opens mid-restore
/// contends here instead of racing the swap.
fn board_open_lock_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".open.lock");
    PathBuf::from(name)
}

#[cfg(unix)]
fn lock_board_open_nb(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: `flock` on a valid owned fd; the lock state lives in
    // the kernel keyed by this open file description, and we hold
    // the only fd for it.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
fn lock_board_open_nb(_file: &std::fs::File) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "exclusive kanban open locks require Unix flock; refusing to open the board unlocked",
    ))
}

/// Stamp this process's PID into the lock file (best-effort, the
/// flock is already held) so a refused contender can name the holder.
fn record_board_lock_pid(file: &std::fs::File) {
    use std::io::{Seek, SeekFrom, Write as _};
    let mut view: &std::fs::File = file;
    if view.seek(SeekFrom::Start(0)).is_ok() {
        let _ = view.set_len(0);
        let _ = write!(view, "{}", std::process::id());
    }
}

/// Try once to take the advisory open-serialization lock for the
/// board at `path` and return the open lock `File`: holding it pins
/// the lock through whatever the caller does next (a forced restore
/// holds it from before probing any kanban destination until after
/// publish and any rollback). Contention fails closed immediately
/// with [`KanbanError::WriteBusy`]; no directories or database
/// files are touched on failure beyond the lock file itself.
pub fn try_lock_board_open(path: &Path) -> KanbanResult<std::fs::File> {
    refuse_foreign(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let lock_path = board_open_lock_path(path);
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let file = options.open(&lock_path)?;
    match lock_board_open_nb(&file) {
        Ok(()) => {
            record_board_lock_pid(&file);
            Ok(file)
        }
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
            Err(KanbanError::WriteBusy { waited_s: 0.0 })
        }
        Err(e) => Err(KanbanError::from(e)),
    }
}

/// Take the board open-serialization lock, retrying contention to
/// the [`BUSY_TIMEOUT_MS`] budget. Normal opens use this; a forced
/// restore uses the immediate [`try_lock_board_open`] path and
/// refuses busy before moving anything.
fn acquire_board_open_guard(path: &Path) -> KanbanResult<std::fs::File> {
    let started = Instant::now();
    loop {
        match try_lock_board_open(path) {
            Ok(file) => return Ok(file),
            Err(KanbanError::WriteBusy { .. }) => {
                if started.elapsed() >= Duration::from_millis(BUSY_TIMEOUT_MS) {
                    return Err(KanbanError::WriteBusy {
                        waited_s: started.elapsed().as_secs_f64(),
                    });
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(other) => return Err(other),
        }
    }
}

/// Refuse another component's database file name (constraint 1),
/// before creating directories or touching the file.
pub(crate) fn refuse_foreign(path: &Path) -> KanbanResult<()> {
    let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
        return Err(KanbanError::InvalidInput(format!(
            "database path {} has no file name",
            path.display()
        )));
    };
    if FOREIGN_DB_NAMES
        .iter()
        .any(|f| name.eq_ignore_ascii_case(f))
    {
        return Err(KanbanError::ForeignDatabase {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

/// Whether a rusqlite failure is lock contention worth a retry.
pub(crate) fn is_busy_error(err: &rusqlite::Error) -> bool {
    match err {
        rusqlite::Error::SqliteFailure(ffi, _) => {
            ffi.code == ErrorCode::DatabaseBusy || ffi.code == ErrorCode::DatabaseLocked
        }
        _ => {
            let msg = err.to_string().to_lowercase();
            msg.contains("database is locked")
                || msg.contains("database table is locked")
                || msg.contains("database is busy")
        }
    }
}

/// Small decorrelated retry sleep (5–45 ms) from a process-local counter.
fn retry_sleep_ms() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    5 + (n.wrapping_mul(7) % 41)
}

/// Current epoch seconds — the default clock when a caller does not
/// inject `now` (tests inject explicit times for lease control).
pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// `host:pid:nonce` claim-lock identity (Python `_claimer_id` is
/// `host:pid`; the nonce keeps two claimers on one host distinct).
pub(crate) fn claimer_id() -> String {
    let host = std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".to_string());
    let host = if host.trim().is_empty() {
        "unknown".to_string()
    } else {
        host
    };
    format!(
        "{host}:{}:{}",
        std::process::id(),
        &uuid::Uuid::new_v4().simple().to_string()[..8]
    )
}

/// Truncate failure text to `limit` chars (Python caps at 500).
pub(crate) fn cap_chars(s: &str, limit: usize) -> String {
    if s.chars().count() <= limit {
        s.to_string()
    } else {
        s.chars().take(limit).collect()
    }
}

/// First non-blank line, capped (Python `_first_line`).
pub(crate) fn first_line(s: Option<&str>, limit: usize) -> String {
    match s {
        None => String::new(),
        Some(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return String::new();
            }
            cap_chars(trimmed.lines().next().unwrap_or(""), limit)
        }
    }
}

/// Whether `s` has any non-whitespace content.
pub(crate) fn substantive(s: Option<&str>) -> bool {
    s.map(|t| !t.trim().is_empty()).unwrap_or(false)
}

/// Column list for task row mapping (single source for SELECTs).
pub(crate) const TASK_COLUMNS: &str = "id, title, body, assignee, status, priority, \
    created_by, created_at, started_at, completed_at, workspace_kind, workspace_path, \
    branch_name, project_id, claim_lock, claim_expires, tenant, result, idempotency_key, \
    consecutive_failures, worker_pid, worker_started_at, last_failure_error, \
    max_runtime_seconds, last_heartbeat_at, current_run_id, skills, model_override, \
    provider_override, reasoning_effort, max_retries, goal_mode, goal_max_turns, \
    session_id, block_kind, block_recurrences, completion_contract, scheduled_until, \
    pr_url, pr_expected_head_sha";

/// Map a `tasks` row. Unknown status is a typed error, never a panic;
/// an unknown `block_kind` string degrades lossily to `None` (Python
/// `_lossy_text` behaviour for outside writers).
pub(crate) fn task_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Task> {
    let status_raw: String = row.get("status")?;
    // Carry the offending string in InvalidColumnName so `map_task_err`
    // can report it precisely as `InvalidStatus`.
    let status = TaskStatus::from_db_str(&status_raw)
        .ok_or_else(|| rusqlite::Error::InvalidColumnName(status_raw.clone()))?;
    let block_kind_raw: Option<String> = row.get("block_kind")?;
    let skills_raw: Option<String> = row.get("skills")?;
    let skills = skills_raw.and_then(|s| {
        serde_json::from_str::<Vec<serde_json::Value>>(&s)
            .ok()
            .map(|vals| {
                vals.iter()
                    .filter_map(|v| v.as_str().map(|t| t.to_string()))
                    .collect::<Vec<String>>()
            })
    });
    Ok(Task {
        id: row.get("id")?,
        title: row.get("title")?,
        body: row.get("body")?,
        assignee: row.get("assignee")?,
        status,
        priority: row.get("priority")?,
        created_by: row.get("created_by")?,
        created_at: row.get("created_at")?,
        started_at: row.get("started_at")?,
        completed_at: row.get("completed_at")?,
        workspace_kind: row.get("workspace_kind")?,
        workspace_path: row.get("workspace_path")?,
        branch_name: row.get("branch_name")?,
        project_id: row.get("project_id")?,
        claim_lock: row.get("claim_lock")?,
        claim_expires: row.get("claim_expires")?,
        tenant: row.get("tenant")?,
        result: row.get("result")?,
        idempotency_key: row.get("idempotency_key")?,
        consecutive_failures: row.get("consecutive_failures")?,
        worker_pid: row.get("worker_pid")?,
        worker_started_at: row.get("worker_started_at")?,
        last_failure_error: row.get("last_failure_error")?,
        max_runtime_seconds: row.get("max_runtime_seconds")?,
        last_heartbeat_at: row.get("last_heartbeat_at")?,
        current_run_id: row.get("current_run_id")?,
        skills,
        model_override: row.get("model_override")?,
        provider_override: row.get("provider_override")?,
        reasoning_effort: row.get("reasoning_effort")?,
        max_retries: row.get("max_retries")?,
        goal_mode: row.get::<_, i64>("goal_mode")? != 0,
        goal_max_turns: row.get("goal_max_turns")?,
        session_id: row.get("session_id")?,
        block_kind: block_kind_raw.as_deref().and_then(BlockKind::from_db_str),
        block_recurrences: row.get("block_recurrences")?,
        completion_contract: row.get("completion_contract")?,
        scheduled_until: row.get("scheduled_until")?,
        pr_url: row.get("pr_url")?,
        pr_expected_head_sha: row.get("pr_expected_head_sha")?,
    })
}

/// Map a typed status failure into [`KanbanError::InvalidStatus`].
/// `task_from_row` signals it via `InvalidColumnName`; reads translate.
pub(crate) fn map_task_err(_task_id: &str, err: rusqlite::Error) -> KanbanError {
    match err {
        rusqlite::Error::InvalidColumnName(name) => KanbanError::InvalidStatus(name.to_string()),
        other => other.into(),
    }
}

/// Load one task inside any connection/transaction.
pub(crate) fn load_task(conn: &Connection, task_id: &str) -> KanbanResult<Option<Task>> {
    let sql = format!("SELECT {TASK_COLUMNS} FROM tasks WHERE id = ?1");
    match conn.query_row(&sql, [task_id], task_from_row) {
        Ok(t) => Ok(Some(t)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(map_task_err(task_id, e)),
    }
}

/// Map a `task_runs` row.
pub(crate) fn run_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TaskRun> {
    Ok(TaskRun {
        id: row.get("id")?,
        task_id: row.get("task_id")?,
        profile: row.get("profile")?,
        step_key: row.get("step_key")?,
        status: row.get("status")?,
        claim_lock: row.get("claim_lock")?,
        claim_expires: row.get("claim_expires")?,
        worker_pid: row.get("worker_pid")?,
        worker_started_at: row.get("worker_started_at")?,
        max_runtime_seconds: row.get("max_runtime_seconds")?,
        last_heartbeat_at: row.get("last_heartbeat_at")?,
        started_at: row.get("started_at")?,
        ended_at: row.get("ended_at")?,
        outcome: row.get("outcome")?,
        summary: row.get("summary")?,
        metadata: row.get("metadata")?,
        error: row.get("error")?,
    })
}

/// Map a `task_events` row.
pub(crate) fn event_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TaskEvent> {
    Ok(TaskEvent {
        id: row.get("id")?,
        task_id: row.get("task_id")?,
        run_id: row.get("run_id")?,
        kind: row.get("kind")?,
        payload: row.get("payload")?,
        created_at: row.get("created_at")?,
    })
}

// --- Transaction-internal helpers shared by kernel operations ---

/// Append one `task_events` row (caller holds the write txn).
pub(crate) fn append_event(
    tx: &Transaction<'_>,
    task_id: &str,
    kind: &str,
    payload: Option<serde_json::Value>,
    run_id: Option<i64>,
    now: i64,
) -> KanbanResult<i64> {
    let payload_text = payload.map(|v| v.to_string());
    tx.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        rusqlite::params![task_id, run_id, kind, payload_text, now],
    )?;
    Ok(tx.last_insert_rowid())
}

/// The task's `current_run_id`, if any.
pub(crate) fn current_run_id(conn: &Connection, task_id: &str) -> KanbanResult<Option<i64>> {
    Ok(conn
        .query_row(
            "SELECT current_run_id FROM tasks WHERE id = ?1",
            [task_id],
            |row| row.get::<_, Option<i64>>(0),
        )
        .optional()?
        .flatten())
}

/// Parameters for closing a run (Python `_end_run` kwargs).
#[derive(Debug, Clone)]
pub(crate) struct EndRun<'a> {
    pub outcome: &'a str,
    /// Run status; defaults to `outcome` when `None`.
    pub status: Option<&'a str>,
    pub summary: Option<&'a str>,
    pub error: Option<&'a str>,
    pub metadata: Option<serde_json::Value>,
    pub now: i64,
}

impl<'a> EndRun<'a> {
    /// Bare close: outcome only, no summary/error/metadata.
    pub(crate) fn new(outcome: &'a str, now: i64) -> Self {
        Self {
            outcome,
            status: None,
            summary: None,
            error: None,
            metadata: None,
            now,
        }
    }
}

/// Close the active run (status defaults to outcome) and clear
/// `current_run_id`. Run pid/lock evidence stays on the closed row
/// (Python `_end_run`); returns the closed run id, if any.
pub(crate) fn end_run(
    tx: &Transaction<'_>,
    task_id: &str,
    end: &EndRun<'_>,
) -> KanbanResult<Option<i64>> {
    let Some(run_id) = current_run_id(tx, task_id)? else {
        return Ok(None);
    };
    let metadata_text = end.metadata.clone().map(|v| v.to_string());
    tx.execute(
        "UPDATE task_runs SET status = ?1, outcome = ?2, summary = ?3, error = ?4, \
            metadata = ?5, ended_at = ?6, claim_expires = NULL \
         WHERE id = ?7 AND ended_at IS NULL",
        rusqlite::params![
            end.status.unwrap_or(end.outcome),
            end.outcome,
            end.summary,
            end.error,
            metadata_text,
            end.now,
            run_id
        ],
    )?;
    tx.execute(
        "UPDATE tasks SET current_run_id = NULL WHERE id = ?1",
        [task_id],
    )?;
    Ok(Some(run_id))
}

/// Insert a zero-duration closed run for a never-claimed task so
/// handoff fields survive (Python `_synthesize_ended_run`).
pub(crate) fn synthesize_ended_run(
    tx: &Transaction<'_>,
    task_id: &str,
    outcome: &str,
    summary: Option<&str>,
    metadata: Option<serde_json::Value>,
    profile: Option<String>,
    now: i64,
) -> KanbanResult<i64> {
    let (assignee, step_key): (Option<String>, Option<String>) = tx
        .query_row(
            "SELECT assignee, current_step_key FROM tasks WHERE id = ?1",
            [task_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?
        .unwrap_or((None, None));
    let metadata_text = metadata.map(|v| v.to_string());
    tx.execute(
        "INSERT INTO task_runs \
            (task_id, profile, step_key, status, outcome, summary, metadata, started_at, ended_at) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        rusqlite::params![
            task_id,
            profile.or(assignee),
            step_key,
            outcome,
            outcome,
            summary,
            metadata_text,
            now,
            now
        ],
    )?;
    Ok(tx.last_insert_rowid())
}

/// `_end_run`, synthesizing a closed run when none was active and
/// `synthesize` holds.
pub(crate) fn end_or_synthesize_run(
    tx: &Transaction<'_>,
    task_id: &str,
    end: &EndRun<'_>,
    synthesize: bool,
    profile: Option<String>,
) -> KanbanResult<Option<i64>> {
    if let Some(run_id) = end_run(tx, task_id, end)? {
        return Ok(Some(run_id));
    }
    if synthesize {
        Ok(Some(synthesize_ended_run(
            tx,
            task_id,
            end.outcome,
            end.summary,
            end.metadata.clone(),
            profile,
            end.now,
        )?))
    } else {
        Ok(None)
    }
}

/// Whether every direct parent is `done`/`archived` (vacuously true
/// with no parents). Missing parent rows count as unsatisfied.
pub(crate) fn parents_satisfied(conn: &Connection, task_id: &str) -> KanbanResult<bool> {
    let n: i64 = conn.query_row(
        "SELECT COUNT(*) FROM task_links l \
         LEFT JOIN tasks p ON p.id = l.parent_id \
         WHERE l.child_id = ?1 AND (p.id IS NULL OR p.status NOT IN ('done', 'archived'))",
        [task_id],
        |row| row.get(0),
    )?;
    Ok(n == 0)
}

/// `(parent_id, status)` for every unsatisfied direct parent, id order.
pub(crate) fn unsatisfied_parents(
    conn: &Connection,
    task_id: &str,
) -> KanbanResult<Vec<(String, String)>> {
    let mut stmt = conn.prepare(
        "SELECT p.id, p.status FROM task_links l \
         JOIN tasks p ON p.id = l.parent_id \
         WHERE l.child_id = ?1 AND p.status NOT IN ('done', 'archived') \
         ORDER BY p.id",
    )?;
    let mut rows = stmt.query([task_id])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        out.push((row.get(0)?, row.get(1)?));
    }
    Ok(out)
}

/// `ready` if every parent is terminal else `todo` (Python
/// `_landing_status_after_parents`).
pub(crate) fn landing_status(conn: &Connection, task_id: &str) -> KanbanResult<TaskStatus> {
    Ok(if parents_satisfied(conn, task_id)? {
        TaskStatus::Ready
    } else {
        TaskStatus::Todo
    })
}

/// Newest event payload of `kind` (optionally scoped to a run), parsed
/// leniently: malformed JSON reads as an empty object, never panics.
pub(crate) fn latest_event_payload(
    conn: &Connection,
    task_id: &str,
    kind: &str,
    run_id: Option<i64>,
) -> KanbanResult<Option<serde_json::Value>> {
    let raw: Option<Option<String>> = match run_id {
        Some(rid) => conn
            .query_row(
                "SELECT payload FROM task_events WHERE task_id = ?1 AND kind = ?2 AND run_id = ?3 \
                 ORDER BY id DESC LIMIT 1",
                rusqlite::params![task_id, kind, rid],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?,
        None => conn
            .query_row(
                "SELECT payload FROM task_events WHERE task_id = ?1 AND kind = ?2 \
                 ORDER BY id DESC LIMIT 1",
                rusqlite::params![task_id, kind],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?,
    };
    Ok(raw
        .flatten()
        .map(|s| serde_json::from_str::<serde_json::Value>(&s).unwrap_or(serde_json::Value::Null)))
}

/// The newest `review_requested` event: the current review
/// cycle's handoff record. `run_id` links the cycle to the
/// closing implementer run row carrying the handoff
/// summary/metadata.
pub(crate) struct ReviewRequestedEvent {
    pub event_id: i64,
    pub run_id: Option<i64>,
    pub payload: Option<serde_json::Value>,
}

/// Newest `review_requested` event for a task, if any. Payload
/// parsing is lenient, like [`latest_event_payload`].
pub(crate) fn latest_review_requested_event(
    conn: &Connection,
    task_id: &str,
) -> KanbanResult<Option<ReviewRequestedEvent>> {
    let row: Option<(i64, Option<i64>, Option<String>)> = conn
        .query_row(
            "SELECT id, run_id, payload FROM task_events \
             WHERE task_id = ?1 AND kind = 'review_requested' \
             ORDER BY id DESC LIMIT 1",
            [task_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    Ok(row.map(|(event_id, run_id, payload)| ReviewRequestedEvent {
        event_id,
        run_id,
        payload: payload.map(|s| {
            serde_json::from_str::<serde_json::Value>(&s).unwrap_or(serde_json::Value::Null)
        }),
    }))
}

/// Start of the implementation phase for the latest review request, or
/// `None` if that request no longer belongs to an active review. Derive
/// the boundary from lifecycle events, including events written before
/// this check existed. Attachments committed with a handoff precede
/// its request event and must remain after the boundary.
pub(crate) fn review_cycle_boundary(
    conn: &Connection,
    task_id: &str,
    cycle_event_id: i64,
) -> KanbanResult<Option<i64>> {
    let (mut boundary, mut review_pending): (i64, bool) = conn
        .query_row(
            "SELECT id, kind = 'review_requested' FROM task_events \
             WHERE task_id = ?1 AND id < ?2 \
               AND kind IN ('review_requested', 'changes_requested', \
                            'review_reopened', 'completed', 'archived') \
             ORDER BY id DESC LIMIT 1",
            rusqlite::params![task_id, cycle_event_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?
        .unwrap_or_default();
    let mut stmt = conn.prepare(
        "SELECT id, kind, payload FROM task_events \
         WHERE task_id = ?1 AND id > ?2 \
           AND kind IN ('review_requested', 'changes_requested', 'review_reopened', \
                        'completed', 'archived', 'claimed', 'dependency_wait', \
                        'scheduled', 'unblocked', 'promoted', 'promoted_manual', \
                        'status', 'blocked', 'block_loop_detected', 'decomposed', \
                        'reclaimed', 'stale', 'timed_out', 'failed', 'crashed', \
                        'spawn_failed', 'rate_limited', 'cancelled', 'gave_up') ORDER BY id",
    )?;
    let mut rows = stmt.query(rusqlite::params![task_id, boundary])?;
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        if id == cycle_event_id {
            review_pending = true;
            continue;
        }
        if !review_pending {
            continue;
        }
        let kind: String = row.get(1)?;
        let raw: Option<String> = row.get(2)?;
        let payload = raw
            .as_deref()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
            .unwrap_or_default();
        let phase = |key| payload.get(key).and_then(serde_json::Value::as_str);
        let from_review = phase("source_status") == Some("review");
        let ends_review = match kind.as_str() {
            "changes_requested"
            | "review_reopened"
            | "completed"
            | "archived"
            | "scheduled"
            | "promoted_manual"
            | "block_loop_detected"
            | "decomposed" => true,
            "claimed" | "dependency_wait" => {
                // Before a replacement request, exclude evidence from
                // before the reviewer took over. A wait or claim after
                // the current request keeps that request's evidence.
                if from_review && id < cycle_event_id {
                    boundary = id;
                }
                !from_review
            }
            // Legacy Ready promotions/unblocks omitted the payload.
            "promoted" => phase("status") != Some("review"),
            "unblocked" => !matches!(
                (phase("status"), phase("resume_status")),
                (Some("review"), _) | (Some("todo"), Some("review"))
            ),
            "status" => phase("status")
                .or_else(|| phase("to"))
                .or_else(|| phase("new_status"))
                .is_some_and(|status| status != "review"),
            "blocked" => phase("source_status") == Some("ready"),
            "reclaimed" | "stale" | "timed_out" | "failed" | "crashed" | "spawn_failed"
            | "rate_limited" | "cancelled" | "gave_up" => phase("retry_status") != Some("review"),
            _ => false,
        };
        if ends_review {
            boundary = id;
            review_pending = false;
        }
    }
    Ok(review_pending.then_some(boundary))
}

/// True when the newest `blocked`/`unblocked` event is `blocked`, or a
/// sticky `gave_up` trip postdates the last `unblocked` (Python
/// `_has_sticky_block`). Sticky blocks wait for an operator.
pub(crate) fn has_sticky_block(conn: &Connection, task_id: &str) -> KanbanResult<bool> {
    let newest: Option<String> = conn
        .query_row(
            "SELECT kind FROM task_events \
             WHERE task_id = ?1 AND kind IN ('blocked', 'unblocked') \
             ORDER BY id DESC LIMIT 1",
            [task_id],
            |row| row.get(0),
        )
        .optional()?;
    if newest.as_deref() == Some("blocked") {
        return Ok(true);
    }
    // Newest gave_up after the last unblocked, with sticky=true.
    let trip: Option<String> = conn
        .query_row(
            "SELECT payload FROM task_events \
             WHERE task_id = ?1 AND kind = 'gave_up' AND id > COALESCE( \
                 (SELECT MAX(id) FROM task_events WHERE task_id = ?1 AND kind = 'unblocked'), 0) \
             ORDER BY id DESC LIMIT 1",
            [task_id],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    if let Some(text) = trip
        && let Ok(payload) = serde_json::from_str::<serde_json::Value>(&text)
    {
        return Ok(payload
            .get("sticky")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
    }
    Ok(false)
}

/// `review` when the newest lifecycle event carries a review
/// resume/retry/source status, else `ready` (Python
/// `_resume_status_from_events`).
pub(crate) fn resume_status(conn: &Connection, task_id: &str) -> KanbanResult<TaskStatus> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT payload FROM task_events WHERE task_id = ?1 AND kind IN \
                 ('blocked', 'block_loop_detected', 'dependency_wait', 'gave_up', \
                  'unblocked', 'changes_requested', 'review_reopened', 'status', \
                  'reclaimed', 'stale', 'timed_out', 'crashed', 'spawn_failed', 'rate_limited') \
             ORDER BY id DESC LIMIT 1",
            [task_id],
            |row| row.get(0),
        )
        .optional()?
        .flatten();
    if let Some(text) = raw
        && let Ok(payload) = serde_json::from_str::<serde_json::Value>(&text)
    {
        for key in ["resume_status", "retry_status", "source_status"] {
            if payload.get(key).and_then(|v| v.as_str()) == Some("review") {
                return Ok(TaskStatus::Review);
            }
        }
    }
    Ok(TaskStatus::Ready)
}

/// Retry phase for a run: `review` when its `claimed` event says it
/// was claimed from review, else `ready` (Python `_retry_status_for_run`).
pub(crate) fn retry_status_for_run(
    conn: &Connection,
    task_id: &str,
    run_id: Option<i64>,
) -> KanbanResult<TaskStatus> {
    let rid = match run_id {
        Some(r) => Some(r),
        None => current_run_id(conn, task_id)?,
    };
    if let Some(rid) = rid
        && let Some(payload) = latest_event_payload(conn, task_id, "claimed", Some(rid))?
        && payload.get("source_status").and_then(|v| v.as_str()) == Some("review")
    {
        return Ok(TaskStatus::Review);
    }
    Ok(TaskStatus::Ready)
}

/// Close a leaked still-`running` run when the task sits in one of
/// `statuses` (invariant recovery on unblock/reclaim paths).
pub(crate) fn reclaim_dangling_run_in(
    tx: &Transaction<'_>,
    task_id: &str,
    statuses: &[TaskStatus],
    now: i64,
) -> KanbanResult<()> {
    let Some(task) = load_task(tx, task_id)? else {
        return Ok(());
    };
    if !statuses.contains(&task.status) {
        return Ok(());
    }
    if current_run_id(tx, task_id)?.is_some() {
        end_run(
            tx,
            task_id,
            &EndRun {
                status: Some("reclaimed"),
                ..EndRun::new("reclaimed", now)
            },
        )?;
    }
    Ok(())
}

/// Whether a task row carries a live worker claim worth fencing.
/// An unexpired lease (`claim_lock` present, `claim_expires > now`,
/// still `running`) counts as live ownership regardless of whether a
/// worker PID was recorded: the in-process dispatcher leases without
/// a PID, so requiring one would let a caller passing no run id clear
/// a live claim. A recorded PID strengthens the fence but its absence
/// never frees a live lease. Python additionally requires a live
/// PID plus fingerprint from its spawned workers; this kernel never
/// spawns or signals workers itself (see crate docs).
pub(crate) fn claim_is_live(task: &Task, now: i64) -> bool {
    task.status == TaskStatus::Running
        && task.claim_lock.is_some()
        && task.claim_expires.map(|e| e > now).unwrap_or(false)
}

/// Whether a live claim must refuse a transition: the claim is live,
/// no audited operator force is asserted, and the caller did not
/// prove ownership with the matching current run id. `None` never
/// proves ownership of a live claim, and a mismatched supplied id
/// does not either — only `Some(current_run_id)` does.
pub(crate) fn live_claim_blocks(
    task: &Task,
    now: i64,
    expected_run_id: Option<i64>,
    force: bool,
) -> bool {
    claim_is_live(task, now)
        && !force
        && !matches!(expected_run_id, Some(run) if Some(run) == task.current_run_id)
}

#[cfg(test)]
mod review_write_tests {
    use super::*;
    use crate::{CompleteOpts, CreateTask};
    use std::sync::mpsc;

    #[test]
    fn completion_checks_the_review_cycle_after_acquiring_its_write_lock() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("kanban.db");
        let db = KanbanDb::open(&path).unwrap();
        let task = db
            .create_task(
                &CreateTask {
                    title: "Review replaced while approval waits".into(),
                    assignee: Some("worker".into()),
                    ..Default::default()
                },
                1,
            )
            .unwrap();
        assert!(
            db.request_review(&task.id, Some("initial report"), None, None, false, 2)
                .unwrap()
        );

        let (waiting_tx, waiting_rx) = mpsc::channel();
        let (committed_tx, committed_rx) = mpsc::channel();
        db.conn
            .lock()
            .unwrap()
            .busy_handler(Some(move |_| {
                waiting_tx.send(()).is_ok()
                    && committed_rx.recv_timeout(Duration::from_secs(5)).is_ok()
            }))
            .unwrap();

        let mut other = Connection::open(&path).unwrap();
        let handoff = other
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .unwrap();
        // The task's latest committed cycle still has evidence while this
        // writer closes that cycle and requests a new review without evidence.
        append_event(&handoff, &task.id, "review_reopened", None, None, 3).unwrap();
        append_event(&handoff, &task.id, "review_requested", None, None, 4).unwrap();

        std::thread::scope(|scope| {
            let approval = scope.spawn(|| db.complete_task(&task.id, &CompleteOpts::default(), 5));
            waiting_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            handoff.commit().unwrap();
            committed_tx.send(()).unwrap();

            assert!(matches!(
                approval.join().unwrap(),
                Err(KanbanError::EmptyCompletion { .. })
            ));
        });
        assert_eq!(
            db.get_task(&task.id).unwrap().unwrap().status,
            TaskStatus::Review
        );
    }
}

#[cfg(test)]
mod board_event_cursor_tests {
    use super::*;

    /// Fresh DB with `count` events alternating between two cards.
    /// `created_at` regresses as `id` grows, proving the board-wide
    /// cursor is the integer event id, not a timestamp.
    fn db_with_events(count: i64) -> (tempfile::TempDir, PathBuf, KanbanDb) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("kanban.db");
        let db = KanbanDb::open(&path).expect("open");
        db.with_connection(|conn| {
            for i in 1..=count {
                let task_id = if i % 2 == 0 { "card-b" } else { "card-a" };
                conn.execute(
                    "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) \
                     VALUES (?1, NULL, 'note', ?2, ?3)",
                    rusqlite::params![task_id, format!("{{\"i\":{i}}}"), 1_000 - i],
                )?;
            }
            Ok(())
        })
        .expect("insert events");
        (dir, path, db)
    }

    #[test]
    fn board_event_cursor_pages_without_duplicates() {
        let (_dir, _path, db) = db_with_events(201);

        assert_eq!(db.latest_event_id().expect("latest"), 201);

        let first = db.events_after(0).expect("first page");
        assert_eq!(first.len(), 200);
        let ids: Vec<i64> = first.iter().map(|e| e.id).collect();
        assert_eq!(ids, (1..=200).collect::<Vec<i64>>());
        assert!(first.iter().any(|e| e.task_id == "card-a"));
        assert!(first.iter().any(|e| e.task_id == "card-b"));
        assert_eq!(first[0].payload.as_deref(), Some("{\"i\":1}"));

        let second = db
            .events_after(first[first.len() - 1].id)
            .expect("second page");
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].id, 201);
        assert_eq!(second[0].task_id, "card-a");

        let third = db.events_after(second[0].id).expect("empty page");
        assert!(third.is_empty(), "empty result invents no cursor update");
        assert_eq!(db.latest_event_id().expect("latest again"), 201);
    }

    #[test]
    fn open_existing_read_only_refuses_missing_and_foreign() {
        let (dir, path, db) = db_with_events(3);
        drop(db);

        let ro = KanbanDb::open_existing_read_only(&path).expect("read-only open");
        assert_eq!(ro.latest_event_id().expect("latest via read-only"), 3);
        let write = ro.with_connection(|conn| {
            conn.execute(
                "INSERT INTO task_events (task_id, kind, created_at) VALUES ('x', 'note', 1)",
                [],
            )?;
            Ok(())
        });
        assert!(write.is_err(), "read-only handle must refuse writes");

        let missing = dir.path().join("missing.db");
        assert!(
            KanbanDb::open_existing_read_only(&missing).is_err(),
            "missing file must error"
        );
        assert!(!missing.exists(), "read-only open creates nothing");

        let foreign = dir.path().join("state.db");
        let err = KanbanDb::open_existing_read_only(&foreign)
            .map(|_| ())
            .expect_err("foreign refused");
        assert!(
            matches!(err, KanbanError::ForeignDatabase { .. }),
            "{err:?}"
        );
        assert!(!foreign.exists(), "foreign refusal creates nothing");
    }

    #[test]
    fn board_identity_is_minted_once_and_open_existing_creates_nothing() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("kanban.db");
        let first = KanbanDb::open(&path)
            .expect("open")
            .board_identity()
            .expect("identity");
        assert!(uuid::Uuid::parse_str(&first).is_ok(), "{first}");
        // Reopening, either way, keeps the minted identity.
        let again = KanbanDb::open(&path)
            .expect("reopen")
            .board_identity()
            .expect("identity again");
        assert_eq!(again, first);
        let existing = KanbanDb::open_existing(&path)
            .expect("open existing")
            .board_identity()
            .expect("identity existing");
        assert_eq!(existing, first);

        // A different database file is a different board.
        let other = dir.path().join("other").join("kanban.db");
        let other_id = KanbanDb::open(&other)
            .expect("open other")
            .board_identity()
            .expect("other identity");
        assert_ne!(other_id, first);

        // A database whose identity row is absent (opened read-only
        // and never initialized here) reports a typed error.
        let bare = dir.path().join("bare").join("kanban.db");
        std::fs::create_dir_all(bare.parent().expect("parent")).expect("bare dir");
        rusqlite::Connection::open(&bare)
            .and_then(|conn| {
                conn.execute_batch(
                    "CREATE TABLE kanban_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
                )
            })
            .expect("bare schema");
        let err = KanbanDb::open_existing_read_only(&bare)
            .expect("read-only bare")
            .board_identity()
            .expect_err("no identity row");
        assert!(matches!(err, KanbanError::InvalidInput(_)), "{err:?}");

        // open_existing never creates the file or its directory.
        let missing = dir.path().join("gone").join("kanban.db");
        assert!(KanbanDb::open_existing(&missing).is_err(), "missing errors");
        assert!(!missing.exists(), "no file created");
        assert!(!dir.path().join("gone").exists(), "no directory created");
        let foreign = dir.path().join("cron.db");
        let err = KanbanDb::open_existing(&foreign)
            .map(|_| ())
            .expect_err("foreign refused");
        assert!(
            matches!(err, KanbanError::ForeignDatabase { .. }),
            "{err:?}"
        );
    }
}
