//! Single-writer holder for the one database this crate owns.
//!
//! [`StoreHolder::open_own_db`] opens *only* the path it is given (tests
//! pass throwaway paths inside `tempfile::TempDir`s; never a Python-owned
//! database — [`guard_owned_db_path`] refuses the Python live DB
//! lexically and after canonicalization, plus any existing file that
//! resolves outside its own directory, before any lock or DB is
//! touched), puts the connection in WAL mode with `foreign_keys=ON` and
//! a 1000 ms busy timeout, and initializes the schema inside a
//! `BEGIN IMMEDIATE` transaction with the Python ordering: `SCHEMA_SQL`,
//! column reconciliation, the two PK heals, the state-meta/platform
//! indexes, deferred indexes and triggers, the NULL-`active` heal,
//! schema-version stamping, the unique-title index, and the
//! current-layout FTS5 DDL. Init retries under jittered lock patience
//! (Python `_connect_and_init_with_lock_patience`), and every repository
//! write runs through [`StoreHolder::run_write`]'s jittered
//! `BEGIN IMMEDIATE` replay (Python `_execute_write`): the SQLite busy
//! handler waits at most 1000 ms per attempt, then the whole callback
//! retries after a random 20–150 ms fast-tier sleep (250–1000 ms slow
//! tier after 2 s), bounded by a time-based patience budget — 20 s
//! routine, 60 s for transcript writes.
//!
//! The version-gated *data* migration ladder (v16/v18/v20/v22/v25/
//! v33–v35 row backfills), FTS rebuild/stale-detach machinery, the
//! read pool, and the OFD WAL lock guard remain Wave 1+ work; column
//! additions never need them (reconciliation is declarative).

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_contracts::{ContractsError, SessionId, SessionRecord};
use rusqlite::{Connection, ErrorCode, OptionalExtension, Transaction, TransactionBehavior};

use crate::schema::{
    DEFERRED_INDEX_SQL, FTS_SQL, FTS_STORAGE_VERSION, FTS_TRIGRAM_SQL, PLATFORM_MESSAGE_INDEX_SQL,
    SCHEMA_SQL, SCHEMA_VERSION, SESSIONS_LIST_REVISION_SQL, STATE_META_LINEAGE_INDEX_SQL,
    STATE_META_LOCAL_POLICY_TARGET_INDEX_SQL, STATE_META_LOCAL_TARGET_INDEX_SQL,
    TITLE_UNIQUE_INDEX_SQL,
};
use crate::{StoreError, StoreResult};

/// `state_meta` key stamped when the FTS layout settles at the current version.
const FTS_STORAGE_VERSION_KEY: &str = "fts_storage_version";
/// `state_meta` markers that mean an FTS rebuild is still in flight.
const FTS_REBUILD_MARKERS: [&str; 2] = ["fts_rebuild_high_water", "fts_rebuild_progress"];
/// Provenance/backfill markers a fresh Python store stamps alongside v35.
const FRESH_META_KEYS: [&str; 2] = ["message_uid_backfill", "legacy_refusal_repair"];
/// `model_config` marker stamp on a fork child naming its parent session
/// (the `$._branched_from` key the empty-sweep SQL reads).
const BRANCHED_FROM_KEY: &str = "_branched_from";

/// Routine write patience in seconds (Python `_WRITE_PATIENCE_S`).
pub(crate) const WRITE_PATIENCE_S: f64 = 20.0;
/// Transcript write patience in seconds (Python
/// `_TRANSCRIPT_WRITE_PATIENCE_S`): a failed flush aborts the turn, so
/// these writes wait out a sibling's legitimate seconds-long lock hold.
pub(crate) const TRANSCRIPT_WRITE_PATIENCE_S: f64 = 60.0;
/// Fast jitter tier bounds in seconds (Python
/// `_WRITE_RETRY_MIN_S`/`_WRITE_RETRY_MAX_S`) for the first
/// `_WRITE_RETRY_SLOW_AFTER_S` of waiting.
const WRITE_RETRY_MIN_S: f64 = 0.020;
const WRITE_RETRY_MAX_S: f64 = 0.150;
/// Elapsed seconds after which the slow jitter tier takes over.
const WRITE_RETRY_SLOW_AFTER_S: f64 = 2.0;
const WRITE_RETRY_SLOW_MIN_S: f64 = 0.250;
const WRITE_RETRY_SLOW_MAX_S: f64 = 1.000;

/// Sole writer holder for one owned `state.db` file.
///
/// Holds the single writer [`Connection`] behind a [`Mutex`] and an
/// exclusive owned-flock writer lock on a `<db>.writer.lock` sidecar for the
/// holder's lifetime, so a second process cannot open the same file as a
/// writer. Read pools and the OFD SQLite-fd guard are Wave 1+ work.
pub struct StoreHolder {
    path: PathBuf,
    conn: Mutex<Connection>,
    _writer_lock: OwnedWriterLock,
}

/// Owned writer lock: owns the lock sidecar `File` itself and
/// the kernel flock on it — no borrowed guard, no transmute.
/// `Drop` issues `LOCK_UN`, then the fd closes (which would
/// release the flock anyway). Dropping the holder therefore
/// unlocks and closes exactly one fd, acquired once for the
/// whole patience loop in [`acquire_writer_lock`].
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

impl Drop for OwnedWriterLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd as _;
            // SAFETY: valid owned fd (see `flock_exclusive_nb`).
            let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
        }
    }
}

/// Whether a rusqlite failure is lock contention worth a jittered retry
/// (SQLite `SQLITE_BUSY` / `SQLITE_LOCKED`, Python `is_sqlite_lock_error`).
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

/// `SUM` expression counting tool calls over live rows with
/// append-path semantics (repo.rs `tool_calls_count`): array
/// payloads count their length, `NULL`/JSON-null count 0, any
/// other stored value counts 1. `json_valid` guards first —
/// `json_type` errors on invalid JSON.
const TOOL_CALLS_SUM_SQL: &str = "COALESCE(SUM(CASE \
    WHEN tool_calls IS NULL THEN 0 \
    WHEN NOT json_valid(tool_calls) THEN 1 \
    WHEN json_type(tool_calls) = 'array' THEN json_array_length(tool_calls) \
    WHEN json_type(tool_calls) = 'null' THEN 0 \
    ELSE 1 END), 0)";

/// Correlated live-row tool-call count for `sessions.id` rows
/// (full literal; `concat!` takes literals only).
const ACTIVE_TOOL_CALL_COUNT_SQL: &str = "(SELECT COALESCE(SUM(CASE \
    WHEN tool_calls IS NULL THEN 0 \
    WHEN NOT json_valid(tool_calls) THEN 1 \
    WHEN json_type(tool_calls) = 'array' THEN json_array_length(tool_calls) \
    WHEN json_type(tool_calls) = 'null' THEN 0 \
    ELSE 1 END), 0) FROM messages WHERE session_id = sessions.id AND active = 1)";
/// Correlated live-message count for `sessions.id` rows.
const ACTIVE_MESSAGE_COUNT_SQL: &str =
    "(SELECT COUNT(*) FROM messages WHERE session_id = sessions.id AND active = 1)";

/// Single-statement repair for existing databases: recompute
/// `message_count`/`tool_call_count` only where they disagree
/// with the live rows. Runs inside the open-init transaction, so
/// a crash mid-open leaves the old counts (repair re-runs next
/// open) — never a partial mix. Idempotent by construction.
fn recount_mismatched_sessions_sql() -> String {
    format!(
        "UPDATE sessions SET message_count = {ACTIVE_MESSAGE_COUNT_SQL}, \
         tool_call_count = {ACTIVE_TOOL_CALL_COUNT_SQL} \
         WHERE message_count IS NOT {ACTIVE_MESSAGE_COUNT_SQL} \
            OR tool_call_count IS NOT {ACTIVE_TOOL_CALL_COUNT_SQL}"
    )
}

/// Recompute one session's denormalized counts from its live
/// rows (the single recount source for every holder write path;
/// the append path increments to the same values by
/// construction). `conn` may be the writer connection or a
/// transaction over it.
fn recount_session_on_conn(conn: &Connection, session_id: &str) -> StoreResult<()> {
    conn.execute(
        &format!(
            "UPDATE sessions SET \
               message_count = (SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND active = 1), \
               tool_call_count = (SELECT {TOOL_CALLS_SUM_SQL} FROM messages WHERE session_id = ?1 AND active = 1) \
             WHERE id = ?1"
        ),
        rusqlite::params![session_id],
    )?;
    Ok(())
}

/// Uniform random value in `[0, 1)` from a process-local xorshift64*
/// seeded by the wall clock and pid. Jitter only needs decorrelation
/// between contenders, not cryptographic quality.
fn jitter_unit() -> f64 {
    static SEED: AtomicU64 = AtomicU64::new(0);
    let mut state = SEED.load(Ordering::Relaxed);
    if state == 0 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        state = nanos ^ ((std::process::id() as u64) << 32) ^ 0x2545_F491_4F6C_DD1D;
        let _ = SEED.compare_exchange(0, state, Ordering::Relaxed, Ordering::Relaxed);
        state = SEED.load(Ordering::Relaxed);
    }
    // xorshift64*
    let mut x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    SEED.store(x, Ordering::Relaxed);
    let frac = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
    frac.clamp(0.0, 0.999_999)
}

/// Sleep one jitter interval if the budget allows; `true` = retry,
/// `false` = deadline passed. Fast tier for the first
/// [`WRITE_RETRY_SLOW_AFTER_S`], slow tier after; never overshoots the
/// deadline (Python `_sleep_before_write_retry`).
fn sleep_before_retry(started: Instant, patience_s: f64) -> bool {
    let deadline = started + Duration::from_secs_f64(patience_s);
    let now = Instant::now();
    if now >= deadline {
        return false;
    }
    let elapsed = now.duration_since(started).as_secs_f64();
    let (lo, hi) = if elapsed < WRITE_RETRY_SLOW_AFTER_S {
        (WRITE_RETRY_MIN_S, WRITE_RETRY_MAX_S)
    } else {
        (WRITE_RETRY_SLOW_MIN_S, WRITE_RETRY_SLOW_MAX_S)
    };
    let jitter = lo + jitter_unit() * (hi - lo);
    let remaining = (deadline - now).as_secs_f64();
    let sleep_s = jitter.min(remaining.max(0.001));
    std::thread::sleep(Duration::from_secs_f64(sleep_s));
    Instant::now() < deadline
}

impl StoreHolder {
    /// Open (creating if absent) the owned database at `path` and initialize
    /// its schema to SCHEMA35.
    ///
    /// Only `path` is opened (plus its `<name>.writer.lock` sidecar and
    /// SQLite's WAL sidecars). Callers must pass a path this process owns —
    /// a Rust profile `state.db`, or a throwaway test path — never another
    /// component's or the Python live database.
    pub fn open_own_db(path: &Path) -> StoreResult<Self> {
        Self::open_own_db_patience(path, WRITE_PATIENCE_S)
    }

    /// [`StoreHolder::open_own_db`] with an explicit writer-lock patience
    /// budget in seconds. The public open uses [`WRITE_PATIENCE_S`]; tests
    /// pass a short budget so contention fails fast instead of waiting.
    fn open_own_db_patience(path: &Path, lock_patience_s: f64) -> StoreResult<Self> {
        let (resolved, identity) = guard_owned_db_path_bound(path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let lock_path = writer_lock_path(path);
        let lock_file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)?;
        let writer_lock = acquire_writer_lock(lock_file, &lock_path, path, lock_patience_s)?;

        let mut conn = Connection::open(path)?;
        // Post-open identity check (TOCTOU): the lexical `path` is
        // reopened here, so a symlink swapped in after the guard ran
        // could steer SQLite at a different file than the one the
        // guard validated. Refuse before any pragma or schema write
        // touches the wrong file. The identity recorded by the
        // guard BEFORE this open binds the check (see
        // `verify_opened_db_identity_bound` for the residual).
        verify_opened_db_identity_bound(&conn, &resolved, identity.as_ref())?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;\
             PRAGMA foreign_keys=ON;\
             PRAGMA busy_timeout=1000;",
        )?;
        let mode: String = conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(StoreError::Contracts(
                hermes_contracts::ContractsError::Backend(format!(
                    "journal_mode is {mode:?}, expected WAL"
                )),
            ));
        }

        // Init under the FK-off window the PK heals need (the pragma is a
        // no-op inside a transaction, so it is set before BEGIN and
        // restored after COMMIT/rollback), retrying the whole init under
        // jittered lock patience: a sibling's VACUUM or checkpoint must
        // not fail the entire open (Python `_connect_and_init_with_lock_patience`).
        conn.execute_batch("PRAGMA foreign_keys=OFF")?;
        let started = Instant::now();
        let init_result = loop {
            match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
                Ok(tx) => {
                    match init_schema(&tx).and_then(|()| tx.commit().map_err(StoreError::from)) {
                        Ok(()) => break Ok(()),
                        Err(err) if matches!(&err, StoreError::Sqlite(e) if is_busy_error(e)) => {
                            if !sleep_before_retry(started, WRITE_PATIENCE_S) {
                                break Err(StoreError::WriteBusy {
                                    waited_s: started.elapsed().as_secs_f64(),
                                });
                            }
                        }
                        Err(err) => break Err(err),
                    }
                }
                Err(err) if is_busy_error(&err) => {
                    if !sleep_before_retry(started, WRITE_PATIENCE_S) {
                        break Err(StoreError::WriteBusy {
                            waited_s: started.elapsed().as_secs_f64(),
                        });
                    }
                }
                Err(err) => break Err(err.into()),
            }
        };
        let _ = conn.execute_batch("PRAGMA foreign_keys=ON");
        init_result?;

        Ok(Self {
            path: path.to_path_buf(),
            conn: Mutex::new(conn),
            _writer_lock: writer_lock,
        })
    }

    /// The owned database path this holder opened.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Run `f` against the writer connection under the holder mutex.
    ///
    /// Read/inspection hook (schema inventory, pragma checks in tests);
    /// repository verbs own the real read/write surface.
    pub fn with_connection<R>(
        &self,
        f: impl FnOnce(&Connection) -> StoreResult<R>,
    ) -> StoreResult<R> {
        let conn = self.conn.lock().map_err(|_| StoreError::LockPoisoned)?;
        f(&conn)
    }

    /// Run `f` inside `BEGIN IMMEDIATE` with jittered lock retry; commit
    /// is handled here (callers must not commit). `BEGIN IMMEDIATE` takes
    /// the WAL write lock up front so contention surfaces immediately; on
    /// locked/busy the mutex is released, a jitter slept, and the WHOLE
    /// callback retried — `f` must stay idempotent under retry (every
    /// repository write here is: upserts replay verbatim, and a rolled
    /// back batch re-inserts after rollback). Non-lock errors roll back
    /// and propagate at once, so a failed batch lands nothing.
    pub(crate) fn run_write<R>(
        &self,
        patience_s: f64,
        f: impl Fn(&Connection) -> StoreResult<R>,
    ) -> StoreResult<R> {
        /// One attempt's outcome, with the transaction fully settled
        /// before the mutex guard drops (the guard cannot drop while a
        /// transaction borrows the connection).
        enum Attempt<R> {
            Done(R),
            Busy,
            Fatal(StoreError),
        }
        let attempt = |conn: &mut Connection| -> Attempt<R> {
            let tx = match conn.transaction_with_behavior(TransactionBehavior::Immediate) {
                Ok(tx) => tx,
                Err(err) if is_busy_error(&err) => return Attempt::Busy,
                Err(err) => return Attempt::Fatal(err.into()),
            };
            match f(&tx) {
                Ok(value) => match tx.commit() {
                    Ok(()) => Attempt::Done(value),
                    // Commit contention: nothing is known durable, so
                    // the whole callback replays after rollback.
                    Err(err) if is_busy_error(&err) => Attempt::Busy,
                    Err(err) => Attempt::Fatal(err.into()),
                },
                Err(err) => {
                    let _ = tx.rollback();
                    let busy = matches!(&err, StoreError::Sqlite(e) if is_busy_error(e));
                    if busy {
                        Attempt::Busy
                    } else {
                        Attempt::Fatal(err)
                    }
                }
            }
        };
        let started = Instant::now();
        loop {
            let outcome = {
                let mut conn = self.conn.lock().map_err(|_| StoreError::LockPoisoned)?;
                attempt(&mut conn)
                // Guard drops here, before any jitter sleep, so a
                // same-holder sibling thread can take the writer mutex
                // while this write waits out SQLite contention.
            };
            match outcome {
                Attempt::Done(value) => return Ok(value),
                Attempt::Fatal(err) => return Err(err),
                Attempt::Busy => {
                    if !sleep_before_retry(started, patience_s) {
                        return Err(StoreError::WriteBusy {
                            waited_s: started.elapsed().as_secs_f64(),
                        });
                    }
                }
            }
        }
    }

    /// Set one session's display title (`sessions.title`, the TUI
    /// `/title` verb). Errors `NotFound` when the session row does
    /// not exist; the unique-title index may also refuse a title
    /// another session already carries.
    pub fn set_session_title(&self, session_id: &SessionId, title: &str) -> StoreResult<()> {
        let id = session_id.as_str().to_owned();
        let title = title.to_owned();
        self.run_write::<()>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let updated = conn.execute(
                "UPDATE sessions SET title = ?1 WHERE id = ?2",
                rusqlite::params![title, id],
            )?;
            if updated == 0 {
                return Err(StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    id: id.clone(),
                }));
            }
            Ok(())
        })
    }

    /// Read one session's `sessions.model_config` JSON object.
    /// `Ok(None)` when the row is missing or the stored text is not
    /// a JSON object (null/invalid/object-less values read empty).
    pub fn get_session_model_config(
        &self,
        session_id: &SessionId,
    ) -> StoreResult<Option<serde_json::Value>> {
        let id = session_id.as_str().to_owned();
        self.with_connection(|conn| {
            let stored: Option<Option<String>> = conn
                .query_row(
                    "SELECT model_config FROM sessions WHERE id = ?1",
                    rusqlite::params![id],
                    |row| row.get::<_, Option<String>>(0),
                )
                .optional()?;
            let Some(Some(text)) = stored else {
                return Ok(None);
            };
            let parsed: serde_json::Value = match serde_json::from_str(&text) {
                Ok(value) => value,
                Err(_) => return Ok(None),
            };
            Ok(parsed.is_object().then_some(parsed))
        })
    }

    /// Merge one key into a session's `model_config` JSON object,
    /// preserving every other key. A missing/invalid/non-object
    /// stored value restarts from `{}` (the reconcile CASE-WHEN
    /// posture). Errors `NotFound` when the session row does not
    /// exist; the merge is idempotent under `run_write` replay.
    pub fn set_session_model_config_key(
        &self,
        session_id: &SessionId,
        key: &str,
        value: serde_json::Value,
    ) -> StoreResult<()> {
        let id = session_id.as_str().to_owned();
        let key = key.to_owned();
        self.run_write::<()>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let stored: Option<Option<String>> = conn
                .query_row(
                    "SELECT model_config FROM sessions WHERE id = ?1",
                    rusqlite::params![id],
                    |row| row.get::<_, Option<String>>(0),
                )
                .optional()?;
            let Some(stored_text) = stored else {
                return Err(StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    id: id.clone(),
                }));
            };
            let mut object: serde_json::Map<String, serde_json::Value> = stored_text
                .as_deref()
                .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .and_then(|value| value.as_object().cloned())
                .unwrap_or_default();
            object.insert(key.clone(), value.clone());
            let merged = serde_json::Value::Object(object).to_string();
            conn.execute(
                "UPDATE sessions SET model_config = ?1 WHERE id = ?2",
                rusqlite::params![merged, id],
            )?;
            Ok(())
        })
    }

    /// Soft-delete the last exchange (the newest user message and
    /// everything after it) and recount the session — the TUI
    /// `/retry` verb (Python `undo` trims to the last user row).
    /// Returns how many live rows were deactivated (0 when the
    /// session has no user message yet).
    pub fn undo_last_exchange(&self, session_id: &SessionId) -> StoreResult<usize> {
        let id = session_id.as_str().to_owned();
        self.run_write::<usize>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let cut: Option<i64> = conn.query_row(
                "SELECT MAX(id) FROM messages WHERE session_id = ?1 AND role = 'user' AND active = 1 AND COALESCE(display_kind, '') NOT IN ('hidden', 'failed_turn')",
                rusqlite::params![id],
                |row| row.get::<_, Option<i64>>(0),
            )?;
            let Some(cut) = cut else {
                return Ok(0);
            };
            let removed = conn.execute(
                "UPDATE messages SET active = 0 WHERE session_id = ?1 AND id >= ?2 AND active = 1",
                rusqlite::params![id, cut],
            )?;
            recount_session_on_conn(conn, &id)?;
            Ok(removed)
        })
    }

    /// Compress the middle of one session (the TUI `/compress` verb):
    /// rewrite the first non-system live row into a `user` carrier
    /// holding `summary` and soft-delete the live rows between the
    /// carrier and the last `keep_last` live rows, then recount the
    /// session. Returns how many rows were deactivated (0 when the
    /// live window has nothing droppable or no non-system row; the
    /// carrier is untouched then). The session row stays appendable.
    pub fn compress_middle(
        &self,
        session_id: &SessionId,
        keep_last: usize,
        summary: &str,
    ) -> StoreResult<usize> {
        if summary.trim().is_empty() {
            return Err(StoreError::Contracts(ContractsError::InvalidInput(
                "compress_middle: summary must not be empty".to_owned(),
            )));
        }
        if keep_last == 0 {
            return Err(StoreError::Contracts(ContractsError::InvalidInput(
                "compress_middle: keep_last must be at least 1".to_owned(),
            )));
        }
        let id = session_id.as_str().to_owned();
        let summary = crate::repo::encode_content(&Some(summary.to_owned()))
            .expect("encode_content of Some is Some");
        self.run_write::<usize>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let active: Vec<(i64, String)> = {
                let mut stmt = conn.prepare(
                    "SELECT id, role FROM messages \
                     WHERE session_id = ?1 AND active = 1 ORDER BY id ASC",
                )?;
                let rows = stmt.query_map([&id], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                })?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row?);
                }
                out
            };
            let Some(carrier_idx) = active.iter().position(|(_, role)| role != "system") else {
                return Ok(0);
            };
            if active.len() <= keep_last.saturating_add(carrier_idx).saturating_add(1) {
                return Ok(0);
            }
            let mut tail_start = active.len().saturating_sub(keep_last);
            // Keep the tail tool-call aligned: never open on orphan
            // `tool` rows whose assistant row was dropped.
            while tail_start > carrier_idx + 1 && active[tail_start].1 == "tool" {
                tail_start -= 1;
            }
            if tail_start <= carrier_idx + 1 {
                return Ok(0);
            }
            let carrier_id = active[carrier_idx].0;
            let tail_id = active[tail_start].0;
            conn.execute(
                "UPDATE messages SET role = 'user', content = ?1, tool_name = NULL, \
                 tool_calls = NULL, tool_call_id = NULL, api_content = NULL, \
                 _compressed_summary = 1 WHERE id = ?2",
                rusqlite::params![summary, carrier_id],
            )?;
            let dropped = conn.execute(
                "UPDATE messages SET active = 0 \
                 WHERE session_id = ?1 AND id > ?2 AND id < ?3 AND active = 1",
                rusqlite::params![id, carrier_id, tail_id],
            )?;
            recount_session_on_conn(conn, &id)?;
            Ok(dropped)
        })
    }

    /// Soft-delete one user message and every live row after it,
    /// recount the session, and bump `rewind_count` — the `/rewind`
    /// cut to a chosen prompt (Python `rewind_to_message`). Returns how
    /// many live rows were deactivated. An already-inactive target
    /// returns 0 and changes nothing. A missing session errors
    /// `NotFound`; a target outside the session, a non-`user` target,
    /// or a compressed-summary carrier target errors `InvalidInput`
    /// (fail closed: rewinding onto the carrier would orphan the
    /// summary it carries).
    pub fn undo_to_message(
        &self,
        session_id: &SessionId,
        target_message_id: i64,
    ) -> StoreResult<usize> {
        let id = session_id.as_str().to_owned();
        self.run_write::<usize>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let session_row: Option<i64> = conn
                .query_row("SELECT 1 FROM sessions WHERE id = ?1", [&id], |row| {
                    row.get(0)
                })
                .optional()?;
            if session_row.is_none() {
                return Err(StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    id: id.clone(),
                }));
            }
            let target: Option<(String, i64, i64)> = conn
                .query_row(
                    "SELECT role, active, _compressed_summary FROM messages \
                     WHERE id = ?1 AND session_id = ?2",
                    rusqlite::params![target_message_id, id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            let Some((role, active, compressed)) = target else {
                return Err(StoreError::Contracts(ContractsError::InvalidInput(
                    format!("message {target_message_id} not found in session {id}"),
                )));
            };
            if role != "user" {
                return Err(StoreError::Contracts(ContractsError::InvalidInput(
                    format!(
                        "rewind target must be a 'user' message \
                     (got role='{role}', id={target_message_id})"
                    ),
                )));
            }
            if compressed != 0 {
                return Err(StoreError::Contracts(ContractsError::InvalidInput(
                    "rewind target is a compressed summary carrier; use /undo instead".to_owned(),
                )));
            }
            if active != 1 {
                return Ok(0);
            }
            let removed = conn.execute(
                "UPDATE messages SET active = 0 WHERE session_id = ?1 AND id >= ?2 AND active = 1",
                rusqlite::params![id, target_message_id],
            )?;
            recount_session_on_conn(conn, &id)?;
            conn.execute(
                "UPDATE sessions SET rewind_count = COALESCE(rewind_count, 0) + 1 WHERE id = ?1",
                rusqlite::params![id],
            )?;
            Ok(removed)
        })
    }

    /// Fork `parent_id` into a new session `new_id` (caller-minted, as
    /// with `ensure_session` — e.g. [`SessionId::fresh`]): copy the
    /// parent's live rows verbatim (`through_message_id` caps the copy
    /// at that row when set) into a child row carrying the parent's
    /// source, model, and system prompt, `parent_session_id` set, and
    /// `model_config` merged with the `_branched_from` marker. The
    /// child title is `title` when given, else the next title in the
    /// parent's lineage (`"Chat"` -> `"Chat #2"`; an untitled parent
    /// yields an untitled child). The parent row and rows are left
    /// untouched. Errors `NotFound` for a missing parent, and
    /// `Conflict` when `new_id` exists, is retired, or the title is
    /// already in use.
    pub fn fork_session(
        &self,
        parent_id: &SessionId,
        new_id: &SessionId,
        title: Option<&str>,
        through_message_id: Option<i64>,
    ) -> StoreResult<SessionRecord> {
        if new_id.as_str().is_empty() {
            return Err(StoreError::Contracts(ContractsError::InvalidInput(
                "fork_session: new_id must be non-empty".to_owned(),
            )));
        }
        if title.is_some_and(|text| text.trim().is_empty()) {
            return Err(StoreError::Contracts(ContractsError::InvalidInput(
                "fork_session: title must not be empty".to_owned(),
            )));
        }
        let parent = parent_id.as_str().to_owned();
        let child = new_id.as_str().to_owned();
        let title = title.map(str::to_owned);
        self.run_write::<SessionRecord>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let parent_row: Option<ForkParent> = conn
                .query_row(
                    "SELECT source, created_source, user_id, session_key, model, \
                     model_config, system_prompt, system_prompt_hash, title \
                     FROM sessions WHERE id = ?1",
                    [&parent],
                    |row| {
                        Ok(ForkParent {
                            source: row.get(0)?,
                            created_source: row.get(1)?,
                            user_id: row.get(2)?,
                            session_key: row.get(3)?,
                            model: row.get(4)?,
                            model_config: row.get(5)?,
                            system_prompt: row.get(6)?,
                            system_prompt_hash: row.get(7)?,
                            title: row.get(8)?,
                        })
                    },
                )
                .optional()?;
            let Some(ForkParent {
                source,
                created_source,
                user_id,
                session_key,
                model,
                model_config,
                system_prompt,
                system_prompt_hash,
                title: parent_title,
            }) = parent_row
            else {
                return Err(StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    id: parent.clone(),
                }));
            };
            let existing: Option<i64> = conn
                .query_row("SELECT 1 FROM sessions WHERE id = ?1", [&child], |row| {
                    row.get(0)
                })
                .optional()?;
            if existing.is_some() {
                return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                    "session {child} already exists"
                ))));
            }
            let retired: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM state_meta WHERE key = ?1",
                    [format!("{}{child}", crate::repo::RETIRED_PREFIX)],
                    |row| row.get(0),
                )
                .optional()?;
            if retired.is_some() {
                return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                    "session {child} was deleted; its id cannot be reused"
                ))));
            }
            if let Some(through) = through_message_id {
                let through_row: Option<i64> = conn
                    .query_row(
                        "SELECT 1 FROM messages WHERE id = ?1 AND session_id = ?2",
                        rusqlite::params![through, parent],
                        |row| row.get(0),
                    )
                    .optional()?;
                if through_row.is_none() {
                    return Err(StoreError::Contracts(ContractsError::InvalidInput(
                        format!("through message {through} not found in session {parent}"),
                    )));
                }
            }
            let child_title: Option<String> = match &title {
                Some(text) => {
                    let duplicate: Option<i64> = conn
                        .query_row("SELECT 1 FROM sessions WHERE title = ?1", [text], |row| {
                            row.get(0)
                        })
                        .optional()?;
                    if duplicate.is_some() {
                        return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                            "Title '{text}' is already in use"
                        ))));
                    }
                    Some(text.clone())
                }
                None => match parent_title.as_deref() {
                    Some(text) if !text.is_empty() => Some(next_title_in_lineage(conn, text)?),
                    _ => None,
                },
            };
            let mut object: serde_json::Map<String, serde_json::Value> = model_config
                .as_deref()
                .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .and_then(|value| value.as_object().cloned())
                .unwrap_or_default();
            object.insert(
                BRANCHED_FROM_KEY.to_owned(),
                serde_json::Value::String(parent.clone()),
            );
            let merged_config = serde_json::Value::Object(object).to_string();
            conn.execute(
                "INSERT INTO sessions (id, source, created_source, user_id, session_key, \
                 parent_session_id, model, model_config, system_prompt, \
                 system_prompt_hash, started_at, title) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                rusqlite::params![
                    child,
                    source,
                    created_source,
                    user_id,
                    session_key,
                    parent,
                    model,
                    merged_config,
                    system_prompt,
                    system_prompt_hash,
                    now_epoch(),
                    child_title,
                ],
            )?;
            // Verbatim copy (the `INSERT_MESSAGE_SQL` column set, so the
            // `display_order` trigger assigns child-local order):
            // `append_messages` cannot be reused here — it binds the
            // reasoning/api columns NULL and refuses closed parents.
            conn.execute(
                "INSERT INTO messages (session_id, role, content, tool_call_id, \
                 tool_calls, tool_name, effect_disposition, timestamp, token_count, \
                 finish_reason, reasoning, reasoning_content, reasoning_details, \
                 codex_reasoning_items, codex_message_items, platform_message_id, \
                 observed, _compressed_summary, active, api_content, display_kind, \
                 display_metadata, display_identity, message_uid, \
                 absorbed_message_uids, tool_call_uids, tool_call_uid) \
                 SELECT ?1, role, content, tool_call_id, tool_calls, tool_name, \
                 effect_disposition, timestamp, token_count, finish_reason, reasoning, \
                 reasoning_content, reasoning_details, codex_reasoning_items, \
                 codex_message_items, platform_message_id, observed, \
                 _compressed_summary, active, api_content, display_kind, \
                 display_metadata, display_identity, message_uid, \
                 absorbed_message_uids, tool_call_uids, tool_call_uid \
                 FROM messages WHERE session_id = ?2 AND active = 1 \
                 AND (?3 IS NULL OR id <= ?3) ORDER BY id ASC",
                rusqlite::params![child, parent, through_message_id],
            )?;
            recount_session_on_conn(conn, &child)?;
            Ok(SessionRecord {
                session_id: SessionId::new(child.clone()),
                source,
                parent_session_id: Some(SessionId::new(parent.clone())),
                created: true,
            })
        })
    }

    /// Current `schema_version` row value.
    pub fn schema_version(&self) -> StoreResult<i64> {
        self.with_connection(|conn| {
            Ok(
                conn.query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
                    row.get(0)
                })?,
            )
        })
    }
}

/// Parent session columns a fork child inherits.
struct ForkParent {
    source: String,
    created_source: Option<String>,
    user_id: Option<String>,
    session_key: Option<String>,
    model: Option<String>,
    model_config: Option<String>,
    system_prompt: Option<String>,
    system_prompt_hash: Option<String>,
    title: Option<String>,
}

/// Current epoch seconds as the store keeps them (`REAL` floats).
fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `(base, number)` when `title` ends in `" #<digits>"` (Python
/// `_NUMBERED_TITLE_RE`, greedy-free last suffix only).
fn numbered_title_suffix(title: &str) -> Option<(&str, i64)> {
    let hash = title.rfind(" #")?;
    let digits = &title[hash + 2..];
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let number: i64 = digits.parse().ok()?;
    Some((&title[..hash], number))
}

/// Next title in a lineage seen by `conn` (Python
/// `next_title_in_lineage`): strip any `" #N"` suffix, then increment
/// the highest existing number (the unnumbered original counts as #1).
fn next_title_in_lineage(conn: &Connection, parent_title: &str) -> StoreResult<String> {
    let base = numbered_title_suffix(parent_title).map_or(parent_title, |(base, _)| base);
    let mut stmt = conn.prepare("SELECT title FROM sessions WHERE title IS NOT NULL")?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    let mut highest: Option<i64> = None;
    for row in rows {
        let title = row?;
        let number = if title == base {
            Some(1)
        } else {
            numbered_title_suffix(&title)
                .filter(|(candidate, _)| *candidate == base)
                .map(|(_, number)| number)
        };
        if let Some(number) = number {
            highest = Some(highest.map_or(number, |best| best.max(number)));
        }
    }
    Ok(match highest {
        None => base.to_owned(),
        Some(highest) => format!("{base} #{}", highest + 1),
    })
}

/// Take the exclusive writer lock without ever blocking silently or
/// forever: announce the holder once (its PID is recorded in the lock
/// file), retry the non-blocking flock until the patience budget expires, then fail
/// with [`StoreError::WriterLockHeld`] naming the database and holder.
fn acquire_writer_lock(
    lock_file: File,
    lock_path: &Path,
    db_path: &Path,
    patience_s: f64,
) -> StoreResult<OwnedWriterLock> {
    // One owned lock file for the whole patience loop: retries
    // reuse the same fd, so a contended open leaks no fd per
    // attempt, and the winner's lock is owned by the holder and
    // unlocked + closed on drop.
    let started = Instant::now();
    let mut announced = false;
    loop {
        match flock_exclusive_nb(&lock_file) {
            Ok(()) => {
                record_holder_pid(&lock_file);
                return Ok(OwnedWriterLock { file: lock_file });
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if !announced {
                    announced = true;
                    let (holder_pid, detail) = holder_detail(lock_path, db_path);
                    eprintln!(
                        "note: another hermes process{detail} holds the writer lock for {}; \
                         waiting up to {:.0}s for it to exit (Ctrl-C to cancel)",
                        db_path.display(),
                        patience_s
                    );
                    if let Some(pid) = holder_pid {
                        eprintln!(
                            "note: free the lock now by closing that session or its terminal, \
                             or gracefully with: kill {pid} (kill -9 {pid} only as a last resort)"
                        );
                    }
                }
                if started.elapsed().as_secs_f64() >= patience_s {
                    let (holder_pid, detail) = holder_detail(lock_path, db_path);
                    return Err(StoreError::WriterLockHeld {
                        db_path: db_path.display().to_string(),
                        holder_pid,
                        holder_detail: detail,
                        waited_s: started.elapsed().as_secs_f64(),
                    });
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

/// Stamp this process's PID into the lock file so a contender can name
/// the holder. Best-effort: the lock itself is already held.
fn record_holder_pid(file: &File) {
    let mut file: &File = file;
    if file.seek(SeekFrom::Start(0)).is_ok() {
        let _ = file.set_len(0);
        let _ = write!(file, "{}", std::process::id());
    }
}

/// Read the holder PID recorded in the lock file, if present and parsable.
fn read_holder_pid(lock_path: &Path) -> Option<u32> {
    let mut file = File::open(lock_path).ok()?;
    let mut contents = String::new();
    file.read_to_string(&mut contents).ok()?;
    contents.split_whitespace().next()?.parse().ok()
}

/// Identified lock-holding process: PID plus best-effort terminal and
/// command line, used to tell the user exactly what to close or signal.
struct HolderInfo {
    pid: u32,
    tty: Option<String>,
    cmdline: Option<String>,
}

/// Identify the process holding the writer lock: first the PID recorded
/// in the lock file, then (Linux) a `/proc` scan for another process
/// with the lock file or database open — which also catches holders
/// from builds that never wrote their PID. Self is always excluded.
fn describe_holder(lock_path: &Path, db_path: &Path) -> Option<HolderInfo> {
    let self_pid = std::process::id();
    let mut candidates: Vec<u32> = Vec::new();
    if let Some(pid) = read_holder_pid(lock_path)
        && pid != self_pid
        && pid_looks_alive(pid)
    {
        candidates.push(pid);
    }
    for pid in scan_lock_holders(lock_path, db_path) {
        if pid != self_pid && !candidates.contains(&pid) {
            candidates.push(pid);
        }
    }
    let chosen = candidates
        .iter()
        .copied()
        .find(|&pid| read_cmdline_lossy(pid).is_some_and(|cmd| cmd.contains("hermes")))
        .or_else(|| candidates.first().copied())?;
    Some(HolderInfo {
        pid: chosen,
        tty: read_tty(chosen),
        cmdline: read_cmdline_lossy(chosen),
    })
}

/// `(pid, detail)` for messages: the identified holder when known, else
/// the raw lock-file PID, else `(None, "")`.
fn holder_detail(lock_path: &Path, db_path: &Path) -> (Option<u32>, String) {
    if let Some(info) = describe_holder(lock_path, db_path) {
        return (Some(info.pid), format_holder(&info));
    }
    match read_holder_pid(lock_path) {
        Some(pid) => (Some(pid), format!(" (PID {pid})")),
        None => (None, String::new()),
    }
}

/// Format ` (PID 1234, terminal /dev/pts/3, hermes …)` for messages.
fn format_holder(info: &HolderInfo) -> String {
    let mut text = format!(" (PID {}", info.pid);
    if let Some(tty) = &info.tty {
        text.push_str(&format!(", terminal {tty}"));
    }
    if let Some(cmdline) = &info.cmdline {
        text.push_str(&format!(", {cmdline}"));
    }
    text.push(')');
    text
}

/// Whether `pid` looks alive: `/proc/<pid>` exists (Linux); elsewhere
/// the recorded PID is trusted.
fn pid_looks_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

/// `/proc/<pid>/cmdline` flattened to one line, truncated; `None` when
/// unreadable (process gone, or no `/proc`).
fn read_cmdline_lossy(pid: u32) -> Option<String> {
    let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let text: String = String::from_utf8_lossy(&bytes)
        .replace('\0', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let truncated: String = text.chars().take(80).collect();
    (!truncated.is_empty()).then_some(truncated)
}

/// The process's stdin terminal (`/dev/pts/N`) via `/proc/<pid>/fd/0`.
fn read_tty(pid: u32) -> Option<String> {
    let target = std::fs::read_link(format!("/proc/{pid}/fd/0")).ok()?;
    let text = target.to_string_lossy().into_owned();
    text.starts_with("/dev/").then_some(text)
}

/// PIDs (excluding self) with an open fd to the lock file or the
/// database, found by scanning `/proc` (Linux; empty elsewhere).
#[cfg(target_os = "linux")]
fn scan_lock_holders(lock_path: &Path, db_path: &Path) -> Vec<u32> {
    let lock_canon = std::fs::canonicalize(lock_path).unwrap_or_else(|_| lock_path.to_path_buf());
    let db_canon = std::fs::canonicalize(db_path).unwrap_or_else(|_| db_path.to_path_buf());
    let mut holders = Vec::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return holders;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        if pid == std::process::id() {
            continue;
        }
        let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
            continue;
        };
        let holds = fds.flatten().any(|fd| {
            fd.path()
                .symlink_metadata()
                .ok()
                .and_then(|_| std::fs::read_link(fd.path()).ok())
                .is_some_and(|target| target == lock_canon || target == db_canon)
        });
        if holds {
            holders.push(pid);
        }
    }
    holders
}

#[cfg(not(target_os = "linux"))]
fn scan_lock_holders(_lock_path: &Path, _db_path: &Path) -> Vec<u32> {
    Vec::new()
}

/// `<db>.writer.lock` sidecar path next to the database file.
pub(crate) fn writer_lock_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "state.db".to_owned());
    path.with_file_name(format!("{file_name}.writer.lock"))
}

/// Constraint 1 guard, symlink-aware: refuse to open `path` when it
/// is the Python live DB either lexically (the
/// [`is_python_live_db_path`] shape) or after canonicalization —
/// a symlinked `state.db`, or a symlinked profile directory,
/// resolving onto `<home>/.hermes/state.db` must not pass. Also
/// refuse when an existing database file resolves outside its own
/// directory (a `state.db` symlink aliasing another profile's DB):
/// the resolved parent must stay the expected profile home.
/// Runs before any lock file or database is touched, and creates
/// nothing. Shared by the writer holder and the read-only door so
/// every store caller inherits the same boundary.
///
/// Honest residuals (accepted, documented rather than hidden): the
/// expected directory is derived from the supplied path, so a
/// direct caller passing a whole aliased home outside `.hermes`
/// still passes this guard — daemon-side enumeration (trusted
/// canonical roots) is the mitigation at that layer, not this
/// guard. Reopening the lexical path after validation leaves a
/// TOCTOU window between guard and SQLite open; the writer door
/// records the file's (device, inode, link count) here and binds
/// the post-open check to that record
/// ([`verify_opened_db_identity_bound`]); the read-only door uses
/// the unbound form. A swap between verification and first write
/// remains a documented residual (see the bound verifier).
pub fn guard_owned_db_path(path: &Path) -> StoreResult<()> {
    guard_owned_db_path_resolved(path)?;
    Ok(())
}

/// [`guard_owned_db_path`] returning the validated resolved path
/// (canonical existing file, or canonical parent joined with the
/// file name for an absent file) so both doors can compare the
/// actually-opened file against it after the SQLite open.
pub(crate) fn guard_owned_db_path_resolved(path: &Path) -> StoreResult<PathBuf> {
    Ok(guard_owned_db_path_bound(path)?.0)
}

/// File identity recorded BEFORE the SQLite open (H5): the
/// (device, inode, link count) of the guard-validated file, so the
/// post-open check can prove the directory entry still names the
/// same file (and is still singly linked) instead of re-deriving
/// the "expected" inode from the path after opening — which a
/// swapped-in alias would satisfy by construction.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DbFileIdentity {
    pub dev: u64,
    pub ino: u64,
    pub nlink: u64,
}

/// [`guard_owned_db_path_resolved`] plus the pre-open identity of
/// an existing file (`None` when the file is absent at guard time
/// and will be created by the SQLite open, or on non-Unix).
pub(crate) fn guard_owned_db_path_bound(
    path: &Path,
) -> StoreResult<(PathBuf, Option<DbFileIdentity>)> {
    if is_python_live_db_path(path) {
        return Err(python_live_refusal(path, path));
    }
    let canonical_parent = canonical_parent_dir(path)?;
    let file_name = path.file_name().map(|name| name.to_os_string());
    // An existing entry (including a dangling symlink) must resolve;
    // an absent file resolves through its canonical parent instead.
    let entry_exists = path.symlink_metadata().is_ok();
    let resolved = if entry_exists {
        match path.canonicalize() {
            Ok(resolved) => resolved,
            Err(source) => {
                return Err(StoreError::Contracts(
                    hermes_contracts::ContractsError::InvalidInput(format!(
                        "refusing to open database at {}: it cannot be resolved ({source}); \
                         a symlink alias must not be followed into another home",
                        path.display()
                    )),
                ));
            }
        }
    } else {
        match file_name {
            Some(name) => canonical_parent.join(name),
            None => canonical_parent.clone(),
        }
    };
    // Checked for absent files too: creating through a symlinked
    // parent would mint the Python live DB.
    if is_python_live_db_path(&resolved) {
        return Err(python_live_refusal(path, &resolved));
    }
    if entry_exists
        && let Some(resolved_parent) = resolved.parent()
        && resolved_parent != canonical_parent
    {
        return Err(StoreError::Contracts(
            hermes_contracts::ContractsError::InvalidInput(format!(
                "refusing to open database at {}: it resolves to {}, outside its profile \
                 home directory {}; remove the symlink alias or import into an owned DB instead",
                path.display(),
                resolved.display(),
                canonical_parent.display()
            )),
        ));
    }
    // Hardlink policy: an existing database file with a link count
    // other than 1 is reachable under another pathname that no
    // canonical-path check in this process can see (the alias sits
    // in a different directory, possibly the Python live home).
    // Canonicalization sees only the supplied name, so refuse any
    // multiply-linked existing file outright. A fresh copy (the
    // import/publish path) has its own inode with link count 1.
    #[cfg(unix)]
    let mut recorded_identity: Option<DbFileIdentity> = None;
    #[cfg(not(unix))]
    let recorded_identity: Option<DbFileIdentity> = None;
    #[cfg(unix)]
    if entry_exists {
        use std::os::unix::fs::MetadataExt as _;
        let meta = std::fs::metadata(&resolved).map_err(StoreError::from)?;
        if meta.is_file() {
            recorded_identity = Some(DbFileIdentity {
                dev: meta.dev(),
                ino: meta.ino(),
                nlink: meta.nlink(),
            });
        }
        if meta.is_file() && meta.nlink() != 1 {
            return Err(StoreError::Contracts(
                hermes_contracts::ContractsError::InvalidInput(format!(
                    "refusing to open database at {}: it resolves to {} with {} hard links; \
                     a hardlink alias under another pathname cannot be trusted, so this \
                     file must not be opened as an owned database (replace it with an \
                     independent copy that has a single link)",
                    path.display(),
                    resolved.display(),
                    meta.nlink()
                )),
            ));
        }
    }
    Ok((resolved, recorded_identity))
}

/// Post-open identity verification (unbound form, used by the
/// read-only door): like [`verify_opened_db_identity_bound`] but
/// without a pre-open identity record — the post-open stat must
/// still show a singly-linked file.
pub(crate) fn verify_opened_db_identity(conn: &Connection, resolved: &Path) -> StoreResult<()> {
    verify_opened_db_identity_bound(conn, resolved, None)
}

/// Post-open identity verification for both doors: after rusqlite
/// opens the lexical path, prove SQLite actually opened the file
/// the guard validated (`resolved`). The `database_list` pragma
/// names the file SQLite opened and its canonical form must equal
/// the validated path's canonical form; on Unix we additionally
/// re-stat the validated path and require the SAME (device,
/// inode) recorded BEFORE the open (when one was recorded) with
/// link count 1 — so a directory entry swapped between guard and
/// open is caught even if the replacement is itself singly
/// linked. On Linux we further require an open fd in this
/// process referencing that inode. On non-Unix platforms the
/// pragma check is best-effort only (no `/proc/self/fd` to scan).
///
/// Residual TOCTOU (documented, not hidden): rusqlite exposes no
/// file descriptor for its connection, so the fd scan is
/// process-wide — another holder in this same process holding the
/// validated file can satisfy it while our connection points
/// elsewhere; the pragma equality + pre-open (device, inode)
/// identity are what bind our connection and the guarded entry.
/// A swap landing BETWEEN this verification and the first write
/// is outside what pathname-based checks can close; the writer
/// lock sidecar and trusted-root enumeration at the daemon layer
/// are the mitigations there.
#[allow(unused_variables)]
pub(crate) fn verify_opened_db_identity_bound(
    conn: &Connection,
    resolved: &Path,
    identity: Option<&DbFileIdentity>,
) -> StoreResult<()> {
    // Force the main file open so the fd scan below sees SQLite's fd.
    let _: i64 = conn.query_row("PRAGMA schema_version", [], |row| row.get(0))?;
    let opened: Option<String> = conn
        .query_row(
            "SELECT file FROM pragma_database_list WHERE name = 'main'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let Some(opened) = opened.filter(|f| !f.is_empty()) else {
        return Err(StoreError::Contracts(
            hermes_contracts::ContractsError::InvalidInput(format!(
                "refusing to use opened database for {}: SQLite reports no main database \
                 file (in-memory or temporary), which does not match the validated path {}",
                resolved.display(),
                resolved.display()
            )),
        ));
    };
    let opened_canonical = PathBuf::from(&opened).canonicalize().map_err(|source| {
        StoreError::Contracts(hermes_contracts::ContractsError::InvalidInput(format!(
            "refusing to use opened database at {opened}: it cannot be resolved \
                 ({source}) to compare against the validated path {}",
            resolved.display()
        )))
    })?;
    let expected = resolved.canonicalize().map_err(|source| {
        StoreError::Contracts(hermes_contracts::ContractsError::InvalidInput(format!(
            "refusing to use opened database for {}: the validated path cannot be \
             resolved now ({source}), so the opened file cannot be bound to it",
            resolved.display()
        )))
    })?;
    if opened_canonical != expected {
        return Err(StoreError::Contracts(
            hermes_contracts::ContractsError::InvalidInput(format!(
                "refusing to use opened database: SQLite opened {} but the guard validated \
                 {}; the path changed after validation, so nothing was read or written \
                 through this connection",
                opened_canonical.display(),
                expected.display()
            )),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let post_meta = std::fs::metadata(&expected).map_err(StoreError::from)?;
        if let Some(recorded) = identity
            && (post_meta.dev() != recorded.dev || post_meta.ino() != recorded.ino)
        {
            return Err(StoreError::Contracts(
                hermes_contracts::ContractsError::InvalidInput(format!(
                    "refusing to use opened database for {}: the validated path now resolves \
                     to device {}, inode {} but the guard recorded device {}, inode {} \
                     before opening; the file was replaced after validation, so nothing \
                     was read or written through this connection",
                    expected.display(),
                    post_meta.dev(),
                    post_meta.ino(),
                    recorded.dev,
                    recorded.ino
                )),
            ));
        }
        if post_meta.is_file() && post_meta.nlink() != 1 {
            return Err(StoreError::Contracts(
                hermes_contracts::ContractsError::InvalidInput(format!(
                    "refusing to use opened database for {}: it now has {} hard links; \
                     a singly-linked owned database is required (a hardlink alias \
                     cannot be trusted)",
                    expected.display(),
                    post_meta.nlink()
                )),
            ));
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt as _;
        let expected_meta = std::fs::metadata(&expected).map_err(StoreError::from)?;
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
            return Err(StoreError::Contracts(
                hermes_contracts::ContractsError::InvalidInput(format!(
                    "refusing to use opened database for {}: no open file descriptor in \
                     this process references the validated file, so SQLite did not open it",
                    expected.display()
                )),
            ));
        }
    }
    Ok(())
}

/// The Constraint 1 refusal error, naming the given path and (when
/// different) the canonical path it resolves to.
fn python_live_refusal(path: &Path, resolved: &Path) -> StoreError {
    let via = if resolved == path {
        String::new()
    } else {
        format!(" (resolving to {})", resolved.display())
    };
    StoreError::Contracts(hermes_contracts::ContractsError::InvalidInput(format!(
        "refusing to open Python live database at {}{via}: Rust owns its own profile DB; import into it instead of opening this file",
        path.display()
    )))
}

/// Canonical form of `path`'s parent directory: the longest existing
/// ancestor canonicalized (resolving any symlinked components),
/// with any not-yet-created trailing components appended. Creates
/// nothing. A bare file name resolves against the current directory.
fn canonical_parent_dir(path: &Path) -> StoreResult<PathBuf> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    // Absolutize relative parents against the cwd so the ancestor
    // walk always terminates at an existing root.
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
            // Unreachable for absolute paths (the root exists), but
            // fail closed rather than guessing a resolution.
            _ => {
                return Err(StoreError::Contracts(
                    hermes_contracts::ContractsError::InvalidInput(format!(
                        "refusing to open database at {}: its directory cannot be resolved",
                        path.display()
                    )),
                ));
            }
        }
    }
}

/// Constraint 1 guard: the Python install's live default-profile DB is
/// `<home>/.hermes/state.db`. The Rust store must never open it as a
/// working database (import into an owned DB instead). Profile DBs under
/// `<home>/.hermes/profiles/<name>/state.db` do not match this shape.
pub(crate) fn is_python_live_db_path(path: &Path) -> bool {
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        if component.as_os_str() == ".hermes"
            && let Some(next) = components.next()
            && next.as_os_str() == "state.db"
        {
            return true;
        }
    }
    false
}

/// Probe FTS5 support the way Python does: a throwaway temp virtual table.
fn sqlite_supports_fts5(tx: &Transaction<'_>) -> bool {
    match tx.execute(
        "CREATE VIRTUAL TABLE temp._hermes_fts5_probe USING fts5(x)",
        [],
    ) {
        Ok(_) => {
            let _ = tx.execute("DROP TABLE temp._hermes_fts5_probe", []);
            true
        }
        Err(_) => false,
    }
}

/// Apply SCHEMA35 and version stamping inside `tx`, in Python
/// `_init_schema` order: declarative DDL, column reconciliation, PK
/// heals, the marker heal, state-meta/platform indexes, deferred
/// indexes/triggers, list-revision triggers, NULL-`active` heal,
/// version stamp/bump, unique-title index, then FTS.
///
/// Mirrors `_init_schema` for a fresh store and for reopening a store
/// this build created. Existing stores below SCHEMA_VERSION get the
/// declarative DDL plus the version bump (gated on FTS5 availability,
/// as in Python); the version-gated data-migration ladder and the
/// settled-trigger skip are deferred (see module docs).
fn init_schema(tx: &Transaction<'_>) -> StoreResult<()> {
    let fts5_available = sqlite_supports_fts5(tx);

    tx.execute_batch(SCHEMA_SQL)?;

    // Column reconciliation, then the table-shape repairs ADD COLUMN
    // cannot express. Deferred indexes referencing reconciler-added
    // columns must be created after this point.
    crate::reconcile::reconcile_columns(tx)?;
    crate::reconcile::heal_gateway_routing_pk(tx)?;
    crate::reconcile::heal_session_model_usage_pk(tx)?;
    crate::reconcile::heal_reset_delegate_marker(tx)?;

    tx.execute_batch(STATE_META_LINEAGE_INDEX_SQL)?;
    tx.execute_batch(STATE_META_LOCAL_POLICY_TARGET_INDEX_SQL)?;
    tx.execute_batch(STATE_META_LOCAL_TARGET_INDEX_SQL)?;
    tx.execute_batch(PLATFORM_MESSAGE_INDEX_SQL)?;
    tx.execute_batch(DEFERRED_INDEX_SQL)?;
    tx.execute_batch(SESSIONS_LIST_REVISION_SQL)?;

    // Heal NULL `active` rows (older reconcilers could add the column
    // without NOT NULL DEFAULT 1); probe first so a clean store writes
    // nothing beyond the transaction itself. A no-op on a fresh store.
    let has_null_active: Option<i64> = tx
        .query_row(
            "SELECT 1 FROM messages WHERE active IS NULL LIMIT 1",
            [],
            |row| row.get(0),
        )
        .optional()?;
    if has_null_active.is_some() {
        tx.execute("UPDATE messages SET active = 1 WHERE active IS NULL", [])?;
    }

    // Recount harmonization (existing-DB repair): sessions whose
    // denormalized counts drifted from the append-path semantics
    // (older recounts counted tool-role rows instead) are
    // recomputed in this same transaction; mismatched-only, so a
    // clean store writes nothing.
    tx.execute(&recount_mismatched_sessions_sql(), [])?;

    let existing: Option<i64> = tx
        .query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
            row.get(0)
        })
        .optional()?;
    match existing {
        None => {
            // Fresh store: stamp SCHEMA_VERSION and provenance together,
            // exactly as `_init_schema`'s no-row branch does.
            tx.execute(
                "INSERT INTO schema_version (version) VALUES (?1)",
                [SCHEMA_VERSION],
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO state_meta (key, value) VALUES (?1, ?2)",
                [
                    "store_instance_id",
                    hermes_contracts::Uuid::new_v4().to_string().as_str(),
                ],
            )?;
            tx.execute(
                "INSERT OR IGNORE INTO state_meta (key, value) \
                 VALUES ('store_created_at_utc', strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'))",
                [],
            )?;
            for key in FRESH_META_KEYS {
                tx.execute(
                    "INSERT OR IGNORE INTO state_meta (key, value) VALUES (?1, '1')",
                    [key],
                )?;
            }
        }
        Some(found) if found > SCHEMA_VERSION => {
            return Err(StoreError::UnsupportedVersion { found });
        }
        Some(found) if found < SCHEMA_VERSION => {
            // Declarative DDL above has landed; the Python version-gated
            // data migrations are deferred. The bump itself stays gated
            // on FTS5 availability so a no-FTS5 runtime never claims current.
            if fts5_available {
                tx.execute("UPDATE schema_version SET version = ?1", [SCHEMA_VERSION])?;
            }
        }
        Some(_) => {}
    }

    tx.execute_batch(TITLE_UNIQUE_INDEX_SQL)?;

    if fts5_available {
        tx.execute_batch(FTS_SQL)?;
        // Trigram is optional: a missing tokenizer disables only that index.
        match tx.execute_batch(FTS_TRIGRAM_SQL) {
            Ok(()) => {}
            Err(err) if err.to_string().contains("no such tokenizer: trigram") => {}
            Err(err) => return Err(err.into()),
        }
        stamp_settled_fts_layout(tx)?;
    }
    Ok(())
}

/// Write `fts_storage_version` when the stored layout is exactly current.
///
/// Common-case check: the base vtable reads `messages_fts_src` and no
/// rebuild is in flight. The full stored-form layout comparison,
/// trash/empty-index probes, and newer-version protection are deferred
/// with the rebuild machinery.
fn stamp_settled_fts_layout(tx: &Transaction<'_>) -> StoreResult<()> {
    let fts_sql: Option<String> = tx
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let Some(fts_sql) = fts_sql else {
        return Ok(());
    };
    if !fts_sql.contains("messages_fts_src") {
        return Ok(());
    }
    for marker in FTS_REBUILD_MARKERS {
        let present: Option<String> = tx
            .query_row(
                "SELECT value FROM state_meta WHERE key = ?1",
                [marker],
                |row| row.get(0),
            )
            .optional()?;
        if present.is_some() {
            return Ok(());
        }
    }
    tx.execute(
        "INSERT INTO state_meta (key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        [
            FTS_STORAGE_VERSION_KEY,
            FTS_STORAGE_VERSION.to_string().as_str(),
        ],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_classification_covers_locked_and_busy() {
        // A real contender: hold BEGIN IMMEDIATE on a raw connection and
        // confirm a second connection with a zero busy timeout reports
        // busy/locked, and that run_write exhausts a short patience.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        let holder = StoreHolder::open_own_db(&path).expect("open holder");

        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch("PRAGMA busy_timeout=0; PRAGMA journal_mode=WAL;")
            .unwrap();
        raw.execute_batch("BEGIN IMMEDIATE").unwrap();

        let err = holder
            .run_write(0.15, |conn| {
                conn.execute("INSERT INTO state_meta (key, value) VALUES ('k', 'v')", [])?;
                Ok(())
            })
            .expect_err("locked write must exhaust patience");
        assert!(
            matches!(err, StoreError::WriteBusy { .. }),
            "expected WriteBusy, got {err:?}"
        );
        raw.execute_batch("ROLLBACK").unwrap();

        // After release the same write lands.
        holder
            .run_write(2.0, |conn| {
                conn.execute("INSERT INTO state_meta (key, value) VALUES ('k', 'v')", [])?;
                Ok(())
            })
            .expect("write after release");
    }

    #[test]
    fn second_writer_fails_fast_naming_holder_after_short_patience() {
        // A live holder records its PID in the lock file; a second open
        // with a short patience budget fails with WriterLockHeld naming
        // that PID instead of blocking forever, and an open after the
        // holder drops succeeds.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        let holder = StoreHolder::open_own_db(&path).expect("open holder");

        let recorded = std::fs::read_to_string(writer_lock_path(&path)).expect("read lock file");
        assert_eq!(
            recorded.trim().parse::<u32>().ok(),
            Some(std::process::id()),
            "lock file must record the holder PID, got {recorded:?}"
        );

        let started = Instant::now();
        let err = match StoreHolder::open_own_db_patience(&path, 0.3) {
            Ok(_) => panic!("contended open must fail after the patience budget"),
            Err(err) => err,
        };
        assert!(
            started.elapsed().as_secs_f64() < 5.0,
            "contended open took {:?}, want a fast fail",
            started.elapsed()
        );
        match err {
            StoreError::WriterLockHeld { holder_pid, .. } => {
                assert_eq!(holder_pid, Some(std::process::id()));
            }
            other => panic!("expected WriterLockHeld, got {other:?}"),
        }

        drop(holder);
        let _reopened = StoreHolder::open_own_db(&path).expect("open after holder drops");
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn describe_holder_finds_external_process_via_proc_scan() {
        // An external process holding the lock file (no PID written into
        // it) is still identified by the /proc scan, with its PID named.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db_path = dir.path().join("state.db");
        let lock_path = writer_lock_path(&db_path);
        let mut child = std::process::Command::new("flock")
            .arg(&lock_path)
            .arg("sleep")
            .arg("10")
            .spawn()
            .expect("flock available");
        let pid = child.id();
        let deadline = Instant::now() + Duration::from_secs(5);
        let found = loop {
            if let Some(info) = describe_holder(&lock_path, &db_path) {
                break info;
            }
            assert!(
                Instant::now() < deadline,
                "holder scan never found flock pid {pid}"
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(found.pid, pid);
        assert!(
            format_holder(&found).contains(&pid.to_string()),
            "detail must name the holder pid: {}",
            format_holder(&found)
        );
    }

    #[test]
    fn recount_harmonizes_tool_call_semantics_and_open_repairs() {
        // Append semantics (repo.rs): array length / scalar 1 /
        // NULL 0 summed over live rows — NOT a count of tool-role
        // rows. Seed a session where the two disagree, corrupt
        // the stored counts, then prove (a) open-time repair and
        // (b) undo recount both land on append semantics.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        let sid = "recount-session";
        {
            let holder = StoreHolder::open_own_db(&path).expect("open holder");
            holder
                .with_connection(|conn| {
                    conn.execute(
                        "INSERT INTO sessions (id, source, started_at) VALUES (?1, 'tui', 1.0)",
                        [sid],
                    )?;
                    // user, assistant(tool_calls=[2 calls]), tool row,
                    // assistant(tool_calls scalar object), assistant(null)
                    let rows: [(&str, Option<&str>); 5] = [
                        ("user", None),
                        ("assistant", Some("[{\"id\":\"a\"},{\"id\":\"b\"}]")),
                        ("tool", None),
                        ("assistant", Some("{\"id\":\"c\"}")),
                        ("assistant", None),
                    ];
                    for (role, calls) in rows {
                        conn.execute(
                            "INSERT INTO messages (session_id, role, tool_calls, timestamp, active) \
                             VALUES (?1, ?2, ?3, 1.0, 1)",
                            rusqlite::params![sid, role, calls],
                        )?;
                    }
                    conn.execute(
                        "UPDATE sessions SET message_count = 99, tool_call_count = 42 WHERE id = ?1",
                        [sid],
                    )?;
                    Ok(())
                })
                .expect("seed");
            // Holder drops here (writer lock released for reopen).
        }
        let holder = StoreHolder::open_own_db(&path).expect("reopen repairs counts");
        holder
            .with_connection(|conn| {
                let (mc, tc): (i64, i64) = conn.query_row(
                    "SELECT message_count, tool_call_count FROM sessions WHERE id = ?1",
                    [sid],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                // 5 live rows; tool semantics: 2 + 0 + 1 + 0 = 3
                // (the old role='tool' recount would say 1).
                assert_eq!(mc, 5, "open repair message_count");
                assert_eq!(tc, 3, "open repair tool_call_count");
                Ok(())
            })
            .expect("read repaired");
        // Undo recount: deactivating from the user row onward
        // removes everything; counts fall to zero via the same fn.
        let removed = holder
            .undo_last_exchange(&SessionId::new(sid.to_owned()))
            .expect("undo");
        assert_eq!(removed, 5);
        holder
            .with_connection(|conn| {
                let (mc, tc): (i64, i64) = conn.query_row(
                    "SELECT message_count, tool_call_count FROM sessions WHERE id = ?1",
                    [sid],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                assert_eq!((mc, tc), (0, 0));
                Ok(())
            })
            .expect("read after undo");
    }

    #[test]
    fn jitter_sleeps_stay_in_fast_tier_bounds() {
        let started = Instant::now();
        assert!(sleep_before_retry(started, 5.0));
        let elapsed = started.elapsed().as_secs_f64();
        assert!(
            (0.015..=0.160).contains(&elapsed),
            "fast jitter slept {elapsed}s, want ~20-150ms"
        );
    }

    /// H5: the pre-open (device, inode) record binds the post-open
    /// check — replacing the file between guard and open (a fresh,
    /// singly-linked inode at the same path) must be refused,
    /// while an untouched file passes.
    #[cfg(unix)]
    #[test]
    fn bound_identity_detects_file_replaced_after_guard() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        std::fs::write(&path, b"").expect("seed db file");
        let (resolved, identity) = guard_owned_db_path_bound(&path).expect("guard");
        let identity = identity.expect("existing file records identity");

        // Untouched file: bound verification passes.
        let conn = Connection::open(&path).expect("open untouched");
        conn.execute_batch("CREATE TABLE t (x INTEGER);")
            .expect("force file use");
        verify_opened_db_identity_bound(&conn, &resolved, Some(&identity))
            .expect("untouched file matches recorded identity");
        drop(conn);

        // Replace the entry with a DIFFERENT inode (rename the
        // original aside first so the inode cannot be recycled),
        // then open the replacement: the recorded identity no
        // longer matches the validated path and must refuse.
        let aside = dir.path().join("state.db.aside");
        std::fs::rename(&path, &aside).expect("move original aside");
        std::fs::write(&path, b"").expect("replacement file");
        let conn2 = Connection::open(&path).expect("open replacement");
        conn2
            .execute_batch("CREATE TABLE t (x INTEGER);")
            .expect("force file use");
        let err = verify_opened_db_identity_bound(&conn2, &resolved, Some(&identity))
            .expect_err("replaced file must refuse");
        assert!(
            err.to_string().contains("was replaced after validation"),
            "{err}"
        );
    }
}
