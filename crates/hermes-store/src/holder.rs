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
//! The version-gated *data* migration ladder (v16/v18/v20/v22/v23/
//! v25/v29/v30/v33–v35 row backfills plus the bounded `message_uid`
//! backfill and the v29/v30 trigram-exclusion gate) runs inside the
//! same init transaction, each step gated on the stored version
//! exactly as in Python `_run_data_migrations`. Stores already
//! stamped at the current version by an older build lack the
//! `schema_repairs_applied` marker, so their first open here runs
//! the whole ladder once as a repair pass and stamps the marker in
//! the same transaction. Migration failures are fail-closed
//! here (unlike Python's best-effort swallowing): the transaction
//! rolls back and the database stays at its prior version, so the
//! version is never stamped past a backfill that did not land. FTS
//! rebuild/stale-detach machinery, the read pool, and the OFD WAL
//! lock guard remain Wave 1+ work; column additions never need them
//! (reconciliation is declarative).

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_contracts::{ContractsError, SessionId, SessionRecord};
use rusqlite::{Connection, ErrorCode, OptionalExtension, Transaction, TransactionBehavior};

use crate::read_only::{decode_display_metadata, resume_lineage_ids_on_conn, stored_reactions};
use crate::schema::{
    DEFERRED_INDEX_SQL, FTS_SQL, FTS_STORAGE_VERSION, FTS_TRIGRAM_SQL, PLATFORM_MESSAGE_INDEX_SQL,
    SCHEMA_SQL, SCHEMA_VERSION, SESSION_MODEL_USAGE_HEAL_DDL, SESSION_MODEL_USAGE_INDEX_SQL,
    SESSIONS_LIST_REVISION_SQL, STATE_META_LINEAGE_INDEX_SQL,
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
/// `state_meta` key listing the data-repair ids this build has applied
/// (see [`REPAIR_STEP_IDS`]). Stores stamped v35 by older builds lack
/// it, so their absence is the signal to run one restored-backfills
/// repair pass on open. The stored VALUE is validated, not just its
/// presence: an empty, partial (subset of ids), or unknown-id marker
/// is incomplete and re-runs only the missing repairs (idempotent)
/// before re-stamping the complete list; an exact complete list is
/// the only no-op. Re-running still matters beyond idempotence: an
/// already-current store may hold rows newer code touched.
const SCHEMA_REPAIRS_MARKER_KEY: &str = "schema_repairs_applied";
/// Data-repair ids the marker lists: every version-gated row backfill
/// in the ladder. v29/v30 share one trigram step but keep both ids,
/// matching the versions that introduced them.
const REPAIR_STEP_IDS: [&str; 11] = [
    "v16", "v18", "v20", "v22", "v23", "v25", "v29", "v30", "v33", "v34", "v35",
];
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
    /// Held for the lock lifetime (RAII); the handle is read
    /// only on Unix (flock / LOCK_UN in Drop), so non-Unix
    /// builds would otherwise flag it dead.
    #[cfg_attr(not(unix), allow(dead_code))]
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

/// Outcome of [`StoreHolder::set_desktop_agent_reaction`]: the
/// resolved row id, its role, and the post-write reactions; `None`
/// when no row resolves.
pub type DesktopReactionOutcome = Option<(i64, String, Vec<serde_json::Value>)>;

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
                    match init_schema(&tx, path)
                        .and_then(|()| tx.commit().map_err(StoreError::from))
                    {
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

    /// Set (empty `emoji` clears) the desktop agent's tapback on one
    /// message, in one write transaction: the row's
    /// `display_metadata.reactions` keeps every other author and
    /// metadata key, the same emoji again retracts, a different one
    /// replaces (Python `set_message_reaction`, `author="agent"`).
    ///
    /// With `row_id` the row must be visible in `session`'s verified
    /// resume lineage (`active = 1 OR compacted = 1`); without it the
    /// target is the latest active nonempty `user` message of
    /// `session` itself, stepped back `messages_back` user turns.
    /// Returns the row id, its role, and the post-write reactions, or
    /// `None` when no row resolves (nothing is written then).
    pub fn set_desktop_agent_reaction(
        &self,
        session: &SessionId,
        row_id: Option<i64>,
        messages_back: u64,
        emoji: &str,
    ) -> StoreResult<DesktopReactionOutcome> {
        let session_id = session.as_str().to_owned();
        let emoji = emoji.to_owned();
        self.run_write::<DesktopReactionOutcome>(TRANSCRIPT_WRITE_PATIENCE_S, move |conn| {
            let target: Option<(i64, String, Option<String>)> = match row_id {
                Some(wanted) => {
                    let row: Option<(String, Option<String>, String)> = conn
                        .query_row(
                            "SELECT role, display_metadata, session_id FROM messages \
                                 WHERE id = ?1 AND (active = 1 OR compacted = 1)",
                            [wanted],
                            |row| {
                                Ok((
                                    row.get::<_, String>(0)?,
                                    row.get::<_, Option<String>>(1)?,
                                    row.get::<_, String>(2)?,
                                ))
                            },
                        )
                        .optional()?;
                    match row {
                        Some((role, meta, owner)) => {
                            let lineage = resume_lineage_ids_on_conn(conn, &session_id)?;
                            if lineage.contains(&owner) {
                                Some((wanted, role, meta))
                            } else {
                                None
                            }
                        }
                        None => None,
                    }
                }
                None => {
                    let offset = i64::try_from(messages_back).unwrap_or(i64::MAX);
                    conn.query_row(
                        "SELECT id, role, display_metadata FROM messages \
                             WHERE session_id = ?1 AND role = 'user' AND active = 1 \
                               AND content IS NOT NULL AND TRIM(content) != '' \
                             ORDER BY id DESC LIMIT 1 OFFSET ?2",
                        rusqlite::params![session_id, offset],
                        |row| {
                            Ok((
                                row.get::<_, i64>(0)?,
                                row.get::<_, String>(1)?,
                                row.get::<_, Option<String>>(2)?,
                            ))
                        },
                    )
                    .optional()?
                }
            };
            let Some((target_id, role, stored_meta)) = target else {
                return Ok(None);
            };
            let mut meta = decode_display_metadata(stored_meta.as_deref());
            let existing = stored_reactions(&meta);
            let mut reactions: Vec<serde_json::Value> = existing
                .iter()
                .filter(|entry| {
                    entry.get("author").and_then(serde_json::Value::as_str) != Some("agent")
                })
                .cloned()
                .collect();
            let previous_emoji = existing
                .iter()
                .find(|entry| {
                    entry.get("author").and_then(serde_json::Value::as_str) == Some("agent")
                })
                .and_then(|entry| entry.get("emoji"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            if !emoji.is_empty() && previous_emoji.as_deref() != Some(emoji.as_str()) {
                reactions.push(serde_json::json!({
                    "emoji": emoji,
                    "author": "agent",
                    "at": now_epoch(),
                }));
            }
            if reactions.is_empty() {
                meta.remove("reactions");
            } else {
                meta.insert(
                    "reactions".to_owned(),
                    serde_json::Value::Array(reactions.clone()),
                );
            }
            let new_meta: Option<String> = if meta.is_empty() {
                None
            } else {
                Some(serde_json::Value::Object(meta).to_string())
            };
            conn.execute(
                "UPDATE messages SET display_metadata = ?1 WHERE id = ?2",
                rusqlite::params![new_meta, target_id],
            )?;
            Ok(Some((target_id, role, reactions)))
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
        self.fork_session_with_cwd(parent_id, new_id, title, through_message_id, None)
    }

    /// Fork a session and record the child's workspace in the same transaction.
    pub fn fork_session_with_cwd(
        &self,
        parent_id: &SessionId,
        new_id: &SessionId,
        title: Option<&str>,
        through_message_id: Option<i64>,
        cwd: Option<&Path>,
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
                 system_prompt_hash, started_at, title, cwd) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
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
                    cwd.map(Path::to_string_lossy),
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
/// this build created. Existing stores below SCHEMA_VERSION run the
/// version-gated data-migration ladder (see [`run_data_migrations`])
/// and only then stamp the new version (gated on FTS5 availability
/// and trigram-migration completion, as in Python); any migration
/// failure aborts the init transaction, leaving the stored version
/// unchanged. `db_path` locates the v18 `sessions.json` backfill
/// source next to the database.
fn init_schema(tx: &Transaction<'_>, db_path: &Path) -> StoreResult<()> {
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
    // Set by the v29/v30 trigram migration when it replaced the view:
    // the rebuild runs after the FTS DDL below recreates it.
    let mut trigram_rebuild_needed = false;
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
            // Born current: every repair is vacuously applied, so the
            // marker lands with the creation stamp and the repair pass
            // below never runs for this store.
            stamp_schema_repairs_marker(tx)?;
        }
        Some(found) if found > SCHEMA_VERSION => {
            return Err(StoreError::UnsupportedVersion { found });
        }
        Some(found) if found < SCHEMA_VERSION => {
            // Declarative DDL above has landed; now the version-gated
            // data backfills, then the bounded message_uid backfill.
            // Any failure propagates and rolls the init transaction
            // back: the stored version stays at `found` and the next
            // open retries the whole ladder. The bump itself stays
            // gated on FTS5 availability (and trigram completion) so
            // a no-FTS5 runtime never claims current.
            let fts_migrations_complete = run_data_migrations(
                tx,
                db_path,
                found,
                fts5_available,
                &mut trigram_rebuild_needed,
                None,
            )?;
            advance_message_uid_backfill(tx)?;
            if fts5_available && fts_migrations_complete {
                tx.execute("UPDATE schema_version SET version = ?1", [SCHEMA_VERSION])?;
                // The ladder just landed every repair this store was
                // missing, so stamp the marker with the version bump
                // in this same transaction: a crash before commit
                // rolls both back and the next open re-runs the ladder.
                stamp_schema_repairs_marker(tx)?;
            }
        }
        Some(_) => {
            // Already current: Python still runs the bounded
            // message_uid backfill on every open until its done
            // marker lands (stores stamped to v35 by older builds
            // that skipped the ladder converge here). Stores stamped
            // v35 before this build existed also lack the repairs
            // marker: run the missing ladder steps once as a repair
            // pass (gated per-step on the marker VALUE, all
            // idempotent) and stamp the complete marker in the same
            // transaction, gated on FTS5/trigram completion exactly
            // like the version bump above — an incomplete pass leaves
            // the stored marker untouched so the next open retries
            // the still-missing steps. Only an exact complete marker
            // skips the pass.
            let (marker_complete, missing_repairs) = schema_repairs_marker_state(tx)?;
            if !marker_complete {
                let fts_migrations_complete = run_data_migrations(
                    tx,
                    db_path,
                    0,
                    fts5_available,
                    &mut trigram_rebuild_needed,
                    Some(&missing_repairs),
                )?;
                advance_message_uid_backfill(tx)?;
                if fts5_available && fts_migrations_complete {
                    stamp_schema_repairs_marker(tx)?;
                }
            } else {
                advance_message_uid_backfill(tx)?;
            }
        }
    }

    tx.execute_batch(TITLE_UNIQUE_INDEX_SQL)?;

    if fts5_available {
        tx.execute_batch(FTS_SQL)?;
        // Whether the trigram triggers already exist decides, after
        // creation below, whether the index needs a rebuild: a store
        // whose trigram creation previously failed on a missing
        // tokenizer has the view but no vtable/triggers, so the open
        // that finally creates them must also rebuild or historical
        // rows stay unindexed (upstream `_init_fts` measures missing
        // triggers before ensure and rebuilds when creation lands).
        let trigram_trigger_count: i64 = tx.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' \
             AND name IN ('messages_fts_trigram_insert', \
                          'messages_fts_trigram_delete', \
                          'messages_fts_trigram_update')",
            [],
            |row| row.get(0),
        )?;
        let trigram_triggers_missing = trigram_trigger_count < 3;
        // Trigram is optional: a missing tokenizer disables only that index.
        let trigram_created = match tx.execute_batch(FTS_TRIGRAM_SQL) {
            Ok(()) => true,
            Err(err) if err.to_string().contains("no such tokenizer: trigram") => false,
            Err(err) => return Err(err.into()),
        };
        if trigram_created && (trigram_rebuild_needed || trigram_triggers_missing) {
            // v29/v30: purge historical rows the new source-filtered
            // view excludes (cron/subagent/tool/delegate rows indexed
            // by older view/trigger definitions) by rebuilding from
            // the recreated view. A missing trigram tokenizer only
            // disables the index (tolerated above), never the store.
            match tx.execute(
                "INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('rebuild')",
                [],
            ) {
                Ok(_) => {}
                Err(err) if err.to_string().contains("no such tokenizer: trigram") => {}
                Err(err) => return Err(err.into()),
            }
        }
        stamp_settled_fts_layout(tx)?;
    }
    Ok(())
}

/// Named fail-closed migration failure: the init transaction rolls
/// back and the database stays at its prior schema version.
fn migration_error(step: &str, detail: String) -> StoreError {
    StoreError::Contracts(ContractsError::Backend(format!(
        "schema migration {step} failed; database left at its prior version: {detail}"
    )))
}

/// Non-throwing JSON marker lookup (Python `_sql_json_extract`): an
/// invalid-JSON `model_config` reads as an empty object instead of
/// raising, so one malformed row never blocks the whole backfill.
fn sql_json_extract(expression: &str, path: &str) -> String {
    format!(
        "json_extract((CASE WHEN json_valid({expression}) THEN {expression} \
         ELSE json_object() END), '{path}')"
    )
}

/// `  AND ...` clauses rejecting children that are NOT compression
/// continuations of `parent` (branch/delegate/reset forks, tool
/// sessions); Python `_non_continuation_child_sql`.
fn non_continuation_child_sql(child: &str, parent: &str) -> String {
    let mut sql = String::new();
    for marker in ["_branched_from", "_delegate_from", "_reset_from"] {
        sql.push_str(&format!(
            "  AND COALESCE({}, '') != {parent}\n",
            sql_json_extract(&format!("{child}model_config"), &format!("$.{marker}"))
        ));
    }
    sql.push_str(&format!("  AND COALESCE({child}source, '') != 'tool'\n"));
    sql
}

/// Subagent runs, not branch, reset, or compression children
/// (Python `_ephemeral_child_sql` for the `sessions` alias).
fn ephemeral_child_sql() -> String {
    let branch = format!(
        "{} IS NOT NULL OR EXISTS (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id AND p.end_reason = 'branched' AND sessions.started_at >= p.ended_at)",
        sql_json_extract("sessions.model_config", "$._branched_from")
    );
    let compression = "EXISTS (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id AND p.end_reason = 'compression')";
    let reset = format!(
        "{} IS NOT NULL OR EXISTS (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id AND p.end_reason IN ('session_reset', 'session_switch', 'idle', 'daily', 'suspended', 'resume_pending_expired') AND sessions.session_key IS NOT NULL AND sessions.session_key != '' AND sessions.session_key = p.session_key)",
        sql_json_extract("sessions.model_config", "$._reset_from")
    );
    format!(
        "(sessions.parent_session_id IS NOT NULL AND NOT ({branch}) AND NOT ({compression}) AND NOT ({reset}))"
    )
}

/// v20 seed (Python `_SESSION_MODEL_USAGE_V20_SEED_SQL`): seed
/// `session_model_usage` from session aggregates; OR IGNORE keeps
/// newer rows. The `task` column takes its `''` default (main loop).
const SESSION_MODEL_USAGE_V20_SEED_SQL: &str = r##"INSERT OR IGNORE INTO session_model_usage (
                               session_id, model, billing_provider,
                               billing_base_url, billing_mode,
                               api_call_count, input_tokens,
                               output_tokens, cache_read_tokens,
                               cache_write_tokens, reasoning_tokens,
                               estimated_cost_usd, actual_cost_usd,
                               cost_status, cost_source, first_seen, last_seen
                           )
                           SELECT id, COALESCE(model, 'unknown'),
                                  COALESCE(billing_provider, ''),
                                  COALESCE(billing_base_url, ''),
                                  COALESCE(billing_mode, ''),
                                  COALESCE(api_call_count, 0),
                                  COALESCE(input_tokens, 0),
                                  COALESCE(output_tokens, 0),
                                  COALESCE(cache_read_tokens, 0),
                                  COALESCE(cache_write_tokens, 0),
                                  COALESCE(reasoning_tokens, 0),
                                  COALESCE(estimated_cost_usd, 0),
                                  COALESCE(actual_cost_usd, 0),
                                  cost_status, cost_source,
                                  started_at, COALESCE(ended_at, started_at)
                           FROM sessions
                           WHERE COALESCE(input_tokens, 0)
                                 + COALESCE(output_tokens, 0)
                                 + COALESCE(cache_read_tokens, 0)
                                 + COALESCE(cache_write_tokens, 0)
                                 + COALESCE(reasoning_tokens, 0) > 0"##;

/// JSON truthiness as Python evaluates it for the v18 flag fields
/// (`1 if entry.get("expiry_finalized") or entry.get("memory_flushed")
/// else 0`): booleans by value, numbers by nonzero, strings and
/// containers by nonemptiness, null/missing false. Numeric `0` and
/// `""` therefore do NOT read as true.
fn json_truthy(value: Option<&serde_json::Value>) -> bool {
    match value {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(serde_json::Value::String(s)) => !s.is_empty(),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        Some(serde_json::Value::Object(o)) => !o.is_empty(),
        Some(serde_json::Value::Null) | None => false,
    }
}

/// v18: best-effort gateway metadata backfill from `sessions.json`
/// (Python `_backfill_gateway_metadata_from_sessions_json`). Only
/// fills NULL columns — never overwrites newer data. A missing file
/// is a no-op (as in Python); a present-but-unreadable file fails
/// closed so the version never stamps past an unapplied backfill.
fn backfill_gateway_metadata_from_sessions_json(
    tx: &Transaction<'_>,
    db_path: &Path,
) -> StoreResult<()> {
    let Some(parent) = db_path.parent() else {
        return Ok(());
    };
    let sessions_file = parent.join("sessions").join("sessions.json");
    if !sessions_file.exists() {
        return Ok(());
    }
    let text = std::fs::read_to_string(&sessions_file).map_err(|e| {
        migration_error(
            "v18",
            format!("cannot read {}: {e}", sessions_file.display()),
        )
    })?;
    let data: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        migration_error(
            "v18",
            format!("{} does not parse ({e})", sessions_file.display()),
        )
    })?;
    let Some(entries) = data.as_object() else {
        return Ok(());
    };
    for (key, entry) in entries {
        if key.starts_with('_') {
            continue;
        }
        let Some(entry_obj) = entry.as_object() else {
            continue;
        };
        // Python: `if not session_id: continue` then `str(session_id)`
        // — a numeric id is its decimal text, falsy values skip.
        let session_id: String = match entry_obj.get("session_id") {
            Some(serde_json::Value::String(s)) if !s.is_empty() => s.clone(),
            Some(serde_json::Value::Number(n)) if json_truthy(entry_obj.get("session_id")) => {
                n.to_string()
            }
            _ => continue,
        };
        let origin = entry_obj.get("origin");
        let origin_obj = origin.and_then(|v| v.as_object());
        let origin_json = origin_obj.map(|o| serde_json::Value::Object(o.clone()).to_string());
        fn text_field<'a>(
            obj: &'a serde_json::Map<String, serde_json::Value>,
            name: &str,
        ) -> Option<&'a str> {
            obj.get(name).and_then(|v| v.as_str())
        }
        // Python: `entry.get("session_key") or key` — an empty (or
        // otherwise falsy) session_key falls back to the mapping key
        // instead of being preserved as-is.
        let session_key: String = match entry_obj.get("session_key") {
            Some(serde_json::Value::String(s)) if !s.is_empty() => s.clone(),
            Some(serde_json::Value::Number(n)) if json_truthy(entry_obj.get("session_key")) => {
                n.to_string()
            }
            _ => key.clone(),
        };
        tx.execute(
            "UPDATE sessions \
             SET session_key = COALESCE(session_key, ?1), \
                 chat_id = COALESCE(chat_id, ?2), \
                 chat_type = COALESCE(chat_type, ?3), \
                 thread_id = COALESCE(thread_id, ?4), \
                 display_name = COALESCE(display_name, ?5), \
                 origin_json = COALESCE(origin_json, ?6), \
                 expiry_finalized = CASE \
                     WHEN COALESCE(expiry_finalized, 0) = 0 AND ?7 = 1 THEN 1 \
                     ELSE expiry_finalized \
                 END \
             WHERE id = ?8",
            rusqlite::params![
                session_key,
                origin_obj.and_then(|o| text_field(o, "chat_id")),
                text_field(entry_obj, "chat_type"),
                origin_obj.and_then(|o| text_field(o, "thread_id")),
                text_field(entry_obj, "display_name"),
                origin_json,
                i64::from(
                    json_truthy(entry_obj.get("expiry_finalized"))
                        || json_truthy(entry_obj.get("memory_flushed"))
                ),
                session_id,
            ],
        )
        .map_err(|e| migration_error("v18", e.to_string()))?;
    }
    Ok(())
}

/// v22: `task` joins the `session_model_usage` PRIMARY KEY (`''` =
/// main loop). SQLite cannot ALTER a PK, so rebuild; existing rows
/// copy with `task=''`. The reconciler's heal runs before this
/// ladder and already rebuilds PKs lacking `task`, so this is the
/// unreachable-in-practice second guard mirroring Python (which
/// keeps both); it stays fail-closed.
fn migrate_v22_session_model_usage(tx: &Transaction<'_>) -> StoreResult<()> {
    let task_in_pk: i64 = tx.query_row(
        "SELECT COUNT(*) FROM pragma_table_info('session_model_usage') \
         WHERE name = 'task' AND pk > 0",
        [],
        |row| row.get(0),
    )?;
    if task_in_pk > 0 {
        return Ok(());
    }
    tx.execute_batch("ALTER TABLE session_model_usage RENAME TO session_model_usage_v21;")
        .map_err(|e| migration_error("v22", e.to_string()))?;
    tx.execute_batch(SESSION_MODEL_USAGE_HEAL_DDL)
        .map_err(|e| migration_error("v22", e.to_string()))?;
    tx.execute(
        "INSERT INTO session_model_usage (\
             session_id, model, billing_provider, billing_base_url, billing_mode, task, \
             api_call_count, input_tokens, output_tokens, cache_read_tokens, \
             cache_write_tokens, reasoning_tokens, estimated_cost_usd, actual_cost_usd, \
             cost_status, cost_source, first_seen, last_seen) \
         SELECT session_id, model, billing_provider, billing_base_url, billing_mode, '', \
             api_call_count, input_tokens, output_tokens, cache_read_tokens, \
             cache_write_tokens, reasoning_tokens, estimated_cost_usd, actual_cost_usd, \
             cost_status, cost_source, first_seen, last_seen \
         FROM session_model_usage_v21",
        [],
    )
    .map_err(|e| migration_error("v22", e.to_string()))?;
    tx.execute_batch("DROP TABLE session_model_usage_v21;")
        .map_err(|e| migration_error("v22", e.to_string()))?;
    for sql in SESSION_MODEL_USAGE_INDEX_SQL {
        tx.execute_batch(sql)
            .map_err(|e| migration_error("v22", e.to_string()))?;
    }
    Ok(())
}

/// v25: move inline system-prompt snapshots into the shared
/// content-addressed table (Python `_dedupe_legacy_system_prompts`).
/// Python swallows mid-loop contention and leaves the legacy column
/// as a read fallback; this port fails closed instead — every row
/// either dedupes in this transaction or the version stays put.
fn dedupe_legacy_system_prompts(tx: &Transaction<'_>) -> StoreResult<()> {
    let rows: Vec<(String, String)> = {
        let mut stmt =
            tx.prepare("SELECT id, system_prompt FROM sessions WHERE system_prompt IS NOT NULL")?;
        let mapped = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut collected = Vec::new();
        for row in mapped {
            collected.push(row?);
        }
        collected
    };
    for (session_id, prompt) in &rows {
        let prompt_hash = sha256_hex(prompt.as_bytes());
        tx.execute(
            "INSERT OR IGNORE INTO system_prompts (hash, prompt) VALUES (?1, ?2)",
            rusqlite::params![prompt_hash, prompt],
        )
        .map_err(|e| migration_error("v25", e.to_string()))?;
        tx.execute(
            "UPDATE sessions SET system_prompt_hash = ?1, system_prompt = NULL WHERE id = ?2",
            rusqlite::params![prompt_hash, session_id],
        )
        .map_err(|e| migration_error("v25", e.to_string()))?;
    }
    Ok(())
}

/// SHA-256 hex digest (Python `hashlib.sha256(...).hexdigest()`),
/// implemented in-crate because `hermes-store` carries no digest
/// dependency: the v25 dedupe hash must match rows Python wrote.
/// Correctness is pinned by `sha256_hex_matches_python_vectors`.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded: Vec<u8> = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    // Padded length is a multiple of 64 by construction.
    for chunk in padded.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

/// Text form of a JSON-extracted marker value (markers are stored
/// as strings; numbers stringify as Python would compare them).
/// Nonempty STRING marker value (upstream v35 worker-id evidence:
/// `isinstance(i, str) and i`). Numbers, booleans, and null are not
/// evidence.
fn string_worker_id(value: &rusqlite::types::Value) -> Option<String> {
    match value {
        rusqlite::types::Value::Text(s) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

fn marker_text(value: rusqlite::types::Value) -> Option<String> {
    match value {
        rusqlite::types::Value::Text(s) => Some(s),
        rusqlite::types::Value::Integer(n) => Some(n.to_string()),
        rusqlite::types::Value::Real(x) => Some(x.to_string()),
        _ => None,
    }
}

/// v35 candidates (Python `_first_segments_not_marked_with_their_
/// parent`): `(session_id, parent_session_id)` pairs whose
/// `_delegate_from` marker names another session and which prove
/// to be the worker's first segment, not a compression continuation.
fn first_segments_not_marked_with_their_parent(
    tx: &Transaction<'_>,
) -> StoreResult<Vec<(String, String)>> {
    let marker = sql_json_extract("s.model_config", "$._delegate_from");
    let own = sql_json_extract("s.model_config", "$._subagent_id");
    let parent_own = sql_json_extract("p.model_config", "$._subagent_id");
    let sql = format!(
        "SELECT s.id, s.parent_session_id, {marker}, {own}, {parent_own} FROM sessions s LEFT JOIN sessions p ON p.id = s.parent_session_id WHERE s.parent_session_id IS NOT NULL AND COALESCE({marker}, '') NOT IN ('', s.parent_session_id)"
    );
    /// `(id, parent_id, named marker, own subagent id, parent's)`.
    type V35CandidateRow = (
        String,
        String,
        Option<rusqlite::types::Value>,
        Option<rusqlite::types::Value>,
        Option<rusqlite::types::Value>,
    );
    let rows: Vec<V35CandidateRow> = {
        let mut stmt = tx.prepare(&sql)?;
        let mapped = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<rusqlite::types::Value>>(2)?,
                row.get::<_, Option<rusqlite::types::Value>>(3)?,
                row.get::<_, Option<rusqlite::types::Value>>(4)?,
            ))
        })?;
        let mut collected = Vec::new();
        for row in mapped {
            collected.push(row?);
        }
        collected
    };
    let segment_of_sql = format!(
        "WITH RECURSIVE segment(id) AS (SELECT ?1 UNION SELECT p.id FROM segment \
         JOIN sessions c ON c.id = segment.id \
         JOIN sessions p ON p.id = c.parent_session_id \
         WHERE p.end_reason = 'compression'{}) SELECT 1 FROM segment WHERE id = ?2",
        non_continuation_child_sql("c.", "p.id")
    );
    let mut flagged = Vec::new();
    for (id, parent_id, named, subagent, parent_subagent) in rows {
        let named_text = named.and_then(marker_text).unwrap_or_default();
        // Worker-id evidence requires nonempty STRING ids (upstream
        // `all(isinstance(i, str) and i ...)`): numeric ids never
        // count, so two different numbers prove nothing.
        let different_workers = match (
            subagent.as_ref().and_then(string_worker_id),
            parent_subagent.as_ref().and_then(string_worker_id),
        ) {
            (Some(own), Some(parent_own)) => own != parent_own,
            _ => false,
        };
        let names_parent_segment = tx
            .query_row(
                &segment_of_sql,
                rusqlite::params![named_text, parent_id],
                |row| row.get::<_, i64>(0),
            )
            .optional()?
            .is_some();
        if different_workers || names_parent_segment {
            flagged.push((id, parent_id));
        }
    }
    Ok(flagged)
}

/// Repairs-marker state: `(complete, missing_ids)`. The marker
/// VALUE lists the applied repair ids, comma-separated; only the
/// exact complete set (every id in [`REPAIR_STEP_IDS`], no unknown
/// ids) counts as repaired. An absent row, a NULL or empty-string
/// value, a partial subset, or any unknown id is incomplete: the
/// caller re-runs only `missing_ids` (idempotent steps) and
/// re-stamps the complete list in the same transaction. A marker
/// carrying every known id plus an unknown id therefore re-stamps
/// (cleaning the unknown) without re-running any step.
fn schema_repairs_marker_state(tx: &Transaction<'_>) -> StoreResult<(bool, Vec<&'static str>)> {
    let stored: Option<Option<String>> = tx
        .query_row(
            "SELECT value FROM state_meta WHERE key = ?1",
            [SCHEMA_REPAIRS_MARKER_KEY],
            |row| row.get(0),
        )
        .optional()?;
    let value = stored.flatten().unwrap_or_default();
    let listed: Vec<&str> = value
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .collect();
    let missing: Vec<&'static str> = REPAIR_STEP_IDS
        .iter()
        .copied()
        .filter(|id| !listed.contains(id))
        .collect();
    let has_unknown = listed.iter().any(|token| !REPAIR_STEP_IDS.contains(token));
    Ok((missing.is_empty() && !has_unknown, missing))
}

/// Stamp the repairs marker listing every repair id, inside `tx` so
/// it lands or rolls back with the repairs it records.
fn stamp_schema_repairs_marker(tx: &Transaction<'_>) -> StoreResult<()> {
    set_meta_on_tx(tx, SCHEMA_REPAIRS_MARKER_KEY, &REPAIR_STEP_IDS.join(","))
}

/// Older-release `messages_fts` definitions (upstream
/// `FTS_VTABLE_LAYOUTS["messages_fts"]` minus the current entry):
/// external-content over `messages` (single-column), the v11 inline
/// single-column form, and external-content over `messages` with the
/// tool columns. The current entry reads `messages_fts_src`.
const LEGACY_BASE_FTS_LAYOUTS: [&str; 3] = [
    "CREATE VIRTUAL TABLE messages_fts USING fts5(content,content=messages,content_rowid=id)",
    "CREATE VIRTUAL TABLE messages_fts USING fts5(content)",
    "CREATE VIRTUAL TABLE messages_fts USING fts5(content,tool_name,tool_calls,content='messages',content_rowid='id')",
];
/// Older-release `messages_fts_trigram` definitions (upstream
/// registry minus the current entry, which drops `tool_calls`).
const LEGACY_TRIGRAM_FTS_LAYOUTS: [&str; 3] = [
    "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,content=messages,content_rowid=id,tokenize='trigram')",
    "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tokenize='trigram')",
    "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tool_name,tool_calls,content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')",
];

/// `sqlite_master.sql` in the form upstream `_stored_form` compares:
/// whitespace collapsed with none kept around parentheses and commas,
/// and the object name unquoted (an ALTER RENAME round trip stores it
/// quoted without changing the layout).
fn stored_fts_form(sql: &str) -> String {
    let collapsed = sql.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    let mut compact = String::with_capacity(collapsed.len());
    for (index, ch) in chars.iter().enumerate() {
        if *ch == ' ' {
            let tight = matches!(compact.chars().last(), Some('(' | ')' | ','))
                || matches!(chars.get(index + 1), Some('(' | ')' | ','));
            if tight {
                continue;
            }
        }
        compact.push(*ch);
    }
    if let Some(rest) = compact.strip_prefix("CREATE VIRTUAL TABLE \"")
        && let Some(end) = rest.find('"')
    {
        compact = format!("CREATE VIRTUAL TABLE {}{}", &rest[..end], &rest[end + 1..]);
    }
    compact
}

/// Derived FTS indexes the doctor repair checks and rebuilds.
/// Constant names only — never interpolated from database content.
const REPAIRABLE_FTS_TABLES: [&str; 2] = ["messages_fts", "messages_fts_trigram"];

/// WAL size above which the repair checkpoints (50 MiB).
const REPAIR_WAL_CHECKPOINT_MIN_BYTES: u64 = 50 * 1024 * 1024;

/// One derived index's health under the rank-1 integrity check.
enum FtsIndexHealth {
    /// Present and consistent; nothing to do.
    Clean,
    /// Present but inconsistent with its content table; rebuild it.
    Drifted,
    /// Absent, or unusable without its tokenizer; not drift, skip it.
    Skipped,
}

/// Whether a rusqlite failure reports database corruption
/// (`SQLITE_CORRUPT` — what a rank-1 integrity check raises on drift).
fn is_corruption_error(err: &rusqlite::Error) -> bool {
    match err {
        rusqlite::Error::SqliteFailure(ffi, _) => ffi.code == ErrorCode::DatabaseCorrupt,
        _ => {
            let msg = err.to_string().to_lowercase();
            msg.contains("malformed") || msg.contains("database disk image")
        }
    }
}

/// Whether a rusqlite failure is a missing FTS tokenizer (the trigram
/// index on a build without trigram support): environmental, never drift.
fn is_missing_tokenizer_error(err: &rusqlite::Error) -> bool {
    err.to_string().contains("no such tokenizer")
}

/// Run the FTS5 `integrity-check` at rank 1 over `table` (one of
/// [`REPAIRABLE_FTS_TABLES`]), collecting any inconsistency rows.
/// Rank 1 is the deep form: the plain check misses content drift on
/// external-content tables while rank 1 fails on it (probed against
/// SQLite 3.45: drifted rank-1 raises `database disk image is
/// malformed`, plain returns no rows).
fn fts_integrity_rank1(conn: &Connection, table: &str) -> Result<Vec<String>, rusqlite::Error> {
    let mut stmt = conn.prepare(&format!(
        "INSERT INTO {table}({table}, rank) VALUES('integrity-check', 1)"
    ))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

/// Health of one derived index: absent tables and missing-tokenizer
/// failures skip (not drift); a corruption failure or any returned
/// row means drift; anything else propagates to the caller.
fn fts_index_health(conn: &Connection, table: &str) -> StoreResult<FtsIndexHealth> {
    let present: i64 = conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [table],
        |row| row.get(0),
    )?;
    if present == 0 {
        return Ok(FtsIndexHealth::Skipped);
    }
    match fts_integrity_rank1(conn, table) {
        Ok(rows) if rows.is_empty() => Ok(FtsIndexHealth::Clean),
        Ok(_) => Ok(FtsIndexHealth::Drifted),
        Err(err) if is_missing_tokenizer_error(&err) => Ok(FtsIndexHealth::Skipped),
        Err(err) if is_corruption_error(&err) => Ok(FtsIndexHealth::Drifted),
        Err(err) => Err(err.into()),
    }
}

/// Wrap a repair-step SQLite failure with its table and operation:
/// corruption becomes [`StoreError::Corruption`] carrying the path
/// and restore guidance; busy errors pass through untouched so the
/// write retry still recognizes them.
fn classify_repair_error(
    db_path: &Path,
    table: &str,
    operation: &str,
    err: rusqlite::Error,
) -> StoreError {
    if is_busy_error(&err) || !is_corruption_error(&err) {
        return StoreError::Sqlite(err);
    }
    StoreError::Corruption {
        path: db_path.display().to_string(),
        detail: format!("{table} {operation}: {err}"),
    }
}

impl StoreHolder {
    /// Doctor repair (plan 09 D3): check both derived FTS indexes with
    /// the FTS5 rank-1 `integrity-check`, rebuild just the affected
    /// ones in one transaction, recheck, then checkpoint a large WAL.
    /// Returns (rebuilt_any, WAL log frames, WAL checkpointed frames);
    /// frames are (0, 0) when the WAL sits below the 50 MiB
    /// checkpoint threshold.
    ///
    /// Runs on the owned writer under its mutex with lock retry.
    /// Schema healing stays in [`init_schema`]: absent indexes are
    /// not drift. Inconsistency surviving a rebuild, or any
    /// canonical/schema corruption, returns [`StoreError::Corruption`]
    /// with the path and restore guidance — automatic repair never
    /// deletes, replaces, or rewrites canonical state.
    pub fn repair_session_indexes_and_wal(&self) -> StoreResult<(bool, i64, i64)> {
        let rebuilt = self.run_write(WRITE_PATIENCE_S, |conn| {
            let mut affected: Vec<&str> = Vec::new();
            for table in REPAIRABLE_FTS_TABLES {
                match fts_index_health(conn, table)? {
                    FtsIndexHealth::Clean | FtsIndexHealth::Skipped => {}
                    FtsIndexHealth::Drifted => affected.push(table),
                }
            }
            for table in &affected {
                conn.execute(
                    &format!("INSERT INTO {table}({table}) VALUES('rebuild')"),
                    [],
                )
                .map_err(|err| classify_repair_error(&self.path, table, "rebuild", err))?;
            }
            for table in &affected {
                match fts_integrity_rank1(conn, table) {
                    Ok(rows) if rows.is_empty() => {}
                    Ok(rows) => {
                        let detail: Vec<&str> = rows.iter().take(3).map(String::as_str).collect();
                        return Err(StoreError::Corruption {
                            path: self.path.display().to_string(),
                            detail: format!("{table} recheck after rebuild: {}", detail.join("; ")),
                        });
                    }
                    Err(err) => {
                        return Err(classify_repair_error(&self.path, table, "recheck", err));
                    }
                }
            }
            Ok(!affected.is_empty())
        })?;
        // WAL checkpoint after the transaction, only above threshold.
        // PASSIVE never truncates; a partial checkpoint (log frames
        // beyond checkpointed frames) means readers still pin the WAL —
        // the caller reports that as busy from the returned frames.
        let wal_bytes = std::fs::metadata(PathBuf::from(format!("{}-wal", self.path.display())))
            .map(|meta| meta.len())
            .unwrap_or(0);
        if wal_bytes <= REPAIR_WAL_CHECKPOINT_MIN_BYTES {
            return Ok((rebuilt, 0, 0));
        }
        let (log_frames, checkpointed_frames) = self.with_connection(|conn| {
            let (_busy, log, checkpointed): (i64, i64, i64) =
                conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                })?;
            Ok((log, checkpointed))
        })?;
        Ok((rebuilt, log_frames, checkpointed_frames))
    }
}

/// FTS tables on an older release's definition that only the opt-in
/// optimize-storage transition replaces (upstream `fts_layout_drift`):
/// BOTH indexes are checked against the layout registry, absent
/// tables are not drift, and a base index still reading `messages`
/// instead of `messages_fts_src` is not drift either because the
/// open-time realign owns it. Returns the drifting table names.
fn fts_layout_drift_tables(tx: &Transaction<'_>) -> StoreResult<Vec<&'static str>> {
    let rows: Vec<(String, Option<String>)> = {
        let mut stmt = tx.prepare(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' \
             AND name IN ('messages_fts', 'messages_fts_trigram')",
        )?;
        let mapped = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
        })?;
        let mut collected = Vec::new();
        for row in mapped {
            collected.push(row?);
        }
        collected
    };
    let mut drift = Vec::new();
    for (name, sql) in rows {
        let stored = stored_fts_form(sql.as_deref().unwrap_or_default());
        let older = if name == "messages_fts" {
            LEGACY_BASE_FTS_LAYOUTS.contains(&stored.as_str()) || !stored.contains("tool_name")
        } else {
            LEGACY_TRIGRAM_FTS_LAYOUTS.contains(&stored.as_str())
                || stored.to_lowercase().contains("tool_calls")
        };
        if !older {
            continue;
        }
        // Base index realigned on open (external-content over the raw
        // messages table): never opt-in work.
        if name == "messages_fts"
            && stored.contains("tool_name")
            && !stored.contains("messages_fts_src")
        {
            continue;
        }
        drift.push(if name == "messages_fts" {
            "messages_fts"
        } else {
            "messages_fts_trigram"
        });
    }
    Ok(drift)
}

/// Set one `state_meta` key inside `tx` (upsert).
fn set_meta_on_tx(tx: &Transaction<'_>, key: &str, value: &str) -> StoreResult<()> {
    tx.execute(
        "INSERT INTO state_meta (key, value) VALUES (?1, ?2) \
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        rusqlite::params![key, value],
    )?;
    Ok(())
}

/// v29/v30 trigram gate (Python `_migrate_trigram_cron_exclusion`):
/// returns `(complete, rebuild_needed)`. Legacy-inline indexes and
/// trigram tables still projecting `tool_calls` stay opt-in (the
/// `optimize-storage` transition owns them); an absent trigram
/// table is complete as-is — the FTS ensure step owns its creation
/// and rebuilds it there when creation lands (see `init_schema`);
/// a present current one has its triggers/view dropped so the
/// ensure step recreates the source-filtered forms, and the caller
/// rebuilds from the new view (purging historically indexed
/// excluded rows). An uninspectable trigram tokenizer (present
/// table, probe fails) holds the version stamp back
/// (`complete = false`) for the next open.
fn plan_trigram_migration(tx: &Transaction<'_>) -> StoreResult<(bool, bool)> {
    let base_sql: Option<String> = tx
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'",
            [],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()?
        .flatten();
    if base_sql.is_some_and(|sql| !sql.contains("tool_name")) {
        return Ok((true, false));
    }
    let trigram_sql: Option<String> = tx
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' \
             AND name = 'messages_fts_trigram'",
            [],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()?
        .flatten();
    if trigram_sql
        .as_deref()
        .is_some_and(|sql| sql.to_lowercase().contains("tool_calls"))
    {
        return Ok((true, false));
    }
    match tx.prepare("SELECT * FROM messages_fts_trigram LIMIT 0") {
        Ok(_) => {
            for trigger in [
                "messages_fts_trigram_insert",
                "messages_fts_trigram_delete",
                "messages_fts_trigram_update",
            ] {
                tx.execute_batch(&format!("DROP TRIGGER IF EXISTS {trigger};"))
                    .map_err(|e| migration_error("v29/v30", e.to_string()))?;
            }
            tx.execute_batch("DROP VIEW IF EXISTS messages_fts_trigram_src;")
                .map_err(|e| migration_error("v29/v30", e.to_string()))?;
            Ok((true, true))
        }
        Err(err) => {
            let detail = err.to_string().to_lowercase();
            if detail.contains("no such tokenizer: trigram") {
                Ok((false, false))
            } else if detail.contains("no such table") {
                // Absent: complete here (upstream returns the probe
                // result as-is); the ensure step creates the table
                // and rebuilds only when that creation lands, so a
                // missing tokenizer disables the index without a
                // doomed rebuild attempt.
                Ok((true, false))
            } else {
                Err(migration_error("v29/v30", err.to_string()))
            }
        }
    }
}

/// Version-gated data-migration ladder (Python
/// `_run_data_migrations`): each step runs only when the stored
/// version predates it, in Python's order. Returns whether the FTS
/// migrations completed (the stamp gate); sets
/// `trigram_rebuild_needed` when the v29/v30 view replacement must
/// rebuild after the FTS ensure step. Every failure is fail-closed
/// (named [`migration_error`]); busy/lock errors propagate as-is so
/// the open-level jittered retry replays the whole init.
///
/// `repair_ids` distinguishes the two callers: `None` is the genuine
/// version-gated ladder (stored version below current), where every
/// step keeps Python's exact predicate — including the v16 orphan
/// heuristic, whose Python guard IS the heuristic shape itself
/// (upstream `_schema.py` v16: untitled, <=25 messages, a tool row,
/// no child). `Some(missing)` is the already-v35 repair pass, gated
/// per-step on the validated marker value instead of the version:
/// only the missing repairs re-run, and the v16 orphan stamp then
/// additionally requires positive delegation provenance (see the
/// v16 step), because on a current store the heuristic shape alone
/// matches ordinary untitled root chats that merely used a tool.
fn run_data_migrations(
    tx: &Transaction<'_>,
    db_path: &Path,
    current_version: i64,
    fts5_available: bool,
    trigram_rebuild_needed: &mut bool,
    repair_ids: Option<&[&'static str]>,
) -> StoreResult<bool> {
    // One predicate for both modes: the genuine ladder gates on the
    // stored version, the repair pass on the missing marker ids.
    // v29/v30 share one trigram step, so either id runs it.
    let step_runs = |threshold: i64, ids: &[&'static str]| -> bool {
        match repair_ids {
            Some(missing) => ids.iter().any(|id| missing.contains(id)),
            None => current_version < threshold,
        }
    };
    if step_runs(16, &["v16"]) {
        // v16: tag delegate subagent rows so pickers stay clean
        // after parent deletes orphan them. The `json_valid` guard
        // (upstream's v33 lesson) keeps one malformed model_config
        // from failing the whole UPDATE via json_set.
        let delegate_from = sql_json_extract("model_config", "$._delegate_from");
        let branched_from = sql_json_extract("model_config", "$._branched_from");
        let valid_json = "json_valid(COALESCE(model_config, '{}'))";
        tx.execute(
            &format!(
                "UPDATE sessions SET model_config = json_set(COALESCE(model_config, '{{}}'), '$._delegate_from', parent_session_id) WHERE parent_session_id IS NOT NULL AND {delegate_from} IS NULL AND {} AND {valid_json}",
                ephemeral_child_sql()
            ),
            [],
        )
        .map_err(|e| migration_error("v16", e.to_string()))?;
        // Repair pass only (already-v35 store): the heuristic shape
        // above also matches an ordinary untitled root chat that used
        // a tool, so stamping it `__orphaned__` would permanently hide
        // a real chat from pickers. Require positive delegation
        // provenance beyond the shape: the row was created as a
        // subagent (`source`/`created_source`, the v33/v34 evidence)
        // or carries the nonempty-string `_subagent_id` stamp spawn
        // writes beside `_delegate_from` (upstream
        // `agent/subagents/sessions.py`). The genuine pre-v16 ladder
        // keeps Python's heuristic as-is: there the row predates the
        // marker entirely, so the shape is the only evidence there is.
        let orphan_provenance = if repair_ids.is_some() {
            let subagent_id = sql_json_extract("model_config", "$._subagent_id");
            let subagent_id_is_text = "json_type((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), '$._subagent_id') = 'text'";
            format!(
                " AND (source = 'subagent' OR created_source = 'subagent' OR ({subagent_id_is_text} AND COALESCE({subagent_id}, '') != ''))"
            )
        } else {
            String::new()
        };
        tx.execute(
            &format!(
                "UPDATE sessions SET model_config = json_set(COALESCE(model_config, '{{}}'), '$._delegate_from', '__orphaned__') WHERE parent_session_id IS NULL AND {delegate_from} IS NULL AND {branched_from} IS NULL AND title IS NULL AND message_count <= 25 AND EXISTS (SELECT 1 FROM messages m WHERE m.session_id = sessions.id AND m.role = 'tool') AND NOT EXISTS (SELECT 1 FROM sessions ch WHERE ch.parent_session_id = sessions.id) AND {valid_json}{orphan_provenance}"
            ),
            [],
        )
        .map_err(|e| migration_error("v16", e.to_string()))?;
    }
    if step_runs(18, &["v18"]) {
        backfill_gateway_metadata_from_sessions_json(tx, db_path)?;
    }
    if step_runs(20, &["v20"]) {
        tx.execute(SESSION_MODEL_USAGE_V20_SEED_SQL, [])
            .map_err(|e| migration_error("v20", e.to_string()))?;
    }
    if step_runs(22, &["v22"]) {
        migrate_v22_session_model_usage(tx)?;
    }
    if step_runs(23, &["v23"])
        && fts5_available
        && !fts_layout_drift_tables(tx)
            .map_err(|e| migration_error("v23", e.to_string()))?
            .is_empty()
    {
        // v23 is opt-in (no automatic FTS rewrite, as in Python):
        // record that the storage optimization is available when
        // either FTS index still sits on an older layout (upstream
        // `_db_needs_fts_storage_upgrade` = `fts_layout_drift`).
        set_meta_on_tx(tx, "fts_optimize_available", "1")
            .map_err(|e| migration_error("v23", e.to_string()))?;
    }
    if step_runs(25, &["v25"]) {
        dedupe_legacy_system_prompts(tx)?;
    }
    let mut fts_migrations_complete = true;
    if step_runs(30, &["v29", "v30"]) && fts5_available {
        // v29 cron exclusion + v30 subagent exclusion (one view
        // replacement rebuilds for both, as in Python).
        let (complete, rebuild) = plan_trigram_migration(tx)?;
        fts_migrations_complete = complete;
        *trigram_rebuild_needed = rebuild;
    }
    if step_runs(33, &["v33"]) {
        // v33: re-tag delegate subagent rows whose reservation-time
        // row lost `_delegate_from` (see Python ladder comment).
        let delegate_from = sql_json_extract("model_config", "$._delegate_from");
        tx.execute(
            &format!(
                "UPDATE sessions SET model_config = json_set(COALESCE(model_config, '{{}}'), '$._delegate_from', parent_session_id) WHERE source = 'subagent' AND parent_session_id IS NOT NULL AND json_valid(COALESCE(model_config, '{{}}')) AND {delegate_from} IS NULL AND NOT EXISTS (SELECT 1 FROM sessions p WHERE p.id = sessions.parent_session_id AND p.source = 'subagent' AND p.end_reason = 'compression')"
            ),
            [],
        )
        .map_err(|e| migration_error("v33", e.to_string()))?;
    }
    if step_runs(34, &["v34"]) {
        // v34: adopt markerless subagent rows a user asked to hand
        // off (`_chat_adopted`), excluding compression-closed rows
        // with a continuation (see Python ladder comment).
        let delegate_from = sql_json_extract("model_config", "$._delegate_from");
        let chat_adopted = sql_json_extract("model_config", "$._chat_adopted");
        tx.execute(
            &format!(
                "UPDATE sessions SET model_config = json_set(COALESCE(model_config, '{{}}'), '$._chat_adopted', json('true')) WHERE handoff_state IN ('pending', 'running', 'completed', 'failed') AND created_source = 'subagent' AND NOT (COALESCE(end_reason, '') = 'compression' AND EXISTS (SELECT 1 FROM sessions c WHERE c.parent_session_id = sessions.id{})) AND json_valid(COALESCE(model_config, '{{}}')) AND COALESCE({delegate_from}, '') = '' AND {chat_adopted} IS NULL",
                non_continuation_child_sql("c.", "sessions.id")
            ),
            [],
        )
        .map_err(|e| migration_error("v34", e.to_string()))?;
    }
    if step_runs(35, &["v35"]) {
        // v35: re-bind a continued subagent's `_delegate_from` to
        // the row's own parent (see Python ladder + helper docs).
        for (session_id, parent_id) in first_segments_not_marked_with_their_parent(tx)? {
            tx.execute(
                "UPDATE sessions SET model_config = json_set(model_config, '$._delegate_from', ?1) \
                 WHERE id = ?2",
                rusqlite::params![parent_id, session_id],
            )
            .map_err(|e| migration_error("v35", e.to_string()))?;
        }
    }
    Ok(fts_migrations_complete)
}

/// Bounded `message_uid` backfill (Python
/// `_advance_message_uid_backfill`): mint uids onto pre-column rows
/// in rowid chunks of 2000 under a ~1 s budget after the first
/// chunk, persisting the cursor so later opens converge. Keyed on
/// `rowid`, not `id` (legacy TEXT-id stores). No-op once the
/// `message_uid_backfill` done marker exists (fresh stores stamp
/// it at creation).
fn advance_message_uid_backfill(tx: &Transaction<'_>) -> StoreResult<()> {
    let done: Option<String> = tx
        .query_row(
            "SELECT value FROM state_meta WHERE key = 'message_uid_backfill'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    if done.is_some() {
        return Ok(());
    }
    let cursor_value: Option<String> = tx
        .query_row(
            "SELECT value FROM state_meta WHERE key = 'message_uid_backfill_id'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let mut done_through: i64 = cursor_value.and_then(|v| v.parse().ok()).unwrap_or(0);
    let high: i64 = tx
        .query_row("SELECT MAX(rowid) FROM messages", [], |row| {
            row.get::<_, Option<i64>>(0)
        })?
        .unwrap_or(0);
    let started = Instant::now();
    let mut first_chunk = true;
    while done_through < high {
        let upper = done_through + 2000;
        tx.execute(
            "UPDATE messages SET message_uid = lower(hex(randomblob(16))) \
             WHERE rowid > ?1 AND rowid <= ?2 AND message_uid IS NULL",
            rusqlite::params![done_through, upper],
        )
        .map_err(|e| migration_error("message_uid backfill", e.to_string()))?;
        done_through = upper;
        if done_through < high && !first_chunk && started.elapsed().as_secs_f64() >= 1.0 {
            set_meta_on_tx(tx, "message_uid_backfill_id", &done_through.to_string())
                .map_err(|e| migration_error("message_uid backfill", e.to_string()))?;
            return Ok(());
        }
        first_chunk = false;
    }
    set_meta_on_tx(tx, "message_uid_backfill", "1")
        .map_err(|e| migration_error("message_uid backfill", e.to_string()))?;
    tx.execute(
        "DELETE FROM state_meta WHERE key = 'message_uid_backfill_id'",
        [],
    )
    .map_err(|e| migration_error("message_uid backfill", e.to_string()))?;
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
    fn fork_session_and_parent_are_undone_apart() {
        use crate::{MessageRepo as _, SessionRepo as _};

        let dir = tempfile::TempDir::new().expect("tempdir");
        let holder = StoreHolder::open_own_db(&dir.path().join("state.db")).expect("open");
        let (parent, child) = (SessionId::new("parent"), SessionId::new("child"));
        holder
            .ensure_session(&hermes_contracts::EnsureSessionRequest {
                session_id: parent.clone(),
                source: "telegram".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        let message = |role: &str, text: &str| hermes_contracts::MessageRecord {
            role: role.to_owned(),
            content: Some(text.to_owned()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 1.0,
            message_uid: None,
        };
        holder
            .append_messages(&hermes_contracts::AppendMessagesRequest {
                session_id: parent.clone(),
                messages: vec![
                    message("user", "one"),
                    message("assistant", "1"),
                    message("user", "two"),
                    message("assistant", "2"),
                ],
            })
            .expect("append");
        holder
            .fork_session(&parent, &child, Some("Branch"), None)
            .expect("fork");
        let texts = |sid: &SessionId| -> Vec<String> {
            holder
                .load_messages(sid)
                .expect("load")
                .into_iter()
                .filter_map(|row| row.content)
                .collect()
        };
        let last_user_row = |sid: &SessionId| -> i64 {
            holder
                .with_connection(|conn| {
                    Ok(conn.query_row(
                        "SELECT MAX(id) FROM messages \
                         WHERE session_id = ?1 AND role = 'user' AND active = 1",
                        [sid.as_str()],
                        |row| row.get(0),
                    )?)
                })
                .expect("row id")
        };
        assert_eq!(texts(&child), ["one", "1", "two", "2"]);

        // A row of one session can never be the target of the other's undo.
        for (sid, foreign) in [(&child, &parent), (&parent, &child)] {
            let refused = holder.undo_to_message(sid, last_user_row(foreign));
            assert!(
                matches!(
                    refused,
                    Err(StoreError::Contracts(ContractsError::InvalidInput(_)))
                ),
                "{refused:?}"
            );
        }
        assert_eq!(texts(&child).len(), 4);
        assert_eq!(texts(&parent).len(), 4);

        let removed = holder.undo_to_message(&child, last_user_row(&child));
        assert_eq!(removed.expect("undo"), 2);
        assert_eq!(texts(&child), ["one", "1"]);
        assert_eq!(texts(&parent), ["one", "1", "two", "2"]);
    }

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

    #[test]
    fn sha256_hex_matches_python_vectors() {
        // Expected digests are Python hashlib.sha256 hexdigests.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1000]),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
    }

    #[test]
    fn old_version_store_upgrades_with_backfills_applied() {
        // Seed a current-layout store, downgrade its version stamp,
        // plant pre-migration rows, and prove the reopen applies the
        // ladder (v16 delegate tag, v20 usage seed, v25 prompt
        // dedupe, message_uid backfill) before stamping v35.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE schema_version SET version = 15;\
             INSERT INTO sessions (id, source, started_at, model, input_tokens, system_prompt) \
             VALUES ('parent-1', 'cli', 100.0, 'm1', 10, 'PERSONA-TEXT');\
             INSERT INTO sessions (id, source, started_at, parent_session_id) \
             VALUES ('child-1', 'subagent', 101.0, 'parent-1');\
             INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES ('parent-1', 'user', 'hello', 100.5);\
             UPDATE messages SET message_uid = NULL;\
             DELETE FROM state_meta WHERE key = 'message_uid_backfill';",
        )
        .expect("seed pre-migration rows");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("upgraded holder");
        assert_eq!(holder.schema_version().expect("version"), SCHEMA_VERSION);
        holder
            .with_connection(|conn| {
                let child_config: Option<String> = conn.query_row(
                    "SELECT model_config FROM sessions WHERE id = 'child-1'",
                    [],
                    |row| row.get(0),
                )?;
                let config: serde_json::Value =
                    serde_json::from_str(child_config.as_deref().expect("child config"))
                        .expect("child config parses");
                assert_eq!(config["_delegate_from"], "parent-1", "v16 tag");

                let usage_rows: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM session_model_usage \
                     WHERE session_id = 'parent-1' AND task = '' AND input_tokens = 10",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(usage_rows, 1, "v20 usage seed");

                let (prompt, hash): (Option<String>, Option<String>) = conn.query_row(
                    "SELECT system_prompt, system_prompt_hash FROM sessions \
                     WHERE id = 'parent-1'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                assert_eq!(prompt, None, "v25 clears inline prompt");
                assert_eq!(
                    hash.as_deref(),
                    Some(sha256_hex(b"PERSONA-TEXT").as_str()),
                    "v25 stores sha256 hash"
                );
                let stored_prompt: String = conn.query_row(
                    "SELECT prompt FROM system_prompts WHERE hash = ?1",
                    rusqlite::params![hash],
                    |row| row.get(0),
                )?;
                assert_eq!(stored_prompt, "PERSONA-TEXT");

                let uid: Option<String> = conn.query_row(
                    "SELECT message_uid FROM messages WHERE session_id = 'parent-1'",
                    [],
                    |row| row.get(0),
                )?;
                assert!(uid.is_some_and(|u| !u.is_empty()), "message_uid backfilled");
                Ok(())
            })
            .expect("upgrade assertions");
    }

    #[test]
    fn refused_migration_step_leaves_version_unchanged() {
        // A present-but-unparseable sessions.json makes the v18
        // backfill fail closed: open refuses naming v18 and the
        // stored version stays at 17 (never stamped past it).
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute("UPDATE schema_version SET version = 17", [])
            .expect("downgrade stamp");
        drop(raw);
        std::fs::create_dir_all(dir.path().join("sessions")).expect("sessions dir");
        std::fs::write(
            dir.path().join("sessions").join("sessions.json"),
            "{not json",
        )
        .expect("malformed sessions.json");

        let err = StoreHolder::open_own_db(&path)
            .err()
            .expect("v18 refusal must fail the open");
        assert!(err.to_string().contains("v18"), "error names v18: {err}");
        assert!(
            err.to_string().contains("prior version"),
            "error names the refusal: {err}"
        );

        let raw = Connection::open(&path).expect("raw conn after refusal");
        let version: i64 = raw
            .query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
                row.get(0)
            })
            .expect("version row");
        assert_eq!(version, 17, "refused step leaves version unchanged");
    }

    /// `_delegate_from` marker value on one session (`None` when the
    /// session row or the marker is absent).
    fn delegate_from_value(conn: &Connection, id: &str) -> Option<String> {
        let config: Option<String> = conn
            .query_row(
                "SELECT model_config FROM sessions WHERE id = ?1",
                [id],
                |row| row.get(0),
            )
            .expect("session config row");
        let config = config?;
        let value: serde_json::Value = serde_json::from_str(&config).expect("config parses");
        value["_delegate_from"].as_str().map(str::to_owned)
    }

    /// Read one `state_meta` value (or `None` when absent).
    fn read_meta(conn: &Connection, key: &str) -> Option<String> {
        conn.query_row(
            "SELECT value FROM state_meta WHERE key = ?1",
            [key],
            |row| row.get::<_, String>(0),
        )
        .optional()
        .expect("meta query")
    }

    #[test]
    fn already_stamped_v35_store_runs_restored_backfills_once() {
        // A store stamped v35 by an older build has the version but
        // none of the restored backfills and no repairs marker.
        // First open under this build must run the ladder as a repair
        // pass and stamp the marker; the second open must skip it.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "DELETE FROM state_meta WHERE key = 'schema_repairs_applied';\
             INSERT INTO sessions (id, source, started_at, model, input_tokens, system_prompt) \
             VALUES ('repair-parent', 'cli', 100.0, 'm1', 10, 'PERSONA-TEXT');\
             INSERT INTO sessions (id, source, started_at, parent_session_id) \
             VALUES ('repair-child', 'subagent', 101.0, 'repair-parent');\
             INSERT INTO sessions (id, source, started_at) \
             VALUES ('repair-gateway', 'gateway', 102.0);",
        )
        .expect("seed pre-repair rows");
        drop(raw);
        std::fs::create_dir_all(dir.path().join("sessions")).expect("sessions dir");
        std::fs::write(
            dir.path().join("sessions").join("sessions.json"),
            "{\"agent:main:telegram:dm:999\": {\"session_id\": \"repair-gateway\", \
             \"session_key\": \"\", \"expiry_finalized\": 0, \"memory_flushed\": \"\"}}",
        )
        .expect("sessions.json");

        let holder = StoreHolder::open_own_db(&path).expect("repair open");
        assert_eq!(holder.schema_version().expect("version"), SCHEMA_VERSION);
        holder
            .with_connection(|conn| {
                let child_config: Option<String> = conn.query_row(
                    "SELECT model_config FROM sessions WHERE id = 'repair-child'",
                    [],
                    |row| row.get(0),
                )?;
                let config: serde_json::Value =
                    serde_json::from_str(child_config.as_deref().expect("child config"))
                        .expect("child config parses");
                assert_eq!(config["_delegate_from"], "repair-parent", "v16/v33 tag");

                let usage_rows: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM session_model_usage \
                     WHERE session_id = 'repair-parent' AND task = '' AND input_tokens = 10",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(usage_rows, 1, "v20 usage seed");

                let prompt: Option<String> = conn.query_row(
                    "SELECT system_prompt FROM sessions WHERE id = 'repair-parent'",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(prompt, None, "v25 clears inline prompt");

                // v18: empty session_key fell back to the mapping key;
                // numeric 0 / empty-string flags did not finalize.
                let (session_key, expiry): (Option<String>, Option<i64>) = conn.query_row(
                    "SELECT session_key, expiry_finalized FROM sessions \
                     WHERE id = 'repair-gateway'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                assert_eq!(
                    session_key.as_deref(),
                    Some("agent:main:telegram:dm:999"),
                    "v18 empty session_key falls back to mapping key"
                );
                assert_ne!(expiry, Some(1), "v18 0/empty flags stay unfinalized");

                let marker =
                    read_meta(conn, "schema_repairs_applied").expect("repair marker stamped");
                assert!(marker.contains("v16") && marker.contains("v18"), "{marker}");
                assert!(marker.contains("v35"), "{marker}");
                Ok(())
            })
            .expect("repair assertions");
        drop(holder);

        // Marker prevents re-run: nulling the backfilled key is not
        // refilled from sessions.json on the next open.
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute(
            "UPDATE sessions SET session_key = NULL WHERE id = 'repair-gateway'",
            [],
        )
        .expect("null backfilled key");
        drop(raw);
        let holder = StoreHolder::open_own_db(&path).expect("second open");
        holder
            .with_connection(|conn| {
                let session_key: Option<String> = conn.query_row(
                    "SELECT session_key FROM sessions WHERE id = 'repair-gateway'",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(session_key, None, "marker skips the repair pass");
                Ok(())
            })
            .expect("second open assertions");
    }

    /// The complete repairs-marker value this build stamps.
    const FULL_REPAIRS_MARKER: &str = "v16,v18,v20,v22,v23,v25,v29,v30,v33,v34,v35";

    #[test]
    fn v35_repair_pass_never_orphan_stamps_an_ordinary_root_chat() {
        // An already-v35, markerless store holding an ordinary
        // untitled root chat with a tool message (the v16 heuristic
        // shape, no delegation provenance): the repair pass must NOT
        // stamp `__orphaned__` on it. A genuine orphan candidate —
        // same shape, but `source='subagent'` with the `_subagent_id`
        // stamp spawn writes — still gets repaired.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "DELETE FROM state_meta WHERE key = 'schema_repairs_applied';\
             INSERT INTO sessions (id, source, started_at) \
             VALUES ('ordinary-root', 'cli', 100.0);\
             INSERT INTO sessions (id, source, started_at, model_config) \
             VALUES ('genuine-orphan', 'subagent', 101.0, '{\"_subagent_id\": \"worker-9\"}');\
             INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES ('ordinary-root', 'tool', 'tool output', 100.5);\
             INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES ('genuine-orphan', 'tool', 'tool output', 101.5);",
        )
        .expect("seed v35 repair candidates");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("repair open");
        holder
            .with_connection(|conn| {
                assert_eq!(
                    delegate_from_value(conn, "ordinary-root"),
                    None,
                    "ordinary root chat keeps no orphan stamp"
                );
                assert_eq!(
                    delegate_from_value(conn, "genuine-orphan").as_deref(),
                    Some("__orphaned__"),
                    "genuine delegation provenance still repaired"
                );
                assert_eq!(
                    read_meta(conn, "schema_repairs_applied").as_deref(),
                    Some(FULL_REPAIRS_MARKER),
                    "complete marker stamped with the repair pass"
                );
                Ok(())
            })
            .expect("repair-pass assertions");
    }

    #[test]
    fn pre_v16_ladder_still_uses_the_python_orphan_heuristic() {
        // Fresh-migration behavior is unchanged: a genuine pre-v16
        // store's untitled, tool-using, childless root row still
        // takes the `__orphaned__` stamp (Python's guard is the
        // heuristic itself); only the already-current repair pass
        // demands positive provenance.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE schema_version SET version = 15;\
             INSERT INTO sessions (id, source, started_at) \
             VALUES ('legacy-root', 'cli', 100.0);\
             INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES ('legacy-root', 'tool', 'tool output', 100.5);",
        )
        .expect("seed pre-v16 rows");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("ladder open");
        holder
            .with_connection(|conn| {
                assert_eq!(
                    delegate_from_value(conn, "legacy-root").as_deref(),
                    Some("__orphaned__"),
                    "ladder heuristic unchanged for pre-v16 stores"
                );
                Ok(())
            })
            .expect("ladder assertions");
    }

    #[test]
    fn empty_marker_value_reruns_repairs_and_restamps_the_full_list() {
        // An empty-string marker is treated as absent: the missing
        // repairs run and the complete list is stamped over it.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE state_meta SET value = '' WHERE key = 'schema_repairs_applied';\
             INSERT INTO sessions (id, source, started_at, model, input_tokens) \
             VALUES ('empty-marker-parent', 'cli', 100.0, 'm1', 10);\
             INSERT INTO sessions (id, source, started_at, parent_session_id) \
             VALUES ('empty-marker-child', 'subagent', 101.0, 'empty-marker-parent');",
        )
        .expect("seed empty-marker rows");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("repair open");
        holder
            .with_connection(|conn| {
                assert_eq!(
                    delegate_from_value(conn, "empty-marker-child").as_deref(),
                    Some("empty-marker-parent"),
                    "v16 repair reran past the empty marker"
                );
                let usage_rows: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM session_model_usage \
                     WHERE session_id = 'empty-marker-parent' AND task = '' AND input_tokens = 10",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(usage_rows, 1, "v20 repair reran");
                assert_eq!(
                    read_meta(conn, "schema_repairs_applied").as_deref(),
                    Some(FULL_REPAIRS_MARKER),
                    "full list restamped over the empty value"
                );
                Ok(())
            })
            .expect("empty-marker assertions");
    }

    #[test]
    fn unknown_marker_value_reruns_and_restamps_the_full_list() {
        // A marker carrying only unknown ids does not skip the pass:
        // every known repair is missing, so all rerun and the
        // complete known list replaces the unknown value.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE state_meta SET value = 'bogus-repair' WHERE key = 'schema_repairs_applied';\
             INSERT INTO sessions (id, source, started_at, model, input_tokens) \
             VALUES ('unknown-marker-parent', 'cli', 100.0, 'm1', 10);",
        )
        .expect("seed unknown-marker rows");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("repair open");
        holder
            .with_connection(|conn| {
                let usage_rows: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM session_model_usage \
                     WHERE session_id = 'unknown-marker-parent' AND task = '' AND input_tokens = 10",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(usage_rows, 1, "v20 repair reran past the unknown marker");
                assert_eq!(
                    read_meta(conn, "schema_repairs_applied").as_deref(),
                    Some(FULL_REPAIRS_MARKER),
                    "unknown value replaced by the complete list"
                );
                Ok(())
            })
            .expect("unknown-marker assertions");
    }

    #[test]
    fn partial_marker_completes_only_the_missing_repairs() {
        // Marker lists only v16: v16 itself must NOT rerun (its
        // parentful cli child stays untagged — v33 cannot tag it
        // either, requiring `source='subagent'`), while the missing
        // v20 seed does run; the marker is then completed.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE state_meta SET value = 'v16' WHERE key = 'schema_repairs_applied';\
             INSERT INTO sessions (id, source, started_at, model, input_tokens) \
             VALUES ('partial-parent', 'cli', 100.0, 'm1', 10);\
             INSERT INTO sessions (id, source, started_at, parent_session_id) \
             VALUES ('partial-child', 'cli', 101.0, 'partial-parent');",
        )
        .expect("seed partial-marker rows");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("repair open");
        holder
            .with_connection(|conn| {
                assert_eq!(
                    delegate_from_value(conn, "partial-child"),
                    None,
                    "listed v16 repair does not rerun"
                );
                let usage_rows: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM session_model_usage \
                     WHERE session_id = 'partial-parent' AND task = '' AND input_tokens = 10",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(usage_rows, 1, "missing v20 repair completes");
                assert_eq!(
                    read_meta(conn, "schema_repairs_applied").as_deref(),
                    Some(FULL_REPAIRS_MARKER),
                    "marker completed to the full list"
                );
                Ok(())
            })
            .expect("partial-marker assertions");
    }

    #[test]
    fn v18_predicates_match_python_truthiness_and_key_fallback() {
        // Python: `entry.get("expiry_finalized") or entry.get(
        // "memory_flushed")` — numeric 0, "", false and null are
        // false; `entry.get("session_key") or key` — empty falls
        // back to the mapping key.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE schema_version SET version = 17;\
             INSERT INTO sessions (id, source, started_at) VALUES ('s-zero', 'gateway', 1.0);\
             INSERT INTO sessions (id, source, started_at) VALUES ('s-empty', 'gateway', 1.0);\
             INSERT INTO sessions (id, source, started_at) VALUES ('s-false', 'gateway', 1.0);\
             INSERT INTO sessions (id, source, started_at) VALUES ('s-true', 'gateway', 1.0);\
             INSERT INTO sessions (id, source, started_at) VALUES ('s-num', 'gateway', 1.0);\
             INSERT INTO sessions (id, source, started_at) VALUES ('777', 'gateway', 1.0);",
        )
        .expect("seed v17 rows");
        drop(raw);
        std::fs::create_dir_all(dir.path().join("sessions")).expect("sessions dir");
        std::fs::write(
            dir.path().join("sessions").join("sessions.json"),
            "{\"key-zero\": {\"session_id\": \"s-zero\", \"session_key\": \"\", \
             \"expiry_finalized\": 0},\
             \"key-empty\": {\"session_id\": \"s-empty\", \"session_key\": \"explicit-1\", \
             \"expiry_finalized\": \"\"},\
             \"key-false\": {\"session_id\": \"s-false\", \"expiry_finalized\": false, \
             \"memory_flushed\": false},\
             \"key-true\": {\"session_id\": \"s-true\", \"expiry_finalized\": true},\
             \"key-num\": {\"session_id\": \"s-num\", \"session_key\": 123, \
             \"expiry_finalized\": 1},\
             \"key-777\": {\"session_id\": 777, \"expiry_finalized\": true}}",
        )
        .expect("sessions.json");

        let holder = StoreHolder::open_own_db(&path).expect("v18 ladder open");
        holder
            .with_connection(|conn| {
                let row = |id: &str| -> (Option<String>, Option<i64>) {
                    conn.query_row(
                        "SELECT session_key, expiry_finalized FROM sessions WHERE id = ?1",
                        [id],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .expect("session row")
                };
                assert_eq!(row("s-zero"), (Some("key-zero".into()), Some(0)));
                assert_eq!(row("s-empty"), (Some("explicit-1".into()), Some(0)));
                assert_eq!(row("s-false"), (Some("key-false".into()), Some(0)));
                assert_eq!(row("s-true"), (Some("key-true".into()), Some(1)));
                assert_eq!(row("s-num"), (Some("123".into()), Some(1)));
                assert_eq!(row("777"), (Some("key-777".into()), Some(1)));
                Ok(())
            })
            .expect("v18 assertions");
    }

    /// Seed a v22 store whose two FTS vtables carry the given DDL.
    fn v23_seeded_store(base_ddl: &str, trigram_ddl: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(&format!(
            "UPDATE schema_version SET version = 22;\
             DELETE FROM state_meta WHERE key IN \
                 ('fts_optimize_available', 'schema_repairs_applied');\
             DROP TABLE IF EXISTS messages_fts;\
             DROP TABLE IF EXISTS messages_fts_trigram;\
             {base_ddl};\
             {trigram_ddl};"
        ))
        .expect("seed v23 layouts");
        drop(raw);
        (dir, path)
    }

    #[test]
    fn v23_checks_both_index_layouts_and_the_realign_exclusion() {
        const BASE_CURRENT: &str = "CREATE VIRTUAL TABLE messages_fts USING fts5(content,tool_name,tool_calls,content='messages_fts_src',content_rowid='id')";
        const BASE_LEGACY_INLINE: &str = "CREATE VIRTUAL TABLE messages_fts USING fts5(content)";
        const BASE_OVER_MESSAGES: &str = "CREATE VIRTUAL TABLE messages_fts USING fts5(content,tool_name,tool_calls,content='messages',content_rowid='id')";
        const TRIGRAM_CURRENT: &str = "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tool_name,content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')";
        const TRIGRAM_LEGACY_TOOL_CALLS: &str = "CREATE VIRTUAL TABLE messages_fts_trigram USING fts5(content,tool_name,tool_calls,content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')";

        let optimize_flag = |path: &Path| -> Option<String> {
            let holder = StoreHolder::open_own_db(path).expect("v23 ladder open");
            assert_eq!(holder.schema_version().expect("version"), SCHEMA_VERSION);
            holder
                .with_connection(|conn| Ok(read_meta(conn, "fts_optimize_available")))
                .expect("read flag")
        };

        // Trigram-only legacy layout: base is current, so a
        // base-table substring check would miss the drift.
        let (_dir, path) = v23_seeded_store(BASE_CURRENT, TRIGRAM_LEGACY_TOOL_CALLS);
        assert_eq!(optimize_flag(&path).as_deref(), Some("1"), "trigram drift");

        // Base-only legacy inline layout.
        let (_dir, path) = v23_seeded_store(BASE_LEGACY_INLINE, TRIGRAM_CURRENT);
        assert_eq!(optimize_flag(&path).as_deref(), Some("1"), "base drift");

        // Base over the raw messages table is realigned on open, not
        // opt-in work: no flag despite the missing src view pointer.
        let (_dir, path) = v23_seeded_store(BASE_OVER_MESSAGES, TRIGRAM_CURRENT);
        assert_eq!(optimize_flag(&path), None, "realigned base is not drift");

        // Both current: no flag.
        let (_dir, path) = v23_seeded_store(BASE_CURRENT, TRIGRAM_CURRENT);
        assert_eq!(optimize_flag(&path), None, "current layouts");
    }

    #[test]
    fn v35_worker_evidence_requires_nonempty_string_ids() {
        // Upstream: different worker ids count only when both are
        // nonempty strings. Numeric ids (111 vs 222) prove nothing;
        // different strings rebind; a missing parent id proves
        // nothing.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute("UPDATE schema_version SET version = 34", [])
            .expect("downgrade stamp");
        let seed = |id: &str, parent: Option<&str>, config: &str| {
            raw.execute(
                "INSERT INTO sessions (id, source, started_at, parent_session_id, model_config) \
                 VALUES (?1, 'subagent', 1.0, ?2, ?3)",
                rusqlite::params![id, parent, config],
            )
            .expect("seed session");
        };
        seed("parent-numeric", None, "{\"_subagent_id\": 111}");
        seed(
            "child-numeric",
            Some("parent-numeric"),
            "{\"_delegate_from\": \"someone-else\", \"_subagent_id\": 222}",
        );
        seed("parent-string", None, "{\"_subagent_id\": \"worker-a\"}");
        seed(
            "child-string",
            Some("parent-string"),
            "{\"_delegate_from\": \"someone-else\", \"_subagent_id\": \"worker-b\"}",
        );
        seed("parent-bare", None, "{}");
        seed(
            "child-bare",
            Some("parent-bare"),
            "{\"_delegate_from\": \"someone-else\", \"_subagent_id\": \"worker-c\"}",
        );
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("v35 ladder open");
        holder
            .with_connection(|conn| {
                let marker = |id: &str| -> String {
                    let config: String = conn
                        .query_row(
                            "SELECT model_config FROM sessions WHERE id = ?1",
                            [id],
                            |row| row.get(0),
                        )
                        .expect("config row");
                    let value: serde_json::Value =
                        serde_json::from_str(&config).expect("config parses");
                    value["_delegate_from"]
                        .as_str()
                        .expect("marker is a string")
                        .to_owned()
                };
                assert_eq!(marker("child-numeric"), "someone-else", "numeric ids");
                assert_eq!(marker("child-string"), "parent-string", "string ids");
                assert_eq!(marker("child-bare"), "someone-else", "missing parent id");
                Ok(())
            })
            .expect("v35 assertions");
    }

    #[test]
    fn v29_v30_absent_trigram_is_created_and_rebuilt_on_open() {
        // Absent trigram (no table/triggers/view) at v29: the ladder
        // reports complete without a rebuild; the ensure step creates
        // the index and rebuilds it because its triggers were missing.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "UPDATE schema_version SET version = 29;\
             INSERT INTO sessions (id, source, started_at) \
             VALUES ('tri-sess', 'cli', 1.0);\
             INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES ('tri-sess', 'user', 'hello trigram world', 1.0);\
             DROP TRIGGER messages_fts_trigram_insert;\
             DROP TRIGGER messages_fts_trigram_delete;\
             DROP TRIGGER messages_fts_trigram_update;\
             DROP VIEW messages_fts_trigram_src;\
             DROP TABLE messages_fts_trigram;",
        )
        .expect("seed absent trigram");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("v29 ladder open");
        assert_eq!(holder.schema_version().expect("version"), SCHEMA_VERSION);
        holder
            .with_connection(|conn| {
                let hits: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM messages_fts_trigram \
                     WHERE messages_fts_trigram MATCH 'trigram'",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(hits, 1, "historical row rebuilt into trigram");
                Ok(())
            })
            .expect("trigram assertions");
    }

    #[test]
    fn doctor_rebuilds_fts_without_changing_messages() {
        // D3 RED: one message row, its FTS entries deleted behind the
        // triggers' back in valid SQLite. Repair must rebuild the
        // derived indexes (search works again) without touching the
        // message row. `repair_session_indexes_and_wal` is new.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        {
            let _holder = StoreHolder::open_own_db(&path).expect("fresh holder");
        }
        let raw = Connection::open(&path).expect("raw conn");
        raw.execute_batch(
            "INSERT INTO sessions (id, source, started_at) VALUES ('fts-sess', 'cli', 1.0);\
             INSERT INTO messages (session_id, role, content, timestamp) \
             VALUES ('fts-sess', 'user', 'needle-in-base-index', 1.0);",
        )
        .expect("seed message");
        let row_id: i64 = raw
            .query_row("SELECT id FROM messages", [], |row| row.get(0))
            .expect("row id");
        let trigram_present: bool = raw
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' \
                 AND name = 'messages_fts_trigram'",
                [],
                |row| {
                    let count: i64 = row.get(0)?;
                    Ok(count > 0)
                },
            )
            .expect("trigram probe");
        raw.execute("DELETE FROM messages_fts WHERE rowid = ?1", [row_id])
            .expect("drop base entry");
        if trigram_present {
            raw.execute(
                "DELETE FROM messages_fts_trigram WHERE rowid = ?1",
                [row_id],
            )
            .expect("drop trigram entry");
        }
        let hits: i64 = raw
            .query_row(
                "SELECT COUNT(*) FROM messages_fts WHERE messages_fts MATCH 'needle'",
                [],
                |row| row.get(0),
            )
            .expect("pre count");
        assert_eq!(hits, 0, "sabotage must remove the index entry");
        drop(raw);

        let holder = StoreHolder::open_own_db(&path).expect("reopen");
        let (rebuilt, log_frames, ckpt_frames) =
            holder.repair_session_indexes_and_wal().expect("repair");
        assert!(rebuilt, "drifted indexes must rebuild");
        assert_eq!(
            (log_frames, ckpt_frames),
            (0, 0),
            "small WAL skips the checkpoint"
        );
        holder
            .with_connection(|conn| {
                let hits: i64 = conn.query_row(
                    "SELECT COUNT(*) FROM messages_fts WHERE messages_fts MATCH 'needle'",
                    [],
                    |row| row.get(0),
                )?;
                assert_eq!(hits, 1, "base search works after repair");
                if trigram_present {
                    let hits: i64 = conn.query_row(
                        "SELECT COUNT(*) FROM messages_fts_trigram \
                         WHERE messages_fts_trigram MATCH 'needle'",
                        [],
                        |row| row.get(0),
                    )?;
                    assert_eq!(hits, 1, "trigram search works after repair");
                }
                let (count, content): (i64, String) =
                    conn.query_row("SELECT COUNT(*), MAX(content) FROM messages", [], |row| {
                        Ok((row.get(0)?, row.get(1)?))
                    })?;
                assert_eq!((count, content.as_str()), (1, "needle-in-base-index"));
                Ok(())
            })
            .expect("post assertions");
        let (rebuilt, _, _) = holder.repair_session_indexes_and_wal().expect("repeat");
        assert!(!rebuilt, "healthy indexes must not rebuild");
    }

    #[test]
    fn doctor_repair_retries_through_writer_busy() {
        // D3 RED: a sibling connection holds BEGIN IMMEDIATE past the
        // 1s SQLite busy_timeout; the repair's lock retry must ride
        // through instead of failing. (A full WriteBusy would burn the
        // 20s patience; retry-success proves the busy path fast.)
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("state.db");
        let holder = StoreHolder::open_own_db(&path).expect("holder");
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let blocker_path = path.clone();
        let blocker_barrier = barrier.clone();
        let blocker = std::thread::spawn(move || {
            let raw = Connection::open(&blocker_path).expect("raw conn");
            raw.execute_batch("BEGIN IMMEDIATE")
                .expect("take write lock");
            blocker_barrier.wait();
            std::thread::sleep(Duration::from_secs(2));
            raw.execute_batch("ROLLBACK").expect("release");
        });
        barrier.wait();
        let (rebuilt, _, _) = holder
            .repair_session_indexes_and_wal()
            .expect("repair rides through busy");
        assert!(!rebuilt, "fresh db has no drift");
        blocker.join().expect("blocker done");
    }

    /// Stored `display_metadata` text (or NULL) for one message row.
    fn reaction_meta_text(holder: &StoreHolder, row_id: i64) -> Option<String> {
        holder
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT display_metadata FROM messages WHERE id = ?1",
                    [row_id],
                    |row| row.get::<_, Option<String>>(0),
                )?)
            })
            .expect("read display metadata")
    }

    fn reaction_meta(holder: &StoreHolder, row_id: i64) -> serde_json::Value {
        let text = reaction_meta_text(holder, row_id).expect("metadata present");
        serde_json::from_str(&text).expect("metadata parses")
    }

    fn reaction_agent_entries(meta: &serde_json::Value) -> Vec<serde_json::Value> {
        meta["reactions"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter(|entry| entry["author"] == "agent")
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn desktop_reaction_toggles_same_emoji() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let holder = StoreHolder::open_own_db(&dir.path().join("state.db")).expect("open holder");
        let sid = SessionId::new("react-session");
        let (first_row, second_row) = holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO sessions (id, source, started_at) VALUES (?1, 'tui', 1.0)",
                    [sid.as_str()],
                )?;
                for (role, content) in [
                    ("user", "first prompt"),
                    ("assistant", "first reply"),
                    ("user", "second prompt"),
                ] {
                    conn.execute(
                        "INSERT INTO messages (session_id, role, content, timestamp, active) \
                         VALUES (?1, ?2, ?3, 1.0, 1)",
                        rusqlite::params![sid.as_str(), role, content],
                    )?;
                }
                let ids: Vec<i64> = {
                    let mut stmt = conn
                        .prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY id ASC")?;
                    let rows = stmt.query_map([sid.as_str()], |row| row.get::<_, i64>(0))?;
                    rows.collect::<Result<_, _>>()?
                };
                // Arbitrary metadata plus a human tapback on the newest
                // user row: both must survive every agent write.
                conn.execute(
                    "UPDATE messages SET display_metadata = ?1 WHERE id = ?2",
                    rusqlite::params![
                        "{\"task_count\":3,\"other\":\"keep\",\"reactions\":\
                         [{\"emoji\":\"👍\",\"author\":\"user\",\"at\":111.0}]}",
                        ids[2],
                    ],
                )?;
                Ok((ids[0], ids[2]))
            })
            .expect("seed reaction session");

        // Set on the latest user message by default.
        let (row_id, role, reactions) = holder
            .set_desktop_agent_reaction(&sid, None, 0, "😂")
            .expect("set reaction")
            .expect("target row resolves");
        assert_eq!(row_id, second_row);
        assert_eq!(role, "user");
        assert_eq!(reactions.len(), 2, "human reaction plus agent reaction");
        assert_eq!(reactions[0]["author"], "user");
        assert_eq!(reactions[0]["emoji"], "👍");
        assert_eq!(reactions[1]["author"], "agent");
        assert_eq!(reactions[1]["emoji"], "😂");
        assert!(
            reactions[1]["at"].as_f64().is_some_and(|at| at > 0.0),
            "agent reaction is stamped: {reactions:?}"
        );
        let meta = reaction_meta(&holder, second_row);
        assert_eq!(meta["task_count"], 3, "untouched keys survive: {meta}");
        assert_eq!(meta["other"], "keep");
        assert_eq!(reaction_agent_entries(&meta).len(), 1);

        // The same emoji again clears only the agent entry.
        let (_, _, reactions) = holder
            .set_desktop_agent_reaction(&sid, None, 0, "😂")
            .expect("repeat reaction")
            .expect("target row resolves");
        assert_eq!(reactions.len(), 1, "only the human reaction remains");
        assert_eq!(reactions[0]["author"], "user");
        let meta = reaction_meta(&holder, second_row);
        assert_eq!(
            meta["task_count"], 3,
            "untouched keys survive a clear: {meta}"
        );
        assert!(reaction_agent_entries(&meta).is_empty());

        // A different emoji replaces the agent entry.
        holder
            .set_desktop_agent_reaction(&sid, None, 0, "🎉")
            .expect("replace reaction")
            .expect("target row resolves");
        let (_, _, reactions) = holder
            .set_desktop_agent_reaction(&sid, None, 0, "❤️")
            .expect("replace reaction")
            .expect("target row resolves");
        let agents: Vec<_> = reactions
            .iter()
            .filter(|entry| entry["author"] == "agent")
            .collect();
        assert_eq!(
            agents.len(),
            1,
            "one agent entry after replace: {reactions:?}"
        );
        assert_eq!(agents[0]["emoji"], "❤️");

        // messages_back=1 resolves to the earlier user message.
        let (row_id, role, reactions) = holder
            .set_desktop_agent_reaction(&sid, None, 1, "🔥")
            .expect("offset reaction")
            .expect("offset row resolves");
        assert_eq!(row_id, first_row);
        assert_eq!(role, "user");
        assert_eq!(reactions.len(), 1, "first row had no prior reactions");

        // Empty emoji clears; a row left with no metadata reads NULL.
        holder
            .set_desktop_agent_reaction(&sid, Some(first_row), 0, "")
            .expect("clear reaction")
            .expect("clear target resolves");
        assert_eq!(
            reaction_meta_text(&holder, first_row),
            None,
            "empty metadata object stores NULL"
        );
        // The newest row keeps its human reaction and agent ❤️.
        let meta = reaction_meta(&holder, second_row);
        assert_eq!(reaction_agent_entries(&meta).len(), 1);
        assert_eq!(meta["reactions"][0]["author"], "user");
    }

    #[test]
    fn desktop_reaction_keeps_other_author_and_rejects_foreign_row() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let holder = StoreHolder::open_own_db(&dir.path().join("state.db")).expect("open holder");
        let (a, b) = (SessionId::new("react-a"), SessionId::new("react-b"));
        let (row_a, row_b) = holder
            .with_connection(|conn| {
                for sid in [a.as_str(), b.as_str()] {
                    conn.execute(
                        "INSERT INTO sessions (id, source, started_at) VALUES (?1, 'tui', 1.0)",
                        [sid],
                    )?;
                    conn.execute(
                        "INSERT INTO messages (session_id, role, content, timestamp, active) \
                         VALUES (?1, 'user', 'prompt', 1.0, 1)",
                        [sid],
                    )?;
                }
                let mut stmt =
                    conn.prepare("SELECT id FROM messages ORDER BY id ASC")?;
                let ids = stmt
                    .query_map([], |row| row.get::<_, i64>(0))?
                    .collect::<Result<Vec<_>, _>>()?;
                conn.execute(
                    "UPDATE messages SET display_metadata = ?1 WHERE id = ?2",
                    rusqlite::params![
                        "{\"keep\":1,\"reactions\":[{\"emoji\":\"👍\",\"author\":\"user\",\"at\":1.0}]}",
                        ids[0],
                    ],
                )?;
                conn.execute(
                    "UPDATE messages SET display_metadata = ?1 WHERE id = ?2",
                    rusqlite::params![
                        "{\"keep\":2,\"reactions\":[{\"emoji\":\"❤️\",\"author\":\"user\",\"at\":2.0}]}",
                        ids[1],
                    ],
                )?;
                Ok((ids[0], ids[1]))
            })
            .expect("seed two sessions");

        // A foreign row id resolves to nothing and changes no rows.
        let before_a = reaction_meta_text(&holder, row_a);
        let before_b = reaction_meta_text(&holder, row_b);
        let foreign = holder
            .set_desktop_agent_reaction(&a, Some(row_b), 0, "😂")
            .expect("foreign write");
        assert_eq!(foreign, None, "foreign row must not resolve");
        assert_eq!(reaction_meta_text(&holder, row_a), before_a);
        assert_eq!(reaction_meta_text(&holder, row_b), before_b);
        // A nonexistent row id likewise changes nothing.
        let missing = holder
            .set_desktop_agent_reaction(&a, Some(999_999), 0, "😂")
            .expect("missing write");
        assert_eq!(missing, None);
        assert_eq!(reaction_meta_text(&holder, row_a), before_a);
        assert_eq!(reaction_meta_text(&holder, row_b), before_b);

        // The owning session writes normally; the other author and the
        // other session stay untouched.
        let (row_id, role, reactions) = holder
            .set_desktop_agent_reaction(&a, Some(row_a), 0, "😂")
            .expect("own write")
            .expect("own row resolves");
        assert_eq!((row_id, role.as_str()), (row_a, "user"));
        assert_eq!(
            reactions.len(),
            2,
            "human kept, agent appended: {reactions:?}"
        );
        assert_eq!(reactions[0]["emoji"], "👍");
        assert_eq!(reactions[1]["author"], "agent");
        assert_eq!(reaction_meta_text(&holder, row_b), before_b);
        let meta = reaction_meta(&holder, row_a);
        assert_eq!(meta["keep"], 1, "untouched keys survive: {meta}");
    }

    #[test]
    fn desktop_reaction_lineage_visibility() {
        // Explicit ids resolve across the verified compression lineage
        // only: a genuine continuation sees its compression parent's
        // rows, while fork/delegate/tool/reset children and a
        // cross-profile child do not.
        let dir = tempfile::TempDir::new().expect("tempdir");
        let holder = StoreHolder::open_own_db(&dir.path().join("state.db")).expect("open holder");
        let parent_row = holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO sessions (id, source, profile_name, end_reason, started_at) \
                     VALUES ('lin-root', 'tui', 'default', 'compression', 1.0)",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp, active) \
                     VALUES ('lin-root', 'user', 'root prompt', 1.0, 1)",
                    [],
                )?;
                let root_row: i64 = conn.query_row(
                    "SELECT id FROM messages WHERE session_id = 'lin-root'",
                    [],
                    |row| row.get(0),
                )?;
                // Genuine compression continuation (profile unset).
                conn.execute(
                    "INSERT INTO sessions (id, source, parent_session_id, started_at) \
                     VALUES ('lin-tip', 'tui', 'lin-root', 2.0)",
                    [],
                )?;
                // Explicit fork, delegate, tool and reset children of
                // the same compression-ended parent.
                conn.execute(
                    "INSERT INTO sessions (id, source, parent_session_id, model_config, started_at) \
                     VALUES ('lin-fork', 'tui', 'lin-root', '{\"_branched_from\":\"lin-root\"}', 3.0)",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO sessions (id, source, parent_session_id, model_config, started_at) \
                     VALUES ('lin-delegate', 'tui', 'lin-root', '{\"_delegate_from\":\"lin-root\"}', 4.0)",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO sessions (id, source, parent_session_id, started_at) \
                     VALUES ('lin-tool', 'tool', 'lin-root', 5.0)",
                    [],
                )?;
                conn.execute(
                    "INSERT INTO sessions (id, source, parent_session_id, model_config, started_at) \
                     VALUES ('lin-reset', 'tui', 'lin-root', '{\"_reset_from\":\"lin-root\"}', 6.0)",
                    [],
                )?;
                // Continuation shape but a different profile.
                conn.execute(
                    "INSERT INTO sessions (id, source, parent_session_id, profile_name, started_at) \
                     VALUES ('lin-other-profile', 'tui', 'lin-root', 'other', 7.0)",
                    [],
                )?;
                Ok(root_row)
            })
            .expect("seed lineage");

        let visible = holder
            .set_desktop_agent_reaction(&SessionId::new("lin-tip"), Some(parent_row), 0, "😂")
            .expect("lineage write");
        assert_eq!(
            visible.map(|(row_id, _, _)| row_id),
            Some(parent_row),
            "compression ancestor row is visible to the continuation"
        );
        for sid in [
            "lin-fork",
            "lin-delegate",
            "lin-tool",
            "lin-reset",
            "lin-other-profile",
        ] {
            let rejected = holder
                .set_desktop_agent_reaction(&SessionId::new(sid), Some(parent_row), 0, "😂")
                .expect("rejected lineage write");
            assert_eq!(rejected, None, "{sid} must not see the root row");
        }
    }
}
