//! Single-writer holder for the one database this crate owns.
//!
//! Wave 0 skeleton: [`StoreHolder::open_own_db`] opens *only* the path it is
//! given (tests pass throwaway paths inside `tempfile::TempDir`s; never a
//! Python-owned database), puts the connection in WAL mode with
//! `foreign_keys=ON` and a 1000 ms busy timeout, applies the frozen SCHEMA35
//! DDL inside one `BEGIN IMMEDIATE` transaction, and stamps the schema
//! version row exactly as the Python store does on a fresh database.
//!
//! Fresh/reopen behavior mirrors the Python `_init_schema` fresh path:
//! `SCHEMA_SQL`, the `state_meta` value indexes, the platform-message index,
//! `DEFERRED_INDEX_SQL`, the sessions-list-revision triggers, the NULL
//! `active` heal, the unique-title index, and the current-layout FTS5 DDL.
//! Column reconciliation, table-shape heals, the version-gated
//! data-migration ladder (v16/v18/v20/v22/v25/v33–v35), FTS
//! realign/rebuild admission, and the settled-trigger skip are Wave 1 work.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};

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

/// Sole writer holder for one owned `state.db` file.
///
/// Holds the single writer [`Connection`] behind a [`Mutex`] and an
/// exclusive `fd-lock` writer lock on a `<db>.writer.lock` sidecar for the
/// holder's lifetime, so a second process cannot open the same file as a
/// writer. Read pools and the OFD SQLite-fd guard are Wave 1 work.
pub struct StoreHolder {
    path: PathBuf,
    conn: Mutex<Connection>,
    // The fd-lock guard borrows the RwLock; the RwLock is leaked at open so
    // the guard can be stored without a self-referential struct. Wave 1 may
    // restructure ownership; the lock itself is released on holder drop when
    // the guard drops (the leaked RwLock allocation is one per open).
    _writer_guard: fd_lock::RwLockWriteGuard<'static, File>,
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
        if is_python_live_db_path(path) {
            return Err(StoreError::Contracts(
                hermes_contracts::ContractsError::InvalidInput(format!(
                    "refusing to open Python live database at {}: Rust owns its own profile DB; import into it instead of opening this file",
                    path.display()
                )),
            ));
        }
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
        let lock: &'static mut fd_lock::RwLock<File> =
            Box::leak(Box::new(fd_lock::RwLock::new(lock_file)));
        let writer_guard: fd_lock::RwLockWriteGuard<'static, File> = lock.write()?;

        let mut conn = Connection::open(path)?;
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

        {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            init_schema(&tx)?;
            tx.commit()?;
        }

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

    /// Run `f` against the writer connection under the holder mutex.
    ///
    /// Skeleton inspection hook (schema inventory, pragma checks in tests);
    /// Wave 1 repository verbs own the real read/write surface.
    pub fn with_connection<R>(
        &self,
        f: impl FnOnce(&Connection) -> StoreResult<R>,
    ) -> StoreResult<R> {
        let conn = self.conn.lock().map_err(|_| StoreError::LockPoisoned)?;
        f(&conn)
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

/// `<db>.writer.lock` sidecar path next to the database file.
/// Constraint 1 guard: the Python install's live default-profile DB is
/// `<home>/.hermes/state.db`. The Rust store must never open it as a
/// working database (import into an owned DB instead). Profile DBs under
/// `<home>/.hermes/profiles/<name>/state.db` do not match this shape.
fn is_python_live_db_path(path: &Path) -> bool {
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

fn writer_lock_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "state.db".to_owned());
    path.with_file_name(format!("{file_name}.writer.lock"))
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

/// Apply the frozen fresh-install DDL and version stamping inside `tx`.
///
/// Mirrors `_init_schema` for a fresh store and for reopening a store this
/// build created. Existing stores below SCHEMA_VERSION get the declarative
/// DDL plus the version bump (gated on FTS5 availability, as in Python);
/// the data-migration rows ladder is deferred to Wave 1.
fn init_schema(tx: &Transaction<'_>) -> StoreResult<()> {
    let fts5_available = sqlite_supports_fts5(tx);

    tx.execute_batch(SCHEMA_SQL)?;
    tx.execute_batch(STATE_META_LINEAGE_INDEX_SQL)?;
    tx.execute_batch(STATE_META_LOCAL_POLICY_TARGET_INDEX_SQL)?;
    tx.execute_batch(STATE_META_LOCAL_TARGET_INDEX_SQL)?;
    tx.execute_batch(PLATFORM_MESSAGE_INDEX_SQL)?;
    tx.execute_batch(DEFERRED_INDEX_SQL)?;
    tx.execute_batch(SESSIONS_LIST_REVISION_SQL)?;

    // Heal NULL `active` rows (older reconcilers could add the column
    // without NOT NULL DEFAULT 1); a no-op on a fresh store.
    tx.execute("UPDATE messages SET active = 1 WHERE active IS NULL", [])?;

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
            // data migrations are Wave 1. The bump itself stays gated on
            // FTS5 availability so a no-FTS5 runtime never claims current.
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
/// Wave 0 check: the base vtable reads `messages_fts_src` and no rebuild is
/// in flight. The full stored-form layout comparison is Wave 1 work.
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
