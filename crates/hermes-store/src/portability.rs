//! Session portability (Wave 4, `W4-G`): snapshot export, atomic
//! snapshot import, and foreign (Claude Code / Codex CLI) session
//! import. Additive module: no existing store behavior or public
//! signature changes; this crate remains the sole writer of its
//! owned `state.db`, and every function here opens only caller-owned
//! paths (tests use throwaway `tempfile::TempDir` databases).
//!
//! Semantics ported from the Python store
//! (`persistence/sqlite/housekeeping/_portability.py`,
//! `hermes_cli/foreign_sessions.py`):
//!
//! - **Export** snapshots a session subtree (or, whole-database, an
//!   online backup) to a caller-chosen output path *outside* the live
//!   database: the copy lands in a temporary sibling file first, is
//!   fsynced, then atomically renamed over the output path. While a
//!   writer lease ([`acquire_writer_lease`]) is held for the database
//!   — every import here takes one for its transaction — export is
//!   refused with [`PortabilityError::WriterLeaseHeld`] instead of
//!   racing the writer. Same-holder writes additionally serialize on
//!   the holder's writer mutex / `BEGIN IMMEDIATE` retry path
//!   ([`StoreHolder`]'s `run_write`), which the export backup also
//!   runs under.
//! - **Import** is whole-payload atomic: staged rows land in a single
//!   `BEGIN IMMEDIATE` transaction, so any failure rolls back and the
//!   destination file is byte-identical to its pre-import state
//!   (proven by test). A payload naming a retired (deleted) session
//!   id — `state_meta` key `gateway.retired_session.v1.<id>` — is
//!   refused by name with [`PortabilityError::RetiredSession`] and
//!   writes nothing. A source database whose `schema_version` is
//!   newer than this build's SCHEMA35 is refused
//!   ([`PortabilityError::UnsupportedSchemaVersion`]); downgrades
//!   are never attempted. Older snapshots import by column-name
//!   intersection (missing columns take destination defaults).
//!   Existing session ids are skipped (reported), parent edges are
//!   re-attached only when the parent exists and closes no cycle.
//! - **Foreign import** parses Claude Code JSONL (one JSON object per
//!   line under `projects/*/*.jsonl`) and Codex CLI rollout JSONL
//!   (`rollout-*.jsonl`) into role/content turns with timestamps
//!   preserved where the source lines carry them, unknown fields
//!   tolerated, and malformed lines counted and reported — never a
//!   panic, never silent partial loss. Imported snapshots dedupe on
//!   their `origin_json` provenance.
//!
//! Hard refusals (Constraint 1): no path literally named as another
//! component's database (`credentials.db`, `cron.db`, `metrics.db`)
//! is ever opened for export output or import source, and the Python
//! live `<home>/.hermes/state.db` path is refused exactly as the
//! holder refuses it. Foreign fixtures are read as JSON text files,
//! never as SQLite.

use std::collections::HashMap;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_contracts::{SessionId, Uuid};
use rusqlite::types::Value;
use rusqlite::{Connection, OpenFlags, OptionalExtension};

use crate::coordination::DbPath;
pub use crate::file_access::BackupSource;
use crate::file_access::{SqliteConnection, open_raw};
use crate::holder::{immediate, initialize_database, is_python_live_db_path};
use crate::schema::SCHEMA_VERSION;
use crate::{StoreError, StoreHolder};

/// Copy all pages in one step. SQLite starts a stepwise copy again whenever
/// another process writes in between, so it might never finish while a chat
/// is busy. Stores use WAL, so reading does not hold up writers.
const WHOLE_DATABASE: std::ffi::c_int = std::ffi::c_int::MAX;
const COPY_RETRY: std::time::Duration = std::time::Duration::from_millis(100);

/// `state_meta` key prefix fencing a deleted session id from reuse
/// (Python `RETIRED_PREFIX`, same key the repository fence checks).
pub const RETIRED_PREFIX: &str = "gateway.retired_session.v1.";

/// File names owned by sibling components. This crate owns only its
/// profile `state.db`; a path literally named as another component's
/// database is refused before any filesystem access.
const OTHER_COMPONENT_DB_NAMES: [&str; 3] = ["credentials.db", "cron.db", "metrics.db"];

/// Errors returned by portability operations. Store failures wrap
/// [`StoreError`]; refusals are typed so callers can branch without
/// string matching.
#[derive(Debug, thiserror::Error)]
pub enum PortabilityError {
    /// Underlying store failure (rolled back where transactional).
    #[error("store: {0}")]
    Store(#[from] StoreError),

    /// Underlying SQLite failure outside a store verb.
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Filesystem failure on an owned export/import path.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// Export refused: a writer lease is held for this database, so
    /// a snapshot taken now could race the in-flight write.
    #[error("writer lease held for {db_path}: export refused while a writer is active")]
    WriterLeaseHeld {
        /// Owned database whose lease blocks the export.
        db_path: PathBuf,
    },

    /// Import refused: the payload names a session deleted in this
    /// store. A deleted id stays fenced forever; nothing was written.
    #[error("session {session_id} was deleted here; a deleted session is not restored")]
    RetiredSession {
        /// First retired session id found in the payload.
        session_id: String,
    },

    /// Import refused: the source database carries a schema version
    /// newer than this build supports. Downgrades never attempted.
    #[error("unsupported schema version {found}: newer than supported {supported}")]
    UnsupportedSchemaVersion {
        /// Schema version found in the source database.
        found: i64,
        /// Highest schema version this build supports.
        supported: i64,
    },

    /// The import source is not a readable snapshot database of this
    /// store (missing file, missing `schema_version`, missing tables).
    #[error("invalid snapshot {path}: {reason}")]
    InvalidSnapshot {
        /// Source path that was refused.
        path: PathBuf,
        /// Why the source was refused.
        reason: String,
    },

    /// Refused path: another component's database name, the Python
    /// live database, or the live database itself as its own
    /// export/import target.
    #[error("refused path {path}: {reason}")]
    RefusedPath {
        /// Path that was refused.
        path: PathBuf,
        /// Why the path was refused.
        reason: &'static str,
    },

    /// Export output path already exists; snapshots never clobber.
    #[error("export output already exists: {path}")]
    OutputExists {
        /// Existing output path.
        path: PathBuf,
    },

    /// Export root session does not exist in the store.
    #[error("session not found: {session_id}")]
    SessionNotFound {
        /// Missing session id.
        session_id: String,
    },

    /// Foreign import refused: the parsed session has no usable
    /// user/assistant turns to import.
    #[error("foreign {foreign_source} session has no importable turns")]
    ForeignNoTurns {
        /// Foreign tool name (`"claude"` / `"codex"`).
        foreign_source: String,
    },

    /// Foreign import requested for an unknown source tool.
    #[error("unknown foreign session source: {foreign_source:?}")]
    UnknownForeignSource {
        /// Source string supplied by the caller.
        foreign_source: String,
    },
}

/// Result alias used across this module.
pub type PortabilityResult<T> = Result<T, PortabilityError>;

/// Outcome of an export snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportReport {
    /// Final output path (after the atomic rename).
    pub output_path: PathBuf,
    /// Sessions contained in the snapshot.
    pub session_count: usize,
    /// Messages contained in the snapshot.
    pub message_count: usize,
    /// `schema_version` of the snapshot (destination schema for a
    /// subtree export, source schema for a whole-database backup).
    pub schema_version: i64,
}

/// Outcome of a whole-snapshot import. A refused import is an error,
/// never a partial report: `Ok` means the single transaction landed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImportReport {
    /// Sessions inserted.
    pub imported_sessions: usize,
    /// Sessions already present and skipped (their messages too).
    pub skipped_sessions: usize,
    /// Messages inserted for imported sessions.
    pub imported_messages: usize,
    /// Parent edges dropped because the parent was missing or would
    /// have closed a cycle.
    pub detached: usize,
    /// Imported session ids, in import order.
    pub imported_ids: Vec<String>,
    /// Skipped session ids, in payload order.
    pub skipped_ids: Vec<String>,
}

// ---------------------------------------------------------------------
// Path discipline and the writer lease

/// Absolute lexical form of `path` (no symlink resolution), used for
/// lease keys and same-file comparisons.
fn absolute_lexical(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

/// Lease-registry key: canonical when the database exists (the usual
/// case for a live holder), lexical absolute otherwise, so a lease
/// taken before the file appears still matches later lookups.
fn lease_key(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| absolute_lexical(path))
}

/// Whether two paths denote the same file (canonical comparison when
/// both exist, lexical otherwise).
fn same_path(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => absolute_lexical(a) == absolute_lexical(b),
    }
}

fn lease_registry() -> &'static Mutex<HashMap<PathBuf, usize>> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// RAII writer lease for one owned database path. While any lease is
/// held, [`export_snapshot`] and [`export_subtree`] refuse with
/// [`PortabilityError::WriterLeaseHeld`]. Every import in this module
/// holds a lease for its transaction, and callers performing their
/// own long write transaction against the holder can take one too.
///
/// The lease is an in-process coordination guard layered over the
/// holder's own primitives (the `<db>.writer.lock` flock exclusion
/// across processes and the writer mutex + `BEGIN IMMEDIATE` retry
/// within one). It is acquired non-blockingly: taking a lease never
/// waits, and export *refuses* rather than queues behind it.
pub struct WriterLease {
    key: PathBuf,
    released: bool,
}

/// Take a writer lease on `db_path`; released on drop.
pub fn acquire_writer_lease(db_path: &Path) -> WriterLease {
    let key = lease_key(db_path);
    if let Ok(mut registry) = lease_registry().lock() {
        *registry.entry(key.clone()).or_insert(0) += 1;
    }
    WriterLease {
        key,
        released: false,
    }
}

impl WriterLease {
    /// Release the lease early; dropping afterwards is a no-op.
    pub fn release(&mut self) {
        if !self.released {
            self.released = true;
            if let Ok(mut registry) = lease_registry().lock() {
                let count = registry.get_mut(&self.key);
                match count {
                    Some(c) if *c > 1 => *c -= 1,
                    _ => {
                        registry.remove(&self.key);
                    }
                }
            }
        }
    }
}

impl Drop for WriterLease {
    fn drop(&mut self) {
        self.release();
    }
}

fn writer_lease_held(db_path: &Path) -> bool {
    let key = lease_key(db_path);
    lease_registry()
        .lock()
        .map(|registry| registry.get(&key).copied().unwrap_or(0) > 0)
        .unwrap_or(false)
}

/// Refuse any path literally named as another component's database,
/// or the Python live database, before touching the filesystem.
fn refuse_unowned_db_path(path: &Path) -> PortabilityResult<()> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if OTHER_COMPONENT_DB_NAMES.contains(&file_name.as_str()) {
        return Err(PortabilityError::RefusedPath {
            path: path.to_path_buf(),
            reason: "path is named as another component's database; this crate owns only its profile state.db",
        });
    }
    if is_python_live_db_path(path) {
        return Err(PortabilityError::RefusedPath {
            path: path.to_path_buf(),
            reason: "path is the Python live database; Rust owns its own profile DB and imports into it instead",
        });
    }
    Ok(())
}

fn check_export_output(holder: &StoreHolder, output_path: &Path) -> PortabilityResult<()> {
    refuse_unowned_db_path(output_path)?;
    if same_path(output_path, holder.path()) {
        return Err(PortabilityError::RefusedPath {
            path: output_path.to_path_buf(),
            reason: "export output is the live database itself",
        });
    }
    if output_path.exists() {
        return Err(PortabilityError::OutputExists {
            path: output_path.to_path_buf(),
        });
    }
    Ok(())
}

fn check_writer_lease(holder: &StoreHolder) -> PortabilityResult<()> {
    if writer_lease_held(holder.path()) {
        return Err(PortabilityError::WriterLeaseHeld {
            db_path: holder.path().to_path_buf(),
        });
    }
    Ok(())
}

/// Temporary sibling path for atomic publication:
/// `<name>.portability-tmp-<pid>-<nanos>` next to the output, so the
/// snapshot and output are on the same filesystem.
fn temp_sibling_path(output_path: &Path) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let file_name = output_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "snapshot.db".to_owned());
    output_path.with_file_name(format!(
        "{file_name}.portability-tmp-{}-{nanos}",
        std::process::id()
    ))
}

/// Removes the temporary export file (and any journal sidecars) on
/// drop unless disarmed by successful publication.
struct TempExportGuard<'a> {
    db: &'a DbPath,
    armed: bool,
}

impl<'a> TempExportGuard<'a> {
    fn new(db: &'a DbPath) -> Self {
        Self { db, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempExportGuard<'_> {
    fn drop(&mut self) {
        if self.armed && self.db.recheck(false).is_ok() {
            let _ = remove_db_files(self.db.path());
        }
    }
}

const DB_SIDECAR_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];

fn db_sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

/// Remove an owned database file plus its sidecars, attempting each path.
fn remove_db_files(path: &Path) -> Result<(), String> {
    let mut errors = Vec::new();
    for path in std::iter::once(path.to_path_buf())
        .chain(DB_SIDECAR_SUFFIXES.map(|suffix| db_sidecar(path, suffix)))
    {
        if let Err(err) = fs::remove_file(&path)
            && err.kind() != std::io::ErrorKind::NotFound
        {
            errors.push(format!("cannot remove {}: {err}", path.display()));
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

fn create_staging_db(path: &Path) -> PortabilityResult<DbPath> {
    for suffix in DB_SIDECAR_SUFFIXES {
        let sidecar = db_sidecar(path, suffix);
        match fs::symlink_metadata(&sidecar) {
            Ok(_) => {
                return Err(PortabilityError::RefusedPath {
                    path: sidecar,
                    reason: "snapshot destination already has a database sidecar",
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
    }
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    let db = DbPath::capture(path)?;
    if !same_source_identity(&file.metadata()?, &fs::symlink_metadata(db.path())?) {
        return Err(StoreError::FileReplaced {
            path: path.to_path_buf(),
        }
        .into());
    }
    Ok(db)
}

fn open_staging_db(db: &DbPath) -> PortabilityResult<SqliteConnection> {
    let (conn, _) = db.open(
        OpenFlags::SQLITE_OPEN_READ_WRITE,
        std::time::Duration::from_secs(5),
    )?;
    Ok(conn)
}

/// fsync a finished temporary export file before publishing
/// it, so a crash cannot expose a half-written snapshot.
fn sync_file(path: &Path) -> PortabilityResult<()> {
    let file = open_raw(path)?;
    file.sync_all()?;
    Ok(())
}

/// Move `temp` to `output_path` unless something is already there.
///
/// A hard link publishes atomically and fails on an existing path. Where the
/// filesystem has no hard links (FAT, exFAT, some network and FUSE mounts),
/// the output name is reserved with an exclusive create and the export renamed
/// over that placeholder. `link` is the hard-link call, passed in so tests can
/// stand in for such a filesystem.
fn publish_linked_or_reserved(
    temp: &Path,
    output_path: &Path,
    link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> PortabilityResult<()> {
    use std::io::ErrorKind;
    let exists = || PortabilityError::OutputExists {
        path: output_path.to_path_buf(),
    };
    match link(temp, output_path) {
        Ok(()) => {}
        Err(err) if err.kind() == ErrorKind::AlreadyExists => return Err(exists()),
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::Unsupported | ErrorKind::PermissionDenied
            ) =>
        {
            match fs::symlink_metadata(output_path) {
                Ok(_) => return Err(exists()),
                Err(probe) if probe.kind() == ErrorKind::NotFound => {}
                Err(probe) => return Err(probe.into()),
            }
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(output_path)
            {
                Ok(_) => {}
                Err(reserve) if reserve.kind() == ErrorKind::AlreadyExists => return Err(exists()),
                // A directory we may not write to refused the link for that reason.
                Err(reserve) if reserve.kind() == ErrorKind::PermissionDenied => {
                    return Err(err.into());
                }
                Err(reserve) => return Err(reserve.into()),
            }
            if let Err(rename) = fs::rename(temp, output_path) {
                let detail = match fs::remove_file(output_path) {
                    Ok(()) => String::new(),
                    Err(cleanup) => format!(
                        "; the empty placeholder at {} could not be removed: {cleanup}",
                        output_path.display()
                    ),
                };
                return Err(std::io::Error::new(
                    rename.kind(),
                    format!(
                        "cannot move export {} to {}: {rename}{detail}",
                        temp.display(),
                        output_path.display()
                    ),
                )
                .into());
            }
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    }
    fs::remove_file(temp).map_err(|err| {
        std::io::Error::other(format!(
            "snapshot published at {}, but could not release staging link {}: {err}",
            output_path.display(),
            temp.display()
        ))
    })?;
    Ok(())
}

/// Publish a completed temporary export without overwriting an existing path, refusing
/// to leave a non-empty WAL sidecar behind (its frames would not
/// survive publication and the snapshot would be silently truncated).
fn publish_temp_export(temp: &DbPath, output_path: &Path) -> PortabilityResult<()> {
    temp.recheck(false)?;
    let temp = temp.path();
    let sidecar = db_sidecar(temp, "-wal");
    match fs::symlink_metadata(&sidecar) {
        Ok(meta) if !meta.is_file() || meta.len() > 0 => {
            return Err(PortabilityError::Io(std::io::Error::other(
                "export temp file still has an uncheckpointed or invalid WAL sidecar",
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    #[cfg(all(test, unix))]
    crate::shared_tests::pause_at("snapshot before publish", output_path);
    publish_linked_or_reserved(temp, output_path, |from, to| fs::hard_link(from, to))?;
    // Best-effort directory sync for durable publication.
    if let Some(parent) = output_path.parent()
        && let Ok(dir) = fs::File::open(parent)
    {
        let _ = dir.sync_all();
    }
    Ok(())
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Map a portability failure raised inside a `StoreResult` closure
/// (holder `with_connection` / `run_write` bodies) back onto
/// [`StoreError`], preserving SQLite/IO payloads verbatim.
fn portability_to_store(err: PortabilityError) -> StoreError {
    match err {
        PortabilityError::Store(store) => store,
        PortabilityError::Sqlite(sqlite) => StoreError::Sqlite(sqlite),
        PortabilityError::Io(io) => StoreError::Io(io),
        other => StoreError::Contracts(hermes_contracts::ContractsError::InvalidInput(
            other.to_string(),
        )),
    }
}

// ---------------------------------------------------------------------
// Generic row staging (column-name intersection copy)

/// One staged row: column name → SQLite value, in source column order.
type StagedRow = Vec<(String, Value)>;

/// Column names of `table` in declaration order (`table` is always an
/// internal constant, never caller input).
fn table_columns(conn: &Connection, table: &str) -> PortabilityResult<Vec<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut columns = Vec::new();
    for row in rows {
        columns.push(row?);
    }
    Ok(columns)
}

/// Read staged rows of `table` whose `id_column` is in `ids`,
/// chunked below SQLite's bound-variable ceiling.
fn read_rows_where_in(
    conn: &Connection,
    table: &str,
    id_column: &str,
    ids: &[String],
) -> PortabilityResult<Vec<StagedRow>> {
    let mut out = Vec::new();
    // Stay below SQLite's legacy 999-variable ceiling (Python chunks
    // at 900 for the same reason).
    for chunk in ids.chunks(900) {
        if chunk.is_empty() {
            continue;
        }
        let placeholders = vec!["?"; chunk.len()].join(",");
        let sql = format!("SELECT * FROM {table} WHERE {id_column} IN ({placeholders})");
        out.extend(read_rows(conn, &sql, chunk)?);
    }
    Ok(out)
}

/// Read all rows matching `sql` (internal SQL with bound text params)
/// as staged values, preserving the cursor's column order.
fn read_rows(conn: &Connection, sql: &str, params: &[String]) -> PortabilityResult<Vec<StagedRow>> {
    let mut stmt = conn.prepare(sql)?;
    let columns: Vec<String> = stmt.column_names().map(|name| name.to_string()).collect();
    let param_refs: Vec<&dyn rusqlite::ToSql> = params
        .iter()
        .map(|param| param as &dyn rusqlite::ToSql)
        .collect();
    let rows = stmt.query_map(rusqlite::params_from_iter(param_refs.iter()), |row| {
        let mut staged: StagedRow = Vec::with_capacity(columns.len());
        for (index, column) in columns.iter().enumerate() {
            staged.push((column.clone(), row.get(index)?));
        }
        Ok(staged)
    })?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

/// Value of `column` in a staged row, if present.
fn staged_value<'a>(row: &'a StagedRow, column: &str) -> Option<&'a Value> {
    row.iter()
        .find(|(name, _)| name == column)
        .map(|(_, value)| value)
}

fn staged_text(row: &StagedRow, column: &str) -> Option<String> {
    match staged_value(row, column) {
        Some(Value::Text(text)) => Some(text.clone()),
        Some(Value::Blob(bytes)) => Some(String::from_utf8_lossy(bytes).into_owned()),
        _ => None,
    }
}

/// Set (or append) a column value in a staged row.
fn staged_set(row: &mut StagedRow, column: &str, value: Value) {
    if let Some(existing) = row.iter_mut().find(|(name, _)| name == column) {
        existing.1 = value;
    } else {
        row.push((column.to_string(), value));
    }
}

/// Insert staged rows into `table`, restricted to columns present in
/// both the staged rows and the destination table (older snapshots
/// missing a column take the destination default; newer destination
/// columns are never invented). `exclude` drops columns entirely
/// (e.g. `messages.id` on merge-import so fresh ids are minted).
fn insert_staged_rows(
    conn: &Connection,
    table: &str,
    rows: &[StagedRow],
    exclude: &[&str],
    or_ignore: bool,
) -> PortabilityResult<usize> {
    if rows.is_empty() {
        return Ok(0);
    }
    let dest_columns = table_columns(conn, table)?;
    let dest_set: std::collections::HashSet<&str> =
        dest_columns.iter().map(|name| name.as_str()).collect();
    let columns: Vec<String> = rows[0]
        .iter()
        .map(|(name, _)| name.clone())
        .filter(|name| dest_set.contains(name.as_str()) && !exclude.contains(&name.as_str()))
        .collect();
    if columns.is_empty() {
        return Ok(0);
    }
    let verb = if or_ignore {
        "INSERT OR IGNORE"
    } else {
        "INSERT"
    };
    let placeholders = vec!["?"; columns.len()].join(",");
    let sql = format!(
        "{verb} INTO {table} ({}) VALUES ({placeholders})",
        columns.join(",")
    );
    let mut count = 0;
    for row in rows {
        let values: Vec<Value> = columns
            .iter()
            .map(|column| staged_value(row, column).cloned().unwrap_or(Value::Null))
            .collect();
        let refs: Vec<&dyn rusqlite::ToSql> = values
            .iter()
            .map(|value| value as &dyn rusqlite::ToSql)
            .collect();
        conn.execute(&sql, rusqlite::params_from_iter(refs.iter()))?;
        count += 1;
    }
    Ok(count)
}

/// Depth of each session by walking `parent_session_id` edges in the
/// staged map (cycle-safe: the walk stops at the first repeat).
fn session_depths(sessions: &[StagedRow]) -> HashMap<String, usize> {
    let parent_of: HashMap<String, Option<String>> = sessions
        .iter()
        .filter_map(|row| {
            let id = staged_text(row, "id")?;
            Some((id, staged_text(row, "parent_session_id")))
        })
        .collect();
    let mut depths = HashMap::new();
    for id in parent_of.keys() {
        let mut depth = 0usize;
        let mut seen = std::collections::HashSet::new();
        let mut current = parent_of.get(id).cloned().flatten();
        while let Some(parent) = current {
            if !seen.insert(parent.clone()) {
                break;
            }
            depth += 1;
            current = parent_of.get(&parent).cloned().flatten();
        }
        depths.insert(id.clone(), depth);
    }
    depths
}

// ---------------------------------------------------------------------
// Export

/// Snapshot the whole owned database to `output_path` with SQLite's
/// online backup API: a consistent point-in-time copy taken while
/// the holder stays open, then published atomically at a new path.
/// The output is a standalone snapshot database (same schema version
/// as the source), suitable for [`import_snapshot`] into another
/// owned store. Refuses while a writer lease is held, when the
/// output names another component's database or the live database,
/// or when the output already exists.
pub fn export_snapshot(
    holder: &StoreHolder,
    output_path: &Path,
) -> PortabilityResult<ExportReport> {
    check_export_output(holder, output_path)?;
    check_writer_lease(holder)?;
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let temp_path = temp_sibling_path(output_path);
    let staging = create_staging_db(&temp_path)?;
    let mut guard = TempExportGuard::new(&staging);
    let mut dest = open_staging_db(&staging)?;
    holder.with_connection(|conn| {
        let backup = rusqlite::backup::Backup::new(conn, &mut dest)?;
        backup.run_to_completion(WHOLE_DATABASE, COPY_RETRY, None)?;
        Ok(())
    })?;
    let session_count: i64 =
        dest.query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))?;
    let message_count: i64 =
        dest.query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))?;
    let schema_version =
        dest.query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
            row.get(0)
        })?;
    dest.close()?;
    sync_file(staging.path())?;
    publish_temp_export(&staging, output_path)?;
    guard.disarm();
    Ok(ExportReport {
        output_path: output_path.to_path_buf(),
        session_count: session_count.max(0) as usize,
        message_count: message_count.max(0) as usize,
        schema_version,
    })
}

/// Whether two captured metadata views still name the same file.
/// On Unix, compares `is_file() && dev && ino` so live WAL writes or
/// checkpoints between `lstat` and `open` do not break online SQLite
/// snapshots, while inode/symlink swaps still fail closed. Elsewhere
/// compares size and modification time.
fn same_source_identity(a: &fs::Metadata, b: &fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        a.is_file() && b.is_file() && a.dev() == b.dev() && a.ino() == b.ino()
    }
    #[cfg(not(unix))]
    {
        a.is_file() && b.is_file() && a.len() == b.len() && a.modified().ok() == b.modified().ok()
    }
}

/// Stream an ordinary file or a staged database. For a live SQLite
/// database use [`snapshot_db_readonly`] to take a snapshot first.
/// Keep the descriptor borrowed from the stream within its lifetime.
pub fn open_backup_source(path: &Path) -> std::io::Result<BackupSource> {
    open_raw(path)
}

pub(crate) fn open_regular_file_no_follow(path: &Path) -> std::io::Result<BackupSource> {
    open_raw(path)
}

/// WAL-safe snapshot of any SQLite database file `src` into a fresh
/// owner-only staged file `dst`, via SQLite's online backup API from
/// a read-only source connection (the Python `_safe_copy_db` shape,
/// `hermes_cli/backup_sqlite.py`). The whole-home backup path
/// (`hermes backup`) snapshots every `*.db` member this way — never
/// a raw copy of the live file plus its `-wal`/`-shm` sidecars —
/// streaming the staged copy into the archive and deleting it after.
///
/// Unlike [`export_snapshot`] this takes no holder and no writer
/// lease. Owning-component discipline is enforced here instead:
/// `src` must lie lexically under `profile_home` with no symlink
/// component (the final component included), its canonical form
/// must stay under the canonical profile home, and the SQLite connection
/// is checked against the validated source (device/inode on Unix). A
/// swapped or symlinked source is
/// refused by name. The Python live database path itself is also
/// refused. Databases named as another component's store are
/// snapshotted too — a profile backup covers every `*.db` it
/// collects that lies inside the profile. `dst` must not exist; it
/// is created `0600` on Unix before SQLite writes its first byte.
/// On failure `dst` (with sidecars) is removed only when this call
/// created it — a pre-existing `dst` is never deleted. Returns the
/// staged file size in bytes.
pub fn snapshot_db_readonly(profile_home: &Path, src: &Path, dst: &Path) -> PortabilityResult<u64> {
    snapshot_db_readonly_checked(profile_home, src, dst, |_| true)
}

/// Snapshot a profile database after checking its metadata against a
/// caller's earlier capture, such as a whole-profile backup walk.
pub fn snapshot_db_readonly_checked(
    profile_home: &Path,
    src: &Path,
    dst: &Path,
    matches_capture: impl FnOnce(&fs::Metadata) -> bool,
) -> PortabilityResult<u64> {
    if is_python_live_db_path(src) {
        return Err(PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "path is the Python live database; Rust owns its own profile DB and imports into it instead",
        });
    }
    if same_path(src, dst) {
        return Err(PortabilityError::RefusedPath {
            path: dst.to_path_buf(),
            reason: "snapshot destination is the source database itself",
        });
    }
    // Owning-component confinement: lexical containment under the
    // profile home with no symlinked component, then canonical
    // containment as a belt-and-braces check.
    let abs_home = absolute_lexical(profile_home);
    let abs_src = absolute_lexical(src);
    let rel = abs_src.strip_prefix(&abs_home).map_err(|_| {
        PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "source is outside the profile home; this helper snapshots only profile-owned databases",
        }
    })?;
    if rel.as_os_str().is_empty() {
        return Err(PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "source is the profile home itself, not a database file",
        });
    }
    if rel
        .components()
        .any(|component| component == std::path::Component::ParentDir)
    {
        return Err(PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "source path contains a parent directory component",
        });
    }
    let mut walked = abs_home;
    for component in rel.components() {
        walked.push(component.as_os_str());
        let meta = fs::symlink_metadata(&walked)?;
        if meta.file_type().is_symlink() {
            return Err(PortabilityError::RefusedPath {
                path: walked,
                reason: "source path contains a symlink component; refusing to snapshot through it",
            });
        }
    }
    let captured = fs::symlink_metadata(&abs_src)?;
    if !captured.is_file() {
        return Err(PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "source is not a regular file",
        });
    }
    if !matches_capture(&captured) {
        return Err(changed_snapshot_source(src));
    }
    let canonical_home = fs::canonicalize(profile_home)?;
    let canonical_src = fs::canonicalize(src)?;
    if is_python_live_db_path(&canonical_src) {
        return Err(PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "source resolves to the Python live database",
        });
    }
    if canonical_src != canonical_home.join(rel) {
        return Err(PortabilityError::RefusedPath {
            path: src.to_path_buf(),
            reason: "source canonical path differs from the validated profile-relative path",
        });
    }
    let mut created_dst = None;
    let mut snapshot = || -> PortabilityResult<u64> {
        // Linux can pin the inode without opening a data handle. Closing a
        // regular descriptor would release any POSIX locks held by SQLite
        // on this inode elsewhere in the process, even on another connection.
        #[cfg(target_os = "linux")]
        let _source_path = {
            use std::os::unix::fs::OpenOptionsExt as _;
            let file = fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_PATH | libc::O_NOFOLLOW)
                .open(&canonical_src)?;
            if !same_source_identity(&captured, &file.metadata()?) {
                return Err(changed_snapshot_source(src));
            }
            file
        };

        let src_conn = open_snapshot_connection(&canonical_src, &captured)?;
        src_conn.busy_timeout(std::time::Duration::from_secs(10))?;
        // Use SQLite's own source handle to validate the file header,
        // including its supported zero-byte, empty-database case.
        src_conn
            .query_row("PRAGMA schema_version", [], |row| row.get::<_, i64>(0))
            .map_err(|err| PortabilityError::InvalidSnapshot {
                path: src.to_path_buf(),
                reason: format!("cannot read SQLite schema: {err}"),
            })?;
        let staging = created_dst.insert(create_staging_db(dst)?);
        let mut dst_conn = open_staging_db(staging)?;
        let backup = rusqlite::backup::Backup::new(&src_conn, &mut dst_conn)?;
        backup.run_to_completion(WHOLE_DATABASE, COPY_RETRY, None)?;
        drop(backup);
        verify_snapshot_source(&src_conn, &canonical_src, &captured)?;
        dst_conn.close()?;
        src_conn.close()?;
        staging.recheck(false)?;
        sync_file(staging.path())?;
        Ok(fs::metadata(staging.path())?.len())
    };
    match snapshot() {
        Ok(size) => Ok(size),
        Err(err) => {
            if let Some(staging) = created_dst
                && let Err(cleanup) = staging
                    .recheck(false)
                    .map_err(|err| err.to_string())
                    .and_then(|_| remove_db_files(staging.path()))
            {
                return Err(PortabilityError::InvalidSnapshot {
                    path: dst.to_path_buf(),
                    reason: format!("{err}. Staging cleanup failed: {cleanup}"),
                });
            }
            Err(err)
        }
    }
}

fn changed_snapshot_source(path: &Path) -> PortabilityError {
    PortabilityError::InvalidSnapshot {
        path: path.to_path_buf(),
        reason: "source changed during backup (file identity mismatch)".to_owned(),
    }
}

fn open_snapshot_connection(
    path: &Path,
    pinned: &fs::Metadata,
) -> PortabilityResult<SqliteConnection> {
    let conn = SqliteConnection::open(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    verify_snapshot_source(&conn, path, pinned)?;
    Ok(conn)
}

fn verify_snapshot_source(
    _conn: &Connection,
    path: &Path,
    pinned: &fs::Metadata,
) -> PortabilityResult<()> {
    if !same_source_identity(pinned, &fs::symlink_metadata(path)?) {
        return Err(changed_snapshot_source(path));
    }
    // Compare SQLite's own open file to the path as well. Linux holds
    // a path descriptor so its inode cannot be recycled mid-snapshot.
    #[cfg(unix)]
    {
        let mut moved = 0;
        _conn.file_control(
            rusqlite::DEFAULT_NAME,
            rusqlite::FileControl::HasMoved(&mut moved),
        )?;
        if moved != 0 || !same_source_identity(pinned, &fs::symlink_metadata(path)?) {
            return Err(changed_snapshot_source(path));
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
#[test]
fn snapshot_connection_must_match_the_pinned_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let first = dir.path().join("first.db");
    let second = dir.path().join("second.db");
    for path in [&first, &second] {
        Connection::open(path)
            .expect("database")
            .execute_batch("CREATE TABLE item(id INTEGER)")
            .expect("seed database");
    }
    let pin = fs::symlink_metadata(&first).expect("source identity");
    let source = open_snapshot_connection(&first, &pin).expect("pinned source");
    assert!(matches!(
        open_snapshot_connection(&second, &pin),
        Err(PortabilityError::InvalidSnapshot { path, .. }) if path == second
    ));

    fs::rename(&first, dir.path().join("moved.db")).expect("move open database");
    fs::rename(&second, &first).expect("replacement database");
    let replacement = fs::symlink_metadata(&first).expect("replacement identity");
    assert!(matches!(
        verify_snapshot_source(&source, &first, &replacement),
        Err(PortabilityError::InvalidSnapshot { path, .. }) if path == first
    ));
}

#[cfg(all(test, unix))]
#[test]
fn backup_source_refuses_a_fifo_without_waiting_for_a_writer() {
    use std::os::unix::ffi::OsStrExt as _;

    let dir = tempfile::tempdir().expect("tempdir");
    let fifo = dir.path().join("backup-input");
    let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).expect("FIFO path");
    // SAFETY: name is a live, NUL-terminated path in this test's temporary directory.
    let rc = unsafe { libc::mkfifo(name.as_ptr(), 0o600) };
    assert_eq!(rc, 0, "create FIFO: {}", std::io::Error::last_os_error());

    let (tx, rx) = std::sync::mpsc::channel();
    let opener =
        std::thread::spawn(move || tx.send(open_backup_source(&fifo)).expect("test receiver"));
    let result = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("opening a non-regular source must return promptly");
    opener.join().expect("backup source opener");
    assert_eq!(
        result.expect_err("FIFO source refused").kind(),
        std::io::ErrorKind::InvalidInput
    );
}

#[cfg(test)]
#[test]
fn snapshot_keeps_existing_destination_sidecars() {
    let dir = tempfile::tempdir().expect("tempdir");
    let source = dir.path().join("source.db");
    Connection::open(&source)
        .expect("database")
        .execute_batch("CREATE TABLE item(id INTEGER)")
        .expect("seed database");
    let destination = dir.path().join("destination.db");
    let sidecar = db_sidecar(&destination, "-wal");
    fs::write(&sidecar, b"existing sidecar").expect("seed sidecar");
    assert!(matches!(
        snapshot_db_readonly(dir.path(), &source, &destination),
        Err(PortabilityError::RefusedPath { path, .. }) if path == sidecar
    ));
    assert!(!destination.exists());
    assert_eq!(fs::read(sidecar).expect("sidecar"), b"existing sidecar");
}

#[cfg(all(test, unix))]
#[test]
fn snapshot_refuses_python_store_through_a_profile_alias() {
    let dir = tempfile::tempdir().expect("tempdir");
    let python = dir.path().join(".hermes");
    fs::create_dir(&python).expect("fixture directory");
    let source = python.join("state.db");
    Connection::open(&source)
        .expect("database")
        .execute_batch("CREATE TABLE item(id INTEGER)")
        .expect("seed database");
    let profile = dir.path().join("profile-link");
    std::os::unix::fs::symlink(&python, &profile).expect("profile alias");
    let destination = dir.path().join("destination.db");
    assert!(matches!(
        snapshot_db_readonly(&profile, &profile.join("state.db"), &destination),
        Err(PortabilityError::RefusedPath { .. })
    ));
    assert!(!destination.exists());
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn online_snapshot_preserves_another_connections_posix_lock() {
    use std::os::fd::AsRawFd as _;

    let dir = tempfile::tempdir().expect("tempdir");
    let source = dir.path().join("source.db");
    let connection = Connection::open(&source).expect("existing connection");
    connection
        .execute_batch(
            "PRAGMA journal_mode = WAL;
         CREATE TABLE item (id INTEGER);
         INSERT INTO item VALUES (7);",
        )
        .expect("WAL database");
    let probe = fs::File::open(&source).expect("lock probe");
    connection
        .execute_batch("BEGIN; SELECT id FROM item;")
        .expect("active read transaction");
    let assert_main_db_locked = || {
        let mut lock = libc::flock {
            l_type: libc::F_WRLCK as libc::c_short,
            l_whence: libc::SEEK_SET as libc::c_short,
            l_start: 0,
            l_len: 0,
            l_pid: 0,
        };
        // SAFETY: probe owns an open fd and lock has the ABI and lifetime
        // expected by F_OFD_GETLK. The query does not acquire a lock.
        let rc = unsafe { libc::fcntl(probe.as_raw_fd(), libc::F_OFD_GETLK, &mut lock) };
        assert_eq!(
            rc,
            0,
            "inspect POSIX locks: {}",
            std::io::Error::last_os_error()
        );
        assert_eq!(lock.l_type, libc::F_RDLCK as libc::c_short);
        assert_eq!(lock.l_pid as u32, std::process::id());
    };
    assert_main_db_locked();
    let destination = dir.path().join("snapshot.db");
    snapshot_db_readonly(dir.path(), &source, &destination).expect("online snapshot");
    assert_main_db_locked();
    let staged = Connection::open(destination).expect("staged copy");
    assert_eq!(
        staged
            .query_row("SELECT id FROM item", [], |row| row.get::<_, i64>(0))
            .expect("read snapshot"),
        7
    );
    connection
        .execute_batch("COMMIT;")
        .expect("end active transaction");
}

/// Snapshot one session and its whole descendant subtree to a fresh
/// owned database at `output_path`: the session rows (parents before
/// children), their referenced `system_prompts`, and every message
/// row, copied by column-name intersection into a SCHEMA35 store
/// created at a temporary sibling path and atomically renamed into
/// place. The live database is only read. Same refusals as
/// [`export_snapshot`]; a missing root session is
/// [`PortabilityError::SessionNotFound`].
pub fn export_subtree(
    holder: &StoreHolder,
    root_session_id: &SessionId,
    output_path: &Path,
) -> PortabilityResult<ExportReport> {
    check_export_output(holder, output_path)?;
    check_writer_lease(holder)?;
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    // Select the lineage and its rows from one snapshot.
    let (subtree_ids, mut sessions, messages, prompts) = holder.with_connection(|conn| {
        let tx = conn.unchecked_transaction()?;
        let ids: Vec<String> = {
            let mut stmt = tx.prepare(
                "WITH RECURSIVE sub(id, depth) AS (
                     SELECT id, 0 FROM sessions WHERE id = ?1
                     UNION ALL
                     SELECT s.id, sub.depth + 1 FROM sessions s
                     JOIN sub ON s.parent_session_id = sub.id
                 ) SELECT id FROM sub ORDER BY depth ASC, id ASC",
            )?;
            let rows = stmt.query_map([root_session_id.as_str()], |row| row.get(0))?;
            rows.collect::<Result<_, _>>()?
        };
        let sessions =
            read_rows_where_in(&tx, "sessions", "id", &ids).map_err(portability_to_store)?;
        let messages = read_rows_where_in(&tx, "messages", "session_id", &ids)
            .map_err(portability_to_store)?;
        let hashes: Vec<String> = sessions
            .iter()
            .filter_map(|row| staged_text(row, "system_prompt_hash"))
            .collect();
        let prompts = read_rows_where_in(&tx, "system_prompts", "hash", &hashes)
            .map_err(portability_to_store)?;
        tx.rollback()?;
        Ok((ids, sessions, messages, prompts))
    })?;
    if subtree_ids.is_empty() {
        return Err(PortabilityError::SessionNotFound {
            session_id: root_session_id.to_string(),
        });
    }
    // The IN reads above do not preserve CTE order; restore
    // parents-first order so the destination's foreign keys hold.
    let order: HashMap<String, usize> = subtree_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id.clone(), index))
        .collect();
    sessions.sort_by_key(|row| {
        staged_text(row, "id")
            .and_then(|id| order.get(&id).copied())
            .unwrap_or(usize::MAX)
    });
    let message_count = messages.len();
    let session_count = sessions.len();
    let temp_path = temp_sibling_path(output_path);
    let staging = create_staging_db(&temp_path)?;
    let mut guard = TempExportGuard::new(&staging);
    let mut dest = open_staging_db(&staging)?;
    initialize_database(&mut dest, &temp_path, None, None)?;
    immediate(&mut dest, |tx| {
        insert_staged_rows(tx, "system_prompts", &prompts, &[], false)
            .map_err(portability_to_store)?;
        insert_staged_rows(tx, "sessions", &sessions, &[], false).map_err(portability_to_store)?;
        insert_staged_rows(tx, "messages", &messages, &[], false).map_err(portability_to_store)?;
        Ok(())
    })?;
    dest.close()?;
    sync_file(staging.path())?;
    publish_temp_export(&staging, output_path)?;
    guard.disarm();
    Ok(ExportReport {
        output_path: output_path.to_path_buf(),
        session_count,
        message_count,
        schema_version: SCHEMA_VERSION,
    })
}

// ---------------------------------------------------------------------
// Import

/// Transaction outcome that is data, not a store failure, so the
/// `run_write` closure can return it without aborting the commit of
/// an otherwise empty transaction.
enum ImportOutcome {
    Done(ImportReport),
    Retired(String),
}

/// Open a snapshot source read-only (never create, never write):
/// `SQLITE_OPEN_READ_ONLY` without `CREATE`.
fn open_snapshot_read_only(path: &Path) -> PortabilityResult<SqliteConnection> {
    let canonical = path.canonicalize()?;
    refuse_unowned_db_path(&canonical)?;
    let conn = SqliteConnection::open(
        &canonical,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )
    .map_err(|err| PortabilityError::InvalidSnapshot {
        path: path.to_path_buf(),
        reason: format!("cannot open read-only: {err}"),
    })?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    Ok(conn)
}

/// Import a whole snapshot database at `source_path` into the holder's
/// owned store, atomically.
///
/// The source is opened read-only and staged in memory; its
/// `schema_version` gates the import (newer than SCHEMA35 is refused,
/// never downgraded). Rows then land in one `BEGIN IMMEDIATE`
/// transaction under a writer lease ([`acquire_writer_lease`]): any
/// failure — a retired-session fence hit, a foreign-key or
/// unique-title violation mid-copy — rolls the whole transaction
/// back, leaving the destination byte-identical. Sessions already
/// present are skipped with their messages; parent edges re-attach
/// only when the parent exists in the destination and closes no
/// cycle (counted as `detached` otherwise). Message rows receive
/// fresh destination ids; all other columns copy by name
/// intersection, so older snapshots import with destination defaults
/// for columns they predate.
pub fn import_snapshot(
    holder: &StoreHolder,
    source_path: &Path,
) -> PortabilityResult<ImportReport> {
    refuse_unowned_db_path(source_path)?;
    if same_path(source_path, holder.path()) {
        return Err(PortabilityError::RefusedPath {
            path: source_path.to_path_buf(),
            reason: "import source is the live database itself",
        });
    }
    if !source_path.exists() {
        return Err(PortabilityError::InvalidSnapshot {
            path: source_path.to_path_buf(),
            reason: "source does not exist".to_string(),
        });
    }
    // Stage + version-gate before any destination write.
    let (sessions, messages, prompts) = {
        let mut conn = open_snapshot_read_only(source_path)?;
        let tx = conn.transaction()?;
        let found: Option<i64> = tx
            .query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
                row.get(0)
            })
            .map(Some)
            .or_else(|err| match err {
                rusqlite::Error::QueryReturnedNoRows => Ok(None),
                rusqlite::Error::SqliteFailure(ffi, _)
                    if ffi.code == rusqlite::ErrorCode::Unknown =>
                {
                    // e.g. "no such table: schema_version" on a foreign file.
                    Err(PortabilityError::InvalidSnapshot {
                        path: source_path.to_path_buf(),
                        reason: format!("missing schema_version table: {err}"),
                    })
                }
                other => Err(other.into()),
            })?;
        let Some(found) = found else {
            return Err(PortabilityError::InvalidSnapshot {
                path: source_path.to_path_buf(),
                reason: "missing schema_version row".to_string(),
            });
        };
        if found > SCHEMA_VERSION {
            return Err(PortabilityError::UnsupportedSchemaVersion {
                found,
                supported: SCHEMA_VERSION,
            });
        }
        let stage = |table: &str| -> PortabilityResult<Vec<StagedRow>> {
            read_rows(&tx, &format!("SELECT * FROM {table}"), &[]).map_err(|err| {
                PortabilityError::InvalidSnapshot {
                    path: source_path.to_path_buf(),
                    reason: format!("cannot stage table {table}: {err}"),
                }
            })
        };
        (
            stage("sessions")?,
            stage("messages")?,
            stage("system_prompts")?,
        )
    };
    // Parents before children inside the transaction's FK checks.
    let depths = session_depths(&sessions);
    let mut ordered_sessions: Vec<StagedRow> = sessions.clone();
    ordered_sessions.sort_by_key(|row| {
        staged_text(row, "id")
            .and_then(|id| depths.get(&id).copied())
            .unwrap_or(0)
    });
    let _lease = acquire_writer_lease(holder.path());
    let outcome = holder.run_write(
        crate::holder::TRANSCRIPT_WRITE_PATIENCE_S,
        |conn| -> crate::StoreResult<ImportOutcome> {
            let map_err = portability_to_store;
            let sqlite = |conn: &Connection,
                          table: &str,
                          rows: &[StagedRow],
                          exclude: &[&str],
                          or_ignore: bool|
             -> crate::StoreResult<usize> {
                insert_staged_rows(conn, table, rows, exclude, or_ignore).map_err(map_err)
            };
            // Retired fence first: nothing is written when it trips.
            for row in &ordered_sessions {
                let Some(session_id) = staged_text(row, "id") else {
                    continue;
                };
                let retired: Option<i64> = conn
                    .query_row(
                        "SELECT 1 FROM state_meta WHERE key = ?1",
                        [format!("{RETIRED_PREFIX}{session_id}")],
                        |r| r.get(0),
                    )
                    .optional()?;
                if retired.is_some() {
                    return Ok(ImportOutcome::Retired(session_id));
                }
            }
            let mut report = ImportReport::default();
            let mut insertable: Vec<StagedRow> = Vec::new();
            let mut imported_set = std::collections::HashSet::new();
            for row in &ordered_sessions {
                let Some(session_id) = staged_text(row, "id") else {
                    continue;
                };
                let exists: Option<i64> = conn
                    .query_row(
                        "SELECT 1 FROM sessions WHERE id = ?1",
                        [session_id.clone()],
                        |r| r.get(0),
                    )
                    .optional()?;
                if exists.is_some() {
                    report.skipped_sessions += 1;
                    report.skipped_ids.push(session_id);
                    continue;
                }
                // Insert parentless first; edges re-attach below once
                // every payload parent exists (Python two-phase).
                let mut staged = row.clone();
                staged_set(&mut staged, "parent_session_id", Value::Null);
                insertable.push(staged);
                imported_set.insert(session_id.clone());
                report.imported_ids.push(session_id);
            }
            report.imported_sessions = insertable.len();
            sqlite(conn, "system_prompts", &prompts, &[], true)?;
            sqlite(conn, "sessions", &insertable, &[], false)?;
            // Messages land for imported sessions only (a skipped
            // session keeps its existing transcript untouched). A
            // message naming a session absent from the payload is
            // staged too: its foreign key fails here and rolls the
            // whole import back rather than landing a partial copy.
            let payload_ids: std::collections::HashSet<String> = ordered_sessions
                .iter()
                .filter_map(|row| staged_text(row, "id"))
                .collect();
            let insertable_messages: Vec<StagedRow> = messages
                .iter()
                .filter(|row| match staged_text(row, "session_id") {
                    Some(sid) if imported_set.contains(&sid) => true,
                    Some(sid) if payload_ids.contains(&sid) => false,
                    _ => true,
                })
                .cloned()
                .collect();
            report.imported_messages =
                sqlite(conn, "messages", &insertable_messages, &["id"], false)?;
            // Re-attach parent edges where the parent now exists and
            // closes no cycle (destination + payload edges).
            let mut parent_of: HashMap<String, Option<String>> = HashMap::new();
            {
                let mut stmt = conn.prepare("SELECT id, parent_session_id FROM sessions")?;
                let rows = stmt.query_map([], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?))
                })?;
                for row in rows {
                    let (id, parent) = row?;
                    parent_of.insert(id, parent);
                }
            }
            for row in &ordered_sessions {
                let (Some(session_id), Some(parent_id)) = (
                    staged_text(row, "id"),
                    staged_text(row, "parent_session_id"),
                ) else {
                    continue;
                };
                if !imported_set.contains(&session_id) {
                    continue;
                }
                let parent_exists = parent_of.contains_key(&parent_id);
                let mut would_cycle = false;
                if parent_exists {
                    let mut seen = std::collections::HashSet::new();
                    let mut current: Option<String> = Some(parent_id.clone());
                    while let Some(node) = current {
                        if node == session_id || !seen.insert(node.clone()) {
                            would_cycle = true;
                            break;
                        }
                        current = parent_of.get(&node).cloned().flatten();
                    }
                }
                if parent_exists && !would_cycle {
                    conn.execute(
                        "UPDATE sessions SET parent_session_id = ?1 WHERE id = ?2",
                        rusqlite::params![parent_id.clone(), session_id.clone()],
                    )?;
                    parent_of.insert(session_id, Some(parent_id));
                } else {
                    report.detached += 1;
                }
            }
            Ok(ImportOutcome::Done(report))
        },
    )?;
    match outcome {
        ImportOutcome::Done(report) => Ok(report),
        ImportOutcome::Retired(session_id) => Err(PortabilityError::RetiredSession { session_id }),
    }
}

// ---------------------------------------------------------------------
// Foreign import: Claude Code + Codex CLI session files

/// One normalized foreign turn. `timestamp` is epoch seconds when
/// the source line carried a parseable timestamp, else `None`
/// (filled at import time; see [`import_foreign_session`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignTurn {
    /// `"user"` or `"assistant"` (foreign parsers emit nothing else).
    pub role: String,
    /// Flattened plain-text content.
    pub content: String,
    /// Epoch-seconds timestamp preserved from the source line.
    pub timestamp: Option<f64>,
}

/// Line accounting for one foreign parse. Malformed lines (invalid
/// JSON, or valid JSON that is not an object) are *counted and
/// reported*, never silently dropped: every input line lands in
/// exactly one bucket.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ForeignParseReport {
    /// Total lines read (including blank lines).
    pub total_lines: usize,
    /// Blank/whitespace-only lines.
    pub blank_lines: usize,
    /// 1-based line numbers that were malformed (unparseable JSON or
    /// a non-object JSON value).
    pub malformed_line_numbers: Vec<usize>,
    /// Valid objects that are not conversation turns and carry no
    /// metadata this importer uses (tool results, reasoning,
    /// developer/system payloads, sidechain/meta rows, …).
    pub non_turn_lines: usize,
    /// Metadata lines consumed (Claude `summary`, Codex
    /// `session_meta`).
    pub meta_lines: usize,
    /// User turns dropped because the text is an injected-context
    /// wrapper tag, not typed input.
    pub wrapper_filtered_lines: usize,
}

/// A parsed foreign session, ready for [`import_foreign_session`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignSession {
    /// Tool slug: `"claude"` or `"codex"` as parsed.
    pub source: String,
    /// Merged user/assistant turns in transcript order.
    pub turns: Vec<ForeignTurn>,
    /// Working directory captured from the source, if any.
    pub cwd: Option<String>,
    /// Title guess: Claude summary line, else first user line.
    pub title_guess: Option<String>,
    /// The foreign tool's own session id, if the file carried one.
    pub foreign_session_id: Option<String>,
    /// File the session was parsed from (provenance path), when read
    /// from disk.
    pub path: Option<PathBuf>,
    /// Line accounting for the parse.
    pub report: ForeignParseReport,
}

/// Outcome of [`import_foreign_session`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignImportOutcome {
    /// Hermes session id holding the imported history.
    pub session_id: SessionId,
    /// `true` when this exact foreign snapshot was already imported
    /// (dedupe hit; nothing new was written).
    pub already_imported: bool,
    /// Turns stored (0 on a dedupe hit).
    pub imported_turns: usize,
}

/// User-message texts that are really injected context wrappers, not
/// typed input (Python `_WRAPPER_TAG_RE` tag list; matching is
/// case-insensitive on the leading `<tag` with a word boundary).
const WRAPPER_TAGS: [&str; 11] = [
    "<user_instructions",
    "<environment_context",
    "<recommended_plugins",
    "<skills_instructions",
    "<permissions_instructions",
    "<permissions-instructions",
    "<turn_context",
    "<command-name",
    "<command-message",
    "<local-command-stdout",
    "<system-reminder",
];

fn is_wrapper_user_text(text: &str) -> bool {
    let trimmed = text.trim_start();
    for tag in WRAPPER_TAGS {
        if trimmed.len() > tag.len() && trimmed[..tag.len()].eq_ignore_ascii_case(tag) {
            let next = trimmed[tag.len()..].chars().next();
            let boundary = match next {
                None => true,
                Some(c) => !c.is_ascii_alphanumeric() && c != '_',
            };
            if boundary {
                return true;
            }
        }
    }
    false
}

/// Days from civil date (Howard Hinnant's algorithm), so ISO-8601
/// timestamps convert to epoch seconds without a date dependency.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parse an ISO-8601 timestamp (`YYYY-MM-DD[T ]HH:MM:SS[.fff]`
/// with `Z` or a `±HH:MM` / `±HHMM` offset; offset optional) to
/// epoch seconds. Returns `None` for anything else — callers treat
/// an unparseable timestamp as absent, never as an error.
pub fn parse_iso8601_epoch(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    let digits = |start: usize, len: usize| -> Option<i64> {
        if start + len > bytes.len() {
            return None;
        }
        let slice = &text[start..start + len];
        if !slice.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        slice.parse::<i64>().ok()
    };
    if bytes.len() < 19 {
        return None;
    }
    let year = digits(0, 4)?;
    if bytes.get(4) != Some(&b'-') {
        return None;
    }
    let month = digits(5, 2)?;
    if bytes.get(7) != Some(&b'-') {
        return None;
    }
    let day = digits(8, 2)?;
    if !matches!(bytes.get(10), Some(b'T') | Some(b't') | Some(b' ')) {
        return None;
    }
    let hour = digits(11, 2)?;
    if bytes.get(13) != Some(&b':') {
        return None;
    }
    let minute = digits(14, 2)?;
    if bytes.get(16) != Some(&b':') {
        return None;
    }
    let second = digits(17, 2)?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let mut index = 19;
    let mut fraction = 0.0f64;
    if bytes.get(index) == Some(&b'.') {
        let start = index + 1;
        let mut end = start;
        while bytes.get(end).is_some_and(|b| b.is_ascii_digit()) {
            end += 1;
        }
        if end == start {
            return None;
        }
        let frac_text = &text[start..end];
        let scale = 10f64.powi(frac_text.len() as i32);
        fraction = frac_text.parse::<f64>().ok()? / scale;
        index = end;
    }
    let mut offset_seconds = 0i64;
    match bytes.get(index) {
        None => {}
        Some(b'Z') | Some(b'z') => {
            index += 1;
        }
        Some(sign @ (b'+' | b'-')) => {
            let sign_value = if *sign == b'-' { -1 } else { 1 };
            let rest = &text[index + 1..];
            let (off_hour, off_minute) = if rest.len() >= 5 && rest.as_bytes().get(2) == Some(&b':')
            {
                (
                    rest[..2].parse::<i64>().ok()?,
                    rest[3..5].parse::<i64>().ok()?,
                )
            } else if rest.len() >= 4 {
                (
                    rest[..2].parse::<i64>().ok()?,
                    rest[2..4].parse::<i64>().ok()?,
                )
            } else {
                return None;
            };
            if off_hour > 23 || off_minute > 59 {
                return None;
            }
            offset_seconds = sign_value * (off_hour * 3600 + off_minute * 60);
            index = text.len();
        }
        _ => return None,
    }
    if index != text.len() {
        return None;
    }
    let days = days_from_civil(year, month, day);
    Some((days * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds) as f64 + fraction)
}

/// Timestamp carried by one foreign JSON line: ISO-8601 string or a
/// finite numeric epoch; anything else is absent.
fn line_timestamp(obj: &serde_json::Value) -> Option<f64> {
    match obj.get("timestamp") {
        Some(serde_json::Value::String(text)) => parse_iso8601_epoch(text.trim()),
        Some(serde_json::Value::Number(number)) => {
            let value = number.as_f64()?;
            value.is_finite().then_some(value)
        }
        _ => None,
    }
}

/// Plain text of one content block (Python `_block_text`): `text` /
/// `input_text` / `output_text` blocks carry their text, a Claude
/// `tool_use` block renders as `[ran tool: <name>]`, an `image`
/// block as `[image]`; tool results, thinking and unknown blocks
/// yield no text.
fn block_text(block: &serde_json::Value) -> String {
    match block {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Object(map) => {
            let block_type = map.get("type").and_then(|v| v.as_str());
            match block_type {
                Some("text") | Some("input_text") | Some("output_text") => map
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string(),
                Some("tool_use") => {
                    let name = map
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|name| !name.is_empty())
                        .unwrap_or("tool");
                    format!("[ran tool: {name}]")
                }
                Some("image") => "[image]".to_string(),
                _ => String::new(),
            }
        }
        _ => String::new(),
    }
}

/// Flatten a message `content` (string or block list) to plain text,
/// joining non-empty stripped block texts with blank lines.
fn flatten_blocks(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(serde_json::Value::Array(blocks)) => blocks
            .iter()
            .map(|block| block_text(block).trim().to_string())
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    }
}

enum TurnDisposition {
    Turn(ForeignTurn),
    Wrapper,
    NotTurn,
}

/// Normalize one foreign message object into a turn (Python
/// `_message_turn`): only `user`/`assistant` roles with non-empty
/// flattened text import; injected-context wrapper user texts are
/// reported distinctly so the caller can count them.
fn message_turn(message: &serde_json::Value, timestamp: Option<f64>) -> TurnDisposition {
    let Some(role) = message.get("role").and_then(|v| v.as_str()) else {
        return TurnDisposition::NotTurn;
    };
    if role != "user" && role != "assistant" {
        return TurnDisposition::NotTurn;
    }
    let text = flatten_blocks(message.get("content"));
    if text.is_empty() {
        return TurnDisposition::NotTurn;
    }
    if role == "user" && is_wrapper_user_text(&text) {
        return TurnDisposition::Wrapper;
    }
    TurnDisposition::Turn(ForeignTurn {
        role: role.to_string(),
        content: text,
        timestamp,
    })
}

/// Merge consecutive same-role turns into blank-line-joined single
/// turns (the merged turn keeps the first turn's timestamp) and
/// guarantee strict alternation starting from `user`: a leading
/// assistant turn gets the minimal user stub, timestamped with the
/// first turn's (Python `_merge_turns`).
fn merge_turns(raw_turns: Vec<ForeignTurn>) -> Vec<ForeignTurn> {
    let mut merged: Vec<ForeignTurn> = Vec::new();
    for turn in raw_turns {
        let text = turn.content.trim();
        if text.is_empty() {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && last.role == turn.role
        {
            last.content = format!("{}\n\n{text}", last.content);
        } else {
            merged.push(ForeignTurn {
                role: turn.role,
                content: text.to_string(),
                timestamp: turn.timestamp,
            });
        }
    }
    if merged
        .first()
        .is_some_and(|first| first.role == "assistant")
    {
        let stamp = merged[0].timestamp;
        merged.insert(
            0,
            ForeignTurn {
                role: "user".to_string(),
                content: "(imported conversation begins with an assistant reply)".to_string(),
                timestamp: stamp,
            },
        );
    }
    merged
}

fn first_user_line(turns: &[ForeignTurn]) -> Option<String> {
    for turn in turns {
        if turn.role == "user" {
            let line = turn.content.trim().lines().next().unwrap_or("").trim();
            if !line.is_empty() {
                return Some(line.chars().take(120).collect());
            }
        }
    }
    None
}

/// Iterate JSONL text once, classifying every line as blank,
/// malformed (with its 1-based line number), or a parsed JSON
/// object, so callers can account for each line exactly once.
struct JsonlLines<'a> {
    lines: std::str::Lines<'a>,
    next_number: usize,
}

impl<'a> JsonlLines<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            lines: text.lines(),
            next_number: 0,
        }
    }
}

enum JsonlClass {
    Blank,
    Malformed(usize),
    Object(serde_json::Value),
}

impl Iterator for JsonlLines<'_> {
    type Item = JsonlClass;

    fn next(&mut self) -> Option<Self::Item> {
        let line = self.lines.next()?;
        self.next_number += 1;
        let number = self.next_number;
        if line.trim().is_empty() {
            return Some(JsonlClass::Blank);
        }
        match serde_json::from_str::<serde_json::Value>(line) {
            Ok(value @ serde_json::Value::Object(_)) => Some(JsonlClass::Object(value)),
            _ => Some(JsonlClass::Malformed(number)),
        }
    }
}

fn finish_parse(
    source: &str,
    raw_turns: Vec<ForeignTurn>,
    cwd: Option<String>,
    session_id: Option<String>,
    title: Option<String>,
    path: Option<PathBuf>,
    report: ForeignParseReport,
) -> ForeignSession {
    let turns = merge_turns(raw_turns);
    let title_guess = title.or_else(|| first_user_line(&turns));
    ForeignSession {
        source: source.to_string(),
        turns,
        cwd,
        title_guess,
        foreign_session_id: session_id,
        path,
        report,
    }
}

/// Parse one Claude Code session JSONL document (the on-disk shape
/// under `~/.claude/projects/*/*.jsonl`): `user`/`assistant` rows
/// carrying a `message` object import as turns; `summary` rows set
/// the title; sidechain/meta rows are skipped. Pure text-in
/// function — malformed lines never panic and are counted.
pub fn parse_claude_session_str(text: &str) -> ForeignSession {
    let mut report = ForeignParseReport::default();
    let mut raw_turns = Vec::new();
    let mut cwd: Option<String> = None;
    let mut summary: Option<String> = None;
    let mut session_id: Option<String> = None;
    for class in JsonlLines::new(text) {
        match class {
            JsonlClass::Blank => {
                report.total_lines += 1;
                report.blank_lines += 1;
            }
            JsonlClass::Malformed(number) => {
                report.total_lines += 1;
                report.malformed_line_numbers.push(number);
            }
            JsonlClass::Object(obj) => {
                report.total_lines += 1;
                let obj_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if obj_type == "summary" {
                    report.meta_lines += 1;
                    if let Some(s) = obj.get("summary").and_then(|v| v.as_str())
                        && !s.trim().is_empty()
                    {
                        summary = Some(s.trim().to_string());
                    }
                } else if (obj_type == "user" || obj_type == "assistant")
                    && obj.get("isSidechain").and_then(|v| v.as_bool()) != Some(true)
                    && obj.get("isMeta").and_then(|v| v.as_bool()) != Some(true)
                {
                    if cwd.is_none()
                        && let Some(value) = obj.get("cwd").and_then(|v| v.as_str())
                    {
                        cwd = Some(value.to_string());
                    }
                    if session_id.is_none()
                        && let Some(value) = obj.get("sessionId").and_then(|v| v.as_str())
                    {
                        session_id = Some(value.to_string());
                    }
                    let timestamp = line_timestamp(&obj);
                    match obj.get("message") {
                        Some(message) => match message_turn(message, timestamp) {
                            TurnDisposition::Turn(turn) => raw_turns.push(turn),
                            TurnDisposition::Wrapper => {
                                report.wrapper_filtered_lines += 1;
                            }
                            TurnDisposition::NotTurn => {
                                report.non_turn_lines += 1;
                            }
                        },
                        None => {
                            report.non_turn_lines += 1;
                        }
                    }
                } else {
                    report.non_turn_lines += 1;
                }
            }
        }
    }
    finish_parse("claude", raw_turns, cwd, session_id, summary, None, report)
}

/// Parse one Codex CLI rollout JSONL document (`rollout-*.jsonl`):
/// `session_meta` rows carry cwd/session id; `response_item` rows
/// with a `message` payload import as turns (developer/system
/// payloads skipped by role); tool-call payloads become assistant
/// `[ran tool: …]` turns. Pure text-in function — malformed lines
/// never panic and are counted.
pub fn parse_codex_session_str(text: &str) -> ForeignSession {
    let mut report = ForeignParseReport::default();
    let mut raw_turns = Vec::new();
    let mut cwd: Option<String> = None;
    let mut session_id: Option<String> = None;
    for class in JsonlLines::new(text) {
        match class {
            JsonlClass::Blank => {
                report.total_lines += 1;
                report.blank_lines += 1;
            }
            JsonlClass::Malformed(number) => {
                report.total_lines += 1;
                report.malformed_line_numbers.push(number);
            }
            JsonlClass::Object(obj) => {
                report.total_lines += 1;
                let obj_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let timestamp = line_timestamp(&obj);
                match obj.get("payload") {
                    Some(payload @ serde_json::Value::Object(_)) => {
                        if obj_type == "session_meta" {
                            report.meta_lines += 1;
                            if let Some(value) = payload.get("cwd").and_then(|v| v.as_str()) {
                                cwd = Some(value.to_string());
                            }
                            if let Some(value) = payload
                                .get("session_id")
                                .or_else(|| payload.get("id"))
                                .and_then(|v| v.as_str())
                            {
                                session_id = Some(value.to_string());
                            }
                        } else if obj_type == "response_item" {
                            let payload_type =
                                payload.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            if payload_type == "message" {
                                match message_turn(payload, timestamp) {
                                    TurnDisposition::Turn(turn) => raw_turns.push(turn),
                                    TurnDisposition::Wrapper => {
                                        report.wrapper_filtered_lines += 1;
                                    }
                                    TurnDisposition::NotTurn => {
                                        report.non_turn_lines += 1;
                                    }
                                }
                            } else if matches!(
                                payload_type,
                                "custom_tool_call" | "function_call" | "local_shell_call"
                            ) {
                                let name = payload
                                    .get("name")
                                    .or_else(|| payload.get("tool"))
                                    .and_then(|v| v.as_str())
                                    .filter(|name| !name.is_empty())
                                    .unwrap_or("tool");
                                raw_turns.push(ForeignTurn {
                                    role: "assistant".to_string(),
                                    content: format!("[ran tool: {name}]"),
                                    timestamp,
                                });
                            } else {
                                report.non_turn_lines += 1;
                            }
                        } else {
                            report.non_turn_lines += 1;
                        }
                    }
                    _ => {
                        report.non_turn_lines += 1;
                    }
                }
            }
        }
    }
    finish_parse("codex", raw_turns, cwd, session_id, None, None, report)
}

/// Read and parse one foreign session file (`"claude"` or `"codex"`)
/// as JSON text — never as SQLite. Refuses paths named as another
/// component's database before reading; a missing file is
/// [`PortabilityError::InvalidSnapshot`]. Undecodable bytes are
/// replaced lossily (Python opens with `errors="replace"`), so a
/// corrupt byte degrades one line's content instead of failing the
/// whole parse.
pub fn parse_foreign_file(source: &str, path: &Path) -> PortabilityResult<ForeignSession> {
    refuse_unowned_db_path(path)?;
    let normalized = source.trim().to_ascii_lowercase();
    if normalized != "claude" && normalized != "codex" {
        return Err(PortabilityError::UnknownForeignSource {
            foreign_source: source.to_string(),
        });
    }
    let invalid = |err| PortabilityError::InvalidSnapshot {
        path: path.to_path_buf(),
        reason: format!("cannot read foreign session file: {err}"),
    };
    let mut bytes = Vec::new();
    open_raw(path)
        .map_err(invalid)?
        .read_to_end(&mut bytes)
        .map_err(invalid)?;
    let text_owned = String::from_utf8_lossy(&bytes).into_owned();
    let text = text_owned.strip_prefix('\u{feff}').unwrap_or(&text_owned);
    let mut parsed = if normalized == "claude" {
        parse_claude_session_str(text)
    } else {
        parse_codex_session_str(text)
    };
    parsed.path = Some(path.to_path_buf());
    Ok(parsed)
}

/// Tool slug → stored `sessions.source` / provenance tool name
/// (Python `_SOURCE_DB_NAMES`).
fn foreign_tool_name(source: &str) -> String {
    match source {
        "claude" => "claude-code".to_string(),
        "codex" => "codex-cli".to_string(),
        other => other.to_string(),
    }
}

fn foreign_source_label(source: &str) -> &'static str {
    match source {
        "claude" => "Claude Code",
        "codex" => "Codex CLI",
        _ => "foreign agent",
    }
}

/// Resolve every turn's timestamp for storage: preserved timestamps
/// pass through; missing ones carry forward the previous turn's
/// resolved value, leading gaps take the first known timestamp, and
/// a fully undated history takes the import time. Transcript order
/// is by insertion id regardless of clock values.
fn resolve_turn_timestamps(turns: &[ForeignTurn]) -> Vec<f64> {
    let first_known = turns.iter().find_map(|turn| turn.timestamp);
    let fallback = first_known.unwrap_or_else(now_epoch);
    let mut resolved = Vec::with_capacity(turns.len());
    let mut carry = fallback;
    for turn in turns {
        if let Some(timestamp) = turn.timestamp
            && timestamp.is_finite()
        {
            carry = timestamp;
        }
        resolved.push(carry);
    }
    resolved
}

enum ForeignOutcome {
    Imported { session_id: SessionId, turns: usize },
    AlreadyImported(SessionId),
    Retired(String),
}

/// Import a parsed foreign session into the holder's owned store in
/// one transaction under a writer lease ([`acquire_writer_lease`]).
///
/// A fresh session id is minted; the row lands with
/// `source = "claude-code"` / `"codex-cli"`, a title of the form
/// `Imported from <Tool>: <first user line>` (suffixed on collision,
/// since titles are unique), the parsed `cwd`, and `origin_json`
/// provenance `{"imported_from": {tool, path, foreign_session_id}}`.
/// Re-importing the same foreign snapshot (same tool + foreign id,
/// else same path) returns the existing session with
/// `already_imported = true` and writes nothing. Turns with no
/// timestamp carry forward the previous turn's (see
/// `resolve_turn_timestamps`). An empty turn list is
/// [`PortabilityError::ForeignNoTurns`].
pub fn import_foreign_session(
    holder: &StoreHolder,
    parsed: &ForeignSession,
) -> PortabilityResult<ForeignImportOutcome> {
    if parsed.turns.is_empty() {
        return Err(PortabilityError::ForeignNoTurns {
            foreign_source: parsed.source.clone(),
        });
    }
    let tool = foreign_tool_name(&parsed.source);
    let label = foreign_source_label(&parsed.source);
    let origin_path = parsed
        .path
        .as_ref()
        .map(|path| path.display().to_string())
        .filter(|path| !path.is_empty())
        .unwrap_or_default();
    let foreign_id = parsed.foreign_session_id.clone().unwrap_or_default();
    let timestamps = resolve_turn_timestamps(&parsed.turns);
    let started_at = timestamps.first().copied().unwrap_or_else(now_epoch);
    let first_user = parsed
        .title_guess
        .clone()
        .or_else(|| first_user_line(&parsed.turns))
        .unwrap_or_else(|| {
            parsed.path.as_ref().map_or_else(
                || "imported session".to_string(),
                |path| {
                    path.file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "imported session".to_string())
                },
            )
        });
    let base_title = if first_user.chars().count() > 60 {
        let truncated: String = first_user.chars().take(59).collect();
        format!("Imported from {label}: {truncated}\u{2026}")
    } else {
        format!("Imported from {label}: {first_user}")
    };
    let new_id = SessionId::new(Uuid::new_v4().to_string());
    let origin_json = serde_json::json!({
        "imported_from": {
            "tool": tool,
            "path": origin_path,
            "foreign_session_id": if foreign_id.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::String(foreign_id.clone())
            },
        }
    })
    .to_string();
    let turns: Vec<(String, String, f64)> = parsed
        .turns
        .iter()
        .zip(timestamps.iter())
        .map(|(turn, timestamp)| (turn.role.clone(), turn.content.clone(), *timestamp))
        .collect();
    let cwd = parsed.cwd.clone();
    let _lease = acquire_writer_lease(holder.path());
    let outcome = holder.run_write(
        crate::holder::TRANSCRIPT_WRITE_PATIENCE_S,
        |conn| -> crate::StoreResult<ForeignOutcome> {
            // Dedupe on provenance (Python `_find_foreign_import_on_conn`).
            {
                let mut stmt = conn.prepare(
                    "SELECT id, origin_json FROM sessions \
                     WHERE source = ?1 AND origin_json IS NOT NULL",
                )?;
                let rows = stmt.query_map([tool.as_str()], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
                })?;
                for row in rows {
                    let (existing_id, origin) = row?;
                    let Some(origin) = origin else { continue };
                    let Ok(value) = serde_json::from_str::<serde_json::Value>(&origin) else {
                        continue;
                    };
                    let Some(imported) = value.get("imported_from") else {
                        continue;
                    };
                    if imported.get("tool").and_then(|v| v.as_str()) != Some(tool.as_str()) {
                        continue;
                    }
                    let imported_foreign = imported
                        .get("foreign_session_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let imported_path = imported
                        .get("path")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let same = if !foreign_id.is_empty() {
                        foreign_id == imported_foreign
                    } else {
                        !origin_path.is_empty() && origin_path == imported_path
                    };
                    if same {
                        return Ok(ForeignOutcome::AlreadyImported(SessionId::new(existing_id)));
                    }
                }
            }
            // The minted id must not sit under the retired fence.
            let retired: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM state_meta WHERE key = ?1",
                    [format!("{RETIRED_PREFIX}{new_id}")],
                    |r| r.get(0),
                )
                .optional()?;
            if retired.is_some() {
                return Ok(ForeignOutcome::Retired(new_id.to_string()));
            }
            // Titles are unique within a profile; suffix a collision.
            let mut title = base_title.clone();
            let title_taken: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM sessions WHERE title = ?1",
                    [title.clone()],
                    |r| r.get(0),
                )
                .optional()?;
            if title_taken.is_some() {
                let suffix: String = new_id
                    .as_str()
                    .chars()
                    .rev()
                    .take(12)
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect();
                title = format!("{base_title} ({suffix})");
            }
            conn.execute(
                "INSERT INTO sessions (id, source, title, cwd, origin_json, started_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![new_id.as_str(), tool, title, cwd, origin_json, started_at,],
            )?;
            for (role, content, timestamp) in &turns {
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp, observed, \
                     _compressed_summary, active) VALUES (?1, ?2, ?3, ?4, 0, 0, 1)",
                    rusqlite::params![new_id.as_str(), role, content, timestamp],
                )?;
            }
            conn.execute(
                "UPDATE sessions SET message_count = ?1 WHERE id = ?2",
                rusqlite::params![turns.len() as i64, new_id.as_str()],
            )?;
            Ok(ForeignOutcome::Imported {
                session_id: new_id.clone(),
                turns: turns.len(),
            })
        },
    )?;
    match outcome {
        ForeignOutcome::Imported { session_id, turns } => Ok(ForeignImportOutcome {
            session_id,
            already_imported: false,
            imported_turns: turns,
        }),
        ForeignOutcome::AlreadyImported(session_id) => Ok(ForeignImportOutcome {
            session_id,
            already_imported: true,
            imported_turns: 0,
        }),
        ForeignOutcome::Retired(session_id) => Err(PortabilityError::RetiredSession { session_id }),
    }
}

#[cfg(test)]
#[test]
fn export_publishes_by_rename_where_hard_links_are_unsupported() {
    for refusal in [
        std::io::ErrorKind::Unsupported,
        std::io::ErrorKind::PermissionDenied,
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let temp = dir.path().join("export.tmp");
        let output = dir.path().join("export.db");
        fs::write(&temp, b"snapshot").expect("staged export");

        publish_linked_or_reserved(&temp, &output, |_, _| Err(refusal.into()))
            .expect("fallback publishes");
        assert_eq!(fs::read(&output).expect("published"), b"snapshot");
        assert!(!temp.exists(), "staging file moved into place");
    }
}

#[cfg(test)]
#[test]
fn export_fallback_never_overwrites_an_existing_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    let temp = dir.path().join("export.tmp");
    let output = dir.path().join("export.db");
    fs::write(&temp, b"snapshot").expect("staged export");
    fs::write(&output, b"keep me").expect("existing output");

    let result = publish_linked_or_reserved(&temp, &output, |_, _| {
        Err(std::io::ErrorKind::Unsupported.into())
    });
    assert!(
        matches!(&result, Err(PortabilityError::OutputExists { path }) if *path == output),
        "{result:?}"
    );
    assert_eq!(fs::read(&output).expect("untouched"), b"keep me");
    assert_eq!(fs::read(&temp).expect("staging kept"), b"snapshot");
}

#[cfg(test)]
#[test]
fn export_link_failures_other_than_unsupported_are_reported() {
    let dir = tempfile::tempdir().expect("tempdir");
    let temp = dir.path().join("export.tmp");
    let output = dir.path().join("export.db");
    fs::write(&temp, b"snapshot").expect("staged export");

    let result = publish_linked_or_reserved(&temp, &output, |_, _| {
        Err(std::io::Error::other("disk on fire"))
    });
    assert!(
        matches!(&result, Err(PortabilityError::Io(err)) if err.to_string() == "disk on fire"),
        "{result:?}"
    );
    assert!(!output.exists());
    assert!(temp.exists());
}
