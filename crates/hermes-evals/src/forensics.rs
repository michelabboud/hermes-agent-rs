//! Read-only forensics over operator-supplied `state.db` snapshot
//! **copies**.
//!
//! Database ownership rule (hard constraint): this module never
//! opens a live profile database. The only files it opens are
//! snapshot copies that already sit inside a caller-provided work
//! directory, and it opens them with
//! `SQLITE_OPEN_READ_ONLY` (plus `PRAGMA query_only`). The copy
//! helper ([`copy_snapshot`]) is a plain byte copy: it never opens
//! the source as SQLite, because judging the source's consistency
//! is the operator's job (see its docs).
//!
//! Path rule, enforced by [`validate_snapshot_path`] on the
//! canonicalized (symlink-resolved) path, in this order:
//!
//! 1. **Live names at profile-home depth are refused**
//!    ([`ForensicsError::LiveProfileDatabase`]): a file named
//!    `state.db` (or its `-wal`/`-shm`/`-journal` sidecars) whose
//!    parent directory is named `.hermes`, or whose grandparent
//!    chain is `.hermes/profiles/<name>`.
//! 2. **Any path inside a `.hermes` profile home is refused**
//!    ([`ForensicsError::InsideProfileHome`]): any path component
//!    equal to `.hermes`.
//! 3. **The copy must live inside the caller-provided work dir**
//!    ([`ForensicsError::OutsideWorkDir`]).
//!
//! A snapshot named `state.db` directly inside the work dir (or in
//! a subdirectory of it) is allowed: depth, not the name alone,
//! marks a live profile database.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use rusqlite::{Connection, OpenFlags};
use serde::Serialize;

/// File names that mark a live profile database at profile depth.
pub const LIVE_DB_NAMES: [&str; 4] = [
    "state.db",
    "state.db-wal",
    "state.db-shm",
    "state.db-journal",
];

/// Role bucket used when a message row has a NULL role.
pub const NULL_ROLE: &str = "(null)";

/// Forensics failures. Paths in messages are operator-supplied
/// locations only; no file contents are ever included.
#[derive(Debug, thiserror::Error)]
pub enum ForensicsError {
    /// Snapshot (or work dir) does not exist.
    #[error("path does not exist: {path}")]
    NotFound {
        /// Missing path.
        path: PathBuf,
    },
    /// Path exists but is not a regular file / directory as needed.
    #[error("path is not a regular file: {path}")]
    NotAFile {
        /// Offending path.
        path: PathBuf,
    },
    /// Canonical snapshot path escapes the work directory.
    #[error("snapshot {path} is outside work directory {work_dir}")]
    OutsideWorkDir {
        /// Canonical snapshot path.
        path: PathBuf,
        /// Canonical work directory.
        work_dir: PathBuf,
    },
    /// Snapshot path sits inside a `.hermes` profile home.
    #[error("refusing to open live profile path (inside .hermes home): {path}")]
    InsideProfileHome {
        /// Canonical snapshot path.
        path: PathBuf,
    },
    /// Live database name at profile-home depth.
    #[error("refusing to open live profile database at profile depth: {path}")]
    LiveProfileDatabase {
        /// Canonical snapshot path.
        path: PathBuf,
    },
    /// Destination name for `copy_snapshot` is not a plain file name.
    #[error("snapshot destination must be a plain file name: {name}")]
    InvalidDestName {
        /// Supplied destination name.
        name: String,
    },
    /// Copy source and destination are the same file.
    #[error("snapshot source and destination are the same file: {path}")]
    SamePath {
        /// The shared path.
        path: PathBuf,
    },
    /// Required tables/columns are absent from the snapshot.
    #[error("snapshot schema is missing required objects: {}", missing.join(", "))]
    MissingSchema {
        /// Missing `table` or `table.column` names.
        missing: Vec<String>,
    },
    /// SQLite rejected the snapshot (corrupt, locked, not a DB…).
    #[error("snapshot query failed: {0}")]
    Sqlite(String),
    /// Filesystem failure while copying/inspecting.
    #[error("snapshot io failed: {0}")]
    Io(String),
}

/// Per-session forensics extracted from one snapshot copy.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SessionForensics {
    /// Session id (`sessions.id`).
    pub session_id: String,
    /// Session source column, when the snapshot carries one.
    pub source: Option<String>,
    /// Session start time (epoch seconds), when recorded.
    pub started_at: Option<f64>,
    /// Parent session id, when the column exists and is non-NULL.
    pub parent_session_id: Option<String>,
    /// Messages attributed to this session.
    pub message_count: u64,
    /// Role -> count histogram for this session's messages.
    pub role_histogram: BTreeMap<String, u64>,
}

/// Aggregate forensics over one snapshot copy.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ForensicsReport {
    /// Snapshot file name (basename only; the copy location is the
    /// caller's work dir, not data worth leaking into reports).
    pub snapshot_file_name: String,
    /// Total sessions in the snapshot.
    pub total_sessions: usize,
    /// Total messages in the snapshot (including orphans).
    pub total_messages: u64,
    /// Messages whose `session_id` matches no session row (or NULL).
    pub orphan_messages: u64,
    /// Per-session detail, sorted by session id. Includes sessions
    /// with zero messages.
    pub sessions: Vec<SessionForensics>,
}

fn has_hermes_component(path: &Path) -> bool {
    path.components()
        .any(|c| matches!(c, Component::Normal(name) if name == ".hermes"))
}

fn is_live_at_profile_depth(path: &Path) -> bool {
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if !LIVE_DB_NAMES.contains(&file_name) {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let parent_name = parent.file_name().and_then(|n| n.to_str());
    if parent_name == Some(".hermes") {
        return true;
    }
    // <root>/.hermes/profiles/<name>/state.db
    if parent_name.is_some()
        && let Some(profiles) = parent.parent()
        && profiles.file_name().and_then(|n| n.to_str()) == Some("profiles")
        && let Some(root) = profiles.parent()
    {
        return root.file_name().and_then(|n| n.to_str()) == Some(".hermes");
    }
    false
}

fn canonicalize_existing(path: &Path) -> Result<PathBuf, ForensicsError> {
    std::fs::canonicalize(path).map_err(|_| ForensicsError::NotFound {
        path: path.to_path_buf(),
    })
}

/// Validate that `snapshot` may be opened for forensics: it must
/// exist, not be a live profile database (see module docs for the
/// exact rule), and canonicalize inside `work_dir`. Returns the
/// canonical snapshot path.
pub fn validate_snapshot_path(snapshot: &Path, work_dir: &Path) -> Result<PathBuf, ForensicsError> {
    let work_canonical = canonicalize_existing(work_dir)?;
    if !work_canonical.is_dir() {
        return Err(ForensicsError::NotAFile {
            path: work_dir.to_path_buf(),
        });
    }
    let canonical = canonicalize_existing(snapshot)?;
    if is_live_at_profile_depth(&canonical) {
        return Err(ForensicsError::LiveProfileDatabase { path: canonical });
    }
    if has_hermes_component(&canonical) || has_hermes_component(&work_canonical) {
        return Err(ForensicsError::InsideProfileHome { path: canonical });
    }
    if !canonical.starts_with(&work_canonical) {
        return Err(ForensicsError::OutsideWorkDir {
            path: canonical,
            work_dir: work_canonical,
        });
    }
    if !canonical.is_file() {
        return Err(ForensicsError::NotAFile { path: canonical });
    }
    Ok(canonical)
}

/// Copy `source` (plain file bytes) into `work_dir` under the
/// plain file name `dest_name`, returning the destination path.
///
/// # Operator responsibility — read before calling
///
/// This helper **never opens `source` as a database** and performs
/// no consistency check: it is exactly `fs::copy` (via a temp file
/// in the destination directory, then rename). A live WAL-mode
/// `state.db` copied file-bytes-only can be torn or stale (recent
/// commits may sit in `-wal`). The operator must supply a
/// **consistent snapshot** — e.g. produced by SQLite's online
/// backup API, `VACUUM INTO`, or a copy taken after checkpointing
/// with the writer stopped — and pass that file as `source`.
/// Forensics then opens only the destination copy, read-only.
///
/// `work_dir` is created if missing. It must not sit inside a
/// `.hermes` profile home, and `dest_name` must be a plain file
/// name (no separators, no `..`).
pub fn copy_snapshot(
    source: &Path,
    work_dir: &Path,
    dest_name: &str,
) -> Result<PathBuf, ForensicsError> {
    let dest_path = Path::new(dest_name);
    let is_plain_name = dest_path.parent().is_none_or(|p| p.as_os_str().is_empty())
        && dest_path.file_name().and_then(|n| n.to_str()) == Some(dest_name)
        && !dest_name.is_empty()
        && dest_name != "."
        && dest_name != "..";
    if !is_plain_name {
        return Err(ForensicsError::InvalidDestName {
            name: dest_name.to_string(),
        });
    }
    std::fs::create_dir_all(work_dir)
        .map_err(|e| ForensicsError::Io(format!("create work dir {}: {e}", work_dir.display())))?;
    let work_canonical = canonicalize_existing(work_dir)?;
    if has_hermes_component(&work_canonical) {
        return Err(ForensicsError::InsideProfileHome {
            path: work_canonical,
        });
    }
    let source_canonical = canonicalize_existing(source)?;
    if !source_canonical.is_file() {
        return Err(ForensicsError::NotAFile {
            path: source_canonical,
        });
    }
    let dest = work_canonical.join(dest_name);
    if dest == source_canonical {
        return Err(ForensicsError::SamePath { path: dest });
    }
    let temp = work_canonical.join(format!(".{dest_name}.tmp-copy"));
    std::fs::copy(&source_canonical, &temp).map_err(|e| {
        ForensicsError::Io(format!(
            "copy {} -> {}: {e}",
            source_canonical.display(),
            temp.display()
        ))
    })?;
    std::fs::rename(&temp, &dest)
        .map_err(|e| ForensicsError::Io(format!("finalize snapshot {}: {e}", dest.display())))?;
    Ok(dest)
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>, ForensicsError> {
    // `table` only ever comes from our own literals below.
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
    let mut columns = HashSet::new();
    for row in rows {
        let name = row.map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
        columns.insert(name);
    }
    Ok(columns)
}

fn open_read_only(path: &Path) -> Result<Connection, ForensicsError> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
    // Belt and braces: the driver-level READ_ONLY flag is the real
    // guarantee; query_only also blocks accidental writes through
    // any future code path in this module.
    conn.pragma_update(None, "query_only", "ON")
        .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
    Ok(conn)
}

/// Extract session/message counts and per-session role histograms
/// from the snapshot copy at `snapshot`, which must validate
/// against `work_dir` (see [`validate_snapshot_path`]). Opens the
/// copy read-only; the file's bytes are never modified.
pub fn extract_forensics(
    snapshot: &Path,
    work_dir: &Path,
) -> Result<ForensicsReport, ForensicsError> {
    let canonical = validate_snapshot_path(snapshot, work_dir)?;
    let conn = open_read_only(&canonical)?;

    let session_columns = table_columns(&conn, "sessions")?;
    let message_columns = table_columns(&conn, "messages")?;
    let mut missing: Vec<String> = Vec::new();
    if session_columns.is_empty() {
        missing.push("sessions".into());
    } else if !session_columns.contains("id") {
        missing.push("sessions.id".into());
    }
    if message_columns.is_empty() {
        missing.push("messages".into());
    } else {
        if !message_columns.contains("session_id") {
            missing.push("messages.session_id".into());
        }
        if !message_columns.contains("role") {
            missing.push("messages.role".into());
        }
    }
    if !missing.is_empty() {
        return Err(ForensicsError::MissingSchema { missing });
    }

    // Optional session columns are read only when present, so
    // minimal snapshots (id-only sessions) still forensic cleanly.
    let mut select = String::from("SELECT id");
    if session_columns.contains("source") {
        select.push_str(", source");
    }
    if session_columns.contains("started_at") {
        select.push_str(", started_at");
    }
    if session_columns.contains("parent_session_id") {
        select.push_str(", parent_session_id");
    }
    select.push_str(" FROM sessions");

    let mut sessions: HashMap<String, SessionForensics> = HashMap::new();
    {
        let mut stmt = conn
            .prepare(&select)
            .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
        let column_count = stmt.column_count();
        let rows = stmt
            .query_map([], |row| {
                let mut record = SessionForensics {
                    session_id: row.get::<_, Option<String>>(0)?.unwrap_or_default(),
                    ..SessionForensics::default()
                };
                let mut index = 1usize;
                if session_columns.contains("source") {
                    record.source = row.get(index)?;
                    index += 1;
                }
                if session_columns.contains("started_at") {
                    record.started_at = row.get(index)?;
                    index += 1;
                }
                if session_columns.contains("parent_session_id") {
                    record.parent_session_id = row.get(index)?;
                    index += 1;
                }
                let _ = (column_count, index);
                Ok(record)
            })
            .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
        for row in rows {
            let record = row.map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
            // Duplicate ids cannot occur under a PRIMARY KEY, and a
            // snapshot without one keeps the last row deterministically
            // overwritten below by message aggregation order — merge
            // counts rather than dropping data.
            sessions
                .entry(record.session_id.clone())
                .and_modify(|existing| {
                    if existing.source.is_none() {
                        existing.source = record.source.clone();
                    }
                    if existing.started_at.is_none() {
                        existing.started_at = record.started_at;
                    }
                    if existing.parent_session_id.is_none() {
                        existing.parent_session_id = record.parent_session_id.clone();
                    }
                })
                .or_insert(record);
        }
    }

    let mut total_messages: u64 = 0;
    let mut orphan_messages: u64 = 0;
    {
        let mut stmt = conn
            .prepare(
                "SELECT session_id, role, COUNT(*) FROM messages \
                 GROUP BY session_id, role",
            )
            .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, Option<String>>(0)?,
                    row.get::<_, Option<String>>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
        for row in rows {
            let (session_id, role, count) =
                row.map_err(|e| ForensicsError::Sqlite(e.to_string()))?;
            // COUNT(*) from SQLite is never negative here; clamp
            // defensively so a corrupt value cannot wrap.
            let count = u64::try_from(count).unwrap_or(0);
            total_messages += count;
            let role = role.unwrap_or_else(|| NULL_ROLE.to_string());
            match session_id {
                Some(id) => {
                    if let Some(record) = sessions.get_mut(&id) {
                        record.message_count += count;
                        *record.role_histogram.entry(role).or_insert(0) += count;
                        continue;
                    }
                    orphan_messages += count;
                }
                None => orphan_messages += count,
            }
        }
    }

    let mut sessions: Vec<SessionForensics> = sessions.into_values().collect();
    sessions.sort_by(|a, b| a.session_id.cmp(&b.session_id));
    let total_sessions = sessions.len();
    Ok(ForensicsReport {
        snapshot_file_name: canonical
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        total_sessions,
        total_messages,
        orphan_messages,
        sessions,
    })
}
