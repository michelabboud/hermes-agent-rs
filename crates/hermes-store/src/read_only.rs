//! The never-create reader door: a `mode=ro` open of an existing owned
//! database (Python `_open_read_only` / `read_only_db_uri`).
//!
//! Opening refuses when the file is absent — a reader must never mint
//! a database — and refuses the Python live default DB path exactly as
//! the writer door does (Constraint 1: import into an owned DB
//! instead). No schema init, reconciliation, or DDL ever runs on this
//! connection: it reads the store as it lies, so a store behind
//! SCHEMA35 answers reads with whatever columns it has (Python
//! additionally probes FTS tables and can refuse drift; Wave 1 keeps
//! the plain open).

use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags};

use hermes_contracts::{ContractsError, MessageRecord, SessionId, SessionRecord};

use crate::holder::is_python_live_db_path;
use crate::repo::{count_empty_on_conn, load_messages_on_conn, load_session_on_conn};
use crate::search::{MessageSearchFilter, MessageSearchHit, SearchSort, search_on_conn};
use crate::{StoreError, StoreResult};

/// Read-only busy timeout in seconds (Python `_READ_BUSY_TIMEOUT_S`):
/// readers wait out writer checkpoints instead of racing them.
const READ_BUSY_TIMEOUT_S: f64 = 5.0;

/// Read-only view of one owned `state.db` file.
///
/// Holds a single `mode=ro` connection. Never creates the file, never
/// writes, never initializes schema. The bounded read pool Python
/// maintains over many threads is deferred; this door serves
/// sequential reads on the caller's thread.
#[derive(Debug)]
pub struct ReadOnlyStore {
    path: PathBuf,
    conn: Connection,
}

impl ReadOnlyStore {
    /// Open the existing database at `path` read-only.
    ///
    /// Errors when `path` does not exist (never-create), when it is
    /// the Python live default DB, or when SQLite cannot open it
    /// read-only.
    pub fn open_read_only(path: &Path) -> StoreResult<Self> {
        if is_python_live_db_path(path) {
            return Err(StoreError::Contracts(ContractsError::InvalidInput(
                format!(
                    "refusing to open Python live database at {}: Rust owns its own profile DB; import into it instead of opening this file",
                    path.display()
                ),
            )));
        }
        if !path.exists() {
            return Err(StoreError::Contracts(ContractsError::NotFound {
                kind: "database",
                id: path.display().to_string(),
            }));
        }
        let absolute = absolute_path(path);
        let uri = format!("file:{}?mode=ro", percent_encode_path(&absolute));
        let conn = Connection::open_with_flags(
            uri,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
        )?;
        conn.busy_timeout(std::time::Duration::from_secs_f64(READ_BUSY_TIMEOUT_S))?;
        Ok(Self {
            path: path.to_path_buf(),
            conn,
        })
    }

    /// The database path this reader opened.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Run `f` against the read-only connection.
    pub fn with_connection<R>(
        &self,
        f: impl FnOnce(&Connection) -> StoreResult<R>,
    ) -> StoreResult<R> {
        f(&self.conn)
    }

    /// Current `schema_version` row value, if the store carries one.
    pub fn schema_version(&self) -> StoreResult<Option<i64>> {
        use rusqlite::OptionalExtension;
        Ok(self
            .conn
            .query_row("SELECT version FROM schema_version LIMIT 1", [], |row| {
                row.get(0)
            })
            .optional()?)
    }

    /// Load one session record by id, if present.
    pub fn load_session(&self, session_id: &SessionId) -> StoreResult<Option<SessionRecord>> {
        load_session_on_conn(&self.conn, session_id)
    }

    /// Load a session's live messages in transcript (id) order.
    pub fn load_messages(&self, session_id: &SessionId) -> StoreResult<Vec<MessageRecord>> {
        load_messages_on_conn(&self.conn, session_id)
    }

    /// Count empty, ended, non-archived, unpinned sessions (Python
    /// `count_empty_sessions`; the dashboard "Delete empty (N)" count).
    pub fn count_empty(&self) -> StoreResult<u64> {
        count_empty_on_conn(&self.conn)
    }

    /// Search message text over the word index (see `crate::search`).
    pub fn search_messages(
        &self,
        query: &str,
        filter: &MessageSearchFilter,
        sort: SearchSort,
        limit: i64,
        offset: i64,
    ) -> StoreResult<Vec<MessageSearchHit>> {
        search_on_conn(&self.conn, query, filter, sort, limit, offset)
    }
}

/// Lexically absolute form of `path` without touching the filesystem
/// beyond `current_dir` (the URI open needs an absolute target for
/// `?`/`#` in relative components to encode correctly).
fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

/// Percent-encode a path for a `file:` URI (Python
/// `Path.as_uri()`: `?`/`#` in the path must not truncate the URI).
/// Keeps unreserved characters and `/`; encodes everything else as
/// uppercase `%XX` over the UTF-8 bytes.
fn percent_encode_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut out = String::with_capacity(raw.len());
    for byte in raw.bytes() {
        let keep =
            byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'-' | b'.' | b'_' | b'~' | b':');
        if keep {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_encoding_neutralizes_query_breakers() {
        let encoded = percent_encode_path(Path::new("/tmp/a?b#c d/state.db"));
        assert_eq!(encoded, "/tmp/a%3Fb%23c%20d/state.db");
        assert!(!encoded.contains('?'));
        assert!(!encoded.contains('#'));
    }

    #[test]
    fn missing_file_is_not_found_not_created() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let missing = dir.path().join("nope.db");
        let err = ReadOnlyStore::open_read_only(&missing).expect_err("must refuse");
        assert!(matches!(
            err,
            StoreError::Contracts(ContractsError::NotFound { .. })
        ));
        assert!(!missing.exists(), "reader door must never create");
    }
}
