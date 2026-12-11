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

use rusqlite::{Connection, OpenFlags, OptionalExtension};

use hermes_contracts::{ContractsError, MessageRecord, SessionId, SessionRecord};

use crate::holder::is_python_live_db_path;
use crate::repo::{count_empty_on_conn, load_messages_on_conn, load_session_on_conn};
use crate::search::{MessageSearchFilter, MessageSearchHit, SearchSort, search_on_conn};
use crate::{StoreError, StoreResult};

/// Read-only busy timeout in seconds (Python `_READ_BUSY_TIMEOUT_S`):
/// readers wait out writer checkpoints instead of racing them.
const READ_BUSY_TIMEOUT_S: f64 = 5.0;

/// One session row for listings (`/list` in the TUI, pickers):
/// id, source, and the maintained live message count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    /// Session id.
    pub id: String,
    /// Session source column.
    pub source: String,
    /// Live message count (`sessions.message_count`).
    pub messages: u64,
}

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

    /// List every session (id order) with its message count.
    pub fn list_sessions(&self) -> StoreResult<Vec<SessionSummary>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, COALESCE(source, ''), COALESCE(message_count, 0) \
                 FROM sessions ORDER BY id ASC",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok(SessionSummary {
                    id: row.get(0)?,
                    source: row.get(1)?,
                    messages: row.get::<_, i64>(2)?.max(0) as u64,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    /// One session's display title, when set and non-empty.
    pub fn session_title(&self, session_id: &str) -> StoreResult<Option<String>> {
        self.with_connection(|conn| {
            let title: Option<Option<String>> = conn
                .query_row(
                    "SELECT NULLIF(title, '') FROM sessions WHERE id = ?1",
                    rusqlite::params![session_id],
                    |row| row.get(0),
                )
                .optional()?;
            Ok(title.flatten())
        })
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
    fn list_sessions_returns_ids_with_message_counts() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("listed-session");
        let _ = holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        let _ = holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![
                    MessageRecord {
                        role: "user".to_owned(),
                        content: Some("hi".to_owned()),
                        tool_name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        timestamp: 1.0,
                        message_uid: None,
                    },
                    MessageRecord {
                        role: "assistant".to_owned(),
                        content: Some("hello".to_owned()),
                        tool_name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        timestamp: 2.0,
                        message_uid: None,
                    },
                ],
            })
            .expect("append");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let sessions = reader.list_sessions().expect("list sessions");
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].id, "listed-session");
        assert_eq!(sessions[0].messages, 2);
    }

    #[test]
    fn session_title_round_trips_and_unknown_session_errors() {
        use crate::repo::SessionRepo;
        use hermes_contracts::EnsureSessionRequest;
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("titled-session");
        let _ = holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        // Unknown session refuses instead of silently writing nothing.
        let missing = holder.set_session_title(&SessionId::new("nope"), "x");
        assert!(missing.is_err(), "unknown session must error");
        holder
            .set_session_title(&sid, "My Title")
            .expect("set title");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        assert_eq!(
            reader.session_title("titled-session").expect("title"),
            Some("My Title".to_owned())
        );
        assert_eq!(reader.session_title("nope").expect("missing title"), None);
    }

    #[test]
    fn undo_last_exchange_soft_deletes_and_recounts() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("undo-session");
        let _ = holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        let msg = |role: &str, content: &str| MessageRecord {
            role: role.to_owned(),
            content: Some(content.to_owned()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        };
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![
                    msg("system", "seed"),
                    msg("user", "first"),
                    msg("assistant", "reply1"),
                    msg("user", "second"),
                    msg("assistant", "reply2"),
                    msg("tool", "toolout"),
                ],
            })
            .expect("append");
        let removed = holder.undo_last_exchange(&sid).expect("undo");
        assert_eq!(removed, 3, "second user + assistant + tool");
        // Idempotent-ish: a second undo trims the first exchange too.
        assert_eq!(
            holder.undo_last_exchange(&sid).expect("undo2"),
            2,
            "first user + assistant"
        );
        assert_eq!(holder.undo_last_exchange(&sid).expect("undo3"), 0);
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let live = reader.load_messages(&sid).expect("load");
        assert_eq!(live.len(), 1, "only the system seed stays live");
        assert_eq!(live[0].role, "system");
        let summary = reader.list_sessions().expect("list");
        let row = summary
            .iter()
            .find(|s| s.id == "undo-session")
            .expect("summary row");
        assert_eq!(row.messages, 1, "recounted after undo");
    }

    #[test]
    fn compress_middle_soft_deletes_middle_and_recounts() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("compress-session");
        let _ = holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        let msg = |role: &str, content: &str| MessageRecord {
            role: role.to_owned(),
            content: Some(content.to_owned()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        };
        // The carrier row carries tool fields so the rewrite must clear them.
        let mut carrier = msg("user", "u1");
        carrier.tool_name = Some("lookup".to_owned());
        carrier.tool_call_id = Some("call-1".to_owned());
        carrier.tool_calls = Some(serde_json::json!([{"id": "call-1"}]));
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![
                    msg("system", "seed"),
                    carrier,
                    msg("assistant", "a1"),
                    msg("user", "u2"),
                    msg("assistant", "a2"),
                    msg("user", "u3"),
                    msg("assistant", "a3"),
                ],
            })
            .expect("append");
        let dropped = holder
            .compress_middle(&sid, 2, "SUMMARY")
            .expect("compress");
        assert_eq!(dropped, 3, "a1 + u2 + a2");
        assert_eq!(
            holder
                .compress_middle(&sid, 2, "SUMMARY2")
                .expect("compress again"),
            0,
            "shortened history has nothing left to drop"
        );
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let live = reader.load_messages(&sid).expect("load");
        let shape: Vec<(&str, Option<&str>)> = live
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_deref()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("system", Some("seed")),
                ("user", Some("SUMMARY")),
                ("user", Some("u3")),
                ("assistant", Some("a3")),
            ],
            "system + carrier summary + last 2"
        );
        assert_eq!(live[1].tool_name, None, "carrier tool_name cleared");
        assert_eq!(live[1].tool_call_id, None, "carrier tool_call_id cleared");
        assert_eq!(live[1].tool_calls, None, "carrier tool_calls cleared");
        let summary = reader.list_sessions().expect("list");
        let row = summary
            .iter()
            .find(|s| s.id == "compress-session")
            .expect("summary row");
        assert_eq!(row.messages, 4, "recounted after compress");
        let (inactive, msg_count, tool_count): (i64, i64, i64) = reader
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT \
                       (SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND active = 0), \
                       (SELECT COALESCE(message_count, 0) FROM sessions WHERE id = ?1), \
                       (SELECT COALESCE(tool_call_count, 0) FROM sessions WHERE id = ?1)",
                    rusqlite::params!["compress-session"],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )?)
            })
            .expect("raw counts");
        assert_eq!(
            (inactive, msg_count, tool_count),
            (3, 4, 0),
            "3 rows deactivated, session counts recounted"
        );
    }

    #[test]
    fn compress_middle_rewrites_carrier_deactivates_middle_and_recounts() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("compress-session");
        let _ = holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        let msg = |role: &str, content: &str| MessageRecord {
            role: role.to_owned(),
            content: Some(content.to_owned()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        };
        // The carrier (first user row) carries tool fields so the
        // rewrite-to-summary must clear them.
        let mut carrier = msg("user", "first");
        carrier.tool_name = Some("read_file".to_owned());
        carrier.tool_calls = Some(serde_json::json!([{"id": "call-1"}]));
        carrier.tool_call_id = Some("call-1".to_owned());
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![
                    msg("system", "seed"),
                    carrier,
                    msg("assistant", "reply1"),
                    msg("user", "second"),
                    msg("assistant", "reply2"),
                    msg("user", "third"),
                    msg("assistant", "reply3"),
                ],
            })
            .expect("append");
        let dropped = holder
            .compress_middle(&sid, 2, "SUMMARY")
            .expect("compress");
        assert_eq!(dropped, 3, "reply1 + second + reply2 deactivated");
        // Second call: live len 4 <= keep_last 2 + carrier 1 + 1.
        assert_eq!(holder.compress_middle(&sid, 2, "AGAIN").expect("again"), 0);
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let live = reader.load_messages(&sid).expect("load");
        let shape: Vec<(&str, Option<&str>)> = live
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_deref()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("system", Some("seed")),
                ("user", Some("SUMMARY")),
                ("user", Some("third")),
                ("assistant", Some("reply3")),
            ]
        );
        assert_eq!(live[1].tool_name, None);
        assert_eq!(live[1].tool_calls, None);
        assert_eq!(live[1].tool_call_id, None);
        let inactive: i64 = reader
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?1 AND active = 0",
                    rusqlite::params!["compress-session"],
                    |row| row.get(0),
                )?)
            })
            .expect("count inactive");
        assert_eq!(inactive, 3);
        let summary = reader.list_sessions().expect("list");
        let row = summary
            .iter()
            .find(|s| s.id == "compress-session")
            .expect("summary row");
        assert_eq!(row.messages, 4, "recounted after compress");
        let tool_calls: i64 = reader
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT COALESCE(tool_call_count, 0) FROM sessions WHERE id = ?1",
                    rusqlite::params!["compress-session"],
                    |row| row.get(0),
                )?)
            })
            .expect("tool count");
        assert_eq!(tool_calls, 0, "recounted after compress");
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
