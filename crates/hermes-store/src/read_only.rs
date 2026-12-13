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
use std::time::{Duration, Instant};

use rusqlite::{Connection, OpenFlags, OptionalExtension};

use hermes_contracts::{ContractsError, MessageRecord, SessionId, SessionRecord};

use crate::coordination::{
    DbPath, LockFile, LockMode, OPEN_PATIENCE, admit, admit_reader, try_store_lock,
};
use crate::file_access::SqliteConnection;
use crate::readiness::inspect;
use crate::repo::{
    count_empty_on_conn, decode_content, load_messages_on_conn, load_session_on_conn,
    load_user_turns_on_conn,
};
use crate::search::{MessageSearchFilter, MessageSearchHit, SearchSort, search_on_conn};
use crate::{StoreError, StoreResult};

/// Read-only busy timeout in seconds (Python `_READ_BUSY_TIMEOUT_S`):
/// readers wait out writer checkpoints instead of racing them.
const READ_BUSY_TIMEOUT: Duration = Duration::from_secs(5);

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

/// One live user turn a rewind can target (`/rewind` picker rows):
/// the row's durable id, its decoded text, its 1-based position among
/// the session's live user turns, and the fork-through cut before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserTurnTarget {
    /// `messages.id` of the `user` row.
    pub row_id: i64,
    /// Decoded message text.
    pub text: String,
    /// 1-based turn number among live non-carrier user rows.
    pub turn: usize,
    /// Newest active row id before this turn (pass to
    /// `StoreHolder::fork_session` as `through_message_id`); `None`
    /// for the first turn.
    pub through_row_id: Option<i64>,
}

/// One live transcript row with its durable `messages.id` (the
/// `session_search` read/scroll shapes anchor on row ids, which
/// [`MessageRecord`] deliberately does not carry).
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptRow {
    /// Durable `messages.id`.
    pub id: i64,
    /// Speaker role (`user`, `assistant`, `tool`, …).
    pub role: String,
    /// Decoded message text, if any.
    pub content: Option<String>,
    /// Tool name for `role = "tool"` rows, if any.
    pub tool_name: Option<String>,
    /// Epoch-seconds timestamp.
    pub timestamp: f64,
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
    conn: SqliteConnection,
    _shared_lock: Option<LockFile>,
}

impl ReadOnlyStore {
    /// Open the existing database at `path` read-only.
    ///
    /// Errors when `path` does not exist (never-create), when it is
    /// the Python live default DB, or when SQLite cannot open it
    /// read-only. Waits out a restore that is replacing the file.
    pub fn open_read_only(path: &Path) -> StoreResult<Self> {
        let admission = admit_reader(&existing_db(path)?)?;
        // A restore may have replaced the file while this waited.
        let db = existing_db(path)?;
        let (conn, _) = db.open(OpenFlags::SQLITE_OPEN_READ_ONLY, READ_BUSY_TIMEOUT)?;
        Ok(Self {
            path: path.to_path_buf(),
            conn,
            _shared_lock: admission.shared,
        })
    }

    /// Open a ready store read-only while holding its shared lifetime lock.
    /// This opener never initializes the database.
    pub fn open_shared_read_only(path: &Path) -> StoreResult<Self> {
        let db = existing_db(path)?;
        let deadline = Instant::now() + OPEN_PATIENCE;
        let gate = admit(&db, deadline)?;
        let shared = try_store_lock(
            &db,
            LockMode::Shared,
            "exclusive access is active; a shared read cannot proceed",
            None,
        )?;
        let (mut conn, _) = db.open(OpenFlags::SQLITE_OPEN_READ_ONLY, READ_BUSY_TIMEOUT)?;
        shared.verify()?;
        gate.verify()?;
        if let Some(setup) = inspect(&mut conn, deadline)? {
            return Err(StoreError::SetupIncomplete {
                path: path.to_path_buf(),
                detail: setup.reason().to_owned(),
            });
        }
        db.recheck(false)?;
        shared.verify()?;
        gate.verify()?;
        Ok(Self {
            path: path.to_path_buf(),
            conn,
            _shared_lock: Some(shared),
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

    /// Load a session's live transcript rows with durable ids, in
    /// transcript (id) order — same live-row filter as
    /// [`Self::load_messages`], plus the row id each message carries.
    pub fn load_transcript_rows(&self, session_id: &SessionId) -> StoreResult<Vec<TranscriptRow>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, role, content, tool_name, timestamp \
                 FROM messages WHERE session_id = ?1 AND active = 1 ORDER BY id ASC",
            )?;
            let rows = stmt.query_map([session_id.as_str()], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, f64>(4)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows {
                let (id, role, content, tool_name, timestamp) = row?;
                out.push(TranscriptRow {
                    id,
                    role,
                    content: decode_content(content),
                    tool_name,
                    timestamp,
                });
            }
            Ok(out)
        })
    }

    /// Load a session's live user turns in transcript (id) order
    /// (rewind targets; compressed-summary carriers and inactive rows
    /// excluded). A session with no such rows loads as empty.
    pub fn load_user_turns(&self, session_id: &SessionId) -> StoreResult<Vec<UserTurnTarget>> {
        load_user_turns_on_conn(&self.conn, session_id)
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

fn existing_db(path: &Path) -> StoreResult<DbPath> {
    let db = DbPath::capture(path)?;
    if !db.exists() {
        return Err(ContractsError::NotFound {
            kind: "database",
            id: path.display().to_string(),
        }
        .into());
    }
    Ok(db)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_with_uri_punctuation_opens_verbatim() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("a?b#c d").join("state.db");
        drop(crate::StoreHolder::open_own_db(&db).expect("create db"));
        let reader = ReadOnlyStore::open_read_only(&db).expect("open literal path");
        assert_eq!(
            reader.schema_version().unwrap(),
            Some(crate::schema::SCHEMA_VERSION)
        );
    }

    #[test]
    fn transcript_rows_carry_durable_ids_in_order() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("rows-session");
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
            timestamp: 1.5,
            message_uid: None,
        };
        let _ = holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![msg("user", "first row"), msg("assistant", "second row")],
            })
            .expect("append");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let rows = reader.load_transcript_rows(&sid).expect("rows");
        assert_eq!(rows.len(), 2);
        assert!(
            rows[0].id >= 1 && rows[1].id > rows[0].id,
            "ids ascending: {rows:?}"
        );
        assert_eq!(rows[0].role, "user");
        assert_eq!(rows[0].content.as_deref(), Some("first row"));
        assert_eq!(rows[1].content.as_deref(), Some("second row"));
        assert_eq!(rows[0].timestamp, 1.5);
        // Missing session reads empty, never errors.
        assert!(
            reader
                .load_transcript_rows(&SessionId::new("no-such-session"))
                .expect("rows")
                .is_empty()
        );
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
        let removed = holder
            .undo_last_exchange(&holder.claim_conversation(&sid).unwrap())
            .expect("undo");
        assert_eq!(removed, 3, "second user + assistant + tool");
        // Idempotent-ish: a second undo trims the first exchange too.
        assert_eq!(
            holder
                .undo_last_exchange(&holder.claim_conversation(&sid).unwrap())
                .expect("undo2"),
            2,
            "first user + assistant"
        );
        assert_eq!(
            holder
                .undo_last_exchange(&holder.claim_conversation(&sid).unwrap())
                .expect("undo3"),
            0
        );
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
            .compress_middle(
                &holder.claim_conversation(&sid).unwrap(),
                2,
                "SUMMARY",
                None,
            )
            .expect("compress");
        assert_eq!(dropped, 3, "a1 + u2 + a2");
        assert_eq!(
            holder
                .compress_middle(
                    &holder.claim_conversation(&sid).unwrap(),
                    2,
                    "SUMMARY2",
                    None
                )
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
            .compress_middle(
                &holder.claim_conversation(&sid).unwrap(),
                2,
                "SUMMARY",
                None,
            )
            .expect("compress");
        assert_eq!(dropped, 3, "reply1 + second + reply2 deactivated");
        // Second call: live len 4 <= keep_last 2 + carrier 1 + 1.
        assert_eq!(
            holder
                .compress_middle(&holder.claim_conversation(&sid).unwrap(), 2, "AGAIN", None)
                .expect("again"),
            0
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

    /// TempDir-backed holder seeded with
    /// `[system, user, assistant(tool_calls), tool, user, assistant]`.
    fn seeded_holder() -> (tempfile::TempDir, PathBuf, crate::StoreHolder, SessionId) {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("seed-session");
        holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: Some("test-model".to_owned()),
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
        let mut assistant = msg("assistant", "a1");
        assistant.tool_calls = Some(serde_json::json!([{"id": "call-1", "name": "read_file"}]));
        let mut tool = msg("tool", "toolout");
        tool.tool_name = Some("read_file".to_owned());
        tool.tool_call_id = Some("call-1".to_owned());
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![
                    msg("system", "seed"),
                    msg("user", "first-question"),
                    assistant,
                    tool,
                    msg("user", "second-question"),
                    msg("assistant", "a2"),
                ],
            })
            .expect("append");
        (dir, db, holder, sid)
    }

    fn live_ids(holder: &crate::StoreHolder, sid: &SessionId) -> Vec<i64> {
        holder
            .with_connection(|conn| {
                let mut stmt =
                    conn.prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY id ASC")?;
                let rows = stmt.query_map([sid.as_str()], |row| row.get::<_, i64>(0))?;
                let mut out = Vec::new();
                for row in rows {
                    out.push(row?);
                }
                Ok(out)
            })
            .expect("live ids")
    }

    fn session_counts(reader: &ReadOnlyStore, sid: &str) -> (i64, i64, i64) {
        reader
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT COALESCE(message_count, 0), COALESCE(tool_call_count, 0), \
                     COALESCE(rewind_count, 0) FROM sessions WHERE id = ?1",
                    [sid],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )?)
            })
            .expect("session counts")
    }

    #[test]
    fn fork_session_copies_rows_parent_link_and_counts() {
        let (_dir, db, holder, sid) = seeded_holder();
        holder
            .set_session_title(&sid, "Seed Chat")
            .expect("set title");
        holder
            .set_session_model_config_key(&sid, "yolo_mode", serde_json::Value::Bool(true))
            .expect("set model config");
        let child = SessionId::new("fork-1");
        let record = holder.fork_session(&sid, &child, None, None).expect("fork");
        assert!(record.created);
        assert_eq!(record.session_id, child);
        assert_eq!(record.parent_session_id, Some(sid.clone()));
        assert_eq!(record.source, "tui");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let parent_rows = reader.load_messages(&sid).expect("parent rows");
        let child_rows = reader.load_messages(&child).expect("child rows");
        assert_eq!(child_rows.len(), 6);
        assert_eq!(child_rows, parent_rows, "rows copied verbatim");
        assert_eq!(child_rows[2].tool_calls, parent_rows[2].tool_calls);
        assert_eq!(child_rows[3].tool_name.as_deref(), Some("read_file"));
        assert_eq!(child_rows[3].tool_call_id.as_deref(), Some("call-1"));
        let child_record = reader
            .load_session(&child)
            .expect("child record")
            .expect("child present");
        assert_eq!(child_record.parent_session_id, Some(sid.clone()));
        assert_eq!(child_record.source, "tui");
        assert_eq!(
            reader.session_title("fork-1").expect("child title"),
            Some("Seed Chat #2".to_owned())
        );
        assert_eq!(session_counts(&reader, "fork-1"), (6, 1, 0));
        assert_eq!(
            session_counts(&reader, "seed-session").0,
            6,
            "parent untouched"
        );
        let (model, config): (Option<String>, Option<String>) = reader
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT model, model_config FROM sessions WHERE id = 'fork-1'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?)
            })
            .expect("child row");
        assert_eq!(model.as_deref(), Some("test-model"));
        let config: serde_json::Value =
            serde_json::from_str(&config.expect("child config")).expect("config json");
        assert_eq!(config["_branched_from"], serde_json::json!("seed-session"));
        assert_eq!(config["yolo_mode"], serde_json::json!(true));
    }

    #[test]
    fn fork_session_through_copies_prefix_only() {
        let (_dir, db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        let child = SessionId::new("fork-prefix");
        holder
            .fork_session(&sid, &child, None, Some(ids[2]))
            .expect("fork through assistant row");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let rows = reader.load_messages(&child).expect("child rows");
        let shape: Vec<(&str, Option<&str>)> = rows
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_deref()))
            .collect();
        assert_eq!(
            shape,
            vec![
                ("system", Some("seed")),
                ("user", Some("first-question")),
                ("assistant", Some("a1")),
            ],
            "only rows up to the through row are copied"
        );
        // Append semantics: the copied assistant row carries one
        // tool_calls entry, so tool_call_count is 1 (the pre-
        // harmonization role='tool' recount said 0 here; the
        // append path is the locked semantics — see holder.rs
        // recount_session_on_conn).
        assert_eq!(session_counts(&reader, "fork-prefix"), (3, 1, 0));
    }

    #[test]
    fn fork_session_copies_active_rows_only() {
        let (_dir, db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        assert_eq!(
            holder
                .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[4])
                .expect("undo"),
            2,
            "second exchange deactivated before the fork"
        );
        let child = SessionId::new("fork-active");
        holder.fork_session(&sid, &child, None, None).expect("fork");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let rows = reader.load_messages(&child).expect("child rows");
        let contents: Vec<Option<&str>> = rows.iter().map(|m| m.content.as_deref()).collect();
        assert_eq!(
            contents,
            vec![
                Some("seed"),
                Some("first-question"),
                Some("a1"),
                Some("toolout")
            ],
            "inactive tail rows are not copied"
        );
        assert_eq!(session_counts(&reader, "fork-active"), (4, 1, 0));
    }

    #[test]
    fn fork_session_of_compressed_parent_keeps_carrier_verbatim() {
        use crate::repo::MessageRepo;
        use hermes_contracts::{AppendMessagesRequest, MessageRecord};
        let (_dir, db, holder, sid) = seeded_holder();
        assert_eq!(
            holder
                .compress_middle(
                    &holder.claim_conversation(&sid).unwrap(),
                    2,
                    "SUMMARY",
                    None
                )
                .expect("compress"),
            2,
            "assistant + tool rows folded into the carrier"
        );
        let child = SessionId::new("fork-compressed");
        holder.fork_session(&sid, &child, None, None).expect("fork");
        // A fork of a compressed tip stays appendable (the child is a
        // fresh row, never compression-closed).
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: child.clone(),
                messages: vec![MessageRecord {
                    role: "user".to_owned(),
                    content: Some("after fork".to_owned()),
                    tool_name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    timestamp: 0.0,
                    message_uid: None,
                }],
            })
            .expect("append to fork child");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let parent_rows = reader.load_messages(&sid).expect("parent rows");
        let child_rows = reader.load_messages(&child).expect("child rows");
        assert_eq!(child_rows.len(), parent_rows.len() + 1);
        assert_eq!(child_rows[..parent_rows.len()], parent_rows[..]);
        assert_eq!(child_rows[1].content.as_deref(), Some("SUMMARY"));
        let carriers: i64 = reader
            .with_connection(|conn| {
                Ok(conn.query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = 'fork-compressed' \
                     AND _compressed_summary = 1",
                    [],
                    |row| row.get(0),
                )?)
            })
            .expect("carrier count");
        assert_eq!(carriers, 1, "carrier flag copied verbatim");
        assert_eq!(session_counts(&reader, "fork-compressed"), (5, 0, 0));
    }

    #[test]
    fn fork_session_of_system_only_parent() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("sys-only");
        holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![MessageRecord {
                    role: "system".to_owned(),
                    content: Some("seed".to_owned()),
                    tool_name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    timestamp: 0.0,
                    message_uid: None,
                }],
            })
            .expect("append");
        let child = SessionId::new("sys-fork");
        holder.fork_session(&sid, &child, None, None).expect("fork");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let rows = reader.load_messages(&child).expect("child rows");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].role, "system");
        assert_eq!(session_counts(&reader, "sys-fork"), (1, 0, 0));
    }

    #[test]
    fn fork_session_title_lineage_and_errors() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        fn conflict_text(err: &StoreError) -> Option<&str> {
            match err {
                StoreError::Contracts(ContractsError::Conflict(text)) => Some(text.as_str()),
                _ => None,
            }
        }
        let (_dir, db, holder, sid) = seeded_holder();
        holder
            .set_session_title(&sid, "Lineage Chat")
            .expect("set title");
        // Auto lineage: the unnumbered original counts as #1.
        holder
            .fork_session(&sid, &SessionId::new("fork-a"), None, None)
            .expect("fork a");
        holder
            .fork_session(&sid, &SessionId::new("fork-b"), None, None)
            .expect("fork b");
        holder
            .fork_session(&sid, &SessionId::new("fork-c"), Some("Custom Name"), None)
            .expect("fork c");
        // Duplicate explicit title refuses.
        let err = holder
            .fork_session(&sid, &SessionId::new("fork-d"), Some("Custom Name"), None)
            .expect_err("duplicate title must refuse");
        assert!(
            conflict_text(&err).is_some_and(|text| text.contains("already in use")),
            "expected title conflict, got {err:?}"
        );
        // Missing parent refuses NotFound (mirrors set_session_title).
        let err = holder
            .fork_session(
                &SessionId::new("nope"),
                &SessionId::new("fork-x"),
                None,
                None,
            )
            .expect_err("missing parent must refuse");
        assert!(
            matches!(
                err,
                StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    ..
                })
            ),
            "expected session NotFound, got {err:?}"
        );
        // Existing and empty child ids refuse.
        let err = holder
            .fork_session(&sid, &SessionId::new("fork-a"), None, None)
            .expect_err("existing child id must refuse");
        assert!(
            matches!(err, StoreError::Contracts(ContractsError::Conflict(_))),
            "expected Conflict, got {err:?}"
        );
        let err = holder
            .fork_session(&sid, &SessionId::new(""), None, None)
            .expect_err("empty child id must refuse");
        assert!(
            matches!(err, StoreError::Contracts(ContractsError::InvalidInput(_))),
            "expected InvalidInput, got {err:?}"
        );
        let err = holder
            .fork_session(&sid, &SessionId::new("fork-blank"), Some("  "), None)
            .expect_err("blank title must refuse");
        assert!(
            matches!(err, StoreError::Contracts(ContractsError::InvalidInput(_))),
            "expected InvalidInput, got {err:?}"
        );
        // A through row outside the parent refuses.
        let err = holder
            .fork_session(&sid, &SessionId::new("fork-y"), None, Some(999_999))
            .expect_err("missing through row must refuse");
        assert!(
            matches!(err, StoreError::Contracts(ContractsError::InvalidInput(_))),
            "expected InvalidInput, got {err:?}"
        );
        let other = SessionId::new("other-session");
        holder
            .ensure_session(&EnsureSessionRequest {
                session_id: other.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure other");
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: other.clone(),
                messages: vec![MessageRecord {
                    role: "user".to_owned(),
                    content: Some("elsewhere".to_owned()),
                    tool_name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    timestamp: 0.0,
                    message_uid: None,
                }],
            })
            .expect("append other");
        let foreign_row = live_ids(&holder, &other)[0];
        let err = holder
            .fork_session(&sid, &SessionId::new("fork-z"), None, Some(foreign_row))
            .expect_err("foreign through row must refuse");
        assert!(
            matches!(err, StoreError::Contracts(ContractsError::InvalidInput(_))),
            "expected InvalidInput, got {err:?}"
        );
        // A retired child id refuses reuse.
        holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO state_meta (key, value) VALUES (?1, '1')",
                    ["gateway.retired_session.v1.retired-id".to_owned()],
                )?;
                Ok(())
            })
            .expect("stamp retired id");
        let err = holder
            .fork_session(&sid, &SessionId::new("retired-id"), None, None)
            .expect_err("retired child id must refuse");
        assert!(
            conflict_text(&err).is_some_and(|text| text.contains("was deleted")),
            "expected retired conflict, got {err:?}"
        );
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        assert_eq!(
            reader.session_title("fork-a").expect("title a"),
            Some("Lineage Chat #2".to_owned())
        );
        assert_eq!(
            reader.session_title("fork-b").expect("title b"),
            Some("Lineage Chat #3".to_owned())
        );
        assert_eq!(
            reader.session_title("fork-c").expect("title c"),
            Some("Custom Name".to_owned())
        );
        assert_eq!(
            reader.session_title("fork-d").expect("title d"),
            None,
            "refused fork landed no child row"
        );
    }

    #[test]
    fn undo_to_message_cuts_from_middle_user_and_recounts() {
        let (_dir, db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        assert_eq!(
            holder
                .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[4])
                .expect("undo"),
            2,
            "second user + its assistant"
        );
        assert_eq!(
            holder
                .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[4])
                .expect("undo again"),
            0,
            "already-inactive target changes nothing"
        );
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let live = reader.load_messages(&sid).expect("load");
        let contents: Vec<Option<&str>> = live.iter().map(|m| m.content.as_deref()).collect();
        assert_eq!(
            contents,
            vec![
                Some("seed"),
                Some("first-question"),
                Some("a1"),
                Some("toolout")
            ]
        );
        assert_eq!(
            session_counts(&reader, "seed-session"),
            (4, 1, 1),
            "message/tool counts recounted, rewind_count bumped once"
        );
    }

    #[test]
    fn undo_to_message_rejects_bad_targets() {
        use crate::repo::MessageRepo;
        fn invalid_text(err: &StoreError) -> Option<&str> {
            match err {
                StoreError::Contracts(ContractsError::InvalidInput(text)) => Some(text.as_str()),
                _ => None,
            }
        }
        let (_dir, db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        // Non-user target refuses.
        let err = holder
            .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[2])
            .expect_err("assistant target must refuse");
        assert!(
            invalid_text(&err).is_some_and(|text| text.contains("must be a 'user' message")),
            "expected user-role refusal, got {err:?}"
        );
        // Target outside the session refuses.
        let err = holder
            .undo_to_message(&holder.claim_conversation(&sid).unwrap(), 999_999)
            .expect_err("missing target must refuse");
        assert!(
            invalid_text(&err).is_some_and(|text| text.contains("not found in session")),
            "expected not-found refusal, got {err:?}"
        );
        // Missing session refuses NotFound.
        let err = holder
            .undo_to_message(
                &holder.claim_conversation(&SessionId::new("nope")).unwrap(),
                ids[1],
            )
            .expect_err("missing session must refuse");
        assert!(
            matches!(
                err,
                StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    ..
                })
            ),
            "expected session NotFound, got {err:?}"
        );
        // Nothing was cut by the refusals above.
        assert_eq!(holder.load_messages(&sid).expect("load").len(), 6);
        // Cutting at the first user turn leaves only the system seed.
        assert_eq!(
            holder
                .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[1])
                .expect("undo first"),
            5
        );
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let live = reader.load_messages(&sid).expect("load");
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].role, "system");
        assert_eq!(session_counts(&reader, "seed-session"), (1, 0, 1));
    }

    #[test]
    fn undo_to_message_refuses_carrier_target() {
        use crate::repo::MessageRepo;
        let (_dir, _db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        assert_eq!(
            holder
                .compress_middle(
                    &holder.claim_conversation(&sid).unwrap(),
                    2,
                    "SUMMARY",
                    None
                )
                .expect("compress"),
            2
        );
        let err = holder
            .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[1])
            .expect_err("carrier target must refuse");
        match &err {
            StoreError::Contracts(ContractsError::InvalidInput(text)) => {
                assert!(
                    text.contains("compressed summary carrier"),
                    "expected carrier refusal, got {text:?}"
                );
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
        assert_eq!(
            holder.load_messages(&sid).expect("load").len(),
            4,
            "refusal changed nothing"
        );
    }

    #[test]
    fn load_user_turns_numbers_turns_and_through_ids() {
        let (_dir, db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let turns = reader.load_user_turns(&sid).expect("turns");
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].row_id, ids[1]);
        assert_eq!(turns[0].turn, 1);
        assert_eq!(turns[0].text, "first-question");
        assert_eq!(turns[0].through_row_id, None);
        assert_eq!(turns[1].row_id, ids[4]);
        assert_eq!(turns[1].turn, 2);
        assert_eq!(turns[1].text, "second-question");
        assert_eq!(
            turns[1].through_row_id,
            Some(ids[3]),
            "newest active row before the second turn (the tool row)"
        );
        assert!(
            reader
                .load_user_turns(&SessionId::new("nope"))
                .expect("missing session turns")
                .is_empty()
        );
        drop(reader);
        // Inactive rows drop out of the turn list after a rewind cut.
        let holder = crate::StoreHolder::open_own_db(&db).expect("reopen");
        assert_eq!(
            holder
                .undo_to_message(&holder.claim_conversation(&sid).unwrap(), ids[4])
                .expect("undo"),
            2
        );
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("reopen read-only");
        let turns = reader.load_user_turns(&sid).expect("turns after undo");
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].text, "first-question");
        assert_eq!(turns[0].turn, 1);
    }

    #[test]
    fn load_user_turns_excludes_carrier_rows() {
        let (_dir, db, holder, sid) = seeded_holder();
        let ids = live_ids(&holder, &sid);
        assert_eq!(
            holder
                .compress_middle(
                    &holder.claim_conversation(&sid).unwrap(),
                    2,
                    "SUMMARY",
                    None
                )
                .expect("compress"),
            2
        );
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let turns = reader.load_user_turns(&sid).expect("turns");
        assert_eq!(turns.len(), 1, "the carrier row is not a rewind target");
        assert_eq!(turns[0].row_id, ids[4]);
        assert_eq!(turns[0].text, "second-question");
        assert_eq!(turns[0].turn, 1);
        assert_eq!(turns[0].through_row_id, None);
    }

    #[test]
    fn load_user_turns_decodes_reserved_prefix_content() {
        use crate::repo::{MessageRepo, SessionRepo};
        use hermes_contracts::{AppendMessagesRequest, EnsureSessionRequest, MessageRecord};
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = crate::StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("decode-session");
        holder
            .ensure_session(&EnsureSessionRequest {
                session_id: sid.clone(),
                source: "tui".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            })
            .expect("ensure");
        let literal = "\u{0}json:literal";
        holder
            .append_messages(&AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![
                    MessageRecord {
                        role: "user".to_owned(),
                        content: Some(literal.to_owned()),
                        tool_name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        timestamp: 0.0,
                        message_uid: None,
                    },
                    MessageRecord {
                        role: "assistant".to_owned(),
                        content: Some("ok".to_owned()),
                        tool_name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        timestamp: 0.0,
                        message_uid: None,
                    },
                ],
            })
            .expect("append");
        drop(holder);
        let reader = ReadOnlyStore::open_read_only(&db).expect("open read-only");
        let turns = reader.load_user_turns(&sid).expect("turns");
        assert_eq!(turns.len(), 1);
        assert_eq!(
            turns[0].text, literal,
            "reserved-prefix content round-trips"
        );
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
