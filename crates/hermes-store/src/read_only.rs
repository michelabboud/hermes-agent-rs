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

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags, OptionalExtension};

use hermes_contracts::{ContractsError, MessageRecord, SessionId, SessionRecord};

use crate::holder::{guard_owned_db_path_resolved, verify_opened_db_identity};
use crate::repo::{
    count_empty_on_conn, decode_content, load_messages_on_conn, load_session_on_conn,
    load_user_turns_on_conn,
};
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
    /// Projected `display_metadata.reactions` entries, each
    /// `{emoji, author, at}` plus `seen: true` once announced; empty
    /// when the row carries no well-formed reactions.
    pub reactions: Vec<serde_json::Value>,
}

/// One prompt on a session's display timeline (Electron
/// `timeline-index.ts`): `row_id` is a durable row in some lineage
/// segment that the messages/around endpoint can look up (the
/// tip-most copy when lineage copies a prompt forward), while
/// `logical_row_id` is the prompt's first row in display order and
/// the id paging cursors carry.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineEntry {
    /// Durable `messages.id` of the entry's lookable-up copy.
    pub row_id: i64,
    /// First display row of this logical prompt (paging cursor).
    pub logical_row_id: i64,
    /// Whitespace-collapsed prompt preview.
    pub preview: String,
    /// Epoch-seconds timestamp of the prompt's first display row.
    pub timestamp: f64,
}

/// One page of [`ReadOnlyStore::read_session_timeline`].
#[derive(Debug, Clone, PartialEq)]
pub struct SessionTimeline {
    /// Entries in this page, display order.
    pub entries: Vec<TimelineEntry>,
    /// Total logical prompts on the full timeline.
    pub total: i64,
    /// Whether more prompts follow this page.
    pub has_more: bool,
}

/// Identity of a logical prompt across lineage copies: its
/// `message_uid`, else its `display_identity`, else the row itself
/// (never guessed from text similarity). Only user-role metadata is
/// read for candidates — tool bodies stay unread.
#[derive(PartialEq, Eq, Hash)]
enum LogicalPrompt {
    Uid(String),
    Identity(Vec<u8>),
    Row(String, i64),
}

/// Collapse prompt text to its timeline preview (Python
/// `_row_preview`): whitespace runs become one space, ends trim,
/// and previews cap at 200 chars with an ellipsis. Empty results
/// mean the row carries no displayable prompt.
fn timeline_preview(text: &str) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let truncated: String = chars.by_ref().take(200).collect();
    if chars.next().is_some() {
        format!("{truncated}…")
    } else {
        truncated
    }
}

/// Decode one stored `display_metadata` text to its object (Python
/// `_decode_display_metadata`): pre-guard rows carry a second string
/// layer, so a JSON string is unwrapped once more; invalid or
/// non-object values read as an empty object.
pub(crate) fn decode_display_metadata(
    raw: Option<&str>,
) -> serde_json::Map<String, serde_json::Value> {
    let Some(text) = raw else {
        return serde_json::Map::new();
    };
    match serde_json::from_str::<serde_json::Value>(text) {
        Ok(serde_json::Value::Object(map)) => map,
        Ok(serde_json::Value::String(inner)) => {
            match serde_json::from_str::<serde_json::Value>(&inner) {
                Ok(serde_json::Value::Object(map)) => map,
                _ => serde_json::Map::new(),
            }
        }
        _ => serde_json::Map::new(),
    }
}

/// The stored reaction entries of a decoded display-metadata object:
/// dict entries only (Python `_reaction_list`), in stored order.
pub(crate) fn stored_reactions(
    meta: &serde_json::Map<String, serde_json::Value>,
) -> Vec<serde_json::Value> {
    match meta.get("reactions") {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter(|item| item.is_object())
            .cloned()
            .collect(),
        _ => Vec::new(),
    }
}

/// Project stored reaction entries to the one wire shape every
/// history/message read shares: `{emoji, author, at}`, plus
/// `seen: true` only once the reaction was announced (Python
/// `MessageReaction` / `_reaction_dict`). Entries without a string
/// `emoji` and `author` are not well-formed and drop out; a missing
/// or non-numeric `at` projects as `null`.
pub(crate) fn project_reactions(
    meta: &serde_json::Map<String, serde_json::Value>,
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    for entry in stored_reactions(meta) {
        let (Some(emoji), Some(author)) = (entry.get("emoji"), entry.get("author")) else {
            continue;
        };
        let (Some(emoji), Some(author)) = (emoji.as_str(), author.as_str()) else {
            continue;
        };
        let at = match entry.get("at") {
            Some(serde_json::Value::Number(number)) => serde_json::json!(number.as_f64()),
            _ => serde_json::Value::Null,
        };
        let mut projected = serde_json::json!({
            "emoji": emoji,
            "author": author,
            "at": at,
        });
        if entry.get("seen") == Some(&serde_json::Value::Bool(true)) {
            projected["seen"] = serde_json::json!(true);
        }
        out.push(projected);
    }
    out
}

/// The session fields the verified lineage walk reads.
struct LineageSessionRow {
    id: String,
    parent_session_id: Option<String>,
    source: String,
    model_config: Option<String>,
    end_reason: Option<String>,
    profile_name: Option<String>,
}

fn load_lineage_session(
    conn: &Connection,
    session_id: &str,
) -> StoreResult<Option<LineageSessionRow>> {
    let row = conn
        .query_row(
            "SELECT id, parent_session_id, source, model_config, end_reason, profile_name \
             FROM sessions WHERE id = ?1",
            [session_id],
            |row| {
                Ok(LineageSessionRow {
                    id: row.get(0)?,
                    parent_session_id: row.get(1)?,
                    source: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                    model_config: row.get(3)?,
                    end_reason: row.get(4)?,
                    profile_name: row.get(5)?,
                })
            },
        )
        .optional()?;
    Ok(row)
}

/// Whether the row is a branch, delegate, or tool child of its parent
/// (Python `_is_explicit_fork_child_row`; `include_reset` also counts
/// a reset fork). Markers only count when they point at
/// `parent_session_id`: compression copies `model_config` onto the
/// continuation, so presence-only matching would misclassify it.
fn is_explicit_fork_child_row(session: &LineageSessionRow, include_reset: bool) -> bool {
    if session.source == "tool" {
        return true;
    }
    let parsed: Option<serde_json::Value> = session
        .model_config
        .as_deref()
        .and_then(|text| serde_json::from_str(text).ok());
    let Some(config) = parsed.and_then(|value| value.as_object().cloned()) else {
        return false;
    };
    let mut markers: Vec<&serde_json::Value> =
        vec![config.get("_branched_from"), config.get("_delegate_from")]
            .into_iter()
            .flatten()
            .collect();
    if include_reset {
        markers.extend(config.get("_reset_from"));
    }
    match &session.parent_session_id {
        Some(parent_id) => markers
            .iter()
            .any(|marker| marker.as_str() == Some(parent_id.as_str())),
        None => markers.iter().any(|marker| !marker.is_null()),
    }
}

/// Whether `child` genuinely continues its parent's conversation
/// (Python `_is_compression_child_row`): a parent exists, the child
/// is no explicit fork/delegate/tool/reset child, the parent ended
/// `compression`, and the hop stays inside one profile (both rows
/// stamped with different profiles never continue each other).
fn is_compression_child_on_conn(conn: &Connection, child: &LineageSessionRow) -> StoreResult<bool> {
    let Some(parent_id) = child.parent_session_id.as_deref() else {
        return Ok(false);
    };
    if is_explicit_fork_child_row(child, true) {
        return Ok(false);
    }
    let Some(parent) = load_lineage_session(conn, parent_id)? else {
        return Ok(false);
    };
    if parent.end_reason.as_deref() != Some("compression") {
        return Ok(false);
    }
    fn profile_of(row: &LineageSessionRow) -> Option<&str> {
        row.profile_name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
    }
    if let (Some(child_profile), Some(parent_profile)) = (profile_of(child), profile_of(&parent))
        && child_profile != parent_profile
    {
        return Ok(false);
    }
    Ok(true)
}

/// Session ids a display resume materializes (Python
/// `_resume_lineage_ids`): the verified compression lineage from the
/// root to `session_id`, or the session alone for anything else
/// (explicit fork/delegate/tool/reset child, missing session). Each
/// hop's parent must have ended `compression` and the child must be
/// a genuine continuation; at most 100 segments, cycles stop the
/// walk. Root-first order.
pub(crate) fn resume_lineage_ids_on_conn(
    conn: &Connection,
    session_id: &str,
) -> StoreResult<Vec<String>> {
    let Some(session) = load_lineage_session(conn, session_id)? else {
        return Ok(vec![session_id.to_owned()]);
    };
    if is_explicit_fork_child_row(&session, false) {
        return Ok(vec![session_id.to_owned()]);
    }
    let mut chain: Vec<String> = vec![session.id.clone()];
    let mut seen: HashSet<String> = HashSet::from([session.id.clone()]);
    let mut current = session;
    while chain.len() < 100 {
        if !is_compression_child_on_conn(conn, &current)? {
            break;
        }
        let parent_id = current.parent_session_id.clone();
        let Some(parent_id) = parent_id else {
            break;
        };
        let Some(parent) = load_lineage_session(conn, &parent_id)? else {
            break;
        };
        if !seen.insert(parent.id.clone()) {
            break;
        }
        chain.push(parent.id.clone());
        current = parent;
    }
    chain.reverse();
    Ok(chain)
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
        // Same symlink-aware Constraint 1 guard as the writer door:
        // a symlinked path resolving onto the Python live DB (or
        // outside its own directory) refuses here too.
        let resolved = guard_owned_db_path_resolved(path)?;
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
        // Post-open identity check (TOCTOU), same as the writer
        // door: the lexical path was reopened above, so prove
        // SQLite opened the validated file before any read.
        verify_opened_db_identity(&conn, &resolved)?;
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

    /// Load a session's live transcript rows with durable ids, in
    /// transcript (id) order — same live-row filter as
    /// [`Self::load_messages`], plus the row id each message carries.
    pub fn load_transcript_rows(&self, session_id: &SessionId) -> StoreResult<Vec<TranscriptRow>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, role, content, tool_name, timestamp, display_metadata \
                 FROM messages WHERE session_id = ?1 AND active = 1 ORDER BY id ASC",
            )?;
            let rows = stmt.query_map([session_id.as_str()], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, f64>(4)?,
                    row.get::<_, Option<String>>(5)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows {
                let (id, role, content, tool_name, timestamp, display_metadata) = row?;
                out.push(TranscriptRow {
                    id,
                    role,
                    content: decode_content(content),
                    tool_name,
                    timestamp,
                    reactions: project_reactions(&decode_display_metadata(
                        display_metadata.as_deref(),
                    )),
                });
            }
            Ok(out)
        })
    }

    /// Verified resume lineage ids for `session_id`, root-first
    /// (see [`resume_lineage_ids_on_conn`]).
    pub fn resume_lineage_ids(&self, session_id: &SessionId) -> StoreResult<Vec<String>> {
        self.with_connection(|conn| resume_lineage_ids_on_conn(conn, session_id.as_str()))
    }

    /// Read one page of `session_id`'s prompt timeline (Python
    /// `read_session_timeline`): the verified resume lineage walked
    /// root-first in display order, keeping visible prompts only
    /// (active or compacted, non-carrier, not hidden/failed-turn,
    /// non-blank text) and collapsing duplicate logical prompts
    /// copied forward by continuation segments. `after_row_id` is
    /// a logical first-row cursor — paging resumes after it in
    /// display order, and a cursor no longer on the timeline
    /// restarts at the first prompt. `None` when the exact session
    /// id does not exist. Callers validate `limit` (1–500) and a
    /// nonnegative cursor; a nonpositive limit reads as one entry.
    pub fn read_session_timeline(
        &self,
        session_id: &SessionId,
        after_row_id: i64,
        limit: i64,
    ) -> StoreResult<Option<SessionTimeline>> {
        self.with_connection(|conn| {
            if load_session_on_conn(conn, session_id)?.is_none() {
                return Ok(None);
            }
            let lineage = resume_lineage_ids_on_conn(conn, session_id.as_str())?;
            let mut logical: Vec<TimelineEntry> = Vec::new();
            let mut positions: HashMap<LogicalPrompt, usize> = HashMap::new();
            for segment in &lineage {
                let mut stmt = conn.prepare(
                    "SELECT id, content, timestamp, message_uid, display_identity \
                     FROM messages WHERE session_id = ?1 AND role = 'user' \
                     AND (active = 1 OR compacted = 1) AND _compressed_summary = 0 \
                     AND COALESCE(display_kind, '') NOT IN ('hidden', 'failed_turn') \
                     ORDER BY id ASC",
                )?;
                let rows = stmt.query_map([segment.as_str()], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, f64>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<Vec<u8>>>(4)?,
                    ))
                })?;
                let mut candidates = Vec::new();
                for row in rows {
                    candidates.push(row?);
                }
                drop(stmt);
                for (row_id, content, timestamp, message_uid, display_identity) in candidates {
                    let preview =
                        timeline_preview(decode_content(content).as_deref().unwrap_or(""));
                    if preview.is_empty() {
                        continue;
                    }
                    let key = match message_uid {
                        Some(uid) if !uid.trim().is_empty() => LogicalPrompt::Uid(uid),
                        _ => match display_identity {
                            Some(identity) if !identity.is_empty() => {
                                LogicalPrompt::Identity(identity)
                            }
                            _ => LogicalPrompt::Row(segment.clone(), row_id),
                        },
                    };
                    match positions.get(&key) {
                        // Duplicate logical copy: the tip-most row
                        // wins as the lookable-up `row_id`; position,
                        // logical id, preview, and timestamp stay
                        // with the first display occurrence.
                        Some(&index) => logical[index].row_id = row_id,
                        None => {
                            positions.insert(key, logical.len());
                            logical.push(TimelineEntry {
                                row_id,
                                logical_row_id: row_id,
                                preview,
                                timestamp,
                            });
                        }
                    }
                }
            }
            let total = logical.len() as i64;
            let start = if after_row_id > 0 {
                match logical
                    .iter()
                    .position(|entry| entry.logical_row_id == after_row_id)
                {
                    Some(position) => position + 1,
                    // Disappeared cursor: restart at the first prompt.
                    None => 0,
                }
            } else {
                0
            };
            let take = limit.max(1) as usize;
            let entries: Vec<TimelineEntry> = logical.into_iter().skip(start).take(take).collect();
            let has_more = (start as i64) + (entries.len() as i64) < total;
            Ok(Some(SessionTimeline {
                entries,
                total,
                has_more,
            }))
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

    /// Seed a compression lineage for timeline tests: a compacted
    /// parent prompt (copied into the child under the same logical
    /// uid), a rewound parent prompt, and a child carrying a summary
    /// carrier, a tool row, a hidden prompt, and a second prompt.
    /// Returns `(parent_prompt_row, child_copy_row, second_row)`.
    fn seed_timeline_db(db: &Path) -> (i64, i64, i64) {
        let holder = crate::StoreHolder::open_own_db(db).expect("holder");
        let ids =
            holder
                .with_connection(|conn| {
                    conn.execute(
                        "INSERT INTO sessions (id, source, started_at, end_reason) \
                     VALUES ('tl-parent', 'desktop', 1000.0, 'compression')",
                        [],
                    )?;
                    conn.execute(
                        "INSERT INTO sessions (id, source, started_at, parent_session_id) \
                     VALUES ('tl-child', 'desktop', 1000.0, 'tl-parent')",
                        [],
                    )?;
                    let insert =
                        |session_id: &str,
                         role: &str,
                         content: &str,
                         ts: f64,
                         active: i64,
                         compacted: i64,
                         summary: i64,
                         display_kind: Option<&str>,
                         uid: Option<&str>|
                         -> rusqlite::Result<i64> {
                            conn.execute(
                        "INSERT INTO messages (session_id, role, content, timestamp, active, \
                         compacted, _compressed_summary, display_kind, message_uid) \
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                        rusqlite::params![
                            session_id, role, content, ts, active, compacted, summary,
                            display_kind, uid
                        ],
                    )?;
                            Ok(conn.last_insert_rowid())
                        };
                    // Compacted history in the parent; rewound row beside it.
                    let parent_prompt = insert(
                        "tl-parent",
                        "user",
                        "Compacted hello",
                        1.0,
                        0,
                        1,
                        0,
                        None,
                        Some("u1"),
                    )?;
                    insert(
                        "tl-parent",
                        "user",
                        "Rewound prompt",
                        1.5,
                        0,
                        0,
                        0,
                        None,
                        Some("u2"),
                    )?;
                    insert(
                        "tl-parent",
                        "assistant",
                        "parent reply",
                        1.6,
                        0,
                        1,
                        0,
                        None,
                        None,
                    )?;
                    // Child: summary carrier, copied logical prompt, tool
                    // body, second prompt, hidden prompt, blank prompt.
                    insert(
                        "tl-child",
                        "user",
                        "SUMMARY CARRIER",
                        2.0,
                        1,
                        0,
                        1,
                        None,
                        None,
                    )?;
                    let child_copy = insert(
                        "tl-child",
                        "user",
                        "Compacted hello",
                        1.0,
                        1,
                        0,
                        0,
                        None,
                        Some("u1"),
                    )?;
                    insert(
                        "tl-child",
                        "tool",
                        "TOOL BODY SECRET",
                        2.5,
                        1,
                        0,
                        0,
                        None,
                        None,
                    )?;
                    let second = insert(
                        "tl-child",
                        "user",
                        "Second prompt",
                        3.0,
                        1,
                        0,
                        0,
                        None,
                        Some("u3"),
                    )?;
                    insert(
                        "tl-child",
                        "user",
                        "Hidden prompt",
                        3.5,
                        1,
                        0,
                        0,
                        Some("hidden"),
                        Some("u4"),
                    )?;
                    insert("tl-child", "user", "   ", 4.0, 1, 0, 0, None, Some("u5"))?;
                    Ok((parent_prompt, child_copy, second))
                })
                .expect("seed timeline db");
        drop(holder);
        ids
    }

    #[test]
    fn desktop_timeline_uses_visible_prompt_rows_only() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let (parent_prompt, child_copy, _second) = seed_timeline_db(&db);
        let reader = ReadOnlyStore::open_read_only(&db).expect("reader");
        let timeline = reader
            .read_session_timeline(&SessionId::new("tl-child"), 0, 500)
            .expect("timeline")
            .expect("session exists");
        // Compacted prompt included once (duplicate logical copy in
        // the child deduped), rewound/hidden/carrier/blank prompts
        // suppressed, tool rows never appear.
        assert_eq!(timeline.total, 2, "{timeline:?}");
        assert!(!timeline.has_more, "{timeline:?}");
        assert_eq!(timeline.entries.len(), 2, "{timeline:?}");
        assert_eq!(timeline.entries[0].preview, "Compacted hello");
        assert_eq!(timeline.entries[0].timestamp, 1.0);
        // Logical cursor id is the first display row; the entry
        // row_id is the child copy messages/around can look up.
        assert_eq!(timeline.entries[0].logical_row_id, parent_prompt);
        assert_eq!(timeline.entries[0].row_id, child_copy);
        assert_eq!(timeline.entries[1].preview, "Second prompt");
        for entry in &timeline.entries {
            assert!(
                !entry.preview.contains("TOOL BODY")
                    && !entry.preview.contains("Rewound")
                    && !entry.preview.contains("Hidden")
                    && !entry.preview.contains("SUMMARY"),
                "suppressed content leaked: {entry:?}"
            );
        }
        // Exact-id rule: a partial id and a missing id read as absent.
        assert!(
            reader
                .read_session_timeline(&SessionId::new("tl-chil"), 0, 500)
                .expect("partial")
                .is_none()
        );
        assert!(
            reader
                .read_session_timeline(&SessionId::new("no-such"), 0, 500)
                .expect("missing")
                .is_none()
        );
    }

    #[test]
    fn desktop_timeline_cursor_and_profile_are_stable() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let (parent_prompt, child_copy, second) = seed_timeline_db(&db);
        let reader = ReadOnlyStore::open_read_only(&db).expect("reader");
        let sid = SessionId::new("tl-child");
        // Page 1 with limit 1.
        let page1 = reader
            .read_session_timeline(&sid, 0, 1)
            .expect("page1")
            .expect("exists");
        assert_eq!(page1.total, 2, "{page1:?}");
        assert!(page1.has_more, "{page1:?}");
        assert_eq!(page1.entries.len(), 1, "{page1:?}");
        assert_eq!(page1.entries[0].logical_row_id, parent_prompt);
        assert_eq!(page1.entries[0].row_id, child_copy);
        // Page 2 via the logical cursor returns the second prompt.
        let page2 = reader
            .read_session_timeline(&sid, parent_prompt, 1)
            .expect("page2")
            .expect("exists");
        assert_eq!(page2.entries.len(), 1, "{page2:?}");
        assert_eq!(page2.entries[0].preview, "Second prompt");
        assert_eq!(page2.entries[0].row_id, second);
        assert!(!page2.has_more, "{page2:?}");
        // Repeating page 1 is byte-stable.
        let again = reader
            .read_session_timeline(&sid, 0, 1)
            .expect("again")
            .expect("exists");
        assert_eq!(again.entries, page1.entries);
        assert_eq!(again.total, page1.total);
        // A cursor that disappeared restarts at the first prompt.
        let restarted = reader
            .read_session_timeline(&sid, 999_999, 1)
            .expect("restarted")
            .expect("exists");
        assert_eq!(restarted.entries, page1.entries);
        assert!(restarted.has_more, "{restarted:?}");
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
            holder.undo_to_message(&sid, ids[4]).expect("undo"),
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
                .compress_middle(&sid, 2, "SUMMARY")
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
            holder.undo_to_message(&sid, ids[4]).expect("undo"),
            2,
            "second user + its assistant"
        );
        assert_eq!(
            holder.undo_to_message(&sid, ids[4]).expect("undo again"),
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
            .undo_to_message(&sid, ids[2])
            .expect_err("assistant target must refuse");
        assert!(
            invalid_text(&err).is_some_and(|text| text.contains("must be a 'user' message")),
            "expected user-role refusal, got {err:?}"
        );
        // Target outside the session refuses.
        let err = holder
            .undo_to_message(&sid, 999_999)
            .expect_err("missing target must refuse");
        assert!(
            invalid_text(&err).is_some_and(|text| text.contains("not found in session")),
            "expected not-found refusal, got {err:?}"
        );
        // Missing session refuses NotFound.
        let err = holder
            .undo_to_message(&SessionId::new("nope"), ids[1])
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
        assert_eq!(holder.undo_to_message(&sid, ids[1]).expect("undo first"), 5);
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
                .compress_middle(&sid, 2, "SUMMARY")
                .expect("compress"),
            2
        );
        let err = holder
            .undo_to_message(&sid, ids[1])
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
        assert_eq!(holder.undo_to_message(&sid, ids[4]).expect("undo"), 2);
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
                .compress_middle(&sid, 2, "SUMMARY")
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
