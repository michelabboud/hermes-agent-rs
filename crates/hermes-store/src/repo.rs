//! Store-side repository traits (declared Wave 0; implemented Wave 1)
//! and their [`StoreHolder`] implementations — the synchronous,
//! rusqlite-shaped verbs behind the async
//! [`hermes_contracts::SessionPort`] surface.
//!
//! Write semantics mirror the Python path
//! (`persistence/sqlite/conversation/_store/{sessions,messages}.py`):
//!
//! - `ensure_session` is the keep-existing upsert: a repeat call never
//!   overwrites what an earlier writer set (the one exception is the
//!   `source = 'unknown'` accounting placeholder, which a later real
//!   source replaces), and a retired (deleted) id refuses recreation.
//! - `append_messages` is one `BEGIN IMMEDIATE` batch: every row lands
//!   or none does, counters aggregate in one UPDATE, and a
//!   compression-closed session refuses the batch untouched. On any
//!   failure nothing from the batch is durable and the error
//!   propagates — that atomic refusal is what lets the caller divert
//!   the batch (Python's agent flush diverts to its transcript rescue
//!   on replaced/quarantined stores; the store itself never partially
//!   lands a batch for the caller to rescue around).
//! - `load_messages` reads transcript order: insertion order by row
//!   id, never timestamp (clocks regress), live rows only.
//!
//! Deliberately narrower than the Python verbs, because the frozen
//! contracts carry only these fields: parent-metadata inheritance,
//! turn-lease/compression-lock write guards, transcript repair
//! (alternation/dedupe), and display-identity hashing are deferred;
//! the fields they would fill stay NULL/default (see lib docs).

use std::collections::HashSet;
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_contracts::{
    AppendMessagesRequest, ContractsError, EnsureSessionRequest, MessageReasoning, MessageRecord,
    ReplayMessage, SessionId, SessionRecord,
};
use rusqlite::{Connection, OptionalExtension};

use crate::holder::{TRANSCRIPT_WRITE_PATIENCE_S, is_busy_error};
use crate::{StoreError, StoreHolder, StoreResult};

/// Session row operations.
pub trait SessionRepo: Send + Sync {
    /// Create the session row if absent; return the stored record.
    fn ensure_session(&self, request: &EnsureSessionRequest) -> StoreResult<SessionRecord>;

    /// Load one session record by id, if present.
    fn load_session(&self, session_id: &SessionId) -> StoreResult<Option<SessionRecord>>;

    /// Count of empty, ended, non-archived, unpinned sessions (Python
    /// `SessionRepository.count_empty` /
    /// `count_empty_sessions`): `message_count = 0`, `ended_at` set,
    /// not archived, no `messages` rows at all, and neither pinned
    /// nor an unpinned compression continuation of a pinned segment.
    fn count_empty(&self) -> StoreResult<u64>;
}

/// Message append/load operations.
pub trait MessageRepo: Send + Sync {
    /// Append one batch atomically; returns the inserted count.
    fn append_messages(&self, request: &AppendMessagesRequest) -> StoreResult<usize>;

    /// Load a session's messages in transcript order.
    fn load_messages(&self, session_id: &SessionId) -> StoreResult<Vec<MessageRecord>>;
}

/// Session lineage walks (branch / delegate / reset / compression children).
pub trait LineageRepo: Send + Sync {
    /// Direct children of one session.
    fn children(&self, parent_session_id: &SessionId) -> StoreResult<Vec<SessionRecord>>;

    /// Ancestor chain of one session, nearest parent first.
    fn ancestors(&self, session_id: &SessionId) -> StoreResult<Vec<SessionRecord>>;
}

/// `state_meta` key prefix fencing a deleted session id from recreation
/// (Python `RETIRED_PREFIX`).
pub(crate) const RETIRED_PREFIX: &str = "gateway.retired_session.v1.";

/// Reserved stored-content prefix for structured content (Python
/// `_CONTENT_JSON_PREFIX`). Contract content is always text, so only
/// the escaping direction matters: a literal string carrying the
/// prefix is JSON-string-wrapped on write and unwrapped on read.
const CONTENT_JSON_PREFIX: &str = "\u{0}json:";

/// Sane epoch window for message timestamps (Python `EPOCH_MIN`/`EPOCH_MAX`);
/// an out-of-window or non-finite value coerces to the store clock on
/// write (`_coerce_timestamp`), never persists as-is.
const EPOCH_MAX: f64 = 4_200_000_000.0;

/// Current epoch seconds as the store keeps them (`REAL` floats).
fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn invalid_input(message: impl Into<String>) -> StoreError {
    StoreError::Contracts(ContractsError::InvalidInput(message.into()))
}

/// Encode contract content for the `content` column (Python
/// `_encode_content`, string branch).
pub(crate) fn encode_content(content: &Option<String>) -> Option<String> {
    content.as_ref().map(|text| {
        if text.starts_with(CONTENT_JSON_PREFIX) {
            format!(
                "{CONTENT_JSON_PREFIX}{}",
                serde_json::to_string(text).unwrap_or_default()
            )
        } else {
            text.clone()
        }
    })
}

/// Reverse [`encode_content`] (Python `_decode_content`): a
/// reserved-prefix string that is not valid JSON reads back raw.
/// Structured stored content (written by other paths as parts JSON)
/// surfaces as its JSON text — the contract carries text only.
pub(crate) fn decode_content(stored: Option<String>) -> Option<String> {
    let text = stored?;
    let Some(rest) = text.strip_prefix(CONTENT_JSON_PREFIX) else {
        return Some(text);
    };
    match serde_json::from_str::<serde_json::Value>(rest) {
        Ok(serde_json::Value::String(decoded)) => Some(decoded),
        Ok(other) => Some(other.to_string()),
        Err(_) => Some(text),
    }
}

/// Stored `tool_calls` text for one record: Python binds
/// `json.dumps(tool_calls)` when truthy, else NULL (an empty list or
/// object is falsy there and stores NULL here too). The stored JSON is
/// semantically equal to Python's; whitespace and non-ASCII escaping
/// follow `serde_json`, not `json.dumps` defaults.
fn encode_optional_json(value: &Option<serde_json::Value>) -> Option<String> {
    match value {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Array(items)) if items.is_empty() => None,
        Some(serde_json::Value::Object(map)) if map.is_empty() => None,
        Some(other) => Some(other.to_string()),
    }
}

/// Tool-call count of one parsed `tool_calls` value (Python
/// `_tool_calls_count`): list length, 1 for any other truthy value.
fn tool_calls_count(value: &Option<serde_json::Value>) -> i64 {
    match value {
        None | Some(serde_json::Value::Null) => 0,
        Some(serde_json::Value::Array(items)) => items.len() as i64,
        Some(_) => 1,
    }
}

/// Coerce a contract timestamp the way the write path does: finite and
/// inside the sane epoch window passes (signed zero normalized to
/// `0.0`, as SQLite reads it back); anything else takes the store
/// clock — a bad row is never persisted verbatim.
fn coerce_timestamp(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && (0.0..=EPOCH_MAX).contains(&value) {
        if value == 0.0 { 0.0 } else { value }
    } else {
        fallback
    }
}

/// Keep-existing session upsert (Python `insert_session_row_in_transaction`,
/// contract-fields subset). `model`/`user_id`/`session_key`/
/// `parent_session_id` fill only NULLs; `cwd` fills an unset value
/// when the caller supplies a directory for existing sessions;
/// `source` replaces only the
/// `unknown` accounting placeholder; `created_source` follows the
/// unset-values rule (`''`/`unknown`/`local` never stamp over a real
/// source, and `local` never stamps at all).
const ENSURE_SESSION_SQL: &str = r#"INSERT INTO sessions (
    id, source, created_source, user_id, session_key, parent_session_id, model, started_at, cwd
) VALUES (?1, ?2, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
 ON CONFLICT(id) DO UPDATE SET
    source = CASE WHEN sessions.source = 'unknown' THEN excluded.source ELSE sessions.source END,
    model = COALESCE(sessions.model, excluded.model),
    user_id = COALESCE(sessions.user_id, excluded.user_id),
    session_key = COALESCE(sessions.session_key, excluded.session_key),
    parent_session_id = COALESCE(sessions.parent_session_id, excluded.parent_session_id),
    cwd = COALESCE(NULLIF(sessions.cwd, ''), ?9, sessions.cwd),
    created_source = CASE WHEN COALESCE(sessions.created_source, '') IN ('', 'unknown', 'local')
        THEN COALESCE(NULLIF(excluded.created_source, 'local'), sessions.created_source)
        ELSE sessions.created_source END"#;

/// One stored session row reduced to the contract record.
fn stored_session_record(
    conn: &Connection,
    session_id: &SessionId,
    created: bool,
) -> StoreResult<SessionRecord> {
    let row: Option<(String, Option<String>)> = conn
        .query_row(
            "SELECT source, parent_session_id FROM sessions WHERE id = ?1",
            [session_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    match row {
        Some((source, parent)) => Ok(SessionRecord {
            session_id: session_id.clone(),
            source,
            parent_session_id: parent.map(SessionId::new),
            created,
        }),
        None => Err(StoreError::Contracts(ContractsError::NotFound {
            kind: "session",
            id: session_id.to_string(),
        })),
    }
}

/// Load one session record on an already-open connection (shared by the
/// writer holder and the read-only door).
pub(crate) fn load_session_on_conn(
    conn: &Connection,
    session_id: &SessionId,
) -> StoreResult<Option<SessionRecord>> {
    let row: Option<(String, Option<String>)> = conn
        .query_row(
            "SELECT source, parent_session_id FROM sessions WHERE id = ?1",
            [session_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    Ok(row.map(|(source, parent)| SessionRecord {
        session_id: session_id.clone(),
        source,
        parent_session_id: parent.map(SessionId::new),
        created: false,
    }))
}

/// Empty-sweep count SQL (Python `_EMPTY_SWEEP_WHERE` in
/// `persistence/sqlite/conversation/_store/sessions.py`, built from
/// `_EMPTY_SESSION_WHERE` + `_not_pinned_sql` in `sql_common.py`):
/// a session is empty only when BOTH the counter reads zero AND no
/// `messages` row exists (a rewound/compacted chat reads
/// `message_count = 0` while soft-archived rows remain the only
/// transcript copy), it has ended, is not archived, and is neither
/// pinned nor inside the compression-continuation tail of a pinned
/// segment (branch/delegate/reset forks and tool sessions are not
/// continuations). `ended_at` guards a fresh session's first message.
const COUNT_EMPTY_SQL: &str = r#"WITH RECURSIVE tail(id) AS (
    SELECT c.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id
     WHERE COALESCE(p.pinned, 0) = 1 AND p.end_reason = 'compression'
       AND COALESCE(json_extract((CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE json_object() END), '$._branched_from'), '') != p.id
       AND COALESCE(json_extract((CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE json_object() END), '$._delegate_from'), '') != p.id
       AND COALESCE(json_extract((CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE json_object() END), '$._reset_from'), '') != p.id
       AND COALESCE(c.source, '') != 'tool'
    UNION
    SELECT c.id FROM tail t JOIN sessions p ON p.id = t.id JOIN sessions c ON c.parent_session_id = p.id
     WHERE p.end_reason = 'compression'
       AND COALESCE(json_extract((CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE json_object() END), '$._branched_from'), '') != p.id
       AND COALESCE(json_extract((CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE json_object() END), '$._delegate_from'), '') != p.id
       AND COALESCE(json_extract((CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE json_object() END), '$._reset_from'), '') != p.id
       AND COALESCE(c.source, '') != 'tool'
) SELECT COUNT(*) FROM sessions WHERE
    message_count = 0 AND ended_at IS NOT NULL AND archived = 0
    AND NOT EXISTS (SELECT 1 FROM messages WHERE messages.session_id = sessions.id)
    AND COALESCE(sessions.pinned, 0) = 0
    AND sessions.id NOT IN (SELECT id FROM tail)"#;

/// Count empty, ended, non-archived, unpinned sessions on an
/// already-open connection (shared by writer and read-only doors).
pub(crate) fn count_empty_on_conn(conn: &Connection) -> StoreResult<u64> {
    let count: i64 = conn.query_row(COUNT_EMPTY_SQL, [], |row| row.get(0))?;
    Ok(count.max(0) as u64)
}

/// Load a session's live messages in transcript (id) order on an
/// already-open connection (shared by writer and read-only doors).
pub(crate) fn load_messages_on_conn(
    conn: &Connection,
    session_id: &SessionId,
) -> StoreResult<Vec<MessageRecord>> {
    Ok(load_replay_messages_on_conn(conn, session_id, false)?
        .into_iter()
        .map(|message| message.record)
        .collect())
}

fn load_replay_messages_on_conn(
    conn: &Connection,
    session_id: &SessionId,
    with_reasoning: bool,
) -> StoreResult<Vec<ReplayMessage>> {
    let fields = if with_reasoning {
        "reasoning, reasoning_content, reasoning_details, codex_reasoning_items"
    } else {
        "NULL, NULL, NULL, NULL"
    };
    let mut stmt = conn.prepare(&format!(
        "SELECT role, content, tool_name, tool_calls, tool_call_id, timestamp, message_uid, {fields} \
         FROM messages WHERE session_id = ?1 AND active = 1 ORDER BY id ASC",
    ))?;
    let rows = stmt.query_map([session_id.as_str()], |row| {
        let json = |index| -> rusqlite::Result<Option<serde_json::Value>> {
            Ok(row
                .get::<_, Option<String>>(index)?
                .and_then(|text| serde_json::from_str(&text).ok()))
        };
        Ok(ReplayMessage {
            record: MessageRecord {
                role: row.get(0)?,
                content: decode_content(row.get(1)?),
                tool_name: row.get(2)?,
                tool_calls: json(3)?,
                tool_call_id: row.get(4)?,
                timestamp: row.get(5)?,
                message_uid: row.get(6)?,
            },
            reasoning: MessageReasoning {
                reasoning: row.get(7)?,
                reasoning_content: row.get(8)?,
                reasoning_details: json(9)?,
                codex_reasoning_items: json(10)?,
            },
        })
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

/// Load a session's live user turns (rewind targets) on an already-open
/// connection (shared by the writer holder and the read-only door):
/// active, non-carrier `user` rows in id order, with `through_row_id`
/// naming the newest active row before each turn (`None` for the first
/// turn, whose fork-through is a plain new session).
///
/// `hidden`/`failed_turn` display rows are excluded, mirroring the
/// holder-side newest-user-row lookup (`holder.rs`): a failed or
/// hidden turn is not a rewind target.
pub(crate) fn load_user_turns_on_conn(
    conn: &Connection,
    session_id: &SessionId,
) -> StoreResult<Vec<crate::read_only::UserTurnTarget>> {
    let mut stmt = conn.prepare(
        "SELECT id, content FROM messages WHERE session_id = ?1 AND role = 'user' \
         AND active = 1 AND _compressed_summary = 0 \
         AND COALESCE(display_kind, '') NOT IN ('hidden', 'failed_turn') \
         ORDER BY id ASC",
    )?;
    let rows = stmt.query_map([session_id.as_str()], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, Option<String>>(1)?))
    })?;
    let mut turns: Vec<(i64, Option<String>)> = Vec::new();
    for row in rows {
        turns.push(row?);
    }
    drop(stmt);
    let mut active_stmt = conn
        .prepare("SELECT id FROM messages WHERE session_id = ?1 AND active = 1 ORDER BY id ASC")?;
    let active_rows = active_stmt.query_map([session_id.as_str()], |row| row.get::<_, i64>(0))?;
    let mut active_ids: Vec<i64> = Vec::new();
    for row in active_rows {
        active_ids.push(row?);
    }
    drop(active_stmt);
    let mut out = Vec::with_capacity(turns.len());
    for (index, (row_id, content)) in turns.into_iter().enumerate() {
        let through_row_id = if index == 0 {
            None
        } else {
            let predecessor = active_ids.partition_point(|id| *id < row_id);
            predecessor
                .checked_sub(1)
                .and_then(|i| active_ids.get(i))
                .copied()
        };
        out.push(crate::read_only::UserTurnTarget {
            row_id,
            text: decode_content(content).unwrap_or_default(),
            turn: index + 1,
            through_row_id,
        });
    }
    Ok(out)
}

impl StoreHolder {
    /// Ensure the session and fill its working directory if one was supplied
    /// and the row does not already carry a directory.
    pub fn ensure_session_with_cwd(
        &self,
        request: &EnsureSessionRequest,
        cwd: Option<&std::path::Path>,
    ) -> StoreResult<SessionRecord> {
        self.ensure_session_with_cwd_update(request, cwd, cwd)
    }

    /// Ensure the session, recording the directory only on insertion.
    pub fn ensure_session_with_initial_cwd(
        &self,
        request: &EnsureSessionRequest,
        cwd: Option<&std::path::Path>,
    ) -> StoreResult<SessionRecord> {
        self.ensure_session_with_cwd_update(request, cwd, None)
    }

    fn ensure_session_with_cwd_update(
        &self,
        request: &EnsureSessionRequest,
        initial_cwd: Option<&std::path::Path>,
        existing_cwd: Option<&std::path::Path>,
    ) -> StoreResult<SessionRecord> {
        if request.session_id.as_str().is_empty() {
            return Err(invalid_input("session_id must be non-empty"));
        }
        if request.source.is_empty() {
            return Err(invalid_input("source must be non-empty"));
        }
        let session_id = request.session_id.clone();
        self.run_write(TRANSCRIPT_WRITE_PATIENCE_S, |conn| {
            let prior: Option<Option<String>> = conn
                .query_row(
                    "SELECT parent_session_id FROM sessions WHERE id = ?1",
                    [session_id.as_str()],
                    |row| row.get(0),
                )
                .optional()?;
            let created = prior.is_none();
            if created {
                let retired: Option<i64> = conn
                    .query_row(
                        "SELECT 1 FROM state_meta WHERE key = ?1",
                        [format!("{RETIRED_PREFIX}{session_id}")],
                        |row| row.get(0),
                    )
                    .optional()?;
                if retired.is_some() {
                    return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                        "session {session_id} was deleted; its id cannot be reused"
                    ))));
                }
            }
            conn.execute(
                ENSURE_SESSION_SQL,
                rusqlite::params![
                    session_id.as_str(),
                    request.source,
                    request.user_id,
                    request.session_key,
                    request.parent_session_id.as_ref().map(|id| id.as_str()),
                    request.model,
                    now_epoch(),
                    initial_cwd.map(|dir| dir.to_string_lossy()),
                    existing_cwd.map(|dir| dir.to_string_lossy()),
                ],
            )?;
            stored_session_record(conn, &session_id, created)
        })
    }
}

impl SessionRepo for StoreHolder {
    fn ensure_session(&self, request: &EnsureSessionRequest) -> StoreResult<SessionRecord> {
        self.ensure_session_with_cwd(request, None)
    }

    fn load_session(&self, session_id: &SessionId) -> StoreResult<Option<SessionRecord>> {
        self.with_connection(|conn| load_session_on_conn(conn, session_id))
    }

    fn count_empty(&self) -> StoreResult<u64> {
        self.with_connection(count_empty_on_conn)
    }
}

/// Insert column list for one contract message (Python
/// `_INSERT_MESSAGE_SQL`): fields the contract does not carry bind
/// NULL/0 exactly as the Python writer binds its defaults, and
/// `active` binds 1 explicitly so a reconciler-added column without
/// its default can never hide the row. `display_identity` stays NULL:
/// the display-order trigger assigns `display_order = id`, and the
/// dedupe hashing that groups display copies is deferred.
const INSERT_MESSAGE_SQL: &str = "INSERT INTO messages (session_id, role, content, tool_call_id,\
    tool_calls, tool_name, effect_disposition, timestamp, token_count, finish_reason,\
    reasoning, reasoning_content, reasoning_details, codex_reasoning_items,\
    codex_message_items, platform_message_id, observed, _compressed_summary, active,\
    api_content, display_kind, display_metadata, display_identity, message_uid,\
    absorbed_message_uids, tool_call_uids, tool_call_uid)\
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27)";

impl StoreHolder {
    fn append_message_rows(
        &self,
        session_id: &SessionId,
        messages: &[MessageRecord],
        reasoning: Option<&MessageReasoning>,
    ) -> StoreResult<usize> {
        if messages.is_empty() {
            return Ok(0);
        }
        // Validate the whole batch before any write, so a bad row
        // refuses atomically with nothing to roll back (Python
        // `NewMessage.__post_init__` role rule). Timestamps coerce
        // instead of refusing, mirroring `_coerce_timestamp`.
        for message in messages {
            if message.role.is_empty() {
                return Err(invalid_input("message role must be non-empty"));
            }
        }
        let fallback_ts = now_epoch();
        self.run_write(TRANSCRIPT_WRITE_PATIENCE_S, |conn| {
            let end_reason: Option<Option<String>> = conn
                .query_row(
                    "SELECT end_reason FROM sessions WHERE id = ?1",
                    [session_id.as_str()],
                    |row| row.get(0),
                )
                .optional()?;
            let Some(end_reason) = end_reason else {
                return Err(StoreError::Contracts(ContractsError::NotFound {
                    kind: "session",
                    id: session_id.to_string(),
                }));
            };
            if end_reason.as_deref() == Some("compression") {
                return Err(StoreError::CompressionClosed {
                    session_id: session_id.to_string(),
                });
            }
            let mut tool_calls_total: i64 = 0;
            for message in messages {
                let timestamp = coerce_timestamp(message.timestamp, fallback_ts);
                conn.execute(
                    INSERT_MESSAGE_SQL,
                    rusqlite::params![
                        session_id.as_str(),
                        message.role,
                        encode_content(&message.content),
                        message.tool_call_id,
                        encode_optional_json(&message.tool_calls),
                        message.tool_name,
                        Option::<String>::None,
                        timestamp,
                        Option::<i64>::None,
                        Option::<String>::None,
                        reasoning.and_then(|r| r.reasoning.as_deref()),
                        reasoning.and_then(|r| r.reasoning_content.as_deref()),
                        reasoning.and_then(|r| encode_optional_json(&r.reasoning_details)),
                        reasoning.and_then(|r| encode_optional_json(&r.codex_reasoning_items)),
                        Option::<String>::None,
                        Option::<String>::None,
                        0i64,
                        0i64,
                        1i64,
                        Option::<String>::None,
                        Option::<String>::None,
                        Option::<String>::None,
                        Option::<Vec<u8>>::None,
                        message.message_uid,
                        Option::<String>::None,
                        Option::<String>::None,
                        Option::<String>::None,
                    ],
                )?;
                tool_calls_total += tool_calls_count(&message.tool_calls);
            }
            let inserted = messages.len() as i64;
            if tool_calls_total > 0 {
                conn.execute(
                    "UPDATE sessions SET message_count = message_count + ?1, \
                     tool_call_count = tool_call_count + ?2 WHERE id = ?3",
                    rusqlite::params![inserted, tool_calls_total, session_id.as_str()],
                )?;
            } else {
                conn.execute(
                    "UPDATE sessions SET message_count = message_count + ?1 WHERE id = ?2",
                    rusqlite::params![inserted, session_id.as_str()],
                )?;
            }
            Ok(messages.len())
        })
    }
}

impl MessageRepo for StoreHolder {
    fn append_messages(&self, request: &AppendMessagesRequest) -> StoreResult<usize> {
        self.append_message_rows(&request.session_id, &request.messages, None)
    }

    fn load_messages(&self, session_id: &SessionId) -> StoreResult<Vec<MessageRecord>> {
        // A session with no rows (or no row at all) loads as empty,
        // mirroring Python `get_messages`; absence is not an error here.
        self.with_connection(|conn| load_messages_on_conn(conn, session_id))
    }
}

impl LineageRepo for StoreHolder {
    fn children(&self, parent_session_id: &SessionId) -> StoreResult<Vec<SessionRecord>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, source, parent_session_id FROM sessions \
                 WHERE parent_session_id = ?1 ORDER BY started_at ASC, id ASC",
            )?;
            let rows = stmt.query_map([parent_session_id.as_str()], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })?;
            let mut out = Vec::new();
            for row in rows {
                let (id, source, parent) = row?;
                out.push(SessionRecord {
                    session_id: SessionId::new(id),
                    source,
                    parent_session_id: parent.map(SessionId::new),
                    created: false,
                });
            }
            Ok(out)
        })
    }

    fn ancestors(&self, session_id: &SessionId) -> StoreResult<Vec<SessionRecord>> {
        self.with_connection(|conn| {
            let mut out = Vec::new();
            let mut visited: HashSet<String> = HashSet::new();
            let mut current = session_id.clone();
            loop {
                if !visited.insert(current.to_string()) {
                    break; // Cycle in corrupt parent edges: stop, never spin.
                }
                let parent: Option<Option<String>> = conn
                    .query_row(
                        "SELECT parent_session_id FROM sessions WHERE id = ?1",
                        [current.as_str()],
                        |row| row.get(0),
                    )
                    .optional()?;
                let Some(Some(parent_id)) = parent else {
                    break;
                };
                let parent_session = SessionId::new(parent_id);
                match load_session_on_conn(conn, &parent_session)? {
                    Some(record) => {
                        current = parent_session;
                        out.push(record);
                    }
                    None => break,
                }
            }
            Ok(out)
        })
    }
}

/// Map a store failure onto the contract taxonomy at the async edge.
fn to_contracts(err: StoreError) -> ContractsError {
    match err {
        StoreError::Contracts(inner) => inner,
        StoreError::CompressionClosed { session_id } => ContractsError::Conflict(format!(
            "compression_closed: session {session_id} is closed by compression; append refused"
        )),
        StoreError::WriteBusy { waited_s } => ContractsError::Backend(format!(
            "database is locked: write waited {waited_s:.1}s without acquiring the write lock"
        )),
        StoreError::WriterLockHeld {
            db_path,
            holder_pid: _,
            holder_detail,
            waited_s,
        } => ContractsError::Backend(format!(
            "another hermes process{holder_detail} holds the writer lock for {db_path} (waited {waited_s:.1}s); close that session's terminal or send it SIGTERM to release the lock (SIGKILL only as a last resort), or use a different HERMES_HOME/profile for a concurrent session"
        )),
        StoreError::UnsupportedVersion { found } => ContractsError::Backend(format!(
            "unsupported schema version {found}: newer than this build"
        )),
        StoreError::LockPoisoned => ContractsError::Backend("writer lock poisoned".to_owned()),
        StoreError::Sqlite(inner) => {
            if is_busy_error(&inner) {
                ContractsError::Backend(format!("database is locked: {inner}"))
            } else {
                ContractsError::Backend(format!("sqlite: {inner}"))
            }
        }
        StoreError::Io(inner) => ContractsError::Backend(format!("io: {inner}")),
        StoreError::Corruption { path, detail } => ContractsError::Backend(format!(
            "state database {path} has canonical corruption ({detail}); restore from a backup or recover manually — automatic repair covers derived indexes only"
        )),
    }
}

#[async_trait::async_trait]
impl hermes_contracts::SessionPort for StoreHolder {
    async fn ensure_session(
        &self,
        request: EnsureSessionRequest,
    ) -> hermes_contracts::ContractsResult<SessionRecord> {
        <Self as SessionRepo>::ensure_session(self, &request).map_err(to_contracts)
    }

    async fn append_messages(
        &self,
        request: AppendMessagesRequest,
    ) -> hermes_contracts::ContractsResult<usize> {
        <Self as MessageRepo>::append_messages(self, &request).map_err(to_contracts)
    }

    async fn append_message_with_reasoning(
        &self,
        session_id: &SessionId,
        message: ReplayMessage,
    ) -> hermes_contracts::ContractsResult<usize> {
        self.append_message_rows(session_id, &[message.record], Some(&message.reasoning))
            .map_err(to_contracts)
    }

    async fn load_messages_with_reasoning(
        &self,
        session_id: &SessionId,
    ) -> hermes_contracts::ContractsResult<Vec<ReplayMessage>> {
        self.with_connection(|conn| load_replay_messages_on_conn(conn, session_id, true))
            .map_err(to_contracts)
    }

    async fn load_messages(
        &self,
        session_id: &SessionId,
    ) -> hermes_contracts::ContractsResult<Vec<MessageRecord>> {
        self.with_connection(|conn| load_messages_on_conn(conn, session_id))
            .map_err(to_contracts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_msg(content: &str) -> MessageRecord {
        MessageRecord {
            role: "user".to_owned(),
            content: Some(content.to_owned()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        }
    }

    #[test]
    fn session_working_directory_is_filled_once() {
        use std::path::Path;

        let dir = tempfile::tempdir().expect("tempdir");
        let store = StoreHolder::open_own_db(&dir.path().join("state.db")).expect("store");
        let request = |id| EnsureSessionRequest {
            session_id: SessionId::new(id),
            source: "cli".to_owned(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        };
        let new = request("fresh");
        let legacy = request("legacy");
        store.ensure_session(&legacy).expect("legacy session");
        for request in [&new, &legacy] {
            store
                .ensure_session_with_cwd(request, Some(Path::new("/original")))
                .expect("record cwd");
            store
                .ensure_session_with_cwd(request, Some(Path::new("/other")))
                .expect("resume elsewhere");
            let saved: String = store
                .with_connection(|conn| {
                    Ok(conn.query_row(
                        "SELECT cwd FROM sessions WHERE id = ?1",
                        [request.session_id.as_str()],
                        |row| row.get(0),
                    )?)
                })
                .expect("read cwd");
            assert_eq!(saved, "/original");
        }
    }

    #[test]
    fn load_user_turns_excludes_hidden_and_failed_turn_rows() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = dir.path().join("state.db");
        let holder = StoreHolder::open_own_db(&db).expect("open own db");
        let sid = SessionId::new("display-kind-session");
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
                messages: vec![
                    user_msg("visible-turn"),
                    user_msg("hidden-turn"),
                    user_msg("failed-turn"),
                    user_msg("second-visible"),
                ],
            })
            .expect("append");
        // The append path binds display_kind NULL (Python writer
        // default); stamp the two display kinds directly, as the
        // Python display writer would.
        holder
            .with_connection(|conn| {
                conn.execute(
                    "UPDATE messages SET display_kind = 'hidden' WHERE content = 'hidden-turn'",
                    [],
                )?;
                conn.execute(
                    "UPDATE messages SET display_kind = 'failed_turn' WHERE content = 'failed-turn'",
                    [],
                )?;
                Ok(())
            })
            .expect("stamp display kinds");
        let turns = holder
            .with_connection(|conn| load_user_turns_on_conn(conn, &sid))
            .expect("load turns");
        let texts: Vec<&str> = turns.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["visible-turn", "second-visible"]);
        assert_eq!(turns[0].turn, 1);
        assert_eq!(turns[1].turn, 2);
        assert_eq!(turns[0].through_row_id, None);
        assert!(
            turns[1].through_row_id.is_some(),
            "second visible turn forks through the newest active row before it"
        );
    }
}
