//! Session persistence contract: the persist-before-execute turn hooks.
//!
//! The agent loop persists each turn's messages through [`SessionPort`]
//! *before* executing tools or calling the model again, so a crash mid-turn
//! never loses the record of what was already decided. Implementations must
//! honor that ordering: `append_messages` returning `Ok` means the batch is
//! durable; returning `Err` means nothing from the batch landed (atomic
//! batch), and the caller must not proceed as if it had.

use serde::{Deserialize, Serialize};

use crate::{ContractsResult, Uuid};

/// Durable identity of one conversation session (one `sessions` row segment).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(String);

impl SessionId {
    /// Wrap an existing session id.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Borrow the id as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Mint a fresh random session id.
    ///
    /// Convenience for callers that do not construct their own ids (gateway
    /// session keys, the Python store); a fresh id is never persisted by
    /// itself, only via [`SessionPort::ensure_session`].
    pub fn fresh() -> Self {
        Self(Uuid::new_v4().to_string())
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for SessionId {
    fn from(id: String) -> Self {
        Self(id)
    }
}

impl From<&str> for SessionId {
    fn from(id: &str) -> Self {
        Self(id.to_owned())
    }
}

/// Request to create-or-open a session row with [`SessionPort::ensure_session`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnsureSessionRequest {
    /// Session identity to ensure.
    pub session_id: SessionId,
    /// Session source (`"cli"`, `"gateway"`, `"cron"`, `"subagent"`, …);
    /// mirrors the Python `sessions.source` column.
    pub source: String,
    /// Parent session for branch/delegate/compression children, if any.
    pub parent_session_id: Option<SessionId>,
    /// Model pinned for the session, if known at creation time.
    pub model: Option<String>,
    /// Originating user id on gateway surfaces, if any.
    pub user_id: Option<String>,
    /// Gateway routing key for the conversation, if any.
    pub session_key: Option<String>,
}

/// Result of [`SessionPort::ensure_session`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRecord {
    /// The ensured session.
    pub session_id: SessionId,
    /// Session source as stored.
    pub source: String,
    /// Parent session, if any.
    pub parent_session_id: Option<SessionId>,
    /// `true` when this call created the row; `false` when it already existed.
    pub created: bool,
}

/// One message to persist; mirrors the append-relevant `messages` columns.
///
/// `timestamp` is seconds since the Unix epoch (the Python store uses REAL
/// epoch seconds). JSON-shaped fields stay as [`serde_json::Value`] here so
/// the contract carries no storage encoding decisions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessageRecord {
    /// Speaker role (`"user"`, `"assistant"`, `"tool"`, `"system"`, …).
    pub role: String,
    /// Message text content, if any.
    pub content: Option<String>,
    /// Tool name for `role = "tool"` rows, if any.
    pub tool_name: Option<String>,
    /// Serialized tool calls for assistant rows, if any.
    pub tool_calls: Option<serde_json::Value>,
    /// Id of the tool call this result answers, if any.
    pub tool_call_id: Option<String>,
    /// Epoch-seconds timestamp.
    pub timestamp: f64,
    /// Durable per-message identity when the caller stamped one; the store
    /// mints one otherwise.
    pub message_uid: Option<String>,
}

/// Replay fields on an assistant row. The active transport decides which
/// fields it can send and checks the issuer of provider-private data.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MessageReasoning {
    /// Readable reasoning text in the legacy alias.
    pub reasoning: Option<String>,
    /// Readable Chat Completions reasoning text.
    pub reasoning_content: Option<String>,
    /// Provider details, including ordered Messages blocks with their issuer.
    pub reasoning_details: Option<serde_json::Value>,
    /// Encrypted Responses items and their issuer metadata.
    pub codex_reasoning_items: Option<serde_json::Value>,
}

/// A transcript row with replay metadata for the model-facing reader.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayMessage {
    /// The ordinary transcript row.
    pub record: MessageRecord,
    /// Provider replay metadata.
    pub reasoning: MessageReasoning,
}

/// Atomic batch append request for [`SessionPort::append_messages`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppendMessagesRequest {
    /// Session receiving the batch.
    pub session_id: SessionId,
    /// Messages to append, in transcript order. All land or none do.
    pub messages: Vec<MessageRecord>,
}

/// Persist-before-execute session hooks used by the agent loop.
///
/// Implemented by the owning store (Wave 1: `hermes-store` over its own
/// `state.db`); fakes in tests record call order to prove persistence happens
/// before tool execution.
#[async_trait::async_trait]
pub trait SessionPort: Send + Sync {
    /// Create the session row if absent; return the existing row otherwise.
    ///
    /// Idempotent for a repeated identical request.
    async fn ensure_session(&self, request: EnsureSessionRequest)
    -> ContractsResult<SessionRecord>;

    /// Append one turn's messages as a single atomic, durable batch.
    ///
    /// Returns the number of messages inserted. `Ok` implies durability:
    /// callers execute tools and further model calls only after this returns.
    async fn append_messages(&self, request: AppendMessagesRequest) -> ContractsResult<usize>;

    /// Append a model response with replay fields in the same durable write.
    /// Ports without replay storage preserve the ordinary transcript.
    async fn append_message_with_reasoning(
        &self,
        session_id: &SessionId,
        message: ReplayMessage,
    ) -> ContractsResult<usize> {
        self.append_messages(AppendMessagesRequest {
            session_id: session_id.clone(),
            messages: vec![message.record],
        })
        .await
    }

    /// Load the session's messages in transcript order.
    async fn load_messages(&self, session_id: &SessionId) -> ContractsResult<Vec<MessageRecord>>;

    /// Load transcript rows and any replay fields retained by the port.
    async fn load_messages_with_reasoning(
        &self,
        session_id: &SessionId,
    ) -> ContractsResult<Vec<ReplayMessage>> {
        Ok(self
            .load_messages(session_id)
            .await?
            .into_iter()
            .map(|record| ReplayMessage {
                record,
                reasoning: MessageReasoning::default(),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContractsError;
    use std::sync::Mutex;

    /// Records persist-vs-execute ordering for the persist-before-execute rule.
    struct RecordingPort {
        log: Mutex<Vec<String>>,
        messages: Mutex<Vec<MessageRecord>>,
    }

    #[async_trait::async_trait]
    impl SessionPort for RecordingPort {
        async fn ensure_session(
            &self,
            request: EnsureSessionRequest,
        ) -> ContractsResult<SessionRecord> {
            self.log.lock().unwrap().push("ensure".into());
            Ok(SessionRecord {
                session_id: request.session_id,
                source: request.source,
                parent_session_id: request.parent_session_id,
                created: true,
            })
        }

        async fn append_messages(&self, request: AppendMessagesRequest) -> ContractsResult<usize> {
            let count = request.messages.len();
            self.messages.lock().unwrap().extend(request.messages);
            self.log.lock().unwrap().push("append".into());
            Ok(count)
        }

        async fn load_messages(
            &self,
            _session_id: &SessionId,
        ) -> ContractsResult<Vec<MessageRecord>> {
            if self.messages.lock().unwrap().is_empty() {
                return Err(ContractsError::NotFound {
                    kind: "session",
                    id: _session_id.to_string(),
                });
            }
            Ok(self.messages.lock().unwrap().clone())
        }
    }

    /// Minimal poll loop: the recording fake never pends, so no runtime
    /// dependency is needed in this storage-free crate.
    fn block_on<F: std::future::Future>(future: F) -> F::Output {
        use std::task::{Context, Poll, Waker};
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut future = Box::pin(future);
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("recording fake must never pend"),
        }
    }

    #[test]
    fn persist_before_execute_ordering() {
        let port = RecordingPort {
            log: Mutex::new(Vec::new()),
            messages: Mutex::new(Vec::new()),
        };
        let sid = SessionId::new("s-turn-1");
        let record = block_on(port.ensure_session(EnsureSessionRequest {
            session_id: sid.clone(),
            source: "cli".into(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        }))
        .unwrap();
        assert!(record.created);
        let inserted = block_on(port.append_messages(AppendMessagesRequest {
            session_id: sid.clone(),
            messages: vec![MessageRecord {
                role: "user".into(),
                content: Some("hi".into()),
                tool_name: None,
                tool_calls: None,
                tool_call_id: None,
                timestamp: 1_700_000_000.0,
                message_uid: None,
            }],
        }))
        .unwrap();
        assert_eq!(inserted, 1);
        assert_eq!(*port.log.lock().unwrap(), ["ensure", "append"]);
        assert_eq!(block_on(port.load_messages(&sid)).unwrap().len(), 1);
    }

    #[test]
    fn session_id_fresh_is_unique() {
        assert_ne!(SessionId::fresh(), SessionId::fresh());
        assert_eq!(SessionId::new("x").as_str(), "x");
        assert_eq!(SessionId::from("y").to_string(), "y");
    }
}
