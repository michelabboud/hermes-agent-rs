//! Store-side repository traits (declared Wave 0; implemented Wave 1).
//!
//! These are the synchronous, rusqlite-shaped verbs behind the async
//! [`hermes_contracts::SessionPort`] surface. Wave 0 freezes the signatures
//! only — there are deliberately no implementations yet; `hermes-store`
//! Wave 1 (`W1-A`) provides them over the single-writer connection in
//! [`StoreHolder`](crate::StoreHolder).

use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId, SessionRecord,
};

use crate::StoreResult;

/// Session row operations.
pub trait SessionRepo: Send + Sync {
    /// Create the session row if absent; return the stored record.
    fn ensure_session(&self, request: &EnsureSessionRequest) -> StoreResult<SessionRecord>;

    /// Load one session record by id, if present.
    fn load_session(&self, session_id: &SessionId) -> StoreResult<Option<SessionRecord>>;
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
