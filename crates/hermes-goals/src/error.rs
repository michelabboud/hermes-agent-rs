//! Typed errors for the goals/loops core.
//!
//! Malformed stored JSON surfaces as [`GoalsError::Corrupt`] — never a
//! panic and never a silent reset to a fresh state (Python `load_goal`
//! logs a warning and returns `None`; the Rust port keeps the row and
//! names the corruption so a caller cannot mistake it for "no goal").

use crate::store::StoreError;

/// Errors raised by goal/loop state operations.
#[derive(Debug, thiserror::Error)]
pub enum GoalsError {
    /// Session id is empty or carries a forbidden shape.
    #[error("invalid session id: {0}")]
    InvalidSession(String),
    /// A key names another component's database file; refused outright.
    #[error("refusing foreign database key: {0}")]
    ForeignDbKey(String),
    /// Caller-supplied text failed validation (empty goal/prompt, bad pid, ...).
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// No goal row exists for the session.
    #[error("no goal for session {session}")]
    GoalNotFound { session: String },
    /// No loop row exists for the session.
    #[error("no loop for session {session}")]
    LoopNotFound { session: String },
    /// 1-based subgoal/gate index out of range.
    #[error("index out of range: {0}")]
    IndexOutOfRange(String),
    /// Status transition is not permitted by the state machine.
    #[error("invalid status transition: {from} -> {to}")]
    InvalidTransition { from: String, to: String },
    /// Compare-and-swap lost: the row changed under this writer.
    #[error("compare-and-swap conflict on key {key}")]
    Conflict { key: String },
    /// Stored JSON is malformed or names an unknown status/mode.
    #[error("corrupt stored state at {key}: {detail}")]
    Corrupt { key: String, detail: String },
    /// A checked counter increment overflowed `i64`.
    #[error("judge counter overflow: {counter}")]
    CounterOverflow { counter: &'static str },
    /// Bounded CAS retry loop exhausted its attempts.
    #[error("CAS retry budget exhausted on key {key} after {attempts} attempts")]
    RetryExhausted { key: String, attempts: u32 },
    /// The backing `state_meta` store failed.
    #[error("state_meta store error: {0}")]
    Store(#[from] StoreError),
    /// JSON codec failure (mirrors the session-rules codec errors).
    #[error("codec error: {0}")]
    Codec(#[from] hermes_session_rules::RulesError),
}

/// Convenience alias used across the crate.
pub type Result<T> = std::result::Result<T, GoalsError>;

impl GoalsError {
    pub fn corrupt(key: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::Corrupt {
            key: key.into(),
            detail: detail.into(),
        }
    }

    pub fn conflict(key: impl Into<String>) -> Self {
        Self::Conflict { key: key.into() }
    }
}
