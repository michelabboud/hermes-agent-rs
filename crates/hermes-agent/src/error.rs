//! Hard failures that abort a turn before it can produce a [`TurnResult`].
//!
//! Turn-level outcomes (budget exhausted, retries exhausted, interrupt,
//! mid-turn persistence failure) are *not* errors here: they fold into
//! [`TurnResult`] so callers handle one typed outcome per turn, mirroring
//! the Python result dict. This enum covers only pre-model persistence
//! failures — `ensure_session` / the initial user-message `append_messages`
//! — where no turn has started and the caller must decide whether to retry
//! the whole turn.

/// Failure returned before a turn could start.
#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    /// Session persistence failed before the first model call.
    #[error("session persistence failed before model call: {0}")]
    Session(#[from] hermes_contracts::ContractsError),
}

/// Result alias used across the agent loop.
pub type AgentResult<T> = Result<T, AgentError>;
