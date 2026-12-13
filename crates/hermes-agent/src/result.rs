//! Typed turn result: the Wave 1 subset of the Python `run_conversation`
//! result dict (`final_response`, `api_calls`, `completed`, `failed`,
//! `interrupted`, `turn_exit_reason`, plus `messages` replaced by its length
//! — the full transcript lives behind `SessionPort`, not in the result).
//!
//! `turn_exit_reason` values are the same strings Python stamps on the dict
//! (`agent/conversation_loop.py` `_turn_exit_reason`), so gateway/CLI code
//! ported later sees identical diagnostics.

use serde::{Deserialize, Serialize};

/// Turn finished with a final assistant text response.
pub const REASON_TEXT_RESPONSE: &str = "text_response";
/// Iteration budget (or `max_iterations`) exhausted before a final response.
pub const REASON_BUDGET_EXHAUSTED: &str = "budget_exhausted";
/// Cancellation token fired at an iteration/API boundary.
pub const REASON_INTERRUPTED: &str = "interrupted";
/// Transport retry cap spent without any usable response.
pub const REASON_ALL_RETRIES_EXHAUSTED: &str = "all_retries_exhausted_no_response";
/// A mid-turn `append_messages` batch failed (partial turn preserved).
pub const REASON_SESSION_PERSISTENCE_FAILED: &str = "session_persistence_failed";
/// Repeated hard errors hit the outer-error bound (Python `_MAX_OUTER_LOOP_ERRORS`).
pub const REASON_OUTER_LOOP_ERROR_BOUND: &str = "outer_loop_error_bound_exceeded";
/// Python's initial `_turn_exit_reason` before any exit path stamps it.
pub const REASON_UNKNOWN: &str = "unknown";
/// Context overflow survived every byte-scored compression attempt (or the
/// transcript could not shrink); Python `stamp_failure(reason="context_overflow")`.
pub const REASON_CONTEXT_OVERFLOW: &str = "context_overflow";
/// Provider safety filter rejected the request; never resent unchanged.
/// Python refuses to persist content-policy turns — this subset fails the
/// turn and persists no assistant row (erase semantics deferred).
pub const REASON_CONTENT_POLICY: &str = "content_policy_blocked";
/// Authentication rejected and no credential pool is wired yet (W2-A2).
pub const REASON_AUTH_FAILED: &str = "auth_failed";
/// Billing/credit wall and no credential pool is wired yet (W2-A2).
pub const REASON_BILLING_FAILED: &str = "billing_failed";
/// Deterministic request rejection (bad shape, unknown model); fail fast.
pub const REASON_NON_RETRYABLE: &str = "non_retryable_error";
/// Empty-response re-prompts exhausted without visible text (Wave 2 ladder).
pub const REASON_EMPTY_RESPONSE: &str = "empty_response_exhausted";
/// Length continuations exhausted; the joined partial is the final text
/// but the turn did not complete (Python truncation ceiling exit).
pub const REASON_TRUNCATED: &str = "truncated";
/// Wedged stream exhausted its retries; partial text stayed preserved.
pub const REASON_STREAM_INTERRUPTED: &str = "stream_interrupted";

/// Typed outcome of one [`run_conversation`](crate::Agent::run_conversation) turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnResult {
    /// Final assistant text, when the turn produced one. On failure this
    /// carries the error detail (mirroring Python's error envelopes); on
    /// interrupt/budget exit it carries the last assistant text seen this
    /// turn, if any.
    pub final_response: Option<String>,
    /// Model API calls made this turn, counting every transport attempt
    /// including retries (Python `api_calls`: 1 original + retries).
    pub api_calls: usize,
    /// Provider-reported usage from every response in this turn.
    #[serde(default)]
    pub usage: hermes_providers::CanonicalUsage,
    /// Turn reached a final text response.
    pub completed: bool,
    /// Turn ended in failure (retries exhausted, persistence failed, …).
    pub failed: bool,
    /// Turn was cut short by cancellation; partial work stays persisted.
    pub interrupted: bool,
    /// Why the loop ended; one of the `REASON_*` constants.
    pub turn_exit_reason: String,
    /// Working transcript length at exit (loaded history + this turn).
    pub messages_len: usize,
}

impl TurnResult {
    /// Completed text turn.
    pub fn completed(
        final_response: String,
        api_calls: usize,
        turn_exit_reason: impl Into<String>,
        messages_len: usize,
    ) -> Self {
        Self {
            final_response: Some(final_response),
            api_calls,
            usage: Default::default(),
            completed: true,
            failed: false,
            interrupted: false,
            turn_exit_reason: turn_exit_reason.into(),
            messages_len,
        }
    }

    /// Failed turn with error detail in `final_response`.
    pub fn failed(
        error: String,
        api_calls: usize,
        turn_exit_reason: impl Into<String>,
        messages_len: usize,
    ) -> Self {
        Self {
            final_response: Some(error),
            api_calls,
            usage: Default::default(),
            completed: false,
            failed: true,
            interrupted: false,
            turn_exit_reason: turn_exit_reason.into(),
            messages_len,
        }
    }

    /// Interrupted turn preserving the last assistant text seen, if any.
    pub fn interrupted(
        partial_response: Option<String>,
        api_calls: usize,
        messages_len: usize,
    ) -> Self {
        Self {
            final_response: partial_response,
            api_calls,
            usage: Default::default(),
            completed: false,
            failed: false,
            interrupted: true,
            turn_exit_reason: REASON_INTERRUPTED.to_owned(),
            messages_len,
        }
    }
}
