//! `hermes-agent`: conversation turn loop (Wave 1 skeleton + Wave 2 recovery).
//!
//! Ports the one-turn flow of Python `agent/conversation_loop.py`
//! `run_conversation` over the frozen Wave 0/1 contracts:
//!
//! - [`Agent::run_conversation`]: ensure + user-append persist-before-first-
//!   call, budget-gated iterations over [`Transport`](hermes_llm::Transport)
//!   (stream-preferred with `complete` fallback), tool dispatch via
//!   [`ToolRegistry`](hermes_contracts::ToolRegistry) with results persisted
//!   before the next model call, typed [`TurnResult`] on every exit.
//! - [`IterationBudget`]: thread-safe consume/refund counter plus the
//!   one-shot grace call (Python `agent/iteration_budget.py`).
//! - [`TurnRetryState`]: one-shot restart flags (redirect/compressed/
//!   rebuilt/length) + `retry_count`/`max_retries` (Python
//!   `agent/turn_retry_state.py` subset).
//! - [`CancellationToken`] checks at iteration/API boundaries exit as
//!   `interrupted` with partial work preserved in the store.
//!
//! Wave 2 recovery depth (see [`classify`], [`compact`], [`truncation`],
//! [`gates`], [`partial`]): every transport error is classified by
//! [`classify::classify`] and acted on — overflow compacts the working
//! transcript (byte-scored, drop-middle) and restarts under
//! `TurnRetryState.compressed`; retryable errors spend `max_retries`;
//! auth/billing/content-policy/non-retryable fail fast (credential pool
//! and fallback ladder are W2-A2). `finish_reason=length` joins fragments
//! under a bounded continuation ladder, empty responses re-prompt a
//! bounded number of times, a [`gates::StopGate`] may hold a candidate
//! final answer for verification, and a wedged stream's partial text is
//! preserved as a marked assistant row before any retry/fail decision.

pub mod agent;
pub mod auth_health;
pub mod budget;
pub mod classify;
pub mod compact;
pub mod curator_fork;
pub mod error;
pub mod gates;
pub mod partial;
mod persistent_turn;
pub mod policy;
pub(crate) mod provider_refresh;
pub(crate) mod provider_refresh_transport;
pub mod result;
pub mod retry;
pub mod steer;
pub mod truncation;
pub mod turn_factory;

pub use agent::{Agent, AgentConfig, DEFAULT_MAX_OUTER_ERRORS, TurnObserver, accumulate_events};
pub use budget::IterationBudget;
pub use classify::{FailoverClass, classify};
pub use compact::{compact_transcript, made_progress, serialized_bytes};
pub use error::{AgentError, AgentResult};
pub use gates::{FnGate, GateDecision, PassGate, StopGate};
pub use partial::{PARTIAL_STREAM_STUB_ID, PartialStreamFailure, PartialStreamTransport};
pub use result::{
    REASON_ALL_RETRIES_EXHAUSTED, REASON_AUTH_FAILED, REASON_BILLING_FAILED,
    REASON_BUDGET_EXHAUSTED, REASON_CONTENT_POLICY, REASON_CONTEXT_OVERFLOW, REASON_EMPTY_RESPONSE,
    REASON_INTERRUPTED, REASON_NON_RETRYABLE, REASON_OUTER_LOOP_ERROR_BOUND,
    REASON_SESSION_PERSISTENCE_FAILED, REASON_STREAM_INTERRUPTED, REASON_TEXT_RESPONSE,
    REASON_TRUNCATED, REASON_UNKNOWN, TurnResult,
};
pub use retry::{DEFAULT_MAX_RETRIES, TurnRetryState};
pub use steer::{
    ChildSteerRegistry, STEER_QUEUE_CAPACITY, SteerError, SteerInbox, child_registry,
    register_child, unregister_child,
};
pub use tokio_util::sync::CancellationToken;
pub use truncation::{
    EMPTY_RESPONSE_NUDGE, LENGTH_CONTINUATION_NETWORK_STUB, LENGTH_CONTINUATION_OUTPUT_LIMIT,
    continuation_prompt, join_truncated_parts,
};
