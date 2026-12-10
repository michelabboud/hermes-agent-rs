//! `hermes-agent`: conversation turn loop (Wave 1 skeleton).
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
//!   `agent/turn_retry_state.py` subset; restart handling is Wave 2).
//! - [`CancellationToken`] checks at iteration/API boundaries exit as
//!   `interrupted` with partial work preserved in the store.
//!
//! Transport errors retry up to `max_retries = 3` per iteration, then the
//! turn fails with `all_retries_exhausted_no_response`. No compression and
//! no provider fallback ladder yet (Wave 2): a single transport, a single
//! session port, a single tool registry.

pub mod agent;
pub mod budget;
pub mod error;
pub mod result;
pub mod retry;

pub use agent::{Agent, AgentConfig, DEFAULT_MAX_OUTER_ERRORS, accumulate_events};
pub use budget::IterationBudget;
pub use error::{AgentError, AgentResult};
pub use result::{
    REASON_ALL_RETRIES_EXHAUSTED, REASON_BUDGET_EXHAUSTED, REASON_INTERRUPTED,
    REASON_OUTER_LOOP_ERROR_BOUND, REASON_SESSION_PERSISTENCE_FAILED, REASON_TEXT_RESPONSE,
    REASON_UNKNOWN, TurnResult,
};
pub use retry::{DEFAULT_MAX_RETRIES, TurnRetryState};
pub use tokio_util::sync::CancellationToken;
