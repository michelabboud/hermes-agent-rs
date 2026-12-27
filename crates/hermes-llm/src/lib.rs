//! Normalized LLM transport layer for the Hermes Rust port (Wave 1
//! contract; Wave 2 adds the Anthropic and Codex/Responses wires).
//!
//! Owns the coordinator-frozen transport contract —
//! [`NormalizedRequest`], [`NormalizedResponse`], [`NormalizedEvent`],
//! [`ToolCallReq`], [`Transport`], [`TransportError`] — plus three
//! hand-rolled `reqwest` wire implementations of that trait:
//!
//! - [`OpenAiChatTransport`]: the OpenAI-chat wire. Request building
//!   and response normalization port the Python
//!   `agent/transports/chat_completions.py` subset the frozen contract
//!   needs; streaming parses SSE by hand (no eventsource crate)
//!   through [`SseAccumulator`], whose semantics port
//!   `_ToolCallAccumulator` and the `_call_chat_completions` chunk
//!   loop in `chat_completion_helpers.py`.
//! - [`AnthropicTransport`]: the Anthropic Messages wire (Wave 2).
//!   Conversion ports `agent/transports/anthropic.py` +
//!   `anthropic_adapter.py` + `anthropic_message_convert.py` trimmed
//!   to the frozen contract; streaming parses Anthropic SSE events
//!   through [`AnthropicStreamAccumulator`].
//! - [`CodexTransport`]: the OpenAI Responses (Codex) wire (Wave 2).
//!   Conversion ports `agent/transports/codex.py` +
//!   `codex_responses_adapter.py` trimmed to the frozen contract;
//!   streaming parses raw Responses events through
//!   [`CodexStreamAccumulator`], mirroring the Python
//!   `_CodexResponseAssembler` fold.
//! - [`FakeTransport`]: scripted queue + request recording for agent
//!   tests, same trait, no I/O.
//!
//! The Bedrock wire is a later wave; it implements this same trait.
//! Retry, credential resolution, and stream-stale watchdogs stay in
//! the agent layer, as in Python.

mod anthropic;
mod client;
mod codex;
mod fake;
mod model_route;
pub mod models;
pub mod oauth_refresh;
mod sse;
mod tool_history;
mod types;

pub use anthropic::{
    ANTHROPIC_VERSION, AnthropicConfig, AnthropicStreamAccumulator, AnthropicTransport,
};
pub use client::{
    CodexRefreshTokens, OpenAiChatConfig, OpenAiChatTransport, is_usage_window_body,
    post_codex_refresh_token,
};
pub use codex::{
    CodexConfig, CodexStreamAccumulator, CodexTransport, is_official_codex_base_url,
    supports_persistent_reasoning, with_codex_turn_ledger,
};
pub use fake::{FakeStep, FakeTransport};
pub use model_route::{
    is_native_model_endpoint, native_provider_slug, normalize_model_for_provider,
    split_model_prefix, strip_context_variant,
};
pub use models::{
    ANTHROPIC_CURATED_MODELS, ANTHROPIC_MODELS_MAX_PAGES, CODEX_CURATED_MODELS, ListedModel,
    MODEL_LIST_FETCH_TIMEOUT_SECS, ModelListing, ModelSource, OPENAI_CURATED_MODELS,
    list_provider_models, list_provider_models_blocking,
};
pub use sse::{SseAccumulator, normalize_finish_reason};
pub use types::{
    EventObserver, NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport,
    TransportError, TransportResult,
};
