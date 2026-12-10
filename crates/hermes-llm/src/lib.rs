//! Normalized LLM transport layer for the Hermes Rust port (Wave 1).
//!
//! Owns the coordinator-frozen transport contract —
//! [`NormalizedRequest`], [`NormalizedResponse`], [`NormalizedEvent`],
//! [`ToolCallReq`], [`Transport`], [`TransportError`] — plus two
//! implementations:
//!
//! - [`OpenAiChatTransport`]: the OpenAI-chat wire over `reqwest`
//!   (rustls + stream). Request building and response normalization
//!   port the Python `agent/transports/chat_completions.py` subset the
//!   frozen contract needs; streaming parses SSE by hand (no
//!   eventsource crate) through [`SseAccumulator`], whose semantics
//!   port `_ToolCallAccumulator` and the `_call_chat_completions`
//!   chunk loop in `chat_completion_helpers.py`.
//! - [`FakeTransport`]: scripted queue + request recording for agent
//!   tests, same trait, no I/O.
//!
//! The Anthropic/Bedrock/Codex wires are later waves; they implement
//! this same trait. Retry, credential resolution, and stream-stale
//! watchdogs stay in the agent layer, as in Python.

mod client;
mod fake;
mod sse;
mod types;

pub use client::{OpenAiChatConfig, OpenAiChatTransport};
pub use fake::{FakeStep, FakeTransport};
pub use sse::{SseAccumulator, normalize_finish_reason};
pub use types::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport, TransportError,
    TransportResult,
};
