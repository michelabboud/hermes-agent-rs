//! Agent Client Protocol (ACP) over stdio JSON-RPC (Wave 3 W3-G).
//!
//! Wire format is LSP-style `Content-Length` framing over a byte stream
//! (stdin/stdout in production, `tokio::io::duplex` in tests): each frame
//! is `Content-Length: <bytes>\r\n\r\n<utf-8 JSON body>`.
//!
//! Implemented methods (subset, labelled honestly):
//!
//! - `initialize` — capability negotiation; always answers protocol
//!   version 1, mirroring the Python adapter which returns its own
//!   `PROTOCOL_VERSION` regardless of the requested version.
//! - `session/new` — mints an ACP session id (uuid).
//! - `session/load` / `session/resume` — when the responder can load
//!   stored history ([`AgentResponder`] can): replay text history as
//!   `session/update` notifications before responding, then continue
//!   the session. Load of an unknown id is invalid-params; resume of
//!   an unknown id mints a fresh session (upstream semantics).
//!   Advertised via `loadSession` + `sessionCapabilities.resume`
//!   exactly when supported.
//! - `session/prompt` — streams responder deltas back as `session/update`
//!   notifications (`agent_message_chunk`), then replies with a stop
//!   reason (`end_turn` / `cancelled` / `refusal` / …).
//! - `session/cancel` — notification (or request) that promptly ends an
//!   in-flight turn on that session with stop reason `cancelled`.
//! - `authenticate` — succeeds only for method ids advertised in
//!   `initialize` (the configured provider when credentials resolve,
//!   plus upstream's `hermes-setup` terminal method); anything else
//!   is an honest `auth_required` (-32000) error.
//! - `session/update` — outgoing notification method used while a prompt
//!   streams; incoming ones are ignored.
//!
//! Deliberately not implemented (never advertised): `session/fork`,
//! `session/list`, `set_session_model/config/mode`, image/audio
//! prompt blocks, and tool-call `session/update` notifications
//! (agent turns still run their tools; only assistant text streams).
//!
//! Two modes:
//!
//! - **In-process**: an injected responder runs directly in this
//!   process. The production CLI uses [`AgentResponder`] here: each
//!   prompt builds a real `hermes_agent::Agent` through the
//!   injected [`AgentFactory`] (chat transport + gated tool
//!   registry + own-profile store) and streams its text deltas;
//!   history loads through the same factory's store.
//! - **Gateway-projection**: sessions are created and turns
//!   persisted through the [`hermes_contracts::SessionPort`] trait
//!   only. This crate never opens any database file itself. The
//!   injected responder stands in for the gateway stream in this
//!   mode; note the agent loop also persists its own turn rows, so
//!   production wiring uses in-process + [`AgentResponder`] rather
//!   than double-persisting through this mode.
//!
//! Error handling: malformed frames and unknown methods produce JSON-RPC
//! errors (`-32700` parse error, `-32600` invalid request, `-32601` method
//! not found, `-32602` invalid params, `-32603` internal error); the
//! server never panics on bad input and EOF on the input stream ends the
//! serve loop cleanly.

pub mod framing;
pub mod responder;
pub mod server;
pub mod types;

pub use framing::{Frame, FrameReader, MAX_FRAME_BYTES, read_frame, write_frame};
pub use responder::{
    AcpResponder, AgentFactory, AgentResponder, CancelToken, DeltaSender, EchoResponder,
    RespondRequest,
};
pub use server::{AcpServer, ServerMode};
pub use types::{
    ErrorCode, JsonRpcError, StopReason, TERMINAL_SETUP_AUTH_METHOD_ID, auth_methods_for,
};
