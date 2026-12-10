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
//! - `session/prompt` — streams responder deltas back as `session/update`
//!   notifications (`agent_message_chunk`), then replies with a stop
//!   reason (`end_turn` / `cancelled` / `refusal` / …).
//! - `session/cancel` — notification (or request) that promptly ends an
//!   in-flight turn on that session with stop reason `cancelled`.
//! - `session/update` — outgoing notification method used while a prompt
//!   streams; incoming ones are ignored.
//!
//! Two modes:
//!
//! - **In-process** ([`InProcessResponder`]): an injected responder runs
//!   directly in this process.
//! - **Gateway-projection** (default in production, mirroring Python where
//!   `HermesACPAgent()` delegates to the gateway viewer): sessions are
//!   created and turns persisted through the [`hermes_contracts::SessionPort`]
//!   trait only. This crate never opens any database file itself
//!   (hard constraint 1). The injected responder stands in for the gateway
//!   stream in this crate; wiring it to a real gateway client is the
//!   integrator's follow-up.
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
pub use responder::{AcpResponder, CancelToken, DeltaSender, EchoResponder, RespondRequest};
pub use server::{AcpServer, ServerMode};
pub use types::{ErrorCode, JsonRpcError, StopReason};
