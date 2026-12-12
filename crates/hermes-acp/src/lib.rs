//! Agent Client Protocol (ACP) over stdio JSON-RPC (Wave 3 W3-G).
//!
//! Wire format is NDJSON — one JSON-RPC object per line — as ACP v1
//! stdio specifies (`AcpServer::run` / `run_stdio`, the defaults).
//! LSP-style `Content-Length` framing remains available only behind
//! the explicit non-default `run_framed` / `run_stdio_framed` entries;
//! on that framing any malformed header block closes the stream
//! (one parse error first) instead of resynchronising on body bytes.
//!
//! Implemented methods (subset, labelled honestly):
//!
//! - `initialize` — capability negotiation; always answers protocol
//!   version 1, mirroring the Python adapter which returns its own
//!   `PROTOCOL_VERSION` regardless of the requested version.
//! - `session/new` — mints an ACP session id (uuid).
//! - `session/load` / `session/resume` — when the responder can load
//!   stored history ([`AgentResponder`] can): `session/load` replays
//!   text history as `session/update` notifications before responding;
//!   `session/resume` registers the session WITHOUT replaying (ACP
//!   v1). Load of an unknown id is invalid-params; resume of an
//!   unknown id mints a fresh session (upstream semantics); a store
//!   failure is an internal error for both, never a synthesized
//!   empty session. Both are refused while the session has a prompt
//!   in flight. Advertised via `loadSession` +
//!   `sessionCapabilities.resume` exactly when supported.
//! - `session/prompt` — streams responder deltas back as `session/update`
//!   notifications (`agent_message_chunk`), then replies with a stop
//!   reason (`end_turn` / `cancelled` / `refusal` / …). One active
//!   prompt per session: a concurrent prompt is refused with a
//!   session-busy error and never replaces the live turn. A
//!   responder/provider failure ends as `refusal` carrying a short
//!   `errorDetail` (kind + first-line status, ≤200 chars).
//! - `session/cancel` — notification (or request) that promptly ends an
//!   in-flight turn on that session with stop reason `cancelled`;
//!   the reply is sent only after the responder task has joined.
//! - `session/fork` — duplicates a session under a fresh id through
//!   the mode's store seam (gateway port copy with parent linkage,
//!   or the responder/factory fork seam), refused while the parent
//!   has a prompt in flight. Advertised exactly when such a seam
//!   exists; otherwise an honest invalid-params refusal, never a
//!   simulated copy.
//! - `session/list` — lists own sessions (responder catalog when
//!   provided, unioned with connection-registered sessions that
//!   have history), newest first, cursor-paged upstream-style.
//!   Always advertised: the registered-sessions subset is always
//!   real; persisted sessions from earlier connections need the
//!   catalog seam (`SessionPort` has no list verb yet).
//! - `session/set_model` — pins a model for later prompts of the
//!   session, refused while a turn runs, refused when the responder
//!   cannot build a pinned model, and refused for a rejected model
//!   id. The pin reaches the factory per prompt
//!   (`AgentFactory::build_agent_with_model`).
//! - `session/set_config_option` — stores a config value on the
//!   session and snapshots it onto later prompts; `model` delegates
//!   to the model switch, `edit_approval_policy` derives the
//!   session mode, `reasoning_effort`/`service_tier` are validated,
//!   other ids are stored verbatim (upstream in-process
//!   semantics). Enforcement of stored keys beyond `model` is the
//!   factory's build seam.
//! - `authenticate` — succeeds only for method ids advertised in
//!   `initialize` (the configured provider when credentials resolve,
//!   plus upstream's `hermes-setup` terminal method); anything else
//!   is an honest `auth_required` (-32000) error.
//! - `session/update` — outgoing notification method used while a prompt
//!   streams; incoming ones are ignored. During a prompt this
//!   carries `agent_message_chunk` text deltas and, for real agent
//!   turns, rich tool-call notifications rendered by
//!   [`tool_render`]: a bare `tool_call` start (title = tool name,
//!   `pending`) when the observer seam fires, then one
//!   `tool_call_update` (`in_progress`) once arguments are complete
//!   carrying the upstream-style title (`<tool>: <preview>`, preview
//!   capped at 80 chars; shell previews are sanitized first, with
//!   embedded credentials masked as `***`), start content blocks,
//!   file locations, and raw input for unknown tools. Completion
//!   adds a `completed`/`failed` `tool_call_update` with the curated
//!   per-tool formatter content (raw result only as `rawOutput` for
//!   unpolished unstructured tools); calls still open at turn end
//!   are flushed as `failed`, and `todo` results also emit `plan`
//!   updates. History replay on `session/load` renders the same
//!   rich starts/completions from stored tool-call rows. After
//!   `session/new`, `load`, `resume`, and `fork` replies it also
//!   carries `available_commands_update` listing exactly the slash
//!   commands this server handles locally (`/help`, `/version`,
//!   answered in the prompt path without a model turn).
//!
//! Deliberately not implemented (never advertised): `set_session_mode`,
//! image/audio prompt blocks, reasoning-delta notifications, and
//! the wider upstream slash catalog (only `/help` and `/version`
//! are locally handled here, so only they are advertised).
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
//! Error handling: malformed lines and unknown methods produce JSON-RPC
//! errors (`-32700` parse error, `-32600` invalid request, `-32601` method
//! not found, `-32602` invalid params, `-32002` server not
//! initialized, `-32003` session busy, `-32603` internal error); the
//! server never panics on bad input and EOF on the input stream ends the
//! serve loop cleanly (cancelling and joining in-flight turns).
//! Session methods before `initialize`, and request methods sent
//! as notifications (no `id`), are refused without executing.

pub mod framing;
pub mod responder;
pub mod server;
pub mod tool_render;
pub mod types;

pub use framing::{
    Frame, FrameReader, MAX_FRAME_BYTES, MAX_LINE_BYTES, NdjsonRead, NdjsonReader, read_frame,
    write_frame, write_ndjson_line,
};
pub use responder::{
    AcpResponder, AgentFactory, AgentResponder, CancelToken, DeltaSender, EchoResponder,
    RespondRequest, StoredSessionInfo, TurnEvent,
};
pub use server::{AcpServer, ServerMode};
pub use types::{
    ErrorCode, JsonRpcError, StopReason, TERMINAL_SETUP_AUTH_METHOD_ID, auth_methods_for,
};
