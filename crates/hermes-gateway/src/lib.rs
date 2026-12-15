//! Hermes gateway core.
//!
//! Owns the frozen F3a [`PlatformAdapter`] contract that every platform
//! adapter (Telegram, Discord, Slack, Matrix, ...) implements exactly.
//! The gateway never opens any component's database file directly —
//! `state.db` included; persistence goes through `hermes-contracts`
//! traits implemented by the owning crate (hard constraint 1).
//!
//! Wave 3A adds, without changing the frozen contract:
//!
//! - [`registry::AdapterRegistry`]: one boxed adapter per platform id,
//!   duplicate registration rejected.
//! - [`router::Router`]: admission → CAS-style session mapping through
//!   the [`hermes_contracts::SessionPort`] trait → handler dispatch by
//!   `(platform, chat_id)`, plus ledgered outbound sends.
//! - [`admission`]: pure deny-by-default allowlist ladder.
//! - [`ledger`]: ledger-before-send bracket (record obligation, send,
//!   settle) with an in-memory default implementation.
//! - [`messaging`]: rich inbound/outbound wire records ([`Event`],
//!   [`Route`], [`RemoteFile`]) and platform [`Limits`]; adapters keep
//!   the frozen verbs and gain defaulted rich verbs on
//!   [`PlatformAdapter`].
//! - [`webhook`]: HMAC-SHA256 verification (constant-time) and a TTL
//!   idempotency guard.
//! - [`api`]: axum server — `GET /health`, `POST /runs`,
//!   `GET /runs/{id}/events` (SSE), bound from `PORT_GATEWAY` or
//!   `127.0.0.1:0` (hard constraint 2).
//! - [`api_server`]: OpenAI-compatible API (wave 11.3, B6-6) —
//!   `POST /v1/chat/completions` (streaming + non-streaming),
//!   `GET /v1/models`, `POST /v1/runs` + status/events/stop,
//!   `GET /health`, bearer auth, and `X-Hermes-Session-*`
//!   continuity, over the [`api_server::RunStarter`] seam (the
//!   production default refuses every turn by name with 503;
//!   the integration stage wires a real starter in the daemon).

pub mod adapter;
pub mod admission;
pub mod api;
pub mod api_server;
pub mod ledger;
pub mod messaging;
pub mod registry;
pub mod router;
pub mod webhook;

pub use adapter::{
    AdapterCapabilities, AdapterError, ChatInfo, InboundMessage, MediaMessage, MediaSource,
    OutboundMessage, PlatformAdapter, ReceiptId,
};
pub use admission::{
    AdmissionConfig, AdmissionDecision, DenyReason, PlatformAdmission, admit, parse_allowlist,
};
pub use api::{
    ApiState, InMemoryRunStarter, RunEvent, RunStarted, RunStarter, StartRunRequest, bind,
    build_router, gateway_addr_from_env, parse_port_value, serve_from_env,
};
pub use api_server::RunStarter as ApiServerRunStarter;
pub use api_server::{
    ApiServerState, CancelFlag, ChatMessageInput, ModelAlias, TurnEvent, TurnOutcome, TurnRequest,
    TurnUsage, UnwiredTurnStarter, derive_chat_session_id,
};
pub use ledger::{
    InMemoryLedger, LedgerEntry, LedgerStatus, SendLedger, SendLedgerError, send_ledgered,
};
pub use messaging::{Download, Event, FileKind, Kind, Limits, RemoteFile, Route};
pub use registry::{AdapterRegistry, RegistryError};
pub use router::{
    DispatchOutcome, MessageHandler, ResolvedSession, Router, RouterError,
    deterministic_session_id, session_key_for,
};
pub use webhook::{
    IdempotencyGuard, sign_hmac_sha256_hex, timestamp_fresh, verify_hmac_sha256_hex,
    verify_webhook_v2,
};
