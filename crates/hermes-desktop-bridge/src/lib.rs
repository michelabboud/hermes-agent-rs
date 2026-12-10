//! `hermes-desktop-bridge`: the Rust side of the desktop shared
//! bridge contracts (Wave 5, package W5-F).
//!
//! The Electron/TypeScript desktop app stays TypeScript upstream; this
//! crate is only the Rust-side contract surface it mirrors:
//!
//! - [`ticket`]: HMAC-SHA256 issue/verify with constant-time compare,
//!   expiry + not-before checks, and an in-memory one-use replay guard
//!   with TTL eviction. Mirrors the shape of upstream control-socket
//!   session tickets (`local-gateway.ts` `mintLocalGatewayTicket`,
//!   one-use, short-lived); not wire-compatible with the Python
//!   control socket.
//! - [`channel`]: typed colon-namespaced channel names mirroring the
//!   preload IPC surface (`apps/desktop/electron/preload.ts`,
//!   `hermes:*`), a duplicate-rejecting registry, per-channel payload
//!   validators, and handlers.
//! - [`liveness`]: heartbeat tracker (15 s interval / 45 s deadline
//!   from `json-rpc-channel.ts`) and the pure force-close policy
//!   ported from `apps/shared/src/gateway-liveness-policy.ts`.
//! - [`router`]: the mutation guard (only mutating-flagged channels
//!   may carry mutation intent or mutation handlers) and one
//!   `handle_message(envelope) -> Result<Reply, BridgeError>` entry
//!   point tying registry + guard + liveness (+ optional ticket auth)
//!   together.
//!
//! No network, no Electron, no ports, no database access: time comes
//! from the injected [`clock::Clock`] trait and all state is in memory.

pub mod channel;
pub mod clock;
pub mod liveness;
pub mod router;
pub mod ticket;

pub use channel::{
    AcceptAny, ChannelHandler, ChannelKind, ChannelName, ChannelNameError, ChannelRegistration,
    ChannelRegistry, HandlerError, HandlerFn, NoopHandler, PayloadValidator, RegistryError,
    RequireFields, RequireNoPayload, RequireObject, ValidationError, handler_fn, validator_fn,
};
pub use clock::{Clock, FakeClock, SystemClock};
pub use liveness::{
    ForceCloseDecision, ForceCloseReason, HEARTBEAT_DEADLINE_SECS, HEARTBEAT_INTERVAL_SECS,
    HeartbeatTracker, LIVENESS_PROBE_FAILURE_STREAK, LIVENESS_PROBE_TIMEOUT_SECS,
    LIVENESS_REPROBE_DELAY_SECS, LivenessError, LivenessForceCloseInput, LivenessState,
    LivenessTransition, decide_liveness_force_close,
};
pub use router::{BridgeError, BridgeRouter, Envelope, MutationGuard, Reply};
pub use ticket::{ReplayGuard, TicketClaims, TicketError, TicketIssuer, TicketVerifier};
