//! Hermes Slack adapter (Wave 3, W3-D): Socket Mode only.
//!
//! Implements `hermes_gateway::PlatformAdapter` for Slack over a
//! Socket Mode websocket, plus the signed Events API HTTP ingress
//! ([`events_api`], mounted by the gateway at the profile webhook
//! path). The router binds no port itself and consumes no `PORT_*`
//! variable (permanent ports belong to gateway/dashboard/tui-ws/a2a).
//! Outbound sends use `chat.postMessage`-shaped payloads and return the
//! provider `ts` as the receipt id.
//!
//! Design notes:
//! - Transport is injectable ([`transport::SlackTransport`]): production
//!   is [`transport::HttpTransport`]; tests/simulators use the in-memory
//!   [`transport::FakeTransport`].
//! - Dependency deviation: the plan named `slack-morphism` 2.34.0
//!   (verified latest stable on crates.io), but its client exposes no
//!   transport seam for fake-socket injection, which this package
//!   mandates. Socket Mode framing is therefore implemented manually
//!   over `tokio-tungstenite` 0.30.0 (also verified latest stable).
//! - The gateway never opens any database through this crate. Thread
//!   watermarks live in memory; the gateway persists snapshots via
//!   `hermes-contracts` `SessionPort` (hard constraint 1).
//! - Shutdown is cancel-before-close with a 15 s watchdog
//!   ([`adapter::SHUTDOWN_WATCHDOG`]): stop ack loop, then close socket.
//! - Tokens come from `SLACK_BOT_TOKEN` / `SLACK_APP_TOKEN` env vars;
//!   tests use dummy tokens via [`adapter::SlackConfig::for_test`].

pub mod adapter;
pub mod block_kit;
pub mod events_api;
pub mod normalize;
pub mod rehydrate;
pub mod ssrf;
pub mod transport;
pub mod watermark;

pub use adapter::{
    SHUTDOWN_WATCHDOG, STALE_AFTER, SlackAdapter, SlackConfig, SlackLive, SlackMode,
    WATCHDOG_INTERVAL,
};
pub use ssrf::SsrfError;
pub use transport::{FakeTransport, SlackTransport, SocketStream, TransportError};
pub use watermark::ThreadWatermarks;
