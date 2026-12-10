//! Hermes Matrix platform adapter (Wave 3, package W3-E1).
//!
//! Implements the frozen F3a [`hermes_gateway::PlatformAdapter`] contract
//! for Matrix over an injected [`MatrixClient`] seam, so all adapter logic
//! (send chunking, receipt mapping, DM admission, dedup) is testable
//! offline with a fake client. The live homeserver client (raw Matrix
//! Client-Server API over reqwest) is behind the opt-in `live` Cargo
//! feature. A `matrix-sdk` (vodozemac E2EE) implementation is blocked on
//! a rusqlite/libsqlite3-sys version conflict in the shared graph; see
//! the `live` module for the details.
//!
//! Hard constraint 1: this crate never opens any shared database file. The
//! only file it inspects is the caller's own Matrix session-store path,
//! validated to live inside the caller's profile home and never named
//! `state.db`/`credentials.db` (see [`store_path`]). Persistence of
//! gateway sessions goes through `hermes-contracts` elsewhere.

pub mod adapter;
pub mod client;
pub mod config;
pub mod dm;
pub mod ids;
pub mod sanitize;
pub mod store_path;

#[cfg(feature = "live")]
pub mod live;

pub use adapter::{InboundDrop, MatrixAdapter, RawInboundMessage};
#[cfg(any(test, feature = "testing"))]
pub use client::FakeMatrixClient;
pub use client::{MatrixClient, MatrixClientError, SendRequest};
pub use config::{MatrixConfig, MatrixConfigError, resolve_max_message_length};
pub use dm::{RoomAdmission, classify_room};
pub use hermes_gateway::{
    AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId,
};
pub use ids::{EventId, IdError, RoomId, UserId};
pub use sanitize::{sanitize_matrix_html, text_to_formatted_html};
pub use store_path::{
    SessionStorePlan, StatePathError, resolve_session_store, validate_state_path,
};

#[cfg(feature = "live")]
pub use live::{LiveConnectError, LiveMatrixClient};
