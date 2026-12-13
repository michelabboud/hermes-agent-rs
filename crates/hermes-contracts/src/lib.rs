//! Storage-free cross-crate contracts for the Hermes Rust port (Wave 0 freeze).
//!
//! This crate owns only trait shapes and shared DTOs/errors — no I/O, no
//! storage, no transport:
//!
//! - [`SessionPort`]: persist-before-execute turn persistence hooks
//!   (`ensure_session`, atomic `append_messages` batch, `load_messages`).
//! - [`ToolRegistry`]: tool `register` / `list` / `describe` / `dispatch`.
//!   Placing it here dissolves the agent-core <-> tools dependency cycle.
//! - [`DeliveryPort`]: outbound send for cron/gateway parity, so cron
//!   depends on this crate instead of on the gateway crate.
//!
//! Store-side repository traits (`SessionRepo` / `MessageRepo` /
//! `LineageRepo`) live in `hermes-store`, which owns the sync rusqlite
//! writer; this crate stays the async, storage-free surface.

pub use uuid::Uuid;

mod delivery;
mod error;
mod session;
mod tools;

pub use delivery::{DeliveryPort, DeliveryReceipt, OutboundMessage};
pub use error::{ContractsError, ContractsResult};
pub use session::{
    AppendMessagesRequest, EnsureSessionRequest, MessageReasoning, MessageRecord, ReplayMessage,
    SessionId, SessionPort, SessionRecord,
};
pub use tools::{ToolCall, ToolRegistry, ToolSpec};
