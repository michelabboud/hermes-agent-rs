//! Hermes gateway core.
//!
//! Owns the frozen F3a [`PlatformAdapter`] contract that every platform
//! adapter (Telegram, Discord, Slack, Matrix, ...) implements exactly.
//! The gateway never opens any component's database file directly —
//! `state.db` included; persistence goes through `hermes-contracts`
//! traits implemented by the owning crate (hard constraint 1).

pub mod adapter;

pub use adapter::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
