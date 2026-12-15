//! Telegram platform adapter for the Hermes gateway.
//!
//! Implements the frozen F3a [`hermes_gateway::PlatformAdapter`] contract
//! over the Telegram Bot API using `reqwest`:
//!
//! - `sendMessage` delivery; the provider `message_id` becomes the
//!   [`ReceiptId`](hermes_gateway::ReceiptId).
//! - Long-polling `getUpdates` feeding `next_inbound` through an mpsc
//!   channel. The polling task is generation-fenced: `shutdown` bumps
//!   the generation so a stale poller stops instead of delivering.
//! - Per-chat FIFO outbound queue: one in-flight send per chat, parallel
//!   across chats.
//! - HTTP 429 flood handling honouring the provider `retry_after` value
//!   inside a total wait budget ([`TelegramConfig::flood_budget`]).
//! - Webhook mode helpers: secret-token header verification and update
//!   payload parsing into [`InboundMessage`](hermes_gateway::InboundMessage).
//!
//! The Bot API base URL is injectable so tests run against a local stub
//! server bound to `127.0.0.1:0`. The bot token is supplied by the caller
//! (see [`TelegramConfig::from_env`], which reads `TELEGRAM_BOT_TOKEN`);
//! it is never hardcoded and never logged.
//!
//! This crate opens no database files. It has no persistence at all:
//! update offsets and flood state are in-memory only (see the crate
//! `unresolved` notes in the Wave 3 integration report).

pub mod adapter;
pub mod address;
pub mod config;
pub mod parse;
pub mod webhook;

pub use adapter::TelegramAdapter;
pub use config::TelegramConfig;
pub use parse::update_to_event;
pub use webhook::{WEBHOOK_SECRET_HEADER, parse_update_payload, verify_webhook_secret};
