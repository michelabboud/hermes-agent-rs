//! Discord platform adapter for the Hermes Rust port (Wave 3, W3-C).
//!
//! Implements the frozen F3a [`PlatformAdapter`] contract from
//! `hermes-gateway` exactly: `send` delivers over Discord's REST API
//! and returns the created message id as the receipt, `next_inbound`
//! yields normalised messages from the injected inbound channel with
//! bounded dedup, and every failure is an [`AdapterError`] value —
//! malformed provider payloads never panic.
//!
//! Ownership constraints (hard constraints 1 and 2): this crate owns
//! no database file and never opens `state.db`; persistence, where
//! needed, belongs to the owning crates behind `hermes-contracts`
//! traits. It binds no listener port (the gateway owns listeners via
//! `PORT_GATEWAY`); tests use scripted transports and bind nothing.
//!
//! REST sends use reqwest with the paced 429/bucket policy in
//! [`pacing`]; payload shapes ([`payload`]) use twilight-model 0.18
//! typed ids and builders validated against Discord's limits. The
//! live gateway websocket ([`live`], feature `live-gateway`, off by
//! default) forwards `MESSAGE_CREATE` events into the same inbound
//! channel the tests feed directly.

pub mod adapter;
pub mod dedup;
pub mod download;
pub mod interactions;
pub mod pacing;
pub mod payload;
pub mod transport;

#[cfg(feature = "live-gateway")]
pub mod live;
pub mod recovery;

pub use adapter::{
    DiscordAdapter, DiscordConfig, DiscordRouting, MAX_APPLICATION_COMMANDS,
    normalize_inbound_value, parse_rfc3339_to_epoch, parse_twilight_message,
};
pub use dedup::{DEFAULT_DEDUP_CAPACITY, DedupSet};
pub use interactions::{
    ACK_WAIT, AckOutcome, DecodedInteraction, HERMES_CUSTOM_ID_PREFIX, INTERACTION_TOKEN_TTL,
    InteractionKind, InteractionRegistry, MAX_CHOICES_PER_MESSAGE, MAX_INTERACTION_TOKENS,
    NoAuthTransport, REFUSAL_CONTENT, button_ack_body, callback_path, channel_and_guild,
    choices_payload, decode_interaction, is_unknown_interaction, original_message_path,
    refusal_body, render_slash_text, retire_prompt_body, slash_ack_body,
};
pub use pacing::{
    BucketPacer, FALLBACK_WAIT_SECONDS, MAX_RATE_LIMIT_RETRIES, MAX_WAIT_SECONDS, RetryDecision,
    clamp_wait_seconds, parse_header_wait, retry_after_from_body, retry_decision, wait_for_429,
};
pub use payload::{
    ButtonSpec, ButtonStyle, CommandOptionSpec, MAX_COMPONENTS_PER_ROW, MAX_MESSAGE_LENGTH,
    MAX_OPTIONS, SelectOptionSpec, SlashCommandSpec, VALID_THREAD_AUTO_ARCHIVE_MINUTES,
    action_row_payload, application_command_payload, button_payload, create_message_payload,
    create_thread_payload, parse_snowflake, select_payload, split_message_text,
    strip_self_mentions,
};
pub use transport::{
    DEFAULT_API_BASE, MultipartPart, RateLimitHeaders, ReqwestTransport, RestOutcome,
    RestTransport, request_paced, request_paced_multipart,
};
