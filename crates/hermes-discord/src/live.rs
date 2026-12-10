//! Live Discord gateway connection (Cargo feature `live-gateway`,
//! default off).
//!
//! Connects a twilight [`Shard`](twilight_gateway::Shard) with the
//! intents the Python adapter derives — message content always, guild
//! messages + DMs, voice states, and server members only when the
//! allowlists actually name usernames/roles (an unneeded privileged
//! intent keeps the bot offline, slice 33 workflow 1) — and forwards
//! `MESSAGE_CREATE` events into the adapter's inbound queue.
//!
//! The default build feeds inbound messages through the injected
//! channel (`feed_gateway_message_json` / `feed_inbound`), which is
//! what tests and embedders without a live token use. This module is
//! only compiled with `--features live-gateway` and is not exercised
//! against the real Discord network in tests.

use hermes_gateway::InboundMessage;
use tokio::sync::mpsc;
use twilight_gateway::{EventTypeFlags, Intents, Shard, ShardId, StreamExt as _};
use twilight_model::gateway::event::Event;

use crate::payload::strip_self_mentions;

/// Decide whether the privileged Server Members intent is needed:
/// true when any allowlist entry is a non-numeric username or any
/// role allowlist is non-empty (Python `_needs_server_members_intent`).
pub fn needs_server_members_intent(allowed_users: &[String], allowed_roles: &[String]) -> bool {
    !allowed_roles.is_empty()
        || allowed_users
            .iter()
            .any(|u| !u.is_empty() && !u.chars().all(|c| c.is_ascii_digit()) && u != "*")
}

/// Intents for the live shard (message content is always requested).
pub fn live_intents(want_server_members: bool) -> Intents {
    let mut intents = Intents::GUILD_MESSAGES
        | Intents::DIRECT_MESSAGES
        | Intents::MESSAGE_CONTENT
        | Intents::GUILD_VOICE_STATES;
    if want_server_members {
        intents |= Intents::GUILD_MEMBERS;
    }
    intents
}

/// Convert one twilight `MESSAGE_CREATE` payload into the frozen
/// inbound shape, stripping self-mention tokens when `bot_user_id`
/// is known.
pub fn inbound_from_twilight(
    message: &twilight_model::channel::message::Message,
    bot_user_id: Option<&str>,
) -> InboundMessage {
    let content = match bot_user_id {
        Some(bot_id) => strip_self_mentions(&message.content, bot_id),
        None => message.content.clone(),
    };
    InboundMessage {
        platform: "discord".to_owned(),
        chat_id: message.channel_id.to_string(),
        user_id: message.author.id.to_string(),
        text: content,
        message_id: Some(message.id.to_string()),
        timestamp: message.timestamp.as_micros() as f64 / 1_000_000.0,
    }
}

/// Spawn the live shard loop: connect, then forward every
/// `MESSAGE_CREATE` into `sink` until the shard ends or `sink`
/// closes. Returns the task handle; abort it (or drop `sink`) to stop.
pub fn spawn_live_gateway(
    token: String,
    want_server_members: bool,
    bot_user_id: Option<String>,
    sink: mpsc::Sender<InboundMessage>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut shard = Shard::new(ShardId::ONE, token, live_intents(want_server_members));
        while let Some(item) = shard.next_event(EventTypeFlags::MESSAGE_CREATE).await {
            let Ok(Event::MessageCreate(message)) = item else {
                continue;
            };
            let inbound = inbound_from_twilight(&message, bot_user_id.as_deref());
            if sink.try_send(inbound).is_err() {
                // Queue full or receiver gone: live dispatch drops
                // rather than blocking the socket reader, matching
                // the Python adapter's idle-drop posture.
                if sink.is_closed() {
                    break;
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn members_intent_only_when_usernames_or_roles_named() {
        assert!(!needs_server_members_intent(&[], &[]));
        assert!(!needs_server_members_intent(&["*".to_owned()], &[]));
        assert!(!needs_server_members_intent(&["12345".to_owned()], &[]));
        assert!(needs_server_members_intent(&["alice".to_owned()], &[]));
        assert!(needs_server_members_intent(&[], &["mod-role".to_owned()]));
        assert!(!needs_server_members_intent(&["".to_owned()], &[]));
    }

    #[test]
    fn intents_always_include_message_content() {
        let base = live_intents(false);
        assert!(base.contains(Intents::MESSAGE_CONTENT));
        assert!(base.contains(Intents::GUILD_MESSAGES));
        assert!(base.contains(Intents::DIRECT_MESSAGES));
        assert!(!base.contains(Intents::GUILD_MEMBERS));
        assert!(live_intents(true).contains(Intents::GUILD_MEMBERS));
    }
}
