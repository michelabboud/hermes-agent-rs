//! Rich messaging wire records shared by every platform adapter.
//!
//! [`Event`] wraps the frozen legacy [`InboundMessage`] with its
//! outbound [`Route`], provider files and callback metadata. Wire
//! enum names are lowercase. [`Event`]'s `Debug` output deliberately
//! omits message and callback contents.

use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::adapter::InboundMessage;
use crate::webhook::hex_encode;

/// Default maximum text length, in platform units, for adapters that
/// do not report their own [`Limits`].
pub const DEFAULT_TEXT_LIMIT: usize = 4096;
/// Default maximum caption length for adapters that do not report
/// their own [`Limits`].
pub const DEFAULT_CAPTION_LIMIT: usize = 1024;

/// Conversation shape of a [`Route`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// One-to-one conversation.
    Dm,
    /// Multi-party conversation without a topic.
    Group,
    /// Broadcast channel.
    Channel,
    /// Topic or thread within a conversation.
    Thread,
}

/// Media category of a [`RemoteFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    /// Still image.
    Image,
    /// Voice note.
    Voice,
    /// Audio attachment.
    Audio,
    /// Video attachment.
    Video,
    /// Generic document attachment.
    Document,
}

/// One file referenced by an inbound event, not yet downloaded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteFile {
    /// Provider file id, opaque to the gateway.
    pub id: String,
    /// Media category.
    pub kind: FileKind,
    /// Provider display name, when supplied.
    pub name: Option<String>,
    /// Provider MIME type, when supplied.
    pub mime: Option<String>,
    /// Provider-reported size in bytes, when supplied.
    pub size: Option<u64>,
}

/// Outbound destination of an inbound event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Route {
    /// Platform chat or channel identifier.
    pub chat: String,
    /// Conversation shape.
    pub kind: Kind,
    /// Topic or thread identifier within the chat, when applicable.
    pub thread: Option<String>,
    /// Workspace scope (for example a Slack workspace), when applicable.
    pub scope: Option<String>,
}

/// One normalised inbound event.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    /// Legacy inbound message. `msg.chat_id` always equals
    /// `route.chat`.
    pub msg: InboundMessage,
    /// Conversation this event arrived in and replies must use.
    pub route: Route,
    /// Stable across retries and unique within account and chat.
    pub event_id: String,
    /// Files referenced by the message, not yet downloaded.
    pub files: Vec<RemoteFile>,
    /// Whether platform addressing (mention, reply or group policy)
    /// selected this event for the bot. Authorization is core-checked
    /// separately.
    pub addressed: bool,
    /// Callback query id and opaque action, when the event is a
    /// callback instead of a plain message.
    pub callback: Option<(String, String)>,
    /// Whether the sender is a bot.
    pub bot: bool,
}

/// Platform size limits reported by an adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Maximum text length, in platform units.
    pub text: usize,
    /// Maximum caption length.
    pub caption: usize,
    /// Whether limits count UTF-16 code units.
    pub utf16: bool,
    /// Maximum number of message parts, when the platform caps them.
    pub max_parts: Option<usize>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            text: DEFAULT_TEXT_LIMIT,
            caption: DEFAULT_CAPTION_LIMIT,
            utf16: false,
            max_parts: None,
        }
    }
}

/// Downloaded remote file bytes.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Download {
    /// File contents. Callers enforce their own size budget via the
    /// `max` argument of the download verb before retaining these.
    pub bytes: Vec<u8>,
    /// MIME type of the downloaded content.
    pub mime: String,
}

impl Event {
    /// Adapt a legacy [`InboundMessage`] into an [`Event`].
    ///
    /// The route is a group with no thread or scope, the event is
    /// addressed and not from a bot, and there are no files and no
    /// callback. The event id prefers the provider message id; when
    /// the adapter has no reliable id it falls back to a SHA-256
    /// fingerprint of the serialised message. That fingerprint is
    /// best effort only: adapters with reliable ids (for example
    /// Telegram update ids) must build their own events carrying
    /// them.
    pub fn legacy(msg: InboundMessage) -> Self {
        let event_id = match &msg.message_id {
            Some(id) if !id.is_empty() => id.clone(),
            _ => fallback_event_id(&msg),
        };
        Self {
            route: Route {
                chat: msg.chat_id.clone(),
                kind: Kind::Group,
                thread: None,
                scope: None,
            },
            msg,
            event_id,
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }
}

/// SHA-256 fingerprint of the serialised legacy message, used only
/// when the provider supplied no usable message id.
fn fallback_event_id(msg: &InboundMessage) -> String {
    let bytes = serde_json::to_vec(msg).unwrap_or_else(|_| {
        format!(
            "{}\0{}\0{}\0{}\0{:?}\0{}",
            msg.platform,
            msg.chat_id,
            msg.user_id,
            msg.text,
            msg.message_id,
            msg.timestamp.to_bits()
        )
        .into_bytes()
    });
    let digest = Sha256::digest(&bytes);
    hex_encode(&digest)
}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Event")
            .field("route.kind", &self.route.kind)
            .field("file_count", &self.files.len())
            .field("addressed", &self.addressed)
            .field("bot", &self.bot)
            .field("has_callback", &self.callback.is_some())
            .field("has_thread", &self.route.thread.is_some())
            .field("has_scope", &self.route.scope.is_some())
            .finish()
    }
}

impl fmt::Debug for Download {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Download")
            .field("mime", &self.mime)
            .field("byte_len", &self.bytes.len())
            .finish()
    }
}
