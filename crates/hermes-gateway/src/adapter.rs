//! Frozen F3a `PlatformAdapter` contract (Wave 3 gate).
//!
//! Every platform adapter implements exactly this trait. Adapters must
//! never panic on malformed provider payloads; delivery failures are
//! [`AdapterError`] values. `send` returns a receipt id so callers can
//! apply ledger-before-send semantics above this trait.

use async_trait::async_trait;

/// Provider acknowledgement for one delivered message.
pub type ReceiptId = String;

/// One inbound message normalised from any platform.
#[derive(Debug, Clone, PartialEq)]
pub struct InboundMessage {
    /// Owning platform id, e.g. `"telegram"`, `"discord"`.
    pub platform: String,
    /// Platform chat/channel identifier.
    pub chat_id: String,
    /// Platform user identifier of the sender.
    pub user_id: String,
    /// Message text (may be empty for non-text payloads).
    pub text: String,
    /// Provider message id, when the platform exposes one.
    pub message_id: Option<String>,
    /// Seconds since the Unix epoch, as reported by the platform.
    pub timestamp: f64,
}

/// One outbound message handed to an adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct OutboundMessage {
    /// Platform chat/channel identifier.
    pub chat_id: String,
    /// Message text to deliver.
    pub text: String,
    /// Provider message id this message replies to, when applicable.
    pub reply_to: Option<String>,
}

/// Information about one chat/channel, mirroring the upstream
/// `get_chat_info` dict (`name` + `type` of `"dm"`/`"group"`/
/// `"channel"`/`"thread"`/`"forum"`).
#[derive(Debug, Clone, PartialEq)]
pub struct ChatInfo {
    /// Display name (channel title, DM peer name, or the chat id).
    pub name: String,
    /// Gateway chat type: `"dm"`, `"group"`, `"channel"`, `"thread"`,
    /// or `"forum"`.
    pub chat_type: String,
    /// Public username/handle when the platform exposes one.
    pub username: Option<String>,
}

/// Source of one media payload handed to an adapter.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// Remote URL (`http(s)://…`) the platform fetches or references.
    Url(String),
    /// Local file path read by the adapter at send time.
    FilePath(String),
    /// In-memory bytes with an explicit `file_name` on the message.
    Bytes(Vec<u8>),
}

/// One media/voice outbound message handed to an adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaMessage {
    /// Platform chat/channel identifier.
    pub chat_id: String,
    /// Where the bytes/URL come from.
    pub source: MediaSource,
    /// Optional caption text.
    pub caption: Option<String>,
    /// Display file name override (defaults differ per platform).
    pub file_name: Option<String>,
    /// Provider message id this media replies to, when applicable.
    pub reply_to: Option<String>,
}

/// Rich-verb support flags an adapter reports via
/// [`PlatformAdapter::capabilities`]. The default (text-only) adapter
/// reports only `text_send`; every rich flag is `false` until an
/// adapter implements the verb for real, so gateway routing can name
/// refusals from the flags instead of probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterCapabilities {
    /// Plain text `send` (required by the trait; always true in the
    /// default).
    pub text_send: bool,
    /// Native media/file send (`send_media`).
    pub media_send: bool,
    /// Native voice/audio send (`send_voice`).
    pub voice_send: bool,
    /// In-place text edit (`edit_message`).
    pub edit_message: bool,
    /// Message deletion (`delete_message`).
    pub delete_message: bool,
    /// Typing indicator (`send_typing`).
    pub typing: bool,
    /// Emoji reactions (`add_reaction` / `remove_reaction`).
    pub reactions: bool,
    /// Chat metadata lookup (`get_chat_info`).
    pub chat_info: bool,
}

impl AdapterCapabilities {
    /// Text-only capabilities (the trait default).
    pub const fn text_only() -> Self {
        Self {
            text_send: true,
            media_send: false,
            voice_send: false,
            edit_message: false,
            delete_message: false,
            typing: false,
            reactions: false,
            chat_info: false,
        }
    }
}

/// Delivery or receive failure from a platform adapter.
#[derive(Debug, thiserror::Error)]
pub enum AdapterError {
    /// The platform rejected the request (HTTP/provider error body).
    #[error("platform error from {platform}: {message}")]
    Platform {
        /// Platform id that produced the error.
        platform: String,
        /// Human-readable provider error detail (already secret-redacted
        /// by the adapter; never a raw credential).
        message: String,
    },
    /// The adapter is shutting down or was never started.
    #[error("adapter unavailable: {0}")]
    Unavailable(String),
    /// Malformed payload from the provider that cannot be normalised.
    #[error("malformed payload from {platform}: {detail}")]
    Malformed {
        /// Platform id that produced the payload.
        platform: String,
        /// What was malformed.
        detail: String,
    },
    /// The adapter does not implement this rich verb. This is the
    /// named-refusal kind every default rich implementation returns,
    /// so an unsupported verb is never silent and never faked.
    #[error("unsupported operation {operation} on platform {platform}")]
    Unsupported {
        /// Platform id of the refusing adapter.
        platform: String,
        /// Operation name, e.g. `"send_media"`, `"edit_message"`.
        operation: String,
    },
}

impl AdapterError {
    /// Build the typed named-refusal error for an unimplemented verb.
    pub fn unsupported(platform: &str, operation: &str) -> Self {
        Self::Unsupported {
            platform: platform.to_owned(),
            operation: operation.to_owned(),
        }
    }
}

/// The frozen F3a contract every platform adapter implements.
///
/// Object-safe (`dyn PlatformAdapter`) so the gateway router can hold a
/// registry of adapters behind one type.
#[async_trait]
pub trait PlatformAdapter: Send + Sync {
    /// Stable platform id, e.g. `"telegram"`. Unique per registry.
    fn platform(&self) -> &str;

    /// Deliver one message; returns the provider receipt id.
    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError>;

    /// Yield the next inbound message, or `None` when the adapter has
    /// closed (shutdown or permanent transport loss).
    async fn next_inbound(&self) -> Option<InboundMessage>;

    /// Stop receiving and release resources. Default: no-op for
    /// adapters with nothing to release.
    async fn shutdown(&self) {}

    /// Rich capabilities this adapter really implements. Default:
    /// text-only. Adapters overriding a rich verb must set the
    /// matching flag; routing names refusals from these flags.
    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities::text_only()
    }

    /// Send one media/file message; returns the provider receipt id.
    /// Default: named [`AdapterError::Unsupported`] refusal.
    async fn send_media(&self, _msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "send_media"))
    }

    /// Send one voice/audio message natively; returns the provider
    /// receipt id. Default: named refusal.
    async fn send_voice(&self, _msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "send_voice"))
    }

    /// Edit a previously sent message in place; returns the edited
    /// message's receipt id. Default: named refusal.
    async fn edit_message(
        &self,
        _chat_id: &str,
        _message_id: &str,
        _content: &str,
    ) -> Result<ReceiptId, AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "edit_message"))
    }

    /// Delete a previously sent message. Default: named refusal.
    async fn delete_message(&self, _chat_id: &str, _message_id: &str) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "delete_message"))
    }

    /// Show a typing indicator in `chat_id`. Default: named refusal.
    async fn send_typing(&self, _chat_id: &str) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "send_typing"))
    }

    /// Add `emoji` as a reaction to a message. Default: named refusal.
    async fn add_reaction(
        &self,
        _chat_id: &str,
        _message_id: &str,
        _emoji: &str,
    ) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "add_reaction"))
    }

    /// Remove the bot's `emoji` reaction from a message. Default:
    /// named refusal.
    async fn remove_reaction(
        &self,
        _chat_id: &str,
        _message_id: &str,
        _emoji: &str,
    ) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(
            self.platform(),
            "remove_reaction",
        ))
    }

    /// Look up chat metadata. Default: named refusal.
    async fn get_chat_info(&self, _chat_id: &str) -> Result<ChatInfo, AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "get_chat_info"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Minimal in-memory adapter proving the trait is object-safe.
    struct Fake {
        inbox: Mutex<VecDeque<InboundMessage>>,
        sent: Mutex<Vec<OutboundMessage>>,
    }

    impl Fake {
        fn new(inbox: Vec<InboundMessage>) -> Self {
            Self {
                inbox: Mutex::new(inbox.into()),
                sent: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl PlatformAdapter for Fake {
        fn platform(&self) -> &str {
            "fake"
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            self.sent.lock().expect("lock").push(msg.clone());
            Ok("receipt-1".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            self.inbox.lock().expect("lock").pop_front()
        }
    }

    #[tokio::test]
    async fn trait_is_object_safe_and_roundtrips() {
        let fake = Fake::new(vec![InboundMessage {
            platform: "fake".to_owned(),
            chat_id: "c1".to_owned(),
            user_id: "u1".to_owned(),
            text: "hi".to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: 1.0,
        }]);
        let adapter: Box<dyn PlatformAdapter> = Box::new(fake);
        assert_eq!(adapter.platform(), "fake");
        let receipt = adapter
            .send(&OutboundMessage {
                chat_id: "c1".to_owned(),
                text: "hello".to_owned(),
                reply_to: None,
            })
            .await
            .expect("send ok");
        assert_eq!(receipt, "receipt-1");
        let inbound = adapter.next_inbound().await.expect("one inbound");
        assert_eq!(inbound.text, "hi");
        assert!(adapter.next_inbound().await.is_none());
    }

    fn media(chat_id: &str) -> MediaMessage {
        MediaMessage {
            chat_id: chat_id.to_owned(),
            source: MediaSource::Url("https://example.invalid/x.png".to_owned()),
            caption: None,
            file_name: None,
            reply_to: None,
        }
    }

    fn assert_unsupported(err: AdapterError, operation: &str) {
        match err {
            AdapterError::Unsupported {
                platform,
                operation: op,
            } => {
                assert_eq!(platform, "fake");
                assert_eq!(op, operation);
            }
            other => panic!("expected Unsupported({operation}), got {other:?}"),
        }
    }

    #[tokio::test]
    async fn default_rich_verbs_are_named_unsupported_refusals() {
        let adapter: Box<dyn PlatformAdapter> = Box::new(Fake::new(vec![]));
        assert_unsupported(
            adapter.send_media(&media("c1")).await.expect_err("refused"),
            "send_media",
        );
        assert_unsupported(
            adapter.send_voice(&media("c1")).await.expect_err("refused"),
            "send_voice",
        );
        assert_unsupported(
            adapter
                .edit_message("c1", "m1", "new")
                .await
                .expect_err("refused"),
            "edit_message",
        );
        assert_unsupported(
            adapter
                .delete_message("c1", "m1")
                .await
                .expect_err("refused"),
            "delete_message",
        );
        assert_unsupported(
            adapter.send_typing("c1").await.expect_err("refused"),
            "send_typing",
        );
        assert_unsupported(
            adapter
                .add_reaction("c1", "m1", "👍")
                .await
                .expect_err("refused"),
            "add_reaction",
        );
        assert_unsupported(
            adapter
                .remove_reaction("c1", "m1", "👍")
                .await
                .expect_err("refused"),
            "remove_reaction",
        );
        assert_unsupported(
            adapter.get_chat_info("c1").await.expect_err("refused"),
            "get_chat_info",
        );
    }

    #[test]
    fn default_capabilities_are_text_only() {
        let adapter: Box<dyn PlatformAdapter> = Box::new(Fake::new(vec![]));
        assert_eq!(adapter.capabilities(), AdapterCapabilities::text_only());
        assert!(adapter.capabilities().text_send);
        assert!(!adapter.capabilities().media_send);
        assert!(!adapter.capabilities().edit_message);
    }

    #[test]
    fn unsupported_error_names_platform_and_operation() {
        let err = AdapterError::unsupported("telegram", "send_voice");
        assert_eq!(
            err.to_string(),
            "unsupported operation send_voice on platform telegram"
        );
    }
}
