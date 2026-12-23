//! Frozen F3a `PlatformAdapter` contract (Wave 3 gate).
//!
//! Every platform adapter implements exactly this trait. Adapters must
//! never panic on malformed provider payloads; delivery failures are
//! [`AdapterError`] values. `send` returns a receipt id so callers can
//! apply ledger-before-send semantics above this trait.

use async_trait::async_trait;
use serde::{Deserialize, Deserializer, Serialize};

use crate::messaging::{
    Choice, Download, Event, Kind, Limits, LiveState, RemoteFile, Route, approval_choices,
};

/// Provider acknowledgement for one delivered message.
pub type ReceiptId = String;

/// One inbound message normalised from any platform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Non-finite values are rejected at deserialisation ingress.
    #[serde(deserialize_with = "deserialize_finite_timestamp")]
    pub timestamp: f64,
}

/// Deserialise a timestamp, rejecting non-finite values at ingress.
fn deserialize_finite_timestamp<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    let timestamp = f64::deserialize(deserializer)?;
    if timestamp.is_finite() {
        Ok(timestamp)
    } else {
        Err(serde::de::Error::custom("timestamp must be finite"))
    }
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

    /// Yield the next rich inbound event, or `None` when closed.
    /// Default: map [`Self::next_inbound`] through
    /// [`Event::legacy`], dropping messages whose timestamp is not
    /// finite (rejected at ingress).
    async fn next_event(&self) -> Option<Event> {
        while let Some(msg) = self.next_inbound().await {
            if msg.timestamp.is_finite() {
                return Some(Event::legacy(msg));
            }
        }
        None
    }

    /// Platform size limits. Default: [`Limits::default`].
    fn limits(&self) -> Limits {
        Limits::default()
    }

    /// Send `msg` to `route`. Default: forward unthreaded sends to
    /// [`Self::send`]; refuse a mismatched chat or a nonempty thread
    /// by name instead of silently falling back to the parent chat.
    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        ensure_forwardable_route(self.platform(), route, &msg.chat_id, "send_to")?;
        self.send(msg).await
    }

    /// Send media or voice to `route`. Default: forward unthreaded
    /// sends to [`Self::send_voice`] when `voice` is true, otherwise
    /// to [`Self::send_media`]; refuse a mismatched chat or a
    /// nonempty thread by name.
    async fn media_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
        voice: bool,
    ) -> Result<ReceiptId, AdapterError> {
        ensure_forwardable_route(self.platform(), route, &msg.chat_id, "media_to")?;
        if voice {
            self.send_voice(msg).await
        } else {
            self.send_media(msg).await
        }
    }

    /// Send an approval prompt for request `id` to `route`. The prompt
    /// carries `msg.text` and, where the platform has them, one action
    /// control per choice, each tied to `id`. Default: the controls of
    /// [`approval_choices`] through [`Self::send_choices`], which takes no
    /// message to reply to. Only where that is unsupported, and so nothing
    /// was sent, the text alone goes out with [`Self::send_to`] and the
    /// human answers with the text command.
    async fn approval_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
        id: &str,
    ) -> Result<ReceiptId, AdapterError> {
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(self.platform(), "approval_to"));
        }
        let Some(choices) = approval_choices(id) else {
            return Err(AdapterError::Malformed {
                platform: self.platform().to_owned(),
                detail: "the approval request id cannot ride in a control".to_owned(),
            });
        };
        match self.send_choices(route, &msg.text, &choices).await {
            Err(AdapterError::Unsupported { .. }) => self.send_to(route, msg).await,
            sent => sent,
        }
    }

    /// Send `msg` to `route` as a document, never as a photo, video or
    /// voice note. Default: forward to [`Self::media_to`] with `voice`
    /// false, which already refuses a mismatched chat or a nonempty
    /// thread by name.
    async fn document_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.media_to(route, msg, false).await
    }

    /// Show a typing indicator in `route`. Default: forward
    /// unthreaded routes to [`Self::send_typing`]; refuse a nonempty
    /// thread by name.
    async fn typing_in(&self, route: &Route) -> Result<(), AdapterError> {
        ensure_forwardable_route(self.platform(), route, &route.chat, "typing_in")?;
        self.send_typing(&route.chat).await
    }

    /// Download `file`, refusing reads over `max` bytes. Default:
    /// named refusal.
    async fn download(&self, _file: &RemoteFile, _max: usize) -> Result<Download, AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "download"))
    }

    /// Read a stored delivery target in this platform's own syntax.
    /// Default: the whole target is one opaque chat id with no thread,
    /// kept exactly as written: an id may itself contain separators (a
    /// Matrix room id has a colon), so nothing is split off it. A blank
    /// target is refused.
    fn parse_target(&self, target: &str) -> Result<Route, AdapterError> {
        if target.trim().is_empty() {
            return Err(AdapterError::Malformed {
                platform: self.platform().to_owned(),
                detail: "the delivery target is blank".to_owned(),
            });
        }
        Ok(Route {
            chat: target.to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        })
    }

    /// Answer a callback query. Default: named refusal.
    async fn answer_callback(&self, _id: &str, _text: &str) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(
            self.platform(),
            "answer_callback",
        ))
    }

    /// Start receiving. Default: succeed, for adapters that are
    /// ready on construction.
    async fn start(&self) -> Result<(), AdapterError> {
        Ok(())
    }

    /// Quiesce before shutdown. Default: succeed.
    async fn quiesce(&self) -> Result<(), AdapterError> {
        Ok(())
    }

    /// Report durable acceptance of `event_id` before its work runs.
    /// Default: inert, for transports without a provider
    /// acknowledgment. [`Self::shutdown`] remains unchanged.
    async fn settled(&self, _event_id: &str, _accepted: bool) {}

    /// Choose the conversation an admitted event belongs to, before it is
    /// stored. Only `event.route` may change, and of it neither the chat nor
    /// whether it is a direct message: the sender was admitted to that chat,
    /// and an event that changes otherwise is dropped. Called while intake
    /// waits, so it must return at once, without any I/O; what the choice
    /// needs from the provider belongs in [`Self::prepare_route`]. An event
    /// that is delivered again is planned again. Default: the event stays
    /// where it arrived.
    ///
    /// [`AdapterError::Malformed`] drops the event. Any other error leaves
    /// it unacknowledged, to be delivered again.
    fn plan_route(&self, _event: &mut Event) -> Result<(), AdapterError> {
        Ok(())
    }

    /// Make the planned route of a stored event real, for example by
    /// creating its thread, before anything is run for it or sent to it. It
    /// may add to the text. The route is already committed and must stay as
    /// it is. It can be called more than once for an event, also after a
    /// restart. On an error nothing is sent to the route. Default: there is
    /// nothing to prepare.
    async fn prepare_route(&self, _event: &mut Event) -> Result<(), AdapterError> {
        Ok(())
    }

    /// Learn what the core decided about a command or a button press, for
    /// transports that must answer the provider. For a command,
    /// `authorized` says whether its sender may give it, and `true` comes
    /// only once the event is durably claimed. For a press it says whether
    /// exactly this press resolved its prompt.
    ///
    /// It is independent of [`Self::settled`] and may come before or after
    /// it; an event that is not accepted may have no verdict. Must return
    /// at once, without network I/O. Default: inert.
    fn report_verdict(&self, _event: &Event, _authorized: bool) {}

    /// Whether only the sender of `event` may see what is said in answer to
    /// it. Such an answer is sent with [`Self::send_for`] alone: without a
    /// preview, a typing indicator, an attachment or a control.
    ///
    /// Decide it from `event` alone, which is what is stored: the answer
    /// must be the same after a restart. Must return at once, without I/O.
    /// Default: answers are public.
    fn private_reply(&self, _event: &Event) -> bool {
        false
    }

    /// Send `msg`, a part of the answer to the stored `event`. An adapter
    /// for which [`Self::private_reply`] holds must show it to the sender
    /// of `event` only and fail when it cannot, never post it publicly.
    /// Default: [`Self::send_to`] the route of `event`.
    async fn send_for(
        &self,
        event: &Event,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.send_to(&event.route, msg).await
    }

    /// Where the live connection is, when the adapter owns one. Default:
    /// unknown.
    fn live_state(&self) -> Option<LiveState> {
        None
    }

    /// Send `text` to `route` with one control per choice; returns the
    /// receipt of the message that carries them, which is the message id a
    /// callback on them must arrive with. Default: named refusal.
    ///
    /// [`AdapterError::Unsupported`] promises that nothing was sent.
    async fn send_choices(
        &self,
        _route: &Route,
        _text: &str,
        _choices: &[Choice],
    ) -> Result<ReceiptId, AdapterError> {
        Err(AdapterError::unsupported(self.platform(), "send_choices"))
    }
}

/// Refuse a route the default forwarding verbs cannot honour: a chat
/// that disagrees with the message chat, or a nonempty thread the
/// adapter does not route. Never fall back to the parent chat.
fn ensure_forwardable_route(
    platform: &str,
    route: &Route,
    chat_id: &str,
    operation: &str,
) -> Result<(), AdapterError> {
    let has_thread = route
        .thread
        .as_deref()
        .is_some_and(|thread| !thread.is_empty());
    if route.chat != chat_id || has_thread {
        return Err(AdapterError::unsupported(platform, operation));
    }
    Ok(())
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

    use crate::messaging::{Download, Event, FileKind, Kind, RemoteFile, Route};

    fn sample_inbound() -> InboundMessage {
        InboundMessage {
            platform: "fake".to_owned(),
            chat_id: "c1".to_owned(),
            user_id: "u1".to_owned(),
            text: "hi".to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: 1.0,
        }
    }

    #[tokio::test]
    async fn legacy_event_round_trip() {
        let expected = sample_inbound();
        let adapter: Box<dyn PlatformAdapter> = Box::new(Fake::new(vec![sample_inbound()]));
        let event = adapter.next_event().await.expect("one event");
        let json = serde_json::to_string(&event).expect("serialize event");
        let round_tripped: Event = serde_json::from_str(&json).expect("deserialize event");
        assert_eq!(round_tripped.msg, expected);
        assert!(round_tripped.files.is_empty());
        assert!(round_tripped.callback.is_none());
        assert_eq!(round_tripped.event_id, "m1");
        assert_eq!(round_tripped.route.chat, "c1");
        assert_eq!(round_tripped.route.kind, Kind::Group);
        assert!(round_tripped.route.thread.is_none());
        assert!(round_tripped.route.scope.is_none());
        assert!(round_tripped.addressed);
        assert!(!round_tripped.bot);
    }

    #[tokio::test]
    async fn legacy_topic_refused() {
        let fake = Fake::new(vec![]);
        let adapter: &dyn PlatformAdapter = &fake;
        let route = Route {
            chat: "c1".to_owned(),
            kind: Kind::Thread,
            thread: Some("8".to_owned()),
            scope: None,
        };
        let err = adapter
            .send_to(
                &route,
                &OutboundMessage {
                    chat_id: "c1".to_owned(),
                    text: "hello".to_owned(),
                    reply_to: None,
                },
            )
            .await
            .expect_err("threaded send refused");
        assert_unsupported(err, "send_to");
        assert!(fake.sent.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn approval_and_document_defaults_forward_to_the_plain_verbs() {
        let fake = Fake::new(vec![]);
        let adapter: &dyn PlatformAdapter = &fake;
        let route = Route {
            chat: "c1".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let prompt = OutboundMessage {
            chat_id: "c1".to_owned(),
            text: "run it?".to_owned(),
            reply_to: None,
        };
        let receipt = adapter
            .approval_to(&route, &prompt, "req-1")
            .await
            .expect("an unthreaded prompt forwards as plain text");
        assert_eq!(receipt, "receipt-1");
        assert_eq!(
            fake.sent.lock().expect("lock").as_slice(),
            std::slice::from_ref(&prompt)
        );

        let threaded = Route {
            thread: Some("8".to_owned()),
            ..route.clone()
        };
        assert_unsupported(
            adapter
                .approval_to(&threaded, &prompt, "req-1")
                .await
                .expect_err("a threaded prompt is refused, not sent to the parent chat"),
            "send_to",
        );
        assert_eq!(fake.sent.lock().expect("lock").len(), 1);

        assert_unsupported(
            adapter
                .document_to(&route, &media("c1"))
                .await
                .expect_err("document forwards to the media verb, which the fake refuses"),
            "send_media",
        );
        assert_unsupported(
            adapter
                .document_to(&threaded, &media("c1"))
                .await
                .expect_err("a threaded document is refused by name"),
            "media_to",
        );
    }

    /// What [`Chooser`] does with `send_choices`.
    enum Controls {
        Shown,
        Unsupported,
        Rejected,
    }

    /// An adapter with (or without) native controls.
    struct Chooser {
        controls: Controls,
        shown: Mutex<Vec<(Route, String, Vec<Choice>)>>,
        texts: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl PlatformAdapter for Chooser {
        fn platform(&self) -> &str {
            "fake"
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            self.texts.lock().expect("lock").push(msg.text.clone());
            Ok("text-1".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        async fn send_choices(
            &self,
            route: &Route,
            text: &str,
            choices: &[Choice],
        ) -> Result<ReceiptId, AdapterError> {
            match self.controls {
                Controls::Shown => {
                    let shown = (route.clone(), text.to_owned(), choices.to_vec());
                    self.shown.lock().expect("lock").push(shown);
                    Ok("card-1".to_owned())
                }
                Controls::Unsupported => Err(AdapterError::unsupported("fake", "send_choices")),
                Controls::Rejected => Err(AdapterError::Platform {
                    platform: "fake".to_owned(),
                    message: "HTTP 500".to_owned(),
                }),
            }
        }
    }

    #[tokio::test]
    async fn approval_default_offers_choices_and_falls_back_to_text() {
        let chooser = |controls| Chooser {
            controls,
            shown: Mutex::default(),
            texts: Mutex::default(),
        };
        let route = Route {
            chat: "c1".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let prompt = OutboundMessage {
            chat_id: "c1".to_owned(),
            text: "run it?".to_owned(),
            reply_to: None,
        };

        let native = chooser(Controls::Shown);
        let receipt = native.approval_to(&route, &prompt, "req-1").await;
        assert_eq!(receipt.expect("the card is sent"), "card-1");
        assert!(native.texts.lock().expect("lock").is_empty());
        let shown = native.shown.lock().expect("lock").clone();
        assert_eq!(shown.len(), 1);
        let (at, text, choices) = &shown[0];
        assert_eq!((at, text.as_str()), (&route, "run it?"));
        let actions: Vec<&str> = choices.iter().map(|c| c.action.as_str()).collect();
        assert_eq!(
            actions,
            [
                "ea:once:req-1",
                "ea:session:req-1",
                "ea:always:req-1",
                "ea:deny:req-1"
            ]
        );

        // A route or an id the controls cannot stand for sends nothing.
        let elsewhere = OutboundMessage {
            chat_id: "c2".to_owned(),
            ..prompt.clone()
        };
        assert!(
            native
                .approval_to(&route, &elsewhere, "req-1")
                .await
                .is_err()
        );
        for id in ["", "a:b", "a b", &"a".repeat(54)] {
            let refused = native.approval_to(&route, &prompt, id).await;
            assert!(
                matches!(refused, Err(AdapterError::Malformed { .. })),
                "{id:?}"
            );
        }
        assert_eq!(native.shown.lock().expect("lock").len(), 1);

        let plain = chooser(Controls::Unsupported);
        let receipt = plain.approval_to(&route, &prompt, "req-1").await;
        assert_eq!(receipt.expect("the text is sent"), "text-1");
        assert_eq!(*plain.texts.lock().expect("lock"), ["run it?"]);

        // After any other failure the card may be there: no second prompt.
        let broken = chooser(Controls::Rejected);
        let failed = broken.approval_to(&route, &prompt, "req-1").await;
        assert!(matches!(failed, Err(AdapterError::Platform { .. })));
        assert!(broken.texts.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn route_and_verdict_hooks_default_to_nothing() {
        let adapter: Box<dyn PlatformAdapter> = Box::new(Fake::new(vec![]));
        let arrived = Event::legacy(sample_inbound());
        let mut event = arrived.clone();
        adapter.plan_route(&mut event).expect("planned");
        adapter.prepare_route(&mut event).await.expect("prepared");
        adapter.report_verdict(&event, true);
        assert_eq!(event, arrived);
        assert_eq!(adapter.live_state(), None);
        assert!(!adapter.private_reply(&event));
        let refused = adapter.send_choices(&event.route, "?", &[]).await;
        assert_unsupported(refused.expect_err("refused"), "send_choices");
    }

    #[tokio::test]
    async fn send_for_defaults_to_the_route_of_the_event() {
        let fake = Fake::new(vec![]);
        let mut event = Event::legacy(sample_inbound());
        let msg = OutboundMessage {
            chat_id: "c1".to_owned(),
            text: "answer".to_owned(),
            reply_to: None,
        };
        let receipt = fake.send_for(&event, &msg).await.expect("sent");
        assert_eq!(receipt, "receipt-1");
        assert_eq!(*fake.sent.lock().expect("lock"), [msg.clone()]);
        // A thread the adapter cannot reach is refused, not answered in the
        // parent chat.
        event.route.thread = Some("t1".to_owned());
        let refused = fake.send_for(&event, &msg).await;
        assert_unsupported(refused.expect_err("refused"), "send_to");
        assert_eq!(fake.sent.lock().expect("lock").len(), 1);
    }

    #[test]
    fn parse_target_default_is_one_opaque_chat() {
        let fake = Fake::new(vec![]);
        let adapter: &dyn PlatformAdapter = &fake;
        for target in ["c1", "-8:7", "!room:example.org", "@name"] {
            assert_eq!(
                adapter.parse_target(target).expect("an opaque chat"),
                Route {
                    chat: target.to_owned(),
                    kind: Kind::Group,
                    thread: None,
                    scope: None,
                }
            );
        }
        for blank in ["", "  ", "\t\n"] {
            let err = adapter.parse_target(blank).expect_err("blank refused");
            assert!(
                matches!(&err, AdapterError::Malformed { platform, .. } if platform == "fake"),
                "{err:?}"
            );
        }
    }

    #[test]
    fn fallback_event_id_hashes_serialized_message() {
        let mut msg = sample_inbound();
        msg.message_id = None;
        let first = Event::legacy(msg.clone());
        let again = Event::legacy(msg.clone());
        assert_eq!(first.event_id, again.event_id);
        assert_eq!(first.event_id.len(), 64);
        assert!(first.event_id.bytes().all(|b| b.is_ascii_hexdigit()));
        let mut other = msg;
        other.text = "different".to_owned();
        assert_ne!(first.event_id, Event::legacy(other).event_id);
    }

    #[tokio::test]
    async fn default_rich_verbs_forward_unthreaded_and_refuse_threaded() {
        let fake = Fake::new(vec![]);
        let adapter: &dyn PlatformAdapter = &fake;
        let route = Route {
            chat: "c1".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let receipt = adapter
            .send_to(
                &route,
                &OutboundMessage {
                    chat_id: "c1".to_owned(),
                    text: "hello".to_owned(),
                    reply_to: None,
                },
            )
            .await
            .expect("unthreaded send forwards");
        assert_eq!(receipt, "receipt-1");
        assert_eq!(fake.sent.lock().expect("lock").len(), 1);

        let limits = adapter.limits();
        assert_eq!(limits.text, 4096);
        assert_eq!(limits.caption, 1024);
        assert!(!limits.utf16);
        assert_eq!(limits.max_parts, None);

        assert_unsupported(
            adapter
                .media_to(&route, &media("c1"), false)
                .await
                .expect_err("media refused by fake"),
            "send_media",
        );
        assert_unsupported(
            adapter
                .media_to(&route, &media("c1"), true)
                .await
                .expect_err("voice refused by fake"),
            "send_voice",
        );
        assert_unsupported(
            adapter
                .typing_in(&route)
                .await
                .expect_err("typing refused by fake"),
            "send_typing",
        );

        let mismatched = Route {
            chat: "c2".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        assert_unsupported(
            adapter
                .send_to(
                    &mismatched,
                    &OutboundMessage {
                        chat_id: "c1".to_owned(),
                        text: "hello".to_owned(),
                        reply_to: None,
                    },
                )
                .await
                .expect_err("mismatched chat refused"),
            "send_to",
        );

        let threaded = Route {
            chat: "c1".to_owned(),
            kind: Kind::Thread,
            thread: Some("8".to_owned()),
            scope: None,
        };
        assert_unsupported(
            adapter
                .media_to(&threaded, &media("c1"), false)
                .await
                .expect_err("threaded media refused"),
            "media_to",
        );
        assert_unsupported(
            adapter
                .typing_in(&threaded)
                .await
                .expect_err("threaded typing refused"),
            "typing_in",
        );

        let file = RemoteFile {
            id: "f1".to_owned(),
            kind: FileKind::Image,
            name: None,
            mime: None,
            size: None,
        };
        assert_unsupported(
            adapter
                .download(&file, 1024)
                .await
                .expect_err("download refused"),
            "download",
        );
        assert_unsupported(
            adapter
                .answer_callback("q1", "ok")
                .await
                .expect_err("answer_callback refused"),
            "answer_callback",
        );
        let _download: Option<Download> = None;
        adapter.start().await.expect("start succeeds");
        adapter.quiesce().await.expect("quiesce succeeds");
        adapter.settled("m1", true).await;
        adapter.settled("m1", false).await;
    }

    #[test]
    fn event_wire_names_are_lowercase_and_debug_redacts_contents() {
        let mut msg = sample_inbound();
        msg.text = "secret-body-xyz".to_owned();
        let event = Event::legacy(msg);
        let json = serde_json::to_string(&event).expect("serialize event");
        assert!(json.contains("\"kind\":\"group\""), "{json}");
        let file = RemoteFile {
            id: "f1".to_owned(),
            kind: FileKind::Document,
            name: Some("notes.txt".to_owned()),
            mime: Some("text/plain".to_owned()),
            size: Some(3),
        };
        let file_json = serde_json::to_string(&file).expect("serialize file");
        assert!(file_json.contains("\"kind\":\"document\""), "{file_json}");
        let route_json = serde_json::to_string(&Route {
            chat: "c1".to_owned(),
            kind: Kind::Dm,
            thread: None,
            scope: None,
        })
        .expect("serialize route");
        assert!(route_json.contains("\"kind\":\"dm\""), "{route_json}");
        let rendered = format!("{event:?}");
        assert!(!rendered.contains("secret-body-xyz"), "{rendered}");
    }

    #[test]
    fn nonfinite_timestamp_rejected_on_deserialize() {
        let raw = r#"{"platform":"fake","chat_id":"c1","user_id":"u1","text":"hi","message_id":null,"timestamp":1e999}"#;
        assert!(serde_json::from_str::<InboundMessage>(raw).is_err());
        let raw_inf = r#"{"platform":"fake","chat_id":"c1","user_id":"u1","text":"hi","message_id":null,"timestamp":-1e999}"#;
        assert!(serde_json::from_str::<InboundMessage>(raw_inf).is_err());
    }
}
