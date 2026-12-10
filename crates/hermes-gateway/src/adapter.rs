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
}
