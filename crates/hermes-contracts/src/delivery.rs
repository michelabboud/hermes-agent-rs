//! Outbound delivery contract for cron- and gateway-originated messages.
//!
//! Cron jobs and gateway surfaces both need to deliver finished text back to
//! a chat; placing the trait here lets cron depend on contracts instead of on
//! the gateway crate. Ledger-before-send bookkeeping (idempotency keys,
//! attempts, claim fencing) stays with the caller/gateway; this port is the
//! actual outbound send plus its receipt.

use serde::{Deserialize, Serialize};

use crate::{ContractsResult, SessionId};

/// One outbound message handed to [`DeliveryPort::send`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboundMessage {
    /// Originating session, when the delivery belongs to one.
    pub session_id: Option<SessionId>,
    /// Platform surface (`"telegram"`, `"discord"`, …).
    pub platform: String,
    /// Platform-native destination (chat id, channel id, …).
    pub target: String,
    /// Message text.
    pub text: String,
    /// Caller-owned idempotency key; implementations that support dedupe
    /// must not deliver the same key twice.
    pub idempotency_key: Option<String>,
}

/// Receipt for a completed [`DeliveryPort::send`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeliveryReceipt {
    /// Port-local delivery identifier.
    pub delivery_id: String,
    /// Platform-assigned message id, when the platform returned one.
    pub platform_message_id: Option<String>,
}

/// Outbound send port implemented by gateway/platform adapters.
#[async_trait::async_trait]
pub trait DeliveryPort: Send + Sync {
    /// Deliver one message; `Ok` means the platform accepted it.
    ///
    /// Callers record their delivery ledger entry before invoking this
    /// (ledger-before-send); the port itself is a single send attempt.
    async fn send(&self, message: OutboundMessage) -> ContractsResult<DeliveryReceipt>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct RecordingDelivery {
        sent: Mutex<Vec<OutboundMessage>>,
    }

    #[async_trait::async_trait]
    impl DeliveryPort for RecordingDelivery {
        async fn send(&self, message: OutboundMessage) -> ContractsResult<DeliveryReceipt> {
            let n = {
                let mut sent = self.sent.lock().unwrap();
                sent.push(message);
                sent.len()
            };
            Ok(DeliveryReceipt {
                delivery_id: format!("d-{n}"),
                platform_message_id: Some(format!("m-{n}")),
            })
        }
    }

    #[test]
    fn send_records_and_receipts() {
        use std::task::{Context, Poll, Waker};
        fn block_on<F: std::future::Future>(future: F) -> F::Output {
            let waker = Waker::noop();
            let mut cx = Context::from_waker(waker);
            let mut future = Box::pin(future);
            match future.as_mut().poll(&mut cx) {
                Poll::Ready(out) => out,
                Poll::Pending => panic!("fake delivery must never pend"),
            }
        }

        let delivery = RecordingDelivery {
            sent: Mutex::new(Vec::new()),
        };
        let receipt = block_on(delivery.send(OutboundMessage {
            session_id: Some(SessionId::new("s1")),
            platform: "telegram".into(),
            target: "chat-42".into(),
            text: "done".into(),
            idempotency_key: Some("cron:job1:run1".into()),
        }))
        .unwrap();
        assert_eq!(receipt.delivery_id, "d-1");
        assert_eq!(receipt.platform_message_id.as_deref(), Some("m-1"));
        assert_eq!(delivery.sent.lock().unwrap().len(), 1);
    }
}
