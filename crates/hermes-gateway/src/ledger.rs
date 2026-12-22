//! Ledger-before-send: record the obligation, then send, then settle.
//!
//! Mirrors Python's delivery-ledger bracket
//! (`gateway/platforms/base_delivery_ledger.py`): the final reply is
//! recorded *before* the platform send so a crash before the provider
//! ACK leaves a row a later sweep can redeliver, and the entry is
//! settled (delivered + receipt, or failed + error) from the send
//! result. The default implementation is in-memory; a durable
//! gateway-owned ledger DB is a later package (see crate docs).

use std::future::Future;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;

use crate::adapter::{AdapterError, OutboundMessage, ReceiptId};
use crate::registry::AdapterRegistry;

/// Settlement state of one ledger entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerStatus {
    /// Recorded, send not yet (known to have) completed.
    Pending,
    /// Platform accepted the message; carries its receipt id.
    Delivered {
        /// Provider receipt id returned by the adapter.
        receipt: ReceiptId,
    },
    /// Send failed; carries the failure detail.
    Failed {
        /// Adapter error detail (already secret-redacted upstream).
        error: String,
    },
}

/// One recorded outbound obligation.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerEntry {
    /// Ledger-local obligation id.
    pub id: String,
    /// Platform the message is bound for.
    pub platform: String,
    /// Destination chat id.
    pub chat_id: String,
    /// Message text recorded before sending.
    pub text: String,
    /// Provider message this replies to, when applicable.
    pub reply_to: Option<String>,
    /// Settlement state.
    pub status: LedgerStatus,
    /// Epoch seconds when the obligation was recorded.
    pub recorded_at: f64,
}

/// Bookkeeping seam above [`crate::PlatformAdapter::send`].
///
/// Implementations must make [`Self::record_obligation`] fast and
/// reliable: it runs *before* the send it protects.
#[async_trait]
pub trait SendLedger: Send + Sync {
    /// Record `(platform, chat_id, text)` before any send attempt;
    /// returns the obligation id used to settle the entry.
    async fn record_obligation(
        &self,
        platform: &str,
        chat_id: &str,
        text: &str,
        reply_to: Option<&str>,
    ) -> String;

    /// Settle `id` as delivered with the platform `receipt`.
    async fn mark_delivered(&self, id: &str, receipt: &str);

    /// Settle `id` as failed with `error`.
    async fn mark_failed(&self, id: &str, error: &str);

    /// Snapshot of all entries in record order (audit/tests).
    async fn entries(&self) -> Vec<LedgerEntry>;
}

/// Default in-memory [`SendLedger`]: process-local, no durability.
#[derive(Default)]
pub struct InMemoryLedger {
    inner: Mutex<LedgerInner>,
}

#[derive(Default)]
struct LedgerInner {
    entries: Vec<LedgerEntry>,
    next_id: u64,
}

impl InMemoryLedger {
    /// Empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    fn find_mut<'a>(inner: &'a mut LedgerInner, id: &str) -> Option<&'a mut LedgerEntry> {
        inner.entries.iter_mut().find(|entry| entry.id == id)
    }
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[async_trait]
impl SendLedger for InMemoryLedger {
    async fn record_obligation(
        &self,
        platform: &str,
        chat_id: &str,
        text: &str,
        reply_to: Option<&str>,
    ) -> String {
        let mut inner = self.inner.lock().expect("lock");
        inner.next_id += 1;
        let id = format!("ledger-{}", inner.next_id);
        inner.entries.push(LedgerEntry {
            id: id.clone(),
            platform: platform.to_owned(),
            chat_id: chat_id.to_owned(),
            text: text.to_owned(),
            reply_to: reply_to.map(str::to_owned),
            status: LedgerStatus::Pending,
            recorded_at: now_epoch(),
        });
        id
    }

    async fn mark_delivered(&self, id: &str, receipt: &str) {
        let mut inner = self.inner.lock().expect("lock");
        if let Some(entry) = Self::find_mut(&mut inner, id) {
            entry.status = LedgerStatus::Delivered {
                receipt: receipt.to_owned(),
            };
        }
    }

    async fn mark_failed(&self, id: &str, error: &str) {
        let mut inner = self.inner.lock().expect("lock");
        if let Some(entry) = Self::find_mut(&mut inner, id) {
            entry.status = LedgerStatus::Failed {
                error: error.to_owned(),
            };
        }
    }

    async fn entries(&self) -> Vec<LedgerEntry> {
        self.inner.lock().expect("lock").entries.clone()
    }
}

/// Failure of [`send_ledgered`].
#[derive(Debug, thiserror::Error)]
pub enum SendLedgerError {
    /// No adapter is registered for the platform. Nothing is recorded:
    /// there is no delivery adapter to bind the obligation to (Python
    /// resolves the delivery adapter before opening the bracket).
    #[error("no adapter registered for platform '{platform}'")]
    NoAdapter {
        /// Platform that has no adapter.
        platform: String,
    },
    /// The adapter's send failed after the obligation was recorded.
    #[error(transparent)]
    Adapter(#[from] AdapterError),
}

/// Ledger-before-send over the registry: record the obligation, await
/// the adapter send, settle the entry from the result.
///
/// Ordering guarantee: [`SendLedger::record_obligation`] completes
/// before `adapter.send` is awaited, so a crash mid-send leaves a
/// `Pending` row rather than silence.
pub async fn send_ledgered(
    registry: &AdapterRegistry,
    ledger: &dyn SendLedger,
    platform: &str,
    msg: &OutboundMessage,
) -> Result<ReceiptId, SendLedgerError> {
    let Some(adapter) = registry.get(platform) else {
        return Err(SendLedgerError::NoAdapter {
            platform: platform.to_owned(),
        });
    };
    send_recorded(ledger, platform, msg, adapter.send(msg)).await
}

/// The ledger bracket around any provider call: record the obligation
/// for `msg`, drive `send`, settle the entry from its result.
///
/// `send` is a lazy future the caller built after resolving the adapter
/// (an unresolved adapter never reaches this function, so nothing is
/// recorded for it). It is not polled until
/// [`SendLedger::record_obligation`] has returned, which is the whole
/// guarantee: a crash or cancellation mid-send leaves a `Pending` row.
/// `msg` is only what is recorded; the caller decides what text that
/// carries (for example a fixed kind label instead of a body), and the
/// future decides what is actually sent.
pub async fn send_recorded<F>(
    ledger: &dyn SendLedger,
    platform: &str,
    msg: &OutboundMessage,
    send: F,
) -> Result<ReceiptId, SendLedgerError>
where
    F: Future<Output = Result<ReceiptId, AdapterError>> + Send,
{
    let obligation_id = ledger
        .record_obligation(platform, &msg.chat_id, &msg.text, msg.reply_to.as_deref())
        .await;
    match send.await {
        Ok(receipt) => {
            ledger.mark_delivered(&obligation_id, &receipt).await;
            Ok(receipt)
        }
        Err(err) => {
            ledger.mark_failed(&obligation_id, &err.to_string()).await;
            Err(SendLedgerError::Adapter(err))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{InboundMessage, PlatformAdapter};
    use crate::registry::RegistryError;
    use std::sync::Arc;

    /// Adapter that logs call order into a shared log and can be told to fail.
    struct LoggingAdapter {
        platform: String,
        log: Arc<Mutex<Vec<String>>>,
        fail: bool,
    }

    #[async_trait]
    impl PlatformAdapter for LoggingAdapter {
        fn platform(&self) -> &str {
            &self.platform
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            self.log.lock().expect("lock").push("send".to_owned());
            if self.fail {
                return Err(AdapterError::Platform {
                    platform: self.platform.clone(),
                    message: "provider rejected".to_owned(),
                });
            }
            Ok("receipt-42".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
    }

    /// Ledger that logs record/settle calls into the same shared log.
    struct LoggingLedger {
        inner: InMemoryLedger,
        log: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl SendLedger for LoggingLedger {
        async fn record_obligation(
            &self,
            platform: &str,
            chat_id: &str,
            text: &str,
            reply_to: Option<&str>,
        ) -> String {
            self.log.lock().expect("lock").push("record".to_owned());
            self.inner
                .record_obligation(platform, chat_id, text, reply_to)
                .await
        }
        async fn mark_delivered(&self, id: &str, receipt: &str) {
            self.log.lock().expect("lock").push("delivered".to_owned());
            self.inner.mark_delivered(id, receipt).await;
        }
        async fn mark_failed(&self, id: &str, error: &str) {
            self.log.lock().expect("lock").push("failed".to_owned());
            self.inner.mark_failed(id, error).await;
        }
        async fn entries(&self) -> Vec<LedgerEntry> {
            self.inner.entries().await
        }
    }

    fn registry_with(adapter: LoggingAdapter) -> AdapterRegistry {
        let mut registry = AdapterRegistry::new();
        registry.register(Box::new(adapter)).expect("register");
        registry
    }

    fn outbound() -> OutboundMessage {
        OutboundMessage {
            chat_id: "c1".to_owned(),
            text: "hello".to_owned(),
            reply_to: Some("m1".to_owned()),
        }
    }

    #[tokio::test]
    async fn obligation_is_recorded_before_send_and_settled_with_receipt() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let registry = registry_with(LoggingAdapter {
            platform: "telegram".to_owned(),
            log: log.clone(),
            fail: false,
        });
        let ledger = LoggingLedger {
            inner: InMemoryLedger::new(),
            log: log.clone(),
        };

        let receipt = send_ledgered(&registry, &ledger, "telegram", &outbound())
            .await
            .expect("send ok");
        assert_eq!(receipt, "receipt-42");
        assert_eq!(
            *log.lock().expect("lock"),
            ["record", "send", "delivered"],
            "record must precede send"
        );

        let entries = ledger.entries().await;
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].platform, "telegram");
        assert_eq!(entries[0].chat_id, "c1");
        assert_eq!(entries[0].text, "hello");
        assert_eq!(entries[0].reply_to.as_deref(), Some("m1"));
        assert_eq!(
            entries[0].status,
            LedgerStatus::Delivered {
                receipt: "receipt-42".to_owned()
            }
        );
    }

    #[tokio::test]
    async fn failed_send_settles_entry_as_failed() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let registry = registry_with(LoggingAdapter {
            platform: "telegram".to_owned(),
            log: log.clone(),
            fail: true,
        });
        let ledger = LoggingLedger {
            inner: InMemoryLedger::new(),
            log: log.clone(),
        };

        let err = send_ledgered(&registry, &ledger, "telegram", &outbound())
            .await
            .expect_err("send must fail");
        assert!(matches!(err, SendLedgerError::Adapter(_)));
        assert_eq!(*log.lock().expect("lock"), ["record", "send", "failed"]);

        let entries = ledger.entries().await;
        assert_eq!(entries.len(), 1);
        match &entries[0].status {
            LedgerStatus::Failed { error } => {
                assert!(error.contains("provider rejected"), "error was: {error}");
            }
            other => panic!("expected failed entry, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn send_recorded_polls_the_future_only_after_the_obligation_exists() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let ledger = LoggingLedger {
            inner: InMemoryLedger::new(),
            log: log.clone(),
        };
        let send_log = log.clone();
        // The future is built first but must not run until recorded.
        let send = async move {
            send_log.lock().expect("lock").push("send".to_owned());
            Ok::<_, AdapterError>("r1".to_owned())
        };
        let receipt = send_recorded(&ledger, "telegram", &outbound(), send)
            .await
            .expect("send ok");
        assert_eq!(receipt, "r1");
        assert_eq!(*log.lock().expect("lock"), ["record", "send", "delivered"]);

        let failing =
            async { Err::<ReceiptId, _>(AdapterError::unsupported("telegram", "send_media")) };
        let err = send_recorded(&ledger, "telegram", &outbound(), failing)
            .await
            .expect_err("must fail");
        assert!(matches!(err, SendLedgerError::Adapter(_)), "{err:?}");
        let entries = ledger.entries().await;
        assert_eq!(entries.len(), 2);
        assert!(matches!(entries[1].status, LedgerStatus::Failed { .. }));
    }

    #[tokio::test]
    async fn missing_adapter_records_nothing() {
        let registry = AdapterRegistry::new();
        let ledger = InMemoryLedger::new();
        let err = send_ledgered(&registry, &ledger, "telegram", &outbound())
            .await
            .expect_err("no adapter must fail");
        assert!(
            matches!(err, SendLedgerError::NoAdapter { .. }),
            "got {err:?}"
        );
        assert!(ledger.entries().await.is_empty());
    }

    #[tokio::test]
    async fn in_memory_ledger_ids_are_unique_and_ordered() {
        let ledger = InMemoryLedger::new();
        let first = ledger.record_obligation("telegram", "c1", "a", None).await;
        let second = ledger.record_obligation("telegram", "c2", "b", None).await;
        assert_ne!(first, second);
        let entries = ledger.entries().await;
        assert_eq!(entries.len(), 2);
        assert!(matches!(entries[0].status, LedgerStatus::Pending));
        // Settling an unknown id is a no-op, never a panic.
        ledger.mark_delivered("no-such-id", "r").await;
        ledger.mark_failed("no-such-id", "e").await;
        assert_eq!(ledger.entries().await.len(), 2);
    }

    #[tokio::test]
    async fn registry_duplicate_still_rejected_here() {
        // Sanity: the registry type used by send_ledgered enforces uniqueness.
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut registry = registry_with(LoggingAdapter {
            platform: "telegram".to_owned(),
            log: log.clone(),
            fail: false,
        });
        let dup = registry.register(Box::new(LoggingAdapter {
            platform: "telegram".to_owned(),
            log,
            fail: false,
        }));
        assert!(matches!(dup, Err(RegistryError::Duplicate { .. })));
    }
}
