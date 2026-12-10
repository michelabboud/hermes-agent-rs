//! Hermes bots: fan-out dispatch over the frozen F3a `PlatformAdapter`
//! contract, a bot identity registry, and desktop-shared pure modules.
//!
//! Wave 4 package W4-F2. This crate owns no database file and binds no
//! port: dispatch runs in-process futures over adapters the caller
//! supplies, and the desktop/shared modules are pure functions over
//! values. Python references: `bots/dm_coordination.py` (fan-out),
//! `bots/dm_outcome.py` (presentation), `bots/desktop/{placement,
//! lease,rfb_filter,runtime}.py`, and `apps/shared/src/{reconnect-
//! backoff,backend-scope,gateway-liveness-policy,ui-preferences-merge}.ts`.
//!
//! - [`fanout`]: one outbound message to up to [`fanout::FAN_OUT_MAX`]
//!   adapters at once, per-adapter timeouts, partial-failure aggregation.
//! - [`registry`]: bot identity register/unregister/drain over adapters.
//! - [`presentation`]: fan-out result → one sentence per adapter.
//! - [`desktop`]: placement, control lease, RFB filter, idle arithmetic.
//! - [`shared`]: backoff, backend-scope keys, liveness policy, rebase.

pub mod desktop;
pub mod fanout;
pub mod presentation;
pub mod registry;
pub mod shared;

pub use fanout::{
    AdapterFailure, DEFAULT_PER_ADAPTER_TIMEOUT, FAN_OUT_MAX, FanoutOutcome, FanoutPolicy,
    FanoutReport, fan_out,
};
pub use registry::{BotIdentity, BotRegistry, BotRegistryError};

#[cfg(test)]
pub(crate) mod tests_support {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use hermes_gateway::{
        AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId,
    };

    /// Minimal delivering in-memory adapter for unit tests. Richer
    /// behaviours live in the integration tests' `common` fakes.
    pub(crate) struct FakeAdapter {
        platform: String,
        pub receipt: String,
        pub sent: Arc<Mutex<Vec<OutboundMessage>>>,
        pub shutdowns: Arc<AtomicUsize>,
    }

    impl FakeAdapter {
        pub(crate) fn simple(platform: &str) -> Self {
            Self {
                platform: platform.to_owned(),
                receipt: format!("{platform}-receipt"),
                sent: Arc::new(Mutex::new(Vec::new())),
                shutdowns: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    #[async_trait]
    impl PlatformAdapter for FakeAdapter {
        fn platform(&self) -> &str {
            &self.platform
        }

        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            self.sent.lock().expect("sent lock").push(msg.clone());
            Ok(self.receipt.clone())
        }

        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }

        async fn shutdown(&self) {
            self.shutdowns.fetch_add(1, Ordering::SeqCst);
        }
    }
}
