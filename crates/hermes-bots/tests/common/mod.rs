//! Shared fake adapters for integration tests: gate-controlled delays,
//! errors, panics, and in-flight tracking. No network, no ports.

#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use tokio::sync::Notify;

#[derive(Clone)]
pub enum Behavior {
    Deliver,
    PlatformError(String),
    Unavailable(String),
    Malformed(String),
    Panic,
    Gated(Arc<Notify>),
}

/// Adapter that records how many sends overlap inside it, so tests can
/// prove the fan-out concurrency bound from the inside.
pub struct TrackedAdapter {
    platform: String,
    behavior: Behavior,
    delay: Duration,
    pub in_flight: Arc<AtomicUsize>,
    pub max_in_flight: Arc<AtomicUsize>,
    pub send_starts: Arc<AtomicUsize>,
    pub shutdowns: Arc<AtomicUsize>,
    pub sent: Arc<Mutex<Vec<OutboundMessage>>>,
}

impl TrackedAdapter {
    pub fn new(platform: &str, delay: Duration) -> Self {
        Self {
            platform: platform.to_owned(),
            behavior: Behavior::Deliver,
            delay,
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: Arc::new(AtomicUsize::new(0)),
            send_starts: Arc::new(AtomicUsize::new(0)),
            shutdowns: Arc::new(AtomicUsize::new(0)),
            sent: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn with_behavior(platform: &str, behavior: Behavior) -> Self {
        let mut adapter = Self::new(platform, Duration::ZERO);
        adapter.behavior = behavior;
        adapter
    }

    pub fn gated(platform: &str, gate: Arc<Notify>) -> Self {
        Self::with_behavior(platform, Behavior::Gated(gate))
    }

    pub fn receipt(&self) -> String {
        format!("{}-receipt", self.platform)
    }
}

#[async_trait]
impl PlatformAdapter for TrackedAdapter {
    fn platform(&self) -> &str {
        &self.platform
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        self.sent.lock().expect("sent lock").push(msg.clone());
        self.send_starts.fetch_add(1, Ordering::SeqCst);
        let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(now, Ordering::SeqCst);
        let result = match &self.behavior {
            Behavior::Deliver => {
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                Ok(self.receipt())
            }
            Behavior::PlatformError(message) => Err(AdapterError::Platform {
                platform: self.platform.clone(),
                message: message.clone(),
            }),
            Behavior::Unavailable(message) => Err(AdapterError::Unavailable(message.clone())),
            Behavior::Malformed(detail) => Err(AdapterError::Malformed {
                platform: self.platform.clone(),
                detail: detail.clone(),
            }),
            Behavior::Panic => panic!("tracked adapter {} panicked on purpose", self.platform),
            Behavior::Gated(gate) => {
                gate.notified().await;
                Ok(self.receipt())
            }
        };
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        None
    }

    async fn shutdown(&self) {
        self.shutdowns.fetch_add(1, Ordering::SeqCst);
    }
}

/// Poll until `counter` reaches `target` (bounded, so a broken dispatch
/// fails the test instead of hanging it).
pub async fn wait_for_starts(counter: &AtomicUsize, target: usize) {
    for _ in 0..2000 {
        if counter.load(Ordering::SeqCst) >= target {
            return;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    panic!(
        "send starts never reached {target} (saw {})",
        counter.load(Ordering::SeqCst)
    );
}

pub fn outbound() -> OutboundMessage {
    OutboundMessage {
        chat_id: "chat-1".to_owned(),
        text: "hello bots".to_owned(),
        reply_to: None,
    }
}
