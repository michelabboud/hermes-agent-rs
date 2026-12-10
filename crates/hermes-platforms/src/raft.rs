//! Raft adapter (wake bridge semantics).
//!
//! Mirrors the Python adapter's unusual split: outbound `send` is a
//! deliberate no-op (the agent delivers through the `raft` CLI itself;
//! the gateway only posts wake hints), and inbound arrives as
//! content-free wake payloads on the bridge contract — any payload
//! carrying a content field (`body`, `content`, `message`, `messages`,
//! `preview`, `snippet`, `text`) is rejected, and the delivery id is
//! taken from the first present of `eventId`, `attemptId`, `messageId`,
//! `delivery_id`, `wake_id`, `id`. Spawning/supervising the external
//! `raft agent bridge` process is not ported (see unresolved); the
//! wake/activity payload contract is.

use crate::common::{Inbox, malformed, now_millis_string, now_unix_secs, resolve_setting};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "raft";

/// Exact wake prompt text (Python `_WAKE_PROMPT`).
pub const WAKE_PROMPT: &str = "Raft wake hint received. New Raft messages may be pending. If you have not read the Raft manual in this session, run `raft manual get raft-cli-overview` before using Raft commands.";

/// Bridge header carrying the shared bridge token (Python `BRIDGE_TOKEN_HEADER`).
pub const BRIDGE_TOKEN_HEADER: &str = "x-raft-bridge-token";

/// Wake payload keys searched for a delivery id, in Python order.
pub const WAKE_ID_KEYS: &[&str] = &[
    "eventId",
    "attemptId",
    "messageId",
    "delivery_id",
    "wake_id",
    "id",
];

/// Field names that must never appear in a wake payload (content-free gate).
pub const CONTENT_FIELD_NAMES: &[&str] = &[
    "body", "content", "message", "messages", "preview", "snippet", "text",
];

/// Default runtime session used as the wake chat id (Python `DEFAULT_RUNTIME_SESSION`).
pub const DEFAULT_RUNTIME_SESSION: &str = "default";

/// First content-field name present in `payload`, if any.
pub fn content_field_present(payload: &Value) -> Option<&'static str> {
    CONTENT_FIELD_NAMES
        .iter()
        .find(|name| payload.get(**name).is_some_and(|v| !v.is_null()))
        .copied()
}

/// Extract the delivery id from a wake payload: first non-blank value
/// among [`WAKE_ID_KEYS`] (stringified), else a generated `raft-wake-{ms}`.
pub fn extract_delivery_id(payload: &Value) -> String {
    for key in WAKE_ID_KEYS {
        if let Some(v) = payload.get(*key) {
            let rendered = match v {
                Value::String(s) => s.trim().to_owned(),
                Value::Number(n) => n.to_string(),
                _ => String::new(),
            };
            if !rendered.is_empty() {
                return rendered;
            }
        }
    }
    format!("raft-wake-{}", now_millis_string())
}

/// Validate a wake payload and normalise it to an inbound wake hint.
///
/// `Err(Malformed)` mirrors Python's 400s: non-object payloads,
/// `invalid_payload` for arrays/scalars, and `content_not_allowed`
/// when a content field is present.
pub fn parse_wake_payload(
    payload: &Value,
    runtime_session: &str,
) -> Result<InboundMessage, AdapterError> {
    if !payload.is_object() {
        return Err(malformed(
            PLATFORM,
            "invalid_payload: wake payload must be a JSON object",
        ));
    }
    if let Some(field) = content_field_present(payload) {
        return Err(malformed(
            PLATFORM,
            format!("content_not_allowed: wake payload carries content field '{field}'"),
        ));
    }
    let chat_id = if runtime_session.trim().is_empty() {
        DEFAULT_RUNTIME_SESSION.to_owned()
    } else {
        runtime_session.to_owned()
    };
    Ok(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id: "raft".to_owned(),
        text: WAKE_PROMPT.to_owned(),
        message_id: Some(extract_delivery_id(payload)),
        timestamp: now_unix_secs(),
    })
}

/// Raft adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct RaftConfig {
    /// Runtime session id used as the wake chat id (`RAFT_RUNTIME_SESSION`).
    pub runtime_session: Option<String>,
    /// Shared bridge token (`RAFT_BRIDGE_TOKEN`). The bridge HTTP
    /// server that checks it is not ported here; the constant names the
    /// header for the daemon wiring.
    pub bridge_token: Option<String>,
}

impl RaftConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            runtime_session: Some(resolve_setting(
                None,
                "RAFT_RUNTIME_SESSION",
                DEFAULT_RUNTIME_SESSION,
            )),
            bridge_token: Some(resolve_setting(None, "RAFT_BRIDGE_TOKEN", "")),
        }
    }

    fn runtime_session(&self) -> String {
        let s = resolve_setting(
            self.runtime_session.as_deref(),
            "RAFT_RUNTIME_SESSION",
            DEFAULT_RUNTIME_SESSION,
        );
        if s.trim().is_empty() {
            DEFAULT_RUNTIME_SESSION.to_owned()
        } else {
            s
        }
    }
}

/// Bounded FIFO for activity events (Python `ActivityQueue`, cap 500).
pub struct ActivityQueue {
    queue: Mutex<VecDeque<Value>>,
    capacity: usize,
}

impl ActivityQueue {
    /// Queue holding at most `capacity` events (oldest dropped beyond it).
    pub fn new(capacity: usize) -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            capacity: capacity.max(1),
        }
    }

    /// Push one activity event.
    pub fn push(&self, event: Value) {
        let mut q = self.queue.lock().expect("lock");
        while q.len() >= self.capacity {
            q.pop_front();
        }
        q.push_back(event);
    }

    /// Drain up to `max_events` oldest events.
    pub fn drain(&self, max_events: usize) -> Vec<Value> {
        let mut q = self.queue.lock().expect("lock");
        (0..max_events).filter_map(|_| q.pop_front()).collect()
    }

    /// Number of queued events.
    pub fn len(&self) -> usize {
        self.queue.lock().expect("lock").len()
    }

    /// Whether the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for ActivityQueue {
    fn default() -> Self {
        Self::new(500)
    }
}

/// Raft adapter implementing the frozen F3a contract.
///
/// `send` intentionally succeeds without delivering anywhere (Python
/// parity: delivery happens through the raft CLI by the agent, the
/// adapter only wakes it). The receipt is the current ms timestamp,
/// like Python's `SendResult` message id for this path.
pub struct RaftAdapter {
    config: RaftConfig,
    inbox: Arc<Inbox>,
    activity: Arc<ActivityQueue>,
    closed: AtomicBool,
}

impl RaftAdapter {
    /// Adapter with the given config.
    pub fn new(config: RaftConfig) -> Self {
        Self {
            config,
            inbox: Arc::new(Inbox::default()),
            activity: Arc::new(ActivityQueue::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Shared activity queue handle.
    pub fn activity_queue(&self) -> Arc<ActivityQueue> {
        self.activity.clone()
    }

    /// Ingest one wake payload: validate content-free, queue the hint.
    pub fn ingest_wake(&self, payload: &Value) -> Result<InboundMessage, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "raft adapter shut down".to_owned(),
            ));
        }
        let msg = parse_wake_payload(payload, &self.config.runtime_session())?;
        self.inbox.push(msg.clone());
        Ok(msg)
    }

    /// Ingest one already-decoded wake body (bridge seam: raw text in,
    /// validated hint out; invalid JSON is `invalid_json` malformed).
    pub fn ingest_wake_body(&self, raw: &str) -> Result<InboundMessage, AdapterError> {
        let payload: Value = if raw.trim().is_empty() {
            Value::Object(Default::default())
        } else {
            serde_json::from_str(raw)
                .map_err(|_| malformed(PLATFORM, "invalid_json: wake body is not valid JSON"))?
        };
        self.ingest_wake(&payload)
    }

    /// Push one activity event onto the bounded queue (Python
    /// `report_activity` / `/activity` path, minus its schema gate —
    /// see unresolved).
    pub fn report_activity(&self, event: Value) {
        self.activity.push(event);
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for RaftAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "raft adapter shut down".to_owned(),
            ));
        }
        // Deliberate no-op, Python parity: the agent delivers via the
        // raft CLI; this adapter only carries wake hints inbound.
        Ok(now_millis_string())
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.inbox.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> RaftConfig {
        RaftConfig {
            runtime_session: Some("session-1".to_owned()),
            bridge_token: None,
        }
    }

    fn outbound() -> OutboundMessage {
        OutboundMessage {
            chat_id: "session-1".to_owned(),
            text: "delivered via raft CLI by the agent".to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_is_successful_noop_like_python() {
        let adapter = RaftAdapter::new(cfg());
        let receipt = adapter.send(&outbound()).await.expect("noop send ok");
        assert!(!receipt.is_empty());
        // Nothing is queued by an outbound send.
        assert!(adapter.next_inbound().await.is_none());
    }

    #[tokio::test]
    async fn wake_payload_normalises_to_hint() {
        let adapter = RaftAdapter::new(cfg());
        let msg = adapter
            .ingest_wake(&json!({"eventId": "evt-7", "schema": "raft-wake.v1"}))
            .expect("ingest ok");
        assert_eq!(msg.platform, "raft");
        assert_eq!(msg.chat_id, "session-1");
        assert_eq!(msg.user_id, "raft");
        assert_eq!(msg.text, WAKE_PROMPT);
        assert_eq!(msg.message_id.as_deref(), Some("evt-7"));
        assert_eq!(
            adapter
                .next_inbound()
                .await
                .expect("queued")
                .message_id
                .as_deref(),
            Some("evt-7")
        );
    }

    #[test]
    fn delivery_id_key_precedence() {
        assert_eq!(
            extract_delivery_id(&json!({"id": "last", "messageId": "mid"})),
            "mid"
        );
        assert_eq!(
            extract_delivery_id(&json!({"attemptId": "att", "eventId": "evt"})),
            "evt"
        );
        assert_eq!(extract_delivery_id(&json!({"wake_id": "w1"})), "w1");
        assert_eq!(extract_delivery_id(&json!({"delivery_id": 42})), "42");
        assert!(extract_delivery_id(&json!({})).starts_with("raft-wake-"));
        // Blank strings are skipped for the next key.
        assert_eq!(
            extract_delivery_id(&json!({"eventId": "  ", "id": "fallback"})),
            "fallback"
        );
    }

    #[tokio::test]
    async fn content_bearing_wakes_are_rejected() {
        let adapter = RaftAdapter::new(cfg());
        for field in [
            "body", "content", "message", "messages", "preview", "snippet", "text",
        ] {
            let payload = json!({ "eventId": "e1" });
            let mut payload = payload;
            payload[field] = json!("secret payload text");
            let err = adapter.ingest_wake(&payload).expect_err("must reject");
            assert!(
                matches!(err, AdapterError::Malformed { .. }),
                "field {field}: {err}"
            );
            assert!(
                err.to_string().contains("content_not_allowed"),
                "field {field}: {err}"
            );
        }
        // Nothing queued from rejected wakes.
        assert!(adapter.next_inbound().await.is_none());
        // Null content fields do not count as carrying content (Python
        // _has_content_field checks truthiness).
        let ok = adapter
            .ingest_wake(&json!({"message": null, "eventId": "e2"}))
            .expect("null ok");
        assert_eq!(ok.message_id.as_deref(), Some("e2"));
    }

    #[tokio::test]
    async fn malformed_wake_bodies_never_panic() {
        let adapter = RaftAdapter::new(cfg());
        // Non-object JSON values.
        for raw in ["[1,2]", "\"text\"", "42", "true"] {
            let err = adapter.ingest_wake_body(raw).expect_err("must reject");
            assert!(
                matches!(err, AdapterError::Malformed { .. }),
                "raw {raw}: {err}"
            );
        }
        // Invalid JSON.
        let err = adapter.ingest_wake_body("{not json").expect_err("bad json");
        assert!(err.to_string().contains("invalid_json"));
        // Empty body is an empty payload in Python ({} -> generated id).
        let msg = adapter.ingest_wake_body("").expect("empty ok");
        assert!(msg.message_id.expect("id").starts_with("raft-wake-"));
        let msg = adapter.ingest_wake_body("   ").expect("blank ok");
        assert!(msg.message_id.is_some());
    }

    #[test]
    fn activity_queue_is_bounded_fifo() {
        let q = ActivityQueue::new(3);
        for i in 0..5 {
            q.push(json!({"i": i}));
        }
        assert_eq!(q.len(), 3);
        let drained = q.drain(2);
        assert_eq!(drained, vec![json!({"i": 2}), json!({"i": 3})]);
        assert_eq!(q.drain(10), vec![json!({"i": 4})]);
        assert!(q.is_empty());
        // Adapter-level report_activity feeds the same queue.
        let adapter = RaftAdapter::new(cfg());
        adapter.report_activity(json!({"hook": "x"}));
        assert_eq!(adapter.activity_queue().len(), 1);
    }

    #[tokio::test]
    async fn shutdown_blocks_wake_ingest_and_send() {
        let adapter = RaftAdapter::new(cfg());
        adapter.shutdown().await;
        assert!(matches!(
            adapter
                .ingest_wake(&json!({"eventId": "e"}))
                .expect_err("closed"),
            AdapterError::Unavailable(_)
        ));
        assert!(matches!(
            adapter.send(&outbound()).await,
            Err(AdapterError::Unavailable(_))
        ));
        assert!(adapter.next_inbound().await.is_none());
    }

    #[test]
    fn default_session_used_when_config_blank() {
        let adapter = RaftAdapter::new(RaftConfig::default());
        let msg = adapter.ingest_wake(&json!({"id": "x"})).expect("ok");
        assert_eq!(msg.chat_id, DEFAULT_RUNTIME_SESSION);
    }
}
