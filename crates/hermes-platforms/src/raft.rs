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

use crate::common::intake::{IntakeError, WebhookIntake, stable_event_id};
use crate::common::{Inbox, malformed, now_millis_string, now_unix_secs, resolve_setting};
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Map, Value, json};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "raft";

/// Fixed sender principal for inbound wake hints (Python `user_id="raft-bridge"`).
pub const BRIDGE_USER_ID: &str = "raft-bridge";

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

/// Default maximum request body size in bytes (Python `DEFAULT_MAX_BODY_BYTES`).
pub const DEFAULT_MAX_BODY_BYTES: usize = 16_384;

/// Upper bound on configurable `max_body_bytes` (1 MiB).
pub const MAX_ALLOWED_BODY_BYTES: usize = 1 << 20;

/// Activity event schema version (Python `ACTIVITY_EVENT_SCHEMA`).
pub const ACTIVITY_EVENT_SCHEMA: &str = "raft-activity.v1";

/// Activity drain payload schema version (Python `ACTIVITY_DRAIN_SCHEMA`).
pub const ACTIVITY_DRAIN_SCHEMA: &str = "raft-activity-drain.v1";

/// Default bounded capacity for [`ActivityQueue`] (Python `DEFAULT_ACTIVITY_QUEUE_CAP`).
pub const DEFAULT_ACTIVITY_QUEUE_CAP: usize = 500;

/// Default maximum events returned by a drain call.
pub const DEFAULT_ACTIVITY_DRAIN_MAX: usize = 200;

/// Maximum length in characters for `toolInput` / `toolOutput` (Python `ACTIVITY_CONTENT_CAP`).
pub const ACTIVITY_CONTENT_CAP: usize = 4096;

/// Bounded acknowledged webhook intake capacity for wake hints.
pub const WEBHOOK_INTAKE_CAPACITY: usize = 64;

const MAX_SCALAR_LENGTH: usize = 120;

const ACTIVITY_ALLOWED_FIELDS: &[&str] = &[
    "schema",
    "eventId",
    "sessionId",
    "hookEventName",
    "status",
    "occurredAt",
    "toolName",
    "toolInput",
    "toolOutput",
    "toolInputTruncated",
    "toolOutputTruncated",
    "truncated",
    "errorClass",
    "durationMs",
];

/// Errors returned by [`RaftAdapter::submit_wake_body`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaftWakeError {
    /// Non-empty body is not valid UTF-8 / JSON.
    InvalidJson,
    /// Decoded JSON value is not an object.
    InvalidPayload,
    /// Payload contains a forbidden content field anywhere recursively.
    ContentNotAllowed,
    /// Adapter is closed or acknowledged intake failed to settle.
    NotReady(IntakeError),
}

impl RaftWakeError {
    /// Stable error tag for HTTP JSON responses.
    pub fn code(self) -> &'static str {
        match self {
            Self::InvalidJson => "invalid_json",
            Self::InvalidPayload => "invalid_payload",
            Self::ContentNotAllowed => "content_not_allowed",
            Self::NotReady(_) => "not_ready",
        }
    }
}

/// Errors returned by [`RaftAdapter::submit_activity_body`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RaftActivityError {
    /// Body is not valid JSON.
    InvalidJson,
    /// Decoded JSON failed `raft-activity.v1` validation.
    InvalidEvent(&'static str),
}

impl RaftActivityError {
    /// Static error text that never echoes submitted body data.
    pub fn message(self) -> &'static str {
        match self {
            Self::InvalidJson => "invalid_json",
            Self::InvalidEvent(msg) => msg,
        }
    }
}

/// First forbidden content-field name found recursively anywhere in
/// `payload`, matched case-insensitively (even when its value is `null`).
pub fn content_field_present(payload: &Value) -> Option<&'static str> {
    match payload {
        Value::Object(map) => {
            for (key, value) in map {
                let normalized = key.trim().to_lowercase();
                if let Some(&name) = CONTENT_FIELD_NAMES.iter().find(|&&name| name == normalized) {
                    return Some(name);
                }
                if let Some(nested) = content_field_present(value) {
                    return Some(nested);
                }
            }
            None
        }
        Value::Array(items) => items.iter().find_map(content_field_present),
        _ => None,
    }
}

fn extract_explicit_delivery_id(payload: &Value) -> Option<String> {
    for key in WAKE_ID_KEYS {
        if let Some(v) = payload.get(*key) {
            let rendered = match v {
                Value::String(s) => s.trim().to_owned(),
                Value::Number(n) => n.to_string(),
                _ => String::new(),
            };
            if !rendered.is_empty() {
                return Some(rendered);
            }
        }
    }
    None
}

/// Extract the delivery id from a wake payload: first non-blank value
/// among [`WAKE_ID_KEYS`] (stringified), else a generated `raft-wake-{ms}`.
pub fn extract_delivery_id(payload: &Value) -> String {
    extract_explicit_delivery_id(payload)
        .unwrap_or_else(|| format!("raft-wake-{}", now_millis_string()))
}

fn is_safe_scalar(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_SCALAR_LENGTH
        && value.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'@' | b'/' | b' ' | b'-')
        })
}

fn parse_duration_ms(value: &Value) -> Option<u64> {
    let n = value.as_number()?;
    if let Some(u) = n.as_u64() {
        return Some(u);
    }
    if let Some(i) = n.as_i64() {
        return (i >= 0).then_some(i as u64);
    }
    let f = n.as_f64()?;
    if f.is_finite() && f >= 0.0 && f < (u64::MAX as f64) {
        Some(f as u64)
    } else {
        None
    }
}

/// Validate a `raft-activity.v1` event against the upstream allowlist and
/// cap `toolInput`/`toolOutput` at [`ACTIVITY_CONTENT_CAP`] characters.
///
/// Returned errors are static strings and never echo submitted data.
pub fn validate_activity_event(value: &Value) -> Result<Value, &'static str> {
    let Some(obj) = value.as_object() else {
        return Err("activity event must be an object");
    };
    if obj.get("schema").and_then(Value::as_str) != Some(ACTIVITY_EVENT_SCHEMA) {
        return Err("unsupported activity event schema");
    }
    if obj
        .keys()
        .any(|key| !ACTIVITY_ALLOWED_FIELDS.contains(&key.as_str()))
    {
        return Err("activity event contains disallowed field");
    }
    for (key, err) in [
        (
            "eventId",
            "activity event eventId must be a safe non-empty string",
        ),
        (
            "sessionId",
            "activity event sessionId must be a safe non-empty string",
        ),
        (
            "hookEventName",
            "activity event hookEventName must be a safe non-empty string",
        ),
        (
            "occurredAt",
            "activity event occurredAt must be a safe non-empty string",
        ),
    ] {
        if !obj
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(is_safe_scalar)
        {
            return Err(err);
        }
    }
    if !matches!(
        obj.get("status").and_then(Value::as_str),
        Some("ok" | "error")
    ) {
        return Err("activity event status must be ok|error");
    }
    for (key, err) in [
        ("toolName", "activity event toolName must be a safe string"),
        (
            "errorClass",
            "activity event errorClass must be a safe string",
        ),
    ] {
        if let Some(val) = obj.get(key)
            && !val.is_null()
            && !val.as_str().is_some_and(is_safe_scalar)
        {
            return Err(err);
        }
    }
    let mut out = obj.clone();
    if let Some(val) = obj.get("durationMs")
        && !val.is_null()
    {
        let ms = parse_duration_ms(val)
            .ok_or("activity event durationMs must be a non-negative number")?;
        out.insert("durationMs".to_owned(), Value::Number(ms.into()));
    }
    for (key, err) in [
        ("truncated", "activity event truncated must be a boolean"),
        (
            "toolInputTruncated",
            "activity event toolInputTruncated must be a boolean",
        ),
        (
            "toolOutputTruncated",
            "activity event toolOutputTruncated must be a boolean",
        ),
    ] {
        if let Some(val) = obj.get(key)
            && !val.is_null()
            && !val.is_boolean()
        {
            return Err(err);
        }
    }
    for (key, flag, err) in [
        (
            "toolInput",
            "toolInputTruncated",
            "activity event toolInput must be a string",
        ),
        (
            "toolOutput",
            "toolOutputTruncated",
            "activity event toolOutput must be a string",
        ),
    ] {
        if let Some(val) = obj.get(key)
            && !val.is_null()
        {
            let text = val.as_str().ok_or(err)?;
            if text.chars().count() > ACTIVITY_CONTENT_CAP {
                let capped: String = text.chars().take(ACTIVITY_CONTENT_CAP).collect();
                out.insert(key.to_owned(), Value::String(capped));
                out.insert(flag.to_owned(), Value::Bool(true));
                out.insert("truncated".to_owned(), Value::Bool(true));
            }
        }
    }
    Ok(Value::Object(out))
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
        user_id: BRIDGE_USER_ID.to_owned(),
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

struct ActivityState {
    queue: VecDeque<Value>,
    dropped_since_drain: usize,
}

/// Bounded FIFO for activity events (Python `ActivityQueue`, cap 500).
pub struct ActivityQueue {
    state: Mutex<ActivityState>,
    capacity: usize,
}

impl ActivityQueue {
    /// Queue holding at most `capacity` events (oldest dropped beyond it).
    pub fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(ActivityState {
                queue: VecDeque::new(),
                dropped_since_drain: 0,
            }),
            capacity: capacity.max(1),
        }
    }

    fn push_inner(&self, event: Value) {
        let mut state = self.state.lock().expect("lock");
        state.queue.push_back(event);
        while state.queue.len() > self.capacity {
            state.queue.pop_front();
            state.dropped_since_drain += 1;
        }
    }

    /// Push one activity event (legacy unvalidated FIFO seam).
    pub fn push(&self, event: Value) {
        self.push_inner(event);
    }

    /// Validate against `raft-activity.v1` and enqueue, capping
    /// `toolInput`/`toolOutput` at [`ACTIVITY_CONTENT_CAP`] characters.
    pub fn push_validated(&self, event: &Value) -> Result<(), &'static str> {
        let validated = validate_activity_event(event)?;
        self.push_inner(validated);
        Ok(())
    }

    /// Drain up to `max_events` (clamped to `1..=500`) oldest events and
    /// return them alongside the number of oldest events dropped since the
    /// previous drain.
    pub fn drain_with_dropped(&self, max_events: usize) -> (Vec<Value>, usize) {
        let limit = max_events.clamp(1, DEFAULT_ACTIVITY_QUEUE_CAP);
        let mut state = self.state.lock().expect("lock");
        let count = limit.min(state.queue.len());
        let events = (0..count).filter_map(|_| state.queue.pop_front()).collect();
        let dropped = state.dropped_since_drain;
        state.dropped_since_drain = 0;
        (events, dropped)
    }

    /// Drain up to `max_events` (clamped to `1..=500`) oldest events.
    pub fn drain(&self, max_events: usize) -> Vec<Value> {
        self.drain_with_dropped(max_events).0
    }

    /// Drain up to `max_events` (clamped to `1..=500`) oldest events and
    /// return the `raft-activity-drain.v1` JSON payload.
    pub fn drain_payload(&self, max_events: usize) -> Value {
        let (events, dropped) = self.drain_with_dropped(max_events);
        json!({
            "schema": ACTIVITY_DRAIN_SCHEMA,
            "events": events,
            "dropped": dropped,
        })
    }

    /// Number of oldest events dropped since the last drain.
    pub fn dropped(&self) -> usize {
        self.state.lock().expect("lock").dropped_since_drain
    }

    /// Number of queued events.
    pub fn len(&self) -> usize {
        self.state.lock().expect("lock").queue.len()
    }

    /// Whether the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for ActivityQueue {
    fn default() -> Self {
        Self::new(DEFAULT_ACTIVITY_QUEUE_CAP)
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
    intake: WebhookIntake,
    activity: Arc<ActivityQueue>,
    closed: AtomicBool,
}

impl RaftAdapter {
    /// Adapter with the given config.
    pub fn new(config: RaftConfig) -> Self {
        Self {
            config,
            inbox: Arc::new(Inbox::default()),
            intake: WebhookIntake::new(WEBHOOK_INTAKE_CAPACITY),
            activity: Arc::new(ActivityQueue::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Resolved runtime session id used as the wake chat id.
    pub fn runtime_session(&self) -> String {
        self.config.runtime_session()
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

    /// Validate a raw wake body, enqueue a trusted [`WAKE_PROMPT`] event on
    /// the acknowledged [`WebhookIntake`], and wait until the supervisor
    /// settles it before returning `Ok`.
    pub async fn submit_wake_body(&self, raw_body: &[u8]) -> Result<Event, RaftWakeError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(RaftWakeError::NotReady(IntakeError::Closed));
        }
        let payload = if raw_body.is_empty()
            || std::str::from_utf8(raw_body).is_ok_and(|s| s.trim().is_empty())
        {
            Value::Object(Map::new())
        } else {
            serde_json::from_slice::<Value>(raw_body).map_err(|_| RaftWakeError::InvalidJson)?
        };
        if !payload.is_object() {
            return Err(RaftWakeError::InvalidPayload);
        }
        if content_field_present(&payload).is_some() {
            return Err(RaftWakeError::ContentNotAllowed);
        }
        let event_id =
            extract_explicit_delivery_id(&payload).unwrap_or_else(|| stable_event_id(raw_body, 0));
        let chat_id = self.config.runtime_session();
        let msg = InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: chat_id.clone(),
            user_id: BRIDGE_USER_ID.to_owned(),
            text: WAKE_PROMPT.to_owned(),
            message_id: Some(event_id.clone()),
            timestamp: now_unix_secs(),
        };
        let event = Event {
            msg,
            route: Route {
                chat: chat_id,
                kind: Kind::Dm,
                thread: None,
                scope: None,
            },
            event_id,
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        };
        self.intake
            .submit(vec![event.clone()])
            .await
            .map_err(RaftWakeError::NotReady)?;
        Ok(event)
    }

    /// Push one activity event onto the bounded queue (legacy unvalidated seam).
    pub fn report_activity(&self, event: Value) {
        self.activity.push(event);
    }

    /// Validate and enqueue one `raft-activity.v1` event.
    pub fn submit_activity(&self, event: &Value) -> Result<(), &'static str> {
        self.activity.push_validated(event)
    }

    /// Parse, validate, and enqueue one raw `raft-activity.v1` JSON body.
    /// Never echoes or logs the submitted body.
    pub fn submit_activity_body(&self, raw_body: &[u8]) -> Result<(), RaftActivityError> {
        let value = serde_json::from_slice::<Value>(raw_body)
            .map_err(|_| RaftActivityError::InvalidJson)?;
        self.activity
            .push_validated(&value)
            .map_err(RaftActivityError::InvalidEvent)
    }

    /// Drain up to `max_events` (clamped to `1..=500`) activity events as a
    /// `raft-activity-drain.v1` payload.
    pub fn drain_activity(&self, max_events: usize) -> Value {
        self.activity.drain_payload(max_events)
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

    async fn next_event(&self) -> Option<Event> {
        self.intake.next().await
    }

    async fn settled(&self, event_id: &str, accepted: bool) {
        self.intake.settled(event_id, accepted);
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.closed.store(true, Ordering::Relaxed);
        self.intake.close();
        Ok(())
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.intake.close();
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
        assert_eq!(msg.user_id, "raft-bridge");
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
        // Null content fields are also rejected (case-insensitively and recursively).
        for payload in [
            json!({"message": null, "eventId": "e2"}),
            json!({"meta": [{"CoNtEnT": null}], "eventId": "e3"}),
            json!({"nested": {" Text ": "secret"}}),
        ] {
            let err = adapter.ingest_wake(&payload).expect_err("must reject");
            assert!(
                matches!(err, AdapterError::Malformed { .. }),
                "payload {payload}: {err}"
            );
            assert!(err.to_string().contains("content_not_allowed"));
        }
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

    #[test]
    fn content_field_present_recurses_case_insensitively_including_null() {
        assert_eq!(content_field_present(&json!({"eventId": "e1"})), None);
        assert_eq!(
            content_field_present(&json!({"meta": [{"CoNtEnT": null}]})),
            Some("content")
        );
        assert_eq!(
            content_field_present(&json!([{"a": {"MESSAGES": []}}])),
            Some("messages")
        );
        assert_eq!(
            content_field_present(&json!({"outer": {"  Preview ": null}})),
            Some("preview")
        );
    }

    #[tokio::test]
    async fn submit_wake_body_settles_through_intake() {
        let adapter = Arc::new(RaftAdapter::new(cfg()));
        // Invalid JSON, non-object, and forbidden content fail before queueing.
        assert_eq!(
            adapter.submit_wake_body(b"{bad").await.expect_err("json"),
            RaftWakeError::InvalidJson
        );
        assert_eq!(
            adapter
                .submit_wake_body(b"[1,2]")
                .await
                .expect_err("non-object"),
            RaftWakeError::InvalidPayload
        );
        assert_eq!(
            adapter
                .submit_wake_body(br#"{"meta":[{"CoNtEnT":null}]}"#)
                .await
                .expect_err("content"),
            RaftWakeError::ContentNotAllowed
        );

        let reader = Arc::clone(&adapter);
        let consumer = tokio::spawn(async move {
            let event = reader.next_event().await.expect("event queued");
            reader.settled(&event.event_id, true).await;
            event
        });
        let submitted = adapter
            .submit_wake_body(br#"{"eventId":"wake-7"}"#)
            .await
            .expect("settled ok");
        let received = consumer.await.expect("consumer joins");
        assert_eq!(submitted.event_id, "wake-7");
        assert_eq!(received.event_id, "wake-7");
        assert_eq!(received.msg.user_id, "raft-bridge");
        assert_eq!(received.msg.chat_id, "session-1");
        assert_eq!(received.route.kind, Kind::Dm);
        assert_eq!(received.msg.text, WAKE_PROMPT);

        // Empty body synthesizes a stable hash id (identical across retries).
        let reader = Arc::clone(&adapter);
        let consumer = tokio::spawn(async move {
            let ev1 = reader.next_event().await.expect("empty 1");
            reader.settled(&ev1.event_id, true).await;
            let ev2 = reader.next_event().await.expect("empty 2");
            reader.settled(&ev2.event_id, true).await;
            (ev1.event_id, ev2.event_id)
        });
        let e1 = adapter.submit_wake_body(b"").await.expect("empty 1 ok");
        let e2 = adapter.submit_wake_body(b"").await.expect("empty 2 ok");
        let (r1, r2) = consumer.await.expect("empty consumer joins");
        assert_eq!(e1.event_id, r1);
        assert_eq!(e2.event_id, r2);
        assert_eq!(e1.event_id, e2.event_id);
        assert_eq!(e1.event_id.len(), 64);

        // Quiesce refuses new wake bodies with NotReady(Closed).
        adapter.quiesce().await.expect("quiesce ok");
        assert_eq!(
            adapter
                .submit_wake_body(br#"{"eventId":"late"}"#)
                .await
                .expect_err("closed"),
            RaftWakeError::NotReady(IntakeError::Closed)
        );
    }

    #[test]
    fn activity_validation_truncation_and_dropped_counter() {
        let valid = json!({
            "schema": ACTIVITY_EVENT_SCHEMA,
            "eventId": "evt-1",
            "sessionId": "sess-1",
            "hookEventName": "PostToolUse",
            "status": "ok",
            "occurredAt": "2026-12-26T12:00:00Z",
            "toolName": "terminal",
            "durationMs": 42.9,
            "toolInput": "a".repeat(ACTIVITY_CONTENT_CAP + 25),
            "toolOutput": "ok"
        });
        let normalized = validate_activity_event(&valid).expect("valid");
        assert_eq!(normalized["durationMs"], json!(42));
        assert_eq!(
            normalized["toolInput"].as_str().expect("str").len(),
            ACTIVITY_CONTENT_CAP
        );
        assert_eq!(normalized["toolInputTruncated"], json!(true));
        assert_eq!(normalized["truncated"], json!(true));
        assert!(normalized.get("toolOutputTruncated").is_none());

        // Reject bad schema, unknown field, unsafe scalar, bad status, bool duration.
        assert!(validate_activity_event(&json!({"schema": "wrong"})).is_err());
        let mut unknown = valid.clone();
        unknown["extra"] = json!("nope");
        assert!(validate_activity_event(&unknown).is_err());
        let mut bad_scalar = valid.clone();
        bad_scalar["eventId"] = json!("bad;id");
        assert!(validate_activity_event(&bad_scalar).is_err());
        let mut bad_status = valid.clone();
        bad_status["status"] = json!("pending");
        assert!(validate_activity_event(&bad_status).is_err());
        let mut bool_dur = valid.clone();
        bool_dur["durationMs"] = json!(true);
        assert!(validate_activity_event(&bool_dur).is_err());

        // Dropped counter tracks evicted oldest entries since last drain.
        let q = ActivityQueue::new(2);
        for i in 0..4 {
            let mut ev = valid.clone();
            ev["eventId"] = json!(format!("evt-{i}"));
            ev["toolInput"] = json!("short");
            q.push_validated(&ev).expect("push ok");
        }
        assert_eq!(q.dropped(), 2);
        let payload = q.drain_payload(0); // clamped to 1
        assert_eq!(payload["schema"], json!(ACTIVITY_DRAIN_SCHEMA));
        assert_eq!(payload["dropped"], json!(2));
        assert_eq!(payload["events"].as_array().expect("arr").len(), 1);
        assert_eq!(payload["events"][0]["eventId"], json!("evt-2"));

        let second = q.drain_payload(9999); // clamped to 500
        assert_eq!(second["dropped"], json!(0));
        assert_eq!(second["events"].as_array().expect("arr").len(), 1);
        assert_eq!(second["events"][0]["eventId"], json!("evt-3"));
    }
}
