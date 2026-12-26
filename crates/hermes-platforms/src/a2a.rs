//! A2A (agent-to-agent) adapter: protocol builders + in-process
//! task/reply plumbing.
//!
//! Mirrors the Python `protocol.py` wire shapes: A2A v1.0
//! SCREAMING_SNAKE_CASE states (`TASK_STATE_COMPLETED`, …), roles
//! (`ROLE_USER`/`ROLE_AGENT`), member-presence-discriminated Parts
//! (`text`/`url`/`file`/`raw`/`data` with `mediaType`), JSON-RPC
//! result/error envelopes, and the `message/send` task/message oneof.
//! The Python adapter is primarily an HTTP *server* (Agent Card +
//! JSON-RPC + SSE on the reserved A2A port env); that server surface
//! is not ported in this crate (see unresolved). What is ported: the
//! F3a adapter over an in-process registry — inbound `message/send`
//! params normalise through [`extract_text`], outbound `send`
//! fulfils the oldest pending reply for a context.

pub mod peer;

use crate::common::{Inbox, json_str, malformed, now_iso8601, now_unix_secs};
use hermes_gateway::messaging::{Event, Kind, Limits};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "a2a";

/// A2A protocol version (Python `PROTOCOL_VERSION`).
pub const PROTOCOL_VERSION: &str = "1.0";

/// Task lifecycle states.
pub const STATE_SUBMITTED: &str = "TASK_STATE_SUBMITTED";
/// Working state.
pub const STATE_WORKING: &str = "TASK_STATE_WORKING";
/// Input-required state.
pub const STATE_INPUT_REQUIRED: &str = "TASK_STATE_INPUT_REQUIRED";
/// Completed state.
pub const STATE_COMPLETED: &str = "TASK_STATE_COMPLETED";
/// Failed state.
pub const STATE_FAILED: &str = "TASK_STATE_FAILED";
/// Canceled state.
pub const STATE_CANCELED: &str = "TASK_STATE_CANCELED";
/// Rejected state.
pub const STATE_REJECTED: &str = "TASK_STATE_REJECTED";

/// Message roles.
pub const ROLE_USER: &str = "ROLE_USER";
/// Agent role.
pub const ROLE_AGENT: &str = "ROLE_AGENT";

/// JSON-RPC / A2A error codes (Python `protocol.py`).
pub const ERR_PARSE: i64 = -32700;
/// Invalid params.
pub const ERR_INVALID_PARAMS: i64 = -32602;
/// Method not found.
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
/// Task not found (A2A spec).
pub const ERR_TASK_NOT_FOUND: i64 = -32001;
/// Task not cancelable (A2A spec).
pub const ERR_TASK_NOT_CANCELABLE: i64 = -32002;
/// Unauthorized (implementation-defined range).
pub const ERR_UNAUTHORIZED: i64 = -32050;

/// ISO-8601 UTC now with millisecond precision and `Z` suffix
/// (Python `now_iso`). Delegates to the shared civil-date formatter.
pub fn now_iso() -> String {
    now_iso8601()
}

/// Fresh task id (`task-{16hex}` like Python `new_task_id`).
pub fn new_task_id() -> String {
    format!("task-{}", crate::common::pseudo_hex16())
}

/// Fresh context id (`ctx-{16hex}` like Python `new_context_id`).
pub fn new_context_id() -> String {
    format!("ctx-{}", crate::common::pseudo_hex16())
}

/// Context id derived from a peer scope + message id (Python
/// `message_context_id`): `ctx-` + first 16 hex of
/// `sha256("{scope}\0{message_id}")`, so a peer retrying a send
/// without a contextId reopens the same context.
pub fn message_context_id(scope: &str, message_id: &str) -> String {
    use sha2::Digest as _;
    let material = format!("{scope}\0{message_id}");
    let digest = sha2::Sha256::digest(material.as_bytes());
    format!("ctx-{}", hex_first16(&digest))
}

fn hex_first16(digest: &[u8]) -> String {
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// One text Part (v1.0 member-presence discrimination, no `kind`).
pub fn text_part(text: &str) -> Value {
    json!({ "text": text, "mediaType": "text/plain" })
}

/// One A2A Message with a single text Part (Python `text_message`).
pub fn text_message(role: &str, text: &str, context_id: &str) -> Value {
    let mut msg = json!({
        "role": role,
        "parts": [text_part(text)],
        "messageId": format!("{}{}", crate::common::pseudo_hex16(), crate::common::pseudo_hex16()),
    });
    if !context_id.is_empty() {
        msg["contextId"] = json!(context_id);
    }
    msg
}

/// Build a v1.0 Task (Python `build_task`): `createdAt` is deliberately
/// NOT serialized (strict ProtoJSON parsers reject unknown fields);
/// completed tasks with agent text also carry the artifact echo.
pub fn build_task(task_id: &str, context_id: &str, state: &str, agent_text: &str) -> Value {
    let mut status = json!({ "state": state, "timestamp": now_iso() });
    let mut task = json!({
        "id": task_id,
        "contextId": context_id,
        "status": status.clone(),
    });
    if !agent_text.is_empty() {
        status["message"] = text_message(ROLE_AGENT, agent_text, context_id);
        task["status"] = status;
        if state == STATE_COMPLETED {
            task["artifacts"] = json!([{
                "artifactId": crate::common::pseudo_hex12(),
                "parts": [text_part(agent_text)],
            }]);
        }
    }
    task
}

/// Build a v1.0 stream `statusUpdate` event (Python `status_update`).
pub fn status_update(task_id: &str, context_id: &str, state: &str, text: &str) -> Value {
    let mut status = json!({ "state": state, "timestamp": now_iso() });
    if !text.is_empty() {
        status["message"] = text_message(ROLE_AGENT, text, context_id);
    }
    json!({ "statusUpdate": { "taskId": task_id, "contextId": context_id, "status": status } })
}

/// JSON-RPC success envelope (Python `jsonrpc_result`).
pub fn jsonrpc_result(req_id: &Value, result: &Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": req_id, "result": result })
}

/// JSON-RPC error envelope (Python `jsonrpc_error`).
pub fn jsonrpc_error(req_id: &Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": req_id, "error": { "code": code, "message": message } })
}

/// Wrap a send response in the v1.0 oneof (Python
/// `send_message_response`): task-shaped payloads (with `status` and
/// `id`) become `{"task": …}`, everything else `{"message": …}`.
pub fn send_message_response(payload: &Value) -> Value {
    if payload.get("status").is_some() && payload.get("id").is_some() {
        json!({ "task": payload })
    } else {
        json!({ "message": payload })
    }
}

/// Unwrap a v1.0 send response (Python `unwrap_send_message_response`);
/// legacy bare payloads pass through.
pub fn unwrap_send_message_response(result: &Value) -> Value {
    if let Some(task) = result.get("task").filter(|v| v.is_object()) {
        return task.clone();
    }
    if let Some(message) = result.get("message").filter(|v| v.is_object()) {
        return message.clone();
    }
    result.clone()
}

fn file_note(filename: &str, body: &str, media_type: &str) -> String {
    let label = if filename.is_empty() {
        "[file]".to_owned()
    } else {
        format!("[file: {filename}]")
    };
    if media_type.is_empty() {
        format!("{label} {body}")
    } else {
        format!("{label} {body} ({media_type})")
    }
}

/// Concatenated text from an A2A Message / params / task payload
/// (Python `extract_text`): v1.0, v0.3 (`file.fileWithUri`) and raw
/// base64 file parts all render; data parts render their JSON.
pub fn extract_text(message_or_params: &Value) -> String {
    let msg_owned;
    let msg: &Value = match message_or_params.get("message") {
        Some(m) if m.is_object() => m,
        _ => {
            msg_owned = message_or_params.clone();
            &msg_owned
        }
    };
    let parts = msg.get("parts").and_then(Value::as_array);
    let Some(parts) = parts else {
        // Task-shaped payload: status.message carries the text.
        if let Some(inner) = msg
            .get("status")
            .and_then(|s| s.get("message"))
            .filter(|v| v.is_object())
        {
            return extract_text(inner);
        }
        return String::new();
    };
    let mut chunks: Vec<String> = Vec::new();
    for part in parts {
        if !part.is_object() {
            continue;
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            chunks.push(text.to_owned());
        } else if let Some(url) = part
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            let filename = part
                .get("filename")
                .or_else(|| part.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let mtype = part
                .get("mediaType")
                .or_else(|| part.get("mimeType"))
                .and_then(Value::as_str)
                .unwrap_or("");
            chunks.push(file_note(filename, url, mtype));
        } else if let Some(file) = part.get("file").filter(|v| v.is_object()) {
            if let Some(uri) = file.get("fileWithUri").and_then(Value::as_str) {
                chunks.push(file_note(
                    file.get("name").and_then(Value::as_str).unwrap_or(""),
                    uri,
                    file.get("mimeType").and_then(Value::as_str).unwrap_or(""),
                ));
            }
        } else if let Some(raw) = part.get("raw").and_then(Value::as_str) {
            chunks.push(file_note(
                part.get("filename").and_then(Value::as_str).unwrap_or(""),
                &format!("{} bytes base64-encoded", raw.len()),
                part.get("mediaType").and_then(Value::as_str).unwrap_or(""),
            ));
        } else if part.get("data").is_some_and(|d| !d.is_null()) {
            let data = part.get("data").expect("checked");
            let rendered = serde_json::to_string(data).unwrap_or_else(|_| data.to_string());
            let mtype = part
                .get("mediaType")
                .and_then(Value::as_str)
                .unwrap_or("application/json");
            chunks.push(format!("[data ({mtype})]\n{rendered}"));
        }
    }
    chunks.join("\n").trim().to_owned()
}

/// v1.0 messageId lives inside the Message; tolerate absence.
pub fn extract_message_id(params: &Value) -> String {
    params
        .get("message")
        .and_then(|m| m.get("messageId"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

/// v1.0 contextId lives inside the Message; tolerate legacy top-level.
pub fn extract_context_id(params: &Value) -> String {
    let inner = params
        .get("message")
        .and_then(|m| m.get("contextId"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if !inner.is_empty() {
        return inner.to_owned();
    }
    json_str(params, "contextId").to_owned()
}

/// Options for [`build_agent_card`] (Python kwargs grouped).
#[derive(Debug, Clone, Default)]
pub struct AgentCardOptions<'a> {
    /// Agent display name.
    pub name: &'a str,
    /// Canonical interface URL.
    pub url: &'a str,
    /// Human description (may be empty).
    pub description: &'a str,
    /// Skill descriptors.
    pub skills: &'a [Value],
    /// Advertise streaming support.
    pub streaming: bool,
    /// Advertise push-notification support.
    pub push_notifications: bool,
    /// Require bearer auth (adds securitySchemes/security).
    pub auth_required: bool,
    /// Multi-tenancy routing key echoed in the interface, when set.
    pub tenant: &'a str,
}

/// Build the v1.0 Agent Card (Python `build_agent_card` subset):
/// canonical `supportedInterfaces` interface plus the legacy `url`
/// convenience field; bearer security scheme only when auth required.
pub fn build_agent_card(opts: &AgentCardOptions<'_>) -> Value {
    let mut iface = json!({
        "url": opts.url,
        "protocolBinding": "JSONRPC",
        "protocolVersion": PROTOCOL_VERSION,
    });
    if !opts.tenant.is_empty() {
        iface["tenant"] = json!(opts.tenant);
    }
    let mut card = json!({
        "name": opts.name,
        "description": opts.description,
        "url": opts.url,
        "version": "1.0.0",
        "provider": { "organization": "Hermes Agent", "url": opts.url },
        "supportedInterfaces": [iface],
        "capabilities": {
            "streaming": opts.streaming,
            "pushNotifications": opts.push_notifications,
            "stateTransitionHistory": false,
            "extendedAgentCard": false,
        },
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": opts.skills,
    });
    if opts.auth_required {
        card["securitySchemes"] = json!({ "bearer": { "type": "http", "scheme": "bearer" } });
        card["security"] = json!([{ "bearer": [] }]);
    }
    card
}

/// Default agent display name advertised in A2A Agent Cards.
pub const DEFAULT_AGENT_NAME: &str = "Hermes Agent";
/// Default agent description advertised in A2A Agent Cards.
pub const DEFAULT_AGENT_DESCRIPTION: &str =
    "Hermes Agent — a general-purpose agent reachable over A2A.";

/// A2A adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct A2aConfig {
    /// Agent display name for cards.
    pub agent_name: Option<String>,
    /// Public base URL for cards.
    pub base_url: Option<String>,
    /// Human description for cards.
    pub agent_description: Option<String>,
}

impl A2aConfig {
    /// Resolve from explicit values and environment variables. The
    /// reserved A2A listen port is *env-only* for the future HTTP
    /// server wiring (`PORT_A2A`); this in-process adapter never binds.
    pub fn from_env() -> Self {
        Self {
            agent_name: Some(crate::common::resolve_setting(
                None,
                "A2A_AGENT_NAME",
                DEFAULT_AGENT_NAME,
            )),
            base_url: Some(crate::common::resolve_setting(None, "A2A_PUBLIC_URL", "")),
            agent_description: Some(crate::common::resolve_setting(
                None,
                "A2A_AGENT_DESCRIPTION",
                DEFAULT_AGENT_DESCRIPTION,
            )),
        }
    }
}

/// Pending reply waiters keyed by context (bounded FIFO per context).
struct PendingReplies {
    by_context: HashMap<String, VecDeque<String>>,
    capacity_per_context: usize,
}

impl PendingReplies {
    fn new() -> Self {
        Self {
            by_context: HashMap::new(),
            capacity_per_context: 64,
        }
    }

    fn push(&mut self, context_id: &str, text: String) {
        let queue = self.by_context.entry(context_id.to_owned()).or_default();
        while queue.len() >= self.capacity_per_context {
            queue.pop_front();
        }
        queue.push_back(text);
    }

    fn take_oldest(&mut self, context_id: &str) -> Option<String> {
        let queue = self.by_context.get_mut(context_id)?;
        let item = queue.pop_front();
        if queue.is_empty() {
            self.by_context.remove(context_id);
        }
        item
    }

    fn peek_oldest(&self, context_id: &str) -> Option<String> {
        self.by_context
            .get(context_id)
            .and_then(|q| q.front().cloned())
    }

    fn pending_count(&self, context_id: &str) -> usize {
        self.by_context.get(context_id).map_or(0, VecDeque::len)
    }
}

/// A2A adapter implementing the frozen F3a contract in-process:
/// `chat_id` is the A2A context id. Inbound `message/send` params are
/// ingested via [`A2aAdapter::ingest_message_send`]; outbound `send`
/// records a reply for the oldest pending waiter of that context
/// (mirroring the Python notify-final-reply fulfilment, minus the
/// HTTP task futures — see unresolved).
pub struct A2aAdapter {
    config: A2aConfig,
    inbox: Arc<Inbox>,
    pending: Mutex<PendingReplies>,
    peer_state: Arc<peer::PeerState>,
    closed: AtomicBool,
}

impl A2aAdapter {
    /// Adapter with the given config.
    pub fn new(config: A2aConfig) -> Self {
        Self {
            config,
            inbox: Arc::new(Inbox::default()),
            pending: Mutex::new(PendingReplies::new()),
            peer_state: Arc::new(peer::PeerState::new()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Agent card for this adapter's configured name/URL.
    pub fn agent_card(&self) -> Value {
        let name = self
            .config
            .agent_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_AGENT_NAME);
        let url = self.config.base_url.as_deref().unwrap_or("");
        let description = self.config.agent_description.as_deref().unwrap_or("");
        build_agent_card(&AgentCardOptions {
            name,
            url,
            description,
            streaming: false,
            push_notifications: false,
            ..Default::default()
        })
    }

    /// Authenticated unary Agent Card advertising bearer authentication,
    /// empty default skills, and no streaming or push notifications.
    pub fn authenticated_agent_card(&self, url: &str, description: &str) -> Value {
        let name = self
            .config
            .agent_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_AGENT_NAME);
        build_agent_card(&AgentCardOptions {
            name,
            url,
            description,
            skills: &[],
            streaming: false,
            push_notifications: false,
            auth_required: true,
            tenant: "",
        })
    }

    /// Normalise one JSON-RPC `message/send` params object and queue it.
    /// `Err(Malformed)` when neither text nor a context can be found.
    pub fn ingest_message_send(&self, params: &Value) -> Result<InboundMessage, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "a2a adapter shut down".to_owned(),
            ));
        }
        if !params.is_object() {
            return Err(malformed(PLATFORM, "message/send params is not an object"));
        }
        let text = extract_text(params);
        let mut context_id = extract_context_id(params);
        let message_id = extract_message_id(params);
        if context_id.is_empty() {
            // Python derives the context from the message id for retries.
            if message_id.is_empty() {
                return Err(malformed(
                    PLATFORM,
                    "message/send params missing contextId and messageId",
                ));
            }
            let scope = self
                .config
                .agent_name
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("");
            context_id = message_context_id(scope, &message_id);
        }
        if text.is_empty() {
            return Err(malformed(
                PLATFORM,
                "message/send params carry no text parts",
            ));
        }
        let msg = InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: context_id,
            user_id: ROLE_USER.to_owned(),
            text,
            message_id: if message_id.is_empty() {
                None
            } else {
                Some(message_id)
            },
            timestamp: now_unix_secs(),
        };
        self.inbox.push(msg.clone());
        Ok(msg)
    }

    /// Take the oldest pending reply text for `context_id`, if any.
    pub fn take_reply(&self, context_id: &str) -> Option<String> {
        self.pending.lock().expect("lock").take_oldest(context_id)
    }

    /// Peek at the oldest pending reply without consuming it.
    pub fn pending_reply(&self, context_id: &str) -> Option<String> {
        self.pending.lock().expect("lock").peek_oldest(context_id)
    }

    /// Number of pending replies for `context_id`.
    pub fn pending_reply_count(&self, context_id: &str) -> usize {
        self.pending.lock().expect("lock").pending_count(context_id)
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for A2aAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "a2a adapter shut down".to_owned(),
            ));
        }
        if peer::is_managed_chat(&msg.chat_id) {
            let reply_to = msg
                .reply_to
                .as_deref()
                .filter(|s| !s.is_empty())
                .ok_or_else(peer::stale_error)?;
            if msg.text.len() > peer::MAX_REPLY_TEXT_BYTES {
                self.peer_state
                    .fail_active(&msg.chat_id, reply_to, peer::OVERSIZE_TEXT);
                return Err(peer::oversize_error());
            }
            return match self
                .peer_state
                .complete(&msg.chat_id, reply_to, msg.text.clone())
            {
                peer::CompleteKind::Completed => Ok(crate::common::now_millis_string()),
                peer::CompleteKind::Already | peer::CompleteKind::Missing => {
                    Err(peer::stale_error())
                }
            };
        }
        // Python records the reply against the context's oldest waiter
        // and always reports success with an ms-timestamp message id.
        self.pending
            .lock()
            .expect("lock")
            .push(&msg.chat_id, msg.text.clone());
        Ok(crate::common::now_millis_string())
    }

    fn limits(&self) -> Limits {
        Limits {
            text: peer::MAX_REPLY_TEXT_BYTES,
            caption: 0,
            utf16: false,
            max_parts: Some(1),
        }
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn next_event(&self) -> Option<Event> {
        while let Some(msg) = self.inbox.next().await {
            if !msg.timestamp.is_finite() {
                continue;
            }
            let mut event = Event::legacy(msg);
            event.route.kind = Kind::Dm;
            return Some(event);
        }
        None
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.peer_state.close_all();
        self.inbox.close();
        Ok(())
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.peer_state.close_all();
        self.inbox.close();
        self.inbox.clear();
        self.pending.lock().expect("lock").by_context.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outbound(context: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: context.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    fn send_params(text: &str) -> Value {
        json!({
            "message": {
                "role": ROLE_USER,
                "messageId": "msg-1",
                "contextId": "ctx-1",
                "parts": [{ "text": text, "mediaType": "text/plain" }]
            }
        })
    }

    #[tokio::test]
    async fn ingest_message_send_normalises_and_queues() {
        let adapter = A2aAdapter::new(A2aConfig::default());
        let msg = adapter
            .ingest_message_send(&send_params("hello agent"))
            .expect("ok");
        assert_eq!(msg.platform, "a2a");
        assert_eq!(msg.chat_id, "ctx-1");
        assert_eq!(msg.user_id, ROLE_USER);
        assert_eq!(msg.text, "hello agent");
        assert_eq!(msg.message_id.as_deref(), Some("msg-1"));
        assert_eq!(
            adapter.next_inbound().await.expect("queued").text,
            "hello agent"
        );
        assert!(adapter.next_inbound().await.is_none());
    }

    #[tokio::test]
    async fn legacy_top_level_context_and_derived_context() {
        let adapter = A2aAdapter::new(A2aConfig::default());
        // Legacy params.contextId.
        let legacy = json!({
            "contextId": "ctx-legacy",
            "message": {"messageId": "m2", "parts": [{"text": "legacy"}]}
        });
        let msg = adapter.ingest_message_send(&legacy).expect("ok");
        assert_eq!(msg.chat_id, "ctx-legacy");
        // No contextId anywhere: derived via message_context_id with the
        // (unset) agent-name scope "" -> sha256("\0m3")[:16] (Python vector).
        let derived = json!({"message": {"messageId": "m3", "parts": [{"text": "derived"}]}});
        let msg = adapter.ingest_message_send(&derived).expect("ok");
        assert_eq!(msg.chat_id, "ctx-17fc0fdef52ef739");
        assert_eq!(message_context_id("a2a", "m3"), "ctx-154110a3af30669a");
    }

    #[tokio::test]
    async fn send_records_replies_oldest_first() {
        let adapter = A2aAdapter::new(A2aConfig::default());
        let r1 = adapter
            .send(&outbound("ctx-1", "first reply"))
            .await
            .expect("ok");
        let r2 = adapter
            .send(&outbound("ctx-1", "second reply"))
            .await
            .expect("ok");
        assert!(
            !r1.is_empty() && !r2.is_empty(),
            "receipts are ms timestamps like Python"
        );
        adapter
            .send(&outbound("ctx-2", "other context"))
            .await
            .expect("ok");
        assert_eq!(adapter.pending_reply_count("ctx-1"), 2);
        assert_eq!(
            adapter.pending_reply("ctx-1").as_deref(),
            Some("first reply")
        );
        assert_eq!(adapter.take_reply("ctx-1").as_deref(), Some("first reply"));
        assert_eq!(adapter.take_reply("ctx-1").as_deref(), Some("second reply"));
        assert_eq!(adapter.take_reply("ctx-1"), None);
        assert_eq!(
            adapter.take_reply("ctx-2").as_deref(),
            Some("other context")
        );
    }

    #[tokio::test]
    async fn malformed_message_send_never_panics() {
        let adapter = A2aAdapter::new(A2aConfig::default());
        // No context and no message id.
        let bare = json!({"message": {"parts": [{"text": "x"}]}});
        assert!(matches!(
            adapter.ingest_message_send(&bare),
            Err(AdapterError::Malformed { .. })
        ));
        // Context but no text parts.
        let empty_text = json!({"message": {"contextId": "c1", "messageId": "m", "parts": []}});
        assert!(matches!(
            adapter.ingest_message_send(&empty_text),
            Err(AdapterError::Malformed { .. })
        ));
        // Non-object params and alien shapes.
        assert!(matches!(
            adapter.ingest_message_send(&json!("junk")),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            adapter.ingest_message_send(&Value::Null),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            adapter.ingest_message_send(&json!({})),
            Err(AdapterError::Malformed { .. })
        ));
        // Nothing queued from malformed ingests.
        assert!(adapter.next_inbound().await.is_none());
    }

    #[test]
    fn extract_text_part_variants() {
        // v1.0 text + url file parts join with newline.
        let msg = json!({"parts": [
            {"text": "see attached"},
            {"url": "https://x.test/f.pdf", "filename": "f.pdf", "mediaType": "application/pdf"},
        ]});
        assert_eq!(
            extract_text(&msg),
            "see attached\n[file: f.pdf] https://x.test/f.pdf (application/pdf)"
        );
        // v0.3 file.fileWithUri.
        let v03 = json!({"parts": [{"file": {"fileWithUri": "https://x.test/a.txt", "name": "a.txt", "mimeType": "text/plain"}}]});
        assert_eq!(
            extract_text(&v03),
            "[file: a.txt] https://x.test/a.txt (text/plain)"
        );
        // Raw base64 noted, not decoded (Python parity).
        let raw = json!({"parts": [{"raw": "aGVsbG8=", "filename": "blob.bin", "mediaType": "application/octet-stream"}]});
        assert_eq!(
            extract_text(&raw),
            "[file: blob.bin] 8 bytes base64-encoded (application/octet-stream)"
        );
        // Data part renders JSON.
        let data = json!({"parts": [{"data": {"k": 1}}]});
        assert_eq!(extract_text(&data), "[data (application/json)]\n{\"k\":1}");
        // Non-object parts are skipped; task status.message unwraps.
        let mixed = json!({"parts": ["junk", 42, {"text": "kept"}]});
        assert_eq!(extract_text(&mixed), "kept");
        let task = json!({"status": {"message": {"parts": [{"text": "task text"}]}}});
        assert_eq!(extract_text(&task), "task text");
        // Params wrapper unwraps .message.
        assert_eq!(extract_text(&send_params("wrapped")), "wrapped");
    }

    #[test]
    fn protocol_builders_match_python_shapes() {
        assert_eq!(
            text_part("hi"),
            json!({"text": "hi", "mediaType": "text/plain"})
        );
        let m = text_message(ROLE_AGENT, "answer", "ctx-9");
        assert_eq!(m["role"], ROLE_AGENT);
        assert_eq!(m["contextId"], "ctx-9");
        assert!(m["messageId"].as_str().is_some_and(|s| !s.is_empty()));
        let m2 = text_message(ROLE_USER, "q", "");
        assert!(
            m2.get("contextId").is_none(),
            "empty context omitted like Python"
        );

        let task = build_task("task-1", "ctx-1", STATE_COMPLETED, "done text");
        assert_eq!(task["id"], "task-1");
        assert_eq!(task["status"]["state"], STATE_COMPLETED);
        assert!(
            task["status"]["timestamp"]
                .as_str()
                .is_some_and(|s| s.ends_with('Z'))
        );
        assert_eq!(task["artifacts"][0]["parts"][0]["text"], "done text");
        let empty_task = build_task("task-2", "ctx-1", STATE_WORKING, "");
        assert!(empty_task.get("artifacts").is_none());
        assert!(empty_task["status"].get("message").is_none());

        let upd = status_update("task-1", "ctx-1", STATE_WORKING, "thinking");
        assert_eq!(upd["statusUpdate"]["status"]["state"], STATE_WORKING);
        assert_eq!(
            upd["statusUpdate"]["status"]["message"]["parts"][0]["text"],
            "thinking"
        );

        assert_eq!(
            jsonrpc_result(&json!("req-1"), &json!({"ok": true})),
            json!({"jsonrpc": "2.0", "id": "req-1", "result": {"ok": true}})
        );
        assert_eq!(
            jsonrpc_error(&Value::Null, ERR_METHOD_NOT_FOUND, "nope"),
            json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32601, "message": "nope"}})
        );

        assert_eq!(
            send_message_response(&json!({"id": "t1", "status": {}})),
            json!({"task": {"id": "t1", "status": {}}})
        );
        assert_eq!(
            send_message_response(&json!({"role": "ROLE_AGENT"})),
            json!({"message": {"role": "ROLE_AGENT"}})
        );
        assert_eq!(
            unwrap_send_message_response(&json!({"task": {"id": "t"}})),
            json!({"id": "t"})
        );
        assert_eq!(
            unwrap_send_message_response(&json!({"message": {"role": "r"}})),
            json!({"role": "r"})
        );
        assert_eq!(
            unwrap_send_message_response(&json!({"bare": 1})),
            json!({"bare": 1})
        );

        assert!(new_task_id().starts_with("task-"));
        assert!(new_context_id().starts_with("ctx-"));
        assert!(now_iso().ends_with('Z'));
    }

    #[test]
    fn agent_card_shape() {
        let card = build_agent_card(&AgentCardOptions {
            name: "Hermes",
            url: "https://agent.example.test/",
            description: "desc",
            skills: &[json!({"id": "general"})],
            streaming: true,
            push_notifications: false,
            auth_required: true,
            tenant: "tenant-a",
        });
        assert_eq!(card["name"], "Hermes");
        assert_eq!(card["version"], "1.0.0");
        assert_eq!(card["supportedInterfaces"][0]["protocolBinding"], "JSONRPC");
        assert_eq!(card["supportedInterfaces"][0]["protocolVersion"], "1.0");
        assert_eq!(card["supportedInterfaces"][0]["tenant"], "tenant-a");
        assert_eq!(card["capabilities"]["streaming"], true);
        assert!(card.get("securitySchemes").is_some());
        let open = build_agent_card(&AgentCardOptions {
            name: "H",
            url: "https://a.test",
            ..Default::default()
        });
        assert!(open.get("securitySchemes").is_none());
        assert!(open["supportedInterfaces"][0].get("tenant").is_none());

        let adapter = A2aAdapter::new(A2aConfig {
            agent_name: Some("Hermes Peer".to_owned()),
            base_url: Some("https://a.test/webhooks/a2a/default".to_owned()),
            agent_description: Some("Unary peer".to_owned()),
        });
        let auth_card =
            adapter.authenticated_agent_card("https://a.test/webhooks/a2a/default", "Unary peer");
        assert_eq!(auth_card["name"], "Hermes Peer");
        assert_eq!(auth_card["description"], "Unary peer");
        assert_eq!(auth_card["url"], "https://a.test/webhooks/a2a/default");
        assert_eq!(auth_card["capabilities"]["streaming"], false);
        assert_eq!(auth_card["capabilities"]["pushNotifications"], false);
        assert_eq!(auth_card["skills"], json!([]));
        assert_eq!(auth_card["securitySchemes"]["bearer"]["scheme"], "bearer");
        assert_eq!(auth_card["security"], json!([{ "bearer": [] }]));
    }

    #[tokio::test]
    async fn shutdown_closes_adapter() {
        let adapter = A2aAdapter::new(A2aConfig::default());
        adapter.send(&outbound("c1", "r1")).await.expect("ok");
        adapter.shutdown().await;
        assert_eq!(adapter.pending_reply_count("c1"), 0);
        assert!(matches!(
            adapter.send(&outbound("c1", "late")).await,
            Err(AdapterError::Unavailable(_))
        ));
        assert!(matches!(
            adapter.ingest_message_send(&send_params("late")),
            Err(AdapterError::Unavailable(_))
        ));
    }
}
