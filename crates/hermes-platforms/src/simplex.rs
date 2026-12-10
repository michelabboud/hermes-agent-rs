//! SimpleX adapter (external simplex-chat daemon over WebSocket).
//!
//! The daemon stays external; this adapter keeps its command contract
//! byte-compatible with the Python adapter: text sends are fire-and-forget
//! `{"corrId":"hermes-…","cmd":"/_send @<id> json [{msgContent…}]"}`
//! payloads (groups addressed as `#<id>`), and inbound `newChatItems`
//! payloads are normalised from `chatInfo` + `chatItem.content`.
//!
//! The WebSocket transport itself sits behind [`SimplexTransport`].
//! The default implementation is honestly unconfigured (returns an
//! error) until a tungstenite-backed transport is wired by the daemon
//! (see unresolved) — tests inject [`FakeSimplexTransport`].

use crate::common::{
    Inbox, json_str, json_str_nonempty, malformed, now_millis_string, now_unix_secs,
};
use async_trait::async_trait;
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "simplex";

/// Correlation-id prefix marking requests we sent (Python `_CORR_PREFIX`).
pub const CORR_PREFIX: &str = "hermes-";

/// Message-content types carrying text (Python `_TEXT_BEARING_TYPES`).
pub const TEXT_BEARING_TYPES: &[&str] = &["text", "file", "image", "voice", "link", "video"];

/// Build the `/_send …` command string (Python `_send_cmd`): structured
/// `json` addressing — `@<chat>` for direct, `#<id>` for `group:<id>` —
/// with `json.dumps` escaping of the items payload.
pub fn send_cmd(chat_id: &str, items: &[Value]) -> String {
    let target = match chat_id.strip_prefix("group:") {
        Some(group_id) => format!("#{group_id}"),
        None => format!("@{chat_id}"),
    };
    let items_json = serde_json::to_string(&json!(items)).unwrap_or_else(|_| "[]".to_owned());
    format!("/_send {target} json {items_json}")
}

/// Build the text message item (Python `send` item shape).
pub fn text_item(text: &str) -> Value {
    json!({ "msgContent": { "type": "text", "text": text } })
}

/// Mint a correlation id in the Python shape `hermes-{counter}-{ms}`.
pub fn make_corr_id(counter: u64) -> String {
    format!("{CORR_PREFIX}{counter}-{}", now_millis_string())
}

/// WebSocket transport seam for the SimpleX daemon.
#[async_trait]
pub trait SimplexTransport: Send + Sync {
    /// Fire-and-forget: write one JSON payload, do not await a reply.
    async fn send_ws(&self, payload: &Value) -> Result<(), String>;
    /// Write one command payload and await its correlated response.
    async fn call(&self, payload: &Value) -> Result<Value, String>;
}

/// Default transport: the daemon WebSocket wiring is not part of this
/// crate yet, so every call fails loudly instead of pretending to send.
pub struct UnconfiguredSimplexTransport;

#[async_trait]
impl SimplexTransport for UnconfiguredSimplexTransport {
    async fn send_ws(&self, _payload: &Value) -> Result<(), String> {
        Err(
            "simplex daemon transport not wired (SIMPLEX_WS_URL); see hermes-platforms unresolved"
                .to_owned(),
        )
    }

    async fn call(&self, _payload: &Value) -> Result<Value, String> {
        Err(
            "simplex daemon transport not wired (SIMPLEX_WS_URL); see hermes-platforms unresolved"
                .to_owned(),
        )
    }
}

/// Test double recording payloads and answering canned responses.
pub struct FakeSimplexTransport {
    sent: Mutex<Vec<Value>>,
    calls: Mutex<Vec<Value>>,
    call_response: Value,
    fail: bool,
}

impl FakeSimplexTransport {
    /// Fake answering `call_response` to every command call.
    pub fn new(call_response: Value) -> Self {
        Self {
            sent: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
            call_response,
            fail: false,
        }
    }

    /// Fake failing every operation.
    pub fn failing() -> Self {
        Self {
            sent: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
            call_response: Value::Null,
            fail: true,
        }
    }

    /// Fire-and-forget payloads, in order.
    pub fn sent(&self) -> Vec<Value> {
        self.sent.lock().expect("lock").clone()
    }

    /// Command-call payloads, in order.
    pub fn calls(&self) -> Vec<Value> {
        self.calls.lock().expect("lock").clone()
    }
}

#[async_trait]
impl SimplexTransport for FakeSimplexTransport {
    async fn send_ws(&self, payload: &Value) -> Result<(), String> {
        if self.fail {
            return Err("fake simplex transport down".to_owned());
        }
        self.sent.lock().expect("lock").push(payload.clone());
        Ok(())
    }

    async fn call(&self, payload: &Value) -> Result<Value, String> {
        if self.fail {
            return Err("fake simplex transport down".to_owned());
        }
        self.calls.lock().expect("lock").push(payload.clone());
        Ok(self.call_response.clone())
    }
}

/// SimpleX adapter configuration (daemon URL is consumed by the real
/// WebSocket transport when wired; kept here so config shape matches
/// Python's env seeding).
#[derive(Debug, Clone, Default)]
pub struct SimplexConfig {
    /// Daemon WebSocket URL (`SIMPLEX_WS_URL`).
    pub ws_url: Option<String>,
    /// Group allowlist: empty = groups disabled, `"*"` = all (Python gate).
    pub group_allow_from: Vec<String>,
}

impl SimplexConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        let groups = crate::common::resolve_setting(None, "SIMPLEX_GROUP_ALLOWED", "");
        Self {
            ws_url: Some(crate::common::resolve_setting(None, "SIMPLEX_WS_URL", "")),
            group_allow_from: if groups.trim().is_empty() {
                Vec::new()
            } else {
                groups
                    .split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            },
        }
    }
}

/// String form of an id field: SimpleX ids arrive as strings or ints.
fn id_string(obj: &Value, key: &str) -> String {
    match obj.get(key) {
        Some(Value::String(s)) => s.trim().to_owned(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

/// Display name helper (Python `_display_name`):
/// `localDisplayName`, else nested profile `displayName`.
pub fn display_name(obj: &Value, profile_key: &str) -> String {
    if let Some(name) = json_str_nonempty(obj, "localDisplayName") {
        return name;
    }
    obj.get(profile_key)
        .and_then(|p| json_str_nonempty(p, "displayName"))
        .unwrap_or_default()
}

/// Normalise one inbound `newChatItems`-style chat item (Python
/// `_handle_chat_item` subset).
///
/// Returns `Ok(None)` for our own sends (`*Snd` directions), non-
/// `rcvMsgContent` items, empty text on non-media types, unknown chat
/// types, senderless items, and group items outside the allowlist;
/// `Err(Malformed)` only for non-object payloads. Media resolution
/// (file transfers) is not ported: media items dispatch with their
/// caption text (possibly empty).
pub fn parse_chat_item(
    chat_item: &Value,
    group_allow_from: &[String],
) -> Result<Option<InboundMessage>, AdapterError> {
    if !chat_item.is_object() {
        return Err(malformed(PLATFORM, "chat item is not an object"));
    }
    let chat_info = chat_item.get("chatInfo").cloned().unwrap_or(Value::Null);
    let item_data = chat_item.get("chatItem").cloned().unwrap_or(Value::Null);
    let chat_type = json_str(&chat_info, "type");
    let direction = item_data
        .get("chatDir")
        .and_then(|d| d.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if direction == "directSnd" || direction == "groupSnd" {
        return Ok(None);
    }
    let content = item_data.get("content").cloned().unwrap_or(Value::Null);
    if json_str(&content, "type") != "rcvMsgContent" {
        return Ok(None);
    }
    let msg_content = content.get("msgContent").cloned().unwrap_or(Value::Null);
    let msg_type = json_str(&msg_content, "type");
    let text = if TEXT_BEARING_TYPES.contains(&msg_type) {
        json_str(&msg_content, "text").to_owned()
    } else {
        String::new()
    };
    if text.is_empty() && !matches!(msg_type, "image" | "file" | "voice") {
        return Ok(None);
    }
    let (chat_id, sender_id) = match chat_type {
        "direct" => {
            let contact = chat_info.get("contact").cloned().unwrap_or(Value::Null);
            let cid = id_string(&contact, "contactId");
            (cid.clone(), cid)
        }
        "group" => {
            let group_info = chat_info.get("groupInfo").cloned().unwrap_or(Value::Null);
            let group_id = id_string(&group_info, "groupId");
            let allowed = !group_allow_from.is_empty()
                && (group_allow_from.iter().any(|g| g == "*")
                    || group_allow_from.iter().any(|g| g == &group_id));
            if !allowed {
                return Ok(None);
            }
            let item_dir = item_data.get("chatDir").cloned().unwrap_or(Value::Null);
            let member = item_dir.get("groupMember").cloned().unwrap_or(Value::Null);
            (format!("group:{group_id}"), id_string(&member, "memberId"))
        }
        _ => return Ok(None),
    };
    if sender_id.is_empty() || chat_id.is_empty() || chat_id == "group:" {
        return Ok(None);
    }
    let meta = item_data.get("meta").cloned().unwrap_or(Value::Null);
    let ts_raw = first_meta_ts(&meta);
    let timestamp = ts_raw
        .and_then(|s| crate::common::parse_iso8601_secs(&s))
        .unwrap_or_else(now_unix_secs);
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id: sender_id,
        text,
        message_id: None,
        timestamp,
    }))
}

fn first_meta_ts(meta: &Value) -> Option<String> {
    json_str_nonempty(meta, "itemTs").or_else(|| json_str_nonempty(meta, "createdAt"))
}

/// SimpleX adapter implementing the frozen F3a contract over the
/// daemon transport seam.
pub struct SimplexAdapter {
    transport: Arc<dyn SimplexTransport>,
    config: SimplexConfig,
    inbox: Arc<Inbox>,
    corr_counter: AtomicU64,
    closed: AtomicBool,
}

impl SimplexAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn SimplexTransport>, config: SimplexConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            corr_counter: AtomicU64::new(0),
            closed: AtomicBool::new(false),
        }
    }

    /// Adapter wired to [`UnconfiguredSimplexTransport`] (sends fail
    /// with a clear diagnostic until the daemon transport is wired).
    pub fn unconfigured(config: SimplexConfig) -> Self {
        Self::new(Arc::new(UnconfiguredSimplexTransport), config)
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    fn next_corr_id(&self) -> String {
        let n = self.corr_counter.fetch_add(1, Ordering::Relaxed) + 1;
        make_corr_id(n)
    }

    /// Normalise one inbound chat item respecting the group allowlist
    /// and queue it when dispatchable.
    pub fn ingest_chat_item(
        &self,
        chat_item: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_chat_item(chat_item, &self.config.group_allow_from)?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }
}

#[async_trait]
impl PlatformAdapter for SimplexAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "simplex adapter shut down".to_owned(),
            ));
        }
        if msg.text.trim().is_empty() {
            return Ok(String::new());
        }
        let cmd = send_cmd(&msg.chat_id, &[text_item(&msg.text)]);
        let payload = json!({ "corrId": self.next_corr_id(), "cmd": cmd });
        self.transport
            .send_ws(&payload)
            .await
            .map_err(|e| crate::common::platform_error(PLATFORM, e))?;
        // Fire-and-forget in Python: no daemon acknowledgement id exists.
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

    fn outbound(chat: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_builds_structured_send_cmd_for_direct_and_group() {
        let fake = Arc::new(FakeSimplexTransport::new(Value::Null));
        let adapter = SimplexAdapter::new(fake.clone(), SimplexConfig::default());
        let receipt = adapter
            .send(&outbound("alice", "hello simplex"))
            .await
            .expect("ok");
        assert!(!receipt.is_empty());
        let sent = fake.sent();
        assert_eq!(sent.len(), 1);
        let cmd = sent[0]["cmd"].as_str().expect("cmd");
        assert!(cmd.starts_with("/_send @alice json "), "cmd: {cmd}");
        let items: Value =
            serde_json::from_str(cmd.strip_prefix("/_send @alice json ").expect("prefix"))
                .expect("items json");
        assert_eq!(
            items,
            json!([{"msgContent":{"type":"text","text":"hello simplex"}}])
        );
        assert!(
            sent[0]["corrId"]
                .as_str()
                .expect("corrId")
                .starts_with("hermes-")
        );

        adapter
            .send(&outbound("group:42", "group hi"))
            .await
            .expect("ok");
        let cmd2 = fake.sent()[1]["cmd"].as_str().expect("cmd2").to_owned();
        assert!(cmd2.starts_with("/_send #42 json "), "cmd2: {cmd2}");
        // Corr ids are distinct across sends.
        assert_ne!(fake.sent()[0]["corrId"], fake.sent()[1]["corrId"]);
    }

    #[tokio::test]
    async fn transport_failure_and_unconfigured_default_are_errors() {
        let failing = Arc::new(FakeSimplexTransport::failing());
        let adapter = SimplexAdapter::new(failing, SimplexConfig::default());
        let err = adapter
            .send(&outbound("alice", "x"))
            .await
            .expect_err("must fail");
        assert!(matches!(err, AdapterError::Platform { .. }) && err.to_string().contains("down"));

        let unconfigured = SimplexAdapter::unconfigured(SimplexConfig::default());
        let err = unconfigured
            .send(&outbound("alice", "x"))
            .await
            .expect_err("must fail loudly");
        assert!(err.to_string().contains("not wired"), "got: {err}");
    }

    fn direct_item(text: &str) -> Value {
        json!({
            "chatInfo": {"type": "direct", "contact": {"contactId": 7, "localDisplayName": "Alice"}},
            "chatItem": {
                "chatDir": {"type": "directRcv"},
                "meta": {"itemTs": "2026-01-02T03:04:05Z"},
                "content": {"type": "rcvMsgContent", "msgContent": {"type": "text", "text": text}}
            }
        })
    }

    #[test]
    fn parse_direct_chat_item() {
        let msg = parse_chat_item(&direct_item("hi simplex"), &[])
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "simplex");
        assert_eq!(msg.chat_id, "7");
        assert_eq!(msg.user_id, "7");
        assert_eq!(msg.text, "hi simplex");
        assert_eq!(msg.timestamp, 1_767_323_045.0);
    }

    #[test]
    fn parse_group_item_respects_allowlist() {
        let group_item = json!({
            "chatInfo": {"type": "group", "groupInfo": {"groupId": 42}},
            "chatItem": {
                "chatDir": {"type": "groupRcv", "groupMember": {"memberId": 9}},
                "content": {"type": "rcvMsgContent", "msgContent": {"type": "text", "text": "group msg"}}
            }
        });
        // No allowlist -> groups disabled (Python).
        assert!(parse_chat_item(&group_item, &[]).expect("ok").is_none());
        // Wrong id -> disabled.
        assert!(
            parse_chat_item(&group_item, &["43".to_owned()])
                .expect("ok")
                .is_none()
        );
        // "*" or exact id -> dispatchable as group:<id>.
        for allow in [vec!["*".to_owned()], vec!["42".to_owned()]] {
            let msg = parse_chat_item(&group_item, &allow)
                .expect("ok")
                .expect("allowed");
            assert_eq!(msg.chat_id, "group:42");
            assert_eq!(msg.user_id, "9");
            assert_eq!(msg.text, "group msg");
        }
    }

    #[test]
    fn parse_filters_and_malformed() {
        // Own sends dropped.
        let mut own = direct_item("mine");
        own["chatItem"]["chatDir"]["type"] = json!("directSnd");
        assert!(parse_chat_item(&own, &[]).expect("ok").is_none());
        let mut own_group = direct_item("mine");
        own_group["chatItem"]["chatDir"]["type"] = json!("groupSnd");
        assert!(parse_chat_item(&own_group, &[]).expect("ok").is_none());
        // Non-rcvMsgContent dropped.
        let mut other = direct_item("x");
        other["chatItem"]["content"]["type"] = json!("rcvDeleted");
        assert!(parse_chat_item(&other, &[]).expect("ok").is_none());
        // Empty text on text type dropped; image type dispatches captionless.
        assert!(
            parse_chat_item(&direct_item(""), &[])
                .expect("ok")
                .is_none()
        );
        let mut image = direct_item("");
        image["chatItem"]["content"]["msgContent"]["type"] = json!("image");
        let img = parse_chat_item(&image, &[])
            .expect("ok")
            .expect("media dispatches");
        assert_eq!(img.text, "");
        // Unknown chat type dropped; non-object malformed.
        let mut unknown = direct_item("x");
        unknown["chatInfo"]["type"] = json!("noteToSelf");
        assert!(parse_chat_item(&unknown, &[]).expect("ok").is_none());
        assert!(matches!(
            parse_chat_item(&Value::String("junk".to_owned()), &[]),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_chat_item(&Value::Null, &[]),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn display_name_and_cmd_helpers() {
        assert_eq!(
            display_name(&json!({"localDisplayName":"Al"}), "profile"),
            "Al"
        );
        assert_eq!(
            display_name(&json!({"profile":{"displayName":"Alice"}}), "profile"),
            "Alice"
        );
        assert_eq!(
            send_cmd("bob", &[text_item("x")]),
            "/_send @bob json [{\"msgContent\":{\"type\":\"text\",\"text\":\"x\"}}]"
        );
        assert!(make_corr_id(3).starts_with("hermes-3-"));
    }

    #[tokio::test]
    async fn ingest_queues_inbound() {
        let fake = Arc::new(FakeSimplexTransport::new(Value::Null));
        let adapter = SimplexAdapter::new(fake, SimplexConfig::default());
        let queued = adapter
            .ingest_chat_item(&direct_item("queued"))
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
        assert!(adapter.next_inbound().await.is_none());
    }
}
