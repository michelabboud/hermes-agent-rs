//! BlueBubbles adapter (iMessage via a BlueBubbles server).
//!
//! Wire contract mirrors the Python adapter: every API call carries the
//! server password as a `password` query parameter; text sends are
//! `POST /api/v1/message/text` with `chatGuid`/`tempGuid`/`message`;
//! chat resolution matches strictly on `chatIdentifier`/`identifier`
//! (raw GUIDs containing `;` pass through); each paragraph is its own
//! bubble. Base URL and password come from config /
//! `BLUEBUBBLES_SERVER_URL` and `BLUEBUBBLES_PASSWORD`.

use crate::common::intake::{IntakeError, WebhookIntake};
use crate::common::{
    Inbox, chunk_text, json_str_nonempty, malformed, now_unix_secs, percent_encode, platform_error,
    resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use hermes_gateway::messaging::{Event, Kind};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "bluebubbles";

/// Webhook event types carrying user messages (Python `_MESSAGE_EVENTS`).
pub const MESSAGE_EVENTS: &[&str] = &["new-message", "message", "updated-message"];

/// Max characters per bubble (Python `MAX_TEXT_LENGTH = 4000`).
pub const MAX_MESSAGE_LENGTH: usize = 4000;

/// GUID cache bound (Python evicts oldest beyond this size).
pub const GUID_CACHE_SIZE: usize = 256;

/// Bounded acknowledged webhook intake capacity.
pub const WEBHOOK_INTAKE_CAPACITY: usize = 64;

/// FIFO deduplication cache bound for admitted webhook event GUIDs.
pub const GUID_DEDUP_CACHE_SIZE: usize = 5000;

/// Generate a temporary GUID for an outbound bubble (Python
/// `_temp_guid`: `temp-{epoch_seconds}` — fractional here to stay unique
/// within one process).
pub fn temp_guid() -> String {
    format!("temp-{}", now_unix_secs())
}

/// Append the password query parameter exactly like Python `_api_url`:
/// `?password=…` or `&password=…` when the path already has a query.
pub fn api_url(base_url: &str, path: &str, password: &str) -> String {
    let sep = if path.contains('?') { '&' } else { '?' };
    format!(
        "{}{}{sep}password={}",
        trim_base_url(base_url),
        path,
        percent_encode(password)
    )
}

/// Build a text-message payload (Python `send` per-chunk shape).
pub fn build_text_payload(chat_guid: &str, temp_guid_value: &str, message: &str) -> Value {
    json!({
        "chatGuid": chat_guid,
        "tempGuid": temp_guid_value,
        "message": message,
    })
}

/// Build a new-chat payload (Python `_create_chat_for_handle` shape).
pub fn build_new_chat_payload(address: &str, message: &str, temp_guid_value: &str) -> Value {
    json!({
        "addresses": [address],
        "message": message,
        "tempGuid": temp_guid_value,
    })
}

/// Split outbound text into bubbles: paragraphs first, then length
/// chunks (Python `send`).
pub fn bubble_chunks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for para in text.split("\n\n") {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        out.extend(chunk_text(para, MAX_MESSAGE_LENGTH));
    }
    if out.is_empty() {
        vec![text.to_owned()]
    } else {
        out
    }
}

/// BlueBubbles adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct BlueBubblesConfig {
    /// Server base URL (`BLUEBUBBLES_SERVER_URL`).
    pub server_url: Option<String>,
    /// Server password (`BLUEBUBBLES_PASSWORD`).
    pub password: Option<String>,
    /// Whether the private API is enabled (allows address→new-chat and
    /// reply threading; Python learns this from `/api/v1/server/info`).
    pub private_api_enabled: bool,
}

impl BlueBubblesConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            server_url: Some(resolve_setting(None, "BLUEBUBBLES_SERVER_URL", "")),
            password: Some(resolve_setting(None, "BLUEBUBBLES_PASSWORD", "")),
            private_api_enabled: false,
        }
    }

    fn server_url(&self) -> String {
        trim_base_url(&resolve_setting(
            self.server_url.as_deref(),
            "BLUEBUBBLES_SERVER_URL",
            "",
        ))
    }

    fn password(&self) -> String {
        resolve_setting(self.password.as_deref(), "BLUEBUBBLES_PASSWORD", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        let mut missing = Vec::new();
        if self.server_url().is_empty() {
            missing.push("BLUEBUBBLES_SERVER_URL");
        }
        if self.password().is_empty() {
            missing.push("BLUEBUBBLES_PASSWORD");
        }
        if missing.is_empty() {
            None
        } else {
            Some(format!(
                "BlueBubbles not configured ({} required)",
                missing.join(", ")
            ))
        }
    }
}

/// First non-blank string among `candidates` (Python `_value`).
fn first_value(candidates: &[Option<&str>]) -> Option<String> {
    candidates.iter().filter_map(|c| *c).find_map(|s| {
        let t = s.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_owned())
        }
    })
}

/// Extract the message record from a webhook payload (Python
/// `_extract_payload_record`): `data` object, first `data` array object,
/// `message` object, else the payload itself.
pub fn extract_record(payload: &Value) -> Option<Value> {
    if let Some(data) = payload.get("data") {
        if data.is_object() {
            return Some(data.clone());
        }
        if let Some(arr) = data.as_array()
            && let Some(first) = arr.iter().find(|v| v.is_object())
        {
            return Some(first.clone());
        }
    }
    if let Some(msg) = payload.get("message").filter(|v| v.is_object()) {
        return Some(msg.clone());
    }
    if payload.is_object() {
        Some(payload.clone())
    } else {
        None
    }
}

fn is_group_message(payload: &Value, record: &Value, chat_id: &str) -> bool {
    if chat_id.contains(";+;") {
        return true;
    }
    let has_flag = |obj: &Value| {
        ["isGroup", "is_group", "isGroupChat"]
            .iter()
            .any(|k| obj.get(*k).and_then(Value::as_bool).unwrap_or(false))
    };
    if has_flag(record) || has_flag(payload) {
        return true;
    }
    record
        .get("chats")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .is_some_and(has_flag)
}

fn is_mentioned(text: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    let lower = text.to_lowercase();
    patterns.iter().any(|pattern| {
        let trimmed = pattern.trim();
        !trimmed.is_empty() && lower.contains(&trimmed.to_lowercase())
    })
}

fn parse_webhook_with_meta(
    payload: &Value,
) -> Result<Option<(InboundMessage, bool)>, AdapterError> {
    if !payload.is_object() {
        return Err(malformed(PLATFORM, "webhook payload is not an object"));
    }
    let event_type = first_value(&[
        payload.get("type").and_then(Value::as_str),
        payload.get("event").and_then(Value::as_str),
    ]);
    if let Some(et) = &event_type
        && !MESSAGE_EVENTS.contains(&et.as_str())
    {
        return Ok(None);
    }
    let record = extract_record(payload).unwrap_or(Value::Null);
    let from_me = ["isFromMe", "fromMe", "is_from_me"]
        .iter()
        .any(|k| record.get(*k).and_then(Value::as_bool).unwrap_or(false));
    if from_me {
        return Ok(None);
    }
    // Tapbacks arrive as messages with associatedMessageType codes; the
    // Python adapter drops the known tapback range 2000..=2005 family by
    // membership in its code set — replicate with the documented range
    // check on integer codes >= 2000 && < 3000.
    if let Some(code) = record.get("associatedMessageType").and_then(Value::as_i64)
        && (2000..3000).contains(&code)
    {
        return Ok(None);
    }
    let text = first_value(&[
        record.get("text").and_then(Value::as_str),
        record.get("message").and_then(Value::as_str),
        record.get("body").and_then(Value::as_str),
    ])
    .unwrap_or_default();
    let has_attachments = record
        .get("attachments")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    let text = if text.is_empty() && has_attachments {
        "(attachment)".to_owned()
    } else {
        text
    };
    let chat_guid = first_value(&[
        record.get("chatGuid").and_then(Value::as_str),
        payload.get("chatGuid").and_then(Value::as_str),
        record.get("chat_guid").and_then(Value::as_str),
        payload.get("chat_guid").and_then(Value::as_str),
        payload.get("guid").and_then(Value::as_str),
    ])
    .or_else(|| {
        record
            .get("chats")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(|c| {
                first_value(&[
                    c.get("guid").and_then(Value::as_str),
                    c.get("chatGuid").and_then(Value::as_str),
                ])
            })
    });
    let chat_identifier = first_value(&[
        record.get("chatIdentifier").and_then(Value::as_str),
        record.get("identifier").and_then(Value::as_str),
        payload.get("chatIdentifier").and_then(Value::as_str),
        payload.get("identifier").and_then(Value::as_str),
    ]);
    let handle = record.get("handle").cloned().unwrap_or(Value::Null);
    let sender = first_value(&[
        handle.get("address").and_then(Value::as_str),
        record.get("sender").and_then(Value::as_str),
        record.get("from").and_then(Value::as_str),
        record.get("address").and_then(Value::as_str),
    ])
    .or_else(|| chat_identifier.clone())
    .or_else(|| chat_guid.clone());
    let chat_id = chat_guid.clone().or_else(|| chat_identifier.clone());
    let (Some(sender), Some(chat_id)) = (sender, chat_id) else {
        return Err(malformed(PLATFORM, "webhook missing sender or chat"));
    };
    if text.is_empty() {
        return Err(malformed(PLATFORM, "webhook missing message text"));
    }
    let message_id = first_value(&[
        record.get("guid").and_then(Value::as_str),
        record.get("messageGuid").and_then(Value::as_str),
    ]);
    let timestamp = record
        .get("dateCreated")
        .and_then(Value::as_f64)
        .map(|ms| ms / 1000.0)
        .unwrap_or_else(now_unix_secs);
    let is_group = is_group_message(payload, &record, &chat_id);
    Ok(Some((
        InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id,
            user_id: sender,
            text,
            message_id,
            timestamp,
        },
        is_group,
    )))
}

/// Normalise one BlueBubbles webhook payload.
///
/// Returns `Ok(None)` for non-message event types, own messages
/// (`isFromMe` family), and tapback reactions; `Err(Malformed)` when
/// sender/chat/text cannot be resolved (Python answers 400 there).
/// Attachment downloading is not ported: attachment-only messages get
/// the `(attachment)` marker text, mirroring Python's fallback label.
pub fn parse_webhook(payload: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    Ok(parse_webhook_with_meta(payload)?.map(|(msg, _)| msg))
}

/// Normalise one BlueBubbles webhook payload into a Plan 01 [`Event`].
///
/// Reuses [`parse_webhook`] filtering semantics (skips own messages,
/// tapbacks/reactions, and non-message events), uses `guid` as the
/// stable `event_id` and `msg.message_id`, and classifies [`Kind::Group`]
/// when the payload group flag is true or `chat_id` contains `";+;"`.
pub fn parse_webhook_event(payload: &Value) -> Result<Option<Event>, AdapterError> {
    let Some((msg, is_group)) = parse_webhook_with_meta(payload)? else {
        return Ok(None);
    };
    let mut event = Event::legacy(msg);
    event.route.kind = if is_group { Kind::Group } else { Kind::Dm };
    Ok(Some(event))
}

/// BlueBubbles adapter implementing the frozen F3a contract.
pub struct BlueBubblesAdapter {
    transport: Arc<dyn HttpTransport>,
    config: BlueBubblesConfig,
    inbox: Arc<Inbox>,
    intake: WebhookIntake,
    seen_guids: Mutex<VecDeque<String>>,
    require_mention: bool,
    mention_patterns: Vec<String>,
    guid_cache: Mutex<HashMap<String, String>>,
    closed: AtomicBool,
}

impl BlueBubblesAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: BlueBubblesConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            intake: WebhookIntake::new(WEBHOOK_INTAKE_CAPACITY),
            seen_guids: Mutex::new(VecDeque::new()),
            require_mention: false,
            mention_patterns: Vec::new(),
            guid_cache: Mutex::new(HashMap::new()),
            closed: AtomicBool::new(false),
        }
    }

    /// Configure group mention gating applied before queuing events on
    /// acknowledged webhook intake.
    pub fn with_mention_gating(
        mut self,
        require_mention: bool,
        mention_patterns: Vec<String>,
    ) -> Self {
        self.require_mention = require_mention;
        self.mention_patterns = mention_patterns;
        self
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one webhook payload and queue it when dispatchable.
    pub fn ingest_webhook(&self, payload: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_webhook(payload)?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    fn is_guid_seen(&self, guid: &str) -> bool {
        if guid.is_empty() {
            return false;
        }
        let seen = self.seen_guids.lock().expect("seen_guids lock");
        seen.iter().any(|existing| existing == guid)
    }

    fn record_guid(&self, guid: &str) {
        if guid.is_empty() {
            return;
        }
        let mut seen = self.seen_guids.lock().expect("seen_guids lock");
        if seen.iter().any(|existing| existing == guid) {
            return;
        }
        seen.push_back(guid.to_owned());
        while seen.len() > GUID_DEDUP_CACHE_SIZE {
            seen.pop_front();
        }
    }

    /// Submit an already-parsed webhook [`Event`] through acknowledged
    /// [`WebhookIntake`].
    ///
    /// Group messages failing configured mention gating are skipped
    /// before queuing. `seen_guids` is checked read-only before submit
    /// and updated only after durable acknowledgment so transient
    /// refusals never suppress retries.
    pub async fn submit_webhook_event(&self, event: Event) -> Result<bool, IntakeError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(IntakeError::Closed);
        }
        if event.route.kind == Kind::Group
            && self.require_mention
            && !is_mentioned(&event.msg.text, &self.mention_patterns)
        {
            return Ok(false);
        }
        let event_id = event.event_id.clone();
        if self.is_guid_seen(&event_id) {
            return Ok(false);
        }
        self.intake.submit(vec![event]).await?;
        self.record_guid(&event_id);
        Ok(true)
    }

    /// Parse one webhook payload and submit it through acknowledged
    /// [`WebhookIntake`].
    ///
    /// Returns `Ok(false)` when ignored (non-message event, own message,
    /// tapback, unaddressed group message under `require_mention`,
    /// duplicate GUID, or malformed payload). Callers needing 400 vs 200
    /// should validate with [`parse_webhook_event`] first and pass the
    /// result to [`Self::submit_webhook_event`].
    pub async fn submit_webhook_payload(&self, payload: &Value) -> Result<bool, IntakeError> {
        let Some(event) = parse_webhook_event(payload).ok().flatten() else {
            return Ok(false);
        };
        self.submit_webhook_event(event).await
    }

    fn url(&self, path: &str) -> String {
        api_url(&self.config.server_url(), path, &self.config.password())
    }

    async fn post_json(&self, path: &str, payload: &Value) -> Result<Value, AdapterError> {
        let req = HttpRequest::new("POST", self.url(path)).json(payload);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        resp.json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid response JSON: {e}")))
    }

    /// Resolve a target to a chat GUID (Python `_resolve_chat_guid`):
    /// targets containing `;` pass through, cache next, then a strict
    /// `chatIdentifier`/`identifier` match over `POST /chat/query`.
    async fn resolve_chat_guid(&self, target: &str) -> Result<Option<String>, AdapterError> {
        let target = target.trim();
        if target.is_empty() {
            return Ok(None);
        }
        if target.contains(';') {
            return Ok(Some(target.to_owned()));
        }
        if let Some(guid) = self.guid_cache.lock().expect("lock").get(target).cloned() {
            return Ok(Some(guid));
        }
        let payload = self
            .post_json("/api/v1/chat/query", &json!({"limit": 100, "offset": 0}))
            .await;
        let payload = match payload {
            Ok(p) => p,
            Err(_) => return Ok(None), // Python suppresses lookup failures
        };
        let chats = payload.get("data").and_then(Value::as_array);
        if let Some(chats) = chats {
            for chat in chats {
                let ident = first_value(&[
                    chat.get("chatIdentifier").and_then(Value::as_str),
                    chat.get("identifier").and_then(Value::as_str),
                ]);
                if ident.as_deref() == Some(target)
                    && let Some(guid) = json_str_nonempty(chat, "guid")
                        .or_else(|| json_str_nonempty(chat, "chatGuid"))
                {
                    let mut cache = self.guid_cache.lock().expect("lock");
                    if cache.len() >= GUID_CACHE_SIZE {
                        cache.clear();
                    }
                    cache.insert(target.to_owned(), guid.clone());
                    return Ok(Some(guid));
                }
            }
        }
        Ok(None)
    }

    async fn post_message(&self, path: &str, payload: &Value) -> Result<ReceiptId, AdapterError> {
        let res = self.post_json(path, payload).await?;
        let data = res.get("data").cloned().unwrap_or(Value::Null);
        let msg_id = json_str_nonempty(&data, "guid")
            .or_else(|| json_str_nonempty(&data, "messageGuid"))
            .unwrap_or_else(|| "ok".to_owned());
        Ok(msg_id)
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for BlueBubblesAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "bluebubbles adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.is_empty() {
            return Err(platform_error(PLATFORM, "BlueBubbles send requires text"));
        }
        let mut last = String::new();
        for chunk in bubble_chunks(&msg.text) {
            let guid = self.resolve_chat_guid(&msg.chat_id).await?;
            let Some(guid) = guid else {
                if self.config.private_api_enabled
                    && (msg.chat_id.contains('@') || is_address_like(&msg.chat_id))
                {
                    let payload = build_new_chat_payload(&msg.chat_id, &chunk, &temp_guid());
                    return self.post_message("/api/v1/chat/new", &payload).await;
                }
                return Err(platform_error(
                    PLATFORM,
                    format!("BlueBubbles chat not found for target: {}", msg.chat_id),
                ));
            };
            let payload = build_text_payload(&guid, &temp_guid(), &chunk);
            last = self.post_message("/api/v1/message/text", &payload).await?;
        }
        Ok(last)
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
        self.guid_cache.lock().expect("lock").clear();
    }
}

fn is_address_like(s: &str) -> bool {
    // Phone-ish targets: optional leading +, then digits and separators.
    let t = s.trim().strip_prefix('+').unwrap_or_else(|| s.trim());
    !t.is_empty()
        && t.chars().count() >= 7
        && t.chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | '(' | ')' | ' '))
}

/// Webhook password check (Python `_webhook_token` + secrets match):
/// token candidates come from query `password`/`guid` and the
/// `x-password`/`x-guid`/`x-bluebubbles-guid` headers in priority order;
/// the first nonempty value wins.
pub fn webhook_authorized(
    query_password: Option<&str>,
    query_guid: Option<&str>,
    headers: &[(String, String)],
    expected_password: &str,
) -> bool {
    if expected_password.is_empty() {
        return false;
    }
    let header = |name: &str| {
        headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    };
    let Some(token) = [
        query_password,
        query_guid,
        header("x-password"),
        header("x-guid"),
        header("x-bluebubbles-guid"),
    ]
    .into_iter()
    .flatten()
    .map(str::trim)
    .find(|value| !value.is_empty()) else {
        return false;
    };
    crate::common::constant_time_eq(token, expected_password)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{FakeTransport, HttpResponse};

    fn cfg() -> BlueBubblesConfig {
        BlueBubblesConfig {
            server_url: Some("http://bb.test".to_owned()),
            password: Some("pw123".to_owned()),
            private_api_enabled: false,
        }
    }

    fn outbound(chat: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn raw_guid_send_posts_text_payload_with_password_param() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"status": 200, "data": {"guid": "msg-guid-1"}}),
        )]));
        let adapter = BlueBubblesAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("iMessage;-;+15559998888", "hello imessage"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "msg-guid-1");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1, "raw GUID needs no resolution query");
        assert_eq!(
            reqs[0].url,
            "http://bb.test/api/v1/message/text?password=pw123"
        );
        let body = reqs[0].body_json().expect("json");
        assert_eq!(body["chatGuid"], "iMessage;-;+15559998888");
        assert_eq!(body["message"], "hello imessage");
        assert!(
            body["tempGuid"]
                .as_str()
                .expect("tempGuid")
                .starts_with("temp-")
        );
    }

    #[tokio::test]
    async fn identifier_resolves_via_chat_query_and_caches() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(
                200,
                &json!({"data": [
                    {"chatIdentifier": "someone@else.test", "guid": "guid-other"},
                    {"chatIdentifier": "peer@example.test", "guid": "guid-peer"},
                ]}),
            ),
            HttpResponse::json(200, &json!({"data": {"guid": "m1"}})),
            HttpResponse::json(200, &json!({"data": {"guid": "m2"}})),
        ]));
        let adapter = BlueBubblesAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("peer@example.test", "first"))
            .await
            .expect("ok");
        adapter
            .send(&outbound("peer@example.test", "second"))
            .await
            .expect("ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 3, "resolution query only once (cached)");
        assert!(reqs[0].url.contains("/api/v1/chat/query"));
        let query = reqs[0].body_json().expect("json");
        assert_eq!(query, json!({"limit": 100, "offset": 0}));
        assert!(reqs[1].url.contains("/api/v1/message/text"));
        assert_eq!(reqs[1].body_json().expect("json")["chatGuid"], "guid-peer");
    }

    #[tokio::test]
    async fn unresolved_chat_and_empty_text_are_errors() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"data": []}),
        )]));
        let adapter = BlueBubblesAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("peer@example.test", "hi"))
            .await
            .expect_err("not found");
        assert!(err.to_string().contains("chat not found"));
        let err = adapter
            .send(&outbound("iMessage;-;+1555", ""))
            .await
            .expect_err("empty");
        assert!(err.to_string().contains("requires text"));
    }

    #[tokio::test]
    async fn private_api_creates_new_chat_for_address() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(200, &json!({"data": []})),
            HttpResponse::json(200, &json!({"data": {"guid": "new-chat-msg"}})),
        ]));
        let mut config = cfg();
        config.private_api_enabled = true;
        let adapter = BlueBubblesAdapter::new(fake.clone(), config);
        let receipt = adapter
            .send(&outbound("newpeer@example.test", "hi there"))
            .await
            .expect("ok");
        assert_eq!(receipt, "new-chat-msg");
        let reqs = fake.requests();
        assert!(reqs[1].url.contains("/api/v1/chat/new"));
        let body = reqs[1].body_json().expect("json");
        assert_eq!(body["addresses"], json!(["newpeer@example.test"]));
        assert_eq!(body["message"], "hi there");
    }

    #[tokio::test]
    async fn paragraphs_become_separate_bubbles() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"data": {"guid": "g"}}))
        }));
        let adapter = BlueBubblesAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("iMessage;-;+1555", "para one\n\npara two"))
            .await
            .expect("ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].body_json().expect("json")["message"], "para one");
        assert_eq!(reqs[1].body_json().expect("json")["message"], "para two");
    }

    #[tokio::test]
    async fn unconfigured_adapter_unavailable() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = BlueBubblesAdapter::new(fake.clone(), BlueBubblesConfig::default());
        match adapter.send(&outbound("iMessage;-;+1555", "hi")).await {
            Err(AdapterError::Unavailable(r)) => {
                assert!(r.contains("BLUEBUBBLES_SERVER_URL"));
                assert!(r.contains("BLUEBUBBLES_PASSWORD"));
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);
    }

    #[test]
    fn parse_webhook_happy_paths() {
        let payload = json!({
            "type": "new-message",
            "data": {
                "guid": "msg-1",
                "text": "hello from mac",
                "chatGuid": "iMessage;-;+15559998888",
                "handle": {"address": "+15559998888"},
                "dateCreated": 1767000000000_i64
            }
        });
        let msg = parse_webhook(&payload).expect("ok").expect("dispatchable");
        assert_eq!(msg.platform, "bluebubbles");
        assert_eq!(msg.chat_id, "iMessage;-;+15559998888");
        assert_eq!(msg.user_id, "+15559998888");
        assert_eq!(msg.text, "hello from mac");
        assert_eq!(msg.message_id.as_deref(), Some("msg-1"));
        assert_eq!(msg.timestamp, 1767000000.0);

        // v1.9+ nested chats[0].guid shape.
        let nested = json!({
            "data": {
                "text": "nested chat",
                "chats": [{"guid": "iMessage;-;+1666"}],
                "sender": "+1666"
            }
        });
        let msg2 = parse_webhook(&nested).expect("ok").expect("dispatchable");
        assert_eq!(msg2.chat_id, "iMessage;-;+1666");

        // Attachment-only message gets the marker text.
        let att_only = json!({
            "data": {
                "chats": [{"guid": "chat-x"}],
                "sender": "peer@test",
                "attachments": [{"guid": "a1", "mimeType": "image/png"}]
            }
        });
        let msg3 = parse_webhook(&att_only).expect("ok").expect("marker");
        assert_eq!(msg3.text, "(attachment)");
    }

    #[test]
    fn parse_webhook_filters_and_malformed() {
        // Non-message event types are acked silently by Python.
        let typing = json!({"type": "typing-indicator", "data": {"text": "x"}});
        assert!(parse_webhook(&typing).expect("ok").is_none());
        // Own messages filtered.
        let mine = json!({
            "type": "new-message",
            "data": {"text": "mine", "isFromMe": true, "chatGuid": "c", "handle": {"address": "a@b"}}
        });
        assert!(parse_webhook(&mine).expect("ok").is_none());
        // Missing sender/chat and missing text are malformed, not panics.
        let no_ids = json!({"data": {"text": "orphan"}});
        assert!(matches!(
            parse_webhook(&no_ids),
            Err(AdapterError::Malformed { .. })
        ));
        let no_text = json!({"data": {"chatGuid": "c", "handle": {"address": "+1555"}}});
        assert!(matches!(
            parse_webhook(&no_text),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_webhook(&json!("junk")),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_webhook(&Value::Null),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn api_url_and_webhook_auth() {
        assert_eq!(
            api_url("http://bb.test/", "/api/v1/ping", "p w"),
            "http://bb.test/api/v1/ping?password=p%20w"
        );
        assert_eq!(
            api_url("http://bb.test", "/api/v1/chat/x?with=participants", "pw"),
            "http://bb.test/api/v1/chat/x?with=participants&password=pw"
        );
        assert!(webhook_authorized(Some("pw123"), None, &[], "pw123"));
        assert!(webhook_authorized(
            None,
            None,
            &[("x-password".to_owned(), "pw123".to_owned())],
            "pw123"
        ));
        assert!(!webhook_authorized(Some("wrong"), None, &[], "pw123"));
        assert!(!webhook_authorized(None, None, &[], "pw123"));
    }

    #[tokio::test]
    async fn ingest_webhook_queues() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = BlueBubblesAdapter::new(fake, cfg());
        let payload =
            json!({"data": {"text": "queued", "chatGuid": "c1", "handle": {"address": "+1555"}}});
        let queued = adapter
            .ingest_webhook(&payload)
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
    }

    #[test]
    fn bubble_chunks_split_paragraphs_and_long_lines() {
        assert_eq!(
            bubble_chunks("a\n\nb"),
            vec!["a".to_owned(), "b".to_owned()]
        );
        let long = "x ".repeat(3000);
        let chunks = bubble_chunks(&long);
        assert!(chunks.len() >= 2);
        assert!(
            chunks
                .iter()
                .all(|c| c.chars().count() <= MAX_MESSAGE_LENGTH)
        );
    }

    #[test]
    fn webhook_authorized_first_nonempty_wins() {
        assert!(!webhook_authorized(
            Some("wrong"),
            Some("pw123"),
            &[("x-guid".to_owned(), "pw123".to_owned())],
            "pw123",
        ));
        assert!(webhook_authorized(Some("   "), Some("pw123"), &[], "pw123",));
        assert!(webhook_authorized(
            None,
            None,
            &[("x-bluebubbles-guid".to_owned(), "pw123".to_owned())],
            "pw123",
        ));
        assert!(!webhook_authorized(Some(""), None, &[], ""));
    }

    #[test]
    fn parse_webhook_event_classifies_group_and_dm() {
        let dm = json!({
            "type": "new-message",
            "data": {
                "guid": "evt-dm-1",
                "text": "hello dm",
                "chats": [{"guid": "iMessage;-;alice@example.test"}],
                "handle": {"address": "alice@example.test"}
            }
        });
        let event = parse_webhook_event(&dm).expect("ok").expect("event");
        assert_eq!(event.event_id, "evt-dm-1");
        assert_eq!(event.msg.message_id.as_deref(), Some("evt-dm-1"));
        assert_eq!(event.route.kind, Kind::Dm);

        let group_by_guid = json!({
            "type": "new-message",
            "data": {
                "guid": "evt-grp-1",
                "text": "hello group",
                "chats": [{"guid": "iMessage;+;chat123"}],
                "handle": {"address": "alice@example.test"}
            }
        });
        let event = parse_webhook_event(&group_by_guid)
            .expect("ok")
            .expect("event");
        assert_eq!(event.event_id, "evt-grp-1");
        assert_eq!(event.route.kind, Kind::Group);

        let group_by_flag = json!({
            "type": "new-message",
            "data": {
                "guid": "evt-grp-2",
                "text": "flagged group",
                "isGroup": true,
                "chatGuid": "chat-no-marker",
                "handle": {"address": "bob@example.test"}
            }
        });
        let event = parse_webhook_event(&group_by_flag)
            .expect("ok")
            .expect("event");
        assert_eq!(event.route.kind, Kind::Group);
    }

    #[tokio::test]
    async fn submit_webhook_mention_gating_and_dedup_after_ack() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = Arc::new(
            BlueBubblesAdapter::new(fake, cfg())
                .with_mention_gating(true, vec!["@hermes".to_owned()]),
        );

        let unmentioned = json!({
            "type": "new-message",
            "data": {
                "guid": "grp-skip-1",
                "text": "just chatting",
                "chats": [{"guid": "iMessage;+;room1"}],
                "handle": {"address": "alice@example.test"}
            }
        });
        assert!(
            !adapter
                .submit_webhook_payload(&unmentioned)
                .await
                .expect("ok")
        );

        let mentioned = json!({
            "type": "new-message",
            "data": {
                "guid": "grp-ack-1",
                "text": "hey @Hermes help",
                "chats": [{"guid": "iMessage;+;room1"}],
                "handle": {"address": "alice@example.test"}
            }
        });

        // Rejected settlement must NOT record GUID, so retry succeeds.
        let reader = Arc::clone(&adapter);
        let reject_task = tokio::spawn(async move {
            let ev = reader.next_event().await.expect("event");
            assert_eq!(ev.event_id, "grp-ack-1");
            reader.settled(&ev.event_id, false).await;
        });
        assert_eq!(
            adapter.submit_webhook_payload(&mentioned).await,
            Err(IntakeError::Retry)
        );
        reject_task.await.expect("join");

        // Retry with same GUID is accepted and then deduplicated.
        let reader = Arc::clone(&adapter);
        let accept_task = tokio::spawn(async move {
            let ev = reader.next_event().await.expect("event");
            assert_eq!(ev.event_id, "grp-ack-1");
            reader.settled(&ev.event_id, true).await;
        });
        assert!(
            adapter
                .submit_webhook_payload(&mentioned)
                .await
                .expect("ok")
        );
        accept_task.await.expect("join");
        assert!(
            !adapter
                .submit_webhook_payload(&mentioned)
                .await
                .expect("ok")
        );

        adapter.quiesce().await.expect("quiesce");
        assert_eq!(
            adapter.submit_webhook_payload(&mentioned).await,
            Err(IntakeError::Closed)
        );
    }
}
