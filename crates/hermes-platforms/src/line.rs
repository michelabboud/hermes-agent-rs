//! LINE Messaging API adapter.
//!
//! Wire contract mirrors the Python adapter: reply via
//! `POST /v2/bot/message/reply` with a stashed single-use reply token
//! (50s TTL), falling back to `POST /v2/bot/message/push`; messages in
//! batches of at most 5, each bubble capped per LINE limits; webhook
//! signatures are base64(HMAC-SHA256(channel_secret, body)).
//! Non-text inbound media is surfaced as a `[type]` marker (media
//! download/caching is not ported — see unresolved).

use crate::common::{
    Inbox, bearer_header, chunk_text, constant_time_eq, json_str, json_str_nonempty, malformed,
    now_unix_secs, resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use base64::Engine as _;
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use hmac::{Hmac, KeyInit, Mac};
use serde_json::{Value, json};
use sha2::Sha256;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type HmacSha256 = Hmac<Sha256>;

/// Platform id for this adapter.
pub const PLATFORM: &str = "line";

/// LINE reply endpoint path (host from config/env, default LINE API).
pub const DEFAULT_API_BASE: &str = "https://api.line.me";

/// Reply-token time-to-live in seconds (Python: 50, below LINE's ~60).
pub const REPLY_TOKEN_TTL_SECS: u64 = 50;

/// Per-bubble hard character limit from LINE.
pub const LINE_PER_BUBBLE_CHARS: usize = 5000;

/// Conservative chunk size used by the Python splitter.
pub const LINE_SAFE_BUBBLE_CHARS: usize = 4500;

/// Max messages per API call.
pub const MAX_MESSAGES_PER_CALL: usize = 5;

/// Verify an `X-Line-Signature` webhook signature:
/// base64(HMAC-SHA256(channel_secret, raw_body)).
pub fn verify_line_signature(body: &[u8], channel_secret: &str, signature: &str) -> bool {
    if channel_secret.is_empty() || signature.is_empty() {
        return false;
    }
    let mut mac =
        HmacSha256::new_from_slice(channel_secret.as_bytes()).expect("hmac accepts any key");
    mac.update(body);
    let expected = base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes());
    constant_time_eq(&expected, signature)
}

/// Build one LINE text message object (Python `_text_message`):
/// over-long text is ellipsised to the per-bubble cap.
pub fn text_message(text: &str) -> Value {
    let capped: String = if text.chars().count() <= LINE_PER_BUBBLE_CHARS {
        text.to_owned()
    } else {
        let mut s: String = text.chars().take(LINE_PER_BUBBLE_CHARS - 1).collect();
        s.push('…');
        s
    };
    json!({ "type": "text", "text": capped })
}

/// Build the reply payload `{"replyToken":…,"messages":[…]}`.
pub fn build_reply_payload(reply_token: &str, messages: &[Value]) -> Value {
    json!({ "replyToken": reply_token, "messages": messages })
}

/// Build the push payload `{"to":…,"messages":[…]}`.
pub fn build_push_payload(chat_id: &str, messages: &[Value]) -> Value {
    json!({ "to": chat_id, "messages": messages })
}

/// Build the loading-indicator payload (DM user ids only; the Python
/// client clamps to 5-second steps within 5..=60).
pub fn build_loading_payload(chat_id: &str, seconds: u32) -> Option<Value> {
    if !chat_id.starts_with('U') {
        return None;
    }
    let clamped = (seconds / 5 * 5).clamp(5, 60);
    let clamped = if clamped == 0 { 5 } else { clamped };
    Some(json!({ "chatId": chat_id, "loadingSeconds": clamped }))
}

/// LINE adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct LineConfig {
    /// Channel access token (`LINE_CHANNEL_ACCESS_TOKEN`).
    pub channel_access_token: Option<String>,
    /// Channel secret (`LINE_CHANNEL_SECRET`).
    pub channel_secret: Option<String>,
    /// API base override (tests/proxies); defaults to [`DEFAULT_API_BASE`].
    pub api_base: Option<String>,
}

impl LineConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            channel_access_token: Some(resolve_setting(None, "LINE_CHANNEL_ACCESS_TOKEN", "")),
            channel_secret: Some(resolve_setting(None, "LINE_CHANNEL_SECRET", "")),
            api_base: Some(resolve_setting(None, "LINE_API_BASE_URL", DEFAULT_API_BASE)),
        }
    }

    fn token(&self) -> String {
        resolve_setting(
            self.channel_access_token.as_deref(),
            "LINE_CHANNEL_ACCESS_TOKEN",
            "",
        )
    }

    fn api_base(&self) -> String {
        trim_base_url(&resolve_setting(
            self.api_base.as_deref(),
            "LINE_API_BASE_URL",
            DEFAULT_API_BASE,
        ))
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.token().is_empty() {
            Some("LINE_CHANNEL_ACCESS_TOKEN is not set".to_owned())
        } else {
            None
        }
    }
}

/// Resolve `(chat_id, chat_type)` from a LINE webhook `source` block
/// (Python `_resolve_chat`): user→dm, group→group, room→room.
pub fn resolve_chat(source: &Value) -> (String, &'static str) {
    match source.get("type").and_then(Value::as_str) {
        Some("group") => (json_str(source, "groupId").to_owned(), "group"),
        Some("room") => (json_str(source, "roomId").to_owned(), "room"),
        Some("user") => (json_str(source, "userId").to_owned(), "dm"),
        _ => (String::new(), "dm"),
    }
}

/// Normalise one LINE webhook event. Non-message events and lifecycle
/// events return `Ok(None)`; message events without a resolvable chat
/// are `Err(Malformed)`.
pub fn parse_webhook_event(event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    let event_type = json_str(event, "type");
    if event_type != "message" {
        return Ok(None);
    }
    let source = event.get("source").cloned().unwrap_or(Value::Null);
    let (chat_id, _chat_type) = resolve_chat(&source);
    if chat_id.is_empty() {
        return Err(malformed(PLATFORM, "message event missing source id"));
    }
    let msg = event.get("message").cloned().unwrap_or(Value::Null);
    let msg_type = json_str(&msg, "type");
    let text = match msg_type {
        "text" => json_str(&msg, "text").to_owned(),
        "image" | "video" | "audio" | "file" => format!("[{msg_type}]"),
        "sticker" => "[sticker]".to_owned(),
        "location" => {
            let title = json_str(&msg, "title");
            let addr = json_str(&msg, "address");
            let joined = format!("{title} {addr}").trim().to_owned();
            if joined.is_empty() {
                "[location]".to_owned()
            } else {
                format!("[location: {joined}]")
            }
        }
        other => format!("[unsupported message type: {other}]"),
    };
    let user_id = json_str_nonempty(&source, "userId").unwrap_or_else(|| chat_id.clone());
    let timestamp_ms = event
        .get("timestamp")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let timestamp = if timestamp_ms > 0.0 {
        timestamp_ms / 1000.0
    } else {
        now_unix_secs()
    };
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id,
        text,
        message_id: json_str_nonempty(&msg, "id"),
        timestamp,
    }))
}

/// Extract the reply token of a webhook event, if present.
pub fn event_reply_token(event: &Value) -> Option<String> {
    json_str_nonempty(event, "replyToken")
}

/// LINE adapter implementing the frozen F3a contract.
pub struct LineAdapter {
    transport: Arc<dyn HttpTransport>,
    config: LineConfig,
    inbox: Arc<Inbox>,
    reply_tokens: Mutex<HashMap<String, (String, Instant)>>,
    closed: AtomicBool,
}

impl LineAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: LineConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            reply_tokens: Mutex::new(HashMap::new()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one webhook event, stash its reply token, and queue it.
    pub fn ingest_event(&self, event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_webhook_event(event)?;
        if let Some(msg) = &parsed {
            if let Some(token) = event_reply_token(event) {
                self.reply_tokens.lock().expect("lock").insert(
                    msg.chat_id.clone(),
                    (
                        token,
                        Instant::now() + Duration::from_secs(REPLY_TOKEN_TTL_SECS),
                    ),
                );
            }
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    fn consume_reply_token(&self, chat_id: &str) -> Option<String> {
        let mut map = self.reply_tokens.lock().expect("lock");
        let (token, expires) = map.remove(chat_id)?;
        if Instant::now() < expires {
            Some(token)
        } else {
            None
        }
    }

    fn auth_header(&self) -> String {
        bearer_header(&self.config.token())
    }

    async fn post(&self, path: &str, payload: &Value) -> Result<(), AdapterError> {
        let url = format!("{}/v2/bot/message/{path}", self.config.api_base());
        let req = HttpRequest::new("POST", &url)
            .header("Authorization", self.auth_header())
            .json(payload);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        ensure_success(PLATFORM, resp)?;
        Ok(())
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for LineAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "line adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.is_empty() {
            return Ok(String::new());
        }
        let messages: Vec<Value> = chunk_text(&msg.text, LINE_SAFE_BUBBLE_CHARS)
            .iter()
            .map(|c| text_message(c))
            .collect();
        let batches: Vec<&[Value]> = messages.chunks(MAX_MESSAGES_PER_CALL).collect();
        let mut start = 0usize;
        // Single-use reply token first (batch only), mirroring Python.
        if let Some(token) = self.consume_reply_token(&msg.chat_id) {
            let payload = build_reply_payload(&token, batches[0]);
            match self.post("reply", &payload).await {
                Ok(()) => {
                    if batches.len() == 1 {
                        return Ok(token);
                    }
                    start = 1;
                }
                Err(_) => {
                    // Token rejected/expired server-side: fall back to push.
                }
            }
        }
        for batch in &batches[start..] {
            let payload = build_push_payload(&msg.chat_id, batch);
            self.post("push", &payload).await?;
        }
        Ok(String::new())
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.inbox.clear();
        self.reply_tokens.lock().expect("lock").clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{FakeTransport, HttpResponse};

    fn cfg() -> LineConfig {
        LineConfig {
            channel_access_token: Some("channel-token".to_owned()),
            channel_secret: Some("channel-secret".to_owned()),
            api_base: Some("http://line.test".to_owned()),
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
    async fn push_payload_and_receipt() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({}),
        )]));
        let adapter = LineAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("U123", "hello line"))
            .await
            .expect("ok");
        assert_eq!(receipt, "");
        let req = &fake.requests()[0];
        assert_eq!(req.url, "http://line.test/v2/bot/message/push");
        assert_eq!(
            req.header_value("Authorization"),
            Some("Bearer channel-token")
        );
        let body = req.body_json().expect("json");
        assert_eq!(body["to"], "U123");
        assert_eq!(
            body["messages"],
            json!([{"type":"text","text":"hello line"}])
        );
    }

    #[tokio::test]
    async fn reply_token_stash_used_once_then_push() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({}))
        }));
        let adapter = LineAdapter::new(fake.clone(), cfg());
        let event = json!({
            "type": "message",
            "replyToken": "tok-1",
            "timestamp": 1767000000000_i64,
            "source": {"type": "user", "userId": "U123"},
            "message": {"type": "text", "id": "m1", "text": "question"}
        });
        adapter.ingest_event(&event).expect("ingest ok");
        let receipt = adapter
            .send(&outbound("U123", "answer"))
            .await
            .expect("reply ok");
        assert_eq!(receipt, "tok-1");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        assert!(reqs[0].url.ends_with("/reply"));
        let body = reqs[0].body_json().expect("json");
        assert_eq!(body["replyToken"], "tok-1");
        // The inbound event itself queued for the gateway loop.
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "question"
        );

        // Token is single-use: the next send pushes.
        let fake2 = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({}))
        }));
        drop(fake2);
        adapter
            .send(&outbound("U123", "follow up"))
            .await
            .expect("push ok");
        let reqs = fake.requests();
        assert!(
            reqs[1].url.ends_with("/push"),
            "second send must push: {}",
            reqs[1].url
        );
    }

    #[tokio::test]
    async fn reply_failure_falls_back_to_push() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(400, &json!({"message":"Invalid reply token"})),
            HttpResponse::json(200, &json!({})),
        ]));
        let adapter = LineAdapter::new(fake.clone(), cfg());
        let event = json!({
            "type": "message",
            "replyToken": "stale-tok",
            "source": {"type": "user", "userId": "U9"},
            "message": {"type": "text", "id": "m9", "text": "q"}
        });
        adapter.ingest_event(&event).expect("ok");
        let receipt = adapter
            .send(&outbound("U9", "a"))
            .await
            .expect("fallback ok");
        assert_eq!(receipt, "");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].url.ends_with("/reply"));
        assert!(reqs[1].url.ends_with("/push"));
    }

    #[tokio::test]
    async fn push_error_maps_to_platform_error() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            404,
            &json!({"message":"Bot not found"}),
        )]));
        let adapter = LineAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("U1", "x"))
            .await
            .expect_err("must fail");
        match err {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "line");
                assert!(message.contains("Bot not found"));
            }
            other => panic!("expected Platform, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn long_text_batches_at_most_five_per_call() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({}))
        }));
        let adapter = LineAdapter::new(fake.clone(), cfg());
        let long = "x".repeat(LINE_SAFE_BUBBLE_CHARS * 6);
        adapter.send(&outbound("U1", &long)).await.expect("ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        let first = reqs[0].body_json().expect("json");
        assert_eq!(first["messages"].as_array().expect("array").len(), 5);
        let second = reqs[1].body_json().expect("json");
        assert_eq!(second["messages"].as_array().expect("array").len(), 1);
    }

    #[test]
    fn parse_webhook_event_shapes() {
        let text_event = json!({
            "type": "message",
            "replyToken": "tok",
            "timestamp": 1767000000000_i64,
            "source": {"type": "group", "groupId": "G1", "userId": "U1"},
            "message": {"type": "text", "id": "m1", "text": "hello group"}
        });
        let msg = parse_webhook_event(&text_event)
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "line");
        assert_eq!(msg.chat_id, "G1");
        assert_eq!(msg.user_id, "U1");
        assert_eq!(msg.text, "hello group");
        assert_eq!(msg.message_id.as_deref(), Some("m1"));
        assert_eq!(msg.timestamp, 1767000000.0);

        let image_event = json!({
            "type": "message",
            "source": {"type": "user", "userId": "U2"},
            "message": {"type": "image", "id": "m2"}
        });
        let img = parse_webhook_event(&image_event)
            .expect("ok")
            .expect("marker");
        assert_eq!(img.text, "[image]");
        assert_eq!(img.chat_id, "U2");
        assert_eq!(img.user_id, "U2");

        // Lifecycle / non-message events are skipped.
        let follow = json!({"type":"follow","source":{"type":"user","userId":"U2"}});
        assert!(parse_webhook_event(&follow).expect("ok").is_none());
        // Missing source id is malformed, not a panic.
        let sourceless = json!({"type":"message","message":{"type":"text","text":"x"}});
        assert!(matches!(
            parse_webhook_event(&sourceless),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(parse_webhook_event(&Value::Null), Ok(None)));
    }

    #[test]
    fn line_signature_roundtrip_and_tamper() {
        let body = br#"{"events":[]}"#;
        let mut mac = HmacSha256::new_from_slice(b"channel-secret").expect("key ok");
        mac.update(body);
        let sig = base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes());
        assert!(verify_line_signature(body, "channel-secret", &sig));
        assert!(!verify_line_signature(body, "wrong-secret", &sig));
        assert!(!verify_line_signature(b"tampered", "channel-secret", &sig));
        assert!(!verify_line_signature(body, "", &sig));
        assert!(!verify_line_signature(body, "channel-secret", ""));
    }

    #[test]
    fn builders_match_python_caps() {
        let long = text_message(&"a".repeat(6000));
        let text = long["text"].as_str().expect("text");
        assert_eq!(text.chars().count(), LINE_PER_BUBBLE_CHARS);
        assert!(text.ends_with('…'));
        assert_eq!(
            build_loading_payload("U1", 7),
            Some(json!({"chatId":"U1","loadingSeconds":5}))
        );
        assert_eq!(build_loading_payload("C1", 30), None);
        assert_eq!(
            resolve_chat(&json!({"type":"room","roomId":"R1"})),
            ("R1".to_owned(), "room")
        );
        assert_eq!(
            resolve_chat(&json!({"type":"unknown"})),
            (String::new(), "dm")
        );
    }

    #[tokio::test]
    async fn unconfigured_line_adapter_unavailable() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = LineAdapter::new(fake.clone(), LineConfig::default());
        match adapter.send(&outbound("U1", "x")).await {
            Err(AdapterError::Unavailable(r)) => assert!(r.contains("LINE_CHANNEL_ACCESS_TOKEN")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);
    }
}
