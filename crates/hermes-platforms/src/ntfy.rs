//! ntfy adapter.
//!
//! Wire contract mirrors the Python adapter: publish is
//! `POST {server}/{topic}` with the raw UTF-8 body (4096-char cap),
//! `Content-Type: text/plain; charset=utf-8`, `X-Tags: hermes-agent`
//! echo tag, optional `X-Markdown: true`, and auth where a token
//! containing `:` becomes HTTP Basic and anything else Bearer.
//! Inbound stream events (`event == "message"`) normalise with the
//! topic as both chat and user id (ntfy has no authenticated user;
//! the publisher-controlled title is deliberately NOT identity).
//! The long-lived subscription stream loop is not ported — parsed
//! events queue via [`NtfyAdapter::ingest_event`] (see unresolved).

use crate::common::{
    Inbox, basic_auth_header, bearer_header, json_str, json_str_nonempty, malformed,
    platform_error, pseudo_hex12, resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, transport_error};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::Value;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Platform id for this adapter.
pub const PLATFORM: &str = "ntfy";

/// Default ntfy server (no port baked in beyond the URL default).
pub const DEFAULT_SERVER: &str = "https://ntfy.sh";

/// ntfy message body limit (characters, Python `MAX_MESSAGE_LENGTH`).
pub const MAX_MESSAGE_LENGTH: usize = 4096;

/// Echo tag added to outgoing messages for loop prevention.
pub const ECHO_TAG: &str = "hermes-agent";

/// Build the `Authorization` header for an ntfy token:
/// `user:pass` → Basic, anything else (trimmed) → Bearer, empty → none.
pub fn build_auth_header(token: &str) -> Option<String> {
    let token = token.trim();
    if token.is_empty() {
        return None;
    }
    if let Some((user, pass)) = token.split_once(':') {
        Some(basic_auth_header(user, pass))
    } else {
        Some(bearer_header(token))
    }
}

/// Build publish headers in Python's order: auth first, then the base
/// pair, then optional markdown.
pub fn publish_headers(token: &str, markdown: bool) -> Vec<(String, String)> {
    let mut headers = Vec::new();
    if let Some(auth) = build_auth_header(token) {
        headers.push(("Authorization".to_owned(), auth));
    }
    headers.push((
        "Content-Type".to_owned(),
        "text/plain; charset=utf-8".to_owned(),
    ));
    headers.push(("X-Tags".to_owned(), ECHO_TAG.to_owned()));
    if markdown {
        headers.push(("X-Markdown".to_owned(), "true".to_owned()));
    }
    headers
}

/// Truncate a message body to the ntfy character cap and encode UTF-8
/// (Python `_truncate_body`; truncation is by chars, not bytes).
pub fn truncate_body(message: &str) -> Vec<u8> {
    message
        .chars()
        .take(MAX_MESSAGE_LENGTH)
        .collect::<String>()
        .into_bytes()
}

/// ntfy adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct NtfyConfig {
    /// Server base URL (`NTFY_SERVER_URL`, default `https://ntfy.sh`).
    pub server: Option<String>,
    /// Subscribe topic (`NTFY_TOPIC`); also the default publish topic.
    pub topic: Option<String>,
    /// Publish topic override (`NTFY_PUBLISH_TOPIC`).
    pub publish_topic: Option<String>,
    /// Auth token (`NTFY_TOKEN`): Bearer token or `user:pass`.
    pub token: Option<String>,
    /// Send `X-Markdown: true` on publish.
    pub markdown: bool,
}

impl NtfyConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            server: Some(resolve_setting(None, "NTFY_SERVER_URL", DEFAULT_SERVER)),
            topic: Some(resolve_setting(None, "NTFY_TOPIC", "")),
            publish_topic: Some(resolve_setting(None, "NTFY_PUBLISH_TOPIC", "")),
            token: Some(resolve_setting(None, "NTFY_TOKEN", "")),
            markdown: false,
        }
    }

    fn server(&self) -> String {
        trim_base_url(&resolve_setting(
            self.server.as_deref(),
            "NTFY_SERVER_URL",
            DEFAULT_SERVER,
        ))
    }

    fn topic(&self) -> String {
        resolve_setting(self.topic.as_deref(), "NTFY_TOPIC", "")
    }

    fn publish_topic(&self) -> String {
        let explicit = resolve_setting(self.publish_topic.as_deref(), "NTFY_PUBLISH_TOPIC", "");
        if explicit.is_empty() {
            self.topic()
        } else {
            explicit
        }
    }

    fn token(&self) -> String {
        resolve_setting(self.token.as_deref(), "NTFY_TOKEN", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.topic().is_empty() && self.publish_topic().is_empty() {
            Some("NTFY_TOPIC is not set".to_owned())
        } else {
            None
        }
    }
}

/// Normalise one ntfy stream event (Python `_on_message`).
///
/// Returns `Ok(None)` for non-message events, echo-tagged own messages,
/// and empty bodies; `Err(Malformed)` only for non-object payloads.
/// `user_id` is fixed to the topic — the publisher-controlled `title`
/// field is never used as identity.
pub fn parse_stream_event(
    event: &Value,
    fallback_topic: &str,
) -> Result<Option<InboundMessage>, AdapterError> {
    if !event.is_object() {
        return Err(malformed(PLATFORM, "ntfy event is not an object"));
    }
    if json_str(event, "event") != "message" {
        return Ok(None);
    }
    let tags = event.get("tags").and_then(Value::as_array);
    if tags.is_some_and(|t| t.iter().any(|v| v.as_str() == Some(ECHO_TAG))) {
        return Ok(None);
    }
    let text = json_str(event, "message").trim().to_owned();
    if text.is_empty() {
        return Ok(None);
    }
    let topic = json_str_nonempty(event, "topic").unwrap_or_else(|| fallback_topic.to_owned());
    if topic.is_empty() {
        return Err(malformed(PLATFORM, "ntfy message event missing topic"));
    }
    let message_id = json_str_nonempty(event, "id").or_else(|| Some(pseudo_hex12()));
    let timestamp = event
        .get("time")
        .and_then(Value::as_f64)
        .filter(|t| *t > 0.0)
        .unwrap_or_else(crate::common::now_unix_secs);
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: topic.clone(),
        user_id: topic,
        text,
        message_id,
        timestamp,
    }))
}

/// ntfy adapter implementing the frozen F3a contract.
pub struct NtfyAdapter {
    transport: Arc<dyn HttpTransport>,
    config: NtfyConfig,
    inbox: Arc<Inbox>,
    closed: AtomicBool,
}

impl NtfyAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: NtfyConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one stream event and queue it when dispatchable.
    pub fn ingest_event(&self, event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        let fallback = self.config.topic();
        let parsed = parse_stream_event(event, &fallback)?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    /// Number of queued inbound messages awaiting `next_inbound`.
    pub fn queued_len(&self) -> usize {
        self.inbox.len()
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for NtfyAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "ntfy adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        // chat_id on ntfy outbound is a topic override (Python uses
        // chat_id as the publish topic when no publish_topic config).
        let topic = if msg.chat_id.is_empty() {
            self.config.publish_topic()
        } else {
            msg.chat_id.clone()
        };
        if topic.is_empty() {
            return Err(AdapterError::Unavailable(
                "NTFY_TOPIC is not set".to_owned(),
            ));
        }
        let url = format!("{}/{topic}", self.config.server());
        let mut req = HttpRequest::new("POST", url);
        for (k, v) in publish_headers(&self.config.token(), self.config.markdown) {
            req = req.header(&k, v);
        }
        // truncate_body returns bytes; header already set above, so set
        // the body field directly instead of text_body (which would add
        // a second Content-Type).
        req.body = truncate_body(&msg.text);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        if resp.status >= 300 {
            let body = resp.text_lossy();
            let excerpt: String = body.chars().take(200).collect();
            return Err(platform_error(
                PLATFORM,
                format!("HTTP {}: {}", resp.status, excerpt),
            ));
        }
        // Receipt: server id when present, else 12-hex fallback (Python).
        let receipt = resp
            .json_value()
            .ok()
            .and_then(|v| v.get("id").and_then(Value::as_str).map(ToOwned::to_owned))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(pseudo_hex12);
        Ok(receipt)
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
    use crate::transport::{FakeTransport, HttpResponse};
    use serde_json::json;

    fn cfg() -> NtfyConfig {
        NtfyConfig {
            server: Some("https://ntfy.test".to_owned()),
            topic: Some("hermes-alerts".to_owned()),
            publish_topic: None,
            token: Some("tk-abc".to_owned()),
            markdown: false,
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
    async fn publish_posts_raw_body_with_echo_headers_and_returns_id() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"id": "srv-1", "topic": "hermes-alerts"}),
        )]));
        let adapter = NtfyAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("", "deploy finished"))
            .await
            .expect("ok");
        assert_eq!(receipt, "srv-1");
        let req = &fake.requests()[0];
        assert_eq!(req.method, "POST");
        assert_eq!(req.url, "https://ntfy.test/hermes-alerts");
        assert_eq!(req.body_text(), "deploy finished");
        assert_eq!(req.header_value("Authorization"), Some("Bearer tk-abc"));
        assert_eq!(
            req.header_value("Content-Type"),
            Some("text/plain; charset=utf-8")
        );
        assert_eq!(req.header_value("X-Tags"), Some("hermes-agent"));
        assert_eq!(req.header_value("X-Markdown"), None);
        // Header order: auth first, base pair next (Python pins this).
        let names: Vec<&str> = req.headers.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["Authorization", "Content-Type", "X-Tags"]);
    }

    #[tokio::test]
    async fn userpass_token_becomes_basic_and_markdown_flag_set() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"id": "x"}))
        }));
        let mut config = cfg();
        config.token = Some("alice:s3cret".to_owned());
        config.markdown = true;
        let adapter = NtfyAdapter::new(fake.clone(), config);
        adapter.send(&outbound("", "**bold**")).await.expect("ok");
        let req = &fake.requests()[0];
        assert_eq!(
            req.header_value("Authorization"),
            Some("Basic YWxpY2U6czNjcmV0")
        );
        assert_eq!(req.header_value("X-Markdown"), Some("true"));
    }

    #[tokio::test]
    async fn chat_id_overrides_publish_topic_and_body_truncates() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"id": "x"}))
        }));
        let adapter = NtfyAdapter::new(fake.clone(), cfg());
        let long = "é".repeat(MAX_MESSAGE_LENGTH + 500);
        adapter
            .send(&outbound("other-topic", &long))
            .await
            .expect("ok");
        let req = &fake.requests()[0];
        assert_eq!(req.url, "https://ntfy.test/other-topic");
        assert_eq!(req.body_text().chars().count(), MAX_MESSAGE_LENGTH);
    }

    #[tokio::test]
    async fn http_error_and_missing_topic_map_to_errors() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::text(
            403,
            "forbidden: bad token",
        )]));
        let adapter = NtfyAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("", "x"))
            .await
            .expect_err("403 fails");
        assert!(
            matches!(err, AdapterError::Platform { .. }) && err.to_string().contains("forbidden")
        );

        let bare = NtfyAdapter::new(fake.clone(), NtfyConfig::default());
        match bare.send(&outbound("", "x")).await {
            Err(AdapterError::Unavailable(r)) => assert!(r.contains("NTFY_TOPIC")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn missing_id_in_response_falls_back_to_12hex() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::text(
            200, "ok",
        )]));
        let adapter = NtfyAdapter::new(fake.clone(), cfg());
        let receipt = adapter.send(&outbound("", "x")).await.expect("ok");
        assert_eq!(receipt.len(), 12);
        assert!(receipt.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn parse_stream_event_rules() {
        let event = json!({
            "event": "message", "id": "m1", "time": 1767000000_i64,
            "topic": "hermes-alerts", "title": "Deploy",
            "message": "build done", "tags": ["rocket"]
        });
        let msg = parse_stream_event(&event, "fallback")
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "ntfy");
        assert_eq!(msg.chat_id, "hermes-alerts");
        assert_eq!(
            msg.user_id, "hermes-alerts",
            "title must never become identity"
        );
        assert_eq!(msg.text, "build done");
        assert_eq!(msg.message_id.as_deref(), Some("m1"));
        assert_eq!(msg.timestamp, 1767000000.0);

        // Echo-tagged own messages and keepalives are dropped.
        let echo = json!({"event":"message","topic":"t","message":"mine","tags":["hermes-agent"],"id":"e1"});
        assert!(parse_stream_event(&echo, "").expect("ok").is_none());
        let keepalive = json!({"event":"keepalive","topic":"t"});
        assert!(parse_stream_event(&keepalive, "").expect("ok").is_none());
        // Empty body dropped; missing topic with no fallback is malformed.
        let empty = json!({"event":"message","topic":"t","message":"  ","id":"e2"});
        assert!(parse_stream_event(&empty, "").expect("ok").is_none());
        let no_topic = json!({"event":"message","message":"x","id":"e3"});
        assert!(matches!(
            parse_stream_event(&no_topic, ""),
            Err(AdapterError::Malformed { .. })
        ));
        // Fallback topic used when the event omits it.
        let fb = parse_stream_event(
            &json!({"event":"message","message":"x","id":"e4"}),
            "fb-topic",
        )
        .expect("ok")
        .expect("dispatchable");
        assert_eq!(fb.chat_id, "fb-topic");
        // Non-object payloads are malformed, never panics.
        assert!(matches!(
            parse_stream_event(&json!("junk"), ""),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_stream_event(&Value::Null, ""),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn auth_header_variants() {
        assert_eq!(build_auth_header(""), None);
        assert_eq!(build_auth_header("  "), None);
        assert_eq!(build_auth_header("tok"), Some("Bearer tok".to_owned()));
        assert_eq!(build_auth_header("  tok\n"), Some("Bearer tok".to_owned()));
        assert_eq!(
            build_auth_header("user:pass"),
            Some("Basic dXNlcjpwYXNz".to_owned())
        );
    }

    #[tokio::test]
    async fn ingest_queues_stream_events() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = NtfyAdapter::new(fake, cfg());
        let event = json!({"event":"message","id":"m9","topic":"hermes-alerts","message":"ping"});
        let queued = adapter.ingest_event(&event).expect("ok").expect("queued");
        assert_eq!(queued.text, "ping");
        assert_eq!(adapter.next_inbound().await.expect("inbound").text, "ping");
    }
}
