//! Photon (iMessage via spectrum-ts sidecar) adapter.
//!
//! The Node spectrum-ts sidecar stays external; this adapter keeps its
//! HTTP contract byte-compatible with the Python adapter: bearer-ish
//! `X-Hermes-Sidecar-Token` header, `POST /send`
//! (`spaceId`/`text`/`format`), `POST /send-poll`, `POST /send-richlink`,
//! `POST /send-attachment`, `POST /typing`, and NDJSON inbound events
//! shaped `{messageId, space:{id,type,phone}, sender:{id},
//! content:{type,…}, timestamp}`. Base URL and token come from config /
//! `PHOTON_SIDECAR_URL` and `PHOTON_SIDECAR_TOKEN`. Rich-link routing,
//! poll clarify flow, attachment downloading and the inbound stream
//! loop are not ported (see unresolved); text send, attachment/poll
//! builders, and inbound normalisation are.

use crate::common::{
    Inbox, json_str, json_str_nonempty, malformed, now_unix_secs, parse_iso8601_secs,
    resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Platform id for this adapter.
pub const PLATFORM: &str = "photon";

/// Sidecar header carrying the shared sidecar token (Python `_sidecar_headers`).
pub const SIDECAR_TOKEN_HEADER: &str = "X-Hermes-Sidecar-Token";

/// Outbound text cap (Python `_MAX_MESSAGE_LENGTH = 8000`).
pub const MAX_MESSAGE_LENGTH: usize = 8000;

/// Photon adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct PhotonConfig {
    /// Sidecar base URL (`PHOTON_SIDECAR_URL`).
    pub sidecar_url: Option<String>,
    /// Shared sidecar token (`PHOTON_SIDECAR_TOKEN`).
    pub sidecar_token: Option<String>,
    /// Include `"format":"markdown"` in `/send` bodies (Python default on).
    pub markdown: bool,
}

impl PhotonConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            sidecar_url: Some(resolve_setting(None, "PHOTON_SIDECAR_URL", "")),
            sidecar_token: Some(resolve_setting(None, "PHOTON_SIDECAR_TOKEN", "")),
            markdown: true,
        }
    }

    fn base_url(&self) -> String {
        trim_base_url(&resolve_setting(
            self.sidecar_url.as_deref(),
            "PHOTON_SIDECAR_URL",
            "",
        ))
    }

    fn token(&self) -> String {
        resolve_setting(self.sidecar_token.as_deref(), "PHOTON_SIDECAR_TOKEN", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.base_url().is_empty() {
            Some("PHOTON_SIDECAR_URL is not set".to_owned())
        } else if self.token().is_empty() {
            Some("PHOTON_SIDECAR_TOKEN is not set".to_owned())
        } else {
            None
        }
    }
}

/// Build a `/send` body (Python `_sidecar_send`): `spaceId`, `text`,
/// plus `format: "markdown"` only when markdown is enabled.
pub fn build_send_body(space_id: &str, text: &str, markdown: bool) -> Value {
    let mut body = json!({ "spaceId": space_id, "text": text });
    if markdown {
        body["format"] = json!("markdown");
    }
    body
}

/// Build a `/send-richlink` body.
pub fn build_richlink_body(space_id: &str, url: &str) -> Value {
    json!({ "spaceId": space_id, "url": url })
}

/// Build a `/send-poll` body (Python `_sidecar_send_poll`): blank
/// options dropped, title truncated; `Err` mirrors Python's failures.
pub fn build_poll_body(
    space_id: &str,
    title: &str,
    options: &[&str],
) -> Result<Value, AdapterError> {
    let opts: Vec<String> = options
        .iter()
        .map(|o| o.trim().to_owned())
        .filter(|o| !o.is_empty())
        .collect();
    if title.trim().is_empty() {
        return Err(malformed(PLATFORM, "poll title is required"));
    }
    if opts.len() < 2 {
        return Err(malformed(PLATFORM, "poll needs at least two options"));
    }
    let truncated: String = title.trim().chars().take(MAX_MESSAGE_LENGTH).collect();
    Ok(json!({ "spaceId": space_id, "title": truncated, "options": opts }))
}

/// Build a `/send-attachment` body (Python `_attachment_body`): `kind`
/// is `voice` only for voice, else `attachment`; optional keys present
/// only when supplied.
pub fn build_attachment_body(
    space_id: &str,
    path: &str,
    kind: &str,
    name: Option<&str>,
    mime_type: Option<&str>,
    caption: Option<&str>,
) -> Value {
    let mut body = json!({
        "spaceId": space_id,
        "path": path,
        "kind": if kind == "voice" { "voice" } else { "attachment" },
    });
    if let Some(n) = name.filter(|s| !s.is_empty()) {
        body["name"] = json!(n);
    }
    if let Some(m) = mime_type.filter(|s| !s.is_empty()) {
        body["mimeType"] = json!(m);
    }
    if let Some(c) = caption.filter(|s| !s.is_empty()) {
        body["caption"] = json!(c);
    }
    body
}

/// Build a `/typing` body.
pub fn build_typing_body(space_id: &str, state: &str) -> Value {
    json!({ "spaceId": space_id, "state": state })
}

/// Normalise one sidecar inbound event (Python `_dispatch_inbound`
/// text/reaction paths).
///
/// Returns `Ok(None)` for read receipts, reactions to messages we did
/// not send (when `sent_ids` supplied), the U+FFFC attachment
/// placeholder, and unknown content types without text; `Err(Malformed)`
/// when `space.id` is missing. A `reply` content wrapper is unwrapped
/// to its inner content (the quoted target is not representable in the
/// F3a inbound shape and is dropped — see unresolved).
pub fn parse_inbound_event(
    event: &Value,
    sent_ids: Option<&std::collections::HashSet<String>>,
) -> Result<Option<InboundMessage>, AdapterError> {
    if !event.is_object() {
        return Err(malformed(PLATFORM, "inbound event is not an object"));
    }
    let space = event.get("space").cloned().unwrap_or(Value::Null);
    let space_id = json_str_nonempty(&space, "id")
        .ok_or_else(|| malformed(PLATFORM, "inbound event missing space.id"))?;
    let sender = event.get("sender").cloned().unwrap_or(Value::Null);
    let sender_id = json_str_nonempty(&sender, "id")
        .or_else(|| json_str_nonempty(&space, "phone"))
        .unwrap_or_else(|| space_id.clone());
    let mut content = event.get("content").cloned().unwrap_or(Value::Null);
    // Threaded-reply unwrap (spectrum 12.x `reply` wrapper).
    if json_str(&content, "type") == "reply"
        && let Some(inner) = content.get("content").filter(|v| v.is_object())
    {
        let inner_type = json_str(inner, "type");
        if !inner_type.is_empty() && inner_type != "unknown" {
            content = inner.clone();
        }
    }
    let ctype = json_str(&content, "type").to_owned();
    let message_id = json_str_nonempty(event, "messageId");
    let timestamp = parse_iso8601_secs(json_str(event, "timestamp")).unwrap_or_else(now_unix_secs);
    let base = |text: String| InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: space_id.clone(),
        user_id: sender_id.clone(),
        text,
        message_id: message_id.clone(),
        timestamp,
    };
    match ctype.as_str() {
        "read" | "read_receipt" => Ok(None),
        "reaction" => {
            let target = json_str_nonempty(&content, "targetMessageId");
            let ours = json_str(&content, "targetDirection") == "outbound"
                || target
                    .as_ref()
                    .and_then(|t| sent_ids.map(|s| s.contains(t)))
                    .unwrap_or(false);
            if !ours {
                return Ok(None);
            }
            let emoji = json_str(&content, "emoji");
            Ok(Some(base(format!("reaction:added:{emoji}"))))
        }
        "text" => {
            let text = json_str(&content, "text");
            if text.trim() == "\u{fffc}" {
                return Ok(None); // attachment placeholder, wait for the real thing
            }
            Ok(Some(base(text.to_owned())))
        }
        "attachment" | "voice" => Ok(Some(base(format!("[{ctype}]")))),
        other => {
            if other.is_empty() {
                Err(malformed(PLATFORM, "inbound event missing content.type"))
            } else {
                Ok(Some(base(format!("[{other}]"))))
            }
        }
    }
}

/// Photon adapter implementing the frozen F3a contract over the
/// spectrum-ts sidecar HTTP contract.
pub struct PhotonAdapter {
    transport: Arc<dyn HttpTransport>,
    config: PhotonConfig,
    inbox: Arc<Inbox>,
    sent_ids: std::sync::Mutex<std::collections::HashSet<String>>,
    closed: AtomicBool,
}

impl PhotonAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: PhotonConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            sent_ids: std::sync::Mutex::new(std::collections::HashSet::new()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Remember a sent message id (reaction gating parity).
    pub fn record_sent(&self, message_id: &str) {
        self.sent_ids
            .lock()
            .expect("lock")
            .insert(message_id.to_owned());
    }

    /// Normalise one inbound sidecar event and queue it when dispatchable.
    pub fn ingest_event(&self, event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        let sent = self.sent_ids.lock().expect("lock");
        let parsed = parse_inbound_event(event, Some(&sent))?;
        drop(sent);
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    async fn post(&self, path: &str, body: &Value) -> Result<Value, AdapterError> {
        let url = format!("{}{path}", self.config.base_url());
        let req = HttpRequest::new("POST", &url)
            .header(SIDECAR_TOKEN_HEADER, self.config.token())
            .json(body);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        resp.json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid sidecar response: {e}")))
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for PhotonAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "photon adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        let text: String = msg.text.chars().take(MAX_MESSAGE_LENGTH).collect();
        let body = build_send_body(&msg.chat_id, &text, self.config.markdown);
        let data = self.post("/send", &body).await?;
        let message_id = data
            .get("messageId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !message_id.is_empty() {
            self.record_sent(&message_id);
        }
        Ok(message_id)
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
    use std::collections::HashSet;

    fn cfg() -> PhotonConfig {
        PhotonConfig {
            sidecar_url: Some("http://sidecar.test".to_owned()),
            sidecar_token: Some("tok-1".to_owned()),
            markdown: true,
        }
    }

    fn outbound(text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: "space-1".to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_posts_markdown_body_with_sidecar_token() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"messageId": "pm-1"}),
        )]));
        let adapter = PhotonAdapter::new(fake.clone(), cfg());
        let receipt = adapter.send(&outbound("hello photon")).await.expect("ok");
        assert_eq!(receipt, "pm-1");
        let req = &fake.requests()[0];
        assert_eq!(req.url, "http://sidecar.test/send");
        assert_eq!(req.header_value(SIDECAR_TOKEN_HEADER), Some("tok-1"));
        assert_eq!(
            req.body_json().expect("json"),
            json!({"spaceId":"space-1","text":"hello photon","format":"markdown"})
        );
    }

    #[tokio::test]
    async fn markdown_disabled_omits_format_key() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"messageId": "pm-2"}))
        }));
        let mut config = cfg();
        config.markdown = false;
        let adapter = PhotonAdapter::new(fake.clone(), config);
        adapter.send(&outbound("plain")).await.expect("ok");
        let body = fake.requests()[0].body_json().expect("json");
        assert!(body.get("format").is_none());
    }

    #[tokio::test]
    async fn sidecar_error_and_unconfigured_paths() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::text(
            502,
            "sidecar down",
        )]));
        let adapter = PhotonAdapter::new(fake.clone(), cfg());
        let err = adapter.send(&outbound("x")).await.expect_err("502 fails");
        assert!(
            matches!(err, AdapterError::Platform { .. })
                && err.to_string().contains("sidecar down")
        );

        let bare = PhotonAdapter::new(fake.clone(), PhotonConfig::default());
        match bare.send(&outbound("x")).await {
            Err(AdapterError::Unavailable(r)) => assert!(r.contains("PHOTON_SIDECAR_URL")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }

    #[test]
    fn builders_match_python_shapes() {
        assert_eq!(
            build_attachment_body(
                "s1",
                "/tmp/a.m4a",
                "voice",
                None,
                Some("audio/mp4"),
                Some("cap")
            ),
            json!({"spaceId":"s1","path":"/tmp/a.m4a","kind":"voice","mimeType":"audio/mp4","caption":"cap"})
        );
        assert_eq!(
            build_attachment_body("s1", "/tmp/a.pdf", "document", Some("a.pdf"), None, None),
            json!({"spaceId":"s1","path":"/tmp/a.pdf","kind":"attachment","name":"a.pdf"})
        );
        assert_eq!(
            build_poll_body("s1", "Lunch?", &[" pizza ", "", "sushi"]).expect("ok"),
            json!({"spaceId":"s1","title":"Lunch?","options":["pizza","sushi"]})
        );
        assert!(matches!(
            build_poll_body("s1", "", &["a", "b"]),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            build_poll_body("s1", "T?", &["only"]),
            Err(AdapterError::Malformed { .. })
        ));
        assert_eq!(
            build_richlink_body("s1", "https://x.test"),
            json!({"spaceId":"s1","url":"https://x.test"})
        );
        assert_eq!(
            build_typing_body("s1", "start"),
            json!({"spaceId":"s1","state":"start"})
        );
    }

    fn text_event(text: &str) -> Value {
        json!({
            "messageId": "im-1",
            "space": {"id": "space-1", "type": "dm", "phone": "+1555"},
            "sender": {"id": "user-1"},
            "content": {"type": "text", "text": text},
            "timestamp": "2026-01-02T03:04:05Z"
        })
    }

    #[test]
    fn parse_inbound_text_and_reply_unwrap() {
        let msg = parse_inbound_event(&text_event("hi photon"), None)
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "photon");
        assert_eq!(msg.chat_id, "space-1");
        assert_eq!(msg.user_id, "user-1");
        assert_eq!(msg.text, "hi photon");
        assert_eq!(msg.message_id.as_deref(), Some("im-1"));
        assert_eq!(msg.timestamp, 1_767_323_045.0);

        let reply = json!({
            "messageId": "im-2",
            "space": {"id": "space-1"},
            "sender": {"id": "user-1"},
            "content": {"type": "reply", "targetMessageId": "im-0",
                        "content": {"type": "text", "text": "threaded reply"}}
        });
        let msg2 = parse_inbound_event(&reply, None)
            .expect("ok")
            .expect("unwrapped");
        assert_eq!(msg2.text, "threaded reply");
    }

    #[test]
    fn parse_inbound_filters_and_malformed() {
        // Read receipts are presence signals, not user turns.
        let read = json!({
            "space": {"id": "s1"}, "content": {"type": "read", "targetMessageId": "x"}
        });
        assert!(parse_inbound_event(&read, None).expect("ok").is_none());
        // U+FFFC placeholder waits for the attachment event.
        assert!(
            parse_inbound_event(&text_event("\u{fffc}"), None)
                .expect("ok")
                .is_none()
        );
        // Reaction to a message we did not send is dropped; ours becomes text.
        let reaction = json!({
            "space": {"id": "s1"}, "sender": {"id": "u1"},
            "content": {"type": "reaction", "emoji": "👍", "targetMessageId": "im-9"}
        });
        assert!(
            parse_inbound_event(&reaction, Some(&HashSet::new()))
                .expect("ok")
                .is_none()
        );
        let mut sent = HashSet::new();
        sent.insert("im-9".to_owned());
        let ours = parse_inbound_event(&reaction, Some(&sent))
            .expect("ok")
            .expect("reactable");
        assert_eq!(ours.text, "reaction:added:👍");
        // Missing space.id and non-objects are malformed, never panics.
        let no_space = json!({"content": {"type": "text", "text": "x"}});
        assert!(matches!(
            parse_inbound_event(&no_space, None),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_inbound_event(&json!("junk"), None),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_inbound_event(&Value::Null, None),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[tokio::test]
    async fn ingest_queues_and_sent_ids_gate_reactions() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = PhotonAdapter::new(fake, cfg());
        adapter.record_sent("im-9");
        let reaction = json!({
            "space": {"id": "s1"}, "sender": {"id": "u1"},
            "content": {"type": "reaction", "emoji": "❤️", "targetMessageId": "im-9"}
        });
        let queued = adapter
            .ingest_event(&reaction)
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "reaction:added:❤️");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "reaction:added:❤️"
        );
    }
}
