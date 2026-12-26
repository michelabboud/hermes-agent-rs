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
use crate::transport::{HttpRequest, HttpTransport, ensure_success, lines, transport_error};
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Platform id for this adapter.
pub const PLATFORM: &str = "photon";

/// Sidecar header carrying the shared sidecar token (Python `_sidecar_headers`).
pub const SIDECAR_TOKEN_HEADER: &str = "X-Hermes-Sidecar-Token";

/// Outbound text cap (Python `_MAX_MESSAGE_LENGTH = 8000`).
pub const MAX_MESSAGE_LENGTH: usize = 8000;

/// Maximum NDJSON inbound frame size (1 MiB for text plan).
const INBOUND_MAX_LINE_BYTES: usize = 1024 * 1024;
/// Per-read idle timeout for the inbound NDJSON stream.
const INBOUND_IDLE_TIMEOUT: Duration = Duration::from_secs(90);
/// Initial reconnect delay (seconds) on transient stream failure/EOF.
const BACKOFF_INITIAL_SECS: u64 = 1;
/// Maximum reconnect delay (seconds).
const BACKOFF_MAX_SECS: u64 = 30;
/// Bounded capacity for the typed event queue.
const EVENT_QUEUE_CAPACITY: usize = 1000;
/// Bounded capacity for inbound message-id deduplication.
const SEEN_IDS_CAPACITY: usize = 2048;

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

struct EventQueue {
    state: Mutex<EventQueueState>,
    capacity: usize,
    changed: tokio::sync::Notify,
}

struct EventQueueState {
    queue: VecDeque<Event>,
    closed: bool,
}

impl EventQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(EventQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            capacity: capacity.max(1),
            changed: tokio::sync::Notify::new(),
        }
    }

    fn push(&self, event: Event) -> bool {
        {
            let mut state = self.state.lock().expect("event queue lock");
            if state.closed {
                return false;
            }
            while state.queue.len() >= self.capacity {
                state.queue.pop_front();
            }
            state.queue.push_back(event);
        }
        self.changed.notify_one();
        true
    }

    async fn next(&self) -> Option<Event> {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            {
                let mut state = self.state.lock().expect("event queue lock");
                if let Some(event) = state.queue.pop_front() {
                    return Some(event);
                }
                if state.closed {
                    return None;
                }
            }
            notified.await;
        }
    }

    fn close(&self) {
        {
            let mut state = self.state.lock().expect("event queue lock");
            state.closed = true;
        }
        self.changed.notify_waiters();
    }

    fn clear(&self) {
        self.state.lock().expect("event queue lock").queue.clear();
    }
}

#[derive(Default)]
struct SeenIds {
    set: HashSet<String>,
    order: VecDeque<String>,
}

impl SeenIds {
    /// Record `id`; returns `false` if already seen.
    fn insert(&mut self, id: &str) -> bool {
        if self.set.contains(id) {
            return false;
        }
        if self.order.len() >= SEEN_IDS_CAPACITY
            && let Some(oldest) = self.order.pop_front()
        {
            self.set.remove(&oldest);
        }
        let owned = id.to_owned();
        self.order.push_back(owned.clone());
        self.set.insert(owned);
        true
    }
}

fn space_kind(event: &Value) -> Kind {
    match event
        .get("space")
        .map(|s| json_str(s, "type").trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("group") | Some("channel") | Some("room") => Kind::Group,
        _ => Kind::Dm,
    }
}

fn build_event(raw: &Value, msg: InboundMessage) -> Event {
    let kind = space_kind(raw);
    let chat = msg.chat_id.clone();
    let event_id = match &msg.message_id {
        Some(id) if !id.is_empty() => id.clone(),
        _ => Event::legacy(msg.clone()).event_id,
    };
    Event {
        msg,
        route: Route {
            chat,
            kind,
            thread: None,
            scope: None,
        },
        event_id,
        files: Vec::new(),
        addressed: true,
        callback: None,
        bot: false,
    }
}

fn build_inbound_url(base: &reqwest::Url) -> Result<reqwest::Url, &'static str> {
    let mut url = base.clone();
    {
        let mut path = url
            .path_segments_mut()
            .map_err(|_| "stream url cannot be a base")?;
        path.pop_if_empty();
        path.push("inbound");
    }
    Ok(url)
}

enum StreamOutcome {
    Eof,
    Unauthorized,
    Retry(String),
}

/// Photon adapter implementing the frozen F3a contract over the
/// spectrum-ts sidecar HTTP contract.
pub struct PhotonAdapter {
    transport: Arc<dyn HttpTransport>,
    config: PhotonConfig,
    inbox: Arc<Inbox>,
    events: Arc<EventQueue>,
    sent_ids: Mutex<HashSet<String>>,
    seen_ids: Mutex<SeenIds>,
    closed: AtomicBool,
}

impl PhotonAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: PhotonConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            sent_ids: Mutex::new(HashSet::new()),
            seen_ids: Mutex::new(SeenIds::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Remember a sent message id (echo filtering and reaction gating parity).
    pub fn record_sent(&self, message_id: &str) {
        self.sent_ids
            .lock()
            .expect("lock")
            .insert(message_id.to_owned());
    }

    /// Normalise one inbound sidecar event and queue it when dispatchable.
    ///
    /// Drops echoes whose `messageId` was recorded via [`Self::record_sent`]
    /// and duplicate inbound `messageId`s seen previously.
    pub fn ingest_event(&self, event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let parsed = {
            let sent = self.sent_ids.lock().expect("lock");
            if let Some(mid) = json_str_nonempty(event, "messageId")
                && sent.contains(&mid)
            {
                return Ok(None);
            }
            parse_inbound_event(event, Some(&sent))?
        };
        let Some(msg) = parsed else {
            return Ok(None);
        };
        if let Some(mid) = msg.message_id.as_deref().filter(|s| !s.is_empty())
            && !self.seen_ids.lock().expect("lock").insert(mid)
        {
            return Ok(None);
        }
        let event_out = build_event(event, msg.clone());
        if self.inbox.push(msg.clone()) {
            self.events.push(event_out);
        }
        Ok(Some(msg))
    }

    /// Stream NDJSON inbound events from `{sidecar_url}/inbound` until
    /// closed or refused with HTTP 401.
    ///
    /// Validates `sidecar_url` with [`lines::trusted_stream_url`], enforces
    /// a 1 MiB line cap and 90 s per-read idle timeout, and reconnects on
    /// transient errors/EOF with exponential backoff (1 -> 2 -> 4 -> 8 ->
    /// 16 -> 30 s max). HTTP 401 is treated as a terminal credential refusal
    /// that closes the queues and exits without logging the token.
    pub async fn run_inbound_loop(self: &Arc<Self>) {
        if let Some(reason) = self.config.unavailable_reason() {
            eprintln!("hermes-agent gateway: photon inbound unavailable: {reason}");
            self.close_queues();
            return;
        }
        let base_raw = self.config.base_url();
        let base_url = match lines::trusted_stream_url(&base_raw) {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: photon inbound refused: {reason}");
                self.close_queues();
                return;
            }
        };
        let inbound_url = match build_inbound_url(&base_url) {
            Ok(url) => url,
            Err(reason) => {
                eprintln!("hermes-agent gateway: photon inbound refused: {reason}");
                self.close_queues();
                return;
            }
        };
        let token = self.config.token();

        let mut delay_secs = BACKOFF_INITIAL_SECS;
        let mut last_error: Option<String> = None;
        loop {
            if self.closed.load(Ordering::Relaxed) {
                break;
            }
            match self
                .inbound_once(
                    inbound_url.as_str(),
                    &token,
                    &mut delay_secs,
                    &mut last_error,
                )
                .await
            {
                StreamOutcome::Unauthorized => {
                    eprintln!(
                        "hermes-agent gateway: photon inbound refused (HTTP 401): check sidecar token"
                    );
                    self.close_queues();
                    break;
                }
                StreamOutcome::Eof => {
                    if self.closed.load(Ordering::Relaxed) {
                        break;
                    }
                }
                StreamOutcome::Retry(detail) => {
                    if self.closed.load(Ordering::Relaxed) {
                        break;
                    }
                    if last_error.as_deref() != Some(detail.as_str()) {
                        eprintln!("hermes-agent gateway: photon inbound error: {detail}");
                        last_error = Some(detail);
                    }
                }
            }
            if self.closed.load(Ordering::Relaxed) {
                break;
            }
            tokio::time::sleep(Duration::from_secs(delay_secs)).await;
            delay_secs = (delay_secs * 2).min(BACKOFF_MAX_SECS);
        }
    }

    async fn inbound_once(
        &self,
        inbound_url: &str,
        token: &str,
        delay_secs: &mut u64,
        last_error: &mut Option<String>,
    ) -> StreamOutcome {
        let req = HttpRequest::new("GET", inbound_url).header(SIDECAR_TOKEN_HEADER, token);
        let mut stream = match lines::open(req, INBOUND_IDLE_TIMEOUT, INBOUND_MAX_LINE_BYTES).await
        {
            Ok(stream) => stream,
            Err(err) => return StreamOutcome::Retry(transport_error(PLATFORM, &err).to_string()),
        };
        let status = stream.status();
        if status == 401 {
            return StreamOutcome::Unauthorized;
        }
        if !(200..300).contains(&status) {
            return StreamOutcome::Retry(format!("sidecar /inbound returned HTTP {status}"));
        }
        while !self.closed.load(Ordering::Relaxed) {
            match stream.next().await {
                Ok(Some(raw_line)) => {
                    *delay_secs = BACKOFF_INITIAL_SECS;
                    *last_error = None;
                    let Ok(line) = std::str::from_utf8(&raw_line) else {
                        continue;
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
                        continue;
                    };
                    let _ = self.ingest_event(&value);
                }
                Ok(None) => return StreamOutcome::Eof,
                Err(err) => {
                    return StreamOutcome::Retry(transport_error(PLATFORM, &err).to_string());
                }
            }
        }
        StreamOutcome::Eof
    }

    fn close_queues(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.events.close();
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

    async fn next_event(&self) -> Option<Event> {
        while let Some(event) = self.events.next().await {
            if !event.msg.timestamp.is_finite() {
                continue;
            }
            return Some(event);
        }
        None
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.close_queues();
        Ok(())
    }

    async fn shutdown(&self) {
        self.close_queues();
        self.inbox.clear();
        self.events.clear();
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

    #[tokio::test]
    async fn ingest_skips_sent_ids_duplicates_and_preserves_group_kind() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = PhotonAdapter::new(fake, cfg());
        adapter.record_sent("self-echo");

        let echo = json!({
            "messageId": "self-echo",
            "space": {"id": "s1", "type": "dm"},
            "sender": {"id": "bot"},
            "content": {"type": "text", "text": "my own echo"}
        });
        assert!(adapter.ingest_event(&echo).expect("ok").is_none());

        let group_msg = json!({
            "messageId": "grp-1",
            "space": {"id": "g-42", "type": "group"},
            "sender": {"id": "u-7"},
            "content": {"type": "text", "text": "hello room"},
            "timestamp": "2026-01-02T03:04:05Z"
        });
        assert!(adapter.ingest_event(&group_msg).expect("ok").is_some());
        // Duplicate messageId is dropped.
        assert!(adapter.ingest_event(&group_msg).expect("ok").is_none());

        let event = tokio::time::timeout(Duration::from_secs(2), adapter.next_event())
            .await
            .expect("event in time")
            .expect("one event");
        assert_eq!(event.event_id, "grp-1");
        assert_eq!(event.route.kind, Kind::Group);
        assert_eq!(event.route.chat, "g-42");
        assert_eq!(event.msg.text, "hello room");
        assert_eq!(adapter.inbox().len(), 1);
    }

    #[tokio::test]
    async fn inbound_loop_401_is_terminal_and_closes_queues() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let hits = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&hits);
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                counted.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let resp =
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });

        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = Arc::new(PhotonAdapter::new(
            fake,
            PhotonConfig {
                sidecar_url: Some(format!("http://127.0.0.1:{port}")),
                sidecar_token: Some("bad-secret".to_owned()),
                markdown: true,
            },
        ));
        let worker = Arc::clone(&adapter);
        let task = tokio::spawn(async move { worker.run_inbound_loop().await });
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("401 exits promptly")
            .expect("loop join");
        assert_eq!(hits.load(Ordering::SeqCst), 1, "401 must not retry");
        assert!(adapter.next_event().await.is_none());
        assert!(adapter.inbox().is_closed());
        server.abort();
    }
}
