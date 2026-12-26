//! WhatsApp Cloud API adapter (Meta Graph API + webhook), a port of
//! upstream `plugins/platforms/whatsapp_cloud/adapter.py`.
//!
//! Outbound text and media go to
//! `{api_base}/{api_version}/{phone_number_id}/messages` with a Bearer
//! token; inbound webhooks are verified with the `X-Hub-Signature-256`
//! HMAC (keyed by the app secret) and parsed from the
//! `entry[].changes[].value.messages[]` envelope. Config values arrive
//! through [`WhatsAppCloudConfig`] (the integration stage resolves them
//! from profile secrets); this module reads no environment variables.
//!
//! Named refusals (never silently faked):
//! - Inbound *interactive button taps* (clarify / exec-approval /
//!   slash-confirm resolvers) surface as plain inbound text using the
//!   button title, exactly upstream's stale-tap fallback. The F3a
//!   contract has no resolver seam to deliver a tap to.
//! - Inbound media *binary download* to the local cache is not ported:
//!   [`InboundMessage`](hermes_gateway::InboundMessage) has no media
//!   fields, so media messages carry their caption text only.
//! - MP3 voice-note conversion to `audio/ogg; codecs=opus` via ffmpeg
//!   is not ported; audio uploads send the file bytes as-is.
//! - Typing/read receipts need the last inbound wamid per chat; the
//!   adapter tracks it for [`WhatsAppCloudAdapter::send_typing`]
//!   callers, but no background receipt is sent automatically.

use crate::common::intake::{IntakeError, WebhookIntake};
use crate::common::{
    Inbox, bearer_header, chunk_text, json_str, malformed, now_millis_string, now_unix_secs,
    platform_error, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, transport_error};
use hermes_gateway::messaging::{Event, Kind};
use hermes_gateway::{
    AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId,
    verify_hmac_sha256_hex,
};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter (upstream plugin name).
pub const PLATFORM: &str = "whatsapp_cloud";

/// Default Graph API version (upstream `DEFAULT_API_VERSION`).
pub const DEFAULT_API_VERSION: &str = "v20.0";

/// Default Graph API base (upstream `GRAPH_API_BASE`).
pub const GRAPH_API_BASE: &str = "https://graph.facebook.com";

/// Upstream webhook body cap (`WEBHOOK_MAX_BODY_BYTES`, 3 MiB).
pub const WEBHOOK_MAX_BODY_BYTES: usize = 3 * 1024 * 1024;

/// FIFO dedup capacity for inbound wamids (upstream 5000).
pub const WAMID_DEDUP_CACHE_SIZE: usize = 5000;

/// WhatsApp text chunk limit (upstream `MAX_MESSAGE_LENGTH` in
/// `whatsapp_common.py`).
pub const MAX_MESSAGE_LENGTH: usize = 4096;

const MEDIA_KINDS: &[&str] = &["image", "video", "audio", "voice", "document", "sticker"];
const CONTENTLESS_KINDS: &[&str] = &["system", "reaction", "unsupported", "unknown"];

/// WhatsApp Cloud adapter configuration. Secrets arrive here from the
/// integration stage; nothing is read from the environment.
#[derive(Debug, Clone, Default)]
pub struct WhatsAppCloudConfig {
    /// Meta phone number id (`WHATSAPP_CLOUD_PHONE_NUMBER_ID` upstream).
    pub phone_number_id: Option<String>,
    /// Permanent access token (Bearer credential).
    pub access_token: Option<String>,
    /// Meta app id (informational; upstream health surface only).
    pub app_id: Option<String>,
    /// App secret: HMAC key for `X-Hub-Signature-256`. Required for
    /// inbound webhook acceptance.
    pub app_secret: Option<String>,
    /// WhatsApp Business Account id; when set, inbound webhooks must
    /// carry this entry id.
    pub waba_id: Option<String>,
    /// Shared secret for the Meta subscription handshake
    /// (`hub.verify_token`).
    pub verify_token: Option<String>,
    /// Graph API base URL (default [`GRAPH_API_BASE`]).
    pub api_base: Option<String>,
    /// Graph API version (default [`DEFAULT_API_VERSION`]).
    pub api_version: Option<String>,
}

fn nonempty(value: &Option<String>) -> Option<String> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

impl WhatsAppCloudConfig {
    fn resolved_api_base(&self) -> String {
        trim_base_url(&nonempty(&self.api_base).unwrap_or_else(|| GRAPH_API_BASE.to_owned()))
    }

    fn resolved_api_version(&self) -> String {
        nonempty(&self.api_version).unwrap_or_else(|| DEFAULT_API_VERSION.to_owned())
    }

    /// Human-readable reason the adapter cannot operate, if any.
    /// Mirrors upstream `connect()` failing with
    /// `whatsapp_cloud_unconfigured`.
    pub fn unavailable_reason(&self) -> Option<String> {
        if nonempty(&self.phone_number_id).is_none() {
            return Some(
                "whatsapp_cloud phone_number_id is not set (WHATSAPP_CLOUD_PHONE_NUMBER_ID upstream)"
                    .to_owned(),
            );
        }
        if nonempty(&self.access_token).is_none() {
            return Some(
                "whatsapp_cloud access_token is not set (WHATSAPP_CLOUD_ACCESS_TOKEN upstream)"
                    .to_owned(),
            );
        }
        None
    }

    /// Whether inbound webhook POSTs can be authenticated (app secret
    /// configured). Without it upstream refuses POSTs with 503.
    pub fn webhook_auth_configured(&self) -> bool {
        nonempty(&self.app_secret).is_some()
    }
}

/// Media reference for an outbound media message: exactly one of an
/// uploaded media id or a public link (upstream `_send_media`).
#[derive(Debug, Clone, PartialEq)]
pub enum MediaRef {
    /// Previously uploaded media id (`POST /media` result).
    Uploaded(String),
    /// Public HTTPS URL sent by link.
    Link(String),
}

/// Build one `/messages` payload envelope (upstream
/// `_outbound_payload`): `{"messaging_product":"whatsapp",…}` with an
/// optional `context` quoting `reply_to`.
pub fn build_outbound_payload(
    chat_id: &str,
    kind: &str,
    block: Value,
    reply_to: Option<&str>,
) -> Value {
    let mut payload = json!({
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": chat_id,
        "type": kind,
    });
    payload
        .as_object_mut()
        .expect("payload object")
        .insert(kind.to_owned(), block);
    if let Some(reply_to) = reply_to.filter(|s| !s.trim().is_empty()) {
        payload["context"] = json!({ "message_id": reply_to });
    }
    payload
}

/// Build a text `/messages` payload (upstream `send` chunk shape:
/// `{"body": chunk, "preview_url": true}`).
pub fn build_text_payload(chat_id: &str, body: &str, reply_to: Option<&str>) -> Value {
    build_outbound_payload(
        chat_id,
        "text",
        json!({ "body": body, "preview_url": true }),
        reply_to,
    )
}

/// Build a media `/messages` payload. Caption rides on
/// image/video/document only; filename on document only (upstream
/// `_send_media`).
pub fn build_media_payload(
    chat_id: &str,
    kind: &str,
    media_ref: &MediaRef,
    caption: Option<&str>,
    filename: Option<&str>,
    reply_to: Option<&str>,
) -> Value {
    let mut block = match media_ref {
        MediaRef::Uploaded(id) => json!({ "id": id }),
        MediaRef::Link(url) => json!({ "link": url }),
    };
    if let Some(caption) = caption.filter(|s| !s.is_empty())
        && matches!(kind, "image" | "video" | "document")
    {
        block["caption"] = json!(caption);
    }
    if let Some(filename) = filename.filter(|s| !s.is_empty())
        && kind == "document"
    {
        block["filename"] = json!(filename);
    }
    build_outbound_payload(chat_id, kind, block, reply_to)
}

/// Map a non-200 Graph response to upstream's error string
/// (`graph error {code} (HTTP {status}): {message}`).
pub fn response_error(status: u16, body: &[u8]) -> String {
    let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let err = parsed.get("error").cloned().unwrap_or(Value::Null);
    let message = err
        .get("message")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| {
            if parsed.is_null() {
                let raw = String::from_utf8_lossy(body);
                Some(raw.chars().take(500).collect())
            } else {
                None
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown error".to_owned());
    match err.get("code") {
        Some(code) => format!("graph error {} (HTTP {}): {}", code, status, message),
        None => format!("HTTP {}: {}", status, message),
    }
}

/// Type-specific upload size caps (upstream `_MEDIA_SIZE_LIMITS` bytes).
pub fn media_size_limit(kind: &str) -> usize {
    match kind {
        "image" => 5 * 1024 * 1024,
        "video" | "audio" => 16 * 1024 * 1024,
        "sticker" => 100 * 1024,
        _ => 100 * 1024 * 1024,
    }
}

/// Default mime for a media kind when the file extension is unknown
/// (upstream `_DEFAULT_MIME`).
pub fn default_mime(kind: &str) -> &'static str {
    match kind {
        "image" => "image/jpeg",
        "video" => "video/mp4",
        "audio" => "audio/mpeg",
        "sticker" => "image/webp",
        _ => "application/octet-stream",
    }
}

/// Build a `multipart/form-data` upload body for `POST /media`
/// (fields: `file`, `messaging_product=whatsapp`, `type=<mime>`).
pub fn build_media_upload_body(
    filename: &str,
    mime_type: &str,
    bytes: &[u8],
    boundary: &str,
) -> Vec<u8> {
    let mut body: Vec<u8> = Vec::new();
    fn push(body: &mut Vec<u8>, text: &str) {
        body.extend_from_slice(text.as_bytes());
    }
    push(&mut body, &format!("--{boundary}\r\n"));
    push(
        &mut body,
        &format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"),
    );
    push(&mut body, &format!("Content-Type: {mime_type}\r\n\r\n"));
    body.extend_from_slice(bytes);
    push(&mut body, "\r\n");
    push(&mut body, &format!("--{boundary}\r\n"));
    push(
        &mut body,
        "Content-Disposition: form-data; name=\"messaging_product\"\r\n\r\nwhatsapp\r\n",
    );
    push(&mut body, &format!("--{boundary}\r\n"));
    push(
        &mut body,
        &format!("Content-Disposition: form-data; name=\"type\"\r\n\r\n{mime_type}\r\n"),
    );
    push(&mut body, &format!("--{boundary}--\r\n"));
    body
}

/// Verify an `X-Hub-Signature-256` header (`sha256=<hex>` HMAC of the
/// raw body keyed by the app secret, constant-time). Fails closed when
/// the secret is unset (upstream `_verify_signature`).
pub fn verify_signature(app_secret: Option<&str>, raw_body: &[u8], header: &str) -> bool {
    let Some(secret) = app_secret.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if header.trim().is_empty() {
        return false;
    }
    verify_hmac_sha256_hex(secret.as_bytes(), raw_body, header)
}

/// Outcome of the Meta subscription handshake (upstream
/// `_handle_verify`).
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyOutcome {
    /// Echo this challenge back with HTTP 200.
    Challenge(String),
    /// Refuse with this HTTP status and reason (never echoes).
    Refused {
        /// HTTP status upstream returns.
        status: u16,
        /// Human-readable refusal reason.
        reason: &'static str,
    },
}

/// Pure subscription-handshake decision: echo `hub.challenge` iff mode
/// is `subscribe` and `hub.verify_token` matches the configured token.
pub fn verify_handshake(
    mode: &str,
    provided_token: &str,
    configured_token: Option<&str>,
    challenge: &str,
) -> VerifyOutcome {
    let Some(expected) = configured_token.map(str::trim).filter(|s| !s.is_empty()) else {
        // Refuse rather than accept any token (upstream 503).
        return VerifyOutcome::Refused {
            status: 503,
            reason: "verify_token not configured",
        };
    };
    if mode != "subscribe" {
        return VerifyOutcome::Refused {
            status: 400,
            reason: "bad mode",
        };
    }
    if !crate::common::constant_time_eq(provided_token, expected) {
        return VerifyOutcome::Refused {
            status: 403,
            reason: "verify_token mismatch",
        };
    }
    if challenge.is_empty() {
        return VerifyOutcome::Refused {
            status: 400,
            reason: "missing challenge",
        };
    }
    VerifyOutcome::Challenge(challenge.to_owned())
}

fn interactive_title(raw_message: &Value) -> String {
    let interactive = raw_message
        .get("interactive")
        .cloned()
        .unwrap_or(Value::Null);
    let inner = interactive
        .get("button_reply")
        .filter(|v| v.is_object())
        .or_else(|| interactive.get("list_reply").filter(|v| v.is_object()));
    inner
        .and_then(|v| v.get("title"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

/// Pure inbound normalisation for one Cloud API message object
/// (upstream `_build_message_event_from_cloud` text/media-caption paths
/// and `_BODY_BY_KIND`). Returns `None` for contentless kinds
/// (system/reaction/unsupported/unknown), group-shaped payloads
/// (upstream drops them: Cloud DMs only), senderless messages, and
/// bodyless non-media messages. Interactive taps fall back to their
/// button title (named refusal: no F3a resolver seam). Group/DM
/// allowlist gating stays with the gateway admission layer.
pub fn parse_cloud_message(raw_message: &Value) -> Option<InboundMessage> {
    let msg_type = json_str(raw_message, "type").to_ascii_lowercase();
    let kind = if msg_type.is_empty() {
        "text"
    } else {
        msg_type.as_str()
    };
    if CONTENTLESS_KINDS.contains(&kind) {
        return None;
    }
    // Group-shaped payloads carry a `chat` field; upstream refuses them.
    if raw_message.get("chat").is_some_and(|v| !v.is_null()) {
        return None;
    }
    let sender = json_str(raw_message, "from").trim().to_owned();
    if sender.is_empty() {
        return None;
    }
    let body = match kind {
        "text" => raw_message
            .get("text")
            .and_then(|v| v.get("body"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        "button" => raw_message
            .get("button")
            .and_then(|v| v.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        "interactive" => interactive_title(raw_message),
        _ if MEDIA_KINDS.contains(&kind) => raw_message
            .get(kind)
            .and_then(|v| v.get("caption"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        _ => String::new(),
    };
    if body.trim().is_empty() && !MEDIA_KINDS.contains(&kind) {
        return None;
    }
    let timestamp = match raw_message.get("timestamp") {
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(0.0),
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    };
    let wamid = json_str(raw_message, "id").trim().to_owned();
    Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: sender.clone(),
        user_id: sender,
        text: body,
        message_id: if wamid.is_empty() { None } else { Some(wamid) },
        timestamp: if timestamp > 0.0 {
            timestamp
        } else {
            now_unix_secs()
        },
    })
}

/// Whether a webhook entry is bound to this adapter's Meta identities
/// (upstream `_webhook_identity_matches`): the change metadata's
/// `phone_number_id` must equal the configured one, and the entry id
/// must equal the configured WABA id when one is set.
pub fn webhook_identity_matches(
    entry_id: &Value,
    metadata: &Value,
    phone_number_id: &str,
    waba_id: Option<&str>,
) -> bool {
    let incoming_phone = json_str(metadata, "phone_number_id").trim();
    if incoming_phone != phone_number_id.trim() {
        return false;
    }
    match waba_id.map(str::trim).filter(|s| !s.is_empty()) {
        None => true,
        Some(waba) => entry_id.as_str().unwrap_or("").trim() == waba,
    }
}

/// Walk a webhook payload `entry[].changes[].value.messages[]` and
/// normalise every message bound to this adapter's identities.
/// Non-WABA payloads, non-`messages` changes, foreign identities and
/// `statuses` receipts yield nothing.
pub fn parse_webhook_payload(
    payload: &Value,
    phone_number_id: &str,
    waba_id: Option<&str>,
) -> Vec<InboundMessage> {
    let mut out = Vec::new();
    if json_str(payload, "object") != "whatsapp_business_account" {
        return out;
    }
    let Some(entries) = payload.get("entry").and_then(Value::as_array) else {
        return out;
    };
    for entry in entries {
        let entry_id = entry.get("id").cloned().unwrap_or(Value::Null);
        let Some(changes) = entry.get("changes").and_then(Value::as_array) else {
            continue;
        };
        for change in changes {
            if json_str(change, "field") != "messages" {
                continue;
            }
            let Some(value) = change.get("value").filter(|v| v.is_object()) else {
                continue;
            };
            let metadata = value.get("metadata").cloned().unwrap_or(Value::Null);
            if !webhook_identity_matches(&entry_id, &metadata, phone_number_id, waba_id) {
                continue;
            }
            let Some(messages) = value.get("messages").and_then(Value::as_array) else {
                continue;
            };
            for raw in messages {
                if let Some(msg) = parse_cloud_message(raw) {
                    out.push(msg);
                }
            }
        }
    }
    out
}

/// WhatsApp Cloud adapter over an injected [`HttpTransport`]. The
/// webhook HTTP listener itself is gateway wiring: callers feed raw
/// bodies to [`WhatsAppCloudAdapter::handle_webhook_body`], which
/// verifies, deduplicates and queues inbound messages.
/// Bounded capacity for live acknowledged webhook intake.
const WEBHOOK_INTAKE_CAPACITY: usize = 64;

/// Structured refusal from verified webhook submission (mapped to HTTP status).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebhookSubmitError {
    /// Body exceeded [`WEBHOOK_MAX_BODY_BYTES`] (HTTP 413).
    PayloadTooLarge,
    /// `X-Hub-Signature-256` verification failed (HTTP 401).
    Unauthorized,
    /// Authenticated body was not valid JSON or not an object (HTTP 400).
    BadRequest,
    /// App secret missing, adapter quiesced, or intake unavailable/unacked (HTTP 503).
    Unavailable(Option<IntakeError>),
}

enum WebhookParseError {
    PayloadTooLarge(usize),
    AppSecretMissing,
    Unauthorized,
    BadJson(String),
    NotObject,
}

impl WebhookParseError {
    fn into_adapter_error(self) -> AdapterError {
        match self {
            Self::PayloadTooLarge(len) => malformed(
                PLATFORM,
                format!("webhook body {len} bytes exceeds {WEBHOOK_MAX_BODY_BYTES} cap"),
            ),
            Self::AppSecretMissing => AdapterError::Unavailable(
                "whatsapp_cloud app_secret is not set; webhook POSTs refused \
                 (WHATSAPP_CLOUD_APP_SECRET upstream)"
                    .to_owned(),
            ),
            Self::Unauthorized => {
                platform_error(PLATFORM, "rejected webhook: invalid X-Hub-Signature-256")
            }
            Self::BadJson(err) => {
                malformed(PLATFORM, format!("webhook body is not valid JSON: {err}"))
            }
            Self::NotObject => malformed(PLATFORM, "webhook payload is not an object"),
        }
    }

    fn into_submit_error(self) -> WebhookSubmitError {
        match self {
            Self::PayloadTooLarge(_) => WebhookSubmitError::PayloadTooLarge,
            Self::AppSecretMissing => WebhookSubmitError::Unavailable(None),
            Self::Unauthorized => WebhookSubmitError::Unauthorized,
            Self::BadJson(_) | Self::NotObject => WebhookSubmitError::BadRequest,
        }
    }
}

pub struct WhatsAppCloudAdapter {
    transport: Arc<dyn HttpTransport>,
    config: WhatsAppCloudConfig,
    inbox: Arc<Inbox>,
    intake: WebhookIntake,
    closed: AtomicBool,
    seen_wamids: Mutex<VecDeque<String>>,
    last_inbound_wamid_by_chat: Mutex<std::collections::HashMap<String, String>>,
}

impl WhatsAppCloudAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: WhatsAppCloudConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            intake: WebhookIntake::new(WEBHOOK_INTAKE_CAPACITY),
            closed: AtomicBool::new(false),
            seen_wamids: Mutex::new(VecDeque::new()),
            last_inbound_wamid_by_chat: Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// Shared inbox handle (for a future webhook listener task).
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    fn graph_url(&self, path: &str) -> String {
        format!(
            "{}/{}/{}/{}",
            self.config.resolved_api_base(),
            self.config.resolved_api_version(),
            nonempty(&self.config.phone_number_id).unwrap_or_default(),
            path.trim_start_matches('/')
        )
    }

    fn auth_header(&self) -> String {
        bearer_header(&nonempty(&self.config.access_token).unwrap_or_default())
    }

    /// True when `wamid` was already seen; otherwise records it
    /// (FIFO-evicted at [`WAMID_DEDUP_CACHE_SIZE`], upstream
    /// `_dedup_wamid`). Empty ids are never deduplicated.
    fn dedup_seen(&self, wamid: &str) -> bool {
        if wamid.is_empty() {
            return false;
        }
        let mut seen = self.seen_wamids.lock().expect("wamid lock");
        if seen.contains(&wamid.to_owned()) {
            return true;
        }
        seen.push_back(wamid.to_owned());
        while seen.len() > WAMID_DEDUP_CACHE_SIZE {
            seen.pop_front();
        }
        false
    }

    fn is_wamid_seen(&self, wamid: &str) -> bool {
        if wamid.is_empty() {
            return false;
        }
        let seen = self.seen_wamids.lock().expect("wamid lock");
        seen.iter().any(|existing| existing == wamid)
    }

    fn record_wamid(&self, wamid: &str) {
        if wamid.is_empty() {
            return;
        }
        let mut seen = self.seen_wamids.lock().expect("wamid lock");
        if seen.iter().any(|existing| existing == wamid) {
            return;
        }
        seen.push_back(wamid.to_owned());
        while seen.len() > WAMID_DEDUP_CACHE_SIZE {
            seen.pop_front();
        }
    }

    fn verify_and_parse_webhook_body(
        &self,
        raw_body: &[u8],
        signature_header: &str,
    ) -> Result<Vec<InboundMessage>, WebhookParseError> {
        if raw_body.len() > WEBHOOK_MAX_BODY_BYTES {
            return Err(WebhookParseError::PayloadTooLarge(raw_body.len()));
        }
        if !self.config.webhook_auth_configured() {
            return Err(WebhookParseError::AppSecretMissing);
        }
        if !verify_signature(
            nonempty(&self.config.app_secret).as_deref(),
            raw_body,
            signature_header,
        ) {
            return Err(WebhookParseError::Unauthorized);
        }
        let payload: Value = serde_json::from_slice(raw_body)
            .map_err(|e| WebhookParseError::BadJson(e.to_string()))?;
        if !payload.is_object() {
            return Err(WebhookParseError::NotObject);
        }
        let phone_id = nonempty(&self.config.phone_number_id).unwrap_or_default();
        Ok(parse_webhook_payload(
            &payload,
            &phone_id,
            nonempty(&self.config.waba_id).as_deref(),
        ))
    }

    /// Verify and submit one raw webhook POST body through acknowledged
    /// [`WebhookIntake`] for live Plan 01 delivery.
    ///
    /// Deduplication and typing-receipt wamid tracking are committed only
    /// after `intake.submit` confirms durable acceptance, so a transient
    /// refusal (503) never suppresses Meta's retry.
    pub async fn submit_webhook_body(
        &self,
        raw_body: &[u8],
        signature_header: &str,
    ) -> Result<usize, WebhookSubmitError> {
        let parsed = self
            .verify_and_parse_webhook_body(raw_body, signature_header)
            .map_err(WebhookParseError::into_submit_error)?;
        if self.closed.load(Ordering::Relaxed) {
            return Err(WebhookSubmitError::Unavailable(Some(IntakeError::Closed)));
        }
        let mut batch_seen: HashSet<String> = HashSet::new();
        let mut fresh: Vec<InboundMessage> = Vec::new();
        for msg in parsed {
            let wamid = msg.message_id.clone().unwrap_or_default();
            if !wamid.is_empty() && (self.is_wamid_seen(&wamid) || !batch_seen.insert(wamid)) {
                continue;
            }
            fresh.push(msg);
        }
        if fresh.is_empty() {
            return Ok(0);
        }
        let events: Vec<Event> = fresh
            .iter()
            .cloned()
            .map(|msg| {
                let mut event = Event::legacy(msg);
                event.route.kind = Kind::Dm;
                event
            })
            .collect();
        self.intake
            .submit(events)
            .await
            .map_err(|err| WebhookSubmitError::Unavailable(Some(err)))?;
        for msg in &fresh {
            if let Some(wamid) = msg.message_id.as_deref().filter(|s| !s.is_empty()) {
                self.record_wamid(wamid);
                self.last_inbound_wamid_by_chat
                    .lock()
                    .expect("wamid-by-chat lock")
                    .insert(msg.chat_id.clone(), wamid.to_owned());
            }
        }
        Ok(fresh.len())
    }

    /// Verify and ingest one raw webhook POST body (upstream
    /// `_handle_webhook` + `_dispatch_payload` + `_ingest_message`
    /// without the HTTP response plumbing). Signature is verified over
    /// the raw body before JSON parsing. Returns the messages queued
    /// to the inbox (duplicates excluded).
    pub fn handle_webhook_body(
        &self,
        raw_body: &[u8],
        signature_header: &str,
    ) -> Result<Vec<InboundMessage>, AdapterError> {
        let parsed = self
            .verify_and_parse_webhook_body(raw_body, signature_header)
            .map_err(WebhookParseError::into_adapter_error)?;
        let mut queued = Vec::new();
        for msg in parsed {
            let wamid = msg.message_id.clone().unwrap_or_default();
            if self.dedup_seen(&wamid) {
                continue;
            }
            if !wamid.is_empty() {
                self.last_inbound_wamid_by_chat
                    .lock()
                    .expect("wamid-by-chat lock")
                    .insert(msg.chat_id.clone(), wamid);
            }
            if self.inbox.push(msg.clone()) {
                queued.push(msg);
            }
        }
        Ok(queued)
    }

    async fn post_messages(&self, payload: &Value) -> Result<Vec<Value>, AdapterError> {
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        let req = HttpRequest::new("POST", self.graph_url("messages"))
            .header("Authorization", self.auth_header())
            .json(payload);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        if resp.status != 200 {
            return Err(platform_error(
                PLATFORM,
                response_error(resp.status, &resp.body),
            ));
        }
        let data: Value = resp.json_value().unwrap_or(Value::Null);
        Ok(data
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default())
    }

    /// Send a typing indicator + read receipt for the latest inbound
    /// message in `chat_id` (upstream `send_typing`). Silent no-op
    /// when no inbound wamid is known for the chat.
    pub async fn send_typing(&self, chat_id: &str) -> Result<(), AdapterError> {
        let wamid = self
            .last_inbound_wamid_by_chat
            .lock()
            .expect("wamid-by-chat lock")
            .get(chat_id)
            .cloned();
        let Some(wamid) = wamid else {
            return Ok(());
        };
        let payload = json!({
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": wamid,
            "typing_indicator": { "type": "text" },
        });
        self.post_messages(&payload).await?;
        Ok(())
    }

    /// Upload a local file to Graph `POST /media` and return its media
    /// id (upstream `_upload_media`). Refuses oversize files locally
    /// with the upstream per-kind cap error.
    pub async fn upload_media(
        &self,
        file_path: &str,
        media_kind: &str,
        mime_type: Option<&str>,
    ) -> Result<String, AdapterError> {
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        let bytes = std::fs::read(file_path)
            .map_err(|e| platform_error(PLATFORM, format!("File not found: {file_path} ({e})")))?;
        let cap = media_size_limit(media_kind);
        if bytes.len() > cap {
            let name = std::path::Path::new(file_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(file_path);
            return Err(platform_error(
                PLATFORM,
                format!(
                    "File {name} is {} bytes; Cloud API {media_kind} cap is {cap} bytes",
                    bytes.len()
                ),
            ));
        }
        let mime = mime_type
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| guess_mime(file_path))
            .unwrap_or_else(|| default_mime(media_kind).to_owned());
        let filename = std::path::Path::new(file_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .to_owned();
        let boundary = format!(
            "hermes-wa-{}-{}",
            now_millis_string(),
            crate::common::pseudo_hex16()
        );
        let body = build_media_upload_body(&filename, &mime, &bytes, &boundary);
        let req = HttpRequest::new("POST", self.graph_url("media"))
            .header("Authorization", self.auth_header())
            .text_body(&format!("multipart/form-data; boundary={boundary}"), body);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        if resp.status != 200 {
            return Err(platform_error(
                PLATFORM,
                response_error(resp.status, &resp.body),
            ));
        }
        let data: Value = resp.json_value().unwrap_or(Value::Null);
        data.get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| platform_error(PLATFORM, "Upload response missing 'id'"))
    }

    /// Send one media message by uploaded id or public link (upstream
    /// `_send_media`). Exactly one reference must be supplied.
    pub async fn send_media(
        &self,
        chat_id: &str,
        media_kind: &str,
        media_ref: &MediaRef,
        caption: Option<&str>,
        filename: Option<&str>,
        reply_to: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        let payload =
            build_media_payload(chat_id, media_kind, media_ref, caption, filename, reply_to);
        let messages = self.post_messages(&payload).await?;
        Ok(first_message_id(&messages))
    }

    /// Send media from an HTTPS link directly, or upload a local path
    /// first and send by media id (upstream
    /// `_send_media_from_path_or_link` without the rich-sent index).
    #[allow(clippy::too_many_arguments)]
    pub async fn send_media_from_path_or_link(
        &self,
        chat_id: &str,
        source: &str,
        media_kind: &str,
        caption: Option<&str>,
        filename: Option<&str>,
        reply_to: Option<&str>,
        mime_type: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        let media_ref = if source.starts_with("http://") || source.starts_with("https://") {
            MediaRef::Link(source.to_owned())
        } else {
            MediaRef::Uploaded(self.upload_media(source, media_kind, mime_type).await?)
        };
        self.send_media(chat_id, media_kind, &media_ref, caption, filename, reply_to)
            .await
    }
}

fn first_message_id(messages: &[Value]) -> ReceiptId {
    messages
        .first()
        .and_then(|m| m.get("id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(now_millis_string)
}

fn guess_mime(file_path: &str) -> Option<String> {
    let ext = std::path::Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "mp4" => "video/mp4",
        "3gp" => "video/3gpp",
        "ogg" => "audio/ogg",
        "opus" => "audio/opus",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "wav" => "audio/wav",
        "pdf" => "application/pdf",
        "doc" => "application/msword",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xls" => "application/vnd.ms-excel",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "ppt" => "application/vnd.ms-powerpoint",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "txt" => "text/plain",
        "csv" => "text/csv",
        "json" => "application/json",
        "zip" => "application/zip",
        _ => return None,
    };
    Some(mime.to_owned())
}

#[async_trait::async_trait]
impl PlatformAdapter for WhatsAppCloudAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "whatsapp_cloud adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.trim().is_empty() {
            // Upstream returns success with no message id.
            return Ok(String::new());
        }
        let mut last_receipt = String::new();
        for (idx, chunk) in chunk_text(&msg.text, MAX_MESSAGE_LENGTH)
            .into_iter()
            .enumerate()
        {
            // Quote the user's message on the first chunk only.
            let reply_to = if idx == 0 {
                msg.reply_to.as_deref()
            } else {
                None
            };
            let payload = build_text_payload(&msg.chat_id, &chunk, reply_to);
            let messages = self.post_messages(&payload).await?;
            last_receipt = first_message_id(&messages);
        }
        Ok(last_receipt)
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
    use crate::transport::{FakeTransport, HttpResponse};
    use hermes_gateway::sign_hmac_sha256_hex;

    fn cfg() -> WhatsAppCloudConfig {
        WhatsAppCloudConfig {
            phone_number_id: Some("1234567890".to_owned()),
            access_token: Some("tok_test".to_owned()),
            app_id: None,
            app_secret: Some("app_secret_test".to_owned()),
            waba_id: Some("WABA1".to_owned()),
            verify_token: Some("verify_me".to_owned()),
            api_base: None,
            api_version: None,
        }
    }

    fn outbound(chat: &str, text: &str, reply_to: Option<&str>) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: reply_to.map(ToOwned::to_owned),
        }
    }

    #[tokio::test]
    async fn text_send_posts_graph_payload_and_returns_wamid() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"messages": [{"id": "wamid.AAA1"}]}),
        )]));
        let adapter = WhatsAppCloudAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("15550001111", "hello cloud", None))
            .await
            .expect("send ok");
        assert_eq!(receipt, "wamid.AAA1");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(
            reqs[0].url,
            "https://graph.facebook.com/v20.0/1234567890/messages"
        );
        assert_eq!(
            reqs[0].header_value("authorization"),
            Some("Bearer tok_test")
        );
        let body = reqs[0].body_json().expect("json body");
        assert_eq!(body["messaging_product"], "whatsapp");
        assert_eq!(body["recipient_type"], "individual");
        assert_eq!(body["to"], "15550001111");
        assert_eq!(body["type"], "text");
        assert_eq!(body["text"]["body"], "hello cloud");
        assert_eq!(body["text"]["preview_url"], true);
        assert!(body.get("context").is_none());
    }

    #[tokio::test]
    async fn long_text_chunks_and_quotes_reply_on_first_chunk_only() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"messages":[{"id":"wamid.chunk"}]}))
        }));
        let adapter = WhatsAppCloudAdapter::new(fake.clone(), cfg());
        let long = "x".repeat(MAX_MESSAGE_LENGTH + 10);
        adapter
            .send(&outbound("1555", &long, Some("wamid.quote1")))
            .await
            .expect("chunked send ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        let first = reqs[0].body_json().expect("first json");
        let second = reqs[1].body_json().expect("second json");
        assert_eq!(first["context"]["message_id"], "wamid.quote1");
        assert!(second.get("context").is_none());
        assert_eq!(
            first["text"]["body"]
                .as_str()
                .expect("body")
                .chars()
                .count(),
            MAX_MESSAGE_LENGTH
        );
    }

    #[tokio::test]
    async fn graph_error_shape_and_unconfigured_and_empty() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            400,
            &json!({"error": {"message": "Re-engagement message", "code": 131047}}),
        )]));
        let adapter = WhatsAppCloudAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("1555", "hi", None))
            .await
            .expect_err("graph 400");
        assert!(
            err.to_string()
                .contains("graph error 131047 (HTTP 400): Re-engagement message"),
            "{err}"
        );

        let unconfigured = WhatsAppCloudAdapter::new(
            fake.clone(),
            WhatsAppCloudConfig {
                phone_number_id: None,
                ..cfg()
            },
        );
        match unconfigured.send(&outbound("1555", "hi", None)).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("phone_number_id"), "{reason}")
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }

        let ready = WhatsAppCloudAdapter::new(fake.clone(), cfg());
        assert_eq!(
            ready
                .send(&outbound("1555", "  ", None))
                .await
                .expect("noop"),
            ""
        );
        assert_eq!(
            fake.request_count(),
            1,
            "only the graph-error request was made"
        );
    }

    #[test]
    fn signature_and_handshake_decisions() {
        let raw = br#"{"object":"whatsapp_business_account"}"#;
        let hex = sign_hmac_sha256_hex(b"app_secret_test", raw);
        assert!(verify_signature(
            Some("app_secret_test"),
            raw,
            &format!("sha256={hex}")
        ));
        assert!(verify_signature(
            Some("app_secret_test"),
            raw,
            &hex.to_uppercase()
        ));
        assert!(!verify_signature(
            Some("app_secret_test"),
            raw,
            "sha256=deadbeef"
        ));
        assert!(!verify_signature(None, raw, &format!("sha256={hex}")));
        assert!(!verify_signature(Some("app_secret_test"), raw, ""));

        assert_eq!(
            verify_handshake("subscribe", "verify_me", Some("verify_me"), "chal-1"),
            VerifyOutcome::Challenge("chal-1".to_owned())
        );
        assert!(matches!(
            verify_handshake("subscribe", "wrong", Some("verify_me"), "c"),
            VerifyOutcome::Refused { status: 403, .. }
        ));
        assert!(matches!(
            verify_handshake("unsubscribe", "verify_me", Some("verify_me"), "c"),
            VerifyOutcome::Refused { status: 400, .. }
        ));
        assert!(matches!(
            verify_handshake("subscribe", "verify_me", None, "c"),
            VerifyOutcome::Refused { status: 503, .. }
        ));
        assert!(matches!(
            verify_handshake("subscribe", "verify_me", Some("verify_me"), ""),
            VerifyOutcome::Refused { status: 400, .. }
        ));
    }

    fn webhook_fixture() -> Value {
        json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "id": "WABA1",
                "changes": [{
                    "field": "messages",
                    "value": {
                        "metadata": {"phone_number_id": "1234567890", "display_phone_number": "15550009999"},
                        "contacts": [{"wa_id": "15550001111", "profile": {"name": "Ada"}}],
                        "messages": [
                            {"id": "wamid.T1", "from": "15550001111", "timestamp": "1767000000", "type": "text", "text": {"body": "hello cloud"}},
                            {"id": "wamid.I1", "from": "15550001111", "timestamp": "1767000001", "type": "interactive", "interactive": {"type": "button_reply", "button_reply": {"id": "cl:1:yes", "title": "Yes please"}}},
                            {"id": "wamid.M1", "from": "15550001111", "timestamp": "1767000002", "type": "image", "image": {"id": "media1", "mime_type": "image/jpeg", "caption": "look at this"}},
                            {"id": "wamid.G1", "from": "15550001111", "timestamp": "1767000003", "type": "text", "chat": "group-1", "text": {"body": "group shaped"}},
                            {"id": "wamid.R1", "from": "15550001111", "timestamp": "1767000004", "type": "reaction", "reaction": {"emoji": "👍"}}
                        ],
                        "statuses": [{"id": "wamid.OUT", "status": "read"}]
                    }
                }, {
                    "field": "account_alerts",
                    "value": {"metadata": {"phone_number_id": "1234567890"}}
                }]
            }, {
                "id": "WABA_FOREIGN",
                "changes": [{
                    "field": "messages",
                    "value": {
                        "metadata": {"phone_number_id": "9999999999"},
                        "messages": [{"id": "wamid.X1", "from": "15550001111", "type": "text", "text": {"body": "foreign number"}}]
                    }
                }]
            }]
        })
    }

    #[test]
    fn webhook_payload_parses_bound_messages_and_filters_rest() {
        let msgs = parse_webhook_payload(&webhook_fixture(), "1234567890", Some("WABA1"));
        assert_eq!(
            msgs.len(),
            3,
            "text + interactive title + image caption only"
        );
        assert_eq!(msgs[0].platform, "whatsapp_cloud");
        assert_eq!(msgs[0].chat_id, "15550001111");
        assert_eq!(msgs[0].user_id, "15550001111");
        assert_eq!(msgs[0].text, "hello cloud");
        assert_eq!(msgs[0].message_id.as_deref(), Some("wamid.T1"));
        assert_eq!(msgs[0].timestamp, 1767000000.0);
        assert_eq!(msgs[1].text, "Yes please");
        assert_eq!(msgs[2].text, "look at this");
        // Non-WABA objects and wrong WABA binding yield nothing.
        assert!(parse_webhook_payload(&json!({"object": "other"}), "1234567890", None).is_empty());
        assert!(
            parse_webhook_payload(&webhook_fixture(), "1234567890", Some("WABA_OTHER")).is_empty()
        );
    }

    #[tokio::test]
    async fn webhook_body_verifies_dedups_and_refuses_without_secret() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = WhatsAppCloudAdapter::new(fake, cfg());
        let raw = serde_json::to_vec(&webhook_fixture()).expect("fixture json");
        let sig = format!("sha256={}", sign_hmac_sha256_hex(b"app_secret_test", &raw));
        let first = adapter
            .handle_webhook_body(&raw, &sig)
            .expect("signed webhook ok");
        assert_eq!(first.len(), 3);
        let second = adapter
            .handle_webhook_body(&raw, &sig)
            .expect("redelivery ok");
        assert_eq!(second.len(), 0, "wamid dedup drops the redelivery");
        assert_eq!(
            adapter.next_inbound().await.expect("queued").text,
            "hello cloud"
        );

        let err = adapter
            .handle_webhook_body(&raw, "sha256=bad")
            .expect_err("bad signature");
        assert!(
            err.to_string().contains("invalid X-Hub-Signature-256"),
            "{err}"
        );

        let no_secret = WhatsAppCloudAdapter::new(
            Arc::new(FakeTransport::with_handler(|_| {
                HttpResponse::text(200, "{}")
            })),
            WhatsAppCloudConfig {
                app_secret: None,
                ..cfg()
            },
        );
        match no_secret.handle_webhook_body(&raw, &sig) {
            Err(AdapterError::Unavailable(reason)) => assert!(reason.contains("app_secret")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn media_link_send_and_multipart_upload_and_caps() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(200, &json!({"messages": [{"id": "wamid.link1"}]})),
            HttpResponse::json(200, &json!({"id": "media-up-1"})),
            HttpResponse::json(200, &json!({"messages": [{"id": "wamid.up1"}]})),
        ]));
        let adapter = WhatsAppCloudAdapter::new(fake.clone(), cfg());

        // Link send: one request, image block with link + caption.
        let receipt = adapter
            .send_media(
                "1555",
                "image",
                &MediaRef::Link("https://cdn.test/cat.jpg".into()),
                Some("cat"),
                None,
                None,
            )
            .await
            .expect("link send ok");
        assert_eq!(receipt, "wamid.link1");
        let link_body = fake.requests()[0].body_json().expect("link json");
        assert_eq!(link_body["type"], "image");
        assert_eq!(link_body["image"]["link"], "https://cdn.test/cat.jpg");
        assert_eq!(link_body["image"]["caption"], "cat");

        // Local upload: multipart POST /media then /messages by id.
        let dir = std::env::temp_dir().join(format!(
            "hermes-wa-cloud-test-{}",
            crate::common::pseudo_hex12()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("note.txt");
        std::fs::write(&path, b"hello bytes").expect("write fixture");
        let receipt = adapter
            .send_media_from_path_or_link(
                "1555",
                path.to_str().expect("utf8 path"),
                "document",
                Some("doc"),
                Some("note.txt"),
                None,
                None,
            )
            .await
            .expect("upload send ok");
        assert_eq!(receipt, "wamid.up1");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 3);
        assert!(
            reqs[1].url.ends_with("/1234567890/media"),
            "{}",
            reqs[1].url
        );
        let ctype = reqs[1]
            .header_value("content-type")
            .expect("multipart ctype")
            .to_owned();
        assert!(
            ctype.starts_with("multipart/form-data; boundary="),
            "{ctype}"
        );
        let upload_text = String::from_utf8_lossy(&reqs[1].body).into_owned();
        assert!(upload_text.contains("filename=\"note.txt\""));
        assert!(upload_text.contains("text/plain"));
        assert!(upload_text.contains("hello bytes"));
        assert!(upload_text.contains("whatsapp"));
        let sent = reqs[2].body_json().expect("sent json");
        assert_eq!(sent["type"], "document");
        assert_eq!(sent["document"]["id"], "media-up-1");
        assert_eq!(sent["document"]["filename"], "note.txt");

        // Sticker cap (100KB) refuses locally before any request.
        let big = dir.join("big.webp");
        std::fs::write(&big, vec![0u8; 100 * 1024 + 1]).expect("write big fixture");
        let err = adapter
            .upload_media(big.to_str().expect("utf8 path"), "sticker", None)
            .await
            .expect_err("oversize sticker");
        assert!(err.to_string().contains("cap is 102400 bytes"), "{err}");
        assert_eq!(fake.request_count(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn typing_indicator_uses_last_inbound_wamid() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"messages": [{"id": "wamid.T9"}]}),
        )]));
        let adapter = WhatsAppCloudAdapter::new(fake.clone(), cfg());
        // No inbound yet: silent no-op, no request.
        adapter
            .send_typing("15550001111")
            .await
            .expect("typing noop ok");
        assert_eq!(fake.request_count(), 0);

        let raw = serde_json::to_vec(&webhook_fixture()).expect("fixture json");
        let sig = format!("sha256={}", sign_hmac_sha256_hex(b"app_secret_test", &raw));
        adapter.handle_webhook_body(&raw, &sig).expect("ingest ok");
        adapter.send_typing("15550001111").await.expect("typing ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        let body = reqs[0].body_json().expect("typing json");
        assert_eq!(body["status"], "read");
        assert_eq!(
            body["message_id"], "wamid.M1",
            "last parsed inbound wamid wins (group/reaction dropped)"
        );
        assert_eq!(body["typing_indicator"]["type"], "text");
    }
}
