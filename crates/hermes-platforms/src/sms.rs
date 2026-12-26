//! SMS adapter (Twilio REST API).
//!
//! Wire contract mirrors the Python adapter byte-for-byte where it is
//! defined: `POST {base}/{account_sid}/Messages.json` with HTTP Basic
//! auth and a `From`/`To`/`Body` form body; inbound webhooks are
//! form-encoded (`From`, `To`, `Body`, `MessageSid`); webhook
//! signatures are HMAC-SHA1 over `url + sorted(k+v)` base64-encoded.

use crate::common::intake::{IntakeError, WebhookIntake};
use crate::common::{
    Inbox, basic_auth_header, chunk_text, constant_time_eq, form_encode, form_value, malformed,
    now_unix_secs, parse_form_urlencoded, platform_error, resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, transport_error};
use base64::Engine as _;
use hermes_gateway::messaging::Event;
use hermes_gateway::{
    AdapterError, InboundMessage, Kind, OutboundMessage, PlatformAdapter, ReceiptId,
};
use hmac::{Hmac, KeyInit, Mac};
use serde_json::Value;
use sha1::Sha1;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type HmacSha1 = Hmac<Sha1>;

/// Platform id for this adapter.
pub const PLATFORM: &str = "sms";

/// Twilio account API base (no port; overridable for tests/proxies).
pub const DEFAULT_API_BASE: &str = "https://api.twilio.com/2010-04-01/Accounts";

/// Per-segment-ish cap mirroring Python `MAX_SMS_LENGTH` (1600 chars).
pub const MAX_SMS_LENGTH: usize = 1600;

/// Maximum accepted inbound Twilio webhook POST body size, in bytes.
pub const WEBHOOK_MAX_BODY_BYTES: usize = 65_536;

/// Bounded acknowledged intake capacity for inbound SMS webhook events.
pub const WEBHOOK_INTAKE_CAPACITY: usize = 64;

/// Replay-deduplication TTL for accepted `MessageSid` values (24 hours).
pub const SID_DEDUP_TTL: Duration = Duration::from_secs(86_400);

/// Maximum number of `MessageSid` entries retained in the replay map.
pub const SID_DEDUP_MAX_ENTRIES: usize = 10_000;

/// Empty TwiML response returned on 200, 400, 403, and 413.
pub const EMPTY_TWIML: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Response></Response>";

/// Validate an explicit external Twilio webhook URL: HTTPS, non-empty
/// host, no username/password, and no fragment.
pub fn is_valid_webhook_url(raw: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(raw.trim()) else {
        return false;
    };
    url.scheme() == "https"
        && url.host_str().is_some_and(|h| !h.is_empty())
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
}

/// Strictly decode an `application/x-www-form-urlencoded` body.
///
/// Requires valid UTF-8 input, valid `%XX` hex escapes, valid UTF-8
/// decoded keys and values, and rejects duplicate keys (checked after
/// percent-decoding).
pub fn parse_strict_form(raw: &[u8]) -> Result<Vec<(String, String)>, &'static str> {
    let text = std::str::from_utf8(raw).map_err(|_| "invalid utf-8 in form body")?;
    let mut out = Vec::new();
    let mut seen_keys = HashSet::new();
    for pair in text.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_key, raw_val) = match pair.split_once('=') {
            Some((k, v)) => (k, v),
            None => (pair, ""),
        };
        let key = strict_percent_decode(raw_key)?;
        let val = strict_percent_decode(raw_val)?;
        if !seen_keys.insert(key.clone()) {
            return Err("duplicate form key");
        }
        out.push((key, val));
    }
    Ok(out)
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn strict_percent_decode(input: &str) -> Result<String, &'static str> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("truncated percent escape");
                }
                let hi = hex_digit(bytes[i + 1]).ok_or("invalid percent escape")?;
                let lo = hex_digit(bytes[i + 2]).ok_or("invalid percent escape")?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| "invalid utf-8 in form field")
}

/// Error returned by [`SmsAdapter::submit_webhook_form`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmsWebhookError {
    /// Invalid UTF-8, bad percent-encoding, duplicate key, or missing `From`/`MessageSid`.
    BadRequest,
    /// Missing/invalid configured webhook URL, auth token, or `X-Twilio-Signature`.
    Forbidden,
    /// Acknowledged intake refused or timed out.
    Unavailable(IntakeError),
}

struct SidDedup {
    entries: HashMap<String, Instant>,
    order: VecDeque<(String, Instant)>,
}

impl SidDedup {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn prune(&mut self, now: Instant) {
        while self.order.front().is_some_and(|(_, inserted_at)| {
            now.saturating_duration_since(*inserted_at) >= SID_DEDUP_TTL
        }) {
            let Some((sid, ts)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&sid) == Some(&ts) {
                self.entries.remove(&sid);
            }
        }
    }

    fn contains_unexpired(&self, sid: &str, now: Instant) -> bool {
        self.entries
            .get(sid)
            .is_some_and(|inserted_at| now.saturating_duration_since(*inserted_at) < SID_DEDUP_TTL)
    }

    fn record(&mut self, sid: &str, now: Instant) {
        self.prune(now);
        if self.contains_unexpired(sid, now) {
            return;
        }
        self.entries.insert(sid.to_owned(), now);
        self.order.push_back((sid.to_owned(), now));
        while self.entries.len() > SID_DEDUP_MAX_ENTRIES {
            let Some((oldest_sid, oldest_ts)) = self.order.pop_front() else {
                break;
            };
            if self.entries.get(&oldest_sid) == Some(&oldest_ts) {
                self.entries.remove(&oldest_sid);
            }
        }
    }
}

/// Build the Twilio Messages endpoint URL and Basic-auth header value.
pub fn messages_endpoint(api_base: &str, account_sid: &str, auth_token: &str) -> (String, String) {
    (
        format!("{}/{}/Messages.json", trim_base_url(api_base), account_sid),
        basic_auth_header(account_sid, auth_token),
    )
}

/// Build the ordered Twilio form fields (`From`, `To`, `Body`).
pub fn twilio_form(from_number: &str, to_number: &str, body: &str) -> Vec<(String, String)> {
    vec![
        ("From".to_owned(), from_number.to_owned()),
        ("To".to_owned(), to_number.to_owned()),
        ("Body".to_owned(), body.to_owned()),
    ]
}

/// Compute the expected `X-Twilio-Signature` value for a webhook:
/// base64(HMAC-SHA1(auth_token, url + concat(sorted k+v))).
pub fn twilio_signature(url: &str, params: &[(String, String)], auth_token: &str) -> String {
    let mut sorted: Vec<&(String, String)> = params.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut data = String::from(url);
    for (k, v) in sorted {
        data.push_str(k);
        data.push_str(v);
    }
    let mut mac = HmacSha1::new_from_slice(auth_token.as_bytes()).expect("hmac accepts any key");
    mac.update(data.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
}

/// Validate a Twilio webhook signature (fails closed on empty token).
pub fn validate_twilio_signature(
    url: &str,
    params: &[(String, String)],
    auth_token: &str,
    signature: &str,
) -> bool {
    if auth_token.is_empty() || signature.is_empty() {
        return false;
    }
    constant_time_eq(&twilio_signature(url, params, auth_token), signature)
}

/// Split outbound text into SMS chunks with `(i/n)` suffixes when more
/// than one chunk is needed, mirroring the Python `send_chunks` shape.
pub fn sms_chunks(content: &str) -> Vec<String> {
    let rough = chunk_text(content, MAX_SMS_LENGTH);
    if rough.len() <= 1 {
        return rough;
    }
    // Reserve room for the suffix so no chunk exceeds the cap.
    let total = rough.len();
    let width = total.to_string().len();
    let body_limit = MAX_SMS_LENGTH.saturating_sub(2 * width + 2).max(1);
    let chunks = chunk_text(content, body_limit);
    let n = chunks.len();
    chunks
        .into_iter()
        .enumerate()
        .map(|(i, c)| format!("{c} ({}/{n})", i + 1))
        .collect()
}

/// SMS adapter configuration (Twilio credentials).
#[derive(Debug, Clone, Default)]
pub struct SmsConfig {
    /// Twilio account SID (`TWILIO_ACCOUNT_SID`).
    pub account_sid: Option<String>,
    /// Twilio auth token (`TWILIO_AUTH_TOKEN`).
    pub auth_token: Option<String>,
    /// Sending number (`TWILIO_PHONE_NUMBER`).
    pub from_number: Option<String>,
    /// API base override (tests/proxies); defaults to [`DEFAULT_API_BASE`].
    pub api_base: Option<String>,
    /// Public webhook URL used for signature validation, when set.
    pub webhook_url: Option<String>,
}

impl SmsConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            account_sid: Some(resolve_setting(None, "TWILIO_ACCOUNT_SID", "")),
            auth_token: Some(resolve_setting(None, "TWILIO_AUTH_TOKEN", "")),
            from_number: Some(resolve_setting(None, "TWILIO_PHONE_NUMBER", "")),
            api_base: Some(resolve_setting(
                None,
                "TWILIO_API_BASE_URL",
                DEFAULT_API_BASE,
            )),
            webhook_url: Some(resolve_setting(None, "TWILIO_WEBHOOK_URL", "")),
        }
    }

    fn account_sid(&self) -> String {
        resolve_setting(self.account_sid.as_deref(), "TWILIO_ACCOUNT_SID", "")
    }

    fn auth_token(&self) -> String {
        resolve_setting(self.auth_token.as_deref(), "TWILIO_AUTH_TOKEN", "")
    }

    fn sender_number(&self) -> String {
        resolve_setting(self.from_number.as_deref(), "TWILIO_PHONE_NUMBER", "")
    }

    fn api_base(&self) -> String {
        resolve_setting(
            self.api_base.as_deref(),
            "TWILIO_API_BASE_URL",
            DEFAULT_API_BASE,
        )
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        let mut missing = Vec::new();
        if self.account_sid().is_empty() {
            missing.push("TWILIO_ACCOUNT_SID");
        }
        if self.auth_token().is_empty() {
            missing.push("TWILIO_AUTH_TOKEN");
        }
        if self.sender_number().is_empty() {
            missing.push("TWILIO_PHONE_NUMBER");
        }
        if missing.is_empty() {
            None
        } else {
            Some(format!(
                "SMS not configured ({} required)",
                missing.join(", ")
            ))
        }
    }
}

/// Normalise one inbound Twilio webhook form body.
///
/// Returns `Ok(None)` for echoes of our own sending number and for
/// replays of an already-seen `MessageSid` (when `seen_sids` is given);
/// `Err(Malformed)` when `From`/`Body` are missing.
pub fn parse_inbound_webhook(
    form_body: &str,
    own_number: &str,
    seen_sids: Option<&mut HashSet<String>>,
) -> Result<Option<InboundMessage>, AdapterError> {
    let fields = parse_form_urlencoded(form_body);
    let from = form_value(&fields, "From").unwrap_or("").trim();
    let body = form_value(&fields, "Body").unwrap_or("").trim();
    if from.is_empty() || body.is_empty() {
        return Err(malformed(PLATFORM, "webhook missing From/Body"));
    }
    if !own_number.is_empty() && from == own_number {
        return Ok(None);
    }
    let message_sid = form_value(&fields, "MessageSid").unwrap_or("");
    if let Some(seen) = seen_sids
        && !message_sid.is_empty()
        && !seen.insert(message_sid.to_owned())
    {
        return Ok(None);
    }
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: from.to_owned(),
        user_id: from.to_owned(),
        text: body.to_owned(),
        message_id: if message_sid.is_empty() {
            None
        } else {
            Some(message_sid.to_owned())
        },
        timestamp: now_unix_secs(),
    }))
}

/// Twilio SMS adapter implementing the frozen F3a contract.
pub struct SmsAdapter {
    transport: Arc<dyn HttpTransport>,
    config: SmsConfig,
    inbox: Arc<Inbox>,
    intake: WebhookIntake,
    seen_sids: Mutex<HashSet<String>>,
    sid_dedup: Mutex<SidDedup>,
    closed: AtomicBool,
}

impl SmsAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: SmsConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            intake: WebhookIntake::new(WEBHOOK_INTAKE_CAPACITY),
            seen_sids: Mutex::new(HashSet::new()),
            sid_dedup: Mutex::new(SidDedup::new()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one inbound webhook form body and queue it when valid.
    pub fn ingest_webhook(&self, form_body: &str) -> Result<Option<InboundMessage>, AdapterError> {
        let own = self.config.sender_number();
        let mut seen = self.seen_sids.lock().expect("lock");
        let parsed = parse_inbound_webhook(form_body, &own, Some(&mut seen))?;
        drop(seen);
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    /// Validate a webhook signature against the configured URL/token.
    pub fn validate_webhook_signature(&self, form_body: &str, signature: &str) -> bool {
        let Some(url) = self
            .config
            .webhook_url
            .as_deref()
            .filter(|u| !u.trim().is_empty())
        else {
            return false;
        };
        let fields = parse_form_urlencoded(form_body);
        validate_twilio_signature(url, &fields, &self.config.auth_token(), signature)
    }

    /// Verify, parse, deduplicate, and durably submit one Twilio webhook
    /// POST form body through [`WebhookIntake`].
    ///
    /// Returns `Ok(true)` when a new DM event was durably admitted, and
    /// `Ok(false)` when the request was valid and intentionally ignored
    /// (wrong `To`, empty `Body`, own-number echo, or unexpired replay).
    /// `MessageSid` is recorded in the TTL replay map only after
    /// `intake.submit` succeeds.
    pub async fn submit_webhook_form(
        &self,
        raw_body: &[u8],
        signature: &str,
    ) -> Result<bool, SmsWebhookError> {
        let fields = parse_strict_form(raw_body).map_err(|_| SmsWebhookError::BadRequest)?;
        let Some(url) = self
            .config
            .webhook_url
            .as_deref()
            .map(str::trim)
            .filter(|u| is_valid_webhook_url(u))
        else {
            return Err(SmsWebhookError::Forbidden);
        };
        let auth_token = self
            .config
            .auth_token
            .as_deref()
            .map(str::trim)
            .unwrap_or("");
        if !validate_twilio_signature(url, &fields, auth_token, signature) {
            return Err(SmsWebhookError::Forbidden);
        }
        let own = self
            .config
            .from_number
            .as_deref()
            .map(str::trim)
            .unwrap_or("");
        let to = form_value(&fields, "To").unwrap_or("").trim();
        if own.is_empty() || to != own {
            return Ok(false);
        }
        let from = form_value(&fields, "From").unwrap_or("").trim();
        let body = form_value(&fields, "Body").unwrap_or("").trim();
        if body.is_empty() || from == own {
            return Ok(false);
        }
        if from.is_empty() {
            return Err(SmsWebhookError::BadRequest);
        }
        let message_sid = form_value(&fields, "MessageSid").unwrap_or("").trim();
        if message_sid.is_empty() {
            return Err(SmsWebhookError::BadRequest);
        }
        if self.closed.load(Ordering::Relaxed) {
            return Err(SmsWebhookError::Unavailable(IntakeError::Closed));
        }
        let now = Instant::now();
        {
            let dedup = self.sid_dedup.lock().expect("sid dedup lock");
            if dedup.contains_unexpired(message_sid, now) {
                return Ok(false);
            }
        }
        let msg = InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: from.to_owned(),
            user_id: from.to_owned(),
            text: body.to_owned(),
            message_id: Some(message_sid.to_owned()),
            timestamp: now_unix_secs(),
        };
        let mut event = Event::legacy(msg);
        event.route.kind = Kind::Dm;
        event.event_id = message_sid.to_owned();
        self.intake
            .submit(vec![event])
            .await
            .map_err(SmsWebhookError::Unavailable)?;
        let mut dedup = self.sid_dedup.lock().expect("sid dedup lock");
        dedup.record(message_sid, Instant::now());
        Ok(true)
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for SmsAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "sms adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        let (url, auth) = messages_endpoint(
            &self.config.api_base(),
            &self.config.account_sid(),
            &self.config.auth_token(),
        );
        let from = self.config.sender_number();
        let mut last_sid = String::new();
        for chunk in sms_chunks(&msg.text) {
            let body = form_encode(&twilio_form(&from, &msg.chat_id, &chunk));
            let req = HttpRequest::new("POST", &url)
                .header("Authorization", auth.clone())
                .text_body("application/x-www-form-urlencoded", body.into_bytes());
            let resp = self
                .transport
                .request(req)
                .await
                .map_err(|e| transport_error(PLATFORM, &e))?;
            if resp.status >= 400 {
                let detail = resp
                    .json_value()
                    .ok()
                    .and_then(|v| {
                        v.get("message")
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned)
                    })
                    .unwrap_or_else(|| resp.text_lossy());
                let excerpt: String = detail.chars().take(200).collect();
                return Err(platform_error(
                    PLATFORM,
                    format!("Twilio {}: {}", resp.status, excerpt),
                ));
            }
            let data: Value = resp
                .json_value()
                .map_err(|e| malformed(PLATFORM, format!("invalid Twilio response: {e}")))?;
            last_sid = data
                .get("sid")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
        }
        Ok(last_sid)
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
    use serde_json::json;

    fn cfg() -> SmsConfig {
        SmsConfig {
            account_sid: Some("AC123".to_owned()),
            auth_token: Some("secret-token".to_owned()),
            from_number: Some("+15550001111".to_owned()),
            api_base: Some("http://twilio.test/api".to_owned()),
            webhook_url: Some("https://example.test/webhooks/twilio".to_owned()),
        }
    }

    fn outbound(text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: "+15559998888".to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_posts_form_with_basic_auth_and_returns_sid() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            201,
            &json!({"sid": "SM123", "status": "queued"}),
        )]));
        let adapter = SmsAdapter::new(fake.clone(), cfg());
        let receipt = adapter.send(&outbound("hello sms")).await.expect("send ok");
        assert_eq!(receipt, "SM123");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        let req = &reqs[0];
        assert_eq!(req.method, "POST");
        assert_eq!(req.url, "http://twilio.test/api/AC123/Messages.json");
        // Basic auth of "AC123:secret-token".
        assert_eq!(
            req.header_value("Authorization"),
            Some("Basic QUMxMjM6c2VjcmV0LXRva2Vu")
        );
        assert_eq!(
            req.header_value("Content-Type"),
            Some("application/x-www-form-urlencoded")
        );
        let fields = parse_form_urlencoded(&req.body_text());
        assert_eq!(form_value(&fields, "From"), Some("+15550001111"));
        assert_eq!(form_value(&fields, "To"), Some("+15559998888"));
        assert_eq!(form_value(&fields, "Body"), Some("hello sms"));
    }

    #[tokio::test]
    async fn long_message_chunks_with_suffixes() {
        let long = "word ".repeat(500); // 2500 chars > cap
        let chunks = sms_chunks(&long);
        assert!(chunks.len() >= 2);
        for (i, c) in chunks.iter().enumerate() {
            assert!(c.chars().count() <= MAX_SMS_LENGTH, "chunk {i} too long");
            assert!(
                c.ends_with(&format!("({}/{})", i + 1, chunks.len())),
                "chunk {i}: {c:?}"
            );
        }
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(201, &json!({"sid": "SMx"}))
        }));
        let adapter = SmsAdapter::new(fake.clone(), cfg());
        adapter.send(&outbound(&long)).await.expect("send ok");
        assert_eq!(fake.request_count(), chunks.len());
    }

    #[tokio::test]
    async fn twilio_error_body_maps_to_platform_error() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            400,
            &json!({"code": 21211, "message": "Invalid 'To' phone number"}),
        )]));
        let adapter = SmsAdapter::new(fake.clone(), cfg());
        let err = adapter.send(&outbound("hi")).await.expect_err("must fail");
        match err {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "sms");
                assert!(message.contains("Twilio 400"));
                assert!(message.contains("Invalid 'To' phone number"));
            }
            other => panic!("expected Platform, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn unconfigured_is_unavailable_without_network() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = SmsAdapter::new(fake.clone(), SmsConfig::default());
        match adapter.send(&outbound("hi")).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("TWILIO_ACCOUNT_SID"));
                assert!(reason.contains("TWILIO_AUTH_TOKEN"));
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);
    }

    #[test]
    fn inbound_webhook_parsing_echo_and_replay() {
        let mut seen = HashSet::new();
        let body = "From=%2B15559998888&To=%2B15550001111&Body=hello+there&MessageSid=SM42";
        let msg = parse_inbound_webhook(body, "+15550001111", Some(&mut seen))
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "sms");
        assert_eq!(msg.chat_id, "+15559998888");
        assert_eq!(msg.user_id, "+15559998888");
        assert_eq!(msg.text, "hello there");
        assert_eq!(msg.message_id.as_deref(), Some("SM42"));
        // Replay of the same SID is dropped.
        assert!(
            parse_inbound_webhook(body, "+15550001111", Some(&mut seen))
                .expect("ok")
                .is_none()
        );
        // Echo from own number dropped.
        let echo = "From=%2B15550001111&Body=loop&MessageSid=SM43";
        assert!(
            parse_inbound_webhook(echo, "+15550001111", Some(&mut seen))
                .expect("ok")
                .is_none()
        );
        // Missing fields are malformed, never a panic.
        assert!(matches!(
            parse_inbound_webhook("Body=only", "", None),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_inbound_webhook("", "", None),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_inbound_webhook("%=%&=%", "", None),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn twilio_signature_validates_and_rejects_tampering() {
        let url = "https://example.test/webhooks/twilio";
        let params = vec![
            ("From".to_owned(), "+15559998888".to_owned()),
            ("Body".to_owned(), "hello".to_owned()),
            ("MessageSid".to_owned(), "SM1".to_owned()),
        ];
        let sig = twilio_signature(url, &params, "secret-token");
        assert!(validate_twilio_signature(
            url,
            &params,
            "secret-token",
            &sig
        ));
        // Order of params must not matter (sorted before signing).
        let mut shuffled = params.clone();
        shuffled.reverse();
        assert!(validate_twilio_signature(
            url,
            &shuffled,
            "secret-token",
            &sig
        ));
        // Tampered body / wrong token / empty token all fail closed.
        let tampered = vec![
            ("From".to_owned(), "+15559998888".to_owned()),
            ("Body".to_owned(), "tampered".to_owned()),
        ];
        assert!(!validate_twilio_signature(
            url,
            &tampered,
            "secret-token",
            &sig
        ));
        assert!(!validate_twilio_signature(
            url,
            &params,
            "wrong-token",
            &sig
        ));
        assert!(!validate_twilio_signature(url, &params, "", &sig));
        assert!(!validate_twilio_signature(url, &params, "secret-token", ""));
    }

    #[tokio::test]
    async fn ingest_webhook_queues_and_signature_gate_via_adapter() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = SmsAdapter::new(fake, cfg());
        let body = "From=%2B15559998888&Body=ping&MessageSid=SM9";
        let fields = parse_form_urlencoded(body);
        let sig = twilio_signature(
            "https://example.test/webhooks/twilio",
            &fields,
            "secret-token",
        );
        assert!(adapter.validate_webhook_signature(body, &sig));
        assert!(!adapter.validate_webhook_signature(body, "bogus"));
        let queued = adapter
            .ingest_webhook(body)
            .expect("ingest ok")
            .expect("queued");
        assert_eq!(queued.text, "ping");
        assert_eq!(adapter.next_inbound().await.expect("inbound").text, "ping");
        let dup = adapter.ingest_webhook(body).expect("ok");
        assert!(dup.is_none(), "replayed SID must not re-queue");
    }

    #[test]
    fn strict_form_rejects_bad_encoding_and_duplicates() {
        let fields = parse_strict_form(b"From=%2B15550101&Body=hello+world&MessageSid=SM1")
            .expect("valid form");
        assert_eq!(form_value(&fields, "From"), Some("+15550101"));
        assert_eq!(form_value(&fields, "Body"), Some("hello world"));
        assert_eq!(form_value(&fields, "MessageSid"), Some("SM1"));

        assert!(parse_strict_form(b"\xff\xfe").is_err(), "invalid utf-8");
        assert!(parse_strict_form(b"Body=%").is_err(), "truncated %");
        assert!(parse_strict_form(b"Body=%2").is_err(), "short % escape");
        assert!(parse_strict_form(b"Body=%ZZ").is_err(), "non-hex % escape");
        assert!(
            parse_strict_form(b"Body=%FF").is_err(),
            "decoded invalid utf-8"
        );
        assert!(
            parse_strict_form(b"Body=a&Body=b").is_err(),
            "duplicate key must fail"
        );
        assert!(
            parse_strict_form(b"%42ody=a&Body=b").is_err(),
            "encoded duplicate key must fail"
        );
    }

    #[test]
    fn webhook_url_validation_requires_clean_https() {
        assert!(is_valid_webhook_url(
            "https://hooks.example.test/webhooks/sms/default"
        ));
        assert!(is_valid_webhook_url(
            "https://hooks.example.test/webhooks/sms/default?tenant=1"
        ));
        assert!(!is_valid_webhook_url("http://hooks.example.test/hook"));
        assert!(!is_valid_webhook_url(
            "https://user:pass@hooks.example.test/hook"
        ));
        assert!(!is_valid_webhook_url(
            "https://user@hooks.example.test/hook"
        ));
        assert!(!is_valid_webhook_url(
            "https://hooks.example.test/hook#frag"
        ));
        assert!(!is_valid_webhook_url("https://hooks.example.test/hook#"));
        assert!(!is_valid_webhook_url("not a url"));
    }

    #[tokio::test]
    async fn submit_webhook_form_dedups_only_after_settlement() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = Arc::new(SmsAdapter::new(fake, cfg()));
        let url = "https://example.test/webhooks/twilio";
        let raw = b"From=%2B15559998888&To=%2B15550001111&Body=hi&MessageSid=SM77";
        let fields = parse_strict_form(raw).expect("valid");
        let sig = twilio_signature(url, &fields, "secret-token");

        // Rejected settlement must NOT record MessageSid in the replay map.
        let submitter = Arc::clone(&adapter);
        let rejected = tokio::spawn(async move { submitter.submit_webhook_form(raw, &sig).await });
        let first = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("first event")
            .expect("event present");
        assert_eq!(first.event_id, "SM77");
        assert_eq!(first.route.kind, Kind::Dm);
        adapter.settled("SM77", false).await;
        assert_eq!(
            rejected.await.expect("join"),
            Err(SmsWebhookError::Unavailable(IntakeError::Retry))
        );

        // Retry after refused settlement must be accepted and queued again.
        let retry_sig = twilio_signature(url, &fields, "secret-token");
        let submitter2 = Arc::clone(&adapter);
        let accepted =
            tokio::spawn(async move { submitter2.submit_webhook_form(raw, &retry_sig).await });
        let second = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("retry event")
            .expect("event present");
        assert_eq!(second.event_id, "SM77");
        adapter.settled("SM77", true).await;
        assert_eq!(accepted.await.expect("join"), Ok(true));

        // Subsequent delivery with the same SID is deduplicated.
        let dup_sig = twilio_signature(url, &fields, "secret-token");
        assert_eq!(adapter.submit_webhook_form(raw, &dup_sig).await, Ok(false));

        // Missing MessageSid is rejected with BadRequest.
        let no_sid = b"From=%2B15559998888&To=%2B15550001111&Body=hi";
        let no_sid_fields = parse_strict_form(no_sid).expect("valid");
        let no_sid_sig = twilio_signature(url, &no_sid_fields, "secret-token");
        assert_eq!(
            adapter.submit_webhook_form(no_sid, &no_sid_sig).await,
            Err(SmsWebhookError::BadRequest)
        );

        // Wrong To / empty Body / own-number echo return Ok(false).
        for ignored in [
            b"From=%2B15559998888&To=%2B15550009999&Body=hi&MessageSid=SM78".as_slice(),
            b"From=%2B15559998888&To=%2B15550001111&Body=&MessageSid=SM79".as_slice(),
            b"From=%2B15550001111&To=%2B15550001111&Body=echo&MessageSid=SM80".as_slice(),
        ] {
            let f = parse_strict_form(ignored).expect("valid");
            let s = twilio_signature(url, &f, "secret-token");
            assert_eq!(adapter.submit_webhook_form(ignored, &s).await, Ok(false));
        }

        // Quiesce closes intake.
        adapter.quiesce().await.expect("quiesce");
        assert!(adapter.next_event().await.is_none());
    }
}
