//! SMS adapter (Twilio REST API).
//!
//! Wire contract mirrors the Python adapter byte-for-byte where it is
//! defined: `POST {base}/{account_sid}/Messages.json` with HTTP Basic
//! auth and a `From`/`To`/`Body` form body; inbound webhooks are
//! form-encoded (`From`, `To`, `Body`, `MessageSid`); webhook
//! signatures are HMAC-SHA1 over `url + sorted(k+v)` base64-encoded.

use crate::common::{
    Inbox, basic_auth_header, chunk_text, constant_time_eq, form_encode, form_value, malformed,
    now_unix_secs, parse_form_urlencoded, platform_error, resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, transport_error};
use base64::Engine as _;
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use hmac::{Hmac, KeyInit, Mac};
use serde_json::Value;
use sha1::Sha1;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

type HmacSha1 = Hmac<Sha1>;

/// Platform id for this adapter.
pub const PLATFORM: &str = "sms";

/// Twilio account API base (no port; overridable for tests/proxies).
pub const DEFAULT_API_BASE: &str = "https://api.twilio.com/2010-04-01/Accounts";

/// Per-segment-ish cap mirroring Python `MAX_SMS_LENGTH` (1600 chars).
pub const MAX_SMS_LENGTH: usize = 1600;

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
    seen_sids: Mutex<HashSet<String>>,
    closed: AtomicBool,
}

impl SmsAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: SmsConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            seen_sids: Mutex::new(HashSet::new()),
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
}
