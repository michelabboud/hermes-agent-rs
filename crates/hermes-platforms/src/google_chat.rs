//! Google Chat adapter (Chat REST API + HTTP/Pub/Sub-push inbound), a
//! port of upstream `plugins/platforms/google_chat/adapter.py`.
//!
//! Outbound text is `POST {api_base}/{chat_id}/messages` with a Bearer
//! access token and a `{"text": …}` body (upstream standalone REST
//! shape; the thread reply option mirrors `_create_kwargs`). Inbound
//! handling covers upstream's three envelope formats: Workspace
//! Add-ons `chat.messagePayload`, native Chat API
//! `{"type":"MESSAGE",…}`, and the relay/flat shape — plus the
//! Pub/Sub *push* envelope (`message.data` base64) that delivers the
//! same payloads over HTTPS.
//!
//! Named refusals (never silently faked):
//! - Service-account key → OAuth access-token exchange and ADC
//!   resolution are not ported. [`GoogleChatConfig::access_token`]
//!   must be injected by the integration stage (resolving
//!   `GOOGLE_CHAT_SERVICE_ACCOUNT_JSON` / ADC); without it `send`
//!   fails [`AdapterError::Unavailable`] naming the refusal.
//! - Pub/Sub *pull* subscriptions (gRPC streaming pull, upstream's
//!   default inbound) are not ported: there is no gRPC client here.
//!   HTTP callbacks and Pub/Sub push envelopes are handled instead.
//! - Google ID-token *signature* verification (JWKS/RS256) for HTTP
//!   callbacks is behind the injected [`IdTokenVerifier`] seam; with
//!   no verifier, [`verify_http_event_request`] refuses with
//!   `google_chat_id_token_verifier_not_injected`. Audience and
//!   sender-email claim checks run on whatever the verifier returns.
//! - Cards, native file upload (per-user OAuth `media.upload`),
//!   typing cards, and the `/setup-files` intercept are not ported;
//!   the F3a contract here is text in / text out.

use crate::common::intake::{IntakeError, WebhookIntake};
use crate::common::{
    Inbox, bearer_header, chunk_text, json_str, malformed, now_unix_secs, parse_iso8601_secs,
    platform_error, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use base64::Engine as _;
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub mod auth;
pub mod pull;

/// Platform id for this adapter (upstream plugin name).
pub const PLATFORM: &str = "google_chat";

/// Default Chat API base (upstream standalone sender base).
pub const CHAT_API_BASE: &str = "https://chat.googleapis.com/v1";

/// Chat text cap with margin (upstream `_MAX_TEXT_LENGTH` = 4000;
/// the service cap is 4096).
pub const MAX_TEXT_LENGTH: usize = 4000;

/// Named refusal: SA-key/ADC token exchange is integration-owned.
pub const SA_TOKEN_REFUSAL: &str = "google_chat_sa_credentials_not_injected: \
    service-account/ADC access-token exchange is not ported here; inject a \
    fresh access token via GoogleChatConfig.access_token (integration stage \
    resolves GOOGLE_CHAT_SERVICE_ACCOUNT_JSON / ADC)";

/// Named refusal: native Pub/Sub pull (gRPC) is not ported.
pub const PUBSUB_PULL_REFUSAL: &str = "google_chat_pubsub_pull_not_ported: \
    gRPC streaming-pull inbound is not implemented; use HTTP callbacks \
    (dispatch_http_event) or Pub/Sub push envelopes (parse_pubsub_push)";

/// Named refusal code: no ID-token verifier injected.
pub const ID_TOKEN_VERIFIER_CODE: &str = "google_chat_id_token_verifier_not_injected";

fn nonempty(value: &Option<String>) -> Option<String> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Google Chat adapter configuration. The access token and HTTP-event
/// verification settings arrive here from the integration stage;
/// nothing is read from the environment.
#[derive(Debug, Clone, Default)]
pub struct GoogleChatConfig {
    /// Chat API base URL (default [`CHAT_API_BASE`]).
    pub api_base: Option<String>,
    /// OAuth2 access token for `chat.googleapis.com` (see
    /// [`SA_TOKEN_REFUSAL`]).
    pub access_token: Option<String>,
    /// GCP project id (`GOOGLE_CHAT_PROJECT_ID` upstream).
    pub project_id: Option<String>,
    /// Pub/Sub subscription path
    /// `projects/<project>/subscriptions/<sub>` (pull mode upstream;
    /// see [`PUBSUB_PULL_REFUSAL`]).
    pub subscription_name: Option<String>,
    /// Authenticated HTTP events callback URL; selects HTTP inbound
    /// mode in [`GoogleChatConfig::validate_config`].
    pub http_events_url: Option<String>,
    /// Expected audience for HTTP-event bearer tokens (defaults to
    /// `http_events_url` upstream).
    pub http_events_audience: Option<String>,
    /// Expected Google service-account email(s) behind HTTP-event
    /// bearer tokens (comma-separated upstream).
    pub http_events_service_account_email: Option<String>,
}

impl GoogleChatConfig {
    fn resolved_api_base(&self) -> String {
        trim_base_url(&nonempty(&self.api_base).unwrap_or_else(|| CHAT_API_BASE.to_owned()))
    }

    /// Human-readable reason the adapter cannot send, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if nonempty(&self.access_token).is_none() {
            return Some(SA_TOKEN_REFUSAL.to_owned());
        }
        None
    }

    /// Port of upstream `_validate_config`: returns
    /// `(project_id, subscription_path)` where the subscription is
    /// `None` in HTTP-callback mode. `Err` carries upstream's
    /// sanitized message.
    pub fn validate_config(&self) -> Result<(String, Option<String>), String> {
        let project_id = nonempty(&self.project_id).unwrap_or_default();
        let subscription = nonempty(&self.subscription_name).unwrap_or_default();
        let http_events_url = nonempty(&self.http_events_url).unwrap_or_default();
        if !subscription.is_empty() {
            let Some(captured_project) = parse_subscription_project(&subscription) else {
                return Err(
                    "GOOGLE_CHAT_SUBSCRIPTION_NAME must match 'projects/<project>/subscriptions/<sub>'."
                        .to_owned(),
                );
            };
            if !project_id.is_empty() && captured_project != project_id {
                return Err(
                    "project_id in GOOGLE_CHAT_PROJECT_ID does not match the project embedded in GOOGLE_CHAT_SUBSCRIPTION_NAME."
                        .to_owned(),
                );
            }
            return Ok((
                if project_id.is_empty() {
                    captured_project
                } else {
                    project_id
                },
                Some(subscription),
            ));
        }
        if !http_events_url.is_empty() {
            return Ok((project_id, None));
        }
        if project_id.is_empty() {
            return Err("GOOGLE_CHAT_PROJECT_ID (or GOOGLE_CLOUD_PROJECT) is not set.".to_owned());
        }
        Err(
            "GOOGLE_CHAT_SUBSCRIPTION_NAME (or GOOGLE_CHAT_SUBSCRIPTION) is not set. \
             Set GOOGLE_CHAT_HTTP_EVENTS_URL for HTTP callback mode."
                .to_owned(),
        )
    }

    /// Expected HTTP-event audience: explicit value, else the events
    /// URL (upstream defaulting).
    pub fn http_events_audience(&self) -> Option<String> {
        nonempty(&self.http_events_audience).or_else(|| nonempty(&self.http_events_url))
    }
}

/// Extract the `<project>` segment from
/// `projects/<project>/subscriptions/<sub>`; `None` when malformed
/// (upstream `_SUBSCRIPTION_PATH_RE`).
pub fn parse_subscription_project(subscription: &str) -> Option<String> {
    let parts: Vec<&str> = subscription.split('/').collect();
    if parts.len() == 4 && parts[0] == "projects" && parts[2] == "subscriptions" {
        let project = parts[1].trim();
        let sub = parts[3].trim();
        if !project.is_empty() && !sub.is_empty() {
            return Some(project.to_owned());
        }
    }
    None
}

/// Build a message body (upstream `_thread_body`): `{"text": …}` plus
/// `thread.name` when replying into a thread.
pub fn thread_body(text: &str, thread_id: Option<&str>) -> Value {
    let mut body = json!({ "text": text });
    if let Some(thread) = thread_id.filter(|s| !s.trim().is_empty()) {
        body["thread"] = json!({ "name": thread.trim() });
    }
    body
}

/// Build the `messages.create` URL. With `thread.name` the
/// `messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD` query is
/// required or `thread.name` is silently ignored (upstream
/// `_create_kwargs`).
pub fn create_url(api_base: &str, chat_id: &str, thread_id: Option<&str>) -> String {
    let base = format!("{}/{}/messages", trim_base_url(api_base), chat_id.trim());
    match thread_id.filter(|s| !s.trim().is_empty()) {
        Some(_) => format!("{base}?messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD"),
        None => base,
    }
}

/// Extract `(message, space)` from an inbound envelope (upstream
/// `_extract_message_payload`): Workspace Add-ons
/// `{"chat":{"messagePayload":…}}`, native
/// `{"type":"MESSAGE","message":…,"space":…}`, or the relay/flat
/// `{"event_type","sender_email","text",…}` shape (a Chat-shaped
/// message is synthesized). `None` for unknown/non-MESSAGE envelopes.
pub fn extract_message_payload(envelope: &Value) -> Option<(Value, Value)> {
    let wrapper = envelope
        .get("chat")
        .and_then(|c| c.get("messagePayload"))
        .filter(|v| v.is_object());
    if let Some(wrapper) = wrapper {
        let msg = wrapper.get("message").cloned().unwrap_or(Value::Null);
        let space = wrapper
            .get("space")
            .cloned()
            .filter(|v| v.is_object())
            .or_else(|| msg.get("space").cloned())
            .unwrap_or(Value::Null);
        return Some((msg, space));
    }
    if let Some(msg) = envelope.get("message").filter(|v| v.is_object()) {
        if json_str(envelope, "type") != "MESSAGE" {
            return None;
        }
        let space = envelope
            .get("space")
            .cloned()
            .filter(|v| v.is_object())
            .or_else(|| msg.get("space").cloned())
            .unwrap_or(Value::Null);
        return Some((msg.clone(), space));
    }
    if envelope.get("event_type").is_some() || envelope.get("sender_email").is_some() {
        if envelope
            .get("event_type")
            .and_then(Value::as_str)
            .unwrap_or("MESSAGE")
            != "MESSAGE"
        {
            return None;
        }
        let sender_email = json_str(envelope, "sender_email").trim().to_owned();
        let text = json_str(envelope, "text").to_owned();
        let sender_type_raw = json_str(envelope, "sender_type")
            .trim()
            .to_ascii_uppercase();
        let sender_type = if sender_type_raw == "BOT" {
            "BOT"
        } else {
            "HUMAN"
        };
        let surrogate = format!(
            "users/relay-{}",
            sender_email.replace('@', "_at_").replace('.', "_")
        );
        let display = {
            let name = json_str(envelope, "sender_display_name").trim();
            if name.is_empty() {
                let seed = if sender_email.is_empty() {
                    "Unknown"
                } else {
                    &sender_email
                };
                seed.to_owned()
            } else {
                name.to_owned()
            }
        };
        let mut msg = json!({
            "name": json_str(envelope, "message_name"),
            "sender": {
                "name": surrogate,
                "email": sender_email,
                "displayName": display,
                "type": sender_type,
            },
            "text": text,
            "argumentText": text,
        });
        let thread_name = json_str(envelope, "thread_name").trim();
        if !thread_name.is_empty() {
            msg["thread"] = json!({ "name": thread_name });
        }
        let space_type = {
            let t = json_str(envelope, "space_type").trim();
            if t.is_empty() { "SPACE" } else { t }
        };
        let space = json!({
            "name": json_str(envelope, "space_name"),
            "spaceType": space_type,
        });
        return Some((msg, space));
    }
    None
}

/// Pure inbound normalisation (upstream `_build_message_event` text
/// path): `None` for unknown envelopes and bot-sourced messages
/// (self-filter). `user_id` is the sender email (upstream canonical
/// id), falling back to the `users/{id}` resource name; `chat_id` is
/// the space resource name. Attachment download is not ported (named
/// refusal in the module docs).
pub fn parse_envelope(envelope: &Value) -> Option<InboundMessage> {
    let (msg, space) = extract_message_payload(envelope)?;
    let sender = msg.get("sender").cloned().unwrap_or(Value::Null);
    if json_str(&sender, "type") == "BOT" {
        return None;
    }
    let space_name = json_str(&space, "name").trim().to_owned();
    let text_raw = {
        let argument = json_str(&msg, "argumentText");
        if !argument.trim().is_empty() {
            argument.to_owned()
        } else {
            json_str(&msg, "text").to_owned()
        }
    };
    let mut text = text_raw.trim().to_owned();
    let slash = msg.get("slashCommand").cloned().unwrap_or(Value::Null);
    if slash.is_object() {
        let command_id = json_str(&slash, "commandId").trim().to_owned();
        if !command_id.is_empty() && !text.starts_with('/') {
            text = format!("/cmd_{command_id} {text}").trim().to_owned();
        }
    }
    let email = json_str(&sender, "email").trim().to_owned();
    let sender_name = json_str(&sender, "name").trim().to_owned();
    let user_id = if !email.is_empty() {
        email
    } else {
        sender_name
    };
    let timestamp = parse_iso8601_secs(json_str(&msg, "createTime"))
        .filter(|t| *t > 0.0)
        .unwrap_or_else(now_unix_secs);
    let message_id = {
        let name = json_str(&msg, "name").trim().to_owned();
        if name.is_empty() { None } else { Some(name) }
    };
    Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: space_name,
        user_id,
        text,
        message_id,
        timestamp,
    })
}

/// Parse a Pub/Sub *push* envelope
/// (`{"message":{"data":"<base64 JSON>","attributes":{"ce-type":…}},
/// "subscription":…}`) into an inbound message. Membership and
/// card/widget events return `Ok(None)` (upstream acks and drops
/// them); malformed base64/JSON is a loud [`AdapterError::Malformed`].
pub fn parse_pubsub_push(push_envelope: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    let message = push_envelope
        .get("message")
        .filter(|v| v.is_object())
        .ok_or_else(|| malformed(PLATFORM, "pubsub push envelope has no message object"))?;
    let data_b64 = json_str(message, "data");
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(data_b64.trim())
        .map_err(|e| malformed(PLATFORM, format!("pubsub push data is not base64: {e}")))?;
    let envelope: Value = serde_json::from_slice(&decoded)
        .map_err(|e| malformed(PLATFORM, format!("pubsub push data is not JSON: {e}")))?;
    let ce_type = message
        .get("attributes")
        .and_then(|a| a.get("ce-type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if ce_type.contains("membership") || ce_type.contains("MEMBERSHIP") {
        return Ok(None);
    }
    if ce_type.contains("widget") || ce_type.to_lowercase().contains("card") {
        return Ok(None);
    }
    Ok(parse_envelope(&envelope))
}

/// Verifies a Google ID token (signature, expiry, audience) and
/// returns the token's email claim. Injected by the integration
/// stage; see the module-level named refusal.
pub trait IdTokenVerifier: Send + Sync {
    /// Verify `token` for `audience`; `Ok(email)` on success.
    fn verify_id_token(&self, token: &str, audience: &str) -> Result<String, String>;
}

/// Port of upstream `verify_http_event_request` claim logic. Returns
/// `(accepted, code)` with upstream's refusal codes. Without an
/// injected verifier the answer is always
/// `(false, ID_TOKEN_VERIFIER_CODE)` — a named refusal, never a
/// silent accept.
pub fn verify_http_event_request(
    auth_header: &str,
    audience: Option<&str>,
    expected_emails: Option<&str>,
    verifier: Option<&dyn IdTokenVerifier>,
) -> (bool, &'static str) {
    let audience = audience.map(str::trim).filter(|s| !s.is_empty());
    let expected_raw = expected_emails.unwrap_or("").trim();
    if audience.is_none() || expected_raw.is_empty() {
        return (false, "google_chat_http_events_not_configured");
    }
    let token = match auth_header.strip_prefix("Bearer ") {
        Some(rest) => rest.trim(),
        None => "",
    };
    if token.is_empty() {
        return (false, "missing_google_bearer");
    }
    let Some(verifier) = verifier else {
        return (false, ID_TOKEN_VERIFIER_CODE);
    };
    let email = match verifier.verify_id_token(token, audience.expect("checked above")) {
        Ok(email) => email,
        Err(_) => return (false, "invalid_google_bearer"),
    };
    let expected: Vec<String> = expected_raw
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if !expected.contains(&email.trim().to_lowercase()) {
        return (false, "unexpected_google_bearer_identity");
    }
    (true, "")
}

/// Parse a Google Chat envelope into a rich Plan 01 [`Event`] preserving
/// space kind (`DM` vs `GROUP` vs `THREAD`) and qualified thread name
/// (`spaces/.../threads/...`). Returns `None` for non-MESSAGE envelopes
/// and bot-sourced messages.
pub fn parse_event_with_route(envelope: &Value) -> Option<Event> {
    let (msg_val, space_val) = extract_message_payload(envelope)?;
    let msg = parse_envelope(envelope)?;
    let space_type = {
        let t = json_str(&space_val, "type");
        if t.trim().is_empty() {
            json_str(&space_val, "spaceType")
        } else {
            t
        }
        .trim()
        .to_ascii_uppercase()
    };
    let thread_name = msg_val
        .get("thread")
        .and_then(|t| t.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let kind = match space_type.as_str() {
        "DM" | "DIRECT_MESSAGE" => Kind::Dm,
        _ if thread_name.is_some() => Kind::Thread,
        _ => Kind::Group,
    };
    let mut event = Event::legacy(msg);
    event.route.kind = kind;
    event.route.thread = thread_name;
    Some(event)
}

/// Parse a Pub/Sub *push* envelope into a rich Plan 01 [`Event`] preserving
/// space kind and thread name. Membership and card/widget events return
/// `Ok(None)`; malformed base64/JSON returns [`AdapterError::Malformed`].
pub fn parse_pubsub_push_event(push_envelope: &Value) -> Result<Option<Event>, AdapterError> {
    let message = push_envelope
        .get("message")
        .filter(|v| v.is_object())
        .ok_or_else(|| malformed(PLATFORM, "pubsub push envelope has no message object"))?;
    let data_b64 = json_str(message, "data");
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(data_b64.trim())
        .map_err(|e| malformed(PLATFORM, format!("pubsub push data is not base64: {e}")))?;
    let envelope: Value = serde_json::from_slice(&decoded)
        .map_err(|e| malformed(PLATFORM, format!("pubsub push data is not JSON: {e}")))?;
    let ce_type = message
        .get("attributes")
        .and_then(|a| a.get("ce-type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if ce_type.contains("membership") || ce_type.contains("MEMBERSHIP") {
        return Ok(None);
    }
    if ce_type.contains("widget") || ce_type.to_lowercase().contains("card") {
        return Ok(None);
    }
    Ok(parse_event_with_route(&envelope))
}

/// Google Chat adapter over an injected [`HttpTransport`]. Inbound
/// envelopes are fed via [`GoogleChatAdapter::ingest_envelope`] /
/// [`GoogleChatAdapter::ingest_pubsub_push`] (legacy inbox) or
/// [`GoogleChatAdapter::submit_http_event`] (acknowledged live intake).
pub struct GoogleChatAdapter {
    transport: Arc<dyn HttpTransport>,
    config: GoogleChatConfig,
    tokens: Option<Arc<auth::ServiceAccountTokens>>,
    pull: Option<Arc<pull::PullState>>,
    inbox: Arc<Inbox>,
    intake: WebhookIntake,
    closed: AtomicBool,
    seen_names: Mutex<VecDeque<String>>,
}

const DEDUP_CAPACITY: usize = 5000;
const HTTP_INTAKE_CAPACITY: usize = 64;

impl GoogleChatAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: GoogleChatConfig) -> Self {
        Self {
            transport,
            config,
            tokens: None,
            pull: None,
            inbox: Arc::new(Inbox::default()),
            intake: WebhookIntake::new(HTTP_INTAKE_CAPACITY),
            closed: AtomicBool::new(false),
            seen_names: Mutex::new(VecDeque::new()),
        }
    }

    /// Attach a [`auth::ServiceAccountTokens`] exchanger for outbound OAuth
    /// bearer resolution when no static `access_token` is configured.
    pub fn with_tokens(mut self, tokens: Arc<auth::ServiceAccountTokens>) -> Self {
        self.tokens = Some(tokens);
        self
    }

    /// Attach a Pub/Sub [`pull::PullState`] so [`PlatformAdapter::next_event`],
    /// [`PlatformAdapter::settled`], [`PlatformAdapter::quiesce`], and
    /// [`PlatformAdapter::shutdown`] operate on the pull queue instead of
    /// HTTP [`WebhookIntake`].
    pub fn with_pull(mut self, pull: Arc<pull::PullState>) -> Self {
        self.pull = Some(pull);
        self
    }

    /// Shared inbox handle (for legacy callers).
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    fn is_name_seen(&self, name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        let seen = self.seen_names.lock().expect("dedup lock");
        seen.iter().any(|existing| existing == name)
    }

    fn record_name(&self, name: &str) {
        if name.is_empty() {
            return;
        }
        let mut seen = self.seen_names.lock().expect("dedup lock");
        if seen.iter().any(|existing| existing == name) {
            return;
        }
        seen.push_back(name.to_owned());
        while seen.len() > DEDUP_CAPACITY {
            seen.pop_front();
        }
    }

    fn dedup_seen(&self, name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        if self.is_name_seen(name) {
            return true;
        }
        self.record_name(name);
        false
    }

    /// Submit an already-parsed [`Event`] through acknowledged [`WebhookIntake`],
    /// recording its message name for dedup only after durable acceptance.
    pub async fn submit_event(&self, event: Event) -> Result<bool, IntakeError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(IntakeError::Closed);
        }
        let msg_name = event.msg.message_id.clone().unwrap_or_default();
        if self.is_name_seen(&msg_name) {
            return Ok(false);
        }
        self.intake.submit(vec![event]).await?;
        self.record_name(&msg_name);
        Ok(true)
    }

    /// Parse a direct/Add-ons/relay HTTP event envelope and submit it through
    /// acknowledged [`WebhookIntake`]. Returns `Ok(false)` for ignored or
    /// duplicate events.
    pub async fn submit_http_event(&self, envelope: &Value) -> Result<bool, IntakeError> {
        let Some(event) = parse_event_with_route(envelope) else {
            return Ok(false);
        };
        self.submit_event(event).await
    }

    async fn resolve_bearer_token(&self) -> Result<String, AdapterError> {
        if let Some(static_tok) = nonempty(&self.config.access_token) {
            return Ok(static_tok);
        }
        if let Some(tokens) = self.tokens.as_ref() {
            return tokens.access_token().await;
        }
        Err(AdapterError::Unavailable(SA_TOKEN_REFUSAL.to_owned()))
    }

    async fn send_with_thread(
        &self,
        msg: &OutboundMessage,
        thread_id: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "google_chat adapter shut down".to_owned(),
            ));
        }
        if msg.text.trim().is_empty() {
            // Upstream returns SendResult(success=False, error="empty message").
            return Err(platform_error(PLATFORM, "empty message"));
        }
        // Resolve token once per send before posting chunks.
        let token = self.resolve_bearer_token().await?;
        let mut last_receipt = String::new();
        for chunk in chunk_text(&msg.text, MAX_TEXT_LENGTH) {
            let body = thread_body(&chunk, thread_id);
            let url = create_url(&self.config.resolved_api_base(), &msg.chat_id, thread_id);
            let req = HttpRequest::new("POST", url)
                .header("Authorization", bearer_header(&token))
                .json(&body);
            let resp = self
                .transport
                .request(req)
                .await
                .map_err(|e| transport_error(PLATFORM, &e))?;
            let resp = ensure_success(PLATFORM, resp)?;
            let data: Value = resp.json_value().unwrap_or(Value::Null);
            last_receipt = data
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(crate::common::now_millis_string);
        }
        Ok(last_receipt)
    }

    fn queue_parsed(
        &self,
        parsed: Option<InboundMessage>,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let Some(msg) = parsed else {
            return Ok(None);
        };
        if self.dedup_seen(msg.message_id.as_deref().unwrap_or("")) {
            return Ok(None);
        }
        let queued = self.inbox.push(msg.clone());
        Ok(queued.then_some(msg))
    }

    /// Normalise one provider envelope (HTTP callback or decoded
    /// Pub/Sub message), applying upstream's BOT self-filter and
    /// name dedup, and queue it when dispatchable.
    pub fn ingest_envelope(
        &self,
        envelope: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        self.queue_parsed(parse_envelope(envelope))
    }

    /// Ingest one Pub/Sub push envelope (base64 `message.data`).
    pub fn ingest_pubsub_push(
        &self,
        push_envelope: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        self.queue_parsed(parse_pubsub_push(push_envelope)?)
    }

    /// Verify an HTTP-callback `Authorization` header against this
    /// adapter's configured audience/expected senders, using the
    /// injected verifier when the caller supplies one (see
    /// [`verify_http_event_request`]).
    pub fn verify_http_event(
        &self,
        auth_header: &str,
        verifier: Option<&dyn IdTokenVerifier>,
    ) -> (bool, &'static str) {
        verify_http_event_request(
            auth_header,
            self.config.http_events_audience().as_deref(),
            nonempty(&self.config.http_events_service_account_email).as_deref(),
            verifier,
        )
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for GoogleChatAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        // F3a reply_to carries a message id upstream; a thread
        // resource name (`threads/…`) replies into that thread.
        let thread_id = msg
            .reply_to
            .as_deref()
            .map(str::trim)
            .filter(|s| s.starts_with("threads/"));
        self.send_with_thread(msg, thread_id).await
    }

    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "send_to"));
        }
        let thread = route
            .thread
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(thread_name) = thread {
            let prefix = format!("{}/threads/", route.chat.trim_end_matches('/'));
            if !thread_name.starts_with(&prefix) {
                return Err(malformed(
                    PLATFORM,
                    "google_chat thread does not belong to target space",
                ));
            }
            return self.send_with_thread(msg, Some(thread_name)).await;
        }
        self.send(msg).await
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn next_event(&self) -> Option<Event> {
        if let Some(pull) = self.pull.as_ref() {
            pull.next().await
        } else {
            self.intake.next().await
        }
    }

    async fn settled(&self, event_id: &str, accepted: bool) {
        if let Some(pull) = self.pull.as_ref() {
            pull.settled(event_id, accepted);
        } else {
            self.intake.settled(event_id, accepted);
        }
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.closed.store(true, Ordering::Relaxed);
        if let Some(pull) = self.pull.as_ref() {
            pull.close();
        }
        self.intake.close();
        Ok(())
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        if let Some(pull) = self.pull.as_ref() {
            pull.close();
        }
        self.intake.close();
        self.inbox.close();
        self.inbox.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{FakeTransport, HttpResponse};

    fn cfg() -> GoogleChatConfig {
        GoogleChatConfig {
            api_base: None,
            access_token: Some("tok_test".to_owned()),
            project_id: Some("proj-1".to_owned()),
            subscription_name: None,
            http_events_url: Some("https://hooks.test/google".to_owned()),
            http_events_audience: None,
            http_events_service_account_email: Some(
                "events@proj-1.iam.gserviceaccount.com".to_owned(),
            ),
        }
    }

    fn outbound(chat: &str, text: &str, reply_to: Option<&str>) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: reply_to.map(ToOwned::to_owned),
        }
    }

    fn native_envelope() -> Value {
        json!({
            "type": "MESSAGE",
            "eventTime": "2026-01-02T03:04:05Z",
            "space": {"name": "spaces/AAA", "type": "DM", "displayName": "Ada"},
            "message": {
                "name": "spaces/AAA/messages/1",
                "sender": {"name": "users/123", "email": "ada@test.dev", "displayName": "Ada", "type": "HUMAN"},
                "createTime": "2026-01-02T03:04:05Z",
                "text": "hello chat",
                "thread": {"name": "spaces/AAA/threads/t1"}
            }
        })
    }

    #[tokio::test]
    async fn text_send_posts_chat_api_shape_and_returns_name() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"name": "spaces/AAA/messages/42"}),
        )]));
        let adapter = GoogleChatAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("spaces/AAA", "hello chat", None))
            .await
            .expect("send ok");
        assert_eq!(receipt, "spaces/AAA/messages/42");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(
            reqs[0].url,
            "https://chat.googleapis.com/v1/spaces/AAA/messages"
        );
        assert_eq!(
            reqs[0].header_value("authorization"),
            Some("Bearer tok_test")
        );
        let body = reqs[0].body_json().expect("json body");
        assert_eq!(body["text"], "hello chat");
        assert!(body.get("thread").is_none());
    }

    #[tokio::test]
    async fn thread_reply_uses_reply_fallback_option_and_chunks_at_4000() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"name": "spaces/AAA/messages/x"}))
        }));
        let adapter = GoogleChatAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("spaces/AAA", "hi", Some("threads/t1")))
            .await
            .expect("thread send ok");
        let req = &fake.requests()[0];
        assert_eq!(
            req.url,
            "https://chat.googleapis.com/v1/spaces/AAA/messages?messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD"
        );
        assert_eq!(
            req.body_json().expect("json")["thread"]["name"],
            "threads/t1"
        );

        let long = "y".repeat(MAX_TEXT_LENGTH + 5);
        adapter
            .send(&outbound("spaces/AAA", &long, None))
            .await
            .expect("chunked ok");
        assert_eq!(fake.request_count(), 3, "1 thread + 2 chunks");
    }

    #[tokio::test]
    async fn missing_token_is_named_refusal_and_http_errors_map() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::text(
            403,
            "Forbidden: bot removed",
        )]));
        let no_token = GoogleChatAdapter::new(
            fake.clone(),
            GoogleChatConfig {
                access_token: None,
                ..cfg()
            },
        );
        match no_token.send(&outbound("spaces/AAA", "hi", None)).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(
                    reason.contains("google_chat_sa_credentials_not_injected"),
                    "{reason}"
                );
                assert!(reason.contains("access_token"), "{reason}");
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);

        let adapter = GoogleChatAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("spaces/AAA", "hi", None))
            .await
            .expect_err("403");
        assert!(err.to_string().contains("403"), "{err}");
        assert!(err.to_string().contains("Forbidden: bot removed"), "{err}");

        let empty = adapter
            .send(&outbound("spaces/AAA", "  ", None))
            .await
            .expect_err("empty");
        assert!(empty.to_string().contains("empty message"), "{empty}");
        assert_eq!(fake.request_count(), 1);
    }

    #[test]
    fn validate_config_mirrors_upstream() {
        let sub = GoogleChatConfig {
            project_id: None,
            subscription_name: Some("projects/proj-1/subscriptions/sub-9".to_owned()),
            ..cfg()
        };
        assert_eq!(
            sub.validate_config().expect("subscription ok"),
            (
                "proj-1".to_owned(),
                Some("projects/proj-1/subscriptions/sub-9".to_owned())
            )
        );
        let mismatch = GoogleChatConfig {
            project_id: Some("other".to_owned()),
            ..sub.clone()
        };
        assert!(
            mismatch
                .validate_config()
                .expect_err("mismatch")
                .contains("does not match")
        );
        let malformed_sub = GoogleChatConfig {
            subscription_name: Some("not-a-path".to_owned()),
            ..cfg()
        };
        assert!(
            malformed_sub
                .validate_config()
                .expect_err("shape")
                .contains("must match")
        );
        assert_eq!(
            cfg().validate_config().expect("http mode ok"),
            ("proj-1".to_owned(), None)
        );
        let bare = GoogleChatConfig {
            project_id: None,
            subscription_name: None,
            http_events_url: None,
            ..cfg()
        };
        assert!(
            bare.validate_config()
                .expect_err("nothing set")
                .contains("GOOGLE_CHAT_PROJECT_ID")
        );
        let project_only = GoogleChatConfig {
            subscription_name: None,
            http_events_url: None,
            ..cfg()
        };
        assert!(
            project_only
                .validate_config()
                .expect_err("no inbound channel")
                .contains("GOOGLE_CHAT_SUBSCRIPTION_NAME")
        );
    }

    #[test]
    fn parse_native_workspace_and_relay_envelopes() {
        let msg = parse_envelope(&native_envelope()).expect("native parses");
        assert_eq!(msg.platform, "google_chat");
        assert_eq!(msg.chat_id, "spaces/AAA");
        assert_eq!(msg.user_id, "ada@test.dev");
        assert_eq!(msg.text, "hello chat");
        assert_eq!(msg.message_id.as_deref(), Some("spaces/AAA/messages/1"));
        assert_eq!(msg.timestamp, 1767323045.0);

        let slash = json!({
            "type": "MESSAGE",
            "space": {"name": "spaces/AAA", "type": "SPACE"},
            "message": {
                "name": "spaces/AAA/messages/2",
                "sender": {"name": "users/9", "type": "HUMAN"},
                "text": "now",
                "slashCommand": {"commandId": "7"}
            }
        });
        let cmd = parse_envelope(&slash).expect("slash parses");
        assert_eq!(cmd.text, "/cmd_7 now");
        assert_eq!(cmd.user_id, "users/9");

        let addons = json!({
            "chat": {"messagePayload": {
                "space": {"name": "spaces/BBB", "spaceType": "DIRECT_MESSAGE"},
                "message": {
                    "name": "spaces/BBB/messages/3",
                    "sender": {"name": "users/5", "email": "bob@test.dev", "type": "HUMAN"},
                    "argumentText": "from addons"
                }
            }}
        });
        let ws = parse_envelope(&addons).expect("addons parses");
        assert_eq!(ws.chat_id, "spaces/BBB");
        assert_eq!(ws.text, "from addons");

        let relay = json!({
            "event_type": "MESSAGE",
            "sender_email": "cid@test.dev",
            "sender_display_name": "Cid",
            "text": "via relay",
            "space_name": "spaces/CCC",
            "space_type": "DIRECT_MESSAGE",
            "message_name": "spaces/CCC/messages/4",
            "thread_name": "spaces/CCC/threads/t9"
        });
        let flat = parse_envelope(&relay).expect("relay parses");
        assert_eq!(flat.user_id, "cid@test.dev");
        assert_eq!(flat.text, "via relay");
        assert_eq!(flat.chat_id, "spaces/CCC");

        // BOT self-filter and non-MESSAGE native events drop.
        let bot = json!({
            "type": "MESSAGE",
            "space": {"name": "spaces/AAA"},
            "message": {"name": "spaces/AAA/messages/5", "sender": {"name": "users/bot", "type": "BOT"}, "text": "own reply"}
        });
        assert!(parse_envelope(&bot).is_none());
        let added = json!({"type": "ADDED_TO_SPACE", "space": {"name": "spaces/AAA"}});
        assert!(parse_envelope(&added).is_none());
        assert!(parse_envelope(&json!({"unrelated": true})).is_none());
    }

    #[test]
    fn pubsub_push_envelope_decodes_and_filters() {
        let encoded = base64::engine::general_purpose::STANDARD
            .encode(serde_json::to_vec(&native_envelope()).expect("envelope json"));
        let push = json!({
            "message": {"data": encoded, "attributes": {"ce-type": "google.workspace.chat.message.created.v1"}},
            "subscription": "projects/proj-1/subscriptions/sub-9"
        });
        let msg = parse_pubsub_push(&push)
            .expect("push parses")
            .expect("dispatchable");
        assert_eq!(msg.text, "hello chat");
        assert_eq!(msg.user_id, "ada@test.dev");

        let membership = json!({
            "message": {"data": encoded, "attributes": {"ce-type": "google.workspace.chat.membership.created.v1"}},
            "subscription": "projects/proj-1/subscriptions/sub-9"
        });
        assert!(
            parse_pubsub_push(&membership)
                .expect("membership ok")
                .is_none()
        );

        let bad = json!({"message": {"data": "!!!not-base64!!!"}});
        match parse_pubsub_push(&bad) {
            Err(AdapterError::Malformed { detail, .. }) => {
                assert!(detail.contains("base64"), "{detail}")
            }
            other => panic!("expected Malformed, got {other:?}"),
        }
        assert!(parse_pubsub_push(&json!({"no_message": true})).is_err());
    }

    struct FakeVerifier;
    impl IdTokenVerifier for FakeVerifier {
        fn verify_id_token(&self, token: &str, audience: &str) -> Result<String, String> {
            if token == "good-token" && audience == "https://hooks.test/google" {
                Ok("events@proj-1.iam.gserviceaccount.com".to_owned())
            } else if token == "other-token" {
                Ok("someone-else@test.dev".to_owned())
            } else {
                Err("bad signature".to_owned())
            }
        }
    }

    #[test]
    fn http_event_verify_codes_match_upstream() {
        // Not configured: no audience / no expected emails.
        assert_eq!(
            verify_http_event_request(
                "Bearer good-token",
                None,
                Some("a@b.test"),
                Some(&FakeVerifier)
            ),
            (false, "google_chat_http_events_not_configured")
        );
        // Missing bearer.
        assert_eq!(
            verify_http_event_request(
                "Bearer ",
                Some("https://hooks.test/google"),
                Some("events@proj-1.iam.gserviceaccount.com"),
                Some(&FakeVerifier)
            ),
            (false, "missing_google_bearer")
        );
        // No verifier injected: named refusal, never accept.
        assert_eq!(
            verify_http_event_request(
                "Bearer good-token",
                Some("https://hooks.test/google"),
                Some("events@proj-1.iam.gserviceaccount.com"),
                None
            ),
            (false, ID_TOKEN_VERIFIER_CODE)
        );
        // Verifier rejects.
        assert_eq!(
            verify_http_event_request(
                "Bearer nope",
                Some("https://hooks.test/google"),
                Some("events@proj-1.iam.gserviceaccount.com"),
                Some(&FakeVerifier)
            ),
            (false, "invalid_google_bearer")
        );
        // Verified identity not on the allowlist.
        assert_eq!(
            verify_http_event_request(
                "Bearer other-token",
                Some("https://hooks.test/google"),
                Some("events@proj-1.iam.gserviceaccount.com"),
                Some(&FakeVerifier)
            ),
            (false, "unexpected_google_bearer_identity")
        );
        // Happy path.
        assert_eq!(
            verify_http_event_request(
                "Bearer good-token",
                Some("https://hooks.test/google"),
                Some("events@proj-1.iam.gserviceaccount.com"),
                Some(&FakeVerifier)
            ),
            (true, "")
        );
    }

    #[tokio::test]
    async fn ingest_envelope_dedups_by_message_name() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = GoogleChatAdapter::new(fake, cfg());
        let first = adapter
            .ingest_envelope(&native_envelope())
            .expect("ingest ok")
            .expect("queued");
        assert_eq!(first.text, "hello chat");
        assert!(
            adapter
                .ingest_envelope(&native_envelope())
                .expect("dup ok")
                .is_none()
        );
        assert_eq!(
            adapter.next_inbound().await.expect("inbox").text,
            "hello chat"
        );
        assert!(adapter.next_inbound().await.is_none());

        // Adapter-level HTTP verify uses configured audience (URL default).
        let (accepted, code) = adapter.verify_http_event("Bearer good-token", Some(&FakeVerifier));
        assert!(accepted && code.is_empty(), "{accepted} {code}");
        let (accepted, code) = adapter.verify_http_event("Bearer good-token", None);
        assert!(
            !accepted && code == ID_TOKEN_VERIFIER_CODE,
            "{accepted} {code}"
        );
    }
}
