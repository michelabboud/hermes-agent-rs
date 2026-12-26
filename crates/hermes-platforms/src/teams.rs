//! Microsoft Teams adapter (Bot Framework standalone REST contract).
//!
//! The Python live path drives the `microsoft_teams` SDK in-process;
//! that SDK path is *not* ported here. What is ported byte-for-byte is
//! the standalone Bot Framework contract the Python adapter also uses
//! for out-of-process sends: client-credentials token from
//! `POST https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token`,
//! then `POST {service_url}v3/conversations/{chat_id}/activities` with
//! `{"type":"message","text":…,"textFormat":"markdown"}`. Service URLs
//! are allowlist-validated and conversation ids charset-checked exactly
//! like Python (SSRF / path-traversal guards).

use crate::common::intake::{IntakeError, WebhookIntake};
use crate::common::{
    Inbox, form_encode, json_str, json_str_nonempty, malformed, now_unix_secs, platform_error,
    resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use base64::Engine as _;
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "teams";

/// Default Bot Framework service URL (Teams channel).
pub const DEFAULT_SERVICE_URL: &str = "https://smba.trafficmanager.net/teams/";

/// OAuth scope for the Bot Framework token.
pub const BF_TOKEN_SCOPE: &str = "https://api.botframework.com/.default";

/// Fixed commercial Bot Framework OIDC discovery URL.
pub const BF_OIDC_CONFIG_URL: &str =
    "https://login.botframework.com/v1/.well-known/openidconfiguration";

/// Fixed commercial Bot Framework JWT issuer.
pub const BF_ISSUER: &str = "https://api.botframework.com";

/// Fixed commercial Bot Framework JWKS endpoint.
pub const BF_JWKS_URL: &str = "https://login.botframework.com/v1/.well-known/keys";

/// Expected Bot Framework channel id for Microsoft Teams.
pub const BF_CHANNEL_MSTEAMS: &str = "msteams";

/// Fixed rejection diagnostic for Bot Framework token failures.
pub const BF_TOKEN_INVALID: &str = "teams bot framework token invalid";

/// Hosts a Teams service URL may point at (Python allowlist).
pub const ALLOWED_SERVICE_HOSTS: &[&str] = &[
    "smba.trafficmanager.net",
    "smba.infra.gov.teams.microsoft.us",
];

const JWKS_TTL_SECS: u64 = 300;
const HTTP_INTAKE_CAPACITY: usize = 64;
const DEDUP_CAPACITY: usize = 5000;
const SENT_IDS_CAPACITY: usize = 1000;
const SERVICE_URL_CAPACITY: usize = 4096;
const MAX_TENANT_ID_LEN: usize = 128;

fn now_secs() -> u64 {
    let secs = now_unix_secs();
    if secs <= 0.0 { 0 } else { secs as u64 }
}

/// True when `tenant_id` is a valid GUID / alphanumeric-and-dash Azure
/// tenant identifier (no slashes, dots, whitespace, or traversal).
pub fn is_valid_tenant_id(tenant_id: &str) -> bool {
    !tenant_id.is_empty()
        && tenant_id.len() <= MAX_TENANT_ID_LEN
        && tenant_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        && !tenant_id.starts_with('-')
        && !tenant_id.ends_with('-')
}

/// True when `chat_id` uses only the Bot Framework conversation-id
/// charset (`^[A-Za-z0-9:@\-_.]+$` in Python).
pub fn is_valid_conversation_id(chat_id: &str) -> bool {
    !chat_id.is_empty()
        && chat_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '@' | '-' | '_' | '.'))
}

/// Validate and normalise a Teams service URL: parsed HTTPS origin on an
/// allowlisted host, standard port 443 (or absent), no credentials, no
/// query, no fragment, and no backslashes/control/traversal sequences.
/// Returns the normalised URL with a trailing slash, or `None`.
pub fn validate_service_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("%2e") || lower.contains("%5c") {
        return None;
    }
    let url = reqwest::Url::parse(trimmed).ok()?;
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.port_or_known_default() != Some(443)
    {
        return None;
    }
    let host = url.host_str()?.to_ascii_lowercase();
    if !ALLOWED_SERVICE_HOSTS.contains(&host.as_str()) {
        return None;
    }
    let mut normalized = url.to_string();
    if !normalized.ends_with('/') {
        normalized.push('/');
    }
    Some(normalized)
}

/// Build the `(token_url, form_fields)` for a client-credentials token
/// request (Python `_bf_token_request`).
pub fn token_request(
    tenant_id: &str,
    client_id: &str,
    client_secret: &str,
) -> (String, Vec<(String, String)>) {
    (
        format!("https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"),
        vec![
            ("grant_type".to_owned(), "client_credentials".to_owned()),
            ("client_id".to_owned(), client_id.to_owned()),
            ("client_secret".to_owned(), client_secret.to_owned()),
            ("scope".to_owned(), BF_TOKEN_SCOPE.to_owned()),
        ],
    )
}

/// Build the activity POST body (Python standalone shape).
pub fn build_activity(text: &str) -> Value {
    json!({ "type": "message", "text": text, "textFormat": "markdown" })
}

/// Build the activity POST body with an optional native `replyToId`.
pub fn build_activity_with_reply(text: &str, reply_to: Option<&str>) -> Value {
    let mut body = build_activity(text);
    if let Some(reply_to) = reply_to.map(str::trim).filter(|s| !s.is_empty()) {
        body["replyToId"] = json!(reply_to);
    }
    body
}

/// True when a `mention` entity points at one of `bot_ids`. When the
/// activity carries no `mention` entities at all, falls back to the
/// rendered `<at>` tag; an activity that mentions only other users
/// returns `false`.
pub fn activity_mentions_bot(activity: &Value, bot_ids: &[String], text: &str) -> bool {
    let mentions: Vec<&Value> = activity
        .get("entities")
        .and_then(Value::as_array)
        .map(|entities| {
            entities
                .iter()
                .filter(|e| e.get("type").and_then(Value::as_str) == Some("mention"))
                .collect()
        })
        .unwrap_or_default();
    if mentions.is_empty() {
        return text.contains("<at>");
    }
    mentions.iter().any(|e| {
        e.get("mentioned")
            .and_then(|m| m.get("id"))
            .and_then(Value::as_str)
            .is_some_and(|id| bot_ids.iter().any(|b| b == id))
    })
}

struct CachedBotFrameworkKeys {
    jwks: Value,
    fetched_at: u64,
}

/// Commercial Bot Framework inbound JWT verifier: fetches OIDC discovery
/// from [`BF_OIDC_CONFIG_URL`], enforces exact issuer [`BF_ISSUER`] and
/// exact JWKS endpoint [`BF_JWKS_URL`], caches keys for 300 s behind a
/// Tokio mutex, verifies RS256 signatures and standard claims via
/// [`crate::google_chat::auth::verified_rs256`], and requires the
/// `"msteams"` endorsement when the matched JWK includes `endorsements`.
pub struct BotFrameworkTokens {
    http: Arc<dyn HttpTransport>,
    cache: tokio::sync::Mutex<Option<CachedBotFrameworkKeys>>,
}

impl BotFrameworkTokens {
    /// Verifier over the given transport (production:
    /// [`crate::transport::ReqwestTransport`]).
    pub fn new(http: Arc<dyn HttpTransport>) -> Self {
        Self {
            http,
            cache: tokio::sync::Mutex::new(None),
        }
    }

    /// Verify a Bot Framework bearer JWT for `client_id` and return its
    /// claims on success. Never accepts emulator or Azure user JWTs.
    pub async fn verify(&self, jwt: &str, client_id: &str) -> Result<Value, &'static str> {
        let audience = client_id.trim();
        if audience.is_empty() {
            return Err(BF_TOKEN_INVALID);
        }
        let now = now_secs();
        let mut guard = self.cache.lock().await;
        let fresh = guard
            .as_ref()
            .is_some_and(|cached| now < cached.fetched_at.saturating_add(JWKS_TTL_SECS));
        if !fresh {
            let jwks = self.fetch_jwks().await?;
            *guard = Some(CachedBotFrameworkKeys {
                jwks,
                fetched_at: now_secs(),
            });
        }
        let cached = guard.as_ref().ok_or(BF_TOKEN_INVALID)?;
        let claims = crate::google_chat::auth::verified_rs256(
            jwt,
            &cached.jwks,
            &[BF_ISSUER],
            audience,
            now,
        )
        .map_err(|_| BF_TOKEN_INVALID)?;
        check_key_endorsement(&cached.jwks, jwt, BF_CHANNEL_MSTEAMS)?;
        Ok(claims)
    }

    async fn fetch_jwks(&self) -> Result<Value, &'static str> {
        let discovery_resp = self
            .http
            .request(HttpRequest::new("GET", BF_OIDC_CONFIG_URL))
            .await
            .map_err(|_| BF_TOKEN_INVALID)?;
        if !(200..300).contains(&discovery_resp.status) {
            return Err(BF_TOKEN_INVALID);
        }
        let discovery =
            serde_json::from_slice::<Value>(&discovery_resp.body).map_err(|_| BF_TOKEN_INVALID)?;
        if discovery.get("issuer").and_then(Value::as_str) != Some(BF_ISSUER)
            || discovery.get("jwks_uri").and_then(Value::as_str) != Some(BF_JWKS_URL)
        {
            return Err(BF_TOKEN_INVALID);
        }
        let jwks_resp = self
            .http
            .request(HttpRequest::new("GET", BF_JWKS_URL))
            .await
            .map_err(|_| BF_TOKEN_INVALID)?;
        if !(200..300).contains(&jwks_resp.status) {
            return Err(BF_TOKEN_INVALID);
        }
        let jwks =
            serde_json::from_slice::<Value>(&jwks_resp.body).map_err(|_| BF_TOKEN_INVALID)?;
        let keys = jwks
            .get("keys")
            .and_then(Value::as_array)
            .ok_or(BF_TOKEN_INVALID)?;
        if keys.is_empty() {
            return Err(BF_TOKEN_INVALID);
        }
        Ok(jwks)
    }
}

fn check_key_endorsement(jwks: &Value, jwt: &str, channel: &str) -> Result<(), &'static str> {
    let header_seg = jwt.split('.').next().ok_or(BF_TOKEN_INVALID)?;
    let header_bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(header_seg)
        .map_err(|_| BF_TOKEN_INVALID)?;
    let header = serde_json::from_slice::<Value>(&header_bytes).map_err(|_| BF_TOKEN_INVALID)?;
    let kid = header
        .get("kid")
        .and_then(Value::as_str)
        .ok_or(BF_TOKEN_INVALID)?;
    let keys = jwks
        .get("keys")
        .and_then(Value::as_array)
        .ok_or(BF_TOKEN_INVALID)?;
    let key = keys
        .iter()
        .find(|k| {
            k.get("kty").and_then(Value::as_str) == Some("RSA")
                && k.get("kid").and_then(Value::as_str) == Some(kid)
        })
        .ok_or(BF_TOKEN_INVALID)?;
    if let Some(endorsements) = key.get("endorsements") {
        let Some(items) = endorsements.as_array() else {
            return Err(BF_TOKEN_INVALID);
        };
        if !items.iter().any(|item| item.as_str() == Some(channel)) {
            return Err(BF_TOKEN_INVALID);
        }
    }
    Ok(())
}

/// Bind a verified Bot Framework JWT (`claims`) to an inbound `activity`:
/// - `activity.channelId` must be `"msteams"`.
/// - `activity.recipient.id` must equal `client_id` or `28:{client_id}`.
/// - Every supplied tenant field (`conversation.tenantId`,
///   `channelData.tenant.id`, and JWT `tid` if present) must match
///   `tenant_id`, and at least one activity tenant field must be present.
/// - Signed JWT `serviceurl` claim and `activity.serviceUrl` must both
///   pass [`validate_service_url`] and agree after normalisation.
///
/// Returns the normalised validated service URL.
pub fn validate_activity_and_service_url(
    claims: &Value,
    activity: &Value,
    client_id: &str,
    tenant_id: &str,
) -> Result<String, &'static str> {
    if !activity.is_object() {
        return Err("teams activity must be an object");
    }
    let expected_app = client_id.trim();
    if expected_app.is_empty() {
        return Err("teams client id is empty");
    }
    let expected_tenant = tenant_id.trim();
    if !is_valid_tenant_id(expected_tenant) {
        return Err("teams tenant id is invalid");
    }
    if activity.get("channelId").and_then(Value::as_str) != Some(BF_CHANNEL_MSTEAMS) {
        return Err("teams activity channelId mismatch");
    }
    let recipient_id = activity
        .get("recipient")
        .and_then(|r| r.get("id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    let prefixed_app = format!("28:{expected_app}");
    if recipient_id != expected_app && recipient_id != prefixed_app {
        return Err("teams activity recipient mismatch");
    }

    let mut saw_activity_tenant = false;
    if let Some(conv) = activity.get("conversation") {
        if !conv.is_null() && !conv.is_object() {
            return Err("teams activity conversation invalid");
        }
        if let Some(tid_val) = conv.get("tenantId")
            && !tid_val.is_null()
        {
            let tid = tid_val
                .as_str()
                .map(str::trim)
                .ok_or("teams activity tenant invalid")?;
            if tid != expected_tenant {
                return Err("teams activity tenant mismatch");
            }
            saw_activity_tenant = true;
        }
    }
    if let Some(channel_data) = activity.get("channelData") {
        if !channel_data.is_null() && !channel_data.is_object() {
            return Err("teams activity channelData invalid");
        }
        if let Some(tenant_obj) = channel_data.get("tenant") {
            if !tenant_obj.is_null() && !tenant_obj.is_object() {
                return Err("teams activity channelData.tenant invalid");
            }
            if let Some(tid_val) = tenant_obj.get("id")
                && !tid_val.is_null()
            {
                let tid = tid_val
                    .as_str()
                    .map(str::trim)
                    .ok_or("teams activity tenant invalid")?;
                if tid != expected_tenant {
                    return Err("teams activity tenant mismatch");
                }
                saw_activity_tenant = true;
            }
        }
    }
    if !saw_activity_tenant {
        return Err("teams activity missing tenant id");
    }
    if let Some(claim_tid_val) = claims.get("tid")
        && !claim_tid_val.is_null()
    {
        let claim_tid = claim_tid_val
            .as_str()
            .map(str::trim)
            .ok_or("teams token tenant invalid")?;
        if claim_tid != expected_tenant {
            return Err("teams token tenant mismatch");
        }
    }

    let claim_service_raw = claims
        .get("serviceurl")
        .and_then(Value::as_str)
        .ok_or("teams token missing serviceurl claim")?;
    let activity_service_raw = activity
        .get("serviceUrl")
        .and_then(Value::as_str)
        .ok_or("teams activity missing serviceUrl")?;
    let claim_service =
        validate_service_url(claim_service_raw).ok_or("teams token serviceurl invalid")?;
    let activity_service =
        validate_service_url(activity_service_raw).ok_or("teams activity serviceUrl invalid")?;
    if claim_service != activity_service {
        return Err("teams serviceUrl mismatch");
    }
    Ok(activity_service)
}

/// Strip `<at>BotName</at>` mention tags Teams prepends (Python `_on_message`).
pub fn strip_mention_tags(text: &str) -> String {
    let mut out = text.to_owned();
    while let Some(start) = out.find("<at>") {
        match out[start..].find("</at>") {
            Some(rel_end) => {
                let end = start + rel_end + "</at>".len();
                let suffix = out[end..].trim_start();
                out = format!("{}{}", &out[..start], suffix);
            }
            None => break,
        }
    }
    out.trim().to_owned()
}

/// Teams adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct TeamsConfig {
    /// Azure app id (`TEAMS_CLIENT_ID`).
    pub client_id: Option<String>,
    /// Azure app secret (`TEAMS_CLIENT_SECRET`).
    pub client_secret: Option<String>,
    /// Azure tenant id (`TEAMS_TENANT_ID`).
    pub tenant_id: Option<String>,
    /// Bot Framework service URL override (`TEAMS_SERVICE_URL`);
    /// allowlist-validated at send time.
    pub service_url: Option<String>,
}

impl TeamsConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            client_id: Some(resolve_setting(None, "TEAMS_CLIENT_ID", "")),
            client_secret: Some(resolve_setting(None, "TEAMS_CLIENT_SECRET", "")),
            tenant_id: Some(resolve_setting(None, "TEAMS_TENANT_ID", "")),
            service_url: Some(resolve_setting(
                None,
                "TEAMS_SERVICE_URL",
                DEFAULT_SERVICE_URL,
            )),
        }
    }

    fn client_id(&self) -> String {
        resolve_setting(self.client_id.as_deref(), "TEAMS_CLIENT_ID", "")
    }

    fn client_secret(&self) -> String {
        resolve_setting(self.client_secret.as_deref(), "TEAMS_CLIENT_SECRET", "")
    }

    fn tenant_id(&self) -> String {
        resolve_setting(self.tenant_id.as_deref(), "TEAMS_TENANT_ID", "")
    }

    fn service_url_raw(&self) -> String {
        resolve_setting(
            self.service_url.as_deref(),
            "TEAMS_SERVICE_URL",
            DEFAULT_SERVICE_URL,
        )
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        let mut missing = Vec::new();
        if self.client_id().is_empty() {
            missing.push("TEAMS_CLIENT_ID");
        }
        if self.client_secret().is_empty() {
            missing.push("TEAMS_CLIENT_SECRET");
        }
        if self.tenant_id().is_empty() {
            missing.push("TEAMS_TENANT_ID");
        }
        if !missing.is_empty() {
            return Some(format!(
                "Teams not configured ({} required)",
                missing.join(", ")
            ));
        }
        if !is_valid_tenant_id(&self.tenant_id()) {
            return Some("TEAMS_TENANT_ID contains invalid characters".to_owned());
        }
        if validate_service_url(&self.service_url_raw()).is_none() {
            return Some("TEAMS_SERVICE_URL host is not on the Bot Framework allowlist".to_owned());
        }
        None
    }
}

/// Normalise one Bot Framework inbound activity (wire JSON shape of the
/// Python SDK's `MessageActivity`). Non-message activities and echoes
/// from the bot itself (ids `28:<app>` or bare app id when supplied in
/// `bot_ids`) return `Ok(None)`; structurally broken activities are
/// `Err(Malformed)`.
pub fn parse_activity(
    activity: &Value,
    bot_ids: &[String],
) -> Result<Option<InboundMessage>, AdapterError> {
    if !activity.is_object() {
        return Err(malformed(PLATFORM, "activity is not an object"));
    }
    if activity.get("type").and_then(Value::as_str) != Some("message") {
        return Ok(None);
    }
    let from = activity.get("from").cloned().unwrap_or(Value::Null);
    let from_id = json_str(&from, "id");
    if bot_ids.iter().any(|b| b == from_id) {
        return Ok(None);
    }
    let conversation = activity.get("conversation").cloned().unwrap_or(Value::Null);
    let conv_id = json_str_nonempty(&conversation, "id")
        .ok_or_else(|| malformed(PLATFORM, "activity missing conversation.id"))?;
    if !is_valid_conversation_id(&conv_id) {
        return Err(malformed(
            PLATFORM,
            "activity conversation.id contains characters outside the Bot Framework set",
        ));
    }
    let user_id = json_str_nonempty(&from, "aadObjectId")
        .or_else(|| json_str_nonempty(&from, "id"))
        .unwrap_or_default();
    let text = strip_mention_tags(json_str(activity, "text"));
    let timestamp = json_str(activity, "timestamp");
    let ts = crate::common::parse_iso8601_secs(timestamp).unwrap_or_else(now_unix_secs);
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: conv_id,
        user_id,
        text,
        message_id: json_str_nonempty(activity, "id"),
        timestamp: ts,
    }))
}

/// Normalise one Bot Framework inbound message activity into a rich Plan 01
/// [`Event`], preserving `personal` ([`Kind::Dm`]), `groupChat`
/// ([`Kind::Group`]), and `channel` ([`Kind::Channel`] or [`Kind::Thread`]
/// when `replyToId` is present), Azure object id (`from.aadObjectId`), and
/// native activity id as stable `event_id`. Applies `require_mention` for
/// non-personal conversations using [`activity_mentions_bot`] or membership
/// in `sent_ids`.
pub fn parse_activity_event(
    activity: &Value,
    bot_ids: &[String],
    require_mention: bool,
    sent_ids: &[String],
    fallback_tenant: Option<&str>,
) -> Result<Option<Event>, AdapterError> {
    let Some(msg) = parse_activity(activity, bot_ids)? else {
        return Ok(None);
    };
    let conversation = activity.get("conversation").unwrap_or(&Value::Null);
    let conv_type = json_str(conversation, "conversationType");
    let reply_to_id = json_str_nonempty(activity, "replyToId");
    let raw_text = json_str(activity, "text");

    if require_mention && conv_type != "personal" {
        let mentioned = activity_mentions_bot(activity, bot_ids, raw_text);
        let is_reply_to_bot = reply_to_id
            .as_deref()
            .is_some_and(|rid| sent_ids.iter().any(|s| s == rid));
        if !mentioned && !is_reply_to_bot {
            return Ok(None);
        }
    }

    let kind = match conv_type {
        "" | "personal" => Kind::Dm,
        "groupChat" => Kind::Group,
        "channel" if reply_to_id.is_some() => Kind::Thread,
        "channel" => Kind::Channel,
        _ => Kind::Group,
    };
    let thread = if kind == Kind::Thread {
        reply_to_id
    } else {
        None
    };
    let scope = json_str_nonempty(conversation, "tenantId")
        .or_else(|| {
            activity
                .get("channelData")
                .and_then(|c| c.get("tenant"))
                .and_then(|t| json_str_nonempty(t, "id"))
        })
        .or_else(|| {
            fallback_tenant
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        });
    let is_bot_sender = activity
        .get("from")
        .and_then(|f| f.get("role"))
        .and_then(Value::as_str)
        .is_some_and(|r| r.eq_ignore_ascii_case("bot"));
    let mut event = Event::legacy(msg);
    event.route.kind = kind;
    event.route.thread = thread;
    event.route.scope = scope;
    event.addressed = true;
    event.bot = is_bot_sender;
    Ok(Some(event))
}

/// Error returned by [`TeamsAdapter::submit_activity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivitySubmitError {
    /// Activity JSON failed structural validation (HTTP 400).
    Malformed,
    /// Bounded acknowledged intake refused or timed out (HTTP 503).
    Unavailable(IntakeError),
}

struct ServiceUrlCache {
    urls: HashMap<String, String>,
    order: VecDeque<String>,
}

impl ServiceUrlCache {
    fn new() -> Self {
        Self {
            urls: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn insert(&mut self, conv_id: &str, url: &str) {
        if let Some(existing) = self.urls.get_mut(conv_id) {
            existing.clear();
            existing.push_str(url);
            return;
        }
        while self.urls.len() >= SERVICE_URL_CAPACITY {
            if let Some(oldest) = self.order.pop_front() {
                self.urls.remove(&oldest);
            } else {
                break;
            }
        }
        self.urls.insert(conv_id.to_owned(), url.to_owned());
        self.order.push_back(conv_id.to_owned());
    }

    fn get(&self, conv_id: &str) -> Option<String> {
        self.urls.get(conv_id).cloned()
    }

    fn clear(&mut self) {
        self.urls.clear();
        self.order.clear();
    }
}

/// Teams adapter implementing the frozen F3a contract via the Bot
/// Framework REST contract, with a cached bearer token, acknowledged
/// webhook intake, bounded activity dedup, and per-conversation
/// validated service URLs.
pub struct TeamsAdapter {
    transport: Arc<dyn HttpTransport>,
    config: TeamsConfig,
    require_mention: bool,
    inbox: Arc<Inbox>,
    intake: WebhookIntake,
    token_cache: Mutex<Option<(String, f64)>>, // (token, expires_at_unix)
    seen_activity_ids: Mutex<VecDeque<String>>,
    sent_ids: Mutex<VecDeque<String>>,
    service_urls: Mutex<ServiceUrlCache>,
    closed: AtomicBool,
}

impl TeamsAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: TeamsConfig) -> Self {
        Self {
            transport,
            config,
            require_mention: false,
            inbox: Arc::new(Inbox::default()),
            intake: WebhookIntake::new(HTTP_INTAKE_CAPACITY),
            token_cache: Mutex::new(None),
            seen_activity_ids: Mutex::new(VecDeque::new()),
            sent_ids: Mutex::new(VecDeque::new()),
            service_urls: Mutex::new(ServiceUrlCache::new()),
            closed: AtomicBool::new(false),
        }
    }

    /// Override the configured Azure tenant id.
    pub fn with_tenant_id(mut self, tenant_id: impl Into<String>) -> Self {
        self.config.tenant_id = Some(tenant_id.into());
        self
    }

    /// Enable or disable the mention gate in non-personal chats.
    pub fn with_require_mention(mut self, require_mention: bool) -> Self {
        self.require_mention = require_mention;
        self
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Bot ids (bare app id and `28:`-prefixed form) for echo filtering.
    pub fn bot_ids(&self) -> Vec<String> {
        let app = self.config.client_id();
        if app.is_empty() {
            Vec::new()
        } else {
            vec![app.clone(), format!("28:{app}")]
        }
    }

    /// Normalise one inbound activity and queue it when dispatchable.
    pub fn ingest_activity(
        &self,
        activity: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let bot_ids = self.bot_ids();
        let parsed = parse_activity(activity, &bot_ids)?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    fn is_activity_seen(&self, id: &str) -> bool {
        if id.is_empty() {
            return false;
        }
        let seen = self.seen_activity_ids.lock().expect("dedup lock");
        seen.iter().any(|existing| existing == id)
    }

    fn record_activity_id(&self, id: &str) {
        if id.is_empty() {
            return;
        }
        let mut seen = self.seen_activity_ids.lock().expect("dedup lock");
        if seen.iter().any(|existing| existing == id) {
            return;
        }
        seen.push_back(id.to_owned());
        while seen.len() > DEDUP_CAPACITY {
            seen.pop_front();
        }
    }

    fn sent_ids_snapshot(&self) -> Vec<String> {
        self.sent_ids
            .lock()
            .expect("sent_ids lock")
            .iter()
            .cloned()
            .collect()
    }

    fn record_sent_id(&self, id: &str) {
        if id.is_empty() {
            return;
        }
        let mut sent = self.sent_ids.lock().expect("sent_ids lock");
        if sent.iter().any(|existing| existing == id) {
            return;
        }
        sent.push_back(id.to_owned());
        while sent.len() > SENT_IDS_CAPACITY {
            sent.pop_front();
        }
    }

    fn record_service_url(&self, conv_id: &str, validated_service_url: &str) {
        if !is_valid_conversation_id(conv_id) {
            return;
        }
        if let Some(normalized) = validate_service_url(validated_service_url) {
            self.service_urls
                .lock()
                .expect("service_urls lock")
                .insert(conv_id, &normalized);
        }
    }

    fn service_url_for_conversation(&self, conv_id: &str) -> Option<String> {
        self.service_urls
            .lock()
            .expect("service_urls lock")
            .get(conv_id)
    }

    /// Submit one authenticated inbound activity through acknowledged
    /// [`WebhookIntake`]. Non-message lifecycle activities, bot echoes,
    /// duplicate activity ids, and mention-gated messages return `Ok(false)`.
    /// Records dedup id and the per-conversation validated service URL only
    /// after durable admission succeeds.
    pub async fn submit_activity(
        &self,
        activity: &Value,
        validated_service_url: Option<&str>,
    ) -> Result<bool, ActivitySubmitError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(ActivitySubmitError::Unavailable(IntakeError::Closed));
        }
        let bot_ids = self.bot_ids();
        let sent_ids = self.sent_ids_snapshot();
        let tenant = self.config.tenant_id();
        let fallback_tenant = (!tenant.is_empty()).then_some(tenant.as_str());
        let Some(event) = parse_activity_event(
            activity,
            &bot_ids,
            self.require_mention,
            &sent_ids,
            fallback_tenant,
        )
        .map_err(|_| ActivitySubmitError::Malformed)?
        else {
            return Ok(false);
        };
        let native_id = event.msg.message_id.clone();
        if let Some(id) = native_id.as_deref()
            && self.is_activity_seen(id)
        {
            return Ok(false);
        }
        let conv_id = event.route.chat.clone();
        self.intake
            .submit(vec![event])
            .await
            .map_err(ActivitySubmitError::Unavailable)?;
        if let Some(id) = native_id.as_deref() {
            self.record_activity_id(id);
        }
        if let Some(url) = validated_service_url {
            self.record_service_url(&conv_id, url);
        }
        Ok(true)
    }

    async fn access_token(&self) -> Result<String, AdapterError> {
        {
            let cache = self.token_cache.lock().expect("lock");
            if let Some((token, expires)) = &*cache
                && now_unix_secs() < *expires - 60.0
            {
                return Ok(token.clone());
            }
        }
        let tenant_id = self.config.tenant_id();
        if !is_valid_tenant_id(&tenant_id) {
            return Err(platform_error(
                PLATFORM,
                "TEAMS_TENANT_ID contains invalid characters",
            ));
        }
        let (url, form) = token_request(
            &tenant_id,
            &self.config.client_id(),
            &self.config.client_secret(),
        );
        let req = HttpRequest::new("POST", &url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .text_body(
                "application/x-www-form-urlencoded",
                form_encode(&form).into_bytes(),
            );
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        let data: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid token response: {e}")))?;
        let token = json_str_nonempty(&data, "access_token")
            .ok_or_else(|| malformed(PLATFORM, "token response missing access_token"))?;
        let expires_in = data
            .get("expires_in")
            .and_then(Value::as_f64)
            .unwrap_or(3600.0);
        let expires = now_unix_secs() + expires_in.max(0.0);
        *self.token_cache.lock().expect("lock") = Some((token.clone(), expires));
        Ok(token)
    }

    async fn send_with_service_url(
        &self,
        chat_id: &str,
        text: &str,
        reply_to: Option<&str>,
        service_url_raw: &str,
    ) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "teams adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if chat_id.is_empty() {
            return Err(malformed(PLATFORM, "chat_id (conversation ID) is required"));
        }
        if !is_valid_conversation_id(chat_id) {
            return Err(malformed(
                PLATFORM,
                "chat_id contains characters outside the Bot Framework conversation ID set",
            ));
        }
        let service_url = validate_service_url(service_url_raw)
            .ok_or_else(|| platform_error(PLATFORM, "TEAMS_SERVICE_URL not on allowlist"))?;
        let base = trim_base_url(&service_url);
        let token = self.access_token().await?;
        let url = format!("{base}/v3/conversations/{chat_id}/activities");
        let req = HttpRequest::new("POST", &url)
            .header("Authorization", crate::common::bearer_header(&token))
            .json(&build_activity_with_reply(text, reply_to));
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        let data: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid activity response: {e}")))?;
        let receipt = data
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !receipt.is_empty() {
            self.record_sent_id(&receipt);
        }
        Ok(receipt)
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for TeamsAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        let configured = self.config.service_url_raw();
        self.send_with_service_url(
            &msg.chat_id,
            &msg.text,
            msg.reply_to.as_deref(),
            &configured,
        )
        .await
    }

    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "send_to"));
        }
        let service_url = self
            .service_url_for_conversation(&route.chat)
            .unwrap_or_else(|| self.config.service_url_raw());
        let reply_to = msg
            .reply_to
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                (route.kind == Kind::Thread)
                    .then_some(route.thread.as_deref())
                    .flatten()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            });
        self.send_with_service_url(&msg.chat_id, &msg.text, reply_to, &service_url)
            .await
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
        self.token_cache.lock().expect("lock").take();
        self.service_urls.lock().expect("service_urls lock").clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{FakeTransport, HttpResponse};

    fn cfg() -> TeamsConfig {
        TeamsConfig {
            client_id: Some("app-123".to_owned()),
            client_secret: Some("shh".to_owned()),
            tenant_id: Some("tenant-9".to_owned()),
            service_url: Some(DEFAULT_SERVICE_URL.to_owned()),
        }
    }

    fn outbound(chat: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    fn token_response() -> HttpResponse {
        HttpResponse::json(200, &json!({"access_token": "tok-abc", "expires_in": 3600}))
    }

    #[tokio::test]
    async fn send_fetches_token_then_posts_activity() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            token_response(),
            HttpResponse::json(200, &json!({"id": "activity-1"})),
        ]));
        let adapter = TeamsAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("19:conv-1@thread.skype", "hello teams"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "activity-1");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        // Token request: form-encoded client credentials to login host.
        assert!(
            reqs[0]
                .url
                .starts_with("https://login.microsoftonline.com/tenant-9/")
        );
        let form = crate::common::parse_form_urlencoded(&reqs[0].body_text());
        assert_eq!(
            crate::common::form_value(&form, "grant_type"),
            Some("client_credentials")
        );
        assert_eq!(
            crate::common::form_value(&form, "client_id"),
            Some("app-123")
        );
        assert_eq!(
            crate::common::form_value(&form, "client_secret"),
            Some("shh")
        );
        assert_eq!(
            crate::common::form_value(&form, "scope"),
            Some("https://api.botframework.com/.default")
        );
        // Activity request.
        assert!(
            reqs[1]
                .url
                .contains("/teams/v3/conversations/19:conv-1@thread.skype/activities")
        );
        assert_eq!(
            reqs[1].header_value("Authorization"),
            Some("Bearer tok-abc")
        );
        let body = reqs[1].body_json().expect("json");
        assert_eq!(
            body,
            json!({"type":"message","text":"hello teams","textFormat":"markdown"})
        );
    }

    #[tokio::test]
    async fn token_is_cached_across_sends() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            token_response(),
            HttpResponse::json(200, &json!({"id": "a1"})),
            HttpResponse::json(200, &json!({"id": "a2"})),
        ]));
        let adapter = TeamsAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("conv1", "one"))
            .await
            .expect("first ok");
        adapter
            .send(&outbound("conv1", "two"))
            .await
            .expect("second ok");
        assert_eq!(
            fake.request_count(),
            3,
            "token fetched once, two activities"
        );
    }

    #[tokio::test]
    async fn rejects_bad_chat_id_service_url_and_missing_config_without_network() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = TeamsAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("../escape", "x"))
            .await
            .expect_err("bad charset");
        assert!(matches!(err, AdapterError::Malformed { .. }));
        let err = adapter
            .send(&outbound("", "x"))
            .await
            .expect_err("empty chat");
        assert!(matches!(err, AdapterError::Malformed { .. }));

        let mut bad_url = cfg();
        bad_url.service_url = Some("https://evil.example.test/teams/".to_owned());
        let adapter2 = TeamsAdapter::new(fake.clone(), bad_url);
        assert!(matches!(
            adapter2.send(&outbound("conv1", "x")).await,
            Err(AdapterError::Unavailable(_))
        ));

        let bare = TeamsAdapter::new(fake.clone(), TeamsConfig::default());
        match bare.send(&outbound("conv1", "x")).await {
            Err(AdapterError::Unavailable(r)) => assert!(r.contains("TEAMS_CLIENT_ID")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);
    }

    #[tokio::test]
    async fn token_failure_and_missing_token_map_to_errors() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::text(
            401,
            "invalid_client",
        )]));
        let adapter = TeamsAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("conv1", "x"))
            .await
            .expect_err("token 401");
        assert!(
            matches!(err, AdapterError::Platform { .. })
                && err.to_string().contains("invalid_client")
        );

        let fake2 = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"expires_in": 3600}),
        )]));
        let adapter2 = TeamsAdapter::new(fake2.clone(), cfg());
        let err = adapter2
            .send(&outbound("conv1", "x"))
            .await
            .expect_err("missing token");
        assert!(matches!(err, AdapterError::Malformed { .. }));
    }

    #[test]
    fn service_url_allowlist_and_chat_charset() {
        assert_eq!(
            validate_service_url("https://smba.trafficmanager.net/teams"),
            Some("https://smba.trafficmanager.net/teams/".to_owned())
        );
        assert!(validate_service_url("https://smba.infra.gov.teams.microsoft.us/").is_some());
        assert_eq!(
            validate_service_url("http://smba.trafficmanager.net/teams/"),
            None
        );
        assert_eq!(
            validate_service_url("https://smba.trafficmanager.net.evil.test/"),
            None
        );
        assert_eq!(validate_service_url(""), None);
        assert!(is_valid_conversation_id("19:abc@thread.tacv2"));
        assert!(!is_valid_conversation_id(""));
        assert!(!is_valid_conversation_id("../etc"));
        assert!(!is_valid_conversation_id("a/b"));
        assert!(!is_valid_conversation_id("a b"));
    }

    #[test]
    fn parse_activity_normalises_and_strips_mentions() {
        let activity = json!({
            "type": "message",
            "id": "act1",
            "timestamp": "2026-01-02T03:04:05Z",
            "text": "<at>Hermes</at> hello there",
            "from": {"id": "user-1", "name": "Alice", "aadObjectId": "aad-1"},
            "conversation": {"id": "19:conv@thread.skype", "conversationType": "channel"},
            "recipient": {"id": "28:app-123"}
        });
        let msg = parse_activity(&activity, &["app-123".to_owned(), "28:app-123".to_owned()])
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "teams");
        assert_eq!(msg.chat_id, "19:conv@thread.skype");
        assert_eq!(msg.user_id, "aad-1");
        assert_eq!(msg.text, "hello there");
        assert_eq!(msg.message_id.as_deref(), Some("act1"));
        assert_eq!(msg.timestamp, 1_767_323_045.0);
    }

    #[test]
    fn parse_activity_filters_and_rejects() {
        // Echo from the bot itself (either id spelling).
        let echo = json!({
            "type": "message", "text": "mine",
            "from": {"id": "28:app-123"},
            "conversation": {"id": "conv1"}
        });
        assert!(
            parse_activity(&echo, &["app-123".to_owned(), "28:app-123".to_owned()])
                .expect("ok")
                .is_none()
        );
        // Non-message activity types are skipped.
        let typing = json!({"type": "typing", "from": {"id": "u1"}, "conversation": {"id": "c1"}});
        assert!(parse_activity(&typing, &[]).expect("ok").is_none());
        // Missing conversation / hostile conversation id / non-object.
        let no_conv = json!({"type": "message", "text": "x", "from": {"id": "u1"}});
        assert!(matches!(
            parse_activity(&no_conv, &[]),
            Err(AdapterError::Malformed { .. })
        ));
        let hostile = json!({
            "type": "message", "text": "x", "from": {"id": "u1"},
            "conversation": {"id": "../escape"}
        });
        assert!(matches!(
            parse_activity(&hostile, &[]),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_activity(&json!("nope"), &[]),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn mention_stripping_edge_cases() {
        assert_eq!(
            strip_mention_tags("<at>Bot</at> hi <at>Other</at> there"),
            "hi there"
        );
        assert_eq!(strip_mention_tags("plain text"), "plain text");
        assert_eq!(strip_mention_tags("<at>unclosed"), "<at>unclosed");
    }

    #[tokio::test]
    async fn ingest_activity_queues() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = TeamsAdapter::new(fake, cfg());
        let activity = json!({
            "type": "message", "id": "a9", "text": "queued msg",
            "from": {"id": "u9"},
            "conversation": {"id": "conv9"}
        });
        let queued = adapter
            .ingest_activity(&activity)
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.user_id, "u9");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued msg"
        );
    }
}
