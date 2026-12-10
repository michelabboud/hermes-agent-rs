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

use crate::common::{
    Inbox, form_encode, json_str, json_str_nonempty, malformed, now_unix_secs, platform_error,
    resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "teams";

/// Default Bot Framework service URL (Teams channel).
pub const DEFAULT_SERVICE_URL: &str = "https://smba.trafficmanager.net/teams/";

/// OAuth scope for the Bot Framework token.
pub const BF_TOKEN_SCOPE: &str = "https://api.botframework.com/.default";

/// Hosts a Teams service URL may point at (Python allowlist).
pub const ALLOWED_SERVICE_HOSTS: &[&str] = &[
    "smba.trafficmanager.net",
    "smba.infra.gov.teams.microsoft.us",
];

/// True when `chat_id` uses only the Bot Framework conversation-id
/// charset (`^[A-Za-z0-9:@\-_.]+$` in Python).
pub fn is_valid_conversation_id(chat_id: &str) -> bool {
    !chat_id.is_empty()
        && chat_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '@' | '-' | '_' | '.'))
}

/// Validate and normalise a Teams service URL: must be https on an
/// allowlisted host; returns it with a trailing slash, or `None`.
pub fn validate_service_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let rest = trimmed.strip_prefix("https://")?;
    let host = rest.split('/').next()?;
    let host = host.split(':').next()?;
    if !ALLOWED_SERVICE_HOSTS.contains(&host) {
        return None;
    }
    let with_slash = if trimmed.ends_with('/') {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/")
    };
    Some(with_slash)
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

/// Teams adapter implementing the frozen F3a contract via the Bot
/// Framework REST contract, with a cached bearer token.
pub struct TeamsAdapter {
    transport: Arc<dyn HttpTransport>,
    config: TeamsConfig,
    inbox: Arc<Inbox>,
    token_cache: Mutex<Option<(String, f64)>>, // (token, expires_at_unix)
    closed: AtomicBool,
}

impl TeamsAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: TeamsConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            token_cache: Mutex::new(None),
            closed: AtomicBool::new(false),
        }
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

    async fn access_token(&self) -> Result<String, AdapterError> {
        {
            let cache = self.token_cache.lock().expect("lock");
            if let Some((token, expires)) = &*cache
                && now_unix_secs() < *expires - 60.0
            {
                return Ok(token.clone());
            }
        }
        let (url, form) = token_request(
            &self.config.tenant_id(),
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
}

#[async_trait::async_trait]
impl PlatformAdapter for TeamsAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "teams adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.chat_id.is_empty() {
            return Err(malformed(PLATFORM, "chat_id (conversation ID) is required"));
        }
        if !is_valid_conversation_id(&msg.chat_id) {
            return Err(malformed(
                PLATFORM,
                "chat_id contains characters outside the Bot Framework conversation ID set",
            ));
        }
        let service_url = validate_service_url(&self.config.service_url_raw())
            .ok_or_else(|| platform_error(PLATFORM, "TEAMS_SERVICE_URL not on allowlist"))?;
        let base = trim_base_url(&service_url);
        let token = self.access_token().await?;
        let url = format!("{base}/v3/conversations/{}/activities", msg.chat_id);
        let req = HttpRequest::new("POST", &url)
            .header("Authorization", crate::common::bearer_header(&token))
            .json(&build_activity(&msg.text));
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        let data: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid activity response: {e}")))?;
        Ok(data
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned())
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.inbox.clear();
        self.token_cache.lock().expect("lock").take();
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
