//! WhatsApp Cloud API platform factory (Meta Graph API + webhook).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.whatsapp_cloud`)
//! and its isolated secrets are read — never the process environment or
//! another profile.
//!
//! **Precedence.** Config-first, matching the legacy Wave 11.3 registration:
//! `platforms.whatsapp_cloud.extra.<key>` wins over
//! `WHATSAPP_CLOUD_<UPPERCASE_KEY>`.
//!
//! **Required keys.** `phone_number_id`, `access_token`, `app_secret`,
//! `verify_token`. Optional: `app_id`, `waba_id`, `api_base` (defaults to
//! `GRAPH_API_BASE`), `api_version` (defaults to `DEFAULT_API_VERSION`).
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the platform.
//! Absent `enabled` turns the platform on when all four required keys are
//! present; `enabled: true` or partial configuration without all four
//! returns a fixed diagnostic that never echoes a configured value.
//!
//! **Webhook routes.** Mounted at `/webhooks/whatsapp_cloud/{profile}` behind
//! [`guard_routes`] with the documented 3 MiB body cap:
//! - `GET` verifies the Meta subscription handshake via [`verify_handshake`].
//! - `POST` checks `X-Hub-Signature-256` over raw bytes and submits valid
//!   messages through the adapter's acknowledged [`WebhookIntake`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::whatsapp_cloud::{
    PLATFORM, VerifyOutcome, WEBHOOK_MAX_BODY_BYTES, WebhookSubmitError, WhatsAppCloudAdapter,
    WhatsAppCloudConfig, verify_handshake,
};
use serde_json::{Map, Value};

use super::other::{enabled, guard_routes, hook_path, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "whatsapp_cloud: profile name is invalid";
/// Enabled (or partially configured) without all four required credentials.
pub const ERR_NOT_CONFIGURED: &str = "whatsapp_cloud: configure phone_number_id, access_token, \
     app_secret, and verify_token";
/// `allow_all_users` / `WHATSAPP_CLOUD_ALLOW_ALL_USERS` is not a boolean.
pub const ERR_ALLOW_ALL: &str =
    "whatsapp_cloud: allow_all_users or WHATSAPP_CLOUD_ALLOW_ALL_USERS must be true or false";

#[derive(Clone)]
struct HookState {
    adapter: Arc<WhatsAppCloudAdapter>,
    verify_token: String,
}

/// The registered [`super::Factory`]: build the Graph API adapter and its
/// authenticated GET/POST webhook router on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let phone_number_id = cfg_or_secret(
        boot,
        extra,
        "phone_number_id",
        "WHATSAPP_CLOUD_PHONE_NUMBER_ID",
    );
    let access_token = cfg_or_secret(boot, extra, "access_token", "WHATSAPP_CLOUD_ACCESS_TOKEN");
    let app_secret = cfg_or_secret(boot, extra, "app_secret", "WHATSAPP_CLOUD_APP_SECRET");
    let verify_token = cfg_or_secret(boot, extra, "verify_token", "WHATSAPP_CLOUD_VERIFY_TOKEN");

    let required = [
        phone_number_id.is_some(),
        access_token.is_some(),
        app_secret.is_some(),
        verify_token.is_some(),
    ];
    let present_count = required.iter().filter(|on| **on).count();
    if present_count < required.len() {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if present_count > 0 => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let phone_number_id = phone_number_id.ok_or(ERR_NOT_CONFIGURED)?;
    let verify_token = verify_token.ok_or(ERR_NOT_CONFIGURED)?;
    let config = WhatsAppCloudConfig {
        phone_number_id: Some(phone_number_id.clone()),
        access_token,
        app_id: cfg_or_secret(boot, extra, "app_id", "WHATSAPP_CLOUD_APP_ID"),
        app_secret,
        waba_id: cfg_or_secret(boot, extra, "waba_id", "WHATSAPP_CLOUD_WABA_ID"),
        verify_token: Some(verify_token.clone()),
        api_base: cfg_or_secret(boot, extra, "api_base", "WHATSAPP_CLOUD_API_BASE"),
        api_version: cfg_or_secret(boot, extra, "api_version", "WHATSAPP_CLOUD_API_VERSION"),
    };

    let allowed_users = allowlist(
        boot,
        extra,
        "allow_from",
        "WHATSAPP_CLOUD_ALLOW_FROM",
        "WHATSAPP_CLOUD_ALLOWED_USERS",
    );
    let allow_all_users = allow_all(boot, extra)?;
    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let adapter = Arc::new(WhatsAppCloudAdapter::new(transport()?, config));
    let state = HookState {
        adapter: Arc::clone(&adapter),
        verify_token,
    };
    let path = hook_path(boot, PLATFORM)?;
    let router = Router::new()
        .route(&path, get(handle_verify).post(handle_webhook))
        .with_state(state);
    let webhook = guard_routes(router, WEBHOOK_MAX_BODY_BYTES);

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: phone_number_id,
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

async fn handle_verify(
    State(state): State<HookState>,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    let mode = params.get("hub.mode").map(String::as_str).unwrap_or("");
    let token = params
        .get("hub.verify_token")
        .map(String::as_str)
        .unwrap_or("");
    let challenge = params
        .get("hub.challenge")
        .map(String::as_str)
        .unwrap_or("");
    match verify_handshake(mode, token, Some(state.verify_token.as_str()), challenge) {
        VerifyOutcome::Challenge(value) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            value,
        )
            .into_response(),
        VerifyOutcome::Refused { status, .. } => {
            let code = StatusCode::from_u16(status).unwrap_or(StatusCode::FORBIDDEN);
            code.into_response()
        }
    }
}

async fn handle_webhook(
    State(state): State<HookState>,
    headers: HeaderMap,
    body: Bytes,
) -> StatusCode {
    let signature = headers
        .get("x-hub-signature-256")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    match state.adapter.submit_webhook_body(&body, signature).await {
        Ok(_) => StatusCode::OK,
        Err(WebhookSubmitError::Unauthorized) => StatusCode::UNAUTHORIZED,
        Err(WebhookSubmitError::BadRequest) => StatusCode::BAD_REQUEST,
        Err(WebhookSubmitError::PayloadTooLarge) => StatusCode::PAYLOAD_TOO_LARGE,
        Err(WebhookSubmitError::Unavailable(_)) => StatusCode::SERVICE_UNAVAILABLE,
    }
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn cfg_text(extra: Option<&Map<String, Value>>, key: &str) -> Option<String> {
    extra?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn cfg_or_secret(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> Option<String> {
    cfg_text(extra, key).or_else(|| secret_text(boot, env))
}

fn allowlist(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    primary_env: &str,
    alias_env: &str,
) -> HashSet<String> {
    if let Some(value) = extra.and_then(|extra| extra.get(key)) {
        return match value {
            Value::Array(items) => items
                .iter()
                .filter_map(|item| match item {
                    Value::String(id) => Some(id.trim().to_owned()),
                    Value::Number(id) => Some(id.to_string()),
                    _ => None,
                })
                .filter(|id| !id.is_empty())
                .collect(),
            Value::String(text) => parse_allowlist(text),
            Value::Number(id) => [id.to_string()].into(),
            _ => HashSet::new(),
        };
    }
    secret_text(boot, primary_env)
        .or_else(|| secret_text(boot, alias_env))
        .map(|text| parse_allowlist(&text))
        .unwrap_or_default()
}

fn allow_all(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Result<bool, &'static str> {
    match extra.and_then(|extra| extra.get("allow_all_users")) {
        Some(Value::Bool(on)) => return Ok(*on),
        Some(Value::String(raw)) => return parse_flag(raw).ok_or(ERR_ALLOW_ALL),
        Some(Value::Null) | None => {}
        Some(_) => return Err(ERR_ALLOW_ALL),
    }
    match secret_text(boot, "WHATSAPP_CLOUD_ALLOW_ALL_USERS") {
        None => Ok(false),
        Some(raw) => parse_flag(&raw).ok_or(ERR_ALLOW_ALL),
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, sign_hmac_sha256_hex};
    use reqwest::StatusCode;
    use serde_json::json;

    use super::build;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const PHONE_ID: &str = "1234567890";
    const WABA_ID: &str = "WABA-TEST";
    const ACCESS_TOKEN: &str = "test-access-token";
    const APP_SECRET: &str = "test-app-secret";
    const VERIFY_TOKEN: &str = "test-verify-token";
    const HOOK_PATH: &str = "/webhooks/whatsapp_cloud/default";

    async fn serve(router: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (format!("http://{addr}"), task)
    }

    fn profile(home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn base_config() -> serde_json::Value {
        json!({
            "platforms": {
                "whatsapp_cloud": {
                    "extra": {
                        "phone_number_id": PHONE_ID,
                        "access_token": ACCESS_TOKEN,
                        "app_secret": APP_SECRET,
                        "verify_token": VERIFY_TOKEN,
                        "waba_id": WABA_ID
                    }
                }
            }
        })
    }

    fn payload(phone_id: &str, wamid: &str, body: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "id": WABA_ID,
                "changes": [{
                    "field": "messages",
                    "value": {
                        "metadata": { "phone_number_id": phone_id },
                        "messages": [{
                            "id": wamid,
                            "from": "15550001",
                            "type": "text",
                            "text": { "body": body }
                        }]
                    }
                }]
            }]
        }))
        .expect("serialize payload")
    }

    fn sig_header(body: &[u8]) -> String {
        format!(
            "sha256={}",
            sign_hmac_sha256_hex(APP_SECRET.as_bytes(), body)
        )
    }

    #[tokio::test]
    async fn meta_handshake_and_signed_delivery() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&Boot {
            profile: &prof,
            config: &cfg,
            secrets: &secrets,
        })
        .expect("factory ok")
        .expect("binding present");
        assert_eq!(binding.account, PHONE_ID);
        assert_eq!(binding.adapter.platform(), "whatsapp_cloud");
        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();

        // Valid GET handshake echoes challenge as plain text.
        let ok_get = client
            .get(format!(
                "{base}{HOOK_PATH}?hub.mode=subscribe&hub.verify_token={VERIFY_TOKEN}&hub.challenge=chal-42"
            ))
            .send()
            .await
            .expect("resp");
        assert_eq!(ok_get.status(), StatusCode::OK);
        assert_eq!(ok_get.text().await.expect("text"), "chal-42");

        // Wrong verify token returns 403.
        let bad_get = client
            .get(format!(
                "{base}{HOOK_PATH}?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=chal-42"
            ))
            .send()
            .await
            .expect("resp");
        assert_eq!(bad_get.status(), StatusCode::FORBIDDEN);

        // Tampered signed byte returns 401.
        let body = payload(PHONE_ID, "wamid.test", "hi");
        let sig = sig_header(&body);
        let mut tampered = body.clone();
        let last = tampered.len() - 1;
        tampered[last] = if tampered[last] == b'}' { b'{' } else { b'}' };
        let bad_post = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-hub-signature-256", &sig)
            .body(tampered)
            .send()
            .await
            .expect("resp");
        assert_eq!(bad_post.status(), StatusCode::UNAUTHORIZED);

        // Valid delivery settles through WebhookIntake and emits one DM event.
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let good_post = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-hub-signature-256", &sig)
            .body(body.clone())
            .send()
            .await
            .expect("resp");
        assert_eq!(good_post.status(), StatusCode::OK);
        let event = consumer.await.expect("consumer join");
        assert_eq!(event.event_id, "wamid.test");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.msg.text, "hi");
        assert_eq!(event.msg.chat_id, "15550001");

        // Replay returns 200 OK and emits zero new events.
        let replay_post = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-hub-signature-256", &sig)
            .body(body)
            .send()
            .await
            .expect("resp");
        assert_eq!(replay_post.status(), StatusCode::OK);
        assert!(
            tokio::time::timeout(Duration::from_millis(80), binding.adapter.next_event())
                .await
                .is_err(),
            "replay must not enqueue a second event"
        );
        server.abort();
    }

    #[tokio::test]
    async fn meta_wrong_account_is_ignored() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&Boot {
            profile: &prof,
            config: &cfg,
            secrets: &secrets,
        })
        .expect("factory ok")
        .expect("binding present");
        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();

        let body = payload("9999999999", "wamid.wrong", "ignored");
        let sig = sig_header(&body);
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-hub-signature-256", &sig)
            .body(body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            tokio::time::timeout(Duration::from_millis(80), binding.adapter.next_event())
                .await
                .is_err(),
            "wrong account delivery must not enqueue an event"
        );
        server.abort();
    }
}
