//! SMS (Twilio) platform factory (REST outbound + signed form webhook).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.sms`) and its
//! isolated secrets are read — never the process environment or another
//! profile.
//!
//! **Required keys.** `account_sid`/`TWILIO_ACCOUNT_SID`,
//! `auth_token`/`TWILIO_AUTH_TOKEN`, `from_number`/`TWILIO_PHONE_NUMBER`,
//! and explicit external `webhook_url`/`SMS_WEBHOOK_URL` (legacy Rust alias
//! `TWILIO_WEBHOOK_URL`). `webhook_url` must be HTTPS with no userinfo or
//! fragment. Optional: `api_base`/`TWILIO_API_BASE_URL` (defaults to
//! [`DEFAULT_API_BASE`]).
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the platform.
//! Absent `enabled` turns the platform on when all four required keys are
//! present; `enabled: true` or partial configuration without all four
//! returns a fixed diagnostic that never echoes a configured value.
//!
//! **Webhook route.** Mounted at `/webhooks/sms/{profile}` behind
//! [`guard_routes`] with the 65,536-byte body cap. Every 200, 400, 403,
//! and 413 response returns `content-type: application/xml` with the empty
//! TwiML body [`EMPTY_TWIML`]. `X-Twilio-Signature` is verified strictly
//! against the configured external `webhook_url`, never `Host`, forwarding
//! headers, or the incoming query string.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::sms::{
    DEFAULT_API_BASE, EMPTY_TWIML, PLATFORM, SmsAdapter, SmsConfig, SmsWebhookError,
    WEBHOOK_MAX_BODY_BYTES, is_valid_webhook_url,
};
use serde_json::{Map, Value};

use super::other::{enabled, guard_routes, hook_path, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "sms: profile name is invalid";
/// Enabled (or partially configured) without all four required settings.
pub const ERR_NOT_CONFIGURED: &str =
    "sms: configure account_sid, auth_token, from_number, and webhook_url";
/// Configured `webhook_url` failed HTTPS/userinfo/fragment validation.
pub const ERR_WEBHOOK_URL: &str =
    "sms: webhook_url must be an HTTPS URL without userinfo or fragment";
/// `allow_all_users` / `SMS_ALLOW_ALL_USERS` is not a boolean.
pub const ERR_ALLOW_ALL: &str = "sms: allow_all_users or SMS_ALLOW_ALL_USERS must be true or false";

#[derive(Clone)]
struct HookState {
    adapter: Arc<SmsAdapter>,
}

/// The registered [`super::Factory`]: build the Twilio SMS adapter and its
/// signed form webhook router on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let account_sid = setting(boot, PLATFORM, "account_sid", "TWILIO_ACCOUNT_SID");
    let auth_token = setting(boot, PLATFORM, "auth_token", "TWILIO_AUTH_TOKEN");
    let from_number = setting(boot, PLATFORM, "from_number", "TWILIO_PHONE_NUMBER");
    let webhook_url = setting(boot, PLATFORM, "webhook_url", "SMS_WEBHOOK_URL").or_else(|| {
        boot.secrets
            .get("TWILIO_WEBHOOK_URL")
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    });

    let required = [
        account_sid.is_some(),
        auth_token.is_some(),
        from_number.is_some(),
        webhook_url.is_some(),
    ];
    let present_count = required.iter().filter(|on| **on).count();
    if present_count < required.len() {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if present_count > 0 => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let account_sid = account_sid.ok_or(ERR_NOT_CONFIGURED)?;
    let auth_token = auth_token.ok_or(ERR_NOT_CONFIGURED)?;
    let from_number = from_number.ok_or(ERR_NOT_CONFIGURED)?;
    let webhook_url = webhook_url.ok_or(ERR_NOT_CONFIGURED)?;
    if !is_valid_webhook_url(&webhook_url) {
        return Err(ERR_WEBHOOK_URL);
    }

    let api_base = setting(boot, PLATFORM, "api_base", "TWILIO_API_BASE_URL")
        .unwrap_or_else(|| DEFAULT_API_BASE.to_owned());

    let allowed_users = allowlist(boot, extra);
    let allow_all_users = allow_all(boot, extra)?;
    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || boot
            .secrets
            .get("GATEWAY_ALLOWED_USERS")
            .is_some_and(|v| !v.trim().is_empty());
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = SmsConfig {
        account_sid: Some(account_sid),
        auth_token: Some(auth_token),
        from_number: Some(from_number.clone()),
        api_base: Some(api_base),
        webhook_url: Some(webhook_url),
    };
    let adapter = Arc::new(SmsAdapter::new(transport()?, config));
    let state = HookState {
        adapter: Arc::clone(&adapter),
    };
    let path = hook_path(boot, PLATFORM)?;
    let router = Router::new()
        .route(&path, post(handle_webhook))
        .with_state(state);
    let webhook = guard_routes(router, WEBHOOK_MAX_BODY_BYTES)
        .layer(middleware::map_response(twiml_on_payload_too_large));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: from_number,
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

async fn handle_webhook(
    State(state): State<HookState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let signature = headers
        .get("x-twilio-signature")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let status = match state.adapter.submit_webhook_form(&body, signature).await {
        Ok(_) => StatusCode::OK,
        Err(SmsWebhookError::BadRequest) => StatusCode::BAD_REQUEST,
        Err(SmsWebhookError::Forbidden) => StatusCode::FORBIDDEN,
        Err(SmsWebhookError::Unavailable(_)) => StatusCode::SERVICE_UNAVAILABLE,
    };
    empty_twiml(status)
}

async fn twiml_on_payload_too_large(response: Response) -> Response {
    if response.status() == StatusCode::PAYLOAD_TOO_LARGE {
        empty_twiml(StatusCode::PAYLOAD_TOO_LARGE)
    } else {
        response
    }
}

fn empty_twiml(status: StatusCode) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/xml")],
        EMPTY_TWIML,
    )
        .into_response()
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn allowlist(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> HashSet<String> {
    if let Some(raw) = boot
        .secrets
        .get("SMS_ALLOWED_USERS")
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        return parse_allowlist(raw);
    }
    match extra.and_then(|e| e.get("allowed_users")) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(id) => Some(id.trim().to_owned()),
                Value::Number(id) => Some(id.to_string()),
                _ => None,
            })
            .filter(|id| !id.is_empty())
            .collect(),
        Some(Value::String(text)) => parse_allowlist(text),
        Some(Value::Number(id)) => [id.to_string()].into(),
        _ => HashSet::new(),
    }
}

fn allow_all(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Result<bool, &'static str> {
    if let Some(raw) = boot
        .secrets
        .get("SMS_ALLOW_ALL_USERS")
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        return parse_flag(raw).ok_or(ERR_ALLOW_ALL);
    }
    match extra.and_then(|e| e.get("allow_all_users")) {
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_ALLOW_ALL),
        Some(Value::Null) | None => Ok(false),
        Some(_) => Err(ERR_ALLOW_ALL),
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
    use hermes_gateway::Kind;
    use hermes_platforms::sms::{
        EMPTY_TWIML, WEBHOOK_MAX_BODY_BYTES, parse_strict_form, twilio_signature,
    };
    use reqwest::StatusCode;
    use reqwest::header::CONTENT_TYPE;
    use serde_json::json;

    use super::{ERR_WEBHOOK_URL, build};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const ACCOUNT_SID: &str = "AC00000000000000000000000000000001";
    const AUTH_TOKEN: &str = "synthetic-twilio-auth-token";
    const FROM_NUMBER: &str = "+15550100";
    const WEBHOOK_URL: &str = "https://hooks.example.test/webhooks/sms/default";
    const HOOK_PATH: &str = "/webhooks/sms/default";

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

    fn config_with_url(webhook_url: &str) -> serde_json::Value {
        json!({
            "platforms": {
                "sms": {
                    "extra": {
                        "account_sid": ACCOUNT_SID,
                        "auth_token": AUTH_TOKEN,
                        "from_number": FROM_NUMBER,
                        "webhook_url": webhook_url
                    }
                }
            }
        })
    }

    fn sign(raw: &[u8]) -> String {
        let fields = parse_strict_form(raw).expect("valid form");
        twilio_signature(WEBHOOK_URL, &fields, AUTH_TOKEN)
    }

    async fn assert_empty_twiml(resp: reqwest::Response, expected: StatusCode) {
        assert_eq!(resp.status(), expected);
        assert_eq!(
            resp.headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok()),
            Some("application/xml")
        );
        assert_eq!(resp.text().await.expect("body"), EMPTY_TWIML);
    }

    #[tokio::test]
    async fn twilio_signed_form_route() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = config_with_url(WEBHOOK_URL);
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&Boot {
            profile: &prof,
            config: &cfg,
            secrets: &secrets,
        })
        .expect("factory ok")
        .expect("binding present");
        assert_eq!(binding.account, FROM_NUMBER);
        assert_eq!(binding.adapter.platform(), "sms");

        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();
        let url = format!("{base}{HOOK_PATH}");

        let raw = b"From=%2B15550101&To=%2B15550100&Body=hi&MessageSid=SM1";
        let sig = sign(raw);

        // Wrong Host header must not affect signature verification against
        // the configured external HTTPS webhook_url.
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let good = client
            .post(&url)
            .header("host", "spoofed.attacker.invalid")
            .header("content-type", "application/x-www-form-urlencoded")
            .header("x-twilio-signature", &sig)
            .body(raw.to_vec())
            .send()
            .await
            .expect("good response");
        assert_empty_twiml(good, StatusCode::OK).await;

        let event = consumer.await.expect("consumer join");
        assert_eq!(event.event_id, "SM1");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.msg.text, "hi");
        assert_eq!(event.msg.chat_id, "+15550101");

        // Second valid delivery returns 200 empty TwiML and enqueues nothing new.
        let replay = client
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .header("x-twilio-signature", &sig)
            .body(raw.to_vec())
            .send()
            .await
            .expect("replay response");
        assert_empty_twiml(replay, StatusCode::OK).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(80), binding.adapter.next_event())
                .await
                .is_err(),
            "replay must not enqueue a second event"
        );

        // Changed Body with original signature returns 403 empty TwiML.
        let tampered = client
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .header("x-twilio-signature", &sig)
            .body(b"From=%2B15550101&To=%2B15550100&Body=bye&MessageSid=SM1".to_vec())
            .send()
            .await
            .expect("tampered response");
        assert_empty_twiml(tampered, StatusCode::FORBIDDEN).await;

        // Duplicate form key returns 400 empty TwiML.
        let dup_key = client
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .header("x-twilio-signature", &sig)
            .body(b"From=%2B15550101&To=%2B15550100&Body=hi&Body=evil&MessageSid=SM2".to_vec())
            .send()
            .await
            .expect("dup key response");
        assert_empty_twiml(dup_key, StatusCode::BAD_REQUEST).await;

        // Oversize body (> 65,536 bytes) returns 413 empty TwiML.
        let oversize = client
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(vec![b'a'; WEBHOOK_MAX_BODY_BYTES + 1])
            .send()
            .await
            .expect("oversize response");
        assert_empty_twiml(oversize, StatusCode::PAYLOAD_TOO_LARGE).await;

        // Chunked oversize body also returns 413 empty TwiML.
        let chunked_body = reqwest::Body::wrap_stream(futures::stream::iter(vec![
            Ok::<Vec<u8>, std::io::Error>(vec![b'x'; 40_000]),
            Ok::<Vec<u8>, std::io::Error>(vec![b'y'; 40_000]),
        ]));
        let chunked_oversize = client
            .post(&url)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(chunked_body)
            .send()
            .await
            .expect("chunked oversize response");
        assert_empty_twiml(chunked_oversize, StatusCode::PAYLOAD_TOO_LARGE).await;

        // Invalid webhook_url values are refused at factory build time.
        for bad_url in [
            "http://hooks.example.test/webhooks/sms/default",
            "https://user:pass@hooks.example.test/webhooks/sms/default",
            "https://hooks.example.test/webhooks/sms/default#frag",
        ] {
            let bad_cfg = config_with_url(bad_url);
            let err = build(&Boot {
                profile: &prof,
                config: &bad_cfg,
                secrets: &secrets,
            })
            .err();
            assert_eq!(err, Some(ERR_WEBHOOK_URL), "bad url {bad_url}");
        }

        server.abort();
    }
}
