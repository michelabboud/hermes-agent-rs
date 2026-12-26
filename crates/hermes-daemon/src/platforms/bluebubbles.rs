//! BlueBubbles platform factory (iMessage via BlueBubbles server webhook).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.bluebubbles`)
//! and its isolated secrets are read — never the process environment or
//! another profile.
//!
//! **Required settings.** `server_url`/`BLUEBUBBLES_SERVER_URL` (HTTPS or
//! literal loopback HTTP, no embedded credentials) and
//! `password`/`BLUEBUBBLES_PASSWORD`. The account id is the normalized
//! server URL without credentials.
//!
//! **Webhook route.** Mounted at `/webhooks/bluebubbles/{profile}` behind
//! [`guard_routes`] with [`DEFAULT_BODY_LIMIT`]:
//! - `POST` authenticates in exact Python priority order: query `password`,
//!   query `guid`, header `x-password`, header `x-guid`, header
//!   `x-bluebubbles-guid`. Duplicate auth fields or absent/mismatched
//!   credentials return `401` JSON `{"error":"unauthorized"}`. Auth-bearing
//!   query parameters and headers are never logged.
//! - Accepts JSON payloads or `application/x-www-form-urlencoded` bodies
//!   carrying JSON in `payload`, `data`, or `message`. Malformed payloads
//!   return `400` JSON `{"error":"invalid payload"}`; valid or ignored
//!   deliveries return `200` text `"ok"`.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{RawQuery, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::post;
use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_gateway::messaging::{Kind, Route};
use hermes_platforms::bluebubbles::{
    BlueBubblesAdapter, BlueBubblesConfig, PLATFORM, parse_webhook_event,
};
use hermes_platforms::common::{constant_time_eq, parse_form_urlencoded, trim_base_url};
use hermes_platforms::transport::lines::trusted_stream_url;
use serde_json::{Map, Value, json};

use super::other::{DEFAULT_BODY_LIMIT, enabled, guard_routes, hook_path, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "bluebubbles: profile name is invalid";
/// Enabled (or partially configured) without server_url and password.
pub const ERR_NOT_CONFIGURED: &str =
    "bluebubbles: configure server_url/BLUEBUBBLES_SERVER_URL and password/BLUEBUBBLES_PASSWORD";
/// `server_url` failed HTTPS / literal-loopback HTTP or credential checks.
pub const ERR_SERVER_URL: &str =
    "bluebubbles: server_url must be HTTPS or literal loopback HTTP without credentials";
/// `require_mention` or `private_api_enabled` is not a recognised boolean.
pub const ERR_FLAG: &str = "bluebubbles: boolean setting must be true or false";

#[derive(Clone)]
struct HookState {
    adapter: Arc<BlueBubblesAdapter>,
    password: String,
}

/// The registered [`super::Factory`]: build the BlueBubbles adapter and
/// its authenticated POST webhook router on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let server_url = setting(boot, PLATFORM, "server_url", "BLUEBUBBLES_SERVER_URL");
    let password = setting(boot, PLATFORM, "password", "BLUEBUBBLES_PASSWORD");
    let has_url = server_url.is_some();
    let has_password = password.is_some();
    if !(has_url && has_password) {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if has_url || has_password => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let raw_url = server_url.ok_or(ERR_NOT_CONFIGURED)?;
    let password = password.ok_or(ERR_NOT_CONFIGURED)?;
    let validated = trusted_stream_url(&raw_url).map_err(|_| ERR_SERVER_URL)?;
    let account = trim_base_url(validated.as_str());

    let private_api_enabled = flag(
        boot,
        extra,
        "private_api_enabled",
        "BLUEBUBBLES_PRIVATE_API_ENABLED",
        false,
    )?;
    let require_mention = flag(
        boot,
        extra,
        "require_mention",
        "BLUEBUBBLES_REQUIRE_MENTION",
        false,
    )?;
    let mention_patterns = patterns(
        boot,
        extra,
        "mention_patterns",
        "BLUEBUBBLES_MENTION_PATTERNS",
    );
    let allowed_users = allowlist(boot, extra, "allowed_users", "BLUEBUBBLES_ALLOWED_USERS");
    let home = setting(boot, PLATFORM, "home_channel", "BLUEBUBBLES_HOME_CHANNEL").map(|chat| {
        let kind = if chat.contains(";+;") {
            Kind::Group
        } else {
            Kind::Dm
        };
        Route {
            chat,
            kind,
            thread: None,
            scope: None,
        }
    });

    let has_allowlist = !allowed_users.is_empty()
        || boot
            .secrets
            .get("GATEWAY_ALLOWED_USERS")
            .is_some_and(|v| !v.trim().is_empty());
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = BlueBubblesConfig {
        server_url: Some(account.clone()),
        password: Some(password.clone()),
        private_api_enabled,
    };
    let adapter = Arc::new(
        BlueBubblesAdapter::new(transport()?, config)
            .with_mention_gating(require_mention, mention_patterns),
    );
    let state = HookState {
        adapter: Arc::clone(&adapter),
        password,
    };
    let path = hook_path(boot, PLATFORM)?;
    let router = Router::new()
        .route(&path, post(handle_webhook))
        .with_state(state);
    let webhook = guard_routes(router, DEFAULT_BODY_LIMIT);

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users: false,
        },
        home,
        require_mention,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::Off,
    }))
}

async fn handle_webhook(
    State(state): State<HookState>,
    RawQuery(raw_query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Ok(token) = extract_auth_token(raw_query.as_deref(), &headers) else {
        return unauthorized_response();
    };
    if !constant_time_eq(&token, &state.password) {
        return unauthorized_response();
    }
    let Ok(payload) = parse_webhook_body(&headers, &body) else {
        return invalid_payload_response();
    };
    let event = match parse_webhook_event(&payload) {
        Ok(Some(event)) => event,
        Ok(None) => return ok_response(),
        Err(_) => return invalid_payload_response(),
    };
    match state.adapter.submit_webhook_event(event).await {
        Ok(_) => ok_response(),
        Err(err) => {
            let status =
                StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
            (status, Json(json!({"error": err.reason()}))).into_response()
        }
    }
}

fn unauthorized_response() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": "unauthorized"})),
    )
        .into_response()
}

fn invalid_payload_response() -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"error": "invalid payload"})),
    )
        .into_response()
}

fn ok_response() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        "ok",
    )
        .into_response()
}

fn single_header<'a>(headers: &'a HeaderMap, name: &str) -> Result<Option<&'a str>, ()> {
    let mut iter = headers.get_all(name).iter();
    let Some(first) = iter.next() else {
        return Ok(None);
    };
    if iter.next().is_some() {
        return Err(());
    }
    first.to_str().map(Some).map_err(|_| ())
}

/// Extract the webhook credential in exact Python priority order:
/// query `password`, query `guid`, header `x-password`, header `x-guid`,
/// header `x-bluebubbles-guid`. Duplicate auth fields or non-UTF-8 auth
/// headers are rejected; the first nonempty trimmed value wins.
fn extract_auth_token(raw_query: Option<&str>, headers: &HeaderMap) -> Result<String, ()> {
    let mut query_password: Option<String> = None;
    let mut query_guid: Option<String> = None;
    if let Some(query) = raw_query {
        for (key, value) in parse_form_urlencoded(query) {
            let slot = match key.as_str() {
                "password" => &mut query_password,
                "guid" => &mut query_guid,
                _ => continue,
            };
            if slot.is_some() {
                return Err(());
            }
            *slot = Some(value);
        }
    }
    let candidates = [
        query_password.as_deref(),
        query_guid.as_deref(),
        single_header(headers, "x-password")?,
        single_header(headers, "x-guid")?,
        single_header(headers, "x-bluebubbles-guid")?,
    ];
    let Some(token) = candidates
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|value| !value.is_empty())
    else {
        return Err(());
    };
    Ok(token.to_owned())
}

fn is_form_urlencoded(headers: &HeaderMap) -> bool {
    let Some(raw) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let mime = raw.split(';').next().unwrap_or("").trim();
    mime.eq_ignore_ascii_case("application/x-www-form-urlencoded")
}

fn parse_webhook_body(headers: &HeaderMap, body: &[u8]) -> Result<Value, ()> {
    if is_form_urlencoded(headers) {
        let text = std::str::from_utf8(body).map_err(|_| ())?;
        let fields = parse_form_urlencoded(text);
        let raw_json = ["payload", "data", "message"].iter().find_map(|key| {
            fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.trim())
                .filter(|v| !v.is_empty())
        });
        let Some(raw_json) = raw_json else {
            return Err(());
        };
        serde_json::from_str::<Value>(raw_json).map_err(|_| ())
    } else {
        serde_json::from_slice::<Value>(body).map_err(|_| ())
    }
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn flag(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    default: bool,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, env) {
        return parse_flag(&raw).ok_or(ERR_FLAG);
    }
    match extra.and_then(|map| map.get(key)) {
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_FLAG),
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(ERR_FLAG),
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn allowlist(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> HashSet<String> {
    if let Some(text) = secret_text(boot, env) {
        return parse_allowlist(&text);
    }
    match extra.and_then(|map| map.get(key)) {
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

fn patterns(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> Vec<String> {
    if let Some(text) = secret_text(boot, env) {
        return text
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(ToOwned::to_owned)
            .collect();
    }
    match extra.and_then(|map| map.get(key)) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        Some(Value::String(text)) => text
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::Kind;
    use hermes_platforms::common::form_encode;
    use reqwest::StatusCode;
    use serde_json::{Value, json};

    use super::{ERR_SERVER_URL, build};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const SERVER_URL: &str = "http://127.0.0.1:1234";
    const PASSWORD: &str = "test-bb-secret";
    const HOOK_PATH: &str = "/webhooks/bluebubbles/default";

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

    fn base_config() -> Value {
        json!({
            "platforms": {
                "bluebubbles": {
                    "extra": {
                        "server_url": SERVER_URL,
                        "password": PASSWORD,
                        "home_channel": "iMessage;-;home@example.test"
                    }
                }
            }
        })
    }

    #[tokio::test]
    async fn bluebubbles_webhook_auth_and_chat_guid() {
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

        assert_eq!(binding.account, SERVER_URL);
        assert_eq!(binding.adapter.platform(), "bluebubbles");
        assert_eq!(
            binding.home.as_ref().map(|r| r.chat.as_str()),
            Some("iMessage;-;home@example.test")
        );

        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();

        // Invalid credential returns 401 JSON {"error":"unauthorized"}.
        let bad = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-guid", "wrong-secret")
            .json(&json!({"type": "new-message", "data": {}}))
            .send()
            .await
            .expect("resp");
        assert_eq!(bad.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            bad.json::<Value>().await.expect("json"),
            json!({"error": "unauthorized"})
        );

        // Wrong higher-priority query password must NOT fall back to valid x-guid.
        let priority_fail = client
            .post(format!("{base}{HOOK_PATH}?password=wrong"))
            .header("x-guid", PASSWORD)
            .json(&json!({"type": "new-message", "data": {}}))
            .send()
            .await
            .expect("resp");
        assert_eq!(priority_fail.status(), StatusCode::UNAUTHORIZED);

        // Duplicate auth field in query string returns 401.
        let dup_query = client
            .post(format!(
                "{base}{HOOK_PATH}?password={PASSWORD}&password={PASSWORD}"
            ))
            .json(&json!({"type": "new-message", "data": {}}))
            .send()
            .await
            .expect("resp");
        assert_eq!(dup_query.status(), StatusCode::UNAUTHORIZED);

        // Duplicate auth header returns 401.
        let mut dup_headers = reqwest::header::HeaderMap::new();
        dup_headers.append(
            "x-guid",
            reqwest::header::HeaderValue::from_static(PASSWORD),
        );
        dup_headers.append(
            "x-guid",
            reqwest::header::HeaderValue::from_static(PASSWORD),
        );
        let dup_header = client
            .post(format!("{base}{HOOK_PATH}"))
            .headers(dup_headers)
            .json(&json!({"type": "new-message", "data": {}}))
            .send()
            .await
            .expect("resp");
        assert_eq!(dup_header.status(), StatusCode::UNAUTHORIZED);

        // Accepted x-guid header with nested data.chats[0].guid.
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let nested_payload = json!({
            "type": "new-message",
            "data": {
                "guid": "m",
                "text": "hi",
                "chats": [{"guid": "iMessage;-;chat"}],
                "handle": {"address": "alice@example.test"}
            }
        });
        let ok_hdr = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-guid", PASSWORD)
            .json(&nested_payload)
            .send()
            .await
            .expect("resp");
        assert_eq!(ok_hdr.status(), StatusCode::OK);
        assert_eq!(ok_hdr.text().await.expect("text"), "ok");

        let ev = consumer.await.expect("join");
        assert_eq!(ev.event_id, "m");
        assert_eq!(ev.msg.message_id.as_deref(), Some("m"));
        assert_eq!(ev.msg.chat_id, "iMessage;-;chat");
        assert_eq!(ev.msg.user_id, "alice@example.test");
        assert_eq!(ev.msg.text, "hi");
        assert_eq!(ev.route.kind, Kind::Dm);

        // Accepted password query alias with form-wrapped JSON payload.
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let form_json = serde_json::to_string(&json!({
            "type": "new-message",
            "data": {
                "guid": "m-form",
                "text": "from form",
                "chats": [{"guid": "iMessage;+;group-chat"}],
                "handle": {"address": "bob@example.test"}
            }
        }))
        .expect("serialize");
        let form_body = form_encode(&[("payload".to_owned(), form_json)]);
        let ok_form = client
            .post(format!("{base}{HOOK_PATH}?password={PASSWORD}"))
            .header("content-type", "application/x-www-form-urlencoded")
            .body(form_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(ok_form.status(), StatusCode::OK);
        assert_eq!(ok_form.text().await.expect("text"), "ok");

        let ev2 = consumer.await.expect("join");
        assert_eq!(ev2.event_id, "m-form");
        assert_eq!(ev2.msg.chat_id, "iMessage;+;group-chat");
        assert_eq!(ev2.route.kind, Kind::Group);

        // Malformed payload returns 400 JSON {"error":"invalid payload"}.
        let malformed = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("x-guid", PASSWORD)
            .header("content-type", "application/x-www-form-urlencoded")
            .body("payload=not-json")
            .send()
            .await
            .expect("resp");
        assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            malformed.json::<Value>().await.expect("json"),
            json!({"error": "invalid payload"})
        );

        // From-me and reaction fixtures return 200 "ok" and add no event.
        for ignored in [
            json!({
                "type": "new-message",
                "data": {
                    "guid": "m-mine",
                    "text": "own",
                    "isFromMe": true,
                    "chats": [{"guid": "iMessage;-;chat"}],
                    "handle": {"address": "me@example.test"}
                }
            }),
            json!({
                "type": "new-message",
                "data": {
                    "guid": "m-react",
                    "text": "Loved hi",
                    "associatedMessageType": 2001,
                    "chats": [{"guid": "iMessage;-;chat"}],
                    "handle": {"address": "alice@example.test"}
                }
            }),
        ] {
            let resp = client
                .post(format!("{base}{HOOK_PATH}"))
                .header("x-guid", PASSWORD)
                .json(&ignored)
                .send()
                .await
                .expect("resp");
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.text().await.expect("text"), "ok");
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(80), binding.adapter.next_event())
                .await
                .is_err(),
            "ignored fixtures must not enqueue any event"
        );

        // Non-loopback HTTP server_url is rejected.
        let bad_cfg = json!({
            "platforms": {
                "bluebubbles": {
                    "extra": {
                        "server_url": "http://bluebubbles.example.test",
                        "password": PASSWORD
                    }
                }
            }
        });
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &bad_cfg,
                secrets: &secrets,
            })
            .err(),
            Some(ERR_SERVER_URL)
        );

        server.abort();
    }
}
