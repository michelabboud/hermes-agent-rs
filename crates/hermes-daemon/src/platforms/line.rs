//! LINE Messaging API platform factory (webhook + reply/push).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.line`) and its
//! isolated secrets are read — never the process environment or another
//! profile.
//!
//! **Precedence.** Scoped secrets win over `platforms.line.extra.<key>`
//! via [`setting`].
//!
//! **Required keys.** `channel_access_token` / `LINE_CHANNEL_ACCESS_TOKEN`,
//! `channel_secret` / `LINE_CHANNEL_SECRET`, and `bot_user_id` /
//! `LINE_BOT_USER_ID` (verified against `GET /v2/bot/info` on adapter
//! start). Optional: `api_base` / `LINE_API_BASE_URL` (defaults to
//! [`DEFAULT_API_BASE`]).
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the platform.
//! Absent `enabled` enables the platform when all three required keys are
//! present; `enabled: true` or partial configuration without all three
//! returns a fixed diagnostic that never echoes a configured value.
//!
//! **Webhook route.** Mounted at `/webhooks/line/{profile}` behind
//! [`guard_routes`] with the 1 MiB [`DEFAULT_BODY_LIMIT`]:
//! - `POST` verifies `X-Line-Signature` over raw bytes and submits valid
//!   batches through the adapter's acknowledged webhook intake.
//! - Response bodies are exact text strings: 200 `"ok"`, 401
//!   `"invalid signature"`, 400 `"bad json"`, 413 `"payload too large"`,
//!   and 503 `"unavailable"`.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::line::{
    DEFAULT_API_BASE, LineAdapter, LineConfig, LineWebhookError, PLATFORM,
};
use hermes_platforms::transport::HttpTransport;
use serde_json::{Map, Value};

use super::other::{DEFAULT_BODY_LIMIT, enabled, guard_routes, hook_path, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "line: profile name is invalid";
/// Enabled (or partially configured) without all three required settings.
pub const ERR_NOT_CONFIGURED: &str =
    "line: configure channel_access_token, channel_secret, and bot_user_id";
/// `allow_all_users` / `LINE_ALLOW_ALL_USERS` is not a boolean.
pub const ERR_ALLOW_ALL: &str =
    "line: allow_all_users or LINE_ALLOW_ALL_USERS must be true or false";

#[derive(Clone)]
struct HookState {
    adapter: Arc<LineAdapter>,
}

/// The registered [`super::Factory`]: build the LINE adapter and its
/// authenticated POST webhook router on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    build_inner(boot, None)
}

#[cfg(test)]
fn build_with_transport(
    boot: &Boot<'_>,
    http: Arc<dyn HttpTransport>,
) -> Result<Option<Binding>, &'static str> {
    build_inner(boot, Some(http))
}

fn build_inner(
    boot: &Boot<'_>,
    custom_transport: Option<Arc<dyn HttpTransport>>,
) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let channel_access_token = setting(
        boot,
        PLATFORM,
        "channel_access_token",
        "LINE_CHANNEL_ACCESS_TOKEN",
    );
    let channel_secret = setting(boot, PLATFORM, "channel_secret", "LINE_CHANNEL_SECRET");
    let bot_user_id = setting(boot, PLATFORM, "bot_user_id", "LINE_BOT_USER_ID");

    let required = [
        channel_access_token.is_some(),
        channel_secret.is_some(),
        bot_user_id.is_some(),
    ];
    let present_count = required.iter().filter(|on| **on).count();
    if present_count < required.len() {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if present_count > 0 => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let bot_user_id = bot_user_id.ok_or(ERR_NOT_CONFIGURED)?;
    let api_base = setting(boot, PLATFORM, "api_base", "LINE_API_BASE_URL")
        .unwrap_or_else(|| DEFAULT_API_BASE.to_owned());

    let allowed_users = allowlist(boot, extra, "allowed_users", "LINE_ALLOWED_USERS");
    let mut allowed_chats = allowlist(boot, extra, "allowed_groups", "LINE_ALLOWED_GROUPS");
    allowed_chats.extend(allowlist(
        boot,
        extra,
        "allowed_rooms",
        "LINE_ALLOWED_ROOMS",
    ));
    let allow_all_users = allow_all(boot, extra)?;
    let has_allowlist = !allowed_users.is_empty()
        || !allowed_chats.is_empty()
        || allow_all_users
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = LineConfig {
        channel_access_token,
        channel_secret,
        bot_user_id: Some(bot_user_id.clone()),
        api_base: Some(api_base),
    };
    let http = match custom_transport {
        Some(t) => t,
        None => transport()?,
    };
    let adapter = Arc::new(LineAdapter::new(http, config));
    let state = HookState {
        adapter: Arc::clone(&adapter),
    };
    let path = hook_path(boot, PLATFORM)?;
    let router = Router::new()
        .route(&path, post(handle_webhook))
        .with_state(state);
    let webhook =
        guard_routes(router, DEFAULT_BODY_LIMIT).layer(middleware::from_fn(map_payload_too_large));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: bot_user_id,
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats,
            allow_all_users,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

async fn map_payload_too_large(request: Request, next: Next) -> Response {
    let resp = next.run(request).await;
    if resp.status() == StatusCode::PAYLOAD_TOO_LARGE {
        (StatusCode::PAYLOAD_TOO_LARGE, "payload too large").into_response()
    } else {
        resp
    }
}

async fn handle_webhook(
    State(state): State<HookState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let signature = headers
        .get("x-line-signature")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    match state.adapter.submit_webhook_body(&body, signature).await {
        Ok(_) => (StatusCode::OK, "ok").into_response(),
        Err(LineWebhookError::Unauthorized) => {
            (StatusCode::UNAUTHORIZED, "invalid signature").into_response()
        }
        Err(LineWebhookError::BadJson) => (StatusCode::BAD_REQUEST, "bad json").into_response(),
        Err(LineWebhookError::Unavailable(_)) => {
            (StatusCode::SERVICE_UNAVAILABLE, "unavailable").into_response()
        }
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

fn allowlist(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> HashSet<String> {
    if let Some(text) = secret_text(boot, env) {
        return parse_allowlist(&text);
    }
    let Some(value) = extra.and_then(|extra| extra.get(key)) else {
        return HashSet::new();
    };
    match value {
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
    }
}

fn allow_all(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, "LINE_ALLOW_ALL_USERS") {
        return parse_flag(&raw).ok_or(ERR_ALLOW_ALL);
    }
    match extra.and_then(|extra| extra.get("allow_all_users")) {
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
    use std::sync::Arc;
    use std::time::Duration;

    use base64::Engine as _;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{AdapterError, Kind, OutboundMessage};
    use hermes_platforms::transport::{FakeTransport, HttpResponse};
    use hmac::{Hmac, KeyInit, Mac};
    use reqwest::StatusCode;
    use serde_json::{Value, json};
    use sha2::Sha256;

    use super::{DEFAULT_BODY_LIMIT, build_with_transport};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    type HmacSha256 = Hmac<Sha256>;

    const CHANNEL_TOKEN: &str = "line-test-access";
    const CHANNEL_SECRET: &str = "line-test-secret";
    const BOT_USER_ID: &str = "Ubot123";
    const API_BASE: &str = "http://line.test";
    const HOOK_PATH: &str = "/webhooks/line/default";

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
                "line": {
                    "extra": {
                        "channel_access_token": CHANNEL_TOKEN,
                        "channel_secret": CHANNEL_SECRET,
                        "bot_user_id": BOT_USER_ID,
                        "api_base": API_BASE,
                        "allowed_users": ["u"],
                        "allowed_groups": ["G1"],
                        "allowed_rooms": ["R1"]
                    }
                }
            }
        })
    }

    fn sign_line(body: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(CHANNEL_SECRET.as_bytes()).expect("hmac key");
        mac.update(body);
        base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes())
    }

    #[tokio::test]
    async fn line_authenticates_and_routes_reply_tokens() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if req.method == "GET" && req.url.ends_with("/v2/bot/info") {
                HttpResponse::json(200, &json!({ "userId": BOT_USER_ID }))
            } else {
                HttpResponse::json(200, &json!({}))
            }
        }));
        let binding = build_with_transport(
            &Boot {
                profile: &prof,
                config: &cfg,
                secrets: &secrets,
            },
            fake.clone(),
        )
        .expect("factory ok")
        .expect("binding present");
        assert_eq!(binding.account, BOT_USER_ID);
        assert_eq!(binding.adapter.platform(), "line");
        assert!(binding.admission.allowed_users.contains("u"));
        assert!(binding.admission.allowed_chats.contains("G1"));
        assert!(binding.admission.allowed_chats.contains("R1"));
        assert!(!binding.admission.allow_all_users);

        // Start verifies bot_user_id via GET /v2/bot/info.
        binding.adapter.start().await.expect("start ok");
        assert_eq!(fake.requests()[0].url, "http://line.test/v2/bot/info");
        assert_eq!(fake.requests()[0].method, "GET");

        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();
        let url = format!("{base}{HOOK_PATH}");

        // Valid signed payload with one DM event.
        let body = br#"{"events":[{"type":"message","webhookEventId":"e","source":{"type":"user","userId":"u"},"message":{"type":"text","id":"m","text":"hi"},"replyToken":"t"}]}"#.to_vec();
        let sig = sign_line(&body);

        // Wrong HMAC returns 401 "invalid signature".
        let bad_sig = client
            .post(&url)
            .header("x-line-signature", "wrong-signature")
            .body(body.clone())
            .send()
            .await
            .expect("resp");
        assert_eq!(bad_sig.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(bad_sig.text().await.expect("text"), "invalid signature");

        // Signed invalid JSON returns 400 "bad json".
        let bad_json = b"{not json".to_vec();
        let bad_json_resp = client
            .post(&url)
            .header("x-line-signature", sign_line(&bad_json))
            .body(bad_json)
            .send()
            .await
            .expect("resp");
        assert_eq!(bad_json_resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(bad_json_resp.text().await.expect("text"), "bad json");

        // Signed non-array events returns 400 "bad json".
        let non_array = br#"{"events":"nope"}"#.to_vec();
        let non_array_resp = client
            .post(&url)
            .header("x-line-signature", sign_line(&non_array))
            .body(non_array)
            .send()
            .await
            .expect("resp");
        assert_eq!(non_array_resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(non_array_resp.text().await.expect("text"), "bad json");

        // Empty batch is a valid 200 "ok" health probe.
        let empty = br#"{"events":[]}"#.to_vec();
        let empty_resp = client
            .post(&url)
            .header("x-line-signature", sign_line(&empty))
            .body(empty)
            .send()
            .await
            .expect("resp");
        assert_eq!(empty_resp.status(), StatusCode::OK);
        assert_eq!(empty_resp.text().await.expect("text"), "ok");

        // Oversize body returns 413 "payload too large".
        let oversize = vec![b'x'; DEFAULT_BODY_LIMIT + 1];
        let oversize_resp = client
            .post(&url)
            .header("x-line-signature", sign_line(&oversize))
            .body(oversize)
            .send()
            .await
            .expect("resp");
        assert_eq!(oversize_resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            oversize_resp.text().await.expect("text"),
            "payload too large"
        );

        // Deliver first DM event e (message m, replyToken t).
        let adapter = binding.adapter.clone();
        let consumer1 = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let good_resp = client
            .post(&url)
            .header("x-line-signature", &sig)
            .body(body.clone())
            .send()
            .await
            .expect("resp");
        assert_eq!(good_resp.status(), StatusCode::OK);
        assert_eq!(good_resp.text().await.expect("text"), "ok");
        let event1 = consumer1.await.expect("consumer1 join");
        assert_eq!(event1.event_id, "e");
        assert_eq!(event1.route.kind, Kind::Dm);
        assert_eq!(event1.msg.chat_id, "u");
        assert_eq!(event1.msg.user_id, "u");
        assert_eq!(event1.msg.message_id.as_deref(), Some("m"));
        assert_eq!(event1.msg.text, "hi");

        // Deliver a second message in the same chat (e2, m2, t2) to prove
        // reply tokens are keyed strictly by message id.
        let body2 = br#"{"events":[{"type":"message","webhookEventId":"e2","source":{"type":"user","userId":"u"},"message":{"type":"text","id":"m2","text":"second"},"replyToken":"t2"}]}"#.to_vec();
        let adapter = binding.adapter.clone();
        let consumer2 = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event2 in time")
                .expect("second event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let good_resp2 = client
            .post(&url)
            .header("x-line-signature", sign_line(&body2))
            .body(body2)
            .send()
            .await
            .expect("resp2");
        assert_eq!(good_resp2.status(), StatusCode::OK);
        let event2 = consumer2.await.expect("consumer2 join");
        assert_eq!(event2.event_id, "e2");

        // Outgoing reply to m uses token t (not t2).
        let receipt1 = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "u".to_owned(),
                text: "reply-one".to_owned(),
                reply_to: Some("m".to_owned()),
            })
            .await
            .expect("reply 1 ok");
        assert_eq!(receipt1, "t");
        let reqs = fake.requests();
        let reply1_req = reqs.last().expect("reply1 req");
        assert_eq!(reply1_req.url, "http://line.test/v2/bot/message/reply");
        assert_eq!(reply1_req.body_json().expect("json")["replyToken"], "t");

        // Replay of e returns 200 "ok", emits 0 new events, and does not
        // consume t2 or restore t.
        let replay_resp = client
            .post(&url)
            .header("x-line-signature", &sig)
            .body(body)
            .send()
            .await
            .expect("replay resp");
        assert_eq!(replay_resp.status(), StatusCode::OK);
        assert_eq!(replay_resp.text().await.expect("text"), "ok");
        assert!(
            tokio::time::timeout(Duration::from_millis(80), binding.adapter.next_event())
                .await
                .is_err(),
            "replay must not enqueue a new event"
        );

        // Sending again for already-consumed m must fall back to push,
        // leaving m2's token t2 untouched.
        let fallback_receipt = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "u".to_owned(),
                text: "after-replay".to_owned(),
                reply_to: Some("m".to_owned()),
            })
            .await
            .expect("push fallback ok");
        assert_eq!(fallback_receipt, "");
        let reqs = fake.requests();
        assert_eq!(
            reqs.last().expect("push req").url,
            "http://line.test/v2/bot/message/push"
        );

        // m2's reply token t2 is still intact.
        let receipt2 = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "u".to_owned(),
                text: "reply-two".to_owned(),
                reply_to: Some("m2".to_owned()),
            })
            .await
            .expect("reply 2 ok");
        assert_eq!(receipt2, "t2");
        let reqs = fake.requests();
        let reply2_req = reqs.last().expect("reply2 req");
        assert_eq!(reply2_req.url, "http://line.test/v2/bot/message/reply");
        assert_eq!(reply2_req.body_json().expect("json")["replyToken"], "t2");

        // Group and room sources keep distinct Kind::Group / Kind::Channel.
        let mixed = serde_json::to_vec(&json!({
            "events": [
                {
                    "type": "follow",
                    "webhookEventId": "ev-follow",
                    "source": {"type": "user", "userId": "u"}
                },
                {
                    "type": "message",
                    "webhookEventId": "ev-self",
                    "source": {"type": "user", "userId": BOT_USER_ID},
                    "message": {"type": "text", "id": "m-self", "text": "echo"}
                },
                {
                    "type": "message",
                    "webhookEventId": "ev-group",
                    "source": {"type": "group", "groupId": "G1", "userId": "u"},
                    "message": {"type": "text", "id": "mg", "text": "grp"}
                },
                {
                    "type": "message",
                    "webhookEventId": "ev-room",
                    "source": {"type": "room", "roomId": "R1", "userId": "u"},
                    "message": {"type": "text", "id": "mr", "text": "rm"}
                }
            ]
        }))
        .expect("serialize mixed");
        let adapter = binding.adapter.clone();
        let consumer_mixed = tokio::spawn(async move {
            let e_group = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("group event")
                .expect("group some");
            adapter.settled(&e_group.event_id, true).await;
            let e_room = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("room event")
                .expect("room some");
            adapter.settled(&e_room.event_id, true).await;
            (e_group, e_room)
        });
        let mixed_resp = client
            .post(&url)
            .header("x-line-signature", sign_line(&mixed))
            .body(mixed)
            .send()
            .await
            .expect("mixed resp");
        assert_eq!(mixed_resp.status(), StatusCode::OK);
        let (e_group, e_room) = consumer_mixed.await.expect("mixed join");
        assert_eq!(e_group.route.kind, Kind::Group);
        assert_eq!(e_group.msg.chat_id, "G1");
        assert_eq!(e_room.route.kind, Kind::Channel);
        assert_eq!(e_room.msg.chat_id, "R1");

        server.abort();

        // Start fails when /v2/bot/info reports a different userId.
        let bad_info_fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({ "userId": "Uother" }),
        )]));
        let bad_binding = build_with_transport(
            &Boot {
                profile: &prof,
                config: &cfg,
                secrets: &secrets,
            },
            bad_info_fake,
        )
        .expect("factory ok")
        .expect("binding present");
        let err = bad_binding
            .adapter
            .start()
            .await
            .expect_err("mismatch must fail");
        assert!(matches!(err, AdapterError::Platform { .. }));
    }
}
