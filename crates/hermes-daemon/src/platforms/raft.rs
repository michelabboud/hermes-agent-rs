//! Raft wake bridge platform factory (authenticated wake/activity HTTP routes).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.raft`) and its
//! isolated secrets are read — never the process environment or another
//! profile.
//!
//! **Required keys.** `bridge_token` / `RAFT_BRIDGE_TOKEN`.
//! Optional:
//! - `runtime_session` / `RAFT_RUNTIME_SESSION` (defaults to `"default"`).
//! - `max_body_bytes` / `RAFT_MAX_BODY_BYTES` (defaults to `16_384`,
//!   validated in `1..=1_048_576`).
//! - `profile` / `RAFT_PROFILE` (used as the binding account id; falls back
//!   to `boot.profile.name` when unset).
//!
//! **Admission.** Only the fixed bridge principal `"raft-bridge"` is placed
//! in `allowed_users`.
//!
//! **Routes.** Mounted under `/webhooks/raft/{profile}` behind
//! [`guard_routes`] with the configured `max_body_bytes` cap:
//! - `POST {base}`: constant-time `X-Raft-Bridge-Token` check before JSON
//!   parsing; validates content-free wake hints and waits for acknowledged
//!   [`WebhookIntake`] settlement before replying `202`.
//! - `POST {base}/activity`: same auth; validates `raft-activity.v1` JSON
//!   without ever logging the submitted body; replies `202`.
//! - `GET {base}/activity/drain`: same auth; clamps `max` to `1..=500`
//!   (default `200`) and returns `raft-activity-drain.v1`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::PlatformAdmission;
use hermes_platforms::common::constant_time_eq;
use hermes_platforms::raft::{
    BRIDGE_TOKEN_HEADER, BRIDGE_USER_ID, DEFAULT_ACTIVITY_DRAIN_MAX, DEFAULT_ACTIVITY_QUEUE_CAP,
    DEFAULT_MAX_BODY_BYTES, DEFAULT_RUNTIME_SESSION, MAX_ALLOWED_BODY_BYTES, PLATFORM, RaftAdapter,
    RaftConfig, RaftWakeError,
};
use serde_json::{Map, Value, json};

use super::other::{enabled, guard_routes, hook_path, setting};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "raft: profile name is invalid";
/// Enabled (or partially configured) without `bridge_token` / `RAFT_BRIDGE_TOKEN`.
pub const ERR_NOT_CONFIGURED: &str = "raft: configure bridge_token or RAFT_BRIDGE_TOKEN";
/// `max_body_bytes` / `RAFT_MAX_BODY_BYTES` is invalid or outside `1..=1_048_576`.
pub const ERR_MAX_BODY_BYTES: &str =
    "raft: max_body_bytes must be an integer between 1 and 1048576";

#[derive(Clone)]
struct HookState {
    adapter: Arc<RaftAdapter>,
    bridge_token: String,
    runtime_session: String,
}

/// The registered [`super::Factory`]: build the Raft wake adapter and its
/// authenticated wake/activity/drain router on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let bridge_token = setting(boot, PLATFORM, "bridge_token", "RAFT_BRIDGE_TOKEN");
    let runtime_session_raw = setting(boot, PLATFORM, "runtime_session", "RAFT_RUNTIME_SESSION");
    let max_body_bytes_raw = max_body_bytes(boot, extra)?;

    let Some(bridge_token) = bridge_token else {
        let partial = runtime_session_raw.is_some() || max_body_bytes_raw.is_some();
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if partial => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    };

    let runtime_session = runtime_session_raw.unwrap_or_else(|| DEFAULT_RUNTIME_SESSION.to_owned());
    let max_body_bytes = max_body_bytes_raw.unwrap_or(DEFAULT_MAX_BODY_BYTES);
    let account = setting(boot, PLATFORM, "profile", "RAFT_PROFILE")
        .unwrap_or_else(|| boot.profile.name.clone());

    let mut allowed_users = HashSet::new();
    allowed_users.insert(BRIDGE_USER_ID.to_owned());
    let dm = dm_rule(boot.config, PLATFORM, true)?;

    let config = RaftConfig {
        runtime_session: Some(runtime_session.clone()),
        bridge_token: Some(bridge_token.clone()),
    };
    let adapter = Arc::new(RaftAdapter::new(config));
    let state = HookState {
        adapter: Arc::clone(&adapter),
        bridge_token,
        runtime_session,
    };

    let base = hook_path(boot, PLATFORM)?;
    let activity_path = format!("{base}/activity");
    let drain_path = format!("{base}/activity/drain");
    let router = Router::new()
        .route(&base, post(handle_wake))
        .route(&activity_path, post(handle_activity))
        .route(&drain_path, get(handle_activity_drain))
        .with_state(state);
    let webhook =
        guard_routes(router, max_body_bytes).layer(middleware::map_response(map_payload_too_large));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users: false,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

async fn handle_wake(State(state): State<HookState>, headers: HeaderMap, body: Bytes) -> Response {
    if !authorized(&headers, &state.bridge_token) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.adapter.submit_wake_body(&body).await {
        Ok(_) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "ok": true,
                "runtimeSession": state.runtime_session,
            })),
        )
            .into_response(),
        Err(
            err @ (RaftWakeError::InvalidJson
            | RaftWakeError::InvalidPayload
            | RaftWakeError::ContentNotAllowed),
        ) => json_error(StatusCode::BAD_REQUEST, err.code()),
        Err(RaftWakeError::NotReady(_)) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false,
                "error": "not_ready",
                "runtimeSession": state.runtime_session,
            })),
        )
            .into_response(),
    }
}

async fn handle_activity(
    State(state): State<HookState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !authorized(&headers, &state.bridge_token) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    match state.adapter.submit_activity_body(&body) {
        Ok(()) => (StatusCode::ACCEPTED, Json(json!({ "ok": true }))).into_response(),
        Err(err) => json_error(StatusCode::BAD_REQUEST, err.message()),
    }
}

async fn handle_activity_drain(
    State(state): State<HookState>,
    headers: HeaderMap,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    if !authorized(&headers, &state.bridge_token) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    let max_events = match params
        .get("max")
        .and_then(|raw| raw.trim().parse::<i64>().ok())
    {
        Some(n) if n < 1 => 1,
        Some(n) if n > DEFAULT_ACTIVITY_QUEUE_CAP as i64 => DEFAULT_ACTIVITY_QUEUE_CAP,
        Some(n) => n as usize,
        None => DEFAULT_ACTIVITY_DRAIN_MAX,
    };
    (
        StatusCode::OK,
        Json(state.adapter.drain_activity(max_events)),
    )
        .into_response()
}

async fn map_payload_too_large(response: Response) -> Response {
    if response.status() == StatusCode::PAYLOAD_TOO_LARGE {
        json_error(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large")
    } else {
        response
    }
}

fn json_error(status: StatusCode, error: &str) -> Response {
    (status, Json(json!({ "ok": false, "error": error }))).into_response()
}

fn authorized(headers: &HeaderMap, expected: &str) -> bool {
    let mut values = headers.get_all(BRIDGE_TOKEN_HEADER).iter();
    let Some(first) = values.next() else {
        return false;
    };
    if values.next().is_some() {
        return false;
    }
    let Ok(provided) = first.to_str() else {
        return false;
    };
    !expected.is_empty() && constant_time_eq(provided.trim(), expected)
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn max_body_bytes(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<Option<usize>, &'static str> {
    if let Some(raw) = boot
        .secrets
        .get("RAFT_MAX_BODY_BYTES")
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return parse_max_body_bytes_str(raw).map(Some);
    }
    match extra.and_then(|map| map.get("max_body_bytes")) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => {
            let val = num.as_u64().ok_or(ERR_MAX_BODY_BYTES)?;
            validate_max_body_bytes(val).map(Some)
        }
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                parse_max_body_bytes_str(trimmed).map(Some)
            }
        }
        Some(_) => Err(ERR_MAX_BODY_BYTES),
    }
}

fn parse_max_body_bytes_str(raw: &str) -> Result<usize, &'static str> {
    let val = raw.parse::<u64>().map_err(|_| ERR_MAX_BODY_BYTES)?;
    validate_max_body_bytes(val)
}

fn validate_max_body_bytes(val: u64) -> Result<usize, &'static str> {
    let size = usize::try_from(val).map_err(|_| ERR_MAX_BODY_BYTES)?;
    if (1..=MAX_ALLOWED_BODY_BYTES).contains(&size) {
        Ok(size)
    } else {
        Err(ERR_MAX_BODY_BYTES)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::Kind;
    use hermes_platforms::raft::{
        ACTIVITY_DRAIN_SCHEMA, ACTIVITY_EVENT_SCHEMA, DEFAULT_MAX_BODY_BYTES, WAKE_PROMPT,
    };
    use reqwest::StatusCode;
    use serde_json::{Value, json};

    use super::{ERR_MAX_BODY_BYTES, build};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const BRIDGE_TOKEN: &str = "raft-test-bridge-token";
    const HOOK_PATH: &str = "/webhooks/raft/default";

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
                "raft": {
                    "extra": {
                        "bridge_token": BRIDGE_TOKEN,
                        "runtime_session": "default"
                    }
                }
            }
        })
    }

    #[tokio::test]
    async fn raft_signed_wake_activity_and_drain() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("RAFT_PROFILE", "ops-raft")]),
            home.path(),
            None,
        );
        let binding = build(&Boot {
            profile: &prof,
            config: &cfg,
            secrets: &secrets,
        })
        .expect("factory ok")
        .expect("binding present");

        assert_eq!(binding.account, "ops-raft");
        assert_eq!(binding.adapter.platform(), "raft");
        assert_eq!(binding.admission.allowed_users.len(), 1);
        assert!(binding.admission.allowed_users.contains("raft-bridge"));
        assert!(!binding.admission.allow_all_users);

        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();
        let wake_url = format!("{base}{HOOK_PATH}");
        let activity_url = format!("{base}{HOOK_PATH}/activity");
        let drain_url = format!("{base}{HOOK_PATH}/activity/drain");

        // Missing token returns 401 unauthorized.
        let unauth = client
            .post(&wake_url)
            .body(r#"{"eventId":"wake-0"}"#)
            .send()
            .await
            .expect("unauth resp");
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            unauth.json::<Value>().await.expect("json"),
            json!({ "ok": false, "error": "unauthorized" })
        );

        // Mixed-case nested forbidden key (even null) returns 400 content_not_allowed.
        let forbidden = client
            .post(&wake_url)
            .header("X-Raft-Bridge-Token", BRIDGE_TOKEN)
            .body(r#"{"meta":[{"CoNtEnT":null}]}"#)
            .send()
            .await
            .expect("forbidden resp");
        assert_eq!(forbidden.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            forbidden.json::<Value>().await.expect("json"),
            json!({ "ok": false, "error": "content_not_allowed" })
        );

        // Oversized body returns 413 payload_too_large.
        let oversize = vec![b'x'; DEFAULT_MAX_BODY_BYTES + 1];
        let too_large = client
            .post(&wake_url)
            .header("X-Raft-Bridge-Token", BRIDGE_TOKEN)
            .body(oversize)
            .send()
            .await
            .expect("too large resp");
        assert_eq!(too_large.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(
            too_large.json::<Value>().await.expect("json"),
            json!({ "ok": false, "error": "payload_too_large" })
        );

        // Valid wake settles through WebhookIntake and returns 202 with runtimeSession.
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&event.event_id, true).await;
            event
        });
        let wake_resp = client
            .post(&wake_url)
            .header("X-Raft-Bridge-Token", BRIDGE_TOKEN)
            .body(r#"{"eventId":"wake-1"}"#)
            .send()
            .await
            .expect("wake resp");
        assert_eq!(wake_resp.status(), StatusCode::ACCEPTED);
        assert_eq!(
            wake_resp.json::<Value>().await.expect("json"),
            json!({ "ok": true, "runtimeSession": "default" })
        );
        let event = consumer.await.expect("consumer joins");
        assert_eq!(event.event_id, "wake-1");
        assert_eq!(event.msg.user_id, "raft-bridge");
        assert_eq!(event.msg.chat_id, "default");
        assert_eq!(event.msg.text, WAKE_PROMPT);
        assert_eq!(event.route.kind, Kind::Dm);

        // Valid activity POST returns 202 {"ok":true}.
        let activity = json!({
            "schema": ACTIVITY_EVENT_SCHEMA,
            "eventId": "act-1",
            "sessionId": "default",
            "hookEventName": "PostToolUse",
            "status": "ok",
            "occurredAt": "2026-12-26T12:00:00Z",
            "toolName": "terminal"
        });
        let act_resp = client
            .post(&activity_url)
            .header("X-Raft-Bridge-Token", BRIDGE_TOKEN)
            .json(&activity)
            .send()
            .await
            .expect("activity resp");
        assert_eq!(act_resp.status(), StatusCode::ACCEPTED);
        assert_eq!(
            act_resp.json::<Value>().await.expect("json"),
            json!({ "ok": true })
        );

        // Drain GET returns event once with dropped: 0.
        let drain_resp = client
            .get(format!("{drain_url}?max=200"))
            .header("X-Raft-Bridge-Token", BRIDGE_TOKEN)
            .send()
            .await
            .expect("drain resp");
        assert_eq!(drain_resp.status(), StatusCode::OK);
        let drained = drain_resp.json::<Value>().await.expect("drain json");
        assert_eq!(drained["schema"], json!(ACTIVITY_DRAIN_SCHEMA));
        assert_eq!(drained["dropped"], json!(0));
        assert_eq!(drained["events"], json!([activity]));

        // Second drain returns empty events and dropped: 0.
        let drain2_resp = client
            .get(&drain_url)
            .header("X-Raft-Bridge-Token", BRIDGE_TOKEN)
            .send()
            .await
            .expect("drain2 resp");
        assert_eq!(drain2_resp.status(), StatusCode::OK);
        assert_eq!(
            drain2_resp.json::<Value>().await.expect("drain2 json"),
            json!({
                "schema": ACTIVITY_DRAIN_SCHEMA,
                "events": [],
                "dropped": 0
            })
        );

        // Invalid max_body_bytes configuration is rejected.
        let bad_cfg = json!({
            "platforms": {
                "raft": {
                    "extra": {
                        "bridge_token": BRIDGE_TOKEN,
                        "max_body_bytes": 0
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
            Some(ERR_MAX_BODY_BYTES)
        );

        server.abort();
    }
}
