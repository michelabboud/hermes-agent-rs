//! Mattermost platform factory: builds one profile's Mattermost
//! [`Binding`] over its REST v4 API and WebSocket event stream.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.mattermost`)
//! and its isolated secrets are read — never the process environment
//! or another profile.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the
//! platform. Absent `enabled` turns the platform on when both `url`
//! (`MATTERMOST_URL`) and `token` (`MATTERMOST_TOKEN`) are present.
//! Partial configuration or `enabled: true` without both returns a
//! fixed static diagnostic.
//!
//! **Transport.** The server URL is validated with
//! [`trusted_stream_url`] (`https://` anywhere, or `http://` on a
//! literal loopback IP; no credentials or fragment). A single
//! [`WorkerAdapter`] authenticates `GET /api/v4/users/me` and streams
//! `GET /api/v4/websocket` on the same `Arc<MattermostAdapter>` used
//! for outbound `POST /api/v4/posts` replies.
//!
//! **Options.** `MATTERMOST_REPLY_MODE` over `extra.reply_mode`
//! (default `off`; accepts `off` or `thread`),
//! `MATTERMOST_REQUIRE_MENTION` over `extra.require_mention`
//! (default `true`), `MATTERMOST_ALLOWED_CHANNELS` over
//! `extra.allowed_channels`, `MATTERMOST_FREE_RESPONSE_CHANNELS` over
//! `extra.free_response_channels`, and `MATTERMOST_ALLOWED_USERS` over
//! `extra.allowed_users`.
//!
//! **Account.** The validated server base URL (the bot's user id and
//! username are discovered asynchronously when the worker calls
//! `GET /api/v4/users/me`).

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::mattermost::{
    MattermostAdapter, MattermostConfig, MattermostPollOptions, MattermostReplyMode, PLATFORM,
};
use hermes_platforms::transport::lines::trusted_stream_url;
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "mattermost: profile name is invalid";
/// Enabled (or partially configured) without both server URL and bot token.
pub const ERR_NOT_CONFIGURED: &str =
    "mattermost: configure url (or MATTERMOST_URL) and token (or MATTERMOST_TOKEN)";
/// The configured server URL is refused by the stream URL policy.
pub const ERR_URL: &str = "mattermost: server URL is refused (use https, or http on a literal \
     loopback IP; no credentials or fragment)";
/// `reply_mode` / `MATTERMOST_REPLY_MODE` is neither `off` nor `thread`.
pub const ERR_REPLY_MODE: &str =
    "mattermost: MATTERMOST_REPLY_MODE or extra.reply_mode must be off or thread";
/// `require_mention` / `MATTERMOST_REQUIRE_MENTION` is not a recognised boolean.
pub const ERR_MENTION: &str =
    "mattermost: MATTERMOST_REQUIRE_MENTION or extra.require_mention must be true or false";

/// The registered [`super::Factory`]: build the Mattermost adapter and
/// its single WebSocket worker.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let url = setting(boot, PLATFORM, "url", "MATTERMOST_URL");
    let token = setting(boot, PLATFORM, "token", "MATTERMOST_TOKEN");

    let has_url = url.is_some();
    let has_token = token.is_some();
    if !(has_url && has_token) {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if has_url || has_token => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let url = url.ok_or(ERR_NOT_CONFIGURED)?;
    let token = token.ok_or(ERR_NOT_CONFIGURED)?;
    let parsed_url = trusted_stream_url(&url).map_err(|_| ERR_URL)?;
    let base_url = parsed_url.as_str().trim_end_matches('/').to_owned();

    let reply_mode = reply_mode(boot, extra)?;
    let require_mention = require_mention(boot, extra)?;
    let allowed_channels = allowlist(
        boot,
        extra,
        "allowed_channels",
        "MATTERMOST_ALLOWED_CHANNELS",
    );
    let free_response_channels = allowlist(
        boot,
        extra,
        "free_response_channels",
        "MATTERMOST_FREE_RESPONSE_CHANNELS",
    );
    let allowed_users = allowlist(boot, extra, "allowed_users", "MATTERMOST_ALLOWED_USERS");
    let has_allowlist =
        !allowed_users.is_empty() || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = MattermostConfig {
        base_url: Some(base_url.clone()),
        token: Some(token),
        thread_mode: reply_mode == MattermostReplyMode::Thread,
    };
    let options = MattermostPollOptions {
        reply_mode,
        require_mention,
        allowed_channels,
        free_response_channels,
        allowed_users: allowed_users.clone(),
    };
    let inner = Arc::new(MattermostAdapter::new(transport()?, config).with_options(options));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_ws_loop().await })
    }));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: base_url,
        webhook: None,
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users: false,
        },
        home: None,
        require_mention,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::Off,
    }))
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

fn reply_mode(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<MattermostReplyMode, &'static str> {
    let raw = secret_text(boot, "MATTERMOST_REPLY_MODE").or_else(|| {
        extra
            .and_then(|extra| extra.get("reply_mode"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    });
    match raw {
        None => {
            if let Some(val) = extra.and_then(|extra| extra.get("reply_mode"))
                && !val.is_null()
                && !matches!(val, Value::String(s) if s.trim().is_empty())
            {
                return Err(ERR_REPLY_MODE);
            }
            Ok(MattermostReplyMode::Off)
        }
        Some(value) => match value.to_ascii_lowercase().as_str() {
            "off" => Ok(MattermostReplyMode::Off),
            "thread" => Ok(MattermostReplyMode::Thread),
            _ => Err(ERR_REPLY_MODE),
        },
    }
}

fn require_mention(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, "MATTERMOST_REQUIRE_MENTION") {
        return parse_flag(&raw).ok_or(ERR_MENTION);
    }
    match extra.and_then(|extra| extra.get("require_mention")) {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_MENTION),
        Some(_) => Err(ERR_MENTION),
    }
}

fn allowlist(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> HashSet<String> {
    match secret_text(boot, env) {
        Some(text) => parse_allowlist(&text),
        None => match extra.and_then(|extra| extra.get(key)) {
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
        },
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
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use axum::extract::State;
    use axum::extract::ws::{Message as AxMessage, WebSocket, WebSocketUpgrade};
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use futures::StreamExt;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, OutboundMessage};
    use serde_json::{Value, json};

    use super::build;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    fn test_token() -> String {
        ["mm", "loopback", "key"].join("-")
    }

    #[derive(Clone)]
    struct FakeMattermost {
        expected_auth: String,
        expected_token: String,
        challenge_seen: Arc<Mutex<Option<Value>>>,
        posted: Arc<Mutex<Vec<Value>>>,
    }

    async fn users_me(
        State(state): State<FakeMattermost>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth != state.expected_auth {
            return (StatusCode::UNAUTHORIZED, Json(json!({"id": "error"})));
        }
        (
            StatusCode::OK,
            Json(json!({
                "id": "bot-42",
                "username": "hermesbot"
            })),
        )
    }

    async fn ws_handler(
        State(state): State<FakeMattermost>,
        ws: WebSocketUpgrade,
    ) -> impl IntoResponse {
        ws.on_upgrade(move |socket| drive_ws(state, socket))
    }

    async fn drive_ws(state: FakeMattermost, mut socket: WebSocket) {
        // Wait for authentication_challenge.
        let Some(Ok(AxMessage::Text(raw))) = socket.next().await else {
            return;
        };
        let Ok(challenge) = serde_json::from_str::<Value>(raw.as_str()) else {
            return;
        };
        *state.challenge_seen.lock().expect("lock") = Some(challenge.clone());
        if challenge["action"] != "authentication_challenge"
            || challenge["data"]["token"].as_str() != Some(state.expected_token.as_str())
        {
            let _ = socket
                .send(AxMessage::Text(
                    json!({"status": "FAIL", "seq_reply": 1}).to_string().into(),
                ))
                .await;
            return;
        }

        // Send a post BEFORE auth completes; client must ignore it.
        let pre_auth = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({
                    "id": "pre-auth",
                    "user_id": "u-1",
                    "channel_id": "ch-1",
                    "message": "@hermesbot too early"
                }).to_string()
            }
        });
        let _ = socket
            .send(AxMessage::Text(pre_auth.to_string().into()))
            .await;

        // Reply OK and hello.
        let _ = socket
            .send(AxMessage::Text(
                json!({"status": "OK", "seq_reply": 1}).to_string().into(),
            ))
            .await;
        let _ = socket
            .send(AxMessage::Text(
                json!({"event": "hello", "data": {}}).to_string().into(),
            ))
            .await;

        // Own post (filtered by bot user_id).
        let own = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({
                    "id": "own-1",
                    "user_id": "bot-42",
                    "channel_id": "ch-1",
                    "message": "@hermesbot my own reply"
                }).to_string()
            }
        });
        let _ = socket.send(AxMessage::Text(own.to_string().into())).await;

        // System post (filtered by non-empty type).
        let system = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({
                    "id": "sys-1",
                    "user_id": "u-1",
                    "channel_id": "ch-1",
                    "type": "system_join_channel",
                    "message": "@hermesbot joined"
                }).to_string()
            }
        });
        let _ = socket
            .send(AxMessage::Text(system.to_string().into()))
            .await;

        // Mentioned threaded post (must be the only event queued).
        let wanted = json!({
            "event": "posted",
            "data": {
                "channel_type": "O",
                "post": json!({
                    "id": "p",
                    "root_id": "r",
                    "user_id": "u-1",
                    "channel_id": "ch-1",
                    "message": "@hermesbot status?"
                }).to_string()
            }
        });
        let _ = socket
            .send(AxMessage::Text(wanted.to_string().into()))
            .await;

        // Keep socket open until client shuts down.
        while let Some(Ok(frame)) = socket.next().await {
            if matches!(frame, AxMessage::Close(_)) {
                break;
            }
        }
    }

    async fn create_post(
        State(state): State<FakeMattermost>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> impl IntoResponse {
        let auth = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if auth != state.expected_auth {
            return (StatusCode::UNAUTHORIZED, Json(json!({"id": "error"})));
        }
        state.posted.lock().expect("lock").push(body);
        (StatusCode::CREATED, Json(json!({"id": "reply-1"})))
    }

    fn profile(name: &str, home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    #[tokio::test]
    async fn mattermost_ws_challenge_and_thread_reply() {
        let token = test_token();
        let expected_auth = ["Bearer", token.as_str()].join(" ");
        let state = FakeMattermost {
            expected_auth,
            expected_token: token.clone(),
            challenge_seen: Arc::new(Mutex::new(None)),
            posted: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/api/v4/users/me", get(users_me))
            .route("/api/v4/websocket", get(ws_handler))
            .route("/api/v4/posts", post(create_post))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let base_url = format!("http://{addr}");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let home = tempfile::tempdir().expect("profile home");
        let config = json!({
            "platforms": {
                "mattermost": {
                    "extra": {
                        "url": base_url,
                        "token": token,
                    }
                }
            }
        });
        let info = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let boot = Boot {
            profile: &info,
            config: &config,
            secrets: &secrets,
        };
        let binding = build(&boot)
            .expect("factory ok")
            .expect("mattermost binding enabled");
        assert!(binding.webhook.is_none());
        assert_eq!(binding.account, base_url);
        assert_eq!(binding.adapter.platform(), "mattermost");

        binding.adapter.start().await.expect("start ok");
        let event = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("event before timeout")
            .expect("one event");

        assert_eq!(event.event_id, "p");
        assert_eq!(event.route.chat, "ch-1");
        assert_eq!(event.route.kind, Kind::Thread);
        assert_eq!(event.route.thread.as_deref(), Some("r"));
        assert_eq!(event.msg.text, "status?");
        assert!(event.addressed);
        assert!(!event.bot);

        // Verify authentication_challenge was sent properly.
        let challenge = state
            .challenge_seen
            .lock()
            .expect("lock")
            .clone()
            .expect("challenge sent");
        assert_eq!(challenge["seq"], 1);
        assert_eq!(challenge["action"], "authentication_challenge");

        // Reply via send_to passing reply_to="p" to confirm root_id comes from route.thread ("r").
        let receipt = binding
            .adapter
            .send_to(
                &event.route,
                &OutboundMessage {
                    chat_id: "ignored-chat".to_owned(),
                    text: "all good".to_owned(),
                    reply_to: Some("p".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        assert_eq!(receipt, "reply-1");

        binding.adapter.shutdown().await;
        server.abort();

        let posted = state.posted.lock().expect("lock").clone();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0]["channel_id"], "ch-1");
        assert_eq!(posted[0]["root_id"], "r");
        assert_eq!(posted[0]["message"], "all good");
        assert_eq!(posted[0]["props"]["disable_mentions"], true);
    }
}
