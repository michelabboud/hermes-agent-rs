//! ntfy platform factory: builds one profile's ntfy [`Binding`]
//! from its [`Boot`] inputs.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.ntfy`,
//! "p" below) and its isolated secrets are read — never the process
//! environment or another profile.
//!
//! **Precedence (config-first, as in `whatsapp.rs`).**
//! `p.extra.server` over `NTFY_SERVER_URL` (default
//! `https://ntfy.sh`), `p.extra.topic` over `NTFY_TOPIC`,
//! `p.extra.publish_topic` over `NTFY_PUBLISH_TOPIC` (defaulting to
//! `topic`), `p.extra.token` over `NTFY_TOKEN`,
//! `p.extra.markdown` over `NTFY_MARKDOWN` (default `false`),
//! `p.extra.private_topic` over `NTFY_PRIVATE_TOPIC` (default
//! `false`), and `p.extra.allowed_users` over `NTFY_ALLOWED_USERS`
//! (topic names, not people).
//!
//! **Enablement and remote safety.** An explicit `p.enabled: false`
//! wins. A non-loopback server requires both a token and
//! `private_topic: true` (the operator's assertion that publish and
//! subscribe are access-controlled server-side). Server URLs must
//! pass [`trusted_stream_url`]. The account id is the configured
//! origin (plus base path, if any) and subscription topic.

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::ntfy::{DEFAULT_SERVER, NtfyAdapter, NtfyConfig, PLATFORM, is_valid_topic};
use hermes_platforms::transport::lines::trusted_stream_url;
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "ntfy: profile name is invalid";
/// Enabled (or partially configured) without a subscription topic.
pub const ERR_NOT_CONFIGURED: &str = "ntfy: configure topic (extra.topic or NTFY_TOPIC)";
/// The configured server URL is refused by `trusted_stream_url`.
pub const ERR_SERVER_URL: &str = "ntfy: server url is refused (use https, or http on a \
     literal loopback host; no credentials or fragment)";
/// The subscription topic is not a safe single path segment.
pub const ERR_TOPIC: &str = "ntfy: topic is invalid";
/// The publish topic is not a safe single path segment.
pub const ERR_PUBLISH_TOPIC: &str = "ntfy: publish_topic is invalid";
/// Non-loopback servers require a configured auth token.
pub const ERR_REMOTE_TOKEN: &str = "ntfy: token is required for non-loopback servers";
/// Non-loopback servers require explicit `private_topic: true`.
pub const ERR_PRIVATE_TOPIC: &str = "ntfy: private_topic must be true for non-loopback servers";
/// A boolean setting is not a recognised flag.
pub const ERR_FLAG: &str = "ntfy: boolean setting must be true or false";

/// The registered [`super::Factory`]: build the ntfy client and its
/// single JSON-stream worker. No network happens here.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let server_raw = cfg_first_text(boot, extra, "server", "NTFY_SERVER_URL");
    let topic_raw = cfg_first_text(boot, extra, "topic", "NTFY_TOPIC");
    let publish_topic_raw = cfg_first_text(boot, extra, "publish_topic", "NTFY_PUBLISH_TOPIC");
    let token = cfg_first_text(boot, extra, "token", "NTFY_TOKEN");
    let markdown = cfg_first_flag(boot, extra, "markdown", "NTFY_MARKDOWN")?.unwrap_or(false);
    let private_topic =
        cfg_first_flag(boot, extra, "private_topic", "NTFY_PRIVATE_TOPIC")?.unwrap_or(false);

    let Some(topic) = topic_raw else {
        let partial = server_raw.is_some() || publish_topic_raw.is_some() || token.is_some();
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if partial => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    };
    if !is_valid_topic(&topic) {
        return Err(ERR_TOPIC);
    }

    let publish_topic = publish_topic_raw.unwrap_or_else(|| topic.clone());
    if !is_valid_topic(&publish_topic) {
        return Err(ERR_PUBLISH_TOPIC);
    }

    let server = server_raw.unwrap_or_else(|| DEFAULT_SERVER.to_owned());
    let url = trusted_stream_url(&server).map_err(|_| ERR_SERVER_URL)?;
    if !is_loopback_url(&url) {
        if token.is_none() {
            return Err(ERR_REMOTE_TOKEN);
        }
        if !private_topic {
            return Err(ERR_PRIVATE_TOPIC);
        }
    }

    let allowed_users = allowlist(boot, extra, "allowed_users", "NTFY_ALLOWED_USERS");
    let has_allowlist =
        !allowed_users.is_empty() || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let account = format!(
        "{}{}/{}",
        url.origin().ascii_serialization(),
        url.path().trim_end_matches('/'),
        topic
    );

    let config = NtfyConfig {
        server: Some(server),
        topic: Some(topic),
        publish_topic: Some(publish_topic),
        // Explicit Some("") keeps profile isolation: NtfyConfig never
        // falls back to std::env::var for a loopback profile without a token.
        token: Some(token.unwrap_or_default()),
        markdown,
    };

    let inner = Arc::new(NtfyAdapter::new(transport()?, config));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_stream_loop().await })
    }));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: None,
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users: false,
        },
        home: None,
        require_mention: false,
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

fn cfg_first_text(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> Option<String> {
    cfg_text(extra, key).or_else(|| secret_text(boot, env))
}

fn cfg_first_flag(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> Result<Option<bool>, &'static str> {
    if let Some(value) = extra
        .and_then(|map| map.get(key))
        .filter(|value| !value.is_null())
    {
        return match value {
            Value::Bool(on) => Ok(Some(*on)),
            Value::String(raw) => parse_flag(raw).map(Some).ok_or(ERR_FLAG),
            _ => Err(ERR_FLAG),
        };
    }
    match secret_text(boot, env) {
        Some(raw) => parse_flag(&raw).map(Some).ok_or(ERR_FLAG),
        None => Ok(None),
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
        _ => secret_text(boot, env)
            .map(|text| parse_allowlist(&text))
            .unwrap_or_default(),
    }
}

fn is_loopback_url(url: &reqwest::Url) -> bool {
    url.host_str().is_some_and(|host| {
        host.trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
    })
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use axum::Router;
    use axum::body::{Body, Bytes};
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode, Uri};
    use axum::response::Response;
    use axum::routing::{get, post};
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, OutboundMessage};
    use tokio::sync::mpsc;

    use super::{ERR_PRIVATE_TOPIC, ERR_REMOTE_TOKEN, build};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{Boot, ReplyMode};

    #[derive(Clone, Debug)]
    struct StreamHit {
        path_and_query: String,
        authorization: String,
    }

    #[derive(Clone, Debug)]
    struct PublishHit {
        authorization: String,
        x_tags: String,
        body: String,
    }

    struct FixtureState {
        lines: Vec<String>,
        stream_hits: Mutex<Vec<StreamHit>>,
        publish_hits: Mutex<Vec<PublishHit>>,
        open_streams: Mutex<Vec<mpsc::Sender<Result<Bytes, Infallible>>>>,
    }

    fn header_str(headers: &HeaderMap, name: &str) -> String {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned()
    }

    async fn stream_handler(
        State(state): State<Arc<FixtureState>>,
        headers: HeaderMap,
        uri: Uri,
    ) -> Response {
        state.stream_hits.lock().expect("lock").push(StreamHit {
            path_and_query: uri
                .path_and_query()
                .map(|pq| pq.as_str().to_owned())
                .unwrap_or_default(),
            authorization: header_str(&headers, "authorization"),
        });
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(32);
        for line in &state.lines {
            let _ = tx.send(Ok(Bytes::from(line.clone()))).await;
        }
        // Keep sender alive so the client stays on the open stream
        // instead of reconnecting mid-test.
        state.open_streams.lock().expect("lock").push(tx);
        let body = Body::from_stream(futures::stream::unfold(rx, |mut rx| async {
            rx.recv().await.map(|item| (item, rx))
        }));
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/x-ndjson")
            .body(body)
            .expect("stream response")
    }

    async fn publish_handler(
        State(state): State<Arc<FixtureState>>,
        headers: HeaderMap,
        body: Bytes,
    ) -> (StatusCode, String) {
        state.publish_hits.lock().expect("lock").push(PublishHit {
            authorization: header_str(&headers, "authorization"),
            x_tags: header_str(&headers, "x-tags"),
            body: String::from_utf8_lossy(&body).into_owned(),
        });
        (StatusCode::OK, r#"{"id":"pub-1","topic":"out"}"#.to_owned())
    }

    async fn serve_fixture(
        lines: Vec<String>,
    ) -> (u16, Arc<FixtureState>, tokio::task::JoinHandle<()>) {
        let state = Arc::new(FixtureState {
            lines,
            stream_hits: Mutex::new(Vec::new()),
            publish_hits: Mutex::new(Vec::new()),
            open_streams: Mutex::new(Vec::new()),
        });
        let app = Router::new()
            .route("/in/json", get(stream_handler))
            .route("/out", post(publish_handler))
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, state, server)
    }

    fn profile(home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn boot<'a>(
        profile: &'a ProfileInfo,
        config: &'a serde_json::Value,
        secrets: &'a ProfileSecrets,
    ) -> Boot<'a> {
        Boot {
            profile,
            config,
            secrets,
        }
    }

    fn test_token() -> String {
        ["ntfy", "fixture", "key"].join("_")
    }

    fn expected_bearer(token: &str) -> String {
        ["Bearer", token].join(" ")
    }

    #[tokio::test]
    async fn ntfy_https_stream_and_publish() {
        let token = test_token();
        let expected_auth = expected_bearer(&token);
        let lines = vec![
            "{\"event\":\"open\",\"topic\":\"in\"}\n".to_owned(),
            "{\"event\":\"keepalive\",\"topic\":\"in\"}\n".to_owned(),
            "{\"event\":\"message\",\"id\":\"echo\",\"topic\":\"in\",\"message\":\"mine\",\"tags\":[\"hermes-agent\"],\"time\":99}\n".to_owned(),
            "{\"event\":\"message\",\"id\":\"wrong\",\"topic\":\"other\",\"message\":\"spoof\",\"time\":99}\n".to_owned(),
            "not-json\n".to_owned(),
            "\n".to_owned(),
            "{\"event\":\"message\",\"id\":\"n\",\"topic\":\"in\",\"message\":\"hi\",\"time\":100}\n".to_owned(),
        ];
        let (port, state, server) = serve_fixture(lines).await;
        let home = tempfile::tempdir().expect("home");
        let config = serde_json::json!({
            "platforms": {
                "ntfy": {
                    "extra": {
                        "server": format!("http://127.0.0.1:{port}"),
                        "topic": "in",
                        "publish_topic": "out",
                        "token": token,
                        "allowed_users": ["in"]
                    }
                }
            }
        });
        let info = profile(home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&boot(&info, &config, &secrets))
            .expect("factory ok")
            .expect("ntfy enabled");
        assert_eq!(binding.account, format!("http://127.0.0.1:{port}/in"));
        assert!(binding.webhook.is_none());
        assert_eq!(binding.reply, ReplyMode::Off);
        assert!(binding.admission.allowed_users.contains("in"));

        binding.adapter.start().await.expect("start");
        let event = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("event in time")
            .expect("one event");
        assert_eq!(event.event_id, "n");
        assert_eq!(event.route.chat, "in");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.msg.user_id, "in");
        assert_eq!(event.msg.text, "hi");
        assert_eq!(event.msg.timestamp, 100.0);

        let receipt = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: event.route.chat.clone(),
                text: "pong".to_owned(),
                reply_to: None,
            })
            .await
            .expect("publish ok");
        assert_eq!(receipt, "pub-1");

        // No second event (keepalive, echo, wrong-topic, malformed all skipped).
        assert!(
            tokio::time::timeout(Duration::from_millis(200), binding.adapter.next_event())
                .await
                .is_err(),
            "expected exactly one event"
        );
        binding.adapter.shutdown().await;

        let streams = state.stream_hits.lock().expect("lock").clone();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].path_and_query, "/in/json?poll=false");
        assert_eq!(streams[0].authorization, expected_auth);

        let publishes = state.publish_hits.lock().expect("lock").clone();
        assert_eq!(publishes.len(), 1);
        assert_eq!(publishes[0].authorization, expected_auth);
        assert_eq!(publishes[0].x_tags, "hermes-agent");
        assert_eq!(publishes[0].body, "pong");

        server.abort();
    }

    #[tokio::test]
    async fn ntfy_public_publisher_not_an_identity() {
        let token = test_token();
        let home = tempfile::tempdir().expect("home");
        let info = profile(home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // Remote server without private_topic: true must be refused.
        let no_private = serde_json::json!({
            "platforms": {
                "ntfy": {
                    "extra": {
                        "server": "https://ntfy.sh",
                        "topic": "in",
                        "token": token
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&info, &no_private, &secrets)).err(),
            Some(ERR_PRIVATE_TOPIC)
        );

        // Remote server with private_topic: true but no token must be refused.
        let no_token = serde_json::json!({
            "platforms": {
                "ntfy": {
                    "extra": {
                        "server": "https://ntfy.sh",
                        "topic": "in",
                        "private_topic": true
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&info, &no_token, &secrets)).err(),
            Some(ERR_REMOTE_TOKEN)
        );

        // Remote server with both token and private_topic: true succeeds.
        let ok_remote = serde_json::json!({
            "platforms": {
                "ntfy": {
                    "extra": {
                        "server": "https://ntfy.sh",
                        "topic": "in",
                        "token": token,
                        "private_topic": true
                    }
                }
            }
        });
        let remote_binding = build(&boot(&info, &ok_remote, &secrets))
            .expect("remote ok")
            .expect("enabled");
        assert_eq!(remote_binding.account, "https://ntfy.sh/in");

        // Publisher-controlled fields never become identity or chat.
        let spoofed = serde_json::json!({
            "event": "message",
            "id": "n2",
            "topic": "in",
            "message": "hello",
            "time": 100,
            "title": "admin",
            "sender": "root",
            "click": "https://evil.example",
            "actions": [{"action": "http", "url": "https://evil.example"}]
        });
        let (port, _state, server) = serve_fixture(vec![format!("{spoofed}\n")]).await;
        let local_cfg = serde_json::json!({
            "platforms": {
                "ntfy": {
                    "extra": {
                        "server": format!("http://127.0.0.1:{port}"),
                        "topic": "in"
                    }
                }
            }
        });
        let binding = build(&boot(&info, &local_cfg, &secrets))
            .expect("loopback ok")
            .expect("enabled");
        binding.adapter.start().await.expect("start");
        let event = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("event in time")
            .expect("one event");
        binding.adapter.shutdown().await;

        assert_eq!(event.event_id, "n2");
        assert_eq!(event.route.chat, "in");
        assert_eq!(event.msg.chat_id, "in");
        assert_eq!(event.msg.user_id, "in");
        assert_eq!(event.msg.text, "hello");
        server.abort();
    }
}
