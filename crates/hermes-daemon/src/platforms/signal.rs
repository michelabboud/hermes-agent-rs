//! Signal platform factory: builds one profile's Signal [`Binding`]
//! over an operator-run `signal-cli` HTTP daemon.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.signal`)
//! and its isolated secrets are read — never the process environment
//! or another profile.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the
//! platform. Absent `enabled` turns the platform on when both
//! `http_url` (`SIGNAL_HTTP_URL`, alias `SIGNAL_SIDECAR_URL`) and
//! `account` (`SIGNAL_ACCOUNT`) are present. No URL means absent (no
//! loopback default). Partial configuration or `enabled: true` without
//! both returns a fixed static diagnostic.
//!
//! **Transport.** The sidecar URL is validated with
//! [`trusted_stream_url`] (`https://` anywhere, or `http://` on a
//! literal loopback IP; no credentials or fragment). A single
//! [`WorkerAdapter`] probes `GET /api/v1/check` and streams
//! `GET /api/v1/events?account=…` via `transport::lines` on the same
//! `Arc<SignalAdapter>` used for outbound JSON-RPC sends.
//!
//! **Grants.** `SIGNAL_ALLOWED_USERS` over `extra.allowed_users`,
//! `SIGNAL_GROUP_ALLOWED_USERS` over `extra.group_allow_from` (groups
//! disabled when empty), `SIGNAL_REQUIRE_MENTION` over
//! `extra.require_mention` (default `false`), and `extra.ignore_stories`
//! (default `true`).

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::signal::{PLATFORM, SignalAdapter, SignalConfig};
use hermes_platforms::transport::lines::trusted_stream_url;
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "signal: profile name is invalid";
/// Enabled (or partially configured) without both sidecar URL and account.
pub const ERR_NOT_CONFIGURED: &str =
    "signal: configure http_url (or SIGNAL_HTTP_URL / SIGNAL_SIDECAR_URL) and account";
/// The configured sidecar URL is refused by the stream URL policy.
pub const ERR_URL: &str = "signal: sidecar URL is refused (use https, or http on a literal \
     loopback IP; no credentials or fragment)";
/// `require_mention` / `SIGNAL_REQUIRE_MENTION` is not a recognised boolean.
pub const ERR_MENTION: &str =
    "signal: SIGNAL_REQUIRE_MENTION or extra.require_mention must be true or false";
/// `ignore_stories` is not a recognised boolean.
pub const ERR_IGNORE_STORIES: &str = "signal: extra.ignore_stories must be true or false";

/// The registered [`super::Factory`]: build the signal-cli adapter and
/// its single SSE listener worker.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let http_url = secret_text(boot, "SIGNAL_HTTP_URL")
        .or_else(|| secret_text(boot, "SIGNAL_SIDECAR_URL"))
        .or_else(|| cfg_text(extra, "http_url"));
    let account = setting(boot, PLATFORM, "account", "SIGNAL_ACCOUNT");

    let has_url = http_url.is_some();
    let has_account = account.is_some();
    if !(has_url && has_account) {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if has_url || has_account => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let http_url = http_url.ok_or(ERR_NOT_CONFIGURED)?;
    let account = account.ok_or(ERR_NOT_CONFIGURED)?;
    let parsed_url = trusted_stream_url(&http_url).map_err(|_| ERR_URL)?;
    let base_url = parsed_url.as_str().trim_end_matches('/').to_owned();

    let allowed_users = allowlist(boot, extra, "allowed_users", "SIGNAL_ALLOWED_USERS");
    let group_users = allowlist(
        boot,
        extra,
        "group_allow_from",
        "SIGNAL_GROUP_ALLOWED_USERS",
    );
    let require_mention = require_mention(boot, extra)?;
    let ignore_stories = ignore_stories(extra)?;
    let has_allowlist = !allowed_users.is_empty()
        || !group_users.is_empty()
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = SignalConfig {
        base_url: Some(base_url),
        account: Some(account.clone()),
    };
    let inner = Arc::new(SignalAdapter::new(transport()?, config).with_group_policy(
        group_users.clone(),
        require_mention,
        ignore_stories,
    ));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_sse_loop().await })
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
        require_mention,
        group_users,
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

fn require_mention(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, "SIGNAL_REQUIRE_MENTION") {
        return parse_flag(&raw).ok_or(ERR_MENTION);
    }
    bool_setting(extra, "require_mention", false, ERR_MENTION)
}

fn ignore_stories(extra: Option<&Map<String, Value>>) -> Result<bool, &'static str> {
    bool_setting(extra, "ignore_stories", true, ERR_IGNORE_STORIES)
}

fn bool_setting(
    extra: Option<&Map<String, Value>>,
    key: &str,
    default: bool,
    err: &'static str,
) -> Result<bool, &'static str> {
    match extra.and_then(|extra| extra.get(key)) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(err),
        Some(_) => Err(err),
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

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, OutboundMessage};
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::{ERR_IGNORE_STORIES, ERR_MENTION, ERR_NOT_CONFIGURED, ERR_URL, build};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const ACCOUNT: &str = "+15550100";
    const SENDER: &str = "+15550101";

    #[derive(Clone, Debug)]
    struct Recorded {
        path: String,
        query: Option<String>,
        accept: String,
        body: Vec<u8>,
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut chunk).await.expect("read request");
            assert!(n > 0, "client closed early");
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_len: usize = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().parse().unwrap_or(0))
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_len {
            let n = stream.read(&mut chunk).await.expect("read body");
            assert!(n > 0, "client closed during body");
            buf.extend_from_slice(&chunk[..n]);
        }
        (head, buf[header_end..header_end + content_len].to_vec())
    }

    fn header_value(head: &str, name: &str) -> String {
        head.lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                if k.trim().eq_ignore_ascii_case(name) {
                    Some(v.trim().to_owned())
                } else {
                    None
                }
            })
            .unwrap_or_default()
    }

    async fn serve_sidecar() -> (u16, Arc<Mutex<Vec<Recorded>>>, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback sidecar");
        let port = listener.local_addr().expect("addr").port();
        let recorded: Arc<Mutex<Vec<Recorded>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&recorded);
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let seen = Arc::clone(&seen);
                tokio::spawn(async move {
                    let (head, body) = read_http_request(&mut stream).await;
                    let target = head.split_whitespace().nth(1).unwrap_or("/");
                    let (path, query) = match target.split_once('?') {
                        Some((p, q)) => (p.to_owned(), Some(q.to_owned())),
                        None => (target.to_owned(), None),
                    };
                    let accept = header_value(&head, "accept");
                    seen.lock().expect("lock").push(Recorded {
                        path: path.clone(),
                        query,
                        accept,
                        body,
                    });
                    match path.as_str() {
                        "/api/v1/check" => {
                            let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                            let _ = stream.write_all(resp.as_bytes()).await;
                            let _ = stream.shutdown().await;
                        }
                        "/api/v1/events" => {
                            let resp_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                            if stream.write_all(resp_head.as_bytes()).await.is_err() {
                                return;
                            }
                            let event_line = format!(
                                "data: {{\"envelope\":{{\"sourceNumber\":\"{SENDER}\",\"dataMessage\":{{\"message\":\"hi\",\"timestamp\":1000}}}}}}\n"
                            );
                            let mid = event_line.len() / 2;
                            let (first, second) = event_line.split_at(mid);
                            if stream.write_all(b": keepalive\n").await.is_err() {
                                return;
                            }
                            if stream.write_all(first.as_bytes()).await.is_err() {
                                return;
                            }
                            let _ = stream.flush().await;
                            tokio::time::sleep(Duration::from_millis(30)).await;
                            if stream.write_all(second.as_bytes()).await.is_err() {
                                return;
                            }
                            if stream.write_all(b"data: {bad json\n").await.is_err() {
                                return;
                            }
                            let _ = stream.flush().await;
                            // Hold SSE socket open until adapter shuts down.
                            let mut drain = [0u8; 64];
                            let _ = stream.read(&mut drain).await;
                        }
                        "/api/v1/rpc" => {
                            let reply = r#"{"jsonrpc":"2.0","id":"1","result":{"timestamp":1001,"results":[{"type":"SUCCESS"}]}}"#;
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                reply.len(),
                                reply
                            );
                            let _ = stream.write_all(resp.as_bytes()).await;
                            let _ = stream.shutdown().await;
                        }
                        _ => {
                            let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(resp.as_bytes()).await;
                            let _ = stream.shutdown().await;
                        }
                    }
                });
            }
        });
        (port, recorded, server)
    }

    fn profile(name: &str, home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn boot<'a>(
        profile: &'a ProfileInfo,
        config: &'a Value,
        secrets: &'a ProfileSecrets,
    ) -> Boot<'a> {
        Boot {
            profile,
            config,
            secrets,
        }
    }

    #[tokio::test]
    async fn signal_sse_drives_same_adapter() {
        let (port, recorded, server) = serve_sidecar().await;
        let home = tempfile::tempdir().expect("profile home");
        let config = json!({
            "platforms": {
                "signal": {
                    "extra": {
                        "http_url": format!("http://127.0.0.1:{port}"),
                        "account": ACCOUNT,
                        "allowed_users": [SENDER]
                    }
                }
            }
        });
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&boot(&profile, &config, &secrets))
            .expect("factory ok")
            .expect("signal binding built");
        assert_eq!(binding.account, ACCOUNT);
        assert!(binding.webhook.is_none());
        assert_eq!(binding.adapter.platform(), "signal");

        binding.adapter.start().await.expect("adapter start");
        let event = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("inbound event in time")
            .expect("one inbound event");
        assert_eq!(event.event_id, format!("{SENDER}:1000"));
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, SENDER);
        assert_eq!(event.msg.text, "hi");
        assert!(event.addressed);

        let receipt = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: event.route.chat.clone(),
                text: "pong".to_owned(),
                reply_to: None,
            })
            .await
            .expect("send reply ok");
        assert_eq!(receipt, "1001");
        binding.adapter.shutdown().await;

        let requests = recorded.lock().expect("lock").clone();
        assert!(
            requests.iter().any(|r| r.path == "/api/v1/check"),
            "sidecar /api/v1/check must be probed: {requests:?}"
        );
        let events_reqs: Vec<&Recorded> = requests
            .iter()
            .filter(|r| r.path == "/api/v1/events")
            .collect();
        assert!(!events_reqs.is_empty(), "SSE stream must be opened");
        assert_eq!(events_reqs[0].query.as_deref(), Some("account=%2B15550100"));
        assert_eq!(events_reqs[0].accept, "text/event-stream");

        let rpc_reqs: Vec<&Recorded> = requests
            .iter()
            .filter(|r| r.path == "/api/v1/rpc")
            .collect();
        assert_eq!(rpc_reqs.len(), 1, "exactly one JSON-RPC send: {rpc_reqs:?}");
        let rpc_body = serde_json::from_slice::<Value>(&rpc_reqs[0].body).expect("rpc json");
        assert_eq!(rpc_body["jsonrpc"], "2.0");
        assert_eq!(rpc_body["method"], "send");
        assert_eq!(rpc_body["params"]["account"], ACCOUNT);
        assert_eq!(rpc_body["params"]["recipient"], json!([SENDER]));
        assert_eq!(rpc_body["params"]["message"], "pong");
        server.abort();
    }

    #[test]
    fn signal_factory_gating_and_policy_validation() {
        let home = tempfile::tempdir().expect("profile home");
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // No URL and no account => absent (no loopback default).
        assert!(
            build(&boot(&profile, &json!({}), &secrets))
                .expect("ok")
                .is_none()
        );

        // Explicit enabled=false wins over valid config.
        let disabled = json!({
            "platforms": {
                "signal": {
                    "enabled": false,
                    "extra": {
                        "http_url": "http://127.0.0.1:8080",
                        "account": ACCOUNT
                    }
                }
            }
        });
        assert!(
            build(&boot(&profile, &disabled, &secrets))
                .expect("ok")
                .is_none()
        );

        // Partial configuration and enabled=true without both are errors.
        let only_account = json!({
            "platforms": {"signal": {"extra": {"account": ACCOUNT}}}
        });
        assert_eq!(
            build(&boot(&profile, &only_account, &secrets))
                .err()
                .expect("error"),
            ERR_NOT_CONFIGURED
        );
        let enabled_empty = json!({"platforms": {"signal": {"enabled": true}}});
        assert_eq!(
            build(&boot(&profile, &enabled_empty, &secrets))
                .err()
                .expect("error"),
            ERR_NOT_CONFIGURED
        );

        // Non-loopback plain HTTP is refused.
        let bad_url = json!({
            "platforms": {
                "signal": {
                    "extra": {
                        "http_url": "http://example.com:8080",
                        "account": ACCOUNT
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &bad_url, &secrets))
                .err()
                .expect("error"),
            ERR_URL
        );

        // Invalid booleans return fixed errors.
        let bad_mention = json!({
            "platforms": {
                "signal": {
                    "extra": {
                        "http_url": "http://127.0.0.1:8080",
                        "account": ACCOUNT,
                        "require_mention": "maybe"
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &bad_mention, &secrets))
                .err()
                .expect("error"),
            ERR_MENTION
        );
        let bad_stories = json!({
            "platforms": {
                "signal": {
                    "extra": {
                        "http_url": "http://127.0.0.1:8080",
                        "account": ACCOUNT,
                        "ignore_stories": 42
                    }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &bad_stories, &secrets))
                .err()
                .expect("error"),
            ERR_IGNORE_STORIES
        );

        // Valid config populates grants and mention requirement.
        let valid = json!({
            "platforms": {
                "signal": {
                    "extra": {
                        "http_url": "http://127.0.0.1:8080",
                        "account": ACCOUNT,
                        "allowed_users": [SENDER],
                        "group_allow_from": ["+15550102"],
                        "require_mention": true,
                        "ignore_stories": false
                    }
                }
            }
        });
        let binding = build(&boot(&profile, &valid, &secrets))
            .expect("ok")
            .expect("binding");
        assert!(binding.admission.allowed_users.contains(SENDER));
        assert!(binding.group_users.contains("+15550102"));
        assert!(binding.require_mention);
    }
}
