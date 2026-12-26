//! Photon platform factory: builds one profile's Photon [`Binding`]
//! over an operator-run `spectrum-ts` sidecar.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.photon`)
//! and its isolated secrets are read — never the process environment
//! or another profile.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the
//! platform. Absent `enabled` turns the platform on when both a
//! sidecar token (`PHOTON_SIDECAR_TOKEN` over `extra.sidecar_token`)
//! and a sidecar address (`PHOTON_SIDECAR_URL` over
//! `extra.sidecar_url`, or explicit `PHOTON_SIDECAR_PORT` over
//! `extra.sidecar_port` in `1..=65535` mapped to
//! `http://127.0.0.1:<port>`) are present. Partial configuration or
//! `enabled: true` without both returns a fixed static diagnostic.
//!
//! **Transport.** The sidecar URL is validated with
//! [`trusted_stream_url`] (`https://` anywhere, or `http://` on a
//! literal loopback IP; no credentials or fragment). The normalized
//! URL is the binding's account id. A single [`WorkerAdapter`] runs
//! [`PhotonAdapter::run_inbound_loop`] on the same `Arc<PhotonAdapter>`
//! used for outbound `POST /send`.
//!
//! **Options.** `markdown`/`PHOTON_MARKDOWN` (default `true`),
//! `require_mention`/`PHOTON_REQUIRE_MENTION` (default `false`),
//! `allowed_users`/`PHOTON_ALLOWED_USERS`,
//! `allow_all_users`/`PHOTON_ALLOW_ALL_USERS` (default `false`), and
//! optional `home_channel`/`PHOTON_HOME_CHANNEL` (`Binding.home`).

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_gateway::messaging::{Kind, Route};
use hermes_platforms::common::trim_base_url;
use hermes_platforms::photon::{PLATFORM, PhotonAdapter, PhotonConfig};
use hermes_platforms::transport::lines::trusted_stream_url;
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "photon: profile name is invalid";
/// Enabled (or partially configured) without sidecar address and token.
pub const ERR_NOT_CONFIGURED: &str = "photon: configure sidecar_token and either \
     sidecar_url (or PHOTON_SIDECAR_URL) or sidecar_port (or PHOTON_SIDECAR_PORT)";
/// `sidecar_port` / `PHOTON_SIDECAR_PORT` is not an integer in 1..=65535.
pub const ERR_PORT: &str = "photon: sidecar_port must be 1..65535";
/// The configured sidecar URL is refused by the stream URL policy.
pub const ERR_URL: &str = "photon: sidecar URL is refused (use https, or http on a literal \
     loopback IP; no credentials or fragment)";
/// `markdown` / `PHOTON_MARKDOWN` is not a recognised boolean.
pub const ERR_MARKDOWN: &str = "photon: PHOTON_MARKDOWN or extra.markdown must be true or false";
/// `require_mention` / `PHOTON_REQUIRE_MENTION` is not a recognised boolean.
pub const ERR_MENTION: &str =
    "photon: PHOTON_REQUIRE_MENTION or extra.require_mention must be true or false";
/// `allow_all_users` / `PHOTON_ALLOW_ALL_USERS` is not a recognised boolean.
pub const ERR_ALLOW_ALL: &str =
    "photon: PHOTON_ALLOW_ALL_USERS or extra.allow_all_users must be true or false";

/// The registered [`super::Factory`]: build the Photon sidecar client
/// and its single NDJSON inbound-stream worker. No network happens here.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let sidecar_url = setting(boot, PLATFORM, "sidecar_url", "PHOTON_SIDECAR_URL");
    let sidecar_port = sidecar_port(boot, extra)?;
    let sidecar_token = setting(boot, PLATFORM, "sidecar_token", "PHOTON_SIDECAR_TOKEN");
    let has_address = sidecar_url.is_some() || sidecar_port.is_some();
    let has_token = sidecar_token.is_some();
    if !(has_address && has_token) {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if has_address || has_token => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let raw_url = match sidecar_url {
        Some(url) => url,
        None => {
            let port = sidecar_port.ok_or(ERR_NOT_CONFIGURED)?;
            format!("http://127.0.0.1:{port}")
        }
    };
    let validated = trusted_stream_url(&raw_url).map_err(|_| ERR_URL)?;
    let account = trim_base_url(validated.as_str());
    let sidecar_token = sidecar_token.ok_or(ERR_NOT_CONFIGURED)?;

    let markdown = flag(
        boot,
        extra,
        "markdown",
        "PHOTON_MARKDOWN",
        true,
        ERR_MARKDOWN,
    )?;
    let require_mention = flag(
        boot,
        extra,
        "require_mention",
        "PHOTON_REQUIRE_MENTION",
        false,
        ERR_MENTION,
    )?;
    let allow_all_users = flag(
        boot,
        extra,
        "allow_all_users",
        "PHOTON_ALLOW_ALL_USERS",
        false,
        ERR_ALLOW_ALL,
    )?;
    let allowed_users = allowlist(boot, extra, "allowed_users", "PHOTON_ALLOWED_USERS");
    let home = setting(boot, PLATFORM, "home_channel", "PHOTON_HOME_CHANNEL").map(|chat| Route {
        chat,
        kind: Kind::Dm,
        thread: None,
        scope: None,
    });

    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let config = PhotonConfig {
        sidecar_url: Some(account.clone()),
        sidecar_token: Some(sidecar_token),
        markdown,
    };
    let inner = Arc::new(PhotonAdapter::new(transport()?, config));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_inbound_loop().await })
    }));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: None,
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home,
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

fn sidecar_port(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<Option<u16>, &'static str> {
    if let Some(raw) = secret_text(boot, "PHOTON_SIDECAR_PORT") {
        return parse_port_text(&raw).map(Some);
    }
    match extra.and_then(|extra| extra.get("sidecar_port")) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => parse_port_value(value).map(Some),
    }
}

fn parse_port_value(value: &Value) -> Result<u16, &'static str> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .and_then(|port| u16::try_from(port).ok())
            .filter(|port| *port >= 1)
            .ok_or(ERR_PORT),
        Value::String(raw) => parse_port_text(raw),
        _ => Err(ERR_PORT),
    }
}

fn parse_port_text(raw: &str) -> Result<u16, &'static str> {
    raw.trim()
        .parse::<u32>()
        .ok()
        .and_then(|port| u16::try_from(port).ok())
        .filter(|port| *port >= 1)
        .ok_or(ERR_PORT)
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

fn flag(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    default: bool,
    err: &'static str,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, env) {
        return parse_flag(&raw).ok_or(err);
    }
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
    use hermes_gateway::OutboundMessage;
    use hermes_gateway::messaging::Kind;
    use hermes_platforms::photon::SIDECAR_TOKEN_HEADER;
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::{
        ERR_ALLOW_ALL, ERR_MARKDOWN, ERR_MENTION, ERR_NOT_CONFIGURED, ERR_PORT, ERR_URL, build,
    };
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const TOKEN: &str = "sidecar-secret-test";
    const MSG_ID: &str = "m-1";
    const SPACE_ID: &str = "s-1";
    const SENDER_ID: &str = "u-1";

    #[derive(Clone, Debug)]
    struct Recorded {
        method: String,
        path: String,
        token: String,
        body: String,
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
                    break;
                };
                let seen = Arc::clone(&seen);
                tokio::spawn(async move {
                    let (head, body) = read_http_request(&mut stream).await;
                    let mut parts = head.split_whitespace();
                    let method = parts.next().unwrap_or("").to_owned();
                    let path = parts
                        .next()
                        .unwrap_or("/")
                        .split('?')
                        .next()
                        .unwrap_or("/")
                        .to_owned();
                    let token = header_value(&head, SIDECAR_TOKEN_HEADER);
                    seen.lock().expect("lock").push(Recorded {
                        method: method.clone(),
                        path: path.clone(),
                        token: token.clone(),
                        body: String::from_utf8_lossy(&body).into_owned(),
                    });
                    if token != TOKEN {
                        let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes()).await;
                        let _ = stream.shutdown().await;
                        return;
                    }
                    match (method.as_str(), path.as_str()) {
                        ("GET", "/inbound") => {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(head.as_bytes()).await;
                            let text_frame = json!({
                                "messageId": MSG_ID,
                                "space": {"id": SPACE_ID, "type": "dm"},
                                "sender": {"id": SENDER_ID},
                                "content": {"type": "text", "text": "hi"},
                                "timestamp": "2026-01-02T03:04:05Z"
                            })
                            .to_string();
                            let read_receipt = json!({
                                "space": {"id": SPACE_ID, "type": "dm"},
                                "content": {"type": "read", "targetMessageId": MSG_ID}
                            })
                            .to_string();
                            // Blank heartbeat, text event, duplicate text event, read receipt, then close.
                            let payload = format!("\n{text_frame}\n{text_frame}\n{read_receipt}\n");
                            let _ = stream.write_all(payload.as_bytes()).await;
                            let _ = stream.flush().await;
                            let _ = stream.shutdown().await;
                        }
                        ("POST", "/send") => {
                            let resp_body = r#"{"messageId":"pm-1"}"#;
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                                resp_body.len()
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
    async fn photon_inbound_and_send_share_sidecar_token() {
        let (port, recorded, server) = serve_sidecar().await;
        let home = tempfile::tempdir().expect("profile home");
        let config = json!({
            "platforms": {
                "photon": {
                    "extra": {
                        "sidecar_port": port,
                        "sidecar_token": TOKEN
                    }
                }
            }
        });
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&boot(&profile, &config, &secrets))
            .expect("factory ok")
            .expect("binding enabled");
        assert_eq!(binding.account, format!("http://127.0.0.1:{port}"));
        assert!(binding.webhook.is_none());
        assert!(!binding.account.contains(TOKEN));
        assert_eq!(binding.adapter.platform(), "photon");

        binding.adapter.start().await.expect("adapter start");
        let event = tokio::time::timeout(Duration::from_secs(5), binding.adapter.next_event())
            .await
            .expect("inbound event in time")
            .expect("one inbound event");
        assert_eq!(event.event_id, MSG_ID);
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, SPACE_ID);
        assert_eq!(event.msg.user_id, SENDER_ID);
        assert_eq!(event.msg.text, "hi");

        // Duplicate frame, blank heartbeat, and read receipt must yield no second event.
        assert!(
            tokio::time::timeout(Duration::from_millis(250), binding.adapter.next_event())
                .await
                .is_err(),
            "expected exactly one event"
        );

        let receipt = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: event.route.chat.clone(),
                text: "ok".to_owned(),
                reply_to: None,
            })
            .await
            .expect("send reply");
        assert_eq!(receipt, "pm-1");
        binding.adapter.shutdown().await;

        let requests = recorded.lock().expect("lock").clone();
        let inbounds: Vec<&Recorded> = requests
            .iter()
            .filter(|r| r.method == "GET" && r.path == "/inbound")
            .collect();
        assert!(!inbounds.is_empty(), "expected authenticated GET /inbound");
        assert!(inbounds.iter().all(|r| r.token == TOKEN));

        let sends: Vec<&Recorded> = requests
            .iter()
            .filter(|r| r.method == "POST" && r.path == "/send")
            .collect();
        assert_eq!(sends.len(), 1, "expected exactly one POST /send");
        assert_eq!(sends[0].token, TOKEN);
        let sent = serde_json::from_str::<Value>(&sends[0].body).expect("send body json");
        assert_eq!(
            sent,
            json!({"spaceId": SPACE_ID, "text": "ok", "format": "markdown"})
        );
        server.abort();
    }

    #[test]
    fn photon_factory_validates_config_and_options() {
        let home = tempfile::tempdir().expect("profile home");
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // Absent config omits platform.
        let empty = json!({});
        assert!(
            build(&boot(&profile, &empty, &secrets))
                .expect("ok")
                .is_none()
        );

        // Explicit enabled=false wins over valid settings.
        let disabled = json!({
            "platforms": {
                "photon": {
                    "enabled": false,
                    "extra": { "sidecar_port": 8789, "sidecar_token": TOKEN }
                }
            }
        });
        assert!(
            build(&boot(&profile, &disabled, &secrets))
                .expect("ok")
                .is_none()
        );

        // Partial configuration fails closed.
        let partial = json!({
            "platforms": {
                "photon": {
                    "extra": { "sidecar_port": 8789 }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &partial, &secrets)).err(),
            Some(ERR_NOT_CONFIGURED)
        );

        // Invalid ports rejected.
        for bad_port in [json!(0), json!(65536), json!("abc")] {
            let cfg = json!({
                "platforms": {
                    "photon": {
                        "extra": { "sidecar_port": bad_port, "sidecar_token": TOKEN }
                    }
                }
            });
            assert_eq!(build(&boot(&profile, &cfg, &secrets)).err(), Some(ERR_PORT));
        }

        // Untrusted non-loopback HTTP URL rejected.
        let untrusted = json!({
            "platforms": {
                "photon": {
                    "extra": { "sidecar_url": "http://example.com", "sidecar_token": TOKEN }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &untrusted, &secrets)).err(),
            Some(ERR_URL)
        );

        // Invalid flags rejected.
        let bad_md = json!({
            "platforms": {
                "photon": {
                    "extra": { "sidecar_port": 8789, "sidecar_token": TOKEN, "markdown": "maybe" }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &bad_md, &secrets)).err(),
            Some(ERR_MARKDOWN)
        );

        let bad_mention = json!({
            "platforms": {
                "photon": {
                    "extra": { "sidecar_port": 8789, "sidecar_token": TOKEN, "require_mention": 2 }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &bad_mention, &secrets)).err(),
            Some(ERR_MENTION)
        );

        let bad_allow_all = json!({
            "platforms": {
                "photon": {
                    "extra": { "sidecar_port": 8789, "sidecar_token": TOKEN, "allow_all_users": "nope" }
                }
            }
        });
        assert_eq!(
            build(&boot(&profile, &bad_allow_all, &secrets)).err(),
            Some(ERR_ALLOW_ALL)
        );

        // Full options populate Binding fields and normalize URL account id.
        let full = json!({
            "platforms": {
                "photon": {
                    "extra": {
                        "sidecar_url": "https://photon.example.com/api/",
                        "sidecar_token": TOKEN,
                        "markdown": false,
                        "require_mention": true,
                        "allowed_users": ["u-1", "u-2"],
                        "allow_all_users": true,
                        "home_channel": "space-home"
                    }
                }
            }
        });
        let binding = build(&boot(&profile, &full, &secrets))
            .expect("ok")
            .expect("enabled");
        assert_eq!(binding.account, "https://photon.example.com/api");
        assert!(binding.require_mention);
        assert!(binding.admission.allow_all_users);
        assert!(binding.admission.allowed_users.contains("u-1"));
        assert!(binding.admission.allowed_users.contains("u-2"));
        assert_eq!(
            binding.home.as_ref().map(|r| r.chat.as_str()),
            Some("space-home")
        );
    }
}
