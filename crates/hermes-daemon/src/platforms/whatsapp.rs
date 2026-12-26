//! WhatsApp bridge platform factory: builds one profile's WhatsApp
//! [`Binding`] from its [`Boot`] inputs.
//!
//! The bridge itself is operator-run (the Node.js Baileys bridge);
//! this factory only builds the client adapter and its single
//! polling worker. The same adapter instance receives and replies.
//!
//! **Inputs.** Only the profile's `config.yaml`
//! (`platforms.whatsapp`, "p" below) and its isolated secrets are
//! read — never the process environment or another profile.
//!
//! **Enablement.** An explicit `p.enabled: false` wins and nothing
//! else is read. Absent `enabled` turns the platform on when a
//! bridge address and a token are both present; `enabled: true`
//! without both, or exactly one of address/token, is an error.
//! No keys and no explicit enable means absent.
//!
//! **Bridge settings (config-first,** as in
//! `register_wave113_platforms`): `p.extra.bridge_url` over
//! `WHATSAPP_BRIDGE_URL`, `p.extra.bridge_port` over
//! `WHATSAPP_BRIDGE_PORT` (1..65535), and `p.extra.bridge_token`
//! over `WHATSAPP_BRIDGE_TOKEN`. An explicit URL or port and a
//! token are required. A missing token falls back to a scoped
//! profile file, at most 4 KiB (unreadable, oversized or empty
//! counts as absent): `p.extra.session_path` when configured, then
//! `<home>/platforms/whatsapp/session/.bridge-token`, then
//! `<home>/whatsapp/session/.bridge-token`, then the Rust legacy
//! `<home>/.bridge-token`. The account is the validated bridge
//! origin. No diagnostic carries the token or a configured value.
//!
//! **Grants.** `WHATSAPP_ALLOWED_USERS` over
//! `p.extra.allow_from`, with `WHATSAPP_ALLOW_FROM` as the env
//! alias when the primary is unset; `WHATSAPP_GROUP_ALLOWED_USERS`
//! over `p.extra.group_allow_from`, with `WHATSAPP_GROUP_ALLOW_FROM`
//! as its alias (group senders only, in [`Binding::group_users`]);
//! `WHATSAPP_ALLOW_ALL_USERS` (the legacy Wave 11.3 knob) admits
//! every sender. Listed phone numbers also admit their bridge JID
//! form, as the legacy admission did. `WHATSAPP_REQUIRE_MENTION`
//! over `p.extra.require_mention` defaults to false. An
//! unrecognised boolean is an error, never a silent default.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::whatsapp::{PLATFORM, WhatsAppAdapter, WhatsAppConfig, to_whatsapp_jid};
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "whatsapp: profile name is invalid";
/// Enabled (or partially configured) without a bridge address + token.
pub const ERR_NOT_CONFIGURED: &str =
    "whatsapp: configure a bridge address (bridge_url or bridge_port) and a bridge token";
/// `bridge_port` is not an integer in 1..65535.
pub const ERR_PORT: &str = "whatsapp: bridge_port must be 1..65535";
/// The configured bridge origin is refused by the bridge policy.
pub const ERR_BRIDGE: &str = "whatsapp: bridge origin is refused (use https, or http \
     on a loopback host; no credentials, query or fragment)";
/// The require-mention setting is not a recognised boolean.
pub const ERR_MENTION: &str =
    "whatsapp: WHATSAPP_REQUIRE_MENTION or extra.require_mention must be true or false";
/// `WHATSAPP_ALLOW_ALL_USERS` is not a recognised boolean.
pub const ERR_ALLOW_ALL: &str = "whatsapp: WHATSAPP_ALLOW_ALL_USERS must be true or false";

/// Longest accepted bridge-token file, in bytes.
const MAX_TOKEN_FILE_BYTES: u64 = 4096;

/// The registered [`super::Factory`]: build the bridge client and
/// its one polling worker. No network happens here; the worker
/// starts with the adapter and proves the bridge on its first poll.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    // Config-first bridge trio, as in `register_wave113_platforms`.
    let bridge_url =
        cfg_text(extra, "bridge_url").or_else(|| secret_text(boot, "WHATSAPP_BRIDGE_URL"));
    let bridge_port = bridge_port(boot, extra)?;
    let bridge_token = cfg_text(extra, "bridge_token")
        .or_else(|| secret_text(boot, "WHATSAPP_BRIDGE_TOKEN"))
        .or_else(|| token_from_files(boot, extra));
    let has_address = bridge_url.is_some() || bridge_port.is_some();
    let has_token = bridge_token.is_some();
    if !(has_address && has_token) {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if has_address || has_token => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let config = WhatsAppConfig {
        bridge_url,
        bridge_port,
        bridge_token,
    };
    // The account is the validated bridge origin; the refusal text
    // is dropped so no configured value reaches a diagnostic.
    if config.unavailable_reason().is_some() {
        return Err(ERR_BRIDGE);
    }
    let account = config.resolved_base_url();

    let inner = Arc::new(WhatsAppAdapter::new(transport()?, config));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_poll_loop().await })
    }));

    let allowed_users = allowlist(
        boot,
        extra,
        "allow_from",
        "WHATSAPP_ALLOWED_USERS",
        "WHATSAPP_ALLOW_FROM",
    );
    let group_users = allowlist(
        boot,
        extra,
        "group_allow_from",
        "WHATSAPP_GROUP_ALLOWED_USERS",
        "WHATSAPP_GROUP_ALLOW_FROM",
    );
    let allow_all = allow_all(boot)?;
    let has_allowlist = !allowed_users.is_empty()
        || !group_users.is_empty()
        || allow_all
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;
    let require_mention = require_mention(boot, extra)?;

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: None,
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users: allow_all,
        },
        home: None,
        require_mention,
        group_users,
        dm,
        reply: ReplyMode::Off,
    }))
}

/// `platforms.whatsapp.extra` as a mapping; anything else is absent
/// (mirroring the legacy config readers).
fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

/// Text setting from `extra`, trimmed; blank counts as unset.
fn cfg_text(extra: Option<&Map<String, Value>>, key: &str) -> Option<String> {
    extra?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

/// Scoped secret text, trimmed; blank counts as unset. Never reads
/// the process environment: `boot.secrets` is already profile-scoped.
fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

/// The bridge port, config-first: `extra.bridge_port` (number or
/// digit text) over `WHATSAPP_BRIDGE_PORT`. A present but invalid
/// value is an error, never a silent fallthrough.
fn bridge_port(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<Option<u16>, &'static str> {
    if let Some(value) = extra
        .and_then(|extra| extra.get("bridge_port"))
        .filter(|value| !value.is_null())
    {
        return parse_port_value(value).map(Some);
    }
    match secret_text(boot, "WHATSAPP_BRIDGE_PORT") {
        Some(raw) => parse_port_text(&raw).map(Some),
        None => Ok(None),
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

/// The scoped bridge-token file, at most 4 KiB. An explicit
/// `session_path` (directory or `.bridge-token` file, relative to
/// the profile home) wins among files, then the two session dirs
/// (platforms dir preferred, per the Python session dir), then the
/// Rust legacy file beside the profile.
fn token_from_files(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Option<String> {
    let home = &boot.profile.home;
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(session_path) = cfg_text(extra, "session_path") {
        let path = PathBuf::from(session_path);
        let path = if path.is_absolute() {
            path
        } else {
            home.join(path)
        };
        candidates.push(if path.ends_with(".bridge-token") {
            path
        } else {
            path.join(".bridge-token")
        });
    }
    candidates.push(home.join("platforms/whatsapp/session/.bridge-token"));
    candidates.push(home.join("whatsapp/session/.bridge-token"));
    candidates.push(home.join(".bridge-token"));
    candidates
        .into_iter()
        .find_map(|path| read_token_file(&path))
}

fn read_token_file(path: &Path) -> Option<String> {
    let metadata = std::fs::metadata(path).ok()?;
    if !metadata.is_file() || metadata.len() > MAX_TOKEN_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() as u64 > MAX_TOKEN_FILE_BYTES {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    let token = text.trim();
    (!token.is_empty()).then(|| token.to_owned())
}

/// One sender allowlist: primary env over its alias over the config
/// list/text. Listed ids also admit their bridge JID form, as the
/// legacy admission did (operators write phone numbers; bridge
/// senders arrive as JIDs).
fn allowlist(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    primary_env: &str,
    alias_env: &str,
) -> HashSet<String> {
    let from_env = secret_text(boot, primary_env).or_else(|| secret_text(boot, alias_env));
    let mut ids = match from_env {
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
    };
    let jids: Vec<String> = ids.iter().map(|id| to_whatsapp_jid(id)).collect();
    ids.extend(jids);
    ids
}

/// The legacy `WHATSAPP_ALLOW_ALL_USERS` knob, profile-scoped.
fn allow_all(boot: &Boot<'_>) -> Result<bool, &'static str> {
    match secret_text(boot, "WHATSAPP_ALLOW_ALL_USERS") {
        None => Ok(false),
        Some(raw) => parse_flag(&raw).ok_or(ERR_ALLOW_ALL),
    }
}

/// `WHATSAPP_REQUIRE_MENTION` over `extra.require_mention`, default
/// false. Unrecognised values are an error.
fn require_mention(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, "WHATSAPP_REQUIRE_MENTION") {
        return parse_flag(&raw).ok_or(ERR_MENTION);
    }
    match extra.and_then(|extra| extra.get("require_mention")) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_MENTION),
        Some(_) => Err(ERR_MENTION),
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
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, OutboundMessage, sign_hmac_sha256_hex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::build;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const TOKEN: &str = "bridge-token-test";
    const WAMID: &str = "wamid.bridge1";
    const CHAT: &str = "15550102030@s.whatsapp.net";

    #[derive(Clone, Debug)]
    struct Recorded {
        path: String,
        authorization: String,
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

    /// One loopback bridge: proves the token, serves one inbound
    /// stanza on the first poll and records every request.
    async fn serve_bridge() -> (u16, Arc<Mutex<Vec<Recorded>>>, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback bridge");
        let port = listener.local_addr().expect("addr").port();
        let recorded: Arc<Mutex<Vec<Recorded>>> = Arc::new(Mutex::new(Vec::new()));
        let stanza_hits = Arc::new(AtomicUsize::new(0));
        let seen = recorded.clone();
        let server = tokio::spawn(async move {
            loop {
                let (mut stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => continue,
                };
                let seen = seen.clone();
                let stanza_hits = stanza_hits.clone();
                tokio::spawn(async move {
                    let (head, body) = read_http_request(&mut stream).await;
                    let path = head
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .split('?')
                        .next()
                        .unwrap_or("/")
                        .to_owned();
                    seen.lock().expect("lock").push(Recorded {
                        path: path.clone(),
                        authorization: header_value(&head, "authorization"),
                        body: String::from_utf8_lossy(&body).into_owned(),
                    });
                    let json_body: String = match path.as_str() {
                        "/auth-proof" => {
                            let challenge = header_value(&head, "x-hermes-bridge-challenge");
                            let proof =
                                sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
                            format!(r#"{{"authProof":"{proof}"}}"#)
                        }
                        "/messages" => {
                            if stanza_hits.fetch_add(1, Ordering::SeqCst) == 0 {
                                format!(
                                    r#"[{{"chatId":"{CHAT}","body":"hello bridge","senderId":"{CHAT}","messageId":"{WAMID}"}}]"#
                                )
                            } else {
                                "[]".to_owned()
                            }
                        }
                        "/send" => r#"{"messageId":"wamid.out1"}"#.to_owned(),
                        _ => "{}".to_owned(),
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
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

    fn token_file(home: &Path) -> PathBuf {
        let dir = home.join("platforms/whatsapp/session");
        std::fs::create_dir_all(&dir).expect("token dir");
        let path = dir.join(".bridge-token");
        std::fs::write(&path, format!("{TOKEN}\n")).expect("token file");
        path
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

    #[tokio::test]
    async fn bridge_binding_drives_poll_and_reply() {
        let (port, recorded, server) = serve_bridge().await;
        let home = tempfile::tempdir().expect("profile home");
        token_file(home.path());
        let config = serde_json::json!({
            "platforms": {
                "whatsapp": {
                    "extra": { "bridge_port": port }
                }
            }
        });
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&boot(&profile, &config, &secrets))
            .expect("factory ok")
            .expect("bridge binding enabled by port + profile token file");
        assert_eq!(binding.account, format!("http://127.0.0.1:{port}"));
        assert!(binding.webhook.is_none(), "bridge polling has no webhook");
        assert_eq!(binding.adapter.platform(), "whatsapp");

        // One worker on the same instance polls the bridge; the
        // supervisor reads the inbound event from that instance.
        binding.adapter.start().await.expect("adapter start");
        let event = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("inbound event in time")
            .expect("one inbound event");
        assert_eq!(event.event_id, WAMID);
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, CHAT);
        assert_eq!(event.msg.text, "hello bridge");

        // The reply goes through the same adapter instance, quoted.
        let receipt = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: event.route.chat.clone(),
                text: "bridge reply".to_owned(),
                reply_to: Some(WAMID.to_owned()),
            })
            .await
            .expect("quoted reply");
        assert_eq!(receipt, "wamid.out1");
        binding.adapter.shutdown().await;

        let requests = recorded.lock().expect("lock").clone();
        let proofs: Vec<&Recorded> = requests
            .iter()
            .filter(|r| r.path == "/auth-proof")
            .collect();
        assert!(!proofs.is_empty(), "loopback proof round happened");
        assert!(
            proofs.iter().all(|r| r.authorization.is_empty()),
            "the token must never precede the proof: {proofs:?}"
        );
        for request in &requests {
            if request.path == "/auth-proof" {
                continue;
            }
            assert_eq!(
                request.authorization,
                format!("Bearer {TOKEN}"),
                "{} must carry the proven bearer token",
                request.path
            );
        }
        let sends: Vec<&Recorded> = requests.iter().filter(|r| r.path == "/send").collect();
        assert_eq!(sends.len(), 1, "exactly one quoted reply: {sends:?}");
        let sent: serde_json::Value = serde_json::from_str(&sends[0].body).expect("send body json");
        assert_eq!(sent["chatId"], CHAT);
        assert_eq!(sent["message"], "bridge reply");
        assert_eq!(sent["replyTo"], WAMID, "reply quotes the inbound wamid");
        assert!(
            requests
                .iter()
                .all(|r| !r.body.contains(TOKEN) && !r.path.contains(TOKEN)),
            "the bridge token appears only in Authorization headers"
        );
        assert!(
            !binding.account.contains(TOKEN),
            "account identity must not carry the token"
        );
        server.abort();
    }

    #[tokio::test]
    async fn bridge_disabled_does_not_poll() {
        let (port, recorded, server) = serve_bridge().await;
        let home = tempfile::tempdir().expect("profile home");
        token_file(home.path());
        let config = serde_json::json!({
            "platforms": {
                "whatsapp": {
                    "enabled": false,
                    "extra": { "bridge_port": port }
                }
            }
        });
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let built = build(&boot(&profile, &config, &secrets)).expect("factory ok");
        assert!(
            built.is_none(),
            "explicit enabled=false wins over valid settings"
        );
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert!(
            recorded.lock().expect("lock").is_empty(),
            "a disabled bridge must not poll"
        );
        server.abort();
    }
}
