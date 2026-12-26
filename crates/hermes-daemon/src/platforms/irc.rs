//! IRC platform factory: builds one profile's IRC [`Binding`] over the
//! production `irc`-crate client worker.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.irc`) and
//! its isolated secrets are read — never the process environment or
//! another profile.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the
//! platform. Absent `enabled` turns the platform on when both `server`
//! (`IRC_SERVER`) and `channel` (`IRC_CHANNEL`) are present. Partial
//! configuration or `enabled: true` without both returns a fixed
//! static diagnostic.
//!
//! **Security.** `use_tls` defaults to `true` (rustls with certificate
//! and hostname verification). Plaintext (`use_tls: false`) is refused
//! for every host except literal loopback IP addresses (`127.0.0.1` /
//! `::1`). `server_password` and `nickserv_password` are honored only
//! over TLS and are never included in account ids or diagnostics.
//! `allowed_users` / `IRC_ALLOWED_USERS` entries are lowercased to
//! match authenticated IRCv3 `account` tags; remote messages without an
//! `account` tag fail closed in the adapter.

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::irc::{
    DEFAULT_MAX_MESSAGE_LENGTH, DEFAULT_NICKNAME, DEFAULT_PORT, IrcAdapter, IrcClientConfig,
    PLATFORM, is_literal_loopback, validate_password, validate_routing_token,
};
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "irc: profile name is invalid";
/// Enabled (or partially configured) without both server and channel.
pub const ERR_NOT_CONFIGURED: &str = "irc: configure server (IRC_SERVER) and channel (IRC_CHANNEL)";
/// Server contains whitespace, CR, LF, NUL, or control characters.
pub const ERR_SERVER: &str = "irc: server is invalid";
/// Channel contains whitespace, CR, LF, NUL, or control characters.
pub const ERR_CHANNEL: &str = "irc: channel is invalid";
/// Nickname contains whitespace, CR, LF, NUL, or control characters.
pub const ERR_NICKNAME: &str = "irc: nickname is invalid";
/// `port` / `IRC_PORT` is not an integer in 1..65535.
pub const ERR_PORT: &str = "irc: port must be 1..65535";
/// `use_tls` / `IRC_USE_TLS` is not a recognised boolean.
pub const ERR_TLS: &str = "irc: use_tls must be true or false";
/// Plaintext IRC is refused for non-loopback servers.
pub const ERR_PLAINTEXT_REMOTE: &str =
    "irc: plaintext connections are only permitted for literal loopback IPs";
/// Password contains CR, LF, or NUL.
pub const ERR_PASSWORD: &str = "irc: password must not contain CR, LF, or NUL";
/// `max_message_length` is not a positive integer.
pub const ERR_MAX_LEN: &str = "irc: extra.max_message_length must be a positive integer";

/// The registered [`super::Factory`]: build the IRC adapter and its
/// single client worker. No network happens here.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let server = setting(boot, PLATFORM, "server", "IRC_SERVER");
    let channel = setting(boot, PLATFORM, "channel", "IRC_CHANNEL");
    let nickname_raw = setting(boot, PLATFORM, "nickname", "IRC_NICKNAME");
    let server_password = setting(boot, PLATFORM, "server_password", "IRC_SERVER_PASSWORD");
    let nickserv_password = setting(boot, PLATFORM, "nickserv_password", "IRC_NICKSERV_PASSWORD");
    let has_port = secret_text(boot, "IRC_PORT").is_some()
        || extra
            .and_then(|e| e.get("port"))
            .is_some_and(|v| !v.is_null());
    let has_tls = secret_text(boot, "IRC_USE_TLS").is_some()
        || extra
            .and_then(|e| e.get("use_tls"))
            .is_some_and(|v| !v.is_null());
    let has_max_len = extra
        .and_then(|e| e.get("max_message_length"))
        .is_some_and(|v| !v.is_null());

    let partial = server.is_some()
        || channel.is_some()
        || nickname_raw.is_some()
        || server_password.is_some()
        || nickserv_password.is_some()
        || has_port
        || has_tls
        || has_max_len;
    let (Some(server), Some(channel)) = (server, channel) else {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if partial => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    };

    let nickname = nickname_raw.unwrap_or_else(|| DEFAULT_NICKNAME.to_owned());
    let port = resolve_port(boot, extra)?;
    let use_tls = resolve_tls(boot, extra)?;
    let max_message_length = resolve_max_len(extra)?;

    if validate_routing_token(&server, "server").is_err() {
        return Err(ERR_SERVER);
    }
    if validate_routing_token(&channel, "channel").is_err() {
        return Err(ERR_CHANNEL);
    }
    if validate_routing_token(&nickname, "nickname").is_err() {
        return Err(ERR_NICKNAME);
    }
    if let Some(ref pw) = server_password {
        validate_password(pw).map_err(|_| ERR_PASSWORD)?;
    }
    if let Some(ref pw) = nickserv_password {
        validate_password(pw).map_err(|_| ERR_PASSWORD)?;
    }
    if !use_tls && !is_literal_loopback(&server) {
        return Err(ERR_PLAINTEXT_REMOTE);
    }

    // Honor server and NickServ passwords only over TLS.
    let (server_password, nickserv_password) = if use_tls {
        (server_password, nickserv_password)
    } else {
        if server_password.is_some() || nickserv_password.is_some() {
            eprintln!(
                "hermes-agent gateway: irc ignoring server/NickServ passwords on plaintext loopback connection"
            );
        }
        (None, None)
    };

    let allowed_users = allowlist(boot, extra, "allowed_users", "IRC_ALLOWED_USERS");
    let has_allowlist =
        !allowed_users.is_empty() || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    // Account joins configured server, channel, and nickname only (no passwords).
    let account = format!("{server}/{channel}/{nickname}");
    let config = IrcClientConfig {
        server,
        port,
        nickname,
        channel,
        use_tls,
        server_password,
        nickserv_password,
        max_message_length,
    };
    let inner = Arc::new(IrcAdapter::for_client(config));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_irc_loop().await })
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

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn resolve_port(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Result<u16, &'static str> {
    if let Some(raw) = secret_text(boot, "IRC_PORT") {
        return parse_port_text(&raw);
    }
    match extra.and_then(|e| e.get("port")) {
        None | Some(Value::Null) => Ok(DEFAULT_PORT),
        Some(Value::Number(num)) => num
            .as_u64()
            .and_then(|p| u16::try_from(p).ok())
            .filter(|p| *p >= 1)
            .ok_or(ERR_PORT),
        Some(Value::String(raw)) => parse_port_text(raw),
        Some(_) => Err(ERR_PORT),
    }
}

fn parse_port_text(raw: &str) -> Result<u16, &'static str> {
    raw.trim()
        .parse::<u32>()
        .ok()
        .and_then(|p| u16::try_from(p).ok())
        .filter(|p| *p >= 1)
        .ok_or(ERR_PORT)
}

fn resolve_tls(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, "IRC_USE_TLS") {
        return parse_flag(&raw).ok_or(ERR_TLS);
    }
    match extra.and_then(|e| e.get("use_tls")) {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_TLS),
        Some(_) => Err(ERR_TLS),
    }
}

fn resolve_max_len(extra: Option<&Map<String, Value>>) -> Result<usize, &'static str> {
    match extra.and_then(|e| e.get("max_message_length")) {
        None | Some(Value::Null) => Ok(DEFAULT_MAX_MESSAGE_LENGTH),
        Some(Value::Number(num)) => num
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|v| *v >= 1)
            .ok_or(ERR_MAX_LEN),
        Some(Value::String(raw)) => raw
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|v| *v >= 1)
            .ok_or(ERR_MAX_LEN),
        Some(_) => Err(ERR_MAX_LEN),
    }
}

fn allowlist(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> HashSet<String> {
    let raw = match secret_text(boot, env) {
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
    // Lowercase for matching against authenticated IRCv3 account tags.
    raw.into_iter().map(|id| id.to_ascii_lowercase()).collect()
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
    use hermes_platforms::irc::{IrcLine, parse_line};
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::sync::watch;

    use super::{
        ERR_CHANNEL, ERR_MAX_LEN, ERR_NICKNAME, ERR_NOT_CONFIGURED, ERR_PASSWORD,
        ERR_PLAINTEXT_REMOTE, ERR_PORT, ERR_SERVER, ERR_TLS, ReplyMode, build,
    };
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    struct LineReader {
        stream: tokio::net::TcpStream,
        buf: Vec<u8>,
    }

    impl LineReader {
        fn new(stream: tokio::net::TcpStream) -> Self {
            Self {
                stream,
                buf: Vec::new(),
            }
        }

        async fn next_line(&mut self) -> Option<String> {
            let mut chunk = [0u8; 1024];
            loop {
                if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                    let raw = self.buf.drain(..=pos).collect::<Vec<u8>>();
                    let line = String::from_utf8_lossy(&raw)
                        .trim_end_matches(['\r', '\n'])
                        .to_owned();
                    return Some(line);
                }
                match self.stream.read(&mut chunk).await {
                    Ok(0) | Err(_) => return None,
                    Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
                }
            }
        }

        async fn send_line(&mut self, line: &str) -> std::io::Result<()> {
            self.stream
                .write_all(format!("{line}\r\n").as_bytes())
                .await?;
            self.stream.flush().await
        }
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
    async fn irc_registers_joins_and_routes_privmsg() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback irc");
        let port = listener.local_addr().expect("addr").port();

        let recorded: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let replies: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let (conn_tx, mut conn_rx) = watch::channel(0usize);
        let (done_tx, mut done_rx) = watch::channel(false);

        let seen = Arc::clone(&recorded);
        let seen_replies = Arc::clone(&replies);

        let server = tokio::spawn(async move {
            let mut conn_num = 0usize;
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                conn_num += 1;
                let _ = conn_tx.send(conn_num);
                let mut io = LineReader::new(stream);
                if conn_num >= 2 {
                    let _ = io.stream.shutdown().await;
                    continue;
                }

                let mut got_nick = false;
                let mut got_user = false;
                let mut got_cap_end = false;
                while let Some(line) = io.next_line().await {
                    seen.lock().expect("lock").push(line.clone());
                    let upper = line.to_ascii_uppercase();
                    if upper.starts_with("CAP LS") {
                        let _ = io
                            .send_line(":mock.irc CAP * LS :account-tag message-tags")
                            .await;
                    } else if upper.starts_with("CAP REQ") {
                        let requested = line.split_once(':').map_or("", |(_, rest)| rest.trim());
                        let _ = io
                            .send_line(&format!(":mock.irc CAP * ACK :{requested}"))
                            .await;
                    } else if upper.starts_with("CAP END") {
                        got_cap_end = true;
                    } else if upper.starts_with("NICK ") {
                        got_nick = true;
                    } else if upper.starts_with("USER ") {
                        got_user = true;
                    }
                    if got_nick && got_user && got_cap_end {
                        seen.lock().expect("lock").push("<<001>>".to_owned());
                        let _ = io
                            .send_line(":mock.irc 001 hermes-bot :Welcome to mock IRC")
                            .await;
                        break;
                    }
                }

                // Expect JOIN #test after 001 welcome.
                while let Some(line) = io.next_line().await {
                    seen.lock().expect("lock").push(line.clone());
                    if line.to_ascii_uppercase().starts_with("JOIN #TEST") {
                        break;
                    }
                }

                // Send PING and await matching PONG before dispatching messages.
                let _ = io.send_line("PING :keepalive-1").await;
                while let Some(line) = io.next_line().await {
                    seen.lock().expect("lock").push(line.clone());
                    if line.to_ascii_uppercase().starts_with("PONG") && line.contains("keepalive-1")
                    {
                        break;
                    }
                }

                // Dispatch one channel PRIVMSG and one DM PRIVMSG.
                let _ = io
                    .send_line(
                        "@account=Alice;msgid=chan-1 :Alice!alice@h PRIVMSG #test :hello channel",
                    )
                    .await;
                let _ = io
                    .send_line("@account=Bob;msgid=dm-1 :Bob!bob@h PRIVMSG hermes-bot :hello dm")
                    .await;

                // Collect both outbound PRIVMSG replies, then drop connection (EOF).
                while let Some(line) = io.next_line().await {
                    seen.lock().expect("lock").push(line.clone());
                    if let Ok(Some(IrcLine::Privmsg { target, text, .. })) = parse_line(&line) {
                        let mut guard = seen_replies.lock().expect("lock");
                        guard.push((target, text));
                        if guard.len() >= 2 {
                            break;
                        }
                    }
                }
                let _ = io.stream.shutdown().await;
                drop(io);
                let _ = done_tx.send(true);
            }
        });

        let home = tempfile::tempdir().expect("profile home");
        let config = json!({
            "platforms": {
                "irc": {
                    "extra": {
                        "server": "127.0.0.1",
                        "port": port,
                        "channel": "#test",
                        "nickname": "hermes-bot",
                        "use_tls": false,
                        "server_password": "plain-srv-pw-ignored",
                        "nickserv_password": "plain-ns-pw-ignored",
                        "allowed_users": ["Alice", "Bob"]
                    }
                }
            }
        });
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build(&boot(&profile, &config, &secrets))
            .expect("factory ok")
            .expect("irc binding built");

        assert_eq!(binding.account, "127.0.0.1/#test/hermes-bot");
        assert!(!binding.account.contains("plain-srv-pw-ignored"));
        assert!(!binding.account.contains("plain-ns-pw-ignored"));
        assert!(binding.webhook.is_none());
        assert_eq!(binding.reply, ReplyMode::Off);
        assert!(binding.admission.allowed_users.contains("alice"));
        assert!(binding.admission.allowed_users.contains("bob"));

        binding.adapter.start().await.expect("adapter start");

        let evt1 = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("channel event in time")
            .expect("channel event");
        assert_eq!(evt1.route.kind, Kind::Group);
        assert_eq!(evt1.route.chat, "#test");
        assert_eq!(evt1.msg.user_id, "alice");
        assert_eq!(evt1.event_id, "chan-1");
        assert_eq!(evt1.msg.text, "hello channel");

        binding
            .adapter
            .send(&OutboundMessage {
                chat_id: evt1.route.chat.clone(),
                text: "hi channel".to_owned(),
                reply_to: None,
            })
            .await
            .expect("send channel reply");

        let evt2 = tokio::time::timeout(Duration::from_secs(10), binding.adapter.next_event())
            .await
            .expect("dm event in time")
            .expect("dm event");
        assert_eq!(evt2.route.kind, Kind::Dm);
        assert_eq!(
            evt2.route.chat, "Bob",
            "DM must route to sender nick, not bot nick"
        );
        assert_eq!(evt2.msg.user_id, "bob");
        assert_eq!(evt2.event_id, "dm-1");
        assert_eq!(evt2.msg.text, "hello dm");

        binding
            .adapter
            .send(&OutboundMessage {
                chat_id: evt2.route.chat.clone(),
                text: "hi bob".to_owned(),
                reply_to: None,
            })
            .await
            .expect("send dm reply");

        tokio::time::timeout(Duration::from_secs(10), done_rx.wait_for(|done| *done))
            .await
            .expect("mock server saw both replies and closed socket")
            .expect("done watch stays alive");

        // Verify reconnect after EOF.
        let count = *tokio::time::timeout(
            Duration::from_secs(10),
            conn_rx.wait_for(|count| *count >= 2),
        )
        .await
        .expect("adapter reconnected after EOF")
        .expect("connection watch stays alive");
        assert!(count >= 2);

        binding.adapter.shutdown().await;

        let lines = recorded.lock().expect("lock").clone();
        assert!(
            !lines
                .iter()
                .any(|l| l.to_ascii_uppercase().starts_with("PASS ")),
            "PASS must never be sent over plaintext loopback: {lines:?}"
        );
        assert!(
            !lines
                .iter()
                .any(|l| l.to_ascii_uppercase().starts_with("NICKSERV ")),
            "NICKSERV must never be sent over plaintext loopback: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.to_ascii_uppercase().starts_with("CAP REQ") && l.contains("account-tag")),
            "must request account-tag capability: {lines:?}"
        );
        let welcome_pos = lines.iter().position(|l| l == "<<001>>").expect("001 sent");
        let join_pos = lines
            .iter()
            .position(|l| l.to_ascii_uppercase().starts_with("JOIN #TEST"))
            .expect("JOIN sent");
        assert!(
            join_pos > welcome_pos,
            "JOIN must follow 001 welcome: {lines:?}"
        );

        let got_replies = replies.lock().expect("lock").clone();
        assert_eq!(
            got_replies,
            vec![
                ("#test".to_owned(), "hi channel".to_owned()),
                ("Bob".to_owned(), "hi bob".to_owned()),
            ]
        );
        server.abort();
    }

    #[test]
    fn irc_factory_gating_and_security_validation() {
        let home = tempfile::tempdir().expect("profile home");
        let profile = profile("default", home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // Absent config => Ok(None).
        assert!(
            build(&boot(&profile, &json!({}), &secrets))
                .expect("ok")
                .is_none()
        );

        // Explicit enabled=false wins over valid config.
        let disabled = json!({
            "platforms": {
                "irc": {
                    "enabled": false,
                    "extra": {
                        "server": "irc.example.test",
                        "channel": "#hermes"
                    }
                }
            }
        });
        assert!(
            build(&boot(&profile, &disabled, &secrets))
                .expect("ok")
                .is_none()
        );

        // Partial config and enabled=true without both are errors.
        let only_server = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test"}}}});
        assert_eq!(
            build(&boot(&profile, &only_server, &secrets)).err(),
            Some(ERR_NOT_CONFIGURED)
        );
        let enabled_empty = json!({"platforms": {"irc": {"enabled": true}}});
        assert_eq!(
            build(&boot(&profile, &enabled_empty, &secrets)).err(),
            Some(ERR_NOT_CONFIGURED)
        );

        // Plaintext remote servers (including hostname `localhost`) are refused.
        for host in ["irc.example.test", "localhost"] {
            let cfg = json!({
                "platforms": {
                    "irc": {
                        "extra": {
                            "server": host,
                            "channel": "#hermes",
                            "use_tls": false
                        }
                    }
                }
            });
            assert_eq!(
                build(&boot(&profile, &cfg, &secrets)).err(),
                Some(ERR_PLAINTEXT_REMOTE),
                "host {host} must be refused without TLS"
            );
        }

        // Invalid routing tokens rejected.
        let bad_server =
            json!({"platforms": {"irc": {"extra": {"server": "a b", "channel": "#c"}}}});
        assert_eq!(
            build(&boot(&profile, &bad_server, &secrets)).err(),
            Some(ERR_SERVER)
        );
        let bad_chan = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test", "channel": "#c\r\nQUIT"}}}});
        assert_eq!(
            build(&boot(&profile, &bad_chan, &secrets)).err(),
            Some(ERR_CHANNEL)
        );
        let bad_nick = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test", "channel": "#c", "nickname": "bot\0x"}}}});
        assert_eq!(
            build(&boot(&profile, &bad_nick, &secrets)).err(),
            Some(ERR_NICKNAME)
        );

        // Invalid port, TLS flag, password, and max_message_length rejected.
        let bad_port = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test", "channel": "#c", "port": 0}}}});
        assert_eq!(
            build(&boot(&profile, &bad_port, &secrets)).err(),
            Some(ERR_PORT)
        );
        let bad_tls = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test", "channel": "#c", "use_tls": "maybe"}}}});
        assert_eq!(
            build(&boot(&profile, &bad_tls, &secrets)).err(),
            Some(ERR_TLS)
        );
        let bad_pw = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test", "channel": "#c", "server_password": "pw\r\nNICK evil"}}}});
        assert_eq!(
            build(&boot(&profile, &bad_pw, &secrets)).err(),
            Some(ERR_PASSWORD)
        );
        let bad_len = json!({"platforms": {"irc": {"extra": {"server": "irc.example.test", "channel": "#c", "max_message_length": 0}}}});
        assert_eq!(
            build(&boot(&profile, &bad_len, &secrets)).err(),
            Some(ERR_MAX_LEN)
        );

        // Valid TLS config with defaults: account excludes passwords; allowed_users lowercased.
        let valid = json!({
            "platforms": {
                "irc": {
                    "extra": {
                        "server": "irc.example.test",
                        "channel": "#hermes",
                        "server_password": "secret-server-value",
                        "nickserv_password": "secret-nickserv-value",
                        "allowed_users": ["Alice", "BoB"]
                    }
                }
            }
        });
        let binding = build(&boot(&profile, &valid, &secrets))
            .expect("ok")
            .expect("binding");
        assert_eq!(binding.account, "irc.example.test/#hermes/hermes-bot");
        assert!(!binding.account.contains("secret-server-value"));
        assert!(!binding.account.contains("secret-nickserv-value"));
        assert!(binding.webhook.is_none());
        assert_eq!(binding.reply, ReplyMode::Off);
        assert!(binding.admission.allowed_users.contains("alice"));
        assert!(binding.admission.allowed_users.contains("bob"));
    }
}
