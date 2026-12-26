//! Buzz platform factory: builds one profile's Buzz [`Binding`] over
//! the scoped external `buzz` CLI transport.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.buzz`) and
//! its isolated secrets are read — never the process environment or
//! another profile. `BUZZ_PRIVATE_KEY` and optional `BUZZ_AUTH_TAG` are
//! read strictly from `boot.secrets`, never from `config.yaml`.
//!
//! **Transport.** Only CLI polling (`auto` or `poll`, the default) is
//! supported; explicit `websocket` returns a fixed unsupported error.
//! Production builds always construct [`CommandBuzzTransport::scoped`].
//!
//! **Cursors.** Per-channel cursors persist privately (mode `0o600`) at
//! `<profile.home>/buzz-cursors-rs.json` via
//! [`hermes_config::atomic_write_with_mode`], advancing only through
//! durably settled contiguous prefixes.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use hermes_gateway::admission::PlatformAdmission;
use hermes_gateway::{Kind, PlatformAdapter, Route};
use hermes_platforms::buzz::{
    BuzzAdapter, BuzzCliTransport, BuzzConfig, BuzzCursorStore, BuzzPollOptions,
    CommandBuzzTransport, CursorPersistFn, PLATFORM, is_hex64,
};
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "buzz: profile name is invalid";
/// Enabled (or partially configured) without both relay URL and private key.
pub const ERR_NOT_CONFIGURED: &str =
    "buzz: configure relay_url (or BUZZ_RELAY_URL) and scoped BUZZ_PRIVATE_KEY";
/// The relay URL is refused (must be `wss://` or literal loopback `ws://`).
pub const ERR_RELAY_URL: &str = "buzz: relay_url must use wss:// or ws:// on a literal loopback IP without credentials or fragment";
/// `BUZZ_PRIVATE_KEY` is neither 64-hex nor a valid `nsec1` key.
pub const ERR_PRIVATE_KEY: &str = "buzz: BUZZ_PRIVATE_KEY must be 64-hex or a valid nsec1 key";
/// Explicit WebSocket transport was requested, which is unsupported here.
pub const ERR_WEBSOCKET_UNSUPPORTED: &str =
    "buzz: websocket transport is unsupported; use auto or poll";
/// Unrecognised `transport` / `BUZZ_TRANSPORT` mode.
pub const ERR_TRANSPORT_MODE: &str = "buzz: transport must be auto or poll";
/// `poll_interval` / `BUZZ_POLL_INTERVAL` is not a valid non-negative integer.
pub const ERR_POLL_INTERVAL: &str =
    "buzz: poll_interval must be a non-negative integer number of seconds";
/// A boolean setting is not a recognised flag.
pub const ERR_FLAG: &str = "buzz: boolean setting must be true or false";
/// `allowed_users` / `BUZZ_ALLOWED_USERS` contains a non-64-hex pubkey.
pub const ERR_ALLOWED_USER: &str = "buzz: allowed_users entries must be 64-hex pubkeys";
/// `self_pubkey` / `BUZZ_SELF_PUBKEY` is not a valid 64-hex pubkey.
pub const ERR_SELF_PUBKEY: &str = "buzz: self_pubkey must be a 64-hex pubkey";
/// `reply_to_mode` / `BUZZ_REPLY_TO_MODE` is not `first`, `all`, or `off`.
pub const ERR_REPLY_MODE: &str =
    "buzz: BUZZ_REPLY_TO_MODE or reply_to_mode must be first, all or off";
/// Existing cursor file cannot be read or parsed.
pub const ERR_CURSOR: &str = "buzz: cursor store could not be read or parsed";

const DEFAULT_CLI_PATH: &str = "buzz";
const DEFAULT_POLL_INTERVAL_SECS: u64 = 4;
const MIN_POLL_INTERVAL_SECS: u64 = 1;
const CURSOR_FILE_NAME: &str = "buzz-cursors-rs.json";
const BECH32_CHARSET: &[u8] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";

/// The registered [`super::Factory`]: build the scoped CLI Buzz adapter
/// and its single polling worker. No subprocess runs here.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    build_with_transport(boot, None)
}

#[cfg(test)]
pub(crate) fn build_with_cli(
    boot: &Boot<'_>,
    cli: Arc<dyn BuzzCliTransport>,
) -> Result<Option<Binding>, &'static str> {
    build_with_transport(boot, Some(cli))
}

fn build_with_transport(
    boot: &Boot<'_>,
    injected_cli: Option<Arc<dyn BuzzCliTransport>>,
) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }

    let section = section_of(boot);
    let extra = extra_of(boot);

    let relay_raw = setting(boot, PLATFORM, "relay_url", "BUZZ_RELAY_URL");
    // Credentials are strictly profile-scoped secrets, never config.yaml values.
    let private_key = secret_text(boot, "BUZZ_PRIVATE_KEY");
    let auth_tag = secret_text(boot, "BUZZ_AUTH_TAG");

    let has_relay = relay_raw.is_some();
    let has_key = private_key.is_some();
    if !(has_relay && has_key) {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if has_relay || has_key => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let relay_raw = relay_raw.ok_or(ERR_NOT_CONFIGURED)?;
    let private_key = private_key.ok_or(ERR_NOT_CONFIGURED)?;
    let relay_url = validate_relay_url(&relay_raw)?;
    if !is_valid_private_key(&private_key) {
        return Err(ERR_PRIVATE_KEY);
    }

    let transport_mode =
        setting(boot, PLATFORM, "transport", "BUZZ_TRANSPORT").unwrap_or_else(|| "auto".to_owned());
    match transport_mode.trim().to_ascii_lowercase().as_str() {
        "auto" | "poll" => {}
        "websocket" | "ws" => return Err(ERR_WEBSOCKET_UNSUPPORTED),
        _ => return Err(ERR_TRANSPORT_MODE),
    }

    let cli_path = setting(boot, PLATFORM, "cli_path", "BUZZ_CLI_PATH")
        .unwrap_or_else(|| DEFAULT_CLI_PATH.to_owned());
    let channels = list_setting(boot, extra, "channels", "BUZZ_CHANNELS");
    let mention_patterns = list_setting(boot, extra, "mention_patterns", "BUZZ_MENTION_PATTERNS");
    let poll_interval = poll_interval(boot, extra)?;
    let require_mention =
        flag_setting(boot, extra, "require_mention", "BUZZ_REQUIRE_MENTION", true)?;
    let allowed_users = allowed_users(boot, extra)?;
    let self_pubkey = match setting(boot, PLATFORM, "self_pubkey", "BUZZ_SELF_PUBKEY") {
        Some(pk) => {
            if !is_hex64(&pk) {
                return Err(ERR_SELF_PUBKEY);
            }
            Some(pk.to_ascii_lowercase())
        }
        None => None,
    };

    let mut reply = reply_mode(boot, section, extra)?;
    if optional_reply_in_thread(boot, section, extra)? == Some(false) {
        reply = ReplyMode::Off;
    }

    let home = setting(boot, PLATFORM, "home_channel", "BUZZ_HOME_CHANNEL").map(|chat| Route {
        chat,
        kind: Kind::Group,
        thread: None,
        scope: None,
    });

    let has_allowlist =
        !allowed_users.is_empty() || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let normalized_relay = format!(
        "{}{}",
        relay_url.origin().ascii_serialization(),
        relay_url.path().trim_end_matches('/')
    );
    let account = match &self_pubkey {
        Some(pk) => format!("{normalized_relay}#{pk}"),
        None => normalized_relay,
    };

    let cursor_path = boot.profile.home.join(CURSOR_FILE_NAME);
    let initial_cursors = load_cursors(&cursor_path)?;
    let persist_path = cursor_path.clone();
    let persist_cursors: CursorPersistFn = Arc::new(move |json: &str| {
        hermes_config::atomic_write_with_mode(&persist_path, json.as_bytes(), 0o600)
            .map_err(|_| "failed to persist buzz cursors".to_owned())
    });

    let cli: Arc<dyn BuzzCliTransport> = match injected_cli {
        Some(fake) => fake,
        None => Arc::new(CommandBuzzTransport::scoped(
            cli_path.clone(),
            relay_url.as_str().to_owned(),
            private_key,
            auth_tag,
        )),
    };

    let config = BuzzConfig {
        cli_path: Some(cli_path),
        self_pubkey: self_pubkey.clone(),
        reply_to_mode: reply_mode_str(reply).to_owned(),
    };
    let options = BuzzPollOptions {
        channels,
        poll_interval,
        require_mention,
        mention_patterns,
        self_pubkey,
        initial_cursors,
        persist_cursors: Some(persist_cursors),
    };
    let inner = Arc::new(BuzzAdapter::new(cli, config).with_poll_options(options));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_poll_loop().await })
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
        home,
        require_mention,
        group_users: HashSet::new(),
        dm,
        reply,
    }))
}

fn section_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config.get("platforms")?.get(PLATFORM)?.as_object()
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    section_of(boot)?.get("extra")?.as_object()
}

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(ToOwned::to_owned)
}

fn validate_relay_url(raw: &str) -> Result<reqwest::Url, &'static str> {
    if raw.is_empty() || raw.bytes().any(|b| b <= b' ' || b == 0x7f || b == b'\\') {
        return Err(ERR_RELAY_URL);
    }
    let url = reqwest::Url::parse(raw).map_err(|_| ERR_RELAY_URL)?;
    if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
        return Err(ERR_RELAY_URL);
    }
    if url.port() == Some(0) {
        return Err(ERR_RELAY_URL);
    }
    let host = url.host_str().ok_or(ERR_RELAY_URL)?;
    if host.is_empty() {
        return Err(ERR_RELAY_URL);
    }
    match url.scheme() {
        "wss" => Ok(url),
        "ws" if is_literal_loopback(host) => Ok(url),
        _ => Err(ERR_RELAY_URL),
    }
}

fn is_literal_loopback(host: &str) -> bool {
    host.trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn is_valid_private_key(key: &str) -> bool {
    if is_hex64(key) {
        return true;
    }
    key.strip_prefix("nsec1")
        .is_some_and(|rest| rest.len() == 58 && rest.bytes().all(|b| BECH32_CHARSET.contains(&b)))
}

fn list_setting(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> Vec<String> {
    if let Some(raw) = secret_text(boot, env) {
        return split_list(&raw);
    }
    match extra.and_then(|e| e.get(key)) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        Some(Value::String(raw)) => split_list(raw),
        _ => Vec::new(),
    }
}

fn split_list(raw: &str) -> Vec<String> {
    raw.split([',', ';', ' ', '\t', '\n', '\r'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn allowed_users(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<HashSet<String>, &'static str> {
    let raw = list_setting(boot, extra, "allowed_users", "BUZZ_ALLOWED_USERS");
    let mut out = HashSet::with_capacity(raw.len());
    for entry in raw {
        if !is_hex64(&entry) {
            return Err(ERR_ALLOWED_USER);
        }
        out.insert(entry.to_ascii_lowercase());
    }
    Ok(out)
}

fn poll_interval(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<Duration, &'static str> {
    let raw_secs: u64 = if let Some(raw) = secret_text(boot, "BUZZ_POLL_INTERVAL") {
        raw.parse::<u64>().map_err(|_| ERR_POLL_INTERVAL)?
    } else if let Some(value) = extra
        .and_then(|e| e.get("poll_interval"))
        .filter(|v| !v.is_null())
    {
        match value {
            Value::Number(n) => n.as_u64().ok_or(ERR_POLL_INTERVAL)?,
            Value::String(s) => s.trim().parse::<u64>().map_err(|_| ERR_POLL_INTERVAL)?,
            _ => return Err(ERR_POLL_INTERVAL),
        }
    } else {
        DEFAULT_POLL_INTERVAL_SECS
    };
    Ok(Duration::from_secs(raw_secs.max(MIN_POLL_INTERVAL_SECS)))
}

fn flag_setting(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    default: bool,
) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, env) {
        return parse_flag(&raw).ok_or(ERR_FLAG);
    }
    match extra.and_then(|e| e.get(key)) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_FLAG),
        Some(_) => Err(ERR_FLAG),
    }
}

fn optional_reply_in_thread(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
    extra: Option<&Map<String, Value>>,
) -> Result<Option<bool>, &'static str> {
    if let Some(raw) = secret_text(boot, "BUZZ_REPLY_IN_THREAD") {
        return parse_flag(&raw).map(Some).ok_or(ERR_FLAG);
    }
    let val = extra
        .and_then(|e| e.get("reply_in_thread"))
        .or_else(|| section.and_then(|s| s.get("reply_in_thread")));
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(on)) => Ok(Some(*on)),
        Some(Value::String(raw)) => parse_flag(raw).map(Some).ok_or(ERR_FLAG),
        Some(_) => Err(ERR_FLAG),
    }
}

fn reply_mode(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
    extra: Option<&Map<String, Value>>,
) -> Result<ReplyMode, &'static str> {
    let raw = match secret_text(boot, "BUZZ_REPLY_TO_MODE") {
        Some(env) => env,
        None => {
            let val = section
                .and_then(|s| s.get("reply_to_mode"))
                .or_else(|| extra.and_then(|e| e.get("reply_to_mode")));
            match val {
                None | Some(Value::Null) => return Ok(ReplyMode::First),
                Some(Value::Bool(false)) => return Ok(ReplyMode::Off),
                Some(Value::String(s)) => s.clone(),
                Some(_) => return Err(ERR_REPLY_MODE),
            }
        }
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "first" => Ok(ReplyMode::First),
        "all" => Ok(ReplyMode::All),
        "off" => Ok(ReplyMode::Off),
        _ => Err(ERR_REPLY_MODE),
    }
}

fn reply_mode_str(mode: ReplyMode) -> &'static str {
    match mode {
        ReplyMode::First => "first",
        ReplyMode::All => "all",
        ReplyMode::Off => "off",
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn load_cursors(path: &std::path::Path) -> Result<BuzzCursorStore, &'static str> {
    match std::fs::read_to_string(path) {
        Ok(contents) => BuzzCursorStore::from_json(&contents).map_err(|_| ERR_CURSOR),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(BuzzCursorStore::default()),
        Err(_) => Err(ERR_CURSOR),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, OutboundMessage};
    use hermes_platforms::buzz::{BuzzCliTransport, CliOutput};
    use serde_json::{Value, json};

    use super::{
        CURSOR_FILE_NAME, ERR_ALLOWED_USER, ERR_NOT_CONFIGURED, ERR_RELAY_URL,
        ERR_WEBSOCKET_UNSUPPORTED, build, build_with_cli,
    };
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{Boot, ReplyMode};

    fn profile(home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn secrets_with(pairs: &[(&str, &str)]) -> ProfileSecrets {
        let snap = ProcessEnvSnapshot::from_vars(pairs.iter().copied());
        ProfileSecrets::load(&snap, Path::new("/nonexistent/buzz-test-home"), None)
    }

    struct ScriptedBuzzCli {
        calls: Mutex<Vec<(Vec<String>, String)>>,
        bot_pubkey: String,
        channels_json: String,
        seed_events: String,
        poll_events: String,
    }

    impl ScriptedBuzzCli {
        fn calls(&self) -> Vec<(Vec<String>, String)> {
            self.calls.lock().expect("calls lock").clone()
        }
    }

    #[async_trait]
    impl BuzzCliTransport for ScriptedBuzzCli {
        async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String> {
            self.calls
                .lock()
                .expect("calls lock")
                .push((args.to_vec(), stdin.to_owned()));
            let out = match args.first().map(String::as_str) {
                Some("users") => format!(r#"{{"pubkey":"{}"}}"#, self.bot_pubkey),
                Some("channels") => self.channels_json.clone(),
                Some("messages") if args.get(1).map(String::as_str) == Some("get") => {
                    if args.iter().any(|a| a == "--since") {
                        self.poll_events.clone()
                    } else {
                        self.seed_events.clone()
                    }
                }
                Some("messages") if args.get(1).map(String::as_str) == Some("send") => {
                    r#"{"accepted":true,"event_id":"reply-evt-1"}"#.to_owned()
                }
                _ => "[]".to_owned(),
            };
            Ok(CliOutput {
                code: 0,
                stdout: out,
                stderr: String::new(),
            })
        }
    }

    #[tokio::test]
    async fn buzz_polls_sends_and_persists_same_second_ids() {
        let home = tempfile::tempdir().expect("profile home");
        let prof = profile(home.path());
        let bot_pk = "a".repeat(64);
        let user_pk = "b".repeat(64);
        let priv_key = "1".repeat(64);
        let seed_id = "0".repeat(64);
        let ev1_id = "2".repeat(64);
        let echo_id = "3".repeat(64);
        let ev2_id = "4".repeat(64);

        let config = json!({
            "platforms": {
                "buzz": {
                    "extra": {
                        "relay_url": "wss://relay.example.invalid",
                        "poll_interval": 1,
                        "require_mention": true,
                        "allowed_users": [user_pk.to_ascii_uppercase()]
                    }
                }
            }
        });
        let secrets = secrets_with(&[("BUZZ_PRIVATE_KEY", &priv_key)]);
        let boot = Boot {
            profile: &prof,
            config: &config,
            secrets: &secrets,
        };

        let seed_events = json!([
            {
                "id": seed_id,
                "pubkey": user_pk,
                "kind": 9,
                "created_at": 100,
                "content": "history before start",
                "tags": [["p", bot_pk]]
            }
        ])
        .to_string();
        let poll_events = json!([
            {
                "id": ev2_id,
                "pubkey": user_pk,
                "kind": 9,
                "created_at": 101,
                "content": "second user event",
                "tags": [["p", bot_pk]]
            },
            {
                "id": echo_id,
                "pubkey": bot_pk,
                "kind": 9,
                "created_at": 101,
                "content": "bot echo"
            },
            {
                "id": ev1_id,
                "pubkey": user_pk,
                "kind": 9,
                "created_at": 101,
                "content": "first user event",
                "tags": [["p", bot_pk]]
            }
        ])
        .to_string();
        let channels_json = json!([{"id": "chan-1", "is_dm": false}]).to_string();

        let cli = Arc::new(ScriptedBuzzCli {
            calls: Mutex::new(Vec::new()),
            bot_pubkey: bot_pk.clone(),
            channels_json: channels_json.clone(),
            seed_events,
            poll_events: poll_events.clone(),
        });

        let binding = build_with_cli(&boot, cli.clone())
            .expect("factory ok")
            .expect("buzz enabled");
        assert!(binding.webhook.is_none());
        assert_eq!(binding.reply, ReplyMode::First);
        assert!(binding.admission.allowed_users.contains(&user_pk));

        binding.adapter.start().await.expect("start ok");
        let first = tokio::time::timeout(Duration::from_secs(5), binding.adapter.next_event())
            .await
            .expect("first event in time")
            .expect("first event");
        let second = tokio::time::timeout(Duration::from_secs(5), binding.adapter.next_event())
            .await
            .expect("second event in time")
            .expect("second event");

        // Ordered by (created_at, id); seed event and echo skipped.
        assert_eq!(first.event_id, ev1_id);
        assert_eq!(first.route.kind, Kind::Group);
        assert_eq!(first.route.chat, "chan-1");
        assert_eq!(second.event_id, ev2_id);

        // One reply anchored to original event id via --reply-to.
        let receipt = binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "chan-1".to_owned(),
                text: "reply text".to_owned(),
                reply_to: Some(first.event_id.clone()),
            })
            .await
            .expect("send ok");
        assert_eq!(receipt, "reply-evt-1");

        // Settle both delivered events so the contiguous prefix persists.
        binding.adapter.settled(&first.event_id, true).await;
        binding.adapter.settled(&second.event_id, true).await;
        binding.adapter.shutdown().await;

        let calls = cli.calls();
        let send_call = calls
            .iter()
            .find(|(args, _)| {
                args.first().map(String::as_str) == Some("messages")
                    && args.get(1).map(String::as_str) == Some("send")
            })
            .expect("send call recorded");
        assert_eq!(
            send_call.0,
            vec![
                "messages",
                "send",
                "--channel",
                "chan-1",
                "--content",
                "-",
                "--reply-to",
                &ev1_id
            ]
        );
        assert_eq!(send_call.1, "reply text");

        let cursor_path = home.path().join(CURSOR_FILE_NAME);
        let raw_cursor = std::fs::read_to_string(&cursor_path).expect("cursor file exists");
        let cursor_val = serde_json::from_str::<Value>(&raw_cursor).expect("valid cursor json");
        assert_eq!(cursor_val["chan-1"]["last_ts"], 101);
        let seen = cursor_val["chan-1"]["seen"].as_array().expect("seen array");
        assert!(seen.iter().any(|v| v.as_str() == Some(ev1_id.as_str())));
        assert!(seen.iter().any(|v| v.as_str() == Some(echo_id.as_str())));
        assert!(seen.iter().any(|v| v.as_str() == Some(ev2_id.as_str())));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&cursor_path)
                .expect("cursor metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "cursor file must be private 0o600");
        }

        // Restart with the persisted cursor and repeat one event at second 101: zero replays.
        let cli_restart = Arc::new(ScriptedBuzzCli {
            calls: Mutex::new(Vec::new()),
            bot_pubkey: bot_pk,
            channels_json,
            seed_events: "[]".to_owned(),
            poll_events: json!([
                {
                    "id": ev1_id,
                    "pubkey": user_pk,
                    "kind": 9,
                    "created_at": 101,
                    "content": "replayed event",
                    "tags": [["p", "a".repeat(64)]]
                }
            ])
            .to_string(),
        });
        let binding2 = build_with_cli(&boot, cli_restart.clone())
            .expect("restart factory ok")
            .expect("buzz enabled");
        binding2.adapter.start().await.expect("restart start ok");
        let replayed =
            tokio::time::timeout(Duration::from_millis(300), binding2.adapter.next_event()).await;
        assert!(
            replayed.is_err(),
            "restarted adapter must not replay persisted events"
        );
        binding2.adapter.shutdown().await;

        let restart_calls = cli_restart.calls();
        assert!(
            restart_calls
                .iter()
                .filter(|(args, _)| args.first().map(String::as_str) == Some("messages"))
                .all(|(args, _)| args.iter().any(|a| a == "--since")),
            "restart must restore cursor and poll with --since, never re-seed"
        );
    }

    #[test]
    fn buzz_validates_settings_and_ignores_config_private_key() {
        let home = tempfile::tempdir().expect("profile home");
        let prof = profile(home.path());
        let priv_key = "1".repeat(64);
        let pub_pk = "c".repeat(64);

        // private_key in config.yaml is ignored; without scoped BUZZ_PRIVATE_KEY it errors.
        let cfg_key = json!({
            "platforms": {
                "buzz": {
                    "extra": {
                        "relay_url": "wss://relay.example.invalid",
                        "private_key": priv_key
                    }
                }
            }
        });
        let empty_secrets = secrets_with(&[]);
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &cfg_key,
                secrets: &empty_secrets,
            })
            .err(),
            Some(ERR_NOT_CONFIGURED)
        );

        // Remote ws:// is refused.
        let remote_ws = json!({
            "platforms": {
                "buzz": { "extra": { "relay_url": "ws://relay.example.invalid" } }
            }
        });
        let scoped = secrets_with(&[("BUZZ_PRIVATE_KEY", &priv_key)]);
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &remote_ws,
                secrets: &scoped,
            })
            .err(),
            Some(ERR_RELAY_URL)
        );

        // Explicit websocket transport is refused.
        let ws_mode = json!({
            "platforms": {
                "buzz": {
                    "extra": {
                        "relay_url": "wss://relay.example.invalid",
                        "transport": "websocket"
                    }
                }
            }
        });
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &ws_mode,
                secrets: &scoped,
            })
            .err(),
            Some(ERR_WEBSOCKET_UNSUPPORTED)
        );

        // Non-64-hex allowed_users entry is refused.
        let bad_user = json!({
            "platforms": {
                "buzz": {
                    "extra": {
                        "relay_url": "wss://relay.example.invalid",
                        "allowed_users": ["npub1nothex"]
                    }
                }
            }
        });
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &bad_user,
                secrets: &scoped,
            })
            .err(),
            Some(ERR_ALLOWED_USER)
        );

        // Loopback ws:// allowed; reply_in_thread=false overrides reply_to_mode=all; account carries self_pubkey.
        let ok_cfg = json!({
            "platforms": {
                "buzz": {
                    "reply_to_mode": "all",
                    "extra": {
                        "relay_url": "ws://127.0.0.1:8080/buzz",
                        "reply_in_thread": false,
                        "self_pubkey": pub_pk
                    }
                }
            }
        });
        let binding = build(&Boot {
            profile: &prof,
            config: &ok_cfg,
            secrets: &scoped,
        })
        .expect("valid loopback config")
        .expect("enabled");
        assert_eq!(binding.reply, ReplyMode::Off);
        assert_eq!(
            binding.account,
            format!("ws://127.0.0.1:8080/buzz#{pub_pk}")
        );
        assert!(binding.webhook.is_none());
    }
}
