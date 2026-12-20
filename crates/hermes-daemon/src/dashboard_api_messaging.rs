//! Messaging channels + DM pairing dashboard APIs (fan-out package P4).
//!
//! Mirrors the Python `web_routers/messaging.py`,
//! `web_routers/messaging_relay.py` shapes (see
//! `~/projects/hermes-agent/web/src/lib/api-messaging.ts` and
//! `api-whatsapp.ts`) over this profile's own files only:
//! - `.env` presence decides `configured` (never another profile's env,
//!   never the daemon process env);
//! - `config.yaml` `platforms.<id>.enabled` / `home_channel` decides
//!   enablement, mirroring Python `_platform_enablement`;
//! - runtime `state` comes from [`crate::state::RuntimeState`]'s own
//!   platform map (the Rust gateway's verdict), falling back to
//!   `pending_restart` / `gateway_stopped` like Python;
//! - DM pairing uses the Python `gateway/pairing.py` store layout and
//!   fields under `<home>/platforms/pairing/`
//!   (`{platform}-pending.json`, `{platform}-approved.json`,
//!   `_rate_limits.json`), written atomically (temp + rename, 0600);
//! - Telegram onboarding performs the pure token-validation step the
//!   Python QR flow replaces with a setup-service pairing: `getMe`
//!   against the Bot API (base URL injectable for tests, 5 s timeout);
//! - WhatsApp onboarding reports an already-linked Baileys session
//!   (`creds.json`) exactly like Python; the QR pairing subprocess
//!   itself is not spawned by the Rust daemon (structured error).
//!
//! The platform registry below is the static catalog of the adapters
//! that exist in this workspace: the fourteen `hermes-platforms`
//! adapters plus `hermes-telegram` / `hermes-discord` /
//! `hermes-slack` / `hermes-matrix` and WhatsApp (Baileys). Required
//! env vars are each adapter's `from_env` contract as read in its
//! crate source.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use hermes_agent::turn_factory::{MESSAGING_ENV_KEYS, ProcessEnvSnapshot, ProfileSecrets};
use hermes_gateway::admission::parse_allowlist;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::chat_access::DmRule;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};
use crate::dashboard_api::{DashboardState, iso_from_unix, parse_query, profile_home};
use crate::dashboard_api_models::lock_profile_config;
use crate::platforms::{Binding, Boot, isolated_secrets, telegram};

type ApiResult<T> = Result<T, Response>;

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

// ---- local profile file helpers (own home only) ---------------------------

fn env_path_of(home: &Path) -> PathBuf {
    home.join(".env")
}

fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

/// Read the profile's own `.env` (same parsing as `dashboard_api`).
pub(crate) fn read_env_file(home: &Path) -> BTreeMap<String, String> {
    let Ok(text) = std::fs::read_to_string(env_path_of(home)) else {
        return BTreeMap::new();
    };
    parse_env_text(&text)
}

/// Parse `.env` text into a key/value map (same rules as `read_env_file`).
fn parse_env_text(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim().trim_start_matches("export ").trim();
        if key.is_empty() {
            continue;
        }
        let mut value = value.trim().to_owned();
        if value.len() >= 2
            && ((value.starts_with('"') && value.ends_with('"'))
                || (value.starts_with('\'') && value.ends_with('\'')))
        {
            value = value[1..value.len() - 1].to_owned();
        }
        out.insert(key.to_owned(), value);
    }
    out
}

fn atomic_write_mode(path: &Path, bytes: &[u8], mode: Option<u32>) -> ApiResult<()> {
    let result = match mode {
        Some(mode) => hermes_config::atomic_write_with_mode(path, bytes, mode),
        None => hermes_config::atomic_write_preserving_mode(path, bytes, 0o644),
    };
    result.map_err(|e| server_err(e.to_string()))
}

/// `.env` write for callers already holding the config write lock
/// across their read–modify–write (the lock is not re-entrant).
fn write_env_file_locked(home: &Path, values: &BTreeMap<String, String>) -> ApiResult<()> {
    let mut text = String::new();
    for (key, value) in values {
        text.push_str(&format!("{key}={value}\n"));
    }
    hermes_config::atomic_write_preserving_mode(&env_path_of(home), text.as_bytes(), 0o600)
        .map_err(|e| server_err(e.to_string()))
}

/// Raw profile config as a JSON object (missing file = empty object).
pub(crate) fn read_config_object(home: &Path) -> ApiResult<Map<String, Value>> {
    match std::fs::read_to_string(config_path_of(home)) {
        Ok(text) if !text.trim().is_empty() => {
            match hermes_yaml::parse_yaml_to_value(&text)
                .map_err(|e| server_err(format!("config.yaml parse: {e}")))?
            {
                Value::Object(map) => Ok(map),
                _ => Ok(Map::new()),
            }
        }
        Ok(_) => Ok(Map::new()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
        Err(e) => Err(server_err(format!("config.yaml read: {e}"))),
    }
}

fn write_config_object_locked(home: &Path, map: &Map<String, Value>) -> Result<(), String> {
    let yaml_text = hermes_yaml::emit_yaml(&Value::Object(map.clone()))
        .map_err(|e| format!("config.yaml emit: {e}"))?;
    hermes_config::atomic_write_config_file(&config_path_of(home), yaml_text.as_bytes())
        .map_err(|e| e.to_string())
}

/// Set `platforms.<id>.enabled` on an in-memory config object.
fn put_platform_enabled(config: &mut Map<String, Value>, id: &str, enabled: bool) {
    let platforms = config
        .entry("platforms".to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if !platforms.is_object() {
        *platforms = Value::Object(Map::new());
    }
    let entry = platforms
        .as_object_mut()
        .expect("platforms just ensured object")
        .entry(id.to_owned())
        .or_insert_with(|| Value::Object(Map::new()));
    if !entry.is_object() {
        *entry = Value::Object(Map::new());
    }
    entry
        .as_object_mut()
        .expect("platform entry just ensured object")
        .insert("enabled".to_owned(), json!(enabled));
}

/// Save one platform's `.env` values and, when `enabled` is `Some`,
/// its `platforms.<id>.enabled` flag as a single journaled pair: both
/// files publish together or neither does, so a `config.yaml` failure
/// never leaves a half-applied `.env` behind. Removes apply before
/// updates. A value holding CR, LF or NUL is a 400 naming no value.
/// With `enabled: None` only `.env` is written and `config.yaml` is
/// never touched.
fn save_platform_settings(
    home: &Path,
    id: &str,
    enabled: Option<bool>,
    updates: &[(&str, &str)],
    removes: &[&str],
) -> ApiResult<()> {
    for (_, value) in updates {
        if value.contains(['\r', '\n', '\0']) {
            return Err(bad("Environment values must be single-line strings."));
        }
    }
    let lock = lock_profile_config(home)?;
    let env_path = env_path_of(home);
    let config_path = config_path_of(home);
    let env_before = match std::fs::read_to_string(&env_path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(server_err(format!(".env read: {e}"))),
    };
    let mut env = parse_env_text(env_before.as_deref().unwrap_or_default());
    for key in removes {
        env.remove(*key);
    }
    for (key, value) in updates {
        env.insert((*key).to_owned(), (*value).to_owned());
    }
    let mut env_text = String::new();
    for (key, value) in &env {
        env_text.push_str(&format!("{key}={value}\n"));
    }
    let Some(want_enabled) = enabled else {
        return write_env_file_locked(home, &env);
    };
    let mut config = read_config_object(home)?;
    put_platform_enabled(&mut config, id, want_enabled);
    let yaml_text = hermes_yaml::emit_yaml(&Value::Object(config))
        .map_err(|e| server_err(format!("config.yaml emit: {e}")))?;
    let env_mode = hermes_config::config_mode_for_write(&env_path);
    let config_mode = hermes_config::config_mode_for_write(&config_path);
    lock.publish_aux_pair_with_modes(
        env_text.as_bytes(),
        yaml_text.as_bytes(),
        env_mode,
        config_mode,
    )
    .map_err(|e| server_err(e.to_string()))
}

pub(crate) fn platform_config(
    config: &Map<String, Value>,
    platform_id: &str,
) -> Map<String, Value> {
    match config
        .get("platforms")
        .and_then(Value::as_object)
        .and_then(|p| p.get(platform_id))
    {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    }
}

// ---- platform registry (static catalog of this workspace's adapters) -----

/// Ids of the adapters in the static catalog, in registry order. The
/// kanban home-channel routes use it to know which platforms may carry
/// a `<PLATFORM>_HOME_CHANNEL` variable in the profile `.env`.
pub(crate) fn registry_platform_ids() -> impl Iterator<Item = &'static str> {
    PLATFORMS.iter().map(|def| def.id)
}

/// One env var declared by a platform card. `password` mirrors the
/// Python card metadata (`is_password`); allowlists are detected by
/// the `_ALLOWED...` suffix rule, as in Python `_ALLOWLIST_KEY_RE`.
struct EnvVarDef {
    key: &'static str,
    description: &'static str,
    prompt: &'static str,
    password: bool,
    advanced: bool,
}

struct PlatformDef {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    docs_url: &'static str,
    required_env: &'static [&'static str],
    env_vars: &'static [EnvVarDef],
}

const fn ev(
    key: &'static str,
    description: &'static str,
    prompt: &'static str,
    password: bool,
) -> EnvVarDef {
    EnvVarDef {
        key,
        description,
        prompt,
        password,
        advanced: false,
    }
}

const fn ev_adv(key: &'static str, description: &'static str, prompt: &'static str) -> EnvVarDef {
    EnvVarDef {
        key,
        description,
        prompt,
        password: false,
        advanced: true,
    }
}

/// Registry order follows Python `_PLATFORM_ORDER` first, then the
/// remaining adapters alphabetically (Python's fallback sort).
static PLATFORMS: &[PlatformDef] = &[
    PlatformDef {
        id: "telegram",
        name: "Telegram",
        description: "Telegram bot via the Bot API (long polling).",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/telegram/",
        required_env: &["TELEGRAM_BOT_TOKEN"],
        env_vars: &[
            ev(
                "TELEGRAM_BOT_TOKEN",
                "Telegram bot token from BotFather",
                "Bot token",
                true,
            ),
            ev(
                "TELEGRAM_ALLOWED_USERS",
                "Comma-separated Telegram user IDs allowed to use the bot",
                "Allowed users",
                false,
            ),
            ev(
                "TELEGRAM_ALLOW_ALL_USERS",
                "Allow any Telegram user to use the bot",
                "Allow all users",
                false,
            ),
            ev_adv(
                "TELEGRAM_HOME_CHANNEL",
                "Telegram chat ID for proactive messages",
                "Home channel",
            ),
            ev_adv(
                "TELEGRAM_HOME_CHANNEL_NAME",
                "Display name for the Telegram home channel",
                "Home channel name",
            ),
        ],
    },
    PlatformDef {
        id: "discord",
        name: "Discord",
        description: "Discord bot over the gateway websocket and REST API.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/discord/",
        required_env: &["DISCORD_BOT_TOKEN"],
        env_vars: &[
            ev("DISCORD_BOT_TOKEN", "Discord bot token", "Bot token", true),
            ev(
                "DISCORD_ALLOWED_USERS",
                "Comma-separated Discord user IDs allowed to use the bot",
                "Allowed users",
                false,
            ),
            ev(
                "DISCORD_ALLOW_ALL_USERS",
                "Allow any Discord user to use the bot",
                "Allow all users",
                false,
            ),
            ev_adv(
                "DISCORD_HOME_CHANNEL",
                "Discord channel ID for proactive messages",
                "Home channel",
            ),
            ev_adv(
                "DISCORD_HOME_CHANNEL_NAME",
                "Display name for the Discord home channel",
                "Home channel name",
            ),
        ],
    },
    PlatformDef {
        id: "slack",
        name: "Slack",
        description: "Slack bot over Socket Mode.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/slack/",
        required_env: &["SLACK_BOT_TOKEN", "SLACK_APP_TOKEN"],
        env_vars: &[
            ev(
                "SLACK_BOT_TOKEN",
                "Slack bot token (xoxb-...)",
                "Bot token",
                true,
            ),
            ev(
                "SLACK_APP_TOKEN",
                "Slack app-level token (xapp-...)",
                "App token",
                true,
            ),
            ev(
                "SLACK_ALLOWED_USERS",
                "Comma-separated Slack user IDs allowed to use the bot",
                "Allowed users",
                false,
            ),
            ev(
                "SLACK_ALLOW_ALL_USERS",
                "Allow any Slack user to use the bot",
                "Allow all users",
                false,
            ),
            ev_adv(
                "SLACK_HOME_CHANNEL",
                "Slack channel ID for proactive messages",
                "Home channel",
            ),
            ev_adv(
                "SLACK_HOME_CHANNEL_NAME",
                "Display name for the Slack home channel",
                "Home channel name",
            ),
        ],
    },
    PlatformDef {
        id: "mattermost",
        name: "Mattermost",
        description: "Mattermost bot via the REST API.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/mattermost/",
        required_env: &["MATTERMOST_URL", "MATTERMOST_TOKEN"],
        env_vars: &[
            ev(
                "MATTERMOST_URL",
                "Mattermost server base URL",
                "Server URL",
                false,
            ),
            ev(
                "MATTERMOST_TOKEN",
                "Mattermost bot token",
                "Bot token",
                true,
            ),
            ev(
                "MATTERMOST_ALLOWED_USERS",
                "Comma-separated Mattermost user IDs allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "matrix",
        name: "Matrix",
        description: "Matrix bot over the Client-Server API.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/matrix/",
        required_env: &["MATRIX_HOMESERVER", "MATRIX_ACCESS_TOKEN"],
        env_vars: &[
            ev(
                "MATRIX_HOMESERVER",
                "Matrix homeserver URL",
                "Homeserver URL",
                false,
            ),
            ev(
                "MATRIX_HOMESERVER_URL",
                "Matrix homeserver URL (alias)",
                "Homeserver URL",
                false,
            ),
            ev(
                "MATRIX_ACCESS_TOKEN",
                "Matrix access token",
                "Access token",
                true,
            ),
            ev(
                "MATRIX_PASSWORD",
                "Matrix account password",
                "Password",
                true,
            ),
            ev(
                "MATRIX_USER_ID",
                "Matrix user ID (@bot:server)",
                "User ID",
                false,
            ),
            ev(
                "MATRIX_ALLOWED_USERS",
                "Comma-separated Matrix user IDs allowed to use the bot",
                "Allowed users",
                false,
            ),
            ev_adv(
                "MATRIX_ALLOWED_ROOMS",
                "Comma-separated Matrix room IDs allowed beyond DMs",
                "Allowed rooms",
            ),
        ],
    },
    PlatformDef {
        id: "whatsapp",
        name: "WhatsApp",
        description: "WhatsApp via the Baileys bridge (linked-device session).",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/whatsapp/",
        required_env: &[],
        env_vars: &[
            ev_adv(
                "WHATSAPP_ENABLED",
                "Enable the WhatsApp gateway adapter",
                "Enable WhatsApp",
            ),
            ev_adv(
                "WHATSAPP_MODE",
                "WhatsApp bridge mode (bot or self-chat)",
                "WhatsApp mode",
            ),
            ev_adv(
                "WHATSAPP_DM_POLICY",
                "How WhatsApp direct messages are authorized",
                "WhatsApp DM policy",
            ),
            ev(
                "WHATSAPP_ALLOWED_USERS",
                "Comma-separated WhatsApp users allowed to use the bot",
                "Allowed WhatsApp users",
                false,
            ),
            ev(
                "WHATSAPP_ALLOW_ALL_USERS",
                "Allow any WhatsApp user to use the bot",
                "Allow all users",
                false,
            ),
            ev_adv(
                "WHATSAPP_HOME_CHANNEL",
                "WhatsApp chat ID for proactive messages",
                "Home channel",
            ),
            ev_adv(
                "WHATSAPP_HOME_CHANNEL_NAME",
                "Display name for the WhatsApp home channel",
                "Home channel name",
            ),
        ],
    },
    PlatformDef {
        id: "signal",
        name: "Signal",
        description: "Signal via the signal-cli REST bridge.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/signal/",
        required_env: &["SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT"],
        env_vars: &[
            ev(
                "SIGNAL_HTTP_URL",
                "signal-cli REST API base URL, e.g. http://127.0.0.1:8080",
                "Signal bridge URL",
                false,
            ),
            ev(
                "SIGNAL_SIDECAR_URL",
                "signal-cli REST API base URL (sidecar alias)",
                "Signal sidecar URL",
                false,
            ),
            ev(
                "SIGNAL_ACCOUNT",
                "Signal account phone number registered with the bridge",
                "Signal account",
                false,
            ),
            ev(
                "SIGNAL_ALLOWED_USERS",
                "Comma-separated Signal users allowed to use the bot",
                "Allowed Signal users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "bluebubbles",
        name: "BlueBubbles",
        description: "iMessage via a BlueBubbles server.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/bluebubbles/",
        required_env: &["BLUEBUBBLES_SERVER_URL", "BLUEBUBBLES_PASSWORD"],
        env_vars: &[
            ev(
                "BLUEBUBBLES_SERVER_URL",
                "BlueBubbles server base URL",
                "Server URL",
                false,
            ),
            ev(
                "BLUEBUBBLES_PASSWORD",
                "BlueBubbles server password",
                "Server password",
                true,
            ),
            ev(
                "BLUEBUBBLES_ALLOWED_USERS",
                "Comma-separated iMessage users allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "email",
        name: "Email",
        description: "Email gateway over IMAP/SMTP.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/email/",
        required_env: &["EMAIL_ADDRESS"],
        env_vars: &[
            ev(
                "EMAIL_ADDRESS",
                "Email address to send and receive from",
                "Email address",
                false,
            ),
            ev(
                "EMAIL_PASSWORD",
                "Email account password or app password",
                "Email password",
                true,
            ),
            ev(
                "EMAIL_IMAP_HOST",
                "IMAP server host (e.g. imap.gmail.com)",
                "IMAP host",
                false,
            ),
            ev(
                "EMAIL_SMTP_HOST",
                "SMTP server host (e.g. smtp.gmail.com)",
                "SMTP host",
                false,
            ),
            ev(
                "EMAIL_ALLOWED_USERS",
                "Comma-separated email senders allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "sms",
        name: "SMS",
        description: "SMS via Twilio.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/sms/",
        required_env: &[
            "TWILIO_ACCOUNT_SID",
            "TWILIO_AUTH_TOKEN",
            "TWILIO_PHONE_NUMBER",
        ],
        env_vars: &[
            ev(
                "TWILIO_ACCOUNT_SID",
                "Twilio Account SID",
                "Twilio Account SID",
                false,
            ),
            ev(
                "TWILIO_AUTH_TOKEN",
                "Twilio Auth Token",
                "Twilio Auth Token",
                true,
            ),
            ev(
                "TWILIO_PHONE_NUMBER",
                "Twilio sending phone number",
                "Phone number",
                false,
            ),
            ev(
                "SMS_ALLOWED_USERS",
                "Comma-separated phone numbers allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "a2a",
        name: "A2A",
        description: "Agent-to-agent (A2A) local adapter; no credentials required.",
        docs_url: "",
        required_env: &[],
        env_vars: &[
            ev_adv(
                "A2A_PUBLIC_URL",
                "Public base URL advertised on A2A agent cards",
                "Public URL",
            ),
            ev_adv(
                "A2A_AGENT_NAME",
                "Agent display name for A2A cards",
                "Agent name",
            ),
        ],
    },
    PlatformDef {
        id: "buzz",
        name: "Buzz",
        description: "Buzz (Nostr) via the buzz CLI; no credentials required.",
        docs_url: "",
        required_env: &[],
        env_vars: &[
            ev_adv("BUZZ_CLI_PATH", "Path to the buzz CLI binary", "CLI path"),
            ev_adv(
                "BUZZ_SELF_PUBKEY",
                "Own Buzz public key (echo suppression)",
                "Self pubkey",
            ),
        ],
    },
    PlatformDef {
        id: "irc",
        name: "IRC",
        description: "IRC via a plain IRC connection.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/irc/",
        required_env: &["IRC_SERVER", "IRC_CHANNEL"],
        env_vars: &[
            ev("IRC_SERVER", "IRC server hostname", "IRC server", false),
            ev("IRC_NICKNAME", "Bot nickname on IRC", "Nickname", false),
            ev(
                "IRC_CHANNEL",
                "Default IRC channel (#name)",
                "Channel",
                false,
            ),
            ev_adv("IRC_PORT", "IRC server port from config/env", "IRC port"),
        ],
    },
    PlatformDef {
        id: "line",
        name: "LINE",
        description: "LINE Messaging API bot.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/line/",
        required_env: &["LINE_CHANNEL_ACCESS_TOKEN"],
        env_vars: &[
            ev(
                "LINE_CHANNEL_ACCESS_TOKEN",
                "LINE channel access token",
                "Channel access token",
                true,
            ),
            ev(
                "LINE_CHANNEL_SECRET",
                "LINE channel secret (webhook signature)",
                "Channel secret",
                true,
            ),
            ev(
                "LINE_ALLOWED_USERS",
                "Comma-separated LINE users allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "ntfy",
        name: "ntfy",
        description: "ntfy push notifications (subscribe topic).",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/ntfy/",
        required_env: &["NTFY_TOPIC"],
        env_vars: &[
            ev(
                "NTFY_SERVER_URL",
                "ntfy server base URL",
                "Server URL",
                false,
            ),
            ev(
                "NTFY_TOPIC",
                "Subscribe topic (also the default publish topic)",
                "Topic",
                false,
            ),
            ev(
                "NTFY_PUBLISH_TOPIC",
                "Publish topic override",
                "Publish topic",
                false,
            ),
            ev(
                "NTFY_TOKEN",
                "ntfy access token (Bearer or user:pass)",
                "Token",
                true,
            ),
        ],
    },
    PlatformDef {
        id: "photon",
        name: "Photon",
        description: "Photon (iMessage) via the spectrum-ts sidecar.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/photon/",
        required_env: &["PHOTON_SIDECAR_URL"],
        env_vars: &[
            ev(
                "PHOTON_SIDECAR_URL",
                "Photon sidecar base URL",
                "Sidecar URL",
                false,
            ),
            ev(
                "PHOTON_SIDECAR_TOKEN",
                "Shared sidecar token",
                "Sidecar token",
                true,
            ),
            ev(
                "PHOTON_ALLOWED_USERS",
                "Comma-separated iMessage users allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "raft",
        name: "Raft",
        description: "Raft bridge adapter (shared bridge token).",
        docs_url: "",
        required_env: &["RAFT_BRIDGE_TOKEN"],
        env_vars: &[
            ev(
                "RAFT_BRIDGE_TOKEN",
                "Shared Raft bridge token",
                "Bridge token",
                true,
            ),
            ev_adv(
                "RAFT_RUNTIME_SESSION",
                "Runtime session id used as the wake chat id",
                "Runtime session",
            ),
        ],
    },
    PlatformDef {
        id: "simplex",
        name: "SimpleX",
        description: "SimpleX Chat via the simplex daemon websocket.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/simplex/",
        required_env: &["SIMPLEX_WS_URL"],
        env_vars: &[
            ev(
                "SIMPLEX_WS_URL",
                "SimpleX daemon websocket URL",
                "Daemon URL",
                false,
            ),
            ev(
                "SIMPLEX_GROUP_ALLOWED",
                "Comma-separated SimpleX groups allowed (\"*\" = all)",
                "Allowed groups",
                false,
            ),
        ],
    },
    PlatformDef {
        id: "teams",
        name: "Microsoft Teams",
        description: "Microsoft Teams via the Bot Framework.",
        docs_url: "https://hermes-agent.nousresearch.com/docs/user-guide/messaging/teams/",
        required_env: &["TEAMS_CLIENT_ID", "TEAMS_CLIENT_SECRET", "TEAMS_TENANT_ID"],
        env_vars: &[
            ev("TEAMS_CLIENT_ID", "Azure app id", "Client ID", false),
            ev(
                "TEAMS_CLIENT_SECRET",
                "Azure app secret",
                "Client secret",
                true,
            ),
            ev("TEAMS_TENANT_ID", "Azure tenant id", "Tenant ID", false),
            ev_adv(
                "TEAMS_SERVICE_URL",
                "Bot Framework service URL override",
                "Service URL",
            ),
            ev(
                "TEAMS_ALLOWED_USERS",
                "Comma-separated Teams users allowed to use the bot",
                "Allowed users",
                false,
            ),
        ],
    },
];

fn platform_def(id: &str) -> Option<&'static PlatformDef> {
    PLATFORMS.iter().find(|p| p.id == id)
}

/// Python `_ALLOWLIST_KEY_RE = _ALLOWED(?:_[A-Z]+)?$` equivalent.
fn is_allowlist_key(key: &str) -> bool {
    let Some(idx) = key.rfind("_ALLOWED") else {
        return false;
    };
    let rest = &key[idx + "_ALLOWED".len()..];
    rest.is_empty()
        || (rest.starts_with('_')
            && rest[1..]
                .chars()
                .all(|c| c.is_ascii_uppercase() || c == '_'))
}

fn env_is_set(env: &BTreeMap<String, String>, key: &str) -> bool {
    env.get(key).is_some_and(|v| !v.trim().is_empty())
}

/// Python `redacted_credential_preview`: null when unset, else the
/// display-only `«redacted:...»` sentinel (mask via hermes-security,
/// the same mask the dashboard env page uses).
fn redacted_preview(value: &str) -> Value {
    if value.trim().is_empty() {
        Value::Null
    } else {
        json!(format!("«redacted:{}»", hermes_security::mask_token(value)))
    }
}

/// True for values that are redacted previews, never real credentials
/// (Python `is_redacted_credential_preview` shapes).
fn is_redacted_preview(value: &str) -> bool {
    let v = value.trim();
    v == "***"
        || v.starts_with("[REDACTED")
        || v.starts_with("«redacted:")
        || (v.len() >= 11
            && v.as_bytes().get(4) == Some(&b'.')
            && v.as_bytes().get(5) == Some(&b'.')
            && v.as_bytes().get(6) == Some(&b'.')
            && v.as_bytes().get(7) == Some(&b'.'))
}

fn truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "true" | "1" | "yes"
    )
}

/// One SPA-shaped platform payload (Python `_messaging_platform_payload`).
/// Runtime state is read from `home`'s own bindings only: a
/// configured adapter in another profile never lends this profile
/// a `running` state (or any other), and a profile with no
/// recorded binding falls back to the config-only rows below.
fn platform_payload(
    state: &DashboardState,
    home: &Path,
    def: &PlatformDef,
    env: &BTreeMap<String, String>,
    config: &Map<String, Value>,
) -> Value {
    let plat_cfg = platform_config(config, def.id);
    let explicit_enabled = plat_cfg.get("enabled").and_then(Value::as_bool);
    // Alias groups the adapters accept interchangeably (matrix
    // homeserver env names; signal sidecar URL env names).
    let required_set = match def.id {
        "matrix" => {
            (env_is_set(env, "MATRIX_HOMESERVER") || env_is_set(env, "MATRIX_HOMESERVER_URL"))
                && env_is_set(env, "MATRIX_ACCESS_TOKEN")
        }
        "signal" => {
            (env_is_set(env, "SIGNAL_HTTP_URL") || env_is_set(env, "SIGNAL_SIDECAR_URL"))
                && env_is_set(env, "SIGNAL_ACCOUNT")
        }
        _ => def.required_env.iter().all(|k| env_is_set(env, k)),
    };
    // Token-free platforms (required empty): WhatsApp is flag-enabled
    // via WHATSAPP_ENABLED; local CLI/agent adapters (buzz, a2a) need
    // no credentials. Credential platforms follow Python: setup writes
    // credentials without a platforms entry, so configured implies
    // enabled unless explicitly disabled.
    let (enabled, configured) = if def.id == "whatsapp" {
        let flag = env.get("WHATSAPP_ENABLED").is_some_and(|v| truthy(v));
        let enabled = explicit_enabled.unwrap_or(flag);
        (enabled, enabled)
    } else if def.required_env.is_empty() {
        (explicit_enabled.unwrap_or(true), true)
    } else {
        let configured = required_set;
        let enabled = explicit_enabled.unwrap_or(false) || configured;
        (enabled && explicit_enabled != Some(false), configured)
    };
    let home_channel = plat_cfg
        .get("home_channel")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or(Value::Null);
    let gateway_running = matches!(
        state.gateway_state().as_str(),
        crate::state::STATE_RUNNING | crate::state::STATE_DRAINING
    );
    let runtime_state = state.profile_platforms(home).get(def.id).cloned();
    let platform_state: String = if !enabled {
        "disabled".to_owned()
    } else if !configured {
        "not_configured".to_owned()
    } else if let Some(rs) = runtime_state.clone() {
        rs
    } else if gateway_running {
        "pending_restart".to_owned()
    } else {
        "gateway_stopped".to_owned()
    };
    let env_vars: Vec<Value> = def
        .env_vars
        .iter()
        .map(|var| {
            let value = env.get(var.key).cloned().unwrap_or_default();
            let is_list = !var.password && is_allowlist_key(var.key);
            json!({
                "key": var.key,
                "required": def.required_env.contains(&var.key),
                "is_set": env_is_set(env, var.key),
                "redacted_value": redacted_preview(&value),
                "value": if is_list { json!(value) } else { Value::Null },
                "description": var.description,
                "prompt": var.prompt,
                "help": "",
                "url": Value::Null,
                "is_password": var.password,
                "is_list": is_list,
                "advanced": var.advanced,
            })
        })
        .collect();
    let mut payload = json!({
        "id": def.id,
        "name": def.name,
        "description": def.description,
        "docs_url": def.docs_url,
        "enabled": enabled,
        "configured": configured,
        "gateway_running": gateway_running,
        "state": platform_state,
        "error_code": Value::Null,
        "error_message": Value::Null,
        "updated_at": Value::Null,
        "home_channel": home_channel,
        "env_vars": env_vars,
        "disabled_by_relay": false,
        "relay_fronted": false,
        "relay_exclusive": false,
        "ingress_url": Value::Null,
    });
    if def.id == "whatsapp" {
        let mode = env.get("WHATSAPP_MODE").cloned().unwrap_or_default();
        payload["whatsapp_setup"] = json!({
            "mode": if mode == "bot" || mode == "self-chat" { mode } else { String::new() },
            "allowed_users_set": env_is_set(env, "WHATSAPP_ALLOWED_USERS"),
            "home_channel_set": !home_channel_is_null(&payload),
        });
    }
    payload
}

fn home_channel_is_null(payload: &Value) -> bool {
    payload.get("home_channel").is_none_or(|v| v.is_null())
}

fn all_platform_payloads(state: &DashboardState, home: &Path) -> ApiResult<Vec<Value>> {
    let env = read_env_file(home);
    let config = read_config_object(home)?;
    Ok(PLATFORMS
        .iter()
        .map(|def| platform_payload(state, home, def, &env, &config))
        .collect())
}

/// Stat-cheap digest of what the platforms list shows (Python
/// `platform_list_signature`: gateway_state.json + config.yaml +
/// installed-platform stamp; here also `.env` and the platforms dir
/// listing, since credential presence moves the list in Rust).
fn signature_of(home: &Path) -> String {
    fn stamp(path: &Path) -> String {
        match std::fs::metadata(path) {
            Ok(meta) => {
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                format!("{}:{}:{}", path.display(), mtime, meta.len())
            }
            Err(_) => format!("{}:missing", path.display()),
        }
    }
    let mut parts = vec![
        stamp(&home.join("gateway_state.json")),
        stamp(&config_path_of(home)),
        stamp(&env_path_of(home)),
    ];
    if let Ok(entries) = std::fs::read_dir(home.join("platforms")) {
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        parts.push(format!("platforms:{}", names.join(",")));
    }
    let digest = Sha256::digest(parts.join("|").as_bytes());
    digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()[..16]
        .to_owned()
}

fn resolve_home(state: &DashboardState, uri: &axum::http::Uri) -> ApiResult<PathBuf> {
    let query = parse_query(uri.query().unwrap_or(""));
    profile_home(state, query.profile.as_deref())
}

pub async fn get_messaging_platforms(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let platforms = match all_platform_payloads(&state, &home) {
        Ok(rows) => rows,
        Err(e) => return e,
    };
    Json(json!({
        "signature": signature_of(&home),
        "env_path": env_path_of(&home).display().to_string(),
        "gateway_start_command": "hermes gateway start",
        "platforms": platforms,
        "available": [],
    }))
    .into_response()
}

/// `GET /api/messaging/platforms/signature` (SPA polls this) and its
/// `/api/messaging/signature` alias: the list digest plus the webhook
/// signature schemes this daemon can verify (Python exposes no verify
/// route; the schemes mirror `gateway/platforms/webhook.py`).
pub async fn get_messaging_signature(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let sample_body = "hello";
    let sample_signature = format!(
        "sha256={}",
        hmac_sha256_hex(b"test-secret", sample_body.as_bytes())
    );
    Json(json!({
        "signature": signature_of(&home),
        "schemes": signature_schemes(),
        "verify": {
            "method": "POST",
            "path": "/api/messaging/signature/verify",
            "schemes": ["github", "linear", "generic", "gitlab", "standard"],
        },
        "sample": {
            "scheme": "github",
            "secret": "test-secret",
            "body": sample_body,
            "signature": sample_signature,
        },
    }))
    .into_response()
}

fn signature_schemes() -> Value {
    json!([
        {"scheme": "github", "header": "X-Hub-Signature-256", "algorithm": "sha256=<hex HMAC-SHA256(secret, body)>"},
        {"scheme": "linear", "header": "linear-signature", "algorithm": "<hex HMAC-SHA256(secret, body)>"},
        {"scheme": "generic", "header": "X-Webhook-Signature-V2", "algorithm": "<hex HMAC-SHA256(secret, \"<timestamp>.<body>\")> with X-Webhook-Timestamp"},
        {"scheme": "gitlab", "header": "X-Gitlab-Token", "algorithm": "<constant-time equality with the configured secret>"},
        {"scheme": "standard", "header": "webhook-signature", "algorithm": "v1,<base64 HMAC-SHA256(secret, \"<id>.<timestamp>.<body>\")> (Svix/Standard Webhooks)"},
        {"scheme": "v1", "header": "X-Webhook-Signature", "algorithm": "legacy body-only HMAC; always rejected (replayable), as in Python"},
    ])
}

/// `GET /api/messaging/catalog`: catalog metadata for every platform
/// (name, description, required env vars) with live configured state.
/// Superset of the task minimum; the SPA's catalog-install POST is
/// listed as unresolved (no Python catalog-plugin installer in Rust).
pub async fn get_messaging_catalog(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let env = read_env_file(home.as_path());
    let config = match read_config_object(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let platforms: Vec<Value> = PLATFORMS
        .iter()
        .map(|def| {
            let mut row = platform_payload(&state, &home, def, &env, &config);
            row["required_env"] = json!(def.required_env);
            row
        })
        .collect();
    Json(json!({
        "env_path": env_path_of(&home).display().to_string(),
        "platforms": platforms,
    }))
    .into_response()
}

// ---- webhook signature verification ---------------------------------------

fn hmac_sha256(secret: &[u8], data: &[u8]) -> Option<Vec<u8>> {
    use hmac::{Hmac, KeyInit, Mac};
    let mut mac = Hmac::<Sha256>::new_from_slice(secret).ok()?;
    mac.update(data);
    Some(mac.finalize().into_bytes().to_vec())
}

fn hmac_sha256_hex(secret: &[u8], data: &[u8]) -> String {
    hmac_sha256(secret, data)
        .map(|bytes| bytes.iter().map(|b| format!("{b:02x}")).collect())
        .unwrap_or_default()
}

fn hmac_sha256_b64(secret: &[u8], data: &[u8]) -> String {
    use base64::Engine as _;
    hmac_sha256(secret, data)
        .map(|bytes| base64::engine::general_purpose::STANDARD.encode(bytes))
        .unwrap_or_default()
}

/// Length-independent-ish equality (no early exit on content).
fn secrets_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().max(b.len()) {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= x ^ y;
    }
    diff == 0
}

fn body_str_field(body: &Value, key: &str) -> Option<String> {
    body.get(key).and_then(Value::as_str).map(ToOwned::to_owned)
}

/// `POST /api/messaging/signature/verify` — verify a webhook signature
/// against a secret for one of the Python webhook families:
/// `{"scheme","secret","body","signature","timestamp"?,"msg_id"?}` →
/// `{"ok":true,"scheme":...,"valid":bool}`. The `v1` body-only family
/// is always invalid, mirroring Python's replay rejection.
pub async fn verify_messaging_signature(Json(body): Json<Value>) -> Response {
    let Some(scheme) = body_str_field(&body, "scheme").filter(|s| !s.is_empty()) else {
        return bad("missing scheme");
    };
    let Some(secret) = body_str_field(&body, "secret") else {
        return bad("missing secret");
    };
    let Some(signature) = body_str_field(&body, "signature") else {
        return bad("missing signature");
    };
    let payload = body_str_field(&body, "body").unwrap_or_default();
    let valid = match scheme.as_str() {
        "github" => secrets_eq(
            &signature,
            &format!(
                "sha256={}",
                hmac_sha256_hex(secret.as_bytes(), payload.as_bytes())
            ),
        ),
        "linear" => secrets_eq(
            &signature,
            &hmac_sha256_hex(secret.as_bytes(), payload.as_bytes()),
        ),
        "generic" | "v2" => {
            let Some(ts) = body_str_field(&body, "timestamp").filter(|s| !s.is_empty()) else {
                return bad("generic scheme requires timestamp");
            };
            let signed = format!("{ts}.{payload}");
            secrets_eq(
                &signature,
                &hmac_sha256_hex(secret.as_bytes(), signed.as_bytes()),
            )
        }
        "gitlab" => secrets_eq(&signature, &secret),
        "standard" | "svix" => {
            let (Some(msg_id), Some(ts)) = (
                body_str_field(&body, "msg_id").filter(|s| !s.is_empty()),
                body_str_field(&body, "timestamp").filter(|s| !s.is_empty()),
            ) else {
                return bad("standard scheme requires msg_id and timestamp");
            };
            let signed = format!("{msg_id}.{ts}.{payload}");
            let expected = hmac_sha256_b64(secret.as_bytes(), signed.as_bytes());
            signature.split_whitespace().any(|part| {
                let candidate = part.strip_prefix("v1,").unwrap_or(part);
                secrets_eq(candidate, &expected)
            })
        }
        "v1" => false,
        other => {
            return bad(format!("unknown signature scheme: {other}"));
        }
    };
    Json(json!({ "ok": true, "scheme": scheme, "valid": valid })).into_response()
}

// ---- platform update + test ------------------------------------------------

/// `PUT /api/messaging/platforms/{id}` (SPA `updateMessagingPlatform`):
/// writes only catalog env keys to the profile's own `.env` and the
/// `enabled` flag to its own `config.yaml`. Hot-apply to a running
/// gateway is not available in the Rust daemon, so `live.applied`
/// stays false honestly.
pub async fn update_messaging_platform(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(platform_id): AxPath<String>,
    Json(body): Json<Value>,
) -> Response {
    let home = match body_profile_home(&state, &uri, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let Some(def) = platform_def(&platform_id) else {
        return not_found(format!("Unknown messaging platform: {platform_id}"));
    };
    let allowed: Vec<&str> = def.env_vars.iter().map(|v| v.key).collect();
    let clear_env: Vec<String> = body
        .get("clear_env")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let env_updates: Vec<(String, String)> = body
        .get("env")
        .and_then(Value::as_object)
        .map(|map| {
            map.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                .collect()
        })
        .unwrap_or_default();
    for key in clear_env.iter().chain(env_updates.iter().map(|(k, _)| k)) {
        if !allowed.contains(&key.as_str()) {
            return bad(format!("{key} is not configurable for {}", def.name));
        }
    }
    let mut updates: Vec<(String, String)> = Vec::new();
    for (key, value) in &env_updates {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_redacted_preview(trimmed) {
            return bad(
                "Refusing to save a redacted credential preview; enter the real value or clear the field.",
            );
        }
        updates.push((key.clone(), trimmed.to_owned()));
    }
    // One journaled save under a single config flock: with `enabled`
    // both files publish together, so a `config.yaml` failure never
    // leaves a half-applied `.env` behind.
    let update_refs: Vec<(&str, &str)> = updates
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    let remove_refs: Vec<&str> = clear_env.iter().map(String::as_str).collect();
    if let Err(e) = save_platform_settings(
        &home,
        &platform_id,
        body.get("enabled").and_then(Value::as_bool),
        &update_refs,
        &remove_refs,
    ) {
        return e;
    }
    let live_state = all_platform_payloads(&state, &home)
        .unwrap_or_default()
        .into_iter()
        .find(|row| row.get("id").and_then(Value::as_str) == Some(platform_id.as_str()))
        .and_then(|row| {
            row.get("state")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        });
    Json(json!({
        "ok": true,
        "platform": platform_id,
        "hot_served": false,
        "live": { "applied": false, "state": live_state },
    }))
    .into_response()
}

fn body_profile_home(
    state: &DashboardState,
    uri: &axum::http::Uri,
    body: &Value,
) -> ApiResult<PathBuf> {
    let from_body = body
        .get("profile")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match from_body {
        Some(name) => profile_home(state, Some(name)),
        None => resolve_home(state, uri),
    }
}

/// `POST /api/messaging/platforms/{id}/test` (SPA
/// `testMessagingPlatform`): Python's verdict ladder over this
/// daemon's payload, including the connected-but-deny-all posture.
pub async fn test_messaging_platform(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(platform_id): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let Some(def) = platform_def(&platform_id) else {
        return not_found(format!("Unknown messaging platform: {platform_id}"));
    };
    let env = read_env_file(&home);
    let config = match read_config_object(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let payload = platform_payload(&state, &home, def, &env, &config);
    let state_str = payload
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let result = |ok: bool, message: String| {
        Json(json!({ "ok": ok, "state": state_str.clone(), "message": message })).into_response()
    };
    if payload.get("enabled").and_then(Value::as_bool) != Some(true) {
        return result(
            false,
            format!(
                "{} is disabled. Enable it, then restart the gateway.",
                def.name
            ),
        );
    }
    if payload.get("configured").and_then(Value::as_bool) != Some(true) {
        let missing: Vec<String> = payload
            .get("env_vars")
            .and_then(Value::as_array)
            .map(|vars| {
                vars.iter()
                    .filter(|v| {
                        v.get("required").and_then(Value::as_bool) == Some(true)
                            && v.get("is_set").and_then(Value::as_bool) != Some(true)
                    })
                    .filter_map(|v| v.get("key").and_then(Value::as_str).map(ToOwned::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let message = if missing.is_empty() {
            "Platform setup is incomplete.".to_owned()
        } else {
            format!("Missing required setup: {}", missing.join(", "))
        };
        return result(false, message);
    }
    if state_str != "connected" {
        return result(
            false,
            "Setup looks complete, but the gateway has not reported a connection yet. Restart the gateway."
                .to_owned(),
        );
    }
    // Connected: surface the deny-all posture when no allowlist,
    // allow-all flag, or pairing grant authorizes any user.
    let allowed_env = def
        .env_vars
        .iter()
        .map(|v| v.key)
        .find(|k| is_allowlist_key(k));
    if let Some(allowed_key) = allowed_env {
        let allow_all_key = format!("{}_ALLOW_ALL_USERS", def.id.to_ascii_uppercase());
        let authorized = env_is_set(&env, allowed_key)
            || env_is_set(&env, "GATEWAY_ALLOWED_USERS")
            || env.get(&allow_all_key).is_some_and(|v| truthy(v))
            || env
                .get("GATEWAY_ALLOW_ALL_USERS")
                .is_some_and(|v| truthy(v))
            || approved_count(&home, &platform_id) > 0;
        if !authorized {
            return Json(json!({
                "ok": true,
                "state": state_str,
                "auth_posture": "deny_all",
                "message": format!(
                    "{} is connected, but no users are authorized yet — set {}, approve a pairing request, or enable pairing for new users.",
                    def.name, allowed_key
                ),
            }))
            .into_response();
        }
    }
    result(true, format!("{} is connected.", def.name))
}

// ---- pairing store (Python gateway/pairing.py layout) ----------------------

pub mod pairing;

fn pairing_dir(home: &Path) -> PathBuf {
    home.join("platforms").join("pairing")
}

fn pairing_pending_path(home: &Path, platform: &str) -> PathBuf {
    pairing_dir(home).join(format!("{platform}-pending.json"))
}

fn pairing_approved_path(home: &Path, platform: &str) -> PathBuf {
    pairing_dir(home).join(format!("{platform}-approved.json"))
}

fn pairing_limits_path(home: &Path) -> PathBuf {
    pairing_dir(home).join("_rate_limits.json")
}

/// Read a JSON object file; missing/malformed/non-object = empty
/// (Python `_load_json_file` semantics, minus its diagnostics). The
/// pairing transactions use their own strict loader instead.
fn read_json_object(path: &Path) -> Map<String, Value> {
    match std::fs::read_to_string(path) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        },
        Err(_) => Map::new(),
    }
}

fn write_json_object(path: &Path, map: &Map<String, Value>) -> ApiResult<()> {
    let text = serde_json::to_string_pretty(&Value::Object(map.clone()))
        .map_err(|e| server_err(format!("pairing json emit: {e}")))?;
    atomic_write_mode(path, text.as_bytes(), Some(0o600))
}

fn approved_count(home: &Path, platform: &str) -> usize {
    pairing::approved_count(home, platform)
}

/// Run a pairing transaction off the reactor: the store's `flock`
/// blocks. A panicked or cancelled task is reported as a storage error.
async fn pairing_blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(f)
        .await
        .unwrap_or_else(|_| Err(pairing::ERR_STORAGE.to_owned()))
}

/// `GET /api/pairing?profile=` → `{pending, approved}` (Python shapes).
pub async fn list_pairing(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let listed =
        pairing_blocking(move || Ok((pairing::pending(&home)?, pairing::approved_rows(&home)?)))
            .await;
    match listed {
        Ok((pending, approved)) => {
            Json(json!({ "pending": pending, "approved": approved })).into_response()
        }
        Err(e) => server_err(e),
    }
}

/// `POST /api/pairing/approve` `{platform, request_id|code, profile?}`.
pub async fn approve_pairing(
    State(state): State<DashboardState>,
    Json(body): Json<Value>,
) -> Response {
    let platform = body_str_field(&body, "platform")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let request_id = body_str_field(&body, "request_id").unwrap_or_default();
    let code_field = body_str_field(&body, "code").unwrap_or_default();
    let target = if !request_id.trim().is_empty() {
        request_id.trim().to_owned()
    } else {
        code_field.trim().to_owned()
    };
    if platform.is_empty() || target.is_empty() {
        return bad("platform and request_id or code are required");
    }
    let home = match body_profile_home_same(&state, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let by_request_id = !request_id.trim().is_empty() || pairing::looks_like_request_id(&target);
    let store_platform = platform.clone();
    let outcome = pairing_blocking(move || {
        pairing::approve_target(&home, &store_platform, &target, by_request_id, now_unix_s())
    })
    .await;
    match outcome {
        Ok((user_id, user_name)) => Json(json!({
            "ok": true,
            "user": { "user_id": user_id, "user_name": user_name },
        }))
        .into_response(),
        Err(e) if e == pairing::ERR_LOCKED => err(
            StatusCode::TOO_MANY_REQUESTS,
            format!("Platform '{platform}' is locked out after too many failed approvals."),
        ),
        Err(e) if e == pairing::ERR_NOT_FOUND || e == pairing::ERR_PLATFORM => not_found(format!(
            "Pairing request or code not found or expired for platform '{platform}'."
        )),
        Err(e) => server_err(e),
    }
}

fn body_profile_home_same(state: &DashboardState, body: &Value) -> ApiResult<PathBuf> {
    let name = body
        .get("profile")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    profile_home(state, name)
}

/// `POST /api/pairing/revoke` `{platform, user_id, profile?}`.
pub async fn revoke_pairing(
    State(state): State<DashboardState>,
    Json(body): Json<Value>,
) -> Response {
    let platform = body_str_field(&body, "platform")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let user_id = body_str_field(&body, "user_id").unwrap_or_default();
    if platform.is_empty() || user_id.trim().is_empty() {
        return bad("platform and user_id are required");
    }
    let user_id = user_id.trim().to_owned();
    let home = match body_profile_home_same(&state, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let (store_platform, store_user) = (platform.clone(), user_id.clone());
    let outcome =
        pairing_blocking(move || pairing::revoke(&home, &store_platform, &store_user)).await;
    match outcome {
        Ok(true) => Json(json!({ "ok": true })).into_response(),
        Ok(false) => not_found(format!(
            "User {user_id} not found in approved list for {platform}."
        )),
        Err(e) if e == pairing::ERR_PLATFORM || e == pairing::ERR_USER => not_found(format!(
            "User {user_id} not found in approved list for {platform}."
        )),
        Err(e) => server_err(e),
    }
}

/// `POST /api/pairing/clear-pending` → `{ok, cleared}` (Python count).
pub async fn clear_pending_pairing(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    body: Bytes,
) -> Response {
    let parsed: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}))
    };
    let home = match body_profile_home_same(&state, &parsed) {
        Ok(home)
            if parsed
                .get("profile")
                .and_then(Value::as_str)
                .is_some_and(|p| !p.trim().is_empty()) =>
        {
            home
        }
        Ok(_) => match resolve_home(&state, &uri) {
            Ok(home) => home,
            Err(e) => return e,
        },
        Err(e) => return e,
    };
    match pairing_blocking(move || pairing::clear_pending(&home)).await {
        Ok(cleared) => Json(json!({ "ok": true, "cleared": cleared })).into_response(),
        Err(e) => server_err(e),
    }
}

// ---- shared onboarding helpers ---------------------------------------------

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Random-looking 16-hex-char id (Python `secrets.token_hex(8)` shape).
/// Reads OS randomness where available; falls back to a hashed
/// time/pid/counter mix. Used for pairing and onboarding ids only.
fn random_id() -> String {
    let mut buf = [0u8; 8];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| {
            use std::io::Read as _;
            f.read_exact(&mut buf)
        })
        .is_ok();
    if filled {
        return buf.iter().map(|b| format!("{b:02x}")).collect();
    }
    let counter = ID_COUNTER.fetch_add(1, Ordering::SeqCst);
    let seed = format!(
        "{}:{}:{}:{}",
        now_unix_nanos(),
        std::process::id(),
        counter,
        counter.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    );
    let digest = Sha256::digest(seed.as_bytes());
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// The text of a profile file, `None` when there is none. One that exists
/// but cannot be read is an error: rewriting it would lose it.
fn read_profile_text(path: &Path) -> std::io::Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// `.env` write for callers already holding the config write lock.
fn write_env_text_locked(home: &Path, text: &str) -> Result<(), hermes_config::ConfigError> {
    hermes_config::atomic_write_preserving_mode(&env_path_of(home), text.as_bytes(), 0o600)
}

/// The variable a `.env` line sets, and whether it is written `export KEY=`.
fn env_line_key(line: &str) -> Option<(&str, bool)> {
    let line = line.trim();
    if line.starts_with('#') {
        return None;
    }
    let (key, _) = line.split_once('=')?;
    match key.strip_prefix("export") {
        Some(rest) if rest.starts_with(char::is_whitespace) => Some((rest.trim(), true)),
        _ => Some((key.trim(), false)),
    }
}

/// `text` with the variables in `updates` set and those in `removes` gone.
/// Every other line, comments and quoting included, stays as it is.
fn edited_env(text: &str, updates: &[(&str, &str)], removes: &[&str]) -> String {
    let mut pending = updates.to_vec();
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let Some((key, export)) = env_line_key(line) else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        if let Some(at) = pending.iter().position(|(name, _)| *name == key) {
            let (_, value) = pending.remove(at);
            let prefix = if export { "export " } else { "" };
            out.push_str(&format!("{prefix}{key}={value}\n"));
        } else if !removes.contains(&key) && !updates.iter().any(|(name, _)| *name == key) {
            out.push_str(line);
            out.push('\n');
        }
    }
    for (key, value) in pending {
        out.push_str(&format!("{key}={value}\n"));
    }
    out
}

// ---- Home channel ------------------------------------------------------------

/// The email adapter's home variable is an address, not a channel.
const EMAIL_HOME_ENV_VAR: &str = "EMAIL_HOME_ADDRESS";
/// Suffixes of the optional companions of a home variable.
const HOME_ENV_NAME_SUFFIX: &str = "_NAME";
pub(crate) const HOME_ENV_THREAD_SUFFIX: &str = "_THREAD_ID";

// Why a home channel was not saved. These texts go to a chat, so they name
// no path and quote no file; the cause is logged.
const ERR_HOME_PLATFORM: &str = "this platform has no home channel setting";
const ERR_HOME_ID: &str = "this chat's id cannot be written to the settings";
const ERR_HOME_LOCK: &str = "the profile's settings are locked by another writer";
const ERR_HOME_READ: &str = "the profile's settings could not be read";
const ERR_HOME_CONFIG: &str =
    "config.yaml is invalid or holds something other than settings where the platform belongs";
const ERR_HOME_WRITE: &str = "the profile's settings could not be written";
const ERR_HOME_PARTIAL: &str = "only config.yaml could be written and it could not be put back; \
     check its home_channel before the next restart";

/// The variable naming the home chat of `platform`, as the platform
/// factories and the kanban home view read it. `None` for a platform this
/// workspace does not know.
pub(crate) fn home_env_var(platform: &str) -> Option<String> {
    let id = registry_platform_ids().find(|id| *id == platform)?;
    Some(match id {
        "email" => EMAIL_HOME_ENV_VAR.to_owned(),
        _ => format!("{}_HOME_CHANNEL", id.to_ascii_uppercase().replace('-', "_")),
    })
}

/// Whether a chat or thread id reads back from an unquoted `.env` value
/// exactly as it was written.
fn is_plain_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_graphic() && !matches!(c, '"' | '\'' | '\\' | '#' | '$' | '`'))
}

/// Make `chat`, and `thread` in it, the home channel of `platform` in the
/// profile at `home`: `platforms.<platform>.home_channel` in `config.yaml`
/// and the `<PLATFORM>_HOME_CHANNEL` variables in `.env`, which win over it.
///
/// Without a `thread` the thread variable is set blank, not removed: a blank
/// one also hides the value in the Python home's `.env`. Both files are read
/// before either is written and stay locked until both are, so on an error
/// the saved destination is the previous one, except for
/// [`ERR_HOME_PARTIAL`], which says otherwise.
pub(crate) fn save_home(
    home: &Path,
    platform: &str,
    chat: &str,
    thread: Option<&str>,
    name: &str,
) -> Result<(), &'static str> {
    save_home_with(home, platform, chat, thread, name, |text| {
        write_env_text_locked(home, text)
    })
}

/// [`save_home`] with the `.env` write passed in.
fn save_home_with(
    home: &Path,
    platform: &str,
    chat: &str,
    thread: Option<&str>,
    name: &str,
    write_env: impl FnOnce(&str) -> Result<(), hermes_config::ConfigError>,
) -> Result<(), &'static str> {
    let failed = |what: &str, cause: &dyn std::fmt::Display, reason: &'static str| {
        eprintln!("hermes-daemon messaging: home channel of {platform}: {what}: {cause}");
        reason
    };
    let chat_var = home_env_var(platform).ok_or(ERR_HOME_PLATFORM)?;
    if !is_plain_id(chat) || !thread.is_none_or(is_plain_id) {
        return Err(ERR_HOME_ID);
    }
    let _lock = hermes_config::ConfigWriteLock::acquire(home)
        .map_err(|e| failed("lock", &e, ERR_HOME_LOCK))?;

    let config_before = read_profile_text(&config_path_of(home))
        .map_err(|e| failed("read config.yaml", &e, ERR_HOME_READ))?;
    let env_before = read_profile_text(&env_path_of(home))
        .map_err(|e| failed("read .env", &e, ERR_HOME_READ))?
        .unwrap_or_default();

    let mut config = settings_object(config_before.as_deref())
        .map_err(|cause| failed("config.yaml", &cause, ERR_HOME_CONFIG))?;
    let section = mapping_at(&mut config, &["platforms", platform])
        .map_err(|key| failed(key, &"is not a mapping", ERR_HOME_CONFIG))?;
    section.insert(
        "home_channel".to_owned(),
        home_channel_entry(platform, chat, thread, name),
    );

    let thread_var = format!("{chat_var}{HOME_ENV_THREAD_SUFFIX}");
    let name_var = format!("{chat_var}{HOME_ENV_NAME_SUFFIX}");
    let same_chat = read_env_file(home).get(&chat_var).map(|c| c.trim()) == Some(chat);
    // A title given to the previous chat does not fit another one.
    let removes: &[&str] = if same_chat { &[] } else { &[&name_var] };
    let env = edited_env(
        &env_before,
        &[(&chat_var, chat), (&thread_var, thread.unwrap_or_default())],
        removes,
    );

    write_both_locked(
        home,
        &config,
        config_before.as_deref(),
        || write_env(&env),
        failed,
    )
}

/// The mapping at `path` in `config`, made where nothing is authored. An
/// error is the key that holds something else.
fn mapping_at<'a, 'k>(
    config: &'a mut Map<String, Value>,
    path: &[&'k str],
) -> Result<&'a mut Map<String, Value>, &'k str> {
    let mut section = config;
    for key in path {
        let entry = section.entry((*key).to_owned()).or_insert(Value::Null);
        if entry.is_null() {
            *entry = Value::Object(Map::new());
        }
        section = match entry {
            Value::Object(map) => map,
            _ => return Err(key),
        };
    }
    Ok(section)
}

/// The value of `platforms.<platform>.home_channel`.
fn home_channel_entry(platform: &str, chat: &str, thread: Option<&str>, name: &str) -> Value {
    let mut channel = json!({"platform": platform, "chat_id": chat, "name": name});
    if let Some(thread) = thread {
        channel["thread_id"] = json!(thread);
    }
    channel
}

/// Write `config.yaml`, then `.env` through `write_env`, for callers already
/// holding the config write lock. If `.env` cannot be written `config.yaml`
/// is put back to `config_before`. `failed` logs a cause and returns the
/// reason to report.
fn write_both_locked(
    home: &Path,
    config: &Map<String, Value>,
    config_before: Option<&str>,
    write_env: impl FnOnce() -> Result<(), hermes_config::ConfigError>,
    failed: impl Fn(&str, &dyn std::fmt::Display, &'static str) -> &'static str,
) -> Result<(), &'static str> {
    let config_path = config_path_of(home);
    write_config_object_locked(home, config)
        .map_err(|e| failed("write config.yaml", &e, ERR_HOME_WRITE))?;
    write_env().map_err(|e| {
        let reason = failed("write .env", &e, ERR_HOME_WRITE);
        let restored = match config_before {
            Some(text) => hermes_config::atomic_write_config_file(&config_path, text.as_bytes())
                .map_err(|e| e.to_string()),
            // This call created it.
            None => std::fs::remove_file(&config_path).map_err(|e| e.to_string()),
        };
        match restored {
            Ok(()) => reason,
            Err(e) => failed("put config.yaml back", &e, ERR_HOME_PARTIAL),
        }
    })
}

/// The mapping a profile's `config.yaml` holds; none for a missing or blank
/// file. Anything else is the owner's to repair, and the error names only the
/// kind of trouble: the parser's own message can quote the file.
fn settings_object(text: Option<&str>) -> Result<Map<String, Value>, &'static str> {
    let Some(text) = text.filter(|text| !text.trim().is_empty()) else {
        return Ok(Map::new());
    };
    match hermes_yaml::parse_yaml_to_value(text) {
        Ok(Value::Null) => Ok(Map::new()),
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err("is not a mapping"),
        Err(_) => Err("does not parse"),
    }
}

/// The values of `approvals.mode`.
pub(crate) const APPROVAL_MODES: [&str; 3] = ["manual", "smart", "off"];
const ERR_APPROVAL_MODE: &str = "this is not an approval mode";
const ERR_SETTING_CONFIG: &str =
    "config.yaml is invalid or holds something other than settings where this one belongs";

/// Make `mode`, one of [`APPROVAL_MODES`], the profile's `approvals.mode`.
/// On an error the settings are as they were.
pub(crate) fn save_approval_mode(home: &Path, mode: &str) -> Result<(), &'static str> {
    if !APPROVAL_MODES.contains(&mode) {
        return Err(ERR_APPROVAL_MODE);
    }
    save_setting(home, "approvals", "mode", mode)
}

/// Make `effort` the profile's `agent.reasoning_effort`.
pub(crate) fn save_reasoning_effort(home: &Path, effort: &str) -> Result<(), &'static str> {
    save_setting(home, "agent", "reasoning_effort", effort)
}

/// Make `tier` the profile's `agent.service_tier`.
pub(crate) fn save_service_tier(home: &Path, tier: &str) -> Result<(), &'static str> {
    save_setting(home, "agent", "service_tier", tier)
}

/// Set `<section>.<key>` in the profile's own `config.yaml`, which is read
/// again under the lock so that a change made meanwhile is kept.
fn save_setting(home: &Path, section: &str, key: &str, value: &str) -> Result<(), &'static str> {
    let failed = |what: &str, cause: &dyn std::fmt::Display, reason: &'static str| {
        eprintln!("hermes-daemon messaging: {section}.{key}: {what}: {cause}");
        reason
    };
    let _lock = hermes_config::ConfigWriteLock::acquire(home)
        .map_err(|e| failed("lock", &e, ERR_HOME_LOCK))?;
    let text = read_profile_text(&config_path_of(home))
        .map_err(|e| failed("read config.yaml", &e, ERR_HOME_READ))?;
    let mut config = settings_object(text.as_deref())
        .map_err(|cause| failed("config.yaml", &cause, ERR_SETTING_CONFIG))?;
    let entry = config.entry(section.to_owned()).or_insert(Value::Null);
    if entry.is_null() {
        *entry = Value::Object(Map::new());
    }
    let Value::Object(settings) = entry else {
        return Err(failed(section, &"is not a mapping", ERR_SETTING_CONFIG));
    };
    settings.insert(key.to_owned(), json!(value));
    write_config_object_locked(home, &config)
        .map_err(|e| failed("write config.yaml", &e, ERR_HOME_WRITE))
}

const ONBOARDING_TTL_SECONDS: u64 = 600;

// ---- Telegram onboarding -----------------------------------------------------
//
// Python's flow mints a pairing at the Nous setup service
// (`POST /v1/telegram/pairings`) and polls it until the user claims a
// bot. The Rust equivalent first step required here is the pure
// token-validation call: when this profile already carries a
// `TELEGRAM_BOT_TOKEN`, validate it with Bot API `getMe` (5 s timeout,
// injectable base URL) and carry the pairing locally from there.

const TELEGRAM_SESSION_NOT_FOUND: &str = "Telegram setup session was not found. Start a new setup.";
const TELEGRAM_DEFAULT_API_BASE: &str = "https://api.telegram.org";
/// Longest the bot check may take, connecting included.
const TELEGRAM_CHECK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
/// Longest part of a Bot API refusal that is passed on.
const TELEGRAM_REFUSAL_CHARS: usize = 200;

fn telegram_onboarding_path(home: &Path) -> PathBuf {
    pairing_dir(home).join("telegram-onboarding.json")
}

fn telegram_records(home: &Path) -> Map<String, Value> {
    read_json_object(&telegram_onboarding_path(home))
}

fn prune_telegram_records(home: &Path, records: &mut Map<String, Value>) -> ApiResult<()> {
    let now = now_unix_s() as f64;
    records.retain(|_, rec| {
        rec.get("expires_at_ts")
            .and_then(Value::as_f64)
            .is_none_or(|exp| exp > now)
    });
    write_json_object(&telegram_onboarding_path(home), records)
}

fn telegram_ready_payload(record: &Value) -> Value {
    json!({
        "status": "ready",
        "bot_username": record.get("bot_username").cloned().unwrap_or(Value::Null),
        "owner_user_id": record.get("owner_user_id").cloned().unwrap_or(Value::Null),
        "expires_at": record.get("expires_at").cloned().unwrap_or(Value::Null),
    })
}

/// The Bot API server to check tokens against: `TELEGRAM_BOT_API_BASE_URL`
/// or Telegram's own.
pub fn telegram_api_base() -> String {
    std::env::var("TELEGRAM_BOT_API_BASE_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| TELEGRAM_DEFAULT_API_BASE.to_owned())
}

/// Ask the Bot API at `api_base` whose `token` this is (`getMe`): the bot's
/// username, empty when it reports none.
///
/// The token is part of the request URL, so redirects are not followed and
/// no error names the URL.
pub async fn validate_bot(token: &str, api_base: &str) -> Result<String, String> {
    let base = api_base.trim().trim_end_matches('/');
    let failed = |e: reqwest::Error| {
        let cause = if e.is_timeout() {
            format!(
                "no answer within {} seconds",
                TELEGRAM_CHECK_TIMEOUT.as_secs()
            )
        } else if e.is_connect() {
            "could not connect".to_owned()
        } else {
            e.without_url().to_string()
        };
        format!("Telegram Bot API getMe failed: {cause}")
    };
    let client = reqwest::Client::builder()
        .timeout(TELEGRAM_CHECK_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(failed)?;
    let response = client
        .get(format!("{base}/bot{token}/getMe"))
        .send()
        .await
        .map_err(failed)?;
    if response.status().is_redirection() {
        return Err(
            "Telegram Bot API getMe failed: the server answered with a redirect, \
             which is not followed"
                .to_owned(),
        );
    }
    let parsed: Value = response.json().await.map_err(|e| {
        if e.is_decode() {
            "Telegram Bot API returned an invalid response".to_owned()
        } else {
            failed(e)
        }
    })?;
    if parsed.get("ok").and_then(Value::as_bool) != Some(true) {
        let said = parsed.get("description").and_then(Value::as_str);
        return Err(match said {
            Some(said) => said
                .replace(token, "[token]")
                .chars()
                .filter(|c| !c.is_control())
                .take(TELEGRAM_REFUSAL_CHARS)
                .collect(),
            None => "Telegram Bot API rejected the bot token.".to_owned(),
        });
    }
    Ok(parsed["result"]["username"]
        .as_str()
        .unwrap_or_default()
        .to_owned())
}

const TELEGRAM_TOKEN_VAR: &str = "TELEGRAM_BOT_TOKEN";
const TELEGRAM_USERS_VAR: &str = "TELEGRAM_ALLOWED_USERS";
const TELEGRAM_ALLOW_ALL_VAR: &str = "TELEGRAM_ALLOW_ALL_USERS";
const TELEGRAM_WEBHOOK_URL_VAR: &str = "TELEGRAM_WEBHOOK_URL";
const TELEGRAM_WEBHOOK_SECRET_VAR: &str = "TELEGRAM_WEBHOOK_SECRET";
const TELEGRAM_HOME_VAR: &str = "TELEGRAM_HOME_CHANNEL";
/// Name of a home chat that was given without one.
const DEFAULT_HOME_NAME: &str = "Home";

/// An allowed user is not a positive number.
pub const ERR_TELEGRAM_USERS: &str = "Allowed Telegram user IDs must be numeric.";
const ERR_TELEGRAM_ADMIN: &str = "The admin must be one of the allowed Telegram user IDs.";
const ERR_TELEGRAM_VALUE: &str =
    "one of the values holds a character that the settings file cannot keep";

/// How a Telegram bot gets its updates.
pub enum TelegramUpdates {
    /// The gateway asks Telegram.
    Polling,
    /// Telegram calls the gateway at `url`, presenting `secret`.
    Webhook { url: String, secret: String },
}

/// The answers of a Telegram setup, for [`save_telegram`]. It holds secrets,
/// so it has no `Debug`.
pub struct TelegramSettings {
    /// The bot token. One equal to the saved token is not written again.
    pub token: String,
    /// The only users admitted without pairing; none means private pairing.
    pub users: Vec<String>,
    /// One of `users` to add to the admins of direct messages.
    pub admin: Option<String>,
    /// The home chat and the topic in it; `None` keeps what is configured.
    pub home: Option<(String, Option<String>)>,
    /// Polling or webhook.
    pub updates: TelegramUpdates,
}

/// What a profile's files already hold for Telegram. It holds secrets, so it
/// has no `Debug`.
pub struct SavedTelegram {
    pub token: Option<String>,
    pub webhook_url: Option<String>,
    pub webhook_secret: Option<String>,
    /// Whether a home chat is configured.
    pub has_home: bool,
}

/// The settings a profile's files give it, without the process environment.
fn file_secrets(profile: &ProfileInfo) -> ProfileSecrets {
    isolated_secrets(profile, &ProcessEnvSnapshot::default())
}

/// Read the Telegram settings `profile` has saved.
pub fn saved_telegram(profile: &ProfileInfo) -> Result<SavedTelegram, &'static str> {
    let config = crate::serve::read_profile_doc_checked(&profile.home)?;
    let secrets = file_secrets(profile);
    let get = |key: &str| {
        secrets
            .get(key)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    Ok(SavedTelegram {
        token: get(TELEGRAM_TOKEN_VAR),
        webhook_url: get(TELEGRAM_WEBHOOK_URL_VAR),
        webhook_secret: get(TELEGRAM_WEBHOOK_SECRET_VAR),
        has_home: get(TELEGRAM_HOME_VAR).is_some()
            || !config["platforms"]["telegram"]["home_channel"].is_null(),
    })
}

/// Configure and enable Telegram in `profile`: `platforms.telegram` in its
/// `config.yaml` and the `TELEGRAM_*` variables in its `.env`.
///
/// The result is built with the gateway's own Telegram factory before
/// anything is written, under the environment `env` the gateway would see.
/// Refused are settings the factory refuses, a bot another profile already
/// runs, a setting in `env` that would override an answer, and one that
/// admits everybody in spite of the answers. Both files are read before
/// either is written and stay locked until both are, so on an error they are
/// as they were, except for [`ERR_HOME_PARTIAL`], which says otherwise. No
/// error carries a value.
///
/// A setting that goes is set blank rather than removed: a blank one also
/// hides the value in the Python home's `.env`. Webhook settings go only
/// when the profile changes from webhook to polling.
pub fn save_telegram(
    profile: &ProfileInfo,
    env: &ProcessEnvSnapshot,
    settings: &TelegramSettings,
) -> Result<(), String> {
    let failed = |what: &str, cause: &dyn std::fmt::Display, reason: &'static str| {
        eprintln!("hermes-daemon messaging: telegram setup: {what}: {cause}");
        reason
    };
    let is_user = |id: &String| {
        id.bytes().all(|b| b.is_ascii_digit()) && id.parse::<i64>().is_ok_and(|n| n > 0)
    };
    if !settings.users.iter().all(is_user) {
        return Err(ERR_TELEGRAM_USERS.to_owned());
    }
    if let Some(admin) = &settings.admin
        && !settings.users.contains(admin)
    {
        return Err(ERR_TELEGRAM_ADMIN.to_owned());
    }

    let home = profile.home.as_path();
    let _lock = hermes_config::ConfigWriteLock::acquire(home)
        .map_err(|e| failed("lock", &e, ERR_HOME_LOCK))?;
    let config_before = read_profile_text(&config_path_of(home))
        .map_err(|e| failed("read config.yaml", &e, ERR_HOME_READ))?;
    let env_before = read_profile_text(&env_path_of(home))
        .map_err(|e| failed("read .env", &e, ERR_HOME_READ))?
        .unwrap_or_default();
    let original = settings_object(config_before.as_deref())
        .map_err(|cause| failed("config.yaml", &cause, ERR_HOME_CONFIG))?;
    let saved = file_secrets(profile);
    let saved = |key: &str| saved.get(key).map(str::trim).unwrap_or_default().to_owned();

    // `.env`: what every answer comes to.
    let thread_var = format!("{TELEGRAM_HOME_VAR}{HOME_ENV_THREAD_SUFFIX}");
    let name_var = format!("{TELEGRAM_HOME_VAR}{HOME_ENV_NAME_SUFFIX}");
    let users = settings.users.join(",");
    let mut wanted = vec![
        (TELEGRAM_TOKEN_VAR, settings.token.as_str()),
        (TELEGRAM_USERS_VAR, users.as_str()),
    ];
    let mut cleared: Vec<&str> = Vec::new();
    match &settings.updates {
        TelegramUpdates::Polling => {
            wanted.push((TELEGRAM_WEBHOOK_URL_VAR, ""));
            if !saved(TELEGRAM_WEBHOOK_URL_VAR).is_empty() {
                cleared.push(TELEGRAM_WEBHOOK_SECRET_VAR);
            }
        }
        TelegramUpdates::Webhook { url, secret } => {
            wanted.push((TELEGRAM_WEBHOOK_URL_VAR, url));
            wanted.push((TELEGRAM_WEBHOOK_SECRET_VAR, secret));
        }
    }
    let mut removes: Vec<&str> = Vec::new();
    if let Some((chat, thread)) = &settings.home {
        wanted.push((TELEGRAM_HOME_VAR, chat));
        wanted.push((&thread_var, thread.as_deref().unwrap_or_default()));
        // A title given to the previous chat does not fit another one.
        if saved(TELEGRAM_HOME_VAR) != *chat {
            removes.push(&name_var);
        }
    }
    let shell = |key: &str| {
        env.get(key)
            .filter(|_| profile.name == hermes_home::DEFAULT_PROFILE)
    };
    if let Some((key, _)) = wanted
        .iter()
        .find(|(key, value)| shell(key).is_some_and(|set| set.trim() != *value))
    {
        return Err(format!(
            "{key} is set in the environment of this command, where it overrides the profile's \
             settings. Unset it, then run the setup again."
        ));
    }
    let updates: Vec<(&str, &str)> = wanted
        .into_iter()
        .chain(cleared.into_iter().map(|key| (key, "")))
        .filter(|(key, value)| saved(key) != *value)
        .collect();
    if !updates
        .iter()
        .all(|(_, value)| value.is_empty() || is_plain_id(value))
    {
        return Err(ERR_TELEGRAM_VALUE.to_owned());
    }

    // `config.yaml`.
    let mut config = original.clone();
    let not_settings = |key: &str| failed(key, &"is not a mapping", ERR_HOME_CONFIG);
    let section = mapping_at(&mut config, &["platforms", "telegram"]).map_err(not_settings)?;
    section.insert("enabled".to_owned(), json!(true));
    if let Some((chat, thread)) = &settings.home {
        let before = section.get("home_channel").unwrap_or(&Value::Null);
        let same_chat = match &before["chat_id"] {
            Value::String(id) => id == chat,
            Value::Number(id) => id.to_string() == *chat,
            _ => false,
        };
        let name = before["name"]
            .as_str()
            .filter(|_| same_chat)
            .unwrap_or(DEFAULT_HOME_NAME)
            .to_owned();
        let entry = home_channel_entry("telegram", chat, thread.as_deref(), &name);
        section.insert("home_channel".to_owned(), entry);
    }
    if let Some(admin) = &settings.admin {
        let extra = mapping_at(section, &["extra"]).map_err(not_settings)?;
        add_admin(extra, admin).map_err(|cause| failed("config.yaml", &cause, ERR_HOME_CONFIG))?;
    }

    // What the gateway would make of both. Every variable the factory reads
    // is given here, blank where unset, so none comes from the old `.env`.
    let next = ProcessEnvSnapshot::from_vars(MESSAGING_ENV_KEYS.iter().map(|key| {
        let update = updates.iter().find(|(name, _)| name == key);
        let value = match (shell(key), update) {
            (Some(set), _) => set.to_owned(),
            (None, Some((_, value))) => (*value).to_owned(),
            (None, None) => saved(key),
        };
        (*key, value)
    }));
    let secrets = ProfileSecrets::load(&next, home, None);
    let build = |config: &Map<String, Value>| -> Result<Binding, &'static str> {
        telegram::build(&Boot {
            profile,
            config: &Value::Object(config.clone()),
            secrets: &secrets,
        })?
        .ok_or(telegram::ERR_NO_TOKEN)
    };
    let mut binding = build(&config)?;
    if settings.users.is_empty() && binding.dm != DmRule::Pair {
        // Another grant or an earlier choice suppresses pairing, which was
        // asked for here. The platform's own choice wins over both.
        mapping_at(&mut config, &["platforms", "telegram", "extra"])
            .map_err(not_settings)?
            .insert("unauthorized_dm_behavior".to_owned(), json!("pair"));
        binding = build(&config)?;
    }
    if let Some(key) = open_access(&binding, &secrets) {
        return Err(format!(
            "{key} lets anyone use the bot, which conflicts with {}. Remove that setting, then \
             run the setup again.",
            if settings.users.is_empty() {
                "private pairing"
            } else {
                "a list of allowed users"
            }
        ));
    }
    if let Some(owner) = profile_running(&binding.account, profile, env) {
        return Err(format!(
            "this bot is already configured in profile '{owner}', and one bot can serve only one \
             profile. Create another bot for this one."
        ));
    }

    let text = edited_env(&env_before, &updates, &removes);
    let write_env = || write_credentials_locked(home, &text);
    if config == original {
        // Writing it would only lose its comments.
        return write_env().map_err(|e| failed("write .env", &e, ERR_HOME_WRITE).to_owned());
    }
    write_both_locked(home, &config, config_before.as_deref(), write_env, failed)
        .map_err(str::to_owned)
}

/// Add `id` to `allow_admin_from`, which may be a list, one id, or ids
/// separated by commas.
fn add_admin(extra: &mut Map<String, Value>, id: &str) -> Result<(), &'static str> {
    let admins = extra
        .entry("allow_admin_from".to_owned())
        .or_insert(Value::Null);
    let listed = match admins.take() {
        Value::Null => Vec::new(),
        Value::Array(ids) => ids,
        Value::String(ids) => parse_list(&ids),
        one @ Value::Number(_) => vec![one],
        _ => return Err("allow_admin_from is not a list"),
    };
    let names_id = |value: &Value| match value {
        Value::String(text) => text.trim() == id,
        Value::Number(number) => number.to_string() == id,
        _ => false,
    };
    let known = listed.iter().any(names_id);
    let added = (!known).then(|| json!(id));
    *admins = Value::Array(listed.into_iter().chain(added).collect());
    Ok(())
}

/// The nonblank parts of a comma separated list, in order.
fn parse_list(text: &str) -> Vec<Value> {
    text.split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| json!(part))
        .collect()
}

/// The setting that admits people the operator did not name, if one does.
/// With a list of allowed users, what is open to a group is left to the
/// operator; without one nobody may get in unpaired.
fn open_access(binding: &Binding, secrets: &ProfileSecrets) -> Option<&'static str> {
    let wildcard = |key: &str| {
        secrets
            .get(key)
            .is_some_and(|raw| parse_allowlist(raw).contains("*"))
    };
    let switched_on = |key: &str| {
        secrets.get(key).is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    };
    if binding.admission.allow_all_users {
        return Some(TELEGRAM_ALLOW_ALL_VAR);
    }
    if wildcard("GATEWAY_ALLOWED_USERS") {
        return Some("GATEWAY_ALLOWED_USERS");
    }
    if !binding.admission.allowed_users.is_empty() {
        return None;
    }
    // The global switch loses against a list of users.
    let global_users = secrets.get("GATEWAY_ALLOWED_USERS").map(parse_allowlist);
    if switched_on("GATEWAY_ALLOW_ALL_USERS") && global_users.is_none_or(|ids| ids.is_empty()) {
        return Some("GATEWAY_ALLOW_ALL_USERS");
    }
    [
        "TELEGRAM_GROUP_ALLOWED_USERS",
        "TELEGRAM_GROUP_ALLOWED_CHATS",
    ]
    .into_iter()
    .find(|key| wildcard(key))
}

/// The other profile whose Telegram bot is `account`. The gateway starts no
/// bot at all while two profiles share one. A profile whose own settings are
/// broken runs none.
fn profile_running(
    account: &str,
    profile: &ProfileInfo,
    env: &ProcessEnvSnapshot,
) -> Option<String> {
    enumerate_profiles(&profile.root, profile.python_root.as_deref())
        .into_iter()
        .filter(|other| other.name != profile.name)
        .find(|other| {
            let Ok(config) = crate::serve::read_profile_doc_checked(&other.home) else {
                return false;
            };
            let boot = Boot {
                profile: other,
                config: &config,
                secrets: &isolated_secrets(other, env),
            };
            matches!(telegram::build(&boot), Ok(Some(binding)) if binding.account == account)
        })
        .map(|other| other.name)
}

/// `.env` write that also takes the file away from other users: a new one is
/// the owner's alone, and an existing one keeps only what it gives its group.
fn write_credentials_locked(home: &Path, text: &str) -> Result<(), hermes_config::ConfigError> {
    let path = env_path_of(home);
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(&path).map_or(0o600, |meta| meta.permissions().mode() & 0o770)
    };
    #[cfg(not(unix))]
    let mode = 0o600;
    hermes_config::atomic_write_with_mode(&path, text.as_bytes(), mode)
}

/// `POST /api/messaging/telegram/onboarding/start` `{bot_name?, profile?}`.
/// With a token already in this profile's `.env`, validates it via
/// `getMe` and returns the Python start shape; without one, returns
/// the structured `not_configured` state (the Python QR pairing
/// service is listed as unresolved).
pub async fn start_telegram_onboarding(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let home = match body_profile_home(&state, &uri, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let expires_at_ts = now_unix_s() + ONBOARDING_TTL_SECONDS;
    let expires_at = iso_from_unix(expires_at_ts);
    let env = read_env_file(&home);
    let token = env
        .get("TELEGRAM_BOT_TOKEN")
        .map(|v| v.trim().to_owned())
        .unwrap_or_default();
    if token.is_empty() {
        return Json(json!({
            "pairing_id": "",
            "suggested_username": "",
            "deep_link": "",
            "qr_payload": "",
            "expires_at": expires_at,
            "status": "not_configured",
            "error": "TELEGRAM_BOT_TOKEN is not set in this profile's .env. Add a bot token from BotFather, or use the Telegram QR setup in the Python dashboard.",
        }))
        .into_response();
    }
    let base = body_str_field(&body, "api_base_url")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(telegram_api_base);
    let username = match validate_bot(&token, &base).await {
        Ok(username) => username,
        Err(detail) => return err(StatusCode::BAD_GATEWAY, detail),
    };
    let pairing_id = random_id();
    let mut records = telegram_records(&home);
    records.insert(
        pairing_id.clone(),
        json!({
            "bot_token": token,
            "bot_username": if username.is_empty() { Value::Null } else { json!(username) },
            "owner_user_id": Value::Null,
            "expires_at": expires_at,
            "expires_at_ts": expires_at_ts as f64,
        }),
    );
    if let Err(e) = write_json_object(&telegram_onboarding_path(&home), &records) {
        return e;
    }
    let deep_link = if username.is_empty() {
        String::new()
    } else {
        format!("https://t.me/{username}")
    };
    Json(json!({
        "pairing_id": pairing_id,
        "suggested_username": username,
        "deep_link": deep_link.clone(),
        "qr_payload": deep_link,
        "expires_at": expires_at,
        "status": "ready",
        "bot_username": if username.is_empty() { Value::Null } else { json!(username) },
    }))
    .into_response()
}

/// `GET /api/messaging/telegram/onboarding/{pairing_id}` (Python
/// `waiting`/`ready` shapes; a validated-token pairing is `ready`).
pub async fn get_telegram_onboarding_status(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(pairing_id): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let mut records = telegram_records(&home);
    if let Err(e) = prune_telegram_records(&home, &mut records) {
        return e;
    }
    let Some(record) = records.get(&pairing_id) else {
        return not_found(TELEGRAM_SESSION_NOT_FOUND);
    };
    if record
        .get("bot_token")
        .and_then(Value::as_str)
        .is_some_and(|t| !t.is_empty())
    {
        return Json(telegram_ready_payload(record)).into_response();
    }
    Json(json!({
        "status": "waiting",
        "expires_at": record.get("expires_at").cloned().unwrap_or(Value::Null),
    }))
    .into_response()
}

/// `POST /api/messaging/telegram/onboarding/{id}/apply`
/// `{allowed_user_ids:[...], profile?}`: saves the validated token and
/// numeric allowlist to this profile's `.env`, enables the platform.
pub async fn apply_telegram_onboarding(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(pairing_id): AxPath<String>,
    Json(body): Json<Value>,
) -> Response {
    let Some(raw_ids) = body.get("allowed_user_ids").and_then(Value::as_array) else {
        return bad("allowed_user_ids must be an array");
    };
    let mut ids: Vec<String> = Vec::new();
    for raw in raw_ids {
        let text = raw.as_str().unwrap_or_default().trim();
        if text.is_empty() || !text.chars().all(|c| c.is_ascii_digit()) {
            return bad(ERR_TELEGRAM_USERS);
        }
        if !ids.contains(&text.to_owned()) {
            ids.push(text.to_owned());
        }
    }
    if ids.is_empty() {
        return bad("Add at least one allowed Telegram user ID.");
    }
    let home = match body_profile_home(&state, &uri, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let mut records = telegram_records(&home);
    let Some(record) = records.get(&pairing_id).cloned() else {
        return not_found(TELEGRAM_SESSION_NOT_FOUND);
    };
    let bot_token = record
        .get("bot_token")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if bot_token.is_empty() {
        return err(StatusCode::CONFLICT, "Telegram setup is not ready yet.");
    }
    let bot_username = record.get("bot_username").cloned().unwrap_or(Value::Null);
    let joined = ids.join(",");
    let updates = [
        ("TELEGRAM_BOT_TOKEN", bot_token.as_str()),
        ("TELEGRAM_ALLOWED_USERS", joined.as_str()),
    ];
    if let Err(e) = save_platform_settings(&home, "telegram", Some(true), &updates, &[]) {
        return e;
    }
    records.remove(&pairing_id);
    if let Err(e) = write_json_object(&telegram_onboarding_path(&home), &records) {
        return e;
    }
    Json(json!({
        "ok": true,
        "platform": "telegram",
        "bot_username": bot_username,
        "needs_restart": true,
    }))
    .into_response()
}

/// `DELETE /api/messaging/telegram/onboarding/{pairing_id}`.
pub async fn cancel_telegram_onboarding(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(pairing_id): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let mut records = telegram_records(&home);
    records.remove(&pairing_id);
    if let Err(e) = write_json_object(&telegram_onboarding_path(&home), &records) {
        return e;
    }
    Json(json!({ "ok": true })).into_response()
}

// ---- WhatsApp onboarding -----------------------------------------------------
//
// Python spawns the Baileys bridge (`bridge.js --pair-only`) to mint a
// QR pairing session. The Rust daemon does not spawn Node bridges, so
// `start` resolves the already-linked case from this profile's own
// session `creds.json` (Python `_whatsapp_linked_account_from_session`)
// and otherwise returns the structured error state. Records live as
// one JSON file per pairing under `platforms/whatsapp/onboarding/`.

const WHATSAPP_SESSION_NOT_FOUND: &str = "WhatsApp setup session was not found. Start a new setup.";
const WHATSAPP_BRIDGE_UNAVAILABLE: &str = "WhatsApp QR pairing needs the Baileys bridge process, which the Rust daemon does not spawn. Link WhatsApp from the Python gateway, or set WHATSAPP_ENABLED/WHATSAPP_MODE/WHATSAPP_ALLOWED_USERS in this profile's .env and restart the gateway.";

fn whatsapp_session_dir(home: &Path) -> PathBuf {
    home.join("platforms").join("whatsapp").join("session")
}

fn whatsapp_onboarding_dir(home: &Path) -> PathBuf {
    home.join("platforms").join("whatsapp").join("onboarding")
}

fn whatsapp_record_path(home: &Path, pairing_id: &str) -> PathBuf {
    whatsapp_onboarding_dir(home).join(format!("{pairing_id}.json"))
}

fn normalize_whatsapp_mode(value: Option<&str>) -> Result<String, Response> {
    let mode = value.unwrap_or("bot").trim().to_ascii_lowercase();
    let mode = if mode.is_empty() {
        "bot".to_owned()
    } else {
        mode
    };
    if mode != "bot" && mode != "self-chat" {
        return Err(bad("WhatsApp mode must be 'bot' or 'self-chat'."));
    }
    Ok(mode)
}

fn normalize_whatsapp_users(value: &str) -> String {
    value
        .split(',')
        .map(|part| part.replace(' ', ""))
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(",")
}

fn whatsapp_phone_from(identifier: &str) -> Option<String> {
    let head = identifier.split('@').next().unwrap_or("");
    let head = head.split(':').next().unwrap_or("");
    let digits: String = head.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        Some(digits)
    }
}

fn first_str(candidates: &[&Value], keys: &[&str]) -> Option<String> {
    for candidate in candidates {
        for key in keys {
            if let Some(text) = candidate.get(*key).and_then(Value::as_str) {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
    }
    None
}

/// `(account_id, account_name, account_phone)` from the profile's own
/// Baileys `creds.json`, mirroring Python's candidate walk.
fn whatsapp_linked_account(home: &Path) -> (Option<String>, Option<String>, Option<String>) {
    let Ok(text) = std::fs::read_to_string(whatsapp_session_dir(home).join("creds.json")) else {
        return (None, None, None);
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let Ok(payload) = serde_json::from_str::<Value>(text) else {
        return (None, None, None);
    };
    let empty = json!({});
    let candidates = [
        payload.get("me").unwrap_or(&empty),
        payload.get("account").unwrap_or(&empty),
        &payload,
    ];
    let account_id = first_str(&candidates, &["id", "jid", "lid"]);
    let account_name = first_str(&candidates, &["name", "verifiedName", "notify", "pushName"]);
    let phone = account_id.as_deref().and_then(whatsapp_phone_from);
    (account_id, account_name, phone)
}

fn whatsapp_payload(pairing_id: &str, record: &Value) -> Value {
    json!({
        "pairing_id": pairing_id,
        "status": record.get("status").cloned().unwrap_or(Value::Null),
        "qr_payload": record.get("qr_payload").cloned().unwrap_or(Value::Null),
        "expires_at": record.get("expires_at").cloned().unwrap_or(Value::Null),
        "mode": record.get("mode").cloned().unwrap_or(Value::Null),
        "allowed_users": record.get("allowed_users").cloned().unwrap_or(Value::Null),
        "account_id": record.get("account_id").cloned().unwrap_or(Value::Null),
        "account_name": record.get("account_name").cloned().unwrap_or(Value::Null),
        "account_phone": record.get("account_phone").cloned().unwrap_or(Value::Null),
        "error": record.get("error").cloned().unwrap_or(Value::Null),
    })
}

fn save_whatsapp_record(home: &Path, pairing_id: &str, record: &Value) -> ApiResult<()> {
    let map = record.as_object().cloned().unwrap_or_default();
    write_json_object(&whatsapp_record_path(home, pairing_id), &map)
}

fn load_whatsapp_record(home: &Path, pairing_id: &str) -> Option<Value> {
    let path = whatsapp_record_path(home, pairing_id);
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str::<Value>(&text) {
        Ok(v @ Value::Object(_)) => Some(v),
        _ => None,
    }
}

/// `POST /api/messaging/whatsapp/onboarding/start`
/// `{mode?, allowed_users?, reset_session?, profile?}`.
pub async fn start_whatsapp_onboarding(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let mode = match normalize_whatsapp_mode(body.get("mode").and_then(Value::as_str)) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let allowed_users = normalize_whatsapp_users(
        body.get("allowed_users")
            .and_then(Value::as_str)
            .unwrap_or(""),
    );
    let reset_session = body.get("reset_session").and_then(Value::as_bool) == Some(true);
    let home = match body_profile_home(&state, &uri, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let env = read_env_file(&home);
    let bridge_configured = env_is_set(&env, "WHATSAPP_BRIDGE_URL")
        || env_is_set(&env, "BAILEYS_BRIDGE_URL")
        || env_is_set(&env, "WHATSAPP_BRIDGE_TOKEN");
    let expires_at_ts = now_unix_s() + ONBOARDING_TTL_SECONDS;
    let creds_path = whatsapp_session_dir(&home).join("creds.json");
    let mut record = json!({
        "status": "error",
        "qr_payload": Value::Null,
        "expires_at": iso_from_unix(expires_at_ts),
        "expires_at_ts": expires_at_ts as f64,
        "mode": mode,
        "allowed_users": allowed_users,
        "account_id": Value::Null,
        "account_name": Value::Null,
        "account_phone": Value::Null,
        "error": WHATSAPP_BRIDGE_UNAVAILABLE,
        "bridge_configured": bridge_configured,
    });
    if creds_path.exists() && !reset_session {
        let (account_id, account_name, account_phone) = whatsapp_linked_account(&home);
        record["status"] = json!("connected");
        record["error"] = Value::Null;
        record["account_id"] = account_id.map_or(Value::Null, |v| json!(v));
        record["account_name"] = account_name.map_or(Value::Null, |v| json!(v));
        record["account_phone"] = account_phone.map_or(Value::Null, |v| json!(v));
    } else if creds_path.exists() && reset_session {
        // Python backs the session up before re-pairing; mirror with
        // a rename aside (never a delete) in the session's own dir.
        let backup = whatsapp_session_dir(&home).join(format!("creds.json.reset-{}", now_unix_s()));
        if std::fs::rename(&creds_path, &backup).is_err() {
            let _ = std::fs::copy(&creds_path, &backup);
        }
    }
    let pairing_id = random_id();
    if let Err(e) = save_whatsapp_record(&home, &pairing_id, &record) {
        return e;
    }
    let mut payload = whatsapp_payload(&pairing_id, &record);
    payload["bridge_configured"] = json!(bridge_configured);
    Json(payload).into_response()
}

/// `GET /api/messaging/whatsapp/onboarding/{pairing_id}`.
pub async fn get_whatsapp_onboarding_status(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(pairing_id): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let mut record = match load_whatsapp_record(&home, &pairing_id) {
        Some(record) => record,
        None => return not_found(WHATSAPP_SESSION_NOT_FOUND),
    };
    let status = record
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let expired = record
        .get("expires_at_ts")
        .and_then(Value::as_f64)
        .is_some_and(|exp| (now_unix_s() as f64) > exp);
    if expired && status != "connected" && status != "error" {
        record["status"] = json!("expired");
        let _ = save_whatsapp_record(&home, &pairing_id, &record);
        return err(
            StatusCode::GONE,
            record
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("WhatsApp setup expired.")
                .to_owned(),
        );
    }
    if status == "expired" {
        return err(
            StatusCode::GONE,
            record
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("WhatsApp setup expired.")
                .to_owned(),
        );
    }
    Json(whatsapp_payload(&pairing_id, &record)).into_response()
}

/// `POST /api/messaging/whatsapp/onboarding/{id}/apply`
/// `{mode?, allowed_users?, profile?}`: persists the linked-session
/// setup to this profile's `.env` + `config.yaml` (Python apply).
pub async fn apply_whatsapp_onboarding(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(pairing_id): AxPath<String>,
    Json(body): Json<Value>,
) -> Response {
    let home = match body_profile_home(&state, &uri, &body) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let record = match load_whatsapp_record(&home, &pairing_id) {
        Some(record) => record,
        None => return not_found(WHATSAPP_SESSION_NOT_FOUND),
    };
    if record.get("status").and_then(Value::as_str) != Some("connected") {
        return err(StatusCode::CONFLICT, "WhatsApp setup is not connected yet.");
    }
    let record_mode = record
        .get("mode")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let mode = match normalize_whatsapp_mode(
        body.get("mode")
            .and_then(Value::as_str)
            .or(record_mode.as_deref()),
    ) {
        Ok(m) => m,
        Err(e) => return e,
    };
    let mut allowed_users = match body.get("allowed_users") {
        Some(Value::String(text)) => normalize_whatsapp_users(text),
        _ => record
            .get("allowed_users")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
    };
    if mode == "self-chat" && allowed_users.is_empty() {
        allowed_users = record
            .get("account_phone")
            .and_then(Value::as_str)
            .or_else(|| record.get("account_id").and_then(Value::as_str))
            .unwrap_or_default()
            .to_owned();
    }
    let mut updates: Vec<(&str, &str)> = vec![
        ("WHATSAPP_MODE", mode.as_str()),
        ("WHATSAPP_DM_POLICY", "pairing"),
        ("WHATSAPP_ENABLED", "true"),
    ];
    if !allowed_users.is_empty() {
        updates.push(("WHATSAPP_ALLOWED_USERS", allowed_users.as_str()));
    }
    if let Err(e) = save_platform_settings(&home, "whatsapp", Some(true), &updates, &[]) {
        return e;
    }
    let _ = std::fs::remove_file(whatsapp_record_path(&home, &pairing_id));
    Json(json!({
        "ok": true,
        "platform": "whatsapp",
        "needs_restart": true,
    }))
    .into_response()
}

/// `DELETE /api/messaging/whatsapp/onboarding/{pairing_id}`.
pub async fn cancel_whatsapp_onboarding(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(pairing_id): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let _ = std::fs::remove_file(whatsapp_record_path(&home, &pairing_id));
    Json(json!({ "ok": true })).into_response()
}

// ---- routes ------------------------------------------------------------------

/// All P4 routes. The integrator merges this router into the
/// dashboard router (handlers take `State<DashboardState>`).
pub fn routes() -> axum::Router<crate::dashboard_api::DashboardState> {
    use axum::routing::{get, post, put};
    axum::Router::new()
        .route("/api/messaging/platforms", get(get_messaging_platforms))
        .route(
            "/api/messaging/platforms/signature",
            get(get_messaging_signature),
        )
        .route("/api/messaging/signature", get(get_messaging_signature))
        .route(
            "/api/messaging/signature/verify",
            post(verify_messaging_signature),
        )
        .route("/api/messaging/catalog", get(get_messaging_catalog))
        .route(
            "/api/messaging/platforms/{platform_id}",
            put(update_messaging_platform),
        )
        .route(
            "/api/messaging/platforms/{platform_id}/test",
            post(test_messaging_platform),
        )
        .route(
            "/api/messaging/telegram/onboarding/start",
            post(start_telegram_onboarding),
        )
        .route(
            "/api/messaging/telegram/onboarding/{pairing_id}",
            get(get_telegram_onboarding_status).delete(cancel_telegram_onboarding),
        )
        .route(
            "/api/messaging/telegram/onboarding/{pairing_id}/apply",
            post(apply_telegram_onboarding),
        )
        .route(
            "/api/messaging/whatsapp/onboarding/start",
            post(start_whatsapp_onboarding),
        )
        .route(
            "/api/messaging/whatsapp/onboarding/{pairing_id}",
            get(get_whatsapp_onboarding_status).delete(cancel_whatsapp_onboarding),
        )
        .route(
            "/api/messaging/whatsapp/onboarding/{pairing_id}/apply",
            post(apply_whatsapp_onboarding),
        )
        .route("/api/pairing", get(list_pairing))
        .route("/api/pairing/approve", post(approve_pairing))
        .route("/api/pairing/revoke", post(revoke_pairing))
        .route("/api/pairing/clear-pending", post(clear_pending_pairing))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use std::sync::Arc;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        serde_json::from_slice(&bytes).expect("json body")
    }

    async fn body_status(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        (status, body_json(resp).await)
    }

    fn uri(path: &str) -> axum::http::Uri {
        path.parse().expect("uri")
    }

    fn find_platform<'a>(rows: &'a [Value], id: &str) -> &'a Value {
        rows.iter()
            .find(|row| row.get("id").and_then(Value::as_str) == Some(id))
            .unwrap_or_else(|| panic!("platform {id} present"))
    }

    #[test]
    fn home_save_keeps_everything_else() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "model: m\nplatforms:\n  telegram:\n    enabled: true\n    home_channel:\n      \
             chat_id: -100\n      thread_id: 4\n",
        )
        .expect("config");
        std::fs::write(
            home.join(".env"),
            "# keys\nKEY='a b'\nexport TELEGRAM_HOME_CHANNEL=-100\nTELEGRAM_HOME_CHANNEL=-101\n\
             TELEGRAM_HOME_CHANNEL_NAME=Old\nTELEGRAM_HOME_CHANNEL_THREAD_ID=4\nLAST=1",
        )
        .expect("env");
        save_home(home, "telegram", "42", None, "Ana: #1").expect("saved");
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("env"),
            "# keys\nKEY='a b'\nexport TELEGRAM_HOME_CHANNEL=42\n\
             TELEGRAM_HOME_CHANNEL_THREAD_ID=\nLAST=1\n"
        );
        let config = read_config_object(home).expect("config");
        assert_eq!(
            Value::Object(config),
            json!({"model": "m", "platforms": {"telegram": {
                "enabled": true,
                "home_channel": {"platform": "telegram", "chat_id": "42", "name": "Ana: #1"},
            }}})
        );
    }

    #[test]
    fn home_save_refuses_without_changing_anything() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let read = |name: &str| std::fs::read_to_string(home.join(name)).ok();
        for bad in ["", "1 2", "1\nKEY=x", "\"1", "a#b", "$HOME"] {
            let refused = save_home(home, "telegram", bad, None, "n");
            assert_eq!(refused, Err(ERR_HOME_ID), "{bad:?}");
            let refused = save_home(home, "telegram", "1", Some(bad), "n");
            assert_eq!(refused, Err(ERR_HOME_ID), "{bad:?}");
        }
        let refused = save_home(home, "nowhere", "1", None, "n");
        assert_eq!(refused, Err(ERR_HOME_PLATFORM));
        assert_eq!((read("config.yaml"), read(".env")), (None, None));

        // What is there but is not settings is the owner's to repair.
        for bad in [
            "- a\n",
            "platforms: x\n",
            "platforms:\n  telegram: 3\n",
            "a: [\n",
        ] {
            std::fs::write(home.join("config.yaml"), bad).expect("config");
            let refused = save_home(home, "telegram", "1", None, "n");
            assert_eq!(refused, Err(ERR_HOME_CONFIG), "{bad:?}");
            assert_eq!(
                (read("config.yaml").as_deref(), read(".env")),
                (Some(bad), None)
            );
        }

        // An unreadable `.env` is not an empty one.
        let good = "model: m # mine\n";
        std::fs::write(home.join("config.yaml"), good).expect("config");
        std::fs::write(home.join(".env"), b"KEY=\xff\n").expect("env");
        let refused = save_home(home, "telegram", "1", None, "n");
        assert_eq!(refused, Err(ERR_HOME_READ));
        assert!(save_platform_settings(home, "telegram", Some(true), &[("A", "1")], &[]).is_err());
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env"),
            b"KEY=\xff\n"
        );
        assert_eq!(read("config.yaml").as_deref(), Some(good));
    }

    #[test]
    fn home_save_puts_the_config_back_when_the_env_write_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("config.yaml");
        let fail = |_: &str| {
            assert!(path.exists(), "config.yaml is written first");
            Err(hermes_config::ConfigError::Io {
                path: ".env".to_owned(),
                message: "disk full".to_owned(),
            })
        };
        let refused = save_home_with(home, "telegram", "1", None, "n", fail);
        assert_eq!(refused, Err(ERR_HOME_WRITE));
        assert!(!path.exists());
        let original = "model: m # mine\n";
        std::fs::write(&path, original).expect("config");
        let refused = save_home_with(home, "telegram", "1", None, "n", fail);
        assert_eq!(refused, Err(ERR_HOME_WRITE));
        assert_eq!(std::fs::read_to_string(&path).expect("config"), original);
    }

    #[test]
    fn approval_mode_save_is_what_the_policy_reads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("config.yaml");
        let mode = || hermes_agent::policy::build_policy_snapshot(home, false, false).mode_label;
        std::fs::write(
            &path,
            "model: m\napprovals:\n  deny:\n    - '*prod*'\n  mode: smart\n",
        )
        .expect("config");
        // `off` must come back as the word, not as YAML's false.
        for wanted in ["off", "manual", "smart", "off"] {
            save_approval_mode(home, wanted).expect("saved");
            assert_eq!(mode(), wanted);
        }
        assert_eq!(
            Value::Object(read_config_object(home).expect("config")),
            json!({"model": "m", "approvals": {"deny": ["*prod*"], "mode": "off"}})
        );
        std::fs::remove_file(&path).expect("remove");
        save_approval_mode(home, "smart").expect("a profile without settings");
        assert_eq!(mode(), "smart");
    }

    #[test]
    fn approval_mode_save_refuses_without_changing_anything() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("config.yaml");
        for bad in ["", "OFF", "on", "manual\nx: 1"] {
            assert_eq!(save_approval_mode(home, bad), Err(ERR_APPROVAL_MODE));
        }
        assert!(!path.exists());
        for bad in ["- a\n", "approvals: off-ish\n", "a: [\n"] {
            std::fs::write(&path, bad).expect("config");
            assert_eq!(save_approval_mode(home, "off"), Err(ERR_SETTING_CONFIG));
            assert_eq!(std::fs::read_to_string(&path).expect("config"), bad);
        }
    }

    #[tokio::test]
    async fn platforms_configured_matrix_from_temp_env() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=123456:dummy-token-for-test\nSLACK_BOT_TOKEN=xoxb-dummy\n",
        )
        .expect("write env");
        let state = test_state(dir.path());
        let body = body_json(
            get_messaging_platforms(State(state.clone()), uri("/api/messaging/platforms")).await,
        )
        .await;
        let rows = body["platforms"].as_array().expect("platforms array");
        assert_eq!(rows.len(), PLATFORMS.len());
        let telegram = find_platform(rows, "telegram");
        assert_eq!(telegram["configured"], true);
        assert_eq!(telegram["enabled"], true);
        assert_eq!(telegram["state"], "gateway_stopped");
        // Slack needs BOTH tokens: one set is not configured. Python's
        // ladder checks enablement first (enabled = explicit or
        // configured), so an incomplete platform reads "disabled".
        let slack = find_platform(rows, "slack");
        assert_eq!(slack["configured"], false);
        assert_eq!(slack["enabled"], false);
        assert_eq!(slack["state"], "disabled");
        // Token-free local adapters are configured; whatsapp is flag-driven.
        assert_eq!(find_platform(rows, "buzz")["configured"], true);
        assert_eq!(find_platform(rows, "whatsapp")["configured"], false);
        assert_eq!(find_platform(rows, "whatsapp")["state"], "disabled");
        // Secrets never leak raw; redacted sentinel instead.
        let rendered = body.to_string();
        assert!(!rendered.contains("dummy-token-for-test"));
        assert!(!rendered.contains("xoxb-dummy"));
        let token_row = telegram["env_vars"]
            .as_array()
            .expect("env vars")
            .iter()
            .find(|v| v["key"] == "TELEGRAM_BOT_TOKEN")
            .expect("token row");
        assert!(
            token_row["redacted_value"]
                .as_str()
                .expect("redacted")
                .starts_with("«redacted:")
        );
        assert!(token_row["value"].is_null());

        // Signature endpoint agrees with the list digest, and the
        // digest moves when .env changes.
        let sig1 = body["signature"].as_str().expect("signature").to_owned();
        let sig_body = body_json(
            get_messaging_signature(
                State(state.clone()),
                uri("/api/messaging/platforms/signature"),
            )
            .await,
        )
        .await;
        assert_eq!(sig_body["signature"], sig1);
        assert!(
            sig_body["schemes"]
                .as_array()
                .is_some_and(|s| !s.is_empty())
        );
        std::fs::write(
            dir.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=123456:dummy-token-for-test-longer-value\nSLACK_BOT_TOKEN=xoxb-dummy\nSLACK_APP_TOKEN=xapp-dummy\n",
        )
        .expect("rewrite env");
        let after = body_json(
            get_messaging_platforms(State(state.clone()), uri("/api/messaging/platforms")).await,
        )
        .await;
        assert_ne!(after["signature"], sig1);
        let rows2 = after["platforms"].as_array().expect("platforms2");
        assert_eq!(find_platform(rows2, "slack")["configured"], true);

        // Catalog carries the same rows plus required_env metadata.
        let catalog =
            body_json(get_messaging_catalog(State(state), uri("/api/messaging/catalog")).await)
                .await;
        let cat_rows = catalog["platforms"].as_array().expect("catalog rows");
        assert_eq!(cat_rows.len(), PLATFORMS.len());
        let cat_slack = find_platform(cat_rows, "slack");
        assert_eq!(
            cat_slack["required_env"],
            json!(["SLACK_BOT_TOKEN", "SLACK_APP_TOKEN"])
        );
    }

    #[tokio::test]
    async fn signature_verify_fixed_vectors() {
        // Well-known HMAC-SHA256 vector: key "key", fox message.
        let fox_hex = "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8";
        let ok = body_json(
            verify_messaging_signature(Json(json!({
                "scheme": "linear",
                "secret": "key",
                "body": "The quick brown fox jumps over the lazy dog",
                "signature": fox_hex,
            })))
            .await,
        )
        .await;
        assert_eq!(ok["valid"], true);
        let bad_sig = body_json(
            verify_messaging_signature(Json(json!({
                "scheme": "github",
                "secret": "key",
                "body": "The quick brown fox jumps over the lazy dog",
                "signature": format!("sha256={fox_hex}"),
            })))
            .await,
        )
        .await;
        assert_eq!(bad_sig["valid"], true);
        let wrong = body_json(
            verify_messaging_signature(Json(json!({
                "scheme": "github",
                "secret": "key",
                "body": "tampered",
                "signature": format!("sha256={fox_hex}"),
            })))
            .await,
        )
        .await;
        assert_eq!(wrong["valid"], false);
        // Generic V2 signs "<timestamp>.<body>".
        let ts_sig = hmac_sha256_hex(b"test-secret", b"1700000000.hello");
        let generic = body_json(
            verify_messaging_signature(Json(json!({
                "scheme": "generic",
                "secret": "test-secret",
                "body": "hello",
                "timestamp": "1700000000",
                "signature": ts_sig,
            })))
            .await,
        )
        .await;
        assert_eq!(generic["valid"], true);
        // GitLab is plain secret equality; v1 is always rejected.
        let gitlab = body_json(
            verify_messaging_signature(Json(json!({
                "scheme": "gitlab", "secret": "s3cr3t", "body": "x", "signature": "s3cr3t",
            })))
            .await,
        )
        .await;
        assert_eq!(gitlab["valid"], true);
        let v1 = body_json(
            verify_messaging_signature(Json(json!({
                "scheme": "v1", "secret": "key", "body": "The quick brown fox jumps over the lazy dog",
                "signature": fox_hex,
            })))
            .await,
        )
        .await;
        assert_eq!(v1["valid"], false);
        // Malformed input is a 400, never a panic.
        let (status, _) = body_status(
            verify_messaging_signature(Json(
                json!({ "scheme": "nope", "secret": "x", "signature": "y" }),
            ))
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = body_status(
            verify_messaging_signature(Json(
                json!({ "scheme": "generic", "secret": "x", "signature": "y" }),
            ))
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn platform_update_and_test_verdicts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // Unknown platform.
        let (status, _) = body_status(
            update_messaging_platform(
                State(state.clone()),
                uri("/api/messaging/platforms/nope"),
                AxPath("nope".to_owned()),
                Json(json!({ "env": { "DISCORD_BOT_TOKEN": "x" } })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        // Key outside the platform's card is rejected.
        let (status, _) = body_status(
            update_messaging_platform(
                State(state.clone()),
                uri("/api/messaging/platforms/slack"),
                AxPath("slack".to_owned()),
                Json(json!({ "env": { "DISCORD_BOT_TOKEN": "x" } })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // Valid update writes own .env and flips configured.
        let updated = body_json(
            update_messaging_platform(
                State(state.clone()),
                uri("/api/messaging/platforms/discord"),
                AxPath("discord".to_owned()),
                Json(json!({ "env": { "DISCORD_BOT_TOKEN": "dummy-discord-token" }, "enabled": true })),
            )
            .await,
        )
        .await;
        assert_eq!(updated["ok"], true);
        assert_eq!(updated["live"]["applied"], false);
        let env_text = std::fs::read_to_string(dir.path().join(".env")).expect("env file");
        assert!(env_text.contains("DISCORD_BOT_TOKEN=dummy-discord-token"));
        // Test verdict: configured but gateway never connected.
        let verdict = body_json(
            test_messaging_platform(
                State(state.clone()),
                uri("/api/messaging/platforms/discord/test"),
                AxPath("discord".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(verdict["ok"], false);
        assert!(
            verdict["message"]
                .as_str()
                .expect("message")
                .contains("not reported a connection")
        );
        // Explicit disable wins over configured credentials.
        let _ = body_json(
            update_messaging_platform(
                State(state.clone()),
                uri("/api/messaging/platforms/discord"),
                AxPath("discord".to_owned()),
                Json(json!({ "enabled": false })),
            )
            .await,
        )
        .await;
        let verdict2 = body_json(
            test_messaging_platform(
                State(state),
                uri("/api/messaging/platforms/discord/test"),
                AxPath("discord".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(verdict2["state"], "disabled");
        assert!(
            verdict2["message"]
                .as_str()
                .expect("message")
                .contains("disabled")
        );
    }

    #[tokio::test]
    async fn messaging_invalid_yaml_does_not_save_env() {
        // Malformed YAML: the PUT must fail before any `.env` write,
        // so both files keep their original bytes.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let bad_yaml = "platforms:\n\t- broken\n  {: [\n";
        std::fs::write(home.join("config.yaml"), bad_yaml).expect("seed config");
        let env_before = "DISCORD_BOT_TOKEN=old-token\n";
        std::fs::write(home.join(".env"), env_before).expect("seed env");
        let (status, _) = body_status(
            update_messaging_platform(
                State(test_state(home)),
                uri("/api/messaging/platforms/discord"),
                AxPath("discord".to_owned()),
                Json(json!({ "env": { "DISCORD_BOT_TOKEN": "fixture" }, "enabled": true })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config bytes"),
            bad_yaml.as_bytes()
        );
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env bytes"),
            env_before.as_bytes()
        );

        // Env-only requests leave `config.yaml` byte-identical.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let home2 = dir2.path();
        let good_yaml = "model: m\nplatforms:\n  discord:\n    enabled: false\n";
        std::fs::write(home2.join("config.yaml"), good_yaml).expect("seed config");
        let updated = body_json(
            update_messaging_platform(
                State(test_state(home2)),
                uri("/api/messaging/platforms/discord"),
                AxPath("discord".to_owned()),
                Json(json!({ "env": { "DISCORD_BOT_TOKEN": "fixture" } })),
            )
            .await,
        )
        .await;
        assert_eq!(updated["ok"], true);
        assert_eq!(
            std::fs::read(home2.join("config.yaml")).expect("config bytes"),
            good_yaml.as_bytes()
        );
        assert!(
            std::fs::read_to_string(home2.join(".env"))
                .expect("env")
                .contains("DISCORD_BOT_TOKEN=fixture")
        );

        // Multi-line values are rejected before any write.
        let (status, body) = body_status(
            update_messaging_platform(
                State(test_state(home2)),
                uri("/api/messaging/platforms/discord"),
                AxPath("discord".to_owned()),
                Json(json!({ "env": { "DISCORD_BOT_TOKEN": "a\nb" } })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            body["detail"]
                .as_str()
                .unwrap_or_default()
                .contains("single-line")
        );
        assert_eq!(
            std::fs::read(home2.join(".env")).expect("env bytes"),
            b"DISCORD_BOT_TOKEN=fixture\n"
        );
    }

    fn seed_pending(home: &Path, platform: &str, request_id: &str, code: &str, user_id: &str) {
        let dir = pairing_dir(home);
        std::fs::create_dir_all(&dir).expect("pairing dir");
        let salt = [7u8; 16];
        let salt_hex: String = salt.iter().map(|b| format!("{b:02x}")).collect();
        let entry = json!({
            "hash": pairing::hash_pairing_code(code, &salt),
            "salt": salt_hex,
            "user_id": user_id,
            "user_name": "Test User",
            "created_at": now_unix_s() as f64,
        });
        let mut pending = Map::new();
        pending.insert(request_id.to_owned(), entry);
        write_json_object(&pairing_pending_path(home, platform), &pending).expect("seed pending");
    }

    #[tokio::test]
    async fn pairing_roundtrip_approve_by_request_and_code() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_pending(home, "telegram", "0123456789abcdef", "ABCD2345", "user-1");
        seed_pending(home, "discord", "fedcba9876543210", "EFGH6789", "user-2");
        let state = test_state(home);
        let listed = body_json(list_pairing(State(state.clone()), uri("/api/pairing")).await).await;
        let pending = listed["pending"].as_array().expect("pending rows");
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0]["platform"], "discord");
        assert_eq!(pending[0]["request_id"], "fedcba9876543210");
        assert_eq!(pending[0]["age_minutes"], 0);

        // Wrong code: 404 and a recorded failed attempt, no approval.
        let (status, _) = body_status(
            approve_pairing(
                State(state.clone()),
                Json(json!({ "platform": "telegram", "code": "ZZZZZZZZ" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Approve by request id (admin path).
        let approved = body_json(
            approve_pairing(
                State(state.clone()),
                Json(json!({ "platform": "telegram", "request_id": "0123456789abcdef" })),
            )
            .await,
        )
        .await;
        assert_eq!(approved["ok"], true);
        assert_eq!(approved["user"]["user_id"], "user-1");
        assert_eq!(approved["user"]["user_name"], "Test User");

        // Approve by one-time code (lowercase + spaces normalize).
        let approved2 = body_json(
            approve_pairing(
                State(state.clone()),
                Json(json!({ "platform": "discord", "code": "efgh 6789" })),
            )
            .await,
        )
        .await;
        assert_eq!(approved2["user"]["user_id"], "user-2");

        let listed2 =
            body_json(list_pairing(State(state.clone()), uri("/api/pairing")).await).await;
        assert_eq!(listed2["pending"].as_array().expect("pending2").len(), 0);
        let approved_rows = listed2["approved"].as_array().expect("approved rows");
        assert_eq!(approved_rows.len(), 2);
        assert!(approved_rows[0]["approved_at"].is_number());

        // Revoke removes the grant; a second revoke is a 404.
        let revoked = body_json(
            revoke_pairing(
                State(state.clone()),
                Json(json!({ "platform": "telegram", "user_id": "user-1" })),
            )
            .await,
        )
        .await;
        assert_eq!(revoked["ok"], true);
        let (status, _) = body_status(
            revoke_pairing(
                State(state.clone()),
                Json(json!({ "platform": "telegram", "user_id": "user-1" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        // Missing fields are 400s, malformed files list as empty.
        let (status, _) = body_status(
            approve_pairing(
                State(state.clone()),
                Json(json!({ "platform": "telegram" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        std::fs::write(pairing_pending_path(home, "telegram"), "not json{").expect("garbage file");
        let listed3 =
            body_json(list_pairing(State(state.clone()), uri("/api/pairing")).await).await;
        assert_eq!(listed3["pending"].as_array().expect("pending3").len(), 0);

        // Clear-pending counts what it removed.
        seed_pending(home, "telegram", "aaaaaaaaaaaaaaaa", "ABCD2345", "user-3");
        let cleared = body_json(
            clear_pending_pairing(
                State(state),
                uri("/api/pairing/clear-pending"),
                Bytes::new(),
            )
            .await,
        )
        .await;
        assert_eq!(cleared["ok"], true);
        assert_eq!(cleared["cleared"], 1);
    }

    #[tokio::test]
    async fn telegram_onboarding_with_stub_getme() {
        // Local Bot API stub on an ephemeral loopback port.
        async fn get_me() -> Response {
            Json(json!({
                "ok": true,
                "result": { "id": 42, "is_bot": true, "username": "hermes_test_bot" },
            }))
            .into_response()
        }
        let stub = axum::Router::new().route("/bot123456:dummy/getMe", axum::routing::get(get_me));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, stub).await;
        });
        let base = format!("http://{addr}");

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state = test_state(home);

        // No token yet: structured not_configured state, no pairing.
        let no_token = body_json(
            start_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/start"),
                Json(json!({ "bot_name": "Hermes Agent" })),
            )
            .await,
        )
        .await;
        assert_eq!(no_token["status"], "not_configured");
        assert_eq!(no_token["pairing_id"], "");

        std::fs::write(home.join(".env"), "TELEGRAM_BOT_TOKEN=123456:dummy\n").expect("env");
        let started = body_json(
            start_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/start"),
                Json(json!({ "api_base_url": base })),
            )
            .await,
        )
        .await;
        assert_eq!(started["status"], "ready");
        assert_eq!(started["suggested_username"], "hermes_test_bot");
        assert_eq!(started["deep_link"], "https://t.me/hermes_test_bot");
        let pairing_id = started["pairing_id"]
            .as_str()
            .expect("pairing id")
            .to_owned();
        assert_eq!(pairing_id.len(), 16);

        let status_body = body_json(
            get_telegram_onboarding_status(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x"),
                AxPath(pairing_id.clone()),
            )
            .await,
        )
        .await;
        assert_eq!(status_body["status"], "ready");
        assert_eq!(status_body["bot_username"], "hermes_test_bot");

        // Non-numeric allowlist id: 400 with Python's detail.
        let (status, body) = body_status(
            apply_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x/apply"),
                AxPath(pairing_id.clone()),
                Json(json!({ "allowed_user_ids": ["12a"] })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["detail"].as_str().expect("detail").contains("numeric"));

        let applied = body_json(
            apply_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x/apply"),
                AxPath(pairing_id.clone()),
                Json(json!({ "allowed_user_ids": ["123", "123", "456"] })),
            )
            .await,
        )
        .await;
        assert_eq!(applied["ok"], true);
        assert_eq!(applied["platform"], "telegram");
        let env_text = std::fs::read_to_string(home.join(".env")).expect("env after apply");
        assert!(env_text.contains("TELEGRAM_ALLOWED_USERS=123,456"));
        let config_text = std::fs::read_to_string(home.join("config.yaml")).expect("config");
        assert!(config_text.contains("telegram:"));

        // Pairing consumed: status now 404s; unknown ids 404 too.
        let (status, _) = body_status(
            get_telegram_onboarding_status(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x"),
                AxPath(pairing_id),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn telegram_apply_save_failure_keeps_pairing() {
        async fn get_me() -> Response {
            Json(json!({
                "ok": true,
                "result": { "id": 42, "is_bot": true, "username": "hermes_test_bot" },
            }))
            .into_response()
        }
        let stub = axum::Router::new().route("/bot123456:dummy/getMe", axum::routing::get(get_me));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, stub).await;
        });
        let base = format!("http://{addr}");

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state = test_state(home);
        std::fs::write(home.join(".env"), "TELEGRAM_BOT_TOKEN=123456:dummy\n").expect("env");
        let started = body_json(
            start_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/start"),
                Json(json!({ "api_base_url": base })),
            )
            .await,
        )
        .await;
        assert_eq!(started["status"], "ready");
        let pairing_id = started["pairing_id"]
            .as_str()
            .expect("pairing id")
            .to_owned();

        // Malformed config.yaml: the journaled save must fail before
        // either file moves, and the pairing record must survive.
        std::fs::write(home.join("config.yaml"), "a: [\n").expect("bad config");
        let env_before = std::fs::read(home.join(".env")).expect("env bytes");
        let yaml_before = std::fs::read(home.join("config.yaml")).expect("yaml bytes");
        let (status, _) = body_status(
            apply_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x/apply"),
                AxPath(pairing_id.clone()),
                Json(json!({ "allowed_user_ids": ["123"] })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_before);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("yaml"),
            yaml_before
        );
        let status_body = body_json(
            get_telegram_onboarding_status(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x"),
                AxPath(pairing_id.clone()),
            )
            .await,
        )
        .await;
        assert_eq!(status_body["status"], "ready");

        // Fixed YAML: the same apply succeeds with the existing body
        // and consumes the pairing.
        std::fs::write(home.join("config.yaml"), "model: m\n").expect("good config");
        let applied = body_json(
            apply_telegram_onboarding(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x/apply"),
                AxPath(pairing_id.clone()),
                Json(json!({ "allowed_user_ids": ["123", "123", "456"] })),
            )
            .await,
        )
        .await;
        assert_eq!(applied["ok"], true);
        assert_eq!(applied["platform"], "telegram");
        assert_eq!(applied["needs_restart"], true);
        let env_text = std::fs::read_to_string(home.join(".env")).expect("env after apply");
        assert!(env_text.contains("TELEGRAM_BOT_TOKEN=123456:dummy"));
        assert!(env_text.contains("TELEGRAM_ALLOWED_USERS=123,456"));
        let (status, _) = body_status(
            get_telegram_onboarding_status(
                State(state.clone()),
                uri("/api/messaging/telegram/onboarding/x"),
                AxPath(pairing_id),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// A Bot API stub that gives every request the same raw HTTP answer,
    /// and counts the requests.
    async fn raw_stub(answer: &'static str) -> (String, Arc<AtomicU64>) {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let base = format!("http://{}", listener.local_addr().expect("stub addr"));
        let hits = Arc::new(AtomicU64::new(0));
        let counter = Arc::clone(&hits);
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                counter.fetch_add(1, Ordering::SeqCst);
                let mut request = [0u8; 2048];
                let _ = socket.read(&mut request).await;
                let _ = socket.write_all(answer.as_bytes()).await;
                let _ = socket.shutdown().await;
            }
        });
        (base, hits)
    }

    #[tokio::test]
    async fn telegram_onboarding_check_never_shows_the_token() {
        const TOKEN: &str = "123456:private-part";
        // The token is in the URL: a redirect would hand it to another host.
        let (base, hits) =
            raw_stub("HTTP/1.1 302 Found\r\nlocation: /elsewhere\r\ncontent-length: 0\r\n\r\n")
                .await;
        let refused = validate_bot(TOKEN, &base).await.expect_err("redirect");
        assert!(refused.contains("redirect"), "{refused}");
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        let (garbage, _) = raw_stub("HTTP/1.1 200 OK\r\nconnection: close\r\n\r\noops").await;
        let (echo, _) = raw_stub(
            "HTTP/1.1 401 Unauthorized\r\nconnection: close\r\n\r\n\
             {\"ok\":false,\"description\":\"no bot 123456:private-part\"}",
        )
        .await;
        let closed = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            format!("http://{}", listener.local_addr().expect("addr"))
        };
        for base in [garbage.as_str(), &echo, &closed, "not a url"] {
            let refused = validate_bot(TOKEN, base).await.expect_err("refused");
            assert!(!refused.is_empty(), "{base}");
            assert!(!refused.contains("private-part"), "{base}: {refused}");
            assert!(!refused.contains("/bot"), "{base}: {refused}");
        }
        let refused = validate_bot(TOKEN, &echo).await.expect_err("refused");
        assert_eq!(refused, "no bot [token]");

        // The dashboard reports the same text.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            format!("TELEGRAM_BOT_TOKEN={TOKEN}\n"),
        )
        .expect("env");
        let (status, body) = body_status(
            start_telegram_onboarding(
                State(test_state(dir.path())),
                uri("/api/messaging/telegram/onboarding/start"),
                Json(json!({ "api_base_url": closed })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert!(!body.to_string().contains("private-part"), "{body}");
    }

    #[test]
    fn telegram_onboarding_admins_are_added() {
        for (before, after) in [
            (json!({}), json!(["7"])),
            (json!({"allow_admin_from": [5, "6"]}), json!([5, "6", "7"])),
            (json!({"allow_admin_from": "5, 6"}), json!(["5", "6", "7"])),
            (json!({"allow_admin_from": 7}), json!([7])),
            (json!({"allow_admin_from": [7]}), json!([7])),
        ] {
            let mut extra = before.as_object().expect("object").clone();
            add_admin(&mut extra, "7").expect("added");
            assert_eq!(extra["allow_admin_from"], after, "{before}");
        }
        let mut extra = json!({"allow_admin_from": {"a": 1}});
        assert!(add_admin(extra.as_object_mut().expect("object"), "7").is_err());
    }

    #[tokio::test]
    async fn whatsapp_onboarding_linked_session_and_bridge_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let session = whatsapp_session_dir(home);
        std::fs::create_dir_all(&session).expect("session dir");
        std::fs::write(
            session.join("creds.json"),
            json!({
                "me": { "id": "15550001111:3@s.whatsapp.net", "name": "Hermes Test" },
            })
            .to_string(),
        )
        .expect("creds");
        let state = test_state(home);

        // Bad mode is a 400 before anything else.
        let (status, _) = body_status(
            start_whatsapp_onboarding(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/start"),
                Json(json!({ "mode": "carrier-pigeon" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let started = body_json(
            start_whatsapp_onboarding(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/start"),
                Json(json!({ "mode": "bot", "allowed_users": "1555 000 2222" })),
            )
            .await,
        )
        .await;
        assert_eq!(started["status"], "connected");
        assert_eq!(started["account_phone"], "15550001111");
        assert_eq!(started["account_name"], "Hermes Test");
        assert_eq!(started["allowed_users"], "15550002222");
        let pairing_id = started["pairing_id"]
            .as_str()
            .expect("pairing id")
            .to_owned();

        let applied = body_json(
            apply_whatsapp_onboarding(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/x/apply"),
                AxPath(pairing_id),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(applied["ok"], true);
        assert_eq!(applied["platform"], "whatsapp");
        let env_text = std::fs::read_to_string(home.join(".env")).expect("env after apply");
        assert!(env_text.contains("WHATSAPP_DM_POLICY=pairing"));
        assert!(env_text.contains("WHATSAPP_ENABLED=true"));
        assert!(env_text.contains("WHATSAPP_ALLOWED_USERS=15550002222"));

        // No session: structured bridge-unavailable error state, and
        // apply refuses with Python's 409.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let state2 = test_state(dir2.path());
        let started2 = body_json(
            start_whatsapp_onboarding(
                State(state2.clone()),
                uri("/api/messaging/whatsapp/onboarding/start"),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(started2["status"], "error");
        assert!(
            started2["error"]
                .as_str()
                .expect("error")
                .contains("Baileys bridge")
        );
        let pid2 = started2["pairing_id"]
            .as_str()
            .expect("pairing2")
            .to_owned();
        let (status, _) = body_status(
            apply_whatsapp_onboarding(
                State(state2.clone()),
                uri("/api/messaging/whatsapp/onboarding/x/apply"),
                AxPath(pid2.clone()),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        // Unknown pairing id: 404 on status; cancel is idempotent-ok.
        let (status, _) = body_status(
            get_whatsapp_onboarding_status(
                State(state2.clone()),
                uri("/api/messaging/whatsapp/onboarding/nope"),
                AxPath("nope".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let cancelled = body_json(
            cancel_whatsapp_onboarding(
                State(state2),
                uri("/api/messaging/whatsapp/onboarding/x"),
                AxPath(pid2),
            )
            .await,
        )
        .await;
        assert_eq!(cancelled["ok"], true);
    }

    #[tokio::test]
    async fn whatsapp_apply_save_failure_keeps_pairing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let session = whatsapp_session_dir(home);
        std::fs::create_dir_all(&session).expect("session dir");
        std::fs::write(
            session.join("creds.json"),
            json!({
                "me": { "id": "15550001111:3@s.whatsapp.net", "name": "Hermes Test" },
            })
            .to_string(),
        )
        .expect("creds");
        let state = test_state(home);
        let started = body_json(
            start_whatsapp_onboarding(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/start"),
                Json(json!({ "mode": "bot", "allowed_users": "1555 000 2222" })),
            )
            .await,
        )
        .await;
        assert_eq!(started["status"], "connected");
        let pairing_id = started["pairing_id"]
            .as_str()
            .expect("pairing id")
            .to_owned();

        // Malformed config.yaml: the journaled save must fail before
        // either file moves, and the pairing record must survive.
        std::fs::write(home.join("config.yaml"), "a: [\n").expect("bad config");
        let env_before = std::fs::read(home.join(".env")).ok();
        let yaml_before = std::fs::read(home.join("config.yaml")).expect("yaml bytes");
        let (status, _) = body_status(
            apply_whatsapp_onboarding(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/x/apply"),
                AxPath(pairing_id.clone()),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(std::fs::read(home.join(".env")).ok(), env_before);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("yaml"),
            yaml_before
        );
        let status_body = body_json(
            get_whatsapp_onboarding_status(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/x"),
                AxPath(pairing_id.clone()),
            )
            .await,
        )
        .await;
        assert_eq!(status_body["status"], "connected");

        // Fixed YAML: the same apply succeeds with the existing body
        // and consumes the pairing.
        std::fs::write(home.join("config.yaml"), "model: m\n").expect("good config");
        let applied = body_json(
            apply_whatsapp_onboarding(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/x/apply"),
                AxPath(pairing_id.clone()),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(applied["ok"], true);
        assert_eq!(applied["platform"], "whatsapp");
        assert_eq!(applied["needs_restart"], true);
        let env_text = std::fs::read_to_string(home.join(".env")).expect("env after apply");
        assert!(env_text.contains("WHATSAPP_DM_POLICY=pairing"));
        assert!(env_text.contains("WHATSAPP_ENABLED=true"));
        assert!(env_text.contains("WHATSAPP_ALLOWED_USERS=15550002222"));
        let (status, _) = body_status(
            get_whatsapp_onboarding_status(
                State(state.clone()),
                uri("/api/messaging/whatsapp/onboarding/x"),
                AxPath(pairing_id),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn wired_router_serves_platforms_over_http() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let router = routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let client = reqwest::Client::new();
        let resp: Value = client
            .get(format!("http://{addr}/api/messaging/platforms"))
            .send()
            .await
            .expect("request")
            .json()
            .await
            .expect("json");
        assert!(resp["platforms"].as_array().is_some_and(|r| !r.is_empty()));
        let sig: Value = client
            .get(format!("http://{addr}/api/messaging/signature"))
            .send()
            .await
            .expect("request sig")
            .json()
            .await
            .expect("json sig");
        assert_eq!(sig["signature"], resp["signature"]);
    }
}
