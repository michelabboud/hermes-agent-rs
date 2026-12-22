//! Telegram platform factory: builds one profile's Telegram [`Binding`]
//! from its [`Boot`] inputs, and the authenticated webhook route when
//! the profile takes updates by webhook.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.telegram`,
//! "p" below) and its isolated secrets are read — never the process
//! environment, so a named profile cannot pick up the default bot.
//!
//! **Enablement.** An explicit `p.enabled: false` wins and nothing else
//! is read, so a disabled platform's webhook settings are ignored even
//! when invalid. Absent `enabled` turns the platform on when
//! `TELEGRAM_BOT_TOKEN` is nonblank; `enabled: true` without a token is
//! an error. The account is the token's positive decimal prefix before
//! the first colon, and the secret suffix must be nonempty.
//!
//! **Settings precedence** (environment over YAML, both via Boot):
//! `TELEGRAM_REQUIRE_MENTION` over `p.extra.require_mention` (false);
//! `TELEGRAM_FREE_RESPONSE_CHATS` over `p.extra.free_response_chats`
//! (empty); `TELEGRAM_REPLY_TO_MODE` over `p.reply_to_mode` (first);
//! `TELEGRAM_HOME_CHANNEL` with `TELEGRAM_HOME_CHANNEL_THREAD_ID` over
//! `p.home_channel` — an environment chat never borrows the YAML topic.
//! An unrecognised value is an error, never a silent default.
//!
//! **Grants.** `TELEGRAM_ALLOWED_USERS` (DM and group),
//! `TELEGRAM_GROUP_ALLOWED_USERS` (groups only, kept apart in
//! [`Binding::group_users`]), `TELEGRAM_GROUP_ALLOWED_CHATS` and
//! `TELEGRAM_ALLOW_ALL_USERS` fill the platform's admission. Global
//! `GATEWAY_ALLOWED_USERS` only suppresses pairing here (Python
//! `_get_unauthorized_dm_behavior`); global grants are not a binding
//! field and are applied where the admission policy is assembled.
//!
//! **Webhook.** `TELEGRAM_WEBHOOK_URL` absent means long polling and no
//! route. Present, it must be `https://<host>/webhooks/telegram/<profile>`
//! with no credentials, query or fragment, and `TELEGRAM_WEBHOOK_SECRET`
//! must be 1–256 characters of `A-Z a-z 0-9 _ -`. An invalid webhook is
//! an error: the profile never falls back to polling. The route checks
//! exactly one matching secret header before reading the body, caps the
//! body at [`WEBHOOK_BODY_LIMIT`], and answers 200 only once the
//! consumer settled the update. No response or diagnostic carries the
//! body, secret, URL or token.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header::CONTENT_LENGTH};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_gateway::{AdapterError, Kind, PlatformAdapter, Route};
use hermes_telegram::config::{DEFAULT_BASE_URL, PLATFORM};
use hermes_telegram::{
    TelegramAdapter, TelegramConfig, WEBHOOK_SECRET_HEADER, verify_webhook_secret,
};
use serde_json::{Map, Value, json};

use super::{Binding, Boot, ReplyMode, dm_rule};

/// Largest webhook body accepted (Interfaces: 1 MiB); larger is 413.
pub const WEBHOOK_BODY_LIMIT: usize = 1 << 20;

/// Longest secret token Telegram accepts for `setWebhook`.
const MAX_WEBHOOK_SECRET_LEN: usize = 256;

/// The profile name is not a valid route segment.
pub const ERR_PROFILE: &str = "telegram: profile name is invalid";
/// `platforms` or `platforms.telegram` is present but not a mapping.
pub const ERR_SECTION: &str = "telegram: platforms.telegram is not a mapping";
/// `platforms.telegram.enabled` is present but not a boolean.
pub const ERR_ENABLED: &str = "telegram: platforms.telegram.enabled must be true or false";
/// Enabled explicitly, but `TELEGRAM_BOT_TOKEN` is unset or blank.
pub const ERR_NO_TOKEN: &str = "telegram: enabled but TELEGRAM_BOT_TOKEN is not set";
/// `TELEGRAM_BOT_TOKEN` is not `<positive decimal id>:<secret>`.
pub const ERR_TOKEN: &str = "telegram: TELEGRAM_BOT_TOKEN is malformed";
/// `platforms.telegram.extra` is present but not a mapping.
pub const ERR_EXTRA: &str = "telegram: platforms.telegram.extra is not a mapping";
/// `TELEGRAM_ALLOW_ALL_USERS` is not a recognised boolean.
pub const ERR_ALLOW_ALL: &str = "telegram: TELEGRAM_ALLOW_ALL_USERS must be true or false";
/// The require-mention setting is not a recognised boolean.
pub const ERR_MENTION: &str =
    "telegram: TELEGRAM_REQUIRE_MENTION or extra.require_mention must be true or false";
/// A free-response chat is not a nonzero signed chat id.
pub const ERR_FREE_CHATS: &str =
    "telegram: TELEGRAM_FREE_RESPONSE_CHATS or extra.free_response_chats holds an invalid chat id";
/// The reply mode is not `first`, `all` or `off`.
pub const ERR_REPLY_MODE: &str =
    "telegram: TELEGRAM_REPLY_TO_MODE or reply_to_mode must be first, all or off";
/// `platforms.telegram.home_channel` is not a mapping or its name is not text.
pub const ERR_HOME: &str = "telegram: platforms.telegram.home_channel is malformed";
/// The home chat is not a nonzero signed decimal chat id.
pub const ERR_HOME_CHAT: &str = "telegram: home channel chat id is not a valid signed chat id";
/// The home topic is not a positive decimal thread id.
pub const ERR_HOME_THREAD: &str = "telegram: home channel thread id must be a positive integer";
/// The webhook URL is not the profile's exact HTTPS route.
pub const ERR_WEBHOOK_URL: &str = "telegram: TELEGRAM_WEBHOOK_URL must be \
     https://<host>/webhooks/telegram/<profile> with no credentials, query or fragment";
/// Webhook mode without a usable secret token.
pub const ERR_WEBHOOK_SECRET: &str = "telegram: webhook mode needs TELEGRAM_WEBHOOK_SECRET \
     of 1-256 characters from A-Z a-z 0-9 _ -";
/// The adapter (its HTTP client) could not be constructed.
pub const ERR_ADAPTER: &str = "telegram: adapter could not be constructed";

/// The registered [`super::Factory`]: build against the live Bot API.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    build_at(boot, DEFAULT_BASE_URL)
}

/// [`build`] against an explicit Bot API base URL (a local stub in tests).
fn build_at(boot: &Boot<'_>, base_url: &str) -> Result<Option<Binding>, &'static str> {
    let profile = boot.profile.name.as_str();
    if hermes_home::validate_profile_name(profile).is_err() {
        return Err(ERR_PROFILE);
    }
    let section = section(boot.config)?;
    let enabled = match section.and_then(|p| p.get("enabled")) {
        None | Some(Value::Null) => None,
        Some(Value::Bool(on)) => Some(*on),
        Some(_) => return Err(ERR_ENABLED),
    };
    if enabled == Some(false) {
        return Ok(None);
    }
    let Some(token) = value(boot, "TELEGRAM_BOT_TOKEN") else {
        return match enabled {
            Some(true) => Err(ERR_NO_TOKEN),
            _ => Ok(None),
        };
    };
    let account = account_of(token)?;
    let extra = extra(section)?;

    let users = list(boot, "TELEGRAM_ALLOWED_USERS");
    let group_users = list(boot, "TELEGRAM_GROUP_ALLOWED_USERS");
    let chats = list(boot, "TELEGRAM_GROUP_ALLOWED_CHATS");
    let global_users = list(boot, "GATEWAY_ALLOWED_USERS");
    let allow_all = env_flag(boot, "TELEGRAM_ALLOW_ALL_USERS", ERR_ALLOW_ALL)?.unwrap_or(false);
    let has_allowlist = !users.is_empty()
        || !group_users.is_empty()
        || !chats.is_empty()
        || !global_users.is_empty();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let require_mention = match env_flag(boot, "TELEGRAM_REQUIRE_MENTION", ERR_MENTION)? {
        Some(on) => on,
        None => yaml_flag(extra.and_then(|e| e.get("require_mention")), ERR_MENTION)?,
    };
    let free = free_chats(boot, extra)?;
    let reply = reply_mode(boot, section)?;
    let home = home(boot, section)?;

    let hook = match value(boot, "TELEGRAM_WEBHOOK_URL") {
        None => None,
        Some(raw) => {
            let url = webhook_url(raw, profile)?;
            let secret = boot
                .secrets
                .get("TELEGRAM_WEBHOOK_SECRET")
                .filter(|s| is_webhook_secret(s))
                .ok_or(ERR_WEBHOOK_SECRET)?;
            Some((url, secret.to_owned()))
        }
    };

    let mut config = TelegramConfig::new(token)
        .with_base_url(base_url)
        .with_intake(
            hook.as_ref().map(|(url, _)| url.clone()),
            require_mention,
            free,
        );
    if let Some((_, secret)) = &hook {
        config = config.with_webhook_secret(secret.clone());
    }
    let adapter = Arc::new(TelegramAdapter::new(config).map_err(|_| ERR_ADAPTER)?);
    let webhook = hook.map(|(_, secret)| route(profile, Arc::clone(&adapter), secret));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook,
        admission: PlatformAdmission {
            allowed_users: users,
            allowed_chats: chats,
            allow_all_users: allow_all,
        },
        home,
        require_mention,
        group_users,
        dm,
        reply,
    }))
}

/// `platforms.telegram` as a mapping; absent or null is `None`.
fn section(config: &Value) -> Result<Option<&Map<String, Value>>, &'static str> {
    let platforms = match config.get("platforms") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(map)) => map,
        Some(_) => return Err(ERR_SECTION),
    };
    match platforms.get(PLATFORM) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map)),
        Some(_) => Err(ERR_SECTION),
    }
}

/// `p.extra` as a mapping; absent or null is `None`.
fn extra(
    section: Option<&Map<String, Value>>,
) -> Result<Option<&Map<String, Value>>, &'static str> {
    match section.and_then(|p| p.get("extra")) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(map)) => Ok(Some(map)),
        Some(_) => Err(ERR_EXTRA),
    }
}

/// A secret or setting from Boot, trimmed; blank counts as unset.
fn value<'a>(boot: &Boot<'a>, key: &str) -> Option<&'a str> {
    boot.secrets
        .get(key)
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

/// An id list from Boot (comma or whitespace separated); unset is empty.
fn list(boot: &Boot<'_>, key: &str) -> HashSet<String> {
    boot.secrets
        .get(key)
        .map(parse_allowlist)
        .unwrap_or_default()
}

/// The bot account id: the token's positive decimal prefix before the
/// first colon, canonical (no sign, no leading zero) so it matches the
/// id `getMe` reports. The suffix must be a nonempty Bot API secret.
fn account_of(token: &str) -> Result<String, &'static str> {
    let (id, secret) = token.split_once(':').ok_or(ERR_TOKEN)?;
    let id_ok = !id.starts_with('0')
        && id.bytes().all(|b| b.is_ascii_digit())
        && id.parse::<i64>().is_ok_and(|n| n > 0);
    let secret_ok = !secret.is_empty()
        && secret
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if id_ok && secret_ok {
        Ok(id.to_owned())
    } else {
        Err(ERR_TOKEN)
    }
}

/// Python's truthy/falsy spellings; anything else is unrecognised.
fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// A boolean setting from Boot: unset is `None`, unrecognised is `err`.
fn env_flag(boot: &Boot<'_>, key: &str, err: &'static str) -> Result<Option<bool>, &'static str> {
    value(boot, key)
        .map(|raw| parse_flag(raw).ok_or(err))
        .transpose()
}

/// A boolean YAML setting: absent or null is false.
fn yaml_flag(v: Option<&Value>, err: &'static str) -> Result<bool, &'static str> {
    match v {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(err),
        Some(_) => Err(err),
    }
}

/// A canonical nonzero signed decimal chat id (`-100123`, `42`).
fn signed_chat(raw: &str) -> Option<String> {
    raw.parse::<i64>()
        .ok()
        .filter(|n| *n != 0 && n.to_string() == raw)
        .map(|n| n.to_string())
}

/// A canonical positive decimal thread id.
fn positive_thread(raw: &str) -> Option<String> {
    raw.parse::<i64>()
        .ok()
        .filter(|n| *n > 0 && n.to_string() == raw)
        .map(|n| n.to_string())
}

/// A YAML id that may be written as text or as an integer (Python
/// reads both through `str()`).
fn yaml_id(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.trim().to_owned()),
        Value::Number(n) => n.as_i64().map(|n| n.to_string()),
        _ => None,
    }
}

/// Chats free of the mention requirement: the environment list
/// (comma/whitespace separated, or a JSON array) over
/// `p.extra.free_response_chats` (a list or the same text form).
fn free_chats(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<Vec<String>, &'static str> {
    let raw: Vec<String> = match value(boot, "TELEGRAM_FREE_RESPONSE_CHATS") {
        Some(text) if text.starts_with('[') => {
            let items: Vec<Value> = serde_json::from_str(text).map_err(|_| ERR_FREE_CHATS)?;
            items
                .iter()
                .map(|v| yaml_id(v).ok_or(ERR_FREE_CHATS))
                .collect::<Result<_, _>>()?
        }
        Some(text) => parse_allowlist(text).into_iter().collect(),
        None => match extra.and_then(|e| e.get("free_response_chats")) {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(text)) => parse_allowlist(text).into_iter().collect(),
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| yaml_id(v).ok_or(ERR_FREE_CHATS))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(ERR_FREE_CHATS),
        },
    };
    let mut chats = Vec::with_capacity(raw.len());
    for id in raw {
        let chat = signed_chat(&id).ok_or(ERR_FREE_CHATS)?;
        if !chats.contains(&chat) {
            chats.push(chat);
        }
    }
    chats.sort();
    Ok(chats)
}

/// Reply quoting: `TELEGRAM_REPLY_TO_MODE` over `p.reply_to_mode`,
/// default first. YAML 1.1 reads a bare `off` as false, so false is off.
fn reply_mode(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
) -> Result<ReplyMode, &'static str> {
    let raw = match value(boot, "TELEGRAM_REPLY_TO_MODE") {
        Some(env) => env.to_owned(),
        None => match section.and_then(|p| p.get("reply_to_mode")) {
            None | Some(Value::Null) => return Ok(ReplyMode::First),
            Some(Value::Bool(false)) => return Ok(ReplyMode::Off),
            Some(Value::String(s)) => s.clone(),
            Some(_) => return Err(ERR_REPLY_MODE),
        },
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "first" => Ok(ReplyMode::First),
        "all" => Ok(ReplyMode::All),
        "off" => Ok(ReplyMode::Off),
        _ => Err(ERR_REPLY_MODE),
    }
}

/// The configured home route, environment first. With
/// `TELEGRAM_HOME_CHANNEL` set, only `TELEGRAM_HOME_CHANNEL_THREAD_ID`
/// supplies the topic (absent = none): a YAML topic belongs to the YAML
/// chat and is never combined with another chat. The display name
/// (`TELEGRAM_HOME_CHANNEL_NAME`, default `Home`, or `name`) is not part
/// of a [`Route`]; it is read where the home is shown.
fn home(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
) -> Result<Option<Route>, &'static str> {
    if let Some(raw) = value(boot, "TELEGRAM_HOME_CHANNEL") {
        let chat = signed_chat(raw).ok_or(ERR_HOME_CHAT)?;
        let thread = value(boot, "TELEGRAM_HOME_CHANNEL_THREAD_ID")
            .map(|raw| positive_thread(raw).ok_or(ERR_HOME_THREAD))
            .transpose()?;
        return Ok(Some(home_route(chat, thread)));
    }
    let home = match section.and_then(|p| p.get("home_channel")) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(map)) => map,
        Some(_) => return Err(ERR_HOME),
    };
    if !matches!(
        home.get("name"),
        None | Some(Value::Null | Value::String(_))
    ) {
        return Err(ERR_HOME);
    }
    let chat = home
        .get("chat_id")
        .and_then(yaml_id)
        .and_then(|raw| signed_chat(&raw))
        .ok_or(ERR_HOME_CHAT)?;
    let thread = match home.get("thread_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(v) => Some(
            yaml_id(v)
                .and_then(|raw| positive_thread(&raw))
                .ok_or(ERR_HOME_THREAD)?,
        ),
    };
    Ok(Some(home_route(chat, thread)))
}

/// Telegram user chats are positive, groups and channels negative.
fn home_route(chat: String, thread: Option<String>) -> Route {
    let kind = if chat.starts_with('-') {
        Kind::Group
    } else {
        Kind::Dm
    };
    Route {
        chat,
        kind,
        thread,
        scope: None,
    }
}

/// The public webhook URL, normalised, when it is exactly this
/// profile's HTTPS route with a host and nothing else.
fn webhook_url(raw: &str, profile: &str) -> Result<String, &'static str> {
    let url = reqwest::Url::parse(raw).map_err(|_| ERR_WEBHOOK_URL)?;
    let ok = url.scheme() == "https"
        && url.host_str().is_some_and(|host| !host.is_empty())
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none()
        && url.path() == route_path(profile);
    if ok {
        Ok(url.as_str().to_owned())
    } else {
        Err(ERR_WEBHOOK_URL)
    }
}

/// Telegram's secret-token alphabet and length.
fn is_webhook_secret(secret: &str) -> bool {
    !secret.is_empty()
        && secret.len() <= MAX_WEBHOOK_SECRET_LEN
        && secret
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// The literal route for one profile (validated segments only).
fn route_path(profile: &str) -> String {
    format!("/webhooks/{PLATFORM}/{profile}")
}

/// State behind one profile's webhook route.
struct Hook {
    /// The binding's adapter: the same instance receive and replies use.
    adapter: Arc<TelegramAdapter>,
    /// Expected `X-Telegram-Bot-Api-Secret-Token`.
    secret: String,
}

/// The authenticated POST route at `/webhooks/telegram/<profile>`.
fn route(profile: &str, adapter: Arc<TelegramAdapter>, secret: String) -> Router {
    Router::new()
        .route(&route_path(profile), post(receive))
        .with_state(Arc::new(Hook { adapter, secret }))
}

/// Fixed `{"ok": ...}` answer; nothing from the request is echoed.
fn answer(status: StatusCode) -> Response {
    (status, axum::Json(json!({"ok": status == StatusCode::OK}))).into_response()
}

/// One webhook POST: secret, size, shape, then settlement.
///
/// 403 unless exactly one secret header matches (checked before the
/// body is read); 413 over [`WEBHOOK_BODY_LIMIT`]; 400 for a body that
/// is not a JSON object with a nonnegative integer `update_id`, or an
/// update the adapter finds malformed; 503 when the inbox is full,
/// the consumer rejects or never settles, or the adapter is draining —
/// Telegram retries those; 200 once the update is settled as accepted
/// (or is a kind the adapter does not deliver).
async fn receive(State(hook): State<Arc<Hook>>, headers: HeaderMap, body: Body) -> Response {
    let mut presented = headers.get_all(WEBHOOK_SECRET_HEADER).iter();
    let one = match (presented.next(), presented.next()) {
        (Some(value), None) => value.to_str().ok(),
        _ => None,
    };
    if !verify_webhook_secret(&hook.secret, one) {
        return answer(StatusCode::FORBIDDEN);
    }
    let declared = headers
        .get(CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    if declared.is_some_and(|len| len > WEBHOOK_BODY_LIMIT as u64) {
        return answer(StatusCode::PAYLOAD_TOO_LARGE);
    }
    // With the declared length within the cap, the one buffering
    // failure a live client can observe is a body streamed past it; a
    // transport failure leaves no client to read the status.
    let Ok(bytes) = axum::body::to_bytes(body, WEBHOOK_BODY_LIMIT).await else {
        return answer(StatusCode::PAYLOAD_TOO_LARGE);
    };
    let Ok(update) = serde_json::from_slice::<Value>(&bytes) else {
        return answer(StatusCode::BAD_REQUEST);
    };
    let valid_id = update
        .as_object()
        .and_then(|u| u.get("update_id"))
        .and_then(Value::as_i64)
        .is_some_and(|id| id >= 0);
    if !valid_id {
        return answer(StatusCode::BAD_REQUEST);
    }
    match hook.adapter.submit_update(update).await {
        Ok(true) => answer(StatusCode::OK),
        Ok(false) => answer(StatusCode::SERVICE_UNAVAILABLE),
        Err(AdapterError::Malformed { .. }) => answer(StatusCode::BAD_REQUEST),
        Err(_) => answer(StatusCode::SERVICE_UNAVAILABLE),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use axum::Router;
    use axum::extract::Path as UrlPath;
    use axum::routing::any;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, PlatformAdapter};
    use serde_json::{Value, json};

    use super::*;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{Binding, Boot, DmRule, ERR_DUPLICATE_ACCOUNT, FACTORIES, ReplyMode};

    const TOKEN: &str = "424242:AAE-token_value";
    const SECRET: &str = "hook_Secret-1";
    const HOOK_URL: &str = "https://hooks.example/webhooks/telegram/default";
    /// The Interfaces header example.
    const EXAMPLE: &str = r#"{"update_id":10,"message":{"message_id":9,"date":100,"from":{"id":42},"chat":{"id":42,"type":"private"},"text":"hi"}}"#;

    fn profile(name: &str, home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    /// One profile's Boot inputs: `vars` stand in for its resolved
    /// secrets, `yaml` for its config.yaml.
    struct Fixture {
        _dir: tempfile::TempDir,
        profile: ProfileInfo,
        config: Value,
        secrets: ProfileSecrets,
    }

    fn fixture(name: &str, vars: &[(&str, &str)], yaml: &str) -> Fixture {
        let dir = tempfile::tempdir().expect("home");
        let config = if yaml.is_empty() {
            Value::Null
        } else {
            hermes_yaml::parse_yaml_to_value(yaml).expect("yaml")
        };
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(vars.iter().copied()),
            dir.path(),
            None,
        );
        Fixture {
            profile: profile(name, dir.path()),
            _dir: dir,
            config,
            secrets,
        }
    }

    fn run(f: &Fixture) -> Result<Option<Binding>, &'static str> {
        build(&Boot {
            profile: &f.profile,
            config: &f.config,
            secrets: &f.secrets,
        })
    }

    fn built(vars: &[(&str, &str)], yaml: &str) -> Binding {
        run(&fixture("default", vars, yaml))
            .expect("factory ok")
            .expect("enabled")
    }

    fn refused(vars: &[(&str, &str)], yaml: &str) -> &'static str {
        match run(&fixture("default", vars, yaml)) {
            Err(err) => err,
            Ok(Some(_)) => panic!("expected a refusal, got a binding"),
            Ok(None) => panic!("expected a refusal, got disabled"),
        }
    }

    fn assert_no_value(err: &str) {
        for secret in [TOKEN, "424242", SECRET, "hooks.example"] {
            assert!(!err.contains(secret), "diagnostic echoes a value: {err}");
        }
    }

    #[test]
    fn telegram_factory_matrix() {
        // Unset: no token, no config.
        assert!(run(&fixture("default", &[], "")).expect("ok").is_none());

        // Explicit disabled wins over a token, and its webhook settings
        // are ignored even when they are invalid.
        let disabled = run(&fixture(
            "default",
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_WEBHOOK_URL", "http://wrong.example/x?q=1"),
            ],
            "platforms:\n  telegram:\n    enabled: false\n",
        ))
        .expect("ok");
        assert!(disabled.is_none(), "explicit enabled: false wins");

        // Missing token: enabled without a usable token is an error.
        for token in [None, Some(""), Some("   ")] {
            let mut vars = vec![];
            if let Some(token) = token {
                vars.push(("TELEGRAM_BOT_TOKEN", token));
            }
            let err = refused(&vars, "platforms:\n  telegram:\n    enabled: true\n");
            assert_eq!(err, ERR_NO_TOKEN, "token {token:?}");
        }
        assert_eq!(
            refused(
                &[("TELEGRAM_BOT_TOKEN", TOKEN)],
                "platforms:\n  telegram:\n    enabled: \"yes\"\n"
            ),
            ERR_ENABLED,
            "a non-boolean enabled is refused, never guessed"
        );
        assert_eq!(
            refused(
                &[("TELEGRAM_BOT_TOKEN", TOKEN)],
                "platforms:\n  telegram: on\n"
            ),
            ERR_SECTION
        );

        // Malformed tokens: the account is the positive decimal prefix
        // and the secret suffix must be nonempty.
        for bad in [
            "424242",
            "424242:",
            ":abc",
            "0:abc",
            "007:abc",
            "-5:abc",
            "12a:abc",
            "424242:a b",
            "424242:a/b",
            "99999999999999999999999:abc",
        ] {
            let err = refused(&[("TELEGRAM_BOT_TOKEN", bad)], "");
            assert_eq!(err, ERR_TOKEN, "token {bad:?}");
            assert!(!err.contains(bad));
        }

        // Absent enables on a nonblank token; polling has no route.
        let polling = built(&[("TELEGRAM_BOT_TOKEN", TOKEN)], "");
        assert_eq!(polling.account, "424242");
        assert_eq!(polling.adapter.platform(), "telegram");
        assert!(polling.webhook.is_none(), "route absent for polling");

        // A valid webhook mounts a route.
        let hooked = built(
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_WEBHOOK_URL", HOOK_URL),
                ("TELEGRAM_WEBHOOK_SECRET", SECRET),
            ],
            "",
        );
        assert!(hooked.webhook.is_some());

        // Wrong URL: every invalid shape is refused, never polled.
        for url in [
            "https://hooks.example/webhooks/telegram/other",
            "https://hooks.example/webhooks/telegram/default/",
            "https://hooks.example/webhooks/telegram",
            "https://hooks.example/hooks/telegram/default",
            "https://hooks.example/webhooks/slack/default",
            "http://hooks.example/webhooks/telegram/default",
            "https://user:pw@hooks.example/webhooks/telegram/default",
            "https://user@hooks.example/webhooks/telegram/default",
            "https://hooks.example/webhooks/telegram/default?x=1",
            "https://hooks.example/webhooks/telegram/default#frag",
            "https://hooks.example/webhooks/telegram/defa%75lt",
            "not a url",
            "ftp://hooks.example/webhooks/telegram/default",
        ] {
            let err = refused(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_WEBHOOK_URL", url),
                    ("TELEGRAM_WEBHOOK_SECRET", SECRET),
                ],
                "",
            );
            assert_eq!(err, ERR_WEBHOOK_URL, "url {url:?}");
            assert_no_value(err);
        }
        // The path names this profile, not the default one.
        let named = fixture(
            "work",
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_WEBHOOK_URL", HOOK_URL),
                ("TELEGRAM_WEBHOOK_SECRET", SECRET),
            ],
            "",
        );
        assert_eq!(run(&named).err(), Some(ERR_WEBHOOK_URL));

        // Missing or invalid secret: refused, never polled.
        let long = "a".repeat(257);
        for secret in [
            None,
            Some(""),
            Some("has space"),
            Some("é"),
            Some(long.as_str()),
        ] {
            let mut vars = vec![
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_WEBHOOK_URL", HOOK_URL),
            ];
            if let Some(secret) = secret {
                vars.push(("TELEGRAM_WEBHOOK_SECRET", secret));
            }
            let err = refused(&vars, "");
            assert_eq!(err, ERR_WEBHOOK_SECRET, "secret {secret:?}");
            assert_no_value(err);
        }
        let max = "Z".repeat(256);
        assert!(
            built(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_WEBHOOK_URL", HOOK_URL),
                    ("TELEGRAM_WEBHOOK_SECRET", max.as_str()),
                ],
                "",
            )
            .webhook
            .is_some(),
            "256 characters is the upper bound"
        );

        // Repeated account: the same bot in two profiles starts neither.
        let root = tempfile::tempdir().expect("root");
        let work = tempfile::tempdir().expect("work");
        std::fs::write(
            work.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=424242:copied-into-work\n",
        )
        .expect("env");
        let err = crate::platforms::collect(
            vec![
                profile("default", root.path()),
                profile("work", work.path()),
            ],
            &ProcessEnvSnapshot::from_vars([("TELEGRAM_BOT_TOKEN", TOKEN)]),
            FACTORIES,
        )
        .err()
        .expect("repeated account refused");
        assert_eq!(err, ERR_DUPLICATE_ACCOUNT);

        // Boot only: a named profile never inherits the shell token.
        let ops = tempfile::tempdir().expect("ops");
        let catalogs = crate::platforms::collect(
            vec![profile("default", root.path()), profile("ops", ops.path())],
            &ProcessEnvSnapshot::from_vars([("TELEGRAM_BOT_TOKEN", TOKEN)]),
            FACTORIES,
        )
        .expect("collect");
        assert_eq!(catalogs[0].bindings["telegram"].account, "424242");
        assert!(catalogs[1].bindings.is_empty(), "named profile has no bot");
    }

    #[test]
    fn telegram_factory_settings() {
        // Allowlists: platform users, group-only users and chats split.
        let b = built(
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_ALLOWED_USERS", "1, 2"),
                ("TELEGRAM_GROUP_ALLOWED_USERS", "3 4"),
                ("TELEGRAM_GROUP_ALLOWED_CHATS", "-100777"),
                ("TELEGRAM_ALLOW_ALL_USERS", "false"),
            ],
            "",
        );
        let users = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(b.admission.allowed_users, users(&["1", "2"]));
        assert_eq!(b.group_users, users(&["3", "4"]));
        assert_eq!(b.admission.allowed_chats, users(&["-100777"]));
        assert!(!b.admission.allow_all_users);
        assert_eq!(b.dm, DmRule::Ignore, "an allowlist suppresses pairing");

        // Defaults: nobody admitted, pairing offered, first reply quotes.
        let b = built(&[("TELEGRAM_BOT_TOKEN", TOKEN)], "");
        assert!(b.admission.allowed_users.is_empty());
        assert!(b.admission.allowed_chats.is_empty());
        assert!(!b.admission.allow_all_users);
        assert!(b.group_users.is_empty());
        assert!(!b.require_mention);
        assert_eq!(b.dm, DmRule::Pair);
        assert_eq!(b.reply, ReplyMode::First);
        assert!(b.home.is_none(), "no home by default");

        // A global allowlist also suppresses pairing.
        let b = built(
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("GATEWAY_ALLOWED_USERS", "9"),
            ],
            "",
        );
        assert_eq!(b.dm, DmRule::Ignore);
        assert!(b.admission.allowed_users.is_empty(), "global stays global");

        let b = built(
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_ALLOW_ALL_USERS", "yes"),
            ],
            "",
        );
        assert!(b.admission.allow_all_users);
        assert_eq!(
            refused(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_ALLOW_ALL_USERS", "maybe"),
                ],
                "",
            ),
            ERR_ALLOW_ALL
        );

        // Mention: environment overrides YAML.
        let yaml = "platforms:\n  telegram:\n    extra:\n      require_mention: true\n";
        assert!(built(&[("TELEGRAM_BOT_TOKEN", TOKEN)], yaml).require_mention);
        assert!(
            !built(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_REQUIRE_MENTION", "off"),
                ],
                yaml,
            )
            .require_mention
        );
        assert_eq!(
            refused(
                &[("TELEGRAM_BOT_TOKEN", TOKEN)],
                "platforms:\n  telegram:\n    extra:\n      require_mention: 2\n",
            ),
            ERR_MENTION
        );
        assert_eq!(
            refused(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_FREE_RESPONSE_CHATS", "-100, chat"),
                ],
                "",
            ),
            ERR_FREE_CHATS
        );

        // Reply mode: environment overrides YAML; unknown is refused.
        let yaml = "platforms:\n  telegram:\n    reply_to_mode: all\n";
        assert_eq!(
            built(&[("TELEGRAM_BOT_TOKEN", TOKEN)], yaml).reply,
            ReplyMode::All
        );
        assert_eq!(
            built(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_REPLY_TO_MODE", "OFF"),
                ],
                yaml,
            )
            .reply,
            ReplyMode::Off
        );
        assert_eq!(
            refused(
                &[
                    ("TELEGRAM_BOT_TOKEN", TOKEN),
                    ("TELEGRAM_REPLY_TO_MODE", "sometimes"),
                ],
                "",
            ),
            ERR_REPLY_MODE
        );

        // Unauthorized-DM rule flows through the shared resolver.
        let b = built(
            &[("TELEGRAM_BOT_TOKEN", TOKEN)],
            "platforms:\n  telegram:\n    extra:\n      unauthorized_dm_behavior: decline\n",
        );
        assert_eq!(b.dm, DmRule::Decline);
    }

    #[test]
    fn telegram_factory_home_channel() {
        let yaml = "platforms:\n  telegram:\n    home_channel:\n      chat_id: \"-1001\"\n      name: Ops\n      thread_id: \"7\"\n";
        let home = built(&[("TELEGRAM_BOT_TOKEN", TOKEN)], yaml)
            .home
            .expect("yaml home");
        assert_eq!(home.chat, "-1001");
        assert_eq!(home.thread.as_deref(), Some("7"));
        assert_eq!(home.kind, Kind::Group);

        // Integer ids in YAML read like Python's str().
        let ints = "platforms:\n  telegram:\n    home_channel:\n      chat_id: 42\n      thread_id: null\n";
        let home = built(&[("TELEGRAM_BOT_TOKEN", TOKEN)], ints)
            .home
            .expect("int home");
        assert_eq!((home.chat.as_str(), home.kind), ("42", Kind::Dm));
        assert_eq!(home.thread, None);

        // The environment chat overrides YAML and never borrows its topic.
        let home = built(
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_HOME_CHANNEL", "-2002"),
            ],
            yaml,
        )
        .home
        .expect("env home");
        assert_eq!(home.chat, "-2002");
        assert_eq!(home.thread, None, "YAML topic not combined with env chat");

        let home = built(
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_HOME_CHANNEL", "-2002"),
                ("TELEGRAM_HOME_CHANNEL_NAME", "Night"),
                ("TELEGRAM_HOME_CHANNEL_THREAD_ID", "9"),
            ],
            yaml,
        )
        .home
        .expect("env home with topic");
        assert_eq!(
            (home.chat.as_str(), home.thread.as_deref()),
            ("-2002", Some("9"))
        );

        // Invalid signed chats and nonpositive threads are refused.
        for chat in ["0", "-0", "abc", "+5", "1.5", "99999999999999999999"] {
            assert_eq!(
                refused(
                    &[
                        ("TELEGRAM_BOT_TOKEN", TOKEN),
                        ("TELEGRAM_HOME_CHANNEL", chat),
                    ],
                    "",
                ),
                ERR_HOME_CHAT,
                "chat {chat:?}"
            );
        }
        for thread in ["0", "-3", "x"] {
            assert_eq!(
                refused(
                    &[
                        ("TELEGRAM_BOT_TOKEN", TOKEN),
                        ("TELEGRAM_HOME_CHANNEL", "-2002"),
                        ("TELEGRAM_HOME_CHANNEL_THREAD_ID", thread),
                    ],
                    "",
                ),
                ERR_HOME_THREAD,
                "thread {thread:?}"
            );
        }
        assert_eq!(
            refused(
                &[("TELEGRAM_BOT_TOKEN", TOKEN)],
                "platforms:\n  telegram:\n    home_channel:\n      chat_id: \"-5\"\n      thread_id: 0\n",
            ),
            ERR_HOME_THREAD
        );
        assert_eq!(
            refused(
                &[("TELEGRAM_BOT_TOKEN", TOKEN)],
                "platforms:\n  telegram:\n    home_channel: \"-5\"\n",
            ),
            ERR_HOME
        );
    }

    /// Minimal Bot API: `getMe` names bot 424242 and `setWebhook`
    /// acknowledges, so `start` reaches webhook mode offline.
    async fn stub_bot_api() -> String {
        async fn answer(UrlPath((_bot, method)): UrlPath<(String, String)>) -> axum::Json<Value> {
            let result = match method.as_str() {
                "getMe" => json!({"id": 424242, "is_bot": true, "username": "hermes_test_bot"}),
                "setWebhook" | "deleteWebhook" => json!(true),
                _ => json!([]),
            };
            axum::Json(json!({"ok": true, "result": result}))
        }
        let app = Router::new().route("/{bot}/{method}", any(answer));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("stub bind");
        let addr = listener.local_addr().expect("stub addr");
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });
        format!("http://{addr}")
    }

    async fn serve(router: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            axum::serve(listener, router).await.expect("serve");
        });
        format!("http://{addr}/webhooks/telegram/default")
    }

    #[tokio::test]
    async fn telegram_http() {
        let base = stub_bot_api().await;
        let f = fixture(
            "default",
            &[
                ("TELEGRAM_BOT_TOKEN", TOKEN),
                ("TELEGRAM_WEBHOOK_URL", HOOK_URL),
                ("TELEGRAM_WEBHOOK_SECRET", SECRET),
            ],
            "",
        );
        let binding = build_at(
            &Boot {
                profile: &f.profile,
                config: &f.config,
                secrets: &f.secrets,
            },
            &base,
        )
        .expect("factory")
        .expect("enabled");
        let adapter: Arc<dyn PlatformAdapter> = Arc::clone(&binding.adapter);
        let url = serve(binding.webhook.expect("webhook route")).await;
        adapter.start().await.expect("webhook start");

        let client = reqwest::Client::new();
        let post = |secret: Option<&str>, body: Vec<u8>| {
            let mut req = client.post(&url).body(body);
            if let Some(secret) = secret {
                req = req.header(hermes_telegram::WEBHOOK_SECRET_HEADER, secret);
            }
            req.send()
        };
        async fn status_and_body(resp: reqwest::Response) -> (u16, Value) {
            let status = resp.status().as_u16();
            let text = resp.text().await.expect("body");
            (status, serde_json::from_str(&text).expect("json body"))
        }
        let refused = json!({"ok": false});

        // Bad, missing and duplicated secret headers: 403, even when
        // the body is malformed or oversized (checked before parsing).
        for (secret, body) in [
            (Some("wrong"), EXAMPLE.as_bytes().to_vec()),
            (None, EXAMPLE.as_bytes().to_vec()),
            (Some("wrong"), b"{not json".to_vec()),
            (Some("wrong"), vec![b' '; WEBHOOK_BODY_LIMIT + 1]),
        ] {
            let resp = post(secret, body).await.expect("send");
            let (status, body) = status_and_body(resp).await;
            assert_eq!(status, 403, "secret {secret:?}");
            assert_eq!(body, refused);
        }
        let resp = client
            .post(&url)
            .header(hermes_telegram::WEBHOOK_SECRET_HEADER, SECRET)
            .header(hermes_telegram::WEBHOOK_SECRET_HEADER, SECRET)
            .body(EXAMPLE)
            .send()
            .await
            .expect("send");
        assert_eq!(resp.status().as_u16(), 403, "exactly one header");

        // Malformed JSON, a non-object and a bad update_id: 400.
        for body in [
            "{not json",
            "[1,2]",
            "{}",
            r#"{"update_id":-1}"#,
            r#"{"update_id":"10"}"#,
            r#"{"update_id":10,"message":{"chat":"x"}}"#,
        ] {
            let resp = post(Some(SECRET), body.as_bytes().to_vec())
                .await
                .expect("send");
            let (status, reply) = status_and_body(resp).await;
            assert_eq!(status, 400, "body {body:?}");
            assert_eq!(reply, refused);
            let echoed = reply.to_string();
            assert!(!echoed.contains("not json") && !echoed.contains(SECRET));
        }

        // Oversized: 413, declared or streamed.
        let resp = post(Some(SECRET), vec![b' '; WEBHOOK_BODY_LIMIT + 1])
            .await
            .expect("send");
        let (status, reply) = status_and_body(resp).await;
        assert_eq!(status, 413);
        assert_eq!(reply, refused);
        let chunks = futures::stream::iter(
            (0..=WEBHOOK_BODY_LIMIT / 4096).map(|_| Ok::<_, std::io::Error>(vec![b' '; 4096])),
        );
        let resp = client
            .post(&url)
            .header(hermes_telegram::WEBHOOK_SECRET_HEADER, SECRET)
            .body(reqwest::Body::wrap_stream(chunks))
            .send()
            .await
            .expect("send stream");
        assert_eq!(resp.status().as_u16(), 413, "streamed body over the cap");

        // Correct update: 200 only after the consumer settles it.
        let pending = tokio::spawn(post(Some(SECRET), EXAMPLE.as_bytes().to_vec()));
        let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("event delivered")
            .expect("adapter open");
        assert_eq!(event.event_id, "10");
        assert_eq!(event.msg.text, "hi");
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!pending.is_finished(), "no answer before settlement");
        adapter.settled(&event.event_id, true).await;
        let resp = pending.await.expect("join").expect("send");
        let (status, reply) = status_and_body(resp).await;
        assert_eq!(status, 200);
        assert_eq!(reply, json!({"ok": true}));

        // A negative settlement asks Telegram to retry: 503.
        let pending = tokio::spawn(post(Some(SECRET), EXAMPLE.as_bytes().to_vec()));
        let event = adapter.next_event().await.expect("redelivery");
        adapter.settled(&event.event_id, false).await;
        let resp = pending.await.expect("join").expect("send");
        assert_eq!(resp.status().as_u16(), 503);

        // Draining: retryable 503, never 200.
        adapter.quiesce().await.expect("quiesce");
        let resp = post(Some(SECRET), EXAMPLE.as_bytes().to_vec())
            .await
            .expect("send");
        let (status, reply) = status_and_body(resp).await;
        assert_eq!(status, 503);
        assert_eq!(reply, refused);

        // Only POST is routed.
        let resp = client.get(&url).send().await.expect("get");
        assert_eq!(resp.status().as_u16(), 405);
        adapter.shutdown().await;
    }
}
