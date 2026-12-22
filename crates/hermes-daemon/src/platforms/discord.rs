//! Discord platform factory: builds one profile's Discord [`Binding`]
//! from its [`Boot`] inputs and attaches the single live-gateway
//! instance for that account.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.discord`,
//! with the top-level `discord` mapping as the Python YAML alias) and
//! its isolated secrets are read — never the process environment, so a
//! named profile cannot pick up the default bot.
//!
//! **Enablement.** An explicit `enabled: false` in any of the three
//! spots wins and nothing else is read, so a disabled platform's
//! settings are ignored even when invalid. With a token the factory
//! requires a numeric account id (`extra.account_id` or
//! `DISCORD_ACCOUNT_ID`); a token without one is the fixed missing-id
//! error pointing at setup. No id is ever derived from token bytes.
//!
//! **Settings precedence** (Plan 02 Interfaces): `extra`, then the
//! top-level alias, then the scoped `DISCORD_*` environment, then the
//! default. Native YAML types are accepted; anything else is a fixed
//! error, never a silent default.
//!
//! **Channels.** Allow, ignore, free-response and no-thread lists hold
//! validated snowflakes (or `"*"`); a `#name` or anything else is
//! refused — names resolve only through D2's authenticated channel
//! state, which the factory never queries. The missed-message backfill
//! channels default to the allowed/free union (unset) and reject the
//! wildcard as a setup error.
//!
//! **Home.** `DISCORD_HOME_CHANNEL` with optional
//! `DISCORD_HOME_CHANNEL_THREAD_ID`, else the YAML `home_channel`
//! object (`channel_id` or `chat_id`, optional `thread_id`). Both
//! snowflakes are validated separately; the display name is not part
//! of a [`Route`].
//!
//! **Commands.** Plan 01's [`CATALOG`](crate::commands::CATALOG)
//! becomes the gateway's slash specs: every canonical name plus every
//! alias that fits Discord's naming rules, descriptions cut to 100
//! characters, one optional string `args` option for commands that
//! take input.
//!
//! **No start, no network.** The factory never calls `start`, `send`
//! or any REST path; it only constructs the adapter over a no-I/O
//! transport client and attaches the gateway instance D2 drives.

use std::collections::HashSet;
use std::sync::Arc;

use hermes_discord::live::{CommandSync, DiscordGateway, DiscordRecovery};
use hermes_discord::payload::{CommandOptionSpec, SlashCommandSpec};
use hermes_discord::{DiscordAdapter, DiscordConfig, DiscordRouting, parse_snowflake};
use hermes_gateway::admission::parse_allowlist;
use hermes_gateway::{Kind, Route};
use serde_json::{Map, Value};

use super::options::{ERR_SETTING, Options};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// This factory's platform id.
pub const PLATFORM: &str = "discord";
/// The profile name is not a valid route segment.
pub const ERR_PROFILE: &str = "discord: profile name is invalid";
/// Enabled explicitly, but `DISCORD_BOT_TOKEN` is unset or blank.
pub const ERR_NO_TOKEN: &str = "Discord bot token required";
/// A token is configured without a numeric bot user id.
pub const ERR_NO_ACCOUNT: &str = "Discord bot user id required";
/// A channel allow/ignore entry is not an id (`#name` included: names
/// need D2's authenticated channel state, which the factory never
/// queries).
pub const ERR_CHANNEL: &str = "invalid Discord channel id";
/// `platforms.discord.home_channel` is not a mapping or its name is
/// not text.
pub const ERR_HOME: &str = "discord: platforms.discord.home_channel is malformed";
/// The home channel is not a nonzero Discord snowflake.
pub const ERR_HOME_CHANNEL: &str = "discord: DISCORD_HOME_CHANNEL is not a valid Discord snowflake";
/// The home thread is not a nonzero Discord snowflake.
pub const ERR_HOME_THREAD: &str =
    "discord: DISCORD_HOME_CHANNEL_THREAD_ID is not a valid Discord snowflake";
/// The reply mode is not `first`, `all` or `off`.
pub const ERR_REPLY_MODE: &str =
    "discord: DISCORD_REPLY_TO_MODE or reply_to_mode must be first, all or off";
/// The attachment cap is below the 1-byte minimum.
pub const ERR_ATTACHMENT: &str = "discord: max_attachment_bytes must be at least 1";
/// The backfill window is below the 60-second minimum.
pub const ERR_BACKFILL_WINDOW: &str =
    "discord: missed_message_backfill window_seconds must be at least 60";
/// The backfill page size is outside 1–500.
pub const ERR_BACKFILL_LIMIT: &str = "discord: missed_message_backfill limit must be 1-500";
/// The backfill dispatch bound is outside 1–100.
pub const ERR_BACKFILL_DISPATCHES: &str =
    "discord: missed_message_backfill max_dispatches must be 1-100";
/// The adapter (its HTTP client) could not be constructed.
pub const ERR_ADAPTER: &str = "discord: adapter could not be constructed";

/// Per-attachment download cap default (Interfaces: 32 MiB).
const DEFAULT_ATTACHMENT_BYTES: u64 = 33554432;
/// Backfill scan window default, in seconds (minimum 60).
const DEFAULT_BACKFILL_WINDOW: u64 = 21600;
/// Backfill page-size default (1–500).
const DEFAULT_BACKFILL_LIMIT: u64 = 100;
/// Backfill per-reconnect dispatch default (1–100).
const DEFAULT_BACKFILL_DISPATCHES: u64 = 10;
/// Longest slash command or option description Discord accepts.
const MAX_COMMAND_TEXT: usize = 100;

/// The registered [`super::Factory`]: pure construction against the
/// live gateway types, no start and no network.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    let opts = Options::new(boot, PLATFORM);
    let enabled = opts.enabled()?;
    if enabled == Some(false) {
        return Ok(None);
    }
    let Some(token) = secret(boot, "DISCORD_BOT_TOKEN") else {
        return match enabled {
            Some(true) => Err(ERR_NO_TOKEN),
            _ => Ok(None),
        };
    };
    let account = match opts.text("account_id", "DISCORD_ACCOUNT_ID")? {
        Some(raw) => snowflake(&raw).map_err(|_| ERR_NO_ACCOUNT)?,
        None => {
            eprintln!(
                "hermes-agent gateway: profile '{}': discord: {} (run `hermes setup` to configure Discord)",
                boot.profile.name, ERR_NO_ACCOUNT
            );
            return Err(ERR_NO_ACCOUNT);
        }
    };

    let admission = opts.admission()?;
    let global_users = parse_allowlist(secret(boot, "GATEWAY_ALLOWED_USERS").unwrap_or_default());
    let has_allowlist = !admission.allowed_users.is_empty()
        || admission.allow_all_users
        || !global_users.is_empty();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let section = section(boot.config)?;
    let extra = extra_of(section)?;
    let alias = alias_of(boot.config)?;
    let require_mention = opts.flag("require_mention", "DISCORD_REQUIRE_MENTION", true)?;
    let routing = DiscordRouting {
        require_mention,
        thread_require_mention: opts.flag(
            "thread_require_mention",
            "DISCORD_THREAD_REQUIRE_MENTION",
            false,
        )?,
        auto_thread: opts.flag("auto_thread", "DISCORD_AUTO_THREAD", true)?,
        free_response_auto_thread: opts.flag(
            "free_response_auto_thread",
            "DISCORD_FREE_RESPONSE_AUTO_THREAD",
            false,
        )?,
        disable_dms: opts.flag("disable_dms", "DISCORD_DISABLE_DMS", false)?,
        allowed_channels: channels(&opts, "allowed_channels", "DISCORD_ALLOWED_CHANNELS")?,
        ignored_channels: channels(&opts, "ignored_channels", "DISCORD_IGNORED_CHANNELS")?,
        free_response_channels: channels(
            &opts,
            "free_response_channels",
            "DISCORD_FREE_RESPONSE_CHANNELS",
        )?,
        no_thread_channels: channels(&opts, "no_thread_channels", "DISCORD_NO_THREAD_CHANNELS")?,
    };
    let cap = attachment_cap(&opts)?;
    let sync = command_sync(boot, &opts)?;
    let recovery = backfill(boot, extra, alias)?;
    let home = home(boot, section)?;
    let reply = reply_mode(boot, extra, alias)?;

    let mut allowed_users: Vec<String> = admission.allowed_users.iter().cloned().collect();
    allowed_users.sort();
    let gateway = DiscordGateway {
        token: token.to_owned(),
        account_id: account.clone(),
        allowed_users,
        allowed_roles: Vec::new(),
        checkpoint: boot
            .profile
            .home
            .join("gateway")
            .join(format!("discord-{account}.json")),
        recovery,
        commands: slash_commands(),
        command_sync: sync,
    };
    let config = DiscordConfig {
        bot_user_id: Some(account.clone()),
        ..Default::default()
    };
    let adapter = DiscordAdapter::with_reqwest_token(token, config)
        .map_err(|_| ERR_ADAPTER)?
        .with_routing(routing)
        .with_attachment_cap(cap)
        .with_gateway(gateway);

    Ok(Some(Binding {
        adapter: Arc::new(adapter),
        account,
        webhook: None,
        admission,
        home,
        require_mention,
        group_users: HashSet::new(),
        dm,
        reply,
    }))
}

/// A secret or setting from Boot, trimmed; blank counts as unset.
fn secret<'a>(boot: &'a Boot<'a>, key: &str) -> Option<&'a str> {
    boot.secrets
        .get(key)
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

/// `platforms.discord` as a mapping; absent or null is `None`.
fn section(config: &Value) -> Result<Option<&Map<String, Value>>, &'static str> {
    match config.get("platforms") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(platforms)) => match platforms.get(PLATFORM) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(section)) => Ok(Some(section)),
            Some(_) => Err(ERR_SETTING),
        },
        Some(_) => Err(ERR_SETTING),
    }
}

/// `platforms.discord.extra` as a mapping; absent or null is `None`.
fn extra_of(
    section: Option<&Map<String, Value>>,
) -> Result<Option<&Map<String, Value>>, &'static str> {
    match section.and_then(|s| s.get("extra")) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(extra)) => Ok(Some(extra)),
        Some(_) => Err(ERR_SETTING),
    }
}

/// The top-level `discord` Python YAML alias as a mapping; absent or
/// null is `None`.
fn alias_of(config: &Value) -> Result<Option<&Map<String, Value>>, &'static str> {
    match config.get(PLATFORM) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(alias)) => Ok(Some(alias)),
        Some(_) => Err(ERR_SETTING),
    }
}

/// A validated Discord snowflake, canonicalised (`"007"` reads as
/// `"7"`); anything else is [`ERR_CHANNEL`], which carries no value.
fn snowflake(raw: &str) -> Result<String, &'static str> {
    parse_snowflake(raw, "id")
        .map(|id| id.to_string())
        .map_err(|_| ERR_CHANNEL)
}

/// A validated channel list: snowflakes (canonical) or `"*"`. Names
/// (`#general` or bare) and anything else is [`ERR_CHANNEL`], which
/// carries no value: names resolve only through D2's authenticated
/// channel state, which the factory never queries.
fn channels(opts: &Options<'_>, key: &str, env: &str) -> Result<Vec<String>, &'static str> {
    let mut ids: Vec<String> = opts
        .list(key, env)?
        .iter()
        .map(|raw| {
            if raw.as_str() == "*" {
                Ok(raw.clone())
            } else {
                snowflake(raw)
            }
        })
        .collect::<Result<_, _>>()?;
    ids.sort();
    ids.dedup();
    Ok(ids)
}

/// Python's truthy/falsy spellings; anything else is unrecognised.
fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// A YAML flag: native booleans, `0`/`1`, and the same spellings as
/// text; null is absent, anything else is [`ERR_SETTING`].
fn yaml_bool(value: &Value) -> Result<Option<bool>, &'static str> {
    match value {
        Value::Null => Ok(None),
        Value::Bool(on) => Ok(Some(*on)),
        Value::Number(n) => match n.as_u64() {
            Some(1) => Ok(Some(true)),
            Some(0) => Ok(Some(false)),
            _ => Err(ERR_SETTING),
        },
        Value::String(raw) => parse_flag(raw).ok_or(ERR_SETTING).map(Some),
        Value::Array(_) | Value::Object(_) => Err(ERR_SETTING),
    }
}

/// A YAML integer setting: native non-negative integers, or digit
/// text; null is absent, anything else is [`ERR_SETTING`].
fn yaml_uint(value: &Value) -> Result<Option<u64>, &'static str> {
    match value {
        Value::Null => Ok(None),
        Value::Number(n) => n.as_u64().ok_or(ERR_SETTING).map(Some),
        Value::String(raw) => raw.trim().parse::<u64>().map_err(|_| ERR_SETTING).map(Some),
        Value::Bool(_) | Value::Array(_) | Value::Object(_) => Err(ERR_SETTING),
    }
}

/// One YAML scalar inside a list: strings trim, numbers and booleans
/// stringify, null is skipped, collections are [`ERR_SETTING`].
fn yaml_scalar(value: &Value) -> Result<Option<String>, &'static str> {
    match value {
        Value::Null => Ok(None),
        Value::String(raw) => {
            let trimmed = raw.trim();
            Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
        }
        Value::Number(n) => Ok(Some(n.to_string())),
        Value::Bool(on) => Ok(Some(on.to_string())),
        Value::Array(_) | Value::Object(_) => Err(ERR_SETTING),
    }
}

/// A YAML string list: an array of scalars, or comma/whitespace
/// separated text; anything else is [`ERR_SETTING`].
fn string_list(value: &Value) -> Result<Vec<String>, &'static str> {
    match value {
        Value::String(text) => Ok(split(text)),
        Value::Array(items) => Ok(dedup(
            items
                .iter()
                .map(yaml_scalar)
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect(),
        )),
        _ => Err(ERR_SETTING),
    }
}

/// Split comma/whitespace-separated text, trimming and deduplicating
/// with first-seen order kept.
fn split(raw: &str) -> Vec<String> {
    dedup(
        raw.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect(),
    )
}

/// First-seen-order deduplication.
fn dedup(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items
        .into_iter()
        .filter(|item| seen.insert(item.clone()))
        .collect()
}

/// The per-attachment download cap in bytes: `extra`, then the alias,
/// then the environment, default 32 MiB. Zero is rejected (the
/// adapter never treats it as unlimited).
fn attachment_cap(opts: &Options<'_>) -> Result<usize, &'static str> {
    let bytes = opts.number(
        "max_attachment_bytes",
        "DISCORD_MAX_ATTACHMENT_BYTES",
        DEFAULT_ATTACHMENT_BYTES,
    )?;
    if bytes == 0 {
        return Err(ERR_ATTACHMENT);
    }
    usize::try_from(bytes).map_err(|_| ERR_ATTACHMENT)
}

/// The slash-command sync policy: safe by default, unknown input
/// falls back to safe (D6 owns the sync; G1 only reads the knob).
fn command_sync(boot: &Boot<'_>, opts: &Options<'_>) -> Result<CommandSync, &'static str> {
    let raw = opts.text("command_sync_policy", "DISCORD_COMMAND_SYNC_POLICY")?;
    let Some(raw) = raw else {
        return Ok(CommandSync::Safe);
    };
    match raw.to_ascii_lowercase().as_str() {
        "safe" => Ok(CommandSync::Safe),
        "bulk" => Ok(CommandSync::Bulk),
        "off" => Ok(CommandSync::Off),
        _ => {
            eprintln!(
                "hermes-agent gateway: profile '{}': discord: \
                 unknown command sync policy; falling back to 'safe'",
                boot.profile.name
            );
            Ok(CommandSync::Safe)
        }
    }
}

/// The missed-message backfill inputs: `extra` (then the alias) layer
/// `missed_message_backfill` mapping, then the scoped environment.
/// Unset channels stay `None` and scan the allowed/free union at
/// recovery time; an explicitly empty list disables the scan. Limits
/// are range-checked; every diagnostic is fixed and value-free.
fn backfill(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    alias: Option<&Map<String, Value>>,
) -> Result<DiscordRecovery, &'static str> {
    let block = [extra, alias]
        .into_iter()
        .flatten()
        .find_map(|layer| match layer.get("missed_message_backfill") {
            Some(Value::Object(block)) => Some(Ok(block)),
            Some(Value::Null) | None => None,
            Some(_) => Some(Err(ERR_SETTING)),
        })
        .transpose()?;
    let enabled = match block.and_then(|b| b.get("enabled")) {
        Some(value) => yaml_bool(value)?.unwrap_or(false),
        None => match secret(boot, "DISCORD_MISSED_MESSAGE_BACKFILL") {
            Some(raw) => parse_flag(raw).ok_or(ERR_SETTING)?,
            None => false,
        },
    };
    let channels = {
        let present = block
            .and_then(|b| b.get("channels"))
            .is_some_and(|v| !matches!(v, Value::Null))
            || secret(boot, "DISCORD_MISSED_MESSAGE_BACKFILL_CHANNELS").is_some();
        if !present {
            None
        } else {
            let raw = match block.and_then(|b| b.get("channels")) {
                None | Some(Value::Null) => {
                    match secret(boot, "DISCORD_MISSED_MESSAGE_BACKFILL_CHANNELS") {
                        Some(text) => split(text),
                        None => Vec::new(),
                    }
                }
                Some(value) => string_list(value)?,
            };
            let mut ids: Vec<String> = raw
                .iter()
                .map(|entry| snowflake(entry))
                .collect::<Result<_, _>>()?;
            ids.sort();
            ids.dedup();
            Some(ids)
        }
    };
    let window_seconds = match block.and_then(|b| b.get("window_seconds")) {
        Some(value) => yaml_uint(value)?.unwrap_or(DEFAULT_BACKFILL_WINDOW),
        None => match secret(boot, "DISCORD_MISSED_MESSAGE_BACKFILL_WINDOW_SECONDS") {
            Some(raw) => raw.trim().parse::<u64>().map_err(|_| ERR_SETTING)?,
            None => DEFAULT_BACKFILL_WINDOW,
        },
    };
    if window_seconds < 60 {
        return Err(ERR_BACKFILL_WINDOW);
    }
    let limit = match block.and_then(|b| b.get("limit")) {
        Some(value) => yaml_uint(value)?.unwrap_or(DEFAULT_BACKFILL_LIMIT),
        None => match secret(boot, "DISCORD_MISSED_MESSAGE_BACKFILL_LIMIT") {
            Some(raw) => raw.trim().parse::<u64>().map_err(|_| ERR_SETTING)?,
            None => DEFAULT_BACKFILL_LIMIT,
        },
    };
    if !(1..=500).contains(&limit) {
        return Err(ERR_BACKFILL_LIMIT);
    }
    let max_dispatches = match block.and_then(|b| b.get("max_dispatches")) {
        Some(value) => yaml_uint(value)?.unwrap_or(DEFAULT_BACKFILL_DISPATCHES),
        None => match secret(boot, "DISCORD_MISSED_MESSAGE_BACKFILL_MAX_DISPATCHES") {
            Some(raw) => raw.trim().parse::<u64>().map_err(|_| ERR_SETTING)?,
            None => DEFAULT_BACKFILL_DISPATCHES,
        },
    };
    if !(1..=100).contains(&max_dispatches) {
        return Err(ERR_BACKFILL_DISPATCHES);
    }
    Ok(DiscordRecovery {
        enabled,
        channels,
        window_seconds,
        limit: limit as u16,
        max_dispatches: max_dispatches as u16,
    })
}

/// A YAML id that may be written as text or as an integer.
fn yaml_id(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.trim().to_owned()),
        Value::Number(n) => n.as_i64().map(|n| n.to_string()),
        _ => None,
    }
}

/// The configured home route, environment first. With
/// `DISCORD_HOME_CHANNEL` set, only
/// `DISCORD_HOME_CHANNEL_THREAD_ID` supplies the thread (absent =
/// none): a YAML thread belongs to the YAML channel and is never
/// combined with another one. Both snowflakes are validated
/// separately; the display name is not part of a [`Route`].
fn home(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
) -> Result<Option<Route>, &'static str> {
    if let Some(raw) = secret(boot, "DISCORD_HOME_CHANNEL") {
        let chat = parse_snowflake(raw, "home_channel")
            .map(|id| id.to_string())
            .map_err(|_| ERR_HOME_CHANNEL)?;
        let thread = secret(boot, "DISCORD_HOME_CHANNEL_THREAD_ID")
            .map(|raw| {
                parse_snowflake(raw, "home_thread")
                    .map(|id| id.to_string())
                    .map_err(|_| ERR_HOME_THREAD)
            })
            .transpose()?;
        return Ok(Some(home_route(chat, thread)));
    }
    let home = match section.and_then(|s| s.get("home_channel")) {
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
        .get("channel_id")
        .or_else(|| home.get("chat_id"))
        .and_then(yaml_id)
        .ok_or(ERR_HOME_CHANNEL)
        .and_then(|raw| {
            parse_snowflake(&raw, "home_channel")
                .map(|id| id.to_string())
                .map_err(|_| ERR_HOME_CHANNEL)
        })?;
    let thread = match home.get("thread_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(value) => Some(yaml_id(value).ok_or(ERR_HOME_THREAD).and_then(|raw| {
            parse_snowflake(&raw, "home_thread")
                .map(|id| id.to_string())
                .map_err(|_| ERR_HOME_THREAD)
        })?),
    };
    Ok(Some(home_route(chat, thread)))
}

/// Discord homes are channels: a thread id only refines the route.
fn home_route(chat: String, thread: Option<String>) -> Route {
    Route {
        chat,
        kind: Kind::Channel,
        thread,
        scope: None,
    }
}

/// Reply quoting: `extra.reply_to_mode`, then the alias, then
/// `DISCORD_REPLY_TO_MODE`, default first. YAML 1.1 reads a bare
/// `off` as false, so false is off.
fn reply_mode(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    alias: Option<&Map<String, Value>>,
) -> Result<ReplyMode, &'static str> {
    let yaml = extra
        .and_then(|e| e.get("reply_to_mode"))
        .or_else(|| alias.and_then(|a| a.get("reply_to_mode")));
    match yaml {
        None | Some(Value::Null) => {}
        Some(Value::Bool(false)) => return Ok(ReplyMode::Off),
        Some(Value::String(raw)) => return reply_word(raw).ok_or(ERR_REPLY_MODE),
        Some(_) => return Err(ERR_REPLY_MODE),
    }
    match secret(boot, "DISCORD_REPLY_TO_MODE") {
        None => Ok(ReplyMode::First),
        Some(raw) => reply_word(raw).ok_or(ERR_REPLY_MODE),
    }
}

/// `first`, `all` or `off`, case-insensitive and trimmed.
fn reply_word(raw: &str) -> Option<ReplyMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "first" => Some(ReplyMode::First),
        "all" => Some(ReplyMode::All),
        "off" => Some(ReplyMode::Off),
        _ => None,
    }
}

/// Plan 01's [`CATALOG`](crate::commands::CATALOG) as Discord slash
/// specs: every canonical name plus every alias that fits Discord's
/// naming rules, in catalogue order with aliases right behind their
/// command. Descriptions are cut to 100 characters; commands that
/// take input carry one optional string `args` option.
fn slash_commands() -> Vec<SlashCommandSpec> {
    let mut specs = Vec::new();
    let mut seen = HashSet::new();
    for descriptor in crate::commands::CATALOG {
        push_command(
            &mut specs,
            &mut seen,
            descriptor.name,
            descriptor.description,
            descriptor.usage,
        );
        for alias in descriptor.aliases {
            push_command(
                &mut specs,
                &mut seen,
                alias,
                descriptor.description,
                descriptor.usage,
            );
        }
    }
    specs
}

fn push_command(
    specs: &mut Vec<SlashCommandSpec>,
    seen: &mut HashSet<String>,
    name: &str,
    description: &str,
    usage: &str,
) {
    if !valid_command_name(name) || !seen.insert(name.to_owned()) {
        return;
    }
    let description = truncate(description.trim(), MAX_COMMAND_TEXT);
    if description.is_empty() {
        return;
    }
    let usage = usage.trim();
    let options = if usage.is_empty() {
        Vec::new()
    } else {
        vec![CommandOptionSpec {
            name: "args".to_owned(),
            description: truncate(usage, MAX_COMMAND_TEXT),
            option_type: 3,
            required: false,
        }]
    };
    specs.push(SlashCommandSpec {
        name: name.to_owned(),
        description,
        options,
    });
}

/// Discord slash names: 1–32 chars of lowercase ASCII, digits, `_`,
/// `-`.
fn valid_command_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Cut to `max` characters on a char boundary.
fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_owned()
    } else {
        text.chars().take(max).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::Path;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_discord::live::CommandSync;
    use hermes_gateway::Kind;
    use serde_json::{Map, Value};

    use super::*;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::options::{ERR_BOT_SENDERS, Options};
    use crate::platforms::{DmRule, ReplyMode};

    const TOKEN: &str = "test-token";
    const ACCOUNT: &str = "123456789012345678";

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

    fn boot_of(f: &Fixture) -> Boot<'_> {
        Boot {
            profile: &f.profile,
            config: &f.config,
            secrets: &f.secrets,
        }
    }

    fn layers_of(f: &Fixture) -> (Option<&Map<String, Value>>, Option<&Map<String, Value>>) {
        let boot = boot_of(f);
        let section = section(boot.config).expect("section");
        let extra = extra_of(section).expect("extra");
        let alias = alias_of(boot.config).expect("alias");
        (extra, alias)
    }

    fn refused(vars: &[(&str, &str)], yaml: &str) -> &'static str {
        match run(&fixture("default", vars, yaml)) {
            Err(err) => err,
            Ok(Some(_)) => panic!("expected a refusal, got a binding"),
            Ok(None) => panic!("expected a refusal, got disabled"),
        }
    }

    #[tokio::test]
    async fn discord_factory_tristate() {
        // Absent: no token, no config.
        assert!(run(&fixture("default", &[], "")).expect("ok").is_none());

        // Disabled short-circuits before any credential use: an
        // invalid token and account are never read.
        let disabled = run(&fixture(
            "default",
            &[
                ("DISCORD_BOT_TOKEN", "!!! not a token !!!"),
                ("DISCORD_ACCOUNT_ID", "bogus"),
            ],
            "platforms:\n  discord:\n    enabled: false\n",
        ))
        .expect("ok");
        assert!(disabled.is_none(), "explicit enabled: false wins");

        // Enabled without a usable token is an error; without
        // `enabled` the platform stays off.
        assert_eq!(
            refused(
                &[("DISCORD_BOT_TOKEN", "   ")],
                "platforms:\n  discord:\n    enabled: true\n",
            ),
            ERR_NO_TOKEN
        );
        assert!(
            run(&fixture(
                "default",
                &[],
                "platforms:\n  discord:\n    enabled: true\n",
            ))
            .is_err()
        );

        // A token without a numeric account id is the fixed missing-id
        // error, free of values; ids are never derived from token bytes.
        let err = match run(&fixture("default", &[("DISCORD_BOT_TOKEN", TOKEN)], "")) {
            Err(err) => err,
            Ok(_) => panic!("expected the missing-id refusal"),
        };
        assert_eq!(err, ERR_NO_ACCOUNT);
        assert!(!err.contains(TOKEN), "diagnostic echoes a value: {err}");
        for bad in ["abc", "0", "-5", "12a", "11 22"] {
            let err = refused(
                &[("DISCORD_BOT_TOKEN", TOKEN), ("DISCORD_ACCOUNT_ID", bad)],
                "",
            );
            assert_eq!(err, ERR_NO_ACCOUNT, "account {bad:?}");
            assert!(!err.contains(bad), "diagnostic echoes a value: {err}");
        }
        assert_eq!(
            refused(
                &[("DISCORD_BOT_TOKEN", TOKEN), ("DISCORD_ACCOUNT_ID", "   "),],
                "",
            ),
            ERR_NO_ACCOUNT,
            "blank counts as unset"
        );

        // Admission is numeric-only: usernames and roles are refused,
        // and bot senders stay denied.
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_ALLOWED_USERS", "alice"),
                ],
                "",
            ),
            ERR_SETTING
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ],
                "platforms:\n  discord:\n    extra:\n      allowed_roles:\n        - \"123\"\n",
            ),
            ERR_SETTING,
            "numeric roles stay unsupported for admission"
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_ALLOW_BOTS", "all"),
                ],
                "",
            ),
            ERR_BOT_SENDERS
        );

        // Configured: one gateway instance, no webhook, Interfaces
        // defaults. build() is synchronous, so nothing it attached
        // could have run yet; the test itself performs no start, send
        // or REST call of its own.
        let configured = fixture(
            "default",
            &[
                ("DISCORD_BOT_TOKEN", TOKEN),
                ("DISCORD_ACCOUNT_ID", ACCOUNT),
            ],
            "",
        );
        let binding = run(&configured).expect("factory ok").expect("enabled");
        assert_eq!(binding.account, ACCOUNT);
        assert_eq!(binding.adapter.platform(), "discord");
        assert!(
            binding.webhook.is_none(),
            "the gateway binds one instance with no webhook"
        );
        assert!(binding.group_users.is_empty());
        assert!(binding.admission.allowed_users.is_empty());
        assert!(!binding.admission.allow_all_users);
        assert!(binding.require_mention, "Interfaces default");
        assert_eq!(binding.dm, DmRule::Pair, "no allowlist pairs");
        assert_eq!(binding.reply, ReplyMode::First, "Interfaces default");
        assert!(binding.home.is_none(), "no home by default");
        binding.adapter.shutdown().await;

        // A channel name is refused at build: names resolve only
        // through D2's authenticated channel state, which the factory
        // never queries, so the factory performs no network.
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_ALLOWED_CHANNELS", "#general"),
                ],
                "",
            ),
            ERR_CHANNEL
        );

        // Channel lists: ids canonicalise, "*" passes, names fail.
        let f = fixture(
            "default",
            &[
                ("DISCORD_ALLOWED_CHANNELS", "007, 42"),
                ("DISCORD_IGNORED_CHANNELS", "*"),
            ],
            "platforms:\n  discord:\n    extra:\n      no_thread_channels:\n        - \"9\"\n",
        );
        let boot = boot_of(&f);
        let opts = Options::new(&boot, PLATFORM);
        assert_eq!(
            channels(&opts, "allowed_channels", "DISCORD_ALLOWED_CHANNELS").expect("ids"),
            ["42", "7"],
        );
        assert_eq!(
            channels(&opts, "ignored_channels", "DISCORD_IGNORED_CHANNELS").expect("wildcard"),
            ["*"],
        );
        assert_eq!(
            channels(&opts, "no_thread_channels", "DISCORD_NO_THREAD_CHANNELS").expect("yaml"),
            ["9"],
        );
        for bad in ["#general", "general", "12a", "0"] {
            let f = fixture("default", &[("DISCORD_ALLOWED_CHANNELS", bad)], "");
            let boot = boot_of(&f);
            let opts = Options::new(&boot, PLATFORM);
            let err = channels(&opts, "allowed_channels", "DISCORD_ALLOWED_CHANNELS")
                .expect_err("name refused");
            assert_eq!(err, ERR_CHANNEL, "entry {bad:?}");
            assert!(!err.contains(bad), "diagnostic echoes a value: {err}");
        }

        // Backfill defaults: disabled, union channels, 21600/100/10.
        let f = fixture("default", &[], "");
        let boot = boot_of(&f);
        let (extra, alias) = layers_of(&f);
        let recovery = backfill(&boot, extra, alias).expect("defaults");
        assert!(!recovery.enabled);
        assert!(
            recovery.channels.is_none(),
            "unset scans the allowed/free union"
        );
        assert_eq!(
            (
                recovery.window_seconds,
                recovery.limit,
                recovery.max_dispatches
            ),
            (21600, 100, 10),
        );
        // Backfill bounds are range-checked with fixed diagnostics.
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_MISSED_MESSAGE_BACKFILL_WINDOW_SECONDS", "59"),
                ],
                "",
            ),
            ERR_BACKFILL_WINDOW
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_MISSED_MESSAGE_BACKFILL_LIMIT", "501"),
                ],
                "",
            ),
            ERR_BACKFILL_LIMIT
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_MISSED_MESSAGE_BACKFILL_MAX_DISPATCHES", "0"),
                ],
                "",
            ),
            ERR_BACKFILL_DISPATCHES
        );
        // The backfill wildcard is a setup error.
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_MISSED_MESSAGE_BACKFILL_CHANNELS", "*"),
                ],
                "",
            ),
            ERR_CHANNEL
        );

        // Sync policy: safe by default, unknown falls back to safe.
        let f = fixture("default", &[], "");
        let boot = boot_of(&f);
        let opts = Options::new(&boot, PLATFORM);
        assert!(matches!(
            command_sync(&boot, &opts).expect("default"),
            CommandSync::Safe
        ));
        let f = fixture("default", &[("DISCORD_COMMAND_SYNC_POLICY", "bogus")], "");
        let boot = boot_of(&f);
        let opts = Options::new(&boot, PLATFORM);
        assert!(matches!(
            command_sync(&boot, &opts).expect("fallback"),
            CommandSync::Safe
        ));

        // Reply mode: first by default, all or off on request.
        let f = fixture("default", &[("DISCORD_REPLY_TO_MODE", "ALL")], "");
        let boot = boot_of(&f);
        let (extra, alias) = layers_of(&f);
        assert_eq!(
            reply_mode(&boot, extra, alias).expect("env"),
            ReplyMode::All
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_REPLY_TO_MODE", "maybe"),
                ],
                "",
            ),
            ERR_REPLY_MODE
        );

        // The catalogue becomes slash specs: every name plus fitting
        // aliases, descriptions within the 100-character cap, one
        // optional string `args` option exactly for commands with input.
        let specs = slash_commands();
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        let expected: usize = crate::commands::CATALOG
            .iter()
            .map(|d| 1 + d.aliases.len())
            .sum();
        assert_eq!(specs.len(), expected, "the whole catalogue is registered");
        let unique: HashSet<&str> = names.iter().copied().collect();
        assert_eq!(unique.len(), names.len(), "no duplicate slash names");
        for d in crate::commands::CATALOG {
            assert!(
                names.contains(&d.name),
                "catalogue name missing: {}",
                d.name
            );
            for alias in d.aliases {
                assert!(names.contains(alias), "alias missing: {alias}");
            }
        }
        for spec in &specs {
            assert!(
                valid_command_name(&spec.name),
                "slash name fits Discord: {}",
                spec.name
            );
            assert!(
                !spec.description.is_empty() && spec.description.chars().count() <= 100,
                "description within cap: {}",
                spec.name
            );
        }
        let stop = specs.iter().find(|s| s.name == "stop").expect("stop");
        assert!(
            stop.options.is_empty(),
            "input-free commands take no options"
        );
        let new = specs.iter().find(|s| s.name == "new").expect("new");
        assert_eq!(new.options.len(), 1);
        assert_eq!(new.options[0].name, "args");
        assert!(!new.options[0].required);
        assert_eq!(new.options[0].option_type, 3, "args is a string option");
    }

    #[tokio::test]
    async fn discord_factory_home_uses_thread() {
        const PARENT: &str = "111111111111111111";
        const THREAD: &str = "222222222222222222";

        // Environment channel plus thread: the route keeps the parent
        // and the thread separate.
        let f = fixture(
            "default",
            &[
                ("DISCORD_BOT_TOKEN", TOKEN),
                ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ("DISCORD_HOME_CHANNEL", PARENT),
                ("DISCORD_HOME_CHANNEL_THREAD_ID", THREAD),
            ],
            "",
        );
        let binding = run(&f).expect("factory ok").expect("enabled");
        let home = binding.home.expect("home");
        assert_eq!(home.chat, PARENT);
        assert_eq!(home.kind, Kind::Channel);
        assert_eq!(home.thread.as_deref(), Some(THREAD));
        assert!(home.scope.is_none());
        assert_ne!(
            home.chat,
            home.thread.as_deref().expect("thread"),
            "parent and thread stay separate"
        );
        binding.adapter.shutdown().await;

        // Without a thread the route is the channel itself.
        let f = fixture(
            "default",
            &[
                ("DISCORD_BOT_TOKEN", TOKEN),
                ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ("DISCORD_HOME_CHANNEL", PARENT),
            ],
            "",
        );
        let binding = run(&f).expect("factory ok").expect("enabled");
        let home = binding.home.expect("home");
        assert_eq!(home.chat, PARENT);
        assert!(home.thread.is_none());
        binding.adapter.shutdown().await;

        // YAML fallback carries channel and thread together.
        let f = fixture(
            "default",
            &[
                ("DISCORD_BOT_TOKEN", TOKEN),
                ("DISCORD_ACCOUNT_ID", ACCOUNT),
            ],
            "platforms:\n  discord:\n    home_channel:\n      channel_id: \"111111111111111111\"\n      thread_id: \"222222222222222222\"\n      name: Ops\n",
        );
        let binding = run(&f).expect("factory ok").expect("enabled");
        let home = binding.home.expect("home");
        assert_eq!(home.chat, PARENT);
        assert_eq!(home.kind, Kind::Channel);
        assert_eq!(home.thread.as_deref(), Some(THREAD));
        binding.adapter.shutdown().await;

        // An environment channel never borrows the YAML topic.
        let f = fixture(
            "default",
            &[
                ("DISCORD_BOT_TOKEN", TOKEN),
                ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ("DISCORD_HOME_CHANNEL", PARENT),
            ],
            "platforms:\n  discord:\n    home_channel:\n      channel_id: \"333333333333333333\"\n      thread_id: \"444444444444444444\"\n",
        );
        let binding = run(&f).expect("factory ok").expect("enabled");
        let home = binding.home.expect("home");
        assert_eq!(home.chat, PARENT);
        assert!(home.thread.is_none(), "the YAML topic stays with YAML");
        binding.adapter.shutdown().await;

        // Both snowflakes are validated separately, with value-free
        // diagnostics.
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_HOME_CHANNEL", "abc"),
                ],
                "",
            ),
            ERR_HOME_CHANNEL
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                    ("DISCORD_HOME_CHANNEL", PARENT),
                    ("DISCORD_HOME_CHANNEL_THREAD_ID", "0"),
                ],
                "",
            ),
            ERR_HOME_THREAD
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ],
                "platforms:\n  discord:\n    home_channel: 42\n",
            ),
            ERR_HOME
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ],
                "platforms:\n  discord:\n    home_channel:\n      chat_id: \"nope\"\n",
            ),
            ERR_HOME_CHANNEL
        );
        assert_eq!(
            refused(
                &[
                    ("DISCORD_BOT_TOKEN", TOKEN),
                    ("DISCORD_ACCOUNT_ID", ACCOUNT),
                ],
                "platforms:\n  discord:\n    home_channel:\n      channel_id: \"111111111111111111\"\n      thread_id: \"#general\"\n",
            ),
            ERR_HOME_THREAD
        );
    }
}
