//! Slack platform factory: builds one profile's Slack [`Binding`]
//! from its [`Boot`] inputs and attaches the signed Events API route
//! when the profile takes deliveries by webhook.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.slack`,
//! with the top-level `slack` mapping as the Python YAML alias) and
//! its isolated secrets are read — never the process environment, so a
//! named profile cannot pick up the default bot.
//!
//! **Enablement.** An explicit `enabled: false` in any of the three
//! spots wins and nothing else is read, so a disabled platform's
//! settings are ignored even when invalid. With a bot token the
//! factory requires exactly one mode (`SLACK_MODE=socket|events`):
//! socket mode needs the app token, events mode the signing secret,
//! and both need the team id. A token without its mode partner is the
//! fixed per-mode error. No id is ever derived from token bytes, and a
//! bot user id never substitutes for a channel id here.
//!
//! **Settings precedence** (Plan 02 Interfaces): `extra`, then the
//! top-level alias, then the scoped `SLACK_*` environment, then the
//! default. Native YAML types are accepted; anything else is a fixed
//! error, never a silent default.
//!
//! **Home.** `SLACK_HOME_CHANNEL` with optional
//! `SLACK_HOME_CHANNEL_THREAD_ID` (and display-only
//! `SLACK_HOME_CHANNEL_NAME`), else the YAML `home_channel` object
//! (`channel_id` or `chat_id`, optional `thread_id`). An environment
//! channel never borrows the YAML thread. Channel ids carry a `C`, `G`
//! or `D` prefix and threads are Slack timestamps; a bot user id (`U`)
//! is refused in either field. The home [`Route`] scope is the team.
//!
//! **Commands.** Plan 01's [`CATALOG`](crate::commands::CATALOG)
//! becomes the live command list: every canonical name plus every
//! alias, with the legacy `hermes` name kept.
//!
//! **No start, no network.** The factory never calls `start`, `send`
//! or any REST path; it only constructs the adapter over an
//! [`HttpTransport`](hermes_slack::transport::HttpTransport) client and
//! attaches the S1 live configuration. Plan 01 starts what it built.

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::admission::parse_allowlist;
use hermes_gateway::{Kind, Route};
use hermes_slack::events_api::events_router;
use hermes_slack::transport::HttpTransport;
use hermes_slack::watermark::parse_slack_ts;
use hermes_slack::{SlackAdapter, SlackConfig, SlackLive, SlackMode};
use serde_json::{Map, Value};

use super::options::{ERR_SETTING, Options};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// This factory's platform id.
pub const PLATFORM: &str = "slack";
/// The profile name is not a valid route segment.
pub const ERR_PROFILE: &str = "slack: profile name is invalid";
/// Enabled explicitly (or by token), but `SLACK_BOT_TOKEN` is unset,
/// blank, or missing the `xoxb-` prefix.
pub const ERR_NO_BOT_TOKEN: &str = "Slack bot token required";
/// Socket mode, but `SLACK_APP_TOKEN` is unset, blank, or missing the
/// `xapp-` prefix.
pub const ERR_NO_APP_TOKEN: &str = "Slack app token required";
/// Events mode, but `SLACK_SIGNING_SECRET` is unset or blank.
pub const ERR_NO_SIGNING_SECRET: &str = "Slack signing secret required";
/// A team id is configured but missing, or does not begin with `T`.
pub const ERR_NO_TEAM: &str = "Slack team id required";
/// The mode is missing, blank, or anything but `socket`|`events`.
pub const ERR_MODE: &str = "Slack mode must be socket or events";
/// A channel allow/ignore entry is not a `C`/`G`/`D` id (`#name` and
/// bot/user ids included: names resolve only through authenticated
/// channel state, which the factory never queries).
pub const ERR_CHANNEL: &str = "invalid Slack channel id";
/// `platforms.slack.home_channel` is not a mapping or its name is
/// not text.
pub const ERR_HOME: &str = "slack: platforms.slack.home_channel is malformed";
/// The home channel is not a `C`/`G`/`D` Slack channel id.
pub const ERR_HOME_CHANNEL: &str = "slack: SLACK_HOME_CHANNEL is not a valid Slack channel id";
/// The home thread is not a Slack timestamp.
pub const ERR_HOME_THREAD: &str =
    "slack: SLACK_HOME_CHANNEL_THREAD_ID is not a valid Slack timestamp";
/// The reply mode is not `first`, `all` or `off`.
pub const ERR_REPLY_MODE: &str =
    "slack: SLACK_REPLY_TO_MODE or reply_to_mode must be first, all or off";
/// The adapter (its HTTP client) could not be constructed.
pub const ERR_ADAPTER: &str = "slack: adapter could not be constructed";

/// The registered [`super::Factory`]: pure construction against the
/// live Slack types, no start and no network.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    let opts = Options::new(boot, PLATFORM);
    let enabled = opts.enabled()?;
    if enabled == Some(false) {
        return Ok(None);
    }
    let Some(bot_token) = secret(boot, "SLACK_BOT_TOKEN") else {
        return match enabled {
            Some(true) => Err(ERR_NO_BOT_TOKEN),
            _ => Ok(None),
        };
    };
    if !bot_token.starts_with("xoxb-") {
        return Err(ERR_NO_BOT_TOKEN);
    }
    let mode = match opts.text("mode", "SLACK_MODE")? {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "socket" => SlackMode::Socket,
            "events" => SlackMode::Events,
            _ => return Err(ERR_MODE),
        },
        None => return Err(ERR_MODE),
    };
    let (config, signing_secret) = match mode {
        SlackMode::Socket => {
            let Some(app_token) = secret(boot, "SLACK_APP_TOKEN") else {
                return Err(ERR_NO_APP_TOKEN);
            };
            if !app_token.starts_with("xapp-") {
                return Err(ERR_NO_APP_TOKEN);
            }
            // Blank tokens are excluded above, so this only fails on
            // an internal error; the fixed error carries no value.
            let config =
                SlackConfig::from_vars(Some(bot_token.to_owned()), Some(app_token.to_owned()))
                    .map_err(|_| ERR_ADAPTER)?;
            (config, None)
        }
        SlackMode::Events => {
            let Some(signing) = secret(boot, "SLACK_SIGNING_SECRET") else {
                return Err(ERR_NO_SIGNING_SECRET);
            };
            (
                SlackConfig {
                    bot_token: bot_token.to_owned(),
                    app_token: String::new(),
                },
                Some(signing.to_owned()),
            )
        }
    };
    let team = match opts.text("account_id", "SLACK_ACCOUNT_ID")? {
        Some(raw) => team_id(&raw).ok_or(ERR_NO_TEAM)?,
        None => {
            eprintln!(
                "hermes-agent gateway: profile '{}': slack: {} (run `hermes setup` to configure Slack)",
                boot.profile.name, ERR_NO_TEAM
            );
            return Err(ERR_NO_TEAM);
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
    let live = SlackLive {
        mode,
        team: team.clone(),
        checkpoint: boot
            .profile
            .home
            .join("gateway")
            .join(format!("slack-{team}.json")),
        require_mention: opts.flag("require_mention", "SLACK_REQUIRE_MENTION", true)?,
        thread_require_mention: opts.flag(
            "thread_require_mention",
            "SLACK_THREAD_REQUIRE_MENTION",
            false,
        )?,
        strict_mention: opts.flag("strict_mention", "SLACK_STRICT_MENTION", false)?,
        ignore_other_user_mentions: opts.flag(
            "ignore_other_user_mentions",
            "SLACK_IGNORE_OTHER_USER_MENTIONS",
            false,
        )?,
        thread_followup_silence: opts.flag(
            "thread_followup_silence",
            "SLACK_THREAD_FOLLOWUP_SILENCE",
            false,
        )?,
        disable_dms: opts.flag("disable_dms", "SLACK_DISABLE_DMS", false)?,
        reply_in_thread: opts.flag("reply_in_thread", "SLACK_REPLY_IN_THREAD", true)?,
        dm_top_level_threads_as_sessions: opts.flag(
            "dm_top_level_threads_as_sessions",
            "SLACK_DM_TOP_LEVEL_THREADS_AS_SESSIONS",
            true,
        )?,
        allowed_channels: channels(&opts, "allowed_channels", "SLACK_ALLOWED_CHANNELS")?,
        ignored_channels: channels(&opts, "ignored_channels", "SLACK_IGNORED_CHANNELS")?,
        free_response_channels: channels(
            &opts,
            "free_response_channels",
            "SLACK_FREE_RESPONSE_CHANNELS",
        )?,
        require_mention_channels: channels(
            &opts,
            "require_mention_channels",
            "SLACK_REQUIRE_MENTION_CHANNELS",
        )?,
        commands: slack_commands(),
    };
    let require_mention = live.require_mention;
    let home = home(boot, section, &team)?;
    let reply = reply_mode(boot, extra, alias)?;

    let transport: Arc<dyn hermes_slack::SlackTransport> = Arc::new(HttpTransport::new(
        config.bot_token.clone(),
        config.app_token.clone(),
    ));
    let adapter = Arc::new(SlackAdapter::new(config, transport).with_live(live));
    let webhook = match mode {
        SlackMode::Socket => None,
        SlackMode::Events => Some(events_router(
            &route_path(boot.profile.name.as_str()),
            (*adapter).clone(),
            signing_secret.unwrap_or_default(),
        )),
    };

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn hermes_gateway::PlatformAdapter>,
        account: team,
        webhook,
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

/// `platforms.slack` as a mapping; absent or null is `None`.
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

/// `platforms.slack.extra` as a mapping; absent or null is `None`.
fn extra_of(
    section: Option<&Map<String, Value>>,
) -> Result<Option<&Map<String, Value>>, &'static str> {
    match section.and_then(|s| s.get("extra")) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(extra)) => Ok(Some(extra)),
        Some(_) => Err(ERR_SETTING),
    }
}

/// The top-level `slack` Python YAML alias as a mapping; absent or
/// null is `None`.
fn alias_of(config: &Value) -> Result<Option<&Map<String, Value>>, &'static str> {
    match config.get(PLATFORM) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(alias)) => Ok(Some(alias)),
        Some(_) => Err(ERR_SETTING),
    }
}

/// A Slack team id: a `T` prefix with more id behind it. Bot tokens,
/// user ids and channel ids never pass.
fn team_id(raw: &str) -> Option<String> {
    let id = raw.trim();
    if id.len() > 1 && id.starts_with('T') && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        Some(id.to_owned())
    } else {
        None
    }
}

/// A Slack conversation id: `C` (channel), `G` (group/MPIM) or `D`
/// (DM). Names (`#general`), user ids (`U`) and bot ids (`B`) are
/// refused — a bot's user id never substitutes for a channel id here.
fn channel_id(raw: &str) -> Option<String> {
    let id = raw.trim();
    let mut chars = id.chars();
    match chars.next() {
        Some('C') | Some('G') | Some('D') => {}
        _ => return None,
    }
    if id.len() > 1 && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        Some(id.to_owned())
    } else {
        None
    }
}

/// A validated channel list: conversation ids only, sorted and
/// deduplicated. Anything else is [`ERR_CHANNEL`], which carries no
/// value: names resolve only through authenticated channel state,
/// which the factory never queries.
fn channels(opts: &Options<'_>, key: &str, env: &str) -> Result<Vec<String>, &'static str> {
    let mut ids: Vec<String> = opts
        .list(key, env)?
        .iter()
        .map(|raw| channel_id(raw).ok_or(ERR_CHANNEL))
        .collect::<Result<_, _>>()?;
    ids.sort();
    ids.dedup();
    Ok(ids)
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
/// `SLACK_HOME_CHANNEL` set, only `SLACK_HOME_CHANNEL_THREAD_ID`
/// supplies the thread (absent = none): a YAML thread belongs to the
/// YAML channel and is never combined with another one. The display
/// name (`SLACK_HOME_CHANNEL_NAME` or `name`) is not part of a
/// [`Route`]. Channel and thread live in their own fields: the channel
/// is a `C`/`G`/`D` id and the thread a Slack timestamp. The route
/// scope is the team, so one profile serves exactly one workspace.
fn home(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
    team: &str,
) -> Result<Option<Route>, &'static str> {
    if let Some(raw) = secret(boot, "SLACK_HOME_CHANNEL") {
        let chat = channel_id(raw).ok_or(ERR_HOME_CHANNEL)?;
        let thread = secret(boot, "SLACK_HOME_CHANNEL_THREAD_ID")
            .map(|raw| {
                parse_slack_ts(raw)
                    .map(|_| raw.to_owned())
                    .ok_or(ERR_HOME_THREAD)
            })
            .transpose()?;
        // Display only: honoured where the home is shown, never part
        // of the route.
        let _display_name = secret(boot, "SLACK_HOME_CHANNEL_NAME");
        return Ok(Some(home_route(chat, thread, team)));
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
        .and_then(|raw| channel_id(&raw))
        .ok_or(ERR_HOME_CHANNEL)?;
    let thread = match home.get("thread_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(value) => Some(
            yaml_id(value)
                .and_then(|raw| parse_slack_ts(&raw).map(|_| raw))
                .ok_or(ERR_HOME_THREAD)?,
        ),
    };
    Ok(Some(home_route(chat, thread, team)))
}

/// Slack homes are channels, groups or DMs; a thread id only refines
/// the route. The scope pins the route to this profile's workspace.
fn home_route(chat: String, thread: Option<String>, team: &str) -> Route {
    let kind = if chat.starts_with('D') {
        Kind::Dm
    } else if chat.starts_with('G') {
        Kind::Group
    } else {
        Kind::Channel
    };
    Route {
        chat,
        kind,
        thread,
        scope: Some(team.to_owned()),
    }
}

/// Reply quoting: `extra.reply_to_mode`, then the alias, then
/// `SLACK_REPLY_TO_MODE`, default first. YAML 1.1 reads a bare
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
    match secret(boot, "SLACK_REPLY_TO_MODE") {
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

/// The literal route for one profile (validated segments only).
fn route_path(profile: &str) -> String {
    format!("/webhooks/{PLATFORM}/{profile}")
}

/// Plan 01's [`CATALOG`](crate::commands::CATALOG) as Slack command
/// names: every canonical name plus every alias, in catalogue order,
/// with the legacy `hermes` name kept.
fn slack_commands() -> Vec<String> {
    let mut commands = Vec::new();
    for descriptor in crate::commands::CATALOG {
        push_command(&mut commands, descriptor.name);
        for alias in descriptor.aliases {
            push_command(&mut commands, alias);
        }
    }
    push_command(&mut commands, "hermes");
    commands
}

fn push_command(commands: &mut Vec<String>, name: &str) {
    let name = name.trim();
    if !name.is_empty() && !commands.iter().any(|seen| seen == name) {
        commands.push(name.to_owned());
    }
}

#[cfg(test)]
mod tests {
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use serde_json::Value;

    use super::*;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{DmRule, ReplyMode};

    const BOT: &str = "xoxb-fake-token";
    const APP: &str = "xapp-fake-token";
    const SECRET: &str = "fake-signing-secret";
    const TEAM: &str = "T12345";
    const CHANNEL: &str = "C12345";

    fn profile(name: &str, home: &std::path::Path) -> ProfileInfo {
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

    fn refused(vars: &[(&str, &str)], yaml: &str) -> &'static str {
        match run(&fixture("default", vars, yaml)) {
            Err(err) => err,
            Ok(Some(_)) => panic!("expected a refusal, got a binding"),
            Ok(None) => panic!("expected a refusal, got disabled"),
        }
    }

    #[tokio::test]
    async fn slack_factory_modes_are_exclusive() {
        // Events mode without a signing secret is refused, even with
        // the bot token, app token and team id present.
        let err = match run(&fixture(
            "default",
            &[
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_APP_TOKEN", APP),
                ("SLACK_MODE", "events"),
                ("SLACK_ACCOUNT_ID", TEAM),
            ],
            "",
        )) {
            Err(err) => err,
            Ok(_) => panic!("expected the missing-secret refusal"),
        };
        assert_eq!(err, ERR_NO_SIGNING_SECRET);
        assert_eq!(err, "Slack signing secret required");

        // Socket mode without an app token is refused, even with the
        // bot token and team id present.
        let err = match run(&fixture(
            "default",
            &[
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_MODE", "socket"),
                ("SLACK_ACCOUNT_ID", TEAM),
            ],
            "",
        )) {
            Err(err) => err,
            Ok(_) => panic!("expected the missing-app-token refusal"),
        };
        assert_eq!(err, ERR_NO_APP_TOKEN);
        assert_eq!(err, "Slack app token required");

        // The other mode's credential does not satisfy this mode:
        // events mode ignores a missing app token, socket mode
        // ignores a missing signing secret.
        let events = fixture(
            "default",
            &[
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_MODE", "events"),
                ("SLACK_SIGNING_SECRET", SECRET),
                ("SLACK_ACCOUNT_ID", TEAM),
            ],
            "",
        );
        run(&events)
            .expect("factory ok")
            .expect("events needs no app token");
        let socket = fixture(
            "default",
            &[
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_APP_TOKEN", APP),
                ("SLACK_MODE", "socket"),
                ("SLACK_ACCOUNT_ID", TEAM),
            ],
            "",
        );
        run(&socket)
            .expect("factory ok")
            .expect("socket needs no signing secret");

        // Invalid modes are rejected without fallback, and a missing
        // mode is rejected too: exactly one mode is required.
        for mode in ["poll", "sockets", "socket,events", ""] {
            let vars = vec![
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_APP_TOKEN", APP),
                ("SLACK_SIGNING_SECRET", SECRET),
                ("SLACK_MODE", mode),
                ("SLACK_ACCOUNT_ID", TEAM),
            ];
            assert_eq!(refused(&vars, ""), ERR_MODE, "mode {mode:?}");
        }
        assert_eq!(
            refused(
                &[
                    ("SLACK_BOT_TOKEN", BOT),
                    ("SLACK_APP_TOKEN", APP),
                    ("SLACK_SIGNING_SECRET", SECRET),
                    ("SLACK_ACCOUNT_ID", TEAM),
                ],
                "",
            ),
            ERR_MODE,
            "missing mode"
        );
    }

    #[tokio::test]
    async fn slack_factory_scope_is_team() {
        // Events mode mounts the profile webhook route and scopes the
        // home route to the team.
        let f = fixture(
            "default",
            &[
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_MODE", "events"),
                ("SLACK_SIGNING_SECRET", SECRET),
                ("SLACK_ACCOUNT_ID", TEAM),
                ("SLACK_HOME_CHANNEL", CHANNEL),
            ],
            "",
        );
        let binding = run(&f).expect("factory ok").expect("enabled");
        assert_eq!(binding.account, TEAM);
        assert_eq!(binding.adapter.platform(), "slack");
        assert!(
            binding.webhook.is_some(),
            "only the events binding mounts a route"
        );
        let home = binding.home.expect("home");
        assert_eq!(home.chat, CHANNEL);
        assert_eq!(home.scope.as_deref(), Some(TEAM));
        assert_eq!(binding.dm, DmRule::Pair);
        assert_eq!(binding.reply, ReplyMode::First);
        binding.adapter.shutdown().await;

        // Socket mode mounts no route but keeps the same account.
        let f = fixture(
            "default",
            &[
                ("SLACK_BOT_TOKEN", BOT),
                ("SLACK_APP_TOKEN", APP),
                ("SLACK_MODE", "socket"),
                ("SLACK_ACCOUNT_ID", TEAM),
            ],
            "",
        );
        let binding = run(&f).expect("factory ok").expect("enabled");
        assert_eq!(binding.account, TEAM);
        assert!(binding.webhook.is_none(), "socket mode mounts no route");
        binding.adapter.shutdown().await;
    }
}
