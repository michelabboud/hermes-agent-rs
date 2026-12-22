//! Matrix platform factory: builds one profile's Matrix [`Binding`]
//! from its [`Boot`] inputs. No webhook: Matrix polls the homeserver.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.matrix`,
//! with the top-level `matrix` mapping as the Python YAML alias) and
//! its isolated secrets are read — never the process environment, so a
//! named profile cannot pick up the default bot.
//!
//! **Enablement.** An explicit `enabled: false` in any of the three
//! spots wins and nothing else is read, so a disabled platform's
//! settings are ignored even when invalid. With an access token the
//! factory requires the homeserver (`extra.homeserver`, then
//! `MATRIX_HOMESERVER_URL`, then `MATRIX_HOMESERVER`) and the full MXID
//! (`extra.user_id` or `MATRIX_USER_ID`). A token without either is
//! the fixed missing-value error.
//!
//! **No password, no encryption.** The token comes only from the
//! isolated [`ProfileSecrets`](hermes_agent::turn_factory::ProfileSecrets):
//! a password-only config is refused — the operator obtains and
//! rotates the token outside Hermes. Any encryption opt-in
//! (`e2ee_mode=optional|required`, `MATRIX_E2EE_MODE=optional|required`,
//! or legacy `MATRIX_ENCRYPTION=true`) is refused with the fixed
//! error: this build sends plaintext only and fails closed on
//! encrypted rooms. Default is off.
//!
//! **Settings precedence** (Plan 02 Interfaces): `extra`, then the
//! top-level alias, then the scoped `MATRIX_*` environment, then the
//! default. Native YAML types are accepted; anything else is a fixed
//! error, never a silent default.
//!
//! **Home.** `MATRIX_HOME_ROOM`, else the YAML `home_channel` object
//! (`room_id` or `chat_id`, optional `thread_id` holding the reply
//! event). Room and event ids are validated separately as opaque
//! colon ids — never split on colons — and the display name is not
//! part of a [`Route`].
//!
//! **No start, no network.** The factory never calls `start`, `send`
//! or any sync path; it only constructs the [`LiveMatrixClient`]
//! through [`LiveMatrixClient::configured`], which validates without
//! touching the network. Identity verification against whoami runs at
//! `start`, not here. An encrypted or unknown home fails closed when
//! used, via the client's strict room state.

use std::collections::HashSet;
use std::sync::Arc;

use hermes_gateway::admission::parse_allowlist;
use hermes_gateway::{Kind, Route};
use hermes_matrix::adapter::{MatrixRouting, MatrixScope};
use hermes_matrix::config::validate_homeserver_url;
use hermes_matrix::live::{DEFAULT_MAX_MEDIA_BYTES, LiveMatrixClient, MatrixLive, catch_up};
use hermes_matrix::{
    EventId, MatrixAdapter, MatrixConfig, RoomId, UserId, resolve_max_message_length,
};
use serde_json::{Map, Value};

use super::options::{ERR_SETTING, Options};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// This factory's platform id.
pub const PLATFORM: &str = "matrix";
/// The profile name is not a valid route segment.
pub const ERR_PROFILE: &str = "matrix: profile name is invalid";
/// Enabled (or token-configured), but `MATRIX_ACCESS_TOKEN` is unset
/// or blank. Password-only configs are refused the same way: the
/// operator obtains and rotates the token outside Hermes.
pub const ERR_NO_TOKEN: &str = "Matrix access token required";
/// A token is configured but no homeserver is.
pub const ERR_NO_HOMESERVER: &str = "Matrix homeserver URL required";
/// The homeserver is not an HTTPS URL without userinfo, query or
/// fragment.
pub const ERR_HOMESERVER: &str = "invalid Matrix homeserver URL";
/// A token is configured but no user id is.
pub const ERR_NO_USER: &str = "Matrix user id required";
/// The user id is not an exact `@local:server` MXID.
pub const ERR_USER: &str = "invalid Matrix user id";
/// Encryption was requested, which this build does not implement.
pub const ERR_ENCRYPTION: &str = "Matrix encryption is unavailable in this build";
/// A room allow/free-response entry is not a `!opaque:server` id.
pub const ERR_ROOM: &str = "invalid Matrix room id";
/// `platforms.matrix.home_channel` is not a mapping or its name is
/// not text.
pub const ERR_HOME: &str = "matrix: platforms.matrix.home_channel is malformed";
/// The home room is not a `!opaque:server` Matrix room id.
pub const ERR_HOME_ROOM: &str = "matrix: MATRIX_HOME_ROOM is not a valid Matrix room id";
/// The home event is not a `$opaque` Matrix event id.
pub const ERR_HOME_EVENT: &str = "matrix: MATRIX_HOME_ROOM event is not a valid Matrix event id";
/// The media cap is below the 1-byte minimum.
pub const ERR_MEDIA_BYTES: &str = "matrix: max_media_bytes must be at least 1";
/// The session scope is not `auto`, `room` or `thread`.
pub const ERR_SESSION_SCOPE: &str =
    "matrix: MATRIX_SESSION_SCOPE or session_scope must be auto, room or thread";
/// The reply mode is not `first`, `all` or `off`.
pub const ERR_REPLY_MODE: &str =
    "matrix: MATRIX_REPLY_TO_MODE or reply_to_mode must be first, all or off";
/// The adapter (its live client) could not be constructed.
pub const ERR_ADAPTER: &str = "matrix: adapter could not be constructed";

/// The registered [`super::Factory`]: pure construction against the
/// live Matrix types, no start and no network.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    let opts = Options::new(boot, PLATFORM);
    let enabled = opts.enabled()?;
    if enabled == Some(false) {
        return Ok(None);
    }
    // Encryption is refused before anything else, so the fixed error
    // holds even when the token, homeserver and user id are all valid.
    encryption_gate(&opts)?;
    let Some(token) = secret(boot, "MATRIX_ACCESS_TOKEN") else {
        return match enabled {
            Some(true) => Err(ERR_NO_TOKEN),
            _ => Ok(None),
        };
    };
    let homeserver = homeserver(boot, &opts)?;
    let user = match opts.text("user_id", "MATRIX_USER_ID")? {
        Some(raw) => UserId::parse_user_id(raw.trim())
            .map(|id| id.to_string())
            .map_err(|_| ERR_USER)?,
        None => {
            eprintln!(
                "hermes-agent gateway: profile '{}': matrix: {} (run `hermes setup` to configure Matrix)",
                boot.profile.name, ERR_NO_USER
            );
            return Err(ERR_NO_USER);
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

    let mut config = MatrixConfig::new(&homeserver).map_err(|_| ERR_HOMESERVER)?;
    config.own_user_id = Some(user.clone());
    config.allow_group_rooms = opts.flag("allow_group_rooms", "MATRIX_ALLOW_GROUP_ROOMS", false)?;
    config.allowed_rooms = rooms(&opts, "allowed_rooms", "MATRIX_ALLOWED_ROOMS")?;
    config.process_notices = opts.flag("process_notices", "MATRIX_PROCESS_NOTICES", false)?;
    let max_length = opts.number(
        "max_message_length",
        "MATRIX_MAX_MESSAGE_LENGTH",
        resolve_max_message_length(None) as u64,
    )?;
    config.max_message_length =
        resolve_max_message_length(Some(i64::try_from(max_length).map_err(|_| ERR_SETTING)?));

    let routing = MatrixRouting {
        require_mention: opts.flag("require_mention", "MATRIX_REQUIRE_MENTION", true)?,
        thread_require_mention: opts.flag(
            "thread_require_mention",
            "MATRIX_THREAD_REQUIRE_MENTION",
            false,
        )?,
        auto_thread: opts.flag("auto_thread", "MATRIX_AUTO_THREAD", true)?,
        dm_auto_thread: opts.flag("dm_auto_thread", "MATRIX_DM_AUTO_THREAD", false)?,
        dm_mention_threads: opts.flag("dm_mention_threads", "MATRIX_DM_MENTION_THREADS", false)?,
        session_scope: scope(&opts)?,
        free_response_rooms: rooms(&opts, "free_response_rooms", "MATRIX_FREE_RESPONSE_ROOMS")?,
    };
    let require_mention = routing.require_mention;

    let window = opts.number(
        "catch_up_window_seconds",
        "MATRIX_CATCH_UP_WINDOW_SECONDS",
        0,
    )?;
    let media = opts.number(
        "max_media_bytes",
        "MATRIX_MAX_MEDIA_BYTES",
        DEFAULT_MAX_MEDIA_BYTES as u64,
    )?;
    if media == 0 {
        return Err(ERR_MEDIA_BYTES);
    }
    let live = MatrixLive {
        checkpoint: boot.profile.home.join("gateway").join("matrix-sync.json"),
        profile_home: boot.profile.home.clone(),
        catch_up_window_seconds: catch_up::clamp_catch_up_window(window.min(u32::MAX as u64) as u32),
        max_media_bytes: usize::try_from(media).map_err(|_| ERR_MEDIA_BYTES)?,
        reactions: opts.flag("reactions", "MATRIX_REACTIONS", true)?,
    };

    let home = home(boot, section)?;
    let reply = reply_mode(boot, extra, alias)?;

    // Validates only: HTTPS homeserver, non-blank token, exact MXID.
    // No request is made; whoami runs at `start`.
    let client =
        LiveMatrixClient::configured(&homeserver, token, &user, live).map_err(|_| ERR_ADAPTER)?;
    let adapter = MatrixAdapter::with_client(config, Arc::new(client)).with_routing(routing);

    Ok(Some(Binding {
        adapter: Arc::new(adapter),
        account: user,
        webhook: None,
        admission,
        home,
        require_mention,
        group_users: HashSet::new(),
        dm,
        reply,
    }))
}

/// Refuse every encryption opt-in with the fixed error: this build
/// sends plaintext only. `e2ee_mode` (extra, alias, `MATRIX_E2EE_MODE`)
/// accepts `off`; `optional` and `required` are refused; anything else
/// is a setting error, never a silent default. The legacy
/// `MATRIX_ENCRYPTION` flag (or `encryption` key) refuses when truthy.
fn encryption_gate(opts: &Options<'_>) -> Result<(), &'static str> {
    if let Some(raw) = opts.text("e2ee_mode", "MATRIX_E2EE_MODE")? {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => {}
            "optional" | "required" => return Err(ERR_ENCRYPTION),
            _ => return Err(ERR_SETTING),
        }
    }
    if let Some(raw) = opts.text("encryption", "MATRIX_ENCRYPTION")? {
        match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => return Err(ERR_ENCRYPTION),
            "false" | "0" | "no" | "off" => {}
            _ => return Err(ERR_SETTING),
        }
    }
    Ok(())
}

/// The homeserver: `extra.homeserver`, then `MATRIX_HOMESERVER_URL`,
/// then `MATRIX_HOMESERVER`. HTTPS only, with no userinfo, query or
/// fragment; the shared validator normalises the rest.
fn homeserver(boot: &Boot<'_>, opts: &Options<'_>) -> Result<String, &'static str> {
    let raw = match opts.text("homeserver", "MATRIX_HOMESERVER_URL")? {
        Some(found) => found,
        None => match secret(boot, "MATRIX_HOMESERVER") {
            Some(found) => found.to_owned(),
            None => return Err(ERR_NO_HOMESERVER),
        },
    };
    if raw.contains(['?', '#']) {
        return Err(ERR_HOMESERVER);
    }
    let url = validate_homeserver_url(&raw).map_err(|_| ERR_HOMESERVER)?;
    if !url.starts_with("https://") {
        return Err(ERR_HOMESERVER);
    }
    Ok(url)
}

/// A validated room list: `!opaque:server` ids only, kept whole — room
/// ids are never split on colons. Anything else is [`ERR_ROOM`],
/// which carries no value.
fn rooms(opts: &Options<'_>, key: &str, env: &str) -> Result<HashSet<String>, &'static str> {
    opts.list(key, env)?
        .iter()
        .map(|raw| {
            RoomId::parse_room_id(raw.trim())
                .map(|id| id.to_string())
                .map_err(|_| ERR_ROOM)
        })
        .collect()
}

/// The thread session scope: `auto` by default, also `room` or
/// `thread`. Anything else is [`ERR_SESSION_SCOPE`].
fn scope(opts: &Options<'_>) -> Result<MatrixScope, &'static str> {
    match opts.text("session_scope", "MATRIX_SESSION_SCOPE")? {
        None => Ok(MatrixScope::Auto),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(MatrixScope::Auto),
            "room" => Ok(MatrixScope::Room),
            "thread" => Ok(MatrixScope::Thread),
            _ => Err(ERR_SESSION_SCOPE),
        },
    }
}

/// A secret or setting from Boot, trimmed; blank counts as unset.
fn secret<'a>(boot: &'a Boot<'a>, key: &str) -> Option<&'a str> {
    boot.secrets
        .get(key)
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

/// `platforms.matrix` as a mapping; absent or null is `None`.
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

/// `platforms.matrix.extra` as a mapping; absent or null is `None`.
fn extra_of(
    section: Option<&Map<String, Value>>,
) -> Result<Option<&Map<String, Value>>, &'static str> {
    match section.and_then(|s| s.get("extra")) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(extra)) => Ok(Some(extra)),
        Some(_) => Err(ERR_SETTING),
    }
}

/// The top-level `matrix` Python YAML alias as a mapping; absent or
/// null is `None`.
fn alias_of(config: &Value) -> Result<Option<&Map<String, Value>>, &'static str> {
    match config.get(PLATFORM) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(alias)) => Ok(Some(alias)),
        Some(_) => Err(ERR_SETTING),
    }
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
/// `MATRIX_HOME_ROOM` set there is no thread: a YAML event belongs to
/// the YAML room and is never combined with another one. Room and
/// event ids are validated separately as opaque colon ids; the
/// display name is not part of a [`Route`].
fn home(
    boot: &Boot<'_>,
    section: Option<&Map<String, Value>>,
) -> Result<Option<Route>, &'static str> {
    if let Some(raw) = secret(boot, "MATRIX_HOME_ROOM") {
        let room = RoomId::parse_room_id(raw.trim())
            .map(|id| id.to_string())
            .map_err(|_| ERR_HOME_ROOM)?;
        return Ok(Some(home_route(room, None)));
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
    let room = home
        .get("room_id")
        .or_else(|| home.get("chat_id"))
        .and_then(yaml_id)
        .ok_or(ERR_HOME_ROOM)
        .and_then(|raw| {
            RoomId::parse_room_id(raw.trim())
                .map(|id| id.to_string())
                .map_err(|_| ERR_HOME_ROOM)
        })?;
    let thread = match home.get("thread_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.trim().is_empty() => None,
        Some(value) => Some(yaml_id(value).ok_or(ERR_HOME_EVENT).and_then(|raw| {
            EventId::parse(raw.trim())
                .map(|id| id.to_string())
                .map_err(|_| ERR_HOME_EVENT)
        })?),
    };
    Ok(Some(home_route(room, thread)))
}

/// Matrix homes are rooms; an event id only refines the route.
fn home_route(room: String, thread: Option<String>) -> Route {
    Route {
        chat: room,
        kind: Kind::Channel,
        thread,
        scope: None,
    }
}

/// Reply quoting: `extra.reply_to_mode`, then the alias, then
/// `MATRIX_REPLY_TO_MODE`, default first. YAML 1.1 reads a bare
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
    match secret(boot, "MATRIX_REPLY_TO_MODE") {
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

#[cfg(test)]
mod tests {
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use serde_json::Value;

    use super::*;
    use crate::cron_ticker::ProfileInfo;

    const TOKEN: &str = "syt_fake_access_token";
    const HOMESERVER: &str = "https://matrix.example.org";
    const USER: &str = "@bot:example.org";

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

    fn base_vars<'a>(extra: &'a [(&'a str, &'a str)]) -> Vec<(&'a str, &'a str)> {
        let mut vars = vec![
            ("MATRIX_ACCESS_TOKEN", TOKEN),
            ("MATRIX_HOMESERVER", HOMESERVER),
            ("MATRIX_USER_ID", USER),
        ];
        vars.extend(extra.iter().copied());
        vars
    }

    #[test]
    fn matrix_factory_rejects_mixed_encryption_setting() {
        // The same valid token, homeserver and user id build fine
        // without encryption, so the refusal below is the encryption
        // setting — not a credential problem.
        let plain = fixture("default", &base_vars(&[]), "");
        let binding = run(&plain).expect("factory ok").expect("matrix enabled");
        assert_eq!(binding.account, USER);
        assert!(binding.webhook.is_none(), "matrix polls; no webhook");

        // Every encryption opt-in is refused with the fixed error,
        // even though the token (and the rest) is valid.
        for mode in ["optional", "required", "Optional", "REQUIRED"] {
            let extra = [("MATRIX_E2EE_MODE", mode)];
            let vars = base_vars(&extra);
            assert_eq!(
                refused(&vars, ""),
                ERR_ENCRYPTION,
                "MATRIX_E2EE_MODE={mode:?}"
            );
            assert_eq!(
                refused(&vars, ""),
                "Matrix encryption is unavailable in this build"
            );
        }
        let extra = [("MATRIX_ENCRYPTION", "true")];
        let vars = base_vars(&extra);
        assert_eq!(refused(&vars, ""), ERR_ENCRYPTION);
        assert_eq!(
            refused(&vars, ""),
            "Matrix encryption is unavailable in this build"
        );

        // Mixed sources refuse too: YAML `e2ee_mode` alongside a valid
        // env token, and both layers at once.
        assert_eq!(
            refused(
                &base_vars(&[]),
                "platforms:\n  matrix:\n    extra:\n      e2ee_mode: optional\n",
            ),
            ERR_ENCRYPTION,
        );
        assert_eq!(
            refused(
                &base_vars(&[("MATRIX_E2EE_MODE", "required")]),
                "platforms:\n  matrix:\n    extra:\n      e2ee_mode: required\n",
            ),
            ERR_ENCRYPTION,
        );

        // `off` stays the default: explicit off plus legacy false
        // build fine.
        let off = fixture(
            "default",
            &base_vars(&[("MATRIX_E2EE_MODE", "off"), ("MATRIX_ENCRYPTION", "false")]),
            "",
        );
        run(&off).expect("factory ok").expect("matrix enabled");
    }

    #[test]
    fn matrix_factory_home_preserves_opaque_colon_ids() {
        // Room and event ids share the colon shape but live in
        // separate fields: neither is split, and neither leaks into
        // the other.
        let yaml = "platforms:\n  matrix:\n    home_channel:\n      chat_id: '!r:hs'\n      thread_id: '$t:hs'\n";
        let f = fixture("default", &base_vars(&[]), yaml);
        let binding = run(&f).expect("factory ok").expect("matrix enabled");
        let home = binding.home.expect("home configured");
        assert_eq!(home.chat, "!r:hs");
        assert_eq!(home.thread.as_deref(), Some("$t:hs"));

        // The environment room never borrows the YAML event: an env
        // room stands alone.
        let f = fixture(
            "default",
            &base_vars(&[("MATRIX_HOME_ROOM", "!env:example.org")]),
            yaml,
        );
        let binding = run(&f).expect("factory ok").expect("matrix enabled");
        let home = binding.home.expect("home configured");
        assert_eq!(home.chat, "!env:example.org");
        assert_eq!(home.thread, None);

        // A bare localpart is not a room id, and a room sigil is not
        // an event id: each field has its own error.
        assert_eq!(
            refused(&base_vars(&[("MATRIX_HOME_ROOM", "notaroom")]), "",),
            ERR_HOME_ROOM,
        );
        assert_eq!(
            refused(
                &base_vars(&[]),
                "platforms:\n  matrix:\n    home_channel:\n      chat_id: '!r:hs'\n      thread_id: '!r:hs'\n",
            ),
            ERR_HOME_EVENT,
        );
    }
}
