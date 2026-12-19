//! Typed per-profile option readers shared by the Discord, Slack and
//! Matrix factories (plan 02, task G0).
//!
//! [`Options`] resolves one platform's settings from its [`Boot`]:
//! `platforms.<name>.enabled` and `platforms.<name>.extra`, with the
//! top-level `<name>` mapping as the Python YAML alias for `extra`.
//! Secrets and scoped environment come only from the profile's
//! [`ProfileSecrets`](hermes_agent::turn_factory::ProfileSecrets) —
//! never the live process environment — so a named profile cannot pick
//! up the default bot's credentials. Explicit `false` always wins: no
//! credential or alias value can re-enable a disabled platform.
//!
//! Precedence for non-secret settings is `extra`, then the top-level
//! alias, then the scoped environment, then the default. Native YAML
//! types are accepted (booleans, `0`/`1`, digit strings, lists, comma
//! separated text); anything else is [`ERR_SETTING`], never a silent
//! default. Telegram keeps its own module-private readers with
//! environment-over-YAML precedence; this helper does not change them
//! (see the G0 if-clause audit in the final report).

use std::collections::HashSet;

use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use serde_json::Value;

use super::Boot;

/// A platform setting is present but not a recognised typed value.
pub const ERR_SETTING: &str = "invalid platform setting";
/// A non-`none` bot-admission mode was requested; no vetted bot
/// identity path exists yet, so bots stay denied.
pub const ERR_BOT_SENDERS: &str = "bot senders are unsupported";

/// One platform's typed view over its [`Boot`].
pub struct Options<'a> {
    boot: &'a Boot<'a>,
    name: &'static str,
}

impl<'a> Options<'a> {
    /// Resolve `name` (a factory key such as `"discord"`) for `boot`.
    pub fn new(boot: &'a Boot<'a>, name: &'static str) -> Self {
        Self { boot, name }
    }

    /// The explicit enablement: `false` in any of the three spots
    /// disables and nothing else is read; otherwise `true` anywhere
    /// enables. Absent everywhere resolves to `None` and leaves the
    /// decision to the factory's credential gate (no credential means
    /// disabled, partial credentials mean misconfigured).
    pub fn enabled(&self) -> Result<Option<bool>, &'static str> {
        let mut saw_true = false;
        for spot in [
            self.platform_value("enabled")?,
            self.extra_value("enabled")?,
            self.alias_value("enabled")?,
        ]
        .into_iter()
        .flatten()
        {
            match yaml_flag(&spot)? {
                Some(false) => return Ok(Some(false)),
                Some(true) => saw_true = true,
                None => {}
            }
        }
        Ok(saw_true.then_some(true))
    }

    /// A text setting: `extra`, then the top-level alias, then the
    /// scoped environment; unset everywhere is `None`. Native numbers
    /// and booleans stringify; blank counts as unset.
    pub fn text(&self, key: &str, env: &str) -> Result<Option<String>, &'static str> {
        if let Some(found) = self.yaml_setting(key)? {
            return yaml_text(&found);
        }
        Ok(env_text(self.boot, env))
    }

    /// A boolean setting with the same precedence; unset is `default`.
    pub fn flag(&self, key: &str, env: &str, default: bool) -> Result<bool, &'static str> {
        if let Some(found) = self.yaml_setting(key)? {
            if let Some(on) = yaml_flag(&found)? {
                return Ok(on);
            }
        }
        if let Some(raw) = env_raw(self.boot, env) {
            return parse_flag(&raw).ok_or(ERR_SETTING);
        }
        Ok(default)
    }

    /// An id list: a YAML list or comma/whitespace-separated text, with
    /// the same precedence; unset is empty. Entries are trimmed and
    /// deduplicated, first-seen order kept.
    pub fn list(&self, key: &str, env: &str) -> Result<Vec<String>, &'static str> {
        if let Some(found) = self.yaml_setting(key)? {
            if !is_null(&found) {
                return yaml_list(&found);
            }
        }
        Ok(env_raw(self.boot, env)
            .map(|raw| split_list(&raw))
            .unwrap_or_default())
    }

    /// A non-negative integer setting with the same precedence; unset
    /// is `default`.
    pub fn number(&self, key: &str, env: &str, default: u64) -> Result<u64, &'static str> {
        if let Some(found) = self.yaml_setting(key)? {
            if !is_null(&found) {
                return yaml_number(&found);
            }
        }
        if let Some(raw) = env_raw(self.boot, env) {
            return raw.parse::<u64>().map_err(|_| ERR_SETTING);
        }
        Ok(default)
    }

    /// Actor admission from `allowed_users` and `allow_all_users`.
    /// Provider channel filters never become chat grants, so
    /// `allowed_chats` stays empty: a listed channel admits no user by
    /// itself. Bot senders are denied by default; any non-`none`
    /// `allow_bots` mode is [`ERR_BOT_SENDERS`]. Discord user ids must
    /// be numeric snowflakes; other platforms accept opaque non-blank
    /// ids. A non-empty `allowed_roles`, or a user entry that is not a
    /// valid id, is [`ERR_SETTING`] rather than a silent grant.
    pub fn admission(&self) -> Result<PlatformAdmission, &'static str> {
        let prefix = self.name.to_ascii_uppercase();
        let users_env = format!("{prefix}_ALLOWED_USERS");
        let allow_all_env = format!("{prefix}_ALLOW_ALL_USERS");
        let bots_env = format!("{prefix}_ALLOW_BOTS");

        let mut allowed_users = HashSet::new();
        for raw in self.list("allowed_users", &users_env)? {
            let id = valid_user_id(self.name, &raw).ok_or(ERR_SETTING)?;
            allowed_users.insert(id);
        }
        if roles_present(&self.yaml_setting("allowed_roles")?)? {
            return Err(ERR_SETTING);
        }
        let allow_all_users = self.flag("allow_all_users", &allow_all_env, false)?;
        self.check_bots(&bots_env)?;

        Ok(PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        })
    }

    /// `platforms.<name>` as a mapping; absent or null is `None`.
    fn section(&self) -> Result<Option<&serde_json::Map<String, Value>>, &'static str> {
        match self.boot.config.get("platforms") {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(map)) => match map.get(self.name) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Object(section)) => Ok(Some(section)),
                Some(_) => Err(ERR_SETTING),
            },
            Some(_) => Err(ERR_SETTING),
        }
    }

    /// `platforms.<name>.extra` as a mapping; absent or null is `None`.
    fn extra(&self) -> Result<Option<&serde_json::Map<String, Value>>, &'static str> {
        match self.section()?.and_then(|s| s.get("extra")) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(extra)) => Ok(Some(extra)),
            Some(_) => Err(ERR_SETTING),
        }
    }

    /// The top-level `<name>` Python YAML alias as a mapping; absent or
    /// null is `None`.
    fn alias(&self) -> Result<Option<&serde_json::Map<String, Value>>, &'static str> {
        match self.boot.config.get(self.name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(alias)) => Ok(Some(alias)),
            Some(_) => Err(ERR_SETTING),
        }
    }

    /// One key of `platforms.<name>` (e.g. `enabled`); null counts as
    /// absent so the chain below keeps resolving.
    fn platform_value(&self, key: &str) -> Result<Option<Value>, &'static str> {
        Ok(self
            .section()?
            .and_then(|s| s.get(key))
            .filter(|v| !is_null(v))
            .cloned())
    }

    /// One key of `platforms.<name>.extra`; null counts as absent.
    fn extra_value(&self, key: &str) -> Result<Option<Value>, &'static str> {
        Ok(self
            .extra()?
            .and_then(|e| e.get(key))
            .filter(|v| !is_null(v))
            .cloned())
    }

    /// One key of the top-level `<name>` alias; null counts as absent.
    fn alias_value(&self, key: &str) -> Result<Option<Value>, &'static str> {
        Ok(self
            .alias()?
            .and_then(|a| a.get(key))
            .filter(|v| !is_null(v))
            .cloned())
    }

    /// One setting across `extra` then the alias; null counts as
    /// absent at each layer.
    fn yaml_setting(&self, key: &str) -> Result<Option<Value>, &'static str> {
        if let Some(found) = self.extra_value(key)? {
            return Ok(Some(found));
        }
        self.alias_value(key)
    }

    /// The `allow_bots` gate: absent, null, `false` or `none` (either
    /// layer) is denied-by-default; anything else is [`ERR_BOT_SENDERS`].
    fn check_bots(&self, env: &str) -> Result<(), &'static str> {
        if let Some(found) = self.yaml_setting("allow_bots")? {
            return match &found {
                Value::Null => Ok(()),
                Value::Bool(false) => Ok(()),
                Value::String(raw) if is_none_word(raw) => Ok(()),
                _ => Err(ERR_BOT_SENDERS),
            };
        }
        match env_raw(self.boot, env) {
            None => Ok(()),
            Some(raw) if is_none_word(&raw) || parse_flag(&raw) == Some(false) => Ok(()),
            Some(_) => Err(ERR_BOT_SENDERS),
        }
    }
}

/// Python's truthy/falsy spellings (mirrors the Telegram factory's
/// reader); anything else is unrecognised.
fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// A YAML flag: native booleans, `0`/`1`, and the same spellings as
/// text; null is absent, anything else is [`ERR_SETTING`].
fn yaml_flag(value: &Value) -> Result<Option<bool>, &'static str> {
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

/// A YAML scalar as text: strings trim (blank counts as unset further
/// up), numbers and booleans stringify; collections are [`ERR_SETTING`].
fn yaml_text(value: &Value) -> Result<Option<String>, &'static str> {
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

/// A YAML list setting: an array of scalars, or comma/whitespace
/// separated text; anything else is [`ERR_SETTING`].
fn yaml_list(value: &Value) -> Result<Vec<String>, &'static str> {
    let raw: Vec<String> = match value {
        Value::String(text) => split_list(text),
        Value::Array(items) => items
            .iter()
            .map(yaml_scalar)
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect(),
        _ => return Err(ERR_SETTING),
    };
    Ok(dedup(raw))
}

/// A YAML integer setting: native non-negative integers, or digit
/// text; anything else (negatives, floats, booleans, collections) is
/// [`ERR_SETTING`].
fn yaml_number(value: &Value) -> Result<u64, &'static str> {
    match value {
        Value::Number(n) => n.as_u64().ok_or(ERR_SETTING),
        Value::String(raw) => raw.trim().parse::<u64>().map_err(|_| ERR_SETTING),
        _ => Err(ERR_SETTING),
    }
}

/// A scoped environment value: trimmed, blank counts as unset.
fn env_raw<'b>(boot: &'b Boot<'b>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
}

/// [`env_raw`] as an owned setting value.
fn env_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    env_raw(boot, env)
}

/// Split comma/whitespace-separated text (the [`parse_allowlist`]
/// shape), trimming and deduplicating with first-seen order kept.
fn split_list(raw: &str) -> Vec<String> {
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

/// Whether a `Value` is JSON null.
fn is_null(value: &Value) -> bool {
    matches!(value, Value::Null)
}

/// Whether a word selects the deny-by-default bot mode.
fn is_none_word(raw: &str) -> bool {
    raw.trim().eq_ignore_ascii_case("none")
}

/// Whether `allowed_roles` carries any grant: a non-empty string or a
/// non-empty collection. Absent, null, blank text and empty
/// collections carry none.
fn roles_present(value: &Option<Value>) -> Result<bool, &'static str> {
    match value {
        None | Some(Value::Null) => Ok(false),
        Some(Value::String(raw)) => Ok(!raw.trim().is_empty()),
        Some(Value::Array(items)) => Ok(!items.is_empty()),
        Some(Value::Object(map)) => Ok(!map.is_empty()),
        Some(_) => Err(ERR_SETTING),
    }
}

/// Whether `raw` is a valid actor id for `platform`: Discord admits
/// numeric snowflakes only (canonical, so `007` reads as `7`); other
/// platforms accept any opaque non-blank id without whitespace.
fn valid_user_id(platform: &str, raw: &str) -> Option<String> {
    if platform == "discord" {
        raw.parse::<u64>()
            .ok()
            .filter(|n| *n > 0)
            .map(|n| n.to_string())
    } else {
        (!raw.is_empty() && !raw.chars().any(char::is_whitespace)).then(|| raw.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::admission::{AdmissionConfig, AdmissionDecision, DenyReason, admit};
    use serde_json::json;

    use super::*;
    use crate::cron_ticker::ProfileInfo;

    fn profile_info(home: &std::path::Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    #[test]
    fn platform_options_precedence_and_false() {
        let root = tempfile::tempdir().expect("root");
        let info = profile_info(root.path());
        // extra.enabled=false must beat alias.enabled=true; the
        // require_mention flag covers extra beating alias and env.
        let config = json!({
            "platforms": {
                "discord": {
                    "enabled": false,
                    "extra": { "require_mention": false },
                },
            },
            "discord": { "enabled": true, "require_mention": true },
        });
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_REQUIRE_MENTION", "true")]),
            root.path(),
            None,
        );
        let boot = Boot {
            profile: &info,
            config: &config,
            secrets: &secrets,
        };
        let opts = Options::new(&boot, "discord");
        assert_eq!(opts.enabled(), Ok(Some(false)));
        assert_eq!(
            opts.flag("require_mention", "DISCORD_REQUIRE_MENTION", true),
            Ok(false),
            "extra false beats alias true beats env true",
        );
        // Without the extra layer the alias beats the environment.
        let config = json!({
            "platforms": {"discord": {}},
            "discord": {"require_mention": true},
        });
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_REQUIRE_MENTION", "false")]),
            root.path(),
            None,
        );
        let boot = Boot {
            profile: &info,
            config: &config,
            secrets: &secrets,
        };
        assert_eq!(
            Options::new(&boot, "discord").flag(
                "require_mention",
                "DISCORD_REQUIRE_MENTION",
                false
            ),
            Ok(true),
            "alias beats env",
        );
    }

    #[test]
    fn channel_allowlist_does_not_grant_actor() {
        let root = tempfile::tempdir().expect("root");
        let info = profile_info(root.path());
        let config = json!({"platforms": {"discord": {}}});
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_ALLOWED_CHANNELS", "111, 222")]),
            root.path(),
            None,
        );
        let boot = Boot {
            profile: &info,
            config: &config,
            secrets: &secrets,
        };
        let admission = Options::new(&boot, "discord")
            .admission()
            .expect("admission");
        assert!(
            admission.allowed_users.is_empty() && !admission.allow_all_users,
            "no actor grant without users"
        );
        assert!(
            admission.allowed_chats.is_empty(),
            "channel filters are not actor grants"
        );
        let policy = AdmissionConfig::default().with_platform("discord", admission);
        assert_eq!(
            admit(&policy, "discord", "999", "111"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted),
            "a listed channel admits no user by itself"
        );
    }
}
