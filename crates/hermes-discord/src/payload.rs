//! Discord REST payload builders with Discord-side validation.
//!
//! Builders return `serde_json::Value` ready for `POST` bodies and
//! reject anything Discord would refuse with a 400/50035 *before* the
//! request is sent, so bad shapes surface as [`AdapterError`] values
//! instead of round-trips. Limits mirror the Discord API and the
//! Python adapter's guards (message 2000 chars, command names
//! truncated to 100 UTF-16 units upstream, 100-command cap handled at
//! registration time by the caller).

use hermes_gateway::AdapterError;
use serde_json::{Value, json};
use twilight_model::id::{Id, marker::MessageMarker};

/// Discord's hard per-message content limit, in characters.
pub const MAX_MESSAGE_LENGTH: usize = 2000;
/// Maximum application-command options / select options Discord accepts.
pub const MAX_OPTIONS: usize = 25;
/// Maximum components in one action row.
pub const MAX_COMPONENTS_PER_ROW: usize = 5;
/// Auto-archive durations (minutes) Discord accepts for threads.
pub const VALID_THREAD_AUTO_ARCHIVE_MINUTES: [u64; 4] = [60, 1440, 4320, 10080];

fn malformed(detail: impl Into<String>) -> AdapterError {
    AdapterError::Malformed {
        platform: "discord".to_owned(),
        detail: detail.into(),
    }
}

/// Most decimal digits a 64-bit Discord snowflake can have.
const MAX_SNOWFLAKE_DIGITS: usize = 20;

/// Validate a Discord snowflake id string, returning its numeric form.
///
/// Accepts 1..=20 ASCII digits naming a nonzero `u64` and nothing
/// else: no sign, whitespace, or Unicode digits. The check runs before
/// twilight's typed `Id` is built because `Id::new` panics on zero.
/// The error names only `field`; the refused value is untrusted input
/// and is never echoed.
pub fn parse_snowflake(raw: &str, field: &str) -> Result<u64, AdapterError> {
    let invalid = || malformed(format!("{field} is not a valid Discord snowflake"));
    if raw.is_empty()
        || raw.len() > MAX_SNOWFLAKE_DIGITS
        || !raw.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(invalid());
    }
    let parsed: u64 = raw.parse().map_err(|_| invalid())?;
    let typed: Id<MessageMarker> = Id::new_checked(parsed).ok_or_else(invalid)?;
    Ok(typed.get())
}

/// Split `text` into chunks of at most `max_chars` characters each,
/// breaking only on character boundaries so multi-byte text is never
/// torn. Empty input yields no chunks.
pub fn split_message_text(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;
    for ch in text.chars() {
        if current_len >= max_chars {
            chunks.push(std::mem::take(&mut current));
            current_len = 0;
        }
        current.push(ch);
        current_len += 1;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Build a `POST /channels/{id}/messages` body.
///
/// `reply_to` attaches a `message_reference` (the Python adapter's
/// default first-chunk reply mode). Allowed mentions follow the
/// Python defaults: no `@everyone`, no role mentions, user mentions
/// allowed, and the replied-to user is pinged.
pub fn create_message_payload(text: &str, reply_to: Option<&str>) -> Result<Value, AdapterError> {
    if text.is_empty() {
        return Err(malformed("message text must not be empty"));
    }
    if text.chars().count() > MAX_MESSAGE_LENGTH {
        return Err(malformed(format!(
            "message text exceeds {MAX_MESSAGE_LENGTH} characters; split it first"
        )));
    }
    let mut body = json!({
        "content": text,
        "allowed_mentions": {
            "parse": ["users"],
            "replied_user": true,
        },
    });
    if let Some(reply_id) = reply_to {
        let reply_id = parse_snowflake(reply_id, "reply_to")?;
        body["message_reference"] = json!({ "message_id": reply_id.to_string() });
    }
    Ok(body)
}

/// Build a `POST /channels/{id}/threads` (thread-from-message) body.
/// `auto_archive_minutes` must be one of Discord's accepted values.
pub fn create_thread_payload(name: &str, auto_archive_minutes: u64) -> Result<Value, AdapterError> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 100 {
        return Err(malformed("thread name must be 1..=100 characters"));
    }
    if !VALID_THREAD_AUTO_ARCHIVE_MINUTES.contains(&auto_archive_minutes) {
        return Err(malformed(format!(
            "auto_archive_minutes must be one of {VALID_THREAD_AUTO_ARCHIVE_MINUTES:?}, got {auto_archive_minutes}"
        )));
    }
    Ok(json!({
        "name": name,
        "auto_archive_duration": auto_archive_minutes,
    }))
}

/// One slash-command option in a registration payload.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandOptionSpec {
    /// Option name (lowercase, 1..=32 chars).
    pub name: String,
    /// Option description (1..=100 chars).
    pub description: String,
    /// Discord option type numeric code (e.g. 3 = string, 4 = integer).
    pub option_type: u8,
    /// Whether the option is required.
    pub required: bool,
}

/// One slash-command registration spec (Discord type 1 = CHAT_INPUT).
#[derive(Debug, Clone, PartialEq)]
pub struct SlashCommandSpec {
    /// Command name (`^[a-z0-9_-]{1,32}$`).
    pub name: String,
    /// Command description (1..=100 chars).
    pub description: String,
    /// Options, at most 25.
    pub options: Vec<CommandOptionSpec>,
}

fn valid_command_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
}

/// Build an application-command registration body, validating the
/// name/description/option constraints Discord enforces (a violation
/// costs the whole bulk sync with error 50035 upstream).
pub fn application_command_payload(spec: &SlashCommandSpec) -> Result<Value, AdapterError> {
    if !valid_command_name(&spec.name) {
        return Err(malformed(format!(
            "invalid slash command name {:?} (need 1..=32 of [a-z0-9_-])",
            spec.name
        )));
    }
    let desc_len = spec.description.chars().count();
    if desc_len == 0 || desc_len > 100 {
        return Err(malformed(format!(
            "slash command description must be 1..=100 chars, got {desc_len}"
        )));
    }
    if spec.options.len() > MAX_OPTIONS {
        return Err(malformed(format!(
            "slash command has {} options, max {MAX_OPTIONS}",
            spec.options.len()
        )));
    }
    let mut options = Vec::with_capacity(spec.options.len());
    for opt in &spec.options {
        if !valid_command_name(&opt.name) {
            return Err(malformed(format!("invalid option name {:?}", opt.name)));
        }
        let opt_desc = opt.description.chars().count();
        if opt_desc == 0 || opt_desc > 100 {
            return Err(malformed(format!(
                "option {:?} description must be 1..=100 chars",
                opt.name
            )));
        }
        if opt.option_type == 0 {
            return Err(malformed(format!(
                "option {:?} type must be non-zero",
                opt.name
            )));
        }
        options.push(json!({
            "name": opt.name,
            "description": opt.description,
            "type": opt.option_type,
            "required": opt.required,
        }));
    }
    Ok(json!({
        "name": spec.name,
        "description": spec.description,
        "type": 1,
        "options": options,
    }))
}

/// Button style codes Discord defines for action-row buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonStyle {
    /// Primary (blurple). Wire value 1.
    Primary = 1,
    /// Secondary (grey). Wire value 2.
    Secondary = 2,
    /// Success (green). Wire value 3.
    Success = 3,
    /// Danger (red). Wire value 4.
    Danger = 4,
    /// Link button (`url` instead of `custom_id`). Wire value 5.
    Link = 5,
}

/// One button component spec.
#[derive(Debug, Clone, PartialEq)]
pub struct ButtonSpec {
    /// Persistent id for non-link buttons (1..=100 chars).
    pub custom_id: Option<String>,
    /// Link target for link buttons.
    pub url: Option<String>,
    /// Visible label (1..=80 chars unless emoji-only).
    pub label: Option<String>,
    /// Style.
    pub style: ButtonStyle,
    /// Disabled state.
    pub disabled: bool,
}

/// Build a button component (type 2) payload, validating the
/// custom_id/url exclusivity and length limits.
pub fn button_payload(spec: &ButtonSpec) -> Result<Value, AdapterError> {
    if let Some(label) = &spec.label
        && (label.is_empty() || label.chars().count() > 80)
    {
        return Err(malformed("button label must be 1..=80 characters"));
    }
    let mut body = json!({ "type": 2, "style": spec.style as u8 });
    if spec.style == ButtonStyle::Link {
        let url = spec
            .url
            .as_deref()
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| malformed("link button requires a url"))?;
        if spec.custom_id.is_some() {
            return Err(malformed("link button must not set custom_id"));
        }
        body["url"] = Value::String(url.to_owned());
    } else {
        let custom_id = spec
            .custom_id
            .as_deref()
            .filter(|c| !c.trim().is_empty())
            .ok_or_else(|| malformed("non-link button requires a custom_id"))?;
        if custom_id.chars().count() > 100 {
            return Err(malformed("button custom_id must be <= 100 characters"));
        }
        body["custom_id"] = Value::String(custom_id.to_owned());
    }
    if let Some(label) = &spec.label {
        body["label"] = Value::String(label.clone());
    }
    if spec.disabled {
        body["disabled"] = Value::Bool(true);
    }
    Ok(body)
}

/// One select-menu option spec.
#[derive(Debug, Clone, PartialEq)]
pub struct SelectOptionSpec {
    /// Visible label (1..=100 chars).
    pub label: String,
    /// Submitted value (1..=100 chars).
    pub value: String,
    /// Optional description (<=100 chars).
    pub description: Option<String>,
    /// Whether pre-selected.
    pub default: bool,
}

/// Build a string select menu component (type 3) payload.
pub fn select_payload(
    custom_id: &str,
    placeholder: Option<&str>,
    options: &[SelectOptionSpec],
) -> Result<Value, AdapterError> {
    if custom_id.trim().is_empty() || custom_id.chars().count() > 100 {
        return Err(malformed("select custom_id must be 1..=100 characters"));
    }
    if options.is_empty() || options.len() > MAX_OPTIONS {
        return Err(malformed(format!(
            "select needs 1..={MAX_OPTIONS} options, got {}",
            options.len()
        )));
    }
    let mut opts = Vec::with_capacity(options.len());
    for opt in options {
        if opt.label.is_empty() || opt.label.chars().count() > 100 {
            return Err(malformed("select option label must be 1..=100 characters"));
        }
        if opt.value.is_empty() || opt.value.chars().count() > 100 {
            return Err(malformed("select option value must be 1..=100 characters"));
        }
        let mut entry = json!({
            "label": opt.label,
            "value": opt.value,
            "default": opt.default,
        });
        if let Some(desc) = &opt.description {
            if desc.chars().count() > 100 {
                return Err(malformed(
                    "select option description must be <= 100 characters",
                ));
            }
            entry["description"] = Value::String(desc.clone());
        }
        opts.push(entry);
    }
    let mut body = json!({
        "type": 3,
        "custom_id": custom_id,
        "options": opts,
    });
    if let Some(ph) = placeholder {
        if ph.chars().count() > 150 {
            return Err(malformed("select placeholder must be <= 150 characters"));
        }
        body["placeholder"] = Value::String(ph.to_owned());
    }
    Ok(body)
}

/// Wrap up to five components in an action row (type 1).
pub fn action_row_payload(components: Vec<Value>) -> Result<Value, AdapterError> {
    if components.is_empty() || components.len() > MAX_COMPONENTS_PER_ROW {
        return Err(malformed(format!(
            "action row needs 1..={MAX_COMPONENTS_PER_ROW} components, got {}",
            components.len()
        )));
    }
    Ok(json!({ "type": 1, "components": components }))
}

/// Strip self-mention tokens (`<@id>` / `<@!id>`) for `bot_user_id`
/// from message text, mirroring the Python adapter's mention rewrite
/// before dispatch. Other users' mentions are untouched.
pub fn strip_self_mentions(text: &str, bot_user_id: &str) -> String {
    if bot_user_id.trim().is_empty() {
        return text.to_owned();
    }
    let plain = format!("<@{bot_user_id}>");
    let nick = format!("<@!{bot_user_id}>");
    text.replace(&plain, "").replace(&nick, "")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_respects_char_limit_and_boundaries() {
        assert!(split_message_text("", 2000).is_empty());
        assert_eq!(split_message_text("abc", 2000), vec!["abc"]);
        let chunks = split_message_text("abcdef", 2);
        assert_eq!(chunks, vec!["ab", "cd", "ef"]);
        // Multi-byte chars are never torn.
        let chunks = split_message_text("éééé", 2);
        assert_eq!(chunks, vec!["éé".to_owned(), "éé".to_owned()]);
        let long = "x".repeat(4500);
        let chunks = split_message_text(&long, MAX_MESSAGE_LENGTH);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[2].chars().count(), 500);
    }

    #[test]
    fn message_payload_shapes() {
        let body = create_message_payload("hello", None).expect("ok");
        assert_eq!(body["content"], "hello");
        assert!(body.get("message_reference").is_none());
        let body = create_message_payload("hi", Some("12345")).expect("ok");
        assert_eq!(body["message_reference"]["message_id"], "12345");
        assert_eq!(body["allowed_mentions"]["replied_user"], true);
    }

    #[test]
    fn message_payload_rejects_bad_input() {
        assert!(create_message_payload("", None).is_err());
        let too_long = "x".repeat(MAX_MESSAGE_LENGTH + 1);
        assert!(create_message_payload(&too_long, None).is_err());
        assert!(create_message_payload("hi", Some("not-a-number")).is_err());
        assert!(create_message_payload("hi", Some("-5")).is_err());
    }

    #[test]
    fn thread_payload_validates_archive_durations() {
        let body = create_thread_payload("topic", 1440).expect("ok");
        assert_eq!(body["name"], "topic");
        assert_eq!(body["auto_archive_duration"], 1440);
        assert!(create_thread_payload("topic", 61).is_err());
        assert!(create_thread_payload("", 60).is_err());
        assert!(create_thread_payload(&"n".repeat(101), 60).is_err());
    }

    #[test]
    fn slash_payload_validates_names_and_descriptions() {
        let spec = SlashCommandSpec {
            name: "status".to_owned(),
            description: "Show status".to_owned(),
            options: vec![CommandOptionSpec {
                name: "verbose".to_owned(),
                description: "Verbose output".to_owned(),
                option_type: 5,
                required: false,
            }],
        };
        let body = application_command_payload(&spec).expect("ok");
        assert_eq!(body["type"], 1);
        assert_eq!(body["options"][0]["name"], "verbose");

        let bad_name = SlashCommandSpec {
            name: "Status".to_owned(),
            ..spec.clone()
        };
        assert!(application_command_payload(&bad_name).is_err());
        let bad_desc = SlashCommandSpec {
            name: "ok".to_owned(),
            description: String::new(),
            options: vec![],
        };
        assert!(application_command_payload(&bad_desc).is_err());
        let too_long_desc = SlashCommandSpec {
            name: "ok".to_owned(),
            description: "d".repeat(101),
            options: vec![],
        };
        assert!(application_command_payload(&too_long_desc).is_err());
    }

    #[test]
    fn button_and_select_payloads_validate() {
        let button = button_payload(&ButtonSpec {
            custom_id: Some("approve:1".to_owned()),
            url: None,
            label: Some("Approve".to_owned()),
            style: ButtonStyle::Primary,
            disabled: false,
        })
        .expect("ok");
        assert_eq!(button["type"], 2);
        assert_eq!(button["style"], 1);
        assert_eq!(button["custom_id"], "approve:1");

        // Link button without url, and primary without custom_id, both fail.
        assert!(
            button_payload(&ButtonSpec {
                custom_id: None,
                url: None,
                label: Some("x".to_owned()),
                style: ButtonStyle::Link,
                disabled: false,
            })
            .is_err()
        );
        assert!(
            button_payload(&ButtonSpec {
                custom_id: None,
                url: None,
                label: Some("x".to_owned()),
                style: ButtonStyle::Success,
                disabled: false,
            })
            .is_err()
        );

        let select = select_payload(
            "model",
            Some("Pick a model"),
            &[SelectOptionSpec {
                label: "Model A".to_owned(),
                value: "a".to_owned(),
                description: None,
                default: true,
            }],
        )
        .expect("ok");
        assert_eq!(select["type"], 3);
        assert_eq!(select["options"][0]["value"], "a");

        assert!(select_payload("x", None, &[]).is_err());
        let many: Vec<SelectOptionSpec> = (0..26)
            .map(|i| SelectOptionSpec {
                label: format!("L{i}"),
                value: format!("v{i}"),
                description: None,
                default: false,
            })
            .collect();
        assert!(select_payload("x", None, &many).is_err());
    }

    #[test]
    fn action_row_bounds() {
        let row = action_row_payload(vec![json!({"type": 2})]).expect("ok");
        assert_eq!(row["type"], 1);
        assert!(action_row_payload(vec![]).is_err());
        assert!(action_row_payload(vec![json!({}); 6]).is_err());
    }

    #[test]
    fn strip_self_mentions_only_strips_self() {
        assert_eq!(strip_self_mentions("<@42> hi <@43>", "42"), " hi <@43>");
        assert_eq!(strip_self_mentions("<@!42> hi", "42"), " hi");
        assert_eq!(strip_self_mentions("plain", ""), "plain");
    }

    #[test]
    fn snowflake_parsing_rejects_non_numeric() {
        assert_eq!(parse_snowflake("123", "id").expect("ok"), 123);
        assert!(parse_snowflake("12a", "id").is_err());
        assert!(parse_snowflake("", "id").is_err());
    }
}
