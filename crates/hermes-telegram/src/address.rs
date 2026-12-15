//! Leading bot trigger parsing for Telegram text and captions.
//!
//! Telegram entity `offset` and `length` fields count UTF-16 code
//! units, so spans are mapped through a UTF-16 index before slicing.
//! Only a leading trigger is stripped: our `@username` mention at the
//! head of the text, or the `@username` suffix of a leading
//! `/command`. Mentions elsewhere in the text are content, not
//! triggers.

use serde_json::Value;

/// Separator run allowed after a leading `@username` or command suffix.
const TRIGGER_SEPARATORS: &[char] = &[' ', '\t', '\n', '\r', ',', ':', ';', '-'];

/// Normalise a configured username: trim whitespace and one leading `@`.
pub fn normalize_username(username: &str) -> String {
    let trimmed = username.trim();
    trimmed.strip_prefix('@').unwrap_or(trimmed).to_owned()
}

fn is_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn is_separator(c: char) -> bool {
    TRIGGER_SEPARATORS.contains(&c)
}

/// Byte index just past the whitespace at `start`, or `start` itself
/// when the text there is not whitespace.
fn skip_whitespace(text: &str, start: usize) -> usize {
    let mut idx = start;
    for (offset, c) in text[start..].char_indices() {
        if !matches!(c, ' ' | '\t' | '\n' | '\r') {
            break;
        }
        idx = start + offset + c.len_utf8();
    }
    idx
}

/// Try to read `@username` (case-insensitive) at `idx`. Returns the
/// byte index just past the username token when it matches and the
/// next character is not a word character.
fn match_mention_at(text: &str, idx: usize, username: &str) -> Option<usize> {
    if username.is_empty() {
        return None;
    }
    let rest = text.get(idx..)?;
    let after_at = rest.strip_prefix('@')?;
    let head = after_at.get(..username.len())?;
    if !head.eq_ignore_ascii_case(username) {
        return None;
    }
    let end = idx + 1 + username.len();
    if text[end..].chars().next().is_some_and(is_word_char) {
        return None;
    }
    Some(end)
}

/// Skip a leading run of our own `@username` mentions and their
/// separators. Returns 0 when the text does not start with our
/// mention, so untouched text keeps its original leading whitespace.
fn skip_leading_own_mentions(text: &str, username: &str) -> usize {
    if username.is_empty() {
        return 0;
    }
    let mut idx = skip_whitespace(text, 0);
    let mut stripped_any = false;
    while let Some(end) = match_mention_at(text, idx, username) {
        stripped_any = true;
        idx = end;
        while let Some(c) = text[idx..].chars().next() {
            if !is_separator(c) {
                break;
            }
            idx += c.len_utf8();
        }
    }
    if stripped_any { idx } else { 0 }
}

/// One leading `/command` token and its optional `@target` suffix.
struct LeadingCommand {
    /// Byte index just past the whole token, suffix included.
    end: usize,
    /// Byte index of the `@` in the suffix, when present.
    suffix_start: Option<usize>,
    /// Suffix target username without the `@`.
    target: Option<String>,
}

/// Parse a `/command[@target]` token starting exactly at `start`.
/// The character after the token must be end of text, whitespace, or
/// one of `,:;-`.
fn parse_leading_command_at(text: &str, start: usize) -> Option<LeadingCommand> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&b'/') {
        return None;
    }
    let mut idx = start + 1;
    let name_start = idx;
    while idx < bytes.len()
        && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_' || bytes[idx] == b'-')
    {
        idx += 1;
    }
    if idx == name_start {
        return None;
    }
    let mut suffix_start = None;
    let mut target = None;
    if bytes.get(idx) == Some(&b'@') {
        let target_start = idx + 1;
        let mut end = target_start;
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
            end += 1;
        }
        if end == target_start {
            return None;
        }
        suffix_start = Some(idx);
        target = Some(text[target_start..end].to_owned());
        idx = end;
    }
    match text[idx..].chars().next() {
        None => {}
        Some(c) if is_separator(c) => {}
        Some(_) => return None,
    }
    Some(LeadingCommand {
        end: idx,
        suffix_start,
        target,
    })
}

/// Target username of a leading command addressed at another bot, if
/// any. A leading command may follow our own mention run. The target
/// is returned lowercased; our own target and bare commands give
/// `None`.
pub fn foreign_command_target(text: &str, username: &str) -> Option<String> {
    let ours = normalize_username(username);
    let start = skip_leading_own_mentions(text, &ours);
    let command = parse_leading_command_at(text, start)?;
    let target = command.target?;
    if !ours.is_empty() && target.eq_ignore_ascii_case(&ours) {
        return None;
    }
    Some(target.to_ascii_lowercase())
}

/// Whether a leading `/command@username` token addresses this bot.
pub fn command_addresses_bot(text: &str, username: &str) -> bool {
    let ours = normalize_username(username);
    if ours.is_empty() {
        return false;
    }
    let start = skip_leading_own_mentions(text, &ours);
    match parse_leading_command_at(text, start).and_then(|c| c.target) {
        Some(target) => target.eq_ignore_ascii_case(&ours),
        None => false,
    }
}

/// Strip only our leading trigger: a leading `@username` mention run,
/// and the `@username` suffix of a leading command. Everything else,
/// including command arguments, is kept verbatim. A command suffix
/// addressed at another bot leaves the text unchanged (callers drop
/// such events via [`foreign_command_target`]).
pub fn clean_bot_trigger_text(text: &str, username: &str) -> String {
    let ours = normalize_username(username);
    if ours.is_empty() {
        return text.to_owned();
    }
    let start = skip_leading_own_mentions(text, &ours);
    let Some(command) = parse_leading_command_at(text, start) else {
        return text[start..].to_owned();
    };
    let Some(suffix_start) = command.suffix_start else {
        return text[start..].to_owned();
    };
    let Some(target) = &command.target else {
        return text[start..].to_owned();
    };
    if !target.eq_ignore_ascii_case(&ours) {
        return text.to_owned();
    }
    let head = &text[start..suffix_start];
    let rest = text[command.end..].trim_start_matches(is_separator);
    if rest.is_empty() {
        head.to_owned()
    } else {
        format!("{head} {rest}")
    }
}

/// Map a UTF-16 code-unit offset to a byte index in `text`. Offsets
/// that fall inside a surrogate pair or past the end give `None`.
fn utf16_byte_index(text: &str, utf16_offset: usize) -> Option<usize> {
    let total: usize = text.chars().map(char::len_utf16).sum();
    if utf16_offset > total {
        return None;
    }
    let mut unit = 0usize;
    for (byte_idx, c) in text.char_indices() {
        if unit == utf16_offset {
            return Some(byte_idx);
        }
        unit += c.len_utf16();
        if unit > utf16_offset {
            return None;
        }
    }
    if utf16_offset == total {
        Some(text.len())
    } else {
        None
    }
}

fn entity_usize(entity: &Value, key: &str) -> Option<usize> {
    let n = entity.get(key)?.as_i64()?;
    usize::try_from(n).ok()
}

fn entity_id_string(entity: &Value) -> Option<String> {
    match entity.get("user")?.get("id")? {
        Value::Number(n) => n.as_i64().map(|v| v.to_string()),
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Text span of one Telegram entity, slicing UTF-16 offsets. Entities
/// with unusable offsets give `None` and are skipped by callers.
pub fn entity_span(text: &str, entity: &Value) -> Option<String> {
    let offset = entity_usize(entity, "offset")?;
    let length = entity_usize(entity, "length")?;
    if length == 0 {
        return None;
    }
    let start = utf16_byte_index(text, offset)?;
    let end = utf16_byte_index(text, offset.checked_add(length)?)?;
    text.get(start..end).map(ToOwned::to_owned)
}

/// Whether any entity in `entities` addresses this bot: a `mention`
/// of our `@username`, a `text_mention` of our user id, or a
/// `bot_command` whose `@username` suffix is ours.
pub fn mentions_bot(text: &str, entities: &[Value], bot_id: &str, username: &str) -> bool {
    let ours = normalize_username(username);
    let expected = format!("@{ours}");
    let bot_id = bot_id.trim();
    entities.iter().any(|entity| {
        let etype = entity
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match etype {
            "mention" => {
                !ours.is_empty()
                    && entity_span(text, entity)
                        .is_some_and(|span| span.trim().eq_ignore_ascii_case(&expected))
            }
            "text_mention" => {
                !bot_id.is_empty() && entity_id_string(entity).as_deref() == Some(bot_id)
            }
            "bot_command" => {
                if ours.is_empty() {
                    return false;
                }
                let Some(span) = entity_span(text, entity) else {
                    return false;
                };
                let Some((_, suffix)) = span.trim().split_once('@') else {
                    return false;
                };
                span.trim_start().starts_with('/') && suffix.trim().eq_ignore_ascii_case(&ours)
            }
            _ => false,
        }
    })
}

/// Entity-less fallback: a raw `@username` token that is not glued to
/// a preceding word character, backtick or slash. Callers use this
/// only when Telegram supplied no entities for the text.
pub fn raw_mentions_bot(text: &str, username: &str) -> bool {
    let ours = normalize_username(username);
    if ours.is_empty() {
        return false;
    }
    let haystack = text.to_ascii_lowercase();
    let needle = format!("@{}", ours.to_ascii_lowercase());
    haystack.match_indices(&needle).any(|(start, _)| {
        let before_ok = text[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c) && c != '`' && c != '/');
        let after_idx = start + needle.len();
        let after_ok = text
            .get(after_idx..)
            .and_then(|rest| rest.chars().next())
            .is_none_or(|c| !is_word_char(c));
        before_ok && after_ok
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn telegram_address_clean_trigger() {
        assert_eq!(
            clean_bot_trigger_text("/reasoning@Bot medium", "Bot"),
            "/reasoning medium"
        );
        assert_eq!(clean_bot_trigger_text("@Bot: hi", "@bot"), "hi");
        assert_eq!(clean_bot_trigger_text("@Bot /cmd@Bot x", "Bot"), "/cmd x");
        assert_eq!(
            clean_bot_trigger_text("hi @Bot there", "Bot"),
            "hi @Bot there"
        );
        assert_eq!(
            clean_bot_trigger_text("/cmd@Other x", "Bot"),
            "/cmd@Other x"
        );
        assert_eq!(clean_bot_trigger_text("/cmd x", "Bot"), "/cmd x");
        assert_eq!(clean_bot_trigger_text("  plain", "Bot"), "  plain");
    }

    #[test]
    fn telegram_address_foreign_command() {
        assert_eq!(
            foreign_command_target("/stop@OtherBot now", "MyBot"),
            Some("otherbot".to_owned())
        );
        assert_eq!(foreign_command_target("/stop@MyBot now", "MyBot"), None);
        assert_eq!(foreign_command_target("/stop now", "MyBot"), None);
        assert_eq!(
            foreign_command_target("@MyBot /stop@OtherBot", "MyBot"),
            Some("otherbot".to_owned())
        );
        assert!(command_addresses_bot("/new@MyBot please", "mybot"));
        assert!(!command_addresses_bot("/new@OtherBot please", "mybot"));
        assert!(!command_addresses_bot("@example.com hi", "MyBot"));
    }

    #[test]
    fn telegram_address_utf16_entities() {
        let text = "\u{1f600} @MyBot hi";
        let entity = json!({"type": "mention", "offset": 3, "length": 6});
        assert_eq!(entity_span(text, &entity).as_deref(), Some("@MyBot"));
        assert!(mentions_bot(
            text,
            std::slice::from_ref(&entity),
            "999",
            "MyBot"
        ));
        // Offset inside the surrogate pair is unusable, not a panic.
        let split = json!({"type": "mention", "offset": 1, "length": 6});
        assert_eq!(entity_span(text, &split), None);
        assert!(raw_mentions_bot("mail me @MyBot please", "mybot"));
        assert!(!raw_mentions_bot("mail foo@MyBot please", "mybot"));
    }
}
