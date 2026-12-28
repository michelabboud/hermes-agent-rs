//! Pure per-tool policy evaluation, matching pinned Python approval/tool_policy.py.
//! No config reads, prompts, persistence, or tool dispatch live in this module.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::scan::{RegexSecretScanner, SecretScanner};

const DISPLAY_ARGS_CHARS: usize = 600;
const REDACTED: &str = "[REDACTED]";
const INVALID_POLICY: &str = "per-tool approval policy is invalid";
const PYTHON_FLOAT_SCIENTIFIC_MIN: i32 = -4;
const PYTHON_FLOAT_SCIENTIFIC_MAX: i32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verb {
    Allow,
    Ask,
    Deny,
}
impl Verb {
    fn parse(value: &Value) -> Result<Self, &'static str> {
        match value
            .as_str()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("allow") => Ok(Self::Allow),
            Some("ask") => Ok(Self::Ask),
            Some("deny") => Ok(Self::Deny),
            _ => Err(INVALID_POLICY),
        }
    }
    fn strictness(self) -> u8 {
        match self {
            Self::Allow => 0,
            Self::Ask => 1,
            Self::Deny => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MatchedRule {
    pub rule: String,
    pub verb: Verb,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Evaluation {
    pub verb: Verb,
    pub deciding_rules: Vec<String>,
    pub matched: Vec<MatchedRule>,
}

struct Rule {
    key: String,
    tool: Glob,
    verb: Verb,
    arg: Option<String>,
    value: Option<Glob>,
}
impl Rule {
    fn parse(key: &str, raw_verb: &Value) -> Result<Self, &'static str> {
        let verb = Verb::parse(raw_verb)?;
        let text = key.trim();
        if text.is_empty() {
            return Err(INVALID_POLICY);
        }
        let (tool, target) = if !text.contains(['(', ')']) {
            (text, None)
        } else {
            let (tool, tail) = text.split_once('(').ok_or(INVALID_POLICY)?;
            let inner = tail.strip_suffix(')').ok_or(INVALID_POLICY)?;
            let (arg, value) = inner.split_once('=').ok_or(INVALID_POLICY)?;
            let mut chars = arg.chars();
            let first = chars.next().ok_or(INVALID_POLICY)?;
            if !(first.is_ascii_alphabetic() || first == '_')
                || !chars.all(|ch| ch == '_' || ch.is_alphanumeric())
                || tool.contains(['(', ')', '='])
                || tool.trim().is_empty()
                || value.contains('\n')
            {
                return Err(INVALID_POLICY);
            }
            (
                tool.trim(),
                Some((arg.to_owned(), Glob::new(&value.trim().to_lowercase())?)),
            )
        };
        let (arg, value) = match target {
            Some((arg, value)) => (Some(arg), Some(value)),
            None => (None, None),
        };
        Ok(Self {
            key: text.to_owned(),
            tool: Glob::new(&tool.to_lowercase())?,
            verb,
            arg,
            value,
        })
    }
    fn matches(&self, name: &str, args: &Value) -> bool {
        if !self.tool.matches(&name.to_lowercase()) {
            return false;
        }
        let (Some(arg), Some(pattern)) = (&self.arg, &self.value) else {
            return true;
        };
        let value = args
            .as_object()
            .and_then(|args| args.get(arg))
            .unwrap_or(&Value::Null);
        if name.eq_ignore_ascii_case("send_message") && arg == "action" {
            let action = match value.as_str() {
                Some(action @ ("list" | "react" | "unreact")) => action,
                _ => "send",
            };
            return pattern.matches(action);
        }
        argument_matches(pattern, value)
    }
}

/// Every rule is parsed before matching: an invalid unrelated entry cannot
/// silently remove a configured deny floor. No matching rule means Allow.
/// Match order follows the supplied serde_json map's iteration order.
pub fn evaluate(config: &Value, name: &str, args: &Value) -> Result<Evaluation, &'static str> {
    let root = config.as_object().ok_or(INVALID_POLICY)?;
    let raw = match root.get("approvals") {
        None | Some(Value::Null) => None,
        Some(Value::Object(approvals)) => match approvals.get("tools") {
            None | Some(Value::Null) => None,
            Some(Value::Object(rules)) => Some(rules),
            Some(_) => return Err(INVALID_POLICY),
        },
        Some(_) => return Err(INVALID_POLICY),
    };
    let rules: Vec<Rule> = raw
        .into_iter()
        .flat_map(|rules| rules.iter())
        .map(|(key, value)| Rule::parse(key, value))
        .collect::<Result<_, _>>()?;
    let matched: Vec<MatchedRule> = rules
        .iter()
        .filter(|rule| rule.matches(name, args))
        .map(|rule| MatchedRule {
            rule: rule.key.clone(),
            verb: rule.verb,
        })
        .collect();
    let verb = matched
        .iter()
        .map(|entry| entry.verb)
        .max_by_key(|verb| verb.strictness())
        .unwrap_or(Verb::Allow);
    let deciding_rules = matched
        .iter()
        .filter(|entry| entry.verb == verb)
        .map(|entry| entry.rule.clone())
        .collect();
    Ok(Evaluation {
        verb,
        deciding_rules,
        matched,
    })
}

// Python fnmatchcase has no backslash escape and treats an unclosed '[' literally.
// Its character-class grammar discards descending ranges before interpreting '!'.
struct Glob {
    regex: regex::Regex,
}
enum Token {
    Star,
    Any,
    Literal(char),
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
    },
}
impl Glob {
    fn new(pattern: &str) -> Result<Self, &'static str> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut tokens = Vec::new();
        let mut index = 0;
        while index < chars.len() {
            match chars[index] {
                '*' => {
                    if !matches!(tokens.last(), Some(Token::Star)) {
                        tokens.push(Token::Star);
                    }
                    index += 1;
                }
                '?' => {
                    tokens.push(Token::Any);
                    index += 1;
                }
                '[' => {
                    let mut end = index + 1;
                    if chars.get(end) == Some(&'!') {
                        end += 1;
                    }
                    if chars.get(end) == Some(&']') {
                        end += 1;
                    }
                    while end < chars.len() && chars[end] != ']' {
                        end += 1;
                    }
                    if end == chars.len() {
                        tokens.push(Token::Literal('['));
                        index += 1;
                    } else {
                        tokens.push(character_class(&chars[index + 1..end]));
                        index = end + 1;
                    }
                }
                ch => {
                    tokens.push(Token::Literal(ch));
                    index += 1;
                }
            }
        }
        let mut expression = String::from(r"\A(?s:");
        for token in tokens {
            match token {
                Token::Star => expression.push_str(".*"),
                Token::Any => expression.push('.'),
                Token::Literal(ch) => expression.push_str(&regex_character(ch)),
                Token::Class { negated, ranges } if ranges.is_empty() => {
                    expression.push_str(if negated { "." } else { r"\b\B" });
                }
                Token::Class { negated, ranges } => {
                    expression.push_str(if negated { "[^" } else { "[" });
                    for (start, end) in ranges {
                        expression.push_str(&regex_character(start));
                        if start != end {
                            expression.push('-');
                            expression.push_str(&regex_character(end));
                        }
                    }
                    expression.push(']');
                }
            }
        }
        expression.push_str(r")\z");
        let regex = regex::Regex::new(&expression).map_err(|_| INVALID_POLICY)?;
        Ok(Self { regex })
    }
    fn matches(&self, text: &str) -> bool {
        self.regex.is_match(text)
    }
}

fn regex_character(ch: char) -> String {
    format!(r"\x{{{:x}}}", ch as u32)
}

fn character_class(content: &[char]) -> Token {
    // A dash between chunks is a range; a dash inside a chunk is literal.
    let mut chunks: Vec<Vec<char>> = Vec::new();
    let mut begin = 0;
    let mut search = if content.first() == Some(&'!') { 2 } else { 1 };
    while let Some(offset) = content
        .get(search..)
        .and_then(|tail| tail.iter().position(|ch| *ch == '-'))
    {
        let dash = search + offset;
        chunks.push(content[begin..dash].to_vec());
        begin = dash + 1;
        search = dash + 3;
    }
    if begin < content.len() {
        chunks.push(content[begin..].to_vec());
    } else if let Some(last) = chunks.last_mut() {
        last.push('-');
    }
    for right in (1..chunks.len()).rev() {
        if chunks[right - 1]
            .last()
            .zip(chunks[right].first())
            .is_some_and(|(left, right)| left > right)
        {
            chunks[right - 1].pop();
            let removed = chunks.remove(right);
            chunks[right - 1].extend(removed.into_iter().skip(1));
        }
    }
    let negated = chunks.first().and_then(|chunk| chunk.first()) == Some(&'!');
    if negated && let Some(first) = chunks.first_mut() {
        first.remove(0);
    }
    let mut symbols = Vec::new();
    for (index, chunk) in chunks.into_iter().enumerate() {
        if index != 0 {
            symbols.push(None);
        }
        symbols.extend(chunk.into_iter().map(Some));
    }
    let mut ranges = Vec::new();
    let mut index = 0;
    while index < symbols.len() {
        if let (Some(Some(start)), Some(None), Some(Some(end))) = (
            symbols.get(index),
            symbols.get(index + 1),
            symbols.get(index + 2),
        ) {
            ranges.push((*start, *end));
            index += 3;
        } else {
            ranges.push((symbols[index].unwrap_or('-'), symbols[index].unwrap_or('-')));
            index += 1;
        }
    }
    Token::Class { negated, ranges }
}

fn argument_matches(pattern: &Glob, value: &Value) -> bool {
    match value {
        Value::Null => pattern.matches(""),
        Value::String(text) => string_matches(pattern, text),
        _ => pattern.matches(&canonical(value).to_lowercase()) || nested_matches(pattern, value),
    }
}
fn nested_matches(pattern: &Glob, value: &Value) -> bool {
    match value {
        Value::Object(entries) => entries.values().any(|value| nested_matches(pattern, value)),
        Value::Array(entries) => entries.iter().any(|value| nested_matches(pattern, value)),
        Value::String(text) => string_matches(pattern, text),
        Value::Null => pattern.matches(""),
        _ => pattern.matches(&canonical(value).to_lowercase()),
    }
}
fn string_matches(pattern: &Glob, text: &str) -> bool {
    if pattern.matches(&text.to_lowercase()) {
        return true;
    }
    let stripped = text.trim();
    if stripped != text && pattern.matches(&stripped.to_lowercase()) {
        return true;
    }
    if text.contains('@') {
        if address_matches(pattern, text, stripped) {
            return true;
        }
        if address_matches(pattern, &without_cfws(text), stripped) {
            return true;
        }
    }
    text.split([',', ';'])
        .map(str::trim)
        .filter(|item| !item.is_empty() && *item != stripped)
        .any(|item| pattern.matches(&item.to_lowercase()))
}
fn address_matches(pattern: &Glob, text: &str, stripped: &str) -> bool {
    text.split(|ch: char| ch.is_whitespace() || "<>,;:\"()[]".contains(ch))
        .filter(|token| token.contains('@') && *token != stripped)
        .any(|token| pattern.matches(&token.to_lowercase()))
}
fn without_cfws(text: &str) -> String {
    let mut uncommented = String::with_capacity(text.len());
    let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
    for ch in text.chars() {
        if escaped || ch == '\\' {
            escaped = !escaped;
            if depth == 0 {
                uncommented.push(ch);
            }
        } else if quoted {
            uncommented.push(ch);
            quoted = ch != '"';
        } else if ch == '(' {
            depth += 1;
            if depth == 1 {
                uncommented.push(' ');
            }
        } else if ch == ')' && depth != 0 {
            depth -= 1;
        } else if depth == 0 {
            uncommented.push(ch);
            quoted = ch == '"';
        }
    }
    let mut collapsed = String::with_capacity(uncommented.len());
    let mut whitespace = false;
    for ch in uncommented.chars() {
        if ch.is_whitespace() {
            if !whitespace {
                collapsed.push(' ');
            }
            whitespace = true;
        } else {
            collapsed.push(ch);
            whitespace = false;
        }
    }
    let mut normalized = String::with_capacity(collapsed.len());
    let mut chars = collapsed.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == ' '
            && (normalized.ends_with(['@', '.']) || matches!(chars.peek(), Some('@' | '.')))
        {
            continue;
        }
        normalized.push(ch);
    }
    normalized
}

// Default Python json.dumps separators, Unicode text and recursive key sorting
// make grants independent of object insertion order without dropping arguments.
fn canonical(value: &Value) -> String {
    match value {
        Value::Object(entries) => {
            let mut keys: Vec<&str> = entries.keys().map(String::as_str).collect();
            keys.sort_unstable();
            let members: Vec<String> = keys
                .into_iter()
                .map(|key| {
                    format!(
                        "{}: {}",
                        Value::String(key.to_owned()),
                        canonical(&entries[key])
                    )
                })
                .collect();
            format!("{{{}}}", members.join(", "))
        }
        Value::Array(entries) => format!(
            "[{}]",
            entries.iter().map(canonical).collect::<Vec<_>>().join(", ")
        ),
        Value::Number(number) if number.is_f64() => python_float(&number.to_string()),
        _ => value.to_string(),
    }
}
fn python_float(raw: &str) -> String {
    let (sign, unsigned) = raw
        .strip_prefix('-')
        .map_or(("", raw), |number| ("-", number));
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => match exponent.parse::<i32>() {
            Ok(exponent) => (mantissa, exponent),
            Err(_) => return raw.to_owned(),
        },
        None => (unsigned, 0),
    };
    let decimal = mantissa.find('.').unwrap_or(mantissa.len()) as i32;
    let digits: String = mantissa.chars().filter(|ch| *ch != '.').collect();
    let leading = digits.bytes().take_while(|byte| *byte == b'0').count();
    let digits = digits[leading..].trim_end_matches('0');
    if digits.is_empty() {
        return format!("{sign}0.0");
    }
    let exponent = exponent + decimal - leading as i32 - 1;
    if !(PYTHON_FLOAT_SCIENTIFIC_MIN..PYTHON_FLOAT_SCIENTIFIC_MAX).contains(&exponent) {
        let tail = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        format!(
            "{sign}{}{tail}e{}{value:02}",
            &digits[..1],
            if exponent < 0 { '-' } else { '+' },
            value = exponent.unsigned_abs()
        )
    } else {
        let position = exponent + 1;
        if position <= 0 {
            format!("{sign}0.{}{}", "0".repeat((-position) as usize), digits)
        } else if position as usize >= digits.len() {
            format!(
                "{sign}{digits}{}.0",
                "0".repeat(position as usize - digits.len())
            )
        } else {
            let position = position as usize;
            format!("{sign}{}.{}", &digits[..position], &digits[position..])
        }
    }
}

/// Invocation-bound approval key. Secrets affect the digest, never the displayed key.
pub fn grant_key(name: &str, args: &Value) -> String {
    let canonical = format!(
        "{{\"args\": {}, \"tool\": {}}}",
        canonical(args),
        Value::String(name.to_owned())
    );
    let digest = Sha256::digest(canonical.as_bytes());
    let suffix: String = digest
        .iter()
        .take(8)
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("tool_policy:{name}:{suffix}")
}

fn secret_field(key: &str) -> bool {
    let normalized: String = key
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    matches!(
        normalized.as_str(),
        "password"
            | "passwd"
            | "passphrase"
            | "pass"
            | "pw"
            | "token"
            | "accesstoken"
            | "refreshtoken"
            | "sessiontoken"
            | "idtoken"
            | "apikey"
            | "apisecret"
            | "clientsecret"
            | "secret"
            | "privatekey"
            | "authorization"
            | "proxyauthorization"
            | "cookie"
            | "cookies"
            | "setcookie"
            | "credential"
            | "credentials"
            | "auth"
            | "bearer"
            | "mysqlpwd"
            | "sshpass"
    ) || normalized.ends_with("password")
        || normalized.ends_with("passwd")
        || normalized.ends_with("secret")
        || normalized.ends_with("token")
}
fn redact_fields(value: &Value) -> Value {
    match value {
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| {
                    let redacted = if secret_field(key) {
                        Value::String(REDACTED.to_owned())
                    } else {
                        redact_fields(value)
                    };
                    (key.clone(), redacted)
                })
                .collect(),
        ),
        Value::Array(entries) => Value::Array(entries.iter().map(redact_fields).collect()),
        _ => value.clone(),
    }
}
fn redact_form(value: &Value) -> Value {
    match value {
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| {
                    (
                        key.clone(),
                        if matches!(key.as_str(), "selector" | "ref") {
                            value.clone()
                        } else {
                            Value::String(REDACTED.to_owned())
                        },
                    )
                })
                .collect(),
        ),
        Value::Array(entries) => Value::Array(entries.iter().map(redact_form).collect()),
        _ => Value::String(REDACTED.to_owned()),
    }
}
fn redact_browser(name: &str, args: &mut Value) {
    let Some(entries) = args.as_object_mut() else {
        return;
    };
    if name.eq_ignore_ascii_case("browser_exec") {
        let action = entries
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if matches!(action.as_str(), "fill_input" | "fill_ref") {
            for key in ["text", "value"] {
                if let Some(value) = entries.get_mut(key) {
                    *value = Value::String(REDACTED.to_owned());
                }
            }
        } else if action == "fill_form"
            && let Some(fields) = entries.get_mut("fields")
        {
            *fields = redact_form(fields);
        }
    } else if name.eq_ignore_ascii_case("browser_cdp") {
        let method = entries
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if method.starts_with("Input.")
            && let Some(params) = entries.get_mut("params").and_then(Value::as_object_mut)
        {
            for key in [
                "text",
                "unmodifiedText",
                "key",
                "code",
                "windowsVirtualKeyCode",
                "nativeVirtualKeyCode",
            ] {
                if let Some(value) = params.get_mut(key) {
                    *value = Value::String(REDACTED.to_owned());
                }
            }
        }
    }
}

/// Redact the complete serialization before applying the character cap: a cap
/// inside an unredacted credential must never expose a reusable fragment.
pub fn display_invocation(name: &str, args: &Value) -> String {
    let mut redacted = redact_fields(args);
    redact_browser(name, &mut redacted);
    let shown = RegexSecretScanner::new().redact_text(&canonical(&redacted));
    let count = shown.chars().count();
    let shown = if count > DISPLAY_ARGS_CHARS {
        format!(
            "{}… ({count} chars)",
            shown.chars().take(DISPLAY_ARGS_CHARS).collect::<String>()
        )
    } else {
        shown
    };
    format!("{name} {shown}")
}

#[cfg(test)]
mod tests;
