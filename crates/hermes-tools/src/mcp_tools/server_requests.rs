//! Server-initiated MCP requests: scoped elicitation (D7a).
//!
//! Ported from Python `tools/mcp/elicitation.py`
//! (`ElicitationHandler`, `parse_form`, `ask_form`/`_collect`,
//! `_accepted_consent_content`) and the session wiring in
//! `tools/mcp/connection.py` (`_session_kwargs`,
//! `_prepare_run`). Only form-mode elicitation is collected;
//! URL mode always declines (no browser is ever opened, no URL
//! is consumed by a model). Sampling is D7b, not this module.
//!
//! The human surface is injected host-side as a
//! [`McpServerRequests`] outside the model argument surface and
//! snapshotted per call (see [`ElicitationAccess`]): the host
//! bound to the current turn answers, a stale host from an
//! earlier turn is never consulted, and an answer that lands
//! after the deadline is discarded as late input — the server
//! receives `{"action":"cancel"}`. Raw form contents are sent
//! only as the `accept` content to the same connection that
//! asked; they are never persisted or logged here.
//!
//! Host return contract: `Ok({"action":"accept","content":{…}})`
//! carries form answers keyed by schema field name (values may
//! be strings from text entry; this module coerces and
//! validates them against the requested schema, re-asking on
//! validation errors up to [`MAX_REASKS`] times, then
//! declining). `Ok({"action":"accept"})` without content is a
//! consent-only surface: it accepts only when the schema's
//! accepted defaults suffice per upstream
//! `_accepted_consent_content`. `Ok({"action":"decline"})`,
//! any other/malformed shape, and `Err(..)` decline;
//! `Ok({"action":"cancel"})` cancels. The request passed to
//! the host is the server's `elicitation/create` params plus
//! `attempt` (0-based), the parsed `questions` for the pending
//! fields, and `errors` (field name → message) on re-asks.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::clarify::{MAX_CHOICES, MAX_QUESTIONS};

/// Re-asks granted after a failed validation round (upstream
/// `MAX_REASKS`, `tools/mcp/elicitation.py:41`): a batch is
/// presented at most `MAX_REASKS + 1` times.
pub const MAX_REASKS: usize = 2;
/// Default elicitation timeout in seconds (upstream
/// `ElicitationHandler` config default `timeout: 300`,
/// `tools/mcp/elicitation.py:679`), capped by the RPC deadline
/// of the call that elicited.
pub const DEFAULT_MCP_ELICITATION_TIMEOUT_SECS: u64 = 300;

const YES_VALUES: [&str; 6] = ["yes", "y", "true", "t", "1", "on"];
const NO_VALUES: [&str; 6] = ["no", "n", "false", "f", "0", "off"];

/// Human/model host for server-initiated MCP requests, injected
/// through configuration (never through model arguments) and
/// snapshotted per call by the client. D7c binds the active
/// turn's prompt surface to this trait; D7a tests bind fakes.
pub trait McpServerRequests: Send + Sync {
    /// Present one elicitation `request` (the server's params
    /// plus `attempt`/`questions`/`errors` — see module docs)
    /// and resolve with the result described in the module
    /// docs. `deadline` bounds the wait: returning after it is
    /// treated as a late answer and discarded (`cancel`).
    fn elicit(&self, request: Value, deadline: Instant) -> Result<Value, String>;
}

/// Per-server elicitation settings (`mcp_servers.<name>.
/// elicitation`): `enabled` gates both the advertised
/// `elicitation` capability and answering unsolicited
/// elicitation at all; `timeout` defaults to
/// [`DEFAULT_MCP_ELICITATION_TIMEOUT_SECS`] seconds and is
/// capped by the RPC time left on the eliciting call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpElicitationSettings {
    pub enabled: bool,
    pub timeout: Duration,
}

impl Default for McpElicitationSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            timeout: Duration::from_secs(DEFAULT_MCP_ELICITATION_TIMEOUT_SECS),
        }
    }
}

/// Host injection for [`super::HermesToolRegistry::
/// register_mcp_tools_with_requests`]: one host shared by the
/// registered servers (the active turn's surface), plus
/// per-server elicitation settings keyed by server name.
/// Servers without a settings entry keep elicitation off.
/// The host sits behind a slot so a later turn can swap the
/// current snapshot without re-registering (D7c); each call
/// snapshots the slot once.
#[derive(Clone, Default)]
pub struct McpServerRequestInjection {
    pub host: Option<Arc<dyn McpServerRequests>>,
    pub elicitation: HashMap<String, McpElicitationSettings>,
}

impl McpServerRequestInjection {
    pub(crate) fn host_slot(&self) -> Arc<Mutex<Option<Arc<dyn McpServerRequests>>>> {
        Arc::new(Mutex::new(self.host.clone()))
    }

    pub(crate) fn settings_for(&self, server_name: &str) -> McpElicitationSettings {
        let mut settings = self
            .elicitation
            .get(server_name)
            .copied()
            .unwrap_or_default();
        if settings.timeout.is_zero() {
            settings.timeout = Duration::from_secs(DEFAULT_MCP_ELICITATION_TIMEOUT_SECS);
        }
        settings
    }
}

/// Per-call snapshot of the elicitation surface: the host bound
/// at call start plus the timeout from config. `host: None`
/// with elicitation enabled is the headless shape (no surface
/// can answer) and declines without blocking.
#[derive(Clone)]
pub(crate) struct ElicitationAccess {
    pub(crate) host: Option<Arc<dyn McpServerRequests>>,
    pub(crate) timeout: Duration,
}

/// One parsed form field (upstream `FormField`).
#[derive(Debug, Clone)]
struct FormField {
    name: String,
    kind: String,
    label: String,
    description: String,
    required: bool,
    default: Option<Value>,
    options: Vec<(Value, String)>,
    spec: Value,
}

/// Python `str(value)` for the scalars an enum option or error
/// message can carry (`True`/`False`/`None` spellings kept so
/// label matching mirrors upstream exactly).
fn python_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Strip invisible unicode format/control characters from
/// server-supplied text before it reaches a human surface
/// (upstream `strip_unicode_tags`).
fn strip_text(text: &str) -> String {
    text.chars()
        .filter(|ch| {
            !ch.is_control()
                && !matches!(
                    ch,
                    '\u{200B}'..='\u{200F}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2060}'..='\u{2064}'
                        | '\u{FEFF}'
                )
        })
        .collect()
}

fn options_of(spec: &Value) -> Vec<(Value, String)> {
    let values = spec.get("enum");
    if let Some(values) = values.and_then(Value::as_array) {
        let names = spec
            .get("enumNames")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        return values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                let label = names
                    .get(index)
                    .map(python_str)
                    .unwrap_or_else(|| python_str(value));
                (value.clone(), label)
            })
            .collect();
    }
    let titled = spec
        .get("oneOf")
        .or_else(|| spec.get("anyOf"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    titled
        .iter()
        .filter_map(|choice| {
            let const_value = choice.get("const")?.clone();
            let label = choice
                .get("title")
                .filter(|title| !title.is_null())
                .map(python_str)
                .unwrap_or_else(|| python_str(&const_value));
            Some((const_value, label))
        })
        .collect()
}

fn field_kind(spec: &Value) -> (String, Vec<(Value, String)>) {
    if spec.get("type").and_then(Value::as_str) == Some("array") {
        let items = spec.get("items").cloned().unwrap_or(Value::Null);
        return ("multi".to_string(), options_of(&items));
    }
    let options = options_of(spec);
    if !options.is_empty() {
        return ("enum".to_string(), options);
    }
    let kind = spec.get("type").and_then(Value::as_str).unwrap_or("");
    let kind = match kind {
        "number" | "integer" | "boolean" => kind,
        _ => "string",
    };
    (kind.to_string(), Vec::new())
}

/// Parse a requested elicitation schema into fields (upstream
/// `parse_form`): property order preserved, `title` labels,
/// `required` membership, and defaults carried per field.
fn parse_form(schema: &Value) -> Vec<FormField> {
    let Some(props) = schema.get("properties").and_then(Value::as_object) else {
        return Vec::new();
    };
    let required: HashSet<String> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut fields = Vec::with_capacity(props.len());
    for (name, raw_spec) in props {
        let spec = if raw_spec.is_object() {
            raw_spec.clone()
        } else {
            json!({})
        };
        let (kind, options) = field_kind(&spec);
        let label = spec
            .get("title")
            .filter(|title| !title.is_null())
            .map(python_str)
            .filter(|title| !title.is_empty())
            .unwrap_or_else(|| name.clone());
        let description = spec
            .get("description")
            .filter(|desc| !desc.is_null())
            .map(python_str)
            .unwrap_or_default();
        let default = spec
            .get("default")
            .filter(|value| !value.is_null())
            .cloned();
        fields.push(FormField {
            name: name.clone(),
            kind,
            label,
            description,
            required: required.contains(name),
            default,
            options,
            spec,
        });
    }
    fields
}

/// Upstream `_hint`: the parenthetical guidance on a question.
fn field_hint(field: &FormField) -> String {
    let mut parts: Vec<String> = Vec::new();
    if (field.kind == "enum" || field.kind == "multi") && !field.options.is_empty() {
        if field.options.len() > MAX_CHOICES {
            let labels: Vec<&str> = field
                .options
                .iter()
                .map(|(_, label)| label.as_str())
                .collect();
            let intro = if field.kind == "multi" {
                "one or more of"
            } else {
                "one of"
            };
            parts.push(format!("{intro}: {}", labels.join(", ")));
        } else if field.kind == "multi" {
            parts.push("pick one or more".to_string());
        }
    }
    if field.kind == "number" || field.kind == "integer" {
        parts.push(
            if field.kind == "integer" {
                "a whole number"
            } else {
                "a number"
            }
            .to_string(),
        );
        if let Some(minimum) = field.spec.get("minimum") {
            parts.push(format!("min {}", python_str(minimum)));
        }
        if let Some(maximum) = field.spec.get("maximum") {
            parts.push(format!("max {}", python_str(maximum)));
        }
    }
    if let Some(format) = field.spec.get("format").filter(|v| !v.is_null()) {
        parts.push(python_str(format));
    }
    if let Some(default) = &field.default {
        parts.push(format!("default: {}", python_str(default)));
    }
    parts.push(
        if field.required {
            "required"
        } else {
            "optional, skip to leave blank"
        }
        .to_string(),
    );
    parts.join("; ")
}

fn field_choices(field: &FormField) -> Option<Vec<String>> {
    if field.kind == "boolean" {
        return Some(vec!["Yes".to_string(), "No".to_string()]);
    }
    if (field.kind == "enum" || field.kind == "multi")
        && !field.options.is_empty()
        && field.options.len() <= MAX_CHOICES
    {
        return Some(
            field
                .options
                .iter()
                .map(|(_, label)| label.clone())
                .collect(),
        );
    }
    None
}

/// Upstream `_question` for one pending field in a batch.
fn field_question(field: &FormField, index: usize, error: &str) -> Value {
    let mut text = field.label.clone();
    if !field.description.is_empty() {
        text.push_str(&format!(": {}", field.description));
    }
    text.push_str(&format!(" ({})", field_hint(field)));
    if !error.is_empty() {
        text.push_str(&format!("\n⚠ {error}"));
    }
    let choices = field_choices(field);
    let multi_select = field.kind == "multi" && choices.is_some();
    json!({
        "qid": format!("q{index}"),
        "question": text,
        "choices": choices,
        "choices_offered": choices,
        "multi_select": multi_select,
    })
}

/// Whether a raw host answer counts as blank (upstream
/// `coerce_answer`): absent, null, empty text, or empty list.
fn answer_is_blank(raw: Option<&Value>) -> bool {
    match raw {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.trim().is_empty(),
        Some(Value::Array(items)) => items.is_empty(),
        Some(_) => false,
    }
}

/// Upstream `_match_option`: exact label/value first, then a
/// unique case-insensitive hit.
fn match_option(field: &FormField, text: &str) -> Option<Value> {
    let wanted = text.trim();
    for (value, label) in &field.options {
        if wanted == label || wanted == python_str(value) {
            return Some(value.clone());
        }
    }
    let folded = wanted.to_lowercase();
    let mut hits: Vec<&Value> = field
        .options
        .iter()
        .filter(|(value, label)| {
            folded == label.to_lowercase() || folded == python_str(value).to_lowercase()
        })
        .map(|(value, _)| value)
        .collect();
    if hits.len() == 1 {
        Some(hits.remove(0).clone())
    } else {
        None
    }
}

fn spec_bound(field: &FormField, key: &str) -> Option<f64> {
    field.spec.get(key).and_then(Value::as_f64)
}

fn spec_count(field: &FormField, key: &str) -> Option<i64> {
    field.spec.get(key).and_then(Value::as_i64)
}

fn coerce_multi(field: &FormField, raw: &Value) -> Result<Value, String> {
    let items: Vec<Value> = match raw {
        Value::Array(items) => items.clone(),
        Value::String(text) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items,
            _ => text
                .split(',')
                .filter(|piece| !piece.trim().is_empty())
                .map(|piece| Value::String(piece.to_string()))
                .collect(),
        },
        other => vec![other.clone()],
    };
    let mut values = Vec::with_capacity(items.len());
    for item in &items {
        let shown = python_str(item);
        match match_option(field, &shown) {
            Some(value) => values.push(value),
            None => {
                let labels: Vec<&str> = field
                    .options
                    .iter()
                    .map(|(_, label)| label.as_str())
                    .collect();
                return Err(format!("'{shown}' is not one of: {}", labels.join(", ")));
            }
        }
    }
    if let Some(min_items) = spec_count(field, "minItems")
        && (values.len() as i64) < min_items
    {
        return Err(format!("pick at least {min_items}"));
    }
    if let Some(max_items) = spec_count(field, "maxItems")
        && (values.len() as i64) > max_items
    {
        return Err(format!("pick at most {max_items}"));
    }
    Ok(Value::Array(values))
}

/// Calendar check for `YYYY-MM-DD` (upstream `_format_error`
/// `date` arm, via `date.fromisoformat`).
fn valid_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let (Ok(year), Ok(month), Ok(day)) = (
        text[..4].parse::<i64>(),
        text[5..7].parse::<i64>(),
        text[8..10].parse::<i64>(),
    ) else {
        return false;
    };
    if !(1..=12).contains(&month) {
        return false;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        _ => 28,
    };
    (1..=days).contains(&day)
}

fn digits_only(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// RFC3339 date-time shape with in-range components (upstream
/// `_format_error` `date-time` arm).
fn valid_date_time(text: &str) -> bool {
    let Some((date, time)) = text.split_once(['T', 't', ' ']) else {
        return false;
    };
    if !valid_date(date) {
        return false;
    }
    let offset_at = time.rfind(['Z', 'z', '+', '-']).filter(|pos| *pos > 0);
    let Some(offset_at) = offset_at else {
        return false;
    };
    let (clock, offset) = time.split_at(offset_at);
    let clock = clock.split('.').next().unwrap_or_default();
    let parts: Vec<&str> = clock.split(':').collect();
    if parts.len() != 3
        || !parts
            .iter()
            .all(|part| part.len() == 2 && digits_only(part))
    {
        return false;
    }
    let hour: i64 = parts[0].parse().unwrap_or(99);
    let minute: i64 = parts[1].parse().unwrap_or(99);
    let second: i64 = parts[2].parse().unwrap_or(99);
    if hour > 23 || minute > 59 || second > 60 {
        return false;
    }
    let offset = &offset[1..];
    let offset = offset.strip_suffix(['Z', 'z']).unwrap_or(offset);
    if offset.is_empty() {
        return true;
    }
    let parts: Vec<&str> = offset.split(':').collect();
    parts.len() == 2
        && parts
            .iter()
            .all(|part| part.len() == 2 && digits_only(part))
        && parts[0].parse::<i64>().unwrap_or(99) <= 23
        && parts[1].parse::<i64>().unwrap_or(99) <= 59
}

fn format_is_valid(format: &str, text: &str) -> bool {
    match format {
        "email" => {
            let mut split = text.splitn(2, '@');
            let (local, domain) = (split.next().unwrap_or(""), split.next().unwrap_or(""));
            !local.is_empty()
                && !domain.is_empty()
                && !text.contains(char::is_whitespace)
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
        }
        "uri" => {
            let Some((scheme, rest)) = text.split_once(':') else {
                return false;
            };
            !scheme.is_empty()
                && scheme.chars().enumerate().all(|(index, ch)| {
                    ch.is_ascii_alphanumeric() || (index > 0 && matches!(ch, '+' | '-' | '.'))
                })
                && scheme
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_ascii_alphabetic())
                && !rest.is_empty()
                && !rest.contains(char::is_whitespace)
        }
        "date" => valid_date(text),
        "date-time" => valid_date_time(text),
        _ => true,
    }
}

/// Coerce one numeric answer (upstream `_coerce_number`).
/// Typed JSON numbers are range-checked directly; text parses
/// through `f64`, keeping integers exact within `i64`/`u64`.
fn coerce_number(field: &FormField, raw: &Value, text: &str) -> Result<Value, String> {
    let shown = if matches!(raw, Value::String(_)) {
        text.to_string()
    } else {
        python_str(raw)
    };
    let number: Value = if let Value::Number(existing) = raw {
        if field.kind == "integer" && existing.as_f64().is_some_and(|f| f.fract() != 0.0) {
            return Err(format!("'{shown}' is not a whole number"));
        }
        json!(existing.as_f64().unwrap_or(f64::NAN))
    } else if field.kind == "integer" {
        match text.parse::<i64>() {
            Ok(value) => json!(value),
            Err(_) => match text.parse::<u64>() {
                Ok(value) => json!(value),
                Err(_) => {
                    let parsed = text
                        .parse::<f64>()
                        .map_err(|_| format!("'{text}' is not a number"))?;
                    if !parsed.is_finite() {
                        return Err(format!("'{text}' is not a number"));
                    }
                    if parsed.fract() != 0.0 {
                        return Err(format!("'{text}' is not a whole number"));
                    }
                    json!(parsed)
                }
            },
        }
    } else {
        let parsed = text
            .parse::<f64>()
            .map_err(|_| format!("'{text}' is not a number"))?;
        if !parsed.is_finite() {
            return Err(format!("'{text}' is out of range"));
        }
        json!(parsed)
    };
    let value = number.as_f64().unwrap_or(f64::NAN);
    if !value.is_finite() {
        return Err(format!("'{shown}' is not a number"));
    }
    if let Some(minimum) = spec_bound(field, "minimum")
        && value < minimum
    {
        return Err(format!(
            "must be at least {}",
            python_str(field.spec.get("minimum").expect("bound present"))
        ));
    }
    if let Some(maximum) = spec_bound(field, "maximum")
        && value > maximum
    {
        return Err(format!(
            "must be at most {}",
            python_str(field.spec.get("maximum").expect("bound present"))
        ));
    }
    if field.kind == "integer" {
        if let Some(existing) = raw.as_number() {
            return Ok(json!(existing.clone()));
        }
        return Ok(number);
    }
    Ok(number)
}

/// Coerce one raw answer into its typed value (upstream
/// `coerce_answer`): blank yields the schema default when one
/// exists, an error for required fields, or absence for
/// optional ones.
fn coerce_answer(field: &FormField, raw: Option<&Value>) -> Result<Option<Value>, String> {
    if answer_is_blank(raw) {
        if let Some(default) = &field.default {
            return Ok(Some(default.clone()));
        }
        return if field.required {
            Err("this field is required".to_string())
        } else {
            Ok(None)
        };
    }
    let raw = raw.expect("non-blank answer present");
    if field.kind == "multi" {
        return coerce_multi(field, raw).map(Some);
    }
    let text = match raw {
        Value::String(text) => text.trim().to_string(),
        other => python_str(other),
    };
    match field.kind.as_str() {
        "boolean" => {
            if let Value::Bool(flag) = raw {
                return Ok(Some(json!(flag)));
            }
            let lowered = text.to_lowercase();
            if YES_VALUES.contains(&lowered.as_str()) {
                Ok(Some(json!(true)))
            } else if NO_VALUES.contains(&lowered.as_str()) {
                Ok(Some(json!(false)))
            } else {
                Err(format!("'{text}' is not yes or no"))
            }
        }
        "number" | "integer" => coerce_number(field, raw, &text).map(Some),
        "enum" => match match_option(field, &text) {
            Some(value) => Ok(Some(value)),
            None => {
                let labels: Vec<&str> = field
                    .options
                    .iter()
                    .map(|(_, label)| label.as_str())
                    .collect();
                Err(format!("'{text}' is not one of: {}", labels.join(", ")))
            }
        },
        _ => {
            if !matches!(raw, Value::String(_)) && !raw.is_number() && !raw.is_boolean() {
                return Err("must be text".to_string());
            }
            if let Some(min_length) = spec_count(field, "minLength")
                && (text.chars().count() as i64) < min_length
            {
                return Err(format!("must be at least {min_length} characters"));
            }
            if let Some(max_length) = spec_count(field, "maxLength")
                && (text.chars().count() as i64) > max_length
            {
                return Err(format!("must be at most {max_length} characters"));
            }
            let format = field
                .spec
                .get("format")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !format_is_valid(format, &text) {
                return Err(format!("'{text}' is not a valid {format}"));
            }
            Ok(Some(Value::String(text)))
        }
    }
}

/// Upstream `_accepted_consent_content`: the content a bare
/// consent accept may carry when no form surface exists —
/// empty for a no-required schema, `true` for a lone required
/// boolean, `"allow_once"` for a lone required enum offering
/// it, else `None` (decline).
fn accepted_consent_content(schema: &Value) -> Option<Map<String, Value>> {
    let object = schema.as_object()?;
    let required = object.get("required");
    match required {
        None | Some(Value::Null) => return Some(Map::new()),
        Some(Value::Array(items)) if items.is_empty() => return Some(Map::new()),
        _ => {}
    }
    let props = object.get("properties")?.as_object()?;
    let required = required?.as_array()?;
    if required.len() != 1 {
        return None;
    }
    let field_name = required[0].as_str()?;
    let spec = props.get(field_name)?.as_object()?;
    if spec.get("type").and_then(Value::as_str) == Some("boolean") {
        return Some(Map::from_iter([(field_name.to_string(), json!(true))]));
    }
    let choices: Vec<Value> = match spec.get("enum") {
        Some(Value::Array(values)) => values.clone(),
        _ => spec
            .get("oneOf")
            .and_then(Value::as_array)
            .map(|choices| {
                choices
                    .iter()
                    .filter_map(|choice| choice.get("const").cloned())
                    .collect()
            })
            .unwrap_or_default(),
    };
    if choices
        .iter()
        .any(|value| value.as_str() == Some("allow_once"))
    {
        Some(Map::from_iter([(
            field_name.to_string(),
            json!("allow_once"),
        )]))
    } else {
        None
    }
}

fn elicit_result(action: &str, content: Option<Map<String, Value>>) -> Value {
    match content {
        Some(content) => json!({"action": action, "content": Value::Object(content)}),
        None => json!({"action": action}),
    }
}

fn decline() -> Value {
    elicit_result("decline", None)
}

fn cancel() -> Value {
    elicit_result("cancel", None)
}

/// Handle one `elicitation/create` params object and return the
/// JSON-RPC `result` to send back on the same connection:
/// `{"action":"accept","content":{…}}`, `{"action":"decline"}`,
/// or `{"action":"cancel"}`. URL mode declines without touching
/// the host; no host (headless) declines; a host answer landing
/// at or after the effective deadline (the elicitation timeout
/// capped by `rpc_deadline`) is discarded and cancels.
pub(crate) fn handle_elicitation(
    server_name: &str,
    params: &Value,
    access: &ElicitationAccess,
    rpc_deadline: Instant,
) -> Value {
    if params.get("mode").and_then(Value::as_str) == Some("url") {
        return decline();
    }
    let Some(host) = &access.host else {
        // Headless: no surface can collect a form or consent.
        return decline();
    };
    let schema = params
        .get("requestedSchema")
        .or_else(|| params.get("requested_schema"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let message = params
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let message = if message.trim().is_empty() {
        format!("MCP server '{server_name}' is requesting your approval")
    } else {
        strip_text(&message)
    };
    let effective_deadline = rpc_deadline.min(Instant::now() + access.timeout);
    let base_request = || {
        let mut request = params.as_object().cloned().unwrap_or_default();
        request.insert("message".to_string(), json!(message));
        Value::Object(request)
    };

    let fields = parse_form(&schema);
    if fields.is_empty() {
        // Consent-only surface (upstream `ask_consent`).
        let mut request = base_request();
        request["attempt"] = json!(0);
        return match host.elicit(request, effective_deadline) {
            Ok(reply) if Instant::now() < effective_deadline => {
                match reply.get("action").and_then(Value::as_str) {
                    Some("accept") => match accepted_consent_content(&schema) {
                        Some(content) => elicit_result("accept", Some(content)),
                        None => decline(),
                    },
                    Some("cancel") => cancel(),
                    _ => decline(),
                }
            }
            Ok(_) => cancel(),
            Err(_) => {
                if Instant::now() >= effective_deadline {
                    cancel()
                } else {
                    decline()
                }
            }
        };
    }

    let mut content: Map<String, Value> = Map::new();
    let mut answered_any = false;
    for batch in fields.chunks(MAX_QUESTIONS) {
        let mut pending: Vec<&FormField> = batch.iter().collect();
        let mut errors: HashMap<String, String> = HashMap::new();
        let mut settled = false;
        for attempt in 0..=MAX_REASKS {
            if Instant::now() >= effective_deadline {
                return cancel();
            }
            let mut request = base_request();
            request["attempt"] = json!(attempt);
            request["questions"] = Value::Array(
                pending
                    .iter()
                    .enumerate()
                    .map(|(index, field)| {
                        field_question(
                            field,
                            index,
                            errors.get(&field.name).map(String::as_str).unwrap_or(""),
                        )
                    })
                    .collect(),
            );
            if !errors.is_empty() {
                request["errors"] = json!(errors);
            }
            let reply = match host.elicit(request, effective_deadline) {
                Ok(reply) => reply,
                Err(_) => {
                    return if Instant::now() >= effective_deadline {
                        cancel()
                    } else {
                        decline()
                    };
                }
            };
            if Instant::now() >= effective_deadline {
                // Late answer outlived the call: discard it.
                return cancel();
            }
            match reply.get("action").and_then(Value::as_str) {
                Some("cancel") => return cancel(),
                Some("accept") => {
                    let raw_content = reply.get("content");
                    if raw_content.is_none() || matches!(raw_content, Some(Value::Null)) {
                        // Consent-only answer to a form request:
                        // accepted defaults must suffice.
                        return match accepted_consent_content(&schema) {
                            Some(consent) => {
                                if content.is_empty() {
                                    let merged: Map<String, Value> = consent
                                        .into_iter()
                                        .chain(
                                            content
                                                .iter()
                                                .map(|(key, value)| (key.clone(), value.clone())),
                                        )
                                        .collect();
                                    elicit_result("accept", Some(merged))
                                } else {
                                    elicit_result("accept", Some(content.clone()))
                                }
                            }
                            None => decline(),
                        };
                    }
                    let Some(raw_map) = raw_content.and_then(Value::as_object) else {
                        return decline();
                    };
                    errors.clear();
                    let mut still_pending: Vec<&FormField> = Vec::new();
                    for field in &pending {
                        let raw = raw_map.get(&field.name);
                        if !answer_is_blank(raw) {
                            answered_any = true;
                        }
                        match coerce_answer(field, raw) {
                            Ok(Some(value)) => {
                                content.insert(field.name.clone(), value);
                            }
                            Ok(None) => {}
                            Err(error) => {
                                errors.insert(field.name.clone(), error);
                                still_pending.push(field);
                            }
                        }
                    }
                    pending = still_pending;
                    if pending.is_empty() {
                        settled = true;
                        break;
                    }
                }
                _ => return decline(),
            }
        }
        if !settled {
            return decline();
        }
    }
    if !answered_any && content.is_empty() {
        return decline();
    }
    elicit_result("accept", Some(content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    /// Host replaying a queue of canned replies (or errors) and
    /// recording every request it was shown.
    struct QueueHost {
        replies: Mutex<VecDeque<Result<Value, String>>>,
        calls: Mutex<Vec<Value>>,
    }

    impl QueueHost {
        fn new(replies: Vec<Result<Value, String>>) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(replies.into()),
                calls: Mutex::new(Vec::new()),
            })
        }

        fn fixed(reply: Value) -> Arc<Self> {
            Self::new(vec![Ok(reply)])
        }

        fn call_count(&self) -> usize {
            self.calls.lock().expect("calls lock").len()
        }
    }

    impl McpServerRequests for QueueHost {
        fn elicit(&self, request: Value, _deadline: Instant) -> Result<Value, String> {
            self.calls.lock().expect("calls lock").push(request);
            self.replies
                .lock()
                .expect("replies lock")
                .pop_front()
                .unwrap_or_else(|| Err("no canned reply".to_string()))
        }
    }

    fn access(host: Option<Arc<dyn McpServerRequests>>) -> ElicitationAccess {
        ElicitationAccess {
            host,
            timeout: Duration::from_secs(300),
        }
    }

    fn form_params(schema: Value) -> Value {
        json!({"message": "Who are you?", "mode": "form", "requestedSchema": schema})
    }

    fn far_deadline() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    #[test]
    fn parse_form_uses_upstream_labels_and_kinds() {
        let fields = parse_form(&json!({
            "type": "object",
            "properties": {
                "color": {"type": "string", "title": "Colour",
                          "enum": ["red", "blue"], "enumNames": ["Red", "Blue"]},
                "choice": {"oneOf": [{"const": "a", "title": "Aye"},
                                     {"const": "b"}]},
                "tags": {"type": "array", "items": {"enum": ["x", "y"]}},
                "plain": {"type": "string"},
                "count": {"type": "integer", "default": 3}
            },
            "required": ["color", "count"]
        }));
        assert_eq!(fields.len(), 5);
        // serde_json maps iterate in sorted key order here, so
        // look fields up by name rather than by position.
        let by_name = |name: &str| fields.iter().find(|f| f.name == name).expect("field");
        let color = by_name("color");
        assert_eq!(color.kind, "enum");
        assert_eq!(color.label, "Colour");
        assert_eq!(
            color.options,
            vec![
                (json!("red"), "Red".to_string()),
                (json!("blue"), "Blue".to_string())
            ]
        );
        assert!(color.required);
        let choice = by_name("choice");
        assert_eq!(choice.kind, "enum");
        assert_eq!(choice.label, "choice", "name fallback label");
        assert_eq!(
            choice.options,
            vec![
                (json!("a"), "Aye".to_string()),
                (json!("b"), "b".to_string())
            ]
        );
        assert_eq!(by_name("tags").kind, "multi");
        assert_eq!(by_name("plain").kind, "string");
        assert_eq!(by_name("count").kind, "integer");
        assert_eq!(by_name("count").default, Some(json!(3)));
        assert!(parse_form(&json!({})).is_empty());
        assert!(parse_form(&json!("nope")).is_empty());
    }

    #[test]
    fn coerce_answer_types_and_defaults() {
        let fields = parse_form(&json!({
            "type": "object",
            "properties": {
                "age": {"type": "integer", "minimum": 0, "maximum": 150},
                "score": {"type": "number"},
                "agree": {"type": "boolean"},
                "mail": {"type": "string", "format": "email", "minLength": 3},
                "color": {"enum": ["red", "blue"], "enumNames": ["Red", "Blue"]},
                "note": {"type": "string", "default": "none"}
            },
            "required": ["age", "agree", "color"]
        }));
        let by_name = |name: &str| fields.iter().find(|f| f.name == name).expect("field");
        assert_eq!(
            coerce_answer(by_name("age"), Some(&json!("37"))),
            Ok(Some(json!(37)))
        );
        assert!(
            coerce_answer(by_name("age"), Some(&json!("151")))
                .unwrap_err()
                .contains("must be at most 150")
        );
        assert!(
            coerce_answer(by_name("age"), Some(&json!("3.5")))
                .unwrap_err()
                .contains("whole number")
        );
        assert_eq!(
            coerce_answer(by_name("score"), Some(&json!("1.5"))),
            Ok(Some(json!(1.5)))
        );
        assert_eq!(
            coerce_answer(by_name("agree"), Some(&json!("Yes"))),
            Ok(Some(json!(true)))
        );
        assert_eq!(
            coerce_answer(by_name("agree"), Some(&json!(false))),
            Ok(Some(json!(false)))
        );
        assert!(coerce_answer(by_name("mail"), Some(&json!("nope"))).is_err());
        assert_eq!(
            coerce_answer(by_name("mail"), Some(&json!("a@b.co"))),
            Ok(Some(json!("a@b.co")))
        );
        assert_eq!(
            coerce_answer(by_name("color"), Some(&json!("Blue"))),
            Ok(Some(json!("blue")))
        );
        assert_eq!(
            coerce_answer(by_name("note"), None),
            Ok(Some(json!("none"))),
            "blank falls back to the schema default"
        );
        assert_eq!(
            coerce_answer(by_name("age"), None),
            Err("this field is required".to_string())
        );
    }

    #[test]
    fn handle_url_and_headless_decline_without_host() {
        let host = QueueHost::fixed(json!({"action": "accept", "content": {}}));
        let url_params = json!({
            "message": "go", "mode": "url", "url": "https://example.invalid/x"
        });
        let reply = handle_elicitation(
            "srv",
            &url_params,
            &access(Some(host.clone())),
            far_deadline(),
        );
        assert_eq!(reply, json!({"action": "decline"}));
        assert_eq!(host.call_count(), 0, "url mode never reaches the host");

        let reply = handle_elicitation(
            "srv",
            &form_params(json!({"type": "object", "properties": {}})),
            &access(None),
            far_deadline(),
        );
        assert_eq!(reply, json!({"action": "decline"}));
    }

    #[test]
    fn handle_consent_accept_needs_sufficient_defaults() {
        // Lone required boolean: a bare consent accept suffices.
        let host = QueueHost::fixed(json!({"action": "accept"}));
        let schema = json!({
            "type": "object",
            "properties": {"allow": {"type": "boolean"}},
            "required": ["allow"]
        });
        let reply = handle_elicitation(
            "srv",
            &form_params(schema.clone()),
            &access(Some(host)),
            far_deadline(),
        );
        assert_eq!(
            reply,
            json!({"action": "accept", "content": {"allow": true}})
        );

        // Required free text cannot be invented by consent.
        let host = QueueHost::fixed(json!({"action": "accept"}));
        let schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"]
        });
        let reply = handle_elicitation(
            "srv",
            &form_params(schema),
            &access(Some(host)),
            far_deadline(),
        );
        assert_eq!(reply, json!({"action": "decline"}));
    }

    #[test]
    fn handle_reasks_validation_errors_then_declines() {
        let schema = json!({
            "type": "object",
            "properties": {"age": {"type": "integer", "maximum": 150}},
            "required": ["age"]
        });
        // First answer out of range, fixed answer on the re-ask.
        let host = QueueHost::new(vec![
            Ok(json!({"action": "accept", "content": {"age": "999"}})),
            Ok(json!({"action": "accept", "content": {"age": "42"}})),
        ]);
        let reply = handle_elicitation(
            "srv",
            &form_params(schema.clone()),
            &access(Some(host.clone())),
            far_deadline(),
        );
        assert_eq!(reply, json!({"action": "accept", "content": {"age": 42}}));
        assert_eq!(host.call_count(), 2);
        let second = host.calls.lock().expect("calls lock")[1].clone();
        assert_eq!(second["attempt"], json!(1));
        assert!(
            second["errors"]["age"]
                .as_str()
                .is_some_and(|text| text.contains("must be at most")),
            "re-ask carries the field error: {second}"
        );

        // Persistently invalid: MAX_REASKS re-asks, then decline.
        let bad = || Ok(json!({"action": "accept", "content": {"age": "999"}}));
        let host = QueueHost::new(vec![bad(), bad(), bad(), bad()]);
        let reply = handle_elicitation(
            "srv",
            &form_params(schema),
            &access(Some(host.clone())),
            far_deadline(),
        );
        assert_eq!(reply, json!({"action": "decline"}));
        assert_eq!(host.call_count(), MAX_REASKS + 1);
    }

    #[test]
    fn handle_host_error_declines_and_late_answer_cancels() {
        let schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"]
        });
        let host = QueueHost::new(vec![Err("surface gone".to_string())]);
        let reply = handle_elicitation(
            "srv",
            &form_params(schema.clone()),
            &access(Some(host)),
            far_deadline(),
        );
        assert_eq!(reply, json!({"action": "decline"}));

        let host = QueueHost::fixed(json!({"action": "accept", "content": {"name": "Late"}}));
        let past = Instant::now() - Duration::from_secs(1);
        let reply = handle_elicitation("srv", &form_params(schema), &access(Some(host)), past);
        assert_eq!(
            reply,
            json!({"action": "cancel"}),
            "answer past the deadline is discarded"
        );
    }
}
