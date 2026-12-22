//! Server-initiated MCP requests: scoped elicitation (D7a)
//! and scoped sampling (D7b).
//!
//! Ported from Python `tools/mcp/elicitation.py`
//! (`ElicitationHandler`, `parse_form`, `ask_form`/`_collect`,
//! `_accepted_consent_content`, `SamplingHandler`,
//! `_convert_sampling_message`) and the session wiring in
//! `tools/mcp/connection.py` (`_session_kwargs`,
//! `_prepare_run`). Only form-mode elicitation is collected;
//! URL mode always declines (no browser is ever opened, no URL
//! is consumed by a model). Sampling forwards only the
//! bounded server-supplied messages and allowed options to
//! the host (never parent messages, credentials, or implicit
//! tools), caps output tokens, rate-limits on a monotonic
//! clock, validates the model and reply role, bounds
//! host-scoped tool rounds, and maps provider finish reasons
//! to protocol stop values.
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
//!
//! Sampling host contract: the host receives one normalized
//! request object carrying only `messages` (the server's own
//! messages, bounded), `systemPrompt`, `maxTokens` (already
//! capped), `model` (the resolved model or `null`), and the
//! validated `temperature`/`stopSequences` when the server
//! sent them, plus `tools`/`toolChoice` only when the
//! server's `expose_client_tools` policy is on and the server
//! requested tools. It must reply `Ok` with an object
//! `{"role":"assistant","model":"…","content":[…],
//! "finishReason":"stop"|"length"|"tool_calls"}` (or a
//! protocol `stopReason` instead of `finishReason`); content
//! blocks are `text` or, when tools are exposed, `toolUse`.
//! Finish reasons map `stop`→`endTurn`, `length`→
//! `maxTokens`, `tool_calls`→`toolUse` (unknown → `endTurn`).
//! Provider/policy execution behind the policy gates is the
//! host's job (D7c); this module bounds and validates both
//! directions and never executes tools itself.

use std::collections::{HashMap, HashSet, VecDeque};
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
/// Default sampling rate limit in requests per minute
/// (upstream `SamplingHandler` config default `max_rpm: 10`).
pub const DEFAULT_MCP_SAMPLING_MAX_RPM: u32 = 10;
/// Default sampling timeout in seconds (upstream
/// `SamplingHandler` config default `timeout: 30`), capped by
/// the RPC deadline of the call that sampled.
pub const DEFAULT_MCP_SAMPLING_TIMEOUT_SECS: u64 = 30;
/// Default sampling output-token cap (upstream
/// `SamplingHandler` config default `max_tokens_cap: 4096`).
pub const DEFAULT_MCP_SAMPLING_MAX_TOKENS_CAP: u64 = 4096;
/// Default consecutive host-scoped tool rounds (upstream
/// `SamplingHandler` config default `max_tool_rounds: 5`).
pub const DEFAULT_MCP_SAMPLING_MAX_TOOL_ROUNDS: usize = 5;
/// JSON-RPC invalid-params code for named sampling request
/// failures (invalid messages/options, model not selected or
/// not allowed, tool-policy refusals).
pub(crate) const SAMPLING_INVALID_PARAMS: i64 = -32602;
/// JSON-RPC server-error code for sampling quota exhaustion
/// (`max_rpm` exceeded on the monotonic-clock limiter).
pub(crate) const SAMPLING_RATE_LIMITED: i64 = -32000;
/// JSON-RPC internal-error code for sampling failures behind
/// the host seam (no host bound, host error, deadline, or a
/// reply violating the host contract).
pub(crate) const SAMPLING_HOST_ERROR: i64 = -32603;
/// Bounds on one server sampling request: message and block
/// counts, per-text-block characters, and encoded image data.
const MAX_SAMPLING_MESSAGES: usize = 100;
const MAX_SAMPLING_BLOCKS_PER_MESSAGE: usize = 32;
const MAX_SAMPLING_TEXT_CHARS: usize = 100_000;
const MAX_SAMPLING_IMAGE_DATA_CHARS: usize = 1_000_000;
const MAX_SAMPLING_TOOLS: usize = 64;
const MAX_SAMPLING_TOOL_CALLS: usize = 32;
const MAX_SAMPLING_REPLY_TEXT_CHARS: usize = 200_000;
const MAX_SAMPLING_TOOL_INPUT_BYTES: usize = 200_000;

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
    /// Answer one normalized `sampling/createMessage`
    /// request (see the module docs for the exact request and
    /// reply shapes) in a request isolated from the parent
    /// transcript. `deadline` bounds the run: a reply landing
    /// at or after it is discarded as late input and answered
    /// with a named deadline error.
    fn sample(&self, request: Value, deadline: Instant) -> Result<Value, String>;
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

/// Per-server sampling settings (`mcp_servers.<name>.
/// sampling`): `enabled` (default `false`, opt-in) gates both
/// the advertised `sampling` capability and answering
/// negotiated sampling at all; `max_rpm` bounds admitted
/// requests per rolling minute on a monotonic clock;
/// `timeout` defaults to
/// [`DEFAULT_MCP_SAMPLING_TIMEOUT_SECS`] seconds and is
/// capped by the RPC time left on the sampling call;
/// `max_tokens_cap` ceilings the forwarded `maxTokens`;
/// `max_tool_rounds` bounds consecutive host-scoped tool
/// rounds (`0` refuses tool replies); `expose_client_tools`
/// (default `false`) gates forwarding server-requested
/// tools; `model` overrides the server's hinted model;
/// `allowed_models` restricts selectable models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpSamplingSettings {
    pub enabled: bool,
    pub max_rpm: u32,
    pub timeout: Duration,
    pub max_tokens_cap: u64,
    pub max_tool_rounds: usize,
    pub expose_client_tools: bool,
    pub model: Option<String>,
    pub allowed_models: Vec<String>,
}

impl Default for McpSamplingSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            max_rpm: DEFAULT_MCP_SAMPLING_MAX_RPM,
            timeout: Duration::from_secs(DEFAULT_MCP_SAMPLING_TIMEOUT_SECS),
            max_tokens_cap: DEFAULT_MCP_SAMPLING_MAX_TOKENS_CAP,
            max_tool_rounds: DEFAULT_MCP_SAMPLING_MAX_TOOL_ROUNDS,
            expose_client_tools: false,
            model: None,
            allowed_models: Vec::new(),
        }
    }
}

impl McpSamplingSettings {
    /// Normalizing copy: zero `timeout`/`max_tokens_cap`/
    /// `max_rpm` mean unset and take the defaults (the
    /// elicitation zero-fix pattern); the model override is
    /// trimmed (blank becomes `None`) and the allowlist is
    /// trimmed, emptied of blanks, and deduplicated.
    /// `max_tool_rounds: 0` is kept: it refuses tool replies.
    pub(crate) fn normalized(self) -> Self {
        let mut settings = self;
        if settings.timeout.is_zero() {
            settings.timeout = Duration::from_secs(DEFAULT_MCP_SAMPLING_TIMEOUT_SECS);
        }
        if settings.max_tokens_cap == 0 {
            settings.max_tokens_cap = DEFAULT_MCP_SAMPLING_MAX_TOKENS_CAP;
        }
        if settings.max_rpm == 0 {
            settings.max_rpm = DEFAULT_MCP_SAMPLING_MAX_RPM;
        }
        settings.model = settings
            .model
            .map(|model| model.trim().to_string())
            .filter(|model| !model.is_empty());
        let mut allowed: Vec<String> = Vec::new();
        for model in settings.allowed_models.drain(..) {
            let model = model.trim().to_string();
            if !model.is_empty() && !allowed.contains(&model) {
                allowed.push(model);
            }
        }
        settings.allowed_models = allowed;
        settings
    }
}

/// Host injection for [`super::HermesToolRegistry::
/// register_mcp_tools_with_requests`]: one host shared by the
/// registered servers (the active turn's surface), plus
/// per-server elicitation and sampling settings keyed by
/// server name. Servers without a settings entry keep both
/// off.
/// The host sits behind a slot so a later turn can swap the
/// current snapshot without re-registering (D7c); each call
/// snapshots the slot once.
#[derive(Clone, Default)]
pub struct McpServerRequestInjection {
    pub host: Option<Arc<dyn McpServerRequests>>,
    pub elicitation: HashMap<String, McpElicitationSettings>,
    pub sampling: HashMap<String, McpSamplingSettings>,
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

    pub(crate) fn sampling_settings_for(&self, server_name: &str) -> McpSamplingSettings {
        self.sampling
            .get(server_name)
            .cloned()
            .unwrap_or_default()
            .normalized()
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

/// Per-call snapshot of the sampling surface: the host bound
/// at call start, the normalized settings, and the shared
/// rate-limit / tool-round state for the server (the state
/// lives behind `Arc`s in the client spec so snapshots across
/// calls share one monotonic-clock limiter and one round
/// counter). `host: None` with sampling enabled is the
/// headless shape and answers with a named host error.
#[derive(Clone)]
pub(crate) struct SamplingAccess {
    pub(crate) host: Option<Arc<dyn McpServerRequests>>,
    pub(crate) settings: McpSamplingSettings,
    pub(crate) rate: Arc<Mutex<VecDeque<Instant>>>,
    pub(crate) tool_rounds: Arc<Mutex<usize>>,
}

impl SamplingAccess {
    /// Fresh-state access for tests; production snapshots
    /// clone the client spec's shared rate/round state
    /// instead of minting new state per call.
    #[cfg(test)]
    pub(crate) fn new(
        host: Option<Arc<dyn McpServerRequests>>,
        settings: McpSamplingSettings,
    ) -> Self {
        Self {
            host,
            settings: settings.normalized(),
            rate: Arc::new(Mutex::new(VecDeque::new())),
            tool_rounds: Arc::new(Mutex::new(0)),
        }
    }
}

/// One named JSON-RPC failure for a sampling request: a
/// stable code plus a message naming the cause (never an
/// echoed parameter blob).
#[derive(Debug, Clone)]
pub(crate) struct SamplingRpcError {
    pub(crate) code: i64,
    pub(crate) message: String,
}

impl SamplingRpcError {
    fn invalid(message: String) -> Self {
        Self {
            code: SAMPLING_INVALID_PARAMS,
            message,
        }
    }

    fn rate_limited(message: String) -> Self {
        Self {
            code: SAMPLING_RATE_LIMITED,
            message,
        }
    }

    fn host_failure(message: String) -> Self {
        Self {
            code: SAMPLING_HOST_ERROR,
            message,
        }
    }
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

/// Flatten host-supplied error text for a named sampling
/// failure: control and invisible characters stripped,
/// whitespace collapsed by the caller-facing cap of 500
/// chars, so a hostile host error cannot forge return text.
fn sampling_error_detail(detail: &str) -> String {
    strip_text(detail).chars().take(500).collect()
}

fn sampling_text_block(
    text: &str,
    cap: usize,
    where_: &str,
    host_side: bool,
) -> Result<Value, SamplingRpcError> {
    let text = strip_text(text);
    if text.chars().count() > cap {
        let message = format!("{where_}: text block exceeds the {cap}-character cap");
        return Err(if host_side {
            SamplingRpcError::host_failure(message)
        } else {
            SamplingRpcError::invalid(message)
        });
    }
    Ok(json!({"type": "text", "text": text}))
}

fn sampling_bounded_id(
    value: Option<&Value>,
    cap: usize,
    what: &str,
    where_: &str,
    host_side: bool,
) -> Result<String, SamplingRpcError> {
    let make_err = |message: String| {
        if host_side {
            SamplingRpcError::host_failure(message)
        } else {
            SamplingRpcError::invalid(message)
        }
    };
    let raw = value
        .and_then(Value::as_str)
        .ok_or_else(|| make_err(format!("{where_}: {what} requires a string")))?;
    let text = strip_text(raw).trim().to_string();
    if text.is_empty() || text.chars().count() > cap {
        return Err(make_err(format!(
            "{where_}: {what} must be non-empty and at most {cap} characters"
        )));
    }
    Ok(text)
}

fn sampling_tool_input(
    block: &Map<String, Value>,
    where_: &str,
    host_side: bool,
) -> Result<Value, SamplingRpcError> {
    let make_err = |message: String| {
        if host_side {
            SamplingRpcError::host_failure(message)
        } else {
            SamplingRpcError::invalid(message)
        }
    };
    match block.get("input") {
        None | Some(Value::Null) => Ok(json!({})),
        Some(input @ Value::Object(_)) => {
            if input.to_string().len() > MAX_SAMPLING_TOOL_INPUT_BYTES {
                return Err(make_err(format!(
                    "{where_}: tool input exceeds the {MAX_SAMPLING_TOOL_INPUT_BYTES}-byte cap"
                )));
            }
            Ok(input.clone())
        }
        Some(_) => Err(make_err(format!("{where_}: tool input must be an object"))),
    }
}

/// Normalize one server-supplied sampling content block for
/// the host: text and image pass bounded, `toolUse` and
/// `toolResult` pass bounded (they are part of the sampling
/// message union), anything else is a named invalid request.
fn normalize_request_block(block: &Value, where_: &str) -> Result<Value, SamplingRpcError> {
    let object = block.as_object().ok_or_else(|| {
        SamplingRpcError::invalid(format!("{where_}: content block must be an object"))
    })?;
    let kind = object.get("type").and_then(Value::as_str).unwrap_or("");
    match kind {
        "text" => {
            let text = object.get("text").and_then(Value::as_str).ok_or_else(|| {
                SamplingRpcError::invalid(format!("{where_}: text block requires a string 'text'"))
            })?;
            sampling_text_block(text, MAX_SAMPLING_TEXT_CHARS, where_, false)
        }
        "image" => {
            let mime = sampling_bounded_id(
                object.get("mimeType"),
                128,
                "image 'mimeType'",
                where_,
                false,
            )?;
            let data = object.get("data").and_then(Value::as_str).ok_or_else(|| {
                SamplingRpcError::invalid(format!("{where_}: image block requires a string 'data'"))
            })?;
            if data.chars().count() > MAX_SAMPLING_IMAGE_DATA_CHARS {
                return Err(SamplingRpcError::invalid(format!(
                    "{where_}: image data exceeds the {MAX_SAMPLING_IMAGE_DATA_CHARS}-character cap"
                )));
            }
            Ok(json!({"type": "image", "data": data, "mimeType": mime}))
        }
        "toolUse" => {
            let id = sampling_bounded_id(object.get("id"), 256, "toolUse 'id'", where_, false)?;
            let name =
                sampling_bounded_id(object.get("name"), 512, "toolUse 'name'", where_, false)?;
            let input = sampling_tool_input(object, where_, false)?;
            Ok(json!({"type": "toolUse", "id": id, "name": name, "input": input}))
        }
        "toolResult" => {
            let tool_use_id = sampling_bounded_id(
                object.get("toolUseId"),
                256,
                "toolResult 'toolUseId'",
                where_,
                false,
            )?;
            let raw_blocks: Vec<Value> = match object.get("content") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::String(text)) => {
                    vec![json!({"type": "text", "text": text})]
                }
                Some(Value::Array(items)) => items.clone(),
                Some(_) => {
                    return Err(SamplingRpcError::invalid(format!(
                        "{where_}: toolResult 'content' must be an array of text blocks"
                    )));
                }
            };
            if raw_blocks.len() > MAX_SAMPLING_BLOCKS_PER_MESSAGE {
                return Err(SamplingRpcError::invalid(format!(
                    "{where_}: toolResult content exceeds {MAX_SAMPLING_BLOCKS_PER_MESSAGE} blocks"
                )));
            }
            let mut content = Vec::with_capacity(raw_blocks.len());
            for sub in &raw_blocks {
                let normalized = normalize_request_block(sub, where_)?;
                if normalized.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(SamplingRpcError::invalid(format!(
                        "{where_}: toolResult content blocks must be text blocks"
                    )));
                }
                content.push(normalized);
            }
            let mut result = json!({
                "type": "toolResult",
                "toolUseId": tool_use_id,
                "content": content,
            });
            if let Some(is_error) = object.get("isError").and_then(Value::as_bool) {
                result["isError"] = json!(is_error);
            }
            Ok(result)
        }
        other => Err(SamplingRpcError::invalid(format!(
            "{where_}: unsupported sampling content block type '{}'",
            super::mcp_notice_text(other)
        ))),
    }
}

/// Normalize the server's sampling messages for the host:
/// only `user`/`assistant` roles, bounded counts and blocks.
/// Nothing but these messages ever reaches the host — parent
/// transcript messages are structurally unreachable here.
fn normalize_sampling_messages(params: &Value) -> Result<Vec<Value>, SamplingRpcError> {
    let items = params
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            SamplingRpcError::invalid("sampling request requires a 'messages' array".to_string())
        })?;
    if items.is_empty() {
        return Err(SamplingRpcError::invalid(
            "sampling request 'messages' must not be empty".to_string(),
        ));
    }
    if items.len() > MAX_SAMPLING_MESSAGES {
        return Err(SamplingRpcError::invalid(format!(
            "sampling request has {} messages, exceeding the {MAX_SAMPLING_MESSAGES}-message cap",
            items.len()
        )));
    }
    let mut messages = Vec::with_capacity(items.len());
    for (index, message) in items.iter().enumerate() {
        let where_ = format!("sampling message {index}");
        let object = message
            .as_object()
            .ok_or_else(|| SamplingRpcError::invalid(format!("{where_} must be an object")))?;
        let role = object.get("role").and_then(Value::as_str).ok_or_else(|| {
            SamplingRpcError::invalid(format!("{where_} requires a string 'role'"))
        })?;
        if role != "user" && role != "assistant" {
            return Err(SamplingRpcError::invalid(format!(
                "{where_} has unsupported role '{}'; only 'user' and 'assistant' are allowed",
                super::mcp_notice_text(role)
            )));
        }
        let content = object
            .get("content")
            .ok_or_else(|| SamplingRpcError::invalid(format!("{where_} requires 'content'")))?;
        let raw_blocks: Vec<Value> = match content {
            Value::Array(blocks) => blocks.clone(),
            Value::Object(_) => vec![content.clone()],
            Value::String(text) => vec![json!({"type": "text", "text": text})],
            _ => {
                return Err(SamplingRpcError::invalid(format!(
                    "{where_}: 'content' must be a block, block array, or text"
                )));
            }
        };
        if raw_blocks.is_empty() {
            return Err(SamplingRpcError::invalid(format!(
                "{where_}: 'content' must not be empty"
            )));
        }
        if raw_blocks.len() > MAX_SAMPLING_BLOCKS_PER_MESSAGE {
            return Err(SamplingRpcError::invalid(format!(
                "{where_}: content exceeds {MAX_SAMPLING_BLOCKS_PER_MESSAGE} blocks"
            )));
        }
        let mut blocks = Vec::with_capacity(raw_blocks.len());
        for block in &raw_blocks {
            blocks.push(normalize_request_block(block, &where_)?);
        }
        messages.push(json!({"role": role, "content": blocks}));
    }
    Ok(messages)
}

/// Resolve the sampling model: the configured override wins,
/// else the first non-blank server hint. With a non-empty
/// allowlist, an unselected or disallowed model is a named
/// invalid-params error; with no allowlist an unselected
/// model forwards as `null` (the host's own route, D7c).
fn resolve_sampling_model(
    server_name: &str,
    params: &Value,
    settings: &McpSamplingSettings,
) -> Result<Option<String>, SamplingRpcError> {
    let resolved = settings.model.clone().or_else(|| {
        params
            .get("modelPreferences")
            .and_then(|preferences| preferences.get("hints"))
            .and_then(Value::as_array)
            .and_then(|hints| {
                hints
                    .iter()
                    .filter_map(|hint| hint.get("name").and_then(Value::as_str))
                    .map(|name| strip_text(name).trim().to_string())
                    .find(|name| !name.is_empty())
            })
    });
    if settings.allowed_models.is_empty() {
        return Ok(resolved);
    }
    let allowed = settings.allowed_models.join(", ");
    match resolved {
        None => Err(SamplingRpcError::invalid(format!(
            "no model selected for server '{server_name}' sampling request; allowed models: {allowed}"
        ))),
        Some(model) if !settings.allowed_models.contains(&model) => {
            Err(SamplingRpcError::invalid(format!(
                "model '{}' not allowed for server '{server_name}' sampling; allowed models: {allowed}",
                super::mcp_notice_text(&model)
            )))
        }
        Some(model) => Ok(Some(model)),
    }
}

/// Forwarded `maxTokens`: the server's request clamped to
/// `max_tokens_cap`; absent takes the cap; a non-positive or
/// fractional value is invalid.
fn sampling_max_tokens(params: &Value, cap: u64) -> Result<u64, SamplingRpcError> {
    match params.get("maxTokens").or_else(|| params.get("max_tokens")) {
        None | Some(Value::Null) => Ok(cap),
        Some(value) => {
            let requested = value
                .as_f64()
                .filter(|tokens| tokens.is_finite() && tokens.fract() == 0.0 && *tokens >= 1.0)
                .ok_or_else(|| {
                    SamplingRpcError::invalid(
                        "sampling request 'maxTokens' must be a positive integer".to_string(),
                    )
                })?;
            Ok((requested as u64).min(cap))
        }
    }
}

fn sampling_temperature(params: &Value) -> Result<Option<Value>, SamplingRpcError> {
    match params.get("temperature") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let temperature = value
                .as_f64()
                .filter(|t| t.is_finite() && (0.0..=2.0).contains(t))
                .ok_or_else(|| {
                    SamplingRpcError::invalid(
                        "sampling request 'temperature' must be a number between 0 and 2"
                            .to_string(),
                    )
                })?;
            Ok(Some(json!(temperature)))
        }
    }
}

fn sampling_stop_sequences(params: &Value) -> Result<Vec<Value>, SamplingRpcError> {
    match params.get("stopSequences") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(value) => {
            let items = value.as_array().ok_or_else(|| {
                SamplingRpcError::invalid(
                    "sampling request 'stopSequences' must be an array of strings".to_string(),
                )
            })?;
            if items.len() > 16 {
                return Err(SamplingRpcError::invalid(
                    "sampling request 'stopSequences' exceeds 16 entries".to_string(),
                ));
            }
            let mut stops = Vec::with_capacity(items.len());
            for item in items {
                let text = item.as_str().ok_or_else(|| {
                    SamplingRpcError::invalid(
                        "sampling request 'stopSequences' entries must be strings".to_string(),
                    )
                })?;
                let text = strip_text(text);
                if text.chars().count() > 1000 {
                    return Err(SamplingRpcError::invalid(
                        "sampling request 'stopSequences' entry exceeds 1000 characters"
                            .to_string(),
                    ));
                }
                if !text.is_empty() {
                    stops.push(json!(text));
                }
            }
            Ok(stops)
        }
    }
}

/// Server-requested tools normalized for the host (called
/// only when `expose_client_tools` is on): bounded names,
/// descriptions, and schemas; MCP-prefixed and bridge names
/// are excluded so a sampling round can never re-enter MCP
/// tool dispatch or the deferred catalogue bridge.
fn sampling_forwarded_tools(params: &Value) -> Result<Option<Vec<Value>>, SamplingRpcError> {
    let raw = match params.get("tools") {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };
    let items = raw.as_array().ok_or_else(|| {
        SamplingRpcError::invalid("sampling request 'tools' must be an array".to_string())
    })?;
    if items.len() > MAX_SAMPLING_TOOLS {
        return Err(SamplingRpcError::invalid(format!(
            "sampling request 'tools' exceeds {MAX_SAMPLING_TOOLS} entries"
        )));
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut tools = Vec::new();
    for item in items {
        let name = sampling_bounded_id(
            item.get("name"),
            512,
            "sampling tool 'name'",
            "sampling request",
            false,
        )?;
        if name.starts_with("mcp__")
            || matches!(name.as_str(), "tool_search" | "tool_describe" | "tool_call")
        {
            continue;
        }
        if !seen.insert(name.clone()) {
            continue;
        }
        let description = match item.get("description") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(text)) => {
                let text = strip_text(text);
                if text.chars().count() > 4000 {
                    return Err(SamplingRpcError::invalid(
                        "sampling tool 'description' exceeds 4000 characters".to_string(),
                    ));
                }
                text
            }
            Some(_) => {
                return Err(SamplingRpcError::invalid(
                    "sampling tool 'description' must be a string".to_string(),
                ));
            }
        };
        let schema = item
            .get("inputSchema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(json!({
            "name": name,
            "description": description,
            "parameters": super::normalize_mcp_schema(&schema),
        }));
    }
    Ok(Some(tools))
}

fn sampling_tool_choice(params: &Value) -> Result<Option<Value>, SamplingRpcError> {
    match params.get("toolChoice") {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let object = value.as_object().ok_or_else(|| {
                SamplingRpcError::invalid(
                    "sampling request 'toolChoice' must be an object".to_string(),
                )
            })?;
            match object.get("type").and_then(Value::as_str) {
                Some(kind @ ("auto" | "none" | "required")) => Ok(Some(json!({"type": kind}))),
                Some("tool") => {
                    let name = object
                        .get("name")
                        .or_else(|| object.get("tool").and_then(|tool| tool.get("name")))
                        .ok_or_else(|| {
                            SamplingRpcError::invalid(
                                "sampling request 'toolChoice' tool requires a 'name'".to_string(),
                            )
                        })?;
                    let name = sampling_bounded_id(
                        Some(name),
                        512,
                        "toolChoice 'name'",
                        "sampling request",
                        false,
                    )?;
                    Ok(Some(json!({"type": "tool", "name": name})))
                }
                _ => Err(SamplingRpcError::invalid(
                    "sampling request 'toolChoice' has an unsupported 'type'".to_string(),
                )),
            }
        }
    }
}

/// Monotonic-clock rate admission (upstream
/// `SamplingHandler._check_rate_limit`): timestamps older
/// than 60 seconds expire; at `max_rpm` admitted requests
/// the next one is a named quota error and never reaches
/// the host.
fn admit_sampling_rate(server_name: &str, access: &SamplingAccess) -> Result<(), SamplingRpcError> {
    let now = Instant::now();
    let mut rate = access.rate.lock().map_err(|_| {
        SamplingRpcError::host_failure("sampling rate limiter lock poisoned".to_string())
    })?;
    if let Some(cutoff) = now.checked_sub(Duration::from_secs(60)) {
        while rate.front().is_some_and(|stamp| *stamp <= cutoff) {
            rate.pop_front();
        }
    }
    if rate.len() >= access.settings.max_rpm as usize {
        return Err(SamplingRpcError::rate_limited(format!(
            "sampling rate limit exceeded for server '{server_name}' ({} requests/minute)",
            access.settings.max_rpm
        )));
    }
    rate.push_back(now);
    Ok(())
}

/// Validate the host reply and emit the protocol result:
/// role must be `assistant`, a non-empty bounded model is
/// required, content is bounded `text`/`toolUse` blocks,
/// finish reasons map to protocol stop values, tool replies
/// require exposed tools and consume a bounded round, and a
/// text reply resets the consecutive-round counter.
fn normalize_sampling_reply(
    server_name: &str,
    reply: &Value,
    access: &SamplingAccess,
) -> Result<Value, SamplingRpcError> {
    let where_ = "sampling host reply";
    let object = reply
        .as_object()
        .ok_or_else(|| SamplingRpcError::host_failure(format!("{where_} must be a JSON object")))?;
    let role = object.get("role").and_then(Value::as_str).unwrap_or("");
    if role != "assistant" {
        return Err(SamplingRpcError::host_failure(format!(
            "{where_} for server '{server_name}' must have role 'assistant' (got '{}')",
            super::mcp_notice_text(role)
        )));
    }
    let model = sampling_bounded_id(object.get("model"), 256, "'model'", where_, true)?;
    let content = object
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            SamplingRpcError::host_failure(format!("{where_} requires a 'content' array"))
        })?;
    if content.is_empty() {
        return Err(SamplingRpcError::host_failure(format!(
            "{where_}: 'content' must not be empty"
        )));
    }
    if content.len() > MAX_SAMPLING_TOOL_CALLS {
        return Err(SamplingRpcError::host_failure(format!(
            "{where_}: 'content' exceeds {MAX_SAMPLING_TOOL_CALLS} blocks"
        )));
    }
    let mut blocks = Vec::with_capacity(content.len());
    let mut has_tool_use = false;
    for block in content {
        let block_object = block.as_object().ok_or_else(|| {
            SamplingRpcError::host_failure(format!("{where_}: content block must be an object"))
        })?;
        let kind = block_object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("");
        match kind {
            "text" => {
                let text = block_object
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        SamplingRpcError::host_failure(format!(
                            "{where_}: text block requires a string 'text'"
                        ))
                    })?;
                blocks.push(sampling_text_block(
                    text,
                    MAX_SAMPLING_REPLY_TEXT_CHARS,
                    where_,
                    true,
                )?);
            }
            "toolUse" => {
                let id =
                    sampling_bounded_id(block_object.get("id"), 256, "toolUse 'id'", where_, true)?;
                let name = sampling_bounded_id(
                    block_object.get("name"),
                    512,
                    "toolUse 'name'",
                    where_,
                    true,
                )?;
                let input = sampling_tool_input(block_object, where_, true)?;
                has_tool_use = true;
                blocks.push(json!({"type": "toolUse", "id": id, "name": name, "input": input}));
            }
            other => {
                return Err(SamplingRpcError::host_failure(format!(
                    "{where_}: unsupported content block type '{}'",
                    super::mcp_notice_text(other)
                )));
            }
        }
    }
    let stop_reason = match object.get("stopReason").and_then(Value::as_str) {
        Some(explicit @ ("endTurn" | "maxTokens" | "toolUse")) => explicit.to_string(),
        Some(other) => {
            return Err(SamplingRpcError::host_failure(format!(
                "{where_}: unsupported 'stopReason' '{}'",
                super::mcp_notice_text(other)
            )));
        }
        None => match object.get("finishReason").and_then(Value::as_str) {
            Some("length" | "maxTokens") => "maxTokens".to_string(),
            Some("tool_calls" | "toolUse") => "toolUse".to_string(),
            // `stop`, `endTurn`, absent, and unknown finish
            // reasons all map to `endTurn` (upstream
            // `_STOP_REASON_MAP` default).
            _ => "endTurn".to_string(),
        },
    };
    let stop_reason = if has_tool_use {
        "toolUse".to_string()
    } else if stop_reason == "toolUse" {
        return Err(SamplingRpcError::host_failure(format!(
            "{where_}: 'stopReason' is 'toolUse' without toolUse content"
        )));
    } else {
        stop_reason
    };
    let mut rounds = access.tool_rounds.lock().map_err(|_| {
        SamplingRpcError::host_failure("sampling tool-round counter lock poisoned".to_string())
    })?;
    if has_tool_use {
        if !access.settings.expose_client_tools {
            return Err(SamplingRpcError::invalid(format!(
                "sampling host for server '{server_name}' returned tool calls but tools are not exposed (expose_client_tools is false)"
            )));
        }
        *rounds += 1;
        if access.settings.max_tool_rounds == 0 || *rounds > access.settings.max_tool_rounds {
            *rounds = 0;
            return Err(SamplingRpcError::invalid(
                if access.settings.max_tool_rounds == 0 {
                    format!(
                        "sampling tool loops disabled for server '{server_name}' (max_tool_rounds=0)"
                    )
                } else {
                    format!(
                        "sampling tool loop limit exceeded for server '{server_name}' (max {} rounds)",
                        access.settings.max_tool_rounds
                    )
                },
            ));
        }
    } else {
        *rounds = 0;
    }
    Ok(json!({
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stopReason": stop_reason,
    }))
}

/// Handle one `sampling/createMessage` params object against
/// the per-call snapshot and return the protocol result
/// (`role`/`model`/`content`/`stopReason`) or a named
/// JSON-RPC failure. Order mirrors upstream admission —
/// deadline, monotonic rate limit, model, then bounded
/// message/option validation — and only a normalized request
/// built exclusively from the server's own fields reaches
/// the host.
pub(crate) fn handle_sampling(
    server_name: &str,
    params: &Value,
    access: &SamplingAccess,
    rpc_deadline: Instant,
) -> Result<Value, SamplingRpcError> {
    let settings = &access.settings;
    let effective_deadline = rpc_deadline.min(Instant::now() + settings.timeout);
    if Instant::now() >= effective_deadline {
        return Err(SamplingRpcError::host_failure(format!(
            "sampling deadline exceeded for server '{server_name}' before the host call"
        )));
    }
    admit_sampling_rate(server_name, access)?;
    if !params.is_object() {
        return Err(SamplingRpcError::invalid(format!(
            "sampling request for server '{server_name}' must be a JSON object"
        )));
    }
    let model = resolve_sampling_model(server_name, params, settings)?;
    let messages = normalize_sampling_messages(params)?;
    let system_prompt = match params.get("systemPrompt") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let text = value.as_str().ok_or_else(|| {
                SamplingRpcError::invalid(
                    "sampling request 'systemPrompt' must be a string".to_string(),
                )
            })?;
            let text = strip_text(text);
            if text.chars().count() > MAX_SAMPLING_TEXT_CHARS {
                return Err(SamplingRpcError::invalid(format!(
                    "sampling request 'systemPrompt' exceeds {MAX_SAMPLING_TEXT_CHARS} characters"
                )));
            }
            if text.trim().is_empty() {
                None
            } else {
                Some(text)
            }
        }
    };
    let max_tokens = sampling_max_tokens(params, settings.max_tokens_cap)?;
    let temperature = sampling_temperature(params)?;
    let stop_sequences = sampling_stop_sequences(params)?;
    let (tools, tool_choice) = if settings.expose_client_tools {
        let tools = sampling_forwarded_tools(params)?;
        let tool_choice = sampling_tool_choice(params)?;
        if tool_choice.is_some() && tools.as_ref().is_none_or(|tools| tools.is_empty()) {
            return Err(SamplingRpcError::invalid(
                "sampling request 'toolChoice' requires forwarded 'tools'".to_string(),
            ));
        }
        (tools, tool_choice)
    } else {
        (None, None)
    };

    let mut request = Map::new();
    request.insert("messages".to_string(), Value::Array(messages));
    if let Some(system_prompt) = system_prompt {
        request.insert("systemPrompt".to_string(), json!(system_prompt));
    }
    request.insert("maxTokens".to_string(), json!(max_tokens));
    request.insert(
        "model".to_string(),
        model.map_or(Value::Null, |model| json!(model)),
    );
    if let Some(temperature) = temperature {
        request.insert("temperature".to_string(), temperature);
    }
    if !stop_sequences.is_empty() {
        request.insert("stopSequences".to_string(), Value::Array(stop_sequences));
    }
    if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
        request.insert("tools".to_string(), Value::Array(tools));
    }
    if let Some(tool_choice) = tool_choice {
        request.insert("toolChoice".to_string(), tool_choice);
    }

    let host = access.host.as_ref().ok_or_else(|| {
        SamplingRpcError::host_failure(format!(
            "no sampling host bound for server '{server_name}' (headless); sampling unavailable"
        ))
    })?;
    let reply = match host.sample(Value::Object(request), effective_deadline) {
        Ok(reply) => reply,
        Err(detail) => {
            return Err(SamplingRpcError::host_failure(
                if Instant::now() >= effective_deadline {
                    format!(
                        "sampling deadline exceeded for server '{server_name}'; late host failure discarded"
                    )
                } else {
                    format!(
                        "sampling host for server '{server_name}' failed: {}",
                        sampling_error_detail(&detail)
                    )
                },
            ));
        }
    };
    if Instant::now() >= effective_deadline {
        return Err(SamplingRpcError::host_failure(format!(
            "sampling deadline exceeded for server '{server_name}'; late host reply discarded"
        )));
    }
    normalize_sampling_reply(server_name, &reply, access)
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
        sample_replies: Mutex<VecDeque<Result<Value, String>>>,
        sample_calls: Mutex<Vec<Value>>,
    }

    impl QueueHost {
        fn new(replies: Vec<Result<Value, String>>) -> Arc<Self> {
            Self::with_samples(replies, Vec::new())
        }

        fn with_samples(
            replies: Vec<Result<Value, String>>,
            sample_replies: Vec<Result<Value, String>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                replies: Mutex::new(replies.into()),
                calls: Mutex::new(Vec::new()),
                sample_replies: Mutex::new(sample_replies.into()),
                sample_calls: Mutex::new(Vec::new()),
            })
        }

        fn fixed(reply: Value) -> Arc<Self> {
            Self::new(vec![Ok(reply)])
        }

        fn call_count(&self) -> usize {
            self.calls.lock().expect("calls lock").len()
        }

        fn sample_call_count(&self) -> usize {
            self.sample_calls.lock().expect("sample calls lock").len()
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

        fn sample(&self, request: Value, _deadline: Instant) -> Result<Value, String> {
            self.sample_calls
                .lock()
                .expect("sample calls lock")
                .push(request);
            self.sample_replies
                .lock()
                .expect("sample replies lock")
                .pop_front()
                .unwrap_or_else(|| Err("no canned sampling reply".to_string()))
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

    fn sampling_settings() -> McpSamplingSettings {
        McpSamplingSettings {
            enabled: true,
            max_rpm: 10,
            timeout: Duration::from_secs(30),
            max_tokens_cap: 4096,
            max_tool_rounds: 5,
            expose_client_tools: false,
            model: None,
            allowed_models: Vec::new(),
        }
    }

    fn text_reply(text: &str, finish: &str) -> Value {
        json!({
            "role": "assistant",
            "model": "allowed-model",
            "content": [{"type": "text", "text": text}],
            "finishReason": finish,
        })
    }

    fn sampling_params() -> Value {
        json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "maxTokens": 9999,
            "modelPreferences": {"hints": [{"name": "allowed-model"}]},
        })
    }

    /// D7b: output tokens are capped at `max_tokens_cap`, the
    /// monotonic-clock rate limit rejects past `max_rpm` without
    /// reaching the host, a disallowed model and an unselected
    /// model (with a non-empty allowlist) are named -32602
    /// errors, and a configured model override wins over hints.
    #[test]
    fn mcp_sampling_bounds_tokens_rates_and_models() {
        let settings = McpSamplingSettings {
            max_rpm: 2,
            max_tokens_cap: 100,
            allowed_models: vec!["allowed-model".to_string()],
            ..sampling_settings()
        };
        let ok_reply = || Ok(text_reply("ok", "stop"));
        let host = QueueHost::with_samples(vec![], vec![ok_reply(), ok_reply(), ok_reply()]);
        let access = SamplingAccess::new(Some(host.clone()), settings.clone());
        let params = sampling_params();

        let first = handle_sampling("srv", &params, &access, far_deadline())
            .expect("first sampling succeeds");
        assert_eq!(first["stopReason"], json!("endTurn"));
        let shown = host.sample_calls.lock().expect("sample calls")[0].clone();
        assert_eq!(
            shown["maxTokens"],
            json!(100),
            "output tokens capped: {shown}"
        );
        assert_eq!(shown["model"], json!("allowed-model"));

        handle_sampling("srv", &params, &access, far_deadline()).expect("second sampling succeeds");
        let err = handle_sampling("srv", &params, &access, far_deadline())
            .expect_err("third sampling exceeds max_rpm");
        assert_eq!(err.code, -32000);
        assert!(
            err.message.contains("rate limit"),
            "quota error names the cause: {}",
            err.message
        );
        assert_eq!(
            host.sample_call_count(),
            2,
            "rejected request never reaches host"
        );

        let host2 = QueueHost::with_samples(vec![], vec![ok_reply()]);
        let access2 = SamplingAccess::new(Some(host2.clone()), settings.clone());
        let evil = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "maxTokens": 10,
            "modelPreferences": {"hints": [{"name": "evil-model"}]},
        });
        let err = handle_sampling("srv", &evil, &access2, far_deadline())
            .expect_err("disallowed model rejected");
        assert_eq!(err.code, -32602);
        assert!(
            err.message.contains("not allowed"),
            "model error names the cause: {}",
            err.message
        );
        assert_eq!(host2.sample_call_count(), 0);

        let no_model = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "maxTokens": 10,
        });
        let err = handle_sampling("srv", &no_model, &access2, far_deadline())
            .expect_err("unselected model rejected while allowlist is set");
        assert_eq!(err.code, -32602);
        assert!(
            err.message.contains("no model selected"),
            "unselected model is named: {}",
            err.message
        );
        assert_eq!(host2.sample_call_count(), 0);

        // A configured model override wins over the server hint.
        let mut override_settings = settings.clone();
        override_settings.model = Some("allowed-model".to_string());
        let host3 = QueueHost::with_samples(vec![], vec![ok_reply()]);
        let access3 = SamplingAccess::new(Some(host3.clone()), override_settings);
        handle_sampling("srv", &evil, &access3, far_deadline())
            .expect("override model is selected");
        let shown3 = host3.sample_calls.lock().expect("sample calls")[0].clone();
        assert_eq!(
            shown3["model"],
            json!("allowed-model"),
            "override wins: {shown3}"
        );
    }

    /// D7b: the host receives only the bounded server-supplied
    /// messages and allowed options — never parent messages,
    /// credentials, metadata, or implicit tools. Server tools are
    /// stripped while `expose_client_tools` is false, and invalid
    /// roles or content blocks are -32602 before the host call.
    #[test]
    fn mcp_sampling_owns_only_server_messages() {
        let mut settings = sampling_settings();
        settings.max_tokens_cap = 50;
        let host = QueueHost::with_samples(vec![], vec![Ok(text_reply("ok", "stop"))]);
        let access = SamplingAccess::new(Some(host.clone()), settings);
        let params = json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": " hello\u{200b} "}]},
                {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
            ],
            "systemPrompt": " sys\u{200b}prompt ",
            "temperature": 0.5,
            "stopSequences": ["END"],
            "maxTokens": 20,
            "modelPreferences": {"hints": [{"name": "any-model"}]},
            "tools": [{"name": "lookup", "description": "d",
                       "inputSchema": {"type": "object", "properties": {}}}],
            "toolChoice": {"type": "required"},
            "metadata": {"secret": "drop-me"},
            "includeContext": "all",
        });
        let reply =
            handle_sampling("srv", &params, &access, far_deadline()).expect("sampling succeeds");
        assert_eq!(reply["content"][0]["text"], json!("ok"));
        let shown = host.sample_calls.lock().expect("sample calls")[0].clone();
        assert_eq!(
            shown["messages"],
            json!([
                {"role": "user", "content": [{"type": "text", "text": " hello "}]},
                {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
            ]),
            "only the server's own messages, normalized: {shown}"
        );
        assert_eq!(shown["systemPrompt"], json!(" sysprompt "));
        assert_eq!(shown["maxTokens"], json!(20), "under-cap request unchanged");
        assert_eq!(shown["temperature"], json!(0.5));
        assert_eq!(shown["stopSequences"], json!(["END"]));
        assert!(
            shown.get("tools").is_none(),
            "tools stripped when not exposed: {shown}"
        );
        assert!(
            shown.get("toolChoice").is_none(),
            "toolChoice stripped with tools"
        );
        assert!(
            shown.get("metadata").is_none(),
            "server metadata never forwarded"
        );
        assert!(shown.get("includeContext").is_none());
        for key in shown.as_object().expect("request object").keys() {
            assert!(
                [
                    "messages",
                    "systemPrompt",
                    "maxTokens",
                    "model",
                    "temperature",
                    "stopSequences",
                    "tools",
                    "toolChoice"
                ]
                .contains(&key.as_str()),
                "unexpected forwarded key {key:?}: {shown}"
            );
        }

        let bad_role = json!({
            "messages": [{"role": "system", "content": [{"type": "text", "text": "evil"}]}],
            "maxTokens": 10,
        });
        let err = handle_sampling("srv", &bad_role, &access, far_deadline())
            .expect_err("system role in messages rejected");
        assert_eq!(err.code, -32602);
        assert!(
            err.message.contains("role"),
            "role error named: {}",
            err.message
        );

        let bad_block = json!({
            "messages": [{"role": "user", "content": [{"type": "audio", "data": "AAEC"}]}],
            "maxTokens": 10,
        });
        let err = handle_sampling("srv", &bad_block, &access, far_deadline())
            .expect_err("unsupported block rejected");
        assert_eq!(err.code, -32602);
        assert!(
            err.message.contains("unsupported"),
            "block error named: {}",
            err.message
        );
        assert_eq!(
            host.sample_call_count(),
            1,
            "invalid requests never reach host"
        );
    }

    /// D7b: provider finish reasons map to protocol stop values
    /// (`stop`/`length`/`tool_calls` → `endTurn`/`maxTokens`/
    /// `toolUse`, unknown → `endTurn`), consecutive tool rounds
    /// are bounded by `max_tool_rounds` and reset by a text
    /// reply, tool replies require exposed tools, the reply
    /// role is validated, and an expired deadline never calls
    /// the host.
    #[test]
    fn mcp_sampling_stop_reason_uses_protocol_values() {
        let base = McpSamplingSettings {
            max_rpm: 100,
            expose_client_tools: true,
            ..sampling_settings()
        };
        let params = json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "maxTokens": 50,
            "tools": [{"name": "lookup", "description": "d",
                       "inputSchema": {"type": "object", "properties": {}}}],
        });
        let access_for = |reply: Value, settings: McpSamplingSettings| {
            let host = QueueHost::with_samples(vec![], vec![Ok(reply)]);
            SamplingAccess::new(Some(host), settings)
        };

        let stopped = handle_sampling(
            "srv",
            &params,
            &access_for(text_reply("a", "stop"), base.clone()),
            far_deadline(),
        )
        .expect("stop reply");
        assert_eq!(stopped["stopReason"], json!("endTurn"));

        let truncated = handle_sampling(
            "srv",
            &params,
            &access_for(text_reply("a", "length"), base.clone()),
            far_deadline(),
        )
        .expect("length reply");
        assert_eq!(truncated["stopReason"], json!("maxTokens"));

        let tool_reply = json!({
            "role": "assistant",
            "model": "allowed-model",
            "content": [{"type": "toolUse", "id": "c1", "name": "lookup", "input": {"q": 1}}],
            "finishReason": "tool_calls",
        });
        let used = handle_sampling(
            "srv",
            &params,
            &access_for(tool_reply.clone(), base.clone()),
            far_deadline(),
        )
        .expect("tool reply");
        assert_eq!(used["stopReason"], json!("toolUse"));
        assert_eq!(used["content"][0]["name"], json!("lookup"));

        let unknown = handle_sampling(
            "srv",
            &params,
            &access_for(text_reply("a", "mystery"), base.clone()),
            far_deadline(),
        )
        .expect("unknown finish falls back");
        assert_eq!(unknown["stopReason"], json!("endTurn"));

        // Tool rounds: one consecutive round allowed, the next
        // rejected; a text reply resets the counter.
        let mut one_round = base.clone();
        one_round.max_tool_rounds = 1;
        let host = QueueHost::with_samples(
            vec![],
            vec![
                Ok(tool_reply.clone()),
                Ok(tool_reply.clone()),
                Ok(text_reply("done", "stop")),
                Ok(tool_reply.clone()),
            ],
        );
        let access = SamplingAccess::new(Some(host.clone()), one_round);
        handle_sampling("srv", &params, &access, far_deadline()).expect("first tool round");
        let err = handle_sampling("srv", &params, &access, far_deadline())
            .expect_err("second consecutive tool round exceeds the bound");
        assert_eq!(err.code, -32602);
        assert!(
            err.message.contains("round"),
            "round bound is named: {}",
            err.message
        );
        handle_sampling("srv", &params, &access, far_deadline())
            .expect("text reply resets the round counter");
        handle_sampling("srv", &params, &access, far_deadline())
            .expect("tool round allowed again after reset");

        // Tool replies are refused while tools are not exposed.
        let mut unexposed = base.clone();
        unexposed.expose_client_tools = false;
        let err = handle_sampling(
            "srv",
            &params,
            &access_for(tool_reply, unexposed),
            far_deadline(),
        )
        .expect_err("tool reply without exposed tools rejected");
        assert_eq!(err.code, -32602);
        assert!(
            err.message.contains("not exposed"),
            "tool gate is named: {}",
            err.message
        );

        // The reply role must be the assistant.
        let mut wrong_role = text_reply("a", "stop");
        wrong_role["role"] = json!("user");
        let err = handle_sampling(
            "srv",
            &params,
            &access_for(wrong_role, base.clone()),
            far_deadline(),
        )
        .expect_err("non-assistant reply role rejected");
        assert_eq!(err.code, -32603);
        assert!(
            err.message.contains("role"),
            "reply role named: {}",
            err.message
        );

        // An already-expired deadline never reaches the host.
        let host = QueueHost::with_samples(vec![], vec![Ok(text_reply("a", "stop"))]);
        let access = SamplingAccess::new(Some(host.clone()), base);
        let past = Instant::now() - Duration::from_secs(1);
        let err =
            handle_sampling("srv", &params, &access, past).expect_err("expired deadline rejected");
        assert!(
            err.message.contains("deadline"),
            "deadline is named: {}",
            err.message
        );
        assert_eq!(
            host.sample_call_count(),
            0,
            "host never called past deadline"
        );
    }
}
