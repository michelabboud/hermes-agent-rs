//! OpenAI Responses (Codex) wire transport over `reqwest`.
//!
//! Wire semantics ported from Python `agent/transports/codex.py` +
//! `agent/codex_responses_adapter.py` (`_chat_messages_to_responses_input`,
//! `_responses_tools`, `_normalize_codex_response`, and the raw-event
//! assembler in `agent/codex_runtime.py`), trimmed to what the frozen
//! [`NormalizedRequest`](crate::NormalizedRequest) contract can express:
//!
//! - Request body is `{model, instructions, input, store: false[, tools,
//!   tool_choice: "auto", parallel_tool_calls: true][, max_output_tokens]
//!   [, stream: true]}`. `instructions` comes from a leading system
//!   message when present (Python `build_kwargs` extraction), falling
//!   back to Python's default agent identity. `tools` is omitted when
//!   empty (the SDK iterates it without a None guard).
//! - Input conversion: user/assistant turns become `message` items
//!   (typed `input_text`/`output_text` parts for list content),
//!   assistant `tool_calls` become `function_call` items, tool-role
//!   messages become `function_call_output` items. Encrypted
//!   `reasoning` items stored on an assistant turn replay verbatim
//!   (ids and provenance fields stripped, duplicates dropped,
//!   `compaction` checkpoints skipped because this port never sends
//!   `context_management`), as do stored `codex_message_items`.
//!   Non-first system/developer messages are skipped, as in Python.
//! - Reserved tool names are aliased per endpoint host
//!   (`hermes_<name>`, `_2` suffix on collision) for opencode.ai,
//!   api.perplexity.ai, and the `tool_search` namespace hosts
//!   (api.openai.com / chatgpt.com / xAI), and mapped back on the
//!   response — aliases Python emits for exactly those hosts. The
//!   per-request alias map is applied inside the same call, so no
//!   shared transport state is needed. xAI's native-`web_search` swap
//!   needs a live web-backend probe and is not ported.
//! - Non-streaming answers fold `output[]` items: `message` text
//!   (`output_text` and `refusal` parts) joins per Python's scan,
//!   commentary/analysis phases route away from the answer text,
//!   `function_call`/`custom_tool_call` items become tool calls, and
//!   `reasoning`/`compaction` items are tolerated and skipped (they
//!   carry no frozen field). Status folds completed->stop,
//!   incomplete->length (or content_filter), failed/cancelled ->
//!   provider error; a response whose only signal is a commentary
//!   phase or incomplete items finishes `incomplete`, as in Python.
//!   Empty output falls back to `output_text`, then to the
//!   incomplete/content_filter terminal, else `InvalidResponse`.
//! - Streaming parses raw Responses SSE events by hand
//!   (`response.output_item.added/done`, `output_text.delta`,
//!   `refusal.delta`, `function_call_arguments.delta/done`,
//!   `response.completed/incomplete/failed`), mirroring the Python
//!   `_CodexResponseAssembler` fold into the frozen event vocabulary.
//!   Reasoning deltas have no frozen event and are dropped. The
//!   terminal frame's `response.output` is never read — output items
//!   come from item events, as in Python (the SDK helper crashes on
//!   `output: null`).
//! - Call-id clamping uses truncation at the API's 64-char cap
//!   instead of Python's sha256 surrogate (both sides of a replayed
//!   pair clamp identically, which is the property that matters), and
//!   the no-id fallback hash is FNV-1a instead of sha256. Prompt-cache
//!   keys, reasoning effort fields, and session headers need request
//!   fields the frozen contract does not carry and stay with the
//!   agent layer.

use std::collections::{HashMap, HashSet};

use futures::StreamExt;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};

use crate::sse::parse_arguments;
use crate::tool_history::{MISSING_TOOL_RESULT, normalize_tool_calls};
use crate::types::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport, TransportError,
};

/// Python `prompt_builder.DEFAULT_AGENT_IDENTITY`, verbatim.
const DEFAULT_AGENT_IDENTITY: &str = "You are Hermes Agent, built by Nous Research. Be direct: match the length of your reply to the weight of the ask — a one-line question gets a one-line answer, and finished work gets a short report of what changed, what's verified, and what's left, never a replay of the process. No filler (\"Great question,\" \"I'd be happy to\"), no restating the request back, no re-summarizing what you already said, no narrating tool calls the user can see. Plain claims over adjectives; when unsure, say so plainly. Agree because it's right, not because the user said it. Depth is earned — give it when the user asks for detail, teaches, or the stakes demand it, not by default.";

const MAX_ITEM_ID_LENGTH: usize = 64;
const ASSISTANT_IMAGE_PLACEHOLDER: &str = "[Assistant image omitted during replay]";

/// Configuration for [`CodexTransport`].
///
/// `Debug` is hand-written so the API key can never leak through logs.
#[derive(Clone)]
pub struct CodexConfig {
    /// API root, with or without trailing slash, e.g.
    /// `https://api.openai.com/v1`. A value already ending in
    /// `/responses` is used as the endpoint verbatim.
    pub base_url: String,
    /// Bearer key, when the endpoint requires one.
    pub api_key: Option<SecretString>,
    /// Model used when a request's model is empty.
    pub default_model: Option<String>,
    /// `max_output_tokens` override. `None` omits the field (Python
    /// sends it only when a per-request cap is configured).
    pub max_output_tokens: Option<u64>,
}

impl std::fmt::Debug for CodexConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("default_model", &self.default_model)
            .field("max_output_tokens", &self.max_output_tokens)
            .finish()
    }
}

impl CodexConfig {
    /// Config with an explicit base URL and optional key/default model.
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<SecretString>,
        default_model: Option<String>,
    ) -> Self {
        CodexConfig {
            base_url: base_url.into(),
            api_key,
            default_model,
            max_output_tokens: None,
        }
    }

    /// Attach a `max_output_tokens` cap.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u64) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Responses endpoint URL for this config.
    pub fn endpoint(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/responses") {
            base.to_string()
        } else {
            format!("{base}/responses")
        }
    }
}

/// `Transport` for OpenAI Responses (Codex) endpoints.
pub struct CodexTransport {
    client: reqwest::Client,
    config: CodexConfig,
}

impl std::fmt::Debug for CodexTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexTransport")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl CodexTransport {
    /// Build with a default `reqwest` client (rustls).
    pub fn new(config: CodexConfig) -> Self {
        CodexTransport {
            client: reqwest::Client::new(),
            config,
        }
    }

    /// Build with a caller-provided client (timeouts, proxies).
    pub fn with_client(config: CodexConfig, client: reqwest::Client) -> Self {
        CodexTransport { client, config }
    }

    /// Borrow the config (key stays redacted in its `Debug`).
    pub fn config(&self) -> &CodexConfig {
        &self.config
    }

    fn resolve_model(&self, req: &NormalizedRequest) -> Result<String, TransportError> {
        if !req.model.trim().is_empty() {
            return Ok(req.model.clone());
        }
        match self
            .config
            .default_model
            .as_deref()
            .filter(|m| !m.trim().is_empty())
        {
            Some(model) => Ok(model.to_string()),
            None => Err(TransportError::InvalidResponse(
                "empty model and no configured default_model".into(),
            )),
        }
    }

    /// Encode a Responses request and its wire-name-to-tool-name aliases
    /// without sending it.
    pub fn build_wire(
        &self,
        req: &NormalizedRequest,
        stream: bool,
    ) -> Result<(Value, HashMap<String, String>), TransportError> {
        let model = self.resolve_model(req)?;
        let mut instructions = String::new();
        let mut payload: &[Value] = &req.messages;
        if let Some(first) = req.messages.first()
            && first.get("role").and_then(Value::as_str) == Some("system")
        {
            instructions = crate::sse::flatten_text(first.get("content").unwrap_or(&Value::Null))
                .trim()
                .to_string();
            payload = &req.messages[1..];
        }
        if instructions.is_empty() {
            instructions = DEFAULT_AGENT_IDENTITY.to_string();
        }
        let input = convert_messages(&normalize_tool_calls(payload))?;
        let converted_tools = convert_tools(&req.tools);
        let (response_tools, aliases) = alias_wire_tools(converted_tools, &self.config.base_url);
        let mut body = json!({
            "model": model,
            "instructions": instructions,
            "input": input,
            "store": false,
        });
        if !response_tools.is_empty() {
            body["tools"] = Value::Array(response_tools);
            body["tool_choice"] = json!("auto");
            body["parallel_tool_calls"] = json!(true);
        }
        // Per-request cap wins over config; `temperature` is never
        // emitted on the Responses wire (upstream strips it on the
        // official route, `agent/transports/codex.py`).
        if let Some(cap) = req
            .max_tokens
            .map(u64::from)
            .or(self.config.max_output_tokens)
        {
            body["max_output_tokens"] = json!(cap);
        }
        if let Some(effort) = &req.reasoning_effort {
            body["reasoning"] = if effort == "none" {
                json!({"effort": "none"})
            } else {
                json!({"effort": effort, "summary": "auto"})
            };
        }
        if let Some(tier) = &req.service_tier
            && !tier.is_empty()
        {
            body["service_tier"] = json!(tier);
        }
        if stream {
            body["stream"] = json!(true);
        }
        Ok((body, aliases))
    }

    fn post(&self, body: Value) -> reqwest::RequestBuilder {
        let mut request = self
            .client
            .post(self.config.endpoint())
            .header(reqwest::header::ACCEPT, "application/json")
            .json(&body);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key.expose_secret());
        }
        request
    }
}

/// Lowercased hostname of a base URL (scheme, port, and path stripped).
pub(crate) fn hostname_of(base_url: &str) -> String {
    let after_scheme = base_url
        .split_once("://")
        .map_or(base_url, |(_, rest)| rest);
    let host = after_scheme
        .split(['/', ':', '?', '#'])
        .next()
        .unwrap_or("");
    host.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_lowercase()
}

const OPENCODE_RESERVED: [&str; 2] = ["web_search", "search_files"];
const PERPLEXITY_RESERVED: [&str; 5] = [
    "web_search",
    "search_files",
    "fetch_url",
    "people_search",
    "finance_search",
];
const TOOL_SEARCH_RESERVED: [&str; 1] = ["tool_search"];

/// Python `_alias_wire_tools` host arms (xAI native web-search swap
/// excluded; see module docs). Returns `(tools, {alias: original})`.
fn alias_wire_tools(tools: Vec<Value>, base_url: &str) -> (Vec<Value>, HashMap<String, String>) {
    let host = hostname_of(base_url);
    let mut reserved: Vec<&str> = Vec::new();
    if host == "opencode.ai" {
        reserved.extend(OPENCODE_RESERVED);
    }
    if host == "api.perplexity.ai" {
        reserved.extend(PERPLEXITY_RESERVED);
    }
    if [
        "api.openai.com",
        "chatgpt.com",
        "api.x.ai",
        "cli-chat-proxy.grok.com",
    ]
    .contains(&host.as_str())
    {
        reserved.extend(TOOL_SEARCH_RESERVED);
    }
    if reserved.is_empty() || tools.is_empty() {
        return (tools, HashMap::new());
    }
    let mut taken: HashSet<String> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let mut aliases: HashMap<String, String> = HashMap::new();
    let mut rewritten = Vec::with_capacity(tools.len());
    for tool in tools {
        let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
        if !reserved.contains(&name) {
            rewritten.push(tool);
            continue;
        }
        let base = format!("hermes_{name}");
        let mut alias = base.clone();
        let mut suffix = 2u32;
        while taken.contains(&alias) {
            alias = format!("{base}_{suffix}");
            suffix += 1;
        }
        taken.insert(alias.clone());
        aliases.insert(alias.clone(), name.to_string());
        let mut renamed = tool;
        renamed["name"] = json!(alias);
        rewritten.push(renamed);
    }
    (rewritten, aliases)
}

/// Python `_responses_tools`: chat tool schemas -> Responses function
/// definitions. Blank names are skipped; `strict` is honored only
/// when it is a real bool.
fn convert_tools(tools: &[Value]) -> Vec<Value> {
    let mut converted = Vec::new();
    for item in tools {
        let empty = serde_json::Map::new();
        let fn_obj = item
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
        if name.trim().is_empty() {
            continue;
        }
        let strict = fn_obj
            .get("strict")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let parameters = fn_obj
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        converted.push(json!({
            "type": "function",
            "name": name,
            "description": fn_obj.get("description").and_then(Value::as_str).unwrap_or(""),
            "strict": strict,
            "parameters": parameters,
        }));
    }
    converted
}

/// Python `_clamp_responses_call_id` property (not the sha256
/// surrogate): both sides of a replayed pair clamp identically.
fn clamp_call_id(call_id: &str) -> String {
    if call_id.chars().count() <= MAX_ITEM_ID_LENGTH {
        call_id.to_string()
    } else {
        call_id.chars().take(MAX_ITEM_ID_LENGTH).collect()
    }
}

/// Python `deterministic_call_id` shape with an FNV-1a hash instead
/// of sha256 (fallback ids only need stability within this port).
fn deterministic_call_id(fn_name: &str, arguments: &str, index: usize) -> String {
    let seed = format!("{fn_name}:{arguments}:{index}");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in seed.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("call_{hash:012x}")
}

/// Split a stored `call|fc` tool id into (call_id, response_item_id).
fn split_responses_tool_id(raw: &Value) -> (Option<String>, Option<String>) {
    let value = raw.as_str().unwrap_or("").trim();
    if value.is_empty() {
        return (None, None);
    }
    if let Some((call, fc)) = value.split_once('|') {
        let call = call.trim();
        let fc = fc.trim();
        return (
            (!call.is_empty()).then(|| call.to_string()),
            (!fc.is_empty()).then(|| fc.to_string()),
        );
    }
    if let Some(suffix) = value.strip_prefix("fc_")
        && !suffix.is_empty()
    {
        return (None, Some(value.to_string()));
    }
    (Some(value.to_string()), None)
}

/// Python `_resolve_call_id` (canonicalize_fc = true for replay).
fn resolve_call_id(
    raw_call_id: Option<&Value>,
    raw_item_id: Option<&Value>,
    fn_name: &str,
    arguments: &str,
    index: usize,
) -> String {
    let (embedded_call, embedded_fc) = match raw_item_id {
        Some(v) => split_responses_tool_id(v),
        None => (None, None),
    };
    let mut call_id = raw_call_id
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(embedded_call);
    if call_id.is_none()
        && let Some(fc) = &embedded_fc
        && fc.len() > 3
    {
        call_id = Some(format!("call_{}", &fc[3..]));
    }
    call_id.unwrap_or_else(|| deterministic_call_id(fn_name, arguments, index))
}

/// Per-request wire ids for replayed tool pairs (Python
/// `_WireCallIds`): repeat occurrences get `_dup<n>` so strict
/// validators never see duplicate call ids.
#[derive(Default)]
struct WireCallIds {
    seen: HashSet<String>,
    pending: Vec<(String, String)>,
}

impl WireCallIds {
    fn for_call(&mut self, call_id: &str) -> String {
        let base = clamp_call_id(call_id);
        let mut wire = base.clone();
        let mut index = 1;
        while !self.seen.insert(wire.clone()) {
            let suffix = format!("_dup{index}");
            let prefix: String = base
                .chars()
                .take(MAX_ITEM_ID_LENGTH - suffix.len())
                .collect();
            wire = format!("{prefix}{suffix}");
            index += 1;
        }
        self.pending.push((call_id.to_owned(), wire.clone()));
        wire
    }

    fn for_output(&mut self, call_id: &str) -> Option<String> {
        let index = self.pending.iter().position(|(id, _)| id == call_id)?;
        Some(self.pending.remove(index).1)
    }

    fn finish_batch(&mut self, items: &mut Vec<Value>) {
        items.extend(self.pending.drain(..).map(|(_, id)| {
            json!({"type": "function_call_output", "call_id": id, "output": MISSING_TOOL_RESULT})
        }));
    }
}

fn part_type(part: &Value) -> String {
    part.get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase()
}

fn text_type_for(role: &str) -> &'static str {
    if role == "assistant" {
        "output_text"
    } else {
        "input_text"
    }
}

/// Python `_input_image_part` (no rasterizer in this port): assistant
/// images become a text placeholder; user images become
/// `input_image` parts; empty URLs drop; unsupported inline subtypes
/// become a placeholder text part.
fn input_image_part(part: &Value, role: &str) -> Option<Value> {
    if role == "assistant" {
        return Some(json!({
            "type": "output_text",
            "text": ASSISTANT_IMAGE_PLACEHOLDER,
        }));
    }
    let (mut url, mut detail) = match part.get("image_url") {
        Some(Value::Object(m)) => (
            m.get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            m.get("detail").and_then(Value::as_str).map(str::to_string),
        ),
        Some(Value::String(s)) => (s.clone(), None),
        _ => (String::new(), None),
    };
    if detail.is_none() {
        detail = part
            .get("detail")
            .and_then(Value::as_str)
            .map(str::to_string);
    }
    if url.trim().is_empty() {
        return None;
    }
    if let Some(mime) = unsupported_data_mime(&url) {
        return Some(json!({
            "type": "input_text",
            "text": format!("[image omitted: {mime} is not a supported image format]"),
        }));
    }
    let _ = &mut url;
    let mut image = json!({"type": "input_image", "image_url": url});
    if let Some(detail) = detail.filter(|d| !d.trim().is_empty()) {
        image["detail"] = json!(detail.trim());
    }
    Some(image)
}

/// Inline media subtype the Responses API rejects, if the URL is a
/// data URL with an unsupported image mime. SVG takes the placeholder
/// here (Python rasterizes it when a rasterizer is installed).
fn unsupported_data_mime(url: &str) -> Option<String> {
    let rest = url.strip_prefix("data:")?;
    let mime = rest.split(';').next().unwrap_or("").trim().to_lowercase();
    if mime.is_empty() {
        return None;
    }
    const SUPPORTED: [&str; 5] = [
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "image/jpg",
    ];
    if mime.starts_with("image/") && !SUPPORTED.contains(&mime.as_str()) {
        Some(mime)
    } else {
        None
    }
}

/// Python `_chat_content_to_responses_parts`: chat content parts ->
/// Responses parts ([] unless the content is a list). Video parts
/// fail closed with `InvalidResponse` (Python raises ValueError).
fn content_to_parts(content: &Value, role: &str) -> Result<Vec<Value>, TransportError> {
    let Some(parts) = content.as_array() else {
        return Ok(Vec::new());
    };
    for part in parts {
        if part.is_object()
            && ["video", "video_url", "input_video"].contains(&part_type(part).as_str())
        {
            return Err(TransportError::InvalidResponse(format!(
                "Codex Responses does not support {} input; use a video-capable provider.",
                part_type(part)
            )));
        }
    }
    let text_type = text_type_for(role);
    let mut converted = Vec::new();
    for part in parts {
        match part {
            Value::String(s) => {
                if !s.is_empty() {
                    converted.push(json!({"type": text_type, "text": s}));
                }
            }
            Value::Object(_) => {
                let ptype = part_type(part);
                if ["text", "input_text", "output_text"].contains(&ptype.as_str()) {
                    if let Some(text) = part.get("text").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        converted.push(json!({"type": text_type, "text": text}));
                    }
                } else if ["image_url", "input_image"].contains(&ptype.as_str())
                    && let Some(image) = input_image_part(part, role)
                {
                    converted.push(image);
                }
            }
            _ => {}
        }
    }
    Ok(converted)
}

/// Python `_tool_output_items`: a tool-role message -> one
/// `function_call_output` item ([] when unpairable).
fn tool_output_items(
    msg: &Value,
    wire_ids: &mut WireCallIds,
) -> Result<Vec<Value>, TransportError> {
    let raw_id = msg.get("tool_call_id").cloned().unwrap_or(Value::Null);
    let (call_part, fc_part) = split_responses_tool_id(&raw_id);
    let mut call_id = call_part;
    if call_id.is_none()
        && let Some(fc) = &fc_part
        && fc.len() > 3
    {
        call_id = Some(format!("call_{}", &fc[3..]));
    }
    if call_id.is_none() {
        call_id = raw_id
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
    }
    let Some(wire_call_id) = call_id.and_then(|id| wire_ids.for_output(&id)) else {
        return Ok(Vec::new());
    };
    let content = msg.get("content").cloned().unwrap_or(Value::Null);
    let output: Value = if content.is_array() {
        let parts = content_to_parts(&content, "user")?;
        if parts.is_empty() {
            Value::String(String::new())
        } else {
            Value::Array(parts)
        }
    } else {
        match &content {
            Value::String(s) => Value::String(s.clone()),
            Value::Null => Value::String(String::new()),
            other => Value::String(other.to_string()),
        }
    };
    Ok(vec![json!({
        "type": "function_call_output",
        "call_id": wire_call_id,
        "output": output,
    })])
}

/// Stored replay position: explicit `_codex_output_index` wins;
/// legacy reasoning/message items sort first (-1), legacy tool calls
/// last (+inf), mirroring Python `_ReplayItem.from_stored`.
fn replay_position(raw: &Value, legacy: f64) -> f64 {
    match raw.get("_codex_output_index") {
        Some(Value::Number(n)) if n.as_i64().is_some_and(|i| i >= 0) => {
            n.as_f64().unwrap_or(legacy)
        }
        _ => legacy,
    }
}

/// Python `_normalize_responses_message_status`.
fn normalize_message_status(value: Option<&Value>) -> String {
    let normalized = value
        .and_then(Value::as_str)
        .map(|s| s.trim().to_lowercase().replace(['-', ' '], "_"));
    match normalized.as_deref() {
        Some("completed" | "incomplete" | "in_progress") => normalized.unwrap(),
        _ => "completed".to_string(),
    }
}

/// Python `_chat_messages_to_responses_input` (issuer guards,
/// native-compaction pruning, and developer-instruction rewriting
/// omitted; see module docs). Returns input items in wire order.
fn convert_messages(messages: &[Value]) -> Result<Vec<Value>, TransportError> {
    let mut items: Vec<Value> = Vec::new();
    let mut seen_item_ids: HashSet<String> = HashSet::new();
    let mut wire_ids = WireCallIds::default();
    for msg in messages {
        if !msg.is_object() {
            continue;
        }
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool" {
            items.extend(tool_output_items(msg, &mut wire_ids)?);
            continue;
        }
        wire_ids.finish_batch(&mut items);
        if role != "user" && role != "assistant" {
            continue;
        }
        let content = msg.get("content").cloned().unwrap_or(Value::Null);
        let content_parts = content_to_parts(&content, role)?;
        let text_type = text_type_for(role);
        let content_text = if content.is_array() {
            content_parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some(text_type))
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<String>()
        } else {
            content.as_str().unwrap_or("").to_string()
        };
        if role == "user" {
            let wire_content = if !content_parts.is_empty() {
                Value::Array(content_parts)
            } else {
                Value::String(content_text)
            };
            items.push(json!({"type": "message", "role": "user", "content": wire_content}));
            continue;
        }
        // Assistant: reasoning replay + message replay + fallback +
        // function_call items, ordered by stored output position.
        let mut replay: Vec<(f64, usize, Value)> = Vec::new();
        let mut seq = 0usize;
        let mut has_encrypted_reasoning = false;
        if let Some(reasoning) = msg.get("codex_reasoning_items").and_then(Value::as_array) {
            for ri in reasoning {
                let encrypted = ri
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if encrypted.is_empty() {
                    continue;
                }
                has_encrypted_reasoning = true;
                let item_id = ri.get("id").and_then(Value::as_str).unwrap_or("");
                if !item_id.is_empty() && seen_item_ids.contains(item_id) {
                    continue;
                }
                if ri.get("type").and_then(Value::as_str) == Some("compaction") {
                    continue;
                }
                let mut wire = ri.as_object().cloned().unwrap_or_default();
                wire.remove("id");
                wire.remove("_issuer_kind");
                wire.remove("_issuer_model");
                wire.remove("_codex_output_index");
                if !item_id.is_empty() {
                    seen_item_ids.insert(item_id.to_string());
                }
                replay.push((replay_position(ri, -1.0), seq, Value::Object(wire)));
                seq += 1;
            }
        }
        let reasoning_trimmed = msg
            .get("codex_reasoning_trimmed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let linked_to_reasoning = reasoning_trimmed || has_encrypted_reasoning;
        let mut message_items: Vec<Value> = Vec::new();
        if let Some(stored) = msg.get("codex_message_items").and_then(Value::as_array) {
            for raw_item in stored {
                if raw_item.get("type").and_then(Value::as_str) != Some("message")
                    || raw_item.get("role").and_then(Value::as_str) != Some("assistant")
                {
                    continue;
                }
                let mut parts: Vec<Value> = Vec::new();
                if let Some(raw_parts) = raw_item.get("content").and_then(Value::as_array) {
                    for part in raw_parts {
                        if ["output_text", "text"].contains(&part_type(part).as_str()) {
                            parts.push(json!({
                                "type": "output_text",
                                "text": part.get("text").and_then(Value::as_str).unwrap_or(""),
                            }));
                        }
                    }
                }
                if parts.is_empty() {
                    continue;
                }
                let mut item = json!({
                    "type": "message",
                    "role": "assistant",
                    "status": normalize_message_status(raw_item.get("status")),
                    "content": parts,
                });
                let keep_id = !linked_to_reasoning
                    && raw_item
                        .get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| {
                            !id.trim().is_empty() && id.trim().chars().count() <= MAX_ITEM_ID_LENGTH
                        });
                if keep_id {
                    item["id"] = raw_item["id"].clone();
                }
                if let Some(phase) = raw_item
                    .get("phase")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    item["phase"] = json!(phase);
                }
                replay.push((replay_position(raw_item, -1.0), seq, item.clone()));
                seq += 1;
                message_items.push(item);
            }
        }
        let mut tool_items: Vec<Value> = Vec::new();
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in calls {
                if !tc.is_object() {
                    continue;
                }
                let fn_name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if fn_name.trim().is_empty() {
                    continue;
                }
                let arguments = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                let index = items.len() + replay.len() + tool_items.len();
                let call_id =
                    resolve_call_id(tc.get("call_id"), tc.get("id"), fn_name, arguments, index);
                let wire_call_id = wire_ids.for_call(&call_id);
                let item = json!({
                    "type": "function_call",
                    "call_id": wire_call_id,
                    "name": fn_name,
                    "arguments": arguments,
                });
                replay.push((replay_position(tc, f64::INFINITY), seq, item.clone()));
                seq += 1;
                tool_items.push(item);
            }
        }
        // Fallback follower message (Python): needed when emitting
        // from plain content, or a blank spacer before tool calls.
        let has_text = !content_parts.is_empty() || !content_text.trim().is_empty();
        let needs_follower = has_text
            || message_items.is_empty() && (has_encrypted_reasoning || tool_items.is_empty());
        if message_items.is_empty() && needs_follower {
            let follower: Value = if has_text && !content_parts.is_empty() {
                Value::Array(content_parts.clone())
            } else if has_text {
                Value::String(content_text.clone())
            } else {
                Value::String(" ".to_string())
            };
            let mut follower_item = json!({
                "type": "message",
                "role": "assistant",
                "content": follower,
            });
            if let Some(phase) = msg
                .get("phase")
                .and_then(Value::as_str)
                .map(str::to_lowercase)
                .filter(|p| p == "commentary" || p == "final_answer")
            {
                follower_item["phase"] = json!(phase);
            }
            let before_calls = replay
                .iter()
                .position(|(_, _, item)| {
                    item.get("type").and_then(Value::as_str) == Some("function_call")
                })
                .unwrap_or(replay.len());
            let position = replay
                .get(before_calls.saturating_sub(1))
                .map_or(-1.0, |(pos, _, _)| *pos);
            replay.insert(before_calls, (position, seq, follower_item));
        }
        replay.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        items.extend(replay.into_iter().map(|(_, _, item)| item));
    }
    wire_ids.finish_batch(&mut items);
    Ok(items)
}

fn lower_opt(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
}

/// Python `_format_responses_error`: `"<code>: <message>"` when both
/// are present, else whichever exists, else a status default.
fn format_responses_error(error_obj: Option<&Value>, status: &str) -> String {
    let field = |name: &str| -> String {
        error_obj
            .and_then(|e| e.get(name))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string()
    };
    let code = field("code");
    let message = field("message");
    if !code.is_empty() && !message.is_empty() {
        format!("{code}: {message}")
    } else if !message.is_empty() {
        message
    } else if !code.is_empty() {
        code
    } else {
        match error_obj {
            Some(v) if !v.is_null() => v.to_string(),
            _ => format!("Responses API returned status '{status}'"),
        }
    }
}

/// Python `ResponsesApiTransport._STOP_REASON_MAP` plus the
/// queued/in_progress spellings Python folds to `incomplete`.
fn map_response_status(status: &str) -> String {
    match status {
        "completed" => "stop".to_string(),
        "incomplete" => "length".to_string(),
        "failed" | "cancelled" => "stop".to_string(),
        "queued" | "in_progress" => "incomplete".to_string(),
        _ => "stop".to_string(),
    }
}

const INCOMPLETE_STATUSES: [&str; 3] = ["queued", "in_progress", "incomplete"];

/// Python `_response_tool_call` (function_call / custom_tool_call):
/// resolve the call id, parse arguments, un-alias the name.
fn response_tool_call(
    item: &Value,
    item_type: &str,
    index: usize,
    aliases: &HashMap<String, String>,
) -> ToolCallReq {
    let name = item.get("name").and_then(Value::as_str).unwrap_or("");
    let args_field = if item_type == "custom_tool_call" {
        "input"
    } else {
        "arguments"
    };
    let arguments_raw = item.get(args_field).cloned().unwrap_or_else(|| json!("{}"));
    let arguments_text = match &arguments_raw {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let call_id = resolve_call_id(
        item.get("call_id"),
        item.get("id"),
        name,
        &arguments_text,
        index,
    );
    // resolve_call_id canonicalizes fc ids; Python's response path
    // does not (canonicalize_fc=False) but keeps an explicit call_id
    // or an embedded `call|fc` call part either way. An fc_-only id
    // resolves deterministically there; mirror that here.
    let call_id = if item
        .get("call_id")
        .and_then(Value::as_str)
        .is_none_or(|s| s.trim().is_empty())
        && item
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| id.starts_with("fc_") && !id.contains('|'))
    {
        deterministic_call_id(name, &arguments_text, index)
    } else {
        call_id
    };
    let unaliased = aliases.get(name).map_or(name.to_string(), Clone::clone);
    ToolCallReq {
        id: call_id,
        name: unaliased,
        arguments: parse_arguments(&arguments_text),
    }
}

/// Parse a non-streaming Responses JSON body.
pub(crate) fn parse_complete_body(
    body: &Value,
    aliases: &HashMap<String, String>,
) -> Result<NormalizedResponse, TransportError> {
    if body.get("type").and_then(Value::as_str) == Some("error")
        || body.get("error").is_some_and(|e| !e.is_null())
    {
        let status = lower_opt(body.get("status")).unwrap_or_default();
        return Err(TransportError::Provider(format_responses_error(
            body.get("error"),
            &status,
        )));
    }
    let status = lower_opt(body.get("status"));
    if matches!(status.as_deref(), Some("failed" | "cancelled")) {
        return Err(TransportError::Provider(format_responses_error(
            body.get("error"),
            status.as_deref().unwrap_or(""),
        )));
    }
    let incomplete_reason = lower_opt(body.get("incomplete_details").and_then(|d| d.get("reason")));
    let incomplete_content_filter = status.as_deref() == Some("incomplete")
        && incomplete_reason.as_deref() == Some("content_filter");
    let usage = body.get("usage").filter(|v| !v.is_null()).cloned();
    let output = body.get("output").and_then(Value::as_array);
    let empty_output = output.is_none_or(|o| o.is_empty());
    if empty_output {
        if let Some(out_text) = body.get("output_text").and_then(Value::as_str)
            && !out_text.trim().is_empty()
        {
            return Ok(NormalizedResponse {
                text: out_text.trim().to_string(),
                tool_calls: Vec::new(),
                finish_reason: status.as_ref().map(|s| map_response_status(s)),
                usage,
            });
        }
        if incomplete_content_filter {
            return Ok(NormalizedResponse {
                text: String::new(),
                tool_calls: Vec::new(),
                finish_reason: Some("content_filter".to_string()),
                usage,
            });
        }
        return Err(TransportError::InvalidResponse(
            "Responses API returned no output items".into(),
        ));
    }
    let output = output.unwrap();
    let mut content_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<ToolCallReq> = Vec::new();
    let mut has_incomplete_items = status
        .as_deref()
        .is_some_and(|s| INCOMPLETE_STATUSES.contains(&s));
    let mut saw_commentary_phase = false;
    let mut saw_final_answer_phase = false;
    for item in output {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        let item_status = lower_opt(item.get("status"));
        if item_status
            .as_deref()
            .is_some_and(|s| INCOMPLETE_STATUSES.contains(&s))
        {
            has_incomplete_items = true;
        }
        match item_type {
            "message" => {
                let phase = lower_opt(item.get("phase"));
                let is_commentary = matches!(phase.as_deref(), Some("commentary" | "analysis"));
                saw_commentary_phase = saw_commentary_phase || is_commentary;
                saw_final_answer_phase = saw_final_answer_phase
                    || matches!(phase.as_deref(), Some("final_answer" | "final"));
                let mut texts: Vec<String> = Vec::new();
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    for part in parts {
                        let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                        let text = if ptype == "refusal" {
                            part.get("refusal").and_then(Value::as_str)
                        } else if ["output_text", "text"].contains(&ptype) {
                            part.get("text").and_then(Value::as_str)
                        } else {
                            None
                        };
                        if let Some(text) = text {
                            texts.push(text.to_string());
                        }
                    }
                }
                if texts.iter().all(|t| t.is_empty()) {
                    continue;
                }
                let joined = texts.concat();
                let trimmed = joined.trim();
                if !trimmed.is_empty() && !is_commentary {
                    content_parts.push(trimmed.to_string());
                }
            }
            "function_call" => {
                if item_status
                    .as_deref()
                    .is_some_and(|s| INCOMPLETE_STATUSES.contains(&s))
                {
                    continue;
                }
                tool_calls.push(response_tool_call(
                    item,
                    "function_call",
                    tool_calls.len(),
                    aliases,
                ));
            }
            "custom_tool_call" => {
                tool_calls.push(response_tool_call(
                    item,
                    "custom_tool_call",
                    tool_calls.len(),
                    aliases,
                ));
            }
            // reasoning / compaction / unknown items: tolerated and
            // skipped (no frozen field carries them).
            _ => {}
        }
    }
    let finish_reason = if !tool_calls.is_empty() {
        Some("tool_calls".to_string())
    } else if incomplete_content_filter {
        Some("content_filter".to_string())
    } else if (has_incomplete_items || saw_commentary_phase) && !saw_final_answer_phase {
        status.as_ref().map(|_| "incomplete".to_string())
    } else {
        status.as_ref().map(|s| map_response_status(s))
    };
    Ok(NormalizedResponse {
        text: content_parts.join("\n").trim().to_string(),
        tool_calls,
        finish_reason,
        usage,
    })
}

#[async_trait::async_trait]
impl Transport for CodexTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        let (body, aliases) = self.build_wire(req, false)?;
        let resp = self
            .post(body)
            .send()
            .await
            .map_err(|e| TransportError::Transport(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = crate::client::error_body(resp, self.config.api_key.as_ref()).await;
            return Err(TransportError::Provider(format!("HTTP {status}: {detail}")));
        }
        let text = resp
            .text()
            .await
            .map_err(|e| TransportError::Transport(e.to_string()))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| TransportError::InvalidResponse(format!("non-JSON response body: {e}")))?;
        parse_complete_body(&value, &aliases)
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let (body, aliases) = self.build_wire(req, true)?;
        let resp = self
            .post(body)
            .send()
            .await
            .map_err(|e| TransportError::Transport(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = crate::client::error_body(resp, self.config.api_key.as_ref()).await;
            return Err(TransportError::Provider(format!("HTTP {status}: {detail}")));
        }
        let mut acc = CodexStreamAccumulator::new(aliases);
        let mut events = Vec::new();
        let mut byte_stream = resp.bytes_stream();
        while let Some(chunk) = byte_stream.next().await {
            let chunk = chunk.map_err(|e| TransportError::Transport(e.to_string()))?;
            events.extend(acc.push_bytes(&chunk));
        }
        events.extend(acc.finish());
        if let Some(err) = acc.stream_error() {
            return Err(TransportError::Provider(err.to_string()));
        }
        Ok(events)
    }
}

/// One streamed function call (announced by `output_item.added`,
/// confirmed by `output_item.done`).
#[derive(Debug, Default)]
struct CodexCallSlot {
    item_id: String,
    call_id: String,
    name: String,
    arg_parts: Vec<String>,
    done_arguments: Option<String>,
    notified: bool,
}

impl CodexCallSlot {
    fn event_id(&self) -> String {
        if !self.call_id.is_empty() {
            self.call_id.clone()
        } else {
            self.item_id.clone()
        }
    }

    fn joined_arguments(&self) -> String {
        match &self.done_arguments {
            Some(args) => args.clone(),
            None => self.arg_parts.concat(),
        }
    }
}

/// Incremental Responses SSE parser + accumulator.
///
/// Feed arbitrary byte chunks with [`push_bytes`](Self::push_bytes),
/// then [`finish`](Self::finish) at EOF. Terminal frames
/// (`response.completed/incomplete/failed`) emit the terminal
/// `Finish` exactly once; EOF without one also emits `Finish` (with
/// `None` when no terminal status was seen).
#[derive(Debug)]
pub struct CodexStreamAccumulator {
    byte_buf: Vec<u8>,
    pending_data: String,
    pending_event: Option<String>,
    slots: Vec<CodexCallSlot>,
    by_item_id: HashMap<String, usize>,
    by_output_index: HashMap<i64, usize>,
    item_phases: HashMap<String, String>,
    active_phase: Option<String>,
    text_parts: Vec<String>,
    usage: Option<Value>,
    stream_error: Option<String>,
    skipped_lines: usize,
    finish_emitted: bool,
    terminal_status: Option<String>,
    terminal_incomplete_reason: Option<String>,
    aliases: HashMap<String, String>,
}

impl CodexStreamAccumulator {
    /// Empty accumulator with no tool-name aliases.
    pub fn new(aliases: HashMap<String, String>) -> Self {
        CodexStreamAccumulator {
            byte_buf: Vec::new(),
            pending_data: String::new(),
            pending_event: None,
            slots: Vec::new(),
            by_item_id: HashMap::new(),
            by_output_index: HashMap::new(),
            item_phases: HashMap::new(),
            active_phase: None,
            text_parts: Vec::new(),
            usage: None,
            stream_error: None,
            skipped_lines: 0,
            finish_emitted: false,
            terminal_status: None,
            terminal_incomplete_reason: None,
            aliases,
        }
    }

    /// Feed one arbitrary byte chunk; returns events completed by it.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        self.byte_buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(pos) = self.byte_buf.iter().position(|b| *b == b'\n') {
            let line_bytes: Vec<u8> = self.byte_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches('\n').trim_end_matches('\r');
            events.extend(self.process_line(line));
            if self.finish_emitted {
                self.byte_buf.clear();
                break;
            }
        }
        events
    }

    /// Flush at EOF: dispatch a held frame, then emit the terminal
    /// `Finish` if no terminal frame did. Idempotent.
    pub fn finish(&mut self) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        let mut events = Vec::new();
        if !self.byte_buf.is_empty() {
            let line = String::from_utf8_lossy(&self.byte_buf).into_owned();
            self.byte_buf.clear();
            let line = line.trim_end_matches('\r');
            events.extend(self.process_line(line));
        }
        events.extend(self.dispatch_pending());
        events.extend(self.emit_finish());
        events
    }

    fn computed_finish_reason(&self) -> Option<String> {
        if self.slots.iter().any(|s| !s.name.is_empty()) {
            return Some("tool_calls".to_string());
        }
        match self.terminal_status.as_deref() {
            Some("incomplete")
                if self.terminal_incomplete_reason.as_deref() == Some("content_filter") =>
            {
                Some("content_filter".to_string())
            }
            Some(status) => Some(map_response_status(status)),
            None => None,
        }
    }

    fn emit_finish(&mut self) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        self.finish_emitted = true;
        vec![NormalizedEvent::Finish {
            reason: self.computed_finish_reason(),
        }]
    }

    /// Finish reason from the events seen so far.
    pub fn finish_reason(&self) -> Option<String> {
        self.computed_finish_reason()
    }

    /// Usage from the terminal frame, when seen.
    pub fn usage(&self) -> Option<&Value> {
        self.usage.as_ref()
    }

    /// First provider stream error summary, if any frame carried one.
    pub fn stream_error(&self) -> Option<&str> {
        self.stream_error.as_deref()
    }

    /// Count of malformed frames dropped.
    pub fn skipped_lines(&self) -> usize {
        self.skipped_lines
    }

    /// Assemble the accumulated stream into a [`NormalizedResponse`].
    /// Tool names are un-aliased with this request's alias map.
    pub fn response(&self) -> NormalizedResponse {
        let mut tool_calls = Vec::new();
        for slot in &self.slots {
            if slot.name.is_empty() {
                continue;
            }
            let name = self
                .aliases
                .get(&slot.name)
                .cloned()
                .unwrap_or_else(|| slot.name.clone());
            tool_calls.push(ToolCallReq {
                id: slot.event_id(),
                name,
                arguments: parse_arguments(&slot.joined_arguments()),
            });
        }
        NormalizedResponse {
            text: self.text_parts.concat(),
            tool_calls,
            finish_reason: self.computed_finish_reason(),
            usage: self.usage.clone(),
        }
    }

    fn process_line(&mut self, line: &str) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        if line.is_empty() {
            return self.dispatch_pending();
        }
        if line.starts_with(':') {
            return Vec::new();
        }
        let (field, value) = match line.find(':') {
            Some(pos) => (line[..pos].trim().to_lowercase(), &line[pos + 1..]),
            None => (line.trim().to_lowercase(), ""),
        };
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field.as_str() {
            "data" => {
                if !self.pending_data.is_empty() {
                    self.pending_data.push('\n');
                }
                self.pending_data.push_str(value);
                Vec::new()
            }
            "event" => {
                self.pending_event = Some(value.trim().to_string());
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn dispatch_pending(&mut self) -> Vec<NormalizedEvent> {
        if self.pending_data.trim().is_empty() {
            self.pending_data.clear();
            self.pending_event = None;
            return Vec::new();
        }
        let data = std::mem::take(&mut self.pending_data);
        let event_name = self.pending_event.take();
        let payload: Value = match serde_json::from_str::<Value>(data.trim()) {
            Ok(v) if v.is_object() => v,
            _ => {
                self.skipped_lines += 1;
                return Vec::new();
            }
        };
        self.handle_payload(&payload, event_name.as_deref())
    }

    fn slot_index(&mut self, item_id: &str, output_index: Option<i64>) -> usize {
        if !item_id.is_empty()
            && let Some(&idx) = self.by_item_id.get(item_id)
        {
            return idx;
        }
        if let Some(oi) = output_index
            && let Some(&idx) = self.by_output_index.get(&oi)
        {
            return idx;
        }
        let idx = self.slots.len();
        self.slots.push(CodexCallSlot {
            item_id: item_id.to_string(),
            ..Default::default()
        });
        if !item_id.is_empty() {
            self.by_item_id.insert(item_id.to_string(), idx);
        }
        if let Some(oi) = output_index {
            self.by_output_index.insert(oi, idx);
        }
        idx
    }

    fn note_call_identity(&mut self, idx: usize, item: &Value, events: &mut Vec<NormalizedEvent>) {
        let slot = &mut self.slots[idx];
        if let Some(call_id) = item.get("call_id").and_then(Value::as_str)
            && !call_id.is_empty()
        {
            slot.call_id = call_id.to_string();
        }
        if let Some(name) = item.get("name").and_then(Value::as_str)
            && !name.is_empty()
        {
            slot.name = name.to_string();
        }
        if !slot.name.is_empty() && !slot.notified {
            slot.notified = true;
            events.push(NormalizedEvent::ToolCallStarted {
                id: slot.event_id(),
                name: slot.name.clone(),
            });
        }
    }

    fn handle_payload(
        &mut self,
        payload: &Value,
        event_name: Option<&str>,
    ) -> Vec<NormalizedEvent> {
        let mut events = Vec::new();
        let event_type = payload
            .get("type")
            .and_then(Value::as_str)
            .or(event_name)
            .unwrap_or("")
            .to_string();
        if event_type == "error" {
            if self.stream_error.is_none() {
                let nested = payload.get("error");
                let source = nested.unwrap_or(payload);
                let summary = format_responses_error(Some(source), "");
                self.stream_error = Some(summary);
            }
            return events;
        }
        let item_id = payload
            .get("item_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let output_index = payload.get("output_index").and_then(Value::as_i64);
        match event_type.as_str() {
            "response.output_item.added" => {
                let item = payload.get("item").cloned().unwrap_or(Value::Null);
                let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                if itype == "message" {
                    let phase = lower_opt(item.get("phase"));
                    self.active_phase = phase.clone();
                    let id = item.get("id").and_then(Value::as_str).unwrap_or("");
                    if !id.is_empty()
                        && let Some(phase) = phase
                    {
                        self.item_phases.insert(id.to_string(), phase);
                    }
                } else {
                    self.active_phase = None;
                }
                if itype.contains("function_call") {
                    let id = item.get("id").and_then(Value::as_str).unwrap_or("");
                    let idx = self.slot_index(id, output_index);
                    if let Some(args) = item.get("arguments").and_then(Value::as_str)
                        && !args.is_empty()
                        && self.slots[idx].arg_parts.is_empty()
                    {
                        self.slots[idx].arg_parts.push(args.to_string());
                    }
                    self.note_call_identity(idx, &item, &mut events);
                }
            }
            "response.output_text.delta" | "response.text.delta" => {
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty() {
                    let phase = self
                        .item_phases
                        .get(&item_id)
                        .cloned()
                        .or_else(|| self.active_phase.clone());
                    if !matches!(phase.as_deref(), Some("commentary" | "analysis")) {
                        self.text_parts.push(delta.to_string());
                        events.push(NormalizedEvent::TextDelta(delta.to_string()));
                    }
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty() {
                    events.push(NormalizedEvent::ReasoningDelta(delta.to_string()));
                }
            }
            "response.refusal.delta" => {
                // Python's assembler treats refusal deltas as answer text.
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty() {
                    self.text_parts.push(delta.to_string());
                    events.push(NormalizedEvent::TextDelta(delta.to_string()));
                }
            }
            "response.function_call_arguments.delta" => {
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty() {
                    let idx = self.slot_index(&item_id, output_index);
                    self.slots[idx].arg_parts.push(delta.to_string());
                    let event_id = self.slots[idx].event_id();
                    events.push(NormalizedEvent::ToolCallArgsDelta {
                        id: event_id,
                        fragment: delta.to_string(),
                    });
                }
            }
            "response.function_call_arguments.done" => {
                let idx = self.slot_index(&item_id, output_index);
                if let Some(args) = payload.get("arguments").and_then(Value::as_str) {
                    self.slots[idx].done_arguments = Some(args.to_string());
                }
            }
            "response.output_item.done" => {
                let item = payload.get("item").cloned().unwrap_or(Value::Null);
                let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                if itype.contains("function_call") {
                    let id = item.get("id").and_then(Value::as_str).unwrap_or("");
                    let idx = self.slot_index(id, output_index);
                    let was_notified = self.slots[idx].notified;
                    let had_args = !self.slots[idx].arg_parts.is_empty()
                        || self.slots[idx].done_arguments.is_some();
                    self.note_call_identity(idx, &item, &mut events);
                    let args_field = if itype == "custom_tool_call" {
                        "input"
                    } else {
                        "arguments"
                    };
                    let done_args = item
                        .get(args_field)
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let slot = &mut self.slots[idx];
                    if !done_args.is_empty() {
                        if !was_notified && !had_args {
                            events.push(NormalizedEvent::ToolCallArgsDelta {
                                id: slot.event_id(),
                                fragment: done_args.clone(),
                            });
                        }
                        slot.done_arguments = Some(done_args);
                    }
                }
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                let resp = payload.get("response").cloned().unwrap_or(Value::Null);
                let status = lower_opt(resp.get("status"))
                    .unwrap_or_else(|| event_type.trim_start_matches("response.").to_string());
                self.terminal_incomplete_reason =
                    lower_opt(resp.get("incomplete_details").and_then(|d| d.get("reason")));
                if let Some(usage) = resp.get("usage").filter(|v| !v.is_null()) {
                    self.usage = Some(usage.clone());
                }
                self.terminal_status = Some(status.clone());
                if status == "failed" && self.stream_error.is_none() {
                    self.stream_error = Some(format_responses_error(resp.get("error"), &status));
                }
                events.extend(self.emit_finish());
            }
            // reasoning deltas, lifecycle frames, unknown events: no
            // frozen event (reasoning has no normalized channel here).
            _ => {}
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transport() -> CodexTransport {
        CodexTransport::new(CodexConfig::new(
            "https://api.openai.com/v1",
            Some(SecretString::from("unit-test-key")),
            Some("gpt-5-codex".into()),
        ))
    }

    #[test]
    fn build_wire_reasoning_and_tier() {
        let transport = transport();
        let base = NormalizedRequest::new("gpt-5-codex", sample_messages());
        let (body, _) = transport.build_wire(&base, false).unwrap();
        assert!(body.get("reasoning").is_none(), "{body}");
        assert!(body.get("service_tier").is_none(), "{body}");
        let req = base
            .clone()
            .with_reasoning_effort(Some("high".into()))
            .with_service_tier(Some("priority".into()));
        let (body, _) = transport.build_wire(&req, false).unwrap();
        assert_eq!(body["reasoning"]["effort"], "high");
        assert_eq!(body["reasoning"]["summary"], "auto");
        assert_eq!(body["service_tier"], "priority");
        let req = base.with_reasoning_effort(Some("none".into()));
        let (body, _) = transport.build_wire(&req, false).unwrap();
        assert_eq!(body["reasoning"]["effort"], "none");
    }

    #[test]
    fn build_wire_request_max_tokens_overrides_config() {
        let transport = transport();
        let base = NormalizedRequest::new("gpt-5-codex", sample_messages());
        let (body, _) = transport.build_wire(&base, false).unwrap();
        assert!(body.get("max_output_tokens").is_none(), "{body}");
        assert!(body.get("temperature").is_none(), "{body}");
        let req = base.clone().with_max_tokens(Some(16));
        let (body, _) = transport.build_wire(&req, false).unwrap();
        assert_eq!(body["max_output_tokens"], json!(16));
        let capped = CodexTransport::new(
            CodexConfig::new(
                "https://chatgpt.com/backend-api/codex",
                None,
                Some("gpt-5-codex".into()),
            )
            .with_max_output_tokens(999),
        );
        let (body, _) = capped.build_wire(&base, false).unwrap();
        assert_eq!(body["max_output_tokens"], json!(999));
        let (body, _) = capped.build_wire(&req, false).unwrap();
        assert_eq!(
            body["max_output_tokens"],
            json!(16),
            "request wins over config"
        );
        // Temperature is never emitted on the Responses wire.
        let req = base.with_temperature(Some(0.0));
        let (body, _) = transport.build_wire(&req, false).unwrap();
        assert!(body.get("temperature").is_none(), "{body}");
    }

    #[test]
    fn endpoint_shapes() {
        let cfg = |u: &str| CodexConfig::new(u, None, None).endpoint();
        assert_eq!(
            cfg("https://api.openai.com/v1"),
            "https://api.openai.com/v1/responses"
        );
        assert_eq!(
            cfg("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/responses"
        );
        assert_eq!(
            cfg("http://127.0.0.1:0/v1/responses"),
            "http://127.0.0.1:0/v1/responses"
        );
    }

    #[test]
    fn config_debug_redacts_key() {
        let cfg = CodexConfig::new(
            "https://example.invalid/v1",
            Some(SecretString::from("sekret-value")),
            None,
        );
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("sekret-value"), "{rendered}");
        assert!(rendered.contains("redacted"));
    }

    fn sample_messages() -> Vec<Value> {
        vec![
            json!({"role": "system", "content": "Be terse."}),
            json!({"role": "user", "content": "read the file"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_01",
                    "type": "function",
                    "function": {"name": "file_read", "arguments": "{\"path\": \"/tmp/x.txt\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_01", "content": "file body"}),
            json!({"role": "user", "content": "thanks"}),
        ]
    }

    fn sample_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "file_read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })]
    }

    #[test]
    fn build_instructions_and_input_items() {
        let req =
            NormalizedRequest::new("gpt-5-codex", sample_messages()).with_tools(sample_tools());
        let (body, aliases) = transport().build_wire(&req, false).unwrap();
        assert!(aliases.is_empty());
        assert_eq!(body["instructions"], "Be terse.");
        assert_eq!(body["store"], false);
        assert!(body.get("stream").is_none(), "complete omits stream");
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert_eq!(input[0]["type"], "message");
        assert_eq!(input[0]["role"], "user");
        assert_eq!(input[0]["content"], "read the file");
        assert_eq!(
            input[1],
            json!({
                "type": "function_call",
                "call_id": "call_01",
                "name": "file_read",
                "arguments": "{\"path\": \"/tmp/x.txt\"}"
            })
        );
        assert_eq!(
            input[2],
            json!({
                "type": "function_call_output",
                "call_id": "call_01",
                "output": "file body"
            })
        );
        assert_eq!(
            body["tools"][0],
            json!({
                "type": "function",
                "name": "file_read",
                "description": "Read a file",
                "strict": false,
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            })
        );
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["parallel_tool_calls"], true);

        // No leading system -> default identity; stream flag on stream().
        let mut no_system = sample_messages();
        no_system.remove(0);
        let req2 = NormalizedRequest::new("gpt-5-codex", no_system);
        let (body2, _) = transport().build_wire(&req2, true).unwrap();
        assert_eq!(body2["instructions"], DEFAULT_AGENT_IDENTITY);
        assert_eq!(body2["stream"], true);
        assert!(body2.get("tools").is_none(), "empty tools omitted");
    }

    #[test]
    fn long_ids_that_share_a_prefix_keep_distinct_results() {
        let prefix = "c".repeat(MAX_ITEM_ID_LENGTH);
        let a = format!("{prefix}a");
        let b = format!("{prefix}b");
        let req = NormalizedRequest::new(
            "gpt-5-codex",
            vec![
                json!({"role": "user", "content": "start"}),
                json!({"role": "assistant", "tool_calls": [
                    {"id": a, "type":"function", "function":{"name":"tool_a", "arguments":"{}"}},
                    {"id": b, "type":"function", "function":{"name":"tool_b", "arguments":"{}"}},
                ]}),
                json!({"role": "tool", "tool_call_id": b, "content": "result b"}),
                json!({"role": "tool", "tool_call_id": a, "content": "result a"}),
            ],
        );
        let (body, _) = transport().build_wire(&req, false).unwrap();
        let items = body["input"].as_array().unwrap();
        assert_eq!(items.len(), 5);
        assert_ne!(items[1]["call_id"], items[2]["call_id"]);
        assert_eq!(items[3]["call_id"], items[2]["call_id"]);
        assert_eq!(items[3]["output"], "result b");
        assert_eq!(items[4]["call_id"], items[1]["call_id"]);
        assert_eq!(items[4]["output"], "result a");
        assert!(items[2]["call_id"].as_str().unwrap().len() <= MAX_ITEM_ID_LENGTH);
    }

    #[test]
    fn reasoning_replay_strips_ids_and_skips_compaction() {
        let messages = vec![
            json!({"role": "user", "content": "hi"}),
            json!({
                "role": "assistant",
                "content": "done",
                "codex_reasoning_items": [
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "blob-a", "_issuer_kind": "codex_backend", "_codex_output_index": 0},
                    {"type": "reasoning", "id": "rs_1", "encrypted_content": "blob-dup", "_codex_output_index": 1},
                    {"type": "compaction", "id": "rs_2", "encrypted_content": "blob-c", "_codex_output_index": 2}
                ]
            }),
        ];
        let req = NormalizedRequest::new("gpt-5-codex", messages);
        let (body, _) = transport().build_wire(&req, false).unwrap();
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 3, "user + reasoning + follower: {input:?}");
        assert_eq!(input[1]["type"], "reasoning");
        assert_eq!(input[1]["encrypted_content"], "blob-a");
        assert!(
            input[1].get("id").is_none(),
            "item id stripped for store=false"
        );
        assert!(input[1].get("_issuer_kind").is_none());
        assert!(input[1].get("_codex_output_index").is_none());
        assert_eq!(input[2]["content"], "done");
    }

    #[test]
    fn reserved_tool_aliasing_by_host() {
        let tools = vec![
            json!({"type": "function", "name": "web_search", "description": "", "strict": false, "parameters": {}}),
            json!({"type": "function", "name": "tool_search", "description": "", "strict": false, "parameters": {}}),
        ];
        let (rewritten, aliases) = alias_wire_tools(tools.clone(), "https://opencode.ai/zen/v1");
        assert_eq!(rewritten[0]["name"], "hermes_web_search");
        assert_eq!(
            aliases.get("hermes_web_search").map(String::as_str),
            Some("web_search")
        );
        assert_eq!(
            rewritten[1]["name"], "tool_search",
            "opencode does not reserve tool_search"
        );

        let (rewritten, aliases) = alias_wire_tools(tools, "https://api.openai.com/v1");
        assert_eq!(rewritten[0]["name"], "web_search");
        assert_eq!(rewritten[1]["name"], "hermes_tool_search");
        assert!(aliases.contains_key("hermes_tool_search"));
    }

    #[test]
    fn parse_complete_function_call_and_reasoning_tolerated() {
        let body = json!({
            "id": "resp_1",
            "status": "completed",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "thinking"}]},
                {"type": "message", "role": "assistant", "status": "completed", "content": [
                    {"type": "output_text", "text": "Let me read it."}
                ]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_42", "name": "file_read", "arguments": "{\"path\": \"/tmp/x.txt\"}", "status": "completed"}
            ],
            "usage": {"input_tokens": 20, "output_tokens": 8}
        });
        let resp = parse_complete_body(&body, &HashMap::new()).unwrap();
        assert_eq!(
            resp.text, "Let me read it.",
            "reasoning summary not in text"
        );
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].id, "call_42");
        assert_eq!(resp.tool_calls[0].name, "file_read");
        assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x.txt"}));
        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            resp.usage,
            Some(json!({"input_tokens": 20, "output_tokens": 8}))
        );
    }

    #[test]
    fn parse_complete_status_folds_and_failures() {
        let text_body = |status: &str| {
            json!({
                "status": status,
                "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}]
            })
        };
        assert_eq!(
            parse_complete_body(&text_body("completed"), &HashMap::new())
                .unwrap()
                .finish_reason
                .as_deref(),
            Some("stop")
        );
        assert_eq!(
            parse_complete_body(&text_body("incomplete"), &HashMap::new())
                .unwrap()
                .finish_reason
                .as_deref(),
            Some("incomplete"),
            "incomplete items without final phase (Python fold)"
        );

        let filtered = json!({
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
            "output": []
        });
        let resp = parse_complete_body(&filtered, &HashMap::new()).unwrap();
        assert_eq!(resp.finish_reason.as_deref(), Some("content_filter"));

        let failed = json!({
            "status": "failed",
            "error": {"code": "server_error", "message": "boom"},
            "output": []
        });
        assert_eq!(
            parse_complete_body(&failed, &HashMap::new()),
            Err(TransportError::Provider("server_error: boom".into()))
        );

        let empty = json!({"status": "completed", "output": []});
        assert!(matches!(
            parse_complete_body(&empty, &HashMap::new()),
            Err(TransportError::InvalidResponse(_))
        ));

        let fallback = json!({"status": "completed", "output": [], "output_text": "  recovered  "});
        let resp = parse_complete_body(&fallback, &HashMap::new()).unwrap();
        assert_eq!(resp.text, "recovered");
    }

    #[test]
    fn parse_complete_unaliases_tool_name() {
        let body = json!({
            "status": "completed",
            "output": [{
                "type": "function_call", "id": "fc_9", "call_id": "call_9",
                "name": "hermes_web_search", "arguments": "{}", "status": "completed"
            }]
        });
        let mut aliases = HashMap::new();
        aliases.insert("hermes_web_search".to_string(), "web_search".to_string());
        let resp = parse_complete_body(&body, &aliases).unwrap();
        assert_eq!(resp.tool_calls[0].name, "web_search");
    }

    fn feed_all(acc: &mut CodexStreamAccumulator, fixture: &str) -> Vec<NormalizedEvent> {
        let mut events = acc.push_bytes(fixture.as_bytes());
        events.extend(acc.finish());
        events
    }

    #[test]
    fn stream_fixture_text_reasoning_and_function_call() {
        let fixture = concat!(
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\"}}\n\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"summary_index\":0,\"delta\":\"pondering\"}\n\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\",\"summary\":[]}}\n\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[]}}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"content_index\":0,\"delta\":\"Hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"content_index\":0,\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hello\"}]}}\n\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_7\",\"name\":\"file_read\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":2,\"delta\":\"{\\\"path\\\": \\\"/tmp\"}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":2,\"delta\":\"/x.txt\\\"}\"}\n\n",
            "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":2,\"arguments\":\"{\\\"path\\\": \\\"/tmp/x.txt\\\"}\"}\n\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_7\",\"name\":\"file_read\",\"arguments\":\"{\\\"path\\\": \\\"/tmp/x.txt\\\"}\",\"status\":\"completed\"}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"output\":null,\"usage\":{\"input_tokens\":30,\"output_tokens\":12}}}\n\n",
        );
        let mut acc = CodexStreamAccumulator::new(HashMap::new());
        let events = feed_all(&mut acc, fixture);
        assert_eq!(
            events,
            vec![
                NormalizedEvent::ReasoningDelta("pondering".into()),
                NormalizedEvent::TextDelta("Hel".into()),
                NormalizedEvent::TextDelta("lo".into()),
                NormalizedEvent::ToolCallStarted {
                    id: "call_7".into(),
                    name: "file_read".into()
                },
                NormalizedEvent::ToolCallArgsDelta {
                    id: "call_7".into(),
                    fragment: "{\"path\": \"/tmp".into()
                },
                NormalizedEvent::ToolCallArgsDelta {
                    id: "call_7".into(),
                    fragment: "/x.txt\"}".into()
                },
                NormalizedEvent::Finish {
                    reason: Some("tool_calls".into())
                },
            ]
        );
        let resp = acc.response();
        assert_eq!(resp.text, "Hello", "reasoning deltas dropped");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x.txt"}));
        assert_eq!(
            resp.usage,
            Some(json!({"input_tokens": 30, "output_tokens": 12}))
        );
        assert!(acc.finish().is_empty(), "Finish emitted exactly once");
    }

    #[test]
    fn stream_error_and_eof_without_terminal() {
        let mut acc = CodexStreamAccumulator::new(HashMap::new());
        feed_all(
            &mut acc,
            "data: {\"type\":\"error\",\"code\":\"server_error\",\"message\":\"stream exploded\"}\n\n",
        );
        assert_eq!(acc.stream_error(), Some("server_error: stream exploded"));

        let mut acc = CodexStreamAccumulator::new(HashMap::new());
        let events = feed_all(
            &mut acc,
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n",
        );
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish { reason: None })
        );
    }
}
