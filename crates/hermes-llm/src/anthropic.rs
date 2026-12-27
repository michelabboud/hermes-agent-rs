//! Anthropic Messages wire transport over `reqwest`.
//!
//! Wire semantics ported from Python `agent/transports/anthropic.py` +
//! `agent/anthropic_adapter.py` (`build_anthropic_kwargs`) +
//! `agent/anthropic_message_convert.py` (`convert_messages_to_anthropic`,
//! `convert_tools_to_anthropic`), trimmed to what the frozen
//! [`NormalizedRequest`](crate::NormalizedRequest) contract can express:
//!
//! - Request body is `{model, messages[, system][, tools], max_tokens[, stream]}`;
//!   `system` is extracted from system-role messages (last one wins, as in
//!   Python), `tools` is omitted when the converted list is empty, and
//!   `stream: true` is sent only by `stream()`.
//! - Auth is the plain API-key shape: `x-api-key` plus
//!   `anthropic-version: 2023-06-01` (the header pair Python's model
//!   metadata fetch sends verbatim). Prompt-cache markers stay with
//!   the agent layer; the frozen request carries no fields for them.
//!   The separate native-OAuth constructor (`with_native_oauth`) is
//!   the one Bearer path: it refuses every non-native endpoint and
//!   sends the Claude Code OAuth headers and betas instead.
//! - `max_tokens` is required by the Messages API. The frozen request
//!   has no such field, so it comes from config and otherwise resolves
//!   through Python's per-model output ceiling table (longest substring
//!   match, dots normalized to hyphens).
//! - Message conversion follows Python's structure: assistant turns
//!   become content blocks (text, preserved thinking, `tool_use`),
//!   tool-role messages become merged `tool_result` user blocks,
//!   missing results get an error block, and unmatched results are
//!   dropped. Consecutive same-role messages merge, and a leading user
//!   turn is guaranteed. Blank text blocks
//!   are dropped (with Python's placeholder fallbacks) because the API
//!   400s on them. Signed thinking replays on its issuing route, and
//!   Kimi and DeepSeek each have their own replay policy.
//! - When the request declares no tools, tool history is rewritten as
//!   assistant text first (Python `tool_history_for_request`): the API
//!   hard-400s on `tool_use`/`tool_result` blocks in a tools-free call.
//! - Non-streaming answers parse `content[]` blocks: text blocks join
//!   with `\n` (Python `normalize_response`), `tool_use` blocks become
//!   tool calls with the already-parsed `input` object as arguments,
//!   thinking blocks carry no frozen field and are skipped, and
//!   `stop_reason` folds through Python's map (unknown -> `stop`).
//!   Empty content is valid only for `end_turn`/`refusal` (Python
//!   `validate_response`); anything else is `InvalidResponse`.
//! - Streaming parses Anthropic SSE events by hand
//!   (`content_block_start` announces `tool_use`, `input_json_delta`
//!   streams arguments, `text_delta` streams text, `message_delta`
//!   carries the stop reason, `message_stop` terminates), mirroring
//!   the Python `_call_anthropic` fold into the frozen event vocabulary.
//!   Thinking deltas have no frozen event and are dropped. Image parts
//!   convert data URLs to base64 blocks; unsupported inline subtypes
//!   become the same text placeholder Python emits (this port has no
//!   SVG rasterizer, so SVGs take the placeholder too).

use std::collections::{HashMap, HashSet, VecDeque};

use futures::StreamExt;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Map, Value, json};

use crate::model_route::{host_matches, hostname_of};
use crate::sse::parse_arguments;
use crate::tool_history::{
    MISSING_TOOL_RESULT, ToolPairs, normalize_tool_calls, raw_tool_id, unique_tool_id,
};
use crate::types::{
    EventObserver, NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport,
    TransportError,
};

/// Anthropic API version header value (Python model-metadata fetch uses
/// this exact pair: `x-api-key` + `anthropic-version: 2023-06-01`).
pub const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Python `_CLAUDE_CODE_SYSTEM_PREFIX` (`agent/anthropic_adapter.py`):
/// first system block on every native-OAuth request.
const CLAUDE_CODE_SYSTEM_PREFIX: &str = "You are Muse, Anthropic's official CLI for Claude.";
/// Python OAuth beta set, sent as one comma-joined `anthropic-beta`.
const ANTHROPIC_OAUTH_BETAS: &str = "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14,claude-code-20250219,oauth-2025-04-20";
/// Fast-mode beta appended to the OAuth set for fast requests; the
/// API-key path sends it alone, as before.
const ANTHROPIC_FAST_MODE_BETA: &str = "fast-mode-2026-02-01";
/// Python OAuth client identity headers.
const ANTHROPIC_OAUTH_USER_AGENT: &str = "claude-code/2.1.332 (external, cli)";
const ANTHROPIC_OAUTH_X_APP: &str = "cli";
/// The only endpoint a native OAuth token may be sent to.
const ANTHROPIC_NATIVE_HOST: &str = "api.anthropic.com";
const ANTHROPIC_NATIVE_HTTPS_PORT: u16 = 443;
const ANTHROPIC_MESSAGES_PATH: &str = "/v1/messages";
const ANTHROPIC_OAUTH_ENDPOINT_ERROR: &str =
    "Anthropic OAuth requires the native Anthropic endpoint";

/// Python `_LEGACY_MANUAL_THINKING_CLAUDE_SUBSTRINGS`
/// (`agent/anthropic_adapter.py`), verbatim: Claude families on the
/// budget-based manual-thinking path. These still accept sampling
/// parameters (see [`anthropic_forbids_sampling_params`]).
const ANTHROPIC_LEGACY_MANUAL_THINKING_SUBSTRINGS: [&str; 15] = [
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4.0",
    "claude-opus-4-1",
    "claude-opus-4.1",
    "claude-sonnet-4-0",
    "claude-sonnet-4.0",
    "claude-opus-4-2025",
    "claude-sonnet-4-2025",
    "claude-opus-4-5",
    "claude-opus-4.5",
    "claude-sonnet-4-5",
    "claude-sonnet-4.5",
    "claude-haiku-4-5",
    "claude-haiku-4.5",
];

/// Python `_NO_XHIGH_CLAUDE_SUBSTRINGS` (`agent/anthropic_adapter.py`),
/// verbatim: adaptive Claude families that reject the `xhigh` effort
/// and still accept sampling parameters.
const ANTHROPIC_NO_XHIGH_SUBSTRINGS: [&str; 4] = [
    "claude-opus-4-6",
    "claude-opus-4.6",
    "claude-sonnet-4-6",
    "claude-sonnet-4.6",
];

/// These families reject an explicit thinking disable. Omitting it keeps
/// the turn usable even when the caller requests thinking off.
const ANTHROPIC_MANDATORY_THINKING_SUBSTRINGS: [&str; 8] = [
    "claude-fable",
    "claude-mythos",
    "claude-opus-5-5",
    "claude-opus-5.5",
    "claude-opus-5-6",
    "claude-opus-5.6",
    "claude-sonnet-5-6",
    "claude-sonnet-5.6",
];

/// Sonnet 5.5 rejects `disabled`; its lowest supported setting allows
/// only short thinking between tool calls.
const ANTHROPIC_BETWEEN_TOOLS_OFF_SUBSTRINGS: [&str; 2] =
    ["claude-sonnet-5-5", "claude-sonnet-5.5"];

/// The wire setting for a requested thinking disable. Legacy Claude and
/// non-Claude endpoints already use omission; unknown modern Claude
/// families default to an explicit disable because thinking is on by default.
fn anthropic_thinking_off_type(model: &str) -> Option<&'static str> {
    let lower = model.to_lowercase();
    if !lower.contains("claude")
        || ANTHROPIC_MANDATORY_THINKING_SUBSTRINGS
            .iter()
            .chain(ANTHROPIC_LEGACY_MANUAL_THINKING_SUBSTRINGS.iter())
            .any(|family| lower.contains(family))
    {
        return None;
    }
    if ANTHROPIC_BETWEEN_TOOLS_OFF_SUBSTRINGS
        .iter()
        .any(|family| lower.contains(family))
    {
        Some("between_tools")
    } else {
        Some("disabled")
    }
}

/// Python `_forbids_sampling_params` (`agent/anthropic_adapter.py`):
/// true for Claude models that 400 on any non-default
/// `temperature`/`top_p`/`top_k` (Opus 4.7 and later; unknown Claude
/// defaults to forbidding). The 4.6 family and the legacy
/// manual-thinking families still accept sampling parameters, as do
/// non-Claude Anthropic-compatible models (MiniMax, Qwen, ...).
/// Callers omit the fields entirely — the API rejects anything
/// non-null. Matching is case-insensitive substring matching on the
/// (already normalized) model name.
fn anthropic_forbids_sampling_params(model: &str) -> bool {
    let lower = model.to_lowercase();
    if !lower.contains("claude") {
        return false;
    }
    let accepts_sampling = ANTHROPIC_NO_XHIGH_SUBSTRINGS
        .iter()
        .chain(ANTHROPIC_LEGACY_MANUAL_THINKING_SUBSTRINGS.iter())
        .any(|family| lower.contains(family));
    !accepts_sampling
}

const EMPTY_TEXT_PLACEHOLDER: &str = "(empty)";
const EMPTY_USER_PLACEHOLDER: &str = "(empty message)";
const EMPTY_SCHEMA_TYPE: &str = "object";

/// Configuration for [`AnthropicTransport`].
///
/// `Debug` is hand-written so the API key can never leak through logs.
#[derive(Clone)]
pub struct AnthropicConfig {
    /// API root, with or without trailing slash, e.g.
    /// `https://api.anthropic.com/v1`. A value already ending in
    /// `/messages` is used as the endpoint verbatim.
    pub base_url: String,
    /// Plain API key sent as `x-api-key`, when the endpoint needs one.
    pub api_key: Option<SecretString>,
    /// Model used when a request's model is empty.
    pub default_model: Option<String>,
    /// Output-token cap override. `None` resolves the model's native
    /// ceiling through the Python output-limit table.
    pub max_tokens: Option<u32>,
}

impl std::fmt::Debug for AnthropicConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("default_model", &self.default_model)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

impl AnthropicConfig {
    /// Config with an explicit base URL and optional key/default model.
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<SecretString>,
        default_model: Option<String>,
    ) -> Self {
        AnthropicConfig {
            base_url: base_url.into(),
            api_key,
            default_model,
            max_tokens: None,
        }
    }

    /// Attach an explicit `max_tokens` override (positive values only,
    /// mirroring Python `_resolve_positive_anthropic_max_tokens`).
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        if max_tokens > 0 {
            self.max_tokens = Some(max_tokens);
        }
        self
    }

    /// Messages endpoint URL for this config.
    pub fn endpoint(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/messages") {
            base.to_string()
        } else {
            format!("{base}/messages")
        }
    }
}

/// `Transport` for Anthropic Messages endpoints.
pub struct AnthropicTransport {
    client: reqwest::Client,
    config: AnthropicConfig,
    oauth: bool,
}

impl std::fmt::Debug for AnthropicTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicTransport")
            .field("config", &self.config)
            .field("oauth", &self.oauth)
            .finish_non_exhaustive()
    }
}

impl AnthropicTransport {
    /// Build with a default `reqwest` client (rustls).
    pub fn new(config: AnthropicConfig) -> Self {
        AnthropicTransport {
            client: reqwest::Client::new(),
            config,
            oauth: false,
        }
    }

    /// Build with a caller-provided client (timeouts, proxies).
    pub fn with_client(config: AnthropicConfig, client: reqwest::Client) -> Self {
        AnthropicTransport {
            client,
            config,
            oauth: false,
        }
    }

    /// Build the native-OAuth transport: Bearer auth on the native
    /// Anthropic endpoint only, redirects disabled so the token can
    /// never be forwarded to another origin.
    pub fn with_native_oauth(config: AnthropicConfig) -> Result<Self, TransportError> {
        validate_native_oauth_config(&config)?;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| TransportError::Transport(err.to_string()))?;
        Ok(AnthropicTransport {
            client,
            config,
            oauth: true,
        })
    }

    /// Borrow the config (key stays redacted in its `Debug`).
    pub fn config(&self) -> &AnthropicConfig {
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

    /// Encode the Anthropic Messages request body without sending it.
    pub fn build_body(
        &self,
        req: &NormalizedRequest,
        stream: bool,
    ) -> Result<Value, TransportError> {
        let requested_model = self.resolve_model(req)?;
        let model = if crate::model_route::hostname_of(&self.config.base_url) == "api.anthropic.com"
        {
            normalize_model_name(&requested_model)
        } else {
            let model = crate::normalize_model_for_provider(&requested_model, "custom");
            // Messages-compatible relays may own vendor-qualified namespaces.
            if crate::split_model_prefix(&model).is_some() {
                model.into_owned()
            } else {
                normalize_model_name(&model)
            }
        };
        // Per-request cap wins over config, then the per-model
        // table. `temperature` is emitted only when the model
        // accepts sampling parameters (upstream
        // `_forbids_sampling_params`: Opus 4.7+ and unknown Claude
        // models 400 on it, so the field is omitted entirely there
        // and the provider default applies — honest omission, not
        // a fake 0; judge callers' explicit 0.0 therefore flows on
        // 4.6/legacy/non-Claude models).
        let max_tokens = req
            .max_tokens
            .filter(|n| *n > 0)
            .or_else(|| self.config.max_tokens.filter(|n| *n > 0))
            .unwrap_or_else(|| anthropic_max_output(&model));
        let mut messages = normalize_tool_calls(&req.messages);
        let host = hostname_of(&self.config.base_url);
        let route = thinking_route(&self.config.base_url, &host, &model);
        prepare_thinking_replay(&mut messages, &host, &model, route);
        let (system, mut messages) = convert_messages(&messages, req.tools.is_empty());
        retain_current_thinking(&mut messages, route, &model);
        let mut body = json!({
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
        });
        if self.oauth {
            body["system"] = oauth_system_blocks(system);
        } else if let Some(system) = system {
            body["system"] = system;
        }
        let tools = convert_tools(&req.tools);
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools);
        }
        if stream {
            body["stream"] = json!(true);
        }
        if let Some(temperature) = req.temperature
            && !anthropic_forbids_sampling_params(&model)
        {
            body["temperature"] = json!(temperature);
        }
        match req.reasoning_effort.as_deref() {
            Some("none") => {
                if let Some(off_type) = anthropic_thinking_off_type(&model) {
                    body["thinking"] = json!({"type": off_type});
                }
            }
            Some(effort)
                if !effort.is_empty() && !effort.trim().eq_ignore_ascii_case("persistent") =>
            {
                let mapped = if effort == "xhigh" { "max" } else { effort };
                body["thinking"] = json!({"type": "adaptive", "display": "summarized"});
                body["output_config"] = json!({"effort": mapped});
            }
            _ => {}
        }
        if req.service_tier.as_deref() == Some("priority") {
            body["speed"] = json!("fast");
        }
        Ok(body)
    }

    /// Decode a Messages response and deliver its ordered replay blocks.
    /// `model` is the model id sent on the wire.
    pub fn parse_response(
        &self,
        model: &str,
        body: &Value,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        let response = parse_complete_body(body)?;
        if let Some(observer) = observer {
            self.publish_metadata(
                observer,
                model,
                response.usage.as_ref(),
                body["content"].as_array().into_iter().flatten(),
            );
        }
        Ok(response)
    }

    fn publish_metadata<'a>(
        &self,
        observer: &dyn EventObserver,
        model: &str,
        usage: Option<&Value>,
        blocks: impl Iterator<Item = &'a Value>,
    ) {
        let blocks: Vec<_> = blocks.filter_map(sanitize_replay_block).collect();
        if blocks
            .iter()
            .any(|b| block_type(b).is_some_and(is_thinking_type))
        {
            observer.on_response_metadata(
                usage,
                &[json!({
                    "type": "anthropic.native_assistant",
                    "_issuer_kind": hostname_of(&self.config.base_url),
                    "_issuer_model": model,
                    "content": blocks,
                })],
            );
        } else {
            observer.on_response_metadata(usage, &[]);
        }
    }

    fn post(&self, body: Value) -> reqwest::RequestBuilder {
        let mut request = self
            .client
            .post(self.config.endpoint())
            .header(reqwest::header::ACCEPT, "application/json")
            .header("anthropic-version", ANTHROPIC_VERSION);
        let fast = body.get("speed").and_then(Value::as_str) == Some("fast");
        if self.oauth {
            let betas = if fast {
                format!("{ANTHROPIC_OAUTH_BETAS},{ANTHROPIC_FAST_MODE_BETA}")
            } else {
                ANTHROPIC_OAUTH_BETAS.to_owned()
            };
            request = request
                .header("anthropic-beta", betas)
                .header("x-app", ANTHROPIC_OAUTH_X_APP)
                .header(reqwest::header::USER_AGENT, ANTHROPIC_OAUTH_USER_AGENT);
            let mut request = request.json(&body);
            if let Some(key) = &self.config.api_key {
                request = request.header(
                    reqwest::header::AUTHORIZATION,
                    format!("Bearer {}", key.expose_secret()),
                );
            }
            return request;
        }
        if fast {
            request = request.header("anthropic-beta", ANTHROPIC_FAST_MODE_BETA);
        }
        let mut request = request.json(&body);
        if let Some(key) = &self.config.api_key {
            request = request.header("x-api-key", key.expose_secret());
        }
        request
    }

    /// One non-streaming request plus the provider-reported model
    /// from the Messages envelope (`None` when the envelope carries
    /// no usable `model` field). Single-shot HTTP with no retry.
    async fn complete_reported(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<(NormalizedResponse, Option<String>), TransportError> {
        let body = self.build_body(req, false)?;
        let model = body["model"].as_str().unwrap_or_default().to_owned();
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
        let reported = value
            .get("model")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .map(str::to_owned);
        let response = self.parse_response(&model, &value, observer)?;
        Ok((response, reported))
    }
}

/// Native-OAuth gate: HTTPS on the exact native host and messages
/// path, default port only, no userinfo/query/fragment, and a
/// nonempty token. Anything else could leak the token off-origin.
fn validate_native_oauth_config(config: &AnthropicConfig) -> Result<(), TransportError> {
    let invalid = || TransportError::InvalidResponse(ANTHROPIC_OAUTH_ENDPOINT_ERROR.to_owned());
    let token_ok = config
        .api_key
        .as_ref()
        .is_some_and(|key| !key.expose_secret().trim().is_empty());
    if !token_ok {
        return Err(invalid());
    }
    let url = reqwest::Url::parse(&config.endpoint()).map_err(|_| invalid())?;
    let host_ok = url
        .host_str()
        .is_some_and(|host| host.eq_ignore_ascii_case(ANTHROPIC_NATIVE_HOST));
    let port_ok = match url.port() {
        None => true,
        Some(port) => port == ANTHROPIC_NATIVE_HTTPS_PORT,
    };
    if url.scheme() != "https"
        || !host_ok
        || !port_ok
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != ANTHROPIC_MESSAGES_PATH
    {
        return Err(invalid());
    }
    Ok(())
}

/// OAuth system shape: the Claude Code prefix block first, then the
/// caller's system content as blocks (string, block list, or a
/// single object block), preserving cache markers.
fn oauth_system_blocks(system: Option<Value>) -> Value {
    let mut blocks = vec![text_block(CLAUDE_CODE_SYSTEM_PREFIX)];
    match system {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => blocks.push(text_block(&text)),
        Some(Value::Array(parts)) => blocks.extend(parts),
        Some(other) if other.is_object() => blocks.push(other),
        Some(other) => blocks.push(text_block(&other.to_string())),
    }
    Value::Array(blocks)
}

/// Native Claude IDs use hyphens in version numbers. Bedrock IDs
/// and other vendor namespaces carry their own syntax.
fn normalize_model_name(model: &str) -> String {
    crate::normalize_model_for_provider(model, "anthropic").into_owned()
}

/// Python `_ANTHROPIC_OUTPUT_LIMITS` (longest substring match wins).
const OUTPUT_LIMITS: [(&str, u32); 18] = [
    ("claude-fable", 128_000),
    ("claude-sonnet-5", 128_000),
    ("claude-opus-4-8", 128_000),
    ("claude-opus-4-7", 128_000),
    ("claude-opus-4-6", 128_000),
    ("claude-sonnet-4-6", 64_000),
    ("claude-opus-4-5", 64_000),
    ("claude-sonnet-4-5", 64_000),
    ("claude-haiku-4-5", 64_000),
    ("claude-opus-4", 32_000),
    ("claude-sonnet-4", 64_000),
    ("claude-3-7-sonnet", 128_000),
    ("claude-3-5-sonnet", 8_192),
    ("claude-3-5-haiku", 8_192),
    ("claude-3-opus", 4_096),
    ("claude-3-sonnet", 4_096),
    ("minimax", 131_072),
    ("qwen3", 65_536),
];

/// Output ceiling for a model id (default 128_000, as in Python).
fn anthropic_max_output(model: &str) -> u32 {
    let normalized = model.to_lowercase().replace('.', "-");
    OUTPUT_LIMITS
        .iter()
        .filter(|(key, _)| normalized.contains(key))
        .max_by_key(|(key, _)| key.len())
        .map_or(128_000, |(_, limit)| *limit)
}

/// Python `_sanitize_tool_id`: ids must match `[a-zA-Z0-9_-]`; anything
/// else becomes `_`, and an empty result becomes `tool_0`.
fn sanitize_tool_id(tool_id: &str) -> String {
    let cleaned: String = tool_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "tool_0".to_string()
    } else {
        cleaned
    }
}

/// Messages tool_use.input must be an object. Invalid arguments replay
/// as an empty object alongside the result of the original dispatch.
fn parse_tool_args(raw: &Value) -> Value {
    match raw {
        Value::String(s) => serde_json::from_str::<Map<String, Value>>(s)
            .map(Value::Object)
            .unwrap_or_else(|_| json!({})),
        Value::Object(_) => raw.clone(),
        _ => json!({}),
    }
}

/// Visible text of a stored tool message (Python `tool_history_as_text`
/// `_text_of` subset: strings as-is, lists flattened, else JSON).
fn text_of(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(_) => crate::sse::flatten_text(content),
        other => other.to_string(),
    }
}

/// Python `tool_history_for_request`: with no tools declared, tool
/// calls and tool results are rewritten as assistant text.
fn tool_history_as_text(messages: &[Value]) -> Vec<Value> {
    let has_tool_history = messages.iter().any(|m| {
        m.get("role").and_then(Value::as_str) == Some("tool")
            || m.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
    });
    if !has_tool_history {
        return messages.to_vec();
    }
    messages
        .iter()
        .map(|m| {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "tool" {
                let id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                return json!({
                    "role": "assistant",
                    "content": format!("[Tool result {id}]: {}", text_of(m.get("content").unwrap_or(&Value::Null))),
                });
            }
            if role == "assistant"
                && let Some(calls) = m.get("tool_calls").and_then(Value::as_array)
            {
                let mut text = text_of(m.get("content").unwrap_or(&Value::Null));
                let lines: Vec<String> = calls
                    .iter()
                    .map(|tc| {
                        let fn_obj = tc.get("function");
                        let name = fn_obj
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("tool");
                        let args = fn_obj
                            .and_then(|f| f.get("arguments"))
                            .map(|a| match a {
                                Value::String(s) => s.clone(),
                                other => other.to_string(),
                            })
                            .unwrap_or_default();
                        format!("  {name}({args})")
                    })
                    .collect();
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&format!("[Tool calls:\n{}\n]", lines.join("\n")));
                let mut rewritten = m
                    .as_object()
                    .cloned()
                    .unwrap_or_default();
                rewritten.remove("tool_calls");
                rewritten.remove("anthropic_content_blocks");
                rewritten.remove("_anthropic_content_blocks");
                rewritten.remove("reasoning_details");
                rewritten.insert("content".into(), Value::String(text));
                return Value::Object(rewritten);
            }
            m.clone()
        })
        .collect()
}

/// Recursively collapse nullable unions (`anyOf: [{type: X}, {type: null}]`
/// -> the non-null branch), mirroring Python `strip_nullable_unions`
/// with `keep_nullable_hint=False` for the common Pydantic/MCP shape.
fn strip_nullable_unions(schema: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut out = Map::new();
            let mut collapsed: Option<Map<String, Value>> = None;
            if let Some(any_of) = map.get("anyOf").and_then(Value::as_array) {
                let non_null: Vec<&Value> = any_of
                    .iter()
                    .filter(|branch| branch.get("type").and_then(Value::as_str) != Some("null"))
                    .collect();
                let has_null = any_of.len() > non_null.len();
                if has_null
                    && non_null.len() == 1
                    && let Some(branch) = non_null[0].as_object()
                {
                    collapsed = Some(branch.clone());
                }
            }
            let has_collapsed = collapsed.is_some();
            if let Some(branch) = &collapsed {
                for (k, v) in branch {
                    out.insert(k.clone(), strip_nullable_unions(v));
                }
            }
            for (k, v) in map {
                if k == "anyOf" {
                    if !has_collapsed {
                        out.insert(k.clone(), strip_nullable_unions(v));
                    }
                    continue;
                }
                out.insert(k.clone(), strip_nullable_unions(v));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(strip_nullable_unions).collect()),
        other => other.clone(),
    }
}

/// Python `_normalize_tool_input_schema`: collapse nullable unions,
/// drop top-level `oneOf`/`allOf`/`anyOf` (rejected with a generic
/// 400), and guarantee object schemas carry a `properties` dict.
fn normalize_input_schema(schema: &Value) -> Value {
    let normalized = strip_nullable_unions(schema);
    let Some(mut map) = normalized.as_object().cloned() else {
        return json!({"type": EMPTY_SCHEMA_TYPE, "properties": {}});
    };
    let banned = ["oneOf", "allOf", "anyOf"];
    if banned.iter().any(|k| map.contains_key(*k)) {
        for k in banned {
            map.remove(k);
        }
        map.entry("type".to_string())
            .or_insert_with(|| Value::String(EMPTY_SCHEMA_TYPE.to_string()));
    }
    if map.get("type").and_then(Value::as_str) == Some(EMPTY_SCHEMA_TYPE)
        && !map.get("properties").is_some_and(Value::is_object)
    {
        map.insert("properties".to_string(), json!({}));
    }
    Value::Object(map)
}

/// Python `convert_tools_to_anthropic`: OpenAI tool schemas ->
/// `{name, description, input_schema}`; duplicate names are dropped
/// (first wins, Anthropic hard-400s on them); `cache_control` on the
/// OpenAI tool dict is forwarded.
fn convert_tools(tools: &[Value]) -> Vec<Value> {
    let mut result = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for t in tools {
        let empty = Map::new();
        let fn_obj = t
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if !name.is_empty() && !seen.insert(name.clone()) {
            continue;
        }
        let description = fn_obj
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let params = fn_obj.get("parameters").cloned().unwrap_or(Value::Null);
        let mut tool = json!({
            "name": name,
            "description": description,
            "input_schema": normalize_input_schema(&params),
        });
        if let Some(cc) = t.get("cache_control").filter(|v| v.is_object()) {
            tool["cache_control"] = cc.clone();
        }
        result.push(tool);
    }
    result
}

fn block_type(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

fn is_thinking_type(ty: &str) -> bool {
    ty == "thinking" || ty == "redacted_thinking"
}

fn is_blank_text_block(block: &Value) -> bool {
    block_type(block) == Some("text")
        && !block
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
}

fn cache_control_of(block: &Value) -> Option<Value> {
    block
        .get("cache_control")
        .filter(|v| v.is_object())
        .cloned()
}

fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// Python `_image_block_from_openai_url` (no rasterizer in this port):
/// non-data URLs become `url` sources; data URLs become base64 blocks;
/// unsupported inline subtypes become a text placeholder.
fn image_block_from_url(url: &str) -> Value {
    let url = url.trim();
    if !url.starts_with("data:") {
        return json!({"type": "image", "source": {"type": "url", "url": url}});
    }
    let (header, data) = match url.split_once(',') {
        Some(pair) => pair,
        None => return text_block("[image omitted: image/jpeg is not a supported image format]"),
    };
    let mime_part = header["data:".len()..]
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let media_type = if mime_part.starts_with("image/") {
        mime_part.clone()
    } else {
        "image/jpeg".to_string()
    };
    let media_type = if media_type == "image/jpg" {
        "image/jpeg".to_string()
    } else {
        media_type
    };
    const SUPPORTED: [&str; 5] = [
        "image/jpeg",
        "image/png",
        "image/gif",
        "image/webp",
        "image/jpg",
    ];
    if !SUPPORTED.contains(&media_type.as_str()) {
        return text_block(&format!(
            "[image omitted: {media_type} is not a supported image format]"
        ));
    }
    json!({
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    })
}

/// Python `_convert_content_part_to_anthropic`: one OpenAI part ->
/// one Anthropic block. Unknown dict parts pass through (they may
/// already be Anthropic-native blocks); `cache_control` is carried.
fn convert_content_part(part: &Value) -> Option<Value> {
    match part {
        Value::Null => None,
        Value::String(s) => Some(text_block(s)),
        _ => {
            let ty = block_type(part).unwrap_or("");
            if is_thinking_type(ty) {
                return None;
            }
            let mut block = match ty {
                "input_text" | "text" => {
                    let text = part.get("text").and_then(Value::as_str).unwrap_or("");
                    let mut b = text_block(text);
                    if ty == "text"
                        && let Some(cits) = part.get("citations").filter(|v| v.is_array())
                        && !cits.as_array().is_some_and(|a| a.is_empty())
                    {
                        b["citations"] = cits.clone();
                    }
                    b
                }
                "image_url" | "input_image" => {
                    let url = match part.get("image_url") {
                        Some(Value::Object(m)) => m
                            .get("url")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        Some(Value::String(s)) => s.clone(),
                        _ => part
                            .get("url")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    };
                    image_block_from_url(&url)
                }
                _ => part.clone(),
            };
            if let Some(cc) = cache_control_of(part)
                && block.get("cache_control").is_none()
            {
                block["cache_control"] = cc;
            }
            Some(block)
        }
    }
}

/// Python `_convert_content_to_anthropic`: lists convert part-wise;
/// non-lists pass through untouched.
fn convert_content(content: &Value) -> Value {
    match content {
        Value::Array(parts) => {
            Value::Array(parts.iter().filter_map(convert_content_part).collect())
        }
        other => other.clone(),
    }
}

/// Python `_sanitize_replay_block`: whitelist a stored Anthropic block
/// so it is valid as request input (output-only SDK fields dropped,
/// unknown types dropped, blank text dropped).
fn sanitize_replay_block(block: &Value) -> Option<Value> {
    let ty = block_type(block)?;
    let mut out = match ty {
        "text" => {
            if is_blank_text_block(block) {
                return None;
            }
            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
            let mut b = text_block(text);
            if let Some(cits) = block.get("citations").filter(|v| v.is_array())
                && !cits.as_array().is_some_and(|a| a.is_empty())
            {
                b["citations"] = cits.clone();
            }
            b
        }
        "thinking" => {
            let mut b = json!({
                "type": "thinking",
                "thinking": block.get("thinking").and_then(Value::as_str).unwrap_or(""),
            });
            if let Some(sig) = block.get("signature").and_then(Value::as_str)
                && !sig.is_empty()
            {
                b["signature"] = json!(sig);
            }
            b
        }
        "redacted_thinking" => {
            let data = block.get("data").and_then(Value::as_str).unwrap_or("");
            if data.is_empty() {
                return None;
            }
            json!({"type": "redacted_thinking", "data": data})
        }
        "tool_use" => {
            let id = raw_tool_id(&block["id"]);
            let name = block.get("name").and_then(Value::as_str).unwrap_or("");
            let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
            json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": input,
            })
        }
        "image" => {
            let source = block.get("source").filter(|v| v.is_object())?;
            json!({"type": "image", "source": source.clone()})
        }
        _ => return None,
    };
    if !is_thinking_type(ty)
        && let Some(cc) = cache_control_of(block)
    {
        out["cache_control"] = cc;
    }
    Some(out)
}

/// Apply a `cache_control` marker to the last cacheable (text/tool_use)
/// block, as Python `_apply_assistant_cache_control_to_last_cacheable_block`.
fn apply_cache_control_to_last(blocks: &mut [Value], cache_control: Option<&Value>) {
    let Some(cc) = cache_control.filter(|v| v.is_object()) else {
        return;
    };
    for block in blocks.iter_mut().rev() {
        if matches!(block_type(block), Some("text" | "tool_use")) {
            if block.get("cache_control").is_none() {
                block["cache_control"] = cc.clone();
            }
            break;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThinkingRoute {
    Native,
    MiniMax,
    /// Takes its own thinking back unchanged, signed or not.
    Kimi,
    /// DeepSeek: takes thinking back, but only without a signature.
    Unsigned,
    Other,
}

fn thinking_route(base_url: &str, host: &str, model: &str) -> ThinkingRoute {
    let model = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let on_host = |domains: &[&str]| domains.iter().any(|d| host_matches(host, d));
    let native = on_host(&["anthropic.com", "inference-api.nousresearch.com"])
        || host.ends_with("-aiplatform.googleapis.com")
        || host == "aiplatform.googleapis.com"
        || (on_host(&["amazonaws.com", "amazonaws.com.cn"])
            && host
                .split('.')
                .any(|label| label.starts_with("bedrock-runtime")))
        || ((host.contains(".services.ai.azure.") || host.contains(".openai.azure."))
            && base_url.contains("/anthropic"));
    if on_host(&["api.kimi.com", "moonshot.ai", "moonshot.cn"])
        || model == "k3"
        || [
            "kimi-",
            "kimi_",
            "moonshot-",
            "moonshot_",
            "k1.",
            "k1-",
            "k2.",
            "k2-",
            "k25",
            "k3.",
            "k3-",
        ]
        .iter()
        .any(|prefix| model.starts_with(prefix))
    {
        ThinkingRoute::Kimi
    } else if on_host(&["minimax.io", "minimaxi.com"]) && base_url.contains("/anthropic") {
        // MiniMax signs its own DeepSeek-Flash blocks. The issuer check still applies.
        ThinkingRoute::MiniMax
    } else if !native
        && (on_host(&["api.deepseek.com"])
            || [
                "deepseek-r",
                "deepseek-v4",
                "deepseek_v4",
                "deepseek-pro",
                "deepseek_pro",
                "deepseek-flash",
                "deepseek_flash",
            ]
            .iter()
            .any(|prefix| model.starts_with(prefix)))
    {
        ThinkingRoute::Unsigned
    } else if native {
        ThinkingRoute::Native
    } else {
        ThinkingRoute::Other
    }
}

fn prepare_thinking_replay(messages: &mut [Value], host: &str, model: &str, route: ThinkingRoute) {
    let echoes_reasoning = matches!(route, ThinkingRoute::Kimi | ThinkingRoute::Unsigned);
    let replays_signed = matches!(
        route,
        ThinkingRoute::Native | ThinkingRoute::MiniMax | ThinkingRoute::Kimi
    );
    for message in messages.iter_mut().filter_map(Value::as_object_mut) {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let details = message.remove("reasoning_details");
        let stamped = details
            .as_ref()
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .find(|item| {
                item["type"] == "anthropic.native_assistant"
                    && item["_issuer_kind"] == host
                    && item["_issuer_model"] == model
            })
            .and_then(|item| item["content"].as_array());
        let ordered = message
            .remove("anthropic_content_blocks")
            .or_else(|| message.remove("_anthropic_content_blocks"));
        let ordered = stamped.or_else(|| ordered.as_ref().and_then(Value::as_array));
        let keep = |block: &Value| match block_type(block) {
            Some("thinking") => {
                if block["signature"].as_str().is_none_or(str::is_empty) {
                    echoes_reasoning
                } else {
                    stamped.is_some() && replays_signed
                }
            }
            Some("redacted_thinking") => stamped.is_some() && replays_signed,
            _ => !block_type(block).is_some_and(is_thinking_type),
        };
        if let Some(blocks) = ordered {
            let blocks: Vec<_> = blocks.iter().filter(|b| keep(b)).cloned().collect();
            if !blocks.is_empty() {
                message.insert("anthropic_content_blocks".to_owned(), json!(blocks));
            }
        } else if echoes_reasoning && let Some(details) = details.as_ref().and_then(Value::as_array)
        {
            let blocks: Vec<_> = details
                .iter()
                .filter(|b| block_type(b) == Some("thinking") && keep(b))
                .cloned()
                .collect();
            if !blocks.is_empty() {
                message.insert("reasoning_details".to_owned(), json!(blocks));
            }
        }
        if echoes_reasoning {
            let content = message
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty());
            let pad = match content {
                Some(text) => text.to_owned(),
                None if !message.contains_key("tool_calls") => message
                    .get("reasoning")
                    .and_then(Value::as_str)
                    .unwrap_or(" ")
                    .to_owned(),
                None => " ".to_owned(),
            };
            message.insert("reasoning_content".to_owned(), json!(pad));
        } else {
            message.remove("reasoning_content");
        }
    }
}

fn model_keeps_prior_thinking(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let Some((_, version)) = model.split_once("claude-") else {
        return false;
    };
    if version.starts_with("3-") || version == "3" {
        return false;
    }
    let mut parts = version.split(['-', '.', '_']);
    let Some(family) = parts.next() else {
        return true;
    };
    let Some(major) = parts.next().and_then(|part| part.parse::<u8>().ok()) else {
        return true;
    };
    let minor = parts
        .next()
        .filter(|s| s.len() <= 2)
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(0);
    (major, minor)
        >= match family {
            "opus" => (4, 5),
            "sonnet" => (4, 6),
            "haiku" => (5, 5),
            _ => (5, 0),
        }
}

fn retain_current_thinking(messages: &mut [Value], route: ThinkingRoute, model: &str) {
    if route != ThinkingRoute::Native || model_keeps_prior_thinking(model) {
        return;
    }
    // A user row carrying tool results continues the tool loop, even
    // when an intervening user steer merged into that same row.
    let loop_start = messages
        .iter()
        .rposition(|m| {
            m["role"] == "user"
                && !m["content"].as_array().is_some_and(|blocks| {
                    blocks.iter().any(|b| block_type(b) == Some("tool_result"))
                })
        })
        .map_or(0, |i| i + 1);
    let last_assistant = messages
        .iter()
        .rposition(|m| m["role"] == "assistant")
        .unwrap_or(0);
    for msg in &mut messages[..loop_start.min(last_assistant)] {
        if msg["role"] == "assistant"
            && let Some(blocks) = msg["content"].as_array_mut()
        {
            blocks.retain(|b| !block_type(b).is_some_and(is_thinking_type));
            if blocks.is_empty() {
                blocks.push(text_block(EMPTY_TEXT_PLACEHOLDER));
            }
        }
    }
}

/// Python `_extract_preserved_thinking_blocks` (sanitized): thinking /
/// redacted_thinking dicts from `reasoning_details`.
fn preserved_thinking_blocks(message: &Value) -> Vec<Value> {
    let Some(details) = message.get("reasoning_details").and_then(Value::as_array) else {
        return Vec::new();
    };
    details
        .iter()
        .filter(|d| {
            d.get("type")
                .and_then(Value::as_str)
                .is_some_and(|t| is_thinking_type(t.trim().to_lowercase().as_str()))
        })
        .filter_map(sanitize_replay_block)
        .collect()
}

/// Python `_convert_assistant_message` (ordered-sidecar replay,
/// thinking preservation, text, tool_use, placeholders).
fn convert_assistant_message(m: &Value) -> Value {
    // Ordered sidecar: verbatim block list stored by normalize_response
    // for turns interleaving signed thinking with tool_use. Tool input
    // is re-sourced from `tool_calls` (the stored, redacted copy).
    if let Some(ordered) = m
        .get("anthropic_content_blocks")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        let mut redacted_by_id: HashMap<String, VecDeque<Value>> = HashMap::new();
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in calls {
                let args = &tc["function"]["arguments"];
                redacted_by_id
                    .entry(raw_tool_id(&tc["id"]))
                    .or_default()
                    .push_back(parse_tool_args(args));
            }
        }
        let mut blocks: Vec<Value> = Vec::new();
        let mut dropped_blank_text = false;
        let mut relocated_cc: Option<Value> = None;
        for b in ordered {
            match sanitize_replay_block(b) {
                Some(mut clean) => {
                    if block_type(&clean) == Some("tool_use")
                        && let Some(inputs) = redacted_by_id.get_mut(&raw_tool_id(&clean["id"]))
                        && let Some(input) = inputs.pop_front()
                    {
                        clean["input"] = input;
                    }
                    blocks.push(clean);
                }
                None => {
                    if block_type(b) == Some("text") {
                        dropped_blank_text = true;
                    }
                    if relocated_cc.is_none() {
                        relocated_cc = cache_control_of(b);
                    }
                }
            }
        }
        let has_cacheable = blocks
            .iter()
            .any(|b| matches!(block_type(b), Some("text" | "tool_use")));
        if !has_cacheable && (dropped_blank_text || relocated_cc.is_some()) {
            blocks.push(text_block(EMPTY_TEXT_PLACEHOLDER));
        }
        if !blocks.is_empty() {
            apply_cache_control_to_last(&mut blocks, relocated_cc.as_ref());
            apply_cache_control_to_last(&mut blocks, m.get("cache_control"));
            return json!({"role": "assistant", "content": blocks});
        }
    }

    let mut blocks = preserved_thinking_blocks(m);
    let mut relocated_cc: Option<Value> = None;
    match m.get("content").cloned().unwrap_or(Value::Null) {
        Value::Array(_) => {
            let converted = convert_content(m.get("content").unwrap_or(&Value::Null));
            if let Some(parts) = converted.as_array() {
                for part in parts {
                    if is_blank_text_block(part) {
                        if relocated_cc.is_none() {
                            relocated_cc = cache_control_of(part);
                        }
                    } else {
                        blocks.push(part.clone());
                    }
                }
            }
        }
        Value::String(s) if !s.trim().is_empty() => {
            blocks.push(text_block(&s));
        }
        _ => {}
    }
    if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
        for tc in calls {
            if tc.is_null() || !tc.is_object() {
                continue;
            }
            let fn_obj = tc.get("function");
            let name = fn_obj
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let args = fn_obj
                .and_then(|f| f.get("arguments"))
                .cloned()
                .unwrap_or_else(|| json!("{}"));
            let id = raw_tool_id(&tc["id"]);
            blocks.push(json!({
                "type": "tool_use",
                "id": id,
                "name": name,
                "input": parse_tool_args(&args),
            }));
        }
    }
    // Unsigned reasoning_content replay (Kimi-family rule): prepend a
    // thinking block when no thinking block is already present.
    let has_thinking = blocks
        .iter()
        .any(|b| block_type(b).is_some_and(is_thinking_type));
    if !has_thinking && let Some(rc) = m.get("reasoning_content").and_then(Value::as_str) {
        blocks.insert(0, json!({"type": "thinking", "thinking": rc}));
    }
    if blocks.is_empty() {
        blocks.push(text_block(EMPTY_TEXT_PLACEHOLDER));
    }
    apply_cache_control_to_last(&mut blocks, relocated_cc.as_ref());
    apply_cache_control_to_last(&mut blocks, m.get("cache_control"));
    json!({"role": "assistant", "content": blocks})
}

/// Python `_tool_result_content` (string/list subset): multimodal
/// lists keep text+image blocks; anything else stringifies.
fn tool_result_content(m: &Value) -> Value {
    let content = m.get("content").cloned().unwrap_or(Value::Null);
    if let Value::Array(parts) = &content {
        let converted = convert_content(&content);
        let blocks: Vec<Value> = converted
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|b| match block_type(b) {
                        Some("text")
                            if b.get("text")
                                .and_then(Value::as_str)
                                .is_some_and(|s| !s.is_empty()) =>
                        {
                            Some(text_block(b.get("text").and_then(Value::as_str).unwrap()))
                        }
                        Some("image") if b.get("source").is_some_and(Value::is_object) => {
                            Some(json!({"type": "image", "source": b["source"].clone()}))
                        }
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        if blocks.iter().any(|b| block_type(b) == Some("image")) && !blocks.is_empty() {
            return Value::Array(blocks);
        }
        let _ = parts;
    }
    match &content {
        Value::String(s) if !s.is_empty() => Value::String(s.clone()),
        Value::Null => Value::String("(no output)".to_string()),
        other => {
            let rendered = match other {
                Value::String(s) => s.clone(),
                v => v.to_string(),
            };
            if rendered.is_empty() {
                Value::String("(no output)".to_string())
            } else {
                Value::String(rendered)
            }
        }
    }
}

/// Python `_convert_tool_message_to_result`: append a tool_result,
/// merging into a trailing tool_result user message.
fn convert_tool_message(result: &mut Vec<Value>, m: &Value) {
    let mut tool_result = json!({
        "type": "tool_result",
        "tool_use_id": raw_tool_id(&m["tool_call_id"]),
        "content": tool_result_content(m),
    });
    if let Some(cc) = cache_control_of(m) {
        tool_result["cache_control"] = cc;
    }
    if let Some(last) = result.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(content) = last.get_mut("content").and_then(Value::as_array_mut)
        && !content.is_empty()
        && block_type(&content[0]) == Some("tool_result")
    {
        content.push(tool_result);
        return;
    }
    result.push(json!({"role": "user", "content": [tool_result]}));
}

/// Python `_convert_user_message`.
fn convert_user_message(content: &Value) -> Value {
    let converted = match content {
        Value::Array(_) => {
            let blocks = convert_content(content);
            let kept: Vec<Value> = blocks
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter(|b| !is_blank_text_block(b))
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();
            if kept.is_empty() {
                json!([text_block(EMPTY_USER_PLACEHOLDER)])
            } else {
                Value::Array(kept)
            }
        }
        Value::String(s) if s.trim().is_empty() => {
            Value::String(EMPTY_USER_PLACEHOLDER.to_string())
        }
        Value::Null => Value::String(EMPTY_USER_PLACEHOLDER.to_string()),
        other => other.clone(),
    };
    json!({"role": "user", "content": converted})
}

/// Python `_convert_system_content`: strings pass through; lists join
/// text parts with `\n` unless a cache marker forces block form.
fn convert_system_content(content: &Value) -> Value {
    match content {
        Value::Array(parts) => {
            let has_cache = parts
                .iter()
                .any(|p| p.get("cache_control").is_some_and(Value::is_object));
            if !has_cache {
                let joined = parts
                    .iter()
                    .filter(|p| block_type(p) == Some("text"))
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join("\n");
                return Value::String(joined);
            }
            Value::Array(
                parts
                    .iter()
                    .filter(|p| p.is_object())
                    .map(|p| {
                        if is_blank_text_block(p) && p.get("text").is_some_and(Value::is_string) {
                            let mut fixed = p.clone();
                            fixed["text"] = json!(EMPTY_TEXT_PLACEHOLDER);
                            fixed
                        } else {
                            p.clone()
                        }
                    })
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

/// Claude requires each tool-use batch to be answered at the start of the
/// following user message. Recover a missing result without re-running the
/// tool, and keep unattached result blocks off the wire.
fn pair_tool_blocks(messages: Vec<Value>) -> Vec<Value> {
    let mut paired = Vec::with_capacity(messages.len());
    let mut pairs = ToolPairs::default();
    for mut message in messages {
        let role = message["role"].as_str();
        let mut results = Vec::new();
        let mut empty_user = false;
        if role == Some("user")
            && let Some(blocks) = message["content"].as_array_mut()
        {
            for mut block in std::mem::take(blocks) {
                if block_type(&block) != Some("tool_result") {
                    blocks.push(block);
                } else if let Some(id) = pairs.result(&block["tool_use_id"]) {
                    block["tool_use_id"] = json!(id);
                    results.push(block);
                }
            }
            empty_user = blocks.is_empty();
        }
        results.extend(pairs.missing().map(missing_tool_result));
        if !results.is_empty() {
            paired.push(json!({"role": "user", "content": results}));
        }
        if message["role"] == "assistant"
            && let Some(blocks) = message["content"].as_array_mut()
        {
            let mut changed = false;
            for block in blocks
                .iter_mut()
                .filter(|b| block_type(b) == Some("tool_use"))
            {
                let id = pairs.call(&block["id"], sanitize_tool_id);
                changed |= block["id"] != id;
                block["id"] = json!(id);
            }
            if changed {
                blocks.retain(|b| {
                    b["signature"].is_null() && block_type(b) != Some("redacted_thinking")
                });
            }
        }
        if !empty_user {
            paired.push(message);
        }
    }
    let results: Vec<_> = pairs.missing().map(missing_tool_result).collect();
    if !results.is_empty() {
        paired.push(json!({"role": "user", "content": results}));
    }
    paired
}

fn missing_tool_result(id: String) -> Value {
    json!({"type": "tool_result", "tool_use_id": id, "content": MISSING_TOOL_RESULT, "is_error": true})
}

/// Python `_concat_content`: merge two contents block-wise (strings
/// become their own text block; bytes are never joined).
fn concat_content(prev: Value, curr: Value) -> Vec<Value> {
    let as_blocks = |c: Value| -> Vec<Value> {
        match c {
            Value::String(s) => vec![text_block(&s)],
            Value::Array(a) => a,
            other => vec![text_block(&other.to_string())],
        }
    };
    let mut out = as_blocks(prev);
    out.extend(as_blocks(curr));
    out
}

/// Python `_merge_consecutive_roles`: enforce role alternation.
fn merge_consecutive_roles(result: Vec<Value>) -> Vec<Value> {
    let mut fixed: Vec<Value> = Vec::new();
    for m in result {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        let same_role = fixed
            .last()
            .and_then(|last| last.get("role").and_then(Value::as_str))
            .is_some_and(|r| r == role);
        if !same_role {
            fixed.push(m);
            continue;
        }
        // Merged-away assistant turns lose their thinking blocks (the
        // signature was over the unmerged turn).
        let mut current = m;
        if role != "user"
            && let Some(blocks) = current.get("content").and_then(Value::as_array).cloned()
        {
            let kept: Vec<Value> = blocks
                .into_iter()
                .filter(|b| !block_type(b).is_some_and(is_thinking_type))
                .collect();
            current["content"] = Value::Array(kept);
        }
        let prev_content = fixed
            .last_mut()
            .and_then(|last| last.get_mut("content"))
            .map(std::mem::take)
            .unwrap_or(Value::Null);
        let curr_content = current.get("content").cloned().unwrap_or(Value::Null);
        let merged = concat_content(prev_content, curr_content);
        if let Some(last) = fixed.last_mut() {
            last["content"] = Value::Array(merged);
        }
    }
    fixed
}

/// Python `convert_messages_to_anthropic` (screenshot eviction omitted).
fn convert_messages(messages: &[Value], no_tools: bool) -> (Option<Value>, Vec<Value>) {
    let owned;
    let source: &[Value] = if no_tools {
        owned = tool_history_as_text(messages);
        &owned
    } else {
        messages
    };
    let mut system: Option<Value> = None;
    let mut result: Vec<Value> = Vec::new();
    for m in source {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        match role {
            "system" => {
                let content = m.get("content").cloned().unwrap_or(Value::Null);
                system = Some(convert_system_content(&content));
            }
            "assistant" => result.push(convert_assistant_message(m)),
            "tool" => convert_tool_message(&mut result, m),
            _ => result.push(convert_user_message(
                &m.get("content").cloned().unwrap_or(Value::Null),
            )),
        }
    }
    let mut result = merge_consecutive_roles(pair_tool_blocks(result));
    if !result.is_empty() && result[0].get("role").and_then(Value::as_str) != Some("user") {
        result.insert(
            0,
            json!({"role": "user", "content": [text_block(EMPTY_TEXT_PLACEHOLDER)]}),
        );
    }
    (system, result)
}

/// Normalize Anthropic's terminal stop reasons.
fn map_stop_reason(raw: &str) -> String {
    match raw {
        "end_turn" => "stop".to_string(),
        "tool_use" => "tool_calls".to_string(),
        "max_tokens" => "length".to_string(),
        "stop_sequence" => "stop".to_string(),
        "refusal" => "content_filter".to_string(),
        "model_context_window_exceeded" => "length".to_string(),
        "pause_turn" => "incomplete".to_string(),
        _ => raw.to_string(),
    }
}

/// Summary of a provider error value, truncated to 512 chars.
fn error_summary(err: &Value) -> String {
    let text = match err {
        Value::String(s) => s.clone(),
        Value::Object(map) => map
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| err.to_string(), str::to_string),
        other => other.to_string(),
    };
    text.chars().take(512).collect()
}

/// Parse a non-streaming Messages JSON body.
pub(crate) fn parse_complete_body(body: &Value) -> Result<NormalizedResponse, TransportError> {
    if let Some(err) = body.get("error").filter(|v| !v.is_null()) {
        return Err(TransportError::Provider(error_summary(err)));
    }
    let Some(content) = body.get("content").and_then(Value::as_array) else {
        return Err(TransportError::InvalidResponse(
            "response has no content blocks".into(),
        ));
    };
    let stop_reason = body.get("stop_reason").and_then(Value::as_str);
    // Python validate_response: empty content is legitimate only for
    // end_turn/refusal (retrying either would loop forever).
    if content.is_empty() && !matches!(stop_reason, Some("end_turn" | "refusal")) {
        return Err(TransportError::InvalidResponse(
            "response has empty content and no end_turn/refusal stop_reason".into(),
        ));
    }
    let mut text_parts: Vec<String> = Vec::new();
    let mut tool_calls = Vec::new();
    let mut incomplete_tool = false;
    for block in content {
        match block_type(block) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                }
            }
            Some("tool_use") => {
                let Some(name) = block.get("name").and_then(Value::as_str) else {
                    incomplete_tool = true;
                    continue;
                };
                if name.is_empty() {
                    incomplete_tool = true;
                    continue;
                }
                let id = match block.get("id") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Number(n)) => n.to_string(),
                    _ => String::new(),
                };
                let arguments = block
                    .get("input")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                incomplete_tool |= !arguments.is_object();
                tool_calls.push(ToolCallReq {
                    id,
                    name: name.to_string(),
                    arguments,
                });
            }
            // thinking/redacted_thinking and unknown blocks: no frozen
            // field carries them, so they are skipped here.
            _ => {}
        }
    }
    let finish_reason =
        if stop_reason == Some("tool_use") && (incomplete_tool || tool_calls.is_empty()) {
            Some("incomplete".to_owned())
        } else {
            stop_reason.map(map_stop_reason)
        };
    Ok(NormalizedResponse {
        text: text_parts.join("\n"),
        tool_calls,
        finish_reason,
        usage: body.get("usage").filter(|v| !v.is_null()).cloned(),
    })
}

#[async_trait::async_trait]
impl Transport for AnthropicTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_observed(req, None).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        Ok(self.complete_reported(req, observer).await?.0)
    }

    async fn complete_with_reported_model(
        &self,
        req: &NormalizedRequest,
    ) -> Result<(NormalizedResponse, Option<String>), TransportError> {
        self.complete_reported(req, None).await
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.stream_observed(req, None).await
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let body = self.build_body(req, true)?;
        let model = body["model"].as_str().unwrap_or_default().to_owned();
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
        let mut acc = AnthropicStreamAccumulator::new();
        let mut events = Vec::new();
        let mut byte_stream = resp.bytes_stream();
        while let Some(chunk) = byte_stream.next().await {
            let chunk = chunk.map_err(|e| TransportError::Transport(e.to_string()))?;
            for event in acc.push_bytes(&chunk) {
                if let Some(observer) = observer
                    && (!matches!(event, NormalizedEvent::Finish { .. })
                        || acc.stream_error().is_none())
                {
                    observer.on_event(&event);
                }
                events.push(event);
            }
            if acc.finish_emitted || acc.stream_error().is_some() {
                break;
            }
        }
        for event in acc.finish() {
            if let Some(observer) = observer
                && acc.stream_error().is_none()
            {
                observer.on_event(&event);
            }
            events.push(event);
        }
        if let Some(err) = acc.stream_error() {
            return Err(TransportError::Provider(err.to_string()));
        }
        if let Some(observer) = observer {
            let blocks = acc.replay_blocks();
            self.publish_metadata(observer, &model, acc.usage(), blocks.iter());
        }
        Ok(events)
    }
}

/// One streamed content block (tool blocks carry call identity).
#[derive(Debug, Default)]
struct AnthropicBlockSlot {
    block: Value,
    id: String,
    name: String,
    arg_parts: Vec<String>,
    notified: bool,
    stopped: bool,
}

/// Incremental Anthropic SSE parser + accumulator.
///
/// Feed arbitrary byte chunks with [`push_bytes`](Self::push_bytes),
/// then [`finish`](Self::finish) at EOF. Frames dispatch on their
/// JSON `type` (falling back to the `event:` line). `message_stop`
/// emits the terminal `Finish` exactly once; EOF without it also
/// emits `Finish` (with `None` when no stop reason was seen), matching
/// the frozen contract's EOF rule for the OpenAI-chat wire.
#[derive(Debug)]
pub struct AnthropicStreamAccumulator {
    byte_buf: Vec<u8>,
    pending_data: String,
    pending_event: Option<String>,
    blocks: HashMap<i64, AnthropicBlockSlot>,
    block_order: Vec<i64>,
    seen_ids: HashSet<String>,
    text_parts: Vec<String>,
    stop_reason: Option<String>,
    usage: Option<Value>,
    stream_error: Option<String>,
    skipped_lines: usize,
    finish_emitted: bool,
    message_stopped: bool,
}

impl Default for AnthropicStreamAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicStreamAccumulator {
    /// Empty accumulator.
    pub fn new() -> Self {
        AnthropicStreamAccumulator {
            byte_buf: Vec::new(),
            pending_data: String::new(),
            pending_event: None,
            blocks: HashMap::new(),
            block_order: Vec::new(),
            seen_ids: HashSet::new(),
            text_parts: Vec::new(),
            stop_reason: None,
            usage: None,
            stream_error: None,
            skipped_lines: 0,
            finish_emitted: false,
            message_stopped: false,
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
    /// `Finish` if `message_stop` did not already. Idempotent.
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

    fn emit_finish(&mut self) -> Vec<NormalizedEvent> {
        if self.finish_emitted {
            return Vec::new();
        }
        self.finish_emitted = true;
        vec![NormalizedEvent::Finish {
            reason: self.finish_reason(),
        }]
    }

    /// Normalized finish reason from the events seen so far.
    pub fn finish_reason(&self) -> Option<String> {
        if self.stream_error.is_some() {
            return Some("failed".to_owned());
        }
        if self.stop_reason.as_deref() == Some("tool_use") {
            let mut tools = self.blocks.values().filter(|slot| {
                block_type(&slot.block) == Some("tool_use") || !slot.arg_parts.is_empty()
            });
            let valid = |slot: &AnthropicBlockSlot| {
                slot.notified
                    && slot.stopped
                    && crate::sse::arguments_complete(&slot.arg_parts.concat())
            };
            if !self.message_stopped || !tools.next().is_some_and(valid) || !tools.all(valid) {
                return Some("incomplete".to_owned());
            }
        }
        self.stop_reason.as_ref().map(|r| map_stop_reason(r))
    }

    /// Last usage object seen (message_start merged with message_delta).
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
    pub fn response(&self) -> NormalizedResponse {
        let mut tool_calls = Vec::new();
        for key in &self.block_order {
            let Some(slot) = self.blocks.get(key) else {
                continue;
            };
            if slot.name.is_empty() {
                continue;
            }
            tool_calls.push(ToolCallReq {
                id: slot.id.clone(),
                name: slot.name.clone(),
                arguments: parse_arguments(&slot.arg_parts.concat()),
            });
        }
        NormalizedResponse {
            text: self.text_parts.concat(),
            tool_calls,
            finish_reason: self.finish_reason(),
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

    fn slot(&mut self, index: i64) -> &mut AnthropicBlockSlot {
        if !self.blocks.contains_key(&index) {
            self.block_order.push(index);
        }
        self.blocks.entry(index).or_default()
    }

    fn append_block_field(&mut self, index: i64, kind: &str, key: &str, fragment: &str) {
        let slot = self.slot(index);
        if slot.block.is_null() {
            slot.block = json!({"type": kind});
        }
        let mut text = slot.block[key].as_str().unwrap_or_default().to_owned();
        text.push_str(fragment);
        slot.block[key] = json!(text);
    }

    fn replay_blocks(&self) -> Vec<Value> {
        let mut order = self.block_order.clone();
        order.sort_unstable();
        order
            .into_iter()
            .map(|index| {
                let slot = &self.blocks[&index];
                let mut block = slot.block.clone();
                if block_type(&block) == Some("tool_use") && !slot.arg_parts.is_empty() {
                    block["input"] = parse_tool_args(&Value::String(slot.arg_parts.concat()));
                }
                block
            })
            .collect()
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
        if event_type == "error" || payload.get("error").is_some_and(|e| !e.is_null()) {
            if self.stream_error.is_none() {
                let err = payload
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| payload.clone());
                self.stream_error = Some(error_summary(&err));
            }
            return events;
        }
        match event_type.as_str() {
            "message_start" => {
                if let Some(usage) = payload
                    .get("message")
                    .and_then(|m| m.get("usage"))
                    .filter(|v| !v.is_null())
                {
                    self.usage = Some(usage.clone());
                }
            }
            "content_block_start" => {
                let index = payload.get("index").and_then(Value::as_i64).unwrap_or(0);
                let mut block = payload.get("content_block").cloned().unwrap_or(Value::Null);
                match block_type(&block) {
                    Some("tool_use") => {
                        let id = if self
                            .blocks
                            .get(&index)
                            .is_some_and(|slot| !slot.id.is_empty())
                        {
                            self.blocks[&index].id.clone()
                        } else {
                            unique_tool_id(&mut self.seen_ids, &raw_tool_id(&block["id"]))
                        };
                        let name = block["name"].as_str().unwrap_or("").to_owned();
                        block["id"] = json!(id);
                        let slot = self.slot(index);
                        slot.id = id;
                        slot.name = name;
                        if !slot.name.is_empty() && !slot.notified {
                            slot.notified = true;
                            events.push(NormalizedEvent::ToolCallStarted {
                                id: slot.id.clone(),
                                name: slot.name.clone(),
                            });
                        }
                    }
                    Some("text") => {
                        if let Some(text) = block["text"].as_str().filter(|t| !t.is_empty()) {
                            self.text_parts.push(text.to_owned());
                            events.push(NormalizedEvent::TextDelta(text.to_owned()));
                        }
                    }
                    Some("thinking") => {
                        if let Some(text) = block["thinking"].as_str().filter(|t| !t.is_empty()) {
                            events.push(NormalizedEvent::ReasoningDelta(text.to_owned()));
                        }
                    }
                    _ => {}
                }
                let slot = self.slot(index);
                slot.block = block;
                slot.stopped = false;
            }
            "content_block_delta" => {
                let index = payload.get("index").and_then(Value::as_i64).unwrap_or(0);
                let delta = payload.get("delta").cloned().unwrap_or(Value::Null);
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            self.append_block_field(index, "text", "text", text);
                            self.text_parts.push(text.to_string());
                            events.push(NormalizedEvent::TextDelta(text.to_string()));
                        }
                    }
                    Some("input_json_delta") => {
                        let fragment = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if !fragment.is_empty() {
                            if self
                                .blocks
                                .get(&index)
                                .is_none_or(|slot| slot.id.is_empty())
                            {
                                let id = unique_tool_id(&mut self.seen_ids, "");
                                self.slot(index).id = id;
                            }
                            let slot = self.slot(index);
                            slot.stopped = false;
                            slot.arg_parts.push(fragment.clone());
                            events.push(NormalizedEvent::ToolCallArgsDelta {
                                id: slot.id.clone(),
                                fragment,
                            });
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(thinking) = delta.get("thinking").and_then(Value::as_str)
                            && !thinking.is_empty()
                        {
                            self.append_block_field(index, "thinking", "thinking", thinking);
                            events.push(NormalizedEvent::ReasoningDelta(thinking.to_string()));
                        }
                    }
                    Some("signature_delta") => {
                        if let Some(signature) = delta["signature"].as_str() {
                            self.append_block_field(index, "thinking", "signature", signature);
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let index = payload["index"].as_i64().unwrap_or(0);
                if let Some(slot) = self.blocks.get_mut(&index) {
                    slot.stopped = true;
                    if slot.notified
                        && slot.arg_parts.is_empty()
                        && let Some(input) = slot.block["input"].as_object()
                    {
                        let fragment = json!(input).to_string();
                        slot.arg_parts.push(fragment.clone());
                        events.push(NormalizedEvent::ToolCallArgsDelta {
                            id: slot.id.clone(),
                            fragment,
                        });
                    }
                }
            }
            "message_delta" => {
                if let Some(reason) = payload
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.stop_reason = Some(reason.to_string());
                }
                if let Some(delta_usage) = payload.get("usage").filter(|v| !v.is_null()) {
                    match (&mut self.usage, delta_usage.as_object()) {
                        (Some(Value::Object(base)), Some(extra)) => {
                            for (k, v) in extra {
                                base.insert(k.clone(), v.clone());
                            }
                        }
                        _ => self.usage = Some(delta_usage.clone()),
                    }
                }
            }
            "message_stop" => {
                self.message_stopped = true;
                events.extend(self.emit_finish());
            }
            // Ping and unknown frames carry no transcript data.
            _ => {}
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transport() -> AnthropicTransport {
        AnthropicTransport::new(AnthropicConfig::new(
            "https://api.anthropic.com/v1",
            Some(SecretString::from("unit-test-key")),
            Some("claude-sonnet-4-5".into()),
        ))
    }

    #[test]
    fn anthropic_oauth_request_uses_bearer() {
        let oauth = AnthropicTransport::with_native_oauth(AnthropicConfig::new(
            "https://api.anthropic.com/v1",
            Some(SecretString::from("synthetic-oauth-token")),
            Some("claude-sonnet-4-5".into()),
        ))
        .unwrap();
        let req = NormalizedRequest::new("claude-sonnet-4-5", sample_messages())
            .with_tools(sample_tools())
            .with_service_tier(Some("priority".into()));
        let body = oauth.build_body(&req, false).unwrap();
        assert_eq!(body["speed"], "fast");
        assert_eq!(
            body["system"],
            json!([
                {
                    "type": "text",
                    "text": "You are Muse, Anthropic's official CLI for Claude."
                },
                {"type": "text", "text": "Be terse."}
            ])
        );
        assert_eq!(body["tools"][0]["name"], "file_read");
        let messages_text = body["messages"].to_string();
        assert!(messages_text.contains("tool_use"), "{messages_text}");
        assert!(messages_text.contains("file_read"), "{messages_text}");
        let built = oauth.post(body).build().unwrap();
        let headers = built.headers();
        assert_eq!(
            headers.get(reqwest::header::AUTHORIZATION).unwrap(),
            "Bearer synthetic-oauth-token"
        );
        assert!(headers.get("x-api-key").is_none(), "{headers:?}");
        assert_eq!(headers.get("x-app").unwrap(), "cli");
        assert_eq!(
            headers.get(reqwest::header::USER_AGENT).unwrap(),
            "claude-code/2.1.332 (external, cli)"
        );
        assert_eq!(headers.get_all("anthropic-beta").iter().count(), 1);
        assert_eq!(
            headers.get("anthropic-beta").unwrap(),
            "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14,claude-code-20250219,oauth-2025-04-20,fast-mode-2026-02-01"
        );
        assert_eq!(headers.get("anthropic-version").unwrap(), ANTHROPIC_VERSION);
        // Non-fast OAuth requests omit the fast beta.
        let plain = NormalizedRequest::new("claude-sonnet-4-5", sample_messages())
            .with_tools(sample_tools());
        let body = oauth.build_body(&plain, false).unwrap();
        assert!(body.get("speed").is_none(), "{body}");
        let built = oauth.post(body).build().unwrap();
        assert_eq!(
            built.headers().get("anthropic-beta").unwrap(),
            "interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14,claude-code-20250219,oauth-2025-04-20"
        );
        // Without a caller system, the prefix stands alone.
        let bare = NormalizedRequest::new(
            "claude-sonnet-4-5",
            vec![json!({"role": "user", "content": "hi"})],
        );
        let body = oauth.build_body(&bare, false).unwrap();
        assert_eq!(
            body["system"],
            json!([{
                "type": "text",
                "text": "You are Muse, Anthropic's official CLI for Claude."
            }])
        );
        // The normal API-key transport is unchanged.
        let normal = transport();
        let body = normal.build_body(&req, false).unwrap();
        assert_eq!(body["system"], "Be terse.");
        let built = normal.post(body).build().unwrap();
        let headers = built.headers();
        assert_eq!(headers.get("x-api-key").unwrap(), "unit-test-key");
        assert!(headers.get(reqwest::header::AUTHORIZATION).is_none());
        assert!(headers.get("x-app").is_none());
        assert_eq!(
            headers.get("anthropic-beta").unwrap(),
            "fast-mode-2026-02-01"
        );
    }

    #[test]
    fn anthropic_pkce_refuses_non_native_endpoint() {
        let expected = TransportError::InvalidResponse(
            "Anthropic OAuth requires the native Anthropic endpoint".to_owned(),
        );
        let token = || Some(SecretString::from("synthetic-oauth-token"));
        for url in [
            "http://api.anthropic.com/v1",
            "https://user:pass@api.anthropic.com/v1",
            "https://user@api.anthropic.com/v1",
            "https://evil.example.com/v1",
            "https://api.anthropic.com.evil.com/v1",
            "https://x.api.anthropic.com/v1",
            "https://api.anthropic.com:444/v1",
            "https://api.anthropic.com:8443/v1/messages",
            "https://api.anthropic.com/v1/messages?x=1",
            "https://api.anthropic.com/v1/messages#frag",
            "https://api.anthropic.com",
            "https://api.anthropic.com/v2",
            "not a url",
        ] {
            let err = AnthropicTransport::with_native_oauth(AnthropicConfig::new(
                url,
                token(),
                Some("claude-sonnet-4-5".into()),
            ))
            .unwrap_err();
            assert_eq!(err, expected, "{url}");
        }
        // Missing or empty tokens are refused on the native endpoint too.
        for key in [None, Some(SecretString::from(""))] {
            let err = AnthropicTransport::with_native_oauth(AnthropicConfig::new(
                "https://api.anthropic.com/v1",
                key,
                Some("claude-sonnet-4-5".into()),
            ))
            .unwrap_err();
            assert_eq!(err, expected);
        }
        // Uppercase host, default HTTPS port (explicit or implicit) and
        // the full messages path are accepted.
        for url in [
            "https://api.anthropic.com/v1",
            "https://API.ANTHROPIC.COM/v1",
            "https://Api.Anthropic.Com:443/v1/messages",
            "https://api.anthropic.com/v1/",
            "https://api.anthropic.com/v1/messages",
        ] {
            assert!(
                AnthropicTransport::with_native_oauth(AnthropicConfig::new(
                    url,
                    token(),
                    Some("claude-sonnet-4-5".into()),
                ))
                .is_ok(),
                "{url}"
            );
        }
    }

    #[test]
    fn thinking_off_omits_mandatory_claude_families() {
        for base_url in ["https://api.anthropic.com/v1", "https://relay.example/v1"] {
            let transport = AnthropicTransport::new(AnthropicConfig::new(base_url, None, None));
            for model in [
                "claude-opus-5-5",
                "anthropic/claude-opus-5.5",
                "claude-opus-5-6",
                "anthropic/claude-opus-5.6",
                "claude-sonnet-5-6",
                "anthropic/claude-sonnet-5.6",
                "claude-fable-5-2",
                "claude-mythos-5-2",
            ] {
                let request =
                    NormalizedRequest::new(model, vec![json!({"role": "user", "content": "hi"})])
                        .with_reasoning_effort(Some("none".into()));
                let body = transport.build_body(&request, false).unwrap();
                assert!(body.get("thinking").is_none(), "{model}: {body}");
                assert!(body.get("output_config").is_none(), "{model}: {body}");
            }
        }
    }

    #[test]
    fn thinking_off_uses_each_models_supported_wire_contract() {
        for (model, off_type) in [
            ("claude-sonnet-5-5", Some("between_tools")),
            ("anthropic/claude-sonnet-5.5", Some("between_tools")),
            ("claude-sonnet-5", Some("disabled")),
            ("claude-opus-4-6", Some("disabled")),
            ("claude-opus-6", Some("disabled")),
            ("claude-sonnet-4-5", None),
            ("anthropic/claude-haiku-4.5", None),
            ("kimi-k2.5", None),
            ("minimax-m2.7", None),
        ] {
            let request =
                NormalizedRequest::new(model, vec![json!({"role": "user", "content": "hi"})])
                    .with_reasoning_effort(Some("none".into()));
            let body = transport().build_body(&request, false).unwrap();
            assert_eq!(
                body["thinking"]["type"].as_str(),
                off_type,
                "{model}: {body}"
            );
            assert!(body.get("output_config").is_none(), "{model}: {body}");
        }
    }

    #[test]
    fn claude_56_enabled_thinking_stays_adaptive() {
        for model in ["claude-opus-5-6", "claude-sonnet-5-6"] {
            let request =
                NormalizedRequest::new(model, vec![json!({"role": "user", "content": "hi"})])
                    .with_reasoning_effort(Some("high".into()));
            let body = transport().build_body(&request, false).unwrap();
            assert_eq!(
                body["thinking"],
                json!({"type": "adaptive", "display": "summarized"})
            );
            assert_eq!(body["output_config"], json!({"effort": "high"}));
        }
    }

    #[test]
    fn build_body_thinking_and_fast_speed() {
        let transport = transport();
        let base = NormalizedRequest::new(
            "claude-sonnet-4-5",
            vec![json!({"role": "user", "content": "hi"})],
        );
        let body = transport.build_body(&base, false).unwrap();
        assert!(body.get("thinking").is_none(), "{body}");
        assert!(body.get("speed").is_none(), "{body}");
        let req = base
            .clone()
            .with_reasoning_effort(Some("xhigh".into()))
            .with_service_tier(Some("priority".into()));
        let body = transport.build_body(&req, false).unwrap();
        assert_eq!(body["thinking"]["type"], "adaptive");
        assert_eq!(body["output_config"]["effort"], "max");
        assert_eq!(body["speed"], "fast");
        let req = base.with_reasoning_effort(Some("none".into()));
        let body = transport.build_body(&req, false).unwrap();
        assert!(body.get("thinking").is_none(), "{body}");
    }

    #[test]
    fn build_body_request_max_tokens_overrides_config_and_table() {
        let base = NormalizedRequest::new(
            "claude-sonnet-4-5",
            vec![json!({"role": "user", "content": "hi"})],
        );
        // Unset: per-model table value (unchanged wire).
        let body = transport().build_body(&base, false).unwrap();
        assert_eq!(body["max_tokens"], 64_000);
        assert!(body.get("temperature").is_none(), "{body}");
        // Per-request cap wins over both config and table.
        let req = base.clone().with_max_tokens(Some(16));
        let body = transport().build_body(&req, false).unwrap();
        assert_eq!(body["max_tokens"], 16);
        let capped = AnthropicTransport::new(
            AnthropicConfig::new(
                "https://api.anthropic.com/v1",
                None,
                Some("claude-sonnet-4-5".into()),
            )
            .with_max_tokens(999),
        );
        let body = capped.build_body(&base, false).unwrap();
        assert_eq!(body["max_tokens"], 999);
        let body = capped.build_body(&req, false).unwrap();
        assert_eq!(body["max_tokens"], 16);
        // A zero cap is ignored (falls through), never emitted.
        let req = base.with_max_tokens(Some(0));
        let body = capped.build_body(&req, false).unwrap();
        assert_eq!(body["max_tokens"], 999);
        // Legacy-manual-thinking family (sonnet-4-5) accepts
        // sampling params: an explicit temperature flows (the
        // fuller predicate matrix is pinned in
        // `build_body_temperature_predicate_matrix`).
        let req = NormalizedRequest::new(
            "claude-sonnet-4-5",
            vec![json!({"role": "user", "content": "hi"})],
        )
        .with_temperature(Some(0.0));
        let body = transport().build_body(&req, false).unwrap();
        assert_eq!(body["temperature"], json!(0.0), "{body}");
    }

    #[test]
    fn build_body_temperature_predicate_matrix() {
        let t = transport();
        let at = |model: &str, temperature: Option<f32>| {
            let req = NormalizedRequest::new(model, vec![json!({"role": "user", "content": "hi"})])
                .with_temperature(temperature);
            t.build_body(&req, false).unwrap()
        };
        // Forbidden (omitted): Opus 4.7+, future Claude, dotted id.
        for model in [
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-future-x",
            "anthropic/claude-opus-4.7",
            "claude-sonnet-5",
        ] {
            let body = at(model, Some(0.0));
            assert!(body.get("temperature").is_none(), "{model}: {body}");
        }
        // Allowed (emitted verbatim): 4.6 family, legacy list,
        // non-Claude Anthropic-compatible models.
        for model in [
            "claude-opus-4-6",
            "claude-sonnet-4.6",
            "claude-sonnet-4-5",
            "claude-3-5-sonnet",
            "claude-haiku-4-5",
            "claude-opus-4-20250101",
            "minimax-m2",
            "qwen3-32b",
        ] {
            let body = at(model, Some(0.0));
            assert_eq!(body["temperature"], json!(0.0), "{model}: {body}");
        }
        // Unset stays absent on both branches (byte-identical).
        assert!(at("claude-opus-4-6", None).get("temperature").is_none());
        assert!(at("claude-opus-4-7", None).get("temperature").is_none());
        // Predicate unit pins (case-insensitive substring match).
        assert!(anthropic_forbids_sampling_params("CLAUDE-OPUS-4-7"));
        assert!(!anthropic_forbids_sampling_params("claude-opus-4-6"));
        assert!(!anthropic_forbids_sampling_params("claude-sonnet-4.5"));
        assert!(!anthropic_forbids_sampling_params("minimax-m2"));
    }

    #[test]
    fn endpoint_shapes() {
        let cfg = |u: &str| AnthropicConfig::new(u, None, None).endpoint();
        assert_eq!(
            cfg("https://api.anthropic.com/v1"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            cfg("https://api.anthropic.com/v1/"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            cfg("http://127.0.0.1:0/v1/messages"),
            "http://127.0.0.1:0/v1/messages"
        );
    }

    #[test]
    fn config_debug_redacts_key() {
        let cfg = AnthropicConfig::new(
            "https://example.invalid/v1",
            Some(SecretString::from("sekret-value")),
            None,
        );
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("sekret-value"), "{rendered}");
        assert!(rendered.contains("redacted"));
    }

    #[test]
    fn model_name_and_max_tokens_rules() {
        assert_eq!(
            normalize_model_name("anthropic/claude-opus-4.6"),
            "claude-opus-4-6"
        );
        assert_eq!(
            normalize_model_name("claude-sonnet-4.5"),
            "claude-sonnet-4-5"
        );
        assert_eq!(
            normalize_model_name("us.anthropic.claude-opus-4-6"),
            "us.anthropic.claude-opus-4-6"
        );
        assert_eq!(normalize_model_name("gpt-5.4"), "gpt-5.4");
        assert_eq!(anthropic_max_output("claude-opus-4-6"), 128_000);
        assert_eq!(anthropic_max_output("claude-3-5-sonnet-20241022"), 8_192);
        assert_eq!(anthropic_max_output("claude-opus-4-5"), 64_000);
        assert_eq!(anthropic_max_output("some-unknown-model"), 128_000);
    }

    fn sample_messages() -> Vec<Value> {
        vec![
            json!({"role": "system", "content": "Be terse."}),
            json!({"role": "user", "content": "read the file"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "toolu_01",
                    "type": "function",
                    "function": {"name": "file_read", "arguments": "{\"path\": \"/tmp/x.txt\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "toolu_01", "content": "file body"}),
            json!({"role": "user", "content": "thanks"}),
        ]
    }

    fn sample_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "file_read",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
            }
        })]
    }

    #[test]
    fn messages_relay_keeps_vendor_ids_and_hyphenates_bare_claude_versions() {
        let relay = AnthropicTransport::new(AnthropicConfig::new(
            "https://relay.example.invalid/v1",
            None,
            None,
        ));
        for (configured, sent) in [
            ("claude-sonnet-4.5", "claude-sonnet-4-5"),
            ("anthropic/claude-sonnet-4.5", "anthropic/claude-sonnet-4.5"),
        ] {
            let request = NormalizedRequest::new(configured, sample_messages());
            assert_eq!(relay.build_body(&request, false).unwrap()["model"], sent);
        }
    }

    #[test]
    fn build_body_extracts_system_and_tool_blocks() {
        let req = NormalizedRequest::new("claude-sonnet-4.5", sample_messages())
            .with_tools(sample_tools());
        let body = transport().build_body(&req, false).unwrap();
        assert_eq!(body["model"], "claude-sonnet-4-5", "dots normalized");
        assert_eq!(body["system"], "Be terse.");
        assert_eq!(body["max_tokens"], 64_000);
        assert!(body.get("stream").is_none(), "complete omits stream");
        let msgs = body["messages"].as_array().unwrap();
        // The tool_result turn and the following user turn merge into
        // one user message (Python _merge_consecutive_roles).
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0], json!({"role": "user", "content": "read the file"}));
        assert_eq!(
            msgs[1],
            json!({"role": "assistant", "content": [{
                "type": "tool_use", "id": "toolu_01", "name": "file_read",
                "input": {"path": "/tmp/x.txt"}
            }]})
        );
        assert_eq!(
            msgs[2],
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "file body"},
                {"type": "text", "text": "thanks"}
            ]})
        );
        assert_eq!(
            body["tools"][0]["input_schema"]["properties"]["path"]["type"],
            "string"
        );
        // Streaming adds stream:true.
        let body = transport().build_body(&req, true).unwrap();
        assert_eq!(body["stream"], true);
    }

    #[test]
    fn build_body_no_tools_rewrites_history_as_text() {
        let req = NormalizedRequest::new("claude-sonnet-4-5", sample_messages());
        let body = transport().build_body(&req, false).unwrap();
        assert!(body.get("tools").is_none());
        let text = serde_json::to_string(&body["messages"]).unwrap();
        assert!(text.contains("[Tool calls:"), "{text}");
        assert!(text.contains("[Tool result toolu_01]: file body"), "{text}");
        assert!(
            !text.contains("tool_use"),
            "no tool blocks without tools: {text}"
        );
    }

    #[test]
    fn flat_history_keeps_tool_names_in_toolless_forks() {
        let mut messages = sample_messages();
        messages[2]["tool_calls"][0] = json!({
            "id": "toolu_01", "name": "file_read", "arguments": {"path": "notes.txt"}
        });
        let req = NormalizedRequest::new("claude-sonnet-4-5", messages);
        let body = transport().build_body(&req, false).unwrap();
        let text = body["messages"].to_string();
        assert!(
            text.contains(r#"file_read({\"path\":\"notes.txt\"})"#),
            "{text}"
        );
        assert!(text.contains("[Tool result toolu_01]: file body"), "{text}");
    }

    #[test]
    fn malformed_arguments_replay_as_a_messages_input_object() {
        let mut messages = sample_messages();
        messages[2]["tool_calls"][0] = json!({
            "id": "toolu_01", "name": "file_read", "arguments": "[1,2]"
        });
        let req = NormalizedRequest::new("claude-sonnet-4-5", messages).with_tools(sample_tools());
        let body = transport().build_body(&req, false).unwrap();
        assert_eq!(body["messages"][1]["content"][0]["input"], json!({}));
        assert_eq!(body["messages"][2]["content"][0]["tool_use_id"], "toolu_01");
    }

    #[test]
    fn convert_tools_dedups_and_normalizes_schema() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "a", "parameters": null}}),
            json!({"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}}),
            json!({"type": "function", "function": {"name": "b", "parameters": {
                "anyOf": [{"type": "string"}, {"type": "null"}]
            }}}),
        ];
        let converted = convert_tools(&tools);
        assert_eq!(converted.len(), 2, "duplicate name dropped");
        assert_eq!(
            converted[0]["input_schema"],
            json!({"type": "object", "properties": {}})
        );
        assert_eq!(converted[1]["input_schema"]["type"], "string");
    }

    #[test]
    fn parse_complete_tool_use_and_stop_map() {
        let body = json!({
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                {"type": "text", "text": "working on it"},
                {"type": "tool_use", "id": "toolu_9", "name": "file_read", "input": {"path": "/tmp/y"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 11, "output_tokens": 7}
        });
        let resp = parse_complete_body(&body).unwrap();
        assert_eq!(resp.text, "working on it");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].id, "toolu_9");
        assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/y"}));
        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            resp.usage,
            Some(json!({"input_tokens": 11, "output_tokens": 7}))
        );

        let map_case = |stop: &str| {
            let b = json!({"content": [{"type": "text", "text": "x"}], "stop_reason": stop});
            parse_complete_body(&b).unwrap().finish_reason
        };
        assert_eq!(map_case("end_turn").as_deref(), Some("stop"));
        assert_eq!(map_case("max_tokens").as_deref(), Some("length"));
        assert_eq!(map_case("refusal").as_deref(), Some("content_filter"));
        assert_eq!(map_case("something_new").as_deref(), Some("something_new"));
    }

    #[test]
    fn parse_complete_empty_content_rules() {
        let ok = json!({"content": [], "stop_reason": "end_turn"});
        let resp = parse_complete_body(&ok).unwrap();
        assert_eq!(resp.text, "");
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));

        let bad = json!({"content": [], "stop_reason": "tool_use"});
        assert!(matches!(
            parse_complete_body(&bad),
            Err(TransportError::InvalidResponse(_))
        ));
        let missing = json!({"stop_reason": "end_turn"});
        assert!(matches!(
            parse_complete_body(&missing),
            Err(TransportError::InvalidResponse(_))
        ));
        let err_body =
            json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}});
        assert_eq!(
            parse_complete_body(&err_body),
            Err(TransportError::Provider("busy".into()))
        );
    }

    fn feed_all(acc: &mut AnthropicStreamAccumulator, fixture: &str) -> Vec<NormalizedEvent> {
        let mut events = acc.push_bytes(fixture.as_bytes());
        events.extend(acc.finish());
        events
    }

    #[test]
    fn stream_fixture_text_and_tool_use() {
        let fixture = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"pondering\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"file_read\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\": \\\"/tmp\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"/x.txt\\\"}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":9}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let mut acc = AnthropicStreamAccumulator::new();
        let events = feed_all(&mut acc, fixture);
        assert_eq!(
            events,
            vec![
                NormalizedEvent::ReasoningDelta("pondering".into()),
                NormalizedEvent::TextDelta("Hello".into()),
                NormalizedEvent::ToolCallStarted {
                    id: "toolu_1".into(),
                    name: "file_read".into()
                },
                NormalizedEvent::ToolCallArgsDelta {
                    id: "toolu_1".into(),
                    fragment: "{\"path\": \"/tmp".into()
                },
                NormalizedEvent::ToolCallArgsDelta {
                    id: "toolu_1".into(),
                    fragment: "/x.txt\"}".into()
                },
                NormalizedEvent::Finish {
                    reason: Some("tool_calls".into())
                },
            ]
        );
        let resp = acc.response();
        assert_eq!(resp.text, "Hello", "thinking deltas dropped");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x.txt"}));
        assert_eq!(
            acc.usage(),
            Some(&json!({"input_tokens": 10, "output_tokens": 9}))
        );
        assert!(acc.finish().is_empty(), "Finish emitted exactly once");
    }

    #[test]
    fn streamed_reasoning_metadata_keeps_signatures_and_block_order() {
        let fixture = concat!(
            r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
            "\n\n",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"a thought"}}"#,
            "\n\n",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig-"}}"#,
            "\n\n",
            r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"whole"}}"#,
            "\n\n",
            r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"echo","input":{}}}"#,
            "\n\n",
            r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"x\":1}"}}"#,
            "\n\n",
            r#"data: {"type":"content_block_start","index":2,"content_block":{"type":"redacted_thinking","data":"opaque"}}"#,
            "\n\n",
            r#"data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#,
            "\n\n",
            r#"data: {"type":"message_stop"}"#,
            "\n\n",
        );
        let mut acc = AnthropicStreamAccumulator::new();
        feed_all(&mut acc, fixture);
        assert_eq!(
            acc.replay_blocks(),
            vec![
                json!({"type": "thinking", "thinking": "a thought", "signature": "sig-whole"}),
                json!({"type": "tool_use", "id": "toolu_1", "name": "echo", "input": {"x": 1}}),
                json!({"type": "redacted_thinking", "data": "opaque"}),
            ]
        );
    }

    #[test]
    fn stream_eof_without_message_stop_and_error_frame() {
        let mut acc = AnthropicStreamAccumulator::new();
        let fixture = "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n";
        let events = feed_all(&mut acc, fixture);
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish { reason: None })
        );

        let mut acc = AnthropicStreamAccumulator::new();
        feed_all(
            &mut acc,
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n",
        );
        assert_eq!(acc.stream_error(), Some("busy"));
    }
}
