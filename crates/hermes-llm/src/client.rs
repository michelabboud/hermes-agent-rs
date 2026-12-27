//! OpenAI-chat wire transport over `reqwest`.
//!
//! Wire semantics ported from Python `agent/transports/chat_completions.py`
//! (the subset the frozen contract needs):
//!
//! - Request body is exactly `{model, messages[, tools], stream}`;
//!   `tools` is omitted when empty (Python `_base_kwargs`: `if tools:`).
//!   `complete()` always sends `stream: false`, `stream()` always
//!   `stream: true`, whatever the request's intent flag says.
//! - Non-streaming answers parse `choices[0].message`: content via the
//!   same text-flattening as streaming, `tool_calls[]` via
//!   `_normalize_tool_call` rules (entries lacking `function.name` are
//!   dropped; null arguments become `{}`), finish reason via
//!   `normalize_finish_reason`, usage passed through verbatim.
//! - A sole-payload structured refusal (`message.refusal` with empty
//!   content and no tool calls) is promoted to text with finish reason
//!   `content_filter`, mirroring `normalize_response`.
//! - Missing/empty `choices` is `InvalidResponse` (Python
//!   `validate_response` rejects it; the transport layer surfaces it
//!   rather than fabricating a stop). The router-timeout shim sentinel
//!   is agent-layer retry policy in Python and stays there; this
//!   transport returns it as ordinary text.
//! - HTTP non-2xx is `Provider` (status + truncated body); network
//!   failures are `Transport`; unparseable 2xx bodies are
//!   `InvalidResponse`. The API key travels only in the
//!   `Authorization` header and never appears in errors or `Debug`.

use std::collections::HashSet;
use std::sync::Mutex;

use futures::StreamExt;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};

use crate::model_route::{
    chat_provider_for_host, host_matches, hostname_of, is_openai_api_host,
    normalize_model_for_provider,
};
use crate::sse::{SseAccumulator, flatten_text, normalize_finish_reason, parse_arguments};
use crate::tool_history::{MISSING_TOOL_RESULT, ToolPairs, normalize_tool_calls};
use crate::types::{
    EventObserver, NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport,
    TransportError,
};
use crate::{CodexConfig, CodexTransport};

/// Configuration for [`OpenAiChatTransport`].
///
/// `Debug` is hand-written so the API key can never leak through logs.
#[derive(Clone)]
pub struct OpenAiChatConfig {
    /// API root, with or without trailing slash, e.g.
    /// `https://api.openai.com/v1`. A value already ending in
    /// `/chat/completions` is used as the endpoint verbatim.
    pub base_url: String,
    /// Bearer key, when the endpoint requires one.
    pub api_key: Option<SecretString>,
    /// Model used when a request's model is empty.
    pub default_model: Option<String>,
}

impl std::fmt::Debug for OpenAiChatConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiChatConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("default_model", &self.default_model)
            .finish()
    }
}

impl OpenAiChatConfig {
    /// Config with an explicit base URL and optional key/default model.
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<SecretString>,
        default_model: Option<String>,
    ) -> Self {
        OpenAiChatConfig {
            base_url: base_url.into(),
            api_key,
            default_model,
        }
    }

    /// Chat-completions endpoint URL for this config.
    pub fn endpoint(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        }
    }

    /// Select the wire from the resolved endpoint, including per-credential
    /// endpoints. The direct API key is forwarded only as a bearer token.
    pub fn into_transport(self) -> std::sync::Arc<dyn Transport> {
        if let Some(config) = self.responses_config() {
            std::sync::Arc::new(CodexTransport::new(config))
        } else {
            std::sync::Arc::new(OpenAiChatTransport::new(self))
        }
    }

    fn responses_config(&self) -> Option<CodexConfig> {
        let mut url = reqwest::Url::parse(self.base_url.trim()).ok()?;
        let host = hostname_of(&self.base_url);
        let openai = is_openai_api_host(&host);
        if !openai && !matches!(host.as_str(), "api.meta.ai" | "api.router.com") {
            return None;
        }
        let path = url.path().trim_end_matches('/');
        let path = path.strip_suffix("/chat/completions").unwrap_or(path);
        let path = if openai && path.is_empty() {
            "/v1"
        } else {
            path
        };
        let path = if path.ends_with("/responses") {
            path.to_owned()
        } else {
            format!("{path}/responses")
        };
        url.set_path(&path);
        Some(CodexConfig::new(
            url.to_string(),
            self.api_key.clone(),
            self.default_model.clone(),
        ))
    }
}

/// Detail fragments (matched case-insensitively) that, together with
/// `stream_options`, mark a provider rejection of that field. Mirrors
/// Python `chat_completion_helpers._rejects_stream_options`.
const STREAM_OPTIONS_REJECTION_MARKERS: [&str; 5] = [
    "extra",
    "not supported",
    "unrecognized",
    "unexpected",
    "unknown",
];

/// `Transport` for OpenAI-compatible chat-completions endpoints.
pub struct OpenAiChatTransport {
    client: reqwest::Client,
    config: OpenAiChatConfig,
    /// Wire models proven to reject `stream_options`; later streamed
    /// requests for these models omit the option up front.
    stream_options_rejected_models: Mutex<HashSet<String>>,
}

impl std::fmt::Debug for OpenAiChatTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiChatTransport")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl OpenAiChatTransport {
    /// Build with a default `reqwest` client (rustls).
    pub fn new(config: OpenAiChatConfig) -> Self {
        OpenAiChatTransport {
            client: reqwest::Client::new(),
            config,
            stream_options_rejected_models: Mutex::new(HashSet::new()),
        }
    }

    /// Build with a caller-provided client (timeouts, proxies).
    pub fn with_client(config: OpenAiChatConfig, client: reqwest::Client) -> Self {
        OpenAiChatTransport {
            client,
            config,
            stream_options_rejected_models: Mutex::new(HashSet::new()),
        }
    }

    fn stream_options_rejected(&self, wire_model: &str) -> bool {
        self.stream_options_rejected_models
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains(wire_model)
    }

    fn record_stream_options_rejected(&self, wire_model: &str) {
        self.stream_options_rejected_models
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(wire_model.to_string());
    }

    /// Borrow the config (key stays redacted in its `Debug`).
    pub fn config(&self) -> &OpenAiChatConfig {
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

    /// Encode the Chat Completions request body without sending it.
    pub fn build_body(
        &self,
        req: &NormalizedRequest,
        stream: bool,
    ) -> Result<Value, TransportError> {
        let requested_model = self.resolve_model(req)?;
        let google_route = GoogleChatRoute::from_base_url(&self.config.base_url);
        let mut model = normalize_model_for_provider(
            &requested_model,
            chat_provider_for_host(&hostname_of(&self.config.base_url)),
        );
        if let Some(route) = google_route {
            model = std::borrow::Cow::Owned(route.model_id(&model));
        }
        let mut messages = chat_messages(
            &req.messages,
            requires_mistral_tool_ids(&self.config.base_url, &model),
        );
        apply_reasoning_policy(
            &mut messages,
            &self.config.base_url,
            &requested_model,
            &model,
        );
        let mut body = json!({
            "model": model,
            "messages": messages,
            "stream": stream,
        });
        // Streamed requests ask for a final usage-only frame unless the
        // endpoint speaks Gemini's native wire (which rejects the
        // OpenAI-only field) or this wire model already proved it
        // rejects the option. Complete requests never send it; the
        // non-streaming body already carries usage.
        if stream
            && !is_native_gemini_base_url(&self.config.base_url)
            && !self.stream_options_rejected(&model)
        {
            body["stream_options"] = json!({"include_usage": true});
        }
        if !req.tools.is_empty() {
            body["tools"] = Value::Array(req.tools.clone());
        }
        if let Some(effort) = &req.reasoning_effort {
            if google_route.is_some() {
                if let Some(thinking) = google_compat_thinking_config(&model, effort) {
                    // Google's compatibility API requires this one envelope in
                    // raw JSON. There is no OpenAI SDK kwargs layer here.
                    body["extra_body"] = json!({"google": {"thinking_config": thinking}});
                }
            } else if !effort.trim().eq_ignore_ascii_case("persistent") {
                body["extra_body"] = if effort == "none" {
                    json!({"reasoning": {"enabled": false}})
                } else {
                    json!({"reasoning": {"enabled": true, "effort": effort}})
                };
            }
        }
        if let Some(tier) = &req.service_tier
            && !tier.is_empty()
        {
            body["service_tier"] = json!(tier);
        }
        // Reasoning models reject a caller temperature on this
        // wire (upstream auxiliary `_is_openai_default_temperature_only`
        // + `_fixed_temperature_for_model` OMIT leg), so it is
        // stripped here rather than emitted as-is: Rust judges
        // reach the wire directly with `temperature=Some(0.0)` and
        // no upstream `_build_call_kwargs` layer sits in between.
        // A provider 400 on any other model surfaces as
        // `TransportError::Provider` (fail-closed upstream), never
        // a fabricated temperature.
        if let Some(temperature) = req.temperature
            && !openai_default_temperature_only(&model)
        {
            body["temperature"] = json!(temperature);
        }
        if let Some(max_tokens) = req.max_tokens {
            body[max_tokens_field_name(&model, &self.config.base_url)] = json!(max_tokens);
        }
        Ok(body)
    }

    /// Decode a Chat Completions response and deliver its replay metadata.
    /// `model` is the model id sent on the wire.
    pub fn parse_response(
        &self,
        model: &str,
        body: &Value,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        let response = parse_complete_body(body)?;
        if let Some(observer) = observer {
            let message = &body["choices"][0]["message"];
            let mut replay = json!({
                "type": "chat_completions.native_assistant",
                "_issuer_kind": hostname_of(&self.config.base_url),
                "_issuer_model": model,
            });
            for key in ["reasoning_content", "reasoning", "reasoning_details"] {
                if let Some(value) = message.get(key) {
                    replay[key] = value.clone();
                }
            }
            observer.on_response_metadata(response.usage.as_ref(), &[replay]);
        }
        Ok(response)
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

    /// One non-streaming request plus the provider-reported model
    /// from the response envelope (`None` when the envelope carries
    /// no usable `model` field). Single-shot HTTP with no retry: the
    /// client sends exactly one request per call, which is what the
    /// live fallback probe needs (one probe is one request).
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
            let detail = error_body(resp, self.config.api_key.as_ref()).await;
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

/// The explicitly configured Google endpoints that accept Chat Completions.
/// Native generateContent endpoints require a separate transport.
#[derive(Clone, Copy)]
enum GoogleChatRoute {
    AiStudio,
    Vertex,
}

impl GoogleChatRoute {
    fn from_base_url(base_url: &str) -> Option<Self> {
        let url = reqwest::Url::parse(base_url.trim()).ok()?;
        let host = hostname_of(base_url);
        let path = url.path().trim_end_matches('/');
        let path = path.strip_suffix("/chat/completions").unwrap_or(path);
        if host == "generativelanguage.googleapis.com" && path.ends_with("/openai") {
            Some(Self::AiStudio)
        } else if is_google_vertex_host(&host) && path.ends_with("/endpoints/openapi") {
            Some(Self::Vertex)
        } else {
            None
        }
    }

    fn model_id(self, model: &str) -> String {
        let bare = bare_google_model_id(model);
        match self {
            Self::AiStudio => bare.to_owned(),
            Self::Vertex
                if bare.to_ascii_lowercase().starts_with("gemini")
                    || bare.to_ascii_lowercase().starts_with("gemma") =>
            {
                format!("google/{bare}")
            }
            Self::Vertex => model.to_owned(),
        }
    }
}

fn is_google_vertex_host(host: &str) -> bool {
    host == "aiplatform.googleapis.com" || host.ends_with("-aiplatform.googleapis.com")
}

fn bare_google_model_id(model: &str) -> &str {
    let model = model.trim();
    match model.split_once('/') {
        Some((prefix, bare))
            if prefix.eq_ignore_ascii_case("google") || prefix.eq_ignore_ascii_case("gemini") =>
        {
            bare.trim()
        }
        _ => model,
    }
}

/// Family matching accepts dated/routing suffixes without treating similarly
/// named models (for example helium2) as this family's wire contract.
fn gemini_family_matches(model: &str, family: &str) -> bool {
    model
        .strip_prefix(family)
        .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(['-', '.', '_', ':']))
}

/// Gemini 4 families with controls beyond the common low/medium/high levels.
const GEMINI_MINIMAL_FLOOR_MODELS: &[&str] = &["gemini-helium", "gemini-4-helium"];
const GEMINI_XHIGH_MODELS: &[&str] = &[
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-helium",
];
const GEMINI_ABOVE_HIGH_EFFORTS: &[&str] = &["xhigh", "max", "ultra", "persistent"];

fn gemini_version(model: &str) -> (u32, u32) {
    if gemini_family_matches(model, "gemini-helium") {
        return (4, 0);
    }
    let Some(version) = model
        .strip_prefix("gemini-")
        .and_then(|name| name.split('-').next())
    else {
        return (0, 0);
    };
    let (major, minor) = version.split_once('.').unwrap_or((version, "0"));
    match (major.parse(), minor.parse()) {
        (Ok(major), Ok(minor)) => (major, minor),
        _ => (0, 0),
    }
}

/// Google's Chat Completions thinking extension, with the same family floors
/// and upper levels as upstream's gemini_model_family/reasoning_effort helpers.
fn google_compat_thinking_config(model: &str, effort: &str) -> Option<Value> {
    let model = bare_google_model_id(model).to_ascii_lowercase();
    if !model.starts_with("gemini") {
        return None;
    }
    let effort = effort.trim().to_ascii_lowercase();
    let hidden = effort == "none";
    let version = gemini_version(&model);
    let mut thinking = json!({"include_thoughts": !hidden});
    if version >= (4, 0) {
        let floor = if GEMINI_MINIMAL_FLOOR_MODELS
            .iter()
            .any(|family| gemini_family_matches(&model, family))
        {
            "minimal"
        } else {
            "low"
        };
        let level = match effort.as_str() {
            "none" | "minimal" => floor,
            "low" => "low",
            "high" => "high",
            effort if GEMINI_ABOVE_HIGH_EFFORTS.contains(&effort) => {
                if GEMINI_XHIGH_MODELS
                    .iter()
                    .any(|family| gemini_family_matches(&model, family))
                {
                    "xhigh"
                } else {
                    "high"
                }
            }
            _ => "medium",
        };
        thinking["thinking_level"] = json!(level);
    } else if model.starts_with("gemini-2.5-") {
        if hidden {
            // Gemini 2.5 Pro requires at least 128 tokens even with thoughts hidden.
            let budget = if gemini_family_matches(&model, "gemini-2.5-pro") {
                128
            } else {
                0
            };
            thinking["thinking_budget"] = json!(budget);
        }
    } else if version >= (3, 0) || model.ends_with("-latest") {
        let high = effort == "high" || GEMINI_ABOVE_HIGH_EFFORTS.contains(&effort.as_str());
        let level = if hidden || effort == "minimal" || effort == "low" {
            "low"
        } else if high {
            "high"
        } else if model.contains("pro") {
            "low"
        } else {
            "medium"
        };
        thinking["thinking_level"] = json!(level);
    }
    Some(thinking)
}

/// Native Google REST endpoints must not receive Chat Completions stream options.
/// Match parsed hosts and paths so an explicit compatibility endpoint stays on
/// the compatibility wire, including its full /chat/completions URL.
fn is_native_gemini_base_url(base_url: &str) -> bool {
    if GoogleChatRoute::from_base_url(base_url).is_some() {
        return false;
    }
    let Ok(url) = reqwest::Url::parse(base_url.trim()) else {
        return false;
    };
    let host = hostname_of(base_url);
    host == "generativelanguage.googleapis.com"
        || (is_google_vertex_host(&host) && !url.path().contains("/endpoints/"))
}

/// Whether a sanitized error detail proves the provider rejected the
/// `stream_options` field itself (Python `_rejects_stream_options`).
fn rejects_stream_options(status: reqwest::StatusCode, sanitized_detail: &str) -> bool {
    if !matches!(status.as_u16(), 400 | 422) {
        return false;
    }
    let detail = sanitized_detail.to_ascii_lowercase();
    detail.contains("stream_options")
        && STREAM_OPTIONS_REJECTION_MARKERS
            .iter()
            .any(|marker| detail.contains(marker))
}

/// Mistral models keep their id rule on every host that serves them.
fn requires_mistral_tool_ids(base_url: &str, model: &str) -> bool {
    const MODEL_MARKERS: [&str; 8] = [
        "mistral",
        "magistral",
        "mixtral",
        "devstral",
        "codestral",
        "ministral",
        "pixtral",
        "voxtral",
    ];
    let model = model.to_ascii_lowercase();
    host_matches(&hostname_of(base_url), "mistral.ai")
        || MODEL_MARKERS.iter().any(|marker| model.contains(marker))
}

fn chat_messages(messages: &[Value], mistral_ids: bool) -> Vec<Value> {
    let mut wire = Vec::with_capacity(messages.len());
    let mut pairs = ToolPairs::default();
    for mut message in normalize_tool_calls(messages) {
        let Some(obj) = message.as_object_mut() else {
            wire.push(message);
            continue;
        };
        match obj.get("role").and_then(Value::as_str) {
            Some("tool") => {
                let Some(id) = pairs.result(obj.get("tool_call_id").unwrap_or(&Value::Null)) else {
                    continue;
                };
                let content = obj.get("content").unwrap_or(&Value::Null);
                let content = match content {
                    Value::String(_) => content.clone(),
                    Value::Array(parts)
                        if !parts.is_empty()
                            && parts
                                .iter()
                                .all(|part| part["type"] == "text" && part["text"].is_string()) =>
                    {
                        content.clone()
                    }
                    Value::Null => json!(""),
                    other => Value::String(other.to_string()),
                };
                wire.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
                continue;
            }
            Some("assistant") => {
                obj.remove("_partial");
                obj.remove("finish_reason");
                for key in [
                    "codex_reasoning_items",
                    "codex_message_items",
                    "codex_reasoning_trimmed",
                    "anthropic_content_blocks",
                    "_anthropic_content_blocks",
                ] {
                    obj.remove(key);
                }
            }
            _ => {}
        }
        wire.extend(pairs.missing().map(missing_tool_message));
        if obj.get("role").and_then(Value::as_str) == Some("assistant")
            && let Some(calls) = obj.get_mut("tool_calls").and_then(Value::as_array_mut)
        {
            for call in calls.iter_mut().filter_map(Value::as_object_mut) {
                // Responses replay positions are private bookkeeping and
                // never belong on the Chat Completions wire.
                call.remove("_codex_output_index");
                let raw = call.get("id").unwrap_or(&Value::Null);
                let id = if mistral_ids {
                    pairs.call_mistral(raw)
                } else {
                    pairs.call(raw, str::to_owned)
                };
                call.insert("id".to_owned(), json!(id));
            }
        }
        wire.push(message);
    }
    wire.extend(pairs.missing().map(missing_tool_message));
    wire
}

fn missing_tool_message(id: String) -> Value {
    json!({"role": "tool", "tool_call_id": id, "content": MISSING_TOOL_RESULT})
}

/// Shape the stored Chat Completions carriers for the active route, including
/// the required single-space pad for older assistant rows. Match hosts at
/// label boundaries so a compatible relay cannot inherit an issuer's data.
fn apply_reasoning_policy(messages: &mut [Value], base_url: &str, model: &str, wire_model: &str) {
    let host = hostname_of(base_url);
    let on_host = |domains: &[&str]| domains.iter().any(|domain| host_matches(&host, domain));
    let model = model.to_ascii_lowercase();
    let provider = crate::split_model_prefix(&model).map_or("", |(provider, _)| provider);
    let strict = on_host(&[
        "mistral.ai",
        "groq.com",
        "cerebras.ai",
        "sambanova.ai",
        "hunyuan.cloud.tencent.com",
    ]) || matches!(provider, "mistral" | "groq" | "cerebras" | "sambanova");
    let fireworks = on_host(&["fireworks.ai"]) || provider == "fireworks";
    let gateway = !fireworks
        && (on_host(&[
            "openrouter.ai",
            "kilo.ai",
            "ai-gateway.vercel.sh",
            "nousresearch.com",
        ]) || matches!(provider, "openrouter" | "kilocode" | "ai-gateway" | "nous"));
    let details = gateway
        || !fireworks
            && (on_host(&[
                "novita.ai",
                "tokenhub.tencentmaas.com",
                "tokenhub-intl.tencentcloudmaas.com",
                "minimax.io",
                "minimaxi.com",
            ]) || matches!(
                provider,
                "novita" | "tencent-tokenhub" | "minimax" | "minimax-cn"
            ));
    let ip = host.trim_matches(['[', ']']).parse::<std::net::IpAddr>();
    let local = host == "localhost"
        || match ip {
            Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private(),
            Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback() || ip.is_unique_local(),
            Err(_) => false,
        };
    let alias = gateway
        || !fireworks
            && !details
            && (local
                || on_host(&["ollama.com", "upstage.ai"])
                || matches!(provider, "ollama-cloud" | "lmstudio" | "upstage"));
    let pad = on_host(&[
        "api.kimi.com",
        "moonshot.ai",
        "moonshot.cn",
        "api.deepseek.com",
        "xiaomimimo.com",
    ]) || matches!(
        provider,
        "kimi-coding" | "kimi-coding-cn" | "deepseek" | "xiaomi"
    ) || ["deepseek", "mimo", "stealth/missingno"]
        .iter()
        .any(|family| model.contains(family));

    for msg in messages.iter_mut().filter_map(Value::as_object_mut) {
        let content = msg.remove("reasoning_content");
        let reasoning = msg.remove("reasoning");
        let replay = msg.remove("reasoning_details");
        if strict || msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let text = [content.as_ref(), reasoning.as_ref()]
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .find(|text| !text.trim().is_empty());
        if let Some(text) = text.or(pad.then_some(" ")) {
            msg.insert("reasoning_content".to_owned(), json!(text));
        }
        if alias && let Some(text) = text {
            msg.insert("reasoning".to_owned(), json!(text));
        }
        if details && let Some(items) = replay.as_ref().and_then(Value::as_array) {
            let wire: Vec<_> = items
                .iter()
                .flat_map(|item| {
                    if item["type"] == "chat_completions.native_assistant"
                        && item["_issuer_kind"] == host
                        && item["_issuer_model"] == wire_model
                    {
                        return item["details"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .cloned()
                            .collect();
                    }
                    // Legacy details lack provenance. Replay the readable fields only.
                    match item["type"].as_str() {
                        Some("reasoning.text") if item["text"].is_string() => {
                            vec![json!({"type": "reasoning.text", "text": item["text"]})]
                        }
                        Some("reasoning.summary") if item["summary"].is_string() => {
                            vec![json!({"type": "reasoning.summary", "summary": item["summary"]})]
                        }
                        _ => Vec::new(),
                    }
                })
                .collect();
            if !wire.is_empty() {
                msg.insert("reasoning_details".to_owned(), json!(wire));
            }
        }
    }
}

/// Bare model prefixes that accept only the provider-default
/// temperature (upstream `auxiliary_client.py`
/// `_is_openai_default_temperature_only`).
const DEFAULT_TEMPERATURE_ONLY_PREFIXES: [&str; 4] = ["gpt-5", "o1", "o3", "o4"];
/// The one `gpt-5*` family that does accept a caller temperature
/// (upstream `not bare.startswith("gpt-5-chat")` exemption).
const TEMPERATURE_ACCEPTING_GPT5_PREFIX: &str = "gpt-5-chat";

/// Whether `model` is an OpenAI reasoning model that accepts only
/// the default temperature (bare name after the last `/`, so
/// `openai/gpt-5-codex` counts; `gpt-5-chat` is exempt). Callers
/// omit `temperature` entirely for these models.
fn openai_default_temperature_only(model: &str) -> bool {
    let bare = model.rsplit('/').next().unwrap_or(model).to_lowercase();
    DEFAULT_TEMPERATURE_ONLY_PREFIXES
        .iter()
        .any(|prefix| bare.starts_with(prefix))
        && !bare.starts_with(TEMPERATURE_ACCEPTING_GPT5_PREFIX)
}

/// Bare model prefixes whose endpoints reject the legacy
/// `max_tokens` field (upstream `provider_route_hooks.py`
/// `model_forces_max_completion_tokens`).
const MAX_COMPLETION_TOKEN_PREFIXES: [&str; 6] = ["gpt-4o", "gpt-4.1", "gpt-5", "o1", "o3", "o4"];
/// Wire field name for a per-request output cap on the chat wire:
/// `max_completion_tokens` for the direct OpenAI endpoint or a
/// forced-prefix model, else the legacy `max_tokens`. (Upstream's
/// route-profile leg has no analogue here: this port registers no
/// provider route profiles in the CLI.)
fn max_tokens_field_name(model: &str, base_url: &str) -> &'static str {
    let bare = model.rsplit('/').next().unwrap_or(model).to_lowercase();
    if is_openai_api_host(&hostname_of(base_url))
        || MAX_COMPLETION_TOKEN_PREFIXES
            .iter()
            .any(|prefix| bare.starts_with(prefix))
    {
        "max_completion_tokens"
    } else {
        "max_tokens"
    }
}

/// Largest accepted token-refresh response body (token replies are
/// a few hundred bytes; anything bigger is not a token reply).
const CODEX_REFRESH_RESPONSE_MAX_BYTES: usize = 1 << 20;

/// Tokens from a successful Codex OAuth refresh. `refresh_token`
/// is `None` when the endpoint returned no rotation — the caller
/// keeps the previous refresh token (upstream
/// `refresh_codex_oauth_pure` optional-keep-old rule).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodexRefreshTokens {
    pub access_token: String,
    pub refresh_token: Option<String>,
}

/// Percent-encode one `application/x-www-form-urlencoded` value
/// (hand-rolled: this crate's `reqwest` build has no `form`
/// feature, and the value set here needs no table beyond the
/// unreserved marks).
pub(crate) fn form_urlencode_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Parse one token-endpoint response. Only a 2xx carrying a
/// non-empty `access_token` parses; every other outcome (429
/// quota, 401/403, `invalid_grant`/`invalid_token`/
/// `invalid_request`/`refresh_token_reused` relogin class,
/// malformed JSON) collapses to `None` — the caller treats that
/// as fail-closed (no usable judge/chat transport) and surfaces
/// the original error, never a fabricated token.
fn parse_codex_refresh_response(status: u16, body: &str) -> Option<CodexRefreshTokens> {
    if !(200..300).contains(&status) {
        return None;
    }
    let value: Value = serde_json::from_str(body).ok()?;
    let access_token = value
        .get("access_token")
        .and_then(Value::as_str)
        .filter(|t| !t.trim().is_empty())?
        .to_owned();
    let refresh_token = value
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|t| !t.trim().is_empty())
        .map(str::to_owned);
    Some(CodexRefreshTokens {
        access_token,
        refresh_token,
    })
}

/// One Codex OAuth refresh-token exchange against `token_url`
/// (upstream `refresh_codex_oauth_pure` form POST:
/// `grant_type=refresh_token`, `refresh_token`, `client_id`).
/// The endpoint URL and client id are the caller's constants
/// (mirroring `hermes-daemon`'s private `CODEX_TOKEN_URL` /
/// `CODEX_CLIENT_ID`); this crate owns the HTTP client. Token
/// values never appear in errors — every failure is `None`.
pub async fn post_codex_refresh_token(
    token_url: &str,
    client_id: &str,
    refresh_token: &str,
) -> Option<CodexRefreshTokens> {
    let body = format!(
        "grant_type=refresh_token&refresh_token={}&client_id={}",
        form_urlencode_value(refresh_token),
        form_urlencode_value(client_id),
    );
    let resp = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?
        .post(token_url)
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(body)
        .send()
        .await
        .ok()?;
    let status = resp.status().as_u16();
    let text = resp.text().await.ok()?;
    if text.len() > CODEX_REFRESH_RESPONSE_MAX_BYTES {
        return None;
    }
    parse_codex_refresh_response(status, &text)
}

/// Truncated provider error body for `Provider` errors (512 chars).
/// The key is header-only, but scrub it defensively if a broken
/// gateway echoes it back.
/// Rate-limit headers echoed into error text (`__rate_headers__`
/// block) so the credential-pool classifier can recover
/// Retry-After / reset / unified-window signals that live only
/// in response headers, not the body. Values are sanitized
/// (control chars stripped, capped) and the whole block passes
/// secret redaction with the body.
const RATE_LIMIT_HEADER_NAMES: [&str; 11] = [
    "retry-after",
    "x-ratelimit-reset",
    "x-ratelimit-reset-requests",
    "x-ratelimit-reset-tokens",
    "anthropic-ratelimit-requests-reset",
    "anthropic-ratelimit-tokens-reset",
    "anthropic-ratelimit-unified-status",
    "anthropic-ratelimit-unified-representative-claim",
    "anthropic-ratelimit-unified-reset",
    "anthropic-ratelimit-unified-5h-reset",
    "anthropic-ratelimit-unified-7d-reset",
];

fn rate_headers_suffix(headers: &reqwest::header::HeaderMap) -> String {
    let mut lines: Vec<String> = Vec::new();
    for name in RATE_LIMIT_HEADER_NAMES {
        if let Some(value) = headers.get(name) {
            let raw = value.to_str().unwrap_or_default();
            let clean: String = raw
                .chars()
                .filter(|c| !c.is_control())
                .take(80)
                .collect::<String>()
                .trim()
                .to_owned();
            if !clean.is_empty() {
                lines.push(format!("{name}: {clean}"));
            }
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("\n__rate_headers__\n{}", lines.join("\n"))
    }
}

const USAGE_WINDOW_CODE: &str = "usage_window_and_credits_exhausted";

fn usage_window_payload(body: &str) -> Option<Value> {
    let value: Value = serde_json::from_str(body).ok()?;
    let matched = value["code"] == USAGE_WINDOW_CODE || value["error"]["code"] == USAGE_WINDOW_CODE;
    matched.then_some(value)
}

/// Recognize a structured quota refusal before applying text-based billing rules.
pub fn is_usage_window_body(body: &str) -> bool {
    usage_window_payload(
        body.split_once("__rate_headers__")
            .map_or(body, |(json, _)| json),
    )
    .is_some()
}

pub(crate) async fn error_body(resp: reqwest::Response, api_key: Option<&SecretString>) -> String {
    let payment_required = resp.status() == reqwest::StatusCode::PAYMENT_REQUIRED;
    let suffix = rate_headers_suffix(resp.headers());
    let text = resp.text().await.unwrap_or_default();
    // Preserve the decision even when the provider puts the code after a
    // large message. Never include arbitrary response fields in this refusal.
    if payment_required && usage_window_payload(&text).is_some() {
        return json!({"code": USAGE_WINDOW_CODE, "message": "Included usage and credits exhausted. Wait for the usage window to reset or choose another model."}).to_string();
    }
    let text = text.chars().take(512).collect::<String>();
    let combined = format!("{text}{suffix}");
    match api_key {
        Some(key) if !key.expose_secret().is_empty() => {
            combined.replace(key.expose_secret(), "<redacted>")
        }
        _ => combined,
    }
}

/// Parse a non-streaming chat-completions JSON body.
pub(crate) fn parse_complete_body(body: &Value) -> Result<NormalizedResponse, TransportError> {
    if let Some(error) = body.get("error").filter(|error| !error.is_null()) {
        return Err(TransportError::Provider(crate::sse::error_summary(error)));
    }
    let choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .ok_or_else(|| TransportError::InvalidResponse("response has no choices[0]".into()))?;
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let mut text = message.get("content").map(flatten_text).unwrap_or_default();

    let mut tool_calls = Vec::new();
    let mut incomplete_tool = false;
    if let Some(wire_calls) = message.get("tool_calls").and_then(Value::as_array) {
        for tc in wire_calls {
            let function = tc.get("function");
            let Some(name) = function.and_then(|f| f.get("name")).and_then(Value::as_str) else {
                continue;
            };
            incomplete_tool |= name.trim().is_empty();
            let arguments = match function
                .and_then(|f| f.get("arguments"))
                .filter(|v| !v.is_null())
            {
                None => json!({}),
                Some(Value::String(s)) => {
                    incomplete_tool |= !crate::sse::arguments_complete(s);
                    parse_arguments(s)
                }
                Some(other) => other.clone(),
            };
            let id = match tc.get("id") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) => n.to_string(),
                _ => String::new(),
            };
            tool_calls.push(ToolCallReq {
                id,
                name: name.to_string(),
                arguments,
            });
        }
    }

    let mut finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(normalize_finish_reason);
    finish_reason = crate::sse::tool_round_finish(
        finish_reason.as_deref(),
        !tool_calls.is_empty(),
        !incomplete_tool,
    )
    .map(str::to_owned);

    // Python normalize_response: a sole-payload refusal becomes the
    // content and (from stop/none) a content_filter finish.
    if let Some(refusal) = message.get("refusal").and_then(Value::as_str)
        && !refusal.trim().is_empty()
        && text.trim().is_empty()
        && tool_calls.is_empty()
    {
        text = refusal.to_string();
        if matches!(finish_reason.as_deref(), None | Some("stop")) {
            finish_reason = Some("content_filter".to_string());
        }
    }

    Ok(NormalizedResponse {
        text,
        tool_calls,
        finish_reason,
        usage: body.get("usage").filter(|v| !v.is_null()).cloned(),
    })
}

#[async_trait::async_trait]
impl Transport for OpenAiChatTransport {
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
        let sent_stream_options = body.get("stream_options").is_some();
        let mut resp = self
            .post(body.clone())
            .send()
            .await
            .map_err(|e| TransportError::Transport(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = error_body(resp, self.config.api_key.as_ref()).await;
            // Retry once without the option only when the provider
            // proved it rejects that field. No stream event has been
            // emitted yet (the response failed before streaming), so
            // the retry is invisible to the observer. Any other
            // failure keeps its normal sanitized provider error.
            if !sent_stream_options || !rejects_stream_options(status, &detail) {
                return Err(TransportError::Provider(format!("HTTP {status}: {detail}")));
            }
            // Recording drops the mutex before the retry is sent.
            self.record_stream_options_rejected(&model);
            let mut retry_body = body;
            if let Some(obj) = retry_body.as_object_mut() {
                obj.remove("stream_options");
            }
            resp = self
                .post(retry_body)
                .send()
                .await
                .map_err(|e| TransportError::Transport(e.to_string()))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let detail = error_body(resp, self.config.api_key.as_ref()).await;
                return Err(TransportError::Provider(format!("HTTP {status}: {detail}")));
            }
        }
        let mut acc = SseAccumulator::new();
        let mut events = Vec::new();
        let mut byte_stream = resp.bytes_stream();
        while let Some(chunk) = byte_stream.next().await {
            let chunk = chunk.map_err(|e| TransportError::Transport(e.to_string()))?;
            for event in acc.push_bytes(&chunk) {
                if let Some(observe) = observer {
                    observe.on_event(&event);
                }
                events.push(event);
            }
        }
        for event in acc.finish() {
            if let Some(observe) = observer {
                observe.on_event(&event);
            }
            events.push(event);
        }
        if let Some(err) = acc.stream_error() {
            return Err(TransportError::Provider(err.to_string()));
        }
        if let Some(observer) = observer {
            observer.on_response_metadata(
                acc.usage(),
                &[json!({
                    "type": "chat_completions.native_assistant",
                    "_issuer_kind": hostname_of(&self.config.base_url),
                    "_issuer_model": model,
                    "reasoning_details": acc.reasoning_details(),
                })],
            );
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_shapes() {
        let cfg = |u: &str| OpenAiChatConfig::new(u, None, None).endpoint();
        assert_eq!(
            cfg("https://api.openai.com/v1"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            cfg("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            cfg("http://127.0.0.1:0/v1/chat/completions"),
            "http://127.0.0.1:0/v1/chat/completions"
        );
    }

    #[test]
    fn chat_request_omits_empty_assistant_tool_calls() {
        let messages = vec![
            json!({"role": "user", "content": "Hello"}),
            json!({"role": "assistant", "content": "Hi", "tool_calls": []}),
            json!({"role": "user", "content": "Continue"}),
        ];
        let request = NormalizedRequest::new("gpt-4o-mini", messages);
        let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(
            "https://relay.example/v1",
            None,
            None,
        ));
        let body = transport.build_body(&request, false).unwrap();
        assert_eq!(
            body["messages"][1],
            json!({"role": "assistant", "content": "Hi"})
        );
        assert_eq!(request.messages[1]["tool_calls"], json!([]));
    }

    #[test]
    fn resolved_route_uses_the_providers_model_namespace_and_endpoint() {
        use crate::{AnthropicConfig, AnthropicTransport};
        let cases = [
            (
                "openai",
                "https://api.openai.com/v1",
                "gpt-6-luna",
                "gpt-6-luna",
                "https://api.openai.com/v1/responses",
            ),
            (
                "openai",
                "https://api.openai.com/v1",
                "openai/gpt-6-luna",
                "gpt-6-luna",
                "https://api.openai.com/v1/responses",
            ),
            (
                "openai",
                "https://api.openai.com/v1/",
                "openai-api:gpt-6.2-sol-900k",
                "gpt-6.2-sol",
                "https://api.openai.com/v1/responses",
            ),
            (
                "openai",
                "https://api.openai.com",
                "gpt-4o-mini",
                "gpt-4o-mini",
                "https://api.openai.com/v1/responses",
            ),
            (
                "openai",
                "https://api.openai.com/v1/chat/completions",
                "openai/gpt-4o-mini",
                "gpt-4o-mini",
                "https://api.openai.com/v1/responses",
            ),
            (
                "openai",
                "https://us.api.openai.com/v1",
                "openai:gpt-6-luna",
                "gpt-6-luna",
                "https://us.api.openai.com/v1/responses",
            ),
            (
                "openai",
                "https://api.openai.com/v1",
                "google/gemini-test",
                "google/gemini-test",
                "https://api.openai.com/v1/responses",
            ),
            (
                "openai-codex",
                "https://chatgpt.com/backend-api/codex",
                "codex:gpt-6-luna",
                "gpt-6-luna",
                "https://chatgpt.com/backend-api/codex/responses",
            ),
            (
                "openai-codex",
                "https://chatgpt.com/backend-api/codex",
                "openai/gpt-6-luna",
                "gpt-6-luna",
                "https://chatgpt.com/backend-api/codex/responses",
            ),
            (
                "anthropic",
                "https://api.anthropic.com/v1",
                "claude/claude-sonnet-4.5",
                "claude-sonnet-4-5",
                "https://api.anthropic.com/v1/messages",
            ),
            (
                "anthropic",
                "https://messages.example/v1",
                "anthropic/claude-sonnet-4.5",
                "anthropic/claude-sonnet-4.5",
                "https://messages.example/v1/messages",
            ),
            (
                "openrouter",
                "https://openrouter.ai/api/v1",
                "gpt-6-luna",
                "openai/gpt-6-luna",
                "https://openrouter.ai/api/v1/chat/completions",
            ),
            (
                "openrouter",
                "https://openrouter.ai/api/v1",
                "openai/gpt-6-luna",
                "openai/gpt-6-luna",
                "https://openrouter.ai/api/v1/chat/completions",
            ),
            (
                "nous",
                "https://inference-api.nousresearch.com/v1",
                "anthropic/claude-sonnet-4.5",
                "anthropic/claude-sonnet-4.5",
                "https://inference-api.nousresearch.com/v1/chat/completions",
            ),
            (
                "custom",
                "https://relay.example/v1",
                "openai/gpt-6-luna",
                "openai/gpt-6-luna",
                "https://relay.example/v1/chat/completions",
            ),
            (
                "custom",
                "https://relay.example/v1",
                "ollama/qwen3:8b",
                "ollama/qwen3:8b",
                "https://relay.example/v1/chat/completions",
            ),
            (
                "custom",
                "https://relay.example/v1",
                "custom:qwen3:8b",
                "qwen3:8b",
                "https://relay.example/v1/chat/completions",
            ),
            (
                "custom",
                "https://api.openai.com.relay.example/v1",
                "openai/gpt-6-luna",
                "openai/gpt-6-luna",
                "https://api.openai.com.relay.example/v1/chat/completions",
            ),
            (
                "custom",
                "https://relay.example/api.openai.com/v1",
                "openai/gpt-6-luna",
                "openai/gpt-6-luna",
                "https://relay.example/api.openai.com/v1/chat/completions",
            ),
            (
                "meta",
                "https://api.meta.ai/v1",
                "meta-llama/llama-model",
                "meta-llama/llama-model",
                "https://api.meta.ai/v1/responses",
            ),
            (
                "ramp",
                "https://api.router.com/v1",
                "openai/gpt-6-luna",
                "openai/gpt-6-luna",
                "https://api.router.com/v1/responses",
            ),
        ];
        for (provider, base, spelling, wire_model, wire_endpoint) in cases {
            let req =
                NormalizedRequest::new(spelling, vec![json!({"role": "user", "content": "hi"})]);
            let (endpoint, body) = match provider {
                "anthropic" => {
                    let config = AnthropicConfig::new(base, None, None);
                    let endpoint = config.endpoint();
                    let body = AnthropicTransport::new(config)
                        .build_body(&req, false)
                        .unwrap();
                    (endpoint, body)
                }
                "openai-codex" => {
                    let config = CodexConfig::new(base, None, None);
                    let endpoint = config.endpoint();
                    let (body, _) = CodexTransport::new(config).build_wire(&req, false).unwrap();
                    (endpoint, body)
                }
                _ => {
                    let config = OpenAiChatConfig::new(base, None, None);
                    if let Some(responses) = config.responses_config() {
                        let endpoint = responses.endpoint();
                        let (body, _) = CodexTransport::new(responses)
                            .build_wire(&req, false)
                            .unwrap();
                        (endpoint, body)
                    } else {
                        let endpoint = config.endpoint();
                        let body = OpenAiChatTransport::new(config)
                            .build_body(&req, false)
                            .unwrap();
                        (endpoint, body)
                    }
                }
            };
            assert_eq!(endpoint, wire_endpoint, "{provider} / {spelling}");
            assert_eq!(body["model"], wire_model, "{provider} / {spelling}");
            assert_eq!(req.model, spelling);
        }
    }

    #[test]
    fn config_debug_redacts_key() {
        let cfg = OpenAiChatConfig::new(
            "https://example.invalid/v1",
            Some(SecretString::from("sk-super-secret")),
            None,
        );
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("sk-super-secret"), "{rendered}");
        assert!(rendered.contains("redacted"));
    }

    #[test]
    fn parse_complete_with_tool_calls() {
        let body = json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "file_read", "arguments": "{\"path\": \"/tmp/x\"}"}
                    }, {
                        "id": "call_bad",
                        "function": {"arguments": "{}"}
                    }]
                },
                "finish_reason": "TOOL_CALLS"
            }],
            "usage": {"total_tokens": 3}
        });
        let resp = parse_complete_body(&body).unwrap();
        assert_eq!(resp.text, "");
        assert_eq!(resp.tool_calls.len(), 1, "nameless call dropped");
        assert_eq!(resp.tool_calls[0].id, "call_9");
        assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x"}));
        assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(resp.usage, Some(json!({"total_tokens": 3})));
    }

    #[test]
    fn parse_complete_refusal_and_missing_choices() {
        let body = json!({
            "choices": [{
                "message": {"content": "", "refusal": "cannot help"},
                "finish_reason": "stop"
            }]
        });
        let resp = parse_complete_body(&body).unwrap();
        assert_eq!(resp.text, "cannot help");
        assert_eq!(resp.finish_reason.as_deref(), Some("content_filter"));

        let err = parse_complete_body(&json!({"choices": []})).unwrap_err();
        assert!(matches!(err, TransportError::InvalidResponse(_)));
    }

    #[test]
    fn chat_wire_keeps_argument_strings_and_standard_call_extensions() {
        let calls = json!([
            {"id": "raw", "name": "echo", "arguments": "  not JSON  "},
            {"id": "null", "name": "echo", "arguments": null},
            {"id": "standard", "type": "function", "function": {
                "name": "echo", "arguments": "{\"x\":1}", "function_extension": "kept"
            }, "provider_extension": {"value": 7}}
        ]);
        let messages = vec![
            json!({"role":"assistant", "content":"partial", "finish_reason":"length", "_partial":true}),
            json!({"role":"assistant", "tool_calls": calls}),
            json!({"role":"tool", "tool_call_id":"raw", "name":"echo", "content":"raw result"}),
            json!({"role":"tool", "tool_call_id":"null", "name":"echo", "content":"null result"}),
            json!({"role":"tool", "tool_call_id":"standard", "name":"echo", "content":"standard result"}),
        ];
        let wire = chat_messages(&messages, false);
        assert_eq!(wire[0], json!({"role":"assistant", "content":"partial"}));
        assert_eq!(
            wire[1]["tool_calls"][0],
            json!({
                "id":"raw", "type":"function", "function":{"name":"echo", "arguments":"  not JSON  "}
            })
        );
        assert_eq!(wire[1]["tool_calls"][1]["function"]["arguments"], "{}");
        assert_eq!(wire[1]["tool_calls"][2], calls[2]);
        assert_eq!(
            wire[2],
            json!({"role":"tool", "tool_call_id":"raw", "content":"raw result"})
        );
        assert_eq!(messages[1]["tool_calls"], calls);
    }

    #[test]
    fn mistral_receives_nine_character_tool_ids_that_still_pair() {
        let call = |id: &str| json!({"id": id, "name": "echo", "arguments": null});
        let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": id});
        let messages = vec![
            json!({"role": "assistant", "tool_calls": [call("call_a1"), call("Abc123xyz")]}),
            result("Abc123xyz"),
            result("call_a1"),
            json!({"role": "assistant", "tool_calls": [call("toolu_b"), call("Abc123xyz")]}),
            result("toolu_b"),
            result("Abc123xyz"),
            json!({"role": "assistant", "tool_calls": [call("call_lost")]}),
            json!({"role": "user", "content": "go on"}),
        ];
        for (base_url, model) in [
            ("https://api.mistral.ai/v1", "some-model"),
            ("http://127.0.0.1:1/v1", "devstral-small"),
        ] {
            let body = OpenAiChatTransport::new(OpenAiChatConfig::new(base_url, None, None))
                .build_body(&NormalizedRequest::new(model, messages.clone()), false)
                .unwrap();
            let wire = body["messages"].as_array().unwrap();
            let ids: Vec<&str> = wire
                .iter()
                .filter_map(|row| row["tool_calls"].as_array())
                .flatten()
                .map(|call| call["id"].as_str().unwrap())
                .collect();
            assert_eq!(ids[1], "Abc123xyz", "a valid id is kept");
            assert_eq!(
                ids.iter().collect::<std::collections::HashSet<_>>().len(),
                5
            );
            assert!(
                ids.iter()
                    .all(|id| id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric())),
                "{ids:?}"
            );
            let results: Vec<&str> = wire
                .iter()
                .filter_map(|row| row["tool_call_id"].as_str())
                .collect();
            assert_eq!(results, [ids[1], ids[0], ids[2], ids[3], ids[4]]);
        }
    }

    #[test]
    fn chat_tool_outputs_keep_text_parts_and_serialize_other_content() {
        let text = json!([{"type": "text", "text": "first output"}]);
        let image =
            json!([{"type": "image_url", "image_url": {"url": "https://example.invalid/img"}}]);
        let messages = vec![
            json!({"role": "assistant", "tool_calls": [
                {"id": "a", "name": "echo", "arguments": null},
                {"id": "b", "name": "echo", "arguments": null},
                {"id": "c", "name": "echo", "arguments": null},
            ]}),
            json!({"role": "tool", "tool_call_id": "a", "content": text}),
            json!({"role": "tool", "tool_call_id": "b", "content": image}),
            json!({"role": "tool", "tool_call_id": "c", "content": []}),
        ];
        let wire = chat_messages(&messages, false);
        assert_eq!(wire[1]["content"], text);
        assert_eq!(wire[2]["content"], image.to_string());
        assert_eq!(wire[3]["content"], "[]");
    }

    #[test]
    fn helium_google_compat_posts_the_raw_google_thinking_envelope() {
        let routes = [
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi",
            "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi",
        ];
        let efforts = [
            ("none", false, "minimal"),
            ("minimal", true, "minimal"),
            ("low", true, "low"),
            ("medium", true, "medium"),
            ("high", true, "high"),
            ("xhigh", true, "xhigh"),
            ("max", true, "xhigh"),
            ("ultra", true, "xhigh"),
            ("persistent", true, "xhigh"),
        ];
        for base_url in routes {
            let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(base_url, None, None));
            for model in [
                "gemini-helium",
                "gemini-4-helium",
                "google/gemini-helium",
                "gemini/gemini-4-helium",
            ] {
                for (effort, shown, level) in efforts {
                    let request = NormalizedRequest::new(
                        model,
                        vec![json!({"role": "user", "content": "hi"})],
                    )
                    .with_reasoning_effort(Some(effort.to_owned()));
                    let body = transport.build_body(&request, true).unwrap();
                    // Inspect reqwest's actual JSON bytes: there is no SDK to
                    // remove a Python kwargs-only extra_body envelope for us.
                    let http = transport.post(body).build().unwrap();
                    let wire: Value = serde_json::from_slice(
                        http.body().and_then(reqwest::Body::as_bytes).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        wire["extra_body"],
                        json!({"google": {"thinking_config": {
                            "include_thoughts": shown,
                            "thinking_level": level,
                        }}}),
                        "{base_url} / {model} / {effort}: {wire}"
                    );
                    assert_eq!(wire["stream_options"], json!({"include_usage": true}));
                    for native_key in [
                        "generationConfig",
                        "thinkingConfig",
                        "thinking_config",
                        "max_output_tokens",
                    ] {
                        assert!(wire.get(native_key).is_none(), "{native_key}: {wire}");
                    }
                    // Existing chat routes have no request deadline. A stale
                    // timeout floor must not become a new 600s total cap.
                    assert!(http.timeout().is_none(), "{base_url}: {http:?}");
                }
            }
        }
    }

    #[test]
    fn helium_google_compat_uses_each_endpoints_model_namespace() {
        let routes = [
            (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "gemini-helium",
            ),
            (
                "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi",
                "google/gemini-helium",
            ),
        ];
        for (base_url, expected) in routes {
            let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(base_url, None, None));
            for spelling in [
                "gemini-helium",
                "google/gemini-helium",
                "gemini/gemini-helium",
            ] {
                let request = NormalizedRequest::new(spelling, vec![]);
                let wire = transport
                    .post(transport.build_body(&request, false).unwrap())
                    .build()
                    .unwrap();
                let body: Value =
                    serde_json::from_slice(wire.body().unwrap().as_bytes().unwrap()).unwrap();
                assert_eq!(body["model"], expected, "{base_url} / {spelling}");
                assert_eq!(request.model, spelling, "the caller's request is immutable");
            }
        }
        let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(
            "https://relay.example/v1",
            None,
            None,
        ));
        let request = NormalizedRequest::new("google/gemini-helium", vec![]);
        assert_eq!(
            transport.build_body(&request, false).unwrap()["model"],
            request.model
        );
    }

    #[test]
    fn google_compat_disabled_thinking_respects_the_pro_budget_floor() {
        let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(
            "https://generativelanguage.googleapis.com/v1beta/openai",
            None,
            None,
        ));
        for (model, budget) in [
            ("gemini-2.5-pro", 128),
            ("google/gemini-2.5-pro-preview-06-05", 128),
            ("gemini-2.5-flash", 0),
            ("gemini-2.5-flash-lite", 0),
        ] {
            let request = NormalizedRequest::new(model, vec![])
                .with_reasoning_effort(Some("none".to_owned()));
            let body = transport.build_body(&request, false).unwrap();
            assert_eq!(
                body["extra_body"]["google"]["thinking_config"],
                json!({"include_thoughts":false,"thinking_budget":budget}),
                "{model}"
            );
        }
    }

    #[test]
    fn helium_google_compat_respects_other_gemini_family_floors() {
        let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(
            "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi",
            None,
            None,
        ));
        for (model, effort, shown, level) in [
            ("gemini-4-argon", "none", false, "low"),
            ("gemini-4-argon", "minimal", true, "low"),
            ("gemini-4-argon", "xhigh", true, "high"),
            ("google/gemini-4-carbon", "max", true, "high"),
            ("google/gemini-4-hydrogen", "minimal", true, "low"),
            ("google/gemini-4-hydrogen", "max", true, "xhigh"),
            ("google/gemini-4-neon", "none", false, "low"),
            ("google/gemini-4-neon", "ultra", true, "xhigh"),
            ("gemini-3.8-flash", "xhigh", true, "high"),
            ("gemini-3.1-pro", "medium", true, "low"),
        ] {
            let request = NormalizedRequest::new(model, vec![])
                .with_reasoning_effort(Some(effort.to_owned()));
            let body = transport.build_body(&request, false).unwrap();
            assert_eq!(
                body["extra_body"]["google"]["thinking_config"],
                json!({"include_thoughts": shown, "thinking_level": level}),
                "{model} / {effort}: {body}"
            );
        }
        let without_effort = NormalizedRequest::new("gemini-helium", vec![]);
        assert!(
            transport
                .build_body(&without_effort, false)
                .unwrap()
                .get("extra_body")
                .is_none()
        );
        for non_gemini in ["gemma-3-27b-it", "gpt-4o"] {
            let request = NormalizedRequest::new(non_gemini, vec![])
                .with_reasoning_effort(Some("none".to_owned()));
            let body = transport.build_body(&request, false).unwrap();
            assert!(body.get("extra_body").is_none(), "{non_gemini}: {body}");
        }
    }

    #[test]
    fn helium_does_not_apply_google_compat_fields_to_other_routes() {
        for base_url in [
            "https://openrouter.ai/api/v1",
            "https://inference-api.nousresearch.com/v1",
            "https://relay.example/v1",
            "https://generativelanguage.googleapis.com.evil.example/v1beta/openai",
            "https://generativelanguage.googleapis.com@relay.example/v1beta/openai",
            "https://aiplatform.googleapis.com.evil.example/v1beta1/projects/p/locations/global/endpoints/openapi",
            "https://relay.example/v1beta1/projects/p/locations/global/endpoints/openapi",
        ] {
            let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(base_url, None, None));
            let request = NormalizedRequest::new("google/gemini-helium", vec![])
                .with_reasoning_effort(Some("xhigh".to_owned()));
            let body = transport.build_body(&request, false).unwrap();
            assert_eq!(
                body["extra_body"],
                json!({"reasoning": {"enabled": true, "effort": "xhigh"}}),
                "{base_url}: {body}"
            );
            assert!(transport.post(body).build().unwrap().timeout().is_none());
        }
    }

    #[test]
    fn build_body_reasoning_and_tier_omit_when_unset() {
        let transport =
            OpenAiChatTransport::new(OpenAiChatConfig::new("http://127.0.0.1:0/v1", None, None));
        let base = NormalizedRequest::new("m", vec![json!({"role": "user", "content": "hi"})]);
        let body = transport.build_body(&base, false).unwrap();
        assert!(body.get("extra_body").is_none(), "{body}");
        assert!(body.get("service_tier").is_none(), "{body}");
        let req = base
            .clone()
            .with_reasoning_effort(Some("high".into()))
            .with_service_tier(Some("priority".into()));
        let body = transport.build_body(&req, false).unwrap();
        assert_eq!(body["extra_body"]["reasoning"]["effort"], "high");
        assert_eq!(body["extra_body"]["reasoning"]["enabled"], true);
        assert_eq!(body["service_tier"], "priority");
        let req = base.with_reasoning_effort(Some("none".into()));
        let body = transport.build_body(&req, false).unwrap();
        assert_eq!(body["extra_body"]["reasoning"]["enabled"], false);
    }

    #[test]
    fn build_body_temperature_and_max_tokens_omit_when_unset() {
        let transport =
            OpenAiChatTransport::new(OpenAiChatConfig::new("http://127.0.0.1:0/v1", None, None));
        let base = NormalizedRequest::new("m", vec![json!({"role": "user", "content": "hi"})]);
        let body = transport.build_body(&base, false).unwrap();
        // Byte-identical to the pre-field body: only the base keys.
        assert_eq!(
            body,
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            })
        );
    }

    #[test]
    fn build_body_temperature_and_max_tokens_field_names() {
        // Forced-prefix model on a custom base: max_completion_tokens.
        let transport =
            OpenAiChatTransport::new(OpenAiChatConfig::new("http://127.0.0.1:0/v1", None, None));
        let req = NormalizedRequest::new("gpt-5-mini", vec![json!({"role": "user"})])
            .with_temperature(Some(0.0))
            .with_max_tokens(Some(16));
        let body = transport.build_body(&req, false).unwrap();
        // Reasoning model: temperature stripped (default-only),
        // max_completion_tokens field name unchanged.
        assert!(body.get("temperature").is_none(), "{body}");
        assert_eq!(body["max_completion_tokens"], json!(16));
        assert!(body.get("max_tokens").is_none(), "{body}");
        // Prefixed model id: bare name after the last slash decides.
        let req = NormalizedRequest::new("openai/gpt-4o", vec![json!({"role": "user"})])
            .with_max_tokens(Some(16));
        let body = transport.build_body(&req, false).unwrap();
        assert_eq!(body["max_completion_tokens"], json!(16));
        // Plain model on a custom base: legacy max_tokens.
        let req = NormalizedRequest::new("claude-sonnet-4-5", vec![json!({"role": "user"})])
            .with_max_tokens(Some(16));
        let body = transport.build_body(&req, false).unwrap();
        assert_eq!(body["max_tokens"], json!(16));
        assert!(body.get("max_completion_tokens").is_none(), "{body}");
        // Direct OpenAI hostname forces the new field for any model.
        let transport = OpenAiChatTransport::new(OpenAiChatConfig::new(
            "https://api.openai.com/v1",
            None,
            None,
        ));
        let req = NormalizedRequest::new("some-model", vec![json!({"role": "user"})])
            .with_max_tokens(Some(16));
        let body = transport.build_body(&req, false).unwrap();
        assert_eq!(body["max_completion_tokens"], json!(16));
    }

    #[test]
    fn build_body_temperature_stripped_for_reasoning_models_only() {
        let transport =
            OpenAiChatTransport::new(OpenAiChatConfig::new("http://127.0.0.1:0/v1", None, None));
        let at = |model: &str, temperature: Option<f32>| {
            let req = NormalizedRequest::new(model, vec![json!({"role": "user"})])
                .with_temperature(temperature);
            transport.build_body(&req, false).unwrap()
        };
        // Stripped: reasoning families, bare-position after slash.
        for model in [
            "gpt-5-mini",
            "gpt-5-codex",
            "o1",
            "o3-mini",
            "o4-mini",
            "openai/gpt-5-codex",
        ] {
            let body = at(model, Some(0.0));
            assert!(body.get("temperature").is_none(), "{model}: {body}");
        }
        // Emitted verbatim: gpt-5-chat exemption + classic chat.
        for model in ["gpt-5-chat", "gpt-4o", "gpt-4o-mini"] {
            let body = at(model, Some(0.0));
            assert_eq!(body["temperature"], json!(0.0), "{model}: {body}");
        }
        // Unset stays absent everywhere.
        assert!(at("gpt-4o", None).get("temperature").is_none());
        assert!(at("gpt-5-mini", None).get("temperature").is_none());
        assert!(openai_default_temperature_only("GPT-5-MINI"));
        assert!(!openai_default_temperature_only("gpt-5-chat-latest"));
    }

    #[test]
    fn codex_refresh_response_parsing() {
        // Happy path with rotation.
        let got =
            parse_codex_refresh_response(200, "{\"access_token\":\"a1\",\"refresh_token\":\"r2\"}")
                .expect("rotated tokens parse");
        assert_eq!(got.access_token, "a1");
        assert_eq!(got.refresh_token.as_deref(), Some("r2"));
        // No rotation: refresh stays None (caller keeps the old).
        let got = parse_codex_refresh_response(200, "{\"access_token\":\"a1\"}")
            .expect("access-only parses");
        assert_eq!(got.refresh_token, None);
        // Fail-closed: missing/blank access, quota, relogin class,
        // malformed JSON all collapse to None.
        assert_eq!(
            parse_codex_refresh_response(200, "{\"refresh_token\":\"r\"}"),
            None
        );
        assert_eq!(
            parse_codex_refresh_response(200, "{\"access_token\":\"  \"}"),
            None
        );
        assert_eq!(
            parse_codex_refresh_response(429, "{\"access_token\":\"a1\"}"),
            None
        );
        assert_eq!(
            parse_codex_refresh_response(401, "{\"error\":\"invalid_grant\"}"),
            None
        );
        assert_eq!(parse_codex_refresh_response(200, "not json"), None);
        assert_eq!(parse_codex_refresh_response(500, ""), None);
        // Form encoding pins (hand-rolled percent-encode).
        assert_eq!(form_urlencode_value("a b+c/d="), "a+b%2Bc%2Fd%3D");
        assert_eq!(form_urlencode_value("plain-_.~1"), "plain-_.~1");
    }

    #[test]
    fn parse_complete_list_content() {
        let body = json!({
            "choices": [{
                "message": {"content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"}
                ]},
                "finish_reason": "stop"
            }]
        });
        assert_eq!(parse_complete_body(&body).unwrap().text, "ab");
    }
}
