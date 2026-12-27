//! OpenAI Responses (Codex) wire transport over `reqwest`.
//!
//! Wire semantics ported from Python `agent/transports/codex.py` +
//! `agent/codex_responses_adapter.py` (`_chat_messages_to_responses_input`,
//! `_responses_tools`, `_normalize_codex_response`, and the raw-event
//! assembler in `agent/codex_runtime.py`), trimmed to what the frozen
//! [`NormalizedRequest`](crate::NormalizedRequest) contract can express:
//!
//! - Request bodies carry stateless input and optional tools, reasoning,
//!   service tier, and output cap. The leading system prompt becomes
//!   instructions, or a developer item on GPT-6.2 and later. The direct
//!   OpenAI API leaves instructions unset when the caller supplies none.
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
//!   shared transport state is needed. The `openai-native` web
//!   pin swaps the client `web_search` function 1:1 for the
//!   server-executed `{"type": "web_search"}` built-in, but only
//!   on the official Codex backend and only when the transport
//!   was built with [`CodexConfig::with_native_web_search`] (the
//!   registering layer reads the pin from profile config). xAI's
//!   native-`web_search` swap keys off the same pin differently
//!   and lands with its own backend task.
//! - Non-streaming answers fold `output[]` items: `message` text
//!   (`output_text` and `refusal` parts) joins per Python's scan,
//!   commentary/analysis phases route away from the answer text,
//!   `function_call`/`custom_tool_call` items become tool calls, and
//!   `reasoning` items can be retained as opaque request metadata. Status folds completed->stop,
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
//!   Reasoning deltas are delivered separately from answer text. The
//!   terminal frame's `response.output` is never read — output items
//!   come from item events, as in Python (the SDK helper crashes on
//!   `output: null`).
//! - Call-id clamping uses truncation at the API's 64-char cap
//!   instead of Python's sha256 surrogate (both sides of a replayed
//!   pair clamp identically, which is the property that matters), and
//!   the no-id fallback hash is FNV-1a instead of sha256.

use std::collections::{HashMap, HashSet};

use futures::StreamExt;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};

use crate::model_route::{hostname_of, is_openai_api_host, normalize_model_for_provider};
use crate::sse::parse_arguments;
use crate::tool_history::{MISSING_TOOL_RESULT, normalize_tool_calls, raw_tool_id, unique_tool_id};
use crate::types::{
    EventObserver, NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport,
    TransportError,
};

/// Python `prompt_builder.DEFAULT_AGENT_IDENTITY`, verbatim.
const DEFAULT_AGENT_IDENTITY: &str = "You are Hermes Agent, built by Nous Research. Be direct: match the length of your reply to the weight of the ask — a one-line question gets a one-line answer, and finished work gets a short report of what changed, what's verified, and what's left, never a replay of the process. No filler (\"Great question,\" \"I'd be happy to\"), no restating the request back, no re-summarizing what you already said, no narrating tool calls the user can see. Plain claims over adjectives; when unsure, say so plainly. Agree because it's right, not because the user said it. Depth is earned — give it when the user asks for detail, teaches, or the stakes demand it, not by default.";

const MAX_ITEM_ID_LENGTH: usize = 64;
const OPENAI_MIN_OUTPUT_TOKENS: u64 = 16;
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
    /// Native `web_search` swap for the `openai-native` web pin:
    /// on the official Codex backend, a client `web_search`
    /// function is replaced 1:1 by the server-executed
    /// `{"type": "web_search"}` built-in. Transport-scoped (the
    /// registering layer sets it from profile config); default
    /// off, leaving the client function untouched.
    pub native_web_search: bool,
}

impl std::fmt::Debug for CodexConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("default_model", &self.default_model)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("native_web_search", &self.native_web_search)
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
            native_web_search: false,
        }
    }

    /// Attach a `max_output_tokens` cap.
    pub fn with_max_output_tokens(mut self, max_output_tokens: u64) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    /// Enable the native `web_search` swap (see
    /// [`Self::native_web_search`]). Only takes effect on the
    /// official Codex backend; other endpoints keep the client
    /// function untouched.
    pub fn with_native_web_search(mut self, native_web_search: bool) -> Self {
        self.native_web_search = native_web_search;
        self
    }

    /// Responses endpoint URL for this config.
    pub fn endpoint(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if let Ok(mut url) = reqwest::Url::parse(base) {
            let path = url.path().trim_end_matches('/');
            if path.ends_with("/responses") && url.path() == path {
                return url.into();
            }
            let path = if path.ends_with("/responses") {
                path.to_owned()
            } else {
                format!("{path}/responses")
            };
            url.set_path(&path);
            return url.into();
        }
        if base.ends_with("/responses") {
            base.to_string()
        } else {
            format!("{base}/responses")
        }
    }
}

/// `Transport` for OpenAI Responses (Codex) endpoints.
pub struct CodexTransport {
    client: Result<reqwest::Client, TransportError>,
    config: CodexConfig,
    profile_oauth: bool,
}

/// The profile's Codex login is scoped to the official HTTPS endpoint.
pub fn is_official_codex_base_url(base_url: &str) -> bool {
    reqwest::Url::parse(base_url.trim()).is_ok_and(|url| {
        url.scheme() == "https"
            && url.host_str() == Some("chatgpt.com")
            && url.port().is_none()
            && url.username().is_empty()
            && url.password().is_none()
            && (url.path() == "/backend-api/codex" || url.path().starts_with("/backend-api/codex/"))
    })
}

/// Bound by the agent for a single model call. A fallback can change the
/// endpoint, so only the final Responses transport may apply the ledger.
type Ledger = Box<dyn Fn(&mut Vec<Value>, &[Value], bool) -> Result<(), String> + Send + Sync>;

tokio::task_local! {
    static TURN_LEDGER: Ledger;
}

/// Scope profile-owned durable state to this call and its inline retries.
pub async fn with_codex_turn_ledger<F: std::future::Future>(
    ledger: impl Fn(&mut Vec<Value>, &[Value], bool) -> Result<(), String> + Send + Sync + 'static,
    request: F,
) -> F::Output {
    TURN_LEDGER.scope(Box::new(ledger), request).await
}

fn is_public_openai_origin(base: &str) -> bool {
    reqwest::Url::parse(base.trim()).is_ok_and(|url| {
        url.scheme() == "https"
            && matches!(
                url.host_str(),
                Some("api.openai.com" | "us.api.openai.com" | "eu.api.openai.com")
            )
            && url.port().is_none()
            && url.username().is_empty()
            && url.password().is_none()
    })
}

fn timing_item(item: &Value) -> Option<Value> {
    let kind = item["type"].as_str()?;
    let fields: &[&str] = match kind {
        "reasoning_deadline" => &["deadline", "reason"],
        "current_time_reminder" => &["current_time"],
        "clock_call" => &["call_id", "status"],
        "clock_call_output" => &["call_id", "status", "output"],
        _ => return None,
    };
    let id = item["id"].as_str().filter(|id| !id.trim().is_empty())?;
    if fields.contains(&"call_id") && item["call_id"].as_str().is_none_or(|s| s.trim().is_empty()) {
        return None;
    }
    let mut wire = json!({"type":kind,"id":id});
    for &field in fields {
        if !item[field].is_null() {
            wire[field] = item[field].clone();
        }
    }
    Some(wire)
}

/// A provider label alone cannot opt a relay into either Persistent protocol.
pub fn supports_persistent_reasoning(model: &str, base_url: &str) -> bool {
    let bare = model.trim().rsplit('/').next().unwrap_or_default();
    crate::strip_context_variant(bare).eq_ignore_ascii_case("gpt-6.3-astra")
        && (is_public_openai_origin(base_url) || is_official_codex_base_url(base_url))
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
        Self::with_client(config, reqwest::Client::new())
    }

    /// Build with a profile login. Redirects cannot carry it to another endpoint.
    pub fn with_profile_oauth(config: CodexConfig) -> Self {
        let client = reqwest::Client::builder()
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| TransportError::Transport(err.to_string()));
        Self {
            client,
            config,
            profile_oauth: true,
        }
    }

    /// Build with a caller-provided client (timeouts, proxies).
    pub fn with_client(config: CodexConfig, client: reqwest::Client) -> Self {
        Self {
            client: Ok(client),
            config,
            profile_oauth: false,
        }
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
        if self.profile_oauth && !is_official_codex_base_url(&self.config.base_url) {
            return Err(TransportError::InvalidResponse(
                "a Codex relay requires its own explicitly configured API key".to_owned(),
            ));
        }
        let host = hostname_of(&self.config.base_url);
        let direct_openai = is_openai_api_host(&host);
        let codex_backend = host == "chatgpt.com";
        let provider = if direct_openai {
            "openai"
        } else if codex_backend {
            "openai-codex"
        } else {
            "custom"
        };
        let requested_model = self.resolve_model(req)?;
        let model = normalize_model_for_provider(&requested_model, provider);
        let accepts_reasoning = !direct_openai || !openai_model_rejects_reasoning(&model);
        let effort = req
            .reasoning_effort
            .as_deref()
            .filter(|_| accepts_reasoning);
        let eligible = supports_persistent_reasoning(&model, &self.config.base_url);
        let persistent = effort.is_some_and(|word| word.trim().eq_ignore_ascii_case("persistent"));
        let public_clock = persistent && eligible && direct_openai;
        let effort = if persistent && eligible && codex_backend {
            Some("disabled")
        } else if direct_openai || codex_backend {
            effort.and_then(|word| openai_responses_effort(&model, word))
        } else {
            effort.filter(|_| !persistent)
        };

        let (instructions, payload) = match req.messages.split_first() {
            Some((first, rest)) if first.get("role").and_then(Value::as_str) == Some("system") => {
                (crate::sse::flatten_text(&first["content"]), rest)
            }
            _ => (String::new(), req.messages.as_slice()),
        };
        let instructions = instructions.trim();
        let instructions = if !direct_openai && instructions.is_empty() {
            DEFAULT_AGENT_IDENTITY
        } else {
            instructions
        };
        let issuer = responses_issuer(&host).map(|issuer| (issuer, model.as_ref()));
        let mut input = convert_messages(&normalize_tool_calls(payload), issuer, public_clock)?;
        let mut converted_tools = convert_tools(&req.tools);
        // Native web search (upstream `_alias_wire_tools` Codex
        // arm): with the `openai-native` pin on the official Codex
        // backend, swap a client `web_search` function 1:1 for the
        // server-executed built-in — appended once, never an
        // additive grant when no client tool was present. There is
        // no alias fallback here: unpinned, the client tool stays.
        if self.config.native_web_search
            && is_official_codex_base_url(&self.config.base_url)
            && converted_tools
                .iter()
                .any(|t| t.get("name").and_then(Value::as_str) == Some("web_search"))
        {
            converted_tools.retain(|t| t.get("name").and_then(Value::as_str) != Some("web_search"));
            converted_tools.push(json!({"type": "web_search"}));
        }
        let (mut response_tools, aliases) =
            alias_wire_tools(converted_tools, &self.config.base_url, public_clock);
        if public_clock {
            response_tools.push(json!({"type":"clock"}));
        }
        if !aliases.is_empty() {
            let wire_names: HashMap<&str, &str> = aliases
                .iter()
                .map(|(alias, original)| (original.as_str(), alias.as_str()))
                .collect();
            for item in &mut input {
                if item["type"] == "function_call"
                    && let Some(alias) = item["name"].as_str().and_then(|name| wire_names.get(name))
                {
                    item["name"] = json!(alias);
                }
            }
        }
        let mut body = json!({"model": model, "store": false});
        if !instructions.is_empty() {
            if uses_developer_instructions(&model) {
                input.insert(
                    0,
                    json!({
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": instructions}],
                    }),
                );
            } else {
                body["instructions"] = json!(instructions);
            }
        }
        if eligible
            && codex_backend
            && let Ok(result) =
                TURN_LEDGER.try_with(|ledger| ledger(&mut input, &response_tools, persistent))
        {
            result.map_err(TransportError::InvalidResponse)?;
        }
        body["input"] = Value::Array(input);
        if !response_tools.is_empty() {
            body["tools"] = Value::Array(response_tools);
            body["tool_choice"] = json!("auto");
            body["parallel_tool_calls"] = json!(true);
        }
        // Per-request cap wins over config.
        if let Some(cap) = req
            .max_tokens
            .map(u64::from)
            .or(self.config.max_output_tokens)
        {
            let cap = if direct_openai {
                cap.max(OPENAI_MIN_OUTPUT_TOKENS)
            } else {
                cap
            };
            body["max_output_tokens"] = json!(cap);
        }
        // The direct API accepts sampling on its chat model families.
        if let Some(temperature) = req.temperature
            && direct_openai
            && (openai_model_rejects_reasoning(&model)
                || model.to_ascii_lowercase().starts_with("gpt-5-chat"))
        {
            body["temperature"] = json!(temperature);
        }
        if public_clock {
            body["reasoning"] =
                json!({"experimental":{"persistent":{"deadline":"24h"}},"summary":"auto"});
        } else if let Some(effort) = effort {
            body["reasoning"] = if effort == "none" {
                json!({"effort": "none"})
            } else {
                json!({"effort": effort, "summary": "auto"})
            };
        }
        if (direct_openai || codex_backend) && accepts_reasoning && effort != Some("none") {
            // Stateless requests need the opaque reasoning items back on tool follow-ups.
            body["include"] = json!(["reasoning.encrypted_content"]);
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

    fn publish_metadata(
        &self,
        observer: &dyn EventObserver,
        model: &str,
        usage: Option<&Value>,
        items: impl IntoIterator<Item = (usize, Value)>,
        tool_positions: &[(String, i64)],
    ) {
        let host = hostname_of(&self.config.base_url);
        let mut metadata: Vec<Value> = if let Some(issuer) = responses_issuer(&host) {
            items
                .into_iter()
                .filter_map(|(index, item)| {
                    if is_public_openai_origin(&self.config.base_url)
                        && model.eq_ignore_ascii_case("gpt-6.3-astra")
                        && let Some(mut wire) = timing_item(&item)
                    {
                        wire["_issuer_kind"] = json!(issuer);
                        wire["_issuer_model"] = json!(model);
                        wire["_codex_output_index"] = json!(index);
                        return Some(wire);
                    }
                    let encrypted = item["encrypted_content"].as_str()?;
                    let id = item["id"].as_str().unwrap_or_default();
                    if item["type"] != "reasoning"
                        || encrypted.trim().is_empty()
                        || id.starts_with("rs_tmp_")
                    {
                        return None;
                    }
                    Some(json!({
                        "type": "reasoning",
                        "id": id,
                        "summary": item["summary"].as_array().cloned().unwrap_or_default(),
                        "encrypted_content": encrypted,
                        "_issuer_kind": issuer,
                        "_issuer_model": model,
                        "_codex_output_index": index,
                    }))
                })
                .collect()
        } else {
            Vec::new()
        };
        for (call_id, index) in tool_positions {
            if *index < 0 || call_id.trim().is_empty() {
                continue;
            }
            metadata.push(json!({
                "type": "codex.tool_call_position",
                "call_id": call_id,
                "_codex_output_index": index,
            }));
        }
        observer.on_response_metadata(usage, &metadata);
    }

    /// Publish the metadata accumulated by a streaming response: the
    /// reasoning items captured from `output_item.done` frames plus the
    /// positions of its completed tool calls.
    pub fn publish_accumulated_metadata(
        &self,
        observer: &dyn EventObserver,
        model: &str,
        acc: &mut CodexStreamAccumulator,
    ) {
        let positions = acc.completed_tool_call_positions();
        let items = acc.reasoning_items.take().unwrap_or_default();
        self.publish_metadata(observer, model, acc.usage(), items, &positions);
    }

    /// Decode a Responses body and deliver replay metadata for the issuing
    /// model and endpoint. `aliases` is the map returned by `build_wire`.
    pub fn parse_response(
        &self,
        model: &str,
        body: &Value,
        aliases: &HashMap<String, String>,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        let response = parse_complete_body(body, aliases)?;
        if let Some(observer) = observer {
            let output: Vec<Value> = body["output"]
                .as_array()
                .into_iter()
                .flatten()
                .cloned()
                .collect();
            // Join each decoded tool call to its output position in
            // original order; `parse_complete_body` pushes calls in
            // output order, one per function/custom item.
            let mut tool_calls = response.tool_calls.iter();
            let mut positions: Vec<(String, i64)> = Vec::new();
            for (index, item) in output.iter().enumerate() {
                if matches!(
                    item["type"].as_str(),
                    Some("function_call" | "custom_tool_call")
                ) && let Some(call) = tool_calls.next()
                    && let Ok(index) = i64::try_from(index)
                {
                    positions.push((call.id.clone(), index));
                }
            }
            self.publish_metadata(
                observer,
                model,
                response.usage.as_ref(),
                output.into_iter().enumerate(),
                &positions,
            );
        }
        Ok(response)
    }

    fn post(&self, body: Value) -> Result<reqwest::RequestBuilder, TransportError> {
        let mut request = self
            .client
            .as_ref()
            .map_err(Clone::clone)?
            .post(self.config.endpoint())
            .header(reqwest::header::ACCEPT, "application/json")
            .json(&body);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key.expose_secret());
        }
        Ok(request)
    }

    /// One non-streaming request plus the provider-reported model
    /// from the Responses envelope (`None` when the envelope carries
    /// no usable `model` field). Single-shot HTTP with no retry.
    async fn complete_reported(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<(NormalizedResponse, Option<String>), TransportError> {
        let (body, aliases) = self.build_wire(req, false)?;
        let model = observer.map(|_| body["model"].as_str().unwrap_or_default().to_owned());
        let resp = self
            .post(body)?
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
        let response = self.parse_response(
            model.as_deref().unwrap_or_default(),
            &value,
            &aliases,
            observer,
        )?;
        Ok((response, reported))
    }
}

/// Chat-era models and their fine-tunes reject the whole reasoning object.
fn openai_model_rejects_reasoning(model: &str) -> bool {
    let name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let name = name.strip_prefix("ft:").unwrap_or(&name);
    let is_gpt4 = name
        .strip_prefix("gpt-4")
        .is_some_and(|suffix| !suffix.as_bytes().first().is_some_and(u8::is_ascii_digit));
    name.starts_with("gpt-3.5") || is_gpt4 || name.starts_with("chatgpt-")
}

/// OpenAI's generation-specific effort vocabulary from upstream
/// `agent/reasoning_effort.py`. An unsupported disable leaves the model's
/// default effort in place. Other requested levels round down when possible.
fn openai_responses_effort(model: &str, requested: &str) -> Option<&'static str> {
    const LEVELS: [&str; 8] = [
        "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
    ];
    let bare = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let mandatory = matches!(
        bare.as_str(),
        "gpt-6-astra" | "gpt-6.2-astra" | "gpt-6.2-sol" | "gpt-6.3-astra"
    ) || bare.starts_with("gpt-6.1-sol");
    let accepts_max = mandatory
        || bare.contains("gpt-5.6")
        || bare.starts_with("gpt-6-sol")
        || bare.starts_with("gpt-6-luna")
        || bare == "gpt-daybreak-blue-latest";
    let effort = requested.trim();
    if effort.eq_ignore_ascii_case("persistent") {
        return Some(if accepts_max { "max" } else { "xhigh" });
    }
    if effort.eq_ignore_ascii_case("none") {
        return (!mandatory).then_some("none");
    }
    let index = LEVELS
        .iter()
        .position(|level| level.eq_ignore_ascii_case(effort))?;
    Some(LEVELS[index.clamp(2, if accepts_max { 6 } else { 5 })])
}

/// GPT-6.2 and later append top-level instructions after the conversation.
/// A leading developer item keeps the system prompt in the stable prefix.
fn uses_developer_instructions(model: &str) -> bool {
    let lower = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let Some(version) = lower.strip_prefix("gpt-") else {
        return false;
    };
    let mut version = version.split('-').next().unwrap_or_default().split('.');
    let major = version.next().and_then(|part| part.parse::<u32>().ok());
    let minor = version.next().and_then(|part| part.parse::<u32>().ok());
    major.is_some_and(|major| major >= 7 || major == 6 && minor.is_some_and(|minor| minor >= 2))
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
/// excluded; the openai-native swap lives in `build_wire`). Returns
/// `(tools, {alias: original})`.
fn alias_wire_tools(
    tools: Vec<Value>,
    base_url: &str,
    public_clock: bool,
) -> (Vec<Value>, HashMap<String, String>) {
    let host = hostname_of(base_url);
    let mut reserved: Vec<&str> = Vec::new();
    if public_clock {
        reserved.push("clock");
    }
    if host == "opencode.ai" {
        reserved.extend(OPENCODE_RESERVED);
    }
    if host == "api.perplexity.ai" {
        reserved.extend(PERPLEXITY_RESERVED);
    }
    if is_openai_api_host(&host)
        || matches!(
            host.as_str(),
            "chatgpt.com" | "api.x.ai" | "cli-chat-proxy.grok.com"
        )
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
    pending: Vec<PendingCallId>,
}

struct PendingCallId {
    raw: String,
    canonical: String,
    wire: String,
}

impl WireCallIds {
    fn for_call(&mut self, raw: String, call_id: &str) -> String {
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
        self.pending.push(PendingCallId {
            raw,
            canonical: call_id.to_owned(),
            wire: wire.clone(),
        });
        wire
    }

    fn for_output(&mut self, raw: &str, canonical: Option<&str>) -> Option<String> {
        let index = self
            .pending
            .iter()
            .position(|id| id.raw == raw)
            .or_else(|| {
                let canonical = canonical?;
                self.pending.iter().position(|id| id.canonical == canonical)
            })?;
        Some(self.pending.remove(index).wire)
    }

    fn finish_batch(&mut self, items: &mut Vec<Value>) {
        items.extend(self.pending.drain(..).map(|id| {
            json!({"type": "function_call_output", "call_id": id.wire, "output": MISSING_TOOL_RESULT})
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
    let raw_id = json!(raw_tool_id(&msg["tool_call_id"]));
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
    let Some(wire_call_id) = wire_ids.for_output(raw_id.as_str().unwrap_or(""), call_id.as_deref())
    else {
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

fn responses_issuer(host: &str) -> Option<&str> {
    if host == "chatgpt.com" {
        Some("codex_backend")
    } else if is_openai_api_host(host) {
        Some(host)
    } else {
        None
    }
}

/// Convert chat history to Responses input items in wire order.
fn convert_messages(
    messages: &[Value],
    issuer: Option<(&str, &str)>,
    public_clock: bool,
) -> Result<Vec<Value>, TransportError> {
    let mut items: Vec<Value> = Vec::new();
    let mut seen_item_ids: HashSet<String> = HashSet::new();
    let mut wire_ids = WireCallIds::default();
    let latest_user = messages.iter().rposition(|msg| msg["role"] == "user");
    for (position, msg) in messages.iter().enumerate() {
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
                let stamped_issuer = ri["_issuer_kind"].as_str().unwrap_or_default();
                let stamped_model = ri["_issuer_model"].as_str().unwrap_or_default();
                if !issuer.is_some_and(|(kind, model)| {
                    kind == stamped_issuer
                        && (model == stamped_model
                            || (kind == "codex_backend" && stamped_model.is_empty()))
                }) {
                    continue;
                }
                if public_clock
                    && ri["_current_turn"]
                        .as_bool()
                        .unwrap_or_else(|| latest_user.is_some_and(|start| position > start))
                    && let Some(wire) = timing_item(ri)
                {
                    if let Some(id) = wire["id"].as_str()
                        && seen_item_ids.insert(id.to_owned())
                    {
                        replay.push((replay_position(ri, -1.0), seq, wire));
                        seq += 1;
                    }
                    continue;
                }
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
                if ri["type"] != "reasoning" {
                    continue;
                }
                let wire = json!({
                    "type": "reasoning",
                    "summary": ri["summary"].as_array().cloned().unwrap_or_default(),
                    "encrypted_content": encrypted,
                });
                if !item_id.is_empty() {
                    seen_item_ids.insert(item_id.to_string());
                }
                replay.push((replay_position(ri, -1.0), seq, wire));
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
                let mut raw = raw_tool_id(&tc["id"]);
                if raw.is_empty() {
                    raw = raw_tool_id(&tc["call_id"]);
                }
                let wire_call_id = wire_ids.for_call(raw, &call_id);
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
        // A function call already follows its reasoning. A blank spacer
        // is needed only when a reasoning item has no other follower.
        let has_text = !content_parts.is_empty() || !content_text.trim().is_empty();
        let needs_follower = has_text || (has_encrypted_reasoning && tool_items.is_empty());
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

/// Keep non-terminal statuses distinct from a completed answer.
fn map_response_status(status: &str, incomplete_reason: Option<&str>) -> String {
    match status {
        "completed" => "stop".to_string(),
        "incomplete" => match incomplete_reason {
            Some("reasoning_deadline_exceeded") => "reasoning_deadline_exceeded".to_string(),
            Some("content_filter") => "content_filter".to_string(),
            Some("max_output_tokens" | "length") => "length".to_string(),
            _ => "incomplete".to_string(),
        },
        "queued" | "in_progress" => "incomplete".to_string(),
        _ => status.to_owned(),
    }
}

const INCOMPLETE_STATUSES: [&str; 3] = ["queued", "in_progress", "incomplete"];

fn tool_item_can_be_complete(item: &Value) -> bool {
    lower_opt(item.get("status")).is_none_or(|status| status == "completed")
}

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
    let response_finish = status
        .as_deref()
        .map(|s| map_response_status(s, incomplete_reason.as_deref()));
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
                finish_reason: response_finish,
                usage,
            });
        }
        if matches!(
            response_finish.as_deref(),
            Some("length" | "content_filter" | "reasoning_deadline_exceeded")
        ) {
            return Ok(NormalizedResponse {
                text: String::new(),
                tool_calls: Vec::new(),
                finish_reason: response_finish,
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
    let mut has_incomplete_items = false;
    let mut has_incomplete_tool = false;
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
            "function_call" | "custom_tool_call" => {
                let call = response_tool_call(item, item_type, tool_calls.len(), aliases);
                has_incomplete_tool |= !tool_item_can_be_complete(item)
                    || call.name.is_empty()
                    || (item_type == "function_call"
                        && !item["arguments"]
                            .as_str()
                            .is_some_and(crate::sse::arguments_complete));
                tool_calls.push(call);
            }
            // reasoning / compaction / unknown items: tolerated and
            // skipped (no frozen field carries them).
            _ => {}
        }
    }
    let finish_reason = if status.as_deref() != Some("completed") {
        response_finish
    } else if has_incomplete_tool {
        Some("incomplete".to_string())
    } else if !tool_calls.is_empty() {
        Some("tool_calls".to_string())
    } else if (has_incomplete_items || saw_commentary_phase) && !saw_final_answer_phase {
        Some("incomplete".to_string())
    } else {
        response_finish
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
        let (body, aliases) = self.build_wire(req, true)?;
        let model = observer.map(|_| body["model"].as_str().unwrap_or_default().to_owned());
        let capture_reasoning = observer.is_some() && body.get("include").is_some();
        let resp = self
            .post(body)?
            .send()
            .await
            .map_err(|e| TransportError::Transport(e.to_string()))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let detail = crate::client::error_body(resp, self.config.api_key.as_ref()).await;
            return Err(TransportError::Provider(format!("HTTP {status}: {detail}")));
        }
        let mut acc = CodexStreamAccumulator::new(aliases);
        if capture_reasoning {
            acc.enable_reasoning_capture();
        }
        let mut events = Vec::new();
        let mut byte_stream = resp.bytes_stream();
        while let Some(chunk) = byte_stream.next().await {
            let chunk = chunk.map_err(|e| TransportError::Transport(e.to_string()))?;
            let chunk_events = acc.push_bytes(&chunk);
            if let Some(observer) = observer {
                for event in &chunk_events {
                    if !matches!(event, NormalizedEvent::Finish { .. })
                        || acc.stream_error().is_none()
                    {
                        observer.on_event(event);
                    }
                }
            }
            events.extend(chunk_events);
            if acc.finish_emitted {
                break;
            }
        }
        let tail = acc.finish();
        if let Some(err) = acc.stream_error() {
            return Err(TransportError::Provider(err.to_string()));
        }
        if let Some((observer, model)) = observer.zip(model.as_deref()) {
            for event in &tail {
                observer.on_event(event);
            }
            self.publish_accumulated_metadata(observer, model, &mut acc);
        }
        events.extend(tail);
        Ok(events)
    }
}

/// One streamed function call (announced by `output_item.added`,
/// confirmed by `output_item.done`).
#[derive(Debug, Default)]
struct CodexCallSlot {
    item_id: String,
    call_id: String,
    event_id: String,
    output_index: Option<i64>,
    name: String,
    arg_parts: Vec<String>,
    done_arguments: Option<String>,
    notified: bool,
    completed: bool,
}

impl CodexCallSlot {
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
    seen_call_ids: HashSet<String>,
    item_phases: HashMap<String, String>,
    active_phase: Option<String>,
    text_parts: Vec<String>,
    usage: Option<Value>,
    reasoning_items: Option<Vec<(usize, Value)>>,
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
            seen_call_ids: HashSet::new(),
            item_phases: HashMap::new(),
            active_phase: None,
            text_parts: Vec::new(),
            usage: None,
            reasoning_items: None,
            stream_error: None,
            skipped_lines: 0,
            finish_emitted: false,
            terminal_status: None,
            terminal_incomplete_reason: None,
            aliases,
        }
    }

    /// Retain completed reasoning items for later metadata publication.
    pub fn enable_reasoning_capture(&mut self) {
        self.reasoning_items = Some(Vec::new());
    }

    /// Completed calls and their validated output positions, keyed by
    /// the normalized event id dispatch sees. Calls without a
    /// non-negative position are omitted.
    pub fn completed_tool_call_positions(&self) -> Vec<(String, i64)> {
        self.slots
            .iter()
            .filter_map(|slot| {
                if !slot.completed || slot.event_id.trim().is_empty() {
                    return None;
                }
                let index = slot.output_index?;
                (index >= 0).then(|| (slot.event_id.clone(), index))
            })
            .collect()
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
        if self.stream_error.is_some() {
            return Some("failed".to_string());
        }
        let status = self.terminal_status.as_deref()?;
        if status == "completed" && !self.slots.is_empty() {
            let all_completed = self
                .slots
                .iter()
                .all(|slot| slot.completed && slot.notified);
            return Some(
                if all_completed {
                    "tool_calls"
                } else {
                    "incomplete"
                }
                .into(),
            );
        }
        Some(map_response_status(
            status,
            self.terminal_incomplete_reason.as_deref(),
        ))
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
                id: slot.event_id.clone(),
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
        let slot = output_index
            .and_then(|index| self.by_output_index.get(&index).copied())
            .or_else(|| {
                self.by_item_id
                    .get(item_id)
                    .copied()
                    .filter(|&idx| output_index.is_none() || self.slots[idx].output_index.is_none())
            });
        let idx = slot.unwrap_or_else(|| {
            let idx = self.slots.len();
            self.slots.push(CodexCallSlot::default());
            idx
        });
        if !item_id.is_empty() {
            self.by_item_id.entry(item_id.to_owned()).or_insert(idx);
            if self.slots[idx].item_id.is_empty() {
                self.slots[idx].item_id = item_id.to_owned();
            }
        }
        if let Some(index) = output_index {
            self.by_output_index.insert(index, idx);
            self.slots[idx].output_index = Some(index);
        }
        idx
    }

    fn event_id(&mut self, index: usize) -> String {
        let slot = &mut self.slots[index];
        if slot.event_id.is_empty() {
            let base = if slot.call_id.trim().is_empty() {
                &slot.item_id
            } else {
                &slot.call_id
            };
            slot.event_id = unique_tool_id(&mut self.seen_call_ids, base);
        }
        slot.event_id.clone()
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
            let name = slot.name.clone();
            events.push(NormalizedEvent::ToolCallStarted {
                id: self.event_id(idx),
                name,
            });
        }
    }

    fn confirm_tool_item(
        &mut self,
        item: &Value,
        output_index: Option<i64>,
        events: &mut Vec<NormalizedEvent>,
    ) {
        let args_field = match item["type"].as_str() {
            Some("function_call") => "arguments",
            Some("custom_tool_call") => "input",
            _ => return,
        };
        let id = item["id"].as_str().unwrap_or("");
        let idx = self.slot_index(id, output_index);
        let prior_name = &self.slots[idx].name;
        let name_changed =
            !prior_name.is_empty() && item["name"].as_str().is_some_and(|name| name != prior_name);
        self.note_call_identity(idx, item, events);
        let slot = &mut self.slots[idx];
        slot.completed = false;
        let Some(args) = item[args_field].as_str().or(slot.done_arguments.as_deref()) else {
            return;
        };
        if name_changed
            || !tool_item_can_be_complete(item)
            || (args_field == "arguments" && !crate::sse::arguments_complete(args))
        {
            return;
        }
        let streamed = slot.arg_parts.concat();
        if let Some(suffix) = args.strip_prefix(&streamed) {
            if !suffix.is_empty() {
                let fragment = suffix.to_owned();
                slot.arg_parts.push(fragment.clone());
                events.push(NormalizedEvent::ToolCallArgsDelta {
                    id: self.event_id(idx),
                    fragment,
                });
            }
        } else if args_field != "arguments"
            || !crate::sse::arguments_complete(&streamed)
            || parse_arguments(&streamed) != parse_arguments(args)
        {
            return;
        }
        self.slots[idx].completed = true;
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
                if matches!(itype, "function_call" | "custom_tool_call") {
                    let id = item.get("id").and_then(Value::as_str).unwrap_or("");
                    let idx = self.slot_index(id, output_index);
                    self.note_call_identity(idx, &item, &mut events);
                    if let Some(args) = item.get("arguments").and_then(Value::as_str)
                        && !args.is_empty()
                        && self.slots[idx].arg_parts.is_empty()
                    {
                        self.slots[idx].arg_parts.push(args.to_owned());
                        events.push(NormalizedEvent::ToolCallArgsDelta {
                            id: self.event_id(idx),
                            fragment: args.to_owned(),
                        });
                    }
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
                    self.slots[idx].completed = false;
                    self.slots[idx].arg_parts.push(delta.to_string());
                    let event_id = self.event_id(idx);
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
                if (itype == "reasoning" || timing_item(&item).is_some())
                    && let Some(items) = &mut self.reasoning_items
                {
                    let index = output_index
                        .and_then(|index| usize::try_from(index).ok())
                        .unwrap_or(items.len());
                    items.push((index, item));
                    return events;
                }
                self.confirm_tool_item(&item, output_index, &mut events);
            }
            "response.completed"
            | "response.incomplete"
            | "response.failed"
            | "response.cancelled" => {
                let resp = payload.get("response").cloned().unwrap_or(Value::Null);
                let event_status = event_type.trim_start_matches("response.");
                let status = if event_status == "completed" {
                    lower_opt(resp.get("status")).unwrap_or_else(|| event_status.to_owned())
                } else {
                    event_status.to_owned()
                };
                self.terminal_incomplete_reason =
                    lower_opt(resp.get("incomplete_details").and_then(|d| d.get("reason")));
                if let Some(usage) = resp.get("usage").filter(|v| !v.is_null()) {
                    self.usage = Some(usage.clone());
                }
                if let Some(items) = &mut self.reasoning_items
                    && let Some(output) = resp["output"].as_array()
                {
                    for (index, item) in output.iter().enumerate() {
                        if ((item["type"] == "reasoning" && item["encrypted_content"].is_string())
                            || timing_item(item).is_some())
                            && !items.iter().any(|(prior, saved)| {
                                *prior == index
                                    && (saved["encrypted_content"].is_string()
                                        || timing_item(saved).is_some())
                            })
                        {
                            items.push((index, item.clone()));
                        }
                    }
                }
                if status == "completed"
                    && let Some(output) = resp["output"].as_array()
                {
                    for (index, item) in output.iter().enumerate() {
                        self.confirm_tool_item(item, i64::try_from(index).ok(), &mut events);
                    }
                }
                if (matches!(status.as_str(), "failed" | "cancelled")
                    || resp.get("error").is_some_and(|error| !error.is_null()))
                    && self.stream_error.is_none()
                {
                    self.stream_error = Some(format_responses_error(resp.get("error"), &status));
                }
                self.terminal_status = Some(status);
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
        // This reasoning model requires the provider's default temperature.
        let req = base.with_temperature(Some(0.0));
        let (body, _) = transport.build_wire(&req, false).unwrap();
        assert!(body.get("temperature").is_none(), "{body}");
    }

    #[test]
    fn direct_responses_sends_temperature_only_for_chat_model_families() {
        let direct = transport();
        for stream in [false, true] {
            let request = NormalizedRequest::new("openai-api:gpt-4o-mini", sample_messages())
                .with_temperature(Some(0.25));
            let (body, _) = direct.build_wire(&request, stream).unwrap();
            assert_eq!(body["model"], "gpt-4o-mini");
            assert_eq!(body["temperature"], json!(0.25));
            let request = NormalizedRequest::new("openai-api:gpt-6-luna", sample_messages())
                .with_temperature(Some(0.25));
            let (body, _) = direct.build_wire(&request, stream).unwrap();
            assert_eq!(body["model"], "gpt-6-luna");
            assert!(body.get("temperature").is_none());
        }
    }

    #[test]
    fn profile_oauth_requires_the_official_https_codex_endpoint() {
        for base_url in [
            "http://chatgpt.com/backend-api/codex",
            "https://chatgpt.com:444/backend-api/codex",
            "https://chatgpt.com/api",
            "https://chatgpt.example.invalid/backend-api/codex",
        ] {
            let transport =
                CodexTransport::with_profile_oauth(CodexConfig::new(base_url, None, None));
            assert!(
                matches!(
                    transport.build_wire(
                        &NormalizedRequest::new("gpt-5-codex", sample_messages()),
                        false
                    ),
                    Err(TransportError::InvalidResponse(_))
                ),
                "{base_url}"
            );
        }
        assert!(is_official_codex_base_url(
            "https://CHATGPT.com:443/backend-api/codex/responses"
        ));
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
    fn direct_responses_strict_schema_for_both_requests_of_a_tool_turn() {
        let transport = transport();
        let image_url = "https://images.example/fixture.png";
        let user = json!({
            "type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Read the picture."},
                {"type": "input_image", "image_url": image_url, "detail": "high"}
            ]
        });
        let parameters = json!({"type": "object", "properties": {}, "additionalProperties": false});
        for (selector, model, developer) in [
            ("openai/gpt-6-luna", "gpt-6-luna", false),
            ("openai-api:gpt-6.2-sol", "gpt-6.2-sol", true),
        ] {
            for stream in [false, true] {
                let mut request = NormalizedRequest::new(
                    selector,
                    vec![
                        json!({"role": "system", "content": "Be terse."}),
                        json!({"role": "user", "content": [
                            {"type": "text", "text": "Read the picture."},
                            {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}}
                        ]}),
                    ],
                )
                .with_tools(vec![json!({
                    "type": "function",
                    "function": {
                        "name": "tool_search", "description": "Find tools.",
                        "strict": true, "parameters": parameters
                    }
                })])
                .with_reasoning_effort(Some("high".into()))
                .with_service_tier(Some("priority".into()))
                .with_temperature(Some(0.4))
                .with_max_tokens(Some(256));
                let mut expected = json!({
                    "model": model,
                    "input": [user],
                    "tools": [{
                        "type": "function", "name": "hermes_tool_search", "description": "Find tools.",
                        "strict": true, "parameters": parameters
                    }],
                    "tool_choice": "auto",
                    "parallel_tool_calls": true,
                    "store": false,
                    "reasoning": {"effort": "high", "summary": "auto"},
                    "include": ["reasoning.encrypted_content"],
                    "service_tier": "priority",
                    "max_output_tokens": 256
                });
                if stream {
                    expected["stream"] = json!(true);
                }
                if developer {
                    expected["input"].as_array_mut().unwrap().insert(
                        0,
                        json!({
                            "type": "message", "role": "developer",
                            "content": [{"type": "input_text", "text": "Be terse."}]
                        }),
                    );
                } else {
                    expected["instructions"] = json!("Be terse.");
                }

                let (first, aliases) = transport.build_wire(&request, stream).unwrap();
                assert_eq!(first, expected);
                assert_eq!(aliases["hermes_tool_search"], "tool_search");
                let post = transport.post(first).unwrap().build().unwrap();
                assert_eq!(post.url().as_str(), "https://api.openai.com/v1/responses");
                for header in post.headers().keys() {
                    assert!(
                        matches!(header.as_str(), "authorization" | "content-type" | "accept"),
                        "{header}"
                    );
                }

                let response = json!({"status": "completed", "output": [{
                    "type": "function_call", "id": "fc_1", "call_id": "call_1",
                    "name": "hermes_tool_search", "arguments": "{}"
                }]});
                let call = &parse_complete_body(&response, &aliases).unwrap().tool_calls[0];
                request.messages.extend([
                    json!({"role": "assistant", "content": null, "tool_calls": [{
                        "id": call.id, "name": call.name, "arguments": call.arguments
                    }], "codex_reasoning_items": [{
                        "type": "reasoning", "summary": [], "encrypted_content": "opaque",
                        "id": "rs_1", "_issuer_model": model, "_issuer_kind": "api.openai.com"
                    }, {
                        "type": "reasoning", "summary": [], "encrypted_content": "other_route",
                        "id": "rs_2", "_issuer_model": model, "_issuer_kind": "chatgpt.com"
                    }]}),
                    json!({"role": "tool", "tool_call_id": call.id, "content": "tool result"}),
                ]);
                expected["input"].as_array_mut().unwrap().extend([
                    json!({"type": "reasoning", "summary": [], "encrypted_content": "opaque"}),
                    json!({
                        "type": "function_call", "call_id": "call_1",
                        "name": "hermes_tool_search", "arguments": "{}"
                    }),
                    json!({"type": "function_call_output", "call_id": "call_1", "output": "tool result"}),
                ]);
                assert_eq!(transport.build_wire(&request, stream).unwrap().0, expected);
            }
        }
    }

    #[test]
    fn direct_gpt_4o_mini_accepts_a_call_without_reasoning_or_codex_instructions() {
        let transport = transport();
        for model in ["gpt-4o-mini", "openai/gpt-4o-mini"] {
            let req = NormalizedRequest::new(model, vec![json!({"role": "user", "content": "hi"})])
                .with_reasoning_effort(Some("high".into()))
                .with_max_tokens(Some(1));
            let (body, _) = transport.build_wire(&req, false).unwrap();
            assert_eq!(
                body,
                json!({
                    "model": "gpt-4o-mini",
                    "input": [{"type": "message", "role": "user", "content": "hi"}],
                    "store": false,
                    "max_output_tokens": 16,
                })
            );
        }
        assert!(openai_model_rejects_reasoning("ft:gpt-4.1-mini:org::model"));
        assert!(!openai_model_rejects_reasoning("gpt-6-luna"));
    }

    #[test]
    fn astra_persistent_never_reaches_other_wires_as_a_literal_effort() {
        let request = NormalizedRequest::new("gpt-6.3-astra", sample_messages())
            .with_reasoning_effort(Some("persistent".into()));
        let chat = crate::OpenAiChatTransport::new(crate::OpenAiChatConfig::new(
            "https://relay.example/v1",
            None,
            None,
        ));
        let messages = crate::AnthropicTransport::new(crate::AnthropicConfig::new(
            "https://relay.example/anthropic",
            None,
            None,
        ));
        for body in [
            chat.build_body(&request, false).unwrap(),
            messages.build_body(&request, false).unwrap(),
        ] {
            assert!(!body.to_string().contains("persistent"));
        }
    }

    #[test]
    fn astra_persistent_exhaustion_is_terminal_on_both_response_paths() {
        let response = json!({"status":"incomplete","incomplete_details":{"reason":"reasoning_deadline_exceeded"},"output_text":"partial"});
        let normal = parse_complete_body(&response, &HashMap::new()).unwrap();
        let mut stream = CodexStreamAccumulator::new(HashMap::new());
        feed_all(
            &mut stream,
            &format!(
                "data: {}\n\n",
                json!({"type":"response.incomplete","response":response})
            ),
        );
        for reason in [normal.finish_reason, stream.finish_reason()] {
            assert_eq!(reason.as_deref(), Some("reasoning_deadline_exceeded"));
        }
    }

    #[test]
    fn astra_persistent_is_scoped_to_the_model_and_responses_origin() {
        for model in ["gpt-6.3-astra", "openai/gpt-6.3-astra-900k"] {
            let mut req = NormalizedRequest::new(model, sample_messages())
                .with_reasoning_effort(Some("persistent".into()));
            req.tools = vec![
                json!({"type":"function","function":{"name":"clock","parameters":{"type":"object"}}}),
            ];
            for url in [
                "https://api.openai.com/v1",
                "https://us.api.openai.com/v1",
                "https://eu.api.openai.com/v1",
                "https://chatgpt.com/backend-api/codex",
                "https://chatgpt.com/other",
                "https://relay.example/v1",
            ] {
                let transport = CodexTransport::new(CodexConfig::new(url, None, None));
                for stream in [true, false] {
                    let (body, aliases) = transport.build_wire(&req, stream).unwrap();
                    let reasoning = &body["reasoning"];
                    let tools = body["tools"].as_array().expect("tools");
                    let clocks = tools.iter().filter(|t| t["type"] == "clock").count();
                    if url.ends_with("openai.com/v1") {
                        assert_eq!(
                            reasoning["experimental"]["persistent"]["deadline"], "24h",
                            "{url}"
                        );
                        assert!(reasoning.get("effort").is_none());
                        assert_eq!(clocks, 1);
                        let name = tools.iter().find(|t| t["type"] == "function").unwrap()["name"]
                            .as_str()
                            .unwrap();
                        assert_ne!(name, "clock");
                        assert_eq!(aliases.get(name).map(String::as_str), Some("clock"));
                    } else {
                        assert_eq!(clocks, 0);
                        assert!(reasoning.get("experimental").is_none());
                        if url.ends_with("/backend-api/codex") {
                            assert_eq!(reasoning["effort"], "disabled");
                        } else {
                            assert_ne!(reasoning["effort"], "disabled");
                            assert_ne!(reasoning["effort"], "persistent");
                        }
                    }
                }
            }
        }
        for model in ["gpt-6.3-astra-preview", "gpt-6.2-astra", "gpt-6.3-sol"] {
            let req = NormalizedRequest::new(model, sample_messages())
                .with_reasoning_effort(Some("persistent".into()));
            let (body, _) = transport().build_wire(&req, false).unwrap();
            assert!(body["reasoning"].get("experimental").is_none());
            assert_ne!(body["reasoning"]["effort"], "disabled");
            assert_ne!(body["reasoning"]["effort"], "persistent");
        }
    }

    #[test]
    fn astra_persistent_preserves_only_current_turn_timing_on_the_public_route() {
        #[derive(Default)]
        struct Observer(std::sync::Mutex<Vec<Value>>);
        impl EventObserver for Observer {
            fn on_event(&self, _: &NormalizedEvent) {}
            fn on_response_metadata(&self, _: Option<&Value>, items: &[Value]) {
                *self.0.lock().unwrap() = items.to_vec();
            }
        }
        let model = "gpt-6.3-astra";
        let observer = Observer::default();
        let mut acc = CodexStreamAccumulator::new(HashMap::new());
        acc.enable_reasoning_capture();
        let deadline = json!({"type":"reasoning_deadline","id":"rd_1","deadline":1780000000,"reason":"task","ignored":"not on wire"});
        let clock =
            json!({"type":"clock_call","id":"ck_1","call_id":"call_1","status":"completed"});
        let output = json!({"type":"clock_call_output","id":"co_1","call_id":"call_1","output":"time","status":"completed"});
        let reminder =
            json!({"type":"current_time_reminder","id":"tr_1","current_time":1779999900});
        let frames = [
            json!({"type":"response.output_item.done","output_index":0,"item":deadline}),
            json!({"type":"response.completed","response":{"output":[deadline,clock,output,reminder]}}),
        ];
        let fixture: String = frames.iter().map(|v| format!("data: {v}\n\n")).collect();
        feed_all(&mut acc, &fixture);
        transport().publish_accumulated_metadata(&observer, model, &mut acc);
        let meta = observer.0.into_inner().unwrap();
        assert_eq!(meta.len(), 4);
        let mut req=NormalizedRequest::new(model,vec![
            json!({"role":"user","content":"task"}),
            json!({"role":"assistant","content":"","codex_reasoning_items":meta,
                "tool_calls":[{"id":"call_a","type":"function","function":{"name":"read","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"call_a","content":"ok"}),
        ]).with_reasoning_effort(Some("persistent".into()));
        let body = transport().build_wire(&req, false).unwrap().0;
        let ids: Vec<_> = body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|item| item["id"].as_str())
            .collect();
        assert_eq!(ids, ["rd_1", "ck_1", "co_1", "tr_1"]);
        assert!(!body.to_string().contains("not on wire"));
        let has_deadline = |client: CodexTransport, r: &NormalizedRequest| {
            client
                .build_wire(r, false)
                .unwrap()
                .0
                .to_string()
                .contains("rd_1")
        };
        assert!(!has_deadline(
            CodexTransport::new(CodexConfig::new("https://eu.api.openai.com/v1", None, None)),
            &req
        ));
        assert!(!has_deadline(
            transport(),
            &req.clone().with_reasoning_effort(Some("high".into()))
        ));
        req.messages
            .push(json!({"role":"user","content":"new task"}));
        assert!(!has_deadline(transport(), &req));
        // The same user-role boundary can be a steer during the root turn.
        // Only the working copy of fresh timing metadata carries this marker.
        for item in req.messages[1]["codex_reasoning_items"]
            .as_array_mut()
            .unwrap()
        {
            item["_current_turn"] = json!(true);
        }
        assert!(has_deadline(transport(), &req));
        assert!(
            !transport()
                .build_wire(&req, false)
                .unwrap()
                .0
                .to_string()
                .contains("_current_turn")
        );
    }

    #[test]
    fn direct_openai_reasoning_efforts_respect_model_generation() {
        for (model, requested, expected) in [
            ("gpt-6-luna", "none", Some("none")),
            ("gpt-6-luna", "minimal", Some("low")),
            ("gpt-6-luna", "ultra", Some("max")),
            ("gpt-6.2-sol", "none", None),
            ("gpt-6.2-sol", "minimal", Some("low")),
            ("gpt-6.2-sol", "max", Some("max")),
            ("gpt-5.4", "max", Some("xhigh")),
        ] {
            let req = NormalizedRequest::new(model, vec![json!({"role": "user", "content": "hi"})])
                .with_reasoning_effort(Some(requested.into()));
            let (body, _) = transport().build_wire(&req, false).unwrap();
            assert_eq!(
                body["reasoning"]["effort"].as_str(),
                expected,
                "{model} / {requested}"
            );
        }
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

        // The direct API receives no synthetic instructions; a Codex login
        // request with no system prompt still gets the default identity.
        let mut no_system = sample_messages();
        no_system.remove(0);
        let req2 = NormalizedRequest::new("gpt-5-codex", no_system);
        let (body2, _) = transport().build_wire(&req2, true).unwrap();
        assert!(body2.get("instructions").is_none());
        let codex = CodexTransport::new(CodexConfig::new(
            "https://chatgpt.com/backend-api/codex",
            None,
            None,
        ));
        assert_eq!(
            codex.build_wire(&req2, true).unwrap().0["instructions"],
            DEFAULT_AGENT_IDENTITY
        );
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
        let codex = CodexTransport::new(CodexConfig::new(
            "https://chatgpt.com/backend-api/codex",
            None,
            None,
        ));
        let (body, _) = codex.build_wire(&req, false).unwrap();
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
        let (rewritten, aliases) =
            alias_wire_tools(tools.clone(), "https://opencode.ai/zen/v1", false);
        assert_eq!(rewritten[0]["name"], "hermes_web_search");
        assert_eq!(
            aliases.get("hermes_web_search").map(String::as_str),
            Some("web_search")
        );
        assert_eq!(
            rewritten[1]["name"], "tool_search",
            "opencode does not reserve tool_search"
        );

        let (rewritten, aliases) = alias_wire_tools(tools, "https://api.openai.com/v1", false);
        assert_eq!(rewritten[0]["name"], "web_search");
        assert_eq!(rewritten[1]["name"], "hermes_tool_search");
        assert!(aliases.contains_key("hermes_tool_search"));
    }

    #[test]
    fn codex_native_web_search_only_replaces_the_client_function_when_pinned() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "web_search", "description": "Search", "parameters": {"type": "object", "properties": {}}}}),
            json!({"type": "function", "function": {"name": "file_read", "description": "Read", "parameters": {"type": "object", "properties": {}}}}),
        ];
        let req = NormalizedRequest::new("gpt-5-codex", sample_messages()).with_tools(tools);
        // Pinned on the official Codex backend: 1:1 swap, other tools
        // preserved, exactly one native built-in appended.
        let pinned = CodexTransport::new(
            CodexConfig::new(
                "https://chatgpt.com/backend-api/codex",
                None,
                Some("gpt-5-codex".into()),
            )
            .with_native_web_search(true),
        );
        let (body, aliases) = pinned.build_wire(&req, false).unwrap();
        let wire_tools = body["tools"].as_array().unwrap();
        assert_eq!(wire_tools.len(), 2, "{wire_tools:?}");
        assert_eq!(wire_tools[0]["name"], "file_read");
        assert_eq!(wire_tools[1], json!({"type": "web_search"}));
        assert!(!aliases.contains_key("hermes_web_search"));
        // Unpinned: the client function is untouched.
        let plain = CodexTransport::new(CodexConfig::new(
            "https://chatgpt.com/backend-api/codex",
            None,
            Some("gpt-5-codex".into()),
        ));
        let (body2, _) = plain.build_wire(&req, false).unwrap();
        let wire2 = body2["tools"].as_array().unwrap();
        assert_eq!(wire2.len(), 2);
        assert!(
            wire2
                .iter()
                .any(|t| t["name"] == "web_search" && t["type"] == "function")
        );
        // Pinned but not the Codex backend: no swap (upstream consults
        // the native probe only for the Codex backend).
        let other = CodexTransport::new(
            CodexConfig::new(
                "https://api.openai.com/v1",
                None,
                Some("gpt-5-codex".into()),
            )
            .with_native_web_search(true),
        );
        let (body3, _) = other.build_wire(&req, false).unwrap();
        assert!(
            body3["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == "web_search" && t["type"] == "function")
        );
        // Native output items ride the existing normalized handling:
        // answer text preserved, citations tolerated, no phantom call.
        let native_body = json!({"status": "completed", "output": [
            {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "cats"}},
            {"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Two cats.", "annotations": [{"type": "url_citation", "url": "https://a.test/1"}]}]}
        ]});
        let resp = parse_complete_body(&native_body, &HashMap::new()).unwrap();
        assert_eq!(resp.text, "Two cats.");
        assert!(resp.tool_calls.is_empty());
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
    fn stream_captures_usage_and_encrypted_reasoning_from_event_items() {
        #[derive(Default)]
        struct Observer(std::sync::Mutex<(Option<Value>, Vec<Value>)>);
        impl EventObserver for Observer {
            fn on_event(&self, _: &NormalizedEvent) {}
            fn on_response_metadata(&self, usage: Option<&Value>, items: &[Value]) {
                *self.0.lock().unwrap() = (usage.cloned(), items.to_vec());
            }
        }

        let mut accumulator = CodexStreamAccumulator::new(HashMap::new());
        accumulator.enable_reasoning_capture();
        let fixture = concat!(
            r#"data: {"type":"response.output_item.done","output_index":1,"item":{"type":"reasoning","id":"rs_1","encrypted_content":"opaque","summary":[]}}"#,
            "\n\n",
            r#"data: {"type":"response.completed","response":{"output":null,"usage":{"input_tokens":13,"output_tokens":4}}}"#,
            "\n\n",
        );
        let events = feed_all(&mut accumulator, fixture);
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish {
                reason: Some("stop".into())
            })
        );
        let observer = Observer::default();
        transport().publish_accumulated_metadata(&observer, "gpt-6-luna", &mut accumulator);
        let (usage, reasoning) = observer.0.into_inner().unwrap();
        assert_eq!(usage, Some(json!({"input_tokens": 13, "output_tokens": 4})));
        assert_eq!(
            reasoning,
            vec![json!({
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
                "encrypted_content": "opaque",
                "_issuer_kind": "api.openai.com",
                "_issuer_model": "gpt-6-luna",
                "_codex_output_index": 1,
            })]
        );
    }

    #[test]
    fn parse_response_publishes_tool_call_positions_in_output_order() {
        #[derive(Default)]
        struct Observer(std::sync::Mutex<(Option<Value>, Vec<Value>)>);
        impl EventObserver for Observer {
            fn on_event(&self, _: &NormalizedEvent) {}
            fn on_response_metadata(&self, usage: Option<&Value>, items: &[Value]) {
                *self.0.lock().unwrap() = (usage.cloned(), items.to_vec());
            }
        }

        let body = json!({"status": "completed", "output": [
            {"type": "reasoning", "id": "rs_a", "summary": [], "encrypted_content": "blob-a"},
            {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "echo", "arguments": "{}", "status": "completed"},
            {"type": "reasoning", "id": "rs_b", "summary": [], "encrypted_content": "blob-b"},
            {"type": "custom_tool_call", "id": "ct_b", "call_id": "call_b", "name": "echo", "input": "{}", "status": "completed"},
        ]});
        let observer = Observer::default();
        let response = transport()
            .parse_response("gpt-6-luna", &body, &HashMap::new(), Some(&observer))
            .unwrap();
        assert_eq!(response.tool_calls.len(), 2);
        let (_, items) = observer.0.into_inner().unwrap();
        assert!(
            items.contains(
                &json!({"type": "codex.tool_call_position", "call_id": "call_a", "_codex_output_index": 1})
            ),
            "{items:?}"
        );
        assert!(
            items.contains(
                &json!({"type": "codex.tool_call_position", "call_id": "call_b", "_codex_output_index": 3})
            ),
            "{items:?}"
        );
    }

    #[test]
    fn stream_publishes_completed_tool_call_positions() {
        #[derive(Default)]
        struct Observer(std::sync::Mutex<(Option<Value>, Vec<Value>)>);
        impl EventObserver for Observer {
            fn on_event(&self, _: &NormalizedEvent) {}
            fn on_response_metadata(&self, usage: Option<&Value>, items: &[Value]) {
                *self.0.lock().unwrap() = (usage.cloned(), items.to_vec());
            }
        }

        let mut accumulator = CodexStreamAccumulator::new(HashMap::new());
        accumulator.enable_reasoning_capture();
        let fixture = concat!(
            r#"data: {"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_a","encrypted_content":"blob-a","summary":[]}}"#,
            "\n\n",
            r#"data: {"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"echo","arguments":"","status":"in_progress"}}"#,
            "\n\n",
            r#"data: {"type":"response.function_call_arguments.delta","item_id":"fc_a","output_index":1,"delta":"{}"}"#,
            "\n\n",
            r#"data: {"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"echo","arguments":"{}","status":"completed"}}"#,
            "\n\n",
            r#"data: {"type":"response.output_item.done","output_index":2,"item":{"type":"reasoning","id":"rs_b","encrypted_content":"blob-b","summary":[]}}"#,
            "\n\n",
            r#"data: {"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"echo","arguments":"","status":"in_progress"}}"#,
            "\n\n",
            r#"data: {"type":"response.function_call_arguments.delta","item_id":"fc_b","output_index":3,"delta":"{}"}"#,
            "\n\n",
            r#"data: {"type":"response.output_item.done","output_index":3,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"echo","arguments":"{}","status":"completed"}}"#,
            "\n\n",
            r#"data: {"type":"response.completed","response":{"output":null,"usage":{"input_tokens":13,"output_tokens":4}}}"#,
            "\n\n",
        );
        let events = feed_all(&mut accumulator, fixture);
        assert_eq!(
            events.last(),
            Some(&NormalizedEvent::Finish {
                reason: Some("tool_calls".into())
            })
        );
        assert_eq!(
            accumulator.completed_tool_call_positions(),
            vec![("call_a".to_owned(), 1), ("call_b".to_owned(), 3)]
        );
        let observer = Observer::default();
        transport().publish_accumulated_metadata(&observer, "gpt-6-luna", &mut accumulator);
        let (_, items) = observer.0.into_inner().unwrap();
        assert!(
            items.contains(
                &json!({"type": "codex.tool_call_position", "call_id": "call_a", "_codex_output_index": 1})
            ),
            "{items:?}"
        );
        assert!(
            items.contains(
                &json!({"type": "codex.tool_call_position", "call_id": "call_b", "_codex_output_index": 3})
            ),
            "{items:?}"
        );
        assert_eq!(
            items
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            2,
            "{items:?}"
        );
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
