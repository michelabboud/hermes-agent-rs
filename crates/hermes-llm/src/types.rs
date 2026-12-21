//! Frozen normalized transport contract (Wave 1 coordinator freeze).
//!
//! Field-for-field the contract `hermes-agent` (W1-C) compiles against.
//! Do not rename or retype without coordinator + consumer recompiles;
//! extension goes through new variants/fields only with the same gate.

use serde::{Deserialize, Serialize};

/// One normalized chat request, provider-agnostic.
///
/// `messages` and `tools` stay as [`serde_json::Value`] so the contract
/// carries no provider wire decisions. Transports normalize tool-call
/// history before encoding it for their provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRequest {
    /// Model identifier. Empty means "use the transport's configured
    /// default model" (see `OpenAiChatTransport`); transports without a
    /// default reject an empty model.
    pub model: String,
    /// Chat messages in transcript order. Assistant tool calls may
    /// use the stored flat shape or the Chat Completions function shape.
    pub messages: Vec<serde_json::Value>,
    /// Tool definitions (OpenAI-shaped objects). Empty means no tools;
    /// the wire omits the key entirely, mirroring Python `_base_kwargs`
    /// (`if tools:`).
    pub tools: Vec<serde_json::Value>,
    /// Caller intent: streaming preferred. `Transport::stream` always
    /// streams regardless of this flag; `Transport::complete` always
    /// sends `stream: false`. The flag records the caller's original
    /// intent for logging/routing symmetry with the Python kwargs.
    pub stream: bool,
    /// Reasoning effort word (`minimal|low|medium|high|xhigh|max|ultra`),
    /// `Some("none")` for disabled, `None` for unset (field omitted on
    /// the wire). Canonicalized by callers; transports never error on
    /// an unknown/unsupported value — they omit or pass through.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Service tier (`priority|ultrafast`), `None` omits the field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Sampling temperature, `None` omits it on every wire (the
    /// provider default applies). Judge callers set `Some(0.0)` for
    /// a deterministic verdict (upstream `approval/smart.py`
    /// `call_llm(temperature=0)`); transports that cannot carry it
    /// (Anthropic/Codex wires) ignore it rather than error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Output-token cap for this request, `None` omits it (each
    /// transport falls back to its config/table default). Judge
    /// callers set a small cap (upstream `max_tokens=16` for the
    /// approval guardian); see each transport's precedence rules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

impl NormalizedRequest {
    /// Non-streaming request with no tools.
    pub fn new(model: impl Into<String>, messages: Vec<serde_json::Value>) -> Self {
        NormalizedRequest {
            model: model.into(),
            messages,
            tools: Vec::new(),
            stream: false,
            reasoning_effort: None,
            service_tier: None,
            temperature: None,
            max_tokens: None,
        }
    }

    /// Attach tool definitions.
    pub fn with_tools(mut self, tools: Vec<serde_json::Value>) -> Self {
        self.tools = tools;
        self
    }

    /// Mark streaming intent.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Set reasoning effort (`Some("none")` disables; `None` unsets).
    pub fn with_reasoning_effort(mut self, effort: Option<String>) -> Self {
        self.reasoning_effort = effort;
        self
    }

    /// Set service tier (`None` omits it on the wire).
    pub fn with_service_tier(mut self, tier: Option<String>) -> Self {
        self.service_tier = tier;
        self
    }

    /// Set sampling temperature (`None` omits it on the wire).
    pub fn with_temperature(mut self, temperature: Option<f32>) -> Self {
        self.temperature = temperature;
        self
    }

    /// Set the per-request output-token cap (`None` omits it; each
    /// transport then applies its own config/table default).
    pub fn with_max_tokens(mut self, max_tokens: Option<u32>) -> Self {
        self.max_tokens = max_tokens;
        self
    }
}

/// One normalized tool call requested by the model.
///
/// `arguments` is the parsed JSON value. Providers send arguments as a
/// JSON *string* (OpenAI wire); transports parse it, falling back to
/// [`serde_json::Value::String`] holding the raw text when it is not
/// valid JSON, so no provider bytes are lost at this layer. A missing
/// or null wire value becomes `{}` (Python `_normalize_tool_call`:
/// `"{}" if arguments is None`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallReq {
    /// Tool-call id. Streaming slots always provide a unique id. An id
    /// omitted from a complete response is assigned when history is replayed.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Parsed arguments (see type-level note on the string fallback).
    pub arguments: serde_json::Value,
}

/// One normalized non-streaming response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedResponse {
    /// Concatenated assistant text. Empty string when the provider sent
    /// no text content (e.g. a pure tool-call turn).
    pub text: String,
    /// Tool calls requested by the model, in provider order.
    pub tool_calls: Vec<ToolCallReq>,
    /// Normalized finish reason (`"stop"`, `"tool_calls"`, `"length"`,
    /// `"content_filter"`, …) after Python `normalize_finish_reason`
    /// folding, or `None` when the provider sent none. Callers apply
    /// their own default; the transport does not fabricate `"stop"`.
    pub finish_reason: Option<String>,
    /// Provider usage object verbatim, when sent.
    pub usage: Option<serde_json::Value>,
}

impl NormalizedResponse {
    /// Whether a non-streaming call returned a finished text answer.
    /// Some compatible endpoints omit the reason on complete bodies.
    pub fn has_complete_text_finish(&self) -> bool {
        matches!(self.finish_reason.as_deref(), None | Some("stop")) && self.tool_calls.is_empty()
    }

    /// Text-only response with `finish_reason = "stop"` (test helper).
    pub fn text(text: impl Into<String>) -> Self {
        NormalizedResponse {
            text: text.into(),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_owned()),
            usage: None,
        }
    }
}

/// One normalized streaming event, in wire order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NormalizedEvent {
    /// A non-empty assistant text fragment.
    TextDelta(String),
    /// A non-empty provider reasoning/thinking fragment. Never part
    /// of the assistant text. The agent keeps it for replay and UIs
    /// can render it as a separate, usually-collapsed row.
    ReasoningDelta(String),
    /// A tool call's name became known for the first time. Its id is
    /// nonblank, unique in the response, and stable across fragments.
    ToolCallStarted {
        /// Tool-call id as known when the name first appeared.
        id: String,
        /// Tool name (arrives complete; never a name fragment).
        name: String,
    },
    /// A non-empty tool-argument fragment for one call.
    ToolCallArgsDelta {
        /// Tool-call id as known for the slot receiving the fragment.
        id: String,
        /// Raw argument text fragment; concatenate per id to reassemble.
        fragment: String,
    },
    /// Terminal event, emitted exactly once per stream: when the
    /// `[DONE]` sentinel arrives or the byte stream ends, whichever
    /// comes first. `reason` is the normalized finish reason when any
    /// chunk carried one; `None` means the stream ended without one
    /// (Python treats that as a dropped stream, not a clean stop).
    Finish {
        /// Normalized finish reason, if the provider sent one.
        reason: Option<String>,
    },
}

/// Errors from a [`Transport`].
///
/// The API key never appears in any variant's payload: HTTP errors carry
/// the status and a truncated provider body, transport errors carry the
/// `reqwest` error text (the key travels in a header, never the URL).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum TransportError {
    /// The provider answered with an error: HTTP status or an
    /// error-shaped stream payload. Payload is a human-readable summary
    /// (status + truncated body), never credentials.
    #[error("provider error: {0}")]
    Provider(String),
    /// The request never produced a provider response (connect, TLS,
    /// mid-stream drop, empty fake queue, …).
    #[error("transport error: {0}")]
    Transport(String),
    /// The provider answered, but the answer does not match the wire
    /// contract (non-JSON body, missing `choices[0]`, script mismatch
    /// in `FakeTransport`, empty model with no configured default, …).
    #[error("invalid response: {0}")]
    InvalidResponse(String),
}

/// Result alias used across this crate.
pub type TransportResult<T> = Result<T, TransportError>;

/// Normalized LLM transport: one `complete` (non-streaming) and one
/// `stream` (collect-the-events streaming) entry point, plus
/// [`Transport::stream_observed`] for live per-event delivery.
///
/// The default `stream_observed` collects via `stream` and replays
/// the events to the observer in one burst (correct content, not
/// live). Transports that read the wire incrementally override it
/// so each event reaches the observer as it arrives.
#[async_trait::async_trait]
pub trait Transport: Send + Sync {
    /// Run one non-streaming request (`stream: false` on the wire).
    async fn complete(&self, req: &NormalizedRequest)
    -> Result<NormalizedResponse, TransportError>;

    /// Complete a request and report any response metadata to the caller.
    /// The default delegates to the usual non-streaming path.
    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        _observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete(req).await
    }

    /// Run one non-streaming request and also report the model name
    /// the provider put in its response envelope (`None` when the
    /// transport has no provider-reported name to surface). The
    /// default delegates to `complete` and reports nothing;
    /// transports that parse a JSON envelope override it. Live
    /// fallback probes use it to detect silent model substitution:
    /// a transport answering with a different model must not pass.
    async fn complete_with_reported_model(
        &self,
        req: &NormalizedRequest,
    ) -> Result<(NormalizedResponse, Option<String>), TransportError> {
        Ok((self.complete(req).await?, None))
    }

    /// Run one streaming request and collect every normalized event in
    /// order, ending with exactly one [`NormalizedEvent::Finish`].
    async fn stream(&self, req: &NormalizedRequest)
    -> Result<Vec<NormalizedEvent>, TransportError>;

    /// Run one streaming request, delivering each event to
    /// `observer` as it is produced (then collecting the same
    /// sequence `stream` would return). With `observer = None` this
    /// is exactly `stream`. The default implementation replays the
    /// collected events in a burst at the end; incremental wire
    /// readers override for true live delivery.
    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let events = self.stream(req).await?;
        if let Some(observe) = observer {
            for event in &events {
                observe.on_event(event);
            }
        }
        Ok(events)
    }
}

/// Live sink for normalized stream events (see
/// [`Transport::stream_observed`]). Implementations must be cheap
/// and non-blocking: they run inline on the streaming task.
pub trait EventObserver: Send + Sync {
    fn on_event(&self, event: &NormalizedEvent);

    /// Metadata from a successful request. Provider-tagged replay items
    /// stay separate from assistant text and are checked at the wire boundary.
    fn on_response_metadata(
        &self,
        _usage: Option<&serde_json::Value>,
        _reasoning_items: &[serde_json::Value],
    ) {
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_builder_defaults() {
        let req = NormalizedRequest::new("m", vec![serde_json::json!({"role": "user"})]);
        assert_eq!(req.model, "m");
        assert!(req.tools.is_empty());
        assert!(!req.stream);
        let req = req
            .with_tools(vec![serde_json::json!({"type": "function"})])
            .with_stream(true);
        assert_eq!(req.tools.len(), 1);
        assert!(req.stream);
    }

    #[test]
    fn temperature_and_max_tokens_omit_when_unset() {
        let req = NormalizedRequest::new("m", vec![serde_json::json!({"role": "user"})]);
        assert_eq!(req.temperature, None);
        assert_eq!(req.max_tokens, None);
        let wire = serde_json::to_value(&req).unwrap();
        assert!(wire.get("temperature").is_none(), "{wire}");
        assert!(wire.get("max_tokens").is_none(), "{wire}");
        // Old payloads without the fields still deserialize.
        let legacy: NormalizedRequest = serde_json::from_value(
            serde_json::json!({"model": "m", "messages": [], "tools": [], "stream": false}),
        )
        .unwrap();
        assert_eq!(legacy.temperature, None);
        assert_eq!(legacy.max_tokens, None);
    }

    #[test]
    fn temperature_and_max_tokens_round_trip_when_set() {
        let req = NormalizedRequest::new("m", vec![])
            .with_temperature(Some(0.0))
            .with_max_tokens(Some(16));
        let wire = serde_json::to_value(&req).unwrap();
        assert_eq!(wire["temperature"], serde_json::json!(0.0));
        assert_eq!(wire["max_tokens"], serde_json::json!(16));
        let back: NormalizedRequest = serde_json::from_value(wire).unwrap();
        assert_eq!(back.temperature, Some(0.0));
        assert_eq!(back.max_tokens, Some(16));
    }

    #[test]
    fn error_display_names() {
        assert_eq!(
            TransportError::Provider("HTTP 401".into()).to_string(),
            "provider error: HTTP 401"
        );
        assert_eq!(
            TransportError::Transport("boom".into()).to_string(),
            "transport error: boom"
        );
        assert_eq!(
            TransportError::InvalidResponse("no choices".into()).to_string(),
            "invalid response: no choices"
        );
    }
}
