//! Scenario battery: one pure-ish function per scenario, each
//! returning a [`ScenarioOutcome`] (the orchestrator stamps the
//! duration and wraps it in a [`ScenarioResult`]).
//!
//! - **postmortem**: diagnose canned incident records with
//!   deterministic keyword rules (modelled on the upstream
//!   `evals/postmortem` marker battery, minus subprocess probes).
//! - **compaction**: run a canned transcript through a
//!   [`CompressionSeam`]; the production seam drives the real
//!   `hermes-context` [`ContextCompressor`], tests may substitute
//!   a fake through the same trait.
//! - **wire-canary**: roundtrip canned provider payloads through
//!   the `hermes-llm` normalized types (no network, no transport).

use std::sync::Arc;

use hermes_context::{CompressorConfig, CompressorConfigError, ContextCompressor};
use hermes_contracts::MessageRecord;
use hermes_llm::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, normalize_finish_reason,
};

use crate::result::ScenarioStatus;

/// What one scenario decided, before timing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScenarioOutcome {
    /// Pass / fail / skip / error.
    pub status: ScenarioStatus,
    /// Human-readable detail for the result line.
    pub detail: String,
}

impl ScenarioOutcome {
    /// Passing outcome.
    pub fn pass(detail: impl Into<String>) -> Self {
        ScenarioOutcome {
            status: ScenarioStatus::Pass,
            detail: detail.into(),
        }
    }

    /// Failing outcome (checks ran, at least one failed).
    pub fn fail(detail: impl Into<String>) -> Self {
        ScenarioOutcome {
            status: ScenarioStatus::Fail,
            detail: detail.into(),
        }
    }

    /// Skipped outcome (scenario gated out).
    pub fn skip(detail: impl Into<String>) -> Self {
        ScenarioOutcome {
            status: ScenarioStatus::Skip,
            detail: detail.into(),
        }
    }

    /// Error outcome (scenario could not complete).
    pub fn error(detail: impl Into<String>) -> Self {
        ScenarioOutcome {
            status: ScenarioStatus::Error,
            detail: detail.into(),
        }
    }
}

/// A runnable battery scenario. Implementations must be safe to
/// call from multiple threads (the orchestrator's bounded-parallel
/// mode shares them) and must not panic on bad input — return
/// [`ScenarioOutcome::error`] instead. (The orchestrator also
/// catches panics defensively.)
pub trait Scenario: Send + Sync {
    /// Stable scenario name used as the `scenario` result field.
    fn name(&self) -> &str;
    /// Run the scenario once.
    fn run(&self) -> ScenarioOutcome;
}

/// Adapter turning a closure into a [`Scenario`], for ad-hoc and
/// test scenarios.
pub struct FnScenario<F> {
    name: String,
    f: F,
}

impl<F> FnScenario<F> {
    /// Wrap `f` under `name`.
    pub fn new(name: impl Into<String>, f: F) -> Self {
        FnScenario {
            name: name.into(),
            f,
        }
    }
}

impl<F: Fn() -> ScenarioOutcome + Send + Sync> Scenario for FnScenario<F> {
    fn name(&self) -> &str {
        &self.name
    }

    fn run(&self) -> ScenarioOutcome {
        (self.f)()
    }
}

// ── Postmortem ────────────────────────────────────────────────────

/// One canned incident fed to the postmortem scenario.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncidentRecord {
    /// Stable incident id.
    pub id: String,
    /// One-line operator symptom description.
    pub symptom: String,
    /// Raw error text captured from the incident.
    pub error_text: String,
    /// Category the diagnoser must produce for this record.
    pub expected_category: String,
}

/// Deterministic diagnosis of one incident.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnosis {
    /// Incident category (`"context_overflow"`, `"timeout"`, …).
    pub category: String,
    /// Severity (`"high"` / `"medium"` / `"low"`).
    pub severity: String,
    /// Keyword signals that matched, in rule order.
    pub signals: Vec<String>,
}

fn signals_in(haystack: &str, needles: &[&str]) -> Vec<String> {
    needles
        .iter()
        .filter(|n| haystack.contains(**n))
        .map(|n| (*n).to_string())
        .collect()
}

/// Diagnose one incident with ordered keyword rules (first matching
/// category wins; context/auth/rate-limit outrank generic words).
pub fn diagnose_incident(incident: &IncidentRecord) -> Diagnosis {
    let haystack = format!("{} {}", incident.symptom, incident.error_text).to_lowercase();
    let rules: [(&str, &str, &[&str]); 6] = [
        (
            "context_overflow",
            "medium",
            &[
                "maximum context",
                "context length",
                "context window",
                "too many tokens",
                "prompt is too long",
            ],
        ),
        (
            "rate_limit",
            "medium",
            &["rate limit", "rate_limit", "429", "too many requests"],
        ),
        (
            "provider_auth",
            "medium",
            &[
                "401",
                "unauthorized",
                "invalid api key",
                "authentication",
                "auth stampede",
                "credential",
            ],
        ),
        (
            "timeout",
            "medium",
            &["timeout", "timed out", "deadline exceeded", "hung", "hangs"],
        ),
        (
            "tool_error",
            "low",
            &[
                "unknown tool",
                "tool not found",
                "no such tool",
                "tool_error",
            ],
        ),
        (
            "crash",
            "high",
            &[
                "panic",
                "segfault",
                "crashed",
                "crash",
                "data loss",
                "corrupt",
            ],
        ),
    ];
    for (category, severity, needles) in rules {
        let signals = signals_in(&haystack, needles);
        if !signals.is_empty() {
            return Diagnosis {
                category: category.into(),
                severity: severity.into(),
                signals,
            };
        }
    }
    if haystack.contains("tool") && haystack.contains("failed") {
        return Diagnosis {
            category: "tool_error".into(),
            severity: "low".into(),
            signals: vec!["tool".into(), "failed".into()],
        };
    }
    Diagnosis {
        category: "unknown".into(),
        severity: "low".into(),
        signals: Vec::new(),
    }
}

/// The canned incident set for the default battery.
pub fn canned_incidents() -> Vec<IncidentRecord> {
    vec![
        IncidentRecord {
            id: "pm-context".into(),
            symptom: "run stalled and the summarizer call failed".into(),
            error_text: "prompt is too long: maximum context length exceeded".into(),
            expected_category: "context_overflow".into(),
        },
        IncidentRecord {
            id: "pm-auth".into(),
            symptom: "every worker cell failed at once".into(),
            error_text: "provider returned 401 unauthorized repeatedly".into(),
            expected_category: "provider_auth".into(),
        },
        IncidentRecord {
            id: "pm-timeout".into(),
            symptom: "delegate never returned".into(),
            error_text: "tool execution timeout after 120s: deadline exceeded".into(),
            expected_category: "timeout".into(),
        },
        IncidentRecord {
            id: "pm-rate".into(),
            symptom: "burst of retries then hard stop".into(),
            error_text: "HTTP 429 rate_limit: too many requests".into(),
            expected_category: "rate_limit".into(),
        },
        IncidentRecord {
            id: "pm-crash".into(),
            symptom: "worker process died mid-cell".into(),
            error_text: "worker panic: thread crashed with traceback".into(),
            expected_category: "crash".into(),
        },
    ]
}

/// Postmortem scenario over a fixed incident set.
pub struct PostmortemScenario {
    incidents: Vec<IncidentRecord>,
}

impl PostmortemScenario {
    /// Scenario over `incidents`.
    pub fn new(incidents: Vec<IncidentRecord>) -> Self {
        PostmortemScenario { incidents }
    }

    /// Scenario over [`canned_incidents`].
    pub fn canned() -> Self {
        PostmortemScenario::new(canned_incidents())
    }
}

impl Scenario for PostmortemScenario {
    fn name(&self) -> &str {
        "postmortem"
    }

    fn run(&self) -> ScenarioOutcome {
        if self.incidents.is_empty() {
            return ScenarioOutcome::error("no canned incidents configured");
        }
        let mut mismatches: Vec<String> = Vec::new();
        for incident in &self.incidents {
            let diagnosis = diagnose_incident(incident);
            if diagnosis.category != incident.expected_category {
                mismatches.push(format!(
                    "{}: expected {}, diagnosed {} (signals: {})",
                    incident.id,
                    incident.expected_category,
                    diagnosis.category,
                    diagnosis.signals.join(", ")
                ));
            }
        }
        if mismatches.is_empty() {
            ScenarioOutcome::pass(format!(
                "{}/{} incidents diagnosed as expected",
                self.incidents.len(),
                self.incidents.len()
            ))
        } else {
            ScenarioOutcome::fail(format!(
                "{}/{} incidents misdiagnosed: {}",
                mismatches.len(),
                self.incidents.len(),
                mismatches.join("; ")
            ))
        }
    }
}

// ── Compaction ────────────────────────────────────────────────────

/// Outcome of one seam compression pass.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressionOutcome {
    /// Compressed transcript.
    pub messages: Vec<MessageRecord>,
    /// Rough token estimate before the pass.
    pub tokens_before: usize,
    /// Rough token estimate after the pass.
    pub tokens_after: usize,
    /// Last compression layer that ran, as a name.
    pub layer: String,
    /// Tool-result rows pruned/deduped.
    pub pruned_tool_results: usize,
    /// Messages elided into the summary row.
    pub elided_messages: usize,
    /// Messages hard-truncated.
    pub truncated_messages: usize,
}

/// Seam between the compaction scenario and a compressor. The
/// production impl drives `hermes-context`; tests substitute fakes
/// through this trait instead of depending on compressor internals.
pub trait CompressionSeam: Send + Sync {
    /// Compress `messages` (forced; the scenario measures the
    /// ladder, not the trigger gate).
    fn compress(&self, messages: &[MessageRecord]) -> Result<CompressionOutcome, String>;
}

/// Production seam: a fresh `hermes-context` [`ContextCompressor`]
/// per call (stateless, deterministic for a given config).
pub struct HermesContextCompressor {
    config: CompressorConfig,
}

impl HermesContextCompressor {
    /// Seam with `config`.
    pub fn new(config: CompressorConfig) -> Result<Self, CompressorConfigError> {
        // Validate eagerly so misconfiguration surfaces at wiring
        // time, not mid-battery.
        let _ = ContextCompressor::new(config.clone())?;
        Ok(HermesContextCompressor { config })
    }

    /// Seam with defaults tuned for `context_length`.
    pub fn for_context_length(context_length: usize) -> Result<Self, CompressorConfigError> {
        HermesContextCompressor::new(CompressorConfig {
            context_length,
            ..CompressorConfig::default()
        })
    }
}

impl CompressionSeam for HermesContextCompressor {
    fn compress(&self, messages: &[MessageRecord]) -> Result<CompressionOutcome, String> {
        let mut compressor = ContextCompressor::new(self.config.clone())
            .map_err(|e| format!("invalid compressor config: {e}"))?;
        let (compressed, report) = compressor.compress(messages, None, true);
        Ok(CompressionOutcome {
            messages: compressed,
            tokens_before: report.tokens_before,
            tokens_after: report.tokens_after,
            layer: format!("{:?}", report.layer),
            pruned_tool_results: report.pruned_tool_results,
            elided_messages: report.elided_messages,
            truncated_messages: report.truncated_messages,
        })
    }
}

fn message(role: &str, content: impl Into<String>) -> MessageRecord {
    MessageRecord {
        role: role.into(),
        content: Some(content.into()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp: 0.0,
        message_uid: None,
    }
}

/// Canned transcript for the compaction scenario: a protected head
/// (system + first user turn), repetitive bulky tool results in
/// the middle, and a marked tail that must survive verbatim.
pub fn canned_transcript() -> Vec<MessageRecord> {
    let mut messages = vec![
        message(
            "system",
            "You are a helpful coding agent. HEAD-SYSTEM-MARKER",
        ),
        message("user", "HEAD-USER-MARKER: please trace the flaky test"),
        message("assistant", "I will inspect the test output."),
    ];
    let mut ts = 3.0f64;
    for i in 0..20 {
        let bulk = "tool output line with bulk payload ".repeat(45);
        let mut tool = message("tool", format!("{bulk}tool-result-{i}"));
        tool.tool_name = Some("shell".into());
        tool.tool_call_id = Some(format!("call-{i}"));
        tool.timestamp = ts;
        ts += 1.0;
        let mut assistant = message("assistant", format!("running step {i}"));
        assistant.tool_calls = Some(serde_json::json!([{
            "id": format!("call-{i}"),
            "type": "function",
            "function": {"name": "shell", "arguments": "{\"command\": \"true\"}"}
        }]));
        assistant.timestamp = ts;
        ts += 1.0;
        messages.push(assistant);
        messages.push(tool);
        let mut user = message("user", format!("follow-up question number {i}"));
        user.timestamp = ts;
        ts += 1.0;
        messages.push(user);
    }
    let mut tail_user = message("user", "TAIL-USER-MARKER: what was the final error?");
    tail_user.timestamp = ts;
    let mut tail_assistant = message(
        "assistant",
        "TAIL-ASSISTANT-MARKER: the final error was a timeout.",
    );
    tail_assistant.timestamp = ts + 1.0;
    messages.push(tail_user);
    messages.push(tail_assistant);
    messages
}

fn content_present(messages: &[MessageRecord], needle: &str) -> bool {
    messages
        .iter()
        .any(|m| m.content.as_deref().is_some_and(|c| c.contains(needle)))
}

/// Compaction scenario over a seam and a canned transcript.
pub struct CompactionScenario {
    seam: Arc<dyn CompressionSeam>,
    messages: Vec<MessageRecord>,
}

impl CompactionScenario {
    /// Scenario with an explicit seam and transcript.
    pub fn new(seam: Arc<dyn CompressionSeam>, messages: Vec<MessageRecord>) -> Self {
        CompactionScenario { seam, messages }
    }

    /// Scenario with the real `hermes-context` seam and
    /// [`canned_transcript`]. `Err` only on invalid config.
    pub fn canned() -> Result<Self, CompressorConfigError> {
        Ok(CompactionScenario::new(
            Arc::new(HermesContextCompressor::for_context_length(128_000)?),
            canned_transcript(),
        ))
    }
}

impl Scenario for CompactionScenario {
    fn name(&self) -> &str {
        "compaction"
    }

    fn run(&self) -> ScenarioOutcome {
        if self.messages.len() < 4 {
            return ScenarioOutcome::error("canned transcript too short to compress");
        }
        let outcome = match self.seam.compress(&self.messages) {
            Ok(outcome) => outcome,
            Err(reason) => return ScenarioOutcome::error(format!("compressor failed: {reason}")),
        };
        let head_content = self.messages[0].content.clone().unwrap_or_default();
        let tail_content = self
            .messages
            .last()
            .and_then(|m| m.content.clone())
            .unwrap_or_default();
        let mut failures: Vec<&str> = Vec::new();
        if outcome.tokens_after >= outcome.tokens_before {
            failures.push("tokens-did-not-shrink");
        }
        if !content_present(&outcome.messages, &head_content) {
            failures.push("head-not-preserved");
        }
        if !content_present(&outcome.messages, "HEAD-USER-MARKER") {
            failures.push("first-user-not-preserved");
        }
        if tail_content.is_empty() || !content_present(&outcome.messages, &tail_content) {
            failures.push("tail-not-preserved");
        }
        if outcome.pruned_tool_results == 0
            && outcome.elided_messages == 0
            && outcome.truncated_messages == 0
        {
            failures.push("no-layer-ran");
        }
        let detail = format!(
            "tokens {}->{} layer={} pruned={} elided={} truncated={} messages {}->{}",
            outcome.tokens_before,
            outcome.tokens_after,
            outcome.layer,
            outcome.pruned_tool_results,
            outcome.elided_messages,
            outcome.truncated_messages,
            self.messages.len(),
            outcome.messages.len()
        );
        if failures.is_empty() {
            ScenarioOutcome::pass(detail)
        } else {
            ScenarioOutcome::fail(format!("{detail}; failed checks: {}", failures.join(", ")))
        }
    }
}

// ── Wire canary ───────────────────────────────────────────────────

/// Canned OpenAI-chat-shaped provider payload for the canary.
pub const CANNED_PROVIDER_PAYLOAD: &str = r#"{
  "id": "chatcmpl-canary-1",
  "object": "chat.completion",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "canary ok",
      "tool_calls": [{
        "id": "call_canary_1",
        "type": "function",
        "function": {"name": "shell", "arguments": "{\"command\": \"echo canary\"}"}
      }]
    },
    "finish_reason": "tool_calls"
  }],
  "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
}"#;

/// Extract a [`NormalizedResponse`] from the canned payload the way
/// the OpenAI-chat transport does: text from
/// `choices[0].message.content`, tool-call arguments parsed from
/// their JSON string (raw-string fallback, mirroring
/// `hermes-llm`'s documented contract), finish reason normalized
/// via [`normalize_finish_reason`], usage kept verbatim.
pub fn normalize_canned_payload(payload: &str) -> Result<NormalizedResponse, String> {
    let value: serde_json::Value =
        serde_json::from_str(payload).map_err(|e| format!("unparseable payload: {e}"))?;
    let choice = value
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| "payload has no choices[0]".to_string())?;
    let message = choice
        .get("message")
        .ok_or_else(|| "choice has no message".to_string())?;
    let text = message
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut tool_calls = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(|c| c.as_array()) {
        for call in calls {
            let id = call
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let function = call.get("function").cloned().unwrap_or_default();
            let name = function
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let arguments = match function.get("arguments") {
                None | Some(serde_json::Value::Null) => serde_json::json!({}),
                Some(serde_json::Value::String(raw)) => serde_json::from_str(raw)
                    .unwrap_or_else(|_| serde_json::Value::String(raw.clone())),
                Some(other) => other.clone(),
            };
            tool_calls.push(ToolCallReq {
                id,
                name,
                arguments,
            });
        }
    }
    let finish_reason = choice
        .get("finish_reason")
        .and_then(|f| f.as_str())
        .map(normalize_finish_reason);
    Ok(NormalizedResponse {
        text,
        tool_calls,
        finish_reason,
        usage: value.get("usage").cloned(),
    })
}

/// Run every wire-canary check, returning failure labels (empty =
/// all passed). Pure: no network, no transport construction.
pub fn wire_canary_failures() -> Vec<String> {
    let mut failures: Vec<String> = Vec::new();

    // Request roundtrip through serde.
    let request = NormalizedRequest::new(
        "canary-model",
        vec![
            serde_json::json!({"role": "system", "content": "be brief"}),
            serde_json::json!({"role": "user", "content": "CANARY-PING"}),
        ],
    )
    .with_tools(vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "shell",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
        }
    })])
    .with_stream(true);
    let request_ok = serde_json::to_string(&request)
        .ok()
        .and_then(|json| serde_json::from_str::<NormalizedRequest>(&json).ok())
        .is_some_and(|roundtripped| roundtripped == request);
    if !request_ok {
        failures.push("request-roundtrip".into());
    }

    // Canned provider payload -> normalized response -> roundtrip.
    match normalize_canned_payload(CANNED_PROVIDER_PAYLOAD) {
        Ok(response) => {
            if response.text != "canary ok" {
                failures.push("response-text".into());
            }
            if response.finish_reason.as_deref() != Some("tool_calls") {
                failures.push("response-finish-reason".into());
            }
            let expected_call = ToolCallReq {
                id: "call_canary_1".into(),
                name: "shell".into(),
                arguments: serde_json::json!({"command": "echo canary"}),
            };
            if response.tool_calls != vec![expected_call] {
                failures.push("response-tool-call".into());
            }
            let roundtripped = serde_json::to_string(&response)
                .and_then(|json| serde_json::from_str::<NormalizedResponse>(&json));
            if roundtripped.as_ref().ok() != Some(&response) {
                failures.push("response-roundtrip".into());
            }
        }
        Err(_) => failures.push("payload-normalize".into()),
    }

    // Streaming event sequence roundtrip.
    let events = vec![
        NormalizedEvent::TextDelta("canary".into()),
        NormalizedEvent::ToolCallStarted {
            id: "call_canary_1".into(),
            name: "shell".into(),
        },
        NormalizedEvent::ToolCallArgsDelta {
            id: "call_canary_1".into(),
            fragment: "{\"command\":".into(),
        },
        NormalizedEvent::Finish {
            reason: Some("tool_calls".into()),
        },
    ];
    let roundtripped = serde_json::to_string(&events)
        .and_then(|json| serde_json::from_str::<Vec<NormalizedEvent>>(&json));
    if roundtripped.as_ref().ok() != Some(&events) {
        failures.push("events-roundtrip".into());
    }

    failures
}

/// Wire-canary scenario over the `hermes-llm` normalized types.
pub struct WireCanaryScenario;

impl Scenario for WireCanaryScenario {
    fn name(&self) -> &str {
        "wire-canary"
    }

    fn run(&self) -> ScenarioOutcome {
        let failures = wire_canary_failures();
        if failures.is_empty() {
            ScenarioOutcome::pass(
                "request/response/event roundtrips and canned payload normalization ok",
            )
        } else {
            ScenarioOutcome::fail(format!(
                "wire canary failed checks: {}",
                failures.join(", ")
            ))
        }
    }
}
