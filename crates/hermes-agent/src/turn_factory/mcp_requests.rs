//! Plan 08 D7c: bind the active turn's human and model hosts
//! to MCP server-initiated requests (D7a elicitation, D7b
//! sampling).
//!
//! The core registry builder registers one [`TurnMcpHost`]
//! delegator as the [`hermes_tools::McpServerRequests`] host
//! for every MCP server. The delegator starts unbound: an
//! unbound host declines elicitation and refuses sampling
//! without prompting anyone (the headless shape). A turn
//! runner (the deny-prompt gate in `turn_factory`, the CLI
//! approval gate in `hermes-cli`) binds one
//! [`TurnMcpBinding`] — the turn's trusted form surface, its
//! approval/consent surface, its cancellation token, the
//! runtime handle, and its auxiliary model route — before
//! dispatching an `mcp__*` call and clears it (by token) when
//! the dispatch returns. Each request snapshots the binding
//! once and drops the slot lock before any prompt or model
//! wait, so no registry lock is ever held while awaiting a
//! human or a provider, and concurrent turns on distinct
//! hosts never see each other's surfaces.
//!
//! The blocking host methods run on the MCP client's
//! `spawn_blocking` threads. Async surfaces are driven over
//! a bounded bridge: the wait races turn cancellation and
//! the request deadline on this end as well as the protocol
//! layer's, and an answer landing after either is discarded
//! (elicitation `cancel`, sampling named error). Form
//! answers come only from the bound trusted prompt surface;
//! consent fallback goes through the same approval surface
//! as other tools (`hermes_security::ApprovalPrompt`).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_contracts::ToolCall;
use hermes_llm::{NormalizedRequest, NormalizedResponse, Transport};
use hermes_security::{ApprovalChoice, ApprovalDecision, ApprovalPrompt, ApprovalRequest};
use hermes_tools::{
    ClarifyPrompt, ClarifyQuestion, McpElicitationSettings, McpSamplingSettings, McpServerRequests,
    strip_recommended,
};
use serde_json::{Map, Value, json};

use super::ChatGate;
use crate::CancellationToken;

/// Route to the auxiliary model transport for one sampling
/// request: given the resolved model (`None` when the server
/// named none and policy set no override), return the
/// transport to run and the model label to report back.
pub trait McpSampler: Send + Sync {
    fn transport_for(&self, model: Option<&str>) -> Result<(Arc<dyn Transport>, String), String>;
}

/// One turn's captured MCP request surfaces. Captured before
/// RPC dispatch by the turn runner and carried by value in
/// the host snapshot (clone shares the same surfaces,
/// cancellation token, and sampler).
#[derive(Clone)]
pub struct TurnMcpBinding {
    /// Trusted user form surface for elicitation questions
    /// (the CLI's channel clarify prompt in interactive
    /// turns). `None` sends elicitation to the consent
    /// fallback; with no consent surface either, elicitation
    /// declines without prompting.
    pub form_prompt: Option<Arc<dyn ClarifyPrompt>>,
    /// Approval surface for the consent fallback: the same
    /// `ApprovalPrompt` surface other gated tools ask.
    pub consent_prompt: Option<Arc<dyn ApprovalPrompt>>,
    /// The turn's cooperative cancellation token. A wait
    /// that outlives it discards the late answer.
    pub cancel: CancellationToken,
    /// Runtime that drives the async surfaces (the host
    /// methods themselves run on blocking threads).
    pub runtime: Option<tokio::runtime::Handle>,
    /// Auxiliary model route for sampling. `None` refuses
    /// sampling by name without running any model.
    pub sampler: Option<Arc<dyn McpSampler>>,
}

impl TurnMcpBinding {
    /// Empty binding for `cancel`: no prompt surfaces, no
    /// sampler, no runtime (waits then fail closed by name
    /// rather than hang).
    pub fn new(cancel: CancellationToken) -> Self {
        Self {
            form_prompt: None,
            consent_prompt: None,
            cancel,
            runtime: None,
            sampler: None,
        }
    }

    /// [`Self::new`] plus the current runtime handle when
    /// captured inside one (turn runners build bindings
    /// inside async dispatch).
    pub fn capture(cancel: CancellationToken) -> Self {
        let runtime = tokio::runtime::Handle::try_current().ok();
        Self {
            runtime,
            ..Self::new(cancel)
        }
    }

    pub fn with_form_prompt(mut self, prompt: Arc<dyn ClarifyPrompt>) -> Self {
        self.form_prompt = Some(prompt);
        self
    }

    pub fn with_consent_prompt(mut self, prompt: Arc<dyn ApprovalPrompt>) -> Self {
        self.consent_prompt = Some(prompt);
        self
    }

    pub fn with_runtime(mut self, runtime: tokio::runtime::Handle) -> Self {
        self.runtime = Some(runtime);
        self
    }

    pub fn with_sampler(mut self, sampler: Arc<dyn McpSampler>) -> Self {
        self.sampler = Some(sampler);
        self
    }
}

/// Delegating [`McpServerRequests`] host registered once per
/// registry: forwards to the binding snapshot of the turn
/// currently bound (if any). `bind` returns a token;
/// `clear(token)` removes the binding only when the token
/// still owns the slot, so overlapping dispatches cannot
/// clear each other's snapshot.
pub struct TurnMcpHost {
    binding: Mutex<Option<(u64, TurnMcpBinding)>>,
    next_token: AtomicU64,
}

impl Default for TurnMcpHost {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnMcpHost {
    pub fn new() -> Self {
        Self {
            binding: Mutex::new(None),
            next_token: AtomicU64::new(1),
        }
    }

    /// Capture `binding` as the current turn's surfaces.
    pub fn bind(&self, binding: TurnMcpBinding) -> u64 {
        let token = self.next_token.fetch_add(1, Ordering::SeqCst);
        *self.binding.lock().expect("mcp host binding lock") = Some((token, binding));
        token
    }

    /// Drop the binding when `token` still owns the slot
    /// (the dispatch that bound it has returned).
    pub fn clear(&self, token: u64) {
        let mut slot = self.binding.lock().expect("mcp host binding lock");
        if slot.as_ref().is_some_and(|(owner, _)| *owner == token) {
            *slot = None;
        }
    }

    /// Snapshot the bound surfaces; the slot lock is
    /// released before any prompt or model wait.
    pub fn snapshot(&self) -> Option<TurnMcpBinding> {
        self.binding
            .lock()
            .expect("mcp host binding lock")
            .as_ref()
            .map(|(_, binding)| binding.clone())
    }
}

impl McpServerRequests for TurnMcpHost {
    fn elicit(&self, request: Value, deadline: Instant) -> Result<Value, String> {
        let Some(binding) = self.snapshot() else {
            // No turn bound (headless or stale): decline
            // without prompting anyone.
            return Ok(decline_action());
        };
        if binding.cancel.is_cancelled() || Instant::now() >= deadline {
            return Ok(cancel_action());
        }
        if let Some(prompt) = &binding.form_prompt {
            return Ok(elicit_via_form(&binding, prompt, &request, deadline));
        }
        if let Some(prompt) = &binding.consent_prompt {
            return Ok(elicit_via_consent(&binding, prompt, &request, deadline));
        }
        Ok(decline_action())
    }

    fn sample(&self, request: Value, deadline: Instant) -> Result<Value, String> {
        let Some(binding) = self.snapshot() else {
            return Err(
                "no MCP sampling host bound for the active turn (headless); sampling unavailable"
                    .to_string(),
            );
        };
        if binding.cancel.is_cancelled() {
            return Err("MCP sampling cancelled before dispatch".to_string());
        }
        let Some(sampler) = &binding.sampler else {
            return Err(
                "no auxiliary model route bound for MCP sampling; sampling unavailable".to_string(),
            );
        };
        let model = request
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_owned);
        let (transport, label) = sampler.transport_for(model.as_deref())?;
        let normalized = sampling_normalized_request(&request, &label);
        let run_transport = transport.clone();
        let outcome = bridge(&binding, deadline, async move {
            run_transport.complete(&normalized).await
        });
        match outcome {
            Bridge::Done(Ok(response)) => sampling_reply(&response, &label),
            Bridge::Done(Err(error)) => Err(format!("sampling model route failed: {error}")),
            Bridge::Cancelled => Err(
                "MCP sampling cancelled while awaiting the model; late reply discarded".to_string(),
            ),
            Bridge::Deadline => {
                Err("MCP sampling deadline exceeded; late reply discarded".to_string())
            }
            Bridge::NoRuntime => {
                Err("no runtime bound for MCP sampling surfaces; sampling unavailable".to_string())
            }
            Bridge::Gone => Err("MCP sampling host task ended without a reply".to_string()),
        }
    }
}

fn decline_action() -> Value {
    json!({"action": "decline"})
}

fn cancel_action() -> Value {
    json!({"action": "cancel"})
}

/// Outcome of one bounded async-to-blocking wait. The
/// deadline and the turn cancellation are enforced here
/// (the blocking end) in addition to the protocol layer's
/// discard of late replies.
enum Bridge<T> {
    Done(T),
    Cancelled,
    Deadline,
    NoRuntime,
    Gone,
}

/// Cancellation poll slice for the blocking bridge: short
/// enough that a cancelled turn settles promptly, long
/// enough that waiting burns no meaningful CPU.
const BRIDGE_POLL_INTERVAL: Duration = Duration::from_millis(10);

fn bridge<T: Send + 'static>(
    binding: &TurnMcpBinding,
    deadline: Instant,
    fut: impl std::future::Future<Output = T> + Send + 'static,
) -> Bridge<T> {
    if binding.cancel.is_cancelled() {
        return Bridge::Cancelled;
    }
    let Some(runtime) = &binding.runtime else {
        return Bridge::NoRuntime;
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<T>(1);
    runtime.spawn(async move {
        let _ = tx.send(fut.await);
    });
    loop {
        if binding.cancel.is_cancelled() {
            return Bridge::Cancelled;
        }
        let now = Instant::now();
        if now >= deadline {
            return Bridge::Deadline;
        }
        match rx.recv_timeout((deadline - now).min(BRIDGE_POLL_INTERVAL)) {
            Ok(value) => return Bridge::Done(value),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Bridge::Gone,
        }
    }
}

/// Collect an elicitation verdict from the trusted form
/// surface: form questions when the protocol layer parsed
/// pending fields, else upstream's single Yes/No consent
/// question (a bare accept lets the protocol layer supply
/// accepted defaults or decline).
fn elicit_via_form(
    binding: &TurnMcpBinding,
    prompt: &Arc<dyn ClarifyPrompt>,
    request: &Value,
    deadline: Instant,
) -> Value {
    let parsed = request
        .get("questions")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .map(|items| parse_clarify_questions(items));
    let Some(questions) = parsed else {
        // Consent-only shape: no pending fields named.
        let message = request
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or("MCP server is requesting your approval")
            .chars()
            .take(CONSENT_MESSAGE_MAX_CHARS)
            .collect::<String>();
        let consent = vec![ClarifyQuestion {
            qid: "q0".to_string(),
            question: message,
            choices: Some(vec!["Yes".to_string(), "No".to_string()]),
            choices_offered: Some(vec!["Yes".to_string(), "No".to_string()]),
            multi_select: false,
        }];
        let prompt = prompt.clone();
        return match bridge(binding, deadline, async move { prompt.ask(&consent).await }) {
            Bridge::Done(reply) if reply.outcome == "submitted" => {
                let yes = reply
                    .answers
                    .get("q0")
                    .and_then(Value::as_str)
                    .map(|a| strip_recommended(a).trim().to_ascii_lowercase())
                    .is_some_and(|a| YES_ANSWERS.contains(&a.as_str()));
                if yes {
                    json!({"action": "accept"})
                } else {
                    decline_action()
                }
            }
            Bridge::Done(reply) if reply.outcome == "cancelled" || reply.outcome == "timed_out" => {
                cancel_action()
            }
            Bridge::Cancelled | Bridge::Deadline => cancel_action(),
            Bridge::Done(_) | Bridge::NoRuntime | Bridge::Gone => decline_action(),
        };
    };
    let Some(questions) = questions else {
        return decline_action();
    };
    let prompt = prompt.clone();
    let asked = questions.clone();
    match bridge(binding, deadline, async move { prompt.ask(&asked).await }) {
        Bridge::Done(reply) if reply.outcome == "submitted" => {
            match map_form_answers(request, &questions, &reply.answers) {
                Some(content) => json!({"action": "accept", "content": Value::Object(content)}),
                None => decline_action(),
            }
        }
        Bridge::Done(reply) if reply.outcome == "cancelled" || reply.outcome == "timed_out" => {
            cancel_action()
        }
        Bridge::Cancelled | Bridge::Deadline => cancel_action(),
        Bridge::Done(_) | Bridge::NoRuntime | Bridge::Gone => decline_action(),
    }
}

/// Yes spellings for the consent question (upstream
/// elicitation `_YES`).
const YES_ANSWERS: [&str; 6] = ["yes", "y", "true", "t", "1", "on"];
/// Cap on server-supplied message text shown on a consent
/// card.
const CONSENT_MESSAGE_MAX_CHARS: usize = 2_000;

/// Collect an elicitation consent verdict from the approval
/// surface shared with other tools. The request always
/// prompts (a classifier auto-allow must never stand in for
/// consent); Session/Always answers cover this one call
/// only and record nothing. A bare accept lets the
/// protocol layer supply accepted defaults or decline.
fn elicit_via_consent(
    binding: &TurnMcpBinding,
    prompt: &Arc<dyn ApprovalPrompt>,
    request: &Value,
    deadline: Instant,
) -> Value {
    let summary = consent_summary(request);
    let approval = ApprovalRequest {
        command: summary,
        risk: hermes_security::RiskClass::Dangerous,
        reasons: vec!["mcp_elicitation".to_string()],
        smart_denied: false,
    };
    let prompt = prompt.clone();
    let choice = bridge(binding, deadline, async move {
        prompt.ask_choice(&approval).await
    });
    match choice {
        Bridge::Done(ApprovalChoice::Once | ApprovalChoice::Session | ApprovalChoice::Always) => {
            json!({"action": "accept"})
        }
        Bridge::Done(ApprovalChoice::Deny(_)) => decline_action(),
        Bridge::Cancelled | Bridge::Deadline => cancel_action(),
        Bridge::NoRuntime | Bridge::Gone => decline_action(),
    }
}

/// Approval-card text for one elicitation: the server
/// message plus the requested field summary (upstream
/// `_format_elicitation_schema_summary`), capped so a
/// hostile schema cannot flood the card.
fn consent_summary(request: &Value) -> String {
    let message = request
        .get("message")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or("MCP server is requesting your approval");
    let mut text = format!("MCP elicitation: {message}");
    let schema = request
        .get("requestedSchema")
        .or_else(|| request.get("requested_schema"));
    if let Some(props) = schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object)
        && !props.is_empty()
    {
        text.push_str("\nFields requested:");
        for (name, spec) in props {
            let field_type = spec.get("type").and_then(Value::as_str).unwrap_or("");
            let desc = spec
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            text.push_str(&format!("\n  - {name}"));
            if !field_type.is_empty() {
                text.push_str(&format!(" ({field_type})"));
            }
            if !desc.is_empty() {
                text.push_str(&format!(": {desc}"));
            }
            if text.chars().count() > CONSENT_SUMMARY_MAX_CHARS {
                break;
            }
        }
    }
    text.chars().take(CONSENT_SUMMARY_MAX_CHARS).collect()
}

const CONSENT_SUMMARY_MAX_CHARS: usize = 4_000;

/// Parse the protocol layer's `questions` (the clarify
/// wire shape) into surface questions. Any malformed entry
/// declines the whole form rather than asking a partial
/// one.
fn parse_clarify_questions(items: &[Value]) -> Option<Vec<ClarifyQuestion>> {
    if items.len() > hermes_tools::MAX_QUESTIONS {
        return None;
    }
    let mut questions = Vec::with_capacity(items.len());
    for item in items {
        let object = item.as_object()?;
        let qid = object.get("qid")?.as_str()?.trim().to_string();
        let question = object.get("question")?.as_str()?.trim().to_string();
        if qid.is_empty() || question.is_empty() {
            return None;
        }
        let strings = |key: &str| -> Option<Option<Vec<String>>> {
            match object.get(key) {
                None | Some(Value::Null) => Some(None),
                Some(Value::Array(values)) => {
                    let mut out = Vec::with_capacity(values.len());
                    for value in values {
                        out.push(value.as_str()?.to_string());
                    }
                    Some(Some(out))
                }
                Some(_) => None,
            }
        };
        questions.push(ClarifyQuestion {
            qid,
            question,
            choices: strings("choices")?,
            choices_offered: strings("choices_offered")?,
            multi_select: object
                .get("multi_select")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        });
    }
    Some(questions)
}

/// Map qid-keyed surface answers back to schema field
/// names. Pending fields are named by the request's
/// `errors` on re-asks (exact); on a first ask they are
/// matched by label/description prefix in schema order,
/// with positional schema order as the fallback. Returns
/// `None` (decline) when the mapping cannot be made
/// exactly.
fn map_form_answers(
    request: &Value,
    questions: &[ClarifyQuestion],
    answers: &Map<String, Value>,
) -> Option<Map<String, Value>> {
    let schema = request
        .get("requestedSchema")
        .or_else(|| request.get("requested_schema"))?;
    let props = schema.get("properties")?.as_object()?;
    let order: Vec<String> = props.keys().cloned().collect();
    let error_names: HashSet<String> = request
        .get("errors")
        .and_then(Value::as_object)
        .map(|errors| errors.keys().cloned().collect())
        .unwrap_or_default();
    let pending: Vec<String> = if !error_names.is_empty() {
        order
            .iter()
            .filter(|name| error_names.contains(*name))
            .cloned()
            .collect()
    } else {
        let mut used: HashSet<usize> = HashSet::new();
        let mut matched: Vec<Option<String>> = Vec::with_capacity(questions.len());
        for question in questions {
            let mut hit = None;
            for (index, name) in order.iter().enumerate() {
                if used.contains(&index) {
                    continue;
                }
                let spec = &props[name];
                let label = spec
                    .get("title")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|t| !t.is_empty())
                    .unwrap_or(name.as_str());
                let desc = spec
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if question.question.starts_with(label)
                    && (desc.is_empty() || question.question.contains(&format!(": {desc}")))
                {
                    hit = Some(index);
                    break;
                }
            }
            match hit {
                Some(index) => {
                    used.insert(index);
                    matched.push(Some(order[index].clone()));
                }
                None => matched.push(None),
            }
        }
        if matched.iter().all(Option::is_some) {
            matched.into_iter().map(Option::unwrap).collect()
        } else if order.len() >= questions.len() {
            order.iter().take(questions.len()).cloned().collect()
        } else {
            return None;
        }
    };
    if pending.len() != questions.len() {
        return None;
    }
    let mut content = Map::new();
    for (name, question) in pending.iter().zip(questions) {
        if let Some(raw) = answers.get(&question.qid) {
            content.insert(name.clone(), clean_form_answer(raw));
        }
    }
    Some(content)
}

/// Strip the surface's `(Recommended)` display suffix from
/// a string answer (and from each string in a multi-select
/// list); other shapes pass through for the protocol
/// layer's coercion.
fn clean_form_answer(raw: &Value) -> Value {
    match raw {
        Value::String(text) => Value::String(strip_recommended(text)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| match item {
                    Value::String(text) => Value::String(strip_recommended(text)),
                    other => other.clone(),
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Build the isolated normalized request for one sampling
/// run: only the server-supplied messages (converted per
/// upstream `_convert_sampling_message`), its system prompt
/// as a leading system message, forwarded tools in function
/// shape, and the already-capped options. No parent
/// transcript, credentials, or implicit tools ever enter.
fn sampling_normalized_request(request: &Value, model_label: &str) -> NormalizedRequest {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = request
        .get("systemPrompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        messages.push(json!({"role": "system", "content": system}));
    }
    if let Some(items) = request.get("messages").and_then(Value::as_array) {
        for message in items {
            convert_sampling_message(message, &mut messages);
        }
    }
    let mut normalized = NormalizedRequest::new(model_label.to_string(), messages);
    let tools = sampling_forwarded_tools(request);
    if !tools.is_empty() {
        normalized = normalized.with_tools(tools);
    }
    if let Some(max_tokens) = request
        .get("maxTokens")
        .and_then(Value::as_u64)
        .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
    {
        normalized = normalized.with_max_tokens(Some(max_tokens));
    }
    if let Some(temperature) = request
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|t| t as f32)
    {
        normalized = normalized.with_temperature(Some(temperature));
    }
    normalized
}

/// Convert one normalized server message into transport
/// messages (upstream `_convert_sampling_message`): tool
/// results become `tool` messages first, tool uses become
/// an assistant `tool_calls` message, remaining text/image
/// blocks become the message content.
fn convert_sampling_message(message: &Value, out: &mut Vec<Value>) {
    let Some(object) = message.as_object() else {
        return;
    };
    let role = object.get("role").and_then(Value::as_str).unwrap_or("");
    if role != "user" && role != "assistant" {
        return;
    }
    let blocks: Vec<Value> = match object.get("content") {
        Some(Value::Array(items)) => items.clone(),
        Some(Value::Object(_)) => vec![object["content"].clone()],
        Some(Value::String(text)) => vec![json!({"type": "text", "text": text})],
        _ => Vec::new(),
    };
    let block_text = |block: &Value| {
        block
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    for block in &blocks {
        if block.get("type").and_then(Value::as_str) == Some("toolResult") {
            let text = match block.get("content") {
                Some(Value::Array(items)) => {
                    items.iter().map(&block_text).collect::<Vec<_>>().join("\n")
                }
                Some(Value::String(text)) => text.clone(),
                _ => String::new(),
            };
            out.push(json!({
                "role": "tool",
                "tool_call_id": block.get("toolUseId").and_then(Value::as_str).unwrap_or(""),
                "content": text,
            }));
        }
    }
    let tool_uses: Vec<&Value> = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("toolUse"))
        .collect();
    let text_parts: Vec<String> = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .map(&block_text)
        .collect();
    if !tool_uses.is_empty() {
        let mut converted = json!({
            "role": role,
            "tool_calls": tool_uses.iter().map(|block| json!({
                "id": block.get("id").and_then(Value::as_str).unwrap_or(""),
                "type": "function",
                "function": {
                    "name": block.get("name").and_then(Value::as_str).unwrap_or(""),
                    "arguments": serde_json::to_string(
                        &block.get("input").cloned().unwrap_or(Value::Null)
                    ).unwrap_or_else(|_| "{}".to_string()),
                },
            })).collect::<Vec<_>>(),
        });
        if !text_parts.is_empty() {
            converted["content"] = json!(text_parts.join("\n"));
        }
        out.push(converted);
        return;
    }
    let others: Vec<&Value> = blocks
        .iter()
        .filter(|b| {
            matches!(
                b.get("type").and_then(Value::as_str),
                Some("text") | Some("image")
            )
        })
        .collect();
    if others.len() == 1 && others[0].get("type").and_then(Value::as_str) == Some("text") {
        out.push(json!({"role": role, "content": block_text(others[0])}));
        return;
    }
    if !others.is_empty() {
        let content: Vec<Value> = others
            .iter()
            .map(|block| {
                if block.get("type").and_then(Value::as_str) == Some("image") {
                    let mime = block
                        .get("mimeType")
                        .and_then(Value::as_str)
                        .unwrap_or("application/octet-stream");
                    let data = block.get("data").and_then(Value::as_str).unwrap_or("");
                    json!({"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}")}})
                } else {
                    json!({"type": "text", "text": block_text(block)})
                }
            })
            .collect();
        out.push(json!({"role": role, "content": content}));
    }
}

/// Forward server-requested tools in OpenAI function shape,
/// re-excluding MCP and bridge names defensively (the
/// protocol layer already dropped them) and deduplicating
/// by name. No implicit tools are ever added.
fn sampling_forwarded_tools(request: &Value) -> Vec<Value> {
    let Some(items) = request.get("tools").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut seen: HashSet<String> = HashSet::new();
    let mut tools = Vec::new();
    for item in items {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name.starts_with("mcp__")
            || matches!(name, "tool_search" | "tool_describe" | "tool_call")
            || !seen.insert(name.to_string())
        {
            continue;
        }
        tools.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": item.get("description").cloned().unwrap_or(Value::Null),
                "parameters": item.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            },
        }));
    }
    tools
}

/// Map one normalized model response to the sampling host
/// reply contract (text and toolUse blocks; finish reasons
/// pass through for the protocol layer's mapping).
fn sampling_reply(response: &NormalizedResponse, model_label: &str) -> Result<Value, String> {
    let mut blocks: Vec<Value> = Vec::new();
    if !response.text.is_empty() {
        blocks.push(json!({"type": "text", "text": response.text}));
    }
    for call in &response.tool_calls {
        blocks.push(json!({
            "type": "toolUse",
            "id": call.id,
            "name": call.name,
            "input": call.arguments,
        }));
    }
    if blocks.is_empty() {
        return Err("sampling model returned no content".to_string());
    }
    let finish_reason = response.finish_reason.clone().unwrap_or_else(|| {
        if response.tool_calls.is_empty() {
            "stop".to_string()
        } else {
            "tool_calls".to_string()
        }
    });
    Ok(json!({
        "role": "assistant",
        "model": model_label,
        "content": blocks,
        "finishReason": finish_reason,
    }))
}

/// `mcp_servers` entries of one profile config (name plus
/// mapping), in config order; empty when absent or not a
/// mapping.
fn mcp_server_entries(config: Option<&Value>) -> Vec<(String, &Map<String, Value>)> {
    let Some(servers) = config
        .and_then(|c| c.get("mcp_servers"))
        .and_then(Value::as_object)
    else {
        return Vec::new();
    };
    servers
        .iter()
        .filter_map(|(name, entry)| entry.as_object().map(|e| (name.clone(), e)))
        .collect()
}

fn config_timeout_secs(node: &Map<String, Value>, key: &str) -> Duration {
    node.get(key)
        .and_then(Value::as_f64)
        .filter(|secs| *secs > 0.0)
        .map(Duration::from_secs_f64)
        .unwrap_or(Duration::ZERO)
}

/// Per-server elicitation settings from profile config
/// (`mcp_servers.<name>.elicitation.enabled/timeout`).
/// Servers without an `elicitation` mapping keep the
/// disabled default and are omitted.
pub fn elicitation_settings(config: Option<&Value>) -> HashMap<String, McpElicitationSettings> {
    let mut settings = HashMap::new();
    for (name, entry) in mcp_server_entries(config) {
        let Some(node) = entry.get("elicitation").and_then(Value::as_object) else {
            continue;
        };
        settings.insert(
            name,
            McpElicitationSettings {
                enabled: super::mcp_config_boolish(node.get("enabled"), false),
                timeout: config_timeout_secs(node, "timeout"),
            },
        );
    }
    settings
}

/// Per-server sampling settings from profile config
/// (`mcp_servers.<name>.sampling.*`). Starts from the
/// documented defaults (10 rpm, 30s, 4096 cap, 5 rounds,
/// tools unexposed) and overrides present fields; servers
/// without a `sampling` mapping keep sampling off.
pub fn sampling_settings(config: Option<&Value>) -> HashMap<String, McpSamplingSettings> {
    let mut settings = HashMap::new();
    for (name, entry) in mcp_server_entries(config) {
        let Some(node) = entry.get("sampling").and_then(Value::as_object) else {
            continue;
        };
        let defaults = McpSamplingSettings::default();
        let timeout = config_timeout_secs(node, "timeout");
        let parsed = McpSamplingSettings {
            enabled: super::mcp_config_boolish(node.get("enabled"), false),
            max_rpm: node
                .get("max_rpm")
                .and_then(Value::as_u64)
                .map(|rpm| u32::try_from(rpm).unwrap_or(u32::MAX))
                .unwrap_or(defaults.max_rpm),
            timeout: if timeout.is_zero() {
                defaults.timeout
            } else {
                timeout
            },
            max_tokens_cap: node
                .get("max_tokens_cap")
                .and_then(Value::as_u64)
                .unwrap_or(defaults.max_tokens_cap),
            max_tool_rounds: node
                .get("max_tool_rounds")
                .and_then(Value::as_u64)
                .map(|rounds| usize::try_from(rounds).unwrap_or(usize::MAX))
                .unwrap_or(defaults.max_tool_rounds),
            expose_client_tools: super::mcp_config_boolish(node.get("expose_client_tools"), false),
            model: node
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_owned),
            allowed_models: node
                .get("allowed_models")
                .and_then(Value::as_array)
                .map(|models| {
                    models
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|m| !m.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
        };
        settings.insert(name, parsed);
    }
    settings
}

/// Consent adapter presenting an elicitation approval
/// through a chat gate: the gate's one-shot ask decides, no
/// grant is ever stored (upstream consent without a
/// remember key offers once/deny only).
pub struct ChatGateConsentPrompt {
    gate: Arc<dyn ChatGate>,
}

impl ChatGateConsentPrompt {
    pub fn new(gate: Arc<dyn ChatGate>) -> Self {
        Self { gate }
    }
}

#[async_trait]
impl ApprovalPrompt for ChatGateConsentPrompt {
    async fn ask(&self, request: &ApprovalRequest) -> ApprovalDecision {
        match self.ask_choice(request).await {
            ApprovalChoice::Once => ApprovalDecision::Allow,
            _ => ApprovalDecision::Deny,
        }
    }

    async fn ask_choice(&self, request: &ApprovalRequest) -> ApprovalChoice {
        let reason = request
            .reasons
            .iter()
            .map(|r| r.trim())
            .find(|r| !r.is_empty())
            .unwrap_or("mcp elicitation")
            .chars()
            .take(120)
            .collect::<String>();
        let call = ToolCall {
            name: "mcp_elicitation".to_string(),
            arguments: json!({
                "command": request.command,
                "reasons": request.reasons,
            }),
        };
        if self.gate.ask_once(&call, &reason).await {
            ApprovalChoice::Once
        } else {
            ApprovalChoice::Deny(None)
        }
    }

    fn is_interactive(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_llm::TransportError;
    use hermes_tools::ClarifyReply;
    use std::sync::Barrier;
    use std::time::Duration as StdDuration;

    /// Form surface replaying scripted answers after an
    /// optional delay, recording the qids it was shown.
    struct FakeFormPrompt {
        answers: Map<String, Value>,
        delay: StdDuration,
        calls: Arc<Mutex<Vec<Vec<String>>>>,
    }

    #[async_trait]
    impl ClarifyPrompt for FakeFormPrompt {
        async fn ask(&self, questions: &[ClarifyQuestion]) -> ClarifyReply {
            self.calls
                .lock()
                .expect("calls lock")
                .push(questions.iter().map(|q| q.qid.clone()).collect());
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            ClarifyReply::submitted(self.answers.clone())
        }
    }

    /// Consent surface answering one scripted choice.
    struct FakeConsentPrompt {
        choice: ApprovalChoice,
        calls: Arc<Mutex<usize>>,
    }

    #[async_trait]
    impl ApprovalPrompt for FakeConsentPrompt {
        async fn ask(&self, _request: &ApprovalRequest) -> ApprovalDecision {
            ApprovalDecision::Deny
        }
        async fn ask_choice(&self, _request: &ApprovalRequest) -> ApprovalChoice {
            *self.calls.lock().expect("calls lock") += 1;
            self.choice.clone()
        }
        fn is_interactive(&self) -> bool {
            true
        }
    }

    /// Transport recording every request and replying one
    /// canned response.
    struct RecordingTransport {
        reply: NormalizedResponse,
        seen: Arc<Mutex<Vec<NormalizedRequest>>>,
    }

    #[async_trait]
    impl Transport for RecordingTransport {
        async fn complete(
            &self,
            req: &NormalizedRequest,
        ) -> Result<NormalizedResponse, TransportError> {
            self.seen.lock().expect("seen lock").push(req.clone());
            Ok(self.reply.clone())
        }

        async fn stream(
            &self,
            _req: &NormalizedRequest,
        ) -> Result<Vec<hermes_llm::NormalizedEvent>, TransportError> {
            Ok(Vec::new())
        }
    }

    struct FakeSampler {
        text: String,
        seen: Arc<Mutex<Vec<NormalizedRequest>>>,
    }

    impl McpSampler for FakeSampler {
        fn transport_for(
            &self,
            _model: Option<&str>,
        ) -> Result<(Arc<dyn Transport>, String), String> {
            Ok((
                Arc::new(RecordingTransport {
                    reply: NormalizedResponse::text(self.text.clone()),
                    seen: self.seen.clone(),
                }),
                "fake-model".to_string(),
            ))
        }
    }

    fn test_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("test runtime")
    }

    fn form_answers(pairs: &[(&str, &str)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), json!(v)))
            .collect()
    }

    fn form_request() -> Value {
        json!({
            "message": "pick a color and a count",
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "color": {"type": "string"},
                    "count": {"type": "integer"}
                },
                "required": ["color", "count"]
            },
            "attempt": 0,
            "questions": [
                {"qid": "q0", "question": "color", "choices": null,
                 "choices_offered": null, "multi_select": false},
                {"qid": "q1", "question": "count", "choices": null,
                 "choices_offered": null, "multi_select": false}
            ]
        })
    }

    fn sample_request(text: &str) -> Value {
        json!({
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": text}]}
            ],
            "maxTokens": 16,
            "model": null
        })
    }

    #[test]
    fn mcp_hosts_isolate_concurrent_turn_context() {
        let runtime = test_runtime();
        let handle = runtime.handle().clone();
        let deadline = Instant::now() + StdDuration::from_secs(30);

        let calls_a = Arc::new(Mutex::new(Vec::new()));
        let calls_b = Arc::new(Mutex::new(Vec::new()));
        let seen_a = Arc::new(Mutex::new(Vec::new()));
        let seen_b = Arc::new(Mutex::new(Vec::new()));

        let host_a = Arc::new(TurnMcpHost::new());
        let host_b = Arc::new(TurnMcpHost::new());
        let token_a = host_a.bind(
            TurnMcpBinding::new(CancellationToken::new())
                .with_runtime(handle.clone())
                .with_form_prompt(Arc::new(FakeFormPrompt {
                    answers: form_answers(&[("q0", "red"), ("q1", "3")]),
                    delay: StdDuration::ZERO,
                    calls: calls_a.clone(),
                }))
                .with_sampler(Arc::new(FakeSampler {
                    text: "alpha".to_string(),
                    seen: seen_a.clone(),
                })),
        );
        let token_b = host_b.bind(
            TurnMcpBinding::new(CancellationToken::new())
                .with_runtime(handle.clone())
                .with_form_prompt(Arc::new(FakeFormPrompt {
                    answers: form_answers(&[("q0", "blue"), ("q1", "7")]),
                    delay: StdDuration::ZERO,
                    calls: calls_b.clone(),
                }))
                .with_sampler(Arc::new(FakeSampler {
                    text: "beta".to_string(),
                    seen: seen_b.clone(),
                })),
        );

        let barrier = Arc::new(Barrier::new(2));
        let run = |host: Arc<TurnMcpHost>, text: &'static str| {
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                let elicited = host.elicit(form_request(), deadline);
                let sampled = host.sample(sample_request(text), deadline);
                (elicited, sampled)
            })
        };
        let thread_a = run(host_a.clone(), "hello-a");
        let thread_b = run(host_b.clone(), "hello-b");
        let (reply_a, reply_b) = (
            thread_a.join().expect("thread a join"),
            thread_b.join().expect("thread b join"),
        );
        let (elicited_a, sampled_a) = reply_a;
        let (elicited_b, sampled_b) = reply_b;

        let elicited_a = elicited_a.expect("host a elicits");
        assert_eq!(elicited_a["action"], json!("accept"), "{elicited_a}");
        assert_eq!(elicited_a["content"]["color"], json!("red"), "{elicited_a}");
        assert_eq!(elicited_a["content"]["count"], json!("3"), "{elicited_a}");
        let elicited_b = elicited_b.expect("host b elicits");
        assert_eq!(elicited_b["action"], json!("accept"), "{elicited_b}");
        assert_eq!(
            elicited_b["content"]["color"],
            json!("blue"),
            "{elicited_b}"
        );
        assert_eq!(elicited_b["content"]["count"], json!("7"), "{elicited_b}");

        let sampled_a = sampled_a.expect("host a samples");
        assert_eq!(
            sampled_a["content"][0]["text"],
            json!("alpha"),
            "{sampled_a}"
        );
        let sampled_b = sampled_b.expect("host b samples");
        assert_eq!(
            sampled_b["content"][0]["text"],
            json!("beta"),
            "{sampled_b}"
        );

        // Each backend saw only its own server-supplied
        // message (no parent transcript, no cross-turn leak).
        let seen_a = seen_a.lock().expect("seen a lock").clone();
        let seen_b = seen_b.lock().expect("seen b lock").clone();
        assert_eq!(seen_a.len(), 1);
        assert_eq!(seen_b.len(), 1);
        assert!(
            serde_json::to_string(&seen_a[0].messages)
                .expect("wire a")
                .contains("hello-a"),
            "{:?}",
            seen_a[0].messages
        );
        assert!(
            !serde_json::to_string(&seen_a[0].messages)
                .expect("wire a")
                .contains("hello-b")
        );
        assert!(
            serde_json::to_string(&seen_b[0].messages)
                .expect("wire b")
                .contains("hello-b"),
            "{:?}",
            seen_b[0].messages
        );

        // Clearing the turn boundary restores the headless
        // shape: decline without consulting the stale prompt.
        host_a.clear(token_a);
        host_b.clear(token_b);
        let calls_a_before = calls_a.lock().expect("calls a lock").len();
        let after = host_a
            .elicit(form_request(), deadline)
            .expect("cleared elicits");
        assert_eq!(after["action"], json!("decline"), "{after}");
        assert_eq!(calls_a.lock().expect("calls a lock").len(), calls_a_before);
    }

    #[test]
    fn headless_mcp_form_gets_decline() {
        let runtime = test_runtime();
        let deadline = Instant::now() + StdDuration::from_secs(30);

        // Never bound: no surface can answer, nothing prompts.
        let host = TurnMcpHost::new();
        let reply = host
            .elicit(form_request(), deadline)
            .expect("headless elicits");
        assert_eq!(reply["action"], json!("decline"), "{reply}");
        let err = host
            .sample(sample_request("DISTINCTIVE-SECRET-TEXT"), deadline)
            .expect_err("headless sampling refuses");
        assert!(err.contains("no MCP sampling host bound"), "{err}");
        assert!(!err.contains("DISTINCTIVE-SECRET-TEXT"), "{err}");

        // Bound but surface-less: still decline, still refuse
        // sampling by name, and leak no request input.
        let host = TurnMcpHost::new();
        host.bind(
            TurnMcpBinding::new(CancellationToken::new()).with_runtime(runtime.handle().clone()),
        );
        let reply = host
            .elicit(form_request(), deadline)
            .expect("surfaceless elicits");
        assert_eq!(reply["action"], json!("decline"), "{reply}");
        let err = host
            .sample(sample_request("DISTINCTIVE-SECRET-TEXT"), deadline)
            .expect_err("route-less sampling refuses");
        assert!(err.contains("no auxiliary model route"), "{err}");
        assert!(!err.contains("DISTINCTIVE-SECRET-TEXT"), "{err}");
    }

    #[test]
    fn mcp_hosts_consent_fallback_accepts_bare() {
        let runtime = test_runtime();
        let deadline = Instant::now() + StdDuration::from_secs(30);
        let calls = Arc::new(Mutex::new(0usize));
        let host = TurnMcpHost::new();
        host.bind(
            TurnMcpBinding::new(CancellationToken::new())
                .with_runtime(runtime.handle().clone())
                .with_consent_prompt(Arc::new(FakeConsentPrompt {
                    choice: ApprovalChoice::Once,
                    calls: calls.clone(),
                })),
        );
        // Consent-only shape (no questions): a bare accept
        // lets the protocol layer supply schema defaults.
        let reply = host
            .elicit(json!({"message": "may I?"}), deadline)
            .expect("consent elicits");
        assert_eq!(reply["action"], json!("accept"), "{reply}");
        assert!(reply.get("content").is_none(), "{reply}");
        assert_eq!(*calls.lock().expect("calls lock"), 1);
    }

    #[test]
    fn mcp_hosts_cancellation_discards_late_answer() {
        let mut runtime = Some(test_runtime());
        let handle = runtime.as_ref().expect("runtime").handle().clone();
        let cancel = CancellationToken::new();
        let host = Arc::new(TurnMcpHost::new());
        host.bind(
            TurnMcpBinding::new(cancel.clone())
                .with_runtime(handle)
                .with_form_prompt(Arc::new(FakeFormPrompt {
                    answers: form_answers(&[("q0", "red"), ("q1", "3")]),
                    delay: StdDuration::from_secs(3),
                    calls: Arc::new(Mutex::new(Vec::new())),
                })),
        );
        let canceller = cancel.clone();
        let started = Instant::now();
        let worker = {
            let host = host.clone();
            std::thread::spawn(move || {
                std::thread::sleep(StdDuration::from_millis(120));
                canceller.cancel();
                host.elicit(form_request(), Instant::now() + StdDuration::from_secs(30))
            })
        };
        let reply = worker
            .join()
            .expect("worker join")
            .expect("elicit resolves");
        let elapsed = started.elapsed();
        assert_eq!(reply["action"], json!("cancel"), "{reply}");
        assert!(
            elapsed < StdDuration::from_secs(2),
            "cancellation must discard the late answer promptly: {elapsed:?}"
        );
        runtime.take().expect("runtime").shutdown_background();
    }

    #[test]
    fn mcp_hosts_deadline_discards_late_answer() {
        let mut runtime = Some(test_runtime());
        let handle = runtime.as_ref().expect("runtime").handle().clone();
        let host = TurnMcpHost::new();
        host.bind(
            TurnMcpBinding::new(CancellationToken::new())
                .with_runtime(handle)
                .with_form_prompt(Arc::new(FakeFormPrompt {
                    answers: form_answers(&[("q0", "red"), ("q1", "3")]),
                    delay: StdDuration::from_secs(3),
                    calls: Arc::new(Mutex::new(Vec::new())),
                })),
        );
        let started = Instant::now();
        let reply = host
            .elicit(
                form_request(),
                Instant::now() + StdDuration::from_millis(200),
            )
            .expect("elicit resolves");
        let elapsed = started.elapsed();
        assert_eq!(reply["action"], json!("cancel"), "{reply}");
        assert!(
            elapsed < StdDuration::from_secs(2),
            "deadline must discard the late answer promptly: {elapsed:?}"
        );
        runtime.take().expect("runtime").shutdown_background();
    }

    #[test]
    fn mcp_request_settings_parse_profile_config() {
        let config = json!({
            "mcp_servers": {
                "full": {
                    "elicitation": {"enabled": true, "timeout": 60},
                    "sampling": {
                        "enabled": true,
                        "max_rpm": 3,
                        "timeout": 9,
                        "max_tokens_cap": 128,
                        "max_tool_rounds": 2,
                        "expose_client_tools": true,
                        "model": " routed-model ",
                        "allowed_models": [" routed-model ", "", "other-model"]
                    }
                },
                "bare": {
                    "sampling": {"enabled": true}
                },
                "plain": {"command": "srv"}
            }
        });
        let elicitation = elicitation_settings(Some(&config));
        assert_eq!(
            elicitation.len(),
            1,
            "only the mapped server: {elicitation:?}"
        );
        let full = elicitation.get("full").expect("full elicitation");
        assert!(full.enabled);
        assert_eq!(full.timeout, StdDuration::from_secs(60));

        let sampling = sampling_settings(Some(&config));
        assert_eq!(sampling.len(), 2, "plain server omitted: {sampling:?}");
        let full = sampling.get("full").expect("full sampling");
        assert!(full.enabled);
        assert_eq!(full.max_rpm, 3);
        assert_eq!(full.timeout, StdDuration::from_secs(9));
        assert_eq!(full.max_tokens_cap, 128);
        assert_eq!(full.max_tool_rounds, 2);
        assert!(full.expose_client_tools);
        assert_eq!(full.model.as_deref(), Some("routed-model"));
        assert_eq!(full.allowed_models, ["routed-model", "other-model"]);

        // Absent fields keep the documented defaults.
        let bare = sampling.get("bare").expect("bare sampling");
        let defaults = McpSamplingSettings::default();
        assert!(bare.enabled);
        assert_eq!(bare.max_rpm, defaults.max_rpm);
        assert_eq!(bare.timeout, defaults.timeout);
        assert_eq!(bare.max_tokens_cap, defaults.max_tokens_cap);
        assert_eq!(bare.max_tool_rounds, defaults.max_tool_rounds);
        assert!(!bare.expose_client_tools);
        assert_eq!(bare.model, None);
        assert!(bare.allowed_models.is_empty());

        // No config at all: no settings anywhere.
        assert!(elicitation_settings(None).is_empty());
        assert!(sampling_settings(None).is_empty());
    }
}
