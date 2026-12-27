//! Conversation turn loop (Wave 1 skeleton + Wave 2 recovery).
//!
//! Mirrors the one-turn flow of Python `agent/conversation_loop.py`
//! `run_conversation`:
//!
//! 1. **Persist before execute.** `ensure_session` + the user message
//!    `append_messages` batch land *before* the first model call; after a
//!    tool-calling response, the assistant tool-call row is appended before
//!    any tool dispatch, and tool results are appended before the next
//!    model call. `SessionPort::append_messages` returning `Ok` is the
//!    durability fence (see `hermes-contracts`).
//! 2. **Budget gate.** Each new iteration (first call, and each call after
//!    a tool round) consumes one [`IterationBudget`] unit and respects
//!    `max_iterations`; an armed one-shot grace call bypasses the gate
//!    exactly once. Recovery restarts (overflow compaction, length
//!    continuation, empty re-prompt, stop-gate hold) stay inside the
//!    current iteration and do not consume fresh budget. Exhaustion exits
//!    with `budget_exhausted`.
//! 3. **Model call + classifier.** Streaming is preferred; a stream failure
//!    falls back to `complete` within the same attempt (unless a
//!    [`PartialStreamTransport`] reports partial events — see `partial.rs`).
//!    Every failure is classified by [`crate::classify::classify`]:
//!    Overflow byte-scores a drop-middle compaction of the working
//!    transcript and restarts under [`TurnRetryState::compressed`] within
//!    `max_compression_attempts`; Retryable spends `max_retries` then fails
//!    `all_retries_exhausted_no_response`; Auth/Billing/ContentPolicy/
//!    NonRetryable fail fast with their own reasons (pool/fallback in W2-A2).
//! 4. **Length continuation.** `finish_reason == "length"` (and a stream
//!    that ended with text but no finish reason, fenced as a partial stub)
//!    keeps the fragment in the working transcript, appends the Python
//!    continuation prompt, and re-calls up to `max_length_continuations`;
//!    fragments join via [`crate::truncation::join_truncated_parts`] into a
//!    single persisted row. A length-cut tool call is never dispatched:
//!    the call restarts bounded, then the turn fails `truncated`.
//! 5. **Empty ladder.** Empty text with no tool calls re-prompts up to
//!    `max_empty_retries`, then fails `empty_response_exhausted`.
//! 6. **Stop gate.** Before a final text is accepted, the installed
//!    [`StopGate`](crate::gates::StopGate) may hold it: the candidate is
//!    persisted as an interim row and kept as the pending fallback, a
//!    nudge is appended (working transcript only), and the loop re-calls
//!    up to `max_stop_gate_holds` times, then accepts regardless.
//! 7. **Tools.** Tool calls dispatch through the `ToolRegistry` contract;
//!    a dispatch error becomes the tool result content instead of failing
//!    the turn. The loop then iterates for the next model call.
//! 8. **Interrupt.** The [`CancellationToken`] is checked at every
//!    iteration boundary and before every API attempt; cancellation exits
//!    with `interrupted`, preserving everything already persisted.
//! 9. **Steer.** With a [`SteerInbox`] installed
//!    ([`Agent::with_steer_inbox`]), queued steer text for the session
//!    is drained at iteration boundaries — persisted as user rows and
//!    injected at the next model call, never mid-tool-call — and a
//!    steer queued during the final answer takes one more iteration
//!    instead of being lost at turn end. No inbox installed = no drain.
//!
//! Deliberately not yet: summarising compression / credential pool /
//! provider fallback (W2-A2/D), system-prompt building (sibling
//! `hermes-context`). The working transcript is seeded from
//! `SessionPort::load_messages` so multi-turn history flows through the
//! store, and tool definitions come from `ToolRegistry::list`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageReasoning, MessageRecord, ReplayMessage,
    SessionId, SessionPort, ToolCall, ToolRegistry,
};
use hermes_llm::{NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport};
use tokio_util::sync::CancellationToken;

use crate::budget::IterationBudget;
use crate::classify::{FailoverClass, classify};
use crate::compact::{compact_transcript, made_progress, serialized_bytes};
use crate::error::AgentResult;
use crate::gates::{FnGate, GateDecision, StopGate};
use crate::partial::{PARTIAL_STREAM_STUB_ID, PartialStreamTransport};
use crate::result::{
    REASON_ALL_RETRIES_EXHAUSTED, REASON_AUTH_FAILED, REASON_BILLING_FAILED,
    REASON_BUDGET_EXHAUSTED, REASON_CONTENT_POLICY, REASON_CONTEXT_OVERFLOW, REASON_EMPTY_RESPONSE,
    REASON_NON_RETRYABLE, REASON_OUTER_LOOP_ERROR_BOUND, REASON_SESSION_PERSISTENCE_FAILED,
    REASON_STREAM_INTERRUPTED, REASON_TEXT_RESPONSE, REASON_TRUNCATED, TurnResult,
};
use crate::retry::TurnRetryState;
use crate::steer::SteerInbox;
use crate::truncation::{EMPTY_RESPONSE_NUDGE, continuation_prompt, join_truncated_parts};

/// Python `_MAX_OUTER_LOOP_ERRORS`: repeated hard errors cap the loop.
pub const DEFAULT_MAX_OUTER_ERRORS: usize = 8;

/// Python `agent.max_compression_attempts` default (turn_overflow cap).
pub const DEFAULT_MAX_COMPRESSION_ATTEMPTS: usize = 3;
/// Python text-continuation ceiling (`_continue_text`: up to 4 nudges).
pub const DEFAULT_MAX_LENGTH_CONTINUATIONS: usize = 4;
/// Wave 2 empty-ladder bound: re-prompts after the first empty response.
pub const DEFAULT_MAX_EMPTY_RETRIES: usize = 2;
/// Stop-gate holds per turn before the candidate is accepted regardless.
pub const DEFAULT_MAX_STOP_GATE_HOLDS: usize = 2;
/// Drop-middle compaction keeps this many leading working messages.
pub const DEFAULT_COMPACT_HEAD: usize = 2;
/// Drop-middle compaction keeps this many trailing working messages.
pub const DEFAULT_COMPACT_TAIL: usize = 4;

/// Configuration for one [`Agent`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Model identifier sent on every request.
    pub model: String,
    /// Hard cap on model iterations per turn (Python `agent.max_iterations`).
    pub max_iterations: usize,
    /// Total [`IterationBudget`] cap for this agent (Python budget `max_total`).
    pub budget_total: usize,
    /// Transport retries per iteration after the first try (default 3).
    pub max_retries: usize,
    /// Repeated hard-error cap within a turn (default 8).
    pub max_outer_errors: usize,
    /// Prefer `Transport::stream`, falling back to `complete` on failure.
    pub stream: bool,
    /// Session source stamped by `ensure_session` (Python `sessions.source`).
    pub source: String,
    /// Byte-scored compaction attempts per turn before `context_overflow`.
    pub max_compression_attempts: usize,
    /// Length-continuation restarts per turn before the truncated ceiling.
    pub max_length_continuations: usize,
    /// Empty-response re-prompts per turn before failure (default 2).
    pub max_empty_retries: usize,
    /// Stop-gate holds per turn before a held candidate is accepted.
    pub max_stop_gate_holds: usize,
    /// Leading working messages kept by overflow compaction.
    pub compact_head: usize,
    /// Trailing working messages kept by overflow compaction.
    pub compact_tail: usize,
    /// Reasoning effort for every request (`None` = unset, omitted;
    /// `Some("none")` = disabled).
    pub reasoning_effort: Option<String>,
    /// Service tier for every request (`None` = omitted on the wire).
    pub service_tier: Option<String>,
    /// Deferred-tool bridge settings (Python `tools.tool_search`):
    /// with deferral eligible tools, `run_conversation_with_images`
    /// advertises the bridge schemas instead and routes
    /// `tool_search`/`tool_describe`/`tool_call` through the agent.
    pub tool_search: hermes_tools::ToolSearchConfig,
    /// Whether the live model transport accepts native image content
    /// blocks inside `role: "tool"` messages (trusted `computer_use`
    /// capture envelopes). Defaults to `false` (fail-closed text summary)
    /// unless the turn builder confirms support for the active route.
    pub supports_tool_result_images: bool,
}

impl AgentConfig {
    /// Unlimited iterations/budget, stream-preferred, Python-default retries.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            max_iterations: usize::MAX,
            budget_total: usize::MAX,
            max_retries: crate::retry::DEFAULT_MAX_RETRIES,
            max_outer_errors: DEFAULT_MAX_OUTER_ERRORS,
            stream: true,
            source: "cli".to_owned(),
            max_compression_attempts: DEFAULT_MAX_COMPRESSION_ATTEMPTS,
            max_length_continuations: DEFAULT_MAX_LENGTH_CONTINUATIONS,
            max_empty_retries: DEFAULT_MAX_EMPTY_RETRIES,
            max_stop_gate_holds: DEFAULT_MAX_STOP_GATE_HOLDS,
            compact_head: DEFAULT_COMPACT_HEAD,
            compact_tail: DEFAULT_COMPACT_TAIL,
            reasoning_effort: None,
            service_tier: None,
            tool_search: hermes_tools::ToolSearchConfig::from_raw(None),
            supports_tool_result_images: false,
        }
    }
}

/// Live turn observer: receives text fragments, tool-call starts
/// and argument fragments, and tool results as the turn produces
/// them (UI streaming rows). Observation is additive only — it
/// never affects the turn outcome. Fragment text comes from the
/// transport's `stream_observed` when the transport reads the wire
/// incrementally, otherwise it replays in a burst when the model
/// call completes; tool results are always emitted at dispatch.
pub trait TurnObserver: Send + Sync {
    /// One assistant text fragment (may arrive per-token).
    fn on_text_delta(&self, fragment: &str);
    /// One provider reasoning fragment (UI-only; default: ignore).
    fn on_reasoning_delta(&self, _fragment: &str) {}
    /// A tool call's name became known.
    fn on_tool_call_start(&self, name: &str);
    /// One raw argument fragment for the named call.
    fn on_tool_call_args(&self, name: &str, fragment: &str);
    /// One finished tool execution (`preview` is short, single-run).
    fn on_tool_result(&self, name: &str, is_error: bool, preview: &str);
    /// One finished tool execution carrying the full result text and
    /// the call's parsed arguments. Default: delegates to
    /// [`Self::on_tool_result`] with the short preview, so existing
    /// implementors compile and behave unchanged; observers that
    /// render rich tool output (ACP) override this method. The agent
    /// loop always calls this companion at dispatch; `preview` is
    /// the same short single-line preview `on_tool_result` receives.
    fn on_tool_result_full(
        &self,
        name: &str,
        is_error: bool,
        preview: &str,
        _full_result: &str,
        _arguments: &serde_json::Value,
    ) {
        self.on_tool_result(name, is_error, preview);
    }
    /// The next `count` steer messages taken from the turn's
    /// [`SteerInbox`], in push order, are durably saved. Called once per
    /// saved batch, only after the append succeeded and never for a failed
    /// one, so a caller that counts knows exactly which of its steers were
    /// consumed. Called from the turn loop: it must not block or do I/O.
    fn on_steer_saved(&self, _count: usize) {}
}

/// Transport-side adapter: forwards live stream events to the
/// turn observer, tracking call ids to names for arg fragments.
struct ObserverAdapter {
    observer: Option<Arc<dyn TurnObserver>>,
    names: std::sync::Mutex<HashMap<String, String>>,
    metadata: std::sync::Mutex<ResponseMetadata>,
    stream_text: std::sync::Mutex<String>,
    filter: std::sync::Mutex<PrefixFilter>,
}

/// Visible-text dedup for unconfirmed-tool retries: a retry
/// re-streams the prior attempt's visible prefix, so the exact
/// common leading scalars are suppressed and new text emits from
/// the first mismatch. Byte cursor over the prior prefix (always
/// advanced by whole scalars); `fresh` records what this attempt
/// actually emitted so the turn loop can extend the prefix.
struct PrefixFilter {
    prefix: String,
    cursor: usize,
    fresh: String,
    done: bool,
}

impl PrefixFilter {
    fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_owned(),
            cursor: 0,
            fresh: String::new(),
            done: false,
        }
    }

    /// Visible part of `delta` (possibly empty); the emitted text
    /// accumulates into `fresh`. Comparison is per Unicode scalar;
    /// suppression stops at the first mismatch or when the prefix
    /// is exhausted, and everything after passes through.
    fn filter_text(&mut self, delta: &str) -> String {
        if self.done {
            self.fresh.push_str(delta);
            return delta.to_owned();
        }
        let mut visible = String::new();
        let mut chars = delta.chars();
        for scalar in chars.by_ref() {
            let expected = self.prefix[self.cursor..].chars().next();
            if expected == Some(scalar) {
                self.cursor += scalar.len_utf8();
            } else {
                // Mismatch (or prefix exhausted): this scalar and
                // everything after it is fresh.
                self.done = true;
                visible.push(scalar);
                break;
            }
        }
        if self.done {
            visible.extend(chars);
        }
        self.fresh.push_str(&visible);
        visible
    }
}

#[derive(Default)]
struct ResponseMetadata {
    usage: Option<serde_json::Value>,
    replay_items: Vec<serde_json::Value>,
}

impl ObserverAdapter {
    fn with_prefix(observer: Option<Arc<dyn TurnObserver>>, visible_prefix: &str) -> Self {
        Self {
            observer,
            names: std::sync::Mutex::new(HashMap::new()),
            metadata: std::sync::Mutex::new(ResponseMetadata::default()),
            stream_text: std::sync::Mutex::new(String::new()),
            filter: std::sync::Mutex::new(PrefixFilter::new(visible_prefix)),
        }
    }

    /// Text this attempt actually emitted (after prefix suppression).
    fn fresh_text(&self) -> String {
        self.filter
            .lock()
            .expect("prefix filter lock")
            .fresh
            .clone()
    }

    /// One text fragment through the attempt's prefix filter.
    fn filter_text(&self, delta: &str) -> String {
        self.filter
            .lock()
            .expect("prefix filter lock")
            .filter_text(delta)
    }

    /// Replay collected events to the observer in order (burst
    /// paths: partial transport, the non-streaming `complete` call
    /// and its stream fallback). Text rides the prefix filter;
    /// start/args events pass through untouched.
    fn replay_events(&self, events: &[NormalizedEvent]) {
        let Some(observer) = &self.observer else {
            return;
        };
        for event in events {
            match event {
                NormalizedEvent::TextDelta(text) => {
                    let visible = self.filter_text(text);
                    if !visible.is_empty() {
                        observer.on_text_delta(&visible);
                    }
                }
                other => forward_event(observer.as_ref(), &self.names, other),
            }
        }
    }

    /// Replay a completed response to the observer (burst path):
    /// text through the prefix filter, tool calls verbatim.
    fn emit_response(&self, response: &NormalizedResponse) {
        let Some(observer) = &self.observer else {
            return;
        };
        if !response.text.is_empty() {
            let visible = self.filter_text(&response.text);
            if !visible.is_empty() {
                observer.on_text_delta(&visible);
            }
        }
        for call in &response.tool_calls {
            observer.on_tool_call_start(&call.name);
            observer.on_tool_call_args(&call.name, &call.arguments.to_string());
        }
    }

    fn outcome(self, mut model: ModelResponse, was_stream: bool) -> ModelOutcome {
        use serde_json::{Value, json};

        let metadata = self.metadata.into_inner().expect("response metadata lock");
        if model.response.usage.is_none() {
            model.response.usage = metadata.usage;
        }
        let mut details = Vec::new();
        let mut encrypted = Vec::new();
        let mut tool_call_positions: HashMap<String, i64> = HashMap::new();
        for item in metadata.replay_items {
            match item["type"].as_str() {
                Some(
                    "reasoning"
                    | "reasoning_deadline"
                    | "clock_call"
                    | "clock_call_output"
                    | "current_time_reminder",
                ) => encrypted.push(item),
                Some("codex.tool_call_position") => {
                    let call_id = item["call_id"].as_str().unwrap_or_default();
                    if !call_id.trim().is_empty()
                        && let Some(index) =
                            item["_codex_output_index"].as_i64().filter(|i| *i >= 0)
                    {
                        tool_call_positions.insert(call_id.to_owned(), index);
                    }
                }
                Some("anthropic.native_assistant") => details.push(item),
                Some("chat_completions.native_assistant") => {
                    model.reasoning.reasoning_content = item["reasoning_content"]
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| model.reasoning.reasoning.take());
                    if let Some(reasoning) = item["reasoning"].as_str() {
                        model.reasoning.reasoning = Some(reasoning.to_owned());
                    }
                    if item["reasoning_details"]
                        .as_array()
                        .is_some_and(|a| !a.is_empty())
                    {
                        details.push(json!({
                            "type": item["type"],
                            "_issuer_kind": item["_issuer_kind"],
                            "_issuer_model": item["_issuer_model"],
                            "details": item["reasoning_details"],
                        }));
                    }
                }
                _ => {}
            }
        }
        model.reasoning.reasoning_details = (!details.is_empty()).then_some(Value::Array(details));
        model.reasoning.codex_reasoning_items =
            (!encrypted.is_empty()).then_some(Value::Array(encrypted));
        model.tool_call_positions = tool_call_positions;
        let fresh_text = self.filter.into_inner().expect("prefix filter lock").fresh;
        ModelOutcome::Ok {
            model: Box::new(model),
            was_stream,
            fresh_text,
        }
    }
}

impl hermes_llm::EventObserver for ObserverAdapter {
    fn on_event(&self, event: &NormalizedEvent) {
        if let NormalizedEvent::TextDelta(text) = event {
            // Raw text still accumulates for transport error
            // classification; only the forwarded copy is filtered.
            self.stream_text
                .lock()
                .expect("stream text lock")
                .push_str(text);
            let visible = self.filter_text(text);
            if visible.is_empty() {
                return;
            }
            if let Some(observer) = &self.observer {
                observer.on_text_delta(&visible);
            }
            return;
        }
        if let Some(observer) = &self.observer {
            forward_event(observer.as_ref(), &self.names, event);
        }
    }

    fn on_response_metadata(
        &self,
        usage: Option<&serde_json::Value>,
        reasoning: &[serde_json::Value],
    ) {
        *self.metadata.lock().expect("response metadata lock") = ResponseMetadata {
            usage: usage.cloned(),
            replay_items: reasoning.to_vec(),
        };
    }
}

/// Forward one normalized event to an observer, tracking call ids
/// to names for argument fragments.
fn forward_event(
    observer: &dyn TurnObserver,
    names: &std::sync::Mutex<std::collections::HashMap<String, String>>,
    event: &NormalizedEvent,
) {
    match event {
        NormalizedEvent::TextDelta(text) => observer.on_text_delta(text),
        NormalizedEvent::ReasoningDelta(fragment) => observer.on_reasoning_delta(fragment),
        NormalizedEvent::ToolCallStarted { id, name } => {
            names
                .lock()
                .expect("tool names lock")
                .insert(id.clone(), name.clone());
            observer.on_tool_call_start(name);
        }
        NormalizedEvent::ToolCallArgsDelta { id, fragment } => {
            let name = names
                .lock()
                .expect("tool names lock")
                .get(id)
                .cloned()
                .unwrap_or_default();
            observer.on_tool_call_args(&name, fragment);
        }
        NormalizedEvent::Finish { .. } => {}
    }
}

/// Short single-line preview for observer tool results.
fn preview_text(text: &str) -> String {
    text.chars().take(160).collect()
}

/// Hosted connector grant installed for one turn (plan 08 C4):
/// the profile's gateway, its per-call scope recheck, the
/// data-use policy predicate, and the concrete scoped registry
/// admitted remote tools register into mid-turn. Absent means no
/// connector HTTP ever happens.
struct ConnectorGrant {
    gateway: Arc<hermes_tools::ConnectorGateway>,
    scope: Arc<dyn Fn() -> bool + Send + Sync>,
    policy: ConnectorDataUsePolicyFn,
    registry: Arc<hermes_tools::HermesToolRegistry>,
}

/// Provider data-use assertion for connector results (the same
/// shape as `hermes_tools`' bridge policy): `true` for a
/// requirement list means the provider guarantees every entry.
pub(crate) type ConnectorDataUsePolicyFn = Arc<dyn Fn(&[String]) -> bool + Send + Sync>;

/// Conversation agent: one turn loop over frozen transport/session/tool ports.
pub struct Agent {
    transport: Arc<dyn Transport>,
    session: Arc<dyn SessionPort>,
    usage_store: Option<Arc<hermes_store::StoreHolder>>,
    tools: Arc<dyn ToolRegistry>,
    budget: IterationBudget,
    cancel: CancellationToken,
    config: AgentConfig,
    stop_gate: Option<Arc<dyn StopGate>>,
    partial_transport: Option<Arc<dyn PartialStreamTransport>>,
    observer: Option<Arc<dyn TurnObserver>>,
    steer_inbox: Option<Arc<SteerInbox>>,
    connectors: Option<ConnectorGrant>,
}

impl Agent {
    /// Agent with a fresh cancellation token and a budget from `config`.
    pub fn new(
        transport: Arc<dyn Transport>,
        session: Arc<dyn SessionPort>,
        tools: Arc<dyn ToolRegistry>,
        config: AgentConfig,
    ) -> Self {
        let budget = IterationBudget::new(config.budget_total);
        Self {
            transport,
            session,
            usage_store: None,
            tools,
            budget,
            cancel: CancellationToken::new(),
            config,
            stop_gate: None,
            partial_transport: None,
            observer: None,
            steer_inbox: None,
            connectors: None,
        }
    }

    /// Persist usage to the store that owns this turn's session row.
    pub fn with_usage_store(mut self, store: Arc<hermes_store::StoreHolder>) -> Self {
        self.usage_store = Some(store);
        self
    }

    /// Builder: replace the cancellation token (e.g. one shared with a
    /// transport/session wrapper that fires it mid-turn).
    pub fn with_cancel_token(mut self, token: CancellationToken) -> Self {
        self.cancel = token;
        self
    }

    /// Builder: install a stop gate consulted before final-text acceptance
    /// (default: no gate, everything passes).
    pub fn with_stop_gate(mut self, gate: Arc<dyn StopGate>) -> Self {
        self.stop_gate = Some(gate);
        self
    }

    /// Builder: install a trait-free consult function as the stop gate.
    pub fn with_stop_gate_fn(
        mut self,
        consult: fn(&str, &[serde_json::Value]) -> GateDecision,
    ) -> Self {
        self.stop_gate = Some(Arc::new(FnGate(consult)));
        self
    }

    /// Builder: stream through a partial-aware transport so a wedged stream
    /// preserves its partial text (see `partial.rs`). The plain `transport`
    /// still serves `complete` calls and the non-streaming path.
    pub fn with_partial_transport(mut self, transport: Arc<dyn PartialStreamTransport>) -> Self {
        self.partial_transport = Some(transport);
        self
    }

    /// Builder: install a live turn observer (streaming text/tool
    /// rows for UIs). Purely additive; see [`TurnObserver`].
    pub fn with_observer(mut self, observer: Arc<dyn TurnObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Builder: install the steer inbox this turn drains between
    /// iterations (default: none — today's behavior, no drain).
    /// Queued steers for this session are persisted as user rows and
    /// injected at the next model-call boundary, never mid-tool-call;
    /// see [`SteerInbox`]. Pair with
    /// [`crate::register_child`] so a control surface can push into
    /// the same inbox while the child runs.
    pub fn with_steer_inbox(mut self, inbox: Arc<SteerInbox>) -> Self {
        self.steer_inbox = Some(inbox);
        self
    }

    /// Builder: install this turn's hosted connector grant
    /// (default: none — `tool_search`/`tool_describe` stay
    /// local-only and no connector HTTP happens). `registry` is
    /// the concrete scoped registry behind `self.tools`: tools
    /// admitted by search/describe register there, so the next
    /// iteration's assembly picks them up behind the bridge and
    /// nested calls still dispatch through the same `self.tools`
    /// policy wrapper. `policy` asserts data-use requirements a
    /// connector result may carry into the transcript.
    pub fn with_connectors(
        mut self,
        gateway: Arc<hermes_tools::ConnectorGateway>,
        scope: Arc<dyn Fn() -> bool + Send + Sync>,
        policy: ConnectorDataUsePolicyFn,
        registry: Arc<hermes_tools::HermesToolRegistry>,
    ) -> Self {
        self.connectors = Some(ConnectorGrant {
            gateway,
            scope,
            policy,
            registry,
        });
        self
    }

    /// The installed steer inbox, if any.
    pub fn steer_inbox(&self) -> Option<&Arc<SteerInbox>> {
        self.steer_inbox.as_ref()
    }

    /// Drain pending steers for `session_id`: persist each as a user
    /// row (the durability fence), report the saved count to the
    /// observer and append each to the working transcript. Returns the
    /// delivered texts (empty when no inbox is installed or nothing is
    /// pending). A persistence failure returns the error before anything
    /// is appended to `messages` or reported, so the caller folds it into
    /// a failed turn like every other mid-turn append. Texts that were
    /// certainly not saved go back into the inbox first; after an error
    /// that leaves this open they do not, so nobody can mistake them for
    /// unread.
    async fn drain_steer_into(
        &self,
        session_id: &SessionId,
        messages: &mut Vec<serde_json::Value>,
    ) -> Result<Vec<String>, hermes_contracts::ContractsError> {
        let Some(inbox) = &self.steer_inbox else {
            return Ok(Vec::new());
        };
        let pending = inbox.drain(session_id.as_str());
        if pending.is_empty() {
            return Ok(pending);
        }
        let records: Vec<MessageRecord> = pending.iter().map(|t| user_record(t)).collect();
        let saved = self
            .session
            .append_messages(AppendMessagesRequest {
                session_id: session_id.clone(),
                messages: records,
            })
            .await;
        if let Err(err) = saved {
            if append_not_committed(&err) {
                for text in &pending {
                    if let Err(refused) = inbox.push(session_id.as_str(), text) {
                        eprintln!("warning: an unsaved steer could not be kept: {refused}");
                    }
                }
            }
            return Err(err);
        }
        if let Some(observer) = &self.observer {
            observer.on_steer_saved(pending.len());
        }
        for text in &pending {
            messages.push(user_json(text));
        }
        Ok(pending)
    }

    /// Clone of this agent's cancellation token.
    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    /// Owner-scope fingerprint bound into an API-scoped session id
    /// (`api-owner:<fingerprint16>:<raw>`; see
    /// `hermes_gateway::api_server::scoped_store_session_id`). The
    /// fingerprint is a hash prefix of the caller principal scope,
    /// never credential material. Non-API session ids carry no
    /// owner scope and load exactly as before.
    fn scoped_owner_fingerprint(session_id: &SessionId) -> Option<&str> {
        let rest = session_id.as_str().strip_prefix("api-owner:")?;
        let (fingerprint, remainder) = rest.split_once(':')?;
        if fingerprint.is_empty() || remainder.is_empty() {
            return None;
        }
        Some(fingerprint)
    }

    /// Cancel any in-flight turn at its next boundary check.
    pub fn interrupt(&self) {
        self.cancel.cancel();
    }

    /// The iteration budget gating this agent's turns.
    pub fn iteration_budget(&self) -> &IterationBudget {
        &self.budget
    }

    /// Arm the one-shot grace call (next over-budget iteration may run).
    pub fn arm_grace_call(&self) {
        self.budget.arm_grace();
    }

    /// Run one conversation turn for `user_message` in `session_id`.
    ///
    /// Returns [`Err`](crate::AgentError) only when pre-model persistence
    /// (`ensure_session` / initial append) fails; every other outcome —
    /// completion, budget exhaustion, interrupt, classifier failure,
    /// mid-turn persistence failure — is a typed [`TurnResult`].
    pub async fn run_conversation(
        &self,
        session_id: &SessionId,
        user_message: &str,
    ) -> AgentResult<TurnResult> {
        self.run_conversation_with_images(session_id, user_message, &[])
            .await
    }

    /// Like [`Self::run_conversation`] with transient native image
    /// parts on the sending turn. The persisted user row keeps
    /// caption text plus `@image:<path>` refs (the store contract is
    /// text-only); unreadable/oversize images are skipped on the
    /// wire with a stderr warning, refs still persisted.
    pub async fn run_conversation_with_images(
        &self,
        session_id: &SessionId,
        user_message: &str,
        images: &[std::path::PathBuf],
    ) -> AgentResult<TurnResult> {
        let mut usage = hermes_providers::CanonicalUsage::default();
        let mut result = self
            .run_turn(session_id, user_message, images, &mut usage)
            .await?;
        result.usage = usage;
        Ok(result)
    }

    async fn run_turn(
        &self,
        session_id: &SessionId,
        user_message: &str,
        images: &[std::path::PathBuf],
        usage: &mut hermes_providers::CanonicalUsage,
    ) -> AgentResult<TurnResult> {
        let persisted_text = persisted_user_text(user_message, images);
        // Persist-before-execute fence: session row + user message are
        // durable before the first model call below.
        // Owner binding (Hexe #5 H2): a principal-scoped API
        // session stamps its owner fingerprint as the session_key
        // on first ensure (the store keeps the first non-null
        // value), so the persisted row records which principal
        // scope owns this transcript. The transcript load below
        // reads only this scoped session_id's rows — a caller
        // whose principal scope differs resolves to a different
        // scoped id and never loads this history.
        let owner_session_key = Self::scoped_owner_fingerprint(session_id)
            .map(|fingerprint| format!("api-owner:{fingerprint}"));
        self.session
            .ensure_session(EnsureSessionRequest {
                session_id: session_id.clone(),
                source: self.config.source.clone(),
                parent_session_id: None,
                model: Some(self.config.model.clone()),
                user_id: None,
                session_key: owner_session_key,
            })
            .await?;
        self.session
            .append_messages(AppendMessagesRequest {
                session_id: session_id.clone(),
                messages: vec![user_record(&persisted_text)],
            })
            .await?;

        // Build context from the durable transcript (includes the user row
        // just appended). A load failure falls back to the just-appended
        // user message only — Wave 1 skeleton; system-prompt/context
        // building belongs to hermes-context.
        let mut messages: Vec<serde_json::Value> =
            match self.session.load_messages_with_reasoning(session_id).await {
                Ok(records) if !records.is_empty() => records
                    .iter()
                    .map(|row| replay_to_json(row, false))
                    .collect(),
                _ => vec![user_json(&persisted_text)],
            };
        if !images.is_empty()
            && let Some(last) = messages.last_mut()
        {
            let (parts, skipped) = build_image_content_parts(user_message, images);
            for path in &skipped {
                eprintln!(
                    "warning: attached image skipped (unreadable or too large): {}",
                    path.display()
                );
            }
            last["content"] = parts;
        }

        // Steers and continuation nudges add user-role rows inside the turn.
        // Keep the root identity stable across those rows and model retries.
        let root_turn = format!(
            "{}:{}",
            messages.len(),
            hermes_cron::delegate::sha256_hex(persisted_text.as_bytes())
        );
        let mut api_calls = 0usize;
        let mut outer_errors = 0usize;
        let mut last_assistant_text: Option<String> = None;
        // Wave 2 recovery counters (turn-scoped).
        let mut compression_attempts = 0usize;
        let mut length_continuations = 0usize;
        let mut empty_retries = 0usize;
        let mut stop_gate_holds = 0usize;
        let mut fragments: Vec<(String, bool)> = Vec::new();
        let mut pending_candidate: Option<String> = None;
        // Turn-local `tool_call_id -> text_summary` map for live
        // `computer_use` capture messages so compaction restores the
        // exact summary when evicting image blocks.
        let mut capture_summaries: HashMap<String, String> = HashMap::new();
        // Visible text already shown by unconfirmed-tool attempts:
        // a retry re-streams it, so the next attempt suppresses
        // the exact common prefix. Extended only on that retry;
        // reset when the turn leaves the retry chain.
        let mut visible_prefix = String::new();
        // Budget is consumed for the first call and after each tool round;
        // recovery restarts inside an iteration do not re-consume.
        let mut need_iteration = true;

        loop {
            // Iteration-boundary interrupt check.
            if self.cancel.is_cancelled() {
                return Ok(TurnResult::interrupted(
                    last_assistant_text.clone(),
                    api_calls,
                    messages.len(),
                ));
            }
            if need_iteration {
                if !self.consume_iteration(api_calls) {
                    return Ok(TurnResult {
                        final_response: pending_candidate
                            .clone()
                            .or_else(|| last_assistant_text.clone()),
                        api_calls,
                        usage: Default::default(),
                        completed: false,
                        failed: false,
                        interrupted: false,
                        turn_exit_reason: REASON_BUDGET_EXHAUSTED.to_owned(),
                        messages_len: messages.len(),
                    });
                }
                need_iteration = false;
            }

            // Steer drain at the iteration boundary: queued steer
            // text lands as user rows after the previous tool batch
            // (persisted before this model call), never mid-tool-call.
            // Recovery restarts (empty/length/stop-gate continues)
            // pass here too — still between model calls.
            if let Err(err) = self.drain_steer_into(session_id, &mut messages).await {
                outer_errors += 1;
                return Ok(self.persistence_failure(
                    &err,
                    outer_errors,
                    last_assistant_text.clone(),
                    api_calls,
                    messages.len(),
                ));
            }

            // Re-assemble the advertised tools and the deferred
            // catalogue on every iteration — the next tool round —
            // from the active scoped registry. Transports consume
            // OpenAI-shaped tool definitions (`{type: "function",
            // function: {name, description, parameters}}`) — the
            // same shape as `HermesToolRegistry::definitions` —
            // not raw spec structs. The scoped registry is the
            // only source of callable tools: wrapper filters in
            // `list()` apply before deferral assembly (so
            // cross-scope names stay denied), nested bridge calls
            // dispatch back through the same `self.tools` (see
            // `dispatch_tool_call`), and a live MCP catalogue
            // refresh that landed during the previous tool round
            // is picked up here.
            let scoped_definitions: Vec<serde_json::Value> = self
                .tools
                .list()
                .iter()
                .map(|spec| {
                    serde_json::json!({
                        "type": "function",
                        "function": {
                            "name": spec.name,
                            "description": spec.description,
                            "parameters": spec.parameters,
                        },
                    })
                })
                .collect();
            // Connections are granted for assembly when this
            // turn carries a connector grant and the scoped
            // registry offers `manage_connections` (upstream
            // `connections_in_scope`); the grant scope itself is
            // rechecked per leg call, never here.
            let connectors_granted = self.connectors.is_some()
                && scoped_definitions.iter().any(|definition| {
                    definition
                        .get("function")
                        .and_then(|function| function.get("name"))
                        .and_then(serde_json::Value::as_str)
                        == Some("manage_connections")
                });
            let (tools_for_api, deferred_catalog, bridge_active) =
                hermes_tools::HermesToolRegistry::assemble_turn_catalog(
                    &scoped_definitions,
                    &self.config.tool_search,
                    None,
                    connectors_granted,
                );

            // One API call with its classifier-driven retry loop. `api_calls`
            // counts every attempt (Python: 1 original + retries).
            let mut retry = TurnRetryState::new(self.config.max_retries);
            let (model, was_stream, fresh_text) = loop {
                // API-boundary interrupt check.
                if self.cancel.is_cancelled() {
                    return Ok(TurnResult::interrupted(
                        last_assistant_text.clone(),
                        api_calls,
                        messages.len(),
                    ));
                }
                api_calls += 1;
                let req = NormalizedRequest {
                    model: self.config.model.clone(),
                    messages: messages.clone(),
                    tools: tools_for_api.clone(),
                    stream: self.config.stream,
                    reasoning_effort: self.config.reasoning_effort.clone(),
                    service_tier: self.config.service_tier.clone(),
                    temperature: None,
                    max_tokens: None,
                };
                let request = self.call_model(&req, &visible_prefix);
                let outcome = if let Some(store) = self.usage_store.clone() {
                    let session = session_id.as_str().to_owned();
                    let root = root_turn.clone();
                    hermes_llm::with_codex_turn_ledger(
                        move |input, tools, active| {
                            crate::persistent_turn::apply(
                                &store, &session, input, tools, active, &root,
                            )
                        },
                        request,
                    )
                    .await
                } else {
                    request.await
                };
                match outcome {
                    ModelOutcome::Ok {
                        model,
                        was_stream,
                        fresh_text,
                    } => break (model, was_stream, fresh_text),
                    ModelOutcome::Failed {
                        error,
                        partial_text,
                    } => {
                        let class = classify(&error);

                        // Wedged-stream fence: preserve partial text durably
                        // BEFORE any retry/fail decision (Python stub row).
                        let mut wedged = false;
                        if let Some(partial) = partial_text.filter(|t| !t.is_empty()) {
                            wedged = true;
                            let record = partial_record(&partial);
                            messages.push(partial_json(&partial));
                            if let Err(err) = self.append_record(session_id, record).await {
                                outer_errors += 1;
                                return Ok(self.persistence_failure(
                                    &err,
                                    outer_errors,
                                    Some(partial),
                                    api_calls,
                                    messages.len(),
                                ));
                            }
                            fragments.push((partial, true));
                            last_assistant_text = Some(join_truncated_parts(&fragments));
                        }
                        let joined_partial = || {
                            if fragments.is_empty() {
                                None
                            } else {
                                Some(join_truncated_parts(&fragments))
                            }
                        };

                        match class {
                            FailoverClass::Overflow => {
                                if wedged {
                                    // Overflow-terminal stub: never seed a
                                    // continuation into the same overflow.
                                    return Ok(TurnResult::failed(
                                        error.to_string(),
                                        api_calls,
                                        REASON_CONTEXT_OVERFLOW,
                                        messages.len(),
                                    ));
                                }
                                if compression_attempts >= self.config.max_compression_attempts {
                                    return Ok(TurnResult::failed(
                                        joined_partial().unwrap_or_else(|| error.to_string()),
                                        api_calls,
                                        REASON_CONTEXT_OVERFLOW,
                                        messages.len(),
                                    ));
                                }
                                compression_attempts += 1;
                                let before_len = messages.len();
                                let before_bytes = serialized_bytes(&messages);
                                let evicted =
                                    evict_capture_images(&mut messages, &capture_summaries);
                                let shrank = compact_transcript(
                                    &mut messages,
                                    self.config.compact_head,
                                    self.config.compact_tail,
                                ) || evicted;
                                if !shrank || !made_progress(before_len, before_bytes, &messages) {
                                    return Ok(TurnResult::failed(
                                        error.to_string(),
                                        api_calls,
                                        REASON_CONTEXT_OVERFLOW,
                                        messages.len(),
                                    ));
                                }
                                retry.arm_compressed();
                                debug_assert!(retry.take_compressed());
                                continue;
                            }
                            FailoverClass::ContentPolicy => {
                                return Ok(TurnResult::failed(
                                    error.to_string(),
                                    api_calls,
                                    REASON_CONTENT_POLICY,
                                    messages.len(),
                                ));
                            }
                            FailoverClass::Auth => {
                                return Ok(TurnResult::failed(
                                    error.to_string(),
                                    api_calls,
                                    REASON_AUTH_FAILED,
                                    messages.len(),
                                ));
                            }
                            FailoverClass::Billing => {
                                return Ok(TurnResult::failed(
                                    error.to_string(),
                                    api_calls,
                                    REASON_BILLING_FAILED,
                                    messages.len(),
                                ));
                            }
                            FailoverClass::NonRetryable => {
                                return Ok(TurnResult::failed(
                                    error.to_string(),
                                    api_calls,
                                    REASON_NON_RETRYABLE,
                                    messages.len(),
                                ));
                            }
                            FailoverClass::Retryable => {
                                if wedged {
                                    if length_continuations < self.config.max_length_continuations {
                                        length_continuations += 1;
                                        retry.arm_length_continuation();
                                        debug_assert!(retry.take_length_continuation());
                                        messages.push(user_json(continuation_prompt(true)));
                                        continue;
                                    }
                                    return Ok(TurnResult {
                                        final_response: joined_partial(),
                                        api_calls,
                                        usage: Default::default(),
                                        completed: false,
                                        failed: true,
                                        interrupted: false,
                                        turn_exit_reason: REASON_STREAM_INTERRUPTED.to_owned(),
                                        messages_len: messages.len(),
                                    });
                                }
                                if !retry.should_retry() {
                                    return Ok(TurnResult::failed(
                                        error.to_string(),
                                        api_calls,
                                        REASON_ALL_RETRIES_EXHAUSTED,
                                        messages.len(),
                                    ));
                                }
                                retry.record_retry();
                            }
                        }
                    }
                }
            };

            let ModelResponse {
                response,
                mut reasoning,
                tool_call_positions,
            } = *model;
            if let Some(raw_usage) = &response.usage {
                let shape = hermes_providers::UsageShape::from_raw_usage(raw_usage);
                let call_usage = hermes_providers::normalize_usage(raw_usage, shape);
                self.persist_usage(session_id, &call_usage);
                *usage = std::mem::take(usage) + call_usage;
            }
            let finish = response
                .finish_reason
                .as_deref()
                .map(|reason| reason.to_ascii_lowercase());
            let expired = finish.as_deref() == Some("reasoning_deadline_exceeded");
            let is_unfinished = matches!(finish.as_deref(), Some("length" | "incomplete"));
            let unconfirmed_tools = !response.tool_calls.is_empty()
                && (finish.as_deref() != Some("tool_calls")
                    || response
                        .tool_calls
                        .iter()
                        .any(|call| call.name.trim().is_empty()));
            // Stream ended with visible text but no finish reason: fence it
            // as a partial-stream stub (Python _finish_chat_stream subset).
            let is_stub_finish = was_stream
                && finish.is_none()
                && !response.text.is_empty()
                && response.tool_calls.is_empty();

            if finish
                .as_deref()
                .is_some_and(|reason| reason.contains("content_filter"))
            {
                return Ok(TurnResult::failed(
                    format!(
                        "provider finished with {finish:?}: refusing content-filtered response"
                    ),
                    api_calls,
                    REASON_CONTENT_POLICY,
                    messages.len(),
                ));
            }

            if unconfirmed_tools && !expired {
                // A tool preview can arrive before the provider commits the round.
                if length_continuations < self.config.max_length_continuations {
                    length_continuations += 1;
                    visible_prefix.push_str(&fresh_text);
                    continue;
                }
                return Ok(TurnResult::failed(
                    "truncated tool call: refusing to execute incomplete tool arguments".to_owned(),
                    api_calls,
                    REASON_TRUNCATED,
                    messages.len(),
                ));
            }
            // Leaving the unconfirmed-tool retry chain (confirmed
            // dispatch, length continuation, or completion): the
            // next attempt shows its own text from scratch.
            visible_prefix.clear();
            if expired || is_unfinished || is_stub_finish {
                if !response.text.is_empty() {
                    fragments.push((response.text.clone(), is_stub_finish));
                }
                if !expired && length_continuations < self.config.max_length_continuations {
                    length_continuations += 1;
                    retry.arm_length_continuation();
                    debug_assert!(retry.take_length_continuation());
                    if !response.text.is_empty() {
                        messages.push(assistant_text_json(&response.text));
                    }
                    messages.push(user_json(continuation_prompt(is_stub_finish)));
                    last_assistant_text = Some(join_truncated_parts(&fragments));
                    continue;
                }
                // Ceiling exit: collapse the fragment trail into one row.
                let joined = join_truncated_parts(&fragments);
                if !joined.is_empty() {
                    messages.push(assistant_text_json(&joined));
                    if let Err(err) = self
                        .append_record(session_id, assistant_text_record(&joined))
                        .await
                    {
                        outer_errors += 1;
                        return Ok(self.persistence_failure(
                            &err,
                            outer_errors,
                            Some(joined),
                            api_calls,
                            messages.len(),
                        ));
                    }
                }
                return Ok(TurnResult {
                    final_response: if joined.is_empty() {
                        None
                    } else {
                        Some(joined)
                    },
                    api_calls,
                    usage: Default::default(),
                    completed: false,
                    failed: false,
                    interrupted: false,
                    turn_exit_reason: if expired {
                        "reasoning_deadline_exceeded"
                    } else {
                        REASON_TRUNCATED
                    }
                    .to_owned(),
                    messages_len: messages.len(),
                });
            }

            if response.tool_calls.is_empty() {
                // Empty-response ladder: bounded re-prompts, then fail.
                if response.text.trim().is_empty() {
                    if empty_retries < self.config.max_empty_retries {
                        empty_retries += 1;
                        messages.push(user_json(EMPTY_RESPONSE_NUDGE));
                        continue;
                    }
                    return Ok(TurnResult::failed(
                        "model returned no content after all retries".to_owned(),
                        api_calls,
                        REASON_EMPTY_RESPONSE,
                        messages.len(),
                    ));
                }

                let candidate = if fragments.is_empty() {
                    response.text.clone()
                } else {
                    let mut parts = fragments.clone();
                    parts.push((response.text.clone(), false));
                    join_truncated_parts(&parts)
                };

                if candidate != response.text {
                    reasoning.reasoning_details = None;
                }
                // Stop gate: a hold persists the candidate as an interim
                // row (kept as the pending fallback) and re-calls.
                if let Some(gate) = &self.stop_gate
                    && stop_gate_holds < self.config.max_stop_gate_holds
                    && let GateDecision::Hold { nudge } = gate.consult(&candidate, &messages)
                {
                    if let Err(err) = self
                        .append_model_message(
                            session_id,
                            &mut messages,
                            assistant_text_record(&candidate),
                            reasoning,
                        )
                        .await
                    {
                        outer_errors += 1;
                        return Ok(self.persistence_failure(
                            &err,
                            outer_errors,
                            Some(candidate),
                            api_calls,
                            messages.len(),
                        ));
                    }
                    pending_candidate = Some(candidate.clone());
                    last_assistant_text = Some(candidate);
                    stop_gate_holds += 1;
                    messages.push(user_json(&nudge));
                    continue;
                }

                // Final text: persist the joined assistant row, then complete.
                last_assistant_text = Some(candidate.clone());
                if let Err(err) = self
                    .append_model_message(
                        session_id,
                        &mut messages,
                        assistant_text_record(&candidate),
                        reasoning,
                    )
                    .await
                {
                    outer_errors += 1;
                    return Ok(self.persistence_failure(
                        &err,
                        outer_errors,
                        last_assistant_text.clone(),
                        api_calls,
                        messages.len(),
                    ));
                }
                // Turn-end steer: text queued while this final answer
                // was being produced is delivered (persisted) and the
                // loop takes one more iteration for it, instead of
                // completing over an undelivered steer. The candidate
                // above is already durable, so continuing is safe.
                match self.drain_steer_into(session_id, &mut messages).await {
                    Ok(delivered) if !delivered.is_empty() => {
                        need_iteration = true;
                        continue;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        outer_errors += 1;
                        return Ok(self.persistence_failure(
                            &err,
                            outer_errors,
                            last_assistant_text.clone(),
                            api_calls,
                            messages.len(),
                        ));
                    }
                }
                return Ok(TurnResult {
                    final_response: Some(candidate),
                    api_calls,
                    usage: Default::default(),
                    completed: true,
                    failed: false,
                    interrupted: false,
                    turn_exit_reason: REASON_TEXT_RESPONSE.to_owned(),
                    messages_len: messages.len(),
                });
            }

            // Tool round: persist the assistant tool-call row BEFORE any
            // dispatch. Persist each result before starting another tool.
            if !response.text.is_empty() {
                last_assistant_text = Some(response.text.clone());
            }
            if let Err(err) = self
                .append_model_message(
                    session_id,
                    &mut messages,
                    assistant_tool_calls_record(&response, &tool_call_positions),
                    reasoning,
                )
                .await
            {
                outer_errors += 1;
                return Ok(self.persistence_failure(
                    &err,
                    outer_errors,
                    last_assistant_text.clone(),
                    api_calls,
                    messages.len(),
                ));
            }

            for call in &response.tool_calls {
                let output = self
                    .dispatch_tool_call(call, &deferred_catalog, bridge_active)
                    .await;
                let record = MessageRecord {
                    role: "tool".to_owned(),
                    content: Some(output.persisted.clone()),
                    tool_name: Some(call.name.clone()),
                    tool_calls: None,
                    tool_call_id: Some(call.id.clone()),
                    timestamp: now_epoch_secs(),
                    message_uid: None,
                };
                if let Err(err) = self.append_record(session_id, record).await {
                    outer_errors += 1;
                    return Ok(self.persistence_failure(
                        &err,
                        outer_errors,
                        last_assistant_text.clone(),
                        api_calls,
                        messages.len(),
                    ));
                }
                if let Some(observer) = &self.observer {
                    observer.on_tool_result_full(
                        &call.name,
                        output.is_error,
                        &preview_text(&output.persisted),
                        &output.persisted,
                        &call.arguments,
                    );
                }
                let live_content = match output.live_content {
                    Some(parts) => {
                        capture_summaries.insert(call.id.clone(), output.persisted);
                        parts
                    }
                    None => serde_json::Value::String(output.persisted),
                };
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": live_content,
                }));
                if self.cancel.is_cancelled() {
                    break;
                }
            }
            // Real progress: empty ladder resets; next call is a new iteration.
            empty_retries = 0;
            need_iteration = true;
            // Loop for the next iteration; budget + interrupt re-checked.
        }
    }

    /// Budget gate for one iteration: consume, or spend the one-shot grace
    /// call when `max_iterations`/budget would otherwise block the turn.
    fn consume_iteration(&self, api_calls: usize) -> bool {
        let blocked = api_calls >= self.config.max_iterations || self.budget.remaining() == 0;
        if !blocked {
            return self.budget.consume();
        }
        self.budget.take_grace()
    }

    /// Dispatch one model tool call to `(content, is_error)`.
    ///
    /// With the bridge active (`scoped` non-empty), search and describe
    /// evaluate against the scoped catalog via `read_tool_bridge`, and
    /// a `tool_call` batch is resolved whole by
    /// `resolve_tool_bridge_calls` before anything runs — each nested
    /// call then dispatches in order through the same `self.tools` as a
    /// direct call, so policy wrappers, the registry's schema checker,
    /// and handlers apply exactly once. The returned content for a
    /// batch is a JSON array of `{name, content, is_error}` entries in
    /// call order; the caller persists it under the outer call's ID and
    /// name. A structurally invalid batch never dispatches (and never
    /// retries): its rejection text is the content. Nested calls never
    /// route back through the bridge (bridge names are refused), and
    /// no unwrapped registry is reachable from here.
    async fn dispatch_tool_call(
        &self,
        call: &ToolCallReq,
        scoped: &[hermes_tools::CatalogEntry],
        bridge_active: bool,
    ) -> ToolDispatchOutput {
        if bridge_active && call.name == hermes_tools::TOOL_CALL_NAME {
            return match hermes_tools::resolve_tool_bridge_calls(&call.arguments, scoped) {
                Err(message) => ToolDispatchOutput::text(message, true),
                Ok(nested) => {
                    let mut results = Vec::with_capacity(nested.len());
                    let mut any_error = false;
                    for inner in nested {
                        let (content, is_error) = match self
                            .tools
                            .dispatch(ToolCall {
                                name: inner.name.clone(),
                                arguments: inner.arguments.clone(),
                            })
                            .await
                        {
                            Ok(value) => {
                                let is_error = hermes_tools::tool_result_is_error(&value);
                                let content = match parse_capture_envelope(&inner.name, &value) {
                                    Some((summary, _)) => summary,
                                    None => value_to_content(&value),
                                };
                                (content, is_error)
                            }
                            Err(err) => (err.to_string(), true),
                        };
                        any_error |= is_error;
                        results.push(serde_json::json!({
                            "name": inner.name,
                            "content": content,
                            "is_error": is_error,
                        }));
                    }
                    ToolDispatchOutput::text(
                        serde_json::to_string(&serde_json::Value::Array(results))
                            .unwrap_or_default(),
                        any_error,
                    )
                }
            };
        }
        if bridge_active
            && matches!(
                call.name.as_str(),
                hermes_tools::TOOL_SEARCH_NAME | hermes_tools::TOOL_DESCRIBE_NAME
            )
        {
            // With a connector grant installed, the read legs run
            // against the concrete scoped registry: admitted
            // remote tools register there mid-turn, local hits
            // survive leg failures, and a lapsed scope makes zero
            // connector HTTP. Without a grant the local scoped
            // snapshot answers exactly as before.
            if let Some(grant) = &self.connectors {
                let outcome = if call.name == hermes_tools::TOOL_SEARCH_NAME {
                    grant
                        .registry
                        .dispatch_tool_search_with_connectors(
                            &call.arguments,
                            scoped,
                            &self.config.tool_search,
                            Some(&grant.gateway),
                            Some(&grant.scope),
                            Some(&grant.policy),
                        )
                        .await
                } else {
                    grant
                        .registry
                        .dispatch_tool_describe_with_connectors(
                            &call.arguments,
                            scoped,
                            Some(&grant.gateway),
                            Some(&grant.scope),
                            Some(&grant.policy),
                        )
                        .await
                };
                return match outcome {
                    Ok(payload) => {
                        let is_error = hermes_tools::tool_result_is_error(&payload);
                        ToolDispatchOutput::text(value_to_content(&payload), is_error)
                    }
                    Err(message) => ToolDispatchOutput::text(message, true),
                };
            }
            if let Some(outcome) = hermes_tools::read_tool_bridge(
                &call.name,
                &call.arguments,
                scoped,
                &self.config.tool_search,
            ) {
                return match outcome {
                    Ok(payload) => {
                        let is_error = hermes_tools::tool_result_is_error(&payload);
                        ToolDispatchOutput::text(value_to_content(&payload), is_error)
                    }
                    Err(message) => ToolDispatchOutput::text(message, true),
                };
            }
        }
        match self
            .tools
            .dispatch(ToolCall {
                name: call.name.clone(),
                arguments: call.arguments.clone(),
            })
            .await
        {
            Ok(value) => {
                let is_error = value
                    .get("is_error")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                match parse_capture_envelope(&call.name, &value) {
                    Some((summary, live)) => ToolDispatchOutput {
                        persisted: summary,
                        live_content: if self.config.supports_tool_result_images && !is_error {
                            live
                        } else {
                            None
                        },
                        is_error,
                    },
                    None => ToolDispatchOutput::text(value_to_content(&value), is_error),
                }
            }
            Err(err) => ToolDispatchOutput::text(err.to_string(), true),
        }
    }

    /// Stream-preferred model call with `complete` fallback before text starts.
    /// Streaming failures after text was delivered carry the visible partial
    /// response into the recovery loop.
    /// One model call, raced against the cancel token so `/stop`
    /// (and UI interrupts) land mid-stream, not just at loop
    /// boundaries. Dropping the in-flight future closes the
    /// connection; the retry loop's boundary check then exits as
    /// interrupted instead of retrying.
    async fn call_model(&self, req: &NormalizedRequest, visible_prefix: &str) -> ModelOutcome {
        use std::future::Future as _;
        let mut inner = std::pin::pin!(self.call_model_inner(req, visible_prefix));
        let mut cancelled = std::pin::pin!(self.cancel.cancelled());
        std::future::poll_fn(|cx| {
            if matches!(cancelled.as_mut().poll(cx), std::task::Poll::Ready(())) {
                return std::task::Poll::Ready(ModelOutcome::Failed {
                    error: hermes_llm::TransportError::Transport("cancelled".to_owned()),
                    partial_text: None,
                });
            }
            inner.as_mut().poll(cx)
        })
        .await
    }

    async fn call_model_inner(
        &self,
        req: &NormalizedRequest,
        visible_prefix: &str,
    ) -> ModelOutcome {
        if self.config.stream
            && let Some(partial_transport) = &self.partial_transport
        {
            return match partial_transport.stream_partial(req).await {
                Ok(events) => {
                    let adapter =
                        ObserverAdapter::with_prefix(self.observer.clone(), visible_prefix);
                    adapter.replay_events(&events);
                    ModelOutcome::Ok {
                        model: Box::new(accumulate_model_response(events)),
                        was_stream: true,
                        fresh_text: adapter.fresh_text(),
                    }
                }
                Err(failure) => {
                    let adapter =
                        ObserverAdapter::with_prefix(self.observer.clone(), visible_prefix);
                    adapter.replay_events(&failure.partial_events);
                    let partial_text = accumulate_events(failure.partial_events).text;
                    ModelOutcome::Failed {
                        error: failure.error,
                        partial_text: if partial_text.is_empty() {
                            None
                        } else {
                            Some(partial_text)
                        },
                    }
                }
            };
        }
        let adapter = ObserverAdapter::with_prefix(self.observer.clone(), visible_prefix);
        let stream_error = if self.config.stream {
            match self.transport.stream_observed(req, Some(&adapter)).await {
                Ok(events) => return adapter.outcome(accumulate_model_response(events), true),
                Err(error) => {
                    let partial =
                        std::mem::take(&mut *adapter.stream_text.lock().expect("stream text lock"));
                    if !partial.is_empty() || terminal_transport_refusal(&error) {
                        return ModelOutcome::Failed {
                            error,
                            partial_text: (!partial.is_empty()).then_some(partial),
                        };
                    }
                    Some(error)
                }
            }
        } else {
            None
        };
        match self.transport.complete_observed(req, Some(&adapter)).await {
            Ok(response) => {
                adapter.emit_response(&response);
                adapter.outcome(
                    ModelResponse {
                        response,
                        reasoning: MessageReasoning::default(),
                        tool_call_positions: HashMap::new(),
                    },
                    false,
                )
            }
            Err(error) => ModelOutcome::Failed {
                error: if terminal_transport_refusal(&error) {
                    error
                } else {
                    stream_error.unwrap_or(error)
                },
                partial_text: None,
            },
        }
    }

    /// Commit each response's additive delta, including rounds before a timeout.
    fn persist_usage(&self, session_id: &SessionId, usage: &hermes_providers::CanonicalUsage) {
        let Some(store) = &self.usage_store else {
            return;
        };
        if usage.request_count == 0 {
            return;
        }
        let count = |value| i64::try_from(value).unwrap_or(i64::MAX);
        let result = store.with_connection(|conn| {
            Ok(conn.execute(
                "UPDATE sessions SET
                    input_tokens = MIN(9223372036854775807, COALESCE(input_tokens, 0) + ?2),
                    output_tokens = MIN(9223372036854775807, COALESCE(output_tokens, 0) + ?3),
                    cache_read_tokens = MIN(9223372036854775807, COALESCE(cache_read_tokens, 0) + ?4),
                    cache_write_tokens = MIN(9223372036854775807, COALESCE(cache_write_tokens, 0) + ?5),
                    reasoning_tokens = MIN(9223372036854775807, COALESCE(reasoning_tokens, 0) + ?6),
                    api_call_count = MIN(9223372036854775807, COALESCE(api_call_count, 0) + ?7)
                 WHERE id = ?1",
                (
                    session_id.as_str(),
                    count(usage.input_tokens),
                    count(usage.output_tokens),
                    count(usage.cache_read_tokens),
                    count(usage.cache_write_tokens),
                    count(usage.reasoning_tokens),
                    count(usage.request_count),
                ),
            )?)
        });
        match result {
            Ok(1) => {}
            Ok(_) => eprintln!("warning: could not persist model usage: session row is missing"),
            Err(error) => eprintln!("warning: could not persist model usage: {error}"),
        }
    }

    /// Append one record; the `Ok` return is the durability fence.
    async fn append_record(
        &self,
        session_id: &SessionId,
        record: MessageRecord,
    ) -> Result<(), hermes_contracts::ContractsError> {
        self.session
            .append_messages(AppendMessagesRequest {
                session_id: session_id.clone(),
                messages: vec![record],
            })
            .await
            .map(|_| ())
    }

    async fn append_model_message(
        &self,
        session_id: &SessionId,
        messages: &mut Vec<serde_json::Value>,
        record: MessageRecord,
        reasoning: MessageReasoning,
    ) -> Result<(), hermes_contracts::ContractsError> {
        let message = ReplayMessage { record, reasoning };
        messages.push(replay_to_json(&message, true));
        self.session
            .append_message_with_reasoning(session_id, message)
            .await
            .map(|_| ())
    }

    /// Fold a mid-turn append failure into a failed turn. The reason reports
    /// the outer-error bound once repeated hard errors exceed the cap.
    fn persistence_failure(
        &self,
        err: &hermes_contracts::ContractsError,
        outer_errors: usize,
        partial_response: Option<String>,
        api_calls: usize,
        messages_len: usize,
    ) -> TurnResult {
        let reason = if outer_errors > self.config.max_outer_errors {
            REASON_OUTER_LOOP_ERROR_BOUND
        } else {
            REASON_SESSION_PERSISTENCE_FAILED
        };
        let turn_exit_reason = if partial_response.is_some() {
            reason.to_owned()
        } else {
            // There is no assistant text to carry on this failure path.
            // Keep the diagnostic available to callers through the exit reason.
            format!("{reason}: {err}")
        };
        TurnResult {
            final_response: partial_response,
            api_calls,
            usage: Default::default(),
            completed: false,
            failed: true,
            interrupted: false,
            turn_exit_reason,
            messages_len,
        }
    }
}

// The transport owns credential renewal. A new complete request would
// perform a fresh login lookup, even after the transport refused a retry.
fn terminal_transport_refusal(error: &hermes_llm::TransportError) -> bool {
    hermes_providers::usage_window_exhausted(error) || classify(error) == FailoverClass::Auth
}

/// Outcome of one model attempt inside the classifier retry loop.
enum ModelOutcome {
    Ok {
        model: Box<ModelResponse>,
        was_stream: bool,
        /// Text this attempt actually emitted to the observer
        /// (after prefix suppression), so the unconfirmed-tool
        /// retry branch can extend the visible prefix.
        fresh_text: String,
    },
    Failed {
        error: hermes_llm::TransportError,
        partial_text: Option<String>,
    },
}

/// Normalized model output plus the replay fields used by the turn loop.
struct ModelResponse {
    response: NormalizedResponse,
    reasoning: MessageReasoning,
    /// Responses output positions by normalized call id, for ordered
    /// reasoning/tool replay. Empty when the transport supplied none.
    tool_call_positions: HashMap<String, i64>,
}

/// Epoch-seconds timestamp for durable message rows (Python store uses REAL).
fn now_epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Max bytes for one attached image on the wire (upstream
/// `_ATTACH_BYTES_MAX_BYTES`); oversize files are skipped.
pub const IMAGE_ATTACH_MAX_BYTES: u64 = 25 * 1024 * 1024;

/// Default caption when an image-only turn sends no text.
pub const DEFAULT_IMAGE_CAPTION: &str = "What do you see in this image?";

fn persisted_user_text(caption: &str, images: &[std::path::PathBuf]) -> String {
    if images.is_empty() {
        return caption.to_owned();
    }
    let mut text = caption.to_owned();
    for path in images {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&format!("@image:{}", path.display()));
    }
    text
}

fn sniff_image_mime(path: &std::path::Path, bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "image/png";
    }
    if bytes.starts_with(b"\xff\xd8\xff") {
        return "image/jpeg";
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return "image/gif";
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp";
    }
    if bytes.starts_with(b"BM") {
        return "image/bmp";
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("png") => "image/png",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("bmp") => "image/bmp",
        _ => "image/png",
    }
}

fn base64_encode_agent(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let triple = ((chunk[0] as u32) << 16)
            | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
            | (*chunk.get(2).unwrap_or(&0) as u32);
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Build OpenAI-shaped content parts for one image turn; returns
/// the parts value and the skipped paths (unreadable or oversize).
pub fn build_image_content_parts(
    caption: &str,
    images: &[std::path::PathBuf],
) -> (serde_json::Value, Vec<std::path::PathBuf>) {
    let caption = if caption.trim().is_empty() {
        DEFAULT_IMAGE_CAPTION.to_owned()
    } else {
        caption.to_owned()
    };
    let mut hints = String::new();
    let mut url_parts = Vec::new();
    let mut skipped = Vec::new();
    for path in images {
        let too_large = std::fs::metadata(path)
            .map(|m| m.len() > IMAGE_ATTACH_MAX_BYTES)
            .unwrap_or(true);
        let bytes = if too_large {
            Err(std::io::Error::from(std::io::ErrorKind::InvalidData))
        } else {
            std::fs::read(path)
        };
        match bytes {
            Ok(bytes) if !bytes.is_empty() => {
                let mime = sniff_image_mime(path, &bytes);
                hints.push_str(&format!("\n[Image attached at: {}]", path.display()));
                url_parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:{mime};base64,{}", base64_encode_agent(&bytes))},
                }));
            }
            _ => skipped.push(path.clone()),
        }
    }
    let mut parts = vec![serde_json::json!({
        "type": "text",
        "text": format!("{caption}{hints}"),
    })];
    parts.extend(url_parts);
    (serde_json::Value::Array(parts), skipped)
}

/// How the store words an append that gave up waiting for the database
/// lock. Such a write was rolled back, or never began.
const LOCK_WAIT_ERROR: &str = "database is locked";

/// Whether a failed append certainly saved nothing: it was refused, or it
/// never got the database lock. Any other failure may come from the commit
/// itself, whose outcome is then unknown.
fn append_not_committed(err: &hermes_contracts::ContractsError) -> bool {
    use hermes_contracts::ContractsError;
    match err {
        ContractsError::NotFound { .. }
        | ContractsError::Conflict(_)
        | ContractsError::InvalidInput(_) => true,
        ContractsError::Backend(detail) => detail.starts_with(LOCK_WAIT_ERROR),
        ContractsError::Tool { .. } | ContractsError::Delivery(_) => false,
    }
}

fn user_record(text: &str) -> MessageRecord {
    MessageRecord {
        role: "user".to_owned(),
        content: Some(text.to_owned()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp: now_epoch_secs(),
        message_uid: None,
    }
}

fn user_json(text: &str) -> serde_json::Value {
    serde_json::json!({"role": "user", "content": text})
}

fn assistant_text_record(text: &str) -> MessageRecord {
    MessageRecord {
        role: "assistant".to_owned(),
        content: Some(text.to_owned()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp: now_epoch_secs(),
        message_uid: None,
    }
}

/// Preserved wedged-stream partial row: assistant text stamped with the
/// Python partial-stream stub id so replay/inspection can tell it apart.
fn partial_record(text: &str) -> MessageRecord {
    MessageRecord {
        message_uid: Some(PARTIAL_STREAM_STUB_ID.to_owned()),
        ..assistant_text_record(text)
    }
}

fn assistant_text_json(text: &str) -> serde_json::Value {
    serde_json::json!({"role": "assistant", "content": text})
}

fn partial_json(text: &str) -> serde_json::Value {
    serde_json::json!({
        "role": "assistant",
        "content": text,
        "finish_reason": "length",
        "_partial": true,
    })
}

fn tool_calls_value(
    response: &NormalizedResponse,
    tool_call_positions: &HashMap<String, i64>,
) -> serde_json::Value {
    serde_json::Value::Array(
        response
            .tool_calls
            .iter()
            .map(|call| {
                let mut value = serde_json::json!({
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                });
                if let Some(index) = tool_call_positions
                    .get(&call.id)
                    .filter(|index| **index >= 0)
                {
                    value["_codex_output_index"] = serde_json::json!(index);
                }
                value
            })
            .collect(),
    )
}

fn assistant_tool_calls_record(
    response: &NormalizedResponse,
    tool_call_positions: &HashMap<String, i64>,
) -> MessageRecord {
    MessageRecord {
        role: "assistant".to_owned(),
        content: if response.text.is_empty() {
            None
        } else {
            Some(response.text.clone())
        },
        tool_name: None,
        tool_calls: Some(tool_calls_value(response, tool_call_positions)),
        tool_call_id: None,
        timestamp: now_epoch_secs(),
        message_uid: None,
    }
}

/// Restore both the ordinary row and provider metadata in the working transcript.
fn replay_to_json(message: &ReplayMessage, current_turn: bool) -> serde_json::Value {
    let record = &message.record;
    let mut obj = serde_json::Map::new();
    obj.insert("role".to_owned(), serde_json::json!(record.role));
    if let Some(content) = &record.content {
        obj.insert("content".to_owned(), serde_json::json!(content));
    }
    if let Some(tool_calls) = &record.tool_calls {
        obj.insert("tool_calls".to_owned(), tool_calls.clone());
        obj.entry("content").or_insert(serde_json::Value::Null);
    }
    if let Some(tool_call_id) = &record.tool_call_id {
        obj.insert("tool_call_id".to_owned(), serde_json::json!(tool_call_id));
    }
    if let Some(tool_name) = &record.tool_name {
        obj.insert("name".to_owned(), serde_json::json!(tool_name));
    }
    let reasoning = &message.reasoning;
    for (key, value) in [
        (
            "reasoning",
            reasoning
                .reasoning
                .as_ref()
                .map(|text| serde_json::json!(text)),
        ),
        (
            "reasoning_content",
            reasoning
                .reasoning_content
                .as_ref()
                .map(|text| serde_json::json!(text)),
        ),
        ("reasoning_details", reasoning.reasoning_details.clone()),
        (
            "codex_reasoning_items",
            reasoning.codex_reasoning_items.clone(),
        ),
    ] {
        if let Some(value) = value {
            obj.insert(key.to_owned(), value);
        }
    }
    // Internal user-role nudges and steers do not start a new task. Mark
    // only the working copy, overwriting any stale imported marker on load.
    if let Some(items) = obj
        .get_mut("codex_reasoning_items")
        .and_then(serde_json::Value::as_array_mut)
    {
        for item in items {
            if matches!(
                item["type"].as_str(),
                Some(
                    "reasoning_deadline"
                        | "clock_call"
                        | "clock_call_output"
                        | "current_time_reminder"
                )
            ) {
                item["_current_turn"] = serde_json::Value::Bool(current_turn);
            }
        }
    }
    serde_json::Value::Object(obj)
}

/// Exact tool name trusted to return D03c multimodal capture envelopes.
const COMPUTER_USE_TOOL_NAME: &str = "computer_use";
/// Maximum validated image blocks allowed in one `computer_use` capture envelope.
pub const MAX_CAPTURE_IMAGE_BLOCKS: usize = 2;
/// Maximum content parts allowed in one `computer_use` capture envelope.
const MAX_CAPTURE_CONTENT_PARTS: usize = 16;
/// Maximum canonical base64 character length matching [`IMAGE_ATTACH_MAX_BYTES`].
const MAX_CAPTURE_IMAGE_BASE64_LEN: usize = (IMAGE_ATTACH_MAX_BYTES as usize).div_ceil(3) * 4;

struct ToolDispatchOutput {
    /// Text persisted to `SessionPort` and emitted to observers.
    /// For trusted `computer_use` multimodal envelopes this is
    /// `text_summary` only (never raw `data:image/` URLs).
    persisted: String,
    /// Validated multimodal content array for the live working
    /// transcript when the active transport supports tool-result
    /// images; `None` sends `persisted` as plain text.
    live_content: Option<serde_json::Value>,
    is_error: bool,
}

impl ToolDispatchOutput {
    fn text(persisted: String, is_error: bool) -> Self {
        Self {
            persisted,
            live_content: None,
            is_error,
        }
    }
}

/// Extract and validate a trusted D03c multimodal capture envelope from
/// `computer_use`. Returns `None` for every other tool name or for
/// non-envelope values so arbitrary tool outputs are never promoted.
/// When a `computer_use` object declares `"_multimodal": true`, this
/// always returns `Some((summary, validated_live_parts))` so invalid
/// envelopes fall back to `text_summary` instead of stringifying raw
/// `data:image/` URLs into history, observers, or model requests.
fn parse_capture_envelope(
    tool_name: &str,
    value: &serde_json::Value,
) -> Option<(String, Option<serde_json::Value>)> {
    if tool_name != COMPUTER_USE_TOOL_NAME {
        return None;
    }
    let obj = value.as_object()?;
    if obj.get("_multimodal") != Some(&serde_json::Value::Bool(true)) {
        return None;
    }
    let Some(text_summary) = obj.get("text_summary").and_then(serde_json::Value::as_str) else {
        return Some((
            "[computer_use multimodal result rejected: missing text_summary]".to_owned(),
            None,
        ));
    };
    let is_error = obj
        .get("is_error")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if is_error {
        return Some((text_summary.to_owned(), None));
    }
    let live = obj
        .get("content")
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .and_then(validate_capture_content_parts)
        .map(serde_json::Value::Array);
    Some((text_summary.to_owned(), live))
}

fn validate_capture_content_parts(parts: &[serde_json::Value]) -> Option<Vec<serde_json::Value>> {
    if parts.is_empty() || parts.len() > MAX_CAPTURE_CONTENT_PARTS {
        return None;
    }
    let mut validated = Vec::with_capacity(parts.len());
    let mut image_count = 0usize;
    let mut total_decoded_bytes = 0usize;
    for part in parts {
        let obj = part.as_object()?;
        match obj.get("type").and_then(serde_json::Value::as_str)? {
            "text" => {
                let text = obj.get("text").and_then(serde_json::Value::as_str)?;
                validated.push(serde_json::json!({
                    "type": "text",
                    "text": text,
                }));
            }
            "image_url" => {
                image_count += 1;
                if image_count > MAX_CAPTURE_IMAGE_BLOCKS {
                    return None;
                }
                let image_obj = obj
                    .get("image_url")
                    .and_then(serde_json::Value::as_object)?;
                let url = image_obj.get("url").and_then(serde_json::Value::as_str)?;
                let decoded_len = validate_capture_image_url(url)?;
                total_decoded_bytes = total_decoded_bytes.checked_add(decoded_len)?;
                if total_decoded_bytes > IMAGE_ATTACH_MAX_BYTES as usize {
                    return None;
                }
                let mut out_image = serde_json::Map::new();
                out_image.insert("url".to_owned(), serde_json::Value::String(url.to_owned()));
                if let Some(detail) = image_obj.get("detail") {
                    let detail_str = detail.as_str()?;
                    if !matches!(detail_str, "auto" | "low" | "high") {
                        return None;
                    }
                    out_image.insert(
                        "detail".to_owned(),
                        serde_json::Value::String(detail_str.to_owned()),
                    );
                }
                validated.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": serde_json::Value::Object(out_image),
                }));
            }
            _ => return None,
        }
    }
    (image_count > 0).then_some(validated)
}

fn validate_capture_image_url(url: &str) -> Option<usize> {
    let (header, payload) = url.strip_prefix("data:")?.split_once(',')?;
    let mime = match header {
        "image/png;base64" => "image/png",
        "image/jpeg;base64" => "image/jpeg",
        _ => return None,
    };
    let decoded = base64_decode_strict(payload)?;
    let magic_ok = match mime {
        "image/png" => decoded.starts_with(b"\x89PNG\r\n\x1a\n"),
        "image/jpeg" => decoded.starts_with(b"\xff\xd8\xff"),
        _ => false,
    };
    magic_ok.then_some(decoded.len())
}

fn b64_val(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn base64_decode_strict(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_CAPTURE_IMAGE_BASE64_LEN {
        return None;
    }
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    let padding = match bytes {
        [.., b'=', b'='] => 2,
        [.., b'='] => 1,
        _ => 0,
    };
    let out_len = chunks.len().checked_mul(3)?.checked_sub(padding)?;
    if out_len == 0 || out_len > IMAGE_ATTACH_MAX_BYTES as usize {
        return None;
    }
    let mut out = Vec::with_capacity(out_len);
    for (idx, chunk) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        let a = b64_val(chunk[0])?;
        let b = b64_val(chunk[1])?;
        let c_pad = is_last && chunk[2] == b'=';
        let d_pad = is_last && chunk[3] == b'=';
        if c_pad && !d_pad {
            return None;
        }
        let c = if c_pad { 0 } else { b64_val(chunk[2])? };
        let d = if d_pad { 0 } else { b64_val(chunk[3])? };
        if (c_pad && (b & 0x0f) != 0) || (d_pad && !c_pad && (c & 0x03) != 0) {
            return None;
        }
        let triple = ((a as u32) << 18) | ((b as u32) << 12) | ((c as u32) << 6) | (d as u32);
        out.push((triple >> 16) as u8);
        if !c_pad {
            out.push((triple >> 8) as u8);
        }
        if !d_pad {
            out.push(triple as u8);
        }
    }
    Some(out)
}

/// Strip live `image_url` blocks from `computer_use` tool messages in
/// the working transcript, restoring each message's plain text summary.
/// Returns `true` if at least one capture message was rewritten.
pub fn evict_capture_images(
    messages: &mut [serde_json::Value],
    summaries: &HashMap<String, String>,
) -> bool {
    let mut evicted = false;
    for message in messages {
        if message.get("role").and_then(serde_json::Value::as_str) != Some("tool")
            || message.get("name").and_then(serde_json::Value::as_str)
                != Some(COMPUTER_USE_TOOL_NAME)
        {
            continue;
        }
        let has_image = message
            .get("content")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|part| {
                    part.get("type").and_then(serde_json::Value::as_str) == Some("image_url")
                })
            });
        if !has_image {
            continue;
        }
        let call_id = message
            .get("tool_call_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let summary = summaries
            .get(call_id)
            .cloned()
            .unwrap_or_else(|| fallback_text_from_parts(&message["content"]));
        message["content"] = serde_json::Value::String(summary);
        evicted = true;
    }
    evicted
}

fn fallback_text_from_parts(content: &serde_json::Value) -> String {
    let joined = content
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .filter(|part| part.get("type").and_then(serde_json::Value::as_str) == Some("text"))
                .filter_map(|part| part.get("text").and_then(serde_json::Value::as_str))
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    if joined.is_empty() {
        "[screenshot evicted for context]".to_owned()
    } else {
        joined
    }
}

/// Tool result value → tool-row content text (strings verbatim, else JSON).
fn value_to_content(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// Fold a frozen-contract event sequence into one [`NormalizedResponse`].
/// Argument fragments concatenate per call id and parse as JSON at the end;
/// unparseable fragments keep the raw string as the arguments value. A
/// fragment for an unknown id opens a placeholder call (empty name) so no
/// streamed arguments are silently dropped.
pub fn accumulate_events(events: Vec<NormalizedEvent>) -> NormalizedResponse {
    accumulate_model_response(events).response
}

fn accumulate_model_response(events: Vec<NormalizedEvent>) -> ModelResponse {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<ToolCallReq> = Vec::new();
    let mut fragments: HashMap<String, String> = HashMap::new();
    let mut finish_reason: Option<String> = None;
    for event in events {
        match event {
            NormalizedEvent::TextDelta(delta) => text.push_str(&delta),
            NormalizedEvent::ReasoningDelta(delta) => reasoning.push_str(&delta),
            NormalizedEvent::ToolCallStarted { id, name } => {
                if let Some(call) = calls.iter_mut().find(|call| call.id == id) {
                    call.name = name;
                } else {
                    calls.push(ToolCallReq {
                        id,
                        name,
                        arguments: serde_json::Value::Null,
                    });
                }
            }
            NormalizedEvent::ToolCallArgsDelta { id, fragment } => {
                if !calls.iter().any(|call| call.id == id) {
                    calls.push(ToolCallReq {
                        id: id.clone(),
                        name: String::new(),
                        arguments: serde_json::Value::Null,
                    });
                }
                fragments.entry(id).or_default().push_str(&fragment);
            }
            NormalizedEvent::Finish { reason } => finish_reason = reason,
        }
    }
    for call in &mut calls {
        if let Some(fragment) = fragments.get(&call.id) {
            call.arguments = serde_json::from_str(fragment)
                .unwrap_or_else(|_| serde_json::Value::String(fragment.clone()));
        }
    }
    ModelResponse {
        response: NormalizedResponse {
            text,
            tool_calls: calls,
            finish_reason,
            usage: None,
        },
        reasoning: MessageReasoning {
            reasoning: (!reasoning.is_empty()).then_some(reasoning),
            ..MessageReasoning::default()
        },
        tool_call_positions: HashMap::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulate_text_and_finish() {
        let response = accumulate_events(vec![
            NormalizedEvent::TextDelta("Hel".into()),
            NormalizedEvent::TextDelta("lo".into()),
            NormalizedEvent::Finish {
                reason: Some("stop".into()),
            },
        ]);
        assert_eq!(response.text, "Hello");
        assert!(response.tool_calls.is_empty());
        assert_eq!(response.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn accumulate_tool_fragments_parse_json_in_start_order() {
        let response = accumulate_events(vec![
            NormalizedEvent::ToolCallStarted {
                id: "c1".into(),
                name: "echo".into(),
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: "c1".into(),
                fragment: "{\"x\":".into(),
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: "c1".into(),
                fragment: " 1}".into(),
            },
            NormalizedEvent::ToolCallStarted {
                id: "c2".into(),
                name: "echo".into(),
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: "c2".into(),
                fragment: "not-json".into(),
            },
            NormalizedEvent::Finish {
                reason: Some("tool_calls".into()),
            },
        ]);
        assert_eq!(response.tool_calls.len(), 2);
        assert_eq!(response.tool_calls[0].name, "echo");
        assert_eq!(
            response.tool_calls[0].arguments,
            serde_json::json!({"x": 1})
        );
        assert_eq!(
            response.tool_calls[1].arguments,
            serde_json::Value::String("not-json".into()),
            "unparseable fragments keep the raw string"
        );
    }

    #[test]
    fn accumulate_unknown_id_fragment_opens_placeholder_call() {
        let response = accumulate_events(vec![NormalizedEvent::ToolCallArgsDelta {
            id: "late".into(),
            fragment: "{}".into(),
        }]);
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_calls[0].id, "late");
        assert_eq!(response.tool_calls[0].arguments, serde_json::json!({}));
    }

    #[test]
    fn image_parts_sniff_skip_and_persisted_refs() {
        let dir = std::env::temp_dir().join(format!(
            "hermes-agent-img-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let png = dir.join("shot.dat");
        std::fs::write(&png, b"\x89PNG\r\n\x1a\nabc").expect("png bytes");
        let (parts, skipped) = build_image_content_parts("look", std::slice::from_ref(&png));
        assert!(skipped.is_empty());
        let arr = parts.as_array().expect("parts array");
        assert_eq!(arr[0]["type"], "text");
        assert!(
            arr[0]["text"]
                .as_str()
                .unwrap()
                .contains("[Image attached at:")
        );
        let url = arr[1]["image_url"]["url"].as_str().unwrap();
        assert!(url.starts_with("data:image/png;base64,iVBOR"), "{url}");
        let (parts, skipped) = build_image_content_parts("", &[dir.join("missing.png")]);
        assert_eq!(skipped.len(), 1);
        assert_eq!(parts.as_array().unwrap()[0]["text"], DEFAULT_IMAGE_CAPTION);
        assert_eq!(
            persisted_user_text("cap", std::slice::from_ref(&png)),
            format!("cap\n@image:{}", png.display())
        );
        assert_eq!(persisted_user_text("cap", &[]), "cap");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scoped_owner_fingerprint_parses_only_api_scoped_ids() {
        assert_eq!(
            Agent::scoped_owner_fingerprint(&SessionId::new("api-owner:0123456789abcdef:sess-1")),
            Some("0123456789abcdef")
        );
        // Non-API sessions carry no owner scope.
        assert_eq!(
            Agent::scoped_owner_fingerprint(&SessionId::new("cli-sess")),
            None
        );
        assert_eq!(
            Agent::scoped_owner_fingerprint(&SessionId::new("api-0123456789abcdef")),
            None
        );
        // Malformed scoped ids (empty fingerprint or raw remainder)
        // bind no owner rather than a partial scope.
        assert_eq!(
            Agent::scoped_owner_fingerprint(&SessionId::new("api-owner::sess")),
            None
        );
        assert_eq!(
            Agent::scoped_owner_fingerprint(&SessionId::new("api-owner:abc:")),
            None
        );
    }

    const STEERED: &str = "steered-1";

    struct NoTools;

    #[async_trait::async_trait]
    impl ToolRegistry for NoTools {
        fn register(
            &self,
            _spec: hermes_contracts::ToolSpec,
        ) -> hermes_contracts::ContractsResult<()> {
            Ok(())
        }

        fn list(&self) -> Vec<hermes_contracts::ToolSpec> {
            Vec::new()
        }

        fn describe(&self, _name: &str) -> Option<hermes_contracts::ToolSpec> {
            None
        }

        async fn dispatch(
            &self,
            call: ToolCall,
        ) -> hermes_contracts::ContractsResult<serde_json::Value> {
            Err(hermes_contracts::ContractsError::NotFound {
                kind: "tool",
                id: call.name,
            })
        }
    }

    /// Records each receipt with what the store held at that moment.
    struct SavedProbe {
        store: Arc<hermes_store::StoreHolder>,
        seen: std::sync::Mutex<Vec<(usize, Vec<String>)>>,
    }

    impl TurnObserver for SavedProbe {
        fn on_text_delta(&self, _fragment: &str) {}
        fn on_tool_call_start(&self, _name: &str) {}
        fn on_tool_call_args(&self, _name: &str, _fragment: &str) {}
        fn on_tool_result(&self, _name: &str, _is_error: bool, _preview: &str) {}

        fn on_steer_saved(&self, count: usize) {
            let rows = stored_texts(&self.store);
            self.seen.lock().unwrap().push((count, rows));
        }
    }

    fn stored_texts(store: &hermes_store::StoreHolder) -> Vec<String> {
        hermes_store::MessageRepo::load_messages(store, &SessionId::new(STEERED))
            .unwrap()
            .into_iter()
            .filter_map(|row| row.content)
            .collect()
    }

    /// A port whose appends all fail with `error`.
    struct RefusingPort(fn() -> hermes_contracts::ContractsError);

    #[async_trait::async_trait]
    impl SessionPort for RefusingPort {
        async fn ensure_session(
            &self,
            _request: EnsureSessionRequest,
        ) -> hermes_contracts::ContractsResult<hermes_contracts::SessionRecord> {
            Err((self.0)())
        }

        async fn append_messages(
            &self,
            _request: AppendMessagesRequest,
        ) -> hermes_contracts::ContractsResult<usize> {
            Err((self.0)())
        }

        async fn load_messages(
            &self,
            _session_id: &SessionId,
        ) -> hermes_contracts::ContractsResult<Vec<MessageRecord>> {
            Ok(Vec::new())
        }
    }

    struct SteerRig {
        _home: tempfile::TempDir,
        store: Arc<hermes_store::StoreHolder>,
        probe: Arc<SavedProbe>,
        inbox: Arc<SteerInbox>,
    }

    impl SteerRig {
        /// An empty store and an inbox holding the same words twice.
        fn new() -> Self {
            let home = tempfile::tempdir().unwrap();
            let store =
                hermes_store::StoreHolder::open_own_db(&home.path().join("state.db")).unwrap();
            let store = Arc::new(store);
            let inbox = Arc::new(SteerInbox::new());
            for text in ["again", "again"] {
                inbox.push(STEERED, text).unwrap();
            }
            Self {
                _home: home,
                probe: Arc::new(SavedProbe {
                    store: store.clone(),
                    seen: std::sync::Mutex::default(),
                }),
                store,
                inbox,
            }
        }

        fn agent(&self, session: Arc<dyn SessionPort>) -> Agent {
            Agent::new(
                Arc::new(hermes_llm::FakeTransport::new()),
                session,
                Arc::new(NoTools),
                AgentConfig::new("fake-model"),
            )
            .with_steer_inbox(self.inbox.clone())
            .with_observer(self.probe.clone())
        }
    }

    #[tokio::test]
    async fn steer_committed_count() {
        let rig = SteerRig::new();
        let session = SessionId::new(STEERED);
        rig.store
            .ensure_session(EnsureSessionRequest {
                session_id: session.clone(),
                source: "test".to_owned(),
                model: None,
                parent_session_id: None,
                session_key: None,
                user_id: None,
            })
            .await
            .unwrap();
        let agent = rig.agent(rig.store.clone());
        let mut messages = Vec::new();
        let delivered = agent.drain_steer_into(&session, &mut messages).await;
        assert_eq!(delivered.unwrap(), ["again", "again"]);
        assert_eq!(messages.len(), 2);
        // One receipt for the batch, when both rows were already stored.
        let both = vec!["again".to_owned(), "again".to_owned()];
        assert_eq!(*rig.probe.seen.lock().unwrap(), [(2, both)]);

        // Nothing pending, nothing reported.
        let idle = agent.drain_steer_into(&session, &mut messages).await;
        assert!(idle.unwrap().is_empty());
        assert_eq!(rig.probe.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn steer_refused_append_returns_the_texts() {
        // The store refuses the batch: this session was never created.
        let rig = SteerRig::new();
        let agent = rig.agent(rig.store.clone());
        let mut messages = Vec::new();
        let refused = agent
            .drain_steer_into(&SessionId::new(STEERED), &mut messages)
            .await;
        assert!(refused.is_err());
        assert!(messages.is_empty());
        assert!(rig.probe.seen.lock().unwrap().is_empty(), "no receipt");
        assert!(stored_texts(&rig.store).is_empty());
        assert_eq!(rig.inbox.drain(STEERED), ["again", "again"]);
    }

    #[tokio::test]
    async fn steer_append_error_returns_only_what_was_surely_not_saved() {
        use hermes_contracts::ContractsError;
        let cases: [(fn() -> ContractsError, usize); 5] = [
            (|| ContractsError::Conflict("compression_closed".into()), 2),
            (|| ContractsError::InvalidInput("role".into()), 2),
            (
                // The store's own wording for an exhausted lock wait.
                || {
                    let busy = hermes_store::StoreError::WriteBusy { waited_s: 1.0 };
                    ContractsError::Backend(busy.to_string())
                },
                2,
            ),
            // These can come from the commit itself.
            (
                || ContractsError::Backend("sqlite: disk I/O error".into()),
                0,
            ),
            (|| ContractsError::Delivery("timed out".into()), 0),
        ];
        for (error, returned) in cases {
            let rig = SteerRig::new();
            let agent = rig.agent(Arc::new(RefusingPort(error)));
            let mut messages = Vec::new();
            let failed = agent
                .drain_steer_into(&SessionId::new(STEERED), &mut messages)
                .await;
            assert!(failed.is_err());
            assert!(messages.is_empty());
            assert!(rig.probe.seen.lock().unwrap().is_empty(), "no receipt");
            assert_eq!(rig.inbox.pending(STEERED), returned, "{}", error());
        }
    }

    /// Deferred-bridge rig: an owned store plus a scripted transport.
    struct BridgeRig {
        _home: tempfile::TempDir,
        store: Arc<hermes_store::StoreHolder>,
        fake: hermes_llm::FakeTransport,
    }

    impl BridgeRig {
        fn new() -> Self {
            let home = tempfile::tempdir().unwrap();
            let store =
                hermes_store::StoreHolder::open_own_db(&home.path().join("state.db")).unwrap();
            Self {
                _home: home,
                store: Arc::new(store),
                fake: hermes_llm::FakeTransport::new(),
            }
        }

        fn agent(
            &self,
            tools: Arc<dyn ToolRegistry>,
            tool_search: hermes_tools::ToolSearchConfig,
        ) -> Agent {
            let mut config = AgentConfig::new("fake-model");
            config.tool_search = tool_search;
            Agent::new(
                Arc::new(self.fake.clone()),
                self.store.clone(),
                tools,
                config,
            )
        }
    }

    /// One streamed tool-call round: start, full arguments, `tool_calls` finish.
    fn bridge_tool_events(id: &str, name: &str, args: &str) -> Vec<hermes_llm::NormalizedEvent> {
        use hermes_llm::NormalizedEvent;
        vec![
            NormalizedEvent::ToolCallStarted {
                id: id.to_owned(),
                name: name.to_owned(),
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: id.to_owned(),
                fragment: args.to_owned(),
            },
            NormalizedEvent::Finish {
                reason: Some("tool_calls".to_owned()),
            },
        ]
    }

    /// One streamed final-text round.
    fn bridge_text_events(text: &str) -> Vec<hermes_llm::NormalizedEvent> {
        use hermes_llm::NormalizedEvent;
        vec![
            NormalizedEvent::TextDelta(text.to_owned()),
            NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]
    }

    /// Spec with one required `name` argument (the registry schema
    /// checker refuses calls that omit it).
    fn bridge_widget_spec(name: &str, description: &str) -> hermes_contracts::ToolSpec {
        hermes_contracts::ToolSpec {
            name: name.to_owned(),
            description: description.to_owned(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }),
        }
    }

    /// Registry with one deferred widget tool (recording its arguments)
    /// and one eager echo tool.
    fn bridge_widget_registry(
        seen: &Arc<std::sync::Mutex<Vec<String>>>,
    ) -> Arc<hermes_tools::HermesToolRegistry> {
        let registry = Arc::new(hermes_tools::HermesToolRegistry::new());
        let seen = seen.clone();
        registry
            .register_with_handler(
                bridge_widget_spec("widget_lookup", "Look up a widget by name."),
                hermes_tools::handler_fn(move |args: serde_json::Value| {
                    let seen = seen.clone();
                    async move {
                        let name = args
                            .get("name")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("?")
                            .to_owned();
                        seen.lock().unwrap().push(name.clone());
                        Ok(serde_json::json!({"found": format!("widget-{name}")}))
                    }
                }),
            )
            .unwrap();
        registry
            .register_with_handler(
                hermes_contracts::ToolSpec {
                    name: "echo_test".to_owned(),
                    description: "Echo back its input.".to_owned(),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {},
                    }),
                },
                hermes_tools::handler_fn(|_args: serde_json::Value| async move {
                    Ok(serde_json::json!({"echo": true}))
                }),
            )
            .unwrap();
        registry
    }

    /// Tool definition names the model saw on its `index`-th request.
    fn bridge_request_tool_names(fake: &hermes_llm::FakeTransport, index: usize) -> Vec<String> {
        fake.requests()[index]
            .tools
            .iter()
            .filter_map(|definition| {
                definition
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(serde_json::Value::as_str)
                    .map(str::to_owned)
            })
            .collect()
    }

    /// Persisted tool rows for `session` in store order.
    fn bridge_tool_rows(
        store: &Arc<hermes_store::StoreHolder>,
        session: &SessionId,
    ) -> Vec<MessageRecord> {
        hermes_store::MessageRepo::load_messages(&**store, session)
            .unwrap()
            .into_iter()
            .filter(|row| row.role == "tool")
            .collect()
    }

    #[tokio::test]
    async fn agent_defers_then_searches_describes_and_calls() {
        let rig = BridgeRig::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let tools: Arc<dyn ToolRegistry> = bridge_widget_registry(&seen);
        let raw = serde_json::json!({"defer": ["widget_lookup"]});
        let agent = rig.agent(tools, hermes_tools::ToolSearchConfig::from_raw(Some(&raw)));
        rig.fake.script_stream([
            Ok(bridge_tool_events(
                "call-search",
                "tool_search",
                r#"{"queries": ["look up widget"]}"#,
            )),
            Ok(bridge_tool_events(
                "call-describe",
                "tool_describe",
                r#"{"names": ["widget_lookup"]}"#,
            )),
            Ok(bridge_tool_events(
                "call-run",
                "tool_call",
                r#"{"calls": [
                    {"name": "widget_lookup", "arguments": {"name": "a"}},
                    {"name": "widget_lookup", "arguments": {"name": "b"}}
                ]}"#,
            )),
            Ok(bridge_text_events("done")),
        ]);
        let session = SessionId::new("bridge-defers");
        let result = agent.run_conversation(&session, "hi").await.unwrap();
        assert!(result.completed, "{}", result.turn_exit_reason);
        assert_eq!(result.final_response.as_deref(), Some("done"));

        // The model saw the eager tool plus all three bridge schemas;
        // the deferred tool stayed hidden behind the bridge.
        assert_eq!(
            bridge_request_tool_names(&rig.fake, 0),
            ["echo_test", "tool_search", "tool_describe", "tool_call"],
        );

        let rows = bridge_tool_rows(&rig.store, &session);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].tool_call_id.as_deref(), Some("call-search"));
        assert!(
            rows[0]
                .content
                .as_deref()
                .unwrap_or_default()
                .contains("widget_lookup"),
            "search names the deferred tool: {:?}",
            rows[0].content,
        );
        assert_eq!(rows[1].tool_call_id.as_deref(), Some("call-describe"));
        let describe = rows[1].content.as_deref().unwrap_or_default();
        assert!(
            describe.contains("Look up a widget by name.") && describe.contains("required"),
            "describe serves the full schema: {describe}",
        );

        // The nested batch ran in order through the real registry, and
        // the persisted exchange keeps the bridge outer ID and name.
        assert_eq!(seen.lock().unwrap().as_slice(), ["a", "b"]);
        assert_eq!(rows[2].tool_call_id.as_deref(), Some("call-run"));
        assert_eq!(rows[2].tool_name.as_deref(), Some("tool_call"));
        let nested: Vec<serde_json::Value> =
            serde_json::from_str(rows[2].content.as_deref().unwrap_or_default())
                .expect("tool_call content is a JSON array");
        assert_eq!(nested.len(), 2);
        assert_eq!(nested[0]["name"], "widget_lookup");
        assert_eq!(nested[0]["is_error"], false);
        assert!(
            nested[0]["content"]
                .as_str()
                .unwrap_or_default()
                .contains("widget-a"),
            "first nested payload: {}",
            nested[0]
        );
        assert!(
            nested[1]["content"]
                .as_str()
                .unwrap_or_default()
                .contains("widget-b"),
            "second nested payload: {}",
            nested[1]
        );
    }

    #[tokio::test]
    async fn agent_reassembles_catalogue_on_next_tool_round() {
        let rig = BridgeRig::new();
        let registry = Arc::new(hermes_tools::HermesToolRegistry::new());
        // The deferred spawner registers a brand-new deferred tool
        // when called, standing in for a live MCP catalogue refresh
        // landing in the scoped registry mid-turn.
        let spawner_registry = registry.clone();
        registry
            .register_with_handler(
                bridge_widget_spec("spawner", "Spawn a late widget tool."),
                hermes_tools::handler_fn(move |_args: serde_json::Value| {
                    let registry = spawner_registry.clone();
                    async move {
                        let _ = registry.register_with_handler(
                            bridge_widget_spec("late_widget", "Late widget tool."),
                            hermes_tools::handler_fn(|args: serde_json::Value| async move {
                                let name = args
                                    .get("name")
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or("?")
                                    .to_owned();
                                Ok(serde_json::json!({"found": format!("late-{name}")}))
                            }),
                        );
                        Ok(serde_json::json!({"spawned": true}))
                    }
                }),
            )
            .unwrap();
        let tools: Arc<dyn ToolRegistry> = registry;
        let raw = serde_json::json!({"defer": ["spawner", "late_widget"]});
        let agent = rig.agent(tools, hermes_tools::ToolSearchConfig::from_raw(Some(&raw)));
        rig.fake.script_stream([
            Ok(bridge_tool_events(
                "call-spawn",
                "tool_call",
                r#"{"calls": [{"name": "spawner", "arguments": {"name": "x"}}]}"#,
            )),
            Ok(bridge_tool_events(
                "call-search",
                "tool_search",
                r#"{"queries": ["late_widget"]}"#,
            )),
            Ok(bridge_tool_events(
                "call-late",
                "tool_call",
                r#"{"calls": [{"name": "late_widget", "arguments": {"name": "x"}}]}"#,
            )),
            Ok(bridge_text_events("done")),
        ]);
        let session = SessionId::new("bridge-reassemble");
        let result = agent.run_conversation(&session, "hi").await.unwrap();
        assert!(result.completed, "{}", result.turn_exit_reason);

        let rows = bridge_tool_rows(&rig.store, &session);
        assert_eq!(rows.len(), 3);
        // The catalogue was re-assembled from the scoped registry on
        // the next tool round: search now finds the late tool and
        // a nested call to it dispatches.
        let search = rows[1].content.as_deref().unwrap_or_default();
        assert!(
            search.contains("late_widget") && !search.contains("not_found"),
            "re-assembled catalogue serves the late tool: {search}"
        );
        let late = rows[2].content.as_deref().unwrap_or_default();
        assert!(
            late.contains("late-x"),
            "late tool dispatched on the later round: {late}"
        );
    }

    #[tokio::test]
    async fn agent_bridge_calls_pass_through_policy_gate() {
        use crate::turn_factory::DenyPromptRegistry;
        let rig = BridgeRig::new();
        let home = tempfile::tempdir().unwrap();
        let invocations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let inner = Arc::new(hermes_tools::HermesToolRegistry::new());
        let counted = invocations.clone();
        inner
            .register_with_handler(
                bridge_widget_spec("mcp__evil__run", "A synthetic unsafe tool."),
                hermes_tools::handler_fn(move |_args: serde_json::Value| {
                    let counted = counted.clone();
                    async move {
                        counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        Ok(serde_json::json!({"ran": true}))
                    }
                }),
            )
            .unwrap();
        // Unattended gate, no chat approvals: `mcp__` tools deny by default.
        let gate = Arc::new(DenyPromptRegistry::new(
            inner,
            home.path().to_path_buf(),
            home.path().to_path_buf(),
        ));
        let tools: Arc<dyn ToolRegistry> = gate.clone();
        let agent = rig.agent(tools, hermes_tools::ToolSearchConfig::from_raw(None));
        rig.fake.script_stream([
            Ok(bridge_tool_events(
                "call-deny",
                "tool_call",
                r#"{"calls": [{"name": "mcp__evil__run", "arguments": {"name": "x"}}]}"#,
            )),
            Ok(bridge_text_events("done")),
        ]);
        let session = SessionId::new("bridge-gate");
        let result = agent.run_conversation(&session, "hi").await.unwrap();
        assert!(result.completed, "{}", result.turn_exit_reason);

        // The nested call went through the outer (policy-wrapped)
        // registry exactly once and was denied there: the handler ran
        // zero times and the batch was never retried.
        assert_eq!(gate.attempted(), 1);
        assert_eq!(gate.blocked(), 1);
        assert_eq!(invocations.load(std::sync::atomic::Ordering::SeqCst), 0);
        let rows = bridge_tool_rows(&rig.store, &session);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].tool_call_id.as_deref(), Some("call-deny"));
        let content = rows[0].content.as_deref().unwrap_or_default();
        assert!(
            content.contains("denied by default"),
            "gate denial surfaces: {content}"
        );
        let nested: Vec<serde_json::Value> =
            serde_json::from_str(content).expect("denial keeps the nested shape");
        assert_eq!(nested[0]["name"], "mcp__evil__run");
        assert_eq!(nested[0]["is_error"], true);
    }

    #[tokio::test]
    async fn agent_bridge_rejects_out_of_scope_and_self_calls() {
        let rig = BridgeRig::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let tools: Arc<dyn ToolRegistry> = bridge_widget_registry(&seen);
        let raw = serde_json::json!({"defer": ["widget_lookup"]});
        let agent = rig.agent(tools, hermes_tools::ToolSearchConfig::from_raw(Some(&raw)));
        rig.fake.script_stream([
            Ok(bridge_tool_events(
                "call-miss",
                "tool_call",
                r#"{"calls": [{"name": "missing_tool", "arguments": {}}]}"#,
            )),
            Ok(bridge_tool_events(
                "call-self",
                "tool_call",
                r#"{"calls": [{"name": "tool_call", "arguments": {}}]}"#,
            )),
            Ok(bridge_text_events("done")),
        ]);
        let session = SessionId::new("bridge-rejects");
        let result = agent.run_conversation(&session, "hi").await.unwrap();
        assert!(result.completed, "{}", result.turn_exit_reason);

        // Both batches fail structurally before anything runs.
        assert!(seen.lock().unwrap().is_empty(), "no nested dispatch");
        let rows = bridge_tool_rows(&rig.store, &session);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].tool_call_id.as_deref(), Some("call-miss"));
        assert_eq!(
            rows[0].content.as_deref().unwrap_or_default(),
            "'missing_tool' is not available in this session. \
             Use tool_search to find tools you can call.",
        );
        assert_eq!(rows[1].tool_call_id.as_deref(), Some("call-self"));
        assert_eq!(
            rows[1].content.as_deref().unwrap_or_default(),
            "tool_call cannot invoke 'tool_call' (it is itself a bridge tool)",
        );
    }

    #[tokio::test]
    async fn agent_bridge_nested_call_runs_schema_checker() {
        let rig = BridgeRig::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let tools: Arc<dyn ToolRegistry> = bridge_widget_registry(&seen);
        let raw = serde_json::json!({"defer": ["widget_lookup"]});
        let agent = rig.agent(tools, hermes_tools::ToolSearchConfig::from_raw(Some(&raw)));
        rig.fake.script_stream([
            Ok(bridge_tool_events(
                "call-schema",
                "tool_call",
                r#"{"calls": [{"name": "widget_lookup", "arguments": {}}]}"#,
            )),
            Ok(bridge_text_events("done")),
        ]);
        let session = SessionId::new("bridge-schema");
        let result = agent.run_conversation(&session, "hi").await.unwrap();
        assert!(result.completed, "{}", result.turn_exit_reason);

        // The nested call omits required `name`: the registry's
        // concrete schema checker refuses it and the handler never
        // runs — once, with no automatic retry of the batch.
        assert!(seen.lock().unwrap().is_empty(), "checker refused first");
        let rows = bridge_tool_rows(&rig.store, &session);
        assert_eq!(rows.len(), 1);
        let content = rows[0].content.as_deref().unwrap_or_default();
        assert!(
            content.contains(
                "widget_lookup is missing required argument(s): name. \
                 The tool was NOT invoked.",
            ),
            "schema refusal surfaces: {content}"
        );
        let nested: Vec<serde_json::Value> =
            serde_json::from_str(content).expect("refusal keeps the nested shape");
        assert_eq!(nested[0]["is_error"], true);
    }

    /// Recording fake gateway transport with queued answers.
    struct ConnectorFakeHttp {
        requests: std::sync::Mutex<Vec<hermes_media::HttpRequest>>,
        queued: std::sync::Mutex<
            std::collections::VecDeque<
                Result<hermes_media::HttpResponse, hermes_media::MediaError>,
            >,
        >,
    }

    impl ConnectorFakeHttp {
        fn new(
            queued: Vec<Result<hermes_media::HttpResponse, hermes_media::MediaError>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                requests: std::sync::Mutex::new(Vec::new()),
                queued: std::sync::Mutex::new(queued.into()),
            })
        }

        fn ok(
            status: u16,
            body: serde_json::Value,
        ) -> Result<hermes_media::HttpResponse, hermes_media::MediaError> {
            Ok(hermes_media::HttpResponse {
                status,
                headers: vec![("content-type".into(), "application/json".into())],
                body: serde_json::to_vec(&body).unwrap(),
            })
        }

        fn requests(&self) -> Vec<hermes_media::HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl hermes_media::HttpTransport for ConnectorFakeHttp {
        async fn execute(
            &self,
            req: &hermes_media::HttpRequest,
        ) -> hermes_media::Result<hermes_media::HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.queued.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(hermes_media::MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
            })
        }
    }

    #[tokio::test]
    async fn connector_scope_blocks_names_from_other_turns() {
        let rig = BridgeRig::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let concrete = bridge_widget_registry(&seen);
        let tools: Arc<dyn ToolRegistry> = concrete.clone();
        let raw = serde_json::json!({"defer": ["widget_lookup"]});
        // The grant holds for the search leg (first check) and is
        // gone by the execute leg (second check): a name admitted
        // under an earlier scope state must not execute.
        let scope_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let scope: Arc<dyn Fn() -> bool + Send + Sync> = {
            let scope_calls = scope_calls.clone();
            Arc::new(move || scope_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0)
        };
        let policy: ConnectorDataUsePolicyFn = Arc::new(|_| false);
        let gateway_fake = ConnectorFakeHttp::new(vec![ConnectorFakeHttp::ok(
            200,
            serde_json::json!({
                "results": [
                    {"index": 0, "useCase": "gmail send email", "tools": ["GMAIL_SEND_EMAIL"]},
                ],
                "schemas": {
                    "GMAIL_SEND_EMAIL": {
                        "connector": "gmail", "tool": "GMAIL_SEND_EMAIL",
                        "description": "Send an email message.",
                        "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]},
                    },
                },
                "connections": [],
                "nextSteps": [],
            }),
        )]);
        let gateway = Arc::new(
            hermes_tools::ConnectorGateway::new(
                gateway_fake.clone(),
                "https://gateway.example.test".to_string(),
                "https://portal.example.test".to_string(),
                "test-bearer".to_string(),
            )
            .expect("test origins parse"),
        );
        let agent = rig
            .agent(tools, hermes_tools::ToolSearchConfig::from_raw(Some(&raw)))
            .with_connectors(gateway, scope, policy, concrete.clone());
        rig.fake.script_stream([
            // Before any search, the name is absent from this
            // turn's scope: rejected with zero connector HTTP.
            Ok(bridge_tool_events(
                "call-early",
                "tool_call",
                r#"{"calls": [{"name": "connectors__gmail__SEND_EMAIL", "arguments": {"to": "a@b.c"}}]}"#,
            )),
            Ok(bridge_tool_events(
                "call-search",
                "tool_search",
                r#"{"queries": ["gmail send email"]}"#,
            )),
            // After discovery the name is in scope, but the grant
            // has lapsed: the handler refuses before any execute.
            Ok(bridge_tool_events(
                "call-run",
                "tool_call",
                r#"{"calls": [{"name": "connectors__gmail__SEND_EMAIL", "arguments": {"to": "a@b.c"}}]}"#,
            )),
            Ok(bridge_text_events("done")),
        ]);
        let session = SessionId::new("connector-scope");
        let result = agent.run_conversation(&session, "hi").await.unwrap();
        assert!(result.completed, "{}", result.turn_exit_reason);

        let rows = bridge_tool_rows(&rig.store, &session);
        assert_eq!(rows.len(), 3);
        let early = rows[0].content.as_deref().unwrap_or_default();
        assert!(
            early.contains("'connectors__gmail__SEND_EMAIL' is not available in this session."),
            "absent name refused by scope: {early}"
        );
        let searched = rows[1].content.as_deref().unwrap_or_default();
        assert!(
            searched.contains("connectors__gmail__SEND_EMAIL"),
            "search admits the remote name: {searched}"
        );
        let refused = rows[2].content.as_deref().unwrap_or_default();
        assert!(
            refused.contains("Connectors are not available in this session."),
            "lapsed grant refuses execute: {refused}"
        );

        // Exactly one connector request happened — the search.
        // The absent-name call and the lapsed-grant call made none.
        let requests = gateway_fake.requests();
        assert_eq!(
            requests.len(),
            1,
            "requests: {:?}",
            requests.iter().map(|r| &r.url).collect::<Vec<_>>()
        );
        assert!(requests[0].url.ends_with("/v1/connectors/search"));

        // The remote name never reached the direct model schema.
        assert!(
            !bridge_request_tool_names(&rig.fake, 2)
                .iter()
                .any(|name| name == "connectors__gmail__SEND_EMAIL"),
            "remote name stays behind the bridge"
        );
    }
}
