//! Conversation turn loop (Wave 1 skeleton).
//!
//! Mirrors the one-turn flow of Python `agent/conversation_loop.py`
//! `run_conversation` at skeleton fidelity:
//!
//! 1. **Persist before execute.** `ensure_session` + the user message
//!    `append_messages` batch land *before* the first model call; after a
//!    tool-calling response, the assistant tool-call row is appended before
//!    any tool dispatch, and tool results are appended before the next
//!    model call. `SessionPort::append_messages` returning `Ok` is the
//!    durability fence (see `hermes-contracts`).
//! 2. **Budget gate.** Each iteration consumes one [`IterationBudget`]
//!    unit and respects `max_iterations`; an armed one-shot grace call
//!    bypasses the gate exactly once. Exhaustion exits with
//!    `budget_exhausted`.
//! 3. **Model call.** Streaming is preferred; a stream failure falls back
//!    to `complete` within the same attempt. Transport errors retry up to
//!    `max_retries` (spent on [`TurnRetryState`]) then fail the turn with
//!    `all_retries_exhausted_no_response`.
//! 4. **Tools.** Tool calls dispatch through the `ToolRegistry` contract;
//!    a dispatch error becomes the tool result content instead of failing
//!    the turn. The loop then iterates for the next model call.
//! 5. **Interrupt.** The [`CancellationToken`] is checked at every
//!    iteration boundary and before every API attempt; cancellation exits
//!    with `interrupted`, preserving everything already persisted.
//!
//! Deliberately not yet (Wave 2): context compression / restart handling,
//! provider fallback ladder and credential recovery (the `TurnRetryState`
//! restart flags exist as data), empty-response guards, system-prompt
//! building (sibling `hermes-context`). The working transcript is seeded
//! from `SessionPort::load_messages` so multi-turn history flows through
//! the store, and tool definitions come from `ToolRegistry::list`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId, SessionPort, ToolCall,
    ToolRegistry,
};
use hermes_llm::{NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport};
use tokio_util::sync::CancellationToken;

use crate::budget::IterationBudget;
use crate::error::AgentResult;
use crate::result::{
    REASON_ALL_RETRIES_EXHAUSTED, REASON_BUDGET_EXHAUSTED, REASON_OUTER_LOOP_ERROR_BOUND,
    REASON_SESSION_PERSISTENCE_FAILED, REASON_TEXT_RESPONSE, TurnResult,
};
use crate::retry::TurnRetryState;

/// Python `_MAX_OUTER_LOOP_ERRORS`: repeated hard errors cap the loop.
pub const DEFAULT_MAX_OUTER_ERRORS: usize = 8;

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
        }
    }
}

/// Conversation agent: one turn loop over frozen transport/session/tool ports.
pub struct Agent {
    transport: Arc<dyn Transport>,
    session: Arc<dyn SessionPort>,
    tools: Arc<dyn ToolRegistry>,
    budget: IterationBudget,
    cancel: CancellationToken,
    config: AgentConfig,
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
            tools,
            budget,
            cancel: CancellationToken::new(),
            config,
        }
    }

    /// Builder: replace the cancellation token (e.g. one shared with a
    /// transport/session wrapper that fires it mid-turn).
    pub fn with_cancel_token(mut self, token: CancellationToken) -> Self {
        self.cancel = token;
        self
    }

    /// Clone of this agent's cancellation token.
    pub fn cancel_token(&self) -> CancellationToken {
        self.cancel.clone()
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
    /// completion, budget exhaustion, interrupt, retry exhaustion,
    /// mid-turn persistence failure — is a typed [`TurnResult`].
    pub async fn run_conversation(
        &self,
        session_id: &SessionId,
        user_message: &str,
    ) -> AgentResult<TurnResult> {
        // Persist-before-execute fence: session row + user message are
        // durable before the first model call below.
        self.session
            .ensure_session(EnsureSessionRequest {
                session_id: session_id.clone(),
                source: self.config.source.clone(),
                parent_session_id: None,
                model: Some(self.config.model.clone()),
                user_id: None,
                session_key: None,
            })
            .await?;
        self.session
            .append_messages(AppendMessagesRequest {
                session_id: session_id.clone(),
                messages: vec![user_record(user_message)],
            })
            .await?;

        // Build context from the durable transcript (includes the user row
        // just appended). A load failure falls back to the just-appended
        // user message only — Wave 1 skeleton; system-prompt/context
        // building belongs to hermes-context.
        let mut messages: Vec<serde_json::Value> =
            match self.session.load_messages(session_id).await {
                Ok(records) if !records.is_empty() => records.iter().map(record_to_json).collect(),
                _ => vec![user_json(user_message)],
            };
        let tools_for_api: Vec<serde_json::Value> = self
            .tools
            .list()
            .iter()
            .map(|spec| serde_json::to_value(spec.clone()).unwrap_or(serde_json::Value::Null))
            .collect();

        let mut api_calls = 0usize;
        let mut outer_errors = 0usize;
        let mut last_assistant_text: Option<String> = None;

        loop {
            // Iteration-boundary interrupt check.
            if self.cancel.is_cancelled() {
                return Ok(TurnResult::interrupted(
                    last_assistant_text.clone(),
                    api_calls,
                    messages.len(),
                ));
            }
            if !self.consume_iteration(api_calls) {
                return Ok(TurnResult {
                    final_response: last_assistant_text.clone(),
                    api_calls,
                    completed: false,
                    failed: false,
                    interrupted: false,
                    turn_exit_reason: REASON_BUDGET_EXHAUSTED.to_owned(),
                    messages_len: messages.len(),
                });
            }

            // One API call with its transport-retry loop. `api_calls`
            // counts every attempt (Python: 1 original + retries).
            let mut retry = TurnRetryState::new(self.config.max_retries);
            let response = loop {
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
                };
                match self.call_model(&req).await {
                    Ok(response) => break response,
                    Err(err) => {
                        if !retry.should_retry() {
                            return Ok(TurnResult::failed(
                                err.to_string(),
                                api_calls,
                                REASON_ALL_RETRIES_EXHAUSTED,
                                messages.len(),
                            ));
                        }
                        retry.record_retry();
                    }
                }
            };

            if response.tool_calls.is_empty() {
                // Final text: persist the assistant row, then complete.
                if !response.text.is_empty() {
                    last_assistant_text = Some(response.text.clone());
                    messages.push(assistant_text_json(&response.text));
                    if let Err(err) = self
                        .append_record(session_id, assistant_text_record(&response.text))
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
                }
                return Ok(TurnResult {
                    final_response: if response.text.is_empty() {
                        None
                    } else {
                        Some(response.text.clone())
                    },
                    api_calls,
                    completed: true,
                    failed: false,
                    interrupted: false,
                    turn_exit_reason: REASON_TEXT_RESPONSE.to_owned(),
                    messages_len: messages.len(),
                });
            }

            // Tool round: persist the assistant tool-call row BEFORE any
            // dispatch (persist-before-execute), then execute, then persist
            // all tool results as one batch before the next model call.
            if !response.text.is_empty() {
                last_assistant_text = Some(response.text.clone());
            }
            messages.push(assistant_tool_calls_json(&response));
            if let Err(err) = self
                .append_record(session_id, assistant_tool_calls_record(&response))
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

            let mut tool_records: Vec<MessageRecord> =
                Vec::with_capacity(response.tool_calls.len());
            for call in &response.tool_calls {
                let content = match self
                    .tools
                    .dispatch(ToolCall {
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    })
                    .await
                {
                    Ok(value) => value_to_content(&value),
                    Err(err) => err.to_string(),
                };
                tool_records.push(MessageRecord {
                    role: "tool".to_owned(),
                    content: Some(content.clone()),
                    tool_name: Some(call.name.clone()),
                    tool_calls: None,
                    tool_call_id: Some(call.id.clone()),
                    timestamp: now_epoch_secs(),
                    message_uid: None,
                });
                messages.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": content,
                }));
            }
            if let Err(err) = self
                .session
                .append_messages(AppendMessagesRequest {
                    session_id: session_id.clone(),
                    messages: tool_records,
                })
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

    /// Stream-preferred model call with `complete` fallback on stream error.
    async fn call_model(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, hermes_llm::TransportError> {
        if self.config.stream {
            match self.transport.stream(req).await {
                Ok(events) => Ok(accumulate_events(events)),
                Err(stream_err) => match self.transport.complete(req).await {
                    Ok(response) => Ok(response),
                    Err(_) => Err(stream_err),
                },
            }
        } else {
            self.transport.complete(req).await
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
        TurnResult {
            final_response: partial_response.or_else(|| Some(err.to_string())),
            api_calls,
            completed: false,
            failed: true,
            interrupted: false,
            turn_exit_reason: reason.to_owned(),
            messages_len,
        }
    }
}

/// Epoch-seconds timestamp for durable message rows (Python store uses REAL).
fn now_epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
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

fn assistant_text_json(text: &str) -> serde_json::Value {
    serde_json::json!({"role": "assistant", "content": text})
}

fn tool_calls_value(response: &NormalizedResponse) -> serde_json::Value {
    serde_json::Value::Array(
        response
            .tool_calls
            .iter()
            .map(|call| {
                serde_json::json!({
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                })
            })
            .collect(),
    )
}

fn assistant_tool_calls_record(response: &NormalizedResponse) -> MessageRecord {
    MessageRecord {
        role: "assistant".to_owned(),
        content: if response.text.is_empty() {
            None
        } else {
            Some(response.text.clone())
        },
        tool_name: None,
        tool_calls: Some(tool_calls_value(response)),
        tool_call_id: None,
        timestamp: now_epoch_secs(),
        message_uid: None,
    }
}

fn assistant_tool_calls_json(response: &NormalizedResponse) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".to_owned(), serde_json::json!("assistant"));
    obj.insert(
        "content".to_owned(),
        if response.text.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::json!(response.text)
        },
    );
    obj.insert("tool_calls".to_owned(), tool_calls_value(response));
    serde_json::Value::Object(obj)
}

/// Durable record → working-transcript JSON (inverse of the row builders).
fn record_to_json(record: &MessageRecord) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("role".to_owned(), serde_json::json!(record.role));
    if let Some(content) = &record.content {
        obj.insert("content".to_owned(), serde_json::json!(content));
    }
    if let Some(tool_calls) = &record.tool_calls {
        obj.insert("tool_calls".to_owned(), tool_calls.clone());
    }
    if let Some(tool_call_id) = &record.tool_call_id {
        obj.insert("tool_call_id".to_owned(), serde_json::json!(tool_call_id));
    }
    if let Some(tool_name) = &record.tool_name {
        obj.insert("name".to_owned(), serde_json::json!(tool_name));
    }
    serde_json::Value::Object(obj)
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
    let mut text = String::new();
    let mut calls: Vec<ToolCallReq> = Vec::new();
    let mut fragments: HashMap<String, String> = HashMap::new();
    let mut finish_reason: Option<String> = None;
    for event in events {
        match event {
            NormalizedEvent::TextDelta(delta) => text.push_str(&delta),
            NormalizedEvent::ToolCallStarted { id, name } => {
                calls.push(ToolCallReq {
                    id,
                    name,
                    arguments: serde_json::Value::Null,
                });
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
    NormalizedResponse {
        text,
        tool_calls: calls,
        finish_reason,
        usage: None,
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
}
