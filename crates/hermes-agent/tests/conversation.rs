//! Core turn-loop cases ported in shape from Python
//! `tests/agent/test_run_agent_conversation.py` (text completion, tool
//! round then final text, retry counting) plus the W1-C contract cases
//! (budget exhaustion, interrupt between iterations, persist-before-call
//! ordering). All collaborators are in-memory fakes: the stub
//! `FakeTransport`, a recording `SessionPort`, and an echo `ToolRegistry`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use hermes_agent::{Agent, AgentConfig, CancellationToken, TurnObserver};
use hermes_contracts::{
    AppendMessagesRequest, ContractsError, ContractsResult, EnsureSessionRequest, MessageRecord,
    SessionId, SessionPort, SessionRecord, ToolCall, ToolRegistry, ToolSpec,
};
use hermes_llm::{
    FakeTransport, NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport,
    TransportError,
};

/// In-memory `SessionPort` fake with optional shared ordering log and an
/// injectable append failure on a chosen 1-based append call.
struct FakeSessionPort {
    log: Option<Arc<Mutex<Vec<String>>>>,
    messages: Mutex<Vec<MessageRecord>>,
    ensured: Mutex<HashSet<SessionId>>,
    append_calls: AtomicUsize,
    fail_on_append_call: Option<usize>,
}

impl FakeSessionPort {
    fn new() -> Self {
        Self {
            log: None,
            messages: Mutex::new(Vec::new()),
            ensured: Mutex::new(HashSet::new()),
            append_calls: AtomicUsize::new(0),
            fail_on_append_call: None,
        }
    }

    fn with_shared_log(log: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            log: Some(log),
            ..Self::new()
        }
    }

    fn failing_on_append_call(call: usize) -> Self {
        Self {
            fail_on_append_call: Some(call),
            ..Self::new()
        }
    }

    fn stored(&self) -> Vec<MessageRecord> {
        self.messages.lock().unwrap().clone()
    }

    fn roles(&self) -> Vec<String> {
        self.stored().iter().map(|r| r.role.clone()).collect()
    }
}

#[async_trait::async_trait]
impl SessionPort for FakeSessionPort {
    async fn ensure_session(
        &self,
        request: EnsureSessionRequest,
    ) -> ContractsResult<SessionRecord> {
        if let Some(log) = &self.log {
            log.lock().unwrap().push("session:ensure".into());
        }
        let created = self
            .ensured
            .lock()
            .unwrap()
            .insert(request.session_id.clone());
        Ok(SessionRecord {
            session_id: request.session_id,
            source: request.source,
            parent_session_id: request.parent_session_id,
            created,
        })
    }

    async fn append_messages(&self, request: AppendMessagesRequest) -> ContractsResult<usize> {
        let call = self.append_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if self.fail_on_append_call == Some(call) {
            return Err(ContractsError::Backend("injected append failure".into()));
        }
        if let Some(log) = &self.log {
            log.lock().unwrap().push("session:append".into());
        }
        let count = request.messages.len();
        self.messages.lock().unwrap().extend(request.messages);
        Ok(count)
    }

    async fn load_messages(&self, _session_id: &SessionId) -> ContractsResult<Vec<MessageRecord>> {
        Ok(self.messages.lock().unwrap().clone())
    }
}

/// Echo-only `ToolRegistry` fake recording every dispatch.
struct FakeRegistry {
    log: Option<Arc<Mutex<Vec<String>>>>,
    tools: Mutex<HashMap<String, ToolSpec>>,
    calls: Mutex<Vec<ToolCall>>,
}

impl FakeRegistry {
    fn echo(log: Option<Arc<Mutex<Vec<String>>>>) -> Self {
        let mut tools = HashMap::new();
        tools.insert(
            "echo".to_owned(),
            ToolSpec {
                name: "echo".into(),
                description: "echo arguments back".into(),
                parameters: serde_json::json!({"type": "object"}),
            },
        );
        Self {
            log,
            tools: Mutex::new(tools),
            calls: Mutex::new(Vec::new()),
        }
    }

    fn dispatch_calls(&self) -> Vec<ToolCall> {
        self.calls.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl ToolRegistry for FakeRegistry {
    fn register(&self, spec: ToolSpec) -> ContractsResult<()> {
        self.tools.lock().unwrap().insert(spec.name.clone(), spec);
        Ok(())
    }

    fn list(&self) -> Vec<ToolSpec> {
        self.tools.lock().unwrap().values().cloned().collect()
    }

    fn describe(&self, name: &str) -> Option<ToolSpec> {
        self.tools.lock().unwrap().get(name).cloned()
    }

    async fn dispatch(&self, call: ToolCall) -> ContractsResult<serde_json::Value> {
        if let Some(log) = &self.log {
            log.lock().unwrap().push("tool:dispatch".into());
        }
        self.calls.lock().unwrap().push(call.clone());
        if !self.tools.lock().unwrap().contains_key(&call.name) {
            return Err(ContractsError::NotFound {
                kind: "tool",
                id: call.name,
            });
        }
        Ok(serde_json::json!({"echo": call.arguments}))
    }
}

/// Transport wrapper that cancels the turn token after its first successful
/// call, so the interrupt lands between iterations.
struct CancelAfterFirst {
    inner: Arc<FakeTransport>,
    token: CancellationToken,
    fired: AtomicBool,
}

impl CancelAfterFirst {
    fn maybe_cancel(&self) {
        if !self.fired.swap(true, Ordering::SeqCst) {
            self.token.cancel();
        }
    }
}

#[async_trait::async_trait]
impl Transport for CancelAfterFirst {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        let out = self.inner.complete(req).await;
        if out.is_ok() {
            self.maybe_cancel();
        }
        out
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let out = self.inner.stream(req).await;
        if out.is_ok() {
            self.maybe_cancel();
        }
        out
    }
}

fn text_events(text: &str) -> Vec<NormalizedEvent> {
    vec![
        NormalizedEvent::TextDelta(text.to_owned()),
        NormalizedEvent::Finish {
            reason: Some("stop".into()),
        },
    ]
}

fn tool_call_events(id: &str, name: &str, args_json: &str) -> Vec<NormalizedEvent> {
    vec![
        NormalizedEvent::ToolCallStarted {
            id: id.to_owned(),
            name: name.to_owned(),
        },
        NormalizedEvent::ToolCallArgsDelta {
            id: id.to_owned(),
            fragment: args_json.to_owned(),
        },
        NormalizedEvent::Finish {
            reason: Some("tool_calls".into()),
        },
    ]
}

fn make_agent(
    transport: Arc<dyn Transport>,
    session: Arc<FakeSessionPort>,
    registry: Arc<FakeRegistry>,
    config: AgentConfig,
) -> Agent {
    Agent::new(transport, session, registry, config)
}

#[tokio::test]
async fn text_turn_completes_and_persists_user_and_assistant() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([Ok(text_events("Hello"))]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-text"), "hi there")
        .await
        .unwrap();

    assert!(result.completed);
    assert!(!result.failed);
    assert!(!result.interrupted);
    assert_eq!(result.final_response.as_deref(), Some("Hello"));
    assert_eq!(result.api_calls, 1);
    assert_eq!(result.turn_exit_reason, "text_response");
    assert_eq!(result.messages_len, 2);
    let stored = session.stored();
    assert_eq!(session.roles(), ["user", "assistant"]);
    assert_eq!(stored[0].content.as_deref(), Some("hi there"));
    assert_eq!(stored[1].content.as_deref(), Some("Hello"));
}

/// Records the tools array of the first request it receives.
struct CapturingTransport {
    tools: Mutex<Vec<serde_json::Value>>,
}

#[async_trait::async_trait]
impl Transport for CapturingTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        *self.tools.lock().unwrap() = req.tools.clone();
        Ok(NormalizedResponse {
            text: "ok".to_owned(),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_owned()),
            usage: None,
        })
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let response = self.complete(req).await?;
        Ok(vec![
            NormalizedEvent::TextDelta(response.text),
            NormalizedEvent::Finish {
                reason: response.finish_reason,
            },
        ])
    }
}

#[tokio::test]
async fn request_tools_use_openai_function_shape() {
    // Regression: the agent serialized raw ToolSpecs, so OpenAI
    // rejected every turn with `Missing required parameter:
    // 'tools[0].type'`. Transports consume the OpenAI wrapper.
    let transport = Arc::new(CapturingTransport {
        tools: Mutex::new(Vec::new()),
    });
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport.clone(),
        session,
        registry,
        AgentConfig::new("fake-model"),
    );
    agent
        .run_conversation(&SessionId::new("s-tools"), "hi")
        .await
        .unwrap();
    let tools = transport.tools.lock().unwrap().clone();
    assert_eq!(
        tools,
        vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "echo",
                "description": "echo arguments back",
                "parameters": { "type": "object" },
            },
        })]
    );
}

/// Python `test_tool_calls_then_stop` shape: tool round, then final text,
/// `api_calls == 2`.
#[tokio::test]
async fn tool_round_executes_then_final_text() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(tool_call_events("c1", "echo", "{\"x\": 1}")),
        Ok(text_events("Done")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport.clone(),
        session.clone(),
        registry.clone(),
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-tool"), "search something")
        .await
        .unwrap();

    assert!(result.completed);
    assert_eq!(result.final_response.as_deref(), Some("Done"));
    assert_eq!(
        result.api_calls, 2,
        "one call for tools + one for final text"
    );
    assert_eq!(result.messages_len, 4);
    let calls = registry.dispatch_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "echo");
    assert_eq!(calls[0].arguments, serde_json::json!({"x": 1}));
    let stored = session.stored();
    assert_eq!(session.roles(), ["user", "assistant", "tool", "assistant"]);
    assert!(
        stored[1].tool_calls.is_some(),
        "assistant row carries tool_calls"
    );
    assert_eq!(stored[2].tool_call_id.as_deref(), Some("c1"));
    assert_eq!(stored[2].tool_name.as_deref(), Some("echo"));
    assert_eq!(
        stored[2].content.as_deref(),
        Some("{\"echo\":{\"x\":1}}"),
        "tool result persisted before the next model call"
    );
    // Second request must carry the tool result row.
    let requests = transport.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].messages.len(), 3);
    assert_eq!(requests[1].messages[2]["role"], "tool");
}

/// Records every observer callback as one string per call.
#[derive(Default)]
struct RecordingObserver {
    events: Mutex<Vec<String>>,
}

impl RecordingObserver {
    fn snapshot(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }
}

impl TurnObserver for RecordingObserver {
    fn on_text_delta(&self, fragment: &str) {
        self.events.lock().unwrap().push(format!("text:{fragment}"));
    }
    fn on_tool_call_start(&self, name: &str) {
        self.events.lock().unwrap().push(format!("start:{name}"));
    }
    fn on_tool_call_args(&self, name: &str, fragment: &str) {
        self.events
            .lock()
            .unwrap()
            .push(format!("args:{name}:{fragment}"));
    }
    fn on_tool_result(&self, name: &str, is_error: bool, preview: &str) {
        self.events
            .lock()
            .unwrap()
            .push(format!("result:{name}:{is_error}:{preview}"));
    }
}

#[tokio::test]
async fn observer_receives_stream_fragments_and_tool_result() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok({
            let mut events = vec![NormalizedEvent::TextDelta("Reading".into())];
            events.extend(tool_call_events("c9", "echo", "{\"x\": 2}"));
            events
        }),
        Ok(text_events("Done")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let recorder = Arc::new(RecordingObserver::default());
    let agent = make_agent(transport, session, registry, AgentConfig::new("fake-model"))
        .with_observer(recorder.clone());

    let result = agent
        .run_conversation(&SessionId::new("s-observe"), "go")
        .await
        .unwrap();
    assert!(result.completed);
    let events = recorder.snapshot();
    assert!(
        events.contains(&"text:Reading".to_owned()),
        "pre-tool text fragment: {events:?}"
    );
    assert!(events.contains(&"start:echo".to_owned()), "{events:?}");
    assert!(
        events.contains(&"args:echo:{\"x\": 2}".to_owned()),
        "args fragments forwarded under the call name: {events:?}"
    );
    assert!(
        events.iter().any(|e| e.starts_with("result:echo:false:")),
        "tool result emitted: {events:?}"
    );
    assert!(events.contains(&"text:Done".to_owned()), "{events:?}");
}

fn observed_text(events: &[String]) -> String {
    events
        .iter()
        .filter_map(|event| event.strip_prefix("text:"))
        .collect()
}

fn truncated_call_events(id: &str, name: &str, partial_args: &str) -> Vec<NormalizedEvent> {
    vec![
        NormalizedEvent::ToolCallStarted {
            id: id.to_owned(),
            name: name.to_owned(),
        },
        NormalizedEvent::ToolCallArgsDelta {
            id: id.to_owned(),
            fragment: partial_args.to_owned(),
        },
        NormalizedEvent::Finish {
            reason: Some("length".into()),
        },
    ]
}

#[tokio::test]
async fn truncated_tool_retry_dedupes_visible_prefix() {
    // Attempt 1 streams a visible prefix plus a truncated call
    // (Finish length): no dispatch, the same request is reissued.
    // Attempt 2 re-streams the prefix before the confirmed call:
    // the observer must see the prefix once, not twice.
    let transport = Arc::new(FakeTransport::new());
    let mut retry = vec![
        NormalizedEvent::TextDelta("Pré".into()),
        NormalizedEvent::TextDelta("face plus".into()),
    ];
    retry.extend(tool_call_events("c1", "echo", "{\"x\": 2}"));
    transport.script_stream([
        Ok({
            let mut events = vec![NormalizedEvent::TextDelta("Préface ".into())];
            events.extend(truncated_call_events("c1", "echo", "{\"x\":"));
            events
        }),
        Ok(retry),
        Ok(text_events("Done")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let recorder = Arc::new(RecordingObserver::default());
    let agent = make_agent(
        transport,
        session,
        registry.clone(),
        AgentConfig::new("fake-model"),
    )
    .with_observer(recorder.clone());

    let result = agent
        .run_conversation(&SessionId::new("s-truncated-dedupe"), "go")
        .await
        .unwrap();
    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("Done"));
    assert_eq!(registry.dispatch_calls().len(), 1);
    let events = recorder.snapshot();
    assert_eq!(observed_text(&events), "Préface plusDone");
    let result_pos = events
        .iter()
        .position(|e| e.starts_with("result:echo:false:"))
        .expect("tool result emitted");
    let done_pos = events
        .iter()
        .position(|e| e == "text:Done")
        .expect("final reply observed");
    assert!(result_pos < done_pos, "{events:?}");

    // Two retries: each attempt extends the suppressed prefix by
    // the fresh text it actually emitted.
    let transport = Arc::new(FakeTransport::new());
    let mut second = vec![NormalizedEvent::TextDelta("Préface and more".into())];
    second.extend(truncated_call_events("c1", "echo", "{\"x\":"));
    let mut third = vec![NormalizedEvent::TextDelta(
        "Préface and more, finally".into(),
    )];
    third.extend(tool_call_events("c1", "echo", "{\"x\": 2}"));
    transport.script_stream([
        Ok({
            let mut events = vec![NormalizedEvent::TextDelta("Préface ".into())];
            events.extend(truncated_call_events("c1", "echo", "{\"x\":"));
            events
        }),
        Ok(second),
        Ok(third),
        Ok(text_events("Fin")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let recorder = Arc::new(RecordingObserver::default());
    let agent = make_agent(
        transport,
        session,
        registry.clone(),
        AgentConfig::new("fake-model"),
    )
    .with_observer(recorder.clone());
    let result = agent
        .run_conversation(&SessionId::new("s-truncated-twice"), "go")
        .await
        .unwrap();
    assert!(result.completed, "{result:?}");
    assert_eq!(registry.dispatch_calls().len(), 1);
    assert_eq!(
        observed_text(&recorder.snapshot()),
        "Préface and more, finallyFin"
    );

    // Divergence: the retry rewords after a common prefix — only
    // the exact common leading scalars are suppressed.
    let transport = Arc::new(FakeTransport::new());
    let mut diverged = vec![NormalizedEvent::TextDelta("Préfecture!".into())];
    diverged.extend(tool_call_events("c1", "echo", "{\"x\": 2}"));
    transport.script_stream([
        Ok({
            let mut events = vec![NormalizedEvent::TextDelta("Préface ".into())];
            events.extend(truncated_call_events("c1", "echo", "{\"x\":"));
            events
        }),
        Ok(diverged),
        Ok(text_events("Done")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let recorder = Arc::new(RecordingObserver::default());
    let agent = make_agent(
        transport,
        session,
        registry.clone(),
        AgentConfig::new("fake-model"),
    )
    .with_observer(recorder.clone());
    let result = agent
        .run_conversation(&SessionId::new("s-truncated-diverged"), "go")
        .await
        .unwrap();
    assert!(result.completed, "{result:?}");
    assert_eq!(registry.dispatch_calls().len(), 1);
    assert_eq!(observed_text(&recorder.snapshot()), "Préface ecture!Done");

    // Complete-body retry: the non-streaming burst seam dedupes too.
    let transport = Arc::new(FakeTransport::new());
    transport.script_complete([
        Ok(NormalizedResponse {
            text: "Préface ".into(),
            tool_calls: vec![hermes_llm::ToolCallReq {
                id: "c1".into(),
                name: "echo".into(),
                arguments: serde_json::Value::Null,
            }],
            finish_reason: Some("length".into()),
            usage: None,
        }),
        Ok(NormalizedResponse {
            text: "Préface plus".into(),
            tool_calls: vec![hermes_llm::ToolCallReq {
                id: "c1".into(),
                name: "echo".into(),
                arguments: serde_json::json!({"x": 2}),
            }],
            finish_reason: Some("tool_calls".into()),
            usage: None,
        }),
        Ok(NormalizedResponse {
            text: "Done".into(),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".into()),
            usage: None,
        }),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let recorder = Arc::new(RecordingObserver::default());
    let mut config = AgentConfig::new("fake-model");
    config.stream = false;
    let agent =
        make_agent(transport, session, registry.clone(), config).with_observer(recorder.clone());
    let result = agent
        .run_conversation(&SessionId::new("s-truncated-complete"), "go")
        .await
        .unwrap();
    assert!(result.completed, "{result:?}");
    assert_eq!(registry.dispatch_calls().len(), 1);
    assert_eq!(observed_text(&recorder.snapshot()), "Préface plusDone");
}

#[tokio::test]
async fn budget_exhausted_stops_tool_loop() {
    let transport = Arc::new(FakeTransport::new());
    // A stream that always asks for tools would loop forever unbounded.
    transport.script_stream([Ok(tool_call_events("c1", "echo", "{}"))]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let mut config = AgentConfig::new("fake-model");
    config.budget_total = 1;
    let agent = make_agent(transport, session.clone(), registry, config);

    let result = agent
        .run_conversation(&SessionId::new("s-budget"), "loop forever")
        .await
        .unwrap();

    assert!(!result.completed);
    assert!(!result.failed);
    assert!(!result.interrupted);
    assert_eq!(result.turn_exit_reason, "budget_exhausted");
    assert_eq!(result.api_calls, 1);
    assert_eq!(result.final_response, None);
    assert_eq!(session.roles(), ["user", "assistant", "tool"]);
}

#[tokio::test]
async fn grace_call_allows_exactly_one_more_iteration() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(tool_call_events("c1", "echo", "{}")),
        Ok(text_events("recovered")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let mut config = AgentConfig::new("fake-model");
    config.budget_total = 1;
    let agent = make_agent(transport, session.clone(), registry, config);
    agent.arm_grace_call();

    let result = agent
        .run_conversation(&SessionId::new("s-grace"), "need grace")
        .await
        .unwrap();

    assert!(result.completed, "grace iteration reaches final text");
    assert_eq!(result.final_response.as_deref(), Some("recovered"));
    assert_eq!(result.api_calls, 2);
    assert!(!agent.iteration_budget().grace_armed(), "grace spent once");
}

#[tokio::test]
async fn interrupt_between_iterations_preserves_partial() {
    let token = CancellationToken::new();
    let inner = Arc::new(FakeTransport::new());
    inner.script_stream([
        Ok(tool_call_events("c1", "echo", "{}")),
        Ok(text_events("never reached")),
    ]);
    let transport: Arc<dyn Transport> = Arc::new(CancelAfterFirst {
        inner,
        token: token.clone(),
        fired: AtomicBool::new(false),
    });
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    )
    .with_cancel_token(token);

    let result = agent
        .run_conversation(&SessionId::new("s-interrupt"), "do a tool thing")
        .await
        .unwrap();

    assert!(result.interrupted);
    assert!(!result.completed);
    assert!(!result.failed);
    assert_eq!(result.turn_exit_reason, "interrupted");
    assert_eq!(result.api_calls, 1);
    assert_eq!(
        session.roles(),
        ["user", "assistant", "tool"],
        "partial turn (tool round) stays persisted"
    );
}

#[tokio::test]
async fn pre_cancelled_token_interrupts_without_api_call() {
    let token = CancellationToken::new();
    token.cancel();
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([Ok(text_events("unreachable"))]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport.clone(),
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    )
    .with_cancel_token(token);

    let result = agent
        .run_conversation(&SessionId::new("s-precancel"), "hello")
        .await
        .unwrap();

    assert!(result.interrupted);
    assert_eq!(result.turn_exit_reason, "interrupted");
    assert_eq!(result.api_calls, 0);
    assert_eq!(transport.call_count(), 0, "model never called");
    assert_eq!(
        session.roles(),
        ["user"],
        "accepted user row still persisted"
    );
}

#[tokio::test]
async fn retry_then_success_counts_attempts() {
    let transport = Arc::new(FakeTransport::new());
    // Attempt 1: stream errs, complete fallback errs. Attempt 2: stream ok.
    // FakeTransport has ONE FIFO queue, so script in consumption order:
    // stream-err, complete-err, stream-ok.
    transport.script_stream([Err(TransportError::Transport("boom".into()))]);
    transport.script_complete([Err(TransportError::Transport("boom-2".into()))]);
    transport.script_stream([Ok(text_events("recovered"))]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(transport, session, registry, AgentConfig::new("fake-model"));

    let result = agent
        .run_conversation(&SessionId::new("s-retry"), "answer me")
        .await
        .unwrap();

    assert!(result.completed);
    assert_eq!(result.final_response.as_deref(), Some("recovered"));
    assert_eq!(
        result.api_calls, 2,
        "Python api_calls: 1 original + 1 retry"
    );
}

#[tokio::test]
async fn retry_exhausted_fails_turn() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Err(TransportError::Provider("down".into())),
        Err(TransportError::Provider("down".into())),
        Err(TransportError::Provider("down".into())),
        Err(TransportError::Provider("down".into())),
    ]);
    transport.script_complete([
        Err(TransportError::Provider("down".into())),
        Err(TransportError::Provider("down".into())),
        Err(TransportError::Provider("down".into())),
        Err(TransportError::Provider("down".into())),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-exhausted"), "answer me")
        .await
        .unwrap();

    assert!(result.failed);
    assert!(!result.completed);
    assert_eq!(result.turn_exit_reason, "all_retries_exhausted_no_response");
    assert_eq!(result.api_calls, 4, "1 original + max_retries=3 retries");
    assert_eq!(session.roles(), ["user"]);
}

#[tokio::test]
async fn append_before_call_and_before_dispatch_ordering() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let transport = Arc::new(FakeTransport::with_shared_log(log.clone()));
    transport.script_stream([
        Ok(tool_call_events("c1", "echo", "{}")),
        Ok(text_events("Done")),
    ]);
    let session = Arc::new(FakeSessionPort::with_shared_log(log.clone()));
    let registry = Arc::new(FakeRegistry::echo(Some(log.clone())));
    let agent = make_agent(transport, session, registry, AgentConfig::new("fake-model"));

    let result = agent
        .run_conversation(&SessionId::new("s-order"), "search something")
        .await
        .unwrap();
    assert!(result.completed);

    assert_eq!(
        *log.lock().unwrap(),
        [
            "session:ensure",
            "session:append",   // user row durable BEFORE first model call
            "transport:stream", // first model call
            "session:append",   // assistant tool-call row BEFORE dispatch
            "tool:dispatch",    // execution
            "session:append",   // tool results BEFORE next model call
            "transport:stream", // second model call
            "session:append",   // final assistant row
        ],
        "persist-before-execute ordering across the whole turn"
    );
}

#[tokio::test]
async fn mid_turn_append_failure_fails_turn_preserving_partial() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([Ok(text_events("Hello"))]);
    // Append call 1 = user row (ok); call 2 = assistant row (injected failure).
    let session = Arc::new(FakeSessionPort::failing_on_append_call(2));
    let registry = Arc::new(FakeRegistry::echo(None));
    let agent = make_agent(
        transport,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-persist"), "hi")
        .await
        .unwrap();

    assert!(result.failed);
    assert!(!result.completed);
    assert_eq!(result.turn_exit_reason, "session_persistence_failed");
    assert_eq!(result.api_calls, 1);
    assert_eq!(session.roles(), ["user"], "no partial assistant row landed");
}

#[tokio::test]
async fn complete_path_when_stream_disabled() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_complete([Ok(NormalizedResponse::text("via complete"))]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo(None));
    let mut config = AgentConfig::new("fake-model");
    config.stream = false;
    let agent = make_agent(transport.clone(), session.clone(), registry, config);

    let result = agent
        .run_conversation(&SessionId::new("s-complete"), "hi")
        .await
        .unwrap();

    assert!(result.completed);
    assert_eq!(result.final_response.as_deref(), Some("via complete"));
    assert_eq!(result.api_calls, 1);
    assert_eq!(transport.requests().len(), 1);
    assert!(!transport.requests()[0].stream);
}

// Exercise the production encoders at the agent's transport boundary,
// while scripting only the provider's responses.
type EncodeRequest = fn(&NormalizedRequest, bool) -> Result<serde_json::Value, TransportError>;

struct RecordingWire {
    encode: EncodeRequest,
    responses: FakeTransport,
    requests: Mutex<Vec<serde_json::Value>>,
    reasoning: Vec<serde_json::Value>,
}

#[async_trait::async_trait]
impl Transport for RecordingWire {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        let body = (self.encode)(req, false)?;
        self.requests.lock().unwrap().push(body);
        self.responses.complete(req).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn hermes_llm::EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        let response = self.complete(req).await?;
        if !response.tool_calls.is_empty()
            && let Some(observer) = observer
        {
            observer.on_response_metadata(None, &self.reasoning);
        }
        Ok(response)
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let body = (self.encode)(req, true)?;
        self.requests.lock().unwrap().push(body);
        self.responses.stream(req).await
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn hermes_llm::EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let events = self.stream(req).await?;
        if let Some(observer) = observer {
            for event in &events {
                observer.on_event(event);
            }
            if events
                .iter()
                .any(|event| matches!(event, NormalizedEvent::ToolCallStarted { .. }))
            {
                observer.on_response_metadata(None, &self.reasoning);
            }
        }
        Ok(events)
    }
}

mod provider_tool_wire {
    use super::*;
    use hermes_llm::{
        AnthropicConfig, AnthropicTransport, CodexConfig, CodexTransport, OpenAiChatConfig,
        OpenAiChatTransport, ToolCallReq,
    };
    use serde_json::{Value, json};

    const URL: &str = "https://example.invalid/v1";

    #[derive(Default)]
    struct Exchanges {
        pending: HashMap<String, Value>,
        finished: HashMap<String, (Value, String)>,
    }

    impl Exchanges {
        fn call(&mut self, id: &Value, name: &Value, args: Value) {
            let id = string(id);
            assert!(!id.is_empty() && !self.finished.contains_key(id), "{id}");
            assert_eq!(name, "echo");
            assert!(args.is_object(), "{args}");
            assert!(self.pending.insert(id.to_owned(), args).is_none(), "{id}");
        }

        fn result(&mut self, id: &Value, output: &Value) {
            let id = string(id);
            let args = self
                .pending
                .remove(id)
                .unwrap_or_else(|| panic!("orphan result {id}"));
            assert!(
                self.finished
                    .insert(id.to_owned(), (args, string(output).to_owned()))
                    .is_none()
            );
        }

        fn end_batch(&self) {
            assert!(
                self.pending.is_empty(),
                "unanswered calls: {:?}",
                self.pending
            );
        }

        fn assert_result(&self, id: &str, args: Value, output: &str) {
            assert_eq!(self.finished.get(id), Some(&(args, output.to_owned())));
        }
    }

    fn string(value: &Value) -> &str {
        value
            .as_str()
            .unwrap_or_else(|| panic!("expected a string: {value}"))
    }

    fn fields(value: &Value, required: &[&str], optional: &[&str]) {
        let obj = value.as_object().unwrap();
        for field in required {
            assert!(obj.contains_key(*field), "missing {field}: {value}");
        }
        for field in obj.keys() {
            assert!(
                required.contains(&field.as_str()) || optional.contains(&field.as_str()),
                "unexpected {field}: {value}"
            );
        }
    }

    fn function_definition(function: &Value, parameters: &str, optional: &[&str]) {
        fields(function, &["name", "description", parameters], optional);
        assert_eq!(function["name"], "echo");
        string(&function["description"]);
        assert_eq!(function[parameters]["type"], "object");
    }

    // https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
    fn validate_chat(body: &Value) -> Exchanges {
        fields(
            body,
            &["model", "stream", "messages", "tools"],
            &["stream_options"],
        );
        let definition = &body["tools"][0];
        fields(definition, &["type", "function"], &[]);
        assert_eq!(definition["type"], "function");
        function_definition(&definition["function"], "parameters", &[]);

        let mut history = Exchanges::default();
        for message in body["messages"].as_array().unwrap() {
            if message["role"] == "tool" {
                fields(message, &["role", "tool_call_id", "content"], &[]);
                history.result(&message["tool_call_id"], &message["content"]);
            } else {
                history.end_batch();
                match string(&message["role"]) {
                    "assistant" if message.get("tool_calls").is_some() => {
                        fields(message, &["role", "tool_calls"], &["content"]);
                        let calls = message["tool_calls"].as_array().unwrap();
                        assert!(!calls.is_empty());
                        for call in calls {
                            fields(call, &["id", "type", "function"], &[]);
                            assert_eq!(call["type"], "function");
                            let function = &call["function"];
                            fields(function, &["name", "arguments"], &[]);
                            let args =
                                serde_json::from_str(string(&function["arguments"])).unwrap();
                            history.call(&call["id"], &function["name"], args);
                        }
                    }
                    "user" | "assistant" => {
                        fields(message, &["role", "content"], &[]);
                        string(&message["content"]);
                    }
                    role => panic!("unexpected role {role}"),
                }
            }
        }
        history.end_batch();
        history
    }

    // https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
    fn validate_anthropic(body: &Value) -> Exchanges {
        fields(
            body,
            &["model", "max_tokens", "messages", "tools"],
            &["stream"],
        );
        assert!(body["max_tokens"].as_u64().is_some_and(|max| max > 0));
        function_definition(&body["tools"][0], "input_schema", &[]);

        let mut history = Exchanges::default();
        let mut previous_role = None;
        for message in body["messages"].as_array().unwrap() {
            fields(message, &["role", "content"], &[]);
            let role = string(&message["role"]);
            assert!(matches!(role, "user" | "assistant"));
            assert_ne!(previous_role, Some(role));
            previous_role = Some(role);
            let Some(blocks) = message["content"].as_array() else {
                history.end_batch();
                string(&message["content"]);
                continue;
            };
            assert!(!blocks.is_empty());
            let mut saw_text = false;
            if role == "assistant" {
                history.end_batch();
            }
            for block in blocks {
                match string(&block["type"]) {
                    "tool_use" => {
                        assert_eq!(role, "assistant");
                        fields(block, &["type", "id", "name", "input"], &[]);
                        history.call(&block["id"], &block["name"], block["input"].clone());
                    }
                    "tool_result" => {
                        assert_eq!(role, "user");
                        assert!(!saw_text, "results must precede text in the user message");
                        fields(block, &["type", "tool_use_id", "content"], &["is_error"]);
                        assert!(block.get("is_error").is_none_or(Value::is_boolean));
                        history.result(&block["tool_use_id"], &block["content"]);
                    }
                    "text" => {
                        fields(block, &["type", "text"], &[]);
                        string(&block["text"]);
                        saw_text = true;
                    }
                    kind => panic!("unexpected content block {kind}"),
                }
            }
            if role == "user" {
                history.end_batch();
            }
        }
        history.end_batch();
        history
    }

    // https://developers.openai.com/api/docs/guides/migrate-to-responses
    fn validate_responses(body: &Value) -> Exchanges {
        fields(
            body,
            &[
                "model",
                "input",
                "store",
                "tools",
                "tool_choice",
                "parallel_tool_calls",
            ],
            &["instructions", "stream", "reasoning", "include"],
        );
        if body["model"] == "gpt-6-luna" {
            assert!(body.get("instructions").is_none());
        } else {
            string(&body["instructions"]);
        }
        assert_eq!(body["store"], false);
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["parallel_tool_calls"], true);
        let definition = &body["tools"][0];
        function_definition(definition, "parameters", &["type", "strict"]);
        assert_eq!(definition["type"], "function");
        assert!(definition["strict"].is_boolean());

        let mut history = Exchanges::default();
        for item in body["input"].as_array().unwrap() {
            match string(&item["type"]) {
                "function_call" => {
                    fields(item, &["type", "call_id", "name", "arguments"], &[]);
                    let args = serde_json::from_str(string(&item["arguments"])).unwrap();
                    history.call(&item["call_id"], &item["name"], args);
                }
                "function_call_output" => {
                    fields(item, &["type", "call_id", "output"], &[]);
                    history.result(&item["call_id"], &item["output"]);
                }
                "reasoning" => {
                    fields(item, &["type", "summary", "encrypted_content"], &[]);
                    assert_eq!(item["summary"], json!([]));
                    assert_eq!(item["encrypted_content"], "opaque-fixture");
                }
                "message" => {
                    history.end_batch();
                    fields(item, &["type", "role", "content"], &[]);
                    assert!(matches!(string(&item["role"]), "user" | "assistant"));
                    string(&item["content"]);
                }
                kind => panic!("unexpected input item {kind}"),
            }
        }
        history.end_batch();
        history
    }

    async fn exercise(model: &str, encode: EncodeRequest, validate: fn(&Value) -> Exchanges) {
        let direct_openai = model.starts_with("openai/");
        let wire_model = model.strip_prefix("openai/").unwrap_or(model);
        for stream in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let session = Arc::new(
                hermes_store::StoreHolder::open_own_db(&dir.path().join("state.db")).unwrap(),
            );
            let sid = SessionId::new("legacy-flat-history");
            session
                .ensure_session(EnsureSessionRequest {
                    session_id: sid.clone(),
                    source: "test".to_owned(),
                    parent_session_id: None,
                    model: Some(model.to_owned()),
                    user_id: None,
                    session_key: None,
                })
                .await
                .unwrap();
            let record =
                |role: &str, content: Option<&str>, calls, id: Option<&str>| MessageRecord {
                    role: role.to_owned(),
                    content: content.map(str::to_owned),
                    tool_name: (role == "tool").then(|| "echo".to_owned()),
                    tool_calls: calls,
                    tool_call_id: id.map(str::to_owned),
                    timestamp: 0.0,
                    message_uid: None,
                };
            let legacy_calls = json!([
                {"id": "call_stored", "name": "echo", "arguments": {"old": true}},
                {"id": "call_missing", "name": "echo", "arguments": null},
                {"id": "a.b", "name": "echo", "arguments": {"which": "dot"}},
                {"id": "a_b", "name": "echo", "arguments": {"which": "underscore"}},
                {"id": "duplicate", "name": "echo", "arguments": {"which": "first"}},
                {"id": "duplicate", "name": "echo", "arguments": {"which": "second"}},
                {"id": "", "name": "echo", "arguments": {"which": "blank"}},
                {"name": "echo", "arguments": {"which": "missing"}},
            ]);
            session
                .append_messages(AppendMessagesRequest {
                    session_id: sid.clone(),
                    messages: vec![
                        record("user", Some("Earlier turn"), None, None),
                        record("assistant", None, Some(legacy_calls.clone()), None),
                        record("tool", Some("stored result"), None, Some("call_stored")),
                        record("tool", Some("orphaned result"), None, Some("call_orphan")),
                        record("tool", Some("underscore result"), None, Some("a_b")),
                        record("tool", Some("dot result"), None, Some("a.b")),
                        record("tool", Some("first result"), None, Some("duplicate")),
                        record("tool", Some("second result"), None, Some("duplicate")),
                        record("tool", Some("blank result"), None, Some("")),
                        record("tool", Some("missing result"), None, None),
                    ],
                })
                .await
                .unwrap();

            let responses = FakeTransport::new();
            if stream {
                responses.script_stream([
                    Ok(tool_call_events("call_live", "echo", r#"{"x":1}"#)),
                    Ok(text_events("Done")),
                ]);
            } else {
                responses.script_complete([
                    Ok(NormalizedResponse {
                        text: String::new(),
                        tool_calls: vec![ToolCallReq {
                            id: "call_live".to_owned(),
                            name: "echo".to_owned(),
                            arguments: json!({"x": 1}),
                        }],
                        finish_reason: Some("tool_calls".to_owned()),
                        usage: None,
                    }),
                    Ok(NormalizedResponse::text("Done")),
                ]);
            }
            let wire = Arc::new(RecordingWire {
                encode,
                responses,
                requests: Mutex::new(Vec::new()),
                reasoning: if direct_openai {
                    vec![json!({
                        "type": "reasoning", "summary": [], "encrypted_content": "opaque-fixture",
                        "id": "rs_fixture", "_issuer_kind": "api.openai.com", "_issuer_model": wire_model,
                    })]
                } else {
                    vec![]
                },
            });
            let registry = Arc::new(FakeRegistry::echo(None));
            let mut config = AgentConfig::new(model);
            config.stream = stream;
            if direct_openai {
                config.reasoning_effort = Some("high".to_owned());
            }
            let transport: Arc<dyn Transport> = if direct_openai {
                Arc::new(
                    hermes_providers::PoolTransport::new(vec![hermes_providers::PoolEntry::new(
                        "openai",
                        wire.clone(),
                    )])
                    .unwrap(),
                )
            } else {
                wire.clone()
            };
            let agent = Agent::new(transport, session.clone(), registry.clone(), config);
            let result = agent.run_conversation(&sid, "Continue").await.unwrap();
            assert!(result.completed, "{result:?}");
            assert_eq!(result.final_response.as_deref(), Some("Done"));
            assert_eq!(
                registry.dispatch_calls().len(),
                1,
                "only the new tool executes"
            );

            {
                let requests = wire.requests.lock().unwrap();
                assert_eq!(requests.len(), 2);
                for (index, body) in requests.iter().enumerate() {
                    assert_eq!(body["model"], wire_model);
                    assert_eq!(body["stream"].as_bool().unwrap_or(false), stream);
                    if direct_openai {
                        assert_eq!(
                            body["reasoning"],
                            json!({"effort": "high", "summary": "auto"})
                        );
                        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
                        let input = body["input"].as_array().unwrap();
                        let reasoning = input.iter().position(|item| item["type"] == "reasoning");
                        if index == 0 {
                            assert!(reasoning.is_none());
                        } else {
                            let position = reasoning.expect("the follow-up replays reasoning");
                            assert_eq!(input[position + 1]["call_id"], "call_live");
                            assert_eq!(input[position + 2]["type"], "function_call_output");
                            assert_eq!(input[position + 2]["call_id"], "call_live");
                        }
                    }
                    let history = validate(body);
                    assert_eq!(history.finished.len(), 8 + index);
                    for which in ["dot", "underscore", "first", "second", "blank", "missing"] {
                        assert!(
                            history.finished.values().any(|(args, result)| {
                                *args == json!({"which": which})
                                    && *result == format!("{which} result")
                            }),
                            "wrong replay result for {which}"
                        );
                    }
                    history.assert_result("call_stored", json!({"old": true}), "stored result");
                    let (args, output) = &history.finished["call_missing"];
                    assert_eq!(*args, json!({}));
                    assert!(
                        output.contains("outcome is unknown") && output.contains("may have run"),
                        "{output}"
                    );
                    if index == 1 {
                        history.assert_result("call_live", json!({"x": 1}), r#"{"echo":{"x":1}}"#);
                    }
                }
            }

            let stored = session.load_messages(&sid).await.unwrap();
            assert_eq!(stored[1].tool_calls.as_ref(), Some(&legacy_calls));
            assert_eq!(
                stored[11].tool_calls,
                Some(json!([{"id": "call_live", "name": "echo", "arguments": {"x": 1}}]))
            );
            assert_eq!(stored[12].tool_name.as_deref(), Some("echo"));
        }
    }

    fn recorded_wire(encode: EncodeRequest) -> Arc<RecordingWire> {
        Arc::new(RecordingWire {
            encode,
            responses: FakeTransport::new(),
            requests: Mutex::new(Vec::new()),
            reasoning: Vec::new(),
        })
    }

    fn encode_chat(req: &NormalizedRequest, stream: bool) -> Result<Value, TransportError> {
        OpenAiChatTransport::new(OpenAiChatConfig::new(URL, None, None)).build_body(req, stream)
    }

    fn encode_messages(req: &NormalizedRequest, stream: bool) -> Result<Value, TransportError> {
        AnthropicTransport::new(AnthropicConfig::new(URL, None, None)).build_body(req, stream)
    }

    #[tokio::test]
    async fn streamed_duplicate_blank_and_late_ids_keep_arguments_per_slot() {
        let fixture = concat!(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"repeat","function":{"name":"echo","arguments":"{\"x\":"}},{"index":1,"id":"repeat","function":{"name":"echo","arguments":"{\"x\":"}},{"index":2,"function":{"name":"echo","arguments":"{\"x\":"}},{"index":3,"function":{"arguments":"{\"x\":"}}]}}]}"#,
            "\n\n",
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":3,"id":"late","function":{"name":"echo","arguments":"4}"}},{"index":2,"function":{"arguments":"3}"}},{"index":1,"function":{"arguments":"2}"}},{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}"#,
            "\n\n",
            "data: [DONE]\n\n",
        );
        let mut accumulator = hermes_llm::SseAccumulator::new();
        let mut events = accumulator.push_bytes(fixture.as_bytes());
        events.extend(accumulator.finish());
        let wire = recorded_wire(encode_chat);
        wire.responses
            .script_stream([Ok(events), Ok(text_events("Done"))]);
        let registry = Arc::new(FakeRegistry::echo(None));
        let agent = Agent::new(
            wire.clone(),
            Arc::new(FakeSessionPort::new()),
            registry.clone(),
            AgentConfig::new("gpt-4o"),
        );
        let result = agent
            .run_conversation(&SessionId::new("streamed-ids"), "Run four tools")
            .await
            .unwrap();
        assert!(result.completed, "{result:?}");
        let args: Vec<_> = registry
            .dispatch_calls()
            .into_iter()
            .map(|call| call.arguments)
            .collect();
        assert_eq!(args, (1..=4).map(|x| json!({"x": x})).collect::<Vec<_>>());
        let requests = wire.requests.lock().unwrap();
        let history = validate_chat(&requests[1]);
        assert_eq!(history.finished.len(), 4);
        for x in 1..=4 {
            assert!(history.finished.values().any(|(args, output)| {
                *args == json!({"x": x})
                    && serde_json::from_str::<Value>(output).unwrap() == json!({"echo": {"x": x}})
            }));
        }
    }

    #[tokio::test]
    async fn completed_result_is_durable_while_next_tool_is_in_flight() {
        struct BlockingSecond {
            reached: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl ToolRegistry for BlockingSecond {
            fn register(&self, _: ToolSpec) -> ContractsResult<()> {
                unreachable!("test registry has a fixed tool list")
            }
            fn list(&self) -> Vec<ToolSpec> {
                FakeRegistry::echo(None).list()
            }
            fn describe(&self, name: &str) -> Option<ToolSpec> {
                FakeRegistry::echo(None).describe(name)
            }
            async fn dispatch(&self, call: ToolCall) -> ContractsResult<Value> {
                if call.arguments["x"] == 2 {
                    self.reached.notify_one();
                    return std::future::pending().await;
                }
                Ok(json!({"echo": call.arguments}))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("state.db");
        let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
        let sid = SessionId::new("interrupted-tool-batch");
        let wire = recorded_wire(encode_messages);
        wire.responses.script_complete([Ok(NormalizedResponse {
            text: String::new(),
            tool_calls: (1..=2)
                .map(|x| ToolCallReq {
                    id: format!("call_{x}"),
                    name: "echo".to_owned(),
                    arguments: json!({"x": x}),
                })
                .collect(),
            finish_reason: Some("tool_calls".to_owned()),
            usage: None,
        })]);
        let registry = Arc::new(BlockingSecond {
            reached: tokio::sync::Notify::new(),
        });
        let mut config = AgentConfig::new("claude-sonnet-4-5");
        config.stream = false;
        let agent = Agent::new(wire, session, registry.clone(), config.clone());
        {
            let turn = agent.run_conversation(&sid, "Run both tools");
            tokio::pin!(turn);
            tokio::select! {
                result = &mut turn => panic!("second tool should still be in flight: {result:?}"),
                () = registry.reached.notified() => {}
            }
            // Dropping the turn future models a run budget or runner loss.
        }
        drop(agent);

        let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
        let records = session.load_messages(&sid).await.unwrap();
        assert_eq!(records.len(), 3);
        assert_eq!(records[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(records[2].content.as_deref(), Some(r#"{"echo":{"x":1}}"#));
        let wire = recorded_wire(encode_messages);
        wire.responses
            .script_complete([Ok(NormalizedResponse::text("Resumed"))]);
        let registry = Arc::new(FakeRegistry::echo(None));
        let agent = Agent::new(wire.clone(), session, registry.clone(), config);
        let result = agent
            .run_conversation(&sid, "What happened?")
            .await
            .unwrap();
        assert!(result.completed, "{result:?}");
        assert!(registry.dispatch_calls().is_empty());
        let requests = wire.requests.lock().unwrap();
        let history = validate_anthropic(&requests[0]);
        history.assert_result("call_1", json!({"x": 1}), r#"{"echo":{"x":1}}"#);
        let (_, output) = &history.finished["call_2"];
        assert!(output.contains("outcome is unknown") && output.contains("may have run"));
        assert_eq!(requests[0]["messages"][2]["content"][1]["is_error"], true);
        assert_eq!(
            requests[0]["messages"][2]["content"][2]["text"],
            "What happened?"
        );
    }

    #[tokio::test]
    async fn overflow_with_one_large_tool_batch_shortens_results_and_retries() {
        let calls = (1..=4)
            .map(|x| json!({"id": format!("call_{x}"), "name": "echo", "arguments": {"x": x}}))
            .collect::<Vec<_>>();
        let long_result = "héllo ".repeat(4_096);
        let mut rows = vec![
            MessageRecord {
                role: "user".to_owned(),
                content: Some("Earlier request".to_owned()),
                tool_name: None,
                tool_calls: None,
                tool_call_id: None,
                timestamp: 0.0,
                message_uid: None,
            },
            MessageRecord {
                role: "assistant".to_owned(),
                content: None,
                tool_name: None,
                tool_calls: Some(json!(calls)),
                tool_call_id: None,
                timestamp: 0.0,
                message_uid: None,
            },
        ];
        rows.extend((1..=4).map(|x| MessageRecord {
            role: "tool".to_owned(),
            content: Some(long_result.clone()),
            tool_name: Some("echo".to_owned()),
            tool_calls: None,
            tool_call_id: Some(format!("call_{x}")),
            timestamp: 0.0,
            message_uid: None,
        }));
        let session = Arc::new(FakeSessionPort::new());
        let sid = SessionId::new("large-tool-batch");
        session
            .append_messages(AppendMessagesRequest {
                session_id: sid.clone(),
                messages: rows,
            })
            .await
            .unwrap();
        let wire = recorded_wire(encode_chat);
        wire.responses.script_complete([
            Err(TransportError::Provider(
                "HTTP 400: context_length_exceeded".into(),
            )),
            Ok(NormalizedResponse::text("Recovered")),
        ]);
        let mut config = AgentConfig::new("gpt-4o");
        config.stream = false;
        config.compact_head = 2;
        config.compact_tail = 4;
        let agent = Agent::new(
            wire.clone(),
            session.clone(),
            Arc::new(FakeRegistry::echo(None)),
            config,
        );
        let result = agent
            .run_conversation(&sid, "Latest request")
            .await
            .unwrap();
        assert!(result.completed, "{result:?}");
        let requests = wire.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        let before = validate_chat(&requests[0]);
        let after = validate_chat(&requests[1]);
        assert_eq!(after.finished.len(), 4);
        for (id, (args, original)) in before.finished {
            let (replayed_args, shortened) = &after.finished[&id];
            assert_eq!(*replayed_args, args);
            assert!(shortened.len() <= original.len() / 2);
            assert!(shortened.contains("shortened for context"));
        }
        assert_eq!(requests[1]["messages"][6]["content"], "Latest request");
        assert_eq!(
            session.stored()[2].content.as_deref(),
            Some(long_result.as_str())
        );
    }

    enum Provider {
        Chat(&'static str),
        Messages(&'static str),
        Responses(&'static str),
    }

    struct ProviderFixture {
        provider: Provider,
        replies: Mutex<std::collections::VecDeque<Value>>,
        requests: Mutex<Vec<Value>>,
    }

    impl ProviderFixture {
        fn new(provider: Provider, replies: impl IntoIterator<Item = Value>) -> Arc<Self> {
            Arc::new(Self {
                provider,
                replies: Mutex::new(replies.into_iter().collect()),
                requests: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait::async_trait]
    impl Transport for ProviderFixture {
        async fn complete(
            &self,
            req: &NormalizedRequest,
        ) -> Result<NormalizedResponse, TransportError> {
            self.complete_observed(req, None).await
        }

        async fn complete_observed(
            &self,
            req: &NormalizedRequest,
            observer: Option<&dyn hermes_llm::EventObserver>,
        ) -> Result<NormalizedResponse, TransportError> {
            let reply = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected model call");
            let (body, response) = match self.provider {
                Provider::Chat(url) => {
                    let transport =
                        OpenAiChatTransport::new(OpenAiChatConfig::new(url, None, None));
                    let body = transport.build_body(req, false)?;
                    let response =
                        transport.parse_response(string(&body["model"]), &reply, observer)?;
                    (body, response)
                }
                Provider::Messages(url) => {
                    let transport = AnthropicTransport::new(AnthropicConfig::new(url, None, None));
                    let body = transport.build_body(req, false)?;
                    let response =
                        transport.parse_response(string(&body["model"]), &reply, observer)?;
                    (body, response)
                }
                Provider::Responses(url) => {
                    let transport = CodexTransport::new(CodexConfig::new(url, None, None));
                    let (body, aliases) = transport.build_wire(req, false)?;
                    let response = transport.parse_response(
                        string(&body["model"]),
                        &reply,
                        &aliases,
                        observer,
                    )?;
                    (body, response)
                }
            };
            self.requests.lock().unwrap().push(body);
            Ok(response)
        }

        async fn stream(
            &self,
            _: &NormalizedRequest,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            panic!("fixture expects non-streaming requests")
        }
    }

    // Network-free framing fixtures use the same incremental wire decoders
    // as the live transports, including their terminal frames and usage.
    struct StreamFixture {
        provider: Provider,
        replies: Mutex<std::collections::VecDeque<String>>,
        requests: Mutex<Vec<NormalizedRequest>>,
        complete_calls: AtomicUsize,
    }

    impl StreamFixture {
        fn new(provider: Provider, replies: impl IntoIterator<Item = String>) -> Arc<Self> {
            Arc::new(Self {
                provider,
                replies: Mutex::new(replies.into_iter().collect()),
                requests: Mutex::new(Vec::new()),
                complete_calls: AtomicUsize::new(0),
            })
        }
    }

    #[async_trait::async_trait]
    impl Transport for StreamFixture {
        async fn complete(
            &self,
            _: &NormalizedRequest,
        ) -> Result<NormalizedResponse, TransportError> {
            self.complete_calls.fetch_add(1, Ordering::SeqCst);
            Ok(NormalizedResponse::text("non-streaming fallback"))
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
            observer: Option<&dyn hermes_llm::EventObserver>,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            self.requests.lock().unwrap().push(req.clone());
            let frames = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected stream");
            let (events, usage, error, mut codex_decoder) = match self.provider {
                Provider::Chat(_) => {
                    let mut decoder = hermes_llm::SseAccumulator::new();
                    let mut events = decoder.push_bytes(frames.as_bytes());
                    events.extend(decoder.finish());
                    (
                        events,
                        decoder.usage().cloned(),
                        decoder.stream_error().map(str::to_owned),
                        None,
                    )
                }
                Provider::Messages(_) => {
                    let mut decoder = hermes_llm::AnthropicStreamAccumulator::new();
                    let mut events = decoder.push_bytes(frames.as_bytes());
                    events.extend(decoder.finish());
                    (
                        events,
                        decoder.usage().cloned(),
                        decoder.stream_error().map(str::to_owned),
                        None,
                    )
                }
                Provider::Responses(_) => {
                    let mut decoder = hermes_llm::CodexStreamAccumulator::new(HashMap::new());
                    decoder.enable_reasoning_capture();
                    let mut events = decoder.push_bytes(frames.as_bytes());
                    events.extend(decoder.finish());
                    let usage = decoder.usage().cloned();
                    let error = decoder.stream_error().map(str::to_owned);
                    (events, usage, error, Some(decoder))
                }
            };
            if let Some(observer) = observer {
                for event in &events {
                    observer.on_event(event);
                }
                if error.is_none() {
                    match (&self.provider, codex_decoder.as_mut()) {
                        (Provider::Responses(url), Some(decoder)) => {
                            CodexTransport::new(CodexConfig::new(*url, None, None))
                                .publish_accumulated_metadata(observer, &req.model, decoder);
                        }
                        _ => observer.on_response_metadata(usage.as_ref(), &[]),
                    }
                }
            }
            match error {
                Some(error) => Err(TransportError::Provider(error)),
                None => Ok(events),
            }
        }
    }

    fn sse(frames: impl IntoIterator<Item = Value>) -> String {
        frames
            .into_iter()
            .map(|frame| format!("data: {frame}\n\n"))
            .collect()
    }

    fn responses_tool_item(arguments: &str, status: &str) -> Value {
        json!({
            "type": "function_call", "id": "fc_echo", "call_id": "call_echo",
            "name": "echo", "arguments": arguments, "status": status,
        })
    }

    fn responses_text_frame(text: &str) -> Value {
        json!({"type": "response.output_text.delta", "delta": text})
    }

    #[tokio::test]
    async fn provider_streams_do_not_dispatch_unfinished_tool_rounds() {
        let announced = json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": responses_tool_item("", "in_progress"),
        });
        let complete = json!({
            "type": "response.output_item.done", "output_index": 0,
            "item": responses_tool_item("{}", "completed"),
        });
        let anthropic_announcement = json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type":"tool_use", "id":"toolu_echo", "name":"echo", "input":{}},
        });
        let anthropic_tool_finish =
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"}});
        let chat_announcement = json!({"choices":[{"delta":{"tool_calls":[{
            "index":0, "id":"call_echo", "function":{"name":"echo","arguments":"{\"x\":"}
        }]}}]});
        let cases = [
            (Provider::Responses(URL), sse([announced.clone()])),
            (
                Provider::Responses(URL),
                sse([
                    announced.clone(),
                    complete.clone(),
                    json!({"type":"response.incomplete","response":{
                        "status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}
                    }}),
                ]),
            ),
            (
                Provider::Responses(URL),
                sse([
                    announced,
                    json!({"type":"response.completed","response":{"status":"completed"}}),
                ]),
            ),
            (
                Provider::Messages(URL),
                sse([
                    anthropic_announcement.clone(),
                    anthropic_tool_finish.clone(),
                    json!({"type":"message_stop"}),
                ]),
            ),
            (
                Provider::Messages(URL),
                sse([
                    anthropic_announcement,
                    json!({"type":"content_block_stop","index":0}),
                    anthropic_tool_finish,
                ]),
            ),
            (Provider::Chat(URL), sse([chat_announcement.clone()])),
            (
                Provider::Chat(URL),
                sse([
                    chat_announcement,
                    json!({"choices":[{"finish_reason":"tool_calls"}]}),
                ]),
            ),
        ];
        for (provider, reply) in cases {
            let wire = StreamFixture::new(provider, [reply]);
            let session = Arc::new(FakeSessionPort::new());
            let mut config = AgentConfig::new("fixture");
            config.max_length_continuations = 0;
            let result = make_agent(
                wire.clone(),
                session.clone(),
                Arc::new(FakeRegistry::echo(None)),
                config,
            )
            .run_conversation(&SessionId::new("truncated-tool"), "Run echo.")
            .await
            .unwrap();
            assert!(result.failed, "{result:?}");
            assert_eq!(result.turn_exit_reason, hermes_agent::REASON_TRUNCATED);
            assert_eq!(wire.complete_calls.load(Ordering::SeqCst), 0);
            assert_eq!(session.roles(), ["user"]);
        }
    }

    #[tokio::test]
    async fn provider_complete_bodies_do_not_dispatch_unfinished_tool_rounds() {
        let cases = [
            (
                Provider::Responses(URL),
                json!({
                    "status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},
                    "output":[responses_tool_item("{}", "completed")]
                }),
            ),
            (
                Provider::Responses(URL),
                json!({
                    "status":"completed","output":[responses_tool_item("{", "in_progress"),
                        responses_tool_item("{}", "completed")]
                }),
            ),
            (
                Provider::Messages(URL),
                json!({"stop_reason":"max_tokens","content":[{
                    "type":"tool_use","id":"toolu_echo","name":"echo","input":{}
                }]}),
            ),
            (
                Provider::Chat(URL),
                json!({"choices":[{"finish_reason":"length","message":{
                    "tool_calls":[{"id":"call_echo","function":{"name":"echo","arguments":"{}"}}]
                }}]}),
            ),
        ];
        for (provider, reply) in cases {
            let wire = ProviderFixture::new(provider, [reply]);
            let session = Arc::new(FakeSessionPort::new());
            let mut config = AgentConfig::new("fixture");
            config.stream = false;
            config.max_length_continuations = 0;
            let result = make_agent(
                wire,
                session.clone(),
                Arc::new(FakeRegistry::echo(None)),
                config,
            )
            .run_conversation(&SessionId::new("truncated-tool"), "Run echo.")
            .await
            .unwrap();
            assert_eq!(result.turn_exit_reason, hermes_agent::REASON_TRUNCATED);
            assert_eq!(session.roles(), ["user"]);
        }
    }

    #[tokio::test]
    async fn chat_relays_may_finish_a_complete_tool_round_with_stop_or_nothing() {
        let call = |arguments: &str| {
            json!([{"index":0,"id":"call_echo","type":"function",
                "function":{"name":"echo","arguments":arguments}}])
        };
        for (arguments, finish) in [
            ("{\"x\":1}", json!("stop")),
            ("", json!("stop")),
            ("{\"x\":1}", Value::Null),
            // Malformed, but not cut off: the tool reports it and the model corrects it.
            ("{'x': 1}", json!("tool_calls")),
        ] {
            let frames = sse([
                json!({"choices":[{"delta":{"tool_calls":call(arguments)}}]}),
                json!({"choices":[{"delta":{},"finish_reason":finish}]}),
            ]) + "data: [DONE]\n\n";
            let done =
                sse([json!({"choices":[{"delta":{"content":"Done."},"finish_reason":"stop"}]})]);
            let wire = StreamFixture::new(Provider::Chat(URL), [frames, done]);
            let session = Arc::new(FakeSessionPort::new());
            let result = make_agent(
                wire,
                session.clone(),
                Arc::new(FakeRegistry::echo(None)),
                AgentConfig::new("fixture"),
            )
            .run_conversation(&SessionId::new("relay-stream"), "Run echo.")
            .await
            .unwrap();
            assert!(result.completed, "{arguments} {finish}: {result:?}");
            assert_eq!(session.roles(), ["user", "assistant", "tool", "assistant"]);

            let wire = ProviderFixture::new(
                Provider::Chat(URL),
                [
                    json!({"choices":[{"finish_reason":finish,
                        "message":{"tool_calls":call(arguments)}}]}),
                    chat_reply("Done."),
                ],
            );
            let session = Arc::new(FakeSessionPort::new());
            let result = offline_agent(wire, session.clone(), "fixture")
                .run_conversation(&SessionId::new("relay-complete"), "Run echo.")
                .await
                .unwrap();
            assert!(result.completed, "{arguments} {finish}: {result:?}");
            assert_eq!(session.roles(), ["user", "assistant", "tool", "assistant"]);
        }
    }

    #[tokio::test]
    async fn responses_output_cap_continues_the_nonstreaming_answer() {
        let wire = ProviderFixture::new(
            Provider::Responses(URL),
            [
                json!({"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},
                "output":[{"type":"message","status":"incomplete",
                    "content":[{"type":"output_text","text":"First part."}]}]}),
                responses_reply("Second part."),
            ],
        );
        let result = offline_agent(wire.clone(), Arc::new(FakeSessionPort::new()), "fixture")
            .run_conversation(&SessionId::new("capped-answer"), "Explain.")
            .await
            .unwrap();
        assert!(result.completed, "{result:?}");
        let text = result.final_response.unwrap();
        assert!(
            text.contains("First part.") && text.contains("Second part."),
            "{text}"
        );
        let requests = wire.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests[1]["input"].as_array().unwrap().iter().any(|item| {
            item["role"] == "assistant" && item["content"].to_string().contains("First part.")
        }));
    }

    #[tokio::test]
    async fn streaming_failure_preserves_visible_text_and_does_not_replay_the_request() {
        let wire = StreamFixture::new(
            Provider::Responses(URL),
            [
                sse([
                    responses_text_frame("Visible first part."),
                    json!({"type":"response.output_item.added","output_index":0,
                    "item":responses_tool_item("", "in_progress")}),
                    json!({"type":"response.failed","response":{
                        "status":"failed","error":{"message":"server error"}
                    }}),
                ]),
                sse([
                    responses_text_frame("Recovered answer."),
                    json!({"type":"response.completed","response":{"status":"completed"}}),
                ]),
            ],
        );
        let session = Arc::new(FakeSessionPort::new());
        let agent = make_agent(
            wire.clone(),
            session.clone(),
            Arc::new(FakeRegistry::echo(None)),
            AgentConfig::new("fixture"),
        );
        let result = agent
            .run_conversation(&SessionId::new("visible-partial"), "Explain.")
            .await
            .unwrap();
        assert!(result.completed, "{result:?}");
        assert_eq!(wire.complete_calls.load(Ordering::SeqCst), 0);
        assert_eq!(session.roles(), ["user", "assistant", "assistant"]);
        let requests = wire.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(
            requests[1]
                .messages
                .iter()
                .any(|row| { row["_partial"] == true && row["content"] == "Visible first part." })
        );
    }

    #[tokio::test]
    async fn streaming_responses_usage_accumulates_and_persists_across_tool_rounds() {
        let wire = StreamFixture::new(
            Provider::Responses(URL),
            [
                sse([json!({"type":"response.completed","response":{
                    "status":"completed","output":[responses_tool_item("{\"x\":1}", "completed")],
                    "usage":{"input_tokens":30,"output_tokens":7,"input_tokens_details":{"cached_tokens":10}}
                }})]),
                sse([
                    responses_text_frame("Done."),
                    json!({"type":"response.completed","response":{
                        "status":"completed","usage":{"input_tokens":50,"output_tokens":3,
                            "input_tokens_details":{"cached_tokens":15,"cache_write_tokens":4}}
                    }}),
                ]),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let store =
            Arc::new(hermes_store::StoreHolder::open_own_db(&dir.path().join("state.db")).unwrap());
        let agent = Agent::new(
            wire.clone(),
            store.clone(),
            Arc::new(FakeRegistry::echo(None)),
            AgentConfig::new("fixture"),
        )
        .with_usage_store(store.clone());
        let session_id = SessionId::new("response-usage");
        let result = agent
            .run_conversation(&session_id, "Use echo.")
            .await
            .unwrap();
        assert!(result.completed, "{result:?}");
        assert_eq!(wire.requests.lock().unwrap().len(), 2);
        assert_eq!(result.usage.total_tokens(), 90);
        let tokens = store.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, api_call_count
                 FROM sessions WHERE id = ?1", [session_id.as_str()],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?, row.get::<_, i64>(2)?,
                          row.get::<_, i64>(3)?, row.get::<_, i64>(4)?)),
            )?)
        }).unwrap();
        assert_eq!(tokens, (51, 10, 25, 4, 2));
    }

    fn offline_agent(
        transport: Arc<dyn Transport>,
        session: Arc<dyn SessionPort>,
        model: &str,
    ) -> Agent {
        let mut config = AgentConfig::new(model);
        config.stream = false;
        Agent::new(
            transport,
            session,
            Arc::new(FakeRegistry::echo(None)),
            config,
        )
    }

    fn chat_reply(text: &str) -> Value {
        json!({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})
    }

    #[tokio::test]
    async fn deepseek_stream_echoes_reasoning_and_pads_legacy_assistant_rows() {
        fn encode_deepseek(req: &NormalizedRequest, stream: bool) -> Result<Value, TransportError> {
            OpenAiChatTransport::new(OpenAiChatConfig::new(
                "https://api.deepseek.com/v1",
                None,
                None,
            ))
            .build_body(req, stream)
        }

        let fixture = concat!(
            r#"data: {"choices":[{"delta":{"reasoning_content":"Need "}}]}"#,
            "\n\n",
            r#"data: {"choices":[{"delta":{"reasoning_content":"a tool.","tool_calls":[{"index":0,"id":"call_a","function":{"name":"echo","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            "\n\n",
            "data: [DONE]\n\n",
        );
        let mut sse = hermes_llm::SseAccumulator::new();
        let mut events = sse.push_bytes(fixture.as_bytes());
        events.extend(sse.finish());
        let wire = recorded_wire(encode_deepseek);
        let dir = tempfile::tempdir().unwrap();
        let session =
            Arc::new(hermes_store::StoreHolder::open_own_db(&dir.path().join("state.db")).unwrap());
        let sid = SessionId::new("deepseek-reasoning");
        wire.responses
            .script_stream([Ok(text_events("Legacy answer"))]);
        let agent = Agent::new(
            wire.clone(),
            session.clone(),
            Arc::new(FakeRegistry::echo(None)),
            AgentConfig::new("deepseek-reasoner"),
        );
        assert!(
            agent
                .run_conversation(&sid, "First turn")
                .await
                .unwrap()
                .completed
        );
        wire.responses
            .script_stream([Ok(events), Ok(text_events("Done"))]);
        assert!(
            agent
                .run_conversation(&sid, "Use a tool")
                .await
                .unwrap()
                .completed
        );

        {
            let requests = wire.requests.lock().unwrap();
            assert_eq!(requests[1]["messages"][1]["reasoning_content"], " ");
            assert_eq!(
                requests[2]["messages"][3]["reasoning_content"],
                "Need a tool."
            );
            assert!(requests[2]["messages"][3]["content"].is_null());
            assert_eq!(requests[2]["messages"][4]["tool_call_id"], "call_a");
        }
        let stored = session.load_messages_with_reasoning(&sid).await.unwrap();
        assert_eq!(
            stored[3].reasoning.reasoning.as_deref(),
            Some("Need a tool.")
        );
    }

    #[tokio::test]
    async fn kimi_complete_echoes_reasoning_and_strict_route_strips_it() {
        let wire = ProviderFixture::new(
            Provider::Chat("https://api.moonshot.ai/v1"),
            [
                json!({"choices": [{"message": {
                "content": null, "reasoning_content": "Read the result.",
                "tool_calls": [{"id": "call_k", "function": {"name": "echo", "arguments": "{}"}}],
            }, "finish_reason": "tool_calls"}]}),
                chat_reply("Done"),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let session =
            Arc::new(hermes_store::StoreHolder::open_own_db(&dir.path().join("state.db")).unwrap());
        let sid = SessionId::new("kimi-reasoning");
        let agent = offline_agent(wire.clone(), session.clone(), "kimi-k2.5");
        assert!(
            agent
                .run_conversation(&sid, "Use a tool")
                .await
                .unwrap()
                .completed
        );
        assert_eq!(
            wire.requests.lock().unwrap()[1]["messages"][1]["reasoning_content"],
            "Read the result."
        );
        let stored = session.load_messages_with_reasoning(&sid).await.unwrap();
        assert_eq!(
            stored[1].reasoning.reasoning_content.as_deref(),
            Some("Read the result.")
        );

        let strict = ProviderFixture::new(
            Provider::Chat("https://api.groq.com/openai/v1"),
            [chat_reply("Switched")],
        );
        let agent = offline_agent(strict.clone(), session, "kimi-k2.5");
        assert!(
            agent
                .run_conversation(&sid, "A different endpoint")
                .await
                .unwrap()
                .completed
        );
        assert!(
            strict.requests.lock().unwrap()[0]["messages"][1]
                .get("reasoning_content")
                .is_none()
        );
    }

    fn messages_reply(text: &str) -> Value {
        json!({"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"})
    }

    #[tokio::test]
    async fn signed_messages_blocks_keep_wire_order_and_survive_reload() {
        let blocks = json!([
            {"type": "thinking", "thinking": "first thought", "signature": "sig_first"},
            {"type": "tool_use", "id": "toolu_first", "name": "echo", "input": {"x": 1}},
            {"type": "redacted_thinking", "data": "signed_opaque"},
            {"type": "tool_use", "id": "toolu_second", "name": "echo", "input": {"x": 2}},
        ]);
        let native = "https://api.anthropic.com/v1";
        let wire = ProviderFixture::new(
            Provider::Messages(native),
            [
                json!({"content": blocks, "stop_reason": "tool_use"}),
                messages_reply("Done"),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("state.db");
        let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
        let sid = SessionId::new("signed-reasoning");
        let model = "claude-sonnet-4-6";
        let agent = offline_agent(wire.clone(), session, model);
        assert!(
            agent
                .run_conversation(&sid, "Use two tools")
                .await
                .unwrap()
                .completed
        );
        assert_eq!(
            wire.requests.lock().unwrap()[1]["messages"][1]["content"],
            blocks
        );
        drop(agent);

        let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
        let resumed = ProviderFixture::new(Provider::Messages(native), [messages_reply("Resumed")]);
        let agent = offline_agent(resumed.clone(), session.clone(), model);
        assert!(
            agent
                .run_conversation(&sid, "Same provider")
                .await
                .unwrap()
                .completed
        );
        assert_eq!(
            resumed.requests.lock().unwrap()[0]["messages"][1]["content"],
            blocks
        );

        let relay = ProviderFixture::new(Provider::Messages(URL), [messages_reply("Switched")]);
        let agent = offline_agent(relay.clone(), session, model);
        assert!(
            agent
                .run_conversation(&sid, "Different provider")
                .await
                .unwrap()
                .completed
        );
        let requests = relay.requests.lock().unwrap();
        let history = validate_anthropic(&requests[0]);
        assert_eq!(history.finished.len(), 2);
        assert!(!requests[0].to_string().contains("signed_opaque"));
    }

    #[tokio::test]
    async fn kimi_messages_takes_signed_thinking_back_and_deepseek_does_not() {
        let blocks = json!([
            {"type": "thinking", "thinking": "Look it up first.", "signature": "sig_fixture"},
            {"type": "tool_use", "id": "toolu_first", "name": "echo", "input": {"x": 1}},
        ]);
        for (base_url, model, returned) in [
            ("https://api.moonshot.ai/anthropic", "kimi-k2.5", true),
            ("https://relay.example.invalid/v1", "kimi-k2.5", true),
            ("https://api.deepseek.com/anthropic", "deepseek-v4", false),
        ] {
            let wire = ProviderFixture::new(
                Provider::Messages(base_url),
                [
                    json!({"content": blocks, "stop_reason": "tool_use"}),
                    messages_reply("Done"),
                ],
            );
            let dir = tempfile::tempdir().unwrap();
            let db = dir.path().join("state.db");
            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let agent = offline_agent(wire.clone(), session, model);
            assert!(
                agent
                    .run_conversation(&SessionId::new("signed-kimi"), "Use a tool")
                    .await
                    .unwrap()
                    .completed
            );
            let requests = wire.requests.lock().unwrap();
            let replayed = &requests[1]["messages"][1]["content"];
            if returned {
                assert_eq!(replayed, &blocks, "{base_url}");
            } else {
                assert!(!replayed.to_string().contains("sig_fixture"), "{replayed}");
            }
        }
    }

    fn responses_reply(text: &str) -> Value {
        json!({"status": "completed", "output": [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
        ]})
    }

    #[tokio::test]
    async fn encrypted_responses_reasoning_replays_only_on_its_issuing_route() {
        let direct = "https://api.openai.com/v1";
        let oauth = "https://chatgpt.com/backend-api/codex";
        for (issuer, other) in [(direct, oauth), (oauth, direct)] {
            let model = "gpt-6-luna";
            let wire = ProviderFixture::new(
                Provider::Responses(issuer),
                [
                    json!({"status": "completed", "output": [
                        {"type": "reasoning", "id": "rs_fixture", "summary": [], "encrypted_content": "opaque-fixture"},
                        {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "echo", "arguments": "{}"},
                    ]}),
                    responses_reply("Done"),
                ],
            );
            let dir = tempfile::tempdir().unwrap();
            let db = dir.path().join("state.db");
            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let sid = SessionId::new("encrypted-reasoning");
            let agent = offline_agent(wire.clone(), session, model);
            assert!(
                agent
                    .run_conversation(&sid, "Use one tool")
                    .await
                    .unwrap()
                    .completed
            );
            {
                let requests = wire.requests.lock().unwrap();
                assert_eq!(
                    requests[0]["include"],
                    json!(["reasoning.encrypted_content"])
                );
                let items = requests[1]["input"].as_array().unwrap();
                let pos = items
                    .iter()
                    .position(|item| item["type"] == "reasoning")
                    .unwrap();
                assert_eq!(
                    items[pos],
                    json!({"type": "reasoning", "summary": [], "encrypted_content": "opaque-fixture"})
                );
                assert_eq!(items[pos + 1]["call_id"], "call_a");
                assert_eq!(items[pos + 2]["call_id"], "call_a");
            }
            drop(agent);
            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let stored = session.load_messages_with_reasoning(&sid).await.unwrap();
            assert_eq!(
                stored[1].reasoning.codex_reasoning_items.as_ref().unwrap()[0]["encrypted_content"],
                "opaque-fixture"
            );
            for (endpoint, model) in [(other, "gpt-6-luna"), (issuer, "gpt-5.4")] {
                let switched = ProviderFixture::new(
                    Provider::Responses(endpoint),
                    [responses_reply("Switched")],
                );
                let agent = offline_agent(switched.clone(), session.clone(), model);
                assert!(
                    agent
                        .run_conversation(&sid, "Switch routes")
                        .await
                        .unwrap()
                        .completed
                );
                assert!(
                    !switched.requests.lock().unwrap()[0]
                        .to_string()
                        .contains("opaque-fixture")
                );
            }
        }
    }

    fn responses_replay_sequence(input: &[Value]) -> Vec<String> {
        input
            .iter()
            .filter_map(|item| match item["type"].as_str() {
                Some("reasoning") => Some(format!(
                    "reasoning:{}",
                    item["encrypted_content"].as_str().unwrap_or_default()
                )),
                Some("function_call") => Some(format!(
                    "call:{}",
                    item["call_id"].as_str().unwrap_or_default()
                )),
                Some("function_call_output") => Some(format!(
                    "output:{}:{}",
                    item["call_id"].as_str().unwrap_or_default(),
                    item["output"].as_str().unwrap_or_default()
                )),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn responses_replay_preserves_interleaved_reasoning_and_calls() {
        let issuer = "https://api.openai.com/v1";
        let other = "https://chatgpt.com/backend-api/codex";
        let model = "gpt-6-luna";
        let expected = vec![
            "reasoning:blob-a".to_owned(),
            "call:call_a".to_owned(),
            "reasoning:blob-b".to_owned(),
            "call:call_b".to_owned(),
        ];

        // Complete (non-streaming) Responses path.
        {
            let wire = ProviderFixture::new(
                Provider::Responses(issuer),
                [
                    json!({"status": "completed", "output": [
                        {"type": "reasoning", "id": "rs_a", "summary": [], "encrypted_content": "blob-a"},
                        {"type": "function_call", "id": "fc_a", "call_id": "call_a", "name": "echo", "arguments": "{\"which\":\"a\"}", "status": "completed"},
                        {"type": "reasoning", "id": "rs_b", "summary": [], "encrypted_content": "blob-b"},
                        {"type": "function_call", "id": "fc_b", "call_id": "call_b", "name": "echo", "arguments": "{\"which\":\"b\"}", "status": "completed"},
                    ]}),
                    responses_reply("Done"),
                ],
            );
            let dir = tempfile::tempdir().unwrap();
            let db = dir.path().join("state.db");
            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let sid = SessionId::new("responses-interleaved-complete");
            let agent = offline_agent(wire.clone(), session, model);
            assert!(
                agent
                    .run_conversation(&sid, "Use two tools")
                    .await
                    .unwrap()
                    .completed
            );
            {
                let requests = wire.requests.lock().unwrap();
                let input = requests[1]["input"].as_array().unwrap();
                let sequence = responses_replay_sequence(input);
                assert_eq!(&sequence[..4], expected.as_slice(), "{sequence:?}");
                assert!(
                    sequence[4].starts_with("output:call_a:")
                        && sequence[4].contains("\"which\":\"a\""),
                    "{sequence:?}"
                );
                assert!(
                    sequence[5].starts_with("output:call_b:")
                        && sequence[5].contains("\"which\":\"b\""),
                    "{sequence:?}"
                );
                assert!(!requests[1].to_string().contains("_codex_output_index"));
            }
            drop(agent);

            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let stored = session.load_messages_with_reasoning(&sid).await.unwrap();
            let calls = stored[1]
                .record
                .tool_calls
                .as_ref()
                .unwrap()
                .as_array()
                .unwrap();
            assert_eq!(calls[0]["_codex_output_index"], json!(1));
            assert_eq!(calls[1]["_codex_output_index"], json!(3));

            let resumed =
                ProviderFixture::new(Provider::Responses(issuer), [responses_reply("Resumed")]);
            let agent = offline_agent(resumed.clone(), session.clone(), model);
            assert!(
                agent
                    .run_conversation(&sid, "Again")
                    .await
                    .unwrap()
                    .completed
            );
            {
                let requests = resumed.requests.lock().unwrap();
                let sequence = responses_replay_sequence(requests[0]["input"].as_array().unwrap());
                assert_eq!(&sequence[..4], expected.as_slice(), "{sequence:?}");
                assert!(!requests[0].to_string().contains("_codex_output_index"));
            }
            drop(agent);

            for (endpoint, switch_model) in [(other, model), (issuer, "gpt-5.4")] {
                let switched = ProviderFixture::new(
                    Provider::Responses(endpoint),
                    [responses_reply("Switched")],
                );
                let agent = offline_agent(switched.clone(), session.clone(), switch_model);
                assert!(
                    agent
                        .run_conversation(&sid, "Switch routes")
                        .await
                        .unwrap()
                        .completed
                );
                let requests = switched.requests.lock().unwrap();
                let body = requests[0].to_string();
                assert!(
                    !body.contains("blob-a") && !body.contains("blob-b"),
                    "{body}"
                );
                assert!(!body.contains("_codex_output_index"), "{body}");
            }

            let chat = ProviderFixture::new(Provider::Chat(URL), [chat_reply("Switched")]);
            let agent = offline_agent(chat.clone(), session.clone(), "gpt-4o");
            assert!(
                agent
                    .run_conversation(&sid, "Switch to chat")
                    .await
                    .unwrap()
                    .completed
            );
            assert!(
                !chat.requests.lock().unwrap()[0]
                    .to_string()
                    .contains("_codex_output_index")
            );

            let messages =
                ProviderFixture::new(Provider::Messages(URL), [messages_reply("Switched")]);
            let agent = offline_agent(messages.clone(), session, "claude-sonnet-4-6");
            assert!(
                agent
                    .run_conversation(&sid, "Switch to messages")
                    .await
                    .unwrap()
                    .completed
            );
            assert!(
                !messages.requests.lock().unwrap()[0]
                    .to_string()
                    .contains("_codex_output_index")
            );
        }

        // Streaming Responses path.
        {
            let frames = [
                json!({"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_a"}}),
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_a","summary":[],"encrypted_content":"blob-a"}}),
                json!({"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"echo","arguments":"","status":"in_progress"}}),
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","output_index":1,"delta":"{\"which\":\"a\"}"}),
                json!({"type":"response.function_call_arguments.done","item_id":"fc_a","output_index":1,"arguments":"{\"which\":\"a\"}"}),
                json!({"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_a","call_id":"call_a","name":"echo","arguments":"{\"which\":\"a\"}","status":"completed"}}),
                json!({"type":"response.output_item.added","output_index":2,"item":{"type":"reasoning","id":"rs_b"}}),
                json!({"type":"response.output_item.done","output_index":2,"item":{"type":"reasoning","id":"rs_b","summary":[],"encrypted_content":"blob-b"}}),
                json!({"type":"response.output_item.added","output_index":3,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"echo","arguments":"","status":"in_progress"}}),
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_b","output_index":3,"delta":"{\"which\":\"b\"}"}),
                json!({"type":"response.function_call_arguments.done","item_id":"fc_b","output_index":3,"arguments":"{\"which\":\"b\"}"}),
                json!({"type":"response.output_item.done","output_index":3,"item":{"type":"function_call","id":"fc_b","call_id":"call_b","name":"echo","arguments":"{\"which\":\"b\"}","status":"completed"}}),
                json!({"type":"response.completed","response":{"status":"completed","output":null,"usage":{"input_tokens":10,"output_tokens":5}}}),
            ];
            let wire = StreamFixture::new(
                Provider::Responses(issuer),
                [
                    sse(frames),
                    sse([
                        responses_text_frame("Done"),
                        json!({"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":10,"output_tokens":2}}}),
                    ]),
                ],
            );
            let dir = tempfile::tempdir().unwrap();
            let db = dir.path().join("state.db");
            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let sid = SessionId::new("responses-interleaved-stream");
            let agent = Agent::new(
                wire.clone(),
                session,
                Arc::new(FakeRegistry::echo(None)),
                AgentConfig::new(model),
            );
            assert!(
                agent
                    .run_conversation(&sid, "Use two tools")
                    .await
                    .unwrap()
                    .completed
            );
            {
                let requests = wire.requests.lock().unwrap();
                assert_eq!(requests.len(), 2);
                let (body, _) = CodexTransport::new(CodexConfig::new(issuer, None, None))
                    .build_wire(&requests[1], true)
                    .unwrap();
                let sequence = responses_replay_sequence(body["input"].as_array().unwrap());
                assert_eq!(&sequence[..4], expected.as_slice(), "{sequence:?}");
                assert!(
                    sequence[4].starts_with("output:call_a:")
                        && sequence[4].contains("\"which\":\"a\""),
                    "{sequence:?}"
                );
                assert!(
                    sequence[5].starts_with("output:call_b:")
                        && sequence[5].contains("\"which\":\"b\""),
                    "{sequence:?}"
                );
                assert!(!body.to_string().contains("_codex_output_index"));
            }
            drop(agent);

            let session = Arc::new(hermes_store::StoreHolder::open_own_db(&db).unwrap());
            let stored = session.load_messages_with_reasoning(&sid).await.unwrap();
            let calls = stored[1]
                .record
                .tool_calls
                .as_ref()
                .unwrap()
                .as_array()
                .unwrap();
            assert_eq!(calls[0]["_codex_output_index"], json!(1));
            assert_eq!(calls[1]["_codex_output_index"], json!(3));

            let resumed =
                ProviderFixture::new(Provider::Responses(issuer), [responses_reply("Resumed")]);
            let agent = offline_agent(resumed.clone(), session, model);
            assert!(
                agent
                    .run_conversation(&sid, "Again")
                    .await
                    .unwrap()
                    .completed
            );
            let requests = resumed.requests.lock().unwrap();
            let sequence = responses_replay_sequence(requests[0]["input"].as_array().unwrap());
            assert_eq!(&sequence[..4], expected.as_slice(), "{sequence:?}");
            assert!(!requests[0].to_string().contains("_codex_output_index"));
        }
    }

    #[tokio::test]
    async fn chat_completions_second_request_matches_tool_schema() {
        exercise(
            "gpt-4o",
            |req, stream| {
                OpenAiChatTransport::new(OpenAiChatConfig::new(URL, None, None))
                    .build_body(req, stream)
            },
            validate_chat,
        )
        .await;
    }

    #[tokio::test]
    async fn anthropic_second_request_matches_tool_schema() {
        exercise(
            "claude-sonnet-4-5",
            |req, stream| {
                AnthropicTransport::new(AnthropicConfig::new(URL, None, None))
                    .build_body(req, stream)
            },
            validate_anthropic,
        )
        .await;
    }

    #[tokio::test]
    async fn codex_responses_second_request_matches_tool_schema() {
        exercise(
            "gpt-5-codex",
            |req, stream| {
                CodexTransport::new(CodexConfig::new(URL, None, None))
                    .build_wire(req, stream)
                    .map(|(body, _)| body)
            },
            validate_responses,
        )
        .await;
    }

    #[tokio::test]
    async fn direct_openai_tool_round_replays_reasoning_across_the_credential_pool() {
        exercise(
            "openai/gpt-6-luna",
            |req, stream| {
                CodexTransport::new(CodexConfig::new("https://api.openai.com/v1", None, None))
                    .build_wire(req, stream)
                    .map(|(body, _)| body)
            },
            validate_responses,
        )
        .await;
    }
}
