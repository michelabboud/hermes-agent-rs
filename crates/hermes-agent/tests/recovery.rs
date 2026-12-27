//! Wave 2 recovery cases in Python shape (docs/slices/26-deep-agent-recovery):
//! overflow compaction restart, length continuation join, empty-response
//! ladder, classifier-driven fail-fast, wedged-stream partial preservation,
//! and the stop-gate hold. All collaborators are in-memory fakes mirroring
//! the Wave 1 conversation tests; no ports, no DB files.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use hermes_agent::{
    Agent, AgentConfig, GateDecision, LENGTH_CONTINUATION_OUTPUT_LIMIT, PARTIAL_STREAM_STUB_ID,
    PartialStreamFailure, PartialStreamTransport, StopGate,
};
use hermes_contracts::{
    AppendMessagesRequest, ContractsError, ContractsResult, EnsureSessionRequest, MessageRecord,
    SessionId, SessionPort, SessionRecord, ToolCall, ToolRegistry, ToolSpec,
};
use hermes_llm::{
    FakeTransport, NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport,
    TransportError,
};

struct FakeSessionPort {
    messages: Mutex<Vec<MessageRecord>>,
    ensured: Mutex<HashSet<SessionId>>,
}

impl FakeSessionPort {
    fn new() -> Self {
        Self {
            messages: Mutex::new(Vec::new()),
            ensured: Mutex::new(HashSet::new()),
        }
    }

    fn with_history(history: Vec<MessageRecord>) -> Self {
        let port = Self::new();
        *port.messages.lock().unwrap() = history;
        port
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
        let count = request.messages.len();
        self.messages.lock().unwrap().extend(request.messages);
        Ok(count)
    }

    async fn load_messages(&self, _session_id: &SessionId) -> ContractsResult<Vec<MessageRecord>> {
        Ok(self.messages.lock().unwrap().clone())
    }
}

struct FakeRegistry {
    tools: Mutex<HashMap<String, ToolSpec>>,
}

impl FakeRegistry {
    fn echo() -> Self {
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
            tools: Mutex::new(tools),
        }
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
        if !self.tools.lock().unwrap().contains_key(&call.name) {
            return Err(ContractsError::NotFound {
                kind: "tool",
                id: call.name,
            });
        }
        Ok(serde_json::json!({"echo": call.arguments}))
    }
}

fn record(role: &str, content: &str) -> MessageRecord {
    MessageRecord {
        role: role.to_owned(),
        content: Some(content.to_owned()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp: 1_700_000_000.0,
        message_uid: None,
    }
}

fn text_events(text: &str, finish: &str) -> Vec<NormalizedEvent> {
    vec![
        NormalizedEvent::TextDelta(text.to_owned()),
        NormalizedEvent::Finish {
            reason: Some(finish.to_owned()),
        },
    ]
}

fn make_agent(
    transport: Arc<dyn Transport>,
    session: Arc<FakeSessionPort>,
    config: AgentConfig,
) -> Agent {
    Agent::new(transport, session, Arc::new(FakeRegistry::echo()), config)
}

#[tokio::test]
async fn overflow_compacts_working_transcript_then_succeeds() {
    let overflow = || {
        TransportError::Provider(
            "HTTP 400: context_length_exceeded: prompt is too long (max_tokens)".into(),
        )
    };
    let transport = Arc::new(FakeTransport::new());
    // Attempt 1: stream errs, complete fallback errs. Attempt 2: stream ok.
    transport.script_stream([Err(overflow())]);
    transport.script_complete([Err(overflow())]);
    transport.script_stream([Ok(text_events("recovered", "stop"))]);
    let session = Arc::new(FakeSessionPort::with_history(vec![
        record("system", "sys"),
        record("user", "u1"),
        record("assistant", "a1"),
        record("user", "u2"),
        record("assistant", "a2"),
        record("user", "u3"),
        record("assistant", "a3"),
    ]));
    let agent = make_agent(
        transport.clone(),
        session.clone(),
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-overflow"), "new question")
        .await
        .unwrap();

    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("recovered"));
    assert_eq!(result.api_calls, 2, "overflow restart counts as call 2");
    let requests = transport.requests();
    // Stream attempt + complete fallback + restarted stream attempt.
    assert_eq!(requests.len(), 3);
    // History 7 + new user = 8 working messages before compaction;
    // head=2 + tail=4 = 6 after the byte-scored drop-middle restart.
    assert_eq!(requests[0].messages.len(), 8);
    assert_eq!(requests[2].messages.len(), 6);
    assert_eq!(requests[2].messages[0]["content"], "sys");
    assert_eq!(requests[2].messages[1]["content"], "u1");
    assert_eq!(requests[2].messages[5]["content"], "new question");
    // Durable history is untouched by working-transcript compaction.
    assert_eq!(session.stored()[2].content.as_deref(), Some("a1"));
}

#[tokio::test]
async fn length_continuation_joins_fragments_into_one_row() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(text_events("Hello ", "length")),
        Ok(text_events("world", "stop")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(
        transport.clone(),
        session.clone(),
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-length"), "greet me")
        .await
        .unwrap();

    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("Hello world"));
    assert_eq!(result.api_calls, 2);
    let requests = transport.requests();
    assert_eq!(
        requests[1].messages.last().unwrap()["content"],
        LENGTH_CONTINUATION_OUTPUT_LIMIT
    );
    assert_eq!(session.roles(), ["user", "assistant"]);
    assert_eq!(session.stored()[1].content.as_deref(), Some("Hello world"));
}

#[tokio::test]
async fn length_ceiling_keeps_joined_partial_without_completing() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(text_events("part one ", "length")),
        Ok(text_events("part two", "length")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let mut config = AgentConfig::new("fake-model");
    config.max_length_continuations = 1;
    let agent = make_agent(transport, session.clone(), config);

    let result = agent
        .run_conversation(&SessionId::new("s-ceiling"), "long answer")
        .await
        .unwrap();

    assert!(!result.completed);
    assert!(!result.failed);
    assert_eq!(result.turn_exit_reason, "truncated");
    assert_eq!(result.final_response.as_deref(), Some("part one part two"));
    assert_eq!(result.api_calls, 2);
    assert_eq!(session.roles(), ["user", "assistant"]);
}

#[tokio::test]
async fn empty_response_ladder_exhausts_and_fails() {
    let transport = Arc::new(FakeTransport::new());
    let empty = vec![NormalizedEvent::Finish {
        reason: Some("stop".into()),
    }];
    transport.script_stream([Ok(empty.clone()), Ok(empty.clone()), Ok(empty)]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(
        transport.clone(),
        session.clone(),
        AgentConfig::new("fake-model"),
    );

    let result = agent
        .run_conversation(&SessionId::new("s-empty"), "say something")
        .await
        .unwrap();

    assert!(result.failed);
    assert!(!result.completed);
    assert_eq!(result.turn_exit_reason, "empty_response_exhausted");
    assert_eq!(result.api_calls, 3, "1 original + max 2 re-prompts");
    assert_eq!(
        session.roles(),
        ["user"],
        "no empty assistant row persisted"
    );
    let requests = transport.requests();
    assert_eq!(requests.len(), 3);
    for retry in &requests[1..] {
        let last = retry.messages.last().unwrap();
        assert_eq!(last["role"], "user");
        assert!(
            last["content"]
                .as_str()
                .unwrap()
                .contains("previous response was empty")
        );
    }
}

#[tokio::test]
async fn empty_then_text_completes_on_reprompt() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(vec![NormalizedEvent::Finish {
            reason: Some("stop".into()),
        }]),
        Ok(text_events("finally", "stop")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(transport, session.clone(), AgentConfig::new("fake-model"));

    let result = agent
        .run_conversation(&SessionId::new("s-empty-ok"), "say something")
        .await
        .unwrap();

    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("finally"));
    assert_eq!(result.api_calls, 2);
    assert_eq!(session.roles(), ["user", "assistant"]);
}

#[tokio::test]
async fn auth_and_content_policy_fail_fast_without_retries() {
    for (message, reason) in [
        ("HTTP 401: invalid api key", "auth_failed"),
        (
            "HTTP 400: content_filter violation",
            "content_policy_blocked",
        ),
        ("HTTP 402: insufficient credits", "billing_failed"),
        ("HTTP 404: model not found", "non_retryable_error"),
    ] {
        let transport = Arc::new(FakeTransport::new());
        let err = || TransportError::Provider(message.to_owned());
        transport.script_stream([Err(err())]);
        transport.script_complete([Err(err())]);
        let session = Arc::new(FakeSessionPort::new());
        let agent = make_agent(transport, session.clone(), AgentConfig::new("fake-model"));

        let result = agent
            .run_conversation(&SessionId::new("s-fastfail"), "hi")
            .await
            .unwrap();

        assert!(result.failed, "{message}: {result:?}");
        assert_eq!(result.turn_exit_reason, reason, "{message}");
        assert_eq!(result.api_calls, 1, "{message}: no retry spent");
        assert_eq!(session.roles(), ["user"], "{message}");
    }
}

/// Partial-aware transport: first streaming call wedges after a text delta,
/// later calls succeed (or keep wedging when `always_wedge`).
struct WedgedTransport {
    calls: AtomicUsize,
    always_wedge: bool,
    error: TransportError,
}

impl WedgedTransport {
    fn new(error: TransportError) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            always_wedge: false,
            error,
        }
    }
}

#[async_trait::async_trait]
impl Transport for WedgedTransport {
    async fn complete(
        &self,
        _req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        Err(TransportError::Transport(
            "complete must not be used".into(),
        ))
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        match self.stream_partial(req).await {
            Ok(events) => Ok(events),
            Err(failure) => Err(failure.error),
        }
    }
}

#[async_trait::async_trait]
impl PartialStreamTransport for WedgedTransport {
    async fn stream_partial(
        &self,
        _req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, PartialStreamFailure> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 || self.always_wedge {
            Err(PartialStreamFailure {
                error: self.error.clone(),
                partial_events: vec![NormalizedEvent::TextDelta("Hel".into())],
            })
        } else {
            Ok(text_events("lo", "stop"))
        }
    }
}

#[tokio::test]
async fn wedged_stream_partial_preserved_then_continuation_joins() {
    let wedged = WedgedTransport::new(TransportError::Transport("stream wedged".into()));
    let shared = Arc::new(SharedWedged(Arc::new(wedged)));
    let transport: Arc<dyn Transport> = shared.clone();
    let session = Arc::new(FakeSessionPort::new());
    let agent = Agent::new(
        transport,
        session.clone(),
        Arc::new(FakeRegistry::echo()),
        AgentConfig::new("fake-model"),
    )
    .with_partial_transport(shared);

    let result = agent
        .run_conversation(&SessionId::new("s-wedged"), "greet me")
        .await
        .unwrap();

    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("Hel\nlo"));
    assert_eq!(result.api_calls, 2);
    let stored = session.stored();
    assert_eq!(session.roles(), ["user", "assistant", "assistant"]);
    assert_eq!(stored[1].content.as_deref(), Some("Hel"));
    assert_eq!(
        stored[1].message_uid.as_deref(),
        Some(PARTIAL_STREAM_STUB_ID),
        "partial row marked per Python stub shape"
    );
    assert_eq!(stored[2].content.as_deref(), Some("Hel\nlo"));
}

/// Clone-sharing wrapper so the agent can hold the same wedged transport as
/// both its plain transport and its partial transport.
struct SharedWedged(Arc<WedgedTransport>);

#[async_trait::async_trait]
impl Transport for SharedWedged {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.0.complete(req).await
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.0.stream(req).await
    }
}

#[async_trait::async_trait]
impl PartialStreamTransport for SharedWedged {
    async fn stream_partial(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, PartialStreamFailure> {
        self.0.stream_partial(req).await
    }
}

#[tokio::test]
async fn wedged_partial_survives_terminal_stream_failure() {
    let mut wedged = WedgedTransport::new(TransportError::Transport("stream wedged".into()));
    wedged.always_wedge = true;
    let shared = Arc::new(SharedWedged(Arc::new(wedged)));
    let transport: Arc<dyn Transport> = shared.clone();
    let session = Arc::new(FakeSessionPort::new());
    let mut config = AgentConfig::new("fake-model");
    config.max_length_continuations = 0;
    let agent = Agent::new(
        transport,
        session.clone(),
        Arc::new(FakeRegistry::echo()),
        config,
    )
    .with_partial_transport(shared);

    let result = agent
        .run_conversation(&SessionId::new("s-wedged-dead"), "greet me")
        .await
        .unwrap();

    assert!(result.failed, "{result:?}");
    assert_eq!(result.turn_exit_reason, "stream_interrupted");
    assert_eq!(result.final_response.as_deref(), Some("Hel"));
    let stored = session.stored();
    assert_eq!(session.roles(), ["user", "assistant"]);
    assert_eq!(stored[1].content.as_deref(), Some("Hel"));
    assert_eq!(
        stored[1].message_uid.as_deref(),
        Some(PARTIAL_STREAM_STUB_ID)
    );
}

#[tokio::test]
async fn wedged_overflow_partial_preserved_without_continuation() {
    let wedged = WedgedTransport::new(TransportError::Provider(
        "HTTP 400: context_length_exceeded".into(),
    ));
    let shared = Arc::new(SharedWedged(Arc::new(wedged)));
    let transport: Arc<dyn Transport> = shared.clone();
    let session = Arc::new(FakeSessionPort::new());
    let agent = Agent::new(
        transport,
        session.clone(),
        Arc::new(FakeRegistry::echo()),
        AgentConfig::new("fake-model"),
    )
    .with_partial_transport(shared);

    let result = agent
        .run_conversation(&SessionId::new("s-wedged-overflow"), "greet me")
        .await
        .unwrap();

    assert!(result.failed, "{result:?}");
    assert_eq!(result.turn_exit_reason, "context_overflow");
    assert_eq!(
        result.api_calls, 1,
        "overflow-terminal stub never continues"
    );
    assert_eq!(session.roles(), ["user", "assistant"]);
    assert_eq!(
        session.stored()[1].message_uid.as_deref(),
        Some(PARTIAL_STREAM_STUB_ID)
    );
}

struct HoldDraftsGate;

impl StopGate for HoldDraftsGate {
    fn consult(&self, candidate: &str, _messages: &[serde_json::Value]) -> GateDecision {
        if candidate.contains("draft") {
            GateDecision::hold("verify your draft before finishing")
        } else {
            GateDecision::Pass
        }
    }
}

#[tokio::test]
async fn stop_gate_hold_persists_interim_and_recalls() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(text_events("draft answer", "stop")),
        Ok(text_events("final answer", "stop")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(
        transport.clone(),
        session.clone(),
        AgentConfig::new("fake-model"),
    )
    .with_stop_gate(Arc::new(HoldDraftsGate));

    let result = agent
        .run_conversation(&SessionId::new("s-gate"), "answer")
        .await
        .unwrap();

    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("final answer"));
    assert_eq!(result.api_calls, 2);
    assert_eq!(session.roles(), ["user", "assistant", "assistant"]);
    assert_eq!(session.stored()[1].content.as_deref(), Some("draft answer"));
    let requests = transport.requests();
    assert_eq!(
        requests[1].messages.last().unwrap()["content"],
        "verify your draft before finishing"
    );
}

#[tokio::test]
async fn stop_gate_fn_pointer_builder_holds_once() {
    fn hold_first(candidate: &str, _messages: &[serde_json::Value]) -> GateDecision {
        if candidate == "attempt one" {
            GateDecision::hold("try again with verification")
        } else {
            GateDecision::Pass
        }
    }
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([
        Ok(text_events("attempt one", "stop")),
        Ok(text_events("attempt two", "stop")),
    ]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(transport, session.clone(), AgentConfig::new("fake-model"))
        .with_stop_gate_fn(hold_first);

    let result = agent
        .run_conversation(&SessionId::new("s-gate-fn"), "answer")
        .await
        .unwrap();

    assert!(result.completed, "{result:?}");
    assert_eq!(result.final_response.as_deref(), Some("attempt two"));
}

#[tokio::test]
async fn astra_persistent_deadline_stops_without_renewing_or_losing_partial_text() {
    for text in ["partial result", ""] {
        let transport = Arc::new(FakeTransport::new());
        transport.script_stream([
            Ok(text_events(text, "reasoning_deadline_exceeded")),
            Ok(text_events("unexpected retry", "stop")),
        ]);
        let session = Arc::new(FakeSessionPort::new());
        let mut config = AgentConfig::new("gpt-6.3-astra");
        config.reasoning_effort = Some("persistent".into());
        let agent = make_agent(transport.clone(), session.clone(), config);
        let result = agent
            .run_conversation(&SessionId::new("astra-deadline"), "research")
            .await
            .unwrap();
        assert!(!result.completed);
        assert_eq!(result.turn_exit_reason, "reasoning_deadline_exceeded");
        assert_eq!(
            result.final_response.as_deref(),
            (!text.is_empty()).then_some(text)
        );
        assert_eq!(transport.requests().len(), 1);
        if !text.is_empty() {
            assert_eq!(session.stored()[1].content.as_deref(), Some(text));
        }
    }
}

#[tokio::test]
async fn usage_window_is_terminal_before_the_nonstreaming_retry() {
    let transport = Arc::new(FakeTransport::new());
    let error=TransportError::Provider(r#"HTTP 402: {"error":{"code":"usage_window_and_credits_exhausted","message":"rate limit, try again in 5 minutes"}}"#.to_owned());
    transport.script_stream([Err(error)]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(transport.clone(), session, AgentConfig::new("nous/model"));
    let result = agent
        .run_conversation(&SessionId::new("usage-window"), "question")
        .await
        .unwrap();
    assert_eq!(result.turn_exit_reason, hermes_agent::REASON_BILLING_FAILED);
    assert_eq!(transport.requests().len(), 1);
}

#[tokio::test]
async fn rejected_stream_login_never_replays_the_turn_as_a_complete_request() {
    for status in [401, 403] {
        let transport = Arc::new(FakeTransport::new());
        transport.script_stream([Err(TransportError::Provider(format!(
            "HTTP {status}: rejected"
        )))]);
        let session = Arc::new(FakeSessionPort::new());
        let agent = make_agent(
            transport.clone(),
            session,
            AgentConfig::new("xai-oauth/model"),
        );
        let result = agent
            .run_conversation(&SessionId::new("rejected-login"), "question")
            .await
            .expect("turn result");
        assert_eq!(result.turn_exit_reason, "auth_failed");
        assert_eq!(transport.requests().len(), 1, "HTTP {status}");
    }
}

#[tokio::test]
async fn rejected_complete_login_takes_priority_over_retryable_stream_failure() {
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([Err(TransportError::Transport("timeout".into()))]);
    transport.script_complete([Err(TransportError::Provider(
        "HTTP 401: rate limit on login".into(),
    ))]);
    let session = Arc::new(FakeSessionPort::new());
    let agent = make_agent(
        transport.clone(),
        session,
        AgentConfig::new("xai-oauth/model"),
    );
    let result = agent
        .run_conversation(&SessionId::new("rejected-fallback"), "question")
        .await
        .expect("turn result");
    assert_eq!(result.turn_exit_reason, "auth_failed");
    assert_eq!(transport.requests().len(), 2);
}
