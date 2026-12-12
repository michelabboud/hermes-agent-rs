//! Steer-inbox loop cases: a steer pushed while the child is between
//! iterations lands as a persisted user row in the next model call
//! (never mid-tool-call), and a steer queued during the final answer
//! takes one more iteration instead of being lost at turn end. All
//! collaborators are in-memory fakes; no ports, no real provider.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use hermes_agent::{Agent, AgentConfig, SteerInbox};
use hermes_contracts::{
    AppendMessagesRequest, ContractsResult, EnsureSessionRequest, MessageRecord, SessionId,
    SessionPort, SessionRecord, ToolCall, ToolRegistry, ToolSpec,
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

    fn stored(&self) -> Vec<MessageRecord> {
        self.messages.lock().unwrap().clone()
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
                name: "echo".to_owned(),
                description: "echo arguments back".to_owned(),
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
        Ok(serde_json::json!({"echo": call.arguments}))
    }
}

/// Transport wrapper that pushes one steer into the inbox after its
/// first successful call — the test-side stand-in for a parent
/// steering the child mid-turn.
struct SteerAfterFirst {
    inner: FakeTransport,
    inbox: Arc<SteerInbox>,
    session_id: String,
    text: String,
    pushed: Mutex<bool>,
}

impl SteerAfterFirst {
    fn maybe_push(&self) {
        let mut pushed = self.pushed.lock().unwrap();
        if !*pushed {
            *pushed = true;
            self.inbox
                .push(&self.session_id, &self.text)
                .expect("steer push");
        }
    }
}

#[async_trait::async_trait]
impl Transport for SteerAfterFirst {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        let out = self.inner.complete(req).await;
        if out.is_ok() {
            self.maybe_push();
        }
        out
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let out = self.inner.stream(req).await;
        if out.is_ok() {
            self.maybe_push();
        }
        out
    }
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

fn text_events(text: &str) -> Vec<NormalizedEvent> {
    vec![
        NormalizedEvent::TextDelta(text.to_owned()),
        NormalizedEvent::Finish {
            reason: Some("stop".into()),
        },
    ]
}

#[tokio::test]
async fn steer_lands_between_tool_iterations() {
    let inner = FakeTransport::new();
    inner.script_stream([
        Ok(tool_call_events("c1", "echo", "{\"x\":1}")),
        Ok(text_events("steered answer")),
    ]);
    let inbox = Arc::new(SteerInbox::new());
    let transport = Arc::new(SteerAfterFirst {
        inner,
        inbox: inbox.clone(),
        session_id: "child-steer-1".to_owned(),
        text: "focus on the failing tests".to_owned(),
        pushed: Mutex::new(false),
    });
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo());
    let agent = Agent::new(
        transport.clone() as Arc<dyn Transport>,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    )
    .with_steer_inbox(inbox.clone());

    let result = agent
        .run_conversation(&SessionId::new("child-steer-1"), "do the thing")
        .await
        .unwrap();

    assert!(result.completed, "turn completes: {result:?}");
    assert_eq!(result.final_response.as_deref(), Some("steered answer"));
    assert_eq!(result.api_calls, 2);

    // The second model call (after the tool round) carries the steer
    // as a user-role message after the tool result.
    let requests = transport.inner.requests();
    assert_eq!(requests.len(), 2);
    let second = &requests[1].messages;
    let steer_pos = second
        .iter()
        .position(|m| m["role"] == "user" && m["content"] == "focus on the failing tests");
    let tool_pos = second.iter().position(|m| m["role"] == "tool");
    let steer_pos = steer_pos.expect("steer user row in second request");
    assert!(
        tool_pos.is_some_and(|p| p < steer_pos),
        "steer lands after the tool result, never mid-tool-call: {second:?}"
    );
    // First request must NOT contain it (it did not exist yet).
    assert!(
        !requests[0]
            .messages
            .iter()
            .any(|m| m["content"] == "focus on the failing tests"),
        "steer not injected before it was pushed"
    );
    // Persisted as a user row, and the queue is drained.
    assert!(
        session
            .stored()
            .iter()
            .any(|r| r.role == "user" && r.content.as_deref() == Some("focus on the failing tests")),
        "steer persisted as user row"
    );
    assert_eq!(inbox.pending("child-steer-1"), 0);
}

#[tokio::test]
async fn steer_during_final_answer_takes_one_more_iteration() {
    let inner = FakeTransport::new();
    inner.script_stream([
        Ok(text_events("first answer")),
        Ok(text_events("after steer")),
    ]);
    let inbox = Arc::new(SteerInbox::new());
    let transport = Arc::new(SteerAfterFirst {
        inner,
        inbox: inbox.clone(),
        session_id: "child-steer-2".to_owned(),
        text: "also cover the error path".to_owned(),
        pushed: Mutex::new(false),
    });
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo());
    let agent = Agent::new(
        transport.clone() as Arc<dyn Transport>,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    )
    .with_steer_inbox(inbox.clone());

    let result = agent
        .run_conversation(&SessionId::new("child-steer-2"), "summarize")
        .await
        .unwrap();

    assert!(result.completed, "turn completes: {result:?}");
    assert_eq!(result.api_calls, 2, "steer forced a follow-up iteration");
    assert_eq!(result.final_response.as_deref(), Some("after steer"));
    let requests = transport.inner.requests();
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|m| { m["role"] == "user" && m["content"] == "also cover the error path" }),
        "second call sees the turn-end steer"
    );
    assert_eq!(inbox.pending("child-steer-2"), 0);
}

#[tokio::test]
async fn no_inbox_means_no_drain_and_no_extra_iteration() {
    // Default construction (no with_steer_inbox): today's behavior.
    let transport = Arc::new(FakeTransport::new());
    transport.script_stream([Ok(text_events("plain"))]);
    let session = Arc::new(FakeSessionPort::new());
    let registry = Arc::new(FakeRegistry::echo());
    let agent = Agent::new(
        transport.clone() as Arc<dyn Transport>,
        session.clone(),
        registry,
        AgentConfig::new("fake-model"),
    );
    assert!(agent.steer_inbox().is_none());

    let result = agent
        .run_conversation(&SessionId::new("plain-1"), "hi")
        .await
        .unwrap();
    assert!(result.completed);
    assert_eq!(result.api_calls, 1);
    assert_eq!(transport.call_count(), 1);
}
