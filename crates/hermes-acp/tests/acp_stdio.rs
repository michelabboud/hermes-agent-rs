//! Wire-level ACP tests over `tokio::io::duplex` (in-memory, no ports,
//! no stdio capture). Client framing here is hand-rolled independently
//! of the crate's reader so the `Content-Length` format itself is under
//! test.

use std::sync::Arc;
use std::time::Duration;

use hermes_acp::framing::FrameReader;
use hermes_acp::responder::EchoResponder;
use hermes_acp::server::AcpServer;
use hermes_contracts::{
    AppendMessagesRequest, ContractsError, ContractsResult, EnsureSessionRequest, MessageRecord,
    SessionId, SessionPort, SessionRecord,
};
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, DuplexStream};
use tokio::sync::Mutex;

const TIMEOUT: Duration = Duration::from_secs(5);

struct Client {
    write: tokio::io::WriteHalf<DuplexStream>,
    reader: FrameReader<tokio::io::ReadHalf<DuplexStream>>,
}

impl Client {
    async fn send_raw(&mut self, bytes: &[u8]) {
        self.write.write_all(bytes).await.unwrap();
        self.write.flush().await.unwrap();
    }

    async fn send(&mut self, value: &Value) {
        let body = serde_json::to_vec(value).unwrap();
        let mut frame = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        frame.extend_from_slice(&body);
        self.send_raw(&frame).await;
    }

    async fn recv(&mut self) -> Value {
        let frame = tokio::time::timeout(TIMEOUT, self.reader.read_frame())
            .await
            .expect("timed out waiting for a frame (server hung?)")
            .expect("frame read io error");
        match frame {
            hermes_acp::framing::Frame::Body(body) => {
                serde_json::from_slice(&body).expect("server sent invalid JSON")
            }
            other => panic!("expected a body frame, got {other:?}"),
        }
    }

    /// Read until the response carrying `id` arrives, collecting any
    /// `session/update` notifications seen on the way.
    async fn recv_until_response(&mut self, id: &Value) -> (Value, Vec<Value>) {
        let mut updates = Vec::new();
        loop {
            let msg = self.recv().await;
            if msg.get("method").and_then(Value::as_str) == Some("session/update") {
                updates.push(msg);
            } else if msg.get("id") == Some(id) {
                return (msg, updates);
            } else {
                panic!("unexpected message while waiting for id {id}: {msg}");
            }
        }
    }

    async fn request_no_updates(&mut self, id: u64, method: &str, params: Value) -> Value {
        let (msg, _) = self.request_with_updates(id, method, params).await;
        msg
    }

    async fn request_with_updates(
        &mut self,
        id: u64,
        method: &str,
        params: Value,
    ) -> (Value, Vec<Value>) {
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }))
            .await;
        self.recv_until_response(&json!(id)).await
    }

    async fn initialize(&mut self) -> Value {
        self.request_no_updates(
            1,
            "initialize",
            json!({
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": { "name": "test-client", "version": "0-test" }
            }),
        )
        .await
    }

    async fn new_session(&mut self) -> String {
        let msg = self
            .request_no_updates(2, "session/new", json!({ "cwd": "/tmp" }))
            .await;
        assert_eq!(msg["jsonrpc"], "2.0");
        msg["result"]["sessionId"]
            .as_str()
            .expect("session/new result has sessionId")
            .to_string()
    }
}

fn spawn_pair(server: AcpServer) -> (Client, tokio::task::JoinHandle<()>) {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (server_read, server_write) = tokio::io::split(server_io);
    let handle = tokio::spawn(async move {
        server.run(server_read, server_write).await;
    });
    let client = Client {
        write: client_write,
        reader: FrameReader::new(client_read),
    };
    (client, handle)
}

fn echo_server() -> AcpServer {
    AcpServer::in_process(Arc::new(EchoResponder::new()))
}

#[tokio::test]
async fn full_handshake_negotiates_protocol() {
    let (mut client, handle) = spawn_pair(echo_server());
    let msg = client.initialize().await;
    assert_eq!(msg["id"], 1);
    let result = &msg["result"];
    assert_eq!(result["protocolVersion"], 1);
    assert_eq!(result["agentInfo"]["name"], "hermes-agent");
    assert!(
        result["agentInfo"]["version"]
            .as_str()
            .is_some_and(|v| !v.is_empty())
    );
    // Text-only subset: capabilities exist but do not over-advertise.
    assert_eq!(result["agentCapabilities"]["loadSession"], false);
    assert_eq!(
        result["agentCapabilities"]["promptCapabilities"]["image"],
        false
    );
    assert!(result["authMethods"].is_array());
    drop(client);
    tokio::time::timeout(TIMEOUT, handle)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn session_new_returns_fresh_id() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let a = client.new_session().await;
    let msg = client
        .request_no_updates(3, "session/new", json!({ "cwd": "/tmp" }))
        .await;
    let b = msg["result"]["sessionId"].as_str().unwrap().to_string();
    assert!(!a.is_empty());
    assert_ne!(a, b);
}

#[tokio::test]
async fn prompt_streams_updates_then_end_turn() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let session_id = client.new_session().await;

    let (resp, updates) = client
        .request_with_updates(
            7,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hello brave world" }]
            }),
        )
        .await;

    assert_eq!(resp["result"]["stopReason"], "end_turn");
    assert!(
        !updates.is_empty(),
        "expected streamed session/update notifications"
    );
    let mut combined = String::new();
    let mut message_ids = std::collections::HashSet::new();
    for update in &updates {
        assert_eq!(update["method"], "session/update");
        assert_eq!(update["params"]["sessionId"], session_id);
        let u = &update["params"]["update"];
        assert_eq!(u["sessionUpdate"], "agent_message_chunk");
        assert_eq!(u["content"]["type"], "text");
        combined.push_str(u["content"]["text"].as_str().unwrap());
        message_ids.insert(u["messageId"].as_str().unwrap().to_string());
    }
    assert!(
        combined.contains("hello"),
        "combined delta text: {combined:?}"
    );
    assert!(
        combined.contains("world"),
        "combined delta text: {combined:?}"
    );
    assert_eq!(
        message_ids.len(),
        1,
        "all deltas of one turn share a messageId"
    );
}

#[tokio::test]
async fn cancel_during_stream_ends_turn_cancelled_promptly() {
    let server = AcpServer::in_process(Arc::new(EchoResponder::with_delay(Duration::from_millis(
        150,
    ))));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 9, "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "one two three four five six seven eight" }]
            }
        }))
        .await;

    // Read at least one streamed delta, proving the turn is mid-stream.
    let first = client.recv().await;
    assert_eq!(first["method"], "session/update");

    // ACP cancel is a notification (no id).
    client
        .send(&json!({
            "jsonrpc": "2.0", "method": "session/cancel",
            "params": { "sessionId": session_id }
        }))
        .await;

    let (resp, _updates) = client.recv_until_response(&json!(9)).await;
    assert_eq!(
        resp["result"]["stopReason"], "cancelled",
        "cancelled turn response: {resp}"
    );
}

#[tokio::test]
async fn unknown_method_gets_method_not_found() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let msg = client
        .request_no_updates(41, "bogus/method", json!({}))
        .await;
    assert_eq!(msg["id"], 41);
    assert_eq!(msg["error"]["code"], -32601);
    assert!(
        msg["error"]["message"]
            .as_str()
            .unwrap()
            .contains("bogus/method")
    );
}

#[tokio::test]
async fn malformed_json_frame_recovers_to_valid_request() {
    let (mut client, _handle) = spawn_pair(echo_server());

    // Body is not JSON, but framing (Content-Length) is correct.
    client.send_raw(b"Content-Length: 8\r\n\r\nnotjson!").await;
    let err = client.recv().await;
    assert_eq!(err["error"]["code"], -32700);
    assert_eq!(err["id"], serde_json::Value::Null);

    // Garbage header block, then a valid frame: resynchronise.
    client.send_raw(b"Garbage-Header\r\n\r\n").await;
    let err = client.recv().await;
    assert_eq!(err["error"]["code"], -32700);

    // Server is still alive and answers a valid handshake.
    let msg = client.initialize().await;
    assert_eq!(msg["result"]["protocolVersion"], 1);
}

#[tokio::test]
async fn eof_on_input_shuts_down_cleanly() {
    let (mut client, handle) = spawn_pair(echo_server());
    client.initialize().await;
    client.new_session().await;
    // Drop the write half: the server sees EOF and its loop ends.
    drop(client);
    tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("server did not exit on EOF")
        .expect("server task panicked");
}

#[tokio::test]
async fn prompt_on_unknown_session_is_invalid_params() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let msg = client
        .request_no_updates(
            5,
            "session/prompt",
            json!({
                "sessionId": "no-such-session",
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602);
}

#[tokio::test]
async fn empty_prompt_is_end_turn_noop() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let session_id = client.new_session().await;
    let msg = client
        .request_no_updates(
            6,
            "session/prompt",
            json!({ "sessionId": session_id, "prompt": [] }),
        )
        .await;
    assert_eq!(msg["result"]["stopReason"], "end_turn");
}

/// In-memory `SessionPort` fake for gateway-projection tests. Records
/// calls; owns no database file.
#[derive(Default)]
struct FakeSessionPort {
    ensured: Mutex<Vec<EnsureSessionRequest>>,
    messages: Mutex<Vec<(String, MessageRecord)>>,
    fail_append: bool,
}

#[async_trait::async_trait]
impl SessionPort for FakeSessionPort {
    async fn ensure_session(
        &self,
        request: EnsureSessionRequest,
    ) -> ContractsResult<SessionRecord> {
        self.ensured.lock().await.push(request.clone());
        Ok(SessionRecord {
            session_id: request.session_id,
            source: request.source,
            parent_session_id: request.parent_session_id,
            created: true,
        })
    }

    async fn append_messages(&self, request: AppendMessagesRequest) -> ContractsResult<usize> {
        if self.fail_append {
            return Err(ContractsError::Backend("fake store down".into()));
        }
        let count = request.messages.len();
        let mut guard = self.messages.lock().await;
        for m in request.messages {
            guard.push((request.session_id.to_string(), m));
        }
        Ok(count)
    }

    async fn load_messages(&self, session_id: &SessionId) -> ContractsResult<Vec<MessageRecord>> {
        let guard = self.messages.lock().await;
        Ok(guard
            .iter()
            .filter(|(sid, _)| sid == &session_id.to_string())
            .map(|(_, m)| m.clone())
            .collect())
    }
}

#[tokio::test]
async fn gateway_projection_persists_via_session_port() {
    let port = Arc::new(FakeSessionPort::default());
    let server = AcpServer::gateway_projection(
        port.clone() as Arc<dyn SessionPort>,
        Arc::new(EchoResponder::new()),
    );
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    {
        let ensured = port.ensured.lock().await;
        assert_eq!(ensured.len(), 1);
        assert_eq!(ensured[0].source, "acp");
        assert_eq!(ensured[0].session_id, SessionId::new(session_id.clone()));
    }

    let (resp, updates) = client
        .request_with_updates(
            11,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "persist me" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn");
    assert!(!updates.is_empty());

    // User message persisted before execution; assistant reply after.
    // (The assistant append races the response only by banker's luck in
    // ordering — both happen in the prompt task before the reply is
    // written, so by the time we read the response they have landed.)
    let messages = port.messages.lock().await;
    let roles: Vec<&str> = messages.iter().map(|(_, m)| m.role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant"]);
    assert_eq!(messages[0].1.content.as_deref(), Some("persist me"));
    assert!(
        messages[1]
            .1
            .content
            .as_deref()
            .unwrap()
            .contains("persist")
    );
}

#[tokio::test]
async fn gateway_projection_store_failure_surfaces_as_internal_error() {
    let port = Arc::new(FakeSessionPort {
        fail_append: true,
        ..Default::default()
    });
    let server =
        AcpServer::gateway_projection(port as Arc<dyn SessionPort>, Arc::new(EchoResponder::new()));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let msg = client
        .request_no_updates(
            12,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32603);
}

// ---- authenticate ----------------------------------------------------------

#[tokio::test]
async fn initialize_advertises_terminal_auth_only_without_provider() {
    let (mut client, _handle) = spawn_pair(echo_server());
    let msg = client.initialize().await;
    let methods = msg["result"]["authMethods"].as_array().unwrap();
    assert_eq!(methods.len(), 1);
    assert_eq!(methods[0]["id"], "hermes-setup");
    assert_eq!(methods[0]["type"], "terminal");
}

#[tokio::test]
async fn authenticate_accepts_only_advertised_methods() {
    let server = echo_server().with_auth_provider("anthropic");
    let (mut client, _handle) = spawn_pair(server);
    let msg = client.initialize().await;
    let methods = msg["result"]["authMethods"].as_array().unwrap();
    assert_eq!(methods.len(), 2);
    assert_eq!(methods[0]["id"], "anthropic");
    assert_eq!(methods[1]["id"], "hermes-setup");

    // Configured provider and terminal setup both succeed (ids are
    // matched case-insensitively, upstream-style).
    for (id, method_id) in [(21, "anthropic"), (22, "Anthropic"), (23, "hermes-setup")] {
        let msg = client
            .request_no_updates(id, "authenticate", json!({ "methodId": method_id }))
            .await;
        assert_eq!(msg["result"], json!({}), "method {method_id}: {msg}");
    }

    // Unknown method: honest auth_required naming the id.
    let msg = client
        .request_no_updates(24, "authenticate", json!({ "methodId": "bogus" }))
        .await;
    assert_eq!(msg["error"]["code"], -32000);
    assert!(
        msg["error"]["message"].as_str().unwrap().contains("bogus"),
        "{msg}"
    );

    // Missing methodId is invalid params, not auth_required.
    let msg = client
        .request_no_updates(25, "authenticate", json!({}))
        .await;
    assert_eq!(msg["error"]["code"], -32602);
}

#[tokio::test]
async fn authenticate_terminal_setup_fails_until_credentials_exist() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let msg = client
        .request_no_updates(26, "authenticate", json!({ "methodId": "hermes-setup" }))
        .await;
    assert_eq!(msg["error"]["code"], -32000);
    assert!(
        msg["error"]["message"]
            .as_str()
            .unwrap()
            .contains("hermes-agent acp --setup"),
        "{msg}"
    );
}

// ---- session/load + resume -------------------------------------------------

/// Responder with a stored history the server can replay.
struct HistoryResponder {
    histories: std::collections::HashMap<String, Vec<MessageRecord>>,
}

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for HistoryResponder {
    fn supports_load(&self) -> bool {
        true
    }

    async fn load_history(&self, session_id: &str) -> Option<Vec<MessageRecord>> {
        self.histories.get(session_id).cloned()
    }

    async fn respond(
        &self,
        request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        let _ = deltas
            .send(format!("continued: {}", request.prompt_text()))
            .await;
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

fn stored_record(role: &str, content: &str) -> MessageRecord {
    MessageRecord {
        role: role.to_owned(),
        content: Some(content.to_owned()),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp: 0.0,
        message_uid: None,
    }
}

fn history_server() -> AcpServer {
    let mut histories = std::collections::HashMap::new();
    histories.insert(
        "known-session".to_string(),
        vec![
            stored_record("system", "seeded system prompt"),
            stored_record("user", "earlier question"),
            stored_record("assistant", "earlier answer"),
        ],
    );
    AcpServer::in_process(Arc::new(HistoryResponder { histories }))
}

#[tokio::test]
async fn load_replays_history_before_responding_then_prompt_continues() {
    let (mut client, _handle) = spawn_pair(history_server());
    let init = client.initialize().await;
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);
    assert_eq!(
        init["result"]["agentCapabilities"]["sessionCapabilities"]["resume"],
        json!({})
    );

    // Unknown session: invalid params, no replay.
    let msg = client
        .request_no_updates(
            31,
            "session/load",
            json!({ "sessionId": "no-such", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602);

    // Known session: user/assistant chunks replay BEFORE the response
    // (system seed is not replayed); response itself is `{}`.
    let (resp, updates) = client
        .request_with_updates(
            32,
            "session/load",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(resp["result"], json!({}));
    assert_eq!(updates.len(), 2, "replayed updates: {updates:?}");
    assert_eq!(
        updates[0]["params"]["update"]["sessionUpdate"],
        "user_message_chunk"
    );
    assert_eq!(
        updates[0]["params"]["update"]["content"]["text"],
        "earlier question"
    );
    assert_eq!(
        updates[1]["params"]["update"]["sessionUpdate"],
        "agent_message_chunk"
    );
    assert_eq!(
        updates[1]["params"]["update"]["content"]["text"],
        "earlier answer"
    );

    // The loaded session is registered: prompting it continues it.
    let (resp, updates) = client
        .request_with_updates(
            33,
            "session/prompt",
            json!({
                "sessionId": "known-session",
                "prompt": [{ "type": "text", "text": "next question" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn");
    assert!(updates.iter().any(|u| {
        u["params"]["update"]["content"]["text"]
            .as_str()
            .is_some_and(|t| t.contains("next question"))
    }));
}

#[tokio::test]
async fn resume_unknown_mints_fresh_session_known_keeps_id() {
    let (mut client, _handle) = spawn_pair(history_server());
    client.initialize().await;

    let (resp, updates) = client
        .request_with_updates(
            34,
            "session/resume",
            json!({ "sessionId": "never-seen", "cwd": "/tmp" }),
        )
        .await;
    let fresh = resp["result"]["sessionId"].as_str().unwrap().to_string();
    assert!(!fresh.is_empty());
    assert_ne!(fresh, "never-seen");
    assert!(updates.is_empty(), "fresh session has nothing to replay");

    let (resp, updates) = client
        .request_with_updates(
            35,
            "session/resume",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(resp["result"]["sessionId"], "known-session");
    assert_eq!(updates.len(), 2);
}

#[tokio::test]
async fn load_unsupported_responder_refuses_honestly() {
    let (mut client, _handle) = spawn_pair(echo_server());
    let init = client.initialize().await;
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], false);
    assert!(
        init["result"]["agentCapabilities"]["sessionCapabilities"]
            .get("resume")
            .is_none()
    );
    let msg = client
        .request_no_updates(
            36,
            "session/load",
            json!({ "sessionId": "whatever", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602);
    assert!(
        msg["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not supported"),
        "{msg}"
    );
}

// ---- AgentResponder (real agent loop over a scripted transport) ------------

struct EmptyRegistry;

#[async_trait::async_trait]
impl hermes_contracts::ToolRegistry for EmptyRegistry {
    async fn dispatch(
        &self,
        _call: hermes_contracts::ToolCall,
    ) -> hermes_contracts::ContractsResult<Value> {
        Err(ContractsError::Backend("no tools in test registry".into()))
    }

    fn register(&self, _spec: hermes_contracts::ToolSpec) -> hermes_contracts::ContractsResult<()> {
        Ok(())
    }

    fn list(&self) -> Vec<hermes_contracts::ToolSpec> {
        Vec::new()
    }

    fn describe(&self, _name: &str) -> Option<hermes_contracts::ToolSpec> {
        None
    }
}

struct TestFactory {
    transport: Arc<hermes_llm::FakeTransport>,
    port: Arc<FakeSessionPort>,
    build_error: Option<String>,
}

#[async_trait::async_trait]
impl hermes_acp::AgentFactory for TestFactory {
    async fn build_agent(
        &self,
        _session_id: &str,
        cancel: hermes_agent::CancellationToken,
        observer: Arc<dyn hermes_agent::TurnObserver>,
    ) -> Result<hermes_agent::Agent, String> {
        if let Some(error) = &self.build_error {
            return Err(error.clone());
        }
        let mut config = hermes_agent::AgentConfig::new("fake-model");
        config.source = "acp".to_owned();
        Ok(hermes_agent::Agent::new(
            self.transport.clone() as Arc<dyn hermes_llm::Transport>,
            self.port.clone() as Arc<dyn SessionPort>,
            Arc::new(EmptyRegistry),
            config,
        )
        .with_cancel_token(cancel)
        .with_observer(observer))
    }

    async fn load_messages(&self, session_id: &str) -> Result<Vec<MessageRecord>, String> {
        self.port
            .load_messages(&SessionId::new(session_id))
            .await
            .map_err(|e| e.to_string())
    }
}

fn agent_server(
    factory: TestFactory,
) -> (
    AcpServer,
    Arc<hermes_llm::FakeTransport>,
    Arc<FakeSessionPort>,
) {
    let transport = factory.transport.clone();
    let port = factory.port.clone();
    let server =
        AcpServer::in_process(Arc::new(hermes_acp::AgentResponder::new(Arc::new(factory))));
    (server, transport, port)
}

#[tokio::test]
async fn agent_responder_runs_real_turn_and_persists() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    transport.script_stream([Ok(vec![
        hermes_llm::NormalizedEvent::TextDelta("hello ".to_owned()),
        hermes_llm::NormalizedEvent::TextDelta("from fake".to_owned()),
        hermes_llm::NormalizedEvent::Finish {
            reason: Some("stop".to_owned()),
        },
    ])]);
    let factory = TestFactory {
        transport,
        port: Arc::new(FakeSessionPort::default()),
        build_error: None,
    };
    let (server, _transport, port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);

    let init = client.initialize().await;
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);

    let session_id = client.new_session().await;
    let (resp, updates) = client
        .request_with_updates(
            41,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi there" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "resp: {resp}");
    let combined: String = updates
        .iter()
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(combined, "hello from fake");

    // The agent loop persisted user-before-execute + assistant reply
    // through the factory's SessionPort (no ACP-layer double write).
    let messages = port.messages.lock().await;
    let roles: Vec<&str> = messages.iter().map(|(_, m)| m.role.as_str()).collect();
    assert_eq!(roles, ["user", "assistant"]);
    assert_eq!(messages[0].1.content.as_deref(), Some("hi there"));
    assert!(
        messages[1]
            .1
            .content
            .as_deref()
            .unwrap()
            .contains("hello from fake")
    );
    drop(messages);

    // The persisted session loads back through session/load.
    let (resp, updates) = client
        .request_with_updates(
            42,
            "session/load",
            json!({ "sessionId": session_id, "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(resp["result"], json!({}));
    let replayed: Vec<&str> = updates
        .iter()
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0], "hi there");
    assert!(replayed[1].contains("hello from fake"));
}

#[tokio::test]
async fn agent_responder_factory_error_surfaces_as_refusal_text() {
    let factory = TestFactory {
        transport: Arc::new(hermes_llm::FakeTransport::new()),
        port: Arc::new(FakeSessionPort::default()),
        build_error: Some("no LLM API key configured: set OPENAI_API_KEY".to_owned()),
    };
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    let (resp, updates) = client
        .request_with_updates(
            43,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "refusal");
    let combined: String = updates
        .iter()
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert!(
        combined.contains("no LLM API key configured"),
        "error text must reach the client, got: {combined:?}"
    );
}
