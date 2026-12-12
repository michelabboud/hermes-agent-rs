//! Wire-level ACP tests over `tokio::io::duplex` (in-memory, no ports,
//! no stdio capture). The client speaks NDJSON (one JSON object per
//! line) with hand-rolled line framing, independently of the crate's
//! reader, so the ACP v1 stdio format itself is under test. One
//! test at the end exercises the explicit `Content-Length` entry.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use hermes_acp::framing::FrameReader;
use hermes_acp::responder::EchoResponder;
use hermes_acp::server::AcpServer;
use hermes_contracts::{
    AppendMessagesRequest, ContractsError, ContractsResult, EnsureSessionRequest, MessageRecord,
    SessionId, SessionPort, SessionRecord,
};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream};
use tokio::sync::Mutex;

const TIMEOUT: Duration = Duration::from_secs(5);

struct Client {
    write: tokio::io::WriteHalf<DuplexStream>,
    reader: BufReader<tokio::io::ReadHalf<DuplexStream>>,
}

impl Client {
    async fn send_raw(&mut self, bytes: &[u8]) {
        self.write.write_all(bytes).await.unwrap();
        self.write.flush().await.unwrap();
    }

    async fn send(&mut self, value: &Value) {
        let mut body = serde_json::to_vec(value).unwrap();
        body.push(b'\n');
        self.send_raw(&body).await;
    }

    /// Half-close the write side: the server sees EOF on input
    /// while this client can still read its replies.
    async fn close_write(&mut self) {
        let _ = self.write.shutdown().await;
    }

    async fn recv(&mut self) -> Value {
        let mut line = Vec::new();
        let n = tokio::time::timeout(TIMEOUT, self.reader.read_until(b'\n', &mut line))
            .await
            .expect("timed out waiting for a line (server hung?)")
            .expect("line read io error");
        assert!(n > 0, "server closed the stream unexpectedly");
        serde_json::from_slice(&line).expect("server sent invalid JSON line")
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

fn spawn_pair(server: AcpServer) -> (Client, tokio::task::JoinHandle<std::io::Result<()>>) {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (client_read, client_write) = tokio::io::split(client_io);
    let (server_read, server_write) = tokio::io::split(server_io);
    let handle = tokio::spawn(async move { server.run(server_read, server_write).await });
    let client = Client {
        write: client_write,
        reader: BufReader::new(client_read),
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
    let res = tokio::time::timeout(TIMEOUT, handle)
        .await
        .unwrap()
        .unwrap();
    assert!(res.is_ok(), "clean EOF must serve Ok, got {res:?}");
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
async fn malformed_ndjson_line_recovers_to_valid_request() {
    let (mut client, _handle) = spawn_pair(echo_server());

    // A garbage line is not JSON: one parse error, null id, and
    // the next line is a fresh message (NDJSON resync).
    client.send_raw(b"notjson!\n").await;
    let err = client.recv().await;
    assert_eq!(err["error"]["code"], -32700);
    assert_eq!(err["id"], serde_json::Value::Null);

    // Garbage again, then a blank separator line (silently
    // skipped: the next message read must be the parse error for
    // the second garbage line, nothing for the blank line).
    client.send_raw(b"Garbage-Header\n\n").await;
    let err = client.recv().await;
    assert_eq!(err["error"]["code"], -32700);

    // Server is still alive and answers a valid handshake.
    let msg = client.initialize().await;
    assert_eq!(msg["result"]["protocolVersion"], 1);
}

#[tokio::test]
async fn partial_final_line_at_eof_is_processed() {
    let (mut client, handle) = spawn_pair(echo_server());

    // A complete JSON message without its trailing newline,
    // followed by EOF, is still processed (only a blank partial
    // final line is dropped).
    let body = serde_json::to_vec(&json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": { "protocolVersion": 1, "clientCapabilities": {}, "clientInfo": { "name": "t", "version": "0" } }
    }))
    .unwrap();
    client.send_raw(&body).await;
    client.close_write().await;

    let msg = client.recv().await;
    assert_eq!(msg["id"], 1);
    assert_eq!(msg["result"]["protocolVersion"], 1);
    let res = tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("server did not exit on EOF")
        .expect("server task panicked");
    assert!(res.is_ok(), "clean EOF must serve Ok, got {res:?}");
}

#[tokio::test]
async fn oversized_ndjson_line_closes_stream_and_errors() {
    let (mut client, handle) = spawn_pair(echo_server());
    client.initialize().await;

    let Client {
        mut write,
        mut reader,
    } = client;
    tokio::spawn(async move {
        // ~70 MiB with no newline: past the 64 MiB line cap.
        let chunk = vec![b'a'; 64 * 1024];
        for _ in 0..1100 {
            if write.write_all(&chunk).await.is_err() {
                break;
            }
        }
        let _ = write.flush().await;
    });

    // One parse error, then the server closes the stream instead
    // of retrying the remaining bytes as fresh lines.
    let mut line = Vec::new();
    let n = tokio::time::timeout(Duration::from_secs(15), reader.read_until(b'\n', &mut line))
        .await
        .expect("timed out waiting for oversized parse error")
        .expect("read io error");
    assert!(n > 0, "expected a parse error line before close");
    let err: Value = serde_json::from_slice(&line).expect("parse error line is JSON");
    assert_eq!(err["error"]["code"], -32700);

    let mut extra = Vec::new();
    let n = tokio::time::timeout(TIMEOUT, reader.read_until(b'\n', &mut extra))
        .await
        .expect("timed out waiting for stream close")
        .expect("read io error");
    assert_eq!(n, 0, "stream must close after an oversized line");

    let res = tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("server did not exit")
        .expect("server task panicked");
    assert!(
        res.is_err(),
        "oversized line must not be reported as clean success"
    );
}

#[tokio::test]
async fn eof_on_input_shuts_down_cleanly() {
    let (mut client, handle) = spawn_pair(echo_server());
    client.initialize().await;
    client.new_session().await;
    // Drop the write half: the server sees EOF and its loop ends.
    drop(client);
    let res = tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("server did not exit on EOF")
        .expect("server task panicked");
    assert!(res.is_ok(), "clean EOF must serve Ok, got {res:?}");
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

    async fn load_history(&self, session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        Ok(self.histories.get(session_id).cloned())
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

    // ACP v1 resume registers WITHOUT replaying history (only
    // session/load replays).
    let (resp, updates) = client
        .request_with_updates(
            35,
            "session/resume",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(resp["result"]["sessionId"], "known-session");
    assert!(
        updates.is_empty(),
        "resume must not replay history updates: {updates:?}"
    );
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
    seen_cwd: Arc<std::sync::Mutex<Option<String>>>,
}

#[async_trait::async_trait]
impl hermes_acp::AgentFactory for TestFactory {
    async fn build_agent(
        &self,
        _session_id: &str,
        cwd: &str,
        cancel: hermes_agent::CancellationToken,
        observer: Arc<dyn hermes_agent::TurnObserver>,
    ) -> Result<hermes_agent::Agent, String> {
        *self.seen_cwd.lock().unwrap() = Some(cwd.to_owned());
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
    let seen_cwd = Arc::new(std::sync::Mutex::new(None));
    let factory = TestFactory {
        transport,
        port: Arc::new(FakeSessionPort::default()),
        build_error: None,
        seen_cwd: Arc::clone(&seen_cwd),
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
    // The session cwd from session/new reached the agent factory.
    assert_eq!(seen_cwd.lock().unwrap().as_deref(), Some("/tmp"));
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
        seen_cwd: Arc::new(std::sync::Mutex::new(None)),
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
    // The refusal payload also carries the short failure detail.
    let detail = resp["result"]["errorDetail"]
        .as_str()
        .expect("refusal must carry errorDetail");
    assert!(detail.contains("agent_build_failed"), "{detail}");
    assert!(detail.contains("no LLM API key configured"), "{detail}");
    assert!(detail.chars().count() <= 200, "{detail}");
}

// ---- session control / method honesty regressions ---------------------------

/// Counts how many turns actually ran.
struct CountingResponder {
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for CountingResponder {
    async fn respond(
        &self,
        _request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let _ = deltas.send("ok".to_owned()).await;
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

/// Slow responder whose post-cancel cleanup is observable: between
/// noticing cancellation and actually exiting it sleeps `cleanup`,
/// then sets `exited`. A cancel path that replies without joining
/// loses that race deterministically.
struct SlowCleanupResponder {
    exited: Arc<AtomicBool>,
    delay: Duration,
    cleanup: Duration,
}

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for SlowCleanupResponder {
    async fn respond(
        &self,
        request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        for word in request.prompt_text().split_whitespace() {
            if request.cancel.is_cancelled() {
                tokio::time::sleep(self.cleanup).await;
                self.exited.store(true, Ordering::SeqCst);
                return Ok(hermes_acp::StopReason::Cancelled);
            }
            if deltas.send(word.to_owned()).await.is_err() {
                tokio::time::sleep(self.cleanup).await;
                self.exited.store(true, Ordering::SeqCst);
                return Ok(hermes_acp::StopReason::Cancelled);
            }
            tokio::time::sleep(self.delay).await;
        }
        if request.cancel.is_cancelled() {
            tokio::time::sleep(self.cleanup).await;
            self.exited.store(true, Ordering::SeqCst);
            return Ok(hermes_acp::StopReason::Cancelled);
        }
        self.exited.store(true, Ordering::SeqCst);
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

/// Slow echo responder that can also load a stored history.
struct SlowHistoryResponder {
    delay: Duration,
    histories: std::collections::HashMap<String, Vec<MessageRecord>>,
}

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for SlowHistoryResponder {
    fn supports_load(&self) -> bool {
        true
    }

    async fn load_history(&self, session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        Ok(self.histories.get(session_id).cloned())
    }

    async fn respond(
        &self,
        request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        for word in request.prompt_text().split_whitespace() {
            if request.cancel.is_cancelled() {
                return Ok(hermes_acp::StopReason::Cancelled);
            }
            if deltas.send(word.to_owned()).await.is_err() {
                return Ok(hermes_acp::StopReason::Cancelled);
            }
            tokio::time::sleep(self.delay).await;
        }
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

/// Responder whose history store always fails.
struct FailingHistoryResponder;

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for FailingHistoryResponder {
    fn supports_load(&self) -> bool {
        true
    }

    async fn load_history(&self, _session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        Err("fake store down".to_owned())
    }

    async fn respond(
        &self,
        _request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        let _ = deltas.send("ok".to_owned()).await;
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

/// Streams one delta, then fails with a long error.
struct ErrAfterDeltaResponder {
    error: String,
}

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for ErrAfterDeltaResponder {
    async fn respond(
        &self,
        _request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        let _ = deltas.send("partial reply".to_owned()).await;
        Err(hermes_acp::responder::ResponderError(self.error.clone()))
    }
}

#[tokio::test]
async fn session_methods_before_initialize_are_refused() {
    let (mut client, _handle) = spawn_pair(echo_server());

    let msg = client
        .request_no_updates(1, "session/new", json!({ "cwd": "/tmp" }))
        .await;
    assert_eq!(msg["error"]["code"], -32002, "{msg}");

    let msg = client
        .request_no_updates(
            2,
            "session/prompt",
            json!({
                "sessionId": "whatever",
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32002, "{msg}");

    // After initialize the same methods work.
    client.initialize().await;
    let session_id = client.new_session().await;
    assert!(!session_id.is_empty());
}

#[tokio::test]
async fn notification_form_prompt_is_not_executed() {
    let calls = Arc::new(AtomicUsize::new(0));
    let server = AcpServer::in_process(Arc::new(CountingResponder {
        calls: Arc::clone(&calls),
    }));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    // session/prompt WITHOUT an id: a notification-shaped request.
    client
        .send(&json!({
            "jsonrpc": "2.0", "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "must not run" }]
            }
        }))
        .await;
    // A following ordinary request proves what the server did with it.
    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 99, "method": "session/new",
            "params": { "cwd": "/tmp" }
        }))
        .await;

    let mut saw_updates = false;
    loop {
        let msg = client.recv().await;
        if msg.get("method").and_then(Value::as_str) == Some("session/update") {
            saw_updates = true;
            continue;
        }
        if msg.get("id") == Some(&json!(99)) {
            assert!(msg["result"]["sessionId"].is_string(), "{msg}");
            break;
        }
        // The only other lawful message is the null-id refusal.
        assert_eq!(msg["id"], Value::Null, "{msg}");
        assert_eq!(msg["error"]["code"], -32600, "{msg}");
    }
    assert!(!saw_updates, "notification-form prompt must not stream");
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "notification-form prompt must not execute a turn"
    );

    // A real prompt request still runs exactly one turn.
    let (resp, _updates) = client
        .request_with_updates(
            50,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn concurrent_prompt_rejected_first_completes() {
    let server = AcpServer::in_process(Arc::new(EchoResponder::with_delay(Duration::from_millis(
        100,
    ))));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 10, "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "one two three four five six" }]
            }
        }))
        .await;
    // First streamed delta proves turn 10 is active.
    let first = client.recv().await;
    assert_eq!(first["method"], "session/update");

    // A second prompt on the same session is refused, busy.
    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 11, "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "second prompt here" }]
            }
        }))
        .await;
    let (resp11, updates1) = client.recv_until_response(&json!(11)).await;
    assert_eq!(resp11["error"]["code"], -32003, "{resp11}");
    assert!(
        resp11["error"]["message"]
            .as_str()
            .unwrap()
            .contains("busy"),
        "{resp11}"
    );

    // The first turn was not replaced or cancelled: it completes.
    let (resp10, updates2) = client.recv_until_response(&json!(10)).await;
    assert_eq!(resp10["result"]["stopReason"], "end_turn", "{resp10}");
    let combined: String = updates1
        .iter()
        .chain(updates2.iter())
        .chain(std::iter::once(&first))
        .filter_map(|u| {
            u["params"]["update"]["content"]["text"]
                .as_str()
                .map(str::to_owned)
        })
        .collect::<Vec<_>>()
        .join("");
    for word in ["one", "two", "three", "four", "five", "six"] {
        assert!(
            combined.contains(word),
            "first turn lost {word}: {combined:?}"
        );
    }
    assert!(
        !combined.contains("second"),
        "rejected prompt must not stream: {combined:?}"
    );

    // The slot is free again afterwards (generation cleanup).
    let (resp12, _updates) = client
        .request_with_updates(
            12,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "again now" }]
            }),
        )
        .await;
    assert_eq!(resp12["result"]["stopReason"], "end_turn", "{resp12}");
}

#[tokio::test]
async fn cancel_joins_responder_before_replying() {
    let exited = Arc::new(AtomicBool::new(false));
    let server = AcpServer::in_process(Arc::new(SlowCleanupResponder {
        exited: Arc::clone(&exited),
        delay: Duration::from_millis(80),
        cleanup: Duration::from_millis(300),
    }));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 30, "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "one two three four five six seven eight" }]
            }
        }))
        .await;
    let first = client.recv().await;
    assert_eq!(first["method"], "session/update");

    // Cancel as a request: its reply must wait for the join.
    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 31, "method": "session/cancel",
            "params": { "sessionId": session_id }
        }))
        .await;

    // The prompt reply and the cancel reply race each other after
    // the join; either order is lawful. What must hold: the
    // responder had exited by the time the cancel reply arrived.
    let mut saw_prompt_response = false;
    let mut exited_at_cancel_reply: Option<bool> = None;
    loop {
        let msg = client.recv().await;
        if msg.get("method").and_then(Value::as_str) == Some("session/update") {
            continue;
        }
        if msg.get("id") == Some(&json!(30)) {
            assert_eq!(msg["result"]["stopReason"], "cancelled", "{msg}");
            saw_prompt_response = true;
            if exited_at_cancel_reply.is_some() {
                break;
            }
            continue;
        }
        if msg.get("id") == Some(&json!(31)) {
            assert_eq!(msg["result"], Value::Null, "{msg}");
            exited_at_cancel_reply = Some(exited.load(Ordering::SeqCst));
            if saw_prompt_response {
                break;
            }
            continue;
        }
        panic!("unexpected message: {msg}");
    }
    assert!(saw_prompt_response, "prompt must reply cancelled");
    assert_eq!(
        exited_at_cancel_reply,
        Some(true),
        "cancel replied before the responder actually exited"
    );
}

#[tokio::test]
async fn load_and_resume_refused_while_prompt_active() {
    let mut histories = std::collections::HashMap::new();
    histories.insert(
        "known-session".to_string(),
        vec![
            stored_record("user", "earlier question"),
            stored_record("assistant", "earlier answer"),
        ],
    );
    let server = AcpServer::in_process(Arc::new(SlowHistoryResponder {
        delay: Duration::from_millis(120),
        histories,
    }));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;

    let (resp, updates) = client
        .request_with_updates(
            31,
            "session/load",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(resp["result"], json!({}));
    assert_eq!(updates.len(), 2);

    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 32, "method": "session/prompt",
            "params": {
                "sessionId": "known-session",
                "prompt": [{ "type": "text", "text": "one two three four" }]
            }
        }))
        .await;
    let first = client.recv().await;
    assert_eq!(first["method"], "session/update");

    for (id, method) in [(33, "session/load"), (34, "session/resume")] {
        client
            .send(&json!({
                "jsonrpc": "2.0", "id": id, "method": method,
                "params": { "sessionId": "known-session", "cwd": "/tmp" }
            }))
            .await;
        let (resp, _updates) = client.recv_until_response(&json!(id)).await;
        assert_eq!(resp["error"]["code"], -32003, "{method}: {resp}");
        assert!(
            resp["error"]["message"]
                .as_str()
                .unwrap()
                .contains("refused"),
            "{resp}"
        );
    }

    let (resp32, _updates) = client.recv_until_response(&json!(32)).await;
    assert_eq!(resp32["result"]["stopReason"], "end_turn", "{resp32}");

    // Idle again: load succeeds and replays.
    let (resp, updates) = client
        .request_with_updates(
            35,
            "session/load",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(resp["result"], json!({}));
    assert_eq!(updates.len(), 2);
}

#[tokio::test]
async fn load_store_failure_is_internal_error_and_registers_nothing() {
    let server = AcpServer::in_process(Arc::new(FailingHistoryResponder));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;

    let msg = client
        .request_no_updates(
            41,
            "session/load",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32603, "{msg}");

    // No synthesized empty session was registered for the id.
    let msg = client
        .request_no_updates(
            42,
            "session/prompt",
            json!({
                "sessionId": "known-session",
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");

    let msg = client
        .request_no_updates(
            43,
            "session/resume",
            json!({ "sessionId": "known-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32603, "{msg}");
}

#[tokio::test]
async fn refusal_after_partial_stream_carries_error_detail() {
    let error = format!("HTTP 401 unauthorized: {}", "x".repeat(150));
    let server = AcpServer::in_process(Arc::new(ErrAfterDeltaResponder { error }));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    let (resp, updates) = client
        .request_with_updates(
            60,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "refusal", "{resp}");
    let combined: String = updates
        .iter()
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(combined, "partial reply");
    let detail = resp["result"]["errorDetail"]
        .as_str()
        .expect("refusal after streaming must carry errorDetail");
    assert!(detail.starts_with("HTTP 401"), "{detail}");
    assert!(detail.chars().count() <= 200, "{detail}");
}

#[tokio::test]
async fn eof_cancels_and_joins_active_turn() {
    let exited = Arc::new(AtomicBool::new(false));
    let server = AcpServer::in_process(Arc::new(SlowCleanupResponder {
        exited: Arc::clone(&exited),
        delay: Duration::from_millis(80),
        cleanup: Duration::from_millis(300),
    }));
    let (mut client, handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 70, "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "one two three four five six seven eight" }]
            }
        }))
        .await;
    let first = client.recv().await;
    assert_eq!(first["method"], "session/update");

    // EOF: the serve loop must cancel + join, not abandon the turn.
    client.close_write().await;
    let res = tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("server did not exit on EOF")
        .expect("server task panicked");
    assert!(res.is_ok(), "clean EOF must serve Ok, got {res:?}");
    assert!(
        exited.load(Ordering::SeqCst),
        "server returned before the cancelled responder exited"
    );
}

#[tokio::test]
async fn framed_entry_point_still_serves_content_length() {
    let server = echo_server();
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (client_read, mut client_write) = tokio::io::split(client_io);
    let (server_read, server_write) = tokio::io::split(server_io);
    let handle = tokio::spawn(async move { server.run_framed(server_read, server_write).await });
    let mut framed = FrameReader::new(client_read);

    let body = serde_json::to_vec(&json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": { "protocolVersion": 1, "clientCapabilities": {}, "clientInfo": { "name": "t", "version": "0" } }
    }))
    .unwrap();
    let mut frame = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
    frame.extend_from_slice(&body);
    client_write.write_all(&frame).await.unwrap();
    client_write.flush().await.unwrap();

    let resp = tokio::time::timeout(TIMEOUT, framed.read_frame())
        .await
        .expect("timed out waiting for framed response")
        .expect("framed read io error");
    match resp {
        hermes_acp::framing::Frame::Body(bytes) => {
            let value: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["result"]["protocolVersion"], 1);
        }
        other => panic!("expected framed body, got {other:?}"),
    }
    // Shutdown (not mere drop) delivers EOF to the server's read
    // half while the framed reader still exists.
    let _ = client_write.shutdown().await;
    drop(client_write);
    let res = tokio::time::timeout(TIMEOUT, handle)
        .await
        .expect("framed server did not exit")
        .expect("server task panicked");
    assert!(res.is_ok(), "clean EOF must serve Ok, got {res:?}");
}
