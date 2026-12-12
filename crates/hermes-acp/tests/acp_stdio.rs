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
        if u["sessionUpdate"] == "available_commands_update" {
            // Sent after session/new; not part of this turn's deltas.
            continue;
        }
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
            .send(hermes_acp::TurnEvent::Text(format!(
                "continued: {}",
                request.prompt_text()
            )))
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
    // The only lawful pre-response update here is a leftover
    // available_commands_update from the previous resume's reply.
    let replayed: Vec<&Value> = updates
        .iter()
        .filter(|u| u["params"]["update"]["sessionUpdate"] != "available_commands_update")
        .collect();
    assert!(
        replayed.is_empty(),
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

/// Tool registry recording dispatch and returning a fixed ok body,
/// louder than `EmptyRegistry` (which errors every call).
struct RecordingRegistry {
    calls: Arc<std::sync::Mutex<Vec<hermes_contracts::ToolCall>>>,
}

#[async_trait::async_trait]
impl hermes_contracts::ToolRegistry for RecordingRegistry {
    async fn dispatch(
        &self,
        call: hermes_contracts::ToolCall,
    ) -> hermes_contracts::ContractsResult<Value> {
        self.calls.lock().unwrap().push(call);
        Ok(json!({ "content": "file-body-text" }))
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
    seen_models: Arc<std::sync::Mutex<Vec<Option<String>>>>,
    seen_configs: Arc<std::sync::Mutex<Vec<std::collections::BTreeMap<String, String>>>>,
    catalog: Vec<hermes_acp::StoredSessionInfo>,
    tool_registry: Option<Arc<dyn hermes_contracts::ToolRegistry>>,
}

impl TestFactory {
    fn new(transport: Arc<hermes_llm::FakeTransport>, port: Arc<FakeSessionPort>) -> Self {
        Self {
            transport,
            port,
            build_error: None,
            seen_cwd: Arc::new(std::sync::Mutex::new(None)),
            seen_models: Arc::new(std::sync::Mutex::new(Vec::new())),
            seen_configs: Arc::new(std::sync::Mutex::new(Vec::new())),
            catalog: Vec::new(),
            tool_registry: None,
        }
    }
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
        let registry: Arc<dyn hermes_contracts::ToolRegistry> = self
            .tool_registry
            .clone()
            .unwrap_or_else(|| Arc::new(EmptyRegistry));
        Ok(hermes_agent::Agent::new(
            self.transport.clone() as Arc<dyn hermes_llm::Transport>,
            self.port.clone() as Arc<dyn SessionPort>,
            registry,
            config,
        )
        .with_cancel_token(cancel)
        .with_observer(observer))
    }

    async fn build_agent_with_model(
        &self,
        session_id: &str,
        cwd: &str,
        cancel: hermes_agent::CancellationToken,
        observer: Arc<dyn hermes_agent::TurnObserver>,
        model: Option<&str>,
        config_options: &std::collections::BTreeMap<String, String>,
    ) -> Result<hermes_agent::Agent, String> {
        self.seen_models
            .lock()
            .unwrap()
            .push(model.map(str::to_owned));
        self.seen_configs
            .lock()
            .unwrap()
            .push(config_options.clone());
        self.build_agent(session_id, cwd, cancel, observer).await
    }

    fn supports_model_override(&self) -> bool {
        true
    }

    async fn validate_model(&self, model_id: &str) -> Result<(), String> {
        if model_id == "bad-model" {
            Err("no provider can serve bad-model".to_string())
        } else {
            Ok(())
        }
    }

    fn current_model(&self) -> Option<String> {
        Some("fake-model".to_string())
    }

    fn supports_fork(&self) -> bool {
        true
    }

    async fn fork_session(&self, parent_id: &str, new_id: &str) -> Result<usize, String> {
        let records = self
            .port
            .load_messages(&SessionId::new(parent_id))
            .await
            .map_err(|e| e.to_string())?;
        let ensured_parent = self
            .port
            .ensured
            .lock()
            .await
            .iter()
            .any(|r| r.session_id.as_str() == parent_id);
        if records.is_empty() && !ensured_parent {
            return Err(format!("session not found: {parent_id}"));
        }
        self.port
            .ensure_session(EnsureSessionRequest {
                session_id: SessionId::new(new_id.to_string()),
                source: "acp".to_string(),
                parent_session_id: Some(SessionId::new(parent_id.to_string())),
                model: None,
                user_id: None,
                session_key: Some(new_id.to_string()),
            })
            .await
            .map_err(|e| e.to_string())?;
        let copied = records.clone();
        if !copied.is_empty() {
            self.port
                .append_messages(AppendMessagesRequest {
                    session_id: SessionId::new(new_id.to_string()),
                    messages: copied
                        .into_iter()
                        .map(|mut r| {
                            r.message_uid = None;
                            r
                        })
                        .collect(),
                })
                .await
                .map_err(|e| e.to_string())?;
        }
        Ok(records.len())
    }

    fn supports_list(&self) -> bool {
        true
    }

    async fn list_sessions(
        &self,
        cwd: Option<&str>,
    ) -> Result<Option<Vec<hermes_acp::StoredSessionInfo>>, String> {
        let entries = self
            .catalog
            .iter()
            .filter(|e| {
                cwd.is_none_or(|want| e.cwd.trim_end_matches('/') == want.trim_end_matches('/'))
            })
            .cloned()
            .collect();
        Ok(Some(entries))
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
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.seen_cwd = Arc::clone(&seen_cwd);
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
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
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
    // LoadSessionResponse fields: models when a current model is
    // known (upstream `_session_response_fields`), `{}` otherwise.
    assert_eq!(resp["result"]["models"]["currentModelId"], "fake-model");
    let replayed: Vec<&str> = updates
        .iter()
        .filter_map(|u| u["params"]["update"]["content"]["text"].as_str())
        .collect();
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0], "hi there");
    assert!(replayed[1].contains("hello from fake"));
}

#[tokio::test]
async fn agent_responder_factory_error_surfaces_as_refusal_text() {
    let mut factory = TestFactory::new(
        Arc::new(hermes_llm::FakeTransport::new()),
        Arc::new(FakeSessionPort::default()),
    );
    factory.build_error = Some("no LLM API key configured: set OPENAI_API_KEY".to_owned());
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
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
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
        let _ = deltas
            .send(hermes_acp::TurnEvent::Text("ok".to_owned()))
            .await;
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
            if deltas
                .send(hermes_acp::TurnEvent::Text(word.to_owned()))
                .await
                .is_err()
            {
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
            if deltas
                .send(hermes_acp::TurnEvent::Text(word.to_owned()))
                .await
                .is_err()
            {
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
        let _ = deltas
            .send(hermes_acp::TurnEvent::Text("ok".to_owned()))
            .await;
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
        let _ = deltas
            .send(hermes_acp::TurnEvent::Text("partial reply".to_owned()))
            .await;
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
            // A leftover available_commands_update from session/new
            // is advertisement, not prompt streaming.
            if msg["params"]["update"]["sessionUpdate"] != "available_commands_update" {
                saw_updates = true;
            }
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
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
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

// ---- Wave 11.4 B6-9: tool streaming, fork/list, model/config, commands ----

fn scripted_text_turn(transport: &hermes_llm::FakeTransport, text: &str) {
    transport.script_stream([Ok(vec![
        hermes_llm::NormalizedEvent::TextDelta(text.to_owned()),
        hermes_llm::NormalizedEvent::Finish {
            reason: Some("stop".to_owned()),
        },
    ])]);
}

#[tokio::test]
async fn agent_turn_streams_tool_call_then_completed_update() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    transport.script_stream([
        Ok(vec![
            hermes_llm::NormalizedEvent::ToolCallStarted {
                id: "c1".to_owned(),
                name: "read_file".to_owned(),
            },
            hermes_llm::NormalizedEvent::ToolCallArgsDelta {
                id: "c1".to_owned(),
                fragment: "{\"path\":\"/tmp/x.txt\"}".to_owned(),
            },
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("tool_calls".to_owned()),
            },
        ]),
        Ok(vec![
            hermes_llm::NormalizedEvent::TextDelta("done reading".to_owned()),
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]),
    ]);
    let tool_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.tool_registry = Some(Arc::new(RecordingRegistry {
        calls: Arc::clone(&tool_calls),
    }));
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    let (resp, updates) = client
        .request_with_updates(
            61,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "read the file" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "resp: {resp}");
    {
        let calls = tool_calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "/tmp/x.txt");
    }
    let kinds: Vec<&str> = updates
        .iter()
        .filter_map(|u| u["params"]["update"]["sessionUpdate"].as_str())
        .filter(|k| *k != "available_commands_update")
        .collect();
    assert_eq!(
        kinds,
        [
            "tool_call",
            "tool_call_update",
            "tool_call_update",
            "agent_message_chunk"
        ],
        "updates: {updates:?}"
    );
    let start = updates
        .iter()
        .find(|u| u["params"]["update"]["sessionUpdate"] == "tool_call")
        .expect("tool_call start");
    let start = &start["params"]["update"];
    let tool_call_id = start["toolCallId"].as_str().unwrap().to_string();
    assert!(tool_call_id.starts_with("tc-"), "{tool_call_id}");
    // Live start is bare (arguments arrive after it); richness
    // rides the single in-progress update.
    assert_eq!(start["title"], "read_file");
    assert_eq!(start["kind"], "read");
    assert_eq!(start["status"], "pending");
    assert!(start.get("locations").is_none(), "bare start: {start}");
    assert!(start.get("content").is_none(), "bare start: {start}");
    let in_progress = updates
        .iter()
        .find(|u| u["params"]["update"]["status"] == "in_progress")
        .expect("in_progress tool_call_update");
    let in_progress = &in_progress["params"]["update"];
    assert_eq!(in_progress["toolCallId"], tool_call_id);
    assert_eq!(in_progress["title"], "read_file: x.txt");
    assert_eq!(in_progress["kind"], "read");
    assert_eq!(
        in_progress["locations"],
        json!([{ "path": "/tmp/x.txt" }]),
        "locations: {in_progress}"
    );
    // read_file has no start content upstream (title/locations
    // identify the call); polished tools never carry rawInput.
    assert!(in_progress.get("content").is_none(), "{in_progress}");
    assert!(in_progress.get("rawInput").is_none(), "{in_progress}");
    let update = updates
        .iter()
        .find(|u| {
            u["params"]["update"]["sessionUpdate"] == "tool_call_update"
                && u["params"]["update"]["status"] == "completed"
        })
        .expect("closing tool_call_update");
    let update = &update["params"]["update"];
    assert_eq!(update["toolCallId"], tool_call_id);
    assert_eq!(update["status"], "completed");
    assert_eq!(update["kind"], "read");
    assert!(update.get("rawInput").is_none(), "closing: {update}");
    assert!(
        update.get("rawOutput").is_none(),
        "polished+structured: {update}"
    );
    assert_eq!(update["content"][0]["type"], "content");
    assert!(
        update["content"][0]["content"]["text"]
            .as_str()
            .is_some_and(|t| t.contains("Read /tmp/x.txt") && t.contains("file-body-text")),
        "formatted content: {update}"
    );
    let text: String = updates
        .iter()
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, "done reading");
}

/// Responder that opens a tool call and ends the turn without ever
/// closing it: the server must flush it as `failed`.
struct AbandoningResponder;

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for AbandoningResponder {
    async fn respond(
        &self,
        _request: hermes_acp::RespondRequest,
        deltas: hermes_acp::DeltaSender,
    ) -> Result<hermes_acp::StopReason, hermes_acp::responder::ResponderError> {
        let _ = deltas
            .send(hermes_acp::TurnEvent::ToolCallStart {
                tool_call_id: "tc-abandoned1".to_owned(),
                name: "terminal".to_owned(),
            })
            .await;
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

#[tokio::test]
async fn open_tool_call_is_flushed_failed_at_turn_end() {
    let server = AcpServer::in_process(Arc::new(AbandoningResponder));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let (resp, updates) = client
        .request_with_updates(
            62,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "run it" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn");
    let start = updates
        .iter()
        .find(|u| u["params"]["update"]["sessionUpdate"] == "tool_call")
        .expect("tool_call start");
    assert_eq!(start["params"]["update"]["kind"], "execute");
    let flushed = updates
        .iter()
        .find(|u| u["params"]["update"]["sessionUpdate"] == "tool_call_update")
        .expect("flushed tool_call_update");
    let flushed = &flushed["params"]["update"];
    assert_eq!(flushed["toolCallId"], "tc-abandoned1");
    assert_eq!(flushed["status"], "failed");
    assert!(
        flushed["content"][0]["content"]["text"]
            .as_str()
            .is_some_and(|t| t.contains("ended without a result")),
        "{flushed}"
    );
}

/// Registry returning one fixed dispatch payload.
struct FixedPayloadRegistry {
    payload: Value,
}

#[async_trait::async_trait]
impl hermes_contracts::ToolRegistry for FixedPayloadRegistry {
    async fn dispatch(
        &self,
        _call: hermes_contracts::ToolCall,
    ) -> hermes_contracts::ContractsResult<Value> {
        Ok(self.payload.clone())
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

/// Registry echoing a per-path body for FIFO assertions.
struct PathBodyRegistry;

#[async_trait::async_trait]
impl hermes_contracts::ToolRegistry for PathBodyRegistry {
    async fn dispatch(
        &self,
        call: hermes_contracts::ToolCall,
    ) -> hermes_contracts::ContractsResult<Value> {
        let path = call.arguments["path"].as_str().unwrap_or("?");
        Ok(json!({ "content": format!("body-for-{path}") }))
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

fn tool_turn_events(id: &str, name: &str, args_json: &str) -> Vec<hermes_llm::NormalizedEvent> {
    vec![
        hermes_llm::NormalizedEvent::ToolCallStarted {
            id: id.to_owned(),
            name: name.to_owned(),
        },
        hermes_llm::NormalizedEvent::ToolCallArgsDelta {
            id: id.to_owned(),
            fragment: args_json.to_owned(),
        },
        hermes_llm::NormalizedEvent::Finish {
            reason: Some("tool_calls".to_owned()),
        },
    ]
}

fn tool_updates<'a>(updates: &'a [Value], status: &str) -> Vec<&'a Value> {
    updates
        .iter()
        .map(|u| &u["params"]["update"])
        .filter(|u| u["sessionUpdate"] == "tool_call_update" && u["status"] == status)
        .collect()
}

#[tokio::test]
async fn nonzero_exit_code_closes_failed_even_when_executor_says_ok() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    transport.script_stream([
        Ok(tool_turn_events(
            "c1",
            "terminal",
            "{\"command\":\"false\"}",
        )),
        Ok(vec![
            hermes_llm::NormalizedEvent::TextDelta("after".to_owned()),
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]),
    ]);
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    // No `is_error` key: the executor verdict is ok, but the
    // structured exit_code heuristic must still close failed.
    factory.tool_registry = Some(Arc::new(FixedPayloadRegistry {
        payload: json!({ "exit_code": 2, "output": "boom-out" }),
    }));
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let (resp, updates) = client
        .request_with_updates(
            65,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "run false" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let closing = tool_updates(&updates, "failed");
    assert_eq!(closing.len(), 1, "updates: {updates:?}");
    let text = closing[0]["content"][0]["content"]["text"]
        .as_str()
        .unwrap();
    assert!(
        text.contains("boom-out"),
        "generic formatted content: {text}"
    );
    assert!(
        closing[0].get("rawOutput").is_none(),
        "structured results never carry rawOutput: {}",
        closing[0]
    );
}

#[tokio::test]
async fn parallel_same_name_calls_close_in_fifo_wire_order() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    let mut first = tool_turn_events("c1", "read_file", "{\"path\":\"/a\"}");
    first.pop(); // drop Finish; batch both calls in one stream
    let mut events = first;
    events.push(hermes_llm::NormalizedEvent::ToolCallStarted {
        id: "c2".to_owned(),
        name: "read_file".to_owned(),
    });
    events.push(hermes_llm::NormalizedEvent::ToolCallArgsDelta {
        id: "c2".to_owned(),
        fragment: "{\"path\":\"/b\"}".to_owned(),
    });
    events.push(hermes_llm::NormalizedEvent::Finish {
        reason: Some("tool_calls".to_owned()),
    });
    transport.script_stream([
        Ok(events),
        Ok(vec![
            hermes_llm::NormalizedEvent::TextDelta("done".to_owned()),
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]),
    ]);
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.tool_registry = Some(Arc::new(PathBodyRegistry));
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let (_resp, updates) = client
        .request_with_updates(
            66,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "read both" }]
            }),
        )
        .await;
    let starts: Vec<&Value> = updates
        .iter()
        .map(|u| &u["params"]["update"])
        .filter(|u| u["sessionUpdate"] == "tool_call")
        .collect();
    assert_eq!(starts.len(), 2, "updates: {updates:?}");
    let in_progress = tool_updates(&updates, "in_progress");
    assert_eq!(in_progress.len(), 2, "updates: {updates:?}");
    assert_eq!(in_progress[0]["toolCallId"], starts[0]["toolCallId"]);
    assert_eq!(in_progress[1]["toolCallId"], starts[1]["toolCallId"]);
    assert_eq!(in_progress[0]["title"], "read_file: a");
    assert_eq!(in_progress[1]["title"], "read_file: b");
    let closing = tool_updates(&updates, "completed");
    assert_eq!(closing.len(), 2, "updates: {updates:?}");
    assert_eq!(closing[0]["toolCallId"], starts[0]["toolCallId"]);
    assert_eq!(closing[1]["toolCallId"], starts[1]["toolCallId"]);
    let first_text = closing[0]["content"][0]["content"]["text"]
        .as_str()
        .unwrap();
    let second_text = closing[1]["content"][0]["content"]["text"]
        .as_str()
        .unwrap();
    assert!(first_text.contains("body-for-/a"), "{first_text}");
    assert!(second_text.contains("body-for-/b"), "{second_text}");
}

#[tokio::test]
async fn unknown_tool_carries_raw_input_and_raw_output() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    transport.script_stream([
        Ok(tool_turn_events(
            "c1",
            "custom_probe",
            "{\"target\":\"thing\"}",
        )),
        Ok(vec![
            hermes_llm::NormalizedEvent::TextDelta("after".to_owned()),
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]),
    ]);
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.tool_registry = Some(Arc::new(FixedPayloadRegistry {
        payload: Value::String("plain output text".to_string()),
    }));
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let (_resp, updates) = client
        .request_with_updates(
            67,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "probe it" }]
            }),
        )
        .await;
    let in_progress = tool_updates(&updates, "in_progress");
    assert_eq!(in_progress.len(), 1, "updates: {updates:?}");
    // Unknown tool with arguments: args echo as content AND ride
    // rawInput (upstream _build_tool_start else-branch).
    assert_eq!(in_progress[0]["rawInput"], json!({ "target": "thing" }));
    assert_eq!(in_progress[0]["title"], "custom_probe");
    let content_text = in_progress[0]["content"][0]["content"]["text"]
        .as_str()
        .unwrap();
    assert!(content_text.contains("\"target\""), "{content_text}");
    let closing = tool_updates(&updates, "completed");
    assert_eq!(closing.len(), 1, "updates: {updates:?}");
    // Unpolished + unstructured: rawOutput carries the raw text.
    assert_eq!(closing[0]["rawOutput"], "plain output text");
    assert_eq!(
        closing[0]["content"][0]["content"]["text"],
        "plain output text"
    );
}

#[tokio::test]
async fn todo_completion_emits_plan_update_after_close() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    transport.script_stream([
        Ok(tool_turn_events("c1", "todo", "{\"todos\":[]}")),
        Ok(vec![
            hermes_llm::NormalizedEvent::TextDelta("after".to_owned()),
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]),
    ]);
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.tool_registry = Some(Arc::new(FixedPayloadRegistry {
        payload: json!({
            "todos": [
                { "id": "1", "content": "first task", "status": "completed" },
                { "id": "2", "content": "second task", "status": "in_progress" },
                { "id": "3", "content": "old task", "status": "cancelled" }
            ]
        }),
    }));
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let (_resp, updates) = client
        .request_with_updates(
            68,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "plan it" }]
            }),
        )
        .await;
    let kinds: Vec<&str> = updates
        .iter()
        .map(|u| u["params"]["update"]["sessionUpdate"].as_str().unwrap())
        .filter(|k| *k != "available_commands_update")
        .collect();
    assert_eq!(
        kinds,
        [
            "tool_call",
            "tool_call_update",
            "tool_call_update",
            "plan",
            "agent_message_chunk"
        ],
        "updates: {updates:?}"
    );
    let plan = updates
        .iter()
        .find(|u| u["params"]["update"]["sessionUpdate"] == "plan")
        .expect("plan update");
    let plan = &plan["params"]["update"];
    assert_eq!(
        plan["entries"],
        json!([
            { "content": "first task", "priority": "medium", "status": "completed" },
            { "content": "second task", "priority": "medium", "status": "in_progress" },
            { "content": "[cancelled] old task", "priority": "medium", "status": "completed" }
        ]),
        "{plan}"
    );
}

#[tokio::test]
async fn browser_type_title_never_shows_typed_text() {
    // Built at runtime so no credential-shaped literal lands in
    // the source tree.
    let needle = ["SENT", "INEL"].concat();
    let typed_args = json!({ "text": format!("tok-{needle}-typed"), "ref": "e1" }).to_string();
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    transport.script_stream([
        Ok(tool_turn_events("c1", "browser_type", &typed_args)),
        Ok(vec![
            hermes_llm::NormalizedEvent::TextDelta("after".to_owned()),
            hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".to_owned()),
            },
        ]),
    ]);
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.tool_registry = Some(Arc::new(FixedPayloadRegistry {
        payload: json!({ "ok": true }),
    }));
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    let (_resp, updates) = client
        .request_with_updates(
            69,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "type it" }]
            }),
        )
        .await;
    let in_progress = tool_updates(&updates, "in_progress");
    assert_eq!(in_progress.len(), 1, "updates: {updates:?}");
    // Typed browser text is secret-bearing: the preview (and so
    // the title) suppresses it entirely, never prints it.
    assert_eq!(in_progress[0]["title"], "browser_type");
    assert!(
        !in_progress[0]["title"].as_str().unwrap().contains(&needle),
        "{}",
        in_progress[0]
    );
}

#[tokio::test]
async fn load_replays_stored_tool_rows_via_factory_store_seam() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    let port = Arc::new(FakeSessionPort::default());
    let session = SessionId::new("tool-history-session");
    let record = |role: &str,
                  content: Option<String>,
                  tool_name: Option<&str>,
                  tool_calls: Option<Value>,
                  tool_call_id: Option<&str>|
     -> MessageRecord {
        MessageRecord {
            role: role.to_owned(),
            content,
            tool_name: tool_name.map(str::to_owned),
            tool_calls,
            tool_call_id: tool_call_id.map(str::to_owned),
            timestamp: 0.0,
            message_uid: None,
        }
    };
    port.append_messages(AppendMessagesRequest {
        session_id: session.clone(),
        messages: vec![
            record("user", Some("read it".to_string()), None, None, None),
            record(
                "assistant",
                None,
                None,
                Some(json!([
                    {
                        "id": "call-1",
                        "name": "read_file",
                        "arguments": { "path": "/tmp/x.txt", "offset": 10 }
                    }
                ])),
                None,
            ),
            record(
                "tool",
                Some(json!({ "content": "file-body-text", "total_lines": 42 }).to_string()),
                Some("read_file"),
                None,
                Some("call-1"),
            ),
            record(
                "assistant",
                Some("done reading".to_string()),
                None,
                None,
                None,
            ),
        ],
    })
    .await
    .unwrap();
    let factory = TestFactory::new(transport, port);
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    let init = client.initialize().await;
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);
    let (resp, updates) = client
        .request_with_updates(
            70,
            "session/load",
            json!({ "sessionId": "tool-history-session", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(
        resp["result"]["models"]["currentModelId"], "fake-model",
        "{resp}"
    );
    let kinds: Vec<&str> = updates
        .iter()
        .map(|u| u["params"]["update"]["sessionUpdate"].as_str().unwrap())
        .filter(|k| *k != "available_commands_update")
        .collect();
    assert_eq!(
        kinds,
        [
            "user_message_chunk",
            "tool_call",
            "tool_call_update",
            "agent_message_chunk"
        ],
        "replayed updates: {updates:?}"
    );
    let start = &updates[1]["params"]["update"];
    assert_eq!(start["toolCallId"], "call-1");
    assert_eq!(start["title"], "read_file: x.txt L10");
    assert_eq!(start["kind"], "read");
    assert_eq!(start["status"], "pending");
    assert_eq!(
        start["locations"],
        json!([{ "path": "/tmp/x.txt", "line": 10 }]),
        "{start}"
    );
    let closing = &updates[2]["params"]["update"];
    assert_eq!(closing["toolCallId"], "call-1");
    assert_eq!(closing["status"], "completed");
    let text = closing["content"][0]["content"]["text"].as_str().unwrap();
    assert!(
        text.contains("Read /tmp/x.txt (from line 10) — 42 total lines"),
        "{text}"
    );
    assert!(text.contains("file-body-text"), "{text}");
    assert_eq!(
        updates[3]["params"]["update"]["content"]["text"],
        "done reading"
    );
}

#[tokio::test]
async fn fork_copies_history_with_parent_link_and_stays_independent() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    scripted_text_turn(&transport, "parent answer");
    scripted_text_turn(&transport, "fork answer");
    let factory = TestFactory::new(transport.clone(), Arc::new(FakeSessionPort::default()));
    let (server, _, port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    let init = client.initialize().await;
    assert_eq!(
        init["result"]["agentCapabilities"]["sessionCapabilities"]["fork"],
        json!({})
    );
    let parent = client.new_session().await;
    let (resp, _) = client
        .request_with_updates(
            63,
            "session/prompt",
            json!({
                "sessionId": parent,
                "prompt": [{ "type": "text", "text": "parent question" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");

    let forked = client
        .request_no_updates(
            64,
            "session/fork",
            json!({ "sessionId": parent, "cwd": "/tmp/fork" }),
        )
        .await;
    let child = forked["result"]["sessionId"].as_str().unwrap().to_string();
    assert!(!child.is_empty());
    assert_ne!(child, parent);
    {
        let ensured = port.ensured.lock().await;
        let child_row = ensured
            .iter()
            .find(|r| r.session_id.as_str() == child)
            .expect("child ensure recorded");
        assert_eq!(
            child_row.parent_session_id.as_ref().map(|p| p.as_str()),
            Some(parent.as_str())
        );
    }
    let parent_msgs: Vec<String> = port
        .messages
        .lock()
        .await
        .iter()
        .filter(|(sid, _)| *sid == parent)
        .map(|(_, m)| m.content.clone().unwrap_or_default())
        .collect();
    let child_msgs: Vec<String> = port
        .messages
        .lock()
        .await
        .iter()
        .filter(|(sid, _)| *sid == child)
        .map(|(_, m)| m.content.clone().unwrap_or_default())
        .collect();
    assert_eq!(parent_msgs.len(), 2, "parent: {parent_msgs:?}");
    assert_eq!(child_msgs, parent_msgs, "fork starts as a copy");

    let (resp, _) = client
        .request_with_updates(
            65,
            "session/prompt",
            json!({
                "sessionId": child,
                "prompt": [{ "type": "text", "text": "fork only question" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    {
        let guard = port.messages.lock().await;
        let parent_count = guard.iter().filter(|(sid, _)| *sid == parent).count();
        let child_count = guard.iter().filter(|(sid, _)| *sid == child).count();
        assert_eq!(parent_count, 2, "parent must be unchanged by fork turns");
        assert_eq!(child_count, 4, "child gained its own turn pair");
    }

    let msg = client
        .request_no_updates(
            66,
            "session/fork",
            json!({ "sessionId": "never-seen", "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");
}

#[tokio::test]
async fn fork_refused_when_no_store_seam() {
    let (mut client, _handle) = spawn_pair(echo_server());
    let init = client.initialize().await;
    assert!(
        init["result"]["agentCapabilities"]["sessionCapabilities"]
            .get("fork")
            .is_none(),
        "echo must not advertise fork: {init}"
    );
    let session_id = client.new_session().await;
    let msg = client
        .request_no_updates(
            67,
            "session/fork",
            json!({ "sessionId": session_id, "cwd": "/tmp" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");
    assert!(
        msg["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not supported"),
        "{msg}"
    );
}

#[tokio::test]
async fn list_sessions_shapes_sort_filter_and_cursor() {
    let mut factory = TestFactory::new(
        Arc::new(hermes_llm::FakeTransport::new()),
        Arc::new(FakeSessionPort::default()),
    );
    factory.catalog = vec![
        hermes_acp::StoredSessionInfo {
            session_id: "s-old".to_string(),
            cwd: "/tmp".to_string(),
            title: None,
            updated_at: Some("2026-01-01T00:00:00Z".to_string()),
        },
        hermes_acp::StoredSessionInfo {
            session_id: "s-new".to_string(),
            cwd: "/other".to_string(),
            title: Some("Newest chat".to_string()),
            updated_at: Some("2026-03-01T00:00:00Z".to_string()),
        },
        hermes_acp::StoredSessionInfo {
            session_id: "s-mid".to_string(),
            cwd: "/tmp".to_string(),
            title: Some("Middle chat".to_string()),
            updated_at: Some("2026-02-01T00:00:00Z".to_string()),
        },
    ];
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;

    let msg = client
        .request_no_updates(68, "session/list", json!({}))
        .await;
    let sessions = msg["result"]["sessions"].as_array().unwrap();
    let ids: Vec<&str> = sessions
        .iter()
        .map(|s| s["sessionId"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["s-new", "s-mid", "s-old"], "newest first: {msg}");
    assert_eq!(sessions[0]["title"], "Newest chat");
    assert_eq!(sessions[0]["updatedAt"], "2026-03-01T00:00:00Z");
    assert!(
        sessions[2].get("title").is_none(),
        "unknown title omitted: {msg}"
    );
    assert!(msg["result"].get("nextCursor").is_none(), "{msg}");

    let msg = client
        .request_no_updates(69, "session/list", json!({ "cwd": "/tmp" }))
        .await;
    let ids: Vec<&str> = msg["result"]["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["sessionId"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["s-mid", "s-old"], "{msg}");
    let msg = client
        .request_no_updates(
            70,
            "session/list",
            json!({ "cwd": "/tmp", "cursor": "s-mid" }),
        )
        .await;
    let ids: Vec<&str> = msg["result"]["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["sessionId"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["s-old"], "{msg}");

    let msg = client
        .request_no_updates(71, "session/list", json!({ "cursor": "bogus" }))
        .await;
    assert_eq!(msg["result"]["sessions"], json!([]), "{msg}");
}

#[tokio::test]
async fn list_sessions_falls_back_to_registered_sessions_with_history() {
    let (mut client, _handle) = spawn_pair(echo_server());
    let init = client.initialize().await;
    assert_eq!(
        init["result"]["agentCapabilities"]["sessionCapabilities"]["list"],
        json!({})
    );
    let with_history = client.new_session().await;
    let without_history = client.new_session().await;
    let (resp, _) = client
        .request_with_updates(
            72,
            "session/prompt",
            json!({
                "sessionId": with_history,
                "prompt": [{ "type": "text", "text": "hello" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn");

    let msg = client
        .request_no_updates(73, "session/list", json!({ "cwd": "/tmp" }))
        .await;
    let sessions = msg["result"]["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1, "history-less sessions excluded: {msg}");
    assert_eq!(sessions[0]["sessionId"], with_history);
    assert_eq!(sessions[0]["cwd"], "/tmp");
    assert!(
        sessions[0]["updatedAt"]
            .as_str()
            .is_some_and(|t| !t.is_empty()),
        "{msg}"
    );
    assert_ne!(sessions[0]["sessionId"], without_history);
}

#[tokio::test]
async fn set_model_pins_model_for_next_prompt_and_rejects_bad_model() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    scripted_text_turn(&transport, "first answer");
    scripted_text_turn(&transport, "second answer");
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.seen_models = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_models = Arc::clone(&factory.seen_models);
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;

    let created = client
        .request_no_updates(74, "session/new", json!({ "cwd": "/tmp" }))
        .await;
    assert_eq!(created["result"]["models"]["currentModelId"], "fake-model");
    let session_id = created["result"]["sessionId"].as_str().unwrap().to_string();

    let msg = client
        .request_no_updates(
            75,
            "session/set_model",
            json!({ "sessionId": session_id, "modelId": "gpt-x" }),
        )
        .await;
    assert_eq!(msg["result"], json!({}), "{msg}");

    let (resp, _) = client
        .request_with_updates(
            76,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    assert_eq!(
        seen_models
            .lock()
            .unwrap()
            .last()
            .cloned()
            .flatten()
            .as_deref(),
        Some("gpt-x"),
        "pinned model must reach the factory build"
    );

    let msg = client
        .request_no_updates(
            77,
            "session/set_model",
            json!({ "sessionId": session_id, "modelId": "bad-model" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");
    assert!(
        msg["error"]["message"]
            .as_str()
            .unwrap()
            .contains("invalid modelId"),
        "{msg}"
    );
    let (resp, _) = client
        .request_with_updates(
            78,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "again" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    assert_eq!(
        seen_models
            .lock()
            .unwrap()
            .last()
            .cloned()
            .flatten()
            .as_deref(),
        Some("gpt-x")
    );

    let msg = client
        .request_no_updates(
            79,
            "session/set_model",
            json!({ "sessionId": "never-seen", "modelId": "gpt-x" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");
}

#[tokio::test]
async fn set_model_refused_when_responder_cannot_build_pinned_model() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let session_id = client.new_session().await;
    let msg = client
        .request_no_updates(
            80,
            "session/set_model",
            json!({ "sessionId": session_id, "modelId": "gpt-x" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");
    assert!(
        msg["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not supported"),
        "{msg}"
    );
}

/// Slow responder that *does* support model switches, for the
/// busy-refusal wire test.
struct SlowSwitchResponder {
    delay: Duration,
}

#[async_trait::async_trait]
impl hermes_acp::AcpResponder for SlowSwitchResponder {
    fn supports_model_switch(&self) -> bool {
        true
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
            if deltas
                .send(hermes_acp::TurnEvent::Text(word.to_owned()))
                .await
                .is_err()
            {
                return Ok(hermes_acp::StopReason::Cancelled);
            }
            tokio::time::sleep(self.delay).await;
        }
        Ok(hermes_acp::StopReason::EndTurn)
    }
}

#[tokio::test]
async fn set_model_refused_while_prompt_in_flight() {
    let server = AcpServer::in_process(Arc::new(SlowSwitchResponder {
        delay: Duration::from_millis(200),
    }));
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;
    client
        .send(&json!({
            "jsonrpc": "2.0", "id": 81, "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "one two three four five six" }]
            }
        }))
        .await;
    loop {
        let msg = client.recv().await;
        if msg["params"]["update"]["sessionUpdate"] == "agent_message_chunk" {
            break;
        }
    }
    let msg = client
        .request_no_updates(
            82,
            "session/set_model",
            json!({ "sessionId": session_id, "modelId": "gpt-x" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32003, "busy switch refused: {msg}");
    client
        .send(&json!({
            "jsonrpc": "2.0", "method": "session/cancel",
            "params": { "sessionId": session_id }
        }))
        .await;
    let (resp, _) = client.recv_until_response(&json!(81)).await;
    assert_eq!(resp["result"]["stopReason"], "cancelled", "{resp}");
}

#[tokio::test]
async fn set_config_option_validates_known_keys_and_snapshots_to_next_prompt() {
    let transport = Arc::new(hermes_llm::FakeTransport::new());
    scripted_text_turn(&transport, "configured answer");
    let mut factory = TestFactory::new(transport, Arc::new(FakeSessionPort::default()));
    factory.seen_configs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_configs = Arc::clone(&factory.seen_configs);
    let (server, _, _port) = agent_server(factory);
    let (mut client, _handle) = spawn_pair(server);
    client.initialize().await;
    let session_id = client.new_session().await;

    for (id, config_id, value) in [
        (83, "reasoning_effort", json!("high")),
        (84, "edit_approval_policy", json!("session")),
        (85, "approval_mode", json!("auto")),
    ] {
        let msg = client
            .request_no_updates(
                id,
                "session/set_config_option",
                json!({ "sessionId": session_id, "configId": config_id, "value": value }),
            )
            .await;
        assert_eq!(msg["result"]["configOptions"], json!([]), "{msg}");
    }
    for (id, config_id, value) in [
        (86, "edit_approval_policy", json!("bogus")),
        (87, "reasoning_effort", json!("ludicrous")),
        (88, "service_tier", json!("ludicrous")),
    ] {
        let msg = client
            .request_no_updates(
                id,
                "session/set_config_option",
                json!({ "sessionId": session_id, "configId": config_id, "value": value }),
            )
            .await;
        assert_eq!(msg["error"]["code"], -32602, "{config_id}: {msg}");
    }
    let msg = client
        .request_no_updates(
            89,
            "session/set_config_option",
            json!({ "sessionId": session_id, "configId": "x", "value": { "a": 1 } }),
        )
        .await;
    assert_eq!(
        msg["error"]["code"], -32602,
        "compound value refused: {msg}"
    );
    let msg = client
        .request_no_updates(
            90,
            "session/set_config_option",
            json!({ "sessionId": "never-seen", "configId": "x", "value": "y" }),
        )
        .await;
    assert_eq!(msg["error"]["code"], -32602, "{msg}");

    let (resp, _) = client
        .request_with_updates(
            91,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "hi" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let last = seen_configs.lock().unwrap().last().cloned().unwrap();
    assert_eq!(
        last.get("reasoning_effort").map(String::as_str),
        Some("high")
    );
    assert_eq!(
        last.get("edit_approval_policy").map(String::as_str),
        Some("session")
    );
    assert_eq!(last.get("approval_mode").map(String::as_str), Some("auto"));
    assert!(
        !last.contains_key("service_tier"),
        "rejected values must not be stored: {last:?}"
    );
}

#[tokio::test]
async fn available_commands_update_follows_session_new_and_local_slash_answers() {
    let (mut client, _handle) = spawn_pair(echo_server());
    client.initialize().await;
    let created = client
        .request_no_updates(92, "session/new", json!({ "cwd": "/tmp" }))
        .await;
    let session_id = created["result"]["sessionId"].as_str().unwrap().to_string();

    let notification = client.recv().await;
    assert_eq!(notification["method"], "session/update");
    let update = &notification["params"]["update"];
    assert_eq!(update["sessionUpdate"], "available_commands_update");
    assert_eq!(notification["params"]["sessionId"], session_id);
    let commands = update["availableCommands"].as_array().unwrap();
    let names: Vec<&str> = commands
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["help", "version"]);

    let (resp, updates) = client
        .request_with_updates(
            93,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "/help" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let text: String = updates
        .iter()
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert!(text.contains("Available commands"), "{text}");
    assert!(text.contains("/help"), "{text}");
    assert!(text.contains("/version"), "{text}");
    assert!(!text.contains("echo:"), "local answer, not a turn: {text}");

    let (resp, updates) = client
        .request_with_updates(
            94,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "/version" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let text: String = updates
        .iter()
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert!(text.contains("hermes-agent"), "{text}");

    let (resp, updates) = client
        .request_with_updates(
            95,
            "session/prompt",
            json!({
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "/bogus please" }]
            }),
        )
        .await;
    assert_eq!(resp["result"]["stopReason"], "end_turn", "{resp}");
    let text: String = updates
        .iter()
        .filter(|u| u["params"]["update"]["sessionUpdate"] == "agent_message_chunk")
        .map(|u| u["params"]["update"]["content"]["text"].as_str().unwrap())
        .collect();
    assert!(
        text.contains("bogus"),
        "fall-through reaches responder: {text}"
    );
}

#[tokio::test]
async fn new_session_and_config_methods_before_initialize_are_refused() {
    let (mut client, _handle) = spawn_pair(echo_server());
    for (id, method, params) in [
        (
            1,
            "session/fork",
            json!({ "sessionId": "x", "cwd": "/tmp" }),
        ),
        (2, "session/list", json!({})),
        (
            3,
            "session/set_model",
            json!({ "sessionId": "x", "modelId": "m" }),
        ),
        (
            4,
            "session/set_config_option",
            json!({ "sessionId": "x", "configId": "y", "value": "z" }),
        ),
    ] {
        let msg = client.request_no_updates(id, method, params).await;
        assert_eq!(msg["error"]["code"], -32002, "{method}: {msg}");
    }
}
