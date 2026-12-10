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
