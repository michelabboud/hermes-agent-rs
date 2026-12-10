//! End-to-end front-server tests over duplex streams with the real
//! spawned fake language server (`CARGO_BIN_EXE_fake-lsp-server`).

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use hermes_lsp::backend::{CommandSpec, RestartPolicy};
use hermes_lsp::framing::{Frame, FrameReader, write_frame};
use hermes_lsp::rpc::{self, Message};
use hermes_lsp::server::{LspServer, ServeOutcome, ServerConfig};
use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, split};

const FAKE_BIN: &str = env!("CARGO_BIN_EXE_fake-lsp-server");

fn fake_spec(mode: &str, extra_env: &[(&str, String)]) -> CommandSpec {
    let mut env = BTreeMap::new();
    env.insert("FAKE_LSP_MODE".to_string(), mode.to_string());
    for (k, v) in extra_env {
        env.insert(k.to_string(), v.clone());
    }
    CommandSpec::new(vec![FAKE_BIN.to_string()])
        .unwrap()
        .with_env(env)
}

fn temp_marker(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "hermes-lsp-test-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

struct Client {
    reader: FrameReader<tokio::io::ReadHalf<tokio::io::DuplexStream>>,
    writer: tokio::io::WriteHalf<tokio::io::DuplexStream>,
    next_id: i64,
}

impl Client {
    async fn send(&mut self, value: &Value) {
        let bytes = serde_json::to_vec(value).unwrap();
        write_frame(&mut self.writer, &bytes).await.unwrap();
    }

    async fn send_raw(&mut self, bytes: &[u8]) {
        self.writer.write_all(bytes).await.unwrap();
        self.writer.flush().await.unwrap();
    }

    async fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&rpc::make_request(id, method, params)).await;
        self.wait_response(id).await
    }

    async fn wait_response(&mut self, want_id: i64) -> Value {
        loop {
            let v = self.read_value().await;
            if matches!(rpc::classify(&v), Message::Response { .. }) && v["id"] == want_id {
                return v;
            }
        }
    }

    async fn notify(&mut self, method: &str, params: Value) {
        self.send(&rpc::make_notification(method, params)).await;
    }

    async fn read_value(&mut self) -> Value {
        match self.reader.read_frame().await {
            Ok(Frame::Body(body)) => serde_json::from_slice(&body).unwrap(),
            other => panic!("expected frame, got {other:?}"),
        }
    }

    /// Read until a notification with `method` arrives (skipping
    /// responses and other notifications), within `timeout`.
    async fn wait_notification(&mut self, method: &str, timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "timed out waiting for {method}");
            let v = tokio::time::timeout(remaining, self.reader.read_frame())
                .await
                .expect("read timeout")
                .expect("read error");
            match v {
                Frame::Body(body) => {
                    let value: Value = serde_json::from_slice(&body).unwrap();
                    if value["method"] == method {
                        return value;
                    }
                }
                Frame::Eof => panic!("EOF waiting for {method}"),
                Frame::Malformed(m) => panic!("malformed waiting for {method}: {m}"),
            }
        }
    }
}

fn start_server(config: ServerConfig) -> (Client, tokio::task::JoinHandle<ServeOutcome>) {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let (server_read, server_write) = split(server_io);
    let (client_read, client_write) = split(client_io);
    let mut server = LspServer::new(server_read, server_write, config);
    let handle = tokio::spawn(async move { server.serve().await });
    (
        Client {
            reader: FrameReader::new(client_read),
            writer: client_write,
            next_id: 0,
        },
        handle,
    )
}

fn fast_config(backend: Option<CommandSpec>) -> ServerConfig {
    ServerConfig {
        backend,
        root_uri: "file:///ws".to_string(),
        debounce: Duration::from_millis(20),
        request_timeout: Duration::from_secs(5),
        init_timeout: Duration::from_secs(5),
        restart_policy: RestartPolicy {
            max_retries: 3,
            backoff: Duration::from_millis(20),
        },
    }
}

async fn initialize(client: &mut Client) -> Value {
    client
        .request(
            "initialize",
            json!({"processId": null, "rootUri": "file:///ws", "capabilities": {}}),
        )
        .await
}

async fn shutdown_and_exit(
    client: &mut Client,
    handle: tokio::task::JoinHandle<ServeOutcome>,
) -> ServeOutcome {
    let resp = client.request("shutdown", Value::Null).await;
    assert!(resp.get("error").is_none(), "shutdown failed: {resp}");
    client.notify("exit", Value::Null).await;
    tokio::time::timeout(Duration::from_secs(10), handle)
        .await
        .expect("serve loop did not finish")
        .expect("serve task panicked")
}

#[tokio::test]
async fn initialize_is_fast_even_when_backend_init_is_slow() {
    let (mut client, handle) = start_server(fast_config(Some(fake_spec("slow_init", &[]))));
    let started = Instant::now();
    let resp = tokio::time::timeout(Duration::from_secs(3), initialize(&mut client))
        .await
        .expect("initialize timed out");
    let elapsed = started.elapsed();
    assert!(resp.get("error").is_none(), "initialize failed: {resp}");
    assert_eq!(resp["result"]["capabilities"]["hoverProvider"], true);
    assert_eq!(resp["result"]["serverInfo"]["name"], "hermes-lsp");
    // The fake sleeps 400 ms in initialize; the front must answer
    // without awaiting it (generous bound for loaded CI hosts).
    assert!(
        elapsed < Duration::from_millis(350),
        "initialize took {elapsed:?}"
    );
    let outcome = shutdown_and_exit(&mut client, handle).await;
    assert_eq!(outcome, ServeOutcome::ExitedAfterShutdown);
    assert_eq!(outcome.exit_code(), 0);
}

#[tokio::test]
async fn exit_without_shutdown_reports_code_1() {
    let (mut client, handle) = start_server(fast_config(None));
    let _ = initialize(&mut client).await;
    client.notify("exit", Value::Null).await;
    let outcome = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("serve loop did not finish")
        .unwrap();
    assert_eq!(outcome, ServeOutcome::ExitedWithoutShutdown);
    assert_eq!(outcome.exit_code(), 1);
}

#[tokio::test]
async fn requests_before_initialize_get_server_not_initialized() {
    let (mut client, handle) = start_server(fast_config(None));
    let resp = client
        .request("textDocument/hover", json!({"textDocument": {"uri": "file:///a.rs"}, "position": {"line": 0, "character": 0}}))
        .await;
    assert_eq!(resp["error"]["code"], -32002);
    // shutdown before initialize also errors; exit then has no
    // shutdown seen.
    let resp = client.request("shutdown", Value::Null).await;
    assert_eq!(resp["error"]["code"], -32002);
    client.notify("exit", Value::Null).await;
    let outcome = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("serve loop did not finish")
        .unwrap();
    assert_eq!(outcome, ServeOutcome::ExitedWithoutShutdown);
}

#[tokio::test]
async fn unknown_method_gets_method_not_found() {
    let (mut client, handle) = start_server(fast_config(None));
    let _ = initialize(&mut client).await;
    let resp = client.request("textDocument/completion", json!({})).await;
    assert_eq!(resp["error"]["code"], -32601);
    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn open_change_close_versioning_drives_diagnostics() {
    let (mut client, handle) = start_server(fast_config(Some(fake_spec("normal", &[]))));
    let _ = initialize(&mut client).await;
    let uri = "file:///ws/bad.rs";
    client
        .notify(
            "textDocument/didOpen",
            json!({"textDocument": {"uri": uri, "languageId": "rust", "version": 0, "text": "BAD thing\n"}}),
        )
        .await;
    let note = client
        .wait_notification("textDocument/publishDiagnostics", Duration::from_secs(5))
        .await;
    assert_eq!(note["params"]["uri"], uri);
    assert_eq!(note["params"]["version"], 0);
    assert_eq!(note["params"]["diagnostics"][0]["message"], "fake error");

    client
        .notify(
            "textDocument/didChange",
            json!({"textDocument": {"uri": uri, "version": 1},
                   "contentChanges": [{"text": "clean thing\n"}]}),
        )
        .await;
    let note = client
        .wait_notification("textDocument/publishDiagnostics", Duration::from_secs(5))
        .await;
    assert_eq!(note["params"]["version"], 1);
    assert_eq!(note["params"]["diagnostics"], json!([]));

    client
        .notify(
            "textDocument/didClose",
            json!({"textDocument": {"uri": uri}}),
        )
        .await;
    // didClose clears client diagnostics.
    let note = client
        .wait_notification("textDocument/publishDiagnostics", Duration::from_secs(5))
        .await;
    assert_eq!(note["params"]["uri"], uri);
    assert_eq!(note["params"]["diagnostics"], json!([]));

    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn hover_definition_references_forward_to_backend() {
    let (mut client, handle) = start_server(fast_config(Some(fake_spec("normal", &[]))));
    let _ = initialize(&mut client).await;
    let uri = "file:///ws/a.rs";
    client
        .notify(
            "textDocument/didOpen",
            json!({"textDocument": {"uri": uri, "languageId": "rust", "version": 0, "text": "fn main() {}\n"}}),
        )
        .await;
    let hover = client
        .request(
            "textDocument/hover",
            json!({"textDocument": {"uri": uri}, "position": {"line": 0, "character": 3}}),
        )
        .await;
    assert_eq!(hover["result"]["contents"]["value"], "fake hover");

    let definition = client
        .request(
            "textDocument/definition",
            json!({"textDocument": {"uri": uri}, "position": {"line": 0, "character": 3}}),
        )
        .await;
    assert_eq!(definition["result"][0]["uri"], uri);

    let references = client
        .request(
            "textDocument/references",
            json!({"textDocument": {"uri": uri}, "position": {"line": 0, "character": 3}, "context": {"includeDeclaration": true}}),
        )
        .await;
    assert_eq!(references["result"][0]["uri"], uri);

    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn document_symbol_answered_locally_without_backend() {
    let (mut client, handle) = start_server(fast_config(None));
    let _ = initialize(&mut client).await;
    let uri = "file:///ws/local.rs";
    client
        .notify(
            "textDocument/didOpen",
            json!({"textDocument": {"uri": uri, "languageId": "rust", "version": 0,
                "text": "pub fn compute() {}\nstruct Point { x: i32 }\n"}}),
        )
        .await;
    let resp = client
        .request(
            "textDocument/documentSymbol",
            json!({"textDocument": {"uri": uri}}),
        )
        .await;
    let symbols = resp["result"].as_array().expect("symbol array");
    let names: Vec<&str> = symbols
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["compute", "Point"]);
    assert_eq!(symbols[0]["kind"], 12);
    assert_eq!(symbols[1]["kind"], 23);
    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn document_symbol_for_unopened_doc_without_backend_is_null() {
    let (mut client, handle) = start_server(fast_config(None));
    let _ = initialize(&mut client).await;
    let resp = client
        .request(
            "textDocument/documentSymbol",
            json!({"textDocument": {"uri": "file:///ws/never-opened.rs"}}),
        )
        .await;
    assert!(resp["result"].is_null(), "expected null, got {resp}");
    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn backend_crash_restarts_and_replays_open_docs() {
    let marker = temp_marker("crash-once");
    let _ = std::fs::remove_file(&marker);
    let spec = fake_spec(
        "crash_once",
        &[(
            "FAKE_LSP_CRASH_MARKER",
            marker.to_string_lossy().into_owned(),
        )],
    );
    let (mut client, handle) = start_server(fast_config(Some(spec)));
    let _ = initialize(&mut client).await;
    let uri = "file:///ws/crash.rs";
    client
        .notify(
            "textDocument/didOpen",
            json!({"textDocument": {"uri": uri, "languageId": "rust", "version": 0, "text": "fn main() {}\n"}}),
        )
        .await;
    // First spawn crashes on didOpen replay; the hover request must
    // transparently restart the backend (marker now exists) and win.
    let hover = client
        .request(
            "textDocument/hover",
            json!({"textDocument": {"uri": uri}, "position": {"line": 0, "character": 1}}),
        )
        .await;
    assert_eq!(
        hover["result"]["contents"]["value"], "fake hover",
        "hover after crash failed: {hover}"
    );
    let _ = std::fs::remove_file(&marker);
    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn malformed_client_frame_yields_parse_error_then_recovers() {
    let (mut client, handle) = start_server(fast_config(None));
    client.send_raw(b"Garbage-Header\r\n\r\n").await;
    let resp = client.read_value().await;
    assert_eq!(resp["error"]["code"], -32700);
    // Stream resynchronised: a valid initialize still works.
    let resp = initialize(&mut client).await;
    assert!(resp.get("error").is_none(), "after malformed: {resp}");
    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn garbage_json_body_yields_parse_error_not_panic() {
    let (mut client, handle) = start_server(fast_config(None));
    client.send_raw(b"Content-Length: 5\r\n\r\nxxxxx").await;
    let resp = client.read_value().await;
    assert_eq!(resp["error"]["code"], -32700);
    let resp = initialize(&mut client).await;
    assert!(resp.get("error").is_none(), "after garbage body: {resp}");
    let _ = shutdown_and_exit(&mut client, handle).await;
}

#[tokio::test]
async fn eof_without_exit_ends_serve_loop() {
    let (mut client, handle) = start_server(fast_config(None));
    let _ = initialize(&mut client).await;
    // Drop the whole client end (both split halves) so the server
    // read side observes EOF.
    drop(client);
    let outcome = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("serve loop stuck after EOF")
        .unwrap();
    assert_eq!(outcome, ServeOutcome::Eof);
}
