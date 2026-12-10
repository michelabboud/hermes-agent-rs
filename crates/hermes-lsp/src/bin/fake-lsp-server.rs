//! Scripted fake language server (test fixture binary).
//!
//! Speaks the same `Content-Length` framing as production servers.
//! Behaviour is selected by `FAKE_LSP_MODE`:
//!
//! - `normal` (default): full scripted replies; publishes one
//!   diagnostic when a document contains `BAD`, none otherwise.
//! - `slow_init`: `initialize` sleeps 400 ms before replying.
//! - `init_error`: `initialize` replies with a JSON-RPC error.
//! - `crash_once`: exits(3) on the first `didOpen` unless the marker
//!   file at `FAKE_LSP_CRASH_MARKER` exists (proves restart paths).
//!
//! Built as a real binary so tests spawn it through the same
//! `BackendManager` argv path as a production server
//! (`CARGO_BIN_EXE_fake-lsp-server`).

use std::collections::HashMap;
use std::time::Duration;

use hermes_lsp::framing::{Frame, FrameReader, write_frame};
use hermes_lsp::rpc::{self, Message, RpcError};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mode = std::env::var("FAKE_LSP_MODE").unwrap_or_else(|_| "normal".to_string());
    let marker = std::env::var("FAKE_LSP_CRASH_MARKER").unwrap_or_default();
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut reader = FrameReader::new(stdin);
    let mut docs: HashMap<String, String> = HashMap::new();

    loop {
        let frame = match reader.read_frame().await {
            Ok(f) => f,
            Err(_) => break,
        };
        let body = match frame {
            Frame::Body(b) => b,
            Frame::Malformed(_) => continue,
            Frame::Eof => break,
        };
        let Ok(value) = serde_json::from_slice::<Value>(&body) else {
            continue;
        };
        match rpc::classify(&value) {
            Message::Request { id, method, params } => {
                let response = handle_request(&mode, &method, &params, id.clone(), &docs);
                let Ok(bytes) = serde_json::to_vec(&response) else {
                    continue;
                };
                if write_frame(&mut stdout, &bytes).await.is_err() {
                    break;
                }
                if method == "shutdown" {
                    // Stay alive until `exit`, like a real server.
                }
            }
            Message::Notification { method, params } => match method.as_str() {
                "exit" => std::process::exit(0),
                "textDocument/didOpen" => {
                    if mode == "crash_once"
                        && !marker.is_empty()
                        && !std::path::Path::new(&marker).exists()
                    {
                        let _ = std::fs::write(&marker, "crashed");
                        std::process::exit(3);
                    }
                    let uri = params["textDocument"]["uri"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    let text = params["textDocument"]["text"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    docs.insert(uri.clone(), text);
                    let version = params["textDocument"]["version"].as_i64();
                    publish(&mut stdout, &uri, version, &docs).await;
                }
                "textDocument/didChange" => {
                    let uri = params["textDocument"]["uri"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    let version = params["textDocument"]["version"].as_i64();
                    if let Some(changes) = params["contentChanges"].as_array()
                        && let Some(last) = changes.last()
                        && let Some(text) = last["text"].as_str()
                    {
                        docs.insert(uri.clone(), text.to_string());
                    }
                    publish(&mut stdout, &uri, version, &docs).await;
                }
                "textDocument/didClose" => {
                    let uri = params["textDocument"]["uri"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    docs.remove(&uri);
                    let note = rpc::make_notification(
                        "textDocument/publishDiagnostics",
                        json!({"uri": uri, "diagnostics": []}),
                    );
                    let Ok(bytes) = serde_json::to_vec(&note) else {
                        continue;
                    };
                    if write_frame(&mut stdout, &bytes).await.is_err() {
                        break;
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
}

fn handle_request(
    mode: &str,
    method: &str,
    params: &Value,
    id: Value,
    docs: &HashMap<String, String>,
) -> Value {
    match method {
        "initialize" => {
            if mode == "init_error" {
                return serde_json::to_value(rpc::RpcResponse::err(
                    id,
                    RpcError::new(rpc::INTERNAL_ERROR, "fake init failure"),
                ))
                .unwrap_or(Value::Null);
            }
            if mode == "slow_init" {
                std::thread::sleep(Duration::from_millis(400));
            }
            serde_json::to_value(rpc::RpcResponse::ok(
                id,
                json!({
                    "capabilities": {
                        "textDocumentSync": 1,
                        "hoverProvider": true,
                        "definitionProvider": true,
                        "referencesProvider": true,
                        "documentSymbolProvider": true
                    },
                    "serverInfo": {"name": "fake-lsp", "version": "0.0.1"}
                }),
            ))
            .unwrap_or(Value::Null)
        }
        "shutdown" => {
            serde_json::to_value(rpc::RpcResponse::ok(id, Value::Null)).unwrap_or(Value::Null)
        }
        "textDocument/hover" => serde_json::to_value(rpc::RpcResponse::ok(
            id,
            json!({"contents": {"kind": "markdown", "value": "fake hover"}}),
        ))
        .unwrap_or(Value::Null),
        "textDocument/definition" | "textDocument/references" => {
            let uri = params["textDocument"]["uri"]
                .as_str()
                .unwrap_or("file:///unknown")
                .to_string();
            serde_json::to_value(rpc::RpcResponse::ok(
                id,
                json!([{"uri": uri, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}}]),
            ))
            .unwrap_or(Value::Null)
        }
        "textDocument/documentSymbol" => {
            let _ = docs;
            let _ = params;
            serde_json::to_value(rpc::RpcResponse::ok(
                id,
                json!([{
                    "name": "fakeSymbol", "kind": 12,
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 10}},
                    "selectionRange": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 10}}
                }]),
            ))
            .unwrap_or(Value::Null)
        }
        _ => serde_json::to_value(rpc::RpcResponse::err(
            id,
            RpcError::new(rpc::METHOD_NOT_FOUND, format!("fake: unsupported {method}")),
        ))
        .unwrap_or(Value::Null),
    }
}

async fn publish(
    stdout: &mut tokio::io::Stdout,
    uri: &str,
    version: Option<i64>,
    docs: &HashMap<String, String>,
) {
    let text = docs.get(uri).cloned().unwrap_or_default();
    let diagnostics = if text.contains("BAD") {
        json!([{
            "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 3}},
            "severity": 1, "message": "fake error", "source": "fake"
        }])
    } else {
        json!([])
    };
    let mut params = json!({"uri": uri, "diagnostics": diagnostics});
    if let Some(v) = version {
        params["version"] = json!(v);
    }
    let note = rpc::make_notification("textDocument/publishDiagnostics", params);
    if let Ok(bytes) = serde_json::to_vec(&note) {
        let _ = write_frame(stdout, &bytes).await;
        let _ = stdout.flush().await;
    }
}
