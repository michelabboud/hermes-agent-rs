//! Wire tests for `CodexTransport` against a throwaway HTTP
//! responder bound to `127.0.0.1:0` (OS-assigned port; nothing here
//! touches a real provider or a permanent port).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

use hermes_llm::{
    CodexConfig, CodexTransport, NormalizedEvent, NormalizedRequest, Transport, TransportError,
};
use secrecy::SecretString;
use serde_json::json;

const TEST_KEY: &str = concat!("unit-test-", "key-value");

/// One-shot HTTP responder: captures the raw request, replies canned.
/// Returns (base_url, receiver of the raw request text).
fn canned_server(status: u16, content_type: &str, body: &str) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = mpsc::channel();
    let body = body.to_string();
    let content_type = content_type.to_string();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .ok();
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        // Read headers first, then the Content-Length body.
        let header_end = loop {
            let n = stream.read(&mut chunk).expect("read headers");
            if n == 0 {
                break None;
            }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
                break Some(pos + 4);
            }
        };
        let Some(header_end) = header_end else {
            let _ = tx.send(String::from_utf8_lossy(&buf).into_owned());
            return;
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_length: usize = headers
            .lines()
            .find_map(|l| {
                let (name, value) = l.split_once(':')?;
                if name.trim().eq_ignore_ascii_case("content-length") {
                    value.trim().parse().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        while buf.len() - header_end < content_length {
            let n = stream.read(&mut chunk).expect("read body");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let _ = tx.send(String::from_utf8_lossy(&buf).into_owned());
        let status_line = match status {
            200 => "200 OK",
            401 => "401 Unauthorized",
            other => Box::leak(format!("{other} X").into_boxed_str()) as &str,
        };
        let response = format!(
            "HTTP/1.1 {status_line}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(response.as_bytes())
            .expect("write response");
    });
    (format!("http://{addr}/v1"), rx)
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn transport(base_url: String) -> CodexTransport {
    CodexTransport::new(CodexConfig::new(
        base_url,
        Some(SecretString::from(TEST_KEY)),
        Some("gpt-5-codex".into()),
    ))
}

fn sample_request() -> NormalizedRequest {
    NormalizedRequest::new(
        "gpt-5-codex",
        vec![
            json!({"role": "system", "content": "Be terse."}),
            json!({"role": "user", "content": "read the file"}),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_01",
                    "type": "function",
                    "function": {"name": "file_read", "arguments": "{\"path\": \"/tmp/x.txt\"}"}
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_01", "content": "file body"}),
        ],
    )
    .with_tools(vec![json!({
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
        }
    })])
}

fn request_body(raw: &str) -> serde_json::Value {
    let start = raw.find("\r\n\r\n").expect("header/body split") + 4;
    serde_json::from_str(&raw[start..]).expect("request body is JSON")
}

#[tokio::test]
async fn complete_instructions_and_function_call_round_trip() {
    let response_body = json!({
        "id": "resp_1",
        "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "checking"}]},
            {"type": "message", "role": "assistant", "status": "completed", "content": [
                {"type": "output_text", "text": "Reading it now."}
            ]},
            {"type": "function_call", "id": "fc_42", "call_id": "call_42", "name": "file_read",
             "arguments": "{\"path\": \"/tmp/x.txt\"}", "status": "completed"}
        ],
        "usage": {"input_tokens": 25, "output_tokens": 11}
    })
    .to_string();
    let (base_url, captured) = canned_server(200, "application/json", &response_body);
    let client = transport(base_url);

    let resp = client.complete(&sample_request()).await.expect("complete");
    assert_eq!(resp.text, "Reading it now.", "reasoning items skipped");
    assert_eq!(resp.tool_calls.len(), 1);
    assert_eq!(resp.tool_calls[0].id, "call_42");
    assert_eq!(resp.tool_calls[0].name, "file_read");
    assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x.txt"}));
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        resp.usage,
        Some(json!({"input_tokens": 25, "output_tokens": 11}))
    );

    let raw = captured.recv().expect("captured request");
    assert!(raw.starts_with("POST /v1/responses"), "{raw}");
    assert!(
        raw.to_lowercase()
            .contains(&format!("authorization: bearer {TEST_KEY}").to_lowercase()),
        "bearer header present: {raw}"
    );
    let body = request_body(&raw);
    assert_eq!(body["model"], "gpt-5-codex");
    assert_eq!(body["instructions"], "Be terse.");
    assert_eq!(body["store"], false);
    assert!(body.get("stream").is_none(), "complete omits stream");
    let input = body["input"].as_array().unwrap();
    assert_eq!(input.len(), 3);
    assert_eq!(input[1]["type"], "function_call");
    assert_eq!(input[1]["call_id"], "call_01");
    assert_eq!(
        input[2],
        json!({"type": "function_call_output", "call_id": "call_01", "output": "file body"})
    );
    assert_eq!(body["tools"][0]["type"], "function");
    assert_eq!(body["tools"][0]["name"], "file_read");
    assert_eq!(body["tool_choice"], "auto");
    assert!(body.get("api_key").is_none(), "key never in body");
}

#[tokio::test]
async fn complete_text_response_and_empty_model_uses_default() {
    let response_body = json!({
        "id": "resp_2",
        "status": "completed",
        "output": [{
            "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "Hello back"}]
        }]
    })
    .to_string();
    let (base_url, captured) = canned_server(200, "application/json", &response_body);
    let client = transport(base_url);

    let mut req = sample_request();
    req.model = String::new();
    req.tools = Vec::new();
    let resp = client.complete(&req).await.expect("complete");
    assert_eq!(resp.text, "Hello back");
    assert!(resp.tool_calls.is_empty());
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));

    let raw = captured.recv().expect("captured request");
    let body = request_body(&raw);
    assert_eq!(body["model"], "gpt-5-codex", "empty model -> default");
    assert!(body.get("tools").is_none(), "empty tools omitted from wire");
}

#[tokio::test]
async fn stream_events_over_http() {
    let sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\",\"role\":\"assistant\",\"content\":[]}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"delta\":\"Hel\"}\n\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_7\",\"name\":\"file_read\",\"arguments\":\"\"}}\n\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":1,\"delta\":\"{}\"}\n\n",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_7\",\"name\":\"file_read\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"output\":null,\"usage\":{\"input_tokens\":9,\"output_tokens\":4}}}\n\n",
    );
    let (base_url, captured) = canned_server(200, "text/event-stream", sse);
    let client = transport(base_url);

    let events = client.stream(&sample_request()).await.expect("stream");
    assert_eq!(
        events,
        vec![
            NormalizedEvent::TextDelta("Hel".into()),
            NormalizedEvent::ToolCallStarted {
                id: "call_7".into(),
                name: "file_read".into()
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: "call_7".into(),
                fragment: "{}".into()
            },
            NormalizedEvent::Finish {
                reason: Some("tool_calls".into())
            },
        ]
    );

    let raw = captured.recv().expect("captured request");
    assert_eq!(request_body(&raw)["stream"], true);
}

#[tokio::test]
async fn http_401_is_provider_error_without_key() {
    let (base_url, _captured) = canned_server(
        401,
        "application/json",
        "{\"error\":{\"message\":\"bad key\"}}",
    );
    let client = transport(base_url);
    let err = client.complete(&sample_request()).await.unwrap_err();
    match &err {
        TransportError::Provider(msg) => {
            assert!(msg.contains("401"), "{msg}");
            assert!(!msg.contains(TEST_KEY), "key leaked: {msg}");
        }
        other => panic!("expected Provider, got {other:?}"),
    }
    assert!(!format!("{client:?}").contains(TEST_KEY));
}

#[tokio::test]
async fn failed_status_is_provider_error() {
    let response_body = json!({
        "id": "resp_3",
        "status": "failed",
        "error": {"code": "server_error", "message": "upstream exploded"},
        "output": []
    })
    .to_string();
    let (base_url, _captured) = canned_server(200, "application/json", &response_body);
    let client = transport(base_url);
    let err = client.complete(&sample_request()).await.unwrap_err();
    assert_eq!(
        err,
        TransportError::Provider("server_error: upstream exploded".into())
    );
}

#[tokio::test]
async fn empty_output_is_invalid_response() {
    let (base_url, _captured) = canned_server(
        200,
        "application/json",
        "{\"status\":\"completed\",\"output\":[]}",
    );
    let client = transport(base_url);
    let err = client.complete(&sample_request()).await.unwrap_err();
    assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");
}

#[tokio::test]
async fn empty_model_without_default_rejected_before_http() {
    let client = CodexTransport::new(CodexConfig::new("http://127.0.0.1:0/v1", None, None));
    let mut req = sample_request();
    req.model = String::new();
    let err = client.complete(&req).await.unwrap_err();
    assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");
}
