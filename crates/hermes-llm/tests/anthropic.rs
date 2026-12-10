//! Wire tests for `AnthropicTransport` against a throwaway HTTP
//! responder bound to `127.0.0.1:0` (OS-assigned port; nothing here
//! touches a real provider or a permanent port).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

use hermes_llm::{
    ANTHROPIC_VERSION, AnthropicConfig, AnthropicTransport, NormalizedEvent, NormalizedRequest,
    Transport, TransportError,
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

fn transport(base_url: String) -> AnthropicTransport {
    AnthropicTransport::new(AnthropicConfig::new(
        base_url,
        Some(SecretString::from(TEST_KEY)),
        Some("claude-sonnet-4-5".into()),
    ))
}

fn sample_request() -> NormalizedRequest {
    NormalizedRequest::new(
        "claude-sonnet-4-5",
        vec![
            json!({"role": "system", "content": "Be terse."}),
            json!({"role": "user", "content": "read the file"}),
        ],
    )
    .with_tools(vec![json!({
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
        }
    })])
}

fn request_body(raw: &str) -> serde_json::Value {
    let start = raw.find("\r\n\r\n").expect("header/body split") + 4;
    serde_json::from_str(&raw[start..]).expect("request body is JSON")
}

#[tokio::test]
async fn complete_headers_system_and_tool_use_round_trip() {
    let response_body = json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "need the file", "signature": "sig-1"},
            {"type": "tool_use", "id": "toolu_42", "name": "file_read", "input": {"path": "/tmp/x.txt"}}
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 14, "output_tokens": 9}
    })
    .to_string();
    let (base_url, captured) = canned_server(200, "application/json", &response_body);
    let client = transport(base_url);

    let resp = client.complete(&sample_request()).await.expect("complete");
    assert_eq!(resp.text, "", "thinking blocks are not text");
    assert_eq!(resp.tool_calls.len(), 1);
    assert_eq!(resp.tool_calls[0].id, "toolu_42");
    assert_eq!(resp.tool_calls[0].name, "file_read");
    assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x.txt"}));
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        resp.usage,
        Some(json!({"input_tokens": 14, "output_tokens": 9}))
    );

    let raw = captured.recv().expect("captured request");
    assert!(raw.starts_with("POST /v1/messages"), "{raw}");
    let lowered = raw.to_lowercase();
    assert!(
        lowered.contains(&format!("x-api-key: {TEST_KEY}").to_lowercase()),
        "x-api-key header present: {raw}"
    );
    assert!(
        lowered.contains(&format!("anthropic-version: {ANTHROPIC_VERSION}").to_lowercase()),
        "anthropic-version header present: {raw}"
    );
    let body = request_body(&raw);
    assert_eq!(body["model"], "claude-sonnet-4-5");
    assert_eq!(body["system"], "Be terse.", "system separate from messages");
    assert_eq!(body["messages"][0]["role"], "user");
    assert!(body.get("stream").is_none(), "complete omits stream");
    assert_eq!(body["tools"][0]["name"], "file_read");
    assert_eq!(
        body["tools"][0]["input_schema"]["properties"]["path"]["type"],
        "string"
    );
    assert!(body["max_tokens"].as_u64().is_some_and(|n| n > 0));
}

#[tokio::test]
async fn complete_text_response_and_empty_model_uses_default() {
    let response_body = json!({
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Done."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 2}
    })
    .to_string();
    let (base_url, captured) = canned_server(200, "application/json", &response_body);
    let client = transport(base_url);

    let mut req = sample_request();
    req.model = String::new();
    req.tools = Vec::new();
    let resp = client.complete(&req).await.expect("complete");
    assert_eq!(resp.text, "Done.");
    assert!(resp.tool_calls.is_empty());
    assert_eq!(resp.finish_reason.as_deref(), Some("stop"));

    let raw = captured.recv().expect("captured request");
    let body = request_body(&raw);
    assert_eq!(body["model"], "claude-sonnet-4-5", "empty model -> default");
    assert!(body.get("tools").is_none(), "empty tools omitted from wire");
}

#[tokio::test]
async fn stream_events_over_http() {
    let sse = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"file_read\",\"input\":{}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\": \\\"/tmp/x.txt\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n",
        "event: message_stop\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (base_url, captured) = canned_server(200, "text/event-stream", sse);
    let client = transport(base_url);

    let events = client.stream(&sample_request()).await.expect("stream");
    assert_eq!(
        events,
        vec![
            NormalizedEvent::TextDelta("Hel".into()),
            NormalizedEvent::ToolCallStarted {
                id: "toolu_1".into(),
                name: "file_read".into()
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: "toolu_1".into(),
                fragment: "{\"path\": \"/tmp/x.txt\"}".into()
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
        "{\"type\":\"error\",\"error\":{\"type\":\"authentication_error\",\"message\":\"bad key\"}}",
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
async fn non_json_200_is_invalid_response() {
    let (base_url, _captured) = canned_server(200, "application/json", "this is not json");
    let client = transport(base_url);
    let err = client.complete(&sample_request()).await.unwrap_err();
    assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");
}

#[tokio::test]
async fn empty_model_without_default_rejected_before_http() {
    let client = AnthropicTransport::new(AnthropicConfig::new("http://127.0.0.1:0/v1", None, None));
    let mut req = sample_request();
    req.model = String::new();
    let err = client.complete(&req).await.unwrap_err();
    assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");
}

#[tokio::test]
async fn stream_error_payload_is_provider_error() {
    let sse = concat!(
        "event: error\n",
        "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"upstream busy\"}}\n\n",
    );
    let (base_url, _captured) = canned_server(200, "text/event-stream", sse);
    let client = transport(base_url);
    let err = client.stream(&sample_request()).await.unwrap_err();
    assert_eq!(err, TransportError::Provider("upstream busy".into()));
}
