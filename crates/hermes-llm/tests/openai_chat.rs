//! Wire tests for `OpenAiChatTransport` against a throwaway HTTP
//! responder bound to `127.0.0.1:0` (OS-assigned port; nothing here
//! touches a real provider or a permanent port).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

use hermes_llm::{
    NormalizedEvent, NormalizedRequest, OpenAiChatConfig, OpenAiChatTransport, Transport,
    TransportError,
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

fn transport(base_url: String) -> OpenAiChatTransport {
    OpenAiChatTransport::new(OpenAiChatConfig::new(
        base_url,
        Some(SecretString::from(TEST_KEY)),
        Some("default-model".into()),
    ))
}

fn sample_request() -> NormalizedRequest {
    NormalizedRequest::new("test-model", vec![json!({"role": "user", "content": "hi"})]).with_tools(
        vec![json!({
            "type": "function",
            "function": {"name": "file_read", "parameters": {"type": "object"}}
        })],
    )
}

fn request_body(raw: &str) -> serde_json::Value {
    let start = raw.find("\r\n\r\n").expect("header/body split") + 4;
    serde_json::from_str(&raw[start..]).expect("request body is JSON")
}

#[tokio::test]
async fn complete_request_shape_and_tool_call_parse() {
    let response_body = json!({
        "id": "chatcmpl-1",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_42",
                    "type": "function",
                    "function": {
                        "name": "file_read",
                        "arguments": "{\"path\": \"/tmp/x.txt\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}
    })
    .to_string();
    let (base_url, captured) = canned_server(200, "application/json", &response_body);
    let client = transport(base_url);

    let resp = client.complete(&sample_request()).await.expect("complete");
    assert_eq!(resp.text, "");
    assert_eq!(resp.tool_calls.len(), 1);
    assert_eq!(resp.tool_calls[0].id, "call_42");
    assert_eq!(resp.tool_calls[0].name, "file_read");
    assert_eq!(resp.tool_calls[0].arguments, json!({"path": "/tmp/x.txt"}));
    assert_eq!(resp.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(
        resp.usage,
        Some(json!({"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}))
    );

    let raw = captured.recv().expect("captured request");
    assert!(raw.starts_with("POST /v1/chat/completions"), "{raw}");
    assert!(
        raw.to_lowercase()
            .contains(&format!("authorization: bearer {TEST_KEY}").to_lowercase()),
        "bearer header present: {raw}"
    );
    let body = request_body(&raw);
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["messages"][0]["content"], "hi");
    assert_eq!(body["tools"][0]["function"]["name"], "file_read");
    assert_eq!(body["stream"], false);
    assert!(body.get("api_key").is_none(), "key never in body");
}

#[tokio::test]
async fn complete_text_response_and_empty_model_uses_default() {
    let response_body = json!({
        "choices": [{
            "message": {"role": "assistant", "content": "Hello back"},
            "finish_reason": "STOP"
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
    assert_eq!(body["model"], "default-model", "empty model -> default");
    assert!(body.get("tools").is_none(), "empty tools omitted from wire");
}

#[tokio::test]
async fn stream_events_over_http() {
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"file_read\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{} \"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n",
    );
    let (base_url, captured) = canned_server(200, "text/event-stream", sse);
    let client = transport(base_url);

    let events = client.stream(&sample_request()).await.expect("stream");
    assert_eq!(
        events,
        vec![
            NormalizedEvent::TextDelta("Hel".into()),
            NormalizedEvent::ToolCallStarted {
                id: "c1".into(),
                name: "file_read".into()
            },
            NormalizedEvent::ToolCallArgsDelta {
                id: "c1".into(),
                fragment: "{} ".into()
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
    // Transport Debug must not leak the key either.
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
async fn missing_choices_is_invalid_response() {
    let (base_url, _captured) = canned_server(200, "application/json", "{\"choices\":[]}");
    let client = transport(base_url);
    let err = client.complete(&sample_request()).await.unwrap_err();
    assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");
}

#[tokio::test]
async fn empty_model_without_default_rejected_before_http() {
    let client =
        OpenAiChatTransport::new(OpenAiChatConfig::new("http://127.0.0.1:0/v1", None, None));
    let mut req = sample_request();
    req.model = String::new();
    let err = client.complete(&req).await.unwrap_err();
    assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");
}

#[tokio::test]
async fn stream_error_payload_is_provider_error() {
    let sse = "data: {\"error\":{\"message\":\"upstream exploded\"}}\n\ndata: [DONE]\n\n";
    let (base_url, _captured) = canned_server(200, "text/event-stream", sse);
    let client = transport(base_url);
    let err = client.stream(&sample_request()).await.unwrap_err();
    assert_eq!(err, TransportError::Provider("upstream exploded".into()));
}
