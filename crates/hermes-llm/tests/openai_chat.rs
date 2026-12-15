//! Wire tests for `OpenAiChatTransport` against a throwaway HTTP
//! responder bound to `127.0.0.1:0` (OS-assigned port; nothing here
//! touches a real provider or a permanent port).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Mutex, mpsc};
use std::thread;
use std::time::Duration;

use hermes_llm::{
    EventObserver, NormalizedEvent, NormalizedRequest, OpenAiChatConfig, OpenAiChatTransport,
    Transport, TransportError,
};
use secrecy::SecretString;
use serde_json::json;

const TEST_KEY: &str = concat!("unit-test-", "key-value");

fn read_http_request(stream: &mut TcpStream) -> String {
    stream.set_read_timeout(Some(Duration::from_secs(10))).ok();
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
        return String::from_utf8_lossy(&buf).into_owned();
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
    String::from_utf8_lossy(&buf).into_owned()
}

fn write_http_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &str) {
    let status_line = match status {
        200 => "200 OK".to_string(),
        400 => "400 Bad Request".to_string(),
        401 => "401 Unauthorized".to_string(),
        422 => "422 Unprocessable Entity".to_string(),
        other => format!("{other} X"),
    };
    let response = format!(
        "HTTP/1.1 {status_line}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(response.as_bytes())
        .expect("write response");
}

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
        let raw = read_http_request(&mut stream);
        let _ = tx.send(raw);
        write_http_response(&mut stream, status, &content_type, &body);
    });
    (format!("http://{addr}/v1"), rx)
}

/// Sequential responder: replies canned responses in order, one per
/// connection, capturing each raw request on the channel.
fn canned_sequence_server(responses: Vec<(u16, &str, String)>) -> (String, mpsc::Receiver<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = mpsc::channel();
    let responses: Vec<(u16, String, String)> = responses
        .into_iter()
        .map(|(status, content_type, body)| (status, content_type.to_string(), body))
        .collect();
    thread::spawn(move || {
        for (status, content_type, body) in &responses {
            let (mut stream, _) = listener.accept().expect("accept");
            let raw = read_http_request(&mut stream);
            let _ = tx.send(raw);
            write_http_response(&mut stream, *status, content_type, body);
        }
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

#[derive(Default)]
struct RecordingObserver {
    events: Mutex<Vec<NormalizedEvent>>,
    usages: Mutex<Vec<Option<serde_json::Value>>>,
}

impl EventObserver for RecordingObserver {
    fn on_event(&self, event: &NormalizedEvent) {
        self.events.lock().unwrap().push(event.clone());
    }

    fn on_response_metadata(
        &self,
        usage: Option<&serde_json::Value>,
        _reasoning_items: &[serde_json::Value],
    ) {
        self.usages.lock().unwrap().push(usage.cloned());
    }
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
    assert!(
        body.get("stream_options").is_none(),
        "complete requests omit stream_options: {body}"
    );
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
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":13,\"total_tokens\":24}}\n\n",
        "data: [DONE]\n\n",
    );
    let (base_url, captured) = canned_server(200, "text/event-stream", sse);
    let client = transport(base_url);
    let observer = RecordingObserver::default();

    let events = client
        .stream_observed(&sample_request(), Some(&observer))
        .await
        .expect("stream");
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
    assert_eq!(
        observer.events.lock().unwrap().as_slice(),
        events.as_slice(),
        "observer sees the streamed events live"
    );
    assert_eq!(
        observer.usages.lock().unwrap().as_slice(),
        [Some(json!({
            "prompt_tokens": 11,
            "completion_tokens": 13,
            "total_tokens": 24
        }))]
        .as_slice(),
        "usage-only frame after finish is reported exactly once"
    );

    let raw = captured.recv().expect("captured request");
    let body = request_body(&raw);
    assert_eq!(body["stream"], true);
    assert_eq!(
        body["stream_options"],
        json!({"include_usage": true}),
        "streamed requests ask for final usage: {body}"
    );
}

#[tokio::test]
async fn stream_retries_once_without_usage_option() {
    let valid_stream = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"total_tokens\":5}}\n\n",
        "data: [DONE]\n\n",
    )
    .to_string();
    let rejection = concat!(
        "{\"error\":{\"message\":\"stream_options: Extra inputs are not permitted\",",
        "\"type\":\"invalid_request_error\"}}"
    )
    .to_string();
    let (base_url, captured) = canned_sequence_server(vec![
        (422, "application/json", rejection),
        (200, "text/event-stream", valid_stream.clone()),
        (200, "text/event-stream", valid_stream),
        (
            401,
            "application/json",
            "{\"error\":{\"message\":\"bad key\"}}".to_string(),
        ),
    ]);
    let client = transport(base_url);

    let events = client
        .stream(&sample_request())
        .await
        .expect("stream retry");
    assert_eq!(
        events,
        vec![
            NormalizedEvent::TextDelta("Hel".into()),
            NormalizedEvent::Finish {
                reason: Some("stop".into())
            },
        ]
    );

    let events = client
        .stream(&sample_request())
        .await
        .expect("subsequent stream omits the option");
    assert_eq!(events.len(), 2);

    let mut other = sample_request();
    other.model = "other-model".into();
    let err = client.stream(&other).await.unwrap_err();
    match &err {
        TransportError::Provider(msg) => {
            assert!(msg.contains("401"), "{msg}");
            assert!(!msg.contains(TEST_KEY), "key leaked: {msg}");
        }
        other_err => panic!("expected Provider, got {other_err:?}"),
    }

    let mut bodies = Vec::new();
    for _ in 0..4 {
        let raw = captured
            .recv_timeout(Duration::from_secs(10))
            .expect("captured request");
        bodies.push(request_body(&raw));
    }
    assert_eq!(
        bodies[0]["stream_options"],
        json!({"include_usage": true}),
        "first attempt sends the option: {}",
        bodies[0]
    );
    assert!(
        bodies[1].get("stream_options").is_none(),
        "retry omits the option: {}",
        bodies[1]
    );
    let mut expected_retry = bodies[0].clone();
    expected_retry
        .as_object_mut()
        .expect("body is an object")
        .remove("stream_options");
    assert_eq!(bodies[1], expected_retry, "retry omits only the option");
    assert!(
        bodies[2].get("stream_options").is_none(),
        "recorded model omits the option on later requests: {}",
        bodies[2]
    );
    assert_eq!(bodies[2]["stream"], true);
    assert_eq!(bodies[3]["model"], "other-model");
    assert_eq!(
        bodies[3]["stream_options"],
        json!({"include_usage": true}),
        "verdict is per wire model, other models still send it: {}",
        bodies[3]
    );
    assert!(captured.try_recv().is_err(), "401 caused no retry request");
}

#[test]
fn stream_usage_option_excluded_for_native_gemini_endpoints() {
    let cases = [
        ("https://generativelanguage.googleapis.com/v1beta", false),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            true,
        ),
        (
            "https://aiplatform.googleapis.com/v1beta1/publishers/google",
            false,
        ),
        (
            "https://aiplatform.googleapis.com/v1/projects/p/locations/l/endpoints/openapi",
            true,
        ),
        ("https://relay.example/v1", true),
    ];
    for (base_url, expect_option) in cases {
        let client = OpenAiChatTransport::new(OpenAiChatConfig::new(base_url, None, None));
        let body = client
            .build_body(&sample_request(), true)
            .expect("build streamed body");
        assert_eq!(body["stream"], true, "{base_url}");
        if expect_option {
            assert_eq!(
                body["stream_options"],
                json!({"include_usage": true}),
                "{base_url}: {body}"
            );
        } else {
            assert!(body.get("stream_options").is_none(), "{base_url}: {body}");
        }
        let complete_body = client
            .build_body(&sample_request(), false)
            .expect("build complete body");
        assert!(
            complete_body.get("stream_options").is_none(),
            "{base_url}: complete requests omit stream_options: {complete_body}"
        );
    }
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
