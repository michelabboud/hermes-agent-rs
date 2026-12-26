//! Plan 10 D07c: native screenshot result gating, privacy, validation,
//! and compaction eviction for trusted `computer_use` capture envelopes.

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use hermes_agent::turn_factory::{
    ProcessEnvSnapshot, ProfileSecrets, chat_tool_result_images_supported,
    computer_use_allow_aux_vision_at,
};
use hermes_agent::{Agent, AgentConfig, TurnObserver};
use hermes_contracts::{
    AppendMessagesRequest, ContractsResult, EnsureSessionRequest, MessageRecord, SessionId,
    SessionPort, SessionRecord, ToolCall, ToolRegistry, ToolSpec,
};
use hermes_llm::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, ToolCallReq, Transport, TransportError,
};
use serde_json::{Value, json};

const SUMMARY: &str = "Captured Calculator window (640x480), 3 interactive elements.";
const CALL_ID: &str = "call-cu-1";
const MINIMAL_PNG_BYTES: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde";
const MINIMAL_JPEG_BYTES: &[u8] =
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00";

fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let triple = ((chunk[0] as u32) << 16)
            | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
            | (*chunk.get(2).unwrap_or(&0) as u32);
        out.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn png_data_url() -> String {
    format!("data:image/png;base64,{}", base64_encode(MINIMAL_PNG_BYTES))
}

fn jpeg_data_url() -> String {
    format!(
        "data:image/jpeg;base64,{}",
        base64_encode(MINIMAL_JPEG_BYTES)
    )
}

fn capture_envelope(url: &str) -> Value {
    json!({
        "_multimodal": true,
        "content": [
            {"type": "text", "text": "Calculator capture attached."},
            {"type": "image_url", "image_url": {"url": url}},
        ],
        "text_summary": SUMMARY,
        "is_error": false,
    })
}

struct RecordingSession {
    messages: Mutex<Vec<MessageRecord>>,
    ensured: Mutex<HashSet<SessionId>>,
}

impl RecordingSession {
    fn new() -> Self {
        Self {
            messages: Mutex::new(Vec::new()),
            ensured: Mutex::new(HashSet::new()),
        }
    }

    fn stored(&self) -> Vec<MessageRecord> {
        self.messages.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl SessionPort for RecordingSession {
    async fn ensure_session(
        &self,
        request: EnsureSessionRequest,
    ) -> ContractsResult<SessionRecord> {
        let created = self
            .ensured
            .lock()
            .unwrap()
            .insert(request.session_id.clone());
        Ok(SessionRecord {
            session_id: request.session_id,
            source: request.source,
            parent_session_id: request.parent_session_id,
            created,
        })
    }

    async fn append_messages(&self, request: AppendMessagesRequest) -> ContractsResult<usize> {
        let count = request.messages.len();
        self.messages.lock().unwrap().extend(request.messages);
        Ok(count)
    }

    async fn load_messages(&self, _session_id: &SessionId) -> ContractsResult<Vec<MessageRecord>> {
        Ok(self.messages.lock().unwrap().clone())
    }
}

struct StaticToolRegistry {
    tool_name: String,
    payload: Value,
}

impl StaticToolRegistry {
    fn new(tool_name: impl Into<String>, payload: Value) -> Self {
        Self {
            tool_name: tool_name.into(),
            payload,
        }
    }
}

#[async_trait::async_trait]
impl ToolRegistry for StaticToolRegistry {
    fn register(&self, _spec: ToolSpec) -> ContractsResult<()> {
        Ok(())
    }

    fn list(&self) -> Vec<ToolSpec> {
        vec![ToolSpec {
            name: self.tool_name.clone(),
            description: "fixture tool".to_owned(),
            parameters: json!({"type": "object"}),
        }]
    }

    fn describe(&self, name: &str) -> Option<ToolSpec> {
        self.list().into_iter().find(|spec| spec.name == name)
    }

    async fn dispatch(&self, _call: ToolCall) -> ContractsResult<Value> {
        Ok(self.payload.clone())
    }
}

#[derive(Default)]
struct RecordingObserver {
    tool_results: Mutex<Vec<(String, bool, String, String)>>,
}

impl TurnObserver for RecordingObserver {
    fn on_text_delta(&self, _fragment: &str) {}
    fn on_tool_call_start(&self, _name: &str) {}
    fn on_tool_call_args(&self, _name: &str, _fragment: &str) {}
    fn on_tool_result(&self, name: &str, is_error: bool, preview: &str) {
        self.tool_results.lock().unwrap().push((
            name.to_owned(),
            is_error,
            preview.to_owned(),
            String::new(),
        ));
    }
    fn on_tool_result_full(
        &self,
        name: &str,
        is_error: bool,
        preview: &str,
        full_result: &str,
        _arguments: &Value,
    ) {
        self.tool_results.lock().unwrap().push((
            name.to_owned(),
            is_error,
            preview.to_owned(),
            full_result.to_owned(),
        ));
    }
}

struct SpyTransport {
    script: Mutex<Vec<Result<NormalizedResponse, TransportError>>>,
    requests: Mutex<Vec<NormalizedRequest>>,
}

impl SpyTransport {
    fn new(script: Vec<Result<NormalizedResponse, TransportError>>) -> Self {
        Self {
            script: Mutex::new(script),
            requests: Mutex::new(Vec::new()),
        }
    }

    fn recorded(&self) -> Vec<NormalizedRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl Transport for SpyTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.requests.lock().unwrap().push(req.clone());
        let mut script = self.script.lock().unwrap();
        if script.is_empty() {
            return Err(TransportError::Provider("spy script exhausted".to_owned()));
        }
        script.remove(0)
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let response = self.complete(req).await?;
        let mut events = Vec::new();
        if !response.text.is_empty() {
            events.push(NormalizedEvent::TextDelta(response.text));
        }
        for call in response.tool_calls {
            events.push(NormalizedEvent::ToolCallStarted {
                id: call.id.clone(),
                name: call.name,
            });
            events.push(NormalizedEvent::ToolCallArgsDelta {
                id: call.id,
                fragment: call.arguments.to_string(),
            });
        }
        events.push(NormalizedEvent::Finish {
            reason: response.finish_reason,
        });
        Ok(events)
    }
}

fn tool_call_response(tool_name: &str) -> NormalizedResponse {
    NormalizedResponse {
        text: String::new(),
        tool_calls: vec![ToolCallReq {
            id: CALL_ID.to_owned(),
            name: tool_name.to_owned(),
            arguments: json!({"action": "capture", "mode": "som"}),
        }],
        finish_reason: Some("tool_calls".to_owned()),
        usage: None,
    }
}

fn final_text_response(text: &str) -> NormalizedResponse {
    NormalizedResponse {
        text: text.to_owned(),
        tool_calls: Vec::new(),
        finish_reason: Some("stop".to_owned()),
        usage: None,
    }
}

fn run_turn_config(supports_tool_result_images: bool) -> AgentConfig {
    let mut cfg = AgentConfig::new("claude-sonnet-test");
    cfg.stream = false;
    cfg.supports_tool_result_images = supports_tool_result_images;
    cfg
}

fn find_tool_message<'a>(req: &'a NormalizedRequest, call_id: &str) -> &'a Value {
    req.messages
        .iter()
        .find(|m| {
            m.get("role").and_then(Value::as_str) == Some("tool")
                && m.get("tool_call_id").and_then(Value::as_str) == Some(call_id)
        })
        .expect("tool message present in second request")
}

#[tokio::test]
async fn desktop_pixels_reach_vision_transport_only() {
    let png_url = png_data_url();

    // 1. Vision-capable transport receives validated image_url block alongside text.
    let vision_spy = Arc::new(SpyTransport::new(vec![
        Ok(tool_call_response("computer_use")),
        Ok(final_text_response("I see Calculator.")),
    ]));
    let vision_session = Arc::new(RecordingSession::new());
    let vision_tools = Arc::new(StaticToolRegistry::new(
        "computer_use",
        capture_envelope(&png_url),
    ));
    let vision_agent = Agent::new(
        vision_spy.clone(),
        vision_session,
        vision_tools,
        run_turn_config(true),
    );
    let result = vision_agent
        .run_conversation(&SessionId::new("vision-ok"), "capture screen")
        .await
        .expect("vision turn runs");
    assert!(result.completed);
    let recorded = vision_spy.recorded();
    assert_eq!(recorded.len(), 2);
    let tool_msg = find_tool_message(&recorded[1], CALL_ID);
    let parts = tool_msg["content"]
        .as_array()
        .expect("vision transport gets multimodal content array");
    assert_eq!(parts[0]["type"], "text");
    assert_eq!(parts[0]["text"], "Calculator capture attached.");
    assert_eq!(parts[1]["type"], "image_url");
    assert_eq!(parts[1]["image_url"]["url"], png_url);

    // 2. Non-vision transport receives plain text_summary with zero image_url / data:image/.
    let text_spy = Arc::new(SpyTransport::new(vec![
        Ok(tool_call_response("computer_use")),
        Ok(final_text_response("Using summary.")),
    ]));
    let text_session = Arc::new(RecordingSession::new());
    let text_tools = Arc::new(StaticToolRegistry::new(
        "computer_use",
        capture_envelope(&png_url),
    ));
    let text_agent = Agent::new(
        text_spy.clone(),
        text_session,
        text_tools,
        run_turn_config(false),
    );
    let result = text_agent
        .run_conversation(&SessionId::new("text-only"), "capture screen")
        .await
        .expect("text-only turn runs");
    assert!(result.completed);
    let recorded = text_spy.recorded();
    assert_eq!(recorded.len(), 2);
    let tool_msg = find_tool_message(&recorded[1], CALL_ID);
    assert_eq!(tool_msg["content"], SUMMARY);
    let serialized = serde_json::to_string(&recorded[1].messages).unwrap();
    assert!(!serialized.contains("data:image/"), "{serialized}");
    assert!(!serialized.contains("image_url"), "{serialized}");

    // 3. Non-computer_use tool returning the exact same _multimodal envelope stays plain string.
    let shell_spy = Arc::new(SpyTransport::new(vec![
        Ok(tool_call_response("shell")),
        Ok(final_text_response("Plain text.")),
    ]));
    let shell_session = Arc::new(RecordingSession::new());
    let envelope = capture_envelope(&png_url);
    let shell_tools = Arc::new(StaticToolRegistry::new("shell", envelope.clone()));
    let shell_agent = Agent::new(
        shell_spy.clone(),
        shell_session,
        shell_tools,
        run_turn_config(true),
    );
    let result = shell_agent
        .run_conversation(&SessionId::new("untrusted-tool"), "run shell")
        .await
        .expect("untrusted tool turn runs");
    assert!(result.completed);
    let recorded = shell_spy.recorded();
    assert_eq!(recorded.len(), 2);
    let tool_msg = find_tool_message(&recorded[1], CALL_ID);
    assert!(
        tool_msg["content"].is_string(),
        "untrusted tool output must never be promoted to content array: {}",
        tool_msg["content"]
    );
    assert_eq!(tool_msg["content"].as_str().unwrap(), envelope.to_string());

    // 4. JPEG capture also passes validation on vision transport.
    let jpeg_url = jpeg_data_url();
    let jpeg_spy = Arc::new(SpyTransport::new(vec![
        Ok(tool_call_response("computer_use")),
        Ok(final_text_response("I see JPEG.")),
    ]));
    let jpeg_agent = Agent::new(
        jpeg_spy.clone(),
        Arc::new(RecordingSession::new()),
        Arc::new(StaticToolRegistry::new(
            "computer_use",
            capture_envelope(&jpeg_url),
        )),
        run_turn_config(true),
    );
    let result = jpeg_agent
        .run_conversation(&SessionId::new("vision-jpeg"), "capture jpeg")
        .await
        .expect("jpeg turn runs");
    assert!(result.completed);
    let jpeg_recorded = jpeg_spy.recorded();
    let jpeg_msg = find_tool_message(&jpeg_recorded[1], CALL_ID);
    assert_eq!(jpeg_msg["content"][1]["image_url"]["url"], jpeg_url);

    // 5. Invalid envelopes degrade to text_summary without leaking data:image/.
    let invalid_cases = vec![
        // Disallowed MIME type
        capture_envelope(&format!(
            "data:image/svg+xml;base64,{}",
            base64_encode(b"<svg/>")
        )),
        // Malformed base64
        capture_envelope("data:image/png;base64,not-valid!!!"),
        // Declared PNG with wrong magic bytes
        capture_envelope(&format!(
            "data:image/png;base64,{}",
            base64_encode(b"not actually a png file")
        )),
        // Too many image blocks (> 2)
        json!({
            "_multimodal": true,
            "content": [
                {"type": "text", "text": "too many"},
                {"type": "image_url", "image_url": {"url": png_url}},
                {"type": "image_url", "image_url": {"url": png_url}},
                {"type": "image_url", "image_url": {"url": png_url}},
            ],
            "text_summary": SUMMARY,
            "is_error": false,
        }),
        // Error flag set
        json!({
            "_multimodal": true,
            "content": [
                {"type": "text", "text": "failed"},
                {"type": "image_url", "image_url": {"url": png_url}},
            ],
            "text_summary": SUMMARY,
            "is_error": true,
        }),
    ];
    for (idx, bad_payload) in invalid_cases.into_iter().enumerate() {
        let spy = Arc::new(SpyTransport::new(vec![
            Ok(tool_call_response("computer_use")),
            Ok(final_text_response("fallback")),
        ]));
        let session = Arc::new(RecordingSession::new());
        let observer = Arc::new(RecordingObserver::default());
        let agent = Agent::new(
            spy.clone(),
            session.clone(),
            Arc::new(StaticToolRegistry::new("computer_use", bad_payload)),
            run_turn_config(true),
        )
        .with_observer(observer.clone());
        let result = agent
            .run_conversation(&SessionId::new(format!("invalid-{idx}")), "capture")
            .await
            .expect("invalid envelope turn runs");
        assert!(result.completed);
        let spy_recorded = spy.recorded();
        let req_msg = find_tool_message(&spy_recorded[1], CALL_ID);
        assert_eq!(req_msg["content"], SUMMARY, "case {idx}");
        let req_json = serde_json::to_string(&spy.recorded()[1].messages).unwrap();
        assert!(!req_json.contains("data:image/"), "case {idx}: {req_json}");
        let persisted = session.stored();
        let tool_row = persisted.iter().find(|r| r.role == "tool").unwrap();
        assert_eq!(tool_row.content.as_deref(), Some(SUMMARY), "case {idx}");
        let seen = observer.tool_results.lock().unwrap();
        assert_eq!(seen.len(), 1, "case {idx}");
        assert!(!seen[0].2.contains("data:image/"), "case {idx}");
        assert!(!seen[0].3.contains("data:image/"), "case {idx}");
    }
}

#[tokio::test]
async fn desktop_history_persists_only_summary() {
    let png_url = png_data_url();
    let spy = Arc::new(SpyTransport::new(vec![
        Ok(tool_call_response("computer_use")),
        Ok(final_text_response("Done.")),
    ]));
    let session = Arc::new(RecordingSession::new());
    let observer = Arc::new(RecordingObserver::default());
    let tools = Arc::new(StaticToolRegistry::new(
        "computer_use",
        capture_envelope(&png_url),
    ));
    let agent = Agent::new(spy.clone(), session.clone(), tools, run_turn_config(true))
        .with_observer(observer.clone());

    let result = agent
        .run_conversation(&SessionId::new("persist-summary"), "look at screen")
        .await
        .expect("turn runs");
    assert!(result.completed);

    // Live request carried the screenshot.
    let live_recorded = spy.recorded();
    let live_tool_msg = find_tool_message(&live_recorded[1], CALL_ID);
    assert_eq!(live_tool_msg["content"][1]["image_url"]["url"], png_url);

    // Durable MessageRecords carry only text_summary and matching tool_call_id.
    let stored = session.stored();
    let tool_row = stored
        .iter()
        .find(|row| row.role == "tool")
        .expect("tool row persisted");
    assert_eq!(tool_row.tool_name.as_deref(), Some("computer_use"));
    assert_eq!(tool_row.tool_call_id.as_deref(), Some(CALL_ID));
    assert_eq!(tool_row.content.as_deref(), Some(SUMMARY));
    for row in &stored {
        if let Some(content) = &row.content {
            assert!(
                !content.contains("data:image/"),
                "persisted row leaked data URL: {content}"
            );
        }
    }

    // Observer preview and full result carry only text_summary.
    let observed = observer.tool_results.lock().unwrap().clone();
    assert_eq!(observed.len(), 1);
    assert_eq!(observed[0].0, "computer_use");
    assert!(!observed[0].1);
    assert_eq!(observed[0].2, SUMMARY);
    assert_eq!(observed[0].3, SUMMARY);
    assert!(!observed[0].2.contains("data:image/"));
    assert!(!observed[0].3.contains("data:image/"));
}

#[tokio::test]
async fn desktop_capture_images_evicted_on_overflow_compaction() {
    let png_url = png_data_url();
    let spy = Arc::new(SpyTransport::new(vec![
        Ok(tool_call_response("computer_use")),
        Err(TransportError::Provider(
            "HTTP 413: payload too large".to_owned(),
        )),
        Ok(final_text_response("Recovered with summary.")),
    ]));
    let session = Arc::new(RecordingSession::new());
    let tools = Arc::new(StaticToolRegistry::new(
        "computer_use",
        capture_envelope(&png_url),
    ));
    let agent = Agent::new(spy.clone(), session, tools, run_turn_config(true));

    let result = agent
        .run_conversation(&SessionId::new("evict-overflow"), "capture")
        .await
        .expect("turn recovers from overflow");
    assert!(result.completed, "{result:?}");

    let recorded = spy.recorded();
    assert_eq!(recorded.len(), 3);
    assert_eq!(
        find_tool_message(&recorded[1], CALL_ID)["content"][1]["image_url"]["url"],
        png_url
    );
    let retried_msg = find_tool_message(&recorded[2], CALL_ID);
    assert_eq!(retried_msg["content"], SUMMARY);
    let serialized = serde_json::to_string(&recorded[2].messages).unwrap();
    assert!(!serialized.contains("data:image/"), "{serialized}");
    assert!(!serialized.contains("image_url"), "{serialized}");
}

#[test]
fn desktop_capability_gating_and_aux_vision_default() {
    let empty_env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());

    let plain = tempfile::tempdir().unwrap();
    let secrets = ProfileSecrets::load(&empty_env, plain.path(), None);
    assert!(!computer_use_allow_aux_vision_at(plain.path(), &secrets));
    assert!(!chat_tool_result_images_supported(
        "openai/gpt-4o",
        plain.path(),
        &secrets
    ));
    assert!(chat_tool_result_images_supported(
        "anthropic/claude-sonnet-4-5",
        plain.path(),
        &secrets
    ));
    assert!(chat_tool_result_images_supported(
        "openai-codex/gpt-5.4",
        plain.path(),
        &secrets
    ));

    let relay = tempfile::tempdir().unwrap();
    std::fs::write(
        relay.path().join("config.yaml"),
        "model:\n  provider: anthropic\n  base_url: https://relay.example.invalid\n",
    )
    .unwrap();
    let relay_secrets = ProfileSecrets::load(&empty_env, relay.path(), None);
    assert!(!chat_tool_result_images_supported(
        "anthropic/claude-sonnet-4-5",
        relay.path(),
        &relay_secrets
    ));

    let meta = tempfile::tempdir().unwrap();
    std::fs::write(
        meta.path().join("config.yaml"),
        "model:\n  provider: meta-ai\n",
    )
    .unwrap();
    let meta_secrets = ProfileSecrets::load(&empty_env, meta.path(), None);
    assert!(!chat_tool_result_images_supported(
        "claude-sonnet-4-5",
        meta.path(),
        &meta_secrets
    ));

    let aux_on = tempfile::tempdir().unwrap();
    std::fs::write(
        aux_on.path().join("config.yaml"),
        "computer_use:\n  allow_aux_vision: true\n",
    )
    .unwrap();
    let aux_on_secrets = ProfileSecrets::load(&empty_env, aux_on.path(), None);
    assert!(computer_use_allow_aux_vision_at(
        aux_on.path(),
        &aux_on_secrets
    ));

    let aux_str = tempfile::tempdir().unwrap();
    std::fs::write(
        aux_str.path().join("config.yaml"),
        "computer_use:\n  allow_aux_vision: \"true\"\n",
    )
    .unwrap();
    let aux_str_secrets = ProfileSecrets::load(&empty_env, aux_str.path(), None);
    assert!(!computer_use_allow_aux_vision_at(
        aux_str.path(),
        &aux_str_secrets
    ));
}
