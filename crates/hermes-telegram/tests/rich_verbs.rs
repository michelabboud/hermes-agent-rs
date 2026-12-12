//! Rich-verb integration tests against a local stub Bot API server.
//!
//! The stub binds `127.0.0.1:0` and records every request (method,
//! content type, raw body) so tests assert the exact Bot API calls
//! `editMessageText`, `deleteMessage`, `sendChatAction`,
//! `setMessageReaction`, `getChat` and the multipart uploads make.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::routing::post;
use axum::{Json, Router};
use hermes_gateway::{MediaMessage, MediaSource, PlatformAdapter};
use hermes_telegram::TelegramAdapter;
use serde_json::{Value, json};
use tokio::net::TcpListener;

const DUMMY_TOKEN: &str = "123456:dummy-token-for-tests";

#[derive(Default)]
struct Recorded {
    method: String,
    content_type: String,
    body: Vec<u8>,
}

#[derive(Default)]
struct StubState {
    requests: tokio::sync::Mutex<Vec<Recorded>>,
    edit_not_modified: AtomicBool,
}

async fn handle(
    State(state): State<Arc<StubState>>,
    Path(method): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Json<Value> {
    let content_type = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    state.requests.lock().await.push(Recorded {
        method: method.clone(),
        content_type,
        body: body.to_vec(),
    });
    match method.as_str() {
        "editMessageText" if state.edit_not_modified.load(Ordering::SeqCst) => Json(json!({
            "ok": false,
            "error_code": 400,
            "description": "Bad Request: message is not modified"
        })),
        "editMessageText" => Json(json!({"ok": true, "result": {"message_id": 999}})),
        "deleteMessage" | "sendChatAction" | "setMessageReaction" => {
            Json(json!({"ok": true, "result": true}))
        }
        "getChat" => Json(json!({
            "ok": true,
            "result": {
                "id": -1001, "title": "Team Chat", "username": "teamchat",
                "type": "supergroup", "is_forum": true
            }
        })),
        _ => Json(json!({"ok": true, "result": {"message_id": 31337}})),
    }
}

async fn spawn_stub(state: Arc<StubState>) -> String {
    let app = Router::new()
        .route(&format!("/bot{DUMMY_TOKEN}/{{method}}"), post(handle))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub listener on port 0");
    let addr = listener.local_addr().expect("stub addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub server runs");
    });
    format!("http://{addr}")
}

fn adapter_for(base_url: &str) -> TelegramAdapter {
    TelegramAdapter::with_token_and_base_url(DUMMY_TOKEN, base_url).expect("adapter builds")
}

async fn setup() -> (TelegramAdapter, Arc<StubState>) {
    let state = Arc::new(StubState::default());
    let base = spawn_stub(Arc::clone(&state)).await;
    (adapter_for(&base), state)
}

fn json_body(recorded: &Recorded) -> Value {
    serde_json::from_slice(&recorded.body).expect("request body is JSON")
}

#[tokio::test]
async fn edit_posts_edit_message_text_and_returns_receipt() {
    let (adapter, state) = setup().await;
    let receipt = adapter
        .edit_message("555", "42", "edited text")
        .await
        .expect("edit ok");
    assert_eq!(receipt, "999");
    let requests = state.requests.lock().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "editMessageText");
    let body = json_body(&requests[0]);
    assert_eq!(body["chat_id"], 555);
    assert_eq!(body["message_id"], 42);
    assert_eq!(body["text"], "edited text");
}

#[tokio::test]
async fn edit_not_modified_is_success_with_same_id() {
    let (adapter, state) = setup().await;
    state.edit_not_modified.store(true, Ordering::SeqCst);
    let receipt = adapter
        .edit_message("555", "42", "same text")
        .await
        .expect("not-modified edit is success");
    assert_eq!(receipt, "42");
}

#[tokio::test]
async fn edit_over_limit_is_named_error_without_request() {
    let (adapter, state) = setup().await;
    let long = "x".repeat(4097);
    let err = adapter
        .edit_message("555", "42", &long)
        .await
        .expect_err("over-limit edit rejected");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Platform { .. }),
        "{err:?}"
    );
    assert!(state.requests.lock().await.is_empty());
}

#[tokio::test]
async fn delete_posts_delete_message() {
    let (adapter, state) = setup().await;
    adapter
        .delete_message("555", "42")
        .await
        .expect("delete ok");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "deleteMessage");
    let body = json_body(&requests[0]);
    assert_eq!(body["chat_id"], 555);
    assert_eq!(body["message_id"], 42);
}

#[tokio::test]
async fn typing_posts_send_chat_action() {
    let (adapter, state) = setup().await;
    adapter.send_typing("555").await.expect("typing ok");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "sendChatAction");
    let body = json_body(&requests[0]);
    assert_eq!(body["chat_id"], 555);
    assert_eq!(body["action"], "typing");
}

#[tokio::test]
async fn add_reaction_posts_set_message_reaction() {
    let (adapter, state) = setup().await;
    adapter
        .add_reaction("555", "42", "👍")
        .await
        .expect("reaction ok");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "setMessageReaction");
    let body = json_body(&requests[0]);
    assert_eq!(body["message_id"], 42);
    assert_eq!(body["reaction"][0]["type"], "emoji");
    assert_eq!(body["reaction"][0]["emoji"], "👍");
}

#[tokio::test]
async fn remove_reaction_posts_empty_reaction_list() {
    let (adapter, state) = setup().await;
    adapter
        .remove_reaction("555", "42", "👍")
        .await
        .expect("reaction removal ok");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "setMessageReaction");
    let body = json_body(&requests[0]);
    assert_eq!(body["reaction"], json!([]));
}

#[tokio::test]
async fn get_chat_info_maps_title_forum_and_username() {
    let (adapter, state) = setup().await;
    let info = adapter.get_chat_info("-1001").await.expect("chat info ok");
    assert_eq!(info.name, "Team Chat");
    assert_eq!(info.chat_type, "forum");
    assert_eq!(info.username.as_deref(), Some("teamchat"));
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "getChat");
    assert_eq!(json_body(&requests[0])["chat_id"], -1001);
}

#[tokio::test]
async fn send_media_url_posts_send_photo_json() {
    let (adapter, state) = setup().await;
    let receipt = adapter
        .send_media(&MediaMessage {
            chat_id: "555".to_owned(),
            source: MediaSource::Url("https://example.invalid/cat.png".to_owned()),
            caption: Some("a cat".to_owned()),
            file_name: None,
            reply_to: None,
        })
        .await
        .expect("media ok");
    assert_eq!(receipt, "31337");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "sendPhoto");
    let body = json_body(&requests[0]);
    assert_eq!(body["photo"], "https://example.invalid/cat.png");
    assert_eq!(body["caption"], "a cat");
}

#[tokio::test]
async fn send_media_bytes_uploads_multipart_document() {
    let (adapter, state) = setup().await;
    let receipt = adapter
        .send_media(&MediaMessage {
            chat_id: "555".to_owned(),
            source: MediaSource::Bytes(b"%PDF-1.4 fake-bytes".to_vec()),
            caption: None,
            file_name: Some("report.pdf".to_owned()),
            reply_to: None,
        })
        .await
        .expect("upload ok");
    assert_eq!(receipt, "31337");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "sendDocument");
    assert!(
        requests[0].content_type.starts_with("multipart/form-data"),
        "{}",
        requests[0].content_type
    );
    let body = String::from_utf8_lossy(&requests[0].body);
    assert!(body.contains("report.pdf"), "{body}");
    assert!(body.contains("%PDF-1.4 fake-bytes"), "{body}");
    assert!(body.contains("555"), "{body}");
}

#[tokio::test]
async fn send_voice_ogg_uploads_send_voice_multipart() {
    let (adapter, state) = setup().await;
    let receipt = adapter
        .send_voice(&MediaMessage {
            chat_id: "555".to_owned(),
            source: MediaSource::Bytes(b"OggS fake voice".to_vec()),
            caption: None,
            file_name: Some("voice.ogg".to_owned()),
            reply_to: None,
        })
        .await
        .expect("voice ok");
    assert_eq!(receipt, "31337");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "sendVoice");
    let body = String::from_utf8_lossy(&requests[0].body);
    assert!(body.contains("voice.ogg"), "{body}");
    assert!(body.contains("OggS fake voice"), "{body}");
}

#[tokio::test]
async fn capabilities_report_all_rich_verbs_and_shutdown_refuses() {
    let (adapter, state) = setup().await;
    let caps = adapter.capabilities();
    assert!(caps.media_send && caps.voice_send && caps.edit_message);
    assert!(caps.delete_message && caps.typing && caps.reactions && caps.chat_info);
    adapter.shutdown().await;
    let err = adapter
        .edit_message("555", "42", "late")
        .await
        .expect_err("shut-down adapter refuses");
    assert!(matches!(err, hermes_gateway::AdapterError::Unavailable(_)));
    assert!(state.requests.lock().await.is_empty());
}
