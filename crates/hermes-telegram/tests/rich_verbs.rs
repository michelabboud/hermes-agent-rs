//! Rich-verb integration tests against a local stub Bot API server.
//!
//! The stub binds `127.0.0.1:0` and records every request (method,
//! content type, raw body) so tests assert the exact Bot API calls
//! `editMessageText`, `deleteMessage`, `sendChatAction`,
//! `setMessageReaction`, `getChat` and the multipart uploads make,
//! plus the `getFile` + `/file/bot<TOKEN>/<path>` download pair.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use axum::body::{Body, Bytes};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hermes_gateway::{
    AdapterError, FileKind, Kind, Limits, MediaMessage, MediaSource, OutboundMessage,
    PlatformAdapter, RemoteFile, Route,
};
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
    /// Number of upcoming requests answered with a 429 (`retry_after`
    /// 0 so tests never sleep) before requests succeed again.
    flood_remaining: AtomicU32,
    /// Answer every request with a 429.
    flood_always: AtomicBool,
    /// Reject any request carrying `message_thread_id` as a vanished topic.
    thread_gone: AtomicBool,
    /// `getFile` answer: the `file_path` returned (JSON `null` when
    /// `None`) and the optional `file_size`.
    file_path: std::sync::Mutex<Option<String>>,
    file_size: std::sync::Mutex<Option<u64>>,
    /// Bytes served by the file route.
    file_body: std::sync::Mutex<Vec<u8>>,
    /// Serve the file body as a stream, without `Content-Length`.
    file_no_length: AtomicBool,
    /// Answer the file route with a 302 to `/elsewhere`.
    file_redirect: AtomicBool,
    /// Paths requested on the file route, in order.
    file_requests: std::sync::Mutex<Vec<String>>,
    /// Requests that reached the redirect destination.
    elsewhere_hits: AtomicU32,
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
    let has_thread = String::from_utf8_lossy(&body).contains("message_thread_id");
    state.requests.lock().await.push(Recorded {
        method: method.clone(),
        content_type,
        body: body.to_vec(),
    });
    let flooded = state.flood_always.load(Ordering::SeqCst)
        || state
            .flood_remaining
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
            .is_ok();
    if flooded {
        return Json(json!({
            "ok": false,
            "error_code": 429,
            "description": "Too Many Requests: retry after 0",
            "parameters": {"retry_after": 0}
        }));
    }
    if has_thread && state.thread_gone.load(Ordering::SeqCst) {
        return Json(json!({
            "ok": false,
            "error_code": 400,
            "description": "Bad Request: message thread not found"
        }));
    }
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
        "getFile" => {
            let path = state.file_path.lock().expect("stub lock").clone();
            let mut result = json!({
                "file_id": "opaque",
                "file_unique_id": "uniq",
                "file_path": path,
            });
            if let Some(size) = *state.file_size.lock().expect("stub lock") {
                result["file_size"] = json!(size);
            }
            Json(json!({"ok": true, "result": result}))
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

async fn file_handler(State(state): State<Arc<StubState>>, Path(path): Path<String>) -> Response {
    state.file_requests.lock().expect("stub lock").push(path);
    if state.file_redirect.load(Ordering::SeqCst) {
        return (StatusCode::FOUND, [(header::LOCATION, "/elsewhere")]).into_response();
    }
    let body = state.file_body.lock().expect("stub lock").clone();
    if state.file_no_length.load(Ordering::SeqCst) {
        // A stream body has no exact size, so hyper sends it chunked
        // with no Content-Length header.
        return Body::from_stream(Body::from(body).into_data_stream()).into_response();
    }
    body.into_response()
}

async fn elsewhere(State(state): State<Arc<StubState>>) -> Vec<u8> {
    state.elsewhere_hits.fetch_add(1, Ordering::SeqCst);
    b"leaked".to_vec()
}

async fn spawn_stub(state: Arc<StubState>) -> String {
    let app = Router::new()
        .route(&format!("/bot{DUMMY_TOKEN}/{{method}}"), post(handle))
        .route(
            &format!("/file/bot{DUMMY_TOKEN}/{{*path}}"),
            get(file_handler),
        )
        .route("/elsewhere", get(elsewhere))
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

fn thread_route(chat: &str, thread: Option<&str>) -> Route {
    Route {
        chat: chat.to_owned(),
        kind: Kind::Group,
        thread: thread.map(ToOwned::to_owned),
        scope: None,
    }
}

#[tokio::test]
async fn topic_wire() {
    let (adapter, state) = setup().await;
    let route = thread_route("-8", Some("7"));

    let receipt = adapter
        .send_to(
            &route,
            &OutboundMessage {
                chat_id: "-8".to_owned(),
                text: "hi".to_owned(),
                reply_to: Some("9".to_owned()),
            },
        )
        .await
        .expect("topic text ok");
    assert_eq!(receipt, "31337");

    let voice_receipt = adapter
        .media_to(
            &route,
            &MediaMessage {
                chat_id: "-8".to_owned(),
                source: MediaSource::Bytes(b"OggS fake voice".to_vec()),
                caption: None,
                file_name: Some("voice.ogg".to_owned()),
                reply_to: None,
            },
            true,
        )
        .await
        .expect("topic voice ok");
    assert_eq!(voice_receipt, "31337");

    let doc_receipt = adapter
        .media_to(
            &route,
            &MediaMessage {
                chat_id: "-8".to_owned(),
                source: MediaSource::Bytes(b"%PDF-1.4 fake-bytes".to_vec()),
                caption: None,
                file_name: Some("report.pdf".to_owned()),
                reply_to: None,
            },
            false,
        )
        .await
        .expect("topic document ok");
    assert_eq!(doc_receipt, "31337");

    adapter.typing_in(&route).await.expect("topic typing ok");

    let requests = state.requests.lock().await;
    assert_eq!(
        requests.len(),
        4,
        "{:?}",
        requests.iter().map(|r| &r.method).collect::<Vec<_>>()
    );

    assert_eq!(requests[0].method, "sendMessage");
    let text_body = json_body(&requests[0]);
    assert_eq!(text_body["chat_id"], -8);
    assert_eq!(text_body["message_thread_id"], 7);
    assert_eq!(text_body["text"], "hi");
    assert_eq!(text_body["reply_to_message_id"], 9);

    assert_eq!(requests[1].method, "sendVoice");
    assert!(
        requests[1].content_type.starts_with("multipart/form-data"),
        "{}",
        requests[1].content_type
    );
    let voice_body = String::from_utf8_lossy(&requests[1].body);
    assert!(voice_body.contains("message_thread_id"), "{voice_body}");
    assert!(voice_body.contains("\r\n7\r\n"), "{voice_body}");
    assert!(voice_body.contains("voice.ogg"), "{voice_body}");

    assert_eq!(requests[2].method, "sendDocument");
    let doc_body = String::from_utf8_lossy(&requests[2].body);
    assert!(doc_body.contains("message_thread_id"), "{doc_body}");
    assert!(doc_body.contains("\r\n7\r\n"), "{doc_body}");
    assert!(doc_body.contains("report.pdf"), "{doc_body}");

    assert_eq!(requests[3].method, "sendChatAction");
    let typing_body = json_body(&requests[3]);
    assert_eq!(typing_body["chat_id"], -8);
    assert_eq!(typing_body["message_thread_id"], 7);
    assert_eq!(typing_body["action"], "typing");
}

#[tokio::test]
async fn topic_general() {
    let (adapter, state) = setup().await;
    let route = thread_route("-8", Some("1"));

    adapter
        .send_to(
            &route,
            &OutboundMessage {
                chat_id: "-8".to_owned(),
                text: "general hello".to_owned(),
                reply_to: None,
            },
        )
        .await
        .expect("general-topic text ok");
    adapter.typing_in(&route).await.expect("general typing ok");

    let requests = state.requests.lock().await;
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].method, "sendMessage");
    let send_body = json_body(&requests[0]);
    assert!(
        send_body.get("message_thread_id").is_none(),
        "send omits General topic 1: {send_body}"
    );
    assert_eq!(requests[1].method, "sendChatAction");
    let typing_body = json_body(&requests[1]);
    assert_eq!(
        typing_body["message_thread_id"], 1,
        "typing retains General topic 1: {typing_body}"
    );
}

#[tokio::test]
async fn emoji_limit() {
    let (adapter, state) = setup().await;
    let route = thread_route("-8", Some("7"));
    // 2049 astral scalars: 2049 chars but 4098 UTF-16 units.
    let text: String = "\u{1f600}".repeat(2049);
    assert_eq!(text.chars().count(), 2049);
    assert_eq!(text.encode_utf16().count(), 4098);

    let err = adapter
        .send_to(
            &route,
            &OutboundMessage {
                chat_id: "-8".to_owned(),
                text: text.clone(),
                reply_to: None,
            },
        )
        .await
        .expect_err("over-limit topic text refused");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Platform { .. }),
        "{err:?}"
    );
    assert!(state.requests.lock().await.is_empty(), "no request sent");

    let edit_err = adapter
        .edit_message("-8", "42", &text)
        .await
        .expect_err("over-limit edit refused");
    assert!(
        matches!(edit_err, hermes_gateway::AdapterError::Platform { .. }),
        "{edit_err:?}"
    );
    assert!(state.requests.lock().await.is_empty(), "no request sent");

    // Exactly at the UTF-16 limit (2048 astral scalars) is allowed.
    let at_limit: String = "\u{1f600}".repeat(2048);
    adapter
        .send_to(
            &route,
            &OutboundMessage {
                chat_id: "-8".to_owned(),
                text: at_limit,
                reply_to: None,
            },
        )
        .await
        .expect("at-limit text ok");
    assert_eq!(state.requests.lock().await.len(), 1);
}

#[tokio::test]
async fn topic_invalid_and_mismatch_refused_without_request() {
    let (adapter, state) = setup().await;

    let bad_thread = thread_route("-8", Some("abc"));
    let err = adapter
        .send_to(
            &bad_thread,
            &OutboundMessage {
                chat_id: "-8".to_owned(),
                text: "hi".to_owned(),
                reply_to: None,
            },
        )
        .await
        .expect_err("non-numeric thread refused");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Malformed { .. }),
        "{err:?}"
    );

    let zero_thread = thread_route("-8", Some("0"));
    let err = adapter
        .typing_in(&zero_thread)
        .await
        .expect_err("zero thread refused");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Malformed { .. }),
        "{err:?}"
    );

    let mismatch = thread_route("-999", Some("7"));
    let err = adapter
        .send_to(
            &mismatch,
            &OutboundMessage {
                chat_id: "-8".to_owned(),
                text: "hi".to_owned(),
                reply_to: None,
            },
        )
        .await
        .expect_err("route/chat mismatch refused");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Malformed { .. }),
        "{err:?}"
    );

    assert!(state.requests.lock().await.is_empty(), "no request sent");
}

#[tokio::test]
async fn answer_callback_posts_answer_callback_query() {
    let (adapter, state) = setup().await;
    adapter
        .answer_callback("q123", "Done")
        .await
        .expect("answer callback ok");
    let requests = state.requests.lock().await;
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "answerCallbackQuery");
    let body = json_body(&requests[0]);
    assert_eq!(body["callback_query_id"], "q123");
    assert_eq!(body["text"], "Done");
}

#[tokio::test]
async fn telegram_limits_are_utf16() {
    let (adapter, _state) = setup().await;
    assert_eq!(
        adapter.limits(),
        Limits {
            text: 4096,
            caption: 1024,
            utf16: true,
            max_parts: Some(8),
        }
    );
}

#[tokio::test]
async fn send_media_caption_counts_utf16_without_splitting() {
    let (adapter, state) = setup().await;
    // 600 astral scalars = 1200 UTF-16 units; clamped to 512 scalars.
    let caption: String = "\u{1f600}".repeat(600);
    adapter
        .send_media(&MediaMessage {
            chat_id: "555".to_owned(),
            source: MediaSource::Url("https://example.invalid/cat.png".to_owned()),
            caption: Some(caption),
            file_name: None,
            reply_to: None,
        })
        .await
        .expect("media ok");
    let requests = state.requests.lock().await;
    assert_eq!(requests[0].method, "sendPhoto");
    let body = json_body(&requests[0]);
    let sent_caption = body["caption"].as_str().expect("caption is text");
    assert_eq!(sent_caption.encode_utf16().count(), 1024);
    assert_eq!(sent_caption.chars().count(), 512);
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

fn text_msg(chat: &str, reply_to: Option<&str>) -> OutboundMessage {
    OutboundMessage {
        chat_id: chat.to_owned(),
        text: "hi".to_owned(),
        reply_to: reply_to.map(ToOwned::to_owned),
    }
}

fn media_msg(chat: &str, source: MediaSource, reply_to: Option<&str>) -> MediaMessage {
    MediaMessage {
        chat_id: chat.to_owned(),
        source,
        caption: None,
        file_name: Some("report.pdf".to_owned()),
        reply_to: reply_to.map(ToOwned::to_owned),
    }
}

fn assert_malformed<T: std::fmt::Debug>(
    result: Result<T, hermes_gateway::AdapterError>,
    what: &str,
) {
    match result {
        Err(hermes_gateway::AdapterError::Malformed { .. }) => {}
        other => panic!("{what}: expected Malformed refusal, got {other:?}"),
    }
}

#[tokio::test]
async fn invalid_ids_refused_without_request() {
    let (adapter, state) = setup().await;
    let route = thread_route("-8", Some("7"));

    // Message ids must be positive integers.
    for bad in ["0", "-3", "abc", ""] {
        assert_malformed(
            adapter.edit_message("555", bad, "x").await,
            "edit message id",
        );
        assert_malformed(
            adapter.delete_message("555", bad).await,
            "delete message id",
        );
    }
    // Reply anchors are message ids: invalid ones are refused, never dropped.
    for bad in ["abc", "0", "-9"] {
        assert_malformed(
            adapter.send_to(&route, &text_msg("-8", Some(bad))).await,
            "send_to reply anchor",
        );
        assert_malformed(
            adapter.send(&text_msg("-8", Some(bad))).await,
            "send reply anchor",
        );
        assert_malformed(
            adapter
                .media_to(
                    &route,
                    &media_msg(
                        "-8",
                        MediaSource::Url("https://example.invalid/a.pdf".to_owned()),
                        Some(bad),
                    ),
                    false,
                )
                .await,
            "media_to url reply anchor",
        );
        assert_malformed(
            adapter
                .media_to(
                    &route,
                    &media_msg("-8", MediaSource::Bytes(b"%PDF".to_vec()), Some(bad)),
                    false,
                )
                .await,
            "media_to bytes reply anchor",
        );
    }
    // Chat ids: a non-zero integer or an @username, nothing else.
    for bad in ["0", "abc", "-0", "12 34", "@x"] {
        assert_malformed(adapter.send(&text_msg(bad, None)).await, "send chat");
        assert_malformed(adapter.edit_message(bad, "42", "x").await, "edit chat");
        assert_malformed(adapter.delete_message(bad, "42").await, "delete chat");
        assert_malformed(adapter.send_typing(bad).await, "legacy typing chat");
        assert_malformed(
            adapter.typing_in(&thread_route(bad, Some("7"))).await,
            "typing_in chat",
        );
    }
    assert!(state.requests.lock().await.is_empty(), "no request sent");

    // Valid forms still go through: negative supergroup id and @username.
    adapter
        .send(&text_msg("-1001234567890", None))
        .await
        .expect("supergroup id ok");
    adapter
        .send(&text_msg("@teamchat", None))
        .await
        .expect("username ok");
    assert_eq!(state.requests.lock().await.len(), 2);
}

#[tokio::test]
async fn rich_verbs_honour_flood_budget_and_keep_topic_on_retry() {
    let (adapter, state) = setup().await;
    let route = thread_route("-8", Some("7"));

    // Two 429s then success: edit, typing, answer_callback and the topic
    // sends each retry in place and finish on the third request.
    state.flood_remaining.store(2, Ordering::SeqCst);
    let receipt = adapter
        .edit_message("555", "42", "again")
        .await
        .expect("edit survives flood");
    assert_eq!(receipt, "999");
    assert_eq!(state.requests.lock().await.len(), 3);
    state.requests.lock().await.clear();

    state.flood_remaining.store(2, Ordering::SeqCst);
    adapter
        .answer_callback("q1", "ok")
        .await
        .expect("callback survives flood");
    assert_eq!(state.requests.lock().await.len(), 3);
    state.requests.lock().await.clear();

    state.flood_remaining.store(2, Ordering::SeqCst);
    adapter
        .typing_in(&route)
        .await
        .expect("typing survives flood");
    state.flood_remaining.store(2, Ordering::SeqCst);
    adapter
        .send_to(&route, &text_msg("-8", Some("9")))
        .await
        .expect("topic send survives flood");
    state.flood_remaining.store(2, Ordering::SeqCst);
    adapter
        .media_to(
            &route,
            &media_msg("-8", MediaSource::Bytes(b"%PDF".to_vec()), None),
            false,
        )
        .await
        .expect("topic upload survives flood");
    let requests = state.requests.lock().await;
    assert_eq!(requests.len(), 9);
    for r in requests.iter() {
        assert!(
            String::from_utf8_lossy(&r.body).contains("message_thread_id"),
            "{} retry lost the topic",
            r.method
        );
    }
    drop(requests);
    state.requests.lock().await.clear();

    // A flood that never ends stops at the ten-retry cap: 11 requests.
    state.flood_always.store(true, Ordering::SeqCst);
    let err = adapter
        .edit_message("555", "42", "never")
        .await
        .expect_err("endless flood is an error");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Platform { .. }),
        "{err:?}"
    );
    assert_eq!(state.requests.lock().await.len(), 11);
}

#[tokio::test]
async fn topic_failure_is_never_retried_in_parent_chat() {
    let (adapter, state) = setup().await;
    let route = thread_route("-8", Some("7"));
    state.thread_gone.store(true, Ordering::SeqCst);

    let err = adapter
        .send_to(&route, &text_msg("-8", None))
        .await
        .expect_err("vanished topic is an error");
    assert!(
        matches!(err, hermes_gateway::AdapterError::Platform { .. }),
        "{err:?}"
    );
    assert!(!format!("{err:?}").contains(DUMMY_TOKEN), "{err:?}");
    adapter
        .media_to(
            &route,
            &media_msg("-8", MediaSource::Bytes(b"%PDF".to_vec()), None),
            false,
        )
        .await
        .expect_err("vanished topic fails uploads too");
    adapter
        .typing_in(&route)
        .await
        .expect_err("vanished topic fails typing");

    let requests = state.requests.lock().await;
    assert_eq!(
        requests.len(),
        3,
        "one attempt per verb, no parent-chat retry"
    );
    for r in requests.iter() {
        assert!(
            String::from_utf8_lossy(&r.body).contains("message_thread_id"),
            "{} attempt was not in the topic",
            r.method
        );
    }
}

/// Configure the `getFile` answer and the served bytes.
fn serve_file(state: &StubState, path: Option<&str>, size: Option<u64>, body: &[u8]) {
    *state.file_path.lock().expect("stub lock") = path.map(ToOwned::to_owned);
    *state.file_size.lock().expect("stub lock") = size;
    *state.file_body.lock().expect("stub lock") = body.to_vec();
    state.file_requests.lock().expect("stub lock").clear();
}

fn remote_file(mime: Option<&str>, size: Option<u64>) -> RemoteFile {
    RemoteFile {
        id: "opaque".to_owned(),
        kind: FileKind::Image,
        name: None,
        mime: mime.map(ToOwned::to_owned),
        size,
    }
}

fn file_requests(state: &StubState) -> Vec<String> {
    state.file_requests.lock().expect("stub lock").clone()
}

/// Neither the token nor a request URL may surface in a download error.
fn assert_redacted(err: &AdapterError) {
    for rendered in [format!("{err:?}"), err.to_string()] {
        assert!(!rendered.contains(DUMMY_TOKEN), "{rendered}");
        assert!(!rendered.contains("/file/bot"), "{rendered}");
        assert!(!rendered.contains("http://"), "{rendered}");
    }
}

#[tokio::test]
async fn download_ok() {
    let (adapter, state) = setup().await;
    let jpeg = [0xff, 0xd8, 0xff, 0xe0];
    serve_file(&state, Some("photos/f.jpg"), Some(4), &jpeg);

    let got = adapter
        .download(&remote_file(Some("image/jpeg"), Some(4)), 1024)
        .await
        .expect("download ok");
    assert_eq!(got.bytes, jpeg);
    assert_eq!(got.mime, "image/jpeg");
    {
        let requests = state.requests.lock().await;
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].method, "getFile");
        assert_eq!(json_body(&requests[0]), json!({"file_id": "opaque"}));
    }
    assert_eq!(file_requests(&state), ["photos/f.jpg"]);

    // No declared MIME falls back to octet-stream; a response without
    // Content-Length inside the limit is accepted.
    state.file_no_length.store(true, Ordering::SeqCst);
    serve_file(&state, Some("photos/f.jpg"), None, &jpeg);
    let got = adapter
        .download(&remote_file(None, Some(4)), 4)
        .await
        .expect("length-less download within the limit");
    assert_eq!(got.bytes, jpeg);
    assert_eq!(got.mime, "application/octet-stream");
}

#[tokio::test]
async fn download_bound() {
    let (adapter, state) = setup().await;
    state.file_no_length.store(true, Ordering::SeqCst);
    serve_file(&state, Some("photos/f.jpg"), None, b"123456789");

    // Precondition: the stub really omits Content-Length here.
    let direct = reqwest::get(format!(
        "{}/file/bot{DUMMY_TOKEN}/photos/f.jpg",
        adapter.config().base_url
    ))
    .await
    .expect("direct stub fetch");
    assert!(direct.headers().get(header::CONTENT_LENGTH).is_none());
    assert_eq!(direct.bytes().await.expect("direct body").len(), 9);
    state.file_requests.lock().expect("stub lock").clear();

    // The provider under-declares (4 bytes) and streams 9 with no
    // length: the running count refuses past the limit of 8.
    let err = adapter
        .download(&remote_file(Some("image/jpeg"), Some(4)), 8)
        .await
        .expect_err("9 streamed bytes exceed a limit of 8");
    assert_redacted(&err);
    assert_eq!(file_requests(&state), ["photos/f.jpg"]);

    // A declared Content-Length over the limit is refused as well.
    state.file_no_length.store(false, Ordering::SeqCst);
    serve_file(&state, Some("photos/f.jpg"), None, b"123456789");
    let err = adapter
        .download(&remote_file(None, Some(4)), 8)
        .await
        .expect_err("declared 9 bytes exceed a limit of 8");
    assert_redacted(&err);

    // An empty body is never a download.
    serve_file(&state, Some("photos/f.jpg"), None, b"");
    adapter
        .download(&remote_file(None, Some(4)), 8)
        .await
        .expect_err("empty data refused");
}

#[tokio::test]
async fn download_refuses_before_fetch() {
    let (adapter, state) = setup().await;
    serve_file(&state, Some("photos/f.jpg"), Some(4), b"1234");
    let cap = 20 * 1024 * 1024_u64;

    // Refused before getFile: zero limit, unknown, zero or known
    // oversize, oversize against the 20 MiB cloud cap, empty id.
    let mut empty_id = remote_file(None, Some(4));
    empty_id.id.clear();
    let cases = [
        (remote_file(None, Some(4)), 0),
        (remote_file(None, None), 1024),
        (remote_file(None, Some(0)), 1024),
        (remote_file(None, Some(9)), 8),
        (remote_file(None, Some(cap + 1)), usize::MAX),
        (empty_id, 1024),
    ];
    for (file, max) in cases {
        let err = adapter
            .download(&file, max)
            .await
            .expect_err("refused before any request");
        assert_redacted(&err);
    }
    assert!(state.requests.lock().await.is_empty());

    // getFile's own size is checked too: refused before the fetch.
    serve_file(&state, Some("photos/f.jpg"), Some(9), b"123456789");
    adapter
        .download(&remote_file(None, Some(4)), 8)
        .await
        .expect_err("getFile size over the limit");
    assert_eq!(state.requests.lock().await.len(), 1);
    assert!(file_requests(&state).is_empty());
}

#[tokio::test]
async fn download_path_matrix() {
    let (adapter, state) = setup().await;
    let bad: [Option<&str>; 16] = [
        None,
        Some(""),
        Some("/etc/passwd"),
        Some("photos/../../etc/passwd"),
        Some(".."),
        Some("."),
        Some("photos/./f.jpg"),
        Some("photos/%2e%2e/f.jpg"),
        Some("photos/f%2Ejpg"),
        Some("photos/f.jpg?x=1"),
        Some("photos/f.jpg#frag"),
        Some("photos\\f.jpg"),
        Some("photos//f.jpg"),
        Some("photos/f.jpg/"),
        Some("photos/f jpg"),
        Some("photos/\u{444}.jpg"),
    ];
    for path in bad {
        serve_file(&state, path, Some(4), b"1234");
        let err = adapter
            .download(&remote_file(None, Some(4)), 1024)
            .await
            .expect_err("unsafe file_path refused");
        assert_redacted(&err);
        assert!(
            file_requests(&state).is_empty(),
            "{path:?} reached the file route"
        );
    }

    // A redirect is refused and never followed, even on loopback.
    state.file_redirect.store(true, Ordering::SeqCst);
    serve_file(&state, Some("photos/f.jpg"), Some(4), b"1234");
    let err = adapter
        .download(&remote_file(None, Some(4)), 1024)
        .await
        .expect_err("redirect refused");
    assert_redacted(&err);
    assert_eq!(file_requests(&state), ["photos/f.jpg"]);
    assert_eq!(state.elsewhere_hits.load(Ordering::SeqCst), 0);
}
