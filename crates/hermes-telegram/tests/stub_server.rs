//! Integration tests against a local stub Bot API server.
//!
//! The stub binds `127.0.0.1:0` (kernel-assigned port) and is reached
//! through the adapter's injectable base URL. No external network, no
//! troll reservation, no real bot token.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::{Json, Router, extract::State, routing::post};
use hermes_gateway::{OutboundMessage, PlatformAdapter};
use hermes_telegram::{TelegramAdapter, TelegramConfig};
use serde_json::{Value, json};
use tokio::net::TcpListener;

const DUMMY_TOKEN: &str = "123456:dummy-token-for-tests";

/// Behaviour knobs for the stub, shared with the test body.
#[derive(Default)]
struct StubState {
    /// How many `sendMessage` calls to answer with 429 before succeeding.
    flood_times: AtomicUsize,
    /// `retry_after` (seconds) returned on flood responses.
    flood_retry_after: u64,
    /// Artificial per-call latency for `sendMessage`, exposing ordering.
    send_delay_ms: u64,
    send_calls: AtomicUsize,
    poll_calls: AtomicUsize,
    /// Texts received by `sendMessage`, in arrival order.
    received_texts: tokio::sync::Mutex<Vec<String>>,
    /// First `getUpdates` response payload; later calls return empty.
    first_updates: tokio::sync::Mutex<Option<Value>>,
    /// Provider-side update queue: every `getUpdates` answers the
    /// updates whose `update_id` is at or past the requested offset,
    /// so an unadvanced offset redelivers exactly like Telegram.
    queued_updates: tokio::sync::Mutex<Vec<Value>>,
    /// `offset` of every `getUpdates` request, in arrival order.
    requested_offsets: tokio::sync::Mutex<Vec<i64>>,
}

/// Simulated long-poll latency for an empty `getUpdates` answer, so
/// an idle poller does not spin against the stub.
const EMPTY_POLL_DELAY: Duration = Duration::from_millis(20);

async fn handle_send_message(
    State(state): State<Arc<StubState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.send_calls.fetch_add(1, Ordering::SeqCst);
    if state.send_delay_ms > 0 {
        tokio::time::sleep(Duration::from_millis(state.send_delay_ms)).await;
    }
    let text = body
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    state.received_texts.lock().await.push(text);

    let prior = state.flood_times.load(Ordering::SeqCst);
    if prior > 0 {
        state.flood_times.fetch_sub(1, Ordering::SeqCst);
        return Json(json!({
            "ok": false,
            "error_code": 429,
            "description": "Too Many Requests: retry after 1",
            "parameters": {"retry_after": state.flood_retry_after},
        }));
    }
    Json(json!({
        "ok": true,
        "result": {
            "message_id": 4242,
            "date": 1_700_000_000,
            "chat": {"id": body.get("chat_id").cloned().unwrap_or(json!(0)), "type": "private"},
            "text": "echo"
        }
    }))
}

async fn handle_get_updates(
    State(state): State<Arc<StubState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    state.poll_calls.fetch_add(1, Ordering::SeqCst);
    let offset = body.get("offset").and_then(Value::as_i64).unwrap_or(0);
    state.requested_offsets.lock().await.push(offset);
    if let Some(updates) = state.first_updates.lock().await.take() {
        return Json(json!({"ok": true, "result": updates}));
    }
    let pending: Vec<Value> = state
        .queued_updates
        .lock()
        .await
        .iter()
        .filter(|u| u.get("update_id").and_then(Value::as_i64).unwrap_or(-1) >= offset)
        .cloned()
        .collect();
    if pending.is_empty() {
        tokio::time::sleep(EMPTY_POLL_DELAY).await;
    }
    Json(json!({"ok": true, "result": pending}))
}

async fn spawn_stub(state: Arc<StubState>) -> String {
    let app = Router::new()
        .route(
            &format!("/bot{DUMMY_TOKEN}/sendMessage"),
            post(handle_send_message),
        )
        .route(
            &format!("/bot{DUMMY_TOKEN}/getUpdates"),
            post(handle_get_updates),
        )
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

fn outbound(chat_id: &str, text: &str) -> OutboundMessage {
    OutboundMessage {
        chat_id: chat_id.to_owned(),
        text: text.to_owned(),
        reply_to: None,
    }
}

#[tokio::test]
async fn send_returns_message_id_as_receipt() {
    let state = Arc::new(StubState::default());
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = adapter_for(&base);
    assert_eq!(adapter.platform(), "telegram");

    let receipt = adapter
        .send(&outbound("555", "hello telegram"))
        .await
        .expect("send succeeds against stub");
    assert_eq!(receipt, "4242");
    assert_eq!(state.send_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn poll_feeds_next_inbound_then_shutdown_ends_stream() {
    let state = Arc::new(StubState::default());
    *state.first_updates.lock().await = Some(json!([{
        "update_id": 9001,
        "message": {
            "message_id": 77, "date": 1_700_000_100,
            "chat": {"id": 555, "type": "private"},
            "from": {"id": 555, "first_name": "Test"},
            "text": "ping from stub"
        }
    }]));
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = adapter_for(&base);

    adapter.start_polling();
    let inbound = tokio::time::timeout(Duration::from_secs(5), adapter.next_inbound())
        .await
        .expect("inbound arrives promptly")
        .expect("inbound present while polling");
    assert_eq!(inbound.text, "ping from stub");
    assert_eq!(inbound.chat_id, "555");
    assert_eq!(inbound.user_id, "555");
    assert_eq!(inbound.message_id.as_deref(), Some("77"));
    assert_eq!(inbound.platform, "telegram");

    adapter.shutdown().await;
    let after = tokio::time::timeout(Duration::from_secs(2), adapter.next_inbound())
        .await
        .expect("next_inbound returns after shutdown, does not hang");
    assert!(after.is_none(), "closed adapter yields None");
}

#[tokio::test]
async fn per_chat_fifo_preserves_submission_order() {
    let state = Arc::new(StubState {
        send_delay_ms: 120,
        ..Default::default()
    });
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = Arc::new(adapter_for(&base));

    // Spawn sends to the SAME chat with a stagger so lock acquisition
    // order is deterministic. The stub records arrival order; FIFO
    // means the server must see them in submission order even though
    // each HTTP call is slow.
    let mut handles = Vec::new();
    for i in 0..3 {
        let adapter = Arc::clone(&adapter);
        handles.push(tokio::spawn(async move {
            adapter
                .send(&outbound("555", &format!("msg-{i}")))
                .await
                .expect("send ok")
        }));
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    for h in handles {
        assert_eq!(h.await.expect("task joins"), "4242");
    }
    let seen = state.received_texts.lock().await.clone();
    assert_eq!(seen, vec!["msg-0", "msg-1", "msg-2"]);
}

#[tokio::test]
async fn flood_429_retries_until_success_within_budget() {
    let state = Arc::new(StubState {
        flood_times: AtomicUsize::new(2),
        flood_retry_after: 1,
        ..Default::default()
    });
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = TelegramAdapter::new(
        TelegramConfig::new(DUMMY_TOKEN)
            .with_base_url(base)
            .with_flood_budget(Duration::from_secs(10)),
    )
    .expect("adapter builds");

    let receipt = adapter
        .send(&outbound("555", "please retry me"))
        .await
        .expect("send eventually succeeds after 429s");
    assert_eq!(receipt, "4242");
    assert_eq!(state.send_calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn flood_429_over_budget_fails_fast_without_sleeping() {
    let state = Arc::new(StubState {
        flood_times: AtomicUsize::new(5),
        flood_retry_after: 60,
        ..Default::default()
    });
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = TelegramAdapter::new(
        TelegramConfig::new(DUMMY_TOKEN)
            .with_base_url(base)
            .with_flood_budget(Duration::from_secs(5)),
    )
    .expect("adapter builds");

    let started = std::time::Instant::now();
    let err = adapter
        .send(&outbound("555", "doomed by flood"))
        .await
        .expect_err("over-budget flood must fail");
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "must not sleep 60s"
    );
    assert!(
        matches!(err, hermes_gateway::AdapterError::Platform { .. }),
        "{err:?}"
    );
    assert_eq!(state.send_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn send_empty_text_is_platform_error_not_panic() {
    let state = Arc::new(StubState::default());
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = adapter_for(&base);
    let err = adapter
        .send(&outbound("555", ""))
        .await
        .expect_err("empty text rejected");
    assert!(matches!(err, hermes_gateway::AdapterError::Platform { .. }));
    assert_eq!(state.send_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn webhook_update_flows_into_next_inbound() {
    let state = Arc::new(StubState::default());
    let base = spawn_stub(state).await;
    let adapter = TelegramAdapter::new(
        TelegramConfig::new(DUMMY_TOKEN)
            .with_base_url(base)
            .with_webhook_secret("whsec-test"),
    )
    .expect("adapter builds");

    let body = br#"{"update_id": 5, "message": {"message_id": 9, "date": 1700000000, "chat": {"id": 42}, "from": {"id": 42}, "text": "via webhook"}}"#;
    let parsed = adapter
        .handle_webhook_update(Some("whsec-test"), body)
        .await
        .expect("webhook accepted")
        .expect("message present");
    assert_eq!(parsed.text, "via webhook");

    let inbound = tokio::time::timeout(Duration::from_secs(2), adapter.next_inbound())
        .await
        .expect("webhook message queued")
        .expect("inbound present");
    assert_eq!(inbound.chat_id, "42");

    // Wrong secret: rejected, nothing queued.
    let err = adapter
        .handle_webhook_update(Some("wrong"), body)
        .await
        .expect_err("bad secret rejected");
    assert!(matches!(err, hermes_gateway::AdapterError::Platform { .. }));
}

fn dm_update(update_id: i64, text: &str) -> Value {
    json!({
        "update_id": update_id,
        "message": {
            "message_id": update_id * 10, "date": 1_700_000_000,
            "chat": {"id": 555, "type": "private"},
            "from": {"id": 555, "first_name": "Test"},
            "text": text
        }
    })
}

async fn offsets(state: &StubState) -> Vec<i64> {
    state.requested_offsets.lock().await.clone()
}

/// Wait until the stub has seen a `getUpdates` request at `offset`.
async fn wait_for_offset(state: &StubState, offset: i64) {
    let reached = tokio::time::timeout(Duration::from_secs(5), async {
        while !offsets(state).await.contains(&offset) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    if reached.is_err() {
        panic!(
            "no getUpdates at offset {offset}: {:?}",
            offsets(state).await
        );
    }
}

#[tokio::test]
async fn poll_ack_barrier() {
    let state = Arc::new(StubState::default());
    *state.queued_updates.lock().await = vec![dm_update(5, "five"), dm_update(6, "six")];
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = adapter_for(&base);
    adapter.start_polling();

    let first = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
        .await
        .expect("event 5 arrives")
        .expect("adapter open");
    assert_eq!(first.event_id, "5");
    assert_eq!(first.msg.text, "five");
    // Unsettled: the poller must neither advance past 5 nor queue 6.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let seen = offsets(&state).await;
    assert!(
        seen.iter().all(|o| *o < 6),
        "offset advanced past unsettled update 5: {seen:?}"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(100), adapter.next_event())
            .await
            .is_err(),
        "update 6 must not be queued before 5 settles"
    );

    // Negative settlement: the same offset is re-requested and 5 is
    // delivered again, never skipped.
    let before_retry = offsets(&state).await;
    adapter.settled("5", false).await;
    let retried = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
        .await
        .expect("event 5 redelivered after rejection")
        .expect("adapter open");
    assert_eq!(retried.event_id, "5");
    let after_retry = offsets(&state).await;
    assert!(
        after_retry.len() > before_retry.len(),
        "rejection must re-request getUpdates: {after_retry:?}"
    );
    assert_eq!(
        after_retry.last(),
        before_retry.first(),
        "retry must reuse the unadvanced offset: {after_retry:?}"
    );
    assert!(after_retry.iter().all(|o| *o < 6), "{after_retry:?}");

    // Positive settlement permits 6, in provider order.
    adapter.settled("5", true).await;
    let second = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
        .await
        .expect("event 6 arrives after 5 is accepted")
        .expect("adapter open");
    assert_eq!(second.event_id, "6");
    assert_eq!(second.msg.text, "six");
    adapter.settled("6", true).await;
    wait_for_offset(&state, 7).await;

    adapter.shutdown().await;
}

#[tokio::test]
async fn cancelled_poll_keeps_event() {
    let state = Arc::new(StubState::default());
    let base = spawn_stub(Arc::clone(&state)).await;
    let adapter = adapter_for(&base);
    adapter.start_polling();

    // An empty poll is cancelled by its timeout before anything arrives.
    assert!(
        tokio::time::timeout(Duration::from_millis(150), adapter.next_event())
            .await
            .is_err(),
        "no event exists yet"
    );
    *state.queued_updates.lock().await = vec![dm_update(11, "late")];
    let event = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
        .await
        .expect("the real event is still delivered after a cancelled poll")
        .expect("adapter open");
    assert_eq!(event.event_id, "11");
    assert_eq!(event.msg.text, "late");
    adapter.settled("11", true).await;
    wait_for_offset(&state, 12).await;

    adapter.shutdown().await;
    let after = tokio::time::timeout(Duration::from_secs(2), adapter.next_event())
        .await
        .expect("next_event returns after shutdown");
    assert!(after.is_none(), "closed adapter yields None");
}
