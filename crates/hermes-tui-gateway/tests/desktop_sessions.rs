//! Durable desktop session binding, row identity, title persistence,
//! and served-profile isolation tests (D06b).

use axum::http::{HeaderValue, Request};
use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::{FakeClock, TicketIssuer, TicketVerifier};
use hermes_tui_gateway::dispatch::{dispatch_value, dispatch_value_from};
use hermes_tui_gateway::server::{
    DESKTOP_ATTACH_SCOPE, DESKTOP_BRIDGE_HEADER, DESKTOP_OPERATOR_SUBJECT,
    DESKTOP_TICKET_MAX_AGE_SECS, serve_with_bridge,
};
use hermes_tui_gateway::state::{
    AppState, ClosureResponder, CreateSessionMeta, PeerId, PeerKind, Responder, StoredSessionMeta,
    StoredSessionRecord,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const TEST_KEY: [u8; 32] = [0x6b; 32];
const START_SECS: i64 = 1_700_000_000;
const FRAME_WAIT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct FakeStore {
    rows: HashMap<String, StoredSessionRecord>,
    create_calls: usize,
    fail_title: bool,
    title_observed_before_persist: Vec<Option<String>>,
}

struct BridgeFixture {
    issuer: TicketIssuer<Arc<FakeClock>>,
    verifier: Arc<TicketVerifier<Arc<FakeClock>>>,
    next_jti: Mutex<u64>,
}

impl BridgeFixture {
    fn new() -> Self {
        let clock = Arc::new(FakeClock::new(START_SECS));
        let issuer = TicketIssuer::new(TEST_KEY.to_vec(), Arc::clone(&clock)).expect("issuer");
        let verifier = Arc::new(TicketVerifier::new(TEST_KEY.to_vec(), clock).expect("verifier"));
        Self {
            issuer,
            verifier,
            next_jti: Mutex::new(0),
        }
    }

    fn issue_ticket(&self) -> HeaderValue {
        let mut seq = self.next_jti.lock().expect("jti lock");
        *seq += 1;
        let jti = format!("jti-session-{}", *seq);
        let token = self
            .issuer
            .issue(
                DESKTOP_OPERATOR_SUBJECT,
                &[DESKTOP_ATTACH_SCOPE],
                DESKTOP_TICKET_MAX_AGE_SECS,
                &jti,
            )
            .expect("issue ticket");
        HeaderValue::from_str(&token).expect("header value")
    }
}

fn call_peer(
    state: &AppState,
    peer: Option<PeerId>,
    id: u64,
    method: &str,
    params: Value,
) -> Value {
    let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    dispatch_value_from(state, peer, &req).expect("request with id gets a reply")
}

fn result_of(reply: &Value) -> &Value {
    reply
        .get("result")
        .unwrap_or_else(|| panic!("expected result, got {reply}"))
}

fn build_responder(
    store: Arc<Mutex<FakeStore>>,
    observe_live: Option<Arc<Mutex<Option<AppState>>>>,
) -> Arc<ClosureResponder> {
    let create_store = Arc::clone(&store);
    let list_store = Arc::clone(&store);
    let load_store = Arc::clone(&store);
    let title_store = Arc::clone(&store);
    Arc::new(
        ClosureResponder::new(|_sid, prompt| Ok(format!("ok: {prompt}")))
            .with_create_session(move |req: &CreateSessionMeta| {
                let mut guard = create_store.lock().expect("store lock");
                guard.create_calls += 1;
                let meta = StoredSessionMeta {
                    stored_session_id: req.session_id.clone(),
                    title: req.title.clone(),
                    cwd: req.cwd.clone(),
                    model: req.model.clone(),
                    source: req.source.clone(),
                    message_count: Some(0),
                    started_at: Some(100.0),
                    last_active_at: Some(100.0),
                };
                guard.rows.insert(
                    req.session_id.clone(),
                    StoredSessionRecord {
                        meta: meta.clone(),
                        messages: Vec::new(),
                    },
                );
                Ok(Some(meta))
            })
            .with_list_sessions(move || {
                let guard = list_store.lock().expect("store lock");
                let mut rows: Vec<StoredSessionMeta> =
                    guard.rows.values().map(|r| r.meta.clone()).collect();
                rows.sort_by(|a, b| a.stored_session_id.cmp(&b.stored_session_id));
                Ok(Some(rows))
            })
            .with_load_session(move |session_id| {
                let guard = load_store.lock().expect("store lock");
                guard.rows.get(session_id).cloned()
            })
            .with_set_session_title(move |session_id, title| {
                if let Some(holder) = &observe_live
                    && let Some(app_state) = holder.lock().expect("holder lock").as_ref()
                {
                    let live_title = app_state.get_session(session_id).and_then(|s| s.title);
                    title_store
                        .lock()
                        .expect("store lock")
                        .title_observed_before_persist
                        .push(live_title);
                }
                let mut guard = title_store.lock().expect("store lock");
                if guard.fail_title {
                    return Err("store write failed".to_owned());
                }
                let row = guard
                    .rows
                    .get_mut(session_id)
                    .ok_or_else(|| "session not found".to_owned())?;
                row.meta.title = Some(title.to_owned());
                Ok(Some(title.to_owned()))
            }),
    )
}

fn upgrade_request(addr: SocketAddr, ticket: &HeaderValue) -> Request<()> {
    Request::builder()
        .uri(format!("ws://{addr}/ws"))
        .header("host", addr.to_string())
        .header("upgrade", "websocket")
        .header("connection", "Upgrade")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
        .header("sec-websocket-version", "13")
        .header(DESKTOP_BRIDGE_HEADER, ticket.clone())
        .body(())
        .expect("websocket upgrade request")
}

async fn recv_json(stream: &mut Ws) -> Value {
    let next = tokio::time::timeout(FRAME_WAIT, stream.next())
        .await
        .expect("frame within timeout")
        .expect("stream item")
        .expect("websocket frame ok");
    match next {
        Message::Text(text) => serde_json::from_str::<Value>(&text).expect("server frame is json"),
        other => panic!("expected text frame, got {other:?}"),
    }
}

async fn ws_call_collecting_events(
    stream: &mut Ws,
    id: u64,
    method: &str,
    params: Value,
) -> (Value, Vec<Value>) {
    let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    stream
        .send(Message::Text(req.to_string().into()))
        .await
        .expect("send frame");
    let mut events = Vec::new();
    loop {
        let frame = recv_json(stream).await;
        if frame.get("id").and_then(Value::as_u64) == Some(id) {
            return (frame, events);
        }
        if frame.get("method").and_then(Value::as_str) == Some("event") {
            events.push(frame);
        } else {
            panic!("unexpected frame while waiting for reply {id}: {frame}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn desktop_history_has_durable_row_identity() {
    let store = Arc::new(Mutex::new(FakeStore::default()));
    let state_1 = AppState::new(build_responder(Arc::clone(&store), None)).with_profile("ops");
    let (desktop_peer, _rx) = state_1.register_peer_as(PeerKind::DesktopOperator);

    // Create with a spoofed source and an idempotency key: authenticated
    // desktop always persists server-owned source `"desktop"` and keeps
    // one durable ID across retries inside the 300s window.
    let created = call_peer(
        &state_1,
        Some(desktop_peer),
        1,
        "session.create",
        json!({
            "title": "Initial Title",
            "source": "cli",
            "idempotency_key": "idem-desktop-1",
            "profile": "ops",
        }),
    );
    let created_res = result_of(&created);
    assert_eq!(created_res["desktop_contract"], 8);
    assert_eq!(created_res["info"]["source"], "desktop");
    assert_eq!(created_res["info"]["profile_id"], "ops");
    let stored_id = created_res["stored_session_id"]
        .as_str()
        .expect("stored_session_id")
        .to_owned();
    assert_eq!(created_res["session_id"], stored_id.as_str());

    let retried = call_peer(
        &state_1,
        Some(desktop_peer),
        2,
        "session.create",
        json!({
            "title": "Different Title",
            "idempotency_key": "idem-desktop-1",
            "profile": "ops",
        }),
    );
    assert_eq!(result_of(&retried)["stored_session_id"], stored_id.as_str());
    assert_eq!(store.lock().expect("store lock").create_calls, 1);

    // Closing detaches runtime state while preserving durable history.
    let closed = call_peer(
        &state_1,
        Some(desktop_peer),
        3,
        "session.close",
        json!({"session_id": stored_id, "profile": "ops"}),
    );
    assert_eq!(result_of(&closed)["closed"], true);
    assert!(state_1.get_session(&stored_id).is_none());

    // Seed durable title and call/result rows with row_id 41 and 42.
    let calls = json!([{"id": "c1", "name": "echo", "arguments": {"x": 1}}]);
    {
        let mut guard = store.lock().expect("store lock");
        let row = guard.rows.get_mut(&stored_id).expect("persisted row");
        assert_eq!(row.meta.source.as_deref(), Some("desktop"));
        row.meta.title = Some("Seeded Title".to_owned());
        row.meta.message_count = Some(2);
        row.messages = vec![
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": calls,
                "row_id": 41,
                "timestamp": 101.5,
            }),
            json!({
                "role": "tool",
                "content": "ok",
                "tool_name": "echo",
                "tool_call_id": "c1",
                "row_id": 42,
                "timestamp": 102.5,
            }),
        ];
    }

    // Legacy peers may not spoof `source: "desktop"` on create.
    let (legacy_peer, _lrx) = state_1.register_peer_as(PeerKind::Legacy);
    let legacy_created = call_peer(
        &state_1,
        Some(legacy_peer),
        4,
        "session.create",
        json!({"source": "desktop", "profile": "ops"}),
    );
    assert!(result_of(&legacy_created)["info"]["source"].is_null());

    // Fresh gateway instance bound to the same durable store and profile.
    let live_holder: Arc<Mutex<Option<AppState>>> = Arc::new(Mutex::new(None));
    let state_2 = AppState::new(build_responder(
        Arc::clone(&store),
        Some(Arc::clone(&live_holder)),
    ))
    .with_profile("ops");
    *live_holder.lock().expect("holder lock") = Some(state_2.clone());

    let listed = call_peer(
        &state_2,
        None,
        10,
        "session.list",
        json!({"profile": "ops"}),
    );
    let listed_rows = result_of(&listed)["sessions"]
        .as_array()
        .expect("sessions array");
    let listed_row = listed_rows
        .iter()
        .find(|row| row["stored_session_id"] == stored_id.as_str())
        .expect("durable session appears in session.list");
    assert_eq!(listed_row["title"], "Seeded Title");
    assert_eq!(listed_row["source"], "desktop");
    assert_eq!(listed_row["message_count"], 2);

    // Mismatched stored_session_id refuses without materializing.
    let mismatch = call_peer(
        &state_2,
        None,
        11,
        "session.resume",
        json!({"session_id": stored_id, "stored_session_id": "wrong-id", "profile": "ops"}),
    );
    assert_eq!(mismatch["error"]["code"], 4009);
    assert!(state_2.get_session(&stored_id).is_none());

    // Deleted/unknown durable ID refuses without materializing.
    let deleted = call_peer(
        &state_2,
        None,
        12,
        "session.resume",
        json!({"session_id": "deleted-id", "profile": "ops"}),
    );
    assert_eq!(deleted["error"]["code"], 4001);
    assert!(state_2.get_session("deleted-id").is_none());

    // Resume over an authenticated streaming desktop websocket so we can
    // also assert live `session.title` delivery after persist.
    let bridge = BridgeFixture::new();
    let (addr, server) = serve_with_bridge(
        state_2.clone(),
        "127.0.0.1:0".parse().expect("loopback addr"),
        Some(Arc::clone(&bridge.verifier)),
    )
    .await
    .expect("serve loopback");
    let ticket = bridge.issue_ticket();
    let (mut ws, resp) = tokio_tungstenite::connect_async(upgrade_request(addr, &ticket))
        .await
        .expect("desktop upgrade");
    assert_eq!(resp.status().as_u16(), 101);
    let ready = recv_json(&mut ws).await;
    assert_eq!(ready["params"]["type"], "gateway.ready");

    let (resumed, _) = ws_call_collecting_events(
        &mut ws,
        13,
        "session.resume",
        json!({"session_id": stored_id, "stored_session_id": stored_id, "profile": "ops"}),
    )
    .await;
    let resumed_res = result_of(&resumed);
    assert_eq!(resumed_res["session_id"], stored_id.as_str());
    assert_eq!(resumed_res["stored_session_id"], stored_id.as_str());
    assert_eq!(resumed_res["message_count"], 2);
    assert_eq!(resumed_res["info"]["title"], "Seeded Title");
    assert_eq!(resumed_res["info"]["profile_id"], "ops");
    assert_eq!(resumed_res["info"]["source"], "desktop");
    assert_eq!(resumed_res["open_requests"], json!([]));
    assert_eq!(resumed_res["messages"][0]["row_id"], 41);
    assert_eq!(resumed_res["messages"][0]["timestamp"], 101.5);
    assert_eq!(resumed_res["messages"][0]["tool_calls"], calls);
    assert_eq!(resumed_res["messages"][1]["row_id"], 42);
    assert_eq!(resumed_res["messages"][1]["timestamp"], 102.5);
    assert_eq!(resumed_res["messages"][1]["tool_call_id"], "c1");
    assert_eq!(resumed_res["messages"][1]["content"], "ok");

    let (history, _) = ws_call_collecting_events(
        &mut ws,
        14,
        "session.history",
        json!({"session_id": stored_id, "profile": "ops"}),
    )
    .await;
    let history_res = result_of(&history);
    assert_eq!(history_res["count"], 2);
    assert_eq!(history_res["message_count"], 2);
    assert_eq!(history_res["stored_session_id"], stored_id.as_str());
    assert_eq!(history_res["messages"][0]["row_id"], 41);
    assert_eq!(history_res["messages"][1]["row_id"], 42);

    // Blank titles fail with 4021 / "title required" and change nothing.
    for (idx, bad_title) in [json!(""), json!("   \t\n  "), Value::Null]
        .into_iter()
        .enumerate()
    {
        let (reply, events) = ws_call_collecting_events(
            &mut ws,
            20 + idx as u64,
            "session.title",
            json!({"session_id": stored_id, "title": bad_title, "profile": "ops"}),
        )
        .await;
        assert!(events.is_empty(), "blank title must emit no event");
        assert_eq!(reply["error"]["code"], 4021);
        assert_eq!(reply["error"]["message"], "title required");
    }
    assert_eq!(
        store
            .lock()
            .expect("store lock")
            .rows
            .get(&stored_id)
            .expect("row")
            .meta
            .title
            .as_deref(),
        Some("Seeded Title")
    );

    // Store failure leaves live info untouched and emits no event.
    store.lock().expect("store lock").fail_title = true;
    let (failed, fail_events) = ws_call_collecting_events(
        &mut ws,
        25,
        "session.title",
        json!({"session_id": stored_id, "title": "Should Not Apply", "profile": "ops"}),
    )
    .await;
    assert_eq!(failed["error"]["code"], -32603);
    assert!(fail_events.is_empty());
    assert_eq!(
        state_2
            .get_session(&stored_id)
            .expect("live")
            .title
            .as_deref(),
        Some("Seeded Title")
    );
    store.lock().expect("store lock").fail_title = false;

    // Non-blank title persists FIRST, updates live info SECOND, then emits
    // `session.title` with the saved title.
    let (renamed, mut events) = ws_call_collecting_events(
        &mut ws,
        30,
        "session.title",
        json!({"session_id": stored_id, "title": "  Renamed Title  ", "profile": "ops"}),
    )
    .await;
    let renamed_res = result_of(&renamed);
    assert_eq!(renamed_res["ok"], true);
    assert_eq!(renamed_res["title"], "Renamed Title");
    assert_eq!(renamed_res["info"]["title"], "Renamed Title");
    assert_eq!(
        store
            .lock()
            .expect("store lock")
            .title_observed_before_persist
            .last()
            .cloned()
            .flatten()
            .as_deref(),
        Some("Seeded Title"),
        "store write must run before live session.title is updated"
    );
    assert_eq!(
        store
            .lock()
            .expect("store lock")
            .rows
            .get(&stored_id)
            .expect("row")
            .meta
            .title
            .as_deref(),
        Some("Renamed Title")
    );
    let title_event = if let Some(ev) = events.pop() {
        ev
    } else {
        recv_json(&mut ws).await
    };
    assert_eq!(title_event["method"], "event");
    assert_eq!(title_event["params"]["type"], "session.title");
    assert_eq!(title_event["params"]["session_id"], stored_id.as_str());
    assert_eq!(title_event["params"]["payload"]["title"], "Renamed Title");

    let (replay, _) = ws_call_collecting_events(
        &mut ws,
        31,
        "session.events.since",
        json!({"session_id": stored_id, "last_seen": 0, "profile": "ops"}),
    )
    .await;
    let replayed = result_of(&replay)["events"].as_array().expect("events");
    assert_eq!(replayed.len(), 1);
    assert_eq!(replayed[0], title_event["params"]);

    let _ = ws.send(Message::Close(None)).await;
    server.abort();
}

#[derive(Default)]
struct CountingResponder {
    respond_calls: AtomicUsize,
    cancel_calls: AtomicUsize,
    history_calls: AtomicUsize,
    create_calls: AtomicUsize,
    list_calls: AtomicUsize,
    load_calls: AtomicUsize,
    title_calls: AtomicUsize,
}

impl CountingResponder {
    fn total_calls(&self) -> usize {
        self.respond_calls.load(Ordering::Acquire)
            + self.cancel_calls.load(Ordering::Acquire)
            + self.history_calls.load(Ordering::Acquire)
            + self.create_calls.load(Ordering::Acquire)
            + self.list_calls.load(Ordering::Acquire)
            + self.load_calls.load(Ordering::Acquire)
            + self.title_calls.load(Ordering::Acquire)
    }
}

impl Responder for CountingResponder {
    fn respond(&self, _session_id: &str, prompt: &str) -> Result<String, String> {
        self.respond_calls.fetch_add(1, Ordering::AcqRel);
        Ok(format!("ok: {prompt}"))
    }
    fn cancel(&self, _session_id: &str) {
        self.cancel_calls.fetch_add(1, Ordering::AcqRel);
    }
    fn load_history(&self, _session_id: &str) -> Option<Vec<Value>> {
        self.history_calls.fetch_add(1, Ordering::AcqRel);
        None
    }
    fn create_session(&self, req: &CreateSessionMeta) -> Result<Option<StoredSessionMeta>, String> {
        self.create_calls.fetch_add(1, Ordering::AcqRel);
        Ok(Some(StoredSessionMeta {
            stored_session_id: req.session_id.clone(),
            source: req.source.clone(),
            title: req.title.clone(),
            ..StoredSessionMeta::default()
        }))
    }
    fn list_sessions(&self) -> Result<Option<Vec<StoredSessionMeta>>, String> {
        self.list_calls.fetch_add(1, Ordering::AcqRel);
        Ok(Some(Vec::new()))
    }
    fn load_session(&self, _session_id: &str) -> Option<StoredSessionRecord> {
        self.load_calls.fetch_add(1, Ordering::AcqRel);
        None
    }
    fn set_session_title(&self, _session_id: &str, title: &str) -> Result<Option<String>, String> {
        self.title_calls.fetch_add(1, Ordering::AcqRel);
        Ok(Some(title.to_owned()))
    }
}

#[test]
fn desktop_cannot_select_other_profile() {
    let responder = Arc::new(CountingResponder::default());
    let state = AppState::new(Arc::clone(&responder) as Arc<dyn Responder>).with_profile("ops");

    for bad_profile in ["other", "default", "ops "] {
        let requests = [
            ("client.hello", json!({"profile": bad_profile})),
            ("runtime.describe", json!({"profile": bad_profile})),
            ("session.create", json!({"profile": bad_profile})),
            ("session.list", json!({"profile": bad_profile})),
            (
                "session.resume",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            (
                "session.close",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            (
                "session.status",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            (
                "session.history",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            (
                "session.info",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            (
                "session.title",
                json!({"session_id": "s1", "title": "hi", "profile": bad_profile}),
            ),
            (
                "session.events.since",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            ("session.events.stats", json!({"profile": bad_profile})),
            (
                "prompt.submit",
                json!({"session_id": "s1", "text": "hi", "profile": bad_profile}),
            ),
            (
                "prompt.cancel",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
            (
                "session.interrupt",
                json!({"session_id": "s1", "profile": bad_profile}),
            ),
        ];
        for (idx, (method, params)) in requests.into_iter().enumerate() {
            let reply = dispatch_value(
                &state,
                &json!({"jsonrpc": "2.0", "id": idx + 1, "method": method, "params": params}),
            )
            .expect("reply");
            assert_eq!(
                reply["error"]["code"], -32602,
                "{method} with profile={bad_profile:?}: {reply}"
            );
            assert_eq!(
                reply["error"]["message"], "profile is not served by this connection",
                "{method} with profile={bad_profile:?}: {reply}"
            );
        }
    }
    assert_eq!(
        responder.total_calls(),
        0,
        "profile mismatch must be refused before any responder/store call"
    );

    // Unconfigured gateway must never silently fall back to "default".
    let unconfigured_responder = Arc::new(CountingResponder::default());
    let unconfigured =
        AppState::new(Arc::clone(&unconfigured_responder) as Arc<dyn Responder>);
    let refused = dispatch_value(
        &unconfigured,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session.list",
            "params": {"profile": "default"},
        }),
    )
    .expect("reply");
    assert_eq!(refused["error"]["code"], -32602);
    assert_eq!(
        refused["error"]["message"],
        "profile is not served by this connection"
    );
    assert_eq!(unconfigured_responder.total_calls(), 0);

    // Absent profile and exact served profile both succeed.
    let ok_absent = call_peer(&state, None, 100, "session.list", json!({}));
    assert_eq!(result_of(&ok_absent)["count"], 0);
    let ok_exact = call_peer(&state, None, 101, "session.list", json!({"profile": "ops"}));
    assert_eq!(result_of(&ok_exact)["count"], 0);
    assert_eq!(responder.list_calls.load(Ordering::Acquire), 2);
}
