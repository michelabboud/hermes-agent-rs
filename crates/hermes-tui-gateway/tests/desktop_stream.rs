//! Live desktop streaming, control responsiveness, and ownership tests (D06a).

use axum::http::{HeaderValue, Request};
use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::{FakeClock, TicketIssuer, TicketVerifier};
use hermes_tui_gateway::server::{
    DESKTOP_ATTACH_SCOPE, DESKTOP_BRIDGE_HEADER, DESKTOP_OPERATOR_SUBJECT,
    DESKTOP_TICKET_MAX_AGE_SECS, serve_with_bridge,
};
use hermes_tui_gateway::state::{AppState, DesktopTurnIo, Responder};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const TEST_KEY: [u8; 32] = [0x5a; 32];
const START_SECS: i64 = 1_700_000_000;
const FRAME_WAIT: Duration = Duration::from_secs(10);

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
        let jti = format!("jti-stream-{}", *seq);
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

fn upgrade_request(addr: SocketAddr, ticket: Option<&HeaderValue>) -> Request<()> {
    let mut req = Request::builder()
        .uri(format!("ws://{addr}/ws"))
        .header("host", addr.to_string())
        .header("upgrade", "websocket")
        .header("connection", "Upgrade")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
        .header("sec-websocket-version", "13")
        .body(())
        .expect("websocket upgrade request");
    if let Some(ticket) = ticket {
        req.headers_mut()
            .insert(DESKTOP_BRIDGE_HEADER, ticket.clone());
    }
    req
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

async fn send_json(stream: &mut Ws, frame: Value) {
    stream
        .send(Message::Text(frame.to_string().into()))
        .await
        .expect("send frame");
}

async fn connect_desktop(addr: SocketAddr, bridge: &BridgeFixture) -> (Ws, Value) {
    let ticket = bridge.issue_ticket();
    let (mut stream, resp) = tokio_tungstenite::connect_async(upgrade_request(addr, Some(&ticket)))
        .await
        .expect("desktop upgrade must succeed");
    assert_eq!(resp.status().as_u16(), 101);
    let ready = recv_json(&mut stream).await;
    (stream, ready)
}

async fn connect_legacy(addr: SocketAddr) -> (Ws, Value) {
    let (mut stream, resp) = tokio_tungstenite::connect_async(upgrade_request(addr, None))
        .await
        .expect("legacy upgrade must succeed");
    assert_eq!(resp.status().as_u16(), 101);
    let ready = recv_json(&mut stream).await;
    (stream, ready)
}

async fn call_collecting_events(
    stream: &mut Ws,
    id: u64,
    method: &str,
    params: Value,
) -> (Value, Vec<Value>) {
    send_json(
        stream,
        json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
    )
    .await;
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

async fn call(stream: &mut Ws, id: u64, method: &str, params: Value) -> Value {
    let (reply, events) = call_collecting_events(stream, id, method, params).await;
    assert!(
        events.is_empty(),
        "unexpected events while waiting for {method} reply {id}: {events:?}"
    );
    reply
}

async fn wait_for_unowned(state: &AppState, session_id: &str) {
    tokio::time::timeout(FRAME_WAIT, async {
        while state.session_owner(session_id).is_some() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("session ownership cleared after disconnect");
}

async fn assert_silent(stream: &mut Ws) {
    let outcome = tokio::time::timeout(Duration::from_millis(250), stream.next()).await;
    assert!(outcome.is_err(), "unexpected frame on socket: {outcome:?}");
}

struct FragmentResponder;

impl Responder for FragmentResponder {
    fn respond(&self, _session_id: &str, prompt: &str) -> Result<String, String> {
        Ok(format!("plain: {prompt}"))
    }

    fn supports_desktop(&self) -> bool {
        true
    }

    fn respond_desktop(
        &self,
        io: DesktopTurnIo,
        _session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        if prompt == "stream" {
            assert!(io.emit("message.delta", json!({"text": "hel"})));
            assert!(io.emit("message.delta", json!({"text": "lo"})));
            return Ok("hello".to_owned());
        }
        Ok(format!("whole: {prompt}"))
    }
}

struct Gate {
    open: Mutex<bool>,
    cvar: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn wait(&self) {
        let guard = self.open.lock().expect("gate lock");
        let (guard, timeout) = self
            .cvar
            .wait_timeout_while(guard, FRAME_WAIT, |open| !*open)
            .expect("gate wait");
        assert!(!timeout.timed_out(), "responder gate timed out");
        drop(guard);
    }

    fn open(&self) {
        let mut guard = self.open.lock().expect("gate lock");
        *guard = true;
        self.cvar.notify_all();
    }
}

struct GatedResponder {
    started: tokio::sync::Notify,
    finished: tokio::sync::Notify,
    gate: Arc<Gate>,
    cancelled: AtomicBool,
    late_emit_accepted: AtomicBool,
}

impl GatedResponder {
    fn new() -> Self {
        Self {
            started: tokio::sync::Notify::new(),
            finished: tokio::sync::Notify::new(),
            gate: Arc::new(Gate::new()),
            cancelled: AtomicBool::new(false),
            late_emit_accepted: AtomicBool::new(false),
        }
    }
}

impl Responder for GatedResponder {
    fn respond(&self, _session_id: &str, prompt: &str) -> Result<String, String> {
        self.started.notify_waiters();
        self.gate.wait();
        self.finished.notify_waiters();
        Ok(format!("legacy: {prompt}"))
    }

    fn cancel(&self, _session_id: &str) {
        self.cancelled.store(true, Ordering::Release);
    }

    fn supports_desktop(&self) -> bool {
        true
    }

    fn respond_desktop(
        &self,
        io: DesktopTurnIo,
        _session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        self.started.notify_waiters();
        self.gate.wait();
        if prompt == "cancel-me" {
            let accepted = io.emit("message.delta", json!({"text": "late"}));
            self.late_emit_accepted.store(accepted, Ordering::Release);
            self.finished.notify_waiters();
            return Ok("late reply".to_owned());
        }
        assert!(io.emit("message.delta", json!({"text": "secret chunk"})));
        self.finished.notify_waiters();
        Ok("secret final".to_owned())
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn desktop_gets_live_completion_and_replay_has_same_seq() {
    let bridge = BridgeFixture::new();
    let state = AppState::new(Arc::new(FragmentResponder));
    let (addr, server) = serve_with_bridge(
        state.clone(),
        "127.0.0.1:0".parse().expect("loopback addr"),
        Some(Arc::clone(&bridge.verifier)),
    )
    .await
    .expect("serve loopback with bridge");

    // Legacy ready payload remains unchanged.
    let (mut legacy, legacy_ready) = connect_legacy(addr).await;
    assert_eq!(legacy_ready["params"]["type"], "gateway.ready");
    assert!(legacy_ready["params"]["replay_epoch"].is_string());
    assert_eq!(legacy_ready["params"]["change_events"], true);
    assert!(legacy_ready["params"].get("payload").is_none());
    let _ = legacy.send(Message::Close(None)).await;

    // Authenticated desktop ready payload puts fields under params.payload.
    let (mut desktop, ready) = connect_desktop(addr, &bridge).await;
    assert_eq!(ready["params"]["type"], "gateway.ready");
    let epoch = ready["params"]["payload"]["replay_epoch"]
        .as_str()
        .expect("desktop replay epoch")
        .to_owned();
    assert_eq!(ready["params"]["payload"]["heartbeat"], true);
    assert_eq!(ready["params"]["payload"]["change_events"], false);
    assert_eq!(ready["params"]["payload"]["resumed_handshake"], false);

    // Ping contracts stay intact.
    let gw_ping = call(&mut desktop, 1, "gateway.ping", json!({})).await;
    assert_eq!(gw_ping["result"], json!({"ok": true}));
    let ping = call(&mut desktop, 2, "ping", json!({})).await;
    assert_eq!(ping["result"], json!({"pong": true}));

    // Unimplemented capabilities stay explicitly false.
    let gw_caps = call(&mut desktop, 3, "gateway.capabilities", json!({})).await;
    assert_eq!(gw_caps["result"]["change_events"], false);
    assert_eq!(gw_caps["result"]["resumed_handshake"], false);
    assert_eq!(gw_caps["result"]["session_authority"], false);
    let client_caps = call(
        &mut desktop,
        4,
        "client.capabilities",
        json!({"server_requests": true}),
    )
    .await;
    assert_eq!(client_caps["result"]["change_events"], false);
    assert_eq!(client_caps["result"]["resumed_handshake"], false);
    assert_eq!(client_caps["result"]["session_authority"], false);

    let created = call(&mut desktop, 5, "session.create", json!({"title": "desk"})).await;
    let session_id = created["result"]["session_id"]
        .as_str()
        .expect("session_id")
        .to_owned();

    // Turn 1: real fragments emitted via DesktopTurnIo must not duplicate final text.
    let submit = call(
        &mut desktop,
        6,
        "prompt.submit",
        json!({"session_id": session_id, "text": "stream"}),
    )
    .await;
    assert_eq!(submit["result"]["status"], "streaming");
    assert_eq!(submit["result"]["session_id"], session_id.as_str());
    assert!(
        submit["result"].get("assistant_text").is_none(),
        "async admission must not wait for or return assistant_text"
    );
    let adm_1 = submit["result"]["admission_id"]
        .as_str()
        .expect("admission_id")
        .to_owned();

    let mut live_params = Vec::new();
    for _ in 0..4 {
        let frame = recv_json(&mut desktop).await;
        assert_eq!(frame["method"], "event");
        live_params.push(frame["params"].clone());
    }
    assert_eq!(live_params[0]["type"], "message.start");
    assert_eq!(live_params[1]["type"], "message.delta");
    assert_eq!(live_params[1]["payload"]["text"], "hel");
    assert_eq!(live_params[2]["type"], "message.delta");
    assert_eq!(live_params[2]["payload"]["text"], "lo");
    assert_eq!(live_params[3]["type"], "message.complete");
    assert_eq!(live_params[3]["payload"]["text"], "hello");
    assert_eq!(live_params[3]["payload"]["status"], "ok");
    for (idx, ev) in live_params.iter().enumerate() {
        assert_eq!(ev["session_id"], session_id.as_str());
        assert_eq!(ev["seq"], (idx + 1) as u64);
        assert_eq!(ev["payload"]["admission_id"], adm_1.as_str());
    }

    // Turn 2: no fragments emitted -> single whole-text delta carrying admission_id.
    let submit_2 = call(
        &mut desktop,
        7,
        "prompt.submit",
        json!({"session_id": session_id, "text": "quiet"}),
    )
    .await;
    let adm_2 = submit_2["result"]["admission_id"]
        .as_str()
        .expect("admission_id 2")
        .to_owned();
    for _ in 0..3 {
        let frame = recv_json(&mut desktop).await;
        assert_eq!(frame["method"], "event");
        live_params.push(frame["params"].clone());
    }
    assert_eq!(live_params[4]["type"], "message.start");
    assert_eq!(live_params[5]["type"], "message.delta");
    assert_eq!(live_params[5]["payload"]["text"], "whole: quiet");
    assert_eq!(live_params[6]["type"], "message.complete");
    assert_eq!(live_params[6]["payload"]["text"], "whole: quiet");
    assert_eq!(live_params[6]["payload"]["status"], "ok");
    for (idx, ev) in live_params[4..].iter().enumerate() {
        assert_eq!(ev["session_id"], session_id.as_str());
        assert_eq!(ev["seq"], (idx + 5) as u64);
        assert_eq!(ev["payload"]["admission_id"], adm_2.as_str());
    }

    let replay = call(
        &mut desktop,
        8,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    assert_eq!(replay["result"]["replay_epoch"], epoch.as_str());
    let replayed = replay["result"]["events"]
        .as_array()
        .expect("replay events array");
    assert_eq!(replayed.len(), live_params.len());
    assert_eq!(replayed, &live_params);

    // Reconnect as a new authenticated desktop socket after clean disconnect.
    let _ = desktop.send(Message::Close(None)).await;
    drop(desktop);
    wait_for_unowned(&state, &session_id).await;
    let (mut reconnected, _) = connect_desktop(addr, &bridge).await;
    let resumed = call(
        &mut reconnected,
        1,
        "session.resume",
        json!({"session_id": session_id}),
    )
    .await;
    assert_eq!(resumed["result"]["session_id"], session_id.as_str());
    let after_reconnect = call(
        &mut reconnected,
        2,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    assert_eq!(
        after_reconnect["result"]["events"]
            .as_array()
            .expect("reconnected replay"),
        &live_params
    );

    let _ = reconnected.send(Message::Close(None)).await;
    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn gateway_ping_survives_blocked_turn() {
    let responder = Arc::new(GatedResponder::new());
    let bridge = BridgeFixture::new();
    let (addr, server) = serve_with_bridge(
        AppState::new(responder.clone()),
        "127.0.0.1:0".parse().expect("loopback addr"),
        Some(Arc::clone(&bridge.verifier)),
    )
    .await
    .expect("serve loopback with bridge");

    let (mut desktop, _) = connect_desktop(addr, &bridge).await;
    let created = call(&mut desktop, 1, "session.create", json!({"title": "gated"})).await;
    let session_id = created["result"]["session_id"]
        .as_str()
        .expect("session_id")
        .to_owned();

    // Register wait before submitting so we cannot miss the notify.
    let started = responder.started.notified();
    let submit = call(
        &mut desktop,
        2,
        "prompt.submit",
        json!({"session_id": session_id, "text": "cancel-me"}),
    )
    .await;
    assert_eq!(submit["result"]["status"], "streaming");
    assert!(submit["result"].get("assistant_text").is_none());
    let admission_id = submit["result"]["admission_id"]
        .as_str()
        .expect("admission_id")
        .to_owned();

    let start_event = recv_json(&mut desktop).await;
    assert_eq!(start_event["params"]["type"], "message.start");
    assert_eq!(start_event["params"]["session_id"], session_id.as_str());
    assert_eq!(start_event["params"]["seq"], 1);
    assert_eq!(
        start_event["params"]["payload"]["admission_id"],
        admission_id.as_str()
    );

    tokio::time::timeout(FRAME_WAIT, started)
        .await
        .expect("worker entered blocked responder");

    // Control frames dispatch immediately while the responder is blocked.
    let gw_ping = call(&mut desktop, 3, "gateway.ping", json!({})).await;
    assert_eq!(gw_ping["result"], json!({"ok": true}));
    let ping = call(&mut desktop, 4, "ping", json!({})).await;
    assert_eq!(ping["result"], json!({"pong": true}));

    // Busy session refuses a second concurrent admission with 4009.
    let busy = call(
        &mut desktop,
        5,
        "prompt.submit",
        json!({"session_id": session_id, "text": "second"}),
    )
    .await;
    assert_eq!(busy["error"]["code"], 4009);

    // Cancel invalidates admission, reaches responder.cancel, and emits status.update.
    let finished = responder.finished.notified();
    let (cancel, cancel_events) = call_collecting_events(
        &mut desktop,
        6,
        "prompt.cancel",
        json!({"session_id": session_id, "admission_id": admission_id}),
    )
    .await;
    assert_eq!(cancel["result"]["ok"], true);
    assert_eq!(cancel["result"]["status"], "cancelled");
    assert_eq!(cancel["result"]["admission_id"], admission_id.as_str());
    assert!(
        responder.cancelled.load(Ordering::Acquire),
        "responder.cancel must be called"
    );
    let status_event = if let Some(ev) = cancel_events.into_iter().next() {
        ev
    } else {
        recv_json(&mut desktop).await
    };
    assert_eq!(status_event["params"]["type"], "status.update");
    assert_eq!(status_event["params"]["payload"]["status"], "cancelled");
    assert_eq!(
        status_event["params"]["payload"]["admission_id"],
        admission_id.as_str()
    );

    // Release the blocked worker and verify its late delta and completion are suppressed.
    responder.gate.open();
    tokio::time::timeout(FRAME_WAIT, finished)
        .await
        .expect("cancelled worker finished");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !responder.late_emit_accepted.load(Ordering::Acquire),
        "late emit after cancel must be rejected"
    );
    assert_silent(&mut desktop).await;

    let replay = call(
        &mut desktop,
        7,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    let types: Vec<&str> = replay["result"]["events"]
        .as_array()
        .expect("replay events")
        .iter()
        .map(|ev| ev["type"].as_str().expect("event type"))
        .collect();
    assert_eq!(types, vec!["message.start", "status.update"]);
    let history = call(
        &mut desktop,
        8,
        "session.history",
        json!({"session_id": session_id}),
    )
    .await;
    assert_eq!(history["result"]["message_count"], 1);

    let _ = desktop.send(Message::Close(None)).await;
    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn second_owner_cannot_subscribe_or_cancel() {
    let responder = Arc::new(GatedResponder::new());
    let bridge = BridgeFixture::new();
    let state = AppState::new(responder.clone());
    let (addr, server) = serve_with_bridge(
        state.clone(),
        "127.0.0.1:0".parse().expect("loopback addr"),
        Some(Arc::clone(&bridge.verifier)),
    )
    .await
    .expect("serve loopback with bridge");

    let (mut owner, _) = connect_desktop(addr, &bridge).await;
    let (mut intruder, _) = connect_desktop(addr, &bridge).await;
    let (mut legacy, _) = connect_legacy(addr).await;

    let created = call(
        &mut owner,
        1,
        "session.create",
        json!({"title": "owned", "idempotency_key": "shared-key"}),
    )
    .await;
    let session_id = created["result"]["session_id"]
        .as_str()
        .expect("session_id")
        .to_owned();

    let started = responder.started.notified();
    let submit = call(
        &mut owner,
        2,
        "prompt.submit",
        json!({"session_id": session_id, "text": "private"}),
    )
    .await;
    let admission_id = submit["result"]["admission_id"]
        .as_str()
        .expect("admission_id")
        .to_owned();
    let start_event = recv_json(&mut owner).await;
    assert_eq!(start_event["params"]["type"], "message.start");
    tokio::time::timeout(FRAME_WAIT, started)
        .await
        .expect("owner turn entered responder");

    // Second authenticated desktop peer is refused with 4009 across all session/turn verbs.
    for (idx, (method, params)) in [
        ("session.create", json!({"idempotency_key": "shared-key"})),
        ("session.resume", json!({"session_id": session_id})),
        (
            "session.events.since",
            json!({"session_id": session_id, "last_seen": 0}),
        ),
        (
            "prompt.submit",
            json!({"session_id": session_id, "text": "hijack"}),
        ),
        (
            "prompt.cancel",
            json!({"session_id": session_id, "admission_id": admission_id}),
        ),
        ("session.interrupt", json!({"session_id": session_id})),
        ("session.close", json!({"session_id": session_id})),
    ]
    .into_iter()
    .enumerate()
    {
        let reply = call(&mut intruder, (idx + 1) as u64, method, params).await;
        assert_eq!(
            reply["error"]["code"], 4009,
            "second desktop peer must receive 4009 for {method}: {reply}"
        );
    }

    // Legacy peer cannot attach to desktop-owned work either.
    for (idx, (method, params)) in [
        ("session.resume", json!({"session_id": session_id})),
        (
            "session.events.since",
            json!({"session_id": session_id, "last_seen": 0}),
        ),
        (
            "prompt.submit",
            json!({"session_id": session_id, "text": "legacy-hijack"}),
        ),
        ("prompt.cancel", json!({"session_id": session_id})),
    ]
    .into_iter()
    .enumerate()
    {
        let reply = call(&mut legacy, (idx + 1) as u64, method, params).await;
        assert_eq!(
            reply["error"]["code"], 4009,
            "legacy peer must receive 4009 for {method}: {reply}"
        );
    }

    // Release gate: only owner receives live turn events.
    responder.gate.open();
    let delta = recv_json(&mut owner).await;
    assert_eq!(delta["params"]["type"], "message.delta");
    assert_eq!(delta["params"]["payload"]["text"], "secret chunk");
    assert_eq!(
        delta["params"]["payload"]["admission_id"],
        admission_id.as_str()
    );
    let complete = recv_json(&mut owner).await;
    assert_eq!(complete["params"]["type"], "message.complete");
    assert_eq!(complete["params"]["payload"]["text"], "secret final");
    assert_eq!(complete["params"]["payload"]["status"], "ok");
    assert!(!responder.cancelled.load(Ordering::Acquire));

    assert_silent(&mut intruder).await;
    assert_silent(&mut legacy).await;

    // Even after owner disconnects, legacy still cannot attach to the desktop session.
    let _ = owner.send(Message::Close(None)).await;
    drop(owner);
    wait_for_unowned(&state, &session_id).await;
    let legacy_after = call(
        &mut legacy,
        20,
        "session.resume",
        json!({"session_id": session_id}),
    )
    .await;
    assert_eq!(legacy_after["error"]["code"], 4009);
    let legacy_replay = call(
        &mut legacy,
        21,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    assert_eq!(legacy_replay["error"]["code"], 4009);

    // A fresh authenticated desktop peer can resume and replay with matching seqs.
    let (mut reclaimed, _) = connect_desktop(addr, &bridge).await;
    let resumed = call(
        &mut reclaimed,
        1,
        "session.resume",
        json!({"session_id": session_id}),
    )
    .await;
    assert_eq!(resumed["result"]["session_id"], session_id.as_str());
    let replay = call(
        &mut reclaimed,
        2,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    assert_eq!(
        replay["result"]["events"],
        json!([start_event["params"], delta["params"], complete["params"],])
    );

    let _ = intruder.send(Message::Close(None)).await;
    let _ = legacy.send(Message::Close(None)).await;
    let _ = reclaimed.send(Message::Close(None)).await;
    server.abort();
}
