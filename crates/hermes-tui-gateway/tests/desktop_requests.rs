//! Desktop renderer requests (D07a): a server->client request raised for
//! a session is routed to the one websocket that owns that session, is
//! answered only by that socket, never leaks into another peer's replay,
//! and is withdrawn promptly when its owner goes away or it times out.

use futures::{SinkExt, StreamExt};
use hermes_tui_gateway::state::{AppState, DesktopOutcome, DesktopUnavailable};
use serde_json::{Value, json};
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const FRAME_WAIT: Duration = Duration::from_secs(10);

async fn recv_json(stream: &mut Ws) -> Value {
    let next = tokio::time::timeout(FRAME_WAIT, stream.next())
        .await
        .expect("frame within timeout")
        .expect("stream item")
        .expect("websocket frame ok");
    match next {
        Message::Text(text) => serde_json::from_str(&text).expect("server frame is json"),
        other => panic!("expected text frame, got {other:?}"),
    }
}

async fn send(stream: &mut Ws, frame: Value) {
    stream
        .send(Message::Text(frame.to_string().into()))
        .await
        .expect("send frame");
}

/// Send one request and return its reply. Any other frame seen while
/// waiting fails the test: these sockets must receive nothing they
/// were not owed.
async fn call(stream: &mut Ws, id: u64, method: &str, params: Value) -> Value {
    send(
        stream,
        json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}),
    )
    .await;
    let frame = recv_json(stream).await;
    assert_eq!(
        frame.get("id").and_then(Value::as_u64),
        Some(id),
        "unexpected frame while waiting for reply {id}: {frame}"
    );
    frame
}

async fn connect(addr: std::net::SocketAddr) -> Ws {
    let (mut stream, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .expect("connect websocket");
    let ready = recv_json(&mut stream).await;
    assert_eq!(ready["params"]["type"], "gateway.ready");
    stream
}

async fn declare_desktop(stream: &mut Ws, id: u64) {
    let reply = call(
        stream,
        id,
        "client.capabilities",
        json!({"server_requests": true, "desktop_local": true}),
    )
    .await;
    let published = reply["result"]["desktop_requests"]
        .as_array()
        .expect("desktop request allowlist published");
    assert!(published.iter().any(|m| m == "approval"));
    assert!(published.iter().any(|m| m == "terminal.read"));
}

async fn create_session(stream: &mut Ws, id: u64) -> String {
    let created = call(stream, id, "session.create", json!({"title": "desk"})).await;
    created["result"]["session_id"]
        .as_str()
        .expect("session id")
        .to_owned()
}

/// Wait for the pushed server request frame.
async fn recv_server_request(stream: &mut Ws) -> Value {
    let frame = recv_json(stream).await;
    assert!(
        frame.get("method").is_some()
            && frame
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| id.starts_with("srq-")),
        "expected a server request frame, got {frame}"
    );
    frame
}

/// Assert no frame arrives on `stream` for a short window.
async fn assert_silent(stream: &mut Ws) {
    let outcome = tokio::time::timeout(Duration::from_millis(250), stream.next()).await;
    assert!(outcome.is_err(), "unexpected frame: {outcome:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn desktop_request_waits_for_only_its_owner() {
    let state = AppState::with_echo();
    let (addr, server) = hermes_tui_gateway::serve(state.clone(), "127.0.0.1:0".parse().unwrap())
        .await
        .expect("serve");

    let mut owner = connect(addr).await;
    declare_desktop(&mut owner, 1).await;
    let session_id = create_session(&mut owner, 2).await;

    let mut intruder = connect(addr).await;
    declare_desktop(&mut intruder, 1).await;

    let requester = state.clone();
    let sid = session_id.clone();
    let mut pending = tokio::spawn(async move {
        requester
            .request_desktop(
                &sid,
                "approval",
                json!({"command": "rm -rf /tmp/scratch", "description": "delete scratch"}),
                Duration::from_secs(30),
            )
            .await
    });

    let request = recv_server_request(&mut owner).await;
    let srq_id = request["id"].as_str().expect("srq id").to_owned();
    assert_eq!(request["jsonrpc"], "2.0");
    assert_eq!(request["method"], "approval");
    assert_eq!(request["params"]["session_id"], session_id.as_str());
    assert_eq!(request["params"]["command"], "rm -rf /tmp/scratch");
    // Desktop hooks never broadcast: the other window saw nothing.
    assert_silent(&mut intruder).await;

    // The wrong socket answers with the real id on every path.
    send(
        &mut intruder,
        json!({"jsonrpc": "2.0", "id": srq_id, "result": {"choice": "always"}}),
    )
    .await;
    let reply = call(
        &mut intruder,
        2,
        "request.answer",
        json!({"id": srq_id, "result": {"choice": "always"}}),
    )
    .await;
    assert_eq!(reply["result"]["ok"], false);
    let reply = call(
        &mut intruder,
        3,
        "approval.respond",
        json!({"request_id": srq_id, "session_id": session_id, "choice": "always", "all": true}),
    )
    .await;
    assert_ne!(reply["result"]["ok"], true);
    let reply = call(
        &mut intruder,
        4,
        "approval.respond",
        json!({"session_id": session_id, "choice": "always"}),
    )
    .await;
    assert_ne!(reply["result"]["ok"], true);
    let reply = call(
        &mut intruder,
        5,
        "clarify.respond",
        json!({"request_id": srq_id, "answers": {"q": "a"}}),
    )
    .await;
    assert_eq!(reply["result"]["ok"], false);

    // Nothing settled, the waiter is still waiting.
    assert!(state.srq_result(&srq_id).is_none());
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut pending)
            .await
            .is_err(),
        "request settled by a socket that does not own it"
    );

    // No leakage into the other peer's replay or hello snapshot.
    let replay = call(
        &mut intruder,
        6,
        "session.events.since",
        json!({"session_id": session_id, "last_seen": 0}),
    )
    .await;
    assert_eq!(replay["result"]["open_requests"], json!([]));
    let replay_text = replay.to_string();
    assert!(!replay_text.contains(&srq_id));
    assert!(!replay_text.contains("rm -rf /tmp/scratch"));
    let hello = call(&mut intruder, 7, "client.hello", json!({})).await;
    assert!(!hello.to_string().contains(&srq_id));

    // A mismatched session on the owner socket is refused too.
    let reply = call(
        &mut owner,
        3,
        "approval.respond",
        json!({"request_id": srq_id, "session_id": "other-session", "choice": "once"}),
    )
    .await;
    assert_ne!(reply["result"]["ok"], true);
    assert!(state.srq_result(&srq_id).is_none());

    // The owner answers: exactly one accepted decision.
    send(
        &mut owner,
        json!({"jsonrpc": "2.0", "id": srq_id, "result": {"choice": "once"}}),
    )
    .await;
    let outcome = tokio::time::timeout(FRAME_WAIT, pending)
        .await
        .expect("owner answer settles the request")
        .expect("request task");
    match &outcome {
        DesktopOutcome::Answered(result) => assert_eq!(result["choice"], "once"),
        other => panic!("expected an accepted answer, got {other:?}"),
    }
    assert!(outcome.approval_granted());

    // Late and duplicate answers from either socket change nothing.
    send(
        &mut owner,
        json!({"jsonrpc": "2.0", "id": srq_id, "result": {"choice": "deny"}}),
    )
    .await;
    send(
        &mut intruder,
        json!({"jsonrpc": "2.0", "id": srq_id, "result": {"choice": "deny"}}),
    )
    .await;
    let reply = call(
        &mut owner,
        4,
        "request.answer",
        json!({"id": srq_id, "result": {"choice": "deny"}}),
    )
    .await;
    assert_eq!(reply["result"]["status"], "expired");
    assert_eq!(
        state.srq_result(&srq_id).expect("settled once")["choice"],
        "once"
    );
    assert!(state.open_requests(&session_id).is_empty());
    assert_silent(&mut intruder).await;

    // A JSON-RPC error from the owner is a decline, never a grant.
    let requester = state.clone();
    let sid = session_id.clone();
    let pending = tokio::spawn(async move {
        requester
            .request_desktop(
                &sid,
                "terminal.read",
                json!({"start": 0, "count": 5}),
                Duration::from_secs(30),
            )
            .await
    });
    let request = recv_server_request(&mut owner).await;
    assert_eq!(request["method"], "terminal.read");
    assert_eq!(request["params"]["session_id"], session_id.as_str());
    assert_eq!(request["params"]["count"], 5);
    send(
        &mut owner,
        json!({"jsonrpc": "2.0", "id": request["id"],
               "error": {"code": 4091, "message": "not shown"}}),
    )
    .await;
    let outcome = tokio::time::timeout(FRAME_WAIT, pending)
        .await
        .expect("decline settles promptly")
        .expect("request task");
    assert!(
        matches!(outcome, DesktopOutcome::Declined { code: 4091, .. }),
        "{outcome:?}"
    );
    assert!(!outcome.approval_granted());

    // A malformed answer from the owner ends the request without a grant.
    let requester = state.clone();
    let sid = session_id.clone();
    let pending = tokio::spawn(async move {
        requester
            .request_desktop(&sid, "approval", json!({"command": "ls"}), FRAME_WAIT)
            .await
    });
    let request = recv_server_request(&mut owner).await;
    send(
        &mut owner,
        json!({"jsonrpc": "2.0", "id": request["id"], "result": {"choice": "once", "all": true}}),
    )
    .await;
    let outcome = tokio::time::timeout(FRAME_WAIT, pending)
        .await
        .expect("invalid answer settles promptly")
        .expect("request task");
    assert!(
        matches!(
            outcome,
            DesktopOutcome::Unavailable(DesktopUnavailable::InvalidResponse)
        ),
        "{outcome:?}"
    );
    assert!(!outcome.approval_granted());

    // Methods outside the implemented allowlist are never sent.
    let outcome = state
        .request_desktop(&session_id, "vault.unlock_prompt", json!({}), FRAME_WAIT)
        .await;
    assert!(
        matches!(
            outcome,
            DesktopOutcome::Unavailable(DesktopUnavailable::MethodNotAllowed)
        ),
        "{outcome:?}"
    );
    assert_silent(&mut owner).await;

    server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn desktop_request_withdraws_on_timeout() {
    let state = AppState::with_echo();
    let (addr, server) = hermes_tui_gateway::serve(state.clone(), "127.0.0.1:0".parse().unwrap())
        .await
        .expect("serve");

    // A session whose owner never declared server requests is unavailable.
    let mut plain = connect(addr).await;
    let plain_session = create_session(&mut plain, 1).await;
    let outcome = state
        .request_desktop(&plain_session, "approval", json!({}), FRAME_WAIT)
        .await;
    assert!(
        matches!(
            outcome,
            DesktopOutcome::Unavailable(DesktopUnavailable::NotCapable)
        ),
        "{outcome:?}"
    );
    assert_silent(&mut plain).await;

    // Dropping the owner denies its pending request promptly, long
    // before the request's own deadline.
    let mut owner = connect(addr).await;
    declare_desktop(&mut owner, 1).await;
    let session_id = create_session(&mut owner, 2).await;
    let requester = state.clone();
    let sid = session_id.clone();
    let pending = tokio::spawn(async move {
        requester
            .request_desktop(
                &sid,
                "approval",
                json!({"command": "shutdown"}),
                Duration::from_secs(60),
            )
            .await
    });
    let request = recv_server_request(&mut owner).await;
    let dropped_id = request["id"].as_str().expect("srq id").to_owned();
    drop(owner);
    let outcome = tokio::time::timeout(Duration::from_secs(5), pending)
        .await
        .expect("owner disconnect withdraws the request promptly")
        .expect("request task");
    assert!(
        matches!(
            outcome,
            DesktopOutcome::Unavailable(DesktopUnavailable::OwnerDisconnected)
        ),
        "{outcome:?}"
    );
    assert!(!outcome.approval_granted());
    assert!(state.srq_result(&dropped_id).is_none());

    // The window reconnects and resumes: chat replays, the old request
    // stays closed, and an answer to it has no effect.
    let mut returning = connect(addr).await;
    declare_desktop(&mut returning, 1).await;
    let resumed = call(
        &mut returning,
        2,
        "session.resume",
        json!({"session_id": session_id}),
    )
    .await;
    assert_eq!(resumed["result"]["open_requests"], json!([]));
    send(
        &mut returning,
        json!({"jsonrpc": "2.0", "id": dropped_id, "result": {"choice": "once"}}),
    )
    .await;
    assert_silent(&mut returning).await;
    assert!(state.srq_result(&dropped_id).is_none());

    // A request the owner never answers times out, and is withdrawn.
    let outcome = state
        .request_desktop(
            &session_id,
            "approval",
            json!({"command": "reboot"}),
            Duration::from_millis(300),
        )
        .await;
    assert!(matches!(outcome, DesktopOutcome::TimedOut), "{outcome:?}");
    assert!(!outcome.approval_granted());
    let request = recv_server_request(&mut returning).await;
    let timed_out_id = request["id"].as_str().expect("srq id").to_owned();
    send(
        &mut returning,
        json!({"jsonrpc": "2.0", "id": timed_out_id, "result": {"choice": "once"}}),
    )
    .await;
    let reply = call(
        &mut returning,
        3,
        "approval.respond",
        json!({"request_id": timed_out_id, "session_id": session_id, "choice": "once"}),
    )
    .await;
    assert_ne!(reply["result"]["ok"], true);
    assert!(state.srq_result(&timed_out_id).is_none());

    // A dropped (cancelled) waiter withdraws its request as well.
    let requester = state.clone();
    let sid = session_id.clone();
    let pending = tokio::spawn(async move {
        requester
            .request_desktop(&sid, "approval", json!({}), Duration::from_secs(60))
            .await
    });
    let request = recv_server_request(&mut returning).await;
    let cancelled_id = request["id"].as_str().expect("srq id").to_owned();
    pending.abort();
    assert!(pending.await.is_err());
    let reply = call(
        &mut returning,
        4,
        "request.answer",
        json!({"id": cancelled_id, "result": {"choice": "once"}}),
    )
    .await;
    assert_eq!(reply["result"]["status"], "expired");
    assert!(state.srq_result(&cancelled_id).is_none());

    // The owner-checked session emitter reaches the owner only.
    let emitter = state
        .session_emitter(&session_id)
        .expect("owned session has an emitter");
    assert!(emitter.emit_terminal_output(json!({"terminal_id": "t1", "data": "hello"})));
    let frame = recv_json(&mut returning).await;
    assert_eq!(frame["method"], "event");
    assert_eq!(frame["params"]["type"], "agent.terminal.output");
    assert_eq!(frame["params"]["session_id"], session_id.as_str());
    assert_eq!(frame["params"]["payload"]["data"], "hello");
    // Terminal output is ephemeral: it is not stamped into replay.
    let replay = state.events_since(&session_id, 0).expect("replay");
    assert!(
        replay
            .events
            .iter()
            .all(|e| e["type"] != "agent.terminal.output")
    );
    // Once another window takes the session, the old emitter is refused.
    let mut usurper = connect(addr).await;
    call(
        &mut usurper,
        1,
        "session.resume",
        json!({"session_id": session_id}),
    )
    .await;
    assert!(!emitter.emit_terminal_output(json!({"data": "stale"})));
    assert_silent(&mut returning).await;
    // And the emitter to a closed peer cannot enqueue.
    let fresh = state.session_emitter(&session_id).expect("new owner");
    drop(usurper);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(!fresh.emit_terminal_output(json!({"data": "gone"})));

    server.abort();
}
