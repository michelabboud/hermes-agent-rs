//! Authenticated desktop websocket upgrade tests (D05a).
//!
//! Uses an injected `FakeClock`, `TicketIssuer`, and `TicketVerifier`
//! bound on loopback (`127.0.0.1:0`) without mutating process env vars.

use axum::http::{HeaderValue, Request};
use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::{FakeClock, TicketClaims, TicketIssuer, TicketVerifier};
use hermes_tui_gateway::server::{
    DESKTOP_ATTACH_SCOPE, DESKTOP_BRIDGE_HEADER, DESKTOP_OPERATOR_SUBJECT,
    DESKTOP_TICKET_MAX_AGE_SECS, ServeError, router, serve_with_bridge,
};
use hermes_tui_gateway::state::{AppState, DesktopTurnIo, Responder};
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio_tungstenite::tungstenite::{self, Message};

type Ws =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

const TEST_KEY: [u8; 32] = [0x42; 32];
const OTHER_KEY: [u8; 32] = [0x24; 32];
const START_SECS: i64 = 1_700_000_000;
const FRAME_WAIT: Duration = Duration::from_secs(10);

/// Distinguishes `PeerKind::DesktopOperator` from `PeerKind::Legacy`
/// through `AppState`'s real dispatch fence in `submit_prompt`.
struct ModeResponder;

impl Responder for ModeResponder {
    fn respond(&self, _session_id: &str, _prompt: &str) -> Result<String, String> {
        Ok("legacy".to_owned())
    }

    fn supports_desktop(&self) -> bool {
        true
    }

    fn respond_desktop(
        &self,
        _io: DesktopTurnIo,
        _session_id: &str,
        _prompt: &str,
    ) -> Result<String, String> {
        Ok("desktop".to_owned())
    }
}

fn upgrade_request(addr: SocketAddr, bridge_headers: &[HeaderValue]) -> Request<()> {
    let mut req = Request::builder()
        .uri(format!("ws://{addr}/ws"))
        .header("host", addr.to_string())
        .header("upgrade", "websocket")
        .header("connection", "Upgrade")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
        .header("sec-websocket-version", "13")
        .body(())
        .expect("websocket upgrade request");
    for value in bridge_headers {
        req.headers_mut()
            .append(DESKTOP_BRIDGE_HEADER, value.clone());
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
        Message::Text(text) => serde_json::from_str(&text).expect("server frame is json"),
        other => panic!("expected text frame, got {other:?}"),
    }
}

async fn call(stream: &mut Ws, id: u64, method: &str, params: Value) -> Value {
    let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
    stream
        .send(Message::Text(req.to_string().into()))
        .await
        .expect("send request");
    loop {
        let frame = recv_json(stream).await;
        if frame.get("id").and_then(Value::as_u64) == Some(id) {
            return frame;
        }
    }
}

async fn connect_ok(addr: SocketAddr, bridge_headers: &[HeaderValue]) -> Ws {
    let (mut stream, resp) =
        tokio_tungstenite::connect_async(upgrade_request(addr, bridge_headers))
            .await
            .expect("upgrade must succeed");
    assert_eq!(resp.status().as_u16(), 101);
    let ready = recv_json(&mut stream).await;
    assert_eq!(ready["params"]["type"], "gateway.ready");
    stream
}

async fn expect_unauthorized(addr: SocketAddr, bridge_headers: &[HeaderValue], label: &str) {
    match tokio_tungstenite::connect_async(upgrade_request(addr, bridge_headers)).await {
        Ok(_) => panic!("{label}: expected HTTP 401 before upgrade"),
        Err(tungstenite::Error::Http(resp)) => {
            assert_eq!(resp.status().as_u16(), 401, "{label}");
        }
        Err(other) => panic!("{label}: expected HTTP 401, got {other}"),
    }
}

async fn observed_peer_mode(stream: &mut Ws) -> String {
    let caps = call(
        stream,
        1,
        "client.capabilities",
        json!({"server_requests": true, "desktop_local": true}),
    )
    .await;
    assert!(caps.get("result").is_some(), "capabilities ok: {caps}");
    let created = call(
        stream,
        2,
        "session.create",
        json!({"title": "desk", "source": "desktop"}),
    )
    .await;
    let session_id = created["result"]["session_id"]
        .as_str()
        .expect("session id")
        .to_owned();
    let submitted = call(
        stream,
        3,
        "prompt.submit",
        json!({"session_id": session_id, "text": "probe"}),
    )
    .await;
    if let Some(text) = submitted["result"]["assistant_text"].as_str() {
        return text.to_owned();
    }
    assert_eq!(
        submitted["result"]["status"], "streaming",
        "expected streaming or assistant_text: {submitted}"
    );
    loop {
        let frame = recv_json(stream).await;
        if frame["params"]["type"] == "message.complete" {
            return frame["params"]["payload"]["text"]
                .as_str()
                .expect("message.complete text")
                .to_owned();
        }
    }
}

fn header(token: &str) -> HeaderValue {
    HeaderValue::from_str(token).expect("valid header value")
}

#[tokio::test(flavor = "multi_thread")]
async fn desktop_upgrade_requires_scoped_ticket() {
    let clock = Arc::new(FakeClock::new(START_SECS));
    let issuer = TicketIssuer::new(TEST_KEY.to_vec(), Arc::clone(&clock)).expect("issuer");
    let other_issuer = TicketIssuer::new(OTHER_KEY.to_vec(), Arc::clone(&clock)).expect("issuer");
    let verifier =
        Arc::new(TicketVerifier::new(TEST_KEY.to_vec(), Arc::clone(&clock)).expect("verifier"));

    let state = AppState::new(Arc::new(ModeResponder));
    let non_loopback = serve_with_bridge(
        state.clone(),
        "0.0.0.0:0".parse().expect("wildcard addr"),
        Some(Arc::clone(&verifier)),
    )
    .await;
    assert!(
        matches!(non_loopback, Err(ServeError::NonLoopbackBridge { .. })),
        "bridge must refuse non-loopback listener"
    );

    let (addr, server) = serve_with_bridge(
        state,
        "127.0.0.1:0".parse().expect("loopback addr"),
        Some(verifier),
    )
    .await
    .expect("serve loopback with bridge");

    // Valid scoped ticket upgrades as DesktopOperator.
    let valid = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-valid",
        )
        .expect("valid ticket");
    let mut desktop_ws = connect_ok(addr, &[header(&valid)]).await;
    assert_eq!(observed_peer_mode(&mut desktop_ws).await, "desktop");
    let _ = desktop_ws.send(Message::Close(None)).await;

    // Absent header stays Legacy even when RPC claims desktop_local/source.
    let mut legacy_ws = connect_ok(addr, &[]).await;
    assert_eq!(observed_peer_mode(&mut legacy_ws).await, "legacy");
    let _ = legacy_ws.send(Message::Close(None)).await;

    // Wrong scope -> 401.
    let wrong_scope = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &["dashboard:ws"],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-scope",
        )
        .expect("wrong scope ticket");
    expect_unauthorized(addr, &[header(&wrong_scope)], "wrong scope").await;

    // Wrong subject -> 401.
    let wrong_subject = issuer
        .issue(
            "dashboard-user",
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-subject",
        )
        .expect("wrong subject ticket");
    expect_unauthorized(addr, &[header(&wrong_subject)], "wrong subject").await;

    // Over-age ticket (ttl > 30s) -> 401.
    let over_age = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS + 1,
            "jti-over-age",
        )
        .expect("over-age ticket");
    expect_unauthorized(addr, &[header(&over_age)], "over age").await;

    // Not-yet-valid ticket -> 401.
    let future = issuer
        .issue_claims(&TicketClaims {
            subject: DESKTOP_OPERATOR_SUBJECT.to_owned(),
            issued_at: START_SECS + 10,
            expires_at: START_SECS + 25,
            scopes: vec![DESKTOP_ATTACH_SCOPE.to_owned()],
            jti: "jti-future".to_owned(),
        })
        .expect("future ticket");
    expect_unauthorized(addr, &[header(&future)], "not yet valid").await;

    // Bad signature -> 401.
    let wrong_sig = other_issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-wrong-sig",
        )
        .expect("wrong key ticket");
    expect_unauthorized(addr, &[header(&wrong_sig)], "bad signature").await;

    // Expired ticket -> 401.
    let expiring = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            10,
            "jti-expiring",
        )
        .expect("expiring ticket");
    clock.advance(10);
    expect_unauthorized(addr, &[header(&expiring)], "expired").await;

    // Malformed header variants -> 401.
    expect_unauthorized(addr, &[HeaderValue::from_static("")], "empty header").await;
    expect_unauthorized(
        addr,
        &[HeaderValue::from_static("   ")],
        "whitespace header",
    )
    .await;
    let non_utf8 = HeaderValue::from_bytes(b"\xff\xfe").expect("non-utf8 header bytes");
    expect_unauthorized(addr, &[non_utf8], "non-utf8 header").await;
    expect_unauthorized(addr, &[header("not-a-ticket")], "garbage header").await;

    // Duplicate bridge headers -> 401.
    let dup_a = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-dup-a",
        )
        .expect("dup a");
    let dup_b = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-dup-b",
        )
        .expect("dup b");
    expect_unauthorized(addr, &[header(&dup_a), header(&dup_b)], "duplicate headers").await;

    server.abort();

    // No-key legacy router: present bridge header must fail 401 instead
    // of silently downgrading to Legacy; absent header stays Legacy.
    let no_key_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind no-key listener");
    let no_key_addr = no_key_listener.local_addr().expect("no-key local addr");
    let no_key_app = router(AppState::new(Arc::new(ModeResponder)));
    let no_key_server = tokio::spawn(async move {
        let _ = axum::serve(no_key_listener, no_key_app).await;
    });

    let unconfigured_tok = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-no-verifier",
        )
        .expect("ticket for no-key server");
    expect_unauthorized(no_key_addr, &[header(&unconfigured_tok)], "no verifier").await;

    let mut plain_legacy = connect_ok(no_key_addr, &[]).await;
    assert_eq!(observed_peer_mode(&mut plain_legacy).await, "legacy");
    let _ = plain_legacy.send(Message::Close(None)).await;

    no_key_server.abort();
}

#[tokio::test(flavor = "multi_thread")]
async fn desktop_ticket_is_single_use() {
    let clock = Arc::new(FakeClock::new(START_SECS));
    let issuer = TicketIssuer::new(TEST_KEY.to_vec(), Arc::clone(&clock)).expect("issuer");
    let verifier =
        Arc::new(TicketVerifier::new(TEST_KEY.to_vec(), Arc::clone(&clock)).expect("verifier"));

    let (addr, server) = serve_with_bridge(
        AppState::new(Arc::new(ModeResponder)),
        "127.0.0.1:0".parse().expect("loopback addr"),
        Some(verifier),
    )
    .await
    .expect("serve loopback with bridge");

    let ticket = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "jti-once",
        )
        .expect("ticket");
    let mut first = connect_ok(addr, &[header(&ticket)]).await;
    assert_eq!(observed_peer_mode(&mut first).await, "desktop");
    let _ = first.send(Message::Close(None)).await;

    expect_unauthorized(addr, &[header(&ticket)], "reused ticket with jti").await;

    // Empty jti also falls back to single-use token replay tracking.
    let no_jti = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            DESKTOP_TICKET_MAX_AGE_SECS,
            "",
        )
        .expect("ticket without jti");
    let mut second_first = connect_ok(addr, &[header(&no_jti)]).await;
    assert_eq!(observed_peer_mode(&mut second_first).await, "desktop");
    let _ = second_first.send(Message::Close(None)).await;

    expect_unauthorized(addr, &[header(&no_jti)], "reused ticket without jti").await;

    server.abort();
}
