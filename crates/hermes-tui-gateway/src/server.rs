//! Axum websocket transport.
//!
//! Bind address comes from the `PORT_TUI_WS` environment variable (the
//! troll-reserved `tui-ws` component port): a bare port number or a
//! full `host:port` value is accepted. When the variable is unset or
//! blank, the troll lease is consulted once (`troll env
//! hermes-agent-rs`) so bare terminal launches bind the permanent
//! port; without troll the server falls back to the ephemeral
//! loopback address `127.0.0.1:0`, which is also what tests use. No
//! port number is hardcoded anywhere in this crate.

use crate::dispatch::{PromptSubmitArgs, dispatch_raw_from, err, ok, parse_prompt_submit_frame};
use crate::state::{AppState, PeerId, PeerKind, RpcError, RpcResult};
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::{Clock, SystemClock, TicketClaims, TicketVerifier};
use serde_json::{Value, json};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, watch};

/// Header carrying the daemon-minted, single-use desktop attach ticket
/// on `GET /ws`.
pub const DESKTOP_BRIDGE_HEADER: &str = "x-hermes-desktop-bridge";
/// Scope required on a desktop attach ticket.
pub const DESKTOP_ATTACH_SCOPE: &str = "desktop:attach";
/// Subject required on a desktop attach ticket.
pub const DESKTOP_OPERATOR_SUBJECT: &str = "desktop-operator";
/// Maximum allowed lifetime (`expires_at - issued_at`) for a desktop
/// attach ticket.
pub const DESKTOP_TICKET_MAX_AGE_SECS: i64 = 30;
/// Environment variable holding the 32-byte shared HMAC key as 64 ASCII
/// hex digits.
pub const DESKTOP_BRIDGE_KEY_ENV: &str = "HERMES_DESKTOP_BRIDGE_KEY";

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("failed to bind {addr}: {source}")]
    Bind {
        addr: SocketAddr,
        #[source]
        source: std::io::Error,
    },
    #[error("desktop bridge configuration invalid: {0}")]
    BridgeConfig(&'static str),
    #[error("desktop bridge requires a loopback listen address, got {addr}")]
    NonLoopbackBridge { addr: SocketAddr },
}

/// Decode a desktop bridge HMAC key from exactly 64 ASCII hex digits
/// (32 bytes). Error strings are static and never echo the input.
pub fn parse_bridge_key_hex(raw: &str) -> Result<Vec<u8>, &'static str> {
    let bytes = raw.as_bytes();
    if bytes.len() != 64 {
        return Err("HERMES_DESKTOP_BRIDGE_KEY must be exactly 64 hex digits");
    }
    let mut out = Vec::with_capacity(32);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])
            .ok_or("HERMES_DESKTOP_BRIDGE_KEY must contain only ASCII hex digits")?;
        let lo = hex_nibble(pair[1])
            .ok_or("HERMES_DESKTOP_BRIDGE_KEY must contain only ASCII hex digits")?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Build the shared desktop bridge ticket verifier from
/// [`DESKTOP_BRIDGE_KEY_ENV`]. Unset returns `Ok(None)`; any present
/// malformed value (including empty or non-UTF-8) returns `Err`.
pub fn bridge_verifier_from_env() -> Result<Option<Arc<TicketVerifier<SystemClock>>>, &'static str>
{
    let Some(raw) = std::env::var_os(DESKTOP_BRIDGE_KEY_ENV) else {
        return Ok(None);
    };
    let raw = raw
        .to_str()
        .ok_or("HERMES_DESKTOP_BRIDGE_KEY must be valid UTF-8")?;
    let key = parse_bridge_key_hex(raw)?;
    let verifier = TicketVerifier::new(key, SystemClock)
        .map_err(|_| "HERMES_DESKTOP_BRIDGE_KEY failed verifier initialization")?;
    Ok(Some(Arc::new(verifier)))
}

/// Resolve the listen address from `PORT_TUI_WS`, falling back to
/// `127.0.0.1:0` (loopback, ephemeral port) when unset or invalid.
pub fn bind_addr_from_env() -> SocketAddr {
    let fallback: SocketAddr = "127.0.0.1:0"
        .parse()
        .expect("loopback ephemeral fallback parses");
    let Some(raw) = std::env::var("PORT_TUI_WS")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(troll_tui_ws_port)
    else {
        return fallback;
    };
    let raw = raw.trim();
    if raw.is_empty() {
        return fallback;
    }
    if let Ok(addr) = raw.parse::<SocketAddr>() {
        return addr;
    }
    if let Ok(port) = raw.parse::<u16>() {
        return SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    }
    fallback
}

/// `PORT_TUI_WS` value from the troll lease, consulted once per
/// process; `None` when troll is absent or fails.
fn troll_tui_ws_port() -> Option<String> {
    use std::sync::OnceLock;
    static VALUE: OnceLock<Option<String>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            // PATH first, then the standard Cargo install location,
            // so a bare launch with a minimal PATH still finds it.
            let output = match std::process::Command::new("troll")
                .args(["env", "hermes-agent-rs"])
                .output()
            {
                Ok(output) => output,
                Err(_) => {
                    let home = std::env::var_os("HOME")?;
                    std::process::Command::new(
                        std::path::Path::new(&home)
                            .join(".cargo")
                            .join("bin")
                            .join("troll"),
                    )
                    .args(["env", "hermes-agent-rs"])
                    .output()
                    .ok()?
                }
            };
            if !output.status.success() {
                return None;
            }
            let text = String::from_utf8_lossy(&output.stdout);
            parse_troll_tui_ws_port(&text)
        })
        .clone()
}

/// Extract `PORT_TUI_WS` from `troll env` output lines.
fn parse_troll_tui_ws_port(text: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let (key, value) = line.trim().split_once('=')?;
        (key == "PORT_TUI_WS").then(|| value.trim().to_owned())
    })
}

/// HTTP router: the websocket endpoint lives at `/ws`. Legacy
/// constructor with no desktop bridge verifier enabled.
pub fn router(state: AppState) -> Router {
    router_with_bridge::<SystemClock>(state, None)
}

/// HTTP router with an optional desktop bridge ticket verifier. When
/// `verifier` is `Some`, a valid single-use `X-Hermes-Desktop-Bridge`
/// ticket grants [`PeerKind::DesktopOperator`]; when `None`, any
/// present bridge header is rejected with `401 Unauthorized`.
pub fn router_with_bridge<C: Clock + 'static>(
    state: AppState,
    verifier: Option<Arc<TicketVerifier<C>>>,
) -> Router {
    router_with_bridge_scope(state, verifier, false)
}

fn router_with_bridge_scope<C: Clock + 'static>(
    state: AppState,
    verifier: Option<Arc<TicketVerifier<C>>>,
    local_listener: bool,
) -> Router {
    let bridge = verifier.map(|verifier| -> Arc<BridgeVerifyFn> {
        Arc::new(move |token: &str| verify_desktop_ticket(&verifier, token))
    });
    Router::new()
        .route("/ws", get(ws_handler))
        .with_state(ServerState {
            app: Arc::new(state),
            bridge,
            local_listener,
        })
}

type SharedState = Arc<AppState>;
type BridgeVerifyFn = dyn Fn(&str) -> bool + Send + Sync;

#[derive(Clone)]
struct ServerState {
    app: SharedState,
    bridge: Option<Arc<BridgeVerifyFn>>,
    local_listener: bool,
}

fn desktop_claims_allowed(claims: &TicketClaims) -> bool {
    claims.subject == DESKTOP_OPERATOR_SUBJECT
        && claims.has_scope(DESKTOP_ATTACH_SCOPE)
        && claims.expires_at > claims.issued_at
        && claims.expires_at.saturating_sub(claims.issued_at) <= DESKTOP_TICKET_MAX_AGE_SECS
}

fn verify_desktop_ticket<C: Clock>(verifier: &TicketVerifier<C>, token: &str) -> bool {
    let Ok(claims) = verifier.verify(token) else {
        return false;
    };
    if !desktop_claims_allowed(&claims) {
        return false;
    }
    verifier.verify_with_replay(token).is_ok()
}

fn authenticate_upgrade_peer(
    headers: &HeaderMap,
    bridge: Option<&BridgeVerifyFn>,
) -> Result<PeerKind, StatusCode> {
    let mut values = headers.get_all(DESKTOP_BRIDGE_HEADER).iter();
    let Some(value) = values.next() else {
        return Ok(PeerKind::Legacy);
    };
    if values.next().is_some() {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let Ok(token) = value.to_str() else {
        return Err(StatusCode::UNAUTHORIZED);
    };
    if token.is_empty() || token.trim() != token {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let Some(verify) = bridge else {
        return Err(StatusCode::UNAUTHORIZED);
    };
    if !verify(token) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(PeerKind::DesktopOperator)
}

async fn ws_handler(
    headers: HeaderMap,
    State(server): State<ServerState>,
    ws: WebSocketUpgrade,
) -> Response {
    let peer_kind = match authenticate_upgrade_peer(&headers, server.bridge.as_deref()) {
        Ok(kind) => kind,
        Err(status) => return status.into_response(),
    };
    let provider_auth_allowed = peer_kind == PeerKind::DesktopOperator
        || (server.local_listener && !headers.contains_key(axum::http::header::ORIGIN));
    let state = Arc::clone(&server.app);
    ws.on_upgrade(move |socket| handle_socket(state, socket, peer_kind, provider_auth_allowed))
}

/// Unregisters a connection however its handler exits, so desktop
/// requests waiting on it are withdrawn promptly.
struct PeerRegistration {
    state: SharedState,
    peer: PeerId,
}

impl Drop for PeerRegistration {
    fn drop(&mut self) {
        self.state.unregister_peer(self.peer);
    }
}

/// One connection: owns a dedicated writer task draining its bounded
/// outbound queue, replies to control requests without blocking on a
/// running turn worker, and closes cleanly on outbound queue overflow
/// so the client can reconnect and replay.
async fn handle_socket(
    state: SharedState,
    socket: WebSocket,
    peer_kind: PeerKind,
    provider_auth_allowed: bool,
) {
    let (mut sender, mut receiver) = socket.split();
    let stream_events = peer_kind == PeerKind::DesktopOperator;
    let (peer, mut outbound, mut overflow_rx) =
        state.register_peer_streaming(peer_kind, stream_events, provider_auth_allowed);
    let registration = PeerRegistration {
        state: Arc::clone(&state),
        peer,
    };
    let ready = ready_frame(peer_kind, state.replay_epoch());
    // Queue `gateway.ready` before starting the writer so it is frame 0.
    if !state.send_to_peer(peer, ready.to_string()) {
        return;
    }
    let (pong_tx, mut pong_rx) = mpsc::channel::<Message>(16);
    let (writer_done_tx, mut writer_done_rx) = watch::channel(false);
    let writer = tokio::spawn(async move {
        let mut overflow_open = true;
        let mut pong_open = true;
        loop {
            if overflow_open && *overflow_rx.borrow_and_update() {
                let _ = sender.send(Message::Close(None)).await;
                break;
            }
            tokio::select! {
                biased;
                changed = overflow_rx.changed(), if overflow_open => {
                    if *overflow_rx.borrow_and_update() {
                        let _ = sender.send(Message::Close(None)).await;
                        break;
                    }
                    if changed.is_err() {
                        overflow_open = false;
                    }
                }
                pushed = outbound.recv() => {
                    // `None` only once the state dropped this peer's sender.
                    let Some(frame) = pushed else { break };
                    if sender.send(Message::Text(frame.into())).await.is_err() {
                        break;
                    }
                }
                pong = pong_rx.recv(), if pong_open => {
                    let Some(frame) = pong else {
                        pong_open = false;
                        continue;
                    };
                    if sender.send(frame).await.is_err() {
                        break;
                    }
                }
            }
        }
        let _ = sender.close().await;
        writer_done_tx.send_replace(true);
    });
    loop {
        if *writer_done_rx.borrow_and_update() {
            break;
        }
        tokio::select! {
            biased;
            changed = writer_done_rx.changed() => {
                if changed.is_err() || *writer_done_rx.borrow_and_update() {
                    break;
                }
            }
            incoming = receiver.next() => {
                let Some(Ok(message)) = incoming else { break };
                match message {
                    Message::Text(text) => {
                        let text = text.to_string();
                        if !handle_text_frame(&state, peer, peer_kind, &text) {
                            break;
                        }
                    }
                    Message::Ping(payload) => {
                        let _ = pong_tx.try_send(Message::Pong(payload));
                    }
                    Message::Close(_) => break,
                    Message::Binary(_) | Message::Pong(_) => {}
                }
            }
        }
    }
    drop(pong_tx);
    drop(registration);
    let abort = writer.abort_handle();
    if tokio::time::timeout(Duration::from_secs(1), writer)
        .await
        .is_err()
    {
        abort.abort();
    }
}

fn ready_frame(peer_kind: PeerKind, replay_epoch: &str) -> Value {
    match peer_kind {
        PeerKind::DesktopOperator => json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "gateway.ready",
                "payload": {
                    "replay_epoch": replay_epoch,
                    "heartbeat": true,
                    "change_events": false,
                    "resumed_handshake": false,
                },
            },
        }),
        PeerKind::Legacy => json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "gateway.ready",
                "replay_epoch": replay_epoch,
                "change_events": true,
            },
        }),
    }
}

fn handle_text_frame(state: &SharedState, peer: PeerId, peer_kind: PeerKind, text: &str) -> bool {
    if let Ok(request) = serde_json::from_str::<Value>(text)
        && matches!(
            request.get("method").and_then(Value::as_str),
            Some("provider.auth.status" | "provider.auth.refresh")
        )
    {
        offload_provider_auth(state, peer, text.to_owned(), request.get("id").cloned());
        return true;
    }
    if peer_kind == PeerKind::DesktopOperator {
        let req = match serde_json::from_str::<Value>(text) {
            Ok(req) => req,
            Err(_) => {
                return state.send_to_peer(
                    peer,
                    err(Value::Null, &RpcError::new(-32700, "parse error")).to_string(),
                );
            }
        };
        if req.get("method").and_then(Value::as_str) == Some("gateway.ping") {
            let id = req.get("id").cloned().unwrap_or(Value::Null);
            return state.send_to_peer(
                peer,
                json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}}).to_string(),
            );
        }
        if let Some((is_notification, reply_id, parsed)) = parse_prompt_submit_frame(&req) {
            return handle_desktop_prompt_submit(state, peer, is_notification, reply_id, parsed);
        }
    } else if is_gateway_ping(text) {
        let id = serde_json::from_str::<Value>(text)
            .ok()
            .and_then(|v| v.get("id").cloned())
            .unwrap_or(Value::Null);
        return state.send_to_peer(
            peer,
            json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}}).to_string(),
        );
    }
    let Some(reply) = dispatch_raw_from(state, Some(peer), text) else {
        return true;
    };
    state.send_to_peer(peer, reply)
}

/// Status and refresh may perform network or file I/O. Offload the entire
/// synchronous dispatcher so later frames on the same socket keep moving.
fn offload_provider_auth(state: &SharedState, peer: PeerId, text: String, id: Option<Value>) {
    // Bound work before spawning. A refresh can block on a provider while
    // the other requests wait for the same profile's serialized operation.
    let Ok(permit) = state.provider_auth_slots.clone().try_acquire_owned() else {
        if let Some(id) = id {
            state.send_to_peer(
                peer,
                err(id, &RpcError::new(5410, "provider health queue is full")).to_string(),
            );
        }
        return;
    };
    let state = Arc::clone(state);
    tokio::spawn(async move {
        let worker = Arc::clone(&state);
        match tokio::task::spawn_blocking(move || {
            let _permit = permit;
            dispatch_raw_from(&worker, Some(peer), &text)
        })
        .await
        {
            Ok(reply) => {
                if let Some(reply) = reply {
                    state.send_to_peer(peer, reply);
                }
                state.start_provider_auth_monitor();
            }
            Err(_) => {
                if let Some(id) = id {
                    state.send_to_peer(
                        peer,
                        err(
                            id,
                            &RpcError::new(5410, "provider authentication health unavailable"),
                        )
                        .to_string(),
                    );
                }
            }
        }
    });
}

fn handle_desktop_prompt_submit(
    state: &SharedState,
    peer: PeerId,
    is_notification: bool,
    reply_id: Value,
    parsed: RpcResult<PromptSubmitArgs>,
) -> bool {
    let args = match parsed {
        Ok(args) => args,
        Err(error) => {
            if is_notification {
                return true;
            }
            return state.send_to_peer(peer, err(reply_id, &error).to_string());
        }
    };
    if let Err(error) = state.check_profile(args.profile.as_ref()) {
        if is_notification {
            return true;
        }
        return state.send_to_peer(peer, err(reply_id, &error).to_string());
    }
    let admitted = match state.admit_prompt_for_peer(
        peer,
        &args.session_id,
        &args.text,
        args.stored_session_id.as_deref(),
    ) {
        Ok(admitted) => admitted,
        Err(error) => {
            if is_notification {
                return true;
            }
            return state.send_to_peer(peer, err(reply_id, &error).to_string());
        }
    };
    let reply_ok = if is_notification {
        true
    } else {
        state.send_to_peer(
            peer,
            ok(
                reply_id,
                json!({
                    "status": "streaming",
                    "session_id": admitted.session_id,
                    "admission_id": admitted.admission_id,
                }),
            )
            .to_string(),
        )
    };
    let start_ok = reply_ok && state.send_to_peer(peer, admitted.start_frame.clone());
    // Always execute the admitted turn so the session never stays stuck
    // running if the socket overflowed or disconnected right after admit.
    let worker_state = Arc::clone(state);
    tokio::task::spawn_blocking(move || {
        let _ = worker_state.run_admitted_turn(admitted);
    });
    start_ok
}

fn is_gateway_ping(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text)
        .ok()
        .and_then(|v| {
            v.get("method")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
        })
        .is_some_and(|method| method == "gateway.ping")
}

/// Bind `addr` and serve in the background, loading an optional desktop
/// bridge verifier from [`DESKTOP_BRIDGE_KEY_ENV`]. When a bridge key
/// is configured, non-loopback listen addresses are refused.
pub async fn serve(
    state: AppState,
    addr: SocketAddr,
) -> Result<
    (
        SocketAddr,
        tokio::task::JoinHandle<Result<(), std::io::Error>>,
    ),
    ServeError,
> {
    let verifier = bridge_verifier_from_env().map_err(ServeError::BridgeConfig)?;
    serve_with_bridge(state, addr, verifier).await
}

/// Bind `addr` and serve in the background with an explicit optional
/// desktop bridge ticket verifier. Refuses non-loopback `addr` when
/// `verifier` is `Some`.
pub async fn serve_with_bridge<C: Clock + 'static>(
    state: AppState,
    addr: SocketAddr,
    verifier: Option<Arc<TicketVerifier<C>>>,
) -> Result<
    (
        SocketAddr,
        tokio::task::JoinHandle<Result<(), std::io::Error>>,
    ),
    ServeError,
> {
    if verifier.is_some() && !addr.ip().is_loopback() {
        return Err(ServeError::NonLoopbackBridge { addr });
    }
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|source| ServeError::Bind { addr, source })?;
    let local_addr = listener.local_addr().expect("listener has a local addr");
    if verifier.is_some() && !local_addr.ip().is_loopback() {
        return Err(ServeError::NonLoopbackBridge { addr: local_addr });
    }
    let app = router_with_bridge_scope(state, verifier, local_addr.ip().is_loopback());
    let handle = tokio::spawn(async move {
        match axum::serve(listener, app).await {
            Ok(()) => Ok(()),
            Err(error) => Err(error),
        }
    });
    Ok((local_addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_addr_always_parses_to_loopback_or_env_value() {
        let addr = bind_addr_from_env();
        // Whatever PORT_TUI_WS holds in the test environment, the helper
        // must yield a usable socket address without hardcoding a port.
        assert!(addr.ip().is_loopback() || addr.ip().is_unspecified());
    }

    #[test]
    fn parse_bridge_key_hex_requires_exact_64_ascii_hex_digits() {
        let lower = "0a".repeat(32);
        let decoded = parse_bridge_key_hex(&lower).expect("valid lowercase hex key");
        assert_eq!(decoded, vec![0x0a; 32]);

        let upper = "AB".repeat(32);
        let decoded_upper = parse_bridge_key_hex(&upper).expect("valid uppercase hex key");
        assert_eq!(decoded_upper, vec![0xab; 32]);

        let padded = format!(" {} ", "11".repeat(32));
        let non_hex = format!("zz{}", "11".repeat(31));
        for bad in [
            "",
            "aa",
            &"aa".repeat(31),
            &"aa".repeat(33),
            &padded,
            &non_hex,
        ] {
            let err = parse_bridge_key_hex(bad).expect_err("malformed key must fail");
            assert!(
                bad.is_empty() || !err.contains(bad),
                "error must not echo key material"
            );
        }
    }
}
