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

use crate::dispatch::dispatch_raw_from;
use crate::state::{AppState, PeerId};
use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::Response;
use axum::routing::get;
use futures::{SinkExt, StreamExt};
use serde_json::json;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("failed to bind {addr}: {source}")]
    Bind {
        addr: SocketAddr,
        #[source]
        source: std::io::Error,
    },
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

/// HTTP router: the websocket endpoint lives at `/ws`. There is no
/// other surface in this crate.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/ws", get(ws_handler))
        .with_state(Arc::new(state))
}

type SharedState = Arc<AppState>;

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<SharedState>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(state, socket))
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

/// One connection: replies to its requests, and forwards the frames the
/// gateway pushes to it (desktop requests routed to the session owner,
/// owner-scoped events) from its bounded outbound queue.
async fn handle_socket(state: SharedState, socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();
    let (peer, mut outbound) = state.register_peer();
    let _registration = PeerRegistration {
        state: Arc::clone(&state),
        peer,
    };
    let ready = json!({
        "jsonrpc": "2.0",
        "method": "event",
        "params": {
            "type": "gateway.ready",
            "replay_epoch": state.replay_epoch(),
            "change_events": true,
        },
    });
    if sender
        .send(Message::Text(ready.to_string().into()))
        .await
        .is_err()
    {
        return;
    }
    loop {
        tokio::select! {
            incoming = receiver.next() => {
                let Some(Ok(message)) = incoming else { break };
                match message {
                    Message::Text(text) => {
                        let text = text.to_string();
                        let reply = if is_gateway_ping(&text) {
                            let id = serde_json::from_str::<serde_json::Value>(&text)
                                .ok()
                                .and_then(|v| v.get("id").cloned())
                                .unwrap_or(serde_json::Value::Null);
                            Some(json!({"jsonrpc": "2.0", "id": id, "result": {"ok": true}}).to_string())
                        } else {
                            dispatch_raw_from(&state, Some(peer), &text)
                        };
                        if let Some(reply) = reply
                            && sender.send(Message::Text(reply.into())).await.is_err()
                        {
                            return;
                        }
                    }
                    Message::Ping(payload) => {
                        if sender.send(Message::Pong(payload)).await.is_err() {
                            return;
                        }
                    }
                    Message::Close(_) => break,
                    Message::Binary(_) | Message::Pong(_) => {}
                }
            }
            pushed = outbound.recv() => {
                // `None` only once the state dropped this peer's sender.
                let Some(frame) = pushed else { break };
                if sender.send(Message::Text(frame.into())).await.is_err() {
                    return;
                }
            }
        }
    }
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

/// Bind `addr` and serve in the background. Returns the actual local
/// address (resolving an ephemeral port) and the server task handle.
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
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|source| ServeError::Bind { addr, source })?;
    let local_addr = listener.local_addr().expect("listener has a local addr");
    let handle = tokio::spawn(async move {
        match axum::serve(listener, router(state)).await {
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
}
