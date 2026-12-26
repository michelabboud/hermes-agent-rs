//! Bounded WebSocket client (plan 03 P03-09a).
//!
//! Opens a single WebSocket connection with no automatic redirect
//! following, a 10 s TCP dial / handshake deadline, rustls TLS using
//! webpki root certificates and hostname validation, 1 MiB message and
//! frame limits, and a 2 MiB write buffer cap. Callers own cancellation,
//! ping/pong, and reconnection and never hold a blocking mutex across
//! `.await`.

use super::TransportError;
use std::net::IpAddr;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Error as WsError;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, client_async_tls_with_config};

/// Shared WebSocket stream type for Plan 03 socket adapters.
pub type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// TCP dial and TLS/WebSocket handshake deadline.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Maximum inbound WebSocket message size (1 MiB).
pub const MAX_MESSAGE_BYTES: usize = 1 << 20;
/// Maximum inbound WebSocket frame size (1 MiB).
pub const MAX_FRAME_BYTES: usize = 1 << 20;
/// Maximum outbound WebSocket write buffer size (2 MiB).
pub const MAX_WRITE_BUFFER_BYTES: usize = 2 << 20;

const ERR_INVALID_URL: &str = "invalid websocket url";
const ERR_CREDENTIALS: &str = "websocket url must not contain credentials";
const ERR_FRAGMENT: &str = "websocket url must not contain a fragment";
const ERR_SCHEME: &str = "websocket url must use wss or literal loopback ws";
const ERR_CONNECT_TIMEOUT: &str = "websocket connect timed out";
const ERR_CONNECT_FAILED: &str = "websocket connect failed";
const ERR_HANDSHAKE_FAILED: &str = "websocket handshake failed";
const ERR_HANDSHAKE_TIMEOUT: &str = "websocket handshake timed out";

fn is_literal_loopback(host: &str) -> bool {
    let bare = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    match bare.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

/// Validate a configured WebSocket URL: `wss://` anywhere, or `ws://`
/// strictly on a literal loopback IP (`127.0.0.0/8` or `::1`). Userinfo
/// and fragments are refused. Errors never echo the raw URL.
pub fn trusted_ws_url(raw: &str) -> Result<reqwest::Url, &'static str> {
    if raw.is_empty() || raw.bytes().any(|b| b <= b' ' || b == 0x7f || b == b'\\') {
        return Err(ERR_INVALID_URL);
    }
    let url = reqwest::Url::parse(raw).map_err(|_| ERR_INVALID_URL)?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(ERR_CREDENTIALS);
    }
    if url.fragment().is_some() {
        return Err(ERR_FRAGMENT);
    }
    if url.port() == Some(0) {
        return Err(ERR_INVALID_URL);
    }
    let host = url.host_str().ok_or(ERR_INVALID_URL)?;
    if host.is_empty() {
        return Err(ERR_INVALID_URL);
    }
    match url.scheme() {
        "wss" => Ok(url),
        "ws" if is_literal_loopback(host) => Ok(url),
        _ => Err(ERR_SCHEME),
    }
}

/// Open a single bounded WebSocket connection without following redirects.
pub async fn connect(url: &str) -> Result<Socket, TransportError> {
    let parsed = trusted_ws_url(url).map_err(|e| TransportError::Network(e.to_owned()))?;
    let host = parsed
        .host_str()
        .ok_or_else(|| TransportError::Network(ERR_INVALID_URL.to_owned()))?;
    let bare_host = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| TransportError::Network(ERR_INVALID_URL.to_owned()))?;
    let addr = if bare_host.contains(':') {
        format!("[{bare_host}]:{port}")
    } else {
        format!("{bare_host}:{port}")
    };

    let tcp = tokio::time::timeout(CONNECT_TIMEOUT, TcpStream::connect(&addr))
        .await
        .map_err(|_| TransportError::Network(ERR_CONNECT_TIMEOUT.to_owned()))?
        .map_err(|_| TransportError::Network(ERR_CONNECT_FAILED.to_owned()))?;

    let ws_config = WebSocketConfig::default()
        .max_message_size(Some(MAX_MESSAGE_BYTES))
        .max_frame_size(Some(MAX_FRAME_BYTES))
        .max_write_buffer_size(MAX_WRITE_BUFFER_BYTES);

    let (socket, _response) = tokio::time::timeout(
        CONNECT_TIMEOUT,
        client_async_tls_with_config(parsed.as_str(), tcp, Some(ws_config), None),
    )
    .await
    .map_err(|_| TransportError::Network(ERR_HANDSHAKE_TIMEOUT.to_owned()))?
    .map_err(|err| match err {
        WsError::Http(resp) if resp.status().is_redirection() => {
            TransportError::Redirect(resp.status().as_u16())
        }
        _ => TransportError::Network(ERR_HANDSHAKE_FAILED.to_owned()),
    })?;

    Ok(socket)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;
    use tokio_tungstenite::tungstenite::Message;

    #[tokio::test]
    async fn ws_refuses_redirect_and_oversize() {
        // URL policy checks.
        assert!(trusted_ws_url("ws://example.com/ws").is_err());
        assert!(trusted_ws_url("wss://user:pass@example.com/ws").is_err());
        assert!(trusted_ws_url("wss://example.com/ws#frag").is_err());
        assert!(trusted_ws_url("wss://example.com/ws").is_ok());
        assert!(trusted_ws_url("ws://127.0.0.1:8080/ws").is_ok());

        // Redirect target listener must NEVER be dialed.
        let target_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind target");
        let target_port = target_listener.local_addr().expect("addr").port();
        let target_hit = Arc::new(AtomicBool::new(false));
        let hit_flag = Arc::clone(&target_hit);
        let target_task = tokio::spawn(async move {
            if let Ok((_s, _)) = target_listener.accept().await {
                hit_flag.store(true, Ordering::SeqCst);
            }
        });

        // Redirecting upgrade server replies 307 to target listener.
        let redirect_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind redirect");
        let redirect_port = redirect_listener.local_addr().expect("addr").port();
        let redirect_task = tokio::spawn(async move {
            let (mut stream, _) = redirect_listener.accept().await.expect("accept redirect");
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf).await;
            let resp = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: ws://127.0.0.1:{target_port}/ws\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        });

        let err = connect(&format!("ws://127.0.0.1:{redirect_port}/ws"))
            .await
            .expect_err("307 redirect must be refused");
        assert!(matches!(err, TransportError::Redirect(307)), "got: {err:?}");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(
            !target_hit.load(Ordering::SeqCst),
            "redirect target listener must never be dialed"
        );
        redirect_task.abort();
        target_task.abort();

        // Valid upgrade rejects a frame larger than 1 MiB.
        let ws_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ws");
        let ws_port = ws_listener.local_addr().expect("addr").port();
        let ws_task = tokio::spawn(async move {
            let (stream, _) = ws_listener.accept().await.expect("accept ws");
            let mut server = accept_async(stream).await.expect("ws accept");
            let oversize = vec![b'a'; MAX_FRAME_BYTES + 1];
            let _ = server.send(Message::Binary(oversize.into())).await;
        });

        let mut client = connect(&format!("ws://127.0.0.1:{ws_port}/ws"))
            .await
            .expect("loopback ws connects");
        let next = client.next().await.expect("stream item");
        assert!(next.is_err(), "oversize frame must be rejected");
        ws_task.abort();
    }
}
