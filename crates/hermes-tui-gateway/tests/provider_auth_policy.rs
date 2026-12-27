use futures::{SinkExt, StreamExt};
use hermes_desktop_bridge::{FakeClock, TicketIssuer, TicketVerifier};
use hermes_tui_gateway::server::{
    DESKTOP_ATTACH_SCOPE, DESKTOP_BRIDGE_HEADER, DESKTOP_OPERATOR_SUBJECT, serve_with_bridge,
};
use hermes_tui_gateway::{AppState, ProviderAuthBackend};
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream,
    tungstenite::{Message, client::IntoClientRequest},
};

type Ws = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;
struct Backend(AtomicUsize);
impl ProviderAuthBackend for Backend {
    fn snapshot(&self) -> Result<Vec<Value>, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(vec![])
    }
    fn refresh(&self, _provider: &str) -> Result<Value, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Err("must not run".into())
    }
}
async fn recv(ws: &mut Ws) -> Value {
    match tokio::time::timeout(std::time::Duration::from_secs(3), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
    {
        Message::Text(text) => serde_json::from_str(&text).unwrap(),
        frame => panic!("unexpected frame {frame:?}"),
    }
}
async fn call(ws: &mut Ws, id: u64, method: &str, params: Value) -> Value {
    ws.send(Message::Text(
        json!({"jsonrpc":"2.0","id":id,"method":method,"params":params})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let frame = recv(ws).await;
    assert_eq!(frame["id"], id);
    frame
}
#[tokio::test]
async fn provider_auth_rejects_browser_origins_and_nonloopback_listeners_only_for_auth_methods() {
    for (listen, origin) in [
        ("127.0.0.1:0", Some("https://browser.example")),
        ("0.0.0.0:0", None),
    ] {
        let backend = Arc::new(Backend(AtomicUsize::new(0)));
        let state = AppState::with_echo()
            .with_profile("alpha")
            .with_provider_auth_backend(backend.clone());
        let (addr, server) = serve_with_bridge::<hermes_desktop_bridge::SystemClock>(
            state,
            listen.parse().unwrap(),
            None,
        )
        .await
        .unwrap();
        let mut request = format!("ws://127.0.0.1:{}/ws", addr.port())
            .into_client_request()
            .unwrap();
        if let Some(origin) = origin {
            request
                .headers_mut()
                .insert("origin", origin.parse().unwrap());
        }
        let (mut ws, _) = tokio_tungstenite::connect_async(request).await.unwrap();
        recv(&mut ws).await;
        assert_eq!(
            call(&mut ws, 1, "gateway.ping", json!({})).await["result"]["ok"],
            true
        );
        assert_eq!(
            call(&mut ws, 2, "provider.auth.status", json!({})).await["error"]["code"],
            4009
        );
        assert_eq!(
            call(
                &mut ws,
                3,
                "provider.auth.refresh",
                json!({"provider":"nous"})
            )
            .await["error"]["code"],
            4009
        );
        assert_eq!(
            call(&mut ws, 4, "ping", json!({})).await["result"]["pong"],
            true
        );
        assert_eq!(backend.0.load(Ordering::SeqCst), 0);
        ws.close(None).await.unwrap();
        server.abort();
    }
}
#[tokio::test]
async fn provider_auth_allows_authenticated_desktop_even_with_origin() {
    let backend = Arc::new(Backend(AtomicUsize::new(0)));
    let state = AppState::with_echo()
        .with_profile("alpha")
        .with_provider_auth_backend(backend.clone());
    let clock = Arc::new(FakeClock::new(1_700_000_000));
    let key = vec![0x42; 32];
    let issuer = TicketIssuer::new(key.clone(), clock.clone()).unwrap();
    let verifier = Arc::new(TicketVerifier::new(key, clock).unwrap());
    let (addr, server) = serve_with_bridge(state, "127.0.0.1:0".parse().unwrap(), Some(verifier))
        .await
        .unwrap();
    let token = issuer
        .issue(
            DESKTOP_OPERATOR_SUBJECT,
            &[DESKTOP_ATTACH_SCOPE],
            30,
            "provider-auth-desktop",
        )
        .unwrap();
    let mut request = format!("ws://{addr}/ws").into_client_request().unwrap();
    request
        .headers_mut()
        .insert("origin", "https://browser.example".parse().unwrap());
    request
        .headers_mut()
        .insert(DESKTOP_BRIDGE_HEADER, token.parse().unwrap());
    let (mut ws, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    recv(&mut ws).await;
    assert_eq!(
        call(&mut ws, 1, "provider.auth.status", json!({})).await["result"]["providers"],
        json!([])
    );
    assert_eq!(backend.0.load(Ordering::SeqCst), 1);
    ws.close(None).await.unwrap();
    server.abort();
}
