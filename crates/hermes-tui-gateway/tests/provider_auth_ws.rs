use futures::{SinkExt, StreamExt};
use hermes_tui_gateway::server::serve_with_bridge;
use hermes_tui_gateway::{AppState, ProviderAuthBackend};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::Duration;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, tungstenite::Message};

type Ws = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;
fn row(healthy: bool, checked: usize) -> Value {
    json!({"provider":"nous","provider_label":"Nous","status":if healthy {"healthy"} else {"stale"},
        "cli_command":"hermes auth add nous","checked_at":checked,"profile":"alpha","reason":null,"detail":null})
}
struct Backend {
    reads: AtomicUsize,
    healthy: AtomicBool,
    block: Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>>,
}
impl Backend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            reads: AtomicUsize::new(0),
            healthy: AtomicBool::new(false),
            block: Mutex::new(None),
        })
    }
}
impl ProviderAuthBackend for Backend {
    fn snapshot(&self) -> Result<Vec<Value>, String> {
        let checked = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(vec![row(self.healthy.load(Ordering::SeqCst), checked)])
    }
    fn refresh(&self, _provider: &str) -> Result<Value, String> {
        if let Some((started, release)) = self.block.lock().unwrap().take() {
            started.send(()).unwrap();
            release.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        self.healthy.store(true, Ordering::SeqCst);
        Ok(row(true, 100))
    }
}
async fn recv(ws: &mut Ws) -> Value {
    let frame = tokio::time::timeout(Duration::from_secs(4), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match frame {
        Message::Text(text) => serde_json::from_str(&text).unwrap(),
        other => panic!("unexpected {other:?}"),
    }
}
async fn send(ws: &mut Ws, id: u64, method: &str, params: Value) {
    ws.send(Message::Text(
        json!({"jsonrpc":"2.0","id":id,"method":method,"params":params})
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
}
async fn reply(ws: &mut Ws, id: u64) -> Value {
    loop {
        let frame = recv(ws).await;
        if frame["id"] == id {
            return frame;
        }
    }
}
async fn connect(addr: std::net::SocketAddr) -> Ws {
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    assert_eq!(recv(&mut ws).await["params"]["type"], "gateway.ready");
    ws
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn provider_auth_monitor_is_shared_ignores_timestamps_and_stops_when_unsubscribed() {
    let backend = Backend::new();
    let state = AppState::with_echo()
        .with_profile("alpha")
        .with_provider_auth_backend(backend.clone());
    let (addr, server) = serve_with_bridge::<hermes_desktop_bridge::SystemClock>(
        state,
        "127.0.0.1:0".parse().unwrap(),
        None,
    )
    .await
    .unwrap();
    let mut first = connect(addr).await;
    let mut second = connect(addr).await;
    let mut stranger = connect(addr).await;
    send(&mut first, 1, "provider.auth.status", json!({})).await;
    assert!(reply(&mut first, 1).await.get("result").is_some());
    send(&mut second, 2, "provider.auth.status", json!({})).await;
    assert!(reply(&mut second, 2).await.get("result").is_some());
    tokio::time::sleep(Duration::from_millis(2250)).await;
    assert_eq!(
        backend.reads.load(Ordering::SeqCst),
        3,
        "one shared poll, not one per socket"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(100), first.next())
            .await
            .is_err()
    );
    backend.healthy.store(true, Ordering::SeqCst);
    for ws in [&mut first, &mut second] {
        let event = recv(ws).await;
        assert_eq!(event["params"]["type"], "provider.auth.changed");
        assert_eq!(event["params"]["payload"]["status"], "healthy");
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(100), stranger.next())
            .await
            .is_err()
    );
    first.close(None).await.unwrap();
    second.close(None).await.unwrap();
    tokio::time::sleep(Duration::from_millis(150)).await;
    let stopped = backend.reads.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(2200)).await;
    assert_eq!(backend.reads.load(Ordering::SeqCst), stopped);
    stranger.close(None).await.unwrap();
    server.abort();
}
#[tokio::test(flavor = "current_thread")]
async fn provider_auth_refresh_cannot_block_ping_on_the_same_connection() {
    let backend = Backend::new();
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *backend.block.lock().unwrap() = Some((started_tx, release_rx));
    let state = AppState::with_echo()
        .with_profile("alpha")
        .with_provider_auth_backend(backend);
    let (addr, server) = serve_with_bridge::<hermes_desktop_bridge::SystemClock>(
        state,
        "127.0.0.1:0".parse().unwrap(),
        None,
    )
    .await
    .unwrap();
    let mut ws = connect(addr).await;
    send(
        &mut ws,
        1,
        "provider.auth.refresh",
        json!({"provider":"nous"}),
    )
    .await;
    tokio::task::spawn_blocking(move || started_rx.recv_timeout(Duration::from_secs(2)).unwrap())
        .await
        .unwrap();
    send(&mut ws, 2, "gateway.ping", json!({})).await;
    let ping = tokio::time::timeout(Duration::from_millis(500), reply(&mut ws, 2))
        .await
        .expect("gateway ping stays responsive during refresh");
    assert_eq!(ping["result"]["ok"], true);
    // A slow provider must not consume the entire blocking worker pool.
    for id in 3..=10 {
        send(&mut ws, id, "provider.auth.status", json!({})).await;
    }
    let overflow = tokio::time::timeout(Duration::from_secs(2), reply(&mut ws, 10))
        .await
        .expect("excess health calls fail promptly");
    assert_eq!(overflow["error"]["code"], 5410);
    release_tx.send(()).unwrap();
    assert_eq!(
        reply(&mut ws, 1).await["result"]["health"]["status"],
        "healthy"
    );
    ws.close(None).await.unwrap();
    server.abort();
}
