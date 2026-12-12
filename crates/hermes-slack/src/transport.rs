//! Injectable Slack transport.
//!
//! [`SlackTransport`] is the seam between the adapter logic and the wire:
//! `chat.postMessage` API calls, Socket Mode connection opening, socket
//! dialing, and guarded media fetches. Production uses [`HttpTransport`]
//! (reqwest + tokio-tungstenite). Tests use [`FakeTransport`], an in-memory
//! fake with scripted replies and recorded calls — no network, no ports.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use url::Url;

use crate::ssrf;

/// Wire-level failure. The adapter maps these to `AdapterError` values;
/// `message` must never embed a token.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TransportError {
    /// Slack API returned `ok: false` (or an HTTP error body) with this
    /// structured `error` code, e.g. `invalid_blocks`.
    #[error("slack api error: {0}")]
    Api(String),
    /// Network / TLS / websocket failure.
    #[error("transport io error: {0}")]
    Io(String),
    /// Socket already closed.
    #[error("socket closed")]
    Closed,
    /// Undecodable provider payload.
    #[error("malformed transport payload: {0}")]
    Malformed(String),
}

impl TransportError {
    pub fn is_block_payload_rejection(&self) -> bool {
        match self {
            TransportError::Api(code) => {
                matches!(
                    code.as_str(),
                    "invalid_blocks" | "msg_too_long" | "too_many_blocks"
                )
            }
            _ => false,
        }
    }
}

/// One Socket Mode websocket, text-frame oriented (`&self` so the receive
/// loop and the ack sender can share it).
#[async_trait]
pub trait SocketStream: Send + Sync {
    async fn send_text(&self, text: &str) -> Result<(), TransportError>;
    /// Next text frame, or `None` when the socket has ended.
    async fn recv_text(&self) -> Option<String>;
    async fn close(&self) -> Result<(), TransportError>;
}

/// Everything the adapter needs from the network.
#[async_trait]
pub trait SlackTransport: Send + Sync {
    /// `chat.postMessage`; returns the sent message `ts`.
    async fn post_message(&self, payload: &Value) -> Result<String, TransportError>;
    /// Generic Web API call (`chat.update`, `conversations.info`,
    /// `files.getUploadURLExternal`, …); returns the decoded body on
    /// `ok: true`. Default: named refusal so minimal transports keep
    /// compiling.
    async fn api_call(&self, method: &str, _payload: &Value) -> Result<Value, TransportError> {
        Err(TransportError::Api(format!(
            "api_call unsupported: {method}"
        )))
    }
    /// PUT raw bytes at a pre-signed upload URL (Slack external
    /// upload flow). Default: named refusal.
    async fn put_bytes(&self, _url: &str, _bytes: &[u8]) -> Result<(), TransportError> {
        Err(TransportError::Api("put_bytes unsupported".to_owned()))
    }
    /// `apps.connections.open`; returns the Socket Mode websocket URL.
    async fn open_socket_url(&self) -> Result<String, TransportError>;
    /// Dial a Socket Mode websocket URL.
    async fn dial_socket(&self, url: &str) -> Result<Arc<dyn SocketStream>, TransportError>;
    /// GET bytes. Implementations must run the SSRF guard before fetching;
    /// the adapter also guards, so a transport can never be a bypass.
    async fn fetch_bytes(&self, url: &Url) -> Result<Vec<u8>, TransportError>;
}

// ---------------------------------------------------------------------------
// Production transport
// ---------------------------------------------------------------------------

/// Real transport: reqwest for the Web API, tokio-tungstenite for Socket
/// Mode. Tokens are held only to build `Authorization` headers and are
/// never logged or included in error strings.
pub struct HttpTransport {
    bot_token: String,
    app_token: String,
    client: reqwest::Client,
}

impl HttpTransport {
    pub fn new(bot_token: String, app_token: String) -> Self {
        Self {
            bot_token,
            app_token,
            client: reqwest::Client::new(),
        }
    }
}

const API_BASE: &str = "https://slack.com/api";

#[async_trait]
impl SlackTransport for HttpTransport {
    async fn api_call(&self, method: &str, payload: &Value) -> Result<Value, TransportError> {
        let url = format!("{API_BASE}/{method}");
        let resp = self
            .client
            .post(&url)
            .bearer_auth(&self.bot_token)
            .json(payload)
            .send()
            .await
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let body: Value = resp
            .json()
            .await
            .map_err(|e| TransportError::Malformed(e.to_string()))?;
        if body.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(body)
        } else {
            Err(TransportError::Api(slack_error_code(&body)))
        }
    }

    async fn put_bytes(&self, url: &str, bytes: &[u8]) -> Result<(), TransportError> {
        // Pre-signed Slack upload URL: no Authorization header (the
        // URL itself is the capability); never log the URL.
        let resp = self
            .client
            .put(url)
            .header("Content-Type", "application/octet-stream")
            .body(bytes.to_vec())
            .send()
            .await
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let status = resp.status();
        if status.is_success() {
            Ok(())
        } else {
            Err(TransportError::Api(format!("upload http status {status}")))
        }
    }

    async fn post_message(&self, payload: &Value) -> Result<String, TransportError> {
        let resp = self
            .client
            .post("https://slack.com/api/chat.postMessage")
            .bearer_auth(&self.bot_token)
            .json(payload)
            .send()
            .await
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let body: Value = resp
            .json()
            .await
            .map_err(|e| TransportError::Malformed(e.to_string()))?;
        slack_api_ts(&body)
    }

    async fn open_socket_url(&self) -> Result<String, TransportError> {
        let resp = self
            .client
            .post("https://slack.com/api/apps.connections.open")
            .bearer_auth(&self.app_token)
            .send()
            .await
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let body: Value = resp
            .json()
            .await
            .map_err(|e| TransportError::Malformed(e.to_string()))?;
        if body.get("ok").and_then(Value::as_bool) == Some(true) {
            body.get("url")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .ok_or_else(|| TransportError::Malformed("missing url".into()))
        } else {
            Err(TransportError::Api(slack_error_code(&body)))
        }
    }

    async fn dial_socket(&self, url: &str) -> Result<Arc<dyn SocketStream>, TransportError> {
        use futures::StreamExt;
        let (ws, _resp) = tokio_tungstenite::connect_async(url)
            .await
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let (sink, stream) = ws.split();
        Ok(Arc::new(TungsteniteSocketStream {
            sink: AsyncMutex::new(Box::pin(sink)),
            stream: AsyncMutex::new(Box::pin(stream)),
        }))
    }

    async fn fetch_bytes(&self, url: &Url) -> Result<Vec<u8>, TransportError> {
        // Guard again at the transport boundary: defense in depth.
        ssrf::assert_safe_media_url(url.as_str())
            .map_err(|e| TransportError::Api(format!("unsafe media url: {e}")))?;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| TransportError::Io(e.to_string()))?;
        let mut current = url.clone();
        for _hop in 0..=3 {
            let resp = client
                .get(current.clone())
                .send()
                .await
                .map_err(|e| TransportError::Io(e.to_string()))?;
            let status = resp.status();
            if status.is_redirection() {
                let location = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| TransportError::Api("redirect without location".into()))?;
                let next = current
                    .join(location)
                    .map_err(|e| TransportError::Malformed(e.to_string()))?;
                ssrf::assert_safe_media_url(next.as_str())
                    .map_err(|e| TransportError::Api(format!("unsafe redirect: {e}")))?;
                current = next;
                continue;
            }
            if !status.is_success() {
                return Err(TransportError::Api(format!("http status {status}")));
            }
            let bytes = resp
                .bytes()
                .await
                .map_err(|e| TransportError::Io(e.to_string()))?;
            return Ok(bytes.to_vec());
        }
        Err(TransportError::Api("too many redirects".into()))
    }
}

fn slack_error_code(body: &Value) -> String {
    body.get("error")
        .and_then(Value::as_str)
        .unwrap_or("unknown_error")
        .to_owned()
}

fn slack_api_ts(body: &Value) -> Result<String, TransportError> {
    if body.get("ok").and_then(Value::as_bool) == Some(true) {
        body.get("ts")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .ok_or_else(|| TransportError::Malformed("missing ts".into()))
    } else {
        Err(TransportError::Api(slack_error_code(body)))
    }
}

type WsMessage = tokio_tungstenite::tungstenite::protocol::Message;
type WsSink = dyn futures::Sink<WsMessage, Error = tokio_tungstenite::tungstenite::Error> + Send;
type WsStream =
    dyn futures::Stream<Item = Result<WsMessage, tokio_tungstenite::tungstenite::Error>> + Send;

struct TungsteniteSocketStream {
    sink: AsyncMutex<std::pin::Pin<Box<WsSink>>>,
    stream: AsyncMutex<std::pin::Pin<Box<WsStream>>>,
}

#[async_trait]
impl SocketStream for TungsteniteSocketStream {
    async fn send_text(&self, text: &str) -> Result<(), TransportError> {
        use futures::SinkExt;
        let mut sink = self.sink.lock().await;
        sink.send(tokio_tungstenite::tungstenite::protocol::Message::Text(
            text.to_owned().into(),
        ))
        .await
        .map_err(|e| TransportError::Io(e.to_string()))
    }

    async fn recv_text(&self) -> Option<String> {
        use futures::StreamExt;
        let mut stream = self.stream.lock().await;
        loop {
            match stream.next().await {
                Some(Ok(tokio_tungstenite::tungstenite::protocol::Message::Text(text))) => {
                    return Some(text.to_string());
                }
                Some(Ok(tokio_tungstenite::tungstenite::protocol::Message::Ping(_))) => {
                    continue; // tungstenite auto-pongs on poll; activity only
                }
                Some(Ok(_)) => continue,
                Some(Err(_)) | None => return None,
            }
        }
    }

    async fn close(&self) -> Result<(), TransportError> {
        use futures::SinkExt;
        let mut sink = self.sink.lock().await;
        let _ = sink
            .send(tokio_tungstenite::tungstenite::protocol::Message::Close(
                None,
            ))
            .await;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fake in-memory transport (tests, gateway simulations)
// ---------------------------------------------------------------------------

struct FakeSocketState {
    to_adapter: AsyncMutex<mpsc::Receiver<String>>,
    from_adapter: mpsc::Sender<String>,
    sent: Arc<Mutex<Vec<String>>>,
    closed: Arc<AtomicBool>,
}

struct FakeSocketStream {
    state: Arc<FakeSocketState>,
}

#[async_trait]
impl SocketStream for FakeSocketStream {
    async fn send_text(&self, text: &str) -> Result<(), TransportError> {
        if self.state.closed.load(Ordering::SeqCst) {
            return Err(TransportError::Closed);
        }
        self.state
            .sent
            .lock()
            .expect("fake sent lock")
            .push(text.to_owned());
        let _ = self.state.from_adapter.try_send(text.to_owned());
        Ok(())
    }

    async fn recv_text(&self) -> Option<String> {
        let mut rx = self.state.to_adapter.lock().await;
        rx.recv().await
    }

    async fn close(&self) -> Result<(), TransportError> {
        self.state.closed.store(true, Ordering::SeqCst);
        Ok(())
    }
}

type FakeChannelPair = (mpsc::Sender<String>, mpsc::Receiver<String>);

/// Scriptable in-memory [`SlackTransport`]. Records every post, socket
/// frame, and fetch so tests can assert on behaviour without any network.
type ApiCallLog = Vec<(String, Value)>;
type PutCallLog = Vec<(String, Vec<u8>)>;

pub struct FakeTransport {
    posted: Arc<Mutex<Vec<Value>>>,
    post_script: Arc<Mutex<VecDeque<Result<String, TransportError>>>>,
    api_calls: Arc<Mutex<ApiCallLog>>,
    api_script: Arc<Mutex<VecDeque<Result<Value, TransportError>>>>,
    put_calls: Arc<Mutex<PutCallLog>>,
    post_counter: Arc<AtomicUsize>,
    sent_frames: Arc<Mutex<Vec<String>>>,
    socket_closed: Arc<AtomicBool>,
    fetch_calls: Arc<Mutex<Vec<String>>>,
    fetch_result: Arc<Mutex<Result<Vec<u8>, TransportError>>>,
    socket_url: String,
    /// Live (sender, receiver) pair feeding the next dialed socket.
    inbound_pair: Arc<Mutex<Option<FakeChannelPair>>>,
    /// Sender of the currently dialed socket, once dialed.
    live_tx: Arc<Mutex<Option<mpsc::Sender<String>>>>,
}

impl Default for FakeTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl FakeTransport {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel::<String>(64);
        Self {
            posted: Arc::new(Mutex::new(Vec::new())),
            post_script: Arc::new(Mutex::new(VecDeque::new())),
            api_calls: Arc::new(Mutex::new(Vec::new())),
            api_script: Arc::new(Mutex::new(VecDeque::new())),
            put_calls: Arc::new(Mutex::new(Vec::new())),
            post_counter: Arc::new(AtomicUsize::new(0)),
            sent_frames: Arc::new(Mutex::new(Vec::new())),
            socket_closed: Arc::new(AtomicBool::new(false)),
            fetch_calls: Arc::new(Mutex::new(Vec::new())),
            fetch_result: Arc::new(Mutex::new(Ok(Vec::new()))),
            socket_url: "wss://fake.slack.test/socket".to_owned(),
            inbound_pair: Arc::new(Mutex::new(Some((tx, rx)))),
            live_tx: Arc::new(Mutex::new(None)),
        }
    }

    /// Queue the result of the next `post_message` call (FIFO). Unscripted
    /// calls succeed with a synthetic increasing `ts`.
    pub fn queue_post_result(&self, result: Result<String, TransportError>) {
        self.post_script
            .lock()
            .expect("post script lock")
            .push_back(result);
    }

    pub fn set_fetch_result(&self, result: Result<Vec<u8>, TransportError>) {
        *self.fetch_result.lock().expect("fetch result lock") = result;
    }

    /// Push one raw frame as if it arrived over the socket. Works before
    /// dialing (the frame waits in the channel) and after a redial.
    pub fn push_socket_frame(&self, frame: impl Into<String>) {
        let frame = frame.into();
        if let Some(tx) = self.live_tx.lock().expect("live tx lock").as_ref() {
            let _ = tx.try_send(frame);
            return;
        }
        let mut guard = self.inbound_pair.lock().expect("inbound pair lock");
        if guard.is_none() {
            *guard = Some(mpsc::channel::<String>(64));
        }
        if let Some((tx, _rx)) = guard.as_ref() {
            let _ = tx.try_send(frame);
        }
    }

    pub fn posted_payloads(&self) -> Vec<Value> {
        self.posted.lock().expect("posted lock").clone()
    }

    /// Queue the result of the next `api_call` (FIFO). Unscripted
    /// calls succeed with `{"ok":true}`.
    pub fn queue_api_result(&self, result: Result<Value, TransportError>) {
        self.api_script
            .lock()
            .expect("api script lock")
            .push_back(result);
    }

    pub fn api_calls(&self) -> ApiCallLog {
        self.api_calls.lock().expect("api calls lock").clone()
    }

    pub fn put_calls(&self) -> PutCallLog {
        self.put_calls.lock().expect("put calls lock").clone()
    }

    pub fn sent_frames(&self) -> Vec<String> {
        self.sent_frames.lock().expect("sent lock").clone()
    }

    pub fn socket_closed(&self) -> bool {
        self.socket_closed.load(Ordering::SeqCst)
    }

    pub fn fetch_calls(&self) -> Vec<String> {
        self.fetch_calls.lock().expect("fetch lock").clone()
    }
}

#[async_trait]
impl SlackTransport for FakeTransport {
    async fn api_call(&self, method: &str, payload: &Value) -> Result<Value, TransportError> {
        self.api_calls
            .lock()
            .expect("api calls lock")
            .push((method.to_owned(), payload.clone()));
        if let Some(result) = self.api_script.lock().expect("api script lock").pop_front() {
            return result;
        }
        Ok(serde_json::json!({"ok": true}))
    }

    async fn put_bytes(&self, url: &str, bytes: &[u8]) -> Result<(), TransportError> {
        self.put_calls
            .lock()
            .expect("put calls lock")
            .push((url.to_owned(), bytes.to_vec()));
        Ok(())
    }

    async fn post_message(&self, payload: &Value) -> Result<String, TransportError> {
        self.posted
            .lock()
            .expect("posted lock")
            .push(payload.clone());
        if let Some(result) = self.post_script.lock().expect("script lock").pop_front() {
            return result;
        }
        let n = self.post_counter.fetch_add(1, Ordering::SeqCst);
        Ok(format!("1700000000.{n:06}"))
    }

    async fn open_socket_url(&self) -> Result<String, TransportError> {
        Ok(self.socket_url.clone())
    }

    async fn dial_socket(&self, _url: &str) -> Result<Arc<dyn SocketStream>, TransportError> {
        let (tx, rx) = {
            let mut guard = self.inbound_pair.lock().expect("inbound pair lock");
            if guard.is_none() {
                *guard = Some(mpsc::channel::<String>(64));
            }
            guard.take().ok_or(TransportError::Closed)?
        };
        *self.live_tx.lock().expect("live tx lock") = Some(tx);
        // Re-seed the pair so pushes after a close buffer for the NEXT dial.
        {
            let mut guard = self.inbound_pair.lock().expect("inbound pair lock");
            if guard.is_none() {
                *guard = Some(mpsc::channel::<String>(64));
            }
        }
        // The from-adapter side is a sink we only record; keep a sender alive
        // in the state so send_text mirrors into sent_frames.
        let (sink_tx, _sink_rx) = mpsc::channel::<String>(64);
        let state = Arc::new(FakeSocketState {
            to_adapter: AsyncMutex::new(rx),
            from_adapter: sink_tx,
            sent: Arc::clone(&self.sent_frames),
            closed: Arc::clone(&self.socket_closed),
        });
        Ok(Arc::new(FakeSocketStream { state }))
    }

    async fn fetch_bytes(&self, url: &Url) -> Result<Vec<u8>, TransportError> {
        self.fetch_calls
            .lock()
            .expect("fetch lock")
            .push(url.as_str().to_owned());
        self.fetch_result.lock().expect("fetch result lock").clone()
    }
}
