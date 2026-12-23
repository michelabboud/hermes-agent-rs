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
    /// GET a token-bearing private Slack file (`url_private[_download]`)
    /// with bearer auth, capped at `max` bytes. The URL must already
    /// have passed [`ssrf::assert_safe_slack_file_url`]; every manual
    /// redirect is revalidated the same way before it is followed, so
    /// the token never leaves the Slack CDN. Default: named refusal so
    /// minimal transports keep compiling.
    async fn fetch_private_file(&self, _url: &Url, _max: usize) -> Result<Vec<u8>, TransportError> {
        Err(TransportError::Api(
            "fetch_private_file unsupported".to_owned(),
        ))
    }
}

/// Hard upper bound on one private file download: the stream never
/// keeps more than this, even when the caller allows more (mirrors the
/// Python 20 MiB document cap).
pub const MAX_PRIVATE_FILE_BYTES: usize = 20 * 1024 * 1024;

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

/// Socket Mode websocket hosts Slack may return from
/// `apps.connections.open`. Anything else is rejected before dialing;
/// frame URLs are secret-bearing, so the rejection is a fixed error
/// that never echoes the URL.
const PINNED_SOCKET_HOSTS: &[&str] = &["wss-primary.slack.com", "wss-backup.slack.com"];

/// Bound on authenticated transport round trips (`auth.test`,
/// `apps.connections.open`, socket dial, hello wait). Timeouts are
/// reported distinctly from closures so the lifecycle can back off
/// instead of failing.
const TRANSPORT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Validate a Socket Mode URL before dialing: `wss` on a pinned host.
/// Fixed error, never echoes the secret-bearing URL.
pub(crate) fn validate_socket_url(url: &str) -> Result<(), TransportError> {
    let parsed =
        Url::parse(url).map_err(|_| TransportError::Malformed("socket url rejected".into()))?;
    if parsed.scheme() != "wss" {
        return Err(TransportError::Malformed("socket url rejected".into()));
    }
    let host = parsed.host_str().unwrap_or("");
    if !PINNED_SOCKET_HOSTS.contains(&host) {
        return Err(TransportError::Malformed("socket url rejected".into()));
    }
    Ok(())
}

impl HttpTransport {
    /// POST with a fixed 30 s bound. Raw reqwest errors can carry the
    /// request URL, so they map to fixed messages: timeouts distinctly
    /// from other I/O failures.
    async fn post_json(
        &self,
        url: &str,
        token: &str,
        payload: Option<&Value>,
    ) -> Result<Value, TransportError> {
        let mut req = self.client.post(url).bearer_auth(token);
        if let Some(payload) = payload {
            req = req.json(payload);
        }
        let resp = tokio::time::timeout(TRANSPORT_TIMEOUT, req.send())
            .await
            .map_err(|_| TransportError::Io("transport timeout".into()))?
            .map_err(|_| TransportError::Io("transport io error".into()))?;
        resp.json()
            .await
            .map_err(|_| TransportError::Malformed("malformed transport payload".into()))
    }
}

#[async_trait]
impl SlackTransport for HttpTransport {
    async fn api_call(&self, method: &str, payload: &Value) -> Result<Value, TransportError> {
        let url = format!("{API_BASE}/{method}");
        let body = self.post_json(&url, &self.bot_token, Some(payload)).await?;
        if body.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(body)
        } else {
            Err(TransportError::Api(slack_error_code(&body)))
        }
    }

    async fn put_bytes(&self, url: &str, bytes: &[u8]) -> Result<(), TransportError> {
        // Pre-signed Slack upload URL: no Authorization header (the
        // URL itself is the capability); never log the URL.
        let resp = tokio::time::timeout(
            TRANSPORT_TIMEOUT,
            self.client
                .put(url)
                .header("Content-Type", "application/octet-stream")
                .body(bytes.to_vec())
                .send(),
        )
        .await
        .map_err(|_| TransportError::Io("transport timeout".into()))?
        .map_err(|_| TransportError::Io("transport io error".into()))?;
        let status = resp.status();
        if status.is_success() {
            Ok(())
        } else {
            Err(TransportError::Api(format!("upload http status {status}")))
        }
    }

    async fn post_message(&self, payload: &Value) -> Result<String, TransportError> {
        let body = self
            .post_json(
                "https://slack.com/api/chat.postMessage",
                &self.bot_token,
                Some(payload),
            )
            .await?;
        slack_api_ts(&body)
    }

    async fn open_socket_url(&self) -> Result<String, TransportError> {
        let body = self
            .post_json(
                "https://slack.com/api/apps.connections.open",
                &self.app_token,
                None,
            )
            .await?;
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
        validate_socket_url(url)?;
        let url_owned = url.to_owned();
        let (ws, _resp) = tokio::time::timeout(
            TRANSPORT_TIMEOUT,
            tokio_tungstenite::connect_async(url_owned),
        )
        .await
        .map_err(|_| TransportError::Io("socket dial timeout".into()))?
        .map_err(|_| TransportError::Io("socket dial failed".into()))?;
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
            .map_err(|_| TransportError::Io("transport io error".into()))?;
        let mut current = url.clone();
        for _hop in 0..=3 {
            let resp = tokio::time::timeout(TRANSPORT_TIMEOUT, client.get(current.clone()).send())
                .await
                .map_err(|_| TransportError::Io("transport timeout".into()))?
                .map_err(|_| TransportError::Io("transport io error".into()))?;
            let status = resp.status();
            if status.is_redirection() {
                let location = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| TransportError::Api("redirect without location".into()))?;
                let next = current
                    .join(location)
                    .map_err(|_| TransportError::Malformed("malformed redirect".into()))?;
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
                .map_err(|_| TransportError::Io("transport io error".into()))?;
            return Ok(bytes.to_vec());
        }
        Err(TransportError::Api("too many redirects".into()))
    }

    async fn fetch_private_file(&self, url: &Url, max: usize) -> Result<Vec<u8>, TransportError> {
        // Validate the start before any credential leaves the process:
        // the bot token is only ever sent to URLs passing this check.
        let start = ssrf::assert_safe_slack_file_url(url.as_str())
            .map_err(|_| TransportError::Api("unsafe slack file url".into()))?;
        let limit = max.min(MAX_PRIVATE_FILE_BYTES);
        if limit == 0 {
            return Err(TransportError::Api("private file over cap".into()));
        }
        // Separate no-redirect client: authorized bytes never flow
        // through the generic fetch, and every hop below is manual so
        // each redirect target is revalidated before it is fetched.
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| TransportError::Io("transport io error".into()))?;
        private_download(&client, &self.bot_token, &start, limit).await
    }
}

/// Bearer-authenticated GET of one Slack CDN file: `start` must already
/// have passed [`ssrf::assert_safe_slack_file_url`] (the production
/// entry point validates; tests pass a pre-validated loopback URL).
/// Follows at most three manual redirects, revalidating every target
/// the same way before fetching it — a foreign target is refused before
/// any second request — rejects HTML bodies and caps the stream at
/// `limit` bytes. Error strings are fixed and carry no URL text.
pub(crate) async fn private_download(
    client: &reqwest::Client,
    token: &str,
    start: &Url,
    limit: usize,
) -> Result<Vec<u8>, TransportError> {
    if limit == 0 {
        return Err(TransportError::Api("private file over cap".into()));
    }
    let mut current = start.clone();
    let mut redirects: usize = 0;
    loop {
        let resp = tokio::time::timeout(
            TRANSPORT_TIMEOUT,
            client.get(current.clone()).bearer_auth(token).send(),
        )
        .await
        .map_err(|_| TransportError::Io("transport timeout".into()))?
        .map_err(|_| TransportError::Io("transport io error".into()))?;
        let status = resp.status();
        if status.is_redirection() {
            let location = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| TransportError::Api("redirect without location".into()))?;
            let next = current
                .join(location)
                .map_err(|_| TransportError::Malformed("malformed redirect".into()))?;
            // Revalidate before following: the token stays on the CDN.
            ssrf::assert_safe_slack_file_url(next.as_str())
                .map_err(|_| TransportError::Api("private file redirect rejected".into()))?;
            // At most three redirects are followed; a fourth redirect
            // target is refused without fetching it.
            if redirects >= 3 {
                return Err(TransportError::Api(
                    "too many private file redirects".into(),
                ));
            }
            redirects += 1;
            current = next;
            continue;
        }
        if !status.is_success() {
            return Err(TransportError::Api("private file unavailable".into()));
        }
        if resp
            .content_length()
            .is_some_and(|announced| announced > limit as u64)
        {
            return Err(TransportError::Api("private file over cap".into()));
        }
        let html = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let mime = html.split(';').next().unwrap_or("").trim();
        if mime.eq_ignore_ascii_case("text/html") {
            return Err(TransportError::Api("private file login required".into()));
        }
        let declared = resp.content_length();
        let initial = declared
            .and_then(|len| usize::try_from(len).ok())
            .unwrap_or(0)
            .min(limit);
        let mut bytes: Vec<u8> = Vec::with_capacity(initial);
        let mut resp = resp;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|_| TransportError::Io("transport io error".into()))?
        {
            let total = bytes
                .len()
                .checked_add(chunk.len())
                .ok_or_else(|| TransportError::Api("private file over cap".into()))?;
            if total > limit {
                return Err(TransportError::Api("private file over cap".into()));
            }
            bytes.extend_from_slice(&chunk);
        }
        return Ok(bytes);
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
                // Surface keepalives as JSON markers so the adapter can
                // touch its activity clock on ping/pong as well as on
                // JSON frames (tungstenite still auto-pongs underneath).
                Some(Ok(tokio_tungstenite::tungstenite::protocol::Message::Ping(_))) => {
                    return Some("{\"type\":\"ping\"}".to_owned());
                }
                Some(Ok(tokio_tungstenite::tungstenite::protocol::Message::Pong(_))) => {
                    return Some("{\"type\":\"pong\"}".to_owned());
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
    /// Per-socket gate: only this socket's own close fails its sends,
    /// so a redialed socket stays usable after the old one closed.
    closed: Arc<AtomicBool>,
    /// Shared legacy flag: any close marks it (shutdown proofs).
    shared_closed: Arc<AtomicBool>,
    close_count: Arc<AtomicUsize>,
    events: Arc<Mutex<Vec<String>>>,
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
        self.state.shared_closed.store(true, Ordering::SeqCst);
        self.state.close_count.fetch_add(1, Ordering::SeqCst);
        self.state
            .events
            .lock()
            .expect("events lock")
            .push("close".to_owned());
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
    close_count: Arc<AtomicUsize>,
    open_count: Arc<AtomicUsize>,
    dial_urls: Arc<Mutex<Vec<String>>>,
    events: Arc<Mutex<Vec<String>>>,
    fetch_calls: Arc<Mutex<Vec<String>>>,
    fetch_result: Arc<Mutex<Result<Vec<u8>, TransportError>>>,
    private_fetch_calls: Arc<Mutex<Vec<(String, usize)>>>,
    private_fetch_result: Arc<Mutex<Result<Vec<u8>, TransportError>>>,
    socket_url: Arc<Mutex<String>>,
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
            close_count: Arc::new(AtomicUsize::new(0)),
            open_count: Arc::new(AtomicUsize::new(0)),
            dial_urls: Arc::new(Mutex::new(Vec::new())),
            events: Arc::new(Mutex::new(Vec::new())),
            fetch_calls: Arc::new(Mutex::new(Vec::new())),
            fetch_result: Arc::new(Mutex::new(Ok(Vec::new()))),
            private_fetch_calls: Arc::new(Mutex::new(Vec::new())),
            private_fetch_result: Arc::new(Mutex::new(Err(TransportError::Api(
                "fetch_private_file unsupported".to_owned(),
            )))),
            // Pinned-host default so the managed lifecycle's `wss`
            // allowlist accepts the fake URL without special-casing.
            socket_url: Arc::new(Mutex::new(
                "wss://wss-primary.slack.com/link/?ticket=fake".to_owned(),
            )),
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

    /// Replace the URL returned by the next `open_socket_url` (each
    /// redial opens a fresh URL; tests observe the new address).
    pub fn set_socket_url(&self, url: &str) {
        *self.socket_url.lock().expect("socket url lock") = url.to_owned();
    }

    /// How many times `open_socket_url` was called.
    pub fn open_count(&self) -> usize {
        self.open_count.load(Ordering::SeqCst)
    }

    /// Every URL passed to `dial_socket`, in order.
    pub fn dial_urls(&self) -> Vec<String> {
        self.dial_urls.lock().expect("dial urls lock").clone()
    }

    /// How many times any fake socket was closed (per-socket closes;
    /// the shared `socket_closed` flag stays for legacy callers).
    pub fn close_count(&self) -> usize {
        self.close_count.load(Ordering::SeqCst)
    }

    /// Ordered connection events (`open`, `dial`, `close`) proving,
    /// e.g., that the old socket closed before the redial.
    pub fn events(&self) -> Vec<String> {
        self.events.lock().expect("events lock").clone()
    }

    pub fn fetch_calls(&self) -> Vec<String> {
        self.fetch_calls.lock().expect("fetch lock").clone()
    }

    /// Queue the result of the next `fetch_private_file` call (URL and
    /// caller max are recorded). Unscripted calls refuse by name.
    pub fn set_private_fetch_result(&self, result: Result<Vec<u8>, TransportError>) {
        *self
            .private_fetch_result
            .lock()
            .expect("private fetch result lock") = result;
    }

    /// Every `(url, max)` passed to `fetch_private_file`, in order.
    pub fn private_fetch_calls(&self) -> Vec<(String, usize)> {
        self.private_fetch_calls
            .lock()
            .expect("private fetch lock")
            .clone()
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
        self.open_count.fetch_add(1, Ordering::SeqCst);
        self.events
            .lock()
            .expect("events lock")
            .push("open".to_owned());
        Ok(self.socket_url.lock().expect("socket url lock").clone())
    }

    async fn dial_socket(&self, url: &str) -> Result<Arc<dyn SocketStream>, TransportError> {
        self.dial_urls
            .lock()
            .expect("dial urls lock")
            .push(url.to_owned());
        self.events
            .lock()
            .expect("events lock")
            .push("dial".to_owned());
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
            closed: Arc::new(AtomicBool::new(false)),
            shared_closed: Arc::clone(&self.socket_closed),
            close_count: Arc::clone(&self.close_count),
            events: Arc::clone(&self.events),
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

    async fn fetch_private_file(&self, url: &Url, max: usize) -> Result<Vec<u8>, TransportError> {
        self.private_fetch_calls
            .lock()
            .expect("private fetch lock")
            .push((url.as_str().to_owned(), max));
        self.private_fetch_result
            .lock()
            .expect("private fetch result lock")
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Loopback HTTP/1.1 fixture answering one canned raw response per
    /// connection while counting every request it receives.
    struct Fixture {
        base: String,
        hits: Arc<AtomicUsize>,
    }

    impl Fixture {
        fn serve(responses: Vec<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let base = format!("http://{}", listener.local_addr().expect("addr"));
            let hits = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&hits);
            std::thread::spawn(move || {
                for response in responses {
                    let Ok((mut stream, _)) = listener.accept() else {
                        return;
                    };
                    seen.fetch_add(1, Ordering::SeqCst);
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut byte) {
                            Ok(0) => break,
                            Ok(_) => head.push(byte[0]),
                            Err(_) => break,
                        }
                    }
                    let _ = stream.write_all(&response);
                }
            });
            Self { base, hits }
        }

        fn client() -> reqwest::Client {
            reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(std::time::Duration::from_secs(5))
                .build()
                .expect("fixture client")
        }
    }

    fn http_response(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
        let mut raw =
            format!("HTTP/1.1 {status}\r\nConnection: close\r\n{headers}\r\n\r\n").into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    /// A Slack CDN start validates, and an off-CDN redirect target is
    /// refused before any second request reaches the wire.
    #[tokio::test]
    async fn slack_private_download_rejects_foreign_redirect() {
        // The start of the flow is a Slack CDN file URL.
        assert!(ssrf::is_slack_file_url(
            "https://files.slack.com/files-pri/T123-F456/img.png"
        ));

        // One canned 302 to a same-fixture path: the target is not a
        // Slack CDN URL, so the loop must refuse it with exactly one
        // request observed.
        let redirect = Fixture::serve(vec![http_response(
            "302 Found",
            "Location: /second\r\nContent-Length: 0",
            b"",
        )]);
        let start =
            Url::parse(&format!("{}/files-pri/T123-F456/img.png", redirect.base)).expect("url");
        let err = private_download(&Fixture::client(), "xoxb-test", &start, 1024)
            .await
            .expect_err("off-CDN redirect must be refused");
        match &err {
            TransportError::Api(message) => {
                assert!(
                    !message.contains("127.0.0.1"),
                    "refusal leaks the URL: {message}"
                );
            }
            other => panic!("expected Api refusal, got {other:?}"),
        }
        assert_eq!(
            redirect.hits.load(Ordering::SeqCst),
            1,
            "refusal must precede any second request"
        );
    }

    /// A 200 file body within cap downloads; HTML bodies and over-cap
    /// streams are refused without leaking the URL.
    #[tokio::test]
    async fn slack_private_download_caps_bytes_and_rejects_html() {
        let body = Fixture::serve(vec![http_response(
            "200 OK",
            "Content-Type: image/png\r\nContent-Length: 7",
            b"PNGDATA",
        )]);
        let start = Url::parse(&format!("{}/files-pri/T123-F456/img.png", body.base)).expect("url");
        let bytes = private_download(&Fixture::client(), "xoxb-test", &start, 1024)
            .await
            .expect("in-cap body downloads");
        assert_eq!(bytes, b"PNGDATA");

        let html = Fixture::serve(vec![http_response(
            "200 OK",
            "Content-Type: text/html; charset=utf-8\r\nContent-Length: 16",
            b"<html>login</html>",
        )]);
        let start = Url::parse(&format!("{}/files-pri/T-F/x", html.base)).expect("url");
        assert!(
            private_download(&Fixture::client(), "xoxb-test", &start, 1024)
                .await
                .is_err(),
            "HTML body must be refused"
        );

        let announced = Fixture::serve(vec![http_response(
            "200 OK",
            "Content-Type: application/octet-stream\r\nContent-Length: 4096",
            b"tiny",
        )]);
        let start = Url::parse(&format!("{}/files-pri/T-F/x", announced.base)).expect("url");
        assert!(
            private_download(&Fixture::client(), "xoxb-test", &start, 16)
                .await
                .is_err(),
            "announced over-cap body must be refused"
        );
    }
}
