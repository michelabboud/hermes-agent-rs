//! `SlackAdapter`: Socket Mode receive loop + `chat.postMessage` send,
//! implementing the frozen F3a `hermes_gateway::PlatformAdapter` trait.
//!
//! Shutdown is cancel-before-close, mirroring Python's
//! `_stop_socket_mode_handler`: the receive/ack loop is cancelled and
//! awaited first (bounded by the 15 s [`SHUTDOWN_WATCHDOG`]), and only
//! then is the socket closed — closing first would let a dead client's
//! reconnect loop respawn underneath us. `next_inbound` yields `None`
//! once the inbound channel closes at shutdown.

use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_gateway::{
    AdapterCapabilities, AdapterError, ChatInfo, Event, InboundMessage, Limits, MediaMessage,
    MediaSource, OutboundMessage, PlatformAdapter, ReceiptId, Route,
};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::block_kit::{MAX_MESSAGE_LENGTH, chunk_text, post_message_payload};
use crate::normalize::{
    ack_payload, event_callback_payload, extract_envelope_id, normalize_envelope,
    normalize_rich_message, thread_ts_of,
};
use crate::ssrf;
use crate::transport::{SlackTransport, SocketStream, TransportError};
use crate::watermark::ThreadWatermarks;

pub const PLATFORM: &str = "slack";

/// Watchdog poll interval (Python polls every 15 s).
pub const WATCHDOG_INTERVAL: Duration = Duration::from_secs(15);
/// Silence after which the socket is considered stale (Python grace:
/// `max(60 s, 2 * ping_interval)`).
pub const STALE_AFTER: Duration = Duration::from_secs(60);
/// Bound on awaiting loop cancellation during shutdown before aborting.
pub const SHUTDOWN_WATCHDOG: Duration = Duration::from_secs(15);

const INBOUND_CAPACITY: usize = 256;
const RICH_CAPACITY: usize = 256;
const TOUCHED_CAPACITY: usize = 5_000;

/// Slack delivery mode of one live installation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlackMode {
    /// Socket Mode websocket (default transport).
    Socket,
    /// Signed Events API HTTP delivery.
    Events,
}

/// Live routing configuration for one Slack installation. Defaults
/// (applied by the factory, Plan 02 G3): `require_mention`,
/// `reply_in_thread` and `dm_top_level_threads_as_sessions` are
/// `true`; every other flag is `false` and every list is empty.
#[derive(Clone, Debug)]
pub struct SlackLive {
    pub mode: SlackMode,
    pub team: String,
    pub checkpoint: PathBuf,
    pub require_mention: bool,
    pub thread_require_mention: bool,
    pub strict_mention: bool,
    pub ignore_other_user_mentions: bool,
    pub thread_followup_silence: bool,
    pub disable_dms: bool,
    pub reply_in_thread: bool,
    pub dm_top_level_threads_as_sessions: bool,
    pub allowed_channels: Vec<String>,
    pub ignored_channels: Vec<String>,
    pub free_response_channels: Vec<String>,
    pub require_mention_channels: Vec<String>,
    pub commands: Vec<String>,
}

/// Bounded set of `(channel, thread root)` pairs the bot has
/// addressed or replied in. Follow-ups in these threads wake the
/// bot without a fresh mention; oldest entries evict past the cap.
#[derive(Debug, Default)]
struct TouchedThreads {
    set: HashSet<(String, String)>,
    order: VecDeque<(String, String)>,
}

impl TouchedThreads {
    fn snapshot(&self) -> HashSet<(String, String)> {
        self.set.clone()
    }

    fn mark(&mut self, channel: &str, root: &str) {
        let key = (channel.to_owned(), root.to_owned());
        if self.set.insert(key.clone()) {
            self.order.push_back(key);
            while self.order.len() > TOUCHED_CAPACITY {
                match self.order.pop_front() {
                    Some(old) => {
                        self.set.remove(&old);
                    }
                    None => break,
                }
            }
        }
    }
}

/// Adapter configuration. Tokens come from the environment
/// (`SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN`) via [`SlackConfig::from_env`].
#[derive(Debug, Clone)]
pub struct SlackConfig {
    pub bot_token: String,
    pub app_token: String,
}

impl SlackConfig {
    /// Read tokens from `SLACK_BOT_TOKEN` / `SLACK_APP_TOKEN`.
    /// Missing either is an `Unavailable` error, never a panic, and the
    /// message names the variable without echoing any value.
    pub fn from_env() -> Result<Self, AdapterError> {
        Self::from_vars(
            std::env::var("SLACK_BOT_TOKEN").ok(),
            std::env::var("SLACK_APP_TOKEN").ok(),
        )
    }

    /// Build from already-read token values (the `from_env` core, split
    /// out so tests exercise every missing-token branch without mutating
    /// process env). Missing or blank either token is `Unavailable`;
    /// the error names the variable and never echoes a value.
    pub fn from_vars(
        bot_token: Option<String>,
        app_token: Option<String>,
    ) -> Result<Self, AdapterError> {
        let bot_token = bot_token
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| AdapterError::Unavailable("SLACK_BOT_TOKEN is not set".to_owned()))?;
        let app_token = app_token
            .filter(|v| !v.trim().is_empty())
            .ok_or_else(|| AdapterError::Unavailable("SLACK_APP_TOKEN is not set".to_owned()))?;
        Ok(Self {
            bot_token,
            app_token,
        })
    }

    /// Dummy-token config for tests and simulations.
    pub fn for_test() -> Self {
        Self {
            bot_token: "xoxb-test-dummy".to_owned(),
            app_token: "xapp-test-dummy".to_owned(),
        }
    }
}

struct Inner {
    config: SlackConfig,
    transport: Arc<dyn SlackTransport>,
    inbound_rx: tokio::sync::Mutex<Option<mpsc::Receiver<InboundMessage>>>,
    /// Taken (`None`) at shutdown so `next_inbound` observes channel close.
    inbound_tx: Mutex<Option<mpsc::Sender<InboundMessage>>>,
    socket: Mutex<Option<Arc<dyn SocketStream>>>,
    loop_handle: Mutex<Option<JoinHandle<()>>>,
    /// Persistent cancel flag (`watch` state survives missed wakeups,
    /// unlike a bare `Notify`): `true` asks the receive loop to exit.
    cancel: watch::Sender<bool>,
    /// Keepalive receiver: `watch::send` fails (dropping the value) with
    /// zero receivers, which would lose a cancel sent before the loop
    /// task first subscribes. Holding one forever makes sends stick.
    _cancel_keepalive: watch::Receiver<bool>,
    closed: AtomicBool,
    shutting_down: AtomicBool,
    last_activity: Mutex<Instant>,
    malformed_count: AtomicUsize,
    shutdown_events: Mutex<Vec<String>>,
    watermarks: Arc<ThreadWatermarks>,
    /// Live routing configuration; `None` keeps the legacy
    /// `InboundMessage` queue behavior for standalone callers.
    live: Mutex<Option<SlackLive>>,
    /// Own bot user id, resolved by `auth.test` at rich startup.
    /// Rich normalization stays unavailable while this is `None`.
    bot_user_id: Mutex<Option<String>>,
    touched: Mutex<TouchedThreads>,
    rich_tx: Mutex<Option<mpsc::Sender<Event>>>,
    rich_rx: tokio::sync::Mutex<Option<mpsc::Receiver<Event>>>,
}

/// Slack platform adapter (Socket Mode only; no webhook listener).
#[derive(Clone)]
pub struct SlackAdapter {
    inner: Arc<Inner>,
}

impl SlackAdapter {
    pub fn new(config: SlackConfig, transport: Arc<dyn SlackTransport>) -> Self {
        let (tx, rx) = mpsc::channel::<InboundMessage>(INBOUND_CAPACITY);
        let (rich_tx, rich_rx) = mpsc::channel::<Event>(RICH_CAPACITY);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        Self {
            inner: Arc::new(Inner {
                config,
                transport,
                inbound_rx: tokio::sync::Mutex::new(Some(rx)),
                inbound_tx: Mutex::new(Some(tx)),
                rich_rx: tokio::sync::Mutex::new(Some(rich_rx)),
                rich_tx: Mutex::new(Some(rich_tx)),
                live: Mutex::new(None),
                bot_user_id: Mutex::new(None),
                touched: Mutex::new(TouchedThreads::default()),
                socket: Mutex::new(None),
                loop_handle: Mutex::new(None),
                cancel: cancel_tx,
                _cancel_keepalive: cancel_rx,
                closed: AtomicBool::new(false),
                shutting_down: AtomicBool::new(false),
                last_activity: Mutex::new(Instant::now()),
                malformed_count: AtomicUsize::new(0),
                shutdown_events: Mutex::new(Vec::new()),
                watermarks: Arc::new(ThreadWatermarks::new()),
            }),
        }
    }

    /// Production adapter over [`crate::transport::HttpTransport`].
    pub fn from_env() -> Result<Self, AdapterError> {
        let config = SlackConfig::from_env()?;
        let transport: Arc<dyn SlackTransport> = Arc::new(crate::transport::HttpTransport::new(
            config.bot_token.clone(),
            config.app_token.clone(),
        ));
        Ok(Self::new(config, transport))
    }

    pub fn config(&self) -> &SlackConfig {
        &self.inner.config
    }

    /// Attach the live routing configuration. Call before `start`:
    /// the receive loop then normalizes rich [`Event`]s into the
    /// bounded rich queue instead of the legacy inbound queue.
    pub fn with_live(self, live: SlackLive) -> Self {
        *self.inner.live.lock().expect("live lock") = Some(live);
        self
    }

    /// Record the bot's own user id (resolved by `auth.test` at rich
    /// startup). Rich messages stay unavailable until this is set.
    pub fn set_bot_user_id(&self, user_id: &str) {
        *self.inner.bot_user_id.lock().expect("bot id lock") = Some(user_id.to_owned());
    }

    fn mark_touched(&self, channel: &str, root: &str) {
        self.inner
            .touched
            .lock()
            .expect("touched lock")
            .mark(channel, root);
    }

    /// Per-thread watermark tracker (gateway persists snapshots via
    /// `SessionPort`; this crate opens no database).
    pub fn watermarks(&self) -> &Arc<ThreadWatermarks> {
        &self.inner.watermarks
    }

    /// Malformed frames dropped by the receive loop so far.
    pub fn malformed_count(&self) -> usize {
        self.inner.malformed_count.load(Ordering::SeqCst)
    }

    /// Ordered shutdown steps recorded by [`PlatformAdapter::shutdown`]
    /// (empty until shutdown). Tests assert cancel precedes close here.
    pub fn shutdown_events(&self) -> Vec<String> {
        self.inner
            .shutdown_events
            .lock()
            .expect("shutdown events lock")
            .clone()
    }

    pub fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::SeqCst)
    }

    /// Open the Socket Mode connection and spawn the receive/ack loop.
    /// Idempotent while running.
    pub async fn start(&self) -> Result<(), AdapterError> {
        if self.inner.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable("adapter shut down".to_owned()));
        }
        if self.inner.socket.lock().expect("socket lock").is_some() {
            return Ok(());
        }
        let url = self
            .inner
            .transport
            .open_socket_url()
            .await
            .map_err(to_adapter_error)?;
        let socket = self
            .inner
            .transport
            .dial_socket(&url)
            .await
            .map_err(to_adapter_error)?;
        self.spawn_loop(socket);
        Ok(())
    }

    fn spawn_loop(&self, socket: Arc<dyn SocketStream>) {
        let _ = self.inner.cancel.send(false);
        *self.inner.socket.lock().expect("socket lock") = Some(Arc::clone(&socket));
        *self.inner.last_activity.lock().expect("activity lock") = Instant::now();
        let inner = Arc::clone(&self.inner);
        let handle = tokio::spawn(async move {
            receive_loop(inner, socket).await;
        });
        *self.inner.loop_handle.lock().expect("loop handle lock") = Some(handle);
    }

    /// Watchdog evaluation: stale when no frame arrived within
    /// [`STALE_AFTER`]. Pure with respect to `now` so tests drive it
    /// directly instead of sleeping through the 15 s poll.
    pub fn watchdog_stale(&self, now: Instant) -> bool {
        let last = *self.inner.last_activity.lock().expect("activity lock");
        now.duration_since(last) > STALE_AFTER
    }

    /// One watchdog tick. Returns `true` when the socket was stale and a
    /// redial was performed. Cancel-before-close applies to the old loop.
    pub async fn tick_watchdog(&self, now: Instant) -> bool {
        if self.inner.closed.load(Ordering::SeqCst) || !self.watchdog_stale(now) {
            return false;
        }
        self.stop_loop().await;
        if self.inner.closed.load(Ordering::SeqCst) {
            return false;
        }
        match self.start().await {
            Ok(()) => true,
            Err(_) => false,
        }
    }

    /// Cancel the receive loop and await it (bounded by
    /// [`SHUTDOWN_WATCHDOG`]), then close the socket. Shared by
    /// `shutdown` and watchdog restart. Records each step.
    async fn stop_loop(&self) {
        let _ = self.inner.cancel.send(true);
        let handle = self
            .inner
            .loop_handle
            .lock()
            .expect("loop handle lock")
            .take();
        if let Some(mut handle) = handle
            && tokio::time::timeout(SHUTDOWN_WATCHDOG, &mut handle)
                .await
                .is_err()
        {
            // Watchdog fired: abort the stuck loop, then still close.
            handle.abort();
            let _ = handle.await;
        }
        self.record_event("ack-loop-cancelled");
        let socket = self.socket_take();
        if let Some(socket) = socket {
            let _ = socket.close().await;
        }
        self.record_event("socket-closed");
    }

    fn socket_take(&self) -> Option<Arc<dyn SocketStream>> {
        self.inner.socket.lock().expect("socket lock").take()
    }

    fn record_event(&self, event: &str) {
        self.inner
            .shutdown_events
            .lock()
            .expect("shutdown events lock")
            .push(event.to_owned());
    }

    /// Send a pre-built Block Kit payload with text fallback. On a
    /// block-payload rejection the send retries once without blocks
    /// (Python `_call_with_block_fallback`), so layout never loses the
    /// message. Returns the provider `ts` of the (last) post.
    pub async fn send_blocks(
        &self,
        chat_id: &str,
        text_fallback: &str,
        blocks: &[Value],
        reply_to: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if text_fallback.trim().is_empty() && blocks.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty message text".to_owned(),
            });
        }
        let payload = post_message_payload(chat_id, text_fallback, reply_to, Some(blocks));
        match self.inner.transport.post_message(&payload).await {
            Ok(ts) => Ok(ts),
            Err(e) if e.is_block_payload_rejection() => {
                let plain = post_message_payload(chat_id, text_fallback, reply_to, None);
                self.inner
                    .transport
                    .post_message(&plain)
                    .await
                    .map_err(to_adapter_error)
            }
            Err(e) => Err(to_adapter_error(e)),
        }
    }

    /// Fetch media bytes after the SSRF guard. Rejected URLs never reach
    /// the transport. Slack-CDN-only variant for token-bearing downloads.
    pub async fn fetch_media(&self, raw_url: &str) -> Result<Vec<u8>, AdapterError> {
        let url = ssrf::assert_safe_media_url(raw_url).map_err(|e| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: format!("unsafe media url: {e}"),
        })?;
        self.inner
            .transport
            .fetch_bytes(&url)
            .await
            .map_err(to_adapter_error)
    }

    /// Fetch a Slack CDN file (generic SSRF guard + CDN allowlist).
    pub async fn fetch_slack_file(&self, raw_url: &str) -> Result<Vec<u8>, AdapterError> {
        let url =
            ssrf::assert_safe_slack_file_url(raw_url).map_err(|e| AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!("unsafe slack file url: {e}"),
            })?;
        self.inner
            .transport
            .fetch_bytes(&url)
            .await
            .map_err(to_adapter_error)
    }

    /// Slack external-upload flow (`files.getUploadURLExternal` →
    /// PUT bytes → `files.completeUploadExternal`), mirroring
    /// upstream `files_upload_v2`. Returns the uploaded file id.
    async fn upload_media_inner(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        let (bytes, file_name) = match &msg.source {
            MediaSource::Url(url) => {
                let bytes = self.fetch_media(url).await?;
                let file_name = msg.file_name.clone().unwrap_or_else(|| {
                    let tail = url
                        .split(['?', '#'])
                        .next()
                        .unwrap_or(url)
                        .rsplit('/')
                        .next()
                        .unwrap_or("");
                    if tail.is_empty() {
                        "file.bin".to_owned()
                    } else {
                        tail.to_owned()
                    }
                });
                (bytes, file_name)
            }
            MediaSource::FilePath(path) => {
                let file_name = msg.file_name.clone().unwrap_or_else(|| {
                    let tail = path.rsplit(['/', '\\']).next().unwrap_or(path);
                    if tail.is_empty() {
                        "file.bin".to_owned()
                    } else {
                        tail.to_owned()
                    }
                });
                let bytes = tokio::fs::read(path)
                    .await
                    .map_err(|e| AdapterError::Platform {
                        platform: PLATFORM.to_owned(),
                        message: format!("cannot read media file {}: {}", file_name, e.kind()),
                    })?;
                (bytes, file_name)
            }
            MediaSource::Bytes(bytes) => (
                bytes.clone(),
                msg.file_name
                    .clone()
                    .unwrap_or_else(|| "file.bin".to_owned()),
            ),
        };
        let length = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let opened = self
            .inner
            .transport
            .api_call(
                "files.getUploadURLExternal",
                &json!({ "filename": file_name, "length": length }),
            )
            .await
            .map_err(to_adapter_error)?;
        let str_field = |body: &Value, key: &str| {
            body.get(key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        };
        let upload_url =
            str_field(&opened, "upload_url").ok_or_else(|| AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "files.getUploadURLExternal response lacks upload_url".to_owned(),
            })?;
        let file_id = str_field(&opened, "file_id").ok_or_else(|| AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: "files.getUploadURLExternal response lacks file_id".to_owned(),
        })?;
        self.inner
            .transport
            .put_bytes(&upload_url, &bytes)
            .await
            .map_err(to_adapter_error)?;
        let mut payload = json!({
            "files": [{ "id": file_id, "title": file_name }],
            "channel_id": msg.chat_id,
            "initial_comment": msg.caption.clone().unwrap_or_default(),
        });
        if let Some(reply_to) = &msg.reply_to {
            payload["thread_ts"] = json!(reply_to);
        }
        let done = self
            .inner
            .transport
            .api_call("files.completeUploadExternal", &payload)
            .await
            .map_err(to_adapter_error)?;
        done.pointer("/files/0/id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "files.completeUploadExternal response lacks files[0].id".to_owned(),
            })
    }

    fn ensure_open(&self) -> Result<(), AdapterError> {
        if self.inner.closed.load(Ordering::SeqCst)
            || self.inner.shutting_down.load(Ordering::SeqCst)
        {
            return Err(AdapterError::Unavailable("adapter shut down".to_owned()));
        }
        Ok(())
    }
}

fn to_adapter_error(error: TransportError) -> AdapterError {
    match error {
        TransportError::Closed => AdapterError::Unavailable("socket closed".to_owned()),
        TransportError::Io(message) => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message,
        },
        TransportError::Api(message) => AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message,
        },
        TransportError::Malformed(message) => AdapterError::Malformed {
            platform: PLATFORM.to_owned(),
            detail: message,
        },
    }
}

/// Receive loop: ack every envelope first, then normalize and forward.
/// Cancellation (shutdown/watchdog) wins over a pending receive via the
/// biased select, which is what makes cancel-before-close prompt.
async fn receive_loop(inner: Arc<Inner>, socket: Arc<dyn SocketStream>) {
    let Some(inbound_tx) = inner.inbound_tx.lock().expect("inbound tx lock").clone() else {
        return;
    };
    let mut cancel_rx = inner.cancel.subscribe();
    loop {
        // Check the persistent flag directly, not only via wait_for: a
        // cancel sent before this task first polls (startup race) must
        // not be missed.
        if *cancel_rx.borrow() {
            break;
        }
        let frame = tokio::select! {
            biased;
            _ = cancel_rx.wait_for(|flag| *flag) => break,
            frame = socket.recv_text() => frame,
        };
        let Some(frame) = frame else { break };
        *inner.last_activity.lock().expect("activity lock") = Instant::now();
        if let Some(envelope_id) = extract_envelope_id(&frame) {
            // Ack before any slow processing; Slack auto-disables apps
            // that leave too many envelopes unacked.
            let _ = socket.send_text(&ack_payload(&envelope_id)).await;
        }
        let live = inner.live.lock().expect("live lock").clone();
        if let Some(live) = live {
            match event_callback_payload(&frame) {
                Ok(Some(payload)) => {
                    let bot_id = inner.bot_user_id.lock().expect("bot id lock").clone();
                    let touched = inner.touched.lock().expect("touched lock").snapshot();
                    match normalize_rich_message(&payload, &live, bot_id.as_deref(), &touched) {
                        Ok(Some(event)) => {
                            let root = event
                                .route
                                .thread
                                .clone()
                                .unwrap_or_else(|| event.event_id.clone());
                            inner
                                .watermarks
                                .observe(&event.route.chat, &root, &event.event_id);
                            if event.addressed {
                                inner
                                    .touched
                                    .lock()
                                    .expect("touched lock")
                                    .mark(&event.route.chat, &root);
                            }
                            let Some(rich_tx) = inner.rich_tx.lock().expect("rich tx lock").clone()
                            else {
                                break;
                            };
                            if *cancel_rx.borrow() {
                                break;
                            }
                            tokio::select! {
                                biased;
                                _ = cancel_rx.wait_for(|flag| *flag) => break,
                                sent = rich_tx.send(event) => {
                                    if sent.is_err() {
                                        break; // receiver gone (shutdown dropped it)
                                    }
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(_) => {
                            inner.malformed_count.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    inner.malformed_count.fetch_add(1, Ordering::SeqCst);
                }
            }
            continue;
        }
        match normalize_envelope(&frame) {
            Ok(Some(msg)) => {
                if let (Some(ts), Some(thread)) = (msg.message_id.as_deref(), thread_ts_of(&frame))
                {
                    inner.watermarks.observe(&msg.chat_id, &thread, ts);
                }
                if *cancel_rx.borrow() {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|flag| *flag) => break,
                    sent = inbound_tx.send(msg) => {
                        if sent.is_err() {
                            break; // receiver gone (shutdown dropped it)
                        }
                    }
                }
            }
            Ok(None) => {}
            Err(_) => {
                inner.malformed_count.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

#[async_trait]
impl PlatformAdapter for SlackAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    /// Deliver text via `chat.postMessage`-shaped payloads, chunked at
    /// [`MAX_MESSAGE_LENGTH`]; every chunk threads under `reply_to` when
    /// set. Returns the final chunk's `ts` as the receipt id.
    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if msg.text.trim().is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty message text".to_owned(),
            });
        }
        let chunks = chunk_text(&msg.text, MAX_MESSAGE_LENGTH);
        let mut last_ts: Option<String> = None;
        for chunk in &chunks {
            let payload = post_message_payload(&msg.chat_id, chunk, msg.reply_to.as_deref(), None);
            let ts = self
                .inner
                .transport
                .post_message(&payload)
                .await
                .map_err(to_adapter_error)?;
            last_ts = Some(ts);
        }
        last_ts.ok_or_else(|| AdapterError::Platform {
            platform: PLATFORM.to_owned(),
            message: "empty message text".to_owned(),
        })
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        let mut guard = self.inner.inbound_rx.lock().await;
        let rx = guard.as_mut()?;
        rx.recv().await
    }

    /// Rich intake: with a live configuration, poll the bounded rich
    /// queue (one consumer; `mpsc::recv` is cancel-safe, so a dropped
    /// poll loses nothing). Without one, keep the single legacy
    /// consumer mapping `next_inbound` through `Event::legacy`.
    async fn next_event(&self) -> Option<Event> {
        if self.inner.live.lock().expect("live lock").is_some() {
            let mut guard = self.inner.rich_rx.lock().await;
            let rx = guard.as_mut()?;
            return rx.recv().await;
        }
        while let Some(msg) = self.next_inbound().await {
            if msg.timestamp.is_finite() {
                return Some(Event::legacy(msg));
            }
        }
        None
    }

    fn limits(&self) -> Limits {
        Limits {
            text: MAX_MESSAGE_LENGTH,
            caption: MAX_MESSAGE_LENGTH,
            utf16: false,
            max_parts: None,
        }
    }

    /// Send text to `route`: a threaded route rewrites `reply_to`
    /// to the thread root before the existing chunked send, never
    /// falling back to the parent chat or the caller's anchor.
    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "send_to"));
        }
        let thread = route.thread.as_deref().filter(|t| !t.is_empty());
        let mut effective = msg.clone();
        if let Some(thread) = thread {
            effective.reply_to = Some(thread.to_owned());
        }
        let receipt = self.send(&effective).await?;
        if let Some(thread) = thread {
            self.mark_touched(&route.chat, thread);
        }
        Ok(receipt)
    }

    /// Send media or voice to `route`, rewriting `reply_to` to the
    /// thread root for threaded routes like [`Self::send_to`].
    async fn media_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
        voice: bool,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if route.chat != msg.chat_id {
            return Err(AdapterError::unsupported(PLATFORM, "media_to"));
        }
        let thread = route.thread.as_deref().filter(|t| !t.is_empty());
        let mut effective = msg.clone();
        if let Some(thread) = thread {
            effective.reply_to = Some(thread.to_owned());
        }
        let receipt = if voice {
            self.send_voice(&effective).await?
        } else {
            self.send_media(&effective).await?
        };
        if let Some(thread) = thread {
            self.mark_touched(&route.chat, thread);
        }
        Ok(receipt)
    }

    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            text_send: true,
            media_send: true,
            voice_send: true,
            edit_message: true,
            delete_message: true,
            // Slack typing is `assistant.threads.setStatus`, which
            // needs a thread_ts the chat_id-only trait verb lacks.
            typing: false,
            reactions: true,
            chat_info: true,
        }
    }

    async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        self.upload_media_inner(msg).await
    }

    async fn send_voice(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        self.upload_media_inner(msg).await
    }

    /// Edit via `chat.update`. Over-limit text is a named error
    /// (upstream truncates to the first chunk; this adapter does
    /// not truncate silently).
    async fn edit_message(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if content.chars().count() > MAX_MESSAGE_LENGTH {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: format!(
                    "text exceeds {MAX_MESSAGE_LENGTH} characters; chunk it before editing"
                ),
            });
        }
        let payload = json!({
            "channel": chat_id,
            "ts": message_id,
            "text": content,
        });
        self.inner
            .transport
            .api_call("chat.update", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(message_id.to_owned())
    }

    async fn delete_message(&self, chat_id: &str, message_id: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let payload = json!({ "channel": chat_id, "ts": message_id });
        self.inner
            .transport
            .api_call("chat.delete", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(())
    }

    /// Slack typing (`assistant.threads.setStatus`) is per-thread;
    /// the trait verb carries only a chat id, so this is a named
    /// refusal, not a silent no-op.
    async fn send_typing(&self, _chat_id: &str) -> Result<(), AdapterError> {
        Err(AdapterError::unsupported(
            PLATFORM,
            "send_typing (needs thread_ts for assistant.threads.setStatus)",
        ))
    }

    /// `emoji` is passed as the Slack reaction `name` with
    /// surrounding colons stripped (e.g. `"thumbsup"` or
    /// `":thumbsup:"`); raw unicode emoji are not valid Slack
    /// reaction names and surface as a Slack API error.
    async fn add_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let name = emoji.trim().trim_matches(':');
        if name.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty reaction name".to_owned(),
            });
        }
        let payload = json!({
            "channel": chat_id,
            "timestamp": message_id,
            "name": name,
        });
        self.inner
            .transport
            .api_call("reactions.add", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(())
    }

    async fn remove_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let name = emoji.trim().trim_matches(':');
        if name.is_empty() {
            return Err(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: "empty reaction name".to_owned(),
            });
        }
        let payload = json!({
            "channel": chat_id,
            "timestamp": message_id,
            "name": name,
        });
        self.inner
            .transport
            .api_call("reactions.remove", &payload)
            .await
            .map_err(to_adapter_error)?;
        Ok(())
    }

    async fn get_chat_info(&self, chat_id: &str) -> Result<ChatInfo, AdapterError> {
        self.ensure_open()?;
        let payload = json!({ "channel": chat_id });
        let body = self
            .inner
            .transport
            .api_call("conversations.info", &payload)
            .await
            .map_err(to_adapter_error)?;
        let channel = body.get("channel").cloned().unwrap_or(Value::Null);
        let name = channel
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| chat_id.to_owned());
        let chat_type = if channel.get("is_im").and_then(Value::as_bool) == Some(true) {
            "dm"
        } else {
            "group"
        };
        Ok(ChatInfo {
            name,
            chat_type: chat_type.to_owned(),
            username: None,
        })
    }

    /// Cancel-before-close: signal the ack loop, await it under the
    /// 15 s watchdog, then close the socket, then close the inbound
    /// channel. Idempotent.
    async fn shutdown(&self) {
        if self.inner.shutting_down.swap(true, Ordering::SeqCst) {
            return;
        }
        self.inner.closed.store(true, Ordering::SeqCst);
        self.stop_loop().await;
        // Loop task has exited and dropped its sender clone; dropping
        // ours closes the channel so next_inbound yields None.
        *self.inner.inbound_tx.lock().expect("inbound tx lock") = None;
        *self.inner.rich_tx.lock().expect("rich tx lock") = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::FakeTransport;
    use hermes_gateway::{Kind, Limits};
    use std::path::PathBuf;

    fn live_default() -> SlackLive {
        SlackLive {
            mode: SlackMode::Socket,
            team: "T1".to_owned(),
            checkpoint: PathBuf::from("slack-T1.json"),
            require_mention: true,
            thread_require_mention: false,
            strict_mention: false,
            ignore_other_user_mentions: false,
            thread_followup_silence: false,
            disable_dms: false,
            reply_in_thread: true,
            dm_top_level_threads_as_sessions: true,
            allowed_channels: Vec::new(),
            ignored_channels: Vec::new(),
            free_response_channels: Vec::new(),
            require_mention_channels: Vec::new(),
            commands: Vec::new(),
        }
    }

    fn rich_frame(envelope_id: &str, event: Value) -> String {
        json!({
            "envelope_id": envelope_id,
            "type": "events_api",
            "accepts_response_payload": false,
            "payload": {"type": "event_callback", "team_id": "T1", "event": event},
        })
        .to_string()
    }

    #[tokio::test]
    async fn bot_touched_thread_keeps_root_with_flat_replies() {
        let fake = Arc::new(FakeTransport::new());
        let mut live = live_default();
        live.reply_in_thread = false;
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake.clone()).with_live(live);
        adapter.set_bot_user_id("UBOT");
        adapter.start().await.expect("start ok");

        fake.push_socket_frame(rich_frame(
            "env-root",
            json!({
                "type": "app_mention", "user": "U1", "channel": "C1",
                "text": "<@UBOT> start", "ts": "1.000001", "channel_type": "channel",
            }),
        ));
        let root = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("root within timeout")
            .expect("root event");
        assert!(root.addressed);
        assert_eq!(root.event_id, "1.000001");
        assert_eq!(root.route.scope.as_deref(), Some("T1"));

        fake.push_socket_frame(rich_frame(
            "env-reply",
            json!({
                "type": "message", "user": "U1", "channel": "C1",
                "text": "follow up", "ts": "2.000001", "thread_ts": "1.000001",
                "channel_type": "channel",
            }),
        ));
        let reply = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
            .await
            .expect("reply within timeout")
            .expect("reply event");
        assert!(reply.addressed, "bot-touched follow-up must wake the bot");
        assert_eq!(reply.route.kind, Kind::Thread);
        assert_eq!(reply.route.thread.as_deref(), Some("1.000001"));

        // Core delivery anchors on the reply id; the adapter must
        // rewrite it to the thread root before posting.
        let receipt = adapter
            .send_to(
                &reply.route,
                &OutboundMessage {
                    chat_id: "C1".to_owned(),
                    text: "answer".to_owned(),
                    reply_to: Some("2.000001".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        assert!(!receipt.is_empty());
        let posted = fake.posted_payloads();
        assert_eq!(posted.len(), 1);
        assert_eq!(posted[0]["thread_ts"], "1.000001");
        adapter.shutdown().await;
    }

    #[test]
    fn rich_limits_use_slack_text_cap() {
        let fake = Arc::new(FakeTransport::new());
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake).with_live(live_default());
        let limits: Limits = adapter.limits();
        assert_eq!(limits.text, 39_000);
        assert!(!limits.utf16);
    }
}
