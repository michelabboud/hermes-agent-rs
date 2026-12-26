//! SimpleX adapter (external simplex-chat daemon over WebSocket).
//!
//! The daemon stays external; this adapter keeps its command contract
//! byte-compatible with the Python adapter: text sends are fire-and-forget
//! `{"corrId":"hermes-…","cmd":"/_send @<id> json [{msgContent…}]"}`
//! payloads (groups addressed as `#<id>`), and inbound `newChatItems`
//! payloads are normalised from `chatInfo` + `chatItem.content`.
//!
//! The WebSocket transport itself sits behind [`SimplexTransport`].
//! Production callers wire [`WsSimplexTransport`]; tests inject
//! [`FakeSimplexTransport`], and [`UnconfiguredSimplexTransport`] fails
//! loudly when no daemon transport is attached.

use crate::common::{
    Inbox, chunk_text, json_str, json_str_nonempty, malformed, now_millis_string, now_unix_secs,
};
use crate::transport::{TransportError, ws};
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use hermes_gateway::messaging::{Event, Kind, Limits};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, oneshot};
use tokio_tungstenite::tungstenite::Message;

/// Platform id for this adapter.
pub const PLATFORM: &str = "simplex";

/// Correlation-id prefix marking requests we sent (Python `_CORR_PREFIX`).
pub const CORR_PREFIX: &str = "hermes-";

/// Message-content types carrying text (Python `_TEXT_BEARING_TYPES`).
pub const TEXT_BEARING_TYPES: &[&str] = &["text", "file", "image", "voice", "link", "video"];

/// Outbound text budget matching the upstream SimpleX adapter.
pub const MAX_MESSAGE_LENGTH: usize = 8000;

/// Bounded command queue capacity for [`WsSimplexTransport`].
pub const COMMAND_QUEUE_CAPACITY: usize = 32;

/// Interval between outbound WebSocket keepalive pings.
pub const PING_INTERVAL: Duration = Duration::from_secs(20);

/// Maximum wait for a WebSocket pong after sending a ping.
pub const PONG_TIMEOUT: Duration = Duration::from_secs(20);

/// Deadline for correlated command calls on [`WsSimplexTransport`].
pub const CALL_TIMEOUT: Duration = Duration::from_secs(30);

const BACKOFF_INITIAL_SECS: f64 = 2.0;
const BACKOFF_MAX_SECS: f64 = 60.0;
const BACKOFF_JITTER_FRAC: f64 = 0.2;
const EVENT_QUEUE_CAPACITY: usize = 1000;

/// Returns `true` when `id` is a nonempty ASCII unsigned decimal integer.
pub fn is_decimal_id(id: &str) -> bool {
    !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit())
}

/// Build the `/_send …` command string (Python `_send_cmd`): structured
/// `json` addressing — `@<chat>` for direct, `#<id>` for `group:<id>` —
/// with `json.dumps` escaping of the items payload.
///
/// Outbound adapter sends validate numeric targets via [`try_send_cmd`].
pub fn send_cmd(chat_id: &str, items: &[Value]) -> String {
    let target = match chat_id.strip_prefix("group:") {
        Some(group_id) => format!("#{group_id}"),
        None => format!("@{chat_id}"),
    };
    let items_json = serde_json::to_string(&json!(items)).unwrap_or_else(|_| "[]".to_owned());
    format!("/_send {target} json {items_json}")
}

/// Build the `/_send …` command string while strictly enforcing unsigned
/// decimal contact and group ids so arbitrary chat commands cannot be injected.
pub fn try_send_cmd(chat_id: &str, items: &[Value]) -> Result<String, AdapterError> {
    let target = match chat_id.strip_prefix("group:") {
        Some(group_id) => {
            if !is_decimal_id(group_id) {
                return Err(malformed(
                    PLATFORM,
                    "group id must be an unsigned decimal integer",
                ));
            }
            format!("#{group_id}")
        }
        None => {
            if !is_decimal_id(chat_id) {
                return Err(malformed(
                    PLATFORM,
                    "chat id must be an unsigned decimal integer",
                ));
            }
            format!("@{chat_id}")
        }
    };
    let items_json = serde_json::to_string(&json!(items))
        .map_err(|e| malformed(PLATFORM, format!("failed to encode send items: {e}")))?;
    Ok(format!("/_send {target} json {items_json}"))
}

/// Build the text message item (Python `send` item shape).
pub fn text_item(text: &str) -> Value {
    json!({ "msgContent": { "type": "text", "text": text } })
}

/// Mint a correlation id in the Python shape `hermes-{counter}-{ms}`.
pub fn make_corr_id(counter: u64) -> String {
    format!("{CORR_PREFIX}{counter}-{}", now_millis_string())
}

/// WebSocket transport seam for the SimpleX daemon.
#[async_trait]
pub trait SimplexTransport: Send + Sync {
    /// Fire-and-forget: write one JSON payload, do not await a reply.
    async fn send_ws(&self, payload: &Value) -> Result<(), String>;
    /// Write one command payload and await its correlated response.
    async fn call(&self, payload: &Value) -> Result<Value, String>;
    /// Typed fire-and-forget write preserving [`AdapterError`] variants.
    async fn send_ws_checked(&self, payload: &Value) -> Result<(), AdapterError> {
        self.send_ws(payload)
            .await
            .map_err(|e| crate::common::platform_error(PLATFORM, e))
    }
    /// Typed correlated command call preserving [`AdapterError`] variants.
    async fn call_checked(&self, payload: &Value) -> Result<Value, AdapterError> {
        self.call(payload)
            .await
            .map_err(|e| crate::common::platform_error(PLATFORM, e))
    }
    /// Signal shutdown to the transport and fail any pending waiters.
    fn close(&self) {}
}

enum WsCommand {
    SendOnly {
        frame: Value,
        written: oneshot::Sender<Result<(), AdapterError>>,
    },
    Call {
        corr_id: String,
        frame: Value,
        reply: oneshot::Sender<Result<Value, AdapterError>>,
    },
}

impl WsCommand {
    fn fail(self, reason: &str) {
        let err = AdapterError::Unavailable(reason.to_owned());
        match self {
            Self::SendOnly { written, .. } => {
                let _ = written.send(Err(err));
            }
            Self::Call { reply, .. } => {
                let _ = reply.send(Err(err));
            }
        }
    }
}

enum SessionOutcome {
    Closed,
    Disconnect(&'static str),
}

/// Production WebSocket transport for the external SimpleX daemon.
///
/// A single background task ([`WsSimplexTransport::run_ws_loop`]) owns
/// the socket opened via `crate::transport::ws::connect`, sends pings
/// every [`PING_INTERVAL`] requiring pongs within [`PONG_TIMEOUT`],
/// fails all outstanding waiters immediately on EOF/error/pong-timeout
/// without replaying commands, and reconnects with 2..60 s backoff.
pub struct WsSimplexTransport {
    ws_url: String,
    cmd_tx: mpsc::Sender<WsCommand>,
    cmd_rx: AsyncMutex<Option<mpsc::Receiver<WsCommand>>>,
    closed: AtomicBool,
    close_notify: Notify,
    corr_counter: AtomicU64,
}

impl WsSimplexTransport {
    /// Construct a transport bound to `ws_url` with a bounded command queue.
    pub fn new(ws_url: impl Into<String>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel(COMMAND_QUEUE_CAPACITY);
        Self {
            ws_url: ws_url.into(),
            cmd_tx,
            cmd_rx: AsyncMutex::new(Some(cmd_rx)),
            closed: AtomicBool::new(false),
            close_notify: Notify::new(),
            corr_counter: AtomicU64::new(0),
        }
    }

    fn next_corr_id(&self) -> String {
        let n = self.corr_counter.fetch_add(1, Ordering::Relaxed) + 1;
        make_corr_id(n)
    }

    /// Run the single WebSocket owner loop feeding inbound frames to `adapter`.
    pub async fn run_ws_loop(self: &Arc<Self>, adapter: Arc<SimplexAdapter>) {
        let Some(mut rx) = self.cmd_rx.lock().await.take() else {
            return;
        };
        if let Err(reason) = ws::trusted_ws_url(&self.ws_url) {
            eprintln!("hermes-agent gateway: simplex ws refused: {reason}");
            self.closed.store(true, Ordering::Release);
            adapter.close_queues();
            drain_rx(&mut rx, reason);
            return;
        }

        let mut backoff = BACKOFF_INITIAL_SECS;
        let mut last_error: Option<&'static str> = None;
        loop {
            if self.closed.load(Ordering::Acquire) {
                drain_rx(&mut rx, "simplex adapter shut down");
                return;
            }
            let connect_res = {
                let close_notified = self.close_notify.notified();
                tokio::pin!(close_notified);
                let _ = close_notified.as_mut().enable();
                if self.closed.load(Ordering::Acquire) {
                    drain_rx(&mut rx, "simplex adapter shut down");
                    return;
                }
                tokio::select! {
                    () = &mut close_notified => {
                        drain_rx(&mut rx, "simplex adapter shut down");
                        return;
                    }
                    res = ws::connect(&self.ws_url) => res,
                }
            };

            let outcome = match connect_res {
                Ok(socket) => {
                    self.run_ws_session(socket, &mut rx, &adapter, &mut backoff, &mut last_error)
                        .await
                }
                Err(err) => {
                    let reason = sanitized_connect_error(&err);
                    drain_rx(&mut rx, reason);
                    SessionOutcome::Disconnect(reason)
                }
            };

            match outcome {
                SessionOutcome::Closed => return,
                SessionOutcome::Disconnect(text) => {
                    if last_error != Some(text) {
                        eprintln!("hermes-agent gateway: simplex ws error: {text}");
                        last_error = Some(text);
                    }
                }
            }

            let delay = backoff_delay(backoff);
            backoff = (backoff * 2.0).min(BACKOFF_MAX_SECS);
            let deadline = tokio::time::Instant::now() + delay;
            loop {
                let close_notified = self.close_notify.notified();
                tokio::pin!(close_notified);
                let _ = close_notified.as_mut().enable();
                if self.closed.load(Ordering::Acquire) {
                    drain_rx(&mut rx, "simplex adapter shut down");
                    return;
                }
                tokio::select! {
                    () = &mut close_notified => {
                        drain_rx(&mut rx, "simplex adapter shut down");
                        return;
                    }
                    () = tokio::time::sleep_until(deadline) => break,
                    cmd = rx.recv() => match cmd {
                        Some(cmd) => cmd.fail("simplex websocket disconnected"),
                        None => return,
                    },
                }
            }
        }
    }

    async fn run_ws_session(
        &self,
        mut socket: ws::Socket,
        rx: &mut mpsc::Receiver<WsCommand>,
        adapter: &Arc<SimplexAdapter>,
        backoff: &mut f64,
        last_error: &mut Option<&'static str>,
    ) -> SessionOutcome {
        let mut pending_calls: HashMap<String, oneshot::Sender<Result<Value, AdapterError>>> =
            HashMap::new();
        let mut ping_interval =
            tokio::time::interval_at(tokio::time::Instant::now() + PING_INTERVAL, PING_INTERVAL);
        ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut awaiting_pong: Option<tokio::time::Instant> = None;
        let mut ping_seq: u64 = 0;

        loop {
            let close_notified = self.close_notify.notified();
            tokio::pin!(close_notified);
            let _ = close_notified.as_mut().enable();
            if self.closed.load(Ordering::Acquire) {
                fail_pending(&mut pending_calls, "simplex adapter shut down");
                drain_rx(rx, "simplex adapter shut down");
                let _ = tokio::time::timeout(Duration::from_millis(250), socket.close(None)).await;
                return SessionOutcome::Closed;
            }

            tokio::select! {
                () = &mut close_notified => {
                    fail_pending(&mut pending_calls, "simplex adapter shut down");
                    drain_rx(rx, "simplex adapter shut down");
                    let _ = tokio::time::timeout(Duration::from_millis(250), socket.close(None)).await;
                    return SessionOutcome::Closed;
                }
                cmd = rx.recv() => {
                    let Some(cmd) = cmd else {
                        fail_pending(&mut pending_calls, "simplex websocket closed");
                        let _ = tokio::time::timeout(Duration::from_millis(250), socket.close(None)).await;
                        return SessionOutcome::Closed;
                    };
                    if let Err(reason) = write_command(&mut socket, &mut pending_calls, cmd).await {
                        fail_pending(&mut pending_calls, reason);
                        drain_rx(rx, reason);
                        return SessionOutcome::Disconnect(reason);
                    }
                }
                incoming = socket.next() => match incoming {
                    Some(Ok(Message::Text(text))) => {
                        if let Ok(frame) = serde_json::from_str::<Value>(text.as_str())
                            && frame.is_object()
                        {
                            *backoff = BACKOFF_INITIAL_SECS;
                            *last_error = None;
                            let corr_id = frame
                                .get("corrId")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty());
                            if let Some(corr_id) = corr_id
                                && let Some(waiter) = pending_calls.remove(corr_id)
                            {
                                let _ = waiter.send(Ok(frame));
                            } else {
                                adapter.ingest_ws_frame(&frame);
                            }
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {
                        awaiting_pong = None;
                        *backoff = BACKOFF_INITIAL_SECS;
                        *last_error = None;
                    }
                    Some(Ok(Message::Ping(_))) => {
                        if socket.flush().await.is_err() {
                            let reason = "simplex websocket write failed";
                            fail_pending(&mut pending_calls, reason);
                            drain_rx(rx, reason);
                            return SessionOutcome::Disconnect(reason);
                        }
                    }
                    Some(Ok(Message::Binary(_))) | Some(Ok(Message::Frame(_))) => {}
                    Some(Ok(Message::Close(_))) | None => {
                        let reason = "simplex websocket closed";
                        fail_pending(&mut pending_calls, reason);
                        drain_rx(rx, reason);
                        return SessionOutcome::Disconnect(reason);
                    }
                    Some(Err(_)) => {
                        let reason = "simplex websocket error";
                        fail_pending(&mut pending_calls, reason);
                        drain_rx(rx, reason);
                        return SessionOutcome::Disconnect(reason);
                    }
                },
                _ = ping_interval.tick() => {
                    if awaiting_pong.is_none() {
                        ping_seq = ping_seq.wrapping_add(1);
                        let payload = ping_seq.to_be_bytes().to_vec();
                        if socket.send(Message::Ping(payload.into())).await.is_err() {
                            let reason = "simplex websocket ping failed";
                            fail_pending(&mut pending_calls, reason);
                            drain_rx(rx, reason);
                            return SessionOutcome::Disconnect(reason);
                        }
                        awaiting_pong = Some(tokio::time::Instant::now() + PONG_TIMEOUT);
                    }
                }
                () = wait_deadline(awaiting_pong) => {
                    let reason = "simplex websocket pong timeout";
                    fail_pending(&mut pending_calls, reason);
                    drain_rx(rx, reason);
                    return SessionOutcome::Disconnect(reason);
                }
            }
        }
    }
}

async fn write_command(
    socket: &mut ws::Socket,
    pending_calls: &mut HashMap<String, oneshot::Sender<Result<Value, AdapterError>>>,
    cmd: WsCommand,
) -> Result<(), &'static str> {
    match cmd {
        WsCommand::SendOnly { frame, written } => {
            if written.is_closed() {
                return Ok(());
            }
            let text = match serde_json::to_string(&frame) {
                Ok(text) => text,
                Err(err) => {
                    let _ = written.send(Err(malformed(
                        PLATFORM,
                        format!("failed to encode command: {err}"),
                    )));
                    return Ok(());
                }
            };
            if socket.send(Message::Text(text.into())).await.is_err() {
                let reason = "simplex websocket write failed";
                let _ = written.send(Err(AdapterError::Unavailable(reason.to_owned())));
                return Err(reason);
            }
            let _ = written.send(Ok(()));
            Ok(())
        }
        WsCommand::Call {
            corr_id,
            frame,
            reply,
        } => {
            if reply.is_closed() {
                return Ok(());
            }
            pending_calls.retain(|_, tx| !tx.is_closed());
            if pending_calls.contains_key(&corr_id) {
                let _ = reply.send(Err(malformed(PLATFORM, "duplicate corrId in flight")));
                return Ok(());
            }
            let text = match serde_json::to_string(&frame) {
                Ok(text) => text,
                Err(err) => {
                    let _ = reply.send(Err(malformed(
                        PLATFORM,
                        format!("failed to encode command: {err}"),
                    )));
                    return Ok(());
                }
            };
            if socket.send(Message::Text(text.into())).await.is_err() {
                let reason = "simplex websocket write failed";
                let _ = reply.send(Err(AdapterError::Unavailable(reason.to_owned())));
                return Err(reason);
            }
            pending_calls.insert(corr_id, reply);
            Ok(())
        }
    }
}

fn fail_pending(
    pending_calls: &mut HashMap<String, oneshot::Sender<Result<Value, AdapterError>>>,
    reason: &str,
) {
    for (_, waiter) in pending_calls.drain() {
        let _ = waiter.send(Err(AdapterError::Unavailable(reason.to_owned())));
    }
}

fn drain_rx(rx: &mut mpsc::Receiver<WsCommand>, reason: &str) {
    while let Ok(cmd) = rx.try_recv() {
        cmd.fail(reason);
    }
}

async fn wait_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

fn sanitized_connect_error(err: &TransportError) -> &'static str {
    match err {
        TransportError::Redirect(_) => "websocket redirect refused",
        _ => "websocket connect failed",
    }
}

fn backoff_delay(base_secs: f64) -> Duration {
    let capped = base_secs.clamp(BACKOFF_INITIAL_SECS, BACKOFF_MAX_SECS);
    let mut buf = [0u8; 8];
    let frac = if getrandom::fill(&mut buf).is_ok() {
        (u64::from_le_bytes(buf) as f64) / (u64::MAX as f64)
    } else {
        0.0
    };
    Duration::from_secs_f64(capped * (1.0 + frac * BACKOFF_JITTER_FRAC))
}

#[async_trait]
impl SimplexTransport for WsSimplexTransport {
    async fn send_ws(&self, payload: &Value) -> Result<(), String> {
        self.send_ws_checked(payload)
            .await
            .map_err(|e| e.to_string())
    }

    async fn call(&self, payload: &Value) -> Result<Value, String> {
        self.call_checked(payload).await.map_err(|e| e.to_string())
    }

    async fn send_ws_checked(&self, payload: &Value) -> Result<(), AdapterError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AdapterError::Unavailable(
                "simplex adapter shut down".to_owned(),
            ));
        }
        if !payload.is_object() {
            return Err(malformed(PLATFORM, "simplex command must be an object"));
        }
        let (written_tx, written_rx) = oneshot::channel();
        let deadline = tokio::time::Instant::now() + CALL_TIMEOUT;
        match tokio::time::timeout_at(
            deadline,
            self.cmd_tx.send(WsCommand::SendOnly {
                frame: payload.clone(),
                written: written_tx,
            }),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                return Err(AdapterError::Unavailable(
                    "simplex websocket closed".to_owned(),
                ));
            }
            Err(_) => {
                return Err(AdapterError::Unavailable(
                    "simplex command queue timed out".to_owned(),
                ));
            }
        }
        match tokio::time::timeout_at(deadline, written_rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(AdapterError::Unavailable(
                "simplex websocket closed".to_owned(),
            )),
            Err(_) => Err(AdapterError::Unavailable(
                "simplex write timed out".to_owned(),
            )),
        }
    }

    async fn call_checked(&self, payload: &Value) -> Result<Value, AdapterError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AdapterError::Unavailable(
                "simplex adapter shut down".to_owned(),
            ));
        }
        let mut frame = payload.clone();
        let Some(obj) = frame.as_object_mut() else {
            return Err(malformed(PLATFORM, "simplex command must be an object"));
        };
        let corr_id = match obj.get("corrId") {
            Some(Value::String(s)) if !s.trim().is_empty() => {
                let id = s.trim().to_owned();
                if id != *s {
                    obj.insert("corrId".to_owned(), Value::String(id.clone()));
                }
                id
            }
            None | Some(Value::Null) | Some(Value::String(_)) => {
                let id = self.next_corr_id();
                obj.insert("corrId".to_owned(), Value::String(id.clone()));
                id
            }
            Some(_) => return Err(malformed(PLATFORM, "corrId must be a string")),
        };

        let (reply_tx, reply_rx) = oneshot::channel();
        let deadline = tokio::time::Instant::now() + CALL_TIMEOUT;
        match tokio::time::timeout_at(
            deadline,
            self.cmd_tx.send(WsCommand::Call {
                corr_id,
                frame,
                reply: reply_tx,
            }),
        )
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                return Err(AdapterError::Unavailable(
                    "simplex websocket closed".to_owned(),
                ));
            }
            Err(_) => {
                return Err(AdapterError::Unavailable(
                    "simplex command queue timed out".to_owned(),
                ));
            }
        }
        match tokio::time::timeout_at(deadline, reply_rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(AdapterError::Unavailable(
                "simplex websocket closed".to_owned(),
            )),
            Err(_) => Err(AdapterError::Unavailable(
                "simplex command timed out".to_owned(),
            )),
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.close_notify.notify_waiters();
    }
}

/// Default transport: the daemon WebSocket wiring is not part of this
/// crate yet, so every call fails loudly instead of pretending to send.
pub struct UnconfiguredSimplexTransport;

#[async_trait]
impl SimplexTransport for UnconfiguredSimplexTransport {
    async fn send_ws(&self, _payload: &Value) -> Result<(), String> {
        Err(
            "simplex daemon transport not wired (SIMPLEX_WS_URL); see hermes-platforms unresolved"
                .to_owned(),
        )
    }

    async fn call(&self, _payload: &Value) -> Result<Value, String> {
        Err(
            "simplex daemon transport not wired (SIMPLEX_WS_URL); see hermes-platforms unresolved"
                .to_owned(),
        )
    }
}

/// Test double recording payloads and answering canned responses.
pub struct FakeSimplexTransport {
    sent: Mutex<Vec<Value>>,
    calls: Mutex<Vec<Value>>,
    call_response: Value,
    fail: bool,
}

impl FakeSimplexTransport {
    /// Fake answering `call_response` to every command call.
    pub fn new(call_response: Value) -> Self {
        Self {
            sent: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
            call_response,
            fail: false,
        }
    }

    /// Fake failing every operation.
    pub fn failing() -> Self {
        Self {
            sent: Mutex::new(Vec::new()),
            calls: Mutex::new(Vec::new()),
            call_response: Value::Null,
            fail: true,
        }
    }

    /// Fire-and-forget payloads, in order.
    pub fn sent(&self) -> Vec<Value> {
        self.sent.lock().expect("lock").clone()
    }

    /// Command-call payloads, in order.
    pub fn calls(&self) -> Vec<Value> {
        self.calls.lock().expect("lock").clone()
    }
}

#[async_trait]
impl SimplexTransport for FakeSimplexTransport {
    async fn send_ws(&self, payload: &Value) -> Result<(), String> {
        if self.fail {
            return Err("fake simplex transport down".to_owned());
        }
        self.sent.lock().expect("lock").push(payload.clone());
        Ok(())
    }

    async fn call(&self, payload: &Value) -> Result<Value, String> {
        if self.fail {
            return Err("fake simplex transport down".to_owned());
        }
        self.calls.lock().expect("lock").push(payload.clone());
        Ok(self.call_response.clone())
    }
}

/// SimpleX adapter configuration (daemon URL is consumed by the real
/// WebSocket transport when wired; kept here so config shape matches
/// Python's env seeding).
#[derive(Debug, Clone, Default)]
pub struct SimplexConfig {
    /// Daemon WebSocket URL (`SIMPLEX_WS_URL`).
    pub ws_url: Option<String>,
    /// Group allowlist: empty = groups disabled, `"*"` = all (Python gate).
    pub group_allow_from: Vec<String>,
}

impl SimplexConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        let groups = crate::common::resolve_setting(None, "SIMPLEX_GROUP_ALLOWED", "");
        Self {
            ws_url: Some(crate::common::resolve_setting(None, "SIMPLEX_WS_URL", "")),
            group_allow_from: if groups.trim().is_empty() {
                Vec::new()
            } else {
                groups
                    .split(',')
                    .map(|s| s.trim().to_owned())
                    .filter(|s| !s.is_empty())
                    .collect()
            },
        }
    }
}

/// String form of an id field: SimpleX ids arrive as strings or ints.
fn id_string(obj: &Value, key: &str) -> String {
    match obj.get(key) {
        Some(Value::String(s)) => s.trim().to_owned(),
        Some(Value::Number(n)) => n.to_string(),
        _ => String::new(),
    }
}

/// Display name helper (Python `_display_name`):
/// `localDisplayName`, else nested profile `displayName`.
pub fn display_name(obj: &Value, profile_key: &str) -> String {
    if let Some(name) = json_str_nonempty(obj, "localDisplayName") {
        return name;
    }
    obj.get(profile_key)
        .and_then(|p| json_str_nonempty(p, "displayName"))
        .unwrap_or_default()
}

/// Normalise one inbound `newChatItems`-style chat item (Python
/// `_handle_chat_item` subset).
///
/// Returns `Ok(None)` for our own sends (`*Snd` directions), non-
/// `rcvMsgContent` items, empty text on non-media types, unknown chat
/// types, senderless items, and group items outside the allowlist;
/// `Err(Malformed)` only for non-object payloads. Media resolution
/// (file transfers) is not ported: media items dispatch with their
/// caption text (possibly empty).
pub fn parse_chat_item(
    chat_item: &Value,
    group_allow_from: &[String],
) -> Result<Option<InboundMessage>, AdapterError> {
    if !chat_item.is_object() {
        return Err(malformed(PLATFORM, "chat item is not an object"));
    }
    let chat_info = chat_item.get("chatInfo").cloned().unwrap_or(Value::Null);
    let item_data = chat_item.get("chatItem").cloned().unwrap_or(Value::Null);
    let chat_type = json_str(&chat_info, "type");
    let direction = item_data
        .get("chatDir")
        .and_then(|d| d.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if direction == "directSnd" || direction == "groupSnd" {
        return Ok(None);
    }
    let content = item_data.get("content").cloned().unwrap_or(Value::Null);
    if json_str(&content, "type") != "rcvMsgContent" {
        return Ok(None);
    }
    let msg_content = content.get("msgContent").cloned().unwrap_or(Value::Null);
    let msg_type = json_str(&msg_content, "type");
    let text = if TEXT_BEARING_TYPES.contains(&msg_type) {
        json_str(&msg_content, "text").to_owned()
    } else {
        String::new()
    };
    if text.is_empty() && !matches!(msg_type, "image" | "file" | "voice") {
        return Ok(None);
    }
    let (chat_id, sender_id) = match chat_type {
        "direct" => {
            let contact = chat_info.get("contact").cloned().unwrap_or(Value::Null);
            let cid = id_string(&contact, "contactId");
            if !is_decimal_id(&cid) {
                return Ok(None);
            }
            (cid.clone(), cid)
        }
        "group" => {
            let group_info = chat_info.get("groupInfo").cloned().unwrap_or(Value::Null);
            let group_id = id_string(&group_info, "groupId");
            if !is_decimal_id(&group_id) {
                return Ok(None);
            }
            let allowed = !group_allow_from.is_empty()
                && (group_allow_from.iter().any(|g| g == "*")
                    || group_allow_from.iter().any(|g| g == &group_id));
            if !allowed {
                return Ok(None);
            }
            let item_dir = item_data.get("chatDir").cloned().unwrap_or(Value::Null);
            let member = item_dir.get("groupMember").cloned().unwrap_or(Value::Null);
            let member_id = id_string(&member, "memberId");
            if !is_decimal_id(&member_id) {
                return Ok(None);
            }
            (format!("group:{group_id}"), member_id)
        }
        _ => return Ok(None),
    };
    let meta = item_data.get("meta").cloned().unwrap_or(Value::Null);
    let item_id = id_string(&meta, "itemId");
    let message_id = (!item_id.is_empty()).then_some(item_id);
    let ts_raw = first_meta_ts(&meta);
    let timestamp = ts_raw
        .and_then(|s| crate::common::parse_iso8601_secs(&s))
        .unwrap_or_else(now_unix_secs);
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id: sender_id,
        text,
        message_id,
        timestamp,
    }))
}

fn first_meta_ts(meta: &Value) -> Option<String> {
    json_str_nonempty(meta, "itemTs").or_else(|| json_str_nonempty(meta, "createdAt"))
}

fn to_event(msg: InboundMessage) -> Event {
    let kind = if msg.chat_id.starts_with("group:") {
        Kind::Group
    } else {
        Kind::Dm
    };
    let mut event = Event::legacy(msg);
    event.route.kind = kind;
    event
}

struct EventQueue {
    state: Mutex<EventQueueState>,
    capacity: usize,
    changed: Notify,
}

struct EventQueueState {
    queue: VecDeque<Event>,
    closed: bool,
}

impl EventQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(EventQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            capacity: capacity.max(1),
            changed: Notify::new(),
        }
    }

    fn push(&self, event: Event) -> bool {
        {
            let mut state = self.state.lock().expect("event queue lock");
            if state.closed {
                return false;
            }
            while state.queue.len() >= self.capacity {
                state.queue.pop_front();
            }
            state.queue.push_back(event);
        }
        self.changed.notify_one();
        true
    }

    async fn next(&self) -> Option<Event> {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            {
                let mut state = self.state.lock().expect("event queue lock");
                if let Some(event) = state.queue.pop_front() {
                    return Some(event);
                }
                if state.closed {
                    return None;
                }
            }
            notified.await;
        }
    }

    fn close(&self) {
        {
            let mut state = self.state.lock().expect("event queue lock");
            state.closed = true;
        }
        self.changed.notify_waiters();
    }

    fn clear(&self) {
        self.state.lock().expect("event queue lock").queue.clear();
    }
}

/// SimpleX adapter implementing the frozen F3a contract over the
/// daemon transport seam.
pub struct SimplexAdapter {
    transport: Arc<dyn SimplexTransport>,
    config: SimplexConfig,
    inbox: Arc<Inbox>,
    events: Arc<EventQueue>,
    corr_counter: AtomicU64,
    closed: AtomicBool,
}

impl SimplexAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn SimplexTransport>, config: SimplexConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            corr_counter: AtomicU64::new(0),
            closed: AtomicBool::new(false),
        }
    }

    /// Adapter wired to [`UnconfiguredSimplexTransport`] (sends fail
    /// with a clear diagnostic until the daemon transport is wired).
    pub fn unconfigured(config: SimplexConfig) -> Self {
        Self::new(Arc::new(UnconfiguredSimplexTransport), config)
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    fn next_corr_id(&self) -> String {
        let n = self.corr_counter.fetch_add(1, Ordering::Relaxed) + 1;
        make_corr_id(n)
    }

    fn close_queues(&self) {
        self.closed.store(true, Ordering::Release);
        self.inbox.close();
        self.events.close();
    }

    fn ingest_ws_frame(&self, frame: &Value) {
        let payload = frame.get("resp").filter(|v| v.is_object()).unwrap_or(frame);
        match payload.get("type").and_then(Value::as_str) {
            Some("newChatItems") => match payload.get("chatItems") {
                Some(Value::Array(items)) => {
                    for item in items {
                        let _ = self.ingest_chat_item(item);
                    }
                }
                Some(item @ Value::Object(_)) => {
                    let _ = self.ingest_chat_item(item);
                }
                _ => {}
            },
            Some("newChatItem") => {
                if payload.get("chatInfo").is_some() {
                    let _ = self.ingest_chat_item(payload);
                } else if let Some(item @ Value::Object(_)) = payload.get("chatItem") {
                    let _ = self.ingest_chat_item(item);
                }
            }
            _ => {}
        }
    }

    /// Normalise one inbound chat item respecting the group allowlist
    /// and queue it when dispatchable.
    pub fn ingest_chat_item(
        &self,
        chat_item: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_chat_item(chat_item, &self.config.group_allow_from)?;
        if let Some(msg) = &parsed
            && self.inbox.push(msg.clone())
        {
            self.events.push(to_event(msg.clone()));
        }
        Ok(parsed)
    }
}

#[async_trait]
impl PlatformAdapter for SimplexAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    fn limits(&self) -> Limits {
        Limits {
            text: MAX_MESSAGE_LENGTH,
            caption: MAX_MESSAGE_LENGTH,
            utf16: false,
            max_parts: None,
        }
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AdapterError::Unavailable(
                "simplex adapter shut down".to_owned(),
            ));
        }
        if msg.text.trim().is_empty() {
            return Ok(String::new());
        }
        let chunks = chunk_text(&msg.text, MAX_MESSAGE_LENGTH);
        for chunk in chunks {
            let cmd = try_send_cmd(&msg.chat_id, &[text_item(&chunk)])?;
            let payload = json!({ "corrId": self.next_corr_id(), "cmd": cmd });
            self.transport.send_ws_checked(&payload).await?;
        }
        // Fire-and-forget in Python: no daemon acknowledgement id exists.
        Ok(now_millis_string())
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn next_event(&self) -> Option<Event> {
        while let Some(event) = self.events.next().await {
            if !event.msg.timestamp.is_finite() {
                continue;
            }
            return Some(event);
        }
        None
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.close_queues();
        self.transport.close();
        Ok(())
    }

    async fn shutdown(&self) {
        self.close_queues();
        self.transport.close();
        self.inbox.clear();
        self.events.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outbound(chat: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_builds_structured_send_cmd_for_direct_and_group() {
        let fake = Arc::new(FakeSimplexTransport::new(Value::Null));
        let adapter = SimplexAdapter::new(fake.clone(), SimplexConfig::default());
        let receipt = adapter
            .send(&outbound("5", "hello simplex"))
            .await
            .expect("ok");
        assert!(!receipt.is_empty());
        let sent = fake.sent();
        assert_eq!(sent.len(), 1);
        let cmd = sent[0]["cmd"].as_str().expect("cmd");
        assert!(cmd.starts_with("/_send @5 json "), "cmd: {cmd}");
        let items: Value =
            serde_json::from_str(cmd.strip_prefix("/_send @5 json ").expect("prefix"))
                .expect("items json");
        assert_eq!(
            items,
            json!([{"msgContent":{"type":"text","text":"hello simplex"}}])
        );
        assert!(
            sent[0]["corrId"]
                .as_str()
                .expect("corrId")
                .starts_with("hermes-")
        );

        adapter
            .send(&outbound("group:42", "group hi"))
            .await
            .expect("ok");
        let cmd2 = fake.sent()[1]["cmd"].as_str().expect("cmd2").to_owned();
        assert!(cmd2.starts_with("/_send #42 json "), "cmd2: {cmd2}");
        // Corr ids are distinct across sends.
        assert_ne!(fake.sent()[0]["corrId"], fake.sent()[1]["corrId"]);
    }

    #[tokio::test]
    async fn transport_failure_and_unconfigured_default_are_errors() {
        let failing = Arc::new(FakeSimplexTransport::failing());
        let adapter = SimplexAdapter::new(failing, SimplexConfig::default());
        let err = adapter
            .send(&outbound("5", "x"))
            .await
            .expect_err("must fail");
        assert!(matches!(err, AdapterError::Platform { .. }) && err.to_string().contains("down"));

        let unconfigured = SimplexAdapter::unconfigured(SimplexConfig::default());
        let err = unconfigured
            .send(&outbound("5", "x"))
            .await
            .expect_err("must fail loudly");
        assert!(err.to_string().contains("not wired"), "got: {err}");
    }

    #[tokio::test]
    async fn send_rejects_non_numeric_chat_ids_and_chunks_over_8000() {
        let fake = Arc::new(FakeSimplexTransport::new(Value::Null));
        let adapter = SimplexAdapter::new(fake.clone(), SimplexConfig::default());
        assert_eq!(adapter.limits().text, MAX_MESSAGE_LENGTH);

        for bad in ["alice", "5 /delete", "group:", "group:abc", "-1", "", " 5"] {
            let err = adapter
                .send(&outbound(bad, "hi"))
                .await
                .expect_err("non-numeric target must fail");
            assert!(
                matches!(err, AdapterError::Malformed { .. }),
                "target {bad:?} gave {err:?}"
            );
        }
        assert!(fake.sent().is_empty());

        let long = "a".repeat(MAX_MESSAGE_LENGTH + 250);
        adapter.send(&outbound("5", &long)).await.expect("ok");
        let sent = fake.sent();
        assert_eq!(sent.len(), 2);
        let mut rebuilt = String::new();
        for payload in sent {
            let cmd = payload["cmd"].as_str().expect("cmd");
            let items: Value =
                serde_json::from_str(cmd.strip_prefix("/_send @5 json ").expect("prefix"))
                    .expect("items json");
            let piece = items[0]["msgContent"]["text"].as_str().expect("text");
            assert!(piece.chars().count() <= MAX_MESSAGE_LENGTH);
            rebuilt.push_str(piece);
        }
        assert_eq!(rebuilt, long);
    }

    #[tokio::test]
    async fn ingest_ws_frame_handles_resp_top_level_and_group_events() {
        let fake = Arc::new(FakeSimplexTransport::new(Value::Null));
        let adapter = SimplexAdapter::new(
            fake,
            SimplexConfig {
                ws_url: None,
                group_allow_from: vec!["42".to_owned()],
            },
        );
        // Single-object newChatItems at top level.
        let mut dm = direct_item("single-obj");
        dm["chatItem"]["meta"]["itemId"] = json!(101);
        adapter.ingest_ws_frame(&json!({
            "type": "newChatItems",
            "chatItems": dm
        }));
        // Wrapped newChatItem for an allowed group.
        adapter.ingest_ws_frame(&json!({
            "resp": {
                "type": "newChatItem",
                "chatItem": {
                    "chatInfo": {"type": "group", "groupInfo": {"groupId": 42}},
                    "chatItem": {
                        "chatDir": {"type": "groupRcv", "groupMember": {"memberId": 9}},
                        "meta": {"itemId": 202},
                        "content": {"type": "rcvMsgContent", "msgContent": {"type": "text", "text": "grp"}}
                    }
                }
            }
        }));
        // Flat newChatItem envelope.
        let mut flat = direct_item("flat-item");
        flat["type"] = json!("newChatItem");
        flat["chatItem"]["meta"]["itemId"] = json!(303);
        adapter.ingest_ws_frame(&flat);

        let e1 = adapter.next_event().await.expect("e1");
        assert_eq!(e1.event_id, "101");
        assert_eq!(e1.route.kind, Kind::Dm);
        assert_eq!(e1.msg.text, "single-obj");

        let e2 = adapter.next_event().await.expect("e2");
        assert_eq!(e2.event_id, "202");
        assert_eq!(e2.route.kind, Kind::Group);
        assert_eq!(e2.route.chat, "group:42");
        assert_eq!(e2.msg.user_id, "9");

        let e3 = adapter.next_event().await.expect("e3");
        assert_eq!(e3.event_id, "303");
        assert_eq!(e3.route.kind, Kind::Dm);
        assert_eq!(e3.msg.text, "flat-item");
    }

    #[tokio::test]
    async fn ws_transport_correlates_call_and_skips_inbox() {
        use tokio::net::TcpListener;
        use tokio_tungstenite::accept_async;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.expect("accept");
            let mut socket = accept_async(stream).await.expect("ws accept");
            let msg = socket.next().await.expect("frame").expect("ws ok");
            let Message::Text(text) = msg else {
                panic!("expected text frame");
            };
            let req = serde_json::from_str::<Value>(text.as_str()).expect("json");
            let corr_id = req["corrId"].as_str().expect("corrId").to_owned();
            // Include a newChatItems body in the correlated reply to verify it never enters inbox.
            let mut reply_item = direct_item("should-not-queue");
            reply_item["chatItem"]["meta"]["itemId"] = json!(999);
            let reply = json!({
                "corrId": corr_id,
                "resp": {
                    "type": "newChatItems",
                    "chatItems": [reply_item]
                }
            });
            socket
                .send(Message::Text(reply.to_string().into()))
                .await
                .expect("send reply");
            tokio::time::sleep(Duration::from_millis(100)).await;
        });

        let ws_url = format!("ws://127.0.0.1:{port}");
        let ws = Arc::new(WsSimplexTransport::new(ws_url.clone()));
        let adapter = Arc::new(SimplexAdapter::new(
            ws.clone(),
            SimplexConfig {
                ws_url: Some(ws_url),
                group_allow_from: Vec::new(),
            },
        ));
        let worker = tokio::spawn({
            let ws = Arc::clone(&ws);
            let adapter = Arc::clone(&adapter);
            async move { ws.run_ws_loop(adapter).await }
        });

        let resp = tokio::time::timeout(
            Duration::from_secs(5),
            ws.call_checked(&json!({"cmd": "/tail"})),
        )
        .await
        .expect("call completes")
        .expect("call ok");
        assert_eq!(resp["resp"]["type"], "newChatItems");

        // Correlated reply did not enter the inbox or event queue.
        assert!(adapter.next_inbound().await.is_none());
        adapter.quiesce().await.expect("quiesce ok");
        assert!(adapter.next_event().await.is_none());
        tokio::time::timeout(Duration::from_secs(5), worker)
            .await
            .expect("worker exits promptly on quiesce")
            .expect("worker joins cleanly");
        server.abort();
    }

    fn direct_item(text: &str) -> Value {
        json!({
            "chatInfo": {"type": "direct", "contact": {"contactId": 7, "localDisplayName": "Alice"}},
            "chatItem": {
                "chatDir": {"type": "directRcv"},
                "meta": {"itemTs": "2026-01-02T03:04:05Z"},
                "content": {"type": "rcvMsgContent", "msgContent": {"type": "text", "text": text}}
            }
        })
    }

    #[test]
    fn parse_direct_chat_item() {
        let msg = parse_chat_item(&direct_item("hi simplex"), &[])
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "simplex");
        assert_eq!(msg.chat_id, "7");
        assert_eq!(msg.user_id, "7");
        assert_eq!(msg.text, "hi simplex");
        assert_eq!(msg.timestamp, 1_767_323_045.0);
    }

    #[test]
    fn parse_group_item_respects_allowlist() {
        let group_item = json!({
            "chatInfo": {"type": "group", "groupInfo": {"groupId": 42}},
            "chatItem": {
                "chatDir": {"type": "groupRcv", "groupMember": {"memberId": 9}},
                "content": {"type": "rcvMsgContent", "msgContent": {"type": "text", "text": "group msg"}}
            }
        });
        // No allowlist -> groups disabled (Python).
        assert!(parse_chat_item(&group_item, &[]).expect("ok").is_none());
        // Wrong id -> disabled.
        assert!(
            parse_chat_item(&group_item, &["43".to_owned()])
                .expect("ok")
                .is_none()
        );
        // "*" or exact id -> dispatchable as group:<id>.
        for allow in [vec!["*".to_owned()], vec!["42".to_owned()]] {
            let msg = parse_chat_item(&group_item, &allow)
                .expect("ok")
                .expect("allowed");
            assert_eq!(msg.chat_id, "group:42");
            assert_eq!(msg.user_id, "9");
            assert_eq!(msg.text, "group msg");
        }
    }

    #[test]
    fn parse_filters_and_malformed() {
        // Own sends dropped.
        let mut own = direct_item("mine");
        own["chatItem"]["chatDir"]["type"] = json!("directSnd");
        assert!(parse_chat_item(&own, &[]).expect("ok").is_none());
        let mut own_group = direct_item("mine");
        own_group["chatItem"]["chatDir"]["type"] = json!("groupSnd");
        assert!(parse_chat_item(&own_group, &[]).expect("ok").is_none());
        // Non-rcvMsgContent dropped.
        let mut other = direct_item("x");
        other["chatItem"]["content"]["type"] = json!("rcvDeleted");
        assert!(parse_chat_item(&other, &[]).expect("ok").is_none());
        // Empty text on text type dropped; image type dispatches captionless.
        assert!(
            parse_chat_item(&direct_item(""), &[])
                .expect("ok")
                .is_none()
        );
        let mut image = direct_item("");
        image["chatItem"]["content"]["msgContent"]["type"] = json!("image");
        let img = parse_chat_item(&image, &[])
            .expect("ok")
            .expect("media dispatches");
        assert_eq!(img.text, "");
        // Unknown chat type dropped; non-object malformed.
        let mut unknown = direct_item("x");
        unknown["chatInfo"]["type"] = json!("noteToSelf");
        assert!(parse_chat_item(&unknown, &[]).expect("ok").is_none());
        assert!(matches!(
            parse_chat_item(&Value::String("junk".to_owned()), &[]),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_chat_item(&Value::Null, &[]),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn display_name_and_cmd_helpers() {
        assert_eq!(
            display_name(&json!({"localDisplayName":"Al"}), "profile"),
            "Al"
        );
        assert_eq!(
            display_name(&json!({"profile":{"displayName":"Alice"}}), "profile"),
            "Alice"
        );
        assert_eq!(
            send_cmd("bob", &[text_item("x")]),
            "/_send @bob json [{\"msgContent\":{\"type\":\"text\",\"text\":\"x\"}}]"
        );
        assert!(make_corr_id(3).starts_with("hermes-3-"));
    }

    #[tokio::test]
    async fn ingest_queues_inbound() {
        let fake = Arc::new(FakeSimplexTransport::new(Value::Null));
        let adapter = SimplexAdapter::new(fake, SimplexConfig::default());
        let queued = adapter
            .ingest_chat_item(&direct_item("queued"))
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
        assert!(adapter.next_inbound().await.is_none());
    }
}
