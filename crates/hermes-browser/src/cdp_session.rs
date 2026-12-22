//! Persistent, multiplexed CDP session (feature `cdp`, plan 08 G1a).
//!
//! [`CdpSession`] owns one browser websocket through a single actor
//! task and multiplexes concurrent [`CdpSession::call`]s over it:
//! every command carries a unique id, replies route back through a
//! pending-request table of oneshots, and CDP events flow on an
//! independent bounded broadcast channel that never blocks commands.
//!
//! Close semantics: the socket closing, a fatal protocol violation,
//! or [`CdpSession::close`] fails every pending and queued call,
//! marks every handle closed, and makes every event receiver return
//! [`CdpClientError::Closed`]. There is no reconnect and no resume:
//! a dead session stays dead so a later lane (G2) can never resume
//! a credential operation on a fresh socket by accident.
//!
//! Bounds (threat sketch: every admitted RPC stays bounded):
//!
//! * Inbound text frames admit the existing screenshot budget —
//!   [`MAX_FRAME_BYTES`] fits an 8 MiB base64 payload (the tool-level
//!   `BROWSER_SCREENSHOT_MAX_BASE64_CHARS` in `hermes-tools`) plus
//!   JSON framing slack. A larger frame is a fatal protocol
//!   violation and closes the session.
//! * All other input is capped small: outbound params
//!   ([`MAX_CALL_PARAMS_BYTES`]), delivered event params
//!   ([`MAX_EVENT_PARAMS_BYTES`]), method/session id lengths, the
//!   command queue ([`MAX_COMMAND_QUEUE`]), the pending-request
//!   table ([`MAX_PENDING_REQUESTS`]), and the event buffer
//!   ([`MAX_EVENT_BUFFER`]). Oversize outbound input is refused
//!   client-side; oversize events are dropped without harming the
//!   session; queue saturation answers [`CdpClientError::Saturated`].
//!
//! Event dispatch is by attached session: the actor learns
//! session→target mappings from flatten-mode attach traffic (and
//! `Target.attachedToTarget`), tags every delivered event, and drops
//! events for sessions that were never attached. It also tracks
//! target closure and a top-level document generation per session
//! for G2's page binding. Consumers that fall behind get
//! [`CdpClientError::Lagged`] and must invalidate their derived
//! snapshot and re-read; the actor's own snapshot stays
//! authoritative because it observes the full stream.
//!
//! Locking: the call path holds no lock at all (channels plus one
//! atomic id counter). The shared snapshot mutex is taken only for
//! map pokes, never across an `.await`.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::{
    Arc, Mutex, MutexGuard,
    atomic::{AtomicU64, Ordering},
};

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::{broadcast, mpsc, oneshot, watch};
use tokio::time::{Instant, sleep_until, timeout_at};
use tokio_tungstenite::tungstenite::Message;

use crate::cdp_client::{BoxWs, CdpClientError, reason};

/// Depth of the actor command queue. `try_send` past this answers
/// [`CdpClientError::Saturated`] instead of growing memory.
const MAX_COMMAND_QUEUE: usize = 64;
/// Cap on in-flight commands awaiting replies. Past this the actor
/// answers [`CdpClientError::Saturated`] without sending.
const MAX_PENDING_REQUESTS: usize = 256;
/// Event broadcast buffer per session. A consumer more than this
/// many events behind gets [`CdpClientError::Lagged`].
const MAX_EVENT_BUFFER: usize = 256;
/// Largest accepted inbound text frame: the existing 8 MiB
/// screenshot base64 budget plus JSON framing slack. Screenshot
/// replies are the only legitimately large inbound payload; a
/// larger frame closes the session (fail closed, never truncate).
const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024 + 64 * 1024;
/// Largest serialized `params` of a delivered event. Larger event
/// params are dropped (the session survives; only that event dies).
const MAX_EVENT_PARAMS_BYTES: usize = 64 * 1024;
/// Largest serialized outbound call params. Screenshot *requests*
/// are tiny; only replies are big, so 1 MiB is generous.
const MAX_CALL_PARAMS_BYTES: usize = 1024 * 1024;
/// Longest accepted CDP method name (`Page.captureScreenshot` ≈ 22).
const MAX_METHOD_CHARS: usize = 128;
/// Longest accepted session id (real ones are short hex).
const MAX_SESSION_ID_CHARS: usize = 256;

/// A CDP event, tagged with the attached session and target it was
/// dispatched by. Browser-level events (`Target.*`) carry no
/// session id; their target is read from `params` when present.
#[derive(Debug, Clone)]
pub struct CdpEvent {
    /// Flatten-mode session id, for session-scoped events.
    pub session_id: Option<String>,
    /// Owning target id, resolved through the attach table (session
    /// events) or `params` (browser-level events).
    pub target_id: Option<String>,
    /// CDP event name, e.g. `Page.javascriptDialogOpening`.
    pub method: String,
    /// Event params (capped at [`MAX_EVENT_PARAMS_BYTES`]).
    pub params: Value,
}

/// Bounded receiver for a session's CDP events. Each
/// [`CdpSession::subscribe`] call gets an independent cursor starting
/// at the current tail; lagging more than [`MAX_EVENT_BUFFER`]
/// behind yields [`CdpClientError::Lagged`], and a closed session
/// yields [`CdpClientError::Closed`].
pub struct CdpEventReceiver {
    rx: broadcast::Receiver<CdpEvent>,
    closed: watch::Receiver<bool>,
}

impl CdpEventReceiver {
    /// Receive the next event. See the type docs for `Lagged` (the
    /// caller must invalidate its derived snapshot and re-read) and
    /// `Closed` (the session is gone; no reconnect follows).
    pub async fn recv(&mut self) -> Result<CdpEvent, CdpClientError> {
        loop {
            if *self.closed.borrow() {
                return Err(CdpClientError::Closed);
            }
            tokio::select! {
                changed = self.closed.changed() => {
                    // Err means the actor died without flagging: closed too.
                    // Ok means re-check the flag (spurious wakeups are fine).
                    if changed.is_err() {
                        return Err(CdpClientError::Closed);
                    }
                }
                message = self.rx.recv() => {
                    return match message {
                        Ok(event) => Ok(event),
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            Err(CdpClientError::Lagged)
                        }
                        Err(broadcast::error::RecvError::Closed) => {
                            Err(CdpClientError::Closed)
                        }
                    };
                }
            }
        }
    }
}

/// Actor-maintained snapshot: observed from the full event stream
/// plus attach traffic, so it stays authoritative even when a
/// consumer lags. Read through the `CdpSession` accessors (G2 page
/// binding); every access below takes the mutex for a map poke only.
#[derive(Debug, Default)]
struct SessionSnapshot {
    /// sessionId → targetId for flatten-mode attached sessions.
    attached: HashMap<String, String>,
    /// Targets reported closed, destroyed, or crashed.
    closed_targets: HashSet<String>,
    /// Top-level document generation per sessionId: bumped on each
    /// top-frame navigation and each load event (a binding epoch).
    document_generation: HashMap<String, u64>,
    /// Main (top-level) frame id per sessionId, from the latest
    /// top-frame `Page.frameNavigated`. Subframe navigations never
    /// overwrite it. G2e binds a fill to this frame so a same-origin
    /// navigation to a new document invalidates the binding even
    /// before the generation bump is observed.
    main_frames: HashMap<String, String>,
}

fn lock(snapshot: &Arc<Mutex<SessionSnapshot>>) -> MutexGuard<'_, SessionSnapshot> {
    snapshot
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A command awaiting its reply in the pending-request table.
struct PendingCall {
    reply: oneshot::Sender<Result<Value, CdpClientError>>,
    deadline: Instant,
    /// Method name, for the timeout error if the deadline passes.
    method: String,
    /// `Some(targetId)` when this command is `Target.attachToTarget`,
    /// so the actor learns the session→target mapping from the reply
    /// without any shared-state write on the call path.
    attach_target: Option<String>,
}

enum ActorCmd {
    Call {
        id: u64,
        session_id: Option<String>,
        method: String,
        params: Value,
        deadline: Instant,
        reply: oneshot::Sender<Result<Value, CdpClientError>>,
    },
    Cancel {
        id: u64,
    },
    Shutdown,
}

struct SessionInner {
    cmd_tx: mpsc::Sender<ActorCmd>,
    event_tx: broadcast::Sender<CdpEvent>,
    snapshot: Arc<Mutex<SessionSnapshot>>,
    closed: watch::Receiver<bool>,
    next_id: AtomicU64,
}

/// A persistent, multiplexed CDP session over one browser websocket.
///
/// One actor task owns the socket; clones share it. Commands are
/// multiplexed by id with per-call deadlines, events arrive on
/// receivers from [`Self::subscribe`], and closing the session (or
/// losing the socket) invalidates every outstanding handle at once.
#[derive(Clone)]
pub struct CdpSession {
    inner: Arc<SessionInner>,
}

impl CdpSession {
    /// Connect to a CDP browser websocket URL (`ws://` or `wss://`)
    /// and spawn the actor that owns the socket. The URL is never
    /// echoed into errors (it may carry credentials).
    pub async fn connect(url: &str) -> Result<Self, CdpClientError> {
        let (ws, _response) = tokio_tungstenite::connect_async(url)
            .await
            .map_err(|e| CdpClientError::Connect(reason(&e)))?;
        let (cmd_tx, cmd_rx) = mpsc::channel(MAX_COMMAND_QUEUE);
        let (event_tx, _) = broadcast::channel(MAX_EVENT_BUFFER);
        let (closed_tx, closed_rx) = watch::channel(false);
        let snapshot = Arc::new(Mutex::new(SessionSnapshot::default()));
        let inner = Arc::new(SessionInner {
            cmd_tx,
            event_tx: event_tx.clone(),
            snapshot: Arc::clone(&snapshot),
            closed: closed_rx,
            next_id: AtomicU64::new(1),
        });
        tokio::spawn(actor_loop(ws, cmd_rx, event_tx, snapshot, closed_tx));
        Ok(Self { inner })
    }

    /// Subscribe to the session's event stream. Subscribe before
    /// attaching to avoid missing early events for a session.
    pub fn subscribe(&self) -> CdpEventReceiver {
        CdpEventReceiver {
            rx: self.inner.event_tx.subscribe(),
            closed: self.inner.closed.clone(),
        }
    }

    /// Multiplexed CDP call: browser-level when `session_id` is
    /// `None`, session-scoped otherwise. Returns the `result`; a CDP
    /// `error` object becomes [`CdpClientError::Remote`] with the
    /// same code/message mapping as `CdpClient::call_inner`.
    ///
    /// The call holds no lock while waiting. Past `deadline` the
    /// caller gets [`CdpClientError::Timeout`] and the request is
    /// removed from the pending table (the actor's sweep is the
    /// backstop, so abandoned calls never leak entries).
    pub async fn call(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        deadline: Instant,
    ) -> Result<Value, CdpClientError> {
        if *self.inner.closed.borrow() {
            return Err(CdpClientError::Closed);
        }
        if method.len() > MAX_METHOD_CHARS {
            return Err(CdpClientError::Protocol(format!(
                "cdp method over {MAX_METHOD_CHARS} chars refused"
            )));
        }
        if session_id.is_some_and(|s| s.len() > MAX_SESSION_ID_CHARS) {
            return Err(CdpClientError::Protocol(format!(
                "cdp session id over {MAX_SESSION_ID_CHARS} chars refused"
            )));
        }
        if serialized_len(&params) > MAX_CALL_PARAMS_BYTES {
            return Err(CdpClientError::Protocol(format!(
                "cdp params over {MAX_CALL_PARAMS_BYTES} bytes refused"
            )));
        }
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let (reply_tx, reply_rx) = oneshot::channel();
        let cmd = ActorCmd::Call {
            id,
            session_id: session_id.map(str::to_owned),
            method: method.to_owned(),
            params,
            deadline,
            reply: reply_tx,
        };
        match self.inner.cmd_tx.try_send(cmd) {
            Ok(()) => {}
            Err(mpsc::error::TrySendError::Full(_)) => {
                return Err(CdpClientError::Saturated);
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(CdpClientError::Closed);
            }
        }
        match timeout_at(deadline, reply_rx).await {
            Ok(Ok(outcome)) => outcome,
            // The actor dropped the reply without answering: it is gone.
            Ok(Err(_)) => Err(CdpClientError::Closed),
            Err(_) => {
                let _ = self.inner.cmd_tx.try_send(ActorCmd::Cancel { id });
                Err(CdpClientError::Timeout(method.to_owned()))
            }
        }
    }

    /// Attach (flatten mode) to a target and enable `Page` and
    /// `Runtime` on the new session so observed sessions emit the
    /// dialog, lifecycle, and console events later lanes consume.
    /// Returns the session id. The mapping is recorded before the
    /// enables so events arriving mid-attach dispatch correctly.
    pub async fn attach_to_target(
        &self,
        target_id: &str,
        deadline: Instant,
    ) -> Result<String, CdpClientError> {
        let attached = self
            .call(
                None,
                "Target.attachToTarget",
                json!({ "targetId": target_id, "flatten": true }),
                deadline,
            )
            .await?;
        let session_id = attached
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| CdpClientError::Protocol("attach reply carried no sessionId".into()))?;
        lock(&self.inner.snapshot)
            .attached
            .insert(session_id.clone(), target_id.to_owned());
        self.call(Some(&session_id), "Page.enable", json!({}), deadline)
            .await?;
        self.call(Some(&session_id), "Runtime.enable", json!({}), deadline)
            .await?;
        Ok(session_id)
    }

    /// Resolve the target a session is attached to, if known.
    pub fn target_of_session(&self, session_id: &str) -> Option<String> {
        lock(&self.inner.snapshot).attached.get(session_id).cloned()
    }

    /// Whether the target was reported closed, destroyed, or crashed.
    pub fn is_target_closed(&self, target_id: &str) -> bool {
        lock(&self.inner.snapshot)
            .closed_targets
            .contains(target_id)
    }

    /// Top-level document generation for a session (0 = never
    /// observed). G2 binds fills to this epoch: any navigation or
    /// load moves it, invalidating a stale binding.
    pub fn document_generation(&self, session_id: &str) -> u64 {
        lock(&self.inner.snapshot)
            .document_generation
            .get(session_id)
            .copied()
            .unwrap_or(0)
    }

    /// Main (top-level) frame id last observed for a session, if
    /// any top-frame navigation was seen. G2e page binding compares
    /// this alongside [`Self::document_generation`].
    pub fn main_frame_of_session(&self, session_id: &str) -> Option<String> {
        lock(&self.inner.snapshot)
            .main_frames
            .get(session_id)
            .cloned()
    }

    /// Whether the session is closed (socket lost, protocol
    /// violation, or [`Self::close`]). Closed is terminal.
    pub fn is_closed(&self) -> bool {
        *self.inner.closed.borrow()
    }

    /// Close the session: pending and queued calls fail, event
    /// receivers report closed, and every clone observes it. Best
    /// effort when already closed; dropping all handles closes too.
    pub fn close(&self) {
        let _ = self.inner.cmd_tx.try_send(ActorCmd::Shutdown);
    }
}
/// The single owner of the websocket: multiplexes commands by id,
/// sweeps expired requests, dispatches events by attached session,
/// and on exit fails every waiter with the shutdown cause.
async fn actor_loop(
    mut ws: BoxWs,
    mut cmd_rx: mpsc::Receiver<ActorCmd>,
    event_tx: broadcast::Sender<CdpEvent>,
    snapshot: Arc<Mutex<SessionSnapshot>>,
    closed_tx: watch::Sender<bool>,
) {
    let mut pending: HashMap<u64, PendingCall> = HashMap::new();
    let mut shutdown: Option<CdpClientError> = None;
    loop {
        let sweep_at = pending.values().map(|call| call.deadline).min();
        tokio::select! {
            biased;
            cmd = cmd_rx.recv() => {
                match cmd {
                    Some(ActorCmd::Call { id, session_id, method, params, deadline, reply }) => {
                        if deadline <= Instant::now() {
                            let _ = reply.send(Err(CdpClientError::Timeout(method)));
                        } else if pending.len() >= MAX_PENDING_REQUESTS {
                            let _ = reply.send(Err(CdpClientError::Saturated));
                        } else {
                            let attach_target = (method == "Target.attachToTarget")
                                .then(|| {
                                    params
                                        .get("targetId")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_owned()
                                })
                                .filter(|target| !target.is_empty());
                            let mut frame = json!({ "id": id, "method": method, "params": params });
                            if let Some(session) = &session_id {
                                frame["sessionId"] = Value::String(session.clone());
                            }
                            match ws.send(Message::Text(frame.to_string().into())).await {
                                Ok(()) => {
                                    pending.insert(id, PendingCall { reply, deadline, method, attach_target });
                                }
                                Err(e) => {
                                    let cause = CdpClientError::Transport(reason(&e));
                                    let _ = reply.send(Err(cause.clone()));
                                    shutdown = Some(cause);
                                    break;
                                }
                            }
                        }
                    }
                    Some(ActorCmd::Cancel { id }) => {
                        pending.remove(&id);
                    }
                    Some(ActorCmd::Shutdown) | None => break,
                }
            }
            frame = ws.next() => {
                match frame {
                    Some(Ok(Message::Text(text))) => {
                        if let Err(cause) =
                            handle_text_frame(&text, &mut pending, &event_tx, &snapshot)
                        {
                            shutdown = Some(cause);
                            break;
                        }
                    }
                    // Binary/ping/pong carry no CDP content; same as CdpClient.
                    Some(Ok(_)) => {}
                    Some(Err(e)) => {
                        shutdown = Some(CdpClientError::Transport(reason(&e)));
                        break;
                    }
                    None => break,
                }
            }
            _ = async {
                match sweep_at {
                    Some(at) => sleep_until(at).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                let now = Instant::now();
                let expired: Vec<u64> = pending
                    .iter()
                    .filter(|(_, call)| call.deadline <= now)
                    .map(|(id, _)| *id)
                    .collect();
                for id in expired {
                    if let Some(call) = pending.remove(&id) {
                        let _ = call.reply.send(Err(CdpClientError::Timeout(call.method)));
                    }
                }
            }
        }
    }
    // Fail everything with the shutdown cause (default: closed). No
    // new command can sneak past: the channel is closed first, then
    // the backlog is drained, so every queued call is answered.
    cmd_rx.close();
    while let Some(cmd) = cmd_rx.recv().await {
        if let ActorCmd::Call { reply, .. } = cmd {
            let _ = reply.send(Err(shutdown.clone().unwrap_or(CdpClientError::Closed)));
        }
    }
    for (_, call) in pending.drain() {
        let _ = call
            .reply
            .send(Err(shutdown.clone().unwrap_or(CdpClientError::Closed)));
    }
    let _ = closed_tx.send(true);
}

/// Route one inbound text frame. Replies complete by id (stale or
/// unknown ids are dropped); events dispatch by attached session.
/// Returns `Err(cause)` only for fatal violations — an oversize
/// frame or invalid JSON — which close the session fail-closed.
fn handle_text_frame(
    text: &str,
    pending: &mut HashMap<u64, PendingCall>,
    event_tx: &broadcast::Sender<CdpEvent>,
    snapshot: &Arc<Mutex<SessionSnapshot>>,
) -> Result<(), CdpClientError> {
    if text.len() > MAX_FRAME_BYTES {
        return Err(CdpClientError::Protocol(format!(
            "inbound frame exceeded {MAX_FRAME_BYTES} bytes"
        )));
    }
    let value: Value = serde_json::from_str(text)
        .map_err(|e| CdpClientError::Protocol(format!("invalid frame JSON: {e}")))?;
    if let Some(id) = value.get("id").and_then(Value::as_u64) {
        if let Some(call) = pending.remove(&id) {
            if let Some(target_id) = call.attach_target
                && let Some(session_id) = value
                    .get("result")
                    .and_then(|result| result.get("sessionId"))
                    .and_then(Value::as_str)
            {
                lock(snapshot)
                    .attached
                    .insert(session_id.to_owned(), target_id);
            }
            let outcome = match value.get("error") {
                Some(error) => Err(CdpClientError::Remote {
                    code: error.get("code").and_then(Value::as_i64).unwrap_or(-1),
                    message: error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown cdp error")
                        .to_owned(),
                }),
                None => Ok(value.get("result").cloned().unwrap_or(Value::Null)),
            };
            let _ = call.reply.send(outcome);
        }
        return Ok(());
    }
    let Some(method) = value.get("method").and_then(Value::as_str) else {
        return Ok(()); // Neither reply nor event: drop.
    };
    let params = value.get("params").cloned().unwrap_or(Value::Null);
    if serialized_len(&params) > MAX_EVENT_PARAMS_BYTES {
        return Ok(()); // Oversize event: drop it, keep the session.
    }
    let session_id = value
        .get("sessionId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut guard = lock(snapshot);
    let target_id = match &session_id {
        Some(session) => match guard.attached.get(session) {
            Some(target) => Some(target.clone()),
            // Unknown session: never leak another target's events.
            None => return Ok(()),
        },
        None => params
            .get("targetId")
            .and_then(Value::as_str)
            .or_else(|| {
                params
                    .get("targetInfo")
                    .and_then(|info| info.get("targetId"))
                    .and_then(Value::as_str)
            })
            .map(str::to_owned),
    };
    match method {
        "Target.attachedToTarget" => {
            if let (Some(session), Some(target)) = (
                params.get("sessionId").and_then(Value::as_str),
                params
                    .get("targetInfo")
                    .and_then(|info| info.get("targetId"))
                    .and_then(Value::as_str),
            ) {
                guard.attached.insert(session.to_owned(), target.to_owned());
            }
        }
        "Target.detachedFromTarget" => {
            if let Some(session) = params.get("sessionId").and_then(Value::as_str) {
                guard.attached.remove(session);
                guard.main_frames.remove(session);
            }
        }
        "Target.targetDestroyed" | "Target.targetCrashed" | "Target.targetClosed" => {
            if let Some(target) = params.get("targetId").and_then(Value::as_str) {
                guard.closed_targets.insert(target.to_owned());
                let doomed: Vec<String> = guard
                    .attached
                    .iter()
                    .filter(|(_, attached)| *attached == target)
                    .map(|(session, _)| session.clone())
                    .collect();
                guard.attached.retain(|_, attached| attached != target);
                for session in doomed {
                    guard.main_frames.remove(&session);
                }
            }
        }
        "Page.loadEventFired" => {
            if let Some(session) = &session_id {
                *guard
                    .document_generation
                    .entry(session.clone())
                    .or_insert(0) += 1;
            }
        }
        "Page.frameNavigated" => {
            let top_level = params
                .get("frame")
                .and_then(|frame| frame.get("parentId"))
                .is_none();
            if top_level && let Some(session) = &session_id {
                *guard
                    .document_generation
                    .entry(session.clone())
                    .or_insert(0) += 1;
                if let Some(frame_id) = params
                    .get("frame")
                    .and_then(|frame| frame.get("id"))
                    .and_then(Value::as_str)
                {
                    guard
                        .main_frames
                        .insert(session.clone(), frame_id.to_owned());
                }
            }
        }
        _ => {}
    }
    drop(guard);
    let _ = event_tx.send(CdpEvent {
        session_id,
        target_id,
        method: method.to_owned(),
        params,
    });
    Ok(())
}

/// Exact serialized JSON size without materializing the string, so
/// a hostile multi-megabyte value costs CPU to measure but never a
/// matching allocation before the cap refuses it.
fn serialized_len(value: &Value) -> usize {
    struct CountWriter(usize);
    impl Write for CountWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = CountWriter(0);
    let _ = serde_json::to_writer(&mut counter, value);
    counter.0
}

#[cfg(test)]
mod tests {
    use futures_util::{SinkExt, StreamExt};
    use serde_json::{Value, json};
    use std::time::Duration;
    use tokio::net::TcpListener;
    use tokio::time::{Instant, timeout};
    use tokio_tungstenite::tungstenite::Message;

    use super::{CdpSession, MAX_PENDING_REQUESTS};
    use crate::cdp_client::CdpClientError;

    type Ws = tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>;

    async fn accept_one(listener: TcpListener) -> Ws {
        let (stream, _) = listener.accept().await.expect("accept");
        tokio_tungstenite::accept_async(stream)
            .await
            .expect("handshake")
    }

    async fn reply(ws: &mut Ws, id: &Value, result: Value) {
        ws.send(Message::Text(
            json!({ "id": id, "result": result }).to_string().into(),
        ))
        .await
        .expect("send reply");
    }

    async fn reply_error(ws: &mut Ws, id: &Value, code: i64, message: String) {
        ws.send(Message::Text(
            json!({ "id": id, "error": { "code": code, "message": message } })
                .to_string()
                .into(),
        ))
        .await
        .expect("send error reply");
    }

    fn eval_result(expr: &str) -> Value {
        if expr.contains("1+1") {
            json!({ "result": { "type": "number", "value": 2 } })
        } else if expr.contains("2+2") {
            json!({ "result": { "type": "number", "value": 4 } })
        } else {
            json!({ "result": { "type": "boolean", "value": true } })
        }
    }

    /// Holds the first `Runtime.evaluate`, emits a dialog-opening event
    /// while it waits, and only answers once a second command arrives.
    async fn spawn_stall_fake() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let mut ws = accept_one(listener).await;
            let mut held: Option<(Value, String)> = None;
            while let Some(Ok(Message::Text(text))) = ws.next().await {
                let req: Value = serde_json::from_str(&text).expect("req json");
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                let method = req
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                match method.as_str() {
                    "Target.attachToTarget" => {
                        reply(&mut ws, &id, json!({ "sessionId": "S1" })).await;
                    }
                    "Page.enable" | "Runtime.enable" => {
                        reply(&mut ws, &id, json!({})).await;
                    }
                    "Runtime.evaluate" => {
                        let expr = req
                            .get("params")
                            .and_then(|p| p.get("expression"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        if let Some((first_id, first_expr)) = held.take() {
                            reply(&mut ws, &first_id, eval_result(&first_expr)).await;
                            reply(&mut ws, &id, eval_result(&expr)).await;
                        } else {
                            held = Some((id, expr));
                            ws.send(Message::Text(
                                json!({
                                    "method": "Page.javascriptDialogOpening",
                                    "sessionId": "S1",
                                    "params": {
                                        "url": "https://example.com/",
                                        "message": "are you sure?",
                                        "type": "confirm",
                                        "hasBrowserHandler": false,
                                    }
                                })
                                .to_string()
                                .into(),
                            ))
                            .await
                            .expect("send event");
                        }
                    }
                    other => {
                        reply_error(&mut ws, &id, -32601, format!("method not found: {other}"))
                            .await;
                    }
                }
            }
        });
        format!("ws://{addr}/devtools/browser/fake")
    }

    /// Two attachable targets; answers `Slow.op` after 200ms (past the
    /// test's 100ms deadline), swaps `Echo.ping` reply order, and emits
    /// a scripted burst (S1 event, unknown-session event, S2 event,
    /// browser-level destroy, stale-id reply) after the T2 attach.
    async fn spawn_isolation_fake() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let mut ws = accept_one(listener).await;
            let mut held_echo: Option<(Value, i64)> = None;
            while let Some(Ok(Message::Text(text))) = ws.next().await {
                let req: Value = serde_json::from_str(&text).expect("req json");
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                let method = req
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                match method.as_str() {
                    "Target.attachToTarget" => {
                        let target = req
                            .get("params")
                            .and_then(|p| p.get("targetId"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let session = match target {
                            "T1" => "S1",
                            "T2" => "S2",
                            _ => "SX",
                        };
                        reply(&mut ws, &id, json!({ "sessionId": session })).await;
                        if target == "T2" {
                            for frame in [
                                json!({ "method": "Page.loadEventFired",
                                        "sessionId": "S1",
                                        "params": { "timestamp": 1.0 } }),
                                json!({ "method": "Page.loadEventFired",
                                        "sessionId": "SX",
                                        "params": { "timestamp": 2.0 } }),
                                json!({ "method": "Page.loadEventFired",
                                        "sessionId": "S2",
                                        "params": { "timestamp": 3.0 } }),
                                json!({ "method": "Target.targetDestroyed",
                                        "params": { "targetId": "T2" } }),
                                json!({ "id": 9999, "result": {} }),
                            ] {
                                ws.send(Message::Text(frame.to_string().into()))
                                    .await
                                    .expect("burst frame");
                            }
                        }
                    }
                    "Page.enable" | "Runtime.enable" => {
                        reply(&mut ws, &id, json!({})).await;
                    }
                    "Slow.op" => {
                        tokio::time::sleep(Duration::from_millis(200)).await;
                        reply(&mut ws, &id, json!({ "slow": true })).await;
                    }
                    "Echo.ping" => {
                        let n = req
                            .get("params")
                            .and_then(|p| p.get("n"))
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        if let Some((first_id, first_n)) = held_echo.take() {
                            reply(&mut ws, &id, json!({ "echo": n })).await;
                            reply(&mut ws, &first_id, json!({ "echo": first_n })).await;
                        } else {
                            held_echo = Some((id, n));
                        }
                    }
                    other => {
                        reply_error(&mut ws, &id, -32601, format!("method not found: {other}"))
                            .await;
                    }
                }
            }
        });
        format!("ws://{addr}/devtools/browser/fake")
    }

    /// Accepts commands and never answers them.
    async fn spawn_blackhole_fake() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let mut ws = accept_one(listener).await;
            while ws.next().await.is_some() {
                // Never reply.
            }
        });
        format!("ws://{addr}/devtools/browser/fake")
    }

    #[tokio::test]
    async fn cdp_session_delivers_events_while_call_waits() {
        let url = spawn_stall_fake().await;
        let session = CdpSession::connect(&url).await.expect("connect");
        let mut events = session.subscribe();
        let sid = session
            .attach_to_target("T1", Instant::now() + Duration::from_secs(10))
            .await
            .expect("attach");
        assert_eq!(sid, "S1");

        let mut first = tokio::spawn({
            let session = session.clone();
            async move {
                session
                    .call(
                        Some("S1"),
                        "Runtime.evaluate",
                        json!({ "expression": "1+1" }),
                        Instant::now() + Duration::from_secs(10),
                    )
                    .await
            }
        });

        // The opening event must arrive while the first call still waits.
        let event = timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("event in time")
            .expect("event ok");
        assert_eq!(event.method, "Page.javascriptDialogOpening");
        assert_eq!(event.session_id.as_deref(), Some("S1"));
        assert_eq!(event.target_id.as_deref(), Some("T1"));
        assert_eq!(
            event.params.get("message").and_then(Value::as_str),
            Some("are you sure?")
        );

        // The server needs a second command before it answers the first.
        assert!(
            timeout(Duration::from_millis(50), &mut first)
                .await
                .is_err(),
            "first call must still be waiting"
        );
        let second = session
            .call(
                Some("S1"),
                "Runtime.evaluate",
                json!({ "expression": "2+2" }),
                Instant::now() + Duration::from_secs(10),
            )
            .await
            .expect("second");
        assert_eq!(second["result"]["value"], json!(4));
        let first = first.await.expect("join").expect("first");
        assert_eq!(first["result"]["value"], json!(2));
    }

    #[tokio::test]
    async fn cdp_session_drops_timeout_and_isolates_targets() {
        let url = spawn_isolation_fake().await;
        let session = CdpSession::connect(&url).await.expect("connect");
        let mut events = session.subscribe();
        let soon = || Instant::now() + Duration::from_secs(10);
        let s1 = session
            .attach_to_target("T1", soon())
            .await
            .expect("attach T1");
        let s2 = session
            .attach_to_target("T2", soon())
            .await
            .expect("attach T2");
        assert_eq!((s1.as_str(), s2.as_str()), ("S1", "S2"));

        // Never answered in time: must time out and be forgotten.
        let slow = session
            .call(
                Some("S1"),
                "Slow.op",
                json!({}),
                Instant::now() + Duration::from_millis(100),
            )
            .await;
        assert!(
            matches!(slow, Err(CdpClientError::Timeout(_))),
            "expected Timeout, got {slow:?}"
        );

        // Let the late reply arrive and be dropped as stale.
        tokio::time::sleep(Duration::from_millis(300)).await;

        // Replies arrive swapped; both must still route by id.
        let c1 = session.clone();
        let h1 = tokio::spawn(async move {
            c1.call(
                Some("S1"),
                "Echo.ping",
                json!({ "n": 1 }),
                Instant::now() + Duration::from_secs(10),
            )
            .await
        });
        let c2 = session.clone();
        let h2 = tokio::spawn(async move {
            c2.call(
                Some("S2"),
                "Echo.ping",
                json!({ "n": 2 }),
                Instant::now() + Duration::from_secs(10),
            )
            .await
        });
        let (r1, r2) = tokio::join!(h1, h2);
        assert_eq!(r1.expect("join1").expect("r1"), json!({ "echo": 1 }));
        assert_eq!(r2.expect("join2").expect("r2"), json!({ "echo": 2 }));

        // Events are tagged per attached session; the unknown-session
        // event and the stale-id reply never surface.
        let mut seen = Vec::new();
        for _ in 0..3 {
            let event = timeout(Duration::from_secs(5), events.recv())
                .await
                .expect("event in time")
                .expect("event ok");
            seen.push((
                event.session_id.clone(),
                event.target_id.clone(),
                event.method.clone(),
            ));
        }
        assert!(seen.contains(&(
            Some("S1".to_owned()),
            Some("T1".to_owned()),
            "Page.loadEventFired".to_owned()
        )));
        assert!(seen.contains(&(
            Some("S2".to_owned()),
            Some("T2".to_owned()),
            "Page.loadEventFired".to_owned()
        )));
        assert!(seen.contains(&(
            None,
            Some("T2".to_owned()),
            "Target.targetDestroyed".to_owned()
        )));
        assert!(
            timeout(Duration::from_millis(200), events.recv())
                .await
                .is_err(),
            "unknown-session event must have been dropped"
        );

        // G2 snapshot hooks: document generations, closure, routing.
        assert!(session.document_generation("S1") >= 1);
        assert!(session.document_generation("S2") >= 1);
        assert!(session.is_target_closed("T2"));
        assert!(!session.is_target_closed("T1"));
        assert_eq!(session.target_of_session("S1").as_deref(), Some("T1"));
    }

    #[tokio::test]
    async fn cdp_session_close_invalidates_clones_and_pending() {
        let url = spawn_blackhole_fake().await;
        let session = CdpSession::connect(&url).await.expect("connect");
        let clone = session.clone();
        let mut events = clone.subscribe();
        let pending = tokio::spawn({
            let session = session.clone();
            async move {
                session
                    .call(
                        None,
                        "Black.hole",
                        json!({}),
                        Instant::now() + Duration::from_secs(30),
                    )
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        session.close();

        assert!(
            matches!(pending.await.expect("join"), Err(CdpClientError::Closed)),
            "pending call must fail closed"
        );
        assert!(
            matches!(events.recv().await, Err(CdpClientError::Closed)),
            "event receiver must fail closed"
        );
        assert!(
            matches!(
                clone
                    .call(
                        None,
                        "Black.hole",
                        json!({}),
                        Instant::now() + Duration::from_secs(5)
                    )
                    .await,
                Err(CdpClientError::Closed)
            ),
            "clone must fail closed"
        );
        assert!(session.is_closed());
        assert!(clone.is_closed());
    }

    #[tokio::test]
    async fn cdp_session_rejects_saturation() {
        let url = spawn_blackhole_fake().await;
        let session = CdpSession::connect(&url).await.expect("connect");
        let mut handles = Vec::new();
        for _ in 0..300 {
            let s = session.clone();
            handles.push(tokio::spawn(async move {
                s.call(
                    None,
                    "Black.hole",
                    json!({}),
                    Instant::now() + Duration::from_secs(30),
                )
                .await
            }));
        }
        // Let the actor absorb the burst, then release the survivors.
        tokio::time::sleep(Duration::from_millis(500)).await;
        session.close();
        let mut saturated = 0;
        let mut closed = 0;
        for handle in handles {
            match handle.await.expect("join") {
                Err(CdpClientError::Saturated) => saturated += 1,
                Err(CdpClientError::Closed) => closed += 1,
                other => panic!("unexpected saturation outcome: {other:?}"),
            }
        }
        assert!(
            saturated >= 300 - MAX_PENDING_REQUESTS,
            "expected at least {} saturated, got {saturated}",
            300 - MAX_PENDING_REQUESTS
        );
        assert_eq!(saturated + closed, 300);
    }

    #[tokio::test]
    async fn cdp_session_caps_method_and_params() {
        let url = spawn_blackhole_fake().await;
        let session = CdpSession::connect(&url).await.expect("connect");
        let deadline = Instant::now() + Duration::from_secs(5);
        let long_method = "M".repeat(129);
        assert!(
            matches!(
                session.call(None, &long_method, json!({}), deadline).await,
                Err(CdpClientError::Protocol(_))
            ),
            "overlong method must be refused client-side"
        );
        let big = json!({ "blob": "x".repeat(2 * 1024 * 1024) });
        assert!(
            matches!(
                session.call(None, "Echo.ping", big, deadline).await,
                Err(CdpClientError::Protocol(_))
            ),
            "oversize params must be refused client-side"
        );
    }

    /// Emits top/sub/top frame navigations after the T1 attach.
    async fn spawn_frame_fake() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        tokio::spawn(async move {
            let mut ws = accept_one(listener).await;
            while let Some(Ok(Message::Text(text))) = ws.next().await {
                let req: Value = serde_json::from_str(&text).expect("req json");
                let id = req.get("id").cloned().unwrap_or(Value::Null);
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                match method {
                    "Target.attachToTarget" => {
                        reply(&mut ws, &id, json!({ "sessionId": "S1" })).await;
                        for frame in [
                            json!({ "method": "Page.frameNavigated", "sessionId": "S1",
                                    "params": { "frame": { "id": "F1", "url": "https://example.com/" } } }),
                            json!({ "method": "Page.frameNavigated", "sessionId": "S1",
                                    "params": { "frame": { "id": "F2", "parentId": "F1", "url": "https://sub.example.com/" } } }),
                            json!({ "method": "Page.frameNavigated", "sessionId": "S1",
                                    "params": { "frame": { "id": "F3", "url": "https://example.com/next" } } }),
                        ] {
                            ws.send(Message::Text(frame.to_string().into()))
                                .await
                                .expect("burst frame");
                        }
                    }
                    "Page.enable" | "Runtime.enable" => {
                        reply(&mut ws, &id, json!({})).await;
                    }
                    other => {
                        reply_error(&mut ws, &id, -32601, format!("method not found: {other}"))
                            .await;
                    }
                }
            }
        });
        format!("ws://{addr}/devtools/browser/fake")
    }

    #[tokio::test]
    async fn cdp_session_tracks_main_frame_and_generation() {
        let url = spawn_frame_fake().await;
        let session = CdpSession::connect(&url).await.expect("connect");
        let sid = session
            .attach_to_target("T1", Instant::now() + Duration::from_secs(10))
            .await
            .expect("attach");
        assert_eq!(sid, "S1");
        // Events arrive asynchronously; poll the snapshot briefly.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if session.main_frame_of_session("S1").as_deref() == Some("F3") {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "main frame never tracked: {:?}",
                session.main_frame_of_session("S1")
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        // Two top-frame navigations bump the generation; the
        // subframe navigation does neither.
        assert_eq!(session.document_generation("S1"), 2);
        assert_eq!(session.target_of_session("S1").as_deref(), Some("T1"));
    }
}
