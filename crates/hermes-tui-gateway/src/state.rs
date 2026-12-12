//! [`AppState`]: sessions, per-session prompt state, the server-request
//! (SRQ) modal queue, and bounded per-session replay rings.
//!
//! Semantics mirror the Python upstream (`tui_gateway/event_replay.py`,
//! `server_requests.py`, `methods_session.py`): replay rings keep the last
//! [`Config::replay_capacity`] events (and a byte cap) per session with
//! monotonic per-session sequence numbers, an eviction watermark that
//! flags truncated replays, and a per-process replay epoch. This crate
//! owns no database file; all state is in memory (hard constraint 1).

use crate::inventory::SERVER_REQUEST_METHODS;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Structured RPC failure: standard JSON-RPC codes plus the upstream
/// domain codes used by the TUI gateway handlers.
#[derive(Debug, Clone)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }
    pub fn with_data(code: i64, message: impl Into<String>, data: Value) -> Self {
        Self {
            code,
            message: message.into(),
            data: Some(data),
        }
    }
    pub fn session_not_found() -> Self {
        Self::new(4001, "session not found")
    }
    pub fn missing_session_id() -> Self {
        Self::new(4006, "missing session_id")
    }
}

pub type RpcResult<T> = Result<T, RpcError>;

/// Injected prompt responder so tests need no LLM. Implementations must
/// not panic on any prompt text. `Err` refuses the turn honestly: the
/// caller stamps an error completion and answers the submit with an
/// error — no assistant text is ever fabricated.
pub trait Responder: Send + Sync {
    fn respond(&self, session_id: &str, prompt: &str) -> Result<String, String>;
    /// Cancel the in-flight turn for `session_id`, if any. Default:
    /// nothing in flight to cancel (synchronous test responders).
    fn cancel(&self, _session_id: &str) {}
    /// Durable transcript for a session this process did not create
    /// (the own-profile store), used by `session.resume` across
    /// restarts. `None` means the session is unknown to the store.
    fn load_history(&self, _session_id: &str) -> Option<Vec<Value>> {
        None
    }
}

/// Test-only responder: echoes the prompt back. Production binaries
/// inject a real agent responder ([`ClosureResponder`] over the real
/// turn runner); this type exists so protocol tests need no model.
pub struct EchoResponder;

impl Responder for EchoResponder {
    fn respond(&self, _session_id: &str, prompt: &str) -> Result<String, String> {
        Ok(format!("echo: {prompt}"))
    }
}

/// Responder assembled from closures, so a binary can wire the real
/// agent turn runner (and its cancel/history doors) without this
/// crate depending on the agent engine.
type RunHook = dyn Fn(&str, &str) -> Result<String, String> + Send + Sync;
type CancelHook = dyn Fn(&str) + Send + Sync;
type HistoryHook = dyn Fn(&str) -> Option<Vec<Value>> + Send + Sync;

pub struct ClosureResponder {
    run: Arc<RunHook>,
    cancel: Arc<CancelHook>,
    history: Arc<HistoryHook>,
}

impl ClosureResponder {
    pub fn new(run: impl Fn(&str, &str) -> Result<String, String> + Send + Sync + 'static) -> Self {
        Self {
            run: Arc::new(run),
            cancel: Arc::new(|_| {}),
            history: Arc::new(|_| None),
        }
    }

    pub fn with_cancel(mut self, cancel: impl Fn(&str) + Send + Sync + 'static) -> Self {
        self.cancel = Arc::new(cancel);
        self
    }

    pub fn with_history(
        mut self,
        history: impl Fn(&str) -> Option<Vec<Value>> + Send + Sync + 'static,
    ) -> Self {
        self.history = Arc::new(history);
        self
    }
}

impl Responder for ClosureResponder {
    fn respond(&self, session_id: &str, prompt: &str) -> Result<String, String> {
        (self.run)(session_id, prompt)
    }
    fn cancel(&self, session_id: &str) {
        (self.cancel)(session_id);
    }
    fn load_history(&self, session_id: &str) -> Option<Vec<Value>> {
        (self.history)(session_id)
    }
}

/// Replay-ring bounds. Upstream: 512 events and 4 MiB per session.
#[derive(Debug, Clone)]
pub struct Config {
    pub replay_capacity: usize,
    pub replay_max_bytes: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            replay_capacity: 512,
            replay_max_bytes: 4 * 1024 * 1024,
        }
    }
}

/// One live session and its prompt state.
#[derive(Debug, Clone)]
pub struct SessionState {
    pub session_id: String,
    pub stored_session_id: String,
    pub title: Option<String>,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub source: Option<String>,
    pub messages: Vec<Value>,
    pub running: bool,
    pub turn_count: u64,
    pub cancelled_turns: u64,
    pub last_admission_id: Option<String>,
    pub started_at: f64,
    pub last_active_at: f64,
}

impl SessionState {
    pub fn info_json(&self) -> Value {
        json!({
            "session_id": self.session_id,
            "stored_session_id": self.stored_session_id,
            "title": self.title,
            "cwd": self.cwd,
            "model": self.model,
            "source": self.source,
            "lazy": false,
            "running": self.running,
            "archived": false,
            "profile_id": "default",
            "desktop_protocol": "hermes-gateway-v1",
            "started_at": self.started_at,
            "last_active_at": self.last_active_at,
        })
    }
    pub fn summary_json(&self) -> Value {
        json!({
            "session_id": self.session_id,
            "stored_session_id": self.stored_session_id,
            "title": self.title,
            "running": self.running,
            "message_count": self.messages.len(),
        })
    }
}

/// One open server->client request awaiting a response.
#[derive(Debug, Clone)]
pub struct SrqEntry {
    pub id: String,
    pub method: String,
    pub session_id: String,
    pub params: Value,
    pub qids: Option<Vec<String>>,
    pub locked: std::collections::BTreeMap<String, Value>,
    pub result: Option<Value>,
}

impl SrqEntry {
    pub fn snapshot_json(&self) -> Value {
        let mut params = if self.params.is_object() {
            self.params.clone()
        } else {
            json!({})
        };
        if let Value::Object(map) = &mut params {
            map.entry("session_id".to_owned())
                .or_insert_with(|| Value::String(self.session_id.clone()));
            if !self.locked.is_empty() {
                let answers: serde_json::Map<String, Value> = self
                    .locked
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                map.insert("answers".to_owned(), Value::Object(answers));
            }
        }
        json!({"id": self.id, "method": self.method, "params": params})
    }
}

struct ReplayRing {
    events: VecDeque<Value>,
    bytes: usize,
}

#[derive(Default)]
struct Inner {
    sessions: HashMap<String, SessionState>,
    order: Vec<String>,
    idempotency: HashMap<String, (String, Instant)>,
    rings: HashMap<String, ReplayRing>,
    next_seq: HashMap<String, u64>,
    evicted_through: HashMap<String, u64>,
    forgotten: HashSet<String>,
    srq_open: HashMap<String, SrqEntry>,
    srq_order: Vec<String>,
    srq_settled: HashMap<String, Value>,
}

/// Outcome of one submitted prompt turn.
#[derive(Debug, Clone)]
pub struct SubmitOutcome {
    pub admission_id: String,
    pub assistant_text: String,
}

/// One replay page from `session.events.since`.
#[derive(Debug, Clone)]
pub struct ReplayPage {
    pub events: Vec<Value>,
    pub latest_seq: u64,
    pub truncated: bool,
}

/// Shared gateway state. Cheap to clone (the responder is shared).
#[derive(Clone)]
pub struct AppState {
    inner: Arc<Mutex<Inner>>,
    responder: Arc<dyn Responder>,
    config: Config,
    epoch: String,
}

fn now_epoch_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl AppState {
    pub fn new(responder: Arc<dyn Responder>) -> Self {
        Self::with_config(responder, Config::default())
    }

    pub fn with_echo() -> Self {
        Self::new(Arc::new(EchoResponder))
    }

    pub fn with_config(responder: Arc<dyn Responder>, config: Config) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner::default())),
            responder,
            config,
            epoch: uuid::Uuid::new_v4().simple().to_string(),
        }
    }

    /// Per-process replay epoch (upstream `gateway.ready` `replay_epoch`).
    pub fn replay_epoch(&self) -> &str {
        &self.epoch
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().expect("state lock poisoned")
    }

    /// Stamp one event frame for a session: assigns the next monotonic
    /// seq, records a frozen copy in the ring, evicts oldest-first over
    /// either bound. Forgotten (closed) sessions advance seq and the
    /// eviction watermark but retain nothing, as upstream.
    fn stamp_event(inner: &mut Inner, config: &Config, session_id: &str, params: Value) {
        let seq = {
            let next = inner.next_seq.entry(session_id.to_owned()).or_insert(0);
            *next += 1;
            *next
        };
        let mut params = params;
        if let Value::Object(map) = &mut params {
            map.insert("seq".to_owned(), json!(seq));
        }
        if inner.forgotten.contains(session_id) {
            inner.evicted_through.insert(session_id.to_owned(), seq);
            return;
        }
        let size = serde_json::to_vec(&params).map(|b| b.len()).unwrap_or(0);
        if size > config.replay_max_bytes {
            inner.evicted_through.insert(session_id.to_owned(), seq);
            return;
        }
        let ring = inner
            .rings
            .entry(session_id.to_owned())
            .or_insert_with(|| ReplayRing {
                events: VecDeque::new(),
                bytes: 0,
            });
        ring.events.push_back(params.clone());
        ring.bytes += size;
        while ring.events.len() > config.replay_capacity.max(1)
            || ring.bytes > config.replay_max_bytes
        {
            let evicted = ring.events.pop_front().expect("ring non-empty");
            let evicted_size = serde_json::to_vec(&evicted).map(|b| b.len()).unwrap_or(0);
            ring.bytes = ring.bytes.saturating_sub(evicted_size);
            if let Some(evicted_seq) = evicted.get("seq").and_then(Value::as_u64) {
                let mark = inner
                    .evicted_through
                    .entry(session_id.to_owned())
                    .or_insert(0);
                *mark = (*mark).max(evicted_seq);
            }
        }
    }

    /// Create a session, honoring a caller idempotency key (upstream TTL
    /// 300 s: a retry inside the window returns the same session).
    pub fn create_session(
        &self,
        title: Option<String>,
        cwd: Option<String>,
        model: Option<String>,
        source: Option<String>,
        idempotency_key: Option<&str>,
        seed_messages: Vec<Value>,
    ) -> SessionState {
        let mut inner = self.lock();
        if let Some(key) = idempotency_key
            && let Some((sid, at)) = inner.idempotency.get(key)
            && at.elapsed().as_secs() < 300
            && let Some(existing) = inner.sessions.get(sid)
        {
            return existing.clone();
        }
        let session_id = uuid::Uuid::new_v4().to_string();
        let now = now_epoch_seconds();
        let session = SessionState {
            stored_session_id: session_id.clone(),
            session_id: session_id.clone(),
            title,
            cwd,
            model,
            source,
            messages: seed_messages,
            running: false,
            turn_count: 0,
            cancelled_turns: 0,
            last_admission_id: None,
            started_at: now,
            last_active_at: now,
        };
        inner.sessions.insert(session_id.clone(), session.clone());
        inner.order.push(session_id.clone());
        if let Some(key) = idempotency_key {
            inner
                .idempotency
                .insert(key.to_owned(), (session_id, Instant::now()));
        }
        session
    }

    pub fn get_session(&self, session_id: &str) -> Option<SessionState> {
        self.lock().sessions.get(session_id).cloned()
    }

    pub fn list_sessions(&self) -> Vec<SessionState> {
        let inner = self.lock();
        inner
            .order
            .iter()
            .filter_map(|id| inner.sessions.get(id).cloned())
            .collect()
    }

    /// Close and forget a session: returns its final transcript. The
    /// replay ring is dropped but seq numbering stays monotonic.
    pub fn close_session(&self, session_id: &str) -> Option<Vec<Value>> {
        let mut inner = self.lock();
        let session = inner.sessions.remove(session_id)?;
        inner.order.retain(|id| id != session_id);
        inner.forgotten.insert(session_id.to_owned());
        if let Some(seq) = inner.next_seq.get(session_id).copied() {
            inner.evicted_through.insert(session_id.to_owned(), seq);
        }
        inner.rings.remove(session_id);
        Some(session.messages)
    }

    fn session_mut<'a>(inner: &'a mut Inner, session_id: &str) -> RpcResult<&'a mut SessionState> {
        inner
            .sessions
            .get_mut(session_id)
            .ok_or_else(RpcError::session_not_found)
    }

    /// In-memory session, or one materialized from the responder's
    /// durable history (`load_history`) when this process never
    /// created it — the cross-restart `session.resume` path.
    pub fn get_or_resume_session(&self, session_id: &str) -> Option<SessionState> {
        if let Some(session) = self.get_session(session_id) {
            return Some(session);
        }
        let messages = self.responder.load_history(session_id)?;
        let mut inner = self.lock();
        if let Some(existing) = inner.sessions.get(session_id) {
            return Some(existing.clone());
        }
        let now = now_epoch_seconds();
        let session = SessionState {
            stored_session_id: session_id.to_owned(),
            session_id: session_id.to_owned(),
            title: None,
            cwd: None,
            model: None,
            source: None,
            messages,
            running: false,
            turn_count: 0,
            cancelled_turns: 0,
            last_admission_id: None,
            started_at: now,
            last_active_at: now,
        };
        inner
            .sessions
            .insert(session_id.to_owned(), session.clone());
        inner.order.push(session_id.to_owned());
        Some(session)
    }

    /// Run one prompt turn through the injected responder: appends the
    /// user row, stamps `message.start`, runs the responder, then
    /// stamps one whole-text `message.delta` carrying the final text
    /// followed by the terminal `message.complete`. The responder
    /// seam delivers final text only (no token callbacks), so the
    /// delta is a single whole-text event — protocol consumers
    /// (dashboard chat, Ink TUI) render deltas incrementally and
    /// must see the text there; token-level streaming is not
    /// claimed. A responder error stamps an error completion
    /// (upstream `status: "error"` shape) and propagates as the
    /// submit's RPC error; the user row stays, no assistant row is
    /// written.
    pub fn submit_prompt(&self, session_id: &str, text: &str) -> RpcResult<SubmitOutcome> {
        let admission_id = format!("adm-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        {
            let mut inner = self.lock();
            let session = Self::session_mut(&mut inner, session_id)?;
            session.running = true;
            session.turn_count += 1;
            session.last_admission_id = Some(admission_id.clone());
            session.last_active_at = now_epoch_seconds();
            session
                .messages
                .push(json!({"role": "user", "content": text}));
            Self::stamp_event(
                &mut inner,
                &self.config,
                session_id,
                json!({"type": "message.start", "session_id": session_id,
                       "payload": {"admission_id": admission_id}}),
            );
        }
        let assistant_text = match self.responder.respond(session_id, text) {
            Ok(text) => text,
            Err(error) => {
                let mut inner = self.lock();
                if let Ok(session) = Self::session_mut(&mut inner, session_id) {
                    session.running = false;
                }
                Self::stamp_event(
                    &mut inner,
                    &self.config,
                    session_id,
                    json!({"type": "message.complete", "session_id": session_id,
                           "payload": {"admission_id": admission_id,
                                       "text": format!("Error: {error}"),
                                       "status": "error"}}),
                );
                return Err(RpcError::new(-32603, error));
            }
        };
        let mut inner = self.lock();
        Self::stamp_event(
            &mut inner,
            &self.config,
            session_id,
            json!({"type": "message.delta", "session_id": session_id,
                   "payload": {"text": assistant_text}}),
        );
        Self::stamp_event(
            &mut inner,
            &self.config,
            session_id,
            json!({"type": "message.complete", "session_id": session_id,
                   "payload": {"admission_id": admission_id, "text": assistant_text,
                               "status": "ok"}}),
        );
        let session = Self::session_mut(&mut inner, session_id)?;
        session
            .messages
            .push(json!({"role": "assistant", "content": assistant_text}));
        session.running = false;
        Ok(SubmitOutcome {
            admission_id,
            assistant_text,
        })
    }

    /// Cancel/interrupt the session's current (or last) turn. The
    /// cancellation also reaches the responder (its in-flight turn
    /// token), not just this process's bookkeeping.
    pub fn cancel_prompt(&self, session_id: &str, admission_id: Option<&str>) -> RpcResult<String> {
        let resolved = {
            let mut inner = self.lock();
            let session = Self::session_mut(&mut inner, session_id)?;
            session.running = false;
            session.cancelled_turns += 1;
            admission_id
                .map(ToOwned::to_owned)
                .or_else(|| session.last_admission_id.clone())
                .unwrap_or_default()
        };
        self.responder.cancel(session_id);
        let mut inner = self.lock();
        Self::stamp_event(
            &mut inner,
            &self.config,
            session_id,
            json!({"type": "status.update", "session_id": session_id,
                   "payload": {"status": "cancelled", "admission_id": resolved}}),
        );
        Ok(resolved)
    }

    /// Replay events with `seq > last_seen` for one session.
    pub fn events_since(&self, session_id: &str, last_seen: u64) -> RpcResult<ReplayPage> {
        let inner = self.lock();
        let known =
            inner.sessions.contains_key(session_id) || inner.next_seq.contains_key(session_id);
        if !known {
            return Err(RpcError::session_not_found());
        }
        let events: Vec<Value> = inner
            .rings
            .get(session_id)
            .map(|ring| {
                ring.events
                    .iter()
                    .filter(|e| {
                        e.get("seq")
                            .and_then(Value::as_u64)
                            .is_some_and(|s| s > last_seen)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        let latest_seq = inner.next_seq.get(session_id).copied().unwrap_or(0);
        let truncated = last_seen < inner.evicted_through.get(session_id).copied().unwrap_or(0);
        Ok(ReplayPage {
            events,
            latest_seq,
            truncated,
        })
    }

    /// Replay occupancy telemetry (`session.events.stats`).
    pub fn replay_stats(&self) -> Value {
        let inner = self.lock();
        let events: usize = inner.rings.values().map(|r| r.events.len()).sum();
        let bytes: usize = inner.rings.values().map(|r| r.bytes).sum();
        json!({
            "sessions": inner.rings.len(),
            "events": events,
            "bytes": bytes,
            "max_per_session": self.config.replay_capacity,
            "max_bytes_per_session": self.config.replay_max_bytes,
            "max_bytes_process": 64 * 1024 * 1024,
        })
    }

    /// Enqueue a server->client request (modal). Returns its
    /// `srq-<12hex>` id. Unknown SRQ methods are rejected.
    pub fn enqueue_srq(
        &self,
        method: &str,
        session_id: &str,
        params: Value,
        qids: Option<Vec<String>>,
    ) -> RpcResult<String> {
        if !SERVER_REQUEST_METHODS.contains(&method) {
            return Err(RpcError::new(
                -32601,
                format!("unknown server request method: {method}"),
            ));
        }
        let id = format!("srq-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        let entry = SrqEntry {
            id: id.clone(),
            method: method.to_owned(),
            session_id: session_id.to_owned(),
            params,
            qids,
            locked: Default::default(),
            result: None,
        };
        let mut inner = self.lock();
        inner.srq_open.insert(id.clone(), entry);
        inner.srq_order.push(id.clone());
        Ok(id)
    }

    /// Open SRQ snapshots for one session, oldest first.
    pub fn open_requests(&self, session_id: &str) -> Vec<Value> {
        let inner = self.lock();
        inner
            .srq_order
            .iter()
            .filter_map(|id| inner.srq_open.get(id))
            .filter(|e| e.session_id == session_id)
            .map(SrqEntry::snapshot_json)
            .collect()
    }

    /// Settle an open SRQ with a client result. Returns the settled
    /// entry, or `None` when the id is not open (late/duplicate answer).
    pub fn resolve_srq(&self, id: &str, result: Value) -> Option<SrqEntry> {
        let mut inner = self.lock();
        let mut entry = inner.srq_open.remove(id)?;
        inner.srq_order.retain(|open| open != id);
        entry.result = Some(result.clone());
        inner.srq_settled.insert(id.to_owned(), result);
        Some(entry)
    }

    /// Settled SRQ result by id (test/inspection seam).
    pub fn srq_result(&self, id: &str) -> Option<Value> {
        self.lock().srq_settled.get(id).cloned()
    }

    /// Oldest open SRQ of `method` for a session.
    pub fn find_open_srq(&self, method: &str, session_id: &str) -> Option<String> {
        let inner = self.lock();
        inner
            .srq_order
            .iter()
            .find(|id| {
                inner
                    .srq_open
                    .get(*id)
                    .is_some_and(|e| e.method == method && e.session_id == session_id)
            })
            .cloned()
    }

    /// Lock one batch-clarify answer. The last lock settles the request
    /// with `{"answers": ..., "outcome": "submitted"}`. Returns
    /// `(settled, remaining_unlocked)`.
    pub fn lock_clarify_answer(
        &self,
        id: &str,
        question_id: &str,
        answer: Value,
    ) -> Option<(bool, usize)> {
        let mut inner = self.lock();
        let entry = inner.srq_open.get_mut(id)?;
        entry.locked.insert(question_id.to_owned(), answer);
        let remaining = entry
            .qids
            .as_ref()
            .map(|qids| {
                qids.iter()
                    .filter(|q| !entry.locked.contains_key(*q))
                    .count()
            })
            .unwrap_or(0);
        if remaining == 0 && entry.qids.is_some() {
            let locked: serde_json::Map<String, Value> = entry
                .locked
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let result = json!({"answers": Value::Object(locked), "outcome": "submitted"});
            let settled_id = id.to_owned();
            let mut settled = inner.srq_open.remove(id).expect("entry present");
            settled.result = Some(result.clone());
            inner.srq_settled.insert(settled_id, result);
            inner.srq_order.retain(|open| open != id);
            return Some((true, 0));
        }
        Some((false, remaining))
    }
}
