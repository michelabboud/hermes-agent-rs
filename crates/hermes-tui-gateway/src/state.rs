//! [`AppState`]: sessions, per-session prompt state, the server-request
//! (SRQ) modal queue, and bounded per-session replay rings.
//!
//! Semantics mirror the Python upstream (`tui_gateway/event_replay.py`,
//! `server_requests.py`, `methods_session.py`): replay rings keep the last
//! [`Config::replay_capacity`] events (and a byte cap) per session with
//! monotonic per-session sequence numbers, an eviction watermark that
//! flags truncated replays, and a per-process replay epoch. This crate
//! owns no database file; all state is in memory (hard constraint 1).

pub mod connection_ops;
pub mod provider_auth;
pub mod vault;

use crate::inventory::SERVER_REQUEST_METHODS;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot, watch};

/// Server->client request methods this gateway routes to the desktop
/// window that owns a session, and whose answers it can validate.
/// Published to clients by `client.capabilities` and
/// `gateway.capabilities`; anything else is refused before a frame is
/// sent ([`DesktopUnavailable::MethodNotAllowed`]).
pub const DESKTOP_REQUEST_METHODS: &[&str] = &[
    "approval",
    "preview.act",
    "preview.read",
    "terminal.read",
    "theme.apply",
    "theme.pick",
    "tour",
    "window.read",
];

/// Process-wide bound on desktop requests awaiting an answer. A turn
/// raises them one at a time, so this only trips on a runaway caller;
/// past it a request is refused as [`DesktopUnavailable::QueueFull`].
pub const MAX_PENDING_DESKTOP_REQUESTS: usize = 64;

/// Frames buffered per connection before an emit reports `false`
/// and signals the writer to close the socket so the client can replay.
pub const PEER_OUTBOUND_CAPACITY: usize = 128;

/// Approval choices that grant the action. Anything else — `deny`, an
/// unknown word, a missing choice — is a denial (fail closed).
const APPROVAL_GRANT_CHOICES: &[&str] = &[
    "once",
    "session",
    "always",
    "allow_once",
    "allow_session",
    "allow_always",
];
const APPROVAL_DENY_CHOICE: &str = "deny";
const TERMINAL_OUTPUT_EVENT: &str = "agent.terminal.output";

/// Live turn events a desktop turn may publish through
/// [`DesktopTurnIo::emit`]. They are sequenced into the session's
/// replay ring beside `message.start`/`message.complete`, carry the
/// turn's admission id, and stop the moment that admission ends.
pub const DESKTOP_TURN_EVENTS: &[&str] = &["message.delta", "tool.start", "tool.complete"];

/// Ephemeral GUI events a desktop turn may push to the window that
/// owns its session. Never stamped into replay: a reconnect must not
/// re-run a pane, preview or terminal action.
pub const DESKTOP_GUI_EVENTS: &[&str] = &[
    "agent.terminal.output",
    "message.reaction",
    "pane.reveal",
    "preview.close",
    "preview.open",
    "terminal.close",
    "tip.show",
];

/// JSON-RPC server-error code for a desktop request that could not
/// be delivered, was withdrawn, or was refused before sending
/// (implementation-defined range -32000..-32099). `data.reason`
/// names the [`DesktopUnavailable`] variant.
pub const DESKTOP_REQUEST_UNAVAILABLE: i64 = -32001;
/// JSON-RPC server-error code for a desktop request the owning
/// window did not answer before its deadline.
pub const DESKTOP_REQUEST_TIMED_OUT: i64 = -32002;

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

/// Durable inputs for creating a session row in the profile store.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreateSessionMeta {
    pub session_id: String,
    pub title: Option<String>,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub source: Option<String>,
}

/// Durable metadata for one session supplied by the profile store
/// behind [`Responder`]. Optional fields stay absent (`None`) when the
/// store could not supply them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredSessionMeta {
    pub stored_session_id: String,
    pub title: Option<String>,
    pub cwd: Option<String>,
    pub model: Option<String>,
    pub source: Option<String>,
    pub message_count: Option<usize>,
    pub started_at: Option<f64>,
    pub last_active_at: Option<f64>,
}

/// Durable session snapshot loaded from the profile store for
/// `session.resume`, `session.history`, `session.info`, and
/// `session.status`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredSessionRecord {
    pub meta: StoredSessionMeta,
    pub messages: Vec<Value>,
}

/// Verified descriptor for the single profile served by this gateway,
/// exposed by `profiles.list`. Worker/bot canonical metadata and
/// Bot Mode claims stay absent where Rust owns no authority.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServedProfile {
    pub name: String,
    pub path: String,
    pub is_default: bool,
    pub model: Option<String>,
    pub provider: Option<String>,
    pub description: String,
    pub display_name: String,
    pub skill_count: usize,
    pub previous_names: Vec<String>,
    pub install_id: Option<String>,
}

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
    /// Create a durable session row in the profile store when wired.
    /// Returns `Ok(None)` when no durable create hook is configured,
    /// `Ok(Some(meta))` with the persisted session metadata, or
    /// `Err(message)` when persistence failed.
    fn create_session(
        &self,
        _req: &CreateSessionMeta,
    ) -> Result<Option<StoredSessionMeta>, String> {
        Ok(None)
    }
    /// Durable session list from the profile store when wired.
    /// Returns `Ok(None)` when no durable list hook is configured (the
    /// gateway lists in-memory sessions only), `Ok(Some(rows))` for a
    /// durable list, or `Err(message)` when the store failed.
    fn list_sessions(&self) -> Result<Option<Vec<StoredSessionMeta>>, String> {
        Ok(None)
    }
    /// Durable session snapshot (metadata plus transcript messages)
    /// for `session.resume` and related reads. Default delegates to
    /// [`Responder::load_history`] so existing responders keep working
    /// unchanged. `None` means the session is unknown to the store.
    fn load_session(&self, session_id: &str) -> Option<StoredSessionRecord> {
        let messages = self.load_history(session_id)?;
        Some(StoredSessionRecord {
            meta: StoredSessionMeta {
                stored_session_id: session_id.to_owned(),
                ..StoredSessionMeta::default()
            },
            messages,
        })
    }
    /// Persist a session display title in the profile store when wired.
    /// Returns `Ok(None)` when no durable title hook is configured
    /// (in-memory responders update live state only), `Ok(Some(saved))`
    /// with the saved title, or `Err(message)` when persistence failed.
    fn set_session_title(&self, _session_id: &str, _title: &str) -> Result<Option<String>, String> {
        Ok(None)
    }
    /// Whether this responder runs desktop turns. Only then does a
    /// turn admitted for an authenticated desktop window go through
    /// [`Responder::respond_desktop`]. Default: no desktop support.
    fn supports_desktop(&self) -> bool {
        false
    }
    /// Run one turn for the authenticated desktop window that owns
    /// `session_id`, with the server-provided [`DesktopTurnIo`] as
    /// the turn's only route to that window. Called only when
    /// [`Responder::supports_desktop`] is true. Default: the plain
    /// turn, with no desktop hook.
    fn respond_desktop(
        &self,
        _io: DesktopTurnIo,
        session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        self.respond(session_id, prompt)
    }
    /// The desktop state bound to `session_id` ends: its owning
    /// window disconnected or was replaced, or the session closed.
    /// Responders drop per-session desktop hosts and grants here.
    /// Default: nothing is kept per session.
    fn desktop_session_ended(&self, _session_id: &str) {}
    /// Verified metadata for the single profile served by this
    /// gateway, used by `profiles.list`. Default: none configured.
    fn served_profile(&self) -> Option<ServedProfile> {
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
type CreateSessionHook =
    dyn Fn(&CreateSessionMeta) -> Result<Option<StoredSessionMeta>, String> + Send + Sync;
type ListSessionsHook = dyn Fn() -> Result<Option<Vec<StoredSessionMeta>>, String> + Send + Sync;
type LoadSessionHook = dyn Fn(&str) -> Option<StoredSessionRecord> + Send + Sync;
type SetTitleHook = dyn Fn(&str, &str) -> Result<Option<String>, String> + Send + Sync;
type DesktopHook = dyn Fn(DesktopTurnIo, &str, &str) -> Result<String, String> + Send + Sync;
type SessionEndHook = dyn Fn(&str) + Send + Sync;

pub struct ClosureResponder {
    run: Arc<RunHook>,
    cancel: Arc<CancelHook>,
    history: Arc<HistoryHook>,
    create_session: Option<Arc<CreateSessionHook>>,
    list_sessions: Option<Arc<ListSessionsHook>>,
    load_session: Option<Arc<LoadSessionHook>>,
    set_session_title: Option<Arc<SetTitleHook>>,
    desktop: Option<Arc<DesktopHook>>,
    session_end: Arc<SessionEndHook>,
    served_profile: Option<ServedProfile>,
}

impl ClosureResponder {
    pub fn new(run: impl Fn(&str, &str) -> Result<String, String> + Send + Sync + 'static) -> Self {
        Self {
            run: Arc::new(run),
            cancel: Arc::new(|_| {}),
            history: Arc::new(|_| None),
            create_session: None,
            list_sessions: None,
            load_session: None,
            set_session_title: None,
            desktop: None,
            session_end: Arc::new(|_| {}),
            served_profile: None,
        }
    }

    /// Desktop turn runner: receives the server-provided
    /// [`DesktopTurnIo`] for turns admitted from an authenticated
    /// desktop window. Without it every turn is a plain turn.
    pub fn with_desktop(
        mut self,
        desktop: impl Fn(DesktopTurnIo, &str, &str) -> Result<String, String> + Send + Sync + 'static,
    ) -> Self {
        self.desktop = Some(Arc::new(desktop));
        self
    }

    /// Called when a session's desktop state ends (see
    /// [`Responder::desktop_session_ended`]).
    pub fn with_session_end(mut self, session_end: impl Fn(&str) + Send + Sync + 'static) -> Self {
        self.session_end = Arc::new(session_end);
        self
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

    /// Durable session creation hook backed by the profile store.
    pub fn with_create_session(
        mut self,
        create_session: impl Fn(&CreateSessionMeta) -> Result<Option<StoredSessionMeta>, String>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.create_session = Some(Arc::new(create_session));
        self
    }

    /// Durable session list hook backed by the profile store.
    pub fn with_list_sessions(
        mut self,
        list_sessions: impl Fn() -> Result<Option<Vec<StoredSessionMeta>>, String>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.list_sessions = Some(Arc::new(list_sessions));
        self
    }

    /// Durable session snapshot hook (metadata + transcript rows with
    /// durable row IDs) backed by the profile store.
    pub fn with_load_session(
        mut self,
        load_session: impl Fn(&str) -> Option<StoredSessionRecord> + Send + Sync + 'static,
    ) -> Self {
        self.load_session = Some(Arc::new(load_session));
        self
    }

    /// Durable title persistence hook backed by the profile store.
    pub fn with_set_session_title(
        mut self,
        set_session_title: impl Fn(&str, &str) -> Result<Option<String>, String> + Send + Sync + 'static,
    ) -> Self {
        self.set_session_title = Some(Arc::new(set_session_title));
        self
    }

    /// Verified descriptor for the single served profile reported by
    /// `profiles.list`.
    pub fn with_served_profile(mut self, served_profile: ServedProfile) -> Self {
        self.served_profile = Some(served_profile);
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
    fn create_session(&self, req: &CreateSessionMeta) -> Result<Option<StoredSessionMeta>, String> {
        match &self.create_session {
            Some(create_session) => create_session(req),
            None => Ok(None),
        }
    }
    fn list_sessions(&self) -> Result<Option<Vec<StoredSessionMeta>>, String> {
        match &self.list_sessions {
            Some(list_sessions) => list_sessions(),
            None => Ok(None),
        }
    }
    fn load_session(&self, session_id: &str) -> Option<StoredSessionRecord> {
        match &self.load_session {
            Some(load_session) => load_session(session_id),
            None => {
                let messages = (self.history)(session_id)?;
                Some(StoredSessionRecord {
                    meta: StoredSessionMeta {
                        stored_session_id: session_id.to_owned(),
                        ..StoredSessionMeta::default()
                    },
                    messages,
                })
            }
        }
    }
    fn set_session_title(&self, session_id: &str, title: &str) -> Result<Option<String>, String> {
        match &self.set_session_title {
            Some(set_session_title) => set_session_title(session_id, title),
            None => Ok(None),
        }
    }
    fn supports_desktop(&self) -> bool {
        self.desktop.is_some()
    }
    fn respond_desktop(
        &self,
        io: DesktopTurnIo,
        session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        match &self.desktop {
            Some(desktop) => desktop(io, session_id, prompt),
            None => (self.run)(session_id, prompt),
        }
    }
    fn desktop_session_ended(&self, session_id: &str) {
        (self.session_end)(session_id);
    }
    fn served_profile(&self) -> Option<ServedProfile> {
        self.served_profile.clone()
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
    pub profile_id: Option<String>,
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
            "profile_id": self.profile_id,
            "desktop_protocol": "hermes-gateway-v1",
            "started_at": self.started_at,
            "last_active_at": self.last_active_at,
        })
    }
    pub fn summary_json(&self) -> Value {
        let mut summary = json!({
            "session_id": self.session_id,
            "stored_session_id": self.stored_session_id,
            "title": self.title,
            "running": self.running,
            "message_count": self.messages.len(),
        });
        if let Some(source) = &self.source {
            summary["source"] = json!(source);
        }
        summary
    }
}

fn stored_summary_json(meta: &StoredSessionMeta) -> Value {
    let mut summary = json!({
        "session_id": meta.stored_session_id,
        "stored_session_id": meta.stored_session_id,
        "title": meta.title,
        "running": false,
    });
    if let Some(message_count) = meta.message_count {
        summary["message_count"] = json!(message_count);
    }
    if let Some(source) = &meta.source {
        summary["source"] = json!(source);
    }
    if let Some(cwd) = &meta.cwd {
        summary["cwd"] = json!(cwd);
    }
    if let Some(model) = &meta.model {
        summary["model"] = json!(model);
    }
    if let Some(started_at) = meta.started_at {
        summary["started_at"] = json!(started_at);
    }
    if let Some(last_active_at) = meta.last_active_at {
        summary["last_active_at"] = json!(last_active_at);
    }
    summary
}

/// Identity of one live websocket connection. Assigned by
/// [`AppState::register_peer`]; never reused within a process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PeerId(u64);

/// What a connection proved when it attached. Fixed for the life of
/// the connection. Only a [`PeerKind::DesktopOperator`] window gets
/// desktop turns (tools, live turn events, renderer requests); a
/// legacy peer — every connection that presented no desktop
/// credential, whatever it claims in `client.capabilities` — never
/// does. The transport that authenticates the desktop credential
/// chooses the kind ([`AppState::register_peer_as`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerKind {
    Legacy,
    DesktopOperator,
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
    /// Connection the request was sent to. `Some` marks a desktop
    /// request: only this peer may answer it, it is never replayed to
    /// other peers, and the legacy by-session lookups skip it.
    pub owner: Option<PeerId>,
    /// Turn admission live when a desktop request was raised; an
    /// answer after a newer admission is stale and refused.
    pub admission_id: Option<String>,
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

/// Why a desktop request ended without an answer from its owner. Every
/// variant is a denial for an approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesktopUnavailable {
    /// The method is not in [`DESKTOP_REQUEST_METHODS`].
    MethodNotAllowed,
    /// Request params were neither an object nor null.
    InvalidParams,
    /// The session is not live in this process.
    SessionNotFound,
    /// No connected window owns the session.
    NoOwner,
    /// The owning window did not declare `server_requests` for this method.
    NotCapable,
    /// [`MAX_PENDING_DESKTOP_REQUESTS`] are already waiting.
    QueueFull,
    /// The owner's writer could not enqueue the request frame.
    WriterUnavailable,
    /// The owning connection closed while the request was open.
    OwnerDisconnected,
    /// Another window took the session, or a new turn was admitted.
    Superseded,
    /// The session was closed.
    SessionClosed,
    /// The session's turn was cancelled.
    Cancelled,
    /// The owner answered with a malformed or forbidden result.
    InvalidResponse,
}

/// Final outcome of [`AppState::request_desktop`].
#[derive(Debug, Clone, PartialEq)]
pub enum DesktopOutcome {
    /// The owning window answered with a valid result.
    Answered(Value),
    /// The owning window answered with a JSON-RPC error (a decline,
    /// including upstream "not shown"). The request ends here; no other
    /// window is asked.
    Declined { code: i64, message: String },
    /// The request could not be delivered or was withdrawn.
    Unavailable(DesktopUnavailable),
    /// No answer before the deadline; the request was withdrawn.
    TimedOut,
}

impl DesktopOutcome {
    /// Whether an `approval` request was granted. Only an accepted
    /// answer carrying a grant choice counts; every other outcome is a
    /// denial.
    pub fn approval_granted(&self) -> bool {
        match self {
            Self::Answered(result) => result
                .get("choice")
                .and_then(Value::as_str)
                .is_some_and(|choice| APPROVAL_GRANT_CHOICES.contains(&choice)),
            _ => false,
        }
    }
}

/// A client's answer to a desktop request, from any answering path.
#[derive(Debug, Clone)]
pub enum DesktopReply {
    Result(Value),
    Error {
        code: i64,
        message: String,
    },
    /// The frame carried neither a usable result nor a usable error.
    Malformed,
}

/// What [`AppState::settle_desktop`] did with an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesktopSettle {
    /// The id is not an open desktop request (a legacy request, an
    /// unknown id, or one already settled/withdrawn). Nothing changed.
    NotDesktop,
    /// The owner's answer was accepted.
    Accepted,
    /// The owner declined; the request ended.
    Declined,
    /// The owner's answer failed validation; the request ended without
    /// a grant.
    Invalid,
    /// The caller is not the owner, named another session, or the
    /// answer is stale. Nothing was settled by this answer.
    Refused,
}

/// Which server->client methods a connection said it will answer.
#[derive(Debug, Clone)]
struct PeerEntry {
    kind: PeerKind,
    /// True only for authenticated desktop WebSocket connections that
    /// opted into live turn event delivery. Keeps synchronous
    /// in-process unit tests quiet on the peer channel.
    stream_events: bool,
    /// Only native loopback peers or ticket-authenticated desktop peers may
    /// access provider-auth RPCs; browser Origin peers stay on other methods.
    provider_auth_allowed: bool,
    outbound: mpsc::Sender<String>,
    /// Set to `true` when `outbound` overflows so the socket writer
    /// closes cleanly and lets the client reconnect and replay.
    overflow: watch::Sender<bool>,
    server_requests: HashSet<String>,
    /// `desktop_local` from `client.capabilities`. A hint about the
    /// client only; it grants nothing.
    desktop_local: bool,
}

impl PeerEntry {
    fn try_send(&self, frame: String) -> bool {
        match self.outbound.try_send(frame) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.overflow.send_replace(true);
                false
            }
            Err(mpsc::error::TrySendError::Closed(_)) => false,
        }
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
    peers: HashMap<PeerId, PeerEntry>,
    next_peer: u64,
    /// Session -> the connection that owns its live turn.
    owners: HashMap<String, PeerId>,
    /// Sessions created or attached by an authenticated desktop
    /// operator. Preserved across disconnect so legacy peers cannot
    /// attach to desktop work while the operator reconnects.
    desktop_sessions: HashSet<String>,
    /// Desktop request id -> the waiting caller.
    desktop_waiters: HashMap<String, oneshot::Sender<DesktopOutcome>>,
    /// Session id -> live (or last settled) interactive connection operation.
    connection_ops: HashMap<String, connection_ops::ConnectionOp>,
}

/// Admitted turn waiting to run on a blocking worker.
pub(crate) struct AdmittedTurn {
    pub session_id: String,
    pub admission_id: String,
    pub start_frame: String,
    text: String,
    desktop_io: Option<DesktopTurnIo>,
    emit_live: bool,
}

/// Clears `session.running` if a worker exits unexpectedly (e.g. a
/// panicking custom responder) while this admission is still current.
struct AdmissionGuard {
    state: AppState,
    session_id: String,
    admission_id: String,
    finished: bool,
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let mut inner = match self.state.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(session) = inner.sessions.get_mut(&self.session_id)
            && session.last_admission_id.as_deref() == Some(&self.admission_id)
        {
            session.running = false;
        }
    }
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
    profile: Option<String>,
    vault: Option<Arc<dyn vault::VaultRpcBackend>>,
    pub(crate) provider_auth_slots: Arc<tokio::sync::Semaphore>,
    provider_auth: Option<Arc<provider_auth::ProviderAuthRuntime>>,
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
            profile: None,
            vault: None,
            provider_auth_slots: Arc::new(tokio::sync::Semaphore::new(8)),
            provider_auth: None,
        }
    }

    /// Attach an injected credential-vault RPC backend for desktop
    /// Settings vault handlers (`vault.list`, `vault.sources`,
    /// `vault.add`, `vault.update`, `vault.remove`).
    pub fn with_vault_backend(mut self, backend: Arc<dyn vault::VaultRpcBackend>) -> Self {
        self.vault = Some(backend);
        self
    }

    /// Bind this gateway instance to one served profile name. RPC
    /// requests specifying any other `profile` are rejected before
    /// store access with `-32602`.
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = Some(profile.into());
        self
    }

    /// Configured profile served by this gateway, if any.
    pub fn profile(&self) -> Option<&str> {
        self.profile.as_deref()
    }

    /// Verified metadata for the served profile, if supplied by the
    /// responder.
    pub(crate) fn served_profile(&self) -> Option<ServedProfile> {
        self.responder.served_profile()
    }

    /// Validate an optional RPC `profile` param against the served
    /// profile before touching session state or the store. Absent or
    /// `null` is accepted; any string not matching the configured
    /// profile exactly (including when no profile is configured) is
    /// refused with `-32602` (`profile is not served by this
    /// connection`).
    pub(crate) fn check_profile(&self, requested: Option<&Value>) -> RpcResult<()> {
        match requested {
            None | Some(Value::Null) => Ok(()),
            Some(Value::String(name)) => {
                if self.profile.as_deref() == Some(name.as_str()) {
                    Ok(())
                } else {
                    Err(RpcError::new(
                        -32602,
                        "profile is not served by this connection",
                    ))
                }
            }
            Some(_) => Err(RpcError::new(
                -32602,
                "invalid params: profile must be a string",
            )),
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
    /// either bound, and returns the exact stamped params object so
    /// live delivery and replay share it verbatim. Forgotten (closed)
    /// sessions advance seq and the eviction watermark but retain
    /// nothing, as upstream.
    fn stamp_event(inner: &mut Inner, config: &Config, session_id: &str, params: Value) -> Value {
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
            return params;
        }
        let size = serde_json::to_vec(&params).map(|b| b.len()).unwrap_or(0);
        if size > config.replay_max_bytes {
            inner.evicted_through.insert(session_id.to_owned(), seq);
            return params;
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
        params
    }

    fn event_frame(stamped: Value) -> String {
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": stamped,
        })
        .to_string()
    }

    fn emit_stamped_to_desktop_owner(inner: &Inner, session_id: &str, stamped: Value) {
        let Some(owner) = inner.owners.get(session_id).copied() else {
            return;
        };
        let Some(peer) = inner.peers.get(&owner) else {
            return;
        };
        if peer.kind == PeerKind::DesktopOperator && peer.stream_events {
            peer.try_send(Self::event_frame(stamped));
        }
    }

    fn stamp_and_emit(
        inner: &mut Inner,
        config: &Config,
        session_id: &str,
        params: Value,
        emit_live: bool,
    ) -> Value {
        let stamped = Self::stamp_event(inner, config, session_id, params);
        if emit_live {
            Self::emit_stamped_to_desktop_owner(inner, session_id, stamped.clone());
        }
        stamped
    }

    fn check_session_access(
        inner: &Inner,
        caller: Option<PeerId>,
        session_id: &str,
    ) -> RpcResult<()> {
        let Some(caller_id) = caller else {
            return Ok(());
        };
        let Some(caller_entry) = inner.peers.get(&caller_id) else {
            return Err(RpcError::new(4009, "caller is not registered"));
        };
        if inner.desktop_sessions.contains(session_id) && caller_entry.kind == PeerKind::Legacy {
            return Err(RpcError::new(
                4009,
                "session is reserved for desktop operator",
            ));
        }
        if let Some(owner_id) = inner.owners.get(session_id).copied()
            && owner_id != caller_id
            && let Some(owner_entry) = inner.peers.get(&owner_id)
            && (owner_entry.kind == PeerKind::DesktopOperator
                || caller_entry.kind == PeerKind::DesktopOperator)
        {
            return Err(RpcError::new(
                4009,
                "session is already owned by another connection",
            ));
        }
        Ok(())
    }

    fn check_stored_session_id(
        session: &SessionState,
        stored_session_id: Option<&str>,
    ) -> RpcResult<()> {
        if let Some(expected) = stored_session_id
            && expected != session.stored_session_id
        {
            return Err(RpcError::new(4009, "stored_session_id mismatch"));
        }
        Ok(())
    }

    fn attach_owner_locked(inner: &mut Inner, session_id: &str, peer: PeerId) -> bool {
        let Some(kind) = inner.peers.get(&peer).map(|entry| entry.kind) else {
            return false;
        };
        if kind == PeerKind::DesktopOperator {
            inner.desktop_sessions.insert(session_id.to_owned());
        }
        let previous = inner.owners.insert(session_id.to_owned(), peer);
        let moved = previous.is_some_and(|prev| prev != peer);
        if moved {
            let stale = Self::desktop_ids_where(inner, |e| {
                e.session_id == session_id && e.owner != Some(peer)
            });
            Self::withdraw_desktop(inner, stale, DesktopUnavailable::Superseded);
            connection_ops::cancel_session_op_locked(inner, session_id, true, false);
        }
        moved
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
            profile_id: self.profile.clone(),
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

    /// [`AppState::create_session`] with server-owned desktop source,
    /// durable store persistence when wired, atomic peer ownership,
    /// and conflict enforcement (`4009`) on idempotency-key hits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create_session_for_peer(
        &self,
        caller: Option<PeerId>,
        title: Option<String>,
        cwd: Option<String>,
        model: Option<String>,
        source: Option<String>,
        idempotency_key: Option<&str>,
        seed_messages: Vec<Value>,
    ) -> RpcResult<SessionState> {
        let (caller_kind, req) = {
            let mut inner = self.lock();
            if let Some(key) = idempotency_key
                && let Some((sid, at)) = inner.idempotency.get(key)
                && at.elapsed().as_secs() < 300
                && let Some(existing) = inner.sessions.get(sid).cloned()
            {
                Self::check_session_access(&inner, caller, &existing.session_id)?;
                let moved = caller.is_some_and(|peer| {
                    Self::attach_owner_locked(&mut inner, &existing.session_id, peer)
                });
                drop(inner);
                if moved {
                    self.responder.desktop_session_ended(&existing.session_id);
                }
                return Ok(existing);
            }
            let caller_kind = caller.and_then(|peer| inner.peers.get(&peer).map(|e| e.kind));
            // Server-owned source for authenticated desktop windows;
            // legacy connections may never claim `source: "desktop"`.
            let source = match caller_kind {
                Some(PeerKind::DesktopOperator) => Some("desktop".to_owned()),
                Some(PeerKind::Legacy) if source.as_deref() == Some("desktop") => None,
                _ => source,
            };
            let req = CreateSessionMeta {
                session_id: uuid::Uuid::new_v4().to_string(),
                title,
                cwd,
                model,
                source,
            };
            (caller_kind, req)
        };
        let stored = self
            .responder
            .create_session(&req)
            .map_err(|e| RpcError::new(-32603, e))?;
        let now = now_epoch_seconds();
        let candidate = match stored {
            Some(meta) => {
                if meta.stored_session_id.trim().is_empty() {
                    return Err(RpcError::new(
                        -32603,
                        "store returned empty stored_session_id",
                    ));
                }
                let stored_session_id = meta.stored_session_id;
                let source = match caller_kind {
                    Some(PeerKind::DesktopOperator) => Some("desktop".to_owned()),
                    _ => meta.source.or(req.source),
                };
                let started_at = meta.started_at.unwrap_or(now);
                let last_active_at = meta.last_active_at.unwrap_or(started_at);
                SessionState {
                    session_id: stored_session_id.clone(),
                    stored_session_id,
                    title: meta.title.or(req.title),
                    cwd: meta.cwd.or(req.cwd),
                    model: meta.model.or(req.model),
                    source,
                    profile_id: self.profile.clone(),
                    messages: seed_messages,
                    running: false,
                    turn_count: 0,
                    cancelled_turns: 0,
                    last_admission_id: None,
                    started_at,
                    last_active_at,
                }
            }
            None => SessionState {
                stored_session_id: req.session_id.clone(),
                session_id: req.session_id,
                title: req.title,
                cwd: req.cwd,
                model: req.model,
                source: req.source,
                profile_id: self.profile.clone(),
                messages: seed_messages,
                running: false,
                turn_count: 0,
                cancelled_turns: 0,
                last_admission_id: None,
                started_at: now,
                last_active_at: now,
            },
        };
        let mut inner = self.lock();
        if let Some(key) = idempotency_key
            && let Some((sid, at)) = inner.idempotency.get(key)
            && at.elapsed().as_secs() < 300
            && let Some(existing) = inner.sessions.get(sid).cloned()
        {
            Self::check_session_access(&inner, caller, &existing.session_id)?;
            let moved = caller.is_some_and(|peer| {
                Self::attach_owner_locked(&mut inner, &existing.session_id, peer)
            });
            drop(inner);
            if moved {
                self.responder.desktop_session_ended(&existing.session_id);
            }
            return Ok(existing);
        }
        if inner.forgotten.contains(&candidate.session_id) {
            return Err(RpcError::new(
                4009,
                "store returned a closed session identifier",
            ));
        }
        if inner.sessions.contains_key(&candidate.session_id) {
            return Err(RpcError::new(
                4009,
                "store returned an already-active session identifier",
            ));
        }
        let session_id = candidate.session_id.clone();
        inner.sessions.insert(session_id.clone(), candidate.clone());
        inner.order.push(session_id.clone());
        if let Some(key) = idempotency_key {
            inner
                .idempotency
                .insert(key.to_owned(), (session_id.clone(), Instant::now()));
        }
        if let Some(peer) = caller {
            Self::attach_owner_locked(&mut inner, &session_id, peer);
        }
        Ok(candidate)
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

    /// Live session summaries merged with durable rows from
    /// [`Responder::list_sessions`] when wired (deduplicated by
    /// `stored_session_id`, live state winning).
    pub(crate) fn list_session_summaries(&self) -> RpcResult<Vec<Value>> {
        let (mut summaries, live_ids): (Vec<Value>, HashSet<String>) = {
            let inner = self.lock();
            let mut out = Vec::with_capacity(inner.order.len());
            let mut ids = HashSet::with_capacity(inner.order.len());
            for id in &inner.order {
                if let Some(session) = inner.sessions.get(id) {
                    ids.insert(session.stored_session_id.clone());
                    out.push(session.summary_json());
                }
            }
            (out, ids)
        };
        if let Some(stored) = self
            .responder
            .list_sessions()
            .map_err(|e| RpcError::new(-32603, e))?
        {
            for meta in stored {
                if !meta.stored_session_id.is_empty() && !live_ids.contains(&meta.stored_session_id)
                {
                    summaries.push(stored_summary_json(&meta));
                }
            }
        }
        Ok(summaries)
    }

    /// Close and forget a session: returns its final transcript. The
    /// replay ring is dropped but seq numbering stays monotonic.
    pub fn close_session(&self, session_id: &str) -> Option<Vec<Value>> {
        self.close_session_for_peer(None, session_id).ok().flatten()
    }

    pub(crate) fn close_session_for_peer(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
    ) -> RpcResult<Option<Vec<Value>>> {
        let mut inner = self.lock();
        Self::check_session_access(&inner, caller, session_id)?;
        let Some(session) = inner.sessions.remove(session_id) else {
            return Ok(None);
        };
        inner.order.retain(|id| id != session_id);
        inner.forgotten.insert(session_id.to_owned());
        if let Some(seq) = inner.next_seq.get(session_id).copied() {
            inner.evicted_through.insert(session_id.to_owned(), seq);
        }
        inner.rings.remove(session_id);
        inner.owners.remove(session_id);
        inner.desktop_sessions.remove(session_id);
        let open = Self::desktop_ids_for_session(&inner, session_id);
        Self::withdraw_desktop(&mut inner, open, DesktopUnavailable::SessionClosed);
        connection_ops::cancel_session_op_locked(&mut inner, session_id, true, false);
        drop(inner);
        self.responder.desktop_session_ended(session_id);
        Ok(Some(session.messages))
    }

    pub(crate) fn ensure_session_access(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
    ) -> RpcResult<()> {
        let inner = self.lock();
        Self::check_session_access(&inner, caller, session_id)
    }

    fn session_mut<'a>(inner: &'a mut Inner, session_id: &str) -> RpcResult<&'a mut SessionState> {
        inner
            .sessions
            .get_mut(session_id)
            .ok_or_else(RpcError::session_not_found)
    }

    fn session_from_stored(&self, session_id: &str, record: StoredSessionRecord) -> SessionState {
        let now = now_epoch_seconds();
        let stored_session_id = if record.meta.stored_session_id.is_empty() {
            session_id.to_owned()
        } else {
            record.meta.stored_session_id
        };
        let started_at = record.meta.started_at.unwrap_or(now);
        let last_active_at = record.meta.last_active_at.unwrap_or(started_at);
        SessionState {
            stored_session_id,
            session_id: session_id.to_owned(),
            title: record.meta.title,
            cwd: record.meta.cwd,
            model: record.meta.model,
            source: record.meta.source,
            profile_id: self.profile.clone(),
            messages: record.messages,
            running: false,
            turn_count: 0,
            cancelled_turns: 0,
            last_admission_id: None,
            started_at,
            last_active_at,
        }
    }

    /// In-memory session, or one materialized from the responder's
    /// durable snapshot (`load_session`, falling back to
    /// `load_history`) when this process never created it — the
    /// cross-restart `session.resume` path.
    pub fn get_or_resume_session(&self, session_id: &str) -> Option<SessionState> {
        if let Some(session) = self.get_session(session_id) {
            return Some(session);
        }
        let record = self.responder.load_session(session_id)?;
        let candidate = self.session_from_stored(session_id, record);
        let mut inner = self.lock();
        if let Some(existing) = inner.sessions.get(session_id) {
            return Some(existing.clone());
        }
        inner
            .sessions
            .insert(session_id.to_owned(), candidate.clone());
        inner.order.push(session_id.to_owned());
        Some(candidate)
    }

    pub(crate) fn resume_session_for_peer(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
        stored_session_id: Option<&str>,
    ) -> RpcResult<SessionState> {
        {
            let mut inner = self.lock();
            if let Some(session) = inner.sessions.get(session_id).cloned() {
                Self::check_session_access(&inner, caller, session_id)?;
                Self::check_stored_session_id(&session, stored_session_id)?;
                let moved = caller
                    .is_some_and(|peer| Self::attach_owner_locked(&mut inner, session_id, peer));
                drop(inner);
                if moved {
                    self.responder.desktop_session_ended(session_id);
                }
                return Ok(session);
            }
        }
        let record = self
            .responder
            .load_session(session_id)
            .ok_or_else(RpcError::session_not_found)?;
        let candidate = self.session_from_stored(session_id, record);
        let mut inner = self.lock();
        let existing = inner.sessions.get(session_id).cloned();
        let target = existing.as_ref().unwrap_or(&candidate);
        Self::check_session_access(&inner, caller, session_id)?;
        Self::check_stored_session_id(target, stored_session_id)?;
        let session = match existing {
            Some(existing) => existing,
            None => {
                inner
                    .sessions
                    .insert(session_id.to_owned(), candidate.clone());
                inner.order.push(session_id.to_owned());
                candidate
            }
        };
        let moved =
            caller.is_some_and(|peer| Self::attach_owner_locked(&mut inner, session_id, peer));
        drop(inner);
        if moved {
            self.responder.desktop_session_ended(session_id);
        }
        Ok(session)
    }

    /// Update a session's display title: validate non-blank (`4021`),
    /// persist FIRST through [`Responder::set_session_title`], update
    /// live session metadata SECOND, then emit `session.title` with
    /// the saved title.
    pub(crate) fn set_session_title_for_peer(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
        stored_session_id: Option<&str>,
        title: &str,
    ) -> RpcResult<(String, String, Option<Value>)> {
        let trimmed = title.trim();
        if trimmed.is_empty() {
            return Err(RpcError::new(4021, "title required"));
        }
        let in_memory_stored_id = {
            let inner = self.lock();
            Self::check_session_access(&inner, caller, session_id)?;
            if let Some(session) = inner.sessions.get(session_id) {
                Self::check_stored_session_id(session, stored_session_id)?;
                Some(session.stored_session_id.clone())
            } else if let Some(expected) = stored_session_id
                && expected != session_id
            {
                return Err(RpcError::new(4009, "stored_session_id mismatch"));
            } else {
                None
            }
        };
        // Persist first, outside the state lock; a store failure leaves
        // live session info untouched and emits no event.
        let saved = match self
            .responder
            .set_session_title(session_id, trimmed)
            .map_err(|e| RpcError::new(-32603, e))?
        {
            Some(saved) => saved,
            None => {
                if in_memory_stored_id.is_none() {
                    return Err(RpcError::session_not_found());
                }
                trimmed.to_owned()
            }
        };
        let mut inner = self.lock();
        let (resolved_stored_id, info) = if let Some(session) = inner.sessions.get_mut(session_id) {
            session.title = Some(saved.clone());
            session.last_active_at = now_epoch_seconds();
            (session.stored_session_id.clone(), Some(session.info_json()))
        } else {
            (
                stored_session_id
                    .or(in_memory_stored_id.as_deref())
                    .unwrap_or(session_id)
                    .to_owned(),
                None,
            )
        };
        let event = json!({
            "type": "session.title",
            "session_id": session_id,
            "payload": {
                "session_id": session_id,
                "stored_session_id": resolved_stored_id,
                "title": saved,
            },
        });
        if info.is_some() {
            Self::stamp_and_emit(&mut inner, &self.config, session_id, event, true);
        } else {
            Self::emit_stamped_to_desktop_owner(&inner, session_id, event);
        }
        Ok((resolved_stored_id, saved, info))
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
        let admitted = self.admit_prompt_inner(None, session_id, text, None, false)?;
        self.run_admitted_turn(admitted)
    }

    pub(crate) fn submit_prompt_for_peer(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
        text: &str,
        stored_session_id: Option<&str>,
    ) -> RpcResult<SubmitOutcome> {
        let admitted =
            self.admit_prompt_inner(caller, session_id, text, stored_session_id, false)?;
        self.run_admitted_turn(admitted)
    }

    /// Admit a prompt for a live websocket connection without running
    /// the responder. The caller replies with `streaming`, pushes
    /// `start_frame`, and executes [`AppState::run_admitted_turn`] on
    /// a blocking worker.
    pub(crate) fn admit_prompt_for_peer(
        &self,
        peer: PeerId,
        session_id: &str,
        text: &str,
        stored_session_id: Option<&str>,
    ) -> RpcResult<AdmittedTurn> {
        self.admit_prompt_inner(Some(peer), session_id, text, stored_session_id, true)
    }

    fn admit_prompt_inner(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
        text: &str,
        stored_session_id: Option<&str>,
        emit_live: bool,
    ) -> RpcResult<AdmittedTurn> {
        let admission_id = format!("adm-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        let (desktop_owner, moved, start_frame, peer_streams) = {
            let mut inner = self.lock();
            Self::check_session_access(&inner, caller, session_id)?;
            let (stored_match, running) = {
                let session = inner
                    .sessions
                    .get(session_id)
                    .ok_or_else(RpcError::session_not_found)?;
                (
                    stored_session_id.is_none_or(|expected| expected == session.stored_session_id),
                    session.running,
                )
            };
            if !stored_match {
                return Err(RpcError::new(4009, "stored_session_id mismatch"));
            }
            if running {
                return Err(RpcError::new(4009, "session already has an active turn"));
            }
            let moved =
                caller.is_some_and(|peer| Self::attach_owner_locked(&mut inner, session_id, peer));
            let session = Self::session_mut(&mut inner, session_id)?;
            session.running = true;
            session.turn_count += 1;
            session.last_admission_id = Some(admission_id.clone());
            session.last_active_at = now_epoch_seconds();
            session
                .messages
                .push(json!({"role": "user", "content": text}));
            // A new admission closes desktop requests raised for an
            // earlier turn: new calls need fresh approval.
            let stale = Self::desktop_ids_for_session(&inner, session_id);
            Self::withdraw_desktop(&mut inner, stale, DesktopUnavailable::Superseded);
            connection_ops::cancel_session_op_locked(&mut inner, session_id, false, emit_live);
            let stamped = Self::stamp_event(
                &mut inner,
                &self.config,
                session_id,
                json!({"type": "message.start", "session_id": session_id,
                       "payload": {"admission_id": admission_id}}),
            );
            // Only a window that authenticated as the desktop
            // operator and owns this session gets a desktop turn.
            let (desktop_owner, peer_streams) = inner
                .owners
                .get(session_id)
                .and_then(|owner| inner.peers.get(owner))
                .map_or((false, false), |peer| {
                    (peer.kind == PeerKind::DesktopOperator, peer.stream_events)
                });
            (
                desktop_owner,
                moved,
                Self::event_frame(stamped),
                peer_streams,
            )
        };
        if moved {
            self.responder.desktop_session_ended(session_id);
        }
        let live = emit_live && peer_streams;
        let desktop_io = (desktop_owner && self.responder.supports_desktop())
            .then(|| DesktopTurnIo::new(self.clone(), session_id, &admission_id, live));
        Ok(AdmittedTurn {
            session_id: session_id.to_owned(),
            admission_id,
            start_frame,
            text: text.to_owned(),
            desktop_io,
            emit_live: live,
        })
    }

    pub(crate) fn run_admitted_turn(&self, admitted: AdmittedTurn) -> RpcResult<SubmitOutcome> {
        let mut guard = AdmissionGuard {
            state: self.clone(),
            session_id: admitted.session_id.clone(),
            admission_id: admitted.admission_id.clone(),
            finished: false,
        };
        let responded = match &admitted.desktop_io {
            Some(io) => {
                self.responder
                    .respond_desktop(io.clone(), &admitted.session_id, &admitted.text)
            }
            None => self.responder.respond(&admitted.session_id, &admitted.text),
        };
        let assistant_text = match responded {
            Ok(text) => text,
            Err(error) => {
                let mut inner = self.lock();
                let still_active = inner.sessions.get(&admitted.session_id).is_some_and(|s| {
                    s.running && s.last_admission_id.as_deref() == Some(&admitted.admission_id)
                });
                if still_active {
                    if let Ok(session) = Self::session_mut(&mut inner, &admitted.session_id) {
                        session.running = false;
                    }
                    Self::stamp_and_emit(
                        &mut inner,
                        &self.config,
                        &admitted.session_id,
                        json!({"type": "message.complete", "session_id": admitted.session_id,
                               "payload": {"admission_id": admitted.admission_id,
                                           "text": format!("Error: {error}"),
                                           "status": "error"}}),
                        admitted.emit_live,
                    );
                }
                guard.finished = true;
                return Err(RpcError::new(-32603, error));
            }
        };
        let mut inner = self.lock();
        let still_active = inner.sessions.get(&admitted.session_id).is_some_and(|s| {
            s.running && s.last_admission_id.as_deref() == Some(&admitted.admission_id)
        });
        if !still_active {
            // Cancelled or superseded while the responder was running:
            // suppress late delta, completion, and assistant message.
            guard.finished = true;
            return Err(RpcError::new(4009, "turn cancelled"));
        }
        // A desktop turn that published real fragments already
        // delivered the text; repeating it as one more delta would
        // duplicate it. The completion always carries the full text.
        if !admitted
            .desktop_io
            .as_ref()
            .is_some_and(DesktopTurnIo::fragments_written)
        {
            Self::stamp_and_emit(
                &mut inner,
                &self.config,
                &admitted.session_id,
                json!({"type": "message.delta", "session_id": admitted.session_id,
                       "payload": {"admission_id": admitted.admission_id,
                                   "text": assistant_text}}),
                admitted.emit_live,
            );
        }
        Self::stamp_and_emit(
            &mut inner,
            &self.config,
            &admitted.session_id,
            json!({"type": "message.complete", "session_id": admitted.session_id,
                   "payload": {"admission_id": admitted.admission_id, "text": assistant_text,
                               "status": "ok"}}),
            admitted.emit_live,
        );
        let session = Self::session_mut(&mut inner, &admitted.session_id)?;
        session
            .messages
            .push(json!({"role": "assistant", "content": assistant_text}));
        session.running = false;
        guard.finished = true;
        Ok(SubmitOutcome {
            admission_id: admitted.admission_id,
            assistant_text,
        })
    }

    /// Cancel/interrupt the session's current (or last) turn. The
    /// cancellation also reaches the responder (its in-flight turn
    /// token), not just this process's bookkeeping.
    pub fn cancel_prompt(&self, session_id: &str, admission_id: Option<&str>) -> RpcResult<String> {
        self.cancel_prompt_for_peer(None, session_id, admission_id)
    }

    pub(crate) fn cancel_prompt_for_peer(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
        admission_id: Option<&str>,
    ) -> RpcResult<String> {
        let (resolved, emit_live) = {
            let mut inner = self.lock();
            Self::check_session_access(&inner, caller, session_id)?;
            let emit_live = caller.is_some_and(|peer| {
                inner.peers.get(&peer).is_some_and(|entry| {
                    entry.kind == PeerKind::DesktopOperator && entry.stream_events
                })
            });
            let session = Self::session_mut(&mut inner, session_id)?;
            if session.running
                && let Some(requested) = admission_id
                && session.last_admission_id.as_deref() != Some(requested)
            {
                return Err(RpcError::new(
                    4009,
                    "admission_id does not match active turn",
                ));
            }
            session.running = false;
            session.cancelled_turns += 1;
            let resolved = admission_id
                .map(ToOwned::to_owned)
                .or_else(|| session.last_admission_id.clone())
                .unwrap_or_default();
            let open = Self::desktop_ids_for_session(&inner, session_id);
            Self::withdraw_desktop(&mut inner, open, DesktopUnavailable::Cancelled);
            connection_ops::cancel_session_op_locked(&mut inner, session_id, false, true);
            (resolved, emit_live)
        };
        self.responder.cancel(session_id);
        let mut inner = self.lock();
        Self::stamp_and_emit(
            &mut inner,
            &self.config,
            session_id,
            json!({"type": "status.update", "session_id": session_id,
                   "payload": {"status": "cancelled", "admission_id": resolved}}),
            emit_live,
        );
        Ok(resolved)
    }

    /// Replay events with `seq > last_seen` for one session.
    pub fn events_since(&self, session_id: &str, last_seen: u64) -> RpcResult<ReplayPage> {
        self.events_since_for_peer(None, session_id, last_seen, None)
    }

    pub(crate) fn events_since_for_peer(
        &self,
        caller: Option<PeerId>,
        session_id: &str,
        last_seen: u64,
        stored_session_id: Option<&str>,
    ) -> RpcResult<ReplayPage> {
        let inner = self.lock();
        Self::check_session_access(&inner, caller, session_id)?;
        if let Some(session) = inner.sessions.get(session_id) {
            Self::check_stored_session_id(session, stored_session_id)?;
        }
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
            owner: None,
            admission_id: None,
        };
        let mut inner = self.lock();
        inner.srq_open.insert(id.clone(), entry);
        inner.srq_order.push(id.clone());
        Ok(id)
    }

    /// Open SRQ snapshots for one session, oldest first. Desktop
    /// requests are excluded: they belong to their owning connection
    /// alone, are never replayed, and a reconnect closes them.
    pub fn open_requests(&self, session_id: &str) -> Vec<Value> {
        let inner = self.lock();
        inner
            .srq_order
            .iter()
            .filter_map(|id| inner.srq_open.get(id))
            .filter(|e| e.owner.is_none() && e.session_id == session_id)
            .map(SrqEntry::snapshot_json)
            .collect()
    }

    /// Settle an open SRQ with a client result. Returns the settled
    /// entry, or `None` when the id is not open (late/duplicate answer).
    /// Desktop requests are never settled here — only
    /// [`AppState::settle_desktop`] may, with its ownership checks.
    pub fn resolve_srq(&self, id: &str, result: Value) -> Option<SrqEntry> {
        self.resolve_srq_for_session(id, None, result)
    }

    /// [`AppState::resolve_srq`], additionally requiring the request to
    /// belong to `session_id` when one is given.
    pub fn resolve_srq_for_session(
        &self,
        id: &str,
        session_id: Option<&str>,
        result: Value,
    ) -> Option<SrqEntry> {
        let mut inner = self.lock();
        let open = inner.srq_open.get(id)?;
        if open.owner.is_some() || session_id.is_some_and(|sid| sid != open.session_id) {
            return None;
        }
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

    /// Oldest open legacy SRQ of `method` for a session. Desktop
    /// requests are never found by session: they need their exact id.
    pub fn find_open_srq(&self, method: &str, session_id: &str) -> Option<String> {
        let inner = self.lock();
        inner
            .srq_order
            .iter()
            .find(|id| {
                inner.srq_open.get(*id).is_some_and(|e| {
                    e.owner.is_none() && e.method == method && e.session_id == session_id
                })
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
        if entry.owner.is_some() {
            return None;
        }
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

    // ---- connections, session ownership, desktop requests ----------

    /// Register one live connection. The receiver yields frames the
    /// gateway pushes to it (desktop requests, owner-scoped events); the
    /// transport must call [`AppState::unregister_peer`] when it closes.
    pub fn register_peer(&self) -> (PeerId, mpsc::Receiver<String>) {
        self.register_peer_as(PeerKind::Legacy)
    }

    /// [`AppState::register_peer`] with the kind the transport
    /// authenticated. Only an authenticated desktop upgrade may pass
    /// [`PeerKind::DesktopOperator`].
    pub fn register_peer_as(&self, kind: PeerKind) -> (PeerId, mpsc::Receiver<String>) {
        let (peer, frames, _overflow_rx) = self.register_peer_streaming(kind, false, true);
        (peer, frames)
    }

    /// Register a websocket peer with its bounded outbound queue,
    /// overflow close signal, and live turn event flag.
    pub(crate) fn register_peer_streaming(
        &self,
        kind: PeerKind,
        stream_events: bool,
        provider_auth_allowed: bool,
    ) -> (PeerId, mpsc::Receiver<String>, watch::Receiver<bool>) {
        let (outbound, frames) = mpsc::channel(PEER_OUTBOUND_CAPACITY);
        let (overflow, overflow_rx) = watch::channel(false);
        let mut inner = self.lock();
        inner.next_peer += 1;
        let peer = PeerId(inner.next_peer);
        inner.peers.insert(
            peer,
            PeerEntry {
                kind,
                stream_events,
                provider_auth_allowed,
                outbound,
                overflow,
                server_requests: HashSet::new(),
                desktop_local: false,
            },
        );
        (peer, frames, overflow_rx)
    }

    pub(crate) fn send_to_peer(&self, peer: PeerId, frame: String) -> bool {
        let inner = self.lock();
        inner
            .peers
            .get(&peer)
            .is_some_and(|entry| entry.try_send(frame))
    }

    /// Forget a closed connection: it no longer owns any session, and
    /// every desktop request waiting on it ends as
    /// [`DesktopUnavailable::OwnerDisconnected`].
    pub fn unregister_peer(&self, peer: PeerId) {
        let ended: Vec<String> = {
            let mut inner = self.lock();
            inner.peers.remove(&peer);
            let ended: Vec<String> = inner
                .owners
                .iter()
                .filter(|(_, owner)| **owner == peer)
                .map(|(session, _)| session.clone())
                .collect();
            inner.owners.retain(|_, owner| *owner != peer);
            let open = Self::desktop_ids_where(&inner, |e| e.owner == Some(peer));
            Self::withdraw_desktop(&mut inner, open, DesktopUnavailable::OwnerDisconnected);
            connection_ops::cancel_peer_ops_locked(&mut inner, peer);
            ended
        };
        self.forget_provider_auth_peer(peer);
        // Outside the lock: the responder may tear down hosts.
        for session_id in ended {
            self.responder.desktop_session_ended(&session_id);
        }
    }

    /// Record `client.capabilities` for a connection. `server_requests`
    /// is `true` (every method in [`DESKTOP_REQUEST_METHODS`]), `false`,
    /// or an array of method names; `desktop_local` is a hint only.
    pub fn record_client_capabilities(
        &self,
        peer: PeerId,
        server_requests: Option<&Value>,
        desktop_local: Option<&Value>,
    ) -> RpcResult<()> {
        let methods: Option<HashSet<String>> = match server_requests {
            None | Some(Value::Null) => None,
            Some(Value::Bool(true)) => Some(
                DESKTOP_REQUEST_METHODS
                    .iter()
                    .map(|m| (*m).to_owned())
                    .collect(),
            ),
            Some(Value::Bool(false)) => Some(HashSet::new()),
            Some(Value::Array(items)) => {
                let mut set = HashSet::new();
                for item in items {
                    let method = item.as_str().ok_or_else(|| {
                        RpcError::new(
                            -32602,
                            "invalid params: server_requests entries must be strings",
                        )
                    })?;
                    set.insert(method.to_owned());
                }
                Some(set)
            }
            Some(_) => {
                return Err(RpcError::new(
                    -32602,
                    "invalid params: server_requests must be a boolean or an array",
                ));
            }
        };
        let desktop_local = match desktop_local {
            None | Some(Value::Null) => None,
            Some(Value::Bool(flag)) => Some(*flag),
            Some(_) => {
                return Err(RpcError::new(
                    -32602,
                    "invalid params: desktop_local must be a boolean",
                ));
            }
        };
        let mut inner = self.lock();
        let entry = inner
            .peers
            .get_mut(&peer)
            .ok_or_else(|| RpcError::new(-32603, "connection is not registered"))?;
        if let Some(methods) = methods {
            entry.server_requests = methods;
        }
        if let Some(flag) = desktop_local {
            entry.desktop_local = flag;
        }
        Ok(())
    }

    /// Whether a connection reported itself as the local desktop app.
    /// A hint for presentation only; never an authorization input.
    pub fn peer_is_desktop_local(&self, peer: PeerId) -> bool {
        self.lock()
            .peers
            .get(&peer)
            .is_some_and(|entry| entry.desktop_local)
    }

    /// Make `peer` the window that owns `session_id` (create, resume
    /// and submit attach). When ownership moves, desktop requests raised
    /// toward the previous owner close: new calls need fresh approval.
    pub fn attach_session_owner(&self, session_id: &str, peer: PeerId) {
        let moved = {
            let mut inner = self.lock();
            Self::attach_owner_locked(&mut inner, session_id, peer)
        };
        // Grants held for the previous window do not carry over.
        if moved {
            self.responder.desktop_session_ended(session_id);
        }
    }

    /// The connection that currently owns a session, if any.
    pub fn session_owner(&self, session_id: &str) -> Option<PeerId> {
        self.lock().owners.get(session_id).copied()
    }

    /// Push one frame to a connection. `false` when the connection is
    /// gone or its bounded writer cannot take the frame now.
    pub fn emit_to_peer(&self, peer: PeerId, frame: &Value) -> bool {
        let inner = self.lock();
        inner
            .peers
            .get(&peer)
            .is_some_and(|entry| entry.try_send(frame.to_string()))
    }

    fn emit_to_session_owner(&self, session_id: &str, peer: PeerId, frame: &Value) -> bool {
        let inner = self.lock();
        if inner.owners.get(session_id) != Some(&peer) {
            return false;
        }
        inner
            .peers
            .get(&peer)
            .is_some_and(|entry| entry.try_send(frame.to_string()))
    }

    /// Emitter bound to the session's current owner, for tracked
    /// `agent.terminal.output` frames between turns. It stops delivering
    /// as soon as another window owns the session or the owner leaves.
    pub fn session_emitter(&self, session_id: &str) -> Option<SessionEmitter> {
        let peer = self.session_owner(session_id)?;
        Some(SessionEmitter {
            state: self.clone(),
            session_id: session_id.to_owned(),
            peer,
        })
    }

    fn desktop_ids_where(inner: &Inner, matches: impl Fn(&SrqEntry) -> bool) -> Vec<String> {
        inner
            .srq_order
            .iter()
            .filter(|id| {
                inner
                    .srq_open
                    .get(*id)
                    .is_some_and(|e| e.owner.is_some() && matches(e))
            })
            .cloned()
            .collect()
    }

    fn desktop_ids_for_session(inner: &Inner, session_id: &str) -> Vec<String> {
        Self::desktop_ids_where(inner, |e| e.session_id == session_id)
    }

    /// Close desktop requests without an answer and wake their waiters.
    fn withdraw_desktop(inner: &mut Inner, ids: Vec<String>, reason: DesktopUnavailable) {
        for id in ids {
            Self::remove_open(inner, &id);
            if let Some(waiter) = inner.desktop_waiters.remove(&id) {
                // The waiter may already have given up (timeout or
                // cancellation); then there is no one left to tell.
                let _ = waiter.send(DesktopOutcome::Unavailable(reason));
            }
        }
    }

    fn remove_open(inner: &mut Inner, id: &str) -> Option<SrqEntry> {
        let entry = inner.srq_open.remove(id)?;
        inner.srq_order.retain(|open| open != id);
        Some(entry)
    }

    /// Ask the window that owns `session_id` to answer a server->client
    /// request and wait for it, at most `timeout`.
    ///
    /// The frame (`{"jsonrpc":"2.0","id":"srq-<uuid>","method":..,
    /// "params":{..,"session_id":..}}`) goes to the owning connection
    /// only — never broadcast, never stamped into replay. Only that
    /// connection's answer settles it ([`AppState::settle_desktop`]).
    /// Owner disconnect, ownership change, a new turn, cancel, close,
    /// timeout, or dropping this future all withdraw the request, after
    /// which any answer has no effect. Gateway state is never locked
    /// while waiting.
    pub async fn request_desktop(
        &self,
        session_id: &str,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> DesktopOutcome {
        self.request_desktop_fenced(session_id, None, method, params, timeout)
            .await
    }

    /// [`AppState::request_desktop`], refused as
    /// [`DesktopUnavailable::Superseded`] unless the session's live
    /// admission is still `admission` (checked under the same lock
    /// that registers the request).
    async fn request_desktop_fenced(
        &self,
        session_id: &str,
        admission: Option<&str>,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> DesktopOutcome {
        use DesktopUnavailable as U;
        if !DESKTOP_REQUEST_METHODS.contains(&method) {
            return DesktopOutcome::Unavailable(U::MethodNotAllowed);
        }
        let mut params = match params {
            Value::Object(map) => map,
            Value::Null => Map::new(),
            _ => return DesktopOutcome::Unavailable(U::InvalidParams),
        };
        params.insert(
            "session_id".to_owned(),
            Value::String(session_id.to_owned()),
        );
        let id = format!("srq-{}", uuid::Uuid::new_v4());
        let (waiter, mut answer) = oneshot::channel();
        {
            let mut inner = self.lock();
            let Some(session) = inner.sessions.get(session_id) else {
                return DesktopOutcome::Unavailable(U::SessionNotFound);
            };
            let admission_id = session.last_admission_id.clone();
            if admission.is_some_and(|expected| {
                !session.running || admission_id.as_deref() != Some(expected)
            }) {
                return DesktopOutcome::Unavailable(U::Superseded);
            }
            let Some(owner) = inner.owners.get(session_id).copied() else {
                return DesktopOutcome::Unavailable(U::NoOwner);
            };
            let Some(peer) = inner.peers.get(&owner) else {
                return DesktopOutcome::Unavailable(U::NoOwner);
            };
            if !peer.server_requests.contains(method) {
                return DesktopOutcome::Unavailable(U::NotCapable);
            }
            if inner.desktop_waiters.len() >= MAX_PENDING_DESKTOP_REQUESTS {
                return DesktopOutcome::Unavailable(U::QueueFull);
            }
            let outbound = peer.outbound.clone();
            let overflow = peer.overflow.clone();
            let frame = json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": Value::Object(params.clone()),
            });
            // Register before sending so a fast answer finds the entry.
            inner.srq_open.insert(
                id.clone(),
                SrqEntry {
                    id: id.clone(),
                    method: method.to_owned(),
                    session_id: session_id.to_owned(),
                    params: Value::Object(params),
                    qids: None,
                    locked: Default::default(),
                    result: None,
                    owner: Some(owner),
                    admission_id,
                },
            );
            inner.srq_order.push(id.clone());
            inner.desktop_waiters.insert(id.clone(), waiter);
            match outbound.try_send(frame.to_string()) {
                Ok(()) => {}
                Err(mpsc::error::TrySendError::Full(_)) => {
                    overflow.send_replace(true);
                    Self::remove_open(&mut inner, &id);
                    inner.desktop_waiters.remove(&id);
                    return DesktopOutcome::Unavailable(U::WriterUnavailable);
                }
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    Self::remove_open(&mut inner, &id);
                    inner.desktop_waiters.remove(&id);
                    return DesktopOutcome::Unavailable(U::WriterUnavailable);
                }
            }
        }
        let guard = PendingDesktop {
            state: self.clone(),
            id,
        };
        let outcome = match tokio::time::timeout(timeout, &mut answer).await {
            Ok(Ok(outcome)) => outcome,
            // Every path that removes the waiter sends first; a dropped
            // sender without a message means the entry was withdrawn.
            Ok(Err(_)) => DesktopOutcome::Unavailable(U::Cancelled),
            Err(_) => {
                // Withdraw under the lock, then take an answer that was
                // settled in the same instant, if any.
                guard.withdraw();
                answer.try_recv().unwrap_or(DesktopOutcome::TimedOut)
            }
        };
        drop(guard);
        outcome
    }

    /// Whether `id` is an open desktop (owner-routed) request.
    pub fn is_desktop_request(&self, id: &str) -> bool {
        self.lock()
            .srq_open
            .get(id)
            .is_some_and(|entry| entry.owner.is_some())
    }

    /// Settle a desktop request with an answer from `caller`, after
    /// checking, in order: the request is open, `caller` owns it and
    /// still owns its session, `session_id` (when the path carries one)
    /// is the request's session, the method is allowlisted, the turn
    /// admission is unchanged, and the answer's shape. Refused answers
    /// change nothing; a malformed answer from the owner ends the
    /// request without a grant; a JSON-RPC error is a decline.
    pub fn settle_desktop(
        &self,
        caller: Option<PeerId>,
        id: &str,
        session_id: Option<&str>,
        reply: DesktopReply,
    ) -> DesktopSettle {
        let mut inner = self.lock();
        let Some(entry) = inner.srq_open.get(id) else {
            return DesktopSettle::NotDesktop;
        };
        let Some(owner) = entry.owner else {
            return DesktopSettle::NotDesktop;
        };
        if caller != Some(owner) || inner.owners.get(&entry.session_id) != Some(&owner) {
            return DesktopSettle::Refused;
        }
        if session_id.is_some_and(|sid| sid != entry.session_id) {
            return DesktopSettle::Refused;
        }
        let method = entry.method.clone();
        let admission_current = inner
            .sessions
            .get(&entry.session_id)
            .is_some_and(|s| s.last_admission_id == entry.admission_id);
        if !DESKTOP_REQUEST_METHODS.contains(&method.as_str()) || !admission_current {
            Self::withdraw_desktop(
                &mut inner,
                vec![id.to_owned()],
                DesktopUnavailable::Superseded,
            );
            return DesktopSettle::Refused;
        }
        let (outcome, settle) = match reply {
            DesktopReply::Result(result) if valid_desktop_result(&method, &result) => {
                (DesktopOutcome::Answered(result), DesktopSettle::Accepted)
            }
            DesktopReply::Result(_) | DesktopReply::Malformed => (
                DesktopOutcome::Unavailable(DesktopUnavailable::InvalidResponse),
                DesktopSettle::Invalid,
            ),
            DesktopReply::Error { code, message } => (
                DesktopOutcome::Declined { code, message },
                DesktopSettle::Declined,
            ),
        };
        Self::remove_open(&mut inner, id);
        if let DesktopOutcome::Answered(result) = &outcome {
            inner.srq_settled.insert(id.to_owned(), result.clone());
        }
        if let Some(waiter) = inner.desktop_waiters.remove(id) {
            // A waiter that already gave up has withdrawn the entry
            // under this same lock, so reaching here means it is live;
            // a failed send can only race its cancellation.
            let _ = waiter.send(outcome);
        }
        settle
    }
}

/// Whether an owner's result has the shape its method requires.
fn valid_desktop_result(method: &str, result: &Value) -> bool {
    let Some(object) = result.as_object() else {
        return false;
    };
    match method {
        "approval" => {
            let choice_known = object
                .get("choice")
                .and_then(Value::as_str)
                .is_some_and(|c| c == APPROVAL_DENY_CHOICE || APPROVAL_GRANT_CHOICES.contains(&c));
            // A desktop action is approved per request: `all: true`
            // (approve everything pending) can never grant it.
            let all_ok = matches!(
                object.get("all"),
                None | Some(Value::Null | Value::Bool(false))
            );
            choice_known && all_ok
        }
        "terminal.read" | "window.read" | "preview.read" => {
            object.get("value").is_some_and(Value::is_string)
        }
        _ => false,
    }
}

/// Withdraws a desktop request whose waiter stops waiting (timeout, or
/// the future being dropped by cancellation).
struct PendingDesktop {
    state: AppState,
    id: String,
}

impl PendingDesktop {
    fn withdraw(&self) {
        // Recover a poisoned lock: this runs from Drop, possibly while
        // unwinding, and only removes this request's own entries.
        let mut inner = match self.state.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner
            .srq_open
            .get(&self.id)
            .is_some_and(|entry| entry.owner.is_some())
        {
            AppState::remove_open(&mut inner, &self.id);
        }
        inner.desktop_waiters.remove(&self.id);
    }
}

impl Drop for PendingDesktop {
    fn drop(&mut self) {
        self.withdraw();
    }
}

/// Owner-checked emitter for one session (see
/// [`AppState::session_emitter`]).
#[derive(Clone)]
pub struct SessionEmitter {
    state: AppState,
    session_id: String,
    peer: PeerId,
}

impl SessionEmitter {
    /// Send one `agent.terminal.output` event to the session's owner.
    /// Ephemeral: not stamped into replay. `false` when the owner
    /// changed, left, or its writer cannot enqueue the frame.
    pub fn emit_terminal_output(&self, payload: Value) -> bool {
        let frame = json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": TERMINAL_OUTPUT_EVENT,
                "session_id": self.session_id,
                "payload": payload,
            },
        });
        self.state
            .emit_to_session_owner(&self.session_id, self.peer, &frame)
    }
}

/// The server-provided route between one desktop turn and the window
/// that owns its session: live turn events into the session's replay
/// ring, ephemeral GUI events to the owner, and renderer requests
/// answered only by the owner. Bound to one session and one turn
/// admission: once that admission ends (completion, cancel, a newer
/// turn, close) every emit reports `false` and every ask is refused.
/// Built only by [`AppState::submit_prompt`] for an authenticated
/// desktop window; there is no public constructor.
#[derive(Clone)]
pub struct DesktopTurnIo {
    state: AppState,
    session_id: String,
    admission_id: String,
    fragments_written: Arc<AtomicBool>,
    emit_live: bool,
}

impl DesktopTurnIo {
    fn new(state: AppState, session_id: &str, admission_id: &str, emit_live: bool) -> Self {
        Self {
            state,
            session_id: session_id.to_owned(),
            admission_id: admission_id.to_owned(),
            fragments_written: Arc::new(AtomicBool::new(false)),
            emit_live,
        }
    }

    /// The session this turn runs in (trusted: set by the server).
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The admission this turn was granted.
    pub fn admission_id(&self) -> &str {
        &self.admission_id
    }

    /// Whether a non-empty `message.delta` fragment was published.
    pub fn fragments_written(&self) -> bool {
        self.fragments_written.load(Ordering::Acquire)
    }

    /// Publish one event for this turn. [`DESKTOP_TURN_EVENTS`] are
    /// stamped into the session's replay ring with this turn's
    /// `admission_id`; [`DESKTOP_GUI_EVENTS`] go to the owning window
    /// only and are never replayed. `false` when the event is not
    /// allowlisted, `payload` is not an object, the admission ended,
    /// or (GUI events) no owner can take the frame now.
    pub fn emit(&self, event: &str, payload: Value) -> bool {
        let Value::Object(mut payload) = payload else {
            return false;
        };
        let mut inner = self.state.lock();
        let live = inner.sessions.get(&self.session_id).is_some_and(|session| {
            session.running && session.last_admission_id.as_deref() == Some(&self.admission_id)
        });
        if !live {
            return false;
        }
        if DESKTOP_TURN_EVENTS.contains(&event) {
            let fragment = event == "message.delta"
                && payload
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty());
            payload.insert(
                "admission_id".to_owned(),
                Value::String(self.admission_id.clone()),
            );
            let stamped = AppState::stamp_event(
                &mut inner,
                &self.state.config,
                &self.session_id,
                json!({"type": event, "session_id": self.session_id,
                       "payload": Value::Object(payload)}),
            );
            if self.emit_live {
                AppState::emit_stamped_to_desktop_owner(&inner, &self.session_id, stamped);
            }
            if fragment {
                self.fragments_written.store(true, Ordering::Release);
            }
            return true;
        }
        if !DESKTOP_GUI_EVENTS.contains(&event) {
            return false;
        }
        let Some(owner) = inner.owners.get(&self.session_id).copied() else {
            return false;
        };
        let frame = json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {"type": event, "session_id": self.session_id,
                       "payload": Value::Object(payload)},
        });
        inner.peers.get(&owner).is_some_and(|peer| {
            peer.kind == PeerKind::DesktopOperator && peer.try_send(frame.to_string())
        })
    }

    /// Ask the owning window one renderer request
    /// ([`DESKTOP_REQUEST_METHODS`]) and wait at most `timeout`.
    /// `Ok` carries the owner's validated result. A decline is the
    /// owner's JSON-RPC error; anything that kept the owner from
    /// answering is [`DESKTOP_REQUEST_UNAVAILABLE`] (with
    /// `data.reason`) or [`DESKTOP_REQUEST_TIMED_OUT`]. Callers treat
    /// every `Err` as "no answer" — for an approval, a denial.
    pub async fn ask(&self, method: &str, params: Value, timeout: Duration) -> RpcResult<Value> {
        let outcome = self
            .state
            .request_desktop_fenced(
                &self.session_id,
                Some(&self.admission_id),
                method,
                params,
                timeout,
            )
            .await;
        match outcome {
            DesktopOutcome::Answered(result) => Ok(result),
            DesktopOutcome::Declined { code, message } => Err(RpcError::new(code, message)),
            DesktopOutcome::Unavailable(reason) => Err(RpcError::with_data(
                DESKTOP_REQUEST_UNAVAILABLE,
                "desktop request unavailable",
                json!({"reason": format!("{reason:?}")}),
            )),
            DesktopOutcome::TimedOut => Err(RpcError::new(
                DESKTOP_REQUEST_TIMED_OUT,
                "desktop request timed out",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Captured = Arc<Mutex<Vec<DesktopTurnIo>>>;

    /// Responder whose desktop hook keeps the server's io and emits
    /// the given fragments; the plain path is recorded separately.
    fn desktop_responder(fragments: &'static [&'static str]) -> (ClosureResponder, Captured) {
        let captured: Captured = Arc::new(Mutex::new(Vec::new()));
        let seen = captured.clone();
        let responder = ClosureResponder::new(|_, _| Ok("plain reply".to_owned())).with_desktop(
            move |io, _session, _prompt| {
                for fragment in fragments {
                    assert!(io.emit("message.delta", json!({"text": fragment})));
                }
                seen.lock().unwrap().push(io);
                Ok("desktop reply".to_owned())
            },
        );
        (responder, captured)
    }

    fn session_with_owner(
        state: &AppState,
        kind: PeerKind,
    ) -> (String, PeerId, mpsc::Receiver<String>) {
        let session = state.create_session(None, None, None, None, None, Vec::new());
        let (peer, frames) = state.register_peer_as(kind);
        state.attach_session_owner(&session.session_id, peer);
        (session.session_id, peer, frames)
    }

    fn event_types(state: &AppState, session_id: &str) -> Vec<(String, Value)> {
        state
            .events_since(session_id, 0)
            .unwrap()
            .events
            .into_iter()
            .map(|e| (e["type"].as_str().unwrap().to_owned(), e["payload"].clone()))
            .collect()
    }

    #[test]
    fn only_an_operator_window_gets_a_desktop_turn() {
        let (responder, captured) = desktop_responder(&[]);
        let state = AppState::new(Arc::new(responder));
        let (legacy, _peer, _frames) = session_with_owner(&state, PeerKind::Legacy);
        let plain = state.submit_prompt(&legacy, "hi").unwrap();
        assert_eq!(plain.assistant_text, "plain reply");
        assert!(
            captured.lock().unwrap().is_empty(),
            "legacy peer got a hook"
        );

        // `desktop_local` and server_requests claims grant nothing.
        let (claimed, peer, _f) = session_with_owner(&state, PeerKind::Legacy);
        state
            .record_client_capabilities(peer, Some(&json!(true)), Some(&json!(true)))
            .unwrap();
        assert_eq!(
            state.submit_prompt(&claimed, "hi").unwrap().assistant_text,
            "plain reply"
        );

        let unowned = state.create_session(None, None, None, None, None, Vec::new());
        assert_eq!(
            state
                .submit_prompt(&unowned.session_id, "hi")
                .unwrap()
                .assistant_text,
            "plain reply"
        );

        let (desktop, _peer, _frames) = session_with_owner(&state, PeerKind::DesktopOperator);
        let outcome = state.submit_prompt(&desktop, "hi").unwrap();
        assert_eq!(outcome.assistant_text, "desktop reply");
        let ios = captured.lock().unwrap();
        assert_eq!(ios.len(), 1);
        assert_eq!(ios[0].session_id(), desktop);
        assert_eq!(ios[0].admission_id(), outcome.admission_id);
    }

    #[test]
    fn real_fragments_replace_the_whole_text_delta() {
        let (responder, _captured) = desktop_responder(&["desk", "top reply"]);
        let state = AppState::new(Arc::new(responder));
        let (session, _peer, _frames) = session_with_owner(&state, PeerKind::DesktopOperator);
        let outcome = state.submit_prompt(&session, "hi").unwrap();
        let events = event_types(&state, &session);
        let deltas: Vec<&Value> = events
            .iter()
            .filter(|(kind, _)| kind == "message.delta")
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(deltas.len(), 2, "no extra whole-text delta: {events:?}");
        assert_eq!(deltas[0]["text"], "desk");
        assert_eq!(deltas[1]["admission_id"], outcome.admission_id.as_str());
        let complete = events.last().unwrap();
        assert_eq!(complete.0, "message.complete");
        assert_eq!(complete.1["text"], "desktop reply");

        // A desktop turn that streamed nothing still delivers its text.
        let (quiet, _c) = desktop_responder(&[]);
        let state = AppState::new(Arc::new(quiet));
        let (session, _peer, _frames) = session_with_owner(&state, PeerKind::DesktopOperator);
        state.submit_prompt(&session, "hi").unwrap();
        let deltas: Vec<Value> = event_types(&state, &session)
            .into_iter()
            .filter(|(kind, _)| kind == "message.delta")
            .map(|(_, payload)| payload)
            .collect();
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0]["text"], "desktop reply");
    }

    #[tokio::test]
    async fn io_is_fenced_to_its_admission() {
        let (responder, captured) = desktop_responder(&[]);
        let state = AppState::new(Arc::new(responder));
        let (session, _peer, mut frames) = session_with_owner(&state, PeerKind::DesktopOperator);
        state
            .record_client_capabilities(_peer, Some(&json!(true)), None)
            .unwrap();
        state.submit_prompt(&session, "hi").unwrap();
        let io = captured.lock().unwrap().pop().unwrap();
        let before = state.events_since(&session, 0).unwrap().latest_seq;
        assert!(!io.emit("message.delta", json!({"text": "late"})));
        assert!(!io.emit("tool.start", json!({"name": "x"})));
        assert!(!io.emit("preview.open", json!({"url": "x"})));
        assert_eq!(state.events_since(&session, 0).unwrap().latest_seq, before);
        let error = io
            .ask("approval", json!({}), Duration::from_secs(30))
            .await
            .expect_err("an ended turn cannot ask");
        assert_eq!(error.code, DESKTOP_REQUEST_UNAVAILABLE);
        assert!(frames.try_recv().is_err(), "nothing reached the window");
    }

    #[test]
    fn gui_events_reach_only_the_owner_and_are_never_replayed() {
        let frames_seen: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = frames_seen.clone();
        let responder =
            ClosureResponder::new(|_, _| Ok("plain".to_owned())).with_desktop(move |io, _, _| {
                let mut results = seen.lock().unwrap();
                results.push(io.emit("preview.open", json!({"url": "file:///tmp/x"})));
                results.push(io.emit("unknown.event", json!({})));
                results.push(io.emit("tool.start", json!("not an object")));
                Ok("done".to_owned())
            });
        let state = AppState::new(Arc::new(responder));
        let (session, _peer, mut frames) = session_with_owner(&state, PeerKind::DesktopOperator);
        let (_other, _other_frames) = state.register_peer_as(PeerKind::DesktopOperator);
        state.submit_prompt(&session, "hi").unwrap();
        assert_eq!(*frames_seen.lock().unwrap(), vec![true, false, false]);
        let frame: Value = serde_json::from_str(&frames.try_recv().unwrap()).unwrap();
        assert_eq!(frame["params"]["type"], "preview.open");
        assert!(
            event_types(&state, &session)
                .iter()
                .all(|(kind, _)| kind != "preview.open"),
            "GUI events stay out of replay"
        );
    }

    #[test]
    fn desktop_state_ends_on_disconnect_move_and_close() {
        let ended: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let log = ended.clone();
        let responder = ClosureResponder::new(|_, _| Ok(String::new()))
            .with_session_end(move |sid| log.lock().unwrap().push(sid.to_owned()));
        let state = AppState::new(Arc::new(responder));

        let (a, peer_a, _fa) = session_with_owner(&state, PeerKind::DesktopOperator);
        state.unregister_peer(peer_a);
        assert_eq!(*ended.lock().unwrap(), vec![a.clone()]);

        let (b, _peer_b, _fb) = session_with_owner(&state, PeerKind::DesktopOperator);
        let (peer_c, _fc) = state.register_peer_as(PeerKind::DesktopOperator);
        state.attach_session_owner(&b, peer_c);
        // Re-attaching the same owner is not a move.
        state.attach_session_owner(&b, peer_c);
        assert_eq!(*ended.lock().unwrap(), vec![a.clone(), b.clone()]);

        state.close_session(&b).unwrap();
        assert_eq!(*ended.lock().unwrap(), vec![a, b.clone(), b]);
    }

    #[test]
    fn peer_outbound_queue_capacity_is_128_and_overflow_signals_close() {
        assert_eq!(PEER_OUTBOUND_CAPACITY, 128);
        let state = AppState::with_echo();
        let (peer, _frames, overflow_rx) =
            state.register_peer_streaming(PeerKind::DesktopOperator, true, true);
        for index in 0..PEER_OUTBOUND_CAPACITY {
            assert!(
                state.emit_to_peer(peer, &json!({"n": index})),
                "frame {index} must fit within queue capacity"
            );
            assert!(!*overflow_rx.borrow(), "must not overflow before capacity");
        }
        assert!(
            !state.emit_to_peer(peer, &json!({"n": PEER_OUTBOUND_CAPACITY})),
            "frame beyond capacity must report failure"
        );
        assert!(
            *overflow_rx.borrow(),
            "overflow must signal the writer to close the socket"
        );
    }
}
