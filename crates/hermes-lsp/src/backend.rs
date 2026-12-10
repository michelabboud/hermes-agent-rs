//! Language-server lifecycle: spawn, initialize, restart-on-crash.
//!
//! The backend is a child process described by a fixed argv
//! ([`CommandSpec`]). Shell strings are rejected at construction:
//! there is no `sh -c` path anywhere in this crate. Spawning follows
//! the Python client contract sampled from `agent/lsp/client.py`:
//! own process (piped stdio), stderr drained to a bounded tail,
//! `initialize` handshake with timeout, then `initialized`.
//! Shutdown is `shutdown` request (2 s) + `exit` notification, a 1 s
//! grace wait, then kill. Broken pipes mark the session dead; the
//! next request respawns (bounded retries with backoff) and replays
//! `didOpen` for every tracked document.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWrite, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio::task::JoinHandle;

use crate::diagnostics::DEFAULT_DEBOUNCE;
use crate::framing::{Frame, FrameReader, write_frame};
use crate::rpc::{self, Message, RpcError};
use crate::types::{PublishDiagnosticsParams, TextDocumentItem};

/// Errors from the backend surface. None of these panic.
#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    /// Invalid command specification (e.g. a shell string).
    #[error("invalid command spec: {0}")]
    InvalidSpec(String),
    /// No backend configured, or not currently running.
    #[error("backend not running")]
    NotRunning,
    /// Process spawn failed.
    #[error("backend spawn failed: {0}")]
    Spawn(String),
    /// Backend process exited / pipe broke (restartable).
    #[error("backend exited: {0}")]
    Exited(String),
    /// Request timed out waiting for the backend.
    #[error("backend request timed out: {0}")]
    Timeout(String),
    /// Backend returned a JSON-RPC error (not restartable).
    #[error("backend error {code}: {message}")]
    Remote {
        /// RPC error code.
        code: i64,
        /// RPC error message.
        message: String,
    },
}

impl From<RpcError> for BackendError {
    fn from(e: RpcError) -> Self {
        BackendError::Remote {
            code: e.code,
            message: e.message,
        }
    }
}

/// Bounded restart policy: at most `max_retries` consecutive
/// spawn/init/request failures before the backend is given up on
/// ("broken" in Python manager terms) until the next explicit
/// `ensure_running` after a successful run resets the counter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestartPolicy {
    /// Max consecutive failures tolerated.
    pub max_retries: u32,
    /// Base backoff between attempts (linear in attempt number).
    pub backoff: Duration,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            max_retries: 3,
            backoff: Duration::from_millis(50),
        }
    }
}

/// Fixed-argv backend command. Construct via [`CommandSpec::new`]
/// (validating) — raw shell strings are never accepted.
#[derive(Debug, Clone, PartialEq)]
pub struct CommandSpec {
    /// Argument vector; `argv[0]` is the program.
    pub argv: Vec<String>,
    /// Extra environment entries merged over the parent environment.
    pub env: BTreeMap<String, String>,
    /// Working directory for the child, if any.
    pub cwd: Option<PathBuf>,
}

const SHELL_METACHARS: &[char] = &[
    ';', '|', '&', '$', '>', '<', '`', '\n', '\r', '"', '\'', '\\',
];

impl CommandSpec {
    /// Build a spec from an argv vector, rejecting shell shapes:
    /// empty argv, whitespace/control/metachars in `argv[0]`, and
    /// `sh|bash|zsh|fish -c …` invocations.
    pub fn new(argv: Vec<String>) -> Result<Self, BackendError> {
        Self::validate(&argv)?;
        Ok(Self {
            argv,
            env: BTreeMap::new(),
            cwd: None,
        })
    }

    /// Build a spec from a single program token. Any string that
    /// looks like a shell command line (whitespace, metacharacters)
    /// is rejected rather than interpreted.
    pub fn from_shell_string(s: &str) -> Result<Self, BackendError> {
        let trimmed = s.trim();
        if trimmed.is_empty()
            || trimmed
                .chars()
                .any(|c| c.is_whitespace() || SHELL_METACHARS.contains(&c))
        {
            return Err(BackendError::InvalidSpec(format!(
                "shell strings are rejected; pass an argv vector, got: {s:?}"
            )));
        }
        Self::new(vec![trimmed.to_string()])
    }

    /// With extra environment entries.
    pub fn with_env(mut self, env: BTreeMap<String, String>) -> Self {
        self.env = env;
        self
    }

    /// With a working directory.
    pub fn with_cwd(mut self, cwd: PathBuf) -> Self {
        self.cwd = Some(cwd);
        self
    }

    fn validate(argv: &[String]) -> Result<(), BackendError> {
        let Some(program) = argv.first() else {
            return Err(BackendError::InvalidSpec("empty argv".to_string()));
        };
        if program.is_empty()
            || program
                .chars()
                .any(|c| c.is_whitespace() || c.is_control() || SHELL_METACHARS.contains(&c))
        {
            return Err(BackendError::InvalidSpec(format!(
                "argv[0] must be a plain program path/name, got: {program:?}"
            )));
        }
        let base = program.rsplit('/').next().unwrap_or(program);
        if matches!(base, "sh" | "bash" | "zsh" | "fish" | "dash") && argv.iter().any(|a| a == "-c")
        {
            return Err(BackendError::InvalidSpec(
                "shell invocation (sh -c) is rejected; pass the server argv directly".to_string(),
            ));
        }
        if argv.iter().any(|a| a.contains('\0')) {
            return Err(BackendError::InvalidSpec(
                "argv entries must not contain NUL".to_string(),
            ));
        }
        Ok(())
    }
}

/// Events produced by the backend reader task.
#[derive(Debug, Clone)]
pub enum BackendEvent {
    /// `textDocument/publishDiagnostics` from the backend.
    Diagnostics(PublishDiagnosticsParams),
    /// Any other backend notification, forwarded verbatim.
    Notification {
        /// Method name.
        method: String,
        /// Params payload.
        params: Value,
    },
}

type PendingMap = Arc<Mutex<HashMap<i64, oneshot::Sender<Result<Value, BackendError>>>>>;

/// Handle to one live backend session (process pipes or test duplex).
#[derive(Clone)]
pub struct SessionHandle {
    writer: Arc<AsyncMutex<Pin<Box<dyn AsyncWrite + Send>>>>,
    pending: PendingMap,
    next_id: Arc<AtomicI64>,
    dead: Arc<AtomicBool>,
    reader_task: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl SessionHandle {
    /// Whether the reader has hit EOF / a broken pipe.
    pub fn is_dead(&self) -> bool {
        self.dead.load(Ordering::SeqCst)
    }

    async fn write_value(&self, value: &Value) -> Result<(), BackendError> {
        let body = serde_json::to_vec(value)
            .map_err(|e| BackendError::Exited(format!("serialize: {e}")))?;
        let mut writer = self.writer.lock().await;
        match write_frame(&mut *writer, &body).await {
            Ok(()) => Ok(()),
            Err(e) => {
                self.dead.store(true, Ordering::SeqCst);
                Err(BackendError::Exited(format!(
                    "broken pipe writing to backend: {e}"
                )))
            }
        }
    }

    /// Send a request and await its response (bounded by `timeout`).
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, BackendError> {
        if self.is_dead() {
            return Err(BackendError::Exited("backend session is dead".to_string()));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .expect("pending lock poisoned")
            .insert(id, tx);
        if let Err(e) = self
            .write_value(&rpc::make_request(id, method, params))
            .await
        {
            self.pending
                .lock()
                .expect("pending lock poisoned")
                .remove(&id);
            return Err(e);
        }
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(BackendError::Exited(
                "backend dropped the pending request".to_string(),
            )),
            Err(_) => {
                self.pending
                    .lock()
                    .expect("pending lock poisoned")
                    .remove(&id);
                let _ = self
                    .write_value(&rpc::make_notification(
                        "$/cancelRequest",
                        json!({"id": id}),
                    ))
                    .await;
                Err(BackendError::Timeout(format!(
                    "{method} (id {id}) exceeded {timeout:?}"
                )))
            }
        }
    }

    /// Send a notification. Broken pipes mark the session dead and
    /// return [`BackendError::Exited`] (tolerated by callers).
    pub async fn notify(&self, method: &str, params: Value) -> Result<(), BackendError> {
        if self.is_dead() {
            return Err(BackendError::Exited("backend session is dead".to_string()));
        }
        self.write_value(&rpc::make_notification(method, params))
            .await
    }
}

/// Connect a session over arbitrary streams and spawn its reader task.
/// Used for subprocess pipes and for duplex-stream test doubles.
pub fn connect_session<R, W>(
    reader: R,
    writer: W,
    events: tokio::sync::mpsc::Sender<BackendEvent>,
    workspace_folders: Vec<Value>,
    init_options: Value,
) -> SessionHandle
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let handle = SessionHandle {
        writer: Arc::new(AsyncMutex::new(
            Box::pin(writer) as Pin<Box<dyn AsyncWrite + Send>>
        )),
        pending: Arc::new(Mutex::new(HashMap::new())),
        next_id: Arc::new(AtomicI64::new(1)),
        dead: Arc::new(AtomicBool::new(false)),
        reader_task: Arc::new(Mutex::new(None)),
    };
    let task = tokio::spawn(reader_loop(
        reader,
        handle.writer.clone(),
        handle.pending.clone(),
        handle.dead.clone(),
        events,
        workspace_folders,
        init_options,
    ));
    *handle.reader_task.lock().expect("reader slot poisoned") = Some(task);
    handle
}

async fn reader_loop<R>(
    reader: R,
    writer: Arc<AsyncMutex<Pin<Box<dyn AsyncWrite + Send>>>>,
    pending: PendingMap,
    dead: Arc<AtomicBool>,
    events: tokio::sync::mpsc::Sender<BackendEvent>,
    workspace_folders: Vec<Value>,
    init_options: Value,
) where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let mut frames = FrameReader::new(reader);
    loop {
        let frame = match frames.read_frame().await {
            Ok(f) => f,
            Err(_) => break,
        };
        match frame {
            Frame::Eof => break,
            Frame::Malformed(_) => continue,
            Frame::Body(body) => {
                let Ok(value) = serde_json::from_slice::<Value>(&body) else {
                    continue;
                };
                match classify_backend_message(&value, &pending) {
                    BackendInbound::Handled => {}
                    BackendInbound::Diagnostics(params) => {
                        let _ = events.send(BackendEvent::Diagnostics(params)).await;
                    }
                    BackendInbound::Notification { method, params } => {
                        let _ = events
                            .send(BackendEvent::Notification { method, params })
                            .await;
                    }
                    BackendInbound::ServerRequest { id, method, params } => {
                        let reply = server_request_reply(
                            &method,
                            &params,
                            &workspace_folders,
                            &init_options,
                        );
                        let body = match reply {
                            Ok(result) => serde_json::to_vec(&rpc::RpcResponse::ok(id, result)),
                            Err(e) => serde_json::to_vec(&rpc::RpcResponse::err(id, e)),
                        };
                        let Ok(body) = body else { continue };
                        let mut w = writer.lock().await;
                        if write_frame(&mut *w, &body).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }
    dead.store(true, Ordering::SeqCst);
    let mut map = pending.lock().expect("pending lock poisoned");
    for (_, tx) in map.drain() {
        let _ = tx.send(Err(BackendError::Exited(
            "backend stream ended".to_string(),
        )));
    }
}

enum BackendInbound {
    Handled,
    Diagnostics(PublishDiagnosticsParams),
    Notification {
        method: String,
        params: Value,
    },
    ServerRequest {
        id: Value,
        method: String,
        params: Value,
    },
}

fn classify_backend_message(msg: &Value, pending: &PendingMap) -> BackendInbound {
    match rpc::classify(msg) {
        Message::Response { id, response } => {
            if let Some(key) = id.as_i64() {
                let tx = pending.lock().expect("pending lock poisoned").remove(&key);
                if let Some(tx) = tx {
                    let result = match response.error {
                        Some(e) => Err(BackendError::from(e)),
                        None => Ok(response.result.unwrap_or(Value::Null)),
                    };
                    let _ = tx.send(result);
                }
            }
            BackendInbound::Handled
        }
        Message::Notification { method, params } => {
            if method == "textDocument/publishDiagnostics" {
                match serde_json::from_value(params.clone()) {
                    Ok(p) => BackendInbound::Diagnostics(p),
                    Err(_) => BackendInbound::Handled,
                }
            } else {
                BackendInbound::Notification { method, params }
            }
        }
        Message::Request { id, method, params } => {
            BackendInbound::ServerRequest { id, method, params }
        }
        Message::Invalid(_) => BackendInbound::Handled,
    }
}

/// Replies to server→client requests from the backend, Python
/// `client.py` parity: `workspace/configuration` walks init options,
/// `workspace/workspaceFolders` returns the tracked folders, simple
/// registration calls answer null, everything else is method-not-found.
fn server_request_reply(
    method: &str,
    params: &Value,
    workspace_folders: &[Value],
    init_options: &Value,
) -> Result<Value, RpcError> {
    match method {
        "workspace/workspaceFolders" => Ok(Value::Array(workspace_folders.to_vec())),
        "workspace/configuration" => {
            let items = params
                .get("items")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut out = Vec::with_capacity(items.len());
            for item in &items {
                let section = item.get("section").and_then(Value::as_str).unwrap_or("");
                out.push(config_section(section, init_options));
            }
            Ok(Value::Array(out))
        }
        "client/registerCapability"
        | "client/unregisterCapability"
        | "window/workDoneProgress/create" => Ok(Value::Null),
        _ => Err(RpcError::new(
            rpc::METHOD_NOT_FOUND,
            format!("unsupported server request: {method}"),
        )),
    }
}

fn config_section(section: &str, init_options: &Value) -> Value {
    if section.is_empty() {
        return init_options.clone();
    }
    let mut cur = init_options;
    for part in section.split('.') {
        match cur.get(part) {
            Some(v) => cur = v,
            None => return Value::Null,
        }
    }
    cur.clone()
}

struct ManagerState {
    handle: Option<SessionHandle>,
    child: Option<Child>,
    spawn_count: u64,
    consecutive_failures: u32,
    open_docs: Vec<TextDocumentItem>,
    init_params: Value,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    shutting_down: bool,
}

/// Owns the (single) spawned language-server process for one root,
/// with restart-on-crash and open-document replay.
pub struct BackendManager {
    spec: Option<CommandSpec>,
    root_uri: String,
    policy: RestartPolicy,
    init_timeout: Duration,
    events_tx: tokio::sync::mpsc::Sender<BackendEvent>,
    state: AsyncMutex<ManagerState>,
    spawn_lock: AsyncMutex<()>,
}

impl BackendManager {
    /// Create a manager. Returns the manager and the receiver for
    /// backend events (diagnostics and other notifications).
    pub fn new(
        spec: Option<CommandSpec>,
        root_uri: String,
        init_params: Value,
        policy: RestartPolicy,
        init_timeout: Duration,
    ) -> (Self, tokio::sync::mpsc::Receiver<BackendEvent>) {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        (
            Self {
                spec,
                root_uri,
                policy,
                init_timeout,
                events_tx: tx,
                state: AsyncMutex::new(ManagerState {
                    handle: None,
                    child: None,
                    spawn_count: 0,
                    consecutive_failures: 0,
                    open_docs: Vec::new(),
                    init_params,
                    stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
                    shutting_down: false,
                }),
                spawn_lock: AsyncMutex::new(()),
            },
            rx,
        )
    }

    /// Whether a backend command is configured at all.
    pub fn is_configured(&self) -> bool {
        self.spec.is_some()
    }

    /// Number of child processes spawned so far.
    pub async fn spawn_count(&self) -> u64 {
        self.state.lock().await.spawn_count
    }

    /// Whether a live session exists right now.
    pub async fn is_running(&self) -> bool {
        let state = self.state.lock().await;
        matches!(&state.handle, Some(h) if !h.is_dead())
    }

    /// Replace the `initialize` params used for the next spawn
    /// (front client params are captured here at `initialize` time).
    pub async fn set_init_params(&self, params: Value) {
        self.state.lock().await.init_params = params;
    }

    /// Snapshot of open documents replayed after every respawn.
    pub async fn set_open_docs(&self, docs: Vec<TextDocumentItem>) {
        self.state.lock().await.open_docs = docs;
    }

    /// Bounded stderr tail (last 30 lines) for failure reporting.
    pub async fn stderr_tail(&self) -> Vec<String> {
        self.state
            .lock()
            .await
            .stderr_tail
            .lock()
            .expect("stderr tail poisoned")
            .iter()
            .cloned()
            .collect()
    }

    async fn live_handle(&self) -> Option<SessionHandle> {
        let state = self.state.lock().await;
        match &state.handle {
            Some(h) if !h.is_dead() => Some(h.clone()),
            _ => None,
        }
    }

    async fn reap_dead_child(&self) {
        let mut state = self.state.lock().await;
        let dead = matches!(&state.handle, Some(h) if h.is_dead());
        if dead {
            state.handle = None;
        }
        if let Some(mut child) = state.child.take() {
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill().await;
            }
            let _ = child.wait().await;
        }
    }

    /// Ensure a backend session is live, respawning after a crash
    /// (bounded retries, backoff, open-doc replay). Single-flight:
    /// concurrent callers share one spawn sequence.
    pub async fn ensure_running(&self) -> Result<(), BackendError> {
        if self.spec.is_none() {
            return Err(BackendError::NotRunning);
        }
        if let Some(_h) = self.live_handle().await {
            return Ok(());
        }
        let _guard = self.spawn_lock.lock().await;
        if let Some(_h) = self.live_handle().await {
            return Ok(());
        }
        {
            let state = self.state.lock().await;
            if state.shutting_down {
                return Err(BackendError::NotRunning);
            }
        }
        self.reap_dead_child().await;
        let mut last_err: Option<BackendError> = None;
        for attempt in 0..=self.policy.max_retries {
            match self.spawn_and_initialize().await {
                Ok(()) => {
                    let mut state = self.state.lock().await;
                    state.consecutive_failures = 0;
                    return Ok(());
                }
                Err(e) => {
                    last_err = Some(e);
                    let failures = {
                        let mut state = self.state.lock().await;
                        state.consecutive_failures += 1;
                        state.consecutive_failures
                    };
                    if failures > self.policy.max_retries {
                        break;
                    }
                    if attempt < self.policy.max_retries {
                        tokio::time::sleep(self.policy.backoff * (attempt + 1)).await;
                    }
                    self.reap_dead_child().await;
                }
            }
        }
        Err(last_err.unwrap_or(BackendError::NotRunning))
    }

    async fn replay_open_docs(
        &self,
        handle: &SessionHandle,
    ) -> Result<Vec<TextDocumentItem>, BackendError> {
        let docs = {
            let state = self.state.lock().await;
            state.open_docs.clone()
        };
        for doc in &docs {
            handle
                .notify("textDocument/didOpen", json!({"textDocument": doc}))
                .await?;
        }
        Ok(docs)
    }

    async fn spawn_and_initialize(&self) -> Result<(), BackendError> {
        let spec = self.spec.clone().ok_or(BackendError::NotRunning)?;
        let init_params = {
            let state = self.state.lock().await;
            state.init_params.clone()
        };
        let mut cmd = Command::new(&spec.argv[0]);
        cmd.args(&spec.argv[1..])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        if let Some(cwd) = &spec.cwd {
            cmd.current_dir(cwd);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| BackendError::Spawn(format!("{}: {e}", spec.argv[0])))?;
        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = child.stdout.take().expect("stdout piped");
        let stderr = child.stderr.take().expect("stderr piped");
        let tail = Arc::new(Mutex::new(VecDeque::<String>::new()));
        {
            let tail = tail.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut q = tail.lock().expect("stderr tail poisoned");
                    q.push_back(line);
                    while q.len() > 30 {
                        q.pop_front();
                    }
                }
            });
        }
        {
            let mut state = self.state.lock().await;
            state.spawn_count += 1;
            state.stderr_tail = tail;
        }
        let folder = json!({"uri": self.root_uri, "name": "hermes-workspace"});
        let init_options = init_params
            .get("initializationOptions")
            .cloned()
            .unwrap_or(Value::Null);
        let handle = connect_session(
            stdout,
            stdin,
            self.events_tx.clone(),
            vec![folder],
            init_options,
        );
        // Keep the child reachable for kill/wait even if init fails.
        {
            let mut state = self.state.lock().await;
            state.child = Some(child);
        }
        handle
            .request("initialize", init_params, self.init_timeout)
            .await?;
        handle.notify("initialized", json!({})).await?;
        {
            let mut state = self.state.lock().await;
            state.handle = Some(handle.clone());
        }
        // Replay open documents so the new process starts in sync.
        // Snapshot after the handle is visible: a didOpen racing the
        // spawn either lands in this snapshot (replayed here) or its
        // forward-notify succeeds directly. A second diff pass covers
        // documents changed while the first replay was in flight.
        let replayed = self.replay_open_docs(&handle).await?;
        let current = {
            let state = self.state.lock().await;
            state.open_docs.clone()
        };
        for doc in &current {
            if !replayed.contains(doc) {
                handle
                    .notify("textDocument/didOpen", json!({"textDocument": doc}))
                    .await?;
            }
        }
        Ok(())
    }

    /// Forward a request to the backend, restarting once (within the
    /// bounded policy) if the session dies mid-exchange.
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, BackendError> {
        let mut last_err: Option<BackendError> = None;
        for attempt in 0..=self.policy.max_retries {
            self.ensure_running().await?;
            let Some(handle) = self.live_handle().await else {
                return Err(BackendError::NotRunning);
            };
            match handle.request(method, params.clone(), timeout).await {
                Ok(v) => return Ok(v),
                Err(e @ BackendError::Exited(_)) => {
                    last_err = Some(e);
                    if attempt < self.policy.max_retries {
                        tokio::time::sleep(self.policy.backoff * (attempt + 1)).await;
                        continue;
                    }
                    return Err(last_err.expect("set above"));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or(BackendError::NotRunning))
    }

    /// Forward a notification if a session is live. Returns
    /// [`BackendError::NotRunning`] when no session is live (callers
    /// trigger a background spawn; the manager replays open docs).
    pub async fn notify(&self, method: &str, params: Value) -> Result<(), BackendError> {
        let Some(handle) = self.live_handle().await else {
            return Err(BackendError::NotRunning);
        };
        handle.notify(method, params).await
    }

    /// Graceful backend shutdown: `shutdown` request (2 s), `exit`
    /// notification, 1 s grace, then kill. Idempotent.
    pub async fn shutdown(&self) {
        let handle = {
            let mut state = self.state.lock().await;
            state.shutting_down = true;
            state.handle.take()
        };
        if let Some(handle) = handle
            && !handle.is_dead()
        {
            let _ = handle
                .request("shutdown", Value::Null, Duration::from_secs(2))
                .await;
            let _ = handle.notify("exit", Value::Null).await;
        }
        let child = {
            let mut state = self.state.lock().await;
            state.child.take()
        };
        if let Some(mut child) = child {
            match tokio::time::timeout(Duration::from_secs(1), child.wait()).await {
                Ok(_) => {}
                Err(_) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                }
            }
        }
    }
}

/// Default request timeout for document-scoped queries (Python
/// `wait_timeout` document default is 5 s at the manager layer).
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Default debounce re-exported for server defaults.
pub const DEFAULT_FRONT_DEBOUNCE: Duration = DEFAULT_DEBOUNCE;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argv_validation_rejects_shell_shapes() {
        assert!(CommandSpec::new(vec![]).is_err());
        assert!(CommandSpec::new(vec!["".to_string()]).is_err());
        assert!(CommandSpec::new(vec!["foo bar".to_string()]).is_err());
        assert!(CommandSpec::new(vec!["foo;rm".to_string()]).is_err());
        assert!(CommandSpec::new(vec!["a|b".to_string()]).is_err());
        assert!(
            CommandSpec::new(vec!["sh".to_string(), "-c".to_string(), "ls".to_string()]).is_err()
        );
        assert!(
            CommandSpec::new(vec![
                "/usr/bin/bash".to_string(),
                "-c".to_string(),
                "ls".to_string()
            ])
            .is_err()
        );
        assert!(CommandSpec::new(vec!["rust-analyzer".to_string()]).is_ok());
        assert!(
            CommandSpec::new(vec!["/opt/lsp/server".to_string(), "--stdio".to_string()]).is_ok()
        );
        assert!(
            CommandSpec::new(vec!["server".to_string(), "arg with spaces".to_string()]).is_ok()
        );
    }

    #[test]
    fn shell_string_always_rejected_unless_single_token() {
        assert!(CommandSpec::from_shell_string("rust-analyzer").is_ok());
        assert!(CommandSpec::from_shell_string("rust-analyzer --stdio").is_err());
        assert!(CommandSpec::from_shell_string("ls; rm -rf /").is_err());
        assert!(CommandSpec::from_shell_string("echo $(id)").is_err());
        assert!(CommandSpec::from_shell_string("").is_err());
        assert!(CommandSpec::from_shell_string("  ").is_err());
    }

    #[tokio::test]
    async fn duplex_session_request_response_and_diagnostics() {
        let (client_io, server_io) = tokio::io::duplex(8192);
        let (server_read, server_write) = tokio::io::split(server_io);
        let (events_tx, mut events_rx) = tokio::sync::mpsc::channel(16);
        let (client_read, client_write) = tokio::io::split(client_io);
        let handle = connect_session(
            client_read,
            client_write,
            events_tx,
            vec![json!({"uri": "file:///ws", "name": "ws"})],
            Value::Null,
        );

        // Scripted fake server on the other end of the duplex.
        let fake = tokio::spawn(async move {
            let mut reader = FrameReader::new(server_read);
            let mut writer = server_write;
            while let Ok(Frame::Body(body)) = reader.read_frame().await {
                let v: Value = serde_json::from_slice(&body).unwrap();
                match rpc::classify(&v) {
                    Message::Request { id, method, .. } => {
                        let result = if method == "initialize" {
                            json!({"capabilities": {}})
                        } else {
                            json!({"contents": {"kind": "markdown", "value": "hi"}})
                        };
                        let resp = serde_json::to_vec(&rpc::RpcResponse::ok(id, result)).unwrap();
                        write_frame(&mut writer, &resp).await.unwrap();
                        if method == "initialize" {
                            // Also act as a server->client requester.
                            let req =
                                rpc::make_request(99, "workspace/workspaceFolders", Value::Null);
                            let b = serde_json::to_vec(&req).unwrap();
                            write_frame(&mut writer, &b).await.unwrap();
                        }
                    }
                    Message::Notification { method, params }
                        if method == "textDocument/didOpen" =>
                    {
                        let uri = params["textDocument"]["uri"].as_str().unwrap().to_string();
                        let note = rpc::make_notification(
                            "textDocument/publishDiagnostics",
                            json!({"uri": uri, "version": 0, "diagnostics": [
                                {"severity": 1, "message": "boom",
                                 "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}}
                            ]}),
                        );
                        let b = serde_json::to_vec(&note).unwrap();
                        write_frame(&mut writer, &b).await.unwrap();
                    }
                    _ => {}
                }
            }
        });

        let init = handle
            .request("initialize", json!({}), Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(init["capabilities"], json!({}));
        // The fake's workspaceFolders request is answered by the reader.
        let hover = handle
            .request("textDocument/hover", json!({}), Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(hover["contents"]["value"], "hi");

        handle
            .notify(
                "textDocument/didOpen",
                json!({"textDocument": {"uri": "file:///a.rs", "languageId": "rust", "version": 0, "text": "fn x() {}"}}),
            )
            .await
            .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(2), events_rx.recv())
            .await
            .unwrap()
            .unwrap();
        match event {
            BackendEvent::Diagnostics(p) => {
                assert_eq!(p.uri, "file:///a.rs");
                assert_eq!(p.version, Some(0));
                assert_eq!(p.diagnostics.len(), 1);
            }
            other => panic!("expected diagnostics event, got {other:?}"),
        }
        drop(handle);
        fake.abort();
    }

    #[tokio::test]
    async fn unconfigured_manager_never_spawns() {
        let (manager, _rx) = BackendManager::new(
            None,
            "file:///ws".to_string(),
            json!({}),
            RestartPolicy::default(),
            Duration::from_secs(1),
        );
        assert!(!manager.is_configured());
        assert!(manager.ensure_running().await.is_err());
        assert_eq!(manager.spawn_count().await, 0);
        assert!(
            manager
                .request("textDocument/hover", json!({}), Duration::from_secs(1))
                .await
                .is_err()
        );
        manager.shutdown().await;
    }
}
