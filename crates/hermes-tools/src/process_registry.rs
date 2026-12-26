//! Background-process registry for `terminal(background=true)`
//! processes, ported from the shape of Python
//! `terminal_backends/process_registry.py` (subset).
//!
//! The registry owns real `tokio::process::Child` handles spawned
//! by the `terminal` tool: child stdin/stdout/stderr are piped,
//! reader tasks append output to a rolling tail buffer (capped at
//! [`MAX_OUTPUT_CHARS`]), and `poll`/`wait`/`kill` reap through
//! `try_wait`/`wait` on the child itself — a session is never
//! reported `running` from cached state alone, because every
//! status read first reaps the child.
//!
//! Session ids are `proc_<hex>`; lookups accept the full id or
//! any unique prefix of it (upstream: "any unique prefix works"),
//! including a prefix of the part after `proc_`. Zero or
//! ambiguous matches resolve to the upstream `not_found` shape.
//!
//! Explicitly out of scope (honest absences, not silent drops):
//! `handoff`, completion notifications (`notify_on_complete`),
//! crash-recovery checkpoints, and PTY input. The
//! `process_manage` schema therefore omits `handoff` and
//! `acknowledge`; sending them draws the registry's
//! unknown-argument warning instead of being accepted silently.
//!
//! Lifecycle honesty (H3/M8): default registries are per-turn, so
//! dropping one best-effort SIGKILLs every still-live direct
//! child (non-blocking `start_kill`) — background processes do
//! NOT survive the turn that started them, and their session
//! ids were unusable after turn end anyway. Desktop hosts may
//! instead inject a session-owned registry (with an optional
//! live output sink and open-view set) so tracked processes
//! outlive individual prompts until the host expires. `kill` reports
//! `killed` + a real `exit_code` only when the exit is actually
//! observed within a bounded wait; a delivered-but-unobserved
//! signal reports `kill_sent_unobserved`, and a failed signal
//! reports `kill_failed`. Finished sessions are retained up
//! to [`MAX_FINISHED_SESSIONS`]; running sessions are never
//! evicted. Descendants of a killed shell can still outlive
//! it (no process-group supervision in this build).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::terminal::{exit_code_of, strip_ansi};

/// Canonical (Python) tool name.
pub const PROCESS_MANAGE_NAME: &str = "process_manage";
/// Rolling output-buffer cap in chars (upstream `MAX_OUTPUT_CHARS`).
pub const MAX_OUTPUT_CHARS: usize = 200_000;
/// Default `wait` timeout in seconds when the call omits `timeout`
/// (upstream clamps to `TERMINAL_TIMEOUT`, whose default is 180s).
pub const DEFAULT_WAIT_TIMEOUT_SECS: i64 = 180;
/// Poll cadence while `wait` blocks on a live child.
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(25);
/// How long `wait`/`kill` let reader tasks drain the final output
/// after the child exits before returning the snapshot.
const READER_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// Cap on retained finished sessions (M8): once more finished
/// entries accumulate, the oldest finished are evicted at the
/// next `start`. Running sessions are never evicted.
pub const MAX_FINISHED_SESSIONS: usize = 32;

/// One tracked background process.
pub struct ProcessSession {
    /// `proc_<hex>` session id.
    pub id: String,
    /// Shell command text as started.
    pub command: String,
    /// Working directory the process started in.
    pub cwd: PathBuf,
    /// OS pid of the shell child, when spawned.
    pub pid: Option<u32>,
    started_at: Instant,
    child: Mutex<Option<tokio::process::Child>>,
    stdin: tokio::sync::Mutex<Option<tokio::process::ChildStdin>>,
    /// Rolling output tail (last [`MAX_OUTPUT_CHARS`] chars).
    output: Arc<Mutex<String>>,
    /// Reader task handles, joined once the child has exited.
    readers: Mutex<Vec<tokio::task::JoinHandle<()>>>,
    /// Cached exit code once reaped; `None` until `try_wait` sees
    /// the exit. Every status read refreshes it from the child.
    exit_code: Mutex<Option<i64>>,
}

/// Session-level live output sink invoked as `(process_id, chunk) -> bool`
/// after each chunk is appended to the rolling tail buffer and its lock is
/// released. Returning `false` means the owning viewer disconnected or its
/// bounded queue is full; streaming stops for that sink without stalling
/// pipe drains.
pub type OutputSink = Arc<dyn Fn(&str, &str) -> bool + Send + Sync>;

struct SinkSlot {
    id: u64,
    sink: OutputSink,
}

#[derive(Default)]
struct OutputSinkState {
    next_id: u64,
    slot: Option<SinkSlot>,
}

/// Append `chunk` to the rolling tail, dropping from the front
/// once the cap is exceeded.
fn append_output(buffer: &Arc<Mutex<String>>, chunk: &str) {
    let mut out = buffer.lock().unwrap_or_else(|p| p.into_inner());
    out.push_str(chunk);
    if out.chars().count() > MAX_OUTPUT_CHARS {
        let excess = out.chars().count() - MAX_OUTPUT_CHARS;
        let cut = out.char_indices().nth(excess).map_or(0, |(i, _)| i);
        out.drain(..cut);
    }
}

/// Return `text` bounded to its trailing `max_chars` Unicode scalar values
/// without allocating.
fn tail_slice(text: &str, max_chars: usize) -> &str {
    if text.len() <= max_chars {
        return text;
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text;
    }
    let excess = count - max_chars;
    let cut = text.char_indices().nth(excess).map_or(0, |(i, _)| i);
    &text[cut..]
}

/// Forward `chunk` to the session output sink when `process_id` has an open
/// view. Called only after the rolling tail buffer lock is released; no lock
/// is held while invoking the sink. A `false` return detaches that exact sink
/// slot so disconnected or slow viewers stop receiving chunks without
/// stalling pipe drains or clearing a newer sink installed concurrently.
fn emit_output(
    output_sink: &Arc<Mutex<OutputSinkState>>,
    open_views: &Arc<Mutex<HashSet<String>>>,
    process_id: &str,
    chunk: &str,
) {
    if chunk.is_empty() {
        return;
    }
    let (slot_id, sink) = {
        let guard = output_sink.lock().unwrap_or_else(|p| p.into_inner());
        let Some(slot) = guard.slot.as_ref() else {
            return;
        };
        (slot.id, Arc::clone(&slot.sink))
    };
    let is_open = open_views
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(process_id);
    if !is_open {
        return;
    }
    let bounded = tail_slice(chunk, MAX_OUTPUT_CHARS);
    if !sink(process_id, bounded) {
        let mut guard = output_sink.lock().unwrap_or_else(|p| p.into_inner());
        if guard
            .slot
            .as_ref()
            .is_some_and(|current| current.id == slot_id)
        {
            guard.slot = None;
        }
    }
}

/// Spawn one reader task draining `reader` into the shared tail and, once the
/// tail lock is released, forwarding chunks to the session output sink for
/// open views.
fn spawn_reader<R>(
    reader: R,
    process_id: String,
    output: Arc<Mutex<String>>,
    output_sink: Arc<Mutex<OutputSinkState>>,
    open_views: Arc<Mutex<HashSet<String>>>,
) -> tokio::task::JoinHandle<()>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut reader = Box::pin(reader);
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&buf[..n]);
                    append_output(&output, &text);
                    emit_output(&output_sink, &open_views, &process_id, &text);
                }
            }
        }
    })
}

/// Owns every background process started through this registry.
/// One instance is shared by the `terminal` and `process_manage`
/// handlers of a registry, so ids issued by `terminal` resolve in
/// `process_manage`.
#[derive(Default)]
pub struct ProcessRegistry {
    sessions: Mutex<HashMap<String, Arc<ProcessSession>>>,
    counter: AtomicU64,
    output_sink: Arc<Mutex<OutputSinkState>>,
    open_views: Arc<Mutex<HashSet<String>>>,
}

impl Drop for ProcessRegistry {
    /// Best-effort termination of still-live direct children
    /// (H3): the registry is created per turn and children are
    /// spawned with `kill_on_drop(false)`, so without this a
    /// turn ending (or losing its lease) would orphan the
    /// process with an unusable session id. Non-blocking
    /// `start_kill` only — no waiting, no reaping here; the
    /// exit is simply no longer ours to observe. Grandchildren
    /// can still survive (no process-group supervision).
    fn drop(&mut self) {
        let sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for session in sessions.values() {
            if ProcessRegistry::refresh_exit(session).is_some() {
                continue;
            }
            let mut guard = session.child.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(child) = guard.as_mut() {
                let _ = child.start_kill();
            }
        }
    }
}

/// Allocate an id not already present in `sessions` (M8: an
/// id collision must never overwrite a live entry). `next`
/// supplies candidates; collisions retry.
fn allocate_unique_id(
    sessions: &HashMap<String, Arc<ProcessSession>>,
    mut next: impl FnMut() -> String,
) -> String {
    loop {
        let candidate = next();
        if !sessions.contains_key(&candidate) {
            return candidate;
        }
    }
}

/// Evict oldest finished sessions beyond [`MAX_FINISHED_SESSIONS`]
/// (M8 retention bound). Caller holds the sessions lock.
/// Running sessions are never evicted; "finished" means the
/// exit was actually observed (`refresh_exit` reaps first).
fn evict_finished_locked(sessions: &mut HashMap<String, Arc<ProcessSession>>) -> Vec<String> {
    let mut finished: Vec<(Instant, String)> = sessions
        .values()
        .filter(|s| ProcessRegistry::refresh_exit(s).is_some())
        .map(|s| (s.started_at, s.id.clone()))
        .collect();
    if finished.len() <= MAX_FINISHED_SESSIONS {
        return Vec::new();
    }
    finished.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let excess = finished.len() - MAX_FINISHED_SESSIONS;
    let mut evicted = Vec::with_capacity(excess);
    for (_, id) in finished.into_iter().take(excess) {
        sessions.remove(&id);
        evicted.push(id);
    }
    evicted
}

impl ProcessRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach or replace the session-level live output sink for tracked
    /// processes. Passing `None` detaches the current sink without affecting
    /// running processes, pipes, or log polling.
    pub fn set_output_sink(&self, sink: Option<OutputSink>) {
        let mut guard = self.output_sink.lock().unwrap_or_else(|p| p.into_inner());
        match sink {
            Some(sink) => {
                guard.next_id = guard.next_id.wrapping_add(1);
                let id = guard.next_id;
                guard.slot = Some(SinkSlot { id, sink });
            }
            None => {
                guard.slot = None;
            }
        }
    }

    /// Detach the live output sink (for example, on viewer disconnect).
    /// Tracked processes, pipes, and log polling continue unaffected.
    pub fn clear_output_sink(&self) {
        self.set_output_sink(None);
    }

    /// Mark an exact tracked process ID as having an open terminal view.
    /// Returns `false` if this registry does not own `process_id`.
    pub fn open_view(&self, process_id: &str) -> bool {
        let sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        if !sessions.contains_key(process_id) {
            return false;
        }
        self.open_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(process_id.to_owned());
        true
    }

    /// Close the terminal view for exact `process_id`, suppressing future
    /// output-sink chunks while leaving the process, pipes, and log polling
    /// intact. Returns `true` if the view was previously open.
    pub fn close_view(&self, process_id: &str) -> bool {
        self.open_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(process_id)
    }

    /// Whether exact `process_id` currently has an open terminal view in
    /// this registry. Prefix matching is deliberately never used.
    pub fn is_view_open(&self, process_id: &str) -> bool {
        self.open_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(process_id)
    }

    fn next_id(&self) -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let seq = self.counter.fetch_add(1, Ordering::SeqCst);
        let raw =
            nanos ^ (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ ((std::process::id() as u64) << 32);
        format!("proc_{raw:012x}")
    }

    /// Resolve a full id or unique prefix to its session. `None`
    /// covers both unknown and ambiguous prefixes (the caller
    /// answers `not_found`, mirroring upstream).
    fn resolve(&self, query: &str) -> Option<Arc<ProcessSession>> {
        let sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(session) = sessions.get(query) {
            return Some(session.clone());
        }
        let bare = query.strip_prefix("proc_").unwrap_or(query);
        let matches: Vec<Arc<ProcessSession>> = sessions
            .values()
            .filter(|s| {
                s.id.starts_with(query)
                    || s.id
                        .strip_prefix("proc_")
                        .is_some_and(|b| b.starts_with(bare))
            })
            .cloned()
            .collect();
        match matches.len() {
            1 => Some(matches[0].clone()),
            _ => None,
        }
    }

    /// Start `command` under `$SHELL -c` in `cwd` with piped
    /// stdio and register it. Environment is inherited from this
    /// process exactly as the foreground terminal runner does —
    /// no secret values are copied anywhere new.
    pub async fn start(
        &self,
        command: &str,
        cwd: &Path,
        shell_program: &str,
        shell_flag: &str,
    ) -> Result<Arc<ProcessSession>, String> {
        let mut builder = tokio::process::Command::new(shell_program);
        builder
            .arg(shell_flag)
            .arg(command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(false)
            .current_dir(cwd);
        let mut child = builder
            .spawn()
            .map_err(|e| format!("Command execution failed: {e}"))?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let output = Arc::new(Mutex::new(String::new()));
        // Allocate the id and open its view under the sessions lock
        // before spawning readers so a collision can never overwrite
        // an existing entry (M8) and every emitted chunk carries the
        // exact issued process registry ID (never the OS PID). Lock
        // order is always `sessions` -> `open_views`.
        let mut sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let id = allocate_unique_id(&sessions, || self.next_id());
        self.open_views
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id.clone());
        let mut readers = Vec::new();
        if let Some(out) = stdout {
            readers.push(spawn_reader(
                out,
                id.clone(),
                output.clone(),
                self.output_sink.clone(),
                self.open_views.clone(),
            ));
        }
        if let Some(err) = stderr {
            readers.push(spawn_reader(
                err,
                id.clone(),
                output.clone(),
                self.output_sink.clone(),
                self.open_views.clone(),
            ));
        }
        let session = Arc::new(ProcessSession {
            id,
            command: command.to_string(),
            cwd: cwd.to_path_buf(),
            pid,
            started_at: Instant::now(),
            child: Mutex::new(Some(child)),
            stdin: tokio::sync::Mutex::new(stdin),
            output,
            readers: Mutex::new(readers),
            exit_code: Mutex::new(None),
        });
        sessions.insert(session.id.clone(), session.clone());
        let evicted = evict_finished_locked(&mut sessions);
        if !evicted.is_empty() {
            let mut views = self.open_views.lock().unwrap_or_else(|p| p.into_inner());
            for evicted_id in evicted {
                views.remove(&evicted_id);
            }
        }
        drop(sessions);
        Ok(session)
    }

    /// Reap-check the child: refresh the cached exit code from
    /// `try_wait` and return it (`None` while still running).
    fn refresh_exit(session: &ProcessSession) -> Option<i64> {
        if let Some(code) = *session.exit_code.lock().unwrap_or_else(|p| p.into_inner()) {
            return Some(code);
        }
        let mut guard = session.child.lock().unwrap_or_else(|p| p.into_inner());
        let child = guard.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => {
                let code = exit_code_of(&status);
                *session.exit_code.lock().unwrap_or_else(|p| p.into_inner()) = Some(code);
                Some(code)
            }
            Ok(None) => None,
            Err(_) => None,
        }
    }

    /// Join reader tasks once the child has exited, so snapshots
    /// taken after `wait`/`kill` carry the final output.
    async fn drain_readers(session: &ProcessSession) {
        let handles: Vec<_> = session
            .readers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .drain(..)
            .collect();
        for handle in handles {
            let _ = tokio::time::timeout(READER_DRAIN_TIMEOUT, handle).await;
        }
    }

    fn status_head(session: &ProcessSession) -> Value {
        let exited = *session.exit_code.lock().unwrap_or_else(|p| p.into_inner());
        json!({
            "session_id": session.id,
            "status": if exited.is_some() { "exited" } else { "running" },
            "command": session.command,
            "cwd": session.cwd.display().to_string(),
            "pid": session.pid,
        })
    }

    fn output_tail(session: &ProcessSession, max_chars: usize) -> String {
        let out = session.output.lock().unwrap_or_else(|p| p.into_inner());
        let cleaned = strip_ansi(&out);
        let count = cleaned.chars().count();
        if count <= max_chars {
            cleaned
        } else {
            let skip = count - max_chars;
            cleaned.chars().skip(skip).collect()
        }
    }

    fn not_found(query: &str) -> Value {
        json!({"status": "not_found", "error": format!("No process with ID {query}")})
    }

    fn snapshot(session: &ProcessSession, status: &str) -> Value {
        let _ = Self::refresh_exit(session);
        let mut value = Self::status_head(session);
        value["status"] = Value::String(status.to_string());
        if let Some(code) = *session.exit_code.lock().unwrap_or_else(|p| p.into_inner()) {
            value["exit_code"] = json!(code);
        }
        value["output"] = Value::String(Self::output_tail(session, COMPLETION_OUTPUT_CHARS));
        value
    }

    /// `list`: every tracked session with its live status head.
    pub fn list(&self) -> Value {
        let sessions: Vec<Arc<ProcessSession>> = self
            .sessions
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .cloned()
            .collect();
        let mut processes: Vec<Value> = Vec::with_capacity(sessions.len());
        for session in &sessions {
            let _ = Self::refresh_exit(session);
            let mut head = Self::status_head(session);
            head["uptime_seconds"] = json!(session.started_at.elapsed().as_secs());
            processes.push(head);
        }
        processes.sort_by_key(|p| p["session_id"].as_str().unwrap_or("").to_string());
        json!({"processes": processes})
    }

    /// `poll`: status plus a bounded output preview. Reaps first,
    /// so an exited child never reads as running.
    pub fn poll(&self, query: &str) -> Value {
        let Some(session) = self.resolve(query) else {
            return Self::not_found(query);
        };
        let _ = Self::refresh_exit(&session);
        let mut head = Self::status_head(&session);
        head["uptime_seconds"] = json!(session.started_at.elapsed().as_secs());
        head["output_preview"] = Value::String(Self::output_tail(&session, POLL_PREVIEW_CHARS));
        if let Some(code) = *session.exit_code.lock().unwrap_or_else(|p| p.into_inner()) {
            head["exit_code"] = json!(code);
        }
        head
    }

    /// `log`: full output, paged by lines (`offset`/`limit`;
    /// default is the last `DEFAULT_LOG_LINES` lines, upstream).
    pub fn log(&self, query: &str, offset: Option<i64>, limit: i64) -> Value {
        let Some(session) = self.resolve(query) else {
            return Self::not_found(query);
        };
        let _ = Self::refresh_exit(&session);
        let full = Self::output_tail(&session, MAX_OUTPUT_CHARS);
        let lines: Vec<&str> = full.lines().collect();
        let total = lines.len() as i64;
        let limit = limit.max(0);
        let selected: Vec<&str> = match offset {
            None => {
                let start = (total - limit).max(0);
                lines[start as usize..].to_vec()
            }
            Some(raw) => {
                let start = raw.clamp(0, total);
                let end = (start + limit).min(total);
                lines[start as usize..end as usize].to_vec()
            }
        };
        let mut head = Self::status_head(&session);
        head["output"] = Value::String(selected.join("\n"));
        head["total_lines"] = json!(total);
        head["showing"] = json!(format!("{} lines", selected.len()));
        if let Some(code) = *session.exit_code.lock().unwrap_or_else(|p| p.into_inner()) {
            head["exit_code"] = json!(code);
        }
        head
    }

    /// `wait`: block until exit or `timeout` seconds elapse.
    /// Timeout is not an error (upstream): it reports
    /// `status: "timeout"` with `process_running: true`.
    pub async fn wait(&self, query: &str, timeout_secs: Option<i64>) -> Value {
        if let Some(t) = timeout_secs
            && t <= 0
        {
            return json!({"status": "error", "error": format!("timeout must be positive (got {t})")});
        }
        let Some(session) = self.resolve(query) else {
            return Self::not_found(query);
        };
        let effective = timeout_secs.unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS);
        let deadline = Instant::now() + Duration::from_secs(effective as u64);
        loop {
            if Self::refresh_exit(&session).is_some() {
                Self::drain_readers(&session).await;
                return Self::snapshot(&session, "exited");
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(WAIT_POLL_INTERVAL).await;
        }
        let mut value = Self::status_head(&session);
        value["status"] = json!("timeout");
        value["process_running"] = json!(true);
        value["output"] = Value::String(Self::output_tail(&session, POLL_PREVIEW_CHARS));
        value["timeout_note"] = json!(format!(
            "Wait window of {effective}s elapsed — the process is still running. This is not an error."
        ));
        value
    }

    /// `kill`: SIGKILL the child and reap it, returning the
    /// output snapshot. Honest states only (M8): an
    /// already-exited session reports `already_exited` with
    /// its real exit code; a failed signal reports
    /// `kill_failed` with the error; a delivered signal whose
    /// exit is not observed within the bounded wait reports
    /// `kill_sent_unobserved` (the process may still be
    /// running). `killed` + `exit_code` appear only when the
    /// exit was actually observed.
    pub async fn kill(&self, query: &str) -> Value {
        let Some(session) = self.resolve(query) else {
            return Self::not_found(query);
        };
        if Self::refresh_exit(&session).is_some() {
            Self::drain_readers(&session).await;
            return Self::snapshot(&session, "already_exited");
        }
        // `start_kill` is synchronous (SIGKILL on Unix), so the
        // child lock is never held across an await point.
        let signal_result = {
            let mut guard = session.child.lock().unwrap_or_else(|p| p.into_inner());
            guard.as_mut().map(|child| child.start_kill())
        };
        match signal_result {
            Some(Ok(())) => {}
            Some(Err(error)) => {
                let mut value = Self::snapshot(&session, "kill_failed");
                value["error"] = json!(format!("failed to kill process {}: {error}", session.id));
                return value;
            }
            None => {
                let mut value = Self::snapshot(&session, "kill_failed");
                value["error"] = json!(format!(
                    "process {} has no live child handle to kill",
                    session.id
                ));
                return value;
            }
        }
        // Bounded wait for the observed exit — never report a
        // guessed code or an unobserved kill as done.
        let deadline = Instant::now() + READER_DRAIN_TIMEOUT;
        while Instant::now() < deadline && Self::refresh_exit(&session).is_none() {
            tokio::time::sleep(WAIT_POLL_INTERVAL).await;
        }
        Self::drain_readers(&session).await;
        if Self::refresh_exit(&session).is_some() {
            Self::snapshot(&session, "killed")
        } else {
            let mut value = Self::snapshot(&session, "kill_sent_unobserved");
            value["error"] = json!(format!(
                "kill signal sent to process {} but no exit was observed within {}s; \
                 the process may still be running",
                session.id,
                READER_DRAIN_TIMEOUT.as_secs()
            ));
            value
        }
    }

    /// Write raw bytes to the child's stdin (no newline added).
    pub async fn write_stdin(&self, query: &str, data: &str) -> Value {
        self.write_inner(query, data, false).await
    }

    /// Write `data` plus Enter (a trailing newline).
    pub async fn submit_stdin(&self, query: &str, data: &str) -> Value {
        self.write_inner(query, data, true).await
    }

    async fn write_inner(&self, query: &str, data: &str, newline: bool) -> Value {
        let Some(session) = self.resolve(query) else {
            return Self::not_found(query);
        };
        if Self::refresh_exit(&session).is_some() {
            return json!({
                "session_id": session.id,
                "status": "exited",
                "error": format!("process {} has already exited; stdin is closed", session.id),
            });
        }
        let mut guard = session.stdin.lock().await;
        let Some(stdin) = guard.as_mut() else {
            return json!({
                "session_id": session.id,
                "status": "error",
                "error": format!("process {} has no stdin (already closed)", session.id),
            });
        };
        let payload = if newline {
            format!("{data}\n")
        } else {
            data.to_string()
        };
        let write_result = stdin.write_all(payload.as_bytes()).await;
        let write_result = match write_result {
            Ok(()) => stdin.flush().await,
            Err(e) => Err(e),
        };
        match write_result {
            Ok(()) => {
                let _ = Self::refresh_exit(&session);
                Self::status_head(&session)
            }
            Err(e) => json!({
                "session_id": session.id,
                "status": "error",
                "error": format!("failed to write to process stdin: {e}"),
            }),
        }
    }

    /// Close the child's stdin (EOF).
    pub async fn close_stdin(&self, query: &str) -> Value {
        let Some(session) = self.resolve(query) else {
            return Self::not_found(query);
        };
        let _ = session.stdin.lock().await.take();
        let _ = Self::refresh_exit(&session);
        Self::status_head(&session)
    }
}

/// Output tail carried by wait/kill snapshots (upstream
/// `COMPLETION_OUTPUT_CHARS`).
pub const COMPLETION_OUTPUT_CHARS: usize = 2_000;
/// Output preview carried by `poll` (upstream tail size).
pub const POLL_PREVIEW_CHARS: usize = 1_000;
/// Default `log` page size in lines (upstream).
pub const DEFAULT_LOG_LINES: i64 = 200;

/// Hand-written JSON schema for the `process_manage` subset:
/// `list`, `poll`, `log`, `wait`, `kill`, `write`, `submit`,
/// `close`. `handoff` and `acknowledge` are intentionally absent
/// (see module docs).
pub fn process_manage_spec() -> hermes_contracts::ToolSpec {
    hermes_contracts::ToolSpec {
        name: PROCESS_MANAGE_NAME.to_string(),
        description: "Poll, wait on, send input to, or kill terminal(background=true) processes started by the terminal tool in this registry. list: every tracked process with live status. poll: status + output preview (reaps the child, so exited processes never read as running). log: full output, paged by offset/limit lines (default last 200). wait: block until exit or timeout seconds (a timeout reports status timeout with process_running true; it is not an error). write sends raw bytes with no newline; submit appends Enter — use submit to answer prompts. close: EOF on stdin. kill: terminate the process. session_id is the id returned by terminal(background=true); any unique prefix of it works. Not supported in this build: handoff and completion notifications.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "poll", "log", "wait", "kill", "write", "submit", "close"]},
                "session_id": {"type": "string", "description": "From terminal(background=true) output; any unique prefix works. Required except for 'list'."},
                "data": {"type": "string", "description": "Stdin text for write/submit."},
                "timeout": {"type": "integer", "description": "Max seconds for 'wait' (default 180).", "minimum": 1},
                "offset": {"type": "integer", "description": "Log line offset (default: last 200 lines)."},
                "limit": {"type": "integer", "description": "Max log lines (default 200).", "minimum": 1}
            },
            "required": ["action"]
        }),
    }
}

/// Execute one `process_manage` call against `registry`.
pub async fn process_manage_payload(registry: &Arc<ProcessRegistry>, args: &Value) -> Value {
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    let session_id = args
        .get("session_id")
        .map(|v| match v {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        })
        .unwrap_or_default();
    let need_id = |action: &str| -> Option<Value> {
        if session_id.is_empty() {
            Some(json!({"error": format!("session_id is required for {action}")}))
        } else {
            None
        }
    };
    match action {
        "list" => registry.list(),
        "poll" => need_id(action).unwrap_or_else(|| registry.poll(&session_id)),
        "log" => {
            if let Some(err) = need_id(action) {
                err
            } else {
                let offset = args.get("offset").and_then(Value::as_i64);
                let limit = args
                    .get("limit")
                    .and_then(Value::as_i64)
                    .unwrap_or(DEFAULT_LOG_LINES);
                registry.log(&session_id, offset, limit)
            }
        }
        "wait" => {
            if let Some(err) = need_id(action) {
                err
            } else {
                let timeout = args.get("timeout").and_then(Value::as_i64);
                registry.wait(&session_id, timeout).await
            }
        }
        "kill" => {
            if let Some(err) = need_id(action) {
                err
            } else {
                registry.kill(&session_id).await
            }
        }
        "write" | "submit" => {
            if let Some(err) = need_id(action) {
                err
            } else {
                let data = args
                    .get("data")
                    .map(|v| match v {
                        Value::String(s) => s.clone(),
                        Value::Null => String::new(),
                        other => other.to_string(),
                    })
                    .unwrap_or_default();
                if action == "write" {
                    registry.write_stdin(&session_id, &data).await
                } else {
                    registry.submit_stdin(&session_id, &data).await
                }
            }
        }
        "close" => match need_id(action) {
            Some(err) => err,
            None => registry.close_stdin(&session_id).await,
        },
        other => json!({
            "error": format!("Unknown process action: {other}. Use: list, poll, log, wait, kill, write, submit, close")
        }),
    }
}

/// Build the `process_manage` handler over a shared registry.
pub fn process_manage_handler(registry: Arc<ProcessRegistry>) -> crate::registry::ToolHandler {
    crate::registry::handler_fn(move |args: Value| {
        let registry = registry.clone();
        async move { Ok(process_manage_payload(&registry, &args).await) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_session(id: &str, exited: Option<i64>) -> Arc<ProcessSession> {
        Arc::new(ProcessSession {
            id: id.to_string(),
            command: "true".to_string(),
            cwd: PathBuf::from("."),
            pid: None,
            started_at: Instant::now(),
            child: Mutex::new(None),
            stdin: tokio::sync::Mutex::new(None),
            output: Arc::new(Mutex::new(String::new())),
            readers: Mutex::new(Vec::new()),
            exit_code: Mutex::new(exited),
        })
    }

    #[test]
    fn id_allocation_retries_until_unused() {
        // Regression (M8): a generated id colliding with an
        // existing entry must retry, never overwrite it. The
        // old `start` inserted unconditionally.
        let mut sessions: HashMap<String, Arc<ProcessSession>> = HashMap::new();
        sessions.insert("proc_dup".to_string(), fake_session("proc_dup", None));
        let candidates = ["proc_dup", "proc_dup", "proc_new"];
        let mut iter = candidates.into_iter();
        let allocated =
            allocate_unique_id(&sessions, || iter.next().expect("candidates").to_string());
        assert_eq!(allocated, "proc_new");
        assert!(
            sessions.contains_key("proc_dup"),
            "existing entry untouched by allocation"
        );
    }

    #[test]
    fn finished_eviction_caps_and_never_evicts_running() {
        // Regression (M8): retention was unbounded for the
        // registry's lifetime. Finished entries beyond the cap
        // evict oldest-first; running entries always stay.
        let mut sessions: HashMap<String, Arc<ProcessSession>> = HashMap::new();
        for i in 0..(MAX_FINISHED_SESSIONS + 5) {
            let id = format!("proc_done_{i:03}");
            sessions.insert(id.clone(), fake_session(&id, Some(0)));
        }
        for i in 0..3 {
            let id = format!("proc_live_{i}");
            sessions.insert(id.clone(), fake_session(&id, None));
        }
        evict_finished_locked(&mut sessions);
        let finished_left = sessions
            .values()
            .filter(|s| ProcessRegistry::refresh_exit(s).is_some())
            .count();
        assert_eq!(finished_left, MAX_FINISHED_SESSIONS, "finished capped");
        for i in 0..3 {
            assert!(
                sessions.contains_key(&format!("proc_live_{i}")),
                "running entry proc_live_{i} retained"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_reports_killed_only_with_observed_exit() {
        // Regression (M8): the old kill discarded the signal
        // result and reported `killed` even with no observed
        // exit. A real SIGKILLed `sleep` must come back
        // `killed` WITH its observed exit code, and a second
        // kill must report `already_exited`, not `killed` again.
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = ProcessRegistry::new();
        let session = registry
            .start("sleep 30", dir.path(), "/bin/sh", "-c")
            .await
            .expect("start sleep");
        let killed = registry.kill(&session.id).await;
        assert_eq!(killed["status"], "killed", "{killed}");
        assert!(
            killed.get("exit_code").is_some(),
            "observed exit code present: {killed}"
        );
        assert!(
            ProcessRegistry::refresh_exit(&session).is_some(),
            "exit actually observed/reaped"
        );
        let again = registry.kill(&session.id).await;
        assert_eq!(again["status"], "already_exited", "{again}");
        assert!(again.get("exit_code").is_some(), "{again}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn registry_drop_terminates_live_children() {
        // Regression (H3): children are spawned with
        // kill_on_drop(false) and the registry is per-turn, so
        // turn end orphaned them. Dropping the registry must
        // best-effort kill still-live direct children.
        let dir = tempfile::tempdir().expect("tempdir");
        let session = {
            let registry = ProcessRegistry::new();
            let session = registry
                .start("sleep 30", dir.path(), "/bin/sh", "-c")
                .await
                .expect("start sleep");
            assert!(
                ProcessRegistry::refresh_exit(&session).is_none(),
                "still running inside the turn"
            );
            session
            // registry drops here
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && ProcessRegistry::refresh_exit(&session).is_none() {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            ProcessRegistry::refresh_exit(&session).is_some(),
            "child terminated on registry drop instead of surviving orphaned"
        );
    }

    async fn wait_for_chunks(chunks: &Arc<Mutex<Vec<(String, String)>>>, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if chunks.lock().unwrap().len() >= expected {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!(
            "timed out waiting for {expected} output chunks (got {})",
            chunks.lock().unwrap().len()
        );
    }

    fn attach_memory_reader(
        registry: &ProcessRegistry,
        pid: Option<u32>,
        reader: tokio::io::DuplexStream,
    ) -> (Arc<ProcessSession>, tokio::task::JoinHandle<()>) {
        let output = Arc::new(Mutex::new(String::new()));
        let mut sessions = registry.sessions.lock().unwrap();
        let id = allocate_unique_id(&sessions, || registry.next_id());
        registry.open_views.lock().unwrap().insert(id.clone());
        let handle = spawn_reader(
            reader,
            id.clone(),
            output.clone(),
            registry.output_sink.clone(),
            registry.open_views.clone(),
        );
        let session = Arc::new(ProcessSession {
            id,
            command: "in-memory-reader".to_string(),
            cwd: PathBuf::from("."),
            pid,
            started_at: Instant::now(),
            child: Mutex::new(None),
            stdin: tokio::sync::Mutex::new(None),
            output,
            readers: Mutex::new(Vec::new()),
            exit_code: Mutex::new(None),
        });
        sessions.insert(session.id.clone(), session.clone());
        (session, handle)
    }

    #[tokio::test]
    async fn desktop_output_stays_with_process_owner() {
        let reg_a = ProcessRegistry::new();
        let reg_b = ProcessRegistry::new();
        let chunks_a: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let chunks_b: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));

        let (mut writer_a, reader_a) = tokio::io::duplex(4096);
        let (mut writer_b, reader_b) = tokio::io::duplex(4096);
        let (session_a, handle_a) = attach_memory_reader(&reg_a, Some(42_424), reader_a);
        let (session_b, handle_b) = attach_memory_reader(&reg_b, Some(53_535), reader_b);

        let rec_a = chunks_a.clone();
        let out_a_check = session_a.output.clone();
        reg_a.set_output_sink(Some(Arc::new(move |process_id, chunk| {
            // The tail buffer lock must already be released when the sink runs.
            assert!(
                out_a_check.try_lock().is_ok(),
                "tail buffer lock held across output sink call"
            );
            rec_a
                .lock()
                .unwrap()
                .push((process_id.to_owned(), chunk.to_owned()));
            true
        })));
        let rec_b = chunks_b.clone();
        reg_b.set_output_sink(Some(Arc::new(move |process_id, chunk| {
            rec_b
                .lock()
                .unwrap()
                .push((process_id.to_owned(), chunk.to_owned()));
            true
        })));

        writer_a.write_all(b"chunk-1\n").await.unwrap();
        writer_a.flush().await.unwrap();
        wait_for_chunks(&chunks_a, 1).await;
        writer_a.write_all(b"chunk-2\n").await.unwrap();
        writer_a.flush().await.unwrap();
        wait_for_chunks(&chunks_a, 2).await;

        writer_b.write_all(b"other-1\n").await.unwrap();
        writer_b.flush().await.unwrap();
        wait_for_chunks(&chunks_b, 1).await;

        // Exact issued process registry IDs (never shell PIDs) and strict owner isolation.
        assert!(session_a.id.starts_with("proc_"), "{}", session_a.id);
        assert!(session_b.id.starts_with("proc_"), "{}", session_b.id);
        assert_eq!(
            *chunks_a.lock().unwrap(),
            vec![
                (session_a.id.clone(), "chunk-1\n".to_string()),
                (session_a.id.clone(), "chunk-2\n".to_string()),
            ]
        );
        assert_eq!(
            *chunks_b.lock().unwrap(),
            vec![(session_b.id.clone(), "other-1\n".to_string())]
        );
        assert!(
            chunks_a
                .lock()
                .unwrap()
                .iter()
                .all(|(id, chunk)| id != "42424"
                    && id != &session_b.id
                    && !chunk.contains("other-"))
        );
        assert!(
            chunks_b
                .lock()
                .unwrap()
                .iter()
                .all(|(id, chunk)| id != "53535"
                    && id != &session_a.id
                    && !chunk.contains("chunk-"))
        );

        // Open-view membership is exact (no prefix matching, no cross-owner visibility).
        assert!(reg_a.is_view_open(&session_a.id));
        assert!(!reg_a.is_view_open(&session_b.id));
        let prefix = &session_a.id[..session_a.id.len() - 1];
        assert!(!reg_a.is_view_open(prefix));
        assert!(!reg_a.close_view(prefix));
        assert!(reg_a.close_view(&session_a.id));
        assert!(!reg_a.close_view(&session_a.id));
        assert!(!reg_a.is_view_open(&session_a.id));

        // Closing the view suppresses future streamed chunks while keeping pipe drain and log polling intact.
        writer_a.write_all(b"after-close\n").await.unwrap();
        writer_a.flush().await.unwrap();
        drop(writer_a);
        drop(writer_b);
        handle_a.await.unwrap();
        handle_b.await.unwrap();

        assert_eq!(
            chunks_a.lock().unwrap().len(),
            2,
            "no chunks streamed after closing view"
        );
        let log_a = reg_a.log(&session_a.id, None, DEFAULT_LOG_LINES);
        assert_eq!(
            log_a["output"], "chunk-1\nchunk-2\nafter-close",
            "log polling still sees output produced after view close: {log_a}"
        );

        // Returning false detaches that sink without stalling pipe drain or losing log output.
        let reg_c = ProcessRegistry::new();
        let (mut writer_c, reader_c) = tokio::io::duplex(4096);
        let (session_c, handle_c) = attach_memory_reader(&reg_c, None, reader_c);
        let calls_c = Arc::new(AtomicU64::new(0));
        let calls_c_sink = calls_c.clone();
        reg_c.set_output_sink(Some(Arc::new(move |_id, _chunk| {
            calls_c_sink.fetch_add(1, Ordering::SeqCst);
            false
        })));
        writer_c.write_all(b"first\n").await.unwrap();
        writer_c.flush().await.unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && calls_c.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        writer_c.write_all(b"second\n").await.unwrap();
        writer_c.flush().await.unwrap();
        drop(writer_c);
        handle_c.await.unwrap();
        assert_eq!(
            calls_c.load(Ordering::SeqCst),
            1,
            "sink stopped receiving chunks after returning false"
        );
        assert_eq!(
            reg_c.log(&session_c.id, None, DEFAULT_LOG_LINES)["output"],
            "first\nsecond"
        );

        // Clearing the sink suppresses further events while keeping log output intact.
        let reg_d = ProcessRegistry::new();
        let (mut writer_d, reader_d) = tokio::io::duplex(4096);
        let (session_d, handle_d) = attach_memory_reader(&reg_d, None, reader_d);
        let chunks_d: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let rec_d = chunks_d.clone();
        reg_d.set_output_sink(Some(Arc::new(move |id, chunk| {
            rec_d
                .lock()
                .unwrap()
                .push((id.to_owned(), chunk.to_owned()));
            true
        })));
        writer_d.write_all(b"before-clear\n").await.unwrap();
        writer_d.flush().await.unwrap();
        wait_for_chunks(&chunks_d, 1).await;
        reg_d.clear_output_sink();
        writer_d.write_all(b"after-clear\n").await.unwrap();
        writer_d.flush().await.unwrap();
        drop(writer_d);
        handle_d.await.unwrap();
        assert_eq!(chunks_d.lock().unwrap().len(), 1);
        assert_eq!(
            reg_d.log(&session_d.id, None, DEFAULT_LOG_LINES)["output"],
            "before-clear\nafter-clear"
        );
    }
}
