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
//! Lifecycle honesty (H3/M8): the registry is per-turn, so
//! dropping it best-effort SIGKILLs every still-live direct
//! child (non-blocking `start_kill`) — background processes do
//! NOT survive the turn that started them, and their session
//! ids were unusable after turn end anyway. `kill` reports
//! `killed` + a real `exit_code` only when the exit is actually
//! observed within a bounded wait; a delivered-but-unobserved
//! signal reports `kill_sent_unobserved`, and a failed signal
//! reports `kill_failed`. Finished sessions are retained up
//! to [`MAX_FINISHED_SESSIONS`]; running sessions are never
//! evicted. Descendants of a killed shell can still outlive
//! it (no process-group supervision in this build).

use std::collections::HashMap;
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

/// Append `chunk` to the rolling tail, dropping from the front
/// once the cap is exceeded.
fn append_output(buffer: &Arc<Mutex<String>>, chunk: &str) {
    let mut out = buffer.lock().unwrap_or_else(|p| p.into_inner());
    out.push_str(chunk);
    if out.chars().count() > MAX_OUTPUT_CHARS {
        let excess = out.chars().count() - MAX_OUTPUT_CHARS;
        let cut = out.char_indices().nth(excess).map(|(i, _)| i).unwrap_or(0);
        out.drain(..cut);
    }
}

/// Spawn one reader task draining `reader` into the shared tail.
fn spawn_reader<R>(reader: R, output: Arc<Mutex<String>>) -> tokio::task::JoinHandle<()>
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
fn evict_finished_locked(sessions: &mut HashMap<String, Arc<ProcessSession>>) {
    let mut finished: Vec<(Instant, String)> = sessions
        .values()
        .filter(|s| ProcessRegistry::refresh_exit(s).is_some())
        .map(|s| (s.started_at, s.id.clone()))
        .collect();
    if finished.len() <= MAX_FINISHED_SESSIONS {
        return;
    }
    finished.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let excess = finished.len() - MAX_FINISHED_SESSIONS;
    for (_, id) in finished.into_iter().take(excess) {
        sessions.remove(&id);
    }
}

impl ProcessRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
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
        let mut readers = Vec::new();
        if let Some(out) = stdout {
            readers.push(spawn_reader(out, output.clone()));
        }
        if let Some(err) = stderr {
            readers.push(spawn_reader(err, output.clone()));
        }
        // Allocate the id and insert under the sessions lock
        // so a collision can never overwrite an existing entry
        // (M8) even with concurrent starts; then enforce the
        // finished-entry retention bound.
        let mut sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let id = allocate_unique_id(&sessions, || self.next_id());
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
        evict_finished_locked(&mut sessions);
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
}
