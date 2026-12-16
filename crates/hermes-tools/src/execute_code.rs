//! `execute_code` tool: a persistent Python kernel per registry,
//! ported from upstream `tools/code_execution_tool.py` (session
//! kernel execution, `tools/code_kernel.py`
//! `execute_in_session_kernel`) and its handler redirect errors
//! (`_execute_code_handler`).
//!
//! Protocol (this build's own, documented here): Rust spawns
//! `python3 -u -c <BOOTSTRAP>` once per registry and reuses it
//! across calls, so top-level variables survive between calls
//! (state persistence is the point of a session kernel; upstream
//! keeps one interpreter per conversation the same way). Each
//! call sends one NDJSON line on the worker's stdin:
//! `{"id": N, "code": "..."}`. The worker `exec`s the code in its
//! persistent globals with stdout/stderr diverted to per-call
//! buffers and stdin at EOF, then writes one response line on
//! its real stdout prefixed with a control sentinel:
//! `\x01HERMES-EXEC-RESULT\x01{"id": N, "ok": bool,
//! "exit_code": int, "stdout": "...", "stderr": "..."}`.
//! Lines without the sentinel are stray fd-level writes from
//! user code (`os.write(1, ...)`) and are appended to that
//! call's stdout. Caps are enforced during I/O, not after it:
//! in the worker, `sys.stdout`/`sys.stderr` are diverted to
//! bounded writers (see `BOOTSTRAP`) that retain at most the
//! configured `max_output_chars` per stream as a head/tail pair
//! plus a truncation marker, discarding the rest as it is
//! written, so capture memory is bounded at the producer before
//! anything crosses the pipe; the protocol line reader stops
//! accumulating past [`MAX_STREAM_BYTES`] bytes, stray
//! accumulation is checked per line, and the per-call deadline
//! starts at call entry so the stdin write competes for the
//! same budget as the read.
//! Per-call timeouts and oversized streams kill the worker's
//! whole process group (timeout poison); the next call
//! respawns a fresh kernel and state is lost — reported
//! honestly, never hidden.
//! `reset=true` kills the worker before the call. When the
//! persistent spawn itself fails, one fresh one-shot subprocess
//! serves that single call; if that cannot launch either (e.g.
//! `python3` missing) the payload names the failure and no code
//! ran. Workspace confinement is the spawn `current_dir`
//! (`base_dir`), unchanged from the previous fresh-subprocess
//! build. Approval gating stays with the CLI layer, which
//! classifies this tool's source exactly like a terminal
//! command before dispatch (name unchanged: `execute_code`).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::{ContractsResult, ToolSpec};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::registry::{HermesToolRegistry, handler_fn};

/// Upstream 5-minute sandbox limit (default per-call timeout).
pub const EXECUTE_CODE_TIMEOUT_SECS: u64 = 300;
/// Head/tail cap on captured stdout/stderr per stream.
pub const EXECUTE_CODE_MAX_OUTPUT_CHARS: usize = 50_000;
/// Marker for capped output.
pub const EXECUTE_CODE_TRUNCATION_MARKER: &str = "… [truncated]";
/// Bound on one response-line / accumulated stream while a call
/// is in flight, enforced during the read (accumulation stops
/// the byte the bound is crossed); past this the worker's
/// process group is killed as poisoned.
const MAX_STREAM_BYTES: usize = 8 * 1024 * 1024;
/// Sentinel prefix marking a protocol response line.
const RESULT_SENTINEL: &str = "\u{1}HERMES-EXEC-RESULT\u{1}";

/// Placeholder in [`BOOTSTRAP`] replaced at spawn with the
/// configured per-stream capture cap (`max_output_chars`).
const CAPTURE_CAP_TOKEN: &str = "__HERMES_CAPTURE_CAP__";

/// Worker bootstrap: persistent-globals loop speaking the
/// NDJSON-in / sentinel-JSON-out protocol documented above.
/// Per-call capture goes through `_BoundedWriter`, which
/// retains only a head/tail pair totalling the capture cap
/// (plus the truncation marker once over it) and discards the
/// rest of every write as it arrives, so a call emitting far
/// past the cap neither grows worker memory nor blocks on a
/// pipe; the response line stays within the cap plus marker.
const BOOTSTRAP: &str = r#"
import io, json, sys, traceback
_real_out = sys.stdout
_g = {"__name__": "__main__"}
_CAPTURE_CAP = __HERMES_CAPTURE_CAP__
class _BoundedWriter(io.TextIOBase):
    def __init__(self, cap):
        super().__init__()
        self._cap = max(int(cap), 0)
        self._head_cap = self._cap // 2
        self._tail_cap = self._cap - self._head_cap
        self._head = ""
        self._tail = ""
        self._total = 0
    def writable(self):
        return True
    def isatty(self):
        return False
    def seekable(self):
        return False
    def write(self, s):
        if not isinstance(s, str):
            raise TypeError("write() argument must be str, not %s" % type(s).__name__)
        if not s:
            return 0
        start = self._total
        self._total += len(s)
        if start < self._head_cap:
            take = min(len(s), self._head_cap - start)
            self._head += s[:take]
        if self._tail_cap:
            if len(s) >= self._tail_cap:
                self._tail = s[-self._tail_cap:]
            elif self._tail:
                self._tail = (self._tail + s)[-self._tail_cap:]
            else:
                self._tail = s
        return len(s)
    def flush(self):
        pass
    def getvalue(self):
        if self._total <= self._cap:
            if self._total <= len(self._head):
                return self._head
            tail_start = self._total - len(self._tail)
            return self._head + self._tail[len(self._head) - tail_start:]
        return self._head + "\n\u2026 [truncated]\n" + self._tail
def _exit_code(exc, err):
    code = exc.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    err.write(str(code) + "\n")
    return 1
def _run(req):
    out, err = _BoundedWriter(_CAPTURE_CAP), _BoundedWriter(_CAPTURE_CAP)
    old_out, old_err, old_in = sys.stdout, sys.stderr, sys.stdin
    sys.stdout, sys.stderr = out, err
    sys.stdin = io.StringIO("")
    ok, exit_code = True, 0
    try:
        exec(compile(req["code"], "<execute_code>", "exec"), _g)
    except SystemExit as e:
        ok = False
        exit_code = _exit_code(e, err)
    except BaseException:
        ok = False
        exit_code = 1
        traceback.print_exc(file=err)
    finally:
        sys.stdout, sys.stderr, sys.stdin = old_out, old_err, old_in
    resp = {"id": req["id"], "ok": ok, "exit_code": exit_code,
            "stdout": out.getvalue(), "stderr": err.getvalue()}
    _real_out.write("\x01HERMES-EXEC-RESULT\x01" + json.dumps(resp) + "\n")
    _real_out.flush()
for _line in sys.stdin:
    _line = _line.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
    except Exception:
        continue
    _run(_req)
"#;

/// Resolved configuration for [`HermesToolRegistry::register_execute_code`].
/// Handlers take this struct — never environment reads.
#[derive(Debug, Clone)]
pub struct ExecuteCodeConfig {
    /// Workspace directory the kernel runs in.
    pub base_dir: PathBuf,
    /// Per-call timeout.
    pub timeout: Duration,
    /// Python interpreter (default `python3`).
    pub python: String,
    /// Head/tail output cap in characters.
    pub max_output_chars: usize,
}

impl ExecuteCodeConfig {
    /// Defaults: `python3`, 300s timeout, 50k-char output cap.
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: base_dir.into(),
            timeout: Duration::from_secs(EXECUTE_CODE_TIMEOUT_SECS),
            python: "python3".to_owned(),
            max_output_chars: EXECUTE_CODE_MAX_OUTPUT_CHARS,
        }
    }
}

/// One live worker process plus its protocol pipes.
struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// Persistent Python kernel owned by one registration
/// (one registry). Clone the `Arc`, never the kernel.
pub struct ExecuteCodeKernel {
    config: ExecuteCodeConfig,
    worker: Mutex<Option<Worker>>,
    next_id: std::sync::atomic::AtomicU64,
}

impl ExecuteCodeKernel {
    pub fn new(config: ExecuteCodeConfig) -> Self {
        Self {
            config,
            worker: Mutex::new(None),
            next_id: std::sync::atomic::AtomicU64::new(1),
        }
    }

    /// The configuration this kernel runs under.
    pub fn config(&self) -> &ExecuteCodeConfig {
        &self.config
    }

    async fn spawn_worker(&self) -> Result<Worker, String> {
        let mut command = Command::new(&self.config.python);
        let bootstrap =
            BOOTSTRAP.replace(CAPTURE_CAP_TOKEN, &self.config.max_output_chars.to_string());
        command
            .arg("-u")
            .arg("-c")
            .arg(bootstrap)
            .current_dir(&self.config.base_dir)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        // The worker leads its own process group so a timeout or
        // oversize kill takes any grandchildren user code spawned
        // (holding the pipes) with it, not just the interpreter.
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command.spawn().map_err(|e| {
            format!(
                "execute_code: failed to launch {}: {e} (python3 is required; no code was run)",
                self.config.python
            )
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "execute_code: worker stdin unavailable".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "execute_code: worker stdout unavailable".to_owned())?;
        Ok(Worker {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    /// Kill (if any) and forget the current worker.
    async fn drop_worker(worker: &Mutex<Option<Worker>>) {
        if let Some(w) = worker.lock().await.take() {
            kill_worker(w).await;
        }
    }

    /// Execute one call against the persistent kernel. The
    /// per-call deadline starts here, at call entry: spawn, the
    /// stdin write, and the stdout read all compete for the same
    /// timeout budget.
    pub async fn execute(&self, args: &Value) -> Value {
        let deadline = tokio::time::Instant::now() + self.config.timeout;
        let code = match extract_code(args) {
            Ok(code) => code,
            Err(payload) => return payload,
        };
        let reset = args.get("reset").and_then(Value::as_bool).unwrap_or(false);
        if reset {
            Self::drop_worker(&self.worker).await;
        }
        let mut slot = self.worker.lock().await;
        if slot.is_none() {
            match self.spawn_worker().await {
                Ok(worker) => *slot = Some(worker),
                Err(spawn_error) => {
                    // Fresh-subprocess fallback for this call only;
                    // if it cannot launch either, name that failure.
                    drop(slot);
                    return self.one_shot(&code, &spawn_error).await;
                }
            }
        }
        let id = self.next_id.load(std::sync::atomic::Ordering::SeqCst);
        self.next_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let request = json!({"id": id, "code": code}).to_string() + "\n";
        // Write phase, bounded by the same call deadline: a worker
        // that never reads stdin (hung, busy) must not hold the
        // call past the timeout on this side of the pipe either.
        enum WritePhase {
            Ok,
            Timeout,
            Failed(String),
        }
        let write_phase = {
            let worker = slot.as_mut().expect("worker just ensured");
            let write = async {
                match worker.stdin.write_all(request.as_bytes()).await {
                    Ok(()) => worker.stdin.flush().await,
                    Err(e) => Err(e),
                }
            };
            match tokio::time::timeout_at(deadline, write).await {
                Err(_) => WritePhase::Timeout,
                Ok(Err(_)) => {
                    let detail = worker_death_detail(&mut worker.child).await;
                    WritePhase::Failed(detail)
                }
                Ok(Ok(())) => WritePhase::Ok,
            }
        };
        let timeout = self.config.timeout;
        match write_phase {
            WritePhase::Timeout => {
                if let Some(w) = slot.take() {
                    kill_worker(w).await;
                }
                return timeout_payload(timeout, "while sending the request to the kernel; ");
            }
            WritePhase::Failed(detail) => {
                if let Some(w) = slot.take() {
                    kill_worker(w).await;
                }
                return serde_json::json!({
                    "success": false,
                    "status": "error",
                    "error": format!(
                        "execute_code kernel died before accepting the call{detail}; \
                         persistent state is lost and the next call starts a fresh kernel"
                    ),
                    "output": "",
                    "stderr": "",
                    "exit_code": null,
                });
            }
            WritePhase::Ok => {}
        }
        // Read phase: the protocol line reader enforces the stream
        // bound while reading, and stray output is checked per
        // line, so an oversized stream is stopped mid-flight
        // instead of after full accumulation.
        enum ReadPhase {
            Response(Value, String),
            Timeout,
            Oversize(String),
            Died(String, String),
        }
        let read_phase = {
            let worker = slot.as_mut().expect("worker just ensured");
            let mut stray = String::new();
            loop {
                match read_line_capped(&mut worker.stdout, MAX_STREAM_BYTES, deadline).await {
                    LineRead::Timeout => break ReadPhase::Timeout,
                    LineRead::Oversize => break ReadPhase::Oversize(stray),
                    LineRead::Io | LineRead::Eof => {
                        let detail = worker_death_detail(&mut worker.child).await;
                        break ReadPhase::Died(detail, stray);
                    }
                    LineRead::Line(line) => {
                        if stray.len() + line.len() > MAX_STREAM_BYTES {
                            break ReadPhase::Oversize(stray);
                        }
                        let Some(rest) = line.strip_prefix(RESULT_SENTINEL) else {
                            stray.push_str(&line);
                            continue;
                        };
                        match serde_json::from_str::<Value>(rest.trim_end()) {
                            Ok(value) if value.get("id").and_then(Value::as_u64) == Some(id) => {
                                break ReadPhase::Response(value, stray);
                            }
                            _ => {
                                stray.push_str(&line);
                                continue;
                            }
                        }
                    }
                }
            }
        };
        match read_phase {
            ReadPhase::Response(resp, stray) => result_payload(&resp, &stray, &self.config),
            ReadPhase::Timeout => {
                // Timeout poison: kill the process group now,
                // respawn next call.
                if let Some(w) = slot.take() {
                    kill_worker(w).await;
                }
                timeout_payload(timeout, "")
            }
            ReadPhase::Oversize(stray) => {
                if let Some(w) = slot.take() {
                    kill_worker(w).await;
                }
                serde_json::json!({
                    "success": false,
                    "status": "error",
                    "error": "execute_code output exceeded the in-flight stream \
                              bound; the kernel was killed and the next call \
                              starts a fresh kernel (state lost)",
                    "output": cap_output(&stray, self.config.max_output_chars),
                    "stderr": "",
                    "exit_code": null,
                })
            }
            ReadPhase::Died(detail, stray) => {
                if let Some(w) = slot.take() {
                    kill_worker(w).await;
                }
                kernel_died_payload(&detail, &stray, &self.config)
            }
        }
    }

    /// One-shot fresh subprocess (spawn-failure fallback only).
    async fn one_shot(&self, code: &str, spawn_error: &str) -> Value {
        let mut command = Command::new(&self.config.python);
        command
            .arg("-c")
            .arg(code)
            .current_dir(&self.config.base_dir)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(e) => {
                return execute_code_tool_error(format!(
                    "{spawn_error}; the fresh-subprocess fallback also failed to launch: {e}"
                ));
            }
        };
        // Bounded reads: each stream is capped at
        // MAX_STREAM_BYTES + 1 while reading (the +1 distinguishes
        // "at the cap" from "over it" upstream of the head/tail
        // display cap), never accumulated without bound.
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let run = async move {
            let stdout_fut = read_capped(stdout_pipe);
            let stderr_fut = read_capped(stderr_pipe);
            let (status, stdout, stderr) = tokio::join!(child.wait(), stdout_fut, stderr_fut);
            (status, stdout, stderr)
        };
        match tokio::time::timeout(self.config.timeout, run).await {
            Ok((Ok(status), stdout_bytes, stderr_bytes)) => {
                let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
                let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
                let exit_code = status.code();
                if status.success() {
                    serde_json::json!({
                        "success": true,
                        "status": "success",
                        "output": cap_output(&stdout, self.config.max_output_chars),
                        "stderr": cap_output(&stderr, self.config.max_output_chars),
                        "exit_code": exit_code,
                    })
                } else {
                    serde_json::json!({
                        "success": false,
                        "status": "error",
                        "output": cap_output(&stdout, self.config.max_output_chars),
                        "stderr": cap_output(&stderr, self.config.max_output_chars),
                        "exit_code": exit_code,
                    })
                }
            }
            Ok((Err(e), _, _)) => execute_code_tool_error(format!(
                "execute_code: python3 did not run to completion: {e}"
            )),
            Err(_) => serde_json::json!({
                "success": false,
                "status": "timeout",
                "error": format!(
                    "execute_code timed out after {}s; the process was killed",
                    self.config.timeout.as_secs()
                ),
                "output": "",
                "stderr": "",
                "exit_code": null,
            }),
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn kill(pid: i32, sig: i32) -> i32;
}

/// SIGKILL the worker's whole process group (the worker is its
/// leader via `process_group(0)`), so grandchildren spawned by
/// user code cannot linger holding the pipes past a timeout.
/// Unix-only mechanism; elsewhere the caller kills the worker.
#[cfg_attr(not(unix), allow(unused_variables))]
fn kill_process_group(child: &Child) {
    #[cfg(unix)]
    if let Some(pid) = child.id() {
        // SAFETY: pid is our spawned child's pid; -pid targets its
        // process group. A raced exit just makes kill a no-op ESRCH.
        unsafe {
            kill(-(pid as i32), 9);
        }
    }
}

/// Kill the worker's process group, then the worker itself, and reap it.
async fn kill_worker(mut worker: Worker) {
    kill_process_group(&worker.child);
    let _ = worker.child.kill().await;
    let _ = worker.child.wait().await;
}

fn timeout_payload(timeout: Duration, phase_detail: &str) -> Value {
    serde_json::json!({
        "success": false,
        "status": "timeout",
        "error": format!(
            "execute_code timed out after {}s {phase_detail}; the kernel was killed \
             and the next call starts a fresh kernel (state lost)",
            timeout.as_secs()
        ),
        "output": "",
        "stderr": "",
        "exit_code": null,
    })
}

/// Outcome of one bounded protocol-line read.
enum LineRead {
    /// One full line (newline included when present); a final
    /// partial line at EOF also lands here, mirroring `read_line`.
    Line(String),
    /// Clean EOF with nothing buffered.
    Eof,
    /// The `cap` bound was crossed before a newline arrived.
    Oversize,
    /// The call deadline passed mid-read.
    Timeout,
    /// I/O error or invalid UTF-8 (as `read_line` reported).
    Io,
}

/// Read one line from the worker's stdout, stopping accumulation
/// the moment more than `cap` bytes arrive without a newline —
/// the bound is enforced during the read, not after a full line
/// has been buffered.
async fn read_line_capped(
    reader: &mut BufReader<ChildStdout>,
    cap: usize,
    deadline: tokio::time::Instant,
) -> LineRead {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let filled = tokio::time::timeout_at(deadline, reader.fill_buf()).await;
        let (take_n, has_newline, is_eof) = match filled {
            Err(_) => return LineRead::Timeout,
            Ok(Err(_)) => return LineRead::Io,
            Ok(Ok(chunk)) => {
                if chunk.is_empty() {
                    (0, false, true)
                } else {
                    let upto = chunk
                        .iter()
                        .position(|b| *b == b'\n')
                        .map(|p| p + 1)
                        .unwrap_or(chunk.len());
                    let has_newline = chunk[upto - 1] == b'\n';
                    buf.extend_from_slice(&chunk[..upto]);
                    (upto, has_newline, false)
                }
            }
        };
        reader.consume(take_n);
        if is_eof {
            return if buf.is_empty() {
                LineRead::Eof
            } else {
                match String::from_utf8(buf) {
                    Ok(line) => LineRead::Line(line),
                    Err(_) => LineRead::Io,
                }
            };
        }
        if buf.len() > cap {
            return LineRead::Oversize;
        }
        if has_newline {
            return match String::from_utf8(buf) {
                Ok(line) => LineRead::Line(line),
                Err(_) => LineRead::Io,
            };
        }
    }
}

/// Read a stream to EOF keeping at most `MAX_STREAM_BYTES + 1`
/// bytes; the reader stops there instead of accumulating the
/// rest (the child is then dealt with by the caller's timeout /
/// exit handling).
async fn read_capped<R>(reader: Option<R>) -> Vec<u8>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let Some(reader) = reader else {
        return Vec::new();
    };
    let mut buf = Vec::new();
    let mut limited = reader.take((MAX_STREAM_BYTES + 1) as u64);
    let _ = limited.read_to_end(&mut buf).await;
    buf
}

async fn worker_death_detail(child: &mut Child) -> String {
    kill_process_group(child);
    let _ = child.kill().await;
    match tokio::time::timeout(Duration::from_secs(2), child.wait()).await {
        Ok(Ok(status)) => format!(" (kernel exit status: {status})"),
        _ => String::new(),
    }
}

fn kernel_died_payload(detail: &str, stray: &str, config: &ExecuteCodeConfig) -> Value {
    serde_json::json!({
        "success": false,
        "status": "error",
        "error": format!(
            "execute_code kernel exited unexpectedly during execution{detail}; \
             persistent state is lost and the next call starts a fresh kernel"
        ),
        "output": cap_output(stray, config.max_output_chars),
        "stderr": "",
        "exit_code": null,
    })
}

fn result_payload(resp: &Value, stray: &str, config: &ExecuteCodeConfig) -> Value {
    let stdout = resp
        .get("stdout")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let stderr = resp
        .get("stderr")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let exit_code = resp.get("exit_code").and_then(Value::as_i64);
    let ok = resp.get("ok").and_then(Value::as_bool).unwrap_or(false) && exit_code == Some(0);
    let mut output = stray.to_owned();
    output.push_str(&stdout);
    serde_json::json!({
        "success": ok,
        "status": if ok { "success" } else { "error" },
        "output": cap_output(&output, config.max_output_chars),
        "stderr": cap_output(&stderr, config.max_output_chars),
        "exit_code": exit_code,
    })
}

/// Validate the `code` argument with upstream's redirect errors
/// (`_execute_code_handler`, code_execution_tool.py:932-945).
fn extract_code(args: &Value) -> Result<String, Value> {
    if args.get("code").is_none() && args.get("command").is_some() {
        return Err(execute_code_tool_error(
            "execute_code received a 'command' parameter, but it requires Python source in 'code'. Use terminal(command=...) for shell commands; for Python, retry as execute_code(code=...).",
        ));
    }
    let code = match args.get("code") {
        None | Some(Value::Null) => {
            return Err(execute_code_tool_error(
                "No code provided. execute_code requires a non-empty 'code' parameter containing Python source. To run shell commands, use terminal(command=...).",
            ));
        }
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            let kind = match other {
                Value::Bool(_) => "bool",
                Value::Number(_) => "number",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
                _ => "value",
            };
            return Err(execute_code_tool_error(format!(
                "execute_code received a {kind} in 'code', but it requires Python source as a string. Retry as execute_code(code=\"...\")."
            )));
        }
    };
    if code.trim().is_empty() {
        return Err(execute_code_tool_error(
            "No code provided. execute_code requires a non-empty 'code' parameter containing Python source. To run shell commands, use terminal(command=...).",
        ));
    }
    Ok(code)
}

pub fn execute_code_tool_error(message: impl Into<String>) -> Value {
    json!({"success": false, "status": "error", "error": message.into()})
}

/// Cap one captured stream head/tail with a truncation marker.
pub fn cap_output(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    let marker = EXECUTE_CODE_TRUNCATION_MARKER;
    // The two separator newlines around the marker count too,
    // so the capped result never exceeds `max_chars`.
    let budget = max_chars.saturating_sub(marker.chars().count() + 2);
    let head_len = budget / 2;
    let tail_len = budget - head_len;
    let head: String = text.chars().take(head_len).collect();
    let tail: String = text.chars().skip(total - tail_len).collect();
    format!("{head}\n{marker}\n{tail}")
}

/// Hand-written JSON schema mirroring the previous CLI
/// registration (name and parameters unchanged); the
/// description states the persistent-kernel behavior.
pub fn execute_code_spec(timeout: Duration) -> ToolSpec {
    ToolSpec {
        name: crate::EXECUTE_CODE_NAME.to_owned(),
        description: format!(
            "Run Python code in a persistent python3 kernel: top-level variables survive \
             between calls (one interpreter per registry), stdin is EOF, and reset=true \
             restarts the kernel with fresh state. Runs in the workspace directory with a \
             {} second per-call timeout; stdout/stderr are capped head/tail at 50k \
             characters. Print your final result to stdout. For shell commands use \
             terminal instead.",
            timeout.as_secs().max(1)
        ),
        parameters: json!({
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute; print your final result to stdout."},
                "reset": {"type": "boolean", "description": "Restart the persistent kernel before this call (fresh state)."}
            },
            "required": ["code"]
        }),
    }
}

/// Build the `execute_code` handler over one shared kernel.
pub fn execute_code_handler(kernel: Arc<ExecuteCodeKernel>) -> crate::registry::ToolHandler {
    handler_fn(move |args: Value| {
        let kernel = kernel.clone();
        async move { Ok(kernel.execute(&args).await) }
    })
}

impl HermesToolRegistry {
    /// Register `execute_code` with its own persistent kernel
    /// (one worker per registry; state survives across calls
    /// dispatched through this registry).
    pub fn register_execute_code(&self, config: ExecuteCodeConfig) -> ContractsResult<()> {
        let timeout = config.timeout;
        let kernel = Arc::new(ExecuteCodeKernel::new(config));
        self.register_with_handler(execute_code_spec(timeout), execute_code_handler(kernel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_output_stays_within_max_chars_including_marker() {
        let capped = cap_output(&"x".repeat(10_000), 100);
        assert!(
            capped.chars().count() <= 100,
            "capped output must not exceed max_chars, got {}",
            capped.chars().count()
        );
        assert!(capped.contains(EXECUTE_CODE_TRUNCATION_MARKER), "{capped}");
        assert_eq!(cap_output("short", 100), "short");
    }

    fn kernel_in(dir: &std::path::Path, timeout_secs: u64) -> Arc<ExecuteCodeKernel> {
        let mut config = ExecuteCodeConfig::new(dir);
        config.timeout = Duration::from_secs(timeout_secs);
        Arc::new(ExecuteCodeKernel::new(config))
    }

    #[tokio::test]
    async fn state_persists_across_calls_and_reset_clears_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 30);
        let out = kernel
            .execute(&json!({"code": "x = 41\nprint('set')"}))
            .await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("set"),
            "{out}"
        );
        // Call 2 reads what call 1 defined: the persistence point.
        let out = kernel.execute(&json!({"code": "print(x + 1)"})).await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("42"),
            "{out}"
        );
        // reset=true restarts: x is gone.
        let out = kernel
            .execute(&json!({"code": "print(x)", "reset": true}))
            .await;
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["stderr"]
                .as_str()
                .expect("stderr")
                .contains("NameError"),
            "{out}"
        );
        // And the fresh kernel works again afterwards.
        let out = kernel.execute(&json!({"code": "y = 7\nprint(y)"})).await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("7"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn timeout_kills_kernel_and_next_call_respawns() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 1);
        let out = kernel.execute(&json!({"code": "z = 3"})).await;
        assert_eq!(out["success"], true, "{out}");
        let out = kernel
            .execute(&json!({"code": "import time; time.sleep(30)"}))
            .await;
        assert_eq!(out["status"], "timeout", "{out}");
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["error"]
                .as_str()
                .expect("error")
                .contains("timed out after 1s"),
            "{out}"
        );
        // Respawned kernel is fresh (z lost) and functional.
        let out = kernel.execute(&json!({"code": "print('alive') "})).await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("alive"),
            "{out}"
        );
        let out = kernel.execute(&json!({"code": "print(z)"})).await;
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["stderr"]
                .as_str()
                .expect("stderr")
                .contains("NameError"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn kernel_death_is_named_and_next_call_respawns() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 30);
        let out = kernel
            .execute(&json!({"code": "import os; os._exit(3)"}))
            .await;
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["error"]
                .as_str()
                .expect("error")
                .contains("kernel exited unexpectedly"),
            "{out}"
        );
        assert_eq!(out["exit_code"], Value::Null, "{out}");
        let out = kernel.execute(&json!({"code": "print('back') "})).await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("back"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn exit_codes_stderr_and_cwd_match_fresh_semantics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 30);
        let out = kernel
            .execute(&json!({"code": "import sys; sys.stderr.write('oops\\n'); sys.exit(2)"}))
            .await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["exit_code"], 2, "{out}");
        assert!(
            out["stderr"].as_str().expect("stderr").contains("oops"),
            "{out}"
        );
        // Worker survived sys.exit: still the same kernel.
        let out = kernel
            .execute(&json!({"code": "import os; print(os.getcwd())"}))
            .await;
        assert_eq!(out["success"], true, "{out}");
        let printed = out["output"].as_str().expect("output").trim().to_owned();
        assert_eq!(
            std::fs::canonicalize(&printed).expect("canon printed"),
            std::fs::canonicalize(dir.path()).expect("canon home")
        );
        // Syntax error surfaces on stderr, kernel survives.
        let out = kernel.execute(&json!({"code": "def broken(:"})).await;
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["stderr"]
                .as_str()
                .expect("stderr")
                .contains("SyntaxError"),
            "{out}"
        );
        // Stdin is EOF for user code (input() fails fast, no hang).
        let out = kernel
            .execute(&json!({"code": "try:\n input()\nexcept EOFError:\n print('eof')"}))
            .await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("eof"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn missing_python_is_a_named_error_and_nothing_ran() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut config = ExecuteCodeConfig::new(dir.path());
        config.python = "/nonexistent/hermes-no-python3-xyz".to_owned();
        let kernel = ExecuteCodeKernel::new(config);
        let out = kernel.execute(&json!({"code": "print('never')"})).await;
        assert_eq!(out["success"], false, "{out}");
        let error = out["error"].as_str().expect("error");
        assert!(error.contains("failed to launch"), "{out}");
        assert!(error.contains("no code was run"), "{out}");
        assert!(
            out.get("output")
                .and_then(Value::as_str)
                .unwrap_or("")
                .is_empty(),
            "{out}"
        );
    }

    #[tokio::test]
    async fn argument_validation_matches_upstream_redirects() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 30);
        let out = kernel.execute(&json!({"command": "ls"})).await;
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["error"]
                .as_str()
                .expect("error")
                .contains("terminal(command="),
            "{out}"
        );
        let out = kernel.execute(&json!({"code": 42})).await;
        assert!(
            out["error"]
                .as_str()
                .expect("error")
                .contains("requires Python source as a string"),
            "{out}"
        );
        let out = kernel.execute(&json!({})).await;
        assert_eq!(out["success"], false, "{out}");
        let out = kernel.execute(&json!({"code": "  "})).await;
        assert_eq!(out["success"], false, "{out}");
    }

    #[tokio::test]
    async fn registry_registration_dispatches_through_persistent_kernel() {
        use hermes_contracts::ToolRegistry as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = HermesToolRegistry::with_base_dir(dir.path());
        registry
            .register_execute_code(ExecuteCodeConfig::new(dir.path()))
            .expect("register execute_code");
        let spec = registry
            .describe(crate::EXECUTE_CODE_NAME)
            .expect("execute_code spec");
        assert_eq!(spec.name, "execute_code");
        assert!(
            spec.parameters
                .get("properties")
                .expect("properties")
                .get("code")
                .is_some()
        );
        assert!(
            spec.parameters
                .get("properties")
                .expect("properties")
                .get("reset")
                .is_some()
        );
        let call = |arguments: Value| hermes_contracts::ToolCall {
            name: "execute_code".to_owned(),
            arguments,
        };
        let out = registry
            .dispatch(call(json!({"code": "w = 5"})))
            .await
            .expect("dispatch");
        assert_eq!(out["is_error"], false, "{out}");
        let out = registry
            .dispatch(call(json!({"code": "print(w * 2)"})))
            .await
            .expect("dispatch");
        let content = out["content"].clone();
        assert!(
            content["output"].as_str().expect("output").contains("10"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn oversized_output_is_bounded_at_producer_and_kernel_survives() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 30);
        let out = kernel.execute(&json!({"code": "marker = 1"})).await;
        assert_eq!(out["success"], true, "{out}");
        // Far past every cap on both streams: the worker's bounded
        // writers retain only the capture cap (head/tail plus the
        // truncation marker), so the response line stays small and
        // the call succeeds truncated instead of the worker's
        // capture growing to 9M chars and poisoning the kernel.
        let out = kernel
            .execute(&json!({"code": "print('x' * 9_000_000); print('end-marker')"}))
            .await;
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["exit_code"], 0, "{out}");
        let output = out["output"].as_str().expect("output");
        assert!(
            output.contains(EXECUTE_CODE_TRUNCATION_MARKER),
            "producer truncation marker expected: {output:.200}"
        );
        assert!(
            output.chars().count() <= EXECUTE_CODE_MAX_OUTPUT_CHARS,
            "returned output must stay capped, got {} chars",
            output.chars().count()
        );
        assert!(
            output.contains("end-marker"),
            "tail of the stream is preserved: {output:.200}"
        );
        // Same bound on stderr, kernel still alive afterwards.
        let out = kernel
            .execute(&json!({"code": "import sys; sys.stderr.write('y' * 3_000_000); print('stderr-done')"}))
            .await;
        assert_eq!(out["success"], true, "{out}");
        let stderr = out["stderr"].as_str().expect("stderr");
        assert!(
            stderr.contains(EXECUTE_CODE_TRUNCATION_MARKER),
            "stderr truncation marker expected"
        );
        assert!(
            stderr.chars().count() <= EXECUTE_CODE_MAX_OUTPUT_CHARS,
            "returned stderr must stay capped, got {} chars",
            stderr.chars().count()
        );
        assert!(
            out["output"]
                .as_str()
                .expect("output")
                .contains("stderr-done"),
            "{out}"
        );
        // The kernel survived (not poisoned): state is intact.
        let out = kernel.execute(&json!({"code": "print(marker)"})).await;
        assert_eq!(out["success"], true, "{out}");
        assert!(
            out["output"].as_str().expect("output").contains("1"),
            "{out}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn oversized_stray_fd_write_still_kills_worker_and_respawns() {
        let dir = tempfile::tempdir().expect("tempdir");
        let kernel = kernel_in(dir.path(), 30);
        let out = kernel.execute(&json!({"code": "marker = 1"})).await;
        assert_eq!(out["success"], true, "{out}");
        // fd-level writes bypass sys.stdout (and its bounded
        // writer): one stray line far past the 8 MiB in-flight
        // bound still stops the reader mid-stream and poisons
        // the kernel, exactly as oversize always has.
        let out = kernel
            .execute(&json!({"code": "import os; os.write(1, b'x' * 9_000_000)"}))
            .await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["status"], "error", "{out}");
        assert!(
            out["error"]
                .as_str()
                .expect("error")
                .contains("exceeded the in-flight stream bound"),
            "{out}"
        );
        let output = out["output"].as_str().expect("output");
        assert!(
            output.chars().count() <= EXECUTE_CODE_MAX_OUTPUT_CHARS,
            "returned output must stay capped, got {} chars",
            output.chars().count()
        );
        // Kernel was poisoned: fresh state (marker lost), still functional.
        let out = kernel.execute(&json!({"code": "print(marker)"})).await;
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["stderr"]
                .as_str()
                .expect("stderr")
                .contains("NameError"),
            "{out}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_phase_is_inside_the_call_deadline() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().expect("tempdir");
        // A "python" that never reads stdin: the >64KiB pipe buffer
        // fills during the request write and blocks there. The
        // deadline starts at call entry, so the call must time
        // out (and kill the worker) instead of hanging on write.
        let script = dir.path().join("fake-python");
        std::fs::write(&script, "#!/bin/sh\nsleep 30\n").expect("write fake python");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake python");
        let mut config = ExecuteCodeConfig::new(dir.path());
        config.python = script.to_string_lossy().into_owned();
        config.timeout = Duration::from_secs(1);
        let kernel = ExecuteCodeKernel::new(config);
        let huge_code = format!("# {}\nprint(1)", "a".repeat(500_000));
        let started = std::time::Instant::now();
        let out = kernel.execute(&json!({"code": huge_code})).await;
        let elapsed = started.elapsed();
        assert_eq!(out["status"], "timeout", "{out}");
        assert_eq!(out["success"], false, "{out}");
        assert!(
            out["error"]
                .as_str()
                .expect("error")
                .contains("timed out after 1s"),
            "{out}"
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "write phase must be deadline-bounded, took {elapsed:?}"
        );
    }
}
