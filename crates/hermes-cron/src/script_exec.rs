//! Cron pre-run script execution.
//!
//! Ports upstream `cron/scheduler_script.py` semantics onto a bounded
//! std-process runner:
//!
//! - Scripts MUST resolve inside `<home>/scripts/` — relative, absolute
//!   and `~` paths are all validated against the canonical scripts dir
//!   (`_resolve_script_path`); traversal and symlink escapes are blocked
//!   with the upstream refusal texts.
//! - Interpreter by extension, shebang deliberately NOT honoured:
//!   `.sh`/`.bash` run under bash, `.py` under the job's `interpreter`
//!   when set (validated at run time, `_resolve_cron_interpreter`),
//!   else a `python3` found on PATH. Deviation from upstream, named:
//!   upstream selects a managed-store/venv Python through install
//!   records and bootstraps it; this port has no managed Python store,
//!   so the PATH python3 is the interpreter and a missing one is a
//!   named refusal, never a silent fallback.
//! - `workdir` is the subprocess cwd only (never a process `chdir`);
//!   a configured workdir that no longer exists at run time falls back
//!   to the script's parent directory (upstream `_resolve_job_workdir`).
//! - Timeout from `HERMES_CRON_SCRIPT_TIMEOUT` else
//!   [`DEFAULT_SCRIPT_TIMEOUT_SECS`] (upstream `_get_script_timeout`,
//!   `_DEFAULT_SCRIPT_TIMEOUT = 3600`); on timeout/cancel the whole
//!   process group is terminated (SIGTERM, grace, SIGKILL) so no
//!   descendant survives holding the run open.
//! - Output is lossy-UTF-8 decoded, secret-redacted, trimmed, and
//!   bounded to [`MAX_SCRIPT_OUTPUT_BYTES`] bytes per stream (upstream
//!   is unbounded; the bound is this port's deliberate hardening —
//!   excess is dropped and the truncation is marked in the text).
//! - Non-zero exit formats exactly like upstream:
//!   `Script exited with code N` plus stderr/stdout sections.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

/// Default pre-run script timeout (upstream `_DEFAULT_SCRIPT_TIMEOUT`).
pub const DEFAULT_SCRIPT_TIMEOUT_SECS: u64 = 3600;
/// Env override for the script timeout (upstream
/// `HERMES_CRON_SCRIPT_TIMEOUT`); invalid or non-positive values fall
/// back to the default, matching `_get_script_timeout`.
pub const SCRIPT_TIMEOUT_ENV: &str = "HERMES_CRON_SCRIPT_TIMEOUT";
/// Per-stream captured-output bound in bytes. Upstream captures
/// unbounded output; this port keeps the first bound bytes and marks
/// the truncation so a runaway script cannot exhaust memory.
pub const MAX_SCRIPT_OUTPUT_BYTES: usize = 1_048_576;
/// Grace between SIGTERM and SIGKILL when terminating a script tree.
/// Only the Unix terminate path consumes it.
#[cfg_attr(not(unix), allow(dead_code))]
const TERMINATE_GRACE: Duration = Duration::from_millis(500);
/// Poll cadence while waiting on the child / cancellation / deadline.
const POLL_INTERVAL: Duration = Duration::from_millis(20);
/// Bounded wait for reader threads after the child dies: a surviving
/// detached grandchild holding the pipe must not hang the runner.
const READER_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Resolve the script timeout from the environment (positive integer
/// seconds) else [`DEFAULT_SCRIPT_TIMEOUT_SECS`].
pub fn script_timeout_from_env() -> Duration {
    match std::env::var(SCRIPT_TIMEOUT_ENV) {
        Ok(raw) => match raw.trim().parse::<f64>() {
            Ok(value) if value > 0.0 => {
                Duration::from_secs(value as u64).max(Duration::from_secs(1))
            }
            _ => Duration::from_secs(DEFAULT_SCRIPT_TIMEOUT_SECS),
        },
        Err(_) => Duration::from_secs(DEFAULT_SCRIPT_TIMEOUT_SECS),
    }
}

/// Lexically normalize `.`/`..` without touching the filesystem.
fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// `Path.resolve(strict=False)` equivalent: canonicalize the longest
/// existing ancestor (resolving its symlinks) and append the rest.
fn resolve_lenient(path: &Path) -> PathBuf {
    let normalized = normalize_lexical(path);
    let mut ancestor = normalized.as_path();
    loop {
        if ancestor.exists() {
            let canonical = ancestor
                .canonicalize()
                .unwrap_or_else(|_| ancestor.to_path_buf());
            let rest = normalized.strip_prefix(ancestor).unwrap_or(Path::new(""));
            return if rest.as_os_str().is_empty() {
                canonical
            } else {
                canonical.join(rest)
            };
        }
        match ancestor.parent() {
            Some(parent) => ancestor = parent,
            None => return normalized,
        }
    }
}

/// Expand a leading `~` / `~/` against `$HOME`; `~user` is refused
/// (no user-database lookup; upstream raises on unresolvable `~`).
fn expand_tilde(raw: &str) -> Result<PathBuf, String> {
    if raw == "~" || raw.starts_with("~/") {
        let home = std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .ok_or_else(|| "Blocked: cannot expand '~': HOME is not set".to_owned())?;
        let mut path = PathBuf::from(home);
        if raw.len() > 1 {
            path.push(&raw[2..]);
        }
        Ok(path)
    } else if raw.starts_with('~') {
        Err(format!(
            "Blocked: script path is not a valid filesystem path: {raw:?}"
        ))
    } else {
        Ok(PathBuf::from(raw))
    }
}

/// Validate a job script path against `<home>/scripts/` (upstream
/// `_resolve_script_path`, `cron/scheduler_script.py`). The scripts
/// dir is created when absent, as upstream does.
pub fn resolve_script_path(home: &Path, script_path: &str) -> Result<PathBuf, String> {
    if script_path.contains('\0') {
        return Err(format!(
            "Blocked: script path contains a NUL byte: {script_path:?}"
        ));
    }
    let scripts_dir = home.join("scripts");
    std::fs::create_dir_all(&scripts_dir).map_err(|e| {
        format!(
            "Blocked: cannot create scripts directory {}: {e}",
            scripts_dir.display()
        )
    })?;
    let scripts_resolved = scripts_dir
        .canonicalize()
        .unwrap_or_else(|_| scripts_dir.clone());
    let raw = expand_tilde(script_path)?;
    let candidate = if raw.is_absolute() {
        raw
    } else {
        scripts_dir.join(raw)
    };
    let path = resolve_lenient(&candidate);
    if !path.starts_with(&scripts_resolved) {
        return Err(format!(
            "Blocked: script path resolves outside the scripts directory ({}): {script_path:?}",
            scripts_resolved.display()
        ));
    }
    if !path.exists() {
        return Err(format!(
            "Script not found: {}. Cron scripts are looked up only in this profile's folder \
             ({}); if the job was copied from another profile, copy the script there too, \
             or edit the job with `hermes cron edit`.",
            path.display(),
            scripts_resolved.display()
        ));
    }
    if !path.is_file() {
        return Err(format!("Script path is not a file: {}", path.display()));
    }
    Ok(path)
}

/// Whether an executable file name looks like a Python interpreter
/// (upstream `_INTERPRETER_IMAGE_RE` =
/// `^pythonw?(?:\d+(?:\.\d+)*)?(?:\.exe)?$`, with `pythonw*` refused
/// separately because it discards captured output).
fn is_python_image_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
    if stem.starts_with("pythonw") {
        return false;
    }
    let Some(rest) = stem.strip_prefix("python") else {
        return false;
    };
    rest.is_empty()
        || rest
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}

/// Validate a job `interpreter` at run time (upstream
/// `_resolve_cron_interpreter`): must be an absolute or `~` path to an
/// executable Python file. Bare names are refused — they silently
/// change meaning with PATH.
pub fn resolve_cron_interpreter(interpreter: &str) -> Result<String, String> {
    let raw = interpreter.trim();
    let expanded =
        expand_tilde(raw).map_err(|_| format!("Unable to resolve interpreter path {raw:?}"))?;
    if !expanded.is_absolute() {
        return Err(format!(
            "Interpreter must be an absolute or ~-prefixed path (got {raw:?}). \
             Bare names like 'python3' are not stable across PATH changes."
        ));
    }
    let metadata =
        std::fs::metadata(&expanded).map_err(|_| format!("Interpreter not found: {raw}"))?;
    if !metadata.is_file() {
        return Err(format!(
            "Interpreter path is not a file: {}",
            expanded.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if metadata.permissions().mode() & 0o111 == 0 {
            return Err(format!(
                "Interpreter is not executable: {}",
                expanded.display()
            ));
        }
    }
    let mut names: Vec<String> = Vec::new();
    if let Some(name) = expanded
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
    {
        names.push(name);
    }
    if let Ok(canonical) = expanded.canonicalize()
        && let Some(name) = canonical
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
        && !names.contains(&name)
    {
        names.push(name);
    }
    if names.is_empty() || !names.iter().all(|n| is_python_image_name(n)) {
        return Err(format!(
            "Interpreter must be a Python executable (python, python3, python3.12, ...): {}",
            expanded.display()
        ));
    }
    Ok(expanded.to_string_lossy().into_owned())
}

/// First executable named `program` on PATH, as an absolute path
/// (`shutil.which` equivalent).
fn which(program: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let executable = std::fs::metadata(&candidate)
                    .map(|m| m.permissions().mode() & 0o111 != 0)
                    .unwrap_or(false);
                if !executable {
                    continue;
                }
            }
            return Some(candidate);
        }
    }
    None
}

/// Build `(argv)` for a validated script (upstream `_script_argv`):
/// interpreter by extension; the shebang is deliberately NOT honoured.
fn script_argv(path: &Path, interpreter: Option<&str>) -> Result<Vec<String>, String> {
    let suffix = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if suffix == "sh" || suffix == "bash" {
        let bash = which("bash").or_else(|| {
            let candidate = Path::new("/bin/bash");
            candidate.is_file().then(|| candidate.to_path_buf())
        });
        return match bash {
            Some(bash) => Ok(vec![
                bash.to_string_lossy().into_owned(),
                path.display().to_string(),
            ]),
            None => Err(format!(
                "Cannot run .sh/.bash script {:?}: bash not found on PATH. \
                 On Windows, install Git for Windows (which ships Git Bash) \
                 or rewrite the script as Python (.py).",
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            )),
        };
    }
    if let Some(interpreter) = interpreter.filter(|s| !s.trim().is_empty()) {
        let exe = resolve_cron_interpreter(interpreter)?;
        return Ok(vec![exe, path.display().to_string()]);
    }
    match which("python3").or_else(|| which("python")) {
        Some(python) => Ok(vec![
            python.to_string_lossy().into_owned(),
            path.display().to_string(),
        ]),
        None => Err(
            "Cannot run .py script: python3 not found on PATH. Install Python 3 \
             or pin the job's interpreter to an absolute Python path."
                .to_owned(),
        ),
    }
}

/// Wake gate (upstream `_parse_wake_gate`, `cron/scheduler_prompt.py`):
/// `False` only when the last non-empty stdout line is JSON
/// `{"wakeAgent": false}`; anything else wakes normally.
pub fn parse_wake_gate(script_output: &str) -> bool {
    let last = script_output.lines().rev().find(|l| !l.trim().is_empty());
    let Some(last) = last else { return true };
    match serde_json::from_str::<serde_json::Value>(last.trim()) {
        Ok(serde_json::Value::Object(map)) => {
            map.get("wakeAgent") != Some(&serde_json::Value::Bool(false))
        }
        _ => true,
    }
}

/// One-line script-failure summary safe to leave this host (upstream
/// `script_failure_summary`, `cron/scheduler_failure_copy.py`): the
/// vetted path diagnostic or the runner's fixed head, never captured
/// output (which may carry credentials the script printed).
pub fn script_failure_summary(text: &str) -> String {
    let trimmed = text.trim();
    // Runner heads: fixed text up to the captured tail.
    for prefix in [
        "Script exited with code ",
        "Script timed out after ",
        "Script cancelled",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if prefix == "Script cancelled" {
                return "Script cancelled".to_owned();
            }
            if prefix.starts_with("Script exited") {
                let digits: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '-')
                    .collect();
                if !digits.is_empty() && digits != "-" {
                    return format!("Script exited with code {digits}");
                }
            } else {
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !digits.is_empty() {
                    // Upstream head is "Script timed out after {n}s".
                    let after = rest[digits.len()..].trim_start();
                    if after.starts_with('s') {
                        return format!("Script timed out after {digits}s");
                    }
                    return format!("Script timed out after {digits}s");
                }
            }
        }
    }
    // Path diagnostics whose value is a plain script/interpreter path.
    for label in [
        "Script not found",
        "Script path is not a file",
        "Interpreter not found",
        "Interpreter path is not a file",
        "Interpreter is not executable",
    ] {
        if let Some(value) = trimmed
            .strip_prefix(label)
            .and_then(|r| r.strip_prefix(": "))
        {
            let value = value.split(". Cron scripts").next().unwrap_or(value).trim();
            let plain = value.len() <= 200
                && !value.chars().any(char::is_whitespace)
                && (value.ends_with(".py")
                    || value.ends_with(".sh")
                    || value.ends_with(".bash")
                    || value.rsplit('/').next().is_some_and(is_python_image_name));
            return if plain {
                format!("{label}: {value}")
            } else {
                label.to_owned()
            };
        }
    }
    "The script did not finish successfully.".to_owned()
}

/// Redact credential-shaped values from captured script output before
/// it can reach a prompt, a delivery, or the attempt ledger (upstream
/// redacts via `agent.redact`; this port covers the shapes a cron
/// script realistically prints: `KEY=value` secret assignments,
/// `Bearer` tokens, and `sk-…` keys).
pub fn redact_script_output(text: &str) -> String {
    let mut out_lines: Vec<String> = Vec::with_capacity(text.lines().count());
    for line in text.lines() {
        let mut line = line.to_owned();
        if let Some(eq) = line.find('=') {
            let key = line[..eq].trim().to_uppercase();
            let bare_key = key.split_whitespace().next_back().unwrap_or(&key);
            if bare_key.contains("SECRET")
                || bare_key.contains("TOKEN")
                || bare_key.contains("PASSWORD")
                || bare_key.contains("API_KEY")
                || bare_key.contains("APIKEY")
            {
                line = format!("{}=[REDACTED]", &line[..eq]);
            }
        }
        line = redact_bearer_and_sk(&line);
        out_lines.push(line);
    }
    out_lines.join("\n")
}

fn redact_bearer_and_sk(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    loop {
        let lower = rest.to_lowercase();
        let bearer_at = lower.find("bearer ");
        let sk_at = rest.find("sk-");
        let (at, is_bearer) = match (bearer_at, sk_at) {
            (Some(b), Some(s)) => {
                if b <= s {
                    (b, true)
                } else {
                    (s, false)
                }
            }
            (Some(b), None) => (b, true),
            (None, Some(s)) => (s, false),
            (None, None) => break,
        };
        out.push_str(&rest[..at]);
        if is_bearer {
            out.push_str(&rest[at..at + 7]);
            let token = &rest[at + 7..];
            let end = token
                .find(|c: char| c.is_whitespace() || c == '"' || c == '\'')
                .unwrap_or(token.len());
            out.push_str("[REDACTED]");
            rest = &token[end..];
        } else {
            let token = &rest[at..];
            let end = token
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                .unwrap_or(token.len());
            if end >= 19 {
                out.push_str("sk-[REDACTED]");
            } else {
                out.push_str(&token[..end]);
            }
            rest = &token[end..];
        }
    }
    out.push_str(rest);
    out
}

/// Outcome of one script execution: `(success, output)` in upstream
/// terms. On failure `output` is the error text.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptOutcome {
    pub success: bool,
    pub output: String,
}

/// Environment for the script subprocess: the parent env minus
/// credential-shaped variables (upstream routes through a sanitized
/// subprocess env; profile secrets never enter a cron script's env).
fn script_env() -> Vec<(String, String)> {
    std::env::vars()
        .filter(|(key, _)| {
            let upper = key.to_uppercase();
            !(upper.contains("SECRET")
                || upper.contains("TOKEN")
                || upper.contains("PASSWORD")
                || upper.contains("API_KEY")
                || upper.contains("APIKEY"))
        })
        .collect()
}

/// Spawn one bounded reader thread per stream; results arrive on
/// channels so the waiter can abandon a pipe held by a detached
/// grandchild instead of blocking forever on join.
fn spawn_reader<R: Read + Send + 'static>(mut reader: R) -> mpsc::Receiver<(Vec<u8>, bool)> {
    let (sender, receiver) = mpsc::channel();
    std::thread::spawn(move || {
        let mut kept: Vec<u8> = Vec::new();
        let mut truncated = false;
        let mut buffer = [0u8; 8192];
        loop {
            match reader.read(&mut buffer) {
                Ok(0) => break,
                Ok(n) => {
                    let chunk = &buffer[..n];
                    if kept.len() < MAX_SCRIPT_OUTPUT_BYTES {
                        let take = (MAX_SCRIPT_OUTPUT_BYTES - kept.len()).min(chunk.len());
                        kept.extend_from_slice(&chunk[..take]);
                        if take < chunk.len() {
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = sender.send((kept, truncated));
    });
    receiver
}

fn decode_capped(bytes: Vec<u8>, truncated: bool) -> String {
    let mut text = String::from_utf8_lossy(&bytes).into_owned();
    if truncated {
        text.push_str("\n…(output truncated)");
    }
    text
}

/// Terminate the child's whole process group: SIGTERM, grace, SIGKILL
/// (upstream `_terminate_cron_script_process`; POSIX group kill — a
/// grandchild that called setsid escapes the group, which upstream's
/// descendant snapshot additionally covers; documented residual).
fn terminate_group(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        // SAFETY: killpg on the child's own process group (pgid = pid,
        // set via process_group(0) at spawn). Errors (already dead)
        // are ignored by design.
        let _ = unsafe { libc::killpg(pid, libc::SIGTERM) };
        let deadline = Instant::now() + TERMINATE_GRACE;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(POLL_INTERVAL);
                }
                _ => break,
            }
        }
        let _ = unsafe { libc::killpg(pid, libc::SIGKILL) };
    }
    #[cfg(not(unix))]
    {
        let _ = child.kill();
    }
}

/// Execute a cron job's script (upstream `_run_job_script`): confined
/// to `<home>/scripts/`, cwd = `workdir` when it still exists else the
/// script's parent, bounded output, timeout + cooperative cancel with
/// process-group termination. Blocking: callers on async paths run it
/// under `spawn_blocking` or race it through the claim heartbeat.
pub fn run_job_script(
    home: &Path,
    script_path: &str,
    workdir: Option<&str>,
    interpreter: Option<&str>,
    timeout: Duration,
    cancel: &CancellationToken,
) -> ScriptOutcome {
    let path = match resolve_script_path(home, script_path) {
        Ok(path) => path,
        Err(error) => {
            return ScriptOutcome {
                success: false,
                output: error,
            };
        }
    };
    let argv = match script_argv(&path, interpreter) {
        Ok(argv) => argv,
        Err(error) => {
            return ScriptOutcome {
                success: false,
                output: error,
            };
        }
    };
    let cwd: PathBuf = match workdir.filter(|w| !w.trim().is_empty()) {
        Some(w) if Path::new(w).is_dir() => PathBuf::from(w),
        Some(w) => {
            eprintln!(
                "hermes-agent cron: configured workdir {w:?} no longer exists — running script without it"
            );
            path.parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| home.to_path_buf())
        }
        None => path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| home.to_path_buf()),
    };
    let mut command = Command::new(&argv[0]);
    command
        .args(&argv[1..])
        .current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear();
    for (key, value) in script_env() {
        command.env(key, value);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        // Own session/process group so timeout/cancel can terminate
        // the script and every child it spawned (upstream
        // `start_new_session=True`).
        command.process_group(0);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return ScriptOutcome {
                success: false,
                output: format!("Script execution failed: {error}"),
            };
        }
    };
    let stdout_rx = child.stdout.take().map(spawn_reader);
    let stderr_rx = child.stderr.take().map(spawn_reader);
    let deadline = Instant::now() + timeout;
    let status = loop {
        if cancel.is_cancelled() {
            terminate_group(&mut child);
            let _ = child.wait();
            return ScriptOutcome {
                success: false,
                output: "Script cancelled: runner cancelled the run".to_owned(),
            };
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    terminate_group(&mut child);
                    let _ = child.wait();
                    return ScriptOutcome {
                        success: false,
                        output: format!(
                            "Script timed out after {}s: {}",
                            timeout.as_secs(),
                            path.display()
                        ),
                    };
                }
                std::thread::sleep(POLL_INTERVAL);
            }
            Err(error) => {
                terminate_group(&mut child);
                return ScriptOutcome {
                    success: false,
                    output: format!("Script execution failed: {error}"),
                };
            }
        }
    };
    let drain = |rx: &Option<mpsc::Receiver<(Vec<u8>, bool)>>| -> String {
        match rx {
            Some(rx) => match rx.recv_timeout(READER_DRAIN_TIMEOUT) {
                Ok((bytes, truncated)) => decode_capped(bytes, truncated),
                Err(_) => String::new(),
            },
            None => String::new(),
        }
    };
    let stdout = redact_script_output(drain(&stdout_rx).trim());
    let stderr = redact_script_output(drain(&stderr_rx).trim());
    if status.success() {
        ScriptOutcome {
            success: true,
            output: stdout,
        }
    } else {
        let code = status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| status.to_string());
        let mut parts = vec![format!("Script exited with code {code}")];
        if !stderr.is_empty() {
            parts.push(format!("stderr:\n{stderr}"));
        }
        if !stdout.is_empty() {
            parts.push(format!("stdout:\n{stdout}"));
        }
        ScriptOutcome {
            success: false,
            output: parts.join("\n"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn home_with_script(name: &str, body: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let scripts = dir.path().join("scripts");
        std::fs::create_dir_all(&scripts).expect("scripts dir");
        let path = scripts.join(name);
        std::fs::write(&path, body).expect("script");
        (dir, path)
    }

    #[test]
    fn resolve_confines_to_scripts_dir() {
        let (dir, ok) = home_with_script("ok.sh", "echo hi\n");
        let home = dir.path();
        assert_eq!(
            resolve_script_path(home, "ok.sh").expect("ok"),
            ok.canonicalize().unwrap()
        );
        // Absolute inside the scripts dir resolves too.
        assert!(resolve_script_path(home, &ok.display().to_string()).is_ok());
        // Traversal outside is blocked.
        let outside = home.join("outside.sh");
        std::fs::write(&outside, "echo nope\n").expect("outside");
        let err = resolve_script_path(home, "../outside.sh").expect_err("escape blocked");
        assert!(
            err.contains("Blocked: script path resolves outside"),
            "{err}"
        );
        // Absolute outside is blocked even when the file exists.
        let err =
            resolve_script_path(home, &outside.display().to_string()).expect_err("abs blocked");
        assert!(err.contains("resolves outside"), "{err}");
        // Missing script names the confinement honestly.
        let err = resolve_script_path(home, "missing.sh").expect_err("missing");
        assert!(err.contains("Script not found:"), "{err}");
        assert!(
            err.contains("looked up only in this profile's folder"),
            "{err}"
        );
        // NUL is refused eagerly.
        let err = resolve_script_path(home, "ok\0.sh").expect_err("nul");
        assert!(err.contains("NUL"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn resolve_blocks_symlink_escape() {
        let (dir, _ok) = home_with_script("ok.sh", "echo hi\n");
        let home = dir.path();
        let outside = home.join("outside.sh");
        std::fs::write(&outside, "echo nope\n").expect("outside");
        std::os::unix::fs::symlink(&outside, home.join("scripts").join("link.sh"))
            .expect("symlink");
        let err = resolve_script_path(home, "link.sh").expect_err("symlink escape blocked");
        assert!(err.contains("resolves outside"), "{err}");
    }

    #[test]
    fn interpreter_validation_mirrors_upstream() {
        let (dir, _ok) = home_with_script("s.py", "print(1)\n");
        let python = dir.path().join("python3.12");
        std::fs::write(&python, "#!/bin/sh\n").expect("fake python");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        assert!(resolve_cron_interpreter(&python.display().to_string()).is_ok());
        // Bare names are refused (PATH instability).
        let err = resolve_cron_interpreter("python3").expect_err("bare refused");
        assert!(err.contains("absolute or ~-prefixed"), "{err}");
        // /bin/bash is not a Python image name.
        let err = resolve_cron_interpreter("/bin/bash").expect_err("bash refused");
        assert!(
            err.contains("Python executable") || err.contains("not found"),
            "{err}"
        );
        // pythonw discards output and is refused.
        let pythonw = dir.path().join("pythonw");
        std::fs::write(&pythonw, "x").expect("pythonw");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&pythonw, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
        }
        let err =
            resolve_cron_interpreter(&pythonw.display().to_string()).expect_err("pythonw refused");
        assert!(err.contains("Python executable"), "{err}");
        // Missing interpreter names itself.
        let err = resolve_cron_interpreter("/nonexistent/python3").expect_err("missing");
        assert!(err.contains("Interpreter not found"), "{err}");
    }

    #[test]
    fn wake_gate_only_false_on_exact_json() {
        assert!(parse_wake_gate(""));
        assert!(parse_wake_gate("hello\n"));
        assert!(parse_wake_gate("{\"wakeAgent\": true}"));
        assert!(!parse_wake_gate("data\n{\"wakeAgent\": false}\n"));
        assert!(parse_wake_gate("{\"wakeAgent\": false}\nmore text\n"));
    }

    #[test]
    fn failure_summary_never_carries_captured_output() {
        assert_eq!(
            script_failure_summary("Script exited with code 3\nstderr:\nSECRET TRACEBACK"),
            "Script exited with code 3"
        );
        assert_eq!(
            script_failure_summary("Script timed out after 3600s: /home/x/scripts/s.sh"),
            "Script timed out after 3600s"
        );
        assert_eq!(
            script_failure_summary(
                "Script not found: /home/x/scripts/gone.sh. Cron scripts are looked up only…"
            ),
            "Script not found: /home/x/scripts/gone.sh"
        );
        assert_eq!(
            script_failure_summary("something else entirely with output"),
            "The script did not finish successfully."
        );
    }

    #[test]
    fn redaction_covers_assignments_bearer_and_sk_keys() {
        let redacted = redact_script_output(
            "API_KEY=hunter2\nAuthorization: Bearer abcdef123456\nkey sk-1234567890abcdef1234 end",
        );
        assert!(!redacted.contains("hunter2"), "{redacted}");
        assert!(!redacted.contains("abcdef123456"), "{redacted}");
        assert!(!redacted.contains("sk-1234567890abcdef1234"), "{redacted}");
        assert!(redacted.contains("[REDACTED]"), "{redacted}");
    }

    #[test]
    fn run_sh_script_success_and_failure_shapes() {
        let (dir, _ok) = home_with_script("hello.sh", "#!/bin/sh\necho hello-from-script\n");
        let home = dir.path();
        let outcome = run_job_script(
            home,
            "hello.sh",
            None,
            None,
            Duration::from_secs(10),
            &CancellationToken::new(),
        );
        assert!(outcome.success, "{}", outcome.output);
        assert_eq!(outcome.output, "hello-from-script");

        let (dir2, _ok2) = home_with_script(
            "bad.sh",
            "#!/bin/sh\necho out-text\necho err-text >&2\nexit 3\n",
        );
        let outcome = run_job_script(
            dir2.path(),
            "bad.sh",
            None,
            None,
            Duration::from_secs(10),
            &CancellationToken::new(),
        );
        assert!(!outcome.success);
        assert!(
            outcome.output.starts_with("Script exited with code 3"),
            "{}",
            outcome.output
        );
        assert!(
            outcome.output.contains("stderr:\nerr-text"),
            "{}",
            outcome.output
        );
        assert!(
            outcome.output.contains("stdout:\nout-text"),
            "{}",
            outcome.output
        );
    }

    #[test]
    fn run_script_timeout_and_workdir() {
        let (dir, _ok) = home_with_script("slow.sh", "#!/bin/sh\nsleep 30\n");
        let outcome = run_job_script(
            dir.path(),
            "slow.sh",
            None,
            None,
            Duration::from_millis(300),
            &CancellationToken::new(),
        );
        assert!(!outcome.success);
        assert!(
            outcome.output.starts_with("Script timed out after"),
            "{}",
            outcome.output
        );

        let (dir2, _ok2) = home_with_script("where.sh", "#!/bin/sh\npwd\n");
        let workdir = dir2.path().join("work");
        std::fs::create_dir_all(&workdir).expect("workdir");
        let outcome = run_job_script(
            dir2.path(),
            "where.sh",
            Some(&workdir.display().to_string()),
            None,
            Duration::from_secs(10),
            &CancellationToken::new(),
        );
        assert!(outcome.success, "{}", outcome.output);
        assert_eq!(
            outcome.output,
            workdir.canonicalize().expect("canon").display().to_string()
        );
    }

    #[test]
    fn timeout_resolution_defaults_and_env() {
        // SAFETY: single-threaded test intent; env mutation is restored below.
        let saved = std::env::var_os(SCRIPT_TIMEOUT_ENV);
        unsafe { std::env::remove_var(SCRIPT_TIMEOUT_ENV) };
        assert_eq!(
            script_timeout_from_env(),
            Duration::from_secs(DEFAULT_SCRIPT_TIMEOUT_SECS)
        );
        unsafe { std::env::set_var(SCRIPT_TIMEOUT_ENV, "5") };
        assert_eq!(script_timeout_from_env(), Duration::from_secs(5));
        unsafe { std::env::set_var(SCRIPT_TIMEOUT_ENV, "bogus") };
        assert_eq!(
            script_timeout_from_env(),
            Duration::from_secs(DEFAULT_SCRIPT_TIMEOUT_SECS)
        );
        unsafe { std::env::set_var(SCRIPT_TIMEOUT_ENV, "0") };
        assert_eq!(
            script_timeout_from_env(),
            Duration::from_secs(DEFAULT_SCRIPT_TIMEOUT_SECS)
        );
        match saved {
            Some(v) => unsafe { std::env::set_var(SCRIPT_TIMEOUT_ENV, v) },
            None => unsafe { std::env::remove_var(SCRIPT_TIMEOUT_ENV) },
        }
    }
}
