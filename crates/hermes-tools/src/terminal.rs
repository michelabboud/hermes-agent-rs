//! `terminal` tool (foreground only): run a shell command under
//! `$SHELL -c` via `tokio::process`, ported from Python
//! `tools/terminal_tool.py` `_handle_terminal` validations and
//! `finalize_foreground_result`'s payload shape
//! (`{output, exit_code}` plus `error` on failure-to-run).
//!
//! Wave 2 scope, stated plainly: **foreground shell execution only**.
//! There is no PTY, no background/process tracking, no notify or
//! heartbeat delivery, and no over-cap promotion to a background job
//! (Python promotes `timeout > 600` foreground calls to tracked
//! background processes; here they refuse with a teaching error).
//! Those belong to the process/cron wave. Also absent: the approval
//! gate (Wave 2 security crate) and secret redaction of output
//! (same), ANSI handling beyond stripping (below), and sandbox /
//! remote backends — commands run on this host.
//!
//! Workdir confinement is a starting-cwd rule, not a sandbox: an
//! explicit `workdir` must canonicalize inside the registry base
//! directory, and the command then runs with that cwd (the shell
//! itself can still `cd` anywhere — Python's local backend has the
//! same property; confinement is the security crate's job).
//!
//! Output: stdout and stderr are captured separately and concatenated
//! (stdout first), so cross-stream interleaving is not preserved as
//! it is under a PTY. The combined text gets Python's head/tail
//! truncation to the `tool_output.max_bytes` budget (50k chars),
//! ANSI escapes are stripped, and the result is trimmed — the
//! `finalize_foreground_result` order minus redaction.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use hermes_contracts::ToolSpec;
use serde_json::{Value, json};

use crate::file_read::{arg_int, expand_tilde, resolve_path};
use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};
use crate::spill::{DEFAULT_MAX_BYTES, truncate_head_tail};

/// Canonical (Python) tool name.
pub const TERMINAL_NAME: &str = "terminal";
/// Python default foreground timeout (`TERMINAL_TIMEOUT`, 180s).
pub const DEFAULT_TIMEOUT_SECS: i64 = 180;
/// Python `FOREGROUND_MAX_TIMEOUT` default (600s; env-overridable
/// there, compiled here).
pub const FOREGROUND_MAX_TIMEOUT_SECS: i64 = 600;

/// Hand-written JSON schema for the foreground `terminal` subset.
pub fn terminal_spec() -> ToolSpec {
    ToolSpec {
        name: TERMINAL_NAME.to_string(),
        description: "Run a shell command in the foreground and return its combined output and exit code. Runs under $SHELL -c with a timeout (default 180s, max 600s); finishing early returns at once. The working directory is confined to the workspace base directory. Background execution and PTY sessions are not supported by this build.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer", "description": "Max seconds (default 180, foreground max 600). Finishing early returns at once, so set it generously.", "minimum": 1},
                "workdir": {"type": "string", "description": "Working directory for this command only. Must be inside the workspace base directory."}
            },
            "required": ["command"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register the `terminal` tool bound to this registry's base dir.
    pub fn register_terminal(&self) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler(
            terminal_spec(),
            terminal_handler(self.base_dir().to_path_buf()),
        )
    }
}

/// Build the `terminal` handler confining workdirs under `base_dir`.
pub fn terminal_handler(base_dir: PathBuf) -> ToolHandler {
    handler_fn(move |args: Value| {
        let base_dir = base_dir.clone();
        async move { Ok(terminal_payload(&base_dir, &args).await) }
    })
}

/// Failure-to-run payload in the foreground result shape.
fn fg_error(message: String, exit_code: i64) -> Value {
    json!({"output": "", "exit_code": exit_code, "error": message})
}

/// `TERMINAL_TIMEOUT` env override, else the 180s default (Python
/// `_parse_env_var("TERMINAL_TIMEOUT", "180")`).
fn env_default_timeout() -> i64 {
    std::env::var("TERMINAL_TIMEOUT")
        .ok()
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(true)) => true,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        _ => false,
    }
}

/// Strip ANSI escape sequences (CSI, OSC, and single-char escapes),
/// as Python's `strip_ansi` does before output reaches the model.
pub fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\u{1b}' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('[') => {
                // CSI: consume until final byte 0x40..=0x7e.
                for inner in chars.by_ref() {
                    if ('\u{40}'..='\u{7e}').contains(&inner) {
                        break;
                    }
                }
            }
            Some(']') => {
                // OSC: consume until BEL or ESC-backslash.
                let mut previous_was_escape = false;
                for inner in chars.by_ref() {
                    if inner == '\u{7}' || (previous_was_escape && inner == '\\') {
                        break;
                    }
                    previous_was_escape = inner == '\u{1b}';
                }
            }
            Some(_) => {
                // Two-character escape sequence: consumed with ESC.
            }
            None => {}
        }
    }
    out
}

/// Resolve and confine the working directory. `Ok(cwd)` or an
/// `error` payload value (exit 126 = refused to run, Python's
/// `_refuse_missing_local_workdir` code).
fn resolve_workdir(base_dir: &Path, args: &Value) -> Result<PathBuf, Value> {
    let base_canonical = base_dir
        .canonicalize()
        .unwrap_or_else(|_| resolve_path(base_dir, "."));
    let requested = args
        .get("workdir")
        .and_then(Value::as_str)
        .filter(|workdir| !workdir.trim().is_empty());
    let Some(workdir) = requested else {
        return Ok(base_canonical);
    };
    let candidate = resolve_path(base_dir, &expand_tilde(workdir));
    let canonical = match candidate.canonicalize() {
        Ok(canonical) => canonical,
        Err(_) => {
            return Err(fg_error(
                format!(
                    "workdir {workdir} does not exist or is not accessible; the command did not run. Create it first or pass an existing directory."
                ),
                126,
            ));
        }
    };
    if !canonical.starts_with(&base_canonical) {
        return Err(fg_error(
            format!(
                "workdir {workdir} is outside the workspace base directory; the command did not run. Pass a directory inside {}.",
                base_canonical.display()
            ),
            126,
        ));
    }
    Ok(canonical)
}

fn exit_code_of(status: &std::process::ExitStatus) -> i64 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(code) = status.code() {
            return code as i64;
        }
        if let Some(signal) = status.signal() {
            return -(signal as i64);
        }
    }
    status.code().map(i64::from).unwrap_or(-1)
}

/// Run `args` (`command`, optional `timeout`/`workdir`) in the
/// foreground under `base_dir` confinement; returns the Python
/// foreground result payload.
async fn terminal_payload(base_dir: &Path, args: &Value) -> Value {
    if args.get("command").is_none() && args.get("code").is_some() {
        return fg_error(
            "terminal received a 'code' parameter, but it requires a shell command in 'command'. Use execute_code(code=...) for Python; for shell, retry as terminal(command=...).".to_string(),
            126,
        );
    }
    let Some(command) = args
        .get("command")
        .and_then(Value::as_str)
        .filter(|command| !command.is_empty())
    else {
        return fg_error(
            "terminal: missing required field 'command'".to_string(),
            126,
        );
    };
    if truthy(args.get("background")) {
        return fg_error(
            "background execution is not supported by this build (foreground only). Run the command in the foreground with a timeout, or split long-running work into bounded steps."
                .to_string(),
            126,
        );
    }
    if truthy(args.get("pty")) {
        return fg_error(
            "pty requires a tracked background process, which this build does not support (foreground shell only). Retry as terminal(command=..., timeout=...) without pty."
                .to_string(),
            126,
        );
    }
    if truthy(args.get("notify"))
        || truthy(args.get("watch_patterns"))
        || truthy(args.get("notify_on_complete"))
    {
        return fg_error(
            "notify only applies to background commands, and this build is foreground-only: drop notify (foreground results return directly)."
                .to_string(),
            126,
        );
    }
    let default_timeout = env_default_timeout();
    let effective_timeout = match args.get("timeout") {
        None | Some(Value::Null) => default_timeout,
        Some(value) => arg_int(Some(value), default_timeout),
    };
    if effective_timeout <= 0 {
        return fg_error(
            format!("timeout must be a positive number of seconds (got {effective_timeout})."),
            126,
        );
    }
    if effective_timeout > FOREGROUND_MAX_TIMEOUT_SECS {
        return fg_error(
            format!(
                "Requested foreground timeout {effective_timeout}s exceeds the {FOREGROUND_MAX_TIMEOUT_SECS}s cap. This build runs foreground only (no background promotion); split the command or run it in smaller steps."
            ),
            126,
        );
    }
    let cwd = match resolve_workdir(base_dir, args) {
        Ok(cwd) => cwd,
        Err(payload) => return payload,
    };

    let (program, flag) = shell_program();
    let mut command_builder = tokio::process::Command::new(&program);
    command_builder
        .arg(flag)
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .current_dir(&cwd);
    let child = match command_builder.spawn() {
        Ok(child) => child,
        Err(error) => {
            return fg_error(format!("Command execution failed: {error}"), 126);
        }
    };
    let deadline = Duration::from_secs(effective_timeout as u64);
    match tokio::time::timeout(deadline, child.wait_with_output()).await {
        Ok(Ok(output)) => {
            let combined = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            let truncated = truncate_head_tail(&combined, DEFAULT_MAX_BYTES, "OUTPUT");
            let cleaned = strip_ansi(&truncated).trim().to_string();
            let exit_code = exit_code_of(&output.status);
            if exit_code == 0 {
                json!({
                    "output": cleaned,
                    "exit_code": exit_code,
                })
            } else {
                // Nonzero exit is a failed tool call, not a success:
                // carrying `error` makes the registry envelope mark
                // `is_error: true` (aligned with every other tool's
                // failure shape) while `output` stays attached for
                // the model. Evidence counters downstream rely on
                // this flag and must never count a failed command
                // as successful work.
                json!({
                    "output": cleaned,
                    "exit_code": exit_code,
                    "error": format!("command exited with code {exit_code}"),
                })
            }
        }
        Ok(Err(error)) => fg_error(format!("Command execution failed: {error}"), 126),
        Err(_) => fg_error(
            format!("Command timed out after {effective_timeout} seconds"),
            124,
        ),
    }
}

fn shell_program() -> (String, &'static str) {
    #[cfg(windows)]
    {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".to_string());
        (comspec, "/C")
    }
    #[cfg(not(windows))]
    {
        let shell = std::env::var("SHELL")
            .ok()
            .filter(|shell| !shell.trim().is_empty())
            .unwrap_or_else(|| "/bin/sh".to_string());
        (shell, "-c")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_ansi_sequences() {
        assert_eq!(strip_ansi("\u{1b}[31mred\u{1b}[0m plain"), "red plain");
        assert_eq!(
            strip_ansi("a\u{1b}]8;;http://x\u{7}link\u{1b}]8;;\u{7}"),
            "alink"
        );
        assert_eq!(strip_ansi("no escapes"), "no escapes");
    }
}
