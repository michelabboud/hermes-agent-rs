//! Wave 11.3 CLI tail verbs: `hooks`, `verify`, `skin`, `console`,
//! `clipboard`, `journey`, and `prompt-size`.
//!
//! Each verb ports its upstream Python CLI body (read in
//! `/home/michel/projects/hermes-agent/hermes_cli/` +
//! `agent/shell_hooks.py` + `agent/verify/` + `agent/learning_graph.py`)
//! onto the Rust seams that already exist (profile `config.yaml` via
//! `hermes_yaml`, `hermes-skills` discovery, `hermes-context` prompt
//! assembly, the TUI skin files under `<profile>/skins/`). Every verb
//! below is real end-to-end over those seams, or refuses by name with
//! the build-standard line; nothing here fakes a result.
//!
//! Integration contract (the integration stage wires `main.rs`):
//! add `mod cli_tails_b;`, `Command` variants carrying the `*Args`
//! structs below, dispatch arms calling the `run_*` entrypoints,
//! `KNOWN_TOP_LEVEL_COMMANDS` entries (`hooks`, `verify`, `skin`,
//! `console`, `clipboard`, `journey`, `learning`, `memory-graph`,
//! `prompt-size`), and `KNOWN_SUBVERBS` entries for `hooks`
//! (list/ls/test/revoke/remove/rm/doctor/enable/disable), `skin`
//! (list/use/set), `clipboard` (image/read/write), and `journey`
//! (list/delete/edit).
//!
//! Deliberate safety deviations from upstream, all named in output:
//! `hooks test` validates without executing unless `--execute` is
//! passed (upstream executes unconditionally); a malformed
//! shell-hooks allowlist refuses writes instead of being overwritten
//! with an empty skeleton; skin names that are not a single path
//! component are refused.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::io::{BufRead, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use clap::{Args, Subcommand};

/// One honest-refusal line in the build-standard long-tail format
/// (root helper, reused so every refusal reads identically).
fn tails_refusal(cmd: &str, verb: &str, reason: &str) -> String {
    crate::longtail_unavailable(cmd, verb, reason)
}

/// Current UTC second (snapshot-style stamps, approvals, manifests).
fn tails_now_epoch() -> i64 {
    crate::longtail_now_epoch()
}

/// `2026-12-10T01:23:45Z` for an epoch second (upstream ISO-Z shape).
fn iso_z_from_epoch(secs: i64) -> String {
    match jiff::Timestamp::from_second(secs) {
        Ok(ts) => ts
            .to_zoned_datetime(jiff::tz::TimeZone::UTC)
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            .to_string(),
        Err(_) => String::new(),
    }
}

/// ISO-Z now (allowlist `approved_at`, manifest `updatedAt`).
fn iso_z_now() -> String {
    iso_z_from_epoch(tails_now_epoch())
}

/// `YYYY-MM-DD` for an epoch second (journey timeline dates).
pub(crate) fn iso_date_from_epoch(secs: i64) -> String {
    match jiff::Timestamp::from_second(secs) {
        Ok(ts) => ts
            .to_zoned_datetime(jiff::tz::TimeZone::UTC)
            .strftime("%Y-%m-%d")
            .to_string(),
        Err(_) => String::new(),
    }
}

/// Write `bytes` to `path` via a same-directory temp file + rename,
/// so readers never see a truncated file. On Unix the temp file gets
/// `mode` (allowlist and config writes are owner-only upstream).
fn atomic_write_bytes(path: &Path, bytes: &[u8], mode: u32) -> Result<(), String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let dir = parent.unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let base = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_owned());
    let tmp = dir.join(format!(".{base}.tmp.{}", std::process::id()));
    let write_result = (|| -> Result<(), String> {
        std::fs::write(&tmp, bytes).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(mode));
        }
        #[cfg(not(unix))]
        let _ = mode;
        std::fs::rename(&tmp, path).map_err(|e| format!("cannot write {}: {e}", path.display()))
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write_result
}

/// Write `text` atomically with owner-only mode (config-shaped files).
fn atomic_write_text(path: &Path, text: &str) -> Result<(), String> {
    atomic_write_bytes(path, text.as_bytes(), 0o600)
}

/// Read and parse `<home>/config.yaml` to a JSON value. Shared with
/// the `doctor --ack` posture: missing/empty reads as `{}`, a parse
/// error or a non-mapping document refuses by name (nothing written
/// by callers). The caller owns any mutation + atomic write-back.
fn read_profile_config_value(home: &Path) -> Result<serde_json::Value, String> {
    let config_path = home.join("config.yaml");
    match std::fs::read_to_string(&config_path) {
        Ok(text) if !text.trim().is_empty() => {
            let value = hermes_yaml::parse_yaml_to_value(&text).map_err(|e| {
                format!(
                    "cannot read {}: {e}; nothing was changed",
                    config_path.display()
                )
            })?;
            if value.is_null() {
                Ok(serde_json::json!({}))
            } else if value.is_object() {
                Ok(value)
            } else {
                Err(format!(
                    "cannot read {}: not a mapping; nothing was changed",
                    config_path.display()
                ))
            }
        }
        Ok(_) => Ok(serde_json::json!({})),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(serde_json::json!({})),
        Err(e) => Err(format!(
            "cannot read {}: {e}; nothing was changed",
            config_path.display()
        )),
    }
}

/// Split a user-supplied command line into tokens with POSIX `shlex`
/// semantics (upstream `_subprocess_compat.split_command_line` on
/// POSIX is exactly `shlex.split(line)`): single quotes are literal,
/// double quotes group with backslash escaping the next character,
/// and a backslash outside quotes escapes the next character.
/// Raises on an unbalanced quote. Mid-token quotes concatenate,
/// matching shlex (`a"b"c` is one token `abc`).
fn split_command_line(line: &str) -> Result<Vec<String>, String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\'' => {
                has_token = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => current.push(c),
                        None => return Err("No closing quotation".to_owned()),
                    }
                }
            }
            '"' => {
                has_token = true;
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(escaped) => current.push(escaped),
                            None => return Err("No closing quotation".to_owned()),
                        },
                        Some(c) => current.push(c),
                        None => return Err("No closing quotation".to_owned()),
                    }
                }
            }
            '\\' => {
                has_token = true;
                match chars.next() {
                    Some(escaped) => current.push(escaped),
                    None => current.push('\\'),
                }
            }
            c if c.is_whitespace() => {
                if has_token {
                    tokens.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            c => {
                has_token = true;
                current.push(c);
            }
        }
    }
    if has_token {
        tokens.push(current);
    }
    Ok(tokens)
}

/// Executable lookup over an explicit PATH directory list (no shell):
/// the first `dir/name` that exists as a file (and, on Unix, carries
/// any execute bit). Production callers pass the process `PATH`;
/// tests pass a TempDir bin directory with fake tools.
fn resolve_on_path(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    if name.contains(std::path::MAIN_SEPARATOR) {
        let candidate = PathBuf::from(name);
        return file_is_executable(&candidate).then_some(candidate);
    }
    dirs.iter()
        .map(|dir| dir.join(name))
        .find(|candidate| file_is_executable(candidate))
}

/// True when `path` is a regular file the user can execute (Unix) or
/// merely exists (other platforms; PATHEXT handling is out of scope
/// for the Linux/macOS tool set this module spawns).
fn file_is_executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        path.metadata()
            .map(|m| m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// PATH directories from an `OsString` (production: the process
/// `PATH` env value, split the platform way). Empty components mean
/// the current directory, per PATH convention.
fn path_dirs_from(path_var: Option<&OsStr>) -> Vec<PathBuf> {
    match path_var {
        Some(value) => std::env::split_paths(value).collect(),
        None => Vec::new(),
    }
}

/// Production PATH directories (the one environment read the tool
/// spawns need; upstream resolves clipboard tools the same way).
fn process_path_dirs() -> Vec<PathBuf> {
    path_dirs_from(std::env::var_os("PATH").as_deref())
}

/// Outcome of one bounded tool spawn (no shell): exit code (when the
/// child exited), captured streams, timeout/spawn failure flags.
struct ToolRun {
    exit_code: Option<i32>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    timed_out: bool,
    spawn_error: Option<String>,
}

/// Spawn `argv` directly (never through a shell), feed `stdin_data`
/// on stdin when given, capture stdout/stderr, and kill the child at
/// `timeout`. Reader threads report over channels; after exit/kill a
/// short grace collects them, so a grandchild holding a pipe cannot
/// hang the caller (its late bytes are dropped, like upstream's
/// timeout drain). The stdin writer is detached: a child that exits
/// early closes the pipe and the writer ends with a broken-pipe error.
fn run_tool(
    argv: &[OsString],
    stdin_data: Option<&[u8]>,
    timeout: Duration,
    cwd: Option<&Path>,
) -> ToolRun {
    let (child, out_rx, err_rx) = match spawn_piped(argv, stdin_data, cwd) {
        Ok(spawned) => spawned,
        Err(error) => {
            return ToolRun {
                exit_code: None,
                stdout: Vec::new(),
                stderr: Vec::new(),
                timed_out: false,
                spawn_error: Some(error),
            };
        }
    };
    let (exit_code, timed_out) = wait_child_bounded(child, timeout);
    let grace = Instant::now() + Duration::from_secs(2);
    let collect = |rx: &mpsc::Receiver<Vec<u8>>| -> Vec<u8> {
        let remaining = grace.saturating_duration_since(Instant::now());
        rx.recv_timeout(remaining).unwrap_or_default()
    };
    let stdout = collect(&out_rx);
    let stderr = collect(&err_rx);
    ToolRun {
        exit_code,
        stdout,
        stderr,
        timed_out,
        spawn_error: None,
    }
}

/// Spawn with piped stdin/stdout/stderr and detached IO threads.
/// Returns the child plus result channels for the two output pipes.
/// A spawned child plus channels delivering its stdout/stderr bytes.
type SpawnedPiped = (Child, mpsc::Receiver<Vec<u8>>, mpsc::Receiver<Vec<u8>>);

fn spawn_piped(
    argv: &[OsString],
    stdin_data: Option<&[u8]>,
    cwd: Option<&Path>,
) -> Result<SpawnedPiped, String> {
    let mut command = Command::new(&argv[0]);
    command
        .args(&argv[1..])
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = cwd {
        command.current_dir(dir);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        command.process_group(0);
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("cannot run {}: {e}", argv[0].to_string_lossy()))?;
    if let Some(data) = stdin_data {
        let mut stdin = child.stdin.take().expect("stdin piped");
        let payload = data.to_vec();
        std::thread::spawn(move || {
            let _ = stdin.write_all(&payload);
            let _ = stdin.flush();
        });
    }
    let mut stdout_pipe = child.stdout.take().expect("stdout piped");
    let (out_tx, out_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        let _ = out_tx.send(buf);
    });
    let mut stderr_pipe = child.stderr.take().expect("stderr piped");
    let (err_tx, err_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stderr_pipe.read_to_end(&mut buf);
        let _ = err_tx.send(buf);
    });
    Ok((child, out_rx, err_rx))
}

/// Poll `child` until it exits or `timeout` elapses (then kill it).
/// Returns `(exit_code, timed_out)`.
fn wait_child_bounded(mut child: Child, timeout: Duration) -> (Option<i32>, bool) {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return (status.code(), false),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return (None, true);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return (None, false),
        }
    }
}

/// Poll `child` for up to `timeout`; `Some(status)` once it exits
/// (reaped by the poll). Never blocks past the deadline.
fn wait_child_poll(child: &mut Child, timeout: Duration) -> Option<std::process::ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return None,
        }
    }
}

/// Descendant pids of `root` (excluding `root`) via `/proc` ppid
/// links, breadth-first. Empty when `/proc` is unavailable (non-
/// Linux Unix): teardown then covers the direct child only.
#[cfg(unix)]
fn proc_descendants(root: u32) -> Vec<u32> {
    let mut ppid_of: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name.to_str().and_then(|text| text.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        // comm may contain spaces/parens: fields after the LAST ") "
        // are state, ppid, pgrp, ….
        let Some(rest) = stat.rsplit(") ").next() else {
            continue;
        };
        let mut fields = rest.split_whitespace();
        let _state = fields.next();
        let ppid = fields.next().and_then(|text| text.parse::<u32>().ok());
        if let Some(ppid) = ppid {
            ppid_of.insert(pid, ppid);
        }
    }
    let mut descendants = Vec::new();
    let mut frontier = vec![root];
    while let Some(parent) = frontier.pop() {
        for (pid, ppid) in &ppid_of {
            if *ppid == parent && !descendants.contains(pid) {
                descendants.push(*pid);
                frontier.push(*pid);
            }
        }
    }
    descendants
}

/// SIGKILL one arbitrary pid via the external `kill` binary with a
/// POSITIVE pid argument (this host's procps `kill` silently
/// ignores `-<pgid>` group form from exec — verified by probe —
/// while the positive form works). Bounded: a stuck `kill` process
/// is itself killed. Best-effort; failures are ignored.
#[cfg(unix)]
fn kill_pid_bounded(pid: u32) {
    let spawned = Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if let Ok(mut kill_child) = spawned
        && wait_child_poll(&mut kill_child, Duration::from_secs(2)).is_none()
    {
        let _ = kill_child.kill();
        let _ = wait_child_poll(&mut kill_child, Duration::from_secs(1));
    }
}

/// Tear down a `process_group(0)` child together with everything it
/// spawned (verify `start` servers): SIGKILL every descendant pid
/// (positive-pid `kill`, see [`kill_pid_bounded`]), then the direct
/// child via std, then reap with bounded polls — this function
/// never blocks indefinitely on a child that refuses to die.
fn kill_process_group(child: &mut Child) {
    #[cfg(unix)]
    {
        for pid in proc_descendants(child.id()) {
            kill_pid_bounded(pid);
        }
    }
    let _ = child.kill();
    if wait_child_poll(child, Duration::from_secs(3)).is_none() {
        // Direct SIGKILL normally reaps instantly; a second kill +
        // short poll covers a child that was mid-exec. After that,
        // give up rather than hang the caller on an unkillable
        // (D-state) child.
        let _ = child.kill();
        let _ = wait_child_poll(child, Duration::from_secs(1));
    }
}

/// Hook `matcher` evaluation subset. Upstream compiles the matcher
/// as a Python regex and requires a *full* match against the tool
/// name (`agent/shell_hooks._ToolMatcherMixin.matches_tool`). This
/// build has no regex engine on its direct dependency line, so it
/// evaluates the glob-shaped subset of that syntax — literals,
/// `|` alternation of literals, `.*` (any run), `.` (any single
/// character), `\x` escapes, and edge `^`/`$` anchors — with the
/// same full-match meaning. Anything else (character classes,
/// groups, other quantifiers, class escapes such as `\d`) is
/// reported as unsupported by [`matcher_glob_problem`] and evaluated
/// as literal equality, mirroring upstream's invalid-regex fallback.
fn matcher_glob_problem(pattern: &str) -> Option<String> {
    for alternative in pattern.split('|') {
        let chars: Vec<char> = alternative.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            match chars[i] {
                '\\' => {
                    let next = chars.get(i + 1).copied();
                    match next {
                        Some(c) if !c.is_ascii_alphanumeric() => i += 2,
                        Some(c) => {
                            return Some(format!(
                                "escape \\{c} is not evaluated by this build's matcher"
                            ));
                        }
                        None => return Some("trailing backslash".to_owned()),
                    }
                }
                '[' | ']' | '(' | ')' | '{' | '}' | '+' | '?' => {
                    return Some(format!(
                        "construct {:?} is not evaluated by this build's matcher",
                        chars[i]
                    ));
                }
                '*' => {
                    let prev_is_dot = i > 0 && chars[i - 1] == '.';
                    if !prev_is_dot {
                        return Some(
                            "bare * quantifier is not evaluated by this build's matcher".to_owned(),
                        );
                    }
                    i += 1;
                }
                _ => i += 1,
            }
        }
    }
    None
}

/// Translate one supported matcher alternative to a glob pattern
/// (`*` = any run, `?` = any single character, rest literal).
fn matcher_alternative_to_glob(alternative: &str) -> String {
    let trimmed = alternative
        .strip_prefix('^')
        .unwrap_or(alternative)
        .strip_suffix('$')
        .unwrap_or(alternative.strip_prefix('^').unwrap_or(alternative));
    let mut glob = String::new();
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                if let Some(escaped) = chars.next() {
                    glob.push(escaped);
                }
            }
            '.' if chars.peek() == Some(&'*') => {
                chars.next();
                glob.push('*');
            }
            '.' => glob.push('?'),
            other => glob.push(other),
        }
    }
    glob
}

/// Classic wildcard match (`*` any run, `?` any single char).
fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut p, mut t) = (0usize, 0usize);
    let (mut star, mut star_t) = (usize::MAX, 0usize);
    while t < txt.len() {
        if p < pat.len() && (pat[p] == '?' || pat[p] == txt[t]) {
            p += 1;
            t += 1;
        } else if p < pat.len() && pat[p] == '*' {
            star = p;
            star_t = t;
            p += 1;
        } else if star != usize::MAX {
            p = star + 1;
            star_t += 1;
            t = star_t;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }
    p == pat.len()
}

/// Does `matcher` match `tool_name` under the subset above?
/// `None` matcher matches every tool; `None` tool name never matches
/// a present matcher (both upstream semantics).
fn matcher_matches(matcher: Option<&str>, tool_name: Option<&str>) -> bool {
    let Some(pattern) = matcher else {
        return true;
    };
    let Some(tool) = tool_name else {
        return false;
    };
    if matcher_glob_problem(pattern).is_some() {
        return tool == pattern;
    }
    pattern
        .split('|')
        .any(|alternative| glob_match(&matcher_alternative_to_glob(alternative), tool))
}

// ---- CLI argument structs (integration wires these into `Command`) ----

/// `hermes hooks` flags (upstream `subcommands/hooks.py`): list /
/// test one event / revoke allowlist entries / doctor, plus the
/// build's explicit `enable` allowlist grant (upstream grants
/// consent only via launch prompts or `--accept-hooks`).
#[derive(Args, Debug, Default)]
pub struct HooksArgs {
    #[command(subcommand)]
    pub command: Option<HooksCommand>,
}

#[derive(Subcommand, Debug)]
pub enum HooksCommand {
    /// List configured hooks with matcher, timeout, consent status
    #[command(alias = "ls")]
    List,
    /// Validate hooks for `<event>` without executing them
    /// (`--execute` runs them against a synthetic payload, upstream
    /// `hooks test` behavior)
    Test(HooksTestArgs),
    /// Remove a command's allowlist entries (disables the hook)
    #[command(alias = "remove", alias = "rm", alias = "disable")]
    Revoke(HooksRevokeArgs),
    /// Allowlist one configured hook so it may fire (`enable`)
    Enable(HooksEnableArgs),
    /// Check each configured hook: exec bit, allowlist, mtime drift
    Doctor,
}

#[derive(Args, Debug)]
pub struct HooksTestArgs {
    /// Hook event name (e.g. pre_tool_call, pre_llm_call, subagent_stop)
    #[arg(value_name = "EVENT")]
    pub event: String,
    /// Only consider hooks whose matcher matches this tool name
    #[arg(long = "for-tool", value_name = "TOOL")]
    pub for_tool: Option<String>,
    /// Path to a JSON file merged into the synthetic payload
    #[arg(long = "payload-file", value_name = "PATH")]
    pub payload_file: Option<String>,
    /// Actually execute the hooks (default: validate only, run nothing)
    #[arg(
        long = "execute",
        help = "execute the hooks against the synthetic payload (default: dry validation only)"
    )]
    pub execute: bool,
}

#[derive(Args, Debug)]
pub struct HooksRevokeArgs {
    /// The exact command string to revoke (as declared in config.yaml)
    #[arg(value_name = "COMMAND")]
    pub command: String,
}

#[derive(Args, Debug)]
pub struct HooksEnableArgs {
    /// Hook event name the configured entry belongs to
    #[arg(value_name = "EVENT")]
    pub event: String,
    /// The exact configured command string to allowlist
    #[arg(value_name = "COMMAND")]
    pub command: String,
}

/// `hermes verify` flags (upstream `subcommands/verify.py`): project
/// is the positional root; phases run bootstrap → build → test →
/// start + readiness poll unless narrowed.
#[derive(Args, Debug, Default)]
pub struct VerifyArgs {
    /// Project root to verify (default: current directory)
    #[arg(value_name = "PATH")]
    pub path: Option<String>,
    /// Only detect and print the recipe as JSON; run nothing
    #[arg(long = "detect-only")]
    pub detect_only: bool,
    /// Save the recipe as .hermes/environment.json in the project
    #[arg(long = "save")]
    pub save: bool,
    /// Run command phases but skip starting the app / readiness poll
    #[arg(long = "skip-start")]
    pub skip_start: bool,
    /// Run only the given phase(s); repeatable
    #[arg(
        long = "phase",
        value_name = "PHASE",
        value_parser = ["bootstrap", "build", "test", "start"]
    )]
    pub phase: Vec<String>,
    /// Override the port used for the readiness poll
    #[arg(long = "port", value_name = "PORT")]
    pub port: Option<u16>,
    /// Per-phase timeout in seconds (default: 600)
    #[arg(long = "timeout", value_name = "SECS")]
    pub timeout: Option<f64>,
    /// Readiness poll timeout in seconds (default: 60)
    #[arg(long = "ready-timeout", value_name = "SECS")]
    pub ready_timeout: Option<f64>,
    /// Emit a machine-readable JSON result
    #[arg(long = "json")]
    pub json: bool,
}

/// `hermes skin` flags (upstream `subcommands/skin.py`): list /
/// use / set one color of a skin in place.
#[derive(Args, Debug, Default)]
pub struct SkinArgs {
    #[command(subcommand)]
    pub command: Option<SkinCommand>,
}

#[derive(Subcommand, Debug)]
pub enum SkinCommand {
    /// List available skins
    List,
    /// Switch the active skin (persists `display.skin`)
    Use(SkinUseArgs),
    /// Set one color of a skin (forks a built-in on first tweak)
    Set(SkinSetArgs),
}

#[derive(Args, Debug)]
pub struct SkinUseArgs {
    /// Skin name (built-in or a `<profile>/skins/<name>.yaml` file stem)
    #[arg(value_name = "NAME")]
    pub name: String,
}

#[derive(Args, Debug)]
pub struct SkinSetArgs {
    /// Color key (e.g. ui_tool, ui_accent, background)
    #[arg(value_name = "KEY")]
    pub key: String,
    /// Hex color (#rrggbb)
    #[arg(value_name = "VALUE")]
    pub value: String,
    /// Target a specific skin instead of the active one
    #[arg(long = "skin", value_name = "NAME")]
    pub skin: Option<String>,
}

/// `hermes console` flags (upstream takes none: the curated REPL
/// itself is the surface).
#[derive(Args, Debug, Default)]
pub struct ConsoleArgs {}

/// `hermes clipboard` flags (upstream `subcommands/clipboard.py`
/// is `image` only; `read`/`write` port the text helpers in
/// `hermes_cli/clipboard.py` that the CLI/TUI already use).
#[derive(Args, Debug)]
pub struct ClipboardArgs {
    #[command(subcommand)]
    pub command: ClipboardCommand,
}

#[derive(Subcommand, Debug)]
pub enum ClipboardCommand {
    /// Write the clipboard image to --out (overwritten)
    Image(ClipboardImageArgs),
    /// Print the clipboard text to stdout
    Read(ClipboardTextArgs),
    /// Copy TEXT to the clipboard
    Write(ClipboardWriteArgs),
}

#[derive(Args, Debug)]
pub struct ClipboardImageArgs {
    /// File to write (overwritten; kept intact on any failure)
    #[arg(long = "out", value_name = "PATH")]
    pub out: String,
    /// Print one JSON object on stdout
    #[arg(long = "json")]
    pub json: bool,
}

#[derive(Args, Debug, Default)]
pub struct ClipboardTextArgs {
    /// Print one JSON object on stdout instead of the text
    #[arg(long = "json")]
    pub json: bool,
}

#[derive(Args, Debug)]
pub struct ClipboardWriteArgs {
    /// Text to copy (words joined with single spaces)
    #[arg(value_name = "TEXT", num_args = 1..)]
    pub text: Vec<String>,
    /// Print one JSON object on stdout
    #[arg(long = "json")]
    pub json: bool,
}

/// `hermes journey` flags (upstream `hermes_cli/journey.py`
/// `register_cli`): bare shows the timeline; sub-verbs list /
/// delete / edit learned nodes.
#[derive(Args, Debug, Default)]
pub struct JourneyArgs {
    /// Render the timeline built up to this point (0=oldest, 1=now)
    #[arg(long = "reveal", value_name = "0..1")]
    pub reveal: Option<f64>,
    /// Animate the build-up on a TTY (42 frames, Esc exits);
    /// non-TTY output prints the final static frame
    #[arg(long = "play", help = "animate the build-up (TTY only)")]
    pub play: bool,
    /// Animation frame rate for --play (default 12, bounded 1–60)
    #[arg(long = "fps", value_name = "N")]
    pub fps: Option<u32>,
    /// Accepted; the plain-text render is width-independent
    #[arg(long = "width", value_name = "COLS")]
    pub width: Option<u32>,
    /// Accepted; the plain-text render is height-independent
    #[arg(long = "height", value_name = "ROWS")]
    pub height: Option<u32>,
    /// Accepted; this build never emits color on this verb
    #[arg(long = "no-color")]
    pub no_color: bool,
    /// Accepted; this build never emits color on this verb
    #[arg(long = "force-color", hide = true)]
    pub force_color: bool,
    /// Print the raw graph payload as JSON and exit
    #[arg(long = "json")]
    pub json: bool,
    #[command(subcommand)]
    pub command: Option<JourneyCommand>,
}

#[derive(Subcommand, Debug)]
pub enum JourneyCommand {
    /// List node ids (for delete/edit)
    List,
    /// Delete a learned skill or memory by node id
    Delete(JourneyNodeArgs),
    /// Edit a learned skill or memory by node id
    Edit(JourneyNodeArgs),
}

#[derive(Args, Debug)]
pub struct JourneyNodeArgs {
    /// Node id as printed by `journey list`
    #[arg(value_name = "NODE")]
    pub node: String,
    /// Skip the confirmation prompt (delete only)
    #[arg(short = 'y', long = "yes")]
    pub yes: bool,
}

/// `hermes prompt-size` flags (upstream `subcommands/prompt_size.py`).
#[derive(Args, Debug)]
pub struct PromptSizeArgs {
    /// Platform to simulate (only the cli composition is available
    /// in this build; other platforms are named in the output)
    #[arg(long = "platform", value_name = "PLATFORM", default_value = "cli")]
    pub platform: String,
    /// Emit the breakdown as JSON
    #[arg(long = "json")]
    pub json: bool,
}

impl Default for PromptSizeArgs {
    fn default() -> Self {
        Self {
            platform: "cli".to_owned(),
            json: false,
        }
    }
}

// ---- hooks: config parse (upstream `agent/shell_hooks.py`) ----

/// Every hook event name upstream registers
/// (`hermes_cli/plugins.py` `VALID_HOOKS`).
const VALID_HOOKS: &[&str] = &[
    "pre_tool_call",
    "on_tool_start",
    "post_tool_call",
    "transform_terminal_output",
    "transform_tool_result",
    "transform_llm_output",
    "pre_llm_call",
    "post_llm_call",
    "on_stream_start",
    "on_stream_delta",
    "on_stream_end",
    "on_interim_message",
    "pre_verify",
    "pre_api_request",
    "post_api_request",
    "api_request_error",
    "pre_auxiliary_call",
    "post_auxiliary_call",
    "transform_api_error_classification",
    "on_session_start",
    "on_session_end",
    "on_session_finalize",
    "on_session_reset",
    "on_session_delete",
    "on_session_open",
    "on_skill_lifecycle",
    "subagent_start",
    "subagent_stop",
    "pre_gateway_dispatch",
    "post_gateway_admission",
    "agent_loop_stopped",
    "pre_approval_request",
    "post_approval_response",
    "on_human_input_request",
    "on_human_input_resolved",
    "on_session_prompt",
    "on_session_prompt_settled",
    "on_room_member_activity",
    "pre_transcription",
    "kanban_task_claimed",
    "kanban_task_completed",
    "kanban_task_blocked",
    "on_kanban_worker_spawned",
    "on_kanban_worker_exited",
    "on_kanban_worker_stale_claim",
    "on_kanban_task_updated",
    "on_kanban_dispatch_tick",
    "gateway_platform_event",
    "pre_command",
    "post_compaction",
    "post_curator_run",
];

/// Events whose shell-hook directive has no channel upstream
/// (`SHELL_UNSUPPORTED_HOOKS`): configured entries are refused
/// loudly in `list`, never silently dropped.
const SHELL_UNSUPPORTED_HOOKS: &[&str] = &["transform_api_error_classification"];

/// Events a `matcher`/`fail_closed` can apply to (upstream
/// `_TOOL_EVENTS` / `_BLOCKING_EVENTS` in `agent/shell_hooks.py`).
const HOOK_TOOL_EVENTS: &[&str] = &["pre_tool_call", "on_tool_start", "post_tool_call"];
const HOOK_BLOCKING_EVENTS: &[&str] = &["pre_tool_call"];

/// Upstream timeout defaults/clamps (`DEFAULT_TIMEOUT_SECONDS`,
/// `MAX_TIMEOUT_SECONDS`).
const HOOK_DEFAULT_TIMEOUT: i64 = 60;
const HOOK_MAX_TIMEOUT: i64 = 300;

/// One parsed `hooks:` config entry (upstream `ShellHookSpec`).
#[derive(Debug, Clone, PartialEq)]
struct ShellHookSpec {
    event: String,
    command: String,
    matcher: Option<String>,
    timeout: i64,
    fail_closed: bool,
}

/// Parse the `hooks:` block of a profile config value into specs
/// plus human-readable warnings for every dropped or adjusted entry
/// (upstream warns-and-skips malformed entries; this build surfaces
/// the same warnings as lines instead of log records).
fn parse_hooks_config(config: &serde_json::Value) -> (Vec<ShellHookSpec>, Vec<String>) {
    let mut specs = Vec::new();
    let mut warnings = Vec::new();
    let Some(hooks) = config.get("hooks") else {
        return (specs, warnings);
    };
    let Some(hooks) = hooks.as_object() else {
        warnings.push("warning: hooks must be a mapping of event to entries; ignoring".to_owned());
        return (specs, warnings);
    };
    let mut events: Vec<&String> = hooks.keys().collect();
    events.sort();
    for event_name in events {
        if event_name == "output_spill" || event_name == "outbound" {
            continue; // reserved non-event sub-sections upstream
        }
        let entries = &hooks[event_name];
        if SHELL_UNSUPPORTED_HOOKS.contains(&event_name.as_str()) {
            warnings.push(format!(
                "warning: hook event {event_name:?} is Python-plugin-only: shell hooks cannot return its directive, so these entries are refused rather than silently ignored"
            ));
            continue;
        }
        if !VALID_HOOKS.contains(&event_name.as_str()) {
            warnings.push(format!(
                "warning: unknown hook event {event_name:?} in hooks: config (valid events: {})",
                sorted_valid_hooks().join(", ")
            ));
            continue;
        }
        if entries.is_null() {
            continue;
        }
        let Some(list) = entries.as_array() else {
            warnings.push(format!(
                "warning: hooks.{event_name} must be a list of hook definitions; ignoring"
            ));
            continue;
        };
        for (index, raw) in list.iter().enumerate() {
            if let Some(spec) = parse_hook_entry(event_name, index, raw, &mut warnings) {
                specs.push(spec);
            }
        }
    }
    (specs, warnings)
}

/// `VALID_HOOKS` sorted for the unknown-event message (upstream
/// prints `', '.join(sorted(VALID_HOOKS))`).
fn sorted_valid_hooks() -> Vec<&'static str> {
    let mut names: Vec<&str> = VALID_HOOKS.to_vec();
    names.sort();
    names
}

/// Parse one `hooks.<event>[i]` entry (upstream
/// `_parse_single_entry`: command required, matcher only on tool
/// events, timeout defaulted/clamped, `fail_closed` only on
/// blocking events; adjustments warn, malformed drops).
fn parse_hook_entry(
    event: &str,
    index: usize,
    raw: &serde_json::Value,
    warnings: &mut Vec<String>,
) -> Option<ShellHookSpec> {
    let prefix = format!("warning: hooks.{event}[{index}]");
    let Some(map) = raw.as_object() else {
        warnings.push(format!(
            "{prefix} must be a mapping with a 'command' key; ignoring"
        ));
        return None;
    };
    let command = map
        .get("command")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let Some(command) = command else {
        warnings.push(format!(
            "{prefix} is missing a non-empty 'command' field; ignoring"
        ));
        return None;
    };
    let mut matcher = match map.get("matcher") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(text)) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(_) => {
            warnings.push(format!("{prefix}.matcher must be a string; ignoring"));
            None
        }
    };
    if matcher.is_some() && !HOOK_TOOL_EVENTS.contains(&event) {
        warnings.push(format!(
            "{prefix}.matcher={:?} will be ignored at runtime — the matcher field is only honored for pre_tool_call / on_tool_start / post_tool_call. The hook will fire on every {event} event.",
            matcher.as_deref().unwrap_or("")
        ));
        matcher = None;
    }
    let mut timeout = HOOK_DEFAULT_TIMEOUT;
    if let Some(raw_timeout) = map.get("timeout") {
        match raw_timeout.as_i64() {
            Some(value) if (1..=HOOK_MAX_TIMEOUT).contains(&value) => timeout = value,
            Some(value) if value > HOOK_MAX_TIMEOUT => {
                warnings.push(format!(
                    "{prefix}.timeout={value}s exceeds max {HOOK_MAX_TIMEOUT}s; clamping"
                ));
                timeout = HOOK_MAX_TIMEOUT;
            }
            _ => {
                warnings.push(format!(
                    "{prefix}.timeout must be an int >= 1; using default {HOOK_DEFAULT_TIMEOUT}s"
                ));
            }
        }
    }
    let mut fail_closed = map
        .get("fail_closed")
        .or_else(|| map.get("failClosed"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if fail_closed && !HOOK_BLOCKING_EVENTS.contains(&event) {
        warnings.push(format!(
            "{prefix}.fail_closed=true will be ignored at runtime — fail_closed only applies to blocking-capable events ({}). The hook will fail open on {event} like any other hook.",
            HOOK_BLOCKING_EVENTS.join(", ")
        ));
        fail_closed = false;
    }
    Some(ShellHookSpec {
        event: event.to_owned(),
        command: command.to_owned(),
        matcher,
        timeout,
        fail_closed,
    })
}

/// Per-profile shell-hook allowlist file name (upstream
/// `ALLOWLIST_FILENAME` in `agent/shell_hooks.py`).
const ALLOWLIST_FILENAME: &str = "shell-hooks-allowlist.json";

/// One allowlist approval record (upstream entry shape).
#[derive(Debug, Clone, PartialEq)]
struct AllowlistEntry {
    event: String,
    command: String,
    approved_at: Option<String>,
    script_mtime_at_approval: Option<String>,
}

/// Read `<home>/shell-hooks-allowlist.json` as `(entries, readable)`.
/// Missing file reads as empty+readable (nothing approved yet);
/// malformed JSON or a non-list `approvals` reads as unreadable so
/// writers can refuse instead of clobbering (upstream's skeleton
/// fallback would lose the other approvals on the next write).
fn read_allowlist(home: &Path) -> (Vec<AllowlistEntry>, bool) {
    let path = home.join(ALLOWLIST_FILENAME);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return (Vec::new(), true),
        Err(_) => return (Vec::new(), false),
    };
    let value: serde_json::Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(_) => return (Vec::new(), false),
    };
    let Some(approvals) = value.get("approvals").and_then(|v| v.as_array()) else {
        return (Vec::new(), false);
    };
    let mut entries = Vec::new();
    for raw in approvals {
        let (Some(event), Some(command)) = (
            raw.get("event").and_then(|v| v.as_str()),
            raw.get("command").and_then(|v| v.as_str()),
        ) else {
            continue;
        };
        entries.push(AllowlistEntry {
            event: event.to_owned(),
            command: command.to_owned(),
            approved_at: raw
                .get("approved_at")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
            script_mtime_at_approval: raw
                .get("script_mtime_at_approval")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
        });
    }
    (entries, true)
}

/// Persist the allowlist atomically with owner-only mode (upstream
/// `atomic_json_write(..., mode=0o600)`).
fn write_allowlist(home: &Path, entries: &[AllowlistEntry]) -> Result<(), String> {
    let approvals: Vec<serde_json::Value> = entries
        .iter()
        .map(|entry| {
            let mut map = serde_json::json!({
                "event": entry.event,
                "command": entry.command,
            });
            if let Some(at) = &entry.approved_at {
                map["approved_at"] = serde_json::json!(at);
            }
            if let Some(mtime) = &entry.script_mtime_at_approval {
                map["script_mtime_at_approval"] = serde_json::json!(mtime);
            }
            map
        })
        .collect();
    let body = serde_json::json!({ "approvals": approvals });
    let rendered = serde_json::to_string_pretty(&body)
        .map_err(|e| format!("cannot serialize allowlist: {e}"))?;
    atomic_write_text(&home.join(ALLOWLIST_FILENAME), &rendered)
}

/// The allowlist record for one `(event, command)` pair, if any.
fn allowlist_entry<'a>(
    entries: &'a [AllowlistEntry],
    event: &str,
    command: &str,
) -> Option<&'a AllowlistEntry> {
    entries
        .iter()
        .find(|entry| entry.event == event && entry.command == command)
}

/// Script extensions upstream prefers when resolving which token of
/// a hook command names the script (`_SCRIPT_EXTENSIONS`).
const HOOK_SCRIPT_EXTENSIONS: &[&str] = &[
    ".sh", ".bash", ".zsh", ".fish", ".py", ".pyw", ".rb", ".pl", ".lua", ".js", ".mjs", ".cjs",
    ".ts",
];

/// The token of `command` upstream treats as the script path: first
/// token with a script extension, else first path-like token, else
/// the first token (`_command_script_path`).
fn hook_script_token(command: &str) -> String {
    let parts = split_command_line(command).unwrap_or_else(|_| vec![command.to_owned()]);
    let parts = if parts.is_empty() {
        vec![command.to_owned()]
    } else {
        parts
    };
    let lower = |token: &str| token.to_lowercase();
    parts
        .iter()
        .find(|token| {
            HOOK_SCRIPT_EXTENSIONS
                .iter()
                .any(|ext| lower(token).ends_with(ext))
        })
        .or_else(|| {
            parts
                .iter()
                .find(|token| token.contains('/') || token.starts_with('~'))
        })
        .or_else(|| parts.first())
        .cloned()
        .unwrap_or_else(|| command.to_owned())
}

/// Expand a leading `~/` against `home_dir` (the only home the
/// production paths pass; tests inject their TempDir home there).
fn expand_tilde(path: &str, home_dir: &Path) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        home_dir.join(rest)
    } else if path == "~" {
        home_dir.to_path_buf()
    } else {
        PathBuf::from(path)
    }
}

/// ISO-Z mtime of a hook command's script, or `None` when the script
/// cannot be stat'ed (upstream `script_mtime_iso`).
fn hook_script_mtime_iso(command: &str, home_dir: &Path) -> Option<String> {
    let token = hook_script_token(command);
    let path = expand_tilde(&token, home_dir);
    let modified = std::fs::metadata(&path).ok()?.modified().ok()?;
    let secs = modified
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs() as i64;
    Some(iso_z_from_epoch(secs))
}

/// Runnable-as-configured check (upstream `script_is_executable`):
/// a bare script needs the execute bit; an interpreter-prefixed
/// command (`python3 script.py`) needs only a readable script.
fn hook_script_is_executable(command: &str, home_dir: &Path, path_dirs: &[PathBuf]) -> bool {
    let token = hook_script_token(command);
    let script_path = expand_tilde(&token, home_dir);
    if !script_path.is_file() {
        return false;
    }
    let argv = split_command_line(command).unwrap_or_default();
    let bare = argv.first().is_some_and(|first| first == &token);
    if bare {
        file_is_executable(&script_path)
    } else {
        // Interpreter-prefixed: script readable + interpreter resolvable.
        let interpreter_ok = argv
            .first()
            .and_then(|first| resolve_on_path(first, path_dirs))
            .is_some();
        interpreter_ok && std::fs::File::open(&script_path).is_ok()
    }
}

/// `(drift, mtime_at_approval, mtime_now)` for an approved hook:
/// `Some(true)` when the script changed since approval (upstream
/// `_mtime_drift` in `hermes_cli/hooks.py`).
fn hook_mtime_drift(
    command: &str,
    entry: &AllowlistEntry,
    home_dir: &Path,
) -> (Option<bool>, Option<String>, Option<String>) {
    let mtime_now = hook_script_mtime_iso(command, home_dir);
    let mtime_at = entry.script_mtime_at_approval.clone();
    match (&mtime_at, &mtime_now) {
        (Some(at), Some(now)) => {
            if now > at {
                (Some(true), mtime_at, mtime_now)
            } else if now == at {
                (Some(false), mtime_at, mtime_now)
            } else {
                (None, mtime_at, mtime_now)
            }
        }
        _ => (None, mtime_at, mtime_now),
    }
}

/// Outbound webhook target count under `hooks.outbound` (upstream
/// `agent/outbound_webhooks.iter_configured_targets`). This build
/// reports the count only; target URLs/labels are not rendered.
fn outbound_webhook_count(config: &serde_json::Value) -> usize {
    config
        .get("hooks")
        .and_then(|hooks| hooks.get("outbound"))
        .and_then(|outbound| outbound.as_array())
        .map(|targets| targets.len())
        .unwrap_or(0)
}

/// `hermes hooks list` lines (upstream `_cmd_list` in
/// `hermes_cli/hooks.py`, shell-hooks half): grouped by event with
/// matcher, timeout, and consent status, plus drift warnings.
/// Parse warnings print first so a malformed entry is never
/// silently invisible.
fn hooks_list_lines(home: &Path, config: &serde_json::Value, warnings: &[String]) -> Vec<String> {
    let (specs, _) = parse_hooks_config(config);
    let (entries, readable) = read_allowlist(home);
    let outbound = outbound_webhook_count(config);
    let mut lines: Vec<String> = warnings.to_vec();
    if !readable {
        lines.push(format!(
            "warning: {} is unreadable or malformed; consent status below may be incomplete",
            home.join(ALLOWLIST_FILENAME).display()
        ));
    }
    if specs.is_empty() && outbound == 0 {
        lines.push(
            "No shell hooks or outbound webhooks configured in ~/.hermes/config.yaml.".to_owned(),
        );
        lines.push("See `hermes hooks --help` for the config schema.".to_owned());
        return lines;
    }
    if specs.is_empty() {
        lines.push("No shell hooks configured in ~/.hermes/config.yaml.".to_owned());
    } else {
        let mut by_event: BTreeMap<&str, Vec<&ShellHookSpec>> = BTreeMap::new();
        for spec in &specs {
            by_event.entry(spec.event.as_str()).or_default().push(spec);
        }
        lines.push(format!("Configured shell hooks ({} total):", specs.len()));
        lines.push(String::new());
        for (event, event_specs) in &by_event {
            lines.push(format!("  [{event}]"));
            for spec in event_specs {
                let entry = allowlist_entry(&entries, &spec.event, &spec.command);
                let status = if entry.is_some() {
                    "✓ allowed"
                } else {
                    "✗ not allowlisted"
                };
                let matcher_part = spec
                    .matcher
                    .as_deref()
                    .map(|matcher| format!(" matcher={matcher:?}"))
                    .unwrap_or_default();
                lines.push(format!(
                    "    - {}{} (timeout={}s, {status})",
                    spec.command, matcher_part, spec.timeout
                ));
                if let Some(entry) = entry {
                    if let Some(approved_at) = &entry.approved_at {
                        lines.push(format!("      approved_at: {approved_at}"));
                    }
                    let (drift, mtime_at, mtime_now) = hook_mtime_drift(&spec.command, entry, home);
                    if drift == Some(true) {
                        lines.push(format!(
                            "      ⚠ script modified since approval (was {}, now {}) — run `hermes hooks doctor` to re-validate",
                            mtime_at.as_deref().unwrap_or("?"),
                            mtime_now.as_deref().unwrap_or("?")
                        ));
                    }
                }
            }
            lines.push(String::new());
        }
    }
    if outbound > 0 {
        lines.push(format!(
            "Configured outbound webhooks ({outbound} total; details are not shown in this build)."
        ));
    }
    lines
}

/// Synthetic payload kwargs per event for `hooks test` / `doctor`
/// (upstream `_DEFAULT_PAYLOADS` subset: the tool/session/llm events;
/// api-request events use the generic fallback in this build).
fn hook_default_payload(event: &str) -> serde_json::Value {
    match event {
        "pre_tool_call" | "on_tool_start" => serde_json::json!({
            "tool_name": "terminal", "args": {"command": "echo hello"},
            "session_id": "test-session", "task_id": "test-task", "tool_call_id": "test-call",
        }),
        "post_tool_call" => serde_json::json!({
            "tool_name": "terminal", "args": {"command": "echo hello"},
            "session_id": "test-session", "task_id": "test-task", "tool_call_id": "test-call",
            "result": "{\"output\": \"hello\"}", "duration_ms": 42,
        }),
        "pre_llm_call" => serde_json::json!({
            "session_id": "test-session", "user_message": "What is the weather?",
            "conversation_history": [], "is_first_turn": true, "model": "gpt-4", "platform": "cli",
        }),
        "post_llm_call" => serde_json::json!({
            "session_id": "test-session", "model": "gpt-4", "platform": "cli",
        }),
        "pre_verify" => serde_json::json!({
            "session_id": "test-session", "platform": "cli", "model": "gpt-4", "coding": true,
            "attempt": 0, "final_response": "All done — the change is applied.",
            "changed_paths": ["src/app.tsx"],
        }),
        "on_session_start" | "on_session_finalize" | "on_session_reset" => {
            serde_json::json!({ "session_id": "test-session" })
        }
        "on_session_open" => serde_json::json!({
            "session_id": "test-session", "platform": "cli", "reason": "create",
        }),
        "on_session_end" => serde_json::json!({
            "session_id": "test-session", "task_id": "test-task", "turn_id": "test-turn",
            "completed": true, "failed": false, "interrupted": false,
            "turn_exit_reason": "text_response(stop)", "model": "gpt-4", "platform": "cli",
        }),
        "on_session_delete" => serde_json::json!({
            "session_id": "test-session", "reason": "delete", "profile": "default",
        }),
        "subagent_stop" => serde_json::json!({
            "parent_session_id": "parent-sess", "child_role": null,
            "child_summary": "Synthetic summary for hooks test", "child_status": "completed",
            "tool_call_history": [{
                "tool_name": "write_file",
                "tool_input": {"argument_keys": ["content", "path"], "targets": {"path": "notes/report.txt"}},
                "input_bytes": 128, "output_bytes": 32, "status": "ok",
            }],
            "duration_ms": 1234,
        }),
        _ => serde_json::json!({ "session_id": "test-session" }),
    }
}

/// Serialize the stdin wire payload for one firing (upstream
/// `_serialize_payload` + `_payload_fields`): top-level
/// `tool_name`/`tool_input`/`session_id`/`cwd`/`profile` + `extra`
/// holding everything else; `parent_session_id` folds into
/// `session_id` when no explicit session id is present.
fn hook_wire_payload(
    event: &str,
    kwargs: &serde_json::Value,
    profile_name: &str,
) -> serde_json::Value {
    let get_str = |key: &str| kwargs.get(key).and_then(|v| v.as_str()).map(str::to_owned);
    let session_id = get_str("session_id")
        .or_else(|| get_str("parent_session_id"))
        .unwrap_or_default();
    let mut extra = serde_json::Map::new();
    if let Some(map) = kwargs.as_object() {
        for (key, value) in map {
            if !matches!(
                key.as_str(),
                "tool_name" | "args" | "session_id" | "parent_session_id"
            ) {
                // `kanban_task_id` rides upstream's extra via
                // delegation context; no task context exists on this
                // CLI surface, so it is simply absent here.
                extra.insert(key.clone(), value.clone());
            }
        }
    }
    let cwd = std::env::current_dir()
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    serde_json::json!({
        "hook_event_name": event,
        "tool_name": kwargs.get("tool_name").cloned().unwrap_or(serde_json::Value::Null),
        "tool_input": kwargs.get("args").filter(|v| v.is_object()).cloned().unwrap_or(serde_json::Value::Null),
        "session_id": session_id,
        "cwd": cwd,
        "profile": profile_name,
        "extra": extra,
    })
}

/// Translate a hook's stdout JSON into the Hermes wire directive
/// (upstream `_parse_response` subset): `pre_tool_call` block /
/// modify / approve dialects, `pre_verify` continue, `pre_llm_call`
/// block, `context` everywhere. `None` when the hook contributed
/// nothing parseable.
fn parse_hook_response(event: &str, stdout: &str) -> Option<serde_json::Value> {
    let data: serde_json::Value = serde_json::from_str(stdout.trim()).ok()?;
    let map = data.as_object()?;
    let block_message = |primary: Option<&serde_json::Value>| -> String {
        primary
            .and_then(|v| v.as_str())
            .filter(|text| !text.is_empty())
            .unwrap_or("Blocked by shell hook.")
            .to_owned()
    };
    let parse_context =
        |map: &serde_json::Map<String, serde_json::Value>| -> Option<serde_json::Value> {
            map.get("context")
                .filter(|value| value.as_str().is_some_and(|text| !text.trim().is_empty()))
                .map(|value| serde_json::json!({ "context": value }))
        };
    match event {
        "pre_tool_call" => {
            for (verb_key, primary_key, secondary_key, payload_key) in [
                ("action", "message", "reason", "args"),
                ("decision", "reason", "message", "tool_input"),
            ] {
                if map.get(verb_key).and_then(|v| v.as_str()) == Some("block") {
                    return Some(serde_json::json!({
                        "action": "block",
                        "message": block_message(map.get(primary_key).or_else(|| map.get(secondary_key))),
                    }));
                }
                if map.get(verb_key).and_then(|v| v.as_str()) == Some("modify")
                    && map.get(payload_key).is_some_and(|v| v.is_object())
                {
                    return Some(serde_json::json!({
                        "action": "modify",
                        "args": map.get(payload_key).cloned().unwrap_or(serde_json::Value::Null),
                    }));
                }
            }
            if map.get("action").and_then(|v| v.as_str()) == Some("approve") {
                let mut directive = serde_json::json!({ "action": "approve" });
                for key in ["message", "rule_key"] {
                    if let Some(text) = map.get(key).and_then(|v| v.as_str()) {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            directive[key] = serde_json::json!(trimmed);
                        }
                    }
                }
                return Some(directive);
            }
            None
        }
        "pre_verify" => {
            let action = map
                .get("action")
                .or_else(|| map.get("decision"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_lowercase();
            let message = map
                .get("message")
                .or_else(|| map.get("reason"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if matches!(action.as_str(), "continue" | "block") && !message.is_empty() {
                return Some(serde_json::json!({
                    "action": "continue",
                    "message": message,
                }));
            }
            None
        }
        "pre_llm_call" => {
            for verb_key in ["action", "decision"] {
                if map.get(verb_key).and_then(|v| v.as_str()) == Some("block") {
                    return Some(serde_json::json!({
                        "action": "block",
                        "message": block_message(map.get("message").or_else(|| map.get("reason"))),
                    }));
                }
            }
            parse_context(map)
        }
        _ => parse_context(map),
    }
}

/// Fire one hook once through the production-shaped path (upstream
/// `run_once`): split the command (never a shell), feed the wire
/// payload on stdin, bound by the spec timeout, then evaluate the
/// result into a directive. Returns display lines + a problem flag.
fn hook_run_once_lines(
    spec: &ShellHookSpec,
    kwargs: &serde_json::Value,
    profile_name: &str,
    path_dirs: &[PathBuf],
) -> (Vec<String>, bool) {
    let started = Instant::now();
    let argv: Vec<OsString> = match split_command_line(&spec.command) {
        Ok(parts) if !parts.is_empty() => parts.into_iter().map(OsString::from).collect(),
        Ok(_) => {
            return (vec!["      ✗ error: empty command".to_owned()], true);
        }
        Err(e) => {
            return (
                vec![format!(
                    "      ✗ error: command {:?} cannot be parsed: {e}",
                    spec.command
                )],
                true,
            );
        }
    };
    // Resolve argv[0] against PATH when it is a bare name; an
    // absolute/relative path is spawned as written.
    let argv0 = argv[0].to_string_lossy().into_owned();
    let resolved: Vec<OsString> = if argv0.contains(std::path::MAIN_SEPARATOR) {
        argv.clone()
    } else {
        match resolve_on_path(&argv0, path_dirs) {
            Some(path) => {
                let mut replaced = vec![path.into_os_string()];
                replaced.extend(argv[1..].iter().cloned());
                replaced
            }
            None => argv.clone(),
        }
    };
    let payload = hook_wire_payload(&spec.event, kwargs, profile_name);
    let stdin_json = serde_json::to_string(&payload).unwrap_or_default();
    let run = run_tool(
        &resolved,
        Some(stdin_json.as_bytes()),
        Duration::from_secs(spec.timeout.max(1) as u64),
        None,
    );
    let elapsed = started.elapsed().as_secs_f64();
    let mut lines = Vec::new();
    let mut problem = false;
    if let Some(error) = &run.spawn_error {
        problem = true;
        lines.push(format!("      ✗ error: {error}"));
    } else if run.timed_out {
        problem = true;
        lines.push(format!(
            "      ✗ timed out after {elapsed:.3}s (timeout={}s)",
            spec.timeout
        ));
    } else {
        lines.push(format!(
            "      exit={}  elapsed={elapsed:.3}s",
            run.exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "?".to_owned())
        ));
        for (label, bytes) in [("stdout", &run.stdout), ("stderr", &run.stderr)] {
            let text = String::from_utf8_lossy(bytes);
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                let shown: String = trimmed.chars().take(400).collect();
                let shown = if trimmed.chars().count() > 400 {
                    format!("{shown}...")
                } else {
                    shown
                };
                lines.push(format!("      {label}: {shown}"));
            }
        }
    }
    // Parsed directive (upstream prints it even on failure so a
    // failing hook's decision is visible).
    let stdout_text = String::from_utf8_lossy(&run.stdout).into_owned();
    let blocking = HOOK_BLOCKING_EVENTS.contains(&spec.event.as_str());
    let fail_closed = spec.fail_closed && blocking;
    let mut directive = if run.spawn_error.is_some() || run.timed_out {
        None
    } else {
        parse_hook_response(&spec.event, &stdout_text)
    };
    if directive.is_none()
        && fail_closed
        && (run.spawn_error.is_some()
            || run.timed_out
            || run.exit_code == Some(2)
            || run.exit_code.is_some_and(|code| code != 0))
    {
        let reason = if run.timed_out {
            format!("timed out after {}s", spec.timeout)
        } else if let Some(error) = &run.spawn_error {
            error.clone()
        } else if run.exit_code == Some(2) {
            String::from_utf8_lossy(&run.stderr)
                .trim()
                .chars()
                .take(400)
                .collect::<String>()
        } else {
            format!("hook exited {:?} with no directive", run.exit_code)
        };
        let message = if reason.trim().is_empty() {
            "Blocked by shell hook.".to_owned()
        } else {
            format!("hook {} failed closed: {reason}", spec.command)
        };
        directive = Some(serde_json::json!({ "action": "block", "message": message }));
    } else if directive.is_none() && fail_closed && run.exit_code == Some(2) {
        directive = Some(serde_json::json!({
            "action": "block",
            "message": "Blocked by shell hook.",
        }));
    }
    match &directive {
        Some(value) => lines.push(format!("      parsed (Hermes wire shape): {value}")),
        None => lines
            .push("      parsed: <none — hook contributed nothing to the dispatcher>".to_owned()),
    }
    if run.exit_code.is_some_and(|code| code != 0) && !run.timed_out && run.spawn_error.is_none() {
        problem = true;
    }
    (lines, problem)
}

/// Dry validation of one hook spec for `hooks test` (default mode):
/// command parses, script is runnable as configured, matcher subset
/// is evaluated, timeout is in range. Executes nothing. Returns
/// `(lines, problem)`.
fn hook_validate_lines(
    spec: &ShellHookSpec,
    home: &Path,
    path_dirs: &[PathBuf],
) -> (Vec<String>, bool) {
    let mut lines = Vec::new();
    let mut problem = false;
    match split_command_line(&spec.command) {
        Ok(parts) if parts.is_empty() => {
            problem = true;
            lines.push("      ✗ command is empty".to_owned());
        }
        Ok(_) => lines.push("      ✓ command parses".to_owned()),
        Err(e) => {
            problem = true;
            lines.push(format!("      ✗ command cannot be parsed: {e}"));
        }
    }
    if hook_script_is_executable(&spec.command, home, path_dirs) {
        lines.push("      ✓ script exists and is runnable as configured".to_owned());
    } else {
        problem = true;
        lines.push(
            "      ✗ script missing or not executable (chmod +x the file, or fix the path)"
                .to_owned(),
        );
    }
    if let Some(matcher) = &spec.matcher {
        match matcher_glob_problem(matcher) {
            Some(why) => {
                lines.push(format!(
                    "      ⚠ matcher {matcher:?} will be treated as a literal: {why}"
                ));
            }
            None => lines.push(format!(
                "      ✓ matcher {matcher:?} (timeout={}s)",
                spec.timeout
            )),
        }
    } else {
        lines.push(format!("      ✓ timeout={}s", spec.timeout));
    }
    (lines, problem)
}

/// `hermes hooks test <event>` core: dry validation by default,
/// real execution only with `execute` (the explicit gate this build
/// adds; upstream executes unconditionally). Returns display lines
/// plus the process exit code (1 on any validation/execution
/// problem or unknown event; upstream printed and exited 0 there).
fn hooks_test_core(
    home: &Path,
    profile_name: &str,
    config: &serde_json::Value,
    args: &HooksTestArgs,
    path_dirs: &[PathBuf],
) -> (Vec<String>, ExitCode) {
    let event = args.event.as_str();
    if !VALID_HOOKS.contains(&event) {
        return (
            vec![
                format!("Unknown event: {event:?}"),
                format!("Valid events: {}", sorted_valid_hooks().join(", ")),
            ],
            ExitCode::FAILURE,
        );
    }
    // Synthetic kwargs merged with --for-tool and --payload-file.
    let mut payload = hook_default_payload(event);
    if let Some(for_tool) = &args.for_tool
        && let Some(map) = payload.as_object_mut()
    {
        map.insert("tool_name".to_owned(), serde_json::json!(for_tool));
    }
    if let Some(payload_file) = &args.payload_file {
        match std::fs::read_to_string(payload_file) {
            Ok(text) => {
                let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
                match serde_json::from_str::<serde_json::Value>(text) {
                    Ok(custom) if custom.is_object() => {
                        if let (Some(target), Some(extra)) =
                            (payload.as_object_mut(), custom.as_object())
                        {
                            for (key, value) in extra {
                                target.insert(key.clone(), value.clone());
                            }
                        }
                    }
                    Ok(_) => {
                        return (
                            vec![format!(
                                "Warning: {payload_file} is not a JSON object; ignoring"
                            )],
                            ExitCode::FAILURE,
                        );
                    }
                    Err(e) => {
                        return (
                            vec![format!("Error reading payload file: {e}")],
                            ExitCode::FAILURE,
                        );
                    }
                }
            }
            Err(e) => {
                return (
                    vec![format!("Error reading payload file: {e}")],
                    ExitCode::FAILURE,
                );
            }
        }
    }
    let (specs, _) = parse_hooks_config(config);
    let mut matched: Vec<&ShellHookSpec> = specs.iter().filter(|s| s.event == event).collect();
    if let Some(for_tool) = &args.for_tool {
        matched.retain(|spec| {
            !HOOK_TOOL_EVENTS.contains(&spec.event.as_str())
                || matcher_matches(spec.matcher.as_deref(), Some(for_tool))
        });
    }
    if matched.is_empty() {
        let mut lines = vec![format!("No shell hooks configured for event: {event}")];
        if let Some(for_tool) = &args.for_tool {
            lines.push(format!("(with matcher filter --for-tool={for_tool})"));
        }
        return (lines, ExitCode::SUCCESS);
    }
    let mut lines = vec![
        format!("Firing {} hook(s) for event '{event}':", matched.len()),
        String::new(),
    ];
    let mut any_problem = false;
    for spec in matched {
        lines.push(format!("  → {}", spec.command));
        let (spec_lines, problem) = if args.execute {
            hook_run_once_lines(spec, &payload, profile_name, path_dirs)
        } else {
            let (validation, problem) = hook_validate_lines(spec, home, path_dirs);
            let mut out = validation;
            out.push(
                "      dry-run: not executed (pass --execute to run this hook against the synthetic payload)"
                    .to_owned(),
            );
            (out, problem)
        };
        any_problem |= problem;
        lines.extend(spec_lines);
        lines.push(String::new());
    }
    (
        lines,
        if any_problem {
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        },
    )
}

/// `hermes hooks doctor` core (upstream `_doctor_one` subset):
/// exec bit, allowlist, mtime drift, config validity. The synthetic
/// smoke run executes ONLY for an already-allowlisted, executable
/// hook — upstream's gate, kept: doctor never executes a hook the
/// user has not approved.
fn hooks_doctor_core(
    home: &Path,
    profile_name: &str,
    config: &serde_json::Value,
    path_dirs: &[PathBuf],
) -> (Vec<String>, ExitCode) {
    let (specs, warnings) = parse_hooks_config(config);
    let mut lines: Vec<String> = warnings.to_vec();
    if specs.is_empty() {
        lines.push("No shell hooks configured — nothing to check.".to_owned());
        return (lines, ExitCode::SUCCESS);
    }
    lines.push(format!(
        "Checking {} configured shell hook(s)...",
        specs.len()
    ));
    lines.push(String::new());
    let (entries, _readable) = read_allowlist(home);
    let mut problems = 0usize;
    for spec in &specs {
        lines.push(format!("  [{}] {}", spec.event, spec.command));
        if hook_script_is_executable(&spec.command, home, path_dirs) {
            lines.push("      ✓ script exists and is executable".to_owned());
        } else {
            problems += 1;
            lines.push(
                "      ✗ script missing or not executable (chmod +x the file, or fix the path)"
                    .to_owned(),
            );
        }
        let entry = allowlist_entry(&entries, &spec.event, &spec.command);
        match entry {
            Some(entry) => {
                lines.push(format!(
                    "      ✓ allowlisted (approved {})",
                    entry.approved_at.as_deref().unwrap_or("?")
                ));
                if entry.script_mtime_at_approval.is_some() {
                    let (drift, mtime_at, mtime_now) = hook_mtime_drift(&spec.command, entry, home);
                    if drift == Some(true) {
                        problems += 1;
                        lines.push(format!(
                            "      ⚠ script modified since approval (was {}, now {}) — review changes, then `hermes hooks revoke` + re-approve to refresh",
                            mtime_at.as_deref().unwrap_or("?"),
                            mtime_now.as_deref().unwrap_or("?")
                        ));
                    } else if drift == Some(false) {
                        lines.push("      ✓ script unchanged since approval".to_string());
                    }
                }
            }
            None => {
                problems += 1;
                lines.push(
                    "      ✗ not allowlisted — hook will NOT fire at runtime (run `hermes hooks enable <event> <command>` to approve it)"
                        .to_owned(),
                );
            }
        }
        if let Some(matcher) = &spec.matcher
            && let Some(why) = matcher_glob_problem(matcher)
        {
            lines.push(format!(
                "      ⚠ matcher {matcher:?} will be treated as a literal: {why}"
            ));
        }
        // Smoke test: only when already allowlisted (upstream gate).
        if entry.is_none() {
            lines.push(
                "      ℹ skipped JSON smoke test — not allowlisted yet. Approve the hook first (`hermes hooks enable <event> <command>`), then re-run `hermes hooks doctor`."
                    .to_owned(),
            );
        } else if hook_script_is_executable(&spec.command, home, path_dirs) {
            let payload = hook_default_payload(&spec.event);
            let (run_lines, _problem) =
                hook_run_once_lines(spec, &payload, profile_name, path_dirs);
            // Doctor reports the same verdicts upstream phrases,
            // derived from the run lines' first verdict line.
            let verdict = run_lines.first().cloned().unwrap_or_default();
            if verdict.contains("timed out") {
                problems += 1;
                lines.push(format!(
                    "      ✗ timed out on synthetic payload (timeout={}s)",
                    spec.timeout
                ));
            } else if verdict.contains("✗ error") {
                problems += 1;
                lines.push(format!("      ✗ {verdict}"));
            } else {
                lines.push(format!("      ℹ smoke run: {}", verdict.trim()));
            }
        }
        lines.push(String::new());
    }
    if problems > 0 {
        lines.push(format!(
            "{problems} issue(s) found. Fix before relying on these hooks."
        ));
        (lines, ExitCode::FAILURE)
    } else {
        lines.push("All shell hooks look healthy.".to_owned());
        (lines, ExitCode::SUCCESS)
    }
}

/// `hermes hooks revoke <command>` (upstream `_cmd_revoke`): remove
/// every allowlist entry for the exact command string. Refuses on a
/// malformed allowlist instead of overwriting it with a skeleton.
fn hooks_revoke_core(home: &Path, command: &str) -> (Vec<String>, ExitCode) {
    let (entries, readable) = read_allowlist(home);
    if !readable {
        return (
            vec![format!(
                "Cannot revoke: {} is unreadable or malformed; nothing was changed.",
                home.join(ALLOWLIST_FILENAME).display()
            )],
            ExitCode::FAILURE,
        );
    }
    let kept: Vec<AllowlistEntry> = entries
        .iter()
        .filter(|entry| entry.command != command)
        .cloned()
        .collect();
    let removed = entries.len() - kept.len();
    if removed == 0 {
        return (
            vec![format!("No allowlist entry found for command: {command}")],
            ExitCode::SUCCESS,
        );
    }
    match write_allowlist(home, &kept) {
        Ok(()) => (
            vec![
                format!("Removed {removed} allowlist entry/entries for: {command}"),
                "Note: a running gateway stops running it within about 30 seconds; other running processes keep it until they restart."
                    .to_owned(),
            ],
            ExitCode::SUCCESS,
        ),
        Err(e) => (vec![format!("Cannot revoke: {e}. Nothing was changed.")], ExitCode::FAILURE),
    }
}

/// `hermes hooks enable <event> <command>` (this build's explicit
/// consent grant; upstream records the same entry shape from its
/// TTY prompt / `--accept-hooks` path): the pair must be a
/// configured hook, then the allowlist gains/replaces its record
/// with `approved_at` + script mtime, written atomically 0600.
fn hooks_enable_core(
    home: &Path,
    config: &serde_json::Value,
    args: &HooksEnableArgs,
) -> (Vec<String>, ExitCode) {
    let (specs, _) = parse_hooks_config(config);
    let configured = specs
        .iter()
        .any(|spec| spec.event == args.event && spec.command == args.command);
    if !configured {
        return (
            vec![format!(
                "No configured hook for event {:?} with command {:?}; nothing was changed. (Configure it under `hooks:` in config.yaml first.)",
                args.event, args.command
            )],
            ExitCode::FAILURE,
        );
    }
    let (mut entries, readable) = read_allowlist(home);
    if !readable {
        return (
            vec![format!(
                "Cannot enable: {} is unreadable or malformed; nothing was changed.",
                home.join(ALLOWLIST_FILENAME).display()
            )],
            ExitCode::FAILURE,
        );
    }
    entries.retain(|entry| !(entry.event == args.event && entry.command == args.command));
    entries.push(AllowlistEntry {
        event: args.event.clone(),
        command: args.command.clone(),
        approved_at: Some(iso_z_now()),
        script_mtime_at_approval: hook_script_mtime_iso(&args.command, home),
    });
    match write_allowlist(home, &entries) {
        Ok(()) => (
            vec![format!(
                "Allowlisted {} hook: {} (a running gateway picks this up within about 30 seconds)",
                args.event, args.command
            )],
            ExitCode::SUCCESS,
        ),
        Err(e) => (
            vec![format!("Cannot enable hook: {e}. Nothing was changed.")],
            ExitCode::FAILURE,
        ),
    }
}

/// `hermes hooks` at the selected profile (integration entrypoint;
/// mirrors `run_backup` in `main.rs`).
pub fn run_hooks(profile: &str, args: HooksArgs) -> ExitCode {
    let paths = match crate::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_hooks_at_home_profile(&paths.profile_home, profile, args, &process_path_dirs())
}

/// `hermes hooks` over one profile home (tests drive this directly).
pub fn run_hooks_at_home(home: &Path, args: HooksArgs) -> ExitCode {
    run_hooks_at_home_profile(home, "default", args, &process_path_dirs())
}

/// Home + profile + PATH seam behind [`run_hooks_at_home`].
fn run_hooks_at_home_profile(
    home: &Path,
    profile_name: &str,
    args: HooksArgs,
    path_dirs: &[PathBuf],
) -> ExitCode {
    let config = match read_profile_config_value(home) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let (specs, warnings) = parse_hooks_config(&config);
    let _ = &specs; // cores re-parse; warnings flow to the verbs below
    match args.command {
        None => {
            println!("Usage: hermes hooks {{list|test|revoke|enable|doctor}}");
            println!("Run 'hermes hooks --help' for details.");
            ExitCode::SUCCESS
        }
        Some(HooksCommand::List) => {
            for line in hooks_list_lines(home, &config, &warnings) {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Some(HooksCommand::Test(test)) => {
            let (lines, code) = hooks_test_core(home, profile_name, &config, &test, path_dirs);
            for line in &lines {
                println!("{line}");
            }
            code
        }
        Some(HooksCommand::Revoke(revoke)) => {
            let (lines, code) = hooks_revoke_core(home, &revoke.command);
            for line in &lines {
                println!("{line}");
            }
            code
        }
        Some(HooksCommand::Enable(enable)) => {
            let (lines, code) = hooks_enable_core(home, &config, &enable);
            for line in &lines {
                println!("{line}");
            }
            code
        }
        Some(HooksCommand::Doctor) => {
            let (lines, code) = hooks_doctor_core(home, profile_name, &config, path_dirs);
            for line in &lines {
                println!("{line}");
            }
            code
        }
    }
}

// ---- verify: recipe detection + runner (upstream `agent/verify/`) ----

/// Default per-phase / readiness timeouts in seconds (upstream
/// `DEFAULT_PHASE_TIMEOUT` / `DEFAULT_READY_TIMEOUT`).
const VERIFY_DEFAULT_PHASE_TIMEOUT: f64 = 600.0;
const VERIFY_DEFAULT_READY_TIMEOUT: f64 = 60.0;
/// Output tail cap kept in results (upstream `_TAIL_CHARS`).
const VERIFY_TAIL_CHARS: usize = 2000;
/// Phase execution order (upstream `PHASE_ORDER`).
const VERIFY_PHASE_ORDER: [&str; 3] = ["bootstrap", "build", "test"];

/// A runnable verification recipe (upstream `Recipe`): command lists
/// are shell strings executed in the project root.
#[derive(Debug, Clone, PartialEq)]
struct VerifyRecipe {
    name: String,
    kind: String,
    bootstrap: Vec<String>,
    build: Vec<String>,
    test: Vec<String>,
    start: Option<String>,
    port: Option<u16>,
    readiness_path: String,
    evidence: Vec<String>,
}

impl VerifyRecipe {
    /// JSON shape emitted by `--detect-only` and saved in the
    /// manifest (upstream `Recipe.to_dict` keys verbatim).
    fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "name": self.name,
            "kind": self.kind,
            "bootstrap": self.bootstrap,
            "build": self.build,
            "test": self.test,
            "start": self.start,
            "port": self.port,
            "readinessPath": self.readiness_path,
            "evidence": self.evidence,
        })
    }

    /// Tolerant loader (upstream `Recipe.from_dict`): accepts the
    /// field names plus grok camelCase aliases; `None` without a
    /// usable `name`/`appLabel`.
    fn from_dict(raw: &serde_json::Value) -> Option<Self> {
        let map = raw.as_object()?;
        let name = map
            .get("name")
            .or_else(|| map.get("appLabel"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|text| !text.is_empty())?
            .to_owned();
        let kind = map
            .get("kind")
            .or_else(|| map.get("appKind"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or("unknown")
            .to_owned();
        let as_strings = |value: Option<&serde_json::Value>| -> Vec<String> {
            match value {
                Some(serde_json::Value::String(text)) => {
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        Vec::new()
                    } else {
                        vec![trimmed.to_owned()]
                    }
                }
                Some(serde_json::Value::Array(items)) => items
                    .iter()
                    .filter_map(|item| item.as_str())
                    .map(|text| text.trim().to_owned())
                    .filter(|text| !text.is_empty())
                    .collect(),
                _ => Vec::new(),
            }
        };
        let start = map
            .get("start")
            .or_else(|| map.get("startCommand"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned);
        let port = match map.get("port").or_else(|| map.get("startPort")) {
            Some(serde_json::Value::Number(number)) => number
                .as_u64()
                .filter(|value| *value > 0 && *value < 65536)
                .map(|value| value as u16),
            Some(serde_json::Value::String(text)) => {
                text.trim().parse::<u16>().ok().filter(|value| *value > 0)
            }
            _ => None,
        };
        let readiness_path = map
            .get("readinessPath")
            .or_else(|| map.get("readiness_path"))
            .and_then(|v| v.as_str())
            .filter(|text| text.starts_with('/'))
            .unwrap_or("/")
            .to_owned();
        Some(Self {
            name,
            kind,
            bootstrap: as_strings(map.get("bootstrap").or_else(|| map.get("installCommands"))),
            build: as_strings(map.get("build").or_else(|| map.get("buildCommands"))),
            test: as_strings(map.get("test").or_else(|| map.get("testCommands"))),
            start,
            port,
            readiness_path,
            evidence: as_strings(map.get("evidence")),
        })
    }

    /// Commands for one phase name (`bootstrap`/`build`/`test`).
    fn phase_commands(&self, phase: &str) -> &[String] {
        match phase {
            "bootstrap" => &self.bootstrap,
            "build" => &self.build,
            "test" => &self.test,
            _ => &[],
        }
    }
}

/// Manifest path `<root>/.hermes/environment.json` (upstream
/// `manifest_path`).
fn verify_manifest_path(root: &Path) -> PathBuf {
    root.join(".hermes").join("environment.json")
}

/// Load the saved manifest recipe; any read/parse/shape problem
/// degrades to `None` (fresh detection), mirroring upstream
/// `load_manifest`. Accepts `{version, recipe}` and bare recipes.
fn verify_load_manifest(root: &Path) -> Option<VerifyRecipe> {
    let text = std::fs::read_to_string(verify_manifest_path(root)).ok()?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let inner = value.get("recipe").unwrap_or(&value);
    VerifyRecipe::from_dict(inner)
}

/// Persist `recipe` in the versioned wrapper shape (upstream
/// `save_manifest`, `MANIFEST_VERSION = 1`).
fn verify_save_manifest(root: &Path, recipe: &VerifyRecipe) -> Result<PathBuf, String> {
    let path = verify_manifest_path(root);
    let payload = serde_json::json!({
        "version": 1,
        "recipe": recipe.to_dict(),
        "updatedAt": iso_z_now(),
    });
    let rendered = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("cannot serialize manifest: {e}"))?;
    atomic_write_text(&path, &format!("{rendered}\n"))?;
    Ok(path)
}

/// Saved manifest wins over fresh detection (upstream
/// `load_or_detect`); returns `(recipe, source)`.
fn verify_load_or_detect(root: &Path) -> (Option<VerifyRecipe>, &'static str) {
    match verify_load_manifest(root) {
        Some(recipe) => (Some(recipe), "manifest"),
        None => (verify_detect_recipe(root), "detected"),
    }
}

/// Read a text file under `root` (utf-8-sig tolerant), `None` when
/// unreadable (upstream `_read_text`).
fn verify_read_text(root: &Path, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(root.join(name)).ok()?;
    Some(text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned())
}

/// First of `names` present under `root` (upstream `_first_existing`).
fn verify_first_existing<'a>(root: &Path, names: &[&'a str]) -> Option<&'a str> {
    names.iter().copied().find(|name| root.join(name).exists())
}

/// Strip, drop empties, keep first-occurrence order (upstream `_dedupe`).
fn verify_dedupe(values: impl IntoIterator<Item = Option<String>>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for value in values.into_iter().flatten() {
        let trimmed = value.trim().to_owned();
        if !trimmed.is_empty() && !out.contains(&trimmed) {
            out.push(trimmed);
        }
    }
    out
}

/// Lockfile → package manager, first present wins (upstream
/// `_LOCKFILE_MANAGERS` order).
const VERIFY_LOCKFILE_MANAGERS: &[(&str, &str)] = &[
    ("pnpm-lock.yaml", "pnpm"),
    ("bun.lock", "bun"),
    ("bun.lockb", "bun"),
    ("yarn.lock", "yarn"),
    ("package-lock.json", "npm"),
    ("uv.lock", "uv"),
    ("poetry.lock", "poetry"),
    ("Pipfile.lock", "pipenv"),
];

/// Lockfile-based package-manager detection (upstream
/// `detect_package_manager`).
fn verify_detect_package_manager(root: &Path) -> Option<&'static str> {
    VERIFY_LOCKFILE_MANAGERS
        .iter()
        .find(|(file, _)| root.join(file).exists())
        .map(|(_, manager)| *manager)
}

/// Port inference from a start command (`--port N`, `-p N`, or
/// `PORT=N`; upstream `_infer_port_from_command`).
fn verify_infer_port(command: Option<&str>) -> Option<u16> {
    let command = command?;
    let find_after = |marker: &str| -> Option<u16> {
        let start = command.find(marker)? + marker.len();
        let digits: String = command[start..]
            .chars()
            .skip_while(|c| c.is_whitespace())
            .take_while(|c| c.is_ascii_digit())
            .collect();
        let port: u16 = digits.parse().ok()?;
        (port >= 10).then_some(port)
    };
    find_after("--port")
        .or_else(|| find_after("-p "))
        .or_else(|| find_after("PORT="))
}

/// Node recipe from `package.json` (upstream `_detect_node_recipe`):
/// framework by first-declared dependency, scripts via the detected
/// package manager's runner.
fn verify_detect_node_recipe(root: PathBuf, pkg: &serde_json::Value) -> VerifyRecipe {
    let scripts = pkg
        .get("scripts")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let script_text = |name: &str| -> Option<String> {
        scripts
            .get(name)
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .filter(|text| !text.trim().is_empty())
    };
    let mut deps: Vec<String> = Vec::new();
    for section in ["dependencies", "devDependencies"] {
        if let Some(map) = pkg.get(section).and_then(|v| v.as_object()) {
            deps.extend(map.keys().cloned());
        }
    }
    let has_dep = |name: &str| deps.iter().any(|dep| dep == name);
    let (kind, label, default_port): (&str, &str, Option<u16>) = [
        (vec!["next"], "nextjs", "Next.js", 3000u16),
        (vec!["@sveltejs/kit"], "sveltekit", "SvelteKit", 5173),
        (vec!["astro"], "astro", "Astro", 4321),
        (
            vec!["@remix-run/dev", "@remix-run/react"],
            "remix",
            "Remix",
            3000,
        ),
        (vec!["react-scripts"], "cra", "Create React App", 3000),
        (vec!["vite"], "vite", "Vite", 5173),
    ]
    .into_iter()
    .find(|(names, _, _, _)| names.iter().any(|name| has_dep(name)))
    .map(|(_, kind, label, port)| (kind, label, Some(port)))
    .unwrap_or(("node", "Node.js app", None));
    let manager = verify_detect_package_manager(&root);
    let runner = |entry: &str| -> String {
        match manager {
            Some("pnpm") => format!("pnpm {entry}"),
            Some("bun") => format!("bun run {entry}"),
            Some("yarn") => format!("yarn {entry}"),
            _ => format!("npm run {entry}"),
        }
    };
    let runners = |names: &[&str]| -> Vec<String> {
        verify_dedupe(
            names
                .iter()
                .filter(|name| script_text(name).is_some())
                .map(|name| Some(runner(name))),
        )
    };
    let start_script = ["dev", "start"]
        .into_iter()
        .find(|name| script_text(name).is_some());
    let evidence = verify_dedupe([
        Some("Detected package.json".to_owned()),
        manager.map(|name| format!("Package manager: {name}")),
        Some(format!(
            "Scripts: {}",
            if scripts.is_empty() {
                "(none)".to_owned()
            } else {
                scripts.keys().cloned().collect::<Vec<_>>().join(", ")
            }
        )),
    ]);
    VerifyRecipe {
        name: label.to_owned(),
        kind: kind.to_owned(),
        bootstrap: vec![match manager {
            Some("pnpm") => "pnpm install".to_owned(),
            Some("bun") => "bun install".to_owned(),
            Some("yarn") => "yarn install".to_owned(),
            _ => "npm install".to_owned(),
        }],
        build: runners(&["build", "typecheck"]),
        test: runners(&["test", "check", "lint"]),
        start: start_script.map(runner),
        port: start_script
            .and_then(|name| verify_infer_port(script_text(name).as_deref()).or(default_port)),
        readiness_path: "/".to_owned(),
        evidence,
    }
}

/// Python recipe (upstream `_detect_python_recipe`): Django →
/// FastAPI/uvicorn → Flask → generic, by manifest/deps present.
fn verify_detect_python_recipe(root: &Path) -> Option<VerifyRecipe> {
    let pyproject = verify_read_text(root, "pyproject.toml");
    let requirements = verify_read_text(root, "requirements.txt");
    let manage_py = root.join("manage.py").exists();
    let has_setup_py = root.join("setup.py").exists();
    if pyproject.is_none() && requirements.is_none() && !manage_py && !has_setup_py {
        return None;
    }
    let lower = format!(
        "{}\n{}",
        pyproject.as_deref().unwrap_or(""),
        requirements.as_deref().unwrap_or("")
    )
    .to_lowercase();
    let install = match verify_detect_package_manager(root) {
        Some("uv") => "uv sync".to_owned(),
        Some("poetry") => "poetry install".to_owned(),
        Some("pipenv") => "pipenv install".to_owned(),
        _ => {
            if pyproject.is_some() && requirements.is_none() {
                "pip install -e .".to_owned()
            } else {
                "pip install -r requirements.txt".to_owned()
            }
        }
    };
    let pytest_or_empty: Vec<String> = if root.join("tests").exists() {
        vec!["pytest".to_owned()]
    } else {
        Vec::new()
    };
    let base = |name: &str,
                kind: &str,
                test: Vec<String>,
                start: Option<String>,
                port: Option<u16>,
                evidence: Vec<String>|
     -> VerifyRecipe {
        VerifyRecipe {
            name: name.to_owned(),
            kind: kind.to_owned(),
            bootstrap: vec![install.clone()],
            build: Vec::new(),
            test,
            start,
            port,
            readiness_path: "/".to_owned(),
            evidence,
        }
    };
    if manage_py || lower.contains("django") {
        let mut evidence = vec![if manage_py {
            "Detected manage.py".to_owned()
        } else {
            "Detected Django dependency".to_owned()
        }];
        if pyproject.is_some() {
            evidence.push("Detected pyproject.toml".to_owned());
        }
        return Some(base(
            "Django app",
            "django",
            vec!["python manage.py test".to_owned()],
            Some("python manage.py runserver 0.0.0.0:8000".to_owned()),
            Some(8000),
            evidence,
        ));
    }
    if lower.contains("fastapi") || lower.contains("uvicorn") {
        let module_file = verify_first_existing(root, &["main.py", "app.py"]).unwrap_or("main.py");
        let app_module = format!(
            "{}:app",
            module_file.strip_suffix(".py").unwrap_or(module_file)
        );
        return Some(base(
            "FastAPI app",
            "fastapi",
            pytest_or_empty,
            Some(format!("uvicorn {app_module} --host 0.0.0.0 --port 8000")),
            Some(8000),
            vec![
                "Detected Python project".to_owned(),
                "Detected FastAPI/Uvicorn dependency".to_owned(),
            ],
        ));
    }
    if lower.contains("flask") {
        let app_module = verify_first_existing(root, &["app.py", "main.py"]).unwrap_or("app.py");
        return Some(base(
            "Flask app",
            "flask",
            pytest_or_empty,
            Some(format!(
                "flask --app {app_module} run --host 0.0.0.0 --port 5000"
            )),
            Some(5000),
            vec![
                "Detected Python project".to_owned(),
                "Detected Flask dependency".to_owned(),
            ],
        ));
    }
    Some(base(
        "Python project",
        "python",
        if pytest_or_empty.is_empty() {
            vec!["python -m unittest discover".to_owned()]
        } else {
            pytest_or_empty
        },
        None,
        None,
        vec!["Detected Python project".to_owned()],
    ))
}

/// Single-manifest toolchains (upstream `_SIMPLE_TOOLCHAINS`):
/// Go then Rust.
fn verify_detect_simple_recipe(root: &Path) -> Option<VerifyRecipe> {
    let toolchains: &[(&str, &str, &str, &str, &str, &str, &Path)] = &[
        (
            "go.mod",
            "Go project",
            "go",
            "go build ./...",
            "go test ./...",
            "go run .",
            Path::new("main.go"),
        ),
        (
            "Cargo.toml",
            "Rust project",
            "rust",
            "cargo build",
            "cargo test",
            "cargo run",
            Path::new("src/main.rs"),
        ),
    ];
    for (manifest, label, kind, build, test, start, entry) in toolchains {
        if root.join(manifest).exists() {
            return Some(VerifyRecipe {
                name: label.to_string(),
                kind: kind.to_string(),
                bootstrap: Vec::new(),
                build: vec![build.to_string()],
                test: vec![test.to_string()],
                start: root.join(entry).exists().then(|| start.to_string()),
                port: None,
                readiness_path: "/".to_owned(),
                evidence: vec![format!("Detected {manifest}")],
            });
        }
    }
    None
}

/// Java recipe: Maven (`pom.xml`) then Gradle (upstream
/// `_detect_java_recipe`).
fn verify_detect_java_recipe(root: &Path) -> Option<VerifyRecipe> {
    if root.join("pom.xml").exists() {
        return Some(VerifyRecipe {
            name: "Maven project".to_owned(),
            kind: "maven".to_owned(),
            bootstrap: Vec::new(),
            build: vec!["mvn package".to_owned()],
            test: vec!["mvn test".to_owned()],
            start: None,
            port: None,
            readiness_path: "/".to_owned(),
            evidence: vec!["Detected pom.xml".to_owned()],
        });
    }
    if verify_first_existing(root, &["build.gradle", "build.gradle.kts"]).is_some() {
        let gradle = if root.join("gradlew").exists() {
            "./gradlew"
        } else {
            "gradle"
        };
        return Some(VerifyRecipe {
            name: "Gradle project".to_owned(),
            kind: "gradle".to_owned(),
            bootstrap: Vec::new(),
            build: vec![format!("{gradle} build")],
            test: vec![format!("{gradle} test")],
            start: None,
            port: None,
            readiness_path: "/".to_owned(),
            evidence: vec!["Detected Gradle build file".to_owned()],
        });
    }
    None
}

/// Makefile targets → phases, first present target wins per phase
/// (upstream `_MAKE_PHASE_TARGETS`).
fn verify_detect_make_recipe(root: &Path) -> Option<VerifyRecipe> {
    let makefile = verify_read_text(root, "Makefile")?;
    let mut targets: Vec<String> = Vec::new();
    for line in makefile.lines() {
        let mut name = String::new();
        for ch in line.chars() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
                name.push(ch);
            } else {
                break;
            }
        }
        if !name.is_empty() && line[name.len()..].starts_with(':') && !targets.contains(&name) {
            targets.push(name);
        }
    }
    let pick = |candidates: &[&str]| -> Vec<String> {
        candidates
            .iter()
            .copied()
            .find(|name| targets.iter().any(|target| target == name))
            .map(|name| vec![format!("make {name}")])
            .unwrap_or_default()
    };
    let start = pick(&["run", "start", "serve", "dev"]).into_iter().next();
    Some(VerifyRecipe {
        name: "Makefile-driven project".to_owned(),
        kind: "make".to_owned(),
        bootstrap: pick(&["install", "setup", "bootstrap"]),
        build: pick(&["build", "compile"]),
        test: pick(&["test", "check"]),
        start,
        port: None,
        readiness_path: "/".to_owned(),
        evidence: vec![
            "Detected Makefile".to_owned(),
            format!(
                "Targets: {}",
                if targets.is_empty() {
                    "(none)".to_owned()
                } else {
                    targets.join(", ")
                }
            ),
        ],
    })
}

/// docker-compose recipe (upstream `_detect_compose_recipe`).
fn verify_detect_compose_recipe(root: &Path) -> Option<VerifyRecipe> {
    let file = verify_first_existing(
        root,
        &[
            "docker-compose.yml",
            "docker-compose.yaml",
            "compose.yml",
            "compose.yaml",
        ],
    )?;
    Some(VerifyRecipe {
        name: "docker-compose project".to_owned(),
        kind: "compose".to_owned(),
        bootstrap: Vec::new(),
        build: vec!["docker compose build".to_owned()],
        test: Vec::new(),
        start: Some("docker compose up".to_owned()),
        port: None,
        readiness_path: "/".to_owned(),
        evidence: vec![format!("Detected {file}")],
    })
}

/// Detect a recipe for `root` in upstream order: package.json →
/// Python → Go/Rust → Java → Makefile → docker-compose.
fn verify_detect_recipe(root: &Path) -> Option<VerifyRecipe> {
    if let Some(text) = verify_read_text(root, "package.json")
        && let Ok(pkg) = serde_json::from_str::<serde_json::Value>(&text)
        && pkg.is_object()
    {
        return Some(verify_detect_node_recipe(root.to_path_buf(), &pkg));
    }
    verify_detect_python_recipe(root)
        .or_else(|| verify_detect_simple_recipe(root))
        .or_else(|| verify_detect_java_recipe(root))
        .or_else(|| verify_detect_make_recipe(root))
        .or_else(|| verify_detect_compose_recipe(root))
}

/// One executed phase command (upstream `PhaseResult`).
#[derive(Debug, Clone)]
struct VerifyPhaseResult {
    phase: String,
    command: String,
    exit_code: Option<i32>,
    duration: f64,
    output_tail: String,
    timed_out: bool,
}

impl VerifyPhaseResult {
    fn ok(&self) -> bool {
        self.exit_code == Some(0) && !self.timed_out
    }
    fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "phase": self.phase,
            "command": self.command,
            "exitCode": self.exit_code,
            "duration": (self.duration * 1000.0).round() / 1000.0,
            "ok": self.ok(),
            "timedOut": self.timed_out,
            "outputTail": self.output_tail,
        })
    }
}

/// Readiness poll outcome (upstream `ReadinessResult`).
#[derive(Debug, Clone)]
struct VerifyReadiness {
    url: String,
    ready: bool,
    status_code: Option<u16>,
    duration: f64,
    error: Option<String>,
    output_tail: String,
}

impl VerifyReadiness {
    fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "url": self.url,
            "ready": self.ready,
            "statusCode": self.status_code,
            "duration": (self.duration * 1000.0).round() / 1000.0,
            "error": self.error,
            "outputTail": self.output_tail,
        })
    }
    fn status_text(&self) -> String {
        match (self.ready, self.status_code) {
            (true, Some(code)) => format!("ready (HTTP {code})"),
            (true, None) => "ready".to_owned(),
            (false, _) => format!("not ready ({})", self.error.as_deref().unwrap_or("timeout")),
        }
    }
}

/// Full verify run outcome (upstream `VerifyResult`).
#[derive(Debug, Clone)]
struct VerifyResult {
    recipe_name: String,
    phases: Vec<VerifyPhaseResult>,
    readiness: Option<VerifyReadiness>,
}

impl VerifyResult {
    fn ok(&self) -> bool {
        self.phases.iter().all(|phase| phase.ok())
            && self.readiness.as_ref().is_none_or(|r| r.ready)
    }
    fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "recipe": self.recipe_name,
            "ok": self.ok(),
            "phases": self.phases.iter().map(|p| p.to_dict()).collect::<Vec<_>>(),
            "readiness": self.readiness.as_ref().map(|r| r.to_dict()),
        })
    }
}

/// Last `VERIFY_TAIL_CHARS` characters (upstream `_tail`).
fn verify_tail(text: &str) -> String {
    if text.chars().count() <= VERIFY_TAIL_CHARS {
        text.to_owned()
    } else {
        text.chars()
            .skip(text.chars().count() - VERIFY_TAIL_CHARS)
            .collect()
    }
}

/// Run one recipe command through `sh -c` in `root` with a hard
/// timeout (upstream `_run_phase_command`: recipe commands are the
/// project's own shell strings, same trust as the terminal tool;
/// stderr merges into the captured tail like upstream's STDOUT
/// redirect). `on_output` streams the full captured output.
fn verify_run_phase_command(
    phase: &str,
    command: &str,
    root: &Path,
    timeout: Duration,
) -> VerifyPhaseResult {
    let started = Instant::now();
    let argv: Vec<OsString> = vec![
        OsString::from("sh"),
        OsString::from("-c"),
        OsString::from(command),
    ];
    let run = run_tool(&argv, None, timeout, Some(root));
    let mut output = String::from_utf8_lossy(&run.stdout).into_owned();
    if !run.stderr.is_empty() {
        output.push_str(&String::from_utf8_lossy(&run.stderr));
    }
    if let Some(error) = &run.spawn_error {
        if !output.is_empty() {
            output.push('\n');
        }
        output.push_str(error);
    }
    VerifyPhaseResult {
        phase: phase.to_owned(),
        command: command.to_owned(),
        exit_code: run.exit_code,
        duration: started.elapsed().as_secs_f64(),
        output_tail: verify_tail(&output),
        timed_out: run.timed_out,
    }
}

/// Poll `http://127.0.0.1:<port><path>` until it answers (any HTTP
/// status counts as up, upstream `_poll_readiness`) or the deadline
/// passes. Returns `(ready, status, last_error)`.
fn verify_poll_readiness(
    port: u16,
    path: &str,
    timeout: Duration,
) -> (bool, Option<u16>, Option<String>) {
    use std::io::{Read as _, Write as _};
    use std::net::{SocketAddr, TcpStream};
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let deadline = Instant::now() + timeout;
    let mut last_error: Option<String>;
    loop {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(2)) {
            Ok(mut stream) => {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                let request = format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n");
                if stream.write_all(request.as_bytes()).is_ok() {
                    let mut buf = [0u8; 4096];
                    match stream.read(&mut buf) {
                        Ok(n) if n > 0 => {
                            let head = String::from_utf8_lossy(&buf[..n]);
                            let status = head
                                .split_whitespace()
                                .nth(1)
                                .and_then(|token| token.parse::<u16>().ok());
                            return (true, status, None);
                        }
                        Ok(_) => {
                            last_error = Some("empty response".to_owned());
                        }
                        Err(e) => {
                            last_error = Some(e.to_string());
                        }
                    }
                } else {
                    last_error = Some("request write failed".to_owned());
                }
            }
            Err(e) => {
                last_error = Some(e.to_string());
            }
        }
        if Instant::now() >= deadline {
            return (false, None, last_error);
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Boot `recipe.start` in the background, poll readiness, then tear
/// the process group down (upstream `_run_start_phase`): the app
/// leads its own process group on Unix (`process_group(0)` in
/// [`spawn_piped`]) so teardown kills the whole group via
/// [`kill_process_group`]; output is drained best-effort after kill.
fn verify_run_start_phase(
    recipe: &VerifyRecipe,
    root: &Path,
    ready_timeout: Duration,
    port_override: Option<u16>,
) -> VerifyReadiness {
    let start_command = recipe.start.clone().unwrap_or_default();
    let port = port_override.or(recipe.port).unwrap_or(8000);
    let url = format!("http://127.0.0.1:{port}{}", recipe.readiness_path);
    let started = Instant::now();
    let argv: Vec<OsString> = vec![
        OsString::from("sh"),
        OsString::from("-c"),
        OsString::from(&start_command),
    ];
    let (mut child, out_rx, err_rx) = match spawn_piped(&argv, None, Some(root)) {
        Ok(spawned) => spawned,
        Err(error) => {
            return VerifyReadiness {
                url,
                ready: false,
                status_code: None,
                duration: started.elapsed().as_secs_f64(),
                error: Some(error),
                output_tail: String::new(),
            };
        }
    };
    let (ready, status, error) = verify_poll_readiness(port, &recipe.readiness_path, ready_timeout);
    kill_process_group(&mut child);
    let grace = Instant::now() + Duration::from_secs(2);
    let collect = |rx: &mpsc::Receiver<Vec<u8>>| -> Vec<u8> {
        let remaining = grace.saturating_duration_since(Instant::now());
        rx.recv_timeout(remaining).unwrap_or_default()
    };
    let mut output = String::from_utf8_lossy(&collect(&out_rx)).into_owned();
    let err_bytes = collect(&err_rx);
    if !err_bytes.is_empty() {
        output.push_str(&String::from_utf8_lossy(&err_bytes));
    }
    VerifyReadiness {
        url,
        ready,
        status_code: status,
        duration: started.elapsed().as_secs_f64(),
        error: if ready { None } else { error },
        output_tail: verify_tail(&output),
    }
}

/// Why a compose recipe must not run at `root`, or `None` to proceed
/// (upstream `_compose_live_state_reason`): read-only
/// `docker compose ps` probe; only a missing docker binary proceeds.
fn verify_compose_live_reason(root: &Path, path_dirs: &[PathBuf]) -> Option<String> {
    let docker = resolve_on_path("docker", path_dirs)?;
    let argv: Vec<OsString> = vec![
        docker.into_os_string(),
        OsString::from("compose"),
        OsString::from("ps"),
        OsString::from("--status"),
        OsString::from("running"),
        OsString::from("--format"),
        OsString::from("{{.Name}}"),
    ];
    let run = run_tool(&argv, None, Duration::from_secs(15), Some(root));
    if run.timed_out {
        return Some(
            "docker compose ps timed out after 15s; live containers cannot be ruled out".to_owned(),
        );
    }
    if run.exit_code != Some(0) {
        let detail_source = if run.stderr.is_empty() {
            String::from_utf8_lossy(&run.stdout).into_owned()
        } else {
            String::from_utf8_lossy(&run.stderr).into_owned()
        };
        let detail = detail_source
            .lines()
            .rfind(|line| !line.trim().is_empty())
            .unwrap_or("no output");
        return Some(format!(
            "docker compose ps failed (exit {}): {detail}",
            run.exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "?".to_owned())
        ));
    }
    let stdout_text = String::from_utf8_lossy(&run.stdout).into_owned();
    let names: Vec<&str> = stdout_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect();
    if names.is_empty() {
        None
    } else {
        Some(format!(
            "this compose project already has running container(s): {}",
            names.join(", ")
        ))
    }
}

/// Run the selected phases then (unless skipped) the start +
/// readiness pass (upstream `run_verify`): a compose recipe refuses
/// outright when live containers exist; the first failing phase
/// stops the run; start runs only when every executed phase passed.
/// Options bundle for [`verify_run`] (phase selection + bounds).
struct VerifyRunOptions {
    phases: Option<Vec<String>>,
    phase_timeout: Duration,
    ready_timeout: Duration,
    skip_start: bool,
    port_override: Option<u16>,
}

fn verify_run(
    root: &Path,
    recipe: &VerifyRecipe,
    opts: &VerifyRunOptions,
    path_dirs: &[PathBuf],
) -> VerifyResult {
    let VerifyRunOptions {
        phases,
        phase_timeout,
        ready_timeout,
        skip_start,
        port_override,
    } = opts;
    let (phase_timeout, ready_timeout, skip_start, port_override) =
        (*phase_timeout, *ready_timeout, *skip_start, *port_override);
    let selected: Vec<String> = match phases {
        Some(list) if !list.is_empty() => list.clone(),
        _ => {
            let mut all: Vec<String> = VERIFY_PHASE_ORDER.iter().map(|s| s.to_string()).collect();
            all.push("start".to_owned());
            all
        }
    };
    let mut result = VerifyResult {
        recipe_name: recipe.name.clone(),
        phases: Vec::new(),
        readiness: None,
    };
    let mutating = selected.iter().any(|phase| phase == "build")
        || (selected.iter().any(|phase| phase == "start") && !skip_start);
    if recipe.kind == "compose"
        && mutating
        && let Some(reason) = verify_compose_live_reason(root, path_dirs)
    {
        result.phases.push(VerifyPhaseResult {
                phase: "build".to_owned(),
                command: recipe
                    .build
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "docker compose build".to_owned()),
                exit_code: Some(1),
                duration: 0.0,
                output_tail: format!(
                    "Refusing to run: {reason}. `docker compose build` + `up` would replace live containers on an image-hash change, destroying any container-local state they carry. If you intend to rebuild this live deployment, run `docker compose build`/`up` yourself."
                ),
                timed_out: false,
            });
        return result;
    }
    for phase in VERIFY_PHASE_ORDER {
        if !selected.iter().any(|name| name == phase) {
            continue;
        }
        for command in recipe.phase_commands(phase) {
            let phase_result = verify_run_phase_command(phase, command, root, phase_timeout);
            let ok = phase_result.ok();
            result.phases.push(phase_result);
            if !ok {
                return result; // stop_on_failure (upstream default)
            }
        }
    }
    if !skip_start
        && selected.iter().any(|phase| phase == "start")
        && recipe.start.is_some()
        && result.phases.iter().all(|phase| phase.ok())
    {
        result.readiness = Some(verify_run_start_phase(
            recipe,
            root,
            ready_timeout,
            port_override,
        ));
    }
    result
}

/// Human report (upstream `_print_human_report`).
fn verify_human_report(recipe: &VerifyRecipe, source: &str, result: &VerifyResult) -> Vec<String> {
    let mut lines = vec![
        format!(
            "Recipe: {} ({}) — source: {source}",
            recipe.name, recipe.kind
        ),
        String::new(),
    ];
    if result.phases.is_empty() {
        lines.push("  (no phases executed)".to_owned());
    } else {
        let width = result
            .phases
            .iter()
            .map(|phase| phase.phase.len())
            .max()
            .unwrap_or(0);
        for phase in &result.phases {
            let status = if phase.ok() {
                "PASS"
            } else if phase.timed_out {
                "TIMEOUT"
            } else {
                "FAIL"
            };
            lines.push(format!(
                "  {:<width$}  {:<7}  {:6.1}s  {}",
                phase.phase,
                status,
                phase.duration,
                phase.command,
                width = width
            ));
        }
    }
    if let Some(readiness) = &result.readiness {
        let width = result
            .phases
            .iter()
            .map(|phase| phase.phase.len())
            .max()
            .unwrap_or(5)
            .max(5);
        lines.push(format!(
            "  {:<width$}  {:<7}  {:6.1}s  {}",
            "start",
            if readiness.ready { "PASS" } else { "FAIL" },
            readiness.duration,
            recipe.start.as_deref().unwrap_or(""),
            width = width
        ));
        lines.push(String::new());
        lines.push(format!(
            "Readiness: {} -> {}",
            readiness.url,
            readiness.status_text()
        ));
    }
    lines.push(String::new());
    lines.push(format!(
        "Result: {}",
        if result.ok() { "OK" } else { "FAILED" }
    ));
    for phase in result.phases.iter().filter(|phase| !phase.ok()) {
        lines.push(String::new());
        lines.push(format!(
            "--- output tail: {} ({}) ---",
            phase.phase, phase.command
        ));
        lines.push(phase.output_tail.trim_end().to_owned());
    }
    if let Some(readiness) = &result.readiness
        && !readiness.ready
        && !readiness.output_tail.is_empty()
    {
        lines.push(String::new());
        lines.push("--- output tail: start ---".to_owned());
        lines.push(readiness.output_tail.trim_end().to_owned());
    }
    lines
}

/// `hermes verify` core over an explicit root + PATH dirs (upstream
/// `run_verify_command`; exit codes 2 not-a-directory, 1
/// no-recipe/run-failed, 0 ok/detect-only). The upstream evidence
/// ledger write has no backing store in this build and is omitted.
fn verify_command_core(
    root: &Path,
    args: &VerifyArgs,
    path_dirs: &[PathBuf],
) -> (Vec<String>, ExitCode, bool) {
    // (stdout lines, exit code, lines go to stderr?)
    if !root.is_dir() {
        return (
            vec![format!("error: not a directory: {}", root.display())],
            ExitCode::from(2),
            true,
        );
    }
    let (recipe, source) = verify_load_or_detect(root);
    let Some(mut recipe) = recipe else {
        if args.json {
            return (
                vec![
                    serde_json::json!({
                        "ok": false, "error": "no-recipe", "root": root.display().to_string(),
                    })
                    .to_string(),
                ],
                ExitCode::FAILURE,
                false,
            );
        }
        return (
            vec![
                format!("No recognizable project found at {}.", root.display()),
                format!(
                    "Create {} to define a recipe manually.",
                    verify_manifest_path(root).display()
                ),
            ],
            ExitCode::FAILURE,
            true,
        );
    };
    if let Some(port) = args.port {
        recipe.port = Some(port);
    }
    let mut prefix: Vec<String> = Vec::new();
    if args.save {
        match verify_save_manifest(root, &recipe) {
            Ok(path) => {
                if !args.json {
                    prefix.push(format!("Saved manifest: {}", path.display()));
                }
            }
            Err(e) => {
                return (vec![format!("error: {e}")], ExitCode::FAILURE, true);
            }
        }
    }
    if args.detect_only {
        let payload = serde_json::json!({ "source": source, "recipe": recipe.to_dict() });
        let rendered = if args.json {
            payload.to_string()
        } else {
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string())
        };
        prefix.push(rendered);
        return (prefix, ExitCode::SUCCESS, false);
    }
    let phase_timeout = Duration::from_secs_f64(
        args.timeout
            .filter(|value| *value > 0.0)
            .unwrap_or(VERIFY_DEFAULT_PHASE_TIMEOUT),
    );
    let ready_timeout = Duration::from_secs_f64(
        args.ready_timeout
            .filter(|value| *value > 0.0)
            .unwrap_or(VERIFY_DEFAULT_READY_TIMEOUT),
    );
    let opts = VerifyRunOptions {
        phases: if args.phase.is_empty() {
            None
        } else {
            Some(args.phase.clone())
        },
        phase_timeout,
        ready_timeout,
        skip_start: args.skip_start,
        port_override: args.port,
    };
    let result = verify_run(root, &recipe, &opts, path_dirs);
    let code = if result.ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    };
    if args.json {
        let mut payload = result.to_dict();
        payload["source"] = serde_json::json!(source);
        prefix.push(payload.to_string());
        return (prefix, code, false);
    }
    prefix.extend(verify_human_report(&recipe, source, &result));
    (prefix, code, false)
}

/// `hermes verify` at the requested path (integration entrypoint).
pub fn run_verify(args: VerifyArgs) -> ExitCode {
    let root = PathBuf::from(args.path.as_deref().unwrap_or("."));
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    let (lines, code, to_stderr) = verify_command_core(&root, &args, &process_path_dirs());
    for line in &lines {
        if to_stderr {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    }
    code
}

// ---- skin: list/use/set over <home>/skins + display.skin ----
//
// Upstream `hermes_cli/skin_cmd.py` + `skin_engine.py`. The Rust TUI
// already consumes exactly these files (`tui.rs` `skin_palette_for`:
// built-ins first, then `<profile>/skins/<name>.yaml` colors merged
// over the default palette; active name from `display.skin`), so
// writes here are real end-to-end. The dashboard theme surface
// (`dashboard.theme` + `dashboard-themes/`, served by hermes-daemon)
// is a separate upstream feature upstream's `skin` verb never
// touches, and is left untouched here for parity.

/// The built-in `default` skin's resolved colors (upstream
/// `skin_engine._BUILTIN_SKINS["default"]["colors"]`, 28 keys;
/// hexes match the TUI `SkinPalette::DEFAULT` table in `tui.rs`).
const SKIN_DEFAULT_COLORS: &[(&str, &str)] = &[
    ("banner_border", "#CD7F32"),
    ("banner_title", "#FFD700"),
    ("banner_accent", "#FFBF00"),
    ("banner_dim", "#B8860B"),
    ("banner_text", "#FFF8DC"),
    ("ui_accent", "#FFBF00"),
    ("ui_label", "#DAA520"),
    ("ui_ok", "#4CAF50"),
    ("ui_error", "#EF5350"),
    ("ui_warn", "#FFA726"),
    ("prompt", "#FFF8DC"),
    ("input_rule", "#CD7F32"),
    ("response_border", "#FFD700"),
    ("status_bar_bg", "#1A1A2E"),
    ("status_bar_text", "#C0C0C0"),
    ("status_bar_strong", "#FFD700"),
    ("status_bar_dim", "#8A7A4A"),
    ("status_bar_good", "#8FBC8F"),
    ("status_bar_warn", "#FFD700"),
    ("status_bar_bad", "#FF8C00"),
    ("status_bar_critical", "#FF6B6B"),
    ("session_label", "#DAA520"),
    ("session_border", "#8B8682"),
    ("completion_menu_bg", "#1A1A2E"),
    ("completion_menu_current_bg", "#333355"),
    ("selection_bg", "#3A3A55"),
    ("shell_dollar", "#4DABF7"),
    ("voice_status_bg", "#1A1A2E"),
];

/// One built-in skin row for `skin set` forks: name, description,
/// tool prefix, branding (resolved dict), and color overrides over
/// [`SKIN_DEFAULT_COLORS`]. Overrides are copied from the TUI's
/// `BUILTIN_SKINS` table (`tui.rs`), which itself mirrors upstream
/// `skin_engine._BUILTIN_SKINS` colors; descriptions/branding are
/// upstream `skin_engine` values resolved (`_branding` helper
/// expanded). Duplicated here because this module may not edit
/// `tui.rs`; dedupe when the integration stage next touches it.
struct SkinBuiltin {
    name: &'static str,
    description: &'static str,
    tool_prefix: &'static str,
    branding: &'static [(&'static str, &'static str)],
    overrides: &'static [(&'static str, &'static str)],
}

/// Hermes branding block (upstream `_HERMES_BRANDING`).
const SKIN_BRANDING_HERMES: &[(&str, &str)] = &[
    ("agent_name", "Hermes Agent"),
    (
        "welcome",
        "Welcome to Hermes Agent! Type your message or /help for commands.",
    ),
    ("goodbye", "Goodbye! ☤"),
    ("response_label", " ☤ Hermes "),
    ("prompt_symbol", "❯"),
    ("help_header", "(^_^)? Available Commands"),
];

/// Hermes branding with the `[?]` help header (mono, daylight).
const SKIN_BRANDING_HERMES_Q: &[(&str, &str)] = &[
    ("agent_name", "Hermes Agent"),
    (
        "welcome",
        "Welcome to Hermes Agent! Type your message or /help for commands.",
    ),
    ("goodbye", "Goodbye! ☤"),
    ("response_label", " ☤ Hermes "),
    ("prompt_symbol", "❯"),
    ("help_header", "[?] Available Commands"),
];

const SKIN_BUILTINS: &[SkinBuiltin] = &[
    SkinBuiltin {
        name: "default",
        description: "Classic Hermes — gold and kawaii",
        tool_prefix: "┊",
        branding: SKIN_BRANDING_HERMES,
        overrides: &[],
    },
    SkinBuiltin {
        name: "ares",
        description: "War-god theme — crimson and bronze",
        tool_prefix: "╎",
        branding: &[
            ("agent_name", "Ares Agent"),
            (
                "welcome",
                "Welcome to Ares Agent! Type your message or /help for commands.",
            ),
            ("goodbye", "Farewell, warrior! ⚔"),
            ("response_label", " ⚔ Ares "),
            ("prompt_symbol", "⚔"),
            ("help_header", "(⚔) Available Commands"),
        ],
        overrides: &[
            ("banner_title", "#C7A96B"),
            ("banner_accent", "#DD4A3A"),
            ("banner_border", "#A93333"),
            ("banner_dim", "#905151"),
            ("banner_text", "#F1E6CF"),
            ("ui_accent", "#DD4A3A"),
            ("ui_label", "#C7A96B"),
            ("prompt", "#F1E6CF"),
            ("input_rule", "#A93333"),
            ("response_border", "#C7A96B"),
            ("status_bar_bg", "#2A1212"),
            ("status_bar_text", "#F1E6CF"),
            ("status_bar_strong", "#C7A96B"),
            ("status_bar_dim", "#756054"),
            ("status_bar_good", "#7BC96F"),
            ("status_bar_warn", "#C7A96B"),
            ("status_bar_bad", "#DD4A3A"),
            ("status_bar_critical", "#EF5350"),
            ("session_label", "#C7A96B"),
            ("session_border", "#6E584B"),
            ("completion_menu_bg", "#2A1212"),
            ("completion_menu_current_bg", "#5C221D"),
            ("selection_bg", "#692620"),
            ("shell_dollar", "#DD4A3A"),
            ("voice_status_bg", "#2A1212"),
        ],
    },
    SkinBuiltin {
        name: "mono",
        description: "Monochrome — clean grayscale",
        tool_prefix: "┊",
        branding: SKIN_BRANDING_HERMES_Q,
        overrides: &[
            ("banner_title", "#E6EDF3"),
            ("banner_accent", "#AAAAAA"),
            ("banner_border", "#5E5E5E"),
            ("banner_dim", "#606060"),
            ("banner_text", "#C9D1D9"),
            ("ui_accent", "#AAAAAA"),
            ("ui_label", "#888888"),
            ("ui_ok", "#888888"),
            ("ui_error", "#CCCCCC"),
            ("ui_warn", "#999999"),
            ("prompt", "#C9D1D9"),
            ("input_rule", "#606060"),
            ("response_border", "#AAAAAA"),
            ("status_bar_bg", "#1F1F1F"),
            ("status_bar_text", "#C9D1D9"),
            ("status_bar_strong", "#E6EDF3"),
            ("status_bar_dim", "#777777"),
            ("status_bar_good", "#B5B5B5"),
            ("status_bar_warn", "#AAAAAA"),
            ("status_bar_bad", "#D0D0D0"),
            ("status_bar_critical", "#F0F0F0"),
            ("session_label", "#888888"),
            ("session_border", "#5E5E5E"),
            ("completion_menu_bg", "#1F1F1F"),
            ("completion_menu_current_bg", "#464646"),
            ("selection_bg", "#505050"),
            ("shell_dollar", "#AAAAAA"),
            ("voice_status_bg", "#1F1F1F"),
        ],
    },
    SkinBuiltin {
        name: "slate",
        description: "Cool blue — developer-focused",
        tool_prefix: "┊",
        branding: SKIN_BRANDING_HERMES,
        overrides: &[
            ("banner_title", "#7EB8F6"),
            ("banner_accent", "#8EA8FF"),
            ("banner_border", "#4169E1"),
            ("banner_dim", "#545E6B"),
            ("banner_text", "#C9D1D9"),
            ("ui_accent", "#7EB8F6"),
            ("ui_label", "#8EA8FF"),
            ("ui_ok", "#63D0A6"),
            ("ui_error", "#F7A072"),
            ("ui_warn", "#E6A855"),
            ("prompt", "#C9D1D9"),
            ("input_rule", "#4169E1"),
            ("response_border", "#7EB8F6"),
            ("status_bar_bg", "#151C2F"),
            ("status_bar_text", "#C9D1D9"),
            ("status_bar_strong", "#7EB8F6"),
            ("status_bar_dim", "#5D6672"),
            ("status_bar_good", "#63D0A6"),
            ("status_bar_warn", "#E6A855"),
            ("status_bar_bad", "#F7A072"),
            ("status_bar_critical", "#FF7A7A"),
            ("session_label", "#7EB8F6"),
            ("session_border", "#545E6B"),
            ("completion_menu_bg", "#151C2F"),
            ("completion_menu_current_bg", "#324867"),
            ("selection_bg", "#3A5375"),
            ("shell_dollar", "#7EB8F6"),
            ("voice_status_bg", "#151C2F"),
        ],
    },
    SkinBuiltin {
        name: "daylight",
        description: "Light theme for bright terminals with dark text and cool blue accents",
        tool_prefix: "│",
        branding: SKIN_BRANDING_HERMES_Q,
        overrides: &[
            ("banner_title", "#0F172A"),
            ("banner_accent", "#1D4ED8"),
            ("banner_border", "#2563EB"),
            ("banner_dim", "#475569"),
            ("banner_text", "#111827"),
            ("ui_accent", "#2563EB"),
            ("ui_label", "#0F766E"),
            ("ui_ok", "#15803D"),
            ("ui_error", "#B91C1C"),
            ("ui_warn", "#B45309"),
            ("prompt", "#111827"),
            ("input_rule", "#6E94BE"),
            ("response_border", "#2563EB"),
            ("status_bar_bg", "#E5EDF8"),
            ("status_bar_text", "#111827"),
            ("status_bar_strong", "#2563EB"),
            ("status_bar_dim", "#838890"),
            ("status_bar_good", "#15803D"),
            ("status_bar_warn", "#B45309"),
            ("status_bar_bad", "#B45309"),
            ("status_bar_critical", "#B91C1C"),
            ("session_label", "#1D4ED8"),
            ("session_border", "#64748B"),
            ("completion_menu_bg", "#F8FAFC"),
            ("completion_menu_current_bg", "#DBEAFE"),
            ("completion_menu_meta_bg", "#EEF2FF"),
            ("completion_menu_meta_current_bg", "#BFDBFE"),
            ("selection_bg", "#D3E0FB"),
            ("shell_dollar", "#2563EB"),
            ("voice_status_bg", "#E5EDF8"),
        ],
    },
    SkinBuiltin {
        name: "warm-lightmode",
        description: "Warm light mode — dark brown/gold text for light terminal backgrounds",
        tool_prefix: "┊",
        branding: SKIN_BRANDING_HERMES,
        overrides: &[
            ("banner_title", "#5C3D11"),
            ("banner_accent", "#8B4513"),
            ("banner_border", "#8B6914"),
            ("banner_dim", "#8B7355"),
            ("banner_text", "#2C1810"),
            ("ui_accent", "#8B4513"),
            ("ui_label", "#5C3D11"),
            ("ui_ok", "#2E7D32"),
            ("ui_error", "#C62828"),
            ("ui_warn", "#E65100"),
            ("prompt", "#2C1810"),
            ("input_rule", "#8B6914"),
            ("response_border", "#8B6914"),
            ("status_bar_bg", "#F5F0E8"),
            ("status_bar_text", "#2C1810"),
            ("status_bar_strong", "#8B4513"),
            ("status_bar_dim", "#8A8F98"),
            ("status_bar_good", "#2E7D32"),
            ("status_bar_warn", "#E65100"),
            ("status_bar_bad", "#DA4D00"),
            ("status_bar_critical", "#C62828"),
            ("session_label", "#5C3D11"),
            ("session_border", "#A0845C"),
            ("completion_menu_bg", "#F5EFE0"),
            ("completion_menu_current_bg", "#E8DCC8"),
            ("completion_menu_meta_bg", "#F0E8D8"),
            ("completion_menu_meta_current_bg", "#DFCFB0"),
            ("selection_bg", "#E8DAD0"),
            ("shell_dollar", "#8B4513"),
            ("voice_status_bg", "#F5F0E8"),
        ],
    },
    SkinBuiltin {
        name: "poseidon",
        description: "Ocean-god theme — deep blue and seafoam",
        tool_prefix: "│",
        branding: &[
            ("agent_name", "Poseidon Agent"),
            (
                "welcome",
                "Welcome to Poseidon Agent! Type your message or /help for commands.",
            ),
            ("goodbye", "Fair winds! Ψ"),
            ("response_label", " Ψ Poseidon "),
            ("prompt_symbol", "Ψ"),
            ("help_header", "(Ψ) Available Commands"),
        ],
        overrides: &[
            ("banner_title", "#A9DFFF"),
            ("banner_accent", "#5DB8F5"),
            ("banner_border", "#2A6FB9"),
            ("banner_dim", "#44638F"),
            ("banner_text", "#EAF7FF"),
            ("ui_accent", "#5DB8F5"),
            ("ui_label", "#A9DFFF"),
            ("prompt", "#EAF7FF"),
            ("input_rule", "#2A6FB9"),
            ("response_border", "#5DB8F5"),
            ("status_bar_bg", "#0F2440"),
            ("status_bar_text", "#EAF7FF"),
            ("status_bar_strong", "#A9DFFF"),
            ("status_bar_dim", "#52708A"),
            ("status_bar_good", "#7BC96F"),
            ("status_bar_warn", "#5DB8F5"),
            ("status_bar_bad", "#3576BC"),
            ("status_bar_critical", "#D94F4F"),
            ("session_label", "#A9DFFF"),
            ("session_border", "#496884"),
            ("completion_menu_bg", "#0F2440"),
            ("completion_menu_current_bg", "#254D73"),
            ("selection_bg", "#2A587F"),
            ("shell_dollar", "#5DB8F5"),
            ("voice_status_bg", "#0F2440"),
        ],
    },
    SkinBuiltin {
        name: "sisyphus",
        description: "Sisyphean theme — austere grayscale with persistence",
        tool_prefix: "│",
        branding: &[
            ("agent_name", "Sisyphus Agent"),
            (
                "welcome",
                "Welcome to Sisyphus Agent! Type your message or /help for commands.",
            ),
            ("goodbye", "The boulder waits. ◉"),
            ("response_label", " ◉ Sisyphus "),
            ("prompt_symbol", "◉"),
            ("help_header", "(◉) Available Commands"),
        ],
        overrides: &[
            ("banner_title", "#F5F5F5"),
            ("banner_accent", "#E7E7E7"),
            ("banner_border", "#B7B7B7"),
            ("banner_dim", "#5C5C5C"),
            ("banner_text", "#D3D3D3"),
            ("ui_accent", "#E7E7E7"),
            ("ui_label", "#D3D3D3"),
            ("ui_ok", "#919191"),
            ("ui_error", "#E7E7E7"),
            ("ui_warn", "#B7B7B7"),
            ("prompt", "#F5F5F5"),
            ("input_rule", "#656565"),
            ("response_border", "#B7B7B7"),
            ("status_bar_bg", "#202020"),
            ("status_bar_text", "#D3D3D3"),
            ("status_bar_strong", "#F5F5F5"),
            ("status_bar_dim", "#6D6D6D"),
            ("status_bar_good", "#B7B7B7"),
            ("status_bar_warn", "#AAAAAA"),
            ("status_bar_bad", "#D0D0D0"),
            ("status_bar_critical", "#F0F0F0"),
            ("session_label", "#919191"),
            ("session_border", "#656565"),
            ("completion_menu_bg", "#202020"),
            ("completion_menu_current_bg", "#585858"),
            ("selection_bg", "#666666"),
            ("shell_dollar", "#E7E7E7"),
            ("voice_status_bg", "#202020"),
        ],
    },
    SkinBuiltin {
        name: "charizard",
        description: "Volcanic theme — burnt orange and ember",
        tool_prefix: "│",
        branding: &[
            ("agent_name", "Charizard Agent"),
            (
                "welcome",
                "Welcome to Charizard Agent! Type your message or /help for commands.",
            ),
            ("goodbye", "Flame out! ✦"),
            ("response_label", " ✦ Charizard "),
            ("prompt_symbol", "✦"),
            ("help_header", "(✦) Available Commands"),
        ],
        overrides: &[
            ("banner_title", "#FFD39A"),
            ("banner_accent", "#F29C38"),
            ("banner_border", "#C75B1D"),
            ("banner_dim", "#C58A45"),
            ("banner_text", "#FFF0D4"),
            ("ui_accent", "#F29C38"),
            ("ui_label", "#FFD39A"),
            ("prompt", "#FFF0D4"),
            ("input_rule", "#C75B1D"),
            ("response_border", "#F29C38"),
            ("status_bar_bg", "#2B160E"),
            ("status_bar_text", "#FFF0D4"),
            ("status_bar_strong", "#FFD39A"),
            ("status_bar_dim", "#826144"),
            ("status_bar_good", "#6BCB77"),
            ("status_bar_warn", "#F29C38"),
            ("status_bar_bad", "#E2832B"),
            ("status_bar_critical", "#EF5350"),
            ("session_label", "#FFD39A"),
            ("session_border", "#7B593A"),
            ("completion_menu_bg", "#0B0503"),
            ("completion_menu_current_bg", "#4A1B07"),
            ("completion_menu_meta_bg", "#120806"),
            ("completion_menu_meta_current_bg", "#5A260D"),
            ("selection_bg", "#5A260D"),
            ("shell_dollar", "#F29C38"),
            ("voice_status_bg", "#2B160E"),
        ],
    },
];

/// Built-in skin row by name.
fn skin_builtin(name: &str) -> Option<&'static SkinBuiltin> {
    SKIN_BUILTINS.iter().find(|skin| skin.name == name)
}

/// Active skin name from `display.skin` (upstream
/// `configured_skin_name`): trimmed value, `"default"` when config,
/// display, or skin is missing/malformed.
fn skin_active_name(config: &serde_json::Value) -> String {
    config
        .get("display")
        .and_then(|display| display.get("skin"))
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("default")
        .to_owned()
}

/// A skin name must be one path component (upstream joins it into
/// `skins/<name>.yaml` unchecked; this build refuses traversal).
fn skin_name_is_safe(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

/// User skin files under `<home>/skins/*.yaml` as
/// `(name, description)` sorted by file name (upstream
/// `list_skins` user half: name from the file's `name` field or the
/// stem; unparseable files are skipped).
fn skin_user_entries(home: &Path) -> Vec<(String, String)> {
    let dir = home.join("skins");
    let Ok(read_dir) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = read_dir
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("yaml"))
        .collect();
    paths.sort();
    let mut entries = Vec::new();
    for path in paths {
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_default()
            .to_owned();
        let (name, description) = match std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| hermes_yaml::parse_yaml_to_value(&text).ok())
        {
            Some(value) if value.get("name").and_then(|v| v.as_str()).is_some() => {
                let name = value
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&stem)
                    .to_owned();
                let description = value
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                (name, description)
            }
            Some(_) => (stem, String::new()),
            None => continue,
        };
        entries.push((name, description));
    }
    entries
}

/// `hermes skin list` lines (upstream `_skin_list` format): the
/// active skin starred; user skins never shadow a built-in name in
/// the listing (upstream `list_skins` dedup).
fn skin_list_lines(home: &Path, config: &serde_json::Value) -> Vec<String> {
    let active = skin_active_name(config);
    let mut lines = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for skin in SKIN_BUILTINS {
        let mark = if skin.name == active { "*" } else { " " };
        lines.push(format!(
            "{mark} {:<16} {:<8} {}",
            skin.name, "builtin", skin.description
        ));
        seen.push(skin.name.to_owned());
    }
    for (name, description) in skin_user_entries(home) {
        if seen.iter().any(|builtin| builtin == &name) {
            continue;
        }
        let mark = if name == active { "*" } else { " " };
        lines.push(format!("{mark} {name:<16} {:<8} {description}", "user"));
        seen.push(name);
    }
    lines
}

/// Persist `display.skin = name` through the locked config writer
/// (upstream `_use` → `config_command(set display.skin)`).
fn skin_write_active(home: &Path, name: &str) -> Result<(), String> {
    crate::tui::update_profile_config(home, |root| {
        if !root.is_object() {
            *root = serde_json::json!({});
        }
        let display = root
            .as_object_mut()
            .expect("config root object ensured")
            .entry("display".to_owned())
            .or_insert_with(|| serde_json::json!({}));
        if !display.is_object() {
            *display = serde_json::json!({});
        }
        display
            .as_object_mut()
            .expect("display object ensured")
            .insert("skin".to_owned(), serde_json::json!(name));
    })
}

/// True when `value` is a `#rrggbb` hex color (upstream `_HEX_RE`).
fn skin_hex_is_valid(value: &str) -> bool {
    value.len() == 7 && value.starts_with('#') && value[1..].chars().all(|c| c.is_ascii_hexdigit())
}

/// Resolved full color map for a built-in (default palette with the
/// skin's overrides merged over it; upstream `load_skin` merge).
fn skin_resolved_colors(skin: &SkinBuiltin) -> serde_json::Value {
    let mut colors = serde_json::Map::new();
    for (key, hex) in SKIN_DEFAULT_COLORS {
        colors.insert((*key).to_owned(), serde_json::json!(hex));
    }
    for (key, hex) in skin.overrides {
        colors.insert((*key).to_owned(), serde_json::json!(hex));
    }
    serde_json::Value::Object(colors)
}

/// `hermes skin set <key> <value> [--skin <name>]`: change ONE color
/// in place. An existing user file is edited directly; a built-in
/// (or unknown name, which upstream resolves to the default skin)
/// forks a full-palette `<name>-custom.yaml` and activates it.
fn skin_set_core(
    home: &Path,
    config: &serde_json::Value,
    args: &SkinSetArgs,
) -> (Vec<String>, ExitCode) {
    if !skin_hex_is_valid(&args.value) {
        return (
            vec![format!("✗ {:?} is not a #rrggbb hex color", args.value)],
            ExitCode::FAILURE,
        );
    }
    let name = args
        .skin
        .clone()
        .unwrap_or_else(|| skin_active_name(config));
    if !skin_name_is_safe(&name) {
        return (
            vec![format!(
                "✗ skin name {name:?} is not a single file name component; nothing was changed"
            )],
            ExitCode::FAILURE,
        );
    }
    let skins_dir = home.join("skins");
    let path = skins_dir.join(format!("{name}.yaml"));
    let (mut data, target) = if path.is_file() {
        match std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))
            .and_then(|text| {
                hermes_yaml::parse_yaml_to_value(&text)
                    .map_err(|e| format!("cannot parse {}: {e}", path.display()))
            }) {
            Ok(value) if value.is_object() || value.is_null() => {
                let value = if value.is_null() {
                    serde_json::json!({})
                } else {
                    value
                };
                (value, name.clone())
            }
            Ok(_) => {
                return (
                    vec![format!(
                        "✗ {} is not a mapping; nothing was changed",
                        path.display()
                    )],
                    ExitCode::FAILURE,
                );
            }
            Err(e) => {
                return (
                    vec![format!("✗ {e}; nothing was changed")],
                    ExitCode::FAILURE,
                );
            }
        }
    } else {
        // Built-in (or missing): fork into an editable copy keeping
        // the full resolved palette under a fresh name (upstream).
        let resolved = skin_builtin(&name).or_else(|| skin_builtin("default"));
        let target = format!("{name}-custom");
        let (colors, branding, tool_prefix) = match resolved {
            Some(skin) => (
                skin_resolved_colors(skin),
                skin.branding
                    .iter()
                    .map(|(key, value)| ((*key).to_owned(), serde_json::json!(value)))
                    .collect::<serde_json::Map<String, serde_json::Value>>(),
                skin.tool_prefix,
            ),
            None => (serde_json::json!({}), serde_json::Map::new(), "┊"),
        };
        (
            serde_json::json!({
                "name": target,
                "description": format!("{name} + custom {}", args.key),
                "colors": colors,
                "branding": branding,
                "tool_prefix": tool_prefix,
            }),
            target,
        )
    };
    let Some(map) = data.as_object_mut() else {
        return (
            vec![format!(
                "✗ {} is not a mapping; nothing was changed",
                path.display()
            )],
            ExitCode::FAILURE,
        );
    };
    let colors = map
        .entry("colors".to_owned())
        .or_insert_with(|| serde_json::json!({}));
    if !colors.is_object() {
        *colors = serde_json::json!({});
    }
    colors
        .as_object_mut()
        .expect("colors object ensured")
        .insert(args.key.clone(), serde_json::json!(args.value));
    map.entry("name".to_owned())
        .or_insert_with(|| serde_json::json!(target.clone()));
    let target_path = skins_dir.join(format!("{target}.yaml"));
    let rendered = match hermes_yaml::emit_yaml(&data) {
        Ok(rendered) => rendered,
        Err(e) => {
            return (
                vec![format!(
                    "✗ cannot serialize {}: {e}; nothing was changed",
                    target_path.display()
                )],
                ExitCode::FAILURE,
            );
        }
    };
    if let Err(e) = atomic_write_text(&target_path, &rendered) {
        return (
            vec![format!("✗ {e}; nothing was changed")],
            ExitCode::FAILURE,
        );
    }
    if target != name
        && let Err(e) = skin_write_active(home, &target)
    {
        return (
            vec![format!(
                "✗ wrote {} but cannot activate it: {e}",
                target_path.display()
            )],
            ExitCode::FAILURE,
        );
    }
    (
        vec![format!(
            "✓ {} = {} in skins/{target}.yaml (live within ~1s)",
            args.key, args.value
        )],
        ExitCode::SUCCESS,
    )
}

/// `hermes skin use <name>`: activate a known skin (built-in or a
/// user file stem). Unknown names refuse by name (upstream accepts
/// any string and silently falls back to `default` in the TUI;
/// this build names the miss instead of faking the switch).
fn skin_use_core(home: &Path, name: &str) -> (Vec<String>, ExitCode) {
    if !skin_name_is_safe(name) {
        return (
            vec![format!(
                "✗ skin name {name:?} is not a single file name component; nothing was changed"
            )],
            ExitCode::FAILURE,
        );
    }
    let known =
        skin_builtin(name).is_some() || home.join("skins").join(format!("{name}.yaml")).is_file();
    if !known {
        return (
            vec![format!(
                "✗ unknown skin {name:?}: not a built-in ({}) and no skins/{name}.yaml exists; nothing was changed",
                SKIN_BUILTINS
                    .iter()
                    .map(|skin| skin.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )],
            ExitCode::FAILURE,
        );
    }
    match skin_write_active(home, name) {
        Ok(()) => (
            vec![format!("✓ active skin → {name} (live within ~1s)")],
            ExitCode::SUCCESS,
        ),
        Err(e) => (
            vec![format!("✗ {e}; nothing was changed")],
            ExitCode::FAILURE,
        ),
    }
}

/// `hermes skin` at the selected profile (integration entrypoint).
pub fn run_skin(profile: &str, args: SkinArgs) -> ExitCode {
    let paths = match crate::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_skin_at_home(&paths.profile_home, args)
}

/// `hermes skin` over one profile home (tests drive this directly).
pub fn run_skin_at_home(home: &Path, args: SkinArgs) -> ExitCode {
    let config = match read_profile_config_value(home) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    match args.command {
        None | Some(SkinCommand::List) => {
            for line in skin_list_lines(home, &config) {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Some(SkinCommand::Use(use_args)) => {
            let (lines, code) = skin_use_core(home, &use_args.name);
            for line in &lines {
                println!("{line}");
            }
            code
        }
        Some(SkinCommand::Set(set_args)) => {
            let (lines, code) = skin_set_core(home, &config, &set_args);
            for line in &lines {
                println!("{line}");
            }
            code
        }
    }
}

// ---- clipboard: image/read/write via detected tools (no shell) ----
//
// Upstream CLI verb is `clipboard image --out PATH [--json]`
// (`hermes_cli/clipboard_cmd.py`, exit codes 0 written / 1 no image
// / 3 no tool / 4 write failed) over the extractor in
// `hermes_cli/clipboard.py`. This build ports the Linux
// (wl-paste/xclip), macOS (pngpaste/pbpaste/pbcopy), and Windows
// PowerShell paths plus the text read/write helpers upstream's
// TUI uses; on WSL `powershell.exe` is tried ahead of the Unix
// backends and they remain the fallback after its failure.
// Non-PNG Wayland images are written byte-for-byte with their
// real mime reported (upstream transcodes to PNG via
// Pillow/ImageMagick; no transcoder exists here).

/// Exit codes mirroring upstream `clipboard_cmd` exactly.
const CLIP_EXIT_OK: u8 = 0;
const CLIP_EXIT_NO_IMAGE: u8 = 1;
const CLIP_EXIT_NO_TOOL: u8 = 3;
const CLIP_EXIT_WRITE_FAILED: u8 = 4;

/// Tool environment for clipboard spawns: PATH dirs + Wayland
/// presence + platform gate. Production builds it from the process
/// environment (`PATH`, `WAYLAND_DISPLAY` — the same reads upstream
/// makes); tests inject a TempDir bin dir with fake tools.
#[derive(Debug, Clone)]
struct ClipboardEnv {
    path_dirs: Vec<PathBuf>,
    has_wayland: bool,
    platform: ClipboardPlatform,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClipboardPlatform {
    Linux,
    Macos,
    Windows,
    Other,
}

impl ClipboardEnv {
    /// Production environment from `std::env` (PATH directories and
    /// the `WAYLAND_DISPLAY` presence bit only; no values printed).
    fn from_process() -> Self {
        Self {
            path_dirs: process_path_dirs(),
            has_wayland: std::env::var_os("WAYLAND_DISPLAY").is_some(),
            platform: clipboard_platform(),
        }
    }

    /// Resolve a tool name to an executable path in this env.
    fn resolve(&self, name: &str) -> Option<PathBuf> {
        resolve_on_path(name, &self.path_dirs)
    }

    /// Image-capable tool names in upstream fallback order, for the
    /// no-tool message (upstream `clipboard_image_tools`).
    fn image_tools(&self) -> Vec<&'static str> {
        match self.platform {
            ClipboardPlatform::Macos => vec!["pngpaste", "osascript"],
            ClipboardPlatform::Windows => vec!["powershell", "pwsh"],
            ClipboardPlatform::Linux => {
                let mut tools = Vec::new();
                if self.resolve("powershell.exe").is_some() {
                    tools.push("powershell.exe");
                }
                if self.has_wayland {
                    tools.push("wl-paste");
                }
                tools.push("xclip");
                tools
            }
            ClipboardPlatform::Other => Vec::new(),
        }
    }

    /// True when any image tool resolves in this env.
    fn any_image_tool_present(&self) -> bool {
        self.image_tools()
            .iter()
            .any(|tool| self.resolve(tool).is_some())
    }
}

/// Host platform for clipboard tool selection.
fn clipboard_platform() -> ClipboardPlatform {
    if cfg!(target_os = "macos") {
        ClipboardPlatform::Macos
    } else if cfg!(target_os = "windows") {
        ClipboardPlatform::Windows
    } else if cfg!(target_os = "linux") {
        ClipboardPlatform::Linux
    } else {
        ClipboardPlatform::Other
    }
}

/// Image mime by magic bytes (upstream `clipboard_cmd._mime`).
fn clipboard_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp";
    }
    const SIGNATURES: &[(&[u8], &str)] = &[
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF8", "image/gif"),
        (b"BM", "image/bmp"),
        (b"II*\x00", "image/tiff"),
        (b"MM\x00*", "image/tiff"),
    ];
    for (signature, mime) in SIGNATURES {
        if bytes.starts_with(signature) {
            return mime;
        }
    }
    "application/octet-stream"
}

/// Wayland mime preference order (upstream `_WAYLAND_MIME_PREFERENCE`).
const CLIP_WAYLAND_MIMES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/bmp",
    "image/gif",
    "image/webp",
];

/// Run a resolved tool argv with an optional stdin payload and a
/// bounded timeout, capturing stdout bytes (upstream `_TEXT` runs
/// use 3–15s; clipboard tools answer immediately when present).
fn clip_run_tool(
    argv: Vec<OsString>,
    stdin_data: Option<&[u8]>,
    timeout_secs: u64,
) -> Option<ToolRun> {
    let run = run_tool(&argv, stdin_data, Duration::from_secs(timeout_secs), None);
    (run.spawn_error.is_none() && !run.timed_out).then_some(run)
}

/// Fixed PowerShell image extraction (upstream `_windows_save` /
/// `_ps_clipboard`): Windows Forms clipboard image converted to
/// PNG in memory and emitted as base64 on stdout. The script text
/// is constant — no path or clipboard content is interpolated.
const CLIP_PS_IMAGE_SCRIPT: &str = "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; $img = [System.Windows.Forms.Clipboard]::GetImage(); if ($null -eq $img) { exit 1 }; $ms = New-Object System.IO.MemoryStream; $img.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png); [Console]::Out.Write([Convert]::ToBase64String($ms.ToArray()))";

/// Fixed PowerShell text read: Windows Forms clipboard text to
/// stdout (the child encodes the console output stream).
const CLIP_PS_GET_TEXT_SCRIPT: &str = "Add-Type -AssemblyName System.Windows.Forms; $text = [System.Windows.Forms.Clipboard]::GetText(); if ($null -eq $text) { exit 1 }; [Console]::Out.Write($text)";

/// Fixed PowerShell text write: stdin text becomes the Windows
/// Forms clipboard text. The payload travels on stdin only.
const CLIP_PS_SET_TEXT_SCRIPT: &str = "Add-Type -AssemblyName System.Windows.Forms; $text = [Console]::In.ReadToEnd(); [System.Windows.Forms.Clipboard]::SetText($text)";

/// Resolve PowerShell through the injected tool lookup: Windows
/// tries `powershell` then `pwsh` (with `.exe` spellings); on
/// Linux only a WSL `powershell.exe`/`pwsh.exe` interop binary
/// qualifies, so plain Linux never spawns it.
fn clip_powershell_tool(env: &ClipboardEnv) -> Option<PathBuf> {
    let names: &[&str] = match env.platform {
        ClipboardPlatform::Windows => &["powershell", "powershell.exe", "pwsh", "pwsh.exe"],
        ClipboardPlatform::Linux => &["powershell.exe", "pwsh.exe"],
        ClipboardPlatform::Macos | ClipboardPlatform::Other => &[],
    };
    names.iter().find_map(|name| env.resolve(name))
}

/// Argument-vector PowerShell launch with one fixed script
/// argument (never a shell, never interpolated content).
fn clip_powershell_argv(tool: &Path, script: &str) -> Vec<OsString> {
    vec![
        tool.as_os_str().to_os_string(),
        OsString::from("-NoProfile"),
        OsString::from("-NonInteractive"),
        OsString::from("-Command"),
        OsString::from(script),
    ]
}

/// Decode standard base64 (whitespace ignored, padding optional)
/// output by the PowerShell image script. `None` on malformed
/// input, mirroring a backend that produced no usable image.
fn clip_base64_decode(input: &[u8]) -> Option<Vec<u8>> {
    let mut sextets: Vec<u8> = Vec::new();
    let mut padding = false;
    for &byte in input {
        if byte.is_ascii_whitespace() {
            continue;
        }
        if padding {
            if byte == b'=' {
                continue;
            }
            return None;
        }
        if byte == b'=' {
            padding = true;
            continue;
        }
        sextets.push(match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        });
    }
    if sextets.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(sextets.len() * 3 / 4);
    for chunk in sextets.chunks(4) {
        match chunk.len() {
            4 => {
                out.push((chunk[0] << 2) | (chunk[1] >> 4));
                out.push(((chunk[1] & 0x0f) << 4) | (chunk[2] >> 2));
                out.push(((chunk[2] & 0x03) << 6) | chunk[3]);
            }
            3 => {
                out.push((chunk[0] << 2) | (chunk[1] >> 4));
                out.push(((chunk[1] & 0x0f) << 4) | (chunk[2] >> 2));
            }
            2 => out.push((chunk[0] << 2) | (chunk[1] >> 4)),
            _ => return None,
        }
    }
    Some(out)
}

/// Windows/WSL PowerShell image: base64 PNG from the fixed
/// script above under the upstream 15-second bound, validated as
/// PNG bytes before the caller ever stages a write. A present
/// PowerShell without the Windows Forms backend (or without an
/// image) fails here as `None`, a truthful no-image outcome.
fn clip_powershell_image_bytes(env: &ClipboardEnv) -> Option<Vec<u8>> {
    let tool = clip_powershell_tool(env)?;
    let run = clip_run_tool(clip_powershell_argv(&tool, CLIP_PS_IMAGE_SCRIPT), None, 15)?;
    if run.exit_code != Some(0) {
        return None;
    }
    let bytes = clip_base64_decode(&run.stdout)?;
    (clipboard_image_mime(&bytes) == "image/png").then_some(bytes)
}

/// Extract the clipboard image bytes in `env`.
/// `None` means no image was available through any present tool.
/// On Linux (WSL) `powershell.exe` is tried ahead of Wayland then
/// X11, and the Unix backends still run when it yields nothing.
fn clipboard_extract_image_bytes(env: &ClipboardEnv) -> Option<Vec<u8>> {
    match env.platform {
        ClipboardPlatform::Linux => {
            if let Some(bytes) = clip_powershell_image_bytes(env) {
                return Some(bytes);
            }
            if env.has_wayland
                && let Some(bytes) = clip_wayland_image(env)
            {
                return Some(bytes);
            }
            clip_xclip_image(env)
        }
        ClipboardPlatform::Macos => clip_pngpaste_bytes(env),
        ClipboardPlatform::Windows => clip_powershell_image_bytes(env),
        ClipboardPlatform::Other => None,
    }
}

/// Wayland: `wl-paste --list-types` picks the preferred offered
/// image mime, then `wl-paste --type <mime>` yields the bytes
/// (upstream `_wayland_save` minus the PNG transcode).
fn clip_wayland_image(env: &ClipboardEnv) -> Option<Vec<u8>> {
    let tool = env.resolve("wl-paste")?;
    let list = clip_run_tool(
        vec![
            tool.clone().into_os_string(),
            OsString::from("--list-types"),
        ],
        None,
        3,
    )?;
    if list.exit_code != Some(0) {
        return None;
    }
    let offered = String::from_utf8_lossy(&list.stdout).into_owned();
    let mime = CLIP_WAYLAND_MIMES
        .iter()
        .copied()
        .find(|candidate| offered.lines().any(|line| line.trim() == *candidate))?;
    let run = clip_run_tool(
        vec![
            tool.into_os_string(),
            OsString::from("--type"),
            OsString::from(mime),
        ],
        None,
        5,
    )?;
    (run.exit_code == Some(0) && !run.stdout.is_empty()).then_some(run.stdout)
}

/// X11: probe `TARGETS` for `image/png`, then fetch it (upstream
/// `_xclip_has_image` + `_xclip_save`).
fn clip_xclip_image(env: &ClipboardEnv) -> Option<Vec<u8>> {
    let tool = env.resolve("xclip")?;
    let targets_argv = vec![
        tool.clone().into_os_string(),
        OsString::from("-selection"),
        OsString::from("clipboard"),
        OsString::from("-t"),
        OsString::from("TARGETS"),
        OsString::from("-o"),
    ];
    let probe = clip_run_tool(targets_argv, None, 3)?;
    let listed = String::from_utf8_lossy(&probe.stdout).into_owned();
    if probe.exit_code != Some(0) || !listed.contains("image/png") {
        return None;
    }
    let run = clip_run_tool(
        vec![
            tool.into_os_string(),
            OsString::from("-selection"),
            OsString::from("clipboard"),
            OsString::from("-t"),
            OsString::from("image/png"),
            OsString::from("-o"),
        ],
        None,
        5,
    )?;
    (run.exit_code == Some(0) && !run.stdout.is_empty()).then_some(run.stdout)
}

/// macOS `pngpaste <file>` writes the image itself; read the staged
/// file back (upstream `_macos_pngpaste`). The `osascript` fallback
/// is not ported — without `pngpaste` this reports no image/tool
/// per the caller's presence check.
fn clip_pngpaste_bytes(env: &ClipboardEnv) -> Option<Vec<u8>> {
    let tool = env.resolve("pngpaste")?;
    let stamp = format!("hermes-clipboard-{}.png", std::process::id());
    let staged = std::env::temp_dir().join(stamp);
    let run = clip_run_tool(
        vec![tool.into_os_string(), staged.clone().into_os_string()],
        None,
        3,
    );
    let bytes = run
        .filter(|run| run.exit_code == Some(0))
        .and_then(|_| std::fs::read(&staged).ok())
        .filter(|bytes| !bytes.is_empty());
    let _ = std::fs::remove_file(&staged);
    bytes
}

/// Expand a leading `~/` in a user `--out` path (upstream
/// `expanduser`); relative paths resolve against the process cwd
/// when the caller absolutizes (tests pass absolute TempDir paths).
fn clipboard_expand_out(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

/// `clipboard image --out PATH`: extract into a private temp file
/// beside the destination, then rename over it — the destination is
/// only ever replaced by a complete image, and an existing file's
/// mode is kept (upstream `extract_clipboard_image` staging).
/// Returns `(reply JSON, exit code)`.
fn clipboard_image_core(env: &ClipboardEnv, out_raw: &str) -> (serde_json::Value, u8) {
    let mut dest = clipboard_expand_out(out_raw);
    if !dest.is_absolute() {
        dest = std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(&dest);
    }
    let write_failed = |message: String| {
        (
            serde_json::json!({
                "ok": false, "reason": "write_failed", "message": message,
            }),
            CLIP_EXIT_WRITE_FAILED,
        )
    };
    if let Some(parent) = dest.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return write_failed(format!("cannot write {}: {e}", dest.display()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let writable = std::fs::metadata(parent)
                .map(|meta| meta.permissions().mode() & 0o200 != 0)
                .unwrap_or(false);
            if !writable {
                return write_failed(format!(
                    "cannot write {}: directory is not writable",
                    dest.display()
                ));
            }
        }
    }
    if dest.is_dir() {
        return write_failed(format!(
            "cannot write {}: destination is a directory",
            dest.display()
        ));
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let Some(bytes) = clipboard_extract_image_bytes(env) else {
        return if env.any_image_tool_present() {
            (
                serde_json::json!({
                    "ok": false, "reason": "no_image",
                    "message": "the clipboard holds no image",
                }),
                CLIP_EXIT_NO_IMAGE,
            )
        } else {
            let tools = env.image_tools();
            (
                serde_json::json!({
                    "ok": false, "reason": "no_tool", "tools": tools,
                    "message": format!(
                        "no clipboard tool found; install one of: {}",
                        tools.join(", ")
                    ),
                }),
                CLIP_EXIT_NO_TOOL,
            )
        };
    };
    let mime = clipboard_image_mime(&bytes);
    let byte_len = bytes.len();
    // Stage beside the destination with owner-only mode, keep an
    // overwritten file's mode, then rename over it.
    let staged = parent.join(format!(".hermes-clipboard.tmp.{}", std::process::id()));
    let write_result = (|| -> Result<(), String> {
        std::fs::write(&staged, &bytes)
            .map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&dest)
                .map(|meta| meta.permissions().mode() & 0o7777)
                .unwrap_or(0o600);
            let _ = std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(mode));
        }
        std::fs::rename(&staged, &dest).map_err(|e| format!("cannot write {}: {e}", dest.display()))
    })();
    if let Err(message) = write_result {
        let _ = std::fs::remove_file(&staged);
        return write_failed(message);
    }
    (
        serde_json::json!({
            "ok": true,
            "path": dest.display().to_string(),
            "mime": mime,
            "bytes": byte_len,
        }),
        CLIP_EXIT_OK,
    )
}

/// Clipboard text read (upstream TUI helper shape): Windows /
/// WSL PowerShell, then Wayland `wl-paste`, X11 `xclip -o`, macOS
/// `pbpaste`. PowerShell bytes must decode as strict UTF-8
/// (embedded newlines kept verbatim); other backends keep the
/// lossy decode they always had. Absence of any tool is exit 3;
/// a present tool that fails (including invalid UTF-8 or a
/// missing Windows Forms backend) falls through and ends as
/// exit 1, so absence and backend failure stay distinct.
/// Returns `(text, exit code, error message)`; no tool → exit 3.
fn clipboard_read_text(env: &ClipboardEnv) -> (Option<String>, u8, Option<String>) {
    // Each candidate is `(argv, strict_utf8)`.
    let candidates: Vec<(Vec<OsString>, bool)> = match env.platform {
        ClipboardPlatform::Macos => match env.resolve("pbpaste") {
            Some(tool) => vec![(vec![tool.into_os_string()], false)],
            None => Vec::new(),
        },
        ClipboardPlatform::Windows => match clip_powershell_tool(env) {
            Some(tool) => vec![(clip_powershell_argv(&tool, CLIP_PS_GET_TEXT_SCRIPT), true)],
            None => Vec::new(),
        },
        ClipboardPlatform::Linux | ClipboardPlatform::Other => {
            let mut argv_list = Vec::new();
            if let Some(tool) = clip_powershell_tool(env) {
                argv_list.push((clip_powershell_argv(&tool, CLIP_PS_GET_TEXT_SCRIPT), true));
            }
            if env.has_wayland
                && let Some(tool) = env.resolve("wl-paste")
            {
                argv_list.push((vec![tool.into_os_string()], false));
            }
            if let Some(tool) = env.resolve("xclip") {
                argv_list.push((
                    vec![
                        tool.into_os_string(),
                        OsString::from("-selection"),
                        OsString::from("clipboard"),
                        OsString::from("-o"),
                    ],
                    false,
                ));
            }
            argv_list
        }
    };
    if candidates.is_empty() {
        let tools: Vec<&str> = match env.platform {
            ClipboardPlatform::Macos => vec!["pbpaste"],
            ClipboardPlatform::Windows => vec!["powershell", "pwsh"],
            _ => {
                let mut tools = Vec::new();
                if env.has_wayland {
                    tools.push("wl-paste");
                }
                tools.push("xclip");
                tools
            }
        };
        return (
            None,
            CLIP_EXIT_NO_TOOL,
            Some(format!(
                "no clipboard tool found; install one of: {}",
                tools.join(", ")
            )),
        );
    }
    for (argv, strict_utf8) in &candidates {
        if let Some(run) = clip_run_tool(argv.clone(), None, 5)
            && run.exit_code == Some(0)
        {
            if *strict_utf8 {
                // Invalid UTF-8 is a backend failure: fall
                // through to the next backend instead of
                // returning replacement characters. On
                // Windows there is none, so this ends as the
                // exit-1 failure below.
                if let Ok(text) = String::from_utf8(run.stdout) {
                    return (Some(text), CLIP_EXIT_OK, None);
                }
                continue;
            }
            return (
                Some(String::from_utf8_lossy(&run.stdout).into_owned()),
                CLIP_EXIT_OK,
                None,
            );
        }
    }
    (
        None,
        CLIP_EXIT_NO_IMAGE,
        Some("the clipboard holds no readable text (every installed tool failed)".to_owned()),
    )
}

/// Clipboard text write with the payload on stdin (upstream
/// `write_clipboard_text` order): PowerShell (Windows, and WSL
/// `powershell.exe` ahead of the Unix tools) → pbcopy → wl-copy
/// → xclip → xsel. The payload always travels on stdin.
/// Returns `(exit code, error message)`; no tool → exit 3.
fn clipboard_write_text(env: &ClipboardEnv, text: &str) -> (u8, Option<String>) {
    let mut candidates: Vec<Vec<OsString>> = Vec::new();
    if env.platform == ClipboardPlatform::Macos {
        if let Some(tool) = env.resolve("pbcopy") {
            candidates.push(vec![tool.into_os_string()]);
        }
    } else if matches!(
        env.platform,
        ClipboardPlatform::Windows | ClipboardPlatform::Linux | ClipboardPlatform::Other
    ) {
        if let Some(tool) = clip_powershell_tool(env) {
            candidates.push(clip_powershell_argv(&tool, CLIP_PS_SET_TEXT_SCRIPT));
        }
        if env.platform == ClipboardPlatform::Windows {
            // Windows text write is PowerShell-only here.
        } else if env.has_wayland
            && let Some(tool) = env.resolve("wl-copy")
        {
            candidates.push(vec![
                tool.into_os_string(),
                OsString::from("--type"),
                OsString::from("text/plain"),
            ]);
        }
        if env.platform != ClipboardPlatform::Windows {
            if let Some(tool) = env.resolve("xclip") {
                candidates.push(vec![
                    tool.into_os_string(),
                    OsString::from("-selection"),
                    OsString::from("clipboard"),
                    OsString::from("-in"),
                ]);
            }
            if let Some(tool) = env.resolve("xsel") {
                candidates.push(vec![
                    tool.into_os_string(),
                    OsString::from("--clipboard"),
                    OsString::from("--input"),
                ]);
            }
        }
    }
    if candidates.is_empty() {
        let tools: Vec<&str> = if env.platform == ClipboardPlatform::Windows {
            vec!["powershell", "pwsh"]
        } else if env.platform == ClipboardPlatform::Macos {
            vec!["pbcopy"]
        } else if env.has_wayland {
            vec!["wl-copy", "xclip", "xsel"]
        } else {
            vec!["xclip", "xsel"]
        };
        return (
            CLIP_EXIT_NO_TOOL,
            Some(format!(
                "no clipboard tool found; install one of: {}",
                tools.join(", ")
            )),
        );
    }
    for argv in &candidates {
        if let Some(run) = clip_run_tool(argv.clone(), Some(text.as_bytes()), 10)
            && run.exit_code == Some(0)
        {
            return (CLIP_EXIT_OK, None);
        }
    }
    (
        CLIP_EXIT_NO_IMAGE,
        Some("every installed clipboard tool failed to accept the text".to_owned()),
    )
}

/// Clipboard text write at the process tool environment, for
/// the TUI selection copy/cut paths (G12). The `Err` carries
/// the F6 backend diagnostic; text is never echoed back.
pub(crate) fn tui_write_clipboard_text(text: &str) -> Result<(), String> {
    let (code, error) = clipboard_write_text(&ClipboardEnv::from_process(), text);
    if code == CLIP_EXIT_OK {
        Ok(())
    } else {
        Err(error.unwrap_or_else(|| "clipboard write failed".to_owned()))
    }
}

/// Clipboard text read at the process tool environment, for
/// the TUI right-click paste path (G12).
pub(crate) fn tui_read_clipboard_text() -> Result<String, String> {
    let (text, code, error) = clipboard_read_text(&ClipboardEnv::from_process());
    if code == CLIP_EXIT_OK {
        text.ok_or_else(|| "the clipboard holds no readable text".to_owned())
    } else {
        Err(error.unwrap_or_else(|| "clipboard read failed".to_owned()))
    }
}

/// `hermes clipboard` at the process tool environment (integration
/// entrypoint). `image` prints the destination path (or one JSON
/// object with `--json`); errors go to stderr unless JSON is on.
pub fn run_clipboard(args: ClipboardArgs) -> ExitCode {
    run_clipboard_in(&ClipboardEnv::from_process(), &args)
}

/// Clipboard dispatch over an injected tool environment (tests use
/// fake tools on a TempDir PATH).
fn run_clipboard_in(env: &ClipboardEnv, args: &ClipboardArgs) -> ExitCode {
    match &args.command {
        ClipboardCommand::Image(image) => {
            let (reply, code) = clipboard_image_core(env, &image.out);
            if image.json {
                println!("{reply}");
            } else if reply.get("ok").and_then(|v| v.as_bool()) == Some(true) {
                println!(
                    "{}",
                    reply.get("path").and_then(|v| v.as_str()).unwrap_or("")
                );
            } else {
                eprintln!(
                    "{}",
                    reply
                        .get("message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("clipboard image extraction failed")
                );
            }
            ExitCode::from(code)
        }
        ClipboardCommand::Read(read) => {
            let (text, code, error) = clipboard_read_text(env);
            if read.json {
                let reply = match &text {
                    Some(text) => serde_json::json!({
                        "ok": true, "text": text, "bytes": text.len(),
                    }),
                    None => serde_json::json!({
                        "ok": false,
                        "reason": if code == CLIP_EXIT_NO_TOOL { "no_tool" } else { "no_text" },
                        "message": error.clone().unwrap_or_default(),
                    }),
                };
                println!("{reply}");
            } else {
                match &text {
                    Some(text) => print!("{text}"),
                    None => eprintln!(
                        "{}",
                        error.unwrap_or_else(|| "no clipboard text".to_owned())
                    ),
                }
            }
            ExitCode::from(code)
        }
        ClipboardCommand::Write(write) => {
            let text = write.text.join(" ");
            let (code, error) = clipboard_write_text(env, &text);
            if write.json {
                let reply = if code == CLIP_EXIT_OK {
                    serde_json::json!({ "ok": true, "bytes": text.len() })
                } else {
                    serde_json::json!({
                        "ok": false,
                        "reason": if code == CLIP_EXIT_NO_TOOL { "no_tool" } else { "write_failed" },
                        "message": error.clone().unwrap_or_default(),
                    })
                };
                println!("{reply}");
            } else if let Some(message) = &error {
                eprintln!("{message}");
            }
            ExitCode::from(code)
        }
    }
}

// ---- journey: learned skills + memories timeline ----
//
// Upstream `hermes_cli/journey.py` renders `agent.learning_graph
// .build_learning_graph()` (profile skills with a learning signal +
// MEMORY.md/USER.md cards). This build ports the payload + list
// rendering over the Rust seams: `hermes-skills` discovery for
// profile-tier skills (bundled/base skills are not learning nodes)
// and `hermes-context` memory parsing for cards, with upstream's
// node-id fingerprint (`memory:<source>:<index>:<sha256[:12]>` over
// the stripped entry text). Divergences, all surfaced in output:
// no usage-signal filter (every profile skill is listed, with its
// `useCount`/`createdBy` carried through), related-skill edges are
// computed but lexical memory→skill edges are not, and the chart is
// a plain-text chronological listing (no constellation renderer).

/// SHA-256 over `data` (FIPS 180-4; no sha2 on this crate's direct
/// dependency line, and journey ids need only the first 12 hex
/// digits of the digest of short entry texts).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

/// Upstream memory fingerprint: first 12 hex of sha256 over the
/// stripped entry text (`learning_graph.memory_fingerprint`).
fn journey_memory_fingerprint(entry: &str) -> String {
    sha256_hex(entry.trim().as_bytes())[..12].to_owned()
}

/// Epoch seconds from a usage-record value: number, numeric string,
/// or ISO timestamp (upstream `_to_int_ts`).
fn journey_to_int_ts(value: Option<&serde_json::Value>) -> Option<i64> {
    let value = value?;
    if let Some(number) = value.as_i64() {
        return Some(number);
    }
    if let Some(number) = value.as_f64() {
        return number.is_finite().then_some(number as i64);
    }
    let text = value.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(parsed) = text.parse::<f64>() {
        return parsed.is_finite().then_some(parsed as i64);
    }
    if let Ok(zoned) = text.parse::<jiff::ZonedDateTime>() {
        return Some(zoned.timestamp().as_second());
    }
    if let Ok(stamp) = text.parse::<jiff::Timestamp>() {
        return Some(stamp.as_second());
    }
    None
}

/// File mtime as epoch seconds (journey timestamp fallback).
fn journey_file_mtime(path: &Path) -> Option<i64> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    modified
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_secs() as i64)
}

/// One journey graph node (upstream payload node shape subset).
#[derive(Debug, Clone)]
struct JourneyNode {
    id: String,
    label: String,
    kind: &'static str,
    timestamp: Option<i64>,
    category: String,
    use_count: i64,
    state: String,
    created_by: Option<String>,
    pinned: bool,
    memory_source: Option<&'static str>,
    related: Vec<String>,
}

impl JourneyNode {
    fn to_dict(&self) -> serde_json::Value {
        let mut node = serde_json::json!({
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "timestamp": self.timestamp,
            "category": self.category,
            "useCount": self.use_count,
            "state": self.state,
            "createdBy": self.created_by,
            "pinned": self.pinned,
        });
        if let Some(source) = self.memory_source {
            node["memorySource"] = serde_json::json!(source);
        }
        node
    }
}

/// Skill usage records from `<home>/skills/.usage.json` (upstream
/// `_load_usage` fallback file; absent/unparseable reads empty).
fn journey_load_usage(home: &Path) -> serde_json::Value {
    let path = home.join("skills").join(".usage.json");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_else(|| serde_json::json!({}))
}

/// `related_skills` from parsed frontmatter (top-level or
/// `metadata.hermes`, string list or `[a, b]` string form; upstream
/// `_fm_field` + `_related`).
fn journey_related_skills(frontmatter: &serde_json::Value) -> Vec<String> {
    let field = frontmatter
        .get("related_skills")
        .filter(|value| !value.is_null())
        .or_else(|| {
            frontmatter
                .get("metadata")
                .and_then(|meta| meta.get("hermes"))
                .and_then(|hermes| hermes.get("related_skills"))
        });
    match field {
        Some(serde_json::Value::String(text)) => text
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(|part| part.trim().to_owned())
            .filter(|part| !part.is_empty())
            .collect(),
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|item| item.as_str())
            .map(|text| text.trim().to_owned())
            .filter(|text| !text.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

/// Profile-tier skill nodes from discovery over `roots` (first root
/// is the profile tier, mirroring `skills_skill_roots` in `main.rs`).
/// Timestamps prefer usage-record activity keys, then SKILL.md
/// mtime (upstream `build_skill_nodes` precedence).
fn journey_skill_nodes(home: &Path, roots: &[PathBuf]) -> Vec<JourneyNode> {
    let skill_roots: Vec<hermes_skills::SkillRoot> = roots
        .iter()
        .enumerate()
        .map(|(index, path)| {
            hermes_skills::SkillRoot::new(
                path.clone(),
                if index == 0 {
                    hermes_skills::RootTier::Profile
                } else {
                    hermes_skills::RootTier::Bundled
                },
            )
        })
        .collect();
    let Ok(report) = hermes_skills::discover_skills(&skill_roots) else {
        return Vec::new();
    };
    let usage = journey_load_usage(home);
    let mut nodes = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for entry in &report.entries {
        if entry.tier != hermes_skills::RootTier::Profile {
            continue; // bundled/base skills are not learning nodes
        }
        if entry.name.trim().is_empty() || seen.contains(&entry.name) {
            continue;
        }
        seen.push(entry.name.clone());
        let record = usage
            .get(&entry.name)
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let usage_ts = [
            "last_activity_at",
            "last_used_at",
            "last_viewed_at",
            "last_patched_at",
            "created_at",
        ]
        .iter()
        .find_map(|key| journey_to_int_ts(record.get(*key)));
        let frontmatter = hermes_skills::parse_skill_file(&entry.path)
            .map(|parsed| parsed.frontmatter)
            .unwrap_or_else(|_| serde_json::json!({}));
        let category = frontmatter
            .get("category")
            .and_then(|value| value.as_str())
            .map(str::to_owned)
            .filter(|text| !text.trim().is_empty())
            .unwrap_or_else(|| {
                if entry.category.is_empty() {
                    // …/skills/<category>/<skill>/SKILL.md shape.
                    entry
                        .path
                        .parent()
                        .and_then(|dir| dir.parent())
                        .and_then(|parent| parent.file_name())
                        .and_then(|name| name.to_str())
                        .filter(|name| *name != "skills")
                        .unwrap_or("general")
                        .to_owned()
                } else {
                    entry.category.clone()
                }
            });
        nodes.push(JourneyNode {
            id: entry.name.clone(),
            label: entry.name.clone(),
            kind: "skill",
            timestamp: usage_ts.or_else(|| journey_file_mtime(&entry.path)),
            category,
            use_count: record
                .get("use_count")
                .and_then(|value| value.as_i64())
                .unwrap_or(0),
            state: record
                .get("state")
                .and_then(|value| value.as_str())
                .unwrap_or("active")
                .to_owned(),
            created_by: record
                .get("created_by")
                .and_then(|value| value.as_str())
                .map(str::to_owned),
            pinned: record
                .get("pinned")
                .and_then(|value| value.as_bool())
                .unwrap_or(false),
            memory_source: None,
            related: journey_related_skills(&frontmatter),
        });
    }
    nodes
}

/// Memory cards from `memories/MEMORY.md` then `USER.md` (upstream
/// `_memory_cards`): every parsed entry is one card; the timestamp
/// is the file mtime plus the per-file entry index, the id carries
/// the global card index + entry fingerprint.
fn journey_memory_nodes(home: &Path) -> Vec<JourneyNode> {
    let mut nodes = Vec::new();
    for (file_name, source) in [("MEMORY.md", "memory"), ("USER.md", "profile")] {
        let path = home.join("memories").join(file_name);
        let Some(file_ts) = journey_file_mtime(&path) else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        for (chunk_idx, chunk) in hermes_context::parse_entries(text).iter().enumerate() {
            let global_index = nodes.len();
            let first_line = chunk
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .trim_start_matches('#')
                .trim();
            let title = if first_line.chars().count() > 80 {
                let truncated: String = first_line.chars().take(80).collect();
                format!("{truncated}…")
            } else {
                first_line.to_owned()
            };
            nodes.push(JourneyNode {
                id: format!(
                    "memory:{source}:{global_index}:{}",
                    journey_memory_fingerprint(chunk)
                ),
                label: title,
                kind: "memory",
                timestamp: Some(file_ts + chunk_idx as i64),
                category: "memory".to_owned(),
                use_count: 0,
                state: "active".to_owned(),
                created_by: Some("memory".to_owned()),
                pinned: false,
                memory_source: Some(source),
                related: Vec::new(),
            });
        }
    }
    nodes
}

/// Journey payload (upstream `build_learning_graph` shape): nodes,
/// related-skill edges (both endpoints present), clusters, memory
/// card bodies are omitted in this build (ids/titles carry through),
/// and density stats over the shown nodes. Lexical memory→skill
/// edges are not computed here (named in `subset_note`).
pub(crate) fn journey_payload(home: &Path, roots: &[PathBuf]) -> serde_json::Value {
    let skills = journey_skill_nodes(home, roots);
    let mut nodes: Vec<JourneyNode> = skills.clone();
    let memory = journey_memory_nodes(home);
    let memory_count = memory.len();
    nodes.extend(memory);
    // Related edges (undirected, deduped, first-seen order).
    let names: Vec<&str> = skills.iter().map(|node| node.id.as_str()).collect();
    let mut edges: Vec<serde_json::Value> = Vec::new();
    let mut seen_edges: Vec<(String, String)> = Vec::new();
    for node in &skills {
        for target in &node.related {
            if names.contains(&target.as_str()) && target != &node.id {
                let pair = (
                    node.id.clone().min(target.clone()),
                    node.id.clone().max(target.clone()),
                );
                if !seen_edges.contains(&pair) {
                    seen_edges.push(pair.clone());
                    edges.push(serde_json::json!({
                        "source": pair.0, "target": pair.1,
                    }));
                }
            }
        }
    }
    let mut cluster_counts: BTreeMap<String, usize> = BTreeMap::new();
    for node in &nodes {
        *cluster_counts.entry(node.category.clone()).or_default() += 1;
    }
    let mut clusters: Vec<_> = cluster_counts.into_iter().collect();
    clusters.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let linked: std::collections::BTreeSet<&str> = seen_edges
        .iter()
        .flat_map(|(a, b)| [a.as_str(), b.as_str()])
        .collect();
    let node_total = skills.len().max(1);
    serde_json::json!({
        "nodes": nodes.iter().map(|node| node.to_dict()).collect::<Vec<_>>(),
        "edges": edges,
        "clusters": clusters.iter().map(|(category, count)| {
            serde_json::json!({ "category": category, "count": count })
        }).collect::<Vec<_>>(),
        "memory": [],
        "stats": {
            "nodes": skills.len(),
            "related_edges": edges.len(),
            "edges_per_node": (edges.len() as f64 / node_total as f64 * 1000.0).round() / 1000.0,
            "linked_nodes": linked.len(),
            "isolated_pct": ((node_total - linked.len()) as f64 / node_total as f64 * 100.0 * 10.0).round() / 10.0,
            "categories": clusters.len(),
            "agent_created": skills.iter().filter(|n| n.created_by.as_deref() == Some("agent")).count(),
            "used": skills.iter().filter(|n| n.use_count > 0).count(),
            "memory_nodes": memory_count,
            "memory_skill_edges": 0,
            "learned_skills": skills.len(),
        },
        "subset_note": "profile skills are listed without the upstream usage-signal filter; lexical memory-to-skill edges and constellation rendering are not available in this build",
    })
}

/// Nodes sorted oldest-first (upstream `list` ordering; untimestamped
/// nodes sort last, stable in build order).
pub(crate) fn journey_sorted_nodes(payload: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut nodes: Vec<serde_json::Value> = payload
        .get("nodes")
        .and_then(|value| value.as_array())
        .cloned()
        .unwrap_or_default();
    nodes.sort_by_key(|node| {
        node.get("timestamp")
            .and_then(|value| value.as_i64())
            .unwrap_or(i64::MAX)
    });
    nodes
}

/// `journey list` lines (upstream `_cmd_list`): `<id>  <glyph>
/// <label>  <date>` with ◆ for memory, ● for skills.
fn journey_list_lines(payload: &serde_json::Value) -> Vec<String> {
    let nodes = journey_sorted_nodes(payload);
    if nodes.is_empty() {
        return vec!["No learning yet.".to_owned()];
    }
    nodes
        .iter()
        .map(|node| {
            let glyph = if node.get("kind").and_then(|v| v.as_str()) == Some("memory") {
                "◆"
            } else {
                "●"
            };
            let date = node
                .get("timestamp")
                .and_then(|value| value.as_i64())
                .map(iso_date_from_epoch)
                .unwrap_or_default();
            format!(
                "{}  {glyph} {}  {date}",
                node.get("id").and_then(|v| v.as_str()).unwrap_or(""),
                node.get("label").and_then(|v| v.as_str()).unwrap_or("")
            )
            .trim_end()
            .to_owned()
        })
        .collect()
}

/// `hermes journey` show lines: plain-text chronological timeline
/// (oldest at top) honoring `--reveal` (nodes past the reveal
/// cutoff are hidden) with a summary footer.
fn journey_show_lines(payload: &serde_json::Value, args: &JourneyArgs) -> Vec<String> {
    journey_show_lines_at(payload, args.reveal.unwrap_or(1.0))
}

/// Show lines at one reveal point (09-G11): the `--play`
/// renderer calls this per frame, the static path once.
fn journey_show_lines_at(payload: &serde_json::Value, reveal: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let nodes = journey_sorted_nodes(payload);
    if nodes.is_empty() {
        lines.push(
            "No learning yet — use Hermes a while and your learned skills and memories will start mapping out here."
                .to_owned(),
        );
        return lines;
    }
    let reveal = reveal.clamp(0.0, 1.0);
    let timestamps: Vec<i64> = nodes
        .iter()
        .filter_map(|node| node.get("timestamp").and_then(|v| v.as_i64()))
        .collect();
    let (min_ts, max_ts) = match (timestamps.iter().min(), timestamps.iter().max()) {
        (Some(min), Some(max)) => (*min, *max),
        _ => (0, 0),
    };
    let cutoff = min_ts + ((max_ts - min_ts) as f64 * reveal) as i64;
    lines.push("✦ Journey · learned skills & memories over time".to_owned());
    lines.push(String::new());
    let mut visible = 0usize;
    for node in &nodes {
        let ts = node.get("timestamp").and_then(|v| v.as_i64());
        let shown = match ts {
            None => reveal >= 1.0,
            Some(value) => value <= cutoff,
        };
        if !shown {
            continue;
        }
        visible += 1;
        let glyph = if node.get("kind").and_then(|v| v.as_str()) == Some("memory") {
            "◆"
        } else {
            "●"
        };
        let date = ts
            .map(iso_date_from_epoch)
            .unwrap_or_else(|| "—".to_owned());
        lines.push(format!(
            "  {date}  {glyph} {}",
            node.get("label").and_then(|v| v.as_str()).unwrap_or("")
        ));
    }
    lines.push(String::new());
    let pct = (reveal * 100.0).round() as i64;
    lines.push(format!(
        "  {} revealed · {pct}% · {} node(s) total",
        visible,
        nodes.len()
    ));
    if let Some(stats) = payload.get("stats") {
        lines.push(format!(
            "  {} learned skill(s), {} memory node(s), {} related edge(s)",
            stats
                .get("learned_skills")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            stats
                .get("memory_nodes")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            stats
                .get("related_edges")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        ));
    }
    lines
}

/// Frames in one `journey show --play` build-up (09-G11):
/// reveal sweeps 0→1 oldest-first at the selected fps.
const JOURNEY_PLAY_FRAMES: usize = 42;

/// Default `--play` frame rate; `--fps` clamps to 1–60.
const JOURNEY_PLAY_FPS_DEFAULT: u32 = 12;

/// One player tick decision: advance to the next frame or exit
/// playback (Esc), leaving the current frame behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlayTick {
    Next,
    Exit,
}

/// Resolve the `--play` frame rate (default 12, bounded 1–60).
fn journey_play_fps(fps: Option<u32>) -> u32 {
    fps.unwrap_or(JOURNEY_PLAY_FPS_DEFAULT).clamp(1, 60)
}

/// Render every `--play` frame: the timeline revealed oldest-
/// first in stable timestamp order, 42 frames total. The frame
/// count is fixed; `fps` only paces the player.
fn journey_play_frames(payload: &serde_json::Value, fps: u32) -> Vec<Vec<String>> {
    let _ = fps;
    (0..JOURNEY_PLAY_FRAMES)
        .map(|index| {
            journey_show_lines_at(payload, index as f64 / (JOURNEY_PLAY_FRAMES - 1) as f64)
        })
        .collect()
}

/// Drive `--play` frames through `emit`, asking `tick` after
/// each frame whether to advance or exit. The clock lives in
/// `tick`, so tests inject a fixed script with no wall waits.
fn journey_play_loop(
    payload: &serde_json::Value,
    fps: u32,
    emit: &mut dyn FnMut(&[String]),
    tick: &mut dyn FnMut() -> PlayTick,
) {
    for frame in journey_play_frames(payload, fps) {
        emit(&frame);
        if tick() == PlayTick::Exit {
            break;
        }
    }
}

/// Play the build-up on a TTY: raw mode + per-frame redraw at
/// `fps`, Esc exits early, and terminal flags restore on every
/// exit path (the `RawGuard` drop). The current frame stays on
/// screen afterwards.
fn journey_play_on_tty(payload: &serde_json::Value, fps: u32) -> ExitCode {
    use std::io::Write;
    if let Err(error) = crossterm::terminal::enable_raw_mode() {
        eprintln!("note: cannot animate journey ({error}); showing the final static frame");
        for line in journey_show_lines_at(payload, 1.0) {
            println!("{line}");
        }
        return ExitCode::SUCCESS;
    }
    struct RawGuard;
    impl Drop for RawGuard {
        fn drop(&mut self) {
            let _ = crossterm::terminal::disable_raw_mode();
        }
    }
    let _guard = RawGuard;
    let mut stdout = std::io::stdout();
    let _ = crossterm::execute!(stdout, crossterm::cursor::Hide);
    let frame_time = std::time::Duration::from_secs_f64(1.0 / f64::from(fps));
    let mut emit = |frame: &[String]| {
        let _ = crossterm::execute!(
            stdout,
            crossterm::terminal::Clear(crossterm::terminal::ClearType::All),
            crossterm::cursor::MoveTo(0, 0)
        );
        for line in frame {
            let _ = writeln!(stdout, "{line}");
        }
        let _ = stdout.flush();
    };
    let mut tick = || {
        let done = crossterm::event::poll(frame_time).ok().unwrap_or(false)
            && matches!(
                crossterm::event::read(),
                Ok(crossterm::event::Event::Key(key))
                    if key.code == crossterm::event::KeyCode::Esc
            );
        if done { PlayTick::Exit } else { PlayTick::Next }
    };
    journey_play_loop(payload, fps, &mut emit, &mut tick);
    let _ = crossterm::execute!(stdout, crossterm::cursor::Show);
    ExitCode::SUCCESS
}

/// `hermes journey` at the selected profile (integration entrypoint;
/// aliases `learning` / `memory-graph` are clap aliases upstream).
pub fn run_journey(profile: &str, args: JourneyArgs) -> ExitCode {
    let paths = match crate::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let roots = crate::skills_roots_for_paths(&paths);
    run_journey_at_home(&paths.profile_home, &roots, &args)
}

/// `hermes journey` over one profile home + skills roots (tests
/// drive this directly). `delete`/`edit` refuse by name: no
/// mutation surface exists for learned nodes in this build.
/// A journey node resolved for mutation: its label
/// (operator-facing) and its current content (the
/// compare-and-swap baseline).
enum JourneyDetail {
    Memory {
        target: hermes_context::MemoryTarget,
        file_name: &'static str,
        before: String,
        label: String,
    },
    Skill {
        name: String,
        content: String,
    },
}

impl JourneyDetail {
    fn label(&self) -> &str {
        match self {
            JourneyDetail::Memory { label, .. } => label,
            JourneyDetail::Skill { name, .. } => name,
        }
    }

    fn content(&self) -> &str {
        match self {
            JourneyDetail::Memory { before, .. } => before,
            JourneyDetail::Skill { content, .. } => content,
        }
    }

    fn is_skill(&self) -> bool {
        matches!(self, JourneyDetail::Skill { .. })
    }
}

/// Resolve a journey node id to its current detail (upstream
/// `journey._lookup_node` + `learning_mutations._locate_memory`).
/// Memory ids resolve by fingerprint when present — the stored
/// index may have shifted — and positionally otherwise, with the
/// same staleness checks. Skills resolve by name among the
/// profile tier only. Failures are operator messages that never
/// echo entry content.
fn journey_resolve_node(
    home: &Path,
    roots: &[PathBuf],
    node_id: &str,
) -> Result<JourneyDetail, String> {
    if let Some(rest) = node_id.strip_prefix("memory:") {
        return journey_resolve_memory(home, node_id, rest);
    }
    journey_resolve_skill(home, roots, node_id)
}

/// Resolve `memory:<source>:<index>[:<fingerprint>]` against the
/// current owner file (same read pipeline as
/// [`journey_memory_nodes`], so fingerprints agree).
fn journey_resolve_memory(home: &Path, node_id: &str, rest: &str) -> Result<JourneyDetail, String> {
    let bad_id = || format!("bad memory node id: {node_id:?}");
    let mut parts = rest.split(':');
    let (source, index_text, fingerprint) =
        match (parts.next(), parts.next(), parts.next(), parts.next()) {
            (Some(source), Some(index), fingerprint, None) => {
                (source, index, fingerprint.filter(|fp| !fp.is_empty()))
            }
            _ => return Err(bad_id()),
        };
    let target = match source {
        "memory" => hermes_context::MemoryTarget::Memory,
        "profile" => hermes_context::MemoryTarget::User,
        _ => return Err(bad_id()),
    };
    let global_index: usize = index_text.parse().map_err(|_| bad_id())?;
    let file_name = target.file_name();
    let path = home.join("memories").join(file_name);
    if !path.exists() {
        return Err(format!("{file_name} not found"));
    }
    let raw =
        std::fs::read_to_string(&path).map_err(|_| format!("{file_name} is not valid UTF-8"))?;
    let text = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let chunks = hermes_context::parse_entries(text);
    let chunk = match fingerprint {
        Some(wanted) => {
            let matches: Vec<&String> = chunks
                .iter()
                .filter(|c| journey_memory_fingerprint(c) == wanted)
                .collect();
            match matches.len() {
                0 => {
                    return Err("memory node id is stale — refresh the graph".to_owned());
                }
                1 => matches[0].clone(),
                count => {
                    return Err(format!(
                        "memory fingerprint is ambiguous ({count} identical entries) — remove duplicates and retry"
                    ));
                }
            }
        }
        None => {
            let cards = journey_memory_nodes(home);
            let Some(card) = cards.get(global_index) else {
                return Err(format!("memory index {global_index} out of range"));
            };
            if card.memory_source != Some(source) {
                return Err("memory node id is stale — refresh the graph".to_owned());
            }
            let memory_cards = cards
                .iter()
                .filter(|c| c.memory_source == Some("memory"))
                .count();
            let local = if source == "memory" {
                global_index
            } else {
                global_index.saturating_sub(memory_cards)
            };
            chunks
                .get(local)
                .cloned()
                .ok_or_else(|| format!("memory index {global_index} out of range"))?
        }
    };
    let label: String = chunk
        .lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(80)
        .collect();
    Ok(JourneyDetail::Memory {
        target,
        file_name,
        before: chunk,
        label,
    })
}

/// Resolve a skill name among the profile tier (upstream
/// `learning_mutations` skill detail). Anything else — absent,
/// bundled, or another tier — refuses without touching it.
fn journey_resolve_skill(
    home: &Path,
    roots: &[PathBuf],
    node_id: &str,
) -> Result<JourneyDetail, String> {
    let ctx = hermes_skills::ManageContext::new(roots.to_vec(), home);
    let entry = hermes_skills::manage::find_skill(&ctx, node_id);
    match entry {
        None => Err(format!("skill '{node_id}' not found")),
        Some(entry) if entry.tier != hermes_skills::RootTier::Profile => Err(format!(
            "skill '{node_id}' is not a profile skill and cannot be changed here"
        )),
        Some(entry) => {
            let raw = std::fs::read(&entry.path)
                .map_err(|_| format!("SKILL.md missing for '{node_id}'"))?;
            let text =
                String::from_utf8(raw).map_err(|_| format!("SKILL.md missing for '{node_id}'"))?;
            Ok(JourneyDetail::Skill {
                name: node_id.to_owned(),
                content: text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned(),
            })
        }
    }
}

/// Apply a memory delete/edit against the current owner file.
/// The store re-reads and compares under its write lock; only
/// the exact `before` text mutates.
fn journey_mutate_memory(
    home: &Path,
    target: hermes_context::MemoryTarget,
    file_name: &str,
    before: &str,
    replacement: Option<&str>,
) -> (bool, String) {
    let caps = hermes_context::MemoryCaps::for_target(target);
    let mut store = hermes_context::MemoryStore::file_backed(
        target,
        caps,
        home.join("memories").join(file_name),
    );
    match store.replace_exact(before, replacement) {
        Ok(()) => (
            true,
            if replacement.is_some() {
                format!("updated memory in {file_name}")
            } else {
                format!("deleted memory from {file_name}")
            },
        ),
        Err(err) => (false, err.to_string()),
    }
}

/// Apply a skill edit/delete through the skill manager (its
/// locked/pinned/essential guards apply unchanged).
fn journey_mutate_skill(
    home: &Path,
    roots: &[PathBuf],
    name: &str,
    replacement: Option<&str>,
) -> (bool, String) {
    let ctx = hermes_skills::ManageContext::new(roots.to_vec(), home);
    let op = hermes_skills::ManageOp {
        action: if replacement.is_some() {
            "edit".to_owned()
        } else {
            "delete".to_owned()
        },
        name: name.to_owned(),
        content: replacement.map(str::to_owned),
        ..Default::default()
    };
    let payload = hermes_skills::apply_manage_op(&ctx, None, &op);
    let ok = payload.get("success").and_then(serde_json::Value::as_bool) == Some(true);
    let message = payload
        .get(if ok { "message" } else { "error" })
        .and_then(serde_json::Value::as_str)
        .unwrap_or(if ok { "done" } else { "skill operation failed" })
        .to_owned();
    (ok, message)
}

/// `journey delete <node> [--yes]` (upstream
/// `journey._cmd_delete`): resolve, confirm, mutate. The
/// confirmation reads from `input` (stdin in production);
/// EOF/decline aborts with exit 1 and no mutation.
fn journey_cmd_delete(
    home: &Path,
    roots: &[PathBuf],
    node: &str,
    yes: bool,
    input: &mut dyn BufRead,
) -> ExitCode {
    let detail = match journey_resolve_node(home, roots, node) {
        Ok(detail) => detail,
        Err(message) => {
            println!("  {message}");
            return ExitCode::FAILURE;
        }
    };
    if !yes {
        print!("  Delete {:?}? [y/N] ", detail.label());
        if std::io::stdout().flush().is_err() {
            println!("  aborted");
            return ExitCode::FAILURE;
        }
        let mut answer = String::new();
        match input.read_line(&mut answer) {
            Ok(0) => {
                println!("  aborted");
                return ExitCode::FAILURE;
            }
            Err(_) => {
                println!("  aborted");
                return ExitCode::FAILURE;
            }
            Ok(_) => {
                if !["y", "yes"].contains(&answer.trim().to_ascii_lowercase().as_str()) {
                    println!("  aborted");
                    return ExitCode::FAILURE;
                }
            }
        }
    }
    let (ok, message) = match &detail {
        JourneyDetail::Memory {
            target,
            file_name,
            before,
            ..
        } => journey_mutate_memory(home, *target, file_name, before, None),
        JourneyDetail::Skill { name, .. } => journey_mutate_skill(home, roots, name, None),
    };
    println!("  {message}");
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `journey edit <node>` (upstream `journey._cmd_edit`): resolve,
/// prefill the editor, and apply only when the text changed —
/// and then only when the stored text still equals the prefill.
/// `spawn_editor` runs the operator's editor on the temp file
/// (injected for tests); its exit status is ignored, as
/// upstream.
fn journey_cmd_edit(
    home: &Path,
    roots: &[PathBuf],
    node: &str,
    spawn_editor: &dyn Fn(&Path) -> std::io::Result<()>,
) -> ExitCode {
    let detail = match journey_resolve_node(home, roots, node) {
        Ok(detail) => detail,
        Err(message) => {
            println!("  {message}");
            return ExitCode::FAILURE;
        }
    };
    let content = detail.content().to_owned();
    let suffix = if detail.is_skill() { ".md" } else { ".txt" };
    let Some(edited) = journey_open_in_editor(&content, suffix, spawn_editor) else {
        println!("  no changes");
        return ExitCode::SUCCESS;
    };
    if edited.trim() == content.trim() {
        println!("  no changes");
        return ExitCode::SUCCESS;
    }
    match &detail {
        JourneyDetail::Memory {
            target, file_name, ..
        } => {
            if edited.trim().is_empty() {
                println!("  empty memory — use delete to remove it");
                return ExitCode::FAILURE;
            }
            let (ok, message) =
                journey_mutate_memory(home, *target, file_name, &content, Some(&edited));
            println!("  {message}");
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        JourneyDetail::Skill { name, .. } => {
            let (ok, message) = journey_mutate_skill(home, roots, name, Some(&edited));
            println!("  {message}");
            if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

/// Resolved node facts for the TUI overlay (09-G11): the same
/// F7 resolution without CLI printing.
pub(crate) struct JourneyTuiDetail {
    pub label: String,
    pub content: String,
    pub is_skill: bool,
}

/// Resolve one node for the TUI (labels/content for detail and
/// edit prefill; errors are display-ready).
pub(crate) fn journey_resolve_for_tui(
    home: &Path,
    roots: &[PathBuf],
    node: &str,
) -> Result<JourneyTuiDetail, String> {
    let detail = journey_resolve_node(home, roots, node)?;
    Ok(JourneyTuiDetail {
        label: detail.label().to_owned(),
        content: detail.content().to_owned(),
        is_skill: detail.is_skill(),
    })
}

/// Delete one node for the TUI (the overlay confirms first).
/// Returns the F7 result message on success.
pub(crate) fn journey_delete_for_tui(
    home: &Path,
    roots: &[PathBuf],
    node: &str,
) -> Result<String, String> {
    let detail = journey_resolve_node(home, roots, node)?;
    let (ok, message) = match &detail {
        JourneyDetail::Memory {
            target,
            file_name,
            before,
            ..
        } => journey_mutate_memory(home, *target, file_name, before, None),
        JourneyDetail::Skill { name, .. } => journey_mutate_skill(home, roots, name, None),
    };
    if ok { Ok(message) } else { Err(message) }
}

/// Apply a TUI editor result with the F7 guards: no-change is a
/// no-op, an empty memory is refused (delete removes), and the
/// stored text must still equal the prefill (memory replaces
/// exact; skills go through the manager unchanged).
pub(crate) fn journey_apply_edit_for_tui(
    home: &Path,
    roots: &[PathBuf],
    node: &str,
    edited: &str,
) -> Result<String, String> {
    let detail = journey_resolve_node(home, roots, node)?;
    let content = detail.content().to_owned();
    if edited.trim() == content.trim() {
        return Ok("no changes".to_owned());
    }
    match &detail {
        JourneyDetail::Memory {
            target, file_name, ..
        } => {
            if edited.trim().is_empty() {
                return Err("empty memory — use delete to remove it".to_owned());
            }
            let (ok, message) =
                journey_mutate_memory(home, *target, file_name, &content, Some(edited));
            if ok { Ok(message) } else { Err(message) }
        }
        JourneyDetail::Skill { name, .. } => {
            let (ok, message) = journey_mutate_skill(home, roots, name, Some(edited));
            if ok { Ok(message) } else { Err(message) }
        }
    }
}

/// Seed a private temp file, run the editor on it, and read the
/// result back (upstream `journey._open_in_editor`). Spawn and
/// read failures print `editor failed` and yield `None`; the
/// editor's exit status is ignored. The temp file is always
/// removed.
fn journey_open_in_editor(
    seed: &str,
    suffix: &str,
    spawn_editor: &dyn Fn(&Path) -> std::io::Result<()>,
) -> Option<String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut path = std::env::temp_dir();
    path.push(format!(
        "hermes-journey-{}-{}{suffix}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let failed = |err: std::io::Error| {
        println!("  editor failed: {err}");
        std::fs::remove_file(&path).ok();
        None
    };
    if let Err(err) = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .and_then(|mut file| {
            use std::io::Write;
            file.write_all(seed.as_bytes())
        })
    {
        return failed(err);
    }
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    if let Err(err) = spawn_editor(&path) {
        return failed(err);
    }
    let raw = match std::fs::read(&path) {
        Ok(raw) => raw,
        Err(err) => return failed(err),
    };
    std::fs::remove_file(&path).ok();
    match String::from_utf8(raw) {
        Ok(text) => Some(text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned()),
        Err(err) => {
            println!("  editor failed: {err}");
            None
        }
    }
}

/// Operator's editor argv: `$EDITOR`, else `$VISUAL`, else `vi`
/// (upstream `_open_in_editor`).
fn journey_editor_argv() -> Vec<String> {
    let editor = std::env::var("EDITOR")
        .ok()
        .filter(|e| !e.trim().is_empty())
        .or_else(|| {
            std::env::var("VISUAL")
                .ok()
                .filter(|e| !e.trim().is_empty())
        })
        .unwrap_or_else(|| "vi".to_owned());
    let argv: Vec<String> = editor.split_whitespace().map(str::to_owned).collect();
    if argv.is_empty() {
        vec!["vi".to_owned()]
    } else {
        argv
    }
}

pub fn run_journey_at_home(home: &Path, roots: &[PathBuf], args: &JourneyArgs) -> ExitCode {
    match &args.command {
        Some(JourneyCommand::Delete(delete)) => {
            let stdin = std::io::stdin();
            let mut input = stdin.lock();
            return journey_cmd_delete(home, roots, &delete.node, delete.yes, &mut input);
        }
        Some(JourneyCommand::Edit(edit)) => {
            let argv = journey_editor_argv();
            return journey_cmd_edit(home, roots, &edit.node, &|path| {
                std::process::Command::new(&argv[0])
                    .args(&argv[1..])
                    .arg(path)
                    .status()
                    .map(|_| ())
            });
        }
        _ => {}
    }
    let payload = journey_payload(home, roots);
    if args.json && args.command.is_none() {
        println!(
            "{}",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string())
        );
        return ExitCode::SUCCESS;
    }
    // `--play` animates on a TTY; anywhere else it prints the
    // same final frame the static path would.
    if args.play && args.command.is_none() && std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        return journey_play_on_tty(&payload, journey_play_fps(args.fps));
    }
    let lines = match &args.command {
        Some(JourneyCommand::List) => journey_list_lines(&payload),
        _ => journey_show_lines(&payload, args),
    };
    for line in &lines {
        println!("{line}");
    }
    ExitCode::SUCCESS
}

// ---- prompt-size: fixed prompt budget report (offline) ----
//
// Upstream `hermes_cli/prompt_size.py` builds a real inspection
// agent offline and measures `build_system_prompt_parts` + tool
// schema JSON. This build assembles the same facts `seed_system_once`
// (main.rs) seeds a fresh chat session with — SOUL identity capped
// identically, memory gates/limits from profile config, skills index
// in the identical rendered format — through `hermes-context`, and
// measures the core tool registry's definitions. Byte/char counts
// are exact for the assembled text; token counts come from
// `hermes_context::estimate_tokens` and are labeled estimates.

/// `{chars, bytes}` size object (upstream `_size`).
fn prompt_size_of(text: &str) -> serde_json::Value {
    serde_json::json!({ "chars": text.chars().count(), "bytes": text.len() })
}

/// Skills index text in the exact volatile-tier format the chat seed
/// builds (`build_skills_index` in main.rs, ctx-less over `roots`):
/// profile root first, description whitespace-collapsed and capped
/// at 200 chars. Returns `(index_text, entries)` for attribution.
fn prompt_skills_index(home: &Path, roots: &[PathBuf]) -> (String, Vec<hermes_skills::SkillEntry>) {
    if roots.is_empty() {
        return (String::new(), Vec::new());
    }
    let skill_roots: Vec<hermes_skills::SkillRoot> = roots
        .iter()
        .enumerate()
        .map(|(index, path)| {
            hermes_skills::SkillRoot::new(
                path.clone(),
                if index == 0 {
                    hermes_skills::RootTier::Profile
                } else {
                    hermes_skills::RootTier::Bundled
                },
            )
        })
        .collect();
    let bundles_dir = roots
        .get(1)
        .and_then(|path| path.parent())
        .map(|parent| parent.join("bundles"))
        .unwrap_or_else(|| home.join("bundles"));
    let Ok((manager, _report)) =
        hermes_skills::SkillsManager::discover(&skill_roots, &bundles_dir, None, None)
    else {
        return (String::new(), Vec::new());
    };
    let entries = manager.entries().to_vec();
    if entries.is_empty() {
        return (String::new(), entries);
    }
    let mut out = String::from("## Skills\n<available_skills>\n");
    for entry in &entries {
        let desc: String = entry
            .description
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let desc: String = desc.chars().take(200).collect();
        out.push_str(&format!("  - {}: {}\n", entry.name, desc.trim_end()));
    }
    out.push_str("</available_skills>");
    (out, entries)
}

/// Extract the `<available_skills>…</available_skills>` block, if
/// present (upstream `_SKILLS_BLOCK_RE` search; no regex needed for
/// a literal fence).
fn prompt_extract_skills_block(text: &str) -> String {
    let Some(start) = text.find("<available_skills>") else {
        return String::new();
    };
    let Some(end) = text[start..].find("</available_skills>") else {
        return String::new();
    };
    text[start..start + end + "</available_skills>".len()].to_owned()
}

/// Compute the prompt-size breakdown payload for one profile home.
/// `Err` only when the core tool registry cannot build (the prompt
/// assembly itself fails open per-target like the chat seed).
fn prompt_breakdown(
    home: &Path,
    roots: &[PathBuf],
    profile_name: &str,
    platform_requested: &str,
) -> Result<serde_json::Value, String> {
    let mut notes: Vec<String> = Vec::new();
    let config = read_profile_config_value(home).unwrap_or_else(|_| serde_json::json!({}));
    let memory_config = config.get("memory").cloned();
    let memory_enabled = memory_config
        .as_ref()
        .and_then(|section| section.get("memory_enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let user_profile_enabled = memory_config
        .as_ref()
        .and_then(|section| section.get("user_profile_enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let memory_char_limit = memory_config
        .as_ref()
        .and_then(|section| section.get("memory_char_limit"))
        .and_then(serde_json::Value::as_u64)
        .filter(|value| *value > 0)
        .map(|value| value as usize)
        .unwrap_or(hermes_context::DEFAULT_MEMORY_CHAR_LIMIT);
    let user_char_limit = memory_config
        .as_ref()
        .and_then(|section| section.get("user_char_limit"))
        .and_then(serde_json::Value::as_u64)
        .filter(|value| *value > 0)
        .map(|value| value as usize)
        .unwrap_or(hermes_context::DEFAULT_USER_CHAR_LIMIT);
    let identity: String = std::fs::read_to_string(home.join("SOUL.md"))
        .map(|text| {
            text.trim()
                .chars()
                .take(crate::SOUL_IDENTITY_CHAR_LIMIT)
                .collect()
        })
        .unwrap_or_default();
    let (skills_index_text, skill_entries) = prompt_skills_index(home, roots);
    let mut load_facts = |target: hermes_context::MemoryTarget| -> Vec<String> {
        match hermes_context::load_profile_memory_facts(home, target) {
            Ok(facts) => facts,
            Err(err) => {
                notes.push(format!(
                    "could not read {} ({err}); measured without it",
                    home.join("memories").join(target.file_name()).display()
                ));
                Vec::new()
            }
        }
    };
    let memory_facts = if memory_enabled {
        load_facts(hermes_context::MemoryTarget::Memory)
    } else {
        Vec::new()
    };
    let user_facts = if user_profile_enabled {
        load_facts(hermes_context::MemoryTarget::User)
    } else {
        Vec::new()
    };
    // Core tool definitions (the shared registry chat turns also
    // build on). CLI-layered tools (memory, cronjob, session_search,
    // todo_list, delegate_task, clarify) register on top of this in
    // chat and are NOT included — their schema bytes are excluded by
    // name in the notes so the total never reads as the full wire.
    // MCP host binding intentionally absent: this surface only reads definitions for prompt-budget accounting, so no turn runs here.
    let registry = hermes_agent::turn_factory::build_core_tool_registry(roots, home, None)?;
    let definitions = registry.definitions();
    let tool_names: Vec<String> = definitions
        .iter()
        .filter_map(|definition| {
            definition
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(|name| name.as_str())
                .map(str::to_owned)
        })
        .collect();
    let model = hermes_agent::turn_factory::config_model_at(home).unwrap_or_default();
    let facts = hermes_context::PromptFacts {
        identity,
        version: crate::REPO_VERSION.trim().to_owned(),
        home_display: home.display().to_string(),
        profile_name: profile_name.to_owned(),
        date: crate::utc_today_string(),
        model: model.clone(),
        skills_index_text,
        tool_names,
        memory_enabled,
        user_profile_enabled,
        memory_facts: memory_facts.clone(),
        user_facts: user_facts.clone(),
        memory_char_limit,
        user_char_limit,
        platform: "cli".to_owned(),
        ..Default::default()
    };
    let parts = hermes_context::assemble_system_prompt_parts(&facts);
    let full = hermes_context::assemble_system_prompt(&facts);
    let skills_index = {
        let from_volatile = prompt_extract_skills_block(&parts.volatile);
        if from_volatile.is_empty() {
            prompt_extract_skills_block(&parts.stable)
        } else {
            from_volatile
        }
    };
    let memory_block = if memory_enabled {
        hermes_context::render_block(
            hermes_context::MemoryTarget::Memory,
            &memory_facts,
            &hermes_context::MemoryCaps::for_target(hermes_context::MemoryTarget::Memory),
        )
    } else {
        String::new()
    };
    let user_block = if user_profile_enabled {
        hermes_context::render_block(
            hermes_context::MemoryTarget::User,
            &user_facts,
            &hermes_context::MemoryCaps::for_target(hermes_context::MemoryTarget::User),
        )
    } else {
        String::new()
    };
    notes.push(
        "tool schemas are the core registry definitions; CLI-layered tools (memory, cronjob, session_search, todo_list, delegate_task, clarify) are not included"
            .to_owned(),
    );
    notes.push(
        "memory/user block sizes use render_block with default caps; assembled-tier sizes are exact"
            .to_owned(),
    );
    notes.push(
        "estimated_tokens values are estimates from hermes_context::estimate_tokens, not tokenizer output"
            .to_owned(),
    );
    let platform_simulated = platform_requested == "cli";
    if !platform_simulated {
        notes.push(format!(
            "platform {platform_requested:?} composition is not available in this build; the cli composition is reported instead"
        ));
    }
    // Per-skill breakdown: SKILL.md bytes (read cost) vs attributed
    // index-line bytes in the generated index (always-on cost).
    let index_lines: Vec<&str> = facts.skills_index_text.lines().collect();
    let mut skills_breakdown: Vec<serde_json::Value> = skill_entries
        .iter()
        .map(|entry| {
            let line_bytes = index_lines
                .iter()
                .find(|line| {
                    line.trim_start()
                        .strip_prefix("- ")
                        .is_some_and(|row| row.starts_with(&format!("{}:", entry.name)))
                })
                .map(|line| line.len())
                .unwrap_or(0);
            let md_bytes = std::fs::metadata(&entry.path).map(|meta| meta.len()).ok();
            serde_json::json!({
                "name": entry.name,
                "index_line_bytes": line_bytes,
                "skill_md_bytes": md_bytes,
                "path": entry.path.display().to_string(),
            })
        })
        .collect();
    skills_breakdown.sort_by(|a, b| {
        let bytes = |row: &serde_json::Value| {
            row.get("skill_md_bytes")
                .and_then(|value| value.as_u64())
                .unwrap_or(0)
        };
        bytes(b).cmp(&bytes(a)).then_with(|| {
            a.get("name")
                .and_then(|value| value.as_str())
                .unwrap_or("")
                .cmp(b.get("name").and_then(|value| value.as_str()).unwrap_or(""))
        })
    });
    // Per-tool breakdown (largest first; ToolSpec carries no toolset,
    // so upstream's toolset grouping has no backing field here).
    let mut tools_breakdown: Vec<serde_json::Value> = definitions
        .iter()
        .map(|definition| {
            let name = definition
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(|value| value.as_str())
                .unwrap_or("")
                .to_owned();
            serde_json::json!({
                "tool": name,
                "json_bytes": serde_json::to_string(definition).map(|text| text.len()).unwrap_or(0),
            })
        })
        .collect();
    tools_breakdown.sort_by(|a, b| {
        let bytes = |row: &serde_json::Value| {
            row.get("json_bytes")
                .and_then(|value| value.as_u64())
                .unwrap_or(0)
        };
        bytes(b).cmp(&bytes(a)).then_with(|| {
            a.get("tool")
                .and_then(|value| value.as_str())
                .unwrap_or("")
                .cmp(b.get("tool").and_then(|value| value.as_str()).unwrap_or(""))
        })
    });
    let tools_json = serde_json::to_string(&definitions).unwrap_or_default();
    let sections: Vec<serde_json::Value> = [
        ("stable (identity/guidance/skills)", &parts.stable),
        ("context (AGENTS.md/cwd files)", &parts.context),
        ("volatile (memory/profile/timestamp)", &parts.volatile),
    ]
    .iter()
    .map(|(label, text)| serde_json::json!([*label, text.chars().count(), text.len()]))
    .collect();
    Ok(serde_json::json!({
        "platform": platform_requested,
        "platform_simulated": platform_simulated,
        "model": model,
        "system_prompt": prompt_size_of(&full),
        "estimated_tokens": hermes_context::estimate_tokens(&full),
        "skills_index": prompt_size_of(&skills_index),
        "memory": prompt_size_of(&memory_block),
        "user_profile": prompt_size_of(&user_block),
        "tools": {
            "count": definitions.len(),
            "json_bytes": tools_json.len(),
            "estimated_tokens": hermes_context::estimate_tokens(&tools_json),
        },
        "sections": sections,
        "skills_breakdown": skills_breakdown,
        "tools_breakdown": tools_breakdown,
        "notes": notes,
    }))
}

/// Human-readable prompt-size report (upstream `render_breakdown`
/// shape; token estimates labeled, approximation notes printed).
fn prompt_render_breakdown(data: &serde_json::Value) -> Vec<String> {
    let get_u64 = |key: &str| -> u64 {
        data.get(key)
            .and_then(|section| section.get("bytes"))
            .and_then(|value| value.as_u64())
            .unwrap_or(0)
    };
    let fmt_kb = |bytes: u64| format!("{:.1} KB", bytes as f64 / 1024.0);
    let sp_bytes = get_u64("system_prompt");
    let sp_chars = data
        .get("system_prompt")
        .and_then(|section| section.get("chars"))
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    let est_tokens = data
        .get("estimated_tokens")
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    let mut lines = vec![
        format!(
            "Prompt-size breakdown (platform={}, model={})",
            data.get("platform")
                .and_then(|v| v.as_str())
                .unwrap_or("cli"),
            data.get("model")
                .and_then(|v| v.as_str())
                .filter(|text| !text.is_empty())
                .unwrap_or("unset")
        ),
        String::new(),
        format!(
            "  System prompt total : {sp_bytes:>8} B  ({}, {sp_chars} chars, ≈{est_tokens} tokens est.)",
            fmt_kb(sp_bytes)
        ),
        String::new(),
        "  Major blocks:".to_owned(),
    ];
    for (label, key) in [
        ("skills index", "skills_index"),
        ("memory", "memory"),
        ("user profile", "user_profile"),
    ] {
        let bytes = get_u64(key);
        lines.push(format!(
            "    {label:<19}: {bytes:>8} B  ({})",
            fmt_kb(bytes)
        ));
    }
    lines.push(String::new());
    lines.push("  Prompt tiers:".to_owned());
    if let Some(sections) = data.get("sections").and_then(|value| value.as_array()) {
        for section in sections {
            let label = section.get(0).and_then(|v| v.as_str()).unwrap_or("");
            let bytes = section.get(2).and_then(|v| v.as_u64()).unwrap_or(0);
            lines.push(format!(
                "    {label:<36}: {bytes:>8} B  ({})",
                fmt_kb(bytes)
            ));
        }
    }
    let tools_bytes = data
        .get("tools")
        .and_then(|tools| tools.get("json_bytes"))
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    let tools_count = data
        .get("tools")
        .and_then(|tools| tools.get("count"))
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    lines.push(String::new());
    lines.push(format!(
        "  Tool schemas         : {tools_bytes:>8} B  ({}, {tools_count} tools)",
        fmt_kb(tools_bytes)
    ));
    if let Some(tools) = data
        .get("tools_breakdown")
        .and_then(|value| value.as_array())
        && !tools.is_empty()
    {
        lines.push(String::new());
        lines.push("  Tools by size (tool-schema JSON, largest first):".to_owned());
        lines.push(format!("    {:<28} {:>10}", "tool", "schema"));
        for tool in tools.iter().take(20) {
            let name = tool.get("tool").and_then(|v| v.as_str()).unwrap_or("");
            let bytes = tool.get("json_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
            lines.push(format!("    {name:<28} {bytes:>8} B"));
        }
        if tools.len() > 20 {
            lines.push(format!(
                "    … and {} more (use --json for the full list)",
                tools.len() - 20
            ));
        }
    }
    if let Some(skills) = data
        .get("skills_breakdown")
        .and_then(|value| value.as_array())
        && !skills.is_empty()
    {
        lines.push(String::new());
        lines.push(
            "  Skills by size (SKILL.md on-disk = read cost; index cost = attributed always-on bytes, largest first):"
                .to_owned(),
        );
        lines.push(format!(
            "    {:<28} {:>10}  {:>10}",
            "skill", "SKILL.md", "index cost"
        ));
        for skill in skills.iter().take(20) {
            let name = skill.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let name = if name.chars().count() > 28 {
                let truncated: String = name.chars().take(27).collect();
                format!("{truncated}…")
            } else {
                name.to_owned()
            };
            let md = match skill.get("skill_md_bytes").and_then(|v| v.as_u64()) {
                Some(bytes) => format!("{bytes:>8} B"),
                None => format!("{:>10}", "n/a"),
            };
            let index_bytes = skill
                .get("index_line_bytes")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            lines.push(format!("    {name:<28} {md}  {index_bytes:>8} B"));
        }
        if skills.len() > 20 {
            lines.push(format!(
                "    … and {} more (use --json for the full list)",
                skills.len() - 20
            ));
        }
    }
    if let Some(notes) = data.get("notes").and_then(|value| value.as_array()) {
        lines.push(String::new());
        for note in notes {
            if let Some(text) = note.as_str() {
                lines.push(format!("  note: {text}"));
            }
        }
    }
    lines
}

/// `hermes prompt-size` at the selected profile (integration
/// entrypoint). Upstream prints-and-exits-0 on computation failure;
/// this build exits 1 there (the failure is named on stderr).
pub fn run_prompt_size(profile: &str, args: PromptSizeArgs) -> ExitCode {
    let paths = match crate::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let roots = crate::skills_roots_for_paths(&paths);
    run_prompt_size_at_home(&paths.profile_home, &roots, profile, &args)
}

/// Prompt-size over one profile home + skills roots (tests drive
/// this directly).
pub fn run_prompt_size_at_home(
    home: &Path,
    roots: &[PathBuf],
    profile_name: &str,
    args: &PromptSizeArgs,
) -> ExitCode {
    match prompt_breakdown(home, roots, profile_name, &args.platform) {
        Ok(data) => {
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string())
                );
            } else {
                for line in prompt_render_breakdown(&data) {
                    println!("{line}");
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Could not compute prompt-size breakdown: {e}");
            ExitCode::FAILURE
        }
    }
}

// ---- console: curated Hermes command REPL ----
//
// Upstream `hermes_cli/console_engine.py`: a safe line REPL (never a
// raw shell) dispatching a curated command set; mutating commands
// return `confirm_required` for a [y/N] gate, shell syntax is
// rejected, and `chat`/`gateway`/`model`/… are blocked by name.
// This build ports the engine shape (builtin help/history/clear/
// exit/quit, shell-syntax rejection, blocked-top rejection,
// confirm-required flow) over the read/mutate seams this crate
// already has: version, status, doctor checks, config show/path/set,
// sessions list/stats, cron list, logs tail, profile, plus this
// module's own `hooks list|doctor|test`, `prompt-size`, `skin list`.
// Everything else refuses by name inside the REPL (the loop keeps
// running), mirroring upstream's `ConsoleResult("error", …)`.

/// Outcome of one console line (upstream `ConsoleResult` statuses).
#[derive(Debug, Clone, PartialEq)]
enum ConsoleStatus {
    Ok,
    Error,
    ConfirmRequired,
    Exit,
    Clear,
}

#[derive(Debug, Clone)]
struct ConsoleOutcome {
    status: ConsoleStatus,
    output: String,
    command: String,
    confirmation_message: String,
}

impl ConsoleOutcome {
    fn ok(output: String, command: &str) -> Self {
        Self {
            status: ConsoleStatus::Ok,
            output,
            command: command.to_owned(),
            confirmation_message: String::new(),
        }
    }
    fn error(message: String, command: &str) -> Self {
        Self {
            status: ConsoleStatus::Error,
            output: message,
            command: command.to_owned(),
            confirmation_message: String::new(),
        }
    }
}

/// Top-level words blocked in console (upstream `_BLOCKED_TOP`:
/// long-running/interactive/browser surfaces never run here).
const CONSOLE_BLOCKED_TOP: &[&str] = &[
    "acp",
    "chat",
    "claw",
    "completion",
    "dashboard",
    "desktop",
    "fallback",
    "gateway",
    "gui",
    "login",
    "logout",
    "model",
    "moa",
    "oneshot",
    "proxy",
    "serve",
    "setup",
    "uninstall",
    "update",
    "whatsapp",
    "whatsapp-cloud",
];

/// Console engine state: profile paths + command history.
struct HermesConsoleEngine {
    paths: crate::EffectivePaths,
    roots: Vec<PathBuf>,
    history: Vec<String>,
    output_limit: usize,
}

impl HermesConsoleEngine {
    fn new(paths: crate::EffectivePaths, roots: Vec<PathBuf>) -> Self {
        Self {
            paths,
            roots,
            history: Vec::new(),
            output_limit: 20_000,
        }
    }

    fn home(&self) -> &Path {
        &self.paths.profile_home
    }

    /// Supported command table for `help`: `(usage, summary, mutating)`.
    fn command_table(&self) -> Vec<(&'static str, &'static str, bool)> {
        vec![
            ("status", "Show Hermes component status (subset).", false),
            ("version", "Show Hermes version information.", false),
            ("doctor", "Run diagnostics without auto-fix.", false),
            ("logs [name] [-n N]", "Show recent Hermes logs.", false),
            ("sessions list [--limit N]", "List recent sessions.", false),
            ("sessions stats", "Show session store statistics.", false),
            ("config show", "Show current configuration.", false),
            ("config path", "Print config.yaml path.", false),
            (
                "config set <key> <value>",
                "Set a configuration value.",
                true,
            ),
            ("cron list", "List scheduled jobs.", false),
            ("profile", "Show active profile status.", false),
            ("hooks list", "List configured shell hooks.", false),
            ("hooks doctor", "Check configured shell hooks.", true),
            (
                "hooks test <event> [--execute]",
                "Validate (or with --execute, run) hooks for an event.",
                true,
            ),
            (
                "prompt-size [--json]",
                "Show the fixed prompt budget.",
                false,
            ),
            ("skin list", "List available skins.", false),
        ]
    }

    /// `help` text (upstream `help_text` shape).
    fn help_text(&self, subject: Option<&str>) -> String {
        if let Some(subject) = subject {
            for (usage, summary, _) in self.command_table() {
                if usage == subject || usage.starts_with(subject) {
                    return format!("{usage}\n{summary}");
                }
            }
            return format!("Unsupported Hermes Console command: {subject}.");
        }
        let mut lines = vec![
            "Hermes Console".to_owned(),
            String::new(),
            "Supported commands:".to_owned(),
        ];
        let mut table = self.command_table();
        table.sort_by_key(|(usage, _, _)| *usage);
        for (usage, summary, mutating) in table {
            let marker = if mutating { " *" } else { "  " };
            let summary: String = {
                let flat = summary.split_whitespace().collect::<Vec<_>>().join(" ");
                if flat.chars().count() > 76 {
                    let cut: String = flat.chars().take(73).collect();
                    format!("{}...", cut.trim_end())
                } else {
                    flat
                }
            };
            lines.push(format!("{marker} {usage:<32} {summary}"));
        }
        lines.push(String::new());
        lines.push("* requires confirmation".to_owned());
        lines.push("Built-ins: help, help <command>, history, clear, exit, quit".to_owned());
        lines.join("\n")
    }

    /// Execute one console line (upstream `execute`): shell syntax
    /// refuses, builtins answer directly, mutating commands return
    /// `ConfirmRequired` until re-executed with `confirmed=true`.
    fn execute(&mut self, raw_line: &str, confirmed: bool) -> ConsoleOutcome {
        let line = raw_line.trim();
        if line.is_empty() {
            return ConsoleOutcome::ok(String::new(), line);
        }
        let mut tokens = match split_command_line(line) {
            Ok(tokens) => tokens,
            Err(e) => {
                return ConsoleOutcome::error(format!("Could not parse command: {e}"), line);
            }
        };
        if tokens.first().map(|t| t.as_str()) == Some("hermes") {
            tokens.remove(0);
        }
        if tokens.is_empty() {
            return ConsoleOutcome::ok(self.help_text(None), line);
        }
        if console_contains_shell_syntax(line, &tokens) {
            return ConsoleOutcome::error(
                "Hermes Console does not run shell syntax. Use one supported Hermes command at a time."
                    .to_owned(),
                line,
            );
        }
        // Builtins (history/clear lines are not recorded, upstream).
        match tokens[0].as_str() {
            "help" => {
                let subject = tokens[1..].join(" ");
                let output = if subject.is_empty() {
                    self.help_text(None)
                } else {
                    self.help_text(Some(&subject))
                };
                let outcome = ConsoleOutcome::ok(output, line);
                self.history.push(line.to_owned());
                return outcome;
            }
            "history" => {
                let output = if self.history.is_empty() {
                    "No history yet.".to_owned()
                } else {
                    self.history
                        .iter()
                        .enumerate()
                        .map(|(index, cmd)| format!("{}: {cmd}", index + 1))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                return ConsoleOutcome::ok(output, line);
            }
            "clear" => {
                return ConsoleOutcome {
                    status: ConsoleStatus::Clear,
                    output: "\u{1b}[2J\u{1b}[H".to_owned(),
                    command: line.to_owned(),
                    confirmation_message: String::new(),
                };
            }
            "exit" | "quit" => {
                return ConsoleOutcome {
                    status: ConsoleStatus::Exit,
                    output: String::new(),
                    command: line.to_owned(),
                    confirmation_message: String::new(),
                };
            }
            _ => {}
        }
        match self.dispatch(&tokens, line, confirmed) {
            Ok(outcome) => {
                if outcome.status == ConsoleStatus::Ok {
                    self.history.push(line.to_owned());
                }
                outcome
            }
            Err(message) => ConsoleOutcome::error(message, line),
        }
    }

    /// Cap handler output at the engine limit (upstream `_cap_output`).
    fn cap_output(&self, output: &str) -> String {
        if output.len() <= self.output_limit {
            return output.to_owned();
        }
        let omitted = output.len() - self.output_limit;
        let cut: String = output.chars().take(self.output_limit).collect();
        format!("{cut}\n... output truncated ({omitted} bytes omitted)")
    }
}

/// Shell-syntax rejection (upstream `_contains_shell_syntax`):
/// `$(`, backticks, pipe/redirect/semicolon characters, or shell
/// operator tokens never run in console.
fn console_contains_shell_syntax(line: &str, tokens: &[String]) -> bool {
    const SHELL_TOKENS: &[&str] = &["|", "||", "&", "&&", ";", ">", ">>", "<", "<<", "2>", "2>>"];
    line.contains("$(")
        || line.contains('`')
        || line.chars().any(|c| matches!(c, '|' | '<' | '>' | ';'))
        || tokens
            .iter()
            .any(|token| SHELL_TOKENS.contains(&token.as_str()))
}

impl HermesConsoleEngine {
    /// Dispatch one non-builtin line to its handler. `Err(message)`
    /// becomes an error outcome (the REPL keeps running, upstream).
    fn dispatch(
        &mut self,
        tokens: &[String],
        line: &str,
        confirmed: bool,
    ) -> Result<ConsoleOutcome, String> {
        let head = tokens[0].as_str();
        let rest = &tokens[1..];
        if CONSOLE_BLOCKED_TOP.contains(&head) {
            return Err(format!(
                "`hermes {head}` is not available in Hermes Console."
            ));
        }
        if head.starts_with('-') {
            return Err(format!("{head} is not available in Hermes Console."));
        }
        match (head, rest.first().map(|s| s.as_str())) {
            ("version", None) => {
                let output = format!("Hermes Agent v{}", crate::REPO_VERSION.trim());
                Ok(ConsoleOutcome::ok(self.cap_output(&output), line))
            }
            ("status", None) => Ok(ConsoleOutcome::ok(
                self.cap_output(&self.status_lines().join("\n")),
                line,
            )),
            ("doctor", None) => Ok(ConsoleOutcome::ok(
                self.cap_output(&self.doctor_lines().join("\n")),
                line,
            )),
            ("profile", None) => Ok(ConsoleOutcome::ok(
                self.cap_output(&self.status_lines().join("\n")),
                line,
            )),
            ("config", Some("path")) => {
                expect_no_args(rest, "config path")?;
                Ok(ConsoleOutcome::ok(
                    self.paths.config.display().to_string(),
                    line,
                ))
            }
            ("config", Some("show")) => {
                expect_no_args(rest, "config show")?;
                Ok(ConsoleOutcome::ok(
                    self.cap_output(&self.config_show_lines().join("\n")),
                    line,
                ))
            }
            ("config", Some("set")) => {
                if !confirmed {
                    return Ok(self.confirm_outcome(line, "Update Hermes configuration?"));
                }
                let output = self.config_set(rest)?;
                Ok(ConsoleOutcome::ok(self.cap_output(&output), line))
            }
            ("config", Some("edit")) => Err(
                "`config edit` opens an editor and is not available in Hermes Console.".to_owned(),
            ),
            ("sessions", Some("list")) => Ok(ConsoleOutcome::ok(
                self.cap_output(&self.sessions_list(rest)?.join("\n")),
                line,
            )),
            ("sessions", Some("stats")) => {
                expect_no_args(rest, "sessions stats")?;
                Ok(ConsoleOutcome::ok(
                    self.cap_output(&self.sessions_stats()?.join("\n")),
                    line,
                ))
            }
            ("sessions", Some("delete" | "prune")) => Err(
                "`sessions delete` and `sessions prune` are not available in Hermes Console."
                    .to_owned(),
            ),
            ("cron", Some("list")) => Ok(ConsoleOutcome::ok(
                self.cap_output(&self.cron_list(rest)?.join("\n")),
                line,
            )),
            ("logs", _) => Ok(ConsoleOutcome::ok(
                self.cap_output(&self.logs_lines(rest)?.join("\n")),
                line,
            )),
            ("hooks", Some("list")) => {
                let config = read_profile_config_value(self.home())?;
                let (specs, warnings) = parse_hooks_config(&config);
                let _ = specs;
                Ok(ConsoleOutcome::ok(
                    self.cap_output(&hooks_list_lines(self.home(), &config, &warnings).join("\n")),
                    line,
                ))
            }
            ("hooks", Some("doctor")) => {
                if !confirmed {
                    return Ok(self.confirm_outcome(line, "Run `hermes hooks doctor`?"));
                }
                let config = read_profile_config_value(self.home())?;
                let (lines, _code) = hooks_doctor_core(
                    self.home(),
                    &self.profile_name(),
                    &config,
                    &process_path_dirs(),
                );
                Ok(ConsoleOutcome::ok(self.cap_output(&lines.join("\n")), line))
            }
            ("hooks", Some("test")) => {
                if !confirmed {
                    return Ok(self.confirm_outcome(line, "Run `hermes hooks test`?"));
                }
                let output = self.hooks_test(rest)?;
                Ok(ConsoleOutcome::ok(self.cap_output(&output), line))
            }
            ("prompt-size", _) => {
                let json = rest.iter().any(|arg| arg == "--json");
                let output = self.prompt_size_output(json)?;
                Ok(ConsoleOutcome::ok(self.cap_output(&output), line))
            }
            ("skin", Some("list")) => {
                let config = read_profile_config_value(self.home())?;
                Ok(ConsoleOutcome::ok(
                    self.cap_output(&skin_list_lines(self.home(), &config).join("\n")),
                    line,
                ))
            }
            _ => Err(format!(
                "Unsupported Hermes Console command: {}.",
                console_probe(tokens)
            )),
        }
    }

    fn confirm_outcome(&self, line: &str, message: &str) -> ConsoleOutcome {
        ConsoleOutcome {
            status: ConsoleStatus::ConfirmRequired,
            output: String::new(),
            command: line.to_owned(),
            confirmation_message: message.to_owned(),
        }
    }

    fn profile_name(&self) -> String {
        self.paths
            .profile_home
            .strip_prefix(&self.paths.root)
            .ok()
            .and_then(|rel| rel.strip_prefix("profiles").ok())
            .and_then(|name| name.iter().next())
            .and_then(|name| name.to_str())
            .unwrap_or("default")
            .to_owned()
    }

    /// `status` / `profile` lines (subset of upstream `show_status`).
    fn status_lines(&self) -> Vec<String> {
        let home = self.home();
        let config = read_profile_config_value(home).ok();
        let skin = config
            .as_ref()
            .map(skin_active_name)
            .unwrap_or_else(|| "default".to_owned());
        vec![
            format!("profile: {}", self.profile_name()),
            format!("hermes_root: {}", self.paths.root.display()),
            format!("profile_home: {}", home.display()),
            format!("config: {}", self.paths.config.display()),
            format!(
                "state_db: {} ({})",
                self.paths.state_db.display(),
                if self.paths.state_db.is_file() {
                    "present"
                } else {
                    "absent"
                }
            ),
            format!("active skin: {skin}"),
        ]
    }

    /// `doctor` lines via the shared `doctor_checks` (no auto-fix).
    fn doctor_lines(&self) -> Vec<String> {
        crate::doctor_checks(&self.paths)
            .iter()
            .map(|check| {
                let verdict = match check.verdict {
                    crate::DoctorVerdict::Pass => "PASS",
                    crate::DoctorVerdict::Fail => "FAIL",
                    crate::DoctorVerdict::Skip => "SKIP",
                };
                format!("doctor: {verdict} {}: {}", check.name, check.detail)
            })
            .collect()
    }

    /// `config show` lines with credential masking (same helpers as
    /// the `config` verb; values never shown raw here).
    fn config_show_lines(&self) -> Vec<String> {
        match crate::tui::read_profile_config(self.home()) {
            Ok(doc) => {
                let mut rows = Vec::new();
                crate::config_flatten(&doc, "", &mut rows);
                if rows.is_empty() || rows.iter().all(|(key, _)| key.is_empty()) {
                    vec![format!(
                        "No configuration values set in {}.",
                        self.paths.config.display()
                    )]
                } else {
                    rows.iter()
                        .map(|(key, value)| {
                            let shown = crate::config_display_value(key, value, false);
                            format!("{key}: {}", crate::config_leaf_display(&shown))
                        })
                        .collect()
                }
            }
            Err(e) => vec![format!(
                "Cannot read configuration: {e}. Nothing was changed."
            )],
        }
    }

    /// `config set <key> <value…>` (confirmed by caller).
    fn config_set(&self, rest: &[String]) -> Result<String, String> {
        // rest = ["set", key, value…]
        if rest.len() < 3 {
            return Err("Usage: config set <key> <value>".to_owned());
        }
        let key = &rest[1];
        let value_text = rest[2..].join(" ");
        let segments = crate::config_key_segments(key)?;
        let coerced = crate::config_coerce_cli_value(&value_text);
        crate::config_write_sets(self.home(), &[(segments.clone(), coerced.clone())], false)?;
        let shown = crate::config_display_value(key, &coerced, false);
        Ok(format!(
            "Set {} = {} in {}",
            segments.join("."),
            crate::config_leaf_display(&shown),
            self.paths.config.display()
        ))
    }

    /// `sessions list [--limit N]` (1..=200, default 20, upstream).
    fn sessions_list(&self, rest: &[String]) -> Result<Vec<String>, String> {
        let mut limit: u64 = 20;
        let mut index = 1; // rest[0] is the "list" sub-verb word
        while index < rest.len() {
            match rest[index].as_str() {
                "--limit" => {
                    let Some(value) = rest.get(index + 1) else {
                        return Err("Usage: sessions list [--limit N]".to_owned());
                    };
                    limit = value.parse::<u64>().map_err(|_| {
                        "sessions list --limit must be between 1 and 200".to_owned()
                    })?;
                    index += 2;
                }
                other => return Err(format!("sessions list: unexpected argument {other:?}")),
            }
        }
        if !(1..=200).contains(&limit) {
            return Err("sessions list --limit must be between 1 and 200".to_owned());
        }
        if !self.paths.state_db.is_file() {
            return Ok(vec!["No sessions found.".to_owned()]);
        }
        let lines = crate::sessions_list_lines(&self.paths.state_db, None, limit)?;
        Ok(if lines.is_empty() {
            vec!["No sessions found.".to_owned()]
        } else {
            lines
        })
    }

    /// `sessions stats`: totals from the read-only store door.
    fn sessions_stats(&self) -> Result<Vec<String>, String> {
        if !self.paths.state_db.is_file() {
            return Ok(vec![
                "Total sessions: 0".to_owned(),
                "Listable sessions: 0".to_owned(),
                "Total messages: 0".to_owned(),
            ]);
        }
        let store = crate::sessions_open_read_only(&self.paths.state_db)?;
        let sessions = store.list_sessions().map_err(|e| e.to_string())?;
        let total_messages: u64 = sessions.iter().map(|session| session.messages).sum();
        Ok(vec![
            format!("Total sessions: {}", sessions.len()),
            // No child/source exclusion seam on this store door;
            // listable == total here (named by omission upstream).
            format!("Listable sessions: {}", sessions.len()),
            format!("Total messages: {total_messages}"),
        ])
    }

    /// `cron list [--all]`: read-only over the existing store file.
    fn cron_list(&self, rest: &[String]) -> Result<Vec<String>, String> {
        for arg in rest {
            if arg != "--all" && arg != "list" {
                return Err(format!("cron list: unexpected argument {arg:?}"));
            }
        }
        let Some(store) = crate::open_existing_cron_store(self.home())? else {
            return Ok(vec!["No cron jobs.".to_owned()]);
        };
        let jobs = store.list_jobs().map_err(|e| e.to_string())?;
        if jobs.is_empty() {
            return Ok(vec!["No cron jobs.".to_owned()]);
        }
        Ok(jobs
            .iter()
            .map(|job| {
                format!(
                    "{}  {}  [{}]",
                    job.id,
                    job.name.as_deref().unwrap_or("(unnamed)"),
                    format!("{:?}", job.state).to_lowercase()
                )
            })
            .collect())
    }

    /// `logs [name] [-n N]`: tail `<home>/logs/<name>.log` (default
    /// `agent`); `logs list` names the files present.
    fn logs_lines(&self, rest: &[String]) -> Result<Vec<String>, String> {
        if rest.iter().any(|arg| arg == "-f" || arg == "--follow") {
            return Err("`logs -f` is not available in Hermes Console.".to_owned());
        }
        let mut name = "agent".to_owned();
        let mut count: usize = 50;
        let mut index = 0;
        while index < rest.len() {
            match rest[index].as_str() {
                "-n" | "--lines" => {
                    let Some(value) = rest.get(index + 1) else {
                        return Err("Usage: logs [name] [-n N]".to_owned());
                    };
                    count = value
                        .parse::<usize>()
                        .map_err(|_| "logs --lines must be between 1 and 500".to_owned())?;
                    index += 2;
                }
                other if !other.starts_with('-') => {
                    name = other.to_owned();
                    index += 1;
                }
                other => return Err(format!("logs: unexpected argument {other:?}")),
            }
        }
        if !(1..=500).contains(&count) {
            return Err("logs --lines must be between 1 and 500".to_owned());
        }
        let logs_dir = self.home().join("logs");
        if name == "list" {
            let mut names: Vec<String> = std::fs::read_dir(&logs_dir)
                .map(|entries| {
                    entries
                        .flatten()
                        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            names.sort();
            return Ok(if names.is_empty() {
                vec![format!("No log files in {}.", logs_dir.display())]
            } else {
                names
            });
        }
        let safe_name = Path::new(&name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&name);
        let candidates = [
            logs_dir.join(format!("{safe_name}.log")),
            logs_dir.join(safe_name),
        ];
        let Some(path) = candidates.iter().find(|candidate| candidate.is_file()) else {
            return Err(format!(
                "No log file named {safe_name:?} in {} (try `logs list`).",
                logs_dir.display()
            ));
        };
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        let all: Vec<&str> = text.lines().collect();
        let start = all.len().saturating_sub(count);
        Ok(all[start..].iter().map(|line| (*line).to_owned()).collect())
    }

    /// `hooks test <event> [--for-tool T] [--execute]` (confirmed by
    /// caller; dry validation unless --execute, like the CLI verb).
    fn hooks_test(&self, rest: &[String]) -> Result<String, String> {
        // rest = ["test", event, flags…]
        let Some(event) = rest.get(1) else {
            return Err("Usage: hooks test <event> [--for-tool TOOL] [--execute]".to_owned());
        };
        let mut args = HooksTestArgs {
            event: event.clone(),
            for_tool: None,
            payload_file: None,
            execute: false,
        };
        let mut index = 2;
        while index < rest.len() {
            match rest[index].as_str() {
                "--execute" => {
                    args.execute = true;
                    index += 1;
                }
                "--for-tool" => {
                    let Some(value) = rest.get(index + 1) else {
                        return Err(
                            "Usage: hooks test <event> [--for-tool TOOL] [--execute]".to_owned()
                        );
                    };
                    args.for_tool = Some(value.clone());
                    index += 2;
                }
                other => return Err(format!("hooks test: unexpected argument {other:?}")),
            }
        }
        let config = read_profile_config_value(self.home())?;
        let (lines, _code) = hooks_test_core(
            self.home(),
            &self.profile_name(),
            &config,
            &args,
            &process_path_dirs(),
        );
        Ok(lines.join("\n"))
    }

    /// `prompt-size [--json]` over this console's profile.
    fn prompt_size_output(&self, json: bool) -> Result<String, String> {
        let data = prompt_breakdown(self.home(), &self.roots, &self.profile_name(), "cli")?;
        Ok(if json {
            serde_json::to_string_pretty(&data).unwrap_or_else(|_| data.to_string())
        } else {
            prompt_render_breakdown(&data).join("\n")
        })
    }
}

/// Two-word probe for the unsupported-command message (upstream
/// `_resolve_command` suggestion probe shape, sans suggestions).
fn console_probe(tokens: &[String]) -> String {
    if tokens.len() > 1 {
        format!("{} {}", tokens[0], tokens[1])
    } else {
        tokens.first().cloned().unwrap_or_default()
    }
}

/// `Usage: {usage}` error for unexpected extra args (upstream
/// `_expect_no_args`).
fn expect_no_args(rest: &[String], usage: &str) -> Result<(), String> {
    // rest[0] is the sub-verb word itself ("path"/"show"/"stats").
    if rest.len() > 1 {
        Err(format!("Usage: {usage}"))
    } else {
        Ok(())
    }
}

/// Run the console REPL over `input`/`output` streams (upstream
/// `run_console_repl`): banner + prompt only when interactive;
/// a confirm-required line on a non-interactive stream exits 1
/// after naming the confirmation on stderr; EOF exits 0.
fn run_console_repl<R: BufRead, W: Write>(
    engine: &mut HermesConsoleEngine,
    input: &mut R,
    output: &mut W,
    interactive: bool,
) -> ExitCode {
    let say = |text: &str, out: &mut W| {
        if interactive {
            let _ = write!(out, "{text}");
            let _ = out.flush();
        }
    };
    if interactive {
        let _ = writeln!(
            output,
            "Hermes Console. Type `help` for commands, `exit` to quit."
        );
        let _ = output.flush();
    }
    let mut line_buf = String::new();
    loop {
        say("hermes> ", output);
        line_buf.clear();
        match input.read_line(&mut line_buf) {
            Ok(0) | Err(_) => {
                if interactive {
                    let _ = writeln!(output);
                }
                return ExitCode::SUCCESS;
            }
            Ok(_) => {}
        }
        let mut outcome = engine.execute(&line_buf, false);
        if outcome.status == ConsoleStatus::ConfirmRequired {
            if !interactive {
                eprintln!("Confirmation required: {}", outcome.confirmation_message);
                return ExitCode::from(1);
            }
            let _ = write!(output, "{} [y/N] ", outcome.confirmation_message);
            let _ = output.flush();
            let mut answer = String::new();
            let _ = input.read_line(&mut answer);
            if !matches!(answer.trim().to_lowercase().as_str(), "y" | "yes") {
                let _ = writeln!(output, "Cancelled.");
                continue;
            }
            outcome = engine.execute(&outcome.command, true);
        }
        if outcome.status == ConsoleStatus::Clear {
            let _ = write!(output, "{}", outcome.output);
            let _ = output.flush();
            continue;
        }
        if !outcome.output.is_empty() {
            if outcome.status == ConsoleStatus::Error {
                eprintln!("{}", outcome.output);
            } else {
                let _ = writeln!(output, "{}", outcome.output);
                let _ = output.flush();
            }
        }
        if outcome.status == ConsoleStatus::Exit {
            return ExitCode::SUCCESS;
        }
    }
}

/// `hermes console` at the selected profile (integration
/// entrypoint): the curated REPL over process stdin/stdout.
pub fn run_console(profile: &str, _args: ConsoleArgs) -> ExitCode {
    let paths = match crate::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let roots = crate::skills_roots_for_paths(&paths);
    run_console_at_paths(&paths, &roots)
}

/// Console over resolved paths with process streams.
fn run_console_at_paths(paths: &crate::EffectivePaths, roots: &[PathBuf]) -> ExitCode {
    let mut engine = HermesConsoleEngine::new(
        crate::EffectivePaths {
            root: paths.root.clone(),
            profile_home: paths.profile_home.clone(),
            config: paths.config.clone(),
            state_db: paths.state_db.clone(),
            python_root: paths.python_root.clone(),
        },
        roots.to_vec(),
    );
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    let interactive = std::io::IsTerminal::is_terminal(&stdin);
    run_console_repl(&mut engine, &mut input, &mut output, interactive)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(path: &Path, body: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent");
        }
        std::fs::write(path, body).expect("write fixture");
    }

    #[cfg(unix)]
    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fixture");
    }

    fn config_value(home: &Path) -> serde_json::Value {
        read_profile_config_value(home).expect("fixture config parses")
    }

    #[test]
    fn split_command_line_matches_posix_shlex() {
        assert_eq!(
            split_command_line("echo hello world").unwrap(),
            vec!["echo", "hello", "world"]
        );
        assert_eq!(
            split_command_line("py -c \"print(1)\" ").unwrap(),
            vec!["py", "-c", "print(1)"]
        );
        assert_eq!(
            split_command_line(r"a 'b c' d\ e").unwrap(),
            vec!["a", "b c", "d e"]
        );
        assert_eq!(split_command_line("").unwrap(), Vec::<String>::new());
        assert_eq!(split_command_line("''").unwrap(), vec![""]);
        assert!(split_command_line("'unterminated").is_err());
        let double_unterminated = "\"unterminated";
        assert!(split_command_line(double_unterminated).is_err());
    }

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56-byte padding-boundary vector (forces a second block).
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn matcher_subset_matches_upstream_fullmatch() {
        assert!(matcher_matches(None, None));
        assert!(matcher_matches(None, Some("terminal")));
        assert!(!matcher_matches(Some("terminal"), None));
        assert!(matcher_matches(Some("terminal"), Some("terminal")));
        assert!(!matcher_matches(Some("terminal"), Some("terminalx")));
        assert!(matcher_matches(
            Some("write_file|edit_file"),
            Some("edit_file")
        ));
        assert!(!matcher_matches(
            Some("write_file|edit_file"),
            Some("read_file")
        ));
        assert!(matcher_matches(Some("mcp__.*"), Some("mcp__server__tool")));
        assert!(!matcher_matches(Some("mcp__.*"), Some("terminal")));
        assert!(matcher_matches(Some("^terminal$"), Some("terminal")));
        // Unsupported construct: literal fallback (upstream invalid regex).
        assert!(matcher_matches(Some(r"term\w+"), Some(r"term\w+")));
        assert!(!matcher_matches(Some(r"term\w+"), Some("terminal")));
        assert!(matcher_glob_problem(r"term\w+").is_some());
        assert!(matcher_glob_problem("mcp__.*").is_none());
    }

    /// A temp profile home with one executable pre_tool_call hook
    /// script that drops a marker file and answers a block JSON.
    #[cfg(unix)]
    fn hooks_fixture() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let script = home.join("hook.sh");
        let marker = home.join("hook-ran.txt");
        write_file(
            &script,
            &format!(
                "#!/bin/sh\nprintf ran > {}\ncat >/dev/null\nprintf '%s' '{{\"action\":\"block\",\"message\":\"blocked by test hook\"}}'\n",
                marker.display()
            ),
        );
        make_executable(&script);
        write_file(
            &home.join("config.yaml"),
            &format!(
                "hooks:\n  pre_tool_call:\n    - command: {}\n",
                script.display()
            ),
        );
        (dir, home, marker)
    }

    #[cfg(unix)]
    #[test]
    fn hooks_list_test_dry_execute_and_doctor_gate() {
        let (_dir, home, marker) = hooks_fixture();
        let config = config_value(&home);
        let (_specs, warnings) = parse_hooks_config(&config);
        let lines = hooks_list_lines(&home, &config, &warnings);
        let joined = lines.join("\n");
        assert!(
            joined.contains("Configured shell hooks (1 total)"),
            "{joined}"
        );
        assert!(joined.contains("✗ not allowlisted"), "{joined}");

        // Dry test validates but executes nothing.
        let args = HooksTestArgs {
            event: "pre_tool_call".to_owned(),
            for_tool: None,
            payload_file: None,
            execute: false,
        };
        let (lines, code) = hooks_test_core(&home, "default", &config, &args, &[]);
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(!marker.exists(), "dry test must not execute the hook");
        assert!(lines.join("\n").contains("dry-run: not executed"));

        // Doctor before approval: names the missing consent, no run.
        let (lines, code) = hooks_doctor_core(&home, "default", &config, &[]);
        assert_eq!(code, ExitCode::FAILURE);
        assert!(!marker.exists(), "doctor must not run unapproved hooks");
        assert!(lines.join("\n").contains("not allowlisted"));

        // Execute path: runs, marker lands, block directive parses.
        let args = HooksTestArgs {
            execute: true,
            ..args
        };
        let (lines, _code) = hooks_test_core(&home, "default", &config, &args, &[]);
        assert!(marker.exists(), "--execute must run the hook");
        let joined = lines.join("\n");
        assert!(joined.contains("exit=0"), "{joined}");
        assert!(joined.contains("\"action\":\"block\""), "{joined}");
    }

    #[cfg(unix)]
    #[test]
    fn hooks_enable_then_doctor_runs_and_revoke_disables() {
        let (_dir, home, marker) = hooks_fixture();
        let config = config_value(&home);
        let script = home.join("hook.sh");
        let command = script.display().to_string();
        let (lines, code) = hooks_enable_core(
            &home,
            &config,
            &HooksEnableArgs {
                event: "pre_tool_call".to_owned(),
                command: command.clone(),
            },
        );
        assert_eq!(code, ExitCode::SUCCESS, "{lines:?}");
        let allowlist_text =
            std::fs::read_to_string(home.join(ALLOWLIST_FILENAME)).expect("allowlist written");
        assert!(allowlist_text.contains("approved_at"), "{allowlist_text}");

        // Doctor now smoke-runs the approved hook exactly once.
        let (lines, code) = hooks_doctor_core(&home, "default", &config, &[]);
        assert_eq!(code, ExitCode::SUCCESS, "{}", lines.join("\n"));
        assert!(
            marker.exists(),
            "doctor smoke run must execute approved hook"
        );

        // Revoke removes consent; a second revoke is a no-op success.
        let (lines, code) = hooks_revoke_core(&home, &command);
        assert_eq!(code, ExitCode::SUCCESS, "{lines:?}");
        assert!(lines[0].contains("Removed 1 allowlist"));
        let (lines, code) = hooks_revoke_core(&home, &command);
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(lines[0].contains("No allowlist entry found"));

        // Enable refuses an unconfigured pair without writing.
        let (_lines, code) = hooks_enable_core(
            &home,
            &config,
            &HooksEnableArgs {
                event: "pre_tool_call".to_owned(),
                command: "/nonexistent/nope.sh".to_owned(),
            },
        );
        assert_eq!(code, ExitCode::FAILURE);
    }

    #[test]
    fn hooks_unknown_event_and_malformed_entries_are_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        write_file(
            &home.join("config.yaml"),
            "hooks:\n  bogus_event:\n    - command: /bin/true\n  pre_tool_call:\n    - matcher: terminal\n",
        );
        let config = config_value(&home);
        let (_specs, warnings) = parse_hooks_config(&config);
        let joined = warnings.join("\n");
        assert!(joined.contains("unknown hook event"), "{joined}");
        assert!(joined.contains("missing a non-empty 'command'"), "{joined}");

        let args = HooksTestArgs {
            event: "bogus_event".to_owned(),
            for_tool: None,
            payload_file: None,
            execute: false,
        };
        let (lines, code) = hooks_test_core(&home, "default", &config, &args, &[]);
        assert_eq!(code, ExitCode::FAILURE);
        assert!(lines[0].contains("Unknown event"));
    }

    #[test]
    fn verify_detects_recipes_in_upstream_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Rust project via Cargo.toml.
        write_file(&dir.path().join("Cargo.toml"), "[package]\nname = \"x\"\n");
        std::fs::create_dir_all(dir.path().join("src")).expect("src dir");
        write_file(&dir.path().join("src/main.rs"), "fn main() {}\n");
        let recipe = verify_detect_recipe(dir.path()).expect("rust recipe");
        assert_eq!(recipe.kind, "rust");
        assert_eq!(recipe.build, vec!["cargo build"]);
        assert_eq!(recipe.start.as_deref(), Some("cargo run"));

        // Node wins over everything else (upstream order).
        write_file(
            &dir.path().join("package.json"),
            "{\"scripts\":{\"dev\":\"vite\",\"build\":\"vite build\",\"test\":\"vitest\"},\"devDependencies\":{\"vite\":\"^5\"}}",
        );
        let recipe = verify_detect_recipe(dir.path()).expect("node recipe");
        assert_eq!(recipe.kind, "vite");
        assert_eq!(recipe.port, Some(5173));
        assert_eq!(recipe.start.as_deref(), Some("npm run dev"));

        // Empty dir detects nothing.
        let empty = tempfile::tempdir().expect("tempdir");
        assert!(verify_detect_recipe(empty.path()).is_none());
    }

    #[test]
    fn verify_manifest_wins_and_detect_only_and_save() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(&dir.path().join("Cargo.toml"), "[package]\nname = \"x\"\n");
        write_file(
            &verify_manifest_path(dir.path()),
            "{\"version\":1,\"recipe\":{\"name\":\"Mine\",\"kind\":\"custom\",\"test\":[\"true\"]}}",
        );
        let (recipe, source) = verify_load_or_detect(dir.path());
        assert_eq!(source, "manifest");
        assert_eq!(recipe.expect("manifest recipe").name, "Mine");

        // --detect-only over a fresh Cargo project prints JSON, runs nothing.
        let fresh = tempfile::tempdir().expect("tempdir");
        write_file(
            &fresh.path().join("Cargo.toml"),
            "[package]\nname = \"x\"\n",
        );
        let args = VerifyArgs {
            detect_only: true,
            ..Default::default()
        };
        let (lines, code, _stderr) = verify_command_core(fresh.path(), &args, &[]);
        assert_eq!(code, ExitCode::SUCCESS);
        let parsed: serde_json::Value =
            serde_json::from_str(&lines.join("\n")).expect("detect-only JSON");
        assert_eq!(parsed["source"], "detected");
        assert_eq!(parsed["recipe"]["kind"], "rust");

        // --save persists the detected recipe.
        let args = VerifyArgs {
            save: true,
            detect_only: true,
            ..Default::default()
        };
        let (_lines, code, _stderr) = verify_command_core(fresh.path(), &args, &[]);
        assert_eq!(code, ExitCode::SUCCESS);
        let saved = verify_load_manifest(fresh.path()).expect("saved manifest");
        assert_eq!(saved.kind, "rust");

        // No-recipe and not-a-directory exit codes.
        let empty = tempfile::tempdir().expect("tempdir");
        let (lines, code, to_stderr) =
            verify_command_core(empty.path(), &VerifyArgs::default(), &[]);
        assert_eq!(code, ExitCode::FAILURE);
        assert!(to_stderr && lines[0].contains("No recognizable project"));
        let (_lines, code, _stderr) = verify_command_core(
            &empty.path().join("missing-subdir"),
            &VerifyArgs::default(),
            &[],
        );
        assert_eq!(code, ExitCode::from(2));
    }

    #[test]
    fn verify_runs_phases_with_timeout_and_failure_stop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let recipe = VerifyRecipe {
            name: "Fixture".to_owned(),
            kind: "custom".to_owned(),
            bootstrap: vec!["true".to_owned()],
            build: vec!["false".to_owned(), "true".to_owned()],
            test: vec!["true".to_owned()],
            start: None,
            port: None,
            readiness_path: "/".to_owned(),
            evidence: Vec::new(),
        };
        let result = verify_run(
            dir.path(),
            &recipe,
            &VerifyRunOptions {
                phases: None,
                phase_timeout: Duration::from_secs(10),
                ready_timeout: Duration::from_secs(1),
                skip_start: true,
                port_override: None,
            },
            &[],
        );
        assert!(!result.ok());
        // bootstrap passed, build failed, test never ran (stop-on-failure).
        assert_eq!(result.phases.len(), 2);
        assert_eq!(result.phases[1].phase, "build");

        // Timeout: a sleeping phase is killed and marked timed out.
        let slow = VerifyRecipe {
            test: vec!["sleep 5".to_owned()],
            ..recipe.clone()
        };
        let result = verify_run(
            dir.path(),
            &slow,
            &VerifyRunOptions {
                phases: Some(vec!["test".to_owned()]),
                phase_timeout: Duration::from_millis(300),
                ready_timeout: Duration::from_secs(1),
                skip_start: true,
                port_override: None,
            },
            &[],
        );
        assert_eq!(result.phases.len(), 1);
        assert!(result.phases[0].timed_out);
        assert!(!result.ok());
    }

    #[test]
    fn verify_start_phase_polls_readiness_on_loopback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind free port");
        let port = listener.local_addr().expect("addr").port();
        drop(listener);
        let recipe = VerifyRecipe {
            name: "Web".to_owned(),
            kind: "custom".to_owned(),
            bootstrap: Vec::new(),
            build: Vec::new(),
            test: Vec::new(),
            start: Some(format!("python3 -m http.server {port} --bind 127.0.0.1")),
            port: Some(port),
            readiness_path: "/".to_owned(),
            evidence: Vec::new(),
        };
        let result = verify_run(
            dir.path(),
            &recipe,
            &VerifyRunOptions {
                phases: None,
                phase_timeout: Duration::from_secs(10),
                ready_timeout: Duration::from_secs(15),
                skip_start: false,
                port_override: None,
            },
            &process_path_dirs(),
        );
        let readiness = result.readiness.as_ref().expect("readiness recorded");
        assert!(
            readiness.ready,
            "server must answer: {}",
            readiness.status_text()
        );
        assert_eq!(readiness.status_code, Some(200));
        assert!(result.ok());
    }

    #[test]
    fn skin_list_use_set_fork_and_edit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let config = serde_json::json!({});
        let lines = skin_list_lines(&home, &config);
        let joined = lines.join("\n");
        assert!(joined.contains("* default"), "{joined}");
        assert!(joined.contains("ares"), "{joined}");
        assert!(joined.contains("charizard"), "{joined}");

        // use: known skin persists display.skin; unknown refuses.
        let (lines, code) = skin_use_core(&home, "mono");
        assert_eq!(code, ExitCode::SUCCESS, "{lines:?}");
        let saved = config_value(&home);
        assert_eq!(saved["display"]["skin"], "mono");
        let (_lines, code) = skin_use_core(&home, "no-such-skin");
        assert_eq!(code, ExitCode::FAILURE);
        let (_lines, code) = skin_use_core(&home, "../escape");
        assert_eq!(code, ExitCode::FAILURE);

        // set on a built-in forks a full-palette copy and activates it.
        let (_lines, code) = skin_set_core(
            &home,
            &saved,
            &SkinSetArgs {
                key: "ui_accent".to_owned(),
                value: "#00FFFF".to_owned(),
                skin: Some("ares".to_owned()),
            },
        );
        assert_eq!(code, ExitCode::SUCCESS);
        let fork_path = home.join("skins").join("ares-custom.yaml");
        let fork_text = std::fs::read_to_string(&fork_path).expect("fork written");
        let fork: serde_json::Value =
            hermes_yaml::parse_yaml_to_value(&fork_text).expect("fork parses");
        assert_eq!(fork["name"], "ares-custom");
        assert_eq!(fork["colors"]["ui_accent"], "#00FFFF");
        // Untouched ares color survives the fork (full palette copy).
        assert_eq!(fork["colors"]["banner_border"], "#A93333");
        assert_eq!(config_value(&home)["display"]["skin"], "ares-custom");

        // set again edits the user file in place; bad hex refuses.
        let current = config_value(&home);
        let (_lines, code) = skin_set_core(
            &home,
            &current,
            &SkinSetArgs {
                key: "ui_accent".to_owned(),
                value: "#FF0000".to_owned(),
                skin: None,
            },
        );
        assert_eq!(code, ExitCode::SUCCESS);
        let fork_text = std::fs::read_to_string(&fork_path).expect("fork still there");
        assert!(fork_text.contains("#FF0000"));
        let (_lines, code) = skin_set_core(
            &home,
            &current,
            &SkinSetArgs {
                key: "ui_accent".to_owned(),
                value: "red".to_owned(),
                skin: None,
            },
        );
        assert_eq!(code, ExitCode::FAILURE);
    }

    #[cfg(unix)]
    fn clipboard_fake_bin(dir: &Path) -> PathBuf {
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).expect("bin dir");
        // Fake wl-paste: --list-types / --type image/png / plain text.
        write_file(
            &bin.join("wl-paste"),
            "#!/usr/bin/env python3\nimport sys\nargs = sys.argv[1:]\nif '--list-types' in args:\n    print('image/png')\nelif '--type' in args:\n    sys.stdout.buffer.write(b'\\x89PNG\\r\\n\\x1a\\nFAKE')\nelse:\n    sys.stdout.write('hello from wl-paste')\n",
        );
        // Fake wl-copy: capture stdin beside the script.
        write_file(
            &bin.join("wl-copy"),
            "#!/usr/bin/env python3\nimport pathlib, sys\npathlib.Path(__file__).with_name('copied.txt').write_bytes(sys.stdin.buffer.read())\n",
        );
        // Fake xclip: TARGETS probe + image fetch + text in/out.
        write_file(
            &bin.join("xclip"),
            "#!/usr/bin/env python3\nimport pathlib, sys\nargs = sys.argv[1:]\nif 'TARGETS' in args:\n    print('image/png')\nelif '-in' in args:\n    pathlib.Path(__file__).with_name('copied.txt').write_bytes(sys.stdin.buffer.read())\nelif 'image/png' in args:\n    sys.stdout.buffer.write(b'\\x89PNG\\r\\n\\x1a\\nFAKE')\nelse:\n    sys.stdout.write('hello from xclip')\n",
        );
        for name in ["wl-paste", "wl-copy", "xclip"] {
            make_executable(&bin.join(name));
        }
        bin
    }

    #[cfg(unix)]
    #[test]
    fn clipboard_image_read_write_over_fake_tools() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = clipboard_fake_bin(dir.path());
        let env = ClipboardEnv {
            path_dirs: vec![bin.clone()],
            has_wayland: true,
            platform: ClipboardPlatform::Linux,
        };
        // Image: Wayland path writes PNG bytes + reports mime.
        let out = dir.path().join("shot.png");
        let (reply, code) = clipboard_image_core(&env, &out.display().to_string());
        assert_eq!(code, CLIP_EXIT_OK, "{reply}");
        assert_eq!(reply["mime"], "image/png");
        let written = std::fs::read(&out).expect("image written");
        assert!(written.starts_with(b"\x89PNG\r\n\x1a\n"), "{written:?}");

        // Read: wl-paste plain text wins.
        let (text, code, _err) = clipboard_read_text(&env);
        assert_eq!(code, CLIP_EXIT_OK);
        assert_eq!(text.as_deref(), Some("hello from wl-paste"));

        // Write: wl-copy receives the exact stdin payload.
        let (code, err) = clipboard_write_text(&env, "payload-123");
        assert_eq!(code, CLIP_EXIT_OK, "{err:?}");
        let captured = std::fs::read(bin.join("copied.txt")).expect("copied payload");
        assert_eq!(captured, b"payload-123");

        // No tools at all: image exits 3 naming the missing tools.
        let bare = ClipboardEnv {
            path_dirs: vec![dir.path().join("empty-bin")],
            has_wayland: true,
            platform: ClipboardPlatform::Linux,
        };
        let (reply, code) =
            clipboard_image_core(&bare, &dir.path().join("x.png").display().to_string());
        assert_eq!(code, CLIP_EXIT_NO_TOOL);
        assert_eq!(reply["reason"], "no_tool");
        assert!(!dir.path().join("x.png").exists());
        let (_text, code, err) = clipboard_read_text(&bare);
        assert_eq!(code, CLIP_EXIT_NO_TOOL);
        assert!(err.expect("named error").contains("wl-paste"));
    }

    #[cfg(unix)]
    fn clipboard_fake_powershell(bin: &Path, name: &str, image_ok: bool) -> PathBuf {
        std::fs::create_dir_all(bin).expect("bin dir");
        let tool = bin.join(name);
        // A /bin/sh fake (not Python) keeps tool startup near
        // zero so the bounded spawns stay deterministic under
        // load. The base64 below is the PNG fixture asserted in
        // clipboard_windows_png_and_utf8_text.
        let body = format!(
            "#!/bin/sh\n\
             case \"$*\" in\n\
             *GetImage*)\n\
             \x20 if [ {} = 1 ]; then printf '%s\\n' 'iVBORw0KGgpQU0lNRw=='; else exit 1; fi ;;\n\
             *GetText*) printf 'héllo\\nwörld ✓' ;;\n\
             *SetText*) cat > \"${{0%/*}}/copied.txt\" ;;\n\
             *) exit 2 ;;\n\
             esac\n",
            if image_ok { 1 } else { 0 }
        );
        write_file(&tool, &body);
        make_executable(&tool);
        tool
    }

    #[cfg(unix)]
    #[test]
    fn clipboard_windows_png_and_utf8_text() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = dir.path().join("bin");
        clipboard_fake_powershell(&bin, "powershell", true);
        let env = ClipboardEnv {
            path_dirs: vec![bin.clone()],
            has_wayland: false,
            platform: ClipboardPlatform::Windows,
        };
        let expected: &[u8] = b"\x89PNG\r\n\x1a\nPSIMG";
        let out = dir.path().join("shot.png");
        let (reply, code) = clipboard_image_core(&env, &out.display().to_string());
        assert_eq!(code, CLIP_EXIT_OK, "{reply}");
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["mime"], "image/png");
        assert_eq!(reply["bytes"].as_u64(), Some(expected.len() as u64));
        assert_eq!(std::fs::read(&out).expect("image written"), expected);

        let (text, code, err) = clipboard_read_text(&env);
        assert_eq!(code, CLIP_EXIT_OK, "{err:?}");
        assert_eq!(text.as_deref(), Some("héllo\nwörld ✓"));

        let payload = "héllo\nwörld ✓ write";
        let (code, err) = clipboard_write_text(&env, payload);
        assert_eq!(code, CLIP_EXIT_OK, "{err:?}");
        assert_eq!(
            std::fs::read(bin.join("copied.txt")).expect("copied payload"),
            payload.as_bytes()
        );
    }

    #[cfg(unix)]
    #[test]
    fn clipboard_windows_no_image_preserves_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = dir.path().join("bin");
        clipboard_fake_powershell(&bin, "powershell", false);
        let env = ClipboardEnv {
            path_dirs: vec![bin],
            has_wayland: false,
            platform: ClipboardPlatform::Windows,
        };
        let out = dir.path().join("clip.png");
        std::fs::write(&out, b"sentinel").expect("sentinel");
        let (reply, code) = clipboard_image_core(&env, &out.display().to_string());
        assert_eq!(code, CLIP_EXIT_NO_IMAGE, "{reply}");
        assert_eq!(reply["reason"], "no_image");
        assert_eq!(std::fs::read(&out).expect("target kept"), b"sentinel");
    }

    #[cfg(unix)]
    #[test]
    fn clipboard_windows_wsl_powershell_exe_precedes_and_falls_back() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = clipboard_fake_bin(dir.path());
        clipboard_fake_powershell(&bin, "powershell.exe", true);
        let env = ClipboardEnv {
            path_dirs: vec![bin.clone()],
            has_wayland: true,
            platform: ClipboardPlatform::Linux,
        };
        let out = dir.path().join("wsl.png");
        let (reply, code) = clipboard_image_core(&env, &out.display().to_string());
        assert_eq!(code, CLIP_EXIT_OK, "{reply}");
        assert_eq!(
            std::fs::read(&out).expect("wsl image"),
            b"\x89PNG\r\n\x1a\nPSIMG"
        );

        clipboard_fake_powershell(&bin, "powershell.exe", false);
        let out2 = dir.path().join("wsl-fallback.png");
        let (reply, code) = clipboard_image_core(&env, &out2.display().to_string());
        assert_eq!(code, CLIP_EXIT_OK, "{reply}");
        assert_eq!(
            std::fs::read(&out2).expect("wayland fallback image"),
            b"\x89PNG\r\n\x1a\nFAKE"
        );
    }

    #[test]
    fn journey_payload_and_list_over_skills_and_memories() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        write_file(
            &home.join("skills/demo/SKILL.md"),
            "---\nname: demo\ndescription: Demo skill\nrelated_skills: [other]\n---\n# Demo\n",
        );
        write_file(
            &home.join("skills/other/SKILL.md"),
            "---\nname: other\ndescription: Other skill\n---\n# Other\n",
        );
        write_file(
            &home.join("skills/.usage.json"),
            "{\"demo\":{\"use_count\":3,\"created_by\":\"agent\",\"last_activity_at\":1700000000}}",
        );
        // Two entries joined by the memory delimiter (§).
        write_file(
            &home.join("memories/MEMORY.md"),
            "likes tea\n\u{a7}\nprefers dark mode",
        );
        let roots = vec![home.join("skills")];
        let payload = journey_payload(&home, &roots);
        let nodes = payload["nodes"].as_array().expect("nodes array");
        assert_eq!(nodes.len(), 4, "{payload}");
        let demo = nodes
            .iter()
            .find(|node| node["id"] == "demo")
            .expect("demo node");
        assert_eq!(demo["timestamp"], 1700000000);
        assert_eq!(demo["useCount"], 3);
        assert_eq!(demo["createdBy"], "agent");
        let memory_node = nodes
            .iter()
            .find(|node| node["kind"] == "memory")
            .expect("memory node");
        let memory_id = memory_node["id"].as_str().expect("memory id");
        assert!(memory_id.starts_with("memory:memory:0:"), "{memory_id}");
        let fingerprint = memory_id.rsplit(':').next().expect("fingerprint");
        assert_eq!(fingerprint.len(), 12);
        assert_eq!(fingerprint, &journey_memory_fingerprint("likes tea")[..]);
        let memory_ts = memory_node["timestamp"].as_i64().expect("ts");
        assert!(
            memory_ts >= 0,
            "memory timestamp is epoch seconds: {memory_ts}"
        );
        let edges = payload["edges"].as_array().expect("edges");
        assert_eq!(edges.len(), 1);
        assert_eq!(payload["stats"]["memory_nodes"], 2);
        assert_eq!(payload["stats"]["learned_skills"], 2);

        let list = journey_list_lines(&payload).join("\n");
        assert!(list.contains("◆ likes tea"), "{list}");
        assert!(list.contains("● demo"), "{list}");
        // Oldest (demo @1700000000) sorts before the memory cards.
        let demo_pos = list.find("demo").expect("demo line");
        let tea_pos = list.find("likes tea").expect("tea line");
        assert!(demo_pos < tea_pos, "{list}");

        assert!(home.join("skills/demo/SKILL.md").exists());
    }

    #[test]
    fn journey_delete_stable_id_after_reorder() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        // The first entry contains the second as a substring.
        write_file(
            &home.join("memories/MEMORY.md"),
            "first extended note\n\u{a7}\nfirst\n\u{a7}\nsecond",
        );
        let roots = vec![home.join("skills")];
        let payload = journey_payload(&home, &roots);
        let nodes = payload["nodes"].as_array().expect("nodes");
        let id_of = |label: &str| {
            nodes
                .iter()
                .find(|node| node["label"] == label)
                .expect("node")["id"]
                .as_str()
                .expect("id")
                .to_owned()
        };
        let first_id = id_of("first");
        let second_id = id_of("second");
        let read_memories =
            || std::fs::read_to_string(home.join("memories/MEMORY.md")).expect("read");
        // Decline and EOF keep everything (prompt path, no --yes).
        let mut decline = std::io::Cursor::new(b"n\n".to_vec());
        assert_eq!(
            journey_cmd_delete(&home, &roots, &first_id, false, &mut decline),
            ExitCode::FAILURE
        );
        let mut eof = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, &second_id, false, &mut eof),
            ExitCode::FAILURE
        );
        assert_eq!(
            read_memories(),
            "first extended note\n\u{a7}\nfirst\n\u{a7}\nsecond"
        );
        // Exact delete: the substring trap ("first extended note"
        // contains "first") must not misroute.
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, &first_id, true, &mut yes),
            ExitCode::SUCCESS
        );
        assert_eq!(read_memories(), "first extended note\n\u{a7}\nsecond");
        // The stored index (2) shifted under us, but the
        // fingerprint still resolves exactly the survivor.
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, &second_id, true, &mut yes),
            ExitCode::SUCCESS
        );
        assert_eq!(read_memories(), "first extended note");
    }

    #[test]
    fn journey_edit_no_change_and_conflict() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        write_file(&home.join("memories/MEMORY.md"), "original entry");
        let roots = vec![home.join("skills")];
        let read_memories =
            || std::fs::read_to_string(home.join("memories/MEMORY.md")).expect("read");
        let current_id = || {
            journey_payload(&home, &roots)["nodes"][0]["id"]
                .as_str()
                .expect("id")
                .to_owned()
        };
        // An editor that writes back identical text applies
        // nothing — even though the file raced underneath, the
        // unchanged comparison short-circuits before any mutation.
        let unchanged = |path: &Path| {
            std::fs::write(home.join("memories/MEMORY.md"), "concurrent entry").expect("race");
            let current = std::fs::read_to_string(path).expect("seed");
            std::fs::write(path, current).expect("rewrite");
            Ok(())
        };
        assert_eq!(
            journey_cmd_edit(&home, &roots, &current_id(), &unchanged),
            ExitCode::SUCCESS
        );
        assert_eq!(read_memories(), "concurrent entry");
        // A concurrent change between prefill and apply conflicts:
        // the edit is refused and the other writer wins.
        let raced = |path: &Path| {
            std::fs::write(home.join("memories/MEMORY.md"), "third entry").expect("race");
            std::fs::write(path, "edited entry").expect("edit");
            Ok(())
        };
        assert_eq!(
            journey_cmd_edit(&home, &roots, &current_id(), &raced),
            ExitCode::FAILURE
        );
        assert_eq!(read_memories(), "third entry");
        // ...and a plain edit against current state applies.
        let edited = |path: &Path| {
            std::fs::write(path, "edited entry").expect("edit");
            Ok(())
        };
        assert_eq!(
            journey_cmd_edit(&home, &roots, &current_id(), &edited),
            ExitCode::SUCCESS
        );
        assert_eq!(read_memories(), "edited entry");
    }

    #[test]
    fn journey_skill_delete_and_edit_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let profile_skills = home.join("skills");
        let bundled_skills = home.join("bundled-skills");
        let seed = |dir: &Path, name: &str| {
            let body = "---\nname: NAME\ndescription: demo\ncategory: demo\n---\n# NAME\n\nBody.\n"
                .replace("NAME", name);
            write_file(&dir.join(name).join("SKILL.md"), &body);
        };
        seed(&profile_skills, "demo2");
        seed(&bundled_skills, "bundled");
        let roots = vec![profile_skills.clone(), bundled_skills.clone()];
        let mut yes = std::io::Cursor::new(Vec::new());
        // Missing skills fail without touching anything.
        assert_eq!(
            journey_cmd_delete(&home, &roots, "nope", true, &mut yes),
            ExitCode::FAILURE
        );
        // Bundled skills refuse (ownership), profile skills delete.
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, "bundled", true, &mut yes),
            ExitCode::FAILURE
        );
        assert!(bundled_skills.join("bundled").join("SKILL.md").is_file());
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, "demo2", true, &mut yes),
            ExitCode::SUCCESS
        );
        assert!(!profile_skills.join("demo2").exists());
        // ...and edit rewrites the profile SKILL.md in full.
        seed(&profile_skills, "demo2");
        let edited = |path: &Path| {
            let mut body = std::fs::read_to_string(path).expect("seed");
            body.push_str("\nEdited.\n");
            std::fs::write(path, body).expect("edit");
            Ok(())
        };
        assert_eq!(
            journey_cmd_edit(&home, &roots, "demo2", &edited),
            ExitCode::SUCCESS
        );
        let after = std::fs::read_to_string(profile_skills.join("demo2/SKILL.md")).expect("read");
        assert!(after.contains("Edited."), "{after}");
    }

    #[test]
    fn journey_delete_resolve_edges() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let roots = vec![home.join("skills")];
        let mut yes = std::io::Cursor::new(Vec::new());
        // Missing owner file.
        assert_eq!(
            journey_cmd_delete(
                &home,
                &roots,
                "memory:memory:0:deadbeefcafe",
                true,
                &mut yes
            ),
            ExitCode::FAILURE
        );
        // Malformed ids.
        for bad in [
            "memory:memory",
            "memory:other:0",
            "memory:memory:x",
            "memory:memory:0:fp:extra",
        ] {
            let mut yes = std::io::Cursor::new(Vec::new());
            assert_eq!(
                journey_cmd_delete(&home, &roots, bad, true, &mut yes),
                ExitCode::FAILURE,
                "{bad}"
            );
        }
        // Legacy positional ids (no fingerprint) still resolve.
        write_file(&home.join("memories/MEMORY.md"), "one\n\u{a7}\ntwo");
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, "memory:memory:1", true, &mut yes),
            ExitCode::SUCCESS
        );
        assert_eq!(
            std::fs::read_to_string(home.join("memories/MEMORY.md")).expect("read"),
            "one"
        );
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, "memory:memory:7", true, &mut yes),
            ExitCode::FAILURE
        );
        // A fingerprint matching identical duplicates refuses
        // instead of guessing.
        write_file(&home.join("memories/MEMORY.md"), "same\n\u{a7}\nsame");
        let payload = journey_payload(&home, &roots);
        let id = payload["nodes"][0]["id"].as_str().expect("id").to_owned();
        let mut yes = std::io::Cursor::new(Vec::new());
        assert_eq!(
            journey_cmd_delete(&home, &roots, &id, true, &mut yes),
            ExitCode::FAILURE
        );
        assert_eq!(
            std::fs::read_to_string(home.join("memories/MEMORY.md")).expect("read"),
            "same\n\u{a7}\nsame"
        );
    }

    #[test]
    fn journey_play_ticks_fixture() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        write_file(
            &home.join("skills/demo/SKILL.md"),
            "---\nname: demo\ndescription: Demo skill\n---\n# Demo\n",
        );
        write_file(
            &home.join("skills/.usage.json"),
            "{\"demo\":{\"use_count\":3,\"created_by\":\"agent\",\"last_activity_at\":1700000000}}",
        );
        write_file(&home.join("memories/MEMORY.md"), "likes tea");
        let roots = vec![home.join("skills")];
        let payload = journey_payload(&home, &roots);
        // Frame rate: 12 default, bounded 1–60.
        assert_eq!(journey_play_fps(None), 12);
        assert_eq!(journey_play_fps(Some(0)), 1);
        assert_eq!(journey_play_fps(Some(999)), 60);
        assert_eq!(journey_play_fps(Some(30)), 30);
        // 42 frames, reveal sweeping oldest-first.
        let frames = journey_play_frames(&payload, 12);
        assert_eq!(frames.len(), 42);
        let node_rows = |frame: &[String]| {
            frame
                .iter()
                .filter(|line| line.contains('●') || line.contains('◆'))
                .count()
        };
        let first = node_rows(&frames[0]);
        let last = node_rows(&frames[41]);
        assert!(last >= 2, "final frame shows all nodes: {last}");
        assert!(first < last, "reveal grows the timeline: {first} vs {last}");
        // Stable timestamp order in every frame: demo (2023)
        // precedes the memory card whenever both show.
        for frame in &frames {
            let text = frame.join("\n");
            if let (Some(demo), Some(tea)) = (text.find("demo"), text.find("likes tea")) {
                assert!(demo < tea, "{text}");
            }
        }
        // Fixed-clock driver: scripted ticks, no wall waits.
        let mut emitted: Vec<Vec<String>> = Vec::new();
        let mut ticks = [PlayTick::Next, PlayTick::Next, PlayTick::Exit].into_iter();
        journey_play_loop(
            &payload,
            12,
            &mut |frame| emitted.push(frame.to_vec()),
            &mut || ticks.next().unwrap_or(PlayTick::Exit),
        );
        assert_eq!(emitted.len(), 3);
        assert_eq!(emitted[0], frames[0]);
        assert_eq!(emitted[2], frames[2]);
    }

    #[test]
    fn prompt_size_reports_exact_bytes_with_labeled_estimates() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        write_file(&home.join("SOUL.md"), "# Persona\nYou are Hermes.\n");
        write_file(
            &home.join("skills/demo/SKILL.md"),
            "---\nname: demo\ndescription: Demo skill\n---\n# Demo body\n",
        );
        write_file(&home.join("memories/MEMORY.md"), "likes tea");
        let roots = vec![home.join("skills")];
        let data = prompt_breakdown(&home, &roots, "default", "cli").expect("breakdown computes");
        assert_eq!(data["platform"], "cli");
        assert_eq!(data["platform_simulated"], true);
        assert!(data["system_prompt"]["bytes"].as_u64().expect("bytes") > 0);
        assert!(data["skills_index"]["bytes"].as_u64().expect("bytes") > 0);
        assert!(data["memory"]["bytes"].as_u64().expect("bytes") > 0);
        assert!(data["tools"]["count"].as_u64().expect("count") > 0);
        assert!(data["tools"]["json_bytes"].as_u64().expect("bytes") > 0);
        let notes = data["notes"].as_array().expect("notes");
        assert!(
            notes.iter().any(|note| note
                .as_str()
                .is_some_and(|text| text.contains("CLI-layered tools"))),
            "{data}"
        );
        assert!(
            notes
                .iter()
                .any(|note| note.as_str().is_some_and(|text| text.contains("estimates"))),
            "{data}"
        );
        let skills = data["skills_breakdown"]
            .as_array()
            .expect("skills breakdown");
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0]["name"], "demo");
        assert!(skills[0]["skill_md_bytes"].as_u64().expect("md bytes") > 0);
        assert!(skills[0]["index_line_bytes"].as_u64().expect("line") > 0);

        // Non-cli platform is named, never silently simulated.
        let data =
            prompt_breakdown(&home, &roots, "default", "telegram").expect("breakdown computes");
        assert_eq!(data["platform_simulated"], false);
        let rendered = prompt_render_breakdown(&data).join("\n");
        assert!(rendered.contains("token"), "{rendered}");
        assert!(rendered.contains("note:"), "{rendered}");
    }

    fn console_test_engine(home: &Path) -> HermesConsoleEngine {
        let paths = crate::EffectivePaths {
            root: home.to_path_buf(),
            profile_home: home.to_path_buf(),
            config: home.join("config.yaml"),
            state_db: home.join("state.db"),
            python_root: None,
        };
        HermesConsoleEngine::new(paths, vec![home.join("skills")])
    }

    #[test]
    fn console_execute_builtins_gates_and_refusals() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        std::fs::create_dir_all(home.join("logs")).expect("logs dir");
        write_file(&home.join("logs/agent.log"), "line one\nline two\n");
        let mut engine = console_test_engine(&home);

        let outcome = engine.execute("help", false);
        assert_eq!(outcome.status, ConsoleStatus::Ok);
        assert!(
            outcome.output.contains("Supported commands:"),
            "{}",
            outcome.output
        );

        let outcome = engine.execute("version", false);
        assert!(
            outcome.output.starts_with("Hermes Agent v"),
            "{}",
            outcome.output
        );

        let outcome = engine.execute("chat hello there", false);
        assert_eq!(outcome.status, ConsoleStatus::Error);
        assert!(outcome.output.contains("not available in Hermes Console"));

        let outcome = engine.execute("status | cat", false);
        assert_eq!(outcome.status, ConsoleStatus::Error);
        assert!(outcome.output.contains("does not run shell syntax"));

        // Mutating config set requires confirmation; unconfirmed writes nothing.
        write_file(&home.join("config.yaml"), "{}\n");
        let outcome = engine.execute("config set display.theme dark", false);
        assert_eq!(outcome.status, ConsoleStatus::ConfirmRequired);
        assert_eq!(
            std::fs::read_to_string(home.join("config.yaml")).expect("config"),
            "{}\n"
        );
        let outcome = engine.execute("config set display.theme dark", true);
        assert_eq!(outcome.status, ConsoleStatus::Ok, "{}", outcome.output);
        let saved = config_value(&home);
        assert_eq!(saved["display"]["theme"], "dark");

        // Logs tail + history + exit.
        let outcome = engine.execute("logs agent -n 1", false);
        assert_eq!(outcome.status, ConsoleStatus::Ok, "{}", outcome.output);
        assert!(outcome.output.contains("line two"));
        let outcome = engine.execute("history", false);
        assert!(outcome.output.contains("config set"), "{}", outcome.output);
        let outcome = engine.execute("exit", false);
        assert_eq!(outcome.status, ConsoleStatus::Exit);
    }

    #[test]
    fn console_repl_scripted_streams_and_confirm_gate() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        write_file(&home.join("config.yaml"), "{}\n");

        // Non-interactive happy path: version line runs, exit ends 0.
        let mut engine = console_test_engine(&home);
        let mut input = std::io::Cursor::new(b"version\nexit\n".to_vec());
        let mut output: Vec<u8> = Vec::new();
        let code = run_console_repl(&mut engine, &mut input, &mut output, false);
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8_lossy(&output).into_owned();
        assert!(text.contains("Hermes Agent v"), "{text}");

        // Non-interactive confirm-required exits 1 without writing.
        let mut engine = console_test_engine(&home);
        let mut input = std::io::Cursor::new(b"config set display.theme dark\n".to_vec());
        let mut output: Vec<u8> = Vec::new();
        let code = run_console_repl(&mut engine, &mut input, &mut output, false);
        assert_eq!(code, ExitCode::from(1));
        assert_eq!(
            std::fs::read_to_string(home.join("config.yaml")).expect("config"),
            "{}\n"
        );
    }
}
