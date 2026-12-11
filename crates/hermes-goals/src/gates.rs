//! Quality-gate evaluation core (upstream `goals.py` `_check_gates`,
//! `run_gate`, `freeze_digest`, `render_gates`).
//!
//! Gates are deterministic shell commands stored on the goal. They
//! run at the turn boundary BEFORE the judge: a failing gate
//! short-circuits judging and its bounded output becomes the
//! continuation prompt. This module is pure evaluation over a
//! cloned gate list — execution is the injected [`GateRunner`]
//! seam (the TUI dispatches through its terminal registry), and
//! persistence is [`crate::GoalStore::record_gate_results`],
//! owned by the driver.
//!
//! Approval decision (upstream parity, `goal_command.py`): gates
//! run WITHOUT a per-run approval prompt. Creation is the consent
//! point (`/goal gate add` by the local operator); the driver is
//! unattended, so a per-boundary prompt would manufacture false
//! failures. The runner therefore dispatches on the ungated
//! registry — documented here so the choice is never mistaken
//! for an oversight.
//!
//! Known gaps (honest TODOs, not faked): the terminal tool caps
//! foreground timeouts at 600s, so a gate with a larger
//! `timeout_seconds` fails closed as could-not-run until the
//! tools layer gains background promotion; frozen gates do not
//! get upstream's private `PYTHONPYCACHEPREFIX` isolation
//! (no env parameter exists on the terminal handler) — digest
//! pre/post checks still enforced.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use hermes_session_rules::automation::GoalGate;
use sha2::{Digest, Sha256};

use crate::error::{GoalsError, Result};
use crate::goal_state::GoalState;

/// Bounded gate output tail (upstream `_GATE_OUTPUT_TAIL_CHARS`).
pub const GATE_OUTPUT_TAIL_CHARS: usize = 3000;
/// Max entries in a frozen directory tree (upstream
/// `_FREEZE_MAX_FILES`).
pub const FREEZE_MAX_FILES: usize = 10_000;
/// Directory names never descended during freeze (upstream
/// `_FREEZE_SKIP_DIRS`).
pub const FREEZE_SKIP_DIRS: [&str; 4] =
    ["__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"];
/// File-read chunk for streaming hashes (upstream reads 1 MiB).
pub const FREEZE_HASH_CHUNK_BYTES: usize = 1 << 20;

/// Fed back when a quality gate fails (upstream
/// `CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE`, verbatim).
pub const CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE: &str = "[Continuing toward your standing goal — a quality gate failed]\nGoal: {goal}\n\nThe quality gate command below must pass before this goal can be declared done, and it just failed (attempt {attempt}/{max_retries}):\n  $ {command}\nExit code: {exit_code}\nOutput (tail):\n```\n{output}\n```\n\nFix the underlying problem so this gate passes, then re-run it to confirm. Do not declare the goal complete while any gate fails. If the gate itself is wrong or cannot pass, say so clearly and stop.";

/// One gate execution result (upstream `run_gate` tuple).
#[derive(Debug, Clone, PartialEq)]
pub struct GateOutcome {
    pub passed: bool,
    pub exit_code: i64,
    pub output_tail: String,
}

/// Gate execution seam. Implementations run one gate's shell
/// command in `cwd` and report its bounded tail; they must fail
/// closed (`passed: false, exit_code: -1`) on any inability to
/// run, never a fabricated pass.
pub trait GateRunner: Send + Sync {
    fn run_gate(&self, gate: &GoalGate, cwd: &Path) -> GateOutcome;
}

/// Outcome of [`check_gates`]. Every variant carries the updated
/// gate results (attempts/exit/tail) for the driver to persist
/// before acting — upstream saves on Continue, Pause, and Pass.
#[derive(Debug, Clone, PartialEq)]
pub enum GateDecision {
    /// All gates passed (attempts reset).
    Pass { gates: Vec<GoalGate> },
    /// A gate failed within its retry budget: feed `prompt`
    /// back as the next turn; the judge is not called.
    Continue {
        gates: Vec<GoalGate>,
        prompt: String,
        reason: String,
        message: String,
    },
    /// Retries exhausted (or workspace refused): pause fail-closed.
    Pause {
        gates: Vec<GoalGate>,
        paused_reason: String,
        /// Stored verdict tag (upstream `"gate_failed"`).
        verdict: &'static str,
        reason: String,
        message: String,
    },
}

fn invalid(message: String) -> GoalsError {
    GoalsError::InvalidInput(message)
}

fn expand_user(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = std::env::home_dir() {
            return home.join(rest);
        }
    } else if path == "~"
        && let Some(home) = std::env::home_dir()
    {
        return home;
    }
    PathBuf::from(path)
}

/// Streaming SHA-256 of one regular file. Non-regular entries
/// (FIFO/device) are refused so a swapped entry reads as changed
/// instead of blocking the hash pass (upstream `_file_sha256`).
fn file_sha256(path: &Path) -> Result<String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| invalid(format!("cannot stat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(invalid(format!(
            "{} is no longer a regular file",
            path.display()
        )));
    }
    let mut file = std::fs::File::open(path)
        .map_err(|e| invalid(format!("cannot open {}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; FREEZE_HASH_CHUNK_BYTES];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| invalid(format!("cannot read {}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn rel_posix(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// SHA-256 of a file, or of every entry under a directory (names,
/// types, file contents, symlink targets) — upstream
/// `freeze_digest`. `adding` refuses `.git` trees and symlinks
/// (their targets lie outside the snapshot).
pub fn freeze_digest(path: &str, cwd: Option<&Path>, adding: bool) -> Result<String> {
    freeze_digest_bounded(path, cwd, adding, FREEZE_MAX_FILES)
}

fn freeze_digest_bounded(
    path: &str,
    cwd: Option<&Path>,
    adding: bool,
    max_files: usize,
) -> Result<String> {
    let base = cwd
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let joined = if Path::new(path).is_absolute() {
        expand_user(path)
    } else {
        base.join(expand_user(path))
    };
    let root = joined
        .canonicalize()
        .map_err(|_| invalid(format!("no such file or directory: {path}")))?;
    if root.is_file() {
        return file_sha256(&root);
    }
    if !root.is_dir() {
        return Err(invalid(format!("no such file or directory: {path}")));
    }
    let mut hasher = Sha256::new();
    let mut stack: Vec<PathBuf> = vec![root.clone()];
    let mut count = 0usize;
    while let Some(current) = stack.pop() {
        let mut entries: Vec<PathBuf> = Vec::new();
        let read = std::fs::read_dir(&current)
            .map_err(|e| invalid(format!("cannot list {}: {e}", current.display())))?;
        for entry in read {
            let entry =
                entry.map_err(|e| invalid(format!("cannot list {}: {e}", current.display())))?;
            entries.push(entry.path());
        }
        entries.sort_by_key(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        for entry_path in entries {
            let name = entry_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let rel = rel_posix(&root, &entry_path);
            count += 1;
            if count > max_files {
                return Err(invalid(format!(
                    "{path} holds more than {max_files} entries; freeze a narrower path"
                )));
            }
            if adding && name == ".git" {
                return Err(invalid(format!(
                    "{path} contains a repository ({rel}); freeze the test files, not the repo"
                )));
            }
            let meta = std::fs::symlink_metadata(&entry_path)
                .map_err(|e| invalid(format!("cannot stat {}: {e}", entry_path.display())))?;
            let kind: (&str, String) = if meta.file_type().is_symlink() {
                if adding {
                    return Err(invalid(format!(
                        "{path} contains a symlink ({rel}); freeze the path it points to instead"
                    )));
                }
                let target = std::fs::read_link(&entry_path).map_err(|e| {
                    invalid(format!("cannot read link {}: {e}", entry_path.display()))
                })?;
                ("link", target.to_string_lossy().into_owned())
            } else if meta.is_dir() {
                if FREEZE_SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                stack.push(entry_path);
                ("dir", String::new())
            } else if meta.is_file() {
                ("file", file_sha256(&entry_path)?)
            } else {
                ("special", String::new())
            };
            hasher.update(format!("{}\0{}\0{}\n", kind.0, rel, kind.1).as_bytes());
        }
    }
    Ok(hex(&hasher.finalize()))
}

/// Frozen paths whose content differs from the add-time digest
/// (a vanished one included; any digest error reads as changed).
pub fn changed_frozen_paths(gate: &GoalGate, cwd: Option<&Path>) -> Vec<String> {
    let mut changed = Vec::new();
    for (path, digest) in &gate.frozen {
        let now = freeze_digest(path, cwd, false).ok();
        if now.as_deref() != Some(digest.as_str()) {
            changed.push(path.clone());
        }
    }
    changed
}

fn tail_chars(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_owned();
    }
    text.chars().skip(count - max).collect()
}

fn gate_failed_prompt(goal: &str, gate: &GoalGate, attempt: i64, tail: &str) -> String {
    CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE
        .replace("{goal}", goal)
        .replace("{command}", &gate.command)
        .replace(
            "{exit_code}",
            &gate.last_exit_code.unwrap_or(-1).to_string(),
        )
        .replace("{attempt}", &attempt.to_string())
        .replace("{max_retries}", &gate.max_retries.to_string())
        .replace(
            "{output}",
            if tail.is_empty() { "(no output)" } else { tail },
        )
}

/// Evaluate every gate in order (upstream `_check_gates` minus
/// persistence). `cwd` is the gate workspace; `cwd_refusal`
/// mirrors upstream's scoped-workspace refusal (pause before
/// any run when the declared workspace is unusable).
pub fn check_gates(
    state: &GoalState,
    cwd: Option<&Path>,
    cwd_refusal: Option<String>,
    runner: &dyn GateRunner,
) -> GateDecision {
    let mut gates = state.gates.clone();
    if gates.is_empty() {
        return GateDecision::Pass { gates };
    }
    if let Some(refusal) = cwd_refusal {
        return GateDecision::Pause {
            gates,
            paused_reason: format!("quality gates not run: {refusal}"),
            verdict: "gate_failed",
            reason: format!("gates not run: {refusal}"),
            message: format!(
                "⏸ Goal paused — quality gates not run: {refusal}. Fix the workspace or /goal gate remove the gates, then /goal resume."
            ),
        };
    }
    let run_cwd: PathBuf = cwd
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    for gate in gates.iter_mut() {
        let mut changed = changed_frozen_paths(gate, cwd);
        let (passed, exit_code, tail) = if !changed.is_empty() {
            (
                false,
                -1,
                format!(
                    "[gate not run: frozen path(s) changed since the gate was added: {}. Restore them exactly (for example `git checkout -- <path>`); this gate cannot pass while a file it freezes differs. Fix the code under test, not the check.]",
                    changed.join(", ")
                ),
            )
        } else {
            let outcome = runner.run_gate(gate, &run_cwd);
            let mut passed = outcome.passed;
            let mut exit_code = outcome.exit_code;
            let mut tail = tail_chars(&outcome.output_tail, GATE_OUTPUT_TAIL_CHARS);
            changed = if passed {
                changed_frozen_paths(gate, cwd)
            } else {
                Vec::new()
            };
            if !changed.is_empty() {
                passed = false;
                exit_code = -1;
                tail = format!(
                    "[gate result discarded: frozen path(s) changed while it ran: {}. Restore them exactly and stop anything that rewrites them.]",
                    changed.join(", ")
                );
            }
            (passed, exit_code, tail)
        };
        gate.last_exit_code = Some(exit_code);
        gate.last_output_tail = tail.clone();
        if passed {
            gate.attempts = 0;
            continue;
        }
        gate.attempts = gate.attempts.saturating_add(1);
        let failure = if changed.is_empty() {
            format!("exit {exit_code}")
        } else {
            format!("frozen path(s) changed: {}", changed.join(", "))
        };
        // Snapshot the failing gate's fields so the decision can
        // own the whole vec (the loop borrower ends here).
        let (attempts, max_retries, command) =
            (gate.attempts, gate.max_retries, gate.command.clone());
        let prompt = gate_failed_prompt(&state.goal, gate, attempts, &tail);
        if attempts > max_retries {
            return GateDecision::Pause {
                gates,
                paused_reason: format!(
                    "quality gate exhausted {} retries: $ {command}",
                    attempts - 1
                ),
                verdict: "gate_failed",
                reason: format!("gate exhausted retries: $ {command}"),
                message: format!(
                    "⏸ Goal paused — quality gate still failing after {max_retries} retries: $ {command} ({failure}). Fix it manually or /goal gate remove it, then /goal resume."
                ),
            };
        }
        return GateDecision::Continue {
            gates,
            prompt,
            reason: format!("gate failed ({failure}): $ {command}"),
            message: format!(
                "✗ Quality gate failed ({}; {}/{} turns, attempt {}/{}): $ {}",
                failure, state.turns_used, state.max_turns, attempts, max_retries, command
            ),
        };
    }
    GateDecision::Pass { gates }
}

/// `/goal gate` listing (upstream `render_gates`).
pub fn render_gates(state: Option<&GoalState>) -> String {
    let Some(state) = state else {
        return "(no active goal)".to_owned();
    };
    if state.gates.is_empty() {
        return "(no quality gates — use /goal gate add <command> to require one)".to_owned();
    }
    state
        .gates
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let status = if g.last_exit_code == Some(0) {
                " ✓ passing".to_owned()
            } else if let Some(code) = g.last_exit_code {
                format!(
                    " ✗ failing (exit {code}, attempt {}/{})",
                    g.attempts, g.max_retries
                )
            } else {
                String::new()
            };
            let lock = if g.frozen.is_empty() {
                String::new()
            } else {
                let paths: Vec<&String> = g.frozen.keys().collect();
                format!(
                    " (frozen: {})",
                    paths
                        .iter()
                        .map(|p| p.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            format!("- {}. $ {}{}{}", i + 1, g.command, lock, status)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Build a validated gate from a command plus frozen digests
/// (add-time hashing is the caller's seam, via [`freeze_digest`]).
pub fn build_gate(command: &str, frozen: BTreeMap<String, String>) -> Result<GoalGate> {
    let mut gate = GoalGate::new(command.trim().to_owned());
    gate.frozen = frozen;
    gate.validate().map_err(|e| invalid(e.to_string()))?;
    Ok(gate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeRunner {
        passed: bool,
        exit_code: i64,
        tail: String,
        calls: AtomicUsize,
    }

    impl GateRunner for FakeRunner {
        fn run_gate(&self, _gate: &GoalGate, _cwd: &Path) -> GateOutcome {
            self.calls.fetch_add(1, Ordering::SeqCst);
            GateOutcome {
                passed: self.passed,
                exit_code: self.exit_code,
                output_tail: self.tail.clone(),
            }
        }
    }

    fn state_with_gate(command: &str) -> GoalState {
        let mut s = GoalState::new("ship it", 20, 0.0);
        s.gates = vec![GoalGate::new(command)];
        s
    }

    #[test]
    fn freeze_digest_file_and_tree() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::write(root.join("a.txt"), b"abc").expect("write");
        // Known SHA-256 of "abc".
        assert_eq!(
            freeze_digest("a.txt", Some(root), true).expect("digest"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        std::fs::create_dir(root.join("sub")).expect("mkdir");
        std::fs::write(root.join("sub/b.txt"), b"body").expect("write");
        let d1 = freeze_digest(".", Some(root), true).expect("tree");
        assert_eq!(
            d1,
            freeze_digest(".", Some(root), false).expect("tree again")
        );
        std::fs::write(root.join("sub/b.txt"), b"changed").expect("write");
        assert_ne!(
            d1,
            freeze_digest(".", Some(root), false).expect("tree changed")
        );
        // Missing path errors typed.
        assert!(freeze_digest("nope", Some(root), false).is_err());
        // .git refused at add time only.
        std::fs::create_dir(root.join(".git")).expect("mkdir git");
        assert!(freeze_digest(".", Some(root), true).is_err());
        assert!(freeze_digest(".", Some(root), false).is_ok());
        // Skip dirs ignored: __pycache__ content does not move digest.
        let before = freeze_digest(".", Some(root), false).expect("digest");
        std::fs::create_dir_all(root.join("__pycache__")).expect("mkdir cache");
        std::fs::write(root.join("__pycache__/x.pyc"), b"junk").expect("write");
        assert_eq!(
            before,
            freeze_digest(".", Some(root), false).expect("digest")
        );
    }

    #[cfg(unix)]
    #[test]
    fn freeze_digest_symlink_rules() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::write(root.join("real.txt"), b"data").expect("write");
        std::os::unix::fs::symlink("real.txt", root.join("link.txt")).expect("link");
        assert!(freeze_digest(".", Some(root), true).is_err());
        let d = freeze_digest(".", Some(root), false).expect("check mode records target");
        std::os::unix::fs::symlink("other", root.join("link2")).expect("link2");
        assert_ne!(d, freeze_digest(".", Some(root), false).expect("digest"));
    }

    #[test]
    fn freeze_digest_entry_cap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        for i in 0..5 {
            std::fs::write(root.join(format!("f{i}.txt")), b"x").expect("write");
        }
        assert!(freeze_digest_bounded(".", Some(root), false, 3).is_err());
        assert!(freeze_digest_bounded(".", Some(root), false, 10).is_ok());
    }

    #[test]
    fn check_gates_pass_resets_attempts() {
        let mut state = state_with_gate("make test");
        state.gates[0].attempts = 2;
        let runner = FakeRunner {
            passed: true,
            exit_code: 0,
            tail: "ok".into(),
            calls: AtomicUsize::new(0),
        };
        match check_gates(&state, Some(Path::new(".")), None, &runner) {
            GateDecision::Pass { gates } => {
                assert_eq!(gates[0].attempts, 0);
                assert_eq!(gates[0].last_exit_code, Some(0));
            }
            other => panic!("expected Pass, got {other:?}"),
        }
    }

    #[test]
    fn check_gates_fail_continues_then_exhausts() {
        let runner = FakeRunner {
            passed: false,
            exit_code: 3,
            tail: "boom".into(),
            calls: AtomicUsize::new(0),
        };
        // attempts 0 -> 1 (<=3): Continue with template prompt, no pause.
        let mut state = state_with_gate("make test");
        match check_gates(&state, Some(Path::new(".")), None, &runner) {
            GateDecision::Continue {
                gates,
                prompt,
                message,
                ..
            } => {
                assert_eq!(gates[0].attempts, 1);
                assert!(
                    prompt
                        .contains("[Continuing toward your standing goal — a quality gate failed]")
                );
                assert!(prompt.contains("Exit code: 3"));
                assert!(prompt.contains("boom"));
                assert!(message.contains("attempt 1/3"));
            }
            other => panic!("expected Continue, got {other:?}"),
        }
        // attempts 3 -> 4 (>3): Pause gate_failed.
        state.gates[0].attempts = 3;
        match check_gates(&state, Some(Path::new(".")), None, &runner) {
            GateDecision::Pause {
                gates,
                verdict,
                paused_reason,
                ..
            } => {
                assert_eq!(verdict, "gate_failed");
                assert!(paused_reason.contains("exhausted 3 retries"));
                assert_eq!(gates[0].attempts, 4);
            }
            other => panic!("expected Pause, got {other:?}"),
        }
        // Tail truncated to 3000 chars in the prompt evidence.
        let long_runner = FakeRunner {
            passed: false,
            exit_code: 1,
            tail: "y".repeat(5000),
            calls: AtomicUsize::new(0),
        };
        match check_gates(
            &state_with_gate("x"),
            Some(Path::new(".")),
            None,
            &long_runner,
        ) {
            GateDecision::Continue { prompt, .. } => {
                assert!(prompt.contains(&"y".repeat(3000)));
                assert!(!prompt.contains(&"y".repeat(3001)));
            }
            other => panic!("expected Continue, got {other:?}"),
        }
    }

    #[test]
    fn check_gates_frozen_changed_and_refusal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::write(root.join("test.txt"), b"v1").expect("write");
        let digest = freeze_digest("test.txt", Some(root), true).expect("digest");
        let mut gate = GoalGate::new("make test");
        gate.frozen.insert("test.txt".into(), digest);
        let mut state = GoalState::new("g", 20, 0.0);
        state.gates = vec![gate];
        let runner = FakeRunner {
            passed: true,
            exit_code: 0,
            tail: String::new(),
            calls: AtomicUsize::new(0),
        };
        // Unchanged: runner called, Pass.
        assert!(matches!(
            check_gates(&state, Some(root), None, &runner),
            GateDecision::Pass { .. }
        ));
        assert_eq!(runner.calls.load(Ordering::SeqCst), 1);
        // Changed: runner NOT called, Continue with not-run tail.
        std::fs::write(root.join("test.txt"), b"v2").expect("write");
        match check_gates(&state, Some(root), None, &runner) {
            GateDecision::Continue { gates, prompt, .. } => {
                assert_eq!(runner.calls.load(Ordering::SeqCst), 1);
                assert_eq!(gates[0].last_exit_code, Some(-1));
                assert!(prompt.contains("frozen path(s) changed"));
            }
            other => panic!("expected Continue, got {other:?}"),
        }
        // Workspace refusal: Pause, runner never called.
        let runner2 = FakeRunner {
            passed: true,
            exit_code: 0,
            tail: String::new(),
            calls: AtomicUsize::new(0),
        };
        match check_gates(&state, Some(root), Some("ws gone".into()), &runner2) {
            GateDecision::Pause { paused_reason, .. } => {
                assert!(paused_reason.contains("quality gates not run: ws gone"));
            }
            other => panic!("expected Pause, got {other:?}"),
        }
        assert_eq!(runner2.calls.load(Ordering::SeqCst), 0);
        // No gates: Pass without runner.
        let bare = GoalState::new("g", 20, 0.0);
        assert!(matches!(
            check_gates(&bare, Some(root), None, &runner2),
            GateDecision::Pass { .. }
        ));
        assert_eq!(runner2.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn render_gates_lines() {
        assert_eq!(render_gates(None), "(no active goal)");
        let bare = GoalState::new("g", 20, 0.0);
        assert!(render_gates(Some(&bare)).contains("(no quality gates"));
        let mut state = state_with_gate("make test");
        assert_eq!(render_gates(Some(&state)), "- 1. $ make test");
        state.gates[0].last_exit_code = Some(2);
        state.gates[0].attempts = 1;
        state.gates[0].frozen.insert("t.py".into(), "a".repeat(64));
        assert_eq!(
            render_gates(Some(&state)),
            "- 1. $ make test (frozen: t.py) ✗ failing (exit 2, attempt 1/3)"
        );
    }
}
