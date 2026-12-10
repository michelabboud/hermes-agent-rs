//! Shared error type for the supervisor and janitor.
//!
//! Vault, SSRF and CUA failures have their own enums in their modules;
//! process-lifecycle failures funnel through [`SupervisorError`] so the
//! supervisor and janitor share one vocabulary. Messages never echo file
//! contents (DevToolsActivePort excerpts, argv, env) — only reasons.

use std::path::PathBuf;

/// Errors from launching, attaching to, and reaping Chromium children.
#[derive(Debug, thiserror::Error)]
pub enum SupervisorError {
    #[error("invalid launch specification: {0}")]
    InvalidSpec(String),
    #[error("failed to create user-data directory {path}: {source}")]
    CreateUserDataDir {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("failed to spawn browser process: {0}")]
    Spawn(String),
    #[error("browser process exited during startup with status {0}")]
    ChildExited(i32),
    #[error("browser did not expose a DevTools endpoint before the deadline")]
    LaunchTimeout,
    #[error("invalid DevToolsActivePort file: {0}")]
    InvalidDevToolsFile(String),
    #[error("reading DevToolsActivePort failed: {0}")]
    ReadDevToolsFile(String),
    #[error("signalling browser process {pid} failed: {source}")]
    Signal { pid: u32, source: std::io::Error },
    #[error("waiting for browser process failed: {0}")]
    Wait(String),
    #[error(
        "refusing to track pid {0}: only pids of children this process spawned may be signalled"
    )]
    RefusedPid(u32),
}

/// Outcome of one child reaped by the janitor's escalation ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReapOutcome {
    /// Had already exited; reaped without signalling.
    AlreadyExited(i32),
    /// Exited after SIGTERM, inside the grace window.
    Terminated,
    /// Ignored SIGTERM; finished with SIGKILL.
    Killed,
}
