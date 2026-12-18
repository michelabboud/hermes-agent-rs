//! The stable Hermes launcher, installed once as
//! `<prefix>/bin/hermes-agent[.exe]` of a managed prefix.
//!
//! Service units and shell paths point at this file, never at a
//! release, so an upgrade or rollback only rewrites
//! `<prefix>/selection.json`. At every start the launcher derives the
//! prefix from its own path and lets
//! [`hermes_installer::managed::launcher_target`] validate the owner
//! marker, the selection, the exact generation directory and the
//! agent binary, then runs that binary with the original arguments
//! (`argv[0]` included on Unix), environment and standard handles:
//!
//! - Unix replaces this process with `exec`, so a service manager's
//!   PID, inherited socket descriptors (`LISTEN_FDS`/`LISTEN_PID`)
//!   and signals reach the agent unchanged.
//! - Windows has no `exec`: the launcher waits for the agent and
//!   exits with its exit code.
//!
//! Any invalid metadata or missing image prints
//! `Hermes installed release is unavailable: <reason>` to stderr and
//! exits 1. Nothing here writes to the prefix.

use hermes_installer::managed::launcher_target;
use std::io::Write;
use std::path::Path;
use std::process::{Command, ExitCode};

/// The fixed first half of every failure message.
const UNAVAILABLE: &str = "Hermes installed release is unavailable";

fn main() -> ExitCode {
    let target = std::env::current_exe()
        .map_err(|e| format!("cannot locate the launcher itself: {e}"))
        .and_then(|exe| launcher_target(&exe).map_err(|e| e.to_string()));
    match target {
        Ok(target) => run(&target),
        Err(reason) => unavailable(&reason),
    }
}

/// Report why no release can start and exit 1.
fn unavailable(reason: &str) -> ExitCode {
    // stderr is the only channel left; if even it is closed, the
    // exit status still carries the failure.
    let _ = writeln!(std::io::stderr(), "{UNAVAILABLE}: {reason}");
    ExitCode::from(1)
}

#[cfg(unix)]
fn run(target: &Path) -> ExitCode {
    use std::os::unix::process::CommandExt;
    let mut args = std::env::args_os();
    let argv0 = args.next().unwrap_or_else(|| target.as_os_str().to_owned());
    // `exec` only returns on failure.
    let err = Command::new(target).arg0(argv0).args(args).exec();
    unavailable(&format!("cannot start {}: {err}", target.display()))
}

#[cfg(windows)]
fn run(target: &Path) -> ExitCode {
    match Command::new(target)
        .args(std::env::args_os().skip(1))
        .status()
    {
        // `ExitCode` holds only a u8; Windows exit codes are 32-bit.
        Ok(status) => match status.code() {
            Some(code) => std::process::exit(code),
            None => unavailable(&format!("{} ended without an exit code", target.display())),
        },
        Err(err) => unavailable(&format!("cannot start {}: {err}", target.display())),
    }
}

#[cfg(not(any(unix, windows)))]
fn run(target: &Path) -> ExitCode {
    unavailable(&format!(
        "cannot start {} on this platform",
        target.display()
    ))
}
