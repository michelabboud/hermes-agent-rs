//! Bounded execution of external service-manager commands.
//!
//! Backend tasks (systemd, launchd, Windows status) run tools such
//! as `systemctl`, `launchctl` and `schtasks.exe` through the
//! [`Manager`] seam so their logic can be tested with scripted
//! fakes. [`ProcessManager`] is the production implementation: it
//! spawns the program directly (never through a shell), closes
//! stdin, discards stderr, captures stdout through an anonymous
//! temporary file, and kills and reaps only the direct child when
//! the timeout elapses.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::error::{InstallerError, InstallerResult};

/// Maximum stdout bytes retained from a service-manager command.
/// Output above this cap is refused instead of buffered without
/// bound; one extra byte is read to detect the overflow.
pub const MAX_MANAGER_STDOUT_BYTES: usize = 64 * 1024;

/// Interval between `try_wait` polls while a command runs.
const POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Runs one external command with a timeout and captured stdout.
pub trait Manager {
    fn run(
        &self,
        program: &str,
        args: &[&str],
        timeout: Duration,
    ) -> InstallerResult<ManagerOutput>;
}

/// Captured result of a finished service-manager command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagerOutput {
    /// Process exit code. A child that exits with no code (for
    /// example, killed by a signal) is reported as an error and
    /// never reaches this struct.
    pub code: i32,
    /// Stdout decoded lossily, so non-UTF-8 output cannot fail a
    /// command that otherwise succeeded.
    pub stdout: String,
}

/// Production [`Manager`] backed by direct child processes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessManager;

/// A service lifecycle operation requested from a backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServiceAction {
    Install { force: bool, start_now: bool },
    Start,
    Stop,
    Restart,
    Status,
    Uninstall,
}

/// Observed state of one managed service definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceStatus {
    pub name: String,
    pub installed: bool,
    pub enabled: Option<bool>,
    pub running: bool,
    pub pid: Option<u32>,
    pub detail: String,
}

/// The command label used in error reports: the program's file
/// name only, never its directory, its arguments, or anything the
/// command printed.
fn command_display_name(program: &str) -> String {
    Path::new(program)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| program.to_owned())
}

fn manager_error(program: &str, reason: String) -> InstallerError {
    InstallerError::Io(std::io::Error::other(format!(
        "{}: {reason}",
        command_display_name(program)
    )))
}

impl Manager for ProcessManager {
    fn run(
        &self,
        program: &str,
        args: &[&str],
        timeout: Duration,
    ) -> InstallerResult<ManagerOutput> {
        // Anonymous temporary file for stdout: the child writes
        // straight to it, so a command that prints without bound
        // cannot exhaust this process's memory while it runs.
        let mut capture = tempfile::tempfile().map_err(|error| {
            manager_error(program, format!("cannot create capture file: {error}"))
        })?;
        let child_stdout = capture.try_clone().map_err(|error| {
            manager_error(program, format!("cannot create capture file: {error}"))
        })?;
        let mut child = Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .stdout(Stdio::from(child_stdout))
            .spawn()
            .map_err(|error| manager_error(program, format!("cannot start command: {error}")))?;

        // Poll try_wait, mirroring `cli_tails_b::wait_child_bounded`.
        // Elapsed-time arithmetic avoids overflowing an Instant for
        // very large timeouts.
        let started = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    if started.elapsed() >= timeout {
                        // Kill and reap only this direct child. A
                        // reaping failure is reported in preference
                        // to the timeout itself.
                        let _ = child.kill();
                        return match child.wait() {
                            Ok(_) => Err(manager_error(
                                program,
                                format!("timed out after {timeout:?}"),
                            )),
                            Err(error) => Err(manager_error(
                                program,
                                format!("timed out and cannot reap command: {error}"),
                            )),
                        };
                    }
                    std::thread::sleep(POLL_INTERVAL);
                }
                Err(error) => {
                    return Err(manager_error(
                        program,
                        format!("cannot reap command: {error}"),
                    ));
                }
            }
        };

        capture.seek(SeekFrom::Start(0)).map_err(|error| {
            manager_error(program, format!("cannot read command output: {error}"))
        })?;
        // Read one byte past the cap so overflow is detected
        // without buffering an unbounded capture.
        let mut bytes = Vec::new();
        capture
            .by_ref()
            .take((MAX_MANAGER_STDOUT_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| {
                manager_error(program, format!("cannot read command output: {error}"))
            })?;
        if bytes.len() > MAX_MANAGER_STDOUT_BYTES {
            return Err(manager_error(
                program,
                format!("stdout exceeds {MAX_MANAGER_STDOUT_BYTES} bytes"),
            ));
        }

        let Some(code) = status.code() else {
            return Err(manager_error(
                program,
                format!("exited without a status code ({status})"),
            ));
        };
        Ok(ManagerOutput {
            code,
            stdout: String::from_utf8_lossy(&bytes).into_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manager_missing_tool_reports_command_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let program = dir.path().join("missing-tool-hermes-xyz");
        let program = program.to_str().expect("utf8 temp path");
        let err = ProcessManager
            .run(program, &["--secret-arg-value"], Duration::from_secs(5))
            .expect_err("a missing tool must be an error");
        let text = err.to_string();
        assert!(text.contains("missing-tool-hermes-xyz"), "{text}");
        assert!(!text.contains("--secret-arg-value"), "{text}");
        assert!(
            !text.contains(dir.path().to_str().expect("utf8 temp path")),
            "{text}"
        );
    }

    #[cfg(unix)]
    fn write_script(dir: &Path, name: &str, body: &str) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.join(name);
        std::fs::write(&path, body).expect("write script fixture");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod script fixture");
        path
    }

    #[cfg(unix)]
    #[test]
    fn manager_capture_rejects_oversized_stdout() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Exactly one byte over the 64 KiB cap.
        let script = write_script(
            dir.path(),
            "oversized-tool",
            "#!/bin/sh\nprintf '%65537s' 'x' | tr ' ' 'x'\n",
        );
        let program = script.to_str().expect("utf8 temp path");
        let err = ProcessManager
            .run(program, &[], Duration::from_secs(10))
            .expect_err("oversized stdout must be refused");
        let text = err.to_string();
        assert!(text.contains("oversized-tool"), "{text}");
        assert!(text.contains("65536"), "{text}");
    }

    #[cfg(unix)]
    #[test]
    fn manager_returns_exit_code_and_stdout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = write_script(
            dir.path(),
            "chatty-tool",
            "#!/bin/sh\nprintf 'hello\\n'\nprintf 'noise\\n' >&2\nexit 7\n",
        );
        let program = script.to_str().expect("utf8 temp path");
        let output = ProcessManager
            .run(program, &[], Duration::from_secs(10))
            .expect("script run");
        assert_eq!(output.code, 7);
        assert_eq!(output.stdout, "hello\n");
    }

    #[cfg(unix)]
    #[test]
    fn manager_timeout_kills_child() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = write_script(dir.path(), "sleepy-tool", "#!/bin/sh\nexec sleep 5\n");
        let program = script.to_str().expect("utf8 temp path");
        let started = Instant::now();
        let err = ProcessManager
            .run(program, &[], Duration::from_millis(100))
            .expect_err("a timed-out command must be an error");
        assert!(started.elapsed() < Duration::from_secs(3));
        let text = err.to_string();
        assert!(text.contains("sleepy-tool"), "{text}");
        assert!(text.contains("timed out"), "{text}");
    }
}
