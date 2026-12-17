//! Windows Scheduled Task / login-item status for the root gateway.
//!
//! Reports registration (Scheduled Task `Hermes_Gateway`, else the
//! Startup-folder login item) separately from runtime ownership
//! (a supplied verified PID). Registration presence is read with
//! `schtasks.exe` through the [`Manager`] seam; the production
//! runner is `ProcessManager`, so on a machine without
//! `schtasks.exe` (every non-Windows host) the query fails and the
//! status reports registration as unavailable — never a fabricated
//! result. No launcher contents are read and no SCM creation seam
//! is called: a foreground CLI cannot run as a native SCM service
//! entry point.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::service_manager::Manager;

/// Result of [`windows_status`]: printable status lines plus
/// whether registration state could be determined at all. When
/// `registration_known` is false the lines carry the unavailable
/// notice and the process observation only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsStatus {
    pub lines: Vec<String>,
    pub registration_known: bool,
}

/// Report Windows gateway registration and process state, scoped
/// to the root gateway's `Hermes_Gateway` Scheduled Task.
///
/// `pid` is a supplied, already-verified gateway PID: reported
/// as running when present, never re-derived here. `deep` adds
/// the task name, task script path, and Startup path lines.
pub fn windows_status(
    manager: &dyn Manager,
    startup_dir: &Path,
    home: &Path,
    pid: Option<u32>,
    deep: bool,
) -> WindowsStatus {
    let mut lines = Vec::new();
    let registration_known = match query_schtasks(manager, &["/Query", "/FO", "CSV", "/NH"]) {
        None => {
            lines.push("✗ Windows service registration unavailable".to_owned());
            false
        }
        Some(csv_stdout) => {
            if csv_names_root_task(&csv_stdout) {
                lines.push(format!("✓ Scheduled Task registered: {TASK_NAME}"));
                if let Some(list_stdout) =
                    query_schtasks(manager, &["/Query", "/TN", TASK_NAME, "/V", "/FO", "LIST"])
                {
                    push_task_detail_lines(&list_stdout, &mut lines);
                    let expected = task_script_path(home);
                    if command_names_path(&list_stdout, &expected) && !is_ordinary_file(&expected) {
                        lines.push(
                            "✗ Auto-start at sign-in cannot start the gateway: launcher missing"
                                .to_owned(),
                        );
                    }
                }
            } else if let Some(entry) = startup_login_item(startup_dir) {
                lines.push(format!(
                    "✓ Windows login item installed: {}",
                    entry.display()
                ));
            } else {
                lines.push("✗ Gateway service not installed".to_owned());
            }
            true
        }
    };

    match pid {
        Some(pid) => lines.push(format!("✓ Gateway process running (PID: {pid})")),
        None => lines.push("✗ No gateway process detected".to_owned()),
    }

    if deep {
        lines.push(format!("  Task name: {TASK_NAME}"));
        lines.push(format!(
            "  Task script: {}",
            task_script_path(home).display()
        ));
        lines.push(format!("  Startup path: {}", startup_dir.display()));
    }

    WindowsStatus {
        lines,
        registration_known,
    }
}

/// Root gateway Scheduled Task name. Names with a suffix belong
/// to separate profile services and never match this status.
const TASK_NAME: &str = "Hermes_Gateway";
/// The root task as a folder-qualified CSV first column.
const TASK_NAME_WITH_FOLDER: &str = r"\Hermes_Gateway";
const SCHTASKS_EXE: &str = "schtasks.exe";
const QUERY_TIMEOUT: Duration = Duration::from_secs(10);
/// Startup-folder login item, preferred over the legacy name.
const STARTUP_VBS: &str = "Hermes_Gateway.vbs";
const STARTUP_LEGACY_CMD: &str = "Hermes_Gateway.cmd";
/// Plain native-install launcher under `<home>/gateway-service/`.
const LAUNCHER_CMD: &str = "Hermes_Gateway.cmd";

/// Run one `schtasks.exe` query. Any failure (spawn error,
/// timeout, nonzero exit) is `None`: on the CSV list query that
/// means registration is unknown, on the LIST detail query it
/// means no detail fields.
fn query_schtasks(manager: &dyn Manager, args: &[&str]) -> Option<String> {
    match manager.run(SCHTASKS_EXE, args, QUERY_TIMEOUT) {
        Ok(output) if output.code == 0 => Some(output.stdout),
        _ => None,
    }
}

fn task_script_path(home: &Path) -> PathBuf {
    home.join("gateway-service").join(LAUNCHER_CMD)
}

/// Whether any CSV row's exact first column names the root task:
/// `"\Hermes_Gateway"` or `"Hermes_Gateway"`, unquoted.
fn csv_names_root_task(csv_stdout: &str) -> bool {
    csv_stdout.lines().any(|line| {
        let first = first_csv_field(line);
        first == TASK_NAME_WITH_FOLDER || first == TASK_NAME
    })
}

/// First field of one CSV row, undoing `"…"` quoting and doubled
/// quote escapes. A leading BOM from a decoded console code page
/// is dropped with the surrounding whitespace.
fn first_csv_field(line: &str) -> String {
    let line = line.trim().trim_start_matches('\u{feff}').trim();
    if let Some(rest) = line.strip_prefix('"') {
        let mut field = String::new();
        let mut chars = rest.chars();
        while let Some(ch) = chars.next() {
            if ch != '"' {
                field.push(ch);
                continue;
            }
            // A doubled quote inside a quoted field is a literal quote.
            let mut peek = chars.clone();
            if peek.next() == Some('"') {
                chars.next();
                field.push('"');
            } else {
                break;
            }
        }
        field
    } else {
        match line.find(',') {
            Some(index) => line[..index].trim().to_owned(),
            None => line.to_owned(),
        }
    }
}

#[derive(Default)]
struct TaskDetail {
    status: Option<String>,
    last_run_time: Option<String>,
    last_run_result: Option<String>,
}

/// Parse `schtasks /Query /V /FO LIST` output, keeping only the
/// case-folded `Status`, `Last Run Time`, and `Last Run Result`
/// keys. `Last Result` is the localized alias of the last one.
fn parse_task_detail_list(list_stdout: &str) -> TaskDetail {
    let mut detail = TaskDetail::default();
    for raw_line in list_stdout.lines() {
        let Some((key, value)) = raw_line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match key.trim().to_lowercase().as_str() {
            "status" => detail.status = Some(value.to_owned()),
            "last run time" => detail.last_run_time = Some(value.to_owned()),
            "last run result" => detail.last_run_result = Some(value.to_owned()),
            "last result" if detail.last_run_result.is_none() => {
                detail.last_run_result = Some(value.to_owned());
            }
            _ => {}
        }
    }
    detail
}

fn push_task_detail_lines(list_stdout: &str, lines: &mut Vec<String>) {
    let detail = parse_task_detail_list(list_stdout);
    if let Some(status) = detail.status {
        lines.push(format!("  Status: {status}"));
    }
    if let Some(last_run_time) = detail.last_run_time {
        lines.push(format!("  Last Run Time: {last_run_time}"));
    }
    if let Some(last_run_result) = detail.last_run_result {
        lines.push(format!("  Last Run Result: {last_run_result}"));
    }
}

/// The Startup-folder login item (`Hermes_Gateway.vbs`, else the
/// legacy `.cmd`) when it exists as an ordinary file.
fn startup_login_item(startup_dir: &Path) -> Option<PathBuf> {
    for entry_name in [STARTUP_VBS, STARTUP_LEGACY_CMD] {
        let candidate = startup_dir.join(entry_name);
        if is_ordinary_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Whether `path` exists as an ordinary file. Symbolic links are
/// never followed, so a link, a directory with the entry name,
/// and an unreadable path all read as absent.
fn is_ordinary_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|metadata| metadata.file_type().is_file())
        .unwrap_or(false)
}

fn normalized_for_path_search(text: &str) -> String {
    text.replace('\\', "/").to_lowercase()
}

/// Whether the task's LIST output names `expected` — its
/// `Task To Run` command. The whole output is searched
/// separator- and case-insensitively, so the check survives
/// locales that translate the field keys.
fn command_names_path(list_stdout: &str, expected: &Path) -> bool {
    let needle = normalized_for_path_search(&expected.display().to_string());
    !needle.is_empty() && normalized_for_path_search(list_stdout).contains(&needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{InstallerError, InstallerResult};
    use crate::service_manager::ManagerOutput;
    use std::path::PathBuf;

    /// Scripted [`Manager`]: CSV-list responses for the bare
    /// `/Query /FO CSV /NH` call, LIST responses for the
    /// `/Query /TN … /V /FO LIST` detail call.
    #[derive(Clone)]
    struct FakeManager {
        csv: Result<ManagerOutput, String>,
        list: Result<ManagerOutput, String>,
    }

    fn ok(stdout: &str) -> Result<ManagerOutput, String> {
        Ok(ManagerOutput {
            code: 0,
            stdout: stdout.to_owned(),
        })
    }

    impl FakeManager {
        fn csv_only(stdout: &str) -> Self {
            Self {
                csv: ok(stdout),
                list: ok(""),
            }
        }
    }

    impl Manager for FakeManager {
        fn run(
            &self,
            _program: &str,
            args: &[&str],
            _timeout: Duration,
        ) -> InstallerResult<ManagerOutput> {
            let result = if args.contains(&"LIST") {
                &self.list
            } else {
                &self.csv
            };
            result
                .clone()
                .map_err(|message| InstallerError::Io(std::io::Error::other(message)))
        }
    }

    fn write_ordinary_file(path: &Path) -> PathBuf {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create fixture dirs");
        }
        std::fs::write(path, b"fixture").expect("write fixture file");
        path.to_path_buf()
    }

    #[test]
    fn windows_status_prefers_scheduled_task_to_login_item() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        write_ordinary_file(&startup.path().join("Hermes_Gateway.vbs"));

        // A profile-suffixed task must not satisfy the exact
        // root-name match; the exact root task follows it.
        let csv = "\"\\Hermes_Gateway_work\",\"N/A\"\n\"\\Hermes_Gateway\",\"N/A\"\n";
        let list = "HostName: TESTPC\n\
            TaskName: \\Hermes_Gateway\n\
            Status: Ready\n\
            Last Run Time: 1/2/2026 3:04:05 PM\n\
            Last Result: 0\n\
            Task To Run: wscript.exe \"C:\\elsewhere\\Hermes_Gateway.vbs\"\n";
        let manager = FakeManager {
            csv: ok(csv),
            list: ok(list),
        };

        let status = windows_status(&manager, startup.path(), home.path(), Some(42), false);

        assert!(status.registration_known, "{:?}", status.lines);
        assert!(
            status
                .lines
                .contains(&"✓ Scheduled Task registered: Hermes_Gateway".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            !status
                .lines
                .iter()
                .any(|line| line.contains("Windows login item installed")),
            "{:?}",
            status.lines
        );
        assert!(
            status.lines.contains(&"  Status: Ready".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            status
                .lines
                .contains(&"  Last Run Time: 1/2/2026 3:04:05 PM".to_string()),
            "{:?}",
            status.lines
        );
        // `Last Result` is the alias of `Last Run Result`.
        assert!(
            status.lines.contains(&"  Last Run Result: 0".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            status
                .lines
                .contains(&"✓ Gateway process running (PID: 42)".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            !status
                .lines
                .iter()
                .any(|line| line.contains("launcher missing")),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn windows_status_reports_no_gateway_process() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        let manager = FakeManager::csv_only("\"\\Some_Other_Task\",\"N/A\"\n");

        let status = windows_status(&manager, startup.path(), home.path(), None, false);

        assert!(status.registration_known, "{:?}", status.lines);
        assert!(
            status
                .lines
                .contains(&"✗ Gateway service not installed".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            status
                .lines
                .contains(&"✗ No gateway process detected".to_string()),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn windows_status_query_failure_is_unknown() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        // A Startup entry exists, but with registration unknown the
        // login-item fallback must not be reported as fact.
        write_ordinary_file(&startup.path().join("Hermes_Gateway.vbs"));
        let manager = FakeManager {
            csv: Err("schtasks.exe not found".to_owned()),
            list: ok(""),
        };

        let status = windows_status(&manager, startup.path(), home.path(), Some(42), false);

        assert!(!status.registration_known, "{:?}", status.lines);
        assert!(
            status
                .lines
                .contains(&"✗ Windows service registration unavailable".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            !status
                .lines
                .iter()
                .any(|line| line.contains("Windows login item installed")),
            "{:?}",
            status.lines
        );
        assert!(
            !status
                .lines
                .iter()
                .any(|line| line.contains("Gateway service not installed")),
            "{:?}",
            status.lines
        );
        // The PID observation is still reported.
        assert!(
            status
                .lines
                .contains(&"✓ Gateway process running (PID: 42)".to_string()),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn windows_status_falls_back_to_login_item_when_task_absent() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        let manager = FakeManager::csv_only("\"\\Some_Other_Task\",\"N/A\"\n");

        let vbs = write_ordinary_file(&startup.path().join("Hermes_Gateway.vbs"));
        let status = windows_status(&manager, startup.path(), home.path(), None, false);
        assert!(status.registration_known, "{:?}", status.lines);
        assert!(
            status.lines.contains(&format!(
                "✓ Windows login item installed: {}",
                vbs.display()
            )),
            "{:?}",
            status.lines
        );

        // The legacy `.cmd` entry counts when no `.vbs` is present.
        std::fs::remove_file(&vbs).expect("remove vbs fixture");
        let cmd = write_ordinary_file(&startup.path().join("Hermes_Gateway.cmd"));
        let status = windows_status(&manager, startup.path(), home.path(), None, false);
        assert!(
            status.lines.contains(&format!(
                "✓ Windows login item installed: {}",
                cmd.display()
            )),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn windows_status_reports_launcher_missing_for_absent_launcher() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        let expected = home
            .path()
            .join("gateway-service")
            .join("Hermes_Gateway.cmd");
        let list = format!(
            "Status: Ready\nTask To Run: wscript.exe \"{}\"\n",
            expected.display()
        );
        let manager = FakeManager {
            csv: ok(r#""\Hermes_Gateway","N/A""#),
            list: ok(&list),
        };

        let status = windows_status(&manager, startup.path(), home.path(), Some(42), false);
        assert!(
            status.lines.contains(
                &"✗ Auto-start at sign-in cannot start the gateway: launcher missing".to_string()
            ),
            "{:?}",
            status.lines
        );

        write_ordinary_file(&expected);
        let status = windows_status(&manager, startup.path(), home.path(), Some(42), false);
        assert!(
            !status
                .lines
                .iter()
                .any(|line| line.contains("launcher missing")),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn windows_status_deep_prints_paths() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        let manager = FakeManager::csv_only("");

        let status = windows_status(&manager, startup.path(), home.path(), None, true);

        assert!(
            status
                .lines
                .contains(&"  Task name: Hermes_Gateway".to_string()),
            "{:?}",
            status.lines
        );
        let script = home
            .path()
            .join("gateway-service")
            .join("Hermes_Gateway.cmd");
        assert!(
            status
                .lines
                .contains(&format!("  Task script: {}", script.display())),
            "{:?}",
            status.lines
        );
        assert!(
            status
                .lines
                .contains(&format!("  Startup path: {}", startup.path().display())),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn windows_status_nonzero_csv_query_is_unknown() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        let manager = FakeManager {
            csv: Ok(ManagerOutput {
                code: 1,
                stdout: String::new(),
            }),
            list: ok(""),
        };

        let status = windows_status(&manager, startup.path(), home.path(), None, false);

        assert!(!status.registration_known, "{:?}", status.lines);
        assert!(
            status
                .lines
                .contains(&"✗ Windows service registration unavailable".to_string()),
            "{:?}",
            status.lines
        );
        assert!(
            status
                .lines
                .contains(&"✗ No gateway process detected".to_string()),
            "{:?}",
            status.lines
        );
    }

    #[test]
    fn csv_root_task_match_is_exact() {
        assert!(csv_names_root_task(r#""\Hermes_Gateway","x""#));
        assert!(csv_names_root_task(r#""Hermes_Gateway","x""#));
        assert!(csv_names_root_task(r#"Hermes_Gateway,"x""#));
        assert!(!csv_names_root_task(r#""\Hermes_Gateway_work","x""#));
        assert!(!csv_names_root_task(r#""\Sub\Hermes_Gateway","x""#));
        assert!(!csv_names_root_task(r#""\hermes_gateway","x""#));
        assert!(!csv_names_root_task(""));
    }

    #[cfg(unix)]
    #[test]
    fn windows_status_ignores_symlinked_startup_entry() {
        let home = tempfile::tempdir().expect("home tempdir");
        let startup = tempfile::tempdir().expect("startup tempdir");
        let target = write_ordinary_file(&startup.path().join("target.vbs"));
        std::os::unix::fs::symlink(&target, startup.path().join("Hermes_Gateway.vbs"))
            .expect("symlink fixture");
        let manager = FakeManager::csv_only("");

        let status = windows_status(&manager, startup.path(), home.path(), None, false);

        assert!(
            status
                .lines
                .contains(&"✗ Gateway service not installed".to_string()),
            "{:?}",
            status.lines
        );
    }
}
