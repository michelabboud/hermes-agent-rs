//! `hermes gateway install | uninstall | service-status` and the
//! service half of `status | start | stop | restart`: the CLI side
//! of the native login services rendered and driven by
//! `hermes-installer` (systemd user units on Linux, LaunchAgents on
//! macOS, read-only Scheduled Task / Startup status on Windows).
//!
//! Upstream reference: `hermes_cli/gateway.py` `gateway_command` and
//! `_service_call`. The rules this module keeps:
//!
//! - [`service_command`] returns `Ok(true)` when it handled the verb
//!   and `Ok(false)` only when the caller may use the existing
//!   foreground-PID status or detached lifecycle. `false` is returned
//!   only after the unit directory was read and holds no definition
//!   owned by any Hermes root. Install, uninstall and a status of an
//!   owned definition never fall back: a manager that fails or refuses
//!   is an error, and nothing is launched detached after it.
//! - The ownership receipt beside the units names the Hermes root that
//!   installed them. Every action except install reuses that receipt's
//!   saved spec; a receipt naming a different root refuses every change
//!   and names the owning root.
//! - Install resolves `PORT_GATEWAY`, `PORT_DASHBOARD` and
//!   `PORT_TUI_WS` through the daemon's resolver (explicit environment,
//!   then the troll lease). Only an absent troll executable falls back
//!   to the managed defaults; a broken lease is an error, and so is an
//!   explicit ephemeral port, because a service persists concrete
//!   addresses for its clients.
//! - Windows has no service manager here: install and uninstall refuse,
//!   status observes the existing registration and a strictly verified
//!   gateway process, and exits 1 when registration is unknown.

use std::ffi::OsString;
use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

use hermes_daemon::DaemonResult;
use hermes_daemon::config::PortSource;
use hermes_installer::service_manager::{Manager, ProcessManager, ServiceAction, ServiceStatus};
use hermes_installer::units::NativeServices;

use super::EffectivePaths;

/// Reported when no managed start path exists for this root (macOS
/// without an installed LaunchAgent, Windows always).
pub(crate) const FOREGROUND_ONLY: &str = "no managed gateway service is installed for this Hermes root; Run hermes-agent gateway run in the foreground";
/// Windows install and uninstall: this CLI cannot be an SCM service
/// entry point, so it never creates or removes a registration.
pub(crate) const WINDOWS_UNAVAILABLE: &str =
    "Windows service management is unavailable; use gateway service-status to inspect registration";
/// Platforms with no native service backend in this build.
const UNSUPPORTED_PLATFORM: &str = "login-service management is not available on this platform; run hermes-agent gateway run in the foreground";
/// Windows status when the Scheduled Task enumeration failed.
const WINDOWS_REGISTRATION_UNKNOWN: &str =
    "Windows gateway registration is unknown (the Scheduled Task query failed)";

/// Managed default listeners when no troll executable exists
/// (plan interface: loopback 10001, 10002 and 10003).
const MANAGED_DEFAULT_GATEWAY_PORT: u16 = 10001;
const MANAGED_DEFAULT_DASHBOARD_PORT: u16 = 10002;
const MANAGED_DEFAULT_TUI_PORT: u16 = 10003;
/// The tui-gateway WebSocket listener variable (the daemon config
/// exports only the gateway and dashboard names).
const PORT_TUI_WS_ENV: &str = "PORT_TUI_WS";

/// `id -u` bound, after upstream's 5 s probe timeout.
const ID_TIMEOUT: Duration = Duration::from_secs(5);
const ID_PROGRAM: &str = "id";

/// Row name for the explicit "nothing installed" row.
const ABSENT_ROW_NAME: &str = "hermes-rs gateway services";

/// Resolves one port key: the daemon's `resolve_port` in production.
type PortLookup<'a> = &'a dyn Fn(&str) -> DaemonResult<(Option<String>, PortSource)>;

/// The native service backend of the running platform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Systemd,
    Launchd,
    Windows,
    Unsupported,
}

impl Backend {
    fn host() -> Self {
        if cfg!(target_os = "linux") {
            Backend::Systemd
        } else if cfg!(target_os = "macos") {
            Backend::Launchd
        } else if cfg!(windows) {
            Backend::Windows
        } else {
            Backend::Unsupported
        }
    }
}

/// Everything the core needs from the host, resolved once.
struct Host {
    backend: Backend,
    /// Canonical Hermes root (the effective root after the
    /// Python-live diversion).
    root: PathBuf,
    /// Canonical executable the services run.
    exe: PathBuf,
    /// Unit directory (systemd), LaunchAgents directory (launchd) or
    /// Startup folder (Windows); empty when unsupported.
    dir: PathBuf,
    /// Gateway process observation for status lines: the existing
    /// verified pid on Unix, the strict record check on Windows.
    pid: Option<u32>,
}

/// What one verb printed, whether it was handled, and a failure to
/// report after the lines (Windows status with unknown registration).
#[derive(Debug, Default, PartialEq, Eq)]
struct Report {
    lines: Vec<String>,
    handled: bool,
    failure: Option<String>,
}

impl Report {
    fn handled(lines: Vec<String>) -> Self {
        Self {
            lines,
            handled: true,
            failure: None,
        }
    }

    fn fallback(lines: Vec<String>) -> Self {
        Self {
            lines,
            handled: false,
            failure: None,
        }
    }
}

/// Run `action` against the native service manager for the effective
/// root in `paths`, with `exe` as the service executable. Prints the
/// status rows to stdout. `Ok(true)`: handled. `Ok(false)`: no
/// definition is owned in the unit directory, so the caller may use
/// the foreground-PID status or detached lifecycle (Linux; Windows and
/// macOS stop; every unsupported platform). An `Err` is one line for
/// the caller to print before exiting 1.
pub(crate) fn service_command(
    paths: &EffectivePaths,
    exe: &Path,
    action: ServiceAction,
    deep: bool,
) -> Result<bool, String> {
    let backend = Backend::host();
    let env = |key: &str| std::env::var_os(key);
    let dir = match backend {
        Backend::Systemd => systemd_user_dir(&env)?,
        Backend::Launchd => launch_agents_dir(&env)?,
        Backend::Windows => windows_startup_dir(&env)?,
        Backend::Unsupported => PathBuf::new(),
    };
    // A service runs with the root as its working directory, and
    // launchd writes logs under it: create it for an install on a
    // platform that installs.
    if matches!(action, ServiceAction::Install { .. })
        && matches!(backend, Backend::Systemd | Backend::Launchd)
    {
        guard_python_live(&paths.root, paths.python_root.as_deref())?;
        std::fs::create_dir_all(&paths.root).map_err(|error| {
            format!(
                "cannot create Hermes root {}: {error}",
                paths.root.display()
            )
        })?;
    }
    let root = canonical_root(&paths.root, paths.python_root.as_deref())?;
    let exe = std::fs::canonicalize(exe)
        .map_err(|error| format!("cannot resolve the executable {}: {error}", exe.display()))?;
    let pid = match backend {
        Backend::Windows => verified_record_pid(&root, &exe),
        _ if action == ServiceAction::Status => super::live_gateway_pid(&paths.root),
        _ => None,
    };
    let host = Host {
        backend,
        root,
        exe,
        dir,
        pid,
    };
    let report = run(
        &host,
        &ProcessManager,
        action,
        deep,
        &hermes_daemon::config::resolve_port,
    )?;
    for line in &report.lines {
        println!("{line}");
    }
    match report.failure {
        Some(failure) => Err(failure),
        None => Ok(report.handled),
    }
}

/// The executable a login service runs for the invoking binary `exe`.
///
/// Inside a managed release layout that is the prefix's stable
/// launcher (`<prefix>/bin/hermes-agent`), validated against the
/// current selection, so updating or rolling back changes which
/// release the launcher starts and never the installed unit. Anywhere
/// else (a source checkout) it is `exe` itself, so an existing
/// checkout service keeps the path it was installed with. A managed
/// layout that fails validation is an error, never a fallback to `exe`.
pub(crate) fn service_executable(exe: &Path) -> Result<PathBuf, String> {
    match hermes_installer::managed::managed_prefix(exe) {
        Ok(None) => Ok(exe.to_path_buf()),
        Ok(Some(prefix)) => {
            let launcher = hermes_installer::managed::launcher_path(&prefix);
            hermes_installer::managed::launcher_target(&launcher).map_err(|error| {
                format!(
                    "the managed launcher {} is not usable: {error}",
                    launcher.display()
                )
            })?;
            Ok(launcher)
        }
        Err(error) => Err(format!(
            "the running executable is in a managed installation that is not usable: {error}"
        )),
    }
}

/// The explicit row `service-status` prints when no definition is
/// owned in the unit directory.
pub(crate) fn service_absent_row() -> String {
    format!(
        "{ABSENT_ROW_NAME}: installed=no enabled=no running=no (not installed; run gateway install)"
    )
}

/// One status row: `<name>: installed=<yes|no> enabled=<yes|no|unknown>
/// running=<yes|no> [pid=<pid>]`, then the detail in parentheses.
fn format_row(status: &ServiceStatus) -> String {
    let yes_no = |value: bool| if value { "yes" } else { "no" };
    let mut row = format!(
        "{}: installed={} enabled={} running={}",
        status.name,
        yes_no(status.installed),
        status.enabled.map_or("unknown", yes_no),
        yes_no(status.running)
    );
    if let Some(pid) = status.pid {
        row.push_str(&format!(" pid={pid}"));
    }
    if !status.detail.is_empty() {
        row.push_str(&format!(" ({})", status.detail));
    }
    row
}

fn run(
    host: &Host,
    manager: &dyn Manager,
    action: ServiceAction,
    deep: bool,
    ports: PortLookup<'_>,
) -> Result<Report, String> {
    match host.backend {
        Backend::Systemd => unix_command(host, manager, UnixPlatform::Systemd, action, deep, ports),
        Backend::Launchd => unix_command(host, manager, UnixPlatform::Launchd, action, deep, ports),
        Backend::Windows => windows_command(host, manager, action, deep),
        Backend::Unsupported => unsupported_command(action),
    }
}

/// The Unix backends this module drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnixPlatform {
    Systemd,
    Launchd,
}

#[cfg(unix)]
fn unix_command(
    host: &Host,
    manager: &dyn Manager,
    platform: UnixPlatform,
    action: ServiceAction,
    deep: bool,
    ports: PortLookup<'_>,
) -> Result<Report, String> {
    use hermes_installer::service_files::{ServiceFilesStatus, service_files_status};
    use hermes_installer::units::ServicePlatform;

    let service_platform = match platform {
        UnixPlatform::Systemd => ServicePlatform::Systemd,
        UnixPlatform::Launchd => ServicePlatform::Launchd,
    };
    // Ownership is read from the directory the manager resolves. A
    // symlinked unit directory is read through its target here; the
    // backend itself refuses to manage it.
    let probe_dir = match std::fs::canonicalize(&host.dir) {
        Ok(dir) => dir,
        Err(error) if error.kind() == io::ErrorKind::NotFound => host.dir.clone(),
        Err(error) => {
            return Err(format!(
                "cannot read service directory {}: {error}",
                host.dir.display()
            ));
        }
    };
    let owned = match service_files_status(&probe_dir, service_platform)
        .map_err(|error| error.to_string())?
    {
        ServiceFilesStatus::Absent => None,
        ServiceFilesStatus::Installed(spec) => Some(spec),
        ServiceFilesStatus::Incomplete { spec, .. } => Some(spec),
        // Only an identical install may resume it; every other action
        // is refused by the backend under its own message.
        ServiceFilesStatus::Interrupted { pending } => Some(pending),
    };

    if let Some(spec) = &owned
        && spec.home != host.root
    {
        let note = format!(
            "the hermes-rs gateway services in {} belong to Hermes root {}; this command uses root {}",
            host.dir.display(),
            spec.home.display(),
            host.root.display()
        );
        return match action {
            // Absence for this root is proven: report the owner, then
            // the caller reports this root's process state.
            ServiceAction::Status => Ok(Report::fallback(vec![format!("service: {note}")])),
            _ => Err(format!("refusing to change them: {note}")),
        };
    }

    let spec = match (&action, owned) {
        (ServiceAction::Install { .. }, _) => install_spec(host, ports)?,
        (_, Some(spec)) => spec,
        (ServiceAction::Status, None) => {
            let lines = if deep {
                vec![format!(
                    "service: not installed (no hermes-rs definition in {})",
                    host.dir.display()
                )]
            } else {
                Vec::new()
            };
            return Ok(Report::fallback(lines));
        }
        (ServiceAction::Start | ServiceAction::Restart, None) => {
            return match platform {
                UnixPlatform::Systemd => Ok(Report::fallback(Vec::new())),
                UnixPlatform::Launchd => Err(FOREGROUND_ONLY.to_owned()),
            };
        }
        (ServiceAction::Stop, None) => return Ok(Report::fallback(Vec::new())),
        // No receipt: the backend still stops and unloads units left
        // loaded from the managed directory. It reads this identity
        // only for validation; nothing is rendered from it.
        (ServiceAction::Uninstall, None) => removal_identity(host)?,
    };

    let uid = login_uid(manager)?;
    let rows = match platform {
        UnixPlatform::Systemd => hermes_installer::service_systemd::systemd(
            manager,
            &host.dir,
            uid,
            &spec,
            action.clone(),
        ),
        UnixPlatform::Launchd => hermes_installer::service_launchd::launchd(
            manager,
            &host.dir,
            uid,
            &spec,
            action.clone(),
        ),
    }
    .map_err(|error| error.to_string())?;

    let mut lines: Vec<String> = rows.iter().map(format_row).collect();
    if action == ServiceAction::Status {
        lines.push(match host.pid {
            Some(pid) => format!("gateway process: running (pid {pid})"),
            None => "gateway process: not running (no live gateway.pid record)".to_owned(),
        });
    }
    if deep {
        lines.push(format!("  Service directory: {}", host.dir.display()));
        lines.push(format!("  Hermes root: {}", spec.home.display()));
        lines.push(format!("  Executable: {}", spec.exec.display()));
    }
    Ok(Report::handled(lines))
}

#[cfg(not(unix))]
fn unix_command(
    _host: &Host,
    _manager: &dyn Manager,
    _platform: UnixPlatform,
    _action: ServiceAction,
    _deep: bool,
    _ports: PortLookup<'_>,
) -> Result<Report, String> {
    Err(UNSUPPORTED_PLATFORM.to_owned())
}

fn windows_command(
    host: &Host,
    manager: &dyn Manager,
    action: ServiceAction,
    deep: bool,
) -> Result<Report, String> {
    match action {
        ServiceAction::Install { .. } | ServiceAction::Uninstall => {
            Err(WINDOWS_UNAVAILABLE.to_owned())
        }
        // Observation only: registration and process state.
        ServiceAction::Status => {
            let status =
                hermes_installer::windows_status(manager, &host.dir, &host.root, host.pid, deep);
            Ok(Report {
                lines: status.lines,
                handled: true,
                failure: (!status.registration_known)
                    .then(|| WINDOWS_REGISTRATION_UNKNOWN.to_owned()),
            })
        }
        // No managed start path: nothing is started detached.
        ServiceAction::Start | ServiceAction::Restart => Err(FOREGROUND_ONLY.to_owned()),
        // Stopping a verified foreground gateway launches nothing.
        ServiceAction::Stop => Ok(Report::fallback(Vec::new())),
    }
}

fn unsupported_command(action: ServiceAction) -> Result<Report, String> {
    match action {
        ServiceAction::Install { .. } | ServiceAction::Uninstall => {
            Err(UNSUPPORTED_PLATFORM.to_owned())
        }
        // No service can exist here: the existing process lifecycle.
        ServiceAction::Status
        | ServiceAction::Start
        | ServiceAction::Stop
        | ServiceAction::Restart => Ok(Report::fallback(Vec::new())),
    }
}

/// The spec a fresh install publishes: this root, this executable,
/// and listeners resolved through the daemon's port resolver.
fn install_spec(host: &Host, ports: PortLookup<'_>) -> Result<NativeServices, String> {
    let spec = NativeServices {
        exec: host.exe.clone(),
        home: host.root.clone(),
        gateway: install_bind(
            hermes_daemon::PORT_GATEWAY_ENV,
            MANAGED_DEFAULT_GATEWAY_PORT,
            ports(hermes_daemon::PORT_GATEWAY_ENV),
        )?,
        dashboard: install_bind(
            hermes_daemon::PORT_DASHBOARD_ENV,
            MANAGED_DEFAULT_DASHBOARD_PORT,
            ports(hermes_daemon::PORT_DASHBOARD_ENV),
        )?,
        tui: install_bind(
            PORT_TUI_WS_ENV,
            MANAGED_DEFAULT_TUI_PORT,
            ports(PORT_TUI_WS_ENV),
        )?,
    };
    spec.validate().map_err(|error| error.to_string())?;
    Ok(spec)
}

/// This root's identity with the managed default listeners, for an
/// uninstall that found no receipt.
fn removal_identity(host: &Host) -> Result<NativeServices, String> {
    let loopback = |port| SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let spec = NativeServices {
        exec: host.exe.clone(),
        home: host.root.clone(),
        gateway: loopback(MANAGED_DEFAULT_GATEWAY_PORT),
        dashboard: loopback(MANAGED_DEFAULT_DASHBOARD_PORT),
        tui: loopback(MANAGED_DEFAULT_TUI_PORT),
    };
    spec.validate().map_err(|error| error.to_string())?;
    Ok(spec)
}

/// One service listener: an explicit or leased value must be a
/// concrete loopback address; only an absent troll executable falls
/// back to the managed default. A failed or incomplete lease is the
/// resolver's scrubbed error.
fn install_bind(
    key: &str,
    default_port: u16,
    resolved: DaemonResult<(Option<String>, PortSource)>,
) -> Result<SocketAddr, String> {
    let (raw, source) = resolved.map_err(|error| error.to_string())?;
    let addr = match (raw, source) {
        (Some(raw), _) => {
            hermes_daemon::config::parse_bind(key, Some(raw)).map_err(|error| error.to_string())?
        }
        (None, PortSource::Ephemeral) => {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), default_port)
        }
        (None, source) => {
            return Err(format!(
                "{key}: the port resolver returned no value from {source:?}; set {key}"
            ));
        }
    };
    if addr.port() == 0 {
        return Err(format!(
            "{key}: a login service needs a concrete port, not an ephemeral one; set {key} to a nonzero loopback port"
        ));
    }
    Ok(addr)
}

/// Numeric login uid from `id -u`, bounded by [`ID_TIMEOUT`].
fn login_uid(manager: &dyn Manager) -> Result<u32, String> {
    let output = manager
        .run(ID_PROGRAM, &["-u"], ID_TIMEOUT)
        .map_err(|error| format!("cannot read the login user id: {error}"))?;
    if output.code != 0 {
        return Err(format!(
            "cannot read the login user id: id -u exited with status {}",
            output.code
        ));
    }
    output
        .stdout
        .trim()
        .parse::<u32>()
        .map_err(|_| "cannot read the login user id: id -u printed no numeric uid".to_owned())
}

/// The effective root, canonical when it exists. Refuses the Python
/// live home however it is reached (directly or through a symlink).
fn canonical_root(root: &Path, python_root: Option<&Path>) -> Result<PathBuf, String> {
    if !root.is_absolute() {
        return Err(format!("Hermes root {} must be absolute", root.display()));
    }
    guard_python_live(root, python_root)?;
    let canonical = match std::fs::canonicalize(root) {
        Ok(canonical) => canonical,
        Err(error) if error.kind() == io::ErrorKind::NotFound => root.to_path_buf(),
        Err(error) => {
            return Err(format!(
                "cannot resolve Hermes root {}: {error}",
                root.display()
            ));
        }
    };
    guard_python_live(&canonical, python_root)?;
    Ok(canonical)
}

fn guard_python_live(root: &Path, python_root: Option<&Path>) -> Result<(), String> {
    let same_as_python = python_root.is_some_and(|python| {
        python == root
            || std::fs::canonicalize(python)
                .ok()
                .is_some_and(|python| python == root)
    });
    if same_as_python || super::is_python_live_shape(&root.join("state.db")) {
        return Err(format!(
            "refusing to manage services for {}: it is the Python live home (set HERMES_HOME to a Rust-owned directory)",
            root.display()
        ));
    }
    Ok(())
}

/// A nonempty absolute path from `key`, else `None`.
fn absolute_env(env: &dyn Fn(&str) -> Option<OsString>, key: &str) -> Option<PathBuf> {
    env(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

fn home_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    absolute_env(env, "HOME").ok_or_else(|| {
        "HOME is unset or not absolute; cannot locate the user service directory".to_owned()
    })
}

/// `$XDG_CONFIG_HOME/systemd/user` when that variable is absolute and
/// nonempty, else `$HOME/.config/systemd/user`.
fn systemd_user_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    let config = match absolute_env(env, "XDG_CONFIG_HOME") {
        Some(config) => config,
        None => home_dir(env)?.join(".config"),
    };
    Ok(config.join("systemd").join("user"))
}

/// `$HOME/Library/LaunchAgents`.
fn launch_agents_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    Ok(home_dir(env)?.join("Library").join("LaunchAgents"))
}

/// The Startup folder under `APPDATA`, else under
/// `USERPROFILE\AppData\Roaming`.
fn windows_startup_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, String> {
    let roaming = match absolute_env(env, "APPDATA") {
        Some(appdata) => appdata,
        None => absolute_env(env, "USERPROFILE")
            .ok_or_else(|| {
                "APPDATA and USERPROFILE are unset or not absolute; cannot locate the Startup folder"
                    .to_owned()
            })?
            .join("AppData")
            .join("Roaming"),
    };
    Ok(roaming
        .join("Microsoft")
        .join("Windows")
        .join("Start Menu")
        .join("Programs")
        .join("Startup"))
}

/// The root's recorded gateway pid, only when every check holds: a
/// readable record, a recorded creation time equal to the live one,
/// the recorded root equal to `root`, the recorded argv equal to the
/// live argv, and the live native image equal to `exe`. Any unreadable
/// piece means no verified process.
fn verified_record_pid(root: &Path, exe: &Path) -> Option<u32> {
    use hermes_daemon::pid_lock;
    let record = pid_lock::read_pid_record(&root.join(pid_lock::PID_FILENAME))?;
    if !pid_lock::pid_is_live(record.pid) {
        return None;
    }
    let recorded_start = record.start_time?;
    if pid_lock::process_start_time(record.pid)? != recorded_start {
        return None;
    }
    let recorded_root = Path::new(&record.hermes_home);
    let recorded_root = std::fs::canonicalize(recorded_root).ok()?;
    if recorded_root != root {
        return None;
    }
    if record.argv.is_empty() || pid_lock::read_proc_argv(record.pid)? != record.argv {
        return None;
    }
    (pid_lock::proc_exe(record.pid)? == exe).then_some(record.pid)
}

// ---------------------------------------------------------------------
// Managed-update restarts
//
// A managed update or rollback changes only `selection.json`; login
// services already running keep their old binary until restarted. The
// two functions below let the update capture which *owned* services
// were running before the switch and, after it, restart exactly those
// and prove the new release answers. The systemd and launchd backends
// in `hermes-installer` only act on the whole unit set, so the
// per-unit commands live here, over the same `Manager` seam.
// ---------------------------------------------------------------------

/// How long one restarted component has to prove itself.
#[cfg_attr(not(unix), allow(dead_code))]
const RESTART_VERIFY_DEADLINE: Duration = Duration::from_secs(30);
/// Pause between verification polls.
#[cfg_attr(not(unix), allow(dead_code))]
const RESTART_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// Bound on each `/health` request and each TUI socket connect.
#[cfg_attr(not(unix), allow(dead_code))]
const RESTART_REQUEST_TIMEOUT: Duration = Duration::from_secs(1);
/// Largest `/health` body read; the real one is well under 1 KiB.
#[cfg_attr(not(unix), allow(dead_code))]
const HEALTH_BODY_MAX_BYTES: usize = 64 * 1024;
/// What a healthy gateway of this product answers.
#[cfg_attr(not(unix), allow(dead_code))]
const HEALTH_STATUS_OK: &str = "ok";
#[cfg_attr(not(unix), allow(dead_code))]
const HEALTH_PLATFORM: &str = "hermes-agent";
#[cfg_attr(not(unix), allow(dead_code))]
const HEALTH_PATH: &str = "/health";
/// The properties a restart reads from `systemctl --user show`.
#[cfg(unix)]
const RESTART_SHOW_PROPERTIES: &str =
    "--property=LoadState,ActiveState,SubState,MainPID,FragmentPath";
#[cfg(unix)]
const SYSTEMCTL_PROGRAM: &str = "systemctl";
#[cfg(unix)]
const LAUNCHCTL_PROGRAM: &str = "launchctl";

/// Poll budget for [`restart_with`]; [`RESTART_POLICY`] in production.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) struct RestartPolicy {
    /// Total time one component has to verify after its restart.
    pub(crate) deadline: Duration,
    /// Pause between polls.
    pub(crate) interval: Duration,
    /// Bound on each health request and each socket connect.
    pub(crate) request_timeout: Duration,
}

/// The production budget: 30 s per component, 250 ms polls, 1 s per
/// request.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) const RESTART_POLICY: RestartPolicy = RestartPolicy {
    deadline: RESTART_VERIFY_DEADLINE,
    interval: RESTART_POLL_INTERVAL,
    request_timeout: RESTART_REQUEST_TIMEOUT,
};

/// The restartable components of the native unit set. The dashboard
/// socket is not one: its listener stays open across a restart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum Component {
    Gateway,
    Tui,
}

#[cfg_attr(not(unix), allow(dead_code))]
impl Component {
    const ALL: [Component; 2] = [Component::Gateway, Component::Tui];

    /// The manager's name for this component on `platform`.
    fn unit(self, platform: UnixPlatform) -> &'static str {
        use hermes_installer::units::{
            NATIVE_GATEWAY_LABEL, NATIVE_GATEWAY_SERVICE, NATIVE_TUI_GATEWAY_LABEL,
            NATIVE_TUI_GATEWAY_SERVICE,
        };
        match (platform, self) {
            (UnixPlatform::Systemd, Component::Gateway) => NATIVE_GATEWAY_SERVICE,
            (UnixPlatform::Systemd, Component::Tui) => NATIVE_TUI_GATEWAY_SERVICE,
            (UnixPlatform::Launchd, Component::Gateway) => NATIVE_GATEWAY_LABEL,
            (UnixPlatform::Launchd, Component::Tui) => NATIVE_TUI_GATEWAY_LABEL,
        }
    }
}

/// One owned component that was running when the snapshot was taken.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
struct RunningUnit {
    component: Component,
    /// The manager's main pid at snapshot time.
    pid: u32,
}

/// The owned login services of a managed prefix, as they stood before
/// an update changed the selection: the receipt's spec (so the
/// recorded home and listeners are used, whatever profile ran the
/// update) and the components that were running.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) struct OwnedServiceSnapshot {
    platform: UnixPlatform,
    /// Canonical unit directory holding the receipt.
    dir: PathBuf,
    uid: u32,
    spec: NativeServices,
    running: Vec<RunningUnit>,
}

impl OwnedServiceSnapshot {
    /// True when no owned service was running: nothing to restart.
    pub(crate) fn is_idle(&self) -> bool {
        self.running.is_empty()
    }

    /// The Hermes root the group was installed for (its recorded home).
    pub(crate) fn home(&self) -> &Path {
        &self.spec.home
    }
}

/// The owned login services that run `prefix`'s stable launcher, or
/// `None` when there are none (no receipt, a receipt for another
/// executable, Windows, or a platform without a service manager).
///
/// Ownership is exact: the unit directory's receipt must name
/// `<prefix>/bin/hermes-agent` itself, and a component counts as
/// running only when the manager loaded it from the managed file and
/// reports an active main process. A unit under our name loaded from
/// anywhere else is never included, so it is never restarted.
pub(crate) fn owned_service_snapshot(
    prefix: &Path,
) -> Result<Option<OwnedServiceSnapshot>, String> {
    host_snapshot(prefix, false)
}

/// [`owned_service_snapshot`] for an uninstall: the same exact
/// identity, but a half-installed group of this prefix's launcher is
/// returned (the backend removes what is left of it) instead of
/// refused with advice about updating.
pub(crate) fn owned_service_removal_snapshot(
    prefix: &Path,
) -> Result<Option<OwnedServiceSnapshot>, String> {
    host_snapshot(prefix, true)
}

fn host_snapshot(
    prefix: &Path,
    allow_partial: bool,
) -> Result<Option<OwnedServiceSnapshot>, String> {
    #[cfg(unix)]
    {
        let env = |key: &str| std::env::var_os(key);
        let (platform, dir) = match Backend::host() {
            Backend::Systemd => (UnixPlatform::Systemd, systemd_user_dir(&env)?),
            Backend::Launchd => (UnixPlatform::Launchd, launch_agents_dir(&env)?),
            Backend::Windows | Backend::Unsupported => return Ok(None),
        };
        snapshot_inner(&ProcessManager, platform, &dir, prefix, allow_partial)
    }
    #[cfg(not(unix))]
    {
        let _ = (prefix, allow_partial);
        Ok(None)
    }
}

/// Uninstall exactly the service group `snapshot` identified, through
/// this host's manager. Stops and disables the units, verifies them
/// inactive, removes the owned unit files and reloads. A manager
/// failure is the error; nothing outside the group is touched.
pub(crate) fn uninstall_owned_services(snapshot: &OwnedServiceSnapshot) -> Result<(), String> {
    #[cfg(unix)]
    {
        uninstall_with(&ProcessManager, snapshot)
    }
    #[cfg(not(unix))]
    {
        // `owned_service_removal_snapshot` never yields a snapshot here.
        let _ = snapshot;
        Err(UNSUPPORTED_PLATFORM.to_owned())
    }
}

/// [`uninstall_owned_services`] over an injected manager. The backend
/// re-locks the unit directory and requires the recorded spec (the
/// stable launcher included) to still match before it removes a file.
#[cfg(unix)]
pub(crate) fn uninstall_with(
    manager: &dyn Manager,
    snapshot: &OwnedServiceSnapshot,
) -> Result<(), String> {
    match snapshot.platform {
        UnixPlatform::Systemd => hermes_installer::service_systemd::systemd(
            manager,
            &snapshot.dir,
            snapshot.uid,
            &snapshot.spec,
            ServiceAction::Uninstall,
        ),
        UnixPlatform::Launchd => hermes_installer::service_launchd::launchd(
            manager,
            &snapshot.dir,
            snapshot.uid,
            &snapshot.spec,
            ServiceAction::Uninstall,
        ),
    }
    .map(|_| ())
    .map_err(|error| error.to_string())
}

/// Restart exactly the components running in `snapshot`, then prove
/// each one is back: the gateway answers loopback `GET /health` with
/// `status=ok`, platform `hermes-agent` and exactly `expected` as its
/// version; the TUI gateway has a new active main pid and accepts a
/// connection on its recorded socket. Stopped components stay stopped
/// and the dashboard socket is never touched.
pub(crate) async fn restart_owned_services(
    snapshot: &OwnedServiceSnapshot,
    expected: &str,
) -> Result<(), String> {
    #[cfg(unix)]
    {
        restart_with(&ProcessManager, snapshot, expected, &RESTART_POLICY).await
    }
    #[cfg(not(unix))]
    {
        // `owned_service_snapshot` never yields a snapshot here.
        let _ = (snapshot, expected);
        Err(UNSUPPORTED_PLATFORM.to_owned())
    }
}

/// [`owned_service_snapshot`] over an injected manager and unit
/// directory (the test seam; production goes through `host_snapshot`).
#[cfg(all(test, unix))]
pub(crate) fn snapshot_with(
    manager: &dyn Manager,
    platform: UnixPlatform,
    dir: &Path,
    prefix: &Path,
) -> Result<Option<OwnedServiceSnapshot>, String> {
    snapshot_inner(manager, platform, dir, prefix, false)
}

/// [`owned_service_removal_snapshot`] over an injected manager and
/// unit directory.
#[cfg(all(test, unix))]
pub(crate) fn removal_snapshot_with(
    manager: &dyn Manager,
    platform: UnixPlatform,
    dir: &Path,
    prefix: &Path,
) -> Result<Option<OwnedServiceSnapshot>, String> {
    snapshot_inner(manager, platform, dir, prefix, true)
}

/// The shared identity check behind both snapshots. `allow_partial`
/// decides what a half-installed group of this prefix's launcher is: an
/// update refuses it, an uninstall removes it.
#[cfg(unix)]
fn snapshot_inner(
    manager: &dyn Manager,
    platform: UnixPlatform,
    dir: &Path,
    prefix: &Path,
    allow_partial: bool,
) -> Result<Option<OwnedServiceSnapshot>, String> {
    use hermes_installer::service_files::{ServiceFilesStatus, service_files_status};

    let dir = match std::fs::canonicalize(dir) {
        Ok(dir) => dir,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "cannot read service directory {}: {error}",
                dir.display()
            ));
        }
    };
    let launcher = hermes_installer::managed::launcher_path(prefix);
    let spec = match service_files_status(&dir, platform.service_platform())
        .map_err(|error| error.to_string())?
    {
        ServiceFilesStatus::Absent => return Ok(None),
        ServiceFilesStatus::Installed(spec) => spec,
        // Our launcher's services are half-installed: refuse before
        // the selection changes rather than leave them on an old
        // binary without saying so.
        ServiceFilesStatus::Incomplete { spec, .. }
        | ServiceFilesStatus::Interrupted { pending: spec }
            if spec.exec == launcher && allow_partial =>
        {
            spec
        }
        ServiceFilesStatus::Incomplete { spec, .. }
        | ServiceFilesStatus::Interrupted { pending: spec }
            if spec.exec == launcher =>
        {
            return Err(format!(
                "the hermes-rs gateway services in {} for {} are not completely installed; \
                 rerun hermes-agent gateway install before updating",
                dir.display(),
                launcher.display()
            ));
        }
        ServiceFilesStatus::Incomplete { .. } | ServiceFilesStatus::Interrupted { .. } => {
            return Ok(None);
        }
    };
    // Exact identity: units installed from a checkout or another
    // prefix are not affected by this selection and are not ours.
    if spec.exec != launcher {
        return Ok(None);
    }
    let uid = login_uid(manager)?;
    let mut running = Vec::new();
    for component in Component::ALL {
        let seen = observe(manager, platform, &dir, uid, component)?;
        if seen.ours
            && let Some(pid) = seen.pid
        {
            running.push(RunningUnit { component, pid });
        }
    }
    Ok(Some(OwnedServiceSnapshot {
        platform,
        dir,
        uid,
        spec,
        running,
    }))
}

/// [`restart_owned_services`] over an injected manager and budget.
#[cfg(unix)]
pub(crate) async fn restart_with(
    manager: &dyn Manager,
    snapshot: &OwnedServiceSnapshot,
    expected: &str,
    policy: &RestartPolicy,
) -> Result<(), String> {
    use hermes_installer::service_files::{ServiceFiles, ServiceFilesStatus};

    if snapshot.is_idle() {
        return Ok(());
    }
    // Hold the unit directory so no gateway install or uninstall runs
    // between this check and the last verification.
    let guard = ServiceFiles::lock(&snapshot.dir, snapshot.platform.service_platform())
        .map_err(|error| error.to_string())?;
    match guard.status().map_err(|error| error.to_string())? {
        ServiceFilesStatus::Installed(spec) if spec == snapshot.spec => {}
        _ => {
            return Err(format!(
                "the hermes-rs gateway services in {} changed during the update; \
                 refusing to restart them",
                snapshot.dir.display()
            ));
        }
    }
    let client = health_client(policy.request_timeout)?;
    for unit in &snapshot.running {
        let name = unit.component.unit(snapshot.platform);
        // The manager's current definition, read right before acting.
        let seen = observe(
            manager,
            snapshot.platform,
            &snapshot.dir,
            snapshot.uid,
            unit.component,
        )?;
        if !seen.ours {
            return Err(format!(
                "{name} is no longer loaded from {} ({}); refusing to restart it",
                snapshot.dir.display(),
                seen.detail
            ));
        }
        restart_unit(manager, snapshot, unit.component, seen.domain.as_deref())?;
        verify_unit(manager, snapshot, unit, expected, policy, &client).await?;
    }
    drop(guard);
    Ok(())
}

impl UnixPlatform {
    #[cfg(unix)]
    fn service_platform(self) -> hermes_installer::units::ServicePlatform {
        use hermes_installer::units::ServicePlatform;
        match self {
            UnixPlatform::Systemd => ServicePlatform::Systemd,
            UnixPlatform::Launchd => ServicePlatform::Launchd,
        }
    }
}

/// One component as the manager reports it right now.
#[cfg(unix)]
#[derive(Debug)]
struct Observed {
    /// Loaded from the managed definition in the unit directory.
    ours: bool,
    /// Active main process.
    pid: Option<u32>,
    /// Settled and not running (systemd `inactive`/`failed`; launchd
    /// job no longer registered).
    stopped: bool,
    /// launchd domain target (`gui/501`) the job is registered in.
    domain: Option<String>,
    /// The raw state, for messages.
    detail: String,
}

#[cfg(unix)]
fn observe(
    manager: &dyn Manager,
    platform: UnixPlatform,
    dir: &Path,
    uid: u32,
    component: Component,
) -> Result<Observed, String> {
    match platform {
        UnixPlatform::Systemd => observe_systemd(manager, dir, component.unit(platform)),
        UnixPlatform::Launchd => observe_launchd(manager, dir, uid, component.unit(platform)),
    }
}

#[cfg(unix)]
fn observe_systemd(manager: &dyn Manager, dir: &Path, unit: &str) -> Result<Observed, String> {
    use hermes_installer::service_systemd::{SYSTEMD_BUS_UNAVAILABLE, SYSTEMD_QUERY_TIMEOUT};

    let args = [
        "--user",
        "--no-pager",
        "show",
        unit,
        RESTART_SHOW_PROPERTIES,
    ];
    let output = manager
        .run(SYSTEMCTL_PROGRAM, &args, SYSTEMD_QUERY_TIMEOUT)
        .map_err(|error| format!("{SYSTEMD_BUS_UNAVAILABLE} ({error})"))?;
    if output.code != 0 {
        return Err(format!(
            "{SYSTEMD_BUS_UNAVAILABLE} (systemctl --user show {unit} exited with status {})",
            output.code
        ));
    }
    let fields = parse_systemd_show(&output.stdout).map_err(|reason| {
        format!("systemctl --user show {unit} returned an unreadable response: {reason}")
    })?;
    let field = |key: &str| fields.get(key).map(String::as_str).unwrap_or_default();
    let load = field("LoadState");
    let active = field("ActiveState");
    let fragment = field("FragmentPath");
    if load.is_empty() || active.is_empty() {
        return Err(format!(
            "systemctl --user show {unit} returned no LoadState or ActiveState"
        ));
    }
    let pid = match field("MainPID") {
        "" => 0,
        raw => raw.parse::<u32>().map_err(|_| {
            format!("systemctl --user show {unit} returned MainPID {raw:?}, not a process id")
        })?,
    };
    Ok(Observed {
        ours: load == "loaded" && Path::new(fragment) == dir.join(unit),
        pid: (active == "active" && pid > 0).then_some(pid),
        stopped: matches!(active, "inactive" | "failed"),
        domain: None,
        detail: format!(
            "LoadState={load} ActiveState={active} SubState={} MainPID={pid} FragmentPath={}",
            field("SubState"),
            if fragment.is_empty() { "-" } else { fragment }
        ),
    })
}

/// `KEY=VALUE` lines; every non-empty line must have that shape and a
/// key may appear once.
#[cfg(unix)]
fn parse_systemd_show(stdout: &str) -> Result<std::collections::BTreeMap<String, String>, String> {
    let mut fields = std::collections::BTreeMap::new();
    for line in stdout.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| "a line is not KEY=VALUE".to_owned())?;
        if fields.insert(key.to_owned(), value.to_owned()).is_some() {
            return Err(format!("{key} appears twice"));
        }
    }
    Ok(fields)
}

#[cfg(unix)]
fn observe_launchd(
    manager: &dyn Manager,
    dir: &Path,
    uid: u32,
    label: &str,
) -> Result<Observed, String> {
    use hermes_installer::service_launchd::{LAUNCHD_MISSING_EXIT, LAUNCHD_QUERY_TIMEOUT};

    let plist = dir.join(format!("{label}.plist"));
    let mut unanswered = Vec::new();
    for domain in [format!("gui/{uid}"), format!("user/{uid}")] {
        let service = format!("{domain}/{label}");
        let output = manager
            .run(
                LAUNCHCTL_PROGRAM,
                &["print", service.as_str()],
                LAUNCHD_QUERY_TIMEOUT,
            )
            .map_err(|error| format!("cannot query launchd for {service}: {error}"))?;
        if output.code == LAUNCHD_MISSING_EXIT {
            continue;
        }
        if output.code != 0 {
            unanswered.push(format!(
                "launchctl print {service} exited with status {}",
                output.code
            ));
            continue;
        }
        let (path, state, pid) = parse_launchd_print(&output.stdout).map_err(|reason| {
            format!("launchctl print {service} returned an unreadable response: {reason}")
        })?;
        return Ok(Observed {
            ours: path.as_deref().map(Path::new) == Some(plist.as_path()),
            pid,
            stopped: false,
            detail: format!(
                "registered in {domain} from {}, state = {state}",
                path.as_deref().unwrap_or("no plist")
            ),
            domain: Some(domain),
        });
    }
    if unanswered.len() == 2 {
        // Neither domain answered: a guess either way could restart
        // or skip the wrong thing.
        return Err(format!(
            "launchd cannot be queried for {label}: {}",
            unanswered.join("; ")
        ));
    }
    Ok(Observed {
        ours: false,
        pid: None,
        stopped: true,
        domain: None,
        detail: "not registered with launchd".to_owned(),
    })
}

/// The top-level `path`, `state` and `pid` of one `launchctl print`
/// service block; nested blocks are skipped by brace depth.
#[cfg(unix)]
fn parse_launchd_print(stdout: &str) -> Result<(Option<String>, String, Option<u32>), String> {
    let mut lines = stdout
        .lines()
        .map(|line| line.trim_end_matches('\r'))
        .filter(|line| !line.trim().is_empty());
    let header = lines.next().ok_or("the output is empty")?;
    if !header.trim_end().ends_with('{') {
        return Err("the first line does not open a service block".into());
    }
    let mut depth = 1usize;
    let (mut path, mut state, mut pid) = (None, None, None);
    for line in lines {
        if depth == 0 {
            return Err("text follows the service block".into());
        }
        let text = line.trim();
        if text == "}" {
            depth -= 1;
            continue;
        }
        if text.ends_with('{') {
            depth += 1;
            continue;
        }
        if depth != 1 {
            continue;
        }
        let Some((key, value)) = text.split_once(" = ") else {
            continue;
        };
        let slot = match key {
            "path" => &mut path,
            "state" => &mut state,
            "pid" => &mut pid,
            _ => continue,
        };
        if slot.replace(value.trim().to_owned()).is_some() {
            return Err(format!("{key} appears twice"));
        }
    }
    if depth != 0 {
        return Err("the service block is not closed".into());
    }
    let state = state.ok_or("state is missing")?;
    let pid = match pid {
        None => None,
        Some(raw) => {
            let pid = raw
                .parse::<u32>()
                .map_err(|_| format!("pid {raw:?} is not a process id"))?;
            (pid > 0).then_some(pid)
        }
    };
    Ok((path, state, pid))
}

/// Replace one component's process. systemd restarts the service and
/// leaves its socket listening; launchd re-executes the job in place.
#[cfg(unix)]
fn restart_unit(
    manager: &dyn Manager,
    snapshot: &OwnedServiceSnapshot,
    component: Component,
    domain: Option<&str>,
) -> Result<(), String> {
    let name = component.unit(snapshot.platform);
    let (program, args, timeout) = match snapshot.platform {
        UnixPlatform::Systemd => (
            SYSTEMCTL_PROGRAM,
            vec!["--user".to_owned(), "restart".to_owned(), name.to_owned()],
            hermes_installer::service_systemd::SYSTEMD_ACTION_TIMEOUT,
        ),
        UnixPlatform::Launchd => {
            let domain = domain.ok_or_else(|| format!("{name} is not registered with launchd"))?;
            (
                LAUNCHCTL_PROGRAM,
                vec![
                    "kickstart".to_owned(),
                    "-k".to_owned(),
                    format!("{domain}/{name}"),
                ],
                hermes_installer::service_launchd::LAUNCHD_ACTION_TIMEOUT,
            )
        }
    };
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let output = manager
        .run(program, &args, timeout)
        .map_err(|error| format!("cannot restart {name}: {error}"))?;
    if output.code != 0 {
        return Err(format!(
            "{program} {} exited with status {}",
            args.join(" "),
            output.code
        ));
    }
    Ok(())
}

/// Poll one restarted component until it proves itself or the budget
/// runs out. A component the manager reports stopped fails at once.
#[cfg(unix)]
async fn verify_unit(
    manager: &dyn Manager,
    snapshot: &OwnedServiceSnapshot,
    unit: &RunningUnit,
    expected: &str,
    policy: &RestartPolicy,
    client: &reqwest::Client,
) -> Result<(), String> {
    let name = unit.component.unit(snapshot.platform);
    let started = std::time::Instant::now();
    loop {
        let seen = observe(
            manager,
            snapshot.platform,
            &snapshot.dir,
            snapshot.uid,
            unit.component,
        )?;
        if !seen.ours {
            return Err(format!(
                "{name} is no longer loaded from {} after its restart ({})",
                snapshot.dir.display(),
                seen.detail
            ));
        }
        if seen.stopped {
            return Err(format!(
                "{name} stopped after its restart ({})",
                seen.detail
            ));
        }
        let attempt = match (unit.component, seen.pid) {
            (_, None) => Err(format!("{name} has no running process ({})", seen.detail)),
            (Component::Gateway, Some(_)) => {
                probe_health(client, snapshot.spec.gateway, expected).await
            }
            (Component::Tui, Some(pid)) if pid == unit.pid => Err(format!(
                "{name} still runs the pid {pid} it had before the restart"
            )),
            (Component::Tui, Some(_)) => {
                std::net::TcpStream::connect_timeout(&snapshot.spec.tui, policy.request_timeout)
                    .map(drop)
                    .map_err(|error| {
                        format!(
                            "{name} does not accept connections on {}: {error}",
                            snapshot.spec.tui
                        )
                    })
            }
        };
        let last = match attempt {
            Ok(()) => return Ok(()),
            Err(reason) => reason,
        };
        if started.elapsed() + policy.interval >= policy.deadline {
            return Err(format!(
                "{name} did not verify within {} ms of its restart: {last}",
                policy.deadline.as_millis()
            ));
        }
        tokio::time::sleep(policy.interval).await;
    }
}

/// A client for the loopback health check: no proxy (environment
/// proxies never see a local request), no redirects, bounded time.
#[cfg_attr(not(unix), allow(dead_code))]
fn health_client(timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(timeout)
        .timeout(timeout)
        .build()
        .map_err(|error| format!("cannot build the health-check client: {error}"))
}

/// One `GET /health` against the loopback gateway listener. Passes
/// only on HTTP 200 with a JSON body (at most
/// [`HEALTH_BODY_MAX_BYTES`]) whose `status`, `platform` and `version`
/// are exactly `ok`, `hermes-agent` and `expected`.
#[cfg_attr(not(unix), allow(dead_code))]
async fn probe_health(
    client: &reqwest::Client,
    addr: SocketAddr,
    expected: &str,
) -> Result<(), String> {
    if !addr.ip().is_loopback() {
        return Err(format!(
            "gateway listener {addr} is not loopback; refusing to probe it"
        ));
    }
    let url = format!("http://{addr}{HEALTH_PATH}");
    let mut response = client
        .get(&url)
        .send()
        .await
        .map_err(|error| format!("gateway {HEALTH_PATH} at {addr} did not answer: {error}"))?;
    let status = response.status();
    if status != reqwest::StatusCode::OK {
        return Err(format!(
            "gateway {HEALTH_PATH} at {addr} answered HTTP {}",
            status.as_u16()
        ));
    }
    if response
        .content_length()
        .is_some_and(|length| length > HEALTH_BODY_MAX_BYTES as u64)
    {
        return Err(format!(
            "gateway {HEALTH_PATH} at {addr} announced a body over {HEALTH_BODY_MAX_BYTES} bytes"
        ));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| format!("gateway {HEALTH_PATH} at {addr} body failed: {error}"))?
    {
        if body.len() + chunk.len() > HEALTH_BODY_MAX_BYTES {
            return Err(format!(
                "gateway {HEALTH_PATH} at {addr} sent a body over {HEALTH_BODY_MAX_BYTES} bytes"
            ));
        }
        body.extend_from_slice(&chunk);
    }
    let health: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|error| format!("gateway {HEALTH_PATH} at {addr} is not JSON: {error}"))?;
    let field = |key: &str| health.get(key).and_then(serde_json::Value::as_str);
    for (key, want) in [
        ("status", HEALTH_STATUS_OK),
        ("platform", HEALTH_PLATFORM),
        ("version", expected),
    ] {
        match field(key) {
            Some(got) if got == want => {}
            Some(got) => {
                return Err(format!(
                    "gateway {HEALTH_PATH} at {addr} answered {key} {got:?}, expected {want:?}"
                ));
            }
            None => {
                return Err(format!(
                    "gateway {HEALTH_PATH} at {addr} answered no {key}, expected {want:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Tri-state linger for the `systemd_linger` doctor row: enabled,
/// disabled, or unrecognized (reported as unknown, never as yes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(unix)]
enum LingerState {
    Yes,
    No,
    Unknown,
}

/// Parse the `Linger=<yes|no|unknown>` token hermes-installer
/// embeds in the gateway status row's detail. Anything else —
/// including no token at all — is unknown.
#[cfg(unix)]
fn parse_linger_detail(detail: &str) -> LingerState {
    detail
        .split_whitespace()
        .find_map(|token| token.strip_prefix("Linger="))
        .map(|value| match value {
            "yes" => LingerState::Yes,
            "no" => LingerState::No,
            _ => LingerState::Unknown,
        })
        .unwrap_or(LingerState::Unknown)
}

/// What the service verdict mapper needs: the platform's gateway
/// unit name, whether a linger row applies (Linux with an
/// installed service), the install-file state, the manager's rows
/// (or its error), and the login uid for remedial actions.
#[cfg(unix)]
struct ServiceObservation<'a> {
    gateway_unit: &'a str,
    linger_applies: bool,
    files: &'a hermes_installer::service_files::ServiceFilesStatus,
    rows: Result<&'a [ServiceStatus], String>,
    uid: u32,
}

fn doctor_check(
    name: &'static str,
    verdict: super::DoctorVerdict,
    detail: String,
) -> super::DoctorCheck {
    super::DoctorCheck {
        name,
        verdict,
        detail,
    }
}

/// Pure verdict mapper (test seam): install-file state, manager
/// rows or the manager's error, and linger state in; `autostart`
/// plus (on Linux with an installed service) `systemd_linger`
/// doctor rows out. Read-only: every failure names one of
/// `gateway service-status --deep`, `gateway start`, or
/// `loginctl enable-linger <uid>`.
#[cfg(unix)]
fn service_check_rows(obs: &ServiceObservation<'_>) -> Vec<super::DoctorCheck> {
    use hermes_installer::service_files::ServiceFilesStatus;

    match obs.files {
        ServiceFilesStatus::Absent => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Skip,
                "no hermes-rs gateway services installed; skipped (run gateway install to manage login services)".to_owned(),
            )];
        }
        ServiceFilesStatus::Incomplete { missing, .. } => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                format!(
                    "service definitions incomplete (missing: {}); run gateway service-status --deep",
                    missing.join(", ")
                ),
            )];
        }
        ServiceFilesStatus::Interrupted { .. } => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                "service definition publication was interrupted; run gateway service-status --deep"
                    .to_owned(),
            )];
        }
        ServiceFilesStatus::Installed(_) => {}
    }

    let rows = match &obs.rows {
        Err(error) => {
            let mut out = vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                format!("service manager error: {error}; run gateway service-status --deep"),
            )];
            if obs.linger_applies {
                out.push(doctor_check(
                    "systemd_linger",
                    super::DoctorVerdict::Skip,
                    "linger state unknown (manager error); skipped".to_owned(),
                ));
            }
            return out;
        }
        Ok(rows) => *rows,
    };

    let mut out = Vec::new();
    match rows.iter().find(|row| row.name == obs.gateway_unit) {
        None => out.push(doctor_check(
            "autostart",
            super::DoctorVerdict::Fail,
            format!(
                "{} is installed but the manager does not list it (stale definition); run gateway service-status --deep",
                obs.gateway_unit
            ),
        )),
        Some(gateway) if !gateway.installed => out.push(doctor_check(
            "autostart",
            super::DoctorVerdict::Fail,
            format!(
                "{} unit file missing (stale definition); run gateway service-status --deep",
                obs.gateway_unit
            ),
        )),
        Some(gateway) if gateway.enabled.is_none() => out.push(doctor_check(
            "autostart",
            super::DoctorVerdict::Fail,
            format!(
                "{} enabled state unknown (foreign or unreadable definition); run gateway service-status --deep",
                obs.gateway_unit
            ),
        )),
        Some(gateway) if gateway.enabled == Some(false) => out.push(doctor_check(
            "autostart",
            super::DoctorVerdict::Fail,
            format!(
                "{} is installed but disabled{}; run gateway service-status --deep",
                obs.gateway_unit,
                if gateway.running {
                    " (running now; will not autostart)"
                } else {
                    " (stopped)"
                }
            ),
        )),
        Some(gateway) if gateway.running => out.push(doctor_check(
            "autostart",
            super::DoctorVerdict::Pass,
            match gateway.pid {
                Some(pid) => format!(
                    "{} is installed, enabled and running (pid {pid})",
                    obs.gateway_unit
                ),
                None => format!(
                    "{} is installed, enabled and running",
                    obs.gateway_unit
                ),
            },
        )),
        Some(_) => out.push(doctor_check(
            "autostart",
            super::DoctorVerdict::Fail,
            format!(
                "{} is enabled but stopped; run gateway start",
                obs.gateway_unit
            ),
        )),
    }

    if obs.linger_applies {
        let linger = rows
            .iter()
            .find_map(|row| match parse_linger_detail(&row.detail) {
                LingerState::Unknown => None,
                known => Some(known),
            })
            .unwrap_or(LingerState::Unknown);
        out.push(match linger {
            LingerState::Yes => doctor_check(
                "systemd_linger",
                super::DoctorVerdict::Pass,
                "linger enabled (user services start at boot without login)".to_owned(),
            ),
            LingerState::No => doctor_check(
                "systemd_linger",
                super::DoctorVerdict::Fail,
                format!("Linger is disabled; run loginctl enable-linger {}", obs.uid),
            ),
            LingerState::Unknown => doctor_check(
                "systemd_linger",
                super::DoctorVerdict::Skip,
                "linger state unknown; skipped".to_owned(),
            ),
        });
    }
    out
}

/// Windows service observation for doctor: registration and
/// process lines as reported, never managed. Unknown
/// registration and a fresh machine skip; a stale launcher
/// fails; a clean registration passes.
#[cfg_attr(unix, allow(dead_code))]
fn windows_service_checks(
    status: &hermes_installer::service_windows::WindowsStatus,
) -> Vec<super::DoctorCheck> {
    if !status.registration_known {
        return vec![doctor_check(
            "autostart",
            super::DoctorVerdict::Skip,
            "Windows gateway registration is unknown (the Scheduled Task query failed); skipped"
                .to_owned(),
        )];
    }
    if status
        .lines
        .iter()
        .any(|line| line.contains("not installed"))
    {
        return vec![doctor_check(
            "autostart",
            super::DoctorVerdict::Skip,
            "no hermes-rs gateway services installed; skipped".to_owned(),
        )];
    }
    match status.lines.iter().find(|line| line.starts_with('✗')) {
        Some(problem) => vec![doctor_check(
            "autostart",
            super::DoctorVerdict::Fail,
            format!("{problem}; run gateway service-status --deep"),
        )],
        None => vec![doctor_check(
            "autostart",
            super::DoctorVerdict::Pass,
            format!(
                "Windows gateway service present ({})",
                status.lines.join("; ")
            ),
        )],
    }
}

/// Doctor rows for the native login services: `autostart` plus,
/// on Linux with an installed service, `systemd_linger`.
/// Read-only throughout — status queries and directory reads; a
/// failing manager or unreadable directory fails the row, it
/// never installs, enables, or starts anything.
pub(crate) fn service_checks(paths: &EffectivePaths) -> Vec<super::DoctorCheck> {
    #[cfg(unix)]
    {
        service_checks_unix(paths)
    }
    #[cfg(not(unix))]
    {
        service_checks_non_unix(paths)
    }
}

#[cfg(not(unix))]
fn service_checks_non_unix(paths: &EffectivePaths) -> Vec<super::DoctorCheck> {
    let env = |key: &str| std::env::var_os(key);
    if Backend::host() != Backend::Windows {
        return vec![doctor_check(
            "autostart",
            super::DoctorVerdict::Skip,
            UNSUPPORTED_PLATFORM.to_owned(),
        )];
    }
    let dir = match windows_startup_dir(&env) {
        Ok(dir) => dir,
        Err(error) => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                format!("cannot resolve the Startup folder: {error}"),
            )];
        }
    };
    let root = match canonical_root(&paths.root, paths.python_root.as_deref()) {
        Ok(root) => root,
        Err(error) => {
            return vec![doctor_check("autostart", super::DoctorVerdict::Fail, error)];
        }
    };
    let pid = std::env::current_exe()
        .ok()
        .and_then(|exe| std::fs::canonicalize(exe).ok())
        .and_then(|exe| verified_record_pid(&root, &exe));
    let status = hermes_installer::windows_status(&ProcessManager, &dir, &root, pid, false);
    windows_service_checks(&status)
}

#[cfg(unix)]
fn service_checks_unix(paths: &EffectivePaths) -> Vec<super::DoctorCheck> {
    use hermes_installer::service_files::{ServiceFilesStatus, service_files_status};
    use hermes_installer::service_manager::ServiceAction;
    use hermes_installer::units::ServicePlatform;

    let env = |key: &str| std::env::var_os(key);
    let (platform, service_platform) = match Backend::host() {
        Backend::Systemd => (UnixPlatform::Systemd, ServicePlatform::Systemd),
        Backend::Launchd => (UnixPlatform::Launchd, ServicePlatform::Launchd),
        Backend::Windows | Backend::Unsupported => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Skip,
                UNSUPPORTED_PLATFORM.to_owned(),
            )];
        }
    };
    let dir = match platform {
        UnixPlatform::Systemd => systemd_user_dir(&env),
        UnixPlatform::Launchd => launch_agents_dir(&env),
    };
    let dir = match dir {
        Ok(dir) => dir,
        Err(error) => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                format!("cannot resolve the service directory: {error}"),
            )];
        }
    };
    // Ownership is read from the directory the manager resolves,
    // mirroring the status verb (a symlinked unit directory reads
    // through its target for observation).
    let probe_dir = match std::fs::canonicalize(&dir) {
        Ok(dir) => dir,
        Err(error) if error.kind() == io::ErrorKind::NotFound => dir.clone(),
        Err(error) => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                format!("cannot read service directory {}: {error}", dir.display()),
            )];
        }
    };
    let files = match service_files_status(&probe_dir, service_platform) {
        Ok(files) => files,
        Err(error) => {
            return vec![doctor_check(
                "autostart",
                super::DoctorVerdict::Fail,
                format!(
                    "cannot read service definitions in {}: {error}; run gateway service-status --deep",
                    probe_dir.display()
                ),
            )];
        }
    };
    let gateway_unit: &str = match platform {
        UnixPlatform::Systemd => hermes_installer::units::NATIVE_GATEWAY_SERVICE,
        UnixPlatform::Launchd => hermes_installer::units::NATIVE_GATEWAY_LABEL,
    };
    let linger_applies = platform == UnixPlatform::Systemd;
    let spec = match &files {
        ServiceFilesStatus::Installed(spec) => spec,
        _ => {
            return service_check_rows(&ServiceObservation {
                gateway_unit,
                linger_applies,
                files: &files,
                rows: Ok(&[]),
                uid: 0,
            });
        }
    };
    let root = match canonical_root(&paths.root, paths.python_root.as_deref()) {
        Ok(root) => root,
        Err(error) => {
            return vec![doctor_check("autostart", super::DoctorVerdict::Fail, error)];
        }
    };
    if spec.home != root {
        return vec![doctor_check(
            "autostart",
            super::DoctorVerdict::Skip,
            format!(
                "the hermes-rs gateway services in {} belong to Hermes root {}; skipped (this command uses root {})",
                dir.display(),
                spec.home.display(),
                root.display()
            ),
        )];
    }
    let manager = &ProcessManager;
    let uid = match login_uid(manager) {
        Ok(uid) => uid,
        Err(error) => {
            return service_check_rows(&ServiceObservation {
                gateway_unit,
                linger_applies,
                files: &files,
                rows: Err(error),
                uid: 0,
            });
        }
    };
    let rows = match platform {
        UnixPlatform::Systemd => hermes_installer::service_systemd::systemd(
            manager,
            &dir,
            uid,
            spec,
            ServiceAction::Status,
        ),
        UnixPlatform::Launchd => hermes_installer::service_launchd::launchd(
            manager,
            &dir,
            uid,
            spec,
            ServiceAction::Status,
        ),
    };
    match rows {
        Ok(rows) => service_check_rows(&ServiceObservation {
            gateway_unit,
            linger_applies,
            files: &files,
            rows: Ok(&rows),
            uid,
        }),
        Err(error) => service_check_rows(&ServiceObservation {
            gateway_unit,
            linger_applies,
            files: &files,
            rows: Err(error.to_string()),
            uid,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_daemon::DaemonError;
    use hermes_installer::service_manager::ManagerOutput;
    use hermes_installer::{InstallerError, InstallerResult};
    use std::cell::RefCell;

    /// Answers `id -u` with a uid; every other command fails the way a
    /// missing or unreachable service manager does. Records every call.
    struct FailingManager {
        calls: RefCell<Vec<String>>,
    }

    impl FailingManager {
        fn new() -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
            }
        }
    }

    impl Manager for FailingManager {
        fn run(
            &self,
            program: &str,
            args: &[&str],
            _timeout: Duration,
        ) -> InstallerResult<ManagerOutput> {
            self.calls
                .borrow_mut()
                .push(format!("{program} {}", args.join(" ")));
            if program == ID_PROGRAM {
                return Ok(ManagerOutput {
                    code: 0,
                    stdout: "1000\n".to_owned(),
                });
            }
            Err(InstallerError::Io(io::Error::other(format!(
                "{program}: cannot start command: not found"
            ))))
        }
    }

    fn no_ports(_key: &str) -> DaemonResult<(Option<String>, PortSource)> {
        panic!("port resolution must not run for this action")
    }

    fn absent_troll(_key: &str) -> DaemonResult<(Option<String>, PortSource)> {
        Ok((None, PortSource::Ephemeral))
    }

    fn spec_for(root: &Path) -> NativeServices {
        let loopback = |port| SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
        NativeServices {
            exec: PathBuf::from("/opt/hermes/bin/hermes-agent"),
            home: root.to_path_buf(),
            gateway: loopback(MANAGED_DEFAULT_GATEWAY_PORT),
            dashboard: loopback(MANAGED_DEFAULT_DASHBOARD_PORT),
            tui: loopback(MANAGED_DEFAULT_TUI_PORT),
        }
    }

    struct Fixture {
        _tmp: tempfile::TempDir,
        root: PathBuf,
        units: PathBuf,
    }

    fn fixture() -> Fixture {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base = std::fs::canonicalize(tmp.path()).expect("canonical tempdir");
        let root = base.join("root");
        let units = base.join("units");
        std::fs::create_dir_all(&root).expect("root");
        std::fs::create_dir_all(&units).expect("units");
        Fixture {
            _tmp: tmp,
            root,
            units,
        }
    }

    fn host(fixture: &Fixture, backend: Backend) -> Host {
        Host {
            backend,
            root: fixture.root.clone(),
            exe: PathBuf::from("/opt/hermes/bin/hermes-agent"),
            dir: fixture.units.clone(),
            pid: None,
        }
    }

    #[cfg(unix)]
    fn publish_receipt(units: &Path, spec: &NativeServices) {
        use hermes_installer::service_files::ServiceFiles;
        use hermes_installer::units::ServicePlatform;
        ServiceFiles::lock(units, ServicePlatform::Systemd)
            .expect("lock")
            .install(spec, false)
            .expect("publish owned units");
    }

    #[cfg(unix)]
    #[test]
    fn native_service_action_uses_no_fallback_on_manager_failure() {
        let fixture = fixture();
        publish_receipt(&fixture.units, &spec_for(&fixture.root));
        let host = host(&fixture, Backend::Systemd);
        for action in [
            ServiceAction::Status,
            ServiceAction::Start,
            ServiceAction::Stop,
            ServiceAction::Restart,
            ServiceAction::Uninstall,
        ] {
            let manager = FailingManager::new();
            let error = run(&host, &manager, action.clone(), false, &no_ports)
                .expect_err("an installed service whose manager fails is an error");
            assert!(error.contains("systemctl"), "{action:?}: {error}");
            assert!(
                manager
                    .calls
                    .borrow()
                    .iter()
                    .any(|call| call.starts_with("systemctl")),
                "{action:?} must ask the manager"
            );
        }
        // The owned units are untouched by the failed actions.
        assert!(fixture.units.join("hermes-rs-gateway.service").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn gateway_service_absent_definition_permits_linux_fallback_only() {
        let fixture = fixture();
        let manager = FailingManager::new();
        let linux = host(&fixture, Backend::Systemd);
        for action in [
            ServiceAction::Status,
            ServiceAction::Start,
            ServiceAction::Stop,
            ServiceAction::Restart,
        ] {
            let report =
                run(&linux, &manager, action.clone(), false, &no_ports).expect("absent definition");
            assert!(!report.handled, "{action:?}");
            assert!(report.lines.is_empty(), "{action:?}");
        }
        assert!(
            manager.calls.borrow().is_empty(),
            "proving absence reads the unit directory, not the manager"
        );
        let deep = run(&linux, &manager, ServiceAction::Status, true, &no_ports)
            .expect("deep status of an absent definition");
        assert!(!deep.handled);
        assert_eq!(deep.lines.len(), 1, "{:?}", deep.lines);
        assert!(deep.lines[0].contains("not installed"), "{:?}", deep.lines);

        let macos = host(&fixture, Backend::Launchd);
        for action in [ServiceAction::Start, ServiceAction::Restart] {
            let error = run(&macos, &manager, action.clone(), false, &no_ports)
                .expect_err("macOS has no unmanaged start path");
            assert_eq!(error, FOREGROUND_ONLY, "{action:?}");
        }
        let report = run(&macos, &manager, ServiceAction::Status, false, &no_ports)
            .expect("status falls back to the process observation");
        assert!(!report.handled);
    }

    #[cfg(unix)]
    #[test]
    fn gateway_service_install_and_uninstall_never_fall_back() {
        let fixture = fixture();
        let host = host(&fixture, Backend::Systemd);
        let manager = FailingManager::new();
        let error = run(
            &host,
            &manager,
            ServiceAction::Install {
                force: false,
                start_now: true,
            },
            false,
            &absent_troll,
        )
        .expect_err("an unreachable manager fails install");
        assert!(
            error.contains("systemd user manager unavailable"),
            "{error}"
        );
        let error = run(&host, &manager, ServiceAction::Uninstall, false, &no_ports)
            .expect_err("an unreachable manager fails uninstall");
        assert!(
            error.contains("systemd user manager unavailable"),
            "{error}"
        );
        // Install wrote nothing before the manager answered.
        assert!(!fixture.units.join("hermes-rs-gateway.service").exists());
    }

    #[cfg(unix)]
    #[test]
    fn gateway_service_refuses_changes_to_another_roots_units() {
        let fixture = fixture();
        let other_root = fixture.root.parent().expect("parent").join("other-root");
        std::fs::create_dir_all(&other_root).expect("other root");
        publish_receipt(&fixture.units, &spec_for(&other_root));
        let host = host(&fixture, Backend::Systemd);
        let manager = FailingManager::new();
        for action in [
            ServiceAction::Install {
                force: true,
                start_now: true,
            },
            ServiceAction::Uninstall,
            ServiceAction::Start,
            ServiceAction::Stop,
            ServiceAction::Restart,
        ] {
            let error = run(&host, &manager, action.clone(), false, &absent_troll)
                .expect_err("another root's units are never changed");
            assert!(error.contains("refusing"), "{action:?}: {error}");
            assert!(
                error.contains(&other_root.display().to_string()),
                "{action:?} must name the owning root: {error}"
            );
        }
        let report = run(&host, &manager, ServiceAction::Status, false, &no_ports)
            .expect("status reports the owner");
        assert!(!report.handled);
        assert!(
            report.lines[0].contains(&other_root.display().to_string()),
            "{:?}",
            report.lines
        );
        assert!(manager.calls.borrow().is_empty());
    }

    #[test]
    fn gateway_service_install_ports_fall_back_only_for_absent_troll() {
        let default = install_bind("PORT_GATEWAY", 10001, Ok((None, PortSource::Ephemeral)))
            .expect("absent troll uses the managed default");
        assert_eq!(default.to_string(), "127.0.0.1:10001");

        let leased = install_bind(
            "PORT_GATEWAY",
            10001,
            Ok((Some("10077".to_owned()), PortSource::Troll)),
        )
        .expect("lease");
        assert_eq!(leased.to_string(), "127.0.0.1:10077");

        let explicit = install_bind(
            "PORT_DASHBOARD",
            10002,
            Ok((Some("127.0.0.1:18080".to_owned()), PortSource::Environment)),
        )
        .expect("explicit");
        assert_eq!(explicit.to_string(), "127.0.0.1:18080");

        let failed = install_bind(
            "PORT_GATEWAY",
            10001,
            Err(DaemonError::PortRegistry {
                key: "PORT_GATEWAY".to_owned(),
                reason: "exit status 17".to_owned(),
            }),
        )
        .expect_err("a broken lease never falls back");
        assert!(failed.contains("troll port lookup failed"), "{failed}");

        let ephemeral = install_bind(
            "PORT_TUI_WS",
            10003,
            Ok((Some("0".to_owned()), PortSource::Environment)),
        )
        .expect_err("an explicit ephemeral port cannot be persisted");
        assert!(ephemeral.contains("concrete port"), "{ephemeral}");

        let public = install_bind(
            "PORT_GATEWAY",
            10001,
            Ok((Some("0.0.0.0:10001".to_owned()), PortSource::Environment)),
        )
        .expect_err("non-loopback refused");
        assert!(public.contains("not loopback"), "{public}");
    }

    #[test]
    fn gateway_service_rows_report_each_state_independently() {
        let row = format_row(&ServiceStatus {
            name: "hermes-rs-gateway.service".to_owned(),
            installed: true,
            enabled: Some(true),
            running: true,
            pid: Some(4242),
            detail: "ActiveState=active".to_owned(),
        });
        assert_eq!(
            row,
            "hermes-rs-gateway.service: installed=yes enabled=yes running=yes pid=4242 (ActiveState=active)"
        );
        let row = format_row(&ServiceStatus {
            name: "ai.hermes-rs.gateway".to_owned(),
            installed: false,
            enabled: None,
            running: false,
            pid: None,
            detail: String::new(),
        });
        assert_eq!(
            row,
            "ai.hermes-rs.gateway: installed=no enabled=unknown running=no"
        );
        assert!(service_absent_row().contains("installed=no enabled=no running=no"));
    }

    #[test]
    fn gateway_service_windows_observes_only() {
        let fixture = fixture();
        let host = host(&fixture, Backend::Windows);
        let manager = FailingManager::new();
        for action in [
            ServiceAction::Install {
                force: false,
                start_now: true,
            },
            ServiceAction::Uninstall,
        ] {
            let error = run(&host, &manager, action.clone(), false, &no_ports)
                .expect_err("Windows never mutates registration");
            assert_eq!(error, WINDOWS_UNAVAILABLE, "{action:?}");
        }
        for action in [ServiceAction::Start, ServiceAction::Restart] {
            let error = run(&host, &manager, action.clone(), false, &no_ports)
                .expect_err("no managed start path");
            assert_eq!(error, FOREGROUND_ONLY, "{action:?}");
        }
        // A failed enumeration still prints every line, then fails.
        let report =
            run(&host, &manager, ServiceAction::Status, true, &no_ports).expect("status report");
        assert!(report.handled);
        assert!(
            report
                .lines
                .iter()
                .any(|line| line.contains("registration unavailable")),
            "{:?}",
            report.lines
        );
        assert!(
            report
                .lines
                .iter()
                .any(|line| line.contains("No gateway process detected")),
            "{:?}",
            report.lines
        );
        assert_eq!(
            report.failure.as_deref(),
            Some(WINDOWS_REGISTRATION_UNKNOWN)
        );
    }

    #[test]
    fn gateway_service_directories_follow_the_environment() {
        let env_of = |pairs: &'static [(&'static str, &'static str)]| {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, value)| OsString::from(value))
            }
        };
        let xdg = env_of(&[("XDG_CONFIG_HOME", "/cfg"), ("HOME", "/home/u")]);
        assert_eq!(
            systemd_user_dir(&xdg).expect("xdg"),
            PathBuf::from("/cfg/systemd/user")
        );
        let relative_xdg = env_of(&[("XDG_CONFIG_HOME", "cfg"), ("HOME", "/home/u")]);
        assert_eq!(
            systemd_user_dir(&relative_xdg).expect("home fallback"),
            PathBuf::from("/home/u/.config/systemd/user")
        );
        let empty_xdg = env_of(&[("XDG_CONFIG_HOME", ""), ("HOME", "/home/u")]);
        assert_eq!(
            systemd_user_dir(&empty_xdg).expect("home fallback"),
            PathBuf::from("/home/u/.config/systemd/user")
        );
        assert!(systemd_user_dir(&env_of(&[])).is_err());
        assert_eq!(
            launch_agents_dir(&env_of(&[("HOME", "/Users/u")])).expect("agents"),
            PathBuf::from("/Users/u/Library/LaunchAgents")
        );
        assert!(windows_startup_dir(&env_of(&[])).is_err());
    }

    #[test]
    fn gateway_service_login_uid_requires_a_number() {
        struct Answer(i32, &'static str);
        impl Manager for Answer {
            fn run(
                &self,
                _program: &str,
                _args: &[&str],
                _timeout: Duration,
            ) -> InstallerResult<ManagerOutput> {
                Ok(ManagerOutput {
                    code: self.0,
                    stdout: self.1.to_owned(),
                })
            }
        }
        assert_eq!(login_uid(&Answer(0, "501\n")).expect("uid"), 501);
        assert!(login_uid(&Answer(1, "501\n")).is_err());
        assert!(login_uid(&Answer(0, "uid=501(u)\n")).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn gateway_service_verified_pid_requires_every_record_field() {
        use hermes_daemon::pid_lock;
        let fixture = fixture();
        let own = std::process::id();
        let exe = pid_lock::proc_exe(own).expect("own exe");
        let record = pid_lock::current_pid_record(&fixture.root);
        let write = |record: &pid_lock::PidRecord| {
            std::fs::write(
                fixture.root.join(pid_lock::PID_FILENAME),
                serde_json::to_string(record).expect("record json"),
            )
            .expect("write record");
        };
        write(&record);
        assert_eq!(verified_record_pid(&fixture.root, &exe), Some(own));

        assert_eq!(
            verified_record_pid(&fixture.root, Path::new("/opt/other/hermes-agent")),
            None,
            "a different native image is not this gateway"
        );
        let mut other_root = record.clone();
        other_root.hermes_home = fixture.units.display().to_string();
        write(&other_root);
        assert_eq!(verified_record_pid(&fixture.root, &exe), None);
        let mut other_argv = record.clone();
        other_argv.argv.push("--extra".to_owned());
        write(&other_argv);
        assert_eq!(verified_record_pid(&fixture.root, &exe), None);
        let mut no_start = record.clone();
        no_start.start_time = None;
        write(&no_start);
        assert_eq!(verified_record_pid(&fixture.root, &exe), None);
    }

    #[test]
    fn service_executable_keeps_a_checkout_binary_and_refuses_a_missing_one() {
        let dir = tempfile::tempdir().expect("dir");
        let exe = dir.path().join("hermes-agent");
        std::fs::write(&exe, b"#!/bin/sh\n").expect("write exe");
        // Not inside `releases/<v>-<sha>/payload/bin`: a source build
        // keeps the exact path it was started from.
        assert_eq!(service_executable(&exe), Ok(exe.clone()));
        // A path that cannot be resolved is an error, not a guess.
        let error = service_executable(&dir.path().join("absent")).expect_err("absent");
        assert!(error.contains("not usable"), "{error}");
    }

    /// A loopback server answering every connection with `response`.
    fn serve_fixed(response: Vec<u8>) -> SocketAddr {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut request = Vec::new();
                let mut chunk = [0u8; 1024];
                while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => request.extend_from_slice(&chunk[..n]),
                    }
                }
                let _ = stream.write_all(&response);
            }
        });
        addr
    }

    fn json_response(body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn probe(addr: SocketAddr, expected: &str) -> Result<(), String> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(async {
                let client = health_client(Duration::from_secs(2)).expect("client");
                probe_health(&client, addr, expected).await
            })
    }

    #[test]
    fn managed_health_probe_requires_exact_identity_and_refuses_redirects() {
        let good = r#"{"status":"ok","platform":"hermes-agent","version":"1.2.3"}"#;
        assert_eq!(probe(serve_fixed(json_response(good)), "1.2.3"), Ok(()));

        let cases = [
            (
                r#"{"status":"ok","platform":"hermes-agent","version":"1.2.2"}"#,
                "version \"1.2.2\", expected \"1.2.3\"",
            ),
            (
                r#"{"status":"ok","platform":"hermes-agent","version":"1.2.3-rc.1"}"#,
                "version \"1.2.3-rc.1\"",
            ),
            (
                r#"{"status":"degraded","platform":"hermes-agent","version":"1.2.3"}"#,
                "status \"degraded\"",
            ),
            (
                r#"{"status":"ok","platform":"hermes-dashboard","version":"1.2.3"}"#,
                "platform \"hermes-dashboard\"",
            ),
            (r#"{"status":"ok","version":"1.2.3"}"#, "no platform"),
            ("<html>ok</html>", "not JSON"),
        ];
        for (body, needle) in cases {
            let error = probe(serve_fixed(json_response(body)), "1.2.3").expect_err(body);
            assert!(error.contains(needle), "{body}: {error}");
        }

        // A redirect is reported, never followed — even to a healthy
        // loopback listener.
        let healthy = serve_fixed(json_response(good));
        let redirect = format!(
            "HTTP/1.1 302 Found\r\nlocation: http://{healthy}/health\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
        );
        let error = probe(serve_fixed(redirect.into_bytes()), "1.2.3").expect_err("redirect");
        assert!(error.contains("HTTP 302"), "{error}");
        let error = probe(
            serve_fixed(b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_vec()),
            "1.2.3",
        )
        .expect_err("503");
        assert!(error.contains("HTTP 503"), "{error}");

        // The body is bounded whether or not its length is announced.
        let big = "x".repeat(HEALTH_BODY_MAX_BYTES + 1);
        let error = probe(serve_fixed(json_response(&big)), "1.2.3").expect_err("announced");
        assert!(error.contains("over"), "{error}");
        let unannounced = format!("HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n{big}").into_bytes();
        let error = probe(serve_fixed(unannounced), "1.2.3").expect_err("streamed");
        assert!(error.contains("over"), "{error}");

        // Only loopback is ever probed.
        let error =
            probe("192.0.2.1:10001".parse().expect("addr"), "1.2.3").expect_err("non-loopback");
        assert!(error.contains("not loopback"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn managed_restart_launchd_kickstarts_only_owned_running_jobs() {
        use hermes_installer::service_files::ServiceFiles;
        use hermes_installer::units::{
            NATIVE_GATEWAY_LABEL, NATIVE_TUI_GATEWAY_LABEL, ServicePlatform,
        };
        use std::sync::{Arc, Mutex};

        /// gateway: running in gui/1000 from a foreign plist.
        /// tui: missing from gui/1000, running in user/1000 from ours.
        struct FakeLaunchd {
            units: PathBuf,
            tui_pid: Arc<Mutex<u32>>,
            calls: RefCell<Vec<String>>,
        }

        impl Manager for FakeLaunchd {
            fn run(
                &self,
                program: &str,
                args: &[&str],
                _timeout: Duration,
            ) -> InstallerResult<ManagerOutput> {
                self.calls
                    .borrow_mut()
                    .push(format!("{program} {}", args.join(" ")));
                let block = |service: &str, path: String, pid: u32| ManagerOutput {
                    code: 0,
                    stdout: format!(
                        "{service} = {{\n\tactive count = 1\n\tpath = {path}\n\tstate = running\n\tpid = {pid}\n\tenvironment = {{\n\t\tpid = 7\n\t}}\n}}\n"
                    ),
                };
                let gateway = format!("gui/1000/{NATIVE_GATEWAY_LABEL}");
                let tui_gui = format!("gui/1000/{NATIVE_TUI_GATEWAY_LABEL}");
                let tui_user = format!("user/1000/{NATIVE_TUI_GATEWAY_LABEL}");
                Ok(match (program, args) {
                    ("id", ["-u"]) => ManagerOutput {
                        code: 0,
                        stdout: "1000\n".into(),
                    },
                    ("launchctl", ["print", service]) if *service == gateway => block(
                        service,
                        format!("/Library/LaunchAgents/{NATIVE_GATEWAY_LABEL}.plist"),
                        10,
                    ),
                    ("launchctl", ["print", service]) if *service == tui_gui => ManagerOutput {
                        code: hermes_installer::service_launchd::LAUNCHD_MISSING_EXIT,
                        stdout: String::new(),
                    },
                    ("launchctl", ["print", service]) if *service == tui_user => block(
                        service,
                        self.units
                            .join(format!("{NATIVE_TUI_GATEWAY_LABEL}.plist"))
                            .display()
                            .to_string(),
                        *self.tui_pid.lock().expect("pid"),
                    ),
                    ("launchctl", ["kickstart", "-k", service]) if *service == tui_user => {
                        *self.tui_pid.lock().expect("pid") += 1;
                        ManagerOutput {
                            code: 0,
                            stdout: String::new(),
                        }
                    }
                    _ => ManagerOutput {
                        code: 1,
                        stdout: String::new(),
                    },
                })
            }
        }

        let fixture = fixture();
        let prefix = fixture.root.join("managed");
        let tui = std::net::TcpListener::bind("127.0.0.1:0").expect("bind tui");
        let loopback = |port| SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
        let spec = NativeServices {
            exec: hermes_installer::managed::launcher_path(&prefix),
            home: fixture.root.clone(),
            gateway: loopback(MANAGED_DEFAULT_GATEWAY_PORT),
            dashboard: loopback(MANAGED_DEFAULT_DASHBOARD_PORT),
            tui: tui.local_addr().expect("addr"),
        };
        ServiceFiles::lock(&fixture.units, ServicePlatform::Launchd)
            .expect("lock")
            .install(&spec, false)
            .expect("publish plists");
        let manager = FakeLaunchd {
            units: fixture.units.clone(),
            tui_pid: Arc::new(Mutex::new(20)),
            calls: RefCell::new(Vec::new()),
        };

        let snapshot = snapshot_with(&manager, UnixPlatform::Launchd, &fixture.units, &prefix)
            .expect("snapshot")
            .expect("owned services");
        assert_eq!(
            snapshot.running,
            vec![RunningUnit {
                component: Component::Tui,
                pid: 20
            }],
            "the foreign gateway job is not ours"
        );
        let policy = RestartPolicy {
            deadline: Duration::from_millis(500),
            interval: Duration::from_millis(20),
            request_timeout: Duration::from_millis(300),
        };
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(restart_with(&manager, &snapshot, "1.2.3", &policy))
            .expect("tui restarted and verified");
        let calls = manager.calls.borrow();
        let kicks: Vec<&String> = calls
            .iter()
            .filter(|call| call.contains("kickstart") || call.contains("bootout"))
            .collect();
        assert_eq!(
            kicks,
            [&format!(
                "launchctl kickstart -k user/1000/{NATIVE_TUI_GATEWAY_LABEL}"
            )]
        );
        assert_eq!(*manager.tui_pid.lock().expect("pid"), 21);

        // Another prefix's launcher is not ours: no snapshot at all.
        let other = fixture.root.join("other-prefix");
        assert_eq!(
            snapshot_with(&manager, UnixPlatform::Launchd, &fixture.units, &other)
                .expect("snapshot"),
            None
        );
    }

    #[cfg(unix)]
    fn doctor_verdict(checks: &[crate::DoctorCheck], name: &str) -> crate::DoctorVerdict {
        checks
            .iter()
            .find(|check| check.name == name)
            .expect("check present")
            .verdict
    }

    #[cfg(unix)]
    fn doctor_detail<'a>(checks: &'a [crate::DoctorCheck], name: &str) -> &'a str {
        checks
            .iter()
            .find(|check| check.name == name)
            .expect("check present")
            .detail
            .as_str()
    }

    #[cfg(unix)]
    fn fake_service_row(installed: bool, enabled: Option<bool>, running: bool) -> ServiceStatus {
        use hermes_installer::units::NATIVE_GATEWAY_SERVICE;
        ServiceStatus {
            name: NATIVE_GATEWAY_SERVICE.to_owned(),
            installed,
            enabled,
            running,
            pid: running.then_some(4242),
            detail: "LoadState=loaded ActiveState=active Linger=yes".to_owned(),
        }
    }

    #[cfg(unix)]
    #[test]
    fn doctor_service_reports_disabled_linger_and_stopped_service() {
        use hermes_installer::service_files::ServiceFilesStatus;
        use hermes_installer::units::NATIVE_GATEWAY_SERVICE;

        fn observe<'a>(
            files: &'a ServiceFilesStatus,
            rows: Result<&'a [ServiceStatus], String>,
        ) -> ServiceObservation<'a> {
            ServiceObservation {
                gateway_unit: NATIVE_GATEWAY_SERVICE,
                linger_applies: true,
                files,
                rows,
                uid: 1000,
            }
        }
        let files = ServiceFilesStatus::Installed(spec_for(Path::new("/opt/hermes")));

        // Installed, enabled and running, but linger disabled: the
        // linger row fails with the exact remedial command.
        let running = [ServiceStatus {
            detail: "LoadState=loaded ActiveState=active Linger=no".to_owned(),
            ..fake_service_row(true, Some(true), true)
        }];
        let checks = service_check_rows(&observe(&files, Ok(&running)));
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Pass
        );
        assert_eq!(
            doctor_verdict(&checks, "systemd_linger"),
            crate::DoctorVerdict::Fail
        );
        assert!(
            doctor_detail(&checks, "systemd_linger").contains("loginctl enable-linger 1000"),
            "{}",
            doctor_detail(&checks, "systemd_linger")
        );

        // Enabled but stopped: names the component, points at start.
        let stopped = [fake_service_row(true, Some(true), false)];
        let checks = service_check_rows(&observe(&files, Ok(&stopped)));
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Fail
        );
        let detail = doctor_detail(&checks, "autostart");
        assert!(
            detail.contains(NATIVE_GATEWAY_SERVICE) && detail.contains("gateway start"),
            "{detail}"
        );
        assert_eq!(
            doctor_verdict(&checks, "systemd_linger"),
            crate::DoctorVerdict::Pass
        );

        // Fresh uninstalled system: one SKIP row, no linger row.
        let absent = ServiceFilesStatus::Absent;
        let checks = service_check_rows(&ServiceObservation {
            gateway_unit: NATIVE_GATEWAY_SERVICE,
            linger_applies: true,
            files: &absent,
            rows: Ok(&[]),
            uid: 1000,
        });
        assert_eq!(checks.len(), 1);
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Skip
        );

        // Unknown backend error: autostart FAILs with the deep
        // inspection action, linger is explicit unknown.
        let checks = service_check_rows(&observe(
            &files,
            Err("systemctl --user show failed: bus unavailable".to_owned()),
        ));
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Fail
        );
        assert!(
            doctor_detail(&checks, "autostart").contains("gateway service-status --deep"),
            "{}",
            doctor_detail(&checks, "autostart")
        );
        assert_eq!(
            doctor_verdict(&checks, "systemd_linger"),
            crate::DoctorVerdict::Skip
        );

        // Windows observation: unknown registration skips, a
        // missing launcher fails, a clean registration passes.
        let status = hermes_installer::service_windows::WindowsStatus {
            lines: vec!["✗ Windows service registration unavailable".to_owned()],
            registration_known: false,
        };
        let checks = windows_service_checks(&status);
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Skip
        );
        let status = hermes_installer::service_windows::WindowsStatus {
            lines: vec![
                "✓ Scheduled Task registered: Hermes_Gateway".to_owned(),
                "✗ Auto-start at sign-in cannot start the gateway: launcher missing".to_owned(),
            ],
            registration_known: true,
        };
        let checks = windows_service_checks(&status);
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Fail
        );
        let status = hermes_installer::service_windows::WindowsStatus {
            lines: vec![
                "✓ Scheduled Task registered: Hermes_Gateway".to_owned(),
                "✓ Gateway process running (PID: 4242)".to_owned(),
            ],
            registration_known: true,
        };
        let checks = windows_service_checks(&status);
        assert_eq!(
            doctor_verdict(&checks, "autostart"),
            crate::DoctorVerdict::Pass
        );
    }
}
