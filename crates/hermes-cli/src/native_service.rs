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
enum UnixPlatform {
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
}
