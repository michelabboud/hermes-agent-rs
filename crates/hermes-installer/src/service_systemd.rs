//! systemd user-unit backend for the native `hermes-rs-*` services:
//! the gateway service, the dashboard socket that hands it the
//! dashboard listener, and the tui-gateway service.
//!
//! Every external command goes through the injected [`Manager`], so the
//! whole lifecycle is testable without a user bus. The rules, after
//! upstream `gateway.py` `systemd_install`, `systemd_uninstall`,
//! `systemd_status`, `get_systemd_linger_status` and
//! `_ensure_linger_enabled`:
//!
//! - State comes only from `systemctl --user --no-pager show UNIT` with
//!   an explicit property list. Each line must be `KEY=VALUE`; the known
//!   keys are parsed and nothing else (no human-readable prose) is read.
//!   A `show` that fails or exits non-zero means the user manager is
//!   unreachable ([`SYSTEMD_BUS_UNAVAILABLE`]): `show` of an unknown
//!   unit still exits 0 with `LoadState=not-found`.
//! - A unit is ours only when its `FragmentPath` is the file in the
//!   managed directory. A masked unit, or a loaded unit read from
//!   anywhere else, refuses every mutation; status reports it.
//!   No unit file plus `LoadState=not-found` is "not installed".
//! - Install turns lingering on first (no sudo; a denial names the exact
//!   remedy), publishes the owned files under the [`ServiceFiles`] lock,
//!   reloads, checks the reloaded fragments, then enables all three.
//! - The socket starts before both services. Stop is one transaction so
//!   the socket cannot re-activate a gateway that is exiting. Restart
//!   restarts both services and leaves the socket's listener open.
//! - Uninstall stops, disables, verifies inactive, removes the owned
//!   files, then reloads. Lingering is left on: other user units may
//!   rely on it.
//!
//! Errors from the manager are carried as [`InstallerError::Io`]
//! (matching `service_manager`); refusals as
//! [`InstallerError::InvalidPlan`].

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;
use std::time::Duration;

use crate::error::{InstallerError, InstallerResult};
use crate::service_files::{
    INTERRUPTED_INSTALL, ServiceFiles, ServiceFilesStatus, service_files_status,
};
use crate::service_manager::{Manager, ServiceAction, ServiceStatus};
use crate::units::{
    NATIVE_DASHBOARD_SOCKET, NATIVE_GATEWAY_SERVICE, NATIVE_TUI_GATEWAY_SERVICE, NativeServices,
    ServicePlatform,
};

/// Reported whenever the systemd user manager cannot be queried.
pub const SYSTEMD_BUS_UNAVAILABLE: &str =
    "systemd user manager unavailable; run gateway run in the foreground";
/// Timeout for read-only queries (`show`, `loginctl show-user`).
pub const SYSTEMD_QUERY_TIMEOUT: Duration = Duration::from_secs(10);
/// Timeout for actions. Above the units' 90 s `TimeoutStopSec=`, so a
/// graceful gateway stop finishes before the command is abandoned.
pub const SYSTEMD_ACTION_TIMEOUT: Duration = Duration::from_secs(100);

const SYSTEMCTL: &str = "systemctl";
const LOGINCTL: &str = "loginctl";
const SHOW_PROPERTIES: &str =
    "--property=LoadState,UnitFileState,ActiveState,SubState,MainPID,FragmentPath";
/// The keys [`SHOW_PROPERTIES`] asks for; any other key is ignored.
const SHOW_KEYS: [&str; 6] = [
    "LoadState",
    "UnitFileState",
    "ActiveState",
    "SubState",
    "MainPID",
    "FragmentPath",
];
const PLATFORM: ServicePlatform = ServicePlatform::Systemd;
const NOT_INSTALLED: &str = "the hermes-rs gateway services are not installed; run gateway install";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Socket,
    Service,
}

/// The managed units in start order: the socket first, so the gateway
/// inherits its listener. Status is reported in this order too.
const UNITS: [(&str, Kind); 3] = [
    (NATIVE_DASHBOARD_SOCKET, Kind::Socket),
    (NATIVE_GATEWAY_SERVICE, Kind::Service),
    (NATIVE_TUI_GATEWAY_SERVICE, Kind::Service),
];
const SERVICES: [&str; 2] = [NATIVE_GATEWAY_SERVICE, NATIVE_TUI_GATEWAY_SERVICE];
const ALL_UNITS: [&str; 3] = [
    NATIVE_DASHBOARD_SOCKET,
    NATIVE_GATEWAY_SERVICE,
    NATIVE_TUI_GATEWAY_SERVICE,
];

/// The refusal when lingering cannot be turned on for `uid`.
pub fn linger_denied_message(uid: u32) -> String {
    format!("Linger is disabled. Run loginctl enable-linger {uid} and retry gateway install.")
}

/// One unit as `systemctl show` reported it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct UnitState {
    name: &'static str,
    kind: Kind,
    load: String,
    file_state: String,
    active: String,
    sub: String,
    /// `MainPID`; services only, `0` when no process runs.
    main_pid: Option<u32>,
    fragment: String,
}

impl UnitState {
    /// Settled and not running: safe to remove its definition.
    fn is_stopped(&self) -> bool {
        matches!(self.active.as_str(), "inactive" | "failed")
    }

    /// The socket listens; a service has a live main process.
    fn is_running(&self) -> bool {
        self.active == "active"
            && match self.kind {
                Kind::Socket => true,
                Kind::Service => self.main_pid.is_some_and(|pid| pid > 0),
            }
    }
}

/// Who a unit known to the manager belongs to.
#[derive(Debug, PartialEq, Eq)]
enum Ownership {
    /// Not loaded and read from nowhere else.
    NotLoaded,
    /// Read from the managed directory.
    Ours,
    Masked,
    /// Read from this path (or from no file at all).
    Foreign(String),
}

fn ownership(dir: &Path, state: &UnitState) -> Ownership {
    if state.load == "masked" || state.file_state.starts_with("masked") {
        return Ownership::Masked;
    }
    let expected = dir.join(state.name);
    let from_expected = Path::new(&state.fragment) == expected;
    if state.load == "not-found" {
        return if state.fragment.is_empty() || from_expected {
            Ownership::NotLoaded
        } else {
            Ownership::Foreign(state.fragment.clone())
        };
    }
    if from_expected {
        Ownership::Ours
    } else if state.fragment.is_empty() {
        Ownership::Foreign("no unit file (a generated or transient unit)".into())
    } else {
        Ownership::Foreign(state.fragment.clone())
    }
}

/// Lingering as `loginctl` reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Linger {
    Yes,
    No,
    Unknown,
}

impl Linger {
    fn as_str(self) -> &'static str {
        match self {
            Linger::Yes => "yes",
            Linger::No => "no",
            Linger::Unknown => "unknown",
        }
    }
}

fn manager_failure(message: String) -> InstallerError {
    InstallerError::Io(io::Error::other(message))
}

/// Run `action` on the native units in the user unit directory `dir`
/// (absolute and canonical; created on install) for login `uid`, then
/// report the socket, gateway and tui-gateway units in that order. A
/// failed action returns its error; nothing is reported for it.
pub fn systemd(
    manager: &dyn Manager,
    dir: &Path,
    uid: u32,
    spec: &NativeServices,
    action: ServiceAction,
) -> InstallerResult<Vec<ServiceStatus>> {
    spec.validate()?;
    if !dir.is_absolute() {
        return Err(InstallerError::InvalidPlan(format!(
            "systemd user unit directory {} must be absolute",
            dir.display()
        )));
    }
    // Reaching the manager comes before anything else, so an absent bus
    // is reported without a side effect.
    let states = query_units(manager)?;
    match action {
        ServiceAction::Status => {}
        ServiceAction::Install { force, start_now } => {
            install(manager, dir, uid, spec, force, start_now, &states)?;
        }
        ServiceAction::Start => {
            let _guard = lock_controlled(manager, dir, spec, &states)?;
            start_group(manager, &ALL_UNITS)?;
        }
        ServiceAction::Stop => {
            let _guard = lock_controlled(manager, dir, spec, &states)?;
            systemctl(manager, "stop", &ALL_UNITS)?;
        }
        ServiceAction::Restart => {
            let _guard = lock_controlled(manager, dir, spec, &states)?;
            // A no-op when the socket already listens: its listener stays
            // open while both processes are replaced.
            systemctl(manager, "start", &[NATIVE_DASHBOARD_SOCKET])?;
            systemctl(manager, "restart", &SERVICES)?;
        }
        ServiceAction::Uninstall => uninstall(manager, dir, spec, &states)?,
    }
    report(manager, dir, uid)
}

fn install(
    manager: &dyn Manager,
    dir: &Path,
    uid: u32,
    spec: &NativeServices,
    force: bool,
    start_now: bool,
    states: &[UnitState; 3],
) -> InstallerResult<()> {
    require_mutable(dir, states)?;
    ensure_linger(manager, uid)?;

    fs::create_dir_all(dir)?;
    let guard = ServiceFiles::lock(dir, PLATFORM)?;
    let previous = match guard.status()? {
        ServiceFilesStatus::Installed(old) => Some(old),
        ServiceFilesStatus::Incomplete { spec: old, .. } => Some(old),
        // An interrupted publication is resumed (or refused) by
        // ServiceFiles::install itself.
        ServiceFilesStatus::Absent | ServiceFilesStatus::Interrupted { .. } => None,
    };
    // Re-read under the lock: another installer may have finished in
    // between.
    let states = query_units(manager)?;
    require_mutable(dir, &states)?;
    let changed = previous.as_ref() != Some(spec);
    let services_were_running = states
        .iter()
        .any(|state| state.kind == Kind::Service && !state.is_stopped());

    // A changed socket cannot be swapped under a running group: stop the
    // old group before the reload, and bring it back if publication fails.
    let socket_changed = force
        && previous
            .as_ref()
            .is_some_and(|old| old.dashboard != spec.dashboard);
    let mut stopped: Vec<&str> = Vec::new();
    if socket_changed {
        let loaded = ours_loaded(dir, &states);
        if !loaded.is_empty() {
            systemctl(manager, "stop", &loaded)?;
            stopped = states
                .iter()
                .filter(|state| loaded.contains(&state.name) && !state.is_stopped())
                .map(|state| state.name)
                .collect();
        }
    }
    if let Err(error) = guard.install(spec, force) {
        if !stopped.is_empty()
            && let Err(restore) = start_group(manager, &stopped)
        {
            return Err(manager_failure(format!(
                "{error}; restarting the previously running services also failed: {restore}"
            )));
        }
        return Err(error);
    }

    systemctl(manager, "daemon-reload", &[])?;
    let reloaded = query_units(manager)?;
    require_loaded_ours(dir, &reloaded)?;
    systemctl(manager, "enable", &ALL_UNITS)?;

    if start_now {
        systemctl(manager, "start", &[NATIVE_DASHBOARD_SOCKET])?;
        // Running processes keep their old definition until restarted.
        let verb = if changed && services_were_running && stopped.is_empty() {
            "restart"
        } else {
            "start"
        };
        systemctl(manager, verb, &SERVICES)?;
    } else if !stopped.is_empty() {
        // What was running before the socket change runs again.
        start_group(manager, &stopped)?;
    }
    Ok(())
}

fn uninstall(
    manager: &dyn Manager,
    dir: &Path,
    spec: &NativeServices,
    states: &[UnitState; 3],
) -> InstallerResult<()> {
    require_mutable(dir, states)?;
    if service_files_status(dir, PLATFORM)? == ServiceFilesStatus::Absent {
        // No owned file. Units still loaded from the managed directory
        // (files deleted by hand) are stopped and dropped by a reload.
        let loaded = ours_loaded(dir, states);
        if !loaded.is_empty() {
            systemctl(manager, "stop", &loaded)?;
            systemctl(manager, "daemon-reload", &[])?;
        }
        return Ok(());
    }

    let (guard, missing) = lock_owned(dir, spec, true)?;
    let states = query_units(manager)?;
    require_mutable(dir, &states)?;
    let loaded = ours_loaded(dir, &states);
    if !loaded.is_empty() {
        systemctl(manager, "stop", &loaded)?;
    }
    let present: Vec<&str> = ALL_UNITS
        .into_iter()
        .filter(|name| !missing.iter().any(|gone| gone == name))
        .collect();
    if !present.is_empty() {
        systemctl(manager, "disable", &present)?;
    }
    let after = query_units(manager)?;
    if let Some(state) = after.iter().find(|state| !state.is_stopped()) {
        return Err(manager_failure(format!(
            "{} is still {} after stop; its unit files were kept. Stop it with \
             systemctl --user stop {} and retry gateway uninstall",
            state.name, state.active, state.name
        )));
    }
    guard.remove(spec)?;
    drop(guard);
    systemctl(manager, "daemon-reload", &[])
}

/// Lock the owned installation and check the manager agrees before a
/// start, stop or restart.
fn lock_controlled(
    manager: &dyn Manager,
    dir: &Path,
    spec: &NativeServices,
    states: &[UnitState; 3],
) -> InstallerResult<ServiceFiles> {
    require_mutable(dir, states)?;
    let (guard, missing) = lock_owned(dir, spec, false)?;
    if !missing.is_empty() {
        return Err(InstallerError::InvalidPlan(format!(
            "the hermes-rs gateway services are incomplete (missing {}); rerun install to repair",
            missing.join(", ")
        )));
    }
    let states = query_units(manager)?;
    require_mutable(dir, &states)?;
    require_loaded_ours(dir, &states)?;
    Ok(guard)
}

/// Lock the unit directory holding this home's installation. Returns
/// the lock and the owned unit files that are missing. `exact_exec`
/// also requires the same binary (removal needs it).
fn lock_owned(
    dir: &Path,
    spec: &NativeServices,
    exact_exec: bool,
) -> InstallerResult<(ServiceFiles, Vec<String>)> {
    // Read-only first: a missing directory is "not installed", not a
    // lock error.
    if service_files_status(dir, PLATFORM)? == ServiceFilesStatus::Absent {
        return Err(InstallerError::InvalidPlan(NOT_INSTALLED.into()));
    }
    let guard = ServiceFiles::lock(dir, PLATFORM)?;
    let (installed, missing) = match guard.status()? {
        ServiceFilesStatus::Absent => {
            return Err(InstallerError::InvalidPlan(NOT_INSTALLED.into()));
        }
        ServiceFilesStatus::Installed(installed) => (installed, Vec::new()),
        ServiceFilesStatus::Incomplete { spec, missing } => (spec, missing),
        ServiceFilesStatus::Interrupted { .. } => {
            return Err(InstallerError::InvalidPlan(INTERRUPTED_INSTALL.into()));
        }
    };
    if !same_path(&installed.home, &spec.home) {
        return Err(InstallerError::InvalidPlan(format!(
            "the installed gateway services belong to home {}, not {}; refusing to control \
             another installation",
            installed.home.display(),
            spec.home.display()
        )));
    }
    if exact_exec && !same_path(&installed.exec, &spec.exec) {
        return Err(InstallerError::InvalidPlan(format!(
            "the installed gateway services run exec {}, not {}; refusing to remove another \
             installation",
            installed.exec.display(),
            spec.exec.display()
        )));
    }
    Ok((guard, missing))
}

/// Equal as written, or equal once both resolve.
fn same_path(a: &Path, b: &Path) -> bool {
    a == b
        || matches!(
            (fs::canonicalize(a), fs::canonicalize(b)),
            (Ok(x), Ok(y)) if x == y
        )
}

/// Refuse when any unit is masked or read from outside `dir`.
fn require_mutable(dir: &Path, states: &[UnitState; 3]) -> InstallerResult<()> {
    for state in states {
        match ownership(dir, state) {
            Ownership::NotLoaded | Ownership::Ours => {}
            Ownership::Masked => {
                return Err(InstallerError::InvalidPlan(format!(
                    "{name} is masked; refusing to change it. Unmask it with \
                     systemctl --user unmask {name} first",
                    name = state.name
                )));
            }
            Ownership::Foreign(from) => {
                return Err(InstallerError::InvalidPlan(format!(
                    "{} is loaded from {from}, not {}; it belongs to another installation \
                     and is left alone",
                    state.name,
                    dir.join(state.name).display()
                )));
            }
        }
    }
    Ok(())
}

/// Every unit must be loaded from its managed file.
fn require_loaded_ours(dir: &Path, states: &[UnitState; 3]) -> InstallerResult<()> {
    require_mutable(dir, states)?;
    for state in states {
        if ownership(dir, state) != Ownership::Ours {
            return Err(InstallerError::InvalidPlan(format!(
                "{} is not loaded by the systemd user manager; run gateway install",
                state.name
            )));
        }
        if state.load != "loaded" {
            return Err(InstallerError::InvalidPlan(format!(
                "{} failed to load (LoadState={}); rerun gateway install to repair it",
                state.name, state.load
            )));
        }
    }
    Ok(())
}

/// The units the manager has loaded from `dir`, in start order.
fn ours_loaded(dir: &Path, states: &[UnitState; 3]) -> Vec<&'static str> {
    states
        .iter()
        .filter(|state| ownership(dir, state) == Ownership::Ours)
        .map(|state| state.name)
        .collect()
}

/// Start `units`, the socket first when it is among them.
fn start_group(manager: &dyn Manager, units: &[&str]) -> InstallerResult<()> {
    if units.contains(&NATIVE_DASHBOARD_SOCKET) {
        systemctl(manager, "start", &[NATIVE_DASHBOARD_SOCKET])?;
    }
    let services: Vec<&str> = units
        .iter()
        .copied()
        .filter(|name| *name != NATIVE_DASHBOARD_SOCKET)
        .collect();
    if services.is_empty() {
        return Ok(());
    }
    systemctl(manager, "start", &services)
}

/// `systemctl --user VERB UNITS…` as one transaction.
fn systemctl(manager: &dyn Manager, verb: &str, units: &[&str]) -> InstallerResult<()> {
    let mut args = vec!["--user", verb];
    args.extend_from_slice(units);
    let output = manager.run(SYSTEMCTL, &args, SYSTEMD_ACTION_TIMEOUT)?;
    if output.code != 0 {
        return Err(manager_failure(format!(
            "systemctl --user {} exited with status {}",
            args[1..].join(" "),
            output.code
        )));
    }
    Ok(())
}

fn query_units(manager: &dyn Manager) -> InstallerResult<[UnitState; 3]> {
    let [socket, gateway, tui] = UNITS;
    Ok([
        show(manager, socket.0, socket.1)?,
        show(manager, gateway.0, gateway.1)?,
        show(manager, tui.0, tui.1)?,
    ])
}

fn show(manager: &dyn Manager, name: &'static str, kind: Kind) -> InstallerResult<UnitState> {
    let args = ["--user", "--no-pager", "show", name, SHOW_PROPERTIES];
    let output = manager
        .run(SYSTEMCTL, &args, SYSTEMD_QUERY_TIMEOUT)
        .map_err(|error| manager_failure(format!("{SYSTEMD_BUS_UNAVAILABLE} ({error})")))?;
    if output.code != 0 {
        return Err(manager_failure(format!(
            "{SYSTEMD_BUS_UNAVAILABLE} (systemctl --user show exited with status {})",
            output.code
        )));
    }
    parse_show(name, kind, &output.stdout).map_err(|reason| {
        manager_failure(format!(
            "systemctl --user show {name} returned an unreadable response: {reason}"
        ))
    })
}

/// Parse `KEY=VALUE` lines. Every non-empty line must have that shape;
/// unknown keys are ignored, a repeated known key is refused.
fn parse_show(name: &'static str, kind: Kind, stdout: &str) -> Result<UnitState, String> {
    let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
    for line in stdout.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return Err("a line is not KEY=VALUE".into());
        };
        if !SHOW_KEYS.contains(&key) {
            continue;
        }
        if fields.insert(key, value).is_some() {
            return Err(format!("{key} appears twice"));
        }
    }
    let required = |key: &str| {
        fields
            .get(key)
            .copied()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("{key} is missing"))
    };
    let optional = |key: &str| fields.get(key).copied().unwrap_or_default().to_owned();
    let main_pid = match kind {
        // Socket units have no MainPID property.
        Kind::Socket => None,
        Kind::Service => {
            let raw = required("MainPID")?;
            Some(
                raw.parse::<u32>()
                    .map_err(|_| format!("MainPID {raw:?} is not a process id"))?,
            )
        }
    };
    Ok(UnitState {
        name,
        kind,
        load: required("LoadState")?.to_owned(),
        file_state: optional("UnitFileState"),
        active: required("ActiveState")?.to_owned(),
        sub: required("SubState")?.to_owned(),
        main_pid,
        fragment: optional("FragmentPath"),
    })
}

/// `loginctl show-user UID --property=Linger --value`. A failed query or
/// an unrecognized answer is reported as unknown, never as yes.
fn query_linger(manager: &dyn Manager, uid: u32) -> Linger {
    let uid = uid.to_string();
    let args = ["show-user", uid.as_str(), "--property=Linger", "--value"];
    match manager.run(LOGINCTL, &args, SYSTEMD_QUERY_TIMEOUT) {
        Ok(output) if output.code == 0 => match output.stdout.trim() {
            "yes" | "true" | "1" => Linger::Yes,
            "no" | "false" | "0" => Linger::No,
            _ => Linger::Unknown,
        },
        _ => Linger::Unknown,
    }
}

/// Make sure the user manager outlives the login session: turn
/// lingering on when it is not confirmed on, then confirm it.
fn ensure_linger(manager: &dyn Manager, uid: u32) -> InstallerResult<()> {
    if query_linger(manager, uid) == Linger::Yes {
        return Ok(());
    }
    let uid_text = uid.to_string();
    let output = manager.run(
        LOGINCTL,
        &["enable-linger", uid_text.as_str()],
        SYSTEMD_ACTION_TIMEOUT,
    )?;
    if output.code != 0 || query_linger(manager, uid) != Linger::Yes {
        return Err(InstallerError::InvalidPlan(linger_denied_message(uid)));
    }
    Ok(())
}

fn report(manager: &dyn Manager, dir: &Path, uid: u32) -> InstallerResult<Vec<ServiceStatus>> {
    let linger = query_linger(manager, uid);
    let states = query_units(manager)?;
    let files = service_files_status(dir, PLATFORM)?;
    Ok(states
        .iter()
        .map(|state| unit_status(dir, state, &files, linger))
        .collect())
}

fn unit_status(
    dir: &Path,
    state: &UnitState,
    files: &ServiceFilesStatus,
    linger: Linger,
) -> ServiceStatus {
    let present = match files {
        ServiceFilesStatus::Absent => false,
        ServiceFilesStatus::Installed(_) => true,
        ServiceFilesStatus::Incomplete { missing, .. } => {
            !missing.iter().any(|name| name == state.name)
        }
        // Every present file was verified against the receipt.
        ServiceFilesStatus::Interrupted { .. } => {
            fs::symlink_metadata(dir.join(state.name)).is_ok_and(|meta| meta.file_type().is_file())
        }
    };
    let owner = ownership(dir, state);
    let enabled = match (&owner, state.file_state.as_str()) {
        (Ownership::Foreign(_), _) => None,
        (_, "enabled" | "enabled-runtime") => Some(true),
        (_, "disabled" | "masked" | "masked-runtime") => Some(false),
        _ => None,
    };
    let mut detail = format!(
        "LoadState={} UnitFileState={} ActiveState={} SubState={}",
        state.load,
        if state.file_state.is_empty() {
            "-"
        } else {
            &state.file_state
        },
        state.active,
        state.sub
    );
    if state.name == NATIVE_GATEWAY_SERVICE {
        detail.push_str(&format!(" Linger={}", linger.as_str()));
    }
    match &owner {
        Ownership::Foreign(from) => detail.push_str(&format!(" (foreign unit from {from})")),
        Ownership::Masked => detail.push_str(" (masked)"),
        Ownership::NotLoaded if present => {
            detail.push_str(" (not loaded; rerun gateway install)");
        }
        Ownership::NotLoaded | Ownership::Ours => {}
    }
    match files {
        ServiceFilesStatus::Interrupted { .. } => {
            detail.push_str(&format!(" ({INTERRUPTED_INSTALL})"));
        }
        ServiceFilesStatus::Incomplete { .. } if !present => {
            detail.push_str(" (unit file missing; rerun gateway install to repair)");
        }
        _ => {}
    }
    ServiceStatus {
        name: state.name.to_owned(),
        installed: present,
        enabled,
        running: state.is_running(),
        pid: state.main_pid.filter(|pid| *pid > 0),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::InstallerError;
    use crate::service_files::SERVICE_FILES_RECEIPT;
    use crate::service_manager::ManagerOutput;
    use crate::units::{
        NATIVE_DASHBOARD_SOCKET, NATIVE_GATEWAY_SERVICE, NATIVE_TUI_GATEWAY_SERVICE,
    };
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;

    const UID: u32 = 4242;
    const NAMES: [&str; 3] = [
        NATIVE_DASHBOARD_SOCKET,
        NATIVE_GATEWAY_SERVICE,
        NATIVE_TUI_GATEWAY_SERVICE,
    ];
    const SHOW_LINGER: &str = "loginctl show-user 4242 --property=Linger --value";
    const ENABLE_LINGER: &str = "loginctl enable-linger 4242";
    const RELOAD: &str = "systemctl --user daemon-reload";
    const ENABLE_ALL: &str = "systemctl --user enable hermes-rs-dashboard.socket \
                              hermes-rs-gateway.service hermes-rs-tui-gateway.service";
    const DISABLE_ALL: &str = "systemctl --user disable hermes-rs-dashboard.socket \
                               hermes-rs-gateway.service hermes-rs-tui-gateway.service";
    const STOP_ALL: &str = "systemctl --user stop hermes-rs-dashboard.socket \
                            hermes-rs-gateway.service hermes-rs-tui-gateway.service";
    const START_SOCKET: &str = "systemctl --user start hermes-rs-dashboard.socket";
    const START_SERVICES: &str =
        "systemctl --user start hermes-rs-gateway.service hermes-rs-tui-gateway.service";
    const RESTART_SERVICES: &str =
        "systemctl --user restart hermes-rs-gateway.service hermes-rs-tui-gateway.service";
    const FOREIGN_FRAGMENT: &str = "/etc/systemd/user/hermes-rs-gateway.service";

    /// One unit as the fake user manager holds it.
    #[derive(Clone, Debug)]
    struct FakeUnit {
        load: String,
        file_state: String,
        active: String,
        sub: String,
        pid: u32,
        fragment: String,
        /// Not touched by daemon-reload (a foreign or masked unit).
        pinned: bool,
        /// Ignores stop (a unit that refuses to go inactive).
        sticky: bool,
    }

    impl FakeUnit {
        fn absent() -> Self {
            Self {
                load: "not-found".into(),
                file_state: String::new(),
                active: "inactive".into(),
                sub: "dead".into(),
                pid: 0,
                fragment: String::new(),
                pinned: false,
                sticky: false,
            }
        }
    }

    #[derive(Debug)]
    struct World {
        bus: bool,
        garbled: bool,
        linger: &'static str,
        linger_grantable: bool,
        units: BTreeMap<String, FakeUnit>,
        calls: Vec<(String, Duration)>,
        /// For each disable: did every unit file and the receipt exist?
        files_at_disable: Vec<bool>,
        /// For each daemon-reload: did any managed unit file exist?
        files_at_reload: Vec<bool>,
        next_pid: u32,
    }

    /// A scripted systemd/loginctl: records every argv with its
    /// timeout and keeps just enough state to answer `show`.
    struct FakeSystemd {
        dir: PathBuf,
        world: RefCell<World>,
    }

    impl FakeSystemd {
        fn new(dir: &Path, linger: &'static str) -> Self {
            Self {
                dir: dir.to_path_buf(),
                world: RefCell::new(World {
                    bus: true,
                    garbled: false,
                    linger,
                    linger_grantable: true,
                    units: NAMES
                        .iter()
                        .map(|name| ((*name).to_owned(), FakeUnit::absent()))
                        .collect(),
                    calls: Vec::new(),
                    files_at_disable: Vec::new(),
                    files_at_reload: Vec::new(),
                    next_pid: 1000,
                }),
            }
        }

        fn calls(&self) -> Vec<String> {
            self.world
                .borrow()
                .calls
                .iter()
                .map(|(line, _)| line.clone())
                .collect()
        }

        fn clear_calls(&self) {
            self.world.borrow_mut().calls.clear();
        }

        fn unit(&self, name: &str, edit: impl FnOnce(&mut FakeUnit)) {
            edit(self.world.borrow_mut().units.get_mut(name).expect("unit"));
        }

        fn files_present(&self) -> bool {
            NAMES.iter().any(|name| self.dir.join(name).is_file())
        }

        fn all_files_present(&self) -> bool {
            NAMES.iter().all(|name| self.dir.join(name).is_file())
                && self.dir.join(SERVICE_FILES_RECEIPT).is_file()
        }
    }

    fn ok(stdout: String) -> InstallerResult<ManagerOutput> {
        Ok(ManagerOutput { code: 0, stdout })
    }

    fn exit(code: i32) -> InstallerResult<ManagerOutput> {
        Ok(ManagerOutput {
            code,
            stdout: String::new(),
        })
    }

    fn render_show(name: &str, unit: &FakeUnit) -> String {
        let mut out = format!(
            "LoadState={}\nUnitFileState={}\nActiveState={}\nSubState={}\n",
            unit.load, unit.file_state, unit.active, unit.sub
        );
        if name.ends_with(".service") {
            out.push_str(&format!("MainPID={}\n", unit.pid));
        }
        out.push_str(&format!("FragmentPath={}\n", unit.fragment));
        out
    }

    impl Manager for FakeSystemd {
        fn run(
            &self,
            program: &str,
            args: &[&str],
            timeout: Duration,
        ) -> InstallerResult<ManagerOutput> {
            let line = std::iter::once(program)
                .chain(args.iter().copied())
                .collect::<Vec<_>>()
                .join(" ");
            let mut world = self.world.borrow_mut();
            world.calls.push((line.clone(), timeout));
            let uid = UID.to_string();
            match (program, args) {
                ("loginctl", ["show-user", who, "--property=Linger", "--value"]) if *who == uid => {
                    ok(format!("{}\n", world.linger))
                }
                ("loginctl", ["enable-linger", who]) if *who == uid => {
                    if world.linger_grantable {
                        world.linger = "yes";
                        exit(0)
                    } else {
                        exit(1)
                    }
                }
                ("systemctl", _) if !world.bus => exit(1),
                ("systemctl", ["--user", "--no-pager", "show", name, props])
                    if *props == SHOW_PROPERTIES =>
                {
                    if world.garbled {
                        return ok("Hermes gateway is running fine\n".into());
                    }
                    let unit = world.units.get(*name).expect("known unit");
                    ok(render_show(name, unit))
                }
                ("systemctl", ["--user", "daemon-reload"]) => {
                    let present = self.files_present();
                    world.files_at_reload.push(present);
                    for name in NAMES {
                        let path = self.dir.join(name);
                        let unit = world.units.get_mut(name).expect("unit");
                        if unit.pinned {
                            continue;
                        }
                        if path.is_file() {
                            unit.load = "loaded".into();
                            unit.fragment = path.to_str().expect("utf8").to_owned();
                        } else {
                            unit.load = "not-found".into();
                            unit.fragment.clear();
                            unit.file_state.clear();
                        }
                    }
                    exit(0)
                }
                ("systemctl", ["--user", verb, names @ ..]) if !names.is_empty() => {
                    if *verb == "disable" {
                        let all = self.all_files_present();
                        world.files_at_disable.push(all);
                    }
                    for name in names {
                        let file = self.dir.join(name).is_file();
                        let next_pid = world.next_pid;
                        let unit = world.units.get_mut(*name).expect("known unit");
                        let loaded = unit.load == "loaded";
                        let service = name.ends_with(".service");
                        match *verb {
                            "enable" if file && loaded => unit.file_state = "enabled".into(),
                            "disable" if file => unit.file_state = "disabled".into(),
                            "start" if loaded => {
                                if unit.active != "active" {
                                    unit.active = "active".into();
                                    unit.sub = if service { "running" } else { "listening" }.into();
                                    if service {
                                        unit.pid = next_pid;
                                        world.next_pid += 1;
                                    }
                                }
                            }
                            "restart" if loaded && service => {
                                unit.active = "active".into();
                                unit.sub = "running".into();
                                unit.pid = next_pid;
                                world.next_pid += 1;
                            }
                            "stop" if loaded => {
                                if !unit.sticky {
                                    unit.active = "inactive".into();
                                    unit.sub = "dead".into();
                                    unit.pid = 0;
                                }
                            }
                            _ => return exit(5),
                        }
                    }
                    exit(0)
                }
                _ => panic!("unexpected command: {line}"),
            }
        }
    }

    struct Fixture {
        _root: tempfile::TempDir,
        units: PathBuf,
        home: PathBuf,
    }

    fn fixture() -> Fixture {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical tempdir");
        let units = base.join("systemd-user");
        let home = base.join("home");
        fs::create_dir(&units).expect("mkdir units");
        fs::create_dir(&home).expect("mkdir home");
        Fixture {
            _root: root,
            units,
            home,
        }
    }

    fn spec(home: &Path, dashboard_port: u16) -> NativeServices {
        NativeServices {
            exec: PathBuf::from("/opt/hermes/bin/hermes"),
            home: home.to_path_buf(),
            gateway: "127.0.0.1:18801".parse().expect("addr"),
            dashboard: format!("127.0.0.1:{dashboard_port}").parse().expect("addr"),
            tui: "[::1]:18803".parse().expect("addr"),
        }
    }

    const INSTALL_START: ServiceAction = ServiceAction::Install {
        force: false,
        start_now: true,
    };

    fn index(calls: &[String], wanted: &str) -> usize {
        calls
            .iter()
            .position(|call| call == wanted)
            .unwrap_or_else(|| panic!("{wanted:?} was never run; calls: {calls:#?}"))
    }

    fn status<'a>(statuses: &'a [ServiceStatus], name: &str) -> &'a ServiceStatus {
        statuses
            .iter()
            .find(|status| status.name == name)
            .unwrap_or_else(|| panic!("no status for {name}: {statuses:#?}"))
    }

    fn err_text(result: InstallerResult<Vec<ServiceStatus>>) -> String {
        match result {
            Ok(statuses) => panic!("expected an error, got {statuses:#?}"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn systemd_install_enables_linger_before_autostart() {
        let fx = fixture();
        let spec_a = spec(&fx.home, 18802);
        let fake = FakeSystemd::new(&fx.units, "no");

        let statuses = systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START).expect("install");
        let calls = fake.calls();
        assert!(
            calls.iter().all(|call| !call.contains("sudo")),
            "{calls:#?}"
        );

        // Linger is turned on and confirmed before anything is published,
        // reloaded, enabled or started.
        let first_query = index(&calls, SHOW_LINGER);
        let enable_linger = index(&calls, ENABLE_LINGER);
        let recheck = calls
            .iter()
            .enumerate()
            .skip(enable_linger + 1)
            .find(|(_, call)| *call == SHOW_LINGER)
            .map(|(i, _)| i)
            .expect("linger rechecked after enable-linger");
        let reload = index(&calls, RELOAD);
        let enable = index(&calls, ENABLE_ALL);
        let start_socket = index(&calls, START_SOCKET);
        let start_services = index(&calls, START_SERVICES);
        assert!(first_query < enable_linger, "{calls:#?}");
        assert!(recheck < reload, "{calls:#?}");
        assert!(reload < enable, "{calls:#?}");
        assert!(enable < start_socket, "{calls:#?}");
        assert!(start_socket < start_services, "{calls:#?}");
        for name in NAMES {
            assert!(fx.units.join(name).is_file(), "{name} published");
        }

        // 10 s for queries, 100 s for actions.
        for (call, timeout) in &fake.world.borrow().calls {
            let query = call.contains(" show ") || call.starts_with("loginctl show-user");
            let expected = if query {
                SYSTEMD_QUERY_TIMEOUT
            } else {
                SYSTEMD_ACTION_TIMEOUT
            };
            assert_eq!(*timeout, expected, "{call}");
        }

        // Socket: active with no PID. Services: active with a positive
        // MainPID. Linger in the gateway detail, SubState in every one.
        let socket = status(&statuses, NATIVE_DASHBOARD_SOCKET);
        assert!(socket.installed && socket.running, "{socket:?}");
        assert_eq!(socket.pid, None);
        assert_eq!(socket.enabled, Some(true));
        assert!(socket.detail.contains("SubState=listening"), "{socket:?}");
        let gateway = status(&statuses, NATIVE_GATEWAY_SERVICE);
        assert!(gateway.installed && gateway.running, "{gateway:?}");
        assert!(gateway.pid.is_some_and(|pid| pid > 0), "{gateway:?}");
        assert!(gateway.detail.contains("Linger=yes"), "{gateway:?}");
        assert!(gateway.detail.contains("SubState=running"), "{gateway:?}");
        let tui = status(&statuses, NATIVE_TUI_GATEWAY_SERVICE);
        assert!(tui.running && tui.pid.is_some(), "{tui:?}");
        assert!(!tui.detail.contains("Linger="), "{tui:?}");

        // An identical reinstall leaves linger alone.
        fake.clear_calls();
        systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START).expect("reinstall");
        assert!(!fake.calls().iter().any(|call| call == ENABLE_LINGER));

        // Restart replaces both processes and leaves the socket open.
        let old_pid = gateway.pid;
        fake.clear_calls();
        let statuses =
            systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Restart).expect("restart");
        let calls = fake.calls();
        index(&calls, RESTART_SERVICES);
        assert!(
            !calls
                .iter()
                .any(|call| call.contains("restart") && call.contains(NATIVE_DASHBOARD_SOCKET)),
            "{calls:#?}"
        );
        assert!(
            !calls.iter().any(|call| call.contains(" stop ")),
            "{calls:#?}"
        );
        assert_ne!(status(&statuses, NATIVE_GATEWAY_SERVICE).pid, old_pid);
        assert!(status(&statuses, NATIVE_DASHBOARD_SOCKET).running);

        // Stop is one transaction naming all three units.
        fake.clear_calls();
        let statuses = systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Stop).expect("stop");
        let calls = fake.calls();
        index(&calls, STOP_ALL);
        assert_eq!(
            calls.iter().filter(|call| call.contains(" stop ")).count(),
            1,
            "{calls:#?}"
        );
        assert!(statuses.iter().all(|s| !s.running && s.pid.is_none()));

        // Start brings the socket up before both services.
        fake.clear_calls();
        systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Start).expect("start");
        let calls = fake.calls();
        assert!(index(&calls, START_SOCKET) < index(&calls, START_SERVICES));
    }

    #[test]
    fn systemd_missing_bus_and_denied_linger_are_actionable() {
        let fx = fixture();
        let spec_a = spec(&fx.home, 18802);

        // No user bus: every action says so and changes nothing.
        let fake = FakeSystemd::new(&fx.units, "no");
        fake.world.borrow_mut().bus = false;
        for action in [
            INSTALL_START,
            ServiceAction::Start,
            ServiceAction::Stop,
            ServiceAction::Restart,
            ServiceAction::Status,
            ServiceAction::Uninstall,
        ] {
            let msg = err_text(systemd(&fake, &fx.units, UID, &spec_a, action.clone()));
            assert!(msg.contains(SYSTEMD_BUS_UNAVAILABLE), "{action:?}: {msg}");
        }
        assert!(!fake.calls().iter().any(|call| call.starts_with("loginctl")));
        assert!(!fx.units.join(SERVICE_FILES_RECEIPT).exists());

        // Linger that cannot be enabled: the exact remedy, nothing published.
        let fake = FakeSystemd::new(&fx.units, "no");
        fake.world.borrow_mut().linger_grantable = false;
        match systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START) {
            Err(InstallerError::InvalidPlan(msg)) => assert_eq!(
                msg,
                "Linger is disabled. Run loginctl enable-linger 4242 and retry gateway install."
            ),
            other => panic!("expected the linger remedy, got {other:?}"),
        }
        assert!(!fake.files_present());
        assert!(!fx.units.join(SERVICE_FILES_RECEIPT).exists());
        let calls = fake.calls();
        assert!(
            !calls
                .iter()
                .any(|call| call == RELOAD || call.contains(" enable "))
        );

        // A manager answer that is not KEY=VALUE is refused.
        let fake = FakeSystemd::new(&fx.units, "yes");
        fake.world.borrow_mut().garbled = true;
        let msg = err_text(systemd(
            &fake,
            &fx.units,
            UID,
            &spec_a,
            ServiceAction::Status,
        ));
        assert!(msg.contains("unreadable"), "{msg}");

        // A foreign unit of the same name: install and start refuse before
        // touching anything; status reports it.
        let fake = FakeSystemd::new(&fx.units, "yes");
        fake.unit(NATIVE_GATEWAY_SERVICE, |unit| {
            unit.load = "loaded".into();
            unit.fragment = FOREIGN_FRAGMENT.into();
            unit.active = "active".into();
            unit.sub = "running".into();
            unit.pid = 77;
            unit.pinned = true;
        });
        let msg = err_text(systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START));
        assert!(msg.contains(FOREIGN_FRAGMENT), "{msg}");
        assert!(!fake.files_present());
        assert!(!fake.calls().iter().any(|call| call.starts_with("loginctl")));
        let msg = err_text(systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Stop));
        assert!(msg.contains(FOREIGN_FRAGMENT), "{msg}");
        assert!(!fake.calls().iter().any(|call| call.contains(" stop ")));
        let statuses = systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Status)
            .expect("status reports a foreign unit");
        let gateway = status(&statuses, NATIVE_GATEWAY_SERVICE);
        assert!(!gateway.installed, "{gateway:?}");
        assert!(gateway.detail.contains("foreign"), "{gateway:?}");

        // A masked unit refuses mutation.
        let fake = FakeSystemd::new(&fx.units, "yes");
        fake.unit(NATIVE_DASHBOARD_SOCKET, |unit| {
            unit.load = "masked".into();
            unit.file_state = "masked".into();
            unit.fragment = "/dev/null".into();
            unit.pinned = true;
        });
        let msg = err_text(systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START));
        assert!(msg.contains("masked"), "{msg}");
        assert!(!fake.files_present());

        // Controlling an uninstalled service names the install step.
        let fake = FakeSystemd::new(&fx.units, "yes");
        let msg = err_text(systemd(
            &fake,
            &fx.units,
            UID,
            &spec_a,
            ServiceAction::Start,
        ));
        assert!(msg.contains("gateway install"), "{msg}");
    }

    #[test]
    fn systemd_uninstall_disables_before_remove() {
        let fx = fixture();
        let spec_a = spec(&fx.home, 18802);
        let fake = FakeSystemd::new(&fx.units, "yes");
        systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START).expect("install");

        fake.clear_calls();
        let statuses =
            systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Uninstall).expect("uninstall");
        let calls = fake.calls();
        let stop = index(&calls, STOP_ALL);
        let disable = index(&calls, DISABLE_ALL);
        let reload = index(&calls, RELOAD);
        assert!(stop < disable && disable < reload, "{calls:#?}");
        // Inactive is verified between disable and the reload.
        assert!(
            calls[disable + 1..reload]
                .iter()
                .any(|call| call.contains(" show ")),
            "{calls:#?}"
        );
        {
            let world = fake.world.borrow();
            assert_eq!(world.files_at_disable, [true], "disable ran before removal");
            assert_eq!(
                world.files_at_reload.last(),
                Some(&false),
                "reload after removal"
            );
            assert_eq!(world.linger, "yes", "lingering is retained");
        }
        assert!(!calls.iter().any(|call| call.contains("disable-linger")));
        assert!(!fake.files_present());
        assert!(!fx.units.join(SERVICE_FILES_RECEIPT).exists());
        assert!(
            statuses.iter().all(|s| !s.installed && !s.running),
            "{statuses:#?}"
        );

        // Uninstalling again is a no-op.
        fake.clear_calls();
        systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Uninstall).expect("repeat");
        let calls = fake.calls();
        assert!(
            !calls
                .iter()
                .any(|call| call.contains(" stop ") || call.contains(" disable ")),
            "{calls:#?}"
        );

        // A unit that will not go inactive keeps its files.
        systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START).expect("reinstall");
        fake.unit(NATIVE_GATEWAY_SERVICE, |unit| unit.sticky = true);
        let msg = err_text(systemd(
            &fake,
            &fx.units,
            UID,
            &spec_a,
            ServiceAction::Uninstall,
        ));
        assert!(msg.contains("still"), "{msg}");
        assert!(fake.all_files_present());
    }

    #[test]
    fn systemd_force_socket_change_restores_group_when_publication_fails() {
        use std::os::unix::fs::PermissionsExt as _;
        let fx = fixture();
        let spec_a = spec(&fx.home, 18802);
        let spec_b = spec(&fx.home, 18812);
        let fake = FakeSystemd::new(&fx.units, "yes");
        systemd(&fake, &fx.units, UID, &spec_a, INSTALL_START).expect("install");
        let before = fs::read_to_string(fx.units.join(NATIVE_DASHBOARD_SOCKET)).expect("unit");

        // Make publication fail: the unit directory refuses new files.
        fs::set_permissions(&fx.units, fs::Permissions::from_mode(0o555)).expect("chmod");
        assert!(
            fs::write(fx.units.join("probe"), "x").is_err(),
            "precondition: the unit directory must be unwritable (not running as root)"
        );
        fake.clear_calls();
        let result = systemd(
            &fake,
            &fx.units,
            UID,
            &spec_b,
            ServiceAction::Install {
                force: true,
                start_now: true,
            },
        );
        fs::set_permissions(&fx.units, fs::Permissions::from_mode(0o755)).expect("chmod back");
        assert!(result.is_err(), "{result:?}");
        let calls = fake.calls();
        let stop = index(&calls, STOP_ALL);
        let restore_socket = index(&calls, START_SOCKET);
        let restore_services = index(&calls, START_SERVICES);
        assert!(
            stop < restore_socket && restore_socket < restore_services,
            "{calls:#?}"
        );
        assert!(!calls.iter().any(|call| call == RELOAD), "{calls:#?}");
        assert_eq!(
            fs::read_to_string(fx.units.join(NATIVE_DASHBOARD_SOCKET)).expect("unit"),
            before
        );
        let statuses =
            systemd(&fake, &fx.units, UID, &spec_a, ServiceAction::Status).expect("status");
        assert!(statuses.iter().all(|s| s.running), "{statuses:#?}");

        // With a writable directory the same forced change stops the old
        // group before the reload and brings it back on the new socket.
        fake.clear_calls();
        systemd(
            &fake,
            &fx.units,
            UID,
            &spec_b,
            ServiceAction::Install {
                force: true,
                start_now: false,
            },
        )
        .expect("forced reinstall");
        let calls = fake.calls();
        assert!(
            index(&calls, STOP_ALL) < index(&calls, RELOAD),
            "{calls:#?}"
        );
        assert!(
            index(&calls, RELOAD) < index(&calls, START_SOCKET),
            "{calls:#?}"
        );
        assert!(
            fs::read_to_string(fx.units.join(NATIVE_DASHBOARD_SOCKET))
                .expect("unit")
                .contains("127.0.0.1:18812")
        );
    }
}
