//! launchd LaunchAgent backend for the native `hermes-rs-*` jobs: the
//! gateway job (which binds the gateway and dashboard listeners itself)
//! and the tui-gateway job.
//!
//! Every external command goes through the injected [`Manager`], so the
//! whole lifecycle is testable without launchd. The rules, after
//! upstream `gateway_launchd.py` `_probe_launchd_domain_for_label`,
//! `launchd_install`, `launchd_uninstall` and `launchd_status`:
//!
//! - A job is found with `launchctl print gui/UID/LABEL`, then
//!   `user/UID/LABEL`, 5 s each. Exit 113 means "not registered there".
//!   Any other failure asks the domain itself (`print-disabled DOMAIN`,
//!   whose output is small, unlike `print DOMAIN`): an unreachable
//!   domain is skipped, while a reachable domain that cannot answer for
//!   the label is an error, never a guess. When neither domain answers,
//!   the failures are returned.
//! - From a successful `print`, only top-level fields are read (brace
//!   depth 1): `path`, `state` and a positive `pid`. A job is ours only
//!   when `path` is our plist in the managed directory; any other job
//!   under our label refuses every mutation, and status reports it.
//!   Running means a positive `pid`, whatever `state` says.
//! - Enable flags come only from `print-disabled DOMAIN`; a label it
//!   does not list is reported as unknown, not guessed.
//! - New registrations go to the GUI domain when it answers, else the
//!   user domain. A domain that refuses registration is reported; the
//!   plists stay and nothing falls back to an untracked process.
//! - Install checks the registered jobs before touching a file, creates
//!   `<home>/logs`, publishes both plists under the [`ServiceFiles`]
//!   lock, enables both labels on a first install, and bootstraps for
//!   start-now. A running job whose plist does not change is left
//!   alone; one whose plist changes is booted out before the write.
//! - Start bootstraps missing jobs and kickstarts registered but stopped
//!   ones, the tui-gateway first. Stop boots out the gateway, then the
//!   tui-gateway. Restart boots both out, then bootstraps both.
//! - Uninstall removes the plists only after every bootout succeeded or
//!   a follow-up `print` confirmed the job is gone.
//!
//! Errors from launchctl are carried as [`InstallerError::Io`]
//! (matching `service_manager`); refusals as
//! [`InstallerError::InvalidPlan`].

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::error::{InstallerError, InstallerResult};
use crate::service_files::{
    INTERRUPTED_INSTALL, ServiceFiles, ServiceFilesStatus, service_files_status,
};
use crate::service_manager::{Manager, ServiceAction, ServiceStatus};
use crate::units::{
    NATIVE_GATEWAY_LABEL, NATIVE_TUI_GATEWAY_LABEL, NativeServices, ServicePlatform,
    native_service_files,
};

/// Timeout for each `launchctl print` and `print-disabled` query.
pub const LAUNCHD_QUERY_TIMEOUT: Duration = Duration::from_secs(5);
/// Timeout for `bootout`, `bootstrap`, `kickstart` and `enable`. A
/// bootout waits for the job to exit, which its plist bounds with the
/// same 90 s `ExitTimeOut`.
pub const LAUNCHD_ACTION_TIMEOUT: Duration = Duration::from_secs(90);
/// launchctl's exit status for "Could not find service".
pub const LAUNCHD_MISSING_EXIT: i32 = 113;
/// Reported for every job after a successful uninstall.
pub const LAUNCHD_UNINSTALLED: &str = "✓ Service uninstalled";

const LAUNCHCTL: &str = "launchctl";
const PLATFORM: ServicePlatform = ServicePlatform::Launchd;
/// Log directory under the Hermes home; the plists point both log
/// streams into it, and launchd does not create directories.
const LOG_DIR: &str = "logs";
const NOT_INSTALLED: &str = "the hermes-rs gateway services are not installed; run gateway install";
/// Stop order, and the order status is reported in.
const STOP_ORDER: [&str; 2] = [NATIVE_GATEWAY_LABEL, NATIVE_TUI_GATEWAY_LABEL];
/// Start order: the tui-gateway before the gateway. Exactly the reverse
/// of [`STOP_ORDER`], so start loops walk probed jobs in reverse.
const START_ORDER: [&str; 2] = [NATIVE_TUI_GATEWAY_LABEL, NATIVE_GATEWAY_LABEL];

/// A launchd domain for the login user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Domain {
    /// `gui/UID`: the Aqua login session.
    Gui,
    /// `user/UID`: the background user domain (SSH and headless logins).
    User,
}

impl Domain {
    fn index(self) -> usize {
        match self {
            Domain::Gui => 0,
            Domain::User => 1,
        }
    }

    fn target(self, uid: u32) -> String {
        match self {
            Domain::Gui => format!("gui/{uid}"),
            Domain::User => format!("user/{uid}"),
        }
    }

    /// The domain kind, for messages that have no uid at hand.
    fn kind(self) -> &'static str {
        match self {
            Domain::Gui => "the GUI domain",
            Domain::User => "the user domain",
        }
    }
}

/// The top-level fields of a `launchctl print DOMAIN/LABEL` block.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PrintInfo {
    /// The plist the job was loaded from; absent for a job submitted
    /// without one.
    path: Option<String>,
    state: String,
    /// Positive process id; `None` when no process runs.
    pid: Option<u32>,
}

/// Where one label stands with launchd.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Job {
    /// Registered in neither domain.
    Missing,
    Loaded {
        domain: Domain,
        info: PrintInfo,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct JobState {
    label: &'static str,
    job: Job,
}

impl JobState {
    fn pid(&self) -> Option<u32> {
        match &self.job {
            Job::Loaded { info, .. } => info.pid,
            Job::Missing => None,
        }
    }

    /// Loaded from our plist in `dir`.
    fn is_ours(&self, dir: &Path) -> bool {
        match &self.job {
            Job::Loaded { info, .. } => {
                info.path.as_deref().map(Path::new) == Some(plist_path(dir, self.label).as_path())
            }
            Job::Missing => false,
        }
    }
}

/// One domain's answer for one label.
enum Slot {
    Loaded(PrintInfo),
    Missing,
    /// The domain itself cannot be queried; carries why.
    Unavailable(String),
}

/// `launchctl` over the injected [`Manager`], with each domain's
/// `print-disabled` answer fetched at most once.
struct Launchctl<'a> {
    manager: &'a dyn Manager,
    uid: u32,
    /// Per domain: the explicit enable overrides (label → enabled), or
    /// why the domain cannot be queried.
    domains: [Option<Result<BTreeMap<String, bool>, String>>; 2],
}

fn manager_failure(message: String) -> InstallerError {
    InstallerError::Io(io::Error::other(message))
}

fn plist_name(label: &str) -> String {
    format!("{label}.plist")
}

fn plist_path(dir: &Path, label: &str) -> PathBuf {
    dir.join(plist_name(label))
}

/// How the status lines name each job.
fn display_name(label: &str) -> &'static str {
    if label == NATIVE_GATEWAY_LABEL {
        "Gateway service"
    } else {
        "TUI gateway service"
    }
}

impl<'a> Launchctl<'a> {
    fn new(manager: &'a dyn Manager, uid: u32) -> Self {
        Self {
            manager,
            uid,
            domains: [None, None],
        }
    }

    /// `print-disabled DOMAIN`, cached: the domain's enable overrides,
    /// or why it cannot be queried.
    fn domain(&mut self, domain: Domain) -> Result<&BTreeMap<String, bool>, String> {
        let (manager, uid) = (self.manager, self.uid);
        self.domains[domain.index()]
            .get_or_insert_with(|| {
                let target = domain.target(uid);
                match manager.run(
                    LAUNCHCTL,
                    &["print-disabled", target.as_str()],
                    LAUNCHD_QUERY_TIMEOUT,
                ) {
                    Ok(output) if output.code == 0 => Ok(parse_disabled(&output.stdout)),
                    Ok(output) => Err(format!(
                        "launchctl print-disabled {target} exited with status {}",
                        output.code
                    )),
                    Err(error) => Err(error.to_string()),
                }
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// The explicit enable flag for `label` in `domain`; `None` when the
    /// domain does not list it or cannot be queried.
    fn enabled(&mut self, domain: Domain, label: &str) -> Option<bool> {
        self.domain(domain)
            .ok()
            .and_then(|flags| flags.get(label).copied())
    }

    /// The domain a new registration goes to: GUI when it answers.
    fn registration_domain(&mut self) -> InstallerResult<Domain> {
        let gui = match self.domain(Domain::Gui) {
            Ok(_) => return Ok(Domain::Gui),
            Err(reason) => reason,
        };
        match self.domain(Domain::User) {
            Ok(_) => Ok(Domain::User),
            Err(user) => Err(manager_failure(format!(
                "no launchd domain accepts registrations: {}: {gui}; {}: {user}",
                Domain::Gui.target(self.uid),
                Domain::User.target(self.uid)
            ))),
        }
    }

    fn probe_in(&mut self, domain: Domain, label: &str) -> InstallerResult<Slot> {
        let service = format!("{}/{label}", domain.target(self.uid));
        let failure =
            match self.manager.run(
                LAUNCHCTL,
                &["print", service.as_str()],
                LAUNCHD_QUERY_TIMEOUT,
            ) {
                Ok(output) if output.code == 0 => {
                    return parse_print(&output.stdout).map(Slot::Loaded).map_err(|reason| {
                    manager_failure(format!(
                        "launchctl print {service} returned an unreadable response: {reason}"
                    ))
                });
                }
                Ok(output) if output.code == LAUNCHD_MISSING_EXIT => return Ok(Slot::Missing),
                Ok(output) => format!(
                    "launchctl print {service} exited with status {}",
                    output.code
                ),
                Err(error) => error.to_string(),
            };
        match self.domain(domain) {
            Ok(_) => Err(manager_failure(format!(
                "{failure}, although {} answers; refusing to guess whether {label} is registered",
                domain.target(self.uid)
            ))),
            Err(reason) => Ok(Slot::Unavailable(format!("{failure}; {reason}"))),
        }
    }

    /// Find `label` in the GUI domain, then the user domain.
    fn probe(&mut self, label: &'static str) -> InstallerResult<JobState> {
        let gui = match self.probe_in(Domain::Gui, label)? {
            Slot::Loaded(info) => {
                return Ok(JobState {
                    label,
                    job: Job::Loaded {
                        domain: Domain::Gui,
                        info,
                    },
                });
            }
            other => other,
        };
        let job = match (gui, self.probe_in(Domain::User, label)?) {
            (_, Slot::Loaded(info)) => Job::Loaded {
                domain: Domain::User,
                info,
            },
            (Slot::Unavailable(gui), Slot::Unavailable(user)) => {
                return Err(manager_failure(format!(
                    "neither launchd domain can be queried for {label}: {}: {gui}; {}: {user}",
                    Domain::Gui.target(self.uid),
                    Domain::User.target(self.uid)
                )));
            }
            _ => Job::Missing,
        };
        Ok(JobState { label, job })
    }

    /// Both jobs in [`STOP_ORDER`]; reversed, they are in [`START_ORDER`].
    fn probe_all(&mut self) -> InstallerResult<[JobState; 2]> {
        let [gateway, tui] = STOP_ORDER;
        Ok([self.probe(gateway)?, self.probe(tui)?])
    }

    /// Run one mutating `launchctl` command; a non-zero exit is an error.
    fn act(&self, args: &[&str]) -> InstallerResult<()> {
        let output = self.manager.run(LAUNCHCTL, args, LAUNCHD_ACTION_TIMEOUT)?;
        if output.code != 0 {
            return Err(manager_failure(format!(
                "launchctl {} exited with status {}",
                args.join(" "),
                output.code
            )));
        }
        Ok(())
    }

    fn bootstrap(&self, domain: Domain, dir: &Path, label: &str) -> InstallerResult<()> {
        let path = plist_path(dir, label);
        let path = path.to_str().ok_or_else(|| {
            InstallerError::InvalidPlan(format!("plist path {} is not UTF-8", path.display()))
        })?;
        let target = domain.target(self.uid);
        self.act(&["bootstrap", target.as_str(), path])
    }

    fn kickstart(&self, domain: Domain, label: &str) -> InstallerResult<()> {
        let service = format!("{}/{label}", domain.target(self.uid));
        self.act(&["kickstart", service.as_str()])
    }

    fn enable(&self, domain: Domain, label: &str) -> InstallerResult<()> {
        let service = format!("{}/{label}", domain.target(self.uid));
        self.act(&["enable", service.as_str()])
    }

    /// `bootout DOMAIN/LABEL`. A failed bootout counts as done only when
    /// a follow-up `print` reports the job missing.
    fn bootout(&self, domain: Domain, label: &str) -> InstallerResult<()> {
        let service = format!("{}/{label}", domain.target(self.uid));
        let failure = match self.manager.run(
            LAUNCHCTL,
            &["bootout", service.as_str()],
            LAUNCHD_ACTION_TIMEOUT,
        ) {
            Ok(output) if output.code == 0 => return Ok(()),
            Ok(output) => format!(
                "launchctl bootout {service} exited with status {}",
                output.code
            ),
            Err(error) => error.to_string(),
        };
        let follow_up = self.manager.run(
            LAUNCHCTL,
            &["print", service.as_str()],
            LAUNCHD_QUERY_TIMEOUT,
        );
        match follow_up {
            Ok(output) if output.code == LAUNCHD_MISSING_EXIT => Ok(()),
            Ok(output) if output.code == 0 => Err(manager_failure(format!(
                "{failure}; {label} is still registered in {}",
                domain.target(self.uid)
            ))),
            Ok(output) => Err(manager_failure(format!(
                "{failure}; confirming its removal failed (launchctl print exited with status {})",
                output.code
            ))),
            Err(error) => Err(manager_failure(format!(
                "{failure}; confirming its removal failed ({error})"
            ))),
        }
    }
}

/// Parse the top-level fields of one `launchctl print` service block.
/// Nested blocks (`arguments`, `environment`, `event triggers`, …) are
/// skipped by brace depth; a repeated top-level key is refused.
fn parse_print(stdout: &str) -> Result<PrintInfo, String> {
    let mut lines = stdout
        .lines()
        .map(|line| line.trim_end_matches('\r'))
        .filter(|line| !line.trim().is_empty());
    let header = lines.next().ok_or("the output is empty")?;
    if !header.trim_end().ends_with('{') {
        return Err("the first line does not open a service block".into());
    }
    let mut depth = 1usize;
    let mut path = None;
    let mut state = None;
    let mut pid = None;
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
    Ok(PrintInfo { path, state, pid })
}

/// Parse the `disabled services = { "label" => disabled|enabled }`
/// block of `launchctl print-disabled` (older releases print
/// `true`/`false` for disabled). Labels it does not list are absent:
/// their flag is unknown.
fn parse_disabled(stdout: &str) -> BTreeMap<String, bool> {
    let mut flags = BTreeMap::new();
    let mut in_block = false;
    for line in stdout.lines() {
        let text = line.trim();
        if !in_block {
            in_block = text.starts_with("disabled services") && text.ends_with('{');
            continue;
        }
        if text == "}" {
            in_block = false;
            continue;
        }
        let Some((label, value)) = text.split_once(" => ") else {
            continue;
        };
        let Some(label) = label.strip_prefix('"').and_then(|l| l.strip_suffix('"')) else {
            continue;
        };
        let enabled = match value.trim() {
            "enabled" | "false" => true,
            "disabled" | "true" => false,
            _ => continue,
        };
        flags.insert(label.to_owned(), enabled);
    }
    flags
}

/// Run `action` on the native LaunchAgents in `dir` (absolute; usually
/// `~/Library/LaunchAgents`, created on install) for login `uid`, then
/// report the gateway and tui-gateway jobs in that order. A failed
/// action returns its error; nothing is reported for it.
pub fn launchd(
    manager: &dyn Manager,
    dir: &Path,
    uid: u32,
    spec: &NativeServices,
    action: ServiceAction,
) -> InstallerResult<Vec<ServiceStatus>> {
    spec.validate()?;
    if !dir.is_absolute() {
        return Err(InstallerError::InvalidPlan(format!(
            "LaunchAgents directory {} must be absolute",
            dir.display()
        )));
    }
    let dir = resolve_dir(dir)?;
    let mut ctl = Launchctl::new(manager, uid);
    // Reaching launchd comes before anything else, so an unreachable
    // pair of domains is reported without a side effect.
    let jobs = ctl.probe_all()?;
    let mut note = None;
    match action {
        ServiceAction::Status => {}
        ServiceAction::Install { force, start_now } => {
            install(&mut ctl, &dir, spec, force, start_now, &jobs)?;
        }
        ServiceAction::Start => start(&mut ctl, &dir, spec, &jobs)?,
        ServiceAction::Stop => stop(&mut ctl, &dir, spec, &jobs)?,
        ServiceAction::Restart => restart(&mut ctl, &dir, spec, &jobs)?,
        ServiceAction::Uninstall => {
            uninstall(&mut ctl, &dir, spec, &jobs)?;
            note = Some(LAUNCHD_UNINSTALLED);
        }
    }
    report(manager, &dir, uid, note)
}

/// The canonical form of `dir` when it exists, as written otherwise.
fn resolve_dir(dir: &Path) -> InstallerResult<PathBuf> {
    match fs::canonicalize(dir) {
        Ok(canonical) => Ok(canonical),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(dir.to_path_buf()),
        Err(error) => Err(error.into()),
    }
}

fn install(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    spec: &NativeServices,
    force: bool,
    start_now: bool,
    jobs: &[JobState; 2],
) -> InstallerResult<()> {
    // Existing jobs are judged before any file changes.
    require_mutable(dir, jobs)?;
    fs::create_dir_all(dir)?;
    fs::create_dir_all(spec.home.join(LOG_DIR))?;
    let guard = ServiceFiles::lock(dir, PLATFORM)?;
    let dir = guard.dir().to_path_buf();
    let (previous, first_install) = match guard.status()? {
        ServiceFilesStatus::Installed(old) => (Some(old), false),
        ServiceFilesStatus::Incomplete { spec: old, .. } => (Some(old), false),
        ServiceFilesStatus::Absent => (None, true),
        // Resumed (or refused) by ServiceFiles::install itself. Whether
        // the interrupted run was a first install is unknown, so the
        // user's enable flags are left as they are.
        ServiceFilesStatus::Interrupted { .. } => (None, false),
    };
    if let Some(old) = &previous {
        if !same_path(&old.home, &spec.home) {
            return Err(InstallerError::InvalidPlan(format!(
                "the installed gateway services belong to home {}, not {}; refusing to replace \
                 another installation",
                old.home.display(),
                spec.home.display()
            )));
        }
        // Refused here, before any job is booted out.
        if old != spec && !force {
            return Err(InstallerError::InvalidPlan(
                "the installed gateway services use a different configuration; pass force to \
                 replace it"
                    .into(),
            ));
        }
    }

    // Re-read under the lock: another installer may have finished in
    // between.
    *ctl = Launchctl::new(ctl.manager, ctl.uid);
    let jobs = ctl.probe_all()?;
    require_mutable(&dir, &jobs)?;
    let rendered = native_service_files(spec, PLATFORM)?;

    // A loaded job keeps its old definition until it is booted out, and
    // bootstrap refuses a label that is still loaded: boot out every job
    // whose plist is about to change, before writing it.
    let mut booted: Vec<(&'static str, Domain, bool)> = Vec::new();
    for job in &jobs {
        let Job::Loaded { domain, info } = &job.job else {
            continue;
        };
        let body = rendered.get(&plist_name(job.label)).ok_or_else(|| {
            InstallerError::InvalidSpec(format!("the renderer produced no plist for {}", job.label))
        })?;
        if !plist_differs(&dir, job.label, body)? {
            continue;
        }
        if let Err(error) = ctl.bootout(*domain, job.label) {
            return Err(restore_after(ctl, &dir, &booted, error));
        }
        booted.push((job.label, *domain, info.pid.is_some()));
    }
    if let Err(error) = guard.install(spec, force) {
        return Err(restore_after(ctl, &dir, &booted, error));
    }

    // Each job's domain: where it was (or still is) registered, else
    // where a new registration goes.
    let mut targets = Vec::with_capacity(START_ORDER.len());
    for state in jobs.iter().rev() {
        let label = state.label;
        let booted_here = booted.iter().find(|(name, _, _)| *name == label);
        let domain = match (booted_here, &state.job) {
            (Some((_, domain, _)), _) | (None, Job::Loaded { domain, .. }) => *domain,
            (None, Job::Missing) => ctl.registration_domain()?,
        };
        targets.push((label, domain, booted_here, state));
    }
    // Both labels are enabled before either is registered, so a refused
    // enable starts nothing.
    if first_install {
        for (label, domain, _, _) in &targets {
            ctl.enable(*domain, label)?;
        }
    }
    for (label, domain, booted_here, state) in targets {
        match (booted_here, &state.job) {
            // Replaced definition: register it again when asked to
            // start, or when it was running before the replacement.
            (Some((_, _, was_running)), _) => {
                if start_now || *was_running {
                    ctl.bootstrap(domain, &dir, label)?;
                }
            }
            // Unchanged and registered: a running job is left alone.
            (None, Job::Loaded { info, .. }) => {
                if start_now && info.pid.is_none() {
                    ctl.kickstart(domain, label)?;
                }
            }
            // Without start-now the plist waits for the next login.
            (None, Job::Missing) => {
                if start_now {
                    ctl.bootstrap(domain, &dir, label)?;
                }
            }
        }
    }
    Ok(())
}

/// Register the jobs booted out by a failed install again, from the
/// plists on disk, and fold any failure into `error`.
fn restore_after(
    ctl: &Launchctl<'_>,
    dir: &Path,
    booted: &[(&'static str, Domain, bool)],
    error: InstallerError,
) -> InstallerError {
    let mut failures = Vec::new();
    for label in START_ORDER {
        if let Some((_, domain, _)) = booted.iter().find(|(name, _, _)| *name == label)
            && let Err(restore) = ctl.bootstrap(*domain, dir, label)
        {
            failures.push(restore.to_string());
        }
    }
    if failures.is_empty() {
        error
    } else {
        manager_failure(format!(
            "{error}; re-registering the jobs booted out for the replacement also failed: {}",
            failures.join("; ")
        ))
    }
}

/// Whether the plist on disk differs from `body`. A missing file or a
/// non-file differs; ServiceFiles judges ownership of what is there.
fn plist_differs(dir: &Path, label: &str, body: &str) -> InstallerResult<bool> {
    let path = plist_path(dir, label);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_file() => Ok(fs::read(&path)? != body.as_bytes()),
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(true),
        Err(error) => Err(error.into()),
    }
}

fn start(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    spec: &NativeServices,
    jobs: &[JobState; 2],
) -> InstallerResult<()> {
    let (_guard, jobs) = lock_controlled(ctl, dir, spec, jobs, true)?;
    for state in jobs.iter().rev() {
        let label = state.label;
        match &state.job {
            Job::Missing => {
                let domain = ctl.registration_domain()?;
                ctl.bootstrap(domain, dir, label)?;
            }
            Job::Loaded { domain, info } if info.pid.is_none() => ctl.kickstart(*domain, label)?,
            Job::Loaded { .. } => {}
        }
    }
    Ok(())
}

fn stop(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    spec: &NativeServices,
    jobs: &[JobState; 2],
) -> InstallerResult<()> {
    let (_guard, jobs) = lock_controlled(ctl, dir, spec, jobs, false)?;
    for job in &jobs {
        if let Job::Loaded { domain, .. } = &job.job {
            ctl.bootout(*domain, job.label)?;
        }
    }
    Ok(())
}

fn restart(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    spec: &NativeServices,
    jobs: &[JobState; 2],
) -> InstallerResult<()> {
    let (_guard, jobs) = lock_controlled(ctl, dir, spec, jobs, true)?;
    let mut domains = Vec::new();
    for state in jobs.iter().rev() {
        let label = state.label;
        let domain = match &state.job {
            Job::Loaded { domain, .. } => *domain,
            Job::Missing => ctl.registration_domain()?,
        };
        domains.push((label, domain));
    }
    for job in &jobs {
        if let Job::Loaded { domain, .. } = &job.job {
            ctl.bootout(*domain, job.label)?;
        }
    }
    for (label, domain) in domains {
        ctl.bootstrap(domain, dir, label)?;
    }
    Ok(())
}

fn uninstall(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    spec: &NativeServices,
    jobs: &[JobState; 2],
) -> InstallerResult<()> {
    require_mutable(dir, jobs)?;
    if service_files_status(dir, PLATFORM)? == ServiceFilesStatus::Absent {
        // No owned plist. Jobs still registered from the managed
        // directory (plists deleted by hand) are booted out.
        for job in jobs {
            if let Job::Loaded { domain, .. } = &job.job {
                ctl.bootout(*domain, job.label)?;
            }
        }
        return Ok(());
    }
    let (guard, _missing) = lock_owned(dir, spec, true)?;
    *ctl = Launchctl::new(ctl.manager, ctl.uid);
    let jobs = ctl.probe_all()?;
    require_mutable(dir, &jobs)?;
    for job in &jobs {
        if let Job::Loaded { domain, .. } = &job.job {
            ctl.bootout(*domain, job.label).map_err(|error| {
                manager_failure(format!(
                    "{error}; the plists were kept. Retry gateway uninstall once {} has exited",
                    job.label
                ))
            })?;
        }
    }
    guard.remove(spec)
}

/// Lock the owned installation and re-check launchd under the lock
/// before a start, stop or restart. `complete` requires both plists.
fn lock_controlled(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    spec: &NativeServices,
    jobs: &[JobState; 2],
    complete: bool,
) -> InstallerResult<(ServiceFiles, [JobState; 2])> {
    require_mutable(dir, jobs)?;
    let (guard, missing) = lock_owned(dir, spec, false)?;
    if complete && !missing.is_empty() {
        return Err(InstallerError::InvalidPlan(format!(
            "the hermes-rs gateway services are incomplete (missing {}); rerun install to repair",
            missing.join(", ")
        )));
    }
    *ctl = Launchctl::new(ctl.manager, ctl.uid);
    let jobs = ctl.probe_all()?;
    require_mutable(dir, &jobs)?;
    Ok((guard, jobs))
}

/// Lock the LaunchAgents directory holding this home's installation.
/// Returns the lock and the owned plists that are missing. `exact_exec`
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

/// Refuse when a job under one of our labels was loaded from anything
/// but our plist.
fn require_mutable(dir: &Path, jobs: &[JobState; 2]) -> InstallerResult<()> {
    for job in jobs {
        if let Job::Loaded { domain, info } = &job.job
            && !job.is_ours(dir)
        {
            return Err(InstallerError::InvalidPlan(format!(
                "{} is registered in {} from {}, not {}; it belongs to another installation \
                 and is left alone",
                job.label,
                domain.kind(),
                info.path.as_deref().unwrap_or("no plist"),
                plist_path(dir, job.label).display()
            )));
        }
    }
    Ok(())
}

fn report(
    manager: &dyn Manager,
    dir: &Path,
    uid: u32,
    note: Option<&str>,
) -> InstallerResult<Vec<ServiceStatus>> {
    let mut ctl = Launchctl::new(manager, uid);
    let jobs = ctl.probe_all()?;
    let files = service_files_status(dir, PLATFORM)?;
    let mut statuses = Vec::with_capacity(jobs.len());
    for job in &jobs {
        let mut status = job_status(&mut ctl, dir, job, &files);
        if let Some(note) = note {
            status.detail = format!("{note}; {}", status.detail);
        }
        statuses.push(status);
    }
    Ok(statuses)
}

fn job_status(
    ctl: &mut Launchctl<'_>,
    dir: &Path,
    job: &JobState,
    files: &ServiceFilesStatus,
) -> ServiceStatus {
    let present = match files {
        ServiceFilesStatus::Absent => false,
        ServiceFilesStatus::Installed(_) => true,
        ServiceFilesStatus::Incomplete { missing, .. } => {
            !missing.iter().any(|name| *name == plist_name(job.label))
        }
        // Every present file was verified against the receipt.
        ServiceFilesStatus::Interrupted { .. } => fs::symlink_metadata(plist_path(dir, job.label))
            .is_ok_and(|meta| meta.file_type().is_file()),
    };
    let ours = job.is_ours(dir);
    // Flags are read from the job's own domain, or from the domain a
    // new registration would use; a foreign job's flag is not ours.
    let flag_domain = match &job.job {
        Job::Loaded { domain, .. } if ours => Some(*domain),
        Job::Loaded { .. } => None,
        Job::Missing => ctl.registration_domain().ok(),
    };
    let enabled = flag_domain.and_then(|domain| ctl.enabled(domain, job.label));
    let uid = ctl.uid;
    let name = display_name(job.label);
    let mut detail = match (&job.job, present) {
        (Job::Loaded { domain, info }, _) if !ours => format!(
            "{name} is registered in {} from {}, not {}; it belongs to another installation",
            domain.target(uid),
            info.path.as_deref().unwrap_or("no plist"),
            plist_path(dir, job.label).display()
        ),
        (Job::Loaded { domain, info }, true) => match info.pid {
            Some(pid) => format!(
                "{name} is running in {} (pid {pid}, state = {})",
                domain.target(uid),
                info.state
            ),
            None => format!(
                "{name} is registered in {} but stopped (state = {}); run gateway start",
                domain.target(uid),
                info.state
            ),
        },
        (Job::Loaded { domain, info }, false) => format!(
            "{name} is registered in {} (state = {}) but its plist is missing; run gateway \
             install to repair or gateway uninstall to remove it",
            domain.target(uid),
            info.state
        ),
        (Job::Missing, true) => format!("✗ {name} is not loaded; run gateway start"),
        (Job::Missing, false) => format!("{name} is not installed; run gateway install"),
    };
    if let (Some(false), Some(domain)) = (enabled, flag_domain) {
        detail.push_str(&format!(
            " (disabled; launchctl enable {}/{} re-enables it)",
            domain.target(uid),
            job.label
        ));
    }
    if matches!(files, ServiceFilesStatus::Interrupted { .. }) {
        detail.push_str(&format!(" ({INTERRUPTED_INSTALL})"));
    }
    ServiceStatus {
        name: job.label.to_owned(),
        installed: present,
        enabled,
        running: job.pid().is_some(),
        pid: job.pid(),
        detail,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::service_files::SERVICE_FILES_RECEIPT;
    use crate::service_manager::ManagerOutput;
    use crate::units::{NATIVE_GATEWAY_LABEL, NATIVE_TUI_GATEWAY_LABEL};
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::time::Duration;

    const UID: u32 = 4242;
    const GUI: &str = "gui/4242";
    const USER: &str = "user/4242";
    const GATEWAY: &str = NATIVE_GATEWAY_LABEL;
    const TUI: &str = NATIVE_TUI_GATEWAY_LABEL;
    const FOREIGN_PLIST: &str = "/Library/LaunchAgents/ai.hermes-rs.gateway.plist";

    #[derive(Clone, Debug)]
    struct FakeJob {
        path: String,
        state: String,
        pid: Option<u32>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Bootout {
        Works,
        /// Exits non-zero and the job stays registered.
        FailsAndKeeps,
        /// Exits non-zero but the job is gone anyway.
        FailsButRemoves,
    }

    #[derive(Debug)]
    struct World {
        gui_up: bool,
        user_up: bool,
        /// Registered jobs keyed by `(domain, label)`.
        jobs: BTreeMap<(String, String), FakeJob>,
        /// Explicit `launchctl enable`/`disable` overrides.
        enabled: BTreeMap<(String, String), bool>,
        bootout: Bootout,
        refuse_bootstrap: bool,
        calls: Vec<(String, Duration)>,
        /// The gateway plist on disk at each bootout of the gateway.
        plist_at_bootout: Vec<String>,
        next_pid: u32,
    }

    /// A scripted `launchctl`: records every argv with its timeout and
    /// keeps just enough state to answer `print` and `print-disabled`.
    struct FakeLaunchd {
        world: RefCell<World>,
    }

    impl FakeLaunchd {
        fn new() -> Self {
            Self {
                world: RefCell::new(World {
                    gui_up: true,
                    user_up: true,
                    jobs: BTreeMap::new(),
                    enabled: BTreeMap::new(),
                    bootout: Bootout::Works,
                    refuse_bootstrap: false,
                    calls: Vec::new(),
                    plist_at_bootout: Vec::new(),
                    next_pid: 500,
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

        fn timeouts_of(&self, prefix: &str) -> Vec<Duration> {
            self.world
                .borrow()
                .calls
                .iter()
                .filter(|(line, _)| line.starts_with(prefix))
                .map(|(_, timeout)| *timeout)
                .collect()
        }

        fn clear_calls(&self) {
            self.world.borrow_mut().calls.clear();
        }

        fn register(&self, domain: &str, label: &str, path: &str, state: &str, pid: Option<u32>) {
            self.world.borrow_mut().jobs.insert(
                (domain.to_owned(), label.to_owned()),
                FakeJob {
                    path: path.to_owned(),
                    state: state.to_owned(),
                    pid,
                },
            );
        }

        fn job(&self, domain: &str, label: &str) -> Option<FakeJob> {
            self.world
                .borrow()
                .jobs
                .get(&(domain.to_owned(), label.to_owned()))
                .cloned()
        }

        fn up(world: &World, domain: &str) -> bool {
            match domain {
                GUI => world.gui_up,
                USER => world.user_up,
                _ => false,
            }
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

    /// `gui/4242/label` → (`gui/4242`, `label`).
    fn split_service(service: &str) -> (String, String) {
        let mut parts = service.splitn(3, '/');
        let kind = parts.next().expect("domain kind");
        let uid = parts.next().expect("uid");
        let label = parts.next().expect("label");
        (format!("{kind}/{uid}"), label.to_owned())
    }

    /// Shaped like real `launchctl print` output, with decoy `state` and
    /// `pid` fields inside a nested block that must not be read.
    fn render_print(service: &str, job: &FakeJob) -> String {
        let pid = job
            .pid
            .map(|pid| format!("\tpid = {pid}\n"))
            .unwrap_or_default();
        format!(
            "{service} = {{\n\
             \tactive count = 0\n\
             \tpath = {path}\n\
             \ttype = LaunchAgent\n\
             \tstate = {state}\n\
             \n\
             \tprogram = /opt/hermes/bin/hermes\n\
             \targuments = {{\n\
             \t\t/opt/hermes/bin/hermes\n\
             \t}}\n\
             \n\
             \tevent triggers = {{\n\
             \t\tdecoy = {{\n\
             \t\t\tstate = active\n\
             \t\t\tpid = 77\n\
             \t\t}}\n\
             \t}}\n\
             {pid}}}\n",
            path = job.path,
            state = job.state,
        )
    }

    fn render_disabled(world: &World, domain: &str) -> String {
        let mut out = String::from("disabled services = {\n\t\"com.apple.Siri\" => disabled\n");
        for ((d, label), enabled) in &world.enabled {
            if d == domain {
                let word = if *enabled { "enabled" } else { "disabled" };
                out.push_str(&format!("\t\"{label}\" => {word}\n"));
            }
        }
        out.push_str("}\n\nlogin item associations = {\n}\n");
        out
    }

    impl Manager for FakeLaunchd {
        fn run(
            &self,
            program: &str,
            args: &[&str],
            timeout: Duration,
        ) -> InstallerResult<ManagerOutput> {
            assert_eq!(program, "launchctl", "only launchctl is ever run");
            let line = std::iter::once(program)
                .chain(args.iter().copied())
                .collect::<Vec<_>>()
                .join(" ");
            let mut world = self.world.borrow_mut();
            world.calls.push((line.clone(), timeout));
            match args {
                ["print", service] => {
                    let (domain, label) = split_service(service);
                    if !Self::up(&world, &domain) {
                        return exit(125);
                    }
                    match world.jobs.get(&(domain, label)) {
                        Some(job) => ok(render_print(service, job)),
                        None => exit(113),
                    }
                }
                ["print-disabled", domain] => {
                    if !Self::up(&world, domain) {
                        return exit(125);
                    }
                    ok(render_disabled(&world, domain))
                }
                ["bootstrap", domain, plist] => {
                    if !Self::up(&world, domain) || world.refuse_bootstrap {
                        return exit(5);
                    }
                    let path = Path::new(plist);
                    if !path.is_file() {
                        return exit(2);
                    }
                    let label = path
                        .file_stem()
                        .and_then(|stem| stem.to_str())
                        .expect("plist label")
                        .to_owned();
                    let key = ((*domain).to_owned(), label);
                    if world.jobs.contains_key(&key) {
                        // Already bootstrapped: launchd refuses.
                        return exit(5);
                    }
                    let pid = world.next_pid;
                    world.next_pid += 1;
                    world.jobs.insert(
                        key,
                        FakeJob {
                            path: (*plist).to_owned(),
                            state: "running".into(),
                            pid: Some(pid),
                        },
                    );
                    exit(0)
                }
                ["bootout", service] => {
                    let key = split_service(service);
                    if key.1 == GATEWAY
                        && let Some(job) = world.jobs.get(&key)
                    {
                        let body = fs::read_to_string(&job.path).unwrap_or_default();
                        world.plist_at_bootout.push(body);
                    }
                    match world.bootout {
                        Bootout::FailsAndKeeps => exit(5),
                        Bootout::FailsButRemoves => {
                            world.jobs.remove(&key);
                            exit(5)
                        }
                        Bootout::Works => match world.jobs.remove(&key) {
                            Some(_) => exit(0),
                            None => exit(113),
                        },
                    }
                }
                ["kickstart", service] => {
                    let key = split_service(service);
                    let pid = world.next_pid;
                    match world.jobs.get_mut(&key) {
                        Some(job) => {
                            job.state = "running".into();
                            job.pid = Some(pid);
                            world.next_pid += 1;
                            exit(0)
                        }
                        None => exit(113),
                    }
                }
                ["enable", service] => {
                    let key = split_service(service);
                    world.enabled.insert(key, true);
                    exit(0)
                }
                _ => panic!("unexpected command: {line}"),
            }
        }
    }

    struct Fixture {
        _root: tempfile::TempDir,
        agents: PathBuf,
        home: PathBuf,
    }

    fn fixture() -> Fixture {
        let root = tempfile::tempdir().expect("tempdir");
        let base = fs::canonicalize(root.path()).expect("canonical tempdir");
        let agents = base.join("LaunchAgents");
        let home = base.join("home");
        fs::create_dir(&agents).expect("mkdir agents");
        fs::create_dir(&home).expect("mkdir home");
        Fixture {
            _root: root,
            agents,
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

    fn plist(fx: &Fixture, label: &str) -> PathBuf {
        fx.agents.join(format!("{label}.plist"))
    }

    fn plist_str(fx: &Fixture, label: &str) -> String {
        plist(fx, label).to_str().expect("utf8").to_owned()
    }

    fn files_present(fx: &Fixture) -> bool {
        plist(fx, GATEWAY).is_file()
            && plist(fx, TUI).is_file()
            && fx.agents.join(SERVICE_FILES_RECEIPT).is_file()
    }

    fn no_plists(fx: &Fixture) -> bool {
        !plist(fx, GATEWAY).exists() && !plist(fx, TUI).exists()
    }

    fn index(calls: &[String], wanted: &str) -> usize {
        calls
            .iter()
            .position(|call| call == wanted)
            .unwrap_or_else(|| panic!("missing call {wanted:?} in {calls:#?}"))
    }

    fn status_of<'s>(statuses: &'s [ServiceStatus], label: &str) -> &'s ServiceStatus {
        statuses
            .iter()
            .find(|status| status.name == label)
            .unwrap_or_else(|| panic!("no status for {label} in {statuses:#?}"))
    }

    const INSTALL_START: ServiceAction = ServiceAction::Install {
        force: false,
        start_now: true,
    };
    const INSTALL_NO_START: ServiceAction = ServiceAction::Install {
        force: false,
        start_now: false,
    };

    #[test]
    fn launchd_loaded_without_pid_is_stopped() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        let spec = spec(&fx.home, 18802);
        launchd(&fake, &fx.agents, UID, &spec, INSTALL_NO_START).expect("install");
        assert!(files_present(&fx), "no-start leaves valid plists");
        assert!(
            !fake.calls().iter().any(|call| call.contains("bootstrap")),
            "no-start registers nothing: {:#?}",
            fake.calls()
        );

        // launchd still holds the gateway job, but it has no process; the
        // only pid in the output belongs to a nested block.
        fake.register(GUI, GATEWAY, &plist_str(&fx, GATEWAY), "not running", None);
        let statuses =
            launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Status).expect("status");
        let gateway = status_of(&statuses, GATEWAY);
        assert!(gateway.installed, "{gateway:?}");
        assert!(!gateway.running, "{gateway:?}");
        assert_eq!(gateway.pid, None, "{gateway:?}");
        assert!(gateway.detail.contains("stopped"), "{gateway:?}");
        assert!(gateway.detail.contains("not running"), "{gateway:?}");
        assert_eq!(gateway.enabled, Some(true), "first install enables");

        // Start kickstarts the registered job in its domain and
        // bootstraps the missing one, the TUI first.
        fake.clear_calls();
        let statuses = launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Start).expect("start");
        let calls = fake.calls();
        let tui_boot = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, TUI)),
        );
        let kick = index(&calls, &format!("launchctl kickstart {GUI}/{GATEWAY}"));
        assert!(tui_boot < kick, "{calls:#?}");
        assert!(
            !calls
                .iter()
                .any(|call| call.contains("bootstrap") && call.contains(GATEWAY)),
            "a registered job is kickstarted, never re-bootstrapped: {calls:#?}"
        );
        let gateway = status_of(&statuses, GATEWAY);
        assert!(gateway.running && gateway.pid.is_some(), "{gateway:?}");
    }

    #[test]
    fn launchd_probe_falls_back_to_user_domain() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        fake.world.borrow_mut().gui_up = false;
        let spec = spec(&fx.home, 18802);

        let statuses = launchd(&fake, &fx.agents, UID, &spec, INSTALL_START).expect("install");
        let calls = fake.calls();
        // The GUI domain is asked first, found unreachable, then user.
        let gui_print = index(&calls, &format!("launchctl print {GUI}/{GATEWAY}"));
        let gui_check = index(&calls, &format!("launchctl print-disabled {GUI}"));
        let user_print = index(&calls, &format!("launchctl print {USER}/{GATEWAY}"));
        assert!(
            gui_print < gui_check && gui_check < user_print,
            "{calls:#?}"
        );
        for timeout in fake
            .timeouts_of("launchctl print ")
            .into_iter()
            .chain(fake.timeouts_of("launchctl print-disabled "))
        {
            assert_eq!(timeout, Duration::from_secs(5));
        }
        // New registrations land in the domain that answers.
        let tui_boot = index(
            &calls,
            &format!("launchctl bootstrap {USER} {}", plist_str(&fx, TUI)),
        );
        let gw_boot = index(
            &calls,
            &format!("launchctl bootstrap {USER} {}", plist_str(&fx, GATEWAY)),
        );
        assert!(tui_boot < gw_boot, "TUI before gateway: {calls:#?}");
        assert!(
            !calls
                .iter()
                .any(|call| call.contains(&format!("bootstrap {GUI}"))),
            "{calls:#?}"
        );
        for label in [GATEWAY, TUI] {
            let status = status_of(&statuses, label);
            assert!(status.running, "{status:?}");
            assert!(status.detail.contains(USER), "{status:?}");
            assert_eq!(status.enabled, Some(true), "{status:?}");
        }
        assert!(fake.job(USER, GATEWAY).is_some());
    }

    #[test]
    fn launchd_bootout_failure_keeps_plist() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        let spec = spec(&fx.home, 18802);
        launchd(&fake, &fx.agents, UID, &spec, INSTALL_START).expect("install");
        assert!(fake.job(GUI, GATEWAY).is_some());

        fake.world.borrow_mut().bootout = Bootout::FailsAndKeeps;
        let error = launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Uninstall)
            .expect_err("a failed bootout must fail uninstall");
        let text = error.to_string();
        assert!(text.contains("still registered"), "{text}");
        assert!(text.contains("kept"), "{text}");
        assert!(files_present(&fx), "plists and receipt stay");
        assert!(fake.job(GUI, GATEWAY).is_some());

        // A bootout that reports failure but leaves no job behind is
        // confirmed by a follow-up print, and the plists go.
        fake.world.borrow_mut().bootout = Bootout::FailsButRemoves;
        fake.clear_calls();
        let statuses = launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Uninstall)
            .expect("uninstall confirmed by print");
        let calls = fake.calls();
        let bootout = index(&calls, &format!("launchctl bootout {GUI}/{GATEWAY}"));
        assert!(
            calls[bootout + 1] == format!("launchctl print {GUI}/{GATEWAY}"),
            "{calls:#?}"
        );
        assert!(no_plists(&fx));
        assert!(!fx.agents.join(SERVICE_FILES_RECEIPT).exists());
        for status in &statuses {
            assert!(
                status.detail.starts_with("✓ Service uninstalled"),
                "{status:?}"
            );
            assert!(!status.installed && !status.running, "{status:?}");
        }
    }

    #[test]
    fn launchd_install_registers_in_gui_and_leaves_active_jobs_alone() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        let spec = spec(&fx.home, 18802);
        let statuses = launchd(&fake, &fx.agents, UID, &spec, INSTALL_START).expect("install");
        assert!(fx.home.join("logs").is_dir(), "logs directory created");
        let calls = fake.calls();
        let enable_tui = index(&calls, &format!("launchctl enable {GUI}/{TUI}"));
        let enable_gw = index(&calls, &format!("launchctl enable {GUI}/{GATEWAY}"));
        let tui_boot = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, TUI)),
        );
        let gw_boot = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, GATEWAY)),
        );
        assert!(enable_tui < tui_boot && enable_gw < tui_boot, "{calls:#?}");
        assert!(tui_boot < gw_boot, "{calls:#?}");
        for label in [GATEWAY, TUI] {
            let status = status_of(&statuses, label);
            assert!(status.installed && status.running, "{status:?}");
            assert!(status.pid.is_some_and(|pid| pid > 0), "{status:?}");
        }
        assert_eq!(statuses[0].name, GATEWAY, "gateway reported first");

        // An identical reinstall touches no running job and does not
        // re-enable anything.
        fake.clear_calls();
        launchd(&fake, &fx.agents, UID, &spec, INSTALL_START).expect("reinstall");
        let calls = fake.calls();
        for verb in ["bootout", "bootstrap", "kickstart", "enable"] {
            assert!(
                !calls.iter().any(|call| call.contains(verb)),
                "{verb} on unchanged install: {calls:#?}"
            );
        }
    }

    #[test]
    fn launchd_status_distinguishes_files_and_registration() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        let spec = spec(&fx.home, 18802);
        let statuses =
            launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Status).expect("status");
        for status in &statuses {
            assert!(!status.installed && !status.running, "{status:?}");
            assert!(status.detail.contains("not installed"), "{status:?}");
        }

        launchd(&fake, &fx.agents, UID, &spec, INSTALL_NO_START).expect("install");
        let statuses =
            launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Status).expect("status");
        let gateway = status_of(&statuses, GATEWAY);
        assert!(gateway.installed && !gateway.running, "{gateway:?}");
        assert!(
            gateway
                .detail
                .starts_with("✗ Gateway service is not loaded"),
            "{gateway:?}"
        );
        assert!(gateway.detail.contains("gateway start"), "{gateway:?}");
    }

    #[test]
    fn launchd_neither_domain_queryable_propagates() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        {
            let mut world = fake.world.borrow_mut();
            world.gui_up = false;
            world.user_up = false;
        }
        let spec = spec(&fx.home, 18802);
        let error =
            launchd(&fake, &fx.agents, UID, &spec, INSTALL_START).expect_err("no domain answers");
        let text = error.to_string();
        assert!(text.contains(GUI) && text.contains(USER), "{text}");
        assert!(no_plists(&fx), "nothing written");
        assert!(!fx.home.join("logs").exists(), "nothing created");
        launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Status)
            .expect_err("status propagates too");
    }

    #[test]
    fn launchd_refused_bootstrap_keeps_definitions() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        fake.world.borrow_mut().refuse_bootstrap = true;
        let spec = spec(&fx.home, 18802);
        let error = launchd(&fake, &fx.agents, UID, &spec, INSTALL_START)
            .expect_err("a refused registration is surfaced");
        assert!(error.to_string().contains("bootstrap"), "{error}");
        assert!(files_present(&fx), "both definitions kept");
        let calls = fake.calls();
        let bootstraps: Vec<&String> = calls
            .iter()
            .filter(|call| call.contains("bootstrap"))
            .collect();
        assert_eq!(bootstraps.len(), 1, "no fallback attempt: {calls:#?}");
        assert!(bootstraps[0].contains(GUI), "{calls:#?}");
    }

    #[test]
    fn launchd_foreign_job_refuses_mutation() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        fake.register(GUI, GATEWAY, FOREIGN_PLIST, "running", Some(9));
        let spec = spec(&fx.home, 18802);
        let error = launchd(&fake, &fx.agents, UID, &spec, INSTALL_START)
            .expect_err("foreign job blocks install");
        assert!(error.to_string().contains(FOREIGN_PLIST), "{error}");
        assert!(no_plists(&fx));
        assert!(!fx.home.join("logs").exists());
        assert!(
            !fake
                .calls()
                .iter()
                .any(|call| call.contains("bootout") || call.contains("bootstrap")),
            "{:#?}",
            fake.calls()
        );
        let statuses =
            launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Status).expect("status");
        let gateway = status_of(&statuses, GATEWAY);
        assert!(
            gateway.detail.contains("another installation"),
            "{gateway:?}"
        );
        assert_eq!(gateway.enabled, None, "{gateway:?}");
    }

    #[test]
    fn launchd_force_replacement_boots_out_before_writing() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        let old = spec(&fx.home, 18802);
        launchd(&fake, &fx.agents, UID, &old, INSTALL_START).expect("install");

        let new = spec(&fx.home, 18812);
        fake.clear_calls();
        launchd(&fake, &fx.agents, UID, &new, INSTALL_START)
            .expect_err("a changed configuration needs force");
        assert!(
            !fake.calls().iter().any(|call| call.contains("bootout")),
            "refusal boots nothing out: {:#?}",
            fake.calls()
        );

        fake.clear_calls();
        let statuses = launchd(
            &fake,
            &fx.agents,
            UID,
            &new,
            ServiceAction::Install {
                force: true,
                start_now: true,
            },
        )
        .expect("force install");
        let calls = fake.calls();
        let out_gw = index(&calls, &format!("launchctl bootout {GUI}/{GATEWAY}"));
        let out_tui = index(&calls, &format!("launchctl bootout {GUI}/{TUI}"));
        let in_tui = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, TUI)),
        );
        let in_gw = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, GATEWAY)),
        );
        assert!(
            out_gw < out_tui && out_tui < in_tui && in_tui < in_gw,
            "{calls:#?}"
        );
        let at_bootout = fake.world.borrow().plist_at_bootout.clone();
        assert_eq!(at_bootout.len(), 1);
        assert!(
            at_bootout[0].contains("18802"),
            "old plist was live at bootout"
        );
        assert!(!at_bootout[0].contains("18812"));
        let written = fs::read_to_string(plist(&fx, GATEWAY)).expect("plist");
        assert!(written.contains("18812"));
        assert!(
            !calls.iter().any(|call| call.contains("enable")),
            "a reinstall keeps the user's enable flags: {calls:#?}"
        );
        assert!(status_of(&statuses, GATEWAY).running);
    }

    #[test]
    fn launchd_stop_and_restart_order() {
        let fx = fixture();
        let fake = FakeLaunchd::new();
        let spec = spec(&fx.home, 18802);
        launchd(&fake, &fx.agents, UID, &spec, INSTALL_START).expect("install");
        let first_pid = fake.job(GUI, GATEWAY).and_then(|job| job.pid);

        fake.clear_calls();
        launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Restart).expect("restart");
        let calls = fake.calls();
        let out_gw = index(&calls, &format!("launchctl bootout {GUI}/{GATEWAY}"));
        let out_tui = index(&calls, &format!("launchctl bootout {GUI}/{TUI}"));
        let in_tui = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, TUI)),
        );
        let in_gw = index(
            &calls,
            &format!("launchctl bootstrap {GUI} {}", plist_str(&fx, GATEWAY)),
        );
        assert!(
            out_gw < out_tui && out_tui < in_tui && in_tui < in_gw,
            "{calls:#?}"
        );
        assert_ne!(fake.job(GUI, GATEWAY).and_then(|job| job.pid), first_pid);

        fake.clear_calls();
        let statuses = launchd(&fake, &fx.agents, UID, &spec, ServiceAction::Stop).expect("stop");
        let calls = fake.calls();
        let out_gw = index(&calls, &format!("launchctl bootout {GUI}/{GATEWAY}"));
        let out_tui = index(&calls, &format!("launchctl bootout {GUI}/{TUI}"));
        assert!(out_gw < out_tui, "{calls:#?}");
        for timeout in fake.timeouts_of("launchctl bootout ") {
            assert_eq!(timeout, Duration::from_secs(90));
        }
        assert!(files_present(&fx), "stop keeps plists for the next login");
        for status in &statuses {
            assert!(status.installed && !status.running, "{status:?}");
        }
    }
}
