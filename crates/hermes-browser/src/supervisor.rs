//! CDP supervisor: spawn Chromium, discover its endpoint, reap it.
//!
//! Port of the Python launcher's core discipline (`browser/launcher.py`):
//!
//! * Chromium is launched with `--remote-debugging-port=0`, so the
//!   kernel/Chromium assigns the port — no port is ever hardcoded or
//!   raced for. The chosen port and browser path are read back from
//!   `<user-data-dir>/DevToolsActivePort`.
//! * The argv is a **fixed list** built here from typed spec fields.
//!   There is deliberately no raw-args / cmdline passthrough: callers
//!   choose `headed` and `incognito`, nothing else reaches the process.
//! * Shutdown is parent-first: SIGTERM, a grace window, then SIGKILL,
//!   always reaped through the owned [`ChildHandle`]. `Drop` makes the
//!   same best-effort attempt so a forgotten supervisor cannot leak a
//!   browser. Only pids behind owned handles are ever signalled —
//!   never name patterns (see [`crate::janitor`]).
//! * Malformed DevTools files, early exits and timeouts are typed
//!   errors, never panics; the child is terminated on every failure
//!   path after spawn.
//!
//! Process spawning sits behind the [`Launcher`] trait so tests drive
//! the whole lifecycle with a fake that records argv and writes a fake
//! DevTools file — live Chromium is not required. The production
//! launcher is [`StdLauncher`]; with the `live` feature,
//! [`crate::live::ChromiumoxideLauncher`] spawns through a
//! chromiumoxide `BrowserConfig` instead.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::error::{ReapOutcome, SupervisorError};
use crate::vault::DEVTOOLS_FILE;

/// Default startup deadline (Python: DEVTOOLS_ACTIVEPORT_TIMEOUT 30s).
pub const DEFAULT_LAUNCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Readiness poll interval (Python: 0.1s).
pub const POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Grace between SIGTERM and SIGKILL on shutdown (Python: 5s).
pub const DEFAULT_GRACE: Duration = Duration::from_secs(5);
/// Cap on DevToolsActivePort reads; a hostile plant cannot force a
/// huge allocation.
const MAX_DEVTOOLS_BYTES: u64 = 4096;

/// Fixed Chromium startup flags (Python `browser/launcher.py` parity):
/// no first-run UI, no background networking/component updates, no
/// default apps or sync, no Translate bubble. Packaged launches also
/// get `--password-store=basic` (and `--use-mock-keychain` on macOS)
/// so unattended launches never block on an OS keyring prompt.
pub const BASE_FLAGS: &[&str] = &[
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-background-networking",
    "--disable-component-update",
    "--disable-default-apps",
    "--disable-sync",
    "--disable-features=Translate",
];

/// Typed launch specification. Note the absence of any free-form args:
/// that is the fixed-arg-list guarantee, enforced by the type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    /// Chromium executable (resolved by the caller; never a shell line).
    pub executable: PathBuf,
    /// Per-session user-data dir (resolve via [`crate::ProfileVault`]).
    pub user_data_dir: PathBuf,
    /// Headed launch (needs a display; default headless).
    pub headed: bool,
    /// Ephemeral/incognito launch flag.
    pub incognito: bool,
}

impl LaunchSpec {
    pub fn new(
        executable: impl AsRef<Path>,
        user_data_dir: impl AsRef<Path>,
    ) -> Result<Self, SupervisorError> {
        let executable = executable.as_ref().to_path_buf();
        if executable.as_os_str().is_empty() || executable.file_name().is_none() {
            return Err(SupervisorError::InvalidSpec(
                "executable must name a program".into(),
            ));
        }
        let user_data_dir = user_data_dir.as_ref().to_path_buf();
        if user_data_dir.as_os_str().is_empty() {
            return Err(SupervisorError::InvalidSpec(
                "user_data_dir must not be empty".into(),
            ));
        }
        Ok(Self {
            executable,
            user_data_dir,
            headed: false,
            incognito: false,
        })
    }

    pub fn headed(mut self, headed: bool) -> Self {
        self.headed = headed;
        self
    }

    pub fn incognito(mut self, incognito: bool) -> Self {
        self.incognito = incognito;
        self
    }
}

/// Build the fixed argv for `spec` (argv[0] is the executable).
/// `--remote-debugging-port=0` is always present: Chromium picks the
/// port and reports it through DevToolsActivePort.
pub fn build_argv(spec: &LaunchSpec) -> Vec<String> {
    let mut argv: Vec<String> = vec![
        spec.executable.display().to_string(),
        "--remote-debugging-port=0".to_owned(),
        "--remote-debugging-address=127.0.0.1".to_owned(),
        format!("--user-data-dir={}", spec.user_data_dir.display()),
    ];
    argv.extend(BASE_FLAGS.iter().map(|f| (*f).to_owned()));
    argv.push("--password-store=basic".to_owned());
    #[cfg(target_os = "macos")]
    argv.push("--use-mock-keychain".to_owned());
    if !spec.headed {
        argv.push("--headless=new".to_owned());
    }
    if spec.incognito {
        argv.push("--incognito".to_owned());
    }
    argv.push("about:blank".to_owned());
    argv
}

/// CDP endpoint discovered from DevToolsActivePort. The port is
/// whatever Chromium chose for `--remote-debugging-port=0`; it is
/// never configured by this crate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CdpEndpoint {
    pub port: u16,
    /// `/devtools/browser/<id>` path from line 2 of the file.
    pub browser_path: String,
}

impl CdpEndpoint {
    /// `http://127.0.0.1:<port>` (the /json/version base).
    pub fn http_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
    /// `ws://127.0.0.1:<port><browser_path>` for CDP attach.
    pub fn ws_url(&self) -> String {
        format!("ws://127.0.0.1:{}{}", self.port, self.browser_path)
    }
}

/// Parse DevToolsActivePort content: line 1 port, line 2
/// `/devtools/browser/<id>`. Tolerates a BOM and CRLF (Python reads
/// with `utf-8-sig`). Error messages carry reasons only, never content.
pub fn parse_devtools_active_port(content: &str) -> Result<CdpEndpoint, SupervisorError> {
    let invalid = |reason: &str| SupervisorError::InvalidDevToolsFile(reason.to_owned());
    let text = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut lines = text.lines();
    let port_line = lines.next().ok_or_else(|| invalid("file is empty"))?.trim();
    let path_line = lines
        .next()
        .ok_or_else(|| invalid("missing browser path line"))?
        .trim();
    if port_line.is_empty() || !port_line.bytes().all(|b| b.is_ascii_digit()) {
        return Err(invalid("port line is not numeric"));
    }
    let port_u32: u32 = port_line
        .parse()
        .map_err(|_| invalid("port line is not numeric"))?;
    if port_u32 == 0 || port_u32 > u16::MAX as u32 {
        return Err(invalid("port is out of range"));
    }
    let id = path_line
        .strip_prefix("/devtools/browser/")
        .ok_or_else(|| invalid("browser path has an unexpected prefix"))?;
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err(invalid("browser id contains unexpected characters"));
    }
    Ok(CdpEndpoint {
        port: port_u32 as u16,
        browser_path: path_line.to_owned(),
    })
}

/// Read `<dir>/DevToolsActivePort` bounded. `None` = file absent yet;
/// `Some(Err(_))` = present but unreadable/malformed.
pub fn read_devtools_port(user_data_dir: &Path) -> Option<Result<CdpEndpoint, SupervisorError>> {
    let path = user_data_dir.join(DEVTOOLS_FILE);
    let file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            return Some(Err(SupervisorError::ReadDevToolsFile(format!(
                "open failed: {e}"
            ))));
        }
    };
    let mut content = String::new();
    match file.take(MAX_DEVTOOLS_BYTES).read_to_string(&mut content) {
        Ok(_) => Some(parse_devtools_active_port(&content)),
        Err(e) => Some(Err(SupervisorError::ReadDevToolsFile(format!(
            "read failed: {e}"
        )))),
    }
}

/// An owned child process. Implementations must only ever signal the
/// pid of the child they own; while the handle is unreaped that pid
/// cannot have been recycled, which is what makes signalling safe.
pub trait ChildHandle: Send {
    fn pid(&self) -> u32;
    /// `Ok(Some(status))` once exited (still to be reaped via wait),
    /// `Ok(None)` while running.
    fn try_wait(&mut self) -> Result<Option<i32>, SupervisorError>;
    /// Polite termination request (SIGTERM on Unix).
    fn terminate(&mut self) -> Result<(), SupervisorError>;
    /// Force kill (SIGKILL on Unix).
    fn kill(&mut self) -> Result<(), SupervisorError>;
    /// Reap and return the exit status code (or -1 if signalled).
    fn wait(&mut self) -> Result<i32, SupervisorError>;
}

fn status_code(status: ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

/// [`ChildHandle`] over a real `std::process::Child`.
pub struct StdChildHandle {
    child: Child,
}

impl StdChildHandle {
    pub fn new(child: Child) -> Self {
        Self { child }
    }

    /// Wrap an existing child (e.g. chromiumoxide's async-process
    /// child inner handle) without taking ownership of spawning.
    pub fn from_child(child: Child) -> Self {
        Self { child }
    }
}

impl ChildHandle for StdChildHandle {
    fn pid(&self) -> u32 {
        self.child.id()
    }

    fn try_wait(&mut self) -> Result<Option<i32>, SupervisorError> {
        self.child
            .try_wait()
            .map(|opt| opt.map(status_code))
            .map_err(|e| SupervisorError::Wait(format!("try_wait failed: {e}")))
    }

    fn terminate(&mut self) -> Result<(), SupervisorError> {
        #[cfg(unix)]
        {
            signal_pid(self.child.id(), SignalKind::Term)
        }
        #[cfg(not(unix))]
        {
            // No SIGTERM on Windows: terminate == kill.
            self.child.kill().map_err(|e| SupervisorError::Signal {
                pid: self.child.id(),
                source: e,
            })
        }
    }

    fn kill(&mut self) -> Result<(), SupervisorError> {
        #[cfg(unix)]
        {
            signal_pid(self.child.id(), SignalKind::Kill)
        }
        #[cfg(not(unix))]
        {
            self.child.kill().map_err(|e| SupervisorError::Signal {
                pid: self.child.id(),
                source: e,
            })
        }
    }

    fn wait(&mut self) -> Result<i32, SupervisorError> {
        self.child
            .wait()
            .map(status_code)
            .map_err(|e| SupervisorError::Wait(format!("wait failed: {e}")))
    }
}

#[cfg(unix)]
#[derive(Clone, Copy)]
enum SignalKind {
    Term,
    Kill,
}

/// Signal a pid we own through a Child handle. ESRCH (already gone)
/// is success; anything else is a typed error.
#[cfg(unix)]
fn signal_pid(pid: u32, kind: SignalKind) -> Result<(), SupervisorError> {
    let sig = match kind {
        SignalKind::Term => libc::SIGTERM,
        SignalKind::Kill => libc::SIGKILL,
    };
    // SAFETY: pid comes from our own Child handle and is signalled
    // only while that handle is unreaped, so it still names our
    // child. No other pid source exists in this crate.
    let rc = unsafe { libc::kill(pid as libc::pid_t, sig) };
    if rc == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::ESRCH) {
        return Ok(());
    }
    Err(SupervisorError::Signal { pid, source: err })
}

/// Signal an owned pid (SIGTERM when `term`, else SIGKILL). Used by
/// the `live` feature's tokio-child handle, which has no std Child.
#[cfg(all(unix, feature = "live"))]
pub(crate) fn signal_owned_pid(pid: u32, term: bool) -> Result<(), SupervisorError> {
    signal_pid(
        pid,
        if term {
            SignalKind::Term
        } else {
            SignalKind::Kill
        },
    )
}

/// Spawn seam. Production: [`StdLauncher`]. Tests: a fake recording
/// argv and writing a fake DevTools file. The `live` feature adds
/// [`crate::live::ChromiumoxideLauncher`].
pub trait Launcher: Send + Sync {
    fn spawn(
        &self,
        spec: &LaunchSpec,
        argv: &[String],
    ) -> Result<Box<dyn ChildHandle>, SupervisorError>;
}

/// Production launcher: spawn the fixed argv directly, with
/// stdin/stdout closed and stderr appended to
/// `<user_data_dir>/hermes-chromium.log` (Python parity). On
/// non-Unix targets `terminate` degrades to `kill` — only the Child
/// handle path is available there; see crate docs.
#[derive(Debug, Default)]
pub struct StdLauncher;

impl Launcher for StdLauncher {
    fn spawn(
        &self,
        spec: &LaunchSpec,
        argv: &[String],
    ) -> Result<Box<dyn ChildHandle>, SupervisorError> {
        let Some((program, rest)) = argv.split_first() else {
            return Err(SupervisorError::InvalidSpec("empty argv".into()));
        };
        let stderr: Stdio = match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(spec.user_data_dir.join(crate::vault::CHROMIUM_LOG))
        {
            Ok(file) => Stdio::from(file),
            Err(_) => Stdio::null(),
        };
        let child = Command::new(program)
            .args(rest)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr)
            .spawn()
            .map_err(|e| SupervisorError::Spawn(format!("spawn failed: {e}")))?;
        Ok(Box::new(StdChildHandle::new(child)))
    }
}

/// SIGTERM → grace poll → SIGKILL → reap. Shared by supervisor
/// shutdown and the janitor's ladder.
pub(crate) fn terminate_and_reap(
    child: &mut dyn ChildHandle,
    grace: Duration,
) -> Result<ReapOutcome, SupervisorError> {
    if let Some(code) = child.try_wait()? {
        let _ = child.wait();
        return Ok(ReapOutcome::AlreadyExited(code));
    }
    child.terminate()?;
    let deadline = Instant::now() + grace;
    loop {
        if child.try_wait()?.is_some() {
            let _ = child.wait();
            return Ok(ReapOutcome::Terminated);
        }
        if Instant::now() >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(Duration::from_millis(20).min(remaining));
    }
    child.kill()?;
    let code = child.wait()?;
    let _ = code;
    Ok(ReapOutcome::Killed)
}

/// A running Chromium owned by this process.
pub struct Supervisor {
    child: Option<Box<dyn ChildHandle>>,
    user_data_dir: PathBuf,
    endpoint: CdpEndpoint,
    grace: Duration,
}

impl Supervisor {
    /// Spawn via `launcher`, then poll DevToolsActivePort until the
    /// endpoint appears, the child exits, or `timeout` passes. Every
    /// failure path after spawn terminates and reaps the child.
    pub fn launch(
        spec: &LaunchSpec,
        launcher: &dyn Launcher,
        timeout: Duration,
    ) -> Result<Self, SupervisorError> {
        let argv = build_argv(spec);
        std::fs::create_dir_all(&spec.user_data_dir).map_err(|source| {
            SupervisorError::CreateUserDataDir {
                path: spec.user_data_dir.clone(),
                source,
            }
        })?;
        // A stale file from a previous run must not satisfy readiness.
        let devtools_path = spec.user_data_dir.join(DEVTOOLS_FILE);
        match std::fs::remove_file(&devtools_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {}
        }
        let mut child = launcher.spawn(spec, &argv)?;
        let deadline = Instant::now() + timeout;
        let endpoint = loop {
            match read_devtools_port(&spec.user_data_dir) {
                Some(Ok(endpoint)) => break endpoint,
                Some(Err(e)) => {
                    let _ = terminate_and_reap(child.as_mut(), DEFAULT_GRACE);
                    return Err(e);
                }
                None => {}
            }
            if let Some(code) = child.try_wait()? {
                let _ = child.wait();
                return Err(SupervisorError::ChildExited(code));
            }
            if Instant::now() >= deadline {
                let _ = terminate_and_reap(child.as_mut(), DEFAULT_GRACE);
                return Err(SupervisorError::LaunchTimeout);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            std::thread::sleep(POLL_INTERVAL.min(remaining));
        };
        Ok(Self {
            child: Some(child),
            user_data_dir: spec.user_data_dir.clone(),
            endpoint,
            grace: DEFAULT_GRACE,
        })
    }

    /// PID of the owned Chromium process.
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(|c| c.pid())
    }

    /// Discovered CDP endpoint (port chosen by Chromium via port 0).
    pub fn endpoint(&self) -> &CdpEndpoint {
        &self.endpoint
    }

    pub fn user_data_dir(&self) -> &Path {
        &self.user_data_dir
    }

    /// Graceful shutdown: SIGTERM, grace window, SIGKILL, reap.
    /// Returns the reap outcome; the child is always reaped.
    pub fn shutdown(mut self) -> Result<ReapOutcome, SupervisorError> {
        match self.child.take() {
            Some(mut child) => terminate_and_reap(child.as_mut(), self.grace),
            None => Ok(ReapOutcome::AlreadyExited(0)),
        }
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            // Best-effort bounded reap; never panic, never hang long.
            let _ = terminate_and_reap(child.as_mut(), Duration::from_secs(2));
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::sync::Mutex;

    /// What a [`FakeLauncher`] recorded about one spawn.
    #[derive(Debug, Default)]
    pub struct SpawnRecord {
        pub argv: Vec<String>,
        pub user_data_dir: PathBuf,
        pub terminated: bool,
        pub killed: bool,
        pub waited: bool,
    }

    /// Scriptable fake child: runs until terminated/killed (or exits
    /// immediately when `exit_code` is set). Never signals real pids.
    pub struct FakeChildHandle {
        pid: u32,
        exit_code: Option<i32>,
        sigterm_exits: bool,
        pub record: std::sync::Arc<Mutex<SpawnRecord>>,
    }

    impl FakeChildHandle {
        pub fn new(
            pid: u32,
            exit_code: Option<i32>,
            sigterm_exits: bool,
            record: std::sync::Arc<Mutex<SpawnRecord>>,
        ) -> Self {
            Self {
                pid,
                exit_code,
                sigterm_exits,
                record,
            }
        }
    }

    impl ChildHandle for FakeChildHandle {
        fn pid(&self) -> u32 {
            self.pid
        }
        fn try_wait(&mut self) -> Result<Option<i32>, SupervisorError> {
            Ok(self.exit_code)
        }
        fn terminate(&mut self) -> Result<(), SupervisorError> {
            self.record.lock().unwrap().terminated = true;
            if self.sigterm_exits && self.exit_code.is_none() {
                self.exit_code = Some(0);
            }
            Ok(())
        }
        fn kill(&mut self) -> Result<(), SupervisorError> {
            self.record.lock().unwrap().killed = true;
            if self.exit_code.is_none() {
                self.exit_code = Some(-9);
            }
            Ok(())
        }
        fn wait(&mut self) -> Result<i32, SupervisorError> {
            self.record.lock().unwrap().waited = true;
            Ok(self.exit_code.unwrap_or(0))
        }
    }

    /// Fake launcher: records argv, optionally writes a DevTools file
    /// (valid, malformed, or none) into the spec's user-data dir, and
    /// hands out a [`FakeChildHandle`].
    pub struct FakeLauncher {
        pub record: std::sync::Arc<Mutex<SpawnRecord>>,
        pub pid: u32,
        pub exit_code: Option<i32>,
        pub sigterm_exits: bool,
        pub devtools_content: Option<String>,
    }

    impl FakeLauncher {
        pub fn new() -> Self {
            Self {
                record: std::sync::Arc::new(Mutex::new(SpawnRecord::default())),
                pid: 424242,
                exit_code: None,
                sigterm_exits: true,
                devtools_content: None,
            }
        }
        pub fn with_devtools(content: &str) -> Self {
            Self {
                devtools_content: Some(content.to_owned()),
                ..Self::new()
            }
        }
    }

    impl Launcher for FakeLauncher {
        fn spawn(
            &self,
            spec: &LaunchSpec,
            argv: &[String],
        ) -> Result<Box<dyn ChildHandle>, SupervisorError> {
            {
                let mut rec = self.record.lock().unwrap();
                rec.argv = argv.to_vec();
                rec.user_data_dir = spec.user_data_dir.clone();
            }
            if let Some(content) = &self.devtools_content {
                let _ = std::fs::write(spec.user_data_dir.join(DEVTOOLS_FILE), content);
            }
            Ok(Box::new(FakeChildHandle::new(
                self.pid,
                self.exit_code,
                self.sigterm_exits,
                self.record.clone(),
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    // Chromium-assigned port stand-in for fake DevTools files. This is
    // simulated output of --remote-debugging-port=0, not a bound port.
    const FAKE_PORT: &str = "51234";
    const FAKE_ID: &str = "ABCDEF0123456789ABCDEF0123456789";

    fn spec_in(dir: &Path) -> LaunchSpec {
        LaunchSpec::new("/fake/chromium", dir).unwrap()
    }

    #[test]
    fn argv_is_fixed_and_uses_port_zero() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec_in(tmp.path());
        let argv = build_argv(&spec);
        assert_eq!(argv[0], "/fake/chromium");
        assert!(
            argv.iter().any(|a| a == "--remote-debugging-port=0"),
            "{argv:?}"
        );
        assert!(
            argv.iter()
                .any(|a| a == "--remote-debugging-address=127.0.0.1"),
            "{argv:?}"
        );
        assert!(
            argv.iter()
                .any(|a| a == &format!("--user-data-dir={}", tmp.path().display())),
            "{argv:?}"
        );
        assert!(argv.iter().any(|a| a == "--headless=new"));
        assert!(argv.iter().any(|a| a == "--disable-features=Translate"));
        assert_eq!(argv.last().map(String::as_str), Some("about:blank"));
        // No second user-data-dir / port override can sneak in: spec
        // fields are the only inputs.
        let headed = spec_in(tmp.path()).headed(true).incognito(true);
        let argv2 = build_argv(&headed);
        assert!(!argv2.iter().any(|a| a == "--headless=new"));
        assert!(argv2.iter().any(|a| a == "--incognito"));
        assert_eq!(
            argv2
                .iter()
                .filter(|a| a.starts_with("--user-data-dir="))
                .count(),
            1
        );
        assert_eq!(
            argv2
                .iter()
                .filter(|a| a.starts_with("--remote-debugging-port="))
                .count(),
            1
        );
    }

    #[test]
    fn invalid_specs_are_refused() {
        assert!(LaunchSpec::new("", "/tmp/x").is_err());
        assert!(LaunchSpec::new("/fake/chromium", "").is_err());
    }

    #[test]
    fn parse_devtools_file_matrix() {
        let ok = parse_devtools_active_port(&format!("{FAKE_PORT}\n/devtools/browser/{FAKE_ID}\n"))
            .unwrap();
        assert_eq!(ok.port, 51234);
        assert_eq!(ok.http_url(), "http://127.0.0.1:51234");
        assert_eq!(
            ok.ws_url(),
            format!("ws://127.0.0.1:51234/devtools/browser/{FAKE_ID}")
        );
        // BOM + CRLF tolerated (Python reads utf-8-sig).
        let bom = format!("\u{feff}{FAKE_PORT}\r\n/devtools/browser/{FAKE_ID}\r\n");
        assert!(parse_devtools_active_port(&bom).is_ok());
        for bad in [
            "",
            "notaport\n/devtools/browser/x\n",
            "0\n/devtools/browser/x\n",
            "99999\n/devtools/browser/x\n",
            "-1\n/devtools/browser/x\n",
            &format!("{FAKE_PORT}\n"),
            &format!("{FAKE_PORT}\n/page/x\n"),
            &format!("{FAKE_PORT}\n/devtools/browser/\n"),
            &format!("{FAKE_PORT}\n/devtools/browser/a b\n"),
            &format!("{FAKE_PORT}\n/devtools/browser/a/b\n"),
        ] {
            assert!(
                parse_devtools_active_port(bad).is_err(),
                "must refuse {bad:?}"
            );
        }
    }

    #[test]
    fn launch_attaches_via_devtools_file_and_shutdown_reaps() {
        let tmp = tempfile::tempdir().unwrap();
        let fake =
            FakeLauncher::with_devtools(&format!("{FAKE_PORT}\n/devtools/browser/{FAKE_ID}\n"));
        let sup = Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_secs(5)).unwrap();
        assert_eq!(sup.pid(), Some(424242));
        assert_eq!(sup.endpoint().port, 51234);
        {
            let rec = fake.record.lock().unwrap();
            assert!(rec.argv.iter().any(|a| a == "--remote-debugging-port=0"));
            assert!(!rec.terminated && !rec.killed);
        }
        let outcome = sup.shutdown().unwrap();
        assert_eq!(outcome, ReapOutcome::Terminated);
        let rec = fake.record.lock().unwrap();
        assert!(rec.terminated && rec.waited && !rec.killed);
    }

    #[test]
    fn launch_timeout_terminates_child() {
        let tmp = tempfile::tempdir().unwrap();
        let fake = FakeLauncher::new(); // never writes DevTools file
        let err = Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_millis(150))
            .err()
            .expect("must time out");
        assert!(matches!(err, SupervisorError::LaunchTimeout), "{err:?}");
        let rec = fake.record.lock().unwrap();
        assert!(rec.terminated && rec.waited);
    }

    #[test]
    fn early_exit_is_reported_and_reaped() {
        let tmp = tempfile::tempdir().unwrap();
        let mut fake = FakeLauncher::new();
        fake.exit_code = Some(3);
        let err = Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_secs(5))
            .err()
            .expect("must fail");
        assert!(matches!(err, SupervisorError::ChildExited(3)), "{err:?}");
        assert!(fake.record.lock().unwrap().waited);
    }

    #[test]
    fn malformed_devtools_file_fails_without_panic() {
        let tmp = tempfile::tempdir().unwrap();
        let fake = FakeLauncher::with_devtools("garbage\nnonsense\n");
        let err = Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_secs(5))
            .err()
            .expect("must fail");
        assert!(
            matches!(err, SupervisorError::InvalidDevToolsFile(_)),
            "{err:?}"
        );
        let rec = fake.record.lock().unwrap();
        assert!(
            rec.terminated && rec.waited,
            "child must be reaped: {rec:?}"
        );
    }

    #[test]
    fn shutdown_escalates_to_kill_when_sigterm_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        let mut fake =
            FakeLauncher::with_devtools(&format!("{FAKE_PORT}\n/devtools/browser/{FAKE_ID}\n"));
        fake.sigterm_exits = false;
        let mut sup =
            Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_secs(5)).unwrap();
        sup.grace = Duration::from_millis(120);
        assert_eq!(sup.shutdown().unwrap(), ReapOutcome::Killed);
        let rec = fake.record.lock().unwrap();
        assert!(rec.terminated && rec.killed && rec.waited, "{rec:?}");
    }

    #[test]
    fn drop_reaps_child() {
        let tmp = tempfile::tempdir().unwrap();
        let fake =
            FakeLauncher::with_devtools(&format!("{FAKE_PORT}\n/devtools/browser/{FAKE_ID}\n"));
        let sup = Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_secs(5)).unwrap();
        drop(sup);
        let rec = fake.record.lock().unwrap();
        assert!(rec.terminated && rec.waited, "drop must reap: {rec:?}");
    }

    #[test]
    fn stale_devtools_file_does_not_satisfy_launch() {
        let tmp = tempfile::tempdir().unwrap();
        // Pre-plant a stale file; fake writes none, so launch must time
        // out rather than attach to the corpse's endpoint.
        std::fs::write(
            tmp.path().join(DEVTOOLS_FILE),
            format!("{FAKE_PORT}\n/devtools/browser/{FAKE_ID}\n"),
        )
        .unwrap();
        let fake = FakeLauncher::new();
        let err = Supervisor::launch(&spec_in(tmp.path()), &fake, Duration::from_millis(150))
            .err()
            .expect("stale file must not satisfy");
        assert!(matches!(err, SupervisorError::LaunchTimeout), "{err:?}");
    }
}
