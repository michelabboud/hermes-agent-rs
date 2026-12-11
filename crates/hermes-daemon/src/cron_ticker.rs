//! Cron ticker: drives REAL agent turns for due jobs on a 60 s
//! cadence, per profile, until shutdown.
//!
//! Each cycle re-enumerates profiles under the effective root
//! (new profiles pick up on the next cycle), skips profiles with
//! no `cron.db`, and ticks each remaining profile through
//! [`hermes_cron::AgentCronRunner`] with the production
//! [`DaemonCronTurnPort`]: skill preload + tiered prompt scan
//! before any claim, a real deny-prompt-gated turn in session
//! `cron-{job}-{attempt}`, local output saved under
//! `<home>/cron/output/<job>/<ts>.md`. A corrupt `cron.db` or a
//! missing provider key skips only that profile (warned once per
//! home per process); missing keys burn no attempts because the
//! port preflight runs before any claim.
//!
//! Python-live diversion: [`effective_home`] applies the same
//! rule as the CLI before anything opens a database — a home
//! resolving onto `~/.hermes` diverts to the sibling
//! `~/.hermes-rs`; ambiguous diversion refuses ticking entirely
//! (the caller logs a startup warning and serves without a
//! ticker) rather than ever opening the Python DB.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_cron::{AgentCronRunner, CronTurnPort, Job as CronJob, TICK_INTERVAL_SECS};
use jiff::ZonedDateTime as Zoned;

use crate::ShutdownReceiver;

/// One enumerated profile home for a tick cycle.
#[derive(Debug, Clone)]
pub struct ProfileInfo {
    pub name: String,
    pub home: PathBuf,
    pub root: PathBuf,
    /// Python-live root to read model/.env/skills config from
    /// (default profile only, when diverted); never opened as a DB.
    pub python_root: Option<PathBuf>,
}

impl ProfileInfo {
    /// Skills roots in preload order (profile, effective root,
    /// Python root when diverted), deduplicated — mirroring the
    /// CLI's chat-context roots.
    pub fn skills_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.home.join("skills"), self.root.join("skills")];
        if let Some(python_root) = &self.python_root {
            roots.push(python_root.join("skills"));
        }
        roots.dedup();
        roots
    }
}

/// Enumerate `default` plus every valid named profile directory
/// under `<root>/profiles/`, sorted by name (dashboard parity).
pub fn enumerate_profiles(root: &Path, python_root: Option<&Path>) -> Vec<ProfileInfo> {
    let mut profiles = vec![ProfileInfo {
        name: "default".to_owned(),
        home: root.to_path_buf(),
        root: root.to_path_buf(),
        python_root: python_root.map(Path::to_path_buf),
    }];
    if let Ok(entries) = std::fs::read_dir(root.join("profiles")) {
        let mut names: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|name| hermes_home::validate_profile_name(name).is_ok())
            .collect();
        names.sort();
        for name in names {
            profiles.push(ProfileInfo {
                home: root.join("profiles").join(&name),
                name,
                root: root.to_path_buf(),
                python_root: None,
            });
        }
    }
    profiles
}

/// Whether `path` has the Python-live shape (a `.hermes`
/// component immediately followed by `state.db`), mirroring the
/// CLI/store guard.
fn is_python_live_shape(path: &Path) -> bool {
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        if component.as_os_str() == ".hermes"
            && let Some(next) = components.next()
            && next.as_os_str() == "state.db"
        {
            return true;
        }
    }
    false
}

/// Resolve the effective Rust home for the daemon: divert a
/// Python-live home to the sibling `.hermes-rs` root (returning
/// both), pass Rust-owned homes through untouched, and refuse
/// when diversion is ambiguous (no parent to derive the sibling
/// from, or the sibling would be the home itself).
pub fn effective_home(home: &Path) -> Result<(PathBuf, Option<PathBuf>), String> {
    if !is_python_live_shape(&home.join("state.db")) {
        return Ok((home.to_path_buf(), None));
    }
    let Some(parent) = home.parent() else {
        return Err(format!(
            "refusing to open Python live database at {} and cannot derive a Rust-owned sibling home",
            home.join("state.db").display()
        ));
    };
    let diverted = parent.join(".hermes-rs");
    if diverted == home {
        return Err(format!(
            "refusing to open Python live database at {} (diversion would not change the home)",
            home.join("state.db").display()
        ));
    }
    Ok((diverted, Some(home.to_path_buf())))
}

/// Production [`CronTurnPort`]: assembly via the shared
/// extracted skill-preload + tiered scan, turns via the shared
/// extracted one-turn runner (real transport, core registry,
/// deny-prompt gate). Holds the profile map for the cycle it
/// was built in; unknown homes fall back to a minimal info
/// derived from the path itself.
pub struct DaemonCronTurnPort {
    profiles: HashMap<PathBuf, ProfileInfo>,
}

impl DaemonCronTurnPort {
    pub fn new(root: &Path, python_root: Option<&Path>) -> Self {
        let profiles = enumerate_profiles(root, python_root)
            .into_iter()
            .map(|info| (info.home.clone(), info))
            .collect();
        Self { profiles }
    }

    fn info_for(&self, home: &Path) -> ProfileInfo {
        if let Some(info) = self.profiles.get(home) {
            return info.clone();
        }
        let name = home
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| "default".to_owned());
        ProfileInfo {
            name,
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }
}

#[async_trait::async_trait]
impl CronTurnPort for DaemonCronTurnPort {
    async fn assemble(
        &self,
        home: &Path,
        job: &CronJob,
        extra_prompt: Option<&str>,
    ) -> Result<String, String> {
        let info = self.info_for(home);
        let assembled = hermes_agent::turn_factory::assemble_cron_prompt(
            job,
            &info.skills_roots(),
            extra_prompt,
        )?;
        hermes_cron::scan_assembled_cron_prompt(&assembled, !job.skills.is_empty())
    }

    async fn run_turn(
        &self,
        home: &Path,
        session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        let info = self.info_for(home);
        hermes_agent::turn_factory::run_cron_turn(
            &info.home,
            &info.name,
            info.python_root.as_deref(),
            &info.skills_roots(),
            session_id,
            prompt,
        )
        .await
    }

    async fn preflight(&self, home: &Path) -> Result<(), String> {
        let info = self.info_for(home);
        hermes_agent::turn_factory::cron_preflight(&info.home, info.python_root.as_deref())
    }
}

/// Build the production port over a fresh profile enumeration.
pub fn production_port(root: &Path, python_root: Option<&Path>) -> Arc<dyn CronTurnPort> {
    Arc::new(DaemonCronTurnPort::new(root, python_root))
}

/// The 60 s ticker over every profile under one effective root.
pub struct CronTicker {
    root: PathBuf,
    python_root: Option<PathBuf>,
    /// Injected port (tests); `None` rebuilds the production
    /// port per cycle so new profiles resolve skills roots.
    port_override: Option<Arc<dyn CronTurnPort>>,
    runner_owner: String,
    /// Homes already warned about in this process (missing key
    /// or corrupt store): one line per home, never per cycle.
    warned: HashSet<PathBuf>,
}

impl CronTicker {
    /// Production ticker (real agent-turn port, rebuilt per cycle).
    pub fn production(root: PathBuf, python_root: Option<PathBuf>) -> Self {
        Self {
            root,
            python_root,
            port_override: None,
            runner_owner: format!("hermes-cron-ticker-{}", std::process::id()),
            warned: HashSet::new(),
        }
    }

    /// Ticker over an injected port (tests with a fake turn port).
    pub fn with_port(
        root: PathBuf,
        python_root: Option<PathBuf>,
        port: Arc<dyn CronTurnPort>,
    ) -> Self {
        Self {
            root,
            python_root,
            port_override: Some(port),
            runner_owner: "hermes-cron-ticker-test".to_owned(),
            warned: HashSet::new(),
        }
    }

    fn port(&self) -> Arc<dyn CronTurnPort> {
        match &self.port_override {
            Some(port) => port.clone(),
            None => production_port(&self.root, self.python_root.as_deref()),
        }
    }

    fn warn_once(&mut self, home: &Path, message: &str) {
        if self.warned.insert(home.to_path_buf()) {
            eprintln!(
                "hermes-agent gateway: warning: cron ticker: profile {} skipped: {}",
                home.display(),
                message
            );
        }
    }

    /// One tick cycle at `now`: re-enumerate profiles, preflight
    /// each (missing key skips the profile, no attempts burned),
    /// tick each remaining profile. Returns names of profiles
    /// ticked successfully. A corrupt store or any per-profile
    /// failure skips only that profile.
    pub async fn tick_cycle_at(&mut self, now: &Zoned) -> Vec<String> {
        let port = self.port();
        let runner = AgentCronRunner::new(port.clone(), self.runner_owner.clone());
        let mut ticked = Vec::new();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            let db = info.home.join("cron.db");
            if !db.exists() {
                continue;
            }
            if let Err(error) = port.preflight(&info.home).await {
                self.warn_once(&info.home, &error);
                continue;
            }
            match runner.tick_profile(&info.home, now).await {
                Ok(fired) => {
                    for due in &fired {
                        eprintln!(
                            "hermes-agent gateway: cron: profile={} job={} outcome={:?}",
                            info.name, due.job.id, due.outcome
                        );
                    }
                    ticked.push(info.name);
                }
                Err(error) => {
                    self.warn_once(&info.home, &error.to_string());
                }
            }
        }
        ticked
    }

    /// Tick forever on the 60 s cadence until shutdown flips.
    pub async fn run(mut self, mut shutdown_rx: ShutdownReceiver) {
        loop {
            self.tick_cycle_at(&Zoned::now()).await;
            tokio::select! {
                _ = shutdown_rx.wait_for(|v| *v) => break,
                _ = tokio::time::sleep(std::time::Duration::from_secs(TICK_INTERVAL_SECS)) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_cron::{CronStore, NewJob, Schedule};
    use jiff::{Timestamp, tz::TimeZone};
    use std::sync::Mutex;

    fn at(secs: i64) -> Zoned {
        Timestamp::new(secs, 0)
            .unwrap()
            .to_zoned_datetime(TimeZone::UTC)
    }

    const T0: i64 = 1_767_225_600;

    struct FakePort {
        preflight_error: Option<String>,
        turns: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl CronTurnPort for FakePort {
        async fn preflight(&self, _home: &Path) -> Result<(), String> {
            match &self.preflight_error {
                Some(e) => Err(e.clone()),
                None => Ok(()),
            }
        }
        async fn assemble(
            &self,
            _home: &Path,
            job: &CronJob,
            _extra: Option<&str>,
        ) -> Result<String, String> {
            Ok(job.payload.clone())
        }
        async fn run_turn(
            &self,
            _home: &Path,
            session_id: &str,
            _prompt: &str,
        ) -> Result<String, String> {
            self.turns.lock().unwrap().push(session_id.to_owned());
            Ok("ticker output".to_owned())
        }
    }

    fn seed_due_job(home: &Path) -> String {
        std::fs::create_dir_all(home).unwrap();
        let store = CronStore::open(&home.join("cron.db")).unwrap();
        store
            .create_job(
                &NewJob::prompt(Schedule::interval(60).unwrap(), "due job"),
                &at(T0),
            )
            .unwrap()
            .id
    }

    #[test]
    fn effective_home_diverts_python_live_and_passes_rust_owned() {
        let (home, python) = effective_home(Path::new("/home/u/.hermes")).unwrap();
        assert_eq!(home, PathBuf::from("/home/u/.hermes-rs"));
        assert_eq!(python.as_deref(), Some(Path::new("/home/u/.hermes")));
        let (home, python) = effective_home(Path::new("/home/u/.hermes-rs")).unwrap();
        assert_eq!(home, PathBuf::from("/home/u/.hermes-rs"));
        assert_eq!(python, None);
        let (home, python) = effective_home(Path::new("/tmp/custom-root")).unwrap();
        assert_eq!(home, PathBuf::from("/tmp/custom-root"));
        assert_eq!(python, None);
    }

    #[tokio::test]
    async fn tick_cycle_skips_corrupt_profile_and_ticks_the_other() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let good = seed_due_job(&root);
        let bad_home = root.join("profiles").join("bad");
        std::fs::create_dir_all(&bad_home).unwrap();
        std::fs::write(bad_home.join("cron.db"), b"not a sqlite database").unwrap();
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        let ticked = ticker.tick_cycle_at(&at(T0 + 3600)).await;
        assert_eq!(ticked, vec!["default".to_owned()]);
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        let attempts = store.list_attempts(&good).unwrap();
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].status, "delivered");
        let out = root
            .join("cron/output")
            .join(&good)
            .join(format!("{}.md", T0 + 3600));
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "ticker output");
    }

    #[tokio::test]
    async fn tick_cycle_missing_key_skips_profile_without_burning_attempts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let job_id = seed_due_job(&root);
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: Some("no LLM API key configured".into()),
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        for _ in 0..2 {
            assert!(ticker.tick_cycle_at(&at(T0 + 3600)).await.is_empty());
        }
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        assert!(store.list_attempts(&job_id).unwrap().is_empty());
        let row = store.get_job(&job_id).unwrap().unwrap();
        assert_eq!(row.next_due_ts, Some(T0 + 3600), "slot still due");
    }
}
