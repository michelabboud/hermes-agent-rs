//! Kanban daemon driver: one unattended dispatch tick per
//! profile board every 60 s (upstream gateway-embedded
//! dispatcher cadence, `kanban.dispatch_interval_seconds`
//! default 60), under a per-board flock.
//!
//! Each tick (profile home with a `kanban.db`; absent boards are
//! skipped silently, like the cron ticker skips profiles with no
//! `cron.db`):
//! 1. Take the board's `<kanban.db>.dispatch.lock` non-blocking
//!    (upstream `_dispatch_tick_lock` semantics): a held lock
//!    skips the cycle honestly (`skipped_locked` log line,
//!    nothing claimed) — the CAS claim stays the correctness
//!    backstop either way.
//! 2. Preflight: build a chat transport without touching the
//!    board; a missing provider key skips the profile without
//!    burning task attempts (warned once per home).
//! 3. `Dispatcher::tick` (recompute → reclaim expired leases →
//!    recompute → claim → run → book) with the production
//!    worker: a real deny-prompt-gated agent turn in session
//!    `kanban-<task-id>`, lease heartbeat thread while the turn
//!    runs, and the Done gate — `done` books only when the turn
//!    completed AND dispatched at least one tool (see
//!    `hermes_kanban::turn_satisfies_done_gate`); a text-only
//!    reply books `crashed` (protocol violation), never done.
//!
//! Caps (daemon v1): `kanban.max_in_progress_per_profile` from
//! the profile's `config.yaml` bounds the board tick; absent,
//! [`DEFAULT_KANBAN_PER_PROFILE_CAP`] applies with a one-time
//! startup note per profile. The cap is board-wide (assignee-
//! aware accounting beyond the board tick is deferred).
//! `kanban.failure_limit` maps onto the dispatcher breaker.
//! `kanban.dry_run: true` is refused honestly: no dry-run tick
//! exists in this build, so the profile is skipped (warned
//! once) and nothing is claimed. `kanban.max_in_progress`
//! (host-wide) and `kanban.max_spawn` (per-tick spawns) are not
//! honored on this path — flagged here, not silent.

use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use hermes_kanban::{
    DEFAULT_CLAIM_TTL_SECONDS, DEFAULT_FAILURE_LIMIT, DONE_GATE_REFUSAL, Dispatcher, KanbanDb,
    TickResult, WorkerContext, WorkerFn, WorkerOutcome, now_unix, turn_satisfies_done_gate,
};

use crate::ShutdownReceiver;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};

/// Dispatch tick interval in seconds (upstream gateway embedded
/// dispatcher default, `kanban.dispatch_interval_seconds`).
pub const KANBAN_DISPATCH_INTERVAL_SECS: u64 = 60;
/// Per-profile concurrency cap when `kanban.max_in_progress_per_profile`
/// is unset (daemon v1; the startup note names the config key).
pub const DEFAULT_KANBAN_PER_PROFILE_CAP: usize = 1;
/// Lease heartbeat cadence while a worker turn runs (the claim
/// TTL is [`DEFAULT_CLAIM_TTL_SECONDS`]; heartbeat well inside it).
pub const KANBAN_HEARTBEAT_INTERVAL_SECS: u64 = 60;
/// Per-board dispatch lock file suffix (upstream
/// `<db>.dispatch.lock`, non-blocking flock).
pub const KANBAN_DISPATCH_LOCK_SUFFIX: &str = ".dispatch.lock";

/// The board dispatch lock path for one `kanban.db` path
/// (upstream `db_path.name + ".dispatch.lock"` in the same dir).
pub fn dispatch_lock_path(db_path: &Path) -> PathBuf {
    let file_name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "kanban.db".to_owned());
    db_path.with_file_name(format!("{file_name}{KANBAN_DISPATCH_LOCK_SUFFIX}"))
}

/// `kanban:` config section of one profile home (positive ints
/// only; `dry_run` is the exact boolean true).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KanbanDaemonConfig {
    pub max_in_progress_per_profile: Option<usize>,
    pub failure_limit: Option<i64>,
    pub dry_run: bool,
}

impl KanbanDaemonConfig {
    pub fn at(home: &Path) -> Self {
        let text = std::fs::read_to_string(home.join("config.yaml")).unwrap_or_default();
        let value = hermes_yaml::parse_yaml_to_value(&text).unwrap_or(serde_json::Value::Null);
        let section = value.get("kanban");
        let positive_usize = |key: &str| -> Option<usize> {
            section?
                .get(key)?
                .as_u64()
                .filter(|n| *n > 0)
                .map(|n| n as usize)
        };
        Self {
            max_in_progress_per_profile: positive_usize("max_in_progress_per_profile"),
            failure_limit: positive_usize("failure_limit").map(|n| n as i64),
            dry_run: section
                .and_then(|s| s.get("dry_run"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        }
    }
}

/// Worker factory seam: builds the [`WorkerFn`] for one profile
/// board (production: a real agent-turn worker holding a second
/// board handle for heartbeats; tests: scripted outcomes).
pub type KanbanWorkerFactory = dyn Fn(&ProfileInfo, &Path) -> Arc<dyn WorkerFn> + Send + Sync;

/// Completion protocol appended to every worker prompt: the
/// model does the work with tools; the dispatcher (not the
/// reply text) books the terminal state, and only on tool
/// evidence.
pub const KANBAN_DONE_PROTOCOL: &str = "Completion protocol:\n\
- Do the work with your tools (read, edit, run commands as the task needs). \
Your final reply text alone does not complete the task.\n\
- The dispatcher books this task done only when your turn actually ran tools; \
a text-only reply is booked as a protocol violation and the task returns for retry.\n\
- When the work is finished, summarize what was done and show the evidence \
(command output, files changed, test results) in your final reply.\n\
- If you cannot proceed, state the blocker clearly in your final reply; \
do not claim work you did not do.";

/// Build the worker prompt for one claimed task (title + body +
/// [`KANBAN_DONE_PROTOCOL`]).
pub fn build_kanban_worker_prompt(ctx: &WorkerContext) -> String {
    let body = ctx.body.as_deref().unwrap_or("(no body)").trim();
    format!(
        "Complete this kanban task.\n\nTask: {}\n\nTitle: {}\n\nBody:\n{}\n\n{}",
        ctx.task_id, ctx.title, body, KANBAN_DONE_PROTOCOL
    )
}

/// Production worker: one real unattended agent turn per claimed
/// task, deny-prompt gated, in session `kanban-<task-id>`, with
/// a heartbeat thread renewing the claim lease while the turn
/// runs (a second `KanbanDb` handle; WAL-safe).
pub struct ProductionKanbanWorker {
    info: ProfileInfo,
    db_path: PathBuf,
}

impl ProductionKanbanWorker {
    fn spawn_heartbeat(
        db_path: PathBuf,
        task_id: String,
        claim_lock: String,
        stop: Arc<AtomicBool>,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let Ok(db) = KanbanDb::open(&db_path) else {
                eprintln!(
                    "hermes-agent gateway: kanban: cannot open board {} for heartbeat; lease may expire mid-turn",
                    db_path.display()
                );
                return;
            };
            let mut waited: u64 = 0;
            loop {
                // Sleep in 1 s slices so shutdown of a short turn
                // never waits out a whole heartbeat interval.
                while waited < KANBAN_HEARTBEAT_INTERVAL_SECS && !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_secs(1));
                    waited += 1;
                }
                if stop.load(Ordering::SeqCst) {
                    return;
                }
                waited = 0;
                match db.heartbeat_claim(
                    &task_id,
                    &claim_lock,
                    DEFAULT_CLAIM_TTL_SECONDS,
                    now_unix(),
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        eprintln!(
                            "hermes-agent gateway: kanban: task {task_id} heartbeat lost ownership; lease no longer ours"
                        );
                        return;
                    }
                    Err(error) => {
                        eprintln!(
                            "hermes-agent gateway: kanban: task {task_id} heartbeat failed: {error}"
                        );
                        return;
                    }
                }
            }
        })
    }
}

impl WorkerFn for ProductionKanbanWorker {
    fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
        let stop = Arc::new(AtomicBool::new(false));
        let heartbeat = Self::spawn_heartbeat(
            self.db_path.clone(),
            ctx.task_id.clone(),
            ctx.claim_lock.clone(),
            stop.clone(),
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build();
        let outcome = match runtime {
            Ok(runtime) => runtime.block_on(hermes_agent::turn_factory::run_unattended_turn(
                &self.info.home,
                &self.info.name,
                self.info.python_root.as_deref(),
                &self.info.skills_roots(),
                &format!("kanban-{}", ctx.task_id),
                &build_kanban_worker_prompt(ctx),
                "kanban",
            )),
            Err(error) => Err(format!("cannot build worker runtime: {error}")),
        };
        stop.store(true, Ordering::SeqCst);
        let _ = heartbeat.join();
        match outcome {
            Err(error) => WorkerOutcome::Failed {
                error,
                exit_code: None,
            },
            Ok(turn) if turn_satisfies_done_gate(true, turn.tools_dispatched()) => {
                WorkerOutcome::Done {
                    result: Some(turn.text),
                    summary: None,
                    observed_pr_head_sha: None,
                }
            }
            Ok(_) => WorkerOutcome::Crashed {
                error: DONE_GATE_REFUSAL.to_owned(),
                exit_code: None,
                signal: None,
            },
        }
    }
}

/// Production worker factory (fresh worker per board tick).
pub fn production_worker_factory() -> Arc<KanbanWorkerFactory> {
    Arc::new(|info: &ProfileInfo, db_path: &Path| -> Arc<dyn WorkerFn> {
        Arc::new(ProductionKanbanWorker {
            info: info.clone(),
            db_path: db_path.to_path_buf(),
        })
    })
}

/// One profile's outcome in a driver cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KanbanTickOutcome {
    /// The tick ran; carries the dispatcher accounting.
    Ran(TickResult),
    /// The board lock was held elsewhere: cycle skipped, nothing
    /// claimed (upstream `skipped_locked`).
    SkippedLocked,
}

/// The 60 s kanban driver over every profile board under one
/// effective root.
pub struct KanbanDriver {
    root: PathBuf,
    python_root: Option<PathBuf>,
    factory: Arc<KanbanWorkerFactory>,
    /// Injected-factory drivers (tests) skip the transport
    /// preflight; production always preflights.
    skip_preflight: bool,
    warned: HashSet<PathBuf>,
    dry_run_warned: HashSet<PathBuf>,
    cap_noted: HashSet<PathBuf>,
}

impl KanbanDriver {
    /// Production driver (real agent-turn workers, preflight on).
    pub fn production(root: PathBuf, python_root: Option<PathBuf>) -> Self {
        Self {
            root,
            python_root,
            factory: production_worker_factory(),
            skip_preflight: false,
            warned: HashSet::new(),
            dry_run_warned: HashSet::new(),
            cap_noted: HashSet::new(),
        }
    }

    /// Driver over an injected worker factory (tests).
    pub fn with_worker_factory(
        root: PathBuf,
        python_root: Option<PathBuf>,
        factory: Arc<KanbanWorkerFactory>,
    ) -> Self {
        Self {
            root,
            python_root,
            factory,
            skip_preflight: true,
            warned: HashSet::new(),
            dry_run_warned: HashSet::new(),
            cap_noted: HashSet::new(),
        }
    }

    fn warn_once(&mut self, home: &Path, message: &str) {
        if self.warned.insert(home.to_path_buf()) {
            eprintln!(
                "hermes-agent gateway: warning: kanban dispatcher: profile {} skipped: {}",
                home.display(),
                message
            );
        }
    }

    /// One cycle at `now` (epoch seconds): tick every profile
    /// board that exists, under its dispatch lock. Returns
    /// `(profile, outcome)` for boards actually considered
    /// (absent boards, dry-run refusals, preflight/open failures
    /// produce no entry — they are warned once instead).
    pub fn tick_cycle_at(&mut self, now: i64) -> Vec<(String, KanbanTickOutcome)> {
        let mut outcomes = Vec::new();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            let db_path = info.home.join("kanban.db");
            if !db_path.exists() {
                continue;
            }
            let cfg = KanbanDaemonConfig::at(&info.home);
            if cfg.dry_run {
                if self.dry_run_warned.insert(info.home.clone()) {
                    eprintln!(
                        "hermes-agent gateway: warning: kanban dispatcher: profile {} has kanban.dry_run=true; dry-run dispatch is not supported in this build, so nothing was dispatched for this profile",
                        info.home.display()
                    );
                }
                continue;
            }
            if !self.skip_preflight
                && let Err(error) = hermes_agent::turn_factory::cron_preflight(
                    &info.home,
                    info.python_root.as_deref(),
                )
            {
                self.warn_once(&info.home, &error);
                continue;
            }
            // Per-board non-blocking flock (upstream
            // `skipped_locked`): the loser skips the cycle and
            // retries next interval; nothing is claimed.
            let lock_path = dispatch_lock_path(&db_path);
            let lock_file = match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&lock_path)
            {
                Ok(file) => file,
                Err(error) => {
                    self.warn_once(&info.home, &format!("cannot open dispatch lock: {error}"));
                    continue;
                }
            };
            let mut lock = fd_lock::RwLock::new(lock_file);
            let _guard = match lock.try_write() {
                Ok(guard) => guard,
                Err(error) if error.kind() == ErrorKind::WouldBlock => {
                    eprintln!(
                        "hermes-agent gateway: kanban: profile {} skipped_locked: another dispatcher holds {}; retrying next cycle",
                        info.name,
                        lock_path.display()
                    );
                    outcomes.push((info.name.clone(), KanbanTickOutcome::SkippedLocked));
                    continue;
                }
                Err(error) => {
                    self.warn_once(&info.home, &format!("cannot take dispatch lock: {error}"));
                    continue;
                }
            };
            let db = match KanbanDb::open(&db_path) {
                Ok(db) => db,
                Err(error) => {
                    self.warn_once(&info.home, &format!("cannot open kanban board: {error}"));
                    continue;
                }
            };
            if cfg.max_in_progress_per_profile.is_none() && self.cap_noted.insert(info.home.clone())
            {
                eprintln!(
                    "hermes-agent gateway: kanban: profile {} has no kanban.max_in_progress_per_profile; using daemon default cap {} (set kanban.max_in_progress_per_profile in config.yaml to change)",
                    info.name, DEFAULT_KANBAN_PER_PROFILE_CAP
                );
            }
            let dispatcher = Dispatcher {
                max_concurrency: cfg
                    .max_in_progress_per_profile
                    .unwrap_or(DEFAULT_KANBAN_PER_PROFILE_CAP),
                failure_limit: cfg.failure_limit.unwrap_or(DEFAULT_FAILURE_LIMIT),
                claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
            };
            let worker = (self.factory)(&info, &db_path);
            match dispatcher.tick(&db, worker.as_ref(), now) {
                Ok(result) => {
                    if result.claimed > 0 || result.promoted > 0 || result.lease_expired > 0 {
                        eprintln!(
                            "hermes-agent gateway: kanban: profile {} claimed={} done={} failed={} blocked={} crashed={} rate_limited={} lease_expired={} promoted={} running={}",
                            info.name,
                            result.claimed,
                            result.done,
                            result.failed,
                            result.blocked,
                            result.crashed,
                            result.rate_limited,
                            result.lease_expired,
                            result.promoted,
                            result.running_after
                        );
                    }
                    outcomes.push((info.name.clone(), KanbanTickOutcome::Ran(result)));
                }
                Err(error) => {
                    self.warn_once(&info.home, &format!("dispatch tick failed: {error}"));
                }
            }
        }
        outcomes
    }

    /// Tick forever on the 60 s cadence until shutdown flips.
    pub async fn run(mut self, mut shutdown_rx: ShutdownReceiver) {
        loop {
            self.tick_cycle_at(now_unix());
            tokio::select! {
                _ = shutdown_rx.wait_for(|v| *v) => break,
                _ = tokio::time::sleep(Duration::from_secs(KANBAN_DISPATCH_INTERVAL_SECS)) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_kanban::{CreateTask, TaskStatus};
    use std::sync::Mutex;

    const T0: i64 = 1_700_000_000;

    fn done_worker(seen: Arc<Mutex<Vec<String>>>) -> Arc<KanbanWorkerFactory> {
        Arc::new(
            move |_info: &ProfileInfo, _db: &Path| -> Arc<dyn WorkerFn> {
                let seen = seen.clone();
                Arc::new(move |ctx: &WorkerContext| {
                    seen.lock().unwrap().push(ctx.task_id.clone());
                    WorkerOutcome::Done {
                        result: Some("did the work".to_owned()),
                        summary: None,
                        observed_pr_head_sha: None,
                    }
                })
            },
        )
    }

    fn seed_task(home: &Path, title: &str) -> String {
        std::fs::create_dir_all(home).unwrap();
        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        db.create_task(
            &CreateTask {
                title: title.to_owned(),
                body: Some("details here".to_owned()),
                ..Default::default()
            },
            T0,
        )
        .unwrap()
        .id
    }

    fn driver(root: PathBuf, seen: Arc<Mutex<Vec<String>>>) -> KanbanDriver {
        KanbanDriver::with_worker_factory(root, None, done_worker(seen))
    }

    #[test]
    fn cycle_claims_ready_task_runs_worker_and_books_done() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "ship adapter");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        assert_eq!(outcomes.len(), 1, "{outcomes:?}");
        let KanbanTickOutcome::Ran(result) = &outcomes[0].1 else {
            panic!("expected Ran, got {:?}", outcomes[0].1);
        };
        assert_eq!(result.claimed, 1);
        assert_eq!(result.done, 1);
        assert_eq!(seen.lock().unwrap().as_slice(), &[task_id.as_str()]);
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Done
        );
    }

    #[test]
    fn cycle_without_board_is_silent_noop() {
        let dir = tempfile::tempdir().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(dir.path().to_path_buf(), seen);
        assert!(drv.tick_cycle_at(T0).is_empty());
    }

    #[test]
    fn held_board_lock_skips_cycle_and_claims_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "locked work");
        let lock_path = dispatch_lock_path(&root.join("kanban.db"));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&lock_path)
            .unwrap();
        let mut held = fd_lock::RwLock::new(file);
        let _guard = held.try_write().expect("test takes the lock");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        assert_eq!(
            outcomes,
            vec![("default".to_owned(), KanbanTickOutcome::SkippedLocked)]
        );
        assert!(seen.lock().unwrap().is_empty(), "worker never ran");
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Ready
        );
    }

    #[test]
    fn expired_lease_is_reclaimed_then_dispatched_same_cycle() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "stuck work");
        {
            let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
            let claim = db
                .claim_task(&task_id, Some("dead-worker"), 10, None, T0)
                .unwrap()
                .expect("claim lands");
            assert_eq!(claim.claim_expires, T0 + 10);
        }
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 100);
        let KanbanTickOutcome::Ran(result) = &outcomes[0].1 else {
            panic!("expected Ran, got {:?}", outcomes[0].1);
        };
        assert_eq!(result.lease_expired, 1, "reclaim phase ran: {result:?}");
        assert_eq!(result.done, 1);
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Done
        );
    }

    #[test]
    fn dry_run_config_refuses_dispatch_and_claims_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "dry work");
        std::fs::write(root.join("config.yaml"), "kanban:\n  dry_run: true\n").unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        assert!(outcomes.is_empty(), "refused profile yields no outcome");
        assert!(seen.lock().unwrap().is_empty());
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Ready
        );
    }

    #[test]
    fn per_profile_cap_bounds_claims_per_cycle() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for i in 0..3 {
            seed_task(&root, &format!("job{i}"));
        }
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_in_progress_per_profile: 2\n",
        )
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        let KanbanTickOutcome::Ran(result) = &outcomes[0].1 else {
            panic!("expected Ran, got {:?}", outcomes[0].1);
        };
        assert_eq!(result.done, 2, "cap 2 per cycle: {result:?}");
        assert_eq!(seen.lock().unwrap().len(), 2);
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(db.count_status(TaskStatus::Ready).unwrap(), 1);
        assert_eq!(db.count_status(TaskStatus::Done).unwrap(), 2);
    }

    #[test]
    fn corrupt_board_skips_only_that_profile() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "good work");
        let bad_home = root.join("profiles").join("bad");
        std::fs::create_dir_all(&bad_home).unwrap();
        std::fs::write(bad_home.join("kanban.db"), b"not a sqlite database").unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen);
        let outcomes = drv.tick_cycle_at(T0 + 60);
        assert_eq!(outcomes.len(), 1, "only default ticked: {outcomes:?}");
        assert_eq!(outcomes[0].0, "default");
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Done
        );
    }

    #[test]
    fn worker_prompt_carries_title_body_and_done_protocol() {
        let ctx = WorkerContext {
            task_id: "t_abc".to_owned(),
            run_id: 7,
            claim_lock: "lock".to_owned(),
            claim_expires: T0 + 900,
            assignee: None,
            title: "Ship adapter".to_owned(),
            body: Some("details here".to_owned()),
            attempt_failures: 0,
        };
        let prompt = build_kanban_worker_prompt(&ctx);
        assert!(prompt.contains("Ship adapter"), "{prompt}");
        assert!(prompt.contains("details here"), "{prompt}");
        assert!(prompt.contains("ran tools"), "{prompt}");
        assert!(prompt.contains("protocol violation"), "{prompt}");
        let cfg_home = tempfile::tempdir().unwrap();
        std::fs::write(
            cfg_home.path().join("config.yaml"),
            "kanban:\n  max_in_progress_per_profile: 4\n  failure_limit: 3\n",
        )
        .unwrap();
        let cfg = KanbanDaemonConfig::at(cfg_home.path());
        assert_eq!(cfg.max_in_progress_per_profile, Some(4));
        assert_eq!(cfg.failure_limit, Some(3));
        assert!(!cfg.dry_run);
    }
}
