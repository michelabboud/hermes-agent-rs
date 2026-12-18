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
//!    `kanban-<board>-<task-id>-r<run-id>`, run as the claim's
//!    assignee profile with its kanban tools bound to this board
//!    (an unresolvable assignee, board grant or model setting is
//!    booked as the exit-78 infrastructure refusal before any
//!    turn starts), its tools based in the card's owned workspace
//!    (`kanban_workspace::resolve_worker_workspace`, computed under
//!    the held dispatch lock; a refused workspace is a counted
//!    failure before any turn), lease heartbeat thread while the turn
//!    runs, and the Done gate — `done` books only when the typed
//!    turn outcome satisfies completion (completed AND at
//!    least one successful mutating tool; see
//!    `UnattendedTurnOutcome::satisfies_completion`); a
//!    text-only reply books `crashed` (protocol violation),
//!    never done.
//!
//! Caps: `kanban.max_spawn` when set bounds the board tick as a
//! live per-board concurrency cap (the dispatcher
//! `max_concurrency`); otherwise
//! `kanban.max_in_progress_per_profile` bounds it board-wide,
//! and absent that [`DEFAULT_KANBAN_PER_PROFILE_CAP`] applies
//! with a one-time startup note per profile. The per-profile cap
//! is ALSO enforced per-assignee inside the tick ([`TickCaps`],
//! upstream `skipped_per_profile_capped` bucket) when set.
//! `kanban.failure_limit` maps onto the dispatcher breaker.
//! `kanban.dry_run: true` runs a real dry tick: would-spawn is
//! previewed and logged, nothing is claimed, and the worker
//! factory is never invoked (nor the transport preflighted).
//! `kanban.max_in_progress` (host-wide) is enforced across
//! profiles when set in any profile's `config.yaml`: at each
//! board decision the accounted total is RUNNING rows across ALL
//! boards (persisted claims, including other drivers' and
//! still-running work) plus the shared in-flight worker count
//! plus claims this driver already made this cycle; a profile
//! whose share would exceed the cap is skipped (logged). Board
//! order rotates per cycle so a busy first profile cannot
//! starve later ones. When unset, only the per-profile/spawn
//! caps bound dispatch (the serve startup line says so).
//! Shutdown latches: once latched, no further board is claimed
//! and no new worker turn starts (a claimed-but-not-started
//! worker returns a free-requeue `Cancelled`).

use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_kanban::{
    DEFAULT_CLAIM_TTL_SECONDS, DEFAULT_FAILURE_LIMIT, DONE_GATE_REFUSAL, Dispatcher, KanbanDb,
    KanbanWorkerIdentity, TERMINAL_PROVIDER_EXIT_CODE, TickCaps, TickResult, WorkerContext,
    WorkerFn, WorkerOutcome, now_unix,
};

use crate::ShutdownReceiver;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};
use crate::pid_lock::process_start_time;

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
/// Grace for a blocking worker cycle to settle cooperatively
/// after the driver cancels its token at shutdown. On expiry
/// the driver books the run crashed (run-id fenced) and
/// detaches with an honest log — it never waits unboundedly
/// and never abandons the claim silently.
pub const WORKER_SHUTDOWN_GRACE_SECS: u64 = 10;

/// The board dispatch lock path for one `kanban.db` path
/// (upstream `db_path.name + ".dispatch.lock"` in the same dir).
pub fn dispatch_lock_path(db_path: &Path) -> PathBuf {
    let file_name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "kanban.db".to_owned());
    db_path.with_file_name(format!("{file_name}{KANBAN_DISPATCH_LOCK_SUFFIX}"))
}

/// Total RUNNING rows across every existing board (fresh DB
/// reads). A board that fails to open/count is logged and
/// counts 0 for that board — the cap is a concurrency bound,
/// and the CAS claim + lease remain the correctness backstop.
fn running_across_boards(board_paths: &[PathBuf]) -> i64 {
    let mut total: i64 = 0;
    for path in board_paths {
        match KanbanDb::open(path) {
            Ok(db) => match db.count_status(hermes_kanban::TaskStatus::Running) {
                Ok(n) => total += n,
                Err(error) => {
                    eprintln!(
                        "hermes-agent gateway: kanban: cannot count running tasks on {} for host cap: {error}",
                        path.display()
                    );
                }
            },
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: kanban: cannot open board {} for host cap count: {error}",
                    path.display()
                );
            }
        }
    }
    total
}

/// `kanban:` config section of one profile home (positive ints
/// only; `dry_run` is the exact boolean true).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KanbanDaemonConfig {
    pub max_in_progress_per_profile: Option<usize>,
    /// Host-wide cap (`kanban.max_in_progress`), enforced across
    /// profiles by the driver when set (see module docs).
    pub max_in_progress: Option<usize>,
    /// Per-board live concurrency bound (`kanban.max_spawn`):
    /// already-running tasks count against it.
    pub max_spawn: Option<usize>,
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
            max_in_progress: positive_usize("max_in_progress"),
            max_spawn: positive_usize("max_spawn"),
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

/// The dispatcher grant for one claimed run, in tool-config form
/// (upstream `HERMES_KANBAN_TASK` / `HERMES_KANBAN_RUN_ID` /
/// `HERMES_KANBAN_CLAIM_LOCK`): the driver owns the grant; turn
/// integration wires it into kanban tool registration per turn.
pub fn kanban_worker_identity(ctx: &WorkerContext) -> KanbanWorkerIdentity {
    KanbanWorkerIdentity {
        task_id: ctx.task_id.clone(),
        run_id: Some(ctx.run_id),
        claim_lock: Some(ctx.claim_lock.clone()),
    }
}

/// Worker prompt from the kernel's capped `build_worker_context`
/// (header, body, attachments, prior attempts, parent handoffs,
/// comments — upstream worker-context parity) plus the driver-
/// owned task/run identity lines and the done protocol. The claim
/// lock is deliberately absent: the claim proof travels through the
/// turn's bound kanban tool registry, never through text the model
/// reads. Falls back to [`build_kanban_worker_prompt`] with an
/// honest log line when the board cannot be opened or rendered.
pub fn build_kanban_worker_prompt_for(db_path: &Path, ctx: &WorkerContext) -> String {
    match KanbanDb::open(db_path) {
        Ok(db) => match db.build_worker_context(&ctx.task_id, now_unix()) {
            Ok(context) => {
                let identity = kanban_worker_identity(ctx);
                format!(
                    "{context}\nWorker identity (dispatcher grant): \
                     HERMES_KANBAN_TASK={} HERMES_KANBAN_RUN_ID={}\n\
                     Your kanban tools are already bound to this task's board and claim.\n\n{}",
                    identity.task_id,
                    identity.run_id.unwrap_or_default(),
                    KANBAN_DONE_PROTOCOL
                )
            }
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: kanban: cannot render worker context for task {} from {} ({error}); falling back to title/body prompt",
                    ctx.task_id,
                    db_path.display()
                );
                build_kanban_worker_prompt(ctx)
            }
        },
        Err(error) => {
            eprintln!(
                "hermes-agent gateway: kanban: cannot open board {} for worker context ({error}); falling back to title/body prompt",
                db_path.display()
            );
            build_kanban_worker_prompt(ctx)
        }
    }
}

/// Per-task attachment directory inside a board directory (the
/// dashboard's attachment store and the kanban tools share it).
const BOARD_ATTACHMENTS_DIR: &str = "attachments";

/// The slug of the board whose database the driver is ticking:
/// `default` for `<home>/kanban.db`, `<slug>` for
/// `<home>/kanban/boards/<slug>/kanban.db` with a well-formed slug.
/// Anything else is not a board of this profile.
fn board_slug_for_db(home: &Path, db_path: &Path) -> Result<String, String> {
    use crate::kanban_boards::{BOARDS_DIR, DB_FILE, DEFAULT_BOARD, KANBAN_DIR, normalize_slug};
    if db_path == home.join(DB_FILE) {
        return Ok(DEFAULT_BOARD.to_owned());
    }
    let not_a_board = || {
        format!(
            "kanban database {} is not a board of profile home {}",
            db_path.display(),
            home.display()
        )
    };
    if db_path.file_name().and_then(|n| n.to_str()) != Some(DB_FILE) {
        return Err(not_a_board());
    }
    let slug_dir = db_path.parent().ok_or_else(not_a_board)?;
    if slug_dir.parent() != Some(home.join(KANBAN_DIR).join(BOARDS_DIR).as_path()) {
        return Err(not_a_board());
    }
    let raw = slug_dir
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(not_a_board)?;
    match normalize_slug(raw) {
        Ok(Some(slug)) if slug == raw => Ok(slug),
        _ => Err(not_a_board()),
    }
}

/// The trusted board grant for one worker turn, derived only from
/// the driver's own board path under the owner profile `home`:
/// the path maps to a slug, the slug goes through the same checked
/// selection the dashboard uses (`kanban_boards::board_for_slug`:
/// no symlinks, published and unarchived named boards only), and
/// the selected database must be exactly the one being ticked. The
/// grant carries absolute paths (canonical database; attachment
/// root under the canonical board directory, as the dashboard
/// computes it), so tools never resolve against the process cwd.
/// The checked selection itself is returned beside the grant: the
/// worker computes the run's owned workspace under its directory.
fn worker_board_grant(
    home: &Path,
    db_path: &Path,
) -> Result<
    (
        crate::kanban_boards::BoardRef,
        hermes_tools::KanbanWorkerBoard,
    ),
    String,
> {
    let slug = board_slug_for_db(home, db_path)?;
    let board = crate::kanban_boards::board_for_slug(home, &slug)
        .map_err(|error| format!("kanban board '{slug}' refused for a worker grant: {error}"))?;
    if board.db != db_path {
        return Err(format!(
            "kanban board '{slug}' selection does not match the ticked database {}",
            db_path.display()
        ));
    }
    let db = std::fs::canonicalize(&board.db).map_err(|error| {
        format!(
            "kanban board '{slug}' database {} cannot be resolved: {error}",
            board.db.display()
        )
    })?;
    let dir = match std::fs::canonicalize(&board.dir) {
        Ok(dir) => dir,
        // The default board's directory is created on first
        // attachment; its configured path is the root until then.
        Err(error) if error.kind() == ErrorKind::NotFound => board.dir.clone(),
        Err(error) => {
            return Err(format!(
                "kanban board '{slug}' directory {} cannot be resolved: {error}",
                board.dir.display()
            ));
        }
    };
    if !dir.is_absolute() {
        return Err(format!(
            "kanban board '{slug}' directory {} is not absolute",
            dir.display()
        ));
    }
    let grant = hermes_tools::KanbanWorkerBoard {
        slug,
        db_path: db,
        attachments_root: dir.join(BOARD_ATTACHMENTS_DIR),
    };
    Ok((board, grant))
}

/// The card's model settings, captured once when the worker admits
/// its claimed run (upstream per-task `model_override`,
/// `provider_override`, `reasoning_effort`). The returned copy is
/// what the turn uses to the end: a dashboard edit afterwards only
/// affects a future run. `None` when the card sets nothing.
fn capture_turn_overrides(
    task: &hermes_kanban::Task,
) -> Option<hermes_agent::turn_factory::KanbanTurnOverrides> {
    let overrides = hermes_agent::turn_factory::KanbanTurnOverrides {
        model: task.model_override.clone(),
        provider: task.provider_override.clone(),
        reasoning_effort: task.reasoning_effort.clone(),
    };
    (overrides != hermes_agent::turn_factory::KanbanTurnOverrides::default()).then_some(overrides)
}

/// The profile a claimed run executes as (upstream spawns the
/// worker under `-p <assignee>`): the board owner when the claim
/// carries no assignee or names the owner, otherwise the daemon
/// profile with exactly that name, from the same symlink-checked
/// enumeration the driver ticks. Its config and secrets build the
/// transport; the board stays the owner's. An assignee that names
/// no profile is unresolved configuration.
fn select_assignee_profile(
    owner: &ProfileInfo,
    python_root: Option<&Path>,
    assignee: Option<&str>,
) -> Result<ProfileInfo, String> {
    let Some(name) = assignee.map(str::trim).filter(|n| !n.is_empty()) else {
        return Ok(owner.clone());
    };
    if name == owner.name {
        return Ok(owner.clone());
    }
    enumerate_profiles(&owner.root, python_root)
        .into_iter()
        .find(|profile| profile.name == name)
        .ok_or_else(|| {
            format!(
                "kanban task assignee '{name}' names no profile under this daemon; its transport configuration cannot be loaded"
            )
        })
}

/// Everything a production worker turn needs, settled before the
/// turn starts: the profile it runs as and that profile's secrets,
/// the owner's board grant (and the checked board selection it came
/// from), the card settings captured now, and the card row whose
/// workspace settings the run's owned workspace is computed from.
struct WorkerAdmission {
    assignee: ProfileInfo,
    secrets: hermes_agent::turn_factory::ProfileSecrets,
    board_ref: crate::kanban_boards::BoardRef,
    board: hermes_tools::KanbanWorkerBoard,
    overrides: Option<hermes_agent::turn_factory::KanbanTurnOverrides>,
    task: hermes_kanban::Task,
}

/// Host-plumbing env names a kanban worker may inherit from the
/// dispatcher process (upstream `kanban_worker_env._HOST_NAMES`,
/// trimmed to the names this build's subprocess tools read).
/// Everything else — profile secrets included — is dropped.
const WORKER_ENV_HOST_NAMES: [&str; 28] = [
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "TZ",
    "LANG",
    "LANGUAGE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSH_AUTH_SOCK",
    "DISPLAY",
    "WAYLAND_DISPLAY",
    "XAUTHORITY",
    "DBUS_SESSION_BUS_ADDRESS",
    "XDG_RUNTIME_DIR",
    "XDG_STATE_HOME",
];

/// Build the environment for one kanban worker turn: `base_env`
/// reduced to host plumbing (`LC_*` included), then the profile
/// home and the dispatcher grant stamped on top (upstream
/// spawn-env shape: allowlist, never a scrub of known secret
/// names). Turn integration passes this to subprocess tooling;
/// in-process turns carry the same grant via
/// [`kanban_worker_identity`].
pub fn kanban_worker_env(
    ctx: &WorkerContext,
    profile_home: &Path,
    db_path: &Path,
    base_env: &std::collections::BTreeMap<String, String>,
) -> std::collections::BTreeMap<String, String> {
    let mut out: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for (key, value) in base_env {
        let upper = key.to_ascii_uppercase();
        if WORKER_ENV_HOST_NAMES.contains(&upper.as_str()) || upper.starts_with("LC_") {
            out.insert(key.clone(), value.clone());
        }
    }
    let identity = kanban_worker_identity(ctx);
    out.insert(
        "HERMES_HOME".to_string(),
        profile_home.display().to_string(),
    );
    out.insert(
        "HERMES_KANBAN_DB".to_string(),
        db_path.display().to_string(),
    );
    out.insert("HERMES_KANBAN_TASK".to_string(), identity.task_id);
    out.insert(
        "HERMES_KANBAN_RUN_ID".to_string(),
        identity.run_id.unwrap_or_default().to_string(),
    );
    if let Some(claim_lock) = identity.claim_lock {
        out.insert("HERMES_KANBAN_CLAIM_LOCK".to_string(), claim_lock);
    }
    out.insert("HERMES_SESSION_SOURCE".to_string(), "kanban".to_string());
    out
}

/// One claimed run currently executing in a worker, tracked
/// so the driver can settle it honestly when the worker
/// thread cannot (panic, shutdown-grace expiry): the run's
/// cancellation token plus everything the fenced crash
/// booking needs.
#[derive(Clone)]
struct InFlightRun {
    task_id: String,
    run_id: i64,
    db_path: PathBuf,
    failure_limit: i64,
    cancel: hermes_agent::CancellationToken,
}

/// Driver↔worker slot: the production worker registers its
/// in-flight run here at turn start (and clears it when the
/// turn settles); the heartbeat thread cancels the run's
/// token on lease loss; the async driver cancels it at
/// shutdown and books the run crashed from the snapshot when
/// the blocking cycle panics or outlives the grace.
struct KanbanWorkerSlot {
    current: Mutex<Option<InFlightRun>>,
    /// Failure limit of the board currently ticking (set by
    /// the driver before each dispatch); stamped into the
    /// in-flight run at `begin` for driver-side booking.
    failure_limit: Mutex<i64>,
    /// Latched shutdown: once true it stays true. Checked by
    /// the driver before claiming each board and by the
    /// production worker before starting each turn, so a
    /// blocking cycle in its shutdown grace cannot start
    /// another worker after cancellation.
    shutdown: AtomicBool,
    /// Workers currently between `begin` and settle across
    /// all boards (host-cap accounting input; incremented at
    /// claim-start in `begin`, decremented when the tracked
    /// run clears — normal settle or driver crash booking).
    in_flight: AtomicI64,
}

impl KanbanWorkerSlot {
    fn new() -> Self {
        Self {
            current: Mutex::new(None),
            failure_limit: Mutex::new(DEFAULT_FAILURE_LIMIT),
            shutdown: AtomicBool::new(false),
            in_flight: AtomicI64::new(0),
        }
    }

    /// Latch shutdown (one-way): no new claims, no new worker
    /// turns; the current worker is cancelled cooperatively.
    fn latch_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
    }

    fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    fn in_flight_count(&self) -> i64 {
        self.in_flight.load(Ordering::SeqCst)
    }

    fn dec_in_flight(&self) {
        let _ = self
            .in_flight
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                Some(n.saturating_sub(1).max(0))
            });
    }

    fn set_failure_limit(&self, limit: i64) {
        *self
            .failure_limit
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = limit;
    }

    /// Register a starting run and return its fresh
    /// cancellation token (threaded into the heartbeat thread
    /// and the worker turn).
    fn begin(
        &self,
        task_id: String,
        run_id: i64,
        db_path: PathBuf,
    ) -> hermes_agent::CancellationToken {
        let cancel = hermes_agent::CancellationToken::new();
        let failure_limit = *self
            .failure_limit
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        *self
            .current
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(InFlightRun {
            task_id,
            run_id,
            db_path,
            failure_limit,
            cancel: cancel.clone(),
        });
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        cancel
    }

    /// Clear the in-flight run this worker just settled (or
    /// the driver just booked crashed) and drop the in-flight
    /// count exactly once for it. A panicking worker never
    /// reaches this — its snapshot stays for the driver's
    /// fenced crash booking, which calls this after booking.
    fn end(&self, run_id: i64) {
        let mut current = self
            .current
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if current.as_ref().is_some_and(|run| run.run_id == run_id) {
            *current = None;
            drop(current);
            self.dec_in_flight();
        }
    }

    /// Cancel the in-flight run's token, if any (cooperative
    /// stop: the turn settles at its next boundary).
    fn cancel_current(&self) {
        if let Some(run) = self.snapshot() {
            run.cancel.cancel();
        }
    }

    fn snapshot(&self) -> Option<InFlightRun> {
        self.current
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }
}

/// Map one typed turn outcome onto the dispatcher's booking:
/// `Done` only when the outcome satisfies completion
/// (completed AND at least one successful mutating tool);
/// a completed turn without that evidence is `Crashed`
/// (protocol violation); an incomplete/interrupted turn and
/// a failed turn (runner `Err`) are `Failed` with the honest
/// reason. Never Done on a bare reply.
fn production_worker_outcome(
    result: Result<hermes_agent::turn_factory::UnattendedTurnOutcome, String>,
) -> WorkerOutcome {
    match result {
        Ok(turn) if turn.satisfies_completion() => WorkerOutcome::Done {
            result: Some(turn.text),
            summary: None,
            observed_pr_head_sha: None,
        },
        Ok(turn) if turn.completed => WorkerOutcome::Crashed {
            error: DONE_GATE_REFUSAL.to_owned(),
            exit_code: None,
            signal: None,
        },
        Ok(turn) => WorkerOutcome::Failed {
            error: turn.require_completed_text().unwrap_err(),
            exit_code: None,
        },
        Err(error) => WorkerOutcome::Failed {
            error,
            exit_code: None,
        },
    }
}

/// Production worker: one real unattended agent turn per claimed
/// task, deny-prompt gated, in session
/// `kanban-<board>-<task-id>-r<run-id>`, run as the claim's assignee
/// profile with kanban tools bound to the ticked board, with a
/// heartbeat thread renewing the claim lease while the turn runs (a
/// second `KanbanDb` handle; WAL-safe).
pub struct ProductionKanbanWorker {
    info: ProfileInfo,
    db_path: PathBuf,
    /// Process env captured once at daemon startup; this
    /// profile's `.env` layer resolves against it per turn.
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    /// The driver's Python-live root, for enumerating the profile
    /// a claimed run's assignee names (the `default` profile reads
    /// its model and `.env` from it when diverted).
    python_root: Option<PathBuf>,
    /// Driver-owned in-flight slot (cancellation + fenced
    /// crash booking); `None` only for workers built outside
    /// a driver, whose turns still honour lease-loss
    /// cancellation locally.
    slot: Option<Arc<KanbanWorkerSlot>>,
}

/// RAII stop for a worker's lease-heartbeat thread: dropping
/// the guard — normal return, panic unwind, or scope exit on a
/// detached blocking thread — signals the heartbeat thread to
/// stop and joins it, so the heartbeat can never outlive the
/// worker turn that owned the claim (a leaked heartbeat would
/// keep renewing a lease nobody is driving).
struct HeartbeatGuard {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl HeartbeatGuard {
    fn new(stop: Arc<AtomicBool>, handle: std::thread::JoinHandle<()>) -> Self {
        Self {
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for HeartbeatGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Future completing when shutdown flips, over an owned
/// receiver clone: the watch guard `wait_for` yields is
/// dropped inside this future, never held across a caller's
/// later await (which would make the driver future non-Send).
async fn shutdown_waited(mut rx: ShutdownReceiver) {
    let _ = rx.wait_for(|value| *value).await;
}

/// Render a panic payload for logs (string payloads verbatim;
/// anything else named honestly rather than discarded).
fn panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_owned()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "unknown panic payload".to_owned()
    }
}

impl ProductionKanbanWorker {
    /// Settle everything the turn depends on before it starts (and
    /// before the run is registered or a heartbeat runs): the owner's
    /// board grant, the card settings captured now, the assignee
    /// profile and a configuration preflight of its transport. An
    /// unresolvable grant, assignee or configuration is the typed
    /// infrastructure refusal (exit 78, sticky block); a board read
    /// failure is an ordinary counted failure.
    fn admit(&self, ctx: &WorkerContext) -> Result<WorkerAdmission, WorkerOutcome> {
        let refuse = |error: String| {
            eprintln!(
                "hermes-agent gateway: kanban: task {} run {} refused before worker start: {error}",
                ctx.task_id, ctx.run_id
            );
            WorkerOutcome::Failed {
                error,
                exit_code: Some(TERMINAL_PROVIDER_EXIT_CODE),
            }
        };
        let (board_ref, board) =
            worker_board_grant(&self.info.home, &self.db_path).map_err(refuse)?;
        let task = KanbanDb::open_existing(&board.db_path)
            .and_then(|db| db.get_task(&ctx.task_id))
            .map_err(|error| WorkerOutcome::Failed {
                error: format!(
                    "cannot read task {} from board '{}' before worker start: {error}",
                    ctx.task_id, board.slug
                ),
                exit_code: None,
            })?
            .ok_or_else(|| WorkerOutcome::Failed {
                error: format!(
                    "task {} is no longer on board '{}' at worker start",
                    ctx.task_id, board.slug
                ),
                exit_code: None,
            })?;
        let overrides = capture_turn_overrides(&task);
        let assignee = select_assignee_profile(
            &self.info,
            self.python_root.as_deref(),
            ctx.assignee.as_deref(),
        )
        .map_err(refuse)?;
        let secrets = assignee.secrets(&self.env_snapshot);
        hermes_agent::turn_factory::kanban_turn_preflight(
            &assignee.home,
            assignee.python_root.as_deref(),
            &secrets,
            overrides.as_ref(),
        )
        .map_err(|error| {
            refuse(format!(
                "kanban worker configuration of profile '{}' is unresolved: {error}",
                assignee.name
            ))
        })?;
        Ok(WorkerAdmission {
            assignee,
            secrets,
            board_ref,
            board,
            overrides,
            task,
        })
    }

    fn spawn_heartbeat(
        db_path: PathBuf,
        task_id: String,
        claim_lock: String,
        stop: Arc<AtomicBool>,
        cancel: hermes_agent::CancellationToken,
        interval_secs: u64,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let Ok(db) = KanbanDb::open(&db_path) else {
                // No board, no heartbeat: the turn must not keep
                // executing tools under a lease nobody renews.
                // Cancel it (the run-id fence stops its booking;
                // only cancellation stops the work itself).
                eprintln!(
                    "hermes-agent gateway: kanban: cannot open board {} for heartbeat; cancelling worker turn",
                    db_path.display()
                );
                cancel.cancel();
                return;
            };
            let mut waited: u64 = 0;
            loop {
                // Sleep in 1 s slices so shutdown of a short turn
                // never waits out a whole heartbeat interval. An
                // interval of 0 heartbeats immediately (tests).
                while waited < interval_secs && !stop.load(Ordering::SeqCst) {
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
                        // Lease lost: another owner (or expiry)
                        // owns the claim now. Cancel the turn so
                        // it stops executing tools nobody owns —
                        // the run-id fence stops its booking, but
                        // only cancellation stops the work itself.
                        eprintln!(
                            "hermes-agent gateway: kanban: task {task_id} heartbeat lost ownership; lease no longer ours, cancelling worker turn"
                        );
                        cancel.cancel();
                        return;
                    }
                    Err(error) => {
                        eprintln!(
                            "hermes-agent gateway: kanban: task {task_id} heartbeat failed: {error}; cancelling worker turn"
                        );
                        cancel.cancel();
                        return;
                    }
                }
            }
        })
    }
}

impl WorkerFn for ProductionKanbanWorker {
    fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
        // Latched shutdown: never start a new turn during the
        // grace window (the claim already landed in the
        // dispatcher; the free-requeue Cancelled books it back
        // to ready untouched by tools).
        if self.slot.as_ref().is_some_and(|slot| slot.is_shutdown()) {
            return WorkerOutcome::Cancelled {
                reason:
                    "kanban driver shutdown latched before worker start; not starting a new turn"
                        .to_owned(),
            };
        }
        // Record this process's start-time fingerprint on the
        // claim at entry, fenced to this run, lock and the PID the
        // dispatcher already recorded for it: later inspection can
        // then tell this worker from a recycled PID. Only our own
        // PID is ever sampled. A platform without a fingerprint
        // skips recording entirely (never invent one; the worker
        // stays uninspectable by fingerprint). A refused stamp
        // means the claim was already released or reclaimed, so no
        // provider turn starts under a lease we no longer own.
        let own_pid = std::process::id();
        if let Some(started) = process_start_time(own_pid)
            && let Some(started) = i64::try_from(started).ok()
        {
            let recorded = match KanbanDb::open(&self.db_path) {
                Ok(db) => db.record_worker_fingerprint(
                    &ctx.task_id,
                    ctx.run_id,
                    &ctx.claim_lock,
                    i64::from(own_pid),
                    started,
                ),
                Err(error) => Err(error),
            };
            match recorded {
                Ok(true) => {}
                Ok(false) => {
                    return WorkerOutcome::Cancelled {
                        reason: format!(
                            "kanban worker claim for task {} run {} was already released or reclaimed before worker start; not starting a new turn",
                            ctx.task_id, ctx.run_id
                        ),
                    };
                }
                Err(error) => {
                    eprintln!(
                        "hermes-agent gateway: kanban: cannot record worker fingerprint for task {} run {}: {error}; not starting a new turn",
                        ctx.task_id, ctx.run_id
                    );
                    return WorkerOutcome::Cancelled {
                        reason: format!(
                            "cannot record worker fingerprint for task {} run {}: {error}; not starting a new turn",
                            ctx.task_id, ctx.run_id
                        ),
                    };
                }
            }
        }
        let WorkerAdmission {
            assignee,
            secrets,
            board_ref,
            board,
            overrides,
            task,
        } = match self.admit(ctx) {
            Ok(admission) => admission,
            Err(refusal) => return refusal,
        };
        // Register the in-flight run before the turn starts so
        // the driver can cancel it (shutdown) and settle it
        // (panic/grace expiry) even if this thread dies. The
        // token is shared with the heartbeat thread (lease
        // loss) and the turn itself (cooperative stop).
        let cancel = match &self.slot {
            Some(slot) => slot.begin(ctx.task_id.clone(), ctx.run_id, self.db_path.clone()),
            None => hermes_agent::CancellationToken::new(),
        };
        let stop = Arc::new(AtomicBool::new(false));
        // The guard owns heartbeat cleanup: it stops and joins
        // the heartbeat thread when this scope exits for ANY
        // reason (return or unwind), never after-the-fact only.
        let _heartbeat_guard = HeartbeatGuard::new(
            stop.clone(),
            Self::spawn_heartbeat(
                self.db_path.clone(),
                ctx.task_id.clone(),
                ctx.claim_lock.clone(),
                stop,
                cancel.clone(),
                KANBAN_HEARTBEAT_INTERVAL_SECS,
            ),
        );
        // The run's owned workspace, computed before any turn (and so
        // before any tool) starts, with the lease heartbeat already
        // renewing the claim so a slow `git worktree add` cannot let it
        // expire. This runs inside the dispatcher tick, while the
        // driver holds this board's dispatch lock (taking it again
        // here would contend with our own lock), so no other worker of
        // this board creates the same workspace concurrently. A
        // refusal is the ordinary counted worker failure (upstream
        // spawn failure); nothing existing is removed. The daemon's own
        // working directory never changes: the path reaches the turn as
        // its tool registry's base directory.
        let (outcome, log_text) = match crate::kanban_workspace::resolve_worker_workspace(
            &board_ref, &task,
        ) {
            Ok(workspace) => {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                // The claimed run's grant reaches the kanban tools
                // through the bound registry; the stable per-run
                // session keeps one board's run apart from another
                // board's same task id.
                let identity = kanban_worker_identity(ctx);
                let resolver: hermes_agent::turn_factory::KanbanWorkerIdentityResolver =
                    Arc::new(move || Some(identity.clone()));
                let session_id = format!("kanban-{}-{}-r{}", board.slug, ctx.task_id, ctx.run_id);
                let outcome = match runtime {
                    Ok(runtime) => runtime.block_on(
                        hermes_agent::turn_factory::run_unattended_turn_bound_to_kanban(
                            &assignee.home,
                            &assignee.name,
                            assignee.python_root.as_deref(),
                            &secrets,
                            &assignee.skills_roots(),
                            &session_id,
                            &build_kanban_worker_prompt_for(&self.db_path, ctx),
                            "kanban",
                            cancel,
                            &board,
                            resolver,
                            Some(workspace.as_path()),
                            overrides.as_ref(),
                        ),
                    ),
                    Err(error) => Err(format!("cannot build worker runtime: {error}")),
                };
                let log_text = crate::kanban_worker_log::outcome_log_text(&outcome);
                (production_worker_outcome(outcome), log_text)
            }
            Err(reason) => {
                eprintln!(
                    "hermes-agent gateway: kanban: task {} run {} workspace refused before worker start: {reason}",
                    ctx.task_id, ctx.run_id
                );
                let error = format!("kanban worker workspace refused: {reason}");
                let log_text = format!("outcome: failed\nerror: {error}");
                (
                    WorkerOutcome::Failed {
                        error,
                        exit_code: None,
                    },
                    log_text,
                )
            }
        };
        // The in-process turn's log (upstream records a spawned
        // worker's stdout/stderr here): appended once the outcome is
        // decided, in the board's `logs/<task>.log` the dashboard
        // reads, under the dispatch lock this tick already holds. A
        // log failure is reported and dropped — it never changes the
        // outcome the dispatcher books. Only the outcome text and its
        // typed class are logged: never the prompt, tool arguments,
        // environment or claim lock.
        if let Err(error) = crate::kanban_worker_log::append_worker_log(
            &board_ref,
            &ctx.task_id,
            ctx.run_id,
            &log_text,
        ) {
            eprintln!(
                "hermes-agent gateway: kanban: task {} run {} worker log not written (outcome unchanged): {error}",
                ctx.task_id, ctx.run_id
            );
        }
        // Settled: clear the slot before the dispatcher books
        // (a panic above skips this, leaving the snapshot for
        // the driver's fenced crash booking).
        if let Some(slot) = &self.slot {
            slot.end(ctx.run_id);
        }
        // `_heartbeat_guard` drops at scope exit (stop + join),
        // including on the unwind path if the turn panics.
        outcome
    }
}

/// Production worker factory (fresh worker per board tick),
/// capturing the process env at factory construction.
pub fn production_worker_factory() -> Arc<KanbanWorkerFactory> {
    production_worker_factory_with_env_snapshot(Arc::new(
        hermes_agent::turn_factory::ProcessEnvSnapshot::capture(),
    ))
}

/// Production worker factory over a process-env snapshot captured
/// once by the caller (daemon startup).
pub fn production_worker_factory_with_env_snapshot(
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
) -> Arc<KanbanWorkerFactory> {
    production_worker_factory_with_slot(env_snapshot, Arc::new(KanbanWorkerSlot::new()), None)
}

/// Production worker factory whose workers register their
/// in-flight runs in the driver's shared slot (cancellation
/// and fenced crash booking). Drivers must use this variant;
/// the factory above gives workers a private slot no driver
/// can settle from, leaving shutdown/panic settlement to
/// lease expiry.
///
/// `python_root` is the driver's Python-live root, used when a
/// run's assignee names another profile; factories built outside a
/// driver pass `None`, so an assignee resolved there reads only its
/// own profile home.
fn production_worker_factory_with_slot(
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    slot: Arc<KanbanWorkerSlot>,
    python_root: Option<PathBuf>,
) -> Arc<KanbanWorkerFactory> {
    Arc::new(
        move |info: &ProfileInfo, db_path: &Path| -> Arc<dyn WorkerFn> {
            Arc::new(ProductionKanbanWorker {
                info: info.clone(),
                db_path: db_path.to_path_buf(),
                env_snapshot: env_snapshot.clone(),
                python_root: python_root.clone(),
                slot: Some(slot.clone()),
            })
        },
    )
}

/// One profile's outcome in a driver cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KanbanTickOutcome {
    /// The tick ran; carries the dispatcher accounting.
    Ran(Box<TickResult>),
    /// The board lock was held elsewhere: cycle skipped, nothing
    /// claimed (upstream `skipped_locked`).
    SkippedLocked,
}

/// The 60 s kanban driver over every profile board under one
/// effective root.
pub struct KanbanDriver {
    root: PathBuf,
    python_root: Option<PathBuf>,
    /// Process env captured once (daemon startup in production);
    /// preflight per profile resolves against this.
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    factory: Arc<KanbanWorkerFactory>,
    /// Injected-factory drivers (tests) skip the transport
    /// preflight; production always preflights.
    skip_preflight: bool,
    /// Shared in-flight slot with the production workers
    /// (cancellation at shutdown, fenced crash booking on
    /// panic/grace expiry).
    slot: Arc<KanbanWorkerSlot>,
    /// How long shutdown waits for a cooperative settle
    /// before booking crashed and detaching.
    shutdown_grace: Duration,
    warned: HashSet<PathBuf>,
    dry_run_warned: HashSet<PathBuf>,
    cap_noted: HashSet<PathBuf>,
    /// Cycle counter driving per-cycle board-order rotation
    /// (starting profile index advances each cycle).
    cycle_counter: usize,
}

impl KanbanDriver {
    /// Production driver (real agent-turn workers, preflight on),
    /// capturing the process env at construction.
    pub fn production(root: PathBuf, python_root: Option<PathBuf>) -> Self {
        Self::production_with_env_snapshot(
            root,
            python_root,
            Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
        )
    }

    /// Production driver over a process-env snapshot captured once
    /// by the caller (daemon startup, shared across drivers).
    pub fn production_with_env_snapshot(
        root: PathBuf,
        python_root: Option<PathBuf>,
        env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) -> Self {
        let slot = Arc::new(KanbanWorkerSlot::new());
        Self {
            root,
            python_root: python_root.clone(),
            factory: production_worker_factory_with_slot(
                env_snapshot.clone(),
                slot.clone(),
                python_root,
            ),
            env_snapshot,
            skip_preflight: false,
            slot,
            shutdown_grace: Duration::from_secs(WORKER_SHUTDOWN_GRACE_SECS),
            warned: HashSet::new(),
            dry_run_warned: HashSet::new(),
            cap_noted: HashSet::new(),
            cycle_counter: 0,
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
            env_snapshot: Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
            factory,
            skip_preflight: true,
            slot: Arc::new(KanbanWorkerSlot::new()),
            shutdown_grace: Duration::from_secs(WORKER_SHUTDOWN_GRACE_SECS),
            warned: HashSet::new(),
            dry_run_warned: HashSet::new(),
            cap_noted: HashSet::new(),
            cycle_counter: 0,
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
    /// (absent boards and preflight/open failures produce no
    /// entry — they are warned once instead; `kanban.dry_run`
    /// profiles report a dry-preview `Ran` outcome).
    ///
    /// Synchronous by design (the dispatcher and worker seams are
    /// sync; the production worker owns a runtime and `block_on`s
    /// inside `WorkerFn::run`). Call only from a non-async thread:
    /// `block_on` panics inside a runtime context. The async
    /// [`Self::run`] loop dispatches cycles via `spawn_blocking`.
    pub fn tick_cycle_at(&mut self, now: i64) -> Vec<(String, KanbanTickOutcome)> {
        let mut outcomes = Vec::new();
        if self.slot.is_shutdown() {
            eprintln!(
                "hermes-agent gateway: kanban: shutdown latched; claiming nothing this cycle"
            );
            return outcomes;
        }
        let mut infos = enumerate_profiles(&self.root, self.python_root.as_deref());
        // Rotate the starting profile per cycle: without this a
        // busy first profile consumes the host-wide slots every
        // cycle and later profiles starve.
        if !infos.is_empty() {
            let start = self.cycle_counter % infos.len();
            infos.rotate_left(start);
        }
        self.cycle_counter = self.cycle_counter.wrapping_add(1);
        // Every board that exists (for host-wide RUNNING totals).
        let board_paths: Vec<PathBuf> = infos
            .iter()
            .map(|info| info.home.join("kanban.db"))
            .filter(|path| path.exists())
            .collect();
        // Host-wide cap: the first profile (enumeration order) that
        // sets `kanban.max_in_progress` wins for the whole cycle
        // (see module docs for the accounted-total formula).
        let host_cap: Option<usize> = infos
            .iter()
            .find_map(|info| KanbanDaemonConfig::at(&info.home).max_in_progress);
        let mut host_claimed: i64 = 0;
        for info in infos {
            if self.slot.is_shutdown() {
                eprintln!(
                    "hermes-agent gateway: kanban: shutdown latched mid-cycle; stopping before profile {} (nothing further claimed)",
                    info.name
                );
                break;
            }
            let db_path = info.home.join("kanban.db");
            if !db_path.exists() {
                continue;
            }
            let cfg = KanbanDaemonConfig::at(&info.home);
            if cfg.dry_run && self.dry_run_warned.insert(info.home.clone()) {
                eprintln!(
                    "hermes-agent gateway: kanban dispatcher: profile {} has kanban.dry_run=true; previewing dispatch without claiming or spawning",
                    info.home.display()
                );
            }
            if !self.skip_preflight
                && !cfg.dry_run
                && let Err(error) = hermes_agent::turn_factory::cron_preflight(
                    &info.home,
                    info.python_root.as_deref(),
                    &info.secrets(&self.env_snapshot),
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
            let per_profile_cap = cfg
                .max_in_progress_per_profile
                .unwrap_or(DEFAULT_KANBAN_PER_PROFILE_CAP);
            // Board bound: `kanban.max_spawn` when set, else the
            // per-profile cap as the daemon-v1 board bound.
            let board_bound = cfg.max_spawn.unwrap_or(per_profile_cap);
            let effective_cap = match host_cap {
                Some(cap) => {
                    // Accounted = RUNNING rows across all boards
                    // (fresh DB count, incl. other drivers') +
                    // in-flight workers + claims already made
                    // by this driver this cycle. Counting only
                    // this-cycle claims would over-dispatch
                    // whenever other boards already run work.
                    let running = running_across_boards(&board_paths);
                    let accounted = running + self.slot.in_flight_count() + host_claimed;
                    let remaining = (cap as i64).saturating_sub(accounted);
                    if remaining <= 0 {
                        eprintln!(
                            "hermes-agent gateway: kanban: profile {} skipped: host-wide kanban.max_in_progress={} already accounted ({} running across boards, {} in flight, {} claimed this cycle); retrying next cycle",
                            info.name,
                            cap,
                            running,
                            self.slot.in_flight_count(),
                            host_claimed
                        );
                        continue;
                    }
                    board_bound.min(remaining as usize)
                }
                None => board_bound,
            };
            let dispatcher = Dispatcher {
                max_concurrency: effective_cap,
                failure_limit: cfg.failure_limit.unwrap_or(DEFAULT_FAILURE_LIMIT),
                claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
            };
            // Stamp the board's failure limit into the slot so
            // driver-side crash booking (panic/grace) fences
            // with the same limit the dispatcher books with.
            self.slot
                .set_failure_limit(cfg.failure_limit.unwrap_or(DEFAULT_FAILURE_LIMIT));
            let tick_caps = TickCaps {
                max_in_progress_per_profile: cfg.max_in_progress_per_profile,
                ..Default::default()
            };
            let tick_result = if cfg.dry_run {
                // Dry preview: factory never invoked, worker never
                // runs, nothing claimed (kernel dry tick).
                let noop = |_: &WorkerContext| WorkerOutcome::Cancelled {
                    reason: "kanban dry-run preview; worker never invoked".to_owned(),
                };
                dispatcher.tick_with_caps(&db, &noop, now, &tick_caps, true)
            } else {
                let worker = (self.factory)(&info, &db_path);
                dispatcher.tick_with_caps(&db, worker.as_ref(), now, &tick_caps, false)
            };
            match tick_result {
                Ok(result) => {
                    if result.dry_run {
                        eprintln!(
                            "hermes-agent gateway: kanban: profile {} dry-run preview: would_spawn={} would_promote={} would_reclaim={} skipped_per_profile_capped={} (nothing claimed)",
                            info.name,
                            result.would_spawn.len(),
                            result.promoted,
                            result.lease_expired,
                            result.skipped_per_profile_capped.len()
                        );
                    }
                    host_claimed += result.claimed;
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
                    outcomes.push((info.name.clone(), KanbanTickOutcome::Ran(Box::new(result))));
                }
                Err(error) => {
                    self.warn_once(&info.home, &format!("dispatch tick failed: {error}"));
                }
            }
        }
        outcomes
    }

    /// Book the slot's in-flight run as crashed (run-id
    /// fenced) and log the disposition. Used when the worker
    /// thread cannot settle its own run — it panicked, or it
    /// ignored cancellation past the shutdown grace. The fence
    /// makes this a no-op if the run was already settled, so
    /// driver and worker can never double-book. Every failure
    /// here is logged; nothing is discarded silently.
    fn book_slot_crashed(slot: &KanbanWorkerSlot, reason: &str) {
        let Some(run) = slot.snapshot() else {
            eprintln!(
                "hermes-agent gateway: kanban: {reason}; no in-flight run tracked, nothing to book"
            );
            return;
        };
        let db = match KanbanDb::open(&run.db_path) {
            Ok(db) => db,
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: kanban: {reason}; cannot open board {} to book crashed run {} for task {}: {error}",
                    run.db_path.display(),
                    run.run_id,
                    run.task_id
                );
                return;
            }
        };
        let dispatcher = Dispatcher {
            max_concurrency: 1,
            failure_limit: run.failure_limit,
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
        };
        match dispatcher.book_crashed(&db, &run.task_id, run.run_id, reason, now_unix()) {
            Ok(disposition) => {
                eprintln!(
                    "hermes-agent gateway: kanban: booked crashed run {} for task {} ({reason}): {disposition:?}",
                    run.run_id, run.task_id
                );
            }
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: kanban: {reason}; booking crashed run {} for task {} failed: {error}",
                    run.run_id, run.task_id
                );
            }
        }
        // Driver took responsibility for this run: clear the
        // slot (and drop the in-flight count) exactly once. A
        // detached worker settling later finds no matching run.
        slot.end(run.run_id);
    }

    /// Surface a blocking cycle's join result: a worker panic
    /// is logged with its payload and the in-flight run booked
    /// crashed (same fenced path as grace expiry) — never
    /// discarded, never left to lease expiry alone.
    fn handle_cycle_join(slot: &KanbanWorkerSlot, joined: Result<(), tokio::task::JoinError>) {
        match joined {
            Ok(()) => {}
            Err(error) if error.is_panic() => {
                let payload = panic_payload(error.into_panic());
                eprintln!("hermes-agent gateway: kanban: worker cycle panicked: {payload}");
                Self::book_slot_crashed(slot, &format!("worker panicked: {payload}"));
            }
            Err(error) => {
                eprintln!("hermes-agent gateway: kanban: worker cycle join cancelled: {error}");
            }
        }
    }

    /// Tick forever on the 60 s cadence until shutdown flips.
    /// Each cycle runs on the blocking pool: the sync cycle's
    /// production worker builds its own runtime and `block_on`s,
    /// which panics if called inline in this async context (after
    /// the claim and heartbeat start, before any booking).
    ///
    /// Shutdown during a cycle cancels the in-flight worker's
    /// token (cooperative stop at its next tool boundary) and
    /// waits up to the grace for the cycle to settle through
    /// the dispatcher. A worker still running after the grace
    /// is booked crashed from the driver (run-id fenced) and
    /// the blocking thread detached with an honest log — the
    /// fence makes its late booking a no-op. A panicking cycle
    /// takes the same fenced path immediately. Aborting this
    /// task outright still detaches the blocking cycle (tokio
    /// cannot cancel `spawn_blocking`); its heartbeat guard
    /// stops the lease thread however the turn exits.
    pub async fn run(self, shutdown_rx: ShutdownReceiver) {
        let driver = Arc::new(Mutex::new(self));
        loop {
            let (slot, grace) = {
                let driver = driver.lock().unwrap_or_else(|poison| poison.into_inner());
                (driver.slot.clone(), driver.shutdown_grace)
            };
            let shared = driver.clone();
            let now = now_unix();
            let mut handle = tokio::task::spawn_blocking(move || {
                let mut driver = shared.lock().unwrap_or_else(|poison| poison.into_inner());
                driver.tick_cycle_at(now);
            });
            tokio::select! {
                joined = &mut handle => {
                    Self::handle_cycle_join(&slot, joined);
                }
                _ = shutdown_waited(shutdown_rx.clone()) => {
                    // Latch BEFORE cancelling: the blocking cycle
                    // checks the latch before each new worker
                    // turn, so the grace window cannot start
                    // fresh work after this point.
                    slot.latch_shutdown();
                    slot.cancel_current();
                    match tokio::time::timeout(grace, &mut handle).await {
                        Ok(joined) => Self::handle_cycle_join(&slot, joined),
                        Err(_) => {
                            eprintln!(
                                "hermes-agent gateway: kanban: shutdown grace ({grace:?}) elapsed with the worker still running; booking its run crashed (run-id fenced) and detaching the blocking thread"
                            );
                            Self::book_slot_crashed(
                                &slot,
                                "worker did not stop within the shutdown grace after cancellation",
                            );
                        }
                    }
                    break;
                }
            }
            tokio::select! {
                _ = shutdown_waited(shutdown_rx.clone()) => break,
                _ = tokio::time::sleep(Duration::from_secs(KANBAN_DISPATCH_INTERVAL_SECS)) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_kanban::{CreateTask, TaskStatus};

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
    fn dry_run_config_previews_dispatch_and_claims_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "dry work");
        std::fs::write(root.join("config.yaml"), "kanban:\n  dry_run: true\n").unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        assert_eq!(outcomes.len(), 1, "dry profile yields a preview outcome");
        let KanbanTickOutcome::Ran(result) = &outcomes[0].1 else {
            panic!("expected Ran, got {:?}", outcomes[0].1);
        };
        assert!(result.dry_run, "{result:?}");
        assert_eq!(result.claimed, 0, "{result:?}");
        assert_eq!(
            result.would_spawn,
            vec![(task_id.clone(), String::new())],
            "{result:?}"
        );
        assert!(seen.lock().unwrap().is_empty(), "worker factory never ran");
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Ready
        );
    }

    #[test]
    fn max_spawn_config_bounds_board_tick() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        for i in 0..3 {
            seed_task(&root, &format!("spawn{i}"));
        }
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_spawn: 2\n  max_in_progress_per_profile: 5\n",
        )
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        let KanbanTickOutcome::Ran(result) = &outcomes[0].1 else {
            panic!("expected Ran, got {:?}", outcomes[0].1);
        };
        assert_eq!(result.done, 2, "max_spawn bound the board: {result:?}");
        assert_eq!(seen.lock().unwrap().len(), 2);
    }

    #[test]
    fn worker_env_scrubs_secrets_and_stamps_grant() {
        let ctx = WorkerContext {
            task_id: "t_1234abcd".into(),
            run_id: 7,
            claim_lock: "lock-xyz".into(),
            claim_expires: T0 + 900,
            assignee: Some("worker-a".into()),
            title: "t".into(),
            body: None,
            attempt_failures: 0,
        };
        let mut base = std::collections::BTreeMap::new();
        base.insert("PATH".into(), "/usr/bin".into());
        base.insert("LC_ALL".into(), "C.UTF-8".into());
        base.insert("OPENAI_API_KEY".into(), "sk-secret".into());
        base.insert("SOME_RANDOM_TOKEN".into(), "tok".into());
        base.insert("HERMES_KANBAN_TASK".into(), "t_inherited".into());
        let env = kanban_worker_env(
            &ctx,
            Path::new("/profiles/worker-a"),
            Path::new("/profiles/worker-a/kanban.db"),
            &base,
        );
        assert_eq!(env.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(env.get("LC_ALL").map(String::as_str), Some("C.UTF-8"));
        assert!(
            !env.contains_key("OPENAI_API_KEY"),
            "secret dropped: {env:?}"
        );
        assert!(
            !env.contains_key("SOME_RANDOM_TOKEN"),
            "unknown dropped: {env:?}"
        );
        assert_eq!(
            env.get("HERMES_KANBAN_TASK").map(String::as_str),
            Some("t_1234abcd"),
            "grant stamps over inherited value"
        );
        assert_eq!(
            env.get("HERMES_KANBAN_RUN_ID").map(String::as_str),
            Some("7")
        );
        assert_eq!(
            env.get("HERMES_KANBAN_CLAIM_LOCK").map(String::as_str),
            Some("lock-xyz")
        );
        assert_eq!(
            env.get("HERMES_HOME").map(String::as_str),
            Some("/profiles/worker-a")
        );
        let identity = kanban_worker_identity(&ctx);
        assert_eq!(identity.task_id, "t_1234abcd");
        assert_eq!(identity.run_id, Some(7));
    }

    #[test]
    fn worker_prompt_for_uses_kernel_context_and_identity_lines() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "contextual work");
        let ctx = WorkerContext {
            task_id: task_id.clone(),
            run_id: 3,
            claim_lock: "lock-1".into(),
            claim_expires: T0 + 900,
            assignee: None,
            title: "contextual work".into(),
            body: Some("details here".into()),
            attempt_failures: 0,
        };
        let prompt = build_kanban_worker_prompt_for(&root.join("kanban.db"), &ctx);
        assert!(prompt.contains("# Kanban task"), "{prompt}");
        assert!(prompt.contains("details here"), "{prompt}");
        assert!(prompt.contains("HERMES_KANBAN_TASK="), "{prompt}");
        assert!(prompt.contains("HERMES_KANBAN_RUN_ID=3"), "{prompt}");
        assert!(prompt.contains(KANBAN_DONE_PROTOCOL), "{prompt}");
        // The claim proof travels through the bound tool registry,
        // never through prompt text.
        assert!(!prompt.contains("lock-1"), "{prompt}");
        assert!(!prompt.contains("CLAIM_LOCK"), "{prompt}");
    }

    #[test]
    fn worker_board_grant_comes_from_checked_board_ref() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().canonicalize().unwrap();
        seed_task(&home, "default card");
        let (selected, grant) =
            worker_board_grant(&home, &home.join("kanban.db")).expect("default grant");
        assert_eq!(selected.dir, home.join("kanban"), "workspaces anchor");
        assert_eq!(grant.slug, "default");
        assert_eq!(grant.db_path, home.join("kanban.db"));
        assert_eq!(
            grant.attachments_root,
            home.join("kanban").join("attachments")
        );

        let ops = home.join("kanban").join("boards").join("ops");
        std::fs::create_dir_all(&ops).unwrap();
        std::fs::write(ops.join("board.json"), "{}").unwrap();
        KanbanDb::open(&ops.join("kanban.db")).unwrap();
        let (selected, grant) =
            worker_board_grant(&home, &ops.join("kanban.db")).expect("named grant");
        assert_eq!(selected.dir, ops, "workspaces anchor");
        assert_eq!(grant.slug, "ops");
        assert_eq!(grant.db_path, ops.join("kanban.db"));
        assert_eq!(grant.attachments_root, ops.join("attachments"));

        // A database outside this profile's boards is never granted.
        let foreign = tempfile::tempdir().unwrap();
        KanbanDb::open(&foreign.path().join("kanban.db")).unwrap();
        assert!(worker_board_grant(&home, &foreign.path().join("kanban.db")).is_err());
        // An archived board is refused through the checked selection.
        std::fs::write(ops.join("board.json"), r#"{"archived": true}"#).unwrap();
        assert!(worker_board_grant(&home, &ops.join("kanban.db")).is_err());
        // A malformed slug directory is refused before selection.
        let bad = home.join("kanban").join("boards").join("Bad Slug");
        std::fs::create_dir_all(&bad).unwrap();
        assert!(worker_board_grant(&home, &bad.join("kanban.db")).is_err());
    }

    #[test]
    fn worker_admission_captures_overrides_and_selects_assignee() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "override card");
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        let plain = db.get_task(&task_id).unwrap().unwrap();
        assert_eq!(capture_turn_overrides(&plain), None);
        db.set_model_override(&task_id, Some("card-model"), Some("anthropic"), T0)
            .unwrap();
        let card = db.get_task(&task_id).unwrap().unwrap();
        let captured = capture_turn_overrides(&card).expect("captured");
        assert_eq!(captured.model.as_deref(), Some("card-model"));
        assert_eq!(captured.provider.as_deref(), Some("anthropic"));
        // A later card edit does not reach the captured copy.
        db.set_model_override(&task_id, Some("other-model"), None, T0)
            .unwrap();
        assert_eq!(captured.model.as_deref(), Some("card-model"));

        std::fs::create_dir_all(root.join("profiles").join("coder")).unwrap();
        let owner = ProfileInfo {
            name: "default".to_owned(),
            home: root.clone(),
            root: root.clone(),
            python_root: None,
        };
        for assignee in [None, Some(""), Some("default")] {
            let selected = select_assignee_profile(&owner, None, assignee).unwrap();
            assert_eq!(
                (selected.name.as_str(), selected.home.as_path()),
                ("default", root.as_path()),
                "{assignee:?} runs as the board owner"
            );
        }
        let coder = select_assignee_profile(&owner, None, Some("coder")).unwrap();
        assert_eq!(coder.name, "coder");
        assert_eq!(coder.home, root.join("profiles").join("coder"));
        assert!(select_assignee_profile(&owner, None, Some("ghost")).is_err());
    }

    #[test]
    fn production_worker_refuses_unknown_assignee_as_infrastructure() {
        // An assignee whose profile cannot be loaded is unresolved
        // configuration: the typed infrastructure refusal (exit 78)
        // sticky-blocks the card, no turn starts, the slot balances.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(&root).unwrap();
        let task_id = {
            let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
            db.create_task(
                &CreateTask {
                    title: "ghost work".to_owned(),
                    assignee: Some("ghost".to_owned()),
                    ..Default::default()
                },
                T0,
            )
            .unwrap()
            .id
        };
        let slot = Arc::new(KanbanWorkerSlot::new());
        let mut drv = KanbanDriver::with_worker_factory(
            root.clone(),
            None,
            production_worker_factory_with_slot(
                Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars(
                    std::iter::empty::<(&str, &str)>(),
                )),
                slot.clone(),
                None,
            ),
        );
        drv.slot = slot.clone();
        drv.tick_cycle_at(T0 + 60);
        let task = KanbanDb::open(&root.join("kanban.db"))
            .unwrap()
            .get_task(&task_id)
            .unwrap()
            .unwrap();
        assert_eq!(task.status, TaskStatus::Blocked, "{task:?}");
        assert!(
            task.last_failure_error
                .as_deref()
                .is_some_and(|e| e.contains("ghost")),
            "{task:?}"
        );
        assert_eq!(slot.in_flight_count(), 0, "no run left registered");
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
    fn host_wide_cap_bounds_total_claims_across_profiles_per_cycle() {
        // Two boards, generous per-profile caps, host-wide cap 1:
        // exactly one task may be claimed across BOTH profiles in
        // one cycle; the other board's task stays ready.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_task(&root, "default work");
        let other_home = root.join("profiles").join("other");
        seed_task(&other_home, "other work");
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_in_progress: 1\n  max_in_progress_per_profile: 4\n",
        )
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        drv.tick_cycle_at(T0 + 60);
        let done_total = [root.clone(), other_home.clone()]
            .iter()
            .map(|home| {
                KanbanDb::open(&home.join("kanban.db"))
                    .unwrap()
                    .count_status(TaskStatus::Done)
                    .unwrap()
            })
            .sum::<i64>();
        assert_eq!(done_total, 1, "host-wide cap 1 across profiles");
        assert_eq!(seen.lock().unwrap().len(), 1);
        let ready_total = [root.clone(), other_home.clone()]
            .iter()
            .map(|home| {
                KanbanDb::open(&home.join("kanban.db"))
                    .unwrap()
                    .count_status(TaskStatus::Ready)
                    .unwrap()
            })
            .sum::<i64>();
        assert_eq!(ready_total, 1, "the capped-out task stays ready");

        // Next cycle the remaining task may claim (cap is per cycle).
        drv.tick_cycle_at(T0 + 120);
        let done_total = [root, other_home]
            .iter()
            .map(|home| {
                KanbanDb::open(&home.join("kanban.db"))
                    .unwrap()
                    .count_status(TaskStatus::Done)
                    .unwrap()
            })
            .sum::<i64>();
        assert_eq!(done_total, 2);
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
            "kanban:\n  max_in_progress_per_profile: 4\n  max_in_progress: 7\n  max_spawn: 9\n  failure_limit: 3\n",
        )
        .unwrap();
        let cfg = KanbanDaemonConfig::at(cfg_home.path());
        assert_eq!(cfg.max_in_progress_per_profile, Some(4));
        assert_eq!(cfg.max_in_progress, Some(7));
        assert_eq!(cfg.max_spawn, Some(9));
        assert_eq!(cfg.failure_limit, Some(3));
        assert!(!cfg.dry_run);
    }

    /// Production-shaped worker double: like
    /// `ProductionKanbanWorker`, it runs a heartbeat thread under
    /// a [`HeartbeatGuard`] and owns a current-thread runtime it
    /// `block_on`s inside the sync `run` — the exact shape that
    /// panicked when the async driver called the sync cycle
    /// inline.
    struct ProdShapedWorker {
        started: Arc<AtomicBool>,
        heartbeat_exited: Arc<AtomicBool>,
        turn_delay: Duration,
    }

    impl WorkerFn for ProdShapedWorker {
        fn run(&self, _ctx: &WorkerContext) -> WorkerOutcome {
            self.started.store(true, Ordering::SeqCst);
            let stop = Arc::new(AtomicBool::new(false));
            let exited = self.heartbeat_exited.clone();
            let thread_stop = stop.clone();
            let handle = std::thread::spawn(move || {
                while !thread_stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                exited.store(true, Ordering::SeqCst);
            });
            let _guard = HeartbeatGuard::new(stop, handle);
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("worker runtime builds");
            let delay = self.turn_delay;
            runtime.block_on(async move {
                tokio::time::sleep(delay).await;
            });
            WorkerOutcome::Done {
                result: Some("did the work".to_owned()),
                summary: None,
                observed_pr_head_sha: None,
            }
        }
    }

    fn prod_shaped_factory(
        started: Arc<AtomicBool>,
        heartbeat_exited: Arc<AtomicBool>,
        turn_delay: Duration,
    ) -> Arc<KanbanWorkerFactory> {
        Arc::new(
            move |_info: &ProfileInfo, _db: &Path| -> Arc<dyn WorkerFn> {
                Arc::new(ProdShapedWorker {
                    started: started.clone(),
                    heartbeat_exited: heartbeat_exited.clone(),
                    turn_delay,
                })
            },
        )
    }

    async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !condition() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for {what}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn async_driver_completes_task_with_prod_shaped_blockon_worker() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "async work");
        let started = Arc::new(AtomicBool::new(false));
        let heartbeat_exited = Arc::new(AtomicBool::new(false));
        let factory = prod_shaped_factory(
            started.clone(),
            heartbeat_exited.clone(),
            Duration::from_millis(20),
        );
        let drv = KanbanDriver::with_worker_factory(root.clone(), None, factory);
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(drv.run(shutdown_rx));
        // The claimed task must book Done through the real async
        // driver. Against the inline-call bug the worker's
        // `block_on` panicked inside the runtime, the driver
        // task died after claim+heartbeat, and nothing booked.
        let db_path = root.join("kanban.db");
        let probe_id = task_id.clone();
        wait_until("task booked done", move || {
            KanbanDb::open(&db_path)
                .ok()
                .and_then(|db| db.get_task(&probe_id).ok().flatten())
                .is_some_and(|task| task.status == TaskStatus::Done)
        })
        .await;
        assert!(started.load(Ordering::SeqCst), "worker ran");
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("driver exits promptly on shutdown")
            .expect("driver task must not panic");
        assert!(
            heartbeat_exited.load(Ordering::SeqCst),
            "heartbeat guard stopped the heartbeat thread"
        );
    }

    #[tokio::test]
    async fn aborting_driver_mid_worker_still_stops_heartbeat() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let _task_id = seed_task(&root, "cancelled work");
        let started = Arc::new(AtomicBool::new(false));
        let heartbeat_exited = Arc::new(AtomicBool::new(false));
        let factory = prod_shaped_factory(
            started.clone(),
            heartbeat_exited.clone(),
            Duration::from_millis(500),
        );
        let drv = KanbanDriver::with_worker_factory(root, None, factory);
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(drv.run(shutdown_rx));
        let started_probe = started.clone();
        wait_until("worker started", move || {
            started_probe.load(Ordering::SeqCst)
        })
        .await;
        // Cancel the async driver mid-turn. The blocking cycle
        // is detached (not cancelled): the worker finishes its
        // turn on its thread and the heartbeat guard must still
        // stop the heartbeat thread when the worker scope exits.
        handle.abort();
        let _ = handle.await;
        let exited_probe = heartbeat_exited.clone();
        wait_until("heartbeat stopped after abort", move || {
            exited_probe.load(Ordering::SeqCst)
        })
        .await;
    }

    #[test]
    fn heartbeat_guard_stops_thread_on_unwind() {
        let exited = Arc::new(AtomicBool::new(false));
        let exited_thread = exited.clone();
        let join = std::thread::spawn(move || {
            let stop = Arc::new(AtomicBool::new(false));
            let thread_stop = stop.clone();
            let handle = std::thread::spawn(move || {
                while !thread_stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                exited_thread.store(true, Ordering::SeqCst);
            });
            let _guard = HeartbeatGuard::new(stop, handle);
            panic!("simulated worker unwind");
        });
        assert!(join.join().is_err(), "worker thread panicked as simulated");
        assert!(
            exited.load(Ordering::SeqCst),
            "guard drop during unwind stopped the heartbeat thread"
        );
    }

    #[test]
    fn production_worker_outcome_books_done_only_on_mutating_evidence() {
        use hermes_agent::turn_factory::{ToolEvidence, UnattendedTurnOutcome};
        fn outcome(
            completed: bool,
            evidence: &[(&str, bool)],
        ) -> Result<UnattendedTurnOutcome, String> {
            Ok(UnattendedTurnOutcome {
                text: "did the work".to_owned(),
                completed,
                interrupted: false,
                turn_exit_reason: "text_response".to_owned(),
                evidence: evidence
                    .iter()
                    .map(|(name, success)| ToolEvidence {
                        name: (*name).to_owned(),
                        success: *success,
                    })
                    .collect(),
                tools_attempted: evidence.len(),
                tools_blocked: 0,
            })
        }
        // Turn failure (runner Err) books Failed.
        assert!(matches!(
            production_worker_outcome(Err("transport exploded".to_owned())),
            WorkerOutcome::Failed { .. }
        ));
        // Text-only completion books Crashed, never Done.
        assert!(matches!(
            production_worker_outcome(outcome(true, &[])),
            WorkerOutcome::Crashed { .. }
        ));
        // Read-only completion books Crashed.
        assert!(matches!(
            production_worker_outcome(outcome(true, &[("read_file", true)])),
            WorkerOutcome::Crashed { .. }
        ));
        // Terminal nonzero exit (failed evidence) books Crashed.
        assert!(matches!(
            production_worker_outcome(outcome(true, &[("terminal", false)])),
            WorkerOutcome::Crashed { .. }
        ));
        // Successful mutating work books Done with the reply text.
        match production_worker_outcome(outcome(true, &[("write_file", true)])) {
            WorkerOutcome::Done { result, .. } => {
                assert_eq!(result.as_deref(), Some("did the work"));
            }
            other => panic!("expected Done, got {other:?}"),
        }
        // Incomplete turn books Failed even with mutating evidence.
        match production_worker_outcome(outcome(false, &[("write_file", true)])) {
            WorkerOutcome::Failed { error, .. } => {
                assert!(error.contains("incomplete turn"), "{error}");
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[test]
    fn heartbeat_lease_loss_cancels_worker_token() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let task_id = seed_task(home, "lease work");
        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        let claimed = db
            .claim_task(&task_id, Some("worker"), 900, None, T0)
            .unwrap()
            .expect("claim lands");
        assert!(!claimed.claim_lock.is_empty(), "claim carries a lock");
        let token = hermes_agent::CancellationToken::new();
        let stop = Arc::new(AtomicBool::new(false));
        // Wrong claim lock: the first heartbeat reports lost
        // ownership and must cancel the worker token (interval
        // 0 = heartbeat immediately).
        let handle = ProductionKanbanWorker::spawn_heartbeat(
            home.join("kanban.db"),
            task_id,
            "not-the-claim-lock".to_owned(),
            stop.clone(),
            token.clone(),
            0,
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !token.is_cancelled() {
            assert!(
                std::time::Instant::now() < deadline,
                "lease loss must cancel the worker token"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        stop.store(true, Ordering::SeqCst);
        handle.join().expect("heartbeat thread exits");
    }

    /// Worker double honouring the slot token: registers its
    /// run, then parks until cancelled (or `natural` elapses),
    /// settling as Cancelled when the token fires.
    struct CooperativeWorker {
        slot: Arc<KanbanWorkerSlot>,
        db_path: PathBuf,
        started: Arc<AtomicBool>,
    }

    impl WorkerFn for CooperativeWorker {
        fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
            let token = self
                .slot
                .begin(ctx.task_id.clone(), ctx.run_id, self.db_path.clone());
            self.started.store(true, Ordering::SeqCst);
            let outcome = loop {
                if token.is_cancelled() {
                    break WorkerOutcome::Cancelled {
                        reason: "cancelled via driver token".to_owned(),
                    };
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            self.slot.end(ctx.run_id);
            outcome
        }
    }

    fn cooperative_factory(
        slot: Arc<KanbanWorkerSlot>,
        started: Arc<AtomicBool>,
    ) -> Arc<KanbanWorkerFactory> {
        Arc::new(
            move |_info: &ProfileInfo, db_path: &Path| -> Arc<dyn WorkerFn> {
                Arc::new(CooperativeWorker {
                    slot: slot.clone(),
                    db_path: db_path.to_path_buf(),
                    started: started.clone(),
                })
            },
        )
    }

    fn task_status(db_path: &Path, task_id: &str) -> Option<TaskStatus> {
        KanbanDb::open(db_path)
            .ok()
            .and_then(|db| db.get_task(task_id).ok().flatten())
            .map(|task| task.status)
    }

    #[tokio::test]
    async fn shutdown_cancels_cooperative_worker_within_grace() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "cooperative work");
        let started = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen);
        drv.factory = cooperative_factory(drv.slot.clone(), started.clone());
        drv.shutdown_grace = Duration::from_secs(5);
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(drv.run(shutdown_rx));
        let started_probe = started.clone();
        wait_until("cooperative worker started", move || {
            started_probe.load(Ordering::SeqCst)
        })
        .await;
        let began = std::time::Instant::now();
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("driver exits promptly once the worker observes cancellation")
            .expect("driver task must not panic");
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "cooperative cancel settled well inside the grace: {:?}",
            began.elapsed()
        );
        let status = task_status(&root.join("kanban.db"), &task_id);
        assert_eq!(
            status,
            Some(TaskStatus::Ready),
            "cancelled run requeues, never done: {status:?}"
        );
    }

    /// Worker double ignoring the token: runs to completion of
    /// its natural duration however long that takes.
    struct StubbornWorker {
        slot: Arc<KanbanWorkerSlot>,
        db_path: PathBuf,
        started: Arc<AtomicBool>,
        natural: Duration,
    }

    impl WorkerFn for StubbornWorker {
        fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
            let _token = self
                .slot
                .begin(ctx.task_id.clone(), ctx.run_id, self.db_path.clone());
            self.started.store(true, Ordering::SeqCst);
            std::thread::sleep(self.natural);
            self.slot.end(ctx.run_id);
            WorkerOutcome::Done {
                result: Some("did the work".to_owned()),
                summary: None,
                observed_pr_head_sha: None,
            }
        }
    }

    #[tokio::test]
    async fn shutdown_grace_expiry_books_crashed_and_detaches() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "stubborn work");
        let started = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen);
        let slot = drv.slot.clone();
        let started_worker = started.clone();
        drv.factory = Arc::new(
            move |_info: &ProfileInfo, db_path: &Path| -> Arc<dyn WorkerFn> {
                Arc::new(StubbornWorker {
                    slot: slot.clone(),
                    db_path: db_path.to_path_buf(),
                    started: started_worker.clone(),
                    natural: Duration::from_secs(3),
                })
            },
        );
        drv.shutdown_grace = Duration::from_millis(200);
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(drv.run(shutdown_rx));
        let started_probe = started.clone();
        wait_until("stubborn worker started", move || {
            started_probe.load(Ordering::SeqCst)
        })
        .await;
        let began = std::time::Instant::now();
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("driver exits after the grace, not after the worker's natural run")
            .expect("driver task must not panic");
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "grace expiry detached promptly: {:?}",
            began.elapsed()
        );
        // The driver booked the run crashed (fenced): the task
        // left Running and was NOT booked done by the detached
        // worker's late completion.
        let db_path = root.join("kanban.db");
        let probe_id = task_id.clone();
        wait_until("crashed run booked by driver", move || {
            task_status(&db_path, &probe_id).is_some_and(|s| s != TaskStatus::Running)
        })
        .await;
        assert_eq!(
            task_status(&root.join("kanban.db"), &task_id),
            Some(TaskStatus::Ready),
            "crashed booking requeues the task"
        );
    }

    /// Worker double panicking on its first run only.
    struct PanickingWorker {
        slot: Arc<KanbanWorkerSlot>,
        db_path: PathBuf,
        started: Arc<AtomicBool>,
        panicked: Arc<AtomicBool>,
    }

    impl WorkerFn for PanickingWorker {
        fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
            let _token = self
                .slot
                .begin(ctx.task_id.clone(), ctx.run_id, self.db_path.clone());
            self.started.store(true, Ordering::SeqCst);
            if !self.panicked.swap(true, Ordering::SeqCst) {
                panic!("simulated worker panic");
            }
            self.slot.end(ctx.run_id);
            WorkerOutcome::Done {
                result: Some("did the work".to_owned()),
                summary: None,
                observed_pr_head_sha: None,
            }
        }
    }

    #[tokio::test]
    async fn worker_panic_books_crashed_from_driver() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "panicking work");
        let started = Arc::new(AtomicBool::new(false));
        let panicked = Arc::new(AtomicBool::new(false));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen);
        let slot = drv.slot.clone();
        let started_worker = started.clone();
        let panicked_worker = panicked.clone();
        drv.factory = Arc::new(
            move |_info: &ProfileInfo, db_path: &Path| -> Arc<dyn WorkerFn> {
                Arc::new(PanickingWorker {
                    slot: slot.clone(),
                    db_path: db_path.to_path_buf(),
                    started: started_worker.clone(),
                    panicked: panicked_worker.clone(),
                })
            },
        );
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let handle = tokio::spawn(drv.run(shutdown_rx));
        let started_probe = started.clone();
        wait_until("panicking worker started", move || {
            started_probe.load(Ordering::SeqCst)
        })
        .await;
        // After the panic the driver books the run crashed
        // (fenced): status leaves Running without Done. The
        // claim precedes `started`, so Running holds until the
        // crash booking lands — no false-positive window.
        let db_path = root.join("kanban.db");
        let probe_id = task_id.clone();
        wait_until("crashed run booked after panic", move || {
            task_status(&db_path, &probe_id).is_some_and(|s| s != TaskStatus::Running)
        })
        .await;
        assert!(panicked.load(Ordering::SeqCst), "worker actually panicked");
        assert_eq!(
            task_status(&root.join("kanban.db"), &task_id),
            Some(TaskStatus::Ready),
            "panic crash booking requeues the task, never done"
        );
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(5), handle)
            .await
            .expect("driver exits on shutdown after panic booking")
            .expect("driver task must not panic");
    }

    #[test]
    fn latched_shutdown_skips_cycle_claims_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "latched work");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        drv.slot.latch_shutdown();
        assert!(drv.slot.is_shutdown());
        let outcomes = drv.tick_cycle_at(T0 + 60);
        assert!(
            outcomes.is_empty(),
            "latched cycle ticks nothing: {outcomes:?}"
        );
        assert!(seen.lock().unwrap().is_empty(), "worker never ran");
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Ready
        );
    }

    #[test]
    fn slot_in_flight_counts_begin_to_settle_exactly_once() {
        let slot = KanbanWorkerSlot::new();
        let dir = tempfile::tempdir().unwrap();
        let _token = slot.begin("t1".to_owned(), 42, dir.path().join("kanban.db"));
        assert_eq!(slot.in_flight_count(), 1);
        slot.end(999);
        assert_eq!(slot.in_flight_count(), 1, "foreign run_id never decrements");
        slot.end(42);
        assert_eq!(slot.in_flight_count(), 0);
        slot.end(42);
        assert_eq!(
            slot.in_flight_count(),
            0,
            "double settle never goes negative"
        );
    }

    #[test]
    fn heartbeat_board_open_failure_cancels_worker_token() {
        let dir = tempfile::tempdir().unwrap();
        // A regular file as the parent dir makes board open fail.
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        let bad_db = blocker.join("kanban.db");
        let cancel = hermes_agent::CancellationToken::new();
        let handle = ProductionKanbanWorker::spawn_heartbeat(
            bad_db,
            "t1".to_owned(),
            "claim".to_owned(),
            Arc::new(AtomicBool::new(false)),
            cancel.clone(),
            60,
        );
        handle.join().expect("heartbeat thread exits");
        assert!(
            cancel.is_cancelled(),
            "board-open failure cancels the worker turn instead of only logging"
        );
    }

    #[test]
    fn host_cap_counts_running_rows_on_other_boards() {
        // Host cap 1 already consumed by a RUNNING claim on the
        // other board: neither board may claim this cycle.
        // (Pre-fix accounting counted only this-cycle claims,
        // so the default board claimed anyway.)
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_task(&root, "default work");
        let other_home = root.join("profiles").join("other");
        let other_task = seed_task(&other_home, "other work");
        {
            let db = KanbanDb::open(&other_home.join("kanban.db")).unwrap();
            let claim = db
                .claim_task(&other_task, Some("external-worker"), 3600, None, T0)
                .unwrap()
                .expect("external claim lands");
            assert_eq!(claim.claim_expires, T0 + 3600);
        }
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_in_progress: 1\n  max_in_progress_per_profile: 4\n",
        )
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        drv.tick_cycle_at(T0 + 60);
        assert!(
            seen.lock().unwrap().is_empty(),
            "host cap already consumed by running work elsewhere"
        );
        let db = KanbanDb::open(&root.join("kanban.db")).unwrap();
        assert_eq!(db.count_status(TaskStatus::Ready).unwrap(), 1);
        assert_eq!(db.count_status(TaskStatus::Done).unwrap(), 0);
    }

    #[test]
    fn board_order_rotates_per_cycle_so_later_profiles_are_not_starved() {
        // Host cap 1 per cycle. Cycle 1: default (counter start)
        // claims. Cycle 2 (rotated): other first claims, the new
        // default task waits. Cycle 3 (rotated back): default.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_task(&root, "default one");
        let other_home = root.join("profiles").join("other");
        seed_task(&other_home, "other work");
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_in_progress: 1\n  max_in_progress_per_profile: 4\n",
        )
        .unwrap();
        let done = |home: &Path| {
            KanbanDb::open(&home.join("kanban.db"))
                .unwrap()
                .count_status(TaskStatus::Done)
                .unwrap()
        };
        let ready = |home: &Path| {
            KanbanDb::open(&home.join("kanban.db"))
                .unwrap()
                .count_status(TaskStatus::Ready)
                .unwrap()
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        drv.tick_cycle_at(T0 + 60);
        assert_eq!(
            (done(&root), done(&other_home)),
            (1, 0),
            "cycle 1: default first"
        );
        seed_task(&root, "default two");
        drv.tick_cycle_at(T0 + 120);
        assert_eq!(
            (done(&root), done(&other_home), ready(&root)),
            (1, 1, 1),
            "cycle 2 rotated: other first claims, default waits"
        );
        drv.tick_cycle_at(T0 + 180);
        assert_eq!(
            (done(&root), done(&other_home)),
            (2, 1),
            "cycle 3 rotated back: default claims"
        );
    }

    #[test]
    fn production_worker_refuses_to_start_when_shutdown_latched() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let slot = Arc::new(KanbanWorkerSlot::new());
        slot.latch_shutdown();
        let factory = production_worker_factory_with_slot(
            Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
            slot.clone(),
            None,
        );
        let info = ProfileInfo {
            name: "default".to_owned(),
            home: root.clone(),
            root: root.clone(),
            python_root: None,
        };
        let worker = factory(&info, &root.join("kanban.db"));
        let ctx = WorkerContext {
            task_id: "t1".to_owned(),
            run_id: 7,
            claim_lock: "lock".to_owned(),
            claim_expires: T0 + 900,
            assignee: None,
            title: "work".to_owned(),
            body: None,
            attempt_failures: 0,
        };
        let outcome = worker.run(&ctx);
        assert!(
            matches!(outcome, WorkerOutcome::Cancelled { .. }),
            "latched worker must not start a turn: {outcome:?}"
        );
        assert_eq!(slot.in_flight_count(), 0, "no run registered");
    }
}
