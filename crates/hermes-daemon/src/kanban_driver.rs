//! Kanban daemon driver: one unattended dispatch tick per
//! live board every 60 s (upstream gateway-embedded
//! dispatcher cadence, `kanban.dispatch_interval_seconds`
//! default 60), under a per-board flock.
//!
//! Each cycle ticks every live board of every profile whose
//! `kanban.dispatch_in_gateway` is not false: the default board when
//! `<home>/kanban.db` exists (an absent one is skipped silently and
//! never initialized, like the cron ticker skips profiles with no
//! `cron.db`), then every published, unarchived named board
//! (`kanban_boards::discover_boards`; archived boards are never
//! ticked). Each board tick (`KanbanDriver::tick_board_at`, also the
//! dashboard's targeted dispatch kernel, which returns a
//! [`DispatchReport`] receipt):
//! 1. Lock ordering, always — the owner profile's board lifecycle
//!    lock (shared, bounded wait), then the host dispatch lock
//!    `<root>/kanban/host-dispatch.lock` (only while a finite host cap
//!    is computed and enforced), then the board's
//!    `<kanban.db>.dispatch.lock`; the dispatch locks are taken
//!    non-blocking (upstream `_dispatch_tick_lock` semantics). The
//!    lifecycle hold ends once the dispatch locks are held, before any
//!    worker runs. Any held lock skips the board honestly
//!    (`skipped_locked`, nothing read or written) — the CAS claim stays
//!    the correctness backstop either way.
//! 2. Preflight: build a chat transport without touching the
//!    board; a missing provider key skips the profile without
//!    burning task attempts (warned once per home).
//! 3. Routing: a card whose assignee names no installed profile is
//!    `skipped_nonspawnable` and never claimed; with a valid
//!    `kanban.default_assignee`, still-unassigned ready cards get it
//!    (CAS, real ticks only) before any claim; with none configured an
//!    unassigned card runs as the board owner.
//! 4. `Dispatcher::tick_with_policy` (recompute → reclaim expired leases →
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
//! A targeted tick spawns at most `max_spawn.min(board_bound)`.
//! `kanban.dry_run: true` (or a dry query) runs a real dry tick on a
//! read-only connection: would-spawn is previewed and logged,
//! nothing is written or claimed, no dispatch lock is taken, and the
//! worker factory is never invoked (nor the transport preflighted).
//! `kanban.max_in_progress` (host-wide) is enforced across
//! profiles when set in any profile's `config.yaml`, under the host
//! dispatch lock: at each board decision the accounted total is
//! RUNNING rows across ALL live boards (read-only counts of persisted
//! claims, including other drivers' and still-running work) plus the
//! shared in-flight worker count plus claims this driver already made
//! this cycle; a board whose share would exceed the cap is skipped
//! (logged). Board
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

use axum::http::StatusCode;
use axum::response::Response;
use hermes_kanban::dispatch::DispatchEligibility;
use hermes_kanban::{
    DEFAULT_CLAIM_TTL_SECONDS, DEFAULT_FAILURE_LIMIT, DONE_GATE_REFUSAL, Dispatcher, KanbanDb,
    KanbanWorkerIdentity, TERMINAL_PROVIDER_EXIT_CODE, Task, TaskStatus, TickCaps, TickResult,
    WorkerContext, WorkerFn, WorkerOutcome, now_unix,
};

use crate::ShutdownReceiver;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};
use crate::dashboard_api_kanban::{KResult, board_error, detail};
use crate::kanban_boards::{
    BoardError, BoardRef, DEFAULT_BOARD, Entry, KANBAN_DIR, board_for_slug, board_lifecycle_lock,
    check_sidecars, discover_boards, ensure_private_dir, entry, open_board_snapshot,
    open_lock_file, storage,
};
use crate::kanban_tick_report::{DispatchReport, SpawnedWorker};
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

/// Host dispatch lock file, in `<root>/kanban` (see
/// [`host_dispatch_lock_path`]).
const HOST_DISPATCH_LOCK_FILE: &str = "host-dispatch.lock";

/// The board dispatch lock path for one `kanban.db` path
/// (upstream `db_path.name + ".dispatch.lock"` in the same dir).
pub fn dispatch_lock_path(db_path: &Path) -> PathBuf {
    let file_name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "kanban.db".to_owned());
    db_path.with_file_name(format!("{file_name}{KANBAN_DISPATCH_LOCK_SUFFIX}"))
}

/// The host dispatch lock, `<root>/kanban/host-dispatch.lock`: held
/// (non-blocking, exclusive) by every real board tick while a finite
/// host-wide cap (`kanban.max_in_progress`) is computed and enforced,
/// so two dispatchers on this host never claim against the same
/// capacity. Taken after the owner profile's lifecycle lock and before
/// the board's dispatch lock (module docs, "Lock ordering").
pub fn host_dispatch_lock_path(root: &Path) -> PathBuf {
    root.join(crate::kanban_boards::KANBAN_DIR)
        .join(HOST_DISPATCH_LOCK_FILE)
}

/// Total RUNNING rows across every existing board (fresh read-only
/// snapshots: counting never writes another board, whose dispatch
/// lock this driver does not hold). A board that fails to
/// open/count is logged and counts 0 for that board — the cap is a
/// concurrency bound, and the CAS claim + lease remain the
/// correctness backstop.
fn running_across_boards(board_paths: &[PathBuf]) -> i64 {
    let mut total: i64 = 0;
    for path in board_paths {
        match KanbanDb::open_existing_read_only(path) {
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// `kanban.dispatch_in_gateway` (default true): whether the
    /// gateway's timer dispatches this profile's boards. Only the
    /// timer checks it; an explicit dashboard dispatch is not gated.
    pub dispatch_in_gateway: bool,
    /// `kanban.default_assignee`, trimmed; `None` when absent, blank
    /// or not a string. Applied to unassigned ready cards before a
    /// real tick claims, when it names an installed profile.
    pub default_assignee: Option<String>,
}

impl Default for KanbanDaemonConfig {
    fn default() -> Self {
        Self {
            max_in_progress_per_profile: None,
            max_in_progress: None,
            max_spawn: None,
            failure_limit: None,
            dry_run: false,
            dispatch_in_gateway: DEFAULT_DISPATCH_IN_GATEWAY,
            default_assignee: None,
        }
    }
}

/// `kanban.dispatch_in_gateway` when unset: the gateway dispatches.
const DEFAULT_DISPATCH_IN_GATEWAY: bool = true;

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
            dispatch_in_gateway: section
                .and_then(|s| s.get("dispatch_in_gateway"))
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(DEFAULT_DISPATCH_IN_GATEWAY),
            default_assignee: section
                .and_then(|s| s.get("default_assignee"))
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned),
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
    /// The owned workspace the production worker resolved for its
    /// current run, keyed by run id: the driver's recording wrapper
    /// takes it when the invocation returns, so a dispatch receipt
    /// names the workspace the turn really used (never a guess).
    workspace: Mutex<Option<(i64, PathBuf)>>,
}

impl KanbanWorkerSlot {
    fn new() -> Self {
        Self {
            current: Mutex::new(None),
            failure_limit: Mutex::new(DEFAULT_FAILURE_LIMIT),
            shutdown: AtomicBool::new(false),
            in_flight: AtomicI64::new(0),
            workspace: Mutex::new(None),
        }
    }

    /// Record the workspace resolved for `run_id` (replacing any
    /// earlier run's note, which its own invocation already took or
    /// never will: runs are sequential per driver).
    fn note_workspace(&self, run_id: i64, workspace: PathBuf) {
        *self
            .workspace
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some((run_id, workspace));
    }

    /// Take the workspace noted for exactly `run_id`; another run's
    /// note is left untouched.
    fn take_workspace(&self, run_id: i64) -> Option<PathBuf> {
        let mut noted = self
            .workspace
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if noted
            .as_ref()
            .is_some_and(|(noted_run, _)| *noted_run == run_id)
        {
            noted.take().map(|(_, path)| path)
        } else {
            None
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
                // The dispatch receipt names this workspace for the run
                // (`DispatchReport::spawned`), taken by the driver's
                // recording wrapper when this invocation returns.
                if let Some(slot) = &self.slot {
                    slot.note_workspace(ctx.run_id, workspace.clone());
                }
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

/// Wraps one board tick's worker and records every invocation the
/// dispatcher actually makes — `[task_id, assignee, workspace]`, taken
/// as the invocation returns — so a dispatch receipt lists only workers
/// that really ran (a claim lost to a race, a dry preview or a skipped
/// card never reaches `run`). The workspace is the one the production
/// worker noted in the driver's slot for this run, if any.
struct RecordingWorker<'a> {
    inner: &'a dyn WorkerFn,
    slot: &'a KanbanWorkerSlot,
    spawned: Mutex<Vec<SpawnedWorker>>,
}

impl<'a> RecordingWorker<'a> {
    fn new(inner: &'a dyn WorkerFn, slot: &'a KanbanWorkerSlot) -> Self {
        Self {
            inner,
            slot,
            spawned: Mutex::new(Vec::new()),
        }
    }

    fn into_spawned(self) -> Vec<SpawnedWorker> {
        self.spawned
            .into_inner()
            .unwrap_or_else(|poison| poison.into_inner())
    }
}

impl WorkerFn for RecordingWorker<'_> {
    fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
        let outcome = self.inner.run(ctx);
        let workspace = self
            .slot
            .take_workspace(ctx.run_id)
            .map(|path| path.to_string_lossy().into_owned());
        self.spawned
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push((
                ctx.task_id.clone(),
                ctx.assignee.clone().unwrap_or_default(),
                workspace,
            ));
        outcome
    }
}

/// Every profile a driver serves with its live boards (or why they
/// could not be listed), plus the host-wide view.
struct Survey {
    profiles: Vec<(ProfileInfo, Result<Vec<BoardRef>, BoardError>)>,
    view: HostView,
}

/// What a board tick needs to know about the whole host.
struct HostView {
    /// Installed profile names (the assignees a worker can run as).
    roster: HashSet<String>,
    /// `kanban.max_in_progress` of the first profile that sets it.
    host_cap: Option<usize>,
    /// Every live board database, for RUNNING totals.
    board_dbs: Vec<PathBuf>,
}

/// One board tick's result: the kernel accounting when the kernel
/// ran (the timer's [`KanbanTickOutcome`]), and its receipt.
struct BoardTick {
    result: Option<TickResult>,
    report: DispatchReport,
}

impl BoardTick {
    fn locked(dry_run: bool) -> Self {
        Self {
            result: None,
            report: DispatchReport::skipped_locked(dry_run),
        }
    }

    fn idle(dry_run: bool) -> Self {
        Self {
            result: None,
            report: DispatchReport::idle(dry_run),
        }
    }

    /// The timer's outcome entry: a lost lock or a kernel run; a board
    /// with nothing to tick (no database yet, host cap accounted)
    /// produces none, as before.
    fn outcome(self) -> Option<KanbanTickOutcome> {
        if self.report.skipped_locked {
            Some(KanbanTickOutcome::SkippedLocked)
        } else {
            self.result
                .map(|result| KanbanTickOutcome::Ran(Box::new(result)))
        }
    }
}

/// Why one board tick did not run. The timer warns once per board;
/// the targeted path answers with a scrubbed response (the detail
/// goes to the daemon log, never to the client).
#[derive(Debug)]
enum BoardTickError {
    /// Shutdown latched: nothing further is claimed.
    Shutdown,
    /// The board's profile home is not one this driver serves.
    NotServed,
    /// The owner profile's transport configuration is unresolved.
    Preflight(String),
    /// Board selection or lifecycle refusal (missing, archived,
    /// refused symlink, storage), already logged by the selector.
    Board(BoardError),
    /// A lock, database or kernel failure, with its log text.
    Storage(String),
}

/// Client detail of a targeted tick refused by preflight.
const PREFLIGHT_REFUSED_DETAIL: &str = "kanban dispatcher cannot run workers for this profile: its provider configuration is unresolved";
/// Client detail of a targeted tick during shutdown.
const SHUTDOWN_DETAIL: &str = "kanban dispatcher is shutting down";

impl BoardTickError {
    fn log_text(&self) -> String {
        match self {
            Self::Shutdown => SHUTDOWN_DETAIL.to_owned(),
            Self::NotServed => "board profile is not served by this dispatcher".to_owned(),
            Self::Preflight(reason) | Self::Storage(reason) => reason.clone(),
            Self::Board(error) => format!("board refused: {error}"),
        }
    }

    fn into_response(self, board: &BoardRef) -> Response {
        match self {
            Self::Shutdown => detail(StatusCode::SERVICE_UNAVAILABLE, SHUTDOWN_DETAIL),
            Self::NotServed => {
                eprintln!(
                    "hermes-agent gateway: kanban: board '{}' at {} is not a board of a profile this dispatcher serves",
                    board.slug,
                    board.home.display()
                );
                board_error(BoardError::Missing(board.slug.clone()))
            }
            Self::Preflight(reason) => {
                eprintln!(
                    "hermes-agent gateway: kanban: board '{}' dispatch refused by preflight: {reason}",
                    board.slug
                );
                detail(StatusCode::CONFLICT, PREFLIGHT_REFUSED_DETAIL)
            }
            Self::Board(error) => board_error(error),
            Self::Storage(reason) => {
                eprintln!("hermes-agent gateway: kanban: {reason}");
                board_error(BoardError::Storage)
            }
        }
    }
}

/// What a board tick holds once the lifecycle gate has passed. The
/// guards borrow lock files the tick owns, so they release when the
/// tick returns — board first, then host (reverse acquisition order).
enum DispatchGate<'a> {
    /// The default board has no database yet: nothing to dispatch
    /// (never initialized by a tick).
    NoDatabase,
    /// Dry preview: read-only, so no dispatch lock is taken.
    Preview,
    /// Real tick: the board's dispatch lock, and the host lock when a
    /// finite host cap is enforced. Field order is drop order.
    Held {
        _board: fd_lock::RwLockWriteGuard<'a, std::fs::File>,
        _host: Option<fd_lock::RwLockWriteGuard<'a, std::fs::File>>,
    },
    /// A dispatch lock is held by another dispatcher.
    Locked,
}

/// Run under the owner's shared lifecycle lock: re-select the board
/// (it must still be published, unarchived and the same location),
/// then — for a real tick — take the host dispatch lock (when
/// `host_capped`) and the board dispatch lock, both non-blocking and
/// symlink-refusing. The lock files are opened into the caller's
/// slots so the guards outlive the lifecycle hold.
fn acquire_dispatch_gate<'a>(
    root: &Path,
    board: &BoardRef,
    dry_run: bool,
    host_capped: bool,
    host_slot: &'a mut Option<fd_lock::RwLock<std::fs::File>>,
    board_slot: &'a mut Option<fd_lock::RwLock<std::fs::File>>,
) -> Result<DispatchGate<'a>, BoardTickError> {
    let current = board_for_slug(&board.home, &board.slug).map_err(BoardTickError::Board)?;
    if current != *board {
        eprintln!(
            "hermes-agent gateway: kanban: board '{}' now resolves to a different location; not dispatched",
            board.slug
        );
        return Err(BoardTickError::Board(BoardError::Missing(
            board.slug.clone(),
        )));
    }
    match entry(&board.db).map_err(BoardTickError::Board)? {
        Entry::Absent => return Ok(DispatchGate::NoDatabase),
        Entry::File => {}
        Entry::Dir | Entry::Other => {
            return Err(BoardTickError::Board(storage(
                "board database is not a regular file",
                &board.db,
            )));
        }
    }
    if dry_run {
        return Ok(DispatchGate::Preview);
    }
    let try_lock =
        |path: &Path,
         slot: &'a mut Option<fd_lock::RwLock<std::fs::File>>|
         -> Result<Option<fd_lock::RwLockWriteGuard<'a, std::fs::File>>, BoardTickError> {
            let file = open_lock_file(path).map_err(BoardTickError::Board)?;
            match slot.insert(fd_lock::RwLock::new(file)).try_write() {
                Ok(guard) => Ok(Some(guard)),
                Err(error) if error.kind() == ErrorKind::WouldBlock => Ok(None),
                Err(error) => Err(BoardTickError::Storage(format!(
                    "cannot take dispatch lock {}: {error}",
                    path.display()
                ))),
            }
        };
    let host = if host_capped {
        ensure_private_dir(&root.join(KANBAN_DIR)).map_err(BoardTickError::Board)?;
        match try_lock(&host_dispatch_lock_path(root), host_slot)? {
            Some(guard) => Some(guard),
            None => return Ok(DispatchGate::Locked),
        }
    } else {
        None
    };
    match try_lock(&dispatch_lock_path(&board.db), board_slot)? {
        Some(guard) => Ok(DispatchGate::Held {
            _board: guard,
            _host: host,
        }),
        None => Ok(DispatchGate::Locked),
    }
}

/// Open a board's existing database read-write for a real tick, under
/// its dispatch lock: never created (a board removed meanwhile is not
/// re-initialized), sidecars must be regular files, and the path is
/// re-checked after the open so a symlink swapped in is refused.
fn open_board_for_dispatch(board: &BoardRef) -> Result<KanbanDb, BoardTickError> {
    check_sidecars(&board.db).map_err(BoardTickError::Board)?;
    let db = KanbanDb::open_existing(&board.db).map_err(|error| {
        BoardTickError::Storage(format!(
            "cannot open kanban board '{}' at {}: {error}",
            board.slug,
            board.db.display()
        ))
    })?;
    match entry(&board.db).map_err(BoardTickError::Board)? {
        Entry::File => Ok(db),
        _ => Err(BoardTickError::Board(storage(
            "board database changed during open",
            &board.db,
        ))),
    }
}

/// The live boards of one profile home, in board-switcher order: the
/// default board when its database exists (an absent one is skipped,
/// never initialized), then every published, unarchived named board.
fn live_boards(home: &Path) -> Result<Vec<BoardRef>, BoardError> {
    let mut live = Vec::new();
    for board in discover_boards(home, false)? {
        if board.slug == DEFAULT_BOARD && entry(&board.db)? == Entry::Absent {
            continue;
        }
        live.push(board);
    }
    Ok(live)
}

/// `<profile>` for a default board, `<profile>/<slug>` for a named one.
fn board_label(owner: &ProfileInfo, board: &BoardRef) -> String {
    if board.slug == DEFAULT_BOARD {
        owner.name.clone()
    } else {
        format!("{}/{}", owner.name, board.slug)
    }
}

/// Whether `name` is a profile a worker can run as: the board owner
/// or an installed profile of this daemon (the same names
/// `select_assignee_profile` resolves).
fn is_installed(name: &str, owner: &ProfileInfo, roster: &HashSet<String>) -> bool {
    name == owner.name || roster.contains(name)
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

/// Depth of the running driver's nudge queue. One is a safety
/// invariant, not a tunable: a single request may wait while a tick
/// runs, and every further request is refused busy instead of
/// building a backlog of real ticks (each of which runs worker turns).
pub(crate) const DISPATCH_NUDGE_QUEUE_CAPACITY: usize = 1;
/// Client detail when the nudge queue's one slot is taken (409).
pub(crate) const DISPATCHER_BUSY_DETAIL: &str = "kanban dispatcher busy";
/// Client detail when no driver is running to take a nudge — never
/// started (unattended drivers refused, dashboard-only state, not yet
/// registered), shut down, or gone before it answered (503).
pub(crate) const DISPATCHER_UNAVAILABLE_DETAIL: &str = "kanban dispatcher unavailable";
/// Client detail when a nudged tick's blocking step panicked (500);
/// the panic and its fenced crash booking are in the daemon log.
const DISPATCH_FAILED_DETAIL: &str = "kanban dispatch failed";

/// One real targeted tick asked of the running driver (K26e): tick
/// `board` once with at most `max` spawns, through the driver's own
/// blocking path and locks, and answer on `reply`.
pub(crate) struct DispatchNudge {
    pub board: BoardRef,
    pub max: usize,
    pub reply: tokio::sync::oneshot::Sender<KResult<DispatchReport>>,
}

impl std::fmt::Debug for DispatchNudge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DispatchNudge")
            .field("board", &self.board)
            .field("max", &self.max)
            .field("reply_closed", &self.reply.is_closed())
            .finish()
    }
}

/// The bounded queue between the dashboard and the running driver
/// (capacity [`DISPATCH_NUDGE_QUEUE_CAPACITY`]).
pub(crate) fn dispatch_nudge_channel() -> (
    tokio::sync::mpsc::Sender<DispatchNudge>,
    tokio::sync::mpsc::Receiver<DispatchNudge>,
) {
    tokio::sync::mpsc::channel(DISPATCH_NUDGE_QUEUE_CAPACITY)
}

/// Hand `nudge` to the running driver without waiting for room.
/// A full queue is 409 [`DISPATCHER_BUSY_DETAIL`]; an absent sender
/// (no driver registered) or a closed one (driver gone) is 503
/// [`DISPATCHER_UNAVAILABLE_DETAIL`].
pub(crate) fn offer_dispatch_nudge(
    sender: Option<&tokio::sync::mpsc::Sender<DispatchNudge>>,
    nudge: DispatchNudge,
) -> KResult<()> {
    let unavailable = || {
        detail(
            StatusCode::SERVICE_UNAVAILABLE,
            DISPATCHER_UNAVAILABLE_DETAIL,
        )
    };
    let Some(sender) = sender else {
        return Err(unavailable());
    };
    match sender.try_send(nudge) {
        Ok(()) => Ok(()),
        Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
            Err(detail(StatusCode::CONFLICT, DISPATCHER_BUSY_DETAIL))
        }
        Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => Err(unavailable()),
    }
}

/// The caller's side of a nudge (the K26d dispatch route): queue one
/// real tick of `board` and await the driver's actual answer — the
/// tick's report, or its refusal. Refusals before pickup are
/// [`offer_dispatch_nudge`]'s; a driver that stops before answering
/// is 503 [`DISPATCHER_UNAVAILABLE_DETAIL`]. Dropping this future
/// (the HTTP request canceled) before the driver picks the request
/// up makes the driver skip it; after pickup the tick still runs to
/// its booking and only the answer is discarded.
#[cfg_attr(
    not(test),
    allow(
        dead_code,
        reason = "the dashboard dispatch route (K26d) is its caller"
    )
)]
pub(crate) async fn dispatch_via_driver(
    sender: Option<tokio::sync::mpsc::Sender<DispatchNudge>>,
    board: BoardRef,
    max: usize,
) -> KResult<DispatchReport> {
    let (reply, response) = tokio::sync::oneshot::channel();
    let slug = board.slug.clone();
    offer_dispatch_nudge(sender.as_ref(), DispatchNudge { board, max, reply })?;
    match response.await {
        Ok(result) => result,
        Err(_) => {
            eprintln!(
                "hermes-agent gateway: kanban: dispatch request for board '{slug}' dropped unanswered: the driver stopped first"
            );
            Err(detail(
                StatusCode::SERVICE_UNAVAILABLE,
                DISPATCHER_UNAVAILABLE_DETAIL,
            ))
        }
    }
}

/// How one blocking driver step ended.
enum StepEnd<T> {
    /// The step returned (`Some`) or panicked (`None`, already logged
    /// and its in-flight run booked crashed).
    Settled(Option<T>),
    /// Shutdown flipped while the step ran. The driver latched, cancelled
    /// the in-flight worker and waited the grace: `Some` when the step
    /// settled within it, `None` when it panicked or outlived the
    /// grace (booked crashed, thread detached).
    ShutDown(Option<T>),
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
    /// Profiles already noted as `kanban.dispatch_in_gateway: false`.
    gateway_off_noted: HashSet<PathBuf>,
    /// Profiles already warned about an uninstalled default assignee.
    default_warned: HashSet<PathBuf>,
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
            gateway_off_noted: HashSet::new(),
            default_warned: HashSet::new(),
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
            gateway_off_noted: HashSet::new(),
            default_warned: HashSet::new(),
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

    /// Warn once per board (keyed by its database) that it was
    /// skipped this cycle, with the board and its owner named.
    fn warn_board_once(&mut self, board: &BoardRef, message: &str) {
        if self.warned.insert(board.db.clone()) {
            eprintln!(
                "hermes-agent gateway: warning: kanban dispatcher: board '{}' of profile {} skipped: {}",
                board.slug,
                board.home.display(),
                message
            );
        }
    }

    /// Every profile this driver serves with its live boards, and the
    /// host-wide view the cap accounting reads (installed roster,
    /// first configured `kanban.max_in_progress` in enumeration order,
    /// every live board database).
    fn survey(&self) -> Survey {
        let profiles: Vec<(ProfileInfo, Result<Vec<BoardRef>, BoardError>)> =
            enumerate_profiles(&self.root, self.python_root.as_deref())
                .into_iter()
                .map(|info| {
                    let boards = live_boards(&info.home);
                    (info, boards)
                })
                .collect();
        let view = HostView {
            roster: profiles.iter().map(|(info, _)| info.name.clone()).collect(),
            host_cap: profiles
                .iter()
                .find_map(|(info, _)| KanbanDaemonConfig::at(&info.home).max_in_progress),
            board_dbs: profiles
                .iter()
                .filter_map(|(_, boards)| boards.as_ref().ok())
                .flatten()
                .map(|board| board.db.clone())
                .collect(),
        };
        Survey { profiles, view }
    }

    /// One cycle at `now` (epoch seconds): tick every live board of
    /// every profile — the default board when its database exists,
    /// then each published, unarchived named board — through
    /// [`Self::tick_board_at`]'s kernel. Returns `(label, outcome)`
    /// for boards actually considered, labelled `<profile>` for a
    /// default board and `<profile>/<slug>` for a named one (absent
    /// boards and preflight/open failures produce no entry — they are
    /// warned once instead; `kanban.dry_run` profiles report a
    /// dry-preview `Ran` outcome). A profile whose
    /// `kanban.dispatch_in_gateway` is false is not dispatched by
    /// this timer at all.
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
        let Survey { mut profiles, view } = self.survey();
        // Rotate the starting profile per cycle: without this a
        // busy first profile consumes the host-wide slots every
        // cycle and later profiles starve.
        if !profiles.is_empty() {
            let start = self.cycle_counter % profiles.len();
            profiles.rotate_left(start);
        }
        self.cycle_counter = self.cycle_counter.wrapping_add(1);
        // Claims this driver made earlier in this cycle count against
        // the host cap (see module docs for the accounted total).
        let mut host_claimed: i64 = 0;
        for (info, boards) in profiles {
            if !KanbanDaemonConfig::at(&info.home).dispatch_in_gateway {
                if self.gateway_off_noted.insert(info.home.clone()) {
                    eprintln!(
                        "hermes-agent gateway: kanban dispatcher: profile {} has kanban.dispatch_in_gateway=false; the gateway timer does not dispatch its boards",
                        info.home.display()
                    );
                }
                continue;
            }
            let boards = match boards {
                Ok(boards) => boards,
                Err(error) => {
                    self.warn_once(&info.home, &format!("cannot list kanban boards: {error}"));
                    continue;
                }
            };
            for board in boards {
                let label = board_label(&info, &board);
                match self.tick_board_inner(
                    &info,
                    &board,
                    usize::MAX,
                    false,
                    now,
                    &view,
                    &mut host_claimed,
                ) {
                    Ok(tick) => {
                        if let Some(outcome) = tick.outcome() {
                            outcomes.push((label, outcome));
                        }
                    }
                    Err(BoardTickError::Shutdown) => {
                        eprintln!(
                            "hermes-agent gateway: kanban: shutdown latched mid-cycle; stopping before board {label} (nothing further claimed)"
                        );
                        return outcomes;
                    }
                    Err(BoardTickError::Preflight(error)) => {
                        self.warn_once(&info.home, &error);
                        // The owner's transport is unresolved for every
                        // one of its boards alike.
                        break;
                    }
                    Err(error) => {
                        let message = error.log_text();
                        self.warn_board_once(&board, &message);
                    }
                }
            }
        }
        outcomes
    }

    /// One targeted tick of `board` at `now` (epoch seconds) — the
    /// kernel the timer cycle runs per board, exposed for the
    /// dashboard's dispatch path. `max_spawn` is the caller's bound:
    /// the tick spawns at most `max_spawn.min(board_bound)` (the
    /// board bound is `kanban.max_spawn`, else the per-profile cap),
    /// within the host cap when one is set. `dry_run` previews
    /// (`dry_run || kanban.dry_run`): a read-only connection, no
    /// dispatch lock, no provider and no worker, nothing written.
    ///
    /// Lock ordering, always: the owner profile's board lifecycle lock
    /// (shared, bounded wait) → the host dispatch lock (only while a
    /// finite host cap is computed and enforced) → the board's
    /// dispatch lock. The lifecycle lock is held from re-selecting the
    /// board through taking the dispatch locks, then released before
    /// any worker runs (a held dispatch lock already keeps removal
    /// away), so board lifecycle edits are never stalled by a worker
    /// turn. A lock held elsewhere is `skipped_locked: true` with no
    /// database read or write. Like [`Self::tick_cycle_at`], call only
    /// from a non-async thread: a real tick runs its worker turns
    /// in-process and returns when they settle. The running driver
    /// serves dashboard nudges through it ([`Self::run_with_nudges`]).
    pub(crate) fn tick_board_at(
        &mut self,
        board: &BoardRef,
        max_spawn: usize,
        dry_run: bool,
        now: i64,
    ) -> KResult<DispatchReport> {
        let Survey { profiles, view } = self.survey();
        let Some(owner) = profiles
            .into_iter()
            .map(|(info, _)| info)
            .find(|info| info.home == board.home)
        else {
            return Err(BoardTickError::NotServed.into_response(board));
        };
        let mut host_claimed: i64 = 0;
        self.tick_board_inner(
            &owner,
            board,
            max_spawn,
            dry_run,
            now,
            &view,
            &mut host_claimed,
        )
        .map(|tick| tick.report)
        .map_err(|error| error.into_response(board))
    }

    /// The one-board kernel shared by the timer and the targeted path
    /// (see [`Self::tick_board_at`] for caps, dry runs and locks).
    /// `host_claimed` accumulates this driver's claims across one
    /// timer cycle for the host-cap accounting.
    #[allow(
        clippy::too_many_arguments,
        reason = "the per-cycle host view and claim tally are threaded explicitly so a targeted tick never inherits a cycle's tally"
    )]
    fn tick_board_inner(
        &mut self,
        owner: &ProfileInfo,
        board: &BoardRef,
        max_spawn: usize,
        dry_run_query: bool,
        now: i64,
        view: &HostView,
        host_claimed: &mut i64,
    ) -> Result<BoardTick, BoardTickError> {
        if self.slot.is_shutdown() {
            return Err(BoardTickError::Shutdown);
        }
        let label = board_label(owner, board);
        let cfg = KanbanDaemonConfig::at(&owner.home);
        let dry_run = dry_run_query || cfg.dry_run;
        if cfg.dry_run && self.dry_run_warned.insert(owner.home.clone()) {
            eprintln!(
                "hermes-agent gateway: kanban dispatcher: profile {} has kanban.dry_run=true; previewing dispatch without claiming or spawning",
                owner.home.display()
            );
        }
        if !self.skip_preflight && !dry_run {
            hermes_agent::turn_factory::cron_preflight(
                &owner.home,
                owner.python_root.as_deref(),
                &owner.secrets(&self.env_snapshot),
            )
            .map_err(BoardTickError::Preflight)?;
        }
        // The configured default assignee counts only when it names an
        // installed profile; otherwise unassigned cards wait, reported.
        let default_assignee: Option<&str> = match cfg.default_assignee.as_deref() {
            Some(name) if is_installed(name, owner, &view.roster) => Some(name),
            Some(name) => {
                if self.default_warned.insert(owner.home.clone()) {
                    eprintln!(
                        "hermes-agent gateway: kanban dispatcher: profile {} names kanban.default_assignee '{name}', which is not an installed profile; unassigned cards stay unclaimed",
                        owner.home.display()
                    );
                }
                None
            }
            None => None,
        };

        // Lock ordering: lifecycle (shared) → host → board (see
        // `tick_board_at`). The dispatch locks are owned here and
        // borrowed by the gate, so they stay held until this function
        // returns, after the lifecycle hold has ended.
        let mut lifecycle = board_lifecycle_lock(&board.home).map_err(BoardTickError::Board)?;
        let mut host_lock: Option<fd_lock::RwLock<std::fs::File>> = None;
        let mut board_lock: Option<fd_lock::RwLock<std::fs::File>> = None;
        let root = self.root.clone();
        let host_capped = view.host_cap.is_some();
        let gate = lifecycle.with_shared(|| {
            acquire_dispatch_gate(
                &root,
                board,
                dry_run,
                host_capped,
                &mut host_lock,
                &mut board_lock,
            )
        });
        let _gate = match gate {
            Err(BoardError::Busy) | Ok(Ok(DispatchGate::Locked)) => {
                eprintln!(
                    "hermes-agent gateway: kanban: board {label} skipped_locked: another dispatcher holds its lifecycle, host or dispatch lock; nothing read or written"
                );
                return Ok(BoardTick::locked(dry_run));
            }
            Err(error) => return Err(BoardTickError::Board(error)),
            Ok(Err(error)) => return Err(error),
            Ok(Ok(DispatchGate::NoDatabase)) => return Ok(BoardTick::idle(dry_run)),
            Ok(Ok(gate)) => gate,
        };
        drop(lifecycle);

        let db = if dry_run {
            match open_board_snapshot(board).map_err(BoardTickError::Board)? {
                Some(db) => db,
                None => return Ok(BoardTick::idle(true)),
            }
        } else {
            open_board_for_dispatch(board)?
        };

        if cfg.max_in_progress_per_profile.is_none() && self.cap_noted.insert(owner.home.clone()) {
            eprintln!(
                "hermes-agent gateway: kanban: profile {} has no kanban.max_in_progress_per_profile; using daemon default cap {} (set kanban.max_in_progress_per_profile in config.yaml to change)",
                owner.name, DEFAULT_KANBAN_PER_PROFILE_CAP
            );
        }
        let per_profile_cap = cfg
            .max_in_progress_per_profile
            .unwrap_or(DEFAULT_KANBAN_PER_PROFILE_CAP);
        // Board bound: `kanban.max_spawn` when set, else the
        // per-profile cap as the daemon-v1 board bound; the caller's
        // `max_spawn` can only lower it.
        let board_bound = cfg.max_spawn.unwrap_or(per_profile_cap);
        let mut cap = max_spawn.min(board_bound);
        if let Some(host_cap) = view.host_cap {
            // Accounted = RUNNING rows across all live boards (fresh
            // read-only counts, incl. other drivers') + in-flight
            // workers + claims already made by this driver this
            // cycle, computed under the host dispatch lock on a real
            // tick. Counting only this-cycle claims would
            // over-dispatch whenever other boards already run work.
            let running = running_across_boards(&view.board_dbs);
            let in_flight = self.slot.in_flight_count();
            let accounted = running + in_flight + *host_claimed;
            let remaining = (host_cap as i64).saturating_sub(accounted);
            if remaining <= 0 {
                eprintln!(
                    "hermes-agent gateway: kanban: board {label} skipped: host-wide kanban.max_in_progress={host_cap} already accounted ({running} running across boards, {in_flight} in flight, {} claimed this cycle); retrying next cycle",
                    *host_claimed
                );
                return Ok(BoardTick::idle(dry_run));
            }
            cap = cap.min(usize::try_from(remaining).unwrap_or(usize::MAX));
        }
        let failure_limit = cfg.failure_limit.unwrap_or(DEFAULT_FAILURE_LIMIT);
        let kernel_failed = |what: &str, error: hermes_kanban::KanbanError| {
            BoardTickError::Storage(format!("{what} on board {label} failed: {error}"))
        };

        // Default routing applies only in a real tick, under the board
        // lock, before any claim: promote first (as the kernel's
        // reclaim phase would) so newly ready cards are routed in the
        // same tick, then CAS the default onto every still-unassigned
        // ready card. A manual assignment racing in always wins.
        let mut auto_assigned: Vec<String> = Vec::new();
        let mut pre_promoted: i64 = 0;
        if !dry_run && let Some(profile) = default_assignee {
            pre_promoted = db
                .recompute_ready(failure_limit, now)
                .map_err(|e| kernel_failed("promotion before default routing", e))?;
            let ready = db
                .list_tasks(Some(TaskStatus::Ready), None)
                .map_err(|e| kernel_failed("listing ready cards", e))?;
            for task in ready.into_iter().filter(|task| task.assignee.is_none()) {
                if db
                    .assign_ready_default(&task.id, profile, now)
                    .map_err(|e| kernel_failed("default assignment", e))?
                {
                    auto_assigned.push(task.id);
                }
            }
        }

        // Eligibility before any claim: an assignee must name an
        // installed profile (else nonspawnable). An unassigned card
        // runs as the board owner when no default is configured (the
        // driver's long-standing behavior); with a configured default
        // it waits unclaimed unless routed above — except that a dry
        // preview, which never writes, previews it under the default.
        let default_configured = cfg.default_assignee.is_some();
        let preview_routes_default = dry_run && default_assignee.is_some();
        let roster = &view.roster;
        let eligibility = |task: &Task| -> DispatchEligibility {
            match task.assignee.as_deref().map(str::trim) {
                None | Some("") if !default_configured || preview_routes_default => {
                    DispatchEligibility::Eligible
                }
                None | Some("") => DispatchEligibility::Unassigned,
                Some(name) if is_installed(name, owner, roster) => DispatchEligibility::Eligible,
                Some(_) => DispatchEligibility::Nonspawnable,
            }
        };
        let dispatcher = Dispatcher {
            max_concurrency: cap,
            failure_limit,
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
        };
        let tick_caps = TickCaps {
            max_in_progress_per_profile: cfg.max_in_progress_per_profile,
            ..Default::default()
        };
        let (mut result, spawned) = if dry_run {
            // Dry preview: factory never invoked, worker never runs,
            // nothing claimed (kernel dry tick on a read-only handle).
            let noop = |_: &WorkerContext| WorkerOutcome::Cancelled {
                reason: "kanban dry-run preview; worker never invoked".to_owned(),
            };
            let result = dispatcher
                .tick_with_policy(&db, &noop, now, &tick_caps, true, &eligibility)
                .map_err(|e| kernel_failed("dry-run preview", e))?;
            (result, Vec::new())
        } else {
            // Stamp the board's failure limit into the slot so
            // driver-side crash booking (panic/grace) fences with the
            // same limit the dispatcher books with.
            self.slot.set_failure_limit(failure_limit);
            let worker = (self.factory)(owner, &board.db);
            let recorder = RecordingWorker::new(worker.as_ref(), &self.slot);
            let ticked =
                dispatcher.tick_with_policy(&db, &recorder, now, &tick_caps, false, &eligibility);
            let spawned = recorder.into_spawned();
            match ticked {
                Ok(result) => (result, spawned),
                Err(error) => {
                    return Err(BoardTickError::Storage(format!(
                        "dispatch tick on board {label} failed after {} worker invocation(s): {error}",
                        spawned.len()
                    )));
                }
            }
        };
        result.promoted += pre_promoted;
        *host_claimed += result.claimed;
        if result.dry_run {
            eprintln!(
                "hermes-agent gateway: kanban: board {label} dry-run preview: would_spawn={} would_promote={} would_reclaim={} skipped_per_profile_capped={} (nothing claimed)",
                result.would_spawn.len(),
                result.promoted,
                result.lease_expired,
                result.skipped_per_profile_capped.len()
            );
        }
        if result.claimed > 0 || result.promoted > 0 || result.lease_expired > 0 {
            eprintln!(
                "hermes-agent gateway: kanban: board {label} claimed={} done={} failed={} blocked={} crashed={} rate_limited={} lease_expired={} promoted={} running={}",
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
        let report = DispatchReport::from_tick(
            &result,
            spawned,
            auto_assigned,
            preview_routes_default.then_some(default_assignee).flatten(),
        );
        Ok(BoardTick {
            result: Some(result),
            report,
        })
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

    /// Surface a blocking step's join result: a worker panic
    /// is logged with its payload and the in-flight run booked
    /// crashed (same fenced path as grace expiry) — never
    /// discarded, never left to lease expiry alone.
    fn handle_step_join<T>(
        slot: &KanbanWorkerSlot,
        joined: Result<T, tokio::task::JoinError>,
    ) -> Option<T> {
        match joined {
            Ok(value) => Some(value),
            Err(error) if error.is_panic() => {
                let payload = panic_payload(error.into_panic());
                eprintln!("hermes-agent gateway: kanban: worker cycle panicked: {payload}");
                Self::book_slot_crashed(slot, &format!("worker panicked: {payload}"));
                None
            }
            Err(error) => {
                eprintln!("hermes-agent gateway: kanban: worker cycle join cancelled: {error}");
                None
            }
        }
    }

    /// Run one blocking driver step (a timer cycle or a nudged tick)
    /// on the blocking pool, raced against shutdown. The sync step's
    /// production worker builds its own runtime and `block_on`s,
    /// which panics if called inline in this async context.
    ///
    /// Shutdown during the step latches the slot, cancels the
    /// in-flight worker's token (cooperative stop at its next tool
    /// boundary) and waits up to the grace for the step to settle
    /// through the dispatcher. A worker still running after the
    /// grace is booked crashed from the driver (run-id fenced) and
    /// the blocking thread detached with an honest log — the fence
    /// makes its late booking a no-op. A panicking step takes the
    /// same fenced path immediately.
    async fn run_step<T, F>(
        driver: &Arc<Mutex<Self>>,
        shutdown_rx: &ShutdownReceiver,
        step: F,
    ) -> StepEnd<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Self) -> T + Send + 'static,
    {
        let (slot, grace) = {
            let driver = driver.lock().unwrap_or_else(|poison| poison.into_inner());
            (driver.slot.clone(), driver.shutdown_grace)
        };
        let shared = driver.clone();
        let mut handle = tokio::task::spawn_blocking(move || {
            let mut driver = shared.lock().unwrap_or_else(|poison| poison.into_inner());
            step(&mut driver)
        });
        tokio::select! {
            joined = &mut handle => StepEnd::Settled(Self::handle_step_join(&slot, joined)),
            _ = shutdown_waited(shutdown_rx.clone()) => {
                // Latch BEFORE cancelling: the blocking step checks
                // the latch before each new worker turn, so the
                // grace window cannot start fresh work after this
                // point.
                slot.latch_shutdown();
                slot.cancel_current();
                match tokio::time::timeout(grace, &mut handle).await {
                    Ok(joined) => StepEnd::ShutDown(Self::handle_step_join(&slot, joined)),
                    Err(_) => {
                        eprintln!(
                            "hermes-agent gateway: kanban: shutdown grace ({grace:?}) elapsed with the worker still running; booking its run crashed (run-id fenced) and detaching the blocking thread"
                        );
                        Self::book_slot_crashed(
                            &slot,
                            "worker did not stop within the shutdown grace after cancellation",
                        );
                        StepEnd::ShutDown(None)
                    }
                }
            }
        }
    }

    /// Serve one nudge picked up from the queue: skip it when its
    /// caller already went away, otherwise run the targeted tick
    /// through [`Self::run_step`] (the same blocking path, locks and
    /// shutdown handling as the timer cycle) and answer. Returns
    /// whether shutdown flipped, so the loop stops taking requests.
    async fn serve_nudge(
        driver: &Arc<Mutex<Self>>,
        shutdown_rx: &ShutdownReceiver,
        nudge: DispatchNudge,
    ) -> bool {
        let DispatchNudge { board, max, reply } = nudge;
        let slug = board.slug.clone();
        if reply.is_closed() {
            eprintln!(
                "hermes-agent gateway: kanban: dispatch request for board '{slug}' skipped: its caller went away before pickup; nothing ticked"
            );
            return false;
        }
        let end = Self::run_step(driver, shutdown_rx, move |driver| {
            driver.tick_board_at(&board, max, false, now_unix())
        })
        .await;
        let (answer, shut_down) = match end {
            StepEnd::Settled(Some(result)) => (result, false),
            StepEnd::Settled(None) => (
                Err(detail(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    DISPATCH_FAILED_DETAIL,
                )),
                false,
            ),
            StepEnd::ShutDown(Some(result)) => (result, true),
            StepEnd::ShutDown(None) => (
                Err(detail(
                    StatusCode::SERVICE_UNAVAILABLE,
                    DISPATCHER_UNAVAILABLE_DETAIL,
                )),
                true,
            ),
        };
        if reply.send(answer).is_err() {
            // The tick is already booked; only the answer is lost.
            eprintln!(
                "hermes-agent gateway: kanban: dispatch request for board '{slug}' ran, but its caller went away before the answer; the tick stays booked"
            );
        }
        shut_down
    }

    /// Tick forever on the 60 s cadence until shutdown flips, with
    /// no nudge queue (see [`Self::run_with_nudges`]).
    pub async fn run(self, shutdown_rx: ShutdownReceiver) {
        // The sender is dropped at once: the queue is closed from the
        // start, so the loop only ever sleeps on its timer.
        let (sender, requests) = dispatch_nudge_channel();
        drop(sender);
        self.run_with_nudges(shutdown_rx, requests).await;
    }

    /// Tick every board on the 60 s cadence until shutdown flips,
    /// and between cycles serve targeted ticks asked through
    /// `requests` (K26e). Every cycle and every nudged tick runs
    /// through [`Self::run_step`] one at a time, so a nudge takes the
    /// driver's own locks in the same order as the timer and is never
    /// concurrent with a cycle.
    ///
    /// While sleeping the loop selects, in priority order: shutdown,
    /// the periodic deadline, the next nudge. A nudge never moves
    /// the deadline: after it the loop resumes waiting for the same
    /// deadline, and a nudge that ran past it is followed at once by
    /// the due cycle. A nudge whose caller went away before pickup is
    /// skipped; one whose caller goes away after pickup still runs
    /// to its booking. Requests arriving while a step runs wait in
    /// the queue's one slot. After shutdown nothing more is taken:
    /// the queue is closed and any waiting request dropped unticked
    /// (its caller sees the driver gone).
    ///
    /// Aborting this task outright still detaches a running step
    /// (tokio cannot cancel `spawn_blocking`); its heartbeat guard
    /// stops the lease thread however the turn exits.
    pub(crate) async fn run_with_nudges(
        self,
        shutdown_rx: ShutdownReceiver,
        mut requests: tokio::sync::mpsc::Receiver<DispatchNudge>,
    ) {
        let driver = Arc::new(Mutex::new(self));
        let interval = Duration::from_secs(KANBAN_DISPATCH_INTERVAL_SECS);
        let mut nudges_open = true;
        'driver: loop {
            let now = now_unix();
            let cycle = Self::run_step(&driver, &shutdown_rx, move |driver| {
                driver.tick_cycle_at(now);
            })
            .await;
            if matches!(cycle, StepEnd::ShutDown(_)) {
                break;
            }
            let deadline = tokio::time::Instant::now() + interval;
            loop {
                tokio::select! {
                    biased;
                    _ = shutdown_waited(shutdown_rx.clone()) => break 'driver,
                    _ = tokio::time::sleep_until(deadline) => break,
                    nudge = requests.recv(), if nudges_open => {
                        let Some(nudge) = nudge else {
                            // Every sender is gone: timer only from here.
                            nudges_open = false;
                            continue;
                        };
                        if Self::serve_nudge(&driver, &shutdown_rx, nudge).await {
                            break 'driver;
                        }
                    }
                }
            }
        }
        Self::close_nudges(&mut requests);
    }

    /// Stop taking nudges at shutdown: close the queue (every sender
    /// now reports it closed) and drop any request still waiting,
    /// unticked, which its caller observes as the driver gone.
    fn close_nudges(requests: &mut tokio::sync::mpsc::Receiver<DispatchNudge>) {
        requests.close();
        let mut dropped = 0usize;
        // Each request taken here is dropped at once, reply included.
        while requests.try_recv().is_ok() {
            dropped += 1;
        }
        if dropped > 0 {
            eprintln!(
                "hermes-agent gateway: kanban: shutting down; dropped {dropped} queued dispatch request(s) unticked"
            );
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
        // The driver never claims a card whose assignee names no
        // installed profile (skipped_nonspawnable, still ready). Should
        // one be claimed anyway (the profile vanished between the
        // eligibility check and admission), the worker's own refusal
        // holds: the typed infrastructure refusal (exit 78), no turn
        // starts, the slot balances.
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
        let outcomes = drv.tick_cycle_at(T0 + 60);
        let KanbanTickOutcome::Ran(result) = &outcomes[0].1 else {
            panic!("expected Ran, got {outcomes:?}");
        };
        assert_eq!(result.skipped_nonspawnable, vec![task_id.clone()]);
        assert_eq!(result.claimed, 0, "{result:?}");
        let db_path = root.join("kanban.db");
        let db = KanbanDb::open(&db_path).unwrap();
        assert_eq!(
            db.get_task(&task_id).unwrap().unwrap().status,
            TaskStatus::Ready
        );

        let claim = db
            .claim_task(&task_id, Some("test"), 900, Some("ghost"), T0 + 60)
            .unwrap()
            .expect("claim lands");
        db.record_worker_pid(
            &task_id,
            Some(claim.run_id),
            Some(&claim.claim_lock),
            i64::from(std::process::id()),
        )
        .unwrap();
        let info = enumerate_profiles(&root, None).remove(0);
        let worker = (drv.factory)(&info, &db_path);
        let outcome = worker.run(&WorkerContext {
            task_id: task_id.clone(),
            run_id: claim.run_id,
            claim_lock: claim.claim_lock.clone(),
            claim_expires: claim.claim_expires,
            assignee: Some("ghost".to_owned()),
            title: "ghost work".to_owned(),
            body: None,
            attempt_failures: 0,
        });
        match &outcome {
            WorkerOutcome::Failed { error, exit_code } => {
                assert_eq!(*exit_code, Some(TERMINAL_PROVIDER_EXIT_CODE), "{outcome:?}");
                assert!(error.contains("ghost"), "{outcome:?}");
            }
            other => panic!("expected the infrastructure refusal, got {other:?}"),
        }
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

    /// `(board database, task id, assignee)` of every worker invocation.
    type Invocations = Arc<Mutex<Vec<(PathBuf, String, Option<String>)>>>;

    /// Worker factory recording which board each invocation ran on.
    fn recording_factory(calls: Invocations) -> Arc<KanbanWorkerFactory> {
        Arc::new(move |_info: &ProfileInfo, db: &Path| -> Arc<dyn WorkerFn> {
            let calls = calls.clone();
            let db = db.to_path_buf();
            Arc::new(move |ctx: &WorkerContext| {
                calls
                    .lock()
                    .unwrap()
                    .push((db.clone(), ctx.task_id.clone(), ctx.assignee.clone()));
                WorkerOutcome::Done {
                    result: Some("did the work".to_owned()),
                    summary: None,
                    observed_pr_head_sha: None,
                }
            })
        })
    }

    /// Publish a named board (`board.json` + database) under `home`.
    fn seed_named_board(home: &Path, slug: &str, archived: bool) -> PathBuf {
        let dir = home.join("kanban").join("boards").join(slug);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("board.json"),
            serde_json::json!({ "name": slug, "archived": archived }).to_string(),
        )
        .unwrap();
        let db = dir.join("kanban.db");
        KanbanDb::open(&db).unwrap();
        db
    }

    fn seed_assigned(db_path: &Path, title: &str, assignee: Option<&str>) -> String {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        KanbanDb::open(db_path)
            .unwrap()
            .create_task(
                &CreateTask {
                    title: title.to_owned(),
                    assignee: assignee.map(str::to_owned),
                    ..Default::default()
                },
                T0,
            )
            .unwrap()
            .id
    }

    /// The main database bytes plus the WAL contents (an absent WAL
    /// and an empty one are the same: nothing was written).
    fn db_bytes(db: &Path) -> (Vec<u8>, Vec<u8>) {
        let mut wal = db.as_os_str().to_owned();
        wal.push("-wal");
        (
            std::fs::read(db).unwrap(),
            std::fs::read(PathBuf::from(wal)).unwrap_or_default(),
        )
    }

    fn task_of(db: &Path, id: &str) -> hermes_kanban::Task {
        KanbanDb::open(db).unwrap().get_task(id).unwrap().unwrap()
    }

    #[test]
    fn named_board_cycle_respects_cap() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join("profiles").join("worker")).unwrap();
        let default_db = root.join("kanban.db");
        let default_task = seed_assigned(&default_db, "default work", Some("worker"));
        let alpha_db = seed_named_board(&root, "alpha", false);
        let alpha_tasks: Vec<String> = (0..3)
            .map(|i| seed_assigned(&alpha_db, &format!("alpha {i}"), Some("worker")))
            .collect();
        // Highest priority, so the kernel's ready scan (which stops
        // once the spawn budget is spent) always reaches it first.
        let ghost = KanbanDb::open(&alpha_db)
            .unwrap()
            .create_task(
                &CreateTask {
                    title: "ghost work".to_owned(),
                    assignee: Some("ghost".to_owned()),
                    priority: 10,
                    ..Default::default()
                },
                T0,
            )
            .unwrap()
            .id;
        let loose = seed_assigned(&alpha_db, "loose work", None);
        let old_db = seed_named_board(&root, "old", true);
        let old_task = seed_assigned(&old_db, "archived work", Some("worker"));
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_spawn: 2\n  max_in_progress_per_profile: 5\n  default_assignee: worker\n",
        )
        .unwrap();
        let calls: Invocations = Arc::new(Mutex::new(Vec::new()));
        let mut drv =
            KanbanDriver::with_worker_factory(root.clone(), None, recording_factory(calls.clone()));
        let alpha = crate::kanban_boards::board_for_slug(&root, "alpha").unwrap();

        // 1. A dry preview writes nothing and invokes no worker.
        let before = db_bytes(&alpha_db);
        let preview = drv
            .tick_board_at(&alpha, 10, true, T0 + 60)
            .expect("dry preview");
        assert_eq!(db_bytes(&alpha_db), before, "dry preview wrote the board");
        assert!(calls.lock().unwrap().is_empty(), "dry preview ran a worker");
        assert_eq!(preview.dry_run, Some(true));
        assert!(preview.spawned.is_empty(), "{preview:?}");
        assert!(preview.auto_assigned_default.is_empty(), "{preview:?}");
        assert_eq!(preview.skipped_nonspawnable, vec![ghost.clone()]);
        let would = preview.would_spawn.clone().expect("would_spawn in preview");
        assert_eq!(would.len(), 2, "board bound 2 caps the preview: {would:?}");
        assert!(would.iter().all(|(_, who)| who == "worker"), "{would:?}");
        assert_eq!(task_of(&alpha_db, &loose).assignee, None);

        // 2. A real tick spawns on the intended board within
        //    max_spawn.min(board_bound), routes the unassigned card to
        //    the configured default, and never claims the ghost card.
        let report = drv
            .tick_board_at(&alpha, 1, false, T0 + 60)
            .expect("real tick");
        assert!(!report.skipped_locked);
        assert_eq!(report.dry_run, None);
        assert_eq!(report.spawned.len(), 1, "{report:?}");
        let (spawned_id, spawned_who, workspace) = report.spawned[0].clone();
        assert_eq!(spawned_who, "worker");
        assert_eq!(workspace, None, "a fake worker reports no workspace");
        assert_eq!(
            calls.lock().unwrap().as_slice(),
            &[(
                alpha_db.clone(),
                spawned_id.clone(),
                Some("worker".to_owned())
            )]
        );
        assert_eq!(report.auto_assigned_default, vec![loose.clone()]);
        assert_eq!(report.skipped_nonspawnable, vec![ghost.clone()]);
        assert_eq!(
            task_of(&alpha_db, &loose).assignee.as_deref(),
            Some("worker")
        );
        assert_eq!(task_of(&alpha_db, &ghost).status, TaskStatus::Ready);
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(
            json["spawned"][0],
            serde_json::json!([spawned_id, "worker", null])
        );
        assert!(json.get("dry_run").is_none() && json.get("would_spawn").is_none());

        // 3. An archived board is refused and never ticked.
        let old = crate::kanban_boards::BoardRef {
            home: root.clone(),
            slug: "old".to_owned(),
            dir: old_db.parent().unwrap().to_path_buf(),
            db: old_db.clone(),
        };
        let refused = drv.tick_board_at(&old, 5, false, T0 + 60).unwrap_err();
        assert_eq!(refused.status(), axum::http::StatusCode::NOT_FOUND);

        // 4. The cycle covers every live board, each within its bound.
        calls.lock().unwrap().clear();
        let outcomes = drv.tick_cycle_at(T0 + 120);
        let labels: Vec<&str> = outcomes.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(labels, vec!["default", "default/alpha"], "{outcomes:?}");
        let ran_on = |db: &Path| {
            calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(on, _, _)| on == db)
                .count()
        };
        assert_eq!(ran_on(&default_db), 1);
        assert_eq!(ran_on(&alpha_db), 2, "board bound 2 per tick");
        assert_eq!(ran_on(&old_db), 0, "archived board skipped");
        assert_eq!(task_of(&default_db, &default_task).status, TaskStatus::Done);
        assert_eq!(task_of(&old_db, &old_task).status, TaskStatus::Ready);
        let alpha_ready = alpha_tasks
            .iter()
            .chain([&loose])
            .filter(|id| task_of(&alpha_db, id).status == TaskStatus::Ready)
            .count();
        assert_eq!(alpha_ready, 1);

        // 5. A finite host cap is enforced under the host dispatch
        //    lock: the loser reports skipped_locked and writes nothing.
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  max_spawn: 2\n  max_in_progress: 10\n  default_assignee: worker\n",
        )
        .unwrap();
        let host_lock = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(host_dispatch_lock_path(&root))
            .unwrap();
        let mut held = fd_lock::RwLock::new(host_lock);
        let _guard = held.try_write().expect("test takes the host lock");
        calls.lock().unwrap().clear();
        let before = db_bytes(&alpha_db);
        let locked = drv
            .tick_board_at(&alpha, 5, false, T0 + 180)
            .expect("lock loser still reports");
        assert!(locked.skipped_locked, "{locked:?}");
        assert!(locked.spawned.is_empty());
        let outcomes = drv.tick_cycle_at(T0 + 180);
        assert!(
            !outcomes.is_empty()
                && outcomes
                    .iter()
                    .all(|(_, outcome)| *outcome == KanbanTickOutcome::SkippedLocked),
            "{outcomes:?}"
        );
        assert!(
            calls.lock().unwrap().is_empty(),
            "no worker under a lost lock"
        );
        assert_eq!(db_bytes(&alpha_db), before, "lock loser wrote the board");
    }

    #[test]
    fn dispatch_in_gateway_false_skips_the_timer_cycle() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let task_id = seed_task(&root, "gateway off");
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  dispatch_in_gateway: false\n",
        )
        .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut drv = driver(root.clone(), seen.clone());
        assert!(drv.tick_cycle_at(T0 + 60).is_empty());
        assert!(seen.lock().unwrap().is_empty());
        assert_eq!(
            task_of(&root.join("kanban.db"), &task_id).status,
            TaskStatus::Ready
        );
        // The explicit (dashboard) path is not gated by the switch.
        let board = crate::kanban_boards::board_for_slug(&root, "default").unwrap();
        let report = drv.tick_board_at(&board, 1, false, T0 + 60).unwrap();
        assert_eq!(report.spawned.len(), 1, "{report:?}");
    }

    /// Worker factory recording every invocation; a card titled
    /// `hold…` blocks its worker until `release` is set.
    fn gated_factory(calls: Invocations, release: Arc<AtomicBool>) -> Arc<KanbanWorkerFactory> {
        Arc::new(move |_info: &ProfileInfo, db: &Path| -> Arc<dyn WorkerFn> {
            let calls = calls.clone();
            let release = release.clone();
            let db = db.to_path_buf();
            Arc::new(move |ctx: &WorkerContext| {
                calls
                    .lock()
                    .unwrap()
                    .push((db.clone(), ctx.task_id.clone(), ctx.assignee.clone()));
                if ctx.title.starts_with("hold") {
                    let deadline = std::time::Instant::now() + Duration::from_secs(30);
                    while !release.load(Ordering::SeqCst) {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "test never released the held worker"
                        );
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                WorkerOutcome::Done {
                    result: Some("did the work".to_owned()),
                    summary: None,
                    observed_pr_head_sha: None,
                }
            })
        })
    }

    fn nudge(
        board: &BoardRef,
    ) -> (
        DispatchNudge,
        tokio::sync::oneshot::Receiver<KResult<DispatchReport>>,
    ) {
        let (reply, response) = tokio::sync::oneshot::channel();
        (
            DispatchNudge {
                board: board.clone(),
                max: 8,
                reply,
            },
            response,
        )
    }

    async fn refusal(response: Response) -> (StatusCode, serde_json::Value) {
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn kanban_nudge_runs_in_existing_driver() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join("profiles").join("worker")).unwrap();
        let alpha_db = seed_named_board(&root, "alpha", false);
        let beta_db = seed_named_board(&root, "beta", false);
        let alpha_task = seed_assigned(&alpha_db, "alpha work", Some("worker"));
        let beta_task = seed_assigned(&beta_db, "beta work", Some("worker"));
        // The timer cycle dispatches nothing here, so every tick the
        // test observes is one a nudge asked for.
        std::fs::write(
            root.join("config.yaml"),
            "kanban:\n  dispatch_in_gateway: false\n  max_in_progress_per_profile: 5\n",
        )
        .unwrap();
        let alpha = crate::kanban_boards::board_for_slug(&root, "alpha").unwrap();
        let beta = crate::kanban_boards::board_for_slug(&root, "beta").unwrap();
        let calls: Invocations = Arc::new(Mutex::new(Vec::new()));
        let release = Arc::new(AtomicBool::new(false));
        let ran_on_alpha = |calls: &Invocations| {
            calls
                .lock()
                .unwrap()
                .iter()
                .any(|(db, _, _)| *db == alpha_db)
        };

        // Dashboard-only state has no sender until a driver starts.
        let state = crate::state::RuntimeState::new(1, root.clone());
        assert!(state.kanban_nudge_sender().is_none());
        let (shutdown_tx, shutdown_rx) = crate::shutdown_pair();
        let factory = gated_factory(calls.clone(), release.clone());
        let driver_root = root.clone();
        let task = crate::serve::spawn_kanban_driver(
            &state,
            false,
            move || KanbanDriver::with_worker_factory(driver_root, None, factory),
            shutdown_rx,
        )
        .expect("driver starts when unattended drivers are enabled");

        // 1. A nudge ticks only its target board, in the driver.
        let report = dispatch_via_driver(state.kanban_nudge_sender(), beta.clone(), 8)
            .await
            .expect("beta tick");
        assert_eq!(
            report.spawned,
            vec![(beta_task.clone(), "worker".to_owned(), None)]
        );
        assert_eq!(
            calls.lock().unwrap().as_slice(),
            &[(
                beta_db.clone(),
                beta_task.clone(),
                Some("worker".to_owned())
            )]
        );
        assert_eq!(task_of(&beta_db, &beta_task).status, TaskStatus::Done);
        assert_eq!(task_of(&alpha_db, &alpha_task).status, TaskStatus::Ready);

        // 2. While a tick runs, one request may wait; the next is
        //    refused busy. A waiting request whose caller went away
        //    is skipped at pickup.
        let held = seed_assigned(&beta_db, "hold beta", Some("worker"));
        let sender = state.kanban_nudge_sender().expect("live sender");
        let (held_nudge, held_reply) = nudge(&beta);
        sender.try_send(held_nudge).expect("idle queue accepts");
        wait_until("the held worker to start", || {
            calls.lock().unwrap().iter().any(|(_, id, _)| *id == held)
        })
        .await;
        let (gone_nudge, gone_reply) = nudge(&alpha);
        drop(gone_reply);
        offer_dispatch_nudge(Some(&sender), gone_nudge).expect("the one slot is free");
        let (busy_nudge, _busy_reply) = nudge(&alpha);
        let busy = offer_dispatch_nudge(Some(&sender), busy_nudge).unwrap_err();
        assert_eq!(
            refusal(busy).await,
            (
                StatusCode::CONFLICT,
                serde_json::json!({ "detail": "kanban dispatcher busy" })
            )
        );
        release.store(true, Ordering::SeqCst);
        let held_report = held_reply.await.expect("held tick replies").unwrap();
        assert_eq!(
            held_report.spawned,
            vec![(held.clone(), "worker".to_owned(), None)]
        );
        // The slot frees only when the driver takes the canceled
        // request (until then a new request is rightly refused busy);
        // the next reply proves the driver finished with it first.
        wait_until("the driver to take the canceled request", || {
            sender.capacity() == DISPATCH_NUDGE_QUEUE_CAPACITY
        })
        .await;
        let after = dispatch_via_driver(state.kanban_nudge_sender(), beta.clone(), 8)
            .await
            .expect("empty beta tick");
        assert!(after.spawned.is_empty(), "{after:?}");
        assert!(!ran_on_alpha(&calls), "a canceled request ran a tick");
        assert_eq!(task_of(&alpha_db, &alpha_task).status, TaskStatus::Ready);

        // 3. Shutdown: the running tick settles and answers, the
        //    queued request is dropped untouched, the driver exits
        //    cleanly and no nudge is accepted afterwards.
        release.store(false, Ordering::SeqCst);
        let held_again = seed_assigned(&beta_db, "hold beta again", Some("worker"));
        let (running_nudge, running_reply) = nudge(&beta);
        sender.try_send(running_nudge).expect("idle queue accepts");
        wait_until("the second held worker to start", || {
            calls
                .lock()
                .unwrap()
                .iter()
                .any(|(_, id, _)| *id == held_again)
        })
        .await;
        let (queued_nudge, queued_reply) = nudge(&alpha);
        sender.try_send(queued_nudge).expect("the one slot is free");
        shutdown_tx.send(true).unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        release.store(true, Ordering::SeqCst);
        let running = running_reply.await.expect("running tick answers");
        assert_eq!(running.expect("running tick booked").spawned.len(), 1);
        assert!(
            queued_reply.await.is_err(),
            "a request queued at shutdown must be dropped, never ticked"
        );
        task.await.expect("driver exits without panicking");
        assert!(!ran_on_alpha(&calls));
        assert_eq!(task_of(&alpha_db, &alpha_task).status, TaskStatus::Ready);
        assert!(
            state.kanban_nudge_sender().is_none(),
            "closed after shutdown"
        );
        let (late_nudge, _late_reply) = nudge(&alpha);
        let late = offer_dispatch_nudge(Some(&sender), late_nudge).unwrap_err();
        assert_eq!(
            refusal(late).await,
            (
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({ "detail": "kanban dispatcher unavailable" })
            )
        );
        let absent = dispatch_via_driver(state.kanban_nudge_sender(), alpha.clone(), 8)
            .await
            .unwrap_err();
        assert_eq!(absent.status(), StatusCode::SERVICE_UNAVAILABLE);

        // 4. A refused startup (unattended drivers disabled) builds no
        //    driver and installs no sender.
        let refused_state = crate::state::RuntimeState::new(2, root.clone());
        let (_refused_tx, refused_rx) = crate::shutdown_pair();
        let none = crate::serve::spawn_kanban_driver(
            &refused_state,
            true,
            || -> KanbanDriver { panic!("a refused startup must not build a driver") },
            refused_rx,
        );
        assert!(none.is_none());
        assert!(refused_state.kanban_nudge_sender().is_none());
    }
}
