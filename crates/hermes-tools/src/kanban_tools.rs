//! `kanban_*` agent tools: the model-facing board surface over the
//! profile's own `hermes-kanban` store (upstream
//! `tools/kanban_tools.py` + `tools/kanban_tools_schemas.py`, schemas
//! ported faithfully including the trailing optional `board`).
//!
//! Store layout (this build): the kernel database is
//! `<profile_home>/kanban.db` (the Rust daemon driver's convention)
//! and attachment blobs live under
//! `<profile_home>/kanban/attachments/<task_id>/`. Unbound, only the
//! profile-local board exists: `board` omitted or `"default"` serves
//! it; any other slug is refused by name rather than silently
//! re-routed. A dispatcher-spawned worker may instead be bound to a
//! trusted [`KanbanWorkerBoard`] grant
//! ([`HermesToolRegistry::register_kanban_tools_for_worker_board`]):
//! every tool then uses the grant's database and attachment root,
//! `board` omitted/empty or the grant's exact slug serves it, and any
//! other slug (including `"default"`) is refused by name. Tool args
//! never carry a path, grant, lock, or profile-home override.
//!
//! Deviations from upstream, all forced by the registration contract
//! (handlers take resolved config, never environment reads):
//! - Dispatcher-worker identity (`HERMES_KANBAN_TASK` /
//!   `HERMES_KANBAN_RUN_ID` / `HERMES_KANBAN_CLAIM_LOCK`) arrives
//!   as an explicit resolver on [`KanbanToolConfig`] (default
//!   `None`), wired per worker turn by the daemon driver / turn
//!   integration — tools never read process environment for it.
//!   With a grant present: omitted `task_id` defaults to the
//!   worker's own task, lifecycle mutations are scoped to that
//!   task and thread `expected_run_id` (fail-closed when the grant
//!   carries no run id), and heartbeat uses claim-lock proof.
//!   Without one (orchestrator/CLI paths) behavior is unchanged.
//!   The delegated-child guard has no counterpart here (no
//!   delegation env marker is wired in this build).
//! - Comment author / `created_by` identity is the profile-home leaf
//!   name (fallback `"worker"`), never caller args.
//! - `kanban_create` resolves a non-blank `project` against the
//!   profile's own `projects.db` (read-only, upstream
//!   `get_project` id-then-slug order) and refuses an unknown
//!   project by name. Upstream silently drops an unresolvable
//!   link and creates a scratch task instead; this build refuses
//!   so a typo never files work in the wrong workspace. The
//!   cross-profile `project_source_task_id` fallback is not
//!   wired (no tool arg carries it upstream either).
//! - `dry_run` on `kanban_create` / `kanban_complete` /
//!   `kanban_block` is a Rust extension: upstream tools have no
//!   dry-run (its dry-runs are CLI `promote`/`dispatch`). It
//!   validates through the kernel dry-run previews and persists
//!   nothing.
//! - `kanban_request_review` does not verify the reviewer profile
//!   exists (no profile registry is reachable from this config).
//! - Goal-mode completion judging fails open, matching upstream
//!   when no judge is reachable; the deterministic goal-mode block
//!   kinds and schedule refusal are enforced.
//! - Naive `until`/marker timestamps parse as UTC (upstream uses
//!   the configured Hermes timezone; none is wired here).
//! - `subscribed` in `kanban_create`'s reply is always `false`:
//!   notify subscriptions are not in the Rust kernel yet.
//! - `kanban_heartbeat` extends the lease by status alone only on
//!   the orchestrator path (see `KanbanDb::heartbeat_task`); a
//!   granted worker must present its claim lock.
//! - Handoff `artifacts` are copied into the task's durable
//!   attachment store before any state change (missing, oversized,
//!   or non-file sources refuse by name with no state change);
//!   dry-runs validate without copying. `kanban_complete` /
//!   `kanban_block` `force=true` is the explicit operator override
//!   of the live-claim fence, refused for granted workers.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use base64::Engine;
use hermes_contracts::{ContractsResult, ToolSpec};
use hermes_kanban::{
    BlockKind, CompleteOpts, CreateTask, KanbanDb, KanbanWorkerIdentity, Task, TaskAttachment,
    TaskStatus,
};
use hermes_media::transport::{HttpBody, HttpRequest, HttpTransport, ReqwestTransport};
use hermes_security::RegexSecretScanner;
use hermes_security::SecretScanner;
use serde_json::{Map, Value, json};

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};
use crate::url_guard::{DnsResolver, is_public_ip};

/// Attachment size cap (upstream `KANBAN_ATTACHMENT_MAX_BYTES`).
pub const KANBAN_ATTACHMENT_MAX_BYTES: usize = 25 * 1024 * 1024;
/// `kanban_list` default page size (upstream schema default).
pub const KANBAN_LIST_DEFAULT_LIMIT: i64 = 50;
/// `kanban_list` maximum page size (upstream schema maximum).
pub const KANBAN_LIST_MAX_LIMIT: i64 = 200;
/// Manual redirect budget for `kanban_attach_url` (upstream).
const MAX_ATTACH_URL_REDIRECTS: usize = 5;
/// Overall download budget for `kanban_attach_url` (upstream 30s).
const ATTACH_URL_TIMEOUT_SECS: u64 = 30;
/// Valid `kanban_block` kinds (upstream `VALID_BLOCK_KINDS`).
const VALID_BLOCK_KINDS: [&str; 4] = ["dependency", "needs_input", "capability", "transient"];
/// Block kinds a goal-mode task may use (upstream
/// `_GOAL_MODE_BLOCK_ALLOWED_KINDS`).
const GOAL_MODE_BLOCK_ALLOWED_KINDS: [&str; 2] = ["dependency", "needs_input"];
/// Status strings for `kanban_list`, sorted (upstream
/// `sorted(VALID_STATUSES)` for error text).
const VALID_STATUSES_SORTED: [&str; 9] = [
    "archived",
    "blocked",
    "done",
    "ready",
    "review",
    "running",
    "scheduled",
    "todo",
    "triage",
];

const DESC_TASK_ID_DEFAULT: &str = "Task id. If omitted, defaults to HERMES_KANBAN_TASK from the env — the task the dispatcher spawned you to work on. That default only exists for a dispatcher-spawned worker; any other caller has no default and must pass an explicit task_id (use kanban_list to discover ids).";
const DESC_BOARD: &str = "Kanban board slug to target. When omitted, the call resolves the active board the usual way: HERMES_KANBAN_DB env → HERMES_KANBAN_BOARD env → the 'current' symlink under the kanban home → 'default'. Pass an explicit slug only when the caller (e.g. a Telegram routing layer) needs to override the env-pinned active board for this one call.";

/// Resolves the dispatcher-granted worker identity for the
/// current turn (upstream `HERMES_KANBAN_TASK` / `_RUN_ID` /
/// `_CLAIM_LOCK` env, carried explicitly — tools never read
/// process environment). `None` (the default) means an
/// orchestrator/CLI session with no worker grant.
pub type WorkerIdentityResolver = Arc<dyn Fn() -> Option<KanbanWorkerIdentity> + Send + Sync>;

/// A trusted board grant for one worker turn (upstream
/// `kanban_db.scoped_current_board` pinning the dispatched board).
/// The daemon builds it from a checked board reference; it never
/// comes from tool args, environment, or a profile-home override.
/// While bound, every `kanban_*` tool reads and writes `db_path`,
/// stores artifacts under `attachments_root`, and accepts `board`
/// only when omitted, empty, or exactly `slug`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KanbanWorkerBoard {
    /// The bound board's slug, compared exactly against tool args.
    pub slug: String,
    /// Absolute path of the board's existing kernel database.
    pub db_path: PathBuf,
    /// Absolute root of the board's per-task attachment store.
    pub attachments_root: PathBuf,
}

/// Resolved configuration for the kanban tools: the profile home
/// (whose `kanban.db` is the board), plus the `kanban_attach_url`
/// fetch seams. Production wiring leaves both seams `None` (a
/// no-redirect reqwest transport and the system resolver).
#[derive(Clone)]
pub struct KanbanToolConfig {
    /// Profile home directory; the board is `<profile_home>/kanban.db`.
    pub profile_home: PathBuf,
    /// HTTP transport for `kanban_attach_url`; must not follow
    /// redirects itself (the handler revalidates every hop).
    pub http_transport: Option<Arc<dyn HttpTransport>>,
    /// DNS resolver for the SSRF guard; `None` uses the system resolver.
    pub dns_resolver: Option<Arc<DnsResolver>>,
    /// Worker-identity resolver for dispatcher-spawned turns;
    /// `None` (default) keeps orchestrator semantics.
    pub worker_identity_resolver: Option<WorkerIdentityResolver>,
}

impl KanbanToolConfig {
    /// Production defaults over `profile_home`.
    pub fn new(profile_home: impl Into<PathBuf>) -> Self {
        Self {
            profile_home: profile_home.into(),
            http_transport: None,
            dns_resolver: None,
            worker_identity_resolver: None,
        }
    }

    /// Production defaults with a worker-identity resolver wired
    /// (daemon driver / per-turn integration supplies the grant).
    pub fn with_worker_identity(
        profile_home: impl Into<PathBuf>,
        resolver: WorkerIdentityResolver,
    ) -> Self {
        Self {
            worker_identity_resolver: Some(resolver),
            ..Self::new(profile_home)
        }
    }
}

/// Shared handler state: the owned kernel store plus the persisted
/// identity stamped into board records.
struct KanbanCtx {
    db: Arc<KanbanDb>,
    profile_home: PathBuf,
    identity: String,
    http: Arc<dyn HttpTransport>,
    resolver: Option<Arc<DnsResolver>>,
    worker_identity_resolver: Option<WorkerIdentityResolver>,
    /// Trusted board grant for a bound worker turn; `None` keeps the
    /// profile-local board.
    board: Option<KanbanWorkerBoard>,
}

impl KanbanCtx {
    fn attachments_root(&self) -> PathBuf {
        match &self.board {
            Some(board) => board.attachments_root.clone(),
            None => self.profile_home.join("kanban").join("attachments"),
        }
    }

    fn now(&self) -> i64 {
        hermes_kanban::now_unix()
    }

    /// The dispatcher grant for this turn, when wired.
    fn worker_identity(&self) -> Option<KanbanWorkerIdentity> {
        self.worker_identity_resolver.as_ref().and_then(|r| r())
    }
}

/// Profile identity persisted into board records (comment author,
/// `created_by`): the profile-home leaf name, falling back to
/// upstream's generic `"worker"` (never taken from tool args).
fn persisted_identity(profile_home: &Path) -> String {
    match profile_home.file_name().and_then(|n| n.to_str()) {
        Some(name) if !name.is_empty() && !name.starts_with('.') => name.to_string(),
        _ => "worker".to_string(),
    }
}

impl HermesToolRegistry {
    /// Register all 15 `kanban_*` tools over the profile's own store
    /// at `<profile_home>/kanban.db` (created on first use).
    pub fn register_kanban_tools(&self, profile_home: &Path) -> ContractsResult<()> {
        self.register_kanban_tools_with_config(KanbanToolConfig::new(profile_home))
    }

    /// Register with a worker-identity resolver (dispatcher-spawned
    /// turns; default `None` keeps orchestrator semantics).
    pub fn register_kanban_tools_with_identity(
        &self,
        profile_home: &Path,
        resolver: WorkerIdentityResolver,
    ) -> ContractsResult<()> {
        self.register_kanban_tools_with_config(KanbanToolConfig::with_worker_identity(
            profile_home,
            resolver,
        ))
    }

    /// Register for a dispatcher-spawned worker bound to a trusted
    /// board grant: every tool targets `board.db_path` (which must
    /// already exist — a stale grant is refused, never re-created as
    /// an empty board) and `board.attachments_root`, never the
    /// profile's own board. `profile_home` still supplies the
    /// persisted identity and the profile's project registry.
    pub fn register_kanban_tools_for_worker_board(
        &self,
        profile_home: &Path,
        board: &KanbanWorkerBoard,
        resolver: WorkerIdentityResolver,
    ) -> ContractsResult<()> {
        self.register_kanban_tools_bound(
            KanbanToolConfig::with_worker_identity(profile_home, resolver),
            Some(board),
        )
    }
}

/// Refuse a malformed grant before anything is opened: an empty slug
/// or a relative path would resolve against ambient process state.
fn validate_board_grant(board: &KanbanWorkerBoard) -> ContractsResult<()> {
    let refuse = |why: String| {
        Err(hermes_contracts::ContractsError::Backend(format!(
            "kanban board grant {:?} refused: {why}",
            board.slug
        )))
    };
    if board.slug.is_empty() {
        return refuse("slug is empty".to_string());
    }
    if !board.db_path.is_absolute() {
        return refuse(format!("db_path {:?} is not absolute", board.db_path));
    }
    if !board.attachments_root.is_absolute() {
        return refuse(format!(
            "attachments_root {:?} is not absolute",
            board.attachments_root
        ));
    }
    Ok(())
}

/// Build the shared context: open the board database and resolve the
/// production fetch seams. Unbound, the profile-local
/// `<profile_home>/kanban.db` is opened (created on first use);
/// bound, the granted database is opened without creating anything.
fn open_ctx(
    config: &KanbanToolConfig,
    board: Option<&KanbanWorkerBoard>,
) -> ContractsResult<KanbanCtx> {
    let db = match board {
        None => {
            let db_path = config.profile_home.join("kanban.db");
            KanbanDb::open(&db_path).map_err(|e| {
                hermes_contracts::ContractsError::Backend(format!("kanban store {db_path:?}: {e}"))
            })?
        }
        Some(board) => {
            validate_board_grant(board)?;
            KanbanDb::open_existing(&board.db_path).map_err(|e| {
                hermes_contracts::ContractsError::Backend(format!(
                    "kanban board {:?} store {:?}: {e}",
                    board.slug, board.db_path
                ))
            })?
        }
    };
    let http: Arc<dyn HttpTransport> = match &config.http_transport {
        Some(t) => t.clone(),
        None => Arc::new(ReqwestTransport::no_redirect()),
    };
    Ok(KanbanCtx {
        identity: persisted_identity(&config.profile_home),
        profile_home: config.profile_home.clone(),
        db: Arc::new(db),
        http,
        resolver: config.dns_resolver.clone(),
        worker_identity_resolver: config.worker_identity_resolver.clone(),
        board: board.cloned(),
    })
}

fn err(message: impl Into<String>) -> Value {
    json!({"error": message.into()})
}

/// Python truthiness for the scalar shapes coercion produces:
/// `value and str(value).strip()` in upstream `_require_text`.
fn truthy_text(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => (!s.trim().is_empty()).then(|| s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn arg_string(args: &Map<String, Value>, name: &str) -> Option<String> {
    args.get(name).and_then(truthy_text)
}

/// Upstream `_require_text`: reject missing/blank with `message`.
fn require_text(args: &Map<String, Value>, name: &str, message: &str) -> Result<String, String> {
    match args.get(name).and_then(truthy_text) {
        Some(v) => Ok(v),
        None => Err(message.to_string()),
    }
}

/// Upstream `tool_error` for kernel failures: `f"{tool}: {e}"`.
fn kernel_err(tool: &str, e: &hermes_kanban::KanbanError) -> Value {
    err(format!("{tool}: {e}"))
}

fn redact(text: &str) -> String {
    RegexSecretScanner::new().redact_text(text)
}

fn redact_opt(value: Option<String>) -> Option<String> {
    value.map(|v| redact(&v))
}

/// Leaf-by-leaf metadata redaction (upstream `_redact_metadata`).
fn redact_metadata(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(redact(s)),
        Value::Array(items) => Value::Array(items.iter().map(redact_metadata).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), redact_metadata(v)))
                .collect(),
        ),
        other => other.clone(),
    }
}

fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Upstream `_require_dict_metadata`.
fn require_dict_metadata(value: Option<&Value>) -> Result<(), String> {
    match value {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(_)) => Ok(()),
        Some(other) => Err(format!(
            "metadata must be an object/dict, got {}",
            python_type_name(other)
        )),
    }
}

/// Upstream `_coerce_str_list`: a single string wraps to a one-item
/// list; `strip` stringifies, strips, and drops empties.
fn coerce_str_list(
    value: Option<&Value>,
    name: &str,
    what: &str,
    strip: bool,
) -> Result<Option<Vec<String>>, String> {
    let Some(value) = value else { return Ok(None) };
    if value.is_null() {
        return Ok(None);
    }
    let items: Vec<Value> = match value {
        Value::String(_) => vec![value.clone()],
        Value::Array(items) => items.clone(),
        other => {
            return Err(format!(
                "{name} must be a list of {what}, got {}",
                python_type_name(other)
            ));
        }
    };
    let mut out = Vec::with_capacity(items.len());
    for item in &items {
        let text = match item {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            other => other.to_string(),
        };
        if strip {
            let text = text.trim().to_string();
            if !text.is_empty() {
                out.push(text);
            }
        } else {
            out.push(text);
        }
    }
    Ok(Some(out))
}

/// Upstream `_merge_artifacts`: fold artifacts into
/// `metadata["artifacts"]` (merged, deduped, order-preserving).
fn merge_artifacts(metadata: Option<Value>, artifacts: &[String]) -> Result<Value, String> {
    require_dict_metadata(metadata.as_ref())?;
    let mut map = match metadata {
        Some(Value::Object(m)) => m,
        _ => Map::new(),
    };
    let existing: Vec<String> = match map.get("artifacts") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|i| i.as_str().map(|s| s.trim().to_string()))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    };
    if map.contains_key("artifacts") && !matches!(map.get("artifacts"), Some(Value::Array(_))) {
        map.insert("artifacts".into(), json!(artifacts));
        return Ok(Value::Object(map));
    }
    let mut merged: Vec<String> = Vec::new();
    for item in existing.iter().chain(artifacts.iter()) {
        if !merged.contains(item) {
            merged.push(item.clone());
        }
    }
    map.insert("artifacts".into(), json!(merged));
    Ok(Value::Object(map))
}

/// Upstream `_parse_bool_arg`.
fn parse_bool_arg(args: &Map<String, Value>, name: &str) -> Result<bool, String> {
    match args.get(name) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => {
            let text = match other {
                Value::String(s) => s.trim().to_lowercase(),
                Value::Number(n) => n.to_string(),
                _ => other.to_string(),
            };
            match text.as_str() {
                "true" | "1" | "yes" => Ok(true),
                "false" | "0" | "no" => Ok(false),
                _ => Err(format!("{name} must be a boolean or 'true'/'false'")),
            }
        }
    }
}

/// Upstream `_opt_int` (ints, floats truncated, numeric strings).
fn opt_int(value: Option<&Value>, default: Option<i64>) -> Option<i64> {
    match value {
        None | Some(Value::Null) => default,
        Some(Value::Bool(b)) => Some(i64::from(*b)),
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Some(Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .ok()
            .or_else(|| s.trim().parse::<f64>().ok().map(|f| f as i64)),
        Some(_) => default,
    }
}

/// The board gate (upstream `_board` + wrapper), shared by every
/// tool. Unbound, only the profile-local board exists: `board`
/// accepts omission, empty, or `"default"`. Bound to a worker grant,
/// `board` accepts omission, empty, or the grant's exact slug. Any
/// other value is refused by name; the arg never selects a path.
fn check_board(args: &Map<String, Value>, ctx: &KanbanCtx) -> Result<(), String> {
    let profile_home = &ctx.profile_home;
    match (args.get("board"), &ctx.board) {
        (None | Some(Value::Null), _) => Ok(()),
        (Some(Value::String(s)), Some(bound)) if s.is_empty() || *s == bound.slug => Ok(()),
        (Some(Value::String(s)), Some(bound)) => Err(format!(
            "kanban board {s:?} is not available to this worker: this turn is \
             bound to board {:?}. Omit board or pass {:?}.",
            bound.slug, bound.slug
        )),
        (Some(Value::String(s)), None) if s.is_empty() || s == "default" => Ok(()),
        (Some(Value::String(s)), None) => Err(format!(
            "kanban board {s:?} is not available in this build: only the \
             profile-local board ({}/kanban.db) exists. Omit board or pass \
             \"default\".",
            profile_home.display()
        )),
        (Some(other), _) => Err(format!(
            "board must be a string, got {}",
            python_type_name(other)
        )),
    }
}

/// Unknown-parameter refusal (upstream `_kanban_handler` wrapper):
/// rejects typos before a handoff can succeed without its artifacts.
/// `allowed` includes compat extras; the message lists schema props.
fn check_unknown(
    tool: &str,
    args: &Map<String, Value>,
    allowed: &[&str],
    valid_display: &[&str],
) -> Result<(), String> {
    let mut unknown: Vec<&str> = args
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let mut valid: Vec<&str> = valid_display.to_vec();
    valid.sort_unstable();
    Err(format!(
        "{tool}: unknown parameter(s): {}. Valid parameters: {}. Nothing changed.",
        unknown.join(", "),
        valid.join(", ")
    ))
}

/// Task id resolution (upstream `_require_task_id`): explicit arg
/// wins; otherwise the worker grant's own task when wired;
/// otherwise a named refusal.
fn resolve_task_id(ctx: &KanbanCtx, args: &Map<String, Value>) -> Result<String, String> {
    if let Some(tid) = arg_string(args, "task_id") {
        return Ok(tid.trim().to_string());
    }
    if let Some(worker) = ctx.worker_identity() {
        return Ok(worker.task_id);
    }
    Err(
        "task_id is required: this session has no dispatcher-assigned task to \
         default to. Pass an explicit task_id; discover task ids with kanban_list."
            .to_string(),
    )
}

/// Worker-ownership guard for run-lifecycle mutations (upstream
/// `_worker_guard`): with a grant present the target must be the
/// worker's own task and the grant must carry a run id, which is
/// returned as the kernel `expected_run_id` proof. Without a
/// grant (orchestrator path) returns `None` — the kernel's status
/// CAS and live-claim fence still apply.
fn worker_guard(ctx: &KanbanCtx, tool: &str, tid: &str) -> Result<Option<i64>, String> {
    let Some(worker) = ctx.worker_identity() else {
        return Ok(None);
    };
    if tid != worker.task_id {
        return Err(format!(
            "{tool} refused: worker is scoped to task {}; refusing to mutate {tid}. \
             Use kanban_comment to hand off information to other tasks, or \
             kanban_create to spawn follow-up work.",
            worker.task_id
        ));
    }
    match worker.run_id {
        Some(run_id) => Ok(Some(run_id)),
        None => Err(format!(
            "{tool} refused: this worker cannot resolve its run id, so it cannot \
             prove ownership of the card's current run. A stale or unbound worker \
             must not terminate a run a live successor owns. Re-run through the \
             dispatcher so the run id is pinned, or use an orchestrator/CLI path \
             that passes an explicit expected_run_id."
        )),
    }
}

/// Scope check for non-lifecycle worker tools (heartbeat):
/// a granted worker may only act on its own task.
fn worker_scope(ctx: &KanbanCtx, tool: &str, tid: &str) -> Result<(), String> {
    if let Some(worker) = ctx.worker_identity()
        && tid != worker.task_id
    {
        return Err(format!(
            "{tool} refused: worker is scoped to task {}; refusing to act on {tid}.",
            worker.task_id
        ));
    }
    Ok(())
}

fn existing_task(ctx: &KanbanCtx, tid: &str) -> Result<Task, Value> {
    match ctx.db.get_task(tid) {
        Ok(Some(task)) => Ok(task),
        Ok(None) => Err(err(format!("task {tid} not found"))),
        Err(e) => Err(kernel_err("kanban", &e)),
    }
}

/// Upstream `_ok_landed`: success payload with the landed status.
fn ok_landed(ctx: &KanbanCtx, tid: &str, default_status: &str, extra: Value) -> Value {
    let run_id = ctx
        .db
        .latest_run(tid)
        .ok()
        .flatten()
        .map(|r| json!(r.id))
        .unwrap_or(Value::Null);
    let status = ctx
        .db
        .get_task(tid)
        .ok()
        .flatten()
        .map(|t| t.status.as_str().to_string())
        .unwrap_or_else(|| default_status.to_string());
    let mut out = json!({"ok": true, "task_id": tid, "run_id": run_id, "status": status});
    if let (Value::Object(base), Value::Object(extra_map)) = (&mut out, extra) {
        base.extend(extra_map);
    }
    out
}

fn parse_payload(raw: &Option<String>) -> Value {
    match raw {
        None => Value::Null,
        Some(text) => serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
    }
}

fn task_fields(task: &Task) -> Value {
    json!({
        "id": task.id,
        "title": task.title,
        "body": task.body,
        "assignee": task.assignee,
        "status": task.status.as_str(),
        "tenant": task.tenant,
        "priority": task.priority,
        "workspace_kind": task.workspace_kind,
        "workspace_path": task.workspace_path,
        "created_by": task.created_by,
        "created_at": task.created_at,
        "started_at": task.started_at,
        "completed_at": task.completed_at,
        "result": task.result,
        "current_run_id": task.current_run_id,
        "model_override": task.model_override,
        "provider_override": task.provider_override,
        "completion_contract": task.completion_contract,
        "last_failure_error": task.last_failure_error,
    })
}

fn task_summary_fields(ctx: &KanbanCtx, task: &Task) -> Value {
    let parents = ctx.db.parent_ids(&task.id).unwrap_or_default();
    let children = ctx.db.child_ids(&task.id).unwrap_or_default();
    let (parent_count, child_count) = (parents.len(), children.len());
    json!({
        "id": task.id,
        "title": task.title,
        "assignee": task.assignee,
        "status": task.status.as_str(),
        "priority": task.priority,
        "tenant": task.tenant,
        "workspace_kind": task.workspace_kind,
        "workspace_path": task.workspace_path,
        "project_id": task.project_id,
        "created_by": task.created_by,
        "created_at": task.created_at,
        "started_at": task.started_at,
        "completed_at": task.completed_at,
        "current_run_id": task.current_run_id,
        "model_override": task.model_override,
        "provider_override": task.provider_override,
        "parents": parents,
        "children": children,
        "parent_count": parent_count,
        "child_count": child_count,
    })
}

fn attachment_fields(att: &TaskAttachment) -> Value {
    json!({
        "id": att.id,
        "filename": att.filename,
        "content_type": att.content_type,
        "size": att.size,
        "uploaded_by": att.uploaded_by,
        "stored_path": att.stored_path,
        "created_at": att.created_at,
    })
}

fn prop(type_: &str, description: &str) -> Value {
    json!({"type": type_, "description": description})
}

/// Every kanban tool takes the optional trailing `board` (upstream
/// `_schema`).
fn schema(
    name: &str,
    description: &str,
    mut properties: Map<String, Value>,
    required: &[&str],
) -> ToolSpec {
    properties.insert("board".into(), prop("string", DESC_BOARD));
    ToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        parameters: json!({
            "type": "object",
            "properties": properties,
            "required": required,
        }),
    }
}

fn props(entries: Vec<(&str, Value)>) -> Map<String, Value> {
    entries
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
}

pub fn kanban_show_spec() -> ToolSpec {
    schema(
        "kanban_show",
        "Read a task's full state: body, assignee, parent handoffs, attempts, comments. It also carries the title and recent events. Use this to (re)orient yourself before starting work, especially on retries. The response includes a pre-formatted ``worker_context`` string suitable for inclusion verbatim in your reasoning. Outside a dispatcher-spawned worker there is no default task: a bare call returns a pointer to ``kanban_list`` instead of task state.",
        props(vec![("task_id", prop("string", DESC_TASK_ID_DEFAULT))]),
        &[],
    )
}

pub fn kanban_list_spec() -> ToolSpec {
    schema(
        "kanban_list",
        "List Kanban task summaries so an orchestrator can discover work to route. Supports the same core filters as the CLI: assignee, status, tenant, include_archived, and limit. Returns compact rows with ids, title, status, assignee, priority, parent/child ids, and counts. Bounded, with truncation metadata. Also recomputes ready tasks before listing, matching the CLI. Orchestrator-only — dispatcher-spawned task workers never see this tool.",
        props(vec![
            (
                "assignee",
                prop("string", "Optional assignee/profile filter."),
            ),
            (
                "status",
                json!({"type": "string", "enum": ["triage", "todo", "scheduled", "ready", "running", "blocked", "review", "done", "archived"], "description": "Optional task status filter."}),
            ),
            (
                "tenant",
                prop("string", "Optional tenant/project namespace filter."),
            ),
            (
                "include_archived",
                json!({"type": "boolean", "description": "Include archived tasks.", "default": false}),
            ),
            (
                "limit",
                json!({"type": "integer", "description": "Optional maximum rows to return.", "default": KANBAN_LIST_DEFAULT_LIMIT, "maximum": KANBAN_LIST_MAX_LIMIT}),
            ),
        ]),
        &[],
    )
}

pub fn kanban_complete_spec() -> ToolSpec {
    schema(
        "kanban_complete",
        "Mark your current task done with a structured handoff for others. Prefer ``summary`` for a human-readable 1-3 sentence description of what you did; put machine-readable facts in ``metadata`` (changed_files, tests_run, decisions, findings, etc). At least one of ``summary`` or ``result`` is required. If you created new tasks via ``kanban_create`` during this run, list their ids in ``created_cards`` — the kernel verifies them so phantom references are caught before they leak into downstream automation. If you produced deliverable files (charts, PDFs, spreadsheets, generated images), list their absolute paths in ``artifacts`` — the gateway notifier will upload them as native attachments to the human who subscribed to the task, so the deliverable lands in their chat alongside the summary instead of being a path they have to fetch by hand.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "summary",
                prop(
                    "string",
                    "Human-readable handoff, 1-3 sentences. Appears in Run History on the dashboard and in downstream workers' context.",
                ),
            ),
            (
                "metadata",
                prop(
                    "object",
                    "Free-form dict of structured facts about this attempt — {\"changed_files\": [...], \"tests_run\": 12, \"findings\": [...]}. Surfaced to downstream workers alongside ``summary``.",
                ),
            ),
            (
                "result",
                prop(
                    "string",
                    "Short result log line (legacy field, maps to task.result). Use ``summary`` instead when possible; this exists for compatibility with callers that still set --result on the CLI.",
                ),
            ),
            (
                "created_cards",
                json!({"type": "array", "items": {"type": "string"}, "description": "Optional structured manifest of task ids you created via ``kanban_create`` during this run. The kernel verifies each id exists and was created by this worker's profile; any phantom id blocks the completion with an error listing what went wrong (auditable in the task's events). Only list ids you got back from a successful ``kanban_create`` call — do not invent or remember ids from prose. Omit the field if you did not create any cards."}),
            ),
            (
                "artifacts",
                json!({"type": "array", "items": {"type": "string"}, "description": "Optional list of absolute paths to deliverable files you produced during this run — generated charts, PDFs, spreadsheets, images, archives. Examples: [\"~/.hermes/cache/scratch/q3-revenue.png\", \"~/.hermes/cache/scratch/report.pdf\"]. The gateway notifier uploads each path as a native attachment to the subscribed chat (images embed inline, everything else uploads as a file) so the deliverable lands with the completion notification. Skip intermediate scratch files and references that are not the deliverable. The path must exist on disk at completion. Files inside a managed scratch workspace are copied to durable task attachments before cleanup; a missing declared scratch artifact keeps the task in-flight so you can fix the path and retry."}),
            ),
            (
                "dry_run",
                json!({"type": "boolean", "description": "Optional dry-run (Rust extension beyond upstream tools): validate the completion against every kernel gate and report would_complete without persisting anything. Default false.", "default": false}),
            ),
            (
                "force",
                json!({"type": "boolean", "description": "Optional operator override (no worker grant only): complete even though another run holds a live claim. Audited on the completion event. A dispatcher worker must never set this — it proves ownership with its run id instead. Default false.", "default": false}),
            ),
        ]),
        &[],
    )
}

pub fn kanban_block_spec() -> ToolSpec {
    schema(
        "kanban_block",
        "Stop work on this task and route it according to WHY you're stuck. Set ``kind`` to say which: 'dependency' (waiting on another task — goes to todo and auto-resumes when that task finishes, no human needed), 'needs_input' (you need a human decision/answer), 'capability' (a hard wall: no access, missing credentials, an action no agent can do), or 'transient' (a flaky failure that may clear). ``reason`` is shown to the human on the board. If a task keeps getting unblocked and re-blocked for the same reason, it is auto-escalated to triage. Use for genuine blockers only — don't block on things you can resolve yourself.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "reason",
                prop(
                    "string",
                    "What you need answered or what stopped you, in one or two sentences. Don't paste the whole conversation; the human has the board and can ask follow-ups via comments.",
                ),
            ),
            (
                "kind",
                json!({"type": "string", "enum": ["dependency", "needs_input", "capability", "transient"], "description": "Why you're blocked. 'dependency' waits in todo and resumes automatically when an incomplete parent finishes; if no parent is open it is recorded as needs_input instead. The others surface to a human. Omit only if none apply."}),
            ),
            (
                "dry_run",
                json!({"type": "boolean", "description": "Optional dry-run (Rust extension beyond upstream tools): validate the block transition and report the landed status/effective kind without persisting anything. Default false.", "default": false}),
            ),
            (
                "force",
                json!({"type": "boolean", "description": "Optional operator override (no worker grant only): block even though another run holds a live claim, clearing that claim. Audited as operator_force on the block event. A dispatcher worker must never set this — it proves ownership with its run id instead. Default false.", "default": false}),
            ),
        ]),
        &["reason"],
    )
}

pub fn kanban_schedule_spec() -> ToolSpec {
    schema(
        "kanban_schedule",
        "Park your task as 'scheduled' while it waits for a time or external event. This ends the current run and makes the task non-dispatchable. With an ``until`` deadline (or a ``SCHEDULED_UNTIL=<ISO8601>`` marker in ``reason``) the dispatcher wakes it automatically once the deadline passes; without one (an event-park) an orchestrator must unblock it. A marker or ``until`` that cannot be read is refused instead of parked.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "reason",
                prop(
                    "string",
                    "Optional reason or machine-readable wake-up marker recorded on the completed run and scheduled event.",
                ),
            ),
            (
                "until",
                prop(
                    "string",
                    "Optional ISO8601 wake deadline, e.g. 2026-10-14T09:30:00+03:00; a stamp without an offset is in the configured Hermes timezone.",
                ),
            ),
        ]),
        &[],
    )
}

pub fn kanban_request_review_spec() -> ToolSpec {
    schema(
        "kanban_request_review",
        "Hand a finished, self-verified task to a human or reviewer before it is done. Moves the task to the 'review' column and notifies the subscriber. Unlike ``kanban_block`` this is NOT a blocker — it never counts toward unblock-loop detection, so a task can cycle through review across follow-ups without ever being falsely escalated to triage. Use this instead of blocking with a free-form 'review-required:' reason.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "summary",
                prop(
                    "string",
                    "What was implemented and how it was verified, in one or two sentences — shown to the reviewer. Don't paste the whole diff; the reviewer has the board and the PR.",
                ),
            ),
            (
                "reviewer",
                prop(
                    "string",
                    "Optional reviewer profile. When provided, the task is reassigned to that profile before review dispatch.",
                ),
            ),
            (
                "metadata",
                json!({"type": "object", "description": "Optional structured handoff facts for the reviewer, such as changed_files, tests_run, commit, or decisions.", "additionalProperties": true}),
            ),
            (
                "artifacts",
                json!({"type": "array", "items": {"type": "string"}, "description": "Optional list of absolute paths to deliverable files this handoff names — generated charts, PDFs, spreadsheets, images, archives. Examples: ['~/.hermes/cache/scratch/q3-revenue.png', '~/.hermes/cache/scratch/report.pdf']. A review handoff is the last implementer transition, so the kernel copies these into the task's durable attachments before the reviewer's completion cleans the scratch workspace up, and the gateway notifier uploads them as native attachments to the subscribed chat. A missing declared scratch artifact keeps the task in place so you can fix the path and retry."}),
            ),
        ]),
        &["summary"],
    )
}

pub fn kanban_request_changes_spec() -> ToolSpec {
    schema(
        "kanban_request_changes",
        "Reviewer verdict: send the task back to its implementer with required changes. This closes the review run, reapplies parent dependency gating, and requeues the task without using block-loop accounting. Only use from a task claimed from the review column; use kanban_block only for a genuine external blocker.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "reason",
                prop(
                    "string",
                    "Specific, actionable changes the implementer must make before requesting another review.",
                ),
            ),
        ]),
        &["reason"],
    )
}

pub fn kanban_heartbeat_spec() -> ToolSpec {
    schema(
        "kanban_heartbeat",
        "Signal you're still alive during a long operation (training, encoding, crawls). Call every few minutes so humans see liveness separately from PID checks. Pure side effect — no work changes.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "note",
                prop(
                    "string",
                    "Optional short note describing current progress. Shown in the event log.",
                ),
            ),
        ]),
        &[],
    )
}

pub fn kanban_comment_spec() -> ToolSpec {
    schema(
        "kanban_comment",
        "Append a comment to a task's thread. Use for durable notes that should outlive this run (questions for the next worker, partial findings, rationale). Ephemeral reasoning doesn't belong here — use your normal response instead.",
        props(vec![
            (
                "task_id",
                prop(
                    "string",
                    "Task id. Required (may be your own task or another's — comment threads are per-task). Outside a dispatcher-spawned worker there is no default; use kanban_list to discover ids.",
                ),
            ),
            ("body", prop("string", "Markdown-supported comment body.")),
        ]),
        &["task_id", "body"],
    )
}

pub fn kanban_attach_spec() -> ToolSpec {
    schema(
        "kanban_attach",
        "Attach a file to a task by passing its bytes inline (base64). Use for genuine file artifacts the next worker or a human should be able to download — generated reports, images, exports. The file is stored as a real attachment (not a comment link) under the task's attachments dir, capped at 25 MB. Prefer kanban_attach_url when you only have a URL.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            (
                "filename",
                prop(
                    "string",
                    "File name to store it under (e.g. 'report.pdf'). Directory components are stripped; only the leaf is kept.",
                ),
            ),
            (
                "content_base64",
                json!({"type": "string", "description": "The file contents, base64-encoded. Max 25 MB decoded."}),
            ),
            (
                "content_type",
                prop("string", "Optional MIME type (e.g. 'application/pdf')."),
            ),
        ]),
        &["filename", "content_base64"],
    )
}

pub fn kanban_attach_url_spec() -> ToolSpec {
    schema(
        "kanban_attach_url",
        "Attach a file to a task by URL (Hermes downloads it server-side, max 25 MB). Use when you have a link rather than the bytes. Only http/https URLs are accepted.",
        props(vec![
            ("task_id", prop("string", DESC_TASK_ID_DEFAULT)),
            ("url", prop("string", "http(s) URL to fetch and store.")),
            (
                "filename",
                prop(
                    "string",
                    "Optional name to store it under. Defaults to the URL path's leaf component.",
                ),
            ),
            (
                "content_type",
                prop(
                    "string",
                    "Optional MIME type override. Defaults to the Content-Type the server returns.",
                ),
            ),
        ]),
        &["url"],
    )
}

pub fn kanban_attachments_spec() -> ToolSpec {
    schema(
        "kanban_attachments",
        "List a task's attached files, with the absolute on-disk path you can read. Rows carry id, filename, content_type, size and uploader.",
        props(vec![("task_id", prop("string", DESC_TASK_ID_DEFAULT))]),
        &[],
    )
}

pub fn kanban_create_spec() -> ToolSpec {
    schema(
        "kanban_create",
        "Create a kanban task, optionally a child of the current one (via ``parents``). Used by orchestrator workers to fan out — decompose work into child tasks with specific assignees, link them into a pipeline, then complete your own task. The dispatcher picks up the new tasks on its next tick and spawns the assigned profiles.",
        props(vec![
            ("title", prop("string", "Short task title (required).")),
            (
                "assignee",
                prop(
                    "string",
                    "Profile name that should execute this task (e.g. 'researcher-a', 'reviewer', 'writer'). Required — tasks without an assignee are never dispatched.",
                ),
            ),
            (
                "body",
                prop(
                    "string",
                    "Opening post: full spec, acceptance criteria, links. The assigned worker reads this as part of its context.",
                ),
            ),
            (
                "parents",
                json!({"type": "array", "items": {"type": "string"}, "description": "Parent task ids. The new task stays in 'todo' until every parent reaches 'done'; then it auto-promotes to 'ready'. Typical fan-in: list all the researcher task ids when creating a synthesizer task."}),
            ),
            (
                "tenant",
                prop(
                    "string",
                    "Optional namespace for multi-project isolation. Defaults to HERMES_TENANT env if set.",
                ),
            ),
            (
                "priority",
                prop(
                    "integer",
                    "Dispatcher tiebreaker. Higher = picked sooner when multiple ready tasks share an assignee.",
                ),
            ),
            (
                "workspace_kind",
                json!({"type": "string", "enum": ["scratch", "dir", "worktree"], "description": "Workspace flavor: 'scratch' (fresh tmp dir, default), 'dir' (shared directory, requires absolute workspace_path), 'worktree' (git worktree)."}),
            ),
            (
                "workspace_path",
                prop(
                    "string",
                    "Absolute path for 'dir' or 'worktree' workspace. Relative paths are rejected at dispatch.",
                ),
            ),
            (
                "project",
                prop(
                    "string",
                    "Optional project id or slug to link the task to. When set, the task becomes a git worktree under the project's primary repo with a deterministic branch (project slug + task id), instead of a random branch.",
                ),
            ),
            (
                "triage",
                prop(
                    "boolean",
                    "If true, task lands in 'triage' instead of 'todo' — a specifier profile is expected to flesh out the body before work starts.",
                ),
            ),
            (
                "idempotency_key",
                prop(
                    "string",
                    "If a non-archived task with this key already exists, return that task's id instead of creating a duplicate. Useful for retry-safe automation.",
                ),
            ),
            (
                "max_runtime_seconds",
                prop(
                    "integer",
                    "Per-task runtime cap. When exceeded, the dispatcher SIGTERMs the worker and re-queues the task with outcome='timed_out'.",
                ),
            ),
            (
                "initial_status",
                json!({"type": "string", "enum": ["running", "blocked"], "description": "Initial card status. Use 'blocked' for tasks that require immediate human ops (R3 gate) to skip the brief running-to-blocked transition. 'running' preserves the usual dispatch path.", "default": "running"}),
            ),
            (
                "skills",
                json!({"type": "array", "items": {"type": "string"}, "description": "Skill names to force-load into the dispatched worker. The kanban lifecycle is already injected automatically; use this to pin a task to a specialist context — e.g. ['translation'] for a translation task, ['github-code-review'] for a reviewer task. The names must match skills installed on the assignee's profile."}),
            ),
            (
                "goal_mode",
                json!({"type": "boolean", "description": "Run the dispatched worker in a goal loop. When true, after each turn an auxiliary judge checks the worker's response against this card's title/body; if the work isn't done and budget remains, the worker keeps going in the same session until the judge agrees it's complete (or the goal-turn budget is exhausted, which blocks the task for human review). Use this for open-ended cards where one shot rarely finishes the work. When false, the worker is a classic single-shot worker.", "default": false}),
            ),
            (
                "completion_contract",
                json!({"type": "string", "description": "Declare at creation: local-only, OWNER/REPO for PR publication, or an exact GitHub PR URL. PR tasks cannot complete until repository-required exact-head CI passes. On publication pass metadata.published_pr.", "default": "local-only"}),
            ),
            (
                "goal_max_turns",
                prop(
                    "integer",
                    "Turn budget for goal_mode workers. Caps how many continuation turns the worker may take before the task is blocked for review. Ignored unless goal_mode is true. Defaults to the goal-engine default (20).",
                ),
            ),
            (
                "model",
                prop(
                    "string",
                    "Pin the dispatched worker to this model instead of the assignee profile's configured model. Use the exact model name the target provider expects. Omit to use the profile default.",
                ),
            ),
            (
                "provider",
                prop(
                    "string",
                    "Provider the 'model' belongs to (e.g. 'openrouter', 'anthropic', 'nous'). Set this whenever the model is not from the assignee profile's configured provider — a model name alone is resolved against the profile's provider and will fail if it belongs to a different one. Requires 'model'.",
                ),
            ),
            (
                "dry_run",
                json!({"type": "boolean", "description": "Optional dry-run (Rust extension beyond upstream tools): run full create validation (including project resolution and parent checks) and report the would-be status without creating the task. Default false.", "default": false}),
            ),
        ]),
        &["title", "assignee"],
    )
}

pub fn kanban_unblock_spec() -> ToolSpec {
    schema(
        "kanban_unblock",
        "Unblock a Kanban task. It moves to ready when all parents are done, or todo while any parent remains open. Orchestrator-only — only profiles with the kanban toolset can unblock routed work; dispatcher-spawned task workers never see this tool.",
        props(vec![(
            "task_id",
            prop(
                "string",
                "Blocked task id to move to ready or parent-gated todo.",
            ),
        )]),
        &["task_id"],
    )
}

pub fn kanban_link_spec() -> ToolSpec {
    schema(
        "kanban_link",
        "Add a parent→child dependency edge after both tasks already exist. The child won't promote to 'ready' until all parents are 'done'. Cycles and self-links are rejected. A running child is rejected unless the active owning worker is linking its own card for a dependency handoff.",
        props(vec![
            (
                "parent_id",
                json!({"type": "string", "description": "Parent task id."}),
            ),
            (
                "child_id",
                json!({"type": "string", "description": "Child task id."}),
            ),
        ]),
        &["parent_id", "child_id"],
    )
}

// --- Payload handlers (upstream `_handle_*`) ---

fn show_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    if let Err(m) = check_unknown(
        "kanban_show",
        args,
        &["task_id", "board"],
        &["board", "task_id"],
    ) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match arg_string(args, "task_id").map(|s| s.trim().to_string()) {
        Some(tid) => tid,
        None => match resolve_task_id(ctx, args) {
            Ok(tid) => tid,
            Err(_) => {
                return json!({
                    "current_task": null,
                    "hint": "No dispatcher-assigned task in this session, so there is no \
                             task to show by default. Call kanban_list to see task ids on \
                             the board, then kanban_show(task_id=<id>) for full state.",
                });
            }
        },
    };
    let task = match existing_task(ctx, &tid) {
        Ok(t) => t,
        Err(v) => return v,
    };
    let parents = match ctx.db.parent_ids(&tid) {
        Ok(p) => p,
        Err(e) => return kernel_err("kanban_show", &e),
    };
    let unsatisfied = match ctx.db.unsatisfied_parents(&tid) {
        Ok(u) => u
            .iter()
            .map(|(id, status)| json!({"id": id, "status": status}))
            .collect::<Vec<_>>(),
        Err(e) => return kernel_err("kanban_show", &e),
    };
    let children = match ctx.db.child_ids(&tid) {
        Ok(c) => c,
        Err(e) => return kernel_err("kanban_show", &e),
    };
    let comments = match ctx.db.list_comments(&tid) {
        Ok(cs) => cs
            .iter()
            .map(|c| json!({"author": c.author, "body": c.body, "created_at": c.created_at}))
            .collect::<Vec<_>>(),
        Err(e) => return kernel_err("kanban_show", &e),
    };
    let events = match ctx.db.list_events(&tid) {
        Ok(es) => {
            let tail = if es.len() > 50 {
                &es[es.len() - 50..]
            } else {
                &es[..]
            };
            tail.iter()
                .map(|e| {
                    json!({
                        "kind": e.kind,
                        "payload": parse_payload(&e.payload),
                        "created_at": e.created_at,
                        "run_id": e.run_id,
                    })
                })
                .collect::<Vec<_>>()
        }
        Err(e) => return kernel_err("kanban_show", &e),
    };
    let runs = match ctx.db.list_runs(&tid) {
        Ok(rs) => rs
            .iter()
            .map(|r| {
                json!({
                    "id": r.id,
                    "profile": r.profile,
                    "status": r.status,
                    "outcome": r.outcome,
                    "summary": r.summary,
                    "error": r.error,
                    "metadata": parse_payload(&r.metadata),
                    "started_at": r.started_at,
                    "ended_at": r.ended_at,
                })
            })
            .collect::<Vec<_>>(),
        Err(e) => return kernel_err("kanban_show", &e),
    };
    let worker_context = match ctx.db.build_worker_context(&tid, ctx.now()) {
        Ok(s) => s,
        Err(e) => return kernel_err("kanban_show", &e),
    };
    json!({
        "task": task_fields(&task),
        "parents": parents,
        "unsatisfied_parents": unsatisfied,
        "children": children,
        "comments": comments,
        "events": events,
        "runs": runs,
        "worker_context": worker_context,
    })
}

fn list_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = [
        "assignee",
        "status",
        "tenant",
        "include_archived",
        "limit",
        "board",
    ];
    if let Err(m) = check_unknown("kanban_list", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let include_archived = match parse_bool_arg(args, "include_archived") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    let limit: i64 = match args.get("limit") {
        None | Some(Value::Null) => KANBAN_LIST_DEFAULT_LIMIT,
        Some(v) => match opt_int(Some(v), None) {
            // `opt_int` cannot distinguish unparseable strings; re-check.
            Some(n) if matches!(v, Value::Number(_)) => n,
            Some(n) if matches!(v, Value::String(s) if s.trim().parse::<i64>().is_ok() || s.trim().parse::<f64>().is_ok()) => {
                n
            }
            _ => return err("limit must be an integer"),
        },
    };
    if limit < 1 {
        return err("limit must be >= 1");
    }
    if limit > KANBAN_LIST_MAX_LIMIT {
        return err(format!("limit must be <= {KANBAN_LIST_MAX_LIMIT}"));
    }
    let status_filter: Option<String> = match args.get("status") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(other.to_string()),
    };
    if let Some(s) = status_filter.as_deref()
        && TaskStatus::from_db_str(s).is_none()
    {
        return err(format!(
            "kanban_list: status must be one of {:?}",
            VALID_STATUSES_SORTED
        ));
    }
    let assignee = arg_string(args, "assignee");
    let tenant = arg_string(args, "tenant");
    let promoted = match ctx
        .db
        .recompute_ready(hermes_kanban::DEFAULT_FAILURE_LIMIT, ctx.now())
    {
        Ok(n) => n,
        Err(e) => return kernel_err("kanban_list", &e),
    };
    let rows = match ctx.db.list_tasks(None, None) {
        Ok(r) => r,
        Err(e) => return kernel_err("kanban_list", &e),
    };
    let filtered: Vec<Task> = rows
        .into_iter()
        .filter(|t| {
            if let Some(s) = status_filter.as_deref()
                && t.status.as_str() != s
            {
                return false;
            }
            if let Some(a) = assignee.as_deref()
                && t.assignee.as_deref() != Some(a)
            {
                return false;
            }
            if let Some(tn) = tenant.as_deref()
                && t.tenant.as_deref() != Some(tn)
            {
                return false;
            }
            // Upstream: archived excluded unless requested or the
            // status filter itself names archived.
            if !include_archived
                && status_filter.as_deref() != Some("archived")
                && t.status == TaskStatus::Archived
            {
                return false;
            }
            true
        })
        .collect();
    let truncated = filtered.len() as i64 > limit;
    let page: Vec<Value> = filtered
        .iter()
        .take(limit as usize)
        .map(|t| task_summary_fields(ctx, t))
        .collect();
    let next_limit = if truncated && limit < KANBAN_LIST_MAX_LIMIT {
        Some((limit * 2).min(KANBAN_LIST_MAX_LIMIT))
    } else {
        None
    };
    json!({
        "tasks": page,
        "count": page.len(),
        "limit": limit,
        "truncated": truncated,
        "next_limit": next_limit,
        "promoted": promoted,
    })
}

/// One staged handoff blob: copied into the task's attachment
/// store but NOT yet registered in the database. The row (+ its
/// `attached` event) is committed by the kernel in the same
/// transaction as the lifecycle transition, so a refused handoff
/// leaves zero rows and zero files (callers remove `dest` via
/// [`cleanup_staged`] on any failure path).
struct StagedArtifact {
    dest: PathBuf,
    filename: String,
    stored_path: String,
    size: i64,
}

fn cleanup_file(path: &Path, message: String) -> String {
    match std::fs::remove_file(path) {
        Ok(()) => message,
        Err(e) if e.kind() == io::ErrorKind::NotFound => message,
        Err(e) => format!("{message}; could not clean up {path:?} ({e})"),
    }
}

fn cleanup_staged(staged: &[StagedArtifact], message: String) -> String {
    staged.iter().fold(message, |message, artifact| {
        cleanup_file(&artifact.dest, message)
    })
}

const ATTACHMENT_NAME_ATTEMPTS: u32 = 1000;
/// Leave room for the longest collision suffix (" (999)") in a 255-byte filename.
const MAX_ATTACHMENT_NAME_BYTES: usize = 249;
const MAX_PRESERVED_ATTACHMENT_EXTENSION_BYTES: usize = 16;

/// Collision-free destination name for attempt `n`:
/// `foo.pdf` -> `foo.pdf` (0), `foo (1).pdf` (1), ...
fn collision_name(safe_name: &str, n: u32) -> String {
    if n == 0 {
        return safe_name.to_string();
    }
    let (stem, dot_ext) = match safe_name.find('.') {
        Some(idx) => (&safe_name[..idx], &safe_name[idx..]),
        None => (safe_name, ""),
    };
    format!("{stem} ({n}){dot_ext}")
}

/// Verified staging dir (`.staging` child of the canonical task
/// attachment dir): created when absent, refused when symlinked or
/// resolving anywhere else. Handoff blobs are written here first
/// under exclusive create, then published into the task dir.
fn verified_staging_dir(canon_dir: &Path) -> Result<PathBuf, String> {
    let staging = canon_dir.join(".staging");
    let refuse_symlink = || {
        format!(
            "staging dir {staging:?} is a symlink; refusing to follow it \
             outside the attachment store"
        )
    };
    if let Ok(meta) = std::fs::symlink_metadata(&staging)
        && meta.file_type().is_symlink()
    {
        return Err(refuse_symlink());
    }
    std::fs::create_dir_all(&staging)
        .map_err(|e| format!("cannot create staging store {staging:?} ({e})"))?;
    if let Ok(meta) = std::fs::symlink_metadata(&staging)
        && meta.file_type().is_symlink()
    {
        return Err(refuse_symlink());
    }
    let canon = staging
        .canonicalize()
        .map_err(|e| format!("staging store {staging:?} is unavailable ({e})"))?;
    if canon.parent() != Some(canon_dir) || canon != canon_dir.join(".staging") {
        return Err(format!(
            "staging dir {staging:?} resolves outside the attachment store"
        ));
    }
    Ok(canon)
}

/// Check that the path is a regular file directly inside the verified directory.
fn validate_regular_in_dir(path: &Path, canon_dir: &Path) -> io::Result<()> {
    if !std::fs::symlink_metadata(path)?.is_file()
        || path.canonicalize()?.parent() != Some(canon_dir)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "artifact escaped the task artifact store",
        ));
    }
    Ok(())
}

/// Publish an already-synced file under the first free name. tempfile
/// uses a no-replace rename where supported and can otherwise use an
/// exclusive hard link. Both make only the complete blob visible and
/// preserve any entry occupying the destination.
fn publish_staged_file(
    mut staged: tempfile::TempPath,
    canon_dir: &Path,
    safe_name: &str,
) -> Result<PathBuf, String> {
    let staging_path = staged.to_path_buf();
    for n in 0..ATTACHMENT_NAME_ATTEMPTS {
        let candidate = canon_dir.join(collision_name(safe_name, n));
        let failure = match staged.persist_noclobber(&candidate) {
            Ok(()) => {
                if let Err(e) = validate_regular_in_dir(&candidate, canon_dir) {
                    let message =
                        cleanup_file(&candidate, format!("artifact could not be published ({e})"));
                    return Err(cleanup_file(&staging_path, message));
                }
                if let Err(e) = remove_staging_link(&staging_path) {
                    return Err(cleanup_file(
                        &candidate,
                        format!("could not clean up {staging_path:?} ({e})"),
                    ));
                }
                return Ok(candidate);
            }
            Err(failure) => failure,
        };
        staged = failure.path;
        if failure.error.kind() != io::ErrorKind::AlreadyExists {
            let message = format!("artifact could not be published ({})", failure.error);
            return Err(close_staged(staged, message));
        }
    }
    Err(close_staged(
        staged,
        "artifact could not be published: destination names exhausted".into(),
    ))
}

fn close_staged(path: tempfile::TempPath, message: String) -> String {
    match path.close() {
        Ok(()) => message,
        Err(e) if e.kind() == io::ErrorKind::NotFound => message,
        Err(e) => format!("{message}; could not clean up staged artifact ({e})"),
    }
}

/// A hard-link based publish can succeed while leaving its staging name behind.
fn remove_staging_link(path: &Path) -> io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

/// Copy the validated size and probe for growth without writing the
/// extra byte into the store. This also refuses a truncated source.
fn copy_attachment_bytes(
    mut source: impl io::Read,
    dest: &mut impl io::Write,
    expected_size: u64,
) -> io::Result<()> {
    let copied = io::copy(&mut io::Read::take(&mut source, expected_size), dest)?;
    if copied != expected_size || io::copy(&mut source.take(1), &mut io::sink())? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "artifact size changed while being copied",
        ));
    }
    Ok(())
}

fn stage_and_publish_attachment(
    canon_dir: &Path,
    staging_dir: &Path,
    safe_name: &str,
    source: impl io::Read,
    size: u64,
) -> Result<PathBuf, String> {
    let mut staged = tempfile::Builder::new()
        .prefix("blob-")
        .tempfile_in(staging_dir)
        .map_err(|e| format!("artifact could not be staged ({e})"))?;
    let written = copy_attachment_bytes(source, staged.as_file_mut(), size)
        .and_then(|()| staged.as_file().sync_all())
        .and_then(|()| validate_regular_in_dir(staged.path(), staging_dir));
    let staged = staged.into_temp_path();
    match written {
        Ok(()) => publish_staged_file(staged, canon_dir, safe_name),
        Err(e) => Err(close_staged(
            staged,
            format!("artifact could not be staged ({e})"),
        )),
    }
}

/// The profile board's verified per-task attachment dir
/// (`<profile_home>/kanban/attachments/<task_id>`); see
/// [`verified_task_attachment_dir_in`].
fn verified_task_attachment_dir(ctx: &KanbanCtx, tid: &str) -> Result<(PathBuf, PathBuf), String> {
    verified_task_attachment_dir_in(&ctx.attachments_root(), tid)
}

/// Refuse a task id that is not exactly one plain path segment, so
/// `root.join(tid)` can only name a direct child of the store.
fn validate_attachment_task_segment(tid: &str) -> Result<(), String> {
    let mut parts = Path::new(tid).components();
    let single_plain = matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(part)), None) if part == std::ffi::OsStr::new(tid)
    );
    if !single_plain || tid.contains(['/', '\\', '\0']) {
        return Err(format!("invalid task id {tid:?} for the attachment store"));
    }
    Ok(())
}

/// Verified per-task attachment dir under an attachments `root`
/// (board-root form): returns `(dest_dir, canon_dir)`. The task id
/// must be one plain segment and the root itself must not be a
/// symlink; the root is then canonicalized (it is the trusted
/// anchor), and the per-task dir must resolve to exactly the root's
/// `<task_id>` child — a symlinked per-task dir (to anywhere else) is
/// refused instead of trusting its canonical target as the new root.
fn verified_task_attachment_dir_in(root: &Path, tid: &str) -> Result<(PathBuf, PathBuf), String> {
    validate_attachment_task_segment(tid)?;
    let refuse_root_symlink =
        || format!("attachment store {root:?} is a symlink; refusing to follow it");
    if let Ok(meta) = std::fs::symlink_metadata(root)
        && meta.file_type().is_symlink()
    {
        return Err(refuse_root_symlink());
    }
    std::fs::create_dir_all(root)
        .map_err(|e| format!("cannot create attachment store {root:?} ({e})"))?;
    if let Ok(meta) = std::fs::symlink_metadata(root)
        && meta.file_type().is_symlink()
    {
        return Err(refuse_root_symlink());
    }
    let canon_root = root
        .canonicalize()
        .map_err(|e| format!("attachment store {root:?} is unavailable ({e})"))?;
    let dest_dir = root.join(tid);
    let refuse_symlink = |dest_dir: &Path| {
        format!(
            "task attachment dir {dest_dir:?} is a symlink; refusing to follow it \
             outside the attachment store"
        )
    };
    if let Ok(meta) = std::fs::symlink_metadata(&dest_dir)
        && meta.file_type().is_symlink()
    {
        return Err(refuse_symlink(&dest_dir));
    }
    std::fs::create_dir_all(&dest_dir)
        .map_err(|e| format!("cannot create artifact store {dest_dir:?} ({e})"))?;
    if let Ok(meta) = std::fs::symlink_metadata(&dest_dir)
        && meta.file_type().is_symlink()
    {
        return Err(refuse_symlink(&dest_dir));
    }
    let canon_dir = dest_dir
        .canonicalize()
        .map_err(|e| format!("artifact store {dest_dir:?} is unavailable ({e})"))?;
    if canon_dir.parent() != Some(canon_root.as_path()) || canon_dir != canon_root.join(tid) {
        return Err(format!(
            "task attachment dir {dest_dir:?} resolves outside the attachment store"
        ));
    }
    Ok((dest_dir, canon_dir))
}

/// Validate handoff sources, then publish scratch artifacts into the
/// durable task store. The caller registers the new files with the
/// transition and rolls them back if it is refused. Dry-runs only read.
fn stage_handoff_artifacts(
    ctx: &KanbanCtx,
    tool: &str,
    tid: &str,
    artifacts: &[String],
    persist: bool,
) -> Result<(Vec<String>, Vec<StagedArtifact>), String> {
    if tid.is_empty() || tid.contains('/') || tid.contains('\\') || tid == "." || tid == ".." {
        return Err(format!(
            "{tool} could not preserve the declared artifacts: invalid task id \
             {tid:?} for the artifact store. Your task is still in-flight; fix \
             the task id and retry {tool} with the same handoff."
        ));
    }
    let refuse = |detail: String| {
        format!(
            "{tool} could not preserve the declared artifacts: {detail}. \
             Your task is still in-flight and its scratch workspace was kept. \
             Fix the artifact path or storage error, then retry {tool} with \
             the same handoff."
        )
    };
    let store = if persist {
        let (_, canon_dir) = verified_task_attachment_dir(ctx, tid).map_err(refuse)?;
        let staging_dir = verified_staging_dir(&canon_dir).map_err(refuse)?;
        let committed: HashSet<PathBuf> = ctx
            .db
            .list_attachments(tid)
            .map_err(|e| refuse(format!("cannot read committed attachments ({e})")))?
            .into_iter()
            .map(|attachment| PathBuf::from(attachment.stored_path))
            .collect();
        Some((canon_dir, staging_dir, committed))
    } else {
        None
    };
    let mut created: Vec<StagedArtifact> = Vec::new();
    let run = |created: &mut Vec<StagedArtifact>| -> Result<Vec<String>, String> {
        let mut durable: Vec<String> = Vec::new();
        for path in artifacts {
            let src = Path::new(path);
            let canon_src = src
                .canonicalize()
                .map_err(|_| refuse(format!("artifact {path} does not exist")))?;
            let meta = std::fs::metadata(&canon_src)
                .map_err(|e| refuse(format!("artifact {path} cannot be read ({e})")))?;
            if !meta.is_file() {
                return Err(refuse(format!("artifact {path} is not a file")));
            }
            if meta.len() > KANBAN_ATTACHMENT_MAX_BYTES as u64 {
                return Err(refuse(format!(
                    "artifact {path} exceeds {} MB limit",
                    KANBAN_ATTACHMENT_MAX_BYTES / (1024 * 1024)
                )));
            }
            let Some((canon_dir, staging_dir, committed)) = &store else {
                durable.push(canon_src.to_string_lossy().into_owned());
                continue;
            };
            // Another handoff can publish a file before its transaction
            // commits, then unlink it if the transition is refused.
            if canon_src.starts_with(canon_dir)
                && !canon_src.starts_with(staging_dir)
                && committed.contains(&canon_src)
            {
                durable.push(canon_src.to_string_lossy().into_owned());
                continue;
            }
            let leaf = canon_src
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("artifact");
            let safe_name = safe_attachment_name(leaf).map_err(refuse)?;
            let source = std::fs::File::open(&canon_src)
                .map_err(|e| refuse(format!("artifact {path} could not be read ({e})")))?;
            let dest = stage_and_publish_attachment(
                canon_dir,
                staging_dir,
                &safe_name,
                source,
                meta.len(),
            )
            .map_err(|detail| refuse(format!("{path}: {detail}")))?;
            let stored_path = dest.to_string_lossy().into_owned();
            let stored_name = dest
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&safe_name)
                .to_owned();
            created.push(StagedArtifact {
                dest,
                filename: stored_name,
                stored_path: stored_path.clone(),
                size: meta.len() as i64,
            });
            durable.push(stored_path);
        }
        Ok(durable)
    };
    match run(&mut created) {
        Ok(durable) => Ok((durable, std::mem::take(&mut created))),
        Err(m) => Err(cleanup_staged(&created, m)),
    }
}

/// Shared artifacts pre-check for complete/review handoffs: merged
/// metadata plus staged copies of every declared artifact path.
/// Staging writes files only — no attachment rows exist until the
/// kernel commits them with the transition, and callers remove the
/// staged files on every failure path after this returns.
fn handoff_metadata(
    ctx: &KanbanCtx,
    tool: &str,
    tid: &str,
    args: &Map<String, Value>,
    persist: bool,
) -> Result<(Option<Value>, Vec<StagedArtifact>), Value> {
    let mut metadata = match args.get("metadata") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.clone()),
    };
    if let Some(Value::Object(_)) = metadata {
        metadata = Some(redact_metadata(metadata.as_ref().unwrap()));
    }
    if let Err(m) = require_dict_metadata(metadata.as_ref()) {
        return Err(err(m));
    }
    let artifacts =
        coerce_str_list(args.get("artifacts"), "artifacts", "file paths", true).map_err(err)?;
    let mut staged: Vec<StagedArtifact> = Vec::new();
    if let Some(artifacts) = artifacts.filter(|a| !a.is_empty()) {
        let (durable, staged_now) =
            stage_handoff_artifacts(ctx, tool, tid, &artifacts, persist).map_err(err)?;
        staged = staged_now;
        metadata =
            Some(merge_artifacts(metadata, &durable).map_err(|m| err(cleanup_staged(&staged, m)))?);
    }
    Ok((metadata, staged))
}

fn complete_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = [
        "task_id",
        "summary",
        "metadata",
        "result",
        "created_cards",
        "artifacts",
        "board",
        "dry_run",
        "force",
    ];
    if let Err(m) = check_unknown("kanban_complete", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let expected_run_id = match worker_guard(ctx, "kanban_complete", &tid) {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    // `force` is the explicit operator override of the live-claim
    // fence; a granted worker proves ownership with its run id and
    // must never force past another run's claim.
    let force = match parse_bool_arg(args, "force") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    if force && ctx.worker_identity().is_some() {
        return err(
            "kanban_complete: force is an operator override for sessions without a \
             worker grant; this worker proves ownership with its run id. \
             Nothing changed.",
        );
    }
    let dry_run = match parse_bool_arg(args, "dry_run") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    let summary = redact_opt(match args.get("summary") {
        Some(v) => truthy_text(v),
        None => None,
    });
    let result = redact_opt(match args.get("result") {
        Some(v) => truthy_text(v),
        None => None,
    });
    if summary.is_none() && result.is_none() {
        return err("provide at least one of: summary (preferred), result");
    }
    let created_cards =
        match coerce_str_list(args.get("created_cards"), "created_cards", "task ids", true) {
            Ok(v) => v.unwrap_or_default(),
            Err(m) => return err(m),
        };
    if !created_cards.is_empty() {
        let mut phantom: Vec<String> = Vec::new();
        for cid in &created_cards {
            match ctx.db.get_task(cid) {
                Ok(Some(t)) => {
                    if let Some(created_by) = t.created_by.as_deref()
                        && created_by != ctx.identity
                    {
                        phantom.push(cid.clone());
                    }
                }
                Ok(None) => phantom.push(cid.clone()),
                Err(e) => return kernel_err("kanban_complete", &e),
            }
        }
        if !phantom.is_empty() {
            return err(format!(
                "kanban_complete blocked: the following created_cards do not exist \
                 or were not created by this worker: {}. Your task is still \
                 in-flight (no state change). Retry kanban_complete with the same \
                 summary/metadata and either drop these ids from created_cards, or \
                 pass created_cards=[] to skip the card-claim check entirely.",
                phantom.join(", ")
            ));
        }
    }
    let (metadata, staged) = match handoff_metadata(ctx, "kanban_complete", &tid, args, !dry_run) {
        Ok(pair) => pair,
        Err(v) => return v,
    };
    let opts = CompleteOpts {
        result,
        summary,
        expected_run_id,
        force,
        observed_pr_head_sha: None,
    };
    if dry_run {
        return match ctx.db.dry_run_complete_task(&tid, &opts, ctx.now()) {
            Ok(report) => json!({
                "ok": true,
                "dry_run": true,
                "task_id": tid,
                "would_complete": report.would_complete,
                "reason": report.reason,
                "status": report.status.map(|s| s.as_str()),
            }),
            Err(e) => kernel_err("kanban_complete", &e),
        };
    }
    let store_atts: Vec<hermes_kanban::StoreAttachment<'_>> = staged
        .iter()
        .map(|s| hermes_kanban::StoreAttachment {
            filename: &s.filename,
            stored_path: &s.stored_path,
            content_type: None,
            size: s.size,
            uploaded_by: Some("agent"),
        })
        .collect();
    match ctx.db.complete_task_with_metadata_and_attachments(
        &tid,
        &opts,
        metadata,
        &store_atts,
        ctx.now(),
    ) {
        Err(hermes_kanban::KanbanError::LiveClaim { .. }) => err(cleanup_staged(
            &staged,
            format!(
                "kanban_complete refused: task {tid} is running under a live claim; \
                 the owning worker completes with its run id. Nothing changed. \
                 Wait for the worker to finish, or an operator (no worker grant) \
                 can retry with force=true."
            ),
        )),
        Err(hermes_kanban::KanbanError::EmptyCompletion { .. }) => err(cleanup_staged(
            &staged,
            format!(
                "kanban_complete blocked: task {tid} has no completion evidence \
                 (result/summary empty). Your task is still in-flight (no state \
                 change). Retry kanban_complete with a non-empty summary or result \
                 describing what was done."
            ),
        )),
        Err(e) => err(cleanup_staged(&staged, format!("kanban_complete: {e}"))),
        Ok(false) => {
            let blockers = ctx.db.unsatisfied_parents(&tid).unwrap_or_default();
            if !blockers.is_empty() {
                let detail = blockers
                    .iter()
                    .map(|(pid, status)| format!("{pid} ({status})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return err(cleanup_staged(
                    &staged,
                    format!(
                        "could not complete {tid}: unsatisfied parent dependencies: \
                     {detail}; complete the parents first (done or archived)"
                    ),
                ));
            }
            let fallback =
                format!("could not complete {tid} (unknown id, stale run, or already terminal)");
            let message = ctx
                .db
                .get_task(&tid)
                .ok()
                .flatten()
                .and_then(|t| t.last_failure_error)
                .unwrap_or(fallback);
            err(cleanup_staged(&staged, message))
        }
        Ok(true) => {
            let run_id = ctx
                .db
                .latest_run(&tid)
                .ok()
                .flatten()
                .map(|r| json!(r.id))
                .unwrap_or(Value::Null);
            let attachments = ctx
                .db
                .list_attachments(&tid)
                .map(|atts| atts.iter().map(attachment_fields).collect::<Vec<_>>())
                .unwrap_or_default();
            json!({"ok": true, "task_id": tid, "run_id": run_id, "attachments": attachments})
        }
    }
}

fn block_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "reason", "kind", "board", "dry_run", "force"];
    if let Err(m) = check_unknown("kanban_block", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let expected_run_id = match worker_guard(ctx, "kanban_block", &tid) {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    // `force` is the explicit operator override of the live-claim
    // fence (audited in the kernel); a granted worker proves
    // ownership with its run id and must never force past another
    // run's claim.
    let force = match parse_bool_arg(args, "force") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    if force && ctx.worker_identity().is_some() {
        return err(
            "kanban_block: force is an operator override for sessions without a \
             worker grant; this worker proves ownership with its run id. \
             Nothing changed.",
        );
    }
    let reason = match require_text(
        args,
        "reason",
        "reason is required — explain what input you need",
    ) {
        Ok(r) => redact(&r),
        Err(m) => return err(m),
    };
    let kind: Option<BlockKind> = match args.get("kind") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if VALID_BLOCK_KINDS.contains(&s.as_str()) => {
            BlockKind::from_db_str(s)
        }
        Some(_) => {
            return err(format!(
                "kind must be one of {:?} (or omit it)",
                ["capability", "dependency", "needs_input", "transient"]
            ));
        }
    };
    let task = match ctx.db.get_task(&tid) {
        Ok(t) => t,
        Err(e) => return kernel_err("kanban_block", &e),
    };
    if let Some(task) = task.as_ref()
        && task.goal_mode
        && !kind.is_some_and(|k| GOAL_MODE_BLOCK_ALLOWED_KINDS.contains(&k.as_str()))
    {
        let got = match kind {
            Some(k) => format!("'{}'", k.as_str()),
            None => "None".to_string(),
        };
        return err(format!(
            "goal_mode tasks can only block with kind in \
             ['dependency', 'needs_input'] (got {got}). If the task is \
             actually finished or cannot proceed for another reason, call \
             kanban_complete instead — the completion judge will evaluate it."
        ));
    }
    let dry_run = match parse_bool_arg(args, "dry_run") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    if dry_run {
        return match ctx
            .db
            .dry_run_block_task(&tid, kind, expected_run_id, force, ctx.now())
        {
            Ok(report) => json!({
                "ok": true,
                "dry_run": true,
                "task_id": tid,
                "would_block": report.would_block,
                "reason": report.reason,
                "landed_status": report.landed_status.map(|s| s.as_str()),
                "requested_kind": report.requested_kind.map(|k| k.as_str()),
                "effective_kind": report.effective_kind.map(|k| k.as_str()),
            }),
            Err(e) => kernel_err("kanban_block", &e),
        };
    }
    let force_actor = if force {
        Some(ctx.identity.as_str())
    } else {
        None
    };
    match ctx.db.block_task_with_force(
        &tid,
        kind,
        Some(&reason),
        expected_run_id,
        force_actor,
        ctx.now(),
    ) {
        Err(hermes_kanban::KanbanError::LiveClaim { .. }) => err(format!(
            "kanban_block refused: task {tid} is running under a live claim owned \
             by another run. Nothing changed. Wait for the worker to finish, or \
             an operator can retry with force=true."
        )),
        Err(e) => kernel_err("kanban_block", &e),
        Ok(false) => err(format!(
            "could not block {tid} (unknown id or not in running/ready)"
        )),
        Ok(true) => {
            let landed_kind = ctx
                .db
                .get_task(&tid)
                .ok()
                .flatten()
                .and_then(|t| t.block_kind.map(|k| k.as_str().to_string()));
            let mut extra = json!({"block_kind": landed_kind});
            if kind == Some(BlockKind::Dependency) && landed_kind.as_deref() != Some("dependency") {
                extra["requested_kind"] = json!("dependency");
                extra["note"] = json!(
                    "kind='dependency' only waits on an incomplete parent; no parent \
                     is open, so this was recorded as needs_input (sticky until a \
                     human unblocks) instead of parking in todo where the \
                     dispatcher would respawn it."
                );
            }
            ok_landed(ctx, &tid, "blocked", extra)
        }
    }
}

/// Days-from-civil (Hinnant), for ISO8601 parsing.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parse an ISO8601 instant to epoch seconds (upstream
/// `parse_until_iso` grammar). Naive stamps read as UTC in this
/// build (see module docs). `None` on any parse failure.
fn parse_until_iso(text: &str) -> Option<i64> {
    let s = text.trim();
    let b = s.as_bytes();
    let digit = |i: usize| -> Option<i64> {
        let c = *b.get(i)?;
        if c.is_ascii_digit() {
            Some(i64::from(c - b'0'))
        } else {
            None
        }
    };
    let num = |start: usize, len: usize| -> Option<i64> {
        let mut v: i64 = 0;
        for i in start..start + len {
            v = v * 10 + digit(i)?;
        }
        Some(v)
    };
    if b.len() < 10 {
        return None;
    }
    let year = num(0, 4)?;
    if b[4] != b'-' {
        return None;
    }
    let month = num(5, 2)?;
    if b[7] != b'-' {
        return None;
    }
    let day = num(8, 2)?;
    if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
        return None;
    }
    let mut i = 10;
    let (mut hh, mut mm, mut ss) = (0i64, 0i64, 0i64);
    let mut offset_secs: i64 = 0;
    if i < b.len() {
        if b[i] != b'T' && b[i] != b't' && b[i] != b' ' {
            return None;
        }
        i += 1;
        hh = num(i, 2)?;
        if b.get(i + 2) != Some(&b':') {
            return None;
        }
        mm = num(i + 3, 2)?;
        i += 5;
        if hh > 23 || mm > 59 {
            return None;
        }
        if b.get(i) == Some(&b':') {
            ss = num(i + 1, 2)?;
            if ss > 60 {
                return None;
            }
            i += 3;
        }
        if matches!(b.get(i), Some(b'.') | Some(b',')) {
            i += 1;
            let start = i;
            while b.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            if i == start || i - start > 6 {
                return None;
            }
        }
        match b.get(i) {
            None => {}
            Some(b'Z') | Some(b'z') => {
                i += 1;
            }
            Some(b'+') | Some(b'-') => {
                let sign: i64 = if b[i] == b'-' { -1 } else { 1 };
                i += 1;
                let oh = num(i, 2)?;
                i += 2;
                let om = if b.get(i) == Some(&b':') {
                    let v = num(i + 1, 2)?;
                    i += 3;
                    v
                } else if b.get(i).is_some_and(u8::is_ascii_digit) {
                    let v = num(i, 2)?;
                    i += 2;
                    v
                } else {
                    0
                };
                if oh > 23 || om > 59 {
                    return None;
                }
                offset_secs = sign * (oh * 3600 + om * 60);
            }
            Some(_) => return None,
        }
    }
    if i != b.len() {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86_400 + hh * 3600 + mm * 60 + ss - offset_secs)
}

/// Scan the instant grammar at `s` (upstream `_MARKER_INSTANT_RE`):
/// returns the matched prefix length, if any.
fn scan_marker_instant(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let is_d = |i: usize| b.get(i).is_some_and(u8::is_ascii_digit);
    let digits = |start: usize, len: usize, b: &[u8]| -> bool {
        (start..start + len).all(|i| b.get(i).is_some_and(u8::is_ascii_digit))
    };
    if !(digits(0, 4, b)
        && b.get(4) == Some(&b'-')
        && digits(5, 2, b)
        && b.get(7) == Some(&b'-')
        && digits(8, 2, b))
    {
        return None;
    }
    let mut i = 10;
    if matches!(b.get(i), Some(b'T') | Some(b' ') | Some(b't')) {
        // Optional time: [T ]HH:MM[:SS][fraction][offset]
        let time_ok = digits(i + 1, 2, b) && b.get(i + 3) == Some(&b':') && digits(i + 4, 2, b);
        if time_ok {
            i += 6;
            if b.get(i) == Some(&b':') && digits(i + 1, 2, b) {
                i += 3;
            }
            if matches!(b.get(i), Some(b'.') | Some(b',')) {
                let ds = i + 1;
                let mut j = ds;
                while j < ds + 6 && is_d(j) {
                    j += 1;
                }
                if j > ds {
                    i = j;
                }
            }
            match b.get(i) {
                Some(b'Z') | Some(b'z') => i += 1,
                Some(b'+') | Some(b'-') => {
                    let j = i + 1;
                    if digits(j, 2, b) {
                        i = j + 2;
                        if b.get(i) == Some(&b':') && digits(i + 1, 2, b) {
                            i += 3;
                        } else if digits(i, 2, b) {
                            i += 2;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Some(i)
}

fn marker_token(value: &str) -> String {
    let token = value
        .trim()
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .next()
        .unwrap_or("");
    token
        .trim_matches(|c| matches!(c, '`' | '\'' | '"' | '(' | ')' | '[' | ']' | '<' | '>'))
        .to_string()
}

/// Upstream `parse_scheduled_marker`: `(raw, epoch)`; `(None, None)`
/// no marker; `(raw, None)` unreadable marker.
fn parse_scheduled_marker(text: Option<&str>) -> (Option<String>, Option<i64>) {
    let text = text.unwrap_or("");
    let Some(pos) = text.find("SCHEDULED_UNTIL") else {
        return (None, None);
    };
    let rest = &text[pos + "SCHEDULED_UNTIL".len()..];
    // Separator: \s*[=:]\s*
    let bytes = rest.as_bytes();
    let mut i = 0;
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    if !matches!(bytes.get(i), Some(b'=') | Some(b':')) {
        return (Some(marker_token(rest)), None);
    }
    i += 1;
    while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
        i += 1;
    }
    let value = rest[i..].trim_start_matches(['`', '\'', '"', '(', '[', '<', '{']);
    let Some(end) = scan_marker_instant(value) else {
        return (Some(marker_token(value)), None);
    };
    let tail = &value[end..];
    if !tail.is_empty()
        && !tail.chars().next().is_some_and(char::is_whitespace)
        && !tail.starts_with([',', ';', ')', ']', '}', '>', '.', '"', '\'', '`'])
    {
        return (Some(marker_token(value)), None);
    }
    let after = tail.trim_start();
    let unread = after.starts_with(':')
        || after.chars().next().is_some_and(|c| c.is_ascii_digit())
        || (after.starts_with(['T', 't'])
            && after[1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit()));
    if unread {
        return (Some(marker_token(value)), None);
    }
    let raw = &value[..end];
    let normalized = raw.replacen(',', ".", 1);
    let normalized = if normalized.ends_with(['Z', 'z']) {
        format!("{}+00:00", &normalized[..normalized.len() - 1])
    } else {
        normalized
    };
    (Some(raw.to_string()), parse_until_iso(&normalized))
}

/// Upstream `resolve_deadline`: explicit `until` beats the marker.
fn resolve_deadline(reason: Option<&str>, until: Option<&str>) -> Result<Option<i64>, String> {
    let until = until.unwrap_or("").trim();
    if !until.is_empty() {
        return parse_until_iso(until).map(Some).ok_or_else(|| {
            format!("unparseable until {until:?}: expected ISO8601, e.g. 2026-10-14T09:30:00+03:00")
        });
    }
    let (raw, deadline) = parse_scheduled_marker(reason);
    if let (Some(raw), None) = (raw, deadline) {
        return Err(format!(
            "unreadable SCHEDULED_UNTIL marker {raw:?}: expected \
             SCHEDULED_UNTIL=<ISO8601>, e.g. SCHEDULED_UNTIL=2026-10-14T09:30:00+03:00"
        ));
    }
    Ok(deadline)
}

fn schedule_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "reason", "until", "board"];
    if let Err(m) = check_unknown("kanban_schedule", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let expected_run_id = match worker_guard(ctx, "kanban_schedule", &tid) {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    let reason: Option<String> = match args.get("reason") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let t = s.trim();
            (!t.is_empty()).then(|| redact(t))
        }
        Some(_) => return err("reason must be a string"),
    };
    let until: Option<String> = match args.get("until") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return err("until must be a string"),
    };
    let task = match ctx.db.get_task(&tid) {
        Ok(t) => t,
        Err(e) => return kernel_err("kanban_schedule", &e),
    };
    if task.as_ref().is_some_and(|t| t.goal_mode) {
        return err(format!(
            "goal_mode tasks cannot be scheduled: use kanban_block with kind in \
             {:?} for a genuine external blocker, or kanban_complete so the \
             completion judge can evaluate it.",
            GOAL_MODE_BLOCK_ALLOWED_KINDS
        ));
    }
    let deadline = match resolve_deadline(reason.as_deref(), until.as_deref()) {
        Ok(d) => d,
        Err(m) => return err(m),
    };
    match ctx.db.schedule_task(
        &tid,
        deadline,
        reason.as_deref(),
        expected_run_id,
        ctx.now(),
    ) {
        Err(hermes_kanban::KanbanError::LiveClaim { .. }) => err(format!(
            "kanban_schedule refused: task {tid} is running under a live claim \
             owned by another run. Nothing changed. Wait for the worker to \
             finish instead of parking its task."
        )),
        Err(e) => kernel_err("kanban_schedule", &e),
        Ok(false) => err(format!(
            "could not schedule {tid} (unknown id or not in todo/ready/running/blocked)"
        )),
        Ok(true) => ok_landed(ctx, &tid, "scheduled", json!({"reason": reason})),
    }
}

fn request_review_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = [
        "task_id",
        "summary",
        "reviewer",
        "metadata",
        "artifacts",
        "board",
    ];
    if let Err(m) = check_unknown("kanban_request_review", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let expected_run_id = match worker_guard(ctx, "kanban_request_review", &tid) {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    let summary = match require_text(
        args,
        "summary",
        "summary is required — describe what was implemented and how it was \
         verified so the reviewer has context",
    ) {
        Ok(s) => redact(&s),
        Err(m) => return err(m),
    };
    let (metadata, staged) = match handoff_metadata(ctx, "kanban_request_review", &tid, args, true)
    {
        Ok(pair) => pair,
        Err(v) => return v,
    };
    let reviewer = redact_opt(arg_string(args, "reviewer"));
    // NOTE: upstream verifies the reviewer profile is installed; no
    // profile registry is reachable from this config (module docs).
    let store_atts: Vec<hermes_kanban::StoreAttachment<'_>> = staged
        .iter()
        .map(|s| hermes_kanban::StoreAttachment {
            filename: &s.filename,
            stored_path: &s.stored_path,
            content_type: None,
            size: s.size,
            uploaded_by: Some("agent"),
        })
        .collect();
    match ctx.db.request_review_with_metadata_and_attachments(
        &tid,
        &hermes_kanban::ReviewHandoff {
            summary: Some(&summary),
            reviewer: reviewer.as_deref(),
            metadata: metadata.as_ref(),
            expected_run_id,
            force: false,
        },
        &store_atts,
        ctx.now(),
    ) {
        Err(hermes_kanban::KanbanError::LiveClaim { .. }) => err(cleanup_staged(
            &staged,
            format!(
                "kanban_request_review refused: task {tid} is running under a \
                 live claim owned by another run. Nothing changed."
            ),
        )),
        Err(e) => err(cleanup_staged(
            &staged,
            format!("kanban_request_review: {e}"),
        )),
        Ok(false) => err(cleanup_staged(
            &staged,
            format!("could not request review for {tid}: unknown id or not in running/ready"),
        )),
        Ok(true) => ok_landed(ctx, &tid, "review", json!({})),
    }
}

fn request_changes_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "reason", "board"];
    if let Err(m) = check_unknown("kanban_request_changes", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let expected_run_id = match worker_guard(ctx, "kanban_request_changes", &tid) {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    let reason = match require_text(
        args,
        "reason",
        "reason is required — describe the changes needed",
    ) {
        Ok(r) => redact(&r),
        Err(m) => return err(m),
    };
    match ctx
        .db
        .request_changes(&tid, &reason, expected_run_id, ctx.now())
    {
        Err(e) => kernel_err("kanban_request_changes", &e),
        Ok(None) => err(format!(
            "could not request changes for {tid}: invalid review state"
        )),
        Ok(Some(implementer)) => ok_landed(ctx, &tid, "ready", json!({"implementer": implementer})),
    }
}

fn heartbeat_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "note", "board"];
    if let Err(m) = check_unknown("kanban_heartbeat", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    if let Err(m) = worker_scope(ctx, "kanban_heartbeat", &tid) {
        return err(m);
    }
    // A granted worker without claim-lock proof must not extend a
    // lease by status alone: a stale worker could keep a
    // replacement's claim alive (or mask its loss).
    if let Some(worker) = ctx.worker_identity()
        && worker.claim_lock.is_none()
    {
        return err(format!(
            "kanban_heartbeat refused: this worker grant carries no claim lock, \
             so it cannot prove it still owns the lease on {tid}. Nothing changed."
        ));
    }
    let note = match args.get("note") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(other) => Some(other.to_string()),
    };
    // Granted worker: claim-lock proof (upstream
    // `heartbeat_claim(claimer=HERMES_KANBAN_CLAIM_LOCK)`).
    // Orchestrator path keeps the status-only heartbeat.
    if let Some(worker) = ctx.worker_identity()
        && let Some(claim_lock) = worker.claim_lock.as_deref()
    {
        return match ctx.db.heartbeat_claim(
            &tid,
            claim_lock,
            hermes_kanban::DEFAULT_CLAIM_TTL_SECONDS,
            ctx.now(),
        ) {
            Err(e) => kernel_err("kanban_heartbeat", &e),
            Ok(false) => err(format!(
                "could not heartbeat {tid}: lease lost or claim lock mismatch \
                 (unknown id, not running, or no longer owned by this worker)"
            )),
            Ok(true) => json!({"ok": true, "task_id": tid}),
        };
    }
    match ctx.db.heartbeat_task(&tid, note.as_deref(), ctx.now()) {
        Err(e) => kernel_err("kanban_heartbeat", &e),
        Ok(false) => err(format!(
            "could not heartbeat {tid} (unknown id or not running)"
        )),
        Ok(true) => json!({"ok": true, "task_id": tid}),
    }
}

fn comment_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "body", "board"];
    if let Err(m) = check_unknown("kanban_comment", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let body = match require_text(args, "body", "body is required") {
        Ok(b) => redact(&b),
        Err(m) => return err(m),
    };
    if let Err(v) = existing_task(ctx, &tid) {
        return v;
    }
    match ctx.db.add_comment(&tid, &ctx.identity, &body, ctx.now()) {
        Err(e) => kernel_err("kanban_comment", &e),
        Ok(cid) => json!({"ok": true, "task_id": tid, "comment_id": cid}),
    }
}

/// Upstream `_safe_attachment_name`: strip directories (both
/// separators), control chars and leading dots; cap at 200 chars.
fn safe_attachment_name(raw: &str) -> Result<String, String> {
    let replaced = raw.replace('\\', "/");
    let leaf = replaced.rsplit('/').next().unwrap_or("").trim();
    let cleaned: String = leaf
        .chars()
        .filter(|c| !c.is_control() && *c != '\0')
        .collect::<String>()
        .trim()
        .trim_start_matches('.')
        .trim()
        .to_string();
    if cleaned.is_empty() {
        return Err("invalid attachment filename".to_string());
    }
    let cleaned: String = cleaned.chars().take(200).collect();
    if cleaned.len() <= MAX_ATTACHMENT_NAME_BYTES {
        return Ok(cleaned);
    }
    let (stem, extension) = cleaned
        .rfind('.')
        .filter(|&dot| cleaned.len() - dot <= MAX_PRESERVED_ATTACHMENT_EXTENSION_BYTES)
        .map_or((cleaned.as_str(), ""), |dot| cleaned.split_at(dot));
    let end = stem.floor_char_boundary(MAX_ATTACHMENT_NAME_BYTES - extension.len());
    Ok(format!("{}{extension}", &stem[..end]))
}

/// Shared attachment store over a board's attachments `root` (upstream
/// `store_attachment_bytes`); `root` must be exactly the board
/// directory's `attachments` child. Refuses data over
/// [`KANBAN_ATTACHMENT_MAX_BYTES`] and a filename with no safe
/// basename before touching the filesystem, then validates `task_id`
/// as one plain segment, refuses a symlinked root or per-task dir,
/// stages and syncs the blob, publishes it under the first free
/// collision name without replacing anything, and records the row
/// (plus its `attached` event) as `uploader`. When the row insert
/// fails only the blob this call published is removed. Returns the
/// new attachment id; errors are client-facing text.
#[allow(clippy::too_many_arguments)] // signature fixed by the K11 plan
pub fn store_kanban_artifact(
    db: &KanbanDb,
    root: &Path,
    task_id: &str,
    filename: &str,
    data: &[u8],
    content_type: Option<&str>,
    uploader: &str,
    now: i64,
) -> Result<i64, String> {
    if data.len() > KANBAN_ATTACHMENT_MAX_BYTES {
        return Err(format!(
            "attachment exceeds {} MB limit",
            KANBAN_ATTACHMENT_MAX_BYTES / (1024 * 1024)
        ));
    }
    let safe_name = safe_attachment_name(filename)?;
    let (_dest_dir, canon_dir) = verified_task_attachment_dir_in(root, task_id)?;
    let staging_dir = verified_staging_dir(&canon_dir)?;
    let dest_path = stage_and_publish_attachment(
        &canon_dir,
        &staging_dir,
        &safe_name,
        data,
        data.len() as u64,
    )?;
    let stored_name = dest_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&safe_name)
        .to_string();
    db.store_attachment(
        task_id,
        &hermes_kanban::StoreAttachment {
            filename: &stored_name,
            stored_path: &dest_path.to_string_lossy(),
            content_type,
            size: data.len() as i64,
            uploaded_by: Some(uploader),
        },
        now,
    )
    .map_err(|e| cleanup_file(&dest_path, e.to_string()))
}

/// Tool-side attachment write path (`kanban_attach`,
/// `kanban_attach_url`): the profile board's store, uploader `agent`,
/// errors prefixed with the tool name.
fn store_attachment_blob(
    ctx: &KanbanCtx,
    tool: &str,
    tid: &str,
    filename: &str,
    data: &[u8],
    content_type: Option<&str>,
) -> Value {
    match store_kanban_artifact(
        &ctx.db,
        &ctx.attachments_root(),
        tid,
        filename,
        data,
        content_type,
        "agent",
        ctx.now(),
    ) {
        Ok(att_id) => json!({
            "ok": true,
            "task_id": tid,
            "attachment_id": att_id,
            "size": data.len(),
        }),
        Err(m) => err(format!("{tool}: {m}")),
    }
}

fn attach_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = [
        "task_id",
        "filename",
        "content_base64",
        "content_type",
        "board",
    ];
    if let Err(m) = check_unknown("kanban_attach", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let filename = match require_text(args, "filename", "filename is required") {
        Ok(f) => f,
        Err(m) => return err(m),
    };
    let content_b64 = match require_text(args, "content_base64", "content_base64 is required") {
        Ok(c) => c,
        Err(m) => return err(m),
    };
    let data = match base64::engine::general_purpose::STANDARD.decode(content_b64.trim()) {
        Ok(d) => d,
        Err(e) => return err(format!("content_base64 is not valid base64: {e}")),
    };
    if let Err(v) = existing_task(ctx, &tid) {
        return v;
    }
    let content_type = arg_string(args, "content_type");
    store_attachment_blob(
        ctx,
        "kanban_attach",
        &tid,
        &filename,
        &data,
        content_type.as_deref(),
    )
}

fn attachments_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "board"];
    if let Err(m) = check_unknown("kanban_attachments", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    if let Err(v) = existing_task(ctx, &tid) {
        return v;
    }
    match ctx.db.list_attachments(&tid) {
        Err(e) => kernel_err("kanban_attachments", &e),
        Ok(atts) => json!({
            "ok": true,
            "task_id": tid,
            "attachments": atts.iter().map(attachment_fields).collect::<Vec<_>>(),
        }),
    }
}

/// Split a URL into (scheme, authority, path-with-query). No URL
/// crate in this crate; the guard below revalidates before any use.
fn split_url(url: &str) -> Option<(String, String, String)> {
    let (scheme, rest) = url.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let mut tail = &rest[authority_end..];
    if let Some(hash) = tail.find('#') {
        tail = &tail[..hash];
    }
    Some((
        scheme.to_lowercase(),
        authority.to_string(),
        tail.to_string(),
    ))
}

/// SSRF guard for `kanban_attach_url` (upstream `is_safe_url`
/// subset): http/https only, no userinfo, metadata hostnames
/// refused, and every resolved address (or a public IP literal)
/// must be public. Pure shape failures never touch DNS. On
/// success returns the validated `(host, SocketAddr)` pinning
/// pairs for `execute_pinned_limited`, so the dial uses exactly
/// the addresses this guard checked instead of re-resolving the
/// hostname (check/connect gap). Error strings carry only the
/// scrubbed URL (no userinfo / credential-shaped components).
async fn validate_attach_url(
    ctx: &KanbanCtx,
    url: &str,
) -> Result<Vec<(String, std::net::SocketAddr)>, String> {
    let scheme_rest = url.split_once("://").map(|(s, r)| (s.to_lowercase(), r));
    let Some((scheme, _)) = scheme_rest else {
        return Err(format!(
            "unsupported URL scheme {:?}; only http/https are allowed",
            ""
        ));
    };
    if scheme != "http" && scheme != "https" {
        return Err(format!(
            "unsupported URL scheme {scheme:?}; only http/https are allowed"
        ));
    }
    let Some((_, authority, _)) = split_url(url) else {
        return Err(format!(
            "URL blocked by SSRF protection (private/internal address): {url}"
        ));
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(format!(
            "URL blocked by SSRF protection (private/internal address): {url}"
        ));
    }
    let blocked = |ctx_url: &str| {
        format!(
            "URL blocked by SSRF protection (private/internal address): {}",
            crate::web_extract::scrub_url_for_display(ctx_url)
        )
    };
    let port = crate::web_extract::url_explicit_port(url).unwrap_or(if scheme == "https" {
        443
    } else {
        80
    });
    let host: String = if let Some(bracketed) = authority.strip_prefix('[') {
        let h = bracketed.split(']').next().unwrap_or("");
        match h.parse::<std::net::Ipv6Addr>() {
            Ok(ip) if is_public_ip(std::net::IpAddr::V6(ip)) => {
                return Ok(vec![(
                    h.to_ascii_lowercase(),
                    std::net::SocketAddr::new(std::net::IpAddr::V6(ip), port),
                )]);
            }
            _ => return Err(blocked(url)),
        }
    } else {
        authority.split(':').next().unwrap_or("").to_string()
    };
    if host.is_empty() {
        return Err(blocked(url));
    }
    if matches!(
        host.as_str(),
        "localhost" | "metadata.google.internal" | "metadata.goog"
    ) {
        return Err(blocked(url));
    }
    if let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
        return if is_public_ip(std::net::IpAddr::V4(ip)) {
            Ok(vec![(
                host.to_ascii_lowercase(),
                std::net::SocketAddr::new(std::net::IpAddr::V4(ip), port),
            )])
        } else {
            Err(blocked(url))
        };
    }
    let addrs: Vec<std::net::IpAddr> = match &ctx.resolver {
        Some(resolver) => resolver(host.clone()).await?,
        None => {
            let lookup_port = if scheme == "https" { 443 } else { 80 };
            match tokio::net::lookup_host((host.as_str(), lookup_port)).await {
                Ok(iter) => iter.map(|a| a.ip()).collect(),
                Err(e) => return Err(crate::web_extract::scrub_text_urls(&e.to_string())),
            }
        }
    };
    if addrs.is_empty() || !addrs.iter().all(|ip| is_public_ip(*ip)) {
        return Err(blocked(url));
    }
    let pinned_host = host.to_ascii_lowercase();
    Ok(addrs
        .into_iter()
        .map(|ip| (pinned_host.clone(), std::net::SocketAddr::new(ip, port)))
        .collect())
}

/// Resolve a redirect `Location` against the current URL (absolute
/// passes through; scheme-relative and path-relative inherit;
/// fragments dropped). The guard revalidates the result next hop.
fn resolve_redirect(current: &str, location: &str) -> String {
    let location = location.trim().split('#').next().unwrap_or("");
    if location.contains("://") {
        return location.to_string();
    }
    let Some((scheme, authority, path)) = split_url(current) else {
        return location.to_string();
    };
    if let Some(stripped) = location.strip_prefix("//") {
        return format!("{scheme}://{stripped}");
    }
    if location.starts_with('/') {
        return format!("{scheme}://{authority}{location}");
    }
    let dir = match path.rfind('/') {
        Some(idx) => &path[..=idx],
        None => "/",
    };
    let queryless = dir.split(['?', '#']).next().unwrap_or("/");
    format!("{scheme}://{authority}{queryless}{location}")
}

/// Upstream `_download_url_with_cap` over the injected transport:
/// manual redirects, every hop SSRF-checked, body capped while
/// streaming (`execute_limited`). Returns `(bytes, content_type)`;
/// the error string is already tool-prefixed.
async fn download_attach_url(
    ctx: &KanbanCtx,
    url: &str,
) -> Result<(Vec<u8>, Option<String>), String> {
    let deadline =
        std::time::Instant::now() + std::time::Duration::from_secs(ATTACH_URL_TIMEOUT_SECS);
    let display_url = crate::web_extract::scrub_url_for_display(url);
    let mut current = url.to_string();
    for hop in 0..=MAX_ATTACH_URL_REDIRECTS {
        let budget = deadline
            .checked_duration_since(std::time::Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| {
                format!("kanban_attach_url: failed to fetch {display_url}: timed out after {ATTACH_URL_TIMEOUT_SECS}s")
            })?;
        let resolutions = tokio::time::timeout(budget, validate_attach_url(ctx, &current))
            .await
            .map_err(|_| {
                format!("kanban_attach_url: failed to fetch {display_url}: timed out after {ATTACH_URL_TIMEOUT_SECS}s")
            })?
            .map_err(|e| format!("kanban_attach_url: {e}"))?;
        let budget = deadline
            .checked_duration_since(std::time::Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| {
                format!("kanban_attach_url: failed to fetch {display_url}: timed out after {ATTACH_URL_TIMEOUT_SECS}s")
            })?;
        let req = HttpRequest {
            method: "GET".into(),
            url: current.clone(),
            headers: vec![("user-agent".into(), "hermes-kanban/attach".into())],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(
            budget,
            ctx.http
                .execute_pinned_limited(&req, resolutions, KANBAN_ATTACHMENT_MAX_BYTES),
        )
        .await
        .map_err(|_| {
            format!("kanban_attach_url: failed to fetch {display_url}: timed out after {ATTACH_URL_TIMEOUT_SECS}s")
        })?
        .map_err(|e| {
            let text = e.to_string();
            if text.contains("exceeds") && text.contains("cap") {
                format!(
                    "kanban_attach_url: attachment exceeds {} MB limit",
                    KANBAN_ATTACHMENT_MAX_BYTES / (1024 * 1024)
                )
            } else {
                format!(
                    "kanban_attach_url: failed to fetch {display_url}: {}",
                    crate::web_extract::scrub_text_urls(&e.to_string())
                )
            }
        })?;
        if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
            if hop >= MAX_ATTACH_URL_REDIRECTS {
                break;
            }
            let Some(location) = resp.header("location") else {
                return Err(format!(
                    "kanban_attach_url: redirect without Location header from {}",
                    crate::web_extract::scrub_url_for_display(&current)
                ));
            };
            current = resolve_redirect(&current, location);
            continue;
        }
        if !(200..300).contains(&resp.status) {
            return Err(format!(
                "kanban_attach_url: failed to fetch {display_url}: HTTP {}",
                resp.status
            ));
        }
        let content_type = resp
            .header("content-type")
            .map(|v| v.split(';').next().unwrap_or("").trim().to_string())
            .filter(|v| !v.is_empty());
        return Ok((resp.body, content_type));
    }
    Err(format!(
        "kanban_attach_url: too many redirects fetching {display_url}"
    ))
}

#[cfg(test)]
mod attach_url_pinning_tests {
    use super::*;
    use hermes_media::transport::HttpResponse;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    /// Queued-response fake recording pinned resolutions; never
    /// dials (the guard runs for real against the injected
    /// resolver).
    struct FakeHttp {
        pinned: Arc<Mutex<Vec<hermes_media::transport::PinnedResolutions>>>,
        responses: Mutex<VecDeque<HttpResponse>>,
    }

    impl FakeHttp {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                pinned: Arc::new(Mutex::new(Vec::new())),
                responses: Mutex::new(responses.into()),
            })
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute_pinned(
            &self,
            _req: &HttpRequest,
            resolutions: hermes_media::transport::PinnedResolutions,
        ) -> hermes_media::Result<HttpResponse> {
            self.pinned.lock().unwrap().push(resolutions);
            self.responses.lock().unwrap().pop_front().ok_or_else(|| {
                hermes_media::MediaError::Transport {
                    provider: "fake".into(),
                    detail: "no queued response".into(),
                }
            })
        }

        async fn execute(&self, _req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            unreachable!("attach path must use the pinned API")
        }
    }

    fn ctx_for(fake: &Arc<FakeHttp>, dir: &tempfile::TempDir) -> KanbanCtx {
        KanbanCtx {
            db: Arc::new(KanbanDb::open(&dir.path().join("kanban.db")).expect("open db")),
            profile_home: dir.path().to_path_buf(),
            identity: "worker-a".to_string(),
            http: fake.clone(),
            resolver: Some(Arc::new(|_host: String| {
                Box::pin(
                    async move { Ok(vec!["93.184.216.34".parse::<std::net::IpAddr>().unwrap()]) },
                )
            })),
            worker_identity_resolver: None,
            board: None,
        }
    }

    fn redirect_to(location: &str) -> HttpResponse {
        HttpResponse {
            status: 302,
            headers: vec![("location".into(), location.to_string())],
            body: vec![],
        }
    }

    /// Regression (M4): every hop is dialed with the
    /// guard-validated addresses pinned, and a redirect chain
    /// ending in HTTP failure reports only the scrubbed URL.
    #[tokio::test]
    async fn attach_pins_each_hop_and_scrubs_error_urls() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let opaque = "opaquevalue1234567890xyz";
        let fake = FakeHttp::new(vec![
            redirect_to(&format!("https://cdn.example.test/final.bin?t={opaque}")),
            HttpResponse {
                status: 500,
                headers: vec![],
                body: vec![],
            },
        ]);
        let ctx = ctx_for(&fake, &dir);
        let err = download_attach_url(&ctx, &format!("http://example.test/start?token={opaque}"))
            .await
            .unwrap_err();
        assert!(err.contains("HTTP 500"), "{err}");
        assert!(!err.contains(opaque), "token must not be echoed: {err}");
        let pinned = fake.pinned.lock().unwrap().clone();
        assert_eq!(
            pinned,
            vec![
                vec![(
                    "example.test".to_string(),
                    "93.184.216.34:80".parse::<std::net::SocketAddr>().unwrap()
                )],
                vec![(
                    "cdn.example.test".to_string(),
                    "93.184.216.34:443".parse::<std::net::SocketAddr>().unwrap()
                )],
            ],
            "each hop must pin its guard-validated addresses"
        );
    }

    /// Regression (M4): a private redirect target is refused by
    /// the guard before any pinned dial to it, and the refusal
    /// carries only the scrubbed URL.
    #[tokio::test]
    async fn attach_redirect_to_private_refused_with_scrubbed_url() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let fake = FakeHttp::new(vec![redirect_to(
            "http://169.254.169.254/latest/meta-data?token=opaquevalue1234567890xyz",
        )]);
        let ctx = ctx_for(&fake, &dir);
        let err = download_attach_url(&ctx, "http://example.test/start")
            .await
            .unwrap_err();
        assert!(err.contains("SSRF protection"), "{err}");
        assert!(!err.contains("opaquevalue1234567890xyz"), "{err}");
        assert_eq!(
            fake.pinned.lock().unwrap().len(),
            1,
            "only the first (public) hop may be dialed"
        );
    }
}

/// Percent-decode a URL path leaf (upstream `unquote`; `+` stays).
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn attach_url_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = [
        "task_id",
        "url",
        "filename",
        "content_type",
        "board",
        "title",
    ];
    let valid = ["board", "content_type", "filename", "task_id", "url"];
    if let Err(m) = check_unknown("kanban_attach_url", args, &allowed, &valid) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match resolve_task_id(ctx, args) {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let url = match require_text(args, "url", "url is required") {
        Ok(u) => u.trim().to_string(),
        Err(m) => return err(m),
    };
    let filename = match arg_string(args, "filename").or_else(|| arg_string(args, "title")) {
        Some(f) if !f.trim().is_empty() => f,
        _ => {
            let clean_url = crate::web_extract::scrub_url_for_display(&url);
            let path = clean_url
                .split(['?', '#'])
                .next()
                .unwrap_or(&clean_url)
                .split_once("://")
                .map(|(_, rest)| rest.find('/').map(|i| &rest[i..]).unwrap_or(""))
                .unwrap_or("");
            let leaf = percent_decode(path.rsplit('/').next().unwrap_or(""));
            let leaf = leaf.trim().to_string();
            if leaf.is_empty() {
                "download".to_string()
            } else {
                leaf
            }
        }
    };
    let (data, fetched_ct) = match download_attach_url(ctx, &url).await {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    if let Err(v) = existing_task(ctx, &tid) {
        return v;
    }
    let content_type = arg_string(args, "content_type").or(fetched_ct);
    store_attachment_blob(
        ctx,
        "kanban_attach_url",
        &tid,
        &filename,
        &data,
        content_type.as_deref(),
    )
}

fn create_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = [
        "title",
        "assignee",
        "body",
        "parents",
        "tenant",
        "priority",
        "workspace_kind",
        "workspace_path",
        "project",
        "triage",
        "idempotency_key",
        "max_runtime_seconds",
        "initial_status",
        "skills",
        "goal_mode",
        "completion_contract",
        "goal_max_turns",
        "model",
        "provider",
        "board",
        "session_id",
        "project_id",
        "dry_run",
    ];
    let valid = [
        "assignee",
        "board",
        "body",
        "completion_contract",
        "goal_max_turns",
        "goal_mode",
        "idempotency_key",
        "initial_status",
        "max_runtime_seconds",
        "model",
        "parents",
        "priority",
        "project",
        "provider",
        "skills",
        "tenant",
        "title",
        "triage",
        "workspace_kind",
        "workspace_path",
        "dry_run",
    ];
    if let Err(m) = check_unknown("kanban_create", args, &allowed, &valid) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let title = match require_text(args, "title", "title is required") {
        Ok(t) => t,
        Err(m) => return err(m),
    };
    let assignee = match arg_string(args, "assignee") {
        Some(a) => a,
        None => {
            return err(
                "assignee is required — name the profile that should execute this \
                 task (the dispatcher will only spawn tasks with an assignee)",
            );
        }
    };
    // Project link: resolve against this profile's own
    // `projects.db` (read-only). An unknown id/slug refuses by
    // name — upstream silently drops the link instead. An
    // explicitly empty `project` means "no project" upstream and
    // would silently mask a `project_id` alias; refuse that
    // conflict by name instead of filing in the wrong workspace.
    let project_blank = matches!(
        args.get("project"),
        Some(Value::String(s)) if s.trim().is_empty()
    );
    if project_blank && let Some(project_id) = arg_string(args, "project_id") {
        return err(format!(
            "kanban_create: conflicting project arguments: project=\"\" means \
             no project, but project_id={project_id:?} was also given. Pass \
             only one of project/project_id, or set project to the project \
             slug or id. Nothing created."
        ));
    }
    let project_name = if args.contains_key("project") {
        arg_string(args, "project")
    } else {
        arg_string(args, "project_id")
    }
    .filter(|p| !p.trim().is_empty());
    let resolved_project = match project_name {
        Some(name) => {
            let projects_db = ctx.profile_home.join("projects.db");
            match hermes_kanban::resolve_project_link(&projects_db, &name) {
                Ok(Some(resolved)) => Some(resolved),
                Ok(None) => {
                    return err(format!(
                        "kanban_create: unknown project {name:?}: no project with \
                         that id or slug in {} (create the project first, or \
                         omit project to create a scratch/dir/worktree task)",
                        projects_db.display()
                    ));
                }
                Err(e) => {
                    return err(format!(
                        "kanban_create: cannot resolve project {name:?} from {}: {e}",
                        projects_db.display()
                    ));
                }
            }
        }
        None => None,
    };
    // `session_id` compat arg: accepted for upstream parity; the
    // state.db provenance stamp has no counterpart here.
    let workspace_kind = arg_string(args, "workspace_kind");
    let workspace_path = arg_string(args, "workspace_path");
    if let (Some(kind), Some(path)) = (workspace_kind.as_deref(), workspace_path.as_deref())
        && matches!(kind, "dir" | "worktree")
        && !Path::new(path).is_absolute()
    {
        return err(format!(
            "kanban_create: workspace_path must be an absolute path for \
             {kind:?} workspaces, got {path:?}"
        ));
    }
    let triage = match parse_bool_arg(args, "triage") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    let goal_mode = match parse_bool_arg(args, "goal_mode") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    let skills = match coerce_str_list(args.get("skills"), "skills", "skill names", false) {
        Ok(v) => v,
        Err(m) => return err(m),
    };
    let parents = match coerce_str_list(
        Some(args.get("parents").unwrap_or(&Value::Null)),
        "parents",
        "task ids",
        false,
    ) {
        Ok(v) => v.unwrap_or_default(),
        Err(m) => return err(m),
    };
    let model_override = arg_string(args, "model");
    let provider_override = arg_string(args, "provider");
    if model_override.is_none() && provider_override.is_some() {
        return err("'provider' requires 'model' to be set as well");
    }
    let initial_status = arg_string(args, "initial_status").unwrap_or_else(|| "running".into());
    let initial_blocked = match initial_status.as_str() {
        "running" => false,
        "blocked" => true,
        other => {
            return err(format!(
                "kanban_create: initial_status must be 'running' or 'blocked', got {other:?}"
            ));
        }
    };
    let spec = CreateTask {
        title: redact(title.trim()),
        body: arg_string(args, "body").map(|b| redact(&b)),
        assignee: Some(assignee),
        created_by: Some(ctx.identity.clone()),
        workspace_kind,
        workspace_path,
        branch_name: None,
        tenant: arg_string(args, "tenant"),
        priority: opt_int(args.get("priority"), Some(0)).unwrap_or(0),
        parents,
        triage,
        initial_blocked,
        idempotency_key: arg_string(args, "idempotency_key"),
        max_runtime_seconds: opt_int(args.get("max_runtime_seconds"), None),
        max_retries: None,
        skills,
        model_override,
        provider_override,
        reasoning_effort: None,
        goal_mode,
        goal_max_turns: opt_int(args.get("goal_max_turns"), None),
        session_id: None,
        completion_contract: arg_string(args, "completion_contract"),
        pr_url: None,
        pr_expected_head_sha: None,
    };
    let dry_run = match parse_bool_arg(args, "dry_run") {
        Ok(b) => b,
        Err(m) => return err(m),
    };
    if dry_run {
        return match ctx.db.dry_run_create_task(&spec, resolved_project.as_ref()) {
            Ok(report) => json!({
                "ok": true,
                "dry_run": true,
                "existing_task_id": report.existing_task_id,
                "status": report.initial_status.as_str(),
                "workspace_kind": report.workspace_kind,
                "project_id": report.project_id,
                "subscribed": false,
            }),
            Err(e) => kernel_err("kanban_create", &e),
        };
    }
    let task = match ctx
        .db
        .create_task_with_project(&spec, resolved_project.as_ref(), ctx.now())
    {
        Ok(t) => t,
        Err(e) => return kernel_err("kanban_create", &e),
    };
    let landed = json!({
        "status": task.status.as_str(),
        "workspace_kind": task.workspace_kind,
        "workspace_path": task.workspace_path,
        "project_id": task.project_id,
    });
    let gate = match ctx.db.list_events(&task.id) {
        Ok(events) => events
            .iter()
            .rev()
            .find(|e| e.kind == "dependency_wait")
            .and_then(|e| {
                let payload = parse_payload(&e.payload);
                payload
                    .get("parent")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .map(|parent| json!({"gated": true, "gated_by": parent}))
            .unwrap_or_else(|| json!({"gated": false})),
        Err(_) => json!({"gated": false}),
    };
    let mut out = json!({"ok": true, "task_id": task.id, "subscribed": false});
    if let (Value::Object(base), Value::Object(extra)) = (&mut out, landed) {
        base.extend(extra);
    }
    if let (Value::Object(base), Value::Object(gate_map)) = (&mut out, gate) {
        base.extend(gate_map);
    }
    out
}

fn unblock_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["task_id", "board"];
    if let Err(m) = check_unknown("kanban_unblock", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let tid = match arg_string(args, "task_id") {
        Some(t) => t.trim().to_string(),
        None => return err("task_id is required"),
    };
    match ctx.db.unblock_task(&tid, ctx.now()) {
        Err(e) => kernel_err("kanban_unblock", &e),
        Ok(false) => err(format!("could not unblock {tid} (not blocked or unknown)")),
        Ok(true) => {
            let status = ctx
                .db
                .get_task(&tid)
                .ok()
                .flatten()
                .map(|t| t.status.as_str().to_string())
                .unwrap_or_default();
            json!({"ok": true, "task_id": tid, "status": status})
        }
    }
}

/// Would adding `parent -> child` close a cycle? (Parent reachable
/// from the child's descendants.)
fn link_would_cycle(ctx: &KanbanCtx, parent_id: &str, child_id: &str) -> bool {
    let mut seen: HashSet<String> = HashSet::new();
    let mut stack = vec![child_id.to_string()];
    while let Some(current) = stack.pop() {
        if current == parent_id {
            return true;
        }
        if !seen.insert(current.clone()) {
            continue;
        }
        if let Ok(children) = ctx.db.child_ids(&current) {
            stack.extend(children);
        }
    }
    false
}

fn link_payload(ctx: &KanbanCtx, args: &Map<String, Value>) -> Value {
    let allowed = ["parent_id", "child_id", "board"];
    if let Err(m) = check_unknown("kanban_link", args, &allowed, &allowed) {
        return err(m);
    }
    if let Err(m) = check_board(args, ctx) {
        return err(m);
    }
    let parent_id = arg_string(args, "parent_id");
    let child_id = arg_string(args, "child_id");
    let (Some(parent_id), Some(child_id)) = (parent_id, child_id) else {
        return err("both parent_id and child_id are required");
    };
    let parent_id = parent_id.trim().to_string();
    let child_id = child_id.trim().to_string();
    if parent_id == child_id {
        return err("kanban_link: a task cannot depend on itself");
    }
    let parent = match ctx.db.get_task(&parent_id) {
        Ok(t) => t,
        Err(e) => return kernel_err("kanban_link", &e),
    };
    let child = match ctx.db.get_task(&child_id) {
        Ok(t) => t,
        Err(e) => return kernel_err("kanban_link", &e),
    };
    let mut missing: Vec<String> = Vec::new();
    if parent.is_none() {
        missing.push(parent_id.clone());
    }
    if child.is_none() {
        missing.push(child_id.clone());
    }
    if !missing.is_empty() {
        return err(format!(
            "kanban_link: unknown task(s): {}",
            missing.join(", ")
        ));
    }
    let (parent, child) = (parent.unwrap(), child.unwrap());
    if child.status == TaskStatus::Running {
        return err(format!(
            "kanban_link: cannot link {parent_id} -> {child_id}: child is already running"
        ));
    }
    if link_would_cycle(ctx, &parent_id, &child_id) {
        return err(format!(
            "kanban_link: linking {parent_id} -> {child_id} would create a cycle"
        ));
    }
    let child_was_ready = child.status == TaskStatus::Ready;
    let parent_terminal = parent.status.is_terminal_for_parents();
    match ctx.db.link_tasks_at(&parent_id, &child_id, ctx.now()) {
        Err(e) => kernel_err("kanban_link", &e),
        Ok(_inserted) => {
            // Kernel demotes a ready child gated by a non-terminal
            // parent (upstream `link_tasks`); gated mirrors that.
            let gated = child_was_ready && !parent_terminal;
            let mut out = json!({
                "ok": true,
                "parent_id": parent_id,
                "child_id": child_id,
                "gated": gated,
            });
            if gated {
                out["gated_by"] = json!(parent_id);
            }
            out
        }
    }
}

fn sync_handler(
    ctx: Arc<KanbanCtx>,
    f: fn(&KanbanCtx, &Map<String, Value>) -> Value,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ctx = ctx.clone();
        async move {
            let map = args.as_object().cloned().unwrap_or_default();
            Ok(f(&ctx, &map))
        }
    })
}

impl HermesToolRegistry {
    /// Register all 15 `kanban_*` tools from a resolved
    /// [`KanbanToolConfig`] (production code uses
    /// [`Self::register_kanban_tools`]; tests inject fetch seams).
    pub fn register_kanban_tools_with_config(
        &self,
        config: KanbanToolConfig,
    ) -> ContractsResult<()> {
        self.register_kanban_tools_bound(config, None)
    }

    /// Shared registration: `board` is the trusted worker grant, or
    /// `None` for the profile-local board.
    fn register_kanban_tools_bound(
        &self,
        config: KanbanToolConfig,
        board: Option<&KanbanWorkerBoard>,
    ) -> ContractsResult<()> {
        let ctx = Arc::new(open_ctx(&config, board)?);
        // Registration order mirrors upstream `_TOOLS`.
        self.register_with_handler(kanban_show_spec(), sync_handler(ctx.clone(), show_payload))?;
        self.register_with_handler(kanban_list_spec(), sync_handler(ctx.clone(), list_payload))?;
        self.register_with_handler(
            kanban_complete_spec(),
            sync_handler(ctx.clone(), complete_payload),
        )?;
        self.register_with_handler(
            kanban_block_spec(),
            sync_handler(ctx.clone(), block_payload),
        )?;
        self.register_with_handler(
            kanban_schedule_spec(),
            sync_handler(ctx.clone(), schedule_payload),
        )?;
        self.register_with_handler(
            kanban_request_review_spec(),
            sync_handler(ctx.clone(), request_review_payload),
        )?;
        self.register_with_handler(
            kanban_request_changes_spec(),
            sync_handler(ctx.clone(), request_changes_payload),
        )?;
        self.register_with_handler(
            kanban_heartbeat_spec(),
            sync_handler(ctx.clone(), heartbeat_payload),
        )?;
        self.register_with_handler(
            kanban_comment_spec(),
            sync_handler(ctx.clone(), comment_payload),
        )?;
        self.register_with_handler(
            kanban_attach_spec(),
            sync_handler(ctx.clone(), attach_payload),
        )?;
        let url_ctx = ctx.clone();
        let attach_url_handler = handler_fn(move |args: Value| {
            let ctx = url_ctx.clone();
            async move {
                let map = args.as_object().cloned().unwrap_or_default();
                Ok(attach_url_payload(&ctx, &map).await)
            }
        });
        self.register_with_handler(kanban_attach_url_spec(), attach_url_handler)?;
        self.register_with_handler(
            kanban_attachments_spec(),
            sync_handler(ctx.clone(), attachments_payload),
        )?;
        self.register_with_handler(
            kanban_create_spec(),
            sync_handler(ctx.clone(), create_payload),
        )?;
        self.register_with_handler(
            kanban_unblock_spec(),
            sync_handler(ctx.clone(), unblock_payload),
        )?;
        self.register_with_handler(kanban_link_spec(), sync_handler(ctx, link_payload))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_contracts::{ToolCall, ToolRegistry};
    use hermes_media::Result as MediaResult;
    use hermes_media::transport::HttpResponse;
    use serde_json::json;
    use tempfile::TempDir;

    fn setup() -> (TempDir, PathBuf, HermesToolRegistry) {
        let dir = TempDir::new().expect("tempdir");
        let home = dir.path().join("profiles").join("worker-a");
        std::fs::create_dir_all(&home).expect("profile home");
        let registry = HermesToolRegistry::new();
        registry.register_kanban_tools(&home).expect("register");
        (dir, home, registry)
    }

    async fn call(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: name.to_string(),
                arguments: args,
            })
            .await
            .expect("dispatch")
    }

    fn ok_payload(envelope: &Value) -> Value {
        assert_eq!(
            envelope.get("is_error").and_then(Value::as_bool),
            Some(false),
            "expected success, got: {envelope}"
        );
        envelope
            .get("content")
            .cloned()
            .unwrap_or_else(|| envelope.clone())
    }

    fn err_text(envelope: &Value) -> String {
        assert_eq!(
            envelope.get("is_error").and_then(Value::as_bool),
            Some(true),
            "expected error, got: {envelope}"
        );
        envelope
            .get("error")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| envelope.to_string())
    }

    async fn create_task(registry: &HermesToolRegistry, title: &str) -> String {
        let out = ok_payload(
            &call(
                registry,
                "kanban_create",
                json!({"title": title, "assignee": "worker-a", "body": "spec body"}),
            )
            .await,
        );
        out["task_id"].as_str().expect("task_id").to_string()
    }

    #[tokio::test]
    async fn create_show_list_roundtrip() {
        let (_dir, _home, registry) = setup();
        // Bare show: upstream no-task hint, not an error.
        let bare = ok_payload(&call(&registry, "kanban_show", json!({})).await);
        assert_eq!(bare["current_task"], Value::Null);
        assert!(bare["hint"].as_str().expect("hint").contains("kanban_list"));

        let tid = create_task(&registry, "Research widgets").await;
        assert!(tid.starts_with("t_"), "{tid}");

        let shown = ok_payload(
            &call(
                &registry,
                "kanban_show",
                json!({"task_id": tid, "board": "default"}),
            )
            .await,
        );
        assert_eq!(shown["task"]["id"], tid);
        assert_eq!(shown["task"]["title"], "Research widgets");
        assert_eq!(shown["task"]["assignee"], "worker-a");
        assert_eq!(shown["task"]["created_by"], "worker-a");
        assert_eq!(shown["parents"], json!([]));
        assert_eq!(shown["children"], json!([]));
        assert_eq!(shown["comments"], json!([]));
        assert!(
            shown["worker_context"]
                .as_str()
                .expect("worker_context")
                .contains("Research widgets")
        );

        let listed = ok_payload(&call(&registry, "kanban_list", json!({})).await);
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["tasks"][0]["id"], tid);
        assert_eq!(listed["tasks"][0]["parent_count"], 0);
        assert_eq!(listed["truncated"], false);
    }

    #[tokio::test]
    async fn complete_gates_parents_created_cards_and_metadata() {
        let (_dir, _home, registry) = setup();
        let parent = create_task(&registry, "Parent").await;
        let child_out = ok_payload(
            &call(
                &registry,
                "kanban_create",
                json!({"title": "Child", "assignee": "worker-a", "parents": [parent]}),
            )
            .await,
        );
        let child = child_out["task_id"].as_str().expect("child id").to_string();
        assert_eq!(child_out["gated"], true);
        assert_eq!(child_out["gated_by"], parent);
        assert_eq!(child_out["status"], "todo");

        // Child cannot complete while the parent is open.
        let refused = call(
            &registry,
            "kanban_complete",
            json!({"task_id": child, "summary": "did it"}),
        )
        .await;
        assert!(
            err_text(&refused).contains("unsatisfied parent dependencies"),
            "{refused}"
        );

        // Phantom created_cards block completion without mutation.
        let phantom = call(
            &registry,
            "kanban_complete",
            json!({"task_id": parent, "summary": "p done", "created_cards": ["t_phantom99"]}),
        )
        .await;
        assert!(
            err_text(&phantom).contains("do not exist or were not created by this worker"),
            "{phantom}"
        );
        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": parent})).await);
        assert_ne!(shown["task"]["status"], "done");

        // Real completion with structured metadata.
        let done = ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({
                    "task_id": parent,
                    "summary": "parent finished",
                    "metadata": {"tests_run": 3},
                    "created_cards": [child],
                }),
            )
            .await,
        );
        assert_eq!(done["ok"], true);
        assert!(done["run_id"].is_number(), "{done}");

        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": parent})).await);
        assert_eq!(shown["task"]["status"], "done");
        let runs = shown["runs"].as_array().expect("runs");
        let last = runs.last().expect("last run");
        assert_eq!(last["outcome"], "completed");
        assert_eq!(last["metadata"]["tests_run"], 3);

        // Child now completes; its worker context carries the handoff.
        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": child, "summary": "child finished"}),
            )
            .await,
        );
        let shown_child =
            ok_payload(&call(&registry, "kanban_show", json!({"task_id": child})).await);
        let ctx_text = shown_child["worker_context"].as_str().expect("ctx");
        assert!(ctx_text.contains("Parent task results"), "{ctx_text}");
        assert!(ctx_text.contains("parent finished"), "{ctx_text}");
    }

    #[tokio::test]
    async fn block_unblock_cycle_and_kind_validation() {
        let (_dir, _home, registry) = setup();
        let tid = create_task(&registry, "Blockable").await;
        let blocked = ok_payload(
            &call(
                &registry,
                "kanban_block",
                json!({"task_id": tid, "reason": "waiting on human", "kind": "needs_input"}),
            )
            .await,
        );
        assert_eq!(blocked["status"], "blocked");
        assert_eq!(blocked["block_kind"], "needs_input");

        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": tid})).await);
        assert_eq!(shown["task"]["status"], "blocked");

        let unblocked =
            ok_payload(&call(&registry, "kanban_unblock", json!({"task_id": tid})).await);
        assert_eq!(unblocked["status"], "ready");

        let bogus = call(
            &registry,
            "kanban_block",
            json!({"task_id": tid, "reason": "x", "kind": "bogus_kind"}),
        )
        .await;
        assert!(err_text(&bogus).contains("kind must be one of"), "{bogus}");

        let again = call(&registry, "kanban_unblock", json!({"task_id": tid})).await;
        assert!(err_text(&again).contains("could not unblock"), "{again}");
    }

    #[tokio::test]
    async fn heartbeat_requires_running_and_records_event() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Long runner").await;
        let early = call(
            &registry,
            "kanban_heartbeat",
            json!({"task_id": tid, "note": "starting"}),
        )
        .await;
        assert!(err_text(&early).contains("could not heartbeat"), "{early}");

        let db = KanbanDb::open(&home.join("kanban.db")).expect("open");
        db.recompute_ready(
            hermes_kanban::DEFAULT_FAILURE_LIMIT,
            hermes_kanban::now_unix(),
        )
        .expect("recompute");
        let claim = db
            .claim_task(&tid, Some("w1"), 900, None, hermes_kanban::now_unix())
            .expect("claim call")
            .expect("claimed");
        assert!(claim.run_id > 0);

        let beat = ok_payload(
            &call(
                &registry,
                "kanban_heartbeat",
                json!({"task_id": tid, "note": "halfway through crawl"}),
            )
            .await,
        );
        assert_eq!(beat["task_id"], tid);

        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": tid})).await);
        let kinds: Vec<&str> = shown["events"]
            .as_array()
            .expect("events")
            .iter()
            .filter_map(|e| e["kind"].as_str())
            .collect();
        assert!(kinds.contains(&"heartbeat"), "{kinds:?}");
    }

    #[tokio::test]
    async fn comment_flow_and_errors() {
        let (_dir, _home, registry) = setup();
        let tid = create_task(&registry, "Commentable").await;

        // Registry required-arg refusal fires before the handler
        // (crate-wide pipeline); the handler's own message covers
        // the present-but-blank case.
        let no_tid = call(&registry, "kanban_comment", json!({"body": "hi"})).await;
        assert!(err_text(&no_tid).contains("task_id"), "{no_tid}");

        let unknown = call(
            &registry,
            "kanban_comment",
            json!({"task_id": "t_missing", "body": "hi"}),
        )
        .await;
        assert!(err_text(&unknown).contains("not found"), "{unknown}");

        // Caller-supplied author is an unknown parameter (no forgery).
        let forged = call(
            &registry,
            "kanban_comment",
            json!({"task_id": tid, "body": "hi", "author": "hermes-system"}),
        )
        .await;
        assert!(err_text(&forged).contains("unknown parameter"), "{forged}");

        let added = ok_payload(
            &call(
                &registry,
                "kanban_comment",
                json!({"task_id": tid, "body": "first note"}),
            )
            .await,
        );
        assert!(added["comment_id"].is_number(), "{added}");

        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": tid})).await);
        assert_eq!(shown["comments"][0]["author"], "worker-a");
        assert_eq!(shown["comments"][0]["body"], "first note");
    }

    #[test]
    fn iso_parsing_and_marker_grammar() {
        assert_eq!(
            parse_until_iso("2026-10-14T09:30:00+03:00"),
            parse_until_iso("2026-10-14T06:30:00Z")
        );
        assert_eq!(
            parse_until_iso("2026-10-14"),
            parse_until_iso("2026-10-14T00:00:00Z")
        );
        assert_eq!(parse_until_iso("not-a-date"), None);
        assert_eq!(parse_until_iso("2026-13-01T00:00:00Z"), None);
        assert_eq!(
            resolve_deadline(Some("parked SCHEDULED_UNTIL=2999-01-01T00:00:00Z ok"), None),
            Ok(parse_until_iso("2999-01-01T00:00:00Z"))
        );
        match resolve_deadline(Some("SCHEDULED_UNTIL=garbage"), None) {
            Err(m) => assert!(m.contains("unreadable SCHEDULED_UNTIL marker"), "{m}"),
            Ok(v) => panic!("expected refusal, got {v:?}"),
        }
        match resolve_deadline(None, Some("next tuesday")) {
            Err(m) => assert!(m.contains("unparseable until"), "{m}"),
            Ok(v) => panic!("expected refusal, got {v:?}"),
        }
    }

    #[tokio::test]
    async fn schedule_until_marker_and_refusals() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Schedulable").await;
        let parked = ok_payload(
            &call(
                &registry,
                "kanban_schedule",
                json!({"task_id": tid, "until": "2999-01-01T00:00:00Z", "reason": "later"}),
            )
            .await,
        );
        assert_eq!(parked["status"], "scheduled");
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open");
        let task = db.get_task(&tid).expect("get").expect("present");
        assert_eq!(
            task.scheduled_until,
            parse_until_iso("2999-01-01T00:00:00Z")
        );

        let tid2 = create_task(&registry, "Bad until").await;
        let bad = call(
            &registry,
            "kanban_schedule",
            json!({"task_id": tid2, "until": "next tuesday"}),
        )
        .await;
        assert!(err_text(&bad).contains("unparseable until"), "{bad}");
        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": tid2})).await);
        assert_ne!(shown["task"]["status"], "scheduled");

        let marked = ok_payload(
            &call(
                &registry,
                "kanban_schedule",
                json!({"task_id": tid2, "reason": "wait\nSCHEDULED_UNTIL=2999-06-01T12:00:00Z - then go"}),
            )
            .await,
        );
        assert_eq!(marked["status"], "scheduled");
    }

    #[tokio::test]
    async fn review_and_request_changes_cycle() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Reviewable").await;
        let review = ok_payload(
            &call(
                &registry,
                "kanban_request_review",
                json!({"task_id": tid, "summary": "implemented and verified"}),
            )
            .await,
        );
        assert_eq!(review["status"], "review");

        // Requesting changes before a review claim is refused.
        let early = call(
            &registry,
            "kanban_request_changes",
            json!({"task_id": tid, "reason": "fix it"}),
        )
        .await;
        assert!(
            err_text(&early).contains("could not request changes"),
            "{early}"
        );

        let db = KanbanDb::open(&home.join("kanban.db")).expect("open");
        let claim = db
            .claim_review_task(&tid, Some("rev1"), 900, None, hermes_kanban::now_unix())
            .expect("claim review")
            .expect("claimed from review");
        assert!(claim.run_id > 0);

        let changes = ok_payload(
            &call(
                &registry,
                "kanban_request_changes",
                json!({"task_id": tid, "reason": "handle the empty case"}),
            )
            .await,
        );
        assert_eq!(changes["status"], "ready");
        assert_eq!(changes["implementer"], "worker-a");
    }

    #[tokio::test]
    async fn link_gates_child_and_rejects_cycles() {
        let (_dir, _home, registry) = setup();
        let parent = create_task(&registry, "Link parent").await;
        let child = create_task(&registry, "Link child").await;

        let linked = ok_payload(
            &call(
                &registry,
                "kanban_link",
                json!({"parent_id": parent, "child_id": child}),
            )
            .await,
        );
        assert_eq!(linked["gated"], true);
        assert_eq!(linked["gated_by"], parent);
        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": child})).await);
        assert_eq!(shown["task"]["status"], "todo");
        assert_eq!(shown["parents"], json!([parent]));

        let cycle = call(
            &registry,
            "kanban_link",
            json!({"parent_id": child, "child_id": parent}),
        )
        .await;
        assert!(err_text(&cycle).contains("would create a cycle"), "{cycle}");

        let self_link = call(
            &registry,
            "kanban_link",
            json!({"parent_id": parent, "child_id": parent}),
        )
        .await;
        assert!(
            err_text(&self_link).contains("cannot depend on itself"),
            "{self_link}"
        );

        let unknown = call(
            &registry,
            "kanban_link",
            json!({"parent_id": "t_nope", "child_id": child}),
        )
        .await;
        assert!(err_text(&unknown).contains("unknown task(s)"), "{unknown}");
    }

    #[tokio::test]
    async fn attach_inline_roundtrip_and_bad_base64() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Attachable").await;

        let bad = call(
            &registry,
            "kanban_attach",
            json!({"task_id": tid, "filename": "x.bin", "content_base64": "!!!not-base64!!!"}),
        )
        .await;
        assert!(err_text(&bad).contains("not valid base64"), "{bad}");

        let attached = ok_payload(
            &call(
                &registry,
                "kanban_attach",
                json!({
                    "task_id": tid,
                    "filename": "sub/dir/hello.txt",
                    "content_base64": "aGVsbG8=",
                    "content_type": "text/plain",
                }),
            )
            .await,
        );
        assert_eq!(attached["size"], 5);

        let listed =
            ok_payload(&call(&registry, "kanban_attachments", json!({"task_id": tid})).await);
        let atts = listed["attachments"].as_array().expect("attachments");
        assert_eq!(atts.len(), 1);
        assert_eq!(atts[0]["filename"], "hello.txt");
        assert_eq!(atts[0]["uploaded_by"], "agent");
        let stored = Path::new(atts[0]["stored_path"].as_str().expect("stored_path"));
        assert!(stored.starts_with(home.join("kanban").join("attachments")));
        assert_eq!(std::fs::read(stored).expect("blob"), b"hello");
    }

    /// Transport that dials the real local test server regardless of
    /// the URL host (the SSRF guard's injected resolver supplies the
    /// public answer; production reqwest would DNS-dial instead).
    struct SocketTransport {
        addr: std::net::SocketAddr,
    }

    #[async_trait::async_trait]
    impl HttpTransport for SocketTransport {
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: hermes_media::transport::PinnedResolutions,
        ) -> MediaResult<HttpResponse> {
            self.execute(req).await
        }

        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let path_and_query = {
                let rest = req.url.split_once("://").map(|(_, r)| r).unwrap_or("");
                match rest.find('/') {
                    Some(i) => rest[i..].to_string(),
                    None => "/".to_string(),
                }
            };
            let mut stream = tokio::net::TcpStream::connect(self.addr)
                .await
                .map_err(|e| hermes_media::MediaError::Transport {
                    provider: "test-socket".into(),
                    detail: e.to_string(),
                })?;
            let request = format!(
                "GET {path_and_query} HTTP/1.1\r\nhost: example.test\r\nuser-agent: hermes-kanban/attach\r\nconnection: close\r\n\r\n"
            );
            stream.write_all(request.as_bytes()).await.map_err(|e| {
                hermes_media::MediaError::Transport {
                    provider: "test-socket".into(),
                    detail: e.to_string(),
                }
            })?;
            let mut raw = Vec::new();
            stream.read_to_end(&mut raw).await.map_err(|e| {
                hermes_media::MediaError::Transport {
                    provider: "test-socket".into(),
                    detail: e.to_string(),
                }
            })?;
            let text = String::from_utf8_lossy(&raw);
            let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text.as_ref(), ""));
            let mut lines = head.lines();
            let status_line = lines.next().unwrap_or("");
            let status: u16 = status_line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let headers: Vec<(String, String)> = lines
                .filter_map(|l| {
                    l.split_once(':')
                        .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_string()))
                })
                .collect();
            Ok(HttpResponse {
                status,
                headers,
                body: body.as_bytes().to_vec(),
            })
        }
    }

    fn spawn_attach_server() -> std::net::SocketAddr {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]);
                let path = request.split_whitespace().nth(1).unwrap_or("/").to_string();
                if path.starts_with("/redir") {
                    let _ = stream.write_all(
                        b"HTTP/1.1 302 Found\r\nlocation: http://example.test/final.bin\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                    );
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 9\r\nconnection: close\r\n\r\nurl-bytes",
                    );
                }
            }
        });
        addr
    }

    #[tokio::test]
    async fn attach_url_redirect_over_local_socket_and_ssrf_refusal() {
        let dir = TempDir::new().expect("tempdir");
        let home = dir.path().join("profiles").join("worker-a");
        std::fs::create_dir_all(&home).expect("profile home");
        let registry = HermesToolRegistry::new();
        let addr = spawn_attach_server();
        let public_resolver: Arc<DnsResolver> = Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec![std::net::IpAddr::from([93, 184, 216, 34])]) })
        });
        registry
            .register_kanban_tools_with_config(KanbanToolConfig {
                profile_home: home.clone(),
                http_transport: Some(Arc::new(SocketTransport { addr })),
                dns_resolver: Some(public_resolver),
                worker_identity_resolver: None,
            })
            .expect("register");

        let tid = create_task(&registry, "URL attachable").await;
        let attached = ok_payload(
            &call(
                &registry,
                "kanban_attach_url",
                json!({"task_id": tid, "url": "http://example.test/redir"}),
            )
            .await,
        );
        assert_eq!(attached["size"], 9);

        let listed =
            ok_payload(&call(&registry, "kanban_attachments", json!({"task_id": tid})).await);
        let atts = listed["attachments"].as_array().expect("attachments");
        // Upstream derives the stored name from the original URL,
        // not the redirect target.
        assert_eq!(atts[0]["filename"], "redir");
        assert_eq!(atts[0]["content_type"], "text/plain");
        let stored = Path::new(atts[0]["stored_path"].as_str().expect("stored_path"));
        assert_eq!(std::fs::read(stored).expect("blob"), b"url-bytes");

        // SSRF: loopback literal refused before any fetch.
        let ssrf = call(
            &registry,
            "kanban_attach_url",
            json!({"task_id": tid, "url": "http://127.0.0.1:9/secret"}),
        )
        .await;
        assert!(err_text(&ssrf).contains("SSRF protection"), "{ssrf}");
    }

    #[tokio::test]
    async fn unknown_card_and_create_validation_honesty() {
        let (_dir, _home, registry) = setup();

        let shown = call(&registry, "kanban_show", json!({"task_id": "t_missing"})).await;
        assert!(
            err_text(&shown).contains("task t_missing not found"),
            "{shown}"
        );

        let completed = call(
            &registry,
            "kanban_complete",
            json!({"task_id": "t_missing", "summary": "done"}),
        )
        .await;
        assert!(err_text(&completed).contains("t_missing"), "{completed}");

        let missing_assignee =
            call(&registry, "kanban_create", json!({"title": "No assignee"})).await;
        assert!(
            err_text(&missing_assignee).contains("assignee"),
            "{missing_assignee}"
        );

        let blank_assignee = call(
            &registry,
            "kanban_create",
            json!({"title": "Blank", "assignee": ""}),
        )
        .await;
        assert!(
            err_text(&blank_assignee).contains("assignee is required"),
            "{blank_assignee}"
        );

        let project = call(
            &registry,
            "kanban_create",
            json!({"title": "Proj", "assignee": "worker-a", "project": "demo"}),
        )
        .await;
        assert!(err_text(&project).contains("unknown project"), "{project}");

        let off_board = call(
            &registry,
            "kanban_show",
            json!({"task_id": "t_missing", "board": "other-board"}),
        )
        .await;
        assert!(
            err_text(&off_board).contains("not available in this build"),
            "{off_board}"
        );
    }

    #[tokio::test]
    async fn dry_run_tools_validate_without_persisting() {
        let (_dir, home, registry) = setup();
        let dry_create = ok_payload(
            &call(
                &registry,
                "kanban_create",
                json!({"title": "Dry only", "assignee": "worker-a", "dry_run": true}),
            )
            .await,
        );
        assert_eq!(dry_create["dry_run"], json!(true));
        assert_eq!(dry_create["status"], json!("ready"));
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            assert!(db.list_tasks(None, None).expect("list").is_empty());
        }

        let tid = create_task(&registry, "Real task").await;
        let dry_complete = ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid, "summary": "looks done", "dry_run": true}),
            )
            .await,
        );
        assert_eq!(dry_complete["dry_run"], json!(true));
        assert_eq!(dry_complete["would_complete"], json!(true));
        let dry_block = ok_payload(
            &call(
                &registry,
                "kanban_block",
                json!({"task_id": tid, "reason": "waiting", "kind": "needs_input", "dry_run": true}),
            )
            .await,
        );
        assert_eq!(dry_block["would_block"], json!(true));
        assert_eq!(dry_block["landed_status"], json!("blocked"));
        assert_eq!(dry_block["effective_kind"], json!("needs_input"));

        let shown = ok_payload(&call(&registry, "kanban_show", json!({"task_id": tid})).await);
        assert_eq!(shown["task"]["status"], json!("ready"));
    }

    #[tokio::test]
    async fn worker_identity_threads_run_id_scopes_and_heartbeats() {
        let dir = TempDir::new().expect("tempdir");
        let home = dir.path().join("profiles").join("worker-a");
        std::fs::create_dir_all(&home).expect("profile home");
        let grant: Arc<std::sync::Mutex<Option<KanbanWorkerIdentity>>> =
            Arc::new(std::sync::Mutex::new(None));
        let registry = HermesToolRegistry::new();
        {
            let grant = grant.clone();
            registry
                .register_kanban_tools_with_identity(
                    &home,
                    Arc::new(move || grant.lock().expect("grant").clone()),
                )
                .expect("register");
        }
        let tid = create_task(&registry, "Owned task").await;
        let other = create_task(&registry, "Other task").await;
        let now = hermes_kanban::now_unix();
        let (run_id, claim_lock) = {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let claim = db
                .claim_task(&tid, Some("lock-1"), 900, None, now)
                .expect("claim")
                .expect("claimed");
            assert!(
                db.record_worker_pid(&tid, Some(claim.run_id), Some("lock-1"), 4242)
                    .expect("record pid")
            );
            (claim.run_id, claim.claim_lock)
        };
        *grant.lock().expect("grant") = Some(KanbanWorkerIdentity {
            task_id: tid.clone(),
            run_id: Some(run_id),
            claim_lock: Some(claim_lock.clone()),
        });

        // Heartbeat with claim-lock proof on the owned running task.
        let beat = ok_payload(&call(&registry, "kanban_heartbeat", json!({})).await);
        assert_eq!(beat["task_id"], json!(tid));

        // Scope: mutating another task refuses by name.
        let scoped = call(
            &registry,
            "kanban_complete",
            json!({"task_id": other, "summary": "nope"}),
        )
        .await;
        assert!(err_text(&scoped).contains("scoped to task"), "{scoped}");

        // Complete own task without task_id: run id threads through
        // the live-claim fence.
        let done = ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"summary": "finished by owner"}),
            )
            .await,
        );
        assert_eq!(done["task_id"], json!(tid));

        // Unbound grant (no run id) fails closed on lifecycle tools.
        let tid2 = create_task(&registry, "Unbound task").await;
        *grant.lock().expect("grant") = Some(KanbanWorkerIdentity {
            task_id: tid2.clone(),
            run_id: None,
            claim_lock: None,
        });
        let unbound = call(
            &registry,
            "kanban_complete",
            json!({"summary": "should refuse"}),
        )
        .await;
        assert!(
            err_text(&unbound).contains("cannot resolve its run id"),
            "{unbound}"
        );
    }

    /// Every path under `root` with its file length and mtime, so a
    /// later snapshot proves nothing was created, removed, or written.
    fn tree_snapshot(root: &Path) -> Vec<(PathBuf, u64, Option<std::time::SystemTime>)> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("read_dir") {
                let entry = entry.expect("dir entry");
                let meta = std::fs::symlink_metadata(entry.path()).expect("metadata");
                if meta.is_dir() {
                    stack.push(entry.path());
                }
                out.push((entry.path(), meta.len(), meta.modified().ok()));
            }
        }
        out.sort();
        out
    }

    #[tokio::test]
    async fn worker_board_grant_isolated_from_profile_default() {
        let dir = TempDir::new().expect("tempdir");
        // Fixture 1: the worker profile's own default board, one task.
        let home = dir.path().join("profiles").join("worker-a");
        std::fs::create_dir_all(&home).expect("profile home");
        let default_tid = {
            let registry = HermesToolRegistry::new();
            registry
                .register_kanban_tools(&home)
                .expect("register default");
            create_task(&registry, "Default card").await
        };
        // Fixture 2: a named board with its own DB, one task.
        let board_dir = dir.path().join("kanban").join("boards").join("ops");
        std::fs::create_dir_all(&board_dir).expect("board dir");
        let ops_tid = {
            let registry = HermesToolRegistry::new();
            registry
                .register_kanban_tools(&board_dir)
                .expect("register ops");
            create_task(&registry, "Ops card").await
        };
        let grant = KanbanWorkerBoard {
            slug: "ops".to_string(),
            db_path: board_dir.join("kanban.db"),
            attachments_root: board_dir.join("attachments"),
        };
        let (run_id, claim_lock) = {
            let db = KanbanDb::open_existing(&grant.db_path).expect("open ops board");
            let claim = db
                .claim_task(
                    &ops_tid,
                    Some("ops-lock"),
                    900,
                    None,
                    hermes_kanban::now_unix(),
                )
                .expect("claim")
                .expect("claimed");
            (claim.run_id, claim.claim_lock)
        };
        let profile_before = tree_snapshot(&home);

        // A grant naming a board DB that does not exist is refused at
        // registration and creates nothing.
        let missing = KanbanWorkerBoard {
            slug: "ghost".to_string(),
            db_path: dir
                .path()
                .join("kanban")
                .join("boards")
                .join("ghost")
                .join("kanban.db"),
            attachments_root: dir.path().join("ghost-attachments"),
        };
        let refused = HermesToolRegistry::new().register_kanban_tools_for_worker_board(
            &home,
            &missing,
            Arc::new(|| None),
        );
        assert!(refused.is_err(), "missing board DB must refuse");
        assert!(!missing.db_path.parent().expect("parent").exists());

        let identity = KanbanWorkerIdentity {
            task_id: ops_tid.clone(),
            run_id: Some(run_id),
            claim_lock: Some(claim_lock),
        };
        let registry = HermesToolRegistry::new();
        registry
            .register_kanban_tools_for_worker_board(
                &home,
                &grant,
                Arc::new(move || Some(identity.clone())),
            )
            .expect("register bound");

        // Board omitted: the bound board's card (task defaults to the grant).
        let shown = ok_payload(&call(&registry, "kanban_show", json!({})).await);
        assert_eq!(shown["task"]["id"], json!(ops_tid));
        assert_eq!(shown["task"]["title"], json!("Ops card"));
        // Empty board is the bound board too; exact slug is allowed.
        for board in ["", "ops"] {
            let out = ok_payload(&call(&registry, "kanban_show", json!({"board": board})).await);
            assert_eq!(out["task"]["id"], json!(ops_tid), "board {board:?}");
        }
        // The list reads the grant DB only.
        let listed = ok_payload(&call(&registry, "kanban_list", json!({})).await);
        let ids: Vec<&str> = listed["tasks"]
            .as_array()
            .expect("tasks")
            .iter()
            .filter_map(|t| t["id"].as_str())
            .collect();
        assert_eq!(ids, vec![ops_tid.as_str()]);
        // The profile default card is not reachable through the grant.
        let foreign = call(&registry, "kanban_show", json!({"task_id": default_tid})).await;
        assert!(err_text(&foreign).contains(&default_tid), "{foreign}");

        // Stamps land on the grant board's card.
        ok_payload(
            &call(
                &registry,
                "kanban_comment",
                json!({"task_id": ops_tid, "body": "bound note"}),
            )
            .await,
        );
        let beat = ok_payload(&call(&registry, "kanban_heartbeat", json!({"board": "ops"})).await);
        assert_eq!(beat["task_id"], json!(ops_tid));
        // Artifacts land under the grant's attachment root.
        let attached = ok_payload(
            &call(
                &registry,
                "kanban_attach",
                json!({"filename": "note.txt", "content_base64": "aGVsbG8="}),
            )
            .await,
        );
        assert_eq!(attached["task_id"], json!(ops_tid));
        let atts = ok_payload(&call(&registry, "kanban_attachments", json!({})).await);
        let stored = atts["attachments"][0]["stored_path"]
            .as_str()
            .expect("stored_path")
            .to_string();
        assert!(
            Path::new(&stored).starts_with(&grant.attachments_root),
            "{stored}"
        );
        assert_eq!(std::fs::read(&stored).expect("blob"), b"hello");

        // Any other slug — including the profile's "default" — is
        // refused by name on every tool, with no state change.
        for (tool, args) in [
            ("kanban_show", json!({"board": "default"})),
            ("kanban_show", json!({"board": "other"})),
            ("kanban_show", json!({"board": "Ops"})),
            ("kanban_list", json!({"board": "other"})),
            (
                "kanban_comment",
                json!({"task_id": ops_tid, "body": "x", "board": "other"}),
            ),
            (
                "kanban_create",
                json!({"title": "x", "assignee": "worker-a", "board": "default"}),
            ),
            ("kanban_heartbeat", json!({"board": "other"})),
            ("kanban_attachments", json!({"board": "other"})),
        ] {
            let refused = call(&registry, tool, args.clone()).await;
            let text = err_text(&refused);
            assert!(
                text.contains("is not available") && text.contains("\"ops\""),
                "{tool} {args}: {text}"
            );
        }

        let ops_db = KanbanDb::open_existing(&grant.db_path).expect("reopen ops");
        let ops_comments = ops_db.list_comments(&ops_tid).expect("ops comments");
        assert_eq!(ops_comments.len(), 1);
        assert_eq!(ops_comments[0].body, "bound note");
        assert_eq!(ops_db.list_tasks(None, None).expect("ops tasks").len(), 1);

        // The profile default board is untouched and no path appeared
        // under the profile home.
        drop(registry);
        assert_eq!(tree_snapshot(&home), profile_before);
        let default_db = KanbanDb::open_existing(&home.join("kanban.db")).expect("default db");
        let default_tasks = default_db.list_tasks(None, None).expect("default tasks");
        assert_eq!(default_tasks.len(), 1);
        assert_eq!(default_tasks[0].id, default_tid);
        assert!(
            default_db
                .list_comments(&default_tid)
                .expect("default comments")
                .is_empty()
        );
    }

    #[tokio::test]
    async fn project_create_resolves_profile_projects_db() {
        let (_dir, home, registry) = setup();
        let repo = home.join("repo");
        std::fs::create_dir_all(&repo).expect("repo dir");
        let seed = format!(
            "CREATE TABLE projects (id TEXT PRIMARY KEY, slug TEXT NOT NULL, \
             primary_path TEXT); INSERT INTO projects VALUES ('proj-1', 'demo', '{}');",
            repo.display()
        );
        let status = std::process::Command::new("sqlite3")
            .arg(home.join("projects.db"))
            .arg(seed)
            .status()
            .expect("sqlite3 CLI required to seed projects.db in tests");
        assert!(status.success(), "sqlite3 seed failed: {status}");

        let created = ok_payload(
            &call(
                &registry,
                "kanban_create",
                json!({"title": "Projected", "assignee": "worker-a", "project": "demo"}),
            )
            .await,
        );
        assert_eq!(created["project_id"], json!("proj-1"));
        assert_eq!(created["workspace_kind"], json!("worktree"));
        assert!(
            created["workspace_path"]
                .as_str()
                .expect("workspace_path")
                .contains("/.worktrees/"),
            "{created}"
        );
    }

    /// Claim `tid` for a fresh run with a live worker pid; returns
    /// (run_id, claim_lock).
    fn claim_live(home: &Path, tid: &str, lock: &str, ttl: i64, now: i64) -> (i64, String) {
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
        let claim = db
            .claim_task(tid, Some(lock), ttl, None, now)
            .expect("claim")
            .expect("claimed");
        assert!(
            db.record_worker_pid(tid, Some(claim.run_id), Some(lock), 4242)
                .expect("record pid")
        );
        (claim.run_id, claim.claim_lock)
    }

    #[tokio::test]
    async fn stale_worker_cannot_complete_or_block_replacement_claim() {
        let dir = TempDir::new().expect("tempdir");
        let home = dir.path().join("profiles").join("worker-a");
        std::fs::create_dir_all(&home).expect("profile home");
        let grant: Arc<std::sync::Mutex<Option<KanbanWorkerIdentity>>> =
            Arc::new(std::sync::Mutex::new(None));
        let registry = HermesToolRegistry::new();
        {
            let grant = grant.clone();
            registry
                .register_kanban_tools_with_identity(
                    &home,
                    Arc::new(move || grant.lock().expect("grant").clone()),
                )
                .expect("register");
        }
        let tid = create_task(&registry, "Taken over task").await;
        let now = hermes_kanban::now_unix();
        // First worker claims (short lease), then the lease expires
        // and a replacement worker claims the same task.
        let (stale_run, _stale_lock) = claim_live(&home, &tid, "lock-stale", 1, now);
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let reclaimed = db
                .release_expired_leases(2, now + 10)
                .expect("release expired");
            assert!(reclaimed.contains(&tid), "{reclaimed:?}");
        }
        let (live_run, live_lock) = claim_live(&home, &tid, "lock-live", 900, now + 10);

        // The stale worker (previous run id) is refused everywhere.
        *grant.lock().expect("grant") = Some(KanbanWorkerIdentity {
            task_id: tid.clone(),
            run_id: Some(stale_run),
            claim_lock: Some("lock-stale".to_string()),
        });
        let completed = call(
            &registry,
            "kanban_complete",
            json!({"summary": "stale finish"}),
        )
        .await;
        // Refused by name: the stale run id does not match the
        // replacement's live claim, so the tools surface the
        // live-claim fence (the kernel previously CAS-missed into
        // a generic "could not complete" carrying the reclaim note).
        assert!(err_text(&completed).contains("live claim"), "{completed}");
        let blocked = call(
            &registry,
            "kanban_block",
            json!({"reason": "stale block", "kind": "needs_input"}),
        )
        .await;
        assert!(err_text(&blocked).contains("live claim"), "{blocked}");
        let forced = call(
            &registry,
            "kanban_complete",
            json!({"summary": "stale forced", "force": true}),
        )
        .await;
        assert!(
            err_text(&forced).contains("force is an operator"),
            "{forced}"
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let task = db.get_task(&tid).expect("get").expect("present");
            assert_eq!(task.status.as_str(), "running");
            assert_eq!(task.current_run_id, Some(live_run));
        }

        // Heartbeat without claim-lock proof fails closed.
        *grant.lock().expect("grant") = Some(KanbanWorkerIdentity {
            task_id: tid.clone(),
            run_id: Some(live_run),
            claim_lock: None,
        });
        let beat = call(&registry, "kanban_heartbeat", json!({})).await;
        assert!(
            err_text(&beat).contains("cannot prove it still owns"),
            "{beat}"
        );

        // The replacement worker completes its own live claim.
        *grant.lock().expect("grant") = Some(KanbanWorkerIdentity {
            task_id: tid.clone(),
            run_id: Some(live_run),
            claim_lock: Some(live_lock),
        });
        let done = ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"summary": "replacement finished"}),
            )
            .await,
        );
        assert_eq!(done["task_id"], json!(tid));
    }

    #[tokio::test]
    async fn operator_force_is_explicit_for_live_claim_block_and_complete() {
        let (_dir, home, registry) = setup();
        let now = hermes_kanban::now_unix();

        // Block: silent None refuses a live claim; force=true is the
        // explicit, audited operator override.
        let tid = create_task(&registry, "Operator blocked").await;
        let (run_id, _lock) = claim_live(&home, &tid, "lock-op", 900, now);
        let refused = call(
            &registry,
            "kanban_block",
            json!({"task_id": tid, "reason": "stop", "kind": "needs_input"}),
        )
        .await;
        assert!(err_text(&refused).contains("live claim"), "{refused}");
        ok_payload(
            &call(
                &registry,
                "kanban_block",
                json!({"task_id": tid, "reason": "stop", "kind": "needs_input", "force": true}),
            )
            .await,
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let task = db.get_task(&tid).expect("get").expect("present");
            assert_eq!(task.status.as_str(), "blocked");
            let payloads: Vec<String> = db
                .list_events(&tid)
                .expect("events")
                .into_iter()
                .filter(|e| e.kind == "blocked")
                .filter_map(|e| e.payload)
                .collect();
            assert!(
                payloads
                    .iter()
                    .any(|p| p.contains("operator_force") && p.contains(&run_id.to_string())),
                "{payloads:?}"
            );
        }

        // Complete: same explicit-force shape.
        let tid2 = create_task(&registry, "Operator completed").await;
        claim_live(&home, &tid2, "lock-op2", 900, now);
        let refused = call(
            &registry,
            "kanban_complete",
            json!({"task_id": tid2, "summary": "operator finish"}),
        )
        .await;
        assert!(err_text(&refused).contains("live claim"), "{refused}");
        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid2, "summary": "operator finish", "force": true}),
            )
            .await,
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            assert_eq!(
                db.get_task(&tid2)
                    .expect("get")
                    .expect("present")
                    .status
                    .as_str(),
                "done"
            );
        }
    }

    #[tokio::test]
    async fn handoff_artifacts_copied_durably_missing_refuses_without_state_change() {
        let (_dir, home, registry) = setup();
        let scratch_dir = TempDir::new().expect("scratch");
        let scratch = scratch_dir.path().join("report.txt");
        std::fs::write(&scratch, b"deliverable-bytes").expect("scratch write");

        // Missing artifact: named refusal, no state change.
        let tid = create_task(&registry, "Artifact task").await;
        let missing = scratch_dir.path().join("nope.txt");
        let refused = call(
            &registry,
            "kanban_complete",
            json!({"task_id": tid, "summary": "done", "artifacts": [missing.to_string_lossy()]}),
        )
        .await;
        assert!(
            err_text(&refused).contains("could not preserve"),
            "{refused}"
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let task = db.get_task(&tid).expect("get").expect("present");
            assert_ne!(task.status.as_str(), "done", "state must not change");
            assert!(
                db.list_attachments(&tid).expect("attachments").is_empty(),
                "refused handoff must not register artifacts"
            );
        }

        // Existing scratch artifact: copied into the durable store
        // before completion, so deleting the scratch keeps the bytes.
        let done = ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid, "summary": "done", "artifacts": [scratch.to_string_lossy()]}),
            )
            .await,
        );
        assert_eq!(done["task_id"], json!(tid));
        let durable_dir = home.join("kanban").join("attachments").join(&tid);
        let durable = durable_dir.join("report.txt");
        assert_eq!(
            std::fs::read(&durable).expect("durable copy"),
            b"deliverable-bytes"
        );
        std::fs::remove_file(&scratch).expect("remove scratch");
        assert_eq!(
            std::fs::read(&durable).expect("copy survives scratch cleanup"),
            b"deliverable-bytes"
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let atts = db.list_attachments(&tid).expect("attachments");
            assert_eq!(atts.len(), 1);
            assert_eq!(atts[0].filename, "report.txt");
        }

        // Dry-run validates artifacts without copying anything.
        let tid2 = create_task(&registry, "Dry artifact task").await;
        let scratch2 = scratch_dir.path().join("dry.txt");
        std::fs::write(&scratch2, b"dry-bytes").expect("scratch2 write");
        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid2, "summary": "done", "artifacts": [scratch2.to_string_lossy()], "dry_run": true}),
            )
            .await,
        );
        assert!(
            !home
                .join("kanban")
                .join("attachments")
                .join(&tid2)
                .join("dry.txt")
                .exists(),
            "dry-run must not persist artifacts"
        );
    }

    #[tokio::test]
    async fn handoff_copies_uncommitted_store_blob_and_reuses_committed_copy() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Race two handoffs").await;
        let ctx = open_ctx(&KanbanToolConfig::new(&home), None).unwrap();
        let scratch = home.join("report.txt");
        std::fs::write(&scratch, b"report bytes").unwrap();
        let (first_paths, first_staged) = stage_handoff_artifacts(
            &ctx,
            "kanban_request_review",
            &tid,
            &[scratch.to_str().unwrap().to_owned()],
            true,
        )
        .unwrap();

        // The second handoff sees the published file before the first
        // handoff commits. The first can still roll its publication back.
        let (second_paths, second_staged) =
            stage_handoff_artifacts(&ctx, "kanban_request_review", &tid, &first_paths, true)
                .unwrap();
        assert_ne!(first_paths, second_paths);
        assert_eq!(second_staged.len(), 1);
        let second = &second_staged[0];
        ctx.db
            .store_attachment(
                &tid,
                &hermes_kanban::StoreAttachment {
                    filename: &second.filename,
                    stored_path: &second.stored_path,
                    content_type: None,
                    size: second.size,
                    uploaded_by: None,
                },
                ctx.now(),
            )
            .unwrap();
        let _ = cleanup_staged(&first_staged, "first handoff refused".into());
        assert!(!Path::new(&first_paths[0]).exists());
        assert_eq!(std::fs::read(&second.dest).unwrap(), b"report bytes");

        let (reused_paths, staged) =
            stage_handoff_artifacts(&ctx, "kanban_complete", &tid, &second_paths, true).unwrap();
        assert_eq!(reused_paths, second_paths);
        assert!(staged.is_empty());
    }

    #[tokio::test]
    async fn refused_handoff_leaves_no_attachment_rows_events_or_files() {
        // Phantom created_cards must refuse BEFORE any attachment
        // row/event/file persists. (Pre-fix, artifacts were copied
        // and registered before the created-card check, so the
        // zero-row/zero-file assertions below failed by construction.)
        let (_dir, home, registry) = setup();
        let scratch_dir = TempDir::new().expect("scratch");
        let scratch = scratch_dir.path().join("report.txt");
        std::fs::write(&scratch, b"deliverable-bytes").expect("scratch write");
        let tid = create_task(&registry, "Phantom handoff task").await;
        let refused = call(
            &registry,
            "kanban_complete",
            json!({
                "task_id": tid,
                "summary": "done",
                "artifacts": [scratch.to_string_lossy()],
                "created_cards": ["t_phantom_missing"],
            }),
        )
        .await;
        assert!(
            err_text(&refused).contains("created_cards do not exist"),
            "{refused}"
        );
        let durable = home
            .join("kanban")
            .join("attachments")
            .join(&tid)
            .join("report.txt");
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let task = db.get_task(&tid).expect("get").expect("present");
            assert_ne!(task.status.as_str(), "done", "state must not change");
            assert!(
                db.list_attachments(&tid).expect("attachments").is_empty(),
                "refused handoff must not register artifacts"
            );
            assert!(
                !db.list_events(&tid)
                    .expect("events")
                    .iter()
                    .any(|e| e.kind == "attached"),
                "refused handoff must not emit attached events"
            );
        }
        assert!(!durable.exists(), "refused handoff must not leave files");
        assert!(
            !durable.parent().unwrap().exists(),
            "created-card validation must precede artifact storage"
        );

        // Retry without the phantom card succeeds and registers once.
        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid, "summary": "done", "artifacts": [scratch.to_string_lossy()]}),
            )
            .await,
        );
        assert_eq!(
            std::fs::read(&durable).expect("durable copy"),
            b"deliverable-bytes"
        );

        // A lifecycle-CAS refusal (already terminal) likewise leaves
        // no new rows/files behind.
        let scratch2 = scratch_dir.path().join("second.txt");
        std::fs::write(&scratch2, b"second-bytes").expect("scratch2 write");
        let refused2 = call(
            &registry,
            "kanban_complete",
            json!({"task_id": tid, "summary": "again", "artifacts": [scratch2.to_string_lossy()]}),
        )
        .await;
        assert_eq!(
            refused2.get("is_error").and_then(Value::as_bool),
            Some(true),
            "{refused2}"
        );
        let durable2 = home
            .join("kanban")
            .join("attachments")
            .join(&tid)
            .join("second.txt");
        assert!(
            !durable2.exists(),
            "CAS-refused handoff must not leave files"
        );
        let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
        assert_eq!(db.list_attachments(&tid).expect("attachments").len(), 1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlinked_task_attachment_dir_refused() {
        // A per-task attachment dir symlinked outside the canonical
        // attachments root must refuse, not trust the target as the
        // store. (Pre-fix the canonical target became the trusted
        // root, so the copy landed outside and the row persisted.)
        let (_dir, home, registry) = setup();
        let outside = TempDir::new().expect("outside");
        let tid = create_task(&registry, "Symlink handoff task").await;
        let root = home.join("kanban").join("attachments");
        std::fs::create_dir_all(&root).expect("attachments root");
        std::os::unix::fs::symlink(outside.path(), root.join(&tid)).expect("symlink task dir");

        let scratch_dir = TempDir::new().expect("scratch");
        let scratch = scratch_dir.path().join("report.txt");
        std::fs::write(&scratch, b"deliverable-bytes").expect("scratch write");
        let refused = call(
            &registry,
            "kanban_complete",
            json!({"task_id": tid, "summary": "done", "artifacts": [scratch.to_string_lossy()]}),
        )
        .await;
        assert!(
            err_text(&refused).contains("symlink"),
            "refusal must name the symlink: {refused}"
        );
        assert!(
            !outside.path().join("report.txt").exists(),
            "nothing may be copied outside the store"
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let task = db.get_task(&tid).expect("get").expect("present");
            assert_ne!(task.status.as_str(), "done", "state must not change");
            assert!(db.list_attachments(&tid).expect("attachments").is_empty());
        }

        // Direct attach through the same symlinked dir refuses too.
        let refused_attach = call(
            &registry,
            "kanban_attach",
            json!({"task_id": tid, "filename": "x.txt", "content_base64": "aGk="}),
        )
        .await;
        assert!(
            err_text(&refused_attach).contains("symlink"),
            "attach refusal must name the symlink: {refused_attach}"
        );
        assert!(!outside.path().join("x.txt").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn handoff_preexisting_dest_never_overwritten_or_followed() {
        // Exclusive staging/publish: a pre-existing destination name
        // (regular file or dangling symlink planted at the chosen
        // name) must never be overwritten or followed — the copy
        // publishes under the next collision-free name instead and
        // the original entry is untouched. (Pre-fix the name was
        // picked by an existence probe and then written
        // non-exclusively, so a dangling symlink at the chosen name
        // was followed out of the store.)
        let (_dir, home, registry) = setup();
        let outside = TempDir::new().expect("outside");
        let scratch_dir = TempDir::new().expect("scratch");
        let scratch = scratch_dir.path().join("report.txt");
        std::fs::write(&scratch, b"deliverable-bytes").expect("scratch write");

        // Dangling symlink at the chosen destination name.
        let tid = create_task(&registry, "Preexisting symlink task").await;
        let durable_dir = home.join("kanban").join("attachments").join(&tid);
        std::fs::create_dir_all(&durable_dir).expect("durable dir");
        let victim = outside.path().join("victim.txt");
        std::os::unix::fs::symlink(&victim, durable_dir.join("report.txt"))
            .expect("plant dangling symlink");
        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid, "summary": "done", "artifacts": [scratch.to_string_lossy()]}),
            )
            .await,
        );
        assert!(
            !victim.exists(),
            "dangling symlink target must never be created/followed"
        );
        assert!(
            std::fs::symlink_metadata(durable_dir.join("report.txt"))
                .expect("planted symlink metadata")
                .file_type()
                .is_symlink(),
            "planted symlink must be untouched"
        );
        assert_eq!(
            std::fs::read(durable_dir.join("report (1).txt")).expect("published copy"),
            b"deliverable-bytes"
        );
        {
            let db = KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let atts = db.list_attachments(&tid).expect("attachments");
            assert_eq!(atts.len(), 1);
            assert_eq!(atts[0].filename, "report (1).txt");
        }

        // Pre-existing regular file at the chosen name: untouched,
        // copy lands under the next collision-free name.
        let tid2 = create_task(&registry, "Preexisting file task").await;
        let durable_dir2 = home.join("kanban").join("attachments").join(&tid2);
        std::fs::create_dir_all(&durable_dir2).expect("durable dir2");
        std::fs::write(durable_dir2.join("report.txt"), b"original-sentinel")
            .expect("sentinel write");
        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid2, "summary": "done", "artifacts": [scratch.to_string_lossy()]}),
            )
            .await,
        );
        assert_eq!(
            std::fs::read(durable_dir2.join("report.txt")).expect("sentinel reread"),
            b"original-sentinel",
            "pre-existing destination must be untouched"
        );
        assert_eq!(
            std::fs::read(durable_dir2.join("report (1).txt")).expect("published copy2"),
            b"deliverable-bytes"
        );

        // The direct attach path shares the exclusive-create rule.
        let tid3 = create_task(&registry, "Preexisting attach task").await;
        let durable_dir3 = home.join("kanban").join("attachments").join(&tid3);
        std::fs::create_dir_all(&durable_dir3).expect("durable dir3");
        let victim3 = outside.path().join("victim3.txt");
        std::os::unix::fs::symlink(&victim3, durable_dir3.join("x.txt"))
            .expect("plant dangling symlink3");
        ok_payload(
            &call(
                &registry,
                "kanban_attach",
                json!({"task_id": tid3, "filename": "x.txt", "content_base64": "aGk="}),
            )
            .await,
        );
        assert!(!victim3.exists(), "attach must not follow the symlink");
        assert_eq!(
            std::fs::read(durable_dir3.join("x (1).txt")).expect("attach copy"),
            b"hi"
        );
    }

    #[tokio::test]
    async fn staging_obstruction_refuses_handoff_and_direct_attach() {
        let (_dir, home, registry) = setup();
        let scratch_dir = TempDir::new().unwrap();
        let scratch = scratch_dir.path().join("report.txt");
        std::fs::write(&scratch, b"deliverable-bytes").unwrap();
        let tid = create_task(&registry, "Obstructed staging").await;
        let durable_dir = home.join("kanban").join("attachments").join(&tid);
        let staging = durable_dir.join(".staging");
        std::fs::create_dir_all(&durable_dir).unwrap();
        std::fs::write(&staging, b"existing entry").unwrap();

        let handoff = call(
            &registry,
            "kanban_complete",
            json!({"task_id": tid, "summary": "done", "artifacts": [scratch.to_string_lossy()]}),
        )
        .await;
        let attach = call(
            &registry,
            "kanban_attach",
            json!({"task_id": tid, "filename": "attachment.txt", "content_base64": "aGk="}),
        )
        .await;
        assert!(!err_text(&handoff).is_empty());
        assert!(!err_text(&attach).is_empty());
        assert_eq!(std::fs::read(&staging).unwrap(), b"existing entry");
        assert_eq!(std::fs::read_dir(&durable_dir).unwrap().count(), 1);
        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        assert_ne!(db.get_task(&tid).unwrap().unwrap().status, TaskStatus::Done);
        assert!(db.list_attachments(&tid).unwrap().is_empty());
    }

    #[tokio::test]
    async fn handoff_publishes_staging_sources_and_long_utf8_filenames() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Publish two artifacts").await;
        let durable = home.join("kanban/attachments").join(&tid);
        let staging = durable.join(".staging");
        std::fs::create_dir_all(&staging).unwrap();
        let in_staging = staging.join("staged.txt");
        std::fs::write(&in_staging, b"staged bytes").unwrap();
        let scratch = TempDir::new().unwrap();
        let long = format!("{}.txt", "🗎".repeat(61));
        let other = scratch.path().join(&long);
        std::fs::write(&other, b"long name bytes").unwrap();

        ok_payload(
            &call(
                &registry,
                "kanban_complete",
                json!({"task_id": tid, "summary": "done", "artifacts": [
                    in_staging.to_string_lossy(), other.to_string_lossy()
                ]}),
            )
            .await,
        );

        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        let attachments = db.list_attachments(&tid).unwrap();
        assert_eq!(attachments.len(), 2);
        assert_eq!(
            std::fs::read(durable.join("staged.txt")).unwrap(),
            b"staged bytes"
        );
        assert_eq!(
            std::fs::read(durable.join(long)).unwrap(),
            b"long name bytes"
        );
        for attachment in attachments {
            assert_eq!(
                Path::new(&attachment.stored_path).parent(),
                Some(durable.canonicalize().unwrap().as_path())
            );
        }
        assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 1);
        assert_eq!(std::fs::read(&in_staging).unwrap(), b"staged bytes");
    }

    #[tokio::test]
    async fn failed_second_artifact_rolls_back_the_first_publication() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Rollback first artifact").await;
        let durable = home.join("kanban/attachments").join(&tid);
        std::fs::create_dir_all(&durable).unwrap();
        std::fs::write(durable.join("first.txt"), b"keep existing").unwrap();
        let scratch = TempDir::new().unwrap();
        let first = scratch.path().join("first.txt");
        std::fs::write(&first, b"new bytes").unwrap();
        let missing = scratch.path().join("missing.txt");
        let refused = call(
            &registry,
            "kanban_complete",
            json!({"task_id": tid, "summary": "done", "artifacts": [
                first.to_string_lossy(), missing.to_string_lossy()
            ]}),
        )
        .await;
        assert!(!err_text(&refused).is_empty());
        assert_eq!(
            std::fs::read(durable.join("first.txt")).unwrap(),
            b"keep existing"
        );
        assert!(!durable.join("first (1).txt").exists());
        assert_eq!(
            std::fs::read_dir(durable.join(".staging")).unwrap().count(),
            0
        );

        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        assert_ne!(db.get_task(&tid).unwrap().unwrap().status, TaskStatus::Done);
        assert!(db.list_attachments(&tid).unwrap().is_empty());
        assert!(
            db.list_events(&tid)
                .unwrap()
                .iter()
                .all(|event| event.kind != "attached")
        );
    }

    #[tokio::test]
    async fn direct_attach_keeps_extension_and_collision_space_for_long_utf8_names() {
        let (_dir, home, registry) = setup();
        let tid = create_task(&registry, "Long attachment name").await;
        let filename = format!("{}.txt", "🗎".repeat(100));
        for content in ["b25l", "dHdv"] {
            ok_payload(
                &call(
                    &registry,
                    "kanban_attach",
                    json!({"task_id": tid, "filename": filename, "content_base64": content}),
                )
                .await,
            );
        }
        let db = KanbanDb::open(&home.join("kanban.db")).unwrap();
        let attachments = db.list_attachments(&tid).unwrap();
        assert_eq!(attachments.len(), 2);
        assert_ne!(attachments[0].stored_path, attachments[1].stored_path);
        assert!(attachments.iter().all(|att| att.filename.ends_with(".txt")));
        let mut bodies: Vec<_> = attachments
            .iter()
            .map(|att| std::fs::read(&att.stored_path).unwrap())
            .collect();
        bodies.sort();
        assert_eq!(bodies, [b"one".to_vec(), b"two".to_vec()]);
    }

    /// The board-root store (`store_kanban_artifact`) used by the
    /// dashboard: exact refusal texts before any filesystem change,
    /// single-segment task ids, symlinked root/child refusal, the
    /// caller's uploader, collision-safe publish, and cleanup of only
    /// the new blob when the row insert fails.
    #[test]
    fn board_root_attachment_store_refusals_and_publish() {
        let dir = TempDir::new().unwrap();
        let board = dir.path().join("boards").join("proj");
        std::fs::create_dir_all(&board).unwrap();
        let db = KanbanDb::open(&board.join("kanban.db")).unwrap();
        let task = db
            .create_task(
                &CreateTask {
                    title: "board artifact".into(),
                    ..Default::default()
                },
                1_700_000_000,
            )
            .unwrap();
        let root = board.join("attachments");
        let store = |root: &Path, tid: &str, name: &str, data: &[u8]| {
            crate::store_kanban_artifact(
                &db,
                root,
                tid,
                name,
                data,
                Some("text/plain"),
                "dashboard",
                1_700_000_001,
            )
        };

        let oversize = vec![0u8; KANBAN_ATTACHMENT_MAX_BYTES + 1];
        assert_eq!(
            store(&root, &task.id, "big.bin", &oversize).unwrap_err(),
            "attachment exceeds 25 MB limit"
        );
        assert_eq!(
            store(&root, &task.id, "dir/..", b"x").unwrap_err(),
            "invalid attachment filename"
        );
        for bad in ["", ".", "..", "a/b", "a\\b", "x/", "nul\0id"] {
            let refused = store(&root, bad, "ok.txt", b"x").unwrap_err();
            assert!(refused.contains("invalid task id"), "{bad:?}: {refused}");
        }
        assert!(
            !root.exists(),
            "refusals must precede any filesystem change"
        );

        let first = store(&root, &task.id, "notes.txt", b"one").unwrap();
        let second = store(&root, &task.id, "notes.txt", b"two").unwrap();
        let rows = db.list_attachments(&task.id).unwrap();
        assert_eq!(
            rows.iter().map(|r| r.id).collect::<Vec<_>>(),
            [first, second]
        );
        assert_eq!(rows[0].filename, "notes.txt");
        assert_eq!(rows[1].filename, "notes (1).txt");
        let canon_task_dir = root.canonicalize().unwrap().join(&task.id);
        for (row, body) in rows.iter().zip([b"one", b"two"]) {
            assert_eq!(row.uploaded_by.as_deref(), Some("dashboard"));
            assert_eq!(row.content_type.as_deref(), Some("text/plain"));
            assert_eq!(row.size, 3);
            assert_eq!(Path::new(&row.stored_path).parent(), Some(&*canon_task_dir));
            assert_eq!(std::fs::read(&row.stored_path).unwrap(), body);
        }

        // Row insert fails (unknown task): the planted file at the
        // chosen name is preserved and the new blob is removed.
        let orphan_dir = root.join("t_missing");
        std::fs::create_dir_all(&orphan_dir).unwrap();
        std::fs::write(orphan_dir.join("a.txt"), b"planted").unwrap();
        let refused = store(&root, "t_missing", "a.txt", b"new").unwrap_err();
        assert!(refused.contains("unknown task t_missing"), "{refused}");
        assert_eq!(std::fs::read(orphan_dir.join("a.txt")).unwrap(), b"planted");
        let mut left: Vec<_> = std::fs::read_dir(&orphan_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(left, [".staging", "a.txt"]);
        assert_eq!(
            std::fs::read_dir(orphan_dir.join(".staging"))
                .unwrap()
                .count(),
            0
        );

        #[cfg(unix)]
        {
            let outside = TempDir::new().unwrap();
            // Symlinked per-task dir.
            std::os::unix::fs::symlink(outside.path(), root.join("t_link")).unwrap();
            let refused = store(&root, "t_link", "x.txt", b"x").unwrap_err();
            assert!(refused.contains("symlink"), "{refused}");
            // Symlinked board attachments root.
            let other_board = dir.path().join("boards").join("linked");
            std::fs::create_dir_all(&other_board).unwrap();
            let linked_root = other_board.join("attachments");
            std::os::unix::fs::symlink(outside.path(), &linked_root).unwrap();
            let refused = store(&linked_root, &task.id, "x.txt", b"x").unwrap_err();
            assert!(refused.contains("symlink"), "{refused}");
            assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
        }
        assert_eq!(db.list_attachments(&task.id).unwrap().len(), 2);
    }

    #[test]
    fn growing_artifact_never_writes_more_than_its_validated_size() {
        let mut staged = Vec::new();
        let error = copy_attachment_bytes(&b"abcdef"[..], &mut staged, 3).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(staged, b"abc");
    }

    #[test]
    fn exclusive_publish_consumes_the_staging_name_and_keeps_occupied_destination() {
        use std::io::Write as _;
        let dir = TempDir::new().unwrap();
        let canonical = dir.path().canonicalize().unwrap();
        let staging = verified_staging_dir(&canonical).unwrap();
        let mut staged = tempfile::NamedTempFile::new_in(staging).unwrap();
        staged.write_all(b"new bytes").unwrap();
        staged.as_file().sync_all().unwrap();
        let old_path = staged.path().to_owned();
        std::fs::write(canonical.join("artifact.bin"), b"existing bytes").unwrap();
        let published =
            publish_staged_file(staged.into_temp_path(), &canonical, "artifact.bin").unwrap();
        assert!(!old_path.exists());
        assert_eq!(std::fs::read(published).unwrap(), b"new bytes");
        assert_eq!(
            std::fs::read(canonical.join("artifact.bin")).unwrap(),
            b"existing bytes"
        );
    }

    #[tokio::test]
    async fn empty_project_with_project_id_conflicts_by_name() {
        let (_dir, _home, registry) = setup();
        let conflict = call(
            &registry,
            "kanban_create",
            json!({"title": "Conflict", "assignee": "worker-a", "project": "", "project_id": "proj-1"}),
        )
        .await;
        assert!(
            err_text(&conflict).contains("conflicting project arguments"),
            "{conflict}"
        );

        // Empty project alone still means "no project" (upstream).
        let plain = ok_payload(
            &call(
                &registry,
                "kanban_create",
                json!({"title": "Plain", "assignee": "worker-a", "project": ""}),
            )
            .await,
        );
        assert_eq!(plain["project_id"], Value::Null);
    }
}
