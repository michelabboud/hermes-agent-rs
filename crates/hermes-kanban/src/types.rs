//! Domain types mirroring the Python kanban kernel (`kanban_db.py`):
//! task/run/event rows, statuses, block kinds, and caller specs.
//!
//! Two columns are Rust additions with no Python twin:
//! `tasks.pr_url` / `tasks.pr_expected_head_sha`, recording the linked
//! PR and the exact head SHA completion must observe (Python binds the
//! PR inside `completion_contract` plus worker-supplied metadata; the
//! exact-head rule itself is unchanged).

use serde::{Deserialize, Serialize};

/// Task lifecycle status. Stored as the exact Python strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskStatus {
    /// Needs specification before it can be scheduled.
    Triage,
    /// Waiting on parents (or parked behind them at creation).
    Todo,
    /// Dispatchable: parents done, dispatcher may claim it.
    Ready,
    /// Claimed by a worker under a lease.
    Running,
    /// Parked for a human (typed block) or by the failure breaker.
    Blocked,
    /// Implementer handed off; a reviewer run may claim it.
    Review,
    /// Completed successfully.
    Done,
    /// Archived (terminal, releases children like `done`).
    Archived,
    /// Parked until `scheduled_until` (epoch seconds).
    Scheduled,
}

impl TaskStatus {
    /// The stored string form (identical to Python).
    pub fn as_str(self) -> &'static str {
        match self {
            TaskStatus::Triage => "triage",
            TaskStatus::Todo => "todo",
            TaskStatus::Ready => "ready",
            TaskStatus::Running => "running",
            TaskStatus::Blocked => "blocked",
            TaskStatus::Review => "review",
            TaskStatus::Done => "done",
            TaskStatus::Archived => "archived",
            TaskStatus::Scheduled => "scheduled",
        }
    }

    /// Parse a stored string; `None` for an unknown status (callers map
    /// that to `KanbanError::InvalidStatus`, never a panic).
    pub fn from_db_str(s: &str) -> Option<Self> {
        Some(match s {
            "triage" => TaskStatus::Triage,
            "todo" => TaskStatus::Todo,
            "ready" => TaskStatus::Ready,
            "running" => TaskStatus::Running,
            "blocked" => TaskStatus::Blocked,
            "review" => TaskStatus::Review,
            "done" => TaskStatus::Done,
            "archived" => TaskStatus::Archived,
            "scheduled" => TaskStatus::Scheduled,
            _ => return None,
        })
    }

    /// Whether this status releases dependent children.
    pub fn is_terminal_for_parents(self) -> bool {
        matches!(self, TaskStatus::Done | TaskStatus::Archived)
    }
}

impl std::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed block reason (Python `VALID_BLOCK_KINDS`). `dependency` parks
/// in `todo` awaiting parents; the others park in `blocked` for a human.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockKind {
    /// Waiting on incomplete parents.
    Dependency,
    /// Needs human input; sticky until an explicit unblock.
    NeedsInput,
    /// Worker lacks the capability to proceed.
    Capability,
    /// Transient failure; still counts toward the block-loop breaker.
    Transient,
}

impl BlockKind {
    /// The stored string form (identical to Python).
    pub fn as_str(self) -> &'static str {
        match self {
            BlockKind::Dependency => "dependency",
            BlockKind::NeedsInput => "needs_input",
            BlockKind::Capability => "capability",
            BlockKind::Transient => "transient",
        }
    }

    /// Parse a stored string; `None` for an unknown kind.
    pub fn from_db_str(s: &str) -> Option<Self> {
        Some(match s {
            "dependency" => BlockKind::Dependency,
            "needs_input" => BlockKind::NeedsInput,
            "capability" => BlockKind::Capability,
            "transient" => BlockKind::Transient,
            _ => return None,
        })
    }
}

/// One `tasks` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    /// `t_<8hex>` id.
    pub id: String,
    pub title: String,
    pub body: Option<String>,
    pub assignee: Option<String>,
    pub status: TaskStatus,
    pub priority: i64,
    pub created_by: Option<String>,
    /// Epoch seconds.
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub completed_at: Option<i64>,
    /// `scratch` | `worktree` | `dir` (validated at create).
    pub workspace_kind: String,
    pub workspace_path: Option<String>,
    pub branch_name: Option<String>,
    pub project_id: Option<String>,
    pub claim_lock: Option<String>,
    /// Epoch-second lease expiry while `running`.
    pub claim_expires: Option<i64>,
    pub tenant: Option<String>,
    pub result: Option<String>,
    pub idempotency_key: Option<String>,
    /// Consecutive non-success attempts; breaker trips at the limit.
    pub consecutive_failures: i64,
    pub worker_pid: Option<i64>,
    pub worker_started_at: Option<i64>,
    /// Most recent failure excerpt (capped at 500 chars).
    pub last_failure_error: Option<String>,
    pub max_runtime_seconds: Option<i64>,
    pub last_heartbeat_at: Option<i64>,
    pub current_run_id: Option<i64>,
    pub skills: Option<Vec<String>>,
    pub model_override: Option<String>,
    pub provider_override: Option<String>,
    pub reasoning_effort: Option<String>,
    /// Per-task breaker override (`max_retries` > dispatcher > default 2).
    pub max_retries: Option<i64>,
    pub goal_mode: bool,
    pub goal_max_turns: Option<i64>,
    pub session_id: Option<String>,
    pub block_kind: Option<BlockKind>,
    /// Same-kind block -> unblock -> re-block count (limit 2 -> triage).
    pub block_recurrences: i64,
    /// `local-only` | `OWNER/REPO` | exact GitHub PR URL, when declared.
    pub completion_contract: Option<String>,
    /// Epoch-second wake deadline while `scheduled`.
    pub scheduled_until: Option<i64>,
    /// Linked PR URL (Rust addition; see module docs).
    pub pr_url: Option<String>,
    /// Expected PR head SHA completion must observe exactly (lowercase).
    pub pr_expected_head_sha: Option<String>,
}

/// One `task_runs` row: a single claim attempt, opened on claim and
/// closed on its terminal transition. `outcome` vocabulary mirrors
/// Python (`completed`, `blocked`, `crashed`, `timed_out`,
/// `spawn_failed`, `gave_up`, `reclaimed`, `rate_limited`, `stale`,
/// `review_requested`, `changes_requested`, `scheduled`) plus
/// `cancelled` for the dispatcher's free-requeue booking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskRun {
    pub id: i64,
    pub task_id: String,
    pub profile: Option<String>,
    pub step_key: Option<String>,
    /// Run status (`running` while open; defaults to the outcome after).
    pub status: String,
    pub claim_lock: Option<String>,
    pub claim_expires: Option<i64>,
    pub worker_pid: Option<i64>,
    pub worker_started_at: Option<i64>,
    pub max_runtime_seconds: Option<i64>,
    pub last_heartbeat_at: Option<i64>,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub outcome: Option<String>,
    pub summary: Option<String>,
    /// Raw JSON text of the run metadata, when present.
    pub metadata: Option<String>,
    pub error: Option<String>,
}

/// One `task_events` audit row. `payload` is raw JSON text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskEvent {
    pub id: i64,
    pub task_id: String,
    pub run_id: Option<i64>,
    pub kind: String,
    pub payload: Option<String>,
    pub created_at: i64,
}

/// Proof of a successful CAS claim: the opening run id and lease lock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    pub task_id: String,
    pub run_id: i64,
    pub claim_lock: String,
    /// Epoch-second lease expiry.
    pub claim_expires: i64,
    /// Status the claim transitioned from (`ready` or `review`).
    pub source_status: TaskStatus,
}

/// Caller-supplied creation spec (mirrors Python `create_task` kwargs,
/// minus project-link/workspace resolution, which stay unresolved).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CreateTask {
    pub title: String,
    pub body: Option<String>,
    pub assignee: Option<String>,
    pub created_by: Option<String>,
    /// `scratch` (default) | `worktree` | `dir`.
    pub workspace_kind: Option<String>,
    pub workspace_path: Option<String>,
    /// Only valid with `worktree`.
    pub branch_name: Option<String>,
    pub tenant: Option<String>,
    pub priority: i64,
    /// Parent task ids; every parent must exist.
    pub parents: Vec<String>,
    /// Force the `triage` initial status.
    pub triage: bool,
    /// Park in `blocked` initially (Python `initial_status="blocked"`).
    pub initial_blocked: bool,
    /// Existing non-archived task with this key is returned instead of
    /// inserting a duplicate.
    pub idempotency_key: Option<String>,
    pub max_runtime_seconds: Option<i64>,
    pub max_retries: Option<i64>,
    pub skills: Option<Vec<String>>,
    pub model_override: Option<String>,
    /// Requires `model_override` (Python rejects a bare provider).
    pub provider_override: Option<String>,
    pub reasoning_effort: Option<String>,
    pub goal_mode: bool,
    pub goal_max_turns: Option<i64>,
    pub session_id: Option<String>,
    /// `local-only` | `OWNER/REPO` | exact PR URL (validated).
    pub completion_contract: Option<String>,
    /// Linked PR URL for the exact-head gate.
    pub pr_url: Option<String>,
    /// Expected PR head SHA (40 hex; normalized to lowercase).
    /// Requires `pr_url`.
    pub pr_expected_head_sha: Option<String>,
}

/// Options for `complete_task`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompleteOpts {
    pub result: Option<String>,
    pub summary: Option<String>,
    /// Ownership proof for a live claim; must equal `current_run_id`.
    pub expected_run_id: Option<i64>,
    /// Explicit operator override of the live-claim fence.
    pub force: bool,
    /// Observed PR head SHA for the exact-head gate. Required (and
    /// must match exactly) when the task recorded an expected SHA.
    pub observed_pr_head_sha: Option<String>,
}

/// Parameters for `KanbanDb::record_failure` (Python
/// `_record_task_failure` kwargs).
#[derive(Debug, Clone, PartialEq)]
pub struct RecordFailure<'a> {
    /// Run being booked; `None` books without a run guard.
    pub run_id: Option<i64>,
    /// Failure text (stored capped at 500 chars).
    pub error: &'a str,
    /// Run outcome when the breaker does not trip.
    pub outcome: &'a str,
    /// Dispatcher failure limit (per-task `max_retries` wins).
    pub failure_limit: i64,
    /// Trip the breaker unconditionally (sticky `gave_up`).
    pub force_trip: bool,
}

/// Parameters for [`crate::KanbanDb::store_attachment`] (Python
/// `add_attachment` kwargs): the metadata half of a stored blob.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreAttachment<'a> {
    pub filename: &'a str,
    pub stored_path: &'a str,
    pub content_type: Option<&'a str>,
    pub size: i64,
    pub uploaded_by: Option<&'a str>,
}

/// Handoff parameters for `request_review_with_metadata` (Python
/// `request_review` kwargs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReviewHandoff<'a> {
    pub summary: Option<&'a str>,
    pub reviewer: Option<&'a str>,
    pub metadata: Option<&'a serde_json::Value>,
    pub expected_run_id: Option<i64>,
    pub force: bool,
}

/// One `task_comments` row (Python `Comment.from_row`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskComment {
    pub id: i64,
    pub task_id: String,
    pub author: String,
    pub body: String,
    /// Epoch seconds.
    pub created_at: i64,
}

/// One `task_attachments` row (Python `Attachment.from_row`): the
/// metadata half of a stored blob. The blob itself lives under the
/// per-task attachments dir; `stored_path` is its absolute path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskAttachment {
    pub id: i64,
    pub task_id: String,
    pub filename: String,
    pub stored_path: String,
    pub content_type: Option<String>,
    pub size: i64,
    pub uploaded_by: Option<String>,
    /// Epoch seconds.
    pub created_at: i64,
}

/// Field whitelist for `KanbanDb::edit_task` (Python `edit_task`):
/// `None` leaves the field untouched; `result` is accepted only on
/// `done` tasks (backfill), else the edit refuses with `Ok(false)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EditTask {
    pub title: Option<String>,
    pub body: Option<String>,
    pub priority: Option<i64>,
    pub result: Option<String>,
}

/// One fan-out child for `KanbanDb::decompose_triage_task`
/// (Python `decompose_triage_task` child dicts): `parents` are
/// indices into the same children list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DecomposedChild {
    pub title: String,
    pub body: Option<String>,
    pub assignee: Option<String>,
    pub parents: Vec<usize>,
}

/// Dispatcher-granted worker identity for one claimed task
/// (upstream `HERMES_KANBAN_TASK` / `HERMES_KANBAN_RUN_ID` /
/// `HERMES_KANBAN_CLAIM_LOCK`). The daemon driver owns this
/// grant; tool registration carries it as an explicit resolver
/// value, never as a process-environment read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KanbanWorkerIdentity {
    pub task_id: String,
    pub run_id: Option<i64>,
    pub claim_lock: Option<String>,
}

/// A project row resolved by the caller from the profile's
/// `projects.db` (upstream `_resolve_project_link`): canonical id,
/// slug, and primary repo path when the project has one. The
/// kernel never reads `projects.db` itself; callers resolve via
/// [`crate::resolve_project_link`] and pass the result in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedProject {
    pub id: String,
    pub slug: String,
    pub primary_path: Option<String>,
}

/// Preview returned by a dry-run create (nothing persisted): the
/// idempotency winner when one already exists, plus the status and
/// workspace kind the real create would land.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DryCreateReport {
    pub existing_task_id: Option<String>,
    pub initial_status: TaskStatus,
    pub workspace_kind: String,
    pub project_id: Option<String>,
}

/// Preview returned by a dry-run complete (nothing persisted, no
/// audit events written — the real gate writes them, dry-run does
/// not). `reason` names the first refusing gate when
/// `would_complete` is false.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DryCompleteReport {
    pub would_complete: bool,
    pub reason: Option<String>,
    pub status: Option<TaskStatus>,
}

/// Preview returned by a dry-run block (nothing persisted):
/// whether the transition applies, the status it would land in,
/// and the effective kind after the `dependency` re-kind rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DryBlockReport {
    pub would_block: bool,
    pub reason: Option<String>,
    pub landed_status: Option<TaskStatus>,
    pub requested_kind: Option<BlockKind>,
    pub effective_kind: Option<BlockKind>,
}

/// One parallel worker in a swarm (upstream `SwarmWorkerSpec`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwarmWorkerSpec {
    pub profile: String,
    pub title: String,
    pub body: String,
    pub skills: Vec<String>,
    pub priority: i64,
    pub max_runtime_seconds: Option<i64>,
}

/// Creation spec for `KanbanDb::create_swarm` (upstream
/// `create_swarm` kwargs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmSpec {
    pub goal: String,
    pub workers: Vec<SwarmWorkerSpec>,
    pub verifier_assignee: String,
    pub synthesizer_assignee: String,
    pub root_title: Option<String>,
    pub verifier_title: String,
    pub synthesizer_title: String,
    pub tenant: Option<String>,
    pub created_by: String,
    pub workspace_kind: Option<String>,
    pub workspace_path: Option<String>,
    pub priority: i64,
    pub idempotency_key: Option<String>,
}

impl Default for SwarmSpec {
    fn default() -> Self {
        Self {
            goal: String::new(),
            workers: Vec::new(),
            verifier_assignee: String::new(),
            synthesizer_assignee: String::new(),
            root_title: None,
            verifier_title: "Verify swarm outputs".to_string(),
            synthesizer_title: "Synthesize swarm outputs".to_string(),
            tenant: None,
            created_by: "swarm-orchestrator".to_string(),
            workspace_kind: None,
            workspace_path: None,
            priority: 0,
            idempotency_key: None,
        }
    }
}

/// Ids produced by `KanbanDb::create_swarm` (upstream
/// `SwarmCreated`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmCreated {
    pub root_id: String,
    pub worker_ids: Vec<String>,
    pub verifier_id: String,
    pub synthesizer_id: String,
}

/// Whether a recorded failure requeued the task or tripped the breaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureDisposition {
    /// Claim released back to its retry phase (`ready`/`review`).
    Requeued,
    /// Breaker tripped: task parked in `blocked` with a `gave_up` event.
    Blocked,
    /// The run was no longer the task's current run; nothing changed.
    StaleRun,
}
