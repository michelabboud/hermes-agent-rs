//! `hermes-kanban`: the kanban kernel + dispatcher for the Hermes
//! Rust port (Wave 4, package W4-F1).
//!
//! Owns exactly one caller-supplied `kanban.db` (constraint 1):
//! [`KanbanDb::open`] refuses `state.db`, `credentials.db`, `cron.db`,
//! and `metrics.db`, puts the file in WAL mode with a busy timeout,
//! and applies the schema idempotently (see [`schema`]). Tests use
//! throwaway `tempfile::TempDir` databases only.
//!
//! Kernel ([`kernel`]): `create_task`, CAS `claim_task` /
//! `claim_review_task` (`UPDATE ... WHERE status = expected`,
//! row-count checked), `heartbeat_claim` leases, `complete_task`
//! (empty-evidence, live-claim, and PR exact-head gates),
//! `record_failure` / `fail_task` breaker, typed `block_task` /
//! `unblock_task`, `schedule_task`, review handoffs,
//! `recompute_ready`, and `release_expired_leases` — ported from the
//! Python `kanban_db.py` semantics read for this wave.
//!
//! Dispatcher ([`dispatch`]): one tick recomputes readiness, reclaims
//! expired leases, then claims `ready` tasks up to a concurrency
//! bound and books each [`WorkerFn`] outcome into the six-way exit
//! classification (`done` / `failed` / `blocked` / `cancelled` /
//! `lease-expired` / `crashed`), with the Python budget treatments
//! for exit 75 (rate-limited, free) and 78 (terminal provider,
//! sticky force-trip). Two dispatchers racing on one file can never
//! double-claim: the claim CAS admits exactly one winner.
//!
//! PR exact-head rule: a task may record `pr_url` +
//! `pr_expected_head_sha` at creation; completion then requires the
//! observed head SHA to match the recorded SHA exactly (after
//! lowercase normalization), else [`KanbanError::PrHeadMismatch`]
//! refuses and the task state is unchanged. No network/GitHub
//! collection lives in this crate — the caller supplies the observed
//! head (the Python `collect_acceptance` HTTP evidence pass is a
//! separate seam, see unresolved notes in the wave report).
//!
//! Deliberate simplifications vs Python (flagged, not silent):
//! - No PID liveness/fingerprint verdicts: the live-claim fence keys
//!   on a recorded worker PID under an unexpired lease, and lease
//!   extension keys on a recorded PID + fresh heartbeat. This crate
//!   never spawns or signals workers.
//! - `Cancelled` books as a free requeue with a `cancelled` run
//!   outcome; Python has no cancelled worker outcome.
//! - Concurrent ticks are CAS-safe without Python's per-board
//!   dispatch lock / `skipped_locked` bucket (the daemon driver
//!   layers the flock + `skipped_locked` skip on top; this crate's
//!   `tick` itself takes no lock).
//! - Dispatcher caps ARE enforced from caller-resolved values:
//!   `kanban.max_spawn` maps onto [`Dispatcher::max_concurrency`];
//!   host `kanban.max_in_progress` and per-assignee
//!   `kanban.max_in_progress_per_profile` travel as [`TickCaps`]
//!   (the kernel never reads config; the host count from other
//!   boards is caller-supplied). The memory-derived default cap
//!   and memory-pressure guard remain caller policy. Dry-run
//!   ticks preview would-promote/reclaim/spawn with zero writes;
//!   kernel dry-run previews also exist for create/complete/
//!   block/promote.
//! - In-process workers book `done` through [`WorkerOutcome::Done`]
//!   instead of calling an upstream-style `kanban_complete` tool
//!   (none is registered in this build). The equivalent terminal
//!   gate is [`turn_satisfies_done_gate`]: never `Done` on a bare
//!   reply — the turn must have run tools.
//! - Comments, assign/edit/archive/delete/unlink/reclaim, triage
//!   specify, atomic decompose, swarm graph creation with its
//!   blackboard (`create_swarm` / `post_swarm_blackboard_update` /
//!   `latest_swarm_blackboard`), attachment metadata rows
//!   (`store_attachment`/`list_attachments` — blob storage stays the
//!   caller's), project-link resolution from a profile
//!   `projects.db` ([`resolve_project_link`], read-only; the
//!   kernel takes the resolved row, never reads config),
//!   `build_worker_context`, and notify subscriptions
//!   ([`notify`]: home subscribe/unsubscribe/list rows with
//!   create/link/decompose inheritance) are kernel-backed (see
//!   [`kernel`]); dashboard/CLI adapters, respawn guard,
//!   worker log trailers, and the `gh` PR-acceptance collector
//!   remain deferred.
//! - The tool-level [`kernel::KanbanDb::heartbeat_task`] keys on
//!   `running` status alone (no claim-lock proof); the claim-lock
//!   proof path is [`kernel::KanbanDb::heartbeat_claim`], which
//!   worker-identity tool wiring uses when a grant is present.

pub mod board_transfer;
pub mod dashboard_read;
pub mod db;
pub mod diagnostics;
pub mod dispatch;
pub mod error;
pub mod kernel;
pub mod notify;
pub mod schema;
pub mod types;

pub use dashboard_read::{BoardFilter, CardFacts, DiagnosticRows};
pub use db::{KanbanDb, now_unix, try_lock_board_open};
pub use diagnostics::{
    DiagConfig, DiagInput, Diagnostic, DiagnosticAction, DiagnosticEntry, TaskDiagnostics,
    compute_task_diagnostics, graph_and_liveness, project_diagnostic_entries, severity_at_or_above,
    warnings_summary,
};
pub use dispatch::{
    DONE_GATE_REFUSAL, Dispatcher, ExitClassification, RATE_LIMIT_EXIT_CODE, RawExit,
    TERMINAL_PROVIDER_EXIT_CODE, TickCaps, TickResult, WorkerContext, WorkerFn, WorkerOutcome,
    booked_exit_for_raw, classify_exit_code, classify_outcome, classify_worker_exit,
    turn_satisfies_done_gate,
};
pub use error::{KanbanError, KanbanResult};
pub use kernel::{
    BLOCK_RECURRENCE_LIMIT, CLAIM_HEARTBEAT_MAX_STALE_SECONDS, DEFAULT_CLAIM_TTL_SECONDS,
    DEFAULT_FAILURE_LIMIT, FAILURE_ERROR_CAP_CHARS, SWARM_BLACKBOARD_PREFIX, resolve_project_link,
    validate_completion_contract,
};
pub use notify::NotifySub;
pub use types::{
    BlockKind, Claim, CompleteOpts, CreateTask, DecomposedChild, DryBlockReport, DryCompleteReport,
    DryCreateReport, EditTask, FailureDisposition, KanbanWorkerIdentity, RecordFailure,
    ResolvedProject, ReviewHandoff, StoreAttachment, SwarmCreated, SwarmSpec, SwarmWorkerSpec,
    Task, TaskAttachment, TaskComment, TaskEvent, TaskRun, TaskStatus,
};
