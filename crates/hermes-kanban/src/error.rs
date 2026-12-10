//! Typed errors for the kanban kernel.
//!
//! Malformed input always surfaces as one of these errors; the crate
//! never panics on bad rows, unknown statuses, or invalid arguments.

use std::path::PathBuf;

/// Error type for every `hermes-kanban` operation.
#[derive(Debug, thiserror::Error)]
pub enum KanbanError {
    /// Underlying SQLite failure.
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Filesystem failure while opening the owned database.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// The caller handed this crate another component's database.
    /// `hermes-kanban` owns only its supplied `kanban.db` path (hard
    /// constraint 1); `state.db`, `credentials.db`, `cron.db`, and
    /// `metrics.db` belong to `hermes-store`, `hermes-secrets`,
    /// `hermes-cron`, and `hermes-observe` respectively.
    #[error("refusing foreign database {path}: hermes-kanban owns only its kanban.db")]
    ForeignDatabase {
        /// The refused path.
        path: PathBuf,
    },

    /// The database carries a schema version newer than this build knows.
    #[error("unsupported kanban schema version {found}: newer than this build")]
    UnsupportedSchemaVersion {
        /// Schema version found in `kanban_meta`.
        found: i64,
    },

    /// Caller input failed validation (empty title, bad workspace kind,
    /// malformed completion contract or expected PR head SHA, ...).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A task row (possibly written by an outside writer) carries a
    /// status string this build does not know.
    #[error("unknown task status {0:?}")]
    InvalidStatus(String),

    /// `create_task` named a parent that does not exist.
    #[error("unknown parent task {parent_id}")]
    UnknownParent {
        /// The missing parent id.
        parent_id: String,
    },

    /// Completion attempted with no evidence: no substantive result,
    /// summary, or stored result, outside the exempt `review` status
    /// (mirrors Python `EmptyCompletionError`).
    #[error("task {task_id} has no completion evidence (result/summary empty)")]
    EmptyCompletion {
        /// Task whose completion was refused.
        task_id: String,
    },

    /// Completion/review handoff tried to clear a live worker's claim
    /// without `expected_run_id` proof or `force` (mirrors Python
    /// `LiveClaimError`).
    #[error("task {task_id} is running under a live claim; pass expected_run_id or force")]
    LiveClaim {
        /// Task under a live claim.
        task_id: String,
    },

    /// PR exact-head gate refused completion: the observed PR head SHA
    /// does not match the task's recorded expected SHA exactly, or no
    /// head was observed at all. Task state is unchanged.
    #[error("PR head mismatch for task {task_id}: expected {expected}, observed {actual:?}")]
    PrHeadMismatch {
        /// Task whose completion was refused.
        task_id: String,
        /// Recorded expected head SHA (lowercase, 40 hex).
        expected: String,
        /// Observed head SHA, or `None` when the caller supplied none
        /// (or a malformed one).
        actual: Option<String>,
    },

    /// The writer mutex was poisoned by a panicked holder of the lock.
    #[error("writer lock poisoned")]
    LockPoisoned,

    /// `BEGIN IMMEDIATE` could not be acquired within the patience
    /// budget even after retries.
    #[error("database is locked: write waited {waited_s:.1}s without acquiring the write lock")]
    WriteBusy {
        /// Seconds spent retrying before giving up.
        waited_s: f64,
    },
}

/// Result alias used across this crate.
pub type KanbanResult<T> = Result<T, KanbanError>;
