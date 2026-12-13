//! Error taxonomy for `hermes-cron` (thiserror, library-style).

/// Result alias used across this crate.
pub type CronResult<T> = Result<T, CronError>;

/// Every failure this crate reports. SQL failures keep the rusqlite error;
/// validation failures name the offending input so callers can show it.
#[derive(Debug, thiserror::Error)]
pub enum CronError {
    /// Filesystem failure opening/creating the owned `cron.db` or its lock sidecar.
    #[error("cron store I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// SQLite failure against the owned `cron.db`.
    #[error("cron store SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// The application writer flock is currently held by another handle.
    #[error("invalid state for {0}: {1}")]
    WriterBusy(String, String),
    /// A schedule string/expression does not parse or is out of range.
    #[error("invalid schedule: {0}")]
    InvalidSchedule(String),
    /// A timezone name is not a resolvable IANA zone (Python `normalize_timezone` parity:
    /// a typo must never reach the tick loop).
    #[error("invalid timezone: {0}")]
    InvalidTimezone(String),
    /// No job/delegation with that id exists in the owned store.
    #[error("not found: {0}")]
    NotFound(String),
    /// The caller's claim token no longer owns the job (stale runner fence,
    /// Python `mark_job_run(expected_fire_owner=…)` parity).
    #[error("claim lost for job {0}")]
    ClaimLost(String),
    /// The record's current state forbids the requested transition.
    #[error("invalid state for {0}: {1}")]
    InvalidState(String, String),
    /// The owned suggestions file exists but does not parse. Surfaced as
    /// an error (never silently emptied/overwritten) so damage stays
    /// visible and the bytes on disk are preserved — deliberate
    /// deviation from upstream Python's warn-and-start-empty.
    #[error("corrupt suggestions file at {path}: {detail}")]
    CorruptSuggestions {
        path: std::path::PathBuf,
        detail: String,
    },
    /// A suggestion spec/record is invalid (bad source, missing title, ...).
    #[error("invalid suggestion: {0}")]
    InvalidSuggestion(String),
    /// Accept created the cron job, but marking the suggestion accepted
    /// afterwards failed to save; the message is user-facing and names
    /// the created job so the user can dismiss the stale suggestion
    /// instead of double-scheduling.
    #[error("{0}")]
    AcceptMarkFailed(String),
    /// Blueprint slot values failed validation (`fill_blueprint`).
    #[error("invalid blueprint values: {0}")]
    BlueprintFill(String),
}

impl CronError {
    /// The store may succeed once a competing writer gives up its lock.
    pub fn is_contention(&self) -> bool {
        match self {
            Self::WriterBusy(..) => true,
            Self::Sqlite(error) => matches!(
                error.sqlite_error_code(),
                Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
            ),
            _ => false,
        }
    }
}
