//! Typed errors for the update pipeline. Malformed input is always a
//! typed error, never a panic.

use std::path::PathBuf;

/// File names this crate will never accept as (or inside) an update
/// directory: sibling-owned databases (hard constraint 1).
pub const FORBIDDEN_DB_NAMES: [&str; 5] = [
    "state.db",
    "credentials.db",
    "cron.db",
    "metrics.db",
    "kanban.db",
];

/// Result alias for this crate.
pub type UpdateResult<T> = Result<T, UpdateError>;

/// Errors from locking, receipts, recovery, fleet, git custody,
/// gix inspection, bundle extraction, and the maintenance seam.
#[derive(Debug, thiserror::Error)]
pub enum UpdateError {
    #[error("io error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("update directory {path} names a foreign database ({name})")]
    ForbiddenDbName { path: PathBuf, name: String },
    #[error("update directory {path} is invalid: {reason}")]
    InvalidDir { path: PathBuf, reason: String },
    #[error("update lock {lock_path} is held (pid={pid:?}, stale_suspected={stale_suspected})")]
    Locked {
        pid: Option<u32>,
        stale_suspected: bool,
        lock_path: PathBuf,
    },
    #[error("receipt data at {path} is malformed: {detail}")]
    MalformedData { path: PathBuf, detail: String },
    #[error("receipt at {path} is torn (truncated write?): {detail}")]
    TornReceipt { path: PathBuf, detail: String },
    #[error("version {input:?} is invalid: {reason}")]
    InvalidVersion { input: String, reason: String },
    #[error("refusing update: target version {target} is not newer than current {current}")]
    DowngradeRefused { current: String, target: String },
    #[error("git argument {arg:?} rejected: {reason}")]
    InvalidGitArg { arg: String, reason: String },
    #[error("git command failed: {detail}")]
    GitFailed { detail: String },
    #[error("repository inspection failed for {path}: {detail}")]
    RepoInspect { path: PathBuf, detail: String },
    #[error("zip entry {entry:?} rejected: {reason}")]
    ZipSlip { entry: String, reason: String },
    #[error("zip bundle exceeds limits: {detail}")]
    BundleTooLarge { detail: String },
    #[error("zip entry {entry:?} decompression failed: {detail}")]
    ZipEntry { entry: String, detail: String },
    #[error("snapshot copy {path} is outside the caller-provided work directory {work_root}")]
    OutsideWorkDir { path: PathBuf, work_root: PathBuf },
    #[error("snapshot copy {path} is not named state.db")]
    NotSnapshotName { path: PathBuf },
    #[error("refusing to touch live database under {root}: {path}")]
    LiveDbRefused { path: PathBuf, root: PathBuf },
    #[error("snapshot copy {path} does not exist")]
    SnapshotMissing { path: PathBuf },
    #[error("maintenance step failed for {path}: {detail}")]
    Maintenance { path: PathBuf, detail: String },
}

impl UpdateError {
    pub(crate) fn io(path: PathBuf, source: std::io::Error) -> Self {
        UpdateError::Io { path, source }
    }
}
