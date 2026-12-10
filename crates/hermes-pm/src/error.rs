//! Typed errors for hermes-pm. Malformed input yields an error,
//! never a panic.

use std::path::PathBuf;

/// Database file names owned by sibling crates. hermes-pm owns no
/// database at all (hard constraint 1); naming a pm home after one
/// of these is refused before anything is created.
pub const FORBIDDEN_DB_NAMES: [&str; 4] = ["state.db", "credentials.db", "cron.db", "metrics.db"];

/// Result alias for hermes-pm operations.
pub type PmResult<T> = Result<T, PmError>;

/// Every failure mode of the pm facade.
#[derive(Debug, thiserror::Error)]
pub enum PmError {
    /// Filesystem failure at `path`.
    #[error("io error at {path}: {source}")]
    Io {
        /// Path the operation targeted.
        path: PathBuf,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    /// The caller-supplied pm home is (or sits under) a foreign
    /// component's database file name. Refused outright.
    #[error("forbidden database name in pm home path {path}: hermes-pm owns no database")]
    ForbiddenDbName {
        /// Offending path.
        path: PathBuf,
    },
    /// The pm home path exists as a non-directory, or is otherwise
    /// unusable as a directory root.
    #[error("invalid pm home {path}: {reason}")]
    InvalidHome {
        /// Home path.
        path: PathBuf,
        /// Why it is invalid.
        reason: String,
    },
    /// A non-JSONL/JSON payload could not be (de)serialized.
    #[error("invalid data: {detail}")]
    InvalidData {
        /// Detail (serde message, no payload bytes echoed wholesale).
        detail: String,
    },
    /// Facts file interior line (not the tail) is unparsable.
    #[error("corrupt facts at line {line}: {detail}")]
    CorruptFacts {
        /// 1-based line number.
        line: usize,
        /// Parse detail.
        detail: String,
    },
    /// Declined-extras ledger exists but is damaged. Python parity:
    /// a damaged record raises, never reads as "none declined".
    #[error("corrupt declined-extras ledger: {detail}")]
    CorruptDeclined {
        /// Parse detail.
        detail: String,
    },
    /// A generation manifest exists but is unparsable/malformed.
    #[error("corrupt generation manifest for {id}: {detail}")]
    CorruptManifest {
        /// Generation id.
        id: String,
        /// Parse detail.
        detail: String,
    },
    /// Generation id is unknown (no such directory/manifest).
    #[error("unknown generation {id}")]
    GenerationNotFound {
        /// Generation id.
        id: String,
    },
    /// The generation already has a live lease holder.
    #[error("generation {id} is leased by another holder")]
    GenerationLeased {
        /// Leased generation id.
        id: String,
    },
    /// Generation id itself is malformed (path traversal shaped).
    #[error("invalid generation id {id:?}: {reason}")]
    InvalidGenerationId {
        /// Rejected id.
        id: String,
        /// Why it is invalid.
        reason: String,
    },
    /// The pm lock is held by another process (or this process via a
    /// second handle). `stale_suspected` is true when the recorded
    /// pid no longer names a live process: the OS flock is still
    /// authoritative, the flag only enriches diagnostics.
    #[error("pm lock held by pid {pid:?} (stale_suspected={stale_suspected}) at {lock_path}")]
    Locked {
        /// Recorded holder pid, when readable.
        pid: Option<u32>,
        /// True when the recorded holder looks dead.
        stale_suspected: bool,
        /// Lock file path.
        lock_path: PathBuf,
    },
    /// Extra name failed the allowlist shape check (injection guard).
    #[error("invalid extra name {name:?}: {reason}")]
    InvalidExtra {
        /// Rejected name.
        name: String,
        /// Why it is invalid.
        reason: String,
    },
    /// Package name for `--upgrade-package` failed its shape check.
    #[error("invalid package name {name:?}: {reason}")]
    InvalidPackageName {
        /// Rejected name.
        name: String,
        /// Why it is invalid.
        reason: String,
    },
    /// Extra is not in the catalog (pyproject optional-dependencies
    /// union the ANCHORS table). Install refuses unknown extras.
    #[error("unknown extra {name:?}: not in the extras catalog")]
    UnknownExtra {
        /// Requested extra.
        name: String,
    },
    /// A path argument for a uv template is not absolute, not UTF-8,
    /// or contains control characters / a leading dash.
    #[error("invalid path for {label} {path:?}: {reason}")]
    InvalidPath {
        /// Template slot label (e.g. "venv destination").
        label: &'static str,
        /// Rejected path rendering.
        path: String,
        /// Why it is invalid.
        reason: String,
    },
    /// The configured uv executable does not exist / cannot spawn.
    #[error("uv executable not found or not spawnable at {path}: {source}")]
    UvNotFound {
        /// Configured uv path.
        path: PathBuf,
        /// Spawn error.
        #[source]
        source: std::io::Error,
    },
    /// uv exited non-zero. Carries the exact argv (no shell string
    /// ever exists) and the stderr tail, mirroring Python's
    /// tail-600 reporting.
    #[error("uv {argv:?} exited {status}: {stderr_tail}")]
    UvFailed {
        /// Full argv including the uv executable.
        argv: Vec<String>,
        /// Exit status code (-1 when killed by a signal).
        status: i32,
        /// Last 600 chars of stderr (or stdout when stderr is empty).
        stderr_tail: String,
    },
}

impl PmError {
    /// Convenience constructor for path-carrying io errors.
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        PmError::Io {
            path: path.into(),
            source,
        }
    }
}
