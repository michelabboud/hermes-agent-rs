//! Errors returned by the store holder and repository traits.

/// Error type for `hermes-store` open and (Wave 1) repository operations.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// Underlying SQLite failure.
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),

    /// Filesystem failure while opening the owned database or its lock file.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    /// A contracts-level failure propagated through a store boundary.
    #[error(transparent)]
    Contracts(#[from] hermes_contracts::ContractsError),

    /// The database carries a schema version newer than this build knows.
    /// Downgrading is unsupported (mirrors the Python store).
    #[error("unsupported schema version {found}: newer than this build")]
    UnsupportedVersion {
        /// Schema version found in `schema_version`.
        found: i64,
    },

    /// The single-writer mutex was poisoned by a panicked holder of the lock.
    #[error("writer lock poisoned")]
    LockPoisoned,

    /// Append refused: the session was ended by compression, so its
    /// transcript is closed to ordinary writes (Python
    /// `CompressionSessionClosedError`). The caller adopts the live tip or
    /// diverts the batch; nothing from the batch landed.
    #[error("session {session_id} is closed by compression; append refused")]
    CompressionClosed {
        /// Session whose append was refused.
        session_id: String,
    },

    /// `BEGIN IMMEDIATE` could not be acquired within the patience budget
    /// even after jittered retries (Python raises a locked OperationalError
    /// naming the sibling holder; the holder list is Wave 1+ diagnostics).
    #[error("database is locked: write waited {waited_s:.1}s without acquiring the write lock")]
    WriteBusy {
        /// Seconds spent retrying before giving up.
        waited_s: f64,
    },

    /// The database lock did not become exclusive within the legacy opener's patience budget.
    #[error(
        "store in use at {db_path}: shared or exclusive access is active (waited {waited_s:.1}s for exclusive access)"
    )]
    WriterLockHeld {
        /// Display path of the database whose writer lock is held.
        db_path: String,
        /// Retained for compatibility. Current opens leave it empty.
        holder_pid: Option<u32>,
        /// Retained for compatibility. Current opens leave it empty.
        holder_detail: String,
        /// Seconds spent retrying before giving up.
        waited_s: f64,
    },

    /// The requested access conflicts with a lock held on this store.
    #[error("store in use at {path}: {detail}")]
    StoreInUse {
        path: std::path::PathBuf,
        detail: &'static str,
    },

    /// Another process, or another task in this one, holds the conversation.
    #[error(
        "conversation {session_id} is busy: Hermes is already working on it, maybe in another window. Wait for that to finish, or fork the conversation to continue separately"
    )]
    ConversationBusy { session_id: String },

    /// The conversation moved on since the caller last saw it.
    #[error(
        "conversation {session_id} has changed since you last saw it, maybe in another window. Nothing was changed. Resume it to see the latest messages, then try again"
    )]
    ConversationChanged { session_id: String },

    /// A path changed identity during admission or while held open.
    #[error("{path} was replaced after validation; refusing to use it")]
    FileReplaced { path: std::path::PathBuf },

    /// Exclusive initialization could not make the store ready within the open budget.
    #[error("store setup incomplete at {path}: {detail}")]
    SetupIncomplete {
        path: std::path::PathBuf,
        detail: String,
    },
}

/// Result alias used across this crate.
pub type StoreResult<T> = Result<T, StoreError>;
