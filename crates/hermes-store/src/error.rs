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

    /// Another process holds the exclusive writer lock for this database
    /// and did not release it within the patience budget. The lock file
    /// records the holder's PID when the holder wrote one; the holder
    /// detail names the identified process (PID, terminal, command)
    /// when one could be established.
    #[error(
        "another hermes process{} holds the writer lock for {db_path} (waited {waited_s:.1}s); close that session's terminal or send it SIGTERM to release the lock (SIGKILL only as a last resort), or use a different HERMES_HOME/profile for a concurrent session",
        holder_detail
    )]
    WriterLockHeld {
        /// Display path of the database whose writer lock is held.
        db_path: String,
        /// PID recorded in the lock file by the holder, if any.
        holder_pid: Option<u32>,
        /// Preformatted holder identification, e.g.
        /// ` (PID 1234, terminal /dev/pts/3, hermes …)`; empty when unknown.
        holder_detail: String,
        /// Seconds spent retrying before giving up.
        waited_s: f64,
    },

    /// Canonical (non-derived) data or the schema itself is corrupt —
    /// inconsistency that survives a derived-index rebuild, or a
    /// corrupt read during repair. Automatic repair covers derived
    /// data only; the operator restores from backup. Never a license
    /// to delete the database, replace a live file, or write
    /// `sqlite_schema` directly.
    #[error(
        "state database {path} has canonical corruption ({detail}); restore from a backup or recover manually — automatic repair covers derived indexes only"
    )]
    Corruption {
        /// Display path of the database holding the corruption.
        path: String,
        /// Table and operation classification plus the SQLite detail.
        detail: String,
    },
}

/// Result alias used across this crate.
pub type StoreResult<T> = Result<T, StoreError>;
