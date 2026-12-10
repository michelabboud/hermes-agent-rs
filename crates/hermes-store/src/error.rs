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
}

/// Result alias used across this crate.
pub type StoreResult<T> = Result<T, StoreError>;
