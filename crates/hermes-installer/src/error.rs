//! Typed installer errors. Malformed input is rejected with one of
//! these; nothing in this crate panics on bad input.

use std::path::PathBuf;

/// Every failure mode of the installer surface.
#[derive(Debug, thiserror::Error)]
pub enum InstallerError {
    /// A [`crate::units::ServiceSpec`] failed validation.
    #[error("invalid service spec: {0}")]
    InvalidSpec(String),
    /// A [`crate::dist::DistConfig`] failed validation.
    #[error("invalid dist config: {0}")]
    InvalidDistConfig(String),
    /// An [`crate::install::InstallPlan`] failed validation.
    #[error("invalid install plan: {0}")]
    InvalidPlan(String),
    /// The injected transport failed to fetch the bundle.
    #[error("transport error for {url}: {reason}")]
    Transport { url: String, reason: String },
    /// Downloaded bundle bytes do not match the expected sha256.
    #[error("sha256 mismatch: expected {expected}, got {actual}")]
    HashMismatch { expected: String, actual: String },
    /// The plan carries a signature but no verifier was configured.
    #[error("bundle signature present but no verifier configured")]
    MissingVerifier,
    /// Signature verification (seam or Ed25519) rejected the bundle.
    #[error("signature verification failed: {0}")]
    SignatureInvalid(String),
    /// The bundle archive itself is malformed or unsupported.
    #[error("invalid bundle: {0}")]
    InvalidBundle(String),
    /// A bundle entry path would escape the destination (zip-slip).
    #[error("unsafe bundle entry path: {0}")]
    UnsafePath(String),
    /// A bundle entry (or the whole bundle) exceeds a size cap.
    #[error("bundle entry {name} exceeds size cap ({size} bytes)")]
    EntryTooLarge { name: String, size: u64 },
    /// The bundle carries more entries than the entry cap allows.
    #[error("bundle has too many entries (limit {limit})")]
    TooManyEntries { limit: usize },
    /// The staged layout lacks a required directory (`bin/`, …).
    #[error("bundle layout missing required directory: {0}")]
    InvalidLayout(String),
    /// The backup path already exists; the swap refuses to clobber it.
    #[error("backup path already exists: {0}")]
    BackupExists(PathBuf),
    /// Rollback was requested but there is no backup to restore.
    #[error("no backup to roll back from: {0}")]
    NoBackup(PathBuf),
    /// The staged→target rename swap failed (rollback attempted).
    #[error("install swap failed: {reason}")]
    SwapFailed { reason: String },
    /// Restoring the previous layout failed.
    #[error("rollback failed: {reason}")]
    RollbackFailed { reason: String },
    /// Manifest build/parse/verify failure.
    #[error("manifest error: {0}")]
    Manifest(String),
    /// Writing the JSON install receipt failed.
    #[error("receipt write failed: {0}")]
    ReceiptWrite(String),
    /// Windows service registration failure (cfg(windows) surface).
    #[error("windows service error: {0}")]
    Windows(String),
    /// Underlying filesystem failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Underlying zip archive failure.
    #[error("zip error: {0}")]
    Zip(#[from] zip::result::ZipError),
}

/// Crate-local result alias.
pub type InstallerResult<T> = Result<T, InstallerError>;
