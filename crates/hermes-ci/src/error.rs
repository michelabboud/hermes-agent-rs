//! Error types for the CI tooling crate.

/// Errors returned by the classifier-adjacent helpers, guard scans,
/// and config renderers.
#[derive(Debug, thiserror::Error)]
pub enum CiError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("config field {field:?} must not be empty")]
    EmptyConfigField { field: &'static str },

    #[error("invalid advisory ignore id {id:?}")]
    InvalidAdvisoryId { id: String },
}

/// Result alias used across this crate.
pub type CiResult<T> = Result<T, CiError>;
