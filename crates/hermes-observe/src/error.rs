//! Errors returned by the observability helpers.

/// Error type for tracing setup, emitter appends, the metrics store,
/// and status collection.
#[derive(Debug, thiserror::Error)]
pub enum ObserveError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("json: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid profile name {profile:?}: {reason}")]
    InvalidProfile { profile: String, reason: String },

    #[error("invalid env filter {filter:?}: {reason}")]
    InvalidFilter { filter: String, reason: String },

    #[error("mutex poisoned: {what}")]
    LockPoisoned { what: String },
}

/// Result alias used across this crate.
pub type ObserveResult<T> = Result<T, ObserveError>;

/// Validate a profile name for use as a single path segment under the
/// logs directory. Grammar matches `hermes-home`'s `ProfileName`:
/// `^[a-z0-9][a-z0-9_-]{0,63}$`.
pub fn validate_profile_segment(profile: &str) -> ObserveResult<()> {
    let invalid = |reason: &str| ObserveError::InvalidProfile {
        profile: profile.to_owned(),
        reason: reason.to_owned(),
    };
    if profile.is_empty() {
        return Err(invalid("profile name must not be empty"));
    }
    if profile.len() > 64 {
        return Err(invalid("profile name exceeds 64 characters"));
    }
    if profile.contains('/') || profile.contains('\\') {
        return Err(invalid("profile name must not contain path separators"));
    }
    if profile == ".." || profile == "." {
        return Err(invalid("profile name must not be a traversal segment"));
    }
    let mut chars = profile.chars();
    let first = chars.next().expect("non-empty checked above");
    if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
        return Err(invalid("profile name must start with [a-z0-9]"));
    }
    if !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-') {
        return Err(invalid("profile name must match [a-z0-9_-]"));
    }
    Ok(())
}
