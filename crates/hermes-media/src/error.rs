//! Typed errors for every media provider and sidecar path.
//!
//! Malformed provider payloads, missing binaries, and invalid arguments all
//! surface as a [`MediaError`]; nothing in this crate panics on bad input.

use std::path::PathBuf;

/// Foreign database file names this crate must refuse. `hermes-media` owns
/// no database at all, so any of these names appearing in a caller-supplied
/// path is a refusal (Hard Constraint 1: never open another component's DB).
pub const FOREIGN_DB_NAMES: [&str; 4] = ["state.db", "credentials.db", "cron.db", "metrics.db"];

/// Errors returned by media providers, sidecars, and path helpers.
#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    /// Caller argument failed validation (empty text, bad format, unsafe path).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// A response body did not match the expected provider shape.
    #[error("invalid response from {provider}: {detail}")]
    InvalidResponse {
        /// Provider that produced the malformed payload.
        provider: String,
        /// What was wrong with the payload.
        detail: String,
    },
    /// The HTTP layer returned a non-success status.
    #[error("provider {provider} returned HTTP {status}")]
    HttpStatus {
        /// Provider name.
        provider: String,
        /// HTTP status code.
        status: u16,
    },
    /// The transport itself failed (DNS, connect, TLS, timeout).
    #[error("transport error for {provider}: {detail}")]
    Transport {
        /// Provider name.
        provider: String,
        /// Underlying transport detail.
        detail: String,
    },
    /// A required sidecar binary (ffmpeg/ffprobe/piper) was not found.
    #[error("sidecar binary not found: {program}")]
    SidecarMissing {
        /// Program name or path that could not be spawned.
        program: String,
    },
    /// A sidecar exited non-zero or timed out.
    #[error("sidecar {program} failed ({detail})")]
    SidecarFailed {
        /// Program name.
        program: String,
        /// Exit detail (code or timeout), stderr capped where available.
        detail: String,
    },
    /// The requested operation is not supported by this provider.
    #[error("unsupported operation: {0}")]
    Unsupported(String),
    /// A path names another component's database file.
    #[error("refusing foreign database path: {0}")]
    ForeignDatabase(PathBuf),
    /// Local filesystem failure while materialising media bytes.
    #[error("io error: {0}")]
    Io(String),
}

impl MediaError {
    /// Build an `InvalidResponse` with less boilerplate.
    pub fn invalid_response(provider: &str, detail: impl Into<String>) -> Self {
        Self::InvalidResponse {
            provider: provider.to_string(),
            detail: detail.into(),
        }
    }
}

/// Result alias used across this crate.
pub type Result<T> = std::result::Result<T, MediaError>;

/// Refuse any path whose file name is a foreign component database.
///
/// `hermes-media` owns no DB. Callers pass caller-owned output/cache dirs;
/// if such a dir (or a file inside it) targets `state.db` and friends, the
/// operation is refused before any file is touched.
pub fn reject_foreign_db_path(path: &std::path::Path) -> Result<()> {
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && FOREIGN_DB_NAMES.contains(&name)
    {
        return Err(MediaError::ForeignDatabase(path.to_path_buf()));
    }
    Ok(())
}

/// Validate a provider name the way the Python base classes do: lowercase,
/// no spaces (hyphens allowed).
pub fn validate_provider_name(name: &str) -> Result<()> {
    let valid = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        && name.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
    if valid {
        Ok(())
    } else {
        Err(MediaError::InvalidArgument(format!(
            "provider name must be lowercase slug: {name:?}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn foreign_db_names_refused() {
        for name in FOREIGN_DB_NAMES {
            let p = Path::new("/tmp/profile").join(name);
            assert!(matches!(
                reject_foreign_db_path(&p),
                Err(MediaError::ForeignDatabase(_))
            ));
        }
        // Near-misses are not foreign DBs.
        assert!(reject_foreign_db_path(Path::new("/tmp/cache/generated/images")).is_ok());
        assert!(reject_foreign_db_path(Path::new("/tmp/my-state.db.bak")).is_ok());
        assert!(reject_foreign_db_path(Path::new("/tmp/STATE.DB")).is_ok());
    }

    #[test]
    fn provider_name_rules() {
        assert!(validate_provider_name("openai").is_ok());
        assert!(validate_provider_name("local-whisper_2").is_ok());
        assert!(validate_provider_name("").is_err());
        assert!(validate_provider_name("OpenAI").is_err());
        assert!(validate_provider_name("has space").is_err());
        assert!(validate_provider_name("9lives").is_err());
        assert!(validate_provider_name(&"a".repeat(65)).is_err());
    }
}
