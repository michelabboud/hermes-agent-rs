//! Typed errors for the voice pipeline. Malformed input (empty frames,
//! bad SDP, vendor rejects) is always a typed error, never a panic.

use thiserror::Error;

/// Errors surfaced by capture, VAD/wake/playback drivers, and the
/// GPT-Live SDP backend.
#[derive(Debug, Error)]
pub enum VoiceError {
    /// Caller passed an invalid argument (empty frame, zero rates, ...).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// Audio hardware or backend library unavailable (missing device,
    /// no default output, wake model failed to load, ...).
    #[error("audio backend unavailable: {0}")]
    BackendUnavailable(String),
    /// A live-session state transition was attempted from the wrong state.
    #[error("invalid session transition: {0}")]
    InvalidTransition(String),
    /// The GPT-Live vendor rejected session creation or the transport
    /// failed. `detail` is truncated vendor text (never credentials).
    #[error("live session error (status {status}): {detail}")]
    LiveSession {
        /// HTTP status, or 0 when the transport itself failed.
        status: u16,
        /// Truncated vendor/transport detail.
        detail: String,
    },
    /// Malformed SDP (offer or answer). `line` is the offending line
    /// content (empty for a missing required line).
    #[error("malformed SDP at line {line_no}: {reason} ({line:?})")]
    MalformedSdp {
        /// 1-based line number, or 0 when a required line is missing.
        line_no: usize,
        /// Why the line/document was rejected.
        reason: String,
        /// Offending line text.
        line: String,
    },
}

/// Convenience alias used across the crate.
pub type Result<T> = std::result::Result<T, VoiceError>;

impl VoiceError {
    /// Build a `MalformedSdp` error.
    pub fn malformed_sdp(
        line_no: usize,
        reason: impl Into<String>,
        line: impl Into<String>,
    ) -> Self {
        VoiceError::MalformedSdp {
            line_no,
            reason: reason.into(),
            line: line.into(),
        }
    }
}
