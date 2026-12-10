//! Shared error type for every contract in this crate.
//!
//! One taxonomy so agent, tools, gateway, cron, and store implementations can
//! propagate contract failures without inventing per-crate shapes. Boundary
//! crates map their backend errors into [`ContractsError::Backend`] (or a more
//! specific variant) at the trait edge.

/// Error returned by [`SessionPort`](crate::SessionPort),
/// [`ToolRegistry`](crate::ToolRegistry), and
/// [`DeliveryPort`](crate::DeliveryPort) implementations.
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
pub enum ContractsError {
    /// The named entity does not exist.
    #[error("not found: {kind} {id}")]
    NotFound {
        /// Entity kind, e.g. `"session"` or `"tool"`.
        kind: &'static str,
        /// Identifier that was looked up.
        id: String,
    },

    /// The operation conflicts with existing state (uniqueness, version, …).
    #[error("conflict: {0}")]
    Conflict(String),

    /// The caller supplied an invalid argument.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// A tool execution failed inside the tool itself (not dispatch plumbing).
    #[error("tool error ({tool}): {message}")]
    Tool {
        /// Name of the failing tool.
        tool: String,
        /// Tool-reported failure detail.
        message: String,
    },

    /// Outbound delivery failed; the message may or may not have been sent.
    #[error("delivery failed: {0}")]
    Delivery(String),

    /// The backing implementation (storage, transport, …) failed.
    #[error("backend error: {0}")]
    Backend(String),
}

/// Result alias used across the contracts.
pub type ContractsResult<T> = Result<T, ContractsError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_names() {
        assert_eq!(
            ContractsError::NotFound {
                kind: "session",
                id: "s1".into(),
            }
            .to_string(),
            "not found: session s1"
        );
        assert_eq!(
            ContractsError::Tool {
                tool: "file_read".into(),
                message: "boom".into(),
            }
            .to_string(),
            "tool error (file_read): boom"
        );
    }
}
