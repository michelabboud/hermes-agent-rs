//! Typed errors for the extensions crate. Malformed input always becomes a
//! typed error here, never a panic.

use std::fmt::Display;

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, ExtensionError>;

/// One error type across MCP host, sandbox, sidecar and hooks so callers
/// (and the integrator) match on a single enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtensionError {
    /// Caller asked for a server/tool/hook that does not exist.
    NotFound {
        /// What kind of thing was missing ("mcp server", "tool", ...).
        kind: &'static str,
        /// The missing name.
        id: String,
    },
    /// A server spec or manifest failed validation before any I/O.
    InvalidSpec(String),
    /// MCP transport/session failure (connect, list, call, closed).
    Mcp(String),
    /// Elicitation was declined/timed out; carries the recorded reason.
    ElicitationDeclined(String),
    /// Plugin manifest entry escapes the plugin root (traversal/symlink).
    ManifestEscape(String),
    /// Wasm module failed to compile or link.
    SandboxLoad(String),
    /// Plugin tried to use a host function outside the allowlist.
    HostDenied(String),
    /// Plugin trapped; `kind` classifies the trap, `message` is the cause.
    SandboxTrap {
        /// Trap classification.
        kind: TrapKind,
        /// Human-readable cause from the runtime.
        message: String,
    },
    /// Python sidecar process failed (spawn, IO, protocol, timeout).
    Sidecar(String),
    /// Hook dispatch input was malformed (unknown event, bad payload).
    Hook(String),
}

impl Display for ExtensionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExtensionError::NotFound { kind, id } => write!(f, "{kind} not found: {id}"),
            ExtensionError::InvalidSpec(msg) => write!(f, "invalid spec: {msg}"),
            ExtensionError::Mcp(msg) => write!(f, "mcp: {msg}"),
            ExtensionError::ElicitationDeclined(reason) => {
                write!(f, "elicitation declined: {reason}")
            }
            ExtensionError::ManifestEscape(msg) => write!(f, "plugin manifest escape: {msg}"),
            ExtensionError::SandboxLoad(msg) => write!(f, "sandbox load: {msg}"),
            ExtensionError::HostDenied(msg) => write!(f, "host function denied: {msg}"),
            ExtensionError::SandboxTrap { kind, message } => {
                write!(f, "sandbox trap ({kind:?}): {message}")
            }
            ExtensionError::Sidecar(msg) => write!(f, "plugin sidecar: {msg}"),
            ExtensionError::Hook(msg) => write!(f, "hook: {msg}"),
        }
    }
}

impl std::error::Error for ExtensionError {}

/// Classification of a wasm trap, distilled from `wasmtime::Trap` so callers
/// do not depend on runtime internals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapKind {
    /// Instruction fuel exhausted.
    OutOfFuel,
    /// Memory access or growth beyond the configured limit.
    MemoryLimit,
    /// Explicit `unreachable` in plugin code.
    Unreachable,
    /// Stack overflow.
    StackOverflow,
    /// Anything else (including host errors surfaced as traps).
    Other,
}
