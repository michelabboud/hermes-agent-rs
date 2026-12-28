//! `hermes-security`: secret scanning/redaction, approval risk policy, and
//! an append-only audit log (Wave 2, package W2-C2).
//!
//! Ports the subset of Python `agent/redact.py` and `approval/` named in
//! the Wave-2 package (docs/slices 14 and 30):
//!
//! - [`scan`]: multi-pass [`SecretScanner`] over vendor-prefix tokens,
//!   PEM blocks, JWTs, URL credentials, assignments, CLI flags, and
//!   authorization headers. `redact_text` replaces each finding span with
//!   a `[REDACTED:<kind>]` marker and is idempotent.
//! - [`approval`]: pure command-risk classification (hardline floors,
//!   dangerous patterns, sudo-stdin guard) and the floor-ordered
//!   Allow/Deny/Ask decision. No interactive prompting lives here
//!   except behind the [`approval::ApprovalPrompt`] trait; the default
//!   [`approval::DenyPrompt`] always denies.
//! - [`audit`]: append-only JSONL writer at a caller-injected path
//!   (Python analog: `logs/dashboard-auth.log`). This crate owns **no**
//!   database file: it never opens `state.db`, `credentials.db`, or any
//!   sibling component's store. The audit file is the only file it writes,
//!   and only where the caller points it.
//! - [`credentials`]: the OS-keyring seam as a trait plus an in-memory
//!   implementation for tests. The real keyring backend is Wave 3+.

pub mod approval;
pub mod audit;
pub mod credentials;
pub mod scan;
pub mod tool_policy;

pub use approval::{
    ApprovalChoice, ApprovalDecision, ApprovalPolicy, ApprovalPrompt, ApprovalRequest,
    DENY_REASON_MAX_CHARS, DenyPrompt, OSASCRIPT_OPAQUE_REASON, OSASCRIPT_RISKY_REASON,
    RiskAssessment, RiskClass, StaticPrompt, classify_command, classify_python_source, decide,
    decide_python_source, deny_reason_of, glob_match, has_shell_operator, normalize_deny_reason,
    run_approval_gate, run_approval_gate_choice,
};
pub use audit::{AuditEntry, AuditError, AuditWriter, read_entries};
pub use credentials::{CredentialError, CredentialStore, InMemoryCredentialStore};
pub use scan::{RegexSecretScanner, ScanFinding, SecretScanner, mask_token};
