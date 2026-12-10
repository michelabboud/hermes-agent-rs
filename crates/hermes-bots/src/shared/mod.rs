//! Desktop-shared pure modules ported from the TypeScript
//! `apps/shared/` tree: the pieces every Hermes front-end (desktop
//! Electron main/renderer, Ink TUI, web) must agree on byte-for-byte,
//! so they live outside any one surface.
//!
//! - [`backoff`]: reconnect backoff ladder + stable-open rule.
//! - [`backend_scope`]: multi-connection pool key derivation.
//! - [`liveness`]: gateway-socket liveness force-close policy.
//! - [`rebase`]: three-way UI-preferences write rebase.

pub mod backend_scope;
pub mod backoff;
pub mod liveness;
pub mod rebase;

pub use backend_scope::{
    LOCAL_CONNECTION_ID, backend_scope_key, backend_scope_prefix, registry_backend_scope_key,
};
pub use backoff::{
    DEFAULT_BASE_DELAY_MS, DEFAULT_CAP_MS, MAX_EXPONENT, RECONNECT_STABLE_OPEN_MS,
    ReconnectBackoffOptions, backoff_ceiling_ms, is_stable_open, reconnect_backoff_delay_ms,
};
pub use liveness::{
    LIVENESS_PROBE_FAILURE_STREAK, LIVENESS_PROBE_METHOD, LIVENESS_PROBE_TIMEOUT_MS,
    LIVENESS_REPROBE_DELAY_MS, LivenessForceCloseDecision, LivenessForceCloseReason,
    decide_liveness_force_close,
};
pub use rebase::{is_mergeable_json, rebase_write};
