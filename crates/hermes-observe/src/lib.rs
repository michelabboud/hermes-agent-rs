//! Observability for the Hermes Rust port (Wave 2-F).
//!
//! Three pieces, each with its own injected filesystem root — this
//! crate never resolves `~/.hermes` itself and never opens a sibling
//! crate's database:
//!
//! - [`tracing_setup`]: tracing subscriber setup with per-profile
//!   file routing (`<logs>/<profile>/agent.log`), env filter from a
//!   string, and a [`RedactFn`](tracing_setup::RedactFn) hook in the
//!   formatting layer (identity by default; `hermes-security`
//!   redaction plugs in at integration).
//! - [`emitter`]: [`Emitter`](emitter::Emitter) trait (port of
//!   Python `agent/monitoring/emitter.py`) plus [`JsonlEmitter`],
//!   which appends one JSON line per event to its own file.
//! - [`metrics`]: owned `metrics.db` store for token/cost
//!   accounting. Pricing is consumed through the injected
//!   [`PricingOracle`](metrics::PricingOracle) trait (the pricing
//!   table itself is owned by `hermes-providers`).
//! - [`status`]: pure status/doctor data collection
//!   ([`collect_status`], [`doctor_checks`]); the CLI renders.
//! - [`status_report`]: dual-subsystem report (Wave 5 W5-E)
//!   combining the store snapshot above with a gateway-status
//!   trait behind one [`CombinedStatusReport`].

pub mod emitter;
pub mod error;
pub mod metrics;
pub mod status;
pub mod status_report;
pub mod tracing_setup;

pub use emitter::{Emitter, JsonlEmitter, NoopEmitter, ObservationEvent};
pub use error::{ObserveError, ObserveResult};
pub use metrics::{
    MetricsStore, ModelTotals, PricingOracle, RecordOutcome, SessionTotals, UsageInput,
    decimal_to_microusd, microusd_to_decimal,
};
pub use rust_decimal::Decimal;
pub use status::{DoctorCheck, StatusInputs, StatusSnapshot, collect_status, doctor_checks};
pub use status_report::{
    CombinedStatusReport, GatewayPlatformStatus, GatewayStatus, GatewayStatusReport,
    SnapshotStoreStatus, StoreStatus, StoreStatusReport, build_status_report,
};
pub use tracing_setup::{
    ClosureRedactor, IdentityRedactor, RedactFn, RedactingFormat, SharedFileWriter, SharedRedactor,
    TracingConfig, build_env_filter, default_redactor, format_log_record, init_tracing,
    open_profile_log_file, resolve_profile_log_dir, shared_redactor,
};
