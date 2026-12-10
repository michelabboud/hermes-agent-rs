//! `hermes-evals`: the Wave 5 (W5-D) evals harness and snapshot
//! forensics for the Hermes Rust port.
//!
//! ## Battery protocol ([`protocol`], [`result`])
//!
//! A worker emits one line per scenario cell,
//! `RESULT_JSON:{scenario, status, duration_ms, detail}` (the
//! upstream `evals/browser_use` convention), freely interleaved
//! with human log lines. [`parse_worker_output`] recovers the
//! results, counts skipped log lines, and records malformed
//! result lines as [`ProtocolError`]s — never a panic.
//! [`ScenarioResult::to_result_line`] is the matching emitter.
//!
//! ## Scenarios ([`scenario`])
//!
//! Each scenario is a pure-ish function behind the [`Scenario`]
//! trait returning a [`ScenarioOutcome`]: postmortem diagnosis of
//! canned incident records, compaction of a canned transcript
//! through a [`CompressionSeam`] (production: the real
//! `hermes-context` compressor; tests may use fakes), and a wire
//! canary roundtripping canned payloads through the `hermes-llm`
//! normalized types.
//!
//! ## Orchestrator ([`orchestrator`])
//!
//! [`run_battery`] executes a battery sequentially or with a
//! bounded thread pool, stamps durations, aggregates counts into
//! a [`BatterySummary`], emits summary JSON, and maps the outcome
//! to an exit code (`0` all-pass, `1` any failure, `2` any
//! protocol error — protocol errors dominate).
//!
//! ## Forensics ([`forensics`]) — snapshot copies only
//!
//! [`extract_forensics`] opens an operator-provided snapshot
//! **copy** inside a caller-provided work directory — never a
//! live profile database — with SQLite read-only flags, and
//! extracts session/message counts plus per-session role
//! histograms. [`validate_snapshot_path`] refuses live names at
//! profile-home depth and any path inside a `.hermes` home.
//! [`copy_snapshot`] is a plain file copy with an explicit
//! operator warning: it never opens the source database, and the
//! operator must supply a consistent snapshot.

pub mod forensics;
pub mod orchestrator;
pub mod protocol;
pub mod result;
pub mod scenario;

pub use forensics::{
    ForensicsError, ForensicsReport, LIVE_DB_NAMES, NULL_ROLE, SessionForensics, copy_snapshot,
    extract_forensics, validate_snapshot_path,
};
pub use orchestrator::{
    BatteryConfig, BatterySummary, BatterySummaryDocument, EXIT_FAILURE, EXIT_OK,
    EXIT_PROTOCOL_ERROR, StatusCounts, run_battery,
};
pub use protocol::{ParseOutcome, ProtocolError, parse_worker_output};
pub use result::{RESULT_JSON_PREFIX, ScenarioResult, ScenarioStatus};
pub use scenario::{
    CANNED_PROVIDER_PAYLOAD, CompactionScenario, CompressionOutcome, CompressionSeam, Diagnosis,
    FnScenario, HermesContextCompressor, IncidentRecord, PostmortemScenario, Scenario,
    ScenarioOutcome, WireCanaryScenario, canned_incidents, canned_transcript, diagnose_incident,
    normalize_canned_payload, wire_canary_failures,
};

/// The default battery: postmortem + compaction (real
/// `hermes-context` seam) + wire canary. Fails only on invalid
/// compressor config (the defaults used here are valid).
pub fn default_battery()
-> Result<Vec<std::sync::Arc<dyn Scenario>>, hermes_context::CompressorConfigError> {
    Ok(vec![
        std::sync::Arc::new(PostmortemScenario::canned()) as std::sync::Arc<dyn Scenario>,
        std::sync::Arc::new(CompactionScenario::canned()?) as std::sync::Arc<dyn Scenario>,
        std::sync::Arc::new(WireCanaryScenario) as std::sync::Arc<dyn Scenario>,
    ])
}
