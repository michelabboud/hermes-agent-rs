//! `hermes-cron`: cron scheduling + delegation core (Wave 2 W2-H).
//!
//! Owns exactly one database file — the injected `cron.db` (jobs, attempts
//! ledger, delegations; owned-flock writer sidecar) — and no other store.
//! Tests use throwaway `TempDir` databases; no ports are bound anywhere.
//!
//! Surfaces:
//! - [`CronStore`]: jobs CRUD, CAS claim with token+lease (Python
//!   `claim_job_for_fire` parity), ledger-before-send attempt rows,
//!   owner-fenced finish, heartbeat, and delegation persistence.
//! - [`Scheduler`]: tokio interval ticker; `tick_once(now)` (clock
//!   injected) claims due jobs and delivers through the contracts
//!   [`hermes_contracts::DeliveryPort`] after the attempt row commits.
//! - [`schedule::Schedule`]: cron (croner over jiff wall clock; DST gap =
//!   skip-and-advance, fall-back folds tried in order), elapsed intervals,
//!   one-shots; grace/cadence/coalesce per Python `jobs.py`/`missed_runs.py`.
//! - [`DelegateRunner`]: background delegation registry — spawn a tokio
//!   task calling an injected [`TurnFn`], CAS lifecycle
//!   `pending -> running -> done|failed|cancelled`, per-delegation
//!   cancellation token. Agent wiring is Wave 3.
//!
//! Deliberate reductions (documented at each site): no jobs.json
//! strangler import, no pending-slot/extra-fire machinery, no startup
//! recovery sweeps beyond lease expiry, and recurring advancement
//! happens at claim time (at-most-once) instead of Python's
//! completion-time re-anchor. Delivery lanes go through the
//! [`delivery`] registry: `local` is save-only, `webhook` POSTs for
//! real behind an SSRF validator, and platform adapters are injected
//! by integration — an unregistered platform settles `failed`, never
//! a fake delivery. Script jobs execute confined to
//! `<home>/scripts/` ([`script_exec`]); DST spring-forward gap
//! occurrences skip-and-advance (documented in [`schedule`]).

pub mod blueprint;
pub mod blueprint_catalog;
pub mod delegate;
pub mod delivery;
pub mod error;
pub mod prompt_scan;
pub mod schedule;
pub mod scheduler;
pub mod script_exec;
pub mod store;
pub mod suggestion_catalog;
pub mod suggestions;

pub use blueprint::{
    AutomationBlueprint, BlueprintMatch, BlueprintSlot, BlueprintSpec, SlotKind, fill_blueprint,
    get_blueprint, humanize_schedule, list_blueprints, match_blueprint, platform_for_deliver,
};
pub use delegate::{DelegateRequest, DelegateResult, DelegateResumeSpec, DelegateRunner, TurnFn};
pub use delivery::{
    CronDelivery, CronDeliveryRegistry, UrlValidator, WEBHOOK_PLATFORM, WebhookDelivery,
    default_ssrf_validator,
};
pub use error::{CronError, CronResult};
pub use prompt_scan::{
    scan_assembled_cron_prompt, scan_cron_prompt, scan_cron_skill_assembled,
    strip_invisible_unicode,
};
pub use schedule::{Schedule, parse_duration_minutes, parse_schedule_str};
pub use scheduler::{
    AgentCronRunner, CRON_HEARTBEAT_INTERVAL_SECS, CronTurnPort, DueJob, ESTOP_SENTINEL_NAME,
    ManualRunOutcome, ManualRunRefusal, Scheduler, SettledTurn, TICK_INTERVAL_SECS, TickOutcome,
    TurnDueJob, TurnTickOutcome, cron_failure_evidence, estop_notice, is_silent_response,
};
pub use script_exec::{
    DEFAULT_SCRIPT_TIMEOUT_SECS, MAX_SCRIPT_OUTPUT_BYTES, ScriptOutcome, parse_wake_gate,
    redact_script_output, resolve_cron_interpreter, resolve_script_path, run_job_script,
    script_failure_summary, script_timeout_from_env,
};
pub use store::{
    Attempt, ClaimedJob, CronReader, CronStore, CronTurnOverrides, DelegationRecord,
    DelegationState, Job, JobPatch, JobState, NewJob, WriterLockGuard, canonical_skill_names,
    cron_writer_lock_path, schedule_payload_fingerprint, try_acquire_writer_lock, validate_job_id,
};
pub use suggestions::{AcceptOutcome, JobSpec, SUGGESTIONS_FILE_NAME, Suggestion, SuggestionStore};
