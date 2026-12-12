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
//! Deliberate Wave-2 reductions (documented at each site): no jobs.json
//! strangler import, no pending-slot/extra-fire machinery, no delivery-lane
//! zoo (one port call per fire; `local` is save-only), no startup recovery
//! sweeps beyond lease expiry, and recurring advancement happens at claim
//! time (at-most-once) instead of Python's completion-time re-anchor.

pub mod blueprint;
pub mod blueprint_catalog;
pub mod delegate;
pub mod error;
pub mod prompt_scan;
pub mod schedule;
pub mod scheduler;
pub mod store;
pub mod suggestion_catalog;
pub mod suggestions;

pub use blueprint::{
    AutomationBlueprint, BlueprintMatch, BlueprintSlot, BlueprintSpec, SlotKind, fill_blueprint,
    get_blueprint, humanize_schedule, list_blueprints, match_blueprint, platform_for_deliver,
};
pub use delegate::{DelegateRequest, DelegateResult, DelegateRunner, TurnFn};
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
pub use store::{
    Attempt, ClaimedJob, CronStore, DelegationRecord, DelegationState, Job, JobPatch, JobState,
    NewJob, WriterLockGuard, canonical_skill_names, cron_writer_lock_path,
    schedule_payload_fingerprint, try_acquire_writer_lock, validate_job_id,
};
pub use suggestions::{AcceptOutcome, JobSpec, SUGGESTIONS_FILE_NAME, Suggestion, SuggestionStore};
