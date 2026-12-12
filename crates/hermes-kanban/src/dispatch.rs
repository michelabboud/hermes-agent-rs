//! Dispatcher tick and worker execution seam.
//!
//! One tick (`Dispatcher::tick`, Python `dispatch_once` core):
//! 1. `recompute_ready` (wake scheduled, promote parent-released).
//! 2. Reclaim expired leases through the failure breaker.
//! 3. `recompute_ready` again (reclaimed tasks become claimable).
//! 4. Claim `ready` tasks by CAS up to the concurrency bound
//!    (`max_concurrency` minus currently `running`), priority first.
//! 5. Run each claimed task through the [`WorkerFn`] seam OUTSIDE any
//!    transaction, then book its outcome:
//!    - `Done` -> `complete_task` (PR exact-head gate applies;
//!      a mismatch parks the card `blocked/needs_input` and counts
//!      in the tick's `pr_mismatch` bucket).
//!    - `Failed` exit 75 -> free requeue (`rate_limited` run outcome,
//!      no failure counted; Python `EX_TEMPFAIL`).
//!    - `Failed` exit 78 -> breaker force-trip, sticky `blocked`
//!      (Python `EX_CONFIG`, terminal provider).
//!    - `Failed` other / `Crashed` -> counted failure through the
//!      breaker (`failed`/`crashed` run outcomes).
//!    - `Blocked` -> typed `block_task`.
//!    - `Cancelled` -> free requeue with a `cancelled` run outcome
//!      (no failure counted). Python has no cancelled worker outcome;
//!      this is the closest booking (recorded in crate docs).
//!
//! Concurrency: two dispatchers racing on one file never double-claim
//! because step 4 is a CAS under `BEGIN IMMEDIATE` — the loser sees
//! `Ok(None)` and moves on. (Python additionally serializes whole
//! ticks with a per-board lock whose loser reports `skipped_locked`;
//! here the CAS makes concurrent ticks safe without it.)
//!
//! Honest limits vs Python `dispatch_once` (flagged, not silent):
//! - Caps are NOT enforced: Python's `max_spawn` / host
//!   `max_in_progress` / `max_in_progress_per_profile` caps and the
//!   memory-derived default cap have no counterpart here. The only
//!   bound is [`Dispatcher::max_concurrency`] (`running` + this
//!   tick's claims); callers needing a cap must bound
//!   `max_concurrency` themselves (the TUI caller uses 1).
//! - `dry_run` is NOT supported: there is no dry-run parameter and
//!   a tick always claims and books for real. Callers must not
//!   offer a dry-run flag they cannot honor.

use crate::db::KanbanDb;
use crate::error::KanbanResult;
use crate::kernel::{DEFAULT_CLAIM_TTL_SECONDS, DEFAULT_FAILURE_LIMIT};
use crate::types::{BlockKind, CompleteOpts, FailureDisposition, RecordFailure, TaskStatus};

/// Exit codes with special booking (Python `KANBAN_*_EXIT_CODE`).
pub const RATE_LIMIT_EXIT_CODE: i32 = 75;
/// See [`RATE_LIMIT_EXIT_CODE`].
pub const TERMINAL_PROVIDER_EXIT_CODE: i32 = 78;

/// What a worker run hands back to the dispatcher.
#[derive(Debug, Clone, PartialEq)]
pub enum WorkerOutcome {
    /// Terminal-tool completion (the only honest `done`).
    Done {
        result: Option<String>,
        summary: Option<String>,
        /// Observed PR head for the exact-head gate.
        observed_pr_head_sha: Option<String>,
    },
    /// Worker exited nonzero; `exit_code` carries the raw code when
    /// observed (75 = rate-limited free requeue, 78 = terminal).
    Failed {
        error: String,
        exit_code: Option<i32>,
    },
    /// Worker asked to block with a typed reason.
    Blocked { kind: BlockKind, reason: String },
    /// Worker/operator cancelled the attempt; free requeue.
    Cancelled { reason: String },
    /// Worker died abnormally (signaled, killed, protocol violation).
    Crashed {
        error: String,
        exit_code: Option<i32>,
        signal: Option<i32>,
    },
}

/// Everything a worker needs to run one claimed task. The claim is
/// already committed when this is built; the worker must not hold
/// database transactions open across `run`.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerContext {
    pub task_id: String,
    pub run_id: i64,
    pub claim_lock: String,
    pub claim_expires: i64,
    pub assignee: Option<String>,
    pub title: String,
    pub body: Option<String>,
    /// Consecutive failures before this attempt.
    pub attempt_failures: i64,
}

/// Worker execution seam. Implementations run ONE claimed task and
/// report its terminal outcome; the dispatcher owns all booking.
/// Closures qualify via the blanket impl below.
pub trait WorkerFn: Send + Sync {
    fn run(&self, ctx: &WorkerContext) -> WorkerOutcome;
}

impl<F> WorkerFn for F
where
    F: Fn(&WorkerContext) -> WorkerOutcome + Send + Sync,
{
    fn run(&self, ctx: &WorkerContext) -> WorkerOutcome {
        self(ctx)
    }
}

/// The six-way booked exit classification for one dispatched task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExitClassification {
    Done,
    Failed,
    Blocked,
    Cancelled,
    LeaseExpired,
    Crashed,
}

impl ExitClassification {
    /// Stored/run-outcome string for this classification.
    pub fn as_str(self) -> &'static str {
        match self {
            ExitClassification::Done => "completed",
            ExitClassification::Failed => "failed",
            ExitClassification::Blocked => "blocked",
            ExitClassification::Cancelled => "cancelled",
            ExitClassification::LeaseExpired => "reclaimed",
            ExitClassification::Crashed => "crashed",
        }
    }
}

/// Classify a worker outcome into the six-way booked exit. Note a
/// `Failed` outcome with exit 75/78 still classifies `Failed` here;
/// the *booking* differs (free requeue / force-trip), which
/// [`Dispatcher::tick`] applies. `LeaseExpired` never comes from an
/// outcome — it is produced by the reclaim phase.
pub fn classify_outcome(outcome: &WorkerOutcome) -> ExitClassification {
    match outcome {
        WorkerOutcome::Done { .. } => ExitClassification::Done,
        WorkerOutcome::Failed { .. } => ExitClassification::Failed,
        WorkerOutcome::Blocked { .. } => ExitClassification::Blocked,
        WorkerOutcome::Cancelled { .. } => ExitClassification::Cancelled,
        WorkerOutcome::Crashed { .. } => ExitClassification::Crashed,
    }
}

/// Raw worker-exit kinds (Python `_exit_code_kind` /
/// `_classify_worker_exit`), kept distinct from the booked exit
/// because budget treatment differs per kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawExit {
    /// Exit 0 while still `running`: protocol violation (the worker
    /// ended without a terminal tool call) — a counted crash with a
    /// bounded streak budget in Python (`clean_exit`).
    CleanExit,
    /// Exit 75 (`EX_TEMPFAIL`): released without counting a failure.
    RateLimited,
    /// Exit 78 (`EX_CONFIG`): force-trips the breaker sticky-blocked.
    TerminalProvider,
    /// Any other nonzero exit code.
    NonzeroExit(i32),
    /// Terminated by signal (value is the signal number).
    Signaled(i32),
    /// Exit not observed (no reap record / unknown source).
    Unknown,
}

/// Classify a plain exit code (Python `_exit_code_kind`).
pub fn classify_exit_code(code: i32) -> RawExit {
    match code {
        0 => RawExit::CleanExit,
        RATE_LIMIT_EXIT_CODE => RawExit::RateLimited,
        TERMINAL_PROVIDER_EXIT_CODE => RawExit::TerminalProvider,
        other => RawExit::NonzeroExit(other),
    }
}

/// Classify an observed exit from code and/or signal (Python
/// `_classify_worker_exit`): a signal wins when present.
pub fn classify_worker_exit(code: Option<i32>, signal: Option<i32>) -> RawExit {
    if let Some(sig) = signal {
        return RawExit::Signaled(sig);
    }
    match code {
        Some(c) => classify_exit_code(c),
        None => RawExit::Unknown,
    }
}

/// Why a completed worker turn that ran no tool may not book
/// `Done`. Upstream workers end a run by calling the terminal
/// `kanban_complete` tool (with `kanban_block` for a typed park);
/// the dispatcher then observes the booked status and books
/// `Crashed` for a clean exit that never called it (protocol
/// violation, [`RawExit::CleanExit`]). This build registers no
/// `kanban_complete` tool for in-process workers — the
/// dispatcher's `Done` booking IS the terminal step — so the
/// equivalent gate is tool evidence: a turn that completed
/// without dispatching a single tool to a real registry shows
/// no work happened and must never book `Done`.
pub const DONE_GATE_REFUSAL: &str = "worker turn ended without running any tool; \
     completion protocol requires tool evidence (never done on a bare reply)";

/// The Done gate for in-process workers (see [`DONE_GATE_REFUSAL`]):
/// `true` only when the turn completed AND at least one tool
/// actually dispatched (`tools_ran` = calls that reached a real
/// registry — daemon workers pass the deny-prompt gate's
/// dispatched count, the TUI worker counts successful tool
/// results). A gate-refused/no-op turn fails this by construction.
pub fn turn_satisfies_done_gate(turn_completed: bool, tools_ran: usize) -> bool {
    turn_completed && tools_ran > 0
}

/// Booked exit for a raw exit observed while the task was still
/// `running`. Exit 0 books `Crashed` (protocol violation — `Done`
/// requires the terminal completion, never a bare clean exit);
/// 75/78 book `Failed` with their special budget treatment upstream.
pub fn booked_exit_for_raw(raw: RawExit) -> ExitClassification {
    match raw {
        RawExit::CleanExit | RawExit::Signaled(_) | RawExit::Unknown => ExitClassification::Crashed,
        RawExit::RateLimited | RawExit::TerminalProvider | RawExit::NonzeroExit(_) => {
            ExitClassification::Failed
        }
    }
}

/// Dispatcher configuration for one board database.
///
/// Caps/dry-run honesty (see module docs): Python's spawn/host/
/// per-profile caps are not enforced — `max_concurrency` is the
/// only bound — and there is no `dry_run`; [`Dispatcher::tick`]
/// always books real claims.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dispatcher {
    /// Max simultaneously `running` tasks this tick may spawn toward.
    /// This is the ONLY concurrency bound: per-profile/host caps
    /// from Python are not enforced.
    pub max_concurrency: usize,
    /// Consecutive-failure breaker limit (per-task `max_retries` wins).
    pub failure_limit: i64,
    /// Lease TTL for claims this dispatcher opens (seconds).
    pub claim_ttl_seconds: i64,
}

impl Default for Dispatcher {
    fn default() -> Self {
        Self {
            max_concurrency: 1,
            failure_limit: DEFAULT_FAILURE_LIMIT,
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
        }
    }
}

impl Dispatcher {
    /// One dispatch tick at `now` (epoch seconds). See module docs
    /// for the phase order and booking rules. Worker errors are
    /// data (outcomes), never panics; a booking failure (e.g. a
    /// racing reclaim) leaves the task to a later tick.
    pub fn tick(&self, db: &KanbanDb, worker: &dyn WorkerFn, now: i64) -> KanbanResult<TickResult> {
        let mut result = TickResult::default();
        result.promoted += db.recompute_ready(self.failure_limit, now)?;
        let reclaimed = db.release_expired_leases(self.failure_limit, now)?;
        result.lease_expired = reclaimed.len() as i64;
        result.promoted += db.recompute_ready(self.failure_limit, now)?;

        let running = db.count_status(TaskStatus::Running)?;
        let budget = (self.max_concurrency as i64).saturating_sub(running);
        if budget <= 0 {
            result.running_after = running;
            return Ok(result);
        }
        let ready = db.list_tasks(Some(TaskStatus::Ready), None)?;
        let mut spawned: i64 = 0;
        for task in ready {
            if spawned >= budget {
                break;
            }
            let claimer = format!("dispatch:{}:{}", std::process::id(), task.id);
            let Some(claim) = db.claim_task(
                &task.id,
                Some(&claimer),
                self.claim_ttl_seconds,
                task.assignee.as_deref(),
                now,
            )?
            else {
                continue; // lost the CAS race — never double-claim
            };
            spawned += 1;
            result.claimed += 1;
            result.spawned += 1;
            let ctx = WorkerContext {
                task_id: task.id.clone(),
                run_id: claim.run_id,
                claim_lock: claim.claim_lock.clone(),
                claim_expires: claim.claim_expires,
                assignee: task.assignee.clone(),
                title: task.title.clone(),
                body: task.body.clone(),
                attempt_failures: task.consecutive_failures,
            };
            let outcome = worker.run(&ctx);
            self.book(db, &claim.task_id, claim.run_id, &outcome, now, &mut result)?;
        }
        result.running_after = db.count_status(TaskStatus::Running)?;
        Ok(result)
    }

    /// Book one worker outcome for a claimed run.
    fn book(
        &self,
        db: &KanbanDb,
        task_id: &str,
        run_id: i64,
        outcome: &WorkerOutcome,
        now: i64,
        result: &mut TickResult,
    ) -> KanbanResult<()> {
        match outcome {
            WorkerOutcome::Done {
                result: text,
                summary,
                observed_pr_head_sha,
            } => {
                let opts = CompleteOpts {
                    result: text.clone(),
                    summary: summary.clone(),
                    expected_run_id: Some(run_id),
                    force: false,
                    observed_pr_head_sha: observed_pr_head_sha.clone(),
                };
                match db.complete_task(task_id, &opts, now) {
                    Ok(true) => result.done += 1,
                    Ok(false) => {
                        // Ownership lost meanwhile (reclaimed/superseded);
                        // the winning owner books the terminal state.
                    }
                    Err(crate::error::KanbanError::PrHeadMismatch {
                        expected, actual, ..
                    }) => {
                        result.pr_mismatch += 1;
                        let reason = format!(
                            "PR exact-head mismatch: expected {expected}, observed {actual:?}"
                        );
                        if db.block_task(
                            task_id,
                            Some(BlockKind::NeedsInput),
                            Some(&reason),
                            Some(run_id),
                            now,
                        )? {
                            result.blocked += 1;
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            WorkerOutcome::Failed { error, exit_code }
                if *exit_code == Some(RATE_LIMIT_EXIT_CODE) =>
            {
                if db.release_claim(task_id, run_id, "rate_limited", Some(error), now)? {
                    result.rate_limited += 1;
                }
            }
            WorkerOutcome::Failed { error, exit_code }
                if *exit_code == Some(TERMINAL_PROVIDER_EXIT_CODE) =>
            {
                let disposition = db.record_failure(
                    task_id,
                    &RecordFailure {
                        run_id: Some(run_id),
                        error,
                        outcome: "failed",
                        failure_limit: self.failure_limit,
                        force_trip: true,
                    },
                    now,
                )?;
                if disposition == FailureDisposition::Blocked {
                    result.terminal_blocked += 1;
                }
            }
            WorkerOutcome::Failed { error, .. } => {
                let disposition = db.record_failure(
                    task_id,
                    &RecordFailure {
                        run_id: Some(run_id),
                        error,
                        outcome: "failed",
                        failure_limit: self.failure_limit,
                        force_trip: false,
                    },
                    now,
                )?;
                match disposition {
                    FailureDisposition::Requeued => result.failed += 1,
                    FailureDisposition::Blocked => {
                        result.failed += 1;
                        result.blocked += 1;
                    }
                    FailureDisposition::StaleRun => {}
                }
            }
            WorkerOutcome::Crashed { error, .. } => {
                let disposition = db.record_failure(
                    task_id,
                    &RecordFailure {
                        run_id: Some(run_id),
                        error,
                        outcome: "crashed",
                        failure_limit: self.failure_limit,
                        force_trip: false,
                    },
                    now,
                )?;
                match disposition {
                    FailureDisposition::Requeued => result.crashed += 1,
                    FailureDisposition::Blocked => {
                        result.crashed += 1;
                        result.blocked += 1;
                    }
                    FailureDisposition::StaleRun => {}
                }
            }
            WorkerOutcome::Blocked { kind, reason } => {
                if db.block_task(task_id, Some(*kind), Some(reason), Some(run_id), now)? {
                    result.blocked += 1;
                }
            }
            WorkerOutcome::Cancelled { reason } => {
                if db.release_claim(task_id, run_id, "cancelled", Some(reason), now)? {
                    result.cancelled += 1;
                }
            }
        }
        Ok(())
    }
}

impl Dispatcher {
    /// Book one already-claimed run as `crashed`, fenced on its
    /// run id, for drivers that must settle a run whose worker
    /// thread died (panic) or outlived its shutdown grace. The
    /// fence is [`record_failure`]'s `StaleRun` disposition: if
    /// the worker (or a reclaim) already settled the run, this
    /// is a no-op and the winning owner's booking stands — never
    /// a double-book. Drivers surface the disposition (and any
    /// error) in their log; a failed booking here is never
    /// silently dropped by this layer.
    pub fn book_crashed(
        &self,
        db: &KanbanDb,
        task_id: &str,
        run_id: i64,
        error: &str,
        now: i64,
    ) -> KanbanResult<FailureDisposition> {
        db.record_failure(
            task_id,
            &RecordFailure {
                run_id: Some(run_id),
                error,
                outcome: "crashed",
                failure_limit: self.failure_limit,
                force_trip: false,
            },
            now,
        )
    }
}

/// Per-tick accounting (Python `DispatchResult` subset). Buckets for
/// a tripped failure count in both their outcome bucket and
/// `blocked`; `terminal_blocked` counts only exit-78 force-trips.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TickResult {
    /// Tasks promoted to ready/review (wakes included).
    pub promoted: i64,
    /// Expired leases reclaimed in the reclaim phase.
    pub lease_expired: i64,
    /// Successful CAS claims this tick.
    pub claimed: i64,
    /// Worker invocations this tick (equals `claimed` here).
    pub spawned: i64,
    pub done: i64,
    pub failed: i64,
    pub blocked: i64,
    pub cancelled: i64,
    pub crashed: i64,
    /// Exit-75 free requeues.
    pub rate_limited: i64,
    /// Exit-78 sticky force-trips.
    pub terminal_blocked: i64,
    /// Completions refused by the PR exact-head gate.
    pub pr_mismatch: i64,
    /// `running` count after the tick.
    pub running_after: i64,
}
