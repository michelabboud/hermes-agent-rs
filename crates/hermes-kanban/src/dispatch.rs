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
//! Caps and dry-run (Python `dispatch_once` parity):
//! - `kanban.max_spawn` maps onto [`Dispatcher::max_concurrency`]
//!   (a live per-board bound: already-`running` tasks count, it is
//!   not a per-tick spawn budget — upstream `_tick_spawn_budget`).
//! - `kanban.max_in_progress` (host-wide) and
//!   `kanban.max_in_progress_per_profile` (per-assignee) are
//!   [`TickCaps`] inputs the caller resolves from config — the
//!   kernel never reads config. The host cap needs the running
//!   count from OTHER boards, supplied as
//!   [`TickCaps::host_running_other_boards`]; per-profile overflow
//!   is reported in `skipped_per_profile_capped` (upstream name),
//!   never claimed. The memory-derived default cap and memory-
//!   pressure guard have no counterpart here (no host sampling in
//!   this crate; callers needing them pass tighter caps).
//! - `dry_run` ticks ([`Dispatcher::tick_with_caps`] with
//!   `dry_run = true`) preview would-promote / would-reclaim /
//!   would-spawn with no writes at all and never invoke the
//!   worker. Stricter than upstream, whose dry dispatch still
//!   reclaims and promotes for real.

use crate::db::KanbanDb;
use crate::error::KanbanResult;
use crate::kernel::{DEFAULT_CLAIM_TTL_SECONDS, DEFAULT_FAILURE_LIMIT};
use crate::types::{BlockKind, CompleteOpts, FailureDisposition, RecordFailure, Task, TaskStatus};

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

/// Host/per-profile caps for one tick (upstream
/// `kanban.max_in_progress` / `kanban.max_in_progress_per_profile`).
/// The caller resolves these from config; the kernel never reads
/// config itself. `kanban.max_spawn` is [`Dispatcher::max_concurrency`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TickCaps {
    /// Host-wide running bound across ALL boards (this board's
    /// running rows plus `host_running_other_boards`).
    pub max_in_progress: Option<usize>,
    /// Running rows on other boards, counted by the caller (the
    /// kernel owns one board database only).
    pub host_running_other_boards: i64,
    /// Per-assignee running bound on this board.
    pub max_in_progress_per_profile: Option<usize>,
}

/// Whether a `ready` task may be claimed by this tick, judged by
/// the caller before any cap accounting or claim (the kernel owns
/// no roster or profile knowledge). [`DispatchEligibility::Unassigned`]
/// and [`DispatchEligibility::Nonspawnable`] rows are reported in
/// [`TickResult::skipped_unassigned`] /
/// [`TickResult::skipped_nonspawnable`] and never claimed, never
/// consume spawn budget, and never enter per-profile cap bookkeeping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DispatchEligibility {
    /// Caller resolved the assignee; the card may claim normally.
    Eligible,
    /// No assignee yet. A daemon may apply its configured default
    /// (see `KanbanDb::assign_ready_default`) before a real tick;
    /// a dry preview only reports the candidate.
    Unassigned,
    /// Assignee names no spawnable profile (unknown/external).
    Nonspawnable,
}

/// Dispatcher configuration for one board database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dispatcher {
    /// Max simultaneously `running` tasks this tick may spawn toward
    /// (upstream `kanban.max_spawn`: a live per-board bound —
    /// already-running tasks count against it).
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
        self.tick_with_caps(db, worker, now, &TickCaps::default(), false)
    }

    /// One tick with host/per-profile caps and optional dry-run.
    /// With `dry_run = true` nothing is written and `worker` is
    /// never invoked: the result previews would-promote,
    /// would-reclaim, and would-spawn under the same budgets
    /// (see module docs for the preview semantics).
    /// Every card is eligible, preserving the pre-policy behavior.
    pub fn tick_with_caps(
        &self,
        db: &KanbanDb,
        worker: &dyn WorkerFn,
        now: i64,
        caps: &TickCaps,
        dry_run: bool,
    ) -> KanbanResult<TickResult> {
        self.tick_with_policy(db, worker, now, caps, dry_run, &|_| {
            DispatchEligibility::Eligible
        })
    }

    /// One tick with host/per-profile caps, optional dry-run, and a
    /// caller eligibility predicate. The predicate runs before cap
    /// accounting and before any claim in both the real loop and
    /// the dry-run preview loop: `Unassigned` / `Nonspawnable`
    /// cards land in the result's skipped vectors, consume no
    /// budget, and are never claimed. Cap bookkeeping therefore
    /// tracks eligible actual assignees only. With
    /// `dry_run = true` nothing is written (skipped cards are the
    /// read-only candidates a daemon may resolve a default
    /// assignee for) and `worker` is never invoked.
    pub fn tick_with_policy(
        &self,
        db: &KanbanDb,
        worker: &dyn WorkerFn,
        now: i64,
        caps: &TickCaps,
        dry_run: bool,
        eligibility: &dyn Fn(&Task) -> DispatchEligibility,
    ) -> KanbanResult<TickResult> {
        if dry_run {
            return self.dry_tick(db, now, caps, eligibility);
        }
        let mut result = TickResult::default();
        result.promoted += db.recompute_ready(self.failure_limit, now)?;
        let reclaimed = db.release_expired_leases(self.failure_limit, now)?;
        result.lease_expired = reclaimed.len() as i64;
        result.promoted += db.recompute_ready(self.failure_limit, now)?;

        let running = db.count_status(TaskStatus::Running)?;
        let mut budget = (self.max_concurrency as i64).saturating_sub(running);
        if let Some(host_cap) = caps.max_in_progress {
            let accounted = running + caps.host_running_other_boards.max(0);
            let remaining = (host_cap as i64).saturating_sub(accounted);
            budget = budget.min(remaining);
        }
        let mut per_profile_running = running_by_assignee(db)?;
        let ready = db.list_tasks(Some(TaskStatus::Ready), None)?;
        let mut spawned: i64 = 0;
        for task in ready {
            // Eligibility first: skipped cards are reported and
            // consume neither spawn budget nor per-profile cap.
            match eligibility(&task) {
                DispatchEligibility::Eligible => {}
                DispatchEligibility::Unassigned => {
                    result.skipped_unassigned.push(task.id.clone());
                    continue;
                }
                DispatchEligibility::Nonspawnable => {
                    result.skipped_nonspawnable.push(task.id.clone());
                    continue;
                }
            }
            if spawned >= budget {
                break;
            }
            if let Some(cap) = caps.max_in_progress_per_profile
                && let Some(assignee) = task.assignee.as_deref()
            {
                let current = per_profile_running.get(assignee).copied().unwrap_or(0);
                if current >= cap as i64 {
                    result.skipped_per_profile_capped.push((
                        task.id.clone(),
                        assignee.to_string(),
                        current,
                    ));
                    continue;
                }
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
            // In-process workers run inside this process, so record
            // its PID on the claim (best effort: a lost race leaves
            // the lease-only liveness fence to govern). Production
            // claims then carry the same worker identity test stamps
            // used to assume, without liveness depending on it.
            let _ = db.record_worker_pid(
                &task.id,
                Some(claim.run_id),
                Some(&claim.claim_lock),
                i64::from(std::process::id()),
            );
            if let Some(assignee) = task.assignee.as_deref() {
                *per_profile_running.entry(assignee.to_string()).or_insert(0) += 1;
            }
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
            // Receipt from the owned run state after booking: the
            // stored outcome of this claim's run, when booking
            // closed it. Bounded newest-row lookup (never a full
            // history scan); a receipt-read failure skips only
            // this receipt and never aborts the tick after a
            // successful booking.
            let booked_outcome = match db.latest_run(&claim.task_id) {
                Ok(Some(run)) if run.id == claim.run_id => run.outcome,
                _ => None,
            };
            if let Some(outcome) = booked_outcome {
                result
                    .receipts
                    .push((claim.task_id.clone(), claim.run_id, outcome));
            }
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
                    Ok(false) | Err(crate::error::KanbanError::LiveClaim { .. }) => {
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
                        match db.block_task(
                            task_id,
                            Some(BlockKind::NeedsInput),
                            Some(&reason),
                            Some(run_id),
                            now,
                        ) {
                            Ok(true) => result.blocked += 1,
                            Ok(false) => {}
                            Err(crate::error::KanbanError::LiveClaim { .. }) => {}
                            Err(e) => return Err(e),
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
                match db.block_task(task_id, Some(*kind), Some(reason), Some(run_id), now) {
                    Ok(true) => result.blocked += 1,
                    Ok(false) => {}
                    Err(crate::error::KanbanError::LiveClaim { .. }) => {}
                    Err(e) => return Err(e),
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

/// Running counts per assignee on this board (upstream
/// per-profile cap bookkeeping query).
fn running_by_assignee(db: &KanbanDb) -> KanbanResult<std::collections::HashMap<String, i64>> {
    db.with_connection(|conn| {
        let mut stmt = conn.prepare(
            "SELECT assignee, COUNT(*) FROM tasks \
             WHERE status = 'running' AND assignee IS NOT NULL GROUP BY assignee",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = std::collections::HashMap::new();
        while let Some(row) = rows.next()? {
            let assignee: String = row.get(0)?;
            let n: i64 = row.get(1)?;
            out.insert(assignee, n);
        }
        Ok(out)
    })
}

impl Dispatcher {
    /// Read-only dry-run preview: would-promote counts
    /// `todo`/`blocked` rows whose parents are all satisfied
    /// (sticky blocks and breaker-held rows excluded, mirroring
    /// `recompute_ready` gates); would-reclaim counts `running`
    /// rows with an expired lease; would-spawn lists the
    /// currently-`ready` rows the budgets and caps above would
    /// claim, in dispatch order. Tasks a real tick would first
    /// promote are not previewed as spawns — the preview is a
    /// snapshot of the board as read, with zero writes.
    fn dry_tick(
        &self,
        db: &KanbanDb,
        now: i64,
        caps: &TickCaps,
        eligibility: &dyn Fn(&Task) -> DispatchEligibility,
    ) -> KanbanResult<TickResult> {
        let mut result = TickResult {
            dry_run: true,
            ..TickResult::default()
        };
        let running = db.count_status(TaskStatus::Running)?;
        result.running_after = running;
        // Would-reclaim preview (expired leases only; the real
        // pass may extend a live-heartbeat lease instead).
        result.lease_expired = db.with_connection(|conn| {
            let n: i64 = conn.query_row(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running' \
                 AND claim_expires IS NOT NULL AND claim_expires <= ?1",
                [now],
                |row| row.get(0),
            )?;
            Ok(n)
        })?;
        // Would-promote preview.
        result.promoted = db.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, status, consecutive_failures, max_retries FROM tasks \
                 WHERE status IN ('todo', 'blocked') ORDER BY id",
            )?;
            let mut rows = stmt.query([])?;
            let mut candidates: Vec<(String, TaskStatus, i64, Option<i64>)> = Vec::new();
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let status_raw: String = row.get(1)?;
                let status = TaskStatus::from_db_str(&status_raw)
                    .ok_or_else(|| crate::error::KanbanError::InvalidStatus(status_raw.clone()))?;
                candidates.push((id, status, row.get(2)?, row.get(3)?));
            }
            drop(rows);
            drop(stmt);
            let mut promoted: i64 = 0;
            for (task_id, cur_status, failures, max_retries) in &candidates {
                if *cur_status == TaskStatus::Blocked && crate::db::has_sticky_block(conn, task_id)?
                {
                    continue;
                }
                if !crate::db::parents_satisfied(conn, task_id)? {
                    continue;
                }
                if *cur_status == TaskStatus::Blocked {
                    let effective = max_retries.unwrap_or(self.failure_limit);
                    if *failures >= effective {
                        continue;
                    }
                }
                promoted += 1;
            }
            Ok(promoted)
        })?;
        // Would-spawn preview under the same budgets/caps.
        let mut budget = (self.max_concurrency as i64).saturating_sub(running);
        if let Some(host_cap) = caps.max_in_progress {
            let accounted = running + caps.host_running_other_boards.max(0);
            budget = budget.min((host_cap as i64).saturating_sub(accounted));
        }
        {
            let mut per_profile_running = running_by_assignee(db)?;
            let ready = db.list_tasks(Some(TaskStatus::Ready), None)?;
            for task in &ready {
                // Same eligibility-first filtering as the real loop;
                // skipped cards consume no preview budget.
                match eligibility(task) {
                    DispatchEligibility::Eligible => {}
                    DispatchEligibility::Unassigned => {
                        result.skipped_unassigned.push(task.id.clone());
                        continue;
                    }
                    DispatchEligibility::Nonspawnable => {
                        result.skipped_nonspawnable.push(task.id.clone());
                        continue;
                    }
                }
                if budget <= 0 {
                    break;
                }
                if let Some(cap) = caps.max_in_progress_per_profile
                    && let Some(assignee) = task.assignee.as_deref()
                {
                    let current = per_profile_running.get(assignee).copied().unwrap_or(0);
                    if current >= cap as i64 {
                        result.skipped_per_profile_capped.push((
                            task.id.clone(),
                            assignee.to_string(),
                            current,
                        ));
                        continue;
                    }
                }
                result
                    .would_spawn
                    .push((task.id.clone(), task.assignee.clone().unwrap_or_default()));
                budget -= 1;
                if let Some(assignee) = task.assignee.as_deref() {
                    *per_profile_running.entry(assignee.to_string()).or_insert(0) += 1;
                }
            }
        }
        Ok(result)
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
    /// True when this result is a dry-run preview (no writes,
    /// worker never invoked; `claimed`/`spawned` stay zero).
    pub dry_run: bool,
    /// Dry-run only: `(task_id, assignee)` rows a real tick would
    /// claim under the same budgets/caps, in dispatch order.
    pub would_spawn: Vec<(String, String)>,
    /// Rows deferred by `kanban.max_in_progress_per_profile`:
    /// `(task_id, assignee, current_running_for_assignee)`.
    pub skipped_per_profile_capped: Vec<(String, String, i64)>,
    /// `ready` task ids the eligibility predicate returned
    /// [`DispatchEligibility::Unassigned`] for, in dispatch order.
    /// In a dry preview these are the read-only candidates for a
    /// resolved default assignee.
    pub skipped_unassigned: Vec<String>,
    /// `ready` task ids the eligibility predicate returned
    /// [`DispatchEligibility::Nonspawnable`] for, in dispatch order.
    pub skipped_nonspawnable: Vec<String>,
    /// Per-tick receipts `(task_id, run_id, outcome)` populated
    /// from the owned run state after booking each claimed run.
    /// Empty for dry previews and for runs booking left open.
    pub receipts: Vec<(String, i64, String)>,
}

/// Default-assignment CAS used by daemon drivers before a real
/// tick (see [`Dispatcher::tick_with_policy`]): apply the
/// configured default profile to one still-unassigned `ready`
/// card. The daemon decides which eligible cards have no assignee;
/// this kernel operation only wins the race against a still-
/// unassigned `ready` row, so a manually assigned (or already
/// default-assigned, or no-longer-ready) card is never overwritten.
impl KanbanDb {
    /// Set `profile` as the assignee of `task_id` iff the row is
    /// still `ready` with no assignee, recording the `assigned`
    /// event in the same transaction (mirroring
    /// `KanbanDb::assign_task`'s changed-assignee bookkeeping:
    /// failure streak reset). Returns `Ok(false)` when the CAS
    /// loses — already assigned, not `ready`, or missing.
    pub fn assign_ready_default(
        &self,
        task_id: &str,
        profile: &str,
        now: i64,
    ) -> KanbanResult<bool> {
        let profile = profile.trim().to_lowercase();
        if profile.is_empty() {
            return Err(crate::error::KanbanError::InvalidInput(
                "default assignee must not be empty".into(),
            ));
        }
        self.write_txn(|tx| {
            let n = tx.execute(
                "UPDATE tasks SET assignee = ?1, consecutive_failures = 0, \
                    last_failure_error = NULL \
                 WHERE id = ?2 AND status = 'ready' AND assignee IS NULL",
                rusqlite::params![profile, task_id],
            )?;
            if n == 1 {
                crate::db::append_event(
                    tx,
                    task_id,
                    "assigned",
                    Some(serde_json::json!({
                        "assignee": profile,
                        "from": Option::<String>::None,
                    })),
                    None,
                    now,
                )?;
                Ok(true)
            } else {
                Ok(false)
            }
        })
    }
}
