//! Scheduler ticker: the interval loop and one-tick delivery.
//!
//! [`Scheduler::tick_once`] is the pure-ish core (clock injected as a
//! parameter for tests): due ids are CAS-claimed through the store — which
//! persists the `claimed` attempt row BEFORE any send
//! (ledger-before-send) — then each fired job's payload is delivered
//! through the contracts [`DeliveryPort`], and the attempt is settled
//! (`delivered`/`failed`) under the claim-token fence. Missed slots book
//! as `missed` attempts without a send (coalesce policy in
//! [`crate::store::CronStore::claim_due`]).
//!
//! `local` platform jobs are save-only (Python `deliver=local`): the
//! attempt settles `delivered` with no port call.
//!
//! Skills: jobs may carry `skills`. The delivery-only
//! [`Scheduler`] sends the stored payload verbatim and never
//! consumes them; [`AgentCronRunner`] preloads them through
//! [`CronTurnPort::assemble`] (the production port shares the
//! CLI's skill-preload assembly), exactly like manual runs.
//!
//! The delivery-only [`Scheduler`] above must NOT be spawned by
//! the daemon as-is — it would send prompt text to platforms
//! verbatim and settle local jobs `delivered` while discarding
//! agent output (fake success). The agent-running path is
//! [`AgentCronRunner`] below: per tick it opens short-lived store
//! scopes (open-claim-drop-turn-reopen-finish, so the `cron.db`
//! writer lock is never held across a turn), assembles and scans
//! the prompt BEFORE claiming, runs a real turn through the
//! injected [`CronTurnPort`] in session `cron-{job}-{attempt}`
//! (production wiring gates tools deny-prompt style), heartbeats
//! the claim every [`CRON_HEARTBEAT_INTERVAL_SECS`] seconds from a
//! reopened scope, then settles: local output is saved under
//! `<home>/cron/output/<job>/<scheduled_ts>.md` and finished
//! `delivered` with the file path as receipt; `[SILENT]` finishes
//! delivered with no file; a first-line `[CRON_FAILURE]` finishes
//! failed with its evidence; turn errors finish failed with the
//! error text; non-local platforms finish failed naming the
//! platform (never fake-delivered, and the turn never runs).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::{DeliveryPort, OutboundMessage};
use jiff::ZonedDateTime as Zoned;

use crate::store::{ClaimedJob, CronStore, Job};
use crate::{CronError, CronResult};

/// Default fire-claim lease (Python `FIRE_CLAIM_TTL_SECONDS`).
pub const DEFAULT_CLAIM_TTL_SECONDS: i64 = 300;

/// What a tick did with one claimed job.
#[derive(Debug, Clone, PartialEq)]
pub enum TickOutcome {
    /// Sent through the delivery port (or save-only local) successfully.
    Delivered,
    /// The port returned an error; attempt booked `failed`, never retried
    /// (at-most-once; the ledger row says what happened).
    DeliveryFailed,
    /// Missed-run policy booked the slots and skipped the fire.
    SkippedMissed,
}

/// One job a tick claimed and settled.
#[derive(Debug, Clone)]
pub struct DueJob {
    /// Pre-claim snapshot (the slot that was fired/booked).
    pub job: Job,
    pub attempt_id: String,
    pub scheduled_ts: i64,
    pub missed_count: i64,
    pub outcome: TickOutcome,
}

impl From<&ClaimedJob> for DueJob {
    fn from(claim: &ClaimedJob) -> Self {
        Self {
            job: claim.job.clone(),
            attempt_id: claim.attempt_id.clone(),
            scheduled_ts: claim.scheduled_ts,
            missed_count: claim.missed_count,
            outcome: TickOutcome::SkippedMissed,
        }
    }
}

/// Cron ticker over one owned store + one delivery port.
pub struct Scheduler {
    store: Arc<CronStore>,
    delivery: Arc<dyn DeliveryPort>,
    owner: String,
    claim_ttl_seconds: i64,
    catch_up_missed: bool,
}

impl Scheduler {
    /// Ticker with defaults: claim TTL 300 s, `cron.catch_up_missed` true.
    pub fn new(
        store: Arc<CronStore>,
        delivery: Arc<dyn DeliveryPort>,
        owner: impl Into<String>,
    ) -> Self {
        Self {
            store,
            delivery,
            owner: owner.into(),
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
            catch_up_missed: true,
        }
    }

    /// Builder: override the claim lease seconds.
    pub fn with_claim_ttl_seconds(mut self, ttl: i64) -> Self {
        self.claim_ttl_seconds = ttl;
        self
    }

    /// Builder: override the global catch-up default.
    pub fn with_catch_up_missed(mut self, value: bool) -> Self {
        self.catch_up_missed = value;
        self
    }

    /// The owned store this ticker drives.
    pub fn store(&self) -> &Arc<CronStore> {
        &self.store
    }

    /// One tick at `now`: claim every due job, deliver the fired ones,
    /// settle their attempts. Returns claims in due order. A failed
    /// delivery is booked, never propagated — one bad target must not
    /// abort the jobs behind it (Python per-job containment).
    pub async fn tick_once(&self, now: &Zoned) -> CronResult<Vec<DueJob>> {
        let mut fired = Vec::new();
        for job_id in self.store.due_job_ids(now)? {
            let Some(claim) = self.store.claim_due(
                &job_id,
                &self.owner,
                now,
                self.claim_ttl_seconds,
                self.catch_up_missed,
            )?
            else {
                continue; // lost the CAS to a racing ticker/holder
            };
            let mut due = DueJob::from(&claim);
            if !claim.fire {
                fired.push(due);
                continue;
            }
            if claim.job.platform == "local" {
                self.store.finish_claim(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    true,
                    None,
                    None,
                    now,
                )?;
                due.outcome = TickOutcome::Delivered;
                fired.push(due);
                continue;
            }
            let message = OutboundMessage {
                session_id: None,
                platform: claim.job.platform.clone(),
                target: claim.job.target.clone(),
                text: claim.job.payload.clone(),
                idempotency_key: Some(format!("cron:{}:{}", claim.job.id, claim.attempt_id)),
            };
            // Ledger-before-send: the 'claimed' attempt row was committed
            // inside claim_due, before this send call.
            match self.delivery.send(message).await {
                Ok(receipt) => {
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        true,
                        Some(&receipt.delivery_id),
                        None,
                        now,
                    )?;
                    due.outcome = TickOutcome::Delivered;
                }
                Err(error) => {
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        false,
                        None,
                        Some(&error.to_string()),
                        now,
                    )?;
                    due.outcome = TickOutcome::DeliveryFailed;
                }
            }
            fired.push(due);
        }
        Ok(fired)
    }

    /// Interval loop (Python 60 s heartbeat): tick forever, swallowing
    /// per-tick errors so the ticker thread never dies. Abort the handle
    /// to stop.
    pub async fn run(&self, interval: Duration) {
        loop {
            let _ = self.tick_once(&Zoned::now()).await;
            tokio::time::sleep(interval).await;
        }
    }
}

/// Tick cadence of the production daemon ticker (Python 60 s).
pub const TICK_INTERVAL_SECS: u64 = 60;

/// Claim-heartbeat cadence while a turn runs: the claim lease is
/// [`DEFAULT_CLAIM_TTL_SECONDS`] (300 s), so 60 s refreshes leave
/// ample margin.
pub const CRON_HEARTBEAT_INTERVAL_SECS: u64 = 60;

/// Whole/first/last-line silence markers (Python
/// `cron/scheduler.py` `_is_cron_silence_response`): the bracketed
/// sentinel plus the bracketless forms the model emits when it
/// drops the brackets. A marker buried mid-sentence is content.
const SILENCE_MARKERS: [&str; 4] = ["[SILENT]", "SILENT", "NO_REPLY", "NO REPLY"];

/// Whether a turn response suppresses delivery as silence.
pub fn is_silent_response(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    let is_marker = |line: &str| {
        let trimmed = line.trim();
        SILENCE_MARKERS
            .iter()
            .any(|marker| trimmed.eq_ignore_ascii_case(marker))
    };
    if lines.is_empty() {
        return false;
    }
    is_marker(lines[0]) || is_marker(lines[lines.len() - 1])
}

/// Agent-declared failure evidence (Python
/// `cron/scheduler_turn_verdict.py`): only an exact standalone
/// first line `[CRON_FAILURE]` declares failure; the remaining
/// text is the evidence.
pub fn cron_failure_evidence(text: &str) -> Option<String> {
    let mut lines = text.lines();
    let first = lines.next()?;
    if first.trim_end() != "[CRON_FAILURE]" {
        return None;
    }
    let evidence = lines.collect::<Vec<_>>().join("\n");
    let evidence = evidence.trim();
    if evidence.is_empty() {
        Some("Cron agent reported failure.".to_owned())
    } else {
        Some(evidence.to_owned())
    }
}

/// Production seam between the cron runner and a real agent turn.
///
/// `assemble` builds the run prompt for one job (skill preload
/// plus the tiered prompt scan — scan BEFORE any claim) and
/// errors are refusals that run and claim nothing. `run_turn`
/// executes one real turn in the given fresh session
/// (`cron-{job_id}-{attempt_id}`) and returns the final text.
/// `preflight` reports profile-level unavailability (missing API
/// key) before any job is touched, so the caller can skip the
/// whole profile tick without burning attempts.
#[async_trait::async_trait]
pub trait CronTurnPort: Send + Sync {
    async fn assemble(
        &self,
        home: &Path,
        job: &Job,
        extra_prompt: Option<&str>,
    ) -> Result<String, String>;
    async fn run_turn(&self, home: &Path, session_id: &str, prompt: &str)
    -> Result<String, String>;
    async fn preflight(&self, home: &Path) -> Result<(), String> {
        let _ = home;
        Ok(())
    }
}

/// What an agent-running tick did with one due job.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnTickOutcome {
    /// Turn output saved locally; attempt settled `delivered`.
    Delivered,
    /// Agent answered silence; attempt settled `delivered`, no file.
    Silent,
    /// Turn errored or declared `[CRON_FAILURE]`; attempt `failed`.
    TurnFailed,
    /// Local save failed, or the platform is not wired in this
    /// build; attempt `failed` (never fake-delivered).
    DeliveryFailed,
    /// Missed-run policy booked the slots and skipped the fire.
    SkippedMissed,
    /// Assemble/scan refused before any claim; no attempt exists.
    AssembleFailed,
}

/// One job an agent-running tick processed.
#[derive(Debug, Clone)]
pub struct TurnDueJob {
    pub job: Job,
    /// `None` only for the pre-claim assemble refusal.
    pub attempt_id: Option<String>,
    pub scheduled_ts: i64,
    pub missed_count: i64,
    pub outcome: TurnTickOutcome,
    /// Local output file path for `Delivered`.
    pub delivery_file: Option<PathBuf>,
    /// Failure text booked on the attempt (or the refusal reason).
    pub error: Option<String>,
}

/// Why a manual run refused to execute (mirrors the CLI's
/// `execute_manual_cron_run` pre-claim refusals).
#[derive(Debug, Clone, PartialEq)]
pub enum ManualRunRefusal {
    /// Non-local delivery platform: nothing ran, nothing changed.
    NotWired(String),
    /// Assemble/scan blocked: nothing ran, nothing claimed.
    Blocked(String),
    /// Paused / already running / not runnable: no attempt booked.
    NotRunnable(String),
    /// Store failure mid-run (corrupt db, lost claim on settle).
    Store(String),
}

/// Outcome of one executed manual run (attempt settled either way).
#[derive(Debug, Clone)]
pub struct ManualRunOutcome {
    pub job: Job,
    pub attempt_id: String,
    pub success: bool,
    pub output: Option<String>,
    pub delivery_file: Option<PathBuf>,
    pub error: Option<String>,
}

/// The tuner's owner stamp for scheduled claims.
const TICK_OWNER_PREFIX: &str = "hermes-cron-ticker";

/// One settled turn: outcome plus delivery/error/output facts.
#[derive(Debug, Clone)]
pub struct SettledTurn {
    pub outcome: TurnTickOutcome,
    pub delivery_file: Option<PathBuf>,
    pub error: Option<String>,
    pub text: Option<String>,
}

/// Agent-running cron runner over short-lived store scopes.
///
/// Every store touch opens, uses, and drops its own [`CronStore`]
/// so the writer lock is never held across a turn (a nested manual
/// run or a dashboard request can open the same `cron.db` while a
/// turn runs). The heartbeat task reopens per beat for the same
/// reason.
pub struct AgentCronRunner {
    port: Arc<dyn CronTurnPort>,
    owner: String,
    claim_ttl_seconds: i64,
    catch_up_missed: bool,
    heartbeat_interval: Duration,
}

impl AgentCronRunner {
    /// Runner with defaults: claim TTL 300 s, catch-up on,
    /// heartbeat every [`CRON_HEARTBEAT_INTERVAL_SECS`] seconds.
    pub fn new(port: Arc<dyn CronTurnPort>, owner: impl Into<String>) -> Self {
        Self {
            port,
            owner: owner.into(),
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
            catch_up_missed: true,
            heartbeat_interval: Duration::from_secs(CRON_HEARTBEAT_INTERVAL_SECS),
        }
    }

    /// Production ticker owner for one daemon process.
    pub fn ticker(port: Arc<dyn CronTurnPort>) -> Self {
        Self::new(port, format!("{TICK_OWNER_PREFIX}-{}", std::process::id()))
    }

    /// Builder: override the claim lease seconds.
    pub fn with_claim_ttl_seconds(mut self, ttl: i64) -> Self {
        self.claim_ttl_seconds = ttl;
        self
    }

    /// Builder: override the global catch-up default.
    pub fn with_catch_up_missed(mut self, value: bool) -> Self {
        self.catch_up_missed = value;
        self
    }

    /// Builder: override the heartbeat cadence (tests use a short
    /// interval with a sleeping fake turn).
    pub fn with_heartbeat_interval(mut self, interval: Duration) -> Self {
        self.heartbeat_interval = interval;
        self
    }

    /// The turn port this runner drives.
    pub fn port(&self) -> &Arc<dyn CronTurnPort> {
        &self.port
    }

    fn open_store(home: &Path) -> CronResult<CronStore> {
        CronStore::open(&home.join("cron.db"))
    }

    /// Local output path for one fired slot.
    fn output_path(home: &Path, job_id: &str, scheduled_ts: i64) -> PathBuf {
        home.join("cron")
            .join("output")
            .join(job_id)
            .join(format!("{scheduled_ts}.md"))
    }

    /// Save local turn output; the receipt is the file path.
    fn save_local_output(
        home: &Path,
        job_id: &str,
        scheduled_ts: i64,
        text: &str,
    ) -> Result<PathBuf, String> {
        let path = Self::output_path(home, job_id, scheduled_ts);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output dir {}: {e}", parent.display()))?;
        }
        std::fs::write(&path, text)
            .map_err(|e| format!("cannot write output file {}: {e}", path.display()))?;
        Ok(path)
    }

    /// Spawn the claim heartbeat: reopen the store per beat so no
    /// writer lock is ever held across the turn.
    fn spawn_heartbeat(
        &self,
        home: &Path,
        job_id: &str,
        token: &str,
    ) -> tokio::task::JoinHandle<()> {
        let db = home.join("cron.db");
        let job = job_id.to_owned();
        let token = token.to_owned();
        let ttl = self.claim_ttl_seconds;
        let interval = self.heartbeat_interval;
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(interval).await;
                if let Ok(store) = CronStore::open(&db) {
                    let _ = store.heartbeat_claim(&job, &token, &Zoned::now(), ttl);
                }
            }
        })
    }

    /// Interpret one finished turn and settle its claim in a fresh
    /// store scope. `manual` selects the extra-fire finish (no
    /// repeat budget consumed, pending slot preserved).
    #[allow(clippy::too_many_arguments)]
    fn settle_turn(
        &self,
        home: &Path,
        claim: &ClaimedJob,
        manual: bool,
        turn: Result<String, String>,
        now: &Zoned,
    ) -> CronResult<SettledTurn> {
        let store = Self::open_store(home)?;
        let finish = |delivered: bool, receipt: Option<&str>, error: Option<&str>| {
            if manual {
                store.finish_claim_manual(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    delivered,
                    receipt,
                    error,
                    now,
                )
            } else {
                store.finish_claim(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    delivered,
                    receipt,
                    error,
                    now,
                )
            }
        };
        match turn {
            Err(error) => {
                finish(false, None, Some(&error))?;
                Ok(SettledTurn {
                    outcome: TurnTickOutcome::TurnFailed,
                    delivery_file: None,
                    error: Some(error),
                    text: None,
                })
            }
            Ok(text) => {
                if let Some(evidence) = cron_failure_evidence(&text) {
                    finish(false, None, Some(&evidence))?;
                    return Ok(SettledTurn {
                        outcome: TurnTickOutcome::TurnFailed,
                        delivery_file: None,
                        error: Some(evidence),
                        text: None,
                    });
                }
                if is_silent_response(&text) {
                    finish(true, None, None)?;
                    return Ok(SettledTurn {
                        outcome: TurnTickOutcome::Silent,
                        delivery_file: None,
                        error: None,
                        text: Some(text),
                    });
                }
                match Self::save_local_output(home, &claim.job.id, claim.scheduled_ts, &text) {
                    Ok(path) => {
                        let receipt = path.display().to_string();
                        finish(true, Some(&receipt), None)?;
                        Ok(SettledTurn {
                            outcome: TurnTickOutcome::Delivered,
                            delivery_file: Some(path),
                            error: None,
                            text: Some(text),
                        })
                    }
                    Err(error) => {
                        finish(false, None, Some(&error))?;
                        Ok(SettledTurn {
                            outcome: TurnTickOutcome::DeliveryFailed,
                            delivery_file: None,
                            error: Some(error),
                            text: None,
                        })
                    }
                }
            }
        }
    }

    /// One agent-running tick over one profile home at `now`.
    ///
    /// Order per due job: assemble+scan (refusal claims nothing)
    /// -> CAS claim in a short-lived scope (dropped before the
    /// turn) -> heartbeat while the turn runs -> settle in a fresh
    /// scope. A preflight failure (missing API key) errors before
    /// any job is touched so the caller can skip the profile tick
    /// without burning attempts. Non-local jobs settle `failed`
    /// naming the platform and never run a turn.
    pub async fn tick_profile(&self, home: &Path, now: &Zoned) -> CronResult<Vec<TurnDueJob>> {
        self.port
            .preflight(home)
            .await
            .map_err(|e| CronError::InvalidState("cron turn preflight".into(), e))?;
        let due: Vec<Job> = {
            let store = Self::open_store(home)?;
            let mut jobs = Vec::new();
            for job_id in store.due_job_ids(now)? {
                if let Some(job) = store.get_job(&job_id)? {
                    jobs.push(job);
                }
            }
            jobs
        };
        let mut fired = Vec::new();
        for job in due {
            let assembled = match self.port.assemble(home, &job, None).await {
                Ok(prompt) => prompt,
                Err(error) => {
                    fired.push(TurnDueJob {
                        scheduled_ts: job.next_due_ts.unwrap_or_default(),
                        job,
                        attempt_id: None,
                        missed_count: 0,
                        outcome: TurnTickOutcome::AssembleFailed,
                        delivery_file: None,
                        error: Some(error),
                    });
                    continue;
                }
            };
            let claim = {
                let store = Self::open_store(home)?;
                store.claim_due(
                    &job.id,
                    &self.owner,
                    now,
                    self.claim_ttl_seconds,
                    self.catch_up_missed,
                )?
            };
            let Some(claim) = claim else {
                continue; // lost the CAS to a racing ticker/holder
            };
            if !claim.fire {
                fired.push(TurnDueJob {
                    job: claim.job.clone(),
                    attempt_id: Some(claim.attempt_id.clone()),
                    scheduled_ts: claim.scheduled_ts,
                    missed_count: claim.missed_count,
                    outcome: TurnTickOutcome::SkippedMissed,
                    delivery_file: None,
                    error: None,
                });
                continue;
            }
            if job.platform != "local" {
                let error = format!("delivery to {} is not wired in this build", job.platform);
                let store = Self::open_store(home)?;
                store.finish_claim(
                    &job.id,
                    &claim.token,
                    &claim.attempt_id,
                    false,
                    None,
                    Some(&error),
                    now,
                )?;
                fired.push(TurnDueJob {
                    job: claim.job.clone(),
                    attempt_id: Some(claim.attempt_id.clone()),
                    scheduled_ts: claim.scheduled_ts,
                    missed_count: claim.missed_count,
                    outcome: TurnTickOutcome::DeliveryFailed,
                    delivery_file: None,
                    error: Some(error),
                });
                continue;
            }
            let heartbeat = self.spawn_heartbeat(home, &job.id, &claim.token);
            let session_id = format!("cron-{}-{}", job.id, claim.attempt_id);
            let turn = self.port.run_turn(home, &session_id, &assembled).await;
            heartbeat.abort();
            let settled = self.settle_turn(home, &claim, false, turn, now)?;
            let outcome = settled.outcome;
            let delivery_file = settled.delivery_file;
            let error = settled.error;
            fired.push(TurnDueJob {
                job: claim.job,
                attempt_id: Some(claim.attempt_id),
                scheduled_ts: claim.scheduled_ts,
                missed_count: claim.missed_count,
                outcome,
                delivery_file,
                error,
            });
        }
        Ok(fired)
    }

    /// Execute one manual run end to end through the same port
    /// (dashboard trigger): non-local and assemble refusals happen
    /// before any claim; a lost claim reads back as paused /
    /// already-running; an executed run settles under the manual
    /// fence (pending slot and repeat budget untouched).
    pub async fn run_manual(
        &self,
        home: &Path,
        job: &Job,
        extra_prompt: Option<&str>,
        now: &Zoned,
    ) -> Result<ManualRunOutcome, ManualRunRefusal> {
        if job.platform != "local" {
            return Err(ManualRunRefusal::NotWired(format!(
                "delivery to {} is not wired in this build; job not run, nothing changed",
                job.platform
            )));
        }
        let assembled = self
            .port
            .assemble(home, job, extra_prompt)
            .await
            .map_err(ManualRunRefusal::Blocked)?;
        let claim = {
            let store =
                Self::open_store(home).map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
            store
                .claim_manual(&job.id, &self.owner, now, self.claim_ttl_seconds)
                .map_err(|e| ManualRunRefusal::Store(e.to_string()))?
        };
        let Some(claim) = claim else {
            let fresh =
                jobs_fresh(home, &job.id).map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
            let now_s = now.timestamp().as_second();
            let running = fresh.claim_token.is_some()
                && fresh
                    .claim_expires_ts
                    .is_some_and(|expires| expires > now_s);
            let reason = if running {
                "job is already running"
            } else if !fresh.enabled || fresh.state == crate::store::JobState::Paused {
                "job is paused"
            } else {
                "job is not runnable"
            };
            return Err(ManualRunRefusal::NotRunnable(reason.to_owned()));
        };
        let heartbeat = self.spawn_heartbeat(home, &job.id, &claim.token);
        let session_id = format!("cron-{}-{}", job.id, claim.attempt_id);
        let turn = self.port.run_turn(home, &session_id, &assembled).await;
        heartbeat.abort();
        let settled = self
            .settle_turn(home, &claim, true, turn, now)
            .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
        let outcome = settled.outcome;
        let delivery_file = settled.delivery_file;
        let error = settled.error;
        let text = settled.text;
        let success = matches!(
            outcome,
            TurnTickOutcome::Delivered | TurnTickOutcome::Silent
        );
        Ok(ManualRunOutcome {
            job: jobs_fresh(home, &job.id).map_err(|e| ManualRunRefusal::Store(e.to_string()))?,
            attempt_id: claim.attempt_id.clone(),
            success,
            output: text,
            delivery_file,
            error,
        })
    }
}

/// Fresh snapshot of one job in a short-lived store scope.
fn jobs_fresh(home: &Path, job_id: &str) -> CronResult<Job> {
    AgentCronRunner::open_store(home)?
        .get_job(job_id)?
        .ok_or_else(|| CronError::NotFound(format!("job {job_id} vanished")))
}
