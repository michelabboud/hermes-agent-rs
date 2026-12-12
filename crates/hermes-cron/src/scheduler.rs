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
//! reopened scope (ownership loss cancels the turn), then settles:
//! local output goes to a temp file in the verified output dir,
//! the claim finishes `delivered` FIRST, and only then is the temp
//! renamed to `<home>/cron/output/<job>/<ts>-<attempt>.md` with the
//! path as receipt; `[SILENT]` finishes
//! delivered with no file; a first-line `[CRON_FAILURE]` finishes
//! failed with its evidence; turn errors finish failed with the
//! error text; non-local platforms finish failed naming the
//! platform (never fake-delivered, and the turn never runs).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_contracts::{DeliveryPort, OutboundMessage};
use jiff::ZonedDateTime as Zoned;
use tokio_util::sync::CancellationToken;

use crate::store::{ClaimedJob, CronStore, Job, validate_job_id};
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
        let started = Instant::now();
        let mut fired = Vec::new();
        for job_id in self.store.due_job_ids(now)? {
            // Fresh clock per job: serial deliveries must not start
            // later claims already part-expired by one shared tick
            // timestamp.
            let claim_now = fresh_now(now, started);
            let Some(claim) = self.store.claim_due(
                &job_id,
                &self.owner,
                &claim_now,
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
                    &fresh_now(now, started),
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
                        &fresh_now(now, started),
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
                        &fresh_now(now, started),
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
    /// Profile preflight failed (e.g. missing API key) before any
    /// claim: nothing ran, no attempt booked.
    Preflight(String),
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

/// Fresh per-job clock for one tick: the tick instant advanced by
/// the wall time elapsed since the tick started, so a later serial
/// job's claim lease is stamped from when that job actually starts
/// instead of the shared tick timestamp (which could already be
/// part-expired for jobs queued behind long turns).
fn fresh_now(tick_now: &Zoned, started: Instant) -> Zoned {
    let elapsed = started.elapsed();
    let secs = i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX);
    let nanos = i32::try_from(elapsed.subsec_nanos()).unwrap_or(i32::MAX);
    tick_now
        .checked_add(jiff::SignedDuration::new(secs, nanos))
        .unwrap_or_else(|_| tick_now.clone())
}

/// Whether the claimed row differs from the scanned snapshot in
/// anything the assembled prompt or the delivery depends on
/// (prompt body, platform, target, skills). The store has no
/// revision column, so these fields are the revision proxy.
fn job_changed(scanned: &Job, claimed: &Job) -> bool {
    scanned.payload != claimed.payload
        || scanned.platform != claimed.platform
        || scanned.target != claimed.target
        || scanned.skills != claimed.skills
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

    /// Verified canonical output dir for one job: the job id must
    /// be a single safe path component (store-boundary charset),
    /// and the job dir — created when absent — must canonicalize
    /// to a direct child of the canonical output root, so a
    /// symlinked job dir escaping the root is refused instead of
    /// followed.
    fn verified_output_dir(home: &Path, job_id: &str) -> Result<PathBuf, String> {
        validate_job_id(job_id)
            .map_err(|e| format!("refusing output for invalid job id {job_id:?}: {e}"))?;
        let output_root = home.join("cron").join("output");
        std::fs::create_dir_all(&output_root)
            .map_err(|e| format!("cannot create output dir {}: {e}", output_root.display()))?;
        let canonical_root = output_root
            .canonicalize()
            .map_err(|e| format!("cannot resolve output dir {}: {e}", output_root.display()))?;
        let job_dir = output_root.join(job_id);
        if job_dir.symlink_metadata().is_ok() {
            let canonical = job_dir
                .canonicalize()
                .map_err(|e| format!("cannot resolve output dir {}: {e}", job_dir.display()))?;
            if canonical.parent() != Some(canonical_root.as_path()) {
                return Err(format!(
                    "refusing output dir {}: it resolves to {}, outside the verified output root {}",
                    job_dir.display(),
                    canonical.display(),
                    canonical_root.display()
                ));
            }
            if !canonical.is_dir() {
                return Err(format!(
                    "refusing output dir {}: {} is not a directory",
                    job_dir.display(),
                    canonical.display()
                ));
            }
            Ok(canonical)
        } else {
            std::fs::create_dir(&job_dir)
                .map_err(|e| format!("cannot create output dir {}: {e}", job_dir.display()))?;
            let canonical = job_dir
                .canonicalize()
                .map_err(|e| format!("cannot resolve output dir {}: {e}", job_dir.display()))?;
            if canonical.parent() != Some(canonical_root.as_path()) {
                return Err(format!(
                    "refusing output dir {}: it resolves outside the verified output root",
                    job_dir.display()
                ));
            }
            Ok(canonical)
        }
    }

    /// Write turn output to an attempt-specific temp file inside
    /// the verified output dir. Returns `(temp, final_canonical,
    /// final_lexical)`: the caller finishes the claim FIRST (with
    /// the lexical final path as receipt) and renames temp into
    /// place only on success — a lost claim therefore publishes
    /// nothing. The final name carries the attempt id, so rival
    /// attempts can never overwrite each other.
    #[allow(clippy::too_many_arguments)]
    fn prepare_output_temp(
        home: &Path,
        job_id: &str,
        scheduled_ts: i64,
        attempt_id: &str,
        text: &str,
    ) -> Result<(PathBuf, PathBuf, PathBuf), String> {
        let dir = Self::verified_output_dir(home, job_id)?;
        let temp = dir.join(format!(".{scheduled_ts}.{attempt_id}.tmp"));
        let write_result = (|| -> Result<(), String> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .map_err(|e| format!("cannot create output temp {}: {e}", temp.display()))?;
            file.write_all(text.as_bytes())
                .map_err(|e| format!("cannot write output temp {}: {e}", temp.display()))?;
            file.sync_all()
                .map_err(|e| format!("cannot sync output temp {}: {e}", temp.display()))?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temp);
            return Err(error);
        }
        let final_name = format!("{scheduled_ts}-{attempt_id}.md");
        let final_canonical = dir.join(&final_name);
        let final_lexical = home
            .join("cron")
            .join("output")
            .join(job_id)
            .join(&final_name);
        Ok((temp, final_canonical, final_lexical))
    }

    /// Claim heartbeat loop: reopen the store per beat so no writer
    /// lock is ever held across the turn. A store-open failure is
    /// transient (retried next beat); ownership loss (`Ok(false)`)
    /// or a heartbeat store error cancels `cancel`, which drops
    /// the turn future in [`Self::run_turn_guarded`].
    async fn heartbeat_loop(
        home: PathBuf,
        job_id: String,
        token: String,
        ttl: i64,
        interval: Duration,
        cancel: CancellationToken,
    ) {
        let db = home.join("cron.db");
        loop {
            tokio::time::sleep(interval).await;
            if cancel.is_cancelled() {
                return;
            }
            let store = match CronStore::open(&db) {
                Ok(store) => store,
                Err(_) => continue, // transient store-open failure
            };
            match store.heartbeat_claim(&job_id, &token, &Zoned::now(), ttl) {
                Ok(true) => {}
                Ok(false) => {
                    cancel.cancel();
                    return;
                }
                Err(_) => {
                    cancel.cancel();
                    return;
                }
            }
        }
    }

    /// Run one turn raced against claim-ownership loss: when the
    /// heartbeat reports the claim gone, the token fires and the
    /// turn future is dropped (cancelled) instead of running to
    /// completion against a claim we no longer own. The heartbeat
    /// task is aborted and awaited — never detached on drop.
    async fn run_turn_guarded(
        &self,
        home: &Path,
        job_id: &str,
        token: &str,
        session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        let cancel = CancellationToken::new();
        let heartbeat = tokio::spawn(Self::heartbeat_loop(
            home.to_path_buf(),
            job_id.to_owned(),
            token.to_owned(),
            self.claim_ttl_seconds,
            self.heartbeat_interval,
            cancel.clone(),
        ));
        let turn = tokio::select! {
            result = self.port.run_turn(home, session_id, prompt) => result,
            _ = cancel.cancelled() => {
                Err("claim lost during turn; turn cancelled".to_owned())
            }
        };
        heartbeat.abort();
        let _ = heartbeat.await;
        turn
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
                // Publish-after-claim: stage the temp file, finish
                // the claim FIRST (the receipt names only the
                // winning attempt's final path), and rename into
                // place only when the finish succeeded. A lost
                // claim deletes the temp and publishes nothing.
                match Self::prepare_output_temp(
                    home,
                    &claim.job.id,
                    claim.scheduled_ts,
                    &claim.attempt_id,
                    &text,
                ) {
                    Ok((temp, final_canonical, final_lexical)) => {
                        let receipt = final_lexical.display().to_string();
                        match finish(true, Some(&receipt), None) {
                            Ok(()) => {
                                if let Err(rename_error) = std::fs::rename(&temp, &final_canonical)
                                {
                                    let _ = std::fs::remove_file(&temp);
                                    return Ok(SettledTurn {
                                        outcome: TurnTickOutcome::Delivered,
                                        delivery_file: Some(final_lexical.clone()),
                                        error: Some(format!(
                                            "attempt settled delivered with receipt {} but publishing the output file failed: {rename_error}",
                                            final_lexical.display()
                                        )),
                                        text: Some(text),
                                    });
                                }
                                Ok(SettledTurn {
                                    outcome: TurnTickOutcome::Delivered,
                                    delivery_file: Some(final_lexical),
                                    error: None,
                                    text: Some(text),
                                })
                            }
                            Err(error) => {
                                let _ = std::fs::remove_file(&temp);
                                Err(error)
                            }
                        }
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
    /// turn) -> re-read check: when the claimed row differs from
    /// the scanned snapshot (edited during setup), the claim is
    /// released untouched (slot restored) and the job is
    /// re-assembled and re-claimed once from the fresh row; a
    /// second mismatch books an honest `failed` attempt -> guarded
    /// turn (ownership loss cancels it) -> settle in a fresh scope.
    /// Every claim/settle stamps a fresh clock (`now` plus elapsed
    /// tick time), never the shared tick timestamp. A preflight
    /// failure (missing API key) errors before any job is touched
    /// so the caller can skip the profile tick without burning
    /// attempts. Non-local jobs settle `failed` naming the
    /// platform and never run a turn.
    pub async fn tick_profile(&self, home: &Path, now: &Zoned) -> CronResult<Vec<TurnDueJob>> {
        self.port
            .preflight(home)
            .await
            .map_err(|e| CronError::InvalidState("cron turn preflight".into(), e))?;
        let started = Instant::now();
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
        'jobs: for scanned in due {
            let mut job = scanned;
            let mut assembled = match self.port.assemble(home, &job, None).await {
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
                    continue 'jobs;
                }
            };
            for round in 0..2u8 {
                let claim_now = fresh_now(now, started);
                let claim = {
                    let store = Self::open_store(home)?;
                    store.claim_due(
                        &job.id,
                        &self.owner,
                        &claim_now,
                        self.claim_ttl_seconds,
                        self.catch_up_missed,
                    )?
                };
                let Some(claim) = claim else {
                    continue 'jobs; // lost the CAS to a racing ticker/holder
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
                    continue 'jobs;
                }
                if job_changed(&job, &claim.job) {
                    if round == 0 {
                        let released_attempt = claim.attempt_id.clone();
                        {
                            let store = Self::open_store(home)?;
                            store.release_claim(
                                &claim.job.id,
                                &claim.token,
                                &claim.attempt_id,
                                "job changed during run setup; released for re-assemble",
                                Some(claim.scheduled_ts),
                                &fresh_now(now, started),
                            )?;
                        }
                        match jobs_fresh(home, &claim.job.id) {
                            Ok(fresh) => job = fresh,
                            Err(error) => {
                                fired.push(TurnDueJob {
                                    job: claim.job.clone(),
                                    attempt_id: Some(released_attempt),
                                    scheduled_ts: claim.scheduled_ts,
                                    missed_count: claim.missed_count,
                                    outcome: TurnTickOutcome::DeliveryFailed,
                                    delivery_file: None,
                                    error: Some(format!("job vanished during run setup: {error}")),
                                });
                                continue 'jobs;
                            }
                        }
                        assembled = match self.port.assemble(home, &job, None).await {
                            Ok(prompt) => prompt,
                            Err(error) => {
                                fired.push(TurnDueJob {
                                    scheduled_ts: job.next_due_ts.unwrap_or(claim.scheduled_ts),
                                    job,
                                    attempt_id: Some(released_attempt),
                                    missed_count: claim.missed_count,
                                    outcome: TurnTickOutcome::AssembleFailed,
                                    delivery_file: None,
                                    error: Some(error),
                                });
                                continue 'jobs;
                            }
                        };
                        continue;
                    }
                    let error = "job changed during run setup".to_owned();
                    {
                        let store = Self::open_store(home)?;
                        store.finish_claim(
                            &claim.job.id,
                            &claim.token,
                            &claim.attempt_id,
                            false,
                            None,
                            Some(&error),
                            &fresh_now(now, started),
                        )?;
                    }
                    fired.push(TurnDueJob {
                        job: claim.job,
                        attempt_id: Some(claim.attempt_id),
                        scheduled_ts: claim.scheduled_ts,
                        missed_count: claim.missed_count,
                        outcome: TurnTickOutcome::TurnFailed,
                        delivery_file: None,
                        error: Some(error),
                    });
                    continue 'jobs;
                }
                if claim.job.platform != "local" {
                    let error = format!(
                        "delivery to {} is not wired in this build",
                        claim.job.platform
                    );
                    let store = Self::open_store(home)?;
                    store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        false,
                        None,
                        Some(&error),
                        &fresh_now(now, started),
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
                    continue 'jobs;
                }
                let session_id = format!("cron-{}-{}", claim.job.id, claim.attempt_id);
                let turn = self
                    .run_turn_guarded(home, &claim.job.id, &claim.token, &session_id, &assembled)
                    .await;
                let settled =
                    self.settle_turn(home, &claim, false, turn, &fresh_now(now, started))?;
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
                continue 'jobs;
            }
        }
        Ok(fired)
    }

    /// Execute one manual run end to end through the same port
    /// (dashboard trigger): non-local, preflight, and assemble
    /// refusals happen before any claim; a lost claim reads back
    /// as paused /
    /// already-running; an executed run settles under the manual
    /// fence (pending slot and repeat budget untouched). Like the
    /// tick path, a claim whose row no longer matches the assembled
    /// snapshot is released untouched and re-assembled once from
    /// the fresh row; a second mismatch settles an honest `failed`
    /// attempt (`job changed during run setup`).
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
        // Preflight (missing API key etc.) before any claim, like
        // the tick path: a configuration error must refuse without
        // burning an attempt, never settle a failed attempt.
        self.port
            .preflight(home)
            .await
            .map_err(ManualRunRefusal::Preflight)?;
        let started = Instant::now();
        let mut current = job.clone();
        let mut assembled = self
            .port
            .assemble(home, &current, extra_prompt)
            .await
            .map_err(ManualRunRefusal::Blocked)?;
        for round in 0..2u8 {
            let claim = {
                let store =
                    Self::open_store(home).map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                store
                    .claim_manual(
                        &current.id,
                        &self.owner,
                        &fresh_now(now, started),
                        self.claim_ttl_seconds,
                    )
                    .map_err(|e| ManualRunRefusal::Store(e.to_string()))?
            };
            let Some(claim) = claim else {
                let fresh = jobs_fresh(home, &current.id)
                    .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                let now_s = fresh_now(now, started).timestamp().as_second();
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
            if job_changed(&current, &claim.job) {
                if round == 0 {
                    {
                        let store = Self::open_store(home)
                            .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                        store
                            .release_claim(
                                &claim.job.id,
                                &claim.token,
                                &claim.attempt_id,
                                "job changed during run setup; released for re-assemble",
                                None,
                                &fresh_now(now, started),
                            )
                            .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                    }
                    current = jobs_fresh(home, &claim.job.id)
                        .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                    assembled = self
                        .port
                        .assemble(home, &current, extra_prompt)
                        .await
                        .map_err(ManualRunRefusal::Blocked)?;
                    continue;
                }
                let error = "job changed during run setup".to_owned();
                {
                    let store = Self::open_store(home)
                        .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                    store
                        .finish_claim_manual(
                            &claim.job.id,
                            &claim.token,
                            &claim.attempt_id,
                            false,
                            None,
                            Some(&error),
                            &fresh_now(now, started),
                        )
                        .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                }
                return Ok(ManualRunOutcome {
                    job: claim.job,
                    attempt_id: claim.attempt_id,
                    success: false,
                    output: None,
                    delivery_file: None,
                    error: Some(error),
                });
            }
            let session_id = format!("cron-{}-{}", claim.job.id, claim.attempt_id);
            let turn = self
                .run_turn_guarded(home, &claim.job.id, &claim.token, &session_id, &assembled)
                .await;
            let settled = self
                .settle_turn(home, &claim, true, turn, &fresh_now(now, started))
                .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
            let outcome = settled.outcome;
            let delivery_file = settled.delivery_file;
            let error = settled.error;
            let text = settled.text;
            let success = matches!(
                outcome,
                TurnTickOutcome::Delivered | TurnTickOutcome::Silent
            );
            return Ok(ManualRunOutcome {
                job: jobs_fresh(home, &claim.job.id)
                    .map_err(|e| ManualRunRefusal::Store(e.to_string()))?,
                attempt_id: claim.attempt_id.clone(),
                success,
                output: text,
                delivery_file,
                error,
            });
        }
        Err(ManualRunRefusal::Store(
            "manual run setup exhausted rescan rounds".into(),
        ))
    }

    /// Startup recovery for one profile: settle expired claims
    /// whose owner never finished (attempt `failed` naming the
    /// expiry, claim cleared). Returns the recovered
    /// `(job_id, attempt_id)` pairs for logging.
    pub fn recover_expired_claims(
        &self,
        home: &Path,
        now: &Zoned,
    ) -> CronResult<Vec<(String, String)>> {
        Self::open_store(home)?.recover_expired_claims(now)
    }

    /// Drain-settle this runner's own still-claimed attempts for
    /// one profile (daemon shutdown): each settles `failed` with
    /// `reason` where the claim token is still ours. Returns the
    /// job ids settled.
    pub fn settle_own_claims(
        &self,
        home: &Path,
        reason: &str,
        now: &Zoned,
    ) -> CronResult<Vec<String>> {
        Self::open_store(home)?.settle_own_claims(&self.owner, reason, now)
    }
}

/// Fresh snapshot of one job in a short-lived store scope.
fn jobs_fresh(home: &Path, job_id: &str) -> CronResult<Job> {
    AgentCronRunner::open_store(home)?
        .get_job(job_id)?
        .ok_or_else(|| CronError::NotFound(format!("job {job_id} vanished")))
}
