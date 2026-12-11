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
//! Skills divergence (documented): jobs may carry `skills`, which
//! manual runs (CLI/TUI/agent tool) preload into the turn prompt.
//! This ticker is delivery-only — it sends the stored payload
//! verbatim and never runs an agent turn — so tick-fired jobs do
//! not consume `skills` until an agent-running scheduler host
//! exists; manual runs are the consuming path in this build.
//!
//! Blocker (recorded, wave 8 research): the daemon must NOT spawn
//! this ticker as-is — delivery-only ticking would send prompt text
//! to platforms verbatim and settle local jobs `delivered` while
//! discarding agent output (fake success). Wiring real agent turns
//! needs, first: a turn factory reachable from the daemon (today
//! `make_transport`/`build_chat_context` are private to the
//! `hermes-cli` binary, and opening `state.db` there must respect
//! the Python-live diversion), an extracted approval gate so the
//! daemon never registers an ungated terminal tool (unattended runs
//! use a deny prompt, fail-closed), a production `DeliveryPort`,
//! and per-tick short-lived store scopes (a long-lived `Scheduler`
//! holds the `cron.db` writer lock for its whole life, unlike the
//! dashboard's per-request opens). Until those land, scheduled
//! jobs do not fire from the daemon and the dashboard says so
//! (`scheduler_active: false`, honest 501 on manual trigger).

use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::{DeliveryPort, OutboundMessage};
use jiff::ZonedDateTime as Zoned;

use crate::CronResult;
use crate::store::{ClaimedJob, CronStore, Job};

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
