//! Tick delivery: coalesce-missed, catch-up-off skip, one-shot retirement,
//! and the ledger-before-send ordering proof (the fake port reads the
//! attempt row from the store DURING send and logs what it saw).

use std::sync::{Arc, Mutex};

use hermes_contracts::{
    ContractsError, ContractsResult, DeliveryPort, DeliveryReceipt, OutboundMessage,
};
use hermes_cron::store::{CronStore, NewJob};
use hermes_cron::{JobState, Schedule, Scheduler, TickOutcome};
use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};
use tempfile::TempDir;

fn at(secs: i64) -> ZonedDateTime {
    Timestamp::new(secs, 0)
        .unwrap()
        .to_zoned_datetime(TimeZone::UTC)
}

const T0: i64 = 1_767_225_600; // 2026-01-01T00:00:00Z
const HOUR: i64 = 3600;

/// Fake delivery port. When wired to the store it records, per send, the
/// attempt row visible at send time — the ordering proof.
struct FakeDelivery {
    log: Arc<Mutex<Vec<String>>>,
    store: Option<Arc<CronStore>>,
    fail: bool,
}

#[async_trait::async_trait]
impl DeliveryPort for FakeDelivery {
    async fn send(&self, message: OutboundMessage) -> ContractsResult<DeliveryReceipt> {
        if let Some(store) = &self.store {
            // key: cron:{job_id}:{attempt_id}
            let parts: Vec<&str> = message
                .idempotency_key
                .as_deref()
                .unwrap_or("")
                .split(':')
                .collect();
            let (job_id, attempt_id) = (parts[1], parts[2]);
            let attempts = store.list_attempts(job_id).unwrap();
            let seen = attempts
                .iter()
                .find(|a| a.id == attempt_id)
                .map(|a| a.status.clone())
                .unwrap_or_else(|| "MISSING".into());
            self.log.lock().unwrap().push(format!(
                "send:{}:{}->{}",
                message.platform, message.text, seen
            ));
        } else {
            self.log
                .lock()
                .unwrap()
                .push(format!("send:{}:{}", message.platform, message.text));
        }
        if self.fail {
            return Err(ContractsError::Backend("fake delivery failure".into()));
        }
        Ok(DeliveryReceipt {
            delivery_id: "fake-receipt-1".into(),
            platform_message_id: Some("fake-msg-1".into()),
        })
    }
}

fn setup(
    fail: bool,
    watch_store: bool,
) -> (TempDir, Arc<CronStore>, Arc<Mutex<Vec<String>>>, Scheduler) {
    let dir = TempDir::new().unwrap();
    let store = Arc::new(CronStore::open(&dir.path().join("cron.db")).unwrap());
    let log = Arc::new(Mutex::new(Vec::new()));
    let delivery: Arc<dyn DeliveryPort> = Arc::new(FakeDelivery {
        log: log.clone(),
        store: watch_store.then(|| store.clone()),
        fail,
    });
    let scheduler = Scheduler::new(store.clone(), delivery, "ticker-test");
    (dir, store, log, scheduler)
}

fn telegram_job(schedule: Schedule, payload: &str) -> NewJob {
    let mut job = NewJob::prompt(schedule, payload);
    job.platform = "telegram".into();
    job.target = "chat-42".into();
    job
}

#[tokio::test]
async fn tick_delivers_and_attempt_lands_before_send() {
    let (_dir, store, log, scheduler) = setup(false, true);
    let job = store
        .create_job(
            &telegram_job(Schedule::interval(60).unwrap(), "standup"),
            &at(T0),
        )
        .unwrap();
    // Due slot T0+1h; tick 10 minutes late (within grace).
    let fired = scheduler.tick_once(&at(T0 + HOUR + 600)).await.unwrap();
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].outcome, TickOutcome::Delivered);
    assert_eq!(fired[0].missed_count, 0);
    // Ordering proof: during send, the attempt row already existed as 'claimed'.
    assert_eq!(
        log.lock().unwrap().as_slice(),
        ["send:telegram:standup->claimed"],
        "ledger row must be committed before the send call"
    );
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts[0].status, "delivered");
    assert_eq!(attempts[0].receipt_id.as_deref(), Some("fake-receipt-1"));
    let row = store.get_job(&job.id).unwrap().unwrap();
    // Python claim advances from the tick instant (compute_next_run(schedule, now)).
    assert_eq!(
        row.next_due_ts,
        Some(T0 + HOUR + 600 + HOUR),
        "advanced past the fired slot"
    );
    assert_eq!(row.last_status.as_deref(), Some("ok"));
}

#[tokio::test]
async fn coalesce_missed_fires_once_and_books_the_rest() {
    let (_dir, store, log, scheduler) = setup(false, false);
    let job = store
        .create_job(
            &telegram_job(Schedule::interval(60).unwrap(), "hourly"),
            &at(T0),
        )
        .unwrap();
    // Machine off for 5.5 h: slots at +1h..+5h all due; fire ONCE, book 4 missed.
    let fired = scheduler
        .tick_once(&at(T0 + 5 * HOUR + 1800))
        .await
        .unwrap();
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].outcome, TickOutcome::Delivered);
    assert_eq!(
        fired[0].missed_count, 4,
        "5 due slots collapse to 1 fire + 4 missed"
    );
    assert_eq!(
        log.lock().unwrap().len(),
        1,
        "exactly one send for the backlog"
    );
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts[0].missed_count, 4);
    let row = store.get_job(&job.id).unwrap().unwrap();
    // Advanced from the tick instant past every missed slot.
    assert_eq!(
        row.next_due_ts,
        Some(T0 + 5 * HOUR + 1800 + HOUR),
        "advanced past all missed slots"
    );
}

#[tokio::test]
async fn catch_up_off_skips_past_grace_and_books_missed() {
    let (_dir, store, log, scheduler) = setup(false, false);
    let mut input = telegram_job(Schedule::interval(60).unwrap(), "hourly");
    input.catch_up = Some(false);
    let job = store.create_job(&input, &at(T0)).unwrap();
    let fired = scheduler
        .tick_once(&at(T0 + 5 * HOUR + 1800))
        .await
        .unwrap();
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].outcome, TickOutcome::SkippedMissed);
    assert!(
        log.lock().unwrap().is_empty(),
        "no send when catch-up is off"
    );
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts[0].status, "missed");
    assert_eq!(attempts[0].missed_count, 5, "all 5 slots booked missed");
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(
        row.next_due_ts,
        Some(T0 + 5 * HOUR + 1800 + HOUR),
        "fast-forwarded"
    );
    assert_eq!(row.last_status.as_deref(), Some("missed"));
}

#[tokio::test]
async fn stale_one_shot_retires_without_sending() {
    let (_dir, store, log, scheduler) = setup(false, false);
    let job = store
        .create_job(
            &telegram_job(Schedule::once(&at(T0 + 1800)), "reminder"),
            &at(T0),
        )
        .unwrap();
    // 2.5 h past the slot, well beyond the 120 s one-shot grace, no opt-in.
    let fired = scheduler.tick_once(&at(T0 + 3 * HOUR)).await.unwrap();
    assert_eq!(fired.len(), 1);
    assert_eq!(fired[0].outcome, TickOutcome::SkippedMissed);
    assert!(log.lock().unwrap().is_empty());
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(
        row.state,
        JobState::Completed,
        "retired, not silently deleted"
    );
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts[0].status, "missed");
    assert_eq!(attempts[0].missed_count, 1);
}

#[tokio::test]
async fn local_platform_is_save_only_no_port_call() {
    let (_dir, store, log, scheduler) = setup(false, false);
    let job = store
        .create_job(
            &NewJob::prompt(Schedule::interval(30).unwrap(), "note"),
            &at(T0),
        )
        .unwrap();
    let fired = scheduler.tick_once(&at(T0 + 1801)).await.unwrap();
    assert_eq!(fired[0].outcome, TickOutcome::Delivered);
    assert!(
        log.lock().unwrap().is_empty(),
        "local jobs never hit the port"
    );
    assert_eq!(store.list_attempts(&job.id).unwrap()[0].status, "delivered");
}

#[tokio::test]
async fn delivery_failure_is_booked_and_never_retried() {
    let (_dir, store, log, scheduler) = setup(true, false);
    let job = store
        .create_job(
            &telegram_job(Schedule::interval(60).unwrap(), "hourly"),
            &at(T0),
        )
        .unwrap();
    let fired = scheduler.tick_once(&at(T0 + HOUR + 60)).await.unwrap();
    assert_eq!(fired[0].outcome, TickOutcome::DeliveryFailed);
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts[0].status, "failed");
    assert!(
        attempts[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("fake delivery failure"),
        "error booked on the attempt"
    );
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.last_status.as_deref(), Some("delivery_failed"));
    assert_eq!(
        row.next_due_ts,
        Some(T0 + HOUR + 60 + HOUR),
        "slot consumed at-most-once"
    );
    // Re-tick at the same instant: nothing due, no retry send.
    let again = scheduler.tick_once(&at(T0 + HOUR + 60)).await.unwrap();
    assert!(again.is_empty());
    assert_eq!(log.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn idle_tick_claims_nothing() {
    let (_dir, store, _log, scheduler) = setup(false, false);
    store
        .create_job(
            &telegram_job(Schedule::interval(60).unwrap(), "hourly"),
            &at(T0),
        )
        .unwrap();
    let fired = scheduler.tick_once(&at(T0 + 60)).await.unwrap();
    assert!(fired.is_empty(), "not due yet");
}
