//! CronStore CRUD + CAS claim: races, leases, heartbeat/finish fences,
//! pause gates, stale-claim reclaim. All DBs are TempDir-owned.

use std::sync::Arc;

use hermes_cron::store::{CronStore, NewJob};
use hermes_cron::{CronError, JobState, Schedule};
use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};
use tempfile::TempDir;

fn at(secs: i64) -> ZonedDateTime {
    Timestamp::new(secs, 0)
        .unwrap()
        .to_zoned_datetime(TimeZone::UTC)
}

const T0: i64 = 1_767_225_600; // 2026-01-01T00:00:00Z

fn open() -> (TempDir, Arc<CronStore>) {
    let dir = TempDir::new().unwrap();
    let store = CronStore::open(&dir.path().join("cron.db")).unwrap();
    (dir, Arc::new(store))
}

fn interval_job(minutes: i64) -> NewJob {
    NewJob::prompt(Schedule::interval(minutes).unwrap(), "hello")
}

#[test]
fn crud_round_trip() {
    let (_dir, store) = open();
    let created = store.create_job(&interval_job(30), &at(T0)).unwrap();
    assert!(created.enabled);
    assert_eq!(created.state, JobState::Scheduled);
    assert_eq!(created.next_due_ts, Some(T0 + 30 * 60));

    let fetched = store.get_job(&created.id).unwrap().unwrap();
    assert_eq!(fetched, created);
    assert_eq!(store.list_jobs().unwrap().len(), 1);

    assert!(store.delete_job(&created.id).unwrap());
    assert!(store.get_job(&created.id).unwrap().is_none());
    assert!(
        !store.delete_job(&created.id).unwrap(),
        "second delete: no row"
    );
}

#[test]
fn create_rejects_bad_tz_bad_expr_and_stale_once() {
    let (_dir, store) = open();

    let mut bad_tz = interval_job(5);
    bad_tz.tz = "Nowhere/Special".into();
    assert!(matches!(
        store.create_job(&bad_tz, &at(T0)),
        Err(CronError::InvalidTimezone(_))
    ));

    assert!(matches!(
        Schedule::cron("not a cron"),
        Err(CronError::InvalidSchedule(_))
    ));
    assert!(matches!(
        Schedule::interval(0),
        Err(CronError::InvalidSchedule(_))
    ));

    let stale_once = NewJob::prompt(Schedule::once(&at(T0 - 3600)), "late");
    assert!(matches!(
        store.create_job(&stale_once, &at(T0)),
        Err(CronError::InvalidSchedule(_))
    ));
    assert_eq!(
        store.list_jobs().unwrap().len(),
        0,
        "nothing invalid stored"
    );
}

#[test]
fn claim_only_when_due_and_wins_once() {
    let (_dir, store) = open();
    let job = store.create_job(&interval_job(5), &at(T0)).unwrap();

    // Not yet due.
    assert!(
        store
            .claim_due(&job.id, "owner-a", &at(T0 + 60), 300, true)
            .unwrap()
            .is_none()
    );
    // Due: first claim wins, attempt row already persisted (ledger-before-send).
    let claim = store
        .claim_due(&job.id, "owner-a", &at(T0 + 301), 300, true)
        .unwrap()
        .expect("due claim wins");
    assert!(claim.fire);
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].id, claim.attempt_id);
    assert_eq!(attempts[0].status, "claimed");
    // Second claim at the same instant loses (live lease).
    assert!(
        store
            .claim_due(&job.id, "owner-b", &at(T0 + 301), 300, true)
            .unwrap()
            .is_none()
    );
    // Unknown job loses quietly (Python parity).
    assert!(
        store
            .claim_due("nope", "owner-a", &at(T0 + 301), 300, true)
            .unwrap()
            .is_none()
    );
}

#[test]
fn claim_race_two_threads_one_wins() {
    let (_dir, store) = open();
    let job = store.create_job(&interval_job(1), &at(T0)).unwrap();
    let due = at(T0 + 61);
    let results: Vec<bool> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|n| {
                let store = store.clone();
                let id = job.id.clone();
                let due = due.clone();
                scope.spawn(move || {
                    store
                        .claim_due(&id, &format!("owner-{n}"), &due, 300, true)
                        .unwrap()
                        .is_some()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(
        results.iter().filter(|won| **won).count(),
        1,
        "exactly one racing claim wins: {results:?}"
    );
    assert_eq!(store.list_attempts(&job.id).unwrap().len(), 1);
}

#[test]
fn stale_claim_reclaimable_after_lease_expiry() {
    let (_dir, store) = open();
    let job = store.create_job(&interval_job(1), &at(T0)).unwrap();
    let first = store
        .claim_due(&job.id, "owner-a", &at(T0 + 61), 300, true)
        .unwrap()
        .unwrap();
    // Lease (300 s from T0+61) expired by T0+362; next slot (T0+120) also due.
    let second = store
        .claim_due(&job.id, "owner-b", &at(T0 + 362), 300, true)
        .unwrap()
        .expect("expired lease is reclaimable");
    assert_ne!(second.token, first.token);
}

#[test]
fn heartbeat_and_finish_are_token_fenced() {
    let (_dir, store) = open();
    let job = store.create_job(&interval_job(1), &at(T0)).unwrap();
    let claim = store
        .claim_due(&job.id, "owner-a", &at(T0 + 61), 300, true)
        .unwrap()
        .unwrap();

    assert!(
        !store
            .heartbeat_claim(
                &job.id,
                "wrong-token",
                &claim.attempt_id,
                &at(T0 + 100),
                300
            )
            .unwrap()
    );
    // Right token, wrong attempt id: still fenced out.
    assert!(
        !store
            .heartbeat_claim(&job.id, &claim.token, "wrong-attempt", &at(T0 + 100), 300)
            .unwrap()
    );
    assert!(
        store
            .heartbeat_claim(&job.id, &claim.token, &claim.attempt_id, &at(T0 + 100), 300)
            .unwrap()
    );
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.claim_expires_ts, Some(T0 + 400));

    let err = store.finish_claim(
        &job.id,
        "wrong-token",
        &claim.attempt_id,
        true,
        None,
        None,
        &at(T0 + 120),
    );
    assert!(matches!(err, Err(CronError::ClaimLost(_))), "got {err:?}");

    store
        .finish_claim(
            &job.id,
            &claim.token,
            &claim.attempt_id,
            true,
            Some("receipt-1"),
            None,
            &at(T0 + 120),
        )
        .unwrap();
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.claim_token, None, "claim cleared on finish");
    assert_eq!(row.last_status.as_deref(), Some("ok"));
    let attempts = store.list_attempts(&job.id).unwrap();
    assert_eq!(attempts[0].status, "delivered");
    assert_eq!(attempts[0].receipt_id.as_deref(), Some("receipt-1"));
}

#[test]
fn finish_completes_once_job() {
    let (_dir, store) = open();
    let job = store
        .create_job(
            &NewJob::prompt(Schedule::once(&at(T0 + 600)), "once"),
            &at(T0),
        )
        .unwrap();
    let claim = store
        .claim_due(&job.id, "owner-a", &at(T0 + 600), 300, true)
        .unwrap()
        .unwrap();
    store
        .finish_claim(
            &job.id,
            &claim.token,
            &claim.attempt_id,
            true,
            None,
            None,
            &at(T0 + 605),
        )
        .unwrap();
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.state, JobState::Completed);
    assert_eq!(row.next_due_ts, None);
    // Completed jobs never claim again.
    assert!(
        store
            .claim_due(&job.id, "owner-b", &at(T0 + 610), 300, true)
            .unwrap()
            .is_none()
    );
}

#[test]
fn paused_job_cannot_claim_until_resumed() {
    let (_dir, store) = open();
    let mut input = interval_job(1);
    input.enabled = false;
    let job = store.create_job(&input, &at(T0)).unwrap();
    assert_eq!(job.state, JobState::Paused);
    assert!(
        store
            .claim_due(&job.id, "owner-a", &at(T0 + 61), 300, true)
            .unwrap()
            .is_none(),
        "paused jobs do not claim"
    );

    store.resume_job(&job.id, &at(T0 + 30)).unwrap();
    let claim = store
        .claim_due(&job.id, "owner-a", &at(T0 + 61), 300, true)
        .unwrap();
    assert!(claim.is_some(), "resumed job claims at its kept slot");

    store.pause_job(&job.id, &at(T0 + 70)).unwrap();
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert!(!row.enabled);
    assert_eq!(row.state, JobState::Paused);
}

#[test]
fn sibling_database_basenames_refused() {
    let dir = TempDir::new().unwrap();
    for name in ["state.db", "credentials.db", "metrics.db"] {
        let err = CronStore::open(&dir.path().join(name));
        assert!(err.is_err(), "{name} must be refused");
    }
    // The owned name opens fine.
    assert!(CronStore::open(&dir.path().join("cron.db")).is_ok());
}
