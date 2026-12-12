//! Store-level hardening: job-id charset at the boundary, claim
//! release with slot restore, expired-claim recovery, owner drain
//! settle, and the writer-lock fd lifecycle (open/drop must not
//! leak fds). All DBs are TempDir-owned; no ports bound.

use hermes_cron::store::{CronStore, NewJob};
use hermes_cron::{Schedule, validate_job_id};
use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};
use tempfile::TempDir;

fn at(secs: i64) -> ZonedDateTime {
    Timestamp::new(secs, 0)
        .unwrap()
        .to_zoned_datetime(TimeZone::UTC)
}

const T0: i64 = 1_767_225_600;
const HOUR: i64 = 3600;

fn open(dir: &TempDir) -> CronStore {
    CronStore::open(&dir.path().join("cron.db")).unwrap()
}

#[test]
fn job_id_charset_is_enforced_at_the_store_boundary() {
    for good in ["abc123", "aB3_-X", "x"] {
        assert!(validate_job_id(good).is_ok(), "{good}");
    }
    for bad in ["", "../evil", "a/b", "a.b", ".hidden", "a b", "ü"] {
        assert!(validate_job_id(bad).is_err(), "{bad:?}");
    }
    let too_long = "a".repeat(65);
    assert!(validate_job_id(&too_long).is_err());

    let dir = TempDir::new().unwrap();
    let store = open(&dir);
    let mut evil = NewJob::prompt(Schedule::interval(60).unwrap(), "x");
    evil.id = Some("../evil".into());
    assert!(store.create_job(&evil, &at(T0)).is_err());
    let mut good = NewJob::prompt(Schedule::interval(60).unwrap(), "x");
    good.id = Some("good_id-1".into());
    assert_eq!(store.create_job(&good, &at(T0)).unwrap().id, "good_id-1");
}

#[test]
fn release_claim_restores_the_slot_and_spends_no_repeat_budget() {
    let dir = TempDir::new().unwrap();
    let store = open(&dir);
    let mut input = NewJob::prompt(Schedule::interval(60).unwrap(), "x");
    input.repeat_times = Some(3);
    let job = store.create_job(&input, &at(T0)).unwrap();
    let claim = store
        .claim_due(&job.id, "owner-a", &at(T0 + HOUR), 300, true)
        .unwrap()
        .expect("claim wins");
    assert_eq!(claim.scheduled_ts, T0 + HOUR);
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(
        row.next_due_ts,
        Some(T0 + 2 * HOUR),
        "claim advanced the slot"
    );

    store
        .release_claim(
            &job.id,
            &claim.token,
            &claim.attempt_id,
            "job changed during run setup; released for re-assemble",
            Some(claim.scheduled_ts),
            &at(T0 + HOUR + 5),
        )
        .unwrap();
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.claim_token, None);
    assert_eq!(row.next_due_ts, Some(T0 + HOUR), "slot restored");
    assert_eq!(row.repeat_completed, 0, "release spends no budget");
    let rows = store.list_attempts(&job.id).unwrap();
    assert_eq!(rows[0].status, "failed");
    assert!(
        rows[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("job changed during run setup")
    );

    // The restored slot is claimable again at the same instant.
    let reclaim = store
        .claim_due(&job.id, "owner-a", &at(T0 + HOUR + 6), 300, true)
        .unwrap()
        .expect("reclaim wins");
    assert!(reclaim.fire);
    assert_ne!(reclaim.attempt_id, claim.attempt_id);
}

#[test]
fn release_claim_with_a_stale_token_is_refused() {
    let dir = TempDir::new().unwrap();
    let store = open(&dir);
    let job = store
        .create_job(
            &NewJob::prompt(Schedule::interval(60).unwrap(), "x"),
            &at(T0),
        )
        .unwrap();
    let claim = store
        .claim_due(&job.id, "owner-a", &at(T0 + HOUR), 300, true)
        .unwrap()
        .expect("claim wins");
    let err = store
        .release_claim(
            &job.id,
            "not-the-token",
            &claim.attempt_id,
            "released",
            Some(claim.scheduled_ts),
            &at(T0 + HOUR + 5),
        )
        .unwrap_err();
    assert!(err.to_string().contains("claim lost"), "{err}");
    let rows = store.list_attempts(&job.id).unwrap();
    assert_eq!(rows[0].status, "claimed", "refused release changes nothing");
}

#[test]
fn recover_expired_claims_settles_only_expired_leases() {
    let dir = TempDir::new().unwrap();
    let store = open(&dir);
    let job = store
        .create_job(
            &NewJob::prompt(Schedule::interval(60).unwrap(), "x"),
            &at(T0),
        )
        .unwrap();
    let claim = store
        .claim_manual(&job.id, "dead-owner", &at(T0), 60)
        .unwrap()
        .expect("manual claim wins");

    // Lease still live: recovery is a no-op.
    let none = store.recover_expired_claims(&at(T0 + 30)).unwrap();
    assert!(none.is_empty());
    assert_eq!(store.list_attempts(&job.id).unwrap()[0].status, "claimed");

    // Lease passed: recovered, attempt failed naming the expiry.
    let recovered = store.recover_expired_claims(&at(T0 + 120)).unwrap();
    assert_eq!(recovered, vec![(job.id.clone(), claim.attempt_id.clone())]);
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.claim_token, None);
    let attempt = &store.list_attempts(&job.id).unwrap()[0];
    assert_eq!(attempt.status, "failed");
    assert!(
        attempt
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("claim lease expired"),
        "{:?}",
        attempt.error
    );
}

#[test]
fn settle_own_claims_touches_only_the_named_owner() {
    let dir = TempDir::new().unwrap();
    let store = open(&dir);
    let mine = store
        .create_job(
            &NewJob::prompt(Schedule::interval(60).unwrap(), "mine"),
            &at(T0),
        )
        .unwrap();
    let theirs = store
        .create_job(
            &NewJob::prompt(Schedule::interval(60).unwrap(), "theirs"),
            &at(T0),
        )
        .unwrap();
    store
        .claim_manual(&mine.id, "ticker-1", &at(T0), 300)
        .unwrap()
        .expect("my claim");
    let their_claim = store
        .claim_manual(&theirs.id, "ticker-2", &at(T0), 300)
        .unwrap()
        .expect("their claim");

    let settled = store
        .settle_own_claims("ticker-1", "daemon shutting down", &at(T0 + 10))
        .unwrap();
    assert_eq!(settled, vec![mine.id.clone()]);
    assert_eq!(store.list_attempts(&mine.id).unwrap()[0].status, "failed");
    assert_eq!(
        store.list_attempts(&mine.id).unwrap()[0].error.as_deref(),
        Some("daemon shutting down")
    );
    // The other owner's claim and attempt are untouched.
    let their_rows = store.list_attempts(&theirs.id).unwrap();
    assert_eq!(their_rows[0].status, "claimed");
    assert_eq!(their_rows[0].id, their_claim.attempt_id);
    let row = store.get_job(&theirs.id).unwrap().unwrap();
    assert_eq!(row.claim_owner.as_deref(), Some("ticker-2"));
}

// The fd-lifecycle loop test lives in `fd_leak.rs` (its own test
// binary) so parallel tests cannot churn the fd count mid-measure.
