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

#[test]
fn conditional_release_restores_slot_when_row_unchanged() {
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
    let restored = store
        .release_claim_if_unchanged(
            &job.id,
            &claim.token,
            &claim.attempt_id,
            "job changed during run setup; released for re-assemble",
            Some(claim.scheduled_ts),
            claim.advanced_next_due_ts,
            hermes_cron::schedule_payload_fingerprint(&claim.job),
            &at(T0 + HOUR + 5),
        )
        .unwrap();
    assert!(restored, "unchanged row restores the slot");
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(row.next_due_ts, Some(T0 + HOUR), "slot restored");
    assert_eq!(row.claim_token, None);
    assert_eq!(store.list_attempts(&job.id).unwrap()[0].status, "failed");
}

#[test]
fn conditional_release_preserves_operator_edit_made_during_claim() {
    // update_job never clears the claim token, so an operator
    // schedule edit can land mid-claim. The conditional release
    // must NOT restore the pre-edit slot over the operator's
    // recomputed next_due.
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
    let advanced = claim.advanced_next_due_ts.expect("recurring advance");
    // Operator edits the schedule while the claim is held.
    store
        .update_job(
            &job.id,
            &hermes_cron::JobPatch {
                schedule: Some(Schedule::interval(120).unwrap()),
                ..Default::default()
            },
            &at(T0 + HOUR + 10),
        )
        .unwrap();
    let edited = store.get_job(&job.id).unwrap().unwrap();
    let operator_due = edited.next_due_ts.expect("operator slot");
    assert_ne!(operator_due, advanced, "edit recomputed the slot");
    assert_eq!(
        edited.claim_token.as_deref(),
        Some(claim.token.as_str()),
        "edit preserves the token"
    );

    let restored = store
        .release_claim_if_unchanged(
            &job.id,
            &claim.token,
            &claim.attempt_id,
            "job changed during run setup; released for re-assemble",
            Some(claim.scheduled_ts),
            claim.advanced_next_due_ts,
            hermes_cron::schedule_payload_fingerprint(&claim.job),
            &at(T0 + HOUR + 20),
        )
        .unwrap();
    assert!(!restored, "edited row must not restore the old slot");
    let row = store.get_job(&job.id).unwrap().unwrap();
    assert_eq!(
        row.next_due_ts,
        Some(operator_due),
        "operator edit stands untouched"
    );
    assert_eq!(row.claim_token, None, "claim still released");
    let attempt = &store.list_attempts(&job.id).unwrap()[0];
    assert_eq!(attempt.status, "failed", "attempt settles honestly");
    assert_eq!(row.repeat_completed, 0, "release spends no budget");
}

#[test]
fn recovery_fails_every_claimed_row_after_takeover() {
    // Owner A claims and vanishes; the lease expires and owner B
    // takes over. The takeover settles A's superseded row failed
    // in the claim transaction (M1c); recovery of B's expired
    // claim then fails the still-claimed row (B's). Neither row
    // may strand in `claimed`.
    let dir = TempDir::new().unwrap();
    let store = open(&dir);
    let job = store
        .create_job(
            &NewJob::prompt(Schedule::interval(60).unwrap(), "x"),
            &at(T0),
        )
        .unwrap();
    let first = store
        .claim_manual(&job.id, "owner-a", &at(T0), 60)
        .unwrap()
        .expect("first claim wins");
    let second = store
        .claim_manual(&job.id, "owner-b", &at(T0 + 120), 60)
        .unwrap()
        .expect("takeover after expiry wins");
    assert_ne!(first.attempt_id, second.attempt_id);
    assert_eq!(store.list_attempts(&job.id).unwrap().len(), 2);

    let recovered = store.recover_expired_claims(&at(T0 + 500)).unwrap();
    assert_eq!(
        recovered,
        vec![(job.id.clone(), second.attempt_id.clone())],
        "recovery fails the still-claimed row: {recovered:?}"
    );
    let rows = store.list_attempts(&job.id).unwrap();
    let first_row = rows
        .iter()
        .find(|r| r.id == first.attempt_id)
        .expect("first attempt row");
    assert_eq!(first_row.status, "failed");
    assert!(
        first_row
            .error
            .as_deref()
            .is_some_and(|e| e.contains("superseded")),
        "takeover settled A: {first_row:?}"
    );
    assert!(
        rows.iter().all(|r| r.status == "failed"),
        "no claimed row strands: {rows:?}"
    );
    assert_eq!(store.get_job(&job.id).unwrap().unwrap().claim_token, None);
}

// The fd-lifecycle loop test lives in `fd_leak.rs` (its own test
// binary) so parallel tests cannot churn the fd count mid-measure.
