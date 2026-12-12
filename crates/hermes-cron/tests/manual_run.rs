//! CronStore manual-run slice: `update_job` patch semantics,
//! `claim_manual`/`finish_claim_manual` extra-fire transitions, and
//! the `skills` column round-trip. All DBs are TempDir-owned.

use hermes_cron::store::{CronStore, JobPatch, NewJob};
use hermes_cron::{JobState, Schedule};
use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};
use tempfile::TempDir;

fn at(secs: i64) -> ZonedDateTime {
    Timestamp::new(secs, 0)
        .unwrap()
        .to_zoned_datetime(TimeZone::UTC)
}

const T0: i64 = 1_767_225_600; // 2026-01-01T00:00:00Z

fn open() -> (TempDir, CronStore) {
    let dir = TempDir::new().unwrap();
    let store = CronStore::open(&dir.path().join("cron.db")).unwrap();
    (dir, store)
}

fn seed(store: &CronStore) -> hermes_cron::Job {
    let mut job = NewJob::prompt(Schedule::interval(30).unwrap(), "hello");
    job.name = Some("greeter".into());
    job.skills = vec![
        " demo ".into(),
        String::new(),
        "demo".into(),
        "other".into(),
    ];
    store.create_job(&job, &at(T0)).unwrap()
}

#[test]
fn skills_round_trip_canonicalized() {
    let (_dir, store) = open();
    let created = seed(&store);
    assert_eq!(created.skills, vec!["demo".to_owned(), "other".to_owned()]);
    let fetched = store.get_job(&created.id).unwrap().unwrap();
    assert_eq!(fetched.skills, created.skills);
    assert_eq!(store.list_jobs().unwrap()[0].skills, created.skills);
    // Empty prompt body is allowed only because skills are present.
    let mut skill_only = NewJob::prompt(Schedule::interval(5).unwrap(), "");
    skill_only.skills = vec!["demo".into()];
    let made = store.create_job(&skill_only, &at(T0)).unwrap();
    assert_eq!(made.payload, "");
    assert_eq!(made.skills, vec!["demo".to_owned()]);
    // …and rejected with neither prompt nor skills.
    let bare = NewJob::prompt(Schedule::interval(5).unwrap(), "  ");
    assert!(store.create_job(&bare, &at(T0)).is_err());
}

#[test]
fn update_job_patches_fields_and_clears() {
    let (_dir, store) = open();
    let created = seed(&store);
    let patch = JobPatch {
        name: Some("  ".into()), // blank name: no-op
        payload: Some("new body".into()),
        skills: Some(vec![]), // clear
        repeat_times: Some(Some(3)),
        ..JobPatch::default()
    };
    let updated = store.update_job(&created.id, &patch, &at(T0 + 10)).unwrap();
    assert_eq!(updated.name.as_deref(), Some("greeter"));
    assert_eq!(updated.payload, "new body");
    assert!(updated.skills.is_empty());
    assert_eq!(updated.repeat_times, Some(3));
    // Untouched fields keep their values; the slot does not move.
    assert_eq!(updated.next_due_ts, created.next_due_ts);
    // Clearing the repeat budget back to forever.
    let patch = JobPatch {
        repeat_times: Some(None),
        ..JobPatch::default()
    };
    let updated = store.update_job(&created.id, &patch, &at(T0 + 20)).unwrap();
    assert_eq!(updated.repeat_times, None);
    // Empty payload with no skills is refused and changes nothing.
    let patch = JobPatch {
        payload: Some("  ".into()),
        ..JobPatch::default()
    };
    assert!(store.update_job(&created.id, &patch, &at(T0 + 30)).is_err());
    assert_eq!(
        store.get_job(&created.id).unwrap().unwrap().payload,
        "new body"
    );
    // Missing job is NotFound-shaped.
    assert!(
        store
            .update_job("nope", &JobPatch::default(), &at(T0))
            .is_err()
    );
}

#[test]
fn update_job_schedule_change_recomputes_and_paused_stays_paused() {
    let (_dir, store) = open();
    let created = seed(&store);
    store.pause_job(&created.id, &at(T0)).unwrap();
    let patch = JobPatch {
        schedule: Some(Schedule::interval(90).unwrap()),
        ..JobPatch::default()
    };
    let updated = store.update_job(&created.id, &patch, &at(T0 + 60)).unwrap();
    assert_eq!(updated.state, JobState::Paused);
    assert!(!updated.enabled);
    assert_eq!(updated.next_due_ts, Some(T0 + 60 + 90 * 60));
    // Bad repeat and bad zone change nothing.
    let bad = JobPatch {
        repeat_times: Some(Some(0)),
        ..JobPatch::default()
    };
    assert!(store.update_job(&created.id, &bad, &at(T0)).is_err());
    let bad_tz = JobPatch {
        tz: Some("Nowhere/Special".into()),
        ..JobPatch::default()
    };
    assert!(store.update_job(&created.id, &bad_tz, &at(T0)).is_err());
    assert_eq!(
        store.get_job(&created.id).unwrap().unwrap().next_due_ts,
        updated.next_due_ts
    );
}

#[test]
fn claim_manual_wins_not_yet_due_and_finish_preserves_slot_and_budget() {
    let (_dir, store) = open();
    let created = seed(&store);
    // Not yet due (next slot T0+1800): manual claim still wins.
    let claim = store
        .claim_manual(&created.id, "tester", &at(T0 + 5), 300)
        .unwrap()
        .expect("manual claim wins");
    assert!(claim.fire);
    assert_eq!(claim.scheduled_ts, T0 + 5);
    // A second manual claim loses while the lease is live.
    assert!(
        store
            .claim_manual(&created.id, "tester-2", &at(T0 + 6), 300)
            .unwrap()
            .is_none()
    );
    // Heartbeat extends under the token + attempt fence.
    assert!(
        store
            .heartbeat_claim(
                &created.id,
                &claim.token,
                &claim.attempt_id,
                &at(T0 + 100),
                300
            )
            .unwrap()
    );
    store
        .finish_claim_manual(
            &created.id,
            &claim.token,
            &claim.attempt_id,
            true,
            None,
            None,
            &at(T0 + 120),
        )
        .unwrap();
    let row = store.get_job(&created.id).unwrap().unwrap();
    assert_eq!(row.last_status.as_deref(), Some("ok"));
    assert_eq!(row.last_run_ts, Some(T0 + 120));
    // Extra-fire: budget untouched, pending slot preserved.
    assert_eq!(row.repeat_completed, 0);
    assert_eq!(row.next_due_ts, created.next_due_ts);
    assert_eq!(row.state, JobState::Scheduled);
    let attempts = store.list_attempts(&created.id).unwrap();
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].status, "delivered");
}

#[test]
fn claim_manual_refuses_paused_and_finish_manual_failure_stamps_failed() {
    let (_dir, store) = open();
    let created = seed(&store);
    store.pause_job(&created.id, &at(T0)).unwrap();
    assert!(
        store
            .claim_manual(&created.id, "tester", &at(T0 + 5), 300)
            .unwrap()
            .is_none()
    );
    assert_eq!(store.list_attempts(&created.id).unwrap().len(), 0);
    store.resume_job(&created.id, &at(T0 + 10)).unwrap();
    let claim = store
        .claim_manual(&created.id, "tester", &at(T0 + 15), 300)
        .unwrap()
        .expect("claim after resume");
    store
        .finish_claim_manual(
            &created.id,
            &claim.token,
            &claim.attempt_id,
            false,
            None,
            Some("boom"),
            &at(T0 + 20),
        )
        .unwrap();
    let row = store.get_job(&created.id).unwrap().unwrap();
    assert_eq!(row.last_status.as_deref(), Some("delivery_failed"));
    assert_eq!(row.repeat_completed, 0);
    let attempts = store.list_attempts(&created.id).unwrap();
    assert_eq!(attempts[0].status, "failed");
    assert_eq!(attempts[0].error.as_deref(), Some("boom"));
    // One-shot manual finish does not complete the job.
    let mut once = NewJob::prompt(
        Schedule::Once {
            run_at_ts: T0 + 3600,
        },
        "once body",
    );
    once.repeat_times = Some(1);
    let once_job = store.create_job(&once, &at(T0)).unwrap();
    let claim = store
        .claim_manual(&once_job.id, "tester", &at(T0 + 1), 300)
        .unwrap()
        .expect("once manual claim");
    store
        .finish_claim_manual(
            &once_job.id,
            &claim.token,
            &claim.attempt_id,
            true,
            None,
            None,
            &at(T0 + 2),
        )
        .unwrap();
    let row = store.get_job(&once_job.id).unwrap().unwrap();
    assert_eq!(row.state, JobState::Scheduled);
    assert_eq!(row.next_due_ts, Some(T0 + 3600));
}

#[test]
fn resolve_job_ref_by_id_or_unique_name() {
    let (_dir, store) = open();
    let created = seed(&store);
    assert_eq!(
        store.resolve_job_ref(&created.id).unwrap().unwrap().id,
        created.id
    );
    assert_eq!(
        store.resolve_job_ref("GREETER").unwrap().unwrap().id,
        created.id
    );
    assert!(store.resolve_job_ref("absent").unwrap().is_none());
    // A second same-named job makes the name ambiguous.
    let mut dupe = NewJob::prompt(Schedule::interval(10).unwrap(), "again");
    dupe.name = Some("greeter".into());
    store.create_job(&dupe, &at(T0)).unwrap();
    let err = store.resolve_job_ref("greeter").unwrap_err();
    assert!(err.to_string().contains("ambiguous"), "{err}");
}

#[test]
fn cancel_running_claim_clears_claim_and_finishes_attempt_cancelled() {
    let (_dir, store) = open();
    let created = seed(&store);
    // Nothing live: upstream idle cancel is a no-op success.
    assert_eq!(
        store
            .cancel_running_claim(&created.id, Some("too early"), &at(T0))
            .unwrap(),
        None
    );
    let claim = store
        .claim_manual(&created.id, "tester", &at(T0 + 5), 300)
        .unwrap()
        .expect("claim wins");
    let cancelled = store
        .cancel_running_claim(&created.id, Some("operator stop"), &at(T0 + 10))
        .unwrap()
        .expect("live claim cancelled");
    assert_eq!(cancelled, claim.attempt_id);
    let row = store.get_job(&created.id).unwrap().unwrap();
    assert_eq!(row.claim_token, None);
    assert_eq!(row.claim_owner, None);
    assert_eq!(row.claim_expires_ts, None);
    assert_eq!(row.last_status.as_deref(), Some("cancelled"));
    assert_eq!(row.last_run_ts, Some(T0 + 10));
    // Schedule, state, and repeat budget are untouched by a cancel.
    assert_eq!(row.state, JobState::Scheduled);
    assert_eq!(row.next_due_ts, created.next_due_ts);
    assert_eq!(row.repeat_completed, 0);
    let attempts = store.list_attempts(&created.id).unwrap();
    assert_eq!(attempts.len(), 1);
    // Ledger CHECK has no 'cancelled' status: the attempt settles
    // 'failed' with the cancel reason; last_status distinguishes it.
    assert_eq!(attempts[0].status, "failed");
    assert_eq!(
        attempts[0].error.as_deref(),
        Some("cancelled on request: operator stop")
    );
    assert_eq!(attempts[0].finished_ts, Some(T0 + 10));
    // The fenced runner can no longer settle its claim.
    assert!(
        store
            .finish_claim_manual(
                &created.id,
                &claim.token,
                &claim.attempt_id,
                true,
                None,
                None,
                &at(T0 + 11),
            )
            .is_err()
    );
    // A second cancel finds nothing live.
    assert_eq!(
        store
            .cancel_running_claim(&created.id, None, &at(T0 + 12))
            .unwrap(),
        None
    );
    // Missing job is NotFound-shaped; an expired claim is not live.
    assert!(store.cancel_running_claim("nope", None, &at(T0)).is_err());
    let claim = store
        .claim_manual(&created.id, "tester", &at(T0 + 20), 60)
        .unwrap()
        .expect("claim wins again");
    assert_eq!(
        store
            .cancel_running_claim(&created.id, None, &at(T0 + 20 + 600))
            .unwrap(),
        None,
        "expired claim at {claim:?} is not live"
    );
}
