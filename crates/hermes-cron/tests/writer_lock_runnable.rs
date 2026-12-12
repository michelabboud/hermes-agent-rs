//! Owned-flock writer lock + runnable predicate (wave-11 re-review):
//! the writer guard owns its lock file (no borrowed guard /
//! transmute), a second `CronStore::open` waits for the holder,
//! `try_acquire_writer_lock` refuses naming the holder, and
//! `list_runnable_jobs` selects enabled+scheduled only — a
//! completed job that kept `enabled = 1` is never runnable.

use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use hermes_cron::{
    CronStore, JobState, NewJob, Schedule, cron_writer_lock_path, try_acquire_writer_lock,
};
use jiff::ZonedDateTime;

fn at(unix_s: i64) -> ZonedDateTime {
    jiff::Timestamp::new(unix_s, 0)
        .expect("timestamp")
        .to_zoned_datetime(jiff::tz::TimeZone::UTC)
}

fn open(d: &Path) -> CronStore {
    CronStore::open(d).expect("open store")
}

#[test]
fn list_runnable_excludes_completed_enabled_and_paused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("cron.db");
    let store = open(&db);
    // Completed one-shot (keeps enabled=1 after finish).
    let mut once = NewJob::prompt(Schedule::once(&at(1_700_000_600)), "once");
    once.enabled = true;
    let done = store
        .create_job(&once, &at(1_700_000_000))
        .expect("create once");
    let claim = store
        .claim_due(&done.id, "owner", &at(1_700_000_600), 300, true)
        .expect("claim")
        .expect("due");
    store
        .finish_claim(
            &done.id,
            &claim.token,
            &claim.attempt_id,
            true,
            None,
            None,
            &at(1_700_000_605),
        )
        .expect("finish");
    let done_row = store.get_job(&done.id).expect("get").expect("row");
    assert_eq!(done_row.state, JobState::Completed);
    assert!(done_row.enabled, "completed row keeps enabled=1");
    // Runnable sibling.
    let mut live = NewJob::prompt(Schedule::interval(30).expect("interval"), "live");
    live.enabled = true;
    let live = store
        .create_job(&live, &at(1_700_000_000))
        .expect("create live");
    // Paused sibling (enabled=0, state=paused).
    let mut paused = NewJob::prompt(Schedule::interval(30).expect("interval"), "paused");
    paused.enabled = false;
    let paused = store
        .create_job(&paused, &at(1_700_000_000))
        .expect("create paused");

    let runnable = store.list_runnable_jobs().expect("runnable");
    let ids: Vec<&str> = runnable.iter().map(|j| j.id.as_str()).collect();
    assert_eq!(ids, vec![live.id.as_str()], "only enabled+scheduled");
    assert!(store.pause_job(&live.id, &at(1_700_000_700)).is_ok());
    assert!(
        store.list_runnable_jobs().expect("runnable").is_empty(),
        "paused job no longer runnable"
    );
    let _ = paused;
}

#[test]
fn try_acquire_refuses_while_store_open_and_succeeds_after_drop() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("cron.db");
    let store = open(&db);
    let err = try_acquire_writer_lock(&db)
        .err()
        .expect("held lock must refuse");
    let text = err.to_string();
    assert!(text.contains("cron.db"), "{text}");
    assert!(text.contains("writer lock"), "{text}");
    assert!(
        text.contains(&std::process::id().to_string()),
        "refusal names holder pid: {text}"
    );
    assert_eq!(
        cron_writer_lock_path(&db),
        dir.path().join("cron.db.writer.lock")
    );
    drop(store);
    // Lock released on drop: the guard takes it, and releasing
    // the guard lets a full store open again.
    let guard = try_acquire_writer_lock(&db).expect("free lock takes");
    drop(guard);
    let _reopened = open(&db);
}

#[test]
fn second_open_waits_for_holder_then_proceeds() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("cron.db");
    let first = open(&db);
    let (tx, rx) = mpsc::channel::<()>();
    let db_thread = db.clone();
    let waiter = std::thread::spawn(move || {
        let _second = CronStore::open(&db_thread).expect("second open");
        let _ = tx.send(());
    });
    // Still blocked while the first holder lives.
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "second open must wait behind the holder's flock"
    );
    drop(first);
    rx.recv_timeout(Duration::from_secs(10))
        .expect("second open proceeds after holder drop");
    waiter.join().expect("waiter thread");
}
