//! Writer-lock fd lifecycle for `CronStore`: dropping the store
//! closes its lock fd. (The leaked-`RwLock` shape leaked one fd per
//! open; the runner opens short-lived scopes per job and per
//! heartbeat beat.) Single test in its own binary so `/proc/self/fd`
//! counts are stable.

#[cfg(target_os = "linux")]
fn fd_count() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .map(|entries| entries.count())
        .unwrap_or(0)
}

#[cfg(target_os = "linux")]
#[test]
fn cron_store_open_drop_loop_leaks_no_fds() {
    let dir = tempfile::TempDir::new().unwrap();
    let db = dir.path().join("cron.db");
    // Warm-up open so one-time lazy fds (WAL recovery etc.) settle.
    drop(hermes_cron::CronStore::open(&db).unwrap());
    let before = fd_count();
    for _ in 0..25 {
        drop(hermes_cron::CronStore::open(&db).unwrap());
    }
    let after = fd_count();
    assert_eq!(
        after, before,
        "open/drop loop must not leak fds (before={before}, after={after})"
    );
}
