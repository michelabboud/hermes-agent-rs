//! Writer-lock fd lifecycle: dropping a `StoreHolder` closes its
//! lock fd. (The leaked-`RwLock` shape leaked one fd per open — and
//! one per contended lock attempt — forever.) This lives in its own
//! test binary (single test, no parallel fd churn) so `/proc/self/fd`
//! counts are stable.

#[cfg(target_os = "linux")]
fn fd_count() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .map(|entries| entries.count())
        .unwrap_or(0)
}

#[cfg(target_os = "linux")]
#[test]
fn holder_open_drop_loop_leaks_no_fds() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("state.db");
    // Warm-up open so one-time lazy fds settle.
    drop(hermes_store::StoreHolder::open_own_db(&path).expect("warm-up open"));
    let before = fd_count();
    for _ in 0..25 {
        drop(hermes_store::StoreHolder::open_own_db(&path).expect("loop open"));
    }
    assert_eq!(
        fd_count(),
        before,
        "open/drop loop must not leak fds (before={before})"
    );
}
