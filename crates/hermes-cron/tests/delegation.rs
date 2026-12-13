//! Delegation lifecycle with fake TurnFn implementations: done, failed,
//! cancelled (token-fenced), and the store-level CAS transition guarantee.
//! All DBs are TempDir-owned; no ports.

use std::sync::Arc;
use std::time::Duration;

use hermes_cron::DelegateRequest;
use hermes_cron::delegate::{DelegateRunner, TurnFn};
use hermes_cron::store::{CronStore, DelegationState};
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

struct EchoTurn;

#[async_trait::async_trait]
impl TurnFn for EchoTurn {
    async fn run_turn(&self, prompt: &str, _cancel: CancellationToken) -> Result<String, String> {
        Ok(format!("echo:{prompt}"))
    }
}

struct FailTurn;

#[async_trait::async_trait]
impl TurnFn for FailTurn {
    async fn run_turn(&self, _prompt: &str, _cancel: CancellationToken) -> Result<String, String> {
        Err("child exploded".into())
    }
}

/// Blocks until the cancellation token fires (cooperative child).
struct BlockingTurn;

#[async_trait::async_trait]
impl TurnFn for BlockingTurn {
    async fn run_turn(&self, _prompt: &str, cancel: CancellationToken) -> Result<String, String> {
        tokio::select! {
            _ = cancel.cancelled() => Err("stopped".into()),
            _ = tokio::time::sleep(Duration::from_secs(60)) => Ok("never".into()),
        }
    }
}

fn setup() -> (TempDir, Arc<CronStore>, DelegateRunner) {
    let dir = TempDir::new().unwrap();
    let store = Arc::new(CronStore::open(&dir.path().join("cron.db")).unwrap());
    let runner = DelegateRunner::new(store.clone());
    (dir, store, runner)
}

#[tokio::test]
async fn lifecycle_pending_running_done() {
    let (_dir, store, runner) = setup();
    let id = runner
        .spawn(DelegateRequest::new("hello child"), Arc::new(EchoTurn))
        .unwrap();
    let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
    assert_eq!(result.state, DelegationState::Done);
    assert_eq!(result.text.as_deref(), Some("echo:hello child"));
    assert_eq!(result.error, None);

    let record = store.get_delegation(&id).unwrap().unwrap();
    assert!(record.started_ts.is_some(), "running stamp persisted");
    assert!(record.finished_ts.is_some(), "terminal stamp persisted");
    assert_eq!(record.prompt, "hello child");
}

#[tokio::test]
async fn lifecycle_failed_records_error() {
    let (_dir, _store, runner) = setup();
    let id = runner
        .spawn(DelegateRequest::new("boom"), Arc::new(FailTurn))
        .unwrap();
    let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
    assert_eq!(result.state, DelegationState::Failed);
    assert_eq!(result.error.as_deref(), Some("child exploded"));
    assert_eq!(result.text, None);
}

#[tokio::test]
async fn cancel_running_delegation_wins_the_race() {
    let (_dir, _store, runner) = setup();
    let id = runner
        .spawn(DelegateRequest::new("long task"), Arc::new(BlockingTurn))
        .unwrap();
    // Wait until the task is actually running, then cancel.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if runner.result(&id).unwrap().state == DelegationState::Running {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "never reached running"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(runner.cancel(&id).unwrap(), "cancel claims the transition");
    let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
    assert_eq!(result.state, DelegationState::Cancelled);
    // Second cancel: already terminal, no transition.
    assert!(!runner.cancel(&id).unwrap());
}

#[tokio::test]
async fn cas_transition_only_from_expected_state() {
    let (_dir, store, _runner) = setup();
    let created = jiff::ZonedDateTime::now();
    let record = store
        .create_delegation("d-1", "prompt", None, &created)
        .unwrap();
    assert_eq!(record.state, DelegationState::Pending);

    // Wrong-from transition loses (row is pending, not running).
    assert!(
        !store
            .transition_delegation(
                "d-1",
                DelegationState::Running,
                DelegationState::Done,
                Some("x"),
                None,
                &created,
            )
            .unwrap()
    );
    // Correct edge wins exactly once; repeating it loses.
    assert!(
        store
            .transition_delegation(
                "d-1",
                DelegationState::Pending,
                DelegationState::Running,
                None,
                None,
                &created,
            )
            .unwrap()
    );
    assert!(
        !store
            .transition_delegation(
                "d-1",
                DelegationState::Pending,
                DelegationState::Running,
                None,
                None,
                &created,
            )
            .unwrap()
    );
    assert!(
        store
            .transition_delegation(
                "d-1",
                DelegationState::Running,
                DelegationState::Done,
                Some("finished"),
                None,
                &created,
            )
            .unwrap()
    );
    assert_eq!(store.list_delegations().unwrap().len(), 1);
}

#[tokio::test]
async fn unknown_delegation_is_not_found() {
    let (_dir, _store, runner) = setup();
    assert!(runner.result("nope").is_err());
    assert!(!runner.cancel("nope").unwrap());
}

#[cfg(unix)]
#[tokio::test]
async fn replacement_writer_lock_cannot_settle_a_live_delegation() {
    use hermes_cron::{CronReader, cron_writer_lock_path, try_acquire_writer_lock};
    use tokio::sync::Notify;

    const PROBE_DB: &str = "HERMES_TEST_LIVE_DELEGATION_DB";
    if let Some(db) = std::env::var_os(PROBE_DB) {
        let db = std::path::PathBuf::from(db);
        let err = try_acquire_writer_lock(&db)
            .err()
            .expect("live task keeps the lease");
        assert!(err.to_string().contains("held by another process"), "{err}");
        return;
    }

    struct GateTurn {
        started: Arc<Notify>,
        release: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl TurnFn for GateTurn {
        async fn run_turn(&self, _: &str, _: CancellationToken) -> Result<String, String> {
            self.started.notify_one();
            self.release.notified().await;
            Ok("finished".into())
        }
    }

    let (dir, store, runner) = setup();
    let db = store.path().to_owned();
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let id = runner
        .spawn(
            DelegateRequest::new("live task"),
            Arc::new(GateTurn {
                started: started.clone(),
                release: release.clone(),
            }),
        )
        .expect("spawn");
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .expect("started");
    drop(runner);
    drop(store);
    assert!(
        try_acquire_writer_lock(&db).is_err(),
        "same-process writer is excluded"
    );
    let probe = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "replacement_writer_lock_cannot_settle_a_live_delegation",
        ])
        .env(PROBE_DB, &db)
        .output()
        .expect("run independent lease probe");
    assert!(
        probe.status.success(),
        "independent lease probe failed: {}",
        String::from_utf8_lossy(&probe.stdout)
    );

    let sidecar = cron_writer_lock_path(&db);
    std::fs::rename(&sidecar, dir.path().join("original-writer-lock"))
        .expect("move fixture sidecar");
    let rival = CronStore::open(&db).expect("opens with a newly created lock inode");
    let row = rival.get_delegation(&id).unwrap().unwrap();
    assert_eq!(row.state, DelegationState::Running);
    assert_eq!(row.finished_ts, None);
    drop(rival);
    release.notify_one();
    let reader = CronReader::open(&db).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let row = reader.get_delegation(&id).unwrap().unwrap();
            if row.state == DelegationState::Done {
                assert_eq!(row.result_text.as_deref(), Some("finished"));
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("original task can save its result");

    let alias = dir.path().join("alias.db");
    std::os::unix::fs::symlink(&db, &alias).expect("fixture alias");
    assert!(
        CronStore::open(&alias).is_err(),
        "an alias cannot acquire a second lease"
    );
}
