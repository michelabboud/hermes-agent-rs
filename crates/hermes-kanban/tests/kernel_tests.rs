//! Kernel tests: schema/migration, CAS lifecycle, breaker, leases,
//! review lane, PR exact-head gate, malformed-input safety.

use hermes_kanban::{
    BlockKind, CompleteOpts, CreateTask, DecomposedChild, EditTask, KanbanDb, KanbanError,
    ResolvedProject, SwarmSpec, SwarmWorkerSpec, TaskStatus,
};
use std::path::PathBuf;

const T0: i64 = 1_700_000_000;

fn open_temp() -> (tempfile::TempDir, KanbanDb, PathBuf) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("kanban.db");
    let db = KanbanDb::open(&path).expect("open kanban db");
    (dir, db, path)
}

fn spec(title: &str) -> CreateTask {
    CreateTask {
        title: title.to_string(),
        ..Default::default()
    }
}

fn done_opts(run: i64, text: &str) -> CompleteOpts {
    CompleteOpts {
        result: Some(text.to_string()),
        expected_run_id: Some(run),
        ..Default::default()
    }
}

#[test]
fn foreign_db_names_refused_and_not_created() {
    for name in ["state.db", "credentials.db", "cron.db", "metrics.db"] {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join(name);
        let err = match KanbanDb::open(&path) {
            Ok(_) => panic!("foreign db must be refused"),
            Err(e) => e,
        };
        assert!(
            matches!(err, KanbanError::ForeignDatabase { .. }),
            "{name}: {err:?}"
        );
        assert!(!path.exists(), "{name} must not be created");
    }
    // Case-insensitive refusal too.
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("State.DB");
    assert!(matches!(
        KanbanDb::open(&path),
        Err(KanbanError::ForeignDatabase { .. })
    ));
}

#[test]
fn migration_from_empty_and_reopen_idempotent() {
    let (_dir, db, path) = open_temp();
    assert_eq!(db.schema_version().expect("version"), 2);
    let mode: String = db
        .with_connection(|c| Ok(c.query_row("PRAGMA journal_mode", [], |r| r.get(0))?))
        .expect("pragma");
    assert_eq!(mode.to_lowercase(), "wal");
    let task = db.create_task(&spec("persist me"), T0).expect("create");
    drop(db);
    // Re-open: schema applies idempotently, data survives.
    let db2 = KanbanDb::open(&path).expect("reopen");
    assert_eq!(db2.schema_version().expect("version"), 2);
    let loaded = db2.get_task(&task.id).expect("get").expect("present");
    assert_eq!(loaded.title, "persist me");
    assert_eq!(loaded.status, TaskStatus::Ready);
    // And again — still idempotent.
    drop(db2);
    let db3 = KanbanDb::open(&path).expect("third open");
    assert_eq!(db3.list_tasks(None, None).expect("list").len(), 1);
}

#[test]
fn migration_upgrades_minimal_legacy_table() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("kanban.db");
    {
        let conn = rusqlite::Connection::open(&path).expect("raw open");
        conn.execute_batch(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL, \
                status TEXT NOT NULL, created_at INTEGER NOT NULL);\
             INSERT INTO tasks (id, title, status, created_at) \
                VALUES ('t_legacy', 'old row', 'ready', 42);",
        )
        .expect("legacy ddl");
    }
    let db = KanbanDb::open(&path).expect("open upgrades schema");
    let old = db.get_task("t_legacy").expect("get").expect("present");
    assert_eq!(old.title, "old row");
    assert_eq!(old.priority, 0);
    assert_eq!(old.workspace_kind, "scratch");
    let fresh = db
        .create_task(&spec("new row"), T0)
        .expect("create after upgrade");
    assert_eq!(fresh.status, TaskStatus::Ready);
}

#[test]
fn create_initial_states_and_validation() {
    let (_dir, db, _path) = open_temp();
    let parent = db.create_task(&spec("parent"), T0).expect("parent");
    assert_eq!(parent.status, TaskStatus::Ready);

    let mut child_spec = spec("child");
    child_spec.parents = vec![parent.id.clone()];
    let child = db.create_task(&child_spec, T0).expect("child");
    assert_eq!(child.status, TaskStatus::Todo);

    db.complete_task(
        &parent.id,
        &CompleteOpts {
            result: Some("done".into()),
            ..Default::default()
        },
        T0 + 1,
    )
    .expect("complete parent");
    let mut child2_spec = spec("child2");
    child2_spec.parents = vec![parent.id.clone()];
    let child2 = db.create_task(&child2_spec, T0 + 2).expect("child2");
    assert_eq!(child2.status, TaskStatus::Ready);

    let mut triage_spec = spec("triage me");
    triage_spec.triage = true;
    assert_eq!(
        db.create_task(&triage_spec, T0).expect("triage").status,
        TaskStatus::Triage
    );
    let mut blocked_spec = spec("blocked me");
    blocked_spec.initial_blocked = true;
    assert_eq!(
        db.create_task(&blocked_spec, T0).expect("blocked").status,
        TaskStatus::Blocked
    );

    // Idempotency returns the existing task.
    let mut idem = spec("idem");
    idem.idempotency_key = Some("key-1".into());
    let a = db.create_task(&idem, T0).expect("idem a");
    let b = db.create_task(&idem, T0 + 1).expect("idem b");
    assert_eq!(a.id, b.id);

    // Validation failures are typed errors, never panics.
    let mut unknown = spec("orphan");
    unknown.parents = vec!["t_missing".into()];
    assert!(matches!(
        db.create_task(&unknown, T0),
        Err(KanbanError::UnknownParent { .. })
    ));
    assert!(matches!(
        db.create_task(&spec("   "), T0),
        Err(KanbanError::InvalidInput(_))
    ));
    let mut bad_ws = spec("bad ws");
    bad_ws.workspace_kind = Some("nowhere".into());
    assert!(db.create_task(&bad_ws, T0).is_err());
    let mut bad_branch = spec("bad branch");
    bad_branch.branch_name = Some("wt/x".into());
    assert!(db.create_task(&bad_branch, T0).is_err());
    let mut bare_provider = spec("bare provider");
    bare_provider.provider_override = Some("openai".into());
    assert!(db.create_task(&bare_provider, T0).is_err());
    let mut bad_contract = spec("bad contract");
    bad_contract.completion_contract = Some("not a contract".into());
    assert!(db.create_task(&bad_contract, T0).is_err());
    let mut bad_sha = spec("bad sha");
    bad_sha.pr_url = Some("https://github.com/o/r/pull/1".into());
    bad_sha.pr_expected_head_sha = Some("xyz".into());
    assert!(db.create_task(&bad_sha, T0).is_err());
    let mut sha_no_url = spec("sha no url");
    sha_no_url.pr_expected_head_sha = Some("a".repeat(40));
    assert!(db.create_task(&sha_no_url, T0).is_err());
}

#[test]
fn claim_cas_heartbeat_and_assignee_expectation() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("claimable");
    s.assignee = Some("alice".into());
    let task = db.create_task(&s, T0).expect("create");

    // Assignee expectation mismatch loses.
    assert!(
        db.claim_task(&task.id, Some("w1"), 60, Some("bob"), T0)
            .expect("claim")
            .is_none()
    );
    let claim = db
        .claim_task(&task.id, Some("w1"), 60, Some("alice"), T0)
        .expect("claim")
        .expect("won");
    assert_eq!(claim.claim_expires, T0 + 60);
    assert_eq!(claim.source_status, TaskStatus::Ready);
    // Second claim loses the CAS.
    assert!(
        db.claim_task(&task.id, Some("w2"), 60, None, T0)
            .expect("claim2")
            .is_none()
    );
    // Heartbeat: wrong lock refused, right lock extends.
    assert!(
        !db.heartbeat_claim(&task.id, "w2", 120, T0 + 10)
            .expect("hb wrong")
    );
    assert!(
        db.heartbeat_claim(&task.id, "w1", 120, T0 + 10)
            .expect("hb right")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(loaded.claim_expires, Some(T0 + 130));
    assert_eq!(loaded.last_heartbeat_at, Some(T0 + 10));
    assert_eq!(loaded.current_run_id, Some(claim.run_id));
    // Missing task claims None, never panics.
    assert!(
        db.claim_task("t_nope", None, 60, None, T0)
            .expect("claim missing")
            .is_none()
    );
}

#[test]
fn claim_demotes_when_parent_reopened() {
    let (_dir, db, _path) = open_temp();
    let a = db.create_task(&spec("a"), T0).expect("a");
    let b = db.create_task(&spec("b"), T0).expect("b");
    assert!(db.link_tasks(&a.id, &b.id).expect("link"));
    assert!(
        db.claim_task(&b.id, Some("w"), 60, None, T0)
            .expect("claim b")
            .is_none()
    );
    let loaded = db.get_task(&b.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Todo);
    let kinds: Vec<String> = db
        .list_events(&b.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(kinds.iter().any(|k| k == "claim_rejected"), "{kinds:?}");
    assert!(!db.unsatisfied_parents(&b.id).expect("unsat").is_empty());
}

#[test]
fn complete_gates_empty_wrong_run_and_live_claim() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("work"), T0).expect("create");
    let claim = db
        .claim_task(&task.id, Some("w1"), 600, None, T0)
        .expect("claim")
        .expect("won");
    // Empty evidence refused outside review.
    let err = db
        .complete_task(
            &task.id,
            &CompleteOpts {
                expected_run_id: Some(claim.run_id),
                ..Default::default()
            },
            T0 + 1,
        )
        .expect_err("empty completion refused");
    assert!(
        matches!(err, KanbanError::EmptyCompletion { .. }),
        "{err:?}"
    );
    // Wrong run id under a live (lease-only, no PID stamped yet)
    // claim: named LiveClaim refusal, still running.
    let err = db
        .complete_task(&task.id, &done_opts(claim.run_id + 99, "x"), T0 + 1)
        .expect_err("wrong run refused");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Running
    );
    // Live-claim fence: recorded worker PID + no run proof + no force.
    assert!(
        db.record_worker_pid(&task.id, Some(claim.run_id), Some("w1"), 4242)
            .expect("record pid")
    );
    let err = db
        .complete_task(
            &task.id,
            &CompleteOpts {
                result: Some("x".into()),
                ..Default::default()
            },
            T0 + 2,
        )
        .expect_err("live claim fenced");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    // Owned completion succeeds and clears the failure counter.
    assert!(
        db.complete_task(&task.id, &done_opts(claim.run_id, "shipped"), T0 + 3)
            .expect("complete")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Done);
    assert_eq!(loaded.consecutive_failures, 0);
    let runs = db.list_runs(&task.id).expect("runs");
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].outcome.as_deref(), Some("completed"));

    // Never-claimed completion from ready synthesizes a run.
    let ready = db.create_task(&spec("manual"), T0).expect("ready");
    assert!(
        db.complete_task(
            &ready.id,
            &CompleteOpts {
                result: Some("by hand".into()),
                ..Default::default()
            },
            T0 + 4,
        )
        .expect("complete ready")
    );
    assert_eq!(db.list_runs(&ready.id).expect("runs").len(), 1);
}

#[test]
fn block_unblock_recurrence_and_dependency_routing() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("blockable"), T0).expect("create");
    let c1 = db
        .claim_task(&task.id, Some("w"), 600, None, T0)
        .expect("c1")
        .expect("won");
    assert!(
        db.block_task(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("need info"),
            Some(c1.run_id),
            T0 + 1
        )
        .expect("block1")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Blocked);
    assert_eq!(loaded.block_kind, Some(BlockKind::NeedsInput));
    assert_eq!(loaded.block_recurrences, 1);
    // Sticky: recompute must not promote a worker-blocked card.
    assert_eq!(db.recompute_ready(2, T0 + 2).expect("recompute"), 0);
    assert!(db.unblock_task(&task.id, T0 + 3).expect("unblock"));
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.block_recurrences, 1, "recurrences survive unblock");
    // Same-kind re-block after unblock hits the loop breaker -> triage.
    let c2 = db
        .claim_task(&task.id, Some("w"), 600, None, T0 + 4)
        .expect("c2")
        .expect("won");
    assert!(
        db.block_task(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("again"),
            Some(c2.run_id),
            T0 + 5
        )
        .expect("block2")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Triage);
    assert_eq!(loaded.block_recurrences, 2);
    let kinds: Vec<String> = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(
        kinds.iter().any(|k| k == "block_loop_detected"),
        "{kinds:?}"
    );

    // Dependency block with an open parent parks in todo.
    let parent = db.create_task(&spec("parent"), T0).expect("parent");
    let child = db.create_task(&spec("child"), T0).expect("child");
    let cc = db
        .claim_task(&child.id, Some("w"), 600, None, T0)
        .expect("cc")
        .expect("won");
    assert!(db.link_tasks(&parent.id, &child.id).expect("link"));
    assert!(
        db.block_task(
            &child.id,
            Some(BlockKind::Dependency),
            None,
            Some(cc.run_id),
            T0 + 6
        )
        .expect("dep block")
    );
    assert_eq!(
        db.get_task(&child.id).expect("get").expect("p").status,
        TaskStatus::Todo
    );

    // Dependency with no open parent re-kinds to sticky needs_input.
    let solo = db.create_task(&spec("solo"), T0).expect("solo");
    let cs = db
        .claim_task(&solo.id, Some("w"), 600, None, T0)
        .expect("cs")
        .expect("won");
    assert!(
        db.block_task(
            &solo.id,
            Some(BlockKind::Dependency),
            Some("blocked?"),
            Some(cs.run_id),
            T0 + 7
        )
        .expect("rekind block")
    );
    let loaded = db.get_task(&solo.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Blocked);
    assert_eq!(loaded.block_kind, Some(BlockKind::NeedsInput));
}

#[test]
fn failure_breaker_limits_and_error_cap() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("flaky"), T0).expect("create");
    let c1 = db
        .claim_task(&task.id, Some("w"), 600, None, T0)
        .expect("c1")
        .expect("won");
    let long_err = "x".repeat(600);
    let d = db
        .fail_task(&task.id, Some(c1.run_id), &long_err, 2, T0 + 1)
        .expect("fail1");
    assert_eq!(d, hermes_kanban::FailureDisposition::Requeued);
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.consecutive_failures, 1);
    assert_eq!(loaded.last_failure_error.expect("err").chars().count(), 500);
    let c2 = db
        .claim_task(&task.id, Some("w"), 600, None, T0 + 2)
        .expect("c2")
        .expect("won");
    let d = db
        .fail_task(&task.id, Some(c2.run_id), "boom", 2, T0 + 3)
        .expect("fail2");
    assert_eq!(d, hermes_kanban::FailureDisposition::Blocked);
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Blocked);
    assert_eq!(loaded.consecutive_failures, 2);
    // At the limit, recompute does not auto-recover the card.
    assert_eq!(db.recompute_ready(2, T0 + 4).expect("recompute"), 0);
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Blocked
    );

    // Per-task max_retries=1 trips on the first failure.
    let mut one = spec("one-shot");
    one.max_retries = Some(1);
    let task1 = db.create_task(&one, T0).expect("one");
    let c = db
        .claim_task(&task1.id, Some("w"), 600, None, T0)
        .expect("c")
        .expect("won");
    let d = db
        .fail_task(&task1.id, Some(c.run_id), "boom", 2, T0 + 1)
        .expect("fail");
    assert_eq!(d, hermes_kanban::FailureDisposition::Blocked);

    // Force-trip is sticky: recompute holds it even below the counter limit.
    let task2 = db.create_task(&spec("sticky"), T0).expect("sticky");
    let c = db
        .claim_task(&task2.id, Some("w"), 600, None, T0)
        .expect("c")
        .expect("won");
    let d = db
        .record_failure(
            &task2.id,
            &hermes_kanban::RecordFailure {
                run_id: Some(c.run_id),
                error: "terminal",
                outcome: "failed",
                failure_limit: 5,
                force_trip: true,
            },
            T0 + 1,
        )
        .expect("force trip");
    assert_eq!(d, hermes_kanban::FailureDisposition::Blocked);
    let loaded = db.get_task(&task2.id).expect("get").expect("p");
    assert_eq!(loaded.consecutive_failures, 1);
    // Raising the limit to 5 releases the plain breaker card `flaky`
    // (failures 2 < 5, no sticky marker — Python semantics), while the
    // sticky force-trip still holds for an operator.
    assert_eq!(db.recompute_ready(5, T0 + 2).expect("recompute"), 1);
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
    assert_eq!(
        db.get_task(&task2.id).expect("get").expect("p").status,
        TaskStatus::Blocked
    );
    assert!(
        db.unblock_task(&task2.id, T0 + 3)
            .expect("unblock clears sticky")
    );
    assert_eq!(
        db.get_task(&task2.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
}

#[test]
fn recompute_promotes_children_after_parent_done() {
    let (_dir, db, _path) = open_temp();
    let parent = db.create_task(&spec("parent"), T0).expect("parent");
    let mut cs = spec("child");
    cs.parents = vec![parent.id.clone()];
    let child = db.create_task(&cs, T0).expect("child");
    assert_eq!(child.status, TaskStatus::Todo);
    assert!(
        db.complete_task(
            &parent.id,
            &CompleteOpts {
                result: Some("ok".into()),
                ..Default::default()
            },
            T0 + 1
        )
        .expect("complete parent")
    );
    // complete_task recomputes internally.
    assert_eq!(
        db.get_task(&child.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
    // Manual recompute is idempotent.
    assert_eq!(db.recompute_ready(2, T0 + 2).expect("recompute"), 0);
}

#[test]
fn lease_expiry_reclaim_extension_and_wedged() {
    let (_dir, db, _path) = open_temp();
    // Plain expired lease (no worker pid): reclaimed, counted.
    let task = db.create_task(&spec("leaky"), T0).expect("create");
    let c = db
        .claim_task(&task.id, Some("w"), 10, None, T0)
        .expect("c")
        .expect("won");
    assert!(db.record_heartbeat(&task.id, "w", T0 + 5).expect("hb"));
    // Not yet expired.
    assert!(
        db.release_expired_leases(2, T0 + 9)
            .expect("release")
            .is_empty()
    );
    let reclaimed = db.release_expired_leases(2, T0 + 11).expect("release");
    assert_eq!(reclaimed, vec![task.id.clone()]);
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.consecutive_failures, 1);
    let runs = db.list_runs(&task.id).expect("runs");
    assert_eq!(runs[0].outcome.as_deref(), Some("reclaimed"));
    let _ = c;

    // Worker pid + fresh heartbeat: lease extended, not reclaimed.
    let task2 = db.create_task(&spec("slow worker"), T0).expect("create2");
    let c2 = db
        .claim_task(&task2.id, Some("w"), 10, None, T0)
        .expect("c2")
        .expect("won");
    assert!(
        db.record_worker_pid(&task2.id, Some(c2.run_id), Some("w"), 777)
            .expect("pid")
    );
    assert!(db.record_heartbeat(&task2.id, "w", T0 + 5).expect("hb2"));
    assert!(
        db.release_expired_leases(2, T0 + 11)
            .expect("release2")
            .is_empty()
    );
    let loaded = db.get_task(&task2.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Running);
    assert!(loaded.claim_expires.expect("exp") > T0 + 11);

    // Wedged: heartbeat older than 1h -> reclaimed despite the pid.
    assert!(db.record_heartbeat(&task2.id, "w", T0 + 6).expect("hb3"));
    let wedged_now = T0 + 6 + 3601;
    // Lease was extended to ~T0+11+900; jump expiry by claiming fresh instead:
    let task3 = db.create_task(&spec("wedged"), T0).expect("create3");
    let c3 = db
        .claim_task(&task3.id, Some("w"), 10, None, T0)
        .expect("c3")
        .expect("won");
    assert!(
        db.record_worker_pid(&task3.id, Some(c3.run_id), Some("w"), 778)
            .expect("pid3")
    );
    assert!(db.record_heartbeat(&task3.id, "w", T0).expect("hb stale"));
    let reclaimed = db
        .release_expired_leases(2, wedged_now)
        .expect("release wedged");
    assert!(reclaimed.contains(&task3.id), "{reclaimed:?}");
}

#[test]
fn schedule_wake_via_recompute() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("parked"), T0).expect("create");
    assert!(
        db.schedule_task(&task.id, Some(T0 + 100), Some("later"), None, T0 + 1)
            .expect("schedule")
    );
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Scheduled
    );
    assert_eq!(db.recompute_ready(2, T0 + 50).expect("early"), 0);
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Scheduled
    );
    let promoted = db.recompute_ready(2, T0 + 100).expect("wake");
    assert!(promoted >= 1);
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.scheduled_until, None);
    // Unblock without deadline also exits a park.
    assert!(
        db.schedule_task(&task.id, None, None, None, T0 + 101)
            .expect("schedule2")
    );
    assert!(db.unblock_task(&task.id, T0 + 102).expect("unblock park"));
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
}

#[test]
fn review_lifecycle() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("reviewable");
    s.assignee = Some("alice".into());
    let task = db.create_task(&s, T0).expect("create");
    let c1 = db
        .claim_task(&task.id, Some("alice-w"), 600, None, T0)
        .expect("c1")
        .expect("won");
    assert!(
        db.request_review(
            &task.id,
            Some("ready for review"),
            Some("bob"),
            Some(c1.run_id),
            false,
            T0 + 1
        )
        .expect("request review")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Review);
    assert_eq!(loaded.assignee.as_deref(), Some("bob"));
    // Claimed reviewer asks for changes -> back to implementer.
    let c2 = db
        .claim_review_task(&task.id, Some("bob-w"), 600, Some("bob"), T0 + 2)
        .expect("c2")
        .expect("won");
    assert_eq!(c2.source_status, TaskStatus::Review);
    let back = db
        .request_changes(&task.id, "needs fixes", Some(c2.run_id), T0 + 3)
        .expect("changes");
    assert_eq!(back.as_deref(), Some("alice"));
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.assignee.as_deref(), Some("alice"));
    // Re-request review, then approve unclaimed from review (empty ok).
    let c3 = db
        .claim_task(&task.id, Some("alice-w"), 600, None, T0 + 4)
        .expect("c3")
        .expect("won");
    assert!(
        db.request_review(&task.id, Some("v2"), None, Some(c3.run_id), false, T0 + 5)
            .expect("review2")
    );
    assert!(
        db.complete_task(&task.id, &CompleteOpts::default(), T0 + 6)
            .expect("approve empty from review")
    );
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Done
    );
}

#[test]
fn reopen_review_and_promote() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("reopenable");
    s.assignee = Some("alice".into());
    let task = db.create_task(&s, T0).expect("create");
    let c = db
        .claim_task(&task.id, Some("w"), 600, None, T0)
        .expect("c")
        .expect("won");
    assert!(
        db.request_review(
            &task.id,
            Some("pls review"),
            Some("bob"),
            Some(c.run_id),
            false,
            T0 + 1
        )
        .expect("review")
    );
    assert!(db.reopen_review_task(&task.id, T0 + 2).expect("reopen"));
    let loaded = db.get_task(&task.id).expect("get").expect("p");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.assignee.as_deref(), Some("alice"));

    // Promote refuses while a parent is open, works after.
    let parent = db.create_task(&spec("p"), T0).expect("p");
    let mut cs = spec("c");
    cs.parents = vec![parent.id.clone()];
    let child = db.create_task(&cs, T0).expect("c");
    assert!(
        !db.promote_task(&child.id, "op", None, T0 + 1)
            .expect("promote refused")
    );
    assert!(
        db.complete_task(
            &parent.id,
            &CompleteOpts {
                result: Some("ok".into()),
                ..Default::default()
            },
            T0 + 2
        )
        .expect("complete p")
    );
    // Child auto-promoted by complete's recompute; promote is now a no-op false.
    assert!(
        !db.promote_task(&child.id, "op", None, T0 + 3)
            .expect("promote no-op")
    );
    assert_eq!(
        db.get_task(&child.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
}

#[test]
fn pr_exact_head_gate() {
    let (_dir, db, _path) = open_temp();
    let expected = "a".repeat(40);
    let wrong = "b".repeat(40);
    let mut s = spec("pr task");
    s.pr_url = Some("https://github.com/octo/repo/pull/7".into());
    s.pr_expected_head_sha = Some(expected.clone());
    let task = db.create_task(&s, T0).expect("create");
    let c = db
        .claim_task(&task.id, Some("w"), 600, None, T0)
        .expect("c")
        .expect("won");
    // Wrong head: typed refusal, state unchanged.
    let err = db
        .complete_task(
            &task.id,
            &CompleteOpts {
                result: Some("x".into()),
                expected_run_id: Some(c.run_id),
                observed_pr_head_sha: Some(wrong.clone()),
                ..Default::default()
            },
            T0 + 1,
        )
        .expect_err("mismatch refused");
    match err {
        KanbanError::PrHeadMismatch {
            expected: e,
            actual,
            ..
        } => {
            assert_eq!(e, expected);
            assert_eq!(actual.as_deref(), Some(wrong.as_str()));
        }
        other => panic!("expected PrHeadMismatch, got {other:?}"),
    }
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Running
    );
    // Missing head is also a mismatch.
    let err = db
        .complete_task(
            &task.id,
            &CompleteOpts {
                result: Some("x".into()),
                expected_run_id: Some(c.run_id),
                ..Default::default()
            },
            T0 + 2,
        )
        .expect_err("missing head refused");
    assert!(
        matches!(err, KanbanError::PrHeadMismatch { actual: None, .. }),
        "{err:?}"
    );
    let kinds: Vec<String> = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(kinds.iter().any(|k| k == "pr_head_mismatch"), "{kinds:?}");
    // Exact head (uppercase normalizes) completes.
    assert!(
        db.complete_task(
            &task.id,
            &CompleteOpts {
                result: Some("x".into()),
                expected_run_id: Some(c.run_id),
                observed_pr_head_sha: Some(expected.to_uppercase()),
                ..Default::default()
            },
            T0 + 3
        )
        .expect("exact head completes")
    );
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Done
    );
    // Tasks without an expected SHA ignore the observed head entirely.
    let plain = db.create_task(&spec("plain"), T0).expect("plain");
    assert!(
        db.complete_task(
            &plain.id,
            &CompleteOpts {
                result: Some("ok".into()),
                observed_pr_head_sha: Some(wrong),
                ..Default::default()
            },
            T0 + 4
        )
        .expect("plain completes")
    );
}

#[test]
fn malformed_inputs_never_panic() {
    let (_dir, db, _path) = open_temp();
    assert!(db.get_task("t_nope").expect("missing").is_none());
    assert!(
        !db.complete_task("t_nope", &CompleteOpts::default(), T0)
            .expect("complete missing")
    );
    assert!(
        !db.block_task("t_nope", Some(BlockKind::Transient), Some("x"), None, T0)
            .expect("block missing")
    );
    assert!(!db.unblock_task("t_nope", T0).expect("unblock missing"));
    assert!(
        !db.heartbeat_claim("t_nope", "w", 60, T0)
            .expect("hb missing")
    );
    assert!(
        !db.record_heartbeat("t_nope", "w", T0)
            .expect("record hb missing")
    );
    assert_eq!(
        db.fail_task("t_nope", None, "boom", 2, T0)
            .expect("fail missing"),
        hermes_kanban::FailureDisposition::StaleRun
    );
    // A bogus status written by an outside writer reads as a typed
    // error carrying the offending string — not a panic.
    db.with_connection(|conn| {
        conn.execute(
            "INSERT INTO tasks (id, title, status, created_at) VALUES ('t_bogus', 'bad', 'frobnicate', 1)",
            [],
        )?;
        Ok(())
    })
    .expect("insert bogus");
    let err = db.get_task("t_bogus").expect_err("bogus status");
    assert!(
        matches!(err, KanbanError::InvalidStatus(ref s) if s == "frobnicate"),
        "{err:?}"
    );
}

#[test]
fn comments_round_trip_paging_and_refusals() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("commented"), T0).expect("create");
    let first = db
        .add_comment(&task.id, "tui", "  first note  ", T0)
        .expect("comment 1");
    let second = db
        .add_comment(&task.id, "dev", "second note", T0)
        .expect("comment 2 (same second)");
    let all = db.list_comments(&task.id).expect("list");
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].id, first);
    assert_eq!(all[0].body, "first note");
    assert_eq!(all[0].author, "tui");
    let after = db.list_comments_after(&task.id, first).expect("after");
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].id, second);
    assert!(db.add_comment(&task.id, "tui", "   ", T0).is_err());
    assert!(db.add_comment(&task.id, " ", "body", T0).is_err());
    assert!(db.add_comment("t_nope", "tui", "body", T0).is_err());
    let kinds: Vec<String> = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(
        kinds.iter().filter(|k| *k == "commented").count() == 2,
        "{kinds:?}"
    );
}

#[test]
fn assign_resets_failures_refuses_running_and_unassigns() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("assign me");
    s.assignee = Some("dev".into());
    let task = db.create_task(&s, T0).expect("create");
    let c1 = db
        .claim_task(&task.id, Some("w1"), 0, None, T0)
        .expect("claim")
        .expect("claimed");
    db.record_failure(
        &task.id,
        &hermes_kanban::RecordFailure {
            run_id: Some(c1.run_id),
            error: "boom",
            outcome: "failed",
            failure_limit: 10,
            force_trip: false,
        },
        T0 + 1,
    )
    .expect("fail once");
    let reloaded = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(reloaded.consecutive_failures, 1);
    assert!(
        db.assign_task(&task.id, Some("Other"), T0 + 2)
            .expect("assign")
    );
    let reloaded = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(reloaded.assignee.as_deref(), Some("other"));
    assert_eq!(reloaded.consecutive_failures, 0);
    assert!(
        !db.assign_task("t_nope", Some("x"), T0 + 2)
            .expect("missing")
    );
    // Running under a claim: refused, assignee unchanged.
    let c2 = db
        .claim_task(&task.id, Some("w1"), 0, None, T0 + 3)
        .expect("claim 2")
        .expect("claimed 2");
    let err = db
        .assign_task(&task.id, Some("third"), T0 + 4)
        .expect_err("running refused");
    assert!(err.to_string().contains("running"), "{err}");
    assert_eq!(
        db.get_task(&task.id)
            .expect("get")
            .expect("present")
            .assignee
            .as_deref(),
        Some("other")
    );
    assert!(
        db.release_claim(&task.id, c2.run_id, "cancelled", None, T0 + 5)
            .expect("release")
    );
    assert!(db.assign_task(&task.id, None, T0 + 6).expect("unassign"));
    assert_eq!(
        db.get_task(&task.id)
            .expect("get")
            .expect("present")
            .assignee,
        None
    );
}

#[test]
fn edit_fields_events_and_result_gate() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("edit me"), T0).expect("create");
    let edit = EditTask {
        title: Some("renamed".into()),
        body: Some("details".into()),
        priority: Some(7),
        result: None,
    };
    assert!(db.edit_task(&task.id, &edit, T0 + 1).expect("edit"));
    let got = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(got.title, "renamed");
    assert_eq!(got.body.as_deref(), Some("details"));
    assert_eq!(got.priority, 7);
    let kinds: Vec<String> = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(kinds.contains(&"edited".to_string()), "{kinds:?}");
    assert!(kinds.contains(&"reprioritized".to_string()), "{kinds:?}");
    // Result backfill is done-only; empty edit and unknown ids refuse.
    let with_result = EditTask {
        result: Some("late".into()),
        ..Default::default()
    };
    assert!(
        !db.edit_task(&task.id, &with_result, T0 + 2)
            .expect("result on ready")
    );
    assert!(
        !db.edit_task(&task.id, &EditTask::default(), T0 + 2)
            .expect("empty edit")
    );
    assert!(!db.edit_task("t_nope", &edit, T0 + 2).expect("missing"));
    // Complete, then backfill the result.
    let claim = db
        .claim_task(&task.id, Some("w1"), 0, None, T0 + 3)
        .expect("claim")
        .expect("claimed");
    assert!(
        db.complete_task(&task.id, &done_opts(claim.run_id, "shipped"), T0 + 4)
            .expect("complete")
    );
    let backfill = EditTask {
        result: Some("shipped (corrected)".into()),
        ..Default::default()
    };
    assert!(db.edit_task(&task.id, &backfill, T0 + 5).expect("backfill"));
    assert_eq!(
        db.get_task(&task.id)
            .expect("get")
            .expect("present")
            .result
            .as_deref(),
        Some("shipped (corrected)")
    );
}

#[test]
fn archive_promotes_children_and_delete_gates() {
    let (_dir, db, _path) = open_temp();
    let parent = db.create_task(&spec("parent"), T0).expect("parent");
    let mut cs = spec("child");
    cs.parents = vec![parent.id.clone()];
    let child = db.create_task(&cs, T0).expect("child");
    assert_eq!(child.status, TaskStatus::Todo);
    assert!(db.archive_task(&parent.id, T0 + 1).expect("archive"));
    assert_eq!(
        db.get_task(&parent.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Archived
    );
    assert_eq!(
        db.get_task(&child.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Ready
    );
    assert!(!db.archive_task(&parent.id, T0 + 2).expect("archive again"));
    // Delete is archived-only through the gated variant.
    assert!(
        !db.delete_archived_task(&child.id)
            .expect("delete live child")
    );
    assert!(
        db.delete_archived_task(&parent.id)
            .expect("delete archived parent")
    );
    assert!(db.get_task(&parent.id).expect("get").is_none());
    assert!(db.parent_ids(&child.id).expect("parents").is_empty());
    assert!(db.delete_task(&child.id, T0 + 3).expect("delete child"));
    assert!(!db.delete_task(&child.id, T0 + 4).expect("delete missing"));
}

#[test]
fn archive_running_closes_run_and_clears_claim() {
    let (_dir, db, _path) = open_temp();
    let task = db
        .create_task(&spec("run then archive"), T0)
        .expect("create");
    let claim = db
        .claim_task(&task.id, Some("w1"), 0, None, T0)
        .expect("claim")
        .expect("claimed");
    assert!(db.archive_task(&task.id, T0 + 10).expect("archive"));
    let got = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(got.status, TaskStatus::Archived);
    assert_eq!(got.claim_lock, None);
    assert_eq!(got.current_run_id, None);
    let runs = db.list_runs(&task.id).expect("runs");
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].id, claim.run_id);
    assert_eq!(runs[0].outcome.as_deref(), Some("reclaimed"));
}

#[test]
fn unlink_promotes_child_immediately() {
    let (_dir, db, _path) = open_temp();
    let parent = db.create_task(&spec("p"), T0).expect("parent");
    let mut cs = spec("c");
    cs.parents = vec![parent.id.clone()];
    let child = db.create_task(&cs, T0).expect("child");
    assert_eq!(
        db.parent_ids(&child.id).expect("parents"),
        vec![parent.id.clone()]
    );
    assert_eq!(
        db.child_ids(&parent.id).expect("children"),
        vec![child.id.clone()]
    );
    assert!(
        db.unlink_tasks(&parent.id, &child.id, T0 + 1)
            .expect("unlink")
    );
    assert_eq!(
        db.get_task(&child.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Ready
    );
    assert!(
        !db.unlink_tasks(&parent.id, &child.id, T0 + 2)
            .expect("unlink again")
    );
}

#[test]
fn reclaim_running_restores_phase_and_resets_failures() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("reclaim me"), T0).expect("create");
    let c1 = db
        .claim_task(&task.id, Some("w1"), 0, None, T0)
        .expect("claim")
        .expect("claimed");
    db.fail_task(&task.id, Some(c1.run_id), "boom", 10, T0 + 1)
        .expect("fail");
    let _c2 = db
        .claim_task(&task.id, Some("w1"), 0, None, T0 + 2)
        .expect("claim 2")
        .expect("claimed 2");
    assert!(
        db.reclaim_task(&task.id, Some("stuck worker"), T0 + 3)
            .expect("reclaim")
    );
    let got = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(got.status, TaskStatus::Ready);
    assert_eq!(got.claim_lock, None);
    assert_eq!(got.consecutive_failures, 0);
    let runs = db.list_runs(&task.id).expect("runs");
    assert_eq!(
        runs.last().expect("last run").outcome.as_deref(),
        Some("reclaimed")
    );
    assert!(
        !db.reclaim_task(&task.id, None, T0 + 4)
            .expect("reclaim idle")
    );
    assert!(
        !db.reclaim_task("t_nope", None, T0 + 4)
            .expect("reclaim missing")
    );
}

#[test]
fn specify_triage_promotes_and_audits() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("rough idea");
    s.triage = true;
    let task = db.create_task(&s, T0).expect("create");
    assert_eq!(task.status, TaskStatus::Triage);
    assert!(
        db.specify_triage_task(&task.id, Some("  "), None, None, Some("tui"), T0 + 1)
            .is_err()
    );
    assert!(
        db.specify_triage_task(
            &task.id,
            Some("clear title"),
            Some("body text"),
            Some("Dev"),
            Some("tui"),
            T0 + 2
        )
        .expect("specify")
    );
    let got = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(got.title, "clear title");
    assert_eq!(got.body.as_deref(), Some("body text"));
    assert_eq!(got.assignee.as_deref(), Some("dev"));
    assert_ne!(got.status, TaskStatus::Triage);
    let comments = db.list_comments(&task.id).expect("comments");
    assert_eq!(comments.len(), 1);
    assert_eq!(comments[0].author, "tui");
    assert!(
        !db.specify_triage_task(&task.id, Some("again"), None, None, None, T0 + 3)
            .expect("specify again")
    );
    let ready = db.create_task(&spec("already ready"), T0).expect("ready");
    assert!(
        !db.specify_triage_task(&ready.id, Some("x"), None, None, None, T0 + 3)
            .expect("specify ready")
    );
}

#[test]
fn decompose_fan_out_atomic_cycle_refusal_and_idempotence() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("big root");
    s.triage = true;
    let root = db.create_task(&s, T0).expect("root");
    let children = vec![
        DecomposedChild {
            title: "step a".into(),
            body: None,
            assignee: Some("Dev".into()),
            parents: vec![],
        },
        DecomposedChild {
            title: "step b".into(),
            body: Some("after a".into()),
            assignee: None,
            parents: vec![0],
        },
    ];
    let ids = db
        .decompose_triage_task(&root.id, Some("Lead"), &children, Some("tui"), true, T0 + 1)
        .expect("decompose")
        .expect("ids");
    assert_eq!(ids.len(), 2);
    let root_got = db.get_task(&root.id).expect("get root").expect("present");
    assert_eq!(root_got.status, TaskStatus::Todo);
    assert_eq!(root_got.assignee.as_deref(), Some("lead"));
    let a = db.get_task(&ids[0]).expect("get a").expect("present");
    let b = db.get_task(&ids[1]).expect("get b").expect("present");
    assert_eq!(a.status, TaskStatus::Ready);
    assert_eq!(a.assignee.as_deref(), Some("dev"));
    assert_eq!(b.status, TaskStatus::Todo);
    assert_eq!(
        db.parent_ids(&ids[1]).expect("b parents"),
        vec![ids[0].clone()]
    );
    assert_eq!(db.parent_ids(&root.id).expect("root parents").len(), 2);
    // Second decompose of the same root is a no-op None.
    assert!(
        db.decompose_triage_task(&root.id, None, &children, None, true, T0 + 2)
            .expect("again")
            .is_none()
    );
    // Empty children -> None.
    let mut s2 = spec("empty root");
    s2.triage = true;
    let root2 = db.create_task(&s2, T0).expect("root2");
    assert!(
        db.decompose_triage_task(&root2.id, None, &[], None, true, T0 + 3)
            .expect("empty")
            .is_none()
    );
    // Cycle refuses with zero writes.
    let cyclic = vec![
        DecomposedChild {
            title: "x".into(),
            parents: vec![1],
            ..Default::default()
        },
        DecomposedChild {
            title: "y".into(),
            parents: vec![0],
            ..Default::default()
        },
    ];
    let before = db.list_tasks(None, None).expect("list").len();
    let err = db
        .decompose_triage_task(&root2.id, None, &cyclic, None, true, T0 + 4)
        .expect_err("cycle");
    assert!(err.to_string().contains("cyclic"), "{err}");
    assert_eq!(db.list_tasks(None, None).expect("list").len(), before);
    assert_eq!(
        db.get_task(&root2.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Triage
    );
}

#[test]
fn model_and_reasoning_overrides_gate_archived() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("overrides"), T0).expect("create");
    assert!(
        db.set_model_override(&task.id, Some("gpt-x"), Some("openai"), T0 + 1)
            .expect("set model")
    );
    let got = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(got.model_override.as_deref(), Some("gpt-x"));
    assert_eq!(got.provider_override.as_deref(), Some("openai"));
    assert!(
        db.set_model_override(&task.id, None, Some("openai"), T0 + 2)
            .is_err()
    );
    assert!(
        db.set_model_override(&task.id, Some(""), None, T0 + 3)
            .expect("clear both")
    );
    assert_eq!(
        db.get_task(&task.id)
            .expect("get")
            .expect("present")
            .model_override,
        None
    );
    assert!(
        db.set_reasoning_effort(&task.id, Some("HIGH"), T0 + 4)
            .expect("set effort")
    );
    assert_eq!(
        db.get_task(&task.id)
            .expect("get")
            .expect("present")
            .reasoning_effort
            .as_deref(),
        Some("high")
    );
    assert!(
        db.set_reasoning_effort(&task.id, Some("bogus"), T0 + 5)
            .is_err()
    );
    assert!(
        db.set_reasoning_effort(&task.id, None, T0 + 6)
            .expect("clear effort")
    );
    assert_eq!(
        db.get_task(&task.id)
            .expect("get")
            .expect("present")
            .reasoning_effort,
        None
    );
    assert!(
        !db.set_model_override("t_nope", Some("m"), None, T0 + 7)
            .expect("missing model")
    );
    assert!(
        !db.set_reasoning_effort("t_nope", Some("low"), T0 + 7)
            .expect("missing effort")
    );
    assert!(db.archive_task(&task.id, T0 + 8).expect("archive"));
    assert!(
        db.set_model_override(&task.id, Some("m"), None, T0 + 9)
            .is_err()
    );
    assert!(
        db.set_reasoning_effort(&task.id, Some("low"), T0 + 9)
            .is_err()
    );
}

#[test]
fn attachment_rows_roundtrip_and_unknown_task_refused() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("attachable"), T0).expect("create");
    let id = db
        .store_attachment(
            &task.id,
            &hermes_kanban::StoreAttachment {
                filename: "report.pdf",
                stored_path: "/tmp/report.pdf",
                content_type: Some("application/pdf"),
                size: 42,
                uploaded_by: Some("agent"),
            },
            T0 + 1,
        )
        .expect("store");
    assert!(id > 0);
    let rows = db.list_attachments(&task.id).expect("list");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].filename, "report.pdf");
    assert_eq!(rows[0].size, 42);
    assert_eq!(rows[0].uploaded_by.as_deref(), Some("agent"));
    assert!(matches!(
        db.store_attachment(
            "t_missing",
            &hermes_kanban::StoreAttachment {
                filename: "x.bin",
                stored_path: "/tmp/x.bin",
                content_type: None,
                size: 1,
                uploaded_by: None,
            },
            T0 + 2,
        ),
        Err(KanbanError::InvalidInput(_))
    ));
}

#[test]
fn attachment_lookup_and_last_reference() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("shared blob"), T0).expect("create");
    let row = |filename: &'static str| hermes_kanban::StoreAttachment {
        filename,
        stored_path: "/board/attachments/t/shared.bin",
        content_type: Some("application/octet-stream"),
        size: 7,
        uploaded_by: Some("dashboard"),
    };
    let first = db
        .store_attachment(&task.id, &row("first.bin"), T0 + 1)
        .expect("store first");
    let second = db
        .store_attachment(&task.id, &row("second.bin"), T0 + 2)
        .expect("store second");

    let looked_up = db
        .get_attachment(first)
        .expect("lookup")
        .expect("first present");
    assert_eq!(looked_up, db.list_attachments(&task.id).expect("list")[0]);
    assert_eq!(looked_up.filename, "first.bin");
    assert_eq!(looked_up.uploaded_by.as_deref(), Some("dashboard"));
    assert_eq!(db.get_attachment(second + 1000).expect("lookup"), None);

    let (removed, last) = db
        .remove_attachment_row(first, T0 + 3)
        .expect("remove first")
        .expect("first existed");
    assert_eq!(removed, looked_up);
    assert!(!last, "another row still refers to the blob");
    assert_eq!(db.get_attachment(first).expect("lookup"), None);

    let (removed, last) = db
        .remove_attachment_row(second, T0 + 4)
        .expect("remove second")
        .expect("second existed");
    assert_eq!(removed.filename, "second.bin");
    assert!(last, "no row refers to the blob any more");
    assert!(db.list_attachments(&task.id).expect("list").is_empty());

    assert_eq!(
        db.remove_attachment_row(second, T0 + 5).expect("absent"),
        None
    );
    assert_eq!(db.remove_attachment_row(-1, T0 + 5).expect("absent"), None);

    let removed_events: Vec<_> = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .filter(|e| e.kind == "attachment_removed")
        .collect();
    assert_eq!(removed_events.len(), 2, "one event per deleted row only");
    let payloads: Vec<serde_json::Value> = removed_events
        .iter()
        .map(|e| serde_json::from_str(e.payload.as_deref().expect("payload")).expect("json"))
        .collect();
    assert_eq!(payloads[0], serde_json::json!({"filename": "first.bin"}));
    assert_eq!(payloads[1], serde_json::json!({"filename": "second.bin"}));
    assert_eq!(removed_events[0].created_at, T0 + 3);
    assert_eq!(removed_events[1].created_at, T0 + 4);
}

#[test]
fn heartbeat_task_stamps_running_only() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("runner");
    s.assignee = Some("w".into());
    let task = db.create_task(&s, T0).expect("create");
    assert!(
        !db.heartbeat_task(&task.id, Some("early"), T0 + 1)
            .expect("hb")
    );
    db.recompute_ready(2, T0 + 1).expect("recompute");
    let claim = db
        .claim_task(&task.id, Some("w1"), 900, None, T0 + 2)
        .expect("claim call")
        .expect("claimed");
    assert!(
        db.heartbeat_task(&task.id, Some("halfway"), T0 + 3)
            .expect("hb")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(loaded.last_heartbeat_at, Some(T0 + 3));
    let run = db.latest_run(&task.id).expect("run").expect("present");
    assert_eq!(run.id, claim.run_id);
    assert_eq!(run.last_heartbeat_at, Some(T0 + 3));
    let kinds: Vec<String> = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(kinds.iter().any(|k| k == "heartbeat"), "{kinds:?}");
    assert!(!db.heartbeat_task("t_missing", None, T0 + 4).expect("hb"));
}

#[test]
fn complete_with_metadata_persists_run_metadata() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("meta"), T0).expect("create");
    let opts = CompleteOpts {
        summary: Some("done".into()),
        ..Default::default()
    };
    assert!(
        db.complete_task_with_metadata(
            &task.id,
            &opts,
            Some(serde_json::json!({"tests_run": 7})),
            T0 + 1,
        )
        .expect("complete")
    );
    let run = db.latest_run(&task.id).expect("run").expect("present");
    assert_eq!(run.outcome.as_deref(), Some("completed"));
    let meta: serde_json::Value =
        serde_json::from_str(run.metadata.as_deref().expect("metadata")).expect("meta json");
    assert_eq!(meta["tests_run"], 7);
}

#[test]
fn worker_context_renders_sections() {
    let (_dir, db, _path) = open_temp();
    let parent = db
        .create_task(&spec("upstream parent"), T0)
        .expect("parent");
    let mut child_spec = spec("child body task");
    child_spec.body = Some("do the thing".into());
    child_spec.parents = vec![parent.id.clone()];
    let child = db.create_task(&child_spec, T0).expect("child");
    let opts = CompleteOpts {
        summary: Some("parent handoff summary".into()),
        ..Default::default()
    };
    assert!(
        db.complete_task(&parent.id, &opts, T0 + 1)
            .expect("complete")
    );
    db.add_comment(&child.id, "worker-a", "first note", T0 + 2)
        .expect("comment");
    let ctx = db.build_worker_context(&child.id, T0 + 3).expect("ctx");
    assert!(ctx.contains("# Kanban task"), "{ctx}");
    assert!(ctx.contains("do the thing"), "{ctx}");
    assert!(ctx.contains("## Parent task results"), "{ctx}");
    assert!(ctx.contains("parent handoff summary"), "{ctx}");
    assert!(ctx.contains("comment from worker `worker-a`"), "{ctx}");
    assert!(ctx.contains("first note"), "{ctx}");
    assert!(matches!(
        db.build_worker_context("t_missing", T0),
        Err(KanbanError::InvalidInput(_))
    ));
}

#[test]
fn link_demotes_ready_child_gated_by_open_parent() {
    let (_dir, db, _path) = open_temp();
    let parent = db.create_task(&spec("p"), T0).expect("parent");
    let child = db.create_task(&spec("c"), T0).expect("child");
    assert_eq!(
        db.get_task(&child.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Ready
    );
    assert!(db.link_tasks(&parent.id, &child.id).expect("link"));
    assert_eq!(
        db.get_task(&child.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Todo
    );
    let kinds: Vec<String> = db
        .list_events(&child.id)
        .expect("events")
        .into_iter()
        .map(|e| e.kind)
        .collect();
    assert!(kinds.iter().any(|k| k == "dependency_wait"), "{kinds:?}");
}

#[test]
fn dry_run_create_complete_block_promote_persist_nothing() {
    let (_dir, db, _path) = open_temp();
    let mut create_spec = spec("Dry parent");
    create_spec.idempotency_key = Some("dry-key".into());
    let report = db
        .dry_run_create_task(&create_spec, None)
        .expect("dry create");
    assert_eq!(report.existing_task_id, None);
    assert_eq!(report.initial_status, TaskStatus::Ready);
    assert_eq!(report.workspace_kind, "scratch");
    assert!(db.list_tasks(None, None).expect("list").is_empty());

    let parent = db.create_task(&create_spec, T0).expect("parent");
    let replay = db
        .dry_run_create_task(&create_spec, None)
        .expect("dry replay");
    assert_eq!(replay.existing_task_id.as_deref(), Some(parent.id.as_str()));
    assert_eq!(db.list_tasks(None, None).expect("list").len(), 1);

    // Unknown parent refuses the dry create by name, still no writes.
    let mut orphan = spec("Orphan");
    orphan.parents = vec!["t_missing00".into()];
    let err = db
        .dry_run_create_task(&orphan, None)
        .expect_err("unknown parent");
    assert!(matches!(err, KanbanError::UnknownParent { .. }), "{err:?}");
    assert_eq!(db.list_tasks(None, None).expect("list").len(), 1);

    // Dry complete previews gates without events or state change.
    let claim = db
        .claim_task(&parent.id, Some("w1"), 900, None, T0 + 1)
        .expect("claim")
        .expect("claimed");
    // The live-claim fence keys on the unexpired lease (a recorded
    // PID strengthens it but is not required).
    assert!(
        db.record_worker_pid(&parent.id, Some(claim.run_id), Some("w1"), 4242)
            .expect("record pid")
    );
    let events_before = db.list_events(&parent.id).expect("events").len();
    let empty = db
        .dry_run_complete_task(&parent.id, &CompleteOpts::default(), T0 + 2)
        .expect("dry complete empty");
    assert!(!empty.would_complete);
    let live = db
        .dry_run_complete_task(
            &parent.id,
            &CompleteOpts {
                summary: Some("done".into()),
                ..Default::default()
            },
            T0 + 2,
        )
        .expect("dry complete live");
    assert!(!live.would_complete, "{live:?}");
    assert!(live.reason.expect("reason").contains("live claim"));
    let owned = db
        .dry_run_complete_task(&parent.id, &done_opts(claim.run_id, "evidence"), T0 + 2)
        .expect("dry complete owned");
    assert!(owned.would_complete, "{owned:?}");
    assert_eq!(
        db.list_events(&parent.id).expect("events").len(),
        events_before
    );
    assert_eq!(
        db.get_task(&parent.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Running
    );

    // Dry block previews the dependency re-kind; task stays running.
    let blocked = db
        .dry_run_block_task(
            &parent.id,
            Some(BlockKind::Dependency),
            Some(claim.run_id),
            false,
            T0 + 2,
        )
        .expect("dry block");
    assert!(blocked.would_block, "{blocked:?}");
    assert_eq!(blocked.effective_kind, Some(BlockKind::NeedsInput));
    assert_eq!(blocked.landed_status, Some(TaskStatus::Blocked));
    assert_eq!(
        db.get_task(&parent.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Running
    );

    // Dry promote: wrong status refuses with a named reason.
    let (ok, reason) = db.promote_task_dry_run(&parent.id).expect("dry promote");
    assert!(!ok);
    assert!(reason.expect("reason").contains("promote only applies"));
}

#[test]
fn project_link_create_and_projects_db_resolution() {
    let (_dir, db, _path) = open_temp();
    let repo = _dir.path().join("repo");
    let project = ResolvedProject {
        id: "proj-1".into(),
        slug: "demo".into(),
        primary_path: Some(repo.to_string_lossy().into_owned()),
    };
    let task = db
        .create_task_with_project(&spec("Build the thing"), Some(&project), T0)
        .expect("project task");
    assert_eq!(task.project_id.as_deref(), Some("proj-1"));
    assert_eq!(task.workspace_kind, "worktree");
    assert_eq!(
        task.workspace_path.as_deref(),
        Some(
            repo.join(".worktrees")
                .join(&task.id)
                .to_string_lossy()
                .as_ref()
        )
    );
    let branch = task.branch_name.expect("branch");
    assert!(
        branch.starts_with(&format!("demo/{}-", task.id)),
        "{branch}"
    );
    assert!(branch.ends_with("build-the-thing"), "{branch}");

    // Relative primary_path refuses by name.
    let bad = ResolvedProject {
        id: "proj-2".into(),
        slug: "bad".into(),
        primary_path: Some("relative/repo".into()),
    };
    let err = db
        .create_task_with_project(&spec("Nope"), Some(&bad), T0)
        .expect_err("relative repo refused");
    assert!(err.to_string().contains("absolute path"), "{err}");

    // projects.db resolution: by id, then by slug (case-insensitive).
    let pdb_path = _dir.path().join("projects.db");
    {
        let conn = rusqlite::Connection::open(&pdb_path).expect("projects conn");
        conn.execute_batch(
            "CREATE TABLE projects (id TEXT PRIMARY KEY, slug TEXT NOT NULL, \
             primary_path TEXT); \
             INSERT INTO projects VALUES ('proj-9', 'demo2', '/srv/repo');",
        )
        .expect("seed projects");
    }
    let by_slug = hermes_kanban::resolve_project_link(&pdb_path, "DEMO2")
        .expect("resolve slug")
        .expect("found");
    assert_eq!(by_slug.id, "proj-9");
    assert_eq!(by_slug.primary_path.as_deref(), Some("/srv/repo"));
    let by_id = hermes_kanban::resolve_project_link(&pdb_path, "proj-9")
        .expect("resolve id")
        .expect("found");
    assert_eq!(by_id.slug, "demo2");
    assert!(
        hermes_kanban::resolve_project_link(&pdb_path, "ghost")
            .expect("resolve ghost")
            .is_none()
    );
    let missing = _dir.path().join("nope.db");
    assert!(
        hermes_kanban::resolve_project_link(&missing, "demo2")
            .expect("resolve missing")
            .is_none()
    );
    assert!(!missing.exists(), "resolution must not create the file");
}

#[test]
fn swarm_graph_blackboard_and_idempotent_replay() {
    let (_dir, db, _path) = open_temp();
    let make_spec = || SwarmSpec {
        goal: "Ship the widget".into(),
        workers: vec![
            SwarmWorkerSpec {
                profile: "worker-a".into(),
                title: "Research".into(),
                ..Default::default()
            },
            SwarmWorkerSpec {
                profile: "worker-b".into(),
                title: "Prototype".into(),
                skills: vec!["rust".into()],
                ..Default::default()
            },
        ],
        verifier_assignee: "reviewer".into(),
        synthesizer_assignee: "writer".into(),
        idempotency_key: Some("swarm-1".into()),
        ..Default::default()
    };
    let created = db.create_swarm(&make_spec(), T0).expect("swarm");
    let root = db
        .get_task(&created.root_id)
        .expect("root")
        .expect("present");
    assert_eq!(root.status, TaskStatus::Done);
    for wid in &created.worker_ids {
        let worker = db.get_task(wid).expect("worker").expect("present");
        assert_eq!(worker.status, TaskStatus::Ready, "{wid}");
        assert_eq!(
            db.parent_ids(wid).expect("parents"),
            vec![created.root_id.clone()]
        );
    }
    let verifier = db
        .get_task(&created.verifier_id)
        .expect("verifier")
        .expect("present");
    assert_eq!(verifier.status, TaskStatus::Todo);
    let mut expected_parents = created.worker_ids.clone();
    expected_parents.sort();
    assert_eq!(
        db.parent_ids(&created.verifier_id).expect("parents"),
        expected_parents
    );
    let synthesizer = db
        .get_task(&created.synthesizer_id)
        .expect("synth")
        .expect("present");
    assert_eq!(synthesizer.status, TaskStatus::Todo);
    assert_eq!(
        db.parent_ids(&created.synthesizer_id).expect("parents"),
        vec![created.verifier_id.clone()]
    );

    let board = db
        .latest_swarm_blackboard(&created.root_id)
        .expect("blackboard");
    assert_eq!(
        board["topology"]["verifier_id"],
        serde_json::json!(created.verifier_id)
    );
    assert_eq!(
        board["topology"]["goal"],
        serde_json::json!("Ship the widget")
    );
    db.post_swarm_blackboard_update(
        &created.root_id,
        "worker-a",
        "finding",
        &serde_json::json!({"tests": 3}),
        T0 + 1,
    )
    .expect("post update");
    let board = db
        .latest_swarm_blackboard(&created.root_id)
        .expect("blackboard");
    assert_eq!(board["finding"]["tests"], serde_json::json!(3));
    assert_eq!(board["_authors"]["finding"], serde_json::json!("worker-a"));

    let replay = db.create_swarm(&make_spec(), T0 + 2).expect("replay");
    assert_eq!(replay, created);
    assert_eq!(db.list_tasks(None, None).expect("list").len(), 5);
}

#[test]
fn block_cannot_clear_replacement_live_claim_without_force() {
    let (_dir, db, _path) = open_temp();
    let task = db.create_task(&spec("fenced block"), T0).expect("create");
    let c1 = db
        .claim_task(&task.id, Some("w1"), 600, None, T0)
        .expect("c1")
        .expect("won");
    assert!(
        db.record_worker_pid(&task.id, Some(c1.run_id), Some("w1"), 4242)
            .expect("pid")
    );
    // Owner blocks its own live claim by run id.
    let owned = db.create_task(&spec("owned block"), T0).expect("create2");
    let co = db
        .claim_task(&owned.id, Some("w1"), 600, None, T0)
        .expect("co")
        .expect("won");
    assert!(
        db.record_worker_pid(&owned.id, Some(co.run_id), Some("w1"), 4243)
            .expect("pid")
    );
    assert!(
        db.block_task(
            &owned.id,
            Some(BlockKind::NeedsInput),
            Some("mine"),
            Some(co.run_id),
            T0 + 1
        )
        .expect("owner block")
    );

    // Stale/operator `None` must not clear the live claim.
    let err = db
        .block_task(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("stale"),
            None,
            T0 + 1,
        )
        .expect_err("None block must refuse a live claim");
    assert!(
        matches!(err, KanbanError::LiveClaim { .. }),
        "expected LiveClaim, got {err:?}"
    );
    let loaded = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Running);
    assert_eq!(loaded.current_run_id, Some(c1.run_id));

    // A mismatched run id under the live claim is a named
    // LiveClaim refusal without clearing.
    let err = db
        .block_task(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("stale"),
            Some(c1.run_id + 999),
            T0 + 2,
        )
        .expect_err("mismatch block refused");
    assert!(
        matches!(err, KanbanError::LiveClaim { .. }),
        "expected LiveClaim, got {err:?}"
    );
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("present").status,
        TaskStatus::Running
    );

    // Dry-run previews the same fence.
    let dry = db
        .dry_run_block_task(&task.id, Some(BlockKind::NeedsInput), None, false, T0 + 3)
        .expect("dry");
    assert!(!dry.would_block, "{dry:?}");
    assert!(
        dry.reason
            .as_deref()
            .expect("reason")
            .contains("live claim"),
        "{dry:?}"
    );

    // Explicit operator force clears it and audits the override.
    assert!(
        db.block_task_with_force(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("operator stop"),
            None,
            Some("operator-1"),
            T0 + 4
        )
        .expect("forced block")
    );
    let loaded = db.get_task(&task.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Blocked);
    let event = db
        .list_events(&task.id)
        .expect("events")
        .into_iter()
        .rev()
        .find(|e| e.kind == "blocked")
        .expect("blocked event");
    let payload: serde_json::Value =
        serde_json::from_str(event.payload.as_deref().expect("payload")).expect("json");
    assert_eq!(
        payload["operator_force"]["actor"],
        serde_json::json!("operator-1")
    );
    assert_eq!(
        payload["operator_force"]["cleared_run_id"],
        serde_json::json!(c1.run_id)
    );
}

#[test]
fn lease_only_live_claim_fences_complete_block_review_schedule() {
    // Lease-only variant of the PID-stamped fence test above: the
    // in-process dispatcher claims without stamping a PID first, so
    // an unexpired lease alone must fence every clearing transition.
    // (On the pre-fix code `claim_is_live` required a PID, so the
    // `None` calls below cleared/scheduled the claim and the
    // `Err(LiveClaim)` assertions failed by construction.)
    let (_dir, db, _path) = open_temp();
    let claimed = |db: &KanbanDb, title: &str| {
        let task = db.create_task(&spec(title), T0).expect("create");
        let claim = db
            .claim_task(&task.id, Some("dispatch:1"), 600, None, T0)
            .expect("claim")
            .expect("won");
        // Deliberately no `record_worker_pid`: lease-only claim.
        let loaded = db.get_task(&task.id).expect("get").expect("present");
        assert_eq!(loaded.worker_pid, None);
        (task, claim)
    };

    // complete: None and wrong run refused; matching owner succeeds.
    let (task, claim) = claimed(&db, "lease complete");
    let err = db
        .complete_task(
            &task.id,
            &CompleteOpts {
                result: Some("x".into()),
                ..Default::default()
            },
            T0 + 1,
        )
        .expect_err("None must not clear a lease-only live claim");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    let err = db
        .complete_task(&task.id, &done_opts(claim.run_id + 99, "x"), T0 + 1)
        .expect_err("wrong run refused");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Running
    );
    assert!(
        db.complete_task(&task.id, &done_opts(claim.run_id, "mine"), T0 + 2)
            .expect("owner complete")
    );

    // block: None refused; matching owner blocks.
    let (task, claim) = claimed(&db, "lease block");
    let err = db
        .block_task(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("sneaky"),
            None,
            T0 + 1,
        )
        .expect_err("None must not clear a lease-only live claim");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Running
    );
    assert!(
        db.block_task(
            &task.id,
            Some(BlockKind::NeedsInput),
            Some("mine"),
            Some(claim.run_id),
            T0 + 2
        )
        .expect("owner block")
    );

    // review: None refused (named LiveClaim, not a silent miss);
    // matching owner hands off.
    let (task, claim) = claimed(&db, "lease review");
    let err = db
        .request_review(&task.id, Some("pls"), None, None, false, T0 + 1)
        .expect_err("None must not clear a lease-only live claim");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Running
    );
    assert!(
        db.request_review(
            &task.id,
            Some("pls"),
            None,
            Some(claim.run_id),
            false,
            T0 + 2
        )
        .expect("owner review")
    );

    // schedule: None and wrong run refused (schedule previously had
    // no live-claim check at all); matching owner schedules.
    let (task, claim) = claimed(&db, "lease schedule");
    let err = db
        .schedule_task(&task.id, Some(T0 + 100), Some("later"), None, T0 + 1)
        .expect_err("None must not park a lease-only live claim");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    let err = db
        .schedule_task(
            &task.id,
            Some(T0 + 100),
            Some("later"),
            Some(claim.run_id + 99),
            T0 + 1,
        )
        .expect_err("wrong run refused");
    assert!(matches!(err, KanbanError::LiveClaim { .. }), "{err:?}");
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Running
    );
    assert!(
        db.schedule_task(
            &task.id,
            Some(T0 + 100),
            Some("later"),
            Some(claim.run_id),
            T0 + 2
        )
        .expect("owner schedule")
    );

    // Dry-run complete previews the lease-only fence too.
    let (task, claim) = claimed(&db, "lease dry");
    let dry = db
        .dry_run_complete_task(
            &task.id,
            &CompleteOpts {
                summary: Some("done".into()),
                ..Default::default()
            },
            T0 + 1,
        )
        .expect("dry");
    assert!(!dry.would_complete, "{dry:?}");
    assert!(
        dry.reason
            .as_deref()
            .expect("reason")
            .contains("live claim"),
        "{dry:?}"
    );
    let _ = claim;
}

#[test]
fn expired_lease_is_not_fenced_and_is_claimable() {
    let (_dir, db, _path) = open_temp();
    // After expiry a None completion is no longer fenced.
    let task = db
        .create_task(&spec("expired complete"), T0)
        .expect("create");
    db.claim_task(&task.id, Some("w"), 10, None, T0)
        .expect("claim")
        .expect("won");
    assert!(
        db.complete_task(
            &task.id,
            &CompleteOpts {
                result: Some("late".into()),
                ..Default::default()
            },
            T0 + 11,
        )
        .expect("expired lease must not fence")
    );
    // And an expired lease reclaims, then a fresh claim wins.
    let task2 = db
        .create_task(&spec("expired reclaim"), T0)
        .expect("create2");
    db.claim_task(&task2.id, Some("w"), 10, None, T0)
        .expect("claim2")
        .expect("won2");
    let reclaimed = db.release_expired_leases(2, T0 + 11).expect("release");
    assert!(reclaimed.contains(&task2.id), "{reclaimed:?}");
    assert!(
        db.claim_task(&task2.id, Some("w2"), 600, None, T0 + 12)
            .expect("reclaim claim")
            .is_some()
    );
}

#[test]
fn review_exemption_requires_handoff_evidence() {
    let (_dir, db, _path) = open_temp();
    // Ready -> Review without a summary records no evidence: an
    // empty approval must refuse instead of riding the exemption.
    // (Pre-fix, every `review` completion was exempt, so this
    // `EmptyCompletion` assertion failed by construction.)
    let bare = db.create_task(&spec("bare review"), T0).expect("bare");
    assert!(
        db.request_review(&bare.id, None, None, None, false, T0 + 1)
            .expect("operator ready->review")
    );
    assert_eq!(
        db.get_task(&bare.id).expect("get").expect("p").status,
        TaskStatus::Review
    );
    let err = db
        .complete_task(&bare.id, &CompleteOpts::default(), T0 + 2)
        .expect_err("empty approval without handoff evidence refused");
    assert!(
        matches!(err, KanbanError::EmptyCompletion { .. }),
        "{err:?}"
    );
    assert_eq!(
        db.get_task(&bare.id).expect("get").expect("p").status,
        TaskStatus::Review
    );
    let dry = db
        .dry_run_complete_task(&bare.id, &CompleteOpts::default(), T0 + 2)
        .expect("dry bare");
    assert!(!dry.would_complete, "{dry:?}");
    // Evidence supplied at approval time completes the same card.
    assert!(
        db.complete_task(
            &bare.id,
            &CompleteOpts {
                summary: Some("reviewed, evidence attached in thread".into()),
                ..Default::default()
            },
            T0 + 3,
        )
        .expect("approval with evidence")
    );

    // A summary-bearing handoff qualifies for the exemption.
    let evidenced = db
        .create_task(&spec("evidenced review"), T0)
        .expect("evidenced");
    assert!(
        db.request_review(
            &evidenced.id,
            Some("implemented and tested"),
            None,
            None,
            false,
            T0 + 1
        )
        .expect("ready->review with summary")
    );
    assert!(
        db.complete_task(&evidenced.id, &CompleteOpts::default(), T0 + 2)
            .expect("empty approval after evidenced handoff")
    );
    assert_eq!(
        db.get_task(&evidenced.id).expect("get").expect("p").status,
        TaskStatus::Done
    );

    // Stored artifacts are evidence-bearing too.
    let artifacted = db
        .create_task(&spec("artifact review"), T0)
        .expect("artifacted");
    assert!(
        db.request_review(&artifacted.id, None, None, None, false, T0 + 1)
            .expect("ready->review bare")
    );
    db.store_attachment(
        &artifacted.id,
        &hermes_kanban::StoreAttachment {
            filename: "report.txt",
            stored_path: "/tmp/report.txt",
            content_type: None,
            size: 4,
            uploaded_by: Some("agent"),
        },
        T0 + 2,
    )
    .expect("store artifact");
    assert!(
        db.complete_task(&artifacted.id, &CompleteOpts::default(), T0 + 3)
            .expect("empty approval with stored artifacts")
    );
}

#[test]
fn kanban_project_listing_is_read_only() {
    use hermes_kanban::kernel::list_board_projects;

    let dir = tempfile::TempDir::new().expect("tempdir");

    // Absent db: empty listing, and nothing is created.
    let absent = dir.path().join("projects.db");
    assert!(
        list_board_projects(&absent, false)
            .expect("absent")
            .is_empty()
    );
    assert!(
        list_board_projects(&absent, true)
            .expect("absent archived")
            .is_empty()
    );
    assert!(!absent.exists(), "listing must not create projects.db");

    // Schema fixture (mirrors Python `projects_db.SCHEMA_SQL` projects table).
    let path = dir.path().join("projects.db");
    {
        let conn = rusqlite::Connection::open(&path).expect("projects conn");
        conn.execute_batch(
            "CREATE TABLE projects (\
                id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL, \
                description TEXT, icon TEXT, color TEXT, board_slug TEXT, \
                primary_path TEXT, created_at INTEGER NOT NULL, \
                archived INTEGER NOT NULL DEFAULT 0); \
             INSERT INTO projects (id, slug, name, icon, color, primary_path, created_at, archived) VALUES \
                ('p_zeta', 'zeta', 'Zeta', NULL, NULL, NULL, 300, 0), \
                ('p_beta', 'beta', 'Beta', 'B', '#0f0', '/srv/beta', 300, 0), \
                ('p_arch', 'arch', 'Archived', 'A', '#00f', '/srv/arch', 200, 1), \
                ('p_alpha', 'alpha', 'Alpha', NULL, NULL, '/srv/alpha', 100, 0);",
        )
        .expect("seed projects");
    }
    let bytes_before = std::fs::read(&path).expect("read fixture bytes");

    // Default: archived filtered out; created_at ASC, then id ASC breaks the 300 tie.
    let live = list_board_projects(&path, false).expect("list live");
    let live_ids: Vec<&str> = live.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(live_ids, ["p_alpha", "p_beta", "p_zeta"]);
    assert!(live.iter().all(|p| !p.archived));
    // Nullable columns read as empty strings.
    let alpha = &live[0];
    assert_eq!(alpha.slug, "alpha");
    assert_eq!(alpha.name, "Alpha");
    assert_eq!(alpha.icon, "");
    assert_eq!(alpha.color, "");
    assert_eq!(alpha.primary_path, "/srv/alpha");
    let zeta = &live[2];
    assert_eq!(zeta.primary_path, "");
    assert_eq!(zeta.icon, "");
    assert_eq!(zeta.color, "");
    let beta = &live[1];
    assert_eq!(beta.icon, "B");
    assert_eq!(beta.color, "#0f0");

    // include_archived: the archived row appears in created_at order.
    let all = list_board_projects(&path, true).expect("list all");
    let all_ids: Vec<&str> = all.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(all_ids, ["p_alpha", "p_arch", "p_beta", "p_zeta"]);
    assert!(all[1].archived);
    assert_eq!(all[1].slug, "arch");

    // Read-only: the file bytes are untouched by either listing.
    assert_eq!(std::fs::read(&path).expect("read after"), bytes_before);

    // A symlinked projects.db is refused, never followed.
    #[cfg(unix)]
    {
        let link = dir.path().join("projects-link.db");
        std::os::unix::fs::symlink(&path, &link).expect("symlink fixture");
        let err = list_board_projects(&link, false).expect_err("symlink refused");
        assert!(err.to_string().contains("symlink"), "{err}");
        assert_eq!(
            std::fs::read(&path).expect("read after symlink"),
            bytes_before
        );
    }
}

fn event_payload(db: &KanbanDb, task_id: &str, kind: &str) -> Vec<serde_json::Value> {
    db.list_events(task_id)
        .expect("events")
        .into_iter()
        .filter(|e| e.kind == kind)
        .map(|e| {
            serde_json::from_str(e.payload.as_deref().unwrap_or("null")).expect("payload json")
        })
        .collect()
}

fn invalid_input_message(err: KanbanError) -> String {
    match err {
        KanbanError::InvalidInput(m) => m,
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn dashboard_reopen_demotes_transitive_descendants() {
    let (_dir, db, _path) = open_temp();
    let parent = db.create_task(&spec("parent"), T0).expect("parent");
    let mut cs = spec("child");
    cs.parents = vec![parent.id.clone()];
    let child = db.create_task(&cs, T0).expect("child");
    let mut gs = spec("grandchild");
    gs.parents = vec![child.id.clone()];
    let grand = db.create_task(&gs, T0).expect("grandchild");
    // An unrelated ready task must be left alone by the invalidation.
    let bystander = db.create_task(&spec("bystander"), T0).expect("bystander");

    let done = |id: &str, at: i64| {
        let c = db
            .claim_task(id, Some("w"), 600, None, at)
            .expect("claim")
            .expect("won");
        assert!(
            db.complete_task(id, &done_opts(c.run_id, "ok"), at + 1)
                .expect("complete")
        );
    };
    done(&parent.id, T0 + 1);
    done(&child.id, T0 + 3);
    let gclaim = db
        .claim_task(&grand.id, Some("gw"), 600, None, T0 + 5)
        .expect("claim grandchild")
        .expect("won");
    assert_eq!(
        db.get_task(&grand.id).expect("g").expect("p").status,
        TaskStatus::Running
    );

    // Reopen the done parent to triage from the dashboard.
    assert!(
        db.dashboard_drag(&parent.id, TaskStatus::Triage, T0 + 10)
            .expect("drag")
    );
    let p = db.get_task(&parent.id).expect("p").expect("present");
    assert_eq!(p.status, TaskStatus::Triage);
    let ps = event_payload(&db, &parent.id, "status");
    assert_eq!(ps.len(), 1, "{ps:?}");
    assert_eq!(ps[0]["status"], "triage");
    assert_eq!(ps[0]["requested_status"], "triage");

    // Two transitive demotions: the done child and the running grandchild.
    let c = db.get_task(&child.id).expect("c").expect("present");
    assert_eq!(c.status, TaskStatus::Todo);
    let g = db.get_task(&grand.id).expect("g").expect("present");
    assert_eq!(g.status, TaskStatus::Todo);
    assert!(g.claim_lock.is_none() && g.claim_expires.is_none());
    assert!(g.worker_pid.is_none() && g.worker_started_at.is_none());
    assert!(g.current_run_id.is_none());
    assert_eq!(
        db.get_task(&bystander.id).expect("b").expect("p").status,
        TaskStatus::Ready
    );

    // The grandchild's running attempt was closed as reclaimed.
    let runs = db.list_runs(&grand.id).expect("runs");
    let run = runs.iter().find(|r| r.id == gclaim.run_id).expect("run");
    assert_eq!(run.status, "reclaimed");
    assert_eq!(run.outcome.as_deref(), Some("reclaimed"));
    assert_eq!(run.ended_at, Some(T0 + 10));

    // Audit events on each demoted descendant, booked to the old run
    // when one was open.
    for (id, previous) in [(&child.id, "done"), (&grand.id, "running")] {
        let evs = event_payload(&db, id, "status");
        assert_eq!(evs.len(), 1, "{id}: {evs:?}");
        assert_eq!(evs[0]["status"], "todo");
        assert_eq!(evs[0]["previous_status"], previous);
        assert_eq!(evs[0]["reason"], "parent_reopened");
        assert_eq!(evs[0]["parent"], parent.id.as_str());
    }
    let g_status_event = db
        .list_events(&grand.id)
        .expect("events")
        .into_iter()
        .find(|e| e.kind == "status")
        .expect("status event");
    assert_eq!(g_status_event.run_id, Some(gclaim.run_id));

    // The old run can neither complete nor heartbeat any more.
    assert!(
        !db.complete_task(&grand.id, &done_opts(gclaim.run_id, "late"), T0 + 11)
            .expect("late complete")
    );
    assert!(
        !db.heartbeat_claim(&grand.id, &gclaim.claim_lock, 600, T0 + 11)
            .expect("late heartbeat")
    );
    assert_eq!(
        db.get_task(&grand.id).expect("g").expect("p").status,
        TaskStatus::Todo
    );
    // Post-commit readiness keeps the open descendants waiting.
    assert_eq!(db.recompute_ready(2, T0 + 12).expect("recompute"), 0);
}

#[test]
fn dashboard_drag_running_ready_guards_and_refusals() {
    let (_dir, db, _path) = open_temp();
    // Running -> ready: no retry phase, parents satisfied -> ready.
    let t = db.create_task(&spec("runner"), T0).expect("create");
    let claim = db
        .claim_task(&t.id, Some("w"), 600, None, T0)
        .expect("claim")
        .expect("won");
    db.record_worker_pid(&t.id, Some(claim.run_id), Some(&claim.claim_lock), 4242)
        .expect("pid");
    assert!(
        db.dashboard_drag(&t.id, TaskStatus::Ready, T0 + 1)
            .expect("drag")
    );
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert!(loaded.claim_lock.is_none() && loaded.worker_pid.is_none());
    let run = db
        .list_runs(&t.id)
        .expect("runs")
        .into_iter()
        .find(|r| r.id == claim.run_id)
        .expect("run");
    assert_eq!(run.status, "reclaimed");
    assert_eq!(
        run.summary.as_deref(),
        Some("status changed to ready (dashboard/direct)")
    );
    // The closed run keeps its pid evidence for the caller to act on.
    assert_eq!(run.worker_pid, Some(4242));
    let evs = event_payload(&db, &t.id, "status");
    assert_eq!(evs[0]["status"], "ready");
    assert_eq!(evs[0]["requested_status"], "ready");
    assert!(
        !db.complete_task(&t.id, &done_opts(claim.run_id, "late"), T0 + 2)
            .expect("late complete")
    );

    // Running review retry -> ready lands back in review.
    let r = db.create_task(&spec("reviewed"), T0).expect("create");
    let c1 = db
        .claim_task(&r.id, Some("impl"), 600, None, T0)
        .expect("claim")
        .expect("won");
    assert!(
        db.request_review(&r.id, Some("done"), None, Some(c1.run_id), false, T0 + 1)
            .expect("review")
    );
    let c2 = db
        .claim_review_task(&r.id, Some("rev"), 600, None, T0 + 2)
        .expect("claim review")
        .expect("won");
    assert!(
        db.dashboard_drag(&r.id, TaskStatus::Ready, T0 + 3)
            .expect("drag review retry")
    );
    assert_eq!(
        db.get_task(&r.id).expect("g").expect("p").status,
        TaskStatus::Review
    );
    let evs = event_payload(&db, &r.id, "status");
    assert_eq!(evs[0]["status"], "review");
    assert_eq!(evs[0]["requested_status"], "ready");
    let run = db
        .list_runs(&r.id)
        .expect("runs")
        .into_iter()
        .find(|x| x.id == c2.run_id)
        .expect("run");
    assert_eq!(
        run.summary.as_deref(),
        Some("status changed to review (dashboard/direct)")
    );

    // Ready guard: open parent lands the drag in todo, not ready.
    let open_parent = db.create_task(&spec("open parent"), T0).expect("p");
    let mut cs = spec("gated");
    cs.parents = vec![open_parent.id.clone()];
    let gated = db.create_task(&cs, T0).expect("gated");
    assert!(
        db.dashboard_drag(&gated.id, TaskStatus::Triage, T0 + 4)
            .expect("to triage")
    );
    assert!(
        db.dashboard_drag(&gated.id, TaskStatus::Ready, T0 + 5)
            .expect("to ready")
    );
    assert_eq!(
        db.get_task(&gated.id).expect("g").expect("p").status,
        TaskStatus::Todo
    );
    let evs = event_payload(&db, &gated.id, "status");
    assert_eq!(evs[1]["status"], "todo");
    assert_eq!(evs[1]["requested_status"], "ready");

    // Refusals: other targets are a typed error and change nothing;
    // a missing task or a no-op move is Ok(false) with no event.
    let before = db.list_events(&gated.id).expect("events").len();
    for bad in [
        TaskStatus::Running,
        TaskStatus::Done,
        TaskStatus::Archived,
        TaskStatus::Blocked,
        TaskStatus::Review,
        TaskStatus::Scheduled,
    ] {
        let msg = invalid_input_message(
            db.dashboard_drag(&gated.id, bad, T0 + 6)
                .expect_err("bad target refused"),
        );
        assert!(msg.contains(bad.as_str()), "{msg}");
    }
    assert!(
        !db.dashboard_drag("t_missing", TaskStatus::Todo, T0 + 6)
            .expect("missing")
    );
    assert!(
        !db.dashboard_drag(&gated.id, TaskStatus::Todo, T0 + 6)
            .expect("no-op")
    );
    assert_eq!(db.list_events(&gated.id).expect("events").len(), before);
    assert_eq!(
        db.get_task(&gated.id).expect("g").expect("p").status,
        TaskStatus::Todo
    );
}

#[test]
fn dashboard_link_distinguishes_added_from_gated() {
    let (_dir, db, _path) = open_temp();
    let done_parent = db.create_task(&spec("done parent"), T0).expect("dp");
    assert!(
        db.complete_task(
            &done_parent.id,
            &CompleteOpts {
                result: Some("ok".into()),
                ..Default::default()
            },
            T0 + 1
        )
        .expect("complete")
    );
    let open_parent = db.create_task(&spec("open parent"), T0).expect("op");
    let x = db.create_task(&spec("x"), T0).expect("x");
    let y = db.create_task(&spec("y"), T0).expect("y");

    // Done parent: edge created, child not gated.
    assert!(
        !db.link_tasks_with_gate(&done_parent.id, &x.id, T0 + 2)
            .expect("link done parent")
    );
    assert_eq!(
        db.parent_ids(&x.id).expect("parents"),
        vec![done_parent.id.clone()]
    );
    assert_eq!(
        db.get_task(&x.id).expect("x").expect("p").status,
        TaskStatus::Ready
    );
    let linked = event_payload(&db, &x.id, "linked");
    assert_eq!(linked.len(), 1);
    assert_eq!(linked[0]["parent"], done_parent.id.as_str());
    assert_eq!(linked[0]["child"], x.id.as_str());

    // Open parent: the ready child is gated back to todo.
    assert!(
        db.link_tasks_with_gate(&open_parent.id, &y.id, T0 + 3)
            .expect("link open parent")
    );
    assert_eq!(
        db.get_task(&y.id).expect("y").expect("p").status,
        TaskStatus::Todo
    );
    let waits = event_payload(&db, &y.id, "dependency_wait");
    assert_eq!(waits.len(), 1);
    assert_eq!(waits[0]["parent"], open_parent.id.as_str());
    assert_eq!(event_payload(&db, &y.id, "linked").len(), 1);

    // Re-linking an existing edge: no gate, no duplicate audit.
    assert!(
        !db.link_tasks_with_gate(&open_parent.id, &y.id, T0 + 4)
            .expect("relink")
    );
    assert_eq!(event_payload(&db, &y.id, "linked").len(), 1);

    // A back edge (child can already reach parent) is refused before
    // insertion, transitively too.
    let msg = invalid_input_message(
        db.link_tasks_with_gate(&y.id, &open_parent.id, T0 + 5)
            .expect_err("cycle"),
    );
    assert_eq!(
        msg,
        format!(
            "linking {} -> {} would create a cycle",
            y.id, open_parent.id
        )
    );
    let z = db.create_task(&spec("z"), T0).expect("z");
    assert!(db.link_tasks_at(&y.id, &z.id, T0 + 5).expect("y->z"));
    let msg = invalid_input_message(
        db.link_tasks_with_gate(&z.id, &open_parent.id, T0 + 5)
            .expect_err("transitive cycle"),
    );
    assert!(msg.ends_with("would create a cycle"), "{msg}");
    assert!(db.parent_ids(&open_parent.id).expect("parents").is_empty());

    // Self, unknown ids and a running child are refused with the
    // upstream messages and change nothing.
    assert_eq!(
        invalid_input_message(
            db.link_tasks_with_gate(&x.id, &x.id, T0 + 6)
                .expect_err("self")
        ),
        "a task cannot depend on itself"
    );
    assert_eq!(
        invalid_input_message(
            db.link_tasks_with_gate("t_nope1", "t_nope2", T0 + 6)
                .expect_err("unknown")
        ),
        "unknown task(s): t_nope1, t_nope2"
    );
    assert_eq!(
        invalid_input_message(
            db.link_tasks_with_gate(&x.id, "t_nope2", T0 + 6)
                .expect_err("unknown child")
        ),
        "unknown task(s): t_nope2"
    );
    let r = db.create_task(&spec("running child"), T0).expect("r");
    db.claim_task(&r.id, Some("w"), 600, None, T0 + 6)
        .expect("claim")
        .expect("won");
    assert_eq!(
        invalid_input_message(
            db.link_tasks_with_gate(&open_parent.id, &r.id, T0 + 7)
                .expect_err("running child")
        ),
        format!(
            "cannot link {} -> {}: child is already running",
            open_parent.id, r.id
        )
    );
    assert!(db.parent_ids(&r.id).expect("parents").is_empty());

    // Existing link_tasks_at semantics survive: returns inserted, and
    // still gates a ready child without a `linked` audit row.
    let w = db.create_task(&spec("w"), T0).expect("w");
    assert!(
        db.link_tasks_at(&open_parent.id, &w.id, T0 + 8)
            .expect("insert")
    );
    assert!(
        !db.link_tasks_at(&open_parent.id, &w.id, T0 + 8)
            .expect("dup")
    );
    assert_eq!(
        db.get_task(&w.id).expect("w").expect("p").status,
        TaskStatus::Todo
    );
    assert!(event_payload(&db, &w.id, "linked").is_empty());
    // link_tasks_at keeps its own self-link and unknown-id errors.
    assert!(matches!(
        db.link_tasks_at(&w.id, &w.id, T0 + 8),
        Err(KanbanError::InvalidInput(_))
    ));
    assert!(matches!(
        db.link_tasks_at("t_nope", &w.id, T0 + 8),
        Err(KanbanError::UnknownParent { .. })
    ));
}

#[test]
fn dashboard_stale_run_cannot_reclaim_replacement() {
    let (_dir, db, _path) = open_temp();
    let t = db.create_task(&spec("fenced"), T0).expect("create");

    // Worker A claims; the dashboard reclaims exactly run A.
    let a = db
        .claim_task(&t.id, Some("wa"), 600, None, T0)
        .expect("claim a")
        .expect("won a");
    assert!(
        db.reclaim_dashboard_run(&t.id, Some(a.run_id), Some("stuck"), T0 + 1)
            .expect("reclaim a")
    );
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert!(loaded.claim_lock.is_none() && loaded.current_run_id.is_none());
    let run_a = db
        .list_runs(&t.id)
        .expect("runs")
        .into_iter()
        .find(|r| r.id == a.run_id)
        .expect("run a");
    assert_eq!(run_a.status, "reclaimed");
    assert_eq!(run_a.error.as_deref(), Some("manual_reclaim: stuck"));
    let evs = event_payload(&db, &t.id, "reclaimed");
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0]["manual"], true);
    assert_eq!(evs[0]["reason"], "stuck");
    assert_eq!(evs[0]["prev_lock"], a.claim_lock.as_str());
    assert_eq!(evs[0]["retry_status"], "ready");

    // Worker B claims and fails; worker C replaces it. The failure
    // streak belongs to the replacement and must survive stale clicks.
    let b = db
        .claim_task(&t.id, Some("wb"), 600, None, T0 + 2)
        .expect("claim b")
        .expect("won b");
    db.fail_task(&t.id, Some(b.run_id), "boom", 10, T0 + 3)
        .expect("fail b");
    let c = db
        .claim_task(&t.id, Some("wc"), 600, None, T0 + 4)
        .expect("claim c")
        .expect("won c");
    assert_eq!(
        db.get_task(&t.id)
            .expect("get")
            .expect("present")
            .consecutive_failures,
        1
    );

    // Stale A (reclaimed) and stale B (ended) are refused; C keeps
    // its lock, run, status and failure streak; nothing is audited.
    let events_before = db.list_events(&t.id).expect("events").len();
    for stale in [a.run_id, b.run_id, c.run_id + 1000] {
        assert!(
            !db.reclaim_dashboard_run(&t.id, Some(stale), Some("stale"), T0 + 5)
                .expect("stale reclaim")
        );
    }
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Running);
    assert_eq!(loaded.claim_lock.as_deref(), Some(c.claim_lock.as_str()));
    assert_eq!(loaded.current_run_id, Some(c.run_id));
    assert_eq!(loaded.consecutive_failures, 1);
    assert_eq!(db.list_events(&t.id).expect("events").len(), events_before);
    let run_c = db
        .list_runs(&t.id)
        .expect("runs")
        .into_iter()
        .find(|r| r.id == c.run_id)
        .expect("run c");
    assert!(run_c.ended_at.is_none());
    // C's heartbeat still lands under its own lock.
    assert!(
        db.record_heartbeat(&t.id, &c.claim_lock, T0 + 6)
            .expect("hb c")
    );

    // Missing task is false, never an error.
    assert!(
        !db.reclaim_dashboard_run("t_missing", Some(c.run_id), None, T0 + 6)
            .expect("missing")
    );

    // The exact replacement run reclaims, ends C and clears the
    // streak in the same transaction.
    assert!(
        db.reclaim_dashboard_run(&t.id, Some(c.run_id), None, T0 + 7)
            .expect("reclaim c")
    );
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert!(loaded.claim_lock.is_none() && loaded.current_run_id.is_none());
    assert_eq!(loaded.consecutive_failures, 0);
    assert!(loaded.last_failure_error.is_none());
    let run_c = db
        .list_runs(&t.id)
        .expect("runs")
        .into_iter()
        .find(|r| r.id == c.run_id)
        .expect("run c");
    assert_eq!(run_c.status, "reclaimed");
    assert_eq!(
        run_c.error.as_deref(),
        Some(format!("manual_reclaim lock={}", c.claim_lock).as_str())
    );
    assert!(
        !db.record_heartbeat(&t.id, &c.claim_lock, T0 + 8)
            .expect("hb after reclaim")
    );
    assert_eq!(event_payload(&db, &t.id, "reclaimed").len(), 2);
}

#[test]
fn dashboard_reassign_claim_is_atomic() {
    let (_dir, db, _path) = open_temp();
    let mut s = spec("reassign me");
    s.assignee = Some("dev".into());
    let t = db.create_task(&s, T0).expect("create");
    let c1 = db
        .claim_task(&t.id, Some("w1"), 600, None, T0)
        .expect("claim 1")
        .expect("won 1");
    db.fail_task(&t.id, Some(c1.run_id), "boom", 10, T0 + 1)
        .expect("fail 1");
    let c2 = db
        .claim_task(&t.id, Some("w2"), 600, None, T0 + 2)
        .expect("claim 2")
        .expect("won 2");

    // Without reclaim_first a running claim is refused: false, no
    // event, the worker keeps its claim and its failure streak.
    let events_before = db.list_events(&t.id).expect("events").len();
    assert!(
        !db.reassign_dashboard_task(&t.id, Some("Other"), false, None, T0 + 3)
            .expect("refused")
    );
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Running);
    assert_eq!(loaded.assignee.as_deref(), Some("dev"));
    assert_eq!(loaded.claim_lock.as_deref(), Some(c2.claim_lock.as_str()));
    assert_eq!(loaded.current_run_id, Some(c2.run_id));
    assert_eq!(loaded.consecutive_failures, 1);
    assert_eq!(db.list_events(&t.id).expect("events").len(), events_before);

    // With reclaim_first the reclaim and the assignment land together.
    assert!(
        db.reassign_dashboard_task(&t.id, Some("  Other "), true, None, T0 + 4)
            .expect("reassign")
    );
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(loaded.assignee.as_deref(), Some("other"));
    assert!(loaded.claim_lock.is_none() && loaded.current_run_id.is_none());
    assert_eq!(loaded.consecutive_failures, 0);
    let run = db
        .list_runs(&t.id)
        .expect("runs")
        .into_iter()
        .find(|r| r.id == c2.run_id)
        .expect("run 2");
    assert_eq!(run.status, "reclaimed");
    assert_eq!(run.error.as_deref(), Some("manual_reclaim: reassign"));
    let events = db.list_events(&t.id).expect("events");
    let tail: Vec<&str> = events[events_before..]
        .iter()
        .map(|e| e.kind.as_str())
        .collect();
    assert_eq!(tail, ["reclaimed", "assigned"]);
    let reclaimed = event_payload(&db, &t.id, "reclaimed");
    assert_eq!(reclaimed[0]["reason"], "reassign");
    let assigned = event_payload(&db, &t.id, "assigned");
    assert_eq!(assigned.last().expect("assigned")["assignee"], "other");
    assert_eq!(assigned.last().expect("assigned")["from"], "dev");

    // Idle task: reclaim_first is harmless; an explicit reason is kept
    // only when something was reclaimed. Unassign works, missing is false.
    assert!(
        db.reassign_dashboard_task(&t.id, None, true, Some("idle"), T0 + 5)
            .expect("unassign idle")
    );
    let loaded = db.get_task(&t.id).expect("get").expect("present");
    assert_eq!(loaded.assignee, None);
    assert_eq!(loaded.status, TaskStatus::Ready);
    assert_eq!(event_payload(&db, &t.id, "reclaimed").len(), 1);
    assert!(
        !db.reassign_dashboard_task("t_missing", Some("x"), true, None, T0 + 5)
            .expect("missing")
    );

    // Unchanged assignee keeps the failure streak (assign_task's rule).
    let c3 = db
        .claim_task(&t.id, Some("w3"), 600, None, T0 + 6)
        .expect("claim 3")
        .expect("won 3");
    db.fail_task(&t.id, Some(c3.run_id), "boom again", 10, T0 + 7)
        .expect("fail 3");
    assert!(
        db.reassign_dashboard_task(&t.id, None, false, None, T0 + 8)
            .expect("same assignee")
    );
    assert_eq!(
        db.get_task(&t.id)
            .expect("get")
            .expect("present")
            .consecutive_failures,
        1
    );
}
