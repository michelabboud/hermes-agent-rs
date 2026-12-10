//! Kernel tests: schema/migration, CAS lifecycle, breaker, leases,
//! review lane, PR exact-head gate, malformed-input safety.

use hermes_kanban::{BlockKind, CompleteOpts, CreateTask, KanbanDb, KanbanError, TaskStatus};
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
    assert_eq!(db.schema_version().expect("version"), 1);
    let mode: String = db
        .with_connection(|c| Ok(c.query_row("PRAGMA journal_mode", [], |r| r.get(0))?))
        .expect("pragma");
    assert_eq!(mode.to_lowercase(), "wal");
    let task = db.create_task(&spec("persist me"), T0).expect("create");
    drop(db);
    // Re-open: schema applies idempotently, data survives.
    let db2 = KanbanDb::open(&path).expect("reopen");
    assert_eq!(db2.schema_version().expect("version"), 1);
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
    // Wrong run id: CAS loses, still running.
    assert!(
        !db.complete_task(&task.id, &done_opts(claim.run_id + 99, "x"), T0 + 1)
            .expect("wrong run")
    );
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
