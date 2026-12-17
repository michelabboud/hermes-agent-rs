//! Dispatcher tests: exit classification matrix, concurrency bound,
//! lease reclaim inside the tick, PR mismatch booking, and the
//! two-dispatcher / two-holder race (never double-claim).

use hermes_kanban::{
    BlockKind, CreateTask, Dispatcher, ExitClassification, KanbanDb, RawExit, TaskStatus, TickCaps,
    WorkerContext, WorkerOutcome, booked_exit_for_raw, classify_exit_code, classify_outcome,
    classify_worker_exit,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Barrier, Mutex};

const T0: i64 = 1_700_000_000;

fn open_temp() -> (tempfile::TempDir, KanbanDb, PathBuf) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let path = dir.path().join("kanban.db");
    let db = KanbanDb::open(&path).expect("open kanban db");
    (dir, db, path)
}

fn create(db: &KanbanDb, title: &str) -> hermes_kanban::Task {
    db.create_task(
        &CreateTask {
            title: title.to_string(),
            ..Default::default()
        },
        T0,
    )
    .expect("create")
}

fn done_outcome() -> WorkerOutcome {
    WorkerOutcome::Done {
        result: Some("ok".into()),
        summary: None,
        observed_pr_head_sha: None,
    }
}

/// Fake worker scripted by task title; unscripted tasks complete.
fn scripted(script: HashMap<String, WorkerOutcome>) -> impl Fn(&WorkerContext) -> WorkerOutcome {
    move |ctx: &WorkerContext| script.get(&ctx.title).cloned().unwrap_or_else(done_outcome)
}

#[test]
fn classification_matrix_pure() {
    assert_eq!(classify_exit_code(0), RawExit::CleanExit);
    assert_eq!(classify_exit_code(75), RawExit::RateLimited);
    assert_eq!(classify_exit_code(78), RawExit::TerminalProvider);
    assert_eq!(classify_exit_code(1), RawExit::NonzeroExit(1));
    assert_eq!(classify_worker_exit(Some(0), None), RawExit::CleanExit);
    assert_eq!(classify_worker_exit(None, Some(9)), RawExit::Signaled(9));
    assert_eq!(classify_worker_exit(Some(1), Some(9)), RawExit::Signaled(9));
    assert_eq!(classify_worker_exit(None, None), RawExit::Unknown);
    // Booked six-way: clean exit while running is a crash, never done.
    assert_eq!(
        booked_exit_for_raw(RawExit::CleanExit),
        ExitClassification::Crashed
    );
    assert_eq!(
        booked_exit_for_raw(RawExit::Signaled(9)),
        ExitClassification::Crashed
    );
    assert_eq!(
        booked_exit_for_raw(RawExit::Unknown),
        ExitClassification::Crashed
    );
    assert_eq!(
        booked_exit_for_raw(RawExit::RateLimited),
        ExitClassification::Failed
    );
    assert_eq!(
        booked_exit_for_raw(RawExit::TerminalProvider),
        ExitClassification::Failed
    );
    assert_eq!(
        booked_exit_for_raw(RawExit::NonzeroExit(3)),
        ExitClassification::Failed
    );
    assert_eq!(classify_outcome(&done_outcome()), ExitClassification::Done);
    assert_eq!(
        classify_outcome(&WorkerOutcome::Failed {
            error: "x".into(),
            exit_code: Some(1)
        }),
        ExitClassification::Failed
    );
    assert_eq!(
        classify_outcome(&WorkerOutcome::Blocked {
            kind: BlockKind::Capability,
            reason: "x".into()
        }),
        ExitClassification::Blocked
    );
    assert_eq!(
        classify_outcome(&WorkerOutcome::Cancelled { reason: "x".into() }),
        ExitClassification::Cancelled
    );
    assert_eq!(
        classify_outcome(&WorkerOutcome::Crashed {
            error: "x".into(),
            exit_code: None,
            signal: Some(9)
        }),
        ExitClassification::Crashed
    );
    assert_eq!(ExitClassification::LeaseExpired.as_str(), "reclaimed");
}

#[test]
fn dispatch_respects_concurrency_bound() {
    let (_dir, db, _path) = open_temp();
    let mut ids = Vec::new();
    for i in 0..5 {
        ids.push(create(&db, &format!("t{i}")).id);
    }
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    let worker = move |ctx: &WorkerContext| {
        seen2.lock().expect("lock").push(ctx.task_id.clone());
        done_outcome()
    };
    let dispatcher = Dispatcher {
        max_concurrency: 2,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let r1 = dispatcher.tick(&db, &worker, T0 + 1).expect("tick1");
    assert_eq!(r1.spawned, 2);
    assert_eq!(r1.done, 2);
    assert_eq!(r1.running_after, 0);
    assert_eq!(
        db.list_tasks(Some(TaskStatus::Ready), None)
            .expect("ready")
            .len(),
        3
    );
    let r2 = dispatcher.tick(&db, &worker, T0 + 2).expect("tick2");
    assert_eq!(r2.spawned, 2);
    let r3 = dispatcher.tick(&db, &worker, T0 + 3).expect("tick3");
    assert_eq!(r3.spawned, 1);
    assert_eq!(seen.lock().expect("lock").len(), 5);
    for id in &ids {
        assert_eq!(
            db.get_task(id).expect("get").expect("p").status,
            TaskStatus::Done
        );
    }

    // A pre-claimed running task consumes the whole budget of 1.
    let held = create(&db, "held");
    assert!(
        db.claim_task(&held.id, Some("manual"), 3600, None, T0 + 4)
            .expect("claim")
            .is_some()
    );
    let dispatcher1 = Dispatcher {
        max_concurrency: 1,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let r = dispatcher1.tick(&db, &worker, T0 + 5).expect("tick bound");
    assert_eq!(r.spawned, 0);
    assert_eq!(r.running_after, 1);
}

#[test]
fn dispatch_exit_matrix_booking() {
    let (_dir, db, _path) = open_temp();
    let t_done = create(&db, "done");
    let t_rate = create(&db, "rate75");
    let t_term = create(&db, "term78");
    let t_fail = create(&db, "fail");
    let t_block = create(&db, "block");
    let t_cancel = create(&db, "cancel");
    let t_crash = create(&db, "crash");
    let mut script: HashMap<String, WorkerOutcome> = HashMap::new();
    script.insert(
        "rate75".into(),
        WorkerOutcome::Failed {
            error: "throttled".into(),
            exit_code: Some(75),
        },
    );
    script.insert(
        "term78".into(),
        WorkerOutcome::Failed {
            error: "bad config".into(),
            exit_code: Some(78),
        },
    );
    script.insert(
        "fail".into(),
        WorkerOutcome::Failed {
            error: "nope".into(),
            exit_code: Some(1),
        },
    );
    script.insert(
        "block".into(),
        WorkerOutcome::Blocked {
            kind: BlockKind::NeedsInput,
            reason: "human pls".into(),
        },
    );
    script.insert(
        "cancel".into(),
        WorkerOutcome::Cancelled {
            reason: "operator stop".into(),
        },
    );
    script.insert(
        "crash".into(),
        WorkerOutcome::Crashed {
            error: "segfault".into(),
            exit_code: None,
            signal: Some(11),
        },
    );
    let worker = scripted(script);
    let dispatcher = Dispatcher {
        max_concurrency: 10,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let r = dispatcher.tick(&db, &worker, T0 + 1).expect("tick");
    assert_eq!(r.spawned, 7);
    assert_eq!(r.done, 1);
    assert_eq!(r.rate_limited, 1);
    assert_eq!(r.terminal_blocked, 1);
    assert_eq!(r.failed, 1);
    assert_eq!(r.blocked, 1);
    assert_eq!(r.cancelled, 1);
    assert_eq!(r.crashed, 1);

    let get = |t: &hermes_kanban::Task| db.get_task(&t.id).expect("get").expect("p");
    assert_eq!(get(&t_done).status, TaskStatus::Done);
    // 75: free requeue, no failure counted.
    let l = get(&t_rate);
    assert_eq!(l.status, TaskStatus::Ready);
    assert_eq!(l.consecutive_failures, 0);
    assert_eq!(
        db.list_runs(&t_rate.id).expect("runs")[0]
            .outcome
            .as_deref(),
        Some("rate_limited")
    );
    // 78: sticky blocked on first occurrence (limit is 2, trip is forced).
    let l = get(&t_term);
    assert_eq!(l.status, TaskStatus::Blocked);
    assert_eq!(l.consecutive_failures, 1);
    assert_eq!(
        db.recompute_ready(2, T0 + 2).expect("recompute"),
        0,
        "sticky holds"
    );
    assert_eq!(get(&t_term).status, TaskStatus::Blocked);
    // Plain failure: counted, requeued below the limit.
    let l = get(&t_fail);
    assert_eq!(l.status, TaskStatus::Ready);
    assert_eq!(l.consecutive_failures, 1);
    // Typed block parks blocked with its kind.
    let l = get(&t_block);
    assert_eq!(l.status, TaskStatus::Blocked);
    assert_eq!(l.block_kind, Some(BlockKind::NeedsInput));
    // Cancelled: free requeue, no failure.
    let l = get(&t_cancel);
    assert_eq!(l.status, TaskStatus::Ready);
    assert_eq!(l.consecutive_failures, 0);
    assert_eq!(
        db.list_runs(&t_cancel.id).expect("runs")[0]
            .outcome
            .as_deref(),
        Some("cancelled")
    );
    // Crashed: counted, requeued below the limit.
    let l = get(&t_crash);
    assert_eq!(l.status, TaskStatus::Ready);
    assert_eq!(l.consecutive_failures, 1);
    assert_eq!(
        db.list_runs(&t_crash.id).expect("runs")[0]
            .outcome
            .as_deref(),
        Some("crashed")
    );
}

#[test]
fn dispatch_repeated_failure_trips_breaker() {
    let (_dir, db, _path) = open_temp();
    let task = create(&db, "always fails");
    let worker = scripted(HashMap::from([(
        "always fails".to_string(),
        WorkerOutcome::Failed {
            error: "no".into(),
            exit_code: Some(1),
        },
    )]));
    let dispatcher = Dispatcher {
        max_concurrency: 1,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let r1 = dispatcher.tick(&db, &worker, T0 + 1).expect("tick1");
    assert_eq!((r1.failed, r1.blocked), (1, 0));
    let r2 = dispatcher.tick(&db, &worker, T0 + 2).expect("tick2");
    assert_eq!((r2.failed, r2.blocked), (1, 1));
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Blocked
    );
}

#[test]
fn dispatch_reclaims_expired_lease_then_runs_same_tick() {
    let (_dir, db, _path) = open_temp();
    let task = create(&db, "orphaned");
    assert!(
        db.claim_task(&task.id, Some("dead-worker"), 5, None, T0)
            .expect("claim")
            .is_some()
    );
    let worker = scripted(HashMap::new());
    let dispatcher = Dispatcher {
        max_concurrency: 1,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let r = dispatcher.tick(&db, &worker, T0 + 10).expect("tick");
    assert_eq!(r.lease_expired, 1);
    assert_eq!(r.done, 1);
    assert_eq!(
        db.get_task(&task.id).expect("get").expect("p").status,
        TaskStatus::Done
    );
    let outcomes: Vec<Option<String>> = db
        .list_runs(&task.id)
        .expect("runs")
        .into_iter()
        .map(|r| r.outcome)
        .collect();
    assert_eq!(
        outcomes,
        vec![Some("reclaimed".to_string()), Some("completed".to_string())]
    );
}

#[test]
fn dispatch_pr_mismatch_parks_blocked() {
    let (_dir, db, _path) = open_temp();
    let expected = "c".repeat(40);
    let mut s = CreateTask {
        title: "pr work".into(),
        ..Default::default()
    };
    s.pr_url = Some("https://github.com/o/r/pull/3".into());
    s.pr_expected_head_sha = Some(expected.clone());
    let bad = db.create_task(&s, T0).expect("bad pr task");
    s.title = "pr ok".into();
    let good = db.create_task(&s, T0).expect("good pr task");
    let worker = move |ctx: &WorkerContext| WorkerOutcome::Done {
        result: Some("done".into()),
        summary: None,
        observed_pr_head_sha: Some(if ctx.title == "pr work" {
            "d".repeat(40)
        } else {
            expected.clone()
        }),
    };
    let dispatcher = Dispatcher {
        max_concurrency: 2,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let r = dispatcher.tick(&db, &worker, T0 + 1).expect("tick");
    assert_eq!(r.pr_mismatch, 1);
    assert_eq!(r.done, 1);
    assert_eq!(r.blocked, 1);
    let l = db.get_task(&bad.id).expect("get").expect("p");
    assert_eq!(l.status, TaskStatus::Blocked);
    assert_eq!(l.block_kind, Some(BlockKind::NeedsInput));
    assert!(l.last_failure_error.is_none());
    assert_eq!(
        db.get_task(&good.id).expect("get").expect("p").status,
        TaskStatus::Done
    );
}

#[test]
fn concurrent_holders_never_double_claim() {
    let (_dir, db, path) = open_temp();
    let mut ids = Vec::new();
    for i in 0..24 {
        ids.push(create(&db, &format!("race{i}")).id);
    }
    drop(db);
    let claimed: Arc<Mutex<HashMap<String, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for w in 0..2 {
            let claimed = claimed.clone();
            let barrier = barrier.clone();
            let ids = ids.clone();
            let path = path.clone();
            scope.spawn(move || {
                let db = KanbanDb::open(&path).expect("open second holder");
                barrier.wait();
                for id in &ids {
                    let claim = db
                        .claim_task(id, Some(&format!("racer{w}")), 600, None, T0 + 1)
                        .expect("claim");
                    if claim.is_some() {
                        *claimed.lock().expect("lock").entry(id.clone()).or_insert(0) += 1;
                    }
                }
            });
        }
    });
    let claimed = claimed.lock().expect("lock");
    assert_eq!(
        claimed.len(),
        24,
        "every task claimed exactly once: {claimed:?}"
    );
    assert!(
        claimed.values().all(|&n| n == 1),
        "double-claim detected: {claimed:?}"
    );
}

#[test]
fn concurrent_dispatchers_never_double_run() {
    let (_dir, db, path) = open_temp();
    for i in 0..12 {
        create(&db, &format!("job{i}"));
    }
    drop(db);
    let ran: Arc<Mutex<HashMap<String, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for _ in 0..2 {
            let ran = ran.clone();
            let barrier = barrier.clone();
            let path = path.clone();
            scope.spawn(move || {
                let db = KanbanDb::open(&path).expect("open holder");
                let dispatcher = Dispatcher {
                    max_concurrency: 8,
                    failure_limit: 2,
                    claim_ttl_seconds: 600,
                };
                let worker = move |ctx: &WorkerContext| {
                    *ran.lock()
                        .expect("lock")
                        .entry(ctx.task_id.clone())
                        .or_insert(0) += 1;
                    done_outcome()
                };
                barrier.wait();
                // One tick may legitimately claim only part of the board;
                // keep ticking until this handle sees no ready work twice.
                for _ in 0..6 {
                    dispatcher.tick(&db, &worker, T0 + 1).expect("tick");
                }
            });
        }
    });
    let ran = ran.lock().expect("lock");
    assert_eq!(ran.len(), 12, "every task ran: {ran:?}");
    assert!(
        ran.values().all(|&n| n == 1),
        "double-run detected: {ran:?}"
    );
}

#[test]
fn done_gate_requires_completion_and_tool_evidence() {
    use hermes_kanban::{DONE_GATE_REFUSAL, turn_satisfies_done_gate};
    assert!(turn_satisfies_done_gate(true, 1));
    assert!(turn_satisfies_done_gate(true, 7));
    assert!(!turn_satisfies_done_gate(true, 0), "bare reply never done");
    assert!(
        !turn_satisfies_done_gate(false, 3),
        "failed turn never done"
    );
    assert!(!turn_satisfies_done_gate(false, 0));
    assert!(
        DONE_GATE_REFUSAL.contains("without running any tool"),
        "{DONE_GATE_REFUSAL}"
    );
}

#[test]
fn per_profile_and_host_caps_defer_named_buckets() {
    let (_dir, db, _path) = open_temp();
    for title in ["a1", "a2", "b1"] {
        let assignee = if title.starts_with('a') {
            "alice"
        } else {
            "bob"
        };
        db.create_task(
            &CreateTask {
                title: title.to_string(),
                assignee: Some(assignee.into()),
                ..Default::default()
            },
            T0,
        )
        .expect("create");
    }
    let ran: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let ran2 = ran.clone();
    let worker = move |ctx: &WorkerContext| {
        ran2.lock().expect("lock").push(ctx.title.clone());
        done_outcome()
    };
    let dispatcher = Dispatcher {
        max_concurrency: 10,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    // Per-profile cap 1: second alice task defers by name, bob runs.
    let caps = TickCaps {
        max_in_progress_per_profile: Some(1),
        ..Default::default()
    };
    let r = dispatcher
        .tick_with_caps(&db, &worker, T0 + 1, &caps, false)
        .expect("capped tick");
    assert_eq!(r.spawned, 2, "{r:?}");
    assert_eq!(r.skipped_per_profile_capped.len(), 1, "{r:?}");
    assert_eq!(r.skipped_per_profile_capped[0].1, "alice");
    assert_eq!(r.skipped_per_profile_capped[0].2, 1);
    let mut ran_titles = ran.lock().expect("lock").clone();
    ran_titles.sort();
    assert_eq!(ran_titles.len(), 2, "{ran_titles:?}");
    assert!(ran_titles.contains(&"b1".to_string()), "{ran_titles:?}");
    assert!(
        ran_titles.iter().any(|t| t == "a1" || t == "a2"),
        "exactly one alice task ran: {ran_titles:?}"
    );

    // Host cap already consumed by other boards: nothing spawns.
    let host_caps = TickCaps {
        max_in_progress: Some(1),
        host_running_other_boards: 1,
        ..Default::default()
    };
    let r2 = dispatcher
        .tick_with_caps(&db, &worker, T0 + 2, &host_caps, false)
        .expect("host capped tick");
    assert_eq!(r2.spawned, 0, "{r2:?}");
    assert_eq!(ran.lock().expect("lock").len(), 2);
}

#[test]
fn dry_run_tick_previews_without_writing_or_running() {
    let (_dir, db, _path) = open_temp();
    let parent = create(&db, "parent");
    let child = db
        .create_task(
            &CreateTask {
                title: "child".into(),
                parents: vec![parent.id.clone()],
                assignee: Some("alice".into()),
                ..Default::default()
            },
            T0,
        )
        .expect("child");
    let ready = create(&db, "ready-one");
    let calls: Arc<Mutex<i64>> = Arc::new(Mutex::new(0));
    let calls2 = calls.clone();
    let worker = move |_ctx: &WorkerContext| {
        *calls2.lock().expect("lock") += 1;
        done_outcome()
    };
    let dispatcher = Dispatcher {
        max_concurrency: 5,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };
    let events_before: i64 = [parent.id.clone(), child.id.clone(), ready.id.clone()]
        .iter()
        .map(|id| db.list_events(id).expect("events").len() as i64)
        .sum();
    let r = dispatcher
        .tick_with_caps(&db, &worker, T0 + 1, &TickCaps::default(), true)
        .expect("dry tick");
    assert!(r.dry_run, "{r:?}");
    assert_eq!(r.claimed, 0);
    assert_eq!(r.spawned, 0);
    assert_eq!(*calls.lock().expect("lock"), 0, "worker must never run");
    // Parent is ready now; child is todo behind it and previews as
    // would-promote only after the parent completes (not yet).
    let mut would_ids: Vec<String> = r.would_spawn.iter().map(|(id, _)| id.clone()).collect();
    would_ids.sort();
    let mut expected_ids = vec![parent.id.clone(), ready.id.clone()];
    expected_ids.sort();
    assert_eq!(would_ids, expected_ids, "{r:?}");
    assert_eq!(r.promoted, 0, "{r:?}");
    // Zero writes: statuses and event rows unchanged.
    assert_eq!(
        db.get_task(&parent.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Ready
    );
    assert_eq!(
        db.get_task(&child.id)
            .expect("get")
            .expect("present")
            .status,
        TaskStatus::Todo
    );
    let events_after: i64 = [parent.id.clone(), child.id.clone(), ready.id.clone()]
        .iter()
        .map(|id| db.list_events(id).expect("events").len() as i64)
        .sum();
    assert_eq!(events_after, events_before);
}

#[test]
fn dashboard_tick_filters_before_claim_and_preview() {
    use hermes_kanban::dispatch::DispatchEligibility;

    let (_dir, db, _path) = open_temp();
    let mk = |title: &str, assignee: Option<&str>, now: i64| {
        db.create_task(
            &CreateTask {
                title: title.to_string(),
                assignee: assignee.map(str::to_string),
                ..Default::default()
            },
            now,
        )
        .expect("create")
    };
    // Dispatch order is created_at ASC: skipped rows come first, so a
    // budget of 1 only reaches the eligible card if the skipped rows
    // consumed no budget and were never claimed.
    let unassigned = mk("needs assignee", None, T0);
    let ghost = mk("unknown profile", Some("ghost"), T0 + 1);
    let eligible = mk("alice job", Some("alice"), T0 + 2);

    let ran: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let ran2 = ran.clone();
    let worker = move |ctx: &WorkerContext| {
        ran2.lock().expect("lock").push(ctx.task_id.clone());
        done_outcome()
    };
    let roster = ["alice"];
    let eligibility = |task: &hermes_kanban::Task| match task.assignee.as_deref() {
        None => DispatchEligibility::Unassigned,
        Some(a) if roster.contains(&a) => DispatchEligibility::Eligible,
        Some(_) => DispatchEligibility::Nonspawnable,
    };
    let dispatcher = Dispatcher {
        max_concurrency: 1,
        failure_limit: 2,
        claim_ttl_seconds: 600,
    };

    // Dry preview: same filtering, no writes, worker never invoked.
    let events_before: i64 = [&unassigned, &ghost, &eligible]
        .iter()
        .map(|t| db.list_events(&t.id).expect("events").len() as i64)
        .sum();
    let preview = dispatcher
        .tick_with_policy(
            &db,
            &worker,
            T0 + 10,
            &TickCaps::default(),
            true,
            &eligibility,
        )
        .expect("dry tick_with_policy");
    assert!(preview.dry_run, "{preview:?}");
    assert_eq!(preview.skipped_unassigned, vec![unassigned.id.clone()]);
    assert_eq!(preview.skipped_nonspawnable, vec![ghost.id.clone()]);
    assert_eq!(
        preview.would_spawn,
        vec![(eligible.id.clone(), "alice".to_string())],
        "{preview:?}"
    );
    assert_eq!(preview.receipts, Vec::<(String, i64, String)>::new());
    assert_eq!(*ran.lock().expect("lock"), Vec::<String>::new());
    for t in [&unassigned, &ghost, &eligible] {
        assert_eq!(
            db.get_task(&t.id).expect("get").expect("p").status,
            TaskStatus::Ready,
            "preview wrote {}",
            t.title
        );
        assert!(
            db.list_runs(&t.id).expect("runs").is_empty(),
            "preview claimed {}",
            t.title
        );
    }
    let events_after: i64 = [&unassigned, &ghost, &eligible]
        .iter()
        .map(|id| db.list_events(&id.id).expect("events").len() as i64)
        .sum();
    assert_eq!(events_after, events_before, "preview wrote events");

    // Real tick: only the eligible card is claimed and runs.
    let r = dispatcher
        .tick_with_policy(
            &db,
            &worker,
            T0 + 11,
            &TickCaps::default(),
            false,
            &eligibility,
        )
        .expect("tick_with_policy");
    assert_eq!(r.spawned, 1, "{r:?}");
    assert_eq!(r.done, 1, "{r:?}");
    assert_eq!(r.skipped_unassigned, vec![unassigned.id.clone()]);
    assert_eq!(r.skipped_nonspawnable, vec![ghost.id.clone()]);
    assert_eq!(
        *ran.lock().expect("lock"),
        vec![eligible.id.clone()],
        "worker invoked for a skipped card"
    );
    assert_eq!(
        db.get_task(&unassigned.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
    assert_eq!(
        db.get_task(&ghost.id).expect("get").expect("p").status,
        TaskStatus::Ready
    );
    assert_eq!(
        db.get_task(&eligible.id).expect("get").expect("p").status,
        TaskStatus::Done
    );
    // Receipt tuple carries the booked run outcome after booking.
    let runs = db.list_runs(&eligible.id).expect("runs");
    assert_eq!(runs.len(), 1);
    assert_eq!(
        r.receipts,
        vec![(eligible.id.clone(), runs[0].id, "completed".to_string())],
        "{r:?}"
    );
}

#[test]
fn default_assignment_does_not_overwrite_race() {
    let (_dir, db, _path) = open_temp();
    let unassigned = create(&db, "default me");
    let manual = db
        .create_task(
            &CreateTask {
                title: "already bob".into(),
                assignee: Some("bob".into()),
                ..Default::default()
            },
            T0,
        )
        .expect("manual sibling");
    // A todo child is not ready, so the default CAS must refuse it.
    let blocked_child = db
        .create_task(
            &CreateTask {
                title: "waiting child".into(),
                parents: vec![unassigned.id.clone()],
                ..Default::default()
            },
            T0,
        )
        .expect("child");

    assert!(
        db.assign_ready_default(&unassigned.id, "alice", T0 + 1)
            .expect("assign default"),
        "still-unassigned ready card takes the default"
    );
    let after = db.get_task(&unassigned.id).expect("get").expect("p");
    assert_eq!(after.assignee.as_deref(), Some("alice"));
    let assigned_events: Vec<_> = db
        .list_events(&unassigned.id)
        .expect("events")
        .into_iter()
        .filter(|e| e.kind == "assigned")
        .collect();
    assert_eq!(assigned_events.len(), 1, "{assigned_events:?}");
    assert!(
        assigned_events[0]
            .payload
            .as_deref()
            .unwrap_or_default()
            .contains("\"alice\""),
        "assigned event payload: {:?}",
        assigned_events[0].payload
    );

    // Race lost: a second default never overwrites the first winner.
    assert!(
        !db.assign_ready_default(&unassigned.id, "carol", T0 + 2)
            .expect("second default"),
        "already-assigned card refuses a second default"
    );
    assert_eq!(
        db.get_task(&unassigned.id)
            .expect("get")
            .expect("p")
            .assignee
            .as_deref(),
        Some("alice")
    );

    // Manually assigned sibling is untouched.
    assert!(
        !db.assign_ready_default(&manual.id, "alice", T0 + 3)
            .expect("manual default"),
        "manually assigned sibling refuses the default"
    );
    assert_eq!(
        db.get_task(&manual.id)
            .expect("get")
            .expect("p")
            .assignee
            .as_deref(),
        Some("bob")
    );

    // Non-ready and missing cards refuse without writing an assignee.
    assert!(
        !db.assign_ready_default(&blocked_child.id, "alice", T0 + 4)
            .expect("child default"),
        "todo card is not a ready default candidate"
    );
    assert_eq!(
        db.get_task(&blocked_child.id)
            .expect("get")
            .expect("p")
            .assignee,
        None
    );
    assert!(
        !db.assign_ready_default("t_missing0", "alice", T0 + 5)
            .expect("missing default")
    );
}
