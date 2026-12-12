//! Integration tests: loop lifecycle (CAS tick claim/complete/
//! abandon), completion order, self-paced digest, every-n-turns
//! cadence, and the `run_loop` driver stop matrix.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

use hermes_goals::{
    GoalStatus, GoalsError, InMemoryStateMetaStore, JudgeVerdict, LoopCadence, LoopDefinition,
    LoopMode, LoopState, LoopStatus, LoopStore, ParsedJudge, RunConfig, StateMetaStore, StopReason,
    StoreError, TurnFn, digest_response, loop_key, new_claim_token, response_signals_complete,
    run_loop,
};

fn fresh_loops() -> (LoopStore<InMemoryStateMetaStore>, InMemoryStateMetaStore) {
    let store = InMemoryStateMetaStore::new();
    (LoopStore::new(store.clone()), store)
}

fn interval_def(prompt: &str) -> LoopDefinition {
    LoopDefinition::new(prompt, LoopCadence::IntervalSeconds(30.0))
}

#[test]
fn legacy_loop_row_defaults() {
    // Python test_loops.py test_old_row_missing_fields vector.
    let state = LoopState::from_json(r#"{"prompt": "p"}"#).unwrap();
    assert_eq!(state.max_ticks, 100);
    assert_eq!(state.mode, LoopMode::Interval);
    assert!(!state.awaiting_response);
    assert_eq!(state.cadence_every_n_turns, 0);
    // Present-but-null max_ticks decodes to zero in the Python codec
    // (falsy -> type zero); canonical parse keeps that via the codec.
    let nulled = LoopState::from_json(r#"{"prompt":"p","max_ticks":null}"#).unwrap();
    assert_eq!(nulled.max_ticks, 0);
    // Canonical write carries cadence accounting fields.
    let value: serde_json::Value = serde_json::from_str(&state.to_json().unwrap()).unwrap();
    assert_eq!(value["cadence_every_n_turns"], 0);
    assert_eq!(value["turns_observed"], 0);
    assert_eq!(value["next_due_turn"], 0);
    // Unknown status/mode are corruption, not defaults.
    assert!(LoopState::from_json(r#"{"prompt":"p","status":"weird"}"#).is_err());
    assert!(LoopState::from_json(r#"{"prompt":"p","mode":"cron"}"#).is_err());
    assert!(LoopState::from_json("{bad").is_err());
    assert!(LoopState::from_json("[]").is_err());
}

#[test]
fn fire_complete_cycle_reschedules_from_turn_end() {
    let (loops, _store) = fresh_loops();
    let state = loops
        .set_loop("s1", &interval_def("check the build"), 100.0)
        .unwrap();
    assert_eq!(state.next_due_at, 100.0);
    assert!(loops.is_due("s1", 100.0).unwrap());
    let prompt = loops
        .fire_tick("s1", 100.0, &new_claim_token())
        .unwrap()
        .unwrap();
    assert!(
        prompt.starts_with("[/loop wakeup #1, every 30s]"),
        "{prompt}"
    );
    assert!(prompt.contains("check the build"));
    // Mid-wakeup: not due again.
    assert!(!loops.is_due("s1", 1000.0).unwrap());
    let outcome = loops
        .complete_tick("s1", "still building", 130.0, None)
        .unwrap();
    assert!(!outcome.stopped);
    assert_eq!(outcome.status, Some(LoopStatus::Active));
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.next_due_at, 160.0);
    assert_eq!(state.ticks_fired, 1);
    assert!(!loops.is_due("s1", 159.0).unwrap());
    assert!(loops.is_due("s1", 160.0).unwrap());
}

#[test]
fn slash_prompt_passes_through_raw() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("/recap"), 0.0).unwrap();
    let prompt = loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    assert_eq!(prompt, "/recap");
}

#[test]
fn abandon_rolls_back_tick() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    assert!(loops.abandon_tick("s1").unwrap());
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.ticks_fired, 0);
    assert!(!state.awaiting_response);
    // Python parity: abandon rolls back ticks/awaiting but keeps the
    // provisional next_due_at set at fire time (no tight-loop refire).
    assert!(!loops.is_due("s1", 0.0).unwrap());
    assert!(loops.is_due("s1", 30.0).unwrap());
    // Second abandon is a no-op.
    assert!(!loops.abandon_tick("s1").unwrap());
    // Complete with no tick in flight is a no-op outcome.
    let outcome = loops.complete_tick("s1", "late reply", 1.0, None).unwrap();
    assert!(!outcome.stopped);
    assert_eq!(outcome.reason, "no tick in flight");
}

#[test]
fn stale_claim_token_settle_and_abandon_refuse() {
    // A driver that loses its tick (abandoned + re-fired under a
    // new claim) must not settle the newer tick with its stale
    // token/response: claimed complete reports claim_lost and
    // writes nothing; claimed abandon returns false.
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let claim_a = new_claim_token();
    loops.fire_tick("s1", 0.0, &claim_a).unwrap().unwrap();
    // Tick A abandoned (injection failure), tick B re-fired.
    assert!(loops.abandon_tick_claimed("s1", &claim_a).unwrap());
    let claim_b = new_claim_token();
    loops.fire_tick("s1", 30.0, &claim_b).unwrap().unwrap();

    // Stale A settle: refused, B untouched and still awaiting.
    let outcome = loops
        .complete_tick_claimed("s1", &claim_a, "late A reply\nLOOP_COMPLETE", 31.0, None)
        .unwrap();
    assert!(outcome.claim_lost, "stale token must lose the claim");
    assert!(!outcome.stopped);
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert!(state.awaiting_response, "B still in flight");
    assert_eq!(state.queued_turn, claim_b);
    assert_eq!(
        state.status,
        LoopStatus::Active,
        "stale LOOP_COMPLETE ignored"
    );

    // Stale A abandon: refused, B untouched.
    assert!(!loops.abandon_tick_claimed("s1", &claim_a).unwrap());
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert!(state.awaiting_response);
    assert_eq!(state.ticks_fired, 1);

    // The owning token settles normally.
    let outcome = loops
        .complete_tick_claimed("s1", &claim_b, "B live", 40.0, None)
        .unwrap();
    assert!(!outcome.claim_lost);
    assert!(!outcome.stopped);
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert!(!state.awaiting_response);
    assert_eq!(state.next_due_at, 70.0);

    // Empty claim never owns a tick.
    loops.fire_tick("s1", 70.0, &claim_b).unwrap().unwrap();
    let outcome = loops
        .complete_tick_claimed("s1", "", "x", 71.0, None)
        .unwrap();
    assert!(outcome.claim_lost, "empty token owns nothing");
}

#[test]
fn loop_complete_marker_own_line_only() {
    assert!(response_signals_complete("work done\nLOOP_COMPLETE"));
    assert!(response_signals_complete("work done\nLOOP_COMPLETE."));
    assert!(response_signals_complete("  loop_complete  "));
    assert!(response_signals_complete("done\nLoop_Complete!"));
    assert!(!response_signals_complete(
        "said LOOP_COMPLETE mid-sentence"
    ));
    assert!(!response_signals_complete("LOOP_COMPLETED the thing"));
    assert!(!response_signals_complete(""));
    assert!(!response_signals_complete("still working"));
}

#[test]
fn complete_order_marker_then_times_then_budget() {
    let (loops, _s) = fresh_loops();
    // times=2, max_ticks default 100: second tick completes via times.
    let mut def = interval_def("ping");
    def.times = 2;
    loops.set_loop("s1", &def, 0.0).unwrap();
    loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    let o = loops.complete_tick("s1", "ok", 1.0, None).unwrap();
    assert!(!o.stopped);
    loops
        .fire_tick("s1", 31.0, &new_claim_token())
        .unwrap()
        .unwrap();
    // Marker beats times cap (order step 1 before step 3).
    let o = loops
        .complete_tick("s1", "finished\nLOOP_COMPLETE", 32.0, None)
        .unwrap();
    assert!(o.stopped);
    assert_eq!(o.stop, Some(hermes_goals::CompleteStop::LoopComplete));
    assert_eq!(o.status, Some(LoopStatus::Done));

    // times cap alone -> Done/TimesReached.
    loops.set_loop("s2", &def, 0.0).unwrap();
    loops
        .fire_tick("s2", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    loops.complete_tick("s2", "ok", 1.0, None).unwrap();
    loops
        .fire_tick("s2", 31.0, &new_claim_token())
        .unwrap()
        .unwrap();
    let o = loops.complete_tick("s2", "ok", 32.0, None).unwrap();
    assert_eq!(o.stop, Some(hermes_goals::CompleteStop::TimesReached));
    assert_eq!(o.status, Some(LoopStatus::Done));
}

#[test]
fn max_ticks_budget_pauses_not_done() {
    let store = InMemoryStateMetaStore::new();
    let settings = hermes_goals::LoopSettings {
        default_max_ticks: 1,
        ..Default::default()
    };
    let loops = LoopStore::with_settings(store, settings);
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    let o = loops.complete_tick("s1", "ok", 1.0, None).unwrap();
    assert_eq!(o.stop, Some(hermes_goals::CompleteStop::MaxTicksPaused));
    assert_eq!(o.status, Some(LoopStatus::Paused));
    // Recoverable: resume re-arms.
    let resumed = loops.resume_loop("s1", 10.0).unwrap().unwrap();
    assert_eq!(resumed.status, LoopStatus::Active);
}

#[test]
fn until_judge_done_blocked_and_error_failopen() {
    let (loops, _s) = fresh_loops();
    let mut def = interval_def("watch the deploy");
    def.until = "deploy is green".into();
    loops.set_loop("s1", &def, 0.0).unwrap();

    // Judge error -> fail-open continue (reschedule).
    loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    let o = loops
        .complete_tick(
            "s1",
            "checking",
            1.0,
            Some(&|_, _| Err("judge down".into())),
        )
        .unwrap();
    assert!(!o.stopped);

    // Blocked -> paused (never done).
    loops
        .fire_tick("s1", 31.0, &new_claim_token())
        .unwrap()
        .unwrap();
    let o = loops
        .complete_tick(
            "s1",
            "checking",
            32.0,
            Some(&|_, _| {
                Ok(ParsedJudge {
                    verdict: JudgeVerdict::Blocked,
                    reason: "no deploy exists".into(),
                    parse_failed: false,
                })
            }),
        )
        .unwrap();
    assert_eq!(o.stop, Some(hermes_goals::CompleteStop::UntilBlocked));
    assert_eq!(o.status, Some(LoopStatus::Paused));

    // Done -> done.
    loops.resume_loop("s1", 40.0).unwrap();
    loops
        .fire_tick(
            "s1",
            loops.get_loop("s1").unwrap().unwrap().next_due_at,
            &new_claim_token(),
        )
        .unwrap()
        .unwrap();
    let o = loops
        .complete_tick(
            "s1",
            "all green",
            50.0,
            Some(&|goal, resp| {
                assert_eq!(goal, "deploy is green");
                assert_eq!(resp, "all green");
                Ok(ParsedJudge {
                    verdict: JudgeVerdict::Done,
                    reason: "evidence attached".into(),
                    parse_failed: false,
                })
            }),
        )
        .unwrap();
    assert_eq!(o.stop, Some(hermes_goals::CompleteStop::UntilDone));
    assert_eq!(o.status, Some(LoopStatus::Done));
}

#[test]
fn self_paced_digest_doubles_and_resets() {
    // Clock/duration-insensitive: only the clock token differs.
    assert_eq!(
        digest_response("checked at 14:02:33, all ok"),
        digest_response("checked at 09:15:00, all ok")
    );
    assert_eq!(
        digest_response("ran for 30 seconds, still ok"),
        digest_response("ran for 5 minutes, still ok")
    );
    assert_ne!(
        digest_response("all ok"),
        digest_response("something broke")
    );

    let (loops, _s) = fresh_loops();
    let def = LoopDefinition::new("self paced check", LoopCadence::SelfPaced);
    loops.set_loop("s1", &def, 0.0).unwrap();
    loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    loops
        .complete_tick("s1", "checked 10:00:00 ok", 1.0, None)
        .unwrap();
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.current_delay, 60.0);
    // Same digest (clock differs) -> doubles.
    loops
        .fire_tick("s1", 61.0, &new_claim_token())
        .unwrap()
        .unwrap();
    loops
        .complete_tick("s1", "checked 11:30:45 ok", 62.0, None)
        .unwrap();
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.current_delay, 120.0);
    // Changed reply -> resets to floor.
    loops
        .fire_tick("s1", 182.0, &new_claim_token())
        .unwrap()
        .unwrap();
    loops
        .complete_tick("s1", "checked 12:00:00 BROKEN", 183.0, None)
        .unwrap();
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.current_delay, 60.0);
}

#[test]
fn every_n_turns_cadence() {
    let (loops, _s) = fresh_loops();
    let def = LoopDefinition::new("every third turn", LoopCadence::EveryNTurns(3));
    let state = loops.set_loop("s1", &def, 0.0).unwrap();
    assert_eq!(state.mode, LoopMode::EveryNTurns);
    assert_eq!(state.next_due_turn, 3);
    assert!(
        !loops.is_due("s1", 10_000.0).unwrap(),
        "time alone never dues"
    );
    loops.note_turn_completed("s1").unwrap();
    loops.note_turn_completed("s1").unwrap();
    assert!(!loops.is_due("s1", 0.0).unwrap());
    loops.note_turn_completed("s1").unwrap();
    assert!(loops.is_due("s1", 0.0).unwrap());
    let prompt = loops
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    assert!(prompt.contains("every 3 turns"), "{prompt}");
    loops.complete_tick("s1", "ok", 1.0, None).unwrap();
    // Next threshold is turns_observed(3) + 3 = 6.
    assert!(!loops.is_due("s1", 0.0).unwrap());
    // Invalid cadence refused at set.
    let bad = LoopDefinition::new("x", LoopCadence::EveryNTurns(0));
    assert!(loops.set_loop("s2", &bad, 0.0).is_err());
}

#[test]
fn claim_lost_when_writer_wins_mid_tick() {
    // Flaky store: first replace loses (another writer landed).
    #[derive(Clone)]
    struct FailOnceStore {
        inner: InMemoryStateMetaStore,
        fails: Arc<AtomicU32>,
    }
    impl StateMetaStore for FailOnceStore {
        fn get_meta(&self, k: &str) -> Result<Option<String>, StoreError> {
            self.inner.get_meta(k)
        }
        fn set_meta(&self, k: &str, v: &str) -> Result<(), StoreError> {
            self.inner.set_meta(k, v)
        }
        fn delete_meta(&self, k: &str) -> Result<(), StoreError> {
            self.inner.delete_meta(k)
        }
        fn replace_meta(&self, k: &str, e: Option<&str>, v: &str) -> Result<bool, StoreError> {
            if self.fails.load(Ordering::SeqCst) > 0 {
                self.fails.fetch_sub(1, Ordering::SeqCst);
                return Ok(false);
            }
            self.inner.replace_meta(k, e, v)
        }
        fn list_meta_prefix(&self, p: &str) -> Result<Vec<(String, String)>, StoreError> {
            self.inner.list_meta_prefix(p)
        }
    }
    let inner = InMemoryStateMetaStore::new();
    let plain = LoopStore::new(inner.clone());
    plain.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    plain
        .fire_tick("s1", 0.0, &new_claim_token())
        .unwrap()
        .unwrap();
    // Arm exactly one lost CAS for the complete write.
    let flaky = LoopStore::new(FailOnceStore {
        inner: inner.clone(),
        fails: Arc::new(AtomicU32::new(1)),
    });
    let outcome = flaky.complete_tick("s1", "ok", 1.0, None).unwrap();
    assert!(outcome.claim_lost);
    assert!(!outcome.stopped);
    // Row still holds the claimed (awaiting) state: nothing overwritten.
    let state = plain.get_loop("s1").unwrap().unwrap();
    assert!(state.awaiting_response);
    assert_eq!(state.status, LoopStatus::Active);
}

#[test]
fn pause_resume_clear_and_migrate() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let paused = loops.pause_loop("s1", "user").unwrap().unwrap();
    assert_eq!(paused.status, LoopStatus::Paused);
    assert!(!loops.is_due("s1", 9999.0).unwrap());
    assert!(loops.migrate_loop("s1", "child").unwrap());
    let child = loops.get_loop("child").unwrap().unwrap();
    assert_eq!(child.status, LoopStatus::Paused);
    assert_eq!(
        loops.get_loop("s1").unwrap().unwrap().status,
        LoopStatus::Cleared
    );
    // No-clobber second migration.
    loops.set_loop("s2", &interval_def("other"), 0.0).unwrap();
    assert!(!loops.migrate_loop("s2", "child").unwrap());
    assert!(loops.clear_loop("s2").unwrap());
    // Clear is idempotent-false the second time.
    assert!(loops.clear_loop("child").unwrap());
    assert!(!loops.clear_loop("child").unwrap());
    assert!(!loops.clear_loop("missing").unwrap());
    // Listing sees only active rows.
    loops.set_loop("s3", &interval_def("live"), 0.0).unwrap();
    let active = loops.list_active_loops().unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].0, "s3");
    assert!(loops.has_active_loop().unwrap());
}

#[test]
fn corrupt_loop_row_surfaces_in_listing_but_gates_scan() {
    let (loops, store) = fresh_loops();
    store.seed(&loop_key("bad").unwrap(), "{oops".to_owned());
    // list_active_loops surfaces corruption...
    assert!(matches!(
        loops.list_active_loops(),
        Err(GoalsError::Corrupt { .. })
    ));
    // ...while the idle-gate scan treats unknown rows as active
    // (Python store_has_active_loop fail-open scan).
    assert!(loops.has_active_loop().unwrap());
    // Direct get surfaces Corrupt with the key.
    match loops.get_loop("bad") {
        Err(GoalsError::Corrupt { key, .. }) => assert_eq!(key, "loop:bad"),
        other => panic!("expected Corrupt, got {other:?}"),
    }
}

// ---------------------------------------------------------------------
// run_loop driver stop matrix.
// ---------------------------------------------------------------------

/// Scripted turns; each call optionally advances the fake clock.
struct ScriptedTurns {
    replies: Mutex<VecDeque<Result<String, String>>>,
    clock: Arc<Mutex<f64>>,
    advance_by: f64,
    prompts: Mutex<Vec<String>>,
}

impl ScriptedTurns {
    fn new(replies: Vec<Result<String, String>>, clock: Arc<Mutex<f64>>, advance_by: f64) -> Self {
        Self {
            replies: Mutex::new(replies.into()),
            clock,
            advance_by,
            prompts: Mutex::new(Vec::new()),
        }
    }
}

impl TurnFn for ScriptedTurns {
    fn run_turn(&self, prompt: &str) -> Result<String, String> {
        self.prompts.lock().unwrap().push(prompt.to_owned());
        *self.clock.lock().unwrap() += self.advance_by;
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok("ok".into()))
    }
}

/// Tick-on-read fake clock: each `clock()` call returns the current
/// fake time and advances it by `step`. The runner reads the clock
/// twice per tick (fire + complete), so `step` = interval keeps
/// multi-tick schedules due; `step` 0 freezes time.
fn fake_clock(start: f64, step: f64) -> (Arc<Mutex<f64>>, impl Fn() -> f64) {
    let cell = Arc::new(Mutex::new(start));
    let reader = cell.clone();
    (cell, move || {
        let mut guard = reader.lock().unwrap();
        let now = *guard;
        *guard += step;
        now
    })
}

#[test]
fn runner_stops_on_times_cap() {
    let (loops, _s) = fresh_loops();
    let mut def = interval_def("ping");
    def.times = 3;
    loops.set_loop("s1", &def, 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(vec![], cell, 0.0);
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        None,
        None,
        &clock,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report.ticks_driven, 3);
    assert_eq!(report.stop, StopReason::TimesReached);
    assert_eq!(turns.prompts.lock().unwrap().len(), 3);
    assert_eq!(
        loops.get_loop("s1").unwrap().unwrap().status,
        LoopStatus::Done
    );
}

#[test]
fn runner_stops_on_loop_complete_marker() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(
        vec![Ok("working".into()), Ok("all done\nLOOP_COMPLETE".into())],
        cell,
        0.0,
    );
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        None,
        None,
        &clock,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report.ticks_driven, 2);
    assert_eq!(report.stop, StopReason::LoopComplete);
}

#[test]
fn runner_stops_on_max_ticks_pause() {
    let store = InMemoryStateMetaStore::new();
    let loops = LoopStore::with_settings(
        store,
        hermes_goals::LoopSettings {
            default_max_ticks: 2,
            ..Default::default()
        },
    );
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(vec![], cell, 0.0);
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        None,
        None,
        &clock,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report.ticks_driven, 2);
    assert_eq!(report.stop, StopReason::MaxTicksPaused);
    assert_eq!(
        loops.get_loop("s1").unwrap().unwrap().status,
        LoopStatus::Paused
    );
}

#[test]
fn runner_stops_when_goal_done() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(vec![], cell, 0.0);
    // Goal already done: zero ticks driven, loop row untouched.
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        None,
        Some(&|| Some(GoalStatus::Done)),
        &clock,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report.ticks_driven, 0);
    assert_eq!(report.stop, StopReason::GoalDone);
    assert_eq!(
        loops.get_loop("s1").unwrap().unwrap().status,
        LoopStatus::Active
    );
}

#[test]
fn runner_judge_fail_budget_pauses_loop() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(vec![], cell, 0.0);
    let cfg = RunConfig {
        judge_fail_budget: 3,
        ..Default::default()
    };
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        Some(&|_, _| Err("judge unreachable".to_owned())),
        None,
        &clock,
        &cfg,
    )
    .unwrap();
    assert_eq!(report.ticks_driven, 3);
    assert_eq!(report.stop, StopReason::JudgeFailBudget);
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.status, LoopStatus::Paused);
    assert!(
        state
            .paused_reason
            .unwrap()
            .contains("judge failure budget")
    );
}

#[test]
fn runner_turn_error_abandons_tick() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(vec![Err("model exploded".into())], cell, 0.0);
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        None,
        None,
        &clock,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report.ticks_driven, 0);
    assert_eq!(report.stop, StopReason::TurnError("model exploded".into()));
    let state = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(state.ticks_fired, 0, "abandon rolls the tick back");
    assert!(!state.awaiting_response);
}

#[test]
fn runner_driver_bound_and_not_due() {
    let (loops, _s) = fresh_loops();
    loops.set_loop("s1", &interval_def("ping"), 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(vec![], cell, 0.0);
    let cfg = RunConfig {
        max_driven_ticks: 2,
        judge_fail_budget: 0,
        stop_when_goal_done: false,
    };
    let report = run_loop(&loops, "s1", &turns, None, None, &clock, &cfg).unwrap();
    assert_eq!(report.ticks_driven, 2);
    assert_eq!(report.stop, StopReason::MaxDrivenTicks);

    // Frozen clock + later start: never due.
    let (loops2, _s2) = fresh_loops();
    let mut later_def = interval_def("ping");
    later_def.later = true;
    loops2.set_loop("s1", &later_def, 0.0).unwrap();
    let (cell2, clock2) = fake_clock(0.0, 30.0);
    let turns2 = ScriptedTurns::new(vec![], cell2, 0.0);
    let report2 = run_loop(
        &loops2,
        "s1",
        &turns2,
        None,
        None,
        &clock2,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report2.ticks_driven, 0);
    assert_eq!(report2.stop, StopReason::NotDue);
}

#[test]
fn runner_until_judge_stop_and_every_n_turns_bootstrap() {
    // Until-judge done on the second reply.
    let (loops, _s) = fresh_loops();
    let mut def = interval_def("watch it");
    def.until = "it is healthy".into();
    loops.set_loop("s1", &def, 0.0).unwrap();
    let (cell, clock) = fake_clock(0.0, 30.0);
    let turns = ScriptedTurns::new(
        vec![Ok("still starting".into()), Ok("healthy now".into())],
        cell,
        0.0,
    );
    let calls = Arc::new(AtomicU32::new(0));
    let calls2 = calls.clone();
    let judge = move |_: &str, resp: &str| {
        let n = calls2.fetch_add(1, Ordering::SeqCst);
        Ok(ParsedJudge {
            verdict: if resp.contains("healthy") {
                JudgeVerdict::Done
            } else {
                JudgeVerdict::Continue
            },
            reason: format!("call {n}: {resp}"),
            parse_failed: false,
        })
    };
    let report = run_loop(
        &loops,
        "s1",
        &turns,
        Some(&judge),
        None,
        &clock,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report.stop, StopReason::UntilDone);
    assert_eq!(report.ticks_driven, 2);

    // Every-n-turns: host notes 2 turns, runner fires once, then
    // waits for the next threshold (NotDue).
    let (loops2, _s2) = fresh_loops();
    let def2 = LoopDefinition::new("turn gated", LoopCadence::EveryNTurns(2));
    loops2.set_loop("s1", &def2, 0.0).unwrap();
    loops2.note_turn_completed("s1").unwrap();
    loops2.note_turn_completed("s1").unwrap();
    let (cell2, clock2) = fake_clock(0.0, 30.0);
    let turns2 = ScriptedTurns::new(vec![], cell2, 0.0);
    let report2 = run_loop(
        &loops2,
        "s1",
        &turns2,
        None,
        None,
        &clock2,
        &RunConfig::default(),
    )
    .unwrap();
    assert_eq!(report2.ticks_driven, 1);
    assert_eq!(report2.stop, StopReason::NotDue);
}

#[test]
fn claimed_pause_and_cadence_note_refuse_stale_claim() {
    let (loops, _store) = fresh_loops();
    loops
        .set_loop("s1", &interval_def("check the build"), 100.0)
        .unwrap();
    let claim_a = new_claim_token();
    loops.fire_tick("s1", 100.0, &claim_a).unwrap().unwrap();
    // Settle A, then fire a fresh tick under claim B (rescheduled
    // to 130 + 30s interval = 160).
    let outcome = loops
        .complete_tick_claimed("s1", &claim_a, "still building", 130.0, None)
        .unwrap();
    assert!(!outcome.stopped && !outcome.claim_lost, "{outcome:?}");
    let claim_b = new_claim_token();
    loops.fire_tick("s1", 160.0, &claim_b).unwrap().unwrap();

    // Stale claim A: cadence note refused, claim-fenced pause
    // refused with Ok(None), and the row is byte-for-byte the
    // state claim B left (still active, awaiting B).
    assert!(!loops.note_turn_completed_claimed("s1", &claim_a).unwrap());
    let before = loops.get_loop("s1").unwrap().unwrap();
    assert!(
        loops
            .pause_loop_claimed("s1", &claim_a, "stale driver")
            .unwrap()
            .is_none(),
        "stale claim pauses nothing"
    );
    let after = loops.get_loop("s1").unwrap().unwrap();
    assert_eq!(before, after, "stale-claim pause must not write");
    assert_eq!(after.status, LoopStatus::Active);
    assert_eq!(after.queued_turn, claim_b);
    assert!(after.awaiting_response);
    assert_eq!(after.turns_observed, 0, "stale turn never counted");

    // Current claim B: cadence counted, pause lands.
    assert!(loops.note_turn_completed_claimed("s1", &claim_b).unwrap());
    let paused = loops
        .pause_loop_claimed("s1", &claim_b, "budget")
        .unwrap()
        .expect("current claim pauses");
    assert_eq!(paused.status, LoopStatus::Paused);
    assert_eq!(paused.paused_reason.as_deref(), Some("budget"));
    assert_eq!(paused.turns_observed, 1);
    assert!(!paused.awaiting_response);
    assert!(paused.queued_turn.is_empty());
}
