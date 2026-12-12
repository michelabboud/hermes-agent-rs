//! Integration tests: canonical goal schema (legacy migration
//! vectors), CAS conflicts with interleaved writers, judge counters,
//! wait barrier, and corruption surfacing.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use hermes_goals::{
    GoalState, GoalStatus, GoalStore, GoalsError, InMemoryStateMetaStore, JudgeOutcome,
    StateMetaStore, StoreError, goal_key, validate_meta_key,
};
use serde_json::{Value, json};

fn store_with_goal(raw: &str) -> (GoalStore<InMemoryStateMetaStore>, InMemoryStateMetaStore) {
    let store = InMemoryStateMetaStore::new();
    store.seed(&goal_key("s1").unwrap(), raw.to_owned());
    (GoalStore::new(store.clone()), store)
}

// ---------------------------------------------------------------------
// Legacy migration vectors (derived from upstream Python tests:
// tests/hermes_cli/test_goals.py TestGoalStateSubgoalsBackcompat,
// test_old_row_without_contract_loads_clean, and goals.py from_json
// falsy-coercion rules).
// ---------------------------------------------------------------------

#[test]
fn legacy_pre_subgoals_row_loads() {
    // Verbatim vector from test_goals.py: serialized BEFORE the
    // subgoals field existed.
    let legacy = json!({
        "goal": "do a thing",
        "status": "active",
        "turns_used": 2,
        "max_turns": 20,
        "created_at": 1.0,
        "last_turn_at": 2.0,
        "consecutive_parse_failures": 0,
    })
    .to_string();
    let state = GoalState::from_json(&legacy).unwrap();
    assert_eq!(state.goal, "do a thing");
    assert_eq!(state.turns_used, 2);
    assert!(state.subgoals.is_empty());
    assert!(state.contract.is_empty());
    assert!(state.gates.is_empty());
    assert_eq!(state.status, GoalStatus::Active);
}

#[test]
fn legacy_pre_contract_row_loads_and_writes_canonical() {
    let legacy = r#"{"goal": "old goal", "status": "active", "turns_used": 2}"#;
    let state = GoalState::from_json(legacy).unwrap();
    assert_eq!(state.goal, "old goal");
    assert_eq!(state.turns_used, 2);
    assert!(state.contract.is_empty());
    assert!(!state.has_contract());
    assert_eq!(state.max_turns, 20);
    // Canonical write-back carries the full current schema.
    let written: Value = serde_json::from_str(&state.to_json().unwrap()).unwrap();
    for field in [
        "goal",
        "status",
        "turns_used",
        "max_turns",
        "created_at",
        "last_turn_at",
        "last_verdict",
        "last_reason",
        "paused_reason",
        "consecutive_parse_failures",
        "consecutive_transport_failures",
        "subgoals",
        "waiting_on_pid",
        "waiting_on_session",
        "waiting_until",
        "waiting_on_delegations",
        "waiting_reason",
        "waiting_since",
        "contract",
        "gates",
    ] {
        assert!(
            written.get(field).is_some(),
            "missing canonical field {field}"
        );
    }
    assert_eq!(written["status"], json!("active"));
}

#[test]
fn legacy_falsy_coercions_match_python() {
    // max_turns 0 -> default 20 (Python `or`); waiting_on_pid 0 -> None.
    let state = GoalState::from_json(r#"{"goal":"g","max_turns":0,"waiting_on_pid":0}"#).unwrap();
    assert_eq!(state.max_turns, 20);
    assert_eq!(state.waiting_on_pid, None);
    // Subgoals stripped, blanks dropped.
    let state = GoalState::from_json(r#"{"goal":"g","subgoals":[" a ","","b","  "]}"#).unwrap();
    assert_eq!(state.subgoals, vec!["a", "b"]);
    // Gates with blank command dropped; gate defaults applied.
    let state =
        GoalState::from_json(r#"{"goal":"g","gates":[{"command":"  "},{"command":"make test"}]}"#)
            .unwrap();
    assert_eq!(state.gates.len(), 1);
    assert_eq!(state.gates[0].timeout_seconds, 300);
    assert_eq!(state.gates[0].max_retries, 3);
    // Contract values stripped; non-object contract -> empty.
    let state = GoalState::from_json(r#"{"goal":"g","contract":5}"#).unwrap();
    assert!(state.contract.is_empty());
}

#[test]
fn full_python_row_round_trips() {
    // Shape produced by Python GoalState(...).to_json() (same golden
    // as the session-rules codec tests).
    let raw = r#"{"goal": "ship it", "status": "active", "turns_used": 3, "max_turns": 20, "created_at": 1700000000.5, "last_turn_at": 0.0, "last_verdict": null, "last_reason": null, "paused_reason": null, "consecutive_parse_failures": 0, "consecutive_transport_failures": 0, "subgoals": [" a ", "", "b"], "waiting_on_pid": 42, "waiting_on_session": null, "waiting_until": 0.0, "waiting_on_delegations": 0, "waiting_reason": null, "waiting_since": 0.0, "contract": {"outcome": "done", "verification": "", "constraints": "", "boundaries": "", "stop_when": ""}, "gates": [{"command": "make test", "timeout_seconds": 300, "max_retries": 3, "attempts": 1, "last_exit_code": 0, "last_output_tail": "", "frozen": {"tests/test_x.py": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]}"#;
    let state = GoalState::from_json(raw).unwrap();
    assert_eq!(state.subgoals, vec!["a", "b"]);
    assert_eq!(state.waiting_on_pid, Some(42));
    assert_eq!(state.contract.outcome, "done");
    assert_eq!(state.gates[0].frozen["tests/test_x.py"], "a".repeat(64));
    let again = GoalState::from_json(&state.to_json().unwrap()).unwrap();
    assert_eq!(again, state);
    // Store-side codec conversion agrees on shared fields.
    let rules = state.to_rules();
    assert_eq!(rules.goal, "ship it");
    assert_eq!(rules.status, "active");
    assert_eq!(rules.gates.len(), 1);
}

#[test]
fn unknown_fields_preserved_known_fields_win() {
    let raw = r#"{"goal":"g","status":"active","future_field":{"nested":[1,2]},"status_overwrite_guard":true}"#;
    let state = GoalState::from_json(raw).unwrap();
    assert_eq!(state.extra["future_field"], json!({"nested": [1, 2]}));
    let written: Value = serde_json::from_str(&state.to_json().unwrap()).unwrap();
    assert_eq!(written["future_field"], json!({"nested": [1, 2]}));
    assert_eq!(written["status"], json!("active"));
    // A hand-built extra colliding with a known field loses on write.
    let mut state = GoalState::new("g", 20, 0.0);
    state.extra.insert("goal".into(), json!("evil"));
    state.extra.insert("newer".into(), json!(7));
    let written: Value = serde_json::from_str(&state.to_json().unwrap()).unwrap();
    assert_eq!(written["goal"], json!("g"));
    assert_eq!(written["newer"], json!(7));
}

#[test]
fn unknown_status_is_corrupt_never_reset() {
    let err = GoalState::from_json(r#"{"goal":"g","status":"archived"}"#).unwrap_err();
    assert!(matches!(err, GoalsError::Corrupt { .. }), "{err:?}");
    // Canonical `failed` is accepted.
    let state = GoalState::from_json(r#"{"goal":"g","status":"failed"}"#).unwrap();
    assert_eq!(state.status, GoalStatus::Failed);
}

#[test]
fn malformed_inputs_error_without_panic() {
    let bad = [
        "",
        " ",
        "{",
        "[]",
        "5",
        "\"x\"",
        "null",
        "{\"goal\":}",
        "{\"goal\":\"g\",\"created_at\":1e999}",
        "{\"goal\":\"g\",\"turns_used\":\"abc\"}",
        "{\"goal\":\"g\",\"subgoals\":[}",
        "[[[[[[[[[[",
    ];
    for raw in bad {
        let result = GoalState::from_json(raw);
        assert!(result.is_err(), "expected Err for {raw:?}, got {result:?}");
    }
    // Python-falsy shapes decode, not error: an empty-object pid is
    // falsy -> None (goals.py `int(...) if data.get(k) else None`).
    let state = GoalState::from_json(r#"{"goal":"g","waiting_on_pid":{}}"#).unwrap();
    assert_eq!(state.waiting_on_pid, None);
    // Empty object is a valid (all-default) legacy row, as in Python.
    let state = GoalState::from_json("{}").unwrap();
    assert_eq!(state.goal, "");
    assert_eq!(state.status, GoalStatus::Active);
}

#[test]
fn corrupt_row_surfaces_with_key_and_is_not_reset() {
    let (goals, store) = store_with_goal("{not json");
    let err = goals.get_goal("s1").unwrap_err();
    match err {
        GoalsError::Corrupt { key, .. } => assert_eq!(key, "goal:s1"),
        other => panic!("expected Corrupt, got {other:?}"),
    }
    // The corrupt bytes are still there — never silently reset.
    assert_eq!(
        store.get_meta("goal:s1").unwrap().as_deref(),
        Some("{not json")
    );
}

#[test]
fn foreign_db_keys_refused_everywhere() {
    for key in ["state.db", "credentials.db", "cron.db", "metrics.db"] {
        assert!(matches!(
            validate_meta_key(key),
            Err(GoalsError::ForeignDbKey(_))
        ));
    }
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    assert!(matches!(
        goals.create_goal("state.db", "x", 20, 0.0),
        Err(GoalsError::ForeignDbKey(_))
    ));
    assert!(matches!(
        goals.get_goal(""),
        Err(GoalsError::InvalidSession(_))
    ));
}

// ---------------------------------------------------------------------
// CAS with interleaved writers.
// ---------------------------------------------------------------------

/// Store wrapper whose `replace_meta` loses the race `fails` times
/// (returns false without writing), simulating another writer landing
/// first. Clones share the countdown.
#[derive(Clone)]
struct FlakyCasStore {
    inner: InMemoryStateMetaStore,
    fails_left: Arc<AtomicU32>,
}

impl FlakyCasStore {
    fn new(inner: InMemoryStateMetaStore, fails: u32) -> Self {
        Self {
            inner,
            fails_left: Arc::new(AtomicU32::new(fails)),
        }
    }
}

impl StateMetaStore for FlakyCasStore {
    fn get_meta(&self, key: &str) -> Result<Option<String>, StoreError> {
        self.inner.get_meta(key)
    }
    fn set_meta(&self, key: &str, value: &str) -> Result<(), StoreError> {
        self.inner.set_meta(key, value)
    }
    fn delete_meta(&self, key: &str) -> Result<(), StoreError> {
        self.inner.delete_meta(key)
    }
    fn replace_meta(
        &self,
        key: &str,
        expected: Option<&str>,
        value: &str,
    ) -> Result<bool, StoreError> {
        if self.fails_left.load(Ordering::SeqCst) > 0 {
            self.fails_left.fetch_sub(1, Ordering::SeqCst);
            return Ok(false);
        }
        self.inner.replace_meta(key, expected, value)
    }
    fn list_meta_prefix(&self, prefix: &str) -> Result<Vec<(String, String)>, StoreError> {
        self.inner.list_meta_prefix(prefix)
    }
}

#[test]
fn cas_conflict_is_typed_error_for_single_attempt_update() {
    let inner = InMemoryStateMetaStore::new();
    GoalStore::new(inner.clone())
        .create_goal("s1", "ship it", 20, 100.0)
        .unwrap();
    let flaky = GoalStore::new(FlakyCasStore::new(inner.clone(), 1));
    let err = flaky.pause_goal("s1", "user", 101.0).unwrap_err();
    assert!(
        matches!(err, GoalsError::Conflict { ref key } if key == "goal:s1"),
        "{err:?}"
    );
    // Row untouched by the losing write.
    let state = GoalStore::new(inner).get_goal("s1").unwrap().unwrap();
    assert_eq!(state.status, GoalStatus::Active);
}

#[test]
fn interleaved_writers_both_handles_see_one_row() {
    // Two GoalStore handles over one shared backing map (cloned
    // InMemory shares state): writer B moves the row between A's
    // read and write; A's single-attempt CAS surfaces Conflict
    // instead of resurrecting stale state.
    let store = InMemoryStateMetaStore::new();
    let writer_a = GoalStore::new(store.clone());
    let writer_b = GoalStore::new(store.clone());
    writer_a.create_goal("s1", "ship it", 20, 100.0).unwrap();
    let (_seen_by_a, raw_token) = writer_a.get_goal_raw("s1").unwrap().unwrap();
    writer_b.pause_goal("s1", "paused by B", 101.0).unwrap();
    // A's stale token no longer matches: replaying A's write loses.
    let current = store.get_meta("goal:s1").unwrap().unwrap();
    assert_ne!(current, raw_token);
    let landed = store
        .replace_meta("goal:s1", Some(&raw_token), "{}")
        .unwrap();
    assert!(!landed);
    // B's state is intact.
    let state = writer_a.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.status, GoalStatus::Paused);
    assert_eq!(state.paused_reason.as_deref(), Some("paused by B"));
}

#[test]
fn counter_increment_retries_transient_conflicts() {
    let inner = InMemoryStateMetaStore::new();
    GoalStore::new(inner.clone())
        .create_goal("s1", "ship it", 20, 100.0)
        .unwrap();
    // Lose the first two CAS races; the bounded retry (default 8)
    // must still land exactly one increment.
    let flaky = GoalStore::new(FlakyCasStore::new(inner.clone(), 2));
    let record = flaky
        .record_judge_outcome("s1", JudgeOutcome::Parsed { parse_failed: true }, 101.0)
        .unwrap();
    assert_eq!(record.state.consecutive_parse_failures, 1);
    let stored = GoalStore::new(inner).get_goal("s1").unwrap().unwrap();
    assert_eq!(stored.consecutive_parse_failures, 1);
}

#[test]
fn counter_retry_exhaustion_is_typed() {
    let inner = InMemoryStateMetaStore::new();
    GoalStore::new(inner.clone())
        .create_goal("s1", "ship it", 20, 100.0)
        .unwrap();
    let flaky = GoalStore::new(FlakyCasStore::new(inner.clone(), 100));
    let err = flaky
        .record_judge_outcome_bounded("s1", JudgeOutcome::Parsed { parse_failed: true }, 101.0, 3)
        .unwrap_err();
    assert!(
        matches!(err, GoalsError::RetryExhausted { ref key, attempts: 3 } if key == "goal:s1"),
        "{err:?}"
    );
}

#[test]
fn counter_overflow_surfaces_and_preserves_row() {
    let mut state = GoalState::new("g", 20, 0.0);
    state.consecutive_parse_failures = i64::MAX;
    let raw = state.to_json().unwrap();
    let (goals, store) = store_with_goal(&raw);
    let err = goals
        .record_judge_outcome("s1", JudgeOutcome::Parsed { parse_failed: true }, 1.0)
        .unwrap_err();
    assert!(matches!(err, GoalsError::CounterOverflow { .. }), "{err:?}");
    assert_eq!(
        store.get_meta("goal:s1").unwrap().as_deref(),
        Some(raw.as_str())
    );
    // Turn bump overflow is likewise checked.
    let mut state = GoalState::new("g", 20, 0.0);
    state.turns_used = i64::MAX;
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.set_goal("s2", &state).unwrap();
    let err = goals.bump_turn("s2", 1.0).unwrap_err();
    assert!(matches!(
        err,
        GoalsError::CounterOverflow {
            counter: "turns_used"
        }
    ));
}

// ---------------------------------------------------------------------
// Judge counter caps + transitions.
// ---------------------------------------------------------------------

#[test]
fn parse_cap_pauses_at_three_transport_at_five() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.create_goal("s1", "g", 20, 0.0).unwrap();
    for _ in 0..2 {
        let r = goals
            .record_judge_outcome("s1", JudgeOutcome::Parsed { parse_failed: true }, 1.0)
            .unwrap();
        assert_eq!(r.paused_by_cap, None);
    }
    let r = goals
        .record_judge_outcome("s1", JudgeOutcome::Parsed { parse_failed: true }, 1.0)
        .unwrap();
    assert_eq!(r.paused_by_cap, Some(hermes_goals::CapHit::ParseFailures));
    assert_eq!(r.state.status, GoalStatus::Paused);
    assert!(r.state.paused_reason.unwrap().contains("unparseable"));

    goals.resume_goal("s1", true, 2.0).unwrap();
    for _ in 0..4 {
        let r = goals
            .record_judge_outcome("s1", JudgeOutcome::TransportFailed, 3.0)
            .unwrap();
        assert_eq!(r.paused_by_cap, None);
    }
    let r = goals
        .record_judge_outcome("s1", JudgeOutcome::TransportFailed, 3.0)
        .unwrap();
    assert_eq!(
        r.paused_by_cap,
        Some(hermes_goals::CapHit::TransportFailures)
    );
    assert_eq!(r.state.status, GoalStatus::Paused);
}

#[test]
fn counters_cross_reset_like_python() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.create_goal("s1", "g", 20, 0.0).unwrap();
    goals
        .record_judge_outcome("s1", JudgeOutcome::Parsed { parse_failed: true }, 1.0)
        .unwrap();
    goals
        .record_judge_outcome("s1", JudgeOutcome::TransportFailed, 1.0)
        .unwrap();
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.consecutive_parse_failures, 0);
    assert_eq!(state.consecutive_transport_failures, 1);
    goals
        .record_judge_outcome(
            "s1",
            JudgeOutcome::Parsed {
                parse_failed: false,
            },
            1.0,
        )
        .unwrap();
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.consecutive_transport_failures, 0);
}

#[test]
fn status_transition_matrix_via_store() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.create_goal("s1", "g", 20, 0.0).unwrap();
    // Active -> Paused -> Active (resume resets budget by default).
    goals.bump_turn("s1", 1.0).unwrap();
    goals.bump_turn("s1", 2.0).unwrap();
    let paused = goals.pause_goal("s1", "user", 3.0).unwrap();
    assert_eq!(paused.status, GoalStatus::Paused);
    assert_eq!(paused.turns_used, 2);
    let resumed = goals.resume_goal("s1", true, 4.0).unwrap();
    assert_eq!(resumed.status, GoalStatus::Active);
    assert_eq!(resumed.turns_used, 0);
    assert_eq!(resumed.paused_reason, None);
    // Active -> Failed (terminal).
    let failed = goals.mark_failed("s1", "judge unreachable").unwrap();
    assert_eq!(failed.status, GoalStatus::Failed);
    // Failed cannot resume or complete; only clear.
    assert!(matches!(
        goals.resume_goal("s1", true, 5.0),
        Err(GoalsError::InvalidTransition { .. })
    ));
    assert!(matches!(
        goals.mark_done("s1", "x"),
        Err(GoalsError::InvalidTransition { .. })
    ));
    let cleared = goals.clear_goal("s1").unwrap();
    assert_eq!(cleared.status, GoalStatus::Cleared);
    // Cleared is terminal for transitions.
    assert!(matches!(
        goals.pause_goal("s1", "x", 6.0),
        Err(GoalsError::InvalidTransition { .. })
    ));
    // Paused -> Done is allowed; Done -> resume is not.
    goals.create_goal("s2", "g2", 20, 0.0).unwrap();
    goals.pause_goal("s2", "hold", 1.0).unwrap();
    let done = goals.mark_done("s2", "shipped").unwrap();
    assert_eq!(done.status, GoalStatus::Done);
    assert_eq!(done.last_verdict.as_deref(), Some("done"));
    assert!(matches!(
        goals.resume_goal("s2", true, 2.0),
        Err(GoalsError::InvalidTransition { .. })
    ));
}

#[test]
fn subgoal_and_gate_crud() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.create_goal("s1", "g", 20, 0.0).unwrap();
    goals.add_subgoal("s1", "  criterion one  ").unwrap();
    goals.add_subgoal("s1", "criterion two").unwrap();
    let state = goals.remove_subgoal("s1", 1).unwrap();
    assert_eq!(state.subgoals, vec!["criterion two"]);
    assert!(matches!(
        goals.remove_subgoal("s1", 5),
        Err(GoalsError::IndexOutOfRange(_))
    ));
    assert!(matches!(
        goals.remove_subgoal("s1", 0),
        Err(GoalsError::IndexOutOfRange(_))
    ));
    assert!(matches!(
        goals.add_subgoal("s1", "   "),
        Err(GoalsError::InvalidInput(_))
    ));
    assert_eq!(goals.clear_subgoals("s1").unwrap(), 1);

    goals
        .add_gate("s1", hermes_goals::GoalGate::new("make test"))
        .unwrap();
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.gates.len(), 1);
    assert_eq!(state.gates[0].timeout_seconds, 300);
    goals.remove_gate("s1", 1).unwrap();
    assert!(goals.get_goal("s1").unwrap().unwrap().gates.is_empty());
    // Invalid gate refused before any write.
    assert!(
        goals
            .add_gate("s1", hermes_goals::GoalGate::new("  "))
            .is_err()
    );
    // Terminal goal rejects subgoal mutation.
    goals.mark_done("s1", "ok").unwrap();
    assert!(matches!(
        goals.add_subgoal("s1", "late"),
        Err(GoalsError::InvalidInput(ref m)) if m.contains("no active goal")
    ));
}

#[test]
fn create_goal_validation() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    assert!(matches!(
        goals.create_goal("s1", "   ", 20, 0.0),
        Err(GoalsError::InvalidInput(_))
    ));
    // max_turns 0 -> default 20 (Python falsy rule).
    let state = goals.create_goal("s1", "g", 0, 5.0).unwrap();
    assert_eq!(state.max_turns, 20);
    assert_eq!(state.created_at, 5.0);
    assert_eq!(state.turns_used, 0);
    // Missing-goal update is GoalNotFound, not a silent create.
    assert!(matches!(
        goals.pause_goal("missing", "x", 0.0),
        Err(GoalsError::GoalNotFound { .. })
    ));
}

// ---------------------------------------------------------------------
// Wait barrier (injected probes; Python is_waiting semantics).
// ---------------------------------------------------------------------

struct FnProbe<F: Fn(&str) -> bool>(F);

impl<F: Fn(&str) -> bool + Send + Sync> hermes_goals::SessionProbe for FnProbe<F> {
    fn session_waiting(&self, session_id: &str) -> bool {
        (self.0)(session_id)
    }
    fn note_parked(&self, _session_id: &str, _message_count: u64) {}
}

#[test]
fn wait_barrier_pid_session_time_and_expiry() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.create_goal("s1", "g", 20, 0.0).unwrap();

    // PID barrier: alive parks, dead lifts (lazy clear persisted).
    goals
        .wait_on_pid("s1", 4242, "build", 100.0, |_| true)
        .unwrap();
    assert!(
        goals
            .is_waiting(
                "s1",
                110.0,
                |_| true,
                &hermes_goals::NeverWaitingProbe,
                || 0
            )
            .unwrap()
    );
    // After 1800s a pid barrier expires even if the pid is "alive".
    assert!(
        !goals
            .is_waiting(
                "s1",
                100.0 + 1801.0,
                |_| true,
                &hermes_goals::NeverWaitingProbe,
                || 0
            )
            .unwrap()
    );
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert!(!state.has_wait_barrier(), "lazy clear must persist");

    // Dead pid refused at park time.
    assert!(goals.wait_on_pid("s1", 9999, "", 200.0, |_| false).is_err());
    assert!(goals.wait_on_pid("s1", 0, "", 200.0, |_| true).is_err());

    // Session barrier follows the trigger probe.
    goals
        .wait_on_session("s1", "proc-1", "watch", 300.0)
        .unwrap();
    assert!(
        goals
            .is_waiting("s1", 310.0, |_| false, &FnProbe(|s| s == "proc-1"), || 0)
            .unwrap()
    );
    assert!(
        !goals
            .is_waiting(
                "s1",
                320.0,
                |_| false,
                &hermes_goals::NeverWaitingProbe,
                || 0
            )
            .unwrap()
    );

    // Timed barrier with delegations: lifts when the count drops,
    // and is exempt from the 1800s pid/session expiry.
    goals
        .wait_for_seconds("s1", 3600, "delegations", 1000.0, 2)
        .unwrap();
    assert!(
        goals
            .is_waiting(
                "s1",
                2000.0,
                |_| false,
                &hermes_goals::NeverWaitingProbe,
                || 2
            )
            .unwrap()
    );
    // 1900s elapsed (>1800) but timed barrier still holds.
    assert!(
        goals
            .is_waiting(
                "s1",
                2900.0,
                |_| false,
                &hermes_goals::NeverWaitingProbe,
                || 2
            )
            .unwrap()
    );
    // Delegation returned: lifts early.
    assert!(
        !goals
            .is_waiting(
                "s1",
                3000.0,
                |_| false,
                &hermes_goals::NeverWaitingProbe,
                || 1
            )
            .unwrap()
    );
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert!(!state.has_wait_barrier());

    // stop_waiting reports whether a barrier existed.
    goals.wait_for_seconds("s1", 60, "", 5000.0, 0).unwrap();
    assert!(goals.stop_waiting("s1").unwrap());
    assert!(!goals.stop_waiting("s1").unwrap());
    // Pause clears the barrier (Python parity).
    goals.wait_for_seconds("s1", 60, "", 6000.0, 0).unwrap();
    let paused = goals.pause_goal("s1", "user", 6001.0).unwrap();
    assert!(!paused.has_wait_barrier());
}

#[test]
fn fenced_wait_parks_refuse_replaced_goal_and_leave_row_untouched() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    let first = goals.create_goal("s1", "first goal", 20, 100.0).unwrap();
    let stale = first.generation();
    // Mid-turn replacement: the generation moves before any
    // fenced park runs. Every fenced setter must refuse with a
    // typed Conflict and write nothing (park fields untouched);
    // a stale generation also outranks pid validation.
    let replacement = goals.create_goal("s1", "second goal", 20, 200.0).unwrap();
    assert_ne!(stale, replacement.generation());
    assert!(matches!(
        goals.wait_on_session_fenced("s1", "proc-1", "watch", 300.0, &stale),
        Err(GoalsError::Conflict { .. })
    ));
    assert!(matches!(
        goals.wait_on_pid_fenced("s1", 4242, "build", 300.0, |_| true, &stale),
        Err(GoalsError::Conflict { .. })
    ));
    assert!(
        matches!(
            goals.wait_on_pid_fenced("s1", 4242, "build", 300.0, |_| false, &stale),
            Err(GoalsError::Conflict { .. })
        ),
        "stale generation refuses before the dead-pid check"
    );
    assert!(matches!(
        goals.wait_for_seconds_fenced("s1", 60, "wait", 300.0, 0, &stale),
        Err(GoalsError::Conflict { .. })
    ));
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state, replacement, "row unchanged by refused parks");
    assert!(!state.has_wait_barrier(), "park fields untouched");
    assert_eq!(state.waiting_since, 0.0);
    assert_eq!(state.waiting_until, 0.0);

    // The current generation parks normally through each setter.
    let current = replacement.generation();
    goals
        .wait_on_session_fenced("s1", "proc-1", "watch", 300.0, &current)
        .unwrap();
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.waiting_on_session.as_deref(), Some("proc-1"));
    assert!(goals.stop_waiting("s1").unwrap());
    goals
        .wait_on_pid_fenced("s1", 4242, "build", 400.0, |_| true, &current)
        .unwrap();
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.waiting_on_pid, Some(4242));
    assert!(goals.stop_waiting("s1").unwrap());
    goals
        .wait_for_seconds_fenced("s1", 60, "wait", 500.0, 0, &current)
        .unwrap();
    let state = goals.get_goal("s1").unwrap().unwrap();
    assert_eq!(state.waiting_until, 560.0);
}

#[test]
fn migrate_goal_parent_to_child() {
    let goals = GoalStore::new(InMemoryStateMetaStore::new());
    goals.create_goal("parent", "ship it", 20, 0.0).unwrap();
    goals.add_subgoal("parent", "tests").unwrap();
    assert!(goals.migrate_goal("parent", "child").unwrap());
    let child = goals.get_goal("child").unwrap().unwrap();
    assert_eq!(child.goal, "ship it");
    assert_eq!(child.subgoals, vec!["tests"]);
    let parent = goals.get_goal("parent").unwrap().unwrap();
    assert_eq!(parent.status, GoalStatus::Cleared);
    // No-clobber: second migration into an occupied child is false.
    goals.create_goal("parent2", "other", 20, 0.0).unwrap();
    assert!(!goals.migrate_goal("parent2", "child").unwrap());
    assert_eq!(
        goals.get_goal("parent2").unwrap().unwrap().status,
        GoalStatus::Active
    );
    // Cleared parent does not migrate.
    assert!(!goals.migrate_goal("parent", "child2").unwrap());
    // Same-session is a no-op false.
    assert!(!goals.migrate_goal("child", "child").unwrap());
}
