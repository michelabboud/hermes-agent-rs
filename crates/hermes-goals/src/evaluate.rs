//! Post-turn goal evaluation shared by every driver (TUI hook,
//! daemon watcher): upstream `evaluate_after_turn` order.
//!
//! The caller guarantees a real, non-suppressed, non-empty
//! completed turn already ran — this module never invents one.
//! Order: parked goals quiesce; the turn is bumped FIRST, then
//! quality gates run (results persisted on every path; a failing
//! gate short-circuits the judge — Continue enqueues the
//! gate-failed prompt within budget, Pause stops fail-closed),
//! then the judge runs, counters record (caps auto-pause), and
//! the verdict maps to done/blocked/wait/continue. A transport
//! failure records its counter but never enqueues (fail closed;
//! the driver retries on a later turn). Store errors stop with
//! a line and no state change beyond what already landed.
//!
//! Drivers render `lines` their own way (transcript rows in the
//! TUI, stderr in the daemon) and feed `enqueue` back as the
//! next turn's prompt when present.

use std::path::Path;

use hermes_session_rules::automation::GoalGate;

use crate::error::GoalsError;
use crate::gates::{GateDecision, GateRunner, check_gates};
use crate::goal_state::{GoalGeneration, GoalState};
use crate::goal_store::GoalStore;
use crate::judge::{JudgeOutcome, JudgeVerdict, ParsedJudge, WaitDirective};
use crate::probes::SessionProbe;
use crate::store::StateMetaStore;

/// Judge seam: grade `(state, reply)` or fail with a
/// transport-class error string.
pub type GoalJudgeCall<'a> = dyn Fn(&GoalState, &str) -> Result<ParsedJudge, String> + 'a;

/// One evaluation's outcome: human lines for the driver to
/// render, plus the prompt to enqueue as the next turn, when the
/// goal continues. Never `Some` on failure paths (fail closed).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EvaluateEffect {
    pub lines: Vec<String>,
    pub enqueue: Option<String>,
}

/// Continue-or-budget-pause tail shared by the Continue and
/// downgraded-Wait verdicts.
fn pause_maybe_fenced<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    reason: &str,
    now: f64,
    expected: Option<&GoalGeneration>,
) -> Result<GoalState, GoalsError> {
    match expected {
        Some(expected) => store.pause_goal_fenced(session_id, reason, now, expected),
        None => store.pause_goal(session_id, reason, now),
    }
}

/// Wait-barrier parks, generation-fenced when `expected` is
/// carried (mirrors [`pause_maybe_fenced`]): the store checks
/// the captured generation inside the same CAS as the park
/// write, so a goal replaced after the judge record refuses
/// here with [`GoalsError::Conflict`] instead of being parked
/// by a stale verdict. `None` (unfenced caller) parks as
/// before.
fn wait_session_maybe_fenced<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    wait_session: &str,
    reason: &str,
    now: f64,
    expected: Option<&GoalGeneration>,
) -> Result<GoalState, GoalsError> {
    match expected {
        Some(expected) => {
            store.wait_on_session_fenced(session_id, wait_session, reason, now, expected)
        }
        None => store.wait_on_session(session_id, wait_session, reason, now),
    }
}

fn wait_pid_maybe_fenced<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    pid: i64,
    reason: &str,
    now: f64,
    pid_alive: &dyn Fn(i64) -> bool,
    expected: Option<&GoalGeneration>,
) -> Result<GoalState, GoalsError> {
    match expected {
        Some(expected) => store.wait_on_pid_fenced(
            session_id,
            pid,
            reason,
            now,
            |p: i64| pid_alive(p),
            expected,
        ),
        None => store.wait_on_pid(session_id, pid, reason, now, |p: i64| pid_alive(p)),
    }
}

fn wait_seconds_maybe_fenced<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    secs: i64,
    reason: &str,
    now: f64,
    expected: Option<&GoalGeneration>,
) -> Result<GoalState, GoalsError> {
    match expected {
        Some(expected) => store.wait_for_seconds_fenced(session_id, secs, reason, now, 0, expected),
        None => store.wait_for_seconds(session_id, secs, reason, now, 0),
    }
}

fn continue_or_pause<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    state: &GoalState,
    reason: &str,
    now: f64,
    effect: &mut EvaluateEffect,
    expected: Option<&GoalGeneration>,
) {
    if state.turns_used >= state.max_turns {
        match pause_maybe_fenced(
            store,
            session_id,
            &format!(
                "turn budget exhausted ({}/{})",
                state.turns_used, state.max_turns
            ),
            now,
            expected,
        ) {
            Ok(_) => effect.lines.push(format!(
                "⏸ Goal paused — {}/{} turns used. Use /goal resume to keep going, or /goal clear to stop.",
                state.turns_used, state.max_turns
            )),
            Err(e) => effect
                .lines
                .push(format!("Goal driver stopped: cannot pause goal ({e}).")),
        }
        return;
    }
    if let Some(prompt) = crate::judge::next_continuation_prompt(state) {
        effect.enqueue = Some(prompt);
        effect.lines.push(format!(
            "↻ Continuing toward goal ({}/{}): {reason}",
            state.turns_used, state.max_turns
        ));
    }
}

/// Evaluate one completed turn against the session goal. See the
/// module docs for the exact order; `pid_alive` and `probe` back
/// the wait-barrier check. `live_delegations` is always 0 in
/// this build (no delegation registry backs it — documented,
/// never invented counts).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_after_turn<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    reply: &str,
    now: f64,
    judge: &GoalJudgeCall<'_>,
    gate_runner: &dyn GateRunner,
    gate_cwd: Option<&Path>,
    gate_refusal: Option<String>,
    probe: &dyn SessionProbe,
    pid_alive: &dyn Fn(i64) -> bool,
) -> EvaluateEffect {
    evaluate_after_turn_inner(
        store,
        session_id,
        reply,
        now,
        judge,
        gate_runner,
        gate_cwd,
        gate_refusal,
        probe,
        pid_alive,
        None,
    )
}

/// Generation-fenced [`evaluate_after_turn`]: the caller captured
/// `expected` from the goal BEFORE the turn this evaluation
/// settles ran. Bump, gate-record, judge-record, every terminal
/// transition, and wait-barrier parking land only while the
/// stored goal is still that incarnation (each fence is checked
/// inside the store CAS that carries the write); a goal replaced
/// mid-turn refuses at the first fenced write (the bump) and
/// settles nothing, and a replacement landing after the judge
/// record refuses at the park itself with the skip line below.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_after_turn_fenced<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    reply: &str,
    now: f64,
    judge: &GoalJudgeCall<'_>,
    gate_runner: &dyn GateRunner,
    gate_cwd: Option<&Path>,
    gate_refusal: Option<String>,
    probe: &dyn SessionProbe,
    pid_alive: &dyn Fn(i64) -> bool,
    expected: &GoalGeneration,
) -> EvaluateEffect {
    evaluate_after_turn_inner(
        store,
        session_id,
        reply,
        now,
        judge,
        gate_runner,
        gate_cwd,
        gate_refusal,
        probe,
        pid_alive,
        Some(expected),
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_after_turn_inner<S: StateMetaStore>(
    store: &GoalStore<S>,
    session_id: &str,
    reply: &str,
    now: f64,
    judge: &GoalJudgeCall<'_>,
    gate_runner: &dyn GateRunner,
    gate_cwd: Option<&Path>,
    gate_refusal: Option<String>,
    probe: &dyn SessionProbe,
    pid_alive: &dyn Fn(i64) -> bool,
    expected: Option<&GoalGeneration>,
) -> EvaluateEffect {
    let mut effect = EvaluateEffect::default();
    let state = match store.get_goal(session_id) {
        Ok(Some(state)) => state,
        Ok(None) => return effect,
        Err(e) => {
            effect.lines.push(format!(
                "Goal driver stopped: cannot load goal ({e}). Nothing was changed."
            ));
            return effect;
        }
    };
    if !state.is_active() {
        return effect;
    }
    if state.goal.trim().is_empty() {
        effect
            .lines
            .push("Goal driver stopped: stored goal text is empty; nothing was judged.".to_owned());
        return effect;
    }
    if state.has_wait_barrier() {
        match store.is_waiting(session_id, now, pid_alive, probe, || 0) {
            Ok(true) => return effect,
            Ok(false) => {}
            Err(e) => {
                effect.lines.push(format!(
                    "Goal driver stopped: cannot check wait barrier ({e})."
                ));
                return effect;
            }
        }
    }
    let bumped_result = match expected {
        Some(expected_gen) => store.bump_turn_fenced(session_id, now, expected_gen),
        None => store.bump_turn(session_id, now),
    };
    let bumped = match bumped_result {
        Ok(state) => state,
        Err(e) => {
            effect.lines.push(format!(
                "Goal driver stopped: cannot count this turn ({e}); the judge was not called."
            ));
            return effect;
        }
    };
    if !bumped.gates.is_empty() {
        // Persist-first helper: results land before any enqueue
        // or pause so a crash cannot lose the attempt count.
        let persist = |effect: &mut EvaluateEffect, gates: &[GoalGate]| -> bool {
            match match expected {
                Some(expected_gen) => {
                    store.record_gate_results_fenced(session_id, gates, expected_gen)
                }
                None => store.record_gate_results(session_id, gates),
            } {
                Ok(_) => true,
                Err(e) => {
                    effect.lines.push(format!(
                        "Goal driver stopped: cannot record gate results ({e})."
                    ));
                    false
                }
            }
        };
        match check_gates(&bumped, gate_cwd, gate_refusal, gate_runner) {
            GateDecision::Pass { gates } => {
                if !persist(&mut effect, &gates) {
                    return effect;
                }
            }
            GateDecision::Continue {
                gates,
                prompt,
                message,
                ..
            } => {
                if !persist(&mut effect, &gates) {
                    return effect;
                }
                if bumped.turns_used >= bumped.max_turns {
                    match pause_maybe_fenced(
                        store,
                        session_id,
                        &format!(
                            "turn budget exhausted ({}/{}); a quality gate is still failing",
                            bumped.turns_used, bumped.max_turns
                        ),
                        now,
                        expected,
                    ) {
                        Ok(_) => effect.lines.push(format!(
                            "⏸ Goal paused — {}/{} turns used (a quality gate is still failing). Use /goal resume to keep going, or /goal clear to stop.",
                            bumped.turns_used, bumped.max_turns
                        )),
                        Err(e) => effect
                            .lines
                            .push(format!("Goal driver stopped: cannot pause goal ({e}).")),
                    }
                } else {
                    effect.enqueue = Some(prompt);
                    effect.lines.push(message);
                }
                return effect;
            }
            GateDecision::Pause {
                gates,
                paused_reason,
                message,
                ..
            } => {
                if !persist(&mut effect, &gates) {
                    return effect;
                }
                match pause_maybe_fenced(store, session_id, &paused_reason, now, expected) {
                    Ok(_) => effect.lines.push(message),
                    Err(e) => effect.lines.push(format!(
                        "Goal driver stopped: cannot pause gated goal ({e})."
                    )),
                }
                return effect;
            }
        }
    }
    let judged = judge(&bumped, reply);
    let (outcome, parsed, transport_err) = match &judged {
        Ok(parsed) => (
            JudgeOutcome::Parsed {
                parse_failed: parsed.parse_failed,
            },
            Some(parsed.clone()),
            None,
        ),
        Err(error) => (JudgeOutcome::TransportFailed, None, Some(error.clone())),
    };
    let record_result = match expected {
        Some(expected_gen) => {
            store.record_judge_outcome_fenced(session_id, outcome, now, expected_gen)
        }
        None => store.record_judge_outcome(session_id, outcome, now),
    };
    let record = match record_result {
        Ok(record) => record,
        Err(e) => {
            effect.lines.push(format!(
                "Goal driver stopped: cannot record judge outcome ({e})."
            ));
            return effect;
        }
    };
    if record.paused_by_cap.is_some() {
        let reason = record
            .state
            .paused_reason
            .clone()
            .unwrap_or_else(|| "judge failure cap reached".to_owned());
        effect.lines.push(format!(
            "⏸ Goal paused — {reason}. Use /goal resume to keep going, or /goal clear to stop."
        ));
        return effect;
    }
    if let Some(error) = transport_err {
        effect.lines.push(format!(
            "Goal judge unreachable — will retry next turn: {error}"
        ));
        return effect;
    }
    let parsed = parsed.expect("parsed present when there is no transport error");
    match parsed.verdict {
        JudgeVerdict::Done => {
            let done = match expected {
                Some(expected_gen) => store.mark_done_fenced(session_id, &parsed.reason, expected_gen),
                None => store.mark_done(session_id, &parsed.reason),
            };
            match done {
                Ok(_) => effect
                    .lines
                    .push(format!("✓ Goal achieved: {}", parsed.reason)),
                Err(e) => effect
                    .lines
                    .push(format!("Goal driver stopped: cannot mark goal done ({e}).")),
            }
        }
        JudgeVerdict::Blocked => match pause_maybe_fenced(
            store,
            session_id,
            &format!("judged unachievable: {}", parsed.reason),
            now,
            expected,
        ) {
            Ok(_) => effect.lines.push(format!(
                "🚫 Goal judged unachievable — paused: {} Re-scope with /goal set, or override with /goal resume.",
                parsed.reason
            )),
            Err(e) => effect
                .lines
                .push(format!("Goal driver stopped: cannot pause goal ({e}).")),
        },
        JudgeVerdict::Wait(WaitDirective::Session(wait_session)) => {
            // The fenced park refuses a goal replaced after the
            // judge record; note the probe snapshot only once the
            // park actually landed on the captured incarnation.
            match wait_session_maybe_fenced(store, session_id, &wait_session, &parsed.reason, now, expected) {
                Ok(_) => {
                    probe.note_parked(&wait_session, 0);
                    effect.lines.push(format!(
                        "⏳ Goal parked (judge) — waiting on session {wait_session}: {}",
                        parsed.reason
                    ));
                }
                Err(GoalsError::Conflict { .. }) => {
                    effect.lines.push(
                        "Goal driver stopped: goal changed during evaluation; not parking the replacement goal."
                            .to_owned(),
                    );
                    return effect;
                }
                Err(GoalsError::InvalidInput(_)) => {
                    continue_or_pause(store, session_id, &record.state, &parsed.reason, now, &mut effect, expected);
                }
                Err(e) => effect
                    .lines
                    .push(format!("Goal driver stopped: cannot park goal ({e}).")),
            }
        }
        JudgeVerdict::Wait(WaitDirective::Pid(pid)) => {
            match wait_pid_maybe_fenced(store, session_id, pid, &parsed.reason, now, pid_alive, expected) {
                Ok(_) => effect.lines.push(format!(
                    "⏳ Goal parked (judge) — waiting on pid {pid}: {}",
                    parsed.reason
                )),
                Err(GoalsError::Conflict { .. }) => {
                    effect.lines.push(
                        "Goal driver stopped: goal changed during evaluation; not parking the replacement goal."
                            .to_owned(),
                    );
                    return effect;
                }
                Err(GoalsError::InvalidInput(_)) => {
                    // Dead/unobservable pid: continuing matches
                    // upstream (the barrier could never lift).
                    continue_or_pause(store, session_id, &record.state, &parsed.reason, now, &mut effect, expected);
                }
                Err(e) => effect
                    .lines
                    .push(format!("Goal driver stopped: cannot park goal ({e}).")),
            }
        }
        JudgeVerdict::Wait(WaitDirective::Seconds(secs)) => {
            match wait_seconds_maybe_fenced(store, session_id, secs, &parsed.reason, now, expected) {
                Ok(_) => effect.lines.push(format!(
                    "⏳ Goal parked (judge) — waiting on {secs}s: {}",
                    parsed.reason
                )),
                Err(GoalsError::Conflict { .. }) => {
                    effect.lines.push(
                        "Goal driver stopped: goal changed during evaluation; not parking the replacement goal."
                            .to_owned(),
                    );
                    return effect;
                }
                Err(e) => effect
                    .lines
                    .push(format!("Goal driver stopped: cannot park goal ({e}).")),
            }
        }
        JudgeVerdict::Continue => {
            continue_or_pause(store, session_id, &record.state, &parsed.reason, now, &mut effect, expected);
        }
    }
    effect
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gates::GateOutcome;
    use crate::goal_state::GoalStatus;
    use crate::judge::JudgeVerdict;
    use crate::probes::NeverWaitingProbe;
    use crate::store::InMemoryStateMetaStore;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct FakeRunner {
        passed: bool,
        calls: AtomicUsize,
    }

    impl GateRunner for FakeRunner {
        fn run_gate(&self, _gate: &GoalGate, _cwd: &Path) -> GateOutcome {
            self.calls.fetch_add(1, Ordering::SeqCst);
            GateOutcome {
                passed: self.passed,
                exit_code: i64::from(!self.passed),
                output_tail: if self.passed {
                    "ok".into()
                } else {
                    "boom".into()
                },
            }
        }
    }

    fn setup() -> (GoalStore<InMemoryStateMetaStore>, InMemoryStateMetaStore) {
        let store = InMemoryStateMetaStore::new();
        let goals = GoalStore::new(store.clone());
        goals.create_goal("s1", "ship it", 20, 10.0).unwrap();
        (goals, store)
    }

    fn judge_with(
        verdict: JudgeVerdict,
    ) -> impl Fn(&GoalState, &str) -> Result<ParsedJudge, String> {
        move |_s, _r| {
            Ok(ParsedJudge {
                verdict: verdict.clone(),
                reason: "because".into(),
                parse_failed: false,
            })
        }
    }

    #[test]
    fn done_verdict_marks_done_and_enqueues_nothing() {
        let (goals, _store) = setup();
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = judge_with(JudgeVerdict::Done);
        let effect = evaluate_after_turn(
            &goals,
            "s1",
            "finished",
            20.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
        );
        assert_eq!(effect.enqueue, None, "{effect:?}");
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.status, GoalStatus::Done);
        assert_eq!(state.turns_used, 1, "turn bumped before judging");
    }

    #[test]
    fn stale_generation_settle_refuses_and_leaves_new_goal_untouched() {
        // The watcher captured generation G1 before its turn; the
        // user cleared + re-created the goal mid-turn (G2). The
        // fenced evaluation must refuse at the bump: no turn
        // counted, no judge verdict applied, new goal untouched.
        let (goals, _store) = setup();
        let captured = goals.get_goal("s1").unwrap().unwrap();
        let stale = captured.generation();
        goals.clear_goal("s1").unwrap();
        goals.create_goal("s1", "different goal", 20, 99.0).unwrap();
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = judge_with(JudgeVerdict::Done);
        let effect = evaluate_after_turn_fenced(
            &goals,
            "s1",
            "finished old task",
            100.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
            &stale,
        );
        assert_eq!(effect.enqueue, None, "{effect:?}");
        assert!(
            effect
                .lines
                .iter()
                .any(|l| l.contains("cannot count this turn")),
            "bump refusal surfaced: {:?}",
            effect.lines
        );
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.goal, "different goal");
        assert_eq!(state.status, GoalStatus::Active, "new goal not settled");
        assert_eq!(state.turns_used, 0, "stale turn never counted");

        // The CURRENT generation settles normally through the
        // same fenced path.
        let current = state.generation();
        let effect = evaluate_after_turn_fenced(
            &goals,
            "s1",
            "finished",
            101.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
            &current,
        );
        assert_eq!(effect.enqueue, None, "{effect:?}");
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.status, GoalStatus::Done);
        assert_eq!(state.turns_used, 1);
    }

    #[test]
    fn continue_verdict_enqueues_continuation_within_budget() {
        let (goals, _store) = setup();
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = judge_with(JudgeVerdict::Continue);
        let effect = evaluate_after_turn(
            &goals,
            "s1",
            "partial",
            20.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
        );
        let prompt = effect.enqueue.expect("continuation enqueued");
        assert!(prompt.contains("ship it"), "{prompt}");
        assert_eq!(
            goals.get_goal("s1").unwrap().unwrap().status,
            GoalStatus::Active
        );
    }

    #[test]
    fn transport_error_records_counter_and_never_enqueues() {
        let (goals, _store) = setup();
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = |_s: &GoalState, _r: &str| -> Result<ParsedJudge, String> {
            Err("judge unreachable".into())
        };
        let effect = evaluate_after_turn(
            &goals,
            "s1",
            "partial",
            20.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
        );
        assert_eq!(effect.enqueue, None, "fail closed: {effect:?}");
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.consecutive_transport_failures, 1);
        assert_eq!(state.status, GoalStatus::Active, "cap is 5, not 1");
    }

    #[test]
    fn budget_exhausted_pauses_instead_of_continuing() {
        let store = InMemoryStateMetaStore::new();
        let goals = GoalStore::new(store);
        goals.create_goal("s1", "one shot", 1, 10.0).unwrap();
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = judge_with(JudgeVerdict::Continue);
        let effect = evaluate_after_turn(
            &goals,
            "s1",
            "partial",
            20.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
        );
        assert_eq!(effect.enqueue, None, "{effect:?}");
        assert_eq!(
            goals.get_goal("s1").unwrap().unwrap().status,
            GoalStatus::Paused
        );
    }

    #[test]
    fn failing_gate_short_circuits_judge_and_enqueues_gate_prompt() {
        let (goals, _store) = setup();
        let gate = GoalGate {
            command: "make test".into(),
            ..Default::default()
        };
        goals.add_gate("s1", gate).unwrap();
        let runner = FakeRunner {
            passed: false,
            calls: AtomicUsize::new(0),
        };
        let judged = AtomicBool::new(false);
        let judge = |_s: &GoalState, _r: &str| -> Result<ParsedJudge, String> {
            judged.store(true, Ordering::SeqCst);
            Ok(ParsedJudge {
                verdict: JudgeVerdict::Done,
                reason: "nope".into(),
                parse_failed: false,
            })
        };
        let effect = evaluate_after_turn(
            &goals,
            "s1",
            "claims done",
            20.0,
            &judge,
            &runner,
            Some(Path::new(".")),
            None,
            &NeverWaitingProbe,
            &|_pid| false,
        );
        assert!(
            !judged.load(Ordering::SeqCst),
            "gate failure must skip the judge"
        );
        let prompt = effect.enqueue.expect("gate-failed prompt enqueued");
        assert!(prompt.contains("make test"), "{prompt}");
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.gates[0].attempts, 1, "attempt persisted");
        assert_eq!(state.gates[0].last_exit_code, Some(1));
    }

    #[test]
    fn fenced_wait_with_matching_generation_still_parks() {
        // The generation fence on parking must not block the
        // happy path: captured gen == stored gen parks.
        let (goals, _store) = setup();
        let expected = goals.get_goal("s1").unwrap().unwrap().generation();
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = judge_with(JudgeVerdict::Wait(WaitDirective::Seconds(30)));
        let effect = evaluate_after_turn_fenced(
            &goals,
            "s1",
            "waiting on ci",
            20.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &|_pid| false,
            &expected,
        );
        assert_eq!(effect.enqueue, None, "{effect:?}");
        assert!(
            effect.lines.iter().any(|l| l.contains("parked")),
            "{effect:?}"
        );
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.waiting_until, 50.0, "parked until now+30");
        assert_eq!(state.turns_used, 1, "turn counted under the fence");
    }

    #[test]
    fn fenced_wait_refuses_goal_replaced_during_evaluation() {
        // The goal is replaced AFTER the judge record fences pass
        // (here: inside the pid liveness probe, which runs as the
        // park begins). The fenced park must refuse inside its
        // CAS: skip line, no enqueue, and the replacement row is
        // left exactly as created — no barrier parked on it. The
        // pre-fence code parked the replacement in this window.
        let (goals, store) = setup();
        let expected = goals.get_goal("s1").unwrap().unwrap().generation();
        let replacer = GoalStore::new(store);
        let runner = FakeRunner {
            passed: true,
            calls: AtomicUsize::new(0),
        };
        let judge = judge_with(JudgeVerdict::Wait(WaitDirective::Pid(4242)));
        let pid_alive = |_pid: i64| {
            replacer
                .create_goal("s1", "replacement goal", 20, 99.0)
                .unwrap();
            true
        };
        let effect = evaluate_after_turn_fenced(
            &goals,
            "s1",
            "waiting on ci",
            20.0,
            &judge,
            &runner,
            None,
            None,
            &NeverWaitingProbe,
            &pid_alive,
            &expected,
        );
        assert_eq!(effect.enqueue, None, "{effect:?}");
        assert!(
            effect
                .lines
                .iter()
                .any(|l| l.contains("goal changed during evaluation")),
            "park refusal surfaced as skip: {:?}",
            effect.lines
        );
        let state = goals.get_goal("s1").unwrap().unwrap();
        assert_eq!(state.goal, "replacement goal");
        assert_eq!(state.status, GoalStatus::Active);
        assert_eq!(state.turns_used, 0, "replacement never counted the turn");
        assert!(!state.has_wait_barrier(), "replacement not parked");
        assert_eq!(state.waiting_on_pid, None);
    }
}
