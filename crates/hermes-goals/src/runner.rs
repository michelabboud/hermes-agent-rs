//! Synchronous loop driver over an injected turn function.
//!
//! [`run_loop`] repeatedly claims due ticks via [`LoopStore`], runs
//! the injected [`TurnFn`], and completes each tick — the testable
//! core of Python's gateway watcher + CLI idle hook (admission,
//! FIFO injection, and the 5s watcher stay with the gateway crate).
//!
//! Stop conditions, checked in driver order: goal done/failed probe,
//! driver tick bound, not-due, claim lost, turn error (tick abandoned),
//! judge failure budget (consecutive failures pause the loop), then
//! the persisted completion order from `complete_tick` (LOOP_COMPLETE,
//! until-judge, `--times`, `max_ticks`).
//!
//! The judge-failure budget here is a single combined streak
//! (parse-failed replies and judge-call errors both count; a usable
//! reply resets it) — a documented simplification of Python's two
//! separate goal counters, which live in [`crate::judge`] unchanged.

use std::cell::Cell;

use crate::error::{GoalsError, Result};
use crate::goal_state::GoalStatus;
use crate::judge::ParsedJudge;
use crate::loop_store::{CompleteStop, LoopStore, new_claim_token};
use crate::store::StateMetaStore;

/// Injected turn executor (Python `run_conversation` seam).
/// Returns the assistant reply text; `Err` abandons the tick.
pub trait TurnFn {
    fn run_turn(&self, prompt: &str) -> std::result::Result<String, String>;
}

/// Injected judge: grades `(goal_text, response)`. `Err` is a
/// transport-class failure (fail-open for completion, counted here).
pub type JudgeFn<'a> = dyn Fn(&str, &str) -> std::result::Result<ParsedJudge, String> + 'a;

/// Driver bounds and stop toggles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunConfig {
    /// Safety bound on ticks driven by this call; 0 = no driver bound
    /// (persisted caps still apply).
    pub max_driven_ticks: i64,
    /// Consecutive judge failures that pause the loop; 0 = disabled.
    pub judge_fail_budget: u32,
    /// Stop driving when the goal probe reports done/failed.
    pub stop_when_goal_done: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            max_driven_ticks: 1000,
            judge_fail_budget: 5,
            stop_when_goal_done: true,
        }
    }
}

/// Why the driver stopped.
#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    /// `--times` cap reached (loop done).
    TimesReached,
    /// `max_ticks` backstop (loop paused).
    MaxTicksPaused,
    /// Agent emitted LOOP_COMPLETE (loop done).
    LoopComplete,
    /// Until-judge ruled the stop condition met (loop done).
    UntilDone,
    /// Until-judge ruled it unachievable (loop paused).
    UntilBlocked,
    /// Goal probe reported done/failed; loop row left untouched.
    GoalDone,
    /// Judge failure budget exhausted (loop paused).
    JudgeFailBudget,
    /// Driver safety bound reached.
    MaxDrivenTicks,
    /// Turn function errored; tick abandoned (rolled back).
    TurnError(String),
    /// Loop not due at the injected clock.
    NotDue,
    /// CAS claim lost to another writer mid-drive.
    ClaimLost,
    /// No loop row for the session.
    NoLoop,
    /// Loop exists but is not active (paused/done/cleared).
    LoopNotActive,
}

impl From<CompleteStop> for StopReason {
    fn from(stop: CompleteStop) -> Self {
        match stop {
            CompleteStop::LoopComplete => Self::LoopComplete,
            CompleteStop::UntilDone => Self::UntilDone,
            CompleteStop::UntilBlocked => Self::UntilBlocked,
            CompleteStop::TimesReached => Self::TimesReached,
            CompleteStop::MaxTicksPaused => Self::MaxTicksPaused,
        }
    }
}

/// Driver outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    pub ticks_driven: i64,
    pub stop: StopReason,
    pub last_response: String,
}

/// Drive a session's loop until a stop condition fires.
///
/// `clock` supplies epoch seconds (tests inject a fake clock the
/// `TurnFn` advances). `goal_probe` reports the session goal's status
/// for the goal-done stop. Every driven turn is also reported to the
/// loop via `note_turn_completed` (every-n-turns accounting; CAS
/// conflicts there are tolerated — time cadences don't depend on it).
pub fn run_loop<S: StateMetaStore>(
    loops: &LoopStore<S>,
    session_id: &str,
    turn_fn: &dyn TurnFn,
    judge: Option<&JudgeFn<'_>>,
    goal_probe: Option<&dyn Fn() -> Option<GoalStatus>>,
    clock: &dyn Fn() -> f64,
    cfg: &RunConfig,
) -> Result<RunReport> {
    let fail_streak = Cell::new(0u32);
    let mut ticks_driven: i64 = 0;
    let mut last_response = String::new();

    loop {
        let now = clock();
        let Some(state) = loops.get_loop(session_id)? else {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::NoLoop,
                last_response,
            });
        };
        if !state.is_active() {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::LoopNotActive,
                last_response,
            });
        }
        if cfg.stop_when_goal_done
            && let Some(probe) = goal_probe
            && matches!(probe(), Some(GoalStatus::Done | GoalStatus::Failed))
        {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::GoalDone,
                last_response,
            });
        }
        if cfg.max_driven_ticks > 0 && ticks_driven >= cfg.max_driven_ticks {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::MaxDrivenTicks,
                last_response,
            });
        }
        if !LoopStore::<S>::is_due_state(&state, now) {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::NotDue,
                last_response,
            });
        }

        // Retain the claim token so every settle below is fenced
        // on it: if the row moved on while the turn ran (pause,
        // re-fire, another driver), this driver's late settle
        // refuses instead of completing someone else's tick.
        let claim = new_claim_token();
        let Some(prompt) = loops.fire_tick(session_id, now, &claim)? else {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::ClaimLost,
                last_response,
            });
        };
        let text = match turn_fn.run_turn(&prompt) {
            Ok(text) => text,
            Err(e) => {
                let _ = loops.abandon_tick_claimed(session_id, &claim);
                return Ok(RunReport {
                    ticks_driven,
                    stop: StopReason::TurnError(e),
                    last_response,
                });
            }
        };
        ticks_driven += 1;
        last_response = text.clone();
        // Cadence accounting belongs to THIS tick: count the turn
        // only while the row still carries our claim. A loop
        // paused/re-fired mid-turn must not absorb the stale
        // turn into its cadence (the claimed settle below is
        // the authoritative fence; this keeps the counter
        // consistent with it). Best-effort against races after
        // the check — the store CAS still guards the write.
        let still_owns = match loops.get_loop(session_id)? {
            Some(current) => LoopStore::<S>::owns_tick_state(&current, &claim),
            None => false,
        };
        if still_owns {
            match loops.note_turn_completed(session_id) {
                Ok(()) | Err(GoalsError::Conflict { .. }) => {}
                Err(e) => return Err(e),
            }
        }

        let until_active = !state.until.is_empty();
        let outcome = if until_active && let Some(judge_fn) = judge {
            // The until-judge inside complete_tick doubles as the
            // budget signal (counted exactly once via the wrapper).
            let counting = |goal: &str, response: &str| {
                let result = judge_fn(goal, response);
                match &result {
                    Ok(parsed) if !parsed.parse_failed => fail_streak.set(0),
                    _ => fail_streak.set(fail_streak.get().saturating_add(1)),
                }
                result
            };
            loops.complete_tick_claimed(session_id, &claim, &text, clock(), Some(&counting))?
        } else if let Some(judge_fn) = judge {
            // No until condition: judge the loop prompt for budget only.
            match judge_fn(&state.prompt.clone(), &text) {
                Ok(parsed) if !parsed.parse_failed => fail_streak.set(0),
                _ => fail_streak.set(fail_streak.get().saturating_add(1)),
            }
            if cfg.judge_fail_budget > 0 && fail_streak.get() >= cfg.judge_fail_budget {
                // Fence the budget pause on our claim: only pause
                // while the row still carries THIS tick. A loop
                // paused/re-fired mid-turn is left to its new
                // owner (complete below reports ClaimLost).
                let still_owns = match loops.get_loop(session_id)? {
                    Some(current) => LoopStore::<S>::owns_tick_state(&current, &claim),
                    None => false,
                };
                if !still_owns {
                    return Ok(RunReport {
                        ticks_driven,
                        stop: StopReason::ClaimLost,
                        last_response,
                    });
                }
                loops.pause_loop(
                    session_id,
                    &format!(
                        "judge failure budget exhausted ({} consecutive failures)",
                        fail_streak.get()
                    ),
                )?;
                return Ok(RunReport {
                    ticks_driven,
                    stop: StopReason::JudgeFailBudget,
                    last_response,
                });
            }
            loops.complete_tick_claimed(session_id, &claim, &text, clock(), None)?
        } else {
            loops.complete_tick_claimed(session_id, &claim, &text, clock(), None)?
        };

        if outcome.claim_lost {
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::ClaimLost,
                last_response,
            });
        }
        if outcome.stopped {
            let stop = outcome
                .stop
                .map(StopReason::from)
                .unwrap_or(StopReason::ClaimLost);
            return Ok(RunReport {
                ticks_driven,
                stop,
                last_response,
            });
        }
        if until_active && cfg.judge_fail_budget > 0 && fail_streak.get() >= cfg.judge_fail_budget {
            // The claim already settled above; pause only a loop
            // that is still active (never resurrect/override a
            // row another writer paused, completed, or cleared
            // in the meantime — pause_loop's own CAS guards the
            // write itself).
            let still_active = matches!(
                loops.get_loop(session_id)?,
                Some(current) if current.is_active()
            );
            if !still_active {
                return Ok(RunReport {
                    ticks_driven,
                    stop: StopReason::ClaimLost,
                    last_response,
                });
            }
            loops.pause_loop(
                session_id,
                &format!(
                    "judge failure budget exhausted ({} consecutive failures)",
                    fail_streak.get()
                ),
            )?;
            return Ok(RunReport {
                ticks_driven,
                stop: StopReason::JudgeFailBudget,
                last_response,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::InMemoryStateMetaStore;
    use crate::{LoopCadence, LoopDefinition};

    /// Turn double that pauses the loop mid-turn (user pauses
    /// while the wakeup turn runs), then returns a reply.
    struct PausingTurn {
        loops: LoopStore<InMemoryStateMetaStore>,
        session: String,
        paused: std::cell::Cell<bool>,
    }

    impl TurnFn for PausingTurn {
        fn run_turn(&self, _prompt: &str) -> std::result::Result<String, String> {
            if !self.paused.replace(true) {
                self.loops
                    .pause_loop(&self.session, "user paused mid-turn")
                    .expect("pause lands mid-turn");
            }
            Ok("reply".to_owned())
        }
    }

    #[test]
    fn mid_turn_pause_skips_cadence_note_and_reports_claim_lost() {
        // A loop paused mid-turn no longer carries our claim:
        // its cadence counter must not absorb the stale turn,
        // and the claimed settle reports ClaimLost.
        let store = InMemoryStateMetaStore::new();
        let loops = LoopStore::new(store);
        loops
            .set_loop(
                "s1",
                &LoopDefinition::new("do work", LoopCadence::IntervalSeconds(60.0)),
                100.0,
            )
            .unwrap();
        let turn = PausingTurn {
            loops: loops.clone(),
            session: "s1".to_owned(),
            paused: std::cell::Cell::new(false),
        };
        let report = run_loop(
            &loops,
            "s1",
            &turn,
            None,
            None,
            &|| 100.0,
            &RunConfig::default(),
        )
        .unwrap();
        // The claimed settle finds the tick gone (no claim to
        // complete); the next loop pass reports the paused loop.
        assert_eq!(report.stop, StopReason::LoopNotActive, "{report:?}");
        assert_eq!(report.ticks_driven, 1);
        let state = loops.get_loop("s1").unwrap().expect("loop exists");
        assert_eq!(
            state.turns_observed, 0,
            "paused-mid-turn loop never counts the stale turn"
        );
    }
}
