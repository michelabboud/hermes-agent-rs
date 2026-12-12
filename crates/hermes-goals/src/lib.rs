//! Goals + loops core for the Hermes Rust port (Wave 4, package W4-E).
//!
//! Ports the persistent-goal and recurring-loop state machines from
//! upstream `hermes_cli/goals.py`, `hermes_cli/loops.py`, and the
//! `session_rules/automation.py` codecs (see `docs/slices/20-gap-goals-loops.md`).
//!
//! # Ownership (hard constraints)
//!
//! - **No database.** This crate opens no `.db` file ever. Goal/loop
//!   state lives in the session store's `state_meta` table under
//!   `goal:<session_id>` / `loop:<session_id>`; [`store::StateMetaStore`]
//!   is the local trait `hermes-store` implements later. Foreign
//!   database names (`state.db`, `credentials.db`, `cron.db`,
//!   `metrics.db`, any `*.db` key) are refused by
//!   [`store::validate_meta_key`].
//! - **No ports.** Everything here is in-process state manipulation;
//!   drivers (gateway watcher, CLI idle hook) own their transports.
//!
//! # Schema story
//!
//! One canonical [`goal_state::GoalState`] with a typed
//! [`goal_state::GoalStatus`] replaces Python's duplicated
//! `GoalState`/`GoalGate` codecs: both legacy JSON shapes parse
//! read-only into it (shared falsy-coercion rules via
//! `hermes-session-rules`), only canonical JSON is written, and
//! unknown top-level fields are preserved across round-trips.
//! [`loop_state::LoopState`] likewise keeps the automation loop
//! schema and adds every-n-turns cadence accounting.
//!
//! # What's deliberately outside
//!
//! The judge LLM call and gate shell execution stay seams
//! (injected closures/traits owned by the driver); judge prompt
//! construction, gate evaluation, and freeze hashing live here
//! ([`judge`], [`gates`]). Goal/loop slash-command dispatch and
//! gateway admission/watcher glue stay caller-owned.

pub mod error;
pub mod evaluate;
pub mod gates;
pub mod goal_state;
pub mod goal_store;
pub mod judge;
pub mod loop_state;
pub mod loop_store;
pub mod probes;
pub mod runner;
pub mod store;

pub use error::{GoalsError, Result};
pub use evaluate::{
    EvaluateEffect, GoalJudgeCall, evaluate_after_turn, evaluate_after_turn_fenced,
};
pub use gates::{
    CONTINUATION_PROMPT_GATE_FAILED_TEMPLATE, FREEZE_MAX_FILES, FREEZE_SKIP_DIRS,
    GATE_OUTPUT_TAIL_CHARS, GateDecision, GateOutcome, GateRunner, build_gate,
    changed_frozen_paths, check_gates, freeze_digest, render_gates,
};
pub use goal_state::{GoalGeneration, GoalState, GoalStatus, parse_contract};
pub use goal_store::{GoalStore, JudgeRecord};
pub use judge::{
    CapHit, JUDGE_CONTRACT_MAX_CHARS, JUDGE_GOAL_MAX_CHARS, JUDGE_RESPONSE_MAX_CHARS,
    JUDGE_SUBGOALS_MAX_CHARS, JUDGE_SYSTEM_PROMPT, JudgeOutcome, JudgeVerdict, ParsedJudge,
    WaitDirective, build_goal_judge_prompts, next_continuation_prompt, parse_judge_response,
};
pub use loop_state::{LoopMode, LoopState, LoopStatus, format_interval};
pub use loop_store::{
    CompleteOutcome, CompleteStop, LoopCadence, LoopDefinition, LoopSettings, LoopStore,
    digest_response, new_claim_token, response_signals_complete,
};
pub use probes::{
    NeverWaitingProbe, SESSION_WAIT_RECENCY_THRESHOLD_S, SessionProbe, pid_alive_probe,
};
pub use runner::{RunConfig, RunReport, StopReason, TurnFn, run_loop};
pub use store::{
    FOREIGN_DB_NAMES, GOAL_KEY_PREFIX, InMemoryStateMetaStore, LOOP_KEY_PREFIX, StateMetaStore,
    StoreError, goal_key, loop_key, validate_meta_key,
};

// Re-exported shared codec types used in the canonical schemas.
pub use hermes_session_rules::automation::{GoalContract, GoalGate};
