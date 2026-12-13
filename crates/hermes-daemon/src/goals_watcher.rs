//! Goals/loop watcher: drives persisted goal and loop state
//! forward on a 5 s cadence (upstream `_loop_wakeup_watcher`
//! interval) per profile, until shutdown.
//!
//! Each cycle, per profile with a `state.db` (absent stores are
//! skipped silently; a corrupt store skips only that profile,
//! warned once; a profile whose chat transport cannot build is
//! skipped without burning goal turns):
//!
//! - **Goals first.** Every active goal runs its continuation
//!   turn (`next_continuation_prompt`) through a real
//!   unattended agent turn in the goal's own session, then
//!   [`hermes_goals::evaluate_after_turn`] (bump → gates →
//!   judge → verdict). A `continue` verdict chains the next
//!   turn immediately (upstream post-turn chaining), bounded by
//!   the goal's turn budget. No turn, no evaluation: a goal
//!   only ever continues when a real turn ran and returned.
//!   Turn errors leave the goal untouched for the next cycle;
//!   judge transport errors record the failure counter and
//!   park fail-closed (caps auto-pause) without enqueuing.
//! - **Loops second.** Sessions whose goal ran this cycle are
//!   deferred (upstream: an active goal owns the idle
//!   boundary); other due loops fire once per cycle through
//!   [`hermes_goals::run_loop`] with a real turn and the
//!   production `--until` judge.
//!
//! Gateway-surface honesty: upstream injects wakeups as
//! synthetic gateway events into live platform sessions (with
//! routing/adapters, busy-session FIFO deferral, and status
//! notices). This daemon driver has no synthetic-message path:
//! turns run unattended in the persisted session itself, and
//! verdict lines go to stderr. The serve loop warns about
//! that surface explicitly at startup. Session wait barriers
//! use [`hermes_goals::NeverWaitingProbe`] (no live session
//! registry here; unknown sessions lift, age cap backstops).
//!
//! Quality gates run with cwd = the profile home (the daemon
//! has no launch-workspace concept) through the ungated core
//! terminal registry — creation via `/goal gate add` is the
//! consent point (see `hermes_goals::gates` module docs).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_goals::{
    GOAL_KEY_PREFIX, LOOP_KEY_PREFIX, LoopStore, NeverWaitingProbe, ParsedJudge, StateMetaStore,
    evaluate_after_turn_fenced, next_continuation_prompt, pid_alive_probe, run_loop,
};
use hermes_store::state_meta::StateMetaHolder;

use crate::ShutdownReceiver;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};

/// Watcher cadence in seconds (upstream `_loop_wakeup_watcher`
/// default interval 5.0).
pub const GOALS_WATCHER_INTERVAL_SECS: u64 = 5;
/// Loop ticks driven per session per cycle (upstream fires one
/// due wakeup per scan; the next scan is 5 s later).
pub const GOALS_WATCHER_MAX_DRIVEN_TICKS_PER_CYCLE: i64 = 1;

/// Real-turn seam for goal/loop continuation turns.
pub trait GoalsTurnPort: Send + Sync {
    fn run_turn(
        &self,
        info: &ProfileInfo,
        session_id: &str,
        source: &str,
        prompt: &str,
    ) -> Result<String, String>;
    /// Turn over the watcher cycle's already-open `state.db`
    /// holder. The watcher holds the profile's writer lock for
    /// the whole cycle, so a turn that opens a second holder for
    /// the same file waits out the 20 s lock patience and fails;
    /// production-shaped ports MUST run through this shared
    /// holder (see `run_unattended_turn_with_store`). The default
    /// forwards to [`Self::run_turn`] for seams whose turns never
    /// open `state.db` themselves.
    fn run_turn_with_store(
        &self,
        info: &ProfileInfo,
        session_id: &str,
        source: &str,
        prompt: &str,
        store: Option<Arc<hermes_store::StoreHolder>>,
    ) -> Result<String, String> {
        let _ = store;
        self.run_turn(info, session_id, source, prompt)
    }
    /// Transport preflight (missing key skips the profile).
    fn preflight(&self, info: &ProfileInfo) -> Result<(), String> {
        let _ = info;
        Ok(())
    }
}

/// Production turn port over the W3 unattended-turn pipeline.
/// Holds the process-env snapshot captured once at daemon
/// startup; each profile's `.env` resolves against it per turn.
pub struct ProductionGoalsTurnPort {
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
}

impl ProductionGoalsTurnPort {
    pub fn new(env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>) -> Self {
        Self { env_snapshot }
    }
}

impl Default for ProductionGoalsTurnPort {
    fn default() -> Self {
        Self::new(Arc::new(
            hermes_agent::turn_factory::ProcessEnvSnapshot::capture(),
        ))
    }
}

impl GoalsTurnPort for ProductionGoalsTurnPort {
    fn run_turn(
        &self,
        info: &ProfileInfo,
        session_id: &str,
        source: &str,
        prompt: &str,
    ) -> Result<String, String> {
        self.run_turn_with_store(info, session_id, source, prompt, None)
    }

    fn run_turn_with_store(
        &self,
        info: &ProfileInfo,
        session_id: &str,
        source: &str,
        prompt: &str,
        store: Option<Arc<hermes_store::StoreHolder>>,
    ) -> Result<String, String> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("cannot build turn runtime: {e}"))?;
        let secrets = info.secrets(&self.env_snapshot);
        // With a shared cycle holder the turn runs on it directly
        // (no second open against the watcher's writer lock);
        // without one it opens the profile's own holder as before.
        let turn = match store {
            Some(holder) => {
                runtime.block_on(hermes_agent::turn_factory::run_unattended_turn_with_store(
                    &info.home,
                    &info.name,
                    info.python_root.as_deref(),
                    &secrets,
                    &info.skills_roots(),
                    session_id,
                    prompt,
                    source,
                    holder,
                ))
            }
            None => runtime.block_on(hermes_agent::turn_factory::run_unattended_turn(
                &info.home,
                &info.name,
                info.python_root.as_deref(),
                &secrets,
                &info.skills_roots(),
                session_id,
                prompt,
                source,
            )),
        };
        // Incomplete/interrupted turns refuse delivery here
        // (typed outcome fence), never judged on partial text.
        turn.and_then(|outcome| outcome.require_completed_text())
    }

    fn preflight(&self, info: &ProfileInfo) -> Result<(), String> {
        let secrets = info.secrets(&self.env_snapshot);
        hermes_agent::turn_factory::cron_preflight(
            &info.home,
            info.python_root.as_deref(),
            &secrets,
        )
    }
}

/// Goal judge seam: `(profile, state, reply, now)` in, parsed
/// verdict or transport-class error string out.
pub type GoalsJudgeSeam = dyn Fn(&ProfileInfo, &hermes_goals::GoalState, &str, f64) -> Result<ParsedJudge, String>
    + Send
    + Sync;
/// Loop `--until` judge seam: `(profile, stop text, reply, now)`.
pub type LoopJudgeSeam =
    dyn Fn(&ProfileInfo, &str, &str, f64) -> Result<ParsedJudge, String> + Send + Sync;
/// Per-profile gate runner factory.
pub type GateRunnerFactory =
    dyn Fn(&ProfileInfo) -> Arc<dyn hermes_goals::GateRunner> + Send + Sync;
/// Per-profile `state_meta` store factory.
pub type GoalsStoreFactory<S> = dyn Fn(&ProfileInfo) -> Result<S, String> + Send + Sync;
/// Extracts a cycle store's shared `StoreHolder` (the holder the
/// store wraps) so turns run on it instead of opening a second
/// holder against the cycle's writer lock.
pub type SharedHolderExtractor<S> =
    dyn Fn(&S) -> Option<Arc<hermes_store::StoreHolder>> + Send + Sync;

/// `auxiliary.goal_judge` block (upstream `_aux` shape), read
/// with the same trimmed-string rules as the CLI judge builder
/// in `hermes-cli` (`config_aux_goal_judge_at` there; mirrored
/// here because the daemon must not depend on the binary crate).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuxGoalJudgeConfig {
    pub provider: String,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub reasoning_effort: String,
    pub max_tokens: Option<u32>,
}

pub fn config_aux_goal_judge_at(home: &Path) -> AuxGoalJudgeConfig {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    let field = |key: &str| {
        value
            .as_ref()
            .and_then(|v| v.get("auxiliary"))
            .and_then(|a| a.get("goal_judge"))
            .and_then(|a| a.get(key))
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    let max_tokens = value
        .as_ref()
        .and_then(|v| v.get("auxiliary"))
        .and_then(|a| a.get("goal_judge"))
        .and_then(|a| a.get("max_tokens"))
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n > 0)
        .map(|n| n as u32);
    AuxGoalJudgeConfig {
        provider: field("provider"),
        model: field("model"),
        base_url: field("base_url"),
        api_key: field("api_key"),
        reasoning_effort: field("reasoning_effort"),
        max_tokens,
    }
}

/// `auxiliary.<task>.timeout` when a positive finite number;
/// `None` keeps the caller's named default.
pub fn config_aux_timeout_at(home: &Path, task: &str) -> Option<f64> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let timeout = value
        .get("auxiliary")?
        .get(task)?
        .get("timeout")?
        .as_f64()?;
    (timeout.is_finite() && timeout > 0.0).then_some(timeout)
}

/// Default `auxiliary.goal_judge.timeout` in seconds (upstream
/// `DEFAULT_JUDGE_TIMEOUT`, goals.py).
pub const DEFAULT_GOAL_JUDGE_TIMEOUT_SECS: f64 = 30.0;
/// Default `auxiliary.goal_judge.max_tokens` output cap
/// (upstream `DEFAULT_GOAL_JUDGE_MAX_TOKENS`).
pub const DEFAULT_GOAL_JUDGE_MAX_TOKENS: u32 = 4096;
/// Goal-judge sampling temperature (upstream
/// `_call_goal_judge_llm` `temperature=0`): deterministic.
pub const GOAL_JUDGE_TEMPERATURE: f32 = 0.0;

/// Goal/loop judge transport with per-call timeout (mirrors the
/// CLI's `GoalJudgeTransport`): transport errors and timeouts
/// are `Err` strings the driver records as transport failures.
pub struct GoalJudgeTransport {
    transport: Arc<dyn hermes_llm::Transport>,
    model: String,
    timeout_secs: f64,
    reasoning_effort: Option<String>,
    max_tokens: u32,
}

impl GoalJudgeTransport {
    async fn complete_text(&self, system: &str, user: &str) -> Result<String, String> {
        let mut request = hermes_llm::NormalizedRequest::new(
            self.model.clone(),
            vec![
                serde_json::json!({"role": "system", "content": system}),
                serde_json::json!({"role": "user", "content": user}),
            ],
        );
        request.reasoning_effort = self.reasoning_effort.clone();
        request.temperature = Some(GOAL_JUDGE_TEMPERATURE);
        request.max_tokens = Some(self.max_tokens);
        let timeout = Duration::from_secs_f64(self.timeout_secs.max(0.0));
        match tokio::time::timeout(timeout, self.transport.complete(&request)).await {
            Ok(Ok(response)) if response.has_complete_text_finish() => Ok(response.text),
            Ok(Ok(_)) => Err("goal judge returned an unfinished answer".to_owned()),
            Ok(Err(e)) => Err(e.to_string()),
            Err(_) => Err(format!(
                "goal judge timed out after {:.1}s",
                self.timeout_secs
            )),
        }
    }
}

/// Build the goal judge from `auxiliary.goal_judge` (same
/// resolution as the CLI: provider routing, key, and base rules
/// via the turn factory). Returns `None` — never a fake
/// transport — for an unknown provider (warning names it) or
/// when no API key resolves.
pub fn make_goal_judge(
    profile_home: &Path,
    chat_model: &str,
    secrets: &hermes_agent::turn_factory::ProfileSecrets,
) -> Option<Arc<GoalJudgeTransport>> {
    use hermes_agent::turn_factory::{
        VALID_REASONING_EFFORTS, judge_wire_for, make_aux_judge_transport, resolve_judge_base,
    };
    let cfg = config_aux_goal_judge_at(profile_home);
    let model = if cfg.model.is_empty() {
        chat_model.to_owned()
    } else {
        cfg.model.clone()
    };
    let Some(wire) = judge_wire_for(&cfg.provider, &model) else {
        let provider = cfg.provider.trim();
        eprintln!(
            "warning: auxiliary.goal_judge provider '{provider}' is not available in \
             this build (supported: openai, anthropic, openai-codex, auto); \
             goal/loop judging is unavailable."
        );
        return None;
    };
    let base_url = resolve_judge_base(wire, &cfg.base_url, profile_home, secrets);
    let effort_word = cfg.reasoning_effort.trim().to_lowercase();
    let reasoning_effort = VALID_REASONING_EFFORTS
        .contains(&effort_word.as_str())
        .then(|| effort_word.clone());
    let transport =
        make_aux_judge_transport(wire, base_url, &cfg.api_key, &model, profile_home, secrets)?;
    Some(Arc::new(GoalJudgeTransport {
        transport,
        model,
        timeout_secs: config_aux_timeout_at(profile_home, "goal_judge")
            .unwrap_or(DEFAULT_GOAL_JUDGE_TIMEOUT_SECS),
        reasoning_effort,
        max_tokens: cfg.max_tokens.unwrap_or(DEFAULT_GOAL_JUDGE_MAX_TOKENS),
    }))
}

/// Production judge seams over per-profile judge transports.
/// The transport is rebuilt on every call — deliberately not
/// cached: the watcher runs on a 5 s cadence and construction is
/// config-file reads only, so a profile that writes (or rotates)
/// its `.env` key, endpoint, or aux judge config is picked up on
/// the next cycle instead of being pinned to a stale transport —
/// or to a cached `None` miss — until daemon restart. Sync seams
/// build a current-thread runtime per call (the watcher cycle
/// runs on the blocking pool).
pub struct ProductionGoalJudge {
    /// Process env captured once at daemon startup; each
    /// profile's judge resolves against it (never process env
    /// mutation, so one profile's keys cannot shadow another's).
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
}

impl ProductionGoalJudge {
    pub fn new() -> Self {
        Self::new_with_env_snapshot(Arc::new(
            hermes_agent::turn_factory::ProcessEnvSnapshot::capture(),
        ))
    }

    pub fn new_with_env_snapshot(
        env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) -> Self {
        Self { env_snapshot }
    }

    fn transport_for(&self, info: &ProfileInfo) -> Option<Arc<GoalJudgeTransport>> {
        // Rebuilt per call (see the struct docs): secrets are
        // re-read from the profile `.env` files against the
        // captured-once process env, so key/endpoint/model
        // rotation applies on the next watcher cycle and a
        // previously missing key does not stay a cached miss.
        let secrets = info.secrets(&self.env_snapshot);
        let chat_model = hermes_agent::turn_factory::resolve_chat_model(
            &info.home,
            info.python_root.as_deref(),
            &secrets,
        );
        make_goal_judge(&info.home, &chat_model, &secrets)
    }

    fn complete(
        &self,
        info: &ProfileInfo,
        system: &str,
        user: &str,
    ) -> Result<ParsedJudge, String> {
        let Some(judge) = self.transport_for(info) else {
            return Err("no goal judge is configured (auxiliary.goal_judge)".to_owned());
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("cannot build judge runtime: {e}"))?;
        let raw = runtime.block_on(judge.complete_text(system, user))?;
        Ok(hermes_goals::parse_judge_response(&raw))
    }

    pub fn goal_judge(
        &self,
        info: &ProfileInfo,
        state: &hermes_goals::GoalState,
        reply: &str,
        now: f64,
    ) -> Result<ParsedJudge, String> {
        let (system, user) = hermes_goals::build_goal_judge_prompts(
            &state.goal,
            reply,
            &state.subgoals,
            Some(&state.contract),
            now,
        );
        self.complete(info, &system, &user)
    }

    pub fn loop_judge(
        &self,
        info: &ProfileInfo,
        goal_text: &str,
        reply: &str,
        now: f64,
    ) -> Result<ParsedJudge, String> {
        let (system, user) =
            hermes_goals::build_goal_judge_prompts(goal_text, reply, &[], None, now);
        self.complete(info, &system, &user)
    }
}

impl Default for ProductionGoalJudge {
    fn default() -> Self {
        Self::new()
    }
}

/// Production gate runner: dispatches each gate through the
/// ungated core terminal registry (upstream runs gates with no
/// per-run approval — creation via `/goal gate add` is the
/// consent point; see `hermes_goals::gates` module docs). Any
/// inability to run fails closed as could-not-run, never a
/// fabricated pass. The terminal tool confines `workdir` under
/// the registry base (the profile home here).
pub struct ProductionGateRunner {
    info: ProfileInfo,
    /// Daemon-startup process-env snapshot: the gate registry's
    /// terminal-disable flag resolves through this profile's
    /// secrets (profile `.env` included), never live process env.
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
}

impl hermes_goals::GateRunner for ProductionGateRunner {
    fn run_gate(&self, gate: &hermes_goals::GoalGate, cwd: &Path) -> hermes_goals::GateOutcome {
        let fail = |tail: String| hermes_goals::GateOutcome {
            passed: false,
            exit_code: -1,
            output_tail: tail,
        };
        let secrets = self.info.secrets(&self.env_snapshot);
        let registry = match hermes_agent::turn_factory::build_core_tool_registry(
            &self.info.skills_roots(),
            &self.info.home,
            Some(&secrets),
        ) {
            Ok(registry) => registry,
            Err(e) => return fail(format!("[gate could not run: {e}]")),
        };
        let call = hermes_contracts::ToolCall {
            name: hermes_tools::TERMINAL_NAME.to_owned(),
            arguments: serde_json::json!({
                "command": gate.command,
                "timeout": gate.timeout_seconds,
                "workdir": cwd.to_string_lossy().into_owned(),
            }),
        };
        let runtime = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(runtime) => runtime,
            Err(e) => return fail(format!("[gate could not run: cannot build runtime: {e}]")),
        };
        let payload = match runtime.block_on(
            <hermes_tools::HermesToolRegistry as hermes_contracts::ToolRegistry>::dispatch(
                registry.as_ref(),
                call,
            ),
        ) {
            Ok(payload) => payload,
            Err(e) => return fail(format!("[gate could not run: {e}]")),
        };
        // Registry envelopes hoist object payloads under
        // `content` (success) or alongside `error`/`is_error`
        // (handler errors) — unwrap before reading fields.
        let inner = payload
            .get("content")
            .filter(|content| content.is_object())
            .cloned()
            .unwrap_or_else(|| payload.clone());
        if inner.get("exit_code").is_none() {
            if let Some(message) = payload.get("error").and_then(serde_json::Value::as_str) {
                return fail(format!("[gate could not run: {message}]"));
            }
            return fail("[gate could not run: terminal returned no exit code]".to_owned());
        }
        let output = inner
            .get("output")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned();
        let error = inner
            .get("error")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let exit_code = inner
            .get("exit_code")
            .and_then(serde_json::Value::as_i64)
            .unwrap_or(-1);
        if exit_code == 124 {
            // Terminal foreground timeout payload (upstream maps
            // TimeoutExpired to exit -1 with the timeout note).
            return hermes_goals::GateOutcome {
                passed: false,
                exit_code: -1,
                output_tail: format!("{output}\n[gate timed out after {}s]", gate.timeout_seconds),
            };
        }
        if let Some(error) = &error
            && exit_code == 126
        {
            return fail(format!("[gate could not run: {error}]"));
        }
        let tail = match &error {
            Some(error) if !output.is_empty() => format!("{output}\n{error}"),
            Some(error) => error.clone(),
            None => output,
        };
        hermes_goals::GateOutcome {
            passed: exit_code == 0 && error.is_none(),
            exit_code,
            output_tail: tail,
        }
    }
}

/// Production gate factory (one runner per profile context),
/// capturing the process env at factory construction.
pub fn production_gate_factory() -> Arc<GateRunnerFactory> {
    production_gate_factory_with_env_snapshot(Arc::new(
        hermes_agent::turn_factory::ProcessEnvSnapshot::capture(),
    ))
}

/// Production gate factory over a caller-captured process-env
/// snapshot (daemon startup shares one capture across drivers).
pub fn production_gate_factory_with_env_snapshot(
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
) -> Arc<GateRunnerFactory> {
    Arc::new(
        move |info: &ProfileInfo| -> Arc<dyn hermes_goals::GateRunner> {
            Arc::new(ProductionGateRunner {
                info: info.clone(),
                env_snapshot: env_snapshot.clone(),
            })
        },
    )
}

/// Production store factory: the profile's own `state.db`
/// through the goals `state_meta` adapter.
pub fn production_store_factory() -> Arc<GoalsStoreFactory<StateMetaHolder>> {
    Arc::new(|info: &ProfileInfo| -> Result<StateMetaHolder, String> {
        hermes_store::StoreHolder::open_own_db(&info.home.join("state.db"))
            .map(|holder| StateMetaHolder::new(Arc::new(holder)))
            .map_err(|e| e.to_string())
    })
}

/// One watcher cycle's accounting.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WatcherCycleReport {
    pub profiles_ticked: Vec<String>,
    pub goal_turns: i64,
    pub loops_driven: i64,
}

/// `TurnFn` adapter over the watcher's turn port for `run_loop`.
struct LoopTurnAdapter {
    port: Arc<dyn GoalsTurnPort>,
    info: ProfileInfo,
    session_id: String,
    /// The cycle's shared `state.db` holder (see
    /// `GoalsWatcher::holder_of`); loop turns run on it too.
    store: Option<Arc<hermes_store::StoreHolder>>,
}

impl hermes_goals::TurnFn for LoopTurnAdapter {
    fn run_turn(&self, prompt: &str) -> Result<String, String> {
        self.port.run_turn_with_store(
            &self.info,
            &self.session_id,
            "loop",
            prompt,
            self.store.clone(),
        )
    }
}

/// Become the process that continues this conversation's goal and loop.
/// `None` while a chat that has it open does.
fn claim_goal_driver(
    info: &ProfileInfo,
    holder: &hermes_store::StoreHolder,
    session_id: &str,
) -> Option<hermes_store::GoalDriverClaim> {
    let sid = hermes_contracts::SessionId::new(session_id.to_owned());
    holder.claim_goal_driver(&sid).unwrap_or_else(|error| {
        eprintln!(
            "hermes-agent gateway: goals: profile {} session {session_id} skipped this cycle: {error}",
            info.name
        );
        None
    })
}

/// The 5 s goals/loop watcher over every profile under one
/// effective root. Generic over the `state_meta` store so tests
/// drive the real cycle over a TempDir own-profile `state.db`.
pub struct GoalsWatcher<S: StateMetaStore + Clone + 'static> {
    root: PathBuf,
    python_root: Option<PathBuf>,
    store_factory: Arc<GoalsStoreFactory<S>>,
    /// Extracts the cycle store's shared `StoreHolder` (the same
    /// holder the store wraps) so goal/loop turns run on it via
    /// `run_turn_with_store` instead of opening a second holder
    /// against the writer lock this cycle already holds.
    /// `None` for seams whose turns never open `state.db`.
    holder_of: Arc<SharedHolderExtractor<S>>,
    turn_port: Arc<dyn GoalsTurnPort>,
    judge: Arc<GoalsJudgeSeam>,
    loop_judge: Arc<LoopJudgeSeam>,
    gate_factory: Arc<GateRunnerFactory>,
    warned: HashSet<PathBuf>,
    session_warned: HashSet<String>,
}

impl GoalsWatcher<StateMetaHolder> {
    /// Production watcher (real turns/judge/gates, own-profile
    /// `state.db` stores), capturing the process env at
    /// construction.
    pub fn production(root: PathBuf, python_root: Option<PathBuf>) -> Self {
        Self::production_with_env_snapshot(
            root,
            python_root,
            Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
        )
    }

    /// Production watcher over a process-env snapshot captured
    /// once by the caller (daemon startup, shared across the
    /// turn port and the judge).
    pub fn production_with_env_snapshot(
        root: PathBuf,
        python_root: Option<PathBuf>,
        env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) -> Self {
        let judge = Arc::new(ProductionGoalJudge::new_with_env_snapshot(
            env_snapshot.clone(),
        ));
        let goal_judge = judge.clone();
        let loop_judge = judge.clone();
        GoalsWatcher {
            root,
            python_root,
            store_factory: production_store_factory(),
            // Production turns share the cycle's holder: the
            // watcher holds state.db's writer lock across the
            // cycle, so a turn opening its own holder would wait
            // out the 20 s lock patience and fail every turn.
            holder_of: Arc::new(|store: &StateMetaHolder| Some(store.holder().clone())),
            turn_port: Arc::new(ProductionGoalsTurnPort::new(env_snapshot.clone())),
            judge: Arc::new(move |info, state, reply, now| {
                goal_judge.goal_judge(info, state, reply, now)
            }),
            loop_judge: Arc::new(move |info, goal, reply, now| {
                loop_judge.loop_judge(info, goal, reply, now)
            }),
            gate_factory: production_gate_factory_with_env_snapshot(env_snapshot),
            warned: HashSet::new(),
            session_warned: HashSet::new(),
        }
    }
}

impl<S: StateMetaStore + Clone + 'static> GoalsWatcher<S> {
    /// Watcher over injected seams (tests).
    #[allow(clippy::too_many_arguments)]
    pub fn with_seams(
        root: PathBuf,
        python_root: Option<PathBuf>,
        store_factory: Arc<GoalsStoreFactory<S>>,
        turn_port: Arc<dyn GoalsTurnPort>,
        judge: Arc<GoalsJudgeSeam>,
        loop_judge: Arc<LoopJudgeSeam>,
        gate_factory: Arc<GateRunnerFactory>,
    ) -> Self {
        Self {
            root,
            python_root,
            store_factory,
            // Injected seams share no holder by default; a seam
            // whose turns open state.db must supply an extractor
            // (or be built as production) so its turns run on the
            // cycle holder instead of contending for the lock.
            holder_of: Arc::new(|_| None),
            turn_port,
            judge,
            loop_judge,
            gate_factory,
            warned: HashSet::new(),
            session_warned: HashSet::new(),
        }
    }

    fn warn_once(&mut self, home: &Path, message: &str) {
        if self.warned.insert(home.to_path_buf()) {
            eprintln!(
                "hermes-agent gateway: warning: goals watcher: profile {} skipped: {}",
                home.display(),
                message
            );
        }
    }

    fn warn_session_once(&mut self, info: &ProfileInfo, session_id: &str, message: &str) {
        let key = format!("{}:{session_id}", info.home.display());
        if self.session_warned.insert(key) {
            eprintln!(
                "hermes-agent gateway: warning: goals watcher: profile {} session {} skipped: {}",
                info.name, session_id, message
            );
        }
    }

    /// Session ids with a `<prefix>…` row, sorted by key.
    fn session_ids<S2: StateMetaStore>(store: &S2, prefix: &str) -> Vec<String> {
        match store.list_meta_prefix(prefix) {
            Ok(rows) => rows
                .into_iter()
                .filter_map(|(key, _)| key.strip_prefix(prefix).map(str::to_owned))
                .filter(|sid| !sid.trim().is_empty())
                .collect(),
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: goals watcher: cannot list {prefix} rows: {error}"
                );
                Vec::new()
            }
        }
    }

    /// Drive one session's goal until it stops continuing;
    /// returns real turns run this cycle (0 when parked/busy).
    ///
    /// The pending prompt carries the goal generation captured
    /// when the prompt was queued: a chained continuation whose
    /// goal was replaced between iterations is dropped (logged)
    /// instead of executing against the new goal, and the fenced
    /// evaluation settles only against the carried generation.
    fn drive_goal(
        &self,
        info: &ProfileInfo,
        goals: &hermes_goals::GoalStore<S>,
        gate_runner: &dyn hermes_goals::GateRunner,
        session_id: &str,
        now: f64,
        shared_holder: Option<Arc<hermes_store::StoreHolder>>,
    ) -> i64 {
        let mut pending: Option<(String, hermes_goals::GoalGeneration)> = None;
        let mut turns: i64 = 0;
        let mut driver = None;
        loop {
            let state = match goals.get_goal(session_id) {
                Ok(Some(state)) => state,
                Ok(None) => return turns,
                Err(error) => {
                    eprintln!(
                        "hermes-agent gateway: goals: profile {} session {} cannot load goal: {error}",
                        info.name, session_id
                    );
                    return turns;
                }
            };
            if !state.is_active() {
                return turns;
            }
            if driver.is_none()
                && let Some(holder) = &shared_holder
            {
                driver = claim_goal_driver(info, holder, session_id);
                if driver.is_none() {
                    return turns;
                }
                // Another driver may have moved the goal on before
                // this claim.
                continue;
            }
            // Stale queued prompt: its goal incarnation is gone.
            // Drop it and recompute from the fresh goal below
            // rather than executing an old prompt on a new goal.
            if let Some((_, queued_generation)) = &pending
                && *queued_generation != state.generation()
            {
                eprintln!(
                    "hermes-agent gateway: goals: profile {} session {} skipping stale continuation queued for a replaced goal; recomputing from the current goal",
                    info.name, session_id
                );
                pending = None;
            }
            if pending.is_none() {
                if state.turns_used >= state.max_turns {
                    // Generation-fenced exhausted-budget pause: a
                    // goal replaced since this read is never
                    // paused by the stale incarnation's driver.
                    let generation = state.generation();
                    match goals.pause_goal_fenced(
                        session_id,
                        &format!(
                            "turn budget exhausted ({}/{})",
                            state.turns_used, state.max_turns
                        ),
                        now,
                        &generation,
                    ) {
                        Ok(_) => eprintln!(
                            "hermes-agent gateway: goals: profile {} session {} paused: turn budget exhausted ({}/{})",
                            info.name, session_id, state.turns_used, state.max_turns
                        ),
                        Err(error) => eprintln!(
                            "hermes-agent gateway: goals: profile {} session {} cannot pause exhausted goal: {error}",
                            info.name, session_id
                        ),
                    }
                    return turns;
                }
                if state.has_wait_barrier() {
                    match goals.is_waiting(
                        session_id,
                        now,
                        pid_alive_probe,
                        &NeverWaitingProbe,
                        || 0,
                    ) {
                        Ok(true) => return turns,
                        Ok(false) => {}
                        Err(error) => {
                            eprintln!(
                                "hermes-agent gateway: goals: profile {} session {} cannot check wait barrier: {error}",
                                info.name, session_id
                            );
                            return turns;
                        }
                    }
                }
                // Capture the generation WITH the prompt, at
                // queue time — never from a later re-read.
                pending =
                    next_continuation_prompt(&state).map(|prompt| (prompt, state.generation()));
            }
            let Some((prompt, generation)) = pending.take() else {
                return turns;
            };
            // No fake firing: evaluation below only ever sees a
            // reply a real turn seam actually returned. The turn
            // runs on the cycle's shared holder (this cycle holds
            // state.db's writer lock; a second open would wait
            // out the lock patience and fail).
            let reply = match self.turn_port.run_turn_with_store(
                info,
                session_id,
                "goal",
                &prompt,
                shared_holder.clone(),
            ) {
                Ok(reply) => reply,
                Err(error) => {
                    eprintln!(
                        "hermes-agent gateway: goals: profile {} session {} continuation turn failed: {}; goal left unchanged, retrying next cycle",
                        info.name, session_id, error
                    );
                    return turns;
                }
            };
            turns += 1;
            let judge = |state: &hermes_goals::GoalState, reply: &str| {
                (self.judge)(info, state, reply, now)
            };
            let effect = evaluate_after_turn_fenced(
                goals,
                session_id,
                &reply,
                now,
                &judge,
                gate_runner,
                Some(&info.home),
                None,
                &NeverWaitingProbe,
                &|pid: i64| pid_alive_probe(pid),
                &generation,
            );
            for line in &effect.lines {
                eprintln!(
                    "hermes-agent gateway: goals: profile={} session={} {line}",
                    info.name, session_id
                );
            }
            // The chained prompt belongs to the same incarnation
            // the fenced evaluation just settled (bump/record do
            // not change the generation), so it carries the same
            // captured generation forward.
            pending = effect.enqueue.map(|prompt| (prompt, generation.clone()));
            if pending.is_none() {
                return turns;
            }
        }
    }

    /// One cycle at `now` (epoch seconds): goals first, then
    /// due loops for sessions no goal drove this cycle.
    pub fn tick_cycle_at(&mut self, now: f64) -> WatcherCycleReport {
        let mut report = WatcherCycleReport::default();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            if !info.home.join("state.db").exists() {
                continue;
            }
            if let Err(error) = self.turn_port.preflight(&info) {
                self.warn_once(&info.home, &error);
                continue;
            }
            let store = match (self.store_factory)(&info) {
                Ok(store) => store,
                Err(error) => {
                    self.warn_once(&info.home, &error);
                    continue;
                }
            };
            let goals = hermes_goals::GoalStore::new(store.clone());
            let loops = LoopStore::new(store.clone());
            // Same holder the stores above wrap: goal/loop turns
            // in this cycle run on it (no second writer-lock open).
            let shared_holder = (self.holder_of)(&store);
            let gate_runner = (self.gate_factory)(&info);
            let mut handled: HashSet<String> = HashSet::new();
            for session_id in Self::session_ids(&store, GOAL_KEY_PREFIX) {
                let ran = self.drive_goal(
                    &info,
                    &goals,
                    gate_runner.as_ref(),
                    &session_id,
                    now,
                    shared_holder.clone(),
                );
                report.goal_turns += ran;
                if ran > 0 {
                    handled.insert(session_id);
                }
            }
            for session_id in Self::session_ids(&store, LOOP_KEY_PREFIX) {
                if handled.contains(&session_id) {
                    // An active goal owns this session's idle
                    // boundary this cycle (upstream deferral).
                    continue;
                }
                let mut _driver = None;
                if let Some(holder) = &shared_holder {
                    match loops.is_due(&session_id, now) {
                        Ok(false) => continue,
                        Ok(true) => {
                            _driver = claim_goal_driver(&info, holder, &session_id);
                            if _driver.is_none() {
                                continue;
                            }
                        }
                        // `run_loop` reports the unreadable row.
                        Err(_) => {}
                    }
                }
                let turn_fn = LoopTurnAdapter {
                    port: self.turn_port.clone(),
                    info: info.clone(),
                    session_id: session_id.clone(),
                    store: shared_holder.clone(),
                };
                let loop_judge =
                    |goal: &str, reply: &str| (self.loop_judge)(&info, goal, reply, now);
                let probe_goals = goals.clone();
                let probe_session = session_id.clone();
                let goal_probe = move || {
                    probe_goals
                        .get_goal(&probe_session)
                        .ok()
                        .flatten()
                        .map(|goal| goal.status)
                };
                let clock = || now;
                let cfg = hermes_goals::RunConfig {
                    max_driven_ticks: GOALS_WATCHER_MAX_DRIVEN_TICKS_PER_CYCLE,
                    ..Default::default()
                };
                match run_loop(
                    &loops,
                    &session_id,
                    &turn_fn,
                    Some(&loop_judge),
                    Some(&goal_probe),
                    &clock,
                    &cfg,
                ) {
                    Ok(outcome) => {
                        report.loops_driven += outcome.ticks_driven;
                        if outcome.ticks_driven > 0 {
                            eprintln!(
                                "hermes-agent gateway: goals: profile={} session={} loop driven ticks={} stop={:?}",
                                info.name, session_id, outcome.ticks_driven, outcome.stop
                            );
                        }
                    }
                    Err(error) => {
                        self.warn_session_once(&info, &session_id, &error.to_string());
                    }
                }
            }
            report.profiles_ticked.push(info.name.clone());
        }
        report
    }

    /// Watch forever on the 5 s cadence until shutdown flips.
    /// Each cycle runs on the blocking pool (sync turn/judge/gate
    /// seams); aborting this task at shutdown does not cancel an
    /// in-flight blocking cycle — its turn settles through the
    /// stores and the process exit reaps the thread.
    pub async fn run(self, mut shutdown_rx: ShutdownReceiver) {
        let watcher = Arc::new(Mutex::new(self));
        loop {
            let shared = watcher.clone();
            let now = hermes_agent::turn_factory::now_unix_secs() as f64;
            let _ = tokio::task::spawn_blocking(move || {
                let mut watcher = shared.lock().unwrap_or_else(|poison| poison.into_inner());
                watcher.tick_cycle_at(now);
            })
            .await;
            tokio::select! {
                _ = shutdown_rx.wait_for(|v| *v) => break,
                _ = tokio::time::sleep(Duration::from_secs(GOALS_WATCHER_INTERVAL_SECS)) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_goals::{GoalStatus, JudgeVerdict, LoopCadence, LoopDefinition};
    use std::collections::VecDeque;

    #[derive(Clone, Default)]
    struct FakeTurnPort {
        prompts: Arc<Mutex<Vec<String>>>,
        sources: Arc<Mutex<Vec<String>>>,
        fail: bool,
        counter: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl GoalsTurnPort for FakeTurnPort {
        fn run_turn(
            &self,
            _info: &ProfileInfo,
            _session_id: &str,
            source: &str,
            prompt: &str,
        ) -> Result<String, String> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            self.sources.lock().unwrap().push(source.to_owned());
            if self.fail {
                return Err("turn exploded".to_owned());
            }
            let n = self
                .counter
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            Ok(format!("reply-{n}"))
        }
    }

    struct FakeGateRunner;

    impl hermes_goals::GateRunner for FakeGateRunner {
        fn run_gate(
            &self,
            _gate: &hermes_goals::GoalGate,
            _cwd: &Path,
        ) -> hermes_goals::GateOutcome {
            hermes_goals::GateOutcome {
                passed: true,
                exit_code: 0,
                output_tail: "ok".into(),
            }
        }
    }

    fn fake_gate_factory() -> Arc<GateRunnerFactory> {
        Arc::new(|_info: &ProfileInfo| -> Arc<dyn hermes_goals::GateRunner> {
            Arc::new(FakeGateRunner)
        })
    }

    fn scripted_judge(
        script: Vec<Result<JudgeVerdict, String>>,
        seen: Arc<Mutex<Vec<String>>>,
    ) -> Arc<GoalsJudgeSeam> {
        let queue = Arc::new(Mutex::new(VecDeque::from(script)));
        Arc::new(move |_info, _state, reply, _now| {
            seen.lock().unwrap().push(reply.to_owned());
            match queue.lock().unwrap().pop_front() {
                Some(Ok(verdict)) => Ok(ParsedJudge {
                    verdict,
                    reason: "scripted".into(),
                    parse_failed: false,
                }),
                Some(Err(error)) => Err(error),
                None => Err("script exhausted".to_owned()),
            }
        })
    }

    fn watcher(
        root: PathBuf,
        turn: FakeTurnPort,
        judge: Arc<GoalsJudgeSeam>,
    ) -> GoalsWatcher<StateMetaHolder> {
        let loop_verdicts = Arc::new(Mutex::new(Vec::new()));
        let loop_seen = loop_verdicts.clone();
        GoalsWatcher::with_seams(
            root,
            None,
            production_store_factory(),
            Arc::new(turn),
            judge,
            Arc::new(move |_info, _goal, reply, _now| {
                loop_seen.lock().unwrap().push(reply.to_owned());
                Ok(ParsedJudge {
                    verdict: JudgeVerdict::Continue,
                    reason: "loop scripted".into(),
                    parse_failed: false,
                })
            }),
            fake_gate_factory(),
        )
    }

    fn seed_goal(root: &Path, session: &str, text: &str, max_turns: i64) {
        let holder =
            hermes_store::StoreHolder::open_own_db(&root.join("state.db")).expect("holder");
        let goals = hermes_goals::GoalStore::new(StateMetaHolder::new(Arc::new(holder)));
        goals.create_goal(session, text, max_turns, 10.0).unwrap();
    }

    fn load_goal(root: &Path, session: &str) -> hermes_goals::GoalState {
        let holder =
            hermes_store::StoreHolder::open_own_db(&root.join("state.db")).expect("holder");
        hermes_goals::GoalStore::new(StateMetaHolder::new(Arc::new(holder)))
            .get_goal(session)
            .unwrap()
            .expect("goal exists")
    }

    #[test]
    fn goal_continues_only_after_real_turns_and_stops_on_done() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        let turn = FakeTurnPort::default();
        let prompts = turn.prompts.clone();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(
            vec![Ok(JudgeVerdict::Continue), Ok(JudgeVerdict::Done)],
            judged.clone(),
        );
        let mut watcher = watcher(root.clone(), turn, judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.goal_turns, 2, "{report:?}");
        assert_eq!(report.profiles_ticked, vec!["default".to_owned()]);
        let prompts = prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        assert!(prompts[0].contains("ship it"), "{}", prompts[0]);
        assert!(
            prompts[1].contains("ship it"),
            "continuation chained: {}",
            prompts[1]
        );
        assert_eq!(
            judged.lock().unwrap().as_slice(),
            &["reply-1".to_owned(), "reply-2".to_owned()],
            "judge only ever grades real turn replies"
        );
        let state = load_goal(&root, "sess1");
        assert_eq!(state.status, GoalStatus::Done);
        assert_eq!(state.turns_used, 2);
    }

    #[test]
    fn turn_error_burns_no_budget_and_never_reaches_judge() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        let turn = FakeTurnPort {
            fail: true,
            ..Default::default()
        };
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![Ok(JudgeVerdict::Done)], judged.clone());
        let mut watcher = watcher(root.clone(), turn, judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.goal_turns, 0);
        assert!(judged.lock().unwrap().is_empty(), "judge never called");
        let state = load_goal(&root, "sess1");
        assert_eq!(state.status, GoalStatus::Active);
        assert_eq!(state.turns_used, 0, "no fake firing");
    }

    #[test]
    fn judge_errors_park_goal_at_transport_cap() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        let turn = FakeTurnPort::default();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(
            vec![
                Err("judge down".into()),
                Err("judge down".into()),
                Err("judge down".into()),
                Err("judge down".into()),
                Err("judge down".into()),
            ],
            judged.clone(),
        );
        let mut watcher = watcher(root.clone(), turn, judge);
        for cycle in 0..4 {
            watcher.tick_cycle_at(100.0 + cycle as f64);
            let state = load_goal(&root, "sess1");
            assert_eq!(state.status, GoalStatus::Active, "cycle {cycle}");
            assert_eq!(state.consecutive_transport_failures, cycle + 1);
        }
        watcher.tick_cycle_at(200.0);
        let state = load_goal(&root, "sess1");
        assert_eq!(state.status, GoalStatus::Paused, "cap parks honestly");
        assert!(
            state
                .paused_reason
                .as_deref()
                .unwrap_or_default()
                .contains("unreachable"),
            "{:?}",
            state.paused_reason
        );
        assert_eq!(state.turns_used, 5);
    }

    #[test]
    fn due_loop_drives_once_per_cycle_through_run_loop() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(&root).unwrap();
        {
            let holder = hermes_store::StoreHolder::open_own_db(&root.join("state.db")).unwrap();
            let loops = LoopStore::new(StateMetaHolder::new(Arc::new(holder)));
            loops
                .set_loop(
                    "sess-loop",
                    &LoopDefinition::new("check ci", LoopCadence::IntervalSeconds(30.0)),
                    0.0,
                )
                .unwrap();
        }
        let turn = FakeTurnPort::default();
        let prompts = turn.prompts.clone();
        let sources = turn.sources.clone();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![], judged);
        let mut watcher = watcher(root.clone(), turn, judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.loops_driven, 1, "{report:?}");
        assert_eq!(prompts.lock().unwrap().len(), 1);
        assert_eq!(sources.lock().unwrap().as_slice(), &["loop".to_owned()]);
        // Same instant again: not due until the interval passes.
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.loops_driven, 0);
        let holder = hermes_store::StoreHolder::open_own_db(&root.join("state.db")).unwrap();
        let state = LoopStore::new(StateMetaHolder::new(Arc::new(holder)))
            .get_loop("sess-loop")
            .unwrap()
            .unwrap();
        assert_eq!(state.ticks_fired, 1);
    }

    /// Production-shaped turn seam: like `run_unattended_turn`, it
    /// uses `state.db` through the holder it is handed (seed the
    /// session, append the prompt, load it back) and never opens
    /// a second holder. The plain `run_turn` path refuses, so a
    /// watcher that fails to share the cycle holder fails loudly
    /// here instead of silently contending for the writer lock.
    #[derive(Clone, Default)]
    struct SharedHolderTurnPort {
        holder_paths: Arc<Mutex<Vec<PathBuf>>>,
        prompts: Arc<Mutex<Vec<String>>>,
        bare_calls: Arc<std::sync::atomic::AtomicUsize>,
        counter: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl GoalsTurnPort for SharedHolderTurnPort {
        fn run_turn(
            &self,
            _info: &ProfileInfo,
            _session_id: &str,
            _source: &str,
            _prompt: &str,
        ) -> Result<String, String> {
            self.bare_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err("production-shaped seam must receive the cycle holder".to_owned())
        }

        fn run_turn_with_store(
            &self,
            _info: &ProfileInfo,
            session_id: &str,
            source: &str,
            prompt: &str,
            store: Option<Arc<hermes_store::StoreHolder>>,
        ) -> Result<String, String> {
            use hermes_contracts::SessionPort;
            let holder = store.ok_or("watcher passed no shared holder")?;
            self.holder_paths
                .lock()
                .unwrap()
                .push(holder.path().to_path_buf());
            self.prompts.lock().unwrap().push(prompt.to_owned());
            let sid = hermes_contracts::SessionId::new(session_id.to_owned());
            let prompt = prompt.to_owned();
            let source = source.to_owned();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("cannot build turn runtime: {e}"))?;
            runtime.block_on(async {
                holder
                    .ensure_session(hermes_contracts::EnsureSessionRequest {
                        session_id: sid.clone(),
                        source,
                        parent_session_id: None,
                        model: None,
                        user_id: None,
                        session_key: None,
                    })
                    .await
                    .map_err(|e| e.to_string())?;
                holder
                    .append_messages(hermes_contracts::AppendMessagesRequest {
                        session_id: sid.clone(),
                        messages: vec![hermes_contracts::MessageRecord {
                            role: "user".to_owned(),
                            content: Some(prompt),
                            tool_name: None,
                            tool_calls: None,
                            tool_call_id: None,
                            timestamp: 0.0,
                            message_uid: None,
                        }],
                    })
                    .await
                    .map_err(|e| e.to_string())?;
                let messages = holder
                    .load_messages(&sid)
                    .await
                    .map_err(|e| e.to_string())?;
                if messages.is_empty() {
                    return Err("turn wrote no messages through the shared holder".to_owned());
                }
                Ok(())
            })?;
            let n = self
                .counter
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            Ok(format!("reply-{n}"))
        }
    }

    fn sharing_watcher(
        root: PathBuf,
        turn: SharedHolderTurnPort,
        judge: Arc<GoalsJudgeSeam>,
    ) -> GoalsWatcher<StateMetaHolder> {
        let mut watcher = GoalsWatcher::with_seams(
            root,
            None,
            production_store_factory(),
            Arc::new(turn),
            judge,
            Arc::new(|_info, _goal, _reply, _now| {
                Ok(ParsedJudge {
                    verdict: JudgeVerdict::Done,
                    reason: "loop scripted".into(),
                    parse_failed: false,
                })
            }),
            fake_gate_factory(),
        );
        watcher.holder_of = Arc::new(|store: &StateMetaHolder| Some(store.holder().clone()));
        watcher
    }

    #[test]
    fn due_loop_turn_runs_end_to_end_on_shared_cycle_holder() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(&root).unwrap();
        {
            let holder = hermes_store::StoreHolder::open_own_db(&root.join("state.db")).unwrap();
            let loops = LoopStore::new(StateMetaHolder::new(Arc::new(holder)));
            loops
                .set_loop(
                    "sess-loop",
                    &LoopDefinition::new("check ci", LoopCadence::IntervalSeconds(30.0)),
                    0.0,
                )
                .unwrap();
        }
        let turn = SharedHolderTurnPort::default();
        let holder_paths = turn.holder_paths.clone();
        let bare_calls = turn.bare_calls.clone();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let mut watcher = sharing_watcher(root.clone(), turn, scripted_judge(vec![], judged));
        // The watcher holds state.db's writer lock for the whole
        // cycle; the turn must complete on the shared holder, not
        // contend for a second open (20 s patience, then failure).
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.loops_driven, 1, "{report:?}");
        assert_eq!(
            bare_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "turn never ran down the holder-less path"
        );
        assert_eq!(
            holder_paths.lock().unwrap().as_slice(),
            &[root.join("state.db")],
            "turn ran on the cycle store's own holder"
        );
        let holder = hermes_store::StoreHolder::open_own_db(&root.join("state.db")).unwrap();
        let state = LoopStore::new(StateMetaHolder::new(Arc::new(holder)))
            .get_loop("sess-loop")
            .unwrap()
            .unwrap();
        assert_eq!(state.ticks_fired, 1);
    }

    #[test]
    fn goal_turn_runs_on_shared_cycle_holder() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        let turn = SharedHolderTurnPort::default();
        let holder_paths = turn.holder_paths.clone();
        let bare_calls = turn.bare_calls.clone();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![Ok(JudgeVerdict::Done)], judged);
        let mut watcher = sharing_watcher(root.clone(), turn, judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.goal_turns, 1, "{report:?}");
        assert_eq!(
            bare_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "goal turn never ran down the holder-less path"
        );
        assert_eq!(
            holder_paths.lock().unwrap().as_slice(),
            &[root.join("state.db")],
            "goal turn ran on the cycle store's own holder"
        );
        assert_eq!(load_goal(&root, "sess1").status, GoalStatus::Done);
    }

    #[test]
    fn an_open_chat_keeps_its_goal_and_loop() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        let drivers = {
            let holder =
                Arc::new(hermes_store::StoreHolder::open_own_db(&root.join("state.db")).unwrap());
            LoopStore::new(StateMetaHolder::new(holder.clone()))
                .set_loop(
                    "sess-loop",
                    &LoopDefinition::new("check ci", LoopCadence::IntervalSeconds(30.0)),
                    0.0,
                )
                .unwrap();
            ["sess1", "sess-loop"].map(|id| {
                holder
                    .claim_goal_driver(&hermes_contracts::SessionId::new(id))
                    .unwrap()
                    .expect("no other driver")
            })
        };
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![Ok(JudgeVerdict::Done)], judged);
        let mut watcher = sharing_watcher(root.clone(), SharedHolderTurnPort::default(), judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!((report.goal_turns, report.loops_driven), (0, 0));

        drop(drivers);
        let report = watcher.tick_cycle_at(105.0);
        assert_eq!((report.goal_turns, report.loops_driven), (1, 1));
        assert_eq!(load_goal(&root, "sess1").status, GoalStatus::Done);
    }

    #[test]
    fn active_goal_defers_loop_for_same_session() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        {
            let holder = hermes_store::StoreHolder::open_own_db(&root.join("state.db")).unwrap();
            let loops = LoopStore::new(StateMetaHolder::new(Arc::new(holder)));
            loops
                .set_loop(
                    "sess1",
                    &LoopDefinition::new("check ci", LoopCadence::IntervalSeconds(30.0)),
                    0.0,
                )
                .unwrap();
        }
        let turn = FakeTurnPort::default();
        let sources = turn.sources.clone();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![Ok(JudgeVerdict::Done)], judged);
        let mut watcher = watcher(root.clone(), turn, judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.goal_turns, 1);
        assert_eq!(report.loops_driven, 0, "goal owns the idle boundary");
        assert_eq!(sources.lock().unwrap().as_slice(), &["goal".to_owned()]);
    }

    #[test]
    fn corrupt_store_skips_only_that_profile() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        seed_goal(&root, "sess1", "ship it", 20);
        let bad_home = root.join("profiles").join("bad");
        std::fs::create_dir_all(&bad_home).unwrap();
        std::fs::write(bad_home.join("state.db"), b"not a sqlite database").unwrap();
        let turn = FakeTurnPort::default();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![Ok(JudgeVerdict::Done)], judged);
        let mut watcher = watcher(root.clone(), turn, judge);
        let report = watcher.tick_cycle_at(100.0);
        assert_eq!(report.profiles_ticked, vec!["default".to_owned()]);
        assert_eq!(load_goal(&root, "sess1").status, GoalStatus::Done);
    }

    #[test]
    fn profile_without_state_db_is_skipped_silently() {
        let dir = tempfile::tempdir().unwrap();
        let turn = FakeTurnPort::default();
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let mut watcher = watcher(
            dir.path().to_path_buf(),
            turn,
            scripted_judge(vec![], judged),
        );
        let report = watcher.tick_cycle_at(100.0);
        assert!(report.profiles_ticked.is_empty(), "{report:?}");
        assert_eq!(report.goal_turns, 0);
    }

    #[test]
    fn aux_goal_judge_config_parses_and_bogus_provider_builds_nothing() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "auxiliary:\n  goal_judge:\n    provider: bogus\n    model: judge-model\n    max_tokens: 2048\n    timeout: 12.5\n",
        )
        .unwrap();
        let cfg = config_aux_goal_judge_at(dir.path());
        assert_eq!(cfg.provider, "bogus");
        assert_eq!(cfg.model, "judge-model");
        assert_eq!(cfg.max_tokens, Some(2048));
        assert_eq!(config_aux_timeout_at(dir.path(), "goal_judge"), Some(12.5));
        let secrets = hermes_agent::turn_factory::ProfileSecrets::load(
            &hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars(std::iter::empty::<(
                &str,
                &str,
            )>()),
            dir.path(),
            None,
        );
        assert!(
            make_goal_judge(dir.path(), "chat-model", &secrets).is_none(),
            "unknown provider builds no judge (never fake)"
        );
    }

    #[test]
    fn goal_judge_miss_is_not_cached_until_restart() {
        // Regression: the judge cache pinned a `None` miss (no key
        // yet) per profile until daemon restart, so writing the
        // profile `.env` key later never enabled judging. The
        // transport now rebuilds per call (per watcher cycle):
        // a miss followed by a written key resolves on the next
        // call.
        let dir = tempfile::tempdir().unwrap();
        let info = ProfileInfo {
            name: "default".to_owned(),
            home: dir.path().to_path_buf(),
            root: dir.path().to_path_buf(),
            python_root: None,
        };
        let judge = ProductionGoalJudge::new_with_env_snapshot(Arc::new(
            hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars(std::iter::empty::<(
                &str,
                &str,
            )>()),
        ));
        assert!(
            judge.transport_for(&info).is_none(),
            "no key anywhere: no judge (never fake)"
        );
        std::fs::write(dir.path().join(".env"), "OPENAI_API_KEY=late-key\n").unwrap();
        assert!(
            judge.transport_for(&info).is_some(),
            "key written after the miss must resolve on the next cycle"
        );
    }

    /// Turn port that replaces the session goal mid-turn (the
    /// user re-sets /goal while a continuation turn runs).
    struct ReplacingTurnPort {
        prompts: Arc<Mutex<Vec<String>>>,
        store: hermes_goals::store::InMemoryStateMetaStore,
        replaced: Arc<std::sync::atomic::AtomicBool>,
    }

    impl GoalsTurnPort for ReplacingTurnPort {
        fn run_turn(
            &self,
            _info: &ProfileInfo,
            session_id: &str,
            _source: &str,
            prompt: &str,
        ) -> Result<String, String> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            if !self
                .replaced
                .swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                hermes_goals::GoalStore::new(self.store.clone())
                    .create_goal(session_id, "new goal", 20, 20.0)
                    .expect("mid-turn replacement lands");
            }
            Ok("reply".to_owned())
        }
    }

    #[test]
    fn mid_turn_replacement_never_settles_against_the_new_goal() {
        // The queued prompt carries the OLD generation; the
        // replacement landing mid-turn must refuse at the fenced
        // bump — the new goal keeps turns_used=0 and no chained
        // turn executes against it this cycle.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let store = hermes_goals::store::InMemoryStateMetaStore::new();
        let goals = hermes_goals::GoalStore::new(store.clone());
        goals.create_goal("sess1", "old goal", 20, 10.0).unwrap();
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let port = ReplacingTurnPort {
            prompts: prompts.clone(),
            store: store.clone(),
            replaced: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let judged: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let judge = scripted_judge(vec![Ok(JudgeVerdict::Continue)], judged.clone());
        let factory_store = store.clone();
        let watcher = GoalsWatcher::with_seams(
            root.clone(),
            None,
            Arc::new(move |_info: &ProfileInfo| Ok(factory_store.clone())),
            Arc::new(port),
            judge,
            Arc::new(|_info, _goal, _reply, _now| {
                Ok(ParsedJudge {
                    verdict: JudgeVerdict::Continue,
                    reason: "loop scripted".into(),
                    parse_failed: false,
                })
            }),
            fake_gate_factory(),
        );
        let info = ProfileInfo {
            name: "default".to_owned(),
            home: root.clone(),
            root: root.clone(),
            python_root: None,
        };
        let turns = watcher.drive_goal(&info, &goals, &FakeGateRunner, "sess1", 100.0, None);
        assert_eq!(turns, 1, "the old goal's turn ran exactly once");
        assert_eq!(
            prompts.lock().unwrap().len(),
            1,
            "no chained turn executed against the replacement"
        );
        assert!(
            prompts.lock().unwrap()[0].contains("old goal"),
            "the executed prompt was the old goal's"
        );
        let state = goals
            .get_goal("sess1")
            .unwrap()
            .expect("replacement exists");
        assert_eq!(state.goal, "new goal");
        assert_eq!(
            state.turns_used, 0,
            "replacement never absorbed the stale turn"
        );
        assert_eq!(state.status, hermes_goals::GoalStatus::Active);
        assert!(judged.lock().unwrap().is_empty(), "judge never called");
    }
}
