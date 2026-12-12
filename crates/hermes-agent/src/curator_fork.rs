//! Curator consolidation fork: the `auxiliary.curator` judge
//! builder plus the restricted agent turn that stages umbrella
//! drafts on disk (extracted from the CLI binary so the daemon
//! driver and the CLI `/curator run` stage share one runner).
//!
//! Bounds divergence from upstream Python is deliberate and kept:
//! upstream forks with `max_iterations=9999`
//! (`agent/curator.py::_run_llm_review`) and the auxiliary
//! plumbing's larger default timeout; this build keeps the Rust
//! bounds — [`CURATOR_FORK_MAX_ITERATIONS`] (25) iterations and
//! the [`DEFAULT_CURATOR_TIMEOUT_SECS`] (300 s)
//! `auxiliary.curator.timeout` default — rather than widening to
//! the Python values. The pre-run snapshot stays fail-closed in
//! the callers' compositions (the CLI and daemon abort before any
//! transition when it fails); this module itself never writes
//! outside its staging dir.
//!
//! Persistence: [`Agent::run_conversation`](crate::Agent::run_conversation)
//! always `ensure_session`s and appends the user row before the
//! first model call, so a fork over the profile store would seed
//! `curator-fork-<run-id>` session rows. Production callers pass
//! [`ephemeral_session_port`] instead: the transcript lives only
//! in memory for the turn, no database is opened, and no user
//! session row is written. (Verified against `agent.rs`
//! persist-before-execute: the ephemeral port answers
//! ensure/append/load from memory, which is all the loop needs.)

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId, SessionPort,
    SessionRecord, ToolRegistry,
};
use hermes_llm::Transport;

use crate::agent::{Agent, AgentConfig};
use crate::turn_factory::{
    ProfileSecrets, VALID_REASONING_EFFORTS, judge_wire_for, make_judge_transport,
    resolve_judge_base, resolve_judge_key,
};

/// Iteration cap for one consolidation-fork turn (staging a
/// handful of umbrellas needs a few read/write rounds; the cap
/// bounds a fork that loops on tool errors). Rust bound kept —
/// upstream Python allows 9999.
pub const CURATOR_FORK_MAX_ITERATIONS: usize = 25;

/// Default `auxiliary.curator.timeout` in seconds (consolidation
/// replies carry full umbrella bodies, so the budget is generous;
/// overridable per profile via [`config_aux_timeout_at`]). Rust
/// bound kept — the Python auxiliary default is larger.
pub const DEFAULT_CURATOR_TIMEOUT_SECS: f64 = 300.0;

/// In-memory [`SessionPort`] for fork turns: sessions and
/// messages live in a mutex map for the turn's duration and are
/// dropped with the port. Opens no database and writes no
/// durable session row.
#[derive(Debug, Default)]
pub struct EphemeralSessionPort {
    sessions: Mutex<HashMap<String, SessionRecord>>,
    messages: Mutex<HashMap<String, Vec<MessageRecord>>>,
}

impl EphemeralSessionPort {
    /// An empty ephemeral port.
    pub fn new() -> Self {
        Self::default()
    }
}

/// A fresh ephemeral session port for one fork turn.
pub fn ephemeral_session_port() -> Arc<dyn SessionPort> {
    Arc::new(EphemeralSessionPort::new())
}

#[async_trait::async_trait]
impl SessionPort for EphemeralSessionPort {
    async fn ensure_session(
        &self,
        request: EnsureSessionRequest,
    ) -> hermes_contracts::ContractsResult<SessionRecord> {
        let key = request.session_id.to_string();
        let mut sessions = self.sessions.lock().expect("ephemeral sessions lock");
        if let Some(existing) = sessions.get(&key) {
            return Ok(SessionRecord {
                created: false,
                ..existing.clone()
            });
        }
        let record = SessionRecord {
            session_id: request.session_id.clone(),
            source: request.source.clone(),
            parent_session_id: request.parent_session_id.clone(),
            created: true,
        };
        sessions.insert(key.clone(), record.clone());
        self.messages
            .lock()
            .expect("ephemeral messages lock")
            .entry(key)
            .or_default();
        Ok(record)
    }

    async fn append_messages(
        &self,
        request: AppendMessagesRequest,
    ) -> hermes_contracts::ContractsResult<usize> {
        let count = request.messages.len();
        self.messages
            .lock()
            .expect("ephemeral messages lock")
            .entry(request.session_id.to_string())
            .or_default()
            .extend(request.messages);
        Ok(count)
    }

    async fn load_messages(
        &self,
        session_id: &SessionId,
    ) -> hermes_contracts::ContractsResult<Vec<MessageRecord>> {
        Ok(self
            .messages
            .lock()
            .expect("ephemeral messages lock")
            .get(session_id.as_str())
            .cloned()
            .unwrap_or_default())
    }
}

/// `auxiliary.<task>.timeout` when a positive finite number;
/// `None` keeps the caller's named default (upstream
/// `_goal_judge_setting` falls back on non-positive/garbage).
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

/// `auxiliary.curator` resolution for the consolidation judge
/// (upstream `agent/curator.py::_resolve_review_runtime`:
/// `auxiliary.curator` first, legacy `curator.auxiliary` second,
/// then the main chat model/provider at factory time).
#[derive(Debug, Clone, Default)]
pub struct AuxCuratorConfig {
    pub provider: String,
    pub model: String,
    pub base_url: String,
    pub api_key: String,
    pub reasoning_effort: String,
}

/// Read the `auxiliary.curator` block (legacy `curator.auxiliary`
/// fallback) at `home`: trimmed strings, empty when unset.
pub fn config_aux_curator_at(home: &Path) -> AuxCuratorConfig {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    let field = |path: &[&str], key: &str| {
        let mut cur = value.as_ref();
        for seg in path {
            cur = cur.and_then(|v| v.get(*seg));
        }
        cur.and_then(|v| v.get(key))
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    let primary = |key: &str| field(&["auxiliary", "curator"], key);
    let legacy = |key: &str| field(&["curator", "auxiliary"], key);
    let pick = |key: &str| {
        let v = primary(key);
        if v.is_empty() { legacy(key) } else { v }
    };
    AuxCuratorConfig {
        provider: pick("provider"),
        model: pick("model"),
        base_url: primary("base_url"),
        api_key: primary("api_key"),
        reasoning_effort: primary("reasoning_effort"),
    }
}

/// Curator consolidation wire: the `auxiliary.curator` transport
/// plus its resolved model/effort/timeout. The consolidation fork
/// turn runs the agent loop over this wire (see
/// [`run_curator_fork_turn`]); transport errors/timeouts
/// surface as `Err` strings the stage records as a prune-only
/// consolidation failure.
pub struct CuratorTransport {
    transport: Arc<dyn Transport>,
    model: String,
    timeout_secs: f64,
    reasoning_effort: Option<String>,
}

impl CuratorTransport {
    /// Constructor from an already-built wire transport (tests
    /// inject a fake transport; production construction goes
    /// through [`make_curator_consolidator`]).
    pub fn new(transport: Arc<dyn Transport>, model: String, timeout_secs: f64) -> Self {
        Self {
            transport,
            model,
            timeout_secs,
            reasoning_effort: None,
        }
    }

    /// Resolved judge model name.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Configured reasoning effort, when the aux block set one.
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }

    /// Inner wire transport (consolidation-fork turns run the
    /// agent loop over it directly).
    pub fn transport_arc(&self) -> Arc<dyn Transport> {
        self.transport.clone()
    }

    /// Overall budget for one consolidation-fork turn (the
    /// configured `auxiliary.curator` timeout).
    pub fn timeout_duration(&self) -> Duration {
        Duration::from_secs_f64(self.timeout_secs.max(0.0))
    }
}

/// Build the consolidation judge from `auxiliary.curator`
/// (legacy `curator.auxiliary` fallback), mirroring the goal
/// judge resolution (same provider routing, key, and base rules
/// via the shared judge helpers). Returns `None` — never a fake
/// transport — for an unknown provider (one-time warning naming
/// it) or when no API key resolves.
pub fn make_curator_consolidator(
    profile_home: &Path,
    chat_model: &str,
    secrets: &ProfileSecrets,
) -> Option<Arc<CuratorTransport>> {
    let cfg = config_aux_curator_at(profile_home);
    let model = if cfg.model.is_empty() {
        chat_model.to_owned()
    } else {
        cfg.model.clone()
    };
    let Some(wire) = judge_wire_for(&cfg.provider, &model) else {
        let provider = cfg.provider.trim();
        eprintln!(
            "warning: auxiliary.curator provider '{provider}' is not available in \
             this build (supported: openai, anthropic, openai-codex, auto); \
             curator consolidation is unavailable."
        );
        return None;
    };
    let key = resolve_judge_key(wire, &cfg.api_key, profile_home, secrets)?;
    let base_url = resolve_judge_base(wire, &cfg.base_url, profile_home, secrets);
    let effort_word = cfg.reasoning_effort.trim().to_lowercase();
    let reasoning_effort = VALID_REASONING_EFFORTS
        .contains(&effort_word.as_str())
        .then(|| effort_word.clone());
    let transport = make_judge_transport(wire, base_url, key, &model, profile_home);
    Some(Arc::new(CuratorTransport {
        transport,
        model,
        timeout_secs: config_aux_timeout_at(profile_home, "curator")
            .unwrap_or(DEFAULT_CURATOR_TIMEOUT_SECS),
        reasoning_effort,
    }))
}

/// Build the fork's restricted registry: `read_file` confined to
/// the skills roots + staging dir, `write_file`/`patch` confined
/// to the staging dir only, and no terminal (or any other tool)
/// registered at all. Confinement is by construction: the wrapped
/// handlers resolve every `path` argument through
/// [`hermes_skills::ensure_path_within_roots`] and rewrite it to
/// the resolved absolute path before delegating, so an escape
/// attempt is an error result, never a write.
pub fn curator_staging_registry(
    staging_dir: &Path,
    read_roots: &[PathBuf],
) -> Result<hermes_tools::HermesToolRegistry, String> {
    let registry = hermes_tools::HermesToolRegistry::with_base_dir(staging_dir.to_path_buf());
    let mut roots: Vec<PathBuf> = read_roots.to_vec();
    roots.push(staging_dir.to_path_buf());
    registry
        .register_with_handler(
            hermes_tools::read_file_spec(),
            confined_tool_handler(
                "read_file",
                hermes_tools::file_read_handler(staging_dir.to_path_buf()),
                roots,
                staging_dir.to_path_buf(),
            ),
        )
        .map_err(|e| e.to_string())?;
    let staging_only = vec![staging_dir.to_path_buf()];
    registry
        .register_with_handler(
            hermes_tools::file_write_spec(),
            confined_tool_handler(
                "write_file",
                hermes_tools::file_write_handler(staging_dir.to_path_buf()),
                staging_only.clone(),
                staging_dir.to_path_buf(),
            ),
        )
        .map_err(|e| e.to_string())?;
    registry
        .register_with_handler(
            hermes_tools::file_patch_spec(),
            confined_tool_handler(
                "patch",
                hermes_tools::file_patch_handler(staging_dir.to_path_buf()),
                staging_only,
                staging_dir.to_path_buf(),
            ),
        )
        .map_err(|e| e.to_string())?;
    Ok(registry)
}

/// Wrap a file-tool handler so its `path` argument must resolve
/// inside `allowed_roots` (relative paths join `relative_base`).
/// Refusals are Python-style error payloads (`{"error": ...}`),
/// which the dispatcher envelopes as tool errors the model can
/// react to — the write/read never reaches the inner handler.
pub fn confined_tool_handler(
    label: &'static str,
    inner: hermes_tools::ToolHandler,
    allowed_roots: Vec<PathBuf>,
    relative_base: PathBuf,
) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |mut args: serde_json::Value| {
        let inner = inner.clone();
        let allowed_roots = allowed_roots.clone();
        let relative_base = relative_base.clone();
        async move {
            let Some(path_text) = args
                .get("path")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned)
            else {
                return Ok(serde_json::json!({
                    "error": format!("{label}: missing required field 'path'")
                }));
            };
            match hermes_skills::ensure_path_within_roots(
                &allowed_roots,
                &relative_base,
                Path::new(&path_text),
            ) {
                Ok(resolved) => {
                    args["path"] = serde_json::Value::String(resolved.display().to_string());
                    inner(args).await
                }
                Err(e) => Ok(serde_json::json!({"error": format!("{label}: {e}")})),
            }
        }
    })
}

/// Run one consolidation-fork turn: build the restricted
/// registry, construct [`Agent`] directly over the judge's wire
/// transport (`max_iterations` = [`CURATOR_FORK_MAX_ITERATIONS`],
/// complete-only, the judge's reasoning effort), and execute one
/// conversation in the dedicated `curator-fork-<run-id>` session.
/// The reply text is discarded — the staged files are the
/// deliverable, and a turn that staged nothing fails at the
/// manifest read. `session` is the caller's persistence choice
/// (production passes [`ephemeral_session_port`], so no database
/// is opened and no user transcript row is written);
/// `profile_home` is consulted only for the emergency-stop
/// check. Async by design: this crate has no tokio dependency,
/// so callers apply their own runtime + `judge.timeout_duration()`
/// bound around the turn (the CLI thread adapter and the daemon
/// blocking adapter both do exactly that).
pub async fn run_curator_fork_turn(
    judge: &CuratorTransport,
    req: &hermes_skills::ConsolidationForkRequest,
    read_roots: &[PathBuf],
    session: Arc<dyn SessionPort>,
    profile_home: &Path,
) -> Result<(), String> {
    if crate::policy::estop_is_engaged(profile_home) {
        return Err(crate::policy::estop_paused_notice(profile_home));
    }
    let run_id = req
        .staging_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let session_id = SessionId::new(format!("curator-fork-{run_id}"));
    let registry: Arc<dyn ToolRegistry> =
        Arc::new(curator_staging_registry(&req.staging_dir, read_roots)?);
    let mut agent_cfg = AgentConfig::new(judge.model.clone());
    agent_cfg.max_iterations = CURATOR_FORK_MAX_ITERATIONS;
    agent_cfg.stream = false;
    agent_cfg.reasoning_effort = judge.reasoning_effort.clone();
    agent_cfg.source = "curator-fork".to_owned();
    let agent = Agent::new(judge.transport_arc(), session, registry, agent_cfg);
    let text = format!("{}\n\n{}", req.system, req.user);
    match agent.run_conversation(&session_id, &text).await {
        Ok(result) => match result.final_response {
            Some(_) => Ok(()),
            None => Err(format!(
                "curator fork turn failed ({})",
                result.turn_exit_reason
            )),
        },
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};

    fn no_secrets(home: &Path) -> ProfileSecrets {
        ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(Vec::<(&str, &str)>::new()),
            home,
            None,
        )
    }

    #[test]
    fn ephemeral_port_round_trips_without_a_database() {
        let dir = tempfile::tempdir().expect("tempdir");
        let port = ephemeral_session_port();
        let sid = SessionId::new("curator-fork-test");
        // Poll the futures on a current-thread runtime (dev-dep).
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let first = runtime.block_on(port.ensure_session(EnsureSessionRequest {
            session_id: sid.clone(),
            source: "curator-fork".into(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        }));
        let created = first.expect("ensure");
        assert!(created.created);
        let again = runtime
            .block_on(port.ensure_session(EnsureSessionRequest {
                session_id: sid.clone(),
                source: "curator-fork".into(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            }))
            .expect("ensure again");
        assert!(!again.created, "second ensure reports the existing row");
        let inserted = runtime
            .block_on(port.append_messages(AppendMessagesRequest {
                session_id: sid.clone(),
                messages: vec![MessageRecord {
                    role: "user".into(),
                    content: Some("hi".into()),
                    tool_name: None,
                    tool_calls: None,
                    tool_call_id: None,
                    timestamp: 1.0,
                    message_uid: None,
                }],
            }))
            .expect("append");
        assert_eq!(inserted, 1);
        let loaded = runtime.block_on(port.load_messages(&sid)).expect("load");
        assert_eq!(loaded.len(), 1);
        assert!(!dir.path().join("state.db").exists());
    }

    #[test]
    fn aux_curator_config_prefers_primary_then_legacy_and_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "curator:\n  auxiliary:\n    provider: anthropic\n    model: legacy-model\nauxiliary:\n  curator:\n    timeout: 42.5\n",
        )
        .expect("config");
        let cfg = config_aux_curator_at(home);
        assert_eq!(cfg.provider, "anthropic");
        assert_eq!(cfg.model, "legacy-model");
        assert_eq!(config_aux_timeout_at(home, "curator"), Some(42.5));
        assert_eq!(config_aux_timeout_at(home, "goal_judge"), None);
    }

    #[test]
    fn make_consolidator_none_without_key_some_with_env_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n",
        )
        .expect("config");
        assert!(
            make_curator_consolidator(home, "chat-model", &no_secrets(home)).is_none(),
            "no key anywhere resolves no judge (never a fake transport)"
        );
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "test-key")]);
        let secrets = ProfileSecrets::load(&env, home, None);
        let judge = make_curator_consolidator(home, "chat-model", &secrets)
            .expect("env key resolves a judge");
        assert_eq!(judge.model(), "fake-judge");
        assert_eq!(judge.timeout_duration(), Duration::from_secs(300));
    }
}
