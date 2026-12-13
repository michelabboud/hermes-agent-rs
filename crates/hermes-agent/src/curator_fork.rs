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

/// Env-var name referenced by a whole-value `api_key` reference
/// (`env:<VAR>`, `${env:<VAR>}`, or `${<VAR>}`), when the value is
/// such a reference. Dashboard-saved configs store `env:<VAR>`
/// references instead of literal credentials; the raw string must
/// never be sent as the credential itself.
pub fn aux_api_key_env_var(raw: &str) -> Option<String> {
    let value = raw.trim();
    let var = value
        .strip_prefix("env:")
        .or_else(|| {
            value
                .strip_prefix("${env:")
                .and_then(|rest| rest.strip_suffix('}'))
        })
        .or_else(|| {
            value
                .strip_prefix("${")
                .and_then(|rest| rest.strip_suffix('}'))
        })?;
    let var = var.trim();
    (!var.is_empty()).then(|| var.to_owned())
}

fn is_empty_aux_env_ref(raw: &str) -> bool {
    let value = raw.trim();
    value.starts_with("env:") || (value.starts_with("${") && value.ends_with('}'))
}

/// Resolve an `auxiliary.curator` `api_key` against the profile
/// secrets snapshot: a whole-value env reference resolves through
/// `secrets` (never the literal reference string), a literal passes
/// through trimmed, and an unresolved (or empty `env:`/`${}`) reference
/// is `Err(var_name)` (never a value) so the caller can skip before
/// any model request.
pub(crate) fn expand_aux_api_key(raw: &str, secrets: &ProfileSecrets) -> Result<String, String> {
    match aux_api_key_env_var(raw) {
        Some(var) => secrets
            .get(&var)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
            .ok_or(var),
        None if is_empty_aux_env_ref(raw) => Err("<empty>".to_owned()),
        None => Ok(raw.trim().to_owned()),
    }
}

/// The env-var name of an unresolved `api_key` env reference in
/// `auxiliary.curator` at `home` against `secrets`, when one
/// exists. `None` for literal keys and resolving references.
pub fn unresolved_aux_api_key_env_ref(home: &Path, secrets: &ProfileSecrets) -> Option<String> {
    let cfg = config_aux_curator_at(home);
    let Some(var) = aux_api_key_env_var(&cfg.api_key) else {
        return is_empty_aux_env_ref(&cfg.api_key).then(|| "<empty>".to_owned());
    };
    match secrets.get(&var).map(str::trim).filter(|v| !v.is_empty()) {
        Some(_) => None,
        None => Some(var),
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
    // An `env:<VAR>` api_key is a reference, not a credential:
    // resolve it through the profile secrets snapshot, and skip
    // the judge entirely (named by variable name only) when the
    // reference does not resolve — the literal reference string
    // is never used as a key, and no other credential substitutes.
    let aux_key = match expand_aux_api_key(&cfg.api_key, secrets) {
        Ok(key) => key,
        Err(var) => {
            eprintln!(
                "warning: auxiliary.curator api_key references env:{var}, which is not set \
                 for this profile; curator consolidation is unavailable."
            );
            return None;
        }
    };
    let key = resolve_judge_key(wire, &aux_key, profile_home, secrets)?;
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
/// registered at all. Confinement is by construction and rooted:
/// roots are canonicalized once here and pinned, and the handlers
/// perform their own IO against the pinned roots (component-walk
/// symlink refusal, opened-file identity verification before any
/// bytes move) instead of resolving a path and reopening it by
/// name. An escape attempt is an error result, never a write.
pub fn curator_staging_registry(
    staging_dir: &Path,
    read_roots: &[PathBuf],
) -> Result<hermes_tools::HermesToolRegistry, String> {
    let registry = hermes_tools::HermesToolRegistry::with_base_dir(staging_dir.to_path_buf());
    let staging_pin = pin_root(staging_dir);
    let mut read_pins: Vec<PathBuf> = read_roots.iter().map(|r| pin_root(r)).collect();
    if !read_pins.contains(&staging_pin) {
        read_pins.push(staging_pin.clone());
    }
    registry
        .register_with_handler(
            hermes_tools::read_file_spec(),
            rooted_read_handler(read_pins, staging_pin.clone()),
        )
        .map_err(|e| e.to_string())?;
    let staging_only = vec![staging_pin.clone()];
    registry
        .register_with_handler(
            hermes_tools::file_write_spec(),
            rooted_write_handler(staging_only.clone(), staging_pin.clone()),
        )
        .map_err(|e| e.to_string())?;
    registry
        .register_with_handler(
            hermes_tools::file_patch_spec(),
            rooted_patch_handler(staging_only, staging_pin),
        )
        .map_err(|e| e.to_string())?;
    Ok(registry)
}

/// Canonical form of `path` (lexical fallback when it does not
/// exist yet): the pinned root identity every rooted op checks
/// against.
fn pin_root(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn matching_root(roots: &[PathBuf], resolved: &Path) -> Option<PathBuf> {
    roots
        .iter()
        .find(|root| resolved.starts_with(root))
        .cloned()
}

/// Resolve `candidate` inside the pinned `roots` (relative paths
/// join `base`) and refuse any symlinked component at or below
/// the matched root. Returns `(matched root, resolved path)`.
/// A symlinked subdir pointing outside resolves outside in
/// [`hermes_skills::ensure_path_within_roots`] and is refused
/// there; a dangling or in-root symlink component the prefix
/// canonicalization cannot see is refused by the walk.
fn resolve_rooted(
    roots: &[PathBuf],
    base: &Path,
    candidate: &Path,
) -> Result<(PathBuf, PathBuf), String> {
    let resolved = hermes_skills::ensure_path_within_roots(roots, base, candidate)?;
    let root = matching_root(roots, &resolved).ok_or_else(|| {
        format!(
            "path {} resolves outside the allowed roots",
            candidate.display()
        )
    })?;
    let mut cur = root.clone();
    if let Ok(relative) = resolved.strip_prefix(&root) {
        for component in relative.components() {
            cur.push(component.as_os_str());
            match std::fs::symlink_metadata(&cur) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(format!(
                        "path {} has a symlinked component at {}; refusing to follow it",
                        candidate.display(),
                        cur.display()
                    ));
                }
                Ok(_) => {}
                // Missing component: nothing deeper can exist yet.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
                Err(e) => return Err(format!("cannot inspect {}: {e}", cur.display())),
            }
        }
    }
    Ok((root, resolved))
}

/// Verify an opened file still is the confined target: its
/// canonical path sits under a pinned root and (unix) its
/// dev/inode match the canonical path's, so a component swapped
/// between the walk and the open is refused before bytes move.
/// Residual: a swap between this verification and the read/write
/// itself is not observable without `openat`; the fork model has
/// no code-execution tool to race it, so it needs a concurrent
/// local writer against the staging dir.
fn verify_opened_file(path: &Path, roots: &[PathBuf], file: &std::fs::File) -> Result<(), String> {
    let canonical = std::fs::canonicalize(path)
        .map_err(|e| format!("cannot resolve opened path {}: {e}", path.display()))?;
    if matching_root(roots, &canonical).is_none() {
        return Err(format!(
            "path {} resolves outside the allowed roots",
            path.display()
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let opened = file
            .metadata()
            .map_err(|e| format!("cannot stat opened file: {e}"))?;
        let canonical_meta = std::fs::metadata(&canonical)
            .map_err(|e| format!("cannot stat {}: {e}", canonical.display()))?;
        if (opened.dev(), opened.ino()) != (canonical_meta.dev(), canonical_meta.ino()) {
            return Err(format!(
                "path {} changed while it was being opened; refusing the operation",
                path.display()
            ));
        }
    }
    #[cfg(not(unix))]
    let _ = file;
    Ok(())
}

/// Create `resolved`'s parent chain component-wise under `root`,
/// refusing symlinked components; returns whether any directory
/// was created.
fn create_parents_rooted(root: &Path, resolved: &Path) -> Result<bool, String> {
    let Some(parent) = resolved.parent() else {
        return Ok(false);
    };
    let Ok(relative) = parent.strip_prefix(root) else {
        return Err(format!(
            "path {} resolves outside the allowed roots",
            resolved.display()
        ));
    };
    let mut cur = root.to_path_buf();
    let mut created = false;
    for component in relative.components() {
        cur.push(component.as_os_str());
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "path {} has a symlinked component at {}; refusing to follow it",
                    resolved.display(),
                    cur.display()
                ));
            }
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => {
                return Err(format!(
                    "cannot create {}: component is not a directory",
                    cur.display()
                ));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(&cur)
                    .map_err(|e| format!("cannot create {}: {e}", cur.display()))?;
                created = true;
            }
            Err(e) => return Err(format!("cannot inspect {}: {e}", cur.display())),
        }
    }
    Ok(created)
}

/// Open `resolved` read-only as a verified regular file and read
/// its bytes from the verified handle.
fn rooted_read_bytes(roots: &[PathBuf], resolved: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read as _;
    let meta =
        std::fs::symlink_metadata(resolved).map_err(|e| format!("Failed to read file: {e}"))?;
    if !meta.file_type().is_file() {
        return Err(format!(
            "Cannot read '{}': not a regular file",
            resolved.display()
        ));
    }
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .open(resolved)
        .map_err(|e| format!("Failed to read file: {e}"))?;
    verify_opened_file(resolved, roots, &file)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| format!("Failed to read file: {e}"))?;
    Ok(bytes)
}

/// Write `bytes` to `resolved` under `root`: parents are created
/// component-wise, a final-component symlink is refused, and the
/// opened file is verified confined before truncation/writing.
/// Returns whether parent directories were created.
fn rooted_write_bytes(
    roots: &[PathBuf],
    root: &Path,
    resolved: &Path,
    bytes: &[u8],
) -> Result<bool, String> {
    use std::io::Write as _;
    let existed = match std::fs::symlink_metadata(resolved) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "path {} is a symlink; refusing to write through it",
                    resolved.display()
                ));
            }
            if meta.is_dir() {
                return Err(format!(
                    "Failed to write file: {}: Is a directory",
                    resolved.display()
                ));
            }
            true
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => return Err(format!("Failed to stat file: {e}")),
    };
    let dirs_created = create_parents_rooted(root, resolved)?;
    // Never open with `create(true)` without `O_EXCL`: an existing
    // target opens with `create(false)` (fails if swapped to a
    // dangling symlink), and a missing target opens with
    // `create_new(true)` (`O_CREAT|O_EXCL`, which refuses dangling
    // symlinks atomically). Truncation happens only after
    // `verify_opened_file` confirms the confined target.
    let mut file = if existed {
        std::fs::OpenOptions::new()
            .write(true)
            .create(false)
            .truncate(false)
            .open(resolved)
    } else {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(resolved)
    }
    .map_err(|e| format!("Failed to write file: {e}"))?;
    verify_opened_file(resolved, roots, &file)?;
    file.set_len(0)
        .map_err(|e| format!("Failed to write file: {e}"))?;
    file.write_all(bytes)
        .map_err(|e| format!("Failed to write file: {e}"))?;
    file.sync_all()
        .map_err(|e| format!("Failed to write file: {e}"))?;
    Ok(dirs_created)
}

fn rooted_read_handler(roots: Vec<PathBuf>, base: PathBuf) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |args: serde_json::Value| {
        let roots = roots.clone();
        let base = base.clone();
        async move {
            let Some(path_text) = args.get("path").and_then(serde_json::Value::as_str) else {
                return Ok(serde_json::json!({
                    "error": "read_file: missing required field 'path'"
                }));
            };
            let path_text = path_text.to_owned();
            let resolved = match resolve_rooted(&roots, &base, Path::new(&path_text)) {
                Ok((_, resolved)) => resolved,
                Err(e) => {
                    return Ok(serde_json::json!({"error": format!("read_file: {e}")}));
                }
            };
            let bytes = match rooted_read_bytes(&roots, &resolved) {
                Ok(bytes) => bytes,
                Err(e)
                    if e.starts_with("Failed to read file:")
                        && std::fs::symlink_metadata(&resolved).is_err() =>
                {
                    return Ok(serde_json::json!({
                        "error": format!("File not found: {path_text}"),
                        "not_found": true,
                    }));
                }
                Err(e) => return Ok(serde_json::json!({"error": e})),
            };
            let text = String::from_utf8_lossy(&bytes).into_owned();
            let offset = args
                .get("offset")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(1)
                .max(1);
            let limit = args
                .get("limit")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(2000)
                .clamp(1, 2000);
            let body = text.strip_prefix('\u{feff}').unwrap_or(&text);
            let lines: Vec<&str> = body.lines().collect();
            let total_lines = lines.len() as u64;
            let from = ((offset - 1).max(0) as usize).min(lines.len());
            let to = (from + limit as usize).min(lines.len());
            let mut formatted = String::new();
            for (index, line) in lines[from..to].iter().enumerate() {
                if index > 0 {
                    formatted.push('\n');
                }
                formatted.push_str(&format!("{}|{}", offset as usize + index, line));
            }
            let truncated = (to as u64) < total_lines;
            Ok(serde_json::json!({
                "content": formatted,
                "total_lines": total_lines,
                "file_size": bytes.len(),
                "truncated": truncated,
                "is_binary": false,
                "is_image": false,
                "not_found": false,
            }))
        }
    })
}

fn rooted_write_handler(roots: Vec<PathBuf>, base: PathBuf) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |args: serde_json::Value| {
        let roots = roots.clone();
        let base = base.clone();
        async move {
            let err_payload = |message: String| {
                serde_json::json!({
                    "bytes_written": 0,
                    "dirs_created": false,
                    "error": message,
                })
            };
            let Some(path_text) = args.get("path").and_then(serde_json::Value::as_str) else {
                return Ok(err_payload(
                    "write_file: missing required field 'path'".to_owned(),
                ));
            };
            let Some(content) = args.get("content").and_then(serde_json::Value::as_str) else {
                return Ok(err_payload(
                    "write_file: missing required field 'content'".to_owned(),
                ));
            };
            let path_text = path_text.to_owned();
            let content = content.to_owned();
            let (root, resolved) = match resolve_rooted(&roots, &base, Path::new(&path_text)) {
                Ok(pair) => pair,
                Err(e) => return Ok(err_payload(format!("write_file: {e}"))),
            };
            // Preserve BOM / CRLF of an existing target (the
            // `hermes-tools` write semantics the fork prompts
            // were written against), read through the rooted door.
            let (has_bom, crlf) = match rooted_read_bytes(&roots, &resolved) {
                Ok(existing) => (
                    existing.starts_with(&[0xEF, 0xBB, 0xBF]),
                    String::from_utf8_lossy(&existing).contains("\r\n"),
                ),
                Err(_) => (false, false),
            };
            let mut body = content;
            if crlf {
                body = body
                    .replace("\r\n", "\n")
                    .replace('\r', "\n")
                    .replace('\n', "\r\n");
            }
            if has_bom && !body.starts_with('\u{feff}') {
                body.insert(0, '\u{feff}');
            }
            let bytes = body.as_bytes();
            let dirs_created = match rooted_write_bytes(&roots, &root, &resolved, bytes) {
                Ok(created) => created,
                Err(e) => return Ok(err_payload(e)),
            };
            match rooted_read_bytes(&roots, &resolved) {
                Ok(on_disk) if on_disk.as_slice() == bytes => {}
                _ => {
                    return Ok(err_payload(format!(
                        "Write verification failed for {}: on-disk content differs from intended write",
                        resolved.display()
                    )));
                }
            }
            Ok(serde_json::json!({
                "bytes_written": bytes.len(),
                "dirs_created": dirs_created,
                "verified": true,
                "resolved_path": resolved.display().to_string(),
                "files_modified": [resolved.display().to_string()],
            }))
        }
    })
}

fn rooted_patch_handler(roots: Vec<PathBuf>, base: PathBuf) -> hermes_tools::ToolHandler {
    hermes_tools::handler_fn(move |args: serde_json::Value| {
        let roots = roots.clone();
        let base = base.clone();
        async move {
            let err_payload =
                |message: String| serde_json::json!({"success": false, "error": message});
            let Some(path_text) = args.get("path").and_then(serde_json::Value::as_str) else {
                return Ok(err_payload("path required".to_owned()));
            };
            let (Some(old_string), Some(new_string)) = (
                args.get("old_string").and_then(serde_json::Value::as_str),
                args.get("new_string").and_then(serde_json::Value::as_str),
            ) else {
                return Ok(err_payload("old_string and new_string required".to_owned()));
            };
            if old_string.is_empty() || old_string == new_string {
                return Ok(err_payload(
                    "old_string must not be empty and must differ from new_string".to_owned(),
                ));
            }
            let replace_all = args
                .get("replace_all")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let path_text = path_text.to_owned();
            let old_string = old_string.to_owned();
            let new_string = new_string.to_owned();
            let (root, resolved) = match resolve_rooted(&roots, &base, Path::new(&path_text)) {
                Ok(pair) => pair,
                Err(e) => return Ok(err_payload(format!("patch: {e}"))),
            };
            let data = match rooted_read_bytes(&roots, &resolved) {
                Ok(data) => data,
                Err(_) => {
                    return Ok(err_payload(format!("Failed to read file: {path_text}")));
                }
            };
            let has_bom = data.starts_with(&[0xEF, 0xBB, 0xBF]);
            let raw = String::from_utf8_lossy(&data).into_owned();
            let bomless = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
            let match_count = bomless.matches(&old_string).count();
            if match_count == 0 {
                return Ok(err_payload(format!(
                    "Could not find match for old_string in {path_text}"
                )));
            }
            if match_count > 1 && !replace_all {
                return Ok(err_payload(format!(
                    "old_string occurs {match_count} times in {path_text}; it must be unique unless replace_all=true"
                )));
            }
            let replaced = if replace_all {
                bomless.replace(&old_string, &new_string)
            } else {
                bomless.replacen(&old_string, &new_string, 1)
            };
            let body = if has_bom {
                format!("\u{feff}{replaced}")
            } else {
                replaced
            };
            if let Err(e) = rooted_write_bytes(&roots, &root, &resolved, body.as_bytes()) {
                return Ok(err_payload(format!("Failed to write changes: {e}")));
            }
            Ok(serde_json::json!({
                "success": true,
                "files_modified": [resolved.display().to_string()],
            }))
        }
    })
}

/// Wrap a file-tool handler so its `path` argument must resolve
/// inside `allowed_roots` (relative paths join `relative_base`)
/// with no symlinked component below the matched pinned root.
/// Refusals are Python-style error payloads (`{"error": ...}`),
/// which the dispatcher envelopes as tool errors the model can
/// react to — the write/read never reaches the inner handler.
/// The fork registry itself uses the rooted handlers above,
/// which perform their own verified IO instead of delegating to
/// a handler that reopens by name; this wrapper remains for
/// callers that supply their own inner handler.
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
            let pinned: Vec<PathBuf> = allowed_roots.iter().map(|r| pin_root(r)).collect();
            let base_pin = pin_root(&relative_base);
            match resolve_rooted(&pinned, &base_pin, Path::new(&path_text)) {
                Ok((_, resolved)) => {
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

    #[test]
    fn env_ref_unresolved_yields_no_judge_literal_still_works() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    api_key: env:CURATOR_TEST_KEY_UNSET\n",
        )
        .expect("config");
        // Even with a fallback wire key present, an unresolved
        // env reference never substitutes another credential and
        // never sends the literal reference string.
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "fallback-key")]);
        let secrets = ProfileSecrets::load(&env, home, None);
        assert!(
            unresolved_aux_api_key_env_ref(home, &secrets).as_deref()
                == Some("CURATOR_TEST_KEY_UNSET")
        );
        assert!(
            make_curator_consolidator(home, "chat-model", &secrets).is_none(),
            "unresolved env: reference resolves no judge"
        );
        // A literal api_key is unaffected.
        std::fs::write(
            home.join("config.yaml"),
            "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    api_key: literal-test-key\n",
        )
        .expect("config");
        assert!(unresolved_aux_api_key_env_ref(home, &secrets).is_none());
        assert!(
            make_curator_consolidator(home, "chat-model", &secrets).is_some(),
            "literal key still resolves a judge"
        );
    }

    #[test]
    fn env_ref_resolved_key_reaches_transport_authorization() {
        use std::io::{Read as _, Write as _};
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // One-shot fake provider on loopback only: captures the
        // request head, answers a minimal chat completion.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .expect("timeout");
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read request head + body (Content-Length framed).
            loop {
                let n = stream.read(&mut chunk).expect("read request");
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf);
                if let Some(head_end) = text.find("\r\n\r\n") {
                    let content_length: usize = text[..head_end]
                        .lines()
                        .filter_map(|line| {
                            line.to_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                        })
                        .next()
                        .unwrap_or(0);
                    if buf.len() >= head_end + 4 + content_length {
                        break;
                    }
                }
            }
            let head = String::from_utf8_lossy(&buf).into_owned();
            let _ = tx.send(head);
            let body = "{\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream
                .write_all(response.as_bytes())
                .expect("write response");
        });
        std::fs::write(
            home.join("config.yaml"),
            format!(
                "auxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    base_url: http://127.0.0.1:{port}/v1\n    api_key: env:CURATOR_TEST_KEY\n"
            ),
        )
        .expect("config");
        std::fs::write(home.join(".env"), "CURATOR_TEST_KEY=fake-env-ref-key-123\n")
            .expect("profile env");
        let secrets = ProfileSecrets::load(&no_secrets_env(), home, None);
        let judge = make_curator_consolidator(home, "chat-model", &secrets)
            .expect("resolved env: reference builds a judge");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let result = runtime.block_on(judge.transport_arc().complete(
            &hermes_llm::NormalizedRequest::new(
                "fake-judge",
                vec![serde_json::json!({"role": "user", "content": "hi"})],
            ),
        ));
        assert!(result.is_ok(), "fake provider completion parses");
        let head = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("captured request head");
        let _ = server.join();
        // Assert by variable name only: the expected header value
        // is compared privately and never appears in the message.
        let expected_header = format!(
            "Authorization: Bearer {}",
            std::fs::read_to_string(home.join(".env"))
                .expect("env")
                .split('=')
                .nth(1)
                .expect("value")
                .trim()
        );
        let authorization_ok = head
            .lines()
            .any(|line| line.eq_ignore_ascii_case(&expected_header));
        let literal_ref_sent = head.contains("env:CURATOR_TEST_KEY");
        assert!(
            authorization_ok && !literal_ref_sent,
            "env:CURATOR_TEST_KEY resolved value reached Authorization; the literal reference did not"
        );
    }

    fn no_secrets_env() -> ProcessEnvSnapshot {
        ProcessEnvSnapshot::from_vars(Vec::<(&str, &str)>::new())
    }

    #[cfg(unix)]
    #[test]
    fn confined_symlinked_staging_subdir_refused_for_read_write_patch() {
        use hermes_contracts::ToolRegistry as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let skills = home.join("skills");
        std::fs::create_dir_all(&skills).expect("skills");
        let staging =
            hermes_skills::CuratorStaging::create(&skills, 1_800_000_000).expect("staging");
        let outside = home.join("outside");
        std::fs::create_dir_all(&outside).expect("outside dir");
        std::fs::write(outside.join("secret.md"), "outside secret").expect("outside file");
        // Symlink planted inside staging before any op, pointing out.
        std::os::unix::fs::symlink(&outside, staging.dir().join("link")).expect("plant link");
        let registry = curator_staging_registry(staging.dir(), std::slice::from_ref(&skills))
            .expect("registry");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let call = |name: &str, arguments: serde_json::Value| {
            runtime.block_on(registry.dispatch(hermes_contracts::ToolCall {
                name: name.to_owned(),
                arguments,
            }))
        };
        let is_error = |envelope: &serde_json::Value| {
            envelope
                .get("is_error")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true)
        };
        // Write through the symlinked subdir: refused, nothing
        // lands outside.
        let write_escape = call(
            "write_file",
            serde_json::json!({
                "path": staging.dir().join("link/evil.md").to_string_lossy(),
                "content": "pwned",
            }),
        )
        .expect("dispatch write");
        assert!(
            is_error(&write_escape),
            "symlink write refused: {write_escape}"
        );
        assert!(!outside.join("evil.md").exists(), "nothing written outside");
        // Write to a symlinked final component: refused.
        std::os::unix::fs::symlink(outside.join("secret.md"), staging.dir().join("direct.md"))
            .expect("plant file link");
        let direct_write = call(
            "write_file",
            serde_json::json!({
                "path": staging.dir().join("direct.md").to_string_lossy(),
                "content": "pwned",
            }),
        )
        .expect("dispatch direct write");
        assert!(
            is_error(&direct_write),
            "symlink file write refused: {direct_write}"
        );
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.md")).expect("outside intact"),
            "outside secret"
        );
        // Read through the symlinked subdir: refused.
        let read_escape = call(
            "read_file",
            serde_json::json!({
                "path": staging.dir().join("link/secret.md").to_string_lossy(),
            }),
        )
        .expect("dispatch read");
        assert!(
            is_error(&read_escape),
            "symlink read refused: {read_escape}"
        );
        // Patch through the symlinked subdir: refused.
        let patch_escape = call(
            "patch",
            serde_json::json!({
                "path": staging.dir().join("link/secret.md").to_string_lossy(),
                "old_string": "outside",
                "new_string": "pwned",
            }),
        )
        .expect("dispatch patch");
        assert!(
            is_error(&patch_escape),
            "symlink patch refused: {patch_escape}"
        );
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.md")).expect("outside intact"),
            "outside secret"
        );
        // Legitimate staging write/read/patch still work.
        let inside = staging.dir().join("umb/SKILL.md");
        let ok = call(
            "write_file",
            serde_json::json!({"path": inside.to_string_lossy(), "content": "draft"}),
        )
        .expect("dispatch inside write");
        assert!(!is_error(&ok), "inside write ok: {ok}");
        let patched = call(
            "patch",
            serde_json::json!({
                "path": inside.to_string_lossy(),
                "old_string": "draft",
                "new_string": "patched",
            }),
        )
        .expect("dispatch inside patch");
        assert!(!is_error(&patched), "inside patch ok: {patched}");
        assert_eq!(std::fs::read_to_string(&inside).expect("staged"), "patched");
        // Empty env-ref forms fail closed instead of passing through literally.
        let empty_secrets = ProfileSecrets::load(
            &crate::turn_factory::ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            staging.dir(),
            None,
        );
        for empty_ref in ["env:", "env:   ", "${}", "${env:}"] {
            assert!(
                expand_aux_api_key(empty_ref, &empty_secrets).is_err(),
                "{empty_ref} must fail closed"
            );
        }
    }
}
