//! Terminal-tool approval gate: a decorating [`ToolRegistry`] that
//! classifies `terminal` commands through `hermes-security` floors
//! before the inner registry ever sees them.
//!
//! Non-terminal tools delegate untouched. Terminal calls without a
//! usable `command` argument also delegate, so the inner terminal
//! tool emits its own validation error. Every other terminal call
//! is decided per turn from the profile's `config.yaml`
//! (`approvals.mode`/`timeout`/`deny` plus the top-level
//! `command_allowlist`), the shared [`ApprovalState`] session
//! grants, and the frozen `HERMES_YOLO_MODE` startup flag:
//!
//! - `Allow` (safe, allowlisted, session-granted, or yolo/off)
//!   dispatches untouched.
//! - `Deny` floors (hardline, sudo-stdin without a configured
//!   password, deny globs, unattended/malformed config) return a
//!   `BLOCKED` error envelope and never call the inner registry.
//!   Hardline and deny-glob denials hold even under yolo.
//! - `Ask` races the prompt against the turn cancel token and the
//!   approval timeout; timeout and cancellation fail closed with
//!   distinct `BLOCKED` texts. `Once` dispatches, `Session`
//!   records the reason keys for this session, `Always` also
//!   persists them (sorted, only-add) into `command_allowlist`.
//!   `ScanIncomplete` commands are coerced to one-shot: their
//!   `Session`/`Always` answers become `Once` and record nothing.
//!
//! The TUI supplies a [`ChannelApprovalPrompt`]; non-interactive
//! surfaces supply `hermes_security::DenyPrompt`, so a gated
//! dangerous command there is blocked instead of auto-approved
//! (a deliberate fail-closed divergence from Python legacy).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_contracts::{ContractsResult, SessionId, ToolCall, ToolRegistry, ToolSpec};
use hermes_security::{
    ApprovalChoice, ApprovalDecision, ApprovalPolicy, ApprovalPrompt, ApprovalRequest, RiskClass,
    SecretScanner, classify_command, decide,
};
use tokio::sync::{mpsc, oneshot};

/// Default per-prompt approval wait (`approvals.timeout` overrides).
pub const DEFAULT_APPROVAL_TIMEOUT_SECS: u64 = 300;
/// Upper bound honored for a configured `approvals.timeout`.
const MAX_APPROVAL_TIMEOUT_SECS: f64 = 3600.0;
/// Environment flag read once at startup into the frozen yolo bit.
const YOLO_ENV: &str = "HERMES_YOLO_MODE";
/// Env var whose presence (non-empty) configures sudo passwords.
const SUDO_PASSWORD_ENV: &str = "SUDO_PASSWORD";

/// BLOCKED envelope text when the user answers Deny on the card.
const BLOCKED_USER_DENY: &str = "BLOCKED: user denied this command. The command was not run.";
/// BLOCKED envelope text when the turn is cancelled while an
/// approval prompt is waiting (distinct from a user Deny).
const BLOCKED_WITHDRAWN: &str = "BLOCKED: approval withdrawn because the turn was cancelled; denied by default. \
     The command was not run.";

/// Shared approval state for one process: per-session reason-key
/// grants, the mutable TUI yolo bit, the frozen startup yolo bit,
/// and the smart-mode warn-once latch.
pub struct ApprovalState {
    sessions: Mutex<HashMap<SessionId, HashSet<String>>>,
    yolo: AtomicBool,
    frozen_yolo: bool,
    smart_warned: AtomicBool,
}

impl ApprovalState {
    /// State with an explicit frozen (startup-env) yolo bit.
    pub fn new(frozen_yolo: bool) -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            yolo: AtomicBool::new(false),
            frozen_yolo,
            smart_warned: AtomicBool::new(false),
        }
    }

    /// State reading `HERMES_YOLO_MODE` once, at startup.
    pub fn from_env() -> Self {
        Self::new(yolo_env_enabled())
    }

    /// Effective yolo: the frozen startup bit OR the TUI toggle.
    pub fn effective_yolo(&self) -> bool {
        self.frozen_yolo || self.yolo.load(Ordering::SeqCst)
    }

    /// Whether the frozen startup bit alone turns yolo on.
    pub fn frozen_yolo(&self) -> bool {
        self.frozen_yolo
    }

    /// Set the mutable (TUI) yolo bit. The frozen bit cannot be
    /// cleared by toggling, so effective yolo may stay on.
    pub fn set_yolo(&self, on: bool) {
        self.yolo.store(on, Ordering::SeqCst);
    }

    /// Record reason keys as granted for one session.
    pub fn grant_session(&self, session: &SessionId, keys: &[String]) {
        let mut sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        sessions
            .entry(session.clone())
            .or_default()
            .extend(keys.iter().cloned());
    }

    /// True when every key is already granted for the session.
    /// An empty key list never counts as granted.
    pub fn has_all_grants(&self, session: &SessionId, keys: &[String]) -> bool {
        if keys.is_empty() {
            return false;
        }
        let sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        let Some(granted) = sessions.get(session) else {
            return false;
        };
        keys.iter().all(|key| granted.contains(key))
    }

    /// Number of reason keys granted for one session.
    pub fn session_grant_count(&self, session: &SessionId) -> usize {
        let sessions = self.sessions.lock().unwrap_or_else(|p| p.into_inner());
        sessions.get(session).map_or(0, HashSet::len)
    }

    /// True exactly once per process: the first caller learns that
    /// `smart` mode was treated as `manual` and warned about.
    fn take_smart_warning(&self) -> bool {
        !self.smart_warned.swap(true, Ordering::SeqCst)
    }
}

impl Default for ApprovalState {
    fn default() -> Self {
        Self::new(false)
    }
}

/// `HERMES_YOLO_MODE` truthiness: `1`/`true`/`on`/`yes`
/// (case-insensitive); anything else, including unset, is off.
fn yolo_env_enabled() -> bool {
    match std::env::var(YOLO_ENV) {
        Ok(value) => matches!(
            value.trim().to_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => false,
    }
}

/// Sudo password configured when `SUDO_PASSWORD` is set non-empty.
/// The value is never read beyond presence/emptiness here.
fn sudo_password_configured() -> bool {
    std::env::var(SUDO_PASSWORD_ENV)
        .map(|value| !value.trim().is_empty())
        .unwrap_or(false)
}

/// Profile config read for policy building. A missing file reads
/// empty; a file that exists but cannot be read, parsed, or is not
/// a mapping sets `malformed` (callers fail closed unattended).
struct ConfigRead {
    value: serde_json::Value,
    malformed: bool,
}

fn read_profile_config(home: &Path) -> ConfigRead {
    let path = home.join("config.yaml");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return ConfigRead {
                value: serde_json::json!({}),
                malformed: false,
            };
        }
        Err(_) => {
            return ConfigRead {
                value: serde_json::json!({}),
                malformed: true,
            };
        }
    };
    match hermes_yaml::parse_yaml_to_value(&text) {
        Ok(serde_json::Value::Null) => ConfigRead {
            value: serde_json::json!({}),
            malformed: false,
        },
        Ok(object @ serde_json::Value::Object(_)) => ConfigRead {
            value: object,
            malformed: false,
        },
        _ => ConfigRead {
            value: serde_json::json!({}),
            malformed: true,
        },
    }
}

/// String list at `value[section][key]` (or a lone string as a
/// one-element list); non-string entries are dropped.
fn config_string_list(value: &serde_json::Value, section: &str, key: &str) -> Vec<String> {
    config_string_list_top(value, &[section, key])
}

/// String list at a top-level key (or a lone string).
fn config_string_list_top(value: &serde_json::Value, path: &[&str]) -> Vec<String> {
    let mut current = value;
    for part in path {
        let Some(next) = current.get(*part) else {
            return Vec::new();
        };
        current = next;
    }
    match current {
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        serde_json::Value::String(single) => {
            let trimmed = single.trim();
            if trimmed.is_empty() {
                Vec::new()
            } else {
                vec![trimmed.to_owned()]
            }
        }
        _ => Vec::new(),
    }
}

/// `approvals.mode` label after normalization: `off` stays off,
/// everything else (including `smart` and unknown values) is manual.
fn approval_mode_label(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("off") {
        "off"
    } else {
        "manual"
    }
}

/// Configured `approvals.timeout` as a duration. Integer seconds
/// win; a fractional value in (0, MAX] is honored (tests inject
/// millisecond waits this way); anything else uses the default.
fn approval_timeout(value: &serde_json::Value) -> Duration {
    let Some(raw) = value.get("approvals").and_then(|a| a.get("timeout")) else {
        return Duration::from_secs(DEFAULT_APPROVAL_TIMEOUT_SECS);
    };
    if let Some(secs) = raw.as_u64()
        && secs > 0
    {
        return Duration::from_secs(secs);
    }
    if let Some(secs) = raw.as_f64()
        && secs > 0.0
        && secs <= MAX_APPROVAL_TIMEOUT_SECS
    {
        return Duration::from_secs_f64(secs);
    }
    Duration::from_secs(DEFAULT_APPROVAL_TIMEOUT_SECS)
}

/// One turn's policy snapshot, rebuilt per gated dispatch so config
/// edits and `/yolo` toggles apply to the very next command.
struct PolicySnapshot {
    policy: ApprovalPolicy,
    timeout: Duration,
    mode_label: &'static str,
    malformed: bool,
}

fn build_policy_snapshot(home: &Path, state: &ApprovalState) -> PolicySnapshot {
    let config = read_profile_config(home);
    let mode_raw = config
        .value
        .get("approvals")
        .and_then(|a| a.get("mode"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if mode_raw == "smart" && state.take_smart_warning() {
        eprintln!(
            "warning: approvals.mode=smart is treated as manual in this build \
             (smart auto-approval is not wired); dangerous commands will prompt."
        );
    }
    let mode_label = approval_mode_label(&mode_raw);
    let timeout = approval_timeout(&config.value);
    let policy = ApprovalPolicy {
        yolo_or_off: mode_label == "off" || state.effective_yolo(),
        unattended: config.malformed,
        deny_globs: config_string_list(&config.value, "approvals", "deny"),
        allowlist: config_string_list_top(&config.value, &["command_allowlist"]),
        sudo_password_configured: sudo_password_configured(),
    };
    PolicySnapshot {
        policy,
        timeout,
        mode_label,
        malformed: config.malformed,
    }
}

/// Read-only status for `/approvals`: mode, yolo bits, session
/// grant count, allowlist size, and timeout — all from the same
/// snapshot the gate builds, so the report cannot drift from it.
pub struct ApprovalStatus {
    pub mode_label: String,
    pub yolo_effective: bool,
    pub frozen_yolo: bool,
    pub session_grants: usize,
    pub allowlist_count: usize,
    pub timeout: Duration,
    pub malformed: bool,
}

pub fn approval_status_snapshot(
    home: &Path,
    state: &ApprovalState,
    session: &SessionId,
) -> ApprovalStatus {
    let snapshot = build_policy_snapshot(home, state);
    let mut mode_label = snapshot.mode_label.to_owned();
    let raw_mode = read_profile_config(home)
        .value
        .get("approvals")
        .and_then(|a| a.get("mode"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if raw_mode == "smart" {
        mode_label = "smart (treated as manual)".to_owned();
    }
    ApprovalStatus {
        mode_label,
        yolo_effective: state.effective_yolo(),
        frozen_yolo: state.frozen_yolo(),
        session_grants: state.session_grant_count(session),
        allowlist_count: snapshot.policy.allowlist.len(),
        timeout: snapshot.timeout,
        malformed: snapshot.malformed,
    }
}

/// Same-directory temp file + fsync + rename, so config readers
/// never see a partial file (mirrors the TUI's atomic config writes).
fn atomic_write_file(path: &Path, data: &str) -> Result<(), String> {
    use std::io::Write;
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("cannot write {}: no file name", path.display()))?;
    let mut tmp = path.to_path_buf();
    tmp.set_file_name(format!("{file_name}.tmp-{}", std::process::id()));
    let write = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(data.as_bytes())?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644))?;
        }
        std::fs::rename(&tmp, path)
    })();
    match write {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(format!("cannot write {}: {e}", path.display()))
        }
    }
}

/// Persist `keys` into the top-level `command_allowlist` of the
/// profile's `config.yaml`: existing entries are kept (only-add),
/// the union is deduplicated and sorted. A malformed existing
/// config is refused rather than clobbered.
pub fn persist_allowlist_keys(home: &Path, keys: &[String]) -> Result<(), String> {
    let config = read_profile_config(home);
    if config.malformed {
        return Err(format!(
            "cannot persist allowlist: {} does not parse as a mapping",
            home.join("config.yaml").display()
        ));
    }
    let mut merged: BTreeSet<String> =
        config_string_list_top(&config.value, &["command_allowlist"])
            .into_iter()
            .collect();
    for key in keys {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            merged.insert(trimmed.to_owned());
        }
    }
    let mut root = config.value;
    if !root.is_object() {
        root = serde_json::json!({});
    }
    root.as_object_mut().expect("object ensured above").insert(
        "command_allowlist".to_owned(),
        serde_json::Value::Array(merged.into_iter().map(serde_json::Value::String).collect()),
    );
    let emitted = hermes_yaml::emit_yaml(&root)
        .map_err(|e| format!("cannot emit {}: {e}", home.join("config.yaml").display()))?;
    atomic_write_file(&home.join("config.yaml"), &emitted)
}

/// One approval ask handed from a turn task to the TUI runner:
/// the redacted request plus the oneshot that carries the answer.
pub struct PendingApprovalRequest {
    pub request: ApprovalRequest,
    pub reply: oneshot::Sender<ApprovalChoice>,
}

/// [`ApprovalPrompt`] bridging a turn task to the runner loop over
/// channels. A closed request channel or a dropped reply (runner
/// gone, card withdrawn) answers `Deny` — never `Allow`.
pub struct ChannelApprovalPrompt {
    tx: mpsc::Sender<PendingApprovalRequest>,
}

impl ChannelApprovalPrompt {
    pub fn new(tx: mpsc::Sender<PendingApprovalRequest>) -> Self {
        Self { tx }
    }
}

#[async_trait]
impl ApprovalPrompt for ChannelApprovalPrompt {
    async fn ask(&self, request: &ApprovalRequest) -> ApprovalDecision {
        match self.ask_choice(request).await {
            ApprovalChoice::Once | ApprovalChoice::Session | ApprovalChoice::Always => {
                ApprovalDecision::Allow
            }
            ApprovalChoice::Deny => ApprovalDecision::Deny,
        }
    }

    async fn ask_choice(&self, request: &ApprovalRequest) -> ApprovalChoice {
        let (reply_tx, reply_rx) = oneshot::channel();
        let pending = PendingApprovalRequest {
            request: request.clone(),
            reply: reply_tx,
        };
        if self.tx.send(pending).await.is_err() {
            return ApprovalChoice::Deny;
        }
        reply_rx.await.unwrap_or(ApprovalChoice::Deny)
    }
}

/// Error envelope mirroring `hermes-tools`' crate-private shape:
/// `{"error": msg, "content": msg, "is_error": true}`.
fn blocked_envelope(message: String) -> serde_json::Value {
    serde_json::json!({
        "error": message,
        "content": message,
        "is_error": true,
    })
}

fn blocked_hardline(assessment: &hermes_security::RiskAssessment) -> serde_json::Value {
    let reasons = assessment.reasons.join("; ");
    blocked_envelope(format!(
        "BLOCKED: hardline command denied ({reasons}). \
         This command is never allowed and was not run."
    ))
}

fn blocked_policy(assessment: &hermes_security::RiskAssessment) -> serde_json::Value {
    if assessment.sudo_stdin {
        return blocked_envelope(
            "BLOCKED: sudo password via stdin denied (no SUDO_PASSWORD configured). \
             The command was not run."
                .to_owned(),
        );
    }
    if !assessment.reasons.is_empty() {
        return blocked_envelope(format!(
            "BLOCKED: command denied by approval policy ({}). The command was not run.",
            assessment.reasons.join("; ")
        ));
    }
    blocked_envelope(
        "BLOCKED: command denied by approval policy. The command was not run.".to_owned(),
    )
}

fn blocked_timeout(timeout: Duration) -> serde_json::Value {
    blocked_envelope(format!(
        "BLOCKED: approval timed out after {timeout:?}; denied by default. \
         The command was not run."
    ))
}

/// Decorating registry gating `terminal` dispatches behind the
/// approval policy. See the module docs for the decision flow.
pub struct GatedRegistry {
    inner: Arc<dyn ToolRegistry>,
    prompt: Arc<dyn ApprovalPrompt>,
    state: Arc<ApprovalState>,
    profile_home: PathBuf,
    session_id: SessionId,
    cancel: Option<hermes_agent::CancellationToken>,
    timeout_override: Option<Duration>,
}

impl GatedRegistry {
    pub fn new(
        inner: Arc<dyn ToolRegistry>,
        prompt: Arc<dyn ApprovalPrompt>,
        state: Arc<ApprovalState>,
        profile_home: PathBuf,
        session_id: SessionId,
        cancel: Option<hermes_agent::CancellationToken>,
    ) -> Self {
        Self {
            inner,
            prompt,
            state,
            profile_home,
            session_id,
            cancel,
            timeout_override: None,
        }
    }

    /// Pin the prompt wait (tests inject millisecond timeouts).
    #[cfg(test)]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout_override = Some(timeout);
        self
    }

    async fn dispatch_terminal_inner(&self, call: ToolCall) -> ContractsResult<serde_json::Value> {
        self.inner.dispatch(call).await
    }
}

#[async_trait]
impl ToolRegistry for GatedRegistry {
    fn register(&self, spec: ToolSpec) -> ContractsResult<()> {
        self.inner.register(spec)
    }

    fn list(&self) -> Vec<ToolSpec> {
        self.inner.list()
    }

    fn describe(&self, name: &str) -> Option<ToolSpec> {
        self.inner.describe(name)
    }

    async fn dispatch(&self, call: ToolCall) -> ContractsResult<serde_json::Value> {
        if call.name != hermes_tools::TERMINAL_NAME {
            return self.inner.dispatch(call).await;
        }
        let Some(command) = call
            .arguments
            .get("command")
            .and_then(serde_json::Value::as_str)
            .filter(|c| !c.trim().is_empty())
        else {
            // Missing/empty command: delegate so the terminal tool
            // emits its own validation error verbatim.
            return self.dispatch_terminal_inner(call).await;
        };
        let command = command.to_owned();
        let snapshot = build_policy_snapshot(&self.profile_home, &self.state);
        let assessment = classify_command(&command);
        // Session-grant pre-check: an Ask whose reason keys are all
        // already granted this session dispatches without prompting.
        // ScanIncomplete never pre-grants (it is one-shot only).
        if assessment.risk != RiskClass::ScanIncomplete
            && decide(&command, &assessment, &snapshot.policy) == ApprovalDecision::Ask
            && self
                .state
                .has_all_grants(&self.session_id, &assessment.reasons)
        {
            return self.dispatch_terminal_inner(call).await;
        }
        match decide(&command, &assessment, &snapshot.policy) {
            ApprovalDecision::Allow => self.dispatch_terminal_inner(call).await,
            ApprovalDecision::Deny => {
                if assessment.risk == RiskClass::Hardline {
                    Ok(blocked_hardline(&assessment))
                } else {
                    Ok(blocked_policy(&assessment))
                }
            }
            ApprovalDecision::Ask => {
                let request = ApprovalRequest {
                    command: hermes_security::RegexSecretScanner::new().redact_text(&command),
                    risk: assessment.risk,
                    reasons: assessment.reasons.clone(),
                };
                let timeout = self.timeout_override.unwrap_or(snapshot.timeout);
                let prompt_future = self.prompt.ask_choice(&request);
                tokio::pin!(prompt_future);
                let choice = tokio::select! {
                    biased;
                    cancelled = async {
                        match &self.cancel {
                            Some(token) => token.cancelled().await,
                            None => std::future::pending::<()>().await,
                        }
                    } => {
                        let _ = cancelled;
                        return Ok(blocked_envelope(BLOCKED_WITHDRAWN.to_owned()));
                    }
                    _ = tokio::time::sleep(timeout) => {
                        return Ok(blocked_timeout(timeout));
                    }
                    choice = &mut prompt_future => choice,
                };
                let choice = if assessment.risk == RiskClass::ScanIncomplete
                    && matches!(choice, ApprovalChoice::Session | ApprovalChoice::Always)
                {
                    ApprovalChoice::Once
                } else {
                    choice
                };
                match choice {
                    ApprovalChoice::Once => self.dispatch_terminal_inner(call).await,
                    ApprovalChoice::Session => {
                        self.state
                            .grant_session(&self.session_id, &assessment.reasons);
                        self.dispatch_terminal_inner(call).await
                    }
                    ApprovalChoice::Always => {
                        self.state
                            .grant_session(&self.session_id, &assessment.reasons);
                        if let Err(e) =
                            persist_allowlist_keys(&self.profile_home, &assessment.reasons)
                        {
                            eprintln!(
                                "warning: approval granted but allowlist was not persisted: {e}"
                            );
                        }
                        self.dispatch_terminal_inner(call).await
                    }
                    ApprovalChoice::Deny => Ok(blocked_envelope(BLOCKED_USER_DENY.to_owned())),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_contracts::ContractsResult;
    use std::sync::Mutex as StdMutex;

    /// Inner registry spy: records every dispatched call.
    struct SpyRegistry {
        calls: StdMutex<Vec<ToolCall>>,
    }

    impl SpyRegistry {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: StdMutex::new(Vec::new()),
            })
        }
        fn count(&self) -> usize {
            self.calls.lock().unwrap().len()
        }
        fn envelope(&self) -> serde_json::Value {
            self.calls
                .lock()
                .unwrap()
                .last()
                .cloned()
                .map(|c| c.arguments)
                .unwrap_or(serde_json::Value::Null)
        }
    }

    #[async_trait]
    impl ToolRegistry for SpyRegistry {
        fn register(&self, _spec: ToolSpec) -> ContractsResult<()> {
            Ok(())
        }
        fn list(&self) -> Vec<ToolSpec> {
            vec![ToolSpec {
                name: hermes_tools::TERMINAL_NAME.to_owned(),
                description: "terminal".to_owned(),
                parameters: serde_json::json!({"type": "object"}),
            }]
        }
        fn describe(&self, name: &str) -> Option<ToolSpec> {
            (name == hermes_tools::TERMINAL_NAME).then(|| ToolSpec {
                name: name.to_owned(),
                description: "terminal".to_owned(),
                parameters: serde_json::json!({"type": "object"}),
            })
        }
        async fn dispatch(&self, call: ToolCall) -> ContractsResult<serde_json::Value> {
            self.calls.lock().unwrap().push(call);
            Ok(serde_json::json!({"content": "ran", "is_error": false}))
        }
    }

    struct ChoicePrompt {
        calls: StdMutex<usize>,
        choice: ApprovalChoice,
    }

    impl ChoicePrompt {
        fn new(choice: ApprovalChoice) -> Arc<Self> {
            Arc::new(Self {
                calls: StdMutex::new(0),
                choice,
            })
        }
        fn count(&self) -> usize {
            *self.calls.lock().unwrap()
        }
    }

    #[async_trait]
    impl ApprovalPrompt for ChoicePrompt {
        async fn ask(&self, _request: &ApprovalRequest) -> ApprovalDecision {
            ApprovalDecision::Deny
        }
        async fn ask_choice(&self, _request: &ApprovalRequest) -> ApprovalChoice {
            *self.calls.lock().unwrap() += 1;
            self.choice
        }
    }

    /// Prompt that never answers (timeout/cancel races always win).
    struct PendingPrompt;

    #[async_trait]
    impl ApprovalPrompt for PendingPrompt {
        async fn ask(&self, _request: &ApprovalRequest) -> ApprovalDecision {
            std::future::pending::<ApprovalDecision>().await
        }
        async fn ask_choice(&self, _request: &ApprovalRequest) -> ApprovalChoice {
            std::future::pending::<ApprovalChoice>().await
        }
    }

    fn terminal_call(command: &str) -> ToolCall {
        ToolCall {
            name: hermes_tools::TERMINAL_NAME.to_owned(),
            arguments: serde_json::json!({"command": command}),
        }
    }

    fn gated(
        home: &Path,
        spy: &Arc<SpyRegistry>,
        prompt: Arc<dyn ApprovalPrompt>,
        state: Arc<ApprovalState>,
    ) -> GatedRegistry {
        GatedRegistry::new(
            spy.clone(),
            prompt,
            state,
            home.to_path_buf(),
            SessionId::new("s-turn-1"),
            None,
        )
    }

    fn blocked_text(value: &serde_json::Value) -> String {
        value
            .get("error")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }

    #[tokio::test]
    async fn safe_command_runs_without_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Deny);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let out = reg.dispatch(terminal_call("ls -la")).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(spy.count(), 1);
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn dangerous_once_runs_after_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Once);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(spy.count(), 1);
        assert_eq!(prompt.count(), 1);
    }

    #[tokio::test]
    async fn dangerous_deny_blocks_without_invoking_handler() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Deny);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert_eq!(out["is_error"], true);
        assert!(
            blocked_text(&out).starts_with("BLOCKED: user denied"),
            "{}",
            blocked_text(&out)
        );
        assert_eq!(spy.count(), 0);
    }

    #[tokio::test]
    async fn hardline_denied_even_when_prompt_allows_and_yolo_on() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Once);
        let state = Arc::new(ApprovalState::new(true));
        let reg = gated(dir.path(), &spy, prompt.clone(), state);
        let out = reg.dispatch(terminal_call("rm -rf /")).await.unwrap();
        assert!(
            blocked_text(&out).starts_with("BLOCKED: hardline"),
            "{}",
            blocked_text(&out)
        );
        assert_eq!(spy.count(), 0);
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn deny_glob_denied_under_yolo() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "approvals:\n  deny:\n    - 'rm -rf *'\n",
        )
        .unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Once);
        let state = Arc::new(ApprovalState::new(true));
        let reg = gated(dir.path(), &spy, prompt.clone(), state);
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert!(
            blocked_text(&out).starts_with("BLOCKED:"),
            "{}",
            blocked_text(&out)
        );
        assert_eq!(spy.count(), 0);
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn allowlist_exact_hit_runs_without_prompt() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "command_allowlist:\n  - 'rm -rf build/'\n",
        )
        .unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Deny);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn session_grant_skips_second_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Session);
        let state = Arc::new(ApprovalState::default());
        let reg = gated(dir.path(), &spy, prompt.clone(), state.clone());
        reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert_eq!(spy.count(), 2);
        assert_eq!(prompt.count(), 1);
        assert!(state.session_grant_count(&SessionId::new("s-turn-1")) > 0);
    }

    #[tokio::test]
    async fn always_persists_sorted_keys_only_add() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  default: gpt-4o-mini\ncommand_allowlist:\n  - 'ls -la'\n",
        )
        .unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Always);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        let text = std::fs::read_to_string(dir.path().join("config.yaml")).unwrap();
        let value = hermes_yaml::parse_yaml_to_value(&text).unwrap();
        let keys: Vec<&str> = value["command_allowlist"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        assert_eq!(keys, vec!["ls -la", "recursive delete"]);
        assert_eq!(value["model"]["default"], "gpt-4o-mini");
    }

    #[tokio::test]
    async fn prompt_timeout_blocks_with_timeout_text() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let reg = gated(
            dir.path(),
            &spy,
            Arc::new(PendingPrompt),
            Arc::new(ApprovalState::default()),
        )
        .with_timeout(Duration::from_millis(50));
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert!(
            blocked_text(&out).contains("timed out"),
            "{}",
            blocked_text(&out)
        );
        assert_eq!(spy.count(), 0);
    }

    #[tokio::test]
    async fn prefired_cancel_blocks_with_withdrawn_text() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let token = hermes_agent::CancellationToken::new();
        token.cancel();
        let reg = GatedRegistry::new(
            spy.clone(),
            Arc::new(PendingPrompt),
            Arc::new(ApprovalState::default()),
            dir.path().to_path_buf(),
            SessionId::new("s-turn-1"),
            Some(token),
        )
        .with_timeout(Duration::from_secs(5));
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        let text = blocked_text(&out);
        assert!(text.contains("withdrawn"), "{text}");
        assert_ne!(text, BLOCKED_USER_DENY);
        assert_eq!(spy.count(), 0);
    }

    #[tokio::test]
    async fn closed_channel_prompt_denies() {
        let (tx, rx) = mpsc::channel::<PendingApprovalRequest>(1);
        drop(rx);
        let prompt = ChannelApprovalPrompt::new(tx);
        let request = ApprovalRequest {
            command: "rm -rf build/".to_owned(),
            risk: RiskClass::Dangerous,
            reasons: vec!["recursive delete".to_owned()],
        };
        assert_eq!(prompt.ask_choice(&request).await, ApprovalChoice::Deny);
        // Through the gate: BLOCKED user-deny text, handler untouched.
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let (tx2, rx2) = mpsc::channel::<PendingApprovalRequest>(1);
        drop(rx2);
        let reg = gated(
            dir.path(),
            &spy,
            Arc::new(ChannelApprovalPrompt::new(tx2)),
            Arc::new(ApprovalState::default()),
        );
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert!(
            blocked_text(&out).starts_with("BLOCKED: user denied"),
            "{}",
            blocked_text(&out)
        );
        assert_eq!(spy.count(), 0);
    }

    #[tokio::test]
    async fn missing_command_delegates_to_inner() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Deny);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let call = ToolCall {
            name: hermes_tools::TERMINAL_NAME.to_owned(),
            arguments: serde_json::json!({}),
        };
        let out = reg.dispatch(call).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(spy.count(), 1);
        assert_eq!(prompt.count(), 0);
        let _ = spy.envelope();
    }

    #[tokio::test]
    async fn non_terminal_delegates_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Deny);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let call = ToolCall {
            name: "read_file".to_owned(),
            arguments: serde_json::json!({"command": "rm -rf /"}),
        };
        let out = reg.dispatch(call).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn yolo_allows_dangerous_without_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Deny);
        let state = Arc::new(ApprovalState::new(true));
        let reg = gated(dir.path(), &spy, prompt.clone(), state);
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn malformed_config_fails_closed_unattended() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.yaml"), "approvals: [unclosed\n").unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Once);
        let reg = gated(
            dir.path(),
            &spy,
            prompt.clone(),
            Arc::new(ApprovalState::default()),
        );
        let out = reg.dispatch(terminal_call("rm -rf build/")).await.unwrap();
        assert!(
            blocked_text(&out).starts_with("BLOCKED:"),
            "{}",
            blocked_text(&out)
        );
        assert_eq!(spy.count(), 0);
        assert_eq!(prompt.count(), 0);
    }

    #[tokio::test]
    async fn scan_incomplete_session_answer_is_coerced_to_once() {
        let dir = tempfile::tempdir().unwrap();
        let spy = SpyRegistry::new();
        let prompt = ChoicePrompt::new(ApprovalChoice::Session);
        let state = Arc::new(ApprovalState::default());
        let reg = gated(dir.path(), &spy, prompt.clone(), state.clone());
        let big = "x".repeat(200_000);
        let out = reg.dispatch(terminal_call(&big)).await.unwrap();
        assert_eq!(out["content"], "ran");
        assert_eq!(state.session_grant_count(&SessionId::new("s-turn-1")), 0);
    }
}
