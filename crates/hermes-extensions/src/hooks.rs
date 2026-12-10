//! Lifecycle hook registry with a consent gate (Python
//! `hermes_cli/lifecycle.py`, `hermes_cli/plugins_dispatch.py`,
//! `agent/shell_hooks.py`).
//!
//! Dispatch semantics ported from Python:
//!
//! - **Observers** (most events): every callback runs, exceptions are
//!   isolated and recorded, results collected. Fail-open.
//! - **`pre_tool_call`**: fail-closed. A timeout or raise blocks the tool
//!   call naming the owning plugin; a `{"action": "block"}` directive
//!   blocks with the hook's reason. `modify`/`approve` pass through.
//! - **Transform hooks** (`transform_llm_output` etc.): first non-null
//!   result wins.
//! - **`transform_api_error_classification`**: run all, first non-null
//!   classification wins.
//!
//! Shell hooks additionally require consent: [`ConsentGate`] denies by
//! default, so an unconsented shell hook is skipped (and the skip is
//! recorded) rather than armed. No gate implementation ever prompts —
//! non-interactive surfaces (gateway/cron) must not ask a human.

use std::collections::HashSet;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

use crate::error::{ExtensionError, Result};

/// Default per-callback timeout (Python `hook_callback_timeout` = 30s).
pub const DEFAULT_HOOK_TIMEOUT: Duration = Duration::from_secs(30);

/// Lifecycle hook events — the Python `VALID_HOOKS` set
/// (`hermes_cli/plugins.py`), as a typed enum. Wire names are the exact
/// Python strings; unknown names are rejected by [`HookEvent::from_name`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookEvent {
    /// Before a tool executes; may block/modify/approve. Fail-closed.
    PreToolCall,
    /// Observer fired right after approval, before execution.
    OnToolStart,
    /// After a tool ran; result available.
    PostToolCall,
    /// First-non-null transform of terminal output.
    TransformTerminalOutput,
    /// First-non-null transform of a tool result.
    TransformToolResult,
    /// First-non-null replacement LLM output string.
    TransformLlmOutput,
    /// Before an LLM call; may add context or block.
    PreLlmCall,
    /// After an LLM call.
    PostLlmCall,
    /// Streaming observer: stream started.
    OnStreamStart,
    /// Streaming observer: delta chunk.
    OnStreamDelta,
    /// Streaming observer: stream ended.
    OnStreamEnd,
    /// Streaming observer: interim assistant message.
    OnInterimMessage,
    /// Before verify/finish; may ask to continue.
    PreVerify,
    /// Before an API request.
    PreApiRequest,
    /// After an API request.
    PostApiRequest,
    /// API request failed.
    ApiRequestError,
    /// Before an auxiliary LLM call.
    PreAuxiliaryCall,
    /// After an auxiliary LLM call.
    PostAuxiliaryCall,
    /// Run-all error classification override.
    TransformApiErrorClassification,
    /// Session started.
    OnSessionStart,
    /// Session ended (per-turn observer).
    OnSessionEnd,
    /// Session finalized (last chance; user-facing messages).
    OnSessionFinalize,
    /// Session reset.
    OnSessionReset,
    /// Session deleted.
    OnSessionDelete,
    /// Local session created/opened before its first turn.
    OnSessionOpen,
    /// Skill lifecycle fact.
    OnSkillLifecycle,
    /// Subagent spawned.
    SubagentStart,
    /// Subagent stopped.
    SubagentStop,
    /// Before gateway dispatch of an incoming message.
    PreGatewayDispatch,
    /// After gateway admission.
    PostGatewayAdmission,
    /// Agent loop interrupted mid-turn.
    AgentLoopStopped,
    /// Approval requested (observer).
    PreApprovalRequest,
    /// Approval decided (observer).
    PostApprovalResponse,
    /// Human-input prompt opened (observer).
    OnHumanInputRequest,
    /// Human-input prompt resolved (observer).
    OnHumanInputResolved,
    /// Session prompt opened for viewers (observer).
    OnSessionPrompt,
    /// Session prompt settled (observer).
    OnSessionPromptSettled,
    /// Group-chat room member activity (observer).
    OnRoomMemberActivity,
    /// Before transcription runs; may mutate prompt/language/model.
    PreTranscription,
    /// Kanban task claimed (observer).
    KanbanTaskClaimed,
    /// Kanban task completed (observer).
    KanbanTaskCompleted,
    /// Kanban task blocked (observer).
    KanbanTaskBlocked,
    /// Kanban worker spawned (observer).
    OnKanbanWorkerSpawned,
    /// Kanban worker exited (observer).
    OnKanbanWorkerExited,
    /// Kanban stale claim reclaimed (observer).
    OnKanbanWorkerStaleClaim,
    /// Kanban task row updated (observer).
    OnKanbanTaskUpdated,
    /// Kanban dispatch tick finished (observer).
    OnKanbanDispatchTick,
    /// Gateway platform-boundary event (observer).
    GatewayPlatformEvent,
    /// Before a slash-command handler (observer in v1).
    PreCommand,
    /// After a committed compaction (observer).
    PostCompaction,
    /// After a curator pass (observer).
    PostCuratorRun,
}

impl HookEvent {
    /// All events, in declaration order.
    pub const ALL: &[HookEvent] = &[
        HookEvent::PreToolCall,
        HookEvent::OnToolStart,
        HookEvent::PostToolCall,
        HookEvent::TransformTerminalOutput,
        HookEvent::TransformToolResult,
        HookEvent::TransformLlmOutput,
        HookEvent::PreLlmCall,
        HookEvent::PostLlmCall,
        HookEvent::OnStreamStart,
        HookEvent::OnStreamDelta,
        HookEvent::OnStreamEnd,
        HookEvent::OnInterimMessage,
        HookEvent::PreVerify,
        HookEvent::PreApiRequest,
        HookEvent::PostApiRequest,
        HookEvent::ApiRequestError,
        HookEvent::PreAuxiliaryCall,
        HookEvent::PostAuxiliaryCall,
        HookEvent::TransformApiErrorClassification,
        HookEvent::OnSessionStart,
        HookEvent::OnSessionEnd,
        HookEvent::OnSessionFinalize,
        HookEvent::OnSessionReset,
        HookEvent::OnSessionDelete,
        HookEvent::OnSessionOpen,
        HookEvent::OnSkillLifecycle,
        HookEvent::SubagentStart,
        HookEvent::SubagentStop,
        HookEvent::PreGatewayDispatch,
        HookEvent::PostGatewayAdmission,
        HookEvent::AgentLoopStopped,
        HookEvent::PreApprovalRequest,
        HookEvent::PostApprovalResponse,
        HookEvent::OnHumanInputRequest,
        HookEvent::OnHumanInputResolved,
        HookEvent::OnSessionPrompt,
        HookEvent::OnSessionPromptSettled,
        HookEvent::OnRoomMemberActivity,
        HookEvent::PreTranscription,
        HookEvent::KanbanTaskClaimed,
        HookEvent::KanbanTaskCompleted,
        HookEvent::KanbanTaskBlocked,
        HookEvent::OnKanbanWorkerSpawned,
        HookEvent::OnKanbanWorkerExited,
        HookEvent::OnKanbanWorkerStaleClaim,
        HookEvent::OnKanbanTaskUpdated,
        HookEvent::OnKanbanDispatchTick,
        HookEvent::GatewayPlatformEvent,
        HookEvent::PreCommand,
        HookEvent::PostCompaction,
        HookEvent::PostCuratorRun,
    ];

    /// Exact Python wire name.
    pub fn as_str(&self) -> &'static str {
        match self {
            HookEvent::PreToolCall => "pre_tool_call",
            HookEvent::OnToolStart => "on_tool_start",
            HookEvent::PostToolCall => "post_tool_call",
            HookEvent::TransformTerminalOutput => "transform_terminal_output",
            HookEvent::TransformToolResult => "transform_tool_result",
            HookEvent::TransformLlmOutput => "transform_llm_output",
            HookEvent::PreLlmCall => "pre_llm_call",
            HookEvent::PostLlmCall => "post_llm_call",
            HookEvent::OnStreamStart => "on_stream_start",
            HookEvent::OnStreamDelta => "on_stream_delta",
            HookEvent::OnStreamEnd => "on_stream_end",
            HookEvent::OnInterimMessage => "on_interim_message",
            HookEvent::PreVerify => "pre_verify",
            HookEvent::PreApiRequest => "pre_api_request",
            HookEvent::PostApiRequest => "post_api_request",
            HookEvent::ApiRequestError => "api_request_error",
            HookEvent::PreAuxiliaryCall => "pre_auxiliary_call",
            HookEvent::PostAuxiliaryCall => "post_auxiliary_call",
            HookEvent::TransformApiErrorClassification => "transform_api_error_classification",
            HookEvent::OnSessionStart => "on_session_start",
            HookEvent::OnSessionEnd => "on_session_end",
            HookEvent::OnSessionFinalize => "on_session_finalize",
            HookEvent::OnSessionReset => "on_session_reset",
            HookEvent::OnSessionDelete => "on_session_delete",
            HookEvent::OnSessionOpen => "on_session_open",
            HookEvent::OnSkillLifecycle => "on_skill_lifecycle",
            HookEvent::SubagentStart => "subagent_start",
            HookEvent::SubagentStop => "subagent_stop",
            HookEvent::PreGatewayDispatch => "pre_gateway_dispatch",
            HookEvent::PostGatewayAdmission => "post_gateway_admission",
            HookEvent::AgentLoopStopped => "agent_loop_stopped",
            HookEvent::PreApprovalRequest => "pre_approval_request",
            HookEvent::PostApprovalResponse => "post_approval_response",
            HookEvent::OnHumanInputRequest => "on_human_input_request",
            HookEvent::OnHumanInputResolved => "on_human_input_resolved",
            HookEvent::OnSessionPrompt => "on_session_prompt",
            HookEvent::OnSessionPromptSettled => "on_session_prompt_settled",
            HookEvent::OnRoomMemberActivity => "on_room_member_activity",
            HookEvent::PreTranscription => "pre_transcription",
            HookEvent::KanbanTaskClaimed => "kanban_task_claimed",
            HookEvent::KanbanTaskCompleted => "kanban_task_completed",
            HookEvent::KanbanTaskBlocked => "kanban_task_blocked",
            HookEvent::OnKanbanWorkerSpawned => "on_kanban_worker_spawned",
            HookEvent::OnKanbanWorkerExited => "on_kanban_worker_exited",
            HookEvent::OnKanbanWorkerStaleClaim => "on_kanban_worker_stale_claim",
            HookEvent::OnKanbanTaskUpdated => "on_kanban_task_updated",
            HookEvent::OnKanbanDispatchTick => "on_kanban_dispatch_tick",
            HookEvent::GatewayPlatformEvent => "gateway_platform_event",
            HookEvent::PreCommand => "pre_command",
            HookEvent::PostCompaction => "post_compaction",
            HookEvent::PostCuratorRun => "post_curator_run",
        }
    }

    /// Parse a Python wire name; unknown names are a typed error.
    pub fn from_name(name: &str) -> Result<Self> {
        HookEvent::ALL
            .iter()
            .find(|e| e.as_str() == name)
            .copied()
            .ok_or_else(|| ExtensionError::Hook(format!("unknown hook event: {name:?}")))
    }

    /// True only for `pre_tool_call`: timeout/raise fails closed there.
    pub fn is_fail_closed_on_error(&self) -> bool {
        matches!(self, HookEvent::PreToolCall)
    }

    /// True for transforms where the first non-null result wins and
    /// remaining callbacks do not run.
    pub fn is_first_wins(&self) -> bool {
        matches!(
            self,
            HookEvent::TransformLlmOutput
                | HookEvent::TransformToolResult
                | HookEvent::TransformTerminalOutput
        )
    }

    /// True when Python refuses shell-hook registration for this event
    /// (the shell response parser has no channel for its directive).
    pub fn shell_supported(&self) -> bool {
        !matches!(self, HookEvent::TransformApiErrorClassification)
    }
}

/// One hook callback. Returns a JSON value: `null` means "no directive /
/// go on"; objects may carry directives understood by the dispatcher
/// (e.g. `{"action": "block", "reason": "..."}` for `pre_tool_call`).
#[async_trait::async_trait]
pub trait HookCallback: Send + Sync {
    /// Handle one dispatch. Errors are isolated by the registry.
    async fn invoke(&self, event: HookEvent, payload: &Value) -> Result<Value>;
}

/// Outcome of one `pre_tool_call` block: who blocked, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockedInfo {
    /// Owning plugin/command name.
    pub owner: String,
    /// Block reason (hook-supplied or synthesized on timeout/error).
    pub reason: String,
}

/// Recorded result of one dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct HookOutcome {
    /// Set when a fail-closed hook blocked the operation.
    pub blocked: Option<BlockedInfo>,
    /// First non-null transform result (first-wins and run-all events).
    pub chosen: Option<Value>,
    /// Every non-null result as `(owner, value)` in callback order.
    /// For `pre_tool_call` this includes modify/approve directives seen
    /// before any block.
    pub results: Vec<(String, Value)>,
    /// Isolated callback failures as `(owner, message)` — timeouts and
    /// raised errors for fail-open events land here.
    pub errors: Vec<(String, String)>,
}

/// Registration record inside the registry.
struct Registration {
    owner: String,
    event: HookEvent,
    matcher: Option<String>,
    callback: Arc<dyn HookCallback>,
}

/// Lifecycle hook registry. Registration order is dispatch order.
pub struct HookRegistry {
    registrations: Vec<Registration>,
    timeout: Duration,
}

impl Default for HookRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HookRegistry {
    /// Empty registry with the default 30s per-callback timeout.
    pub fn new() -> Self {
        Self {
            registrations: Vec::new(),
            timeout: DEFAULT_HOOK_TIMEOUT,
        }
    }

    /// Registry with a custom per-callback timeout.
    pub fn with_timeout(timeout: Duration) -> Self {
        Self {
            registrations: Vec::new(),
            timeout,
        }
    }

    /// Register a plugin callback for `event` under `owner`.
    pub fn register(
        &mut self,
        owner: impl Into<String>,
        event: HookEvent,
        callback: Arc<dyn HookCallback>,
    ) {
        self.registrations.push(Registration {
            owner: owner.into(),
            event,
            matcher: None,
            callback,
        });
    }

    /// Cheap "does anything consume this event" check (Python `has_hook`);
    /// matcher-agnostic, used to skip dispatch cost entirely.
    pub fn has_hook(&self, event: HookEvent) -> bool {
        self.registrations.iter().any(|r| r.event == event)
    }

    /// Number of registrations.
    pub fn len(&self) -> usize {
        self.registrations.len()
    }

    /// True when no registrations exist.
    pub fn is_empty(&self) -> bool {
        self.registrations.is_empty()
    }

    /// Dispatch `payload` to every matching callback for `event`.
    ///
    /// Matcher rule (shell hooks): a registration with a matcher fires
    /// only when the payload's tool name (`tool_name`, else
    /// `tool.name`) full-matches the matcher regex; an invalid regex
    /// falls back to literal equality (Python behaviour). A matcher with
    /// no tool name in the payload does not fire.
    pub async fn dispatch(&self, event: HookEvent, payload: &Value) -> HookOutcome {
        let mut outcome = HookOutcome {
            blocked: None,
            chosen: None,
            results: Vec::new(),
            errors: Vec::new(),
        };
        let tool_name = extract_tool_name(payload);
        for registration in &self.registrations {
            if registration.event != event {
                continue;
            }
            if let Some(matcher) = &registration.matcher {
                let Some(name) = tool_name.as_deref() else {
                    continue;
                };
                if !matcher_matches(matcher, name) {
                    continue;
                }
            }
            let invoked =
                tokio::time::timeout(self.timeout, registration.callback.invoke(event, payload))
                    .await;
            let value = match invoked {
                Ok(Ok(v)) => v,
                Ok(Err(e)) => {
                    if event.is_fail_closed_on_error() {
                        outcome.blocked = Some(BlockedInfo {
                            owner: registration.owner.clone(),
                            reason: format!(
                                "{} plugin callback failed closed: {e}",
                                registration.owner
                            ),
                        });
                        return outcome;
                    }
                    outcome
                        .errors
                        .push((registration.owner.clone(), e.to_string()));
                    continue;
                }
                Err(_elapsed) => {
                    if event.is_fail_closed_on_error() {
                        outcome.blocked = Some(BlockedInfo {
                            owner: registration.owner.clone(),
                            reason: format!(
                                "{} pre_tool_call plugin callback timed out or is still running",
                                registration.owner
                            ),
                        });
                        return outcome;
                    }
                    outcome.errors.push((
                        registration.owner.clone(),
                        "hook callback timed out".to_string(),
                    ));
                    continue;
                }
            };
            if value.is_null() {
                continue;
            }
            // pre_tool_call block directive (Hermes or Claude dialect).
            if event.is_fail_closed_on_error()
                && let Some(reason) = block_directive_reason(&value)
            {
                outcome.blocked = Some(BlockedInfo {
                    owner: registration.owner.clone(),
                    reason,
                });
                return outcome;
            }
            let first = outcome.chosen.is_none();
            if first {
                outcome.chosen = Some(value.clone());
            }
            outcome.results.push((registration.owner.clone(), value));
            if event.is_first_wins() && first {
                return outcome;
            }
        }
        outcome
    }
}

/// Tool name for matcher filtering: `tool_name`, else `tool.name`.
fn extract_tool_name(payload: &Value) -> Option<String> {
    if let Some(name) = payload.get("tool_name").and_then(Value::as_str) {
        return Some(name.to_string());
    }
    payload
        .get("tool")
        .and_then(|t| t.get("name"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Regex fullmatch with literal fallback on invalid patterns.
pub fn matcher_matches(matcher: &str, tool_name: &str) -> bool {
    match regex::Regex::new(matcher) {
        Ok(re) => {
            re.is_match(tool_name) && {
                // `fullmatch` semantics: the match must span the whole name.
                re.find(tool_name)
                    .is_some_and(|m| m.start() == 0 && m.end() == tool_name.len())
            }
        }
        Err(_) => matcher == tool_name,
    }
}

/// Block reason from a hook result in either dialect, if blocking.
fn block_directive_reason(value: &Value) -> Option<String> {
    let action = value.get("action").and_then(Value::as_str);
    let decision = value.get("decision").and_then(Value::as_str);
    let blocking = action == Some("block") || decision == Some("block");
    if !blocking {
        return None;
    }
    let reason = value
        .get("reason")
        .or_else(|| value.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("blocked by hook");
    Some(reason.to_string())
}

/// Answer from a [`ConsentGate`] for one shell-hook spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Consent {
    /// The hook may be armed.
    Granted,
    /// The hook must not be armed; carries the recorded reason.
    Denied {
        /// Why consent was denied (always recorded by the wirer).
        reason: String,
    },
}

/// Consent check for shell hooks (Python `_consented` in
/// `agent/shell_hooks.py`). Implementations are synchronous and must
/// never prompt: interactive approval happens outside this trait (CLI
/// `--accept-hooks` / allowlist file owned by the integrator), and
/// non-interactive surfaces simply deny.
pub trait ConsentGate: Send + Sync {
    /// Decide whether `spec` may be armed.
    fn check(&self, spec: &ShellHookSpec) -> Consent;
}

/// Deny every shell hook. The safe default for gateway/cron/headless
/// surfaces and the crate's default stance ("deny by default when
/// unconsented").
#[derive(Debug, Default, Clone, Copy)]
pub struct DenyAllConsent;

impl ConsentGate for DenyAllConsent {
    fn check(&self, _spec: &ShellHookSpec) -> Consent {
        Consent::Denied {
            reason: "no consent gate configured (deny by default)".to_string(),
        }
    }
}

/// Allowlist gate: a spec is granted when `(event, command)` is in the
/// allowlist, or when `auto_accept` is set (Python
/// `hooks_auto_accept` / `HERMES_ACCEPT_HOOKS`). Everything else denies
/// with a recorded reason.
#[derive(Debug, Clone, Default)]
pub struct AllowListConsent {
    /// Consented `(event wire name, command)` pairs.
    pub allowed: HashSet<(String, String)>,
    /// Grant everything (explicit operator opt-in only).
    pub auto_accept: bool,
}

impl AllowListConsent {
    /// Gate from explicit pairs, no auto-accept.
    pub fn new(allowed: Vec<(String, String)>) -> Self {
        Self {
            allowed: allowed.into_iter().collect(),
            auto_accept: false,
        }
    }

    /// Gate that grants everything (operator opt-in; use sparingly).
    pub fn auto_accept_all() -> Self {
        Self {
            allowed: HashSet::new(),
            auto_accept: true,
        }
    }
}

impl ConsentGate for AllowListConsent {
    fn check(&self, spec: &ShellHookSpec) -> Consent {
        if self.auto_accept {
            return Consent::Granted;
        }
        let key = (spec.event.as_str().to_string(), spec.command.clone());
        if self.allowed.contains(&key) {
            Consent::Granted
        } else {
            Consent::Denied {
                reason: format!(
                    "shell hook for {} ({}) not allowlisted; skipped (deny by default)",
                    spec.event.as_str(),
                    spec.command
                ),
            }
        }
    }
}

/// One configured shell hook (Python `hooks:` config entry). The command
/// is a fixed argv (`command` + `args`); no shell is involved, which is
/// a deliberate hardening deviation from Python's shell-string commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellHookSpec {
    /// Event to fire on.
    pub event: HookEvent,
    /// Optional tool-name regex (fullmatch; literal fallback).
    pub matcher: Option<String>,
    /// Program to run (fixed argv head).
    pub command: String,
    /// Fixed arguments.
    pub args: Vec<String>,
    /// Per-run timeout.
    pub timeout: Duration,
    /// When true, spawn/timeout/garbage-output failures block
    /// `pre_tool_call` instead of failing open.
    pub fail_closed: bool,
}

impl ShellHookSpec {
    /// Validate before consent/wiring: shell-supported event, non-empty
    /// command.
    pub fn validate(&self) -> Result<()> {
        if !self.event.shell_supported() {
            return Err(ExtensionError::Hook(format!(
                "shell hooks cannot target {} (no directive channel)",
                self.event.as_str()
            )));
        }
        if self.command.trim().is_empty() {
            return Err(ExtensionError::Hook(
                "shell hook command must not be empty".to_string(),
            ));
        }
        Ok(())
    }

    /// Owner label used in outcomes and block messages.
    pub fn owner(&self) -> String {
        format!("shell:{}", self.command)
    }
}

/// What [`wire_shell_hooks`] did, including every recorded skip.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct WireReport {
    /// Owner labels successfully armed.
    pub wired: Vec<String>,
    /// `(owner, reason)` for specs refused by validation or consent.
    pub skipped: Vec<(String, String)>,
}

/// Validate + consent-check each spec and arm the survivors as command
/// callbacks. Invalid or unconsented specs are skipped with recorded
/// reasons — never armed, never panicking on bad config.
pub fn wire_shell_hooks(
    registry: &mut HookRegistry,
    specs: &[ShellHookSpec],
    gate: &dyn ConsentGate,
) -> WireReport {
    let mut report = WireReport::default();
    for spec in specs {
        let owner = spec.owner();
        if let Err(e) = spec.validate() {
            report.skipped.push((owner, e.to_string()));
            continue;
        }
        match gate.check(spec) {
            Consent::Granted => {
                let callback = Arc::new(CommandHookCallback::new(spec.clone()));
                registry.registrations.push(Registration {
                    owner: owner.clone(),
                    event: spec.event,
                    matcher: spec.matcher.clone(),
                    callback,
                });
                report.wired.push(owner);
            }
            Consent::Denied { reason } => {
                report.skipped.push((owner, reason));
            }
        }
    }
    report
}

/// [`HookCallback`] that runs a fixed-argv command, feeding the payload
/// as JSON on stdin and interpreting stdout/exit code like Python
/// `shell_hooks.py`: exit 2 blocks `pre_tool_call`; stdout JSON may use
/// either the Hermes (`action`) or Claude (`decision`) dialect;
/// spawn/timeout fails open unless `fail_closed`; garbage output blocks
/// only when `fail_closed`. Environment is scrubbed to `PATH` only.
pub struct CommandHookCallback {
    spec: ShellHookSpec,
}

impl CommandHookCallback {
    /// Callback for one validated spec.
    pub fn new(spec: ShellHookSpec) -> Self {
        Self { spec }
    }
}

#[async_trait::async_trait]
impl HookCallback for CommandHookCallback {
    async fn invoke(&self, event: HookEvent, payload: &Value) -> Result<Value> {
        let stdin_payload = shell_stdin_payload(event, payload);
        let run = run_command(&self.spec, &stdin_payload);
        let output = match tokio::time::timeout(self.spec.timeout, run).await {
            Ok(Ok(output)) => output,
            Ok(Err(e)) => {
                // Spawn failure.
                if self.spec.fail_closed && event.is_fail_closed_on_error() {
                    // Return a block directive so the registry fails closed
                    // with this owner's name attached.
                    return Ok(json!({
                        "action": "block",
                        "reason": format!("shell hook {} failed closed: {e}", self.spec.command),
                    }));
                }
                return Ok(Value::Null);
            }
            Err(_elapsed) => {
                if self.spec.fail_closed && event.is_fail_closed_on_error() {
                    return Ok(json!({
                        "action": "block",
                        "reason": format!("shell hook {} timed out (fail-closed)", self.spec.command),
                    }));
                }
                return Ok(Value::Null);
            }
        };
        if output.status.code() == Some(2) && event.is_fail_closed_on_error() {
            return Ok(json!({
                "action": "block",
                "reason": format!("shell hook {} exited 2 (block)", self.spec.command),
            }));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let trimmed = stdout.trim();
        if trimmed.is_empty() {
            return Ok(Value::Null);
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(v) if v.is_object() => Ok(v),
            _ => {
                if self.spec.fail_closed && event.is_fail_closed_on_error() {
                    return Ok(json!({
                        "action": "block",
                        "reason": format!("shell hook {} produced unparsable output (fail-closed)", self.spec.command),
                    }));
                }
                Ok(Value::Null)
            }
        }
    }
}

/// JSON fed to a shell hook on stdin: the full payload plus the Python
/// envelope keys (`hook_event_name`, `tool_name`, `tool_input`).
fn shell_stdin_payload(event: HookEvent, payload: &Value) -> Value {
    let mut envelope = json!({"hook_event_name": event.as_str()});
    if let Some(obj) = payload.as_object() {
        for (key, value) in obj {
            envelope[key.as_str()] = value.clone();
        }
    }
    if envelope.get("tool_name").is_none()
        && let Some(name) = extract_tool_name(payload)
    {
        envelope["tool_name"] = Value::String(name);
    }
    if envelope.get("tool_input").is_none()
        && let Some(input) = payload
            .get("tool_input")
            .or_else(|| payload.get("arguments"))
    {
        envelope["tool_input"] = input.clone();
    }
    envelope
}

async fn run_command(spec: &ShellHookSpec, stdin_payload: &Value) -> Result<std::process::Output> {
    let mut command = Command::new(&spec.command);
    command
        .args(&spec.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .env_clear();
    if let Ok(path) = std::env::var("PATH") {
        command.env("PATH", path);
    }
    let mut child = command
        .spawn()
        .map_err(|e| ExtensionError::Hook(format!("spawn {} failed: {e}", spec.command)))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| ExtensionError::Hook("child stdin missing".to_string()))?;
    let body = serde_json::to_vec(stdin_payload)
        .map_err(|e| ExtensionError::Hook(format!("encode hook payload: {e}")))?;
    stdin
        .write_all(&body)
        .await
        .map_err(|e| ExtensionError::Hook(format!("write hook payload: {e}")))?;
    drop(stdin);
    child
        .wait_with_output()
        .await
        .map_err(|e| ExtensionError::Hook(format!("wait hook {}: {e}", spec.command)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ValueCallback(Value);
    #[async_trait::async_trait]
    impl HookCallback for ValueCallback {
        async fn invoke(&self, _event: HookEvent, _payload: &Value) -> Result<Value> {
            Ok(self.0.clone())
        }
    }

    struct CountingCallback {
        calls: Arc<AtomicUsize>,
        value: Value,
    }
    #[async_trait::async_trait]
    impl HookCallback for CountingCallback {
        async fn invoke(&self, _event: HookEvent, _payload: &Value) -> Result<Value> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.value.clone())
        }
    }

    struct FailingCallback;
    #[async_trait::async_trait]
    impl HookCallback for FailingCallback {
        async fn invoke(&self, _event: HookEvent, _payload: &Value) -> Result<Value> {
            Err(ExtensionError::Hook("kaboom".to_string()))
        }
    }

    struct PendingCallback;
    #[async_trait::async_trait]
    impl HookCallback for PendingCallback {
        async fn invoke(&self, _event: HookEvent, _payload: &Value) -> Result<Value> {
            std::future::pending().await
        }
    }

    fn cb(value: Value) -> Arc<dyn HookCallback> {
        Arc::new(ValueCallback(value))
    }

    #[test]
    fn event_names_roundtrip_and_unknown_rejected() {
        assert_eq!(HookEvent::ALL.len(), 51);
        for event in HookEvent::ALL {
            assert_eq!(
                HookEvent::from_name(event.as_str()).expect("parse own name"),
                *event
            );
        }
        assert!(HookEvent::from_name("not_a_hook").is_err());
        assert!(HookEvent::from_name("").is_err());
        assert!(!HookEvent::TransformApiErrorClassification.shell_supported());
        assert!(HookEvent::PreToolCall.shell_supported());
        assert!(HookEvent::PreToolCall.is_fail_closed_on_error());
        assert!(!HookEvent::PostToolCall.is_fail_closed_on_error());
    }

    #[tokio::test]
    async fn pre_tool_block_directives_in_both_dialects() {
        let mut registry = HookRegistry::new();
        registry.register(
            "guard-plugin",
            HookEvent::PreToolCall,
            cb(json!({"action": "block", "reason": "nope"})),
        );
        let outcome = registry
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"}))
            .await;
        let blocked = outcome.blocked.expect("blocked");
        assert_eq!(blocked.owner, "guard-plugin");
        assert_eq!(blocked.reason, "nope");

        let mut claude = HookRegistry::new();
        claude.register(
            "claude-plugin",
            HookEvent::PreToolCall,
            cb(json!({"decision": "block", "reason": "claude says no"})),
        );
        let outcome = claude
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"}))
            .await;
        assert_eq!(outcome.blocked.expect("blocked").reason, "claude says no");
    }

    #[tokio::test]
    async fn pre_tool_failure_and_timeout_fail_closed_naming_owner() {
        let mut failing = HookRegistry::new();
        failing.register(
            "broken-plugin",
            HookEvent::PreToolCall,
            Arc::new(FailingCallback),
        );
        let outcome = failing
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"}))
            .await;
        let blocked = outcome.blocked.expect("fail closed");
        assert_eq!(blocked.owner, "broken-plugin");
        assert!(
            blocked.reason.contains("failed closed"),
            "{}",
            blocked.reason
        );

        let mut slow = HookRegistry::with_timeout(Duration::from_millis(50));
        slow.register(
            "slow-plugin",
            HookEvent::PreToolCall,
            Arc::new(PendingCallback),
        );
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            slow.dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"})),
        )
        .await
        .expect("dispatch must not hang");
        let blocked = outcome.blocked.expect("timeout blocks");
        assert_eq!(blocked.owner, "slow-plugin");
        assert!(blocked.reason.contains("timed out"), "{}", blocked.reason);
    }

    #[tokio::test]
    async fn observer_errors_swallowed_and_results_collected() {
        let mut registry = HookRegistry::new();
        registry.register("obs-ok", HookEvent::PostToolCall, cb(json!({"seen": true})));
        registry.register(
            "obs-bad",
            HookEvent::PostToolCall,
            Arc::new(FailingCallback),
        );
        registry.register("obs-null", HookEvent::PostToolCall, cb(Value::Null));
        assert!(registry.has_hook(HookEvent::PostToolCall));
        assert!(!registry.has_hook(HookEvent::PreLlmCall));
        let outcome = registry
            .dispatch(HookEvent::PostToolCall, &json!({"tool_name": "x"}))
            .await;
        assert!(outcome.blocked.is_none());
        assert_eq!(outcome.results.len(), 1);
        assert_eq!(outcome.results[0].0, "obs-ok");
        assert_eq!(outcome.errors.len(), 1);
        assert_eq!(outcome.errors[0].0, "obs-bad");
    }

    #[tokio::test]
    async fn transform_first_wins_and_classification_runs_all() {
        let first_calls = Arc::new(AtomicUsize::new(0));
        let second_calls = Arc::new(AtomicUsize::new(0));
        let mut registry = HookRegistry::new();
        registry.register(
            "t1",
            HookEvent::TransformLlmOutput,
            Arc::new(CountingCallback {
                calls: first_calls.clone(),
                value: json!("first"),
            }),
        );
        registry.register(
            "t2",
            HookEvent::TransformLlmOutput,
            Arc::new(CountingCallback {
                calls: second_calls.clone(),
                value: json!("second"),
            }),
        );
        let outcome = registry
            .dispatch(HookEvent::TransformLlmOutput, &json!("raw"))
            .await;
        assert_eq!(outcome.chosen, Some(json!("first")));
        assert_eq!(first_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            second_calls.load(Ordering::SeqCst),
            0,
            "first-wins must stop dispatch"
        );

        // Classification: run all, first non-null still chosen.
        let a_calls = Arc::new(AtomicUsize::new(0));
        let b_calls = Arc::new(AtomicUsize::new(0));
        let mut classifying = HookRegistry::new();
        classifying.register(
            "c1",
            HookEvent::TransformApiErrorClassification,
            Arc::new(CountingCallback {
                calls: a_calls.clone(),
                value: Value::Null,
            }),
        );
        classifying.register(
            "c2",
            HookEvent::TransformApiErrorClassification,
            Arc::new(CountingCallback {
                calls: b_calls.clone(),
                value: json!({"reason": "OverloadedError"}),
            }),
        );
        let outcome = classifying
            .dispatch(HookEvent::TransformApiErrorClassification, &json!({}))
            .await;
        assert_eq!(a_calls.load(Ordering::SeqCst), 1);
        assert_eq!(b_calls.load(Ordering::SeqCst), 1, "run-all must run both");
        assert_eq!(outcome.chosen, Some(json!({"reason": "OverloadedError"})));
    }

    fn spec(event: HookEvent, command: &str) -> ShellHookSpec {
        ShellHookSpec {
            event,
            matcher: None,
            command: command.to_string(),
            args: Vec::new(),
            timeout: Duration::from_secs(5),
            fail_closed: false,
        }
    }

    #[test]
    fn consent_matrix_deny_default_allowlist_and_auto_accept() {
        let hook = spec(HookEvent::PreToolCall, "guard.sh");

        // Deny-all gate: skipped with recorded reason, nothing armed.
        let mut registry = HookRegistry::new();
        let report = wire_shell_hooks(&mut registry, std::slice::from_ref(&hook), &DenyAllConsent);
        assert!(report.wired.is_empty());
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].1.contains("deny by default"));
        assert_eq!(registry.len(), 0);

        // Allowlist with the exact (event, command) pair: wired.
        let gate =
            AllowListConsent::new(vec![("pre_tool_call".to_string(), "guard.sh".to_string())]);
        let mut registry = HookRegistry::new();
        let report = wire_shell_hooks(&mut registry, std::slice::from_ref(&hook), &gate);
        assert_eq!(report.wired, vec!["shell:guard.sh".to_string()]);
        assert!(report.skipped.is_empty());
        assert_eq!(registry.len(), 1);

        // Allowlist without the pair: denied.
        let other_gate =
            AllowListConsent::new(vec![("pre_tool_call".to_string(), "other.sh".to_string())]);
        let mut registry = HookRegistry::new();
        let report = wire_shell_hooks(&mut registry, std::slice::from_ref(&hook), &other_gate);
        assert!(report.wired.is_empty());
        assert!(report.skipped[0].1.contains("not allowlisted"));

        // Auto-accept opt-in: granted without a pair.
        let mut registry = HookRegistry::new();
        let report = wire_shell_hooks(&mut registry, &[hook], &AllowListConsent::auto_accept_all());
        assert_eq!(report.wired.len(), 1);
    }

    #[test]
    fn shell_unsupported_event_skipped_even_with_auto_accept() {
        let bad = spec(HookEvent::TransformApiErrorClassification, "sneaky.sh");
        let mut registry = HookRegistry::new();
        let report = wire_shell_hooks(&mut registry, &[bad], &AllowListConsent::auto_accept_all());
        assert!(report.wired.is_empty());
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].1.contains("no directive channel"));
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn matcher_fullmatch_and_literal_fallback() {
        assert!(matcher_matches("file_.*", "file_read"));
        assert!(
            !matcher_matches("file", "file_read"),
            "fullmatch, not substring"
        );
        assert!(matcher_matches("file_read", "file_read"));
        assert!(matcher_matches("[invalid", "[invalid"), "literal fallback");
        assert!(!matcher_matches("[invalid", "other"));
    }

    #[tokio::test]
    async fn shell_hook_matcher_gates_dispatch() {
        let mut hook = spec(HookEvent::PreToolCall, "true");
        hook.matcher = Some("file_.*".to_string());
        let mut registry = HookRegistry::new();
        let report = wire_shell_hooks(&mut registry, &[hook], &AllowListConsent::auto_accept_all());
        assert_eq!(report.wired.len(), 1);

        // `true` exits 0 with no output: never blocks either way. Use the
        // counter-visible path instead: a python hook printing a block
        // directive proves the matcher decides whether it runs.
        let mut blocking = spec(HookEvent::PreToolCall, "python3");
        blocking.args = vec![
            "-c".to_string(),
            "import json,sys; json.load(sys.stdin); print(json.dumps({'action':'block','reason':'matched'}))".to_string(),
        ];
        blocking.matcher = Some("file_.*".to_string());
        let mut registry = HookRegistry::new();
        wire_shell_hooks(
            &mut registry,
            &[blocking],
            &AllowListConsent::auto_accept_all(),
        );

        let skipped = registry
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "terminal"}))
            .await;
        assert!(skipped.blocked.is_none(), "non-matching tool must not fire");

        let fired = registry
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "file_read"}))
            .await;
        assert_eq!(fired.blocked.expect("matched fires").reason, "matched");
    }

    #[tokio::test]
    async fn shell_hook_exit2_and_garbage_follow_fail_closed_rules() {
        // Exit 2 blocks pre_tool_call (Claude-Code convention).
        let mut exit2 = spec(HookEvent::PreToolCall, "python3");
        exit2.args = vec!["-c".to_string(), "import sys; sys.exit(2)".to_string()];
        let mut registry = HookRegistry::new();
        wire_shell_hooks(
            &mut registry,
            &[exit2],
            &AllowListConsent::auto_accept_all(),
        );
        let outcome = registry
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"}))
            .await;
        assert!(outcome.blocked.is_some(), "exit 2 must block");

        // Garbage stdout + fail_closed=false: fail open.
        let mut garbage_open = spec(HookEvent::PreToolCall, "python3");
        garbage_open.args = vec!["-c".to_string(), "print('not json')".to_string()];
        let mut registry = HookRegistry::new();
        wire_shell_hooks(
            &mut registry,
            std::slice::from_ref(&garbage_open),
            &AllowListConsent::auto_accept_all(),
        );
        let outcome = registry
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"}))
            .await;
        assert!(outcome.blocked.is_none(), "garbage fails open by default");

        // Garbage stdout + fail_closed=true: block.
        let mut garbage_closed = garbage_open.clone();
        garbage_closed.fail_closed = true;
        let mut registry = HookRegistry::new();
        wire_shell_hooks(
            &mut registry,
            &[garbage_closed],
            &AllowListConsent::auto_accept_all(),
        );
        let outcome = registry
            .dispatch(HookEvent::PreToolCall, &json!({"tool_name": "x"}))
            .await;
        assert!(outcome.blocked.is_some(), "garbage blocks when fail_closed");
    }

    #[tokio::test]
    async fn session_hooks_dispatch_like_observers() {
        let mut registry = HookRegistry::new();
        registry.register("sess", HookEvent::OnSessionStart, cb(json!({"ok": 1})));
        registry.register("sess", HookEvent::OnSessionEnd, cb(json!({"ok": 2})));
        let start = registry
            .dispatch(HookEvent::OnSessionStart, &json!({"session_id": "s1"}))
            .await;
        assert_eq!(start.results.len(), 1);
        let end = registry
            .dispatch(HookEvent::OnSessionEnd, &json!({"session_id": "s1"}))
            .await;
        assert_eq!(end.chosen, Some(json!({"ok": 2})));
    }
}
