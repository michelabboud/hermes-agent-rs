//! Interactive chat approval policy for [`super::DenyPromptRegistry`].
//!
//! Chat turns carry a [`ChatGate`]; unattended turns never do and
//! never reach this module. For a chat turn the gated sources
//! (terminal commands, `process_manage` stdin writes, and
//! `execute_code` Python) are judged against a fresh policy
//! snapshot built with `effective_yolo=false`,
//! `force_unattended=false`, and the profile's sudo flag, through
//! the SAME classifiers and lock guards the unattended branch uses.
//! [`chat_decision`] keeps every hard refusal (skill locks, deny
//! globs, hardline floors, the sudo-stdin floor) fail-closed, and a
//! malformed policy (which the snapshot marks unattended) never
//! prompts. Only an `Ask` decision may wait for a human, and
//! [`await_grant`] bounds that wait by `approvals.timeout` raced
//! with turn cancellation: a timeout, a refusal, or a closed gate
//! all deny. Policy classes come from the classifier's typed
//! decision and risk class, never from display strings.
//!
//! Nothing here sends text to the observer. The `reason` handed to
//! [`ChatGate::ask`] is a fixed label chosen from the risk class
//! (never the command, source, or stdin payload), and refusals show
//! the gate's own fixed denial label, reduced to one bounded line.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::pin;
use std::sync::mpsc;
use std::task::Poll;
use std::time::Duration;

use hermes_contracts::ToolCall;
use hermes_security::{ApprovalDecision, RiskClass};

use super::ChatGate;
use crate::CancellationToken;
use crate::policy::PolicySnapshot;

/// Longest gate-supplied denial label kept in a refusal.
const DENIAL_LABEL_MAX_CHARS: usize = 120;
/// Denial label used when the gate names none (or an unusable one).
const DEFAULT_DENIAL_LABEL: &str = "approval denied in chat";
/// Thread name of the per-prompt approval deadline timer.
const DEADLINE_THREAD_NAME: &str = "chat-approval-deadline";

/// Refusal for every chat tool call while the emergency stop is
/// engaged. The operator's estop reason is deliberately not shown.
pub(super) const PAUSED_REFUSAL: &str = "BLOCKED: Hermes is paused (emergency stop engaged); \
     new tool calls are on hold. The call was not run.";

/// One gated call source, as the chat decision sees it.
pub(super) enum ChatSource<'a> {
    /// A `terminal` command judged from its effective cwd.
    Terminal { command: &'a str, cwd: PathBuf },
    /// A `process_manage` stdin payload, judged like a command.
    Stdin { data: &'a str, cwd: PathBuf },
    /// An `execute_code` Python source.
    Python { code: &'a str, base_dir: &'a Path },
}

impl ChatSource<'_> {
    /// Fixed closing sentence for a refusal of this source (the
    /// same wording the unattended refusals use).
    pub(super) fn tail(&self) -> &'static str {
        match self {
            Self::Terminal { .. } => "The command was not run.",
            Self::Stdin { .. } => "Nothing was written to the process stdin.",
            Self::Python { .. } => "The code was not run.",
        }
    }
}

/// The chat policy's verdict for one gated call.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ChatDecision {
    /// Run without a prompt.
    Allow,
    /// Refuse without a prompt; the text is the refusal message.
    Refuse(String),
    /// Ask the chat gate; the text is the fixed reason label.
    Ask(&'static str),
}

/// How one bounded approval wait ended.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ChatWait {
    /// The gate granted the call before the deadline.
    Granted,
    /// The gate refused (or its channel closed and it answered no).
    Refused,
    /// `approvals.timeout` elapsed first; any later answer is void.
    TimedOut,
    /// The turn was cancelled while the prompt was open.
    Cancelled,
    /// The deadline timer could not be started, so the wait could
    /// not be bounded; the call is denied without asking.
    Unbounded,
}

/// Fresh chat-turn snapshot for one dispatch: no yolo override, not
/// forced unattended, and the profile's sudo flag. A malformed
/// config still marks the policy unattended (fail closed).
pub(super) fn chat_snapshot(profile_home: &Path, sudo_configured: Option<bool>) -> PolicySnapshot {
    crate::policy::build_policy_snapshot_with_sudo(profile_home, false, false, sudo_configured)
}

/// Decide one gated chat call: lock guard first (the CLI guard
/// order), then the source's own classifier and decision function.
pub(super) fn chat_decision(source: &ChatSource<'_>, snapshot: &PolicySnapshot) -> ChatDecision {
    match source {
        ChatSource::Terminal { command, cwd } => {
            if let Some(text) = crate::policy::locked_terminal_refusal_at(command, cwd, snapshot) {
                return ChatDecision::Refuse(format!("BLOCKED: {text}"));
            }
            shell_decision(command, snapshot, ShellSource::Terminal, source.tail())
        }
        ChatSource::Stdin { data, cwd } => {
            if let Some(text) = crate::policy::locked_terminal_refusal_at(data, cwd, snapshot) {
                return ChatDecision::Refuse(format!(
                    "BLOCKED: {text} The stdin write was not made."
                ));
            }
            shell_decision(data, snapshot, ShellSource::Stdin, source.tail())
        }
        ChatSource::Python { code, base_dir } => {
            if let Some(text) = crate::policy::locked_python_refusal(code, base_dir, snapshot) {
                return ChatDecision::Refuse(format!("BLOCKED: {text}"));
            }
            let assessment = hermes_security::classify_python_source(code);
            match hermes_security::decide_python_source(code, &assessment, &snapshot.policy) {
                ApprovalDecision::Allow => ChatDecision::Allow,
                ApprovalDecision::Deny => ChatDecision::Refuse(format!(
                    "BLOCKED: execute_code denied by approval policy ({}). The code was not run.",
                    assessment.reasons.join("; ")
                )),
                ApprovalDecision::Ask => {
                    ask_unless_closed(snapshot, python_label(assessment.risk), source.tail())
                }
            }
        }
    }
}

/// Which shell-classified source a decision is for.
#[derive(Clone, Copy)]
enum ShellSource {
    Terminal,
    Stdin,
}

/// Shell classification + decision shared by terminal and stdin.
fn shell_decision(
    text: &str,
    snapshot: &PolicySnapshot,
    kind: ShellSource,
    tail: &'static str,
) -> ChatDecision {
    let assessment = hermes_security::classify_command(text);
    match hermes_security::decide(text, &assessment, &snapshot.policy) {
        ApprovalDecision::Allow => ChatDecision::Allow,
        ApprovalDecision::Deny => {
            let subject = match kind {
                ShellSource::Terminal => "command",
                ShellSource::Stdin => "stdin write",
            };
            let reasons = assessment.reasons.join("; ");
            if reasons.is_empty() {
                ChatDecision::Refuse(format!(
                    "BLOCKED: {subject} denied by approval policy. {tail}"
                ))
            } else {
                ChatDecision::Refuse(format!(
                    "BLOCKED: {subject} denied by approval policy ({reasons}). {tail}"
                ))
            }
        }
        ApprovalDecision::Ask => {
            ask_unless_closed(snapshot, shell_label(assessment.risk, kind), tail)
        }
    }
}

/// `Ask` only when the snapshot is a sound interactive policy: a
/// malformed config (or any snapshot marked unattended) never
/// prompts. The scan-incomplete tier answers `Ask` even for an
/// unattended policy, so this is the fail-closed backstop.
fn ask_unless_closed(
    snapshot: &PolicySnapshot,
    label: &'static str,
    tail: &'static str,
) -> ChatDecision {
    if snapshot.malformed || snapshot.policy.unattended {
        ChatDecision::Refuse(format!(
            "BLOCKED: approval prompts are disabled because the approval policy config is \
             malformed; denied by default. {tail}"
        ))
    } else {
        ChatDecision::Ask(label)
    }
}

/// Fixed prompt reason for a shell-classified `Ask`.
fn shell_label(risk: RiskClass, kind: ShellSource) -> &'static str {
    match (kind, risk) {
        (ShellSource::Terminal, RiskClass::ScanIncomplete) => {
            "shell command could not be fully scanned"
        }
        (ShellSource::Terminal, RiskClass::Dangerous) => "dangerous shell command",
        (ShellSource::Terminal, _) => "shell command needs approval",
        (ShellSource::Stdin, RiskClass::ScanIncomplete) => {
            "process stdin write could not be fully scanned"
        }
        (ShellSource::Stdin, RiskClass::Dangerous) => "dangerous process stdin write",
        (ShellSource::Stdin, _) => "process stdin write needs approval",
    }
}

/// Fixed prompt reason for a Python `Ask`.
fn python_label(risk: RiskClass) -> &'static str {
    match risk {
        RiskClass::ScanIncomplete => "execute_code source could not be fully scanned",
        RiskClass::Dangerous => "execute_code Python with escape-capable constructs",
        _ => "execute_code Python source",
    }
}

/// The gate's fixed local denial label, reduced to its first line,
/// stripped of control characters and capped; the default label
/// when the gate names none. Never arbitrary multi-line chat text.
pub(super) fn denial_label(gate: &dyn ChatGate) -> String {
    gate.denial_reason()
        .and_then(|raw| {
            let first = raw.lines().next()?;
            let clean: String = first
                .chars()
                .filter(|c| !c.is_control())
                .take(DENIAL_LABEL_MAX_CHARS)
                .collect();
            let trimmed = clean.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
        .unwrap_or_else(|| DEFAULT_DENIAL_LABEL.to_owned())
}

/// Refusal message for a gate refusal.
pub(super) fn refused_message(label: &str, tail: &str) -> String {
    format!("BLOCKED: {label}. {tail}")
}

/// Refusal message for an unanswered prompt.
pub(super) fn timed_out_message(tail: &str) -> String {
    format!("BLOCKED: the approval request timed out with no answer; denied by default. {tail}")
}

/// Refusal message when the wait could not be bounded.
pub(super) fn unbounded_message(tail: &str) -> String {
    format!("BLOCKED: the approval wait could not be started; denied by default. {tail}")
}

/// Refusal message for an `Ask` with no chat gate installed (never
/// produced by the unattended branch; a fail-closed backstop).
pub(super) fn no_channel_message(tail: &str) -> String {
    format!("BLOCKED: no approval channel is available; denied by default. {tail}")
}

/// Refusal for browser and MCP tools in chat: the Rust policy
/// classifies none of them as promptable.
pub(super) fn not_promptable_message(name: &str) -> String {
    format!(
        "BLOCKED: '{name}' cannot be approved from chat; denied by default. The call was not run."
    )
}

/// Ask the gate about one immutable call and wait at most `limit`,
/// racing turn cancellation. Cancellation wins over the deadline,
/// and both win over an answer that lands in the same poll, so a
/// late answer never grants. The ask future is dropped when the
/// wait ends, so an answer after the deadline goes nowhere.
pub(super) async fn await_grant(
    gate: &dyn ChatGate,
    call: &ToolCall,
    reason: &str,
    limit: Duration,
    cancel: Option<&CancellationToken>,
) -> ChatWait {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return ChatWait::Cancelled;
    }
    let deadline = match Deadline::start(limit) {
        Ok(deadline) => deadline,
        Err(error) => {
            eprintln!("warning: chat approval deadline timer failed to start ({error}); denying");
            return ChatWait::Unbounded;
        }
    };
    // A turn with no token can never be cancelled here.
    let turn = cancel.cloned().unwrap_or_default();
    let mut cancelled = pin!(turn.cancelled());
    let mut expired = pin!(deadline.expired.cancelled());
    let mut ask = pin!(gate.ask(call, reason));
    std::future::poll_fn(|cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            return Poll::Ready(ChatWait::Cancelled);
        }
        if expired.as_mut().poll(cx).is_ready() {
            return Poll::Ready(ChatWait::TimedOut);
        }
        match ask.as_mut().poll(cx) {
            Poll::Ready(true) => Poll::Ready(ChatWait::Granted),
            Poll::Ready(false) => Poll::Ready(ChatWait::Refused),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

/// Runtime-independent deadline: a timer thread cancels `expired`
/// once `limit` elapses. Dropping the deadline drops `_done`,
/// which wakes the thread at once and lets it exit without firing,
/// so an answered prompt never leaves a sleeping thread behind.
struct Deadline {
    expired: CancellationToken,
    _done: mpsc::Sender<()>,
}

impl Deadline {
    fn start(limit: Duration) -> std::io::Result<Self> {
        let (done, wait) = mpsc::channel::<()>();
        let expired = CancellationToken::new();
        let fire = expired.clone();
        std::thread::Builder::new()
            .name(DEADLINE_THREAD_NAME.to_owned())
            .spawn(move || {
                if let Err(mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(limit) {
                    fire.cancel();
                }
            })?;
        Ok(Self {
            expired,
            _done: done,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Labelled(Option<&'static str>);

    #[async_trait::async_trait]
    impl ChatGate for Labelled {
        async fn ask(&self, _call: &ToolCall, _reason: &str) -> bool {
            false
        }
        fn denial_reason(&self) -> Option<String> {
            self.0.map(str::to_owned)
        }
    }

    #[test]
    fn chat_gate_denial_label_is_one_bounded_line() {
        assert_eq!(denial_label(&Labelled(None)), DEFAULT_DENIAL_LABEL);
        assert_eq!(
            denial_label(&Labelled(Some("  \n  "))),
            DEFAULT_DENIAL_LABEL
        );
        assert_eq!(
            denial_label(&Labelled(Some(" denied\tby you \nsecond line"))),
            "deniedby you"
        );
        let long = "x".repeat(DENIAL_LABEL_MAX_CHARS * 2);
        let leaked: &'static str = Box::leak(long.into_boxed_str());
        assert_eq!(
            denial_label(&Labelled(Some(leaked))).chars().count(),
            DENIAL_LABEL_MAX_CHARS
        );
    }

    #[test]
    fn chat_gate_decision_never_asks_for_allow_or_hardline() {
        let home = tempfile::tempdir().expect("tempdir");
        let snapshot = chat_snapshot(home.path(), Some(true));
        let cwd = home.path().to_path_buf();
        assert_eq!(
            chat_decision(
                &ChatSource::Terminal {
                    command: "ls -la",
                    cwd: cwd.clone()
                },
                &snapshot
            ),
            ChatDecision::Allow
        );
        assert!(matches!(
            chat_decision(
                &ChatSource::Terminal {
                    command: "rm -rf /",
                    cwd: cwd.clone()
                },
                &snapshot
            ),
            ChatDecision::Refuse(_)
        ));
        assert_eq!(
            chat_decision(
                &ChatSource::Stdin {
                    data: "echo hi | sudo -S id",
                    cwd
                },
                &snapshot
            ),
            ChatDecision::Ask("dangerous process stdin write")
        );
    }
}
