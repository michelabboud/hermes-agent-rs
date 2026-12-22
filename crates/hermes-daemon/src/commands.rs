//! The chat command catalogue: which slash commands a messaging chat
//! knows, who may see them, and how a message becomes a [`Command`].
//!
//! [`CATALOG`] holds one static [`Descriptor`] per canonical name, in the
//! order of the Python gateway registry, with the registry's English
//! description and argument hint. Commands that exist only in the
//! terminal (`/clear`, `/exit`, `/timestamps`) have no descriptor, so a
//! chat can neither list nor run them.
//!
//! The path of one message:
//!
//! 1. The platform adapter removes a trigger addressed to this bot and
//!    drops a command addressed to another one. [`parse`] never strips an
//!    `@name` suffix: a suffix that is still there makes the name
//!    unknown, so `/stop@anotherbot` can never stop anything.
//! 2. [`parse`] splits off the command word and resolves aliases. Only
//!    the word is normalised; the payload keeps its case. Anything that
//!    is not a slash command is `None` and stays an ordinary turn.
//! 3. [`dispatch`] checks access, then the command's [`BusyPolicy`], claims
//!    the event so that it acts once, and hands the command to the one
//!    module [`owner`] names.
//! 4. [`builtin`] answers what the catalogue itself owns: the silent
//!    `/start`, `/help`, and the refusal of an unknown name. Every other
//!    command belongs to a command module.
//!
//! Visibility is not permission: [`dispatch`] asks
//! [`preferences::access`] before any side effect, whatever `/help` showed.

use std::collections::HashSet;
use std::sync::Arc;

use hermes_agent::turn_factory::ProfileSecrets;
use hermes_gateway::{AdapterRegistry, Event, MediaMessage};
use hermes_store::messaging::Mailbox;
use serde_json::Value;

use crate::cron_ticker::ProfileInfo;
use crate::messaging::approvals::Requests;
use crate::messaging::busy::Live;
use crate::state::RuntimeState;

pub mod control;
pub mod history;
pub mod info;
pub mod jobs;
pub mod knowledge;
pub mod operator;
pub mod preferences;
pub mod prompts;
pub mod session;
pub mod settings;
pub mod transcript;
pub mod workspace;

/// A slash command taken from a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Command {
    /// Canonical name for a catalogued command or alias; otherwise the
    /// normalised word that was typed. Never has a leading slash.
    pub name: String,
    /// Everything after the command word, outer whitespace removed and
    /// otherwise verbatim.
    pub args: String,
}

/// A host action only an operator may request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorAction {
    /// Restart the gateway after draining active runs.
    Restart,
    /// Update Hermes to the latest release.
    Update,
}

/// What the caller does after a command was handled.
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Handled; send nothing.
    Silence,
    /// Send this text.
    Reply(String),
    /// Send this text and wait for the sender's confirmation.
    Confirm(String),
    /// Send this document.
    Document(MediaMessage),
    /// Hand this action to the host.
    Operator(OperatorAction),
    /// Run a turn in this chat.
    Turn {
        /// The turn's user text.
        prompt: String,
        /// Text to send before the turn starts.
        notice: Option<String>,
        /// Model for this turn only.
        model: Option<String>,
    },
    /// Run this in a turn of its own after the current one, or now when the
    /// chat is idle ([`control::submit`]).
    Queue {
        /// The message, without the command.
        prompt: String,
    },
    /// Hand this to the running turn, or run it as a turn of its own when
    /// there is none that can take it ([`control::submit`]).
    Steer {
        /// The message, without the command.
        prompt: String,
    },
    /// Run a separate child turn owned by this chat.
    Child {
        /// The child's user text.
        prompt: String,
        /// Whether the child starts from a copy of this conversation.
        fork: bool,
    },
}

impl Effect {
    /// Whether [`control::submit`] has to store this as a turn.
    fn starts_turn(&self) -> bool {
        matches!(
            self,
            Self::Turn { .. } | Self::Queue { .. } | Self::Steer { .. }
        )
    }
}

/// Everything a command module may use to handle one command.
pub struct Context<'a> {
    /// The profile this chat is bound to.
    pub profile: &'a ProfileInfo,
    /// That profile's credentials.
    pub secrets: &'a ProfileSecrets,
    /// That profile's parsed configuration.
    pub config: &'a Value,
    /// The admitted event carrying the command.
    pub event: &'a Event,
    /// Canonical route key K.
    pub key: &'a str,
    /// The route's current session id.
    pub sid: &'a str,
    /// The session's generation.
    pub generation: u64,
    /// Durable routes, settings and waiting messages.
    pub mailbox: &'a Mailbox,
    /// Shared daemon state.
    pub state: &'a Arc<RuntimeState>,
    /// The profile's live platform adapters.
    pub registry: &'a AdapterRegistry,
    /// The profile's live chats.
    pub live: &'a Live,
    /// Pending tool approvals.
    pub requests: &'a Requests,
    /// Platform account the event arrived on.
    pub account: &'a str,
    /// Current time in Unix seconds.
    pub now: i64,
    /// Whether a turn is running in this chat.
    pub busy: bool,
    /// Whether the sender is an explicitly listed operator.
    pub operator: bool,
    /// Whether the sender already confirmed this command.
    pub confirmed: bool,
}

/// What happens to a command that arrives while a turn is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusyPolicy {
    /// Run it alongside the turn.
    Dispatch,
    /// Refuse it until the turn ends.
    Reject,
    /// Interrupt the turn, then run it.
    InterruptThenDispatch,
}

/// Who a command is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Every admitted sender, even where commands are restricted.
    Everyone,
    /// Admitted senders; where commands are restricted, only those
    /// granted this name.
    User,
    /// As [`Access::User`] for looking; the command's handler requires an
    /// operator for any change.
    OperatorChanges,
    /// Operators only. A grant by name does not open it.
    Operator,
}

/// One command a chat knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Descriptor {
    /// Canonical name, without a slash.
    pub name: &'static str,
    /// Other names that resolve to this command.
    pub aliases: &'static [&'static str],
    /// One-line English description.
    pub description: &'static str,
    /// Argument hint; empty when it takes none.
    pub usage: &'static str,
    /// Behaviour while a turn is running.
    pub busy: BusyPolicy,
    /// Who may see it.
    pub access: Access,
    /// Section and key of the configuration switch that enables it in
    /// chats. Without one it is always enabled.
    pub gate: Option<(&'static str, &'static str)>,
}

/// The sender, as far as command visibility is concerned.
#[derive(Debug, Clone, Copy, Default)]
pub struct Viewer<'a> {
    /// Whether the sender is an explicitly listed operator.
    pub operator: bool,
    /// Canonical names granted to this sender where commands are
    /// restricted; `None` where they are not.
    pub granted: Option<&'a HashSet<String>>,
}

/// Words that only answer a pending confirmation. They are never
/// commands of their own and never resolve to one.
pub const RESERVED: [&str; 2] = ["always", "cancel"];

/// Longest command name repeated back to the sender, in characters.
const ECHO_MAX_CHARS: usize = 64;

const HELP_HEADER: &str = "📖 **Hermes Commands**\n";
/// Commands on one page of `/help <page>`, as on Telegram in Python.
const HELP_PAGE_SIZE: usize = 15;
/// The permission key of `/help <page>` where commands are restricted.
const HELP_PAGES_KEY: &str = "help-pages";

/// Every command a chat knows, in the order `/help` lists them.
///
/// Names, descriptions, hints, aliases and busy policies are the Python
/// registry's (`hermes_cli/commands.py`); `/yes` and `/no` are added here,
/// as the approval module accepts them.
pub static CATALOG: &[Descriptor] = &[
    Descriptor {
        name: "start",
        aliases: &[],
        description: "Acknowledge platform start pings without a reply",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "new",
        aliases: &["reset"],
        description: "Start a new session (fresh session ID + history)",
        usage: "[name]",
        busy: BusyPolicy::InterruptThenDispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "topic",
        aliases: &[],
        description: "Enable or inspect Telegram DM topic sessions",
        usage: "[off|help|session-id]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "save",
        aliases: &[],
        description: "Export the current conversation (bare /save shows usage)",
        usage: "<json|md|html> [filename] [redact]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "retry",
        aliases: &[],
        description: "Retry the last message (resend to agent)",
        usage: "",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "undo",
        aliases: &[],
        description: "Back up N user turns and re-prompt (default 1)",
        usage: "[N]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "title",
        aliases: &[],
        description: "Set a title for the current session",
        usage: "[name]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "branch",
        aliases: &["fork"],
        description: "Branch the current session (new thread on Discord/Telegram/Slack/Matrix; --here stays here)",
        usage: "[--here] [name]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "compress",
        aliases: &["compact"],
        description: "Compress conversation context (add 'here [N]' to keep recent N turns; --preview shows what would happen)",
        usage: "[here [N] | focus topic | --preview|--dry-run]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "rollback",
        aliases: &[],
        description: "List or restore filesystem checkpoints (restores keep your hand-edits; --all overrides)",
        usage: "[number] [--all]",
        busy: BusyPolicy::Reject,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "stop",
        aliases: &[],
        description: "Interrupt the running turn and stop this session's background subagents and processes",
        usage: "",
        busy: BusyPolicy::InterruptThenDispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "discard",
        aliases: &[],
        description: "Drop a turn lost when Hermes restarted so this chat's queue runs again",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "pause",
        aliases: &[],
        description: "Pause new work globally (emergency stop); '/pause off' resumes",
        usage: "[reason | off]",
        busy: BusyPolicy::Dispatch,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "approve",
        aliases: &["yes"],
        description: "Approve a pending dangerous command",
        usage: "[session|always]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "deny",
        aliases: &["no"],
        description: "Deny a pending dangerous command (optionally with a reason)",
        usage: "[all] [reason]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "bg",
        aliases: &[],
        description: "Run a prompt in a separate background session",
        usage: "<prompt>",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "btw",
        aliases: &[],
        description: "Ask a side question about the current conversation without interrupting it",
        usage: "<question>",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "agents",
        aliases: &["tasks"],
        description: "Show active agents and running tasks",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "queue",
        aliases: &["q"],
        description: "Queue a prompt for the next turn, or list/edit/rm/move/clear queued prompts",
        usage: "<prompt>",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "steer",
        aliases: &["s"],
        description: "Inject a message after the next tool call without interrupting",
        usage: "<prompt>",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "goal",
        aliases: &[],
        description: "Set a standing goal Hermes works on across turns until achieved",
        usage: "[text | -- <text> | draft <text> | show | add <criterion> | remove <N|all> | subgoals | gate add <cmd> | pause | resume | clear | status | wait <pid> | unwait]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "refine",
        aliases: &[],
        description: "Review this conversation now and save lessons to memory/skills",
        usage: "[focus instructions]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "review",
        aliases: &[],
        description: "Spawn an independent subagent to review the work just discussed (PR, code, docs)",
        usage: "[review instructions]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "loop",
        aliases: &[],
        description: "Re-run a prompt on a recurring interval in this session",
        usage: "[interval] <prompt> [--times N] [--forever] [--later] [--until <condition>] | status | pause | resume | stop",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "plan",
        aliases: &[],
        description: "Write a markdown implementation plan to .hermes/plans/ without executing anything",
        usage: "[task]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "moa",
        aliases: &[],
        description: "Run one prompt through the default Mixture of Agents preset, then restore your model",
        usage: "<prompt>",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "status",
        aliases: &[],
        description: "Show session, model, token, and context info",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "context",
        aliases: &["ctx"],
        description: "Show detailed context window view with usage gauge, category breakdown, compression stats, and throughput",
        usage: "[all]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "whoami",
        aliases: &[],
        description: "Show your slash command access (admin / user)",
        usage: "",
        busy: BusyPolicy::Reject,
        access: Access::Everyone,
        gate: None,
    },
    Descriptor {
        name: "profile",
        aliases: &[],
        description: "Show active profile name and home directory",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "sethome",
        aliases: &[],
        description: "Set this chat as the home channel",
        usage: "",
        busy: BusyPolicy::Reject,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "resume",
        aliases: &[],
        description: "Browse previous sessions or resume one",
        usage: "[name|id|number | all | full | search <query>]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "model",
        aliases: &[],
        description: "Switch model (session-scoped; --global to persist)",
        usage: "[model|reset] [--provider name] [--reasoning level] [--global|--session] [--refresh] | --runtime [auto|codex_app_server]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "personality",
        aliases: &[],
        description: "Set a predefined personality",
        usage: "[name]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "diff",
        aliases: &[],
        description: "Show git changes in the working directory",
        usage: "[staged|all|session] [--stat] [path...]",
        busy: BusyPolicy::Reject,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "verbose",
        aliases: &[],
        description: "Cycle tool progress display: off -> new -> all -> verbose",
        usage: "[off|new|all|verbose]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: Some(("display", "tool_progress_command")),
    },
    Descriptor {
        name: "footer",
        aliases: &[],
        description: "Toggle gateway runtime-metadata footer on final replies",
        usage: "[on|off|status]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "mute",
        aliases: &[],
        description: "Silence this chat (no replies) until you send /mute again",
        usage: "[duration]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "yolo",
        aliases: &[],
        description: "Toggle YOLO mode (skip all dangerous command approvals)",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "approvals",
        aliases: &[],
        description: "Show or set the persistent dangerous-command approval mode",
        usage: "[manual|smart|off]",
        busy: BusyPolicy::Reject,
        access: Access::OperatorChanges,
        gate: None,
    },
    Descriptor {
        name: "reasoning",
        aliases: &[],
        description: "Manage reasoning effort and display",
        usage: "[level|show|hide|full|clamp] [--global]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "fast",
        aliases: &[],
        description: "Fast mode — OpenAI Priority Processing / Anthropic Fast Mode (normal/fast/auto/cold/ultrafast)",
        usage: "[normal|fast|auto|cold|ultrafast|status] [--global]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "voice",
        aliases: &[],
        description: "Toggle voice mode",
        usage: "[on|off|tts|status]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "busy",
        aliases: &[],
        description: "Control how messages behave while Hermes is working",
        usage: "[queue|steer|interrupt|status]",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "autoprune",
        aliases: &[],
        description: "Turn automatic pruning of old sessions on or off",
        usage: "[on|off|later|status]",
        busy: BusyPolicy::Dispatch,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "skills",
        aliases: &[],
        description: "Search, install, inspect, or manage skills",
        usage: "",
        busy: BusyPolicy::Reject,
        access: Access::OperatorChanges,
        gate: Some(("skills", "write_approval")),
    },
    Descriptor {
        name: "memory",
        aliases: &[],
        description: "Review pending memory writes / toggle the approval gate",
        usage: "[pending|approve|reject|approval] [id|on|off]",
        busy: BusyPolicy::Reject,
        access: Access::OperatorChanges,
        gate: None,
    },
    Descriptor {
        name: "bundles",
        aliases: &[],
        description: "List skill bundles (aliases /<name> for multiple skills)",
        usage: "",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "learn",
        aliases: &[],
        description: "Learn a reusable skill from anything you describe (dirs, URLs, this chat, notes)",
        usage: "<what to learn from>",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "init",
        aliases: &[],
        description: "Generate or update AGENTS.md project instructions from a repo scan",
        usage: "[notes]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "suggestions",
        aliases: &["suggest"],
        description: "Review suggested automations (accept/dismiss)",
        usage: "[accept|dismiss N | catalog]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "blueprint",
        aliases: &["bp"],
        description: "Set up an automation from a blueprint template",
        usage: "[name] [slot=value ...]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "curator",
        aliases: &[],
        description: "Background skill maintenance (status, run, pin, archive, list-archived)",
        usage: "[subcommand]",
        busy: BusyPolicy::Reject,
        access: Access::OperatorChanges,
        gate: None,
    },
    Descriptor {
        name: "kanban",
        aliases: &[],
        description: "Multi-profile collaboration board (tasks, links, comments)",
        usage: "[subcommand]",
        busy: BusyPolicy::Dispatch,
        access: Access::OperatorChanges,
        gate: None,
    },
    Descriptor {
        name: "reload",
        aliases: &[],
        description: "Reload .env (terminal), MCP servers (mcp) or the skills list (skills)",
        usage: "[mcp|skills]",
        busy: BusyPolicy::Reject,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "help",
        aliases: &[],
        description: "Show available commands (/help <text> filters)",
        usage: "[<page>|<filter>]",
        busy: BusyPolicy::Dispatch,
        access: Access::Everyone,
        gate: None,
    },
    Descriptor {
        name: "restart",
        aliases: &[],
        description: "Gracefully restart the gateway after draining active runs",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "usage",
        aliases: &[],
        description: "Show token usage and rate limits; `reset` redeems a banked Codex limit reset",
        usage: "[reset [--force]]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "login",
        aliases: &[],
        description: "Sign in with a Nous account (keeps your connectors)",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "billing",
        aliases: &[],
        description: "Your Nous balance and plan; `topup` adds credits, `upgrade` changes your plan",
        usage: "[topup|upgrade]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "insights",
        aliases: &[],
        description: "Show usage insights and analytics",
        usage: "[days]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "platforms",
        aliases: &[],
        description: "Show messaging platform status; pause or resume a failing platform's reconnects",
        usage: "[list|pause <name>|resume <name>]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "update",
        aliases: &[],
        description: "Update Hermes Agent to the latest version",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::Operator,
        gate: None,
    },
    Descriptor {
        name: "version",
        aliases: &["v"],
        description: "Show Hermes Agent version",
        usage: "",
        busy: BusyPolicy::Dispatch,
        access: Access::User,
        gate: None,
    },
    Descriptor {
        name: "debug",
        aliases: &[],
        description: "Debug report (versions, config keys, error counts; no log text): shows the privacy notice; /debug upload shares links",
        usage: "[upload|nous upload|local]",
        busy: BusyPolicy::Reject,
        access: Access::User,
        gate: None,
    },
];

impl Descriptor {
    /// Whether this profile's configuration enables the command in
    /// chats. A missing or unreadable switch means no. A handler whose
    /// command has a gate checks this before acting.
    pub fn enabled(&self, config: &Value) -> bool {
        self.gate.is_none_or(|(section, key)| {
            config
                .get(section)
                .and_then(|s| s.get(key))
                .is_some_and(truthy)
        })
    }

    /// Whether `viewer` may be shown the command.
    pub fn visible(&self, config: &Value, viewer: Viewer<'_>) -> bool {
        let permitted = match self.access {
            Access::Everyone => true,
            Access::Operator => viewer.operator,
            Access::User | Access::OperatorChanges => {
                viewer.operator || viewer.granted.is_none_or(|names| names.contains(self.name))
            }
        };
        permitted && self.enabled(config)
    }
}

/// Configuration truth as the Python gateway reads it: `1`, `true`,
/// `yes` or `on` as text, otherwise any non-empty, non-zero value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => {
            matches!(
                s.trim().to_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        }
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The descriptor a normalised name or alias belongs to.
pub fn resolve(name: &str) -> Option<&'static Descriptor> {
    CATALOG
        .iter()
        .find(|d| d.name == name || d.aliases.contains(&name))
}

/// Take the slash command out of a message. `None` means the text is an
/// ordinary turn: it has no leading slash, nothing follows the slash, or
/// the first word is a file path.
pub fn parse(text: &str) -> Option<Command> {
    let rest = text.trim_start().strip_prefix('/')?;
    let word_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let (word, args) = rest.split_at(word_end);
    if word.is_empty() || word.contains('/') {
        return None;
    }
    // Telegram cannot send a hyphen in a command.
    let typed = word.to_lowercase().replace('_', "-");
    Some(Command {
        name: resolve(&typed).map_or(typed, |d| d.name.to_owned()),
        args: args.trim().to_owned(),
    })
}

/// The `/help` line of `d`.
fn help_line(d: &Descriptor) -> String {
    let gap = if d.usage.is_empty() { "" } else { " " };
    let mut line = format!("`/{}{gap}{}` -- {}", d.name, d.usage, d.description);
    if !d.aliases.is_empty() {
        let names: Vec<String> = d.aliases.iter().map(|a| format!("`/{a}`")).collect();
        line.push_str(&format!(" (alias: {})", names.join(", ")));
    }
    line
}

/// [`HELP_HEADER`] and a line for each of `shown`.
fn help_text(shown: &[&Descriptor]) -> String {
    let mut out = HELP_HEADER.to_owned();
    for d in shown {
        out.push('\n');
        out.push_str(&help_line(d));
    }
    out
}

/// The commands `viewer` may be shown, in catalogue order.
fn shown(config: &Value, viewer: Viewer<'_>) -> Vec<&'static Descriptor> {
    CATALOG
        .iter()
        .filter(|d| d.visible(config, viewer))
        .collect()
}

/// The `/help` text: one line per command `viewer` may be shown.
pub fn help(config: &Value, viewer: Viewer<'_>) -> String {
    help_text(&shown(config, viewer))
}

/// `/help <args>`: one page of the commands for a number, otherwise those
/// whose name, alias or description contains the text.
fn help_for(args: &str, config: &Value, viewer: Viewer<'_>) -> String {
    if args.is_empty() {
        return help(config, viewer);
    }
    let shown = shown(config, viewer);
    if let Ok(page) = args.parse::<i64>() {
        let pages_granted = viewer
            .granted
            .is_none_or(|names| names.contains(HELP_PAGES_KEY));
        return if viewer.operator || pages_granted {
            help_page(&shown, page)
        } else {
            help_text(&shown)
        };
    }
    let wanted = args.trim_start_matches('/').to_lowercase();
    let matching: Vec<&Descriptor> = shown
        .into_iter()
        .filter(|d| {
            d.name.contains(&wanted)
                || d.aliases.iter().any(|alias| alias.contains(&wanted))
                || d.description.to_lowercase().contains(&wanted)
        })
        .collect();
    if matching.is_empty() {
        return format!(
            "No command matches '{}'. Send /help for all of them.",
            echo(&wanted)
        );
    }
    help_text(&matching)
}

/// Page `asked` of `shown`, or the nearest one there is.
fn help_page(shown: &[&Descriptor], asked: i64) -> String {
    let pages = shown.len().div_ceil(HELP_PAGE_SIZE).max(1);
    let page = usize::try_from(asked).unwrap_or(0).clamp(1, pages);
    let mut lines = vec![
        format!(
            "📚 **Commands** ({} total, page {page}/{pages})",
            shown.len()
        ),
        String::new(),
    ];
    let on_page = shown.iter().skip((page - 1) * HELP_PAGE_SIZE);
    lines.extend(on_page.take(HELP_PAGE_SIZE).map(|d| help_line(d)));
    let mut nav = Vec::new();
    if page > 1 {
        nav.push(format!("`/help {}` ← prev", page - 1));
    }
    if page < pages {
        nav.push(format!("next → `/help {}`", page + 1));
    }
    if !nav.is_empty() {
        lines.extend([String::new(), nav.join(" | ")]);
    }
    if i64::try_from(page) != Ok(asked) {
        lines.push(format!(
            "_(Requested page {asked} was out of range, showing page {page}.)_"
        ));
    }
    lines.join("\n")
}

/// Answer the commands the catalogue owns. `None` means the command is
/// someone else's: a command module's, a pending confirmation's (see
/// [`RESERVED`]), or an installed bundle or skill's. `installed` says
/// whether a name is one of the latter and is asked only about names the
/// catalogue does not know, so neither can shadow a built-in command.
pub fn builtin(
    cmd: &Command,
    config: &Value,
    viewer: Viewer<'_>,
    installed: impl Fn(&str) -> bool,
) -> Option<Effect> {
    match cmd.name.as_str() {
        // A platform sends this when a chat is opened; nobody typed it.
        "start" => Some(Effect::Silence),
        "help" => Some(Effect::Reply(help_for(&cmd.args, config, viewer))),
        name if resolve(name).is_some() || RESERVED.contains(&name) || installed(name) => None,
        name => Some(Effect::Reply(unknown(name))),
    }
}

/// The refusal of an unknown command.
fn unknown(name: &str) -> String {
    format!("Unknown command /{}. Try /help.", echo(name))
}

/// What a reply repeats of a word the sender chose: only its letters,
/// digits and hyphens, so no markup, link or mention can be smuggled in.
fn echo(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_alphanumeric() || *c == '-')
        .take(ECHO_MAX_CHARS)
        .collect()
}

/// Who handles a command. Every catalogued name has exactly one owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    /// This module: [`builtin`].
    Catalogue,
    /// [`control`].
    Control,
    /// [`session`].
    Session,
    /// [`history`].
    History,
    /// [`transcript`].
    Transcript,
    /// [`settings`].
    Settings,
    /// [`preferences`].
    Preferences,
    /// [`info`].
    Info,
    /// [`jobs`].
    Jobs,
    /// [`prompts`].
    Prompts,
    /// [`knowledge`].
    Knowledge,
    /// [`workspace`].
    Workspace,
    /// [`operator`].
    Operator,
}

impl Owner {
    /// Every owner.
    pub const ALL: [Self; 13] = [
        Self::Catalogue,
        Self::Control,
        Self::Session,
        Self::History,
        Self::Transcript,
        Self::Settings,
        Self::Preferences,
        Self::Info,
        Self::Jobs,
        Self::Prompts,
        Self::Knowledge,
        Self::Workspace,
        Self::Operator,
    ];
}

/// The owner of the canonical command `name`, or of an answer
/// ([`RESERVED`]). `None` for a name the catalogue does not know, which may
/// still be an installed bundle or skill.
pub fn owner(name: &str) -> Option<Owner> {
    Some(match name {
        "start" | "help" => Owner::Catalogue,
        "stop" | "discard" | "approve" | "deny" | "always" | "cancel" | "queue" | "steer" => {
            Owner::Control
        }
        "new" | "model" => Owner::Session,
        "undo" | "retry" | "title" | "branch" | "resume" => Owner::History,
        "compress" | "save" | "topic" => Owner::Transcript,
        "sethome" | "mute" | "busy" | "footer" | "verbose" | "voice" => Owner::Settings,
        "approvals" | "yolo" | "reasoning" | "fast" | "personality" => Owner::Preferences,
        "whoami" | "profile" | "platforms" | "version" | "debug" | "status" | "context"
        | "usage" | "billing" | "insights" => Owner::Info,
        // `/agents` asks the information module for a part of its answer.
        "goal" | "loop" | "refine" | "review" | "bg" | "btw" | "agents" => Owner::Jobs,
        "plan" | "learn" | "init" | "blueprint" | "suggestions" | "moa" => Owner::Prompts,
        "bundles" | "memory" | "skills" | "reload" | "curator" => Owner::Knowledge,
        "diff" | "rollback" | "kanban" => Owner::Workspace,
        "pause" | "login" | "autoprune" | "update" | "restart" => Owner::Operator,
        _ => return None,
    })
}

/// Let `owner` handle `cmd`; `None` when it is not that module's.
async fn route(cx: &Context<'_>, owner: Owner, cmd: &Command) -> Result<Option<Effect>, String> {
    match owner {
        Owner::Catalogue => {
            let access = preferences::SlashAccess::of(cx.config, cx.event);
            let viewer = Viewer {
                operator: cx.operator,
                granted: access.granted(),
            };
            Ok(builtin(cmd, cx.config, viewer, |_| false))
        }
        Owner::Control => control::control(cx, cmd).await,
        Owner::Session => session::dispatch(cx, cmd).await,
        Owner::History => history::dispatch(cx, cmd).await,
        Owner::Transcript => transcript::dispatch(cx, cmd).await,
        Owner::Settings => settings::dispatch(cx, cmd).await,
        Owner::Preferences => preferences::dispatch(cx, cmd).await,
        Owner::Info => info::dispatch(cx, cmd).await,
        Owner::Jobs => jobs::dispatch(cx, cmd).await,
        Owner::Prompts => prompts::dispatch(cx, cmd).await,
        Owner::Knowledge => knowledge::dispatch(cx, cmd).await,
        Owner::Workspace => workspace::dispatch(cx, cmd).await,
        Owner::Operator => operator::dispatch(cx, cmd).await,
    }
}

/// Hand `cmd` to its owner. An unknown name is first asked about as an
/// installed bundle or skill, and only then refused.
async fn run(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    let owner = owner(&cmd.name);
    let handled = route(cx, owner.unwrap_or(Owner::Knowledge), cmd).await?;
    Ok(match (handled, owner) {
        (Some(effect), _) => effect,
        (None, None) => Effect::Reply(unknown(&cmd.name)),
        (None, Some(owner)) => {
            // An error would have the same event delivered for ever.
            eprintln!(
                "hermes-daemon commands: {owner:?} did not handle its own /{}",
                cmd.name
            );
            Effect::Reply(format!(
                "⚠️ /{} is not available right now. Nothing was changed.",
                cmd.name
            ))
        }
    })
}

/// How a command that is delivered again is kept from acting again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Once {
    /// Its event is claimed before it runs.
    Claimed,
    /// It claims its event itself, in the step that acts.
    Itself,
    /// It only words a turn. The mailbox claims the event with the turn.
    Turn,
    /// It changes something and then starts a turn, whose event the mailbox
    /// claims. The change has a claim of its own.
    ChangeThenTurn,
}

fn once(name: &str) -> Once {
    match name {
        "stop" => Once::Itself,
        "queue" | "steer" | "refine" | "review" | "plan" | "learn" | "init" | "moa" => Once::Turn,
        "retry" | "goal" => Once::ChangeThenTurn,
        // An installed bundle or skill, or a refusal.
        name if owner(name).is_none() => Once::Turn,
        _ => Once::Claimed,
    }
}

/// The id of an event of this chat, I, as the mailbox keeps it. The event
/// of `cx` has its own `event_id`; a longer one names a step of it.
pub fn event_key(cx: &Context<'_>, event_id: &str) -> String {
    let message = &cx.event.msg;
    serde_json::json!([message.platform, cx.account, message.chat_id, event_id]).to_string()
}

/// Carry out `cmd`, once for the event it came with.
///
/// In this order: permission, then what the command may do while a turn is
/// running, then the claim on the event, then the one module that owns it.
/// A refusal changes nothing. [`Effect::Silence`] is also the answer to an
/// event that was handled before.
///
/// An effect that starts a turn must be given to [`control::submit`], which
/// claims the event; with every other effect it is claimed when this
/// returns. `Err` means a store failed and the command did not take effect:
/// the caller must not acknowledge the event, and delivering it again
/// repeats the command.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    // Sent by the platform when a chat is opened. There is nothing to do,
    // and so nothing to refuse.
    if cmd.name == "start" {
        return Ok(Effect::Silence);
    }
    let refusal = if control::answers(&cmd.name) {
        control::answer_refusal(cx, cmd)
    } else {
        preferences::access(cx.config, cx.event, cmd).err()
    };
    let refusal = match refusal {
        Some(refusal) => Some(refusal),
        None => mid_turn_refusal(cx, cmd).await,
    };
    let event = event_key(cx, &cx.event.event_id);
    if let Some(refusal) = refusal {
        return said(cx, &event, Effect::Reply(refusal)).await;
    }
    match once(&cmd.name) {
        Once::Itself => run(cx, cmd).await,
        Once::Turn => {
            let effect = run(cx, cmd).await?;
            said(cx, &event, effect).await
        }
        Once::Claimed => {
            let effect = claimed(cx, cmd, &event).await?;
            if effect.as_ref().is_some_and(Effect::starts_turn) {
                // The mailbox takes the claim over with the turn.
                control::release(cx, &event).await?;
            }
            Ok(effect.unwrap_or(Effect::Silence))
        }
        Once::ChangeThenTurn => {
            let change = event_key(cx, &format!("change:{}", cx.event.event_id));
            let effect = claimed(cx, cmd, &change).await?.unwrap_or_else(|| {
                // Said only when what followed the change was never stored.
                Effect::Reply(format!(
                    "⚠️ /{} was already carried out and is not repeated, but what should have \
                     followed was lost. Send your next message as usual.",
                    cmd.name
                ))
            });
            said(cx, &event, effect).await
        }
    }
}

/// `effect`, unless it would be said a second time for `event`. One that
/// starts a turn leaves the event to the mailbox.
async fn said(cx: &Context<'_>, event: &str, effect: Effect) -> Result<Effect, String> {
    if effect.starts_turn() || control::claim(cx, event).await? {
        Ok(effect)
    } else {
        Ok(Effect::Silence)
    }
}

/// Run `cmd` under the claim `id`; `None` when that was used before. A
/// command that failed gives its claim back.
async fn claimed(cx: &Context<'_>, cmd: &Command, id: &str) -> Result<Option<Effect>, String> {
    if !control::claim(cx, id).await? {
        return Ok(None);
    }
    let failed = match run(cx, cmd).await {
        Ok(effect) => return Ok(Some(effect)),
        Err(err) => err,
    };
    if let Err(kept) = control::release(cx, id).await {
        eprintln!(
            "hermes-daemon commands: /{} failed and cannot be delivered again: {kept}",
            cmd.name
        );
    }
    Err(failed)
}

/// Why `cmd` must wait for the running turn; `None` when it need not.
async fn mid_turn_refusal(cx: &Context<'_>, cmd: &Command) -> Option<String> {
    let name = resolve(&cmd.name)?;
    if name.busy != BusyPolicy::Reject || !control::running(cx).await {
        return None;
    }
    match name.name {
        // It refuses in its own words.
        "model" => None,
        "moa" => Some("Agent is running — wait or /stop first, then run /moa.".to_owned()),
        // The running turn is what waits for the review of a write.
        "memory" | "skills" if reviews(&cmd.args) => None,
        name => Some(format!(
            "⏳ Agent is running — `/{name}` can't run mid-turn. Wait for the current response or \
             `/stop` first."
        )),
    }
}

/// Whether `/memory <args>` looks at or answers held writes, rather than
/// changing whether writes are held.
fn reviews(args: &str) -> bool {
    let verb = args.split_whitespace().next().unwrap_or("").to_lowercase();
    matches!(
        verb.as_str(),
        "" | "pending" | "diff" | "approve" | "apply" | "reject" | "deny" | "drop"
    )
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use serde_json::json;

    use super::*;
    use crate::messaging::approvals;

    /// Python `GatewayBusyMixin._PLAIN_COMMANDS`.
    const PLAIN: &str = "status context restart approve deny pause discard agents bg btw \
        kanban busy yolo verbose footer mute help profile login update version autoprune";
    /// Python `GatewayBusyMixin._IDLE_COMMANDS`.
    const IDLE: &str = "topic whoami platforms stop reasoning memory skills fast approvals \
        model personality suggestions save retry sethome compress usage billing insights \
        reload bundles debug title resume branch rollback diff goal loop refine review \
        voice curator";
    /// Python `_HM_CANONICAL_COMMANDS`.
    const CANONICAL: &str = "new start learn plan init blueprint undo queue steer moa";

    const ALIASES: [(&str, &str); 12] = [
        ("reset", "new"),
        ("fork", "branch"),
        ("compact", "compress"),
        ("tasks", "agents"),
        ("q", "queue"),
        ("s", "steer"),
        ("ctx", "context"),
        ("suggest", "suggestions"),
        ("bp", "blueprint"),
        ("v", "version"),
        ("yes", "approve"),
        ("no", "deny"),
    ];

    const OPERATOR: Viewer<'static> = Viewer {
        operator: true,
        granted: None,
    };
    const USER: Viewer<'static> = Viewer {
        operator: false,
        granted: None,
    };

    fn command(name: &str, args: &str) -> Option<Command> {
        Some(Command {
            name: name.to_owned(),
            args: args.to_owned(),
        })
    }

    fn answer(text: &str) -> Option<Effect> {
        let cmd = parse(text).expect("a slash command");
        builtin(&cmd, &json!({}), USER, |_| false)
    }

    /// The command names a help text lists, in order.
    fn listed(help: &str) -> Vec<String> {
        help.lines()
            .filter_map(|l| l.strip_prefix("`/"))
            .map(|l| {
                let end = l.find([' ', '`']).expect("a closing tick");
                l[..end].to_owned()
            })
            .collect()
    }

    #[test]
    fn commands_catalog() {
        let expected: Vec<&str> = [PLAIN, IDLE, CANONICAL]
            .iter()
            .flat_map(|names| names.split_whitespace())
            .collect();
        assert_eq!(expected.len(), 65);

        let mut seen: HashMap<&str, usize> = HashMap::new();
        for d in CATALOG {
            *seen.entry(d.name).or_default() += 1;
            assert!(!d.description.is_empty(), "/{} has no description", d.name);
        }
        for name in &expected {
            assert_eq!(seen.get(name), Some(&1), "/{name} must appear exactly once");
        }
        assert_eq!(CATALOG.len(), expected.len(), "a name outside the lists");

        // Every alias belongs to one command and hides no canonical name.
        let mut aliases: Vec<(&str, &str)> = CATALOG
            .iter()
            .flat_map(|d| d.aliases.iter().map(|a| (*a, d.name)))
            .collect();
        aliases.sort_unstable();
        let mut wanted = ALIASES.to_vec();
        wanted.sort_unstable();
        assert_eq!(aliases, wanted);
        for (alias, name) in ALIASES {
            assert!(!seen.contains_key(alias), "/{alias} is also a command");
            assert_eq!(parse(&format!("/{alias} X")), command(name, "X"));
        }
        assert_eq!(parse("/q later"), command("queue", "later"));
        assert_eq!(parse("/ctx"), command("context", ""));
        assert_eq!(parse("/reset"), command("new", ""));

        for plain in ["hello", "", "  ", "/", "/ stop", "1/2", "say /stop", "stop"] {
            assert_eq!(parse(plain), None, "{plain:?} is an ordinary turn");
        }
        assert_eq!(parse("/home/me/notes.txt summarise"), None);

        assert_eq!(answer("/start"), Some(Effect::Silence));
        assert_eq!(answer("/start deep-link"), Some(Effect::Silence));
    }

    #[test]
    fn commands_normalize_name_not_payload() {
        assert_eq!(
            parse("  /QUEUE Fix /Stop in My_File\nThen B  "),
            command("queue", "Fix /Stop in My_File\nThen B")
        );
        assert_eq!(parse("/Plan\tShip IT"), command("plan", "Ship IT"));
        assert_eq!(parse("/My_Skill Arg_One"), command("my-skill", "Arg_One"));
    }

    #[test]
    fn commands_help_filters() {
        let off = json!({});
        let on = json!({
            "display": {"tool_progress_command": true},
            "skills": {"write_approval": "yes"},
        });
        let operator_only = [
            "sethome",
            "pause",
            "login",
            "restart",
            "update",
            "autoprune",
            "yolo",
            "reload",
            "diff",
            "rollback",
        ];

        let user = listed(&help(&off, USER));
        assert!(user.contains(&"help".to_owned()) && user.contains(&"model".to_owned()));
        for name in operator_only {
            assert!(!user.iter().any(|n| n == name), "/{name} shown to a user");
        }
        for name in ["verbose", "skills"] {
            assert!(!user.iter().any(|n| n == name), "/{name} is disabled");
        }
        for cli_only in ["clear", "exit", "quit", "timestamps", "always", "cancel"] {
            assert!(!listed(&help(&on, OPERATOR)).iter().any(|n| n == cli_only));
            assert!(resolve(cli_only).is_none(), "/{cli_only} is not a command");
        }
        assert_eq!(user.len(), CATALOG.len() - operator_only.len() - 2);

        // Each gate opens its own command, for text as for booleans.
        let user_on = listed(&help(&on, USER));
        assert!(user_on.contains(&"verbose".to_owned()));
        assert!(user_on.contains(&"skills".to_owned()));
        assert_eq!(listed(&help(&on, OPERATOR)).len(), CATALOG.len());
        for closed in [
            json!({"display": {"tool_progress_command": false}}),
            json!({"display": {"tool_progress_command": "off"}}),
            json!({"display": {"tool_progress_command": null}}),
            json!({"display": "on"}),
            json!({"skills": {"write_approval": true}}),
            Value::Null,
        ] {
            let shown = listed(&help(&closed, OPERATOR));
            assert!(!shown.contains(&"verbose".to_owned()), "{closed}");
        }

        // Restricted: the floor plus the grants, never an operator command.
        let granted: HashSet<String> = ["model", "restart"].map(str::to_owned).into();
        let restricted = Viewer {
            operator: false,
            granted: Some(&granted),
        };
        let shown: BTreeSet<String> = listed(&help(&on, restricted)).into_iter().collect();
        assert_eq!(
            shown,
            ["help", "model", "whoami"].map(str::to_owned).into(),
            "grants widen the floor only"
        );

        // The reply to /help is that same filtered text.
        assert_eq!(answer("/help"), Some(Effect::Reply(help(&off, USER))));
        assert!(
            help(&off, USER).contains(
                "\n`/new [name]` -- Start a new session (fresh session ID + history) \
                 (alias: `/reset`)"
            ),
            "{}",
            help(&off, USER)
        );
    }

    #[test]
    fn commands_help_pages_and_filter() {
        let config = json!({});
        let ask = |text: &str, viewer: Viewer<'_>| match builtin(
            &parse(text).unwrap(),
            &config,
            viewer,
            |_| false,
        ) {
            Some(Effect::Reply(reply)) => reply,
            other => panic!("{text}: {other:?}"),
        };
        let all = listed(&help(&config, USER));
        let pages = all.len().div_ceil(HELP_PAGE_SIZE);
        assert!(pages > 2);
        let mut seen = Vec::new();
        for page in 1..=pages {
            let shown = ask(&format!("/help {page}"), USER);
            let header = format!(
                "📚 **Commands** ({} total, page {page}/{pages})\n",
                all.len()
            );
            assert!(shown.starts_with(&header), "{shown}");
            assert_eq!(shown.contains("← prev"), page > 1, "{shown}");
            assert_eq!(shown.contains("next →"), page < pages, "{shown}");
            let names = shown.lines().filter(|line| line.contains("` -- "));
            seen.extend(listed(&names.collect::<Vec<_>>().join("\n")));
        }
        assert_eq!(seen, all, "every command once, in order");
        for (asked, shown) in [("0", 1), ("-3", 1), ("99", pages)] {
            let page = ask(&format!("/help {asked}"), USER);
            let note =
                format!("_(Requested page {asked} was out of range, showing page {shown}.)_");
            assert!(page.ends_with(&note), "{page}");
        }

        // A filter looks at names, aliases and descriptions.
        assert_eq!(listed(&ask("/help /TITLE", USER)), ["title"]);
        assert!(listed(&ask("/help ctx", USER)).contains(&"context".to_owned()));
        assert!(!listed(&ask("/help gateway", USER)).contains(&"restart".to_owned()));
        assert!(listed(&ask("/help gateway", OPERATOR)).contains(&"restart".to_owned()));
        assert_eq!(
            ask("/help zz`*[x](y)", USER),
            "No command matches 'zzxy'. Send /help for all of them."
        );

        // Pages have a permission of their own; without it there is one.
        let granted: HashSet<String> = ["help", "model"].map(str::to_owned).into();
        let restricted = |granted| Viewer {
            operator: false,
            granted: Some(granted),
        };
        assert_eq!(
            ask("/help 1", restricted(&granted)),
            help(&config, restricted(&granted))
        );
        let granted: HashSet<String> = ["model", "help-pages"].map(str::to_owned).into();
        assert!(ask("/help 1", restricted(&granted)).contains("page 1/1)"));
    }

    /// What `/help` promises must exist: neither a skill list nor a queue
    /// editor does.
    #[test]
    fn commands_hints_match_what_chats_can_do() {
        let hint = |name: &str| resolve(name).unwrap().usage;
        assert_eq!(hint("help"), "[<page>|<filter>]");
        assert_eq!(hint("queue"), "<prompt>");
        assert!(!resolve("help").unwrap().description.contains("skills"));
    }

    #[test]
    fn commands_unknown_is_refused_after_installed_names() {
        let refusal = |name: &str| {
            Some(Effect::Reply(format!(
                "Unknown command /{name}. Try /help."
            )))
        };
        assert_eq!(answer("/Not_Here Secret payload"), refusal("not-here"));
        assert_eq!(answer("/clear"), refusal("clear"));
        assert_eq!(answer("/exit"), refusal("exit"));

        // A bundle or skill name belongs to its module; it is looked up
        // by its normalised name and cannot shadow a built-in.
        let cmd = parse("/My_Skill go").unwrap();
        let installed = |name: &str| name == "my-skill";
        assert_eq!(builtin(&cmd, &json!({}), USER, installed), None);
        for text in ["/model gpt", "/stop", "/always", "/cancel"] {
            let cmd = parse(text).unwrap();
            let asked = |name: &str| -> bool { panic!("looked up /{name}") };
            assert_eq!(builtin(&cmd, &json!({}), USER, asked), None, "{text}");
        }
        assert_eq!(
            builtin(&parse("/start").unwrap(), &json!({}), USER, |_| true),
            Some(Effect::Silence)
        );

        // The echo carries no markup or mention and is bounded.
        assert_eq!(answer("/x`*[a](b)@all"), refusal("xaball"));
        assert_eq!(answer(&format!("/{}", "a".repeat(5_000))), {
            refusal(&"a".repeat(ECHO_MAX_CHARS))
        });
    }

    #[test]
    fn commands_for_another_bot_never_resolve() {
        for text in [
            "/stop@anotherbot",
            "/new@anotherbot now",
            "/start@anotherbot",
        ] {
            let cmd = parse(text).unwrap();
            assert!(resolve(&cmd.name).is_none(), "{text} resolved");
            assert!(
                matches!(answer(text), Some(Effect::Reply(r)) if r.starts_with("Unknown command")),
                "{text}"
            );
        }
    }

    /// `/approve` and `/deny` are parsed twice: here for dispatch, then by
    /// the approval module for their arguments. Both must agree.
    #[test]
    fn commands_agree_with_approval_parsing() {
        for text in [
            "/approve",
            "/YES all Session",
            "/approve always",
            "/deny",
            "/No all Not On Prod",
            "/deny Because I said so",
            "/status",
            "/always",
            "/cancel",
            "yes",
            "/approved",
        ] {
            let direct = approvals::Command::parse(text);
            let cmd = parse(text);
            let name = cmd.as_ref().map(|c| c.name.as_str());
            match &direct {
                Some(approvals::Command::Approve { .. }) => assert_eq!(name, Some("approve")),
                Some(approvals::Command::Deny { .. }) => assert_eq!(name, Some("deny")),
                None => assert!(!matches!(name, Some("approve" | "deny")), "{text}"),
            }
            if let Some(cmd) = cmd {
                let rebuilt = format!("/{} {}", cmd.name, cmd.args);
                assert_eq!(approvals::Command::parse(&rebuilt), direct, "{text}");
            }
        }
    }
}
