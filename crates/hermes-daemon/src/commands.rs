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
//! 3. [`builtin`] answers what the catalogue itself owns: the silent
//!    `/start`, `/help`, and the refusal of an unknown name. Every other
//!    command belongs to a command module.
//!
//! This module decides visibility, not permission: the dispatcher checks
//! access before any side effect, whatever `/help` showed.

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
    /// Run a separate child turn owned by this chat.
    Child {
        /// The child's user text.
        prompt: String,
        /// Whether the child starts from a copy of this conversation.
        fork: bool,
    },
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
        usage: "[<prompt>|list|edit N <prompt>|rm N|move A B|clear]",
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
        description: "Show available commands (/help skills lists skill commands, /help <text> filters)",
        usage: "[<page>|skills|<filter>]",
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

/// The `/help` text: one line per command `viewer` may be shown.
pub fn help(config: &Value, viewer: Viewer<'_>) -> String {
    let mut out = HELP_HEADER.to_owned();
    for d in CATALOG.iter().filter(|d| d.visible(config, viewer)) {
        let gap = if d.usage.is_empty() { "" } else { " " };
        out.push_str(&format!(
            "\n`/{}{gap}{}` -- {}",
            d.name, d.usage, d.description
        ));
        if !d.aliases.is_empty() {
            let names: Vec<String> = d.aliases.iter().map(|a| format!("`/{a}`")).collect();
            out.push_str(&format!(" (alias: {})", names.join(", ")));
        }
    }
    out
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
        "help" => Some(Effect::Reply(help(config, viewer))),
        name if resolve(name).is_some() || RESERVED.contains(&name) || installed(name) => None,
        name => Some(Effect::Reply(unknown(name))),
    }
}

/// The refusal of an unknown command. The name is sender-controlled, so
/// only letters, digits and hyphens of it are repeated: no markup, link
/// or mention can be smuggled into the reply.
fn unknown(name: &str) -> String {
    let name: String = name
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '-')
        .take(ECHO_MAX_CHARS)
        .collect();
    format!("Unknown command /{name}. Try /help.")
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
