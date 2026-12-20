//! `discord` and `discord_admin` tools: Discord server introspection,
//! moderation and management over the REST transport, ported from Python
//! `tools/discord_tool.py`.
//!
//! T1 covers the nine read actions and T2 the six mutations: each row of
//! the Interfaces action table becomes a manifest entry with its required
//! parameters and description, and the JSON schema exposes the `action`
//! enum filtered by tool membership, the `members_intent` capability and
//! the `discord.server_actions` allowlist. Empty visible sets omit the
//! spec entirely (`None`).
//!
//! Dispatch repeats every validation before forming a request path: tool
//! membership, the explicit allowlist, the members intent, required
//! parameters in manifest order, snowflake shape, and the operator guild
//! / channel scope (plus the role scope and thread field checks for
//! mutations). Denied calls never touch the transport. Successful reads
//! return the projected narrow shapes from [`results`] with the scope
//! filter applied first; mutations shape their own fixed success
//! envelopes in this module and never route provider JSON through
//! [`results::project`].
//!
//! Security: invalid id values are never echoed, provider error bodies
//! are never surfaced (403s map to the fixed Python guidance without the
//! raw body), and no credential or URL input exists — the transport owns
//! auth. Both tools register sequential (`parallel_safe=false`) because
//! mixed reads and writes share a single tool name.

pub mod results;

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use hermes_contracts::{ContractsResult, ToolCall, ToolSpec};
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, handler_fn, register_many_atomic};
use hermes_discord::transport::encode_query;
use hermes_discord::{
    BucketPacer, ReqwestTransport, RestOutcome, RestTransport, VALID_THREAD_AUTO_ARCHIVE_MINUTES,
    create_thread_payload, request_paced,
};

/// Which model tool a call targets: `discord` (core participation) or
/// `discord_admin` (server management).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiscordTool {
    /// Core tool: message/member reads plus thread creation.
    Core,
    /// Admin tool: guild/server/channel/role/member reads plus pins,
    /// message deletion and role management.
    Admin,
}

impl DiscordTool {
    /// Registered tool name.
    fn name(self) -> &'static str {
        match self {
            DiscordTool::Core => "discord",
            DiscordTool::Admin => "discord_admin",
        }
    }

    /// Whether `action` belongs to this tool's read or mutation set.
    fn owns(self, action: &Action) -> bool {
        action.core == (self == DiscordTool::Core)
    }
}

/// Operator scope for Discord reads: explicit guild/channel/role
/// allowlists plus the action allowlist (`discord.server_actions`) and
/// the Server Members intent flag. Empty id sets mean that dimension is
/// unrestricted; `actions == Some(empty)` denies everything.
#[derive(Clone, Debug)]
pub struct DiscordScope {
    /// Authorized guild (server) ids.
    pub guilds: HashSet<String>,
    /// Authorized channel ids (in gateway turns: the active channel).
    pub channels: HashSet<String>,
    /// Authorized role ids (enforced by T2's role mutations).
    pub roles: HashSet<String>,
    /// Explicit action allowlist; `None` allows the visible set.
    pub actions: Option<HashSet<String>>,
    /// Server Members privileged intent (gates member reads).
    pub members_intent: bool,
}

impl DiscordScope {
    /// Scope pinned to one admitted chat turn: exactly the
    /// authenticated guild and native channel, nothing else. Built
    /// only from the post-admission event's guild scope and native
    /// channel (T3): the caller layers the operator action
    /// allowlist and the probed members intent on top. An empty
    /// role set keeps role mutations unrestricted, matching the
    /// operator-scope semantics above.
    pub fn admitted(guild: &str, channel: &str) -> Self {
        Self {
            guilds: [guild.to_owned()].into_iter().collect(),
            channels: [channel.to_owned()].into_iter().collect(),
            roles: HashSet::new(),
            actions: None,
            members_intent: false,
        }
    }
}

/// Probed application capabilities for one bot token: the
/// privileged intent flags from GET `applications/@me` (T3). Both
/// default to absent; a probe that cannot prove an intent leaves
/// it off (fail closed). This deliberately differs from the
/// Python `_PERMISSIVE_CAPS` default (all on until detected):
/// here an undetected intent hides its actions instead of
/// exposing them to a call-time 403.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscordCapabilities {
    /// Server Members intent (flag bits 14/15): member actions are
    /// exposed only when this holds.
    pub members_intent: bool,
    /// Message Content intent (flag bits 18/19): when absent, reads
    /// keep returning message metadata while the schema carries the
    /// upstream hint that `content` is limited to mentions and DMs.
    pub message_content: bool,
}

impl DiscordCapabilities {
    /// Fail-closed probe result: no intent proven.
    fn unknown() -> Self {
        Self {
            members_intent: false,
            message_content: false,
        }
    }
}

/// One row of the Interfaces action table, shared by reads and mutations.
struct Action {
    /// Action name as it appears in the schema enum.
    name: &'static str,
    /// Required parameters, in manifest (error-message) order.
    required: &'static [&'static str],
    /// Manifest signature fragment, e.g. `"(guild_id, user_id)"`.
    signature: &'static str,
    /// One-line description from the Python manifest.
    description: &'static str,
    /// `true` for the core `discord` tool, `false` for `discord_admin`.
    core: bool,
    /// Whether the Server Members intent gates this action.
    members_intent: bool,
}

/// Read actions in Interfaces table order (single source of truth for
/// schema order, dispatch membership and required-parameter order).
const READ_ACTIONS: &[Action] = &[
    Action {
        name: "list_guilds",
        required: &[],
        signature: "()",
        description: "list servers the bot is in",
        core: false,
        members_intent: false,
    },
    Action {
        name: "server_info",
        required: &["guild_id"],
        signature: "(guild_id)",
        description: "server details + member counts",
        core: false,
        members_intent: false,
    },
    Action {
        name: "list_channels",
        required: &["guild_id"],
        signature: "(guild_id)",
        description: "all channels grouped by category",
        core: false,
        members_intent: false,
    },
    Action {
        name: "channel_info",
        required: &["channel_id"],
        signature: "(channel_id)",
        description: "single channel details",
        core: false,
        members_intent: false,
    },
    Action {
        name: "list_roles",
        required: &["guild_id"],
        signature: "(guild_id)",
        description: "roles sorted by position",
        core: false,
        members_intent: false,
    },
    Action {
        name: "member_info",
        required: &["guild_id", "user_id"],
        signature: "(guild_id, user_id)",
        description: "lookup a specific member",
        core: false,
        members_intent: true,
    },
    Action {
        name: "search_members",
        required: &["guild_id", "query"],
        signature: "(guild_id, query)",
        description: "find members by name prefix",
        core: true,
        members_intent: true,
    },
    Action {
        name: "fetch_messages",
        required: &["channel_id"],
        signature: "(channel_id)",
        description: "recent messages; optional before/after snowflakes",
        core: true,
        members_intent: false,
    },
    Action {
        name: "list_pins",
        required: &["channel_id"],
        signature: "(channel_id)",
        description: "pinned messages in a channel",
        core: false,
        members_intent: false,
    },
];

/// Mutation actions in Interfaces table order, appended after the reads
/// in the schema enum exactly like Python's `_ACTION_MANIFEST`.
/// `create_thread` is the core participation write; the pin/delete/role
/// actions belong to the admin tool. None is members-intent gated.
const MUT_ACTIONS: &[Action] = &[
    Action {
        name: "pin_message",
        required: &["channel_id", "message_id"],
        signature: "(channel_id, message_id)",
        description: "pin a message",
        core: false,
        members_intent: false,
    },
    Action {
        name: "unpin_message",
        required: &["channel_id", "message_id"],
        signature: "(channel_id, message_id)",
        description: "unpin a message",
        core: false,
        members_intent: false,
    },
    Action {
        name: "delete_message",
        required: &["channel_id", "message_id"],
        signature: "(channel_id, message_id)",
        description: "delete a message",
        core: false,
        members_intent: false,
    },
    Action {
        name: "create_thread",
        required: &["channel_id", "name"],
        signature: "(channel_id, name)",
        description: "create a public thread; optional message_id anchor",
        core: true,
        members_intent: false,
    },
    Action {
        name: "add_role",
        required: &["guild_id", "user_id", "role_id"],
        signature: "(guild_id, user_id, role_id)",
        description: "assign a role",
        core: false,
        members_intent: false,
    },
    Action {
        name: "remove_role",
        required: &["guild_id", "user_id", "role_id"],
        signature: "(guild_id, user_id, role_id)",
        description: "remove a role",
        core: false,
        members_intent: false,
    },
];

/// Whether `action` is a T2 mutation (fixed success envelopes) rather
/// than a T1/T5 read (projected through [`results::project`]).
fn is_mutation(action: &str) -> bool {
    MUT_ACTIONS.iter().any(|item| item.name == action)
}

/// Whether `name` is a known Discord action on either tool (T3:
/// unknown `discord.server_actions` entries are dropped with a
/// warning instead of narrowing the visible set by accident).
pub fn is_known_action(name: &str) -> bool {
    READ_ACTIONS
        .iter()
        .chain(MUT_ACTIONS.iter())
        .any(|item| item.name == name)
}

/// Upper bound for the T3 capability probe (Python `_discord_request`
/// uses `timeout=5` for `_fetch_capabilities`). The transport's own
/// 15 s client timeout stays the backstop; this bound keeps gateway
/// startup and messaging latency capped at five seconds.
const CAPABILITY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Application flag bits from GET `applications/@me` (Python
/// `_FLAGS_GUILD_MEMBERS`: the base intent or its <100-guild
/// limited variant grants member actions).
const FLAGS_GUILD_MEMBERS: u64 = (1 << 14) | (1 << 15);
/// Application flag bits for the Message Content intent (Python
/// `_FLAGS_MESSAGE_CONTENT`, base or limited variant).
const FLAGS_MESSAGE_CONTENT: u64 = (1 << 18) | (1 << 19);

/// Upstream limited-content hint (Python `_CONTENT_NOTE`), appended
/// to a tool description when the Message Content intent is absent:
/// message metadata is still returned, but `content` is limited to
/// mentions and DMs.
const CONTENT_NOTE_NAMES: [&str; 2] = ["fetch_messages", "list_pins"];
fn content_note(names: &[&str]) -> String {
    format!(
        "\n\nNOTE: Bot does NOT have the MESSAGE_CONTENT privileged intent. {} will return message metadata (author, \
         timestamps, attachments, reactions, pin state) but `content` will be \
         empty for messages not sent as a direct mention to the bot or in DMs. \
         Enable the intent in the Discord Developer Portal to see all content.",
        names.join(" and ")
    )
}

/// Parameters every Discord id travels in; all are strings of 1-20
/// ASCII digits naming a nonzero snowflake.
const ID_FIELDS: &[&str] = &[
    "guild_id",
    "channel_id",
    "user_id",
    "role_id",
    "message_id",
    "before",
    "after",
];

/// Fixed 403 guidance per action, from Python `_ACTION_403_HINT`
/// without the raw body (which is never surfaced).
fn forbidden_hint(action: &str) -> Option<&'static str> {
    match action {
        "fetch_messages" | "list_pins" => {
            Some("Bot cannot view this channel (missing VIEW_CHANNEL or READ_MESSAGE_HISTORY).")
        }
        "channel_info" => Some("Bot cannot view this channel (missing VIEW_CHANNEL)."),
        "search_members" => Some(
            "Likely missing the Server Members privileged intent — enable it in the Discord Developer Portal under your bot's settings.",
        ),
        "member_info" => Some(
            "Bot cannot see this guild member (missing Server Members intent or insufficient permissions).",
        ),
        "pin_message" => Some(
            "Bot lacks MANAGE_MESSAGES permission in this channel. Ask the server admin to grant the bot a role that has MANAGE_MESSAGES, or a per-channel overwrite.",
        ),
        "unpin_message" => Some("Bot lacks MANAGE_MESSAGES permission in this channel."),
        "delete_message" => Some(
            "Bot lacks MANAGE_MESSAGES permission in this channel, or cannot view the channel/message.",
        ),
        "create_thread" => {
            Some("Bot lacks CREATE_PUBLIC_THREADS in this channel, or cannot view it.")
        }
        "add_role" => Some(
            "Either the bot lacks MANAGE_ROLES, or the target role sits higher than the bot's highest role. Roles can only be assigned below the bot's own position in the role hierarchy.",
        ),
        "remove_role" => Some(
            "Either the bot lacks MANAGE_ROLES, or the target role sits higher than the bot's highest role.",
        ),
        _ => None,
    }
}

/// Read dispatch state: transport, operator scope and the 429 bucket pacer.
pub struct DiscordTools {
    transport: Arc<dyn RestTransport>,
    scope: DiscordScope,
    pacer: Mutex<BucketPacer>,
    /// Message Content intent as last probed: when false the specs
    /// carry the upstream limited-content hint. Defaults to true so
    /// unprobed dispatch keeps the historical schemas byte-for-byte;
    /// chat turns apply the probe result before registering.
    message_content: bool,
    /// Hide guild-wide member search from the core tool even when
    /// the members intent holds (T3: ordinary chat turns expose
    /// `search_members` to configured admin users only). Defaults
    /// to false (historical visibility); the admin tool is
    /// unaffected either way.
    core_search_admin_only: bool,
}

impl DiscordTools {
    /// Build dispatch over an injected transport (tests script outcomes here).
    pub fn new(transport: Arc<dyn RestTransport>, scope: DiscordScope) -> Self {
        Self {
            transport,
            scope,
            pacer: Mutex::new(BucketPacer::new()),
            message_content: true,
            core_search_admin_only: false,
        }
    }

    /// Build dispatch over the fixed Discord API base with `token`.
    pub fn from_token(token: String, scope: DiscordScope) -> Self {
        Self::new(Arc::new(ReqwestTransport::new(token)), scope)
    }

    /// Build dispatch with `token` but route REST through `base_url`
    /// (loopback fixtures and proxies in gating tests). Production
    /// turns use [`Self::from_token`]; the probe and dispatch both
    /// run against this base.
    pub fn from_token_with_base(token: String, scope: DiscordScope, base_url: &str) -> Self {
        Self::new(
            Arc::new(ReqwestTransport::with_base(token, base_url)),
            scope,
        )
    }

    /// Layer probed capabilities onto dispatch: the members intent
    /// gates member actions through the scope, and a missing
    /// message-content intent annotates the specs (T3).
    pub fn apply_capabilities(&mut self, caps: &DiscordCapabilities) {
        self.scope.members_intent = caps.members_intent;
        self.message_content = caps.message_content;
    }

    /// Capabilities currently applied to this dispatch.
    pub fn capabilities(&self) -> DiscordCapabilities {
        DiscordCapabilities {
            members_intent: self.scope.members_intent,
            message_content: self.message_content,
        }
    }

    /// Hide guild-wide member search from the core `discord` tool
    /// (T3: `search_members` is admin-only on chat turns). The
    /// admin tool keeps its own member actions regardless.
    pub fn with_core_search_admin_only(mut self, admin_only: bool) -> Self {
        self.core_search_admin_only = admin_only;
        self
    }

    /// Probe the application intent flags via GET `applications/@me`
    /// on this dispatch's own bot transport (Python
    /// `_fetch_capabilities`), bounded by [`CAPABILITY_TIMEOUT`].
    /// Any failure — timeout, non-2xx, unreadable body — answers
    /// fail-closed (no intent proven), never an error: the probe
    /// hides member actions but never breaks boot or messaging.
    pub async fn probe_capabilities(&self) -> DiscordCapabilities {
        let outcome = tokio::time::timeout(
            CAPABILITY_TIMEOUT,
            self.transport
                .request("GET", "applications/@me", &Value::Null),
        )
        .await;
        let Ok(Ok(outcome)) = outcome else {
            return DiscordCapabilities::unknown();
        };
        if !(200..300).contains(&outcome.status) {
            return DiscordCapabilities::unknown();
        }
        let body: Value = serde_json::from_slice(&outcome.body).unwrap_or(Value::Null);
        let flags = body.get("flags").and_then(Value::as_u64).unwrap_or(0);
        DiscordCapabilities {
            members_intent: flags & FLAGS_GUILD_MEMBERS != 0,
            message_content: flags & FLAGS_MESSAGE_CONTENT != 0,
        }
    }

    /// Actions visible to `tool` after tool membership, members-intent
    /// and allowlist filtering, in manifest order. Chat turns for
    /// ordinary actors additionally hide guild-wide member search
    /// from the core tool (T3: admin-only).
    fn visible_actions(&self, tool: DiscordTool) -> Vec<&'static Action> {
        READ_ACTIONS
            .iter()
            .chain(MUT_ACTIONS.iter())
            .filter(|action| tool.owns(action))
            .filter(|action| self.scope.members_intent || !action.members_intent)
            .filter(|action| {
                !(self.core_search_admin_only
                    && tool == DiscordTool::Core
                    && action.name == "search_members")
            })
            .filter(|action| {
                self.scope
                    .actions
                    .as_ref()
                    .is_none_or(|allow| allow.contains(action.name))
            })
            .collect()
    }

    /// JSON schema for `tool`, or `None` when no action is visible
    /// (empty specs are omitted, never registered).
    pub fn spec(&self, tool: DiscordTool) -> Option<ToolSpec> {
        let actions = self.visible_actions(tool);
        if actions.is_empty() {
            return None;
        }
        let names: Vec<&str> = actions.iter().map(|action| action.name).collect();
        let manifest_block = actions
            .iter()
            .map(|action| {
                format!(
                    "  {}{}  — {}",
                    action.name, action.signature, action.description
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let (lead, guidance) = match tool {
            DiscordTool::Core => (
                "Read and participate in a Discord server.",
                "Use the channel_id from the current conversation context. \
                 Use search_members to look up user IDs by name prefix.",
            ),
            DiscordTool::Admin => (
                "Manage a Discord server via the REST API.",
                "Call list_guilds first to discover guild_ids, then list_channels for \
                 channel_ids. Runtime errors will tell you if the bot lacks a specific \
                 per-guild permission (e.g. MANAGE_ROLES for add_role).",
            ),
        };
        // Without the Message Content intent the reads keep
        // returning message metadata while `content` is limited
        // (T3: the upstream Python `_CONTENT_NOTE`, appended after
        // the guidance exactly as upstream renders it).
        let content_note = if !self.message_content {
            let mut names: Vec<&str> = actions
                .iter()
                .map(|action| action.name)
                .filter(|name| CONTENT_NOTE_NAMES.contains(name))
                .collect();
            names.sort();
            names.dedup();
            (!names.is_empty()).then(|| content_note(&names))
        } else {
            None
        }
        .unwrap_or_default();
        Some(ToolSpec {
            name: tool.name().to_string(),
            description: format!(
                "{lead}\n\nAvailable actions:\n{manifest_block}\n\n{guidance}{content_note}"
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": names},
                    "guild_id": {"type": "string", "description": "Discord server (guild) ID."},
                    "channel_id": {"type": "string", "description": "Discord channel ID."},
                    "user_id": {"type": "string", "description": "Discord user ID."},
                    "role_id": {"type": "string", "description": "Discord role ID."},
                    "message_id": {"type": "string", "description": "Discord message ID."},
                    "query": {"type": "string", "description": "Member name prefix to search for (search_members)."},
                    "name": {"type": "string", "description": "New thread name (create_thread)."},
                    "auto_archive_duration": {
                        "type": "integer",
                        "enum": [60, 1440, 4320, 10080],
                        "description": "Thread archive duration in minutes (create_thread, default 1440)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Max results (default 50). Applies to fetch_messages, search_members."
                    },
                    "before": {"type": "string", "description": "Snowflake ID for reverse pagination (fetch_messages)."},
                    "after": {"type": "string", "description": "Snowflake ID for forward pagination (fetch_messages)."}
                },
                "required": ["action"]
            }),
        })
    }

    /// Shared dispatch for both tools: tool membership, the explicit
    /// allowlist, the members intent, required parameters in manifest
    /// order, id shape, then operator scope — all before any request is
    /// formed. Denied and invalid calls return before the transport is
    /// touched. Mutations branch to [`Self::execute_mutation`]; reads keep
    /// the projected path below.
    pub async fn execute(&self, tool: DiscordTool, args: &Value) -> Value {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        let meta = match READ_ACTIONS
            .iter()
            .chain(MUT_ACTIONS.iter())
            .find(|item| item.name == action && tool.owns(item))
        {
            Some(meta) => meta,
            None => return unknown_action(action, &self.visible_actions(tool)),
        };
        if let Some(allow) = &self.scope.actions
            && !allow.contains(action)
        {
            return disabled_action(action, allow);
        }
        if meta.members_intent && !self.scope.members_intent {
            return unknown_action(action, &self.visible_actions(tool));
        }
        let missing: Vec<&str> = meta
            .required
            .iter()
            .copied()
            .filter(|field| arg_str(args, field).is_none())
            .collect();
        if !missing.is_empty() {
            return json!({
                "error": format!(
                    "Missing required parameters for '{action}': {}",
                    missing.join(", ")
                ),
            });
        }
        for field in ID_FIELDS {
            if let Some(value) = arg_str(args, field)
                && hermes_discord::parse_snowflake(value, field).is_err()
            {
                return json!({
                    "error": format!(
                        "Invalid parameter '{field}': expected 1-20 ASCII digits."
                    ),
                });
            }
        }
        if is_mutation(action) {
            return self.execute_mutation(meta, args).await;
        }
        if let Some(query) = arg_str(args, "query")
            && query.chars().count() > 100
        {
            return json!({
                "error": "Invalid parameter 'query': expected a 1-100 character name prefix.",
            });
        }
        if arg_str(args, "before").is_some() && arg_str(args, "after").is_some() {
            return json!({
                "error": "Parameters 'before' and 'after' cannot be combined; pass only one.",
            });
        }
        if let Err(payload) = self.check_scope(action, args).await {
            return payload;
        }
        let limit: Option<i64> = match args.get("limit") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => Some(n.as_i64().unwrap_or(50).clamp(1, 100)),
            Some(Value::String(s)) => Some(s.parse::<i64>().unwrap_or(50).clamp(1, 100)),
            Some(_) => Some(50),
        };
        let path = match action {
            "list_guilds" => "users/@me/guilds".to_string(),
            "server_info" => {
                let guild_id = arg_str(args, "guild_id").unwrap_or("");
                format!(
                    "guilds/{guild_id}?{}",
                    encode_query(&[("with_counts", "true")])
                )
            }
            "list_channels" => {
                format!(
                    "guilds/{}/channels",
                    arg_str(args, "guild_id").unwrap_or("")
                )
            }
            "channel_info" => {
                format!("channels/{}", arg_str(args, "channel_id").unwrap_or(""))
            }
            "list_roles" => {
                format!("guilds/{}/roles", arg_str(args, "guild_id").unwrap_or(""))
            }
            "member_info" => format!(
                "guilds/{}/members/{}",
                arg_str(args, "guild_id").unwrap_or(""),
                arg_str(args, "user_id").unwrap_or("")
            ),
            "search_members" => {
                let mut owned = vec![(
                    "query".to_string(),
                    arg_str(args, "query").unwrap_or("").to_string(),
                )];
                if let Some(n) = limit {
                    owned.push(("limit".to_string(), n.to_string()));
                }
                let refs: Vec<(&str, &str)> = owned
                    .iter()
                    .map(|(key, value)| (key.as_str(), value.as_str()))
                    .collect();
                format!(
                    "guilds/{}/members/search?{}",
                    arg_str(args, "guild_id").unwrap_or(""),
                    encode_query(&refs)
                )
            }
            "fetch_messages" => {
                let mut owned = Vec::new();
                if let Some(n) = limit {
                    owned.push(("limit".to_string(), n.to_string()));
                }
                for key in ["before", "after"] {
                    if let Some(value) = arg_str(args, key) {
                        owned.push((key.to_string(), value.to_string()));
                    }
                }
                let refs: Vec<(&str, &str)> = owned
                    .iter()
                    .map(|(key, value)| (key.as_str(), value.as_str()))
                    .collect();
                let query = encode_query(&refs);
                if query.is_empty() {
                    format!(
                        "channels/{}/messages",
                        arg_str(args, "channel_id").unwrap_or("")
                    )
                } else {
                    format!(
                        "channels/{}/messages?{query}",
                        arg_str(args, "channel_id").unwrap_or("")
                    )
                }
            }
            "list_pins" => {
                format!(
                    "channels/{}/pins",
                    arg_str(args, "channel_id").unwrap_or("")
                )
            }
            _ => return unknown_action(action, &self.visible_actions(tool)),
        };
        let outcome = match self.get(&path).await {
            Ok(outcome) => outcome,
            Err(error) => return json!({"error": error}),
        };
        if !(200..300).contains(&outcome.status) {
            return map_status(action, outcome.status);
        }
        let body: Value = match serde_json::from_slice(&outcome.body) {
            Ok(body) => body,
            Err(_) => return json!({"error": "Discord API returned an invalid result."}),
        };
        let scoped = match action {
            "list_guilds" => filter_ids(body, &self.scope.guilds),
            "list_channels" => filter_ids(body, &self.scope.channels),
            _ => body,
        };
        match results::project(action, scoped) {
            Ok(projected) => projected,
            Err(message) => json!({"error": message}),
        }
    }

    /// One paced GET with no body (T0 omits the body on null GET).
    async fn get(&self, path: &str) -> Result<RestOutcome, String> {
        request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "GET",
            path,
            &Value::Null,
        )
        .await
        .map_err(|error| error.to_string())
    }

    /// Operator scope shared by reads and mutations: an explicit guild
    /// allowlist on `guild_id`, an explicit channel allowlist on
    /// `channel_id`, and — when a guild scope is configured — the
    /// channel's own guild via an authenticated metadata GET. Denials
    /// return before any mutating request is formed.
    async fn check_scope(&self, action: &str, args: &Value) -> Result<(), Value> {
        if let Some(guild_id) = arg_str(args, "guild_id")
            && !self.scope.guilds.is_empty()
            && !self.scope.guilds.contains(guild_id)
        {
            return Err(json!({"error": "Guild is not in the authorized scope."}));
        }
        if let Some(channel_id) = arg_str(args, "channel_id") {
            if !self.scope.channels.is_empty() && !self.scope.channels.contains(channel_id) {
                return Err(json!({"error": "Channel is not in the authorized scope."}));
            }
            if !self.scope.guilds.is_empty() {
                match self.channel_guild(action, channel_id).await {
                    Ok(guild) => {
                        if guild
                            .as_deref()
                            .is_none_or(|guild| !self.scope.guilds.contains(guild))
                        {
                            return Err(json!({"error": "Channel is not in an authorized guild."}));
                        }
                    }
                    Err(payload) => return Err(payload),
                }
            }
        }
        Ok(())
    }

    /// Authenticated channel metadata for a channel-targeted action in
    /// guild scope: GET the channel and return its guild id. Provider
    /// and transport failures become the action's error payload, never
    /// raw provider output.
    async fn channel_guild(&self, action: &str, channel_id: &str) -> Result<Option<String>, Value> {
        let outcome = self
            .get(&format!("channels/{channel_id}"))
            .await
            .map_err(|error| json!({"error": error}))?;
        if !(200..300).contains(&outcome.status) {
            return Err(map_status(action, outcome.status));
        }
        let body: Value = serde_json::from_slice(&outcome.body)
            .map_err(|_| json!({"error": "Discord API returned an invalid result."}))?;
        Ok(body
            .get("guild_id")
            .and_then(Value::as_str)
            .map(str::to_string))
    }

    /// T2 mutation dispatch: every validation (membership, allowlist,
    /// required, id shape) already ran in [`Self::execute`]. Role-targeted
    /// mutations enforce the operator role scope first, thread creation
    /// validates its non-id fields next, then the shared operator scope —
    /// all before the single mutating request. 204 counts as success for
    /// the bodyless actions; their response bodies (if any) are ignored.
    /// Provider JSON never routes through [`results::project`]: the fixed
    /// success envelopes below are shaped here from the status code (and,
    /// for thread creation, the new thread's id and name).
    async fn execute_mutation(&self, meta: &Action, args: &Value) -> Value {
        let action = meta.name;
        if matches!(action, "add_role" | "remove_role")
            && let Some(role_id) = arg_str(args, "role_id")
            && !self.scope.roles.is_empty()
            && !self.scope.roles.contains(role_id)
        {
            return json!({"error": "Role is not in the authorized scope."});
        }
        if action == "create_thread" {
            let (body, anchored) = match thread_request(args) {
                Ok(request) => request,
                Err(payload) => return payload,
            };
            if let Err(payload) = self.check_scope(action, args).await {
                return payload;
            }
            let channel_id = arg_str(args, "channel_id").unwrap_or("");
            let path = match anchored {
                Some(message_id) => {
                    format!("channels/{channel_id}/messages/{message_id}/threads")
                }
                None => format!("channels/{channel_id}/threads"),
            };
            let outcome = match self.mutate("POST", &path, &body).await {
                Ok(outcome) => outcome,
                Err(error) => return json!({"error": error}),
            };
            if !(200..300).contains(&outcome.status) {
                return map_status(action, outcome.status);
            }
            let thread: Value = match serde_json::from_slice(&outcome.body) {
                Ok(thread) => thread,
                Err(_) => {
                    return json!({"error": "Discord API returned an invalid result."});
                }
            };
            let thread = thread.as_object();
            let thread_id = thread
                .and_then(|thread| thread.get("id"))
                .and_then(Value::as_str);
            let Some(thread_id) = thread_id else {
                return json!({"error": "Discord API returned an invalid result."});
            };
            let name = thread
                .and_then(|thread| thread.get("name"))
                .and_then(Value::as_str)
                .map_or(Value::Null, |name| Value::String(name.to_string()));
            return json!({"success": true, "thread_id": thread_id, "name": name});
        }
        let channel_id = arg_str(args, "channel_id").unwrap_or("");
        let message_id = arg_str(args, "message_id").unwrap_or("");
        let guild_id = arg_str(args, "guild_id").unwrap_or("");
        let user_id = arg_str(args, "user_id").unwrap_or("");
        let role_id = arg_str(args, "role_id").unwrap_or("");
        // Method, path and Python's exact success punctuation per action.
        let (method, path, message) = match action {
            "pin_message" => (
                "PUT",
                format!("channels/{channel_id}/pins/{message_id}"),
                format!("Message {message_id} pinned."),
            ),
            "unpin_message" => (
                "DELETE",
                format!("channels/{channel_id}/pins/{message_id}"),
                format!("Message {message_id} unpinned."),
            ),
            "delete_message" => (
                "DELETE",
                format!("channels/{channel_id}/messages/{message_id}"),
                format!("Message {message_id} deleted."),
            ),
            "add_role" => (
                "PUT",
                format!("guilds/{guild_id}/members/{user_id}/roles/{role_id}"),
                format!("Role {role_id} added to user {user_id}."),
            ),
            "remove_role" => (
                "DELETE",
                format!("guilds/{guild_id}/members/{user_id}/roles/{role_id}"),
                format!("Role {role_id} removed from user {user_id}."),
            ),
            _ => return unknown_action(action, &self.visible_actions(tool_of(meta))),
        };
        if let Err(payload) = self.check_scope(action, args).await {
            return payload;
        }
        let outcome = match self.mutate(method, &path, &Value::Null).await {
            Ok(outcome) => outcome,
            Err(error) => return json!({"error": error}),
        };
        if !(200..300).contains(&outcome.status) {
            return map_status(action, outcome.status);
        }
        json!({"success": true, "message": message})
    }

    /// One paced mutating request. `request_paced` retries 429s only:
    /// any other status returns for the caller to map, and transport
    /// failures (including ambiguous write timeouts) propagate at once
    /// and are never auto-retried.
    async fn mutate(&self, method: &str, path: &str, body: &Value) -> Result<RestOutcome, String> {
        request_paced(self.transport.as_ref(), &self.pacer, method, path, body)
            .await
            .map_err(|error| error.to_string())
    }
}

/// Which tool owns a resolved action row, for the unreachable-action
/// fallback in mutation dispatch.
fn tool_of(meta: &Action) -> DiscordTool {
    if meta.core {
        DiscordTool::Core
    } else {
        DiscordTool::Admin
    }
}

/// Thread-creation request body plus the anchor message id when present.
/// Reuses `create_thread_payload` (name 1..=100 chars, archive duration
/// restricted to Discord's accepted values); the caller inserts
/// `"type": 11` for the unanchored path and omits it on the anchored
/// path, exactly like Python's `_create_thread`.
fn thread_request(args: &Value) -> Result<(Value, Option<String>), Value> {
    let name = arg_str(args, "name").unwrap_or("");
    let Some(archive) = thread_archive(args) else {
        return Err(json!({
            "error": "Invalid parameter 'auto_archive_duration': expected one of 60, 1440, 4320, 10080.",
        }));
    };
    let mut body = match create_thread_payload(name, archive) {
        Ok(body) => body,
        Err(error) => return Err(json!({"error": error.to_string()})),
    };
    let anchor = arg_str(args, "message_id").map(str::to_string);
    if anchor.is_none() {
        body["type"] = Value::from(11);
    }
    Ok((body, anchor))
}

/// Thread archive duration: absent or null defaults to 1440 like
/// Python's handler defaults; only Discord's four accepted values pass.
fn thread_archive(args: &Value) -> Option<u64> {
    let minutes = match args.get("auto_archive_duration") {
        None | Some(Value::Null) => 1440,
        Some(Value::Number(n)) => n.as_u64()?,
        Some(Value::String(text)) => text.parse::<u64>().ok()?,
        Some(_) => return None,
    };
    VALID_THREAD_AUTO_ARCHIVE_MINUTES
        .contains(&minutes)
        .then_some(minutes)
}

/// Safe dry-run description of a Discord mutation call: only the action
/// and its validated target IDs, never a request. Returns `None` for
/// reads, unknown actions, tool names other than the two Discord tools,
/// wrong-tool mutations, and any call whose required parameters or id
/// shapes fail validation — dispatch re-validates and rejects those
/// before touching the transport, so nothing previewable can write.
pub fn discord_mutation_preview(call: &ToolCall) -> Option<String> {
    let tool = match call.name.as_str() {
        "discord" => DiscordTool::Core,
        "discord_admin" => DiscordTool::Admin,
        _ => return None,
    };
    let args = &call.arguments;
    let action = args.get("action").and_then(Value::as_str)?;
    let meta = MUT_ACTIONS
        .iter()
        .find(|item| item.name == action && tool.owns(item))?;
    for field in meta.required {
        arg_str(args, field)?;
    }
    for field in ID_FIELDS {
        if let Some(value) = arg_str(args, field)
            && hermes_discord::parse_snowflake(value, field).is_err()
        {
            return None;
        }
    }
    if action == "create_thread" {
        let name = arg_str(args, "name").unwrap_or("");
        if name.trim().is_empty() || name.chars().count() > 100 {
            return None;
        }
        thread_archive(args)?;
    }
    let channel_id = arg_str(args, "channel_id").unwrap_or("");
    let message_id = arg_str(args, "message_id").unwrap_or("");
    let guild_id = arg_str(args, "guild_id").unwrap_or("");
    let user_id = arg_str(args, "user_id").unwrap_or("");
    let role_id = arg_str(args, "role_id").unwrap_or("");
    let targets = match action {
        "pin_message" | "unpin_message" | "delete_message" => {
            format!("channel_id={channel_id} message_id={message_id}")
        }
        "create_thread" => match arg_str(args, "message_id") {
            Some(anchor) => format!("channel_id={channel_id} message_id={anchor}"),
            None => format!("channel_id={channel_id}"),
        },
        "add_role" | "remove_role" => {
            format!("guild_id={guild_id} user_id={user_id} role_id={role_id}")
        }
        _ => return None,
    };
    Some(format!("{action} {targets}"))
}

/// Present string argument: absent, null and empty string all count as
/// missing (Python's falsy-param required check).
fn arg_str<'a>(args: &'a Value, field: &str) -> Option<&'a str> {
    match args.get(field) {
        Some(Value::String(value)) if !value.is_empty() => Some(value.as_str()),
        _ => None,
    }
}

/// Non-2xx provider outcome mapped without the raw body: the fixed 403
/// guidance for the action, otherwise the bare status.
fn map_status(action: &str, status: u16) -> Value {
    if status == 403 {
        let mut text = format!("Discord API 403 (forbidden) on '{action}'.");
        if let Some(hint) = forbidden_hint(action) {
            text.push(' ');
            text.push_str(hint);
        }
        json!({"error": text})
    } else {
        json!({"error": format!("Discord API error {status}.")})
    }
}

/// Keep array items whose `id` is in `allow`; an empty allowlist keeps
/// everything (the operator scoped the guild, not the listing).
fn filter_ids(value: Value, allow: &HashSet<String>) -> Value {
    if allow.is_empty() {
        return value;
    }
    match value {
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .filter(|item| {
                    item.get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| allow.contains(id))
                })
                .collect(),
        ),
        other => other,
    }
}

/// `{"error":"Unknown action: X","available_actions":[...]}` for a wrong
/// tool or an unknown action name.
fn unknown_action(action: &str, visible: &[&Action]) -> Value {
    json!({
        "error": format!("Unknown action: {action}"),
        "available_actions": visible.iter().map(|item| item.name).collect::<Vec<_>>(),
    })
}

/// Explicit-allowlist denial naming the ordered enabled action names.
fn disabled_action(action: &str, allow: &HashSet<String>) -> Value {
    let enabled: Vec<&str> = READ_ACTIONS
        .iter()
        .chain(MUT_ACTIONS.iter())
        .map(|item| item.name)
        .filter(|name| allow.contains(*name))
        .collect();
    json!({
        "error": format!(
            "Action '{action}' is disabled by config (discord.server_actions). Allowed: {}",
            if enabled.is_empty() { "<none>".to_string() } else { enabled.join(", ") }
        ),
    })
}

impl HermesToolRegistry {
    /// Register the visible `discord` spec, plus `discord_admin` when
    /// `enable_admin` holds, atomically after upgrading the shared tool
    /// map. Both tools register sequential (`parallel_safe=false`):
    /// mixed reads and writes share a single tool name, so concurrent
    /// dispatch is not safe. Tools with no visible action are omitted,
    /// never registered empty.
    pub fn register_discord(
        &self,
        tools: Arc<DiscordTools>,
        enable_admin: bool,
    ) -> ContractsResult<()> {
        let shared = self.shared_tools_weak().upgrade().ok_or_else(|| {
            hermes_contracts::ContractsError::Backend(
                "tool registry dropped during discord registration".to_string(),
            )
        })?;
        let mut items = Vec::new();
        if let Some(spec) = tools.spec(DiscordTool::Core) {
            let handler_tools = tools.clone();
            items.push((
                spec,
                handler_fn(move |args: Value| {
                    let handler_tools = handler_tools.clone();
                    async move { Ok(handler_tools.execute(DiscordTool::Core, &args).await) }
                }),
                RegistrationOptions {
                    parallel_safe: false,
                },
            ));
        }
        if enable_admin && let Some(spec) = tools.spec(DiscordTool::Admin) {
            let handler_tools = tools.clone();
            items.push((
                spec,
                handler_fn(move |args: Value| {
                    let handler_tools = handler_tools.clone();
                    async move { Ok(handler_tools.execute(DiscordTool::Admin, &args).await) }
                }),
                RegistrationOptions {
                    parallel_safe: false,
                },
            ));
        }
        register_many_atomic(&shared, items)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Mutex as StdMutex;

    /// Loopback HTTP/1.1 fixture on a real socket, mirroring
    /// hermes-discord's transport tests: one canned raw response per
    /// connection (`Connection: close`), every raw request recorded. Tests
    /// never touch the real Discord API: a stray request either fails to
    /// connect (no scripted response left) or shows up in `hits()`.
    struct Fixture {
        base: String,
        requests: Arc<StdMutex<Vec<String>>>,
    }

    impl Fixture {
        fn serve(responses: Vec<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let base = format!("http://{}", listener.local_addr().expect("addr"));
            let requests = Arc::new(StdMutex::new(Vec::new()));
            let seen = Arc::clone(&requests);
            std::thread::spawn(move || {
                for response in responses {
                    let (mut stream, _) = listener.accept().expect("accept");
                    seen.lock()
                        .expect("lock")
                        .push(read_http_request(&mut stream));
                    let _ = stream.write_all(&response);
                }
            });
            Self { base, requests }
        }

        fn hits(&self) -> usize {
            self.requests.lock().expect("lock").len()
        }

        fn request(&self, index: usize) -> String {
            self.requests.lock().expect("lock")[index].clone()
        }

        fn tools(&self, scope: DiscordScope) -> DiscordTools {
            DiscordTools::new(
                Arc::new(ReqwestTransport::with_base("fake-bot-token", &self.base)),
                scope,
            )
        }
    }

    /// Read one GET request head (reads carry no body).
    fn read_http_request(stream: &mut TcpStream) -> String {
        let mut raw = Vec::new();
        let mut buffer = [0u8; 4096];
        loop {
            let text = String::from_utf8_lossy(&raw).into_owned();
            if text.contains("\r\n\r\n") {
                return text;
            }
            let count = stream.read(&mut buffer).expect("read request");
            assert!(count > 0, "client closed before completing its request");
            raw.extend_from_slice(&buffer[..count]);
        }
    }

    fn respond(status: &str, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    fn scope_with(members_intent: bool, actions: Option<HashSet<String>>) -> DiscordScope {
        DiscordScope {
            guilds: ["1".to_string()].into_iter().collect(),
            channels: ["2".to_string()].into_iter().collect(),
            roles: HashSet::new(),
            actions,
            members_intent,
        }
    }

    fn action_enum(spec: &ToolSpec) -> Vec<String> {
        spec.parameters["properties"]["action"]["enum"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect()
    }

    #[tokio::test]
    async fn discord_tools_schema_and_dispatch_share_policy() {
        // No member intent: schema omits member-gated actions on both tools.
        let fixture = Fixture::serve(vec![]);
        let tools = fixture.tools(scope_with(false, None));
        let core = tools.spec(DiscordTool::Core).expect("core spec");
        let core_actions = action_enum(&core);
        assert!(core_actions.contains(&"fetch_messages".to_string()));
        assert!(!core_actions.contains(&"search_members".to_string()));
        let admin = tools.spec(DiscordTool::Admin).expect("admin spec");
        assert!(!action_enum(&admin).contains(&"member_info".to_string()));

        // An empty action list omits both specs.
        let denied = fixture.tools(scope_with(true, Some(HashSet::new())));
        assert!(denied.spec(DiscordTool::Core).is_none());
        assert!(denied.spec(DiscordTool::Admin).is_none());

        // Core calling an admin action is unknown; the fake sees no request.
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "list_roles", "guild_id": "1"}),
            )
            .await;
        assert_eq!(out["error"], json!("Unknown action: list_roles"));
        assert_eq!(
            out["available_actions"],
            json!(["fetch_messages", "create_thread"])
        );

        // Dispatch shares the schema's intent policy: member_info is
        // unknown to the admin tool without the intent, before any request.
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "member_info", "guild_id": "1", "user_id": "3"}),
            )
            .await;
        assert_eq!(out["error"], json!("Unknown action: member_info"));

        // Explicit allowlist denial names the ordered enabled names.
        let scoped = fixture.tools(scope_with(
            true,
            Some(
                ["list_roles".to_string(), "list_guilds".to_string()]
                    .into_iter()
                    .collect(),
            ),
        ));
        let out = scoped
            .execute(
                DiscordTool::Admin,
                &json!({"action": "server_info", "guild_id": "1"}),
            )
            .await;
        assert_eq!(
            out["error"],
            json!(
                "Action 'server_info' is disabled by config (discord.server_actions). Allowed: list_guilds, list_roles"
            )
        );
        let out = denied
            .execute(
                DiscordTool::Admin,
                &json!({"action": "server_info", "guild_id": "1"}),
            )
            .await;
        assert_eq!(
            out["error"],
            json!(
                "Action 'server_info' is disabled by config (discord.server_actions). Allowed: <none>"
            )
        );
        assert_eq!(fixture.hits(), 0, "denied calls reached the fixture");
    }

    #[tokio::test]
    async fn discord_invalid_id_never_reaches_rest() {
        let fixture = Fixture::serve(vec![]);
        let tools = fixture.tools(scope_with(true, None));
        // Slash in an id must not reach the REST path.
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "fetch_messages", "channel_id": "12/34"}),
            )
            .await;
        let error = out["error"].as_str().expect("error string");
        assert!(error.contains("channel_id"), "unexpected error: {error}");
        assert!(!error.contains("12/34"), "id value echoed: {error}");
        // Unicode decimal digits are not valid snowflakes either.
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "server_info", "guild_id": "１２３"}),
            )
            .await;
        let error = out["error"].as_str().expect("error string");
        assert!(error.contains("guild_id"), "unexpected error: {error}");
        assert!(!error.contains("１２３"), "id value echoed: {error}");
        assert_eq!(fixture.hits(), 0, "invalid ids reached the fixture");
    }

    fn id_scope() -> DiscordScope {
        DiscordScope {
            guilds: ["1".to_string()].into_iter().collect(),
            channels: ["2".to_string()].into_iter().collect(),
            roles: HashSet::new(),
            actions: None,
            members_intent: true,
        }
    }

    #[tokio::test]
    async fn discord_denied_call_makes_no_request() {
        let fixture = Fixture::serve(vec![]);
        let tools = fixture.tools(scope_with(true, None));
        let out = tools
            .execute(DiscordTool::Core, &json!({"action": "nope"}))
            .await;
        assert!(out["error"].as_str().unwrap().contains("Unknown action"));
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "server_info", "guild_id": "9"}),
            )
            .await;
        assert_eq!(out["error"], json!("Guild is not in the authorized scope."));
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "server_info", "guild_id": "7x"}),
            )
            .await;
        assert!(out["error"].as_str().unwrap().contains("guild_id"));
        assert_eq!(fixture.hits(), 0, "denied calls reached the fixture");
    }

    #[tokio::test]
    async fn discord_guild_scope_filters_listings() {
        let fixture = Fixture::serve(vec![
            respond("200 OK", r#"[{"id":"1","name":"a"},{"id":"9","name":"b"}]"#),
            respond(
                "200 OK",
                r#"[{"id":"2","name":"c","type":0,"position":1},{"id":"7","name":"d","type":0,"position":2}]"#,
            ),
            respond(
                "200 OK",
                r#"{"id":"1","name":"a","approximate_member_count":3}"#,
            ),
        ]);
        let tools = fixture.tools(id_scope());
        let out = tools
            .execute(DiscordTool::Admin, &json!({"action": "list_guilds"}))
            .await;
        assert_eq!(
            out,
            json!({"guilds": [{"id": "1", "name": "a", "icon": null, "owner": false, "permissions": null}], "count": 1})
        );
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "list_channels", "guild_id": "1"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"channel_groups": [{"category": null, "channels": [
                {"id": "2", "name": "c", "type": "text", "position": 1, "topic": null, "nsfw": false}
            ]}], "total_channels": 1})
        );
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "server_info", "guild_id": "1"}),
            )
            .await;
        assert_eq!(out["id"], json!("1"));
        assert_eq!(out["member_count"], json!(3));
        assert_eq!(out["online_count"], json!(null));
        assert_eq!(out["features"], json!([]));
        assert!(
            fixture
                .request(2)
                .contains("GET /guilds/1?with_counts=true"),
            "unexpected request: {}",
            fixture.request(2)
        );
        assert_eq!(fixture.hits(), 3);
    }

    #[tokio::test]
    async fn discord_channel_metadata_verified_before_data() {
        let fixture = Fixture::serve(vec![
            respond("200 OK", r#"{"id":"2","guild_id":"1"}"#),
            respond("200 OK", r#"[{"id":"5","content":"hi"}]"#),
            respond("200 OK", r#"{"id":"7","guild_id":"9"}"#),
        ]);
        let mut scope = id_scope();
        scope.channels.insert("7".to_string());
        let tools = fixture.tools(scope);
        // In-scope channel: metadata GET, then the data GET.
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "fetch_messages", "channel_id": "2"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"messages": [{"id": "5", "content": "hi",
                "author": {"id": null, "username": null, "display_name": null, "bot": false},
                "timestamp": null, "edited_timestamp": null,
                "attachments": [], "reactions": [], "pinned": false}], "count": 1})
        );
        assert!(
            fixture.request(0).starts_with("GET /channels/2 "),
            "unexpected request: {}",
            fixture.request(0)
        );
        assert!(
            fixture.request(1).starts_with("GET /channels/2/messages"),
            "unexpected request: {}",
            fixture.request(1)
        );
        // Channel in another guild: denied after the metadata GET alone.
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "fetch_messages", "channel_id": "7"}),
            )
            .await;
        assert_eq!(
            out["error"],
            json!("Channel is not in an authorized guild.")
        );
        assert_eq!(fixture.hits(), 3);
    }

    #[tokio::test]
    async fn discord_403_maps_to_guidance_without_body() {
        let fixture = Fixture::serve(vec![respond(
            "403 Forbidden",
            r#"{"message":"SECRET-RAW-BODY","code":50013}"#,
        )]);
        let scope = DiscordScope {
            guilds: HashSet::new(),
            channels: ["2".to_string()].into_iter().collect(),
            roles: HashSet::new(),
            actions: None,
            members_intent: false,
        };
        let tools = fixture.tools(scope);
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "list_pins", "channel_id": "2"}),
            )
            .await;
        let error = out["error"].as_str().expect("error string");
        assert!(
            error.contains("missing VIEW_CHANNEL"),
            "unexpected: {error}"
        );
        assert!(
            !error.contains("SECRET-RAW-BODY"),
            "raw body echoed: {error}"
        );
        assert_eq!(fixture.hits(), 1);
    }

    /// Read one full HTTP request: head plus its Content-Length body
    /// (mutations carry bodies; the GET-only helper above stops at the
    /// head, which is all reads ever send).
    fn read_http_request_full(stream: &mut TcpStream) -> String {
        let mut raw = Vec::new();
        let mut buffer = [0u8; 4096];
        let head_end = loop {
            let text = String::from_utf8_lossy(&raw).into_owned();
            if let Some(pos) = text.find("\r\n\r\n") {
                break pos + 4;
            }
            let count = stream.read(&mut buffer).expect("read request");
            assert!(count > 0, "client closed before completing its request");
            raw.extend_from_slice(&buffer[..count]);
        };
        let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
        let content_length: usize = head
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
            .map(|(_, value)| value.trim().parse().expect("content-length"))
            .unwrap_or(0);
        let mut body = raw[head_end..].to_vec();
        while body.len() < content_length {
            let count = stream.read(&mut buffer).expect("read request body");
            assert!(count > 0, "client closed before completing its body");
            body.extend_from_slice(&buffer[..count]);
        }
        format!("{head}{}", String::from_utf8_lossy(&body))
    }

    /// Loopback fixture variant that records full requests including
    /// bodies, for asserting mutation paths, methods and JSON payloads.
    fn serve_full(responses: Vec<Vec<u8>>) -> Fixture {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        let requests = Arc::new(StdMutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        std::thread::spawn(move || {
            for response in responses {
                let (mut stream, _) = listener.accept().expect("accept");
                seen.lock()
                    .expect("lock")
                    .push(read_http_request_full(&mut stream));
                let _ = stream.write_all(&response);
            }
        });
        Fixture { base, requests }
    }

    /// Body of a recorded raw request: JSON after the head, or null when
    /// the request carried none (bodyless mutations send none).
    fn request_body(raw: &str) -> Value {
        let tail = raw.split("\r\n\r\n").nth(1).unwrap_or("");
        if tail.is_empty() {
            Value::Null
        } else {
            serde_json::from_str(tail).expect("request body is JSON")
        }
    }

    fn mutation_scope() -> DiscordScope {
        DiscordScope {
            guilds: HashSet::new(),
            channels: ["2".to_string()].into_iter().collect(),
            roles: ["9".to_string()].into_iter().collect(),
            actions: None,
            members_intent: true,
        }
    }

    #[tokio::test]
    async fn discord_mutation_paths_and_no_content() {
        let fixture = serve_full(vec![
            respond("204 No Content", ""),
            respond("200 OK", r#"{"pinned":true}"#),
            respond("204 No Content", ""),
            respond("200 OK", r#"{"id":"10","name":"hello"}"#),
            respond("200 OK", r#"{"id":"11","name":"anchored"}"#),
            respond("204 No Content", ""),
            respond("204 No Content", ""),
        ]);
        let tools = fixture.tools(mutation_scope());

        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "pin_message", "channel_id": "2", "message_id": "5"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "message": "Message 5 pinned."})
        );
        let raw = fixture.request(0);
        assert!(
            raw.starts_with("PUT /channels/2/pins/5 "),
            "unexpected: {raw}"
        );
        assert_eq!(request_body(&raw), Value::Null);

        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "unpin_message", "channel_id": "2", "message_id": "5"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "message": "Message 5 unpinned."})
        );
        let raw = fixture.request(1);
        assert!(
            raw.starts_with("DELETE /channels/2/pins/5 "),
            "unexpected: {raw}"
        );
        assert_eq!(request_body(&raw), Value::Null);

        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "delete_message", "channel_id": "2", "message_id": "5"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "message": "Message 5 deleted."})
        );
        let raw = fixture.request(2);
        assert!(
            raw.starts_with("DELETE /channels/2/messages/5 "),
            "unexpected: {raw}"
        );
        assert_eq!(request_body(&raw), Value::Null);

        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "create_thread", "channel_id": "2", "name": "hello"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "thread_id": "10", "name": "hello"})
        );
        let raw = fixture.request(3);
        assert!(
            raw.starts_with("POST /channels/2/threads "),
            "unexpected: {raw}"
        );
        assert_eq!(
            request_body(&raw),
            json!({"name": "hello", "auto_archive_duration": 1440, "type": 11})
        );

        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "create_thread", "channel_id": "2", "name": "t2",
                        "message_id": "5", "auto_archive_duration": 4320}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "thread_id": "11", "name": "anchored"})
        );
        let raw = fixture.request(4);
        assert!(
            raw.starts_with("POST /channels/2/messages/5/threads "),
            "unexpected: {raw}"
        );
        let body = request_body(&raw);
        assert_eq!(body, json!({"name": "t2", "auto_archive_duration": 4320}));
        assert!(body.get("type").is_none(), "anchored create must omit type");

        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "add_role", "guild_id": "1", "user_id": "3", "role_id": "9"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "message": "Role 9 added to user 3."})
        );
        let raw = fixture.request(5);
        assert!(
            raw.starts_with("PUT /guilds/1/members/3/roles/9 "),
            "unexpected: {raw}"
        );
        assert_eq!(request_body(&raw), Value::Null);

        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "remove_role", "guild_id": "1", "user_id": "3", "role_id": "9"}),
            )
            .await;
        assert_eq!(
            out,
            json!({"success": true, "message": "Role 9 removed from user 3."})
        );
        let raw = fixture.request(6);
        assert!(
            raw.starts_with("DELETE /guilds/1/members/3/roles/9 "),
            "unexpected: {raw}"
        );
        assert_eq!(request_body(&raw), Value::Null);
        assert_eq!(fixture.hits(), 7);

        // A role outside the operator role scope is rejected with no request.
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "add_role", "guild_id": "1", "user_id": "3", "role_id": "8"}),
            )
            .await;
        assert_eq!(out["error"], json!("Role is not in the authorized scope."));
        assert_eq!(fixture.hits(), 7, "disallowed role reached the fixture");
    }

    #[tokio::test]
    async fn discord_mutation_guild_scope_denies_before_write() {
        let fixture = serve_full(vec![respond("200 OK", r#"{"id":"7","guild_id":"9"}"#)]);
        let scope = DiscordScope {
            guilds: ["1".to_string()].into_iter().collect(),
            channels: ["7".to_string()].into_iter().collect(),
            roles: HashSet::new(),
            actions: None,
            members_intent: true,
        };
        let tools = fixture.tools(scope);
        let out = tools
            .execute(
                DiscordTool::Admin,
                &json!({"action": "pin_message", "channel_id": "7", "message_id": "5"}),
            )
            .await;
        assert_eq!(
            out["error"],
            json!("Channel is not in an authorized guild.")
        );
        assert_eq!(fixture.hits(), 1, "only the metadata GET may run");
    }

    #[tokio::test]
    async fn discord_thread_requires_valid_archive_and_anchor() {
        let fixture = serve_full(vec![]);
        let tools = fixture.tools(mutation_scope());
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "create_thread", "channel_id": "2", "name": "t",
                        "auto_archive_duration": 61}),
            )
            .await;
        let error = out["error"].as_str().expect("error string");
        assert!(
            error.contains("auto_archive_duration"),
            "unexpected: {error}"
        );
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "create_thread", "channel_id": "2", "name": "t",
                        "message_id": "abc"}),
            )
            .await;
        let error = out["error"].as_str().expect("error string");
        assert!(error.contains("message_id"), "unexpected: {error}");
        assert!(!error.contains("abc"), "id value echoed: {error}");
        let out = tools
            .execute(
                DiscordTool::Core,
                &json!({"action": "create_thread", "channel_id": "2",
                        "name": &"n".repeat(101)}),
            )
            .await;
        assert!(out["error"].as_str().is_some(), "oversized name accepted");
        assert_eq!(
            fixture.hits(),
            0,
            "invalid thread input reached the fixture"
        );
    }

    #[test]
    fn discord_mutation_preview_returns_validated_targets() {
        use hermes_contracts::ToolCall;
        let preview = discord_mutation_preview(&ToolCall {
            name: "discord".to_string(),
            arguments: json!({"action": "create_thread", "channel_id": "2", "name": "t"}),
        })
        .expect("core mutation previews");
        assert!(preview.contains("create_thread"), "unexpected: {preview}");
        assert!(preview.contains('2'), "unexpected: {preview}");
        let preview = discord_mutation_preview(&ToolCall {
            name: "discord_admin".to_string(),
            arguments: json!({"action": "add_role", "guild_id": "1",
                               "user_id": "3", "role_id": "9"}),
        })
        .expect("admin mutation previews");
        for id in ["1", "3", "9"] {
            assert!(preview.contains(id), "unexpected: {preview}");
        }
        // Reads, unknown actions, wrong tools and invalid ids preview to None.
        for (name, arguments) in [
            (
                "discord",
                json!({"action": "fetch_messages", "channel_id": "2"}),
            ),
            ("discord", json!({"action": "nope"})),
            (
                "discord_admin",
                json!({"action": "create_thread", "channel_id": "2"}),
            ),
            ("other", json!({"action": "pin_message", "channel_id": "2"})),
            (
                "discord",
                json!({"action": "pin_message", "channel_id": "2/../3"}),
            ),
            (
                "discord",
                json!({"action": "create_thread", "channel_id": "2"}),
            ),
        ] {
            assert!(
                discord_mutation_preview(&ToolCall {
                    name: name.to_string(),
                    arguments
                })
                .is_none(),
                "previewed non-mutation {name}"
            );
        }
    }

    #[tokio::test]
    async fn discord_capability_probe_reads_intent_flags() {
        // Bits 14/15 (members) and 18/19 (content) all set.
        let fixture = Fixture::serve(vec![respond("200 OK", r#"{"id":"1","flags":835584}"#)]);
        let probed = fixture
            .tools(scope_with(false, None))
            .probe_capabilities()
            .await;
        assert_eq!(
            probed,
            DiscordCapabilities {
                members_intent: true,
                message_content: true,
            }
        );
        // Members intent only: message content stays absent.
        let fixture = Fixture::serve(vec![respond("200 OK", r#"{"id":"1","flags":49152}"#)]);
        let probed = fixture
            .tools(scope_with(false, None))
            .probe_capabilities()
            .await;
        assert_eq!(
            probed,
            DiscordCapabilities {
                members_intent: true,
                message_content: false,
            }
        );
        // No flags: both intents absent.
        let fixture = Fixture::serve(vec![respond("200 OK", r#"{"id":"1"}"#)]);
        let probed = fixture
            .tools(scope_with(false, None))
            .probe_capabilities()
            .await;
        assert_eq!(
            probed,
            DiscordCapabilities {
                members_intent: false,
                message_content: false,
            }
        );
    }

    #[tokio::test]
    async fn discord_capability_probe_is_fail_closed() {
        // Closed port: the probe answers no-intent at once instead of
        // erroring, so boot and messaging never depend on it.
        let port = TcpListener::bind("127.0.0.1:0")
            .expect("bind")
            .local_addr()
            .expect("addr")
            .port();
        let tools = DiscordTools::new(
            Arc::new(ReqwestTransport::with_base(
                "fake-bot-token",
                format!("http://127.0.0.1:{port}"),
            )),
            scope_with(true, None),
        );
        assert_eq!(
            tools.probe_capabilities().await,
            DiscordCapabilities {
                members_intent: false,
                message_content: false,
            }
        );
    }

    #[test]
    fn discord_content_note_marks_limited_reads() {
        // Unprobed dispatch keeps the historical schemas: no note.
        let plain = Fixture::serve(vec![]).tools(scope_with(true, None));
        assert!(
            !plain
                .spec(DiscordTool::Core)
                .expect("core spec")
                .description
                .contains("MESSAGE_CONTENT"),
            "unprobed specs carry no content note"
        );
        // Without the content intent the reads keep their metadata
        // shape note in the description (upstream `_CONTENT_NOTE`).
        let mut limited = Fixture::serve(vec![]).tools(scope_with(true, None));
        limited.apply_capabilities(&DiscordCapabilities {
            members_intent: true,
            message_content: false,
        });
        assert_eq!(
            limited.capabilities(),
            DiscordCapabilities {
                members_intent: true,
                message_content: false,
            }
        );
        let core = limited.spec(DiscordTool::Core).expect("core spec");
        assert!(
            core.description.contains(
                "NOTE: Bot does NOT have the MESSAGE_CONTENT privileged intent. fetch_messages"
            ),
            "unexpected description: {}",
            core.description
        );
        let admin = limited.spec(DiscordTool::Admin).expect("admin spec");
        assert!(
            admin.description.contains("list_pins"),
            "admin note names its limited reads: {}",
            admin.description
        );
    }
}
