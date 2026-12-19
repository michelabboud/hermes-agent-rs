//! `discord` and `discord_admin` read tools: Discord server introspection
//! over the REST transport, ported from Python `tools/discord_tool.py`.
//!
//! T1 covers the read actions only (mutations arrive in T2): each row of
//! the Interfaces action table becomes a manifest entry with its required
//! parameters and description, and the JSON schema exposes the `action`
//! enum filtered by tool membership, the `members_intent` capability and
//! the `discord.server_actions` allowlist. Empty visible sets omit the
//! spec entirely (`None`).
//!
//! Dispatch repeats every validation before forming a request path: tool
//! membership, the explicit allowlist, the members intent, required
//! parameters in manifest order, snowflake shape, and the operator guild
//! / channel scope. Denied calls never touch the transport. Successful
//! reads return the projected narrow shapes from [`results`] with the
//! scope filter applied first.
//!
//! Security: invalid id values are never echoed, provider error bodies
//! are never surfaced (403s map to the fixed Python guidance without the
//! raw body), and no credential or URL input exists — the transport owns
//! auth. Reads are parallel-safe like upstream's read-only web tools.

pub mod results;

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use hermes_contracts::{ContractsResult, ToolSpec};
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, handler_fn, register_many_atomic};
use hermes_discord::transport::encode_query;
use hermes_discord::{BucketPacer, ReqwestTransport, RestOutcome, RestTransport, request_paced};

/// Which model tool a call targets: `discord` (core participation reads)
/// or `discord_admin` (server management reads).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiscordTool {
    /// Core read tool: `fetch_messages`, `search_members`.
    Core,
    /// Admin read tool: guild/server/channel/role/member reads.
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

    /// Whether `action` belongs to this tool's read set.
    fn owns(self, action: &ReadAction) -> bool {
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

/// One row of the Interfaces read-action table.
struct ReadAction {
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
const READ_ACTIONS: &[ReadAction] = &[
    ReadAction {
        name: "list_guilds",
        required: &[],
        signature: "()",
        description: "list servers the bot is in",
        core: false,
        members_intent: false,
    },
    ReadAction {
        name: "server_info",
        required: &["guild_id"],
        signature: "(guild_id)",
        description: "server details + member counts",
        core: false,
        members_intent: false,
    },
    ReadAction {
        name: "list_channels",
        required: &["guild_id"],
        signature: "(guild_id)",
        description: "all channels grouped by category",
        core: false,
        members_intent: false,
    },
    ReadAction {
        name: "channel_info",
        required: &["channel_id"],
        signature: "(channel_id)",
        description: "single channel details",
        core: false,
        members_intent: false,
    },
    ReadAction {
        name: "list_roles",
        required: &["guild_id"],
        signature: "(guild_id)",
        description: "roles sorted by position",
        core: false,
        members_intent: false,
    },
    ReadAction {
        name: "member_info",
        required: &["guild_id", "user_id"],
        signature: "(guild_id, user_id)",
        description: "lookup a specific member",
        core: false,
        members_intent: true,
    },
    ReadAction {
        name: "search_members",
        required: &["guild_id", "query"],
        signature: "(guild_id, query)",
        description: "find members by name prefix",
        core: true,
        members_intent: true,
    },
    ReadAction {
        name: "fetch_messages",
        required: &["channel_id"],
        signature: "(channel_id)",
        description: "recent messages; optional before/after snowflakes",
        core: true,
        members_intent: false,
    },
    ReadAction {
        name: "list_pins",
        required: &["channel_id"],
        signature: "(channel_id)",
        description: "pinned messages in a channel",
        core: false,
        members_intent: false,
    },
];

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
        _ => None,
    }
}

/// Read dispatch state: transport, operator scope and the 429 bucket pacer.
pub struct DiscordTools {
    transport: Arc<dyn RestTransport>,
    scope: DiscordScope,
    pacer: Mutex<BucketPacer>,
}

impl DiscordTools {
    /// Build dispatch over an injected transport (tests script outcomes here).
    pub fn new(transport: Arc<dyn RestTransport>, scope: DiscordScope) -> Self {
        Self {
            transport,
            scope,
            pacer: Mutex::new(BucketPacer::new()),
        }
    }

    /// Build dispatch over the fixed Discord API base with `token`.
    pub fn from_token(token: String, scope: DiscordScope) -> Self {
        Self::new(Arc::new(ReqwestTransport::new(token)), scope)
    }

    /// Actions visible to `tool` after tool membership, members-intent
    /// and allowlist filtering, in manifest order.
    fn visible_actions(&self, tool: DiscordTool) -> Vec<&'static ReadAction> {
        READ_ACTIONS
            .iter()
            .filter(|action| tool.owns(action))
            .filter(|action| self.scope.members_intent || !action.members_intent)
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
        Some(ToolSpec {
            name: tool.name().to_string(),
            description: format!("{lead}\n\nAvailable actions:\n{manifest_block}\n\n{guidance}"),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": names},
                    "guild_id": {"type": "string", "description": "Discord server (guild) ID."},
                    "channel_id": {"type": "string", "description": "Discord channel ID."},
                    "user_id": {"type": "string", "description": "Discord user ID."},
                    "query": {"type": "string", "description": "Member name prefix to search for (search_members)."},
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

    /// Shared read dispatch for both tools: tool membership, the
    /// explicit allowlist, the members intent, required parameters in
    /// manifest order, id shape, then operator scope — all before any
    /// request is formed. Denied and invalid calls return before the
    /// transport is touched.
    pub async fn execute(&self, tool: DiscordTool, args: &Value) -> Value {
        let action = args.get("action").and_then(Value::as_str).unwrap_or("");
        let meta = match READ_ACTIONS
            .iter()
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
        if let Some(guild_id) = arg_str(args, "guild_id")
            && !self.scope.guilds.is_empty()
            && !self.scope.guilds.contains(guild_id)
        {
            return json!({"error": "Guild is not in the authorized scope."});
        }
        if let Some(channel_id) = arg_str(args, "channel_id") {
            if !self.scope.channels.is_empty() && !self.scope.channels.contains(channel_id) {
                return json!({"error": "Channel is not in the authorized scope."});
            }
            if !self.scope.guilds.is_empty() {
                match self.channel_guild(action, channel_id).await {
                    Ok(guild) => {
                        if guild
                            .as_deref()
                            .is_none_or(|guild| !self.scope.guilds.contains(guild))
                        {
                            return json!({"error": "Channel is not in an authorized guild."});
                        }
                    }
                    Err(payload) => return payload,
                }
            }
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
fn unknown_action(action: &str, visible: &[&ReadAction]) -> Value {
    json!({
        "error": format!("Unknown action: {action}"),
        "available_actions": visible.iter().map(|item| item.name).collect::<Vec<_>>(),
    })
}

/// Explicit-allowlist denial naming the ordered enabled action names.
fn disabled_action(action: &str, allow: &HashSet<String>) -> Value {
    let enabled: Vec<&str> = READ_ACTIONS
        .iter()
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
    /// Register the visible `discord` read spec, plus `discord_admin`
    /// when `enable_admin` holds, atomically after upgrading the shared
    /// tool map. Reads are parallel-safe. Tools with no visible action
    /// are omitted, never registered empty.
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
                    parallel_safe: true,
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
                    parallel_safe: true,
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
        assert_eq!(out["available_actions"], json!(["fetch_messages"]));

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
}
