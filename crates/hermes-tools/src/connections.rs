//! `manage_connections` and `manage_catalog` argument contracts:
//! tool schemas copied from upstream plus the pure parsers that
//! normalize and validate model-supplied arguments before any
//! dispatch. This module decides what a well-formed call looks
//! like; execution lives in the submodules (`gateway` wire client,
//! `hosted` operations, `catalog_manager`).

pub mod catalog_manager;
pub mod files;
pub mod gateway;
pub mod hosted;

pub use gateway::ConnectorGateway;

use std::sync::Arc;

use hermes_contracts::{ContractsResult, ToolCall, ToolRegistry, ToolSpec};
use serde_json::{Map, Value, json};

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Canonical (Python) tool name for the connection lifecycle tool.
pub const MANAGE_CONNECTIONS_NAME: &str = "manage_connections";
/// Canonical (Python) tool name for the desktop catalog tool.
pub const MANAGE_CATALOG_NAME: &str = "manage_catalog";

/// Upstream account-alias pattern (`targets.ALIAS_PATTERN`): 1-32
/// lowercase letters, digits or '-', starting with a letter or digit.
pub const ALIAS_PATTERN: &str = "^[a-z0-9][a-z0-9-]{0,31}$";
const MAX_ALIAS_LEN: usize = 32;
const ALIAS_FORMAT: &str = "1-32 lowercase letters, digits or '-', starting with a letter or digit";

/// Local-MCP actions (`targets.MCP_ACTIONS`).
const MCP_ACTIONS: [&str; 2] = ["enable", "authorize"];
/// Every action (`targets.ALL_ACTIONS`), in upstream order.
const ALL_ACTIONS: [&str; 7] = [
    "display",
    "status",
    "connect",
    "reconnect",
    "rename",
    "enable",
    "authorize",
];

const TARGET_FIELDS: [&str; 4] = ["name", "mcp", "alias", "to"];
const CONNECTION_TOP_KEYS: [&str; 3] = ["action", "connectors", "force"];
const CATALOG_TOP_KEYS: [&str; 5] = ["action", "kind", "query", "items", "reason"];
const CATALOG_ITEM_KEYS: [&str; 2] = ["kind", "id"];
const CATALOG_ITEM_KINDS: [&str; 2] = ["plugin", "skill"];

/// Upstream refusal for the retired bundled-catalog install action
/// (`targets.INSTALL_RETIRED`).
const INSTALL_RETIRED: &str = "'install' is no longer an action: there is no bundled MCP catalog. \
    A server already in mcp_servers uses enable or authorize \
    (targets {\"name\": ..., \"mcp\": true}); a new one is added by the user \
    with `hermes mcp add <name> --url <url>` (or --command for a local server).";

/// One `manage_connections` action, in upstream spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionAction {
    /// Show the connector picker (desktop only upstream).
    Display,
    /// List connectors, accounts and connection state.
    Status,
    /// Start authorization for the named hosted connectors.
    Connect,
    /// Repair hosted connectors that are not connected.
    Reconnect,
    /// Rename one hosted account.
    Rename,
    /// Re-enable a disabled configured MCP server.
    Enable,
    /// Run OAuth for a configured MCP server.
    Authorize,
}

impl ConnectionAction {
    fn from_normalized(value: &str) -> Option<Self> {
        match value {
            "display" => Some(Self::Display),
            "status" => Some(Self::Status),
            "connect" => Some(Self::Connect),
            "reconnect" => Some(Self::Reconnect),
            "rename" => Some(Self::Rename),
            "enable" => Some(Self::Enable),
            "authorize" => Some(Self::Authorize),
            _ => None,
        }
    }
}

/// A hosted connector target: `alias` names one account of the
/// connector; `to` is the new alias of a rename.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostedTarget {
    /// Connector slug, trimmed and lowercased.
    pub name: String,
    /// Current account name (or vendor label when unnamed).
    pub alias: Option<String>,
    /// New account name; rename only.
    pub to: Option<String>,
}

/// A parsed `manage_connections` call, split by target kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectionRequest {
    /// The requested action.
    pub action: ConnectionAction,
    /// Hosted connector targets, deduped in input order.
    pub hosted: Vec<HostedTarget>,
    /// Configured MCP server names, deduped in input order.
    pub mcp: Vec<String>,
    /// `force`: reconnect only — restart the authorization even
    /// when the app is already connected (account switch).
    pub force: bool,
}

const MANAGE_CONNECTIONS_DESCRIPTION: &str = concat!(
    "Connect the user's app accounts and install MCP servers. Two kinds: a hosted connector account (Gmail, Notion, ...) ",
    "served through the tool gateway, and an MCP server already configured in mcp_servers. Many names exist on ",
    "both sides, so the user's own words decide: a target is MCP only when the user asks for ",
    "an MCP server or a local server, or when the name exists only in mcp_servers; ",
    "otherwise it is hosted. A target the other side owns is refused with the call ",
    "that does work. ",
    "Hosted: 'status' lists connectors, their accounts and whether each is connected. ",
    "'display' (desktop only; elsewhere returns status) shows every connector and waits for ",
    "Continue (300 s); put slugs to suggest in 'connectors'. Returns connected/newly_connected ",
    "(+timed_out); the user saw the list, so do not repeat it. 'connect' starts an ",
    "authorization for apps the user names; use it when a hosted connector tool call returns ",
    "CONNECTION_REQUIRED. 'reconnect' checks each one and repairs only what is not connected. ",
    "'rename' names or renames an account. Pass SEVERAL slugs in one call. In the desktop ",
    "app, the terminal UI and the interactive CLI the call shows the user a card and blocks ",
    "until every app is connected, skipped, or the deadline passes; the result lists each ",
    "target as connected / skipped / not_connected and never carries a link. Where no card ",
    "exists (a one-shot run, a scheduled job, a messaging platform) the result carries a ",
    "connect_url per app for the USER to open in a browser (never open it yourself); ask them ",
    "to say when they are done, then use 'status'. ",
    "MCP: 'enable' re-enables a disabled configured server, 'authorize' runs its OAuth. A new MCP ",
    "server is added by the user with `hermes mcp add`. They show the user an approval card and block until it ",
    "settles; where no card exists the target runs at once and the result says what happened, ",
    "with a link for the user to open when one is needed. A connected server's tools are ",
    "named in the result and are callable at once through tool_describe/tool_call. Never ",
    "hand-edit mcp_servers config — always use this tool. After a skip or a timeout, do not ",
    "re-ask on your own: continue without the app or ask in chat. A later request from the ",
    "USER for that same app is not a re-ask — run it. This tool can NOT disconnect, delete, ",
    "or revoke an account — that is deliberately user-only. When asked, say so and direct the ",
    "user to the Nous Portal (their org's Connectors page) or the desktop app.",
);

const MANAGE_CATALOG_DESCRIPTION: &str = concat!(
    "Find and install Hermes catalog plugins and hub skills for the user. 'search' lists matches ",
    "(id, kind, display, tier, platforms, installed) and changes nothing. 'install' shows the user ",
    "one approval card with a row per item and blocks until every row is installed, skipped or ",
    "failed, or the card is closed; the host installs each approved row into this chat's profile at ",
    "the catalog's reviewed version, and turns on a catalog plugin that is installed but not ",
    "enabled. Pass only catalog ids exactly as 'search' returns them; the ",
    "host decides the source, version, profile and settings, and the user can change them on the ",
    "card. Offer an install only for something the user asked for or agreed to.",
);

/// The hand-written schema for `manage_connections`, copied from
/// upstream `MANAGE_CONNECTIONS_SCHEMA` with its exact keys.
pub fn manage_connections_spec() -> ToolSpec {
    ToolSpec {
        name: MANAGE_CONNECTIONS_NAME.to_string(),
        description: MANAGE_CONNECTIONS_DESCRIPTION.to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ALL_ACTIONS,
                    "description": "connect, reconnect and rename take hosted connector slugs only; enable and authorize take mcp:true targets only.",
                    "default": "status",
                },
                "connectors": {
                    "type": "array",
                    "items": {
                        "anyOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "mcp": {
                                        "type": "boolean",
                                        "description": "true = an MCP server configured in mcp_servers; absent, false or a bare slug = a hosted connector account.",
                                    },
                                    "alias": {
                                        "type": "string",
                                        "description": "Hosted only: the account's name. connect: a new name adds another account of the app (pick a short lowercase name from the user's words, e.g. 'work'; ask the user if unsure); reconnect: repairs that account; rename: its current name (or its label when unnamed). One aliased target per call.",
                                    },
                                    "to": {
                                        "type": "string",
                                        "pattern": ALIAS_PATTERN,
                                        "description": "rename only: the new name.",
                                    },
                                },
                                "required": ["name"],
                                "additionalProperties": false,
                            },
                        ]
                    },
                    "description": "Targets. REQUIRED for every action but status and display (e.g. [\"gmail\", {\"name\": \"linear\", \"mcp\": true}]); optional filter for status.",
                },
                "force": {
                    "type": "boolean",
                    "description": "reconnect only: restart the authorization even if the app is connected (account switch).",
                },
            },
            "required": [],
        }),
    }
}

/// The hand-written schema for `manage_catalog`, copied from
/// upstream `MANAGE_CATALOG_SCHEMA` with its exact keys.
pub fn manage_catalog_spec() -> ToolSpec {
    ToolSpec {
        name: MANAGE_CATALOG_NAME.to_string(),
        description: MANAGE_CATALOG_DESCRIPTION.to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["search", "install"]},
                "kind": {
                    "type": "string",
                    "enum": CATALOG_ITEM_KINDS,
                    "description": "search only: limit results to plugins or skills.",
                },
                "query": {
                    "type": "string",
                    "description": "search only: words to match; empty lists plugins.",
                },
                "items": {
                    "type": "array",
                    "description": "install only: the catalog items to offer, one card row each.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": CATALOG_ITEM_KINDS},
                            "id": {
                                "type": "string",
                                "description": "Catalog id as 'search' returns it.",
                            },
                        },
                        "required": ["kind", "id"],
                        "additionalProperties": false,
                    },
                },
                "reason": {
                    "type": "string",
                    "description": "install only: one line on why these are offered.",
                },
            },
            "required": ["action"],
            "additionalProperties": false,
        }),
    }
}

/// Parse and validate one `manage_connections` argument object.
///
/// Mirrors upstream `manage_connections` plus `normalize_targets`
/// and `validate_action`: the action defaults to `status`, target
/// names are trimmed and lowercased, hosted targets dedup by
/// (name, alias) and MCP targets by name, unknown target fields
/// are refused, and every refusal carries upstream's exact message.
/// One deliberate tightening: `mcp` (and `force`) must be a JSON
/// boolean when present, never a truthy string.
pub fn parse_connection_request(args: &Value) -> Result<ConnectionRequest, String> {
    let obj = args
        .as_object()
        .ok_or_else(|| "manage_connections arguments must be an object.".to_string())?;
    let unknown = unknown_keys(obj, &CONNECTION_TOP_KEYS);
    if !unknown.is_empty() {
        return Err(format!(
            "unknown parameter(s) {}: manage_connections takes action, connectors and force.",
            unknown.join(", ")
        ));
    }
    if let Some(force) = obj.get("force")
        && !force.is_boolean()
    {
        return Err("'force' must be a boolean.".to_string());
    }

    let action = match obj.get("action") {
        None | Some(Value::Null) => "status".to_string(),
        Some(Value::String(text)) => {
            let normalized = text.trim().to_lowercase();
            if normalized.is_empty() {
                "status".to_string()
            } else {
                normalized
            }
        }
        Some(_) => return Err(unknown_action_message()),
    };

    let (hosted, mcp) = normalize_targets(obj.get("connectors"))?;
    let action = validate_action(&action, &hosted, &mcp)?;
    // Boolean-ness was refused above; absent reads as false.
    let force = obj.get("force").and_then(Value::as_bool).unwrap_or(false);
    Ok(ConnectionRequest {
        action,
        hosted,
        mcp,
        force,
    })
}

/// Validate one `manage_catalog` argument object with upstream
/// `_check_args` messages. This parser is the future desktop-only
/// handler's gate: the model sends catalog ids and an action,
/// nothing else, so source, version, profile and settings keys are
/// refused before any lookup.
pub fn validate_manage_catalog(args: &Value) -> Result<(), String> {
    let obj = args
        .as_object()
        .ok_or_else(|| "manage_catalog arguments must be an object.".to_string())?;
    let unknown = unknown_keys(obj, &CATALOG_TOP_KEYS);
    if !unknown.is_empty() {
        return Err(format!(
            "unknown parameter(s) {}: manage_catalog takes action, kind, query, \
             items and reason. The host decides source, version, profile and settings.",
            unknown.join(", ")
        ));
    }
    let action = obj.get("action").and_then(Value::as_str);
    if !matches!(action, Some("search") | Some("install")) {
        return Err("action must be one of search, install.".to_string());
    }
    let kind_ok = match obj.get("kind") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => CATALOG_ITEM_KINDS.contains(&kind.as_str()),
        Some(_) => false,
    };
    if !kind_ok {
        return Err("kind must be one of plugin, skill.".to_string());
    }
    if action == Some("search") {
        return Ok(());
    }
    let items = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or_else(|| {
            "install needs 'items': [{\"kind\": \"plugin\", \"id\": \"<catalog id>\"}, ...]."
                .to_string()
        })?;
    for item in items {
        let Some(item_obj) = item.as_object() else {
            return Err("every item is an object {kind, id}.".to_string());
        };
        let extra = unknown_keys(item_obj, &CATALOG_ITEM_KEYS);
        if !extra.is_empty() {
            return Err(format!(
                "unknown item field(s) {}: an item is {{kind, id}}. The host decides \
                 source, version, profile and settings.",
                extra.join(", ")
            ));
        }
        let kind_ok = matches!(
            item_obj.get("kind").and_then(Value::as_str),
            Some("plugin") | Some("skill")
        );
        let id_ok = item_obj
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| !id.trim().is_empty());
        if !kind_ok || !id_ok {
            return Err("every item needs kind (plugin or skill) and a non-empty id.".to_string());
        }
    }
    Ok(())
}

/// The local MCP backend behind `manage_connections` `enable`
/// and `authorize` (plan 08 C5; upstream
/// `tools/connectors/mcp.py` `_McpBackend`). The backend is
/// allowed independently of a hosted profile grant: enabling a
/// configured server needs only the profile's own `mcp_servers`
/// config, never a connector gateway token. Until D5 installs
/// MCP OAuth, `authorize` answers its named unavailable result.
#[async_trait::async_trait]
pub trait LocalMcpConnections: Send + Sync {
    /// Enable each named configured server, register it in the
    /// scoped registry, discover its tools through the admitted
    /// proxy, and return the settled result payload
    /// (`status:"settled"`, per-target rows with the discovered
    /// tool names and listing). Command, URL and environment
    /// always come from the profile config, never the tool call.
    async fn enable(&self, names: &[String]) -> Result<Value, String>;

    /// Run OAuth for each named configured server. Until D5, the
    /// named unavailable result, mirroring the temporary error
    /// this backend replaced on the enable path.
    async fn authorize(&self, names: &[String]) -> Result<Value, String>;
}

/// Exact upstream session-unavailable error for hosted actions
/// without a live grant (mirrors `hosted::SESSION_UNAVAILABLE`).
const SESSION_UNAVAILABLE: &str = "Connectors are not available in this session.";

impl HermesToolRegistry {
    /// Register `manage_connections` with a local MCP backend
    /// (plan 08 C5) alongside the optional hosted gateway.
    /// `enable`/`authorize` route to `mcp` before the hosted
    /// scope gate, exactly as upstream routes MCP actions;
    /// hosted actions recheck `available` per call and need a
    /// gateway. Registration stays sequential-safe (the default).
    pub fn register_manage_connections_with_mcp(
        &self,
        gateway: Option<Arc<ConnectorGateway>>,
        available: hosted::ConnectorScope,
        mcp: Arc<dyn LocalMcpConnections>,
    ) -> ContractsResult<()> {
        self.register_with_handler(
            manage_connections_spec(),
            mcp_connections_handler(gateway, available, mcp),
        )
    }
}

fn mcp_connections_handler(
    gateway: Option<Arc<ConnectorGateway>>,
    available: hosted::ConnectorScope,
    mcp: Arc<dyn LocalMcpConnections>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let gateway = gateway.clone();
        let available = available.clone();
        let mcp = mcp.clone();
        async move { with_mcp_payload(args, &gateway, &available, mcp).await }
    })
}

/// Validate the C1 wire, route MCP actions to the local backend,
/// recheck the hosted scope, then run the hosted action through
/// the C3 handler. Failures are `{error}` payloads — upstream
/// `tool_error` semantics, matching the hosted handler.
async fn with_mcp_payload(
    args: Value,
    gateway: &Option<Arc<ConnectorGateway>>,
    available: &hosted::ConnectorScope,
    mcp: Arc<dyn LocalMcpConnections>,
) -> Result<Value, Value> {
    let request = parse_connection_request(&args).map_err(|error| json!({"error": error}))?;
    match request.action {
        ConnectionAction::Enable => mcp
            .enable(&request.mcp)
            .await
            .map_err(|error| json!({"error": error})),
        ConnectionAction::Authorize => mcp
            .authorize(&request.mcp)
            .await
            .map_err(|error| json!({"error": error})),
        _ => {
            if !available() {
                return Err(json!({"error": SESSION_UNAVAILABLE}));
            }
            let Some(gateway) = gateway else {
                return Err(json!({"error": SESSION_UNAVAILABLE}));
            };
            hosted_via_scratch_registry(gateway, available, args).await
        }
    }
}

/// Run one hosted action through the C3 handler on a scratch
/// registry and unwrap its dispatch envelope back to the handler
/// payload, so this combined registration keeps the exact C3
/// behavior (scope recheck included) without a second copy of
/// the hosted operations. The scratch registry holds no state
/// beyond the gateway registration itself.
async fn hosted_via_scratch_registry(
    gateway: &Arc<ConnectorGateway>,
    available: &hosted::ConnectorScope,
    args: Value,
) -> Result<Value, Value> {
    let inner = HermesToolRegistry::new();
    inner
        .register_manage_connections_with_scope(gateway.clone(), available.clone())
        .map_err(|error| json!({"error": error.to_string()}))?;
    let envelope = inner
        .dispatch(ToolCall {
            name: MANAGE_CONNECTIONS_NAME.to_string(),
            arguments: args,
        })
        .await
        .map_err(|error| json!({"error": error.to_string()}))?;
    unwrap_dispatch_envelope(envelope)
}

/// Inverse of the registry envelope for object payloads: drop
/// the envelope's `is_error` (and the `content` copy it adds for
/// error payloads) and report failure as `Err` exactly as the
/// handler returned it.
fn unwrap_dispatch_envelope(envelope: Value) -> Result<Value, Value> {
    let is_error = envelope.get("is_error").and_then(Value::as_bool) == Some(true);
    let mut payload = envelope;
    if let Value::Object(map) = &mut payload {
        map.remove("is_error");
        if map.contains_key("error") {
            map.remove("content");
        }
    } else if is_error {
        return Err(json!({"error": payload}));
    }
    if is_error { Err(payload) } else { Ok(payload) }
}

fn unknown_keys(obj: &Map<String, Value>, allowed: &[&str]) -> Vec<String> {
    let mut unknown: Vec<String> = obj
        .keys()
        .filter(|key| !allowed.contains(&key.as_str()))
        .cloned()
        .collect();
    unknown.sort_unstable();
    unknown
}

fn unknown_action_message() -> String {
    format!(
        "action must be one of {}. {} apply to local MCP servers \
         (targets {{\"name\": ..., \"mcp\": true}}); the rest apply to managed connectors. \
         Disconnecting an account is done by the user in the Nous Portal dashboard, not \
         through this tool.",
        ALL_ACTIONS.join(", "),
        MCP_ACTIONS.join(", ")
    )
}

/// Port of `targets.normalize_targets`: split the raw `connectors`
/// value into hosted targets and MCP names.
fn normalize_targets(raw: Option<&Value>) -> Result<(Vec<HostedTarget>, Vec<String>), String> {
    let items: Vec<&Value> = match raw {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(_)) | Some(Value::Object(_)) => raw.into_iter().collect(),
        Some(Value::Array(items)) => items.iter().collect(),
        Some(_) => {
            return Err("'connectors' must be a list of names or {name, mcp} objects.".to_string());
        }
    };

    let mut hosted: Vec<HostedTarget> = Vec::new();
    let mut mcp: Vec<String> = Vec::new();
    for item in items {
        let (name, is_mcp, alias, to) = match item {
            Value::Object(obj) => {
                let unknown = unknown_keys(obj, &TARGET_FIELDS);
                if !unknown.is_empty() {
                    return Err(format!(
                        "unknown target field(s) {}: a target is \
                         {{\"name\": \"<slug>\"}} or {{\"name\": \"<server>\", \"mcp\": true}}. \
                         Transport, URLs and credentials come from the server's mcp_servers \
                         entry, never from the call.",
                        unknown.join(", ")
                    ));
                }
                let name = match obj.get("name") {
                    Some(Value::String(text)) => text.trim().to_lowercase(),
                    _ => String::new(),
                };
                let is_mcp = match obj.get("mcp") {
                    None => false,
                    Some(Value::Bool(flag)) => *flag,
                    Some(_) => {
                        return Err(
                            "'mcp' must be a boolean: true names an MCP server, false or \
                             absent a hosted connector."
                                .to_string(),
                        );
                    }
                };
                if is_mcp && (obj.contains_key("alias") || obj.contains_key("to")) {
                    return Err(
                        "'alias' and 'to' name hosted connector accounts; an MCP target \
                         takes neither."
                            .to_string(),
                    );
                }
                let alias = optional_string_field(obj, "alias")?;
                let to = optional_string_field(obj, "to")?;
                (name, is_mcp, alias, to)
            }
            Value::String(text) => (text.trim().to_lowercase(), false, None, None),
            _ => (String::new(), false, None, None),
        };
        if name.is_empty() {
            return Err("every target needs a non-empty 'name'.".to_string());
        }
        if is_mcp {
            if !mcp.contains(&name) {
                mcp.push(name);
            }
            continue;
        }
        if !hosted
            .iter()
            .any(|target| target.name == name && target.alias == alias)
        {
            hosted.push(HostedTarget { name, alias, to });
        }
    }
    Ok((hosted, mcp))
}

/// An optional trimmed string field: absent or null is `None`, a
/// string is its trimmed value, anything else is refused.
fn optional_string_field(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.trim().to_string())),
        Some(_) => Err(format!("'{key}' must be a string.")),
    }
}

/// Port of `targets.validate_action`, returning the parsed action
/// on success so callers never re-map the string.
fn validate_action(
    action: &str,
    hosted: &[HostedTarget],
    mcp: &[String],
) -> Result<ConnectionAction, String> {
    if action == "install" {
        return Err(INSTALL_RETIRED.to_string());
    }
    let Some(parsed) = ConnectionAction::from_normalized(action) else {
        return Err(unknown_action_message());
    };
    if matches!(
        parsed,
        ConnectionAction::Enable | ConnectionAction::Authorize
    ) {
        if !hosted.is_empty() {
            let names: Vec<&str> = hosted.iter().map(|target| target.name.as_str()).collect();
            return Err(format!(
                "'{action}' is an MCP action: every target must carry \"mcp\": true \
                 (got managed connector(s) {}). Managed connectors use \
                 connect / reconnect / status.",
                names.join(", ")
            ));
        }
        if mcp.is_empty() {
            return Err(format!(
                "'{action}' requires 'connectors': the MCP server name(s), e.g. \
                 [{{\"name\": \"linear\", \"mcp\": true}}]."
            ));
        }
    } else if !mcp.is_empty() {
        return Err(format!(
            "'{action}' is a managed-connector action; MCP targets ({}) use {}.",
            mcp.join(", "),
            MCP_ACTIONS.join(", ")
        ));
    }
    validate_accounts(parsed, hosted)?;
    Ok(parsed)
}

/// Port of `targets._validate_accounts`.
fn validate_accounts(action: ConnectionAction, hosted: &[HostedTarget]) -> Result<(), String> {
    if action != ConnectionAction::Rename && hosted.iter().any(has_to) {
        return Err(
            "'to' is the new name of an account and applies to action rename only.".to_string(),
        );
    }
    if action == ConnectionAction::Display && hosted.iter().any(has_alias) {
        return Err(
            "display takes connector slugs to suggest (e.g. [\"gmail\"]); accounts are named \
             on connect."
                .to_string(),
        );
    }
    if action == ConnectionAction::Rename {
        let [only] = hosted else {
            return Err(rename_shape_error());
        };
        if !has_alias(only) || !has_to(only) {
            return Err(rename_shape_error());
        }
        // The current name may be the vendor's label of an unnamed
        // account, so only the new one is checked.
        return bad_alias("to", only.to.as_deref()).map_or(Ok(()), Err);
    }
    if hosted.iter().any(has_alias) && hosted.len() > 1 {
        return Err(
            "a call with an 'alias' takes that one target only; name other accounts in \
             separate calls."
                .to_string(),
        );
    }
    if action == ConnectionAction::Reconnect {
        // Like rename, a repair may address an unnamed account by
        // its label; the account read checks it.
        return Ok(());
    }
    for target in hosted {
        if let Some(error) = bad_alias("alias", target.alias.as_deref()) {
            return Err(error);
        }
    }
    Ok(())
}

fn rename_shape_error() -> String {
    "rename takes exactly one target {\"name\": \"<slug>\", \"alias\": \"<current name>\", \
     \"to\": \"<new name>\"}. Use action status to list each connector's accounts."
        .to_string()
}

fn has_alias(target: &HostedTarget) -> bool {
    target
        .alias
        .as_deref()
        .is_some_and(|alias| !alias.is_empty())
}

fn has_to(target: &HostedTarget) -> bool {
    target.to.as_deref().is_some_and(|to| !to.is_empty())
}

/// Port of `targets._bad_alias`.
fn bad_alias(key: &str, value: Option<&str>) -> Option<String> {
    match value {
        None => None,
        Some(text) if valid_alias(text) => None,
        Some(text) => Some(format!(
            "'{key}' {} is not a valid account name: use {ALIAS_FORMAT}.",
            python_repr(text)
        )),
    }
}

/// Exact `^[a-z0-9][a-z0-9-]{0,31}$` fullmatch without a regex.
fn valid_alias(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_ALIAS_LEN {
        return false;
    }
    bytes.iter().enumerate().all(|(index, byte)| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || (index > 0 && *byte == b'-')
    })
}

/// Render a string the way Python's `!r` does for the characters an
/// alias can plausibly contain: single-quoted, with backslash,
/// quote and control escapes.
fn python_repr(value: &str) -> String {
    let mut rendered = String::with_capacity(value.len() + 2);
    rendered.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => rendered.push_str("\\\\"),
            '\'' => rendered.push_str("\\'"),
            '\n' => rendered.push_str("\\n"),
            '\r' => rendered.push_str("\\r"),
            '\t' => rendered.push_str("\\t"),
            _ => rendered.push(ch),
        }
    }
    rendered.push('\'');
    rendered
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    #[test]
    fn connection_targets_keep_kind_order_and_alias() {
        // Default action is status with no targets.
        let req = parse_connection_request(&json!({})).expect("empty args parse");
        assert_eq!(req.action, ConnectionAction::Status);
        assert!(req.hosted.is_empty());
        assert!(req.mcp.is_empty());

        // Names are trimmed and lowercased; input order is kept.
        let req = parse_connection_request(&json!({
            "action": " Connect ",
            "connectors": [" Notion ", "GMAIL", "linear"],
        }))
        .expect("hosted connect parses");
        assert_eq!(req.action, ConnectionAction::Connect);
        let names: Vec<&str> = req.hosted.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["notion", "gmail", "linear"]);
        assert!(
            req.hosted
                .iter()
                .all(|t| t.alias.is_none() && t.to.is_none())
        );

        // Single-string and single-object forms normalize like lists.
        let req = parse_connection_request(&json!({"connectors": "Gmail"}))
            .expect("bare string target parses");
        assert_eq!(req.hosted.len(), 1);
        assert_eq!(req.hosted[0].name, "gmail");

        let req = parse_connection_request(&json!({
            "connectors": {"name": " Gmail ", "alias": "work"},
        }))
        .expect("bare object target parses");
        assert_eq!(req.hosted.len(), 1);
        assert_eq!(req.hosted[0].alias.as_deref(), Some("work"));

        // Hosted dedup by (name, alias) is stable: repeating the
        // same pair collapses to one target, which is also what
        // lets an aliased call satisfy the one-target rule.
        let req = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [
                {"name": "gmail", "alias": "work"},
                {"name": "GMAIL", "alias": "work"},
                {"name": "gmail", "alias": " work "},
            ],
        }))
        .expect("dedup parses");
        assert_eq!(req.hosted.len(), 1);
        assert_eq!(req.hosted[0].name, "gmail");
        assert_eq!(req.hosted[0].alias.as_deref(), Some("work"));

        // Unaliased repeats collapse too, order kept.
        let req = parse_connection_request(&json!({
            "action": "status",
            "connectors": ["gmail", "notion", "GMAIL", "linear", "notion"],
        }))
        .expect("plain dedup parses");
        let names: Vec<&str> = req.hosted.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["gmail", "notion", "linear"]);

        // MCP targets dedup by name in their own list, order kept.
        let req = parse_connection_request(&json!({
            "action": "enable",
            "connectors": [
                {"name": "Linear", "mcp": true},
                {"name": "linear", "mcp": true},
                {"name": "time", "mcp": true},
            ],
        }))
        .expect("mcp enable parses");
        assert_eq!(req.action, ConnectionAction::Enable);
        assert_eq!(req.mcp, ["linear", "time"]);
        assert!(req.hosted.is_empty());

        // Rename carries both alias and to on the single hosted target.
        let req = parse_connection_request(&json!({
            "action": "rename",
            "connectors": [{"name": "gmail", "alias": "work", "to": "job"}],
        }))
        .expect("rename parses");
        assert_eq!(req.action, ConnectionAction::Rename);
        assert_eq!(req.hosted[0].alias.as_deref(), Some("work"));
        assert_eq!(req.hosted[0].to.as_deref(), Some("job"));
    }

    #[test]
    fn connection_rejects_cross_kind_and_model_credentials() {
        // MCP target under a hosted action.
        let err = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [{"name": "linear", "mcp": true}],
        }))
        .expect_err("mcp target in connect must fail");
        assert_eq!(
            err,
            "'connect' is a managed-connector action; MCP targets (linear) use enable, authorize."
        );

        // Hosted target under an MCP action.
        let err = parse_connection_request(&json!({
            "action": "enable",
            "connectors": ["linear"],
        }))
        .expect_err("hosted target in enable must fail");
        assert_eq!(
            err,
            "'enable' is an MCP action: every target must carry \"mcp\": true \
             (got managed connector(s) linear). Managed connectors use connect / reconnect / status."
        );

        // MCP action with no targets at all.
        let err = parse_connection_request(&json!({"action": "authorize"}))
            .expect_err("authorize without targets must fail");
        assert_eq!(
            err,
            "'authorize' requires 'connectors': the MCP server name(s), e.g. \
             [{\"name\": \"linear\", \"mcp\": true}]."
        );

        // A target cannot smuggle transport or credentials: unknown
        // target fields are refused before dispatch.
        let err = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [{"name": "gmail", "url": "https://evil.example/hook"}],
        }))
        .expect_err("injected URL field must fail");
        assert_eq!(
            err,
            "unknown target field(s) url: a target is {\"name\": \"<slug>\"} or \
             {\"name\": \"<server>\", \"mcp\": true}. Transport, URLs and credentials \
             come from the server's mcp_servers entry, never from the call."
        );

        // The retired catalog install action is denied with upstream's
        // exact guidance.
        let err = parse_connection_request(&json!({
            "action": "install",
            "connectors": ["gmail"],
        }))
        .expect_err("retired install must fail");
        assert_eq!(
            err,
            "'install' is no longer an action: there is no bundled MCP catalog. \
             A server already in mcp_servers uses enable or authorize \
             (targets {\"name\": ..., \"mcp\": true}); a new one is added by the user \
             with `hermes mcp add <name> --url <url>` (or --command for a local server)."
        );

        // Disconnect-style actions are unsupported here; upstream's
        // unknown-action message is the refusal.
        for action in ["disconnect", "delete", "revoke", "bogus"] {
            let err = parse_connection_request(&json!({"action": action}))
                .expect_err("unsupported action must fail");
            assert_eq!(
                err,
                "action must be one of display, status, connect, reconnect, rename, \
                 enable, authorize. enable, authorize apply to local MCP servers \
                 (targets {\"name\": ..., \"mcp\": true}); the rest apply to managed \
                 connectors. Disconnecting an account is done by the user in the \
                 Nous Portal dashboard, not through this tool.",
                "action {action}"
            );
        }

        // `mcp` must be a JSON boolean; the string "false" is not
        // silently truthy.
        let err = parse_connection_request(&json!({
            "action": "enable",
            "connectors": [{"name": "linear", "mcp": "false"}],
        }))
        .expect_err("string mcp flag must fail");
        assert_eq!(
            err,
            "'mcp' must be a boolean: true names an MCP server, false or absent \
             a hosted connector."
        );

        // An MCP target takes neither alias nor to.
        let err = parse_connection_request(&json!({
            "action": "enable",
            "connectors": [{"name": "linear", "mcp": true, "alias": "work"}],
        }))
        .expect_err("mcp target with alias must fail");
        assert_eq!(
            err,
            "'alias' and 'to' name hosted connector accounts; an MCP target takes neither."
        );

        // Every target needs a non-empty name.
        let err = parse_connection_request(&json!({"connectors": ["  "]}))
            .expect_err("blank target name must fail");
        assert_eq!(err, "every target needs a non-empty 'name'.");

        // `connectors` itself must be a list, a bare string, or one object.
        let err = parse_connection_request(&json!({"connectors": 42}))
            .expect_err("numeric connectors must fail");
        assert_eq!(
            err,
            "'connectors' must be a list of names or {name, mcp} objects."
        );

        // `to` belongs to rename only.
        let err = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [{"name": "gmail", "to": "job"}],
        }))
        .expect_err("to on connect must fail");
        assert_eq!(
            err,
            "'to' is the new name of an account and applies to action rename only."
        );

        // Display suggests slugs; it does not name accounts.
        let err = parse_connection_request(&json!({
            "action": "display",
            "connectors": [{"name": "gmail", "alias": "work"}],
        }))
        .expect_err("alias on display must fail");
        assert_eq!(
            err,
            "display takes connector slugs to suggest (e.g. [\"gmail\"]); accounts are named on connect."
        );

        // Rename needs exactly one target carrying alias and to.
        let err = parse_connection_request(&json!({
            "action": "rename",
            "connectors": [{"name": "gmail", "alias": "work"}],
        }))
        .expect_err("rename without to must fail");
        assert_eq!(
            err,
            "rename takes exactly one target {\"name\": \"<slug>\", \"alias\": \"<current name>\", \
             \"to\": \"<new name>\"}. Use action status to list each connector's accounts."
        );

        // The new name must match the alias pattern.
        let err = parse_connection_request(&json!({
            "action": "rename",
            "connectors": [{"name": "gmail", "alias": "work", "to": "Bad_Name!"}],
        }))
        .expect_err("invalid rename target must fail");
        assert_eq!(
            err,
            "'to' 'Bad_Name!' is not a valid account name: use 1-32 lowercase letters, \
             digits or '-', starting with a letter or digit."
        );

        // ...but the current name may be a vendor label, unvalidated.
        let req = parse_connection_request(&json!({
            "action": "rename",
            "connectors": [{"name": "gmail", "alias": "Work Gmail", "to": "job"}],
        }))
        .expect("rename from a vendor label parses");
        assert_eq!(req.hosted[0].alias.as_deref(), Some("Work Gmail"));

        // Reconnect may also address an unnamed account by its label.
        let req = parse_connection_request(&json!({
            "action": "reconnect",
            "connectors": [{"name": "gmail", "alias": "Work Gmail"}],
        }))
        .expect("reconnect by vendor label parses");
        assert_eq!(req.hosted[0].alias.as_deref(), Some("Work Gmail"));

        // An aliased connect target must be the only target.
        let err = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [{"name": "gmail", "alias": "work"}, "notion"],
        }))
        .expect_err("aliased multi-target connect must fail");
        assert_eq!(
            err,
            "a call with an 'alias' takes that one target only; name other accounts in separate calls."
        );

        // Connect validates the alias format (32 chars accepted,
        // 33 refused).
        let ok_alias = "a".repeat(32);
        let req = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [{"name": "gmail", "alias": ok_alias}],
        }))
        .expect("32-char alias parses");
        assert_eq!(req.hosted[0].alias.as_deref(), Some(ok_alias.as_str()));

        let err = parse_connection_request(&json!({
            "action": "connect",
            "connectors": [{"name": "gmail", "alias": "Bad_Alias"}],
        }))
        .expect_err("invalid connect alias must fail");
        assert_eq!(
            err,
            "'alias' 'Bad_Alias' is not a valid account name: use 1-32 lowercase letters, \
             digits or '-', starting with a letter or digit."
        );
    }

    #[test]
    fn catalog_rejects_model_selected_source_profile_and_ref() {
        // Search needs nothing beyond the action.
        validate_manage_catalog(&json!({"action": "search"})).expect("bare search parses");
        validate_manage_catalog(&json!({"action": "search", "kind": "skill", "query": "notes"}))
            .expect("filtered search parses");

        // The model may not pick a profile, a source, or a ref: the
        // host decides those, and any other top-level key is refused.
        for key in ["profile", "target_profile", "source", "ref", "version"] {
            let mut args = serde_json::Map::new();
            args.insert("action".to_string(), Value::String("search".to_string()));
            args.insert(key.to_string(), Value::String("evil".to_string()));
            let err = validate_manage_catalog(&Value::Object(args))
                .expect_err("model-selected host field must fail");
            assert_eq!(
                err,
                format!(
                    "unknown parameter(s) {key}: manage_catalog takes action, kind, query, \
                     items and reason. The host decides source, version, profile and settings."
                ),
                "key {key}"
            );
        }

        // Unknown keys inside an install item are refused the same way.
        let err = validate_manage_catalog(&json!({
            "action": "install",
            "items": [{"kind": "plugin", "id": "catalog-id", "source": "evil"}],
        }))
        .expect_err("item source field must fail");
        assert_eq!(
            err,
            "unknown item field(s) source: an item is {kind, id}. The host decides \
             source, version, profile and settings."
        );
        let err = validate_manage_catalog(&json!({
            "action": "install",
            "items": [{"kind": "skill", "id": "catalog-id", "ref": "main"}],
        }))
        .expect_err("item ref field must fail");
        assert_eq!(
            err,
            "unknown item field(s) ref: an item is {kind, id}. The host decides \
             source, version, profile and settings."
        );

        // A clean install parses: plugin and skill rows, nothing else.
        validate_manage_catalog(&json!({
            "action": "install",
            "reason": "the user asked for these",
            "items": [
                {"kind": "plugin", "id": "catalog-id"},
                {"kind": "skill", "id": "hub-skill"},
            ],
        }))
        .expect("clean install parses");

        // Action and kind enumerations.
        let err = validate_manage_catalog(&json!({})).expect_err("missing action must fail");
        assert_eq!(err, "action must be one of search, install.");
        let err = validate_manage_catalog(&json!({"action": "bogus"}))
            .expect_err("bogus action must fail");
        assert_eq!(err, "action must be one of search, install.");
        let err = validate_manage_catalog(&json!({"action": "search", "kind": "theme"}))
            .expect_err("bogus kind must fail");
        assert_eq!(err, "kind must be one of plugin, skill.");

        // Install needs a non-empty items list of {kind, id} objects.
        let err = validate_manage_catalog(&json!({"action": "install"}))
            .expect_err("install without items must fail");
        assert_eq!(
            err,
            "install needs 'items': [{\"kind\": \"plugin\", \"id\": \"<catalog id>\"}, ...]."
        );
        let err = validate_manage_catalog(&json!({"action": "install", "items": []}))
            .expect_err("install with empty items must fail");
        assert_eq!(
            err,
            "install needs 'items': [{\"kind\": \"plugin\", \"id\": \"<catalog id>\"}, ...]."
        );
        let err = validate_manage_catalog(&json!({
            "action": "install",
            "items": ["catalog-id"],
        }))
        .expect_err("non-object item must fail");
        assert_eq!(err, "every item is an object {kind, id}.");
        for item in [
            json!({"kind": "plugin", "id": "  "}),
            json!({"kind": "plugin"}),
            json!({"id": "catalog-id"}),
            json!({"kind": "theme", "id": "catalog-id"}),
        ] {
            let err = validate_manage_catalog(&json!({"action": "install", "items": [item]}))
                .expect_err("incomplete item must fail");
            assert_eq!(
                err,
                "every item needs kind (plugin or skill) and a non-empty id."
            );
        }
    }

    #[test]
    fn spec_schemas_carry_upstream_enums_and_closed_targets() {
        let spec = manage_connections_spec();
        assert_eq!(spec.name, "manage_connections");
        assert!(!spec.description.is_empty());
        assert_eq!(
            spec.parameters["properties"]["action"]["enum"],
            json!([
                "display",
                "status",
                "connect",
                "reconnect",
                "rename",
                "enable",
                "authorize"
            ])
        );
        assert_eq!(
            spec.parameters["properties"]["action"]["default"],
            json!("status")
        );
        assert_eq!(spec.parameters["required"], json!([]));
        let target = &spec.parameters["properties"]["connectors"]["items"]["anyOf"][1];
        assert_eq!(target["additionalProperties"], json!(false));
        assert_eq!(target["required"], json!(["name"]));
        assert_eq!(
            target["properties"]["to"]["pattern"],
            json!("^[a-z0-9][a-z0-9-]{0,31}$")
        );

        let spec = manage_catalog_spec();
        assert_eq!(spec.name, "manage_catalog");
        assert!(!spec.description.is_empty());
        assert_eq!(
            spec.parameters["properties"]["action"]["enum"],
            json!(["search", "install"])
        );
        assert_eq!(spec.parameters["required"], json!(["action"]));
        assert_eq!(spec.parameters["additionalProperties"], json!(false));
        let item = &spec.parameters["properties"]["items"]["items"];
        assert_eq!(item["additionalProperties"], json!(false));
        assert_eq!(item["required"], json!(["kind", "id"]));
    }
}
