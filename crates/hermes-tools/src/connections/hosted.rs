//! Hosted `manage_connections` operations (plan 08 C3): status,
//! rename, and the no-card connect/reconnect flows over the C2
//! [`ConnectorGateway`] wire client.
//!
//! Ports upstream `tools/connectors/managed.py` (`_status_result`,
//! `_rename_result`, `_prepare`, `_no_card_result`, `mint`,
//! `_alias_status`, `_mark_unknown`) and the snapshot shape of
//! `operation.py` for the detached (no card) surface: there is no
//! desktop card here (that is C3b) and no MCP backend yet (that is
//! C5), so connect/reconnect mint once, never retry, never open a
//! browser, and return each target's state plus — for a target the
//! gateway only initiated — its HTTPS connect URL for the user to
//! open. Connection ids, raw headers and credentials never reach
//! the model-visible result.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use hermes_contracts::ContractsResult;
use serde_json::{Map, Value, json};

use super::{
    ConnectionAction, ConnectorGateway, HostedTarget, parse_connection_request, python_repr,
    rename_shape_error,
};
use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Whether the hosted grant is still valid for one handler call.
/// Production wiring rechecks the profile config and secret view
/// per call (see `turn_factory`); a bare
/// [`HermesToolRegistry::register_manage_connections`] registration
/// proves the grant once, at registration.
pub type ConnectorScope = Arc<dyn Fn() -> bool + Send + Sync>;

impl HermesToolRegistry {
    /// Register `manage_connections` over a hosted connector
    /// gateway. The caller proves the profile gateway grant when
    /// building the gateway; registration stays sequential-safe
    /// (the default), because a connect blocks on the user.
    pub fn register_manage_connections(
        &self,
        gateway: Arc<ConnectorGateway>,
    ) -> ContractsResult<()> {
        self.register_manage_connections_with_scope(gateway, Arc::new(|| true))
    }

    /// [`Self::register_manage_connections`] with a per-call scope
    /// recheck: every hosted dispatch first asks `available`, and
    /// answers upstream's session-unavailable error when the grant
    /// no longer holds. MCP actions skip the hosted scope, as
    /// upstream routes them before the availability gate.
    pub fn register_manage_connections_with_scope(
        &self,
        gateway: Arc<ConnectorGateway>,
        available: ConnectorScope,
    ) -> ContractsResult<()> {
        self.register_with_handler(
            super::manage_connections_spec(),
            hosted_handler(gateway, available),
        )
    }
}

fn hosted_handler(gateway: Arc<ConnectorGateway>, available: ConnectorScope) -> ToolHandler {
    handler_fn(move |args: Value| {
        let gateway = gateway.clone();
        let available = available.clone();
        async move { manage_connections_payload(args, &gateway, &available).await }
    })
}

/// Exact upstream status hint (`managed._status_result`).
const STATUS_HINT: &str = "connected=false means calls to that connector will return CONNECTION_REQUIRED. Use action 'connect' to start an authorization. 'accounts' lists each account by its name (alias) and the vendor's label; address an unnamed account by its label. A retired account was replaced by a reconnect and is kept only for the record.";
/// Exact upstream off-desktop display note (`display.OFF_DESKTOP_NOTE`).
const OFF_DESKTOP_NOTE: &str = "The connector card shows only in the Hermes desktop app. Tell the user to connect apps from the desktop app or the portal.";
/// Exact upstream no-card note (`managed._no_card_result`).
const NO_CARD_NOTE: &str = "Show each connect_url to the user; they open it in a browser to authorize. Ask them to tell you when they are done, then check with action 'status'. Do not call connect again for the same app.";
/// Appended to the no-card note when the call named an account.
const NO_CARD_NAMED_SUFFIX: &str =
    " You named this account: tell the user its name and that they can rename it.";
/// Exact upstream session-unavailable error (`managed.run_managed_action`).
const SESSION_UNAVAILABLE: &str = "Connectors are not available in this session.";
/// Connect-link lifetime (`operation.OPERATION_DEADLINE_SECONDS`): a
/// link lives ten minutes, so the operation deadline does too.
const OPERATION_LIFETIME_SECONDS: f64 = 600.0;

/// Upstream's catch-all wrapper for a gateway failure
/// (`managed.run_managed_action`): the C2 client's errors are
/// status-only, so this never carries a body or a header.
fn gateway_failed(error: &str) -> String {
    format!(
        "The connector gateway request failed: {error}. \
         If this persists, the user can manage connections in the Nous Portal."
    )
}

/// Validate the C1 wire, route MCP actions to their named
/// unavailable error (the backend lands with C5), recheck the
/// hosted scope, then run the hosted action. Failures are
/// `{error}` payloads — upstream `tool_error` semantics.
async fn manage_connections_payload(
    args: Value,
    gateway: &ConnectorGateway,
    available: &ConnectorScope,
) -> Result<Value, Value> {
    let request = parse_connection_request(&args).map_err(|error| json!({"error": error}))?;
    if matches!(
        request.action,
        ConnectionAction::Enable | ConnectionAction::Authorize
    ) {
        // Upstream routes MCP actions before the hosted
        // availability gate; with no backend installed (until C5)
        // each named server gets its unavailable error.
        let action = action_word(request.action);
        return Err(json!({"error": format!(
            "MCP server(s) {}: '{action}' is not available in this session: \
             no MCP connections backend is installed yet.",
            request.mcp.join(", ")
        )}));
    }
    if !available() {
        return Err(json!({"error": SESSION_UNAVAILABLE}));
    }
    let outcome = match request.action {
        ConnectionAction::Display => match status_result(gateway, &[]).await {
            Ok(mut result) => {
                if let Value::Object(map) = &mut result {
                    map.insert("note".to_string(), json!(OFF_DESKTOP_NOTE));
                }
                Ok(result)
            }
            Err(error) => Err(error),
        },
        ConnectionAction::Status => {
            let slugs: Vec<String> = request
                .hosted
                .iter()
                .map(|target| target.name.clone())
                .collect();
            status_result(gateway, &slugs).await
        }
        ConnectionAction::Rename => match request.hosted.first() {
            Some(target) => rename_result(gateway, target).await,
            None => Err(rename_shape_error()),
        },
        ConnectionAction::Connect | ConnectionAction::Reconnect => {
            no_card_result(gateway, &request).await
        }
        ConnectionAction::Enable | ConnectionAction::Authorize => unreachable!("routed above"),
    };
    outcome.map_err(|error| json!({"error": error}))
}

fn action_word(action: ConnectionAction) -> &'static str {
    match action {
        ConnectionAction::Display => "display",
        ConnectionAction::Status => "status",
        ConnectionAction::Connect => "connect",
        ConnectionAction::Reconnect => "reconnect",
        ConnectionAction::Rename => "rename",
        ConnectionAction::Enable => "enable",
        ConnectionAction::Authorize => "authorize",
    }
}

/// Port of `managed._status_result`: the toolkit list grouped with
/// each connector's portal accounts, optional slug filters, and
/// `unknown` only for slugs the gateway does not list. A failed
/// account lookup keeps the connector list as the answer.
async fn status_result(gateway: &ConnectorGateway, requested: &[String]) -> Result<Value, String> {
    let listed = gateway.list().await.map_err(|e| gateway_failed(&e))?;
    let items: Vec<Value> = listed.as_array().cloned().unwrap_or_default();
    let known: BTreeSet<String> = items
        .iter()
        .filter_map(|item| item.get("connector").and_then(Value::as_str))
        .map(|slug| slug.to_lowercase())
        .collect();
    let mut unknown = Map::new();
    for name in requested {
        if !known.contains(name) {
            unknown.insert(name.clone(), json!(unknown_slug(name, &known)));
        }
    }
    let wanted: HashSet<&str> = requested.iter().map(String::as_str).collect();
    let mut connectors: Vec<Value> = items
        .iter()
        .filter(|item| {
            wanted.is_empty()
                || item
                    .get("connector")
                    .and_then(Value::as_str)
                    .is_some_and(|slug| wanted.contains(slug.to_lowercase().as_str()))
        })
        .map(project_list_item)
        .collect();
    if let Ok(rows) = gateway.accounts().await {
        let mut by_slug: HashMap<String, Vec<Value>> = HashMap::new();
        for row in rows.as_array().cloned().unwrap_or_default() {
            let slug = row
                .get("connector")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_lowercase();
            by_slug.entry(slug).or_default().push(account_entry(&row));
        }
        for item in &mut connectors {
            let slug = item
                .get("connector")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_lowercase();
            let accounts = by_slug.remove(&slug).unwrap_or_default();
            if let Value::Object(map) = item {
                map.insert("accounts".to_string(), Value::Array(accounts));
            }
        }
    }
    let mut out = Map::new();
    out.insert("connectors".to_string(), Value::Array(connectors));
    out.insert("hint".to_string(), json!(STATUS_HINT));
    if !unknown.is_empty() {
        out.insert("unknown".to_string(), Value::Object(unknown));
    }
    Ok(Value::Object(out))
}

/// One list item in the typed upstream shape
/// (`gateway.wire.ConnectorListItem`): gateway fields beyond the
/// typed five never reach the model.
fn project_list_item(item: &Value) -> Value {
    let string_or_null = |key: &str| match item.get(key) {
        Some(Value::String(text)) => json!(text),
        _ => Value::Null,
    };
    json!({
        "connector": item.get("connector").cloned().unwrap_or(Value::Null),
        "enabled": item.get("enabled").and_then(Value::as_bool).unwrap_or(true),
        "connected": item.get("connected").and_then(Value::as_bool).unwrap_or(false),
        "connectionStatus": string_or_null("connectionStatus"),
        "statusReason": string_or_null("statusReason"),
        "disabledTools": match item.get("disabledTools") {
            Some(Value::Array(tools)) => Value::Array(tools.clone()),
            _ => json!([]),
        },
    })
}

/// One account row as upstream's status lists it: alias, label,
/// status and the active flag, with `retired` for an account a
/// reconnect replaced. The connection id is server-side only.
fn account_entry(row: &Value) -> Value {
    let string_or_null = |key: &str| match row.get(key) {
        Some(Value::String(text)) => json!(text),
        _ => Value::Null,
    };
    let mut entry = json!({
        "alias": string_or_null("alias"),
        "label": string_or_null("label"),
        "status": string_or_null("status"),
        "active": row.get("active").and_then(Value::as_bool).unwrap_or(false),
    });
    if row.get("disabled").and_then(Value::as_bool) == Some(true)
        && let Value::Object(map) = &mut entry
    {
        map.insert("retired".to_string(), json!(true));
    }
    entry
}

/// Port of `managed._unknown_slug`: name the closest listed slug
/// when one contains the guess or is contained by it.
fn unknown_slug(name: &str, known: &BTreeSet<String>) -> String {
    let close: Vec<&str> = known
        .iter()
        .map(String::as_str)
        .filter(|slug| slug.contains(name) || name.contains(slug))
        .collect();
    if close.is_empty() {
        format!("'{name}' is not a connector slug; manage_connections status lists them")
    } else {
        format!(
            "'{name}' is not a connector slug; use {}",
            close.join(" or ")
        )
    }
}

/// Port of `managed._rename_result`: match the exact alias first,
/// then an unnamed account's label; rename only the one matched
/// account. Conflict and missing outcomes keep upstream's words.
async fn rename_result(gateway: &ConnectorGateway, target: &HostedTarget) -> Result<Value, String> {
    let current = target.alias.clone().unwrap_or_default();
    let rows = gateway.accounts().await.map_err(|e| gateway_failed(&e))?;
    let row_values = rows.as_array().cloned().unwrap_or_default();
    let mine: Vec<&Value> = row_values
        .iter()
        .filter(|row| {
            row.get("connector")
                .and_then(Value::as_str)
                .is_some_and(|slug| slug.to_lowercase() == target.name)
        })
        .collect();
    let mut matches: Vec<&Value> = mine
        .iter()
        .filter(|row| row.get("alias").and_then(Value::as_str) == Some(current.as_str()))
        .copied()
        .collect();
    if matches.is_empty() {
        matches = mine
            .iter()
            .filter(|row| {
                !matches!(row.get("alias"), Some(Value::String(text)) if !text.is_empty())
                    && row.get("label").and_then(Value::as_str) == Some(current.as_str())
            })
            .copied()
            .collect();
    }
    if matches.len() != 1 {
        let mut names: BTreeSet<String> = BTreeSet::new();
        for row in &mine {
            let named = row
                .get("alias")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .or_else(|| row.get("label").and_then(Value::as_str))
                .unwrap_or("");
            if !named.is_empty() {
                names.insert(named.to_string());
            }
        }
        let found = if names.is_empty() {
            format!("The user has no {} account.", target.name)
        } else {
            format!(
                "Its accounts are: {}.",
                names.into_iter().collect::<Vec<_>>().join(", ")
            )
        };
        let what = if matches.is_empty() {
            "No"
        } else {
            "More than one"
        };
        return Err(format!(
            "{what} {} account is called {}. {found}",
            target.name,
            python_repr(&current)
        ));
    }
    let Some(new_name) = target.to.as_deref().filter(|text| !text.is_empty()) else {
        return Err(format!(
            "Renaming {} account {} requires a new name.",
            target.name,
            python_repr(&current)
        ));
    };
    let connection_id = matches[0]
        .get("connectionId")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    match gateway.rename(&connection_id, new_name).await {
        Ok(account) => Ok(json!({
            "renamed": {
                "connector": account
                    .get("connector")
                    .and_then(Value::as_str)
                    .unwrap_or(target.name.as_str()),
                "alias": match account.get("alias") {
                    Some(Value::String(text)) => json!(text),
                    _ => Value::Null,
                },
                "label": account.get("label").cloned().unwrap_or(Value::Null),
            },
            "notice": format!(
                "Tell the user their {} account {} is now called {}.",
                target.name,
                python_repr(&current),
                python_repr(new_name)
            ),
        })),
        Err(error) if error.contains("alias conflict") => Err(format!(
            "The name {} is already used by another {} account. Pick another name.",
            python_repr(new_name),
            target.name
        )),
        Err(error) if error.contains("connector account not found") => Err(format!(
            "That {} account no longer exists. Use action status to list accounts.",
            target.name
        )),
        Err(error) if error.contains("405") => {
            Err("This Nous Portal cannot rename connector accounts yet.".to_string())
        }
        Err(error) => Err(gateway_failed(&error)),
    }
}

/// One detached connect/reconnect target (`operation.Target`, the
/// fields this surface moves). `connection_id` and `repair_id` are
/// server-side addressing only: they steer mints and never render.
struct OpTarget {
    name: String,
    alias: Option<String>,
    repair_id: Option<String>,
    connection_id: Option<String>,
    state: String,
    detail: String,
    connect_url: Option<String>,
}

/// The detached operation (`operation.ConnectionOperation`): minted
/// once, snapshotted once, never settled by a card. `seq` counts
/// every transition and refresh the way upstream's write counter
/// does; the snapshot fields render verbatim.
struct Operation {
    op_id: String,
    seq: u64,
    deadline_at: f64,
    targets: Vec<OpTarget>,
}

impl Operation {
    fn transition(&mut self, index: usize, to: &str) {
        self.targets[index].state = to.to_string();
        self.seq += 1;
    }

    fn refresh(&mut self) {
        self.seq += 1;
    }

    fn index_of(&self, name: &str) -> Option<usize> {
        self.targets.iter().position(|target| target.name == name)
    }
}

fn op_target_snapshot(target: &OpTarget, action: &str) -> Value {
    let mut row = json!({
        "name": target.name,
        "kind": "connector",
        "action": action,
        "state": target.state,
    });
    if let Value::Object(map) = &mut row {
        if let Some(alias) = target.alias.as_deref().filter(|text| !text.is_empty()) {
            map.insert("alias".to_string(), json!(alias));
        }
        if !target.detail.is_empty() {
            map.insert("detail".to_string(), json!(target.detail));
        }
        if let Some(url) = &target.connect_url {
            map.insert("connect_url".to_string(), json!(url));
        }
    }
    row
}

/// One account row's answer to "is this account already connected"
/// (`managed._alias_status` / `_status_by_slug` values).
struct AliasStatus {
    connected: bool,
    connection_id: Option<String>,
}

/// Port of `managed._no_card_result`: prepare the detached
/// operation, then render its snapshot with the top-level status
/// (`initiated` when any row waits on the user, else `settled`)
/// and the no-card note.
async fn no_card_result(
    gateway: &ConnectorGateway,
    request: &super::ConnectionRequest,
) -> Result<Value, String> {
    let action = action_word(request.action);
    if request.hosted.is_empty() {
        return Err(format!(
            "'{action}' requires 'connectors': the connector slugs to authorize \
             (e.g. [\"gmail\"]). Use action 'status' to list them."
        ));
    }
    let created_at = now_seconds();
    let mut operation = Operation {
        op_id: new_op_id(),
        seq: 0,
        deadline_at: created_at + OPERATION_LIFETIME_SECONDS,
        targets: request
            .hosted
            .iter()
            .map(|target| OpTarget {
                name: target.name.clone(),
                alias: target.alias.clone(),
                repair_id: None,
                connection_id: None,
                state: "pending".to_string(),
                detail: String::new(),
                connect_url: None,
            })
            .collect(),
    };
    prepare(gateway, &mut operation, request.action, request.force)
        .await
        .map_err(|error| gateway_failed(&error))?;
    let any_initiated = operation
        .targets
        .iter()
        .any(|target| target.state == "initiated");
    let mut note = NO_CARD_NOTE.to_string();
    if request
        .hosted
        .iter()
        .any(|target| target.alias.as_deref().is_some_and(|a| !a.is_empty()))
    {
        note.push_str(NO_CARD_NAMED_SUFFIX);
    }
    Ok(json!({
        "op_id": operation.op_id,
        "seq": operation.seq,
        "deadline_at": operation.deadline_at,
        "settled_at": Value::Null,
        "settled_by": Value::Null,
        "status": if any_initiated { "initiated" } else { "settled" },
        "targets": operation
            .targets
            .iter()
            .map(|target| op_target_snapshot(target, action))
            .collect::<Vec<_>>(),
        "note": note,
    }))
}

/// Port of `managed._prepare`: connect mints every name; reconnect
/// inspects status first — a forced call re-mints regardless, an
/// active account is skipped, and only the rest are repaired (by
/// existing account id when one is known). Neither path retries.
async fn prepare(
    gateway: &ConnectorGateway,
    operation: &mut Operation,
    action: ConnectionAction,
    force: bool,
) -> Result<(), String> {
    let names: Vec<String> = operation.targets.iter().map(|t| t.name.clone()).collect();
    if action == ConnectionAction::Connect {
        apply_mint(gateway, operation, &names, false, None).await?;
        mark_unknown_slugs(gateway, operation).await;
        return Ok(());
    }
    let named = alias_status(gateway, operation).await?;
    if force {
        let account = operation.targets.iter().find_map(|target| {
            named
                .as_ref()
                .and_then(|status| status.get(&target.name))
                .and_then(|status| status.connection_id.clone())
        });
        apply_mint(gateway, operation, &names, true, account).await?;
        mark_unknown_slugs(gateway, operation).await;
        return Ok(());
    }
    // Upstream reads status from the named account rows when the
    // call aliased one target, else from the connector-wide list.
    let has_named = named.is_some();
    let status = match named {
        Some(status) => status,
        None => status_by_slug(gateway).await?,
    };
    let mut repair: Vec<String> = Vec::new();
    for name in &names {
        let Some(index) = operation.index_of(name) else {
            continue;
        };
        let repair_by_id = operation.targets[index].repair_id.is_some()
            && !(has_named && status.contains_key(name));
        if repair_by_id {
            // A label-resolved repair id: this surface asked to
            // repair that one account, whatever the flag says.
            repair.push(name.clone());
        } else if status.get(name).is_some_and(|entry| entry.connected) {
            operation.transition(index, "initiated");
            operation.transition(index, "connected");
        } else {
            repair.push(name.clone());
        }
    }
    let account = repair
        .iter()
        .filter_map(|name| status.get(name))
        .find_map(|entry| entry.connection_id.clone());
    apply_mint(gateway, operation, &repair, true, account).await?;
    mark_unknown_slugs(gateway, operation).await;
    Ok(())
}

/// Port of `managed._status_by_slug`: the toolkit list by slug.
/// Only the connected flag is read; list rows carry no account id.
async fn status_by_slug(
    gateway: &ConnectorGateway,
) -> Result<HashMap<String, AliasStatus>, String> {
    let listed = gateway.list().await?;
    let mut status: HashMap<String, AliasStatus> = HashMap::new();
    for item in listed.as_array().cloned().unwrap_or_default() {
        if let Some(slug) = item.get("connector").and_then(Value::as_str) {
            status.insert(
                slug.to_lowercase(),
                AliasStatus {
                    connected: item
                        .get("connected")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    connection_id: None,
                },
            );
        }
    }
    Ok(status)
}

/// Port of `managed._alias_status`: per aliased target, the status
/// of its own account row. An unnamed account addressed by label
/// resolves to its id (`repair_id`) and drops its alias so the
/// repair mint addresses the account directly. A failed read
/// propagates: guessing "not connected" would re-login a healthy
/// account.
async fn alias_status(
    gateway: &ConnectorGateway,
    operation: &mut Operation,
) -> Result<Option<HashMap<String, AliasStatus>>, String> {
    if !operation
        .targets
        .iter()
        .any(|target| target.alias.as_deref().is_some_and(|a| !a.is_empty()))
    {
        return Ok(None);
    }
    let rows = gateway.accounts().await?;
    let row_values = rows.as_array().cloned().unwrap_or_default();
    let mut status: HashMap<String, AliasStatus> = HashMap::new();
    for target in &mut operation.targets {
        let Some(alias) = target.alias.clone().filter(|text| !text.is_empty()) else {
            continue;
        };
        let mine: Vec<&Value> = row_values
            .iter()
            .filter(|row| {
                row.get("connector").and_then(Value::as_str) == Some(target.name.as_str())
                    && row.get("disabled").and_then(Value::as_bool) != Some(true)
            })
            .collect();
        let mut row = mine
            .iter()
            .find(|row| row.get("alias").and_then(Value::as_str) == Some(alias.as_str()))
            .copied();
        if row.is_none() {
            row = mine
                .iter()
                .find(|row| {
                    !matches!(row.get("alias"), Some(Value::String(text)) if !text.is_empty())
                        && row.get("label").and_then(Value::as_str) == Some(alias.as_str())
                })
                .copied();
            if let Some(found) = row {
                target.alias = None;
                target.repair_id = found
                    .get("connectionId")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
        }
        let connected = row.is_some()
            && row.and_then(|found| found.get("status").and_then(Value::as_str)) == Some("active");
        status.insert(
            target.name.clone(),
            AliasStatus {
                connected,
                connection_id: row
                    .and_then(|found| found.get("connectionId").and_then(Value::as_str))
                    .map(str::to_string),
            },
        );
    }
    Ok(Some(status))
}

/// Port of `managed.mint`'s result application: one gateway call,
/// never retried, whose per-app answers move the rows — `active`
/// settles connected, `initiated` waits on the user with its HTTPS
/// link, `failed` carries the vendor's reason. A repair names the
/// existing account by id when known, else the one aliased
/// target's new alias.
async fn apply_mint(
    gateway: &ConnectorGateway,
    operation: &mut Operation,
    names: &[String],
    reinitiate: bool,
    connection_id: Option<String>,
) -> Result<(), String> {
    if names.is_empty() {
        return Ok(());
    }
    let named_index = operation.targets.iter().position(|target| {
        names.contains(&target.name) && target.alias.as_deref().is_some_and(|a| !a.is_empty())
    });
    let mut effective_id = connection_id;
    if reinitiate && effective_id.is_none() {
        effective_id = operation
            .targets
            .iter()
            .filter(|target| names.contains(&target.name))
            .find_map(|target| target.repair_id.clone())
            .or_else(|| {
                named_index.and_then(|index| operation.targets[index].connection_id.clone())
            });
    }
    let alias_arg = if effective_id.is_some() {
        None
    } else {
        named_index.and_then(|index| operation.targets[index].alias.clone())
    };
    let mut body = Map::new();
    body.insert(
        "connectors".to_string(),
        Value::Array(names.iter().cloned().map(Value::String).collect()),
    );
    body.insert("reinitiate".to_string(), json!(reinitiate));
    if let Some(alias) = alias_arg {
        body.insert("alias".to_string(), json!(alias));
    }
    if let Some(id) = effective_id {
        body.insert("connectionId".to_string(), json!(id));
    }
    let envelope = gateway.mint(Value::Object(body)).await?;
    for entry in envelope
        .get("results")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        let name = entry
            .get("connector")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_lowercase();
        let Some(index) = operation.index_of(&name) else {
            continue;
        };
        let status = entry.get("status").and_then(Value::as_str).unwrap_or("");
        let mut detail = entry
            .get("statusReason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if !matches!(status, "active" | "initiated") && detail.is_empty() {
            detail = entry
                .get("instruction")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
        }
        let minted_id = entry
            .get("connectionId")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string);
        match status {
            "active" => {
                operation.transition(index, "initiated");
                operation.targets[index].connection_id = minted_id;
                operation.transition(index, "connected");
            }
            "initiated" => {
                operation.targets[index].connection_id = minted_id;
                operation.targets[index].connect_url = https_connect_url(&entry);
                operation.targets[index].detail = detail;
                operation.transition(index, "initiated");
            }
            "failed" => {
                let already_failed = operation.targets[index].state == "failed";
                operation.targets[index].connect_url = None;
                operation.targets[index].detail = detail;
                if already_failed {
                    operation.refresh();
                } else {
                    operation.transition(index, "failed");
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The mint's connect link when it is HTTPS with a host; anything
/// else (a downgrade, a bare string) never reaches the model.
fn https_connect_url(entry: &Value) -> Option<String> {
    let url = entry.get("connectUrl").and_then(Value::as_str)?;
    let rest = url.strip_prefix("https://")?;
    let host = rest.split('/').next()?;
    if host.is_empty() || url.chars().any(char::is_whitespace) {
        return None;
    }
    Some(url.to_string())
}

/// Port of `managed._mark_unknown`: a failed row with no minted
/// account whose slug the gateway does not list gets the slug
/// guidance instead of the gateway's policy text. A failed list
/// keeps the original detail.
async fn mark_unknown_slugs(gateway: &ConnectorGateway, operation: &mut Operation) {
    let unminted: Vec<usize> = operation
        .targets
        .iter()
        .enumerate()
        .filter(|(_, target)| target.state == "failed" && target.connection_id.is_none())
        .map(|(index, _)| index)
        .collect();
    if unminted.is_empty() {
        return;
    }
    let Ok(listed) = gateway.list().await else {
        return;
    };
    let known: BTreeSet<String> = listed
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter_map(|item| item.get("connector").and_then(Value::as_str))
        .map(|slug| slug.to_lowercase())
        .collect();
    for index in unminted {
        let name = operation.targets[index].name.clone();
        if !known.contains(&name) {
            operation.targets[index].connect_url = None;
            operation.targets[index].detail = unknown_slug(&name, &known);
            operation.refresh();
        }
    }
}

fn now_seconds() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

/// Twelve hex chars, upstream's `uuid4().hex[:12]` shape. A
/// detached operation id only has to be unique per call in this
/// process; time, pid and a counter feed the hash.
fn new_op_id() -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    let mut hasher = DefaultHasher::new();
    std::process::id().hash(&mut hasher);
    nanos.hash(&mut hasher);
    count.hash(&mut hasher);
    format!("{:012x}", hasher.finish() & 0xFFFF_FFFF_FFFF)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use hermes_contracts::{ToolCall, ToolRegistry};
    use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport, MediaError};
    use serde_json::{Value, json};

    use super::*;
    use crate::connections::MANAGE_CONNECTIONS_NAME;
    use crate::registry::HermesToolRegistry;

    /// Recording fake transport with queued answers (the C2 fake):
    /// every request is logged, answers pop in order, and an empty
    /// queue is a transport error — so an unexpected mint fails the
    /// test instead of passing silently.
    struct FakeHttp {
        requests: Mutex<Vec<HttpRequest>>,
        queued: Mutex<VecDeque<Result<HttpResponse, MediaError>>>,
    }

    impl FakeHttp {
        fn new(queued: Vec<Result<HttpResponse, MediaError>>) -> Arc<Self> {
            Arc::new(Self {
                requests: Mutex::new(Vec::new()),
                queued: Mutex::new(queued.into()),
            })
        }

        fn ok(status: u16, body: Value) -> Result<HttpResponse, MediaError> {
            Ok(HttpResponse {
                status,
                headers: vec![("content-type".into(), "application/json".into())],
                body: serde_json::to_vec(&body).unwrap(),
            })
        }

        fn requests(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }

        fn posts(&self) -> Vec<HttpRequest> {
            self.requests()
                .into_iter()
                .filter(|req| req.method == "POST")
                .collect()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.queued.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
            })
        }
    }

    fn gateway_with(fake: Arc<FakeHttp>) -> Arc<ConnectorGateway> {
        Arc::new(
            ConnectorGateway::new(
                fake,
                "https://gateway.example.test".to_string(),
                "https://portal.example.test".to_string(),
                "test-bearer".to_string(),
            )
            .expect("test origins parse"),
        )
    }

    fn registry_with(fake: Arc<FakeHttp>) -> HermesToolRegistry {
        let registry = HermesToolRegistry::new();
        registry
            .register_manage_connections(gateway_with(fake))
            .expect("hosted registration succeeds");
        registry
    }

    async fn dispatch(registry: &HermesToolRegistry, arguments: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: MANAGE_CONNECTIONS_NAME.to_string(),
                arguments,
            })
            .await
            .expect("dispatch resolves")
    }

    fn error_text(result: &Value) -> &str {
        result["content"].as_str().expect("error content text")
    }

    fn json_body_of(req: &HttpRequest) -> &Value {
        match &req.body {
            HttpBody::Json(body) => body,
            other => panic!("expected a JSON body, got {other:?}"),
        }
    }

    fn list_item(connector: &str, connected: bool) -> Value {
        let connection_status: Value = if connected {
            json!("active")
        } else {
            Value::Null
        };
        json!({
            "connector": connector,
            "enabled": true,
            "connected": connected,
            "connectionStatus": connection_status,
        })
    }

    fn list_page(items: Vec<Value>) -> Value {
        json!({"items": items, "nextCursor": null})
    }

    fn account(
        connection_id: &str,
        connector: &str,
        status: &str,
        label: &str,
        alias: Option<&str>,
        active: bool,
        disabled: bool,
    ) -> Value {
        json!({
            "connectionId": connection_id,
            "connector": connector,
            "status": status,
            "label": label,
            "alias": alias,
            "active": active,
            "disabled": disabled,
            "createdAt": "2026-01-01T00:00:00Z",
            "updatedAt": "2026-01-02T00:00:00Z",
        })
    }

    fn accounts_page(rows: Vec<Value>) -> Value {
        json!({"accounts": rows})
    }

    const STATUS_HINT: &str = "connected=false means calls to that connector will return CONNECTION_REQUIRED. Use action 'connect' to start an authorization. 'accounts' lists each account by its name (alias) and the vendor's label; address an unnamed account by its label. A retired account was replaced by a reconnect and is kept only for the record.";

    #[tokio::test]
    async fn manage_connections_status_groups_accounts() {
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                list_page(vec![list_item("gmail", true), list_item("notion", false)]),
            ),
            FakeHttp::ok(
                200,
                accounts_page(vec![
                    account(
                        "conn-gmail-work",
                        "gmail",
                        "active",
                        "Work Gmail",
                        Some("work"),
                        true,
                        false,
                    ),
                    account(
                        "conn-gmail-old",
                        "gmail",
                        "failed",
                        "Personal Gmail",
                        None,
                        false,
                        true,
                    ),
                ]),
            ),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(&registry, json!({"action": "status"})).await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["hint"], json!(STATUS_HINT));
        assert!(result.get("unknown").is_none(), "{result}");
        let connectors = result["connectors"].as_array().expect("connectors array");
        assert_eq!(connectors.len(), 2);
        assert_eq!(connectors[0]["connector"], json!("gmail"));
        assert_eq!(connectors[0]["connected"], json!(true));
        assert_eq!(
            connectors[0]["accounts"],
            json!([
                {"alias": "work", "label": "Work Gmail", "status": "active", "active": true},
                {"alias": null, "label": "Personal Gmail", "status": "failed", "active": false, "retired": true},
            ])
        );
        assert_eq!(connectors[1]["connector"], json!("notion"));
        assert_eq!(connectors[1]["accounts"], json!([]));
        // Connection ids stay server-side: they never reach the model.
        let rendered = result.to_string();
        assert!(!rendered.contains("conn-gmail-work"), "{rendered}");
        assert!(!rendered.contains("conn-gmail-old"), "{rendered}");
        assert!(!rendered.contains("connectionId"), "{rendered}");
        assert!(!rendered.contains("test-bearer"), "{rendered}");

        // Slug filters narrow the list; unknown slugs are named with
        // the closest listed slug (or the status pointer), and no
        // other connector leaks through.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                list_page(vec![
                    list_item("gmail", true),
                    list_item("notion", false),
                    list_item("granola_mcp", false),
                ]),
            ),
            FakeHttp::ok(200, accounts_page(vec![])),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({"action": "status", "connectors": ["gmail", "granola", "missing"]}),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        let connectors = result["connectors"].as_array().expect("connectors array");
        assert_eq!(connectors.len(), 1);
        assert_eq!(connectors[0]["connector"], json!("gmail"));
        assert_eq!(
            result["unknown"],
            json!({
                "granola": "'granola' is not a connector slug; use granola_mcp",
                "missing": "'missing' is not a connector slug; manage_connections status lists them",
            })
        );

        // A failed account lookup keeps the connector status: the
        // list alone still answers, with no accounts key attached.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, list_page(vec![list_item("gmail", true)])),
            FakeHttp::ok(503, json!({"error": "down"})),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(&registry, json!({"action": "status"})).await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        let connectors = result["connectors"].as_array().expect("connectors array");
        assert_eq!(connectors.len(), 1);
        assert_eq!(connectors[0]["connector"], json!("gmail"));
        assert!(
            connectors[0].get("accounts").is_none(),
            "accounts must be absent on lookup failure: {result}"
        );
        assert!(!result.to_string().contains("down"), "{result}");
    }

    #[tokio::test]
    async fn reconnect_active_skips_mint_unless_forced() {
        // Active and unforced: the status read settles the row as
        // connected and no mint is spent (the fake queue holds no
        // mint answer, so a mint would fail the call outright).
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            list_page(vec![list_item("gmail", true)]),
        )]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({"action": "reconnect", "connectors": ["gmail"]}),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["targets"][0]["state"], json!("connected"));
        assert_eq!(fake.posts().len(), 0, "active reconnect must not mint");

        // Forced: the same active connector is re-minted with
        // reinitiate, exactly once.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{
                    "connector": "gmail",
                    "status": "initiated",
                    "connectUrl": "https://connect.example.test/gmail",
                    "connectionId": "conn-gmail-new",
                }],
                "summary": {"total": 1, "active": 0, "initiated": 1, "failed": 0},
            }),
        )]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({"action": "reconnect", "connectors": ["gmail"], "force": true}),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["targets"][0]["state"], json!("initiated"));
        let posts = fake.posts();
        assert_eq!(posts.len(), 1);
        let sent = json_body_of(&posts[0]);
        assert_eq!(sent["connectors"], json!(["gmail"]));
        assert_eq!(sent["reinitiate"], json!(true));

        // Inactive named account: its own row decides (not the
        // connector-wide flag), and the repair mint names the
        // existing account by connectionId, never by alias.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                accounts_page(vec![account(
                    "conn-gmail-work",
                    "gmail",
                    "failed",
                    "Work Gmail",
                    Some("work"),
                    false,
                    false,
                )]),
            ),
            FakeHttp::ok(
                200,
                json!({
                    "results": [{
                        "connector": "gmail",
                        "status": "initiated",
                        "connectUrl": "https://connect.example.test/gmail-repair",
                        "connectionId": "conn-gmail-work",
                    }],
                    "summary": {"total": 1, "active": 0, "initiated": 1, "failed": 0},
                }),
            ),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "reconnect",
                "connectors": [{"name": "gmail", "alias": "work"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["targets"][0]["state"], json!("initiated"));
        let posts = fake.posts();
        assert_eq!(posts.len(), 1);
        let sent = json_body_of(&posts[0]);
        assert_eq!(sent["reinitiate"], json!(true));
        assert_eq!(sent["connectionId"], json!("conn-gmail-work"));
        assert!(sent.get("alias").is_none(), "repair names the id: {sent}");
    }

    fn gmail_accounts() -> Vec<Value> {
        vec![
            account(
                "conn-a",
                "gmail",
                "active",
                "Work Gmail",
                Some("work"),
                true,
                false,
            ),
            account(
                "conn-b",
                "gmail",
                "active",
                "Personal Gmail",
                None,
                true,
                false,
            ),
            account(
                "conn-c",
                "gmail",
                "active",
                "Job Gmail",
                Some("job"),
                false,
                false,
            ),
            account(
                "conn-n",
                "notion",
                "active",
                "Notion HQ",
                Some("hq"),
                true,
                false,
            ),
        ]
    }

    #[tokio::test]
    async fn rename_resolves_alias_then_unnamed_label() {
        // Exact alias first: only that account's id is renamed.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, accounts_page(gmail_accounts())),
            FakeHttp::ok(
                200,
                account(
                    "conn-a",
                    "gmail",
                    "active",
                    "Work Gmail",
                    Some("office"),
                    true,
                    false,
                ),
            ),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "rename",
                "connectors": [{"name": "gmail", "alias": "work", "to": "office"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(
            result["renamed"],
            json!({"connector": "gmail", "alias": "office", "label": "Work Gmail"})
        );
        assert_eq!(
            result["notice"],
            json!("Tell the user their gmail account 'work' is now called 'office'.")
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].method, "PATCH");
        assert!(
            requests[1]
                .url
                .ends_with("/api/v1/connectors/accounts/conn-a"),
            "{}",
            requests[1].url
        );
        assert!(!result.to_string().contains("conn-a"), "{result}");

        // An unnamed account is addressed by its vendor label.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, accounts_page(gmail_accounts())),
            FakeHttp::ok(
                200,
                account(
                    "conn-b",
                    "gmail",
                    "active",
                    "Personal Gmail",
                    Some("personal"),
                    true,
                    false,
                ),
            ),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "rename",
                "connectors": [{"name": "gmail", "alias": "Personal Gmail", "to": "personal"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["renamed"]["alias"], json!("personal"));
        assert_eq!(
            result["notice"],
            json!("Tell the user their gmail account 'Personal Gmail' is now called 'personal'.")
        );
        let requests = fake.requests();
        assert!(
            requests[1]
                .url
                .ends_with("/api/v1/connectors/accounts/conn-b"),
            "{}",
            requests[1].url
        );

        // The portal's alias conflict keeps upstream's exact words.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, accounts_page(gmail_accounts())),
            FakeHttp::ok(409, json!({"error": "conflict"})),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "rename",
                "connectors": [{"name": "gmail", "alias": "work", "to": "job"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(true), "{result}");
        assert_eq!(
            error_text(&result),
            "The name 'job' is already used by another gmail account. Pick another name."
        );

        // No match lists the connector's account names, sorted.
        let fake = FakeHttp::new(vec![FakeHttp::ok(200, accounts_page(gmail_accounts()))]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "rename",
                "connectors": [{"name": "gmail", "alias": "nope", "to": "office"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(true), "{result}");
        assert_eq!(
            error_text(&result),
            "No gmail account is called 'nope'. Its accounts are: Personal Gmail, job, work."
        );

        // A matched account gone by rename time keeps its own words.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, accounts_page(gmail_accounts())),
            FakeHttp::ok(404, json!({"error": "not_found"})),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "rename",
                "connectors": [{"name": "gmail", "alias": "work", "to": "office"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(true), "{result}");
        assert_eq!(
            error_text(&result),
            "That gmail account no longer exists. Use action status to list accounts."
        );
    }

    #[tokio::test]
    async fn no_card_result_omits_connection_ids() {
        // One mint, three outcomes: active settles connected,
        // initiated carries the only link, failed carries the
        // vendor's reason — and no connection id or bearer anywhere.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                json!({
                    "results": [
                        {"connector": "gmail", "status": "active", "connectionId": "conn-gmail-secret"},
                        {"connector": "notion", "status": "initiated",
                         "connectUrl": "https://connect.example.test/notion?state=x",
                         "connectionId": "conn-notion-secret"},
                        {"connector": "linear", "status": "failed",
                         "statusReason": "not allowed by your organization's policy"},
                    ],
                    "summary": {"total": 3, "active": 1, "initiated": 1, "failed": 1},
                }),
            ),
            // The unknown-slug check re-lists; every slug is known.
            FakeHttp::ok(
                200,
                list_page(vec![
                    list_item("gmail", true),
                    list_item("notion", false),
                    list_item("linear", false),
                ]),
            ),
        ]);
        let registry = registry_with(fake.clone());
        let before = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_secs_f64();
        let result = dispatch(
            &registry,
            json!({"action": "connect", "connectors": ["gmail", "notion", "linear"]}),
        )
        .await;
        let after = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_secs_f64();
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["status"], json!("initiated"));
        let targets = result["targets"].as_array().expect("targets array");
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[0]["name"], json!("gmail"));
        assert_eq!(targets[0]["kind"], json!("connector"));
        assert_eq!(targets[0]["action"], json!("connect"));
        assert_eq!(targets[0]["state"], json!("connected"));
        assert!(targets[0].get("connect_url").is_none(), "{result}");
        assert_eq!(targets[1]["state"], json!("initiated"));
        assert_eq!(
            targets[1]["connect_url"],
            json!("https://connect.example.test/notion?state=x")
        );
        assert_eq!(targets[2]["state"], json!("failed"));
        assert_eq!(
            targets[2]["detail"],
            json!("not allowed by your organization's policy")
        );
        assert!(targets[2].get("connect_url").is_none(), "{result}");
        // Operation snapshot fields survive: id, write counter (2 for
        // the active row's pair of transitions, 1 each for the
        // others), the 600-second deadline, and the unset settle.
        let op_id = result["op_id"].as_str().expect("op_id string");
        assert_eq!(op_id.len(), 12, "{op_id}");
        assert!(op_id.chars().all(|c| c.is_ascii_hexdigit()), "{op_id}");
        assert_eq!(result["seq"], json!(4), "{result}");
        let deadline = result["deadline_at"].as_f64().expect("deadline_at number");
        assert!(
            deadline >= before + 600.0 - 1.0 && deadline <= after + 600.0 + 1.0,
            "deadline {deadline} outside the 600s window"
        );
        assert_eq!(result["settled_at"], Value::Null);
        assert_eq!(result["settled_by"], Value::Null);
        assert_eq!(
            result["note"],
            json!(
                "Show each connect_url to the user; they open it in a browser to authorize. Ask them to tell you when they are done, then check with action 'status'. Do not call connect again for the same app."
            )
        );
        let rendered = result.to_string();
        for leaked in [
            "conn-gmail-secret",
            "conn-notion-secret",
            "connectionId",
            "test-bearer",
        ] {
            assert!(!rendered.contains(leaked), "{leaked} leaked: {rendered}");
        }
        // Exactly one mint, never retried, attributed to the tool.
        let posts = fake.posts();
        assert_eq!(posts.len(), 1);
        let sent = json_body_of(&posts[0]);
        assert_eq!(sent["connectors"], json!(["gmail", "notion", "linear"]));
        assert_eq!(sent["reinitiate"], json!(false));
        assert_eq!(sent["initiator"], json!("agent_tool"));

        // A named account adds upstream's rename sentence to the note.
        let fake = FakeHttp::new(vec![FakeHttp::ok(
            200,
            json!({
                "results": [{
                    "connector": "gmail",
                    "status": "initiated",
                    "connectUrl": "https://connect.example.test/gmail-work",
                    "connectionId": "conn-gmail-work",
                }],
                "summary": {"total": 1, "active": 0, "initiated": 1, "failed": 0},
            }),
        )]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({
                "action": "connect",
                "connectors": [{"name": "gmail", "alias": "work"}],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["targets"][0]["alias"], json!("work"));
        let note = result["note"].as_str().expect("note string");
        assert!(
            note.ends_with(
                " You named this account: tell the user its name and that they can rename it."
            ),
            "{note}"
        );
        let posts = fake.posts();
        assert_eq!(json_body_of(&posts[0])["alias"], json!("work"));

        // An unknown slug fails its row with the slug guidance,
        // after the gateway's own refusal is replaced upstream-style.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(
                200,
                json!({
                    "results": [{
                        "connector": "granola",
                        "status": "failed",
                        "statusReason": "not allowed",
                    }],
                    "summary": {"total": 1, "active": 0, "initiated": 0, "failed": 1},
                }),
            ),
            FakeHttp::ok(200, list_page(vec![list_item("granola_mcp", false)])),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(
            &registry,
            json!({"action": "connect", "connectors": ["granola"]}),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(result["status"], json!("settled"));
        assert_eq!(result["targets"][0]["state"], json!("failed"));
        assert_eq!(
            result["targets"][0]["detail"],
            json!("'granola' is not a connector slug; use granola_mcp")
        );
    }

    #[tokio::test]
    async fn hosted_scope_recheck_and_mcp_unavailable() {
        // A scope that stopped holding refuses hosted actions with
        // upstream's session error before any gateway traffic.
        let fake = FakeHttp::new(vec![]);
        let registry = HermesToolRegistry::new();
        registry
            .register_manage_connections_with_scope(gateway_with(fake.clone()), Arc::new(|| false))
            .expect("scoped registration succeeds");
        let result = dispatch(&registry, json!({"action": "status"})).await;
        assert_eq!(result["is_error"], Value::Bool(true), "{result}");
        assert_eq!(
            error_text(&result),
            "Connectors are not available in this session."
        );
        assert_eq!(fake.requests().len(), 0);

        // MCP actions name their missing backend until C5 wires it.
        let fake = FakeHttp::new(vec![]);
        let registry = registry_with(fake.clone());
        for action in ["enable", "authorize"] {
            let result = dispatch(
                &registry,
                json!({
                    "action": action,
                    "connectors": [{"name": "linear", "mcp": true}],
                }),
            )
            .await;
            assert_eq!(result["is_error"], Value::Bool(true), "{result}");
            let text = error_text(&result).to_string();
            assert!(text.contains("linear"), "{text}");
            assert!(text.contains("not available"), "{text}");
        }
        assert_eq!(fake.requests().len(), 0);

        // Display without a card surface is the status list plus
        // upstream's off-desktop note.
        let fake = FakeHttp::new(vec![
            FakeHttp::ok(200, list_page(vec![list_item("gmail", true)])),
            FakeHttp::ok(200, accounts_page(vec![])),
        ]);
        let registry = registry_with(fake.clone());
        let result = dispatch(&registry, json!({"action": "display"})).await;
        assert_eq!(result["is_error"], Value::Bool(false), "{result}");
        let result = result["content"].clone();
        assert_eq!(
            result["note"],
            json!(
                "The connector card shows only in the Hermes desktop app. Tell the user to connect apps from the desktop app or the portal."
            )
        );
        assert_eq!(result["connectors"][0]["connector"], json!("gmail"));
    }
}
