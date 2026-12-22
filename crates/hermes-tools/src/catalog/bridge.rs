//! Tool-search bridge wire results (Python `tools/deferral.py`
//! `dispatch_tool_search` / `dispatch_tool_describe`): the read-only
//! `tool_search` and `tool_describe` halves of the deferred-tool
//! bridge, evaluated against a caller-provided scoped catalog.

use std::collections::BTreeMap;
use std::sync::Arc;

use hermes_contracts::{ContractsError, ContractsResult, ToolCall, ToolRegistry, ToolSpec};
use serde_json::Value;

use super::{
    BRIDGE_TOOL_NAMES, CatalogEntry, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME, ToolSearchConfig,
    bridge_tool_schemas, build_catalog, clamped_int, listing_group_label, search_catalog, tokenize,
};
use crate::connections::gateway::ConnectorGateway;
use crate::connections::hosted::ConnectorScope;
use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

/// Bounds on one bridge call (Python `_MAX_QUERIES_PER_CALL` /
/// `_MAX_DESCRIBE_NAMES_PER_CALL`): search is capped at the gateway's
/// own limit, describe at a round ten names.
const MAX_QUERIES_PER_CALL: usize = 7;
const MAX_DESCRIBE_NAMES_PER_CALL: usize = 10;
/// Record descriptions clip at this many Unicode characters
/// (Python `_clip_description` cap).
const DESCRIPTION_CLIP_CHARS: usize = 500;
/// `required` field names carried on a shared search record.
const REQUIRED_MAX_FIELDS: usize = 32;
/// Per-field length cap on a shared record's `required` names.
const REQUIRED_NAME_MAX_CHARS: usize = 64;

/// Python `str(item or "")` for the scalar shapes a bridge argument
/// item can take, trimmed by the caller: falsy scalars (`false`, `0`,
/// null) and non-scalars (arrays, objects) yield no text.
fn item_text(item: &Value) -> Option<String> {
    match item {
        Value::String(text) => Some(text.clone()),
        Value::Bool(true) => Some("True".to_string()),
        Value::Number(number) if number.as_f64() != Some(0.0) => Some(number.to_string()),
        _ => None,
    }
}

/// Read a list-of-strings bridge argument (Python `_string_list_arg`):
/// a bare string is a one-item list; items are trimmed, blanks
/// dropped, and `names` deduped in first-seen order.
fn string_list_arg(
    args: &Value,
    key: &str,
    dedupe: bool,
    max_items: usize,
    retry_hint: &str,
) -> Result<Vec<String>, String> {
    let items: Vec<Value> = match args.get(key) {
        Some(Value::String(text)) => vec![Value::String(text.clone())],
        Some(Value::Array(items)) => items.clone(),
        _ => return Err(format!("{key} is required and must be an array of strings")),
    };
    let mut out: Vec<String> = Vec::new();
    for item in &items {
        let Some(text) = item_text(item) else {
            continue;
        };
        let text = text.trim().to_string();
        if !text.is_empty() && (!dedupe || !out.contains(&text)) {
            out.push(text);
        }
    }
    if out.is_empty() {
        return Err(format!(
            "{key} is required and must contain at least one non-empty string"
        ));
    }
    if out.len() > max_items {
        return Err(format!(
            "too many {key}: {} > max {max_items}. {retry_hint}",
            out.len()
        ));
    }
    Ok(out)
}

/// Cap a record description, marking the cut with an ellipsis
/// (Python `_clip_description`).
fn clip_description(text: &str) -> String {
    if text.chars().count() <= DESCRIPTION_CLIP_CHARS {
        text.to_string()
    } else {
        let clipped: String = text.chars().take(DESCRIPTION_CLIP_CHARS).collect();
        format!("{clipped}…")
    }
}

/// The `required` names on a catalog entry's schema, filtered to
/// strings, each clipped, capped at [`REQUIRED_MAX_FIELDS`]
/// (Python `_shared_tool_record`).
fn record_required(entry: &CatalogEntry) -> Vec<Value> {
    let required = entry
        .schema
        .get("function")
        .and_then(|function| function.get("parameters"))
        .and_then(|parameters| parameters.get("required"));
    let Some(items) = required.and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(Value::as_str)
        .take(REQUIRED_MAX_FIELDS)
        .map(|name| {
            let clipped: String = name.chars().take(REQUIRED_NAME_MAX_CHARS).collect();
            Value::String(clipped)
        })
        .collect()
}

/// One shared record for the search `tools` map (Python
/// `_shared_tool_record`): per-query groups carry names only.
fn shared_tool_record(entry: &CatalogEntry) -> Value {
    serde_json::json!({
        "source": entry.source,
        "source_name": entry.source_name,
        "description": clip_description(&entry.description),
        "required": record_required(entry),
    })
}

/// Deterministic per-source tool counts for a search miss, sorted by
/// label (Python `_available_source_summary` over the local catalog;
/// hidden declared sources do not exist in this port).
fn available_sources(scoped: &[CatalogEntry]) -> Vec<Value> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for entry in scoped {
        *counts
            .entry(listing_group_label(&entry.source_name))
            .or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(name, tool_count)| serde_json::json!({"name": name, "tool_count": tool_count}))
        .collect()
}

/// `tool_search` over the scoped catalog (Python
/// `dispatch_tool_search`, local tools only).
fn dispatch_search(
    args: &Value,
    scoped: &[CatalogEntry],
    cfg: &ToolSearchConfig,
) -> Result<Value, String> {
    let queries = string_list_arg(
        args,
        "queries",
        false,
        MAX_QUERIES_PER_CALL,
        "Retry with fewer, more targeted queries.",
    )?;
    let limit = clamped_int(
        args.get("limit"),
        cfg.search_default_limit(),
        1,
        cfg.max_search_limit(),
    );
    let available = available_sources(scoped);
    let mut tools_map = serde_json::Map::new();
    let mut results: Vec<Value> = Vec::with_capacity(queries.len());
    for query in &queries {
        let hits = search_catalog(scoped, query, limit);
        for hit in &hits {
            tools_map
                .entry(hit.name.clone())
                .or_insert_with(|| shared_tool_record(hit));
        }
        let matches: Vec<Value> = hits
            .iter()
            .map(|hit| Value::String(hit.name.clone()))
            .collect();
        let mut group = serde_json::Map::new();
        group.insert("query".to_string(), Value::String(query.clone()));
        group.insert("matches".to_string(), Value::Array(matches.clone()));
        if matches.is_empty() && !available.is_empty() {
            group.insert(
                "available_sources".to_string(),
                Value::Array(available.clone()),
            );
            group.insert(
                "hint".to_string(),
                Value::String(
                    "This query returned no lexical matches, but the sources above \
                     are connected and their tools remain available. Retry \
                     tool_search with the service name plus a concrete action or \
                     object before concluding the capability is unavailable."
                        .to_string(),
                ),
            );
        }
        results.push(Value::Object(group));
    }
    Ok(serde_json::json!({
        "queries": queries,
        "total_available": scoped.len(),
        "results": results,
        "tools": tools_map,
    }))
}

/// `tool_describe` over the scoped catalog (Python
/// `dispatch_tool_describe`, local tools only): absent names are
/// `not_found`; the scope holds catalogue entries only, so no global
/// registry is consulted to explain them.
fn dispatch_describe(args: &Value, scoped: &[CatalogEntry]) -> Result<Value, String> {
    let names = string_list_arg(
        args,
        "names",
        true,
        MAX_DESCRIBE_NAMES_PER_CALL,
        "Retry with fewer names per call.",
    )?;
    let mut tools = serde_json::Map::new();
    let mut not_found: Vec<Value> = Vec::new();
    for name in &names {
        match scoped.iter().find(|entry| entry.name == *name) {
            Some(entry) => {
                let parameters = entry
                    .schema
                    .get("function")
                    .and_then(|function| function.get("parameters"))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                tools.insert(
                    name.clone(),
                    serde_json::json!({
                        "description": entry.description,
                        "parameters": parameters,
                    }),
                );
            }
            None => not_found.push(Value::String(name.clone())),
        }
    }
    let mut result = serde_json::Map::new();
    result.insert("tools".to_string(), Value::Object(tools));
    if !not_found.is_empty() {
        result.insert("not_found".to_string(), Value::Array(not_found));
        result.insert(
            "hint".to_string(),
            Value::String(
                "Names in not_found are not currently available. Re-run tool_search to refresh."
                    .to_string(),
            ),
        );
    }
    Ok(Value::Object(result))
}

/// Evaluate a bridge read call (`tool_search` / `tool_describe`)
/// against `scoped`. Returns `None` for any other tool name so the
/// caller can fall through to ordinary dispatch. Validation failures
/// are `Err` with the Python error text; the registered handler
/// envelopes them as `{error}` payloads.
pub fn read_tool_bridge(
    name: &str,
    args: &Value,
    scoped: &[CatalogEntry],
    cfg: &ToolSearchConfig,
) -> Option<Result<Value, String>> {
    match name {
        TOOL_SEARCH_NAME => Some(dispatch_search(args, scoped, cfg)),
        TOOL_DESCRIBE_NAME => Some(dispatch_describe(args, scoped)),
        _ => None,
    }
}

/// Extract a bridge `name` field (Python `str(raw.get("name") or
/// "")`, trimmed): strings verbatim, other truthy scalars
/// stringified, everything else blank.
fn call_name(raw: Option<&Value>) -> String {
    raw.and_then(item_text)
        .map(|text| text.trim().to_string())
        .unwrap_or_default()
}

/// Normalize `tool_call` arguments into `(name, arguments)` entries
/// (Python `normalize_tool_call_entries`): the advertised batch
/// shape, a singleton object or JSON string batch, and the legacy
/// single `name`/`arguments` shape. Missing or blank arguments spell
/// `{}`. Bridge names are refused here so a bridge can never pass
/// through itself.
fn normalize_tool_call_entries(args: &Value) -> Result<Vec<(String, Value)>, String> {
    let raw_calls: Value = match args.get("calls") {
        // Legacy single shape: one call is a batch of one.
        None | Some(Value::Null) => {
            if call_name(args.get("name")).is_empty() {
                return Err(
                    "tool_call requires 'calls' (an array of {name, arguments})".to_string()
                );
            }
            serde_json::json!([{
                "name": args.get("name").cloned().unwrap_or(Value::Null),
                "arguments": args.get("arguments").cloned().unwrap_or(Value::Null),
            }])
        }
        Some(Value::String(text)) => serde_json::from_str(text)
            .map_err(|error| format!("tool_call 'calls' is not valid JSON: {error}"))?,
        Some(raw) => raw.clone(),
    };
    let items: Vec<Value> = match raw_calls {
        Value::Array(items) => items,
        single @ Value::Object(_) => vec![single],
        _ => {
            return Err(
                "tool_call 'calls' must be a non-empty array of {name, arguments}".to_string(),
            );
        }
    };
    if items.is_empty() {
        return Err("tool_call 'calls' must be a non-empty array of {name, arguments}".to_string());
    }
    let mut entries = Vec::with_capacity(items.len());
    for (position, raw) in items.iter().enumerate() {
        let Some(entry) = raw.as_object() else {
            return Err(format!(
                "tool_call calls[{position}] must be an object with 'name' and 'arguments'"
            ));
        };
        let name = call_name(entry.get("name"));
        if name.is_empty() {
            return Err(format!("tool_call calls[{position}] requires a 'name'"));
        }
        if BRIDGE_TOOL_NAMES.contains(&name.as_str()) {
            return Err(format!(
                "tool_call cannot invoke '{name}' (it is itself a bridge tool)"
            ));
        }
        let arguments: Value = match entry.get("arguments") {
            None | Some(Value::Null) => serde_json::json!({}),
            Some(Value::String(text)) if text.trim().is_empty() => serde_json::json!({}),
            Some(Value::String(text)) => serde_json::from_str(text).map_err(|error| {
                format!("tool_call calls[{position}].arguments is not valid JSON: {error}")
            })?,
            Some(arguments) => arguments.clone(),
        };
        if !arguments.is_object() {
            return Err(format!(
                "tool_call calls[{position}].arguments must be an object"
            ));
        }
        entries.push((name, arguments));
    }
    Ok(entries)
}

/// Resolve a `tool_call` invocation into the nested calls to dispatch,
/// in order (Python `normalize_tool_call_entries` plus the
/// session-membership check from `_dispatch_bridge_tool`). Every entry
/// is validated structurally — and against the exact scoped names —
/// before anything is returned, so the caller never dispatches a
/// partial batch. Unlike Python's single-local-entry resolution there
/// is no connector batch yet (C4); independent entries dispatch in
/// order through the caller's registry.
pub fn resolve_tool_bridge_calls(
    args: &Value,
    scoped: &[CatalogEntry],
) -> Result<Vec<ToolCall>, String> {
    let mut calls = Vec::new();
    for (name, arguments) in normalize_tool_call_entries(args)? {
        if !scoped.iter().any(|entry| entry.name == name) {
            return Err(format!(
                "'{name}' is not available in this session. \
                 Use tool_search to find tools you can call."
            ));
        }
        calls.push(ToolCall { name, arguments });
    }
    Ok(calls)
}

/// One registered read handler bound to `name`, the scoped snapshot,
/// and the settings. Errors surface as `{error}` payloads, the shape
/// the registry dispatcher envelopes as `is_error`.
fn bridge_handler(
    name: &'static str,
    scoped: Arc<[CatalogEntry]>,
    cfg: ToolSearchConfig,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let scoped = scoped.clone();
        let cfg = cfg.clone();
        async move {
            match read_tool_bridge(name, &args, &scoped, &cfg) {
                Some(Ok(payload)) => Ok(payload),
                Some(Err(error)) => Err(serde_json::json!({"error": error})),
                None => Err(serde_json::json!({
                    "error": format!("{name} is not a read bridge tool"),
                })),
            }
        }
    })
}

/// Convert one bridge definition value to its registry [`ToolSpec`].
fn spec_from_definition(definition: &Value, fallback_name: &str) -> ToolSpec {
    let function = definition.get("function");
    ToolSpec {
        name: function
            .and_then(|block| block.get("name"))
            .and_then(Value::as_str)
            .unwrap_or(fallback_name)
            .to_string(),
        description: function
            .and_then(|block| block.get("description"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        parameters: function
            .and_then(|block| block.get("parameters"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({})),
    }
}

/// Register `tool_search` and `tool_describe` as read-only,
/// parallel-safe handlers over the provided scoped catalog. Both
/// names are checked before either registers, so a pre-existing
/// bridge tool refuses the pair instead of half-wiring it.
/// `tool_call` deliberately stays unregistered here: it runs only
/// through the policy-wrapped agent path (B3).
pub fn register_tool_search(
    registry: &HermesToolRegistry,
    scoped: Arc<[CatalogEntry]>,
    cfg: ToolSearchConfig,
) -> ContractsResult<()> {
    for name in [TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME] {
        if registry.describe(name).is_some() {
            return Err(ContractsError::InvalidInput(format!(
                "tool '{name}' is already registered; duplicate registration refused"
            )));
        }
    }
    let definitions = bridge_tool_schemas(scoped.len(), None, "none");
    for (definition, name) in definitions
        .iter()
        .take(2)
        .zip([TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME])
    {
        registry.register_with_handler_opts(
            spec_from_definition(definition, name),
            bridge_handler(name, scoped.clone(), cfg.clone()),
            RegistrationOptions {
                parallel_safe: true,
            },
        )?;
    }
    Ok(())
}

/// Prefix of every model-facing hosted connector tool name
/// (upstream `gateway/names.py`).
const CONNECTOR_NAME_PREFIX: &str = "connectors__";
/// Leg failure kinds (upstream `gateway/bridge.py`): the search
/// and describe legs report one of these instead of failing the
/// local bridge call.
const FAILURE_NOT_SET_UP: &str = "not_set_up";
const FAILURE_SIGN_IN_EXPIRED: &str = "sign_in_expired";
const FAILURE_UNREACHABLE: &str = "unreachable";
const NOT_SET_UP_MESSAGE: &str = "Hosted connectors are not set up \
    for this user yet. Call manage_connections to connect the app \
    first; that sets them up.";
/// Exact upstream session-unavailable error (`managed.run_managed_action`).
const SESSION_UNAVAILABLE: &str = "Connectors are not available in this session.";
/// Connector result data-use requirements the gateway may name
/// (upstream `DataUseRequirement`).
const KNOWN_DATA_USE: [&str; 2] = ["no_training", "zero_retention"];
/// Expired-connection hint for the link surface (upstream
/// `gateway/errors.py`).
const EXPIRED_LINK_HINT: &str =
    "The connection expired. Show the user the connect_url to reconnect, then retry the call.";

/// Whether a connector execute result's data-use requirements
/// may reach the transcript: every requirement must be a known
/// one and the provider policy must assert each. Unknown or
/// unsatisfied means the payload is withheld upstream of the
/// transcript.
pub type ConnectorDataUsePolicy = Arc<dyn Fn(&[String]) -> bool + Send + Sync>;

fn data_use_satisfied(policy: &ConnectorDataUsePolicy, requires: &[String]) -> bool {
    requires
        .iter()
        .all(|require| KNOWN_DATA_USE.contains(&require.as_str()))
        && policy(requires)
}

/// Prefix match only; malformed names are rejected by the parser
/// (upstream `is_connector_name`).
fn is_connector_name(name: &str) -> bool {
    name.starts_with(CONNECTOR_NAME_PREFIX)
}

/// Split a composed connector name with a bounded `__` split so
/// tool slugs keep internal underscores (upstream
/// `parse_connector_name`): `(connector, tool)`.
fn parse_connector_name(name: &str) -> Option<(&str, &str)> {
    let mut parts = name.splitn(3, "__");
    let prefix = parts.next()?;
    let connector = parts.next()?;
    let tool = parts.next()?;
    if prefix != "connectors" || connector.is_empty() || tool.is_empty() {
        return None;
    }
    Some((connector, tool))
}

/// Compose the model-facing name for a vendor slug, stripping the
/// conventional `{CONNECTOR}_` prefix first so both spellings land
/// on one name (upstream `format_connector_name`).
fn format_connector_name(connector: &str, tool: &str) -> String {
    let prefix = format!("{}_", connector.to_uppercase());
    let tool = tool.strip_prefix(&prefix).unwrap_or(tool);
    format!("{CONNECTOR_NAME_PREFIX}{connector}__{tool}")
}

/// Vendor slug spellings to try, conventional prefix first
/// (upstream `vendor_slug_candidates`).
fn vendor_slug_candidates(connector: &str, tool: &str) -> [String; 2] {
    [
        format!("{}_{}", connector.to_uppercase(), tool),
        tool.to_string(),
    ]
}

/// The tool's parameters as the model sees them (upstream
/// `gateway/files.py` `model_parameters`): a non-object schema
/// reads as no parameters, and file-uploadable inputs present as
/// path strings. Staging the file itself is C4b; nothing here
/// records or touches local files.
fn model_parameters(input_schema: &Value) -> Value {
    if !input_schema.is_object() {
        return serde_json::json!({});
    }
    as_model_schema(input_schema)
}

fn as_model_schema(node: &Value) -> Value {
    match node {
        Value::Array(items) => Value::Array(items.iter().map(as_model_schema).collect()),
        Value::Object(map) => {
            if map.get("file_uploadable") == Some(&Value::Bool(true)) {
                let description = map.get("description").and_then(Value::as_str).unwrap_or("");
                let note = format!("{description} Pass a local file path.");
                return serde_json::json!({
                    "type": "string",
                    "description": note.trim(),
                });
            }
            Value::Object(
                map.iter()
                    .map(|(key, value)| (key.clone(), as_model_schema(value)))
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

/// One validated remote catalog entry (upstream
/// `_connector_entry` in `tools/connectors/search.py`), with the
/// gateway's connector label as its source group.
fn connector_entry(
    name: String,
    connector_label: &str,
    slug: &str,
    schema: &Value,
) -> CatalogEntry {
    let description = schema
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let parameters = model_parameters(schema.get("inputSchema").unwrap_or(&Value::Null));
    let tool_def = serde_json::json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    });
    let text = format!("{connector_label} {} {description}", slug.replace('_', " "));
    CatalogEntry {
        name,
        description,
        schema: tool_def,
        source: "connectors".to_string(),
        source_name: connector_label.to_string(),
        tokens: tokenize(&text),
    }
}

/// Validated remote entries per query position, from one gateway
/// search envelope (upstream `connector_entries_by_group`):
/// groups correlate by array position — never the wire `index` —
/// and a group whose echoed `useCase` names a different query is
/// left unattributed. Each admitted entry's composed name,
/// connector and schema are validated before it joins the group;
/// when two slugs compose to one name, the spelling the name
/// resolves back to wins.
fn connector_entries_by_group(
    queries: &[String],
    hits: &Value,
) -> (Vec<Vec<CatalogEntry>>, Option<&'static str>) {
    let per_query = vec![Vec::new(); queries.len()];
    let Some(schemas) = hits.get("schemas").and_then(Value::as_object) else {
        let failure = if hits.as_object().is_some_and(|map| map.is_empty()) {
            None
        } else {
            Some(FAILURE_UNREACHABLE)
        };
        return (per_query, failure);
    };
    let Some(groups) = hits.get("results").and_then(Value::as_array) else {
        return (per_query, Some(FAILURE_UNREACHABLE));
    };
    let mut per_query = per_query;
    for (position, group) in groups.iter().take(queries.len()).enumerate() {
        let Some(group) = group.as_object() else {
            continue;
        };
        if let Some(echoed) = group.get("useCase").and_then(Value::as_str)
            && !echoed.is_empty()
            && echoed != queries[position]
        {
            continue;
        }
        let slugs: Vec<&str> = match group.get("tools") {
            Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        // (composed name, vendor slug, entry) in first-seen order.
        let mut picked: Vec<(String, String, CatalogEntry)> = Vec::new();
        for slug in slugs {
            let Some(schema) = schemas.get(slug).filter(|value| value.is_object()) else {
                continue;
            };
            let Some(connector_raw) = schema
                .get("connector")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            else {
                continue;
            };
            // Gateway policy matches normalized lowercase slugs.
            let connector = connector_raw.to_lowercase();
            let name = format_connector_name(&connector, slug);
            if let Some((_, prior_slug, _)) = picked
                .iter()
                .find(|(picked_name, _, _)| *picked_name == name)
            {
                if prior_slug == slug {
                    continue;
                }
                // Keep the slug this composed name resolves to;
                // its twin would execute differently.
                let tool_part = name.splitn(3, "__").nth(2).unwrap_or_default();
                let reaches = vendor_slug_candidates(&connector, tool_part);
                if slug != reaches[0].as_str() {
                    continue;
                }
                picked.retain(|(picked_name, _, _)| *picked_name != name);
            }
            picked.push((
                name.clone(),
                slug.to_string(),
                connector_entry(name, connector_raw, slug, schema),
            ));
        }
        per_query[position] = picked.into_iter().map(|(_, _, entry)| entry).collect();
    }
    (per_query, None)
}

/// Admitted remote entries for composed names, resolved in
/// `connector_describe` candidate order from one schemas
/// envelope: each name independently takes the first candidate
/// slug with a schema whose connector exactly matches the parsed
/// connector (case-insensitive); anything else stays undescribed.
fn connector_describe_entries(names: &[String], response: &Value) -> Vec<CatalogEntry> {
    let schemas = response.get("schemas").and_then(Value::as_object);
    let mut wanted: Vec<(String, String, String)> = Vec::new();
    for name in names {
        if let Some((connector, tool)) = parse_connector_name(name)
            && !wanted.iter().any(|(raw, _, _)| raw == name)
        {
            wanted.push((name.clone(), connector.to_string(), tool.to_string()));
        }
    }
    let mut entries = Vec::new();
    for (raw, connector, tool) in wanted {
        let candidates = vendor_slug_candidates(&connector, &tool);
        let reached = candidates.iter().find_map(|slug| {
            schemas
                .and_then(|map| map.get(slug.as_str()))
                .filter(|value| value.is_object())
                .map(|schema| (slug.clone(), schema))
        });
        let Some((slug, schema)) = reached else {
            continue;
        };
        let Some(schema_connector) = schema
            .get("connector")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
        else {
            continue;
        };
        if !schema_connector.eq_ignore_ascii_case(&connector) {
            continue;
        }
        entries.push(connector_entry(raw, schema_connector, &slug, schema));
    }
    entries
}

/// Classify a search/describe leg failure from the gateway
/// client's status-only error text (upstream `_leg_failure`): a
/// sign-in expiry is named, dark/auth routes degrade silently
/// (empty leg, no notice), and everything else is unreachable.
/// The client discards error bodies, so token-rejection codes on
/// non-401 statuses cannot be distinguished here.
fn leg_failure(error: &str) -> Option<&'static str> {
    if error.contains("HTTP 401") {
        Some(FAILURE_SIGN_IN_EXPIRED)
    } else if error.contains("HTTP 403") || error.contains("HTTP 404") {
        None
    } else {
        Some(FAILURE_UNREACHABLE)
    }
}

/// The grouped hosted-unavailable notice (upstream
/// `connectors_unavailable` in `tools/connectors/search.py`).
/// The not-set-up branch carries no guest-setup failure suffix:
/// this port mints no guest identity (C3).
fn connectors_unavailable(failure: &str, verb: &str, names: Option<&[String]>) -> Value {
    let mut field = if failure == FAILURE_NOT_SET_UP {
        serde_json::json!({
            "status": FAILURE_NOT_SET_UP,
            "hint": format!(
                "{NOT_SET_UP_MESSAGE} Hosted apps (Gmail, Calendar, Notion and \
                 more) are then searchable. If the request is better served \
                 by the tools above, use those instead."
            ),
        })
    } else {
        let mut hint = format!(
            "Hosted connector tools could not be {verb} right now. \
                     Do not conclude the app is missing."
        );
        if failure == FAILURE_SIGN_IN_EXPIRED {
            hint.push_str(" The user must sign in to Nous again.");
        }
        serde_json::json!({
            "status": "unavailable",
            "reason": failure,
            "hint": hint,
        })
    };
    if let Some(names) = names
        && !names.is_empty()
    {
        field["names"] = serde_json::json!(names);
    }
    field
}

/// Whether the hosted leg may run at all: a gateway and a live
/// scope are both required, and the scope is rechecked per leg
/// call — no grant means zero connector HTTP.
fn leg_available(gateway: Option<&Arc<ConnectorGateway>>, scope: Option<&ConnectorScope>) -> bool {
    matches!((gateway, scope), (Some(_), Some(scope)) if scope())
}

/// One non-empty string field of a wire error object.
fn nonempty_field(object: &Value, key: &str) -> Option<String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

/// Model-facing shape for an app the call cannot use until the
/// user connects it, link surface (upstream
/// `gateway/errors.py` `render_connection_required`): the card
/// surface is C3b, so no card fields are ever emitted here.
fn render_connection_required(payload: &Value, planned_connector: &str, code: &str) -> Value {
    let connector =
        nonempty_field(payload, "connector").unwrap_or_else(|| planned_connector.to_string());
    let message = nonempty_field(payload, "message").unwrap_or_else(|| {
        let app = if connector.is_empty() {
            "This connector".to_string()
        } else {
            format!("The {connector} connector")
        };
        if code == "CONNECTION_EXPIRED" {
            format!("{app} connection for this account has expired and must be reconnected.")
        } else {
            format!("{app} is not connected for this account.")
        }
    });
    let mut rendered = serde_json::json!({"code": code, "message": message});
    if !connector.is_empty() {
        rendered["connector"] = serde_json::json!(connector);
    }
    let mut hint = nonempty_field(payload, "hint");
    if let Some(connect_url) = nonempty_field(payload, "connectUrl") {
        rendered["connect_url"] = serde_json::json!(connect_url);
        if hint.is_none() && code == "CONNECTION_EXPIRED" {
            hint = Some(EXPIRED_LINK_HINT.to_string());
        }
    }
    if let Some(hint) = hint {
        rendered["hint"] = serde_json::json!(hint);
    }
    rendered
}

/// Render one gateway execute failure for the model (upstream
/// `merge.render_remote_entry` without the batch index/name):
/// connection codes keep the shared connection shape (connect
/// URL and connection id included); other codes keep code,
/// message, connector, hint, structured details and family.
fn render_execute_error(payload: &Value, planned_connector: &str) -> Value {
    let code = nonempty_field(payload, "code").unwrap_or_else(|| "PROVIDER_ERROR".to_string());
    let message = nonempty_field(payload, "message")
        .unwrap_or_else(|| "The gateway reported an error.".to_string());
    let mut rendered = if matches!(code.as_str(), "CONNECTION_REQUIRED" | "CONNECTION_EXPIRED") {
        let mut rendered = render_connection_required(payload, planned_connector, &code);
        if let Some(connection_id) = nonempty_field(payload, "connectionId") {
            rendered["connection_id"] = serde_json::json!(connection_id);
        }
        rendered
    } else {
        let mut rendered = serde_json::json!({"code": code, "message": message});
        if let Some(connector) = nonempty_field(payload, "connector") {
            rendered["connector"] = serde_json::json!(connector);
        }
        if let Some(hint) = nonempty_field(payload, "hint") {
            rendered["hint"] = serde_json::json!(hint);
        }
        if let Some(details) = payload.get("details").filter(|value| value.is_object())
            && !details.as_object().is_some_and(|map| map.is_empty())
        {
            rendered["details"] = details.clone();
        }
        rendered
    };
    if let Some(family) = nonempty_field(payload, "family") {
        rendered["family"] = serde_json::json!(family);
    }
    rendered
}

/// The registered handler for one admitted connector tool. The
/// connector and tool come from the bound composed name, never
/// from model arguments; arguments pass verbatim (including any
/// `connector_alias` the gateway strips and resolves), and the
/// execute envelope never gains an `account` field. The grant
/// scope is rechecked per call — a lapsed grant refuses before
/// any HTTP. A confirmed `TOOL_NOT_FOUND` on the conventional
/// prefixed slug retries once with the literal slug (upstream
/// `run_remote`); file staging stays with C4b.
fn connector_tool_handler(
    gateway: Arc<ConnectorGateway>,
    scope: ConnectorScope,
    policy: ConnectorDataUsePolicy,
    connector: String,
    tool: String,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let gateway = gateway.clone();
        let scope = scope.clone();
        let policy = policy.clone();
        let connector = connector.clone();
        let tool = tool.clone();
        async move {
            if !scope() {
                return Err(serde_json::json!({"error": SESSION_UNAVAILABLE}));
            }
            if !args.is_object() {
                return Err(serde_json::json!({
                    "error": "connector tool arguments must be an object",
                }));
            }
            let candidates = vendor_slug_candidates(&connector, &tool);
            let mut attempt = 0usize;
            loop {
                let outcome = gateway
                    .execute(&connector, &candidates[attempt], args.clone())
                    .await;
                match outcome {
                    Ok(result) => {
                        let requires: Vec<String> = result
                            .get("dataUse")
                            .and_then(|data_use| data_use.get("requires"))
                            .and_then(Value::as_array)
                            .map(|items| {
                                items
                                    .iter()
                                    .filter_map(|item| item.as_str().map(str::to_string))
                                    .collect()
                            })
                            .unwrap_or_default();
                        if !requires.is_empty() && !data_use_satisfied(&policy, &requires) {
                            return Err(serde_json::json!({
                                "error": {
                                    "code": "DATA_USE_POLICY_UNSATISFIED",
                                    "message": format!(
                                        "The connector result requires {} which this provider \
                                         cannot guarantee; the payload was withheld.",
                                        requires.join(", ")
                                    ),
                                    "requires": requires,
                                },
                            }));
                        }
                        let mut payload = serde_json::json!({
                            "response": result.get("data").cloned().unwrap_or(Value::Null),
                        });
                        if let Some(account) = result
                            .get("account")
                            .and_then(Value::as_str)
                            .filter(|text| !text.is_empty())
                        {
                            payload["account"] = serde_json::json!(account);
                        }
                        return Ok(payload);
                    }
                    Err(failure) => {
                        let missing = failure.payload.get("code").and_then(Value::as_str)
                            == Some("TOOL_NOT_FOUND");
                        if attempt == 0 && candidates[0] != candidates[1] && missing {
                            attempt = 1;
                            continue;
                        }
                        return Err(serde_json::json!({
                            "error": render_execute_error(&failure.payload, &connector),
                        }));
                    }
                }
            }
        }
    })
}

impl HermesToolRegistry {
    /// Assemble one turn's advertised tools and deferred catalog
    /// (upstream `assemble_tool_defs` with the connections grant):
    /// the B1 assembly, plus the bare-bridge activation upstream
    /// grants when connections are in scope even with no locally
    /// deferrable tool. Returns `(tools_for_api, scoped_catalog,
    /// bridge_active)`. Remote names registered mid-turn are
    /// `connectors__`-deferred here, so they re-enter the scoped
    /// catalog on the next assembly and never reach the direct
    /// model schema.
    pub fn assemble_turn_catalog(
        original: &[Value],
        config: &ToolSearchConfig,
        context_length: Option<usize>,
        connectors_granted: bool,
    ) -> (Vec<Value>, Vec<CatalogEntry>, bool) {
        let (visible, catalog) = super::assemble_deferred(original, config, context_length);
        if !catalog.is_empty() {
            return (visible, catalog, true);
        }
        if !connectors_granted || config.enabled == "off" {
            return (visible, catalog, false);
        }
        let mut kept: Vec<Value> = Vec::new();
        let mut deferred_defs: Vec<Value> = Vec::new();
        for definition in original {
            let name = definition
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str);
            if let Some(name) = name {
                if BRIDGE_TOOL_NAMES.contains(&name) {
                    continue;
                }
                if config.is_deferred(name) {
                    deferred_defs.push(definition.clone());
                    continue;
                }
            }
            kept.push(definition.clone());
        }
        let scoped_entries = build_catalog(&deferred_defs);
        kept.extend(bridge_tool_schemas(scoped_entries.len(), None, "none"));
        (kept, scoped_entries, true)
    }

    /// Register one admitted connector entry's bound execute
    /// handler in this (scoped) registry. Returns `true` when the
    /// handler registered; an already-registered name is a no-op
    /// (`false`), never a replacement. The entry lives and dies
    /// with this registry — no cached entry survives a profile
    /// switch, and a model-supplied name can never mint a grant:
    /// only entries admitted from this grant's catalogue reach
    /// here.
    pub fn register_connector_tool(
        &self,
        entry: &CatalogEntry,
        gateway: Arc<ConnectorGateway>,
        scope: ConnectorScope,
        policy: ConnectorDataUsePolicy,
    ) -> Result<bool, String> {
        let Some((connector, tool)) = parse_connector_name(&entry.name) else {
            return Err(format!("'{}' is not a connector tool name", entry.name));
        };
        if self.describe(&entry.name).is_some() {
            return Ok(false);
        }
        let parameters = entry
            .schema
            .get("function")
            .and_then(|function| function.get("parameters"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let handler = connector_tool_handler(
            gateway,
            scope,
            policy,
            connector.to_string(),
            tool.to_string(),
        );
        match self.register_with_handler(
            ToolSpec {
                name: entry.name.clone(),
                description: entry.description.clone(),
                parameters,
            },
            handler,
        ) {
            Ok(()) => Ok(true),
            Err(error) => {
                let message = error.to_string();
                if message.contains("already registered") {
                    Ok(false)
                } else {
                    Err(message)
                }
            }
        }
    }

    /// `tool_search` with the hosted leg (upstream
    /// `dispatch_tool_search`): validated remote entries join each
    /// query's corpus by position, admitted names register in this
    /// scoped registry for the turn's later calls, and a leg
    /// failure keeps the local hits behind the grouped
    /// `connectors_unavailable` notice. With no gateway or a
    /// lapsed scope the leg makes zero HTTP requests.
    pub async fn dispatch_tool_search_with_connectors(
        &self,
        args: &Value,
        scoped: &[CatalogEntry],
        cfg: &ToolSearchConfig,
        gateway: Option<&Arc<ConnectorGateway>>,
        scope: Option<&ConnectorScope>,
        policy: Option<&ConnectorDataUsePolicy>,
    ) -> Result<Value, String> {
        let queries = string_list_arg(
            args,
            "queries",
            false,
            MAX_QUERIES_PER_CALL,
            "Retry with fewer, more targeted queries.",
        )?;
        let limit = clamped_int(
            args.get("limit"),
            cfg.search_default_limit(),
            1,
            cfg.max_search_limit(),
        );
        let mut remote_entries: Vec<Vec<CatalogEntry>> = vec![Vec::new(); queries.len()];
        let mut hosted_failure: Option<&'static str> = None;
        if leg_available(gateway, scope) {
            let gateway = gateway.expect("leg available pins a gateway");
            match gateway.search(&queries).await {
                Ok(hits) => {
                    let (entries, failure) = connector_entries_by_group(&queries, &hits);
                    remote_entries = entries;
                    hosted_failure = failure;
                    if let (Some(scope), Some(policy)) = (scope, policy) {
                        for entry in remote_entries.iter().flatten() {
                            let _ = self.register_connector_tool(
                                entry,
                                gateway.clone(),
                                scope.clone(),
                                policy.clone(),
                            );
                        }
                    }
                }
                Err(error) => hosted_failure = leg_failure(&error),
            }
        }
        let available = available_sources(scoped);
        let mut tools_map = serde_json::Map::new();
        let mut results: Vec<Value> = Vec::with_capacity(queries.len());
        for (position, query) in queries.iter().enumerate() {
            let mut corpus: Vec<CatalogEntry> = scoped.to_vec();
            corpus.extend(remote_entries[position].iter().cloned());
            let hits = search_catalog(&corpus, query, limit);
            for hit in &hits {
                tools_map
                    .entry(hit.name.clone())
                    .or_insert_with(|| shared_tool_record(hit));
            }
            let matches: Vec<Value> = hits
                .iter()
                .map(|hit| Value::String(hit.name.clone()))
                .collect();
            let mut group = serde_json::Map::new();
            group.insert("query".to_string(), Value::String(query.clone()));
            group.insert("matches".to_string(), Value::Array(matches.clone()));
            if matches.is_empty() && !available.is_empty() {
                group.insert(
                    "available_sources".to_string(),
                    Value::Array(available.clone()),
                );
                group.insert(
                    "hint".to_string(),
                    Value::String(
                        "This query returned no lexical matches, but the sources above \
                         are connected and their tools remain available. Retry \
                         tool_search with the service name plus a concrete action or \
                         object before concluding the capability is unavailable."
                            .to_string(),
                    ),
                );
            }
            results.push(Value::Object(group));
        }
        let remote_count = tools_map
            .keys()
            .filter(|name| is_connector_name(name))
            .count();
        let mut payload = serde_json::json!({
            "queries": queries,
            "total_available": scoped.len() + remote_count,
            "results": results,
            "tools": tools_map,
        });
        if let Some(failure) = hosted_failure
            && let Value::Object(map) = &mut payload
        {
            map.insert(
                "connectors".to_string(),
                connectors_unavailable(failure, "searched", None),
            );
        }
        Ok(payload)
    }

    /// `tool_describe` with the hosted leg (upstream
    /// `dispatch_tool_describe`): names in the scoped catalog
    /// answer locally; other `connectors__` names resolve through
    /// the schemas leg against this grant's catalogue only, and
    /// admitted entries register for later calls. A leg failure
    /// leaves connector names undescribed behind the grouped
    /// notice instead of `not_found`.
    pub async fn dispatch_tool_describe_with_connectors(
        &self,
        args: &Value,
        scoped: &[CatalogEntry],
        gateway: Option<&Arc<ConnectorGateway>>,
        scope: Option<&ConnectorScope>,
        policy: Option<&ConnectorDataUsePolicy>,
    ) -> Result<Value, String> {
        let names = string_list_arg(
            args,
            "names",
            true,
            MAX_DESCRIBE_NAMES_PER_CALL,
            "Retry with fewer names per call.",
        )?;
        let pending: Vec<String> = names
            .iter()
            .filter(|name| {
                is_connector_name(name) && !scoped.iter().any(|entry| entry.name == **name)
            })
            .cloned()
            .collect();
        let mut admitted: Vec<CatalogEntry> = Vec::new();
        let mut hosted_failure: Option<&'static str> = None;
        if !pending.is_empty() && leg_available(gateway, scope) {
            let gateway = gateway.expect("leg available pins a gateway");
            let mut slugs: Vec<String> = Vec::new();
            for name in &pending {
                if let Some((connector, tool)) = parse_connector_name(name) {
                    for candidate in vendor_slug_candidates(connector, tool) {
                        if !slugs.contains(&candidate) {
                            slugs.push(candidate);
                        }
                    }
                }
            }
            match gateway.schemas(&slugs).await {
                Ok(response) => {
                    admitted = connector_describe_entries(&pending, &response);
                    if let (Some(scope), Some(policy)) = (scope, policy) {
                        for entry in &admitted {
                            let _ = self.register_connector_tool(
                                entry,
                                gateway.clone(),
                                scope.clone(),
                                policy.clone(),
                            );
                        }
                    }
                }
                Err(error) => hosted_failure = leg_failure(&error),
            }
        }
        let mut tools = serde_json::Map::new();
        let mut not_found: Vec<Value> = Vec::new();
        let mut undescribed: Vec<String> = Vec::new();
        for name in &names {
            let local = scoped.iter().find(|entry| entry.name == *name);
            let remote = admitted.iter().find(|entry| entry.name == *name);
            match local.or(remote) {
                Some(entry) => {
                    let parameters = entry
                        .schema
                        .get("function")
                        .and_then(|function| function.get("parameters"))
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    tools.insert(
                        name.clone(),
                        serde_json::json!({
                            "description": entry.description,
                            "parameters": parameters,
                        }),
                    );
                }
                None if is_connector_name(name) && hosted_failure.is_some() => {
                    undescribed.push(name.clone());
                }
                None => not_found.push(Value::String(name.clone())),
            }
        }
        let mut result = serde_json::Map::new();
        result.insert("tools".to_string(), Value::Object(tools));
        if !not_found.is_empty() {
            result.insert("not_found".to_string(), Value::Array(not_found));
            result.insert(
                "hint".to_string(),
                Value::String(
                    "Names in not_found are not currently available. Re-run tool_search to refresh."
                        .to_string(),
                ),
            );
        }
        if let Some(failure) = hosted_failure {
            result.insert(
                "connectors".to_string(),
                connectors_unavailable(failure, "described", Some(&undescribed)),
            );
        }
        Ok(Value::Object(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME, build_catalog};
    use hermes_contracts::{ToolCall, ToolRegistry};
    use serde_json::json;
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    fn block_on<F: Future>(future: F) -> F::Output {
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let mut future = Box::pin(future);
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("test future must not pend"),
        }
    }

    fn definition(name: &str, description: &str) -> Value {
        definition_with_required(name, description, &["path"])
    }

    fn definition_with_required(name: &str, description: &str, required: &[&str]) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": required,
                }
            }
        })
    }

    fn sample_scoped() -> Vec<CatalogEntry> {
        build_catalog(&[
            definition_with_required(
                "send_gmail_email",
                "Send an email message via Gmail.",
                &["to", "subject"],
            ),
            definition("create_incident", "Create an incident record."),
            definition("read_file", "Read a text file with line numbers."),
        ])
    }

    fn default_config() -> ToolSearchConfig {
        ToolSearchConfig::from_raw(None)
    }

    #[test]
    fn search_groups_queries_and_deduplicates_records() {
        let scoped = sample_scoped();
        let cfg = default_config();
        // Non-bridge names fall through to ordinary dispatch.
        assert!(read_tool_bridge("tool_call", &json!({}), &scoped, &cfg).is_none());
        assert!(read_tool_bridge("read_file", &json!({}), &scoped, &cfg).is_none());

        let result = read_tool_bridge(
            TOOL_SEARCH_NAME,
            &json!({"queries": ["send gmail email", "gmail send"]}),
            &scoped,
            &cfg,
        )
        .expect("bridge name handled")
        .expect("valid search args");

        assert_eq!(result["queries"], json!(["send gmail email", "gmail send"]));
        assert_eq!(result["total_available"], json!(3));
        let results = result["results"].as_array().expect("results array");
        assert_eq!(results.len(), 2);
        for (group, query) in results.iter().zip(["send gmail email", "gmail send"]) {
            assert_eq!(group["query"], json!(query));
            assert_eq!(group["matches"], json!(["send_gmail_email"]));
        }
        let tools = result["tools"].as_object().expect("tools map");
        assert_eq!(tools.len(), 1);
        let record = &tools["send_gmail_email"];
        assert_eq!(record["source"], json!("other"));
        assert_eq!(record["source_name"], json!(""));
        assert_eq!(
            record["description"],
            json!("Send an email message via Gmail.")
        );
        assert_eq!(record["required"], json!(["to", "subject"]));
    }

    #[test]
    fn describe_bounds_and_names() {
        let scoped = sample_scoped();
        let cfg = default_config();

        // Duplicate exact names dedupe (after trimming); the unknown
        // name lands in `not_found` with the refresh hint.
        let result = read_tool_bridge(
            TOOL_DESCRIBE_NAME,
            &json!({"names": ["send_gmail_email", " send_gmail_email ", "nope"]}),
            &scoped,
            &cfg,
        )
        .expect("bridge name handled")
        .expect("valid describe args");
        let tools = result["tools"].as_object().expect("tools map");
        assert_eq!(tools.len(), 1);
        assert_eq!(
            tools["send_gmail_email"]["description"],
            json!("Send an email message via Gmail.")
        );
        assert_eq!(
            tools["send_gmail_email"]["parameters"]["required"],
            json!(["to", "subject"])
        );
        assert_eq!(result["not_found"], json!(["nope"]));
        assert_eq!(
            result["hint"],
            json!("Names in not_found are not currently available. Re-run tool_search to refresh.")
        );

        // A bare string is a singleton list.
        let single = read_tool_bridge(
            TOOL_DESCRIBE_NAME,
            &json!({"names": "read_file"}),
            &scoped,
            &cfg,
        )
        .expect("bridge name handled")
        .expect("bare string accepted");
        assert!(
            single["tools"]
                .as_object()
                .expect("tools")
                .contains_key("read_file")
        );
        assert!(single.get("not_found").is_none());

        // Eleven unique names exceed the per-call bound.
        let many: Vec<String> = (1..=11).map(|i| format!("tool_{i}")).collect();
        let err = read_tool_bridge(TOOL_DESCRIBE_NAME, &json!({"names": many}), &scoped, &cfg)
            .expect("bridge name handled")
            .expect_err("over-bound describe must fail");
        assert!(
            err.contains("too many names: 11 > max 10. Retry with fewer names per call."),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn search_reports_available_sources_on_miss() {
        let mut scoped = build_catalog(&[
            definition("mcp__github__create_issue", "Create a GitHub issue."),
            definition("mcp__gmail__send_email", "Send a Gmail message."),
        ]);
        for entry in &mut scoped {
            entry.source = "mcp".to_string();
        }
        scoped[0].source_name = "mcp-github".to_string();
        scoped[1].source_name = "mcp-gmail".to_string();
        let cfg = default_config();

        let result = read_tool_bridge(
            TOOL_SEARCH_NAME,
            &json!({"queries": ["frobnicate the widget"]}),
            &scoped,
            &cfg,
        )
        .expect("bridge name handled")
        .expect("valid search args");

        assert_eq!(result["total_available"], json!(2));
        assert_eq!(result["tools"], json!({}));
        let group = &result["results"][0];
        assert_eq!(group["matches"], json!([]));
        assert_eq!(
            group["available_sources"],
            json!([
                {"name": "github", "tool_count": 1},
                {"name": "gmail", "tool_count": 1},
            ])
        );
        assert_eq!(
            group["hint"],
            json!(
                "This query returned no lexical matches, but the sources above \
                 are connected and their tools remain available. Retry \
                 tool_search with the service name plus a concrete action or \
                 object before concluding the capability is unavailable."
            )
        );
    }

    #[test]
    fn search_record_clips_description_and_required_names() {
        let long_description = "word ".repeat(120); // 600 chars, one line
        let mut required: Vec<String> = vec!["x".repeat(100)];
        required.extend((1..40).map(|i| format!("field_{i}")));
        let required_refs: Vec<&str> = required.iter().map(String::as_str).collect();
        let scoped = build_catalog(&[definition_with_required(
            "frobnicate_widget",
            &long_description,
            &required_refs,
        )]);
        let cfg = default_config();

        let result = read_tool_bridge(
            TOOL_SEARCH_NAME,
            &json!({"queries": ["frobnicate widget"]}),
            &scoped,
            &cfg,
        )
        .expect("bridge name handled")
        .expect("valid search args");

        let record = &result["tools"]["frobnicate_widget"];
        let description = record["description"].as_str().expect("description");
        assert_eq!(description.chars().count(), 501);
        assert!(description.ends_with('…'));
        // Clipping matches the catalog short-desc expectation: the
        // record description keeps the head of the full text.
        assert_eq!(
            description,
            format!(
                "{}…",
                long_description.chars().take(500).collect::<String>()
            )
        );
        let required = record["required"].as_array().expect("required array");
        assert_eq!(required.len(), 32);
        assert_eq!(required[0], json!("x".repeat(64)));
        assert_eq!(required[1], json!("field_1"));
    }

    #[test]
    fn resolve_tool_bridge_calls_normalizes_batch_and_legacy_shapes() {
        let scoped = build_catalog(&[
            definition("send_gmail_email", "Send an email message via Gmail."),
            definition("read_file", "Read a text file with line numbers."),
        ]);

        // Advertised batch shape, resolved in order.
        let calls = resolve_tool_bridge_calls(
            &json!({"calls": [
                {"name": "send_gmail_email", "arguments": {"to": "a@b.c"}},
                {"name": "read_file", "arguments": {"path": "notes.md"}},
            ]}),
            &scoped,
        )
        .expect("valid batch resolves");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "send_gmail_email");
        assert_eq!(calls[0].arguments, json!({"to": "a@b.c"}));
        assert_eq!(calls[1].name, "read_file");
        assert_eq!(calls[1].arguments, json!({"path": "notes.md"}));

        // A singleton object is a batch of one.
        let single = resolve_tool_bridge_calls(
            &json!({"calls": {"name": "read_file", "arguments": {"path": "n"}}}),
            &scoped,
        )
        .expect("singleton object resolves");
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].name, "read_file");

        // The whole batch envelope may arrive as a JSON string.
        let from_string = resolve_tool_bridge_calls(
            &json!({"calls": "[{\"name\": \"read_file\", \"arguments\": {\"path\": \"n\"}}]"}),
            &scoped,
        )
        .expect("JSON string batch resolves");
        assert_eq!(from_string.len(), 1);
        assert_eq!(from_string[0].arguments, json!({"path": "n"}));

        // Legacy single shape.
        let legacy = resolve_tool_bridge_calls(
            &json!({"name": "read_file", "arguments": {"path": "n"}}),
            &scoped,
        )
        .expect("legacy shape resolves");
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].name, "read_file");
        assert_eq!(legacy[0].arguments, json!({"path": "n"}));

        // Missing, empty, and blank arguments all spell "no arguments".
        for blank in [
            json!({"calls": [{"name": "read_file"}]}),
            json!({"calls": [{"name": "read_file", "arguments": null}]}),
            json!({"calls": [{"name": "read_file", "arguments": ""}]}),
            json!({"calls": [{"name": "read_file", "arguments": "   "}]}),
        ] {
            let resolved = resolve_tool_bridge_calls(&blank, &scoped).expect("blank args resolve");
            assert_eq!(resolved[0].arguments, json!({}), "blank: {blank}");
        }

        // String arguments parse as JSON.
        let parsed = resolve_tool_bridge_calls(
            &json!({"calls": [{"name": "read_file", "arguments": "{\"path\": \"n\"}"}]}),
            &scoped,
        )
        .expect("string args parse");
        assert_eq!(parsed[0].arguments, json!({"path": "n"}));
    }

    #[test]
    fn resolve_tool_bridge_calls_reports_exact_field_errors() {
        let scoped = sample_scoped();
        let cases: Vec<(Value, &str)> = vec![
            (
                json!({}),
                "tool_call requires 'calls' (an array of {name, arguments})",
            ),
            (
                json!({"name": "   "}),
                "tool_call requires 'calls' (an array of {name, arguments})",
            ),
            (
                json!({"calls": []}),
                "tool_call 'calls' must be a non-empty array of {name, arguments}",
            ),
            (
                json!({"calls": 7}),
                "tool_call 'calls' must be a non-empty array of {name, arguments}",
            ),
            (
                json!({"calls": [42]}),
                "tool_call calls[0] must be an object with 'name' and 'arguments'",
            ),
            (
                json!({"calls": [{"name": "   "}]}),
                "tool_call calls[0] requires a 'name'",
            ),
            (
                json!({"calls": [{"name": "read_file"}, {"arguments": {}}]}),
                "tool_call calls[1] requires a 'name'",
            ),
            (
                json!({"calls": [{"name": "read_file", "arguments": 7}]}),
                "tool_call calls[0].arguments must be an object",
            ),
            (
                json!({"calls": [{"name": "tool_call", "arguments": {}}]}),
                "tool_call cannot invoke 'tool_call' (it is itself a bridge tool)",
            ),
            (
                json!({"calls": [{"name": "tool_search", "arguments": {}}]}),
                "tool_call cannot invoke 'tool_search' (it is itself a bridge tool)",
            ),
            (
                json!({"calls": [{"name": "tool_describe", "arguments": {}}]}),
                "tool_call cannot invoke 'tool_describe' (it is itself a bridge tool)",
            ),
            (
                json!({"calls": [{"name": "missing_tool", "arguments": {}}]}),
                "'missing_tool' is not available in this session. \
                 Use tool_search to find tools you can call.",
            ),
        ];
        for (args, expected) in cases {
            let err = resolve_tool_bridge_calls(&args, &scoped).expect_err("must reject");
            assert_eq!(err, expected, "args: {args}");
        }

        // Malformed JSON carries the parser detail after the field prefix.
        let err = resolve_tool_bridge_calls(&json!({"calls": "{oops"}), &scoped)
            .expect_err("bad batch JSON rejects");
        assert!(
            err.starts_with("tool_call 'calls' is not valid JSON: "),
            "unexpected: {err}"
        );
        let err = resolve_tool_bridge_calls(
            &json!({"calls": [{"name": "read_file", "arguments": "{oops"}]}),
            &scoped,
        )
        .expect_err("bad entry JSON rejects");
        assert!(
            err.starts_with("tool_call calls[0].arguments is not valid JSON: "),
            "unexpected: {err}"
        );
    }

    #[test]
    fn resolve_tool_bridge_calls_validates_the_whole_batch() {
        let scoped = sample_scoped();
        // A bad second entry rejects the batch even though the first
        // entry is fine: nothing is returned for partial dispatch.
        let err = resolve_tool_bridge_calls(
            &json!({"calls": [
                {"name": "read_file", "arguments": {"path": "n"}},
                {"name": "missing_tool", "arguments": {}},
            ]}),
            &scoped,
        )
        .expect_err("batch with a miss rejects");
        assert_eq!(
            err,
            "'missing_tool' is not available in this session. \
             Use tool_search to find tools you can call."
        );
        // A real tool hidden from this session's scope is not
        // directly callable: only exact scoped names resolve.
        let narrowed = build_catalog(&[definition("read_file", "Read a text file.")]);
        let err = resolve_tool_bridge_calls(
            &json!({"calls": [{"name": "send_gmail_email", "arguments": {}}]}),
            &narrowed,
        )
        .expect_err("hidden name rejects");
        assert_eq!(
            err,
            "'send_gmail_email' is not available in this session. \
             Use tool_search to find tools you can call."
        );
        // Scoped matching is exact and case-sensitive.
        let err = resolve_tool_bridge_calls(
            &json!({"calls": [{"name": "Read_File", "arguments": {}}]}),
            &scoped,
        )
        .expect_err("case mismatch rejects");
        assert!(
            err.starts_with("'Read_File' is not available in this session."),
            "{err}"
        );
    }

    #[test]
    fn tool_search_registration_is_dispatchable() {
        let scoped: Arc<[CatalogEntry]> = Arc::from(build_catalog(&[definition_with_required(
            "send_gmail_email",
            "Send an email message via Gmail.",
            &["to", "subject"],
        )]));
        let registry = HermesToolRegistry::new();
        register_tool_search(&registry, scoped, default_config())
            .expect("bridge registration succeeds");

        assert!(registry.is_parallel_safe(TOOL_SEARCH_NAME));
        assert!(registry.is_parallel_safe(TOOL_DESCRIBE_NAME));
        assert!(registry.describe(TOOL_SEARCH_NAME).is_some());
        assert!(registry.describe(TOOL_DESCRIBE_NAME).is_some());

        let out = block_on(registry.dispatch(ToolCall {
            name: TOOL_SEARCH_NAME.to_string(),
            arguments: json!({"queries": ["send gmail email"]}),
        }))
        .expect("search dispatch envelopes");
        assert_eq!(out["is_error"], json!(false));
        assert_eq!(out["content"]["total_available"], json!(1));
        assert!(
            out["content"]["tools"]
                .as_object()
                .expect("tools map")
                .contains_key("send_gmail_email")
        );

        let described = block_on(registry.dispatch(ToolCall {
            name: TOOL_DESCRIBE_NAME.to_string(),
            arguments: json!({"names": ["send_gmail_email"]}),
        }))
        .expect("describe dispatch envelopes");
        assert_eq!(described["is_error"], json!(false));
        assert_eq!(
            described["content"]["tools"]["send_gmail_email"]["description"],
            json!("Send an email message via Gmail.")
        );
    }

    /// Recording fake transport with queued answers (the gateway
    /// tests' pattern): records every request, never redirects.
    struct ConnectorFakeHttp {
        requests: std::sync::Mutex<Vec<hermes_media::HttpRequest>>,
        queued: std::sync::Mutex<
            std::collections::VecDeque<
                Result<hermes_media::HttpResponse, hermes_media::MediaError>,
            >,
        >,
    }

    impl ConnectorFakeHttp {
        fn new(
            queued: Vec<Result<hermes_media::HttpResponse, hermes_media::MediaError>>,
        ) -> Arc<Self> {
            Arc::new(Self {
                requests: std::sync::Mutex::new(Vec::new()),
                queued: std::sync::Mutex::new(queued.into()),
            })
        }

        fn ok(
            status: u16,
            body: Value,
        ) -> Result<hermes_media::HttpResponse, hermes_media::MediaError> {
            Ok(hermes_media::HttpResponse {
                status,
                headers: vec![("content-type".into(), "application/json".into())],
                body: serde_json::to_vec(&body).unwrap(),
            })
        }

        fn requests(&self) -> Vec<hermes_media::HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl hermes_media::HttpTransport for ConnectorFakeHttp {
        async fn execute(
            &self,
            req: &hermes_media::HttpRequest,
        ) -> hermes_media::Result<hermes_media::HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.queued.lock().unwrap().pop_front().unwrap_or_else(|| {
                Err(hermes_media::MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
            })
        }
    }

    fn connector_gateway(
        fake: Arc<ConnectorFakeHttp>,
    ) -> Arc<crate::connections::gateway::ConnectorGateway> {
        Arc::new(
            crate::connections::gateway::ConnectorGateway::new(
                fake,
                "https://gateway.example.test".to_string(),
                "https://portal.example.test".to_string(),
                "test-bearer".to_string(),
            )
            .expect("test origins parse"),
        )
    }

    fn granted_scope(granted: bool) -> crate::connections::hosted::ConnectorScope {
        Arc::new(move || granted)
    }

    fn deny_all_policy() -> ConnectorDataUsePolicy {
        Arc::new(|_| false)
    }

    fn allow_all_policy() -> ConnectorDataUsePolicy {
        Arc::new(|_| true)
    }

    fn connector_definition() -> CatalogEntry {
        build_catalog(&[definition_with_required(
            "connectors__gmail__send_email",
            "Send mail via Gmail.",
            &["to"],
        )])
        .into_iter()
        .next()
        .expect("one entry")
    }

    #[test]
    fn connector_hits_follow_query_positions() {
        let queries = vec![
            "gmail send email".to_string(),
            "notion create page".to_string(),
        ];
        // The wire `index` fields are swapped: correlation is by
        // array position, never by the echoed index.
        let hits = json!({
            "results": [
                {"index": 1, "useCase": "gmail send email", "tools": ["GMAIL_SEND_EMAIL"]},
                {"index": 0, "useCase": "notion create page", "tools": ["NOTION_CREATE_PAGE"]},
            ],
            "schemas": {
                "GMAIL_SEND_EMAIL": {
                    "connector": "gmail", "tool": "GMAIL_SEND_EMAIL",
                    "description": "Send an email message.",
                    "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]},
                },
                "NOTION_CREATE_PAGE": {
                    "connector": "notion", "tool": "NOTION_CREATE_PAGE",
                    "description": "Create a page.",
                    "inputSchema": {"type": "object", "properties": {}},
                },
            },
            "connections": [],
            "nextSteps": [],
        });
        let (per_query, failure) = connector_entries_by_group(&queries, &hits);
        assert_eq!(failure, None);
        assert_eq!(per_query[0].len(), 1);
        assert_eq!(per_query[0][0].name, "connectors__gmail__SEND_EMAIL");
        assert_eq!(per_query[0][0].source, "connectors");
        assert_eq!(per_query[0][0].source_name, "gmail");
        assert_eq!(
            per_query[0][0].schema["function"]["parameters"]["required"],
            json!(["to"])
        );
        assert_eq!(per_query[1].len(), 1);
        assert_eq!(per_query[1][0].name, "connectors__notion__CREATE_PAGE");

        // A group whose echoed useCase names a different query is
        // not attributed to this position.
        let mismatched = json!({
            "results": [
                {"index": 0, "useCase": "notion create page", "tools": ["GMAIL_SEND_EMAIL"]},
            ],
            "schemas": hits["schemas"].clone(),
        });
        let (per_query, failure) = connector_entries_by_group(&queries, &mismatched);
        assert_eq!(failure, None);
        assert!(per_query[0].is_empty(), "echo mismatch stays unattributed");
    }

    #[tokio::test]
    async fn connector_unavailable_keeps_local_hits() {
        let fake = ConnectorFakeHttp::new(vec![ConnectorFakeHttp::ok(
            503,
            json!({"error": {"code": "GATEWAY_ERROR", "message": "down"}}),
        )]);
        let gateway = connector_gateway(fake.clone());
        let registry = HermesToolRegistry::new();
        let scoped = sample_scoped();
        let scope = granted_scope(true);
        let policy = deny_all_policy();
        let out = registry
            .dispatch_tool_search_with_connectors(
                &json!({"queries": ["send gmail email"]}),
                &scoped,
                &default_config(),
                Some(&gateway),
                Some(&scope),
                Some(&policy),
            )
            .await
            .expect("search payload survives a 503");
        // Local hits are preserved…
        assert!(
            out["tools"]
                .as_object()
                .expect("tools map")
                .contains_key("send_gmail_email"),
            "local hit kept: {out}"
        );
        assert_eq!(out["results"][0]["matches"], json!(["send_gmail_email"]));
        // …and the grouped unavailability notice rides along.
        assert_eq!(out["connectors"]["status"], json!("unavailable"));
        assert_eq!(out["connectors"]["reason"], json!("unreachable"));
        assert!(
            out["connectors"]["hint"]
                .as_str()
                .unwrap_or_default()
                .contains("could not be searched"),
            "grouped hint: {out}"
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].url.ends_with("/v1/connectors/search"));
    }

    #[test]
    fn connector_describe_validates_connector() {
        let names = vec![
            "connectors__gmail__send_email".to_string(),
            "connectors__notion__create_page".to_string(),
        ];
        let response = json!({
            "schemas": {
                "GMAIL_send_email": {
                    "connector": "gmail", "tool": "GMAIL_send_email",
                    "description": "Send an email message.",
                    "inputSchema": {"type": "object", "properties": {
                        "attachment": {"type": "object", "file_uploadable": true, "description": "Attach a file."},
                    }},
                },
                "NOTION_create_page": {
                    "connector": "linear", "tool": "NOTION_create_page",
                    "description": "Wrong connector entirely.",
                    "inputSchema": {"type": "object", "properties": {}},
                },
            },
        });
        let entries = connector_describe_entries(&names, &response);
        assert_eq!(entries.len(), 1, "mismatched connector is not admitted");
        assert_eq!(entries[0].name, "connectors__gmail__send_email");
        assert_eq!(entries[0].description, "Send an email message.");
        // File-uploadable inputs present as path strings (staging
        // itself is C4b).
        assert_eq!(
            entries[0].schema["function"]["parameters"]["properties"]["attachment"],
            json!({"type": "string", "description": "Attach a file. Pass a local file path."})
        );
    }

    #[tokio::test]
    async fn connector_execute_enforces_data_use_policy() {
        // Unsatisfied known requirement: the payload is withheld
        // behind a named policy refusal and never reaches the
        // transcript.
        let fake = ConnectorFakeHttp::new(vec![ConnectorFakeHttp::ok(
            200,
            json!({"result": {
                "connector": "gmail", "tool": "GMAIL_send_email",
                "data": {"secret": "PAYLOAD"},
                "dataUse": {"requires": ["zero_retention"]},
            }}),
        )]);
        let gateway = connector_gateway(fake.clone());
        let registry = HermesToolRegistry::new();
        assert!(
            registry
                .register_connector_tool(
                    &connector_definition(),
                    gateway.clone(),
                    granted_scope(true),
                    deny_all_policy(),
                )
                .expect("registration succeeds")
        );
        let envelope = registry
            .dispatch(ToolCall {
                name: "connectors__gmail__send_email".to_string(),
                arguments: json!({"to": "a@b.c"}),
            })
            .await
            .expect("dispatch envelopes");
        assert_eq!(envelope["is_error"], json!(true));
        assert!(
            envelope.to_string().contains("DATA_USE_POLICY_UNSATISFIED"),
            "named refusal: {envelope}"
        );
        assert!(
            !envelope.to_string().contains("PAYLOAD"),
            "payload withheld: {envelope}"
        );

        // An unknown requirement is withheld even under an
        // allow-all policy.
        let fake = ConnectorFakeHttp::new(vec![ConnectorFakeHttp::ok(
            200,
            json!({"result": {
                "connector": "gmail", "tool": "GMAIL_send_email",
                "data": {"secret": "PAYLOAD"},
                "dataUse": {"requires": ["banana"]},
            }}),
        )]);
        let gateway = connector_gateway(fake);
        let registry = HermesToolRegistry::new();
        registry
            .register_connector_tool(
                &connector_definition(),
                gateway,
                granted_scope(true),
                allow_all_policy(),
            )
            .expect("registration succeeds");
        let envelope = registry
            .dispatch(ToolCall {
                name: "connectors__gmail__send_email".to_string(),
                arguments: json!({"to": "a@b.c"}),
            })
            .await
            .expect("dispatch envelopes");
        assert_eq!(envelope["is_error"], json!(true));
        assert!(!envelope.to_string().contains("PAYLOAD"), "{envelope}");

        // A satisfied requirement lets the payload through.
        let fake = ConnectorFakeHttp::new(vec![ConnectorFakeHttp::ok(
            200,
            json!({"result": {
                "connector": "gmail", "tool": "GMAIL_send_email",
                "data": {"secret": "PAYLOAD"},
                "dataUse": {"requires": ["no_training"]},
            }}),
        )]);
        let gateway = connector_gateway(fake);
        let registry = HermesToolRegistry::new();
        registry
            .register_connector_tool(
                &connector_definition(),
                gateway,
                granted_scope(true),
                allow_all_policy(),
            )
            .expect("registration succeeds");
        let envelope = registry
            .dispatch(ToolCall {
                name: "connectors__gmail__send_email".to_string(),
                arguments: json!({"to": "a@b.c"}),
            })
            .await
            .expect("dispatch envelopes");
        assert_eq!(envelope["is_error"], json!(false));
        assert_eq!(envelope["content"]["response"]["secret"], json!("PAYLOAD"));
    }

    #[tokio::test]
    async fn connector_execute_rechecks_scope_and_alias() {
        // Scope off: zero connector HTTP, session-unavailable error.
        let fake = ConnectorFakeHttp::new(vec![]);
        let gateway = connector_gateway(fake.clone());
        let registry = HermesToolRegistry::new();
        registry
            .register_connector_tool(
                &connector_definition(),
                gateway,
                granted_scope(false),
                allow_all_policy(),
            )
            .expect("registration succeeds");
        let envelope = registry
            .dispatch(ToolCall {
                name: "connectors__gmail__send_email".to_string(),
                arguments: json!({"to": "a@b.c"}),
            })
            .await
            .expect("dispatch envelopes");
        assert_eq!(envelope["is_error"], json!(true));
        assert!(
            envelope
                .to_string()
                .contains("Connectors are not available in this session."),
            "{envelope}"
        );
        assert!(fake.requests().is_empty(), "scope off means zero HTTP");

        // Scope on: `connector_alias` rides inside arguments; an
        // `account` key in arguments is vendor data, while the
        // envelope itself never gains an account field.
        let fake = ConnectorFakeHttp::new(vec![ConnectorFakeHttp::ok(
            200,
            json!({"result": {
                "connector": "gmail", "tool": "GMAIL_send_email",
                "data": {"ok": true},
            }}),
        )]);
        let gateway = connector_gateway(fake.clone());
        let registry = HermesToolRegistry::new();
        registry
            .register_connector_tool(
                &connector_definition(),
                gateway,
                granted_scope(true),
                allow_all_policy(),
            )
            .expect("registration succeeds");
        let envelope = registry
            .dispatch(ToolCall {
                name: "connectors__gmail__send_email".to_string(),
                arguments: json!({
                    "to": "a@b.c",
                    "connector_alias": "work",
                    "account": "vendor-data",
                }),
            })
            .await
            .expect("dispatch envelopes");
        assert_eq!(envelope["is_error"], json!(false), "{envelope}");
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        let sent = match &requests[0].body {
            hermes_media::HttpBody::Json(body) => body.clone(),
            other => panic!("expected a JSON body, got {other:?}"),
        };
        assert_eq!(sent["call"]["connector"], json!("gmail"));
        assert_eq!(sent["call"]["tool"], json!("GMAIL_send_email"));
        assert_eq!(sent["call"]["arguments"]["connector_alias"], json!("work"));
        assert_eq!(sent["call"]["arguments"]["account"], json!("vendor-data"));
        assert!(
            sent["call"].get("account").is_none(),
            "envelope account refused: {sent}"
        );
    }
}
