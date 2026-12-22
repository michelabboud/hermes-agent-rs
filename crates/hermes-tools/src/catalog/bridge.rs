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
    bridge_tool_schemas, clamped_int, listing_group_label, search_catalog,
};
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
}
