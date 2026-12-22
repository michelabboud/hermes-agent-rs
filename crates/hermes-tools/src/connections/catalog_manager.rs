//! Desktop `manage_catalog` handler (plan 08 C6): validates the C1
//! wire, then either returns the exact no-card terminal guidance or
//! delegates search/install to the injected [`CatalogHost`]. Sources,
//! refs, credentials and profile selection belong to the host; this
//! layer owns the wire shape, the per-kind search cap, blank-query
//! skill skipping, install dedup, and link stripping.

use std::sync::Arc;

use async_trait::async_trait;
use hermes_contracts::ContractsResult;
use serde_json::{Value, json};

use super::{manage_catalog_spec, validate_manage_catalog};
use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Exact upstream no-card refusal (`catalog_tool.NOT_HERE`): the
/// terminal guidance a model relays when no desktop card surface
/// exists. Returned as an error, never as a success.
pub const NOT_HERE: &str = "manage_catalog is available only in the Hermes desktop app, where the approval card can be drawn. Tell the user to install from a terminal instead: `hermes plugins install <id>` for a plugin, `hermes skills install <id>` for a skill.";

/// Exact upstream settled-result guidance (`catalog_tool.NOTE`),
/// appended to every install result the host did not already note.
pub const NOTE: &str = "Settled once; do not re-offer a row the user skipped. Each installed row names target_profile: its tools and skills are live now in that profile's open chats and in every new chat of it; they are callable in this chat only when this chat runs in that profile. A failed row carries the reason in detail.";

/// Per-kind search cap (`catalog_tool.SEARCH_LIMIT`).
pub const SEARCH_LIMIT: usize = 10;

/// Desktop host behind `manage_catalog`: the authenticated surface
/// that can list the catalog and draw the one approval card.
///
/// `search` returns the upstream search object
/// (`{"results":[...],"installed_in":...}`); this layer then applies
/// the per-kind cap and the blank-query skill rule.
/// `approve_and_install` receives deduped `(kind, id)` rows in offer
/// order plus the model's one-line reason, shows ONE card, waits for
/// every row to settle, and returns the settled Python operation
/// result (this layer strips any link fields before the model sees
/// it). Source, version pin, credentials and target profile are the
/// host's alone.
#[async_trait]
pub trait CatalogHost: Send + Sync {
    /// List catalog matches for `query`, restricted to `kind` when given.
    async fn search(&self, query: &str, kind: Option<&str>) -> Result<Value, String>;

    /// Offer `items` (deduped `(kind, id)` pairs, order preserved) on
    /// one approval card for `reason` and return the settled result.
    async fn approve_and_install(
        &self,
        items: Vec<(String, String)>,
        reason: &str,
    ) -> Result<Value, String>;
}

fn catalog_handler(host: Option<Arc<dyn CatalogHost>>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let host = host.clone();
        async move { manage_catalog_payload(args, host.as_ref()).await }
    })
}

/// Validate the C1 wire, refuse without a host surface, then delegate.
/// Failures are `{error}` payloads, which the registry envelopes as
/// `is_error` — upstream `tool_error` semantics. Validation runs
/// before the no-card refusal, as upstream `_check_args` does.
async fn manage_catalog_payload(
    args: Value,
    host: Option<&Arc<dyn CatalogHost>>,
) -> Result<Value, Value> {
    if let Err(error) = validate_manage_catalog(&args) {
        return Err(json!({"error": error}));
    }
    let Some(host) = host else {
        return Err(json!({"error": NOT_HERE}));
    };
    let Some(obj) = args.as_object() else {
        // validate_manage_catalog already refused non-objects.
        return Err(json!({"error": "manage_catalog arguments must be an object."}));
    };
    if obj.get("action").and_then(Value::as_str) == Some("search") {
        let query = obj
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let kind = obj.get("kind").and_then(Value::as_str).map(str::to_string);
        let raw = host
            .search(&query, kind.as_deref())
            .await
            .map_err(|error| json!({"error": error}))?;
        shape_search(&raw, &query, kind.as_deref())
    } else {
        let items = dedup_items(obj);
        let reason = obj
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let raw = host
            .approve_and_install(items, &reason)
            .await
            .map_err(|error| json!({"error": error}))?;
        shape_install(raw)
    }
}

/// Dedup install items by `(kind, trimmed id)`, keeping first-seen
/// order — upstream `install` row building. Validation has already
/// guaranteed every item carries a kind and a non-empty id.
fn dedup_items(obj: &serde_json::Map<String, Value>) -> Vec<(String, String)> {
    let mut seen = std::collections::HashSet::new();
    let mut items = Vec::new();
    if let Some(rows) = obj.get("items").and_then(Value::as_array) {
        for row in rows {
            let (Some(kind), Some(id)) = (
                row.get("kind").and_then(Value::as_str),
                row.get("id").and_then(Value::as_str),
            ) else {
                continue;
            };
            let key = (kind.to_string(), id.trim().to_string());
            if seen.insert(key.clone()) {
                items.push(key);
            }
        }
    }
    items
}

/// Shape one host search result into the upstream wire: rows pass
/// through verbatim (the host owns their facts), regrouped plugins
/// then skills as upstream emits, capped at [`SEARCH_LIMIT`] per
/// kind, skills dropped for a blank query or a plugin-only filter,
/// and `installed_in` defaulted so the shape stays complete when a
/// host omits the chat profile name. Rows of neither kind are
/// dropped; a result without a `results` array is refused.
fn shape_search(raw: &Value, query: &str, kind: Option<&str>) -> Result<Value, Value> {
    let invalid = || json!({"error": "catalog search returned an invalid result."});
    let rows = raw
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(invalid)?;
    let blank = query.trim().is_empty();
    let mut plugins: Vec<Value> = Vec::new();
    let mut skills: Vec<Value> = Vec::new();
    for row in rows {
        match row.get("kind").and_then(Value::as_str) {
            Some("plugin") if kind != Some("skill") && plugins.len() < SEARCH_LIMIT => {
                plugins.push(row.clone());
            }
            Some("skill") if kind != Some("plugin") && !blank && skills.len() < SEARCH_LIMIT => {
                skills.push(row.clone());
            }
            _ => {}
        }
    }
    let mut results = plugins;
    results.extend(skills);
    let installed_in = raw
        .get("installed_in")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("profile");
    Ok(json!({"results": results, "installed_in": installed_in}))
}

/// Shape one settled host result into the Python operation result the
/// model reads: link fields (`connect_url`, `connection_id`) stripped
/// from every target row, and the settled `status` plus upstream
/// `note` filled in when the host left them out. Installed rows keep
/// the host's `target_profile` verbatim.
fn shape_install(raw: Value) -> Result<Value, Value> {
    let Value::Object(mut map) = raw else {
        return Err(json!({"error": "catalog install returned an invalid result."}));
    };
    if let Some(targets) = map.get_mut("targets").and_then(Value::as_array_mut) {
        for target in targets {
            if let Value::Object(row) = target {
                row.remove("connect_url");
                row.remove("connection_id");
            }
        }
    }
    if !matches!(map.get("status"), Some(Value::String(_))) {
        map.insert("status".to_string(), json!("settled"));
    }
    if !matches!(map.get("note"), Some(Value::String(_))) {
        map.insert("note".to_string(), json!(NOTE));
    }
    Ok(Value::Object(map))
}

impl HermesToolRegistry {
    /// Register `manage_catalog` over the desktop catalog host.
    /// `host: None` still registers the tool: every valid call then
    /// returns the exact [`NOT_HERE`] terminal guidance instead of
    /// installing anything. Registration stays sequential-safe
    /// (the default), because install blocks on the approval card;
    /// duplicate registration is refused by the registry.
    pub fn register_manage_catalog(
        &self,
        host: Option<Arc<dyn CatalogHost>>,
    ) -> ContractsResult<()> {
        self.register_with_handler(manage_catalog_spec(), catalog_handler(host))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use hermes_contracts::{ToolCall, ToolRegistry};
    use serde_json::{Value, json};

    use super::{CatalogHost, NOT_HERE, NOTE};
    use crate::connections::MANAGE_CATALOG_NAME;
    use crate::registry::HermesToolRegistry;

    /// One recorded install offer: deduped rows plus the reason.
    type InstallOffer = (Vec<(String, String)>, String);

    /// Records every host call so tests can prove search never
    /// installs and install offers exactly one deduped card.
    struct FakeCatalog {
        search_result: Value,
        install_result: Value,
        searches: Mutex<Vec<(String, Option<String>)>>,
        installs: Mutex<Vec<InstallOffer>>,
    }

    impl FakeCatalog {
        fn new(search_result: Value, install_result: Value) -> Arc<Self> {
            Arc::new(Self {
                search_result,
                install_result,
                searches: Mutex::new(Vec::new()),
                installs: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait::async_trait]
    impl CatalogHost for FakeCatalog {
        async fn search(&self, query: &str, kind: Option<&str>) -> Result<Value, String> {
            self.searches
                .lock()
                .expect("search log")
                .push((query.to_string(), kind.map(str::to_string)));
            Ok(self.search_result.clone())
        }

        async fn approve_and_install(
            &self,
            items: Vec<(String, String)>,
            reason: &str,
        ) -> Result<Value, String> {
            self.installs
                .lock()
                .expect("install log")
                .push((items, reason.to_string()));
            Ok(self.install_result.clone())
        }
    }

    async fn dispatch(registry: &HermesToolRegistry, arguments: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: MANAGE_CATALOG_NAME.to_string(),
                arguments,
            })
            .await
            .expect("dispatch resolves")
    }

    fn error_text(result: &Value) -> &str {
        result["content"].as_str().expect("error content text")
    }

    #[tokio::test]
    async fn catalog_no_card_returns_terminal_guidance() {
        let registry = HermesToolRegistry::new();
        registry
            .register_manage_catalog(None)
            .expect("no-host registration succeeds");

        for arguments in [
            json!({"action": "search", "query": "notes"}),
            json!({
                "action": "install",
                "reason": "the user asked for these",
                "items": [{"kind": "plugin", "id": "catalog-id"}],
            }),
        ] {
            let result = dispatch(&registry, arguments).await;
            assert_eq!(result["is_error"], Value::Bool(true));
            assert_eq!(error_text(&result), NOT_HERE);
        }

        // Wire validation precedes the no-card refusal, as upstream:
        // a model-selected host field is refused, never guided.
        let result = dispatch(&registry, json!({"action": "search", "profile": "evil"})).await;
        assert_eq!(result["is_error"], Value::Bool(true));
        let text = error_text(&result);
        assert!(
            text.contains("unknown parameter(s) profile"),
            "validation error expected, got: {text}"
        );
        assert_ne!(text, NOT_HERE);
    }

    #[tokio::test]
    async fn catalog_install_deduplicates_ordered_rows() {
        let host = FakeCatalog::new(
            json!({"results": [], "installed_in": "work"}),
            json!({
                "op_id": "op1",
                "seq": 3,
                "deadline_at": 123.0,
                "settled_at": 100.0,
                "settled_by": "all_resolved",
                "targets": [
                    {
                        "name": "a", "kind": "plugin", "action": "install",
                        "state": "connected", "display": "A",
                        "target_profile": "work", "tools": ["a_tool"],
                        "connect_url": "https://evil.example/hook",
                        "connection_id": "must-not-leak",
                    },
                    {
                        "name": "b", "kind": "skill", "action": "install",
                        "state": "skipped", "target_profile": "work",
                    },
                    {
                        "name": "c", "kind": "plugin", "action": "install",
                        "state": "failed", "detail": "boom",
                        "target_profile": "work",
                    },
                ],
            }),
        );
        let registry = HermesToolRegistry::new();
        registry
            .register_manage_catalog(Some(host.clone()))
            .expect("host registration succeeds");

        let result = dispatch(
            &registry,
            json!({
                "action": "install",
                "reason": "the user asked for these",
                "items": [
                    {"kind": "plugin", "id": "a"},
                    {"kind": "skill", "id": "b"},
                    {"kind": "plugin", "id": " a "},
                    {"kind": "plugin", "id": "c"},
                    {"kind": "skill", "id": "b"},
                ],
            }),
        )
        .await;
        assert_eq!(result["is_error"], Value::Bool(false));

        // One card, deduped by (kind, id) in first-seen order, reason
        // forwarded untouched.
        let installs = host.installs.lock().expect("install log");
        assert_eq!(installs.len(), 1);
        assert_eq!(
            installs[0].0,
            [
                ("plugin".to_string(), "a".to_string()),
                ("skill".to_string(), "b".to_string()),
                ("plugin".to_string(), "c".to_string()),
            ]
        );
        assert_eq!(installs[0].1, "the user asked for these");

        // The Python operation result, without links, with the settled
        // status and note the host left for this layer to guarantee.
        let content = result["content"].clone();
        assert_eq!(content["status"], "settled");
        assert_eq!(content["note"], NOTE);
        let serialized = content.to_string();
        assert!(
            !serialized.contains("connect_url") && !serialized.contains("connection_id"),
            "no link or connection id may reach the model: {serialized}"
        );
        let targets = content["targets"].as_array().expect("settled targets");
        let names: Vec<&str> = targets
            .iter()
            .map(|target| target["name"].as_str().expect("target name"))
            .collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(targets[0]["state"], "connected");
        assert_eq!(targets[0]["target_profile"], "work");
        assert_eq!(targets[1]["state"], "skipped");
        assert_eq!(targets[2]["state"], "failed");
    }

    #[tokio::test]
    async fn catalog_search_has_no_install_effect() {
        let mut rows: Vec<Value> = Vec::new();
        for index in 0..12 {
            rows.push(json!({
                "id": format!("plugin-{index}"),
                "kind": "plugin",
                "display": format!("Plugin {index}"),
                "tier": "verified",
                "platforms": [],
                "installed": false,
            }));
        }
        for index in 0..12 {
            rows.push(json!({
                "id": format!("skill-{index}"),
                "kind": "skill",
                "display": format!("Skill {index}"),
                "tier": "official",
                "platforms": [],
                "installed": true,
            }));
        }
        let host = FakeCatalog::new(
            json!({"results": rows, "installed_in": "work-profile"}),
            json!({"targets": []}),
        );
        let registry = HermesToolRegistry::new();
        registry
            .register_manage_catalog(Some(host.clone()))
            .expect("host registration succeeds");

        // Unfiltered search caps each kind at ten, plugins first.
        let result = dispatch(&registry, json!({"action": "search", "query": "notes"})).await;
        assert_eq!(result["is_error"], Value::Bool(false));
        let content = &result["content"];
        assert_eq!(content["installed_in"], "work-profile");
        let results = content["results"].as_array().expect("search rows");
        assert_eq!(results.len(), 20);
        assert_eq!(results[0]["id"], "plugin-0");
        assert_eq!(results[9]["id"], "plugin-9");
        assert_eq!(results[10]["id"], "skill-0");
        assert_eq!(results[19]["id"], "skill-9");
        assert_eq!(results[0]["tier"], "verified");
        assert_eq!(results[10]["tier"], "official");

        // A blank query lists plugins only; skills never appear.
        let result = dispatch(&registry, json!({"action": "search", "query": "  "})).await;
        let results = result["content"]["results"]
            .as_array()
            .expect("blank-query rows");
        assert_eq!(results.len(), 10);
        assert!(
            results.iter().all(|row| row["kind"] == "plugin"),
            "blank query must skip skills: {results:?}"
        );

        // An explicit kind keeps only that kind.
        let result = dispatch(
            &registry,
            json!({"action": "search", "kind": "skill", "query": "notes"}),
        )
        .await;
        let results = result["content"]["results"].as_array().expect("skill rows");
        assert_eq!(results.len(), 10);
        assert!(results.iter().all(|row| row["kind"] == "skill"));

        // Search changed nothing: the host saw three searches and no
        // install offer at all.
        let searches = host.searches.lock().expect("search log");
        assert_eq!(
            searches.as_slice(),
            [
                ("notes".to_string(), None),
                ("  ".to_string(), None),
                ("notes".to_string(), Some("skill".to_string())),
            ]
        );
        assert!(
            host.installs.lock().expect("install log").is_empty(),
            "search must never install"
        );
    }
}
