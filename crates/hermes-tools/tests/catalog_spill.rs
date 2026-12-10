//! Wave 2 catalog + spill tests: BM25 helpers over a live registry,
//! budgeted listings, and spillover through the batch executors.
//! Every spill directory is a per-test `TempDir` subpath.

use hermes_contracts::{ToolCall, ToolRegistry, ToolSpec};
use hermes_tools::{
    BudgetConfig, ExecutorOptions, HermesToolRegistry, SpillConfig, enforce_turn_budget,
    handler_fn, maybe_spill,
};
use serde_json::{Value, json};
use tempfile::TempDir;

fn spec(name: &str, description: &str, needle_param: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        parameters: json!({
            "type": "object",
            "properties": {needle_param: {"type": "string"}},
            "required": []
        }),
    }
}

fn catalog_registry() -> HermesToolRegistry {
    let registry = HermesToolRegistry::new();
    for (name, description) in [
        ("send_gmail_email", "Send an email message via Gmail."),
        (
            "create_incident",
            "Create an incident record for email outages.",
        ),
        ("incident_report", "Report on incident trends."),
        ("list_issues", "List issues in the tracker."),
        ("create_issue", "Create a brand new issue record."),
        ("delete_issue", "Delete an issue permanently."),
    ] {
        registry.register(spec(name, description, "path")).unwrap();
    }
    registry.register_file_read().unwrap();
    registry
}

#[test]
fn registry_search_describe_helpers() {
    let registry = catalog_registry();

    let hits = registry.search_tools("send gmail email", 5);
    assert_eq!(hits.len(), 1, "gate token admits only the gmail tool");
    assert_eq!(hits[0].name, "send_gmail_email");

    let hits = registry.search_tools("create issue", 5);
    assert!(!hits.is_empty());
    assert!(
        hits.iter()
            .take(2)
            .any(|hit| hit.name == "create_issue" || hit.name == "list_issues"),
        "{hits:?}"
    );

    let schema = registry.describe_tool("read_file").expect("described");
    assert_eq!(schema["function"]["name"], json!("read_file"));
    assert!(
        registry.describe_tool("tool_search").is_none(),
        "bridge tools are not registered yet"
    );
    assert!(
        registry
            .list()
            .iter()
            .all(|spec| spec.name != "tool_search"),
        "search is a helper, not a wire tool"
    );
}

#[test]
fn listing_fits_budget_or_degrades() {
    let registry = catalog_registry();
    let (text, form) = registry.catalog_listing(4000);
    assert_eq!(form, "full");
    let text = text.expect("fits");
    assert!(
        text.contains("- send_gmail_email: Send an email message via Gmail."),
        "{text}"
    );

    // One token under the full-listing cost must degrade (never
    // silently overflow the budget).
    let full_tokens = (text.chars().count() as f64 / 4.0).ceil() as usize;
    let (shrunk, shrunk_form) = registry.catalog_listing(full_tokens - 1);
    assert_ne!(shrunk_form, "full");
    if let Some(text) = &shrunk {
        let tokens = (text.chars().count() as f64 / 4.0).ceil() as usize;
        assert!(tokens < full_tokens, "listing overflowed its budget");
    }

    let (text, form) = registry.catalog_listing(1);
    assert_eq!(form, "none");
    assert!(text.is_none());
}

// --- spill ---

fn big_probe_registry(spill_dir: std::path::PathBuf, budget: BudgetConfig) -> HermesToolRegistry {
    let registry = HermesToolRegistry::with_base_dir(".")
        .with_spill_config(Some(SpillConfig::new(spill_dir).with_budget(budget)));
    registry
        .register_with_handler(
            ToolSpec {
                name: "big_probe".to_string(),
                description: "returns a large string".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {"size": {"type": "integer"}},
                    "required": []
                }),
            },
            handler_fn(|args: Value| async move {
                let size = args.get("size").and_then(Value::as_u64).unwrap_or(0) as usize;
                Ok(json!({"content": "x".repeat(size)}))
            }),
        )
        .unwrap();
    registry
}

fn big_call(size: u64) -> ToolCall {
    ToolCall {
        name: "big_probe".to_string(),
        arguments: json!({"size": size}),
    }
}

#[tokio::test]
async fn oversized_result_spills_with_preview_via_executor() {
    let dir = TempDir::new().unwrap();
    let spill_dir = dir.path().join("tool-spills");
    let mut budget = BudgetConfig::default();
    budget.tool_overrides.insert("big_probe".to_string(), 100);
    let registry = big_probe_registry(spill_dir.clone(), budget);

    let results = registry
        .execute_concurrent(vec![big_call(5_000)], ExecutorOptions::default())
        .await;
    let envelope = &results[0];
    assert_eq!(envelope["is_error"], json!(false), "{envelope}");
    let content = envelope["content"].as_str().unwrap();
    assert!(content.contains("<persisted-output>"), "{content}");
    assert!(content.contains("Full output saved to:"), "{content}");
    assert!(content.contains("Preview (first"), "{content}");

    let spill_path = envelope["spill_path"]
        .as_str()
        .expect("spill_path")
        .to_string();
    assert!(spill_path.starts_with(&spill_dir.to_string_lossy().to_string()));
    let saved = std::fs::read_to_string(&spill_path).expect("spill file exists");
    assert!(saved.contains(&"x".repeat(5_000)), "full payload preserved");
    assert!(
        saved.contains("\"is_error\":false"),
        "envelope JSON preserved verbatim"
    );
    assert!(envelope["original_chars"].as_u64().unwrap() > 5_000);
}

#[tokio::test]
async fn under_threshold_stays_inline_and_creates_no_file() {
    let dir = TempDir::new().unwrap();
    let spill_dir = dir.path().join("spills");
    let mut budget = BudgetConfig::default();
    budget.tool_overrides.insert("big_probe".to_string(), 100);
    let registry = big_probe_registry(spill_dir.clone(), budget);

    let results = registry
        .execute_concurrent(vec![big_call(50)], ExecutorOptions::default())
        .await;
    assert_eq!(results[0]["content"], json!("x".repeat(50)));
    assert!(results[0].get("spill_path").is_none());
    assert!(
        !spill_dir.exists(),
        "no spill directory created for inline results"
    );
}

#[tokio::test]
async fn read_file_is_pinned_and_never_spills() {
    let dir = TempDir::new().unwrap();
    let spill_dir = dir.path().join("spills");
    let registry = HermesToolRegistry::with_base_dir(dir.path())
        .with_spill_config(Some(SpillConfig::new(spill_dir)));
    // Replace read_file's handler with an oversized producer: the
    // pinned inf threshold must still keep it inline.
    registry
        .register_with_handler(
            ToolSpec {
                name: "read_file".to_string(),
                description: "oversized producer".to_string(),
                parameters: json!({"type": "object", "properties": {}, "required": []}),
            },
            handler_fn(|_args: Value| async move { Ok(json!({"content": "y".repeat(200_000)})) }),
        )
        .unwrap();

    let results = registry
        .execute_segmented(
            vec![ToolCall {
                name: "read_file".to_string(),
                arguments: json!({}),
            }],
            ExecutorOptions::default(),
        )
        .await;
    assert!(results[0].get("spill_path").is_none(), "{results:?}");
    assert_eq!(results[0]["content"].as_str().unwrap().len(), 200_000);
}

#[tokio::test]
async fn spill_write_failure_falls_back_to_inline_truncation() {
    let dir = TempDir::new().unwrap();
    // The "spill dir" is an existing regular file: creation must fail
    // and degrade to the inline truncated form, never a dropped batch.
    let not_a_dir = dir.path().join("not-a-dir");
    std::fs::write(&not_a_dir, "occupied").unwrap();
    let mut budget = BudgetConfig::default();
    budget.tool_overrides.insert("big_probe".to_string(), 100);
    let registry = big_probe_registry(not_a_dir, budget);

    let results = registry
        .execute_concurrent(vec![big_call(5_000)], ExecutorOptions::default())
        .await;
    let content = results[0]["content"].as_str().unwrap();
    assert!(
        content.contains("[Truncated: tool response was"),
        "{content}"
    );
    assert!(content.chars().count() < 5_000, "fallback is bounded");
    assert!(results[0].get("spill_path").is_none());
}

#[tokio::test]
async fn options_spill_overrides_registry_spill() {
    let dir = TempDir::new().unwrap();
    let registry_dir = dir.path().join("registry-spills");
    let options_dir = dir.path().join("options-spills");
    let mut budget = BudgetConfig::default();
    budget.tool_overrides.insert("big_probe".to_string(), 100);
    let registry = big_probe_registry(registry_dir.clone(), budget.clone());

    let options = ExecutorOptions::default()
        .with_spill(Some(SpillConfig::new(&options_dir).with_budget(budget)));
    let results = registry
        .execute_concurrent(vec![big_call(2_000)], options)
        .await;
    let spill_path = results[0]["spill_path"].as_str().unwrap();
    assert!(
        spill_path.starts_with(&options_dir.to_string_lossy().to_string()),
        "{spill_path}"
    );
    assert!(!registry_dir.exists());
}

#[test]
fn maybe_spill_direct_contract() {
    let dir = TempDir::new().unwrap();
    let config = SpillConfig::new(dir.path().join("spills"));
    assert_eq!(
        maybe_spill("small", "anything", "id1", &config),
        hermes_tools::SpillOutcome::Inline("small".to_string())
    );
    let big = "z".repeat(150_000);
    match maybe_spill(&big, "terminal", "call_9", &config) {
        hermes_tools::SpillOutcome::Spilled {
            message,
            path,
            original_chars,
        } => {
            assert_eq!(original_chars, 150_000);
            assert!(message.contains("150,000 characters"));
            assert_eq!(std::fs::read_to_string(&path).unwrap(), big);
            assert!(
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("call_9")
            );
        }
        other => panic!("expected Spilled, got {other:?}"),
    }
}

#[test]
fn enforce_turn_budget_spills_largest_first_until_fit() {
    let dir = TempDir::new().unwrap();
    let spill_dir = dir.path().join("spills");
    let config = SpillConfig::new(&spill_dir).with_budget(BudgetConfig {
        turn_budget: 2_000,
        preview_size: 100,
        ..BudgetConfig::default()
    });
    let envelopes = vec![
        json!({"content": "a".repeat(4_000), "is_error": false}),
        json!({"content": "b".repeat(4_000), "is_error": false}),
    ];
    let enforced = enforce_turn_budget(envelopes, &config);
    let total: usize = enforced
        .iter()
        .map(|value| serde_json::to_string(value).unwrap().chars().count())
        .sum();
    assert!(total <= 2_000, "total {total} still over budget");
    // Both had to spill: after the first, the turn is still over
    // budget, so the loop continues to the second.
    for envelope in &enforced {
        assert!(
            envelope["content"]
                .as_str()
                .unwrap()
                .contains("<persisted-output>"),
            "{envelope}"
        );
        let path = envelope["spill_path"].as_str().expect("spill_path");
        assert!(std::path::Path::new(path).exists(), "{path}");
    }

    // Under budget: untouched.
    let small = vec![json!({"content": "tiny", "is_error": false})];
    let config = SpillConfig::new(&spill_dir);
    assert_eq!(enforce_turn_budget(small.clone(), &config), small);
}
