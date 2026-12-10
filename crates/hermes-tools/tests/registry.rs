//! Registry contract tests: register / list / describe / definitions /
//! dispatch pipeline against `hermes_contracts::ToolRegistry`.

use hermes_contracts::{ContractsError, ToolCall, ToolRegistry, ToolSpec};
use hermes_tools::{HermesToolRegistry, handler_fn};
use serde_json::{Value, json};
use tempfile::TempDir;

fn tool_spec(name: &str) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: format!("tool {name}"),
        parameters: json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }),
    }
}

#[test]
fn register_list_describe_and_replace() {
    let registry = HermesToolRegistry::new();
    assert!(registry.list().is_empty());
    assert!(registry.describe("read_file").is_none());

    registry.register_file_read().unwrap();
    let described = registry
        .describe("read_file")
        .expect("read_file registered");
    assert_eq!(described.name, "read_file");
    assert_eq!(described.parameters["required"], json!(["path"]));
    // Exact-name lookup: the alias resolves only at dispatch.
    assert!(registry.describe("file_read").is_none());

    // Re-registering replaces the spec (contracts semantics).
    let mut replacement = tool_spec("read_file");
    replacement.description = "replaced".to_string();
    registry.register(replacement).unwrap();
    assert_eq!(registry.list().len(), 1);
    assert_eq!(
        registry.describe("read_file").unwrap().description,
        "replaced"
    );
}

#[test]
fn list_ordering_is_stable() {
    let registry = HermesToolRegistry::new();
    for name in ["zeta", "alpha", "mid"] {
        registry.register(tool_spec(name)).unwrap();
    }
    let names: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
    assert_eq!(names, ["alpha", "mid", "zeta"]);
    // Second read returns the identical order.
    let again: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
    assert_eq!(again, names);
}

#[test]
fn definitions_use_openai_function_shape() {
    let registry = HermesToolRegistry::new();
    registry.register_file_read().unwrap();
    registry.register(tool_spec("aaa_probe")).unwrap();

    let definitions = registry.definitions();
    assert_eq!(definitions.len(), 2);
    assert_eq!(definitions[0]["type"], json!("function"));
    assert_eq!(definitions[0]["function"]["name"], json!("aaa_probe"));
    let read_file = &definitions[1];
    assert_eq!(read_file["function"]["name"], json!("read_file"));
    assert_eq!(
        read_file["function"]["parameters"]["properties"]["path"]["type"],
        json!("string")
    );

    let subset = registry.definitions_for(&["read_file"]);
    assert_eq!(subset.len(), 1);
    assert_eq!(subset[0]["function"]["name"], json!("read_file"));
}

#[test]
fn register_rejects_invalid_specs() {
    let registry = HermesToolRegistry::new();

    let mut blank = tool_spec("x");
    blank.name = "   ".to_string();
    assert!(matches!(
        registry.register(blank),
        Err(ContractsError::InvalidInput(_))
    ));

    let mut bad_params = tool_spec("x");
    bad_params.parameters = json!("not-an-object");
    let err = registry.register(bad_params).unwrap_err();
    assert!(err.to_string().contains("must be an object"), "{err}");

    // Null parameters normalize to an empty object schema.
    let mut null_params = tool_spec("bare");
    null_params.parameters = Value::Null;
    registry.register(null_params).unwrap();
    let stored = registry.describe("bare").unwrap();
    assert_eq!(stored.parameters["type"], json!("object"));
    assert_eq!(stored.parameters["properties"], json!({}));
}

#[tokio::test]
async fn unknown_tool_returns_error_result_not_err() {
    let registry = HermesToolRegistry::new();
    let out = registry
        .dispatch(ToolCall {
            name: "does_not_exist".to_string(),
            arguments: json!({}),
        })
        .await
        .unwrap();
    assert_eq!(out["is_error"], json!(true));
    assert_eq!(out["error"], json!("Unknown tool: does_not_exist"));
    assert_eq!(out["content"], json!("Unknown tool: does_not_exist"));
}

#[tokio::test]
async fn dispatch_through_trait_object() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("a.txt");
    std::fs::write(&path, "via trait\n").unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_file_read().unwrap();

    let as_trait: &dyn ToolRegistry = &registry;
    let out = as_trait
        .dispatch(ToolCall {
            name: "read_file".to_string(),
            arguments: json!({"path": path.to_string_lossy()}),
        })
        .await
        .unwrap();
    assert_eq!(out["content"], json!("1|via trait"));
}

#[tokio::test]
async fn spec_only_tool_reports_missing_handler() {
    let registry = HermesToolRegistry::new();
    registry.register(tool_spec("bare")).unwrap();
    let out = registry
        .dispatch(ToolCall {
            name: "bare".to_string(),
            arguments: json!({"path": "/tmp/x"}),
        })
        .await
        .unwrap();
    assert_eq!(out["is_error"], json!(true));
    assert!(out["error"].as_str().unwrap().contains("has no handler"));
}

#[tokio::test]
async fn handler_panic_becomes_error_result() {
    let registry = HermesToolRegistry::new();
    registry
        .register_with_handler(
            tool_spec("explodes"),
            handler_fn(|_args| async move {
                panic!("boom from handler");
            }),
        )
        .unwrap();
    let out = registry
        .dispatch(ToolCall {
            name: "explodes".to_string(),
            arguments: json!({"path": "/tmp/x"}),
        })
        .await
        .unwrap();
    assert_eq!(out["is_error"], json!(true));
    let error = out["error"].as_str().unwrap();
    assert!(error.contains("Tool execution failed"), "{error}");
    assert!(error.contains("boom from handler"), "{error}");
}

#[tokio::test]
async fn execute_sequential_preserves_order() {
    let dir = TempDir::new().unwrap();
    let first = dir.path().join("first.txt");
    let second = dir.path().join("second.txt");
    std::fs::write(&first, "first\n").unwrap();
    std::fs::write(&second, "second\n").unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_file_read().unwrap();

    let results = registry
        .execute_sequential(vec![
            ToolCall {
                name: "read_file".to_string(),
                arguments: json!({"path": first.to_string_lossy()}),
            },
            ToolCall {
                name: "missing_tool".to_string(),
                arguments: json!({}),
            },
            ToolCall {
                name: "read_file".to_string(),
                arguments: json!({"path": second.to_string_lossy()}),
            },
        ])
        .await;

    assert_eq!(results.len(), 3);
    assert_eq!(results[0]["content"], json!("1|first"));
    assert_eq!(results[0]["is_error"], json!(false));
    assert_eq!(results[1]["is_error"], json!(true));
    assert_eq!(results[1]["error"], json!("Unknown tool: missing_tool"));
    assert_eq!(results[2]["content"], json!("1|second"));
    assert_eq!(results[2]["is_error"], json!(false));
}

#[tokio::test]
async fn execute_sequential_free_function_matches() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("a.txt");
    std::fs::write(&path, "free\n").unwrap();
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_file_read().unwrap();

    let as_trait: &dyn ToolRegistry = &registry;
    let results = hermes_tools::execute_sequential(
        as_trait,
        vec![ToolCall {
            name: "read_file".to_string(),
            arguments: json!({"path": path.to_string_lossy()}),
        }],
    )
    .await;
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["content"], json!("1|free"));
}
