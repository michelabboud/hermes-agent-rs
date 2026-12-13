use serde_json::{Value, json};

pub(crate) const MISSING_TOOL_RESULT: &str =
    "The tool result was not recorded before the turn ended.";

/// Convert a copy of the transcript to Chat Completions tool-call shape.
/// Anthropic and Responses translate from this shape into their own wire items.
pub(crate) fn normalize_tool_calls(messages: &[Value]) -> Vec<Value> {
    let mut messages = messages.to_vec();
    for message in &mut messages {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        if calls.is_empty() {
            message
                .as_object_mut()
                .expect("assistant object")
                .remove("tool_calls");
            continue;
        }
        for call in calls.iter_mut().filter_map(Value::as_object_mut) {
            if !call.get("function").is_some_and(Value::is_object) {
                if !call.get("name").is_some_and(Value::is_string) {
                    // A Chat Completions custom tool has no function object.
                    continue;
                }
                let name = call.remove("name").expect("checked tool name");
                let arguments = call.remove("arguments").unwrap_or(Value::Null);
                call.insert(
                    "function".to_owned(),
                    json!({"name": name, "arguments": arguments}),
                );
            }
            call.entry("type").or_insert_with(|| json!("function"));
            if let Some(function) = call.get_mut("function").and_then(Value::as_object_mut) {
                let args = function.entry("arguments").or_insert(Value::Null);
                *args = match &*args {
                    Value::String(_) => continue,
                    Value::Null => json!("{}"),
                    other => Value::String(other.to_string()),
                };
            }
        }
    }
    messages
}
