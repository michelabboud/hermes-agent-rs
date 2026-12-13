use std::collections::HashSet;

use serde_json::{Value, json};

pub(crate) const MISSING_TOOL_RESULT: &str =
    "The tool's outcome is unknown. The tool may have run before its result could be recorded.";

pub(crate) fn raw_tool_id(id: &Value) -> String {
    match id {
        Value::String(id) if !id.trim().is_empty() => id.clone(),
        Value::Number(id) => id.to_string(),
        _ => String::new(),
    }
}

pub(crate) fn unique_tool_id(seen: &mut HashSet<String>, base: &str) -> String {
    let base = if base.trim().is_empty() {
        "tool_0"
    } else {
        base
    };
    let mut id = base.to_owned();
    let mut suffix = 1;
    while !seen.insert(id.clone()) {
        id = format!("{base}_dup{suffix}");
        suffix += 1;
    }
    id
}

/// Track original ids until their results are matched. Repeated ids in a
/// stored batch are paired in dispatch order.
#[derive(Default)]
pub(crate) struct ToolPairs {
    seen: HashSet<String>,
    pending: Vec<(String, String)>,
}

impl ToolPairs {
    pub(crate) fn call(&mut self, raw: &Value, sanitize: impl FnOnce(&str) -> String) -> String {
        let raw = raw_tool_id(raw);
        let wire = unique_tool_id(&mut self.seen, &sanitize(&raw));
        self.pending.push((raw, wire.clone()));
        wire
    }

    /// Like [`Self::call`] for Mistral, which accepts exactly nine ASCII letters
    /// and digits. Foreign ids are numbered in transcript order.
    pub(crate) fn call_mistral(&mut self, raw: &Value) -> String {
        let raw = raw_tool_id(raw);
        let valid = raw.len() == 9 && raw.bytes().all(|byte| byte.is_ascii_alphanumeric());
        let mut wire = raw.clone();
        let mut number = self.seen.len();
        if !valid || !self.seen.insert(wire.clone()) {
            loop {
                wire = format!("{number:09}");
                if self.seen.insert(wire.clone()) {
                    break;
                }
                number += 1;
            }
        }
        self.pending.push((raw, wire.clone()));
        wire
    }

    pub(crate) fn result(&mut self, raw: &Value) -> Option<String> {
        let raw = raw_tool_id(raw);
        let index = self.pending.iter().position(|(id, _)| id == &raw)?;
        Some(self.pending.remove(index).1)
    }

    pub(crate) fn missing(&mut self) -> impl Iterator<Item = String> + '_ {
        self.pending.drain(..).map(|(_, wire)| wire)
    }
}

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
