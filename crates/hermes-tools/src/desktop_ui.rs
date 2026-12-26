//! Base desktop UI event, read-only pane, and reaction tools (plan 10 D08a, D08e).
//!
//! Ports the desktop-only bridge helpers from Python `tools/desktop_ui.py`
//! (`user_enabled`, `passthrough_json`) together with the five base
//! `desktop_ui` tool schemas, validations, and error messages:
//! `focus_pane`, `show_tip`, `close_terminal`, `read_terminal`, and
//! `read_window_below`, plus the opt-in `react_to_message` tool from
//! `tools/react_to_message_tool.py`.
//!
//! Registration runs exclusively through
//! [`HermesToolRegistry::register_desktop_ui_base`] and
//! [`HermesToolRegistry::register_desktop_reaction`] after the gateway has
//! authenticated a desktop-capable peer. Tools route window events and
//! server requests through the caller-supplied [`DesktopUi`] seam; this
//! module never spawns processes or inspects OS windows directly.

use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::{ContractsResult, ToolSpec};
use serde_json::{Map, Value, json};

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Canonical tool name for revealing a desktop pane.
pub const FOCUS_PANE_NAME: &str = "focus_pane";
/// Canonical tool name for showing an anchored tip bubble.
pub const SHOW_TIP_NAME: &str = "show_tip";
/// Canonical tool name for hiding an owned agent terminal tab.
pub const CLOSE_TERMINAL_NAME: &str = "close_terminal";
/// Canonical tool name for reading the in-app terminal buffer.
pub const READ_TERMINAL_NAME: &str = "read_terminal";
/// Canonical tool name for identifying the OS window underneath Hermes.
pub const READ_WINDOW_BELOW_NAME: &str = "read_window_below";
/// Canonical tool name for reacting to a message in the desktop app.
pub const REACT_TO_MESSAGE_NAME: &str = "react_to_message";

/// Supported desktop panes for `focus_pane` (Python `PANES`).
pub const PANES: &[&str] = &["chat", "files", "terminal", "review", "sessions"];
/// Supported tip anchor sides for `show_tip` (Python `SIDES`).
pub const TIP_SIDES: &[&str] = &["top", "right", "bottom", "left"];
/// Deadline for `terminal.read` and `window.read` renderer requests.
pub const READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Note returned by `close_terminal` (Python `ProcessRegistry.request_close_terminal`).
const CLOSE_TERMINAL_NOTE: &str = "Closed the read-only terminal tab. The process was not killed; its output remains available and the user can reopen the tab from the status stack.";
const CLOSE_TERMINAL_UNAVAILABLE: &str =
    "close_terminal is only available in the Hermes desktop app.";
const FOCUS_PANE_UNAVAILABLE: &str = "Pane focus is only available in the Hermes desktop app.";
const SHOW_TIP_UNAVAILABLE: &str = "tip is only available in the Hermes desktop app.";
const READ_TERMINAL_EMPTY: &str = "No in-app terminal answered: nothing is open, or the bridge timed out. If the terminal pane IS open, the desktop app may be older than this backend — update it and retry.";
const READ_WINDOW_BELOW_EMPTY: &str = "Could not determine the window underneath (the desktop app did not answer, or window enumeration is unavailable on this system).";

/// Match Python `tools/registry.py::_MAX_TOOL_ERROR_CHARS`.
const MAX_TOOL_ERROR_CHARS: usize = 2048;
const TOOL_ERROR_TRUNCATION_MARKER: &str = "… [truncated]";

/// Session-scoped desktop UI bridge implemented by the authenticated
/// gateway host (plan 10 D08a).
#[async_trait::async_trait]
pub trait DesktopUi: Send + Sync {
    /// Enqueue a window/session event for the owning renderer. Returns
    /// `true` only when the event was accepted for delivery (not proof
    /// that the renderer painted or focused anything).
    fn emit(&self, event: &str, payload: Value) -> bool;

    /// Send one server-to-renderer request and wait at most `timeout`.
    async fn ask(&self, method: &str, payload: Value, timeout: Duration) -> Result<Value, String>;

    /// Whether `process_id` identifies a currently visible agent terminal
    /// tab owned by this desktop session.
    fn owns_terminal(&self, process_id: &str) -> bool;
}

/// Persisted outcome returned by [`DesktopReactionWriter::set_reaction`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionWriteResult {
    pub row_id: i64,
    pub role: String,
    pub reactions: Vec<Value>,
}

/// Session-bound durable writer for agent message reactions (plan 10 D08e).
#[async_trait::async_trait]
pub trait DesktopReactionWriter: Send + Sync {
    /// Persist an agent reaction in the session's durable store.
    /// `Ok(None)` means no matching visible message row exists.
    /// `Err(msg)` is a storage or validation error.
    async fn set_reaction(
        &self,
        row_id: Option<i64>,
        messages_back: u64,
        emoji: &str,
    ) -> Result<Option<ReactionWriteResult>, String>;
}

impl HermesToolRegistry {
    /// Register the base `desktop_ui` tools bound to `ui` and gated by
    /// `config` (`display.in_app_tips`, default `true`). When
    /// `display.in_app_tips` evaluates to `false`, `show_tip` is omitted
    /// from the registry completely.
    pub fn register_desktop_ui_base(
        &self,
        ui: Arc<dyn DesktopUi>,
        config: &Value,
    ) -> ContractsResult<()> {
        self.register_with_handler(focus_pane_spec(), focus_pane_handler(Arc::clone(&ui)))?;
        if user_enabled(config, "in_app_tips", true) {
            self.register_with_handler(show_tip_spec(), show_tip_handler(Arc::clone(&ui)))?;
        }
        self.register_with_handler(
            close_terminal_spec(),
            close_terminal_handler(Arc::clone(&ui)),
        )?;
        self.register_with_handler(read_terminal_spec(), read_terminal_handler(Arc::clone(&ui)))?;
        self.register_with_handler(read_window_below_spec(), read_window_below_handler(ui))?;
        Ok(())
    }

    /// Register `react_to_message` bound to `ui` and `writer` when
    /// `display.message_reactions` evaluates to `true` (default `false`).
    /// When false or absent, the schema is omitted completely.
    pub fn register_desktop_reaction(
        &self,
        ui: Arc<dyn DesktopUi>,
        writer: Arc<dyn DesktopReactionWriter>,
        config: &Value,
    ) -> ContractsResult<()> {
        if !user_enabled(config, "message_reactions", false) {
            return Ok(());
        }
        self.register_with_handler(
            react_to_message_spec(),
            react_to_message_handler(ui, writer),
        )
    }
}

/// Read a desktop Appearance switch from `display.<key>` in `config`,
/// matching Python `tools.desktop_ui.user_enabled`. Missing or non-object
/// `display`, or a missing `key`, falls back to `default`.
pub fn user_enabled(config: &Value, key: &str, default: bool) -> bool {
    let Some(display) = config.get("display").and_then(Value::as_object) else {
        return default;
    };
    let Some(value) = display.get(key) else {
        return default;
    };
    python_truthy(value)
}

/// Decode a desktop bridge `ValueResult` (`{"value": "<JSON>"}`) or raw
/// JSON string, passing parsed JSON through and wrapping non-JSON text
/// as `{"text": ...}` (matching Python `tools.desktop_ui.passthrough_json`).
pub fn passthrough_json(raw: Value) -> Value {
    let inner = match raw {
        Value::Object(mut map) => {
            if let Some(value) = map.remove("value") {
                value
            } else {
                return Value::Object(map);
            }
        }
        other => other,
    };
    match inner {
        Value::String(text) => match serde_json::from_str::<Value>(&text) {
            Ok(parsed) => parsed,
            Err(_) => json!({"text": text}),
        },
        Value::Null => json!({"text": "null"}),
        other => other,
    }
}

fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(num) => num.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn bound_error_text(text: &str) -> String {
    if text.chars().count() <= MAX_TOOL_ERROR_CHARS {
        return text.to_string();
    }
    let prefix: String = text.chars().take(MAX_TOOL_ERROR_CHARS).collect();
    format!("{prefix}{TOOL_ERROR_TRUNCATION_MARKER}")
}

fn tool_error(message: impl AsRef<str>) -> Value {
    json!({"error": bound_error_text(message.as_ref())})
}

fn unwrap_answered(raw: Value, empty_error: &str) -> Value {
    match &raw {
        Value::Null => return tool_error(empty_error),
        Value::String(text) if text.is_empty() => return tool_error(empty_error),
        Value::Object(map) => match map.get("value") {
            None | Some(Value::Null) => return tool_error(empty_error),
            Some(Value::String(text)) if text.is_empty() => return tool_error(empty_error),
            _ => {}
        },
        _ => {}
    }
    passthrough_json(raw)
}

fn parse_floored_int(value: &Value, floor: i64) -> Option<Value> {
    match value {
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                Some(json!(i.max(floor)))
            } else if let Some(u) = num.as_u64() {
                let min = u64::try_from(floor).unwrap_or(0);
                Some(json!(u.max(min)))
            } else {
                None
            }
        }
        Value::String(text) => text.trim().parse::<i64>().ok().map(|i| json!(i.max(floor))),
        _ => None,
    }
}

struct ReadPaneErrors {
    not_integers: &'static str,
    fail_prefix: &'static str,
    empty: &'static str,
}

async fn read_pane(
    ui: &dyn DesktopUi,
    method: &str,
    args: &Value,
    window: &[(&str, &str, i64)],
    errors: ReadPaneErrors,
) -> Result<Value, Value> {
    let mut params = Map::new();
    for &(wire_key, arg_key, floor) in window {
        let Some(raw) = args.get(arg_key) else {
            continue;
        };
        if raw.is_null() {
            continue;
        }
        let Some(clamped) = parse_floored_int(raw, floor) else {
            return Ok(tool_error(errors.not_integers));
        };
        params.insert(wire_key.to_string(), clamped);
    }
    match ui.ask(method, Value::Object(params), READ_TIMEOUT).await {
        Ok(raw) => Ok(unwrap_answered(raw, errors.empty)),
        Err(err) => Ok(tool_error(format!("{}{err}", errors.fail_prefix))),
    }
}

fn focus_pane_spec() -> ToolSpec {
    ToolSpec {
        name: FOCUS_PANE_NAME.to_string(),
        description: "Show a desktop pane: chat, files, terminal, review (git diff) or sessions. Use when the user asks to see one; for URLs/files use desktop_preview.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "pane": {
                    "type": "string",
                    "enum": PANES,
                    "description": "Which pane to reveal.",
                },
            },
            "required": ["pane"],
        }),
    }
}

fn focus_pane_call(ui: &dyn DesktopUi, args: &Value) -> Value {
    let name = args
        .get("pane")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if !PANES.contains(&name.as_str()) {
        return tool_error(format!("pane must be one of: {}.", PANES.join(", ")));
    }
    if ui.emit("pane.reveal", json!({"pane": name})) {
        json!({"success": true, "pane": name})
    } else {
        tool_error(FOCUS_PANE_UNAVAILABLE)
    }
}

fn focus_pane_handler(ui: Arc<dyn DesktopUi>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        async move { Ok(focus_pane_call(ui.as_ref(), &args)) }
    })
}

fn show_tip_spec() -> ToolSpec {
    ToolSpec {
        name: SHOW_TIP_NAME.to_string(),
        description: "Point at one desktop UI element with a small arrow bubble (no dimming or tour). For when a sentence is clearer with a finger on its subject. Get selectors from tour(action='targets'), prefer stable:true, never guess. One tip at a time (new replaces last); say the same thing in chat too — the bubble is a pointer, not the message. Sparingly: a bubble every turn stops being read.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The one-sentence bubble text.",
                },
                "selector": {
                    "type": "string",
                    "description": "Selector from tour targets.",
                },
                "title": {
                    "type": "string",
                    "description": "Optional heading.",
                },
                "side": {
                    "type": "string",
                    "enum": TIP_SIDES,
                    "description": "Omit for 'top'; flips at screen edges.",
                },
            },
            "required": ["text", "selector"],
        }),
    }
}

fn show_tip_call(ui: &dyn DesktopUi, args: &Value) -> Value {
    let text = args
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let selector = args
        .get("selector")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let title = args
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let side = args
        .get("side")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if text.is_empty() {
        return tool_error("tip needs text — the one line the bubble says.");
    }
    if selector.is_empty() {
        return tool_error(
            "tip needs a selector to point at. Call tour(action='targets') to see what's on screen and prefer a target reporting stable: true.",
        );
    }
    if !side.is_empty() && !TIP_SIDES.contains(&side.as_str()) {
        return tool_error(format!("side must be one of: {}.", TIP_SIDES.join(", ")));
    }

    let mut payload = Map::new();
    payload.insert("selector".to_string(), Value::String(selector.clone()));
    payload.insert("text".to_string(), Value::String(text));
    if !title.is_empty() {
        payload.insert("title".to_string(), Value::String(title));
    }
    if !side.is_empty() {
        payload.insert("side".to_string(), Value::String(side));
    }

    if ui.emit("tip.show", Value::Object(payload)) {
        json!({"success": true, "selector": selector})
    } else {
        tool_error(SHOW_TIP_UNAVAILABLE)
    }
}

fn show_tip_handler(ui: Arc<dyn DesktopUi>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        async move { Ok(show_tip_call(ui.as_ref(), &args)) }
    })
}

fn close_terminal_spec() -> ToolSpec {
    ToolSpec {
        name: CLOSE_TERMINAL_NAME.to_string(),
        description: "Hide a background process's desktop terminal tab; the process keeps running. Tabs mirror terminal(background=true) runs. This does NOT kill the process — it only drops the tab/view; the output keeps buffering and the user can reopen it from the status stack. Use it to tidy up when a background process's live terminal is no longer worth showing. To actually stop the process, use process(action='kill') instead.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "process_id": {
                    "type": "string",
                    "description": "The background process's session id (from terminal(background=true) output or process(action='list')) whose tab should be closed.",
                },
            },
            "required": ["process_id"],
        }),
    }
}

fn close_terminal_call(ui: &dyn DesktopUi, args: &Value) -> Value {
    let pid = args
        .get("process_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if pid.is_empty() {
        return tool_error("process_id is required (the background process whose tab to close).");
    }
    if !ui.owns_terminal(&pid) {
        return json!({"status": "error", "error": CLOSE_TERMINAL_UNAVAILABLE});
    }
    if ui.emit("terminal.close", json!({"process_id": pid})) {
        json!({
            "status": "ok",
            "closed": pid,
            "note": CLOSE_TERMINAL_NOTE,
        })
    } else {
        json!({"status": "error", "error": CLOSE_TERMINAL_UNAVAILABLE})
    }
}

fn close_terminal_handler(ui: Arc<dyn DesktopUi>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        async move { Ok(close_terminal_call(ui.as_ref(), &args)) }
    })
}

fn read_terminal_spec() -> ToolSpec {
    ToolSpec {
        name: READ_TERMINAL_NAME.to_string(),
        description: "Read the in-app terminal pane beside this chat. No args = visible screen + total_lines; page scrollback with start_line (0 = oldest) + count. JSON: {total_lines, start, end, viewport_rows, cursor_row, text}.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "start_line": {
                    "type": "integer",
                    "description": "0-indexed first line (0 = oldest). Omit for the visible screen.",
                },
                "count": {
                    "type": "integer",
                    "description": "Lines to read from start_line. Defaults to the visible row count.",
                },
            },
        }),
    }
}

fn read_terminal_handler(ui: Arc<dyn DesktopUi>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        async move {
            read_pane(
                ui.as_ref(),
                "terminal.read",
                &args,
                &[("start", "start_line", 0), ("count", "count", 1)],
                ReadPaneErrors {
                    not_integers: "start_line and count must be integers.",
                    fail_prefix: "Failed to read terminal: ",
                    empty: READ_TERMINAL_EMPTY,
                },
            )
            .await
        }
    })
}

fn read_window_below_spec() -> ToolSpec {
    ToolSpec {
        name: READ_WINDOW_BELOW_NAME.to_string(),
        description: "Identify the app window behind the Hermes desktop window (what the user is in). JSON: {window: {app, title, bounds, id}, frontmost, platform}. title may be empty when the OS withholds it (noted in `note`); where windows cannot be enumerated at all, {error, platform} says what would fix it — relay that instead of retrying. Metadata only; never captures pixels.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {},
        }),
    }
}

fn read_window_below_handler(ui: Arc<dyn DesktopUi>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        async move {
            read_pane(
                ui.as_ref(),
                "window.read",
                &args,
                &[],
                ReadPaneErrors {
                    not_integers: "",
                    fail_prefix: "Failed to read the window below: ",
                    empty: READ_WINDOW_BELOW_EMPTY,
                },
            )
            .await
        }
    })
}

fn reaction_error(message: impl AsRef<str>) -> Value {
    json!({
        "success": false,
        "error": bound_error_text(message.as_ref()),
    })
}

fn parse_positive_row_id(value: &Value) -> Option<i64> {
    match value {
        Value::Number(num) => num.as_i64().filter(|&id| id > 0),
        Value::String(text) => text.trim().parse::<i64>().ok().filter(|&id| id > 0),
        _ => None,
    }
}

fn parse_messages_back(value: &Value) -> Option<u64> {
    match value {
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                Some(u64::try_from(i.max(0)).unwrap_or(0))
            } else {
                num.as_u64()
            }
        }
        Value::String(text) => text
            .trim()
            .parse::<i128>()
            .ok()
            .map(|i| u64::try_from(i.max(0)).unwrap_or(u64::MAX)),
        _ => None,
    }
}

fn react_to_message_spec() -> ToolSpec {
    ToolSpec {
        name: REACT_TO_MESSAGE_NAME.to_string(),
        description: "React to a message with a single emoji, the way you'd tapback in iMessage. Reach for it when a reaction is what a person would do: something funny gets a 😂, warmth gets a ❤️, a plan you're on board with gets a 👍 — then just carry on with whatever the message actually needs. If a reaction says it all, it can BE the reply (skip the redundant 'sounds good!' turn). Use it like a person would: occasionally, when felt — not on every message, and never as a status signal. NEVER narrate or explain a reaction ('I reacted with...', 'Reacting now') — the emoji appearing on the bubble is the whole point, and commentary kills it. Defaults to the user's most recent message. One reaction per message: a different emoji replaces yours, an empty string retracts it.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "emoji": {
                    "type": "string",
                    "description": "The emoji to react with (e.g. '❤️', '😂', '👍'). Pass an empty string to remove your reaction.",
                },
                "message_row_id": {
                    "type": "integer",
                    "description": "Optional. The specific message to react to. Omit to react to the user's latest message, which is almost always what you want.",
                },
                "messages_back": {
                    "type": "integer",
                    "description": "Optional. React to an EARLIER user message: 1 = the one before the latest, 2 = two before, and so on. For when something lands late — the joke you only got after answering.",
                },
            },
            "required": ["emoji"],
        }),
    }
}

async fn react_to_message_call(
    ui: &dyn DesktopUi,
    writer: &dyn DesktopReactionWriter,
    args: &Value,
) -> Value {
    let emoji = args
        .get("emoji")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();

    let row_id = if let Some(raw) = args.get("message_row_id")
        && !raw.is_null()
    {
        let Some(id) = parse_positive_row_id(raw) else {
            return reaction_error("message_row_id must be a positive integer.");
        };
        Some(id)
    } else {
        None
    };

    let messages_back = if row_id.is_some() {
        0
    } else if let Some(raw) = args.get("messages_back")
        && !raw.is_null()
    {
        let Some(back) = parse_messages_back(raw) else {
            return reaction_error("messages_back must be an integer.");
        };
        back
    } else {
        0
    };

    match writer.set_reaction(row_id, messages_back, emoji).await {
        Err(err) => reaction_error(format!("Failed to set the reaction: {err}")),
        Ok(None) => {
            if let Some(id) = row_id {
                reaction_error(format!("Message {id} is not part of this conversation."))
            } else if messages_back > 0 {
                reaction_error(format!("No user message found {messages_back} back."))
            } else {
                reaction_error("No user message to react to yet.")
            }
        }
        Ok(Some(res)) => {
            let _ = ui.emit(
                "message.reaction",
                json!({
                    "row_id": res.row_id,
                    "reactions": res.reactions,
                    "role": res.role,
                }),
            );
            json!({
                "success": true,
                "row_id": res.row_id,
                "reactions": res.reactions,
            })
        }
    }
}

fn react_to_message_handler(
    ui: Arc<dyn DesktopUi>,
    writer: Arc<dyn DesktopReactionWriter>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        let writer = Arc::clone(&writer);
        async move { Ok(react_to_message_call(ui.as_ref(), writer.as_ref(), &args).await) }
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use hermes_contracts::{ToolCall, ToolRegistry};

    use super::*;

    struct FakeUi {
        emit_ok: Mutex<bool>,
        log: Arc<Mutex<Vec<String>>>,
        emitted: Mutex<Vec<(String, Value)>>,
    }

    impl FakeUi {
        fn new(log: Arc<Mutex<Vec<String>>>, emit_ok: bool) -> Arc<Self> {
            Arc::new(Self {
                emit_ok: Mutex::new(emit_ok),
                log,
                emitted: Mutex::new(Vec::new()),
            })
        }

        fn set_emit_ok(&self, ok: bool) {
            *self.emit_ok.lock().unwrap() = ok;
        }

        fn take_emitted(&self) -> Vec<(String, Value)> {
            std::mem::take(&mut *self.emitted.lock().unwrap())
        }
    }

    #[async_trait::async_trait]
    impl DesktopUi for FakeUi {
        fn emit(&self, event: &str, payload: Value) -> bool {
            self.log.lock().unwrap().push("emit".to_string());
            self.emitted
                .lock()
                .unwrap()
                .push((event.to_string(), payload));
            *self.emit_ok.lock().unwrap()
        }

        async fn ask(
            &self,
            _method: &str,
            _payload: Value,
            _timeout: Duration,
        ) -> Result<Value, String> {
            Err("unexpected ask".to_string())
        }

        fn owns_terminal(&self, _process_id: &str) -> bool {
            false
        }
    }

    struct FakeWriter {
        log: Arc<Mutex<Vec<String>>>,
        calls: Mutex<Vec<(Option<i64>, u64, String)>>,
        replies: Mutex<VecDeque<Result<Option<ReactionWriteResult>, String>>>,
    }

    impl FakeWriter {
        fn new(log: Arc<Mutex<Vec<String>>>) -> Arc<Self> {
            Arc::new(Self {
                log,
                calls: Mutex::new(Vec::new()),
                replies: Mutex::new(VecDeque::new()),
            })
        }

        fn push_reply(&self, reply: Result<Option<ReactionWriteResult>, String>) {
            self.replies.lock().unwrap().push_back(reply);
        }

        fn take_calls(&self) -> Vec<(Option<i64>, u64, String)> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    #[async_trait::async_trait]
    impl DesktopReactionWriter for FakeWriter {
        async fn set_reaction(
            &self,
            row_id: Option<i64>,
            messages_back: u64,
            emoji: &str,
        ) -> Result<Option<ReactionWriteResult>, String> {
            self.log.lock().unwrap().push("write".to_string());
            self.calls
                .lock()
                .unwrap()
                .push((row_id, messages_back, emoji.to_string()));
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err("no queued reply".to_string()))
        }
    }

    fn call(arguments: Value) -> ToolCall {
        ToolCall {
            name: REACT_TO_MESSAGE_NAME.to_string(),
            arguments,
        }
    }

    #[tokio::test]
    async fn reaction_is_opt_in_and_emits_after_write() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let ui = FakeUi::new(Arc::clone(&log), true);
        let writer = FakeWriter::new(Arc::clone(&log));

        // Default and disabled configs omit the schema completely.
        for cfg in [
            json!({}),
            json!({"display": {"message_reactions": false}}),
            json!({"display": {"message_reactions": 0}}),
            json!({"display": {"message_reactions": null}}),
        ] {
            let disabled = HermesToolRegistry::new();
            disabled
                .register_desktop_reaction(
                    Arc::clone(&ui) as Arc<dyn DesktopUi>,
                    Arc::clone(&writer) as Arc<dyn DesktopReactionWriter>,
                    &cfg,
                )
                .unwrap();
            assert!(disabled.describe(REACT_TO_MESSAGE_NAME).is_none(), "{cfg}");
            let unknown = disabled
                .dispatch(call(json!({"emoji": "👍"})))
                .await
                .unwrap();
            assert_eq!(unknown["is_error"], json!(true), "{unknown}");
            assert_eq!(unknown["error"], json!("Unknown tool: react_to_message"));
        }
        assert!(writer.take_calls().is_empty());
        assert!(ui.take_emitted().is_empty());

        // Enabled config registers the exact schema.
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_reaction(
                Arc::clone(&ui) as Arc<dyn DesktopUi>,
                Arc::clone(&writer) as Arc<dyn DesktopReactionWriter>,
                &json!({"display": {"message_reactions": true}}),
            )
            .unwrap();
        let spec = registry
            .describe(REACT_TO_MESSAGE_NAME)
            .expect("react_to_message registered");
        assert_eq!(spec.parameters["required"], json!(["emoji"]));
        let props = spec.parameters["properties"].as_object().unwrap();
        assert!(props.contains_key("emoji"));
        assert!(props.contains_key("message_row_id"));
        assert!(props.contains_key("messages_back"));
        assert_eq!(props.len(), 3);

        // Missing default row returns Python's no-message error and emits nothing.
        writer.push_reply(Ok(None));
        let none_latest = registry
            .dispatch(call(json!({"emoji": "❤️"})))
            .await
            .unwrap();
        assert_eq!(none_latest["is_error"], json!(true), "{none_latest}");
        assert_eq!(none_latest["success"], json!(false));
        assert_eq!(
            none_latest["error"],
            json!("No user message to react to yet.")
        );
        assert_eq!(writer.take_calls(), vec![(None, 0, "❤️".to_string())]);
        assert!(ui.take_emitted().is_empty());

        // Negative messages_back floors at 0; positive reports offset.
        writer.push_reply(Ok(None));
        let none_neg = registry
            .dispatch(call(json!({"emoji": "❤️", "messages_back": -4})))
            .await
            .unwrap();
        assert_eq!(none_neg["error"], json!("No user message to react to yet."));
        assert_eq!(writer.take_calls(), vec![(None, 0, "❤️".to_string())]);

        writer.push_reply(Ok(None));
        let none_back = registry
            .dispatch(call(json!({"emoji": "❤️", "messages_back": 2})))
            .await
            .unwrap();
        assert_eq!(none_back["error"], json!("No user message found 2 back."));
        assert_eq!(writer.take_calls(), vec![(None, 2, "❤️".to_string())]);

        writer.push_reply(Ok(None));
        let none_id = registry
            .dispatch(call(json!({"emoji": "❤️", "message_row_id": 99})))
            .await
            .unwrap();
        assert_eq!(
            none_id["error"],
            json!("Message 99 is not part of this conversation.")
        );
        assert_eq!(writer.take_calls(), vec![(Some(99), 0, "❤️".to_string())]);
        assert!(ui.take_emitted().is_empty());

        // Malformed row IDs and messages_back refuse without calling writer or emitting.
        for bad_id in [json!("abc"), json!(-1), json!(0), json!(1.5), json!(true)] {
            let err = registry
                .dispatch(call(json!({"emoji": "😂", "message_row_id": bad_id})))
                .await
                .unwrap();
            assert_eq!(err["is_error"], json!(true), "{err}");
            assert_eq!(err["success"], json!(false));
            assert_eq!(
                err["error"],
                json!("message_row_id must be a positive integer.")
            );
        }
        let bad_back = registry
            .dispatch(call(json!({"emoji": "😂", "messages_back": "nope"})))
            .await
            .unwrap();
        assert_eq!(bad_back["is_error"], json!(true), "{bad_back}");
        assert_eq!(bad_back["success"], json!(false));
        assert_eq!(
            bad_back["error"],
            json!("messages_back must be an integer.")
        );
        assert!(writer.take_calls().is_empty());
        assert!(ui.take_emitted().is_empty());

        // Storage error returns {"success": false, "error": ...} and emits nothing.
        writer.push_reply(Err("disk full".to_string()));
        let storage_err = registry
            .dispatch(call(json!({"emoji": "👍"})))
            .await
            .unwrap();
        assert_eq!(storage_err["is_error"], json!(true), "{storage_err}");
        assert_eq!(storage_err["success"], json!(false));
        assert_eq!(
            storage_err["error"],
            json!("Failed to set the reaction: disk full")
        );
        let _ = writer.take_calls();
        assert!(ui.take_emitted().is_empty());

        // Explicit row_id wins over messages_back, emoji is trimmed, write runs before emit.
        log.lock().unwrap().clear();
        let reactions = vec![json!({"emoji": "😂", "author": "agent", "at": 1700})];
        writer.push_reply(Ok(Some(ReactionWriteResult {
            row_id: 42,
            role: "assistant".to_string(),
            reactions: reactions.clone(),
        })));
        let ok = registry
            .dispatch(call(json!({
                "emoji": "  😂  ",
                "message_row_id": 42,
                "messages_back": 3,
            })))
            .await
            .unwrap();
        assert_eq!(ok["is_error"], json!(false), "{ok}");
        assert_eq!(
            ok["content"],
            json!({
                "success": true,
                "row_id": 42,
                "reactions": reactions,
            })
        );
        assert_eq!(writer.take_calls(), vec![(Some(42), 0, "😂".to_string())]);
        assert_eq!(*log.lock().unwrap(), vec!["write", "emit"]);
        assert_eq!(
            ui.take_emitted(),
            vec![(
                "message.reaction".to_string(),
                json!({
                    "row_id": 42,
                    "reactions": reactions,
                    "role": "assistant",
                }),
            )]
        );

        // Retracting with whitespace-only emoji passes empty string and still succeeds
        // even when ui.emit returns false (renderer disconnected after write).
        ui.set_emit_ok(false);
        log.lock().unwrap().clear();
        writer.push_reply(Ok(Some(ReactionWriteResult {
            row_id: 42,
            role: "user".to_string(),
            reactions: Vec::new(),
        })));
        let disconnected = registry
            .dispatch(call(json!({"emoji": "   ", "message_row_id": 42})))
            .await
            .unwrap();
        assert_eq!(disconnected["is_error"], json!(false), "{disconnected}");
        assert_eq!(
            disconnected["content"],
            json!({
                "success": true,
                "row_id": 42,
                "reactions": [],
            })
        );
        assert_eq!(writer.take_calls(), vec![(Some(42), 0, String::new())]);
        assert_eq!(*log.lock().unwrap(), vec!["write", "emit"]);
        assert_eq!(
            ui.take_emitted(),
            vec![(
                "message.reaction".to_string(),
                json!({
                    "row_id": 42,
                    "reactions": [],
                    "role": "user",
                }),
            )]
        );
    }
}
