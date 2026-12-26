//! Base desktop UI event and read-only pane tools (plan 10 D08a).
//!
//! Ports the desktop-only bridge helpers from Python `tools/desktop_ui.py`
//! (`user_enabled`, `passthrough_json`) together with the five base
//! `desktop_ui` tool schemas, validations, and error messages:
//! `focus_pane`, `show_tip`, `close_terminal`, `read_terminal`, and
//! `read_window_below`.
//!
//! Registration runs exclusively through
//! [`HermesToolRegistry::register_desktop_ui_base`] after the gateway has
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
