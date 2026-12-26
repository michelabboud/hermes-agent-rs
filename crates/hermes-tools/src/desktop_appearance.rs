//! Guided tour and appearance tools for the Hermes desktop GUI (plan 10 D08c).
//!
//! Ports Python `tools/tour_tool.py`, `tools/tour_presets.py`,
//! `tools/set_theme_tool.py`, and `tui_gateway/theme_bridge.py` (plus the
//! session-scoped tour probe latch from `tui_gateway/server.py` and
//! `gateway/local_desktop_ui.py`).
//!
//! Registration runs exclusively through
//! [`HermesToolRegistry::register_desktop_appearance`] (or
//! [`HermesToolRegistry::register_desktop_appearance_with_tour_bridge`] when
//! the host wants to call [`TourBridge::reset_tour_support`] on reconnection).
//! Requests route through the session-scoped [`DesktopUi`] seam; this module
//! never writes theme files or redirects actions to another session.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use hermes_contracts::{ContractsResult, ToolSpec};
use serde_json::{Map, Value, json};

use crate::desktop_ui::{DesktopUi, passthrough_json, user_enabled};
use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Canonical tool name for running guided desktop GUI tours.
pub const GUI_TOUR_NAME: &str = "gui_tour";
/// Canonical tool name for changing desktop theme, accent, mode, or layout.
pub const SET_THEME_NAME: &str = "set_theme";

/// Supported `gui_tour` actions (Python `tour_tool.ACTIONS`).
pub const TOUR_ACTIONS: &[&str] = &["targets", "show", "start", "next", "prev", "stop"];
/// Supported `gui_tour` surfaces (Python `tour_tool.SURFACES`).
pub const TOUR_SURFACES: &[&str] = &["app", "preview"];
/// Supported popover anchor sides for `gui_tour` (Python `tour_tool.SIDES`).
pub const TOUR_SIDES: &[&str] = &["top", "right", "bottom", "left"];
/// Built-in tour presets (Python `tour_presets.TourPreset`).
pub const TOUR_PRESETS: &[&str] = &["quick", "full"];

/// Short probe deadline used until the renderer has answered `tour` once.
pub const TOUR_PROBE_TIMEOUT: Duration = Duration::from_secs(10);
/// Full deadline for `tour` requests after the renderer has answered once.
pub const TOUR_TIMEOUT: Duration = Duration::from_secs(45);

/// Supported accent swatch ids (Python `set_theme_tool.ACCENT_SWATCHES`).
pub const ACCENT_SWATCHES: &[&str] = &[
    "mono", "green", "cyan", "nous", "violet", "pink", "red", "orange",
];
/// Special accent value selecting the active theme's own accent.
pub const THEME_ACCENT: &str = "theme";
/// Supported appearance modes (Python `set_theme_tool.MODES`).
pub const THEME_MODES: &[&str] = &["light", "dark", "system"];
/// Supported interactive picker cards (Python `set_theme_tool.PICKERS`).
pub const THEME_PICKERS: &[&str] = &["accent", "layout"];
/// Bundled Simple-mode layout preset ids (Python `set_theme_tool.SIMPLE_LAYOUTS`).
pub const SIMPLE_LAYOUTS: &[&str] = &["sidebar-left", "sidebar-right"];
/// Bundled Advanced-mode layout preset ids (Python `set_theme_tool.ADVANCED_LAYOUTS`).
pub const ADVANCED_LAYOUTS: &[&str] = &["default", "basic", "focus", "terminal-deck", "quad"];

/// Deadline for `theme.apply` requests (Python `THEME_TIMEOUT_S`).
pub const THEME_TIMEOUT: Duration = Duration::from_secs(15);
/// Deadline for `theme.pick` interactive picker cards (Python `THEME_PICK_TIMEOUT_S`).
pub const THEME_PICK_TIMEOUT: Duration = Duration::from_secs(300);

/// Exact Python `_TOUR_BRIDGE_UNAVAILABLE` error text.
const TOUR_BRIDGE_UNAVAILABLE_ERROR: &str = "No Hermes Desktop window answered the tour request. The tour is driven by the desktop app's renderer, which updates separately from this backend, so an app build older than the tour tool has nothing listening. Update the Hermes Desktop app and start a new session. Do not retry tour in this session.";
/// Exact Python `_UNANSWERED` error text for `theme.apply`.
const THEME_UNANSWERED_ERROR: &str = "No Hermes Desktop window answered the theme request.";

/// Match Python `tools/registry.py::_MAX_TOOL_ERROR_CHARS`.
const MAX_TOOL_ERROR_CHARS: usize = 2048;
const TOOL_ERROR_TRUNCATION_MARKER: &str = "… [truncated]";

const TOUR_FORWARD_OPTIONAL_KEYS: &[&str] = &[
    "selector",
    "title",
    "text",
    "side",
    "steps",
    "step_index",
    "preset",
];

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum TourBridgeState {
    #[default]
    Unprobed,
    Answered,
    Unanswered,
}

/// Session-scoped probe latch for the `gui_tour` renderer bridge.
///
/// The first `gui_tour` call probes with [`TOUR_PROBE_TIMEOUT`] (10 s). A
/// renderer answer (including an explicit refusal such as tours disabled or
/// inactive window) latches the bridge to [`TOUR_TIMEOUT`] (45 s). An
/// unanswered or unsupported probe latches the bridge to fail fast with the
/// Python unavailable error until reconnection calls
/// [`TourBridge::reset_tour_support`].
#[derive(Debug, Default)]
pub struct TourBridge {
    state: Mutex<TourBridgeState>,
}

impl TourBridge {
    /// Create a fresh unprobed tour bridge latch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear any cached answered/unsupported verdict so the next `gui_tour`
    /// call re-probes the renderer (call on session reconnection).
    pub fn reset_tour_support(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = TourBridgeState::Unprobed;
    }

    fn state(&self) -> TourBridgeState {
        *self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn mark_answered(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = TourBridgeState::Answered;
    }

    fn mark_unanswered_if_unprobed(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if *guard != TourBridgeState::Answered {
            *guard = TourBridgeState::Unanswered;
        }
    }
}

impl HermesToolRegistry {
    /// Register desktop appearance tools (`gui_tour` when
    /// `display.in_app_tours` is enabled, default `true`; and `set_theme`
    /// unconditionally) bound to `ui` with an isolated per-registration
    /// [`TourBridge`].
    pub fn register_desktop_appearance(
        &self,
        ui: Arc<dyn DesktopUi>,
        config: &Value,
    ) -> ContractsResult<()> {
        self.register_desktop_appearance_with_tour_bridge(ui, config, Arc::new(TourBridge::new()))
    }

    /// Same as [`Self::register_desktop_appearance`], using a caller-owned
    /// [`TourBridge`] so the host can call
    /// [`TourBridge::reset_tour_support`] after a renderer reconnect.
    pub fn register_desktop_appearance_with_tour_bridge(
        &self,
        ui: Arc<dyn DesktopUi>,
        config: &Value,
        tour_bridge: Arc<TourBridge>,
    ) -> ContractsResult<()> {
        if user_enabled(config, "in_app_tours", true) {
            self.register_with_handler(
                gui_tour_spec(),
                gui_tour_handler(Arc::clone(&ui), tour_bridge),
            )?;
        }
        self.register_with_handler(set_theme_spec(), set_theme_handler(ui))?;
        Ok(())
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

fn tour_bridge_unavailable() -> Value {
    json!({
        "success": false,
        "error": TOUR_BRIDGE_UNAVAILABLE_ERROR,
    })
}

fn is_python_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(num)) => num.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

fn is_empty_value_envelope(raw: &Value) -> bool {
    match raw {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Object(map) if map.is_empty() => true,
        Value::Object(map) => match map.get("value") {
            Some(Value::Null) => true,
            Some(Value::String(text)) => text.is_empty(),
            _ => false,
        },
        _ => false,
    }
}

fn is_timeout_message(lower: &str) -> bool {
    lower.contains("timed out") || lower.contains("timeout")
}

fn is_timeout_error(err: &str) -> bool {
    is_timeout_message(&err.to_ascii_lowercase())
}

fn is_unanswered_or_unsupported_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    is_timeout_message(&lower)
        || lower.contains("unavailable")
        || lower.contains("method not found")
        || lower.contains("unsupported")
        || lower.contains("not implemented")
        || lower.contains("unknown method")
        || lower.contains("no window")
        || lower.contains("no viewer")
}

fn is_hex_color(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 7 && bytes[0] == b'#' && bytes[1..].iter().all(u8::is_ascii_hexdigit)
}

fn accent_error(accent: &str) -> Option<Value> {
    if ACCENT_SWATCHES.contains(&accent) || accent == THEME_ACCENT || is_hex_color(accent) {
        return None;
    }
    let mut available: Vec<&str> = ACCENT_SWATCHES.to_vec();
    available.push(THEME_ACCENT);
    Some(json!({
        "success": false,
        "error": format!("Unknown accent '{accent}': use a swatch id, 'theme' or #rrggbb."),
        "available": available,
    }))
}

fn decode_theme_pick_result(raw: Value, started: Instant) -> Value {
    match raw {
        Value::Null => {
            if started.elapsed() >= THEME_PICK_TIMEOUT {
                json!({"timed_out": true})
            } else {
                json!({"cancelled": true})
            }
        }
        Value::Object(mut map) => {
            if let Some(picked @ Value::Object(_)) = map.remove("picked") {
                return json!({"success": true, "picked": picked});
            }
            if let Some(Value::String(said)) = map.get("said")
                && !said.trim().is_empty()
            {
                return json!({"said": said.trim()});
            }
            if map.get("timed_out").and_then(Value::as_bool) == Some(true) {
                return json!({"timed_out": true});
            }
            json!({"cancelled": true})
        }
        _ => json!({"cancelled": true}),
    }
}

fn gui_tour_spec() -> ToolSpec {
    ToolSpec {
        name: GUI_TOUR_NAME.to_string(),
        description: "Run a guided desktop GUI tour: dim the screen, highlight elements, add popovers. Surfaces: 'app' (Hermes itself) or 'preview' (the page in the preview pane). A general look around the app is ONE call: action='start' with no steps runs the app's built-in tour (preset 'quick' or 'full', default full). For a custom tour, call action='targets' first — prefer targets marked stable:true (their selectors survive re-renders); re-scan if one stops matching. Then narrate with action='show' (one highlight per call, replaces the last — pair each with a chat message) or hand over with action='start' + steps (user gets Next/Prev; 'next'/'prev' also page it). 'stop' clears. Use for how-does-X-work / where-is-Y walkthroughs.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": TOUR_ACTIONS,
                    "description": "start alone runs the built-in tour; targets first for custom steps.",
                },
                "surface": {
                    "type": "string",
                    "enum": TOUR_SURFACES,
                    "description": "'app' or 'preview'.",
                    "default": "app",
                },
                "selector": {
                    "type": "string",
                    "description": "show: selector from targets (prefer stable). Omit = centered narration.",
                },
                "title": {
                    "type": "string",
                    "description": "show: popover title.",
                },
                "text": {
                    "type": "string",
                    "description": "show: popover body.",
                },
                "side": {
                    "type": "string",
                    "enum": TOUR_SIDES,
                    "description": "show: popover side; omit to auto-place.",
                },
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "selector": {
                                "type": "string",
                                "description": "Element to highlight; omit = centered narration.",
                            },
                            "title": {
                                "type": "string",
                                "description": "Popover title.",
                            },
                            "text": {
                                "type": "string",
                                "description": "Popover body.",
                            },
                            "side": {
                                "type": "string",
                                "enum": TOUR_SIDES,
                                "description": "Popover side; omit to auto-place.",
                            },
                        },
                    },
                    "description": "start: ordered steps; omit for the built-in tour.",
                },
                "preset": {
                    "type": "string",
                    "enum": TOUR_PRESETS,
                    "description": "start without steps: 'quick' (four essentials) or 'full'.",
                },
                "step_index": {
                    "type": "integer",
                    "description": "start: 0-indexed first step.",
                },
            },
            "required": ["action"],
        }),
    }
}

fn validate_tour_args(args: &Value) -> Result<Map<String, Value>, Value> {
    let verb = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if !TOUR_ACTIONS.contains(&verb.as_str()) {
        return Err(tool_error(format!(
            "action must be one of: {}.",
            TOUR_ACTIONS.join(", ")
        )));
    }
    let where_str = match args.get("surface").and_then(Value::as_str) {
        Some(surface) if !surface.is_empty() => surface.trim().to_lowercase(),
        _ => "app".to_string(),
    };
    if !TOUR_SURFACES.contains(&where_str.as_str()) {
        return Err(tool_error(format!(
            "surface must be one of: {}.",
            TOUR_SURFACES.join(", ")
        )));
    }
    if let Some(side_val) = args.get("side")
        && !side_val.is_null()
        && !side_val.as_str().is_some_and(|s| TOUR_SIDES.contains(&s))
    {
        return Err(tool_error(format!(
            "side must be one of: {}.",
            TOUR_SIDES.join(", ")
        )));
    }
    let preset = args.get("preset").filter(|v| !v.is_null());
    if let Some(preset_val) = preset
        && !preset_val
            .as_str()
            .is_some_and(|p| TOUR_PRESETS.contains(&p))
    {
        return Err(tool_error(format!(
            "preset must be one of: {}.",
            TOUR_PRESETS.join(", ")
        )));
    }
    let steps = args.get("steps").filter(|v| !v.is_null());
    if preset.is_some() && steps.is_some() {
        return Err(tool_error(
            "preset picks a built-in tour; pass steps or preset, not both.",
        ));
    }
    if verb == "show"
        && !(is_python_truthy(args.get("selector"))
            || is_python_truthy(args.get("title"))
            || is_python_truthy(args.get("text")))
    {
        return Err(tool_error(
            "show needs a selector (and/or title/text for the popover).",
        ));
    }
    if verb == "start" && steps.is_none() && where_str != "app" {
        return Err(tool_error(
            "The built-in tour runs on surface='app'; pass steps for a preview tour.",
        ));
    }
    if verb == "start"
        && let Some(steps_val) = steps
    {
        let Some(items) = steps_val.as_array() else {
            return Err(tool_error(
                "start needs a non-empty steps array, or no steps for the built-in tour.",
            ));
        };
        if items.is_empty() {
            return Err(tool_error(
                "start needs a non-empty steps array, or no steps for the built-in tour.",
            ));
        }
        for (i, step) in items.iter().enumerate() {
            let Some(obj) = step.as_object() else {
                return Err(tool_error(format!("steps[{i}] must be an object.")));
            };
            if !(is_python_truthy(obj.get("selector"))
                || is_python_truthy(obj.get("title"))
                || is_python_truthy(obj.get("text")))
            {
                return Err(tool_error(format!(
                    "steps[{i}] needs a selector and/or title/text."
                )));
            }
        }
    }

    let mut fields = Map::new();
    fields.insert("action".to_string(), Value::String(verb));
    fields.insert("surface".to_string(), Value::String(where_str));
    for &key in TOUR_FORWARD_OPTIONAL_KEYS {
        if let Some(value) = args.get(key)
            && !value.is_null()
        {
            fields.insert(key.to_string(), value.clone());
        }
    }
    Ok(fields)
}

async fn gui_tour_call(ui: &dyn DesktopUi, tour_bridge: &TourBridge, args: &Value) -> Value {
    let fields = match validate_tour_args(args) {
        Ok(fields) => fields,
        Err(error) => return error,
    };
    let state = tour_bridge.state();
    if state == TourBridgeState::Unanswered {
        return tour_bridge_unavailable();
    }
    let timeout = if state == TourBridgeState::Answered {
        TOUR_TIMEOUT
    } else {
        TOUR_PROBE_TIMEOUT
    };
    match ui.ask("tour", Value::Object(fields), timeout).await {
        Ok(raw) => {
            if is_empty_value_envelope(&raw) {
                tour_bridge.mark_unanswered_if_unprobed();
                return tour_bridge_unavailable();
            }
            tour_bridge.mark_answered();
            passthrough_json(raw)
        }
        Err(err) => {
            if is_unanswered_or_unsupported_error(&err) {
                tour_bridge.mark_unanswered_if_unprobed();
                tour_bridge_unavailable()
            } else {
                tool_error(format!("Tour action failed: {err}"))
            }
        }
    }
}

fn gui_tour_handler(ui: Arc<dyn DesktopUi>, tour_bridge: Arc<TourBridge>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        let tour_bridge = Arc::clone(&tour_bridge);
        async move { Ok(gui_tour_call(ui.as_ref(), tour_bridge.as_ref(), &args).await) }
    })
}

fn set_theme_spec() -> ToolSpec {
    let accent_desc = format!(
        "A swatch id ({}), 'theme' for the theme's own accent, or a hex colour '#rrggbb'.",
        ACCENT_SWATCHES.join(", ")
    );
    let layout_desc = format!(
        "Layout preset id. Simple mode: {}. Advanced mode: {}. The user's saved layouts by id.",
        SIMPLE_LAYOUTS.join(", "),
        ADVANCED_LAYOUTS.join(", ")
    );
    ToolSpec {
        name: SET_THEME_NAME.to_string(),
        description: "Change how the Hermes desktop app looks: accent colour, light/dark mode, layout. Pass the values to apply them now; the result says what was applied. Pass picker instead to show the user an accent or layout picker card in the chat and wait for their pick. To reveal ONE pane, use focus_pane instead.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "accent": {
                    "type": "string",
                    "description": accent_desc,
                },
                "mode": {
                    "type": "string",
                    "enum": THEME_MODES,
                },
                "layout": {
                    "type": "string",
                    "description": layout_desc,
                },
                "picker": {
                    "type": "string",
                    "enum": THEME_PICKERS,
                    "description": "Show that picker card and wait for the user (up to 5 minutes). Pass it alone.",
                },
            },
        }),
    }
}

async fn set_theme_call(ui: &dyn DesktopUi, args: &Value) -> Value {
    let mut values = Map::new();
    for key in ["accent", "mode", "layout"] {
        if let Some(text) = args.get(key).and_then(Value::as_str) {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                values.insert(key.to_string(), Value::String(trimmed.to_string()));
            }
        }
    }
    if let Some(picker_val) = args.get("picker")
        && !picker_val.is_null()
    {
        let Some(picker) = picker_val
            .as_str()
            .filter(|candidate| THEME_PICKERS.contains(candidate))
        else {
            return tool_error(format!(
                "picker must be one of: {}.",
                THEME_PICKERS.join(", ")
            ));
        };
        if !values.is_empty() {
            return tool_error(
                "picker shows a card for the user to choose; pass picker alone, without values.",
            );
        }
        let started = Instant::now();
        return match ui
            .ask("theme.pick", json!({"picker": picker}), THEME_PICK_TIMEOUT)
            .await
        {
            Ok(raw) => decode_theme_pick_result(raw, started),
            Err(err) => {
                if is_timeout_error(&err) || started.elapsed() >= THEME_PICK_TIMEOUT {
                    json!({"timed_out": true})
                } else {
                    json!({"cancelled": true})
                }
            }
        };
    }
    if values.is_empty() {
        return tool_error(
            "Pass at least one of accent, mode or layout, or picker to let the user choose.",
        );
    }
    if let Some(mode) = values.get("mode").and_then(Value::as_str)
        && !THEME_MODES.contains(&mode)
    {
        return json!({
            "success": false,
            "error": format!("Unknown mode '{mode}'."),
            "available": THEME_MODES,
        });
    }
    if let Some(accent) = values.get("accent").and_then(Value::as_str)
        && let Some(error) = accent_error(accent)
    {
        return error;
    }
    match ui
        .ask("theme.apply", Value::Object(values), THEME_TIMEOUT)
        .await
    {
        Ok(raw) => {
            if is_empty_value_envelope(&raw) {
                json!({"success": false, "error": THEME_UNANSWERED_ERROR})
            } else {
                passthrough_json(raw)
            }
        }
        Err(_) => json!({"success": false, "error": THEME_UNANSWERED_ERROR}),
    }
}

fn set_theme_handler(ui: Arc<dyn DesktopUi>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        async move { Ok(set_theme_call(ui.as_ref(), &args).await) }
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use async_trait::async_trait;
    use hermes_contracts::{ToolCall, ToolRegistry};

    use super::*;

    #[derive(Default)]
    struct FakeDesktopUi {
        asks: Mutex<Vec<(String, Value, Duration)>>,
        replies: Mutex<VecDeque<Result<Value, String>>>,
    }

    impl FakeDesktopUi {
        fn new() -> Arc<Self> {
            Arc::new(Self::default())
        }

        fn push_reply(&self, reply: Result<Value, String>) {
            self.replies.lock().unwrap().push_back(reply);
        }

        fn take_asks(&self) -> Vec<(String, Value, Duration)> {
            std::mem::take(&mut *self.asks.lock().unwrap())
        }
    }

    #[async_trait]
    impl DesktopUi for FakeDesktopUi {
        fn emit(&self, _event: &str, _payload: Value) -> bool {
            false
        }

        async fn ask(
            &self,
            method: &str,
            payload: Value,
            timeout: Duration,
        ) -> Result<Value, String> {
            self.asks
                .lock()
                .unwrap()
                .push((method.to_string(), payload, timeout));
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err("no queued reply".to_string()))
        }

        fn owns_terminal(&self, _process_id: &str) -> bool {
            false
        }
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments,
        }
    }

    #[tokio::test]
    async fn tour_rejects_both_preset_and_steps() {
        let ui = FakeDesktopUi::new();
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_appearance(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
            .unwrap();

        let res = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({
                    "action": "start",
                    "preset": "quick",
                    "steps": [{"selector": "#composer", "title": "Chat"}],
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res["is_error"], json!(true), "{res}");
        assert_eq!(
            res["error"],
            json!("preset picks a built-in tour; pass steps or preset, not both.")
        );
        assert!(ui.take_asks().is_empty());
    }

    #[tokio::test]
    async fn tour_cannot_start_preview_without_steps() {
        let ui = FakeDesktopUi::new();
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_appearance(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
            .unwrap();

        let res = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({
                    "action": "start",
                    "surface": "PREVIEW",
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res["is_error"], json!(true), "{res}");
        assert_eq!(
            res["error"],
            json!("The built-in tour runs on surface='app'; pass steps for a preview tour.")
        );
        assert!(ui.take_asks().is_empty());
    }

    #[tokio::test]
    async fn theme_picker_cancel_is_distinct_from_timeout() {
        let ui = FakeDesktopUi::new();
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_appearance(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
            .unwrap();

        ui.push_reply(Ok(json!({"cancelled": true})));
        let cancelled = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "accent"})))
            .await
            .unwrap();
        assert_eq!(cancelled["is_error"], json!(false), "{cancelled}");
        assert_eq!(cancelled["content"], json!({"cancelled": true}));

        ui.push_reply(Ok(json!({})));
        let empty_cancelled = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "layout"})))
            .await
            .unwrap();
        assert_eq!(
            empty_cancelled["is_error"],
            json!(false),
            "{empty_cancelled}"
        );
        assert_eq!(empty_cancelled["content"], json!({"cancelled": true}));

        ui.push_reply(Err("desktop request timed out".to_string()));
        let timed_out = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "accent"})))
            .await
            .unwrap();
        assert_eq!(timed_out["is_error"], json!(false), "{timed_out}");
        assert_eq!(timed_out["content"], json!({"timed_out": true}));

        ui.push_reply(Err("desktop request unavailable".to_string()));
        let unavailable_cancelled = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "layout"})))
            .await
            .unwrap();
        assert_eq!(unavailable_cancelled["content"], json!({"cancelled": true}));

        ui.push_reply(Ok(json!({"picked": {"accent": "violet"}})));
        let picked = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "accent"})))
            .await
            .unwrap();
        assert_eq!(picked["is_error"], json!(false), "{picked}");
        assert_eq!(
            picked["content"],
            json!({"success": true, "picked": {"accent": "violet"}})
        );

        ui.push_reply(Ok(json!({"said": "  make it green  "})));
        let said = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "accent"})))
            .await
            .unwrap();
        assert_eq!(said["is_error"], json!(false), "{said}");
        assert_eq!(said["content"], json!({"said": "make it green"}));

        let asks = ui.take_asks();
        assert_eq!(asks.len(), 6);
        for (method, payload, timeout) in asks {
            assert_eq!(method, "theme.pick");
            assert_eq!(timeout, THEME_PICK_TIMEOUT);
            assert!(
                payload == json!({"picker": "accent"}) || payload == json!({"picker": "layout"})
            );
        }
    }

    #[tokio::test]
    async fn tour_config_withdraws_schema() {
        let ui = FakeDesktopUi::new();

        let enabled = HermesToolRegistry::new();
        enabled
            .register_desktop_appearance(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
            .unwrap();
        let enabled_names: Vec<String> = enabled.list().into_iter().map(|s| s.name).collect();
        assert_eq!(enabled_names, ["gui_tour", "set_theme"]);
        assert!(!enabled.is_parallel_safe(GUI_TOUR_NAME));
        assert!(!enabled.is_parallel_safe(SET_THEME_NAME));

        let disabled = HermesToolRegistry::new();
        disabled
            .register_desktop_appearance(
                Arc::clone(&ui) as Arc<dyn DesktopUi>,
                &json!({"display": {"in_app_tours": false}}),
            )
            .unwrap();
        let disabled_names: Vec<String> = disabled.list().into_iter().map(|s| s.name).collect();
        assert_eq!(disabled_names, ["set_theme"]);
        assert!(disabled.describe(GUI_TOUR_NAME).is_none());
        let unknown = disabled
            .dispatch(call(GUI_TOUR_NAME, json!({"action": "targets"})))
            .await
            .unwrap();
        assert_eq!(unknown["is_error"], json!(true), "{unknown}");
        assert_eq!(unknown["error"], json!("Unknown tool: gui_tour"));
        assert!(ui.take_asks().is_empty());
    }

    #[tokio::test]
    async fn tour_forwards_only_present_fields_and_latches_probe_ladder() {
        let ui = FakeDesktopUi::new();
        let bridge = Arc::new(TourBridge::new());
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_appearance_with_tour_bridge(
                Arc::clone(&ui) as Arc<dyn DesktopUi>,
                &json!({}),
                Arc::clone(&bridge),
            )
            .unwrap();

        // Unrelated failure keeps the bridge unprobed instead of caching unsupported.
        ui.push_reply(Err("transient failure".to_string()));
        let transient = registry
            .dispatch(call(GUI_TOUR_NAME, json!({"action": "targets"})))
            .await
            .unwrap();
        assert_eq!(transient["is_error"], json!(true), "{transient}");
        assert_eq!(
            transient["error"],
            json!("Tour action failed: transient failure")
        );

        // Unanswered probe uses 10 s and caches fast-fail until reset.
        ui.push_reply(Err("desktop request timed out".to_string()));
        let missed = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({"action": "targets", "selector": null, "extra": "dropped"}),
            ))
            .await
            .unwrap();
        assert_eq!(missed["is_error"], json!(true), "{missed}");
        assert_eq!(missed["error"], json!(TOUR_BRIDGE_UNAVAILABLE_ERROR));
        let cached = registry
            .dispatch(call(GUI_TOUR_NAME, json!({"action": "next"})))
            .await
            .unwrap();
        assert_eq!(cached["is_error"], json!(true), "{cached}");
        assert_eq!(cached["error"], json!(TOUR_BRIDGE_UNAVAILABLE_ERROR));
        assert_eq!(
            ui.take_asks(),
            vec![
                (
                    "tour".to_string(),
                    json!({"action": "targets", "surface": "app"}),
                    TOUR_PROBE_TIMEOUT,
                ),
                (
                    "tour".to_string(),
                    json!({"action": "targets", "surface": "app"}),
                    TOUR_PROBE_TIMEOUT,
                ),
            ]
        );

        // Resetting on reconnect re-probes; even a renderer refusal latches Answered.
        bridge.reset_tour_support();
        ui.push_reply(Ok(json!({
            "value": "{\"success\":false,\"error\":\"The user has turned guided tours off.\"}"
        })));
        let refused = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({"action": "start", "preset": "quick", "step_index": 0}),
            ))
            .await
            .unwrap();
        assert_eq!(refused["is_error"], json!(true), "{refused}");
        assert_eq!(
            refused["error"],
            json!("The user has turned guided tours off.")
        );

        ui.push_reply(Ok(json!({"value": "{\"success\":true}"})));
        let shown = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({"action": "show", "selector": "#composer", "side": "top"}),
            ))
            .await
            .unwrap();
        assert_eq!(shown["is_error"], json!(false), "{shown}");
        assert_eq!(shown["content"], json!({"success": true}));
        assert_eq!(
            ui.take_asks(),
            vec![
                (
                    "tour".to_string(),
                    json!({
                        "action": "start",
                        "surface": "app",
                        "preset": "quick",
                        "step_index": 0,
                    }),
                    TOUR_PROBE_TIMEOUT,
                ),
                (
                    "tour".to_string(),
                    json!({
                        "action": "show",
                        "surface": "app",
                        "selector": "#composer",
                        "side": "top",
                    }),
                    TOUR_TIMEOUT,
                ),
            ]
        );

        // Remaining local validations reject before touching the bridge.
        let show_empty = registry
            .dispatch(call(GUI_TOUR_NAME, json!({"action": "show"})))
            .await
            .unwrap();
        assert_eq!(
            show_empty["error"],
            json!("show needs a selector (and/or title/text for the popover).")
        );
        let empty_steps = registry
            .dispatch(call(GUI_TOUR_NAME, json!({"action": "start", "steps": []})))
            .await
            .unwrap();
        assert_eq!(
            empty_steps["error"],
            json!("start needs a non-empty steps array, or no steps for the built-in tour.")
        );
        let bad_step_type = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({"action": "start", "steps": ["oops"]}),
            ))
            .await
            .unwrap();
        assert_eq!(bad_step_type["error"], json!("steps[0] must be an object."));
        let empty_step = registry
            .dispatch(call(
                GUI_TOUR_NAME,
                json!({"action": "start", "steps": [{}]}),
            ))
            .await
            .unwrap();
        assert_eq!(
            empty_step["error"],
            json!("steps[0] needs a selector and/or title/text.")
        );
        assert!(ui.take_asks().is_empty());
    }

    #[tokio::test]
    async fn theme_validates_accent_mode_and_picker_and_applies_values() {
        let ui = FakeDesktopUi::new();
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_appearance(Arc::clone(&ui) as Arc<dyn DesktopUi>, &json!({}))
            .unwrap();

        let empty = registry
            .dispatch(call(SET_THEME_NAME, json!({"accent": "   "})))
            .await
            .unwrap();
        assert_eq!(empty["is_error"], json!(true), "{empty}");
        assert_eq!(
            empty["error"],
            json!("Pass at least one of accent, mode or layout, or picker to let the user choose.")
        );

        let bad_picker = registry
            .dispatch(call(SET_THEME_NAME, json!({"picker": "font"})))
            .await
            .unwrap();
        assert_eq!(
            bad_picker["error"],
            json!("picker must be one of: accent, layout.")
        );

        let picker_with_values = registry
            .dispatch(call(
                SET_THEME_NAME,
                json!({"picker": "accent", "mode": "dark"}),
            ))
            .await
            .unwrap();
        assert_eq!(
            picker_with_values["error"],
            json!("picker shows a card for the user to choose; pass picker alone, without values.")
        );

        let bad_mode = registry
            .dispatch(call(SET_THEME_NAME, json!({"mode": "midnight"})))
            .await
            .unwrap();
        assert_eq!(bad_mode["is_error"], json!(true), "{bad_mode}");
        assert_eq!(bad_mode["error"], json!("Unknown mode 'midnight'."));
        assert_eq!(bad_mode["available"], json!(THEME_MODES));

        let bad_accent = registry
            .dispatch(call(SET_THEME_NAME, json!({"accent": "#12345"})))
            .await
            .unwrap();
        assert_eq!(bad_accent["is_error"], json!(true), "{bad_accent}");
        assert_eq!(
            bad_accent["error"],
            json!("Unknown accent '#12345': use a swatch id, 'theme' or #rrggbb.")
        );
        assert_eq!(
            bad_accent["available"],
            json!([
                "mono", "green", "cyan", "nous", "violet", "pink", "red", "orange", "theme"
            ])
        );
        assert!(ui.take_asks().is_empty());

        ui.push_reply(Ok(json!({
            "value": "{\"success\":true,\"applied\":{\"accent\":\"#Ab12Cd\",\"mode\":\"dark\",\"layout\":\"my-saved\"}}"
        })));
        let applied = registry
            .dispatch(call(
                SET_THEME_NAME,
                json!({"accent": " #Ab12Cd ", "mode": "dark", "layout": "my-saved"}),
            ))
            .await
            .unwrap();
        assert_eq!(applied["is_error"], json!(false), "{applied}");
        assert_eq!(
            applied["content"],
            json!({
                "success": true,
                "applied": {"accent": "#Ab12Cd", "mode": "dark", "layout": "my-saved"},
            })
        );

        ui.push_reply(Ok(json!({"value": ""})));
        let unanswered = registry
            .dispatch(call(SET_THEME_NAME, json!({"accent": "theme"})))
            .await
            .unwrap();
        assert_eq!(unanswered["is_error"], json!(true), "{unanswered}");
        assert_eq!(unanswered["error"], json!(THEME_UNANSWERED_ERROR));

        assert_eq!(
            ui.take_asks(),
            vec![
                (
                    "theme.apply".to_string(),
                    json!({"accent": "#Ab12Cd", "mode": "dark", "layout": "my-saved"}),
                    THEME_TIMEOUT,
                ),
                (
                    "theme.apply".to_string(),
                    json!({"accent": "theme"}),
                    THEME_TIMEOUT,
                ),
            ]
        );
    }
}
