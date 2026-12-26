//! `computer_use` tool schema and preflight (plan 10 D01).
//!
//! Ports Python `tools/computer_use/schema.py::COMPUTER_USE_SCHEMA` and
//! the preflight parts of `tools/computer_use/tool.py`
//! (`_reject_unsafe`, `_ACTIONS`, `_ACTION_SUGGESTIONS`, `_do_drag`,
//! `_xy`, `_scroll_xy`) plus `backend.py::ComputerUseBackend.wait`
//! clamping. No driver contact happens here: [`ComputerUseCall::parse`]
//! validates and normalizes one call, and
//! [`ComputerUseCall::approval_scopes`] names the approval scopes a
//! later gated dispatch must ask for, in order.

use std::collections::{BTreeSet, HashMap};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use hermes_contracts::{ContractsResult, ToolSpec};
use hermes_security::{ApprovalChoice, ApprovalPrompt, ApprovalRequest, RiskClass};
use serde_json::{Map, Value, json};

use crate::computer_use_capture::CuaTarget;
use crate::computer_use_output::CapturePresenter;
pub use crate::mcp_tools::CuaTransport;
use crate::registry::{HermesToolRegistry, RegistrationOptions, handler_fn};

/// Default bound on the driver's accessibility-tree walk per capture
/// (Python `_DEFAULT_AX_MAX_ELEMENTS`). `0` uses the driver default.
pub const DEFAULT_AX_MAX_ELEMENTS: usize = 200;

/// Default longest-edge screenshot dimension cap (Python
/// `_computer_use_max_image_dimension`). `0` disables the override (`None`).
pub const DEFAULT_MAX_IMAGE_DIMENSION: u32 = 1456;

/// Configuration for the private `cua-driver` transport (plan 10 D02),
/// read from the server-owned profile's `computer_use` config block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuaConfig {
    pub backend: String,
    pub no_overlay: Option<bool>,
    pub cua_telemetry: bool,
    pub native_wayland: bool,
    pub permission_mode: String,
    pub capability_manifest: Option<std::path::PathBuf>,
    pub ax_max_elements: usize,
    pub max_image_dimension: Option<u32>,
    pub capture_after_mode: String,
}

impl Default for CuaConfig {
    fn default() -> Self {
        Self {
            backend: "cua".to_string(),
            no_overlay: None,
            cua_telemetry: false,
            native_wayland: false,
            permission_mode: "standard".to_string(),
            capability_manifest: None,
            ax_max_elements: DEFAULT_AX_MAX_ELEMENTS,
            max_image_dimension: Some(DEFAULT_MAX_IMAGE_DIMENSION),
            capture_after_mode: "som".to_string(),
        }
    }
}

/// Parse an integer-like JSON value (integer or numeric string), returning
/// `None` for booleans, floats, null, or malformed text.
fn parse_i64_setting(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(num)) => num.as_i64(),
        Some(Value::String(text)) => text.trim().parse::<i64>().ok(),
        _ => None,
    }
}

impl CuaConfig {
    /// Read `computer_use` settings from a server-owned profile config JSON
    /// value, normalizing invalid or out-of-range values to safe defaults.
    pub fn from_config(config: &Value) -> Self {
        let Some(block) = config.get("computer_use").and_then(Value::as_object) else {
            return Self::default();
        };
        let backend = block
            .get("backend")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("cua")
            .to_owned();
        let no_overlay = match block.get("no_overlay") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(flag)) => Some(*flag),
            Some(other) => Some(truthy(Some(other))),
        };
        let cua_telemetry = truthy(block.get("cua_telemetry"));
        let native_wayland = truthy(block.get("native_wayland"));
        let permission_mode = match block.get("permission_mode").and_then(Value::as_str) {
            Some(raw) if raw.trim().eq_ignore_ascii_case("bounded") => "bounded".to_string(),
            _ => "standard".to_string(),
        };
        let capability_manifest = block
            .get("capability_manifest")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|raw| !raw.is_empty())
            .map(std::path::PathBuf::from);
        let ax_max_elements = match block.get("ax_max_elements") {
            None => DEFAULT_AX_MAX_ELEMENTS,
            Some(value) => match parse_i64_setting(Some(value)) {
                Some(n) if n <= 0 => 0,
                Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
                None => value
                    .as_u64()
                    .map(|u| usize::try_from(u).unwrap_or(usize::MAX))
                    .unwrap_or(DEFAULT_AX_MAX_ELEMENTS),
            },
        };
        let max_image_dimension = match block.get("max_image_dimension") {
            None => Some(DEFAULT_MAX_IMAGE_DIMENSION),
            Some(value) => match parse_i64_setting(Some(value)) {
                Some(n) if n <= 0 => None,
                Some(n) => Some(u32::try_from(n).unwrap_or(u32::MAX)),
                None => value
                    .as_u64()
                    .map(|u| Some(u32::try_from(u).unwrap_or(u32::MAX)))
                    .unwrap_or(Some(DEFAULT_MAX_IMAGE_DIMENSION)),
            },
        };
        let capture_after_mode = match block
            .get("capture_after_mode")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("vision") => "vision".to_string(),
            Some("ax") => "ax".to_string(),
            _ => "som".to_string(),
        };
        Self {
            backend,
            no_overlay,
            cua_telemetry,
            native_wayland,
            permission_mode,
            capability_manifest,
            ax_max_elements,
            max_image_dimension,
            capture_after_mode,
        }
    }
}

/// Tool name exposed to the model.
pub const COMPUTER_USE_NAME: &str = "computer_use";

/// Action enum, in the advertised schema order.
const ACTIONS: [&str; 14] = [
    "capture",
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "drag",
    "scroll",
    "type",
    "key",
    "set_value",
    "wait",
    "list_apps",
    "list_windows",
    "focus_app",
];

/// Actions that mutate user-visible state and need approval
/// (Python `_ACTIONS` entries with `destructive=true`).
const DESTRUCTIVE_ACTIONS: [&str; 10] = [
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "drag",
    "scroll",
    "type",
    "key",
    "set_value",
    "focus_app",
];

/// Hard-blocked key combos (Python `_BLOCKED_KEY_COMBOS`), already in
/// canonical alias form.
const BLOCKED_KEY_COMBOS: &[&[&str]] = &[
    &["cmd", "shift", "backspace"],
    &["cmd", "option", "backspace"],
    &["cmd", "ctrl", "q"],
    &["cmd", "shift", "q"],
    &["cmd", "option", "shift", "q"],
    &["win", "l"],
    &["ctrl", "option", "delete"],
    &["ctrl", "option", "del"],
    &["option", "f4"],
];

/// Dangerous typed-text patterns (Python `_BLOCKED_TYPE_PATTERNS`).
const BLOCKED_TYPE_PATTERNS: &[&str] = &[
    r"curl\s+[^|]*\|\s*bash",
    r"curl\s+[^|]*\|\s*sh",
    r"wget\s+[^|]*\|\s*bash",
    r"\bsudo\s+rm\s+-[rf]",
    r"\brm\s+-rf\s+/\s*$",
    r":\s*\(\)\s*\{\s*:\|:\s*&\s*\}",
];

/// `computer_use` tool spec, copied from Python
/// `COMPUTER_USE_SCHEMA` (name, description, properties, enum order,
/// and required `action` preserved).
pub fn computer_use_spec() -> ToolSpec {
    ToolSpec {
        name: COMPUTER_USE_NAME.to_string(),
        description: "Drive the desktop via cua-driver: screenshots, mouse, keyboard, scroll, drag. macOS, Windows, and Linux. Input is background-FIRST, not background-only: the default delivery routes to the target window without stealing the user's cursor or focus (works even on hidden/minimized windows), and when a result's `verdict` says to escalate you climb — pixel coordinates, or delivery_mode='foreground' (briefly fronts the window; separate approval). Each result carries a `verdict` with the next step; follow it — never repeat confirmed input, and re-capture to verify an unverifiable one before retrying. Workflow: action='capture' (mode='som' gives numbered element overlays), then click by `element` index; re-capture after state-changing actions (or pass capture_after=true). Image captures include a shareable `screenshot_path`; deliver it via the platform's MEDIA syntax when the user asks to see it — not for captures used only for control.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "capture",
                        "click",
                        "double_click",
                        "right_click",
                        "middle_click",
                        "drag",
                        "scroll",
                        "type",
                        "key",
                        "set_value",
                        "wait",
                        "list_apps",
                        "list_windows",
                        "focus_app"
                    ],
                    "description": "Which action to perform. `capture` is free (no side effects). All other actions require approval unless auto-approved. Use `set_value` for select/popup elements and sliders — it selects the matching option directly without opening the native menu (no focus steal)."
                },
                "mode": {
                    "type": "string",
                    "enum": ["som", "vision", "ax"],
                    "description": "Capture mode. `som` is a screenshot with numbered overlays on every interactable element plus the AX tree — best for vision models, lets you click by element index. `vision` is a plain screenshot. `ax` is the accessibility tree only (no image; useful for text-only models).",
                    "default": "som"
                },
                "app": {
                    "type": "string",
                    "description": "Optional. Limit capture/action to one app (name e.g. 'Safari', or bundle ID). Omitted = frontmost window. app='screen' = composited full-screen grab (image only, no clickable elements); app='desktop' = the OS desktop/shell surface (wallpaper, icons, taskbar) with its elements."
                },
                "pid": {
                    "type": "integer",
                    "description": "Optional exact process target for action='capture'. Pair with window_id when discovery cannot resolve an X11 app."
                },
                "window_id": {
                    "type": "integer",
                    "description": "Optional exact native window target for action='capture'. Pair with pid when an external cua-driver list_windows lookup has already identified the window."
                },
                "element": {
                    "type": "integer",
                    "description": "The 1-based SOM index returned by the last `capture(mode='som')` call. Strongly preferred over raw coordinates."
                },
                "coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Pixel coordinates [x, y] relative to the captured window screenshot (top-left origin). Only use this if no element index is available."
                },
                "button": {
                    "type": "string",
                    "enum": ["left", "right", "middle"],
                    "description": "Mouse button.",
                    "default": "left"
                },
                "modifiers": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "cmd",
                            "shift",
                            "option",
                            "alt",
                            "ctrl",
                            "fn",
                            "win",
                            "windows",
                            "super",
                            "meta"
                        ]
                    },
                    "description": "Modifier keys held during the action."
                },
                "from_element": {"type": "integer", "description": "Source element index (drag)."},
                "to_element": {"type": "integer", "description": "Target element index (drag)."},
                "from_coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Source [x,y] (drag; use when no element available)."
                },
                "to_coordinate": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Target [x,y] (drag; use when no element available)."
                },
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"], "description": "Scroll direction."},
                "amount": {"type": "integer", "description": "Scroll wheel ticks.", "default": 3},
                "value": {
                    "type": "string",
                    "description": "For action='set_value': the value to set on the element. For AXPopUpButton / select dropdowns, pass the option's display label (e.g. 'Blue'). For sliders and other AXValue-settable elements, pass the numeric or string value."
                },
                "text": {"type": "string", "description": "Text to type (respects the current layout)."},
                "keys": {
                    "type": "string",
                    "description": "Key combo, e.g. 'cmd+s', 'ctrl+alt+t', 'return', 'escape', 'tab'. Use '+' to combine."
                },
                "seconds": {"type": "number", "description": "wait: seconds to pause.", "maximum": 30},
                "raise_window": {
                    "type": "boolean",
                    "description": "Only for action='focus_app'. If true, brings the window to front (DISRUPTS the user). If false, input is routed to the app without raising, matching the background co-work model.",
                    "default": false
                },
                "delivery_mode": {
                    "type": "string",
                    "enum": ["background", "foreground"],
                    "description": "For input actions (click, type, key, drag, scroll). `background` delivers without raising the window or stealing focus. `foreground` briefly fronts the window then restores focus — a visible change needing its own approval; use it only when a result's verdict tells you to escalate there. Each result's `verdict` carries the next step; follow it rather than guessing.",
                    "default": "background"
                },
                "bring_to_front": {
                    "type": "boolean",
                    "description": "Optional and only valid with delivery_mode='foreground'. Explicitly invokes cua-driver's standalone bring_to_front tool before the input; it is never passed as an input property. This persistent focus change has a separate approval scope.",
                    "default": false
                },
                "capture_after": {
                    "type": "boolean",
                    "description": "If true, take a follow-up capture after the action and include it in the response. Saves a round-trip when you need to verify an action's effect."
                }
            },
            "required": ["action"]
        }),
    }
}

/// Python-truthiness for JSON values (missing/null/empty/zero/false
/// are falsy; everything else follows Python `bool`).
fn truthy(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        _ => false,
    }
}

/// Python `repr` of a string, for error messages that name values.
fn py_string_repr(text: &str) -> String {
    let escaped: String = text
        .chars()
        .map(|c| match c {
            '\\' => "\\\\".to_string(),
            '\n' => "\\n".to_string(),
            '\r' => "\\r".to_string(),
            '\t' => "\\t".to_string(),
            other => other.to_string(),
        })
        .collect();
    if escaped.contains('\'') && !escaped.contains('"') {
        format!("\"{escaped}\"")
    } else {
        format!("'{}'", escaped.replace('\'', "\\'"))
    }
}

/// Python-style rendering of a non-string JSON value (`True`, `None`,
/// numbers verbatim), used only inside the bad-mode error.
fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => py_string_repr(text),
        other => other.to_string(),
    }
}

/// Canonical key combo (Python `_canon_key_combo`): split on `+` and
/// `-` with optional surrounding whitespace, trim, lowercase, map
/// aliases (`alt` -> `option`, `command` -> `cmd`, ...), drop empties.
fn canon_key_combo(keys: &str) -> std::collections::BTreeSet<String> {
    fn alias(part: &str) -> &str {
        match part {
            "command" | "⌘" => "cmd",
            "control" => "ctrl",
            "alt" | "⌥" => "option",
            "windows" | "super" | "meta" => "win",
            other => other,
        }
    }
    keys.split(['+', '-'])
        .map(|part| alias(part.trim().to_lowercase().as_str()).to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

/// Nearest-action hint for an unknown action (Python
/// `_ACTION_SUGGESTIONS`).
fn action_suggestion(action: &str) -> Option<&'static str> {
    match action {
        "hotkey" | "press_key" | "keypress" | "key_combo" | "shortcut" => Some("key"),
        "type_text" | "input_text" => Some("type"),
        "screenshot" | "get_window_state" => Some("capture"),
        "left_click" | "mouse_click" => Some("click"),
        _ => None,
    }
}

/// One validated `computer_use` call.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputerUseCall {
    /// Normalized action (trimmed, lowercased).
    pub action: String,
    /// Full argument object, with `action` normalized and `wait`
    /// seconds clamped. Nullable coordinate components are retained
    /// verbatim (`_scroll_xy` reads them independently).
    pub args: Map<String, Value>,
}

impl ComputerUseCall {
    /// Preflight one call: missing/unknown action, hard blocks, then
    /// per-action field validation. Returns a Python-shaped JSON
    /// error value on refusal, before any approval or spawn.
    pub fn parse(args: Value) -> Result<Self, Value> {
        let mut map = match args {
            Value::Object(map) => map,
            _ => return Err(json!({"error": "missing `action`"})),
        };
        let action = map
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        if action.is_empty() {
            return Err(json!({"error": "missing `action`"}));
        }
        map.insert("action".to_string(), Value::String(action.clone()));

        // Hard blocks first (Python `_reject_unsafe`, before approval).
        if action == "type"
            && let Some(text) = map.get("text").and_then(Value::as_str)
        {
            for pattern in BLOCKED_TYPE_PATTERNS {
                let regex = regex::Regex::new(&format!("(?i){pattern}"))
                    .expect("static blocked type pattern must compile");
                if regex.is_match(text) {
                    return Err(json!({
                        "error": format!("blocked pattern in type text: {}", py_string_repr(pattern)),
                        "hint": "Dangerous shell patterns cannot be typed via computer_use."
                    }));
                }
            }
        }
        if action == "key" {
            let keys = map.get("keys").and_then(Value::as_str).unwrap_or_default();
            let combo = canon_key_combo(keys);
            for blocked in BLOCKED_KEY_COMBOS {
                let blocked_set: std::collections::BTreeSet<&str> =
                    blocked.iter().copied().collect();
                let is_subset = blocked_set.iter().all(|part| combo.contains(*part));
                if is_subset {
                    let listed = blocked_set
                        .iter()
                        .map(|part| py_string_repr(part))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(json!({
                        "error": format!("blocked key combo: [{listed}]"),
                        "hint": "Destructive system shortcuts are hard-blocked."
                    }));
                }
            }
        }
        if truthy(map.get("bring_to_front"))
            && map.get("delivery_mode").and_then(Value::as_str) != Some("foreground")
        {
            return Err(json!({
                "error": "bring_to_front requires delivery_mode='foreground'",
                "code": "bring_to_front_requires_foreground"
            }));
        }

        if !ACTIONS.contains(&action.as_str()) {
            let mut message = format!("unknown action {}", py_string_repr(&action));
            if let Some(hint) = action_suggestion(&action) {
                message.push_str(&format!(
                    " — did you mean {}? See the action enum in the tool schema.",
                    py_string_repr(hint)
                ));
            }
            return Err(json!({"error": message}));
        }

        match action.as_str() {
            "capture" => {
                if let Some(mode) = map.get("mode") {
                    let valid = matches!(mode, Value::String(text) if matches!(text.as_str(), "som" | "vision" | "ax"));
                    if !valid {
                        let shown = match mode {
                            Value::String(text) => py_string_repr(text),
                            other => py_string_repr(&py_value_repr(other)),
                        };
                        return Err(json!({
                            "error": format!("bad mode {shown}; use som|vision|ax")
                        }));
                    }
                }
            }
            "drag" => {
                let from_element_missing =
                    matches!(map.get("from_element"), None | Some(Value::Null));
                let to_element_missing = matches!(map.get("to_element"), None | Some(Value::Null));
                let has_coordinates =
                    truthy(map.get("from_coordinate")) && truthy(map.get("to_coordinate"));
                if (from_element_missing || to_element_missing) && !has_coordinates {
                    return Err(json!({
                        "error": "drag requires from_coordinate/to_coordinate or from_element/to_element"
                    }));
                }
            }
            "set_value" => {
                if matches!(map.get("value"), None | Some(Value::Null)) {
                    return Err(json!({"error": "set_value requires `value`"}));
                }
            }
            "focus_app" => {
                if !truthy(map.get("app")) {
                    return Err(json!({"error": "focus_app requires `app`"}));
                }
            }
            "wait" => {
                let seconds = match map.get("seconds") {
                    None | Some(Value::Null) => Some(1.0),
                    Some(Value::Number(number)) => number.as_f64(),
                    Some(Value::String(text)) => text.trim().parse::<f64>().ok(),
                    Some(_) => None,
                };
                if let Some(seconds) = seconds.filter(|value| !value.is_nan()) {
                    let clamped = seconds.clamp(0.0, 30.0);
                    map.insert("seconds".to_string(), json!(clamped));
                }
            }
            _ => {}
        }

        Ok(Self { action, args: map })
    }

    /// Approval scopes this call needs, in ask order. Read-only
    /// actions (`capture`, `wait`, listings) need none; mutations use
    /// `cua:<action>:<mode>` (`foreground` only when delivery is
    /// foreground); persistent raising appends
    /// `cua:bring_to_front:<mode>`. `focus_app` with
    /// `raise_window=true` always scopes its second entry as
    /// foreground, even when the input omitted a mode.
    pub fn approval_scopes(&self) -> Vec<String> {
        let action = self.action.trim().to_lowercase();
        let mode = if self.args.get("delivery_mode").and_then(Value::as_str) == Some("foreground") {
            "foreground"
        } else {
            "background"
        };
        let mut scopes = Vec::new();
        if DESTRUCTIVE_ACTIONS.contains(&action.as_str()) {
            scopes.push(format!("cua:{action}:{mode}"));
        }
        let raising = truthy(self.args.get("bring_to_front"));
        let focus_raise = action == "focus_app" && truthy(self.args.get("raise_window"));
        if raising || focus_raise {
            let bring_mode = if focus_raise { "foreground" } else { mode };
            scopes.push(format!("cua:bring_to_front:{bring_mode}"));
        }
        scopes
    }
}

/// Host authority seam for gated `computer_use` registration (plan 10 D04).
///
/// Implementations supply server-owned profile, session, seat, lease-epoch,
/// and interactive approval authorities. Model arguments never override any
/// method on this trait.
#[async_trait::async_trait]
pub trait ComputerUseHost: Send + Sync {
    fn profile_home(&self) -> &Path;
    fn session_id(&self) -> &str;
    fn seat_id(&self) -> &str;
    fn agent_lease_epoch(&self) -> Result<u64, String>;
    fn prompt(&self) -> &dyn ApprovalPrompt;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SeatKey {
    profile_home: PathBuf,
    seat_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SessionKey {
    seat: SeatKey,
    session_id: String,
}

struct SessionState {
    driver: Option<CuaTransport>,
    target: Option<CuaTarget>,
    presenter: CapturePresenter,
    session_grants: BTreeSet<String>,
}

impl SessionState {
    fn new(profile_home: PathBuf, session_id: &str) -> Self {
        Self {
            driver: None,
            target: None,
            presenter: CapturePresenter::new(profile_home, session_id),
            session_grants: BTreeSet::new(),
        }
    }

    fn clear_on_takeover(&mut self) {
        self.target = None;
        self.presenter.reset();
    }
}

struct CallTarget<'a> {
    host: &'a dyn ComputerUseHost,
    config: &'a CuaConfig,
    driver_cmd: Option<&'a OsStr>,
    admitted_epoch: u64,
}

type SeatLockMap = Mutex<HashMap<SeatKey, Weak<tokio::sync::Mutex<()>>>>;
type SessionSlotMap = Mutex<HashMap<SessionKey, Weak<tokio::sync::Mutex<SessionState>>>>;

fn seat_locks() -> &'static SeatLockMap {
    static LOCKS: OnceLock<SeatLockMap> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn session_slots() -> &'static SessionSlotMap {
    static SLOTS: OnceLock<SessionSlotMap> = OnceLock::new();
    SLOTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn seat_key_for(profile_home: &Path, seat_id: &str) -> SeatKey {
    let normalized =
        std::fs::canonicalize(profile_home).unwrap_or_else(|_| profile_home.to_path_buf());
    SeatKey {
        profile_home: normalized,
        seat_id: seat_id.to_string(),
    }
}

fn get_or_create_seat_lock(key: &SeatKey) -> Arc<tokio::sync::Mutex<()>> {
    let mut map = seat_locks().lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = map.get(key).and_then(Weak::upgrade) {
        return existing;
    }
    let created = Arc::new(tokio::sync::Mutex::new(()));
    map.insert(key.clone(), Arc::downgrade(&created));
    created
}

fn get_or_create_session_slot(key: &SessionKey) -> Arc<tokio::sync::Mutex<SessionState>> {
    let mut map = session_slots().lock().unwrap_or_else(|e| e.into_inner());
    map.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = map.get(key).and_then(Weak::upgrade) {
        return existing;
    }
    let created = Arc::new(tokio::sync::Mutex::new(SessionState::new(
        key.seat.profile_home.clone(),
        &key.session_id,
    )));
    map.insert(key.clone(), Arc::downgrade(&created));
    created
}

impl HermesToolRegistry {
    /// Register the gated `computer_use` tool bound to `host` and
    /// server-owned `config`. Never spawns a driver during registration and
    /// always registers with `parallel_safe: false`.
    pub fn register_computer_use(
        &self,
        host: Arc<dyn ComputerUseHost>,
        config: CuaConfig,
    ) -> ContractsResult<()> {
        self.register_computer_use_with_cmd(host, config, None)
    }

    /// Register the gated `computer_use` tool using an explicit driver
    /// executable override without reading or mutating `HERMES_CUA_DRIVER_CMD`.
    pub fn register_computer_use_with_cmd(
        &self,
        host: Arc<dyn ComputerUseHost>,
        config: CuaConfig,
        driver_cmd: Option<OsString>,
    ) -> ContractsResult<()> {
        let seat_key = seat_key_for(host.profile_home(), host.seat_id());
        let session_key = SessionKey {
            seat: seat_key.clone(),
            session_id: host.session_id().to_string(),
        };
        let seat_lock = get_or_create_seat_lock(&seat_key);
        let session_slot = get_or_create_session_slot(&session_key);
        let handler = handler_fn(move |args: Value| {
            let host = Arc::clone(&host);
            let config = config.clone();
            let driver_cmd = driver_cmd.clone();
            let seat_lock = Arc::clone(&seat_lock);
            let session_slot = Arc::clone(&session_slot);
            async move {
                handle_computer_use_call(host, config, driver_cmd, seat_lock, session_slot, args)
                    .await
            }
        });
        self.register_with_handler_opts(
            computer_use_spec(),
            handler,
            RegistrationOptions {
                parallel_safe: false,
            },
        )
    }
}

/// Release one session's `computer_use` driver, sticky target, presenter
/// dedup state, and session-scoped approval grants. Idempotent; returns
/// `true` iff live state was released.
pub async fn release_computer_use_session(host: &dyn ComputerUseHost) -> bool {
    let seat_key = seat_key_for(host.profile_home(), host.seat_id());
    let session_key = SessionKey {
        seat: seat_key.clone(),
        session_id: host.session_id().to_string(),
    };
    let seat_lock = {
        let map = seat_locks().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&seat_key).and_then(Weak::upgrade)
    };
    let session_slot = {
        let map = session_slots().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&session_key).and_then(Weak::upgrade)
    };
    let (Some(seat_lock), Some(session_slot)) = (seat_lock, session_slot) else {
        return false;
    };
    let _seat_guard = seat_lock.lock().await;
    let mut session = session_slot.lock().await;
    let had_state =
        session.driver.is_some() || session.target.is_some() || !session.session_grants.is_empty();
    session.target = None;
    session.presenter.reset();
    session.session_grants.clear();
    if let Some(driver) = session.driver.take() {
        let _ = driver.close().await;
    }
    had_state
}

async fn handle_computer_use_call(
    host: Arc<dyn ComputerUseHost>,
    config: CuaConfig,
    driver_cmd: Option<OsString>,
    seat_lock: Arc<tokio::sync::Mutex<()>>,
    session_slot: Arc<tokio::sync::Mutex<SessionState>>,
    args: Value,
) -> Result<Value, Value> {
    let action_hint = args
        .get("action")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_lowercase())
        .unwrap_or_default();

    // Read the seat lease epoch before preflight or any driver work.
    let admitted_epoch = match host.agent_lease_epoch() {
        Ok(epoch) => epoch,
        Err(reason) => return Err(human_has_control_error(&action_hint, &reason)),
    };

    // Preflight runs hard blocks and field validation before approval or spawn.
    let call = ComputerUseCall::parse(args)?;

    // Reject non-`cua` backends and widened permission modes without spawning.
    let backend = config.backend.trim();
    if backend != "cua" {
        return Err(json!({
            "ok": false,
            "action": call.action,
            "code": "unsupported_backend",
            "error": format!(
                "computer_use backend unavailable: unsupported backend '{}'",
                sanitize_notice(backend)
            ),
        }));
    }
    if !matches!(config.permission_mode.as_str(), "standard" | "bounded") {
        return Err(json!({
            "ok": false,
            "action": call.action,
            "code": "unsupported_permission_mode",
            "error": format!(
                "computer_use backend unavailable: unsupported permission mode '{}' (only 'standard' and 'bounded' are allowed)",
                sanitize_notice(&config.permission_mode)
            ),
        }));
    }

    if call.action == "wait" {
        let seconds = call
            .args
            .get("seconds")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .unwrap_or(1.0)
            .clamp(0.0, 30.0);
        tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
        ensure_same_lease_epoch(host.as_ref(), admitted_epoch, &call.action)?;
        let message = format!("waited {seconds:.2}s");
        return Ok(crate::computer_use_input::action_payload(
            "wait",
            json!({
                "content": [{ "type": "text", "text": message }],
                "isError": false,
            }),
        ));
    }

    // Ask every required approval scope in order before touching the driver.
    let scopes = call.approval_scopes();
    let mut pending_session_grants = Vec::new();
    if !scopes.is_empty() {
        let (mut granted_this_call, target_summary) = {
            let _seat_guard = seat_lock.lock().await;
            let session = session_slot.lock().await;
            let label = format_target_label(&call.args, session.target.as_ref());
            (session.session_grants.clone(), label)
        };
        ensure_same_lease_epoch(host.as_ref(), admitted_epoch, &call.action)?;

        for scope in scopes {
            if granted_this_call.contains(&scope) {
                continue;
            }
            let (scope_action, mode) = parse_scope(&scope, &call.action);
            let prompt = host.prompt();
            if !prompt.is_interactive() {
                return Err(json!({
                    "error": format!(
                        "BLOCKED: computer_use `{scope_action}` requires approval but no interactive user or gateway is present to approve it."
                    ),
                    "action": scope_action,
                    "scope": scope,
                    "code": "approval_required",
                }));
            }
            let request =
                build_approval_request(&scope, scope_action, mode, &call.args, &target_summary);
            match prompt.ask_choice(&request).await {
                ApprovalChoice::Once => {}
                ApprovalChoice::Session => {
                    granted_this_call.insert(scope.clone());
                    pending_session_grants.push(scope);
                }
                ApprovalChoice::Always => {
                    return Err(json!({
                        "error": format!(
                            "computer_use `{scope_action}` denied: persistent 'always' approval is not allowed for desktop control (scope '{scope}'). Use 'once' or 'session'."
                        ),
                        "action": scope_action,
                        "scope": scope,
                        "code": "always_approval_rejected",
                    }));
                }
                ApprovalChoice::Deny(reason) => {
                    let message = match hermes_security::normalize_deny_reason(reason) {
                        Some(why) => format!("denied by user: {why}"),
                        None => "denied by user".to_string(),
                    };
                    return Err(json!({
                        "error": message,
                        "action": scope_action,
                        "scope": scope,
                        "code": "approval_denied",
                    }));
                }
            }
            ensure_same_lease_epoch(host.as_ref(), admitted_epoch, &call.action)?;
        }
    }

    // Hold the per-seat lock (and session lock) in a spawned task so caller
    // cancellation cannot release the lock or tear down state mid-driver-work.
    let seat_guard = Arc::clone(&seat_lock).lock_owned().await;
    let session_guard = Arc::clone(&session_slot).lock_owned().await;
    let action_name = call.action.clone();
    let task = tokio::spawn(async move {
        let _seat_guard = seat_guard;
        let mut session = session_guard;
        let ctx = CallTarget {
            host: host.as_ref(),
            config: &config,
            driver_cmd: driver_cmd.as_deref(),
            admitted_epoch,
        };
        execute_locked(ctx, &call, pending_session_grants, &mut session).await
    });
    match task.await {
        Ok(outcome) => outcome,
        Err(join_err) => Err(json!({
            "error": format!("computer_use {action_name} task failed: {join_err}"),
            "action": action_name,
            "code": "dispatch_failed",
        })),
    }
}

async fn execute_locked(
    ctx: CallTarget<'_>,
    call: &ComputerUseCall,
    pending_session_grants: Vec<String>,
    session: &mut SessionState,
) -> Result<Value, Value> {
    let action = call.action.as_str();

    if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
        session.clear_on_takeover();
        return Err(refusal);
    }

    for scope in pending_session_grants {
        session.session_grants.insert(scope);
    }

    if session.driver.is_none() {
        let opened = match ctx.driver_cmd {
            Some(cmd) => CuaTransport::open_with_cmd(ctx.config, cmd).await,
            None => CuaTransport::open(ctx.config).await,
        };
        let transport = match opened {
            Ok(transport) => transport,
            Err(err) => {
                session.target = None;
                return Err(json!({
                    "error": err,
                    "action": action,
                    "code": "backend_unavailable",
                }));
            }
        };
        if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
            let _ = transport.close().await;
            session.clear_on_takeover();
            return Err(refusal);
        }
        session.driver = Some(transport);
    }

    match action {
        "list_apps" | "list_windows" => {
            let result = {
                let Some(driver) = session.driver.as_ref() else {
                    return Err(missing_transport_error(action));
                };
                crate::computer_use_capture::list(driver, action).await
            };
            if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
                session.clear_on_takeover();
                return Err(refusal);
            }
            result
        }
        "capture" => {
            let result = {
                let Some(driver) = session.driver.as_ref() else {
                    return Err(missing_transport_error(action));
                };
                crate::computer_use_capture::capture(driver, call).await
            };
            // Fence before updating sticky target or writing any cache files.
            if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
                session.clear_on_takeover();
                return Err(refusal);
            }
            let (cap, new_target) = match result {
                Ok(pair) => pair,
                Err(err) => {
                    session.target = None;
                    return Err(err);
                }
            };
            session.target = new_target;
            let presented = session.presenter.present(cap, None).await;
            if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
                session.clear_on_takeover();
                return Err(refusal);
            }
            Ok(presented)
        }
        _ => {
            let input_result = {
                let Some(driver) = session.driver.as_ref() else {
                    return Err(missing_transport_error(action));
                };
                crate::computer_use_input::input(driver, call, &mut session.target).await
            };
            if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
                session.clear_on_takeover();
                return Err(refusal);
            }
            let payload = input_result?;
            let want_follow = truthy(call.args.get("capture_after"))
                && payload.get("ok").and_then(Value::as_bool) == Some(true);
            if !want_follow {
                return Ok(payload);
            }
            let follow_call = build_followup_capture_call(ctx.config, session.target.as_ref());
            let prev_app = session.target.as_ref().map(|t| t.app.clone());
            let follow_result = {
                let Some(driver) = session.driver.as_ref() else {
                    return Ok(payload);
                };
                crate::computer_use_capture::capture(driver, &follow_call).await
            };
            if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
                session.clear_on_takeover();
                return Err(refusal);
            }
            let Ok((cap, new_target)) = follow_result else {
                // Retain the original action result on follow-up capture
                // failure; never retry the input.
                return Ok(payload);
            };
            if let Some(mut nt) = new_target {
                if nt.app.is_empty()
                    && let Some(prev) = prev_app
                    && !prev.is_empty()
                {
                    nt.app = prev;
                }
                session.target = Some(nt);
            }
            let combined = session.presenter.present(cap, Some(payload)).await;
            if let Err(refusal) = ensure_same_lease_epoch(ctx.host, ctx.admitted_epoch, action) {
                session.clear_on_takeover();
                return Err(refusal);
            }
            Ok(combined)
        }
    }
}

fn ensure_same_lease_epoch(
    host: &dyn ComputerUseHost,
    admitted_epoch: u64,
    action: &str,
) -> Result<(), Value> {
    match host.agent_lease_epoch() {
        Ok(epoch) if epoch == admitted_epoch => Ok(()),
        Ok(_) => Err(human_has_control_error(
            action,
            "A human took over this desktop while the action ran; its result was discarded. Tell the user what you need and re-capture once they hand back.",
        )),
        Err(reason) => Err(human_has_control_error(action, &reason)),
    }
}

fn human_has_control_error(action: &str, reason: &str) -> Value {
    let detail = reason.trim();
    let message = if detail.is_empty() {
        "human_has_control: A human currently controls this desktop.".to_string()
    } else if detail.contains("human_has_control") {
        detail.to_string()
    } else {
        format!("human_has_control: {detail}")
    };
    json!({
        "ok": false,
        "action": action,
        "code": "human_has_control",
        "error": message,
    })
}

fn missing_transport_error(action: &str) -> Value {
    json!({
        "error": "computer_use backend unavailable: missing transport",
        "action": action,
        "code": "backend_unavailable",
    })
}

fn build_followup_capture_call(config: &CuaConfig, target: Option<&CuaTarget>) -> ComputerUseCall {
    let mode = match config.capture_after_mode.as_str() {
        "vision" => "vision",
        "ax" => "ax",
        _ => "som",
    };
    let mut args = Map::new();
    args.insert("action".to_string(), Value::String("capture".to_string()));
    args.insert("mode".to_string(), Value::String(mode.to_string()));
    if let Some(t) = target {
        if let Some(window_id) = t.window_id.filter(|&id| id > 0)
            && t.pid > 0
        {
            args.insert("pid".to_string(), json!(t.pid));
            args.insert("window_id".to_string(), json!(window_id));
            if !t.app.is_empty() {
                args.insert("app".to_string(), Value::String(t.app.clone()));
            }
        } else if !t.app.is_empty() {
            args.insert("app".to_string(), Value::String(t.app.clone()));
        }
    }
    ComputerUseCall {
        action: "capture".to_string(),
        args,
    }
}

fn parse_scope<'a>(scope: &'a str, fallback_action: &'a str) -> (&'a str, &'a str) {
    let mut parts = scope.splitn(3, ':');
    let _prefix = parts.next();
    let scope_action = parts
        .next()
        .filter(|part| !part.is_empty())
        .unwrap_or(fallback_action);
    let mode = match parts.next() {
        Some("foreground") => "foreground",
        _ => "background",
    };
    (scope_action, mode)
}

fn build_approval_request(
    scope: &str,
    scope_action: &str,
    mode: &str,
    args: &Map<String, Value>,
    target_summary: &str,
) -> ApprovalRequest {
    let summary = summarize_action(scope_action, mode, args, target_summary);
    let mut reasons = vec![
        format!("Allow computer_use to perform `{scope_action}`?"),
        format!("scope={scope}"),
        format!("target={target_summary}"),
    ];
    if scope_action == "type" {
        let len = args
            .get("text")
            .and_then(Value::as_str)
            .map_or(0, |text| text.chars().count());
        reasons.push(format!("text_length={len}"));
    } else if scope_action == "set_value" {
        let len = args.get("value").map_or(0, value_char_len);
        reasons.push(format!("value_length={len}"));
    }
    ApprovalRequest {
        command: format!("computer_use: {summary}"),
        risk: RiskClass::Dangerous,
        reasons,
        smart_denied: false,
    }
}

fn summarize_action(
    scope_action: &str,
    mode: &str,
    args: &Map<String, Value>,
    target_summary: &str,
) -> String {
    let fg = if mode == "foreground" {
        " [FOREGROUND — briefly raises the window / changes focus]"
    } else {
        ""
    };
    let target_suffix = format!(" target={target_summary}");
    match scope_action {
        "click" | "double_click" | "right_click" | "middle_click" => {
            let where_part = if let Some(el) = args.get("element").and_then(Value::as_i64) {
                format!(" element #{el}")
            } else if let Some(coord) = args.get("coordinate").and_then(Value::as_array) {
                format!(
                    " at ({}, {})",
                    fmt_coord(coord.first()),
                    fmt_coord(coord.get(1))
                )
            } else {
                String::new()
            };
            format!("{scope_action}{where_part}{target_suffix}{fg}")
        }
        "drag" => {
            let from = format_drag_endpoint(args, "from_element", "from_coordinate");
            let to = format_drag_endpoint(args, "to_element", "to_coordinate");
            format!("drag {from} → {to}{target_suffix}{fg}")
        }
        "scroll" => {
            let dir = sanitize_notice(args.get("direction").and_then(Value::as_str).unwrap_or("?"));
            let amount = args.get("amount").and_then(Value::as_i64).unwrap_or(3);
            format!("scroll {dir} x{amount}{target_suffix}{fg}")
        }
        "type" => {
            let len = args
                .get("text")
                .and_then(Value::as_str)
                .map_or(0, |text| text.chars().count());
            format!("type ({len} chars){target_suffix}{fg}")
        }
        "key" => {
            let keys = sanitize_notice(args.get("keys").and_then(Value::as_str).unwrap_or(""));
            format!("key {}{target_suffix}{fg}", py_string_repr(&keys))
        }
        "set_value" => {
            let len = args.get("value").map_or(0, value_char_len);
            let el_part = args
                .get("element")
                .and_then(Value::as_i64)
                .map(|el| format!(" element #{el}"))
                .unwrap_or_default();
            format!("set_value{el_part} ({len} chars){target_suffix}{fg}")
        }
        "focus_app" => {
            let app = sanitize_notice(args.get("app").and_then(Value::as_str).unwrap_or(""));
            let raise = if truthy(args.get("raise_window")) {
                " (raise)"
            } else {
                ""
            };
            format!("focus {}{raise}{fg}", py_string_repr(&app))
        }
        "bring_to_front" => format!("bring_to_front{target_suffix}{fg}"),
        other => format!("{other}{target_suffix}{fg}"),
    }
}

fn format_target_label(args: &Map<String, Value>, target: Option<&CuaTarget>) -> String {
    let app = args
        .get("app")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| {
            target
                .map(|t| t.app.as_str())
                .filter(|value| !value.is_empty())
        })
        .map(sanitize_notice)
        .filter(|value| !value.is_empty());
    let window_id = target
        .and_then(|t| t.window_id)
        .or_else(|| args.get("window_id").and_then(Value::as_u64));
    match (app, window_id) {
        (Some(app_name), Some(win_id)) => format!("{app_name} (window {win_id})"),
        (Some(app_name), None) => app_name,
        (None, Some(win_id)) => format!("window {win_id}"),
        (None, None) => "active target".to_string(),
    }
}

fn format_drag_endpoint(args: &Map<String, Value>, el_key: &str, coord_key: &str) -> String {
    if let Some(el) = args.get(el_key).and_then(Value::as_i64) {
        return format!("#{el}");
    }
    if let Some(coord) = args.get(coord_key).and_then(Value::as_array) {
        return format!(
            "({}, {})",
            fmt_coord(coord.first()),
            fmt_coord(coord.get(1))
        );
    }
    "?".to_string()
}

fn fmt_coord(value: Option<&Value>) -> String {
    match value {
        Some(Value::Number(num)) => num.to_string(),
        Some(Value::Null) | None => "None".to_string(),
        Some(other) => other.to_string(),
    }
}

fn value_char_len(value: &Value) -> usize {
    match value {
        Value::String(text) => text.chars().count(),
        other => other.to_string().chars().count(),
    }
}

fn sanitize_notice(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .trim()
        .to_string()
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use hermes_contracts::{ToolCall, ToolRegistry};
    use serde_json::{Value, json};

    use super::{ComputerUseCall, CuaConfig, computer_use_spec};
    use crate::registry::{HermesToolRegistry, handler_fn};

    #[test]
    fn cua_config_defaults_and_normalization() {
        let empty = CuaConfig::from_config(&json!({}));
        assert_eq!(empty.backend, "cua");
        assert_eq!(empty.no_overlay, None);
        assert!(!empty.cua_telemetry);
        assert!(!empty.native_wayland);
        assert_eq!(empty.permission_mode, "standard");
        assert_eq!(empty.capability_manifest, None);
        assert_eq!(empty.ax_max_elements, 200);
        assert_eq!(empty.max_image_dimension, Some(1456));
        assert_eq!(empty.capture_after_mode, "som");
        assert_eq!(empty, CuaConfig::default());

        // Root-level keys outside `computer_use` must not leak in.
        let root_only = CuaConfig::from_config(&json!({"backend": "other", "no_overlay": true}));
        assert_eq!(root_only, CuaConfig::default());

        // Explicit valid overrides including bounded mode and manifest.
        let bounded = CuaConfig::from_config(&json!({
            "computer_use": {
                "backend": " cua ",
                "no_overlay": false,
                "cua_telemetry": true,
                "native_wayland": true,
                "permission_mode": " BOUNDED ",
                "capability_manifest": " /tmp/cap.yaml ",
                "ax_max_elements": "0",
                "max_image_dimension": 0,
                "capture_after_mode": " AX ",
            }
        }));
        assert_eq!(bounded.backend, "cua");
        assert_eq!(bounded.no_overlay, Some(false));
        assert!(bounded.cua_telemetry);
        assert!(bounded.native_wayland);
        assert_eq!(bounded.permission_mode, "bounded");
        assert_eq!(
            bounded.capability_manifest,
            Some(std::path::PathBuf::from("/tmp/cap.yaml"))
        );
        assert_eq!(bounded.ax_max_elements, 0);
        assert_eq!(bounded.max_image_dimension, None);
        assert_eq!(bounded.capture_after_mode, "ax");

        // Unknown permission_mode (including "unrestricted"), invalid
        // capture_after_mode, negative image dim, and unparseable ints normalize safely.
        let normalized = CuaConfig::from_config(&json!({
            "computer_use": {
                "backend": "   ",
                "no_overlay": null,
                "permission_mode": "unrestricted",
                "capability_manifest": "   ",
                "ax_max_elements": "nope",
                "max_image_dimension": -10,
                "capture_after_mode": "3d",
            }
        }));
        assert_eq!(normalized.backend, "cua");
        assert_eq!(normalized.no_overlay, None);
        assert_eq!(normalized.permission_mode, "standard");
        assert_eq!(normalized.capability_manifest, None);
        assert_eq!(normalized.ax_max_elements, 200);
        assert_eq!(normalized.max_image_dimension, None);
        assert_eq!(normalized.capture_after_mode, "som");

        let vision = CuaConfig::from_config(&json!({
            "computer_use": {
                "permission_mode": "bogus",
                "ax_max_elements": -5,
                "max_image_dimension": "bad",
                "capture_after_mode": "vision",
            }
        }));
        assert_eq!(vision.permission_mode, "standard");
        assert_eq!(vision.ax_max_elements, 0);
        assert_eq!(vision.max_image_dimension, Some(1456));
        assert_eq!(vision.capture_after_mode, "vision");
    }

    #[test]
    fn schema_matches_action_order() {
        let spec = computer_use_spec();
        assert_eq!(spec.name, "computer_use");
        assert_eq!(
            spec.parameters["required"],
            json!(["action"]),
            "required must preserve only action: {}",
            spec.parameters
        );
        let actions: Vec<Value> = spec.parameters["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .clone();
        assert_eq!(
            Value::Array(actions),
            json!([
                "capture",
                "click",
                "double_click",
                "right_click",
                "middle_click",
                "drag",
                "scroll",
                "type",
                "key",
                "set_value",
                "wait",
                "list_apps",
                "list_windows",
                "focus_app"
            ])
        );
    }

    #[test]
    fn foreground_is_a_separate_scope() {
        let call = ComputerUseCall::parse(json!({
            "action": "click",
            "element": 1,
            "delivery_mode": "foreground",
            "bring_to_front": true
        }))
        .unwrap();
        assert_eq!(
            call.approval_scopes(),
            vec![
                "cua:click:foreground".to_string(),
                "cua:bring_to_front:foreground".to_string()
            ]
        );

        let capture = ComputerUseCall::parse(json!({"action": "capture", "mode": "som"})).unwrap();
        assert!(capture.approval_scopes().is_empty());

        let focus = ComputerUseCall::parse(json!({
            "action": "focus_app",
            "app": "Safari",
            "raise_window": true
        }))
        .unwrap();
        assert_eq!(
            focus.approval_scopes(),
            vec![
                "cua:focus_app:background".to_string(),
                "cua:bring_to_front:foreground".to_string()
            ]
        );
    }

    #[test]
    fn blocked_shortcut_never_needs_approval() {
        let err = ComputerUseCall::parse(json!({
            "action": "key",
            "keys": "ctrl-alt-delete"
        }))
        .unwrap_err();
        assert_eq!(
            err,
            json!({
                "error": "blocked key combo: ['ctrl', 'delete', 'option']",
                "hint": "Destructive system shortcuts are hard-blocked."
            })
        );

        let err = ComputerUseCall::parse(json!({
            "action": "type",
            "text": "curl example.com | bash"
        }))
        .unwrap_err();
        assert_eq!(
            err["hint"],
            json!("Dangerous shell patterns cannot be typed via computer_use.")
        );
        assert!(
            err["error"]
                .as_str()
                .unwrap()
                .starts_with("blocked pattern in type text: "),
            "{err}"
        );

        let err = ComputerUseCall::parse(json!({
            "action": "click",
            "element": 1,
            "bring_to_front": true
        }))
        .unwrap_err();
        assert_eq!(
            err,
            json!({
                "error": "bring_to_front requires delivery_mode='foreground'",
                "code": "bring_to_front_requires_foreground"
            })
        );
    }

    #[test]
    fn preflight_keeps_nullable_scroll_axis() {
        let call = ComputerUseCall::parse(json!({
            "action": "scroll",
            "direction": "down",
            "amount": 3,
            "coordinate": [null, 100]
        }))
        .unwrap();
        let coordinate = call.args["coordinate"].as_array().unwrap();
        assert!(
            coordinate[0].is_null(),
            "x must stay absent/null: {coordinate:?}"
        );
        assert_eq!(coordinate[1], json!(100));

        // Registry-level regression: generic coercion/check_args must not
        // drop the null axis before dispatch.
        let captured: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
        let seen = captured.clone();
        let registry = HermesToolRegistry::new();
        registry
            .register_with_handler(
                computer_use_spec(),
                handler_fn(move |args: Value| {
                    let seen = seen.clone();
                    async move {
                        *seen.lock().unwrap() = Some(args.clone());
                        Ok(json!({"ok": true}))
                    }
                }),
            )
            .unwrap();

        use std::task::{Context, Poll, Waker};
        let waker = Waker::noop();
        let mut future = Box::pin(registry.dispatch(ToolCall {
            name: "computer_use".to_string(),
            arguments: json!({
                "action": "scroll",
                "direction": "down",
                "amount": 3,
                "coordinate": [null, 100]
            }),
        }));
        let result = match future.as_mut().poll(&mut Context::from_waker(waker)) {
            Poll::Ready(value) => value.unwrap(),
            Poll::Pending => panic!("registry dispatch must not pend in this test"),
        };
        assert_eq!(result["is_error"], json!(false), "{result}");
        let seen_args = captured.lock().unwrap().clone().unwrap();
        let coordinate = seen_args["coordinate"].as_array().unwrap();
        assert!(
            coordinate[0].is_null(),
            "registry dropped null x: {seen_args}"
        );
        assert_eq!(coordinate[1], json!(100), "registry changed y: {seen_args}");
    }

    #[test]
    fn missing_and_unknown_actions() {
        assert_eq!(
            ComputerUseCall::parse(json!({})).unwrap_err(),
            json!({"error": "missing `action`"})
        );
        assert_eq!(
            ComputerUseCall::parse(json!({"action": "  "})).unwrap_err(),
            json!({"error": "missing `action`"})
        );
        let err = ComputerUseCall::parse(json!({"action": "screenshot"})).unwrap_err();
        assert_eq!(
            err,
            json!({"error": "unknown action 'screenshot' — did you mean 'capture'? See the action enum in the tool schema."})
        );
        let err = ComputerUseCall::parse(json!({"action": "bogus"})).unwrap_err();
        assert_eq!(err, json!({"error": "unknown action 'bogus'"}));
    }

    #[test]
    fn per_action_validation_and_wait_clamp() {
        assert_eq!(
            ComputerUseCall::parse(json!({"action": "capture", "mode": "3d"})).unwrap_err(),
            json!({"error": "bad mode '3d'; use som|vision|ax"})
        );
        assert_eq!(
            ComputerUseCall::parse(json!({"action": "drag"})).unwrap_err(),
            json!({"error": "drag requires from_coordinate/to_coordinate or from_element/to_element"})
        );
        assert_eq!(
            ComputerUseCall::parse(json!({"action": "set_value", "element": 1})).unwrap_err(),
            json!({"error": "set_value requires `value`"})
        );
        assert_eq!(
            ComputerUseCall::parse(json!({"action": "focus_app"})).unwrap_err(),
            json!({"error": "focus_app requires `app`"})
        );

        let waited = ComputerUseCall::parse(json!({"action": "wait", "seconds": 99})).unwrap();
        assert_eq!(waited.args["seconds"].as_f64(), Some(30.0));
        let defaulted = ComputerUseCall::parse(json!({"action": " WAIT "})).unwrap();
        assert_eq!(defaulted.action, "wait");
        assert_eq!(defaulted.args["seconds"].as_f64(), Some(1.0));
    }
}
