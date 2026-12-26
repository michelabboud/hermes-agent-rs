//! Desktop target resolution and capture for `computer_use` (plan 10 D03a).
//!
//! Ports Python `tools/computer_use/cua_backend_capture.py` (window discovery,
//! target selection, `capture()`, `list_apps()`, `list_windows()`, and focus
//! target matching) and `tools/computer_use/cua_backend_parse.py` (MCP envelope
//! extraction, window ingestion, structured/markdown element parsing, and
//! placeholder-ID filtering) onto the private [`CuaTransport`] from D02.
//!
//! Design invariants:
//! - Only positive integer `pid` and `window_id` values are accepted as targets;
//!   zero/negative schema-filler IDs are treated as unset (`is_placeholder_id`).
//! - Driver-supplied image file paths are never opened; pixels are decoded from
//!   inline MCP base64 image blocks or `structuredContent` fields only, and
//!   MIME/dimensions are detected from the decoded bytes.
//! - Opaque `element_token` values live exclusively in [`CuaTarget::tokens`],
//!   never inside [`Capture::elements`]. Every successful capture constructs a
//!   fresh [`CuaTarget`] bound to `driver.generation()`, rotating/clearing prior
//!   tokens automatically.
//! - Full-screen captures (`app="screen"` and aliases) bypass window
//!   enumeration, return pixels only, and always return `None` as the target so
//!   they never arm input.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use hermes_media::vision::{probe_image_dimensions, sniff_image_mime};
use regex::Regex;
use serde_json::{Map, Value, json};

use crate::computer_use::{ComputerUseCall, CuaTransport, DEFAULT_AX_MAX_ELEMENTS};

const FULL_SCREEN_SENTINELS: &[&str] = &["screen", "fullscreen", "full screen", "all"];
const DESKTOP_SHELL_SENTINELS: &[&str] = &["desktop"];
const DESKTOP_WINDOW_NAMES: &[&str] = &[
    "progman",
    "workerw",
    "program manager",
    "shell_traywnd",
    "taskbar",
    "finder",
    "desktop",
    "dock",
];
const DESKTOP_BACKDROP_NAMES: &[&str] =
    &["progman", "workerw", "program manager", "finder", "desktop"];
const NON_APP_WINDOW_TITLE_PREFIXES: &[&str] = &["@!", "Desktop", "gnome-shell", "GNOME Shell"];
const APP_ALIAS_KEYS: &[&str] = &["bundle_id", "bundleId", "name", "app_name", "display_name"];
const FULL_SCREEN_NOTE: &str = "full-screen capture has no interactable elements; to act on what you see, call capture(app='<AppName>') for that app's clickable element list, or capture(app='desktop') for the desktop shell (wallpaper icons / taskbar) with elements";
const NO_DESKTOP_IMAGE_MSG: &str = "<get_desktop_state returned no image; the driver may predate the desktop capture lane — try capture(app='<AppName>') for a specific window>";

/// Sticky target produced by a successful window capture (never by a
/// full-screen capture). Element tokens are bound to this target and the
/// driver transport `generation` that produced them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuaTarget {
    pub pid: u64,
    pub window_id: Option<u64>,
    pub app: String,
    pub generation: u64,
    pub tokens: BTreeMap<u64, String>,
}

/// Normalized result of one `capture` call. Internal element tokens are never
/// placed inside `elements`.
#[derive(Debug, Clone, PartialEq)]
pub struct Capture {
    pub mode: String,
    pub app: String,
    pub title: String,
    pub elements: Vec<Value>,
    pub image: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub mime: Option<String>,
    pub ax_max_elements: usize,
    pub note: Option<String>,
}

/// Normalized `list_windows` entry with verified positive `pid` and `window_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowInfo {
    pub app_name: String,
    pub pid: u64,
    pub window_id: u64,
    pub off_screen: bool,
    pub title: String,
    pub z_index: f64,
}

impl WindowInfo {
    fn to_json(&self) -> Value {
        let z_value = if self.z_index.fract() == 0.0
            && (i64::MIN as f64..i64::MAX as f64).contains(&self.z_index)
        {
            json!(self.z_index as i64)
        } else {
            json!(self.z_index)
        };
        json!({
            "app_name": self.app_name,
            "pid": self.pid,
            "window_id": self.window_id,
            "off_screen": self.off_screen,
            "title": self.title,
            "z_index": z_value,
        })
    }
}

/// Resolve the target window and capture it in `som`, `ax`, or `vision` mode.
///
/// Full-screen captures return `Ok((capture, None))` so they never arm input.
/// Any failure returns an error JSON value; callers must clear any previously
/// armed target when this returns `Err`.
pub async fn capture(
    driver: &CuaTransport,
    call: &ComputerUseCall,
) -> Result<(Capture, Option<CuaTarget>), Value> {
    let mode = call
        .args
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("som");
    if !matches!(mode, "som" | "vision" | "ax") {
        return Err(capture_error(
            &format!("bad mode {}; use som|vision|ax", py_string_repr(mode)),
            "bad_mode",
        ));
    }

    let app = call
        .args
        .get("app")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty());

    let raw_pid = present_non_placeholder(call.args.get("pid"));
    let raw_window_id = present_non_placeholder(call.args.get("window_id"));
    let exact_target = raw_pid.is_some() || raw_window_id.is_some();

    if !exact_target
        && let Some(app_name) = app
        && FULL_SCREEN_SENTINELS.contains(&app_name.trim().to_ascii_lowercase().as_str())
    {
        return capture_full_screen(driver).await.map(|cap| (cap, None));
    }

    let windows = resolve_capture_windows(driver, app, raw_pid, raw_window_id).await?;
    let active_window_id = if !exact_target && app.is_none() && cfg!(target_os = "linux") {
        let preview = linux_implicit_pool(&windows, false);
        if preview.len() > 1 && z_index_uninformative(&preview) {
            linux_x11_active_window_id().await
        } else {
            None
        }
    } else {
        None
    };

    let Some(selected) =
        select_capture_target_with_active(&windows, app.is_some(), exact_target, active_window_id)
    else {
        return Err(capture_error(
            "<no on-screen window available for capture>",
            "no_target_window",
        ));
    };

    let app_name = selected.app_name.clone();
    let max_elements = DEFAULT_AX_MAX_ELEMENTS;

    let (cap, tokens) = if mode == "vision" {
        let (image, width, height, mime, title) =
            capture_vision(driver, &selected, max_elements).await?;
        (
            Capture {
                mode: "vision".to_string(),
                app: app_name.clone(),
                title,
                elements: Vec::new(),
                image: Some(image),
                width,
                height,
                mime,
                ax_max_elements: 0,
                note: None,
            },
            BTreeMap::new(),
        )
    } else {
        capture_window_state(driver, mode, &selected, max_elements).await?
    };

    let target = CuaTarget {
        pid: selected.pid,
        window_id: Some(selected.window_id),
        app: app_name,
        generation: driver.generation(),
        tokens,
    };
    Ok((cap, Some(target)))
}

/// Execute `list_apps` or `list_windows` and return the Python envelope shape
/// (`{"apps": [...], "count": N}` or `{"windows": [...], "count": N}`).
pub async fn list(driver: &CuaTransport, action: &str) -> Result<Value, Value> {
    match action {
        "list_apps" => {
            let apps = list_apps_raw(driver).await?;
            let count = apps.len();
            Ok(json!({ "apps": apps, "count": count }))
        }
        "list_windows" => {
            let windows: Vec<Value> = list_windows_raw(driver)
                .await?
                .into_iter()
                .map(|window| window.to_json())
                .collect();
            let count = windows.len();
            Ok(json!({ "windows": windows, "count": count }))
        }
        other => Err(json!({
            "error": format!("unknown list action {}", py_string_repr(other)),
            "code": "unknown_action",
        })),
    }
}

/// Resolve the frontmost matching on-screen window for `focus_app` (reusable
/// by D03b without duplicating window discovery or alias matching).
pub async fn resolve_focus_target(driver: &CuaTransport, app: &str) -> Result<WindowInfo, Value> {
    let windows = list_windows_raw(driver).await?;
    let matched = match_windows_for_app(driver, &windows, app).await;
    matched.into_iter().next().ok_or_else(|| {
        json!({
            "ok": false,
            "action": "focus_app",
            "code": "no_app_match",
            "error": format!("No on-screen window found for app {}.", py_string_repr(app)),
        })
    })
}

/// Parse structured `list_windows` entries from a raw MCP tool result, keeping
/// only entries with positive integer `pid` and `window_id`, sorted frontmost
/// first (`z_index` descending).
pub fn parse_windows(raw: &Value) -> Vec<WindowInfo> {
    let mut windows = Vec::new();
    for entry in windows_from_tool_result(raw) {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(pid) = positive_u64(obj.get("pid")) else {
            continue;
        };
        let Some(window_id) = positive_u64(obj.get("window_id")) else {
            continue;
        };
        let app_name = obj
            .get("app_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let title = obj
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let off_screen = obj.get("is_on_screen").and_then(Value::as_bool) == Some(false);
        let z_index = obj
            .get("z_index")
            .and_then(|value| match value {
                Value::Number(num) => num.as_f64().filter(|n| n.is_finite()),
                _ => None,
            })
            .unwrap_or(0.0);
        windows.push(WindowInfo {
            app_name,
            pid,
            window_id,
            off_screen,
            title,
            z_index,
        });
    }
    windows.sort_by(|a, b| b.z_index.total_cmp(&a.z_index));
    windows
}

/// Choose the best window from z-sorted (frontmost-first) `list_windows` output.
/// Implicit captures skip off-screen rows and the driver's own UI window when
/// external candidates exist; exact targets keep the selected pair untouched.
pub fn select_capture_target(
    windows: &[WindowInfo],
    app_requested: bool,
    exact_target: bool,
) -> Option<WindowInfo> {
    select_capture_target_with_active(windows, app_requested, exact_target, None)
}

fn select_capture_target_with_active(
    windows: &[WindowInfo],
    app_requested: bool,
    exact_target: bool,
    active_window_id: Option<u64>,
) -> Option<WindowInfo> {
    if windows.is_empty() {
        return None;
    }
    let mut pool: Vec<&WindowInfo> = windows.iter().filter(|w| !w.off_screen).collect();
    if !exact_target {
        let external: Vec<&WindowInfo> = pool
            .iter()
            .copied()
            .filter(|w| !is_cua_driver_self_window(w))
            .collect();
        if !external.is_empty() {
            pool = external;
        }
    }
    if !exact_target && !app_requested && cfg!(target_os = "linux") {
        let real: Vec<&WindowInfo> = pool
            .iter()
            .copied()
            .filter(|w| is_real_app_window(w))
            .collect();
        if !real.is_empty() {
            pool = real;
        }
        if let Some(active_id) = active_window_id
            && !pool.is_empty()
            && z_index_uninformative(&pool)
            && let Some(hit) = pool.iter().copied().find(|w| w.window_id == active_id)
        {
            return Some(hit.clone());
        }
    }
    Some(pool.first().copied().unwrap_or(&windows[0]).clone())
}

fn linux_implicit_pool(windows: &[WindowInfo], exact_target: bool) -> Vec<&WindowInfo> {
    let mut pool: Vec<&WindowInfo> = windows.iter().filter(|w| !w.off_screen).collect();
    if !exact_target {
        let external: Vec<&WindowInfo> = pool
            .iter()
            .copied()
            .filter(|w| !is_cua_driver_self_window(w))
            .collect();
        if !external.is_empty() {
            pool = external;
        }
    }
    let real: Vec<&WindowInfo> = pool
        .iter()
        .copied()
        .filter(|w| is_real_app_window(w))
        .collect();
    if !real.is_empty() { real } else { pool }
}

async fn resolve_capture_windows(
    driver: &CuaTransport,
    app: Option<&str>,
    raw_pid: Option<&Value>,
    raw_window_id: Option<&Value>,
) -> Result<Vec<WindowInfo>, Value> {
    if raw_pid.is_some() || raw_window_id.is_some() {
        let (Some(pid_val), Some(win_val)) = (raw_pid, raw_window_id) else {
            return Err(capture_error(
                "<capture targeting requires both pid and window_id>",
                "invalid_target",
            ));
        };
        let (Some(pid), Some(window_id)) =
            (positive_u64(Some(pid_val)), positive_u64(Some(win_val)))
        else {
            return Err(capture_error(
                "<capture targeting requires positive integer pid and window_id>",
                "invalid_target",
            ));
        };
        return Ok(vec![WindowInfo {
            app_name: app.unwrap_or("").to_string(),
            pid,
            window_id,
            off_screen: false,
            title: String::new(),
            z_index: 0.0,
        }]);
    }

    let windows = list_windows_raw(driver).await?;
    if windows.is_empty() {
        return Err(capture_error(
            &empty_discovery_reason(),
            "empty_window_list",
        ));
    }
    let Some(app_name) = app else {
        return Ok(windows);
    };
    if DESKTOP_SHELL_SENTINELS.contains(&app_name.trim().to_ascii_lowercase().as_str()) {
        let mut desktop: Vec<WindowInfo> = windows
            .into_iter()
            .filter(|w| is_desktop_window(w, DESKTOP_WINDOW_NAMES))
            .collect();
        desktop.sort_by_key(|w| !is_desktop_window(w, DESKTOP_BACKDROP_NAMES));
        if desktop.is_empty() {
            return Err(capture_error(
                &format!(
                    "<no desktop/shell window found for app={}; cua-driver captures one window at a time and exposes no whole-virtual-desktop or per-monitor capture. Call list_apps / capture(app='<AppName>') to target a specific window instead. On Windows the taskbar is 'Shell_TrayWnd' and the desktop is 'Progman'.>",
                    py_string_repr(app_name)
                ),
                "no_desktop_window",
            ));
        }
        return Ok(desktop);
    }

    let matched = match_windows_for_app(driver, &windows, app_name).await;
    if matched.is_empty() {
        return Err(capture_error(
            &format!(
                "<no on-screen window matched app={}; call list_apps to see available app names or bundle IDs (macOS reports localized names, e.g. '計算機' instead of 'Calculator'; some Linux/Qt apps only resolve via list_apps metadata)>",
                py_string_repr(app_name)
            ),
            "no_app_match",
        ));
    }
    Ok(matched)
}

async fn match_windows_for_app(
    driver: &CuaTransport,
    windows: &[WindowInfo],
    app: &str,
) -> Vec<WindowInfo> {
    let app_lower = app.trim().to_lowercase();
    if app_lower.is_empty() {
        return Vec::new();
    }
    let direct_exact: Vec<WindowInfo> = windows
        .iter()
        .filter(|w| w.app_name.to_lowercase().trim() == app_lower)
        .cloned()
        .collect();
    if !direct_exact.is_empty() {
        return direct_exact;
    }

    let running_apps = list_apps_raw(driver).await.unwrap_or_default();
    let mut exact_pids = BTreeSet::new();
    let mut partial_pids = BTreeSet::new();
    for raw_app in &running_apps {
        let Some(obj) = raw_app.as_object() else {
            continue;
        };
        let Some(pid) = positive_u64(obj.get("pid")) else {
            continue;
        };
        if obj.get("running").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        let aliases: BTreeSet<String> = APP_ALIAS_KEYS
            .iter()
            .filter_map(|key| obj.get(*key).and_then(Value::as_str))
            .map(|value| value.trim().to_lowercase())
            .filter(|value| !value.is_empty())
            .collect();
        if aliases.contains(&app_lower) {
            exact_pids.insert(pid);
        } else if aliases.iter().any(|alias| alias.contains(&app_lower)) {
            partial_pids.insert(pid);
        }
    }

    let tier1: Vec<WindowInfo> = windows
        .iter()
        .filter(|w| exact_pids.contains(&w.pid))
        .cloned()
        .collect();
    if !tier1.is_empty() {
        return tier1;
    }
    let tier2: Vec<WindowInfo> = windows
        .iter()
        .filter(|w| w.app_name.to_lowercase().contains(&app_lower))
        .cloned()
        .collect();
    if !tier2.is_empty() {
        return tier2;
    }
    let tier3: Vec<WindowInfo> = windows
        .iter()
        .filter(|w| partial_pids.contains(&w.pid))
        .cloned()
        .collect();
    if !tier3.is_empty() {
        return tier3;
    }
    windows
        .iter()
        .filter(|w| w.app_name.trim().is_empty() && w.title.to_lowercase().contains(&app_lower))
        .cloned()
        .collect()
}

async fn capture_window_state(
    driver: &CuaTransport,
    mode: &str,
    target: &WindowInfo,
    max_elements: usize,
) -> Result<(Capture, BTreeMap<u64, String>), Value> {
    let args = gws_args(driver, target, max_elements, true);
    let raw = call_capture_tool(driver, "get_window_state", args).await?;
    let (tree, mut title) = tree_and_title(&raw);
    let sc = structured_content(&raw);
    let sc_elements = sc
        .and_then(|map| map.get("elements"))
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty());

    let (elements, tokens) = if let Some(raw_elements) = sc_elements {
        parse_elements_from_structured(raw_elements, &target.app_name)
    } else if !tree.is_empty() {
        (
            parse_elements_from_tree(&tree, &target.app_name),
            BTreeMap::new(),
        )
    } else {
        (Vec::new(), BTreeMap::new())
    };

    if title.is_empty()
        && let Some(win_label) = elements
            .iter()
            .find(|el| el.get("role").and_then(Value::as_str) == Some("AXWindow"))
            .and_then(|el| el.get("label").and_then(Value::as_str))
            .filter(|label| !label.is_empty())
    {
        title = win_label.to_string();
    }

    let raw_image = image_from_tool_result(&raw);
    if mode == "ax" {
        if elements.is_empty() && raw_image.is_none() {
            return Err(capture_error(
                "cua-driver get_window_state returned an empty result",
                "empty_capture",
            ));
        }
        return Ok((
            Capture {
                mode: "ax".to_string(),
                app: target.app_name.clone(),
                title,
                elements,
                image: None,
                width: 0,
                height: 0,
                mime: None,
                ax_max_elements: max_elements,
                note: None,
            },
            tokens,
        ));
    }

    let (image, width, height, mime) = match raw_image {
        Some((b64, advertised_mime)) => {
            let decoded = decode_capture_image(&b64, advertised_mime.as_deref(), (0, 0))
                .map_err(|reason| capture_error(&reason, "invalid_image"))?;
            (Some(decoded.0), decoded.1, decoded.2, decoded.3)
        }
        None => (None, 0, 0, None),
    };
    if image.is_none() && elements.is_empty() {
        return Err(capture_error(
            "cua-driver get_window_state returned an empty result",
            "empty_capture",
        ));
    }
    Ok((
        Capture {
            mode: mode.to_string(),
            app: target.app_name.clone(),
            title,
            elements,
            image,
            width,
            height,
            mime,
            ax_max_elements: max_elements,
            note: None,
        },
        tokens,
    ))
}

async fn capture_vision(
    driver: &CuaTransport,
    target: &WindowInfo,
    max_elements: usize,
) -> Result<(Vec<u8>, u32, u32, Option<String>, String), Value> {
    let mut raw_image = None;
    let mut title = String::new();

    if driver.schema("screenshot").is_some() {
        let shot = call_capture_tool(
            driver,
            "screenshot",
            json!({
                "window_id": target.window_id,
                "format": "jpeg",
                "quality": 85,
            }),
        )
        .await?;
        raw_image = image_from_tool_result(&shot);
    }

    if raw_image.is_none() {
        let args = gws_args(driver, target, max_elements, false);
        let gws = call_capture_tool(driver, "get_window_state", args).await?;
        raw_image = image_from_tool_result(&gws);
        title = tree_and_title(&gws).1;
    }

    let Some((b64, advertised_mime)) = raw_image else {
        return Err(capture_error(
            "cua-driver vision capture returned no image",
            "empty_capture",
        ));
    };
    let (bytes, width, height, mime) =
        decode_capture_image(&b64, advertised_mime.as_deref(), (0, 0))
            .map_err(|reason| capture_error(&reason, "invalid_image"))?;
    Ok((bytes, width, height, mime, title))
}

async fn capture_full_screen(driver: &CuaTransport) -> Result<Capture, Value> {
    let previous_scope = if driver.schema("get_config").is_some() {
        match driver.call("get_config", json!({})).await {
            Ok(out) if !is_tool_error(&out) => structured_content(&out)
                .and_then(|map| map.get("capture_scope"))
                .and_then(Value::as_str)
                .map(str::to_string),
            _ => None,
        }
    } else {
        None
    };

    let should_switch = previous_scope
        .as_deref()
        .is_some_and(|scope| scope != "desktop")
        && driver.schema("set_config").is_some();

    if should_switch {
        call_capture_tool(
            driver,
            "set_config",
            json!({ "key": "capture_scope", "value": "desktop" }),
        )
        .await?;
    }

    let desktop_result = call_capture_tool(driver, "get_desktop_state", json!({})).await;

    if should_switch && let Some(prev) = previous_scope.as_deref() {
        let restore = driver
            .call(
                "set_config",
                json!({ "key": "capture_scope", "value": prev }),
            )
            .await;
        let restore_err = match &restore {
            Err(detail) => Some(detail.clone()),
            Ok(out) if is_tool_error(out) => Some(tool_error_message("set_config", out)),
            Ok(_) => None,
        };
        if let Some(reason) = restore_err {
            let _ = driver.close().await;
            return Err(capture_error(
                &format!("failed to restore capture_scope; dropped driver session: {reason}"),
                "capture_scope_restore_failed",
            ));
        }
    }

    let out = desktop_result?;
    let Some((b64, advertised_mime)) = image_from_tool_result(&out) else {
        return Err(capture_error(NO_DESKTOP_IMAGE_MSG, "no_desktop_image"));
    };
    let sc = structured_content(&out);
    let fallback_w = positive_u64(sc.and_then(|map| {
        map.get("screenshot_width")
            .or_else(|| map.get("screen_width"))
    }))
    .and_then(|v| u32::try_from(v).ok())
    .unwrap_or(0);
    let fallback_h = positive_u64(sc.and_then(|map| {
        map.get("screenshot_height")
            .or_else(|| map.get("screen_height"))
    }))
    .and_then(|v| u32::try_from(v).ok())
    .unwrap_or(0);

    let (bytes, width, height, mime) =
        decode_capture_image(&b64, advertised_mime.as_deref(), (fallback_w, fallback_h))
            .map_err(|reason| capture_error(&reason, "invalid_image"))?;

    Ok(Capture {
        mode: "vision".to_string(),
        app: "screen".to_string(),
        title: "Full screen (composited)".to_string(),
        elements: Vec::new(),
        image: Some(bytes),
        width,
        height,
        mime,
        ax_max_elements: 0,
        note: Some(FULL_SCREEN_NOTE.to_string()),
    })
}

async fn list_windows_raw(driver: &CuaTransport) -> Result<Vec<WindowInfo>, Value> {
    let raw = call_capture_tool(driver, "list_windows", json!({ "on_screen_only": true })).await?;
    Ok(parse_windows(&raw))
}

async fn list_apps_raw(driver: &CuaTransport) -> Result<Vec<Value>, Value> {
    let raw = call_capture_tool(driver, "list_apps", json!({})).await?;
    let sc = structured_content(&raw);
    let data = extract_text_data(&raw);
    if let Some(apps) = sc
        .and_then(|map| map.get("apps"))
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        return Ok(apps.clone());
    }
    if let Some(apps) = data
        .as_ref()
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        return Ok(apps.clone());
    }
    if let Some(apps) = data
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|map| map.get("apps"))
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        return Ok(apps.clone());
    }
    if let Some(apps) = raw
        .get("apps")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
    {
        return Ok(apps.clone());
    }
    let from_windows = apps_from_windows(&parse_windows(&raw));
    if !from_windows.is_empty() {
        return Ok(from_windows);
    }
    if let Some(Value::String(text)) = data {
        return Ok(parse_apps_from_text(&text));
    }
    Ok(Vec::new())
}

fn apps_from_windows(windows: &[WindowInfo]) -> Vec<Value> {
    let mut apps = Vec::new();
    let mut seen = BTreeSet::new();
    for window in windows {
        if window.app_name.is_empty() {
            continue;
        }
        let key = (window.app_name.clone(), window.pid);
        if seen.insert(key) {
            apps.push(json!({ "name": window.app_name, "pid": window.pid }));
        }
    }
    apps
}

fn parse_apps_from_text(text: &str) -> Vec<Value> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(.+?)\s+\(pid\s+(\d+)\)").expect("static list_apps fallback regex compiles")
    });
    text.lines()
        .filter_map(|line| {
            let caps = re.captures(line)?;
            let name = caps.get(1)?.as_str().trim();
            let pid = caps.get(2)?.as_str().parse::<u64>().ok()?;
            Some(json!({ "name": name, "pid": pid }))
        })
        .collect()
}

fn gws_args(
    driver: &CuaTransport,
    target: &WindowInfo,
    max_elements: usize,
    allow_tree_format: bool,
) -> Value {
    let mut args = Map::new();
    args.insert("pid".to_string(), json!(target.pid));
    args.insert("window_id".to_string(), json!(target.window_id));
    if max_elements > 0 {
        args.insert("max_elements".to_string(), json!(max_elements));
    }
    if allow_tree_format && schema_supports_tree_format_elements(driver) {
        args.insert("tree_format".to_string(), json!("elements"));
    }
    Value::Object(args)
}

fn schema_supports_tree_format_elements(driver: &CuaTransport) -> bool {
    let Some(schema) = driver.schema("get_window_state") else {
        return false;
    };
    let Some(prop) = schema
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|props| props.get("tree_format"))
    else {
        return false;
    };
    schema_allows_string_value(prop, "elements")
}

fn schema_allows_string_value(schema: &Value, expected: &str) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    if let Some(allowed) = obj.get("enum").and_then(Value::as_array) {
        return allowed.iter().any(|item| item.as_str() == Some(expected));
    }
    if let Some(constant) = obj.get("const") {
        return constant.as_str() == Some(expected);
    }
    for combiner in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(combiner).and_then(Value::as_array) {
            return branches
                .iter()
                .any(|branch| schema_allows_string_value(branch, expected));
        }
    }
    match obj.get("type") {
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => kinds.iter().any(|k| k.as_str() == Some("string")),
        _ => false,
    }
}

async fn call_capture_tool(driver: &CuaTransport, tool: &str, args: Value) -> Result<Value, Value> {
    let out = driver.call(tool, args).await.map_err(|detail| {
        capture_error(
            &format!("cua-driver {tool} failed: {detail}"),
            "driver_error",
        )
    })?;
    if is_tool_error(&out) {
        let message = tool_error_message(tool, &out);
        let code = structured_content(&out)
            .and_then(|sc| sc.get("code").or_else(|| sc.get("reason_code")))
            .and_then(Value::as_str)
            .unwrap_or("driver_error");
        return Err(capture_error(&message, code));
    }
    Ok(out)
}

fn is_tool_error(raw: &Value) -> bool {
    raw.get("isError").and_then(Value::as_bool) == Some(true)
        || raw.get("is_error").and_then(Value::as_bool) == Some(true)
}

fn tool_error_message(tool: &str, raw: &Value) -> String {
    let detail = extract_text_data(raw)
        .and_then(|value| match value {
            Value::String(text) if !text.is_empty() => Some(text),
            _ => None,
        })
        .or_else(|| {
            structured_content(raw)
                .and_then(|sc| sc.get("message"))
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
        });
    match detail {
        Some(text) => format!("cua-driver {tool} failed: {text}"),
        None => format!("cua-driver {tool} failed"),
    }
}

fn structured_content(raw: &Value) -> Option<&Map<String, Value>> {
    raw.get("structuredContent")
        .or_else(|| raw.get("structured_content"))
        .and_then(Value::as_object)
}

fn extract_text_data(raw: &Value) -> Option<Value> {
    let blocks = raw.get("content").and_then(Value::as_array)?;
    let mut chunks = Vec::new();
    for part in blocks {
        if part.get("type").and_then(Value::as_str) == Some("text")
            && let Some(text) = part.get("text").and_then(Value::as_str)
            && !text.is_empty()
        {
            chunks.push(text);
        }
    }
    if chunks.is_empty() {
        return None;
    }
    let joined = chunks.join("\n");
    let trimmed = joined.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        serde_json::from_str::<Value>(trimmed)
            .ok()
            .or(Some(Value::String(joined)))
    } else {
        Some(Value::String(joined))
    }
}

fn windows_from_tool_result(raw: &Value) -> Vec<Value> {
    if let Some(sc) = structured_content(raw)
        && let Some(windows) = sc.get("windows").and_then(Value::as_array)
        && !windows.is_empty()
    {
        return windows.clone();
    }
    if let Some(data_val) = extract_text_data(raw) {
        for key in ["windows", "_legacy_windows"] {
            if let Some(windows) = data_val.get(key).and_then(Value::as_array)
                && !windows.is_empty()
            {
                return windows.clone();
            }
        }
    }
    for key in ["windows", "_legacy_windows"] {
        if let Some(windows) = raw.get(key).and_then(Value::as_array)
            && !windows.is_empty()
        {
            return windows.clone();
        }
    }
    Vec::new()
}

fn image_from_tool_result(raw: &Value) -> Option<(String, Option<String>)> {
    if let Some(blocks) = raw.get("content").and_then(Value::as_array) {
        for part in blocks {
            if part.get("type").and_then(Value::as_str) == Some("image")
                && let Some(data) = part.get("data").and_then(Value::as_str)
                && !data.trim().is_empty()
            {
                let mime = part
                    .get("mimeType")
                    .or_else(|| part.get("mime_type"))
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string);
                return Some((data.to_string(), mime));
            }
        }
    }
    if let Some(sc) = structured_content(raw)
        && let Some(b64) = sc
            .get("screenshot_png_b64")
            .or_else(|| sc.get("png_b64"))
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
    {
        let mime = sc
            .get("screenshot_mime_type")
            .or_else(|| sc.get("mime_type"))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        return Some((b64.to_string(), mime));
    }
    None
}

fn decode_capture_image(
    raw_b64: &str,
    advertised_mime: Option<&str>,
    fallback_dims: (u32, u32),
) -> Result<(Vec<u8>, u32, u32, Option<String>), String> {
    let compact: Vec<u8> = raw_b64
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let bytes = BASE64
        .decode(&compact)
        .map_err(|e| format!("invalid base64 image data: {e}"))?;
    if bytes.is_empty() {
        return Err("decoded image data is empty".to_string());
    }
    let mime = sniff_image_mime(&bytes).map(str::to_string).or_else(|| {
        advertised_mime
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    });
    let (width, height) = match probe_image_dimensions(&bytes) {
        Ok((w, h)) if w > 0 && h > 0 => (w, h),
        _ => fallback_dims,
    };
    Ok((bytes, width, height, mime))
}

fn tree_and_title(raw: &Value) -> (String, String) {
    let text = extract_text_data(raw)
        .and_then(|value| match value {
            Value::String(s) => Some(s),
            _ => None,
        })
        .unwrap_or_default();
    let tree = text
        .split_once('\n')
        .map(|(_, rest)| rest)
        .unwrap_or("")
        .to_string();
    let mut title = structured_content(raw)
        .and_then(|sc| sc.get("window_title"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if title.is_empty() {
        static WINDOW_TITLE_RE: OnceLock<Regex> = OnceLock::new();
        let re = WINDOW_TITLE_RE
            .get_or_init(|| Regex::new(r#"AXWindow\s+"([^"]+)""#).expect("static title regex"));
        if let Some(caps) = re.captures(&tree)
            && let Some(matched) = caps.get(1)
        {
            title = matched.as_str().to_string();
        }
    }
    (tree, title)
}

fn parse_elements_from_structured(
    raw_elements: &[Value],
    app_name: &str,
) -> (Vec<Value>, BTreeMap<u64, String>) {
    let mut elements = Vec::new();
    let mut tokens = BTreeMap::new();
    for raw in raw_elements {
        let Some(obj) = raw.as_object() else {
            continue;
        };
        let Some(idx) = obj.get("element_index").and_then(Value::as_u64) else {
            continue;
        };
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        let label = obj.get("label").and_then(Value::as_str).unwrap_or("");
        let bounds = obj
            .get("frame")
            .and_then(Value::as_object)
            .filter(|frame| !frame.is_empty())
            .and_then(parse_frame_bounds)
            .unwrap_or([0, 0, 0, 0]);
        if let Some(token) = obj
            .get("element_token")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            tokens.insert(idx, token.to_string());
        }
        elements.push(json!({
            "index": idx,
            "role": role,
            "label": label,
            "bounds": bounds,
            "app": app_name,
        }));
    }
    (elements, tokens)
}

fn parse_frame_bounds(frame: &Map<String, Value>) -> Option<[i64; 4]> {
    Some([
        frame_coord(frame.get("x"))?,
        frame_coord(frame.get("y"))?,
        frame_coord(frame.get("w"))?,
        frame_coord(frame.get("h"))?,
    ])
}

fn frame_coord(value: Option<&Value>) -> Option<i64> {
    match value {
        None => Some(0),
        Some(Value::Number(num)) => num
            .as_i64()
            .or_else(|| num.as_f64().filter(|n| n.is_finite()).map(|n| n as i64)),
        Some(Value::String(text)) => text.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn parse_elements_from_tree(markdown: &str, app_name: &str) -> Vec<Value> {
    static HEADER_RE: OnceLock<Regex> = OnceLock::new();
    static EQ_QUOTED_RE: OnceLock<Regex> = OnceLock::new();
    static QUOTED_RE: OnceLock<Regex> = OnceLock::new();
    static PAREN_RE: OnceLock<Regex> = OnceLock::new();
    static ID_RE: OnceLock<Regex> = OnceLock::new();

    let header_re = HEADER_RE.get_or_init(|| {
        Regex::new(r"^\s*(?:-\s+)?\[(\d+)\]\s+(\w+)(.*)$").expect("static header regex")
    });
    let eq_quoted_re = EQ_QUOTED_RE
        .get_or_init(|| Regex::new(r#"^\s*=\s*"([^"]*)""#).expect("static eq_quoted regex"));
    let quoted_re =
        QUOTED_RE.get_or_init(|| Regex::new(r#"^\s+"([^"]*)""#).expect("static quoted regex"));
    let paren_re =
        PAREN_RE.get_or_init(|| Regex::new(r"^\s+\(([^)]*)\)").expect("static paren regex"));
    let id_re = ID_RE.get_or_init(|| {
        Regex::new(r"^\s+(?:\(\d+\)\s+)?id=([^\s\[\]]+)").expect("static id regex")
    });

    let mut elements = Vec::new();
    for line in markdown.lines() {
        let Some(caps) = header_re.captures(line) else {
            continue;
        };
        let Some(index) = caps.get(1).and_then(|m| m.as_str().parse::<u64>().ok()) else {
            continue;
        };
        let role = caps.get(2).map_or("", |m| m.as_str());
        let rest = caps.get(3).map_or("", |m| m.as_str());

        let (primary_label, after_label) = if let Some(m) = eq_quoted_re.captures(rest) {
            (
                m.get(1).map(|g| g.as_str()),
                &rest[m.get(0).map_or(0, |g| g.end())..],
            )
        } else if let Some(m) = quoted_re.captures(rest) {
            (
                m.get(1).map(|g| g.as_str()),
                &rest[m.get(0).map_or(0, |g| g.end())..],
            )
        } else if let Some(m) = paren_re.captures(rest) {
            let inner = m.get(1).map_or("", |g| g.as_str());
            // Exclude pure-digit `(order)` markers so a trailing `id=Label` wins.
            if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit()) {
                (None, rest)
            } else {
                (Some(inner), &rest[m.get(0).map_or(0, |g| g.end())..])
            }
        } else {
            (None, rest)
        };

        let id_label = id_re
            .captures(after_label)
            .and_then(|m| m.get(1))
            .map(|g| g.as_str());
        let label = primary_label
            .filter(|s| !s.is_empty())
            .or(id_label)
            .unwrap_or("");

        elements.push(json!({
            "index": index,
            "role": role,
            "label": label,
            "bounds": [0, 0, 0, 0],
            "app": app_name,
        }));
    }
    elements
}

fn int_or_none(value: Option<&Value>) -> Option<i128> {
    match value {
        Some(Value::Number(num)) => num
            .as_i64()
            .map(i128::from)
            .or_else(|| num.as_u64().map(i128::from)),
        Some(Value::String(text)) => text.trim().parse::<i128>().ok(),
        _ => None,
    }
}

fn positive_u64(value: Option<&Value>) -> Option<u64> {
    let parsed = int_or_none(value)?;
    if parsed > 0 {
        u64::try_from(parsed).ok()
    } else {
        None
    }
}

fn is_placeholder_id(value: Option<&Value>) -> bool {
    int_or_none(value).is_some_and(|parsed| parsed <= 0)
}

fn present_non_placeholder(value: Option<&Value>) -> Option<&Value> {
    match value {
        None | Some(Value::Null) => None,
        Some(other) if is_placeholder_id(Some(other)) => None,
        Some(other) => Some(other),
    }
}

fn is_cua_driver_self_window(window: &WindowInfo) -> bool {
    let normalized: String = window
        .app_name
        .trim()
        .to_lowercase()
        .chars()
        .filter(|ch| !ch.is_whitespace() && *ch != '_' && *ch != '-')
        .collect();
    normalized == "cuadriver"
}

fn is_real_app_window(window: &WindowInfo) -> bool {
    let title_lower = window.title.to_lowercase();
    !NON_APP_WINDOW_TITLE_PREFIXES.iter().any(|prefix| {
        window.title.starts_with(prefix) || title_lower.starts_with(&prefix.to_lowercase())
    })
}

fn is_desktop_window(window: &WindowInfo, names: &[&str]) -> bool {
    let haystack = format!("{} {}", window.app_name, window.title).to_lowercase();
    names.iter().any(|name| haystack.contains(name))
}

fn z_index_uninformative(windows: &[&WindowInfo]) -> bool {
    let Some(first) = windows.first() else {
        return true;
    };
    windows
        .iter()
        .all(|window| window.z_index.to_bits() == first.z_index.to_bits())
}

fn parse_xprop_net_active_window(stdout: &str) -> Option<u64> {
    static RE_ID: OnceLock<Regex> = OnceLock::new();
    static RE_HEX: OnceLock<Regex> = OnceLock::new();
    let re_id = RE_ID.get_or_init(|| {
        Regex::new(r"window id # (0x[0-9a-fA-F]+)").expect("static xprop id regex")
    });
    let re_hex = RE_HEX.get_or_init(|| Regex::new(r"(0x[0-9a-fA-F]+)").expect("static hex regex"));
    let matched = re_id
        .captures(stdout)
        .or_else(|| re_hex.captures(stdout))
        .and_then(|caps| caps.get(1))?;
    let hex = matched
        .as_str()
        .strip_prefix("0x")
        .or_else(|| matched.as_str().strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

async fn linux_x11_active_window_id() -> Option<u64> {
    if !cfg!(target_os = "linux")
        || !std::env::var_os("DISPLAY").is_some_and(|value| !value.is_empty())
    {
        return None;
    }
    let output = tokio::time::timeout(
        Duration::from_secs(2),
        tokio::process::Command::new("xprop")
            .args(["-root", "_NET_ACTIVE_WINDOW"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_xprop_net_active_window(&stdout)
}

fn empty_discovery_reason() -> String {
    if cfg!(target_os = "linux") && std::env::var_os("DISPLAY").is_none_or(|value| value.is_empty())
    {
        return "no DISPLAY is set — X11/XWayland is not reachable from this process".to_string();
    }
    "cua-driver list_windows returned no windows".to_string()
}

fn capture_error(message: &str, code: &str) -> Value {
    json!({
        "ok": false,
        "code": code,
        "error": message,
    })
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::computer_use::CuaConfig;

    const FAKE_CAPTURE_DRIVER_SRC: &str = r#"#!/usr/bin/env python3
import json
import os
import sys

SELF_PATH = __SELF_PATH__
CONFIG_PATH = __CONFIG_PATH__
LOG_PATH = __LOG_PATH__
STATE_PATH = __STATE_PATH__

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return default

def save_json(path, value):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(value, fh)

def log_call(name, arguments):
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"name": name, "arguments": arguments}) + "\n")

args = sys.argv[1:]
if args == ["--help"]:
    sys.stdout.write("fake capture driver\n")
    sys.exit(0)
if args == ["manifest"]:
    manifest = {
        "binary_version": "0.20.0",
        "mcp_invocation": {"command": SELF_PATH, "args": ["mcp"]},
        "subcommands": [
            {"name": "mcp", "args": [{"name": "--socket"}, {"name": "--grant"}]},
            {"name": "serve", "args": [
                {"name": "--socket"},
                {"name": "--permission-mode"},
                {"name": "--capability-manifest"},
                {"name": "--approve-capability-manifest"},
                {"name": "--embedded"},
            ]},
            {"name": "stop", "args": [{"name": "--socket"}]},
        ],
    }
    sys.stdout.write(json.dumps(manifest) + "\n")
    sys.exit(0)
if args and args[0] == "mcp":
    cfg = load_json(CONFIG_PATH, {})
    while True:
        raw = sys.stdin.readline()
        if not raw:
            break
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        method = msg.get("method")
        mid = msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake-capture", "version": "0.20.0"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": cfg.get("tools", [])}})
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name") or ""
            targs = params.get("arguments") or {}
            log_call(name, targs)
            if name in ("start_session", "end_session"):
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "structuredContent": {"ok": True},
                    "isError": False}})
                continue
            state = load_json(STATE_PATH, {})
            seq = cfg.get("responses", {}).get(name, [])
            idx = state.get(name, 0)
            if seq:
                resp = seq[min(idx, len(seq) - 1)]
                state[name] = idx + 1
                save_json(STATE_PATH, state)
                send({"jsonrpc": "2.0", "id": mid, "result": resp})
            else:
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": f"unconfigured tool {name}"}],
                    "isError": True}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}})
    sys.exit(0)
sys.stderr.write("unexpected args\n")
sys.exit(1)
"#;

    struct FakeCaptureDriver {
        _dir: tempfile::TempDir,
        bin_path: std::path::PathBuf,
        log_path: std::path::PathBuf,
    }

    impl FakeCaptureDriver {
        fn new(tools: Value, responses: Value) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let bin_path = dir.path().join("fake_capture_driver.py");
            let cfg_path = dir.path().join("config.json");
            let log_path = dir.path().join("calls.jsonl");
            let state_path = dir.path().join("state.json");
            let cfg = json!({ "tools": tools, "responses": responses });
            std::fs::write(
                &cfg_path,
                serde_json::to_string(&cfg).expect("serialize cfg"),
            )
            .expect("write cfg");
            let script = FAKE_CAPTURE_DRIVER_SRC
                .replace(
                    "__SELF_PATH__",
                    &serde_json::to_string(&bin_path.to_string_lossy().into_owned())
                        .expect("json path"),
                )
                .replace(
                    "__CONFIG_PATH__",
                    &serde_json::to_string(&cfg_path.to_string_lossy().into_owned())
                        .expect("json cfg path"),
                )
                .replace(
                    "__LOG_PATH__",
                    &serde_json::to_string(&log_path.to_string_lossy().into_owned())
                        .expect("json log path"),
                )
                .replace(
                    "__STATE_PATH__",
                    &serde_json::to_string(&state_path.to_string_lossy().into_owned())
                        .expect("json state path"),
                );
            std::fs::write(&bin_path, script).expect("write script");
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mut perms = std::fs::metadata(&bin_path).expect("stat").permissions();
                perms.set_mode(0o755);
                std::fs::set_permissions(&bin_path, perms).expect("chmod");
            }
            Self {
                _dir: dir,
                bin_path,
                log_path,
            }
        }

        fn calls(&self) -> Vec<(String, Value)> {
            std::fs::read_to_string(&self.log_path)
                .unwrap_or_default()
                .lines()
                .map(|line| {
                    let entry: Value = serde_json::from_str::<Value>(line).expect("valid log line");
                    (
                        entry["name"].as_str().unwrap_or("").to_string(),
                        entry["arguments"].clone(),
                    )
                })
                .collect()
        }
    }

    fn test_png_b64(width: u32, height: u32) -> String {
        let img = image::RgbaImage::from_pixel(width, height, image::Rgba([12, 34, 56, 255]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .expect("encode png");
        BASE64.encode(buf)
    }

    fn test_config() -> CuaConfig {
        CuaConfig {
            no_overlay: Some(false),
            max_image_dimension: None,
            ..CuaConfig::default()
        }
    }

    fn standard_tools() -> Value {
        json!([
            {
                "name": "list_windows",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "on_screen_only": { "type": "boolean" },
                        "session": { "type": "string" }
                    }
                }
            },
            {
                "name": "list_apps",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session": { "type": "string" }
                    }
                }
            },
            {
                "name": "get_window_state",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": { "type": "integer" },
                        "window_id": { "type": "integer" },
                        "max_elements": { "type": "integer" },
                        "tree_format": { "type": "string", "enum": ["markdown", "elements"] },
                        "session": { "type": "string" }
                    }
                }
            },
            {
                "name": "screenshot",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "window_id": { "type": "integer" },
                        "format": { "type": "string" },
                        "quality": { "type": "integer" },
                        "session": { "type": "string" }
                    }
                }
            },
            {
                "name": "get_config",
                "inputSchema": {
                    "type": "object",
                    "properties": { "session": { "type": "string" } }
                }
            },
            {
                "name": "set_config",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string" },
                        "value": { "type": "string" },
                        "session": { "type": "string" }
                    }
                }
            },
            {
                "name": "get_desktop_state",
                "inputSchema": {
                    "type": "object",
                    "properties": { "session": { "type": "string" } }
                }
            }
        ])
    }

    #[tokio::test]
    async fn capture_uses_exact_non_placeholder_target() {
        let png = test_png_b64(24, 16);
        let responses = json!({
            "list_windows": [{
                "content": [],
                "structuredContent": {
                    "windows": [
                        { "app_name": "Zero", "pid": 0, "window_id": 99, "title": "Placeholder", "z_index": 500, "is_on_screen": true },
                        { "app_name": "Neg", "pid": -2, "window_id": 88, "title": "Negative", "z_index": 400, "is_on_screen": true },
                        { "app_name": "cua-driver", "pid": 10, "window_id": 11, "title": "Overlay", "z_index": 300, "is_on_screen": true },
                        { "app_name": "Notes", "pid": 19, "window_id": 42, "title": "Scratch", "z_index": 10, "is_on_screen": true }
                    ]
                },
                "isError": false
            }],
            "get_window_state": [{
                "content": [
                    { "type": "image", "data": png, "mimeType": "image/jpeg" }
                ],
                "structuredContent": {
                    "window_title": "Scratch",
                    "elements": [
                        {
                            "element_index": 1,
                            "role": "AXButton",
                            "label": "Save",
                            "frame": { "x": 10, "y": 20, "w": 80, "h": 30 },
                            "element_token": "s1a2b:1"
                        }
                    ]
                },
                "isError": false
            }]
        });
        let driver = FakeCaptureDriver::new(standard_tools(), responses);
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");

        // Zero IDs are placeholders and must not bypass window discovery.
        let call = ComputerUseCall::parse(json!({
            "action": "capture",
            "mode": "som",
            "pid": 0,
            "window_id": 0
        }))
        .expect("parse capture call");
        let (cap, target) = capture(&transport, &call).await.expect("capture succeeds");
        let target = target.expect("window capture arms target");
        assert_eq!(target.pid, 19);
        assert_eq!(target.window_id, Some(42));
        assert_eq!(target.app, "Notes");
        assert_eq!(target.generation, transport.generation());
        assert_eq!(target.tokens.get(&1).map(String::as_str), Some("s1a2b:1"));

        assert_eq!(cap.mode, "som");
        assert_eq!(cap.app, "Notes");
        assert_eq!(cap.title, "Scratch");
        assert_eq!(cap.width, 24);
        assert_eq!(cap.height, 16);
        assert_eq!(cap.mime.as_deref(), Some("image/png"));
        assert_eq!(cap.ax_max_elements, DEFAULT_AX_MAX_ELEMENTS);
        assert_eq!(cap.elements.len(), 1);
        assert_eq!(cap.elements[0]["bounds"], json!([10, 20, 80, 30]));
        assert!(cap.elements[0].get("element_token").is_none());

        let all_calls = driver.calls();
        let gws_args = all_calls
            .iter()
            .find(|(name, _)| name == "get_window_state")
            .map(|(_, args)| args)
            .expect("get_window_state called");
        assert_eq!(gws_args["pid"], json!(19));
        assert_eq!(gws_args["window_id"], json!(42));
        assert_eq!(gws_args["max_elements"], json!(DEFAULT_AX_MAX_ELEMENTS));
        assert_eq!(gws_args["tree_format"], json!("elements"));

        // Explicit positive pid/window_id targets directly without enumerating.
        let list_count_before = all_calls
            .iter()
            .filter(|(name, _)| name == "list_windows")
            .count();
        let exact_call = ComputerUseCall::parse(json!({
            "action": "capture",
            "mode": "som",
            "pid": 19,
            "window_id": 42
        }))
        .expect("parse exact capture");
        let (_, exact_target) = capture(&transport, &exact_call)
            .await
            .expect("exact capture succeeds");
        assert_eq!(exact_target.expect("target").window_id, Some(42));
        let list_count_after = driver
            .calls()
            .iter()
            .filter(|(name, _)| name == "list_windows")
            .count();
        assert_eq!(list_count_after, list_count_before);

        transport.close().await.expect("close");
    }

    #[tokio::test]
    async fn vision_has_no_elements() {
        let png = test_png_b64(32, 20);
        let responses = json!({
            "screenshot": [
                {
                    "content": [{ "type": "image", "data": png, "mimeType": "image/png" }],
                    "structuredContent": {
                        "elements": [
                            { "element_index": 1, "role": "AXButton", "label": "Noise", "element_token": "tok:1" }
                        ]
                    },
                    "isError": false
                },
                {
                    "content": [],
                    "structuredContent": {},
                    "isError": false
                }
            ],
            "get_window_state": [{
                "content": [
                    { "type": "text", "text": "1 elements\n[1] AXButton \"Ignored\"" },
                    { "type": "image", "data": png, "mimeType": "image/png" }
                ],
                "structuredContent": {
                    "window_title": "Fallback Title",
                    "elements": [
                        { "element_index": 1, "role": "AXButton", "label": "Ignored", "element_token": "tok:2" }
                    ]
                },
                "isError": false
            }]
        });
        let driver = FakeCaptureDriver::new(standard_tools(), responses);
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");

        let call = ComputerUseCall::parse(json!({
            "action": "capture",
            "mode": "vision",
            "pid": 19,
            "window_id": 42
        }))
        .expect("parse vision call");
        let (cap, target) = capture(&transport, &call).await.expect("vision capture");
        assert!(cap.elements.is_empty());
        assert_eq!(cap.ax_max_elements, 0);
        assert_eq!(cap.width, 32);
        assert_eq!(cap.height, 20);
        assert!(cap.image.is_some());
        assert!(target.expect("target").tokens.is_empty());

        let shot_args = driver
            .calls()
            .into_iter()
            .find(|(name, _)| name == "screenshot")
            .map(|(_, args)| args)
            .expect("screenshot called");
        assert_eq!(shot_args["window_id"], json!(42));
        assert_eq!(shot_args["format"], json!("jpeg"));
        assert_eq!(shot_args["quality"], json!(85));

        // Second vision call: screenshot returns no pixels, falls back to get_window_state.
        let (fallback, fallback_target) =
            capture(&transport, &call).await.expect("vision fallback");
        assert!(fallback.elements.is_empty());
        assert_eq!(fallback.title, "Fallback Title");
        assert!(fallback.image.is_some());
        assert!(fallback_target.expect("target").tokens.is_empty());
        let gws_args = driver
            .calls()
            .into_iter()
            .find(|(name, _)| name == "get_window_state")
            .map(|(_, args)| args)
            .expect("fallback get_window_state called");
        assert!(gws_args.get("tree_format").is_none());

        transport.close().await.expect("close");
    }

    #[tokio::test]
    async fn capture_rotates_element_tokens() {
        let png = test_png_b64(16, 16);
        let responses = json!({
            "get_window_state": [
                {
                    "content": [{ "type": "image", "data": png, "mimeType": "image/png" }],
                    "structuredContent": {
                        "window_title": "App",
                        "elements": [
                            {
                                "element_index": 1,
                                "role": "AXButton",
                                "label": "Run",
                                "frame": { "x": 1, "y": 2, "w": 30, "h": 12 },
                                "element_token": "sdeadbeef:1"
                            }
                        ]
                    },
                    "isError": false
                },
                {
                    "content": [
                        { "type": "text", "text": "1 elements\n[1] AXButton (2) id=Run" },
                        { "type": "image", "data": png, "mimeType": "image/png" }
                    ],
                    "structuredContent": { "window_title": "App" },
                    "isError": false
                }
            ]
        });
        let driver = FakeCaptureDriver::new(standard_tools(), responses);
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");

        let call = ComputerUseCall::parse(json!({
            "action": "capture",
            "mode": "som",
            "pid": 19,
            "window_id": 42
        }))
        .expect("parse call");

        let (first_cap, first_target) = capture(&transport, &call).await.expect("first capture");
        let first_target = first_target.expect("first target");
        assert_eq!(
            first_target.tokens.get(&1).map(String::as_str),
            Some("sdeadbeef:1")
        );
        assert!(first_cap.elements[0].get("element_token").is_none());

        let (second_cap, second_target) = capture(&transport, &call).await.expect("second capture");
        let second_target = second_target.expect("second target");
        assert!(second_target.tokens.is_empty());
        assert_eq!(second_cap.elements[0]["label"], json!("Run"));
        assert_eq!(second_cap.elements[0]["bounds"], json!([0, 0, 0, 0]));
        assert!(second_cap.elements[0].get("element_token").is_none());

        transport.close().await.expect("close");
    }

    #[tokio::test]
    async fn full_screen_never_arms_input() {
        let png = test_png_b64(40, 24);
        let responses = json!({
            "get_config": [{
                "content": [],
                "structuredContent": { "capture_scope": "window" },
                "isError": false
            }],
            "set_config": [{
                "content": [],
                "structuredContent": { "ok": true },
                "isError": false
            }],
            "get_desktop_state": [{
                "content": [{ "type": "image", "data": png, "mimeType": "image/png" }],
                "structuredContent": {},
                "isError": false
            }]
        });
        let driver = FakeCaptureDriver::new(standard_tools(), responses);
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");

        let call = ComputerUseCall::parse(json!({
            "action": "capture",
            "mode": "som",
            "app": "screen"
        }))
        .expect("parse full-screen call");
        let (cap, target) = capture(&transport, &call)
            .await
            .expect("full-screen capture succeeds");
        assert!(target.is_none());
        assert_eq!(cap.mode, "vision");
        assert_eq!(cap.app, "screen");
        assert_eq!(cap.width, 40);
        assert_eq!(cap.height, 24);
        assert!(cap.image.is_some());
        assert!(cap.elements.is_empty());
        assert!(cap.note.is_some());

        let calls = driver.calls();
        assert!(!calls.iter().any(|(name, _)| name == "list_windows"));
        let names: Vec<&str> = calls.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "start_session",
                "get_config",
                "set_config",
                "get_desktop_state",
                "set_config",
            ]
        );
        assert_eq!(calls[2].1["value"], json!("desktop"));
        assert_eq!(calls[4].1["value"], json!("window"));

        transport.close().await.expect("close");
    }
}
