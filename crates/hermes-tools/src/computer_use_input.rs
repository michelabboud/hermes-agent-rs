//! Desktop input mapping and verdict classification for `computer_use` (plan 10 D03b).
//!
//! Ports Python `tools/computer_use/cua_backend_input.py` (`_InputMixin`),
//! `tools/computer_use/cua_backend.py` (`CuaDriverBackend::_action`,
//! `bring_to_front`), `tools/computer_use/cua_backend_capture.py` (`focus_app`),
//! `tools/computer_use/cua_backend_parse.py` (`_action_result_from`,
//! `_parse_key_combo`), and `tools/computer_use/tool.py` (`_dispatch`,
//! `_classify_action_result`, `_action_payload`) onto the private
//! [`CuaTransport`] from D02 and [`CuaTarget`] from D03a.
//!
//! Design invariants:
//! - Every input action except `focus_app` requires a sticky [`CuaTarget`]
//!   whose `generation` matches `driver.generation()`. Stale targets refuse
//!   before any driver call.
//! - Input tools are never called without the targeting fields (`pid`, and
//!   `window_id` when window-scoped) advertised in `driver.schema(tool)`.
//! - `element_token` is attached only when both advertised in the live tool
//!   schema and bound to that index in `target.tokens`. Strict token-only
//!   schemas refuse unbound indices with `stale_element`.
//! - Foreground delivery is never an implicit retry after a background failure,
//!   and persistent raising (`bring_to_front: true` with
//!   `delivery_mode: "foreground"`) executes at most one standalone
//!   `bring_to_front` call before the input; if it fails, the input is skipped.
//! - Timeout, transport-loss, ambiguous, and unverifiable outcomes always yield
//!   `verdict.decision = "verify_fresh_state"` and never repeat an input.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::computer_use::{ComputerUseCall, CuaTransport};
use crate::computer_use_capture::{CuaTarget, resolve_focus_target};

const NO_TARGET_MSG: &str = "No active window — call capture() first.";
const BTF_UNSUPPORTED_MSG: &str =
    "The connected cua-driver does not advertise the standalone bring_to_front tool.";
const FOREGROUND_UNSUPPORTED_MSG: &str = "The connected cua-driver action schema does not accept delivery_mode, so foreground delivery is unavailable. Use another verified rung without assuming the reported package version describes the live schema.";
const BTF_REQUIRES_FG_MSG: &str = "bring_to_front requires delivery_mode='foreground'.";
const BTF_TARGET_REQUIRED_MSG: &str =
    "Capture an exact target before requesting persistent foreground focus.";

const UNVERIFIABLE_HINT: &str = "Input was delivered but not confirmed. Re-capture and check the result BEFORE any retry — do not repeat the input on an escalation recommendation alone.";
const UNKNOWN_OUTCOME_HINT: &str = "Action outcome is unknown (timeout or transport loss) and may already have taken effect. Re-capture fresh state BEFORE any retry — never repeat the input automatically.";
const TYPE_ZERO_DELIVERY_HINT: &str = "0 characters landed: this input drops synthetic keystrokes, so no delivery rung will fix it. Climb to the set_value action on the field's element index instead — it is an action, not a delivery mode, and sets the value through the accessibility API, bypassing event filtering. Re-capture first if the index is stale.";
const ESCALATE_HINT: &str = "The input likely did not land. Climb one rung following `recommended`: 'px' → re-issue by coordinate; 'foreground' (or a failed pixel click) → re-issue with delivery_mode='foreground' (separate approval). Do not predict the rung from the app being Electron/Chromium — react to this signal.";
const UNPROVEN_SUCCESS_HINT: &str =
    "Transport succeeded but the effect is unproven. Re-capture and confirm before continuing.";

const MODIFIER_NAMES: &[&str] = &[
    "cmd", "command", "shift", "option", "alt", "ctrl", "control", "fn",
];

/// Execute one already-approved `computer_use` input or `focus_app` call
/// against the sticky `target` on `driver`.
///
/// Returns `Ok(payload)` when the driver returned a tool result (including
/// `isError: true` and `*_outcome_unknown` envelopes shaped through
/// [`action_payload`]) and `Err(refusal)` for local/schema refusals or RPC
/// transport errors. Never retries an input action.
pub async fn input(
    driver: &CuaTransport,
    call: &ComputerUseCall,
    target: &mut Option<CuaTarget>,
) -> Result<Value, Value> {
    let action = call.action.trim().to_lowercase();
    if action == "focus_app" {
        return focus_app(driver, call, target).await;
    }

    if !matches!(
        action.as_str(),
        "click"
            | "double_click"
            | "right_click"
            | "middle_click"
            | "drag"
            | "scroll"
            | "type"
            | "key"
            | "set_value"
    ) {
        return Err(refuse(
            &action,
            &format!("action {} is not an input action", py_string_repr(&action)),
            Some("unsupported_action"),
            None,
        ));
    }

    let Some(active) = target.as_ref().filter(|t| t.pid > 0) else {
        return Err(refuse(&action, NO_TARGET_MSG, None, None));
    };

    if active.generation != driver.generation() {
        return Err(refuse(
            &action,
            "Active target is stale because the cua-driver transport generation changed — call capture() first.",
            Some("stale_target"),
            None,
        ));
    }

    if let Some(wanted) = call
        .args
        .get("app")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|w| !w.is_empty())
        && let Some(mismatch) = input_target_mismatch(&active.app, wanted)
    {
        return Err(json!({
            "ok": false,
            "action": action,
            "code": "input_target_mismatch",
            "error": format!(
                "{action} would go to the current target {}, not {} — input actions always hit the sticky target from the last capture/focus_app. Call capture(app={}) or focus_app first, then retry.",
                py_string_repr(mismatch),
                py_string_repr(wanted),
                py_string_repr(wanted),
            ),
        }));
    }

    let active_snapshot = active.clone();
    let delivery = DeliveryOpts {
        mode: call.args.get("delivery_mode"),
        bring_to_front: truthy(call.args.get("bring_to_front")),
    };
    if delivery.bring_to_front
        && active_snapshot.window_id.is_none()
        && delivery
            .mode
            .and_then(Value::as_str)
            .is_some_and(|m| m.trim().eq_ignore_ascii_case("foreground"))
    {
        return Err(refuse(
            &action,
            BTF_TARGET_REQUIRED_MSG,
            Some("bring_to_front_target_required"),
            Some("foreground"),
        ));
    }

    match action.as_str() {
        "click" => dispatch_click(driver, &call.args, &active_snapshot, None, 1, delivery).await,
        "double_click" => {
            dispatch_click(driver, &call.args, &active_snapshot, None, 2, delivery).await
        }
        "right_click" => {
            dispatch_click(
                driver,
                &call.args,
                &active_snapshot,
                Some("right"),
                1,
                delivery,
            )
            .await
        }
        "middle_click" => {
            dispatch_click(
                driver,
                &call.args,
                &active_snapshot,
                Some("middle"),
                1,
                delivery,
            )
            .await
        }
        "drag" => dispatch_drag(driver, &call.args, &active_snapshot, delivery).await,
        "scroll" => dispatch_scroll(driver, &call.args, &active_snapshot, delivery).await,
        "type" => dispatch_type(driver, &call.args, &active_snapshot, delivery).await,
        "key" => dispatch_key(driver, &call.args, &active_snapshot, delivery).await,
        "set_value" => dispatch_set_value(driver, &call.args, &active_snapshot).await,
        _ => Err(refuse(
            &action,
            "unsupported input action",
            Some("unsupported_action"),
            None,
        )),
    }
}

/// Shape a raw MCP `tools/call` reply into Python's `_action_payload` JSON
/// with `_classify_action_result` verdict precedence.
pub fn action_payload(action: &str, raw: Value) -> Value {
    action_payload_with_delivery(action, raw, None)
}

#[derive(Clone, Copy)]
struct DeliveryOpts<'a> {
    mode: Option<&'a Value>,
    bring_to_front: bool,
}

fn raw_field<'a>(
    structured: Option<&'a Map<String, Value>>,
    meta: &'a Map<String, Value>,
    key: &str,
) -> Option<&'a Value> {
    structured
        .and_then(|sc| sc.get(key))
        .or_else(|| meta.get(key))
}

fn action_payload_with_delivery(
    action: &str,
    raw: Value,
    requested_delivery: Option<&str>,
) -> Value {
    let ok = !is_tool_error(&raw);
    let data = extract_text_data(&raw);
    let structured = structured_content(&raw);

    let data_message = match &data {
        Some(Value::Object(map)) => map.get("message").map_or_else(String::new, py_optional_str),
        Some(Value::String(text)) => text.clone(),
        _ => String::new(),
    };
    let message = if !data_message.is_empty() {
        data_message
    } else {
        structured
            .and_then(|sc| sc.get("message"))
            .map_or_else(String::new, py_optional_str)
    };

    let mut meta = Map::new();
    if let Some(Value::Object(map)) = data {
        for (k, v) in map {
            meta.insert(k, v);
        }
    }
    if let Some(sc) = structured {
        for (k, v) in sc {
            meta.insert(k.clone(), v.clone());
        }
    }

    let verified = raw_field(structured, &meta, "verified").and_then(Value::as_bool);
    let effect = raw_field(structured, &meta, "effect").and_then(Value::as_str);
    let escalation = raw_field(structured, &meta, "escalation").and_then(Value::as_object);
    let path = raw_field(structured, &meta, "path").and_then(Value::as_str);
    let degraded = raw_field(structured, &meta, "degraded").and_then(Value::as_bool);
    let code = raw_field(structured, &meta, "code")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            raw_field(structured, &meta, "reason_code")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        });

    let verdict = classify_action_result(ok, action, verified, effect, escalation, code, &meta);

    let mut out = Map::new();
    out.insert("ok".to_string(), Value::Bool(ok));
    out.insert("action".to_string(), Value::String(action.to_string()));
    if !message.is_empty() {
        out.insert("message".to_string(), Value::String(message));
    }
    if let Some(v) = verified {
        out.insert("verified".to_string(), Value::Bool(v));
    }
    if let Some(v) = effect {
        out.insert("effect".to_string(), Value::String(v.to_string()));
    }
    if let Some(v) = escalation {
        out.insert("escalation".to_string(), Value::Object(v.clone()));
    }
    if let Some(v) = path {
        out.insert("path".to_string(), Value::String(v.to_string()));
    }
    if let Some(v) = degraded {
        out.insert("degraded".to_string(), Value::Bool(v));
    }
    if let Some(v) = requested_delivery {
        out.insert("delivery_mode".to_string(), Value::String(v.to_string()));
    }
    if let Some(v) = code {
        out.insert("code".to_string(), Value::String(v.to_string()));
    }
    if !meta.is_empty() {
        out.insert("meta".to_string(), Value::Object(meta));
    }
    out.insert("verdict".to_string(), verdict);
    Value::Object(out)
}

fn classify_action_result(
    ok: bool,
    action: &str,
    verified: Option<bool>,
    effect: Option<&str>,
    escalation: Option<&Map<String, Value>>,
    code: Option<&str>,
    meta: &Map<String, Value>,
) -> Value {
    if matches!(
        code,
        Some("timeout_outcome_unknown" | "transport_outcome_unknown")
    ) || meta.get("next_step").and_then(Value::as_str) == Some("fresh_state")
    {
        return json!({
            "decision": "verify_fresh_state",
            "hint": UNKNOWN_OUTCOME_HINT,
        });
    }
    if effect == Some("confirmed") || verified == Some(true) {
        return json!({ "decision": "done" });
    }
    if matches!(effect, Some("unverifiable" | "unknown" | "ambiguous")) {
        return json!({
            "decision": "verify_fresh_state",
            "hint": UNVERIFIABLE_HINT,
        });
    }
    if effect == Some("suspected_noop") || !ok || code.is_some() {
        let delivered = meta.get("delivered_chars").and_then(Value::as_i64);
        let requested = meta.get("requested_chars").and_then(Value::as_i64);
        if matches!(action, "type" | "type_text")
            && code == Some("type_text_incomplete")
            && let Some(d) = delivered
            && let Some(r) = requested
            && r > 0
            && d <= 0
        {
            return json!({
                "decision": "escalate",
                "recommended": "set_value",
                "hint": TYPE_ZERO_DELIVERY_HINT,
            });
        }
        let mut verdict = Map::new();
        verdict.insert("decision".to_string(), json!("escalate"));
        if let Some(esc) = escalation
            && let Some(rec) = esc.get("recommended")
            && !rec.is_null()
        {
            verdict.insert("recommended".to_string(), rec.clone());
        }
        verdict.insert("hint".to_string(), json!(ESCALATE_HINT));
        return Value::Object(verdict);
    }
    json!({
        "decision": "verify_fresh_state",
        "hint": UNPROVEN_SUCCESS_HINT,
    })
}

async fn focus_app(
    driver: &CuaTransport,
    call: &ComputerUseCall,
    target: &mut Option<CuaTarget>,
) -> Result<Value, Value> {
    let app = call
        .args
        .get("app")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if app.is_empty() {
        return Err(refuse("focus_app", "focus_app requires `app`", None, None));
    }

    let win = match resolve_focus_target(driver, app).await {
        Ok(win) => win,
        Err(err) => {
            *target = None;
            return Err(err);
        }
    };

    let selected_app = if win.app_name.is_empty() {
        app.to_string()
    } else {
        win.app_name.clone()
    };
    *target = Some(CuaTarget {
        pid: win.pid,
        window_id: Some(win.window_id),
        app: selected_app.clone(),
        generation: driver.generation(),
        tokens: BTreeMap::new(),
    });

    if !truthy(call.args.get("raise_window")) {
        return Ok(refusal_or_result_payload(
            true,
            "focus_app",
            &format!(
                "Targeted {selected_app} (pid {}, window {}) without raising window.",
                win.pid, win.window_id
            ),
            None,
            None,
        ));
    }

    if driver.schema("bring_to_front").is_none() {
        return Err(refuse(
            "focus_app",
            BTF_UNSUPPORTED_MSG,
            Some("bring_to_front_unsupported"),
            None,
        ));
    }
    let Some(window_id) = target
        .as_ref()
        .and_then(|t| t.window_id)
        .filter(|&id| id > 0)
    else {
        return Err(refuse(
            "focus_app",
            BTF_TARGET_REQUIRED_MSG,
            Some("bring_to_front_target_required"),
            Some("foreground"),
        ));
    };
    require_schema_fields(driver, "bring_to_front", &["pid", "window_id"], None)?;

    let mut focused = call_bring_to_front(driver, win.pid, window_id).await?;
    if focused.get("ok").and_then(Value::as_bool) == Some(true)
        && let Some(obj) = focused.as_object_mut()
    {
        obj.insert("action".to_string(), json!("focus_app"));
        let meta = obj
            .entry("meta".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(meta_map) = meta.as_object_mut() {
            meta_map.insert("target_selected".to_string(), Value::Bool(true));
        }
    }
    Ok(focused)
}

async fn dispatch_click(
    driver: &CuaTransport,
    call_args: &Map<String, Value>,
    target: &CuaTarget,
    fixed_button: Option<&str>,
    click_count: u8,
    delivery: DeliveryOpts<'_>,
) -> Result<Value, Value> {
    let mut args = base_target_args(target, false);
    let raw_button = fixed_button
        .or_else(|| call_args.get("button").and_then(Value::as_str))
        .filter(|b| !b.is_empty())
        .unwrap_or("left");
    let button_norm = raw_button.to_lowercase();
    if !matches!(button_norm.as_str(), "left" | "right" | "middle") {
        return Err(refuse(
            "click",
            &format!(
                "unknown button {} — expected left, right, middle.",
                py_string_repr(raw_button)
            ),
            None,
            None,
        ));
    }
    let tool = if click_count == 2 {
        "double_click"
    } else {
        "click"
    };
    args.insert("button".to_string(), Value::String(button_norm.clone()));

    let element = exact_int_arg(call_args.get("element"));
    let (x, y) = click_xy(call_args);

    let mut variant_fields = Map::new();
    let kind = if let Some(el) = element {
        variant_fields.insert("element_index".to_string(), json!(el));
        Some("element_index click")
    } else if let (Some(cx), Some(cy)) = (x, y) {
        variant_fields.insert("x".to_string(), json!(cx));
        variant_fields.insert("y".to_string(), json!(cy));
        Some("coordinate click")
    } else {
        None
    };

    apply_pointer_args(
        tool,
        target,
        &mut args,
        kind,
        variant_fields,
        Some("click requires element= or x/y."),
    )?;

    if let Some(modifiers) = call_args.get("modifiers").and_then(Value::as_array)
        && !modifiers.is_empty()
    {
        args.insert("modifier".to_string(), Value::Array(modifiers.clone()));
    }

    let mut required: Vec<&str> = vec!["pid", "window_id"];
    if args.contains_key("x") && args.contains_key("y") {
        required.push("x");
        required.push("y");
    }
    if button_norm != "left" {
        required.push("button");
    }

    run_input_action(driver, tool, args, target, &required, delivery).await
}

async fn dispatch_drag(
    driver: &CuaTransport,
    call_args: &Map<String, Value>,
    target: &CuaTarget,
    delivery: DeliveryOpts<'_>,
) -> Result<Value, Value> {
    let mut args = base_target_args(target, false);
    let from_el = exact_int_arg(call_args.get("from_element"));
    let to_el = exact_int_arg(call_args.get("to_element"));
    let from_xy = drag_xy(call_args.get("from_coordinate"));
    let to_xy = drag_xy(call_args.get("to_coordinate"));

    let mut variant_fields = Map::new();
    let (kind, required): (Option<&str>, &[&str]) = if let (Some(fe), Some(te)) = (from_el, to_el) {
        variant_fields.insert("from_element".to_string(), json!(fe));
        variant_fields.insert("to_element".to_string(), json!(te));
        (
            Some("element-based drag"),
            &["pid", "window_id", "from_element", "to_element"],
        )
    } else if let (Some((fx, fy)), Some((tx, ty))) = (from_xy, to_xy) {
        variant_fields.insert("from_x".to_string(), json!(fx));
        variant_fields.insert("from_y".to_string(), json!(fy));
        variant_fields.insert("to_x".to_string(), json!(tx));
        variant_fields.insert("to_y".to_string(), json!(ty));
        (
            Some("coordinate drag"),
            &["pid", "window_id", "from_x", "from_y", "to_x", "to_y"],
        )
    } else {
        (None, &["pid", "window_id"])
    };

    apply_pointer_args(
        "drag",
        target,
        &mut args,
        kind,
        variant_fields,
        Some("drag requires from_element/to_element or from_coordinate/to_coordinate."),
    )?;

    run_input_action(driver, "drag", args, target, required, delivery).await
}

async fn dispatch_scroll(
    driver: &CuaTransport,
    call_args: &Map<String, Value>,
    target: &CuaTarget,
    delivery: DeliveryOpts<'_>,
) -> Result<Value, Value> {
    let mut args = base_target_args(target, false);
    let direction = call_args
        .get("direction")
        .and_then(Value::as_str)
        .unwrap_or("down");
    let raw_amount = match call_args.get("amount") {
        None | Some(Value::Null) => Some(3),
        Some(Value::Number(num)) => num.as_i64(),
        Some(Value::String(text)) => text.trim().parse::<i64>().ok(),
        _ => None,
    };
    let Some(amount) = raw_amount else {
        return Err(refuse(
            "scroll",
            "scroll amount must be an integer.",
            None,
            None,
        ));
    };
    args.insert(
        "direction".to_string(),
        Value::String(direction.to_string()),
    );
    args.insert("amount".to_string(), json!(amount.clamp(1, 50)));

    let element = exact_int_arg(call_args.get("element"));
    let (x, y) = scroll_xy(call_args);

    let mut variant_fields = Map::new();
    let kind = if let Some(el) = element
        && target.window_id.is_some()
    {
        variant_fields.insert("element_index".to_string(), json!(el));
        Some("element scroll")
    } else if let (Some(cx), Some(cy)) = (x, y) {
        if target.window_id.is_none() {
            return Err(refuse(
                "scroll",
                "No active window_id for coordinate scroll.",
                None,
                None,
            ));
        }
        if supports_input_property(driver, "scroll", "x")
            && supports_input_property(driver, "scroll", "y")
        {
            variant_fields.insert("x".to_string(), json!(cx));
            variant_fields.insert("y".to_string(), json!(cy));
        }
        Some("coordinate scroll")
    } else {
        None
    };

    apply_pointer_args("scroll", target, &mut args, kind, variant_fields, None)?;

    let mut required = vec!["pid"];
    if args.contains_key("window_id") {
        required.push("window_id");
    }

    run_input_action(driver, "scroll", args, target, &required, delivery).await
}

async fn dispatch_type(
    driver: &CuaTransport,
    call_args: &Map<String, Value>,
    target: &CuaTarget,
    delivery: DeliveryOpts<'_>,
) -> Result<Value, Value> {
    if target.window_id.is_none() {
        return Err(refuse("type_text", NO_TARGET_MSG, None, None));
    }
    let mut args = base_target_args(target, true);
    let text = call_args
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default();
    args.insert("text".to_string(), Value::String(text.to_string()));
    run_input_action(
        driver,
        "type_text",
        args,
        target,
        &["pid", "window_id", "text"],
        delivery,
    )
    .await
}

async fn dispatch_key(
    driver: &CuaTransport,
    call_args: &Map<String, Value>,
    target: &CuaTarget,
    delivery: DeliveryOpts<'_>,
) -> Result<Value, Value> {
    if target.window_id.is_none() {
        return Err(refuse("key", NO_TARGET_MSG, None, None));
    }
    let keys = call_args
        .get("keys")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (Some(key_name), modifiers) = parse_key_combo(keys) else {
        return Err(refuse(
            "key",
            &format!("Could not parse key from {}.", py_string_repr(keys)),
            None,
            None,
        ));
    };
    let mut args = base_target_args(target, true);
    if modifiers.is_empty() {
        args.insert("key".to_string(), Value::String(key_name));
        run_input_action(
            driver,
            "press_key",
            args,
            target,
            &["pid", "window_id", "key"],
            delivery,
        )
        .await
    } else {
        let mut combo = modifiers;
        combo.push(key_name);
        args.insert("keys".to_string(), json!(combo));
        run_input_action(
            driver,
            "hotkey",
            args,
            target,
            &["pid", "window_id", "keys"],
            delivery,
        )
        .await
    }
}

async fn dispatch_set_value(
    driver: &CuaTransport,
    call_args: &Map<String, Value>,
    target: &CuaTarget,
) -> Result<Value, Value> {
    if target.window_id.is_none() {
        return Err(refuse("set_value", NO_TARGET_MSG, None, None));
    }
    let Some(value) = call_args.get("value").filter(|v| !v.is_null()) else {
        return Err(refuse(
            "set_value",
            "set_value requires `value`",
            None,
            None,
        ));
    };
    let Some(element) = exact_int_arg(call_args.get("element")) else {
        return Err(refuse(
            "set_value",
            "set_value requires element= (element index).",
            None,
            None,
        ));
    };
    let mut args = base_target_args(target, true);
    args.insert("element_index".to_string(), json!(element));
    args.insert("value".to_string(), Value::String(py_value_str(value)));
    require_schema_fields(driver, "set_value", &["pid", "window_id", "value"], None)?;
    attach_element_token(driver, "set_value", &mut args, target, None)?;
    call_driver_action(driver, "set_value", args, None).await
}

async fn run_input_action(
    driver: &CuaTransport,
    tool: &str,
    mut args: Map<String, Value>,
    target: &CuaTarget,
    required_fields: &[&str],
    delivery: DeliveryOpts<'_>,
) -> Result<Value, Value> {
    let requested_delivery = apply_delivery(driver, tool, &mut args, delivery.mode)?;

    if delivery.bring_to_front {
        if requested_delivery != Some("foreground") {
            return Err(refuse(
                tool,
                BTF_REQUIRES_FG_MSG,
                Some("bring_to_front_requires_foreground"),
                requested_delivery,
            ));
        }
        if driver.schema("bring_to_front").is_none() {
            return Err(refuse(
                tool,
                BTF_UNSUPPORTED_MSG,
                Some("bring_to_front_unsupported"),
                Some("foreground"),
            ));
        }
        if target.pid == 0 || target.window_id.is_none() {
            return Err(refuse(
                tool,
                BTF_TARGET_REQUIRED_MSG,
                Some("bring_to_front_target_required"),
                Some("foreground"),
            ));
        }
        require_schema_fields(
            driver,
            "bring_to_front",
            &["pid", "window_id"],
            Some("foreground"),
        )?;
    }

    require_schema_fields(driver, tool, required_fields, requested_delivery)?;
    attach_element_token(driver, tool, &mut args, target, requested_delivery)?;

    if delivery.bring_to_front
        && let Some(window_id) = target.window_id
    {
        let focused = call_bring_to_front(driver, target.pid, window_id).await?;
        if focused.get("ok").and_then(Value::as_bool) != Some(true) {
            return Ok(focused);
        }
    }

    let mut result = call_driver_action(driver, tool, args, requested_delivery).await?;
    if delivery.bring_to_front
        && let Some(obj) = result.as_object_mut()
    {
        let meta = obj
            .entry("meta".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(meta_map) = meta.as_object_mut() {
            meta_map.insert(
                "foreground_focus".to_string(),
                json!({ "invoked": true, "tool": "bring_to_front" }),
            );
        }
    }
    Ok(result)
}

fn apply_delivery<'a>(
    driver: &CuaTransport,
    tool: &str,
    args: &mut Map<String, Value>,
    delivery_mode: Option<&'a Value>,
) -> Result<Option<&'a str>, Value> {
    if !truthy(delivery_mode) {
        return Ok(None);
    }
    match delivery_mode.and_then(Value::as_str) {
        Some("background") => Ok(Some("background")),
        Some("foreground") => {
            if !supports_input_property(driver, tool, "delivery_mode") {
                return Err(refuse(
                    tool,
                    FOREGROUND_UNSUPPORTED_MSG,
                    Some("foreground_unsupported"),
                    Some("foreground"),
                ));
            }
            args.insert("delivery_mode".to_string(), json!("foreground"));
            Ok(Some("foreground"))
        }
        _ => {
            let shown = delivery_mode.map_or_else(|| "None".to_string(), py_value_repr);
            Err(refuse(
                tool,
                &format!("unknown delivery_mode {shown} — use background|foreground."),
                Some("bad_delivery_mode"),
                None,
            ))
        }
    }
}

fn require_schema_fields(
    driver: &CuaTransport,
    tool: &str,
    fields: &[&str],
    requested_delivery: Option<&str>,
) -> Result<(), Value> {
    if driver.schema(tool).is_none() {
        return Err(refuse(
            tool,
            &format!("The connected cua-driver does not advertise the '{tool}' tool."),
            Some("unsupported_tool"),
            requested_delivery,
        ));
    }
    let missing: Vec<&str> = fields
        .iter()
        .copied()
        .filter(|field| !supports_input_property(driver, tool, field))
        .collect();
    if !missing.is_empty() {
        return Err(refuse(
            tool,
            &format!(
                "The connected cua-driver '{tool}' schema is missing required field(s): {}.",
                missing.join(", ")
            ),
            Some("missing_targeting_field"),
            requested_delivery,
        ));
    }
    Ok(())
}

fn attach_element_token(
    driver: &CuaTransport,
    tool: &str,
    args: &mut Map<String, Value>,
    target: &CuaTarget,
    requested_delivery: Option<&str>,
) -> Result<(), Value> {
    let Some(idx_val) = args.get("element_index").cloned() else {
        return Ok(());
    };
    let supports_token = supports_input_property(driver, tool, "element_token");
    let supports_index = supports_input_property(driver, tool, "element_index");
    let token_only = supports_token && !supports_index;
    let bound_token = idx_val.as_u64().and_then(|idx| target.tokens.get(&idx));

    if supports_token && let Some(token) = bound_token {
        args.insert("element_token".to_string(), Value::String(token.clone()));
        if token_only {
            args.remove("element_index");
        }
        Ok(())
    } else if token_only {
        Err(refuse(
            tool,
            &format!("element {idx_val} has no token from the latest capture — call capture first"),
            Some("stale_element"),
            requested_delivery,
        ))
    } else if !supports_index {
        Err(refuse(
            tool,
            &format!(
                "The connected cua-driver '{tool}' schema does not accept element_index or element_token."
            ),
            Some("missing_targeting_field"),
            requested_delivery,
        ))
    } else {
        Ok(())
    }
}

async fn call_bring_to_front(
    driver: &CuaTransport,
    pid: u64,
    window_id: u64,
) -> Result<Value, Value> {
    let args = json!({
        "pid": pid,
        "window_id": window_id,
    });
    let raw = driver
        .call("bring_to_front", args)
        .await
        .map_err(|detail| {
            refuse(
                "bring_to_front",
                &format!("cua-driver error: {detail}"),
                Some("transport_outcome_unknown"),
                None,
            )
        })?;
    Ok(action_payload_with_delivery("bring_to_front", raw, None))
}

async fn call_driver_action(
    driver: &CuaTransport,
    tool: &str,
    args: Map<String, Value>,
    requested_delivery: Option<&str>,
) -> Result<Value, Value> {
    let raw = driver
        .call(tool, Value::Object(args))
        .await
        .map_err(|detail| {
            refuse(
                tool,
                &format!("cua-driver error: {detail}"),
                Some("transport_outcome_unknown"),
                requested_delivery,
            )
        })?;
    Ok(action_payload_with_delivery(tool, raw, requested_delivery))
}

fn base_target_args(target: &CuaTarget, need_window: bool) -> Map<String, Value> {
    let mut args = Map::new();
    args.insert("pid".to_string(), json!(target.pid));
    if need_window && let Some(window_id) = target.window_id {
        args.insert("window_id".to_string(), json!(window_id));
    }
    args
}

fn apply_pointer_args(
    tool: &str,
    target: &CuaTarget,
    args: &mut Map<String, Value>,
    kind: Option<&str>,
    variant_fields: Map<String, Value>,
    missing_msg: Option<&str>,
) -> Result<(), Value> {
    if let Some(what) = kind {
        let Some(window_id) = target.window_id else {
            return Err(refuse(
                tool,
                &format!("No active window_id for {what}."),
                None,
                None,
            ));
        };
        for (k, v) in variant_fields {
            args.insert(k, v);
        }
        args.insert("window_id".to_string(), json!(window_id));
        return Ok(());
    }
    match missing_msg {
        Some(msg) => Err(refuse(tool, msg, None, None)),
        None => Ok(()),
    }
}

fn supports_input_property(driver: &CuaTransport, tool: &str, property: &str) -> bool {
    driver.schema(tool).is_some_and(|schema| {
        schema
            .get("properties")
            .and_then(Value::as_object)
            .is_some_and(|props| props.contains_key(property))
    })
}

fn input_target_mismatch<'a>(last_app: &'a str, requested_app: &str) -> Option<&'a str> {
    let current = last_app.trim().to_lowercase();
    let wanted = requested_app.trim().to_lowercase();
    if current.is_empty()
        || wanted.is_empty()
        || current.contains(&wanted)
        || wanted.contains(&current)
    {
        None
    } else {
        Some(last_app)
    }
}

fn parse_key_combo(keys: &str) -> (Option<String>, Vec<String>) {
    let mut modifiers = Vec::new();
    let mut key = None;
    for raw_part in keys.split(['+', '-']) {
        let part = raw_part.trim().to_lowercase();
        if part.is_empty() {
            continue;
        }
        let normalized = match part.as_str() {
            "command" => "cmd",
            "alt" => "option",
            "control" => "ctrl",
            other => other,
        };
        if MODIFIER_NAMES.contains(&normalized) {
            modifiers.push(normalized.to_string());
        } else {
            key = Some(part);
        }
    }
    (key, modifiers)
}

fn click_xy(call_args: &Map<String, Value>) -> (Option<i64>, Option<i64>) {
    let Some(coord) = call_args.get("coordinate").and_then(Value::as_array) else {
        return (None, None);
    };
    let Some(x) = coord.first().and_then(|v| exact_int_arg(Some(v))) else {
        return (None, None);
    };
    let y = coord.get(1).and_then(|v| exact_int_arg(Some(v)));
    (Some(x), y)
}

fn scroll_xy(call_args: &Map<String, Value>) -> (Option<i64>, Option<i64>) {
    let Some(coord) = call_args.get("coordinate").and_then(Value::as_array) else {
        return (None, None);
    };
    let x = coord.first().and_then(|v| exact_int_arg(Some(v)));
    let y = coord.get(1).and_then(|v| exact_int_arg(Some(v)));
    (x, y)
}

fn drag_xy(value: Option<&Value>) -> Option<(i64, i64)> {
    let coord = value?.as_array()?;
    let x = trunc_int_arg(coord.first())?;
    let y = trunc_int_arg(coord.get(1))?;
    Some((x, y))
}

fn exact_int_arg(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(num)) => num.as_i64(),
        _ => None,
    }
}

fn trunc_int_arg(value: Option<&Value>) -> Option<i64> {
    match value {
        Some(Value::Number(num)) => num
            .as_i64()
            .or_else(|| num.as_f64().filter(|n| n.is_finite()).map(|n| n as i64)),
        _ => None,
    }
}

fn is_tool_error(raw: &Value) -> bool {
    raw.get("isError").and_then(Value::as_bool) == Some(true)
        || raw.get("is_error").and_then(Value::as_bool) == Some(true)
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

fn refuse(action: &str, message: &str, code: Option<&str>, delivery_mode: Option<&str>) -> Value {
    refusal_or_result_payload(false, action, message, code, delivery_mode)
}

fn refusal_or_result_payload(
    ok: bool,
    action: &str,
    message: &str,
    code: Option<&str>,
    delivery_mode: Option<&str>,
) -> Value {
    let empty_meta = Map::new();
    let verdict = classify_action_result(ok, action, None, None, None, code, &empty_meta);
    let mut out = Map::new();
    out.insert("ok".to_string(), Value::Bool(ok));
    out.insert("action".to_string(), Value::String(action.to_string()));
    if !message.is_empty() {
        out.insert("message".to_string(), Value::String(message.to_string()));
    }
    if let Some(dm) = delivery_mode {
        out.insert("delivery_mode".to_string(), Value::String(dm.to_string()));
    }
    if let Some(c) = code {
        out.insert("code".to_string(), Value::String(c.to_string()));
    }
    out.insert("verdict".to_string(), verdict);
    Value::Object(out)
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(num)) => num.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        _ => false,
    }
}

fn py_optional_str(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn py_value_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => py_string_repr(text),
        other => other.to_string(),
    }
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

    const FAKE_INPUT_DRIVER_SRC: &str = r#"#!/usr/bin/env python3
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
    sys.stdout.write("fake input driver\n")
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
                "serverInfo": {"name": "fake-input", "version": "0.20.0"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": cfg.get("tools", [])}})
        elif method == "tools/call":
            params = msg.get("params") or {}
            name = params.get("name") or ""
            targs = params.get("arguments") or {}
            if name in ("start_session", "end_session"):
                send({"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": "ok"}],
                    "structuredContent": {"ok": True},
                    "isError": False}})
                continue
            log_call(name, targs)
            if name in cfg.get("exit_on", []):
                os._exit(3)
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
                    "content": [{"type": "text", "text": "ok"}],
                    "structuredContent": {"ok": True, "effect": "confirmed"},
                    "isError": False}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}})
    sys.exit(0)
sys.stderr.write("unexpected args\n")
sys.exit(1)
"#;

    struct FakeInputDriver {
        _dir: tempfile::TempDir,
        bin_path: std::path::PathBuf,
        log_path: std::path::PathBuf,
    }

    impl FakeInputDriver {
        fn new(tools: Value, responses: Value, exit_on: Value) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let bin_path = dir.path().join("fake_input_driver.py");
            let cfg_path = dir.path().join("config.json");
            let log_path = dir.path().join("calls.jsonl");
            let state_path = dir.path().join("state.json");
            let cfg = json!({
                "tools": tools,
                "responses": responses,
                "exit_on": exit_on,
            });
            std::fs::write(
                &cfg_path,
                serde_json::to_string(&cfg).expect("serialize cfg"),
            )
            .expect("write cfg");
            let script = FAKE_INPUT_DRIVER_SRC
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
                    let entry = serde_json::from_str::<Value>(line).expect("valid log line");
                    (
                        entry["name"].as_str().unwrap_or("").to_string(),
                        entry["arguments"].clone(),
                    )
                })
                .collect()
        }
    }

    fn test_config() -> CuaConfig {
        CuaConfig {
            no_overlay: Some(false),
            max_image_dimension: None,
            ..CuaConfig::default()
        }
    }

    fn full_tools() -> Value {
        json!([
            {
                "name": "list_windows",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "on_screen_only": {"type": "boolean"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "bring_to_front",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"}
                    }
                }
            },
            {
                "name": "click",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_index": {"type": "integer"},
                        "element_token": {"type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "button": {"type": "string"},
                        "modifier": {"type": "array"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "double_click",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_index": {"type": "integer"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "button": {"type": "string"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "drag",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "from_element": {"type": "integer"},
                        "to_element": {"type": "integer"},
                        "from_x": {"type": "integer"},
                        "from_y": {"type": "integer"},
                        "to_x": {"type": "integer"},
                        "to_y": {"type": "integer"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "scroll",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_index": {"type": "integer"},
                        "direction": {"type": "string"},
                        "amount": {"type": "integer"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "type_text",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "text": {"type": "string"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "press_key",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "key": {"type": "string"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "hotkey",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "keys": {"type": "array"},
                        "delivery_mode": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            },
            {
                "name": "set_value",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_index": {"type": "integer"},
                        "element_token": {"type": "string"},
                        "value": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            }
        ])
    }

    fn armed_target(generation: u64) -> Option<CuaTarget> {
        let mut tokens = BTreeMap::new();
        tokens.insert(3, "sabc:3".to_string());
        Some(CuaTarget {
            pid: 42,
            window_id: Some(9001),
            app: "Google Chrome".to_string(),
            generation,
            tokens,
        })
    }

    #[tokio::test]
    async fn stale_target_refuses_before_driver() {
        let driver = FakeInputDriver::new(full_tools(), json!({}), json!([]));
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");
        let mut target = armed_target(transport.generation() + 1);
        let call = ComputerUseCall::parse(json!({
            "action": "click",
            "element": 3,
        }))
        .expect("parse click");

        let err = input(&transport, &call, &mut target)
            .await
            .expect_err("stale target must refuse");
        assert_eq!(err["ok"], json!(false), "{err}");
        assert_eq!(err["code"], json!("stale_target"), "{err}");
        assert!(
            driver.calls().is_empty(),
            "expected 0 driver calls: {:?}",
            driver.calls()
        );
        transport.close().await.expect("close");
    }

    #[tokio::test]
    async fn right_click_uses_click_button() {
        let driver = FakeInputDriver::new(full_tools(), json!({}), json!([]));
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");
        let mut target = armed_target(transport.generation());
        let call = ComputerUseCall::parse(json!({
            "action": "right_click",
            "element": 3,
            "modifiers": ["shift"],
        }))
        .expect("parse right_click");

        let res = input(&transport, &call, &mut target)
            .await
            .expect("right_click succeeds");
        assert_eq!(res["ok"], json!(true), "{res}");
        assert_eq!(res["action"], json!("click"), "{res}");
        assert_eq!(res["verdict"]["decision"], json!("done"), "{res}");

        let calls = driver.calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0].0, "click");
        assert_eq!(calls[0].1["pid"], json!(42));
        assert_eq!(calls[0].1["window_id"], json!(9001));
        assert_eq!(calls[0].1["element_index"], json!(3));
        assert_eq!(calls[0].1["element_token"], json!("sabc:3"));
        assert_eq!(calls[0].1["button"], json!("right"));
        assert_eq!(calls[0].1["modifier"], json!(["shift"]));
        transport.close().await.expect("close");
    }

    #[tokio::test]
    async fn foreground_is_never_an_implicit_retry() {
        // Part A: schema lacks delivery_mode -> foreground_unsupported, 0 driver calls.
        let tools_no_delivery = json!([
            {
                "name": "click",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_index": {"type": "integer"},
                        "button": {"type": "string"},
                        "session": {"type": "string"}
                    }
                }
            }
        ]);
        let driver_a = FakeInputDriver::new(tools_no_delivery, json!({}), json!([]));
        let transport_a =
            CuaTransport::open_with_cmd(&test_config(), driver_a.bin_path.as_os_str())
                .await
                .expect("open transport_a");
        let mut target_a = armed_target(transport_a.generation());
        let fg_call = ComputerUseCall::parse(json!({
            "action": "click",
            "element": 3,
            "delivery_mode": "foreground",
        }))
        .expect("parse fg click");

        let err = input(&transport_a, &fg_call, &mut target_a)
            .await
            .expect_err("unsupported foreground must refuse");
        assert_eq!(err["code"], json!("foreground_unsupported"), "{err}");
        assert_eq!(err["delivery_mode"], json!("foreground"), "{err}");
        assert!(
            driver_a.calls().is_empty(),
            "expected 0 calls: {:?}",
            driver_a.calls()
        );
        transport_a.close().await.expect("close a");

        // Part B: background failure recommending foreground -> no automatic retry.
        let responses = json!({
            "click": [{
                "content": [{"type": "text", "text": "click did not land"}],
                "structuredContent": {
                    "effect": "suspected_noop",
                    "escalation": {"recommended": "foreground", "reason": "window occluded"},
                    "path": "ax"
                },
                "isError": false
            }]
        });
        let driver_b = FakeInputDriver::new(full_tools(), responses, json!([]));
        let transport_b =
            CuaTransport::open_with_cmd(&test_config(), driver_b.bin_path.as_os_str())
                .await
                .expect("open transport_b");
        let mut target_b = armed_target(transport_b.generation());
        let bg_call = ComputerUseCall::parse(json!({
            "action": "click",
            "element": 3,
        }))
        .expect("parse bg click");

        let res = input(&transport_b, &bg_call, &mut target_b)
            .await
            .expect("background reply returned with verdict");
        assert_eq!(res["verdict"]["decision"], json!("escalate"), "{res}");
        assert_eq!(res["verdict"]["recommended"], json!("foreground"), "{res}");
        let calls = driver_b.calls();
        assert_eq!(calls.len(), 1, "must not retry in foreground: {calls:?}");
        assert_eq!(calls[0].0, "click");
        assert!(calls[0].1.get("delivery_mode").is_none(), "{calls:?}");
        transport_b.close().await.expect("close b");
    }

    #[tokio::test]
    async fn unknown_effect_asks_for_capture() {
        // Unverifiable effect from driver reply.
        let driver_unv = FakeInputDriver::new(
            full_tools(),
            json!({
                "click": [{
                    "content": [{"type": "text", "text": "sent"}],
                    "structuredContent": {
                        "effect": "unverifiable",
                        "escalation": {"recommended": "foreground"}
                    },
                    "isError": false
                }]
            }),
            json!([]),
        );
        let transport_unv =
            CuaTransport::open_with_cmd(&test_config(), driver_unv.bin_path.as_os_str())
                .await
                .expect("open unv");
        let mut target_unv = armed_target(transport_unv.generation());
        let call =
            ComputerUseCall::parse(json!({"action": "click", "element": 3})).expect("parse click");
        let res = input(&transport_unv, &call, &mut target_unv)
            .await
            .expect("unverifiable reply");
        assert_eq!(
            res["verdict"]["decision"],
            json!("verify_fresh_state"),
            "{res}"
        );
        assert_eq!(driver_unv.calls().len(), 1, "must never repeat input");
        transport_unv.close().await.expect("close unv");

        // Transport loss during click -> transport_outcome_unknown, 1 call, verify_fresh_state.
        let driver_lost = FakeInputDriver::new(full_tools(), json!({}), json!(["click"]));
        let transport_lost =
            CuaTransport::open_with_cmd(&test_config(), driver_lost.bin_path.as_os_str())
                .await
                .expect("open lost");
        let mut target_lost = armed_target(transport_lost.generation());
        let lost_res = input(&transport_lost, &call, &mut target_lost)
            .await
            .expect("lost mutation returns structured outcome_unknown");
        assert_eq!(lost_res["ok"], json!(false), "{lost_res}");
        assert_eq!(
            lost_res["code"],
            json!("transport_outcome_unknown"),
            "{lost_res}"
        );
        assert_eq!(
            lost_res["verdict"]["decision"],
            json!("verify_fresh_state"),
            "{lost_res}"
        );
        assert_eq!(driver_lost.calls().len(), 1, "must never replay lost click");
        transport_lost.close().await.expect("close lost");

        // Direct action_payload checks for timeout, ambiguous, and unproven replies.
        let timeout_payload = action_payload(
            "click",
            json!({
                "content": [{"type": "text", "text": "timed out"}],
                "structuredContent": {
                    "ok": false,
                    "code": "timeout_outcome_unknown",
                    "next_step": "fresh_state"
                },
                "isError": true
            }),
        );
        assert_eq!(
            timeout_payload["verdict"]["decision"],
            json!("verify_fresh_state"),
            "{timeout_payload}"
        );

        let ambiguous_payload = action_payload(
            "click",
            json!({
                "structuredContent": {"effect": "ambiguous"},
                "isError": false
            }),
        );
        assert_eq!(
            ambiguous_payload["verdict"]["decision"],
            json!("verify_fresh_state"),
            "{ambiguous_payload}"
        );

        let unproven_payload = action_payload("click", json!({"isError": false}));
        assert_eq!(
            unproven_payload["verdict"]["decision"],
            json!("verify_fresh_state"),
            "{unproven_payload}"
        );
    }

    #[tokio::test]
    async fn missing_target_and_app_mismatch_refuse() {
        let driver = FakeInputDriver::new(full_tools(), json!({}), json!([]));
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open transport");
        let call = ComputerUseCall::parse(json!({
            "action": "type",
            "text": "hello",
            "app": "Firefox",
        }))
        .expect("parse type");

        let mut no_target = None;
        let err = input(&transport, &call, &mut no_target)
            .await
            .expect_err("missing target must refuse");
        assert_eq!(err["message"], json!(NO_TARGET_MSG), "{err}");

        let mut target = armed_target(transport.generation());
        let err = input(&transport, &call, &mut target)
            .await
            .expect_err("mismatching app must refuse");
        assert_eq!(err["code"], json!("input_target_mismatch"), "{err}");
        assert!(
            err["error"].as_str().unwrap().contains("Google Chrome"),
            "{err}"
        );
        assert!(driver.calls().is_empty(), "expected 0 driver calls");
        transport.close().await.expect("close");
    }

    #[tokio::test]
    async fn bring_to_front_and_focus_app_contracts() {
        // Missing standalone bring_to_front tool refuses without calling click.
        let tools_no_btf = json!([
            {
                "name": "list_windows",
                "inputSchema": {"type": "object", "properties": {"on_screen_only": {"type": "boolean"}}}
            },
            {
                "name": "click",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_index": {"type": "integer"},
                        "button": {"type": "string"},
                        "delivery_mode": {"type": "string"}
                    }
                }
            }
        ]);
        let driver_no_btf = FakeInputDriver::new(
            tools_no_btf,
            json!({
                "list_windows": [{
                    "structuredContent": {
                        "windows": [{"app_name": "Safari", "pid": 77, "window_id": 500, "z_index": 1, "is_on_screen": true}]
                    },
                    "isError": false
                }]
            }),
            json!([]),
        );
        let transport_no_btf =
            CuaTransport::open_with_cmd(&test_config(), driver_no_btf.bin_path.as_os_str())
                .await
                .expect("open no_btf");
        let mut target_no_btf = armed_target(transport_no_btf.generation());
        let btf_click = ComputerUseCall::parse(json!({
            "action": "click",
            "element": 3,
            "delivery_mode": "foreground",
            "bring_to_front": true,
        }))
        .expect("parse btf click");
        let err = input(&transport_no_btf, &btf_click, &mut target_no_btf)
            .await
            .expect_err("missing bring_to_front must refuse");
        assert_eq!(err["code"], json!("bring_to_front_unsupported"), "{err}");
        assert!(driver_no_btf.calls().is_empty());

        // focus_app with raise_window=false updates target without calling bring_to_front.
        let focus_no_raise = ComputerUseCall::parse(json!({
            "action": "focus_app",
            "app": "Safari",
            "raise_window": false,
        }))
        .expect("parse focus_app");
        let focus_res = input(&transport_no_btf, &focus_no_raise, &mut target_no_btf)
            .await
            .expect("focus_app succeeds");
        assert_eq!(focus_res["ok"], json!(true), "{focus_res}");
        assert_eq!(target_no_btf.as_ref().unwrap().pid, 77);
        assert_eq!(target_no_btf.as_ref().unwrap().window_id, Some(500));
        transport_no_btf.close().await.expect("close no_btf");

        // Missing window_id refuses with bring_to_front_target_required.
        let driver_ok = FakeInputDriver::new(
            full_tools(),
            json!({
                "list_windows": [{
                    "structuredContent": {
                        "windows": [{"app_name": "Safari", "pid": 77, "window_id": 500, "z_index": 1, "is_on_screen": true}]
                    },
                    "isError": false
                }],
                "bring_to_front": [
                    {"structuredContent": {"ok": false, "effect": "suspected_noop"}, "isError": true},
                    {"structuredContent": {"ok": true, "effect": "confirmed"}, "isError": false},
                    {"structuredContent": {"ok": true, "effect": "confirmed"}, "isError": false}
                ]
            }),
            json!([]),
        );
        let transport_ok =
            CuaTransport::open_with_cmd(&test_config(), driver_ok.bin_path.as_os_str())
                .await
                .expect("open ok");
        let mut no_win_target = Some(CuaTarget {
            pid: 42,
            window_id: None,
            app: "Google Chrome".to_string(),
            generation: transport_ok.generation(),
            tokens: BTreeMap::new(),
        });
        let err = input(&transport_ok, &btf_click, &mut no_win_target)
            .await
            .expect_err("missing window_id must refuse");
        assert_eq!(
            err["code"],
            json!("bring_to_front_target_required"),
            "{err}"
        );
        assert!(driver_ok.calls().is_empty());

        // Failed bring_to_front returns that result and skips the input.
        let mut full_target = armed_target(transport_ok.generation());
        let failed_btf = input(&transport_ok, &btf_click, &mut full_target)
            .await
            .expect("failed btf returned");
        assert_eq!(failed_btf["ok"], json!(false), "{failed_btf}");
        assert_eq!(
            failed_btf["action"],
            json!("bring_to_front"),
            "{failed_btf}"
        );
        assert_eq!(driver_ok.calls().len(), 1, "input must be skipped");

        // Successful bring_to_front runs once before the input and records metadata.
        let succeeded = input(&transport_ok, &btf_click, &mut full_target)
            .await
            .expect("btf + click succeed");
        assert_eq!(succeeded["ok"], json!(true), "{succeeded}");
        assert_eq!(
            succeeded["meta"]["foreground_focus"],
            json!({"invoked": true, "tool": "bring_to_front"}),
            "{succeeded}"
        );
        let calls = driver_ok.calls();
        assert_eq!(calls.len(), 3, "{calls:?}");
        assert_eq!(calls[1].0, "bring_to_front");
        assert_eq!(calls[2].0, "click");
        assert_eq!(calls[2].1["delivery_mode"], json!("foreground"));

        // focus_app with raise_window=true resolves target and runs bring_to_front once.
        let focus_raise = ComputerUseCall::parse(json!({
            "action": "focus_app",
            "app": "Safari",
            "raise_window": true,
        }))
        .expect("parse focus_app raise");
        let raised = input(&transport_ok, &focus_raise, &mut full_target)
            .await
            .expect("focus_app raise succeeds");
        assert_eq!(raised["ok"], json!(true), "{raised}");
        assert_eq!(raised["action"], json!("focus_app"), "{raised}");
        assert_eq!(raised["meta"]["target_selected"], json!(true), "{raised}");
        assert_eq!(full_target.as_ref().unwrap().pid, 77);
        assert_eq!(full_target.as_ref().unwrap().window_id, Some(500));
        assert!(full_target.as_ref().unwrap().tokens.is_empty());
        let calls = driver_ok.calls();
        assert_eq!(calls.len(), 5, "{calls:?}");
        assert_eq!(calls[3].0, "list_windows");
        assert_eq!(calls[4].0, "bring_to_front");
        assert_eq!(calls[4].1["pid"], json!(77));
        assert_eq!(calls[4].1["window_id"], json!(500));
        transport_ok.close().await.expect("close ok");
    }

    #[tokio::test]
    async fn input_mapping_schema_guards_and_verdict_precedence() {
        // Strict token-only click schema refuses unbound element with stale_element;
        // missing pid refuses without calling driver.
        let strict_tools = json!([
            {
                "name": "click",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "pid": {"type": "integer"},
                        "window_id": {"type": "integer"},
                        "element_token": {"type": "string"},
                        "button": {"type": "string"}
                    }
                }
            },
            {
                "name": "type_text",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "window_id": {"type": "integer"},
                        "text": {"type": "string"}
                    }
                }
            }
        ]);
        let driver_strict = FakeInputDriver::new(strict_tools, json!({}), json!([]));
        let transport_strict =
            CuaTransport::open_with_cmd(&test_config(), driver_strict.bin_path.as_os_str())
                .await
                .expect("open strict");
        let mut target_strict = armed_target(transport_strict.generation());

        let unbound = ComputerUseCall::parse(json!({"action": "click", "element": 9}))
            .expect("parse unbound click");
        let err = input(&transport_strict, &unbound, &mut target_strict)
            .await
            .expect_err("unbound token-only element must refuse");
        assert_eq!(err["code"], json!("stale_element"), "{err}");

        let bound = ComputerUseCall::parse(json!({"action": "click", "element": 3}))
            .expect("parse bound click");
        let ok = input(&transport_strict, &bound, &mut target_strict)
            .await
            .expect("bound token-only element succeeds");
        assert_eq!(ok["ok"], json!(true), "{ok}");
        let strict_calls = driver_strict.calls();
        assert_eq!(strict_calls.len(), 1);
        assert!(strict_calls[0].1.get("element_index").is_none());
        assert_eq!(strict_calls[0].1["element_token"], json!("sabc:3"));

        let missing_pid_type =
            ComputerUseCall::parse(json!({"action": "type", "text": "hi"})).expect("parse type");
        let err = input(&transport_strict, &missing_pid_type, &mut target_strict)
            .await
            .expect_err("missing pid schema must refuse");
        assert_eq!(err["code"], json!("missing_targeting_field"), "{err}");
        assert_eq!(driver_strict.calls().len(), 1, "no unscoped type_text call");
        transport_strict.close().await.expect("close strict");

        // Full tools: double_click, scroll (no xy advertised, clamped amount), hotkey, press_key, set_value.
        let driver = FakeInputDriver::new(full_tools(), json!({}), json!([]));
        let transport = CuaTransport::open_with_cmd(&test_config(), driver.bin_path.as_os_str())
            .await
            .expect("open full");
        let mut target = armed_target(transport.generation());

        let dbl = ComputerUseCall::parse(json!({"action": "double_click", "coordinate": [10, 20]}))
            .expect("parse dbl");
        input(&transport, &dbl, &mut target).await.expect("dbl ok");

        let scroll = ComputerUseCall::parse(json!({
            "action": "scroll",
            "direction": "down",
            "amount": 999,
            "coordinate": [15, 25],
        }))
        .expect("parse scroll");
        input(&transport, &scroll, &mut target)
            .await
            .expect("scroll ok");

        let hk = ComputerUseCall::parse(json!({"action": "key", "keys": "Control-Alt+t"}))
            .expect("parse hotkey");
        input(&transport, &hk, &mut target).await.expect("hk ok");

        let pk = ComputerUseCall::parse(json!({"action": "key", "keys": "Return"}))
            .expect("parse press_key");
        input(&transport, &pk, &mut target).await.expect("pk ok");

        let sv = ComputerUseCall::parse(json!({
            "action": "set_value",
            "element": 3,
            "value": "Blue",
        }))
        .expect("parse set_value");
        input(&transport, &sv, &mut target).await.expect("sv ok");

        let calls = driver.calls();
        assert_eq!(calls.len(), 5, "{calls:?}");
        assert_eq!(calls[0].0, "double_click");
        assert_eq!(calls[0].1["x"], json!(10));
        assert_eq!(calls[0].1["y"], json!(20));
        assert_eq!(calls[0].1["button"], json!("left"));
        assert_eq!(calls[1].0, "scroll");
        assert_eq!(calls[1].1["amount"], json!(50));
        assert!(calls[1].1.get("x").is_none(), "scroll x/y not advertised");
        assert_eq!(calls[1].1["window_id"], json!(9001));
        assert_eq!(calls[2].0, "hotkey");
        assert_eq!(calls[2].1["keys"], json!(["ctrl", "option", "t"]));
        assert_eq!(calls[3].0, "press_key");
        assert_eq!(calls[3].1["key"], json!("return"));
        assert_eq!(calls[4].0, "set_value");
        assert_eq!(calls[4].1["element_index"], json!(3));
        assert_eq!(calls[4].1["element_token"], json!("sabc:3"));
        assert_eq!(calls[4].1["value"], json!("Blue"));
        transport.close().await.expect("close full");

        // Verdict precedence: type_text_incomplete with zero delivery -> set_value.
        let zero = action_payload(
            "type_text",
            json!({
                "structuredContent": {
                    "code": "type_text_incomplete",
                    "delivered_chars": 0,
                    "requested_chars": 12,
                    "escalation": {"recommended": "foreground"}
                },
                "isError": false
            }),
        );
        assert_eq!(zero["verdict"]["decision"], json!("escalate"), "{zero}");
        assert_eq!(zero["verdict"]["recommended"], json!("set_value"), "{zero}");

        // Different code keeps the driver's recommendation.
        let budget = action_payload(
            "type_text",
            json!({
                "structuredContent": {
                    "code": "type_text_synthesis_budget_exceeded",
                    "delivered_chars": 0,
                    "requested_chars": 500,
                    "escalation": {"recommended": "chunk"}
                },
                "isError": false
            }),
        );
        assert_eq!(budget["verdict"]["decision"], json!("escalate"), "{budget}");
        assert_eq!(budget["verdict"]["recommended"], json!("chunk"), "{budget}");

        // Verified overrides advisory escalation.
        let done = action_payload(
            "click",
            json!({
                "structuredContent": {
                    "verified": true,
                    "escalation": {"recommended": "foreground"}
                },
                "isError": false
            }),
        );
        assert_eq!(done["verdict"]["decision"], json!("done"), "{done}");
    }
}
