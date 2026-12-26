//! JSON-RPC 2.0 dispatch over [`AppState`].
//!
//! Normalization mirrors upstream `server.py::_normalize_request`:
//! non-object requests answer `-32600`, a missing/empty method answers
//! `-32600`, non-object params answer `-32602`, and unknown methods
//! answer `-32601` with the upstream message. Inventoried methods with
//! no full behavior in this subset also answer `-32601`, carrying
//! `data.not_implemented: true` so callers can tell "known but not
//! implemented here" from "unknown". Extra param keys on fully
//! implemented methods answer `4000`, as upstream contract validation
//! does (`extra=forbid`). Response frames for server->client requests
//! (an `srq-*` id with a `result`/`error` and no `method`) settle the
//! SRQ queue and produce no reply, as upstream `is_response_frame`.
//!
//! Every frame is dispatched on behalf of a caller: the websocket
//! connection it arrived on ([`PeerId`]), or `None` for in-process
//! callers. Desktop requests ([`AppState::request_desktop`]) are settled
//! only by the connection they were sent to, on every answering path.

use crate::inventory::{
    CANONICAL_METHODS, LEGACY_METHODS, SERVER_REQUEST_METHODS, is_inventoried, resolve_alias,
};
use crate::state::{
    AppState, DESKTOP_REQUEST_METHODS, DesktopReply, DesktopSettle, PeerId, RpcError, RpcResult,
};
use serde_json::{Map, Value, json};

pub(crate) fn ok(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

pub(crate) fn err(id: Value, error: &RpcError) -> Value {
    let mut error_json = json!({"code": error.code, "message": error.message});
    if let Some(data) = &error.data {
        error_json["data"] = data.clone();
    }
    json!({"jsonrpc": "2.0", "id": id, "error": error_json})
}

fn str_param<'a>(params: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    params.get(key).and_then(Value::as_str)
}

fn reject_extra(method: &str, params: &Map<String, Value>, allowed: &[&str]) -> RpcResult<()> {
    for key in params.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(RpcError::new(
                4000,
                format!("invalid params for {method}: {key}: extra key not allowed"),
            ));
        }
    }
    Ok(())
}

fn require_session_id(params: &Map<String, Value>) -> RpcResult<String> {
    str_param(params, "session_id")
        .or_else(|| str_param(params, "stored_session_id"))
        .map(ToOwned::to_owned)
        .ok_or_else(RpcError::missing_session_id)
}

/// Dispatch one decoded JSON-RPC frame from an in-process caller (no
/// connection: it owns no session and cannot answer desktop requests).
/// `None` means no reply is owed: notifications and server-request
/// response frames.
pub fn dispatch_value(state: &AppState, req: &Value) -> Option<Value> {
    dispatch_value_from(state, None, req)
}

/// Dispatch one decoded JSON-RPC frame received on `caller`'s
/// connection.
pub fn dispatch_value_from(state: &AppState, caller: Option<PeerId>, req: &Value) -> Option<Value> {
    if settle_srq_response_frame(state, caller, req) {
        return None;
    }
    let object = match req.as_object() {
        Some(object) => object,
        None => {
            return Some(err(
                Value::Null,
                &RpcError::new(-32600, "invalid request: expected an object"),
            ));
        }
    };
    let id = object.get("id").cloned();
    let method = match object.get("method").and_then(Value::as_str) {
        Some(method) if !method.is_empty() => method.to_owned(),
        _ => {
            return Some(err(
                id.unwrap_or(Value::Null),
                &RpcError::new(-32600, "invalid request: method must be a non-empty string"),
            ));
        }
    };
    let params: Map<String, Value> = match object.get("params") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return Some(err(
                id.unwrap_or(Value::Null),
                &RpcError::new(-32602, "invalid params: expected an object"),
            ));
        }
    };
    let is_notification = !object.contains_key("id");
    let respond = |result: RpcResult<Value>| -> Option<Value> {
        if is_notification {
            return None;
        }
        let reply_id = id.clone().unwrap_or(Value::Null);
        Some(match result {
            Ok(result) => ok(reply_id, result),
            Err(error) => err(reply_id, &error),
        })
    };
    respond(dispatch_method(state, caller, &method, &params))
}

/// Decode a client's answer: a `result`, or a JSON-RPC `error` object
/// with an integer code. Anything else is malformed.
fn desktop_reply(result: Option<&Value>, error: Option<&Value>) -> DesktopReply {
    match (result, error) {
        (Some(result), None) => DesktopReply::Result(result.clone()),
        (None, Some(Value::Object(error))) => match error.get("code").and_then(Value::as_i64) {
            Some(code) => DesktopReply::Error {
                code,
                message: error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            },
            None => DesktopReply::Malformed,
        },
        _ => DesktopReply::Malformed,
    }
}

/// If `req` is a client answer to a server->client request, settle it.
fn settle_srq_response_frame(state: &AppState, caller: Option<PeerId>, req: &Value) -> bool {
    let Some(object) = req.as_object() else {
        return false;
    };
    if object.contains_key("method") {
        return false;
    }
    let Some(id) = object.get("id").and_then(Value::as_str) else {
        return false;
    };
    if !id.starts_with("srq-") {
        return false;
    }
    let reply = desktop_reply(object.get("result"), object.get("error"));
    if state.settle_desktop(caller, id, None, reply) != DesktopSettle::NotDesktop {
        // Accepted, declined, ended as invalid, or refused (not the
        // owner): either way the frame is consumed with no reply.
        return true;
    }
    let result = object.get("result").cloned().unwrap_or(Value::Null);
    // Settle if open; a late or duplicate answer is dropped either way
    // (upstream `resolve_response` drops unknown ids), never dispatched.
    state.resolve_srq(id, result);
    true
}

/// Dispatch one text frame; parse failures answer `-32700` (upstream
/// stdio/WS behavior). Returns `None` when no reply is owed.
pub fn dispatch_raw(state: &AppState, text: &str) -> Option<String> {
    dispatch_raw_from(state, None, text)
}

/// [`dispatch_raw`] for a frame received on `caller`'s connection.
pub fn dispatch_raw_from(state: &AppState, caller: Option<PeerId>, text: &str) -> Option<String> {
    match serde_json::from_str::<Value>(text) {
        Ok(req) => dispatch_value_from(state, caller, &req).map(|v| v.to_string()),
        Err(_) => Some(err(Value::Null, &RpcError::new(-32700, "parse error")).to_string()),
    }
}

fn not_implemented(method: &str) -> RpcError {
    RpcError::with_data(
        -32601,
        format!("method not implemented in hermes-tui-gateway subset: {method}"),
        json!({"not_implemented": true, "method": method}),
    )
}

fn unknown_method(method: &str) -> RpcError {
    RpcError::new(
        -32601,
        format!("unknown method: {method} — not available on this Hermes backend"),
    )
}

fn dispatch_method(
    state: &AppState,
    caller: Option<PeerId>,
    raw_method: &str,
    params: &Map<String, Value>,
) -> RpcResult<Value> {
    let method = resolve_alias(raw_method);
    match method {
        "ping" => ping(method, params),
        "gateway.capabilities" => gateway_capabilities(method, params, state),
        "client.capabilities" => client_capabilities(method, params, state, caller),
        "client.hello" => client_hello(method, params, state),
        "runtime.describe" => runtime_describe(method, params, state),
        "session.create" => session_create(method, params, state, caller),
        "session.list" => session_list(method, params, state),
        "session.resume" => session_resume(method, params, state, caller),
        "session.close" => session_close(method, params, state, caller),
        "session.status" => session_status(method, params, state, caller),
        "session.history" => session_history(method, params, state, caller),
        "session.info" => session_info(method, params, state, caller),
        "session.title" => session_title(method, params, state, caller),
        "session.events.since" => session_events_since(method, params, state, caller),
        "session.events.stats" => session_events_stats(method, params, state),
        "prompt.submit" => prompt_submit(method, params, state, caller),
        "prompt.cancel" | "session.interrupt" => prompt_cancel(method, params, state, caller),
        "request.answer" => request_answer(method, params, state, caller),
        "clarify.lock" => clarify_lock(method, params, state),
        "clarify.respond" => clarify_respond(method, params, state),
        "approval.respond" => approval_respond(method, params, state, caller),
        _ if method.starts_with("plugin.") => Err(not_implemented(method)),
        _ if is_inventoried(method) => Err(not_implemented(method)),
        _ => Err(unknown_method(method)),
    }
}

fn ping(method: &str, params: &Map<String, Value>) -> RpcResult<Value> {
    reject_extra(method, params, &[])?;
    Ok(json!({"pong": true}))
}

fn gateway_capabilities(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
) -> RpcResult<Value> {
    reject_extra(method, params, &[])?;
    Ok(json!({
        "per_session_exclusive_submit": false,
        "resumed_handshake": false,
        "change_events": false,
        "session_authority": false,
        "replay_epoch": state.replay_epoch(),
        "server_requests": SERVER_REQUEST_METHODS,
        "desktop_requests": DESKTOP_REQUEST_METHODS,
        "canonical_methods": CANONICAL_METHODS.len(),
        "legacy_methods": LEGACY_METHODS.len(),
    }))
}

fn client_capabilities(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["server_requests", "desktop_local", "client", "device"],
    )?;
    if let Some(peer) = caller {
        state.record_client_capabilities(
            peer,
            params.get("server_requests"),
            params.get("desktop_local"),
        )?;
    }
    Ok(json!({
        "server_requests": SERVER_REQUEST_METHODS,
        "desktop_requests": DESKTOP_REQUEST_METHODS,
        "declines_not_shown": true,
        "resumed_handshake": false,
        "change_events": false,
        "session_authority": false,
        "canonical_clarify_batch": false,
        "client_activity": false,
        "client_activity_connection": false,
        "project_sessions_paging": false,
        "device_bridge": false,
        "device_bridge_profiles": false,
        "device_bridge_connections": false,
    }))
}

fn client_hello(method: &str, params: &Map<String, Value>, state: &AppState) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &[
            "client",
            "sessions",
            "session_ids",
            "last_seen",
            "replay_epoch",
            "profile",
            "capabilities",
        ],
    )?;
    state.check_profile(params.get("profile"))?;
    let sessions: Vec<Value> = state
        .list_sessions()
        .iter()
        .map(|s| s.summary_json())
        .collect();
    let mut open_requests: Vec<Value> = Vec::new();
    for session in state.list_sessions() {
        open_requests.extend(state.open_requests(&session.session_id));
    }
    Ok(json!({
        "protocol": "hermes-gateway-v1",
        "replay_epoch": state.replay_epoch(),
        "epoch": state.replay_epoch(),
        "sessions": sessions,
        "open_requests": open_requests,
        "server_requests": SERVER_REQUEST_METHODS,
        "canonical_methods": CANONICAL_METHODS.len(),
        "legacy_methods": LEGACY_METHODS.len(),
    }))
}

fn runtime_describe(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
) -> RpcResult<Value> {
    reject_extra(method, params, &["profile"])?;
    state.check_profile(params.get("profile"))?;
    let mut info = json!({
        "name": "hermes-tui-gateway",
        "version": env!("CARGO_PKG_VERSION"),
        "protocol": "hermes-gateway-v1",
        "replay_epoch": state.replay_epoch(),
        "canonical_methods": CANONICAL_METHODS.len(),
        "legacy_methods": LEGACY_METHODS.len(),
        "server_requests": SERVER_REQUEST_METHODS,
    });
    if let Some(profile) = state.profile() {
        info["profile"] = json!(profile);
    }
    Ok(info)
}

fn opt_str(params: &Map<String, Value>, key: &str) -> Option<String> {
    str_param(params, key).map(ToOwned::to_owned)
}

fn session_create(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &[
            "cols",
            "source",
            "cwd",
            "cwd_explicit",
            "messages",
            "parent_session_id",
            "title",
            "model",
            "provider",
            "reasoning_effort",
            "fast",
            "service_tier",
            "close_on_disconnect",
            "hidden",
            "room_plumbing",
            "follow_profile_config",
            "idempotency_key",
            "profile",
            "client",
        ],
    )?;
    state.check_profile(params.get("profile"))?;
    let seed_messages: Vec<Value> = match params.get("messages") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| {
                let content = item
                    .get("content")
                    .or_else(|| item.get("text"))
                    .cloned()
                    .unwrap_or(Value::Null);
                let role = item
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_owned();
                json!({"role": role, "content": content})
            })
            .collect(),
        Some(_) => {
            return Err(RpcError::new(
                -32602,
                "invalid params: messages must be an array",
            ));
        }
    };
    let session = state.create_session_for_peer(
        caller,
        opt_str(params, "title"),
        opt_str(params, "cwd"),
        opt_str(params, "model"),
        opt_str(params, "source"),
        str_param(params, "idempotency_key"),
        seed_messages,
    )?;
    Ok(json!({
        "session_id": session.session_id,
        "stored_session_id": session.stored_session_id,
        "message_count": session.messages.len(),
        "messages": session.messages,
        "info": session.info_json(),
        "desktop_contract": 8,
    }))
}

fn session_list(method: &str, params: &Map<String, Value>, state: &AppState) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["profile", "limit", "cursor", "archived", "include_archived"],
    )?;
    state.check_profile(params.get("profile"))?;
    let sessions = state.list_session_summaries()?;
    let count = sessions.len();
    Ok(json!({"sessions": sessions, "count": count}))
}

fn session_resume(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "stored_session_id", "profile"],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    let session = state.resume_session_for_peer(
        caller,
        &session_id,
        str_param(params, "stored_session_id"),
    )?;
    Ok(json!({
        "session_id": session.session_id,
        "stored_session_id": session.stored_session_id,
        "message_count": session.messages.len(),
        "messages": session.messages,
        "info": session.info_json(),
        "open_requests": state.open_requests(&session.session_id),
    }))
}

fn session_close(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "stored_session_id", "profile", "reason"],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    let messages = state
        .close_session_for_peer(caller, &session_id)?
        .ok_or_else(RpcError::session_not_found)?;
    Ok(json!({"closed": true, "session_id": session_id, "messages": messages}))
}

fn ensure_stored_session_id(actual: &str, params: &Map<String, Value>) -> RpcResult<()> {
    if let Some(expected) = str_param(params, "stored_session_id")
        && expected != actual
    {
        return Err(RpcError::new(4009, "stored_session_id mismatch"));
    }
    Ok(())
}

fn session_status(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "stored_session_id", "profile"],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    state.ensure_session_access(caller, &session_id)?;
    let session = state
        .get_or_resume_session(&session_id)
        .ok_or_else(RpcError::session_not_found)?;
    ensure_stored_session_id(&session.stored_session_id, params)?;
    Ok(json!({
        "session_id": session.session_id,
        "running": session.running,
        "turn_count": session.turn_count,
        "cancelled_turns": session.cancelled_turns,
        "last_admission_id": session.last_admission_id,
        "message_count": session.messages.len(),
    }))
}

fn session_history(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "stored_session_id", "profile"],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    state.ensure_session_access(caller, &session_id)?;
    let session = state
        .get_or_resume_session(&session_id)
        .ok_or_else(RpcError::session_not_found)?;
    ensure_stored_session_id(&session.stored_session_id, params)?;
    let count = session.messages.len();
    Ok(json!({
        "session_id": session.session_id,
        "stored_session_id": session.stored_session_id,
        "messages": session.messages,
        "count": count,
        "message_count": count,
    }))
}

fn session_info(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "stored_session_id", "profile"],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    state.ensure_session_access(caller, &session_id)?;
    let session = state
        .get_or_resume_session(&session_id)
        .ok_or_else(RpcError::session_not_found)?;
    ensure_stored_session_id(&session.stored_session_id, params)?;
    Ok(session.info_json())
}

fn session_title(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "stored_session_id", "title", "profile"],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    let title = match params.get("title") {
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(RpcError::new(4021, "title required"));
            }
            trimmed.to_owned()
        }
        None | Some(Value::Null) => return Err(RpcError::new(4021, "title required")),
        Some(_) => {
            return Err(RpcError::new(
                -32602,
                "invalid params: title must be a string",
            ));
        }
    };
    let (stored_session_id, saved_title, info) = state.set_session_title_for_peer(
        caller,
        &session_id,
        str_param(params, "stored_session_id"),
        &title,
    )?;
    let mut reply = json!({
        "ok": true,
        "session_id": session_id,
        "stored_session_id": stored_session_id,
        "title": saved_title,
    });
    if let Some(info) = info {
        reply["info"] = info;
    }
    Ok(reply)
}

fn session_events_since(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &[
            "session_id",
            "stored_session_id",
            "last_seen",
            "since",
            "seq",
            "replay_epoch",
            "profile",
        ],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    let last_seen = ["last_seen", "since", "seq"]
        .iter()
        .find_map(|key| params.get(*key))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let page = state.events_since_for_peer(
        caller,
        &session_id,
        last_seen,
        str_param(params, "stored_session_id"),
    )?;
    Ok(json!({
        "events": page.events,
        "latest_seq": page.latest_seq,
        "truncated": page.truncated,
        "count": page.events.len(),
        "epoch": state.replay_epoch(),
        "replay_epoch": state.replay_epoch(),
        "open_requests": state.open_requests(&session_id),
    }))
}

fn session_events_stats(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
) -> RpcResult<Value> {
    reject_extra(method, params, &["profile"])?;
    state.check_profile(params.get("profile"))?;
    Ok(state.replay_stats())
}

fn prompt_text(params: &Map<String, Value>) -> RpcResult<String> {
    match params.get("text") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if let Some(piece) = part.as_str() {
                    text.push_str(piece);
                } else if let Some(piece) = part.get("text").and_then(Value::as_str) {
                    text.push_str(piece);
                } else if let Some(piece) = part.get("content").and_then(Value::as_str) {
                    text.push_str(piece);
                }
            }
            Ok(text)
        }
        Some(_) => Err(RpcError::new(
            -32602,
            "invalid params: text must be a string or parts array",
        )),
    }
}

pub(crate) struct PromptSubmitArgs {
    pub session_id: String,
    pub stored_session_id: Option<String>,
    pub text: String,
    pub profile: Option<Value>,
}

pub(crate) fn parse_prompt_submit_frame(
    req: &Value,
) -> Option<(bool, Value, RpcResult<PromptSubmitArgs>)> {
    let object = req.as_object()?;
    if object.get("method").and_then(Value::as_str) != Some("prompt.submit") {
        return None;
    }
    let is_notification = !object.contains_key("id");
    let reply_id = object.get("id").cloned().unwrap_or(Value::Null);
    let params: Map<String, Value> = match object.get("params") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return Some((
                is_notification,
                reply_id,
                Err(RpcError::new(-32602, "invalid params: expected an object")),
            ));
        }
    };
    let parsed = parse_prompt_submit("prompt.submit", &params);
    Some((is_notification, reply_id, parsed))
}

fn parse_prompt_submit(method: &str, params: &Map<String, Value>) -> RpcResult<PromptSubmitArgs> {
    reject_extra(
        method,
        params,
        &[
            "session_id",
            "stored_session_id",
            "text",
            "display_kind",
            "interrupted",
            "queued",
            "surface",
            "voice_context",
            "voice_turn",
            "title_preview",
            "truncate_before_user_ordinal",
            "truncate_before_row_id",
            "truncate_before_message_id",
            "confirm_truncate",
            "confirm_empty_truncate",
            "confirm_deep_truncate",
            "rebind_survivor_row_ids",
            "profile",
            "_turn_author",
            "_hosted_task",
            "_turn_isolation",
        ],
    )?;
    if params.contains_key("_turn_author") {
        return Err(RpcError::new(4124, "client-supplied _turn_author refused"));
    }
    let wants_truncate = [
        "truncate_before_user_ordinal",
        "truncate_before_row_id",
        "truncate_before_message_id",
    ]
    .iter()
    .any(|key| params.contains_key(*key));
    if wants_truncate && params.get("confirm_truncate").and_then(Value::as_bool) != Some(true) {
        return Err(RpcError::new(4029, "unconfirmed truncation refused"));
    }
    let session_id = require_session_id(params)?;
    let stored_session_id = opt_str(params, "stored_session_id");
    let text = prompt_text(params)?;
    let profile = params.get("profile").cloned();
    Ok(PromptSubmitArgs {
        session_id,
        stored_session_id,
        text,
        profile,
    })
}

fn prompt_submit(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    state.check_profile(params.get("profile"))?;
    let args = parse_prompt_submit(method, params)?;
    let outcome = state.submit_prompt_for_peer(
        caller,
        &args.session_id,
        &args.text,
        args.stored_session_id.as_deref(),
    )?;
    Ok(json!({
        "status": "streaming",
        "session_id": args.session_id,
        "admission_id": outcome.admission_id,
        "assistant_text": outcome.assistant_text,
    }))
}

fn prompt_cancel(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &[
            "session_id",
            "stored_session_id",
            "admission_id",
            "profile",
            "mode",
            "hold_queue",
            "resume",
        ],
    )?;
    state.check_profile(params.get("profile"))?;
    let session_id = require_session_id(params)?;
    let admission_id =
        state.cancel_prompt_for_peer(caller, &session_id, str_param(params, "admission_id"))?;
    Ok(json!({
        "status": if method == "session.interrupt" { "interrupted" } else { "cancelled" },
        "ok": true,
        "session_id": session_id,
        "admission_id": admission_id,
    }))
}

/// Reply for an answer that reached a desktop request.
fn desktop_settle_reply(settle: DesktopSettle, id: &str) -> Value {
    match settle {
        DesktopSettle::Accepted => json!({"ok": true, "status": "answered", "id": id}),
        DesktopSettle::Declined => json!({"ok": true, "status": "declined", "id": id}),
        DesktopSettle::Invalid => json!({"ok": false, "status": "invalid", "id": id}),
        DesktopSettle::Refused | DesktopSettle::NotDesktop => {
            json!({"ok": false, "status": "refused", "id": id})
        }
    }
}

fn request_answer(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(method, params, &["id", "request_id", "result", "error"])?;
    let id = str_param(params, "id")
        .or_else(|| str_param(params, "request_id"))
        .ok_or_else(|| RpcError::new(4006, "missing request id"))?
        .to_owned();
    let reply = desktop_reply(params.get("result"), params.get("error"));
    let settle = state.settle_desktop(caller, &id, None, reply);
    if settle != DesktopSettle::NotDesktop {
        return Ok(desktop_settle_reply(settle, &id));
    }
    let result = params.get("result").cloned().unwrap_or(Value::Null);
    match state.resolve_srq(&id, result) {
        Some(_) => Ok(json!({"ok": true, "status": "answered", "id": id})),
        None => Ok(json!({"ok": false, "status": "expired", "id": id})),
    }
}

fn clarify_lock(method: &str, params: &Map<String, Value>, state: &AppState) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["request_id", "id", "question_id", "answer", "session_id"],
    )?;
    let request_id = str_param(params, "request_id")
        .or_else(|| str_param(params, "id"))
        .ok_or_else(|| RpcError::new(4002, "missing request_id"))?
        .to_owned();
    let question_id = str_param(params, "question_id")
        .ok_or_else(|| RpcError::new(4002, "missing question_id"))?
        .to_owned();
    let answer = params.get("answer").cloned().unwrap_or(Value::Null);
    match state.lock_clarify_answer(&request_id, &question_id, answer) {
        Some((true, _)) => Ok(json!({"ok": true, "settled": true, "remaining": 0})),
        Some((false, remaining)) => {
            Ok(json!({"ok": true, "settled": false, "remaining": remaining}))
        }
        None => Ok(json!({"ok": false, "status": "expired", "remaining": 0})),
    }
}

fn clarify_respond(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &[
            "request_id",
            "id",
            "session_id",
            "answers",
            "answer",
            "result",
        ],
    )?;
    let result = params
        .get("result")
        .cloned()
        .or_else(|| params.get("answers").map(|a| json!({"answers": a})))
        .or_else(|| params.get("answer").map(|a| json!({"answers": a})))
        .unwrap_or(Value::Null);
    if let Some(id) = str_param(params, "request_id").or_else(|| str_param(params, "id")) {
        return Ok(match state.resolve_srq(id, result) {
            Some(_) => json!({"ok": true, "status": "answered"}),
            None => json!({"ok": false, "status": "expired"}),
        });
    }
    if let Some(session_id) = str_param(params, "session_id")
        && let Some(id) = state.find_open_srq("clarify", session_id)
    {
        state.resolve_srq(&id, result);
        return Ok(json!({"ok": true, "status": "answered"}));
    }
    Ok(json!({"ok": false, "status": "expired"}))
}

fn approval_respond(
    method: &str,
    params: &Map<String, Value>,
    state: &AppState,
    caller: Option<PeerId>,
) -> RpcResult<Value> {
    reject_extra(
        method,
        params,
        &["session_id", "request_id", "id", "choice", "all", "reason"],
    )?;
    let choice = str_param(params, "choice")
        .ok_or_else(|| RpcError::new(-32602, "invalid params: choice required"))?
        .to_owned();
    let result = json!({
        "choice": choice,
        "all": params.get("all").and_then(Value::as_bool).unwrap_or(false),
        "reason": params.get("reason").cloned().unwrap_or(Value::Null),
    });
    let session_param = str_param(params, "session_id");
    if let Some(id) = str_param(params, "request_id").or_else(|| str_param(params, "id")) {
        // An explicit id settles exactly that request — never a
        // by-session fallback onto a different one.
        if state.is_desktop_request(id) {
            // A desktop action must name its exact request and session.
            let session_id = session_param.ok_or_else(RpcError::missing_session_id)?;
            let settle =
                state.settle_desktop(caller, id, Some(session_id), DesktopReply::Result(result));
            return Ok(desktop_settle_reply(settle, id));
        }
        return Ok(
            match state.resolve_srq_for_session(id, session_param, result) {
                Some(_) => json!({"ok": true, "status": "answered"}),
                None => json!({"ok": false, "status": "expired"}),
            },
        );
    }
    if let Some(session_id) = session_param
        && let Some(id) = state.find_open_srq("approval", session_id)
    {
        state.resolve_srq(&id, result);
        return Ok(json!({"ok": true, "status": "answered"}));
    }
    Err(RpcError::session_not_found())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::METHOD_ALIASES;

    #[test]
    fn counts_match_upstream_registry() {
        assert_eq!(CANONICAL_METHODS.len(), 59);
        assert_eq!(LEGACY_METHODS.len(), 268);
        assert_eq!(SERVER_REQUEST_METHODS.len(), 20);
        for (alias, target) in METHOD_ALIASES {
            assert!(
                is_inventoried(target),
                "alias {alias} target {target} inventoried"
            );
        }
    }
}
