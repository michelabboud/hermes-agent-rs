//! Dashboard ops APIs, package P7: webhooks, gateway lifecycle,
//! Hermes update check/status, background-action status, delegation
//! routing/records, and honest structured refusals for the peer and
//! gateway-connections surfaces (see module tail).
//!
//! Backing stores are the profile's OWN files only (hard constraint 1):
//! - webhooks: `<home>/webhook_subscriptions.json` (the same store the
//!   Python gateway hot-reloads) + `<home>/webhook-deliveries.jsonl`
//!   delivery log appended by the test-post endpoint;
//! - gateway lifecycle: the own `gateway.pid` record via
//!   [`crate::pid_lock`] plus a settled identity-tuple check
//!   (pidfd signaling where available) before any signal is sent;
//! - delegation routing: the own `config.yaml` `delegation` section;
//!   delegation records: the own `cron.db` via `hermes-cron`.
//!
//! Gateway lifecycle and the `gateway-start`/`gateway-stop`/
//! `gateway-restart`/`dashboard-restart` named actions are real,
//! guarded control (PID-record + cmdline verification before any
//! signal, detached `setsid` spawns, bounded exit waits). Everything
//! the Rust daemon cannot truly do (update apply, gateway
//! migration/drain, peer forwarding, gateway-connections registry,
//! and named actions with no Rust backend) returns a structured
//! error body the SPA renders as a notice; success is never faked.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, iso_from_unix, parse_query, profile_home};
use crate::dashboard_api_models::lock_profile_config;
use crate::pid_lock::{
    GatewayReady, PID_FILENAME, PidRecord, ProcIdentity, SERVICE_ARGV1, gateway_ready_poll_once,
    read_pid_record, record_pid_is_live, signal_verified,
};
use hermes_installer::InstallerResult;
use hermes_installer::release::ReleaseOffer;

type ApiResult<T> = Result<T, Response>;

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn iso_now() -> String {
    iso_from_unix(now_unix_s())
}

// ---- own-profile file helpers (config.yaml / .env) -------------------------

fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

fn env_path_of(home: &Path) -> PathBuf {
    home.join(".env")
}

/// Atomically replace `path` with `bytes` (temp file + fsync + rename).
fn atomic_write(path: &Path, bytes: &[u8]) -> ApiResult<()> {
    hermes_config::atomic_write_preserving_mode(path, bytes, 0o644)
        .map_err(|e| server_err(e.to_string()))
}

/// Raw profile config as JSON (missing file = empty object).
fn read_config_file(home: &Path) -> ApiResult<Value> {
    match std::fs::read_to_string(config_path_of(home)) {
        Ok(text) if !text.trim().is_empty() => hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|e| server_err(format!("config.yaml parse: {e}"))),
        Ok(_) => Ok(Value::Object(Map::new())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Object(Map::new())),
        Err(e) => Err(server_err(format!("config.yaml read: {e}"))),
    }
}

fn write_config_file_locked(home: &Path, value: &Value) -> ApiResult<()> {
    let yaml_text =
        hermes_yaml::emit_yaml(value).map_err(|e| server_err(format!("config.yaml emit: {e}")))?;
    hermes_config::atomic_write_config_file(&config_path_of(home), yaml_text.as_bytes())
        .map_err(|e| server_err(e.to_string()))
}

/// Profile's own `.env` values (last assignment wins, quotes stripped).
fn read_env_file(home: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(env_path_of(home)) else {
        return out;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim().trim_start_matches("export ").trim();
        if key.is_empty() {
            continue;
        }
        let mut value = value.trim().to_owned();
        if value.len() >= 2
            && ((value.starts_with('"') && value.ends_with('"'))
                || (value.starts_with('\'') && value.ends_with('\'')))
        {
            value = value[1..value.len() - 1].to_owned();
        }
        out.insert(key.to_owned(), value);
    }
    out
}

fn resolve_home(state: &DashboardState, uri: &axum::http::Uri) -> ApiResult<PathBuf> {
    let query = parse_query(uri.query().unwrap_or(""));
    profile_home(state, query.profile.as_deref())
}

fn str_field<'a>(body: &'a Value, key: &str) -> Option<&'a str> {
    body.get(key).and_then(Value::as_str)
}

fn str_list(body: &Value, key: &str) -> Vec<String> {
    body.get(key)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

// ---- webhooks --------------------------------------------------------------
//
// Store parity with Python `hermes_cli.webhook`: subscriptions live in the
// profile's own `webhook_subscriptions.json` (mode 0600, atomic rename) so
// the gateway adapter and CLI see the same routes. Two task fields ride
// along as extra keys: `url` (outbound target for the test post; when
// absent the derived inbound URL is used) and `secret_env` (name of the
// `.env` variable holding the signing secret; the stored per-route
// `secret` is the fallback).

fn subscriptions_path(home: &Path) -> PathBuf {
    home.join("webhook_subscriptions.json")
}

fn deliveries_path(home: &Path) -> PathBuf {
    home.join("webhook-deliveries.jsonl")
}

/// Load subscriptions; a missing or malformed file reads as empty.
fn load_subscriptions(home: &Path) -> Map<String, Value> {
    let Ok(text) = std::fs::read_to_string(subscriptions_path(home)) else {
        return Map::new();
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// Persist subscriptions atomically with owner-only permissions (the file
/// holds per-route HMAC secrets).
fn save_subscriptions(home: &Path, subs: &Map<String, Value>) -> ApiResult<()> {
    let text = serde_json::to_string_pretty(&Value::Object(subs.clone()))
        .map_err(|e| server_err(format!("serialize subscriptions: {e}")))?;
    // Owner-only from birth: the temp itself is created 0600
    // (O_EXCL), never default-mode-then-chmodded.
    hermes_config::atomic_write_with_mode(&subscriptions_path(home), text.as_bytes(), 0o600)
        .map_err(|e| server_err(e.to_string()))
}

/// Whether the webhook platform is enabled for this profile: own config
/// `platforms.webhook.enabled`, or `WEBHOOK_ENABLED=true` in own `.env`.
fn webhook_platform_enabled(home: &Path) -> bool {
    if let Ok(config) = read_config_file(home)
        && config
            .pointer("/platforms/webhook/enabled")
            .and_then(Value::as_bool)
            == Some(true)
    {
        return true;
    }
    read_env_file(home)
        .get("WEBHOOK_ENABLED")
        .is_some_and(|v| v.eq_ignore_ascii_case("true"))
}

/// Inbound base URL for route display: own config
/// `platforms.webhook.extra.{host,port}`, falling back to the
/// `WEBHOOK_PORT` / `PORT_WEBHOOK` environment variables. No port literal
/// is baked in; without a configured port the URL carries none.
fn webhook_base_url(home: &Path) -> String {
    let config = read_config_file(home).unwrap_or_else(|_| json!({}));
    let extra = config.pointer("/platforms/webhook/extra").cloned();
    let host_raw = extra
        .as_ref()
        .and_then(|e| e.get("host"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let mut host = if host_raw.is_empty() || host_raw == "0.0.0.0" || host_raw == "::" {
        "localhost".to_owned()
    } else {
        host_raw
    };
    if host.contains(':') && !host.starts_with('[') {
        host = format!("[{host}]");
    }
    let port = extra
        .as_ref()
        .and_then(|e| e.get("port"))
        .and_then(Value::as_u64)
        .or_else(|| {
            std::env::var("WEBHOOK_PORT")
                .ok()
                .or_else(|| std::env::var("PORT_WEBHOOK").ok())
                .and_then(|v| v.trim().parse::<u64>().ok())
        });
    match port {
        Some(port) => format!("http://{host}:{port}"),
        None => format!("http://{host}"),
    }
}

/// SPA `WebhookRoute` summary for one stored route (secret never leaves
/// the server here; it is surfaced exactly once, on create).
fn webhook_summary(name: &str, route: &Value, base_url: &str) -> Value {
    let stored_url = route.get("url").and_then(Value::as_str).unwrap_or("");
    let url = if stored_url.is_empty() {
        format!("{base_url}/webhooks/{name}")
    } else {
        stored_url.to_owned()
    };
    json!({
        "name": name,
        "description": route.get("description").and_then(Value::as_str).unwrap_or(""),
        "events": route.get("events").cloned().unwrap_or_else(|| json!([])),
        "deliver": route.get("deliver").and_then(Value::as_str).unwrap_or("log"),
        "deliver_only": route.get("deliver_only").and_then(Value::as_bool).unwrap_or(false),
        "prompt": route.get("prompt").and_then(Value::as_str).unwrap_or(""),
        "script": route.get("script").and_then(Value::as_str).unwrap_or(""),
        "skills": route.get("skills").cloned().unwrap_or_else(|| json!([])),
        "created_at": route.get("created_at").cloned().unwrap_or(Value::Null),
        "url": url,
        "secret_set": route.get("secret").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
            || route.get("secret_env").and_then(Value::as_str).is_some_and(|s| !s.is_empty()),
        "enabled": route.get("enabled").and_then(Value::as_bool) != Some(false),
        "signature": route.get("signature").cloned().unwrap_or(Value::Null),
    })
}

/// Normalize a webhook name the Python way (trim, lowercase, spaces to
/// hyphens) and validate `^[a-z0-9][a-z0-9_-]*$` without a regex crate.
fn normalize_webhook_name(raw: &str) -> Option<String> {
    let name: String = raw
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c == ' ' { '-' } else { c })
        .collect();
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_lowercase() || c.is_ascii_digit() => {}
        _ => return None,
    }
    if !chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_') {
        return None;
    }
    Some(name)
}

/// URL-safe base64 without padding (for generated secrets).
fn base64url(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            u32::from(chunk[0]),
            u32::from(*chunk.get(1).unwrap_or(&0)),
            u32::from(*chunk.get(2).unwrap_or(&0)),
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[(n >> 6) as usize & 63] as char);
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[n as usize & 63] as char);
        }
    }
    out
}

/// Generate a per-route secret from `/dev/urandom` (SHA-256 of time+pid+
/// counter only as a fallback if urandom is unavailable; never panics).
fn generate_secret() -> String {
    let mut buf = [0u8; 32];
    {
        use std::io::Read as _;
        if let Ok(mut file) = std::fs::File::open("/dev/urandom")
            && file.read_exact(&mut buf).is_ok()
        {
            return base64url(&buf);
        }
    }
    use sha2::Digest as _;
    let material = format!("{}:{}:{}", now_unix_s(), std::process::id(), buf.len());
    let digest = sha2::Sha256::digest(material.as_bytes());
    base64url(&digest)
}

/// Hex HMAC-SHA256 of `data` under `secret`. Returns `None` only if the
/// HMAC key is rejected (no key length is rejected in practice).
fn hmac_sha256_hex(secret: &str, data: &[u8]) -> Option<String> {
    use hmac::{KeyInit as _, Mac as _};
    type HmacSha256 = hmac::Hmac<sha2::Sha256>;
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).ok()?;
    mac.update(data);
    let bytes = mac.finalize().into_bytes();
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes.iter() {
        out.push_str(&format!("{b:02x}"));
    }
    Some(out)
}

/// Read the delivery log tail as JSON values (malformed lines skipped).
fn read_deliveries(home: &Path, limit: usize) -> Vec<Value> {
    let Ok(text) = std::fs::read_to_string(deliveries_path(home)) else {
        return Vec::new();
    };
    let mut rows: Vec<Value> = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .collect();
    if rows.len() > limit {
        rows.drain(..rows.len() - limit);
    }
    rows
}

/// Append one delivery outcome record to the own JSONL log.
fn append_delivery(home: &Path, record: &Value) -> bool {
    use std::io::Write as _;
    let Ok(mut line) = serde_json::to_string(record) else {
        return false;
    };
    line.push('\n');
    let path = deliveries_path(home);
    let opened = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path);
    match opened {
        Ok(mut file) => file.write_all(line.as_bytes()).is_ok(),
        Err(_) => false,
    }
}

pub async fn list_webhooks(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let base_url = webhook_base_url(&home);
    let subscriptions: Vec<Value> = load_subscriptions(&home)
        .iter()
        .map(|(name, route)| webhook_summary(name, route, &base_url))
        .collect();
    Json(json!({
        "enabled": webhook_platform_enabled(&home),
        "base_url": base_url,
        "subscriptions": subscriptions,
    }))
    .into_response()
}

/// Enable the webhook platform in the own config. The Rust gateway reads
/// subscriptions from disk like Python, but a running gateway only picks
/// the platform up on restart, so `needs_restart` stays true honestly.
pub async fn enable_webhooks(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let root = match &mut config {
        Value::Object(map) => map,
        _ => return server_err("config.yaml root is not an object"),
    };
    let platforms = root
        .entry("platforms".to_owned())
        .or_insert_with(|| json!({}));
    if !platforms.is_object() {
        *platforms = json!({});
    }
    let webhook = platforms
        .as_object_mut()
        .expect("platforms object checked above")
        .entry("webhook".to_owned())
        .or_insert_with(|| json!({}));
    if !webhook.is_object() {
        *webhook = json!({});
    }
    webhook
        .as_object_mut()
        .expect("webhook object checked above")
        .insert("enabled".to_owned(), json!(true));
    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    Json(json!({
        "ok": true,
        "platform": "webhook",
        "enabled": true,
        "needs_restart": true,
    }))
    .into_response()
}

pub async fn create_webhook(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    if !webhook_platform_enabled(&home) {
        return bad("Webhook platform is not enabled. Enable it from the Webhooks page first.");
    }
    let Some(raw_name) = str_field(&body, "name") else {
        return bad("missing webhook name");
    };
    let Some(name) = normalize_webhook_name(raw_name) else {
        return bad("Invalid name. Use lowercase alphanumeric with hyphens/underscores.");
    };
    let deliver = str_field(&body, "deliver").unwrap_or("log").to_owned();
    let deliver_only = body.get("deliver_only").and_then(Value::as_bool) == Some(true);
    if deliver_only && deliver == "log" {
        return bad("Direct delivery requires a real target (telegram, discord, …), not 'log'.");
    }
    let mut subs = load_subscriptions(&home);
    let existing = subs.get(&name).cloned();
    let existing_disabled = existing
        .as_ref()
        .and_then(|r| r.get("enabled"))
        .and_then(Value::as_bool)
        == Some(false);
    let secret = match str_field(&body, "secret") {
        Some(s) if !s.trim().is_empty() => s.trim().to_owned(),
        _ => generate_secret(),
    };
    let signature = match str_field(&body, "signature") {
        Some(s) => json!(s),
        None => match existing.as_ref().and_then(|r| r.get("signature")) {
            Some(sig) => sig.clone(),
            None => json!("generic"),
        },
    };
    let description = match str_field(&body, "description").filter(|s| !s.trim().is_empty()) {
        Some(s) => s.to_owned(),
        None => format!("Dashboard-created subscription: {name}"),
    };
    let mut route = json!({
        "description": description,
        "events": str_list(&body, "events"),
        "secret": secret,
        "prompt": str_field(&body, "prompt").unwrap_or(""),
        "skills": str_list(&body, "skills"),
        "deliver": deliver,
        "created_at": iso_now(),
        "signature": signature,
    });
    if let Some(script) = str_field(&body, "script").filter(|s| !s.trim().is_empty()) {
        route["script"] = json!(script.trim());
    }
    if deliver_only {
        route["deliver_only"] = json!(true);
    }
    if let Some(chat_id) = str_field(&body, "deliver_chat_id").filter(|s| !s.is_empty()) {
        route["deliver_extra"] = json!({ "chat_id": chat_id });
    }
    if let Some(url) = str_field(&body, "url").filter(|s| !s.trim().is_empty()) {
        route["url"] = json!(url.trim());
    }
    if let Some(secret_env) = str_field(&body, "secret_env").filter(|s| !s.trim().is_empty()) {
        route["secret_env"] = json!(secret_env.trim());
    }
    if existing_disabled {
        route["enabled"] = json!(false);
    }
    subs.insert(name.clone(), route.clone());
    if let Err(e) = save_subscriptions(&home, &subs) {
        return e;
    }
    let mut summary = webhook_summary(&name, &route, &webhook_base_url(&home));
    summary["secret"] = json!(secret);
    Json(summary).into_response()
}

pub async fn delete_webhook(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let key = name.trim().to_lowercase();
    let mut subs = load_subscriptions(&home);
    if subs.remove(&key).is_none() {
        return not_found(format!("No subscription named '{key}'"));
    }
    match save_subscriptions(&home, &subs) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(e) => e,
    }
}

pub async fn set_webhook_enabled(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
    Json(body): Json<Value>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let Some(enabled) = body.get("enabled").and_then(Value::as_bool) else {
        return bad("missing enabled");
    };
    let key = name.trim().to_lowercase();
    let mut subs = load_subscriptions(&home);
    let Some(route) = subs.get_mut(&key) else {
        return not_found(format!("No subscription named '{key}'"));
    };
    route["enabled"] = json!(enabled);
    if let Err(e) = save_subscriptions(&home, &subs) {
        return e;
    }
    Json(json!({ "ok": true, "name": key, "enabled": enabled })).into_response()
}

pub async fn list_webhook_deliveries(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let query = parse_query(uri.query().unwrap_or(""));
    let limit = query.limit.unwrap_or(100).clamp(0, 1000) as usize;
    Json(json!({ "deliveries": read_deliveries(&home, limit) })).into_response()
}

pub async fn list_one_webhook_deliveries(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let key = name.trim().to_lowercase();
    let query = parse_query(uri.query().unwrap_or(""));
    let limit = query.limit.unwrap_or(100).clamp(0, 1000) as usize;
    let deliveries: Vec<Value> = read_deliveries(&home, limit)
        .into_iter()
        .filter(|row| row.get("webhook").and_then(Value::as_str) == Some(key.as_str()))
        .collect();
    Json(json!({ "deliveries": deliveries })).into_response()
}

/// POST one test event to the route's target URL with a real HMAC
/// signature (Python `_test_signature_headers` parity: generic routes get
/// the timestamp-bound V2 headers, github routes `X-Hub-Signature-256`).
/// The outcome — success or failure — is appended to the own delivery
/// log and returned; a failed delivery is data, not a 500.
pub async fn test_webhook(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let key = name.trim().to_lowercase();
    let subs = load_subscriptions(&home);
    let Some(route) = subs.get(&key) else {
        return not_found(format!("No subscription named '{key}'"));
    };
    let base_url = webhook_base_url(&home);
    let stored_url = route.get("url").and_then(Value::as_str).unwrap_or("");
    let url = if stored_url.is_empty() {
        format!("{base_url}/webhooks/{key}")
    } else {
        stored_url.to_owned()
    };
    // Signing secret: own `.env[secret_env]` when configured and present,
    // else the stored per-route secret.
    let signing_secret: Option<String> = route
        .get("secret_env")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .and_then(|env_name| read_env_file(&home).get(env_name).cloned())
        .filter(|v| !v.is_empty())
        .or_else(|| {
            route
                .get("secret")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        });
    let payload = "{\"test\": true, \"event_type\": \"test\", \"message\": \"Hello from hermes webhook test\"}";
    let payload_bytes = payload.as_bytes();
    let signature_scheme = route.get("signature").and_then(Value::as_str).unwrap_or("");

    let client = match reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .build()
    {
        Ok(client) => client,
        Err(e) => {
            let record = json!({
                "webhook": key, "url": url, "ok": false, "status": null,
                "error": format!("client build: {e}"), "at": iso_now(),
            });
            let recorded = append_delivery(&home, &record);
            return Json(json!({
                "ok": false, "name": key, "url": url, "status": null,
                "error": record["error"], "delivery_recorded": recorded,
            }))
            .into_response();
        }
    };
    let mut request = client
        .post(&url)
        .header("Content-Type", "application/json")
        .body(payload_bytes.to_vec());
    if let Some(secret) = &signing_secret {
        if signature_scheme == "github" {
            if let Some(mac) = hmac_sha256_hex(secret, payload_bytes) {
                request = request
                    .header("X-Hub-Signature-256", format!("sha256={mac}"))
                    .header("X-GitHub-Event", "test");
            }
        } else {
            let timestamp = now_unix_s().to_string();
            let mut signed: Vec<u8> = timestamp.as_bytes().to_vec();
            signed.push(b'.');
            signed.extend_from_slice(payload_bytes);
            if let Some(mac) = hmac_sha256_hex(secret, &signed) {
                request = request
                    .header("X-Webhook-Signature-V2", mac)
                    .header("X-Webhook-Timestamp", timestamp);
            }
        }
    }
    let (status, error) = match request.send().await {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let ok = resp.status().is_success();
            (
                Some(code),
                if ok {
                    None
                } else {
                    Some(format!("HTTP {code}"))
                },
            )
        }
        Err(e) => (None, Some(e.to_string())),
    };
    let ok = error.is_none();
    let record = json!({
        "webhook": key.clone(), "url": url.clone(), "ok": ok, "status": status,
        "error": error.clone(), "at": iso_now(),
    });
    let recorded = append_delivery(&home, &record);
    Json(json!({
        "ok": ok,
        "name": key,
        "url": url,
        "status": status,
        "error": error,
        "delivery_recorded": recorded,
    }))
    .into_response()
}

// ---- gateway lifecycle -------------------------------------------------------
//
// Status is the daemon `RuntimeState` rollup in the Python gateway shape
// (the same fields `/api/status` merges). Start spawns the current
// executable detached (`setsid sh -c`, Python `_spawn_hermes_action`
// parity) with the process env — `PORT_GATEWAY`/`PORT_DASHBOARD` passed
// through when set, `HERMES_HOME` pinned — logging to the own
// `<home>/logs/gateway.out`. A live second instance refuses on the PID
// lock; that refusal is surfaced as an honest 409 before spawning, and
// a child that dies inside the confirm grace is reported with its log
// tail. Stop/restart signal ONLY the pid named by the own
// `gateway.pid` record, and only after `/proc/<pid>/cmdline` proves the
// process is a `hermes-agent` (PID-reuse guard); they then wait up to
// 10s for exit and report the drained/stopped state honestly. All
// process effects sit behind [`PidControl`]/[`GatewaySpawner`] so tests
// exercise the guard and spawn-arg logic with fakes and never signal a
// real process.

/// Verdict of the stop guard for the recorded gateway pid.
#[derive(Debug, Clone, PartialEq, Eq)]
enum StopVerdict {
    /// No usable `gateway.pid` record exists.
    NoRecord,
    /// A record exists but its pid is dead (or reused; start-time differs).
    Dead(u32),
    /// Pid is alive but its identity does not prove `hermes-agent`.
    AliveUnverified(u32),
    /// Pid is alive and verified as a hermes-agent process; the
    /// settled identity tuple is the ONLY handle signaling may
    /// use (never the bare numeric pid).
    Verified(ProcIdentity),
}

/// Pure stop guard: record, liveness, plus identity evidence in,
/// verdict out. `live` is caller-supplied (real `kill(pid, 0)` +
/// start-time fingerprint in production, scripted in tests);
/// `identity` is the settled-capture tuple when the pid is
/// alive, else `None`. Never signals anything by itself.
fn stop_guard(
    record: Option<&PidRecord>,
    live: bool,
    identity: Option<&ProcIdentity>,
) -> StopVerdict {
    let Some(record) = record else {
        return StopVerdict::NoRecord;
    };
    if !live {
        return StopVerdict::Dead(record.pid);
    }
    match identity {
        Some(identity) if identity.is_service(&SERVICE_ARGV1) => {
            StopVerdict::Verified(identity.clone())
        }
        _ => StopVerdict::AliveUnverified(record.pid),
    }
}

/// Process effects for gateway control. Production uses
/// [`LivePidControl`]; tests inject a fake that records terminations
/// and scripts liveness, so no test ever signals a real process.
trait PidControl: Send + Sync {
    fn is_live(&self, pid: u32) -> bool;
    fn start_time(&self, _pid: u32) -> Option<u64> {
        None
    }
    /// Settled identity tuple for `pid` (two agreeing captures
    /// ~25 ms apart), or `None` when the tuple never settles.
    /// Service-argv predicates stay with callers (gateway stop
    /// requires a serving daemon; the updater cancel requires
    /// the `update` argv; self-restart requires only a settled
    /// tuple for this process). Production never derives
    /// identity from a flattened cmdline string.
    fn verified_identity(&self, pid: u32) -> Option<ProcIdentity>;
    fn terminate(&self, identity: &ProcIdentity) -> bool;
    /// SIGKILL escalation for a verified identity that ignored
    /// SIGTERM.
    fn kill(&self, identity: &ProcIdentity) -> bool;
    /// One spawn-readiness poll (post-bind record + live settled
    /// service identity + TCP probe when the listener is
    /// known). Defaults to the shared real helper; fakes script
    /// the verdict instead.
    fn gateway_ready(
        &self,
        home: &Path,
        spawned_pid: u32,
        listener: Option<std::net::SocketAddr>,
    ) -> GatewayReady {
        gateway_ready_poll_once(home, spawned_pid, listener)
    }
}

/// Real `/proc` + pidfd backed control.
struct LivePidControl;

impl PidControl for LivePidControl {
    fn is_live(&self, pid: u32) -> bool {
        crate::pid_lock::pid_is_live(pid)
    }
    fn start_time(&self, pid: u32) -> Option<u64> {
        crate::pid_lock::process_start_time(pid)
    }
    fn verified_identity(&self, pid: u32) -> Option<ProcIdentity> {
        ProcIdentity::capture_settled(pid)
    }
    fn terminate(&self, identity: &ProcIdentity) -> bool {
        signal_verified(identity, signal_sigterm()).is_some()
    }
    fn kill(&self, identity: &ProcIdentity) -> bool {
        signal_verified(identity, signal_sigkill()).is_some()
    }
}

/// SIGTERM signal number for [`signal_verified`].
fn signal_sigterm() -> i32 {
    #[cfg(unix)]
    {
        libc::SIGTERM
    }
    #[cfg(not(unix))]
    {
        15
    }
}

/// SIGKILL signal number for [`signal_verified`].
fn signal_sigkill() -> i32 {
    #[cfg(unix)]
    {
        libc::SIGKILL
    }
    #[cfg(not(unix))]
    {
        9
    }
}

/// Whether `record` names a live process under `control` (existence
/// plus the start-time fingerprint guard against PID reuse).
fn record_live(record: &PidRecord, control: &dyn PidControl) -> bool {
    if !control.is_live(record.pid) {
        return false;
    }
    if let (Some(recorded), Some(current)) = (record.start_time, control.start_time(record.pid))
        && recorded != current
    {
        return false;
    }
    true
}

/// How long stop/restart wait for a signalled gateway to exit before
/// reporting honestly (Python's CLI stop drains internally; here the
/// dashboard owns the wait).
const STOP_EXIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
/// Poll interval while waiting for a signalled pid to exit.
const STOP_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);
/// Grace after spawn during which an immediately-dead child (PID-lock
/// refusal) is surfaced instead of claiming success.
const SPAWN_CONFIRM_GRACE: std::time::Duration = std::time::Duration::from_millis(250);
/// Budget for a spawned gateway to prove readiness (live post-bind
/// pid record naming the spawned pid) before start/restart reports
/// success. Immediate death still fails fast inside the poll.
const SPAWN_READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
/// Poll interval while waiting for spawn readiness.
const SPAWN_READY_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// Wait up to `timeout` for `pid` to stop being live under `control`.
/// Returns true when the pid exited within the bound.
async fn wait_for_pid_exit(
    pid: u32,
    control: &dyn PidControl,
    timeout: std::time::Duration,
    poll: std::time::Duration,
) -> bool {
    let started = std::time::Instant::now();
    loop {
        if !control.is_live(pid) {
            return true;
        }
        if started.elapsed() >= timeout {
            return false;
        }
        tokio::time::sleep(poll).await;
    }
}

/// Outcome of signalling a verified gateway pid and waiting for exit.
enum TermOutcome {
    /// Pid exited; `escalated` marks a SIGKILL-needed exit (not drained).
    Exited {
        /// True when SIGTERM was ignored and SIGKILL ended the process.
        escalated: bool,
    },
    /// The initial SIGTERM could not be delivered.
    SignalFailed,
    /// Pid still alive after SIGTERM grace and SIGKILL escalation.
    StillAlive,
}

/// SIGTERM the verified `pid`, wait up to `timeout`, then escalate to
/// SIGKILL (re-verifying identity immediately before the kill so a pid
/// reused during the grace window is never signalled) and wait again.
/// A gateway wedged in shutdown must not strand the service dead with
/// no replacement: escalation guarantees the exit the wait depends on.
async fn terminate_and_wait(
    home: &Path,
    identity: &ProcIdentity,
    control: &dyn PidControl,
    timeout: std::time::Duration,
    poll: std::time::Duration,
) -> TermOutcome {
    let pid = identity.pid;
    // Re-verify immediately before SIGTERM (the caller's verdict
    // may be stale by the time this runs): only a currently
    // verified recorded pid is signalled. A pid that already
    // exited on its own counts as exited; a live-but-unverified
    // pid (recycled) refuses the signal.
    if !matches!(current_stop_verdict(home, control), StopVerdict::Verified(ref current) if current == identity)
    {
        return if control.is_live(pid) {
            TermOutcome::SignalFailed
        } else {
            TermOutcome::Exited { escalated: false }
        };
    }
    if !control.terminate(identity) {
        return TermOutcome::SignalFailed;
    }
    if wait_for_pid_exit(pid, control, timeout, poll).await {
        return TermOutcome::Exited { escalated: false };
    }
    if !matches!(current_stop_verdict(home, control), StopVerdict::Verified(ref current) if current == identity)
    {
        return TermOutcome::StillAlive;
    }
    if !control.kill(identity) {
        return TermOutcome::StillAlive;
    }
    if wait_for_pid_exit(pid, control, timeout, poll).await {
        TermOutcome::Exited { escalated: true }
    } else {
        TermOutcome::StillAlive
    }
}

/// Concrete gateway listener for the readiness TCP probe,
/// resolved from this process's environment exactly as the
/// spawned child resolves it (CLI `concrete_gateway_bind`
/// parity): `None` when the bind is ephemeral (port 0).
fn concrete_gateway_listener() -> Option<std::net::SocketAddr> {
    crate::config::BindConfig::from_env()
        .ok()
        .map(|binds| binds.gateway)
        .filter(|addr| addr.port() != 0)
}

/// Current stop verdict for `home` from disk evidence under `control`.
fn current_stop_verdict(home: &Path, control: &dyn PidControl) -> StopVerdict {
    let record = read_pid_record(&home.join(PID_FILENAME));
    let live = record.as_ref().is_some_and(|r| record_live(r, control));
    let identity = if live {
        record.as_ref().and_then(|r| {
            // Record start-time guard rides along: a settled
            // tuple whose fingerprint disagrees with the record
            // is a recycled pid, never a verified daemon.
            let settled = control.verified_identity(r.pid)?;
            match (r.start_time, settled.start_time) {
                (Some(recorded), Some(current)) if recorded != current => None,
                _ => Some(settled),
            }
        })
    } else {
        None
    };
    stop_guard(record.as_ref(), live, identity.as_ref())
}

fn action_conflict(name: &str, pid: Option<u32>, error: &str, detail: String) -> Response {
    (
        StatusCode::CONFLICT,
        Json(json!({
            "ok": false, "pid": pid, "name": name,
            "error": error, "detail": detail.clone(), "message": detail,
        })),
    )
        .into_response()
}

/// One detached spawn: program + argv + env to set + own log file.
/// Built purely by [`gateway_spawn_plan`]/[`dashboard_restart_plan`]
/// so tests assert construction without spawning anything.
#[derive(Debug, Clone, PartialEq)]
struct SpawnPlan {
    program: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    log_path: PathBuf,
}

/// Environment passed to a spawned daemon: `HERMES_HOME` pinned to the
/// target home, `PORT_GATEWAY`/`PORT_DASHBOARD` passed through from the
/// process env when set (never invented here).
fn gateway_env_pairs(home: &Path) -> Vec<(String, String)> {
    let mut pairs = vec![(
        "HERMES_HOME".to_owned(),
        home.to_string_lossy().into_owned(),
    )];
    for key in ["PORT_GATEWAY", "PORT_DASHBOARD"] {
        if let Ok(value) = std::env::var(key)
            && !value.trim().is_empty()
        {
            pairs.push((key.to_owned(), value));
        }
    }
    pairs
}

/// Detached gateway start plan: `setsid sh -c 'exec "$@"'` so the daemon
/// outlives the dashboard (Python `_spawn_hermes_action` parity),
/// output appended to the own `<home>/logs/gateway.out`.
fn gateway_spawn_plan(exe: &Path, home: &Path, env: Vec<(String, String)>) -> SpawnPlan {
    #[cfg(unix)]
    let (program, args) = (
        "setsid".to_owned(),
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "exec \"$@\"".to_owned(),
            "hermes-agent".to_owned(),
            exe.to_string_lossy().into_owned(),
            "gateway".to_owned(),
        ],
    );
    #[cfg(not(unix))]
    let (program, args) = (
        exe.to_string_lossy().into_owned(),
        vec!["gateway".to_owned()],
    );
    SpawnPlan {
        program,
        args,
        env,
        log_path: home.join("logs").join("gateway.out"),
    }
}

/// Dashboard-restart helper plan: detached `sh` waits for `target_pid`
/// (this daemon) to exit, then execs the same binary with the same env.
/// The PID lock is free by then, so the new instance takes it cleanly.
/// Off Unix there is no wait-for-exit helper, so `target_pid` is unused.
#[cfg_attr(not(unix), allow(unused_variables))]
fn dashboard_restart_plan(
    exe: &Path,
    home: &Path,
    target_pid: u32,
    env: Vec<(String, String)>,
) -> SpawnPlan {
    #[cfg(unix)]
    let (program, args) = (
        "setsid".to_owned(),
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "while kill -0 \"$1\" 2>/dev/null; do sleep 1; done; shift; exec \"$@\"".to_owned(),
            "hermes-dashboard-restart-helper".to_owned(),
            target_pid.to_string(),
            exe.to_string_lossy().into_owned(),
            "gateway".to_owned(),
        ],
    );
    #[cfg(not(unix))]
    let (program, args) = (
        exe.to_string_lossy().into_owned(),
        vec!["gateway".to_owned()],
    );
    SpawnPlan {
        program,
        args,
        env,
        log_path: home.join("logs").join("dashboard-restart.log"),
    }
}

/// Environment for the spawned updater: gateway pairs (HERMES_HOME +
/// PORT_GATEWAY/PORT_DASHBOARD passthrough) plus PORT_TUI_WS
/// passthrough and the action id the receipt pipeline records.
fn update_env_pairs(home: &Path, action_id: &str) -> Vec<(String, String)> {
    let mut pairs = gateway_env_pairs(home);
    if let Ok(value) = std::env::var("PORT_TUI_WS")
        && !value.trim().is_empty()
    {
        pairs.push(("PORT_TUI_WS".to_owned(), value));
    }
    pairs.push((
        hermes_update::selfupdate::ACTION_ID_ENV.to_owned(),
        action_id.to_owned(),
    ));
    pairs
}

/// Detached updater plan: `setsid sh -c 'exec "$@"'` running the
/// hidden `update --background` mode, output appended to the own
/// `<home>/logs/hermes-update.log` (the same file action status
/// tails). Detached so a dashboard restart cannot kill the run.
fn hermes_update_spawn_plan(exe: &Path, home: &Path, env: Vec<(String, String)>) -> SpawnPlan {
    #[cfg(unix)]
    let (program, args) = (
        "setsid".to_owned(),
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "exec \"$@\"".to_owned(),
            "hermes-agent".to_owned(),
            exe.to_string_lossy().into_owned(),
            "update".to_owned(),
            "--background".to_owned(),
        ],
    );
    #[cfg(not(unix))]
    let (program, args) = (
        exe.to_string_lossy().into_owned(),
        vec!["update".to_owned(), "--background".to_owned()],
    );
    SpawnPlan {
        program,
        args,
        env,
        log_path: home.join("logs").join("hermes-update.log"),
    }
}

/// Spawn effect behind [`SpawnPlan`]; production is
/// [`LiveGatewaySpawner`], tests use a recording fake.
trait GatewaySpawner: Send + Sync {
    fn spawn(&self, plan: &SpawnPlan) -> Result<u32, String>;
}

/// Real detached spawner: opens the own log append-mode and execs the
/// plan with stdin detached, stdout/stderr into the log.
struct LiveGatewaySpawner;

impl GatewaySpawner for LiveGatewaySpawner {
    fn spawn(&self, plan: &SpawnPlan) -> Result<u32, String> {
        use std::process::Stdio;
        if let Some(parent) = plan.log_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let log_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&plan.log_path)
            .map_err(|e| format!("open {}: {e}", plan.log_path.display()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| format!("dup log handle {e}"))?;
        let child = std::process::Command::new(&plan.program)
            .args(&plan.args)
            .envs(plan.env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", plan.program))?;
        Ok(child.id())
    }
}

/// Structured core failure shared by the HTTP handlers and action
/// dispatch (status + JSON body value).
#[derive(Debug)]
struct ActionError {
    status: StatusCode,
    value: Value,
}

type CoreResult<T> = Result<T, ActionError>;

fn core_response(result: CoreResult<Value>) -> Response {
    match result {
        Ok(value) => Json(value).into_response(),
        Err(e) => (e.status, Json(e.value)).into_response(),
    }
}

fn conflict_value(name: &str, pid: Option<u32>, error: &str, detail: String) -> Value {
    json!({
        "ok": false, "pid": pid, "name": name,
        "error": error, "detail": detail.clone(), "message": detail,
    })
}

/// Last non-empty line of an own log file, truncated for display (the
/// PID-lock refusal a just-spawned gateway writes to its stderr).
fn last_log_line(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().rev().find(|l| !l.trim().is_empty())?;
    Some(line.trim().chars().take(300).collect())
}

/// Spawn `plan` and wait for real readiness within `budget`:
/// the own post-bind pid record must name THIS spawned pid, live
/// under its starttime guard, with an exactly-verified service
/// cmdline. Process survival alone never reports success. A
/// child that exits immediately (e.g. PID-lock refusal) is an
/// honest 409 carrying the log tail; a live verified record
/// naming a DIFFERENT pid is a concurrent winner (409
/// `already_running`, winner untouched, our child not claimed);
/// a budget with no ready record is a 409 `gateway_start_failed`.
async fn spawn_and_wait_ready(
    name: &str,
    plan: &SpawnPlan,
    home: &Path,
    control: &dyn PidControl,
    spawner: &dyn GatewaySpawner,
    budget: std::time::Duration,
) -> CoreResult<u32> {
    let pid = spawner.spawn(plan).map_err(|detail| ActionError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        value: json!({ "detail": detail.clone(), "error": "api_error", "ok": false, "pid": null, "name": name, "message": detail }),
    })?;
    let listener = concrete_gateway_listener();
    let started = std::time::Instant::now();
    loop {
        if !control.is_live(pid) {
            let tail =
                last_log_line(&plan.log_path).unwrap_or_else(|| "no output captured".to_owned());
            return Err(ActionError {
                status: StatusCode::CONFLICT,
                value: conflict_value(
                    name,
                    Some(pid),
                    "gateway_start_failed",
                    format!(
                        "spawned gateway pid {pid} exited immediately (PID-lock refusal?): {tail}"
                    ),
                ),
            });
        }
        match control.gateway_ready(home, pid, listener) {
            GatewayReady::Ready(ready_pid) => return Ok(ready_pid),
            GatewayReady::Winner(winner_pid) => {
                let tail = last_log_line(&plan.log_path)
                    .unwrap_or_else(|| "no output captured".to_owned());
                return Err(ActionError {
                    status: StatusCode::CONFLICT,
                    value: conflict_value(
                        name,
                        Some(winner_pid),
                        "already_running",
                        format!(
                            "gateway already running (pid {}) for this home; spawned pid {pid} did not publish first and was not claimed: {tail}",
                            winner_pid
                        ),
                    ),
                });
            }
            GatewayReady::NotReady => {}
        }
        if started.elapsed() >= budget {
            let tail =
                last_log_line(&plan.log_path).unwrap_or_else(|| "no output captured".to_owned());
            return Err(ActionError {
                status: StatusCode::CONFLICT,
                value: conflict_value(
                    name,
                    Some(pid),
                    "gateway_start_failed",
                    format!(
                        "spawned gateway pid {pid} did not become ready within {}ms (no live post-bind pid record naming it): {tail}",
                        budget.as_millis()
                    ),
                ),
            });
        }
        tokio::time::sleep(SPAWN_READY_POLL.min(budget - started.elapsed())).await;
    }
}

/// Start core: refuse honestly when the own PID record is live, else
/// spawn `exe` detached for `home` and confirm it survived.
async fn do_start_gateway(
    home: &Path,
    exe: &Path,
    control: &dyn PidControl,
    spawner: &dyn GatewaySpawner,
    grace: std::time::Duration,
) -> CoreResult<Value> {
    if let Some(record) = read_pid_record(&home.join(PID_FILENAME))
        && record_live(&record, control)
    {
        return Err(ActionError {
            status: StatusCode::CONFLICT,
            value: conflict_value(
                "gateway-start",
                Some(record.pid),
                "already_running",
                format!("gateway already running (pid {}) for this home", record.pid),
            ),
        });
    }
    let plan = gateway_spawn_plan(exe, home, gateway_env_pairs(home));
    let pid = spawn_and_wait_ready("gateway-start", &plan, home, control, spawner, grace).await?;
    Ok(json!({ "ok": true, "pid": pid, "name": "gateway-start", "status": "started" }))
}

/// Stop core: signal ONLY a verified recorded pid, then wait up to
/// `timeout` for exit and report the drained/stopped state. A pid
/// still alive after the bound is an honest 409 (never claimed
/// stopped); wrong-cmdline/dead/no-record never signal.
async fn do_stop_gateway(
    home: &Path,
    control: &dyn PidControl,
    timeout: std::time::Duration,
    poll: std::time::Duration,
) -> CoreResult<Value> {
    match current_stop_verdict(home, control) {
        StopVerdict::Verified(identity) => {
            let pid = identity.pid;
            match terminate_and_wait(home, &identity, control, timeout, poll).await {
                TermOutcome::Exited { escalated } => Ok(json!({
                    "ok": true, "pid": pid, "name": "gateway-stop",
                    "stopped": true, "drained": !escalated, "escalated": escalated,
                    "state": "stopped", "status": "stopped",
                })),
                TermOutcome::SignalFailed => Err(ActionError {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    value: json!({
                        "detail": format!("failed to signal gateway pid {pid}"),
                        "error": "api_error", "ok": false, "pid": pid, "name": "gateway-stop",
                    }),
                }),
                TermOutcome::StillAlive => Err(ActionError {
                    status: StatusCode::CONFLICT,
                    value: json!({
                        "ok": false, "pid": pid, "name": "gateway-stop", "stopped": false,
                        "error": "gateway_stop_timeout",
                        "detail": format!("signalled gateway pid {pid} with SIGTERM and SIGKILL escalation but it was still alive; not claiming stopped"),
                        "message": format!("signalled gateway pid {pid} with SIGTERM and SIGKILL escalation but it was still alive; not claiming stopped"),
                    }),
                }),
            }
        }
        StopVerdict::NoRecord => Err(ActionError {
            status: StatusCode::CONFLICT,
            value: conflict_value(
                "gateway-stop",
                None,
                "gateway_not_running",
                "no gateway.pid record for this home; nothing was signalled".to_owned(),
            ),
        }),
        StopVerdict::Dead(pid) => Err(ActionError {
            status: StatusCode::CONFLICT,
            value: conflict_value(
                "gateway-stop",
                Some(pid),
                "gateway_not_running",
                format!("recorded gateway pid {pid} is not alive; nothing was signalled"),
            ),
        }),
        StopVerdict::AliveUnverified(pid) => Err(ActionError {
            status: StatusCode::CONFLICT,
            value: conflict_value(
                "gateway-stop",
                Some(pid),
                "gateway_pid_unverified",
                format!(
                    "recorded pid {pid} is alive but its cmdline is not a hermes-agent; refusing to signal it"
                ),
            ),
        }),
    }
}

/// Restart core: stop (same guards as stop) + bounded wait, then start.
/// An unverified or still-alive pid refuses the whole restart without
/// signalling or spawning; the success value carries the final status.
async fn do_restart_gateway(
    home: &Path,
    exe: &Path,
    control: &dyn PidControl,
    spawner: &dyn GatewaySpawner,
    timeout: std::time::Duration,
    poll: std::time::Duration,
    grace: std::time::Duration,
) -> CoreResult<Value> {
    let mut previous_pid: Option<u32> = None;
    let mut escalated = false;
    match current_stop_verdict(home, control) {
        StopVerdict::Verified(identity) => {
            let pid = identity.pid;
            previous_pid = Some(pid);
            match terminate_and_wait(home, &identity, control, timeout, poll).await {
                TermOutcome::Exited { escalated: esc } => {
                    escalated = esc;
                }
                TermOutcome::SignalFailed => {
                    return Err(ActionError {
                        status: StatusCode::INTERNAL_SERVER_ERROR,
                        value: json!({
                            "detail": format!("failed to signal gateway pid {pid}"),
                            "error": "api_error", "ok": false, "pid": pid, "name": "gateway-restart",
                        }),
                    });
                }
                TermOutcome::StillAlive => {
                    return Err(ActionError {
                        status: StatusCode::CONFLICT,
                        value: conflict_value(
                            "gateway-restart",
                            Some(pid),
                            "gateway_stop_timeout",
                            format!(
                                "signalled gateway pid {pid} with SIGTERM and SIGKILL escalation but it was still alive; refusing to spawn a replacement"
                            ),
                        ),
                    });
                }
            }
        }
        StopVerdict::AliveUnverified(pid) => {
            return Err(ActionError {
                status: StatusCode::CONFLICT,
                value: conflict_value(
                    "gateway-restart",
                    Some(pid),
                    "gateway_pid_unverified",
                    format!(
                        "recorded pid {pid} is alive but its cmdline is not a hermes-agent; refusing to signal or replace it"
                    ),
                ),
            });
        }
        StopVerdict::NoRecord | StopVerdict::Dead(_) => {}
    }
    let plan = gateway_spawn_plan(exe, home, gateway_env_pairs(home));
    let pid = spawn_and_wait_ready("gateway-restart", &plan, home, control, spawner, grace).await?;
    Ok(json!({
        "ok": true, "pid": pid, "name": "gateway-restart",
        "previous_pid": previous_pid, "restarted": previous_pid.is_some(),
        "escalated": escalated,
        "state": "running", "status": "started",
    }))
}

fn current_exe_or_500() -> Result<PathBuf, Response> {
    std::env::current_exe().map_err(|e| server_err(format!("current exe: {e}")))
}

pub async fn get_gateway_status(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let payload = state.status_payload();
    let same_home = home == *state.home();
    // Only the resolved home's own bindings: another profile's
    // runtime state is never borrowed, and platform keys are bare
    // ids (no qualified key ever carries a home path).
    let profile_platforms = state.profile_platforms(&home);
    // Servedness is explicit (served-profile roster), never
    // inferred from binding non-emptiness: a served profile with
    // zero recorded bindings still reports the shared daemon PID.
    let served = same_home || state.is_served_profile(&home);
    let platforms: Map<String, Value> = profile_platforms
        .iter()
        .map(|(name, s)| (name.clone(), json!({ "state": s })))
        .collect();
    let (configured, connected) = crate::state::platform_counts(&profile_platforms);
    let gateway_ok = payload.gateway_running
        && (payload.gateway_state == crate::state::STATE_RUNNING
            || payload.gateway_state == crate::state::STATE_DRAINING);
    let status = if served && gateway_ok && connected == configured {
        "ok"
    } else {
        "degraded"
    };
    // A named profile this daemon serves reports the shared
    // daemon PID; an unserved profile reports only its own
    // recorded PID (0 when none was ever recorded).
    let recorded_pid = if served {
        payload.pid
    } else {
        read_pid_record(&home.join(PID_FILENAME))
            .map(|r| r.pid)
            .unwrap_or(0)
    };
    Json(json!({
        "running": payload.gateway_running && served,
        "pid": recorded_pid,
        "state": payload.gateway_state,
        "gateway_state": payload.gateway_state,
        "gateway_running": payload.gateway_running,
        "gateway_pid": recorded_pid,
        "gateway_platforms": Value::Object(platforms),
        "platforms": profile_platforms,
        "status": status,
        "overall": status,
        "version": payload.version,
        "home": home.display().to_string(),
        "uptime_s": payload.uptime_s,
        "inflight": payload.inflight,
        "active_agents": payload.inflight,
    }))
    .into_response()
}

pub async fn start_gateway(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let exe = match current_exe_or_500() {
        Ok(exe) => exe,
        Err(e) => return e,
    };
    core_response(
        do_start_gateway(
            &home,
            &exe,
            &LivePidControl,
            &LiveGatewaySpawner,
            SPAWN_READY_TIMEOUT,
        )
        .await,
    )
}

pub async fn stop_gateway(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    core_response(
        do_stop_gateway(
            &home,
            &LivePidControl,
            STOP_EXIT_TIMEOUT,
            STOP_POLL_INTERVAL,
        )
        .await,
    )
}

pub async fn restart_gateway(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let exe = match current_exe_or_500() {
        Ok(exe) => exe,
        Err(e) => return e,
    };
    core_response(
        do_restart_gateway(
            &home,
            &exe,
            &LivePidControl,
            &LiveGatewaySpawner,
            STOP_EXIT_TIMEOUT,
            STOP_POLL_INTERVAL,
            SPAWN_READY_TIMEOUT,
        )
        .await,
    )
}

/// Profile names under the daemon root (`default` plus `profiles/*` dirs).
fn profile_names(root: &Path) -> Vec<String> {
    let mut names = vec!["default".to_owned()];
    if let Ok(entries) = std::fs::read_dir(root.join("profiles")) {
        let mut extra: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        extra.sort();
        names.extend(extra);
    }
    names
}

/// Preflight for the (unimplemented) multiplex migration: honest plan
/// shape with the blocker stated, per-profile pid reads from disk.
pub async fn get_gateway_migrate_plan(State(state): State<DashboardState>) -> Response {
    let root = state.home().clone();
    let profiles: Vec<Value> = profile_names(&root)
        .iter()
        .map(|name| {
            let home = if name == "default" {
                root.clone()
            } else {
                root.join("profiles").join(name)
            };
            let pid = read_pid_record(&home.join(PID_FILENAME))
                .filter(record_pid_is_live)
                .map(|r| r.pid);
            json!({ "profile": name, "pid": pid, "service": null })
        })
        .collect();
    Json(json!({
        "already_multiplexed": false,
        "blockers": ["gateway migration is not available in the Rust daemon"],
        "command": "",
        "eligible": false,
        "notices": ["The Rust daemon serves gateway, dashboard and profiles from one process; multiplex migration is not implemented."],
        "profiles": profiles,
    }))
    .into_response()
}

pub async fn migrate_gateway() -> Response {
    action_conflict(
        "gateway-migrate",
        None,
        "not_available_in_rust_daemon",
        "gateway migration is not available in the Rust daemon".to_owned(),
    )
}

pub async fn drain_gateway() -> Response {
    action_conflict(
        "gateway-drain",
        None,
        "not_available_in_rust_daemon",
        "gateway drain control is not available in the Rust daemon".to_owned(),
    )
}

// ---- Hermes update -------------------------------------------------------------

/// Short HEAD sha of the git checkout containing `start`, read from the
/// `.git` files directly (no git dependency); `None` outside a checkout
/// or on any read failure.
fn git_head_sha(start: &Path) -> Option<String> {
    let mut dir: Option<&Path> = Some(start);
    while let Some(current) = dir {
        let git = current.join(".git");
        if git.is_dir() {
            let head = std::fs::read_to_string(git.join("HEAD")).ok()?;
            let head = head.trim();
            if let Some(reference) = head.strip_prefix("ref:") {
                let reference = reference.trim();
                if let Ok(sha) = std::fs::read_to_string(git.join(reference)) {
                    let sha = sha.trim();
                    if !sha.is_empty() {
                        return Some(sha.to_owned());
                    }
                }
                if let Ok(packed) = std::fs::read_to_string(git.join("packed-refs")) {
                    for line in packed.lines() {
                        if let Some((sha, name)) = line.split_once(' ')
                            && name.trim() == reference
                        {
                            return Some(sha.trim().to_owned());
                        }
                    }
                }
                return None;
            }
            return (!head.is_empty()).then(|| head.to_owned());
        }
        dir = current.parent();
    }
    None
}

/// Update directory under the profile home (`<home>/update`).
fn update_home_dir(home: &Path) -> PathBuf {
    home.join("update")
}

/// Lock probe for the update lock without taking it (never creates
/// the lock file: a missing file probes inactive).
fn probe_update_lock(home: &Path) -> hermes_update::lock::LockProbe {
    hermes_update::lock::probe_lock(&update_home_dir(home))
}

/// Latest hermes-update receipt from the own receipt store
/// (`latest.json` first, then the newest finished history entry).
fn read_latest_update_receipt(home: &Path) -> Option<hermes_update::receipt::Receipt> {
    let store = hermes_update::receipt::ReceiptStore::new(update_home_dir(home));
    match store.read_latest() {
        Ok(Some(receipt)) => Some(receipt),
        _ => store.latest_finished().ok().flatten(),
    }
}

/// Dashboard receipt summary (Python `update_receipt.py` summary
/// shape): outcome derived from the receipt phases, shas unknown in
/// the Rust pipeline (versions are tracked, commits are not).
fn receipt_summary_value(receipt: &hermes_update::receipt::Receipt) -> Value {
    json!({
        "outcome": hermes_update::selfupdate::receipt_outcome(receipt),
        "started_at": receipt.started_at,
        "finished_at": receipt.finished_at,
        "action_id": receipt.action_id,
        "pre_sha": Value::Null,
        "post_sha": Value::Null,
        "post_version": if receipt.is_finished() {
            json!(receipt.to_version)
        } else {
            Value::Null
        },
        "fleet_states": [],
        "followups": [],
        "user_action": Value::Null,
    })
}

/// Who owns the running executable, decided before any Git or network
/// work (rule: managed detection first).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UpdateCustody {
    /// A source build or checkout: the Git update path applies.
    Source,
    /// A managed native release; `version` is the selected current one.
    Managed { version: String },
    /// A managed layout whose metadata is unreadable or inconsistent:
    /// reported for repair, never handed to Git.
    Invalid,
    /// The executable path could not be determined.
    Unknown,
}

impl UpdateCustody {
    /// Only a source checkout may replace itself from the dashboard.
    pub(crate) fn allows_apply(&self) -> bool {
        matches!(self, Self::Source)
    }
}

/// Classify the running executable. Reads only the installer's
/// layout and `selection.json`; no network, no Git.
pub(crate) fn update_custody() -> UpdateCustody {
    update_custody_of(std::env::current_exe())
}

fn update_custody_of(exe: std::io::Result<PathBuf>) -> UpdateCustody {
    match exe {
        Ok(exe) => custody_from_probe(hermes_installer::managed::managed_prefix(&exe)),
        Err(_) => UpdateCustody::Unknown,
    }
}

fn custody_from_probe(probe: InstallerResult<Option<PathBuf>>) -> UpdateCustody {
    match probe {
        Ok(None) => UpdateCustody::Source,
        Ok(Some(prefix)) => match hermes_installer::managed::read_selection(&prefix) {
            Ok(Some(selection)) => UpdateCustody::Managed {
                version: selection.current.version,
            },
            Ok(None) | Err(_) => UpdateCustody::Invalid,
        },
        Err(_) => UpdateCustody::Invalid,
    }
}

/// CLI command that updates a managed release.
const MANAGED_UPDATE_COMMAND: &str = "hermes-agent update";
/// CLI command that repairs a damaged managed release.
const MANAGED_REPAIR_COMMAND: &str = "hermes-agent install";
/// Message when the published-release offer could not be fetched.
const UPDATE_SOURCE_UNREACHABLE: &str = "Couldn't reach the update source.";
/// 409 detail for a dashboard update of a managed release.
const MANAGED_UPDATE_REFUSAL: &str =
    "Run hermes-agent update from a terminal for a managed release";
/// 409 detail when the managed release metadata is damaged.
const MANAGED_REPAIR_REFUSAL: &str =
    "The managed release is damaged; run hermes-agent install from a terminal to repair it";
/// 409 detail when the install method cannot be determined.
const UNKNOWN_INSTALL_REFUSAL: &str =
    "Hermes cannot determine how it was installed; run hermes-agent update from a terminal";

/// The 409 for custody that must not self-update from the dashboard,
/// `None` for a source checkout. Never spawns anything: the updater
/// has to stop the service group this daemon belongs to.
fn update_refusal(custody: &UpdateCustody) -> Option<Response> {
    let detail = match custody {
        UpdateCustody::Source => return None,
        UpdateCustody::Managed { .. } => MANAGED_UPDATE_REFUSAL,
        UpdateCustody::Invalid => MANAGED_REPAIR_REFUSAL,
        UpdateCustody::Unknown => UNKNOWN_INSTALL_REFUSAL,
    };
    Some(action_conflict(
        "hermes-update",
        None,
        "update_not_available",
        detail.to_owned(),
    ))
}

/// Response skeleton shared by every install method: every key the
/// dashboard reads, with the version fields still null.
fn update_base_object(
    install_method: &str,
    current_version: &str,
    can_apply: bool,
    update_command: &str,
    held: bool,
    head_sha: Option<String>,
) -> Map<String, Value> {
    let mut obj = Map::new();
    obj.insert("install_method".to_owned(), json!(install_method));
    obj.insert("current_version".to_owned(), json!(current_version));
    obj.insert("can_apply".to_owned(), json!(can_apply));
    obj.insert("update_command".to_owned(), json!(update_command));
    obj.insert("channel".to_owned(), Value::Null);
    obj.insert("branch".to_owned(), Value::Null);
    obj.insert("held".to_owned(), json!(held));
    obj.insert(
        "head_sha".to_owned(),
        head_sha.map(Value::String).unwrap_or(Value::Null),
    );
    obj.insert("checked_at".to_owned(), json!(iso_now()));
    obj.insert("commits".to_owned(), json!([]));
    obj.insert("latest_version".to_owned(), Value::Null);
    obj.insert("source_version".to_owned(), Value::Null);
    obj.insert("behind".to_owned(), Value::Null);
    obj.insert("update_available".to_owned(), json!(false));
    obj.insert("ahead_of_release".to_owned(), Value::Null);
    obj
}

/// Update check for a managed native release, from the published
/// release offer. `behind` stays null (releases have no commit
/// count) and `commits` stays empty. A failed fetch reports null
/// versions and the fixed message only: the transport error carries
/// URLs and is never echoed.
fn native_update_check_value(
    current_version: &str,
    offer: &InstallerResult<ReleaseOffer>,
    held: bool,
) -> Value {
    let mut obj = update_base_object(
        "release",
        current_version,
        false,
        MANAGED_UPDATE_COMMAND,
        held,
        None,
    );
    let message = match offer {
        Ok(offer) => {
            obj.insert("latest_version".to_owned(), json!(offer.version));
            obj.insert("source_version".to_owned(), json!(offer.version));
            match hermes_update::version::cmp_versions(&offer.version, current_version) {
                Ok(std::cmp::Ordering::Greater) => {
                    obj.insert("update_available".to_owned(), json!(true));
                    obj.insert("ahead_of_release".to_owned(), json!(false));
                    format!(
                        "Update available: {}. Run {MANAGED_UPDATE_COMMAND} from a terminal.",
                        offer.version
                    )
                }
                Ok(std::cmp::Ordering::Equal) => {
                    obj.insert("ahead_of_release".to_owned(), json!(false));
                    "You're on the latest version.".to_owned()
                }
                Ok(std::cmp::Ordering::Less) => {
                    obj.insert("ahead_of_release".to_owned(), json!(true));
                    "This build is ahead of the latest release.".to_owned()
                }
                Err(_) => "Couldn't compare the installed and published versions.".to_owned(),
            }
        }
        Err(_) => UPDATE_SOURCE_UNREACHABLE.to_owned(),
    };
    obj.insert("message".to_owned(), json!(message));
    Value::Object(obj)
}

/// Check shape for a managed layout with damaged metadata: no Git, no
/// network, and the repair command in place of an update command.
fn managed_repair_value(current_version: &str, held: bool) -> Value {
    let mut obj = update_base_object(
        "release",
        current_version,
        false,
        MANAGED_REPAIR_COMMAND,
        held,
        None,
    );
    obj.insert(
        "message".to_owned(),
        json!(format!(
            "The managed release is damaged. Run {MANAGED_REPAIR_COMMAND} from a terminal to repair it."
        )),
    );
    Value::Object(obj)
}

/// Check shape when the executable path cannot be determined:
/// availability unknown, nothing offered, nothing replaceable.
fn unknown_install_value(current_version: &str, held: bool) -> Value {
    let mut obj = update_base_object("unknown", current_version, false, "", held, None);
    obj.insert(
        "message".to_owned(),
        json!("Couldn't determine how Hermes was installed."),
    );
    Value::Object(obj)
}

/// Python `UpdateCheckResponse` shape (plus the Rust extras
/// `latest_version`/`head_sha`/`checked_at`/`held`/`commits` the SPA
/// already tolerates). Built from one remote-check result so tests
/// drive it with fixture tags and no network.
fn check_update_value(
    current_version: &str,
    result: &hermes_update::UpdateResult<hermes_update::selfupdate::UpdateCheck>,
    held: bool,
    can_apply: bool,
    head_sha: Option<String>,
) -> Value {
    let update_command = if can_apply { "hermes-agent update" } else { "" };
    let mut obj = update_base_object(
        "git",
        current_version,
        can_apply,
        update_command,
        held,
        head_sha,
    );
    match result {
        Ok(check) => {
            let latest_version = check.latest.as_ref().map(|t| t.version_str());
            obj.insert(
                "latest_version".to_owned(),
                latest_version
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null),
            );
            obj.insert(
                "source_version".to_owned(),
                latest_version
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null),
            );
            obj.insert("behind".to_owned(), json!(check.behind));
            obj.insert("update_available".to_owned(), json!(check.update_available));
            obj.insert("ahead_of_release".to_owned(), json!(check.ahead_of_release));
            let message = if check.update_available {
                if let Some(rollback) = &latest_version {
                    obj.insert("rollback_to".to_owned(), json!(rollback));
                }
                format!(
                    "Update available: checkpoint/{} ({} newer checkpoint tag(s)).",
                    latest_version.as_deref().unwrap_or_default(),
                    check.behind
                )
            } else if check.ahead_of_release {
                "This build is ahead of the latest checkpoint tag.".to_owned()
            } else if check.latest.is_some() {
                "You're on the latest version.".to_owned()
            } else {
                "No checkpoint tags found on the update remote.".to_owned()
            };
            obj.insert("message".to_owned(), json!(message));
        }
        Err(_) => {
            obj.insert("latest_version".to_owned(), Value::Null);
            obj.insert("source_version".to_owned(), Value::Null);
            obj.insert("behind".to_owned(), Value::Null);
            obj.insert("update_available".to_owned(), json!(false));
            obj.insert("ahead_of_release".to_owned(), Value::Null);
            obj.insert(
                "message".to_owned(),
                json!("Couldn't reach the update source."),
            );
        }
    }
    Value::Object(obj)
}

/// Update check: real remote listing (`git ls-remote` of checkpoint
/// tags through the `hermes-update` seam) on a blocking thread.
/// Always HTTP 200 with the Python shape; unreachable sources report
/// `behind: null` plus the couldn't-reach message, never a fake.
pub async fn check_hermes_update(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let current_version = hermes_update::selfupdate::workspace_version();
    let held = probe_update_lock(&home).active;
    // Managed custody is decided before any Git or network work.
    match update_custody() {
        UpdateCustody::Source => {}
        UpdateCustody::Managed { version } => {
            let offer = match hermes_installer::release::native_target() {
                Ok(target) => hermes_installer::release::latest_release(target).await,
                Err(e) => Err(e),
            };
            return Json(native_update_check_value(&version, &offer, held)).into_response();
        }
        UpdateCustody::Invalid => {
            return Json(managed_repair_value(&current_version, held)).into_response();
        }
        UpdateCustody::Unknown => {
            return Json(unknown_install_value(&current_version, held)).into_response();
        }
    }
    let remote = hermes_update::selfupdate::remote_url();
    let exe = std::env::current_exe().unwrap_or_default();
    let can_apply = hermes_update::selfupdate::can_apply(&remote, &exe);
    let mut head_sha: Option<String> = None;
    if let Ok(cwd) = std::env::current_dir() {
        head_sha = git_head_sha(&cwd);
    }
    if head_sha.is_none() {
        head_sha = git_head_sha(Path::new(env!("CARGO_MANIFEST_DIR")));
    }
    let current_for_thread = current_version.clone();
    let remote_for_thread = remote.clone();
    let joined = tokio::task::spawn_blocking(move || {
        hermes_update::selfupdate::check_for_update(
            &current_for_thread,
            &remote_for_thread,
            &hermes_update::gitcustody::CommandGitRunner,
        )
    })
    .await;
    let check_result = match joined {
        Ok(result) => result,
        Err(e) => Err(hermes_update::UpdateError::GitFailed {
            detail: format!("update check task failed: {e}"),
        }),
    };
    Json(check_update_value(
        &current_version,
        &check_result,
        held,
        can_apply,
        head_sha,
    ))
    .into_response()
}

/// Start the tracked `hermes-update` background action (the same
/// dispatch machinery as `gateway-start`): spawns the new binary's
/// hidden `update --background` mode detached, logging to
/// `<home>/logs/hermes-update.log`. Lock contention and an honest
/// not-configured source return the structured 409.
pub async fn update_hermes(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let exe = match current_exe_or_500() {
        Ok(exe) => exe,
        Err(e) => return e,
    };
    // A managed release updates from a terminal, never from inside the
    // service group the updater must stop.
    if let Some(refusal) = update_refusal(&update_custody_of(Ok(exe.clone()))) {
        return refusal;
    }
    let probe = probe_update_lock(&home);
    if probe.active {
        let detail = match probe.holder_pid {
            Some(pid) => format!("hermes-update is already running (pid {pid})"),
            None => "hermes-update is already running".to_owned(),
        };
        return action_conflict("hermes-update", probe.holder_pid, "already_running", detail);
    }
    let remote = hermes_update::selfupdate::remote_url();
    if !hermes_update::selfupdate::can_apply(&remote, &exe) {
        return action_conflict(
            "hermes-update",
            None,
            "update_not_available",
            "Hermes update is not available: no update source or replaceable binary is configured"
                .to_owned(),
        );
    }
    let version = hermes_update::selfupdate::workspace_version();
    dispatch_action_with(
        "hermes-update",
        &home,
        &exe,
        &version,
        std::process::id(),
        &LivePidControl,
        &LiveGatewaySpawner,
    )
    .await
}

/// Cancel core: SIGTERM the verified lock-holder child (identity
/// proven by cmdline before any signal). Refuses honestly when no
/// run holds the lock, when the holder cannot be verified, and once
/// the binary was already replaced (receipt `replace` phase done).
fn cancel_update_core(home: &Path, control: &dyn PidControl) -> CoreResult<Value> {
    let probe = probe_update_lock(home);
    let conflict = |error: &str, detail: String| ActionError {
        status: StatusCode::CONFLICT,
        value: conflict_value("hermes-update", probe.holder_pid, error, detail),
    };
    let Some(pid) = probe.holder_pid.filter(|_| probe.active) else {
        return Err(conflict(
            "no_update_running",
            "no hermes-update run is holding the update lock".to_owned(),
        ));
    };
    if let Some(receipt) = read_latest_update_receipt(home)
        && receipt.phase_results.iter().any(|p| {
            p.name == "replace" && p.status == hermes_update::receipt::PhaseStatus::Succeeded
        })
    {
        return Err(conflict(
            "already_committed",
            "hermes-update already replaced the binary; it cannot be cancelled".to_owned(),
        ));
    }
    let identity = control
        .verified_identity(pid)
        .filter(|identity| identity.is_service(&["update"]));
    let Some(identity) = identity else {
        return Err(conflict(
            "update_pid_unverified",
            format!(
                "update lock holder pid {pid} is not verified as a hermes-agent update process; refusing to signal it"
            ),
        ));
    };
    if !control.terminate(&identity) {
        let detail = format!("failed to signal hermes-update pid {pid}");
        return Err(ActionError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            value: json!({ "detail": detail.clone(), "error": "api_error", "ok": false, "pid": pid, "name": "hermes-update", "message": detail }),
        });
    }
    let pending_exit = control.is_live(pid);
    Ok(json!({
        "ok": true, "cancelled": true, "pending_exit": pending_exit,
        "pid": pid, "name": "hermes-update",
    }))
}

pub async fn cancel_hermes_update(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    core_response(cancel_update_core(&home, &LivePidControl))
}

/// Active-work value (Python shape): the lock holder as the single
/// in-flight item while an update runs, empty otherwise. There is no
/// gateway control-socket work registry in the Rust daemon; the
/// updater is the only work this surface can honestly report.
fn active_work_value(home: &Path, probe: &hermes_update::lock::LockProbe, now: u64) -> Value {
    let Some(pid) = probe.holder_pid.filter(|_| probe.active) else {
        return json!({ "active_work": [], "count": 0 });
    };
    let elapsed_s = probe
        .acquired_at_unix
        .map(|started| now.saturating_sub(started));
    let work_id = tracked_action(home, "hermes-update")
        .map(|tracked| tracked.action_id)
        .or_else(|| read_action_sidecar(home, "hermes-update"));
    json!({
        "active_work": [{
            "kind": "hermes-update",
            "session_key": Value::Null,
            "session_id": Value::Null,
            "profile": Value::Null,
            "title": "Hermes update",
            "model": Value::Null,
            "current_tool": Value::Null,
            "elapsed_s": elapsed_s,
            "waiting_for_user": false,
            "pid": pid,
            "job_id": Value::Null,
            "work_id": work_id,
        }],
        "count": 1,
    })
}

pub async fn update_active_work(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let probe = probe_update_lock(&home);
    Json(active_work_value(&home, &probe, now_unix_s())).into_response()
}

pub async fn update_receipt(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    match read_latest_update_receipt(&home) {
        Some(receipt) => {
            let full = serde_json::to_value(&receipt).unwrap_or(Value::Null);
            let summary = receipt_summary_value(&receipt);
            Json(json!({ "receipt": full, "summary": summary })).into_response()
        }
        None => not_found("No update receipt found (no `hermes update` run recorded)."),
    }
}

// ---- background actions --------------------------------------------------------

/// Named background actions the dashboard can poll, mirroring Python
/// `_ACTION_LOG_FILES` (name -> log file under `<home>/logs`).
fn action_log_file(name: &str) -> Option<&'static str> {
    Some(match name {
        "gateway-restart" => "gateway-restart.log",
        "gateway-start" => "gateway-start.log",
        "gateway-stop" => "gateway-stop.log",
        "gateway-migrate" => "gateway-migrate.log",
        "dashboard-restart" => "dashboard-restart.log",
        "hermes-update" => "hermes-update.log",
        "doctor" => "action-doctor.log",
        "security-audit" => "action-security-audit.log",
        "backup" => "action-backup.log",
        "import" => "action-import.log",
        "checkpoints-prune" => "action-checkpoints-prune.log",
        "skills-install" => "action-skills-install.log",
        "skills-uninstall" => "action-skills-uninstall.log",
        "skills-update" => "action-skills-update.log",
        "curator-run" => "action-curator-run.log",
        "prompt-size" => "action-prompt-size.log",
        "dump" => "action-dump.log",
        "config-migrate" => "action-config-migrate.log",
        "tools-post-setup" => "action-tools-post-setup.log",
        _ => return None,
    })
}

/// Tail of an own action log (last `lines` lines, bounded reads).
fn tail_lines(path: &Path, lines: usize) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let all: Vec<String> = text.lines().map(ToOwned::to_owned).collect();
    let skip = all.len().saturating_sub(lines);
    all.into_iter().skip(skip).collect()
}

/// One tracked dispatched action (Python `_ACTION_PROCS`/`_ACTION_RESULTS`
/// parity): terminal gateway actions record their outcome synchronously;
/// `dashboard-restart` stays `running` until its target pid exits.
#[derive(Debug, Clone, PartialEq)]
struct TrackedAction {
    action_id: String,
    pid: Option<u32>,
    target_pid: Option<u32>,
    status: String,
    exit_code: Option<i32>,
}

static ACTION_REGISTRY: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<String, TrackedAction>>,
> = std::sync::OnceLock::new();

fn action_registry() -> &'static std::sync::Mutex<std::collections::HashMap<String, TrackedAction>>
{
    ACTION_REGISTRY.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn registry_key(home: &Path, name: &str) -> String {
    format!("{}|{name}", home.display())
}

fn record_tracked(home: &Path, name: &str, tracked: TrackedAction) {
    if let Ok(mut guard) = action_registry().lock() {
        guard.insert(registry_key(home, name), tracked);
    }
}

fn tracked_action(home: &Path, name: &str) -> Option<TrackedAction> {
    action_registry()
        .lock()
        .ok()
        .and_then(|guard| guard.get(&registry_key(home, name)).cloned())
}

/// 32-hex action id (Python `secrets.token_hex(16)` parity) from
/// `/dev/urandom`, SHA-256 fallback; never panics.
fn new_action_id() -> String {
    let mut buf = [0u8; 16];
    {
        use std::io::Read as _;
        if let Ok(mut file) = std::fs::File::open("/dev/urandom")
            && file.read_exact(&mut buf).is_ok()
        {
            return buf.iter().map(|b| format!("{b:02x}")).collect();
        }
    }
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    use sha2::Digest as _;
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let material = format!("{}:{}:{n}", now_unix_s(), std::process::id());
    sha2::Sha256::digest(material.as_bytes())
        .iter()
        .take(16)
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Append one line to the own action log (best effort; logging never
/// fails an action that already ran).
fn append_action_log(home: &Path, name: &str, line: &str) {
    use std::io::Write as _;
    let Some(file_name) = action_log_file(name) else {
        return;
    };
    let dir = home.join("logs");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(file_name);
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = file.write_all(format!("{line}\n").as_bytes());
    }
}

/// Python `{name}.action_id` sidecar under the own logs dir.
fn action_sidecar_path(home: &Path, name: &str) -> PathBuf {
    home.join("logs").join(format!("{name}.action_id"))
}

fn write_action_sidecar(home: &Path, name: &str, action_id: &str) {
    let path = action_sidecar_path(home, name);
    let _ = atomic_write(&path, action_id.as_bytes());
}

fn read_action_sidecar(home: &Path, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(action_sidecar_path(home, name)).ok()?;
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Durable dashboard-restart handoff (survives the re-exec, when the
/// in-memory registry is gone): own sidecar JSON + a `hermes-update`
/// receipt whose `dashboard-restart` phase carries the action id.
fn dashboard_restart_handoff_path(home: &Path) -> PathBuf {
    home.join("logs").join("dashboard-restart.handoff.json")
}

fn write_restart_handoff(
    home: &Path,
    action_id: &str,
    target_pid: u32,
    helper_pid: u32,
    version: &str,
) -> Result<(), String> {
    write_action_sidecar(home, "dashboard-restart", action_id);
    let handoff = json!({
        "action_id": action_id,
        "target_pid": target_pid,
        "helper_pid": helper_pid,
        "started_at": iso_now(),
        "status": "running",
    });
    let bytes = serde_json::to_vec(&handoff).map_err(|e| format!("serialize handoff: {e}"))?;
    atomic_write(&dashboard_restart_handoff_path(home), &bytes)
        .map_err(|_| "write restart handoff failed".to_owned())?;
    let update_dir = hermes_update::UpdateDir::new(home.join("update"))
        .map_err(|e| format!("update dir: {e}"))?;
    let mut receipt = hermes_update::receipt::Receipt::begun(version, version, iso_now());
    receipt
        .phase_results
        .push(hermes_update::receipt::PhaseResult {
            name: "dashboard-restart".to_owned(),
            status: hermes_update::receipt::PhaseStatus::Running,
            detail: Some(action_id.to_owned()),
        });
    update_dir
        .receipts()
        .record(&receipt)
        .map_err(|e| format!("record restart receipt: {e}"))?;
    Ok(())
}

fn read_restart_handoff(home: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(dashboard_restart_handoff_path(home)).ok()?;
    serde_json::from_str(&text).ok()
}

/// True when a NEW daemon (a pid other than the restart target)
/// holds a live, exactly-verified gateway pid record — the only
/// evidence that a `dashboard-restart` actually brought a
/// serving daemon back. Target exit alone never finalizes
/// success.
fn new_daemon_ready(home: &Path, control: &dyn PidControl, target_pid: u32) -> bool {
    let Some(record) = read_pid_record(&home.join(PID_FILENAME)) else {
        return false;
    };
    record.pid != target_pid
        && record_live(&record, control)
        && control
            .verified_identity(record.pid)
            .is_some_and(|identity| identity.is_service(&SERVICE_ARGV1))
}

/// Status value for one named action: Python shape
/// `{name, running, exit_code, pid, lines}` plus `{action_id, status}`
/// so pollers can follow `{action_id, status}` to a terminal state.
/// `dashboard-restart` finalizes once its target pid is gone
/// (in-process registry first, durable handoff after a re-exec):
/// `succeeded` only when a new daemon holds a live verified pid
/// record, otherwise `failed`.
fn action_status_value(
    home: &Path,
    name: &str,
    requested_lines: usize,
    control: &dyn PidControl,
) -> Value {
    let file_name = action_log_file(name).unwrap_or("");
    let lines = tail_lines(
        &home.join("logs").join(file_name),
        requested_lines.clamp(1, 2000),
    );
    if let Some(tracked) = tracked_action(home, name) {
        let mut status = tracked.status.clone();
        let mut exit_code = tracked.exit_code;
        let mut running = status == "running";
        if running
            && let Some(target) = tracked.target_pid
            && !control.is_live(target)
        {
            running = false;
            if name == "hermes-update" {
                // The updater's own receipt is the exit evidence:
                // replaced binary -> succeeded/0, anything else
                // (failed phase, cancelled/killed child) -> failed/1.
                let outcome = read_latest_update_receipt(home)
                    .as_ref()
                    .map(hermes_update::selfupdate::receipt_outcome);
                match outcome {
                    Some("success" | "partial") => {
                        status = "succeeded".to_owned();
                        exit_code = Some(0);
                    }
                    _ => {
                        status = "failed".to_owned();
                        exit_code = Some(1);
                    }
                }
            } else if name == "dashboard-restart" {
                // Target exit is necessary but not sufficient:
                // success requires the replacement daemon's live
                // verified pid record.
                if new_daemon_ready(home, control, target) {
                    status = "succeeded".to_owned();
                    exit_code = Some(0);
                } else {
                    status = "failed".to_owned();
                    exit_code = Some(1);
                }
            } else {
                status = "succeeded".to_owned();
                exit_code = Some(0);
            }
            record_tracked(
                home,
                name,
                TrackedAction {
                    status: status.clone(),
                    exit_code,
                    ..tracked.clone()
                },
            );
        }
        let mut value = json!({
            "name": name,
            "running": running,
            "exit_code": exit_code,
            "pid": tracked.pid,
            "lines": lines,
            "action_id": tracked.action_id,
            "status": status,
        });
        enrich_update_status(home, name, &mut value, running);
        return value;
    }
    if name == "dashboard-restart"
        && let Some(handoff) = read_restart_handoff(home)
    {
        let target = handoff.get("target_pid").and_then(Value::as_u64);
        let target_alive = target.is_some_and(|pid| control.is_live(pid as u32));
        let action_id = handoff
            .get("action_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let helper = handoff.get("helper_pid").and_then(Value::as_u64);
        let ready = !target_alive
            && new_daemon_ready(home, control, target.map(|pid| pid as u32).unwrap_or(0));
        return json!({
            "name": name,
            "running": target_alive,
            "exit_code": if target_alive {
                Value::Null
            } else if ready {
                json!(0)
            } else {
                json!(1)
            },
            "pid": helper,
            "lines": lines,
            "action_id": action_id,
            "status": if target_alive {
                "running"
            } else if ready {
                "succeeded"
            } else {
                "failed"
            },
        });
    }
    let mut value = json!({
        "name": name,
        "running": false,
        "exit_code": Value::Null,
        "pid": Value::Null,
        "lines": lines,
        "action_id": read_action_sidecar(home, name),
        "status": "idle",
    });
    enrich_update_status(home, name, &mut value, false);
    value
}

/// Python hermes-update status extras (`waiting_for_idle`,
/// `can_cancel`, receipt summary). No-ops for every other action.
/// `can_cancel` is honest: true only while the updater child runs
/// (the cancel endpoint additionally refuses after the replace).
fn enrich_update_status(home: &Path, name: &str, value: &mut Value, running: bool) {
    if name != "hermes-update" {
        return;
    }
    let summary = read_latest_update_receipt(home)
        .as_ref()
        .map(receipt_summary_value);
    if let Value::Object(map) = value {
        map.insert("waiting_for_idle".to_owned(), json!(false));
        map.insert("can_cancel".to_owned(), json!(running));
        map.insert("cancelling".to_owned(), json!(false));
        map.insert("cancelled".to_owned(), json!(false));
        map.insert("wait_remaining_s".to_owned(), Value::Null);
        map.insert("receipt".to_owned(), summary.unwrap_or(Value::Null));
    }
}

/// `GET /api/actions/{name}/status` — Python shape plus
/// `{action_id, status}`; unknown actions are 404.
pub async fn get_action_status(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
) -> Response {
    if action_log_file(&name).is_none() {
        return not_found(format!("Unknown action: {name}"));
    }
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let raw = uri.query().unwrap_or("");
    let requested: usize = raw
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(k, _)| *k == "lines")
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(200);
    Json(action_status_value(
        &home,
        &name,
        requested,
        &LivePidControl,
    ))
    .into_response()
}

/// Record a finished dispatch outcome (registry + log footer) and
/// shape the response with `{action_id, status}` on top of the core
/// value (Python spawn responses `{ok, pid, name}` stay intact).
fn finish_dispatch(
    home: &Path,
    name: &str,
    action_id: &str,
    result: CoreResult<Value>,
) -> Response {
    match result {
        Ok(mut value) => {
            let pid = value.get("pid").and_then(Value::as_u64).map(|p| p as u32);
            record_tracked(
                home,
                name,
                TrackedAction {
                    action_id: action_id.to_owned(),
                    pid,
                    target_pid: None,
                    status: "succeeded".to_owned(),
                    exit_code: Some(0),
                },
            );
            append_action_log(home, name, &format!("=== {name} completed {action_id} ==="));
            if let Value::Object(map) = &mut value {
                map.insert("action_id".to_owned(), json!(action_id));
                map.insert("status".to_owned(), json!("succeeded"));
            }
            Json(value).into_response()
        }
        Err(e) => {
            let pid = e.value.get("pid").and_then(Value::as_u64).map(|p| p as u32);
            let detail = e
                .value
                .get("detail")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_default();
            record_tracked(
                home,
                name,
                TrackedAction {
                    action_id: action_id.to_owned(),
                    pid,
                    target_pid: None,
                    status: "failed".to_owned(),
                    exit_code: Some(1),
                },
            );
            append_action_log(home, name, &format!("=== {name} completed {action_id} ==="));
            if !detail.is_empty() {
                append_action_log(home, name, &detail);
            }
            let mut value = e.value;
            if let Value::Object(map) = &mut value {
                map.insert("action_id".to_owned(), json!(action_id));
                map.insert("status".to_owned(), json!("failed"));
            }
            (e.status, Json(value)).into_response()
        }
    }
}

/// Dispatch core with injectable process effects (tests pass fakes and
/// a fake `self_pid`; nothing real is signalled or spawned there).
/// `gateway-start/stop/restart` map to the guarded lifecycle cores;
/// `dashboard-restart` spawns the detached wait-and-exec helper,
/// writes the durable handoff marker, then gracefully terminates this
/// process (SIGTERM) so the helper can re-exec it. Named actions with
/// no Rust backend record an honest failed completion (Python refused
/// -action pattern) — their real SPA surfaces are the dedicated
/// `/api/ops/*` endpoints, not this spawn dispatch.
async fn dispatch_action_with(
    name: &str,
    home: &Path,
    exe: &Path,
    version: &str,
    self_pid: u32,
    control: &dyn PidControl,
    spawner: &dyn GatewaySpawner,
) -> Response {
    if action_log_file(name).is_none() {
        return not_found(format!("Unknown action: {name}"));
    }
    let action_id = new_action_id();
    append_action_log(
        home,
        name,
        &format!("\n=== {name} started {} {action_id} ===", iso_now()),
    );
    write_action_sidecar(home, name, &action_id);
    match name {
        "gateway-start" => finish_dispatch(
            home,
            name,
            &action_id,
            do_start_gateway(home, exe, control, spawner, SPAWN_READY_TIMEOUT).await,
        ),
        "gateway-stop" => finish_dispatch(
            home,
            name,
            &action_id,
            do_stop_gateway(home, control, STOP_EXIT_TIMEOUT, STOP_POLL_INTERVAL).await,
        ),
        "gateway-restart" => finish_dispatch(
            home,
            name,
            &action_id,
            do_restart_gateway(
                home,
                exe,
                control,
                spawner,
                STOP_EXIT_TIMEOUT,
                STOP_POLL_INTERVAL,
                SPAWN_READY_TIMEOUT,
            )
            .await,
        ),
        "dashboard-restart" => {
            let plan = dashboard_restart_plan(exe, home, self_pid, gateway_env_pairs(home));
            match spawner.spawn(&plan) {
                Err(detail) => finish_dispatch(
                    home,
                    name,
                    &action_id,
                    Err(ActionError {
                        status: StatusCode::INTERNAL_SERVER_ERROR,
                        value: json!({ "detail": detail.clone(), "error": "api_error", "ok": false, "pid": null, "name": name, "message": detail }),
                    }),
                ),
                Ok(helper_pid) => {
                    // The helper must survive its spawn grace
                    // before this process signals itself away:
                    // terminating the only daemon with a dead
                    // helper would strand the service with no
                    // replacement. (Final success still requires
                    // the new daemon's live pid record — see
                    // `action_status_value` finalization.)
                    tokio::time::sleep(SPAWN_CONFIRM_GRACE).await;
                    if !control.is_live(helper_pid) {
                        let tail = last_log_line(&plan.log_path)
                            .unwrap_or_else(|| "no output captured".to_owned());
                        return finish_dispatch(
                            home,
                            name,
                            &action_id,
                            Err(ActionError {
                                status: StatusCode::CONFLICT,
                                value: conflict_value(
                                    name,
                                    Some(helper_pid),
                                    "dashboard_restart_failed",
                                    format!(
                                        "spawned dashboard-restart helper pid {helper_pid} exited immediately; this process was NOT terminated: {tail}"
                                    ),
                                ),
                            }),
                        );
                    }
                    if let Err(detail) =
                        write_restart_handoff(home, &action_id, self_pid, helper_pid, version)
                    {
                        return finish_dispatch(
                            home,
                            name,
                            &action_id,
                            Err(ActionError {
                                status: StatusCode::INTERNAL_SERVER_ERROR,
                                value: json!({ "detail": detail.clone(), "error": "api_error", "ok": false, "pid": helper_pid, "name": name, "message": detail }),
                            }),
                        );
                    }
                    record_tracked(
                        home,
                        name,
                        TrackedAction {
                            action_id: action_id.clone(),
                            pid: Some(helper_pid),
                            target_pid: Some(self_pid),
                            status: "running".to_owned(),
                            exit_code: None,
                        },
                    );
                    let self_identity = control.verified_identity(self_pid);
                    if !self_identity
                        .as_ref()
                        .is_some_and(|identity| control.terminate(identity))
                    {
                        return finish_dispatch(
                            home,
                            name,
                            &action_id,
                            Err(ActionError {
                                status: StatusCode::INTERNAL_SERVER_ERROR,
                                value: json!({
                                    "detail": format!("failed to signal this process (pid {self_pid}) for dashboard restart"),
                                    "error": "api_error", "ok": false, "pid": helper_pid, "name": name,
                                }),
                            }),
                        );
                    }
                    Json(json!({
                        "ok": true, "pid": helper_pid, "name": name,
                        "action_id": action_id, "status": "running", "target_pid": self_pid,
                    }))
                    .into_response()
                }
            }
        }
        "hermes-update" => {
            // Long-running detached child (dashboard-restart shape):
            // spawn `update --background`, confirm it survives the
            // grace window, track it running with the child as its
            // own target so status polling finalizes from the
            // receipt outcome once the child exits.
            let plan = hermes_update_spawn_plan(exe, home, update_env_pairs(home, &action_id));
            match spawner.spawn(&plan) {
                Err(detail) => finish_dispatch(
                    home,
                    name,
                    &action_id,
                    Err(ActionError {
                        status: StatusCode::INTERNAL_SERVER_ERROR,
                        value: json!({ "detail": detail.clone(), "error": "api_error", "ok": false, "pid": null, "name": name, "message": detail }),
                    }),
                ),
                Ok(child_pid) => {
                    tokio::time::sleep(SPAWN_CONFIRM_GRACE).await;
                    if !control.is_live(child_pid) {
                        let tail = last_log_line(&plan.log_path)
                            .unwrap_or_else(|| "no output captured".to_owned());
                        return finish_dispatch(
                            home,
                            name,
                            &action_id,
                            Err(ActionError {
                                status: StatusCode::CONFLICT,
                                value: conflict_value(
                                    name,
                                    Some(child_pid),
                                    "update_start_failed",
                                    format!(
                                        "spawned hermes-update pid {child_pid} exited immediately: {tail}"
                                    ),
                                ),
                            }),
                        );
                    }
                    record_tracked(
                        home,
                        name,
                        TrackedAction {
                            action_id: action_id.clone(),
                            pid: Some(child_pid),
                            target_pid: Some(child_pid),
                            status: "running".to_owned(),
                            exit_code: None,
                        },
                    );
                    Json(json!({
                        "ok": true, "pid": child_pid, "name": name,
                        "action_id": action_id, "status": "running",
                    }))
                    .into_response()
                }
            }
        }
        _ => {
            let detail = format!("action '{name}' is not available in the Rust daemon");
            finish_dispatch(
                home,
                name,
                &action_id,
                Err(ActionError {
                    status: StatusCode::CONFLICT,
                    value: conflict_value(name, None, "not_available_in_rust_daemon", detail),
                }),
            )
        }
    }
}

/// `POST /api/actions/{name}/dispatch` — spawn-style dispatch returning
/// `{ok, pid, name, action_id, status}`; poll
/// `GET /api/actions/{name}/status` for the terminal state.
pub async fn dispatch_action(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let exe = match current_exe_or_500() {
        Ok(exe) => exe,
        Err(e) => return e,
    };
    let version = state.status_payload().version;
    dispatch_action_with(
        &name,
        &home,
        &exe,
        &version,
        std::process::id(),
        &LivePidControl,
        &LiveGatewaySpawner,
    )
    .await
}

// ---- delegation routing + records ----------------------------------------------
//
// Routing reads/writes the own config `delegation` section (Python
// `web_routers/delegation.py` shapes). The Rust daemon ships exactly one
// backend (`default`, builtin); selecting any other backend fails with
// 400 the way Python refuses an unregistered backend. Records are read
// from the own `cron.db` via `hermes-cron::CronStore::list_delegations`.

const DEFAULT_BACKEND: &str = "default";

/// `delegation` section of the own config (empty object when absent).
fn delegation_section(config: &Value) -> Value {
    config
        .get("delegation")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}))
}

/// Model-route options as stored, with `api_key` reduced to a preview.
fn redacted_options(value: Option<&Value>) -> Value {
    match value.and_then(Value::as_array) {
        Some(items) => Value::Array(
            items
                .iter()
                .map(|item| {
                    let mut row = item.clone();
                    let key = row
                        .get("api_key")
                        .and_then(Value::as_str)
                        .filter(|k| !k.is_empty())
                        .map(ToOwned::to_owned);
                    if let (Some(key), Value::Object(map)) = (key, &mut row) {
                        map.insert(
                            "api_key".to_owned(),
                            json!(hermes_security::mask_token(&key)),
                        );
                    }
                    row
                })
                .collect(),
        ),
        None => json!([]),
    }
}

pub async fn get_delegation_routing(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let config = match read_config_file(&home) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let delegation = delegation_section(&config);
    let configured = delegation
        .get("backend")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(DEFAULT_BACKEND)
        .to_owned();
    let blocked_reason = if configured == DEFAULT_BACKEND {
        Value::Null
    } else {
        json!(format!(
            "delegation backend '{configured}' is not available in the Rust daemon"
        ))
    };
    let blocks = delegation
        .get("backends")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let model_map = blocks
        .get("model_map")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let profile_routes = blocks
        .get("profile_routes")
        .cloned()
        .unwrap_or_else(|| json!({}));
    Json(json!({
        "configured": configured,
        "blocked_reason": blocked_reason,
        "backends": [{ "name": DEFAULT_BACKEND, "builtin": true }],
        "model_map": {
            "options": redacted_options(model_map.get("options")),
            "default": model_map.get("default").cloned().unwrap_or(Value::Null),
        },
        "profile_routes": {
            "profiles": profile_routes.get("profiles").cloned().unwrap_or_else(|| json!([])),
            "default": profile_routes.get("default").cloned().unwrap_or(Value::Null),
        },
        "profiles": profile_names(state.home()),
    }))
    .into_response()
}

/// Ensure `config.delegation.backends.<backend>` exists as an object and
/// return a mutable handle to it (own config only).
fn delegation_backend_block<'a>(config: &'a mut Value, backend: &str) -> ApiResult<&'a mut Value> {
    let root = match config {
        Value::Object(map) => map,
        _ => return Err(server_err("config.yaml root is not an object")),
    };
    let delegation = root
        .entry("delegation".to_owned())
        .or_insert_with(|| json!({}));
    if !delegation.is_object() {
        *delegation = json!({});
    }
    let blocks = delegation
        .as_object_mut()
        .expect("delegation object checked above")
        .entry("backends".to_owned())
        .or_insert_with(|| json!({}));
    if !blocks.is_object() {
        *blocks = json!({});
    }
    let block = blocks
        .as_object_mut()
        .expect("backends object checked above")
        .entry(backend.to_owned())
        .or_insert_with(|| json!({}));
    if !block.is_object() {
        *block = json!({});
    }
    Ok(block)
}

pub async fn select_delegation_backend(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let Some(raw) = str_field(&body, "backend") else {
        return bad("missing backend");
    };
    let name = raw.trim().to_lowercase();
    let name = if name.is_empty() {
        DEFAULT_BACKEND.to_owned()
    } else {
        name
    };
    if name != DEFAULT_BACKEND {
        return bad(format!("unknown delegation backend: {name}"));
    }
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(v) => v,
        Err(e) => return e,
    };
    {
        let root = match &mut config {
            Value::Object(map) => map,
            _ => return server_err("config.yaml root is not an object"),
        };
        let delegation = root
            .entry("delegation".to_owned())
            .or_insert_with(|| json!({}));
        if !delegation.is_object() {
            *delegation = json!({});
        }
        delegation
            .as_object_mut()
            .expect("delegation object checked above")
            .insert("backend".to_owned(), json!(name.clone()));
    }
    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    Json(json!({ "ok": true, "backend": name })).into_response()
}

/// Whether a stored api_key value is a redacted preview (never a real
/// key): previews carry the bullet mask produced by `mask_token`.
fn is_redacted_preview(value: &str) -> bool {
    value.contains('•')
}

/// Replace `delegation.backends.model_map` after validating every route
/// (mirrors the Python essentials: name/description/model/provider-or-url
/// required, names unique, default must be listed).
pub async fn save_delegation_model_map(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let Some(options) = body.get("options").and_then(Value::as_array) else {
        return bad("missing options");
    };
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let stored_block = delegation_section(&config)
        .pointer("/backends/model_map/options")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let stored_by_name: BTreeMap<String, Value> = stored_block
        .iter()
        .filter_map(|item| {
            item.get("name")
                .and_then(Value::as_str)
                .map(|n| (n.to_owned(), item.clone()))
        })
        .collect();
    let mut cleaned: Vec<Value> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for (index, entry) in options.iter().enumerate() {
        let label = format!("Route {}", index + 1);
        let text = |key: &str| -> String {
            entry
                .get(key)
                .and_then(Value::as_str)
                .map(|s| s.trim().to_owned())
                .unwrap_or_default()
        };
        let name = text("name");
        if name.is_empty() {
            return bad(format!("{label} needs a name."));
        }
        if text("description").is_empty() {
            return bad(format!(
                "'{name}' needs a description: it is what the agent reads to choose it."
            ));
        }
        if text("model").is_empty() {
            return bad(format!("'{name}' needs a model."));
        }
        if text("provider").is_empty() && text("base_url").is_empty() {
            return bad(format!("'{name}' needs a provider."));
        }
        if names.contains(&name) {
            return bad(format!(
                "Two routes are named '{name}'; route names must be unique."
            ));
        }
        names.push(name.clone());
        let mut row = Map::new();
        for key in [
            "name",
            "description",
            "provider",
            "model",
            "base_url",
            "api_mode",
        ] {
            let value = text(key);
            if !value.is_empty() {
                row.insert(key.to_owned(), json!(value));
            }
        }
        for key in ["reasoning_effort", "service_tier"] {
            let value = text(key);
            if !value.is_empty() {
                row.insert(key.to_owned(), json!(value));
            }
        }
        if let Some(fallbacks) = entry.get("fallback_providers").filter(|v| v.is_array()) {
            row.insert("fallback_providers".to_owned(), fallbacks.clone());
        }
        // Keys the editor never touches round-trip as stored/sent.
        if let Value::Object(sent) = entry {
            let stored = stored_by_name.get(&name).cloned().unwrap_or(Value::Null);
            for (key, value) in sent {
                if row.contains_key(key) || key == "api_key" || key == "original_name" {
                    continue;
                }
                if !matches!(value, Value::Null) && stored.get(key) == Some(value) {
                    row.insert(key.clone(), value.clone());
                }
            }
        }
        let sent_key = entry.get("api_key").and_then(Value::as_str).unwrap_or("");
        let effective_key = if is_redacted_preview(sent_key) {
            stored_by_name
                .get(&name)
                .and_then(|row| row.get("api_key"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        } else {
            sent_key.trim().to_owned()
        };
        if !effective_key.is_empty() {
            row.insert("api_key".to_owned(), json!(effective_key));
        }
        cleaned.push(Value::Object(row));
    }
    let default = str_field(&body, "default")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(default) = default
        && !names.iter().any(|n| n == default)
    {
        return bad(format!("Default route '{default}' is not in the list."));
    }
    let block = match delegation_backend_block(&mut config, "model_map") {
        Ok(block) => block,
        Err(e) => return e,
    };
    let mut new_block = json!({ "options": cleaned });
    if let Some(default) = default {
        new_block["default"] = json!(default);
    }
    *block = new_block;
    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    let saved = delegation_section(&config)
        .pointer("/backends/model_map")
        .cloned()
        .unwrap_or_else(|| json!({}));
    Json(json!({
        "ok": true,
        "model_map": {
            "options": redacted_options(saved.get("options")),
            "default": saved.get("default").cloned().unwrap_or(Value::Null),
        },
    }))
    .into_response()
}

/// Replace `delegation.backends.profile_routes` (every named profile must
/// exist under the own root; default must be listed).
pub async fn save_delegation_profile_routes(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let Some(entries) = body.get("profiles").and_then(Value::as_array) else {
        return bad("missing profiles");
    };
    let known = profile_names(state.home());
    let mut cleaned: Vec<Value> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    for entry in entries {
        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if name.is_empty() {
            return bad("A profile route needs a profile name.");
        }
        if !known.iter().any(|k| k == name) {
            return bad(format!("Profile '{name}' does not exist."));
        }
        if names.iter().any(|n| n == name) {
            return bad(format!("Profile '{name}' is listed twice."));
        }
        names.push(name.to_owned());
        let mut row = json!({ "name": name });
        if let Some(description) = entry
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            row["description"] = json!(description);
        }
        cleaned.push(row);
    }
    let default = str_field(&body, "default")
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(default) = default
        && !names.iter().any(|n| n == default)
    {
        return bad(format!("Default profile '{default}' is not in the list."));
    }
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let block = match delegation_backend_block(&mut config, "profile_routes") {
        Ok(block) => block,
        Err(e) => return e,
    };
    let mut new_block = json!({ "profiles": cleaned });
    if let Some(default) = default {
        new_block["default"] = json!(default);
    }
    *block = new_block.clone();
    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    Json(json!({
        "ok": true,
        "profile_routes": {
            "profiles": new_block["profiles"],
            "default": new_block.get("default").cloned().unwrap_or(Value::Null),
        },
    }))
    .into_response()
}

fn delegation_json(record: &hermes_cron::DelegationRecord) -> Value {
    json!({
        "id": record.id,
        "prompt": record.prompt,
        "parent_session": record.parent_session,
        "state": record.state.as_str(),
        "result_text": record.result_text,
        "error": record.error,
        "created_ts": record.created_ts,
        "started_ts": record.started_ts,
        "finished_ts": record.finished_ts,
    })
}

/// Delegation records from the own `cron.db` (empty when absent).
pub async fn list_delegations(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let records = hermes_cron::CronReader::open(&home.join("cron.db"))
        .and_then(|reader| reader.list_delegations());
    match records {
        Ok(records) => {
            let delegations: Vec<Value> = records.iter().map(delegation_json).collect();
            Json(json!({ "delegations": delegations })).into_response()
        }
        Err(e) => server_err(format!("list delegations: {e}")),
    }
}

pub async fn get_delegation(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(id): AxPath<String>,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let records = hermes_cron::CronReader::open(&home.join("cron.db"))
        .and_then(|reader| reader.get_delegation(&id));
    match records {
        Ok(Some(record)) => Json(delegation_json(&record)).into_response(),
        Ok(None) => not_found("no such delegation"),
        Err(e) => server_err(format!("get delegation: {e}")),
    }
}

// ---- peer + gateway-connections: structured refusals ---------------------------

/// The peer surface forwards to a gateway api_server behind peer-pass
/// auth, which the Rust daemon does not implement. Never fake-forward.
pub async fn peer_unavailable() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": "not_found",
            "detail": "peer route is not available in the Rust daemon",
        })),
    )
        .into_response()
}

/// The saved-gateways registry (Desktop connections) is not mirrored in
/// the Rust daemon; structured 404 rather than an invented store.
pub async fn gateway_connections_unavailable() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": "not_found",
            "detail": "gateway-connections registry is not available in the Rust daemon",
        })),
    )
        .into_response()
}

// ---- route registration ---------------------------------------------------------

/// All P7 dashboard routes (integrator: declare the module and merge).
pub fn routes() -> axum::Router<crate::dashboard_api::DashboardState> {
    use axum::routing::{get, post, put};
    axum::Router::new()
        // Webhooks (static `deliveries` before the `{name}` captures).
        .route("/api/webhooks", get(list_webhooks).post(create_webhook))
        .route("/api/webhooks/deliveries", get(list_webhook_deliveries))
        .route("/api/webhooks/enable", post(enable_webhooks))
        .route(
            "/api/webhooks/{name}",
            axum::routing::delete(delete_webhook),
        )
        .route("/api/webhooks/{name}/enabled", put(set_webhook_enabled))
        .route(
            "/api/webhooks/{name}/deliveries",
            get(list_one_webhook_deliveries),
        )
        .route("/api/webhooks/{name}/test", post(test_webhook))
        // Gateway lifecycle.
        .route("/api/gateway/status", get(get_gateway_status))
        .route("/api/gateway/start", post(start_gateway))
        .route("/api/gateway/stop", post(stop_gateway))
        .route("/api/gateway/restart", post(restart_gateway))
        .route("/api/gateway/migrate/plan", get(get_gateway_migrate_plan))
        .route("/api/gateway/migrate", post(migrate_gateway))
        .route("/api/gateway/drain", post(drain_gateway))
        // Hermes update.
        .route("/api/hermes/update/check", get(check_hermes_update))
        .route("/api/hermes/update", post(update_hermes))
        .route("/api/hermes/update/cancel", post(cancel_hermes_update))
        .route("/api/hermes/update/active-work", get(update_active_work))
        .route("/api/hermes/update/receipt", get(update_receipt))
        // Background actions.
        .route("/api/actions/{name}/status", get(get_action_status))
        .route("/api/actions/{name}/dispatch", post(dispatch_action))
        // Delegation routing + records.
        .route("/api/delegation/routing", get(get_delegation_routing))
        .route("/api/delegation/backend", put(select_delegation_backend))
        .route(
            "/api/delegation/backends/model_map",
            put(save_delegation_model_map),
        )
        .route(
            "/api/delegation/backends/profile_routes",
            put(save_delegation_profile_routes),
        )
        .route("/api/delegations", get(list_delegations))
        .route("/api/delegations/{id}", get(get_delegation))
        // Structured refusals (see unresolved list in the task report).
        .route(
            "/api/peer/{*path}",
            get(peer_unavailable)
                .post(peer_unavailable)
                .put(peer_unavailable)
                .patch(peer_unavailable)
                .delete(peer_unavailable),
        )
        .route(
            "/api/gateway-connections",
            get(gateway_connections_unavailable).post(gateway_connections_unavailable),
        )
        .route(
            "/api/gateway-connections/launch-mode",
            post(gateway_connections_unavailable),
        )
        .route(
            "/api/gateway-connections/last-used",
            post(gateway_connections_unavailable),
        )
        .route(
            "/api/gateway-connections/{connection_id}/primary",
            post(gateway_connections_unavailable),
        )
        .route(
            "/api/gateway-connections/{connection_id}/test",
            post(gateway_connections_unavailable),
        )
        .route(
            "/api/gateway-connections/{connection_id}",
            axum::routing::delete(gateway_connections_unavailable),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(crate::state::RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_json(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    fn uri(path: &str) -> axum::http::Uri {
        path.parse().expect("uri")
    }

    fn seed_webhook_enabled(home: &Path) {
        let _lock = hermes_config::ConfigWriteLock::acquire(home).expect("seed config lock");
        write_config_file_locked(
            home,
            &json!({ "platforms": { "webhook": { "enabled": true } } }),
        )
        .expect("seed config");
    }

    fn dead_pid() -> u32 {
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let pid = child.id();
        let _ = child.wait();
        pid
    }

    fn write_pid_record(home: &Path, pid: u32) {
        let record = PidRecord {
            pid,
            kind: "hermes-agent".to_owned(),
            start_time: None,
            hermes_home: home.display().to_string(),
            argv: Vec::new(),
        };
        std::fs::write(
            home.join(PID_FILENAME),
            serde_json::to_string(&record).expect("serialize record"),
        )
        .expect("write pid record");
    }

    #[tokio::test]
    async fn webhook_create_list_toggle_delete_roundtrips() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // Disabled platform refuses creation (Python parity).
        let (status, _) = body_json(
            create_webhook(
                State(state.clone()),
                uri("/api/webhooks"),
                Json(json!({ "name": "ci" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        seed_webhook_enabled(dir.path());
        let (status, created) = body_json(
            create_webhook(
                State(state.clone()),
                uri("/api/webhooks"),
                Json(json!({
                    "name": "CI Hook",
                    "events": ["push", " release "],
                    "secret": "s3cr3t-value",
                })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(created["name"], "ci-hook");
        assert_eq!(created["secret"], "s3cr3t-value");
        assert_eq!(created["signature"], "generic");
        let (status, listed) =
            body_json(list_webhooks(State(state.clone()), uri("/api/webhooks")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(listed["enabled"], true);
        let subs = listed["subscriptions"].as_array().expect("subscriptions");
        assert_eq!(subs.len(), 1);
        assert_eq!(subs[0]["secret_set"], true);
        assert!(
            subs[0].get("secret").is_none(),
            "list must never surface the secret"
        );
        assert_eq!(subs[0]["events"], json!(["push", "release"]));
        let (status, toggled) = body_json(
            set_webhook_enabled(
                State(state.clone()),
                uri("/api/webhooks/ci-hook/enabled"),
                AxPath("ci-hook".to_owned()),
                Json(json!({ "enabled": false })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(toggled["enabled"], false);
        let (_, listed) =
            body_json(list_webhooks(State(state.clone()), uri("/api/webhooks")).await).await;
        assert_eq!(listed["subscriptions"][0]["enabled"], false);
        let (status, _) = body_json(
            delete_webhook(
                State(state.clone()),
                uri("/api/webhooks/ci-hook"),
                AxPath("ci-hook".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, _) = body_json(
            delete_webhook(
                State(state.clone()),
                uri("/api/webhooks/ci-hook"),
                AxPath("ci-hook".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn webhook_malformed_input_is_400_never_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        seed_webhook_enabled(dir.path());
        for body in [
            json!({}),
            json!({ "name": "!!bad" }),
            json!({ "name": "-leading-hyphen" }),
            json!({ "name": "ok-name", "deliver_only": true, "deliver": "log" }),
        ] {
            let (status, _) = body_json(
                create_webhook(State(state.clone()), uri("/api/webhooks"), Json(body)).await,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
        }
        let (status, _) = body_json(
            set_webhook_enabled(
                State(state.clone()),
                uri("/api/webhooks/x/enabled"),
                AxPath("x".to_owned()),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn webhook_enable_writes_own_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (status, body) =
            body_json(enable_webhooks(State(state.clone()), uri("/api/webhooks/enable")).await)
                .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["platform"], "webhook");
        assert_eq!(body["enabled"], true);
        assert_eq!(body["needs_restart"], true);
        assert!(webhook_platform_enabled(dir.path()));
    }

    #[tokio::test]
    async fn webhook_test_posts_signed_and_records_delivery() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        seed_webhook_enabled(dir.path());
        std::fs::write(dir.path().join(".env"), "WH_SECRET=test-secret-value\n").expect("seed env");
        type CapturedRequest = (Vec<(String, String)>, String);
        let captured: Arc<Mutex<Vec<CapturedRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&captured);
        let app = axum::Router::new().route(
            "/hook",
            axum::routing::post(move |headers: axum::http::HeaderMap, body: String| {
                let sink = Arc::clone(&sink);
                async move {
                    let pairs: Vec<(String, String)> = headers
                        .iter()
                        .map(|(k, v)| (k.as_str().to_owned(), v.to_str().unwrap_or("").to_owned()))
                        .collect();
                    sink.lock().expect("capture lock").push((pairs, body));
                    StatusCode::OK
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let target = format!("http://{addr}/hook");
        let (status, created) = body_json(
            create_webhook(
                State(state.clone()),
                uri("/api/webhooks"),
                Json(json!({
                    "name": "deploy",
                    "url": target,
                    "secret_env": "WH_SECRET",
                    "stored-secret-ignored": true,
                })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "create: {created}");
        let (status, outcome) = body_json(
            test_webhook(
                State(state.clone()),
                uri("/api/webhooks/deploy/test"),
                AxPath("deploy".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(outcome["ok"], true, "outcome: {outcome}");
        assert_eq!(outcome["status"], 200);
        assert_eq!(outcome["delivery_recorded"], true);
        let (timestamp, signature, body) = {
            let captured = captured.lock().expect("capture lock");
            assert_eq!(captured.len(), 1);
            let (headers, body) = &captured[0];
            let header = |name: &str| {
                headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(name))
                    .map(|(_, v)| v.clone())
            };
            (
                header("x-webhook-timestamp").expect("timestamp header"),
                header("x-webhook-signature-v2").expect("signature header"),
                body.clone(),
            )
        };
        use hmac::{KeyInit as _, Mac as _};
        type HmacSha256 = hmac::Hmac<sha2::Sha256>;
        let mut mac = HmacSha256::new_from_slice(b"test-secret-value").expect("hmac key");
        mac.update(format!("{timestamp}.{body}").as_bytes());
        let expected: String = mac
            .finalize()
            .into_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(signature, expected);
        assert!(body.contains("\"event_type\": \"test\""), "body: {body}");
        let (_, deliveries) = body_json(
            list_webhook_deliveries(State(state.clone()), uri("/api/webhooks/deliveries")).await,
        )
        .await;
        let rows = deliveries["deliveries"].as_array().expect("deliveries");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["webhook"], "deploy");
        assert_eq!(rows[0]["ok"], true);
        server.abort();
    }

    #[tokio::test]
    async fn webhook_deliveries_tail_filters_by_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        std::fs::write(
            deliveries_path(dir.path()),
            "{\"webhook\":\"a\",\"ok\":true,\"status\":200,\"at\":\"2026-01-01T00:00:00Z\"}\n\
             not-json\n\
             {\"webhook\":\"b\",\"ok\":false,\"status\":null,\"at\":\"2026-01-01T00:01:00Z\"}\n",
        )
        .expect("seed deliveries");
        let (_, all) = body_json(
            list_webhook_deliveries(State(state.clone()), uri("/api/webhooks/deliveries")).await,
        )
        .await;
        assert_eq!(all["deliveries"].as_array().expect("rows").len(), 2);
        let (_, filtered) = body_json(
            list_one_webhook_deliveries(
                State(state.clone()),
                uri("/api/webhooks/a/deliveries"),
                AxPath("a".to_owned()),
            )
            .await,
        )
        .await;
        let rows = filtered["deliveries"].as_array().expect("rows");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["webhook"], "a");
    }

    #[tokio::test]
    async fn gateway_status_shape_mirrors_runtime_rollup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        state.set_gateway_state(crate::state::STATE_RUNNING);
        state.set_platform_state("telegram", "running");
        let (status, body) =
            body_json(get_gateway_status(State(state.clone()), uri("/api/gateway/status")).await)
                .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["running"], true);
        assert_eq!(body["pid"], 4242);
        assert_eq!(body["gateway_pid"], 4242);
        assert_eq!(body["state"], "running");
        assert_eq!(body["gateway_platforms"]["telegram"]["state"], "running");
        assert_eq!(body["overall"], "ok");
    }

    #[tokio::test]
    async fn status_profiles() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("profiles").join("work");
        std::fs::create_dir_all(&work).expect("work home");
        std::fs::write(
            dir.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=default-token-for-test\n",
        )
        .expect("default env");
        std::fs::write(
            work.join(".env"),
            "TELEGRAM_BOT_TOKEN=work-token-for-test\n",
        )
        .expect("work env");
        let state = test_state(dir.path());
        state.set_gateway_state(crate::state::STATE_RUNNING);
        state.set_platform_state("telegram", "running");
        state.set_profile_platform(&work, "telegram", "closed");

        // Default profile: only its own running binding, daemon PID.
        let (status, body) =
            body_json(get_gateway_status(State(state.clone()), uri("/api/gateway/status")).await)
                .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["platforms"], json!({ "telegram": "running" }));
        assert_eq!(body["gateway_platforms"]["telegram"]["state"], "running");
        assert_eq!(body["pid"], 4242);
        assert_eq!(body["overall"], "ok");

        // Named profile served by the same daemon: only its own
        // closed binding, still the shared daemon PID.
        let (status, body) = body_json(
            get_gateway_status(
                State(state.clone()),
                uri("/api/gateway/status?profile=work"),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["platforms"], json!({ "telegram": "closed" }));
        assert_eq!(body["gateway_platforms"]["telegram"]["state"], "closed");
        assert_eq!(body["pid"], 4242);
        assert_eq!(body["gateway_pid"], 4242);
        assert_eq!(body["running"], true);
        assert_eq!(body["overall"], "degraded");

        // A profile this daemon does not serve borrows nothing: no
        // platforms, no daemon PID, not running.
        let (status, body) = body_json(
            get_gateway_status(
                State(state.clone()),
                uri("/api/gateway/status?profile=other"),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["platforms"], json!({}));
        assert_eq!(body["gateway_platforms"], json!({}));
        assert_ne!(body["pid"], 4242);
        assert_eq!(body["running"], false);

        // Messaging platforms filter by the same resolved home:
        // a configured adapter reads running only for the profile
        // whose adapter actually started.
        let (_, default_rows) = body_json(
            crate::dashboard_api_messaging::get_messaging_platforms(
                State(state.clone()),
                uri("/api/messaging/platforms"),
            )
            .await,
        )
        .await;
        let telegram = default_rows["platforms"]
            .as_array()
            .expect("rows")
            .iter()
            .find(|row| row["id"] == "telegram")
            .expect("telegram row");
        assert_eq!(telegram["configured"], true);
        assert_eq!(telegram["state"], "running");

        let (_, work_rows) = body_json(
            crate::dashboard_api_messaging::get_messaging_platforms(
                State(state.clone()),
                uri("/api/messaging/platforms?profile=work"),
            )
            .await,
        )
        .await;
        let telegram = work_rows["platforms"]
            .as_array()
            .expect("rows")
            .iter()
            .find(|row| row["id"] == "telegram")
            .expect("telegram row");
        assert_eq!(telegram["configured"], true);
        assert_eq!(telegram["state"], "closed");
    }

    #[tokio::test]
    async fn status_served_profile_without_bindings_reports_shared_pid() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("profiles").join("work");
        std::fs::create_dir_all(&work).expect("work home");
        let state = test_state(dir.path());
        state.set_gateway_state(crate::state::STATE_RUNNING);
        state.set_platform_state("telegram", "running");
        // Served (explicitly registered) but zero platform
        // bindings recorded: servedness is never inferred from
        // binding non-emptiness, so the shared daemon PID and
        // running=true still hold with empty platforms.
        state.mark_served_profile(&work);

        let (status, body) = body_json(
            get_gateway_status(
                State(state.clone()),
                uri("/api/gateway/status?profile=work"),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["platforms"], json!({}));
        assert_eq!(body["gateway_platforms"], json!({}));
        assert_eq!(body["pid"], 4242);
        assert_eq!(body["gateway_pid"], 4242);
        assert_eq!(body["running"], true);
        assert_eq!(body["overall"], "ok");
    }

    #[tokio::test]
    async fn status_redaction() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("profiles").join("work");
        std::fs::create_dir_all(&work).expect("work home");
        let secrets = [
            "sekrit-token-987654321",
            "https://hooks.example.invalid/sekrit-webhook-path",
            "chat-id-88001122",
            "sender-user-44556677",
        ];
        std::fs::write(
            work.join(".env"),
            format!(
                "TELEGRAM_BOT_TOKEN={}\nSLACK_BOT_TOKEN={}\n",
                secrets[0], secrets[1]
            ),
        )
        .expect("work env");
        std::fs::write(
            work.join("config.yaml"),
            format!(
                "platforms:\n  telegram:\n    home_channel:\n      chat_id: \"{}\"\n      sender: \"{}\"\n",
                secrets[2], secrets[3]
            ),
        )
        .expect("work config");
        std::fs::write(
            dir.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=default-sekrit-token-111\n",
        )
        .expect("default env");
        let state = test_state(dir.path());
        state.set_gateway_state(crate::state::STATE_RUNNING);
        state.set_platform_state("telegram", "running");
        state.set_profile_platform(&work, "telegram", "closed");

        let (_, gateway) = body_json(
            get_gateway_status(
                State(state.clone()),
                uri("/api/gateway/status?profile=work"),
            )
            .await,
        )
        .await;
        let (_, messaging) = body_json(
            crate::dashboard_api_messaging::get_messaging_platforms(
                State(state.clone()),
                uri("/api/messaging/platforms?profile=work"),
            )
            .await,
        )
        .await;
        // Status surface: no token, URL, chat id or sender id, and
        // nothing from the default profile's bindings or env.
        let rendered = gateway.to_string();
        for secret in secrets {
            assert!(!rendered.contains(secret), "gateway status leaks {secret}");
        }
        assert!(!rendered.contains("default-sekrit-token-111"));
        // Messaging surface for work: its own token stays redacted
        // and the default profile's token never appears.
        let rendered = messaging.to_string();
        for secret in [&secrets[0], &secrets[1]] {
            assert!(
                !rendered.contains(*secret),
                "messaging payload leaks {secret}"
            );
        }
        assert!(!rendered.contains("default-sekrit-token-111"));
        // Gateway status carries bare platform ids only (no
        // qualified key with a home path).
        assert_eq!(gateway["platforms"], json!({ "telegram": "closed" }));
    }

    #[test]
    fn stop_guard_verdicts_from_evidence_only() {
        let record = |pid: u32| PidRecord {
            pid,
            kind: "hermes-agent".to_owned(),
            start_time: None,
            hermes_home: String::new(),
            argv: Vec::new(),
        };
        let identity = |pid: u32, argv: &[&str]| ProcIdentity {
            pid,
            exe: PathBuf::from(argv[0]),
            argv1: argv[1].to_owned(),
            argv: argv.iter().map(|s| (*s).to_owned()).collect(),
            start_time: None,
        };
        assert_eq!(stop_guard(None, false, None), StopVerdict::NoRecord);
        let fake = 31337;
        let service = identity(fake, &["/usr/bin/hermes-agent", "gateway"]);
        assert_eq!(
            stop_guard(Some(&record(fake)), false, Some(&service)),
            StopVerdict::Dead(fake)
        );
        let chatty = identity(fake, &["cargo", "test"]);
        assert_eq!(
            stop_guard(Some(&record(fake)), true, Some(&chatty)),
            StopVerdict::AliveUnverified(fake)
        );
        assert_eq!(
            stop_guard(Some(&record(fake)), true, None),
            StopVerdict::AliveUnverified(fake)
        );
        assert_eq!(
            stop_guard(Some(&record(fake)), true, Some(&service)),
            StopVerdict::Verified(service)
        );
    }

    #[tokio::test]
    async fn gateway_stop_dead_pid_is_409_and_signals_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let dead = dead_pid();
        write_pid_record(dir.path(), dead);
        let (status, body) =
            body_json(stop_gateway(State(state.clone()), uri("/api/gateway/stop")).await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["ok"], false);
        assert_eq!(body["pid"], dead);
        assert_eq!(body["error"], "gateway_not_running");
        // No record at all: also 409, pid null.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let state2 = test_state(dir2.path());
        let (status, body) =
            body_json(stop_gateway(State(state2), uri("/api/gateway/stop")).await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["pid"], Value::Null);
    }

    #[tokio::test]
    async fn gateway_start_refuses_when_recorded_pid_is_live() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let own = std::process::id();
        write_pid_record(dir.path(), own);
        let (status, body) =
            body_json(start_gateway(State(state.clone()), uri("/api/gateway/start")).await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"], "already_running");
        assert_eq!(body["pid"], own);
    }

    /// Seed a finished successful update receipt in `home/update`.
    fn seed_success_receipt(home: &Path, action_id: &str) {
        let store = hermes_update::receipt::ReceiptStore::new(home.join("update"));
        std::fs::create_dir_all(home.join("update")).expect("update dir");
        let mut receipt =
            hermes_update::receipt::Receipt::begun("0.16.1", "0.17.0", "2026-12-10T01:00:00Z");
        receipt.action_id = Some(action_id.to_owned());
        receipt
            .phase_results
            .push(hermes_update::receipt::PhaseResult::new(
                "fetch",
                hermes_update::receipt::PhaseStatus::Succeeded,
            ));
        receipt
            .phase_results
            .push(hermes_update::receipt::PhaseResult::new(
                "replace",
                hermes_update::receipt::PhaseStatus::Succeeded,
            ));
        receipt.finished_at = Some("2026-12-10T01:05:00Z".to_owned());
        store.record(&receipt).expect("seed receipt");
    }

    #[tokio::test]
    async fn update_check_unreachable_shape_and_apply_409s() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // Point the remote at a nonexistent local path: `ls-remote`
        // fails immediately, offline, exercising the real handler.
        let remote_env = hermes_update::selfupdate::REMOTE_URL_ENV;
        let saved_remote = std::env::var(remote_env).ok();
        unsafe {
            std::env::set_var(remote_env, "/nonexistent/hermes-update-test-remote.git");
        }
        let (status, body) = body_json(
            check_hermes_update(State(state.clone()), uri("/api/hermes/update/check")).await,
        )
        .await;
        unsafe {
            match &saved_remote {
                Some(value) => std::env::set_var(remote_env, value),
                None => std::env::remove_var(remote_env),
            }
        }
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["install_method"], "git");
        assert_eq!(
            body["current_version"],
            hermes_update::selfupdate::workspace_version()
        );
        assert_eq!(body["behind"], Value::Null);
        assert_eq!(body["latest_version"], Value::Null);
        assert_eq!(body["update_available"], false);
        assert!(body["can_apply"].as_bool().unwrap_or(false));
        assert_eq!(body["update_command"], "hermes-agent update");
        assert_eq!(body["message"], "Couldn't reach the update source.");
        assert_eq!(body["held"], false);
        assert!(
            body["checked_at"]
                .as_str()
                .is_some_and(|v| v.ends_with('Z'))
        );

        // Apply while the update lock is held: structured 409, no spawn.
        let holder = hermes_update::UpdateDir::new(dir.path().join("update"))
            .expect("update dir")
            .lock()
            .expect("hold update lock");
        let (status, body) =
            body_json(update_hermes(State(state.clone()), uri("/api/hermes/update")).await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["ok"], false);
        assert_eq!(body["name"], "hermes-update");
        assert_eq!(body["error"], "already_running");
        assert_eq!(body["pid"], std::process::id());
        drop(holder);

        // Cancel with nothing running: structured 409.
        let (status, body) = body_json(
            cancel_hermes_update(State(state.clone()), uri("/api/hermes/update/cancel")).await,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"], "no_update_running");

        // Receipt missing: Python 404 detail.
        let (status, body) = body_json(
            update_receipt(State(state.clone()), uri("/api/hermes/update/receipt")).await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body["detail"],
            "No update receipt found (no `hermes update` run recorded)."
        );

        // Active-work with no holder: empty Python shape, HTTP 200.
        let (status, body) = body_json(
            update_active_work(State(state.clone()), uri("/api/hermes/update/active-work")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["count"], 0);
        assert_eq!(body["active_work"], json!([]));
    }

    #[tokio::test]
    async fn update_receipt_and_active_work_handlers_read_seeded_state() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        seed_success_receipt(dir.path(), "0123456789abcdef0123456789abcdef");

        let (status, body) = body_json(
            update_receipt(State(state.clone()), uri("/api/hermes/update/receipt")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["receipt"]["to_version"], "0.17.0");
        assert_eq!(
            body["receipt"]["action_id"],
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!(body["summary"]["outcome"], "success");
        assert_eq!(body["summary"]["started_at"], "2026-12-10T01:00:00Z");
        assert_eq!(body["summary"]["finished_at"], "2026-12-10T01:05:00Z");
        assert_eq!(
            body["summary"]["action_id"],
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!(body["summary"]["post_version"], "0.17.0");
        assert_eq!(body["summary"]["pre_sha"], Value::Null);

        // Active-work while this process holds the update lock.
        let holder = hermes_update::UpdateDir::new(dir.path().join("update"))
            .expect("update dir")
            .lock()
            .expect("hold update lock");
        let (status, body) = body_json(
            update_active_work(State(state.clone()), uri("/api/hermes/update/active-work")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["count"], 1);
        assert_eq!(body["active_work"][0]["kind"], "hermes-update");
        assert_eq!(body["active_work"][0]["pid"], std::process::id());
        assert_eq!(body["active_work"][0]["waiting_for_user"], false);
        assert!(body["active_work"][0]["elapsed_s"].is_number());
        drop(holder);
    }

    #[tokio::test]
    async fn action_status_tails_own_log_and_rejects_unknown() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        std::fs::create_dir_all(dir.path().join("logs")).expect("logs dir");
        std::fs::write(
            dir.path().join("logs").join("hermes-update.log"),
            "one\ntwo\nthree\n",
        )
        .expect("seed log");
        let (status, body) = body_json(
            get_action_status(
                State(state.clone()),
                uri("/api/actions/hermes-update/status?lines=2"),
                AxPath("hermes-update".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["name"], "hermes-update");
        assert_eq!(body["running"], false);
        assert_eq!(body["exit_code"], Value::Null);
        assert_eq!(body["pid"], Value::Null);
        assert_eq!(body["lines"], json!(["two", "three"]));
        let (status, _) = body_json(
            get_action_status(
                State(state.clone()),
                uri("/api/actions/nope/status"),
                AxPath("nope".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        // hermes-update status carries the Python extras even idle.
        assert_eq!(body["waiting_for_idle"], false);
        assert_eq!(body["can_cancel"], false);
        assert_eq!(body["receipt"], Value::Null);
    }

    #[tokio::test]
    async fn delegation_routing_reads_and_backend_put_writes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (_, routing) = body_json(
            get_delegation_routing(State(state.clone()), uri("/api/delegation/routing")).await,
        )
        .await;
        assert_eq!(routing["configured"], "default");
        assert_eq!(routing["blocked_reason"], Value::Null);
        assert_eq!(routing["backends"][0]["name"], "default");
        assert!(
            routing["profiles"]
                .as_array()
                .is_some_and(|p| !p.is_empty())
        );
        let (status, _) = body_json(
            select_delegation_backend(
                State(state.clone()),
                uri("/api/delegation/backend"),
                Json(json!({ "backend": "bogus-backend" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = body_json(
            select_delegation_backend(
                State(state.clone()),
                uri("/api/delegation/backend"),
                Json(json!({})),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, body) = body_json(
            select_delegation_backend(
                State(state.clone()),
                uri("/api/delegation/backend"),
                Json(json!({ "backend": "default" })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["backend"], "default");
        let config = read_config_file(dir.path()).expect("config readable");
        assert_eq!(config["delegation"]["backend"], "default");
    }

    #[tokio::test]
    async fn delegation_model_map_roundtrips_with_redacted_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (status, body) = body_json(
            save_delegation_model_map(
                State(state.clone()),
                uri("/api/delegation/backends/model_map"),
                Json(json!({
                    "options": [{
                        "name": "fast",
                        "description": "cheap and quick",
                        "provider": "openai",
                        "model": "gpt-mini",
                        "api_key": "sk-live-secret",
                    }],
                    "default": "fast",
                })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {body}");
        let stored_key = body["model_map"]["options"][0]["api_key"]
            .as_str()
            .expect("preview");
        assert_ne!(stored_key, "sk-live-secret");
        assert!(!stored_key.is_empty());
        // Honest key persisted on disk, preview only on the wire.
        let config = read_config_file(dir.path()).expect("config");
        assert_eq!(
            config["delegation"]["backends"]["model_map"]["options"][0]["api_key"],
            "sk-live-secret"
        );
        let (status, _) = body_json(
            save_delegation_model_map(
                State(state.clone()),
                uri("/api/delegation/backends/model_map"),
                Json(json!({
                    "options": [
                        { "name": "a", "description": "d", "provider": "p", "model": "m" },
                        { "name": "a", "description": "d", "provider": "p", "model": "m" },
                    ],
                })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = body_json(
            save_delegation_profile_routes(
                State(state.clone()),
                uri("/api/delegation/backends/profile_routes"),
                Json(json!({ "profiles": [{ "name": "no-such-profile" }] })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn delegations_list_from_own_cron_db() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (status, body) =
            body_json(list_delegations(State(state.clone()), uri("/api/delegations")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["delegations"].as_array().expect("rows").len(), 0);
        let db = dir.path().join("cron.db");
        {
            // Keep the persisted pending row after the seeding store closes.
            let store = hermes_cron::CronStore::open(&db).expect("cron store");
            let now = jiff::ZonedDateTime::now();
            store
                .create_delegation("del-1", "summarize the inbox", None, &now)
                .expect("create delegation");
        }
        let (_, body) =
            body_json(list_delegations(State(state.clone()), uri("/api/delegations")).await).await;
        let rows = body["delegations"].as_array().expect("rows");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], "del-1");
        assert_eq!(rows[0]["state"], "pending");
        let (status, body) = body_json(
            get_delegation(
                State(state.clone()),
                uri("/api/delegations/del-1"),
                AxPath("del-1".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["prompt"], "summarize the inbox");
        assert_eq!(body["state"], "pending");
        let (status, _) = body_json(
            get_delegation(
                State(state.clone()),
                uri("/api/delegations/missing"),
                AxPath("missing".to_owned()),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn delegation_gets_bypass_a_live_writer_lease() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let store = hermes_cron::CronStore::open(&dir.path().join("cron.db")).expect("writer");
        let now = jiff::ZonedDateTime::now();
        store
            .create_delegation("live", "in flight", None, &now)
            .expect("create");
        store
            .transition_delegation(
                "live",
                hermes_cron::DelegationState::Pending,
                hermes_cron::DelegationState::Running,
                None,
                None,
                &now,
            )
            .expect("start");

        let runtime = tokio::runtime::Handle::current();
        let requests = tokio::task::spawn_blocking(move || {
            runtime.block_on(async move {
                let list = body_json(
                    list_delegations(State(state.clone()), uri("/api/delegations")).await,
                )
                .await;
                let detail = body_json(
                    get_delegation(
                        State(state),
                        uri("/api/delegations/live"),
                        AxPath("live".to_owned()),
                    )
                    .await,
                )
                .await;
                (list, detail)
            })
        });
        let responses = tokio::time::timeout(std::time::Duration::from_secs(5), requests).await;
        let recorded = store.get_delegation("live").unwrap().unwrap();
        drop(store);
        let ((list_status, list), (detail_status, detail)) = responses
            .expect("both GETs finish while the writer still holds its lease")
            .expect("requests complete");
        assert_eq!(list_status, StatusCode::OK);
        assert_eq!(detail_status, StatusCode::OK);
        assert_eq!(list["delegations"][0]["state"], "running");
        assert_eq!(detail["state"], "running");
        assert_eq!(recorded.state, hermes_cron::DelegationState::Running);
        assert_eq!(recorded.finished_ts, None);
    }

    #[tokio::test]
    async fn migrate_plan_is_honest_and_peer_is_404() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (_, plan) = body_json(get_gateway_migrate_plan(State(state.clone())).await).await;
        assert_eq!(plan["eligible"], false);
        assert!(plan["blockers"].as_array().is_some_and(|b| !b.is_empty()));
        let (status, _) = body_json(migrate_gateway().await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let (status, _) = body_json(drain_gateway().await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let (status, _) = body_json(peer_unavailable().await).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = body_json(gateway_connections_unavailable().await).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn routes_merge_and_serve_over_http() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let app = axum::Router::new().merge(routes()).with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::new();
        let status = client
            .get(format!("http://{addr}/api/gateway/status"))
            .send()
            .await
            .expect("gateway status request");
        assert_eq!(status.status(), 200);
        let body: Value = status.json().await.expect("gateway status json");
        assert_eq!(body["pid"], 4242);
        let hooks = client
            .get(format!("http://{addr}/api/webhooks"))
            .send()
            .await
            .expect("webhooks request");
        assert_eq!(hooks.status(), 200);
        let peer = client
            .get(format!("http://{addr}/api/peer/health"))
            .send()
            .await
            .expect("peer request");
        assert_eq!(peer.status(), 404);
        server.abort();
    }

    // ---- fake process control: no test below signals or spawns a real
    // process; pid targets are scripted records (31337/424242/...) and
    // the terminator/spawner only record calls.

    struct FakeControl {
        cmdline: Option<String>,
        live: Mutex<std::collections::BTreeSet<u32>>,
        terminated: Mutex<Vec<u32>>,
        killed: Mutex<Vec<u32>>,
        die_after_terminate: bool,
        die_after_kill: bool,
    }

    impl FakeControl {
        fn new(cmdline: Option<&str>, live: &[u32], die_after_terminate: bool) -> Self {
            Self {
                cmdline: cmdline.map(ToOwned::to_owned),
                live: Mutex::new(live.iter().copied().collect()),
                terminated: Mutex::new(Vec::new()),
                killed: Mutex::new(Vec::new()),
                die_after_terminate,
                die_after_kill: false,
            }
        }
        fn with_die_after_kill(mut self, die_after_kill: bool) -> Self {
            self.die_after_kill = die_after_kill;
            self
        }
        fn set_live(&self, pid: u32, alive: bool) {
            let mut guard = self.live.lock().expect("live lock");
            if alive {
                guard.insert(pid);
            } else {
                guard.remove(&pid);
            }
        }
        fn terminated(&self) -> Vec<u32> {
            self.terminated.lock().expect("terminated lock").clone()
        }
        fn killed(&self) -> Vec<u32> {
            self.killed.lock().expect("killed lock").clone()
        }
    }

    impl PidControl for FakeControl {
        fn is_live(&self, pid: u32) -> bool {
            self.live.lock().expect("live lock").contains(&pid)
        }
        fn verified_identity(&self, pid: u32) -> Option<ProcIdentity> {
            // Scripted identity from the fake's flattened
            // cmdline tokens (production derives the tuple from
            // settled /proc captures, never from a string).
            let cmdline = self.cmdline.as_ref()?;
            let argv: Vec<String> = cmdline.split_whitespace().map(ToOwned::to_owned).collect();
            if argv.len() < 2 {
                return None;
            }
            Some(ProcIdentity {
                pid,
                exe: PathBuf::from(&argv[0]),
                argv1: argv[1].clone(),
                argv,
                start_time: None,
            })
        }
        fn terminate(&self, identity: &ProcIdentity) -> bool {
            let pid = identity.pid;
            self.terminated.lock().expect("terminated lock").push(pid);
            if self.die_after_terminate {
                self.set_live(pid, false);
            }
            true
        }
        fn kill(&self, identity: &ProcIdentity) -> bool {
            let pid = identity.pid;
            self.killed.lock().expect("killed lock").push(pid);
            if self.die_after_kill {
                self.set_live(pid, false);
            }
            true
        }
        fn gateway_ready(
            &self,
            home: &Path,
            spawned_pid: u32,
            _listener: Option<std::net::SocketAddr>,
        ) -> GatewayReady {
            // Scripted verdict from the published record + fake
            // liveness/identity (the TCP probe is a production
            // concern; fakes omit it).
            let Some(record) = read_pid_record(&home.join(PID_FILENAME)) else {
                return GatewayReady::NotReady;
            };
            let verified = record_live(&record, self)
                && self
                    .verified_identity(record.pid)
                    .is_some_and(|identity| identity.is_service(&SERVICE_ARGV1));
            if !verified {
                return GatewayReady::NotReady;
            }
            if record.pid == spawned_pid {
                GatewayReady::Ready(spawned_pid)
            } else {
                GatewayReady::Winner(record.pid)
            }
        }
    }

    struct FakeSpawner {
        plans: Mutex<Vec<SpawnPlan>>,
        next_pid: u32,
    }

    impl FakeSpawner {
        fn new(next_pid: u32) -> Self {
            Self {
                plans: Mutex::new(Vec::new()),
                next_pid,
            }
        }
        fn plans(&self) -> Vec<SpawnPlan> {
            self.plans.lock().expect("plans lock").clone()
        }
    }

    impl GatewaySpawner for FakeSpawner {
        fn spawn(&self, plan: &SpawnPlan) -> Result<u32, String> {
            self.plans.lock().expect("plans lock").push(plan.clone());
            // Faithful daemon simulation for gateway plans: the
            // real child publishes its post-bind pid record naming
            // the spawned pid, which readiness polling requires.
            // Helper/update plans publish nothing.
            if plan
                .log_path
                .file_name()
                .is_some_and(|n| n == "gateway.out")
                && let Some(home) = plan.log_path.parent().and_then(|logs| logs.parent())
            {
                let record = PidRecord {
                    pid: self.next_pid,
                    kind: "hermes-agent".to_owned(),
                    start_time: None,
                    hermes_home: home.to_string_lossy().into_owned(),
                    argv: vec!["/fake/hermes-agent".to_owned(), "gateway".to_owned()],
                };
                std::fs::write(
                    home.join(PID_FILENAME),
                    serde_json::to_string(&record).expect("serialize record"),
                )
                .expect("write fake pid record");
            }
            Ok(self.next_pid)
        }
    }

    fn fake_exe() -> PathBuf {
        PathBuf::from("/fake/hermes-agent")
    }

    #[test]
    fn spawn_plans_are_detached_and_pass_env_pure() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let env = vec![
            ("PORT_GATEWAY".to_owned(), "127.0.0.1:19001".to_owned()),
            ("PORT_DASHBOARD".to_owned(), "127.0.0.1:19002".to_owned()),
            (
                "HERMES_HOME".to_owned(),
                home.to_string_lossy().into_owned(),
            ),
        ];
        let plan = gateway_spawn_plan(&fake_exe(), home, env.clone());
        assert_eq!(plan.log_path, home.join("logs").join("gateway.out"));
        assert_eq!(plan.env, env);
        #[cfg(unix)]
        {
            assert_eq!(plan.program, "setsid");
            assert_eq!(plan.args[0], "sh");
            assert_eq!(plan.args[1], "-c");
            assert!(plan.args[2].contains("exec"));
            assert_eq!(plan.args[plan.args.len() - 2], "/fake/hermes-agent");
            assert_eq!(plan.args[plan.args.len() - 1], "gateway");
        }
        let helper = dashboard_restart_plan(&fake_exe(), home, 424242, env.clone());
        assert_eq!(
            helper.log_path,
            home.join("logs").join("dashboard-restart.log")
        );
        assert_eq!(helper.env, env);
        #[cfg(unix)]
        {
            assert_eq!(helper.program, "setsid");
            let script = &helper.args[2];
            assert!(script.contains("kill -0"), "helper waits: {script}");
            assert!(script.contains("exec"), "helper execs: {script}");
            assert!(helper.args.iter().any(|a| a == "424242"), "target pid");
            assert_eq!(helper.args[helper.args.len() - 2], "/fake/hermes-agent");
            assert_eq!(helper.args[helper.args.len() - 1], "gateway");
        }
        let pairs = gateway_env_pairs(home);
        assert!(
            pairs
                .iter()
                .any(|(k, v)| k == "HERMES_HOME" && v == &home.to_string_lossy())
        );
    }

    #[tokio::test]
    async fn stop_verified_fake_signals_once_and_reports_stopped() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let fake = FakeControl::new(Some("/usr/bin/hermes-agent gateway"), &[31337], true);
        let value = do_stop_gateway(
            dir.path(),
            &fake,
            std::time::Duration::from_millis(500),
            std::time::Duration::from_millis(5),
        )
        .await
        .expect("verified stop succeeds");
        assert_eq!(value["ok"], true);
        assert_eq!(value["pid"], 31337);
        assert_eq!(value["stopped"], true);
        assert_eq!(value["drained"], true);
        assert_eq!(value["state"], "stopped");
        assert_eq!(fake.terminated(), vec![31337]);
    }

    #[tokio::test]
    async fn stop_unverified_dead_and_absent_fake_signal_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        // Live but wrong cmdline: refuse, never signal.
        let fake = FakeControl::new(Some("cargo test"), &[31337], true);
        let err = do_stop_gateway(
            dir.path(),
            &fake,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
        )
        .await
        .expect_err("unverified must refuse");
        assert_eq!(err.status, StatusCode::CONFLICT);
        assert_eq!(err.value["error"], "gateway_pid_unverified");
        assert!(fake.terminated().is_empty());
        // Dead recorded pid: honest 409, never signal.
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[], true);
        let err = do_stop_gateway(
            dir.path(),
            &fake,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
        )
        .await
        .expect_err("dead must refuse");
        assert_eq!(err.value["error"], "gateway_not_running");
        assert!(fake.terminated().is_empty());
        // No record at all.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let err = do_stop_gateway(
            dir2.path(),
            &fake,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
        )
        .await
        .expect_err("no record must refuse");
        assert_eq!(err.value["pid"], Value::Null);
    }

    #[tokio::test]
    async fn stop_timeout_fake_is_honest_409_not_claimed_stopped() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[31337], false);
        let err = do_stop_gateway(
            dir.path(),
            &fake,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
        )
        .await
        .expect_err("still alive after bound must refuse");
        assert_eq!(err.status, StatusCode::CONFLICT);
        assert_eq!(err.value["error"], "gateway_stop_timeout");
        assert_eq!(err.value["stopped"], false);
        assert_eq!(fake.terminated(), vec![31337]);
    }

    #[tokio::test]
    async fn stop_escalates_to_sigkill_when_sigterm_ignored() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[31337], false)
            .with_die_after_kill(true);
        let value = do_stop_gateway(
            dir.path(),
            &fake,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
        )
        .await
        .expect("SIGKILL escalation stops a SIGTERM-ignoring gateway");
        assert_eq!(value["stopped"], true);
        assert_eq!(value["escalated"], true);
        assert_eq!(value["drained"], false);
        assert_eq!(fake.terminated(), vec![31337]);
        assert_eq!(fake.killed(), vec![31337]);
    }

    #[tokio::test]
    async fn start_refuses_live_fake_and_spawns_when_dead() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let spawner = FakeSpawner::new(777);
        let live_fake = FakeControl::new(Some("hermes-agent gateway"), &[31337], false);
        let err = do_start_gateway(
            dir.path(),
            &fake_exe(),
            &live_fake,
            &spawner,
            std::time::Duration::ZERO,
        )
        .await
        .expect_err("live gateway must refuse start");
        assert_eq!(err.status, StatusCode::CONFLICT);
        assert_eq!(err.value["error"], "already_running");
        assert!(spawner.plans().is_empty(), "never spawned a second");

        let dead_fake = FakeControl::new(Some("hermes-agent gateway"), &[777], false);
        let value = do_start_gateway(
            dir.path(),
            &fake_exe(),
            &dead_fake,
            &spawner,
            std::time::Duration::ZERO,
        )
        .await
        .expect("dead record allows start");
        assert_eq!(value["pid"], 777);
        assert_eq!(value["name"], "gateway-start");
        let plans = spawner.plans();
        assert_eq!(plans.len(), 1);
        assert_eq!(
            plans[0].log_path,
            dir.path().join("logs").join("gateway.out")
        );
    }

    #[tokio::test]
    async fn start_immediate_child_death_surfaces_log_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(dir.path().join("logs")).expect("logs");
        std::fs::write(
            dir.path().join("logs").join("gateway.out"),
            "boot\nAlreadyRunning: gateway lock held\n",
        )
        .expect("seed gateway.out");
        let spawner = FakeSpawner::new(555);
        // 555 is NOT live in the fake: the child died inside the grace.
        let fake = FakeControl::new(None, &[], false);
        let err = do_start_gateway(
            dir.path(),
            &fake_exe(),
            &fake,
            &spawner,
            std::time::Duration::ZERO,
        )
        .await
        .expect_err("immediate death must surface");
        assert_eq!(err.status, StatusCode::CONFLICT);
        assert_eq!(err.value["error"], "gateway_start_failed");
        assert!(
            err.value["detail"]
                .as_str()
                .expect("detail")
                .contains("AlreadyRunning"),
            "log tail carried: {}",
            err.value["detail"]
        );
    }

    #[tokio::test]
    async fn restart_fake_stop_wait_spawn_and_refusals() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let spawner = FakeSpawner::new(888);
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[31337, 888], true);
        let value = do_restart_gateway(
            dir.path(),
            &fake_exe(),
            &fake,
            &spawner,
            std::time::Duration::from_millis(500),
            std::time::Duration::from_millis(5),
            std::time::Duration::ZERO,
        )
        .await
        .expect("verified restart succeeds");
        assert_eq!(value["pid"], 888);
        assert_eq!(value["previous_pid"], 31337);
        assert_eq!(value["status"], "started");
        assert_eq!(fake.terminated(), vec![31337]);
        assert_eq!(spawner.plans().len(), 1);

        // Unverified live pid: no signal, no spawn.
        let spawner2 = FakeSpawner::new(888);
        let bogus = FakeControl::new(Some("sleep"), &[31337, 888], true);
        let err = do_restart_gateway(
            dir.path(),
            &fake_exe(),
            &bogus,
            &spawner2,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
            std::time::Duration::ZERO,
        )
        .await
        .expect_err("unverified must refuse restart");
        assert_eq!(err.value["error"], "gateway_pid_unverified");
        assert!(bogus.terminated().is_empty());
        assert!(spawner2.plans().is_empty());

        // Survives the stop wait: no replacement spawned.
        // (Scenario 1's fake spawn republished the record as
        // 888; restore the 31337 record this scenario targets.)
        write_pid_record(dir.path(), 31337);
        let spawner3 = FakeSpawner::new(888);
        let stubborn = FakeControl::new(Some("hermes-agent gateway"), &[31337, 888], false);
        let err = do_restart_gateway(
            dir.path(),
            &fake_exe(),
            &stubborn,
            &spawner3,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
            std::time::Duration::ZERO,
        )
        .await
        .expect_err("timeout must refuse spawn");
        assert_eq!(err.value["error"], "gateway_stop_timeout");
        assert_eq!(stubborn.terminated(), vec![31337]);
        assert!(spawner3.plans().is_empty());
    }

    #[tokio::test]
    async fn restart_escalates_to_sigkill_then_spawns_replacement() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let spawner = FakeSpawner::new(888);
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[31337, 888], false)
            .with_die_after_kill(true);
        let value = do_restart_gateway(
            dir.path(),
            &fake_exe(),
            &fake,
            &spawner,
            std::time::Duration::from_millis(30),
            std::time::Duration::from_millis(5),
            std::time::Duration::ZERO,
        )
        .await
        .expect("escalated restart must spawn the replacement");
        assert_eq!(value["pid"], 888);
        assert_eq!(value["previous_pid"], 31337);
        assert_eq!(value["escalated"], true);
        assert_eq!(fake.terminated(), vec![31337]);
        assert_eq!(fake.killed(), vec![31337]);
        assert_eq!(spawner.plans().len(), 1);
    }

    #[tokio::test]
    async fn dispatch_gateway_stop_fake_polls_to_terminal() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pid_record(dir.path(), 31337);
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[31337], true);
        let spawner = FakeSpawner::new(777);
        let (status, body) = body_json(
            dispatch_action_with(
                "gateway-stop",
                dir.path(),
                &fake_exe(),
                "0.0.0-test",
                424242,
                &fake,
                &spawner,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["ok"], true);
        assert_eq!(body["pid"], 31337);
        assert_eq!(body["status"], "succeeded");
        assert_eq!(body["action_id"].as_str().expect("id").len(), 32);
        assert_eq!(fake.terminated(), vec![31337]);
        assert!(spawner.plans().is_empty());

        let polled = action_status_value(dir.path(), "gateway-stop", 200, &fake);
        assert_eq!(polled["running"], false);
        assert_eq!(polled["exit_code"], 0);
        assert_eq!(polled["status"], "succeeded");
        assert_eq!(polled["action_id"], body["action_id"]);
        let lines: Vec<&str> = polled["lines"]
            .as_array()
            .expect("lines")
            .iter()
            .map(|l| l.as_str().expect("line"))
            .collect();
        assert!(
            lines.iter().any(|l| l.contains("gateway-stop started")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("gateway-stop completed")),
            "{lines:?}"
        );
    }

    #[tokio::test]
    async fn dispatch_dashboard_restart_fake_handoff_then_terminal() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Helper pid 999 lives (spawn-grace check); 31337 is the
        // replacement daemon the finalize step looks for.
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[424242, 999, 31337], false);
        let spawner = FakeSpawner::new(999);
        let (status, body) = body_json(
            dispatch_action_with(
                "dashboard-restart",
                dir.path(),
                &fake_exe(),
                "0.0.0-test",
                424242,
                &fake,
                &spawner,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "running");
        assert_eq!(body["pid"], 999);
        assert_eq!(body["target_pid"], 424242);
        let action_id = body["action_id"].as_str().expect("id").to_owned();
        assert_eq!(action_id.len(), 32);
        // Only the fake self pid was (fake-)signalled; helper plan built.
        assert_eq!(fake.terminated(), vec![424242]);
        let plans = spawner.plans();
        assert_eq!(plans.len(), 1);
        assert!(plans[0].args.iter().any(|a| a == "424242"));
        // Durable markers: sidecar, handoff JSON, hermes-update receipt.
        assert_eq!(
            read_action_sidecar(dir.path(), "dashboard-restart").as_deref(),
            Some(action_id.as_str())
        );
        let handoff = read_restart_handoff(dir.path()).expect("handoff");
        assert_eq!(handoff["target_pid"], 424242);
        assert_eq!(handoff["helper_pid"], 999);
        let store = hermes_update::receipt::ReceiptStore::new(dir.path().join("update"));
        let receipt = store.read_latest().expect("receipt read").expect("receipt");
        assert_eq!(receipt.phase_results[0].name, "dashboard-restart");
        assert_eq!(
            receipt.phase_results[0].detail.as_deref(),
            Some(action_id.as_str())
        );

        // Poll while target lives: running. After exit, success
        // requires the replacement daemon's live verified record.
        let polled = action_status_value(dir.path(), "dashboard-restart", 50, &fake);
        assert_eq!(polled["running"], true);
        assert_eq!(polled["status"], "running");
        fake.set_live(424242, false);
        write_pid_record(dir.path(), 31337);
        let polled = action_status_value(dir.path(), "dashboard-restart", 50, &fake);
        assert_eq!(polled["running"], false);
        assert_eq!(polled["exit_code"], 0);
        assert_eq!(polled["status"], "succeeded");
        assert_eq!(polled["action_id"], action_id.as_str());
    }

    #[tokio::test]
    async fn dashboard_restart_finalizes_failed_without_new_daemon_record() {
        // Target exit alone must never read as restart success:
        // with no replacement daemon record, finalize is failed/1.
        let dir = tempfile::tempdir().expect("tempdir");
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[424242, 999], false);
        let spawner = FakeSpawner::new(999);
        let (status, body) = body_json(
            dispatch_action_with(
                "dashboard-restart",
                dir.path(),
                &fake_exe(),
                "0.0.0-test",
                424242,
                &fake,
                &spawner,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "running");
        fake.set_live(424242, false);
        let polled = action_status_value(dir.path(), "dashboard-restart", 50, &fake);
        assert_eq!(polled["running"], false);
        assert_eq!(polled["status"], "failed");
        assert_eq!(polled["exit_code"], 1);
    }

    #[tokio::test]
    async fn spawn_ready_winner_and_timeout_are_honest() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Winner: a live verified record naming another pid
        // appears while our spawned child (888) is still coming
        // up. Plan log is not gateway.out so the fake spawner
        // publishes nothing, leaving the winner's record in place.
        write_pid_record(dir.path(), 31337);
        let plan = SpawnPlan {
            program: "setsid".to_owned(),
            args: vec!["gateway".to_owned()],
            env: Vec::new(),
            log_path: dir.path().join("logs").join("spawn.log"),
        };
        let fake = FakeControl::new(Some("hermes-agent gateway"), &[888, 31337], false);
        let spawner = FakeSpawner::new(888);
        let err = spawn_and_wait_ready(
            "gateway-start",
            &plan,
            dir.path(),
            &fake,
            &spawner,
            std::time::Duration::from_millis(500),
        )
        .await
        .expect_err("concurrent winner must refuse our claim");
        assert_eq!(err.status, StatusCode::CONFLICT);
        assert_eq!(err.value["error"], "already_running");
        assert_eq!(err.value["pid"], 31337);
        assert!(fake.terminated().is_empty(), "winner never signalled");

        // Timeout: spawned pid lives but never publishes a record
        // naming it.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let plan2 = SpawnPlan {
            program: "setsid".to_owned(),
            args: vec!["gateway".to_owned()],
            env: Vec::new(),
            log_path: dir2.path().join("logs").join("spawn.log"),
        };
        let fake2 = FakeControl::new(Some("hermes-agent gateway"), &[888], false);
        let spawner2 = FakeSpawner::new(888);
        let err2 = spawn_and_wait_ready(
            "gateway-start",
            &plan2,
            dir2.path(),
            &fake2,
            &spawner2,
            std::time::Duration::from_millis(30),
        )
        .await
        .expect_err("unready spawn must fail honestly");
        assert_eq!(err2.status, StatusCode::CONFLICT);
        assert_eq!(err2.value["error"], "gateway_start_failed");
        assert!(
            err2.value["detail"]
                .as_str()
                .expect("detail")
                .contains("did not become ready"),
            "detail names readiness: {}",
            err2.value["detail"]
        );
    }

    #[tokio::test]
    async fn dispatch_unknown_404_and_unavailable_recorded_failed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake = FakeControl::new(None, &[], false);
        let spawner = FakeSpawner::new(777);
        let (status, _) = body_json(
            dispatch_action_with(
                "nope",
                dir.path(),
                &fake_exe(),
                "0.0.0-test",
                424242,
                &fake,
                &spawner,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);

        let (status, body) = body_json(
            dispatch_action_with(
                "doctor",
                dir.path(),
                &fake_exe(),
                "0.0.0-test",
                424242,
                &fake,
                &spawner,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["status"], "failed");
        assert!(spawner.plans().is_empty(), "no backend: nothing spawned");
        let polled = action_status_value(dir.path(), "doctor", 50, &fake);
        assert_eq!(polled["status"], "failed");
        assert_eq!(polled["exit_code"], 1);
        assert_eq!(polled["running"], false);
    }

    /// Fixture `GitRunner`: `ls-remote` returns canned output.
    struct FixtureGitRunner {
        output: String,
    }

    impl hermes_update::gitcustody::GitRunner for FixtureGitRunner {
        fn ls_remote(&self, _target: &str, _pattern: &str) -> hermes_update::UpdateResult<String> {
            Ok(self.output.clone())
        }
        fn fetch(&self, _repo: &Path, _remote: &str) -> hermes_update::UpdateResult<String> {
            Ok(String::new())
        }
        fn checkout(&self, _repo: &Path, _target: &str) -> hermes_update::UpdateResult<String> {
            Ok(String::new())
        }
        fn describe(&self, _repo: &Path) -> hermes_update::UpdateResult<String> {
            Ok(String::new())
        }
        fn status(&self, _repo: &Path) -> hermes_update::UpdateResult<String> {
            Ok(String::new())
        }
    }

    #[test]
    fn update_check_value_shape_with_fixture_tags() {
        let fixture = "\
a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1\trefs/tags/checkpoint/0.15.0\n\
b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2\trefs/tags/checkpoint/0.16.1\n\
c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3c3\trefs/tags/checkpoint/0.17.0\n\
d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4d4\trefs/tags/checkpoint/0.17.1\n";
        let runner = FixtureGitRunner {
            output: fixture.to_owned(),
        };
        let result = hermes_update::selfupdate::check_for_update(
            "0.16.1",
            hermes_update::selfupdate::DEFAULT_REMOTE_URL,
            &runner,
        );
        let body = check_update_value("0.16.1", &result, false, true, None);
        assert_eq!(body["install_method"], "git");
        assert_eq!(body["current_version"], "0.16.1");
        assert_eq!(body["latest_version"], "0.17.1");
        assert_eq!(body["source_version"], "0.17.1");
        assert_eq!(body["behind"], 2);
        assert_eq!(body["update_available"], true);
        assert_eq!(body["ahead_of_release"], false);
        assert_eq!(body["rollback_to"], "0.17.1");
        assert!(
            body["message"]
                .as_str()
                .is_some_and(|m| m.contains("Update available"))
        );
        assert_eq!(body["can_apply"], true);
        assert_eq!(body["update_command"], "hermes-agent update");
        assert_eq!(body["held"], false);

        // Up-to-date verdict: Python message, no rollback field.
        let runner = FixtureGitRunner {
            output: fixture.to_owned(),
        };
        let result = hermes_update::selfupdate::check_for_update(
            "0.17.1",
            hermes_update::selfupdate::DEFAULT_REMOTE_URL,
            &runner,
        );
        let body = check_update_value("0.17.1", &result, true, true, None);
        assert_eq!(body["behind"], 0);
        assert_eq!(body["update_available"], false);
        assert_eq!(body["message"], "You're on the latest version.");
        assert_eq!(body["held"], true);
        assert!(body.get("rollback_to").is_none());
    }

    fn fake_offer(version: &str) -> hermes_installer::InstallerResult<ReleaseOffer> {
        let target = "x86_64-unknown-linux-gnu";
        let asset = format!("hermes-agent-rs-{version}-{target}.zip");
        let base = format!("https://github.com/owner/repo/releases/download/checkpoint/{version}");
        Ok(ReleaseOffer {
            version: version.to_owned(),
            asset_name: asset.clone(),
            bundle_url: reqwest::Url::parse(&format!("{base}/{asset}")).expect("url"),
            sums_url: reqwest::Url::parse(&format!("{base}/SHA256SUMS")).expect("url"),
        })
    }

    /// Keys every update-check response carries, git or native.
    const UPDATE_CHECK_KEYS: [&str; 16] = [
        "install_method",
        "current_version",
        "can_apply",
        "update_command",
        "channel",
        "branch",
        "held",
        "head_sha",
        "checked_at",
        "commits",
        "latest_version",
        "source_version",
        "behind",
        "update_available",
        "ahead_of_release",
        "message",
    ];

    fn assert_dashboard_schema(body: &Value) {
        for key in UPDATE_CHECK_KEYS {
            assert!(body.get(key).is_some(), "missing key {key}: {body}");
        }
    }

    #[test]
    fn native_update_check_value_keeps_dashboard_schema() {
        // Newer offer: update available, no commits, CLI command only.
        let body = native_update_check_value("0.5.0", &fake_offer("0.6.1"), false);
        assert_dashboard_schema(&body);
        assert_eq!(body["install_method"], "release");
        assert_eq!(body["current_version"], "0.5.0");
        assert_eq!(body["can_apply"], false);
        assert_eq!(body["update_command"], "hermes-agent update");
        assert_eq!(body["latest_version"], "0.6.1");
        assert_eq!(body["source_version"], "0.6.1");
        assert_eq!(body["behind"], Value::Null);
        assert_eq!(body["commits"], json!([]));
        assert_eq!(body["update_available"], true);
        assert_eq!(body["ahead_of_release"], false);
        assert_eq!(body["head_sha"], Value::Null);
        assert_eq!(body["held"], false);

        // Same version: up to date.
        let body = native_update_check_value("0.6.1", &fake_offer("0.6.1"), true);
        assert_eq!(body["update_available"], false);
        assert_eq!(body["ahead_of_release"], false);
        assert_eq!(body["message"], "You're on the latest version.");
        assert_eq!(body["held"], true);

        // Offer older than the installed release: ahead, numeric compare
        // (0.10.0 > 0.9.0 though it sorts lower as a string).
        let body = native_update_check_value("0.10.0", &fake_offer("0.9.0"), false);
        assert_eq!(body["update_available"], false);
        assert_eq!(body["ahead_of_release"], true);
        assert_eq!(body["latest_version"], "0.9.0");

        // Failed offer fetch: null versions and the exact message.
        let failed = Err(hermes_installer::InstallerError::Transport {
            url: "https://api.github.com/secret-path".to_owned(),
            reason: "connection refused".to_owned(),
        });
        let body = native_update_check_value("0.5.0", &failed, false);
        assert_dashboard_schema(&body);
        assert_eq!(body["install_method"], "release");
        assert_eq!(body["latest_version"], Value::Null);
        assert_eq!(body["source_version"], Value::Null);
        assert_eq!(body["behind"], Value::Null);
        assert_eq!(body["update_available"], false);
        assert_eq!(body["ahead_of_release"], Value::Null);
        assert_eq!(body["message"], "Couldn't reach the update source.");
        assert_eq!(body["commits"], json!([]));
        assert!(!body.to_string().contains("secret-path"));
    }

    #[test]
    fn managed_repair_and_unknown_values_never_offer_apply() {
        let repair = managed_repair_value("0.5.0", false);
        assert_dashboard_schema(&repair);
        assert_eq!(repair["install_method"], "release");
        assert_eq!(repair["can_apply"], false);
        assert_eq!(repair["update_command"], "hermes-agent install");
        assert_eq!(repair["latest_version"], Value::Null);
        assert_eq!(repair["commits"], json!([]));
        assert!(
            repair["message"]
                .as_str()
                .is_some_and(|m| m.contains("hermes-agent install"))
        );

        let unknown = unknown_install_value("0.5.0", false);
        assert_dashboard_schema(&unknown);
        assert_eq!(unknown["install_method"], "unknown");
        assert_eq!(unknown["can_apply"], false);
        assert_eq!(unknown["update_command"], "");
        assert_eq!(unknown["update_available"], false);
    }

    fn write_selection(prefix: &Path, version: &str) {
        let digest = "a".repeat(64);
        let body = json!({
            "schema": 1,
            "current": { "version": version, "sha256": digest },
            "previous": null,
        });
        std::fs::write(prefix.join("selection.json"), body.to_string()).expect("selection");
    }

    #[test]
    fn update_custody_classifies_source_managed_invalid_and_unknown() {
        // Not a managed layout: a source checkout keeps the Git path.
        assert_eq!(custody_from_probe(Ok(None)), UpdateCustody::Source);

        // Managed prefix with a valid selection: its current version.
        let prefix = tempfile::tempdir().expect("tempdir");
        write_selection(prefix.path(), "0.5.0");
        assert_eq!(
            custody_from_probe(Ok(Some(prefix.path().to_path_buf()))),
            UpdateCustody::Managed {
                version: "0.5.0".to_owned()
            }
        );

        // Managed prefix without a readable selection: repair, not Git.
        let empty = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            custody_from_probe(Ok(Some(empty.path().to_path_buf()))),
            UpdateCustody::Invalid
        );
        let bad = tempfile::tempdir().expect("tempdir");
        std::fs::write(bad.path().join("selection.json"), b"{not json").expect("write");
        assert_eq!(
            custody_from_probe(Ok(Some(bad.path().to_path_buf()))),
            UpdateCustody::Invalid
        );

        // A malformed managed tree is invalid custody, never Source.
        let broken = Err(hermes_installer::InstallerError::InvalidPlan(
            "owner marker missing".to_owned(),
        ));
        assert_eq!(custody_from_probe(broken), UpdateCustody::Invalid);

        // Executable detection failure: unknown, replacement avoided.
        let no_exe = Err(std::io::Error::other("no exe"));
        assert_eq!(update_custody_of(no_exe), UpdateCustody::Unknown);

        // The running test binary is a source build.
        assert_eq!(
            update_custody_of(std::env::current_exe()),
            UpdateCustody::Source
        );
    }

    #[tokio::test]
    async fn managed_custody_refuses_dashboard_update_with_conflict() {
        let managed = UpdateCustody::Managed {
            version: "0.5.0".to_owned(),
        };
        let response = update_refusal(&managed).expect("managed refuses");
        let (status, body) = body_json(response).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["ok"], false);
        assert_eq!(body["name"], "hermes-update");
        assert_eq!(body["error"], "update_not_available");
        assert_eq!(
            body["detail"],
            "Run hermes-agent update from a terminal for a managed release"
        );
        assert_eq!(body["message"], body["detail"]);

        let (status, body) =
            body_json(update_refusal(&UpdateCustody::Invalid).expect("refuses")).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"], "update_not_available");
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.contains("hermes-agent install"))
        );

        // Source checkouts keep the existing dispatch path.
        assert!(update_refusal(&UpdateCustody::Source).is_none());
        assert!(
            !UpdateCustody::Managed {
                version: "1.0.0".into()
            }
            .allows_apply()
        );
        assert!(!UpdateCustody::Invalid.allows_apply());
        assert!(!UpdateCustody::Unknown.allows_apply());
        assert!(UpdateCustody::Source.allows_apply());
    }

    #[tokio::test]
    async fn dispatch_hermes_update_fake_spawns_background_and_polls() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake = FakeControl::new(None, &[888], false);
        let spawner = FakeSpawner::new(888);
        let (status, body) = body_json(
            dispatch_action_with(
                "hermes-update",
                dir.path(),
                &fake_exe(),
                "0.16.1",
                424242,
                &fake,
                &spawner,
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["ok"], true);
        assert_eq!(body["pid"], 888);
        assert_eq!(body["status"], "running");
        let action_id = body["action_id"].as_str().expect("id").to_owned();
        assert_eq!(action_id.len(), 32);
        let plans = spawner.plans();
        assert_eq!(plans.len(), 1);
        assert_eq!(
            plans[0].log_path,
            dir.path().join("logs").join("hermes-update.log")
        );
        assert!(plans[0].args.iter().any(|a| a == "update"));
        assert!(plans[0].args.iter().any(|a| a == "--background"));
        assert!(
            plans[0]
                .env
                .iter()
                .any(|(k, v)| k == hermes_update::selfupdate::ACTION_ID_ENV && v == &action_id)
        );

        // Poll while the child lives: running, cancellable, no receipt.
        let polled = action_status_value(dir.path(), "hermes-update", 50, &fake);
        assert_eq!(polled["running"], true);
        assert_eq!(polled["can_cancel"], true);
        assert_eq!(polled["receipt"], Value::Null);

        // Child exits after a successful run: receipt finalizes status.
        seed_success_receipt(dir.path(), &action_id);
        fake.set_live(888, false);
        let polled = action_status_value(dir.path(), "hermes-update", 50, &fake);
        assert_eq!(polled["running"], false);
        assert_eq!(polled["status"], "succeeded");
        assert_eq!(polled["exit_code"], 0);
        assert_eq!(polled["can_cancel"], false);
        assert_eq!(polled["receipt"]["outcome"], "success");
        assert_eq!(polled["receipt"]["action_id"], action_id.as_str());
    }

    #[test]
    fn cancel_core_refuses_unverified_and_signals_verified_holder() {
        let dir = tempfile::tempdir().expect("tempdir");
        let own = std::process::id();

        // No lock held: honest refusal, nothing signalled.
        let fake = FakeControl::new(None, &[], false);
        let err = cancel_update_core(dir.path(), &fake).expect_err("no holder must refuse");
        assert_eq!(err.value["error"], "no_update_running");
        assert!(fake.terminated().is_empty());

        // Lock held by this process, cmdline not an updater: refuse
        // to signal (the fake would only record, never signal real).
        let holder = hermes_update::UpdateDir::new(dir.path().join("update"))
            .expect("update dir")
            .lock()
            .expect("hold update lock");
        let fake = FakeControl::new(Some("hermes-agent chat"), &[own], false);
        let err = cancel_update_core(dir.path(), &fake).expect_err("unverified must refuse");
        assert_eq!(err.value["error"], "update_pid_unverified");
        assert!(fake.terminated().is_empty(), "never signal unverified pid");

        // Verified updater cmdline: SIGTERM recorded via the fake,
        // pending_exit false once the fake reports the pid dead.
        let fake = FakeControl::new(Some("hermes-agent update --background"), &[own], true);
        let body = cancel_update_core(dir.path(), &fake).expect("verified cancel succeeds");
        assert_eq!(body["ok"], true);
        assert_eq!(body["cancelled"], true);
        assert_eq!(body["pending_exit"], false);
        assert_eq!(body["pid"], own);
        assert_eq!(fake.terminated(), vec![own]);
        drop(holder);
    }
}
