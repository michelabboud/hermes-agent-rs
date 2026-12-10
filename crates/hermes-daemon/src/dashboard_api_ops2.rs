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
//!   [`crate::pid_lock`] plus a `/proc/<pid>/cmdline` identity check
//!   before any signal is sent;
//! - delegation routing: the own `config.yaml` `delegation` section;
//!   delegation records: the own `cron.db` via `hermes-cron`.
//!
//! Everything the Rust daemon cannot truly do (update apply, action
//! dispatch, gateway migration/drain, peer forwarding,
//! gateway-connections registry) returns a structured error body the
//! SPA renders as a notice; success is never faked.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, iso_from_unix, parse_query, profile_home};
use crate::pid_lock::{PID_FILENAME, PidRecord, read_pid_record, record_pid_is_live};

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
    use std::io::Write as _;
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| server_err(format!("create {}: {e}", parent.display())))?;
    let tmp = path.with_extension("tmp");
    {
        let mut file = std::fs::File::create(&tmp)
            .map_err(|e| server_err(format!("write {}: {e}", tmp.display())))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| server_err(format!("sync {}: {e}", tmp.display())))?;
    }
    std::fs::rename(&tmp, path)
        .map_err(|e| server_err(format!("rename to {}: {e}", path.display())))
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

fn write_config_file(home: &Path, value: &Value) -> ApiResult<()> {
    let yaml_text =
        hermes_yaml::emit_yaml(value).map_err(|e| server_err(format!("config.yaml emit: {e}")))?;
    atomic_write(&config_path_of(home), yaml_text.as_bytes())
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
    let path = subscriptions_path(home);
    std::fs::create_dir_all(home)
        .map_err(|e| server_err(format!("create {}: {e}", home.display())))?;
    let tmp = path.with_extension("tmp");
    {
        use std::io::Write as _;
        let mut file = std::fs::File::create(&tmp)
            .map_err(|e| server_err(format!("write {}: {e}", tmp.display())))?;
        file.write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| server_err(format!("sync {}: {e}", tmp.display())))?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, &path)
        .map_err(|e| server_err(format!("rename to {}: {e}", path.display())))?;
    Ok(())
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
    if let Err(e) = write_config_file(&home, &config) {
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
// executable with the same environment and `HERMES_HOME` — a second
// instance refuses on the PID lock, and that refusal is surfaced as an
// honest 409 before spawning. Stop/restart signal ONLY the pid named by
// the own `gateway.pid` record, and only after `/proc/<pid>/cmdline`
// proves the process is a `hermes-gateway` (PID-reuse guard).

/// Verdict of the stop guard for the recorded gateway pid.
#[derive(Debug, Clone, PartialEq, Eq)]
enum StopVerdict {
    /// No usable `gateway.pid` record exists.
    NoRecord,
    /// A record exists but its pid is dead (or reused; start-time differs).
    Dead(u32),
    /// Pid is alive but its cmdline does not prove `hermes-gateway`.
    AliveUnverified(u32),
    /// Pid is alive and verified as a hermes-gateway process.
    Verified(u32),
}

/// Pure stop guard: record liveness plus cmdline evidence in, verdict out.
/// `cmdline` is the `/proc/<pid>/cmdline` content (NUL-separated) when the
/// pid is alive, else `None`. Never signals anything by itself.
fn stop_guard(record: Option<&PidRecord>, cmdline: Option<&str>) -> StopVerdict {
    let Some(record) = record else {
        return StopVerdict::NoRecord;
    };
    if !record_pid_is_live(record) {
        return StopVerdict::Dead(record.pid);
    }
    match cmdline {
        Some(cmdline) if cmdline.contains("hermes-gateway") => StopVerdict::Verified(record.pid),
        _ => StopVerdict::AliveUnverified(record.pid),
    }
}

/// Read `/proc/<pid>/cmdline` (NULs flattened to spaces); `None` when the
/// process is gone or unreadable.
fn read_cmdline(pid: u32) -> Option<String> {
    let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    Some(text.replace('\0', " "))
}

/// Current stop verdict for `home` from disk evidence.
fn current_stop_verdict(home: &Path) -> StopVerdict {
    let record = read_pid_record(&home.join(PID_FILENAME));
    let cmdline = record.as_ref().and_then(|r| read_cmdline(r.pid));
    stop_guard(record.as_ref(), cmdline.as_deref())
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

/// Spawn the gateway binary for `home` (same env, `HERMES_HOME` pinned),
/// logging to the own `<home>/logs/gateway-start.log`. Returns the child
/// pid. The child refuses on the PID lock when a gateway already owns
/// the home; callers check that first so the refusal reads as a 409.
fn spawn_gateway(home: &Path) -> ApiResult<u32> {
    use std::process::Stdio;
    let exe = std::env::current_exe().map_err(|e| server_err(format!("current exe: {e}")))?;
    let log_path = home.join("logs").join("gateway-start.log");
    let _ = std::fs::create_dir_all(home.join("logs"));
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| server_err(format!("open {}: {e}", log_path.display())))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| server_err(format!("dup log handle: {e}")))?;
    let child = std::process::Command::new(exe)
        .env("HERMES_HOME", home)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err))
        .spawn()
        .map_err(|e| server_err(format!("spawn gateway: {e}")))?;
    Ok(child.id())
}

/// Send SIGTERM to `pid` (Unix). Caller must hold a `Verified` verdict.
#[cfg(unix)]
fn send_sigterm(pid: u32) -> bool {
    // SAFETY: pid comes from the verified gateway.pid record; signal 15
    // is SIGTERM. The return value only reports delivery.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) == 0 }
}

#[cfg(not(unix))]
fn send_sigterm(_pid: u32) -> bool {
    false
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
    let platforms: Map<String, Value> = payload
        .platforms
        .iter()
        .map(|(name, s)| (name.clone(), json!({ "state": s })))
        .collect();
    let recorded_pid = read_pid_record(&home.join(PID_FILENAME)).map(|r| r.pid);
    Json(json!({
        "running": payload.gateway_running && same_home,
        "pid": if same_home { payload.pid } else { recorded_pid.unwrap_or(0) },
        "state": payload.gateway_state,
        "gateway_state": payload.gateway_state,
        "gateway_running": payload.gateway_running,
        "gateway_pid": payload.pid,
        "gateway_platforms": Value::Object(platforms),
        "platforms": payload.platforms,
        "status": payload.status,
        "overall": if payload.status == "ok" { "ok" } else { "degraded" },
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
    if let Some(record) = read_pid_record(&home.join(PID_FILENAME))
        && record_pid_is_live(&record)
    {
        return action_conflict(
            "gateway-start",
            Some(record.pid),
            "already_running",
            format!("gateway already running (pid {}) for this home", record.pid),
        );
    }
    match spawn_gateway(&home) {
        Ok(pid) => Json(json!({ "ok": true, "pid": pid, "name": "gateway-start" })).into_response(),
        Err(e) => e,
    }
}

pub async fn stop_gateway(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    match current_stop_verdict(&home) {
        StopVerdict::Verified(pid) => {
            if send_sigterm(pid) {
                Json(json!({ "ok": true, "pid": pid, "name": "gateway-stop" })).into_response()
            } else {
                server_err(format!("failed to signal gateway pid {pid}"))
            }
        }
        StopVerdict::NoRecord => action_conflict(
            "gateway-stop",
            None,
            "gateway_not_running",
            "no gateway.pid record for this home; nothing was signalled".to_owned(),
        ),
        StopVerdict::Dead(pid) => action_conflict(
            "gateway-stop",
            Some(pid),
            "gateway_not_running",
            format!("recorded gateway pid {pid} is not alive; nothing was signalled"),
        ),
        StopVerdict::AliveUnverified(pid) => action_conflict(
            "gateway-stop",
            Some(pid),
            "gateway_pid_unverified",
            format!(
                "recorded pid {pid} is alive but its cmdline is not a hermes-gateway; \
                 refusing to signal it"
            ),
        ),
    }
}

pub async fn restart_gateway(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let home = match resolve_home(&state, &uri) {
        Ok(home) => home,
        Err(e) => return e,
    };
    match current_stop_verdict(&home) {
        StopVerdict::Verified(pid) => {
            if !send_sigterm(pid) {
                return server_err(format!("failed to signal gateway pid {pid}"));
            }
            // Wait briefly for the holder to release the PID lock so the
            // spawned instance can take it; bounded, never panics.
            for _ in 0..40 {
                if !crate::pid_lock::pid_is_live(pid) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }
        StopVerdict::AliveUnverified(pid) => {
            return action_conflict(
                "gateway-restart",
                Some(pid),
                "gateway_pid_unverified",
                format!(
                    "recorded pid {pid} is alive but its cmdline is not a hermes-gateway; \
                     refusing to signal or replace it"
                ),
            );
        }
        StopVerdict::NoRecord | StopVerdict::Dead(_) => {}
    }
    match spawn_gateway(&home) {
        Ok(pid) => {
            Json(json!({ "ok": true, "pid": pid, "name": "gateway-restart" })).into_response()
        }
        Err(e) => e,
    }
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

/// Update check. The Rust daemon wires no remote release check, so this
/// reports the running build honestly: version from the cargo package,
/// HEAD sha when the tree is a git checkout, and no update claimed.
pub async fn check_hermes_update(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let _ = uri;
    let payload = state.status_payload();
    let mut head_sha: Option<String> = None;
    if let Ok(cwd) = std::env::current_dir() {
        head_sha = git_head_sha(&cwd);
    }
    if head_sha.is_none() {
        head_sha = git_head_sha(Path::new(env!("CARGO_MANIFEST_DIR")));
    }
    let install_method = if head_sha.is_some() { "git" } else { "unknown" };
    Json(json!({
        "install_method": install_method,
        "current_version": payload.version,
        "latest_version": null,
        "head_sha": head_sha,
        "behind": null,
        "update_available": false,
        "can_apply": false,
        "update_command": "",
        "message": "No remote update check is wired in the Rust daemon; this build reports itself only.",
        "channel": null,
        "branch": null,
        "source_version": null,
        "ahead_of_release": null,
        "checked_at": iso_now(),
    }))
    .into_response()
}

/// Applying an update is not wired in the Rust daemon: structured 409
/// (the SPA renders the refusal as a notice; success is never faked).
pub async fn update_hermes() -> Response {
    action_conflict(
        "hermes-update",
        None,
        "update_not_available_in_rust_daemon",
        "Hermes update is not available in the Rust daemon".to_owned(),
    )
}

pub async fn cancel_hermes_update() -> Response {
    action_conflict(
        "hermes-update",
        None,
        "update_not_available_in_rust_daemon",
        "Hermes update is not available in the Rust daemon".to_owned(),
    )
}

pub async fn update_active_work() -> Response {
    not_found("update active-work is not available in the Rust daemon")
}

pub async fn update_receipt() -> Response {
    not_found("No update receipt found (no `hermes update` run recorded).")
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

/// `GET /api/actions/{name}/status` — Python shape
/// `{name, running, exit_code, pid, lines}`. The Rust daemon spawns no
/// tracked background actions on this surface, so reads are honest:
/// not running, no exit code, log tail from the own profile when present.
pub async fn get_action_status(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(name): AxPath<String>,
) -> Response {
    let Some(file_name) = action_log_file(&name) else {
        return not_found(format!("Unknown action: {name}"));
    };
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
    let lines = tail_lines(&home.join("logs").join(file_name), requested.clamp(1, 2000));
    Json(json!({
        "name": name,
        "running": false,
        "exit_code": null,
        "pid": null,
        "lines": lines,
    }))
    .into_response()
}

/// Dispatching a named system action is not wired in the Rust daemon.
pub async fn dispatch_action(AxPath(name): AxPath<String>) -> Response {
    if action_log_file(&name).is_none() {
        return not_found(format!("Unknown action: {name}"));
    }
    action_conflict(
        &name,
        None,
        "not_available_in_rust_daemon",
        format!("action '{name}' is not available in the Rust daemon"),
    )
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
    if let Err(e) = write_config_file(&home, &config) {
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
    if let Err(e) = write_config_file(&home, &config) {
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
    if let Err(e) = write_config_file(&home, &config) {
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
    let db = home.join("cron.db");
    if !db.exists() {
        return Json(json!({ "delegations": [] })).into_response();
    }
    let store = match hermes_cron::CronStore::open(&db) {
        Ok(s) => s,
        Err(e) => return server_err(format!("open own cron.db: {e}")),
    };
    match store.list_delegations() {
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
    let db = home.join("cron.db");
    if !db.exists() {
        return not_found("no such delegation");
    }
    let store = match hermes_cron::CronStore::open(&db) {
        Ok(s) => s,
        Err(e) => return server_err(format!("open own cron.db: {e}")),
    };
    match store.get_delegation(&id) {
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
        write_config_file(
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
            kind: "hermes-gateway".to_owned(),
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

    #[test]
    fn stop_guard_verdicts_from_evidence_only() {
        let record = |pid: u32| PidRecord {
            pid,
            kind: "hermes-gateway".to_owned(),
            start_time: None,
            hermes_home: String::new(),
            argv: Vec::new(),
        };
        assert_eq!(stop_guard(None, None), StopVerdict::NoRecord);
        let dead = dead_pid();
        assert_eq!(
            stop_guard(Some(&record(dead)), Some("hermes-gateway")),
            StopVerdict::Dead(dead)
        );
        let own = std::process::id();
        assert_eq!(
            stop_guard(Some(&record(own)), Some("cargo test")),
            StopVerdict::AliveUnverified(own)
        );
        assert_eq!(
            stop_guard(Some(&record(own)), None),
            StopVerdict::AliveUnverified(own)
        );
        assert_eq!(
            stop_guard(Some(&record(own)), Some("/usr/bin/hermes-gateway run")),
            StopVerdict::Verified(own)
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

    #[tokio::test]
    async fn update_check_is_honest_and_apply_is_409() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let (status, body) = body_json(
            check_hermes_update(State(state.clone()), uri("/api/hermes/update/check")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body["current_version"]
                .as_str()
                .is_some_and(|v| !v.is_empty())
        );
        assert_eq!(body["latest_version"], Value::Null);
        assert_eq!(body["update_available"], false);
        assert_eq!(body["can_apply"], false);
        assert!(
            body["checked_at"]
                .as_str()
                .is_some_and(|v| v.ends_with('Z'))
        );
        let (status, body) = body_json(update_hermes().await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["ok"], false);
        assert_eq!(body["name"], "hermes-update");
        let (status, _) = body_json(cancel_hermes_update().await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        let (status, _) = body_json(update_receipt().await).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = body_json(update_active_work().await).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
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
        let (status, body) =
            body_json(dispatch_action(AxPath("hermes-update".to_owned())).await).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["ok"], false);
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
            // The store holds a writer flock; drop it before the handlers
            // open their own short-lived store on the same file.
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
}
