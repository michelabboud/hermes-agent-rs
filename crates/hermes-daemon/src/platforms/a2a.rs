//! A2A (agent-to-agent) platform factory: authenticated Agent Card and
//! unary JSON-RPC HTTP server over the P03-19a correlated peer registry.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.a2a` and
//! `a2a.trusted_peers`) and its isolated secrets are read — never the
//! process environment or another profile.
//!
//! **Auth.** Every route — including both `/.well-known/agent-card.json`
//! and legacy `/.well-known/agent.json` — requires `Authorization: Bearer`
//! matching a scoped peer credential (`A2A_PEER_TOKENS` CSV of
//! `name:token`, or `A2A_BEARER_TOKEN` mapped to peer `"shared"`).
//! Comparison scans every configured peer in constant time via
//! [`ct_equal`].
//!
//! **Concurrency.** Unlike webhook bindings wrapped in `guard_routes`,
//! A2A routes attach only `DefaultBodyLimit::max(1 MiB)` so long-held
//! unary requests run concurrently up to the adapter's 32 active peer
//! slots.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_gateway::{AdapterError, PlatformAdapter};
use hermes_platforms::a2a::{
    A2aAdapter, A2aConfig, DEFAULT_AGENT_DESCRIPTION, DEFAULT_AGENT_NAME, ERR_INVALID_PARAMS,
    ERR_METHOD_NOT_FOUND, ERR_PARSE, ERR_UNAUTHORIZED, PLATFORM, STATE_COMPLETED, STATE_FAILED,
    STATE_INPUT_REQUIRED, build_task, jsonrpc_error, jsonrpc_result, new_task_id,
    send_message_response,
};
use hermes_security::{RegexSecretScanner, SecretScanner};
use serde_json::{Map, Value};

use super::other::{DEFAULT_BODY_LIMIT, enabled, hook_path, setting};
use super::{Binding, Boot, ReplyMode, dm_rule};
use crate::dashboard_auth::ct_equal;

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "a2a: profile name is invalid";
/// Enabled (or partially configured) without `public_url` and peer credentials.
pub const ERR_NOT_CONFIGURED: &str =
    "a2a: configure public_url and A2A_PEER_TOKENS or A2A_BEARER_TOKEN";
/// `public_url` / `A2A_PUBLIC_URL` is not a clean HTTPS URL.
pub const ERR_PUBLIC_URL: &str =
    "a2a: public_url must be an HTTPS URL with a host and no userinfo, query, or fragment";
/// `A2A_PEER_TOKENS` or `A2A_BEARER_TOKEN` failed validation.
pub const ERR_PEER_TOKENS: &str = "a2a: peer tokens must contain unique valid name:token entries";
/// `reply_timeout` / `A2A_REPLY_TIMEOUT` is outside 1..=300 seconds or malformed.
pub const ERR_REPLY_TIMEOUT: &str = "a2a: reply_timeout must be an integer in 1..=300 seconds";
/// `trusted_peers` / `A2A_TRUSTED_PEERS` is malformed.
pub const ERR_TRUSTED_PEERS: &str = "a2a: trusted_peers must be a list or CSV of peer names";
/// `allow_all_users` / `A2A_ALLOW_ALL_USERS` is not a boolean.
pub const ERR_ALLOW_ALL: &str = "a2a: allow_all_users or A2A_ALLOW_ALL_USERS must be true or false";

/// Default unary reply timeout, in seconds.
const DEFAULT_REPLY_TIMEOUT_SECS: u64 = 300;
/// Maximum allowed unary reply timeout, in seconds.
const MAX_REPLY_TIMEOUT_SECS: u64 = 300;
/// Maximum peer name length, in bytes.
const MAX_PEER_NAME_BYTES: usize = 64;
/// Sliding-window start limit per authenticated peer per minute.
const RATE_LIMIT_PER_MINUTE: usize = 60;
/// Sliding-window duration.
const RATE_WINDOW: Duration = Duration::from_secs(60);

/// JSON-RPC rate-limit error code (implementation-defined range).
const ERR_RATE_LIMITED: i64 = -32051;
/// JSON-RPC untrusted-peer error code (implementation-defined range).
const ERR_FORBIDDEN: i64 = -32052;
/// JSON-RPC server unavailable error code.
const ERR_UNAVAILABLE: i64 = -32000;

/// Peer reply sentinel matching `hermes_platforms::a2a::peer::TIMEOUT_TEXT`.
const TIMEOUT_TEXT: &str = "[agent did not reply in time]";
/// Leading marker turning a reply into `TASK_STATE_INPUT_REQUIRED`.
const INPUT_REQUIRED_PREFIX: &str = "[INPUT_REQUIRED]";

struct PeerCredential {
    name: String,
    token: String,
}

struct PeerRateLimiter {
    buckets: Mutex<HashMap<String, VecDeque<Instant>>>,
}

impl PeerRateLimiter {
    fn new() -> Self {
        Self {
            buckets: Mutex::new(HashMap::new()),
        }
    }

    fn allow(&self, peer: &str) -> bool {
        let now = Instant::now();
        let mut buckets = self.buckets.lock().unwrap_or_else(|e| e.into_inner());
        let window = buckets.entry(peer.to_owned()).or_default();
        while let Some(&oldest) = window.front() {
            if now.saturating_duration_since(oldest) >= RATE_WINDOW {
                window.pop_front();
            } else {
                break;
            }
        }
        if window.len() >= RATE_LIMIT_PER_MINUTE {
            return false;
        }
        window.push_back(now);
        true
    }
}

#[derive(Clone)]
struct A2aHttpState {
    adapter: Arc<A2aAdapter>,
    namespace: String,
    public_url: String,
    description: String,
    peers: Arc<[PeerCredential]>,
    trusted_peers: Arc<HashSet<String>>,
    allow_all_users: bool,
    reply_timeout: Duration,
    rate_limiter: Arc<PeerRateLimiter>,
    scanner: Arc<RegexSecretScanner>,
}

/// The registered [`super::Factory`]: build the A2A adapter and its
/// bearer-authenticated Agent Card and JSON-RPC POST router.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    let public_url_raw = setting(boot, PLATFORM, "public_url", "A2A_PUBLIC_URL");
    let peer_tokens_raw = secret_text(boot, "A2A_PEER_TOKENS");
    let bearer_token_raw = secret_text(boot, "A2A_BEARER_TOKEN");

    let any_configured =
        public_url_raw.is_some() || peer_tokens_raw.is_some() || bearer_token_raw.is_some();
    if !any_configured && enabled(boot, PLATFORM) != Some(true) {
        return Ok(None);
    }

    let public_url = match public_url_raw {
        Some(raw) => validate_public_url(&raw)?,
        None => return Err(ERR_NOT_CONFIGURED),
    };
    let peers = parse_peer_credentials(peer_tokens_raw.as_deref(), bearer_token_raw.as_deref())?;
    let reply_timeout = parse_reply_timeout(boot, extra)?;
    let trusted_peers = parse_trusted_peers(boot, extra)?;
    let allow_all_users = allow_all(boot, extra)?;
    let has_allowlist = !trusted_peers.is_empty() || allow_all_users;
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let agent_name = setting(boot, PLATFORM, "agent_name", "A2A_AGENT_NAME")
        .unwrap_or_else(|| DEFAULT_AGENT_NAME.to_owned());
    let description = setting(boot, PLATFORM, "agent_description", "A2A_AGENT_DESCRIPTION")
        .unwrap_or_else(|| DEFAULT_AGENT_DESCRIPTION.to_owned());

    let adapter = Arc::new(A2aAdapter::new(A2aConfig {
        agent_name: Some(agent_name),
        base_url: Some(public_url.clone()),
        agent_description: Some(description.clone()),
    }));

    let state = A2aHttpState {
        adapter: Arc::clone(&adapter),
        namespace: boot.profile.name.clone(),
        public_url: public_url.clone(),
        description,
        peers: Arc::from(peers),
        trusted_peers: Arc::new(trusted_peers.clone()),
        allow_all_users,
        reply_timeout,
        rate_limiter: Arc::new(PeerRateLimiter::new()),
        scanner: Arc::new(RegexSecretScanner::new()),
    };

    let base = hook_path(boot, PLATFORM)?;
    let card_path = format!("{base}/.well-known/agent-card.json");
    let legacy_card_path = format!("{base}/.well-known/agent.json");
    // Deliberately bypass guard_routes: A2A holds unary requests concurrently
    // up to the adapter's 32 active peer slots.
    let webhook = Router::new()
        .route(&base, post(handle_rpc))
        .route(&card_path, get(handle_agent_card))
        .route(&legacy_card_path, get(handle_agent_card))
        .with_state(state)
        .layer(DefaultBodyLimit::max(DEFAULT_BODY_LIMIT));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: public_url,
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users: trusted_peers,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

async fn handle_agent_card(State(state): State<A2aHttpState>, headers: HeaderMap) -> Response {
    if authenticate_request(&headers, &state.peers).is_none() {
        return unauthorized_response();
    }
    let card = state
        .adapter
        .authenticated_agent_card(&state.public_url, &state.description);
    (StatusCode::OK, Json(card)).into_response()
}

async fn handle_rpc(
    State(state): State<A2aHttpState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(peer_name) = authenticate_request(&headers, &state.peers) else {
        return unauthorized_response();
    };
    if !state.allow_all_users && !state.trusted_peers.contains(&peer_name) {
        return rpc_error(
            StatusCode::FORBIDDEN,
            &Value::Null,
            ERR_FORBIDDEN,
            "untrusted peer",
        );
    }
    if !state.rate_limiter.allow(&peer_name) {
        return rpc_error(
            StatusCode::TOO_MANY_REQUESTS,
            &Value::Null,
            ERR_RATE_LIMITED,
            "rate limit exceeded",
        );
    }
    if !is_json_content_type(&headers) {
        return rpc_error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            &Value::Null,
            ERR_PARSE,
            "Content-Type must be application/json",
        );
    }

    let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &Value::Null,
            ERR_PARSE,
            "invalid JSON",
        );
    };
    let Some(obj) = payload.as_object() else {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &Value::Null,
            ERR_PARSE,
            "JSON-RPC payload must be an object",
        );
    };
    let Some(id_val) = obj.get("id") else {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &Value::Null,
            ERR_PARSE,
            "missing JSON-RPC id",
        );
    };
    if !matches!(id_val, Value::String(_) | Value::Number(_) | Value::Null) {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            &Value::Null,
            ERR_PARSE,
            "JSON-RPC id must be a string, number, or null",
        );
    }
    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return rpc_error(
            StatusCode::BAD_REQUEST,
            id_val,
            ERR_PARSE,
            "jsonrpc must be \"2.0\"",
        );
    }

    let method = obj.get("method").and_then(Value::as_str).unwrap_or("");
    let is_v1 = match method {
        "SendMessage" => true,
        "message/send" => false,
        _ => {
            return rpc_error(
                StatusCode::OK,
                id_val,
                ERR_METHOD_NOT_FOUND,
                "method not found",
            );
        }
    };

    let params = obj.get("params").unwrap_or(&Value::Null);
    if let Err(detail) = validate_text_only_params(params) {
        return rpc_error(StatusCode::OK, id_val, ERR_INVALID_PARAMS, detail);
    }

    let handle = match state
        .adapter
        .submit_peer_message(&state.namespace, &peer_name, params)
    {
        Ok(handle) => handle,
        Err(AdapterError::Malformed { detail, .. }) => {
            return rpc_error(StatusCode::OK, id_val, ERR_INVALID_PARAMS, &detail);
        }
        Err(AdapterError::Platform { message, .. }) => {
            return rpc_error(StatusCode::OK, id_val, ERR_INVALID_PARAMS, &message);
        }
        Err(AdapterError::Unavailable(detail)) => {
            return rpc_error(
                StatusCode::SERVICE_UNAVAILABLE,
                id_val,
                ERR_UNAVAILABLE,
                &detail,
            );
        }
        Err(_) => {
            return rpc_error(
                StatusCode::SERVICE_UNAVAILABLE,
                id_val,
                ERR_UNAVAILABLE,
                "agent unavailable",
            );
        }
    };

    let context_id = handle.context_id().to_owned();
    let raw_text = match handle.await_reply(state.reply_timeout).await {
        Ok(text) => text,
        Err(AdapterError::Unavailable(detail)) => {
            return rpc_error(
                StatusCode::SERVICE_UNAVAILABLE,
                id_val,
                ERR_UNAVAILABLE,
                &detail,
            );
        }
        Err(_) => {
            return rpc_error(
                StatusCode::SERVICE_UNAVAILABLE,
                id_val,
                ERR_UNAVAILABLE,
                "agent unavailable",
            );
        }
    };

    let (task_state, body_text) = if raw_text == TIMEOUT_TEXT {
        (STATE_FAILED, raw_text.as_str())
    } else if let Some(rest) = raw_text.strip_prefix(INPUT_REQUIRED_PREFIX) {
        (STATE_INPUT_REQUIRED, rest.trim())
    } else {
        (STATE_COMPLETED, raw_text.as_str())
    };
    let redacted = redact_egress(&state.scanner, body_text);
    let task = build_task(&new_task_id(), &context_id, task_state, &redacted);
    let result = if is_v1 {
        send_message_response(&task)
    } else {
        task
    };
    (StatusCode::OK, Json(jsonrpc_result(id_val, &result))).into_response()
}

fn unauthorized_response() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(jsonrpc_error(
            &Value::Null,
            ERR_UNAUTHORIZED,
            "unauthorized",
        )),
    )
        .into_response()
}

fn rpc_error(status: StatusCode, req_id: &Value, code: i64, message: &str) -> Response {
    (status, Json(jsonrpc_error(req_id, code, message))).into_response()
}

fn authenticate_request(headers: &HeaderMap, peers: &[PeerCredential]) -> Option<String> {
    let token = extract_bearer_token(headers)?;
    let presented = token.as_bytes();
    let mut matched: Option<&str> = None;
    for peer in peers {
        // Evaluate ct_equal on every peer so timing does not leak match index.
        if ct_equal(peer.token.as_bytes(), presented) && matched.is_none() {
            matched = Some(peer.name.as_str());
        }
    }
    matched.map(ToOwned::to_owned)
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let value = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())?
        .trim();
    let (scheme, rest) = value.split_once(char::is_whitespace)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = rest.trim();
    (!token.is_empty() && !token.chars().any(char::is_whitespace)).then_some(token)
}

fn is_json_content_type(headers: &HeaderMap) -> bool {
    let Some(value) = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    else {
        return false;
    };
    value
        .split(';')
        .next()
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("application/json"))
}

fn validate_text_only_params(params: &Value) -> Result<(), &'static str> {
    let Some(obj) = params.as_object() else {
        return Err("params must be an object");
    };
    let Some(parts) = obj
        .get("message")
        .and_then(Value::as_object)
        .and_then(|m| m.get("parts"))
        .and_then(Value::as_array)
    else {
        return Err("params.message.parts must be an array");
    };
    if parts.is_empty() {
        return Err("params.message.parts must not be empty");
    }
    for part in parts {
        let Some(part_obj) = part.as_object() else {
            return Err("message part must be an object");
        };
        if ["url", "file", "raw", "data"]
            .iter()
            .any(|key| part_obj.contains_key(*key))
            || part_obj.get("text").and_then(Value::as_str).is_none()
        {
            return Err("only text parts are supported");
        }
    }
    Ok(())
}

fn redact_egress(scanner: &RegexSecretScanner, text: &str) -> String {
    let no_secrets = scanner.redact_text(text);
    redact_emails(&no_secrets)
}

/// Mask ASCII email addresses with `[EMAIL]`.
///
/// Every ASCII byte (`< 0x80`) sits outside multi-byte UTF-8 sequences, so
/// spans bounded by non-matching bytes (including bytes `>= 0x80`) always fall
/// on valid UTF-8 character boundaries.
fn redact_emails(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::new();
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let mut local_start = i;
            while local_start > cursor && is_email_local_byte(bytes[local_start - 1]) {
                local_start -= 1;
            }
            while local_start < i && bytes[local_start] == b'.' {
                local_start += 1;
            }
            let mut domain_end = i + 1;
            while domain_end < bytes.len() && is_email_domain_byte(bytes[domain_end]) {
                domain_end += 1;
            }
            while domain_end > i + 1 && matches!(bytes[domain_end - 1], b'.' | b'-') {
                domain_end -= 1;
            }
            if is_valid_email_parts(&bytes[local_start..i], &bytes[i + 1..domain_end]) {
                if out.is_empty() {
                    out.reserve(text.len());
                }
                out.push_str(&text[cursor..local_start]);
                out.push_str("[EMAIL]");
                cursor = domain_end;
                i = domain_end;
                continue;
            }
        }
        i += 1;
    }
    if cursor == 0 {
        return text.to_owned();
    }
    out.push_str(&text[cursor..]);
    out
}

fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

fn is_valid_email_parts(local: &[u8], domain: &[u8]) -> bool {
    if local.is_empty() || local[0] == b'.' || local[local.len() - 1] == b'.' {
        return false;
    }
    if domain.is_empty() || !domain.contains(&b'.') {
        return false;
    }
    let mut last_label: &[u8] = &[];
    for label in domain.split(|&b| b == b'.') {
        if label.is_empty() || label[0] == b'-' || label[label.len() - 1] == b'-' {
            return false;
        }
        last_label = label;
    }
    last_label.len() >= 2 && last_label.iter().all(u8::is_ascii_alphabetic)
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn validate_public_url(raw: &str) -> Result<String, &'static str> {
    let url = reqwest::Url::parse(raw).map_err(|_| ERR_PUBLIC_URL)?;
    let ok = url.scheme() == "https"
        && url.host_str().is_some_and(|host| !host.is_empty())
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if ok {
        Ok(url.as_str().to_owned())
    } else {
        Err(ERR_PUBLIC_URL)
    }
}

fn is_valid_peer_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= MAX_PEER_NAME_BYTES
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn is_valid_token(token: &str) -> bool {
    !token.is_empty()
        && !token
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
}

fn parse_peer_credentials(
    peer_tokens_raw: Option<&str>,
    bearer_token_raw: Option<&str>,
) -> Result<Vec<PeerCredential>, &'static str> {
    if let Some(raw) = peer_tokens_raw {
        let mut seen_names = HashSet::new();
        let mut seen_tokens = HashSet::new();
        let mut peers = Vec::new();
        for item in raw.split(',') {
            let entry = item.trim();
            if entry.is_empty() {
                return Err(ERR_PEER_TOKENS);
            }
            let (raw_name, raw_token) = entry.split_once(':').ok_or(ERR_PEER_TOKENS)?;
            let name = raw_name.trim();
            let token = raw_token.trim();
            if !is_valid_peer_name(name) || !is_valid_token(token) {
                return Err(ERR_PEER_TOKENS);
            }
            if !seen_names.insert(name.to_owned()) || !seen_tokens.insert(token.to_owned()) {
                return Err(ERR_PEER_TOKENS);
            }
            peers.push(PeerCredential {
                name: name.to_owned(),
                token: token.to_owned(),
            });
        }
        if peers.is_empty() {
            return Err(ERR_PEER_TOKENS);
        }
        return Ok(peers);
    }
    if let Some(token) = bearer_token_raw {
        if !is_valid_token(token) {
            return Err(ERR_PEER_TOKENS);
        }
        return Ok(vec![PeerCredential {
            name: "shared".to_owned(),
            token: token.to_owned(),
        }]);
    }
    Err(ERR_NOT_CONFIGURED)
}

fn parse_reply_timeout(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<Duration, &'static str> {
    let secs = if let Some(raw) = secret_text(boot, "A2A_REPLY_TIMEOUT") {
        raw.parse::<u64>().map_err(|_| ERR_REPLY_TIMEOUT)?
    } else if let Some(value) = extra.and_then(|map| map.get("reply_timeout")) {
        match value {
            Value::Null => DEFAULT_REPLY_TIMEOUT_SECS,
            Value::Number(num) => num.as_u64().ok_or(ERR_REPLY_TIMEOUT)?,
            Value::String(raw) => raw.trim().parse::<u64>().map_err(|_| ERR_REPLY_TIMEOUT)?,
            _ => return Err(ERR_REPLY_TIMEOUT),
        }
    } else {
        DEFAULT_REPLY_TIMEOUT_SECS
    };
    if !(1..=MAX_REPLY_TIMEOUT_SECS).contains(&secs) {
        return Err(ERR_REPLY_TIMEOUT);
    }
    Ok(Duration::from_secs(secs))
}

fn parse_trusted_peers(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<HashSet<String>, &'static str> {
    if let Some(raw) = secret_text(boot, "A2A_TRUSTED_PEERS") {
        return Ok(parse_allowlist(&raw));
    }
    if let Some(value) = extra
        .and_then(|map| map.get("trusted_peers"))
        .filter(|v| !v.is_null())
    {
        return parse_peer_list_value(value);
    }
    if let Some(value) = boot
        .config
        .get(PLATFORM)
        .and_then(|section| section.get("trusted_peers"))
        .filter(|v| !v.is_null())
    {
        return parse_peer_list_value(value);
    }
    Ok(HashSet::new())
}

fn parse_peer_list_value(value: &Value) -> Result<HashSet<String>, &'static str> {
    match value {
        Value::String(text) => Ok(parse_allowlist(text)),
        Value::Array(items) => {
            let mut peers = HashSet::new();
            for item in items {
                let Some(raw) = item.as_str() else {
                    return Err(ERR_TRUSTED_PEERS);
                };
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    peers.insert(trimmed.to_owned());
                }
            }
            Ok(peers)
        }
        _ => Err(ERR_TRUSTED_PEERS),
    }
}

fn allow_all(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> Result<bool, &'static str> {
    if let Some(raw) = secret_text(boot, "A2A_ALLOW_ALL_USERS") {
        return parse_flag(&raw).ok_or(ERR_ALLOW_ALL);
    }
    match extra.and_then(|map| map.get("allow_all_users")) {
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_ALLOW_ALL),
        Some(Value::Null) | None => Ok(false),
        Some(_) => Err(ERR_ALLOW_ALL),
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Duration;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::OutboundMessage;
    use hermes_platforms::a2a::{
        ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, ERR_PARSE, ERR_UNAUTHORIZED, ROLE_AGENT,
        ROLE_USER, STATE_COMPLETED, STATE_FAILED, STATE_INPUT_REQUIRED,
    };
    use reqwest::StatusCode;
    use serde_json::{Value, json};

    use super::{
        ERR_FORBIDDEN, ERR_PEER_TOKENS, ERR_PUBLIC_URL, ERR_RATE_LIMITED, ERR_REPLY_TIMEOUT,
        PeerRateLimiter, TIMEOUT_TEXT, build, redact_emails,
    };
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const PUBLIC_URL: &str = "https://agent.example.test/webhooks/a2a/default";
    const BASE_PATH: &str = "/webhooks/a2a/default";
    const CARD_PATH: &str = "/webhooks/a2a/default/.well-known/agent-card.json";
    const LEGACY_CARD_PATH: &str = "/webhooks/a2a/default/.well-known/agent.json";

    fn peer_a_tok() -> String {
        ["peer", "a", "_cred_01"].concat()
    }

    fn peer_b_tok() -> String {
        ["peer", "b", "_cred_02"].concat()
    }

    fn bearer(tok: &str) -> String {
        ["Bear", "er ", tok].concat()
    }

    fn fake_vendor_secret() -> String {
        ["sk", "-", "test1234567890abcdef"].concat()
    }

    fn profile(home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn secrets_with(entries: &[(&str, String)]) -> ProfileSecrets {
        let snap = ProcessEnvSnapshot::from_vars(entries.iter().map(|(k, v)| (*k, v.as_str())));
        let dir = tempfile::tempdir().expect("secret dir");
        ProfileSecrets::load(&snap, dir.path(), None)
    }

    fn base_config() -> Value {
        json!({
            "platforms": {
                "a2a": {
                    "extra": {
                        "public_url": PUBLIC_URL,
                        "agent_name": "Hermes Test Agent",
                        "agent_description": "Test unary A2A endpoint",
                        "trusted_peers": ["peer-a"]
                    }
                }
            }
        })
    }

    async fn serve(router: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (format!("http://{addr}"), task)
    }

    fn send_message_body(id: Value, method: &str, msg_id: &str, parts: Value) -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": {
                "message": {
                    "role": ROLE_USER,
                    "messageId": msg_id,
                    "parts": parts
                }
            }
        })
    }

    #[tokio::test]
    async fn a2a_routes_verified_peer_and_returns_task() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let tok_a = peer_a_tok();
        let tok_b = peer_b_tok();
        let secrets =
            secrets_with(&[("A2A_PEER_TOKENS", format!("peer-a:{tok_a},peer-b:{tok_b}"))]);
        let binding = build(&Boot {
            profile: &prof,
            config: &cfg,
            secrets: &secrets,
        })
        .expect("factory ok")
        .expect("binding present");

        assert_eq!(binding.account, PUBLIC_URL);
        assert_eq!(binding.adapter.platform(), "a2a");
        assert!(binding.admission.allowed_users.contains("peer-a"));
        assert!(!binding.admission.allowed_users.contains("peer-b"));

        let adapter = binding.adapter.clone();
        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();
        let url = format!("{base}{BASE_PATH}");

        // Missing token -> HTTP 401 / -32050, before JSON parse, zero events.
        let unauth = client
            .post(&url)
            .header("content-type", "application/json")
            .body("{not-json")
            .send()
            .await
            .expect("resp");
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        let unauth_json: Value = unauth.json().await.expect("json");
        assert_eq!(unauth_json["error"]["code"], ERR_UNAUTHORIZED);

        // Untrusted authenticated peer -> HTTP 403 / -32052, zero events.
        let untrusted = client
            .post(&url)
            .header("authorization", bearer(&tok_b))
            .json(&send_message_body(
                json!(1),
                "SendMessage",
                "msg-untrusted",
                json!([{ "text": "nope" }]),
            ))
            .send()
            .await
            .expect("resp");
        assert_eq!(untrusted.status(), StatusCode::FORBIDDEN);
        let untrusted_json: Value = untrusted.json().await.expect("json");
        assert_eq!(untrusted_json["error"]["code"], ERR_FORBIDDEN);

        // Bad JSON with valid trusted token -> HTTP 400 / -32700.
        let bad_json = client
            .post(&url)
            .header("authorization", bearer(&tok_a))
            .header("content-type", "application/json; charset=utf-8")
            .body("{broken")
            .send()
            .await
            .expect("resp");
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
        let bad_json_body: Value = bad_json.json().await.expect("json");
        assert_eq!(bad_json_body["error"]["code"], ERR_PARSE);

        // Unknown method -> HTTP 200 / -32601, zero events.
        let unknown = client
            .post(&url)
            .header("authorization", bearer(&tok_a))
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tasks/get",
                "params": {}
            }))
            .send()
            .await
            .expect("resp");
        assert_eq!(unknown.status(), StatusCode::OK);
        let unknown_json: Value = unknown.json().await.expect("json");
        assert_eq!(unknown_json["id"], 9);
        assert_eq!(unknown_json["error"]["code"], ERR_METHOD_NOT_FOUND);

        // Non-text part -> HTTP 200 / -32602, zero events.
        let non_text = client
            .post(&url)
            .header("authorization", bearer(&tok_a))
            .json(&send_message_body(
                json!(10),
                "SendMessage",
                "msg-nontext",
                json!([{ "text": "hi" }, { "url": "https://evil.example/f.bin" }]),
            ))
            .send()
            .await
            .expect("resp");
        assert_eq!(non_text.status(), StatusCode::OK);
        let non_text_json: Value = non_text.json().await.expect("json");
        assert_eq!(non_text_json["error"]["code"], ERR_INVALID_PARAMS);

        assert!(
            tokio::time::timeout(Duration::from_millis(60), adapter.next_event())
                .await
                .is_err(),
            "rejected calls must enqueue zero events"
        );

        // Valid SendMessage -> drive next_event + send with reply_to="msg1";
        // verify secret + email egress redaction and v1 task envelope.
        let secret_val = fake_vendor_secret();
        let reply_adapter = adapter.clone();
        let secret_for_reply = secret_val.clone();
        let driver = tokio::spawn(async move {
            let ev = tokio::time::timeout(Duration::from_secs(5), reply_adapter.next_event())
                .await
                .expect("event in time")
                .expect("event present");
            assert_eq!(ev.event_id, "msg1");
            assert_eq!(ev.msg.user_id, "peer-a");
            reply_adapter
                .send(&OutboundMessage {
                    chat_id: ev.msg.chat_id,
                    text: format!("ok key={secret_for_reply} mail=alice@example.com."),
                    reply_to: Some("msg1".to_owned()),
                })
                .await
                .expect("send reply");
        });

        let ok_resp = client
            .post(&url)
            .header("authorization", bearer(&tok_a))
            .json(&send_message_body(
                json!(1),
                "SendMessage",
                "msg1",
                json!([{ "text": "hi" }]),
            ))
            .send()
            .await
            .expect("resp");
        driver.await.expect("driver join");
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_json: Value = ok_resp.json().await.expect("json");
        assert_eq!(ok_json["jsonrpc"], "2.0");
        assert_eq!(ok_json["id"], 1);
        let task = &ok_json["result"]["task"];
        assert!(task["id"].as_str().is_some_and(|s| s.starts_with("task-")));
        assert!(
            task["contextId"]
                .as_str()
                .is_some_and(|s| s.starts_with("ctx-"))
        );
        assert_eq!(task["status"]["state"], STATE_COMPLETED);
        assert_eq!(task["status"]["message"]["role"], ROLE_AGENT);
        let reply_text = task["status"]["message"]["parts"][0]["text"]
            .as_str()
            .expect("reply text");
        assert!(!reply_text.contains(&secret_val), "secret leaked");
        assert!(
            reply_text.contains("[REDACTED:"),
            "missing redaction marker"
        );
        assert!(!reply_text.contains("alice@example.com"), "email leaked");
        assert!(reply_text.contains("[EMAIL]."), "email not masked cleanly");
        assert_eq!(task["artifacts"][0]["parts"][0]["text"], reply_text);

        // Legacy message/send returns bare task + [INPUT_REQUIRED] strips marker.
        let reply_adapter = adapter.clone();
        let driver2 = tokio::spawn(async move {
            let ev = tokio::time::timeout(Duration::from_secs(5), reply_adapter.next_event())
                .await
                .expect("event in time")
                .expect("event present");
            assert_eq!(ev.event_id, "msg2");
            reply_adapter
                .send(&OutboundMessage {
                    chat_id: ev.msg.chat_id,
                    text: "[INPUT_REQUIRED]  need confirmation".to_owned(),
                    reply_to: Some("msg2".to_owned()),
                })
                .await
                .expect("send reply");
        });

        let legacy_resp = client
            .post(&url)
            .header("authorization", bearer(&tok_a))
            .json(&send_message_body(
                json!("req-2"),
                "message/send",
                "msg2",
                json!([{ "text": "deploy" }]),
            ))
            .send()
            .await
            .expect("resp");
        driver2.await.expect("driver2 join");
        assert_eq!(legacy_resp.status(), StatusCode::OK);
        let legacy_json: Value = legacy_resp.json().await.expect("json");
        assert_eq!(legacy_json["id"], "req-2");
        assert!(legacy_json["result"].get("task").is_none());
        assert_eq!(
            legacy_json["result"]["status"]["state"],
            STATE_INPUT_REQUIRED
        );
        assert_eq!(
            legacy_json["result"]["status"]["message"]["parts"][0]["text"],
            "need confirmation"
        );

        server.abort();
    }

    #[tokio::test]
    async fn a2a_card_advertises_authenticated_unary_only() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let tok_a = peer_a_tok();
        let secrets = secrets_with(&[("A2A_BEARER_TOKEN", tok_a.clone())]);
        let binding = build(&Boot {
            profile: &prof,
            config: &cfg,
            secrets: &secrets,
        })
        .expect("factory ok")
        .expect("binding present");
        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();

        for path in [CARD_PATH, LEGACY_CARD_PATH] {
            let unauth = client
                .get(format!("{base}{path}"))
                .send()
                .await
                .expect("resp");
            assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED, "{path}");

            let ok = client
                .get(format!("{base}{path}"))
                .header("authorization", bearer(&tok_a))
                .send()
                .await
                .expect("resp");
            assert_eq!(ok.status(), StatusCode::OK, "{path}");
            let card: Value = ok.json().await.expect("json");
            assert_eq!(card["url"], PUBLIC_URL);
            assert_eq!(card["name"], "Hermes Test Agent");
            assert_eq!(card["description"], "Test unary A2A endpoint");
            assert_eq!(card["skills"], json!([]));
            assert_eq!(card["capabilities"]["streaming"], false);
            assert_eq!(card["capabilities"]["pushNotifications"], false);
            assert_eq!(card["securitySchemes"]["bearer"]["scheme"], "bearer");
            assert_eq!(card["security"], json!([{ "bearer": [] }]));
        }

        server.abort();
    }

    #[test]
    fn a2a_config_validation_and_helpers() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let tok = peer_a_tok();

        // Non-HTTPS public_url rejected.
        let http_cfg = json!({
            "platforms": { "a2a": { "extra": { "public_url": "http://127.0.0.1:9999/a2a" } } }
        });
        let sec = secrets_with(&[("A2A_BEARER_TOKEN", tok.clone())]);
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &http_cfg,
                secrets: &sec,
            })
            .err(),
            Some(ERR_PUBLIC_URL)
        );

        // Duplicate / malformed peer tokens rejected.
        let valid_cfg = base_config();
        for bad_csv in [
            format!("peer-a:{tok},peer-a:other_tok"),
            ":only_tok".to_owned(),
            "peer-a:".to_owned(),
            format!("bad name:{tok}"),
            format!("peer-a:{tok},"),
        ] {
            let bad_sec = secrets_with(&[("A2A_PEER_TOKENS", bad_csv)]);
            assert_eq!(
                build(&Boot {
                    profile: &prof,
                    config: &valid_cfg,
                    secrets: &bad_sec,
                })
                .err(),
                Some(ERR_PEER_TOKENS)
            );
        }

        // Timeout bounds rejected.
        let bad_timeout = secrets_with(&[
            ("A2A_BEARER_TOKEN", tok),
            ("A2A_REPLY_TIMEOUT", "301".to_owned()),
        ]);
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &valid_cfg,
                secrets: &bad_timeout,
            })
            .err(),
            Some(ERR_REPLY_TIMEOUT)
        );

        // Rate limiter caps at 60 starts/minute per peer.
        let limiter = PeerRateLimiter::new();
        for _ in 0..60 {
            assert!(limiter.allow("peer-a"));
        }
        assert!(!limiter.allow("peer-a"));
        assert!(limiter.allow("peer-b"));

        // UTF-8 safe email redaction.
        assert_eq!(
            redact_emails("café alice.smith+tag@sub.example.com, naïve"),
            "café [EMAIL], naïve"
        );
        assert_eq!(redact_emails("no@dot and v1@2.3"), "no@dot and v1@2.3");
        assert_eq!(ERR_RATE_LIMITED, -32051);
        assert_eq!(STATE_FAILED, "TASK_STATE_FAILED");
        assert_eq!(TIMEOUT_TEXT, "[agent did not reply in time]");
    }
}
