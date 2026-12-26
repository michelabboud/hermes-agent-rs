//! Profile-scoped desktop Settings credential-vault RPC seam (Plan 08 G2h).
//!
//! Covers `vault.list`, `vault.sources`, `vault.add`, `vault.update`, and
//! `vault.remove`. Storage, encryption, locking, and OS keychain access live
//! behind [`VaultRpcBackend`], so `hermes-tui-gateway` opens no database or
//! vault file directly.
//!
//! Security invariants:
//! - Every request is bound to the served profile (`AppState::check_profile`);
//!   unregistered or non-desktop (`PeerKind::Legacy`) connected peers are
//!   rejected with `4009`.
//! - `vault.remove` requires an explicit boolean UI confirmation
//!   (`confirm: true`). No agent tool exposes removal.
//! - Secret fields never enter replay rings, events, session `messages`,
//!   logs, or `Debug` output, and backend error messages/data are scrubbed
//!   before leaving the gateway.
//! - Responses from `vault.list`, `vault.sources`, `vault.add`,
//!   `vault.update`, and `vault.remove` are rebuilt through explicit
//!   metadata-only allowlists so a backend cannot leak secret fields.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{AppState, PeerId, PeerKind, RpcError, RpcResult};

/// Upstream JSON-RPC error code for vault validation and backend failures
/// (`tui_gateway/methods_vault.py`).
pub const VAULT_ERROR_CODE: i64 = 5095;

const VAULT_KINDS: &[&str] = &["login", "payment", "address"];
const LOGIN_IDENTIFIER_TYPES: &[&str] = &["email", "phone", "username"];
const PAYMENT_FIELDS: &[&str] = &[
    "card_number",
    "cardholder_name",
    "exp_month",
    "exp_year",
    "cvc",
    "billing_postal_code",
];
const REQUIRED_PAYMENT_FIELDS: &[&str] = &["card_number", "exp_month", "exp_year", "cvc"];
const ADDRESS_FIELDS: &[&str] = &[
    "address_line1",
    "address_line2",
    "city",
    "state",
    "postal_code",
    "country",
];
const REQUIRED_ADDRESS_FIELDS: &[&str] = &["address_line1", "city", "postal_code", "country"];
const SENSITIVE_KEY_PREFIXES: &[&str] = &[
    "password",
    "otp_secret",
    "card_number",
    "cvc",
    "secret",
    "master_password",
    "api_key",
    "token",
];

/// Injected backend for desktop Settings vault RPCs.
///
/// Implementations are responsible for locking, encryption, profile isolation
/// (rejecting cross-profile item IDs), and honest backend/keychain status.
pub trait VaultRpcBackend: Send + Sync {
    /// Metadata-only listing (`{"items": [...]}`) for `profile`.
    fn list(&self, profile: &str) -> RpcResult<Value>;
    /// Per-backend availability and lock state (`{"sources": [...]}`) for `profile`.
    fn sources(&self, profile: &str) -> RpcResult<Value>;
    /// Create a local vault item for `profile`; returns `{"id": "..."}` only.
    fn add(&self, profile: &str, params: &Value) -> RpcResult<Value>;
    /// Update a local vault item in place for `profile`; returns `{"id": "..."}` only.
    fn update(&self, profile: &str, params: &Value) -> RpcResult<Value>;
    /// Remove a local vault item by exact id for `profile`; returns `{"removed": bool}`.
    fn remove(&self, profile: &str, id: &str, confirmed: bool) -> RpcResult<Value>;
}

/// Truthful metadata row for one vault source (`vault.sources`).
///
/// When the OS keychain feature is unavailable, backends report
/// `key_storage: Some("file")`, `keychain_available: Some(false)`, and a
/// named `keychain_error` while leaving the encrypted-file local vault enabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultSourceStatus {
    pub name: String,
    pub display_name: String,
    pub enabled: bool,
    pub needs_unlock: bool,
    pub unlocked: bool,
    pub installed: bool,
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_storage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keychain_available: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keychain_error: Option<String>,
}

fn vault_err(message: impl Into<String>) -> RpcError {
    RpcError::new(VAULT_ERROR_CODE, message)
}

fn backend_unavailable_err() -> RpcError {
    RpcError::with_data(
        VAULT_ERROR_CODE,
        "credential vault backend is not configured",
        json!({"available": false, "reason": "backend_unavailable"}),
    )
}

fn validate_basic_origin(raw: &str) -> RpcResult<String> {
    let value = raw.trim();
    if value.is_empty() {
        return Err(vault_err("origin is required"));
    }
    let Some((scheme, rest)) = value.split_once("://") else {
        return Err(vault_err("origin must include a scheme"));
    };
    if scheme.is_empty()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
    {
        return Err(vault_err("origin scheme is invalid"));
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains(char::is_whitespace) {
        return Err(vault_err("could not parse origin"));
    }
    if authority.contains('@') {
        return Err(vault_err("origin must not contain credentials"));
    }
    Ok(value.to_owned())
}

fn collect_secret_strings(map: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for value in map.values() {
        collect_value_strings(value, &mut out);
    }
    out.sort_by_key(|s| std::cmp::Reverse(s.len()));
    out.dedup();
    out
}

fn collect_value_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) if text.len() >= 3 => out.push(text.clone()),
        Value::Array(items) => {
            for item in items {
                collect_value_strings(item, out);
            }
        }
        Value::Object(map) => {
            for item in map.values() {
                collect_value_strings(item, out);
            }
        }
        _ => {}
    }
}

/// Defensively remove exact secret substrings and `key=value` / `key: value`
/// echoes of sensitive fields from any text leaving a vault RPC handler.
pub(crate) fn scrub_secret_from_text(text: &str, secret_values: &[String]) -> String {
    let mut scrubbed = text.to_owned();
    for value in secret_values {
        if value.len() >= 3 && scrubbed.contains(value.as_str()) {
            scrubbed = scrubbed.replace(value.as_str(), "[REDACTED]");
        }
    }
    redact_key_value_echoes(&scrubbed)
}

fn redact_key_value_echoes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut idx = 0usize;
    let bytes = text.as_bytes();
    while idx < bytes.len() {
        let rest = &text[idx..];
        let matched_key = SENSITIVE_KEY_PREFIXES.iter().copied().find(|prefix| {
            let at_boundary =
                idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_';
            at_boundary
                && rest.len() >= prefix.len()
                && rest.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
        });
        if let Some(prefix) = matched_key {
            let mut cursor = idx + prefix.len();
            // Skip optional quote after JSON key name.
            if cursor < bytes.len() && matches!(bytes[cursor], b'\'' | b'"') {
                cursor += 1;
            }
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if cursor < bytes.len() && matches!(bytes[cursor], b':' | b'=') {
                cursor += 1;
                while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                    cursor += 1;
                }
                out.push_str(&text[idx..cursor]);
                if cursor < bytes.len() && matches!(bytes[cursor], b'\'' | b'"') {
                    let quote = bytes[cursor];
                    out.push(quote as char);
                    cursor += 1;
                    while cursor < bytes.len() && bytes[cursor] != quote {
                        cursor += 1;
                    }
                    out.push_str("[REDACTED]");
                    if cursor < bytes.len() {
                        out.push(quote as char);
                        cursor += 1;
                    }
                } else {
                    let start = cursor;
                    while cursor < bytes.len()
                        && !bytes[cursor].is_ascii_whitespace()
                        && !matches!(bytes[cursor], b',' | b';' | b')' | b'}' | b']')
                    {
                        cursor += 1;
                    }
                    if cursor > start {
                        out.push_str("[REDACTED]");
                    }
                }
                idx = cursor;
                continue;
            }
        }
        let ch = rest.chars().next().expect("idx < bytes.len()");
        out.push(ch);
        idx += ch.len_utf8();
    }
    out
}

fn scrub_value(value: Value, secret_values: &[String]) -> Value {
    match value {
        Value::String(text) => Value::String(scrub_secret_from_text(&text, secret_values)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|v| scrub_value(v, secret_values))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(k, v)| (k, scrub_value(v, secret_values)))
                .collect(),
        ),
        other => other,
    }
}

fn scrub_error(error: RpcError, secret_values: &[String]) -> RpcError {
    RpcError {
        code: error.code,
        message: scrub_secret_from_text(&error.message, secret_values),
        data: error.data.map(|data| scrub_value(data, secret_values)),
    }
}

fn parse_add_params(params: &Map<String, Value>) -> RpcResult<(Value, Vec<String>)> {
    let secret_obj = match params.get("secret") {
        Some(Value::Object(map)) if !map.is_empty() => map,
        _ => return Err(vault_err("secret payload is required")),
    };
    let secret_values = collect_secret_strings(secret_obj);

    let kind = match params.get("kind").and_then(Value::as_str) {
        Some(k) if VAULT_KINDS.contains(&k) => k,
        _ => {
            return Err(vault_err(
                "unknown vault kind (expected one of login, payment, address)",
            ));
        }
    };
    let label = match params.get("label") {
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(vault_err("label is required"));
            }
            trimmed.to_owned()
        }
        _ => return Err(vault_err("label is required")),
    };
    let origin = match params.get("origin") {
        None | Some(Value::Null) => {
            if kind == "login" {
                return Err(vault_err("origin is required for login items"));
            }
            None
        }
        Some(Value::String(raw)) if raw.trim().is_empty() => {
            if kind == "login" {
                return Err(vault_err("origin is required for login items"));
            }
            None
        }
        Some(Value::String(raw)) => Some(validate_basic_origin(raw)?),
        Some(_) => return Err(vault_err("origin must be a string")),
    };

    let mut clean_secret = Map::new();
    match kind {
        "login" => {
            let id_type = match secret_obj.get("identifier_type").and_then(Value::as_str) {
                Some(t) if LOGIN_IDENTIFIER_TYPES.contains(&t.trim()) => t.trim(),
                _ => {
                    return Err(vault_err(
                        "identifier_type must be one of email, phone, username",
                    ));
                }
            };
            let identifier = match secret_obj.get("identifier").and_then(Value::as_str) {
                Some(s) if !s.trim().is_empty() => s.trim(),
                _ => return Err(vault_err("login items require identifier and password")),
            };
            let password = match secret_obj.get("password").and_then(Value::as_str) {
                Some(s) if !s.is_empty() => s,
                _ => return Err(vault_err("login items require identifier and password")),
            };
            clean_secret.insert("identifier_type".to_owned(), json!(id_type));
            clean_secret.insert("identifier".to_owned(), json!(identifier));
            clean_secret.insert("password".to_owned(), json!(password));
            match secret_obj.get("otp_secret") {
                None | Some(Value::Null) => {}
                Some(Value::String(seed)) => {
                    let trimmed = seed.trim();
                    if !trimmed.is_empty() {
                        clean_secret.insert("otp_secret".to_owned(), json!(trimmed));
                    }
                }
                Some(_) => return Err(vault_err("otp_secret must be a string")),
            }
        }
        "payment" | "address" => {
            let (allowed, required) = if kind == "payment" {
                (PAYMENT_FIELDS, REQUIRED_PAYMENT_FIELDS)
            } else {
                (ADDRESS_FIELDS, REQUIRED_ADDRESS_FIELDS)
            };
            for field in allowed {
                match secret_obj.get(*field) {
                    None | Some(Value::Null) => {}
                    Some(Value::String(val)) => {
                        if !val.trim().is_empty() {
                            clean_secret.insert((*field).to_owned(), json!(val));
                        }
                    }
                    Some(_) => {
                        return Err(vault_err(format!("{field} must be a string")));
                    }
                }
            }
            let missing: Vec<&str> = required
                .iter()
                .copied()
                .filter(|field| !clean_secret.contains_key(*field))
                .collect();
            if !missing.is_empty() {
                return Err(vault_err(format!(
                    "{kind} items require {}",
                    missing.join(", ")
                )));
            }
        }
        _ => return Err(vault_err("unknown vault kind")),
    }

    let mut normalized = Map::new();
    normalized.insert("kind".to_owned(), json!(kind));
    normalized.insert("label".to_owned(), json!(label));
    normalized.insert(
        "origin".to_owned(),
        origin.map_or(Value::Null, Value::String),
    );
    normalized.insert("secret".to_owned(), Value::Object(clean_secret));
    Ok((Value::Object(normalized), secret_values))
}

fn parse_update_params(params: &Map<String, Value>) -> RpcResult<(Value, Vec<String>)> {
    let secret_obj = match params.get("secret") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => return Err(vault_err("secret must be an object")),
    };
    let secret_values = secret_obj.map(collect_secret_strings).unwrap_or_default();

    let id = match params.get("id").and_then(Value::as_str) {
        Some(raw) if !raw.trim().is_empty() => raw.trim().to_owned(),
        _ => return Err(vault_err("id is required")),
    };

    let mut normalized = Map::new();
    normalized.insert("id".to_owned(), json!(id));

    match params.get("label") {
        None | Some(Value::Null) => {}
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(vault_err("label is required"));
            }
            normalized.insert("label".to_owned(), json!(trimmed));
        }
        Some(_) => return Err(vault_err("label must be a string")),
    }

    match params.get("origin") {
        None | Some(Value::Null) => {}
        Some(Value::String(raw)) => {
            if raw.trim().is_empty() {
                normalized.insert("origin".to_owned(), json!(""));
            } else {
                normalized.insert("origin".to_owned(), json!(validate_basic_origin(raw)?));
            }
        }
        Some(_) => return Err(vault_err("origin must be a string")),
    }

    let mut clean_secret = Map::new();
    if let Some(secret_map) = secret_obj {
        for (key, value) in secret_map {
            match key.as_str() {
                "identifier_type" => match value {
                    Value::String(t) if LOGIN_IDENTIFIER_TYPES.contains(&t.trim()) => {
                        clean_secret.insert(key.clone(), json!(t.trim()));
                    }
                    _ => {
                        return Err(vault_err(
                            "identifier_type must be one of email, phone, username",
                        ));
                    }
                },
                "identifier" => match value {
                    Value::String(s) if !s.trim().is_empty() => {
                        clean_secret.insert(key.clone(), json!(s.trim()));
                    }
                    _ => {
                        return Err(vault_err("login items require identifier and password"));
                    }
                },
                "password" => match value {
                    Value::String(s) if !s.is_empty() => {
                        clean_secret.insert(key.clone(), json!(s));
                    }
                    _ => {
                        return Err(vault_err("login items require identifier and password"));
                    }
                },
                "otp_secret" => match value {
                    Value::Null => {
                        clean_secret.insert(key.clone(), Value::Null);
                    }
                    Value::String(s) => {
                        clean_secret.insert(key.clone(), json!(s.trim()));
                    }
                    _ => return Err(vault_err("otp_secret must be a string or null")),
                },
                field if PAYMENT_FIELDS.contains(&field) || ADDRESS_FIELDS.contains(&field) => {
                    match value {
                        Value::Null => {
                            clean_secret.insert(key.clone(), Value::Null);
                        }
                        Value::String(s) => {
                            clean_secret.insert(key.clone(), json!(s));
                        }
                        _ => return Err(vault_err(format!("{field} must be a string or null"))),
                    }
                }
                _ => {
                    // Drop unknown secret keys (matching upstream VaultStore._validated).
                }
            }
        }
    }
    if !clean_secret.is_empty() {
        normalized.insert("secret".to_owned(), Value::Object(clean_secret));
    }
    Ok((Value::Object(normalized), secret_values))
}

fn sanitize_id_result(raw: Value) -> RpcResult<Value> {
    let Some(id) = raw
        .as_object()
        .and_then(|obj| obj.get("id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return Err(vault_err("vault backend returned an invalid item id"));
    };
    Ok(json!({"id": id}))
}

fn sanitize_remove_result(raw: Value) -> RpcResult<Value> {
    let Some(removed) = raw
        .as_object()
        .and_then(|obj| obj.get("removed"))
        .and_then(Value::as_bool)
    else {
        return Err(vault_err("vault backend returned an invalid remove result"));
    };
    Ok(json!({"removed": removed}))
}

fn sanitize_list_result(raw: Value) -> RpcResult<Value> {
    let Some(items) = raw
        .as_object()
        .and_then(|obj| obj.get("items"))
        .and_then(Value::as_array)
    else {
        return Err(vault_err("vault backend returned an invalid item listing"));
    };
    let mut sanitized = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(vault_err("vault backend returned an invalid item entry"));
        };
        let Some(id) = obj
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return Err(vault_err("vault backend returned an invalid item id"));
        };
        let Some(kind) = obj
            .get("kind")
            .and_then(Value::as_str)
            .filter(|k| VAULT_KINDS.contains(k))
        else {
            return Err(vault_err("vault backend returned an invalid item kind"));
        };
        let Some(label) = obj.get("label").and_then(Value::as_str) else {
            return Err(vault_err("vault backend returned an invalid item label"));
        };
        let origin = match obj.get("origin") {
            None | Some(Value::Null) => Value::Null,
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(_) => return Err(vault_err("vault backend returned an invalid item origin")),
        };
        let created_at = obj
            .get("created_at")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let backend = obj
            .get("backend")
            .and_then(Value::as_str)
            .ok_or_else(|| vault_err("vault backend returned an item without backend name"))?
            .to_owned();
        let mut row = Map::new();
        row.insert("id".to_owned(), json!(id));
        row.insert("kind".to_owned(), json!(kind));
        row.insert("label".to_owned(), json!(label));
        row.insert("origin".to_owned(), origin);
        row.insert("created_at".to_owned(), json!(created_at));
        row.insert("backend".to_owned(), json!(backend));
        if kind == "login" {
            if let Some(identifier) = obj.get("identifier").and_then(Value::as_str) {
                row.insert("identifier".to_owned(), json!(identifier));
            }
            if let Some(identifier_type) = obj.get("identifier_type").and_then(Value::as_str) {
                row.insert("identifier_type".to_owned(), json!(identifier_type));
            }
        }
        if let Some(has_otp) = obj.get("has_otp").and_then(Value::as_bool) {
            row.insert("has_otp".to_owned(), json!(has_otp));
        }
        if let Some(Value::Array(origins)) = obj.get("allowed_origins") {
            let clean: Vec<Value> = origins
                .iter()
                .filter_map(Value::as_str)
                .map(|s| Value::String(s.to_owned()))
                .collect();
            if !clean.is_empty() {
                row.insert("allowed_origins".to_owned(), Value::Array(clean));
            }
        }
        if let Some(updated_at) = obj.get("updated_at").and_then(Value::as_str) {
            row.insert("updated_at".to_owned(), json!(updated_at));
        }
        if let Some(fill_available) = obj.get("fill_available").and_then(Value::as_bool) {
            row.insert("fill_available".to_owned(), json!(fill_available));
        }
        sanitized.push(Value::Object(row));
    }
    Ok(json!({"items": sanitized}))
}

fn sanitize_sources_result(raw: Value) -> RpcResult<Value> {
    let Some(sources) = raw
        .as_object()
        .and_then(|obj| obj.get("sources"))
        .and_then(Value::as_array)
    else {
        return Err(vault_err("vault backend returned an invalid sources list"));
    };
    let mut sanitized = Vec::with_capacity(sources.len());
    for source in sources {
        let Some(obj) = source.as_object() else {
            return Err(vault_err("vault backend returned an invalid source entry"));
        };
        let Some(name) = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return Err(vault_err("vault backend returned a source without name"));
        };
        let Some(display_name) = obj.get("display_name").and_then(Value::as_str) else {
            return Err(vault_err(
                "vault backend returned a source without display_name",
            ));
        };
        let Some(enabled) = obj.get("enabled").and_then(Value::as_bool) else {
            return Err(vault_err("vault backend returned invalid source status"));
        };
        let Some(needs_unlock) = obj.get("needs_unlock").and_then(Value::as_bool) else {
            return Err(vault_err("vault backend returned invalid source status"));
        };
        let Some(unlocked) = obj.get("unlocked").and_then(Value::as_bool) else {
            return Err(vault_err("vault backend returned invalid source status"));
        };
        let Some(installed) = obj.get("installed").and_then(Value::as_bool) else {
            return Err(vault_err("vault backend returned invalid source status"));
        };
        let mut row = Map::new();
        row.insert("name".to_owned(), json!(name));
        row.insert("display_name".to_owned(), json!(display_name));
        row.insert("enabled".to_owned(), json!(enabled));
        row.insert("needs_unlock".to_owned(), json!(needs_unlock));
        row.insert("unlocked".to_owned(), json!(unlocked));
        row.insert("installed".to_owned(), json!(installed));
        if let Some(available) = obj.get("available").and_then(Value::as_bool) {
            row.insert("available".to_owned(), json!(available));
        }
        if let Some(key_storage) = obj.get("key_storage").and_then(Value::as_str) {
            row.insert("key_storage".to_owned(), json!(key_storage));
        }
        if let Some(keychain_available) = obj.get("keychain_available").and_then(Value::as_bool) {
            row.insert("keychain_available".to_owned(), json!(keychain_available));
        }
        if let Some(keychain_error) = obj.get("keychain_error").and_then(Value::as_str) {
            row.insert("keychain_error".to_owned(), json!(keychain_error));
        }
        sanitized.push(Value::Object(row));
    }
    Ok(json!({"sources": sanitized}))
}

impl AppState {
    fn authorize_vault_request(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<String> {
        self.check_profile(params.get("profile"))?;
        if let Some(peer) = caller {
            let inner = self.lock();
            match inner.peers.get(&peer).map(|entry| entry.kind) {
                Some(PeerKind::DesktopOperator) => {}
                Some(PeerKind::Legacy) => {
                    return Err(RpcError::new(
                        4009,
                        "vault operations require an authenticated desktop operator",
                    ));
                }
                None => return Err(RpcError::new(4009, "caller is not registered")),
            }
        }
        Ok(self.profile.as_deref().unwrap_or("default").to_owned())
    }

    pub(crate) fn vault_list(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let profile = self.authorize_vault_request(caller, params)?;
        let backend = self.vault.as_deref().ok_or_else(backend_unavailable_err)?;
        let raw = backend.list(&profile)?;
        sanitize_list_result(raw)
    }

    pub(crate) fn vault_sources(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let profile = self.authorize_vault_request(caller, params)?;
        let backend = self.vault.as_deref().ok_or_else(backend_unavailable_err)?;
        let raw = backend.sources(&profile)?;
        sanitize_sources_result(raw)
    }

    pub(crate) fn vault_add(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let profile = self.authorize_vault_request(caller, params)?;
        let (normalized, secret_values) = parse_add_params(params)?;
        let backend = self.vault.as_deref().ok_or_else(backend_unavailable_err)?;
        let raw = backend
            .add(&profile, &normalized)
            .map_err(|err| scrub_error(err, &secret_values))?;
        sanitize_id_result(raw)
    }

    pub(crate) fn vault_update(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let profile = self.authorize_vault_request(caller, params)?;
        let (normalized, secret_values) = parse_update_params(params)?;
        let backend = self.vault.as_deref().ok_or_else(backend_unavailable_err)?;
        let raw = backend
            .update(&profile, &normalized)
            .map_err(|err| scrub_error(err, &secret_values))?;
        sanitize_id_result(raw)
    }

    pub(crate) fn vault_remove(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let profile = self.authorize_vault_request(caller, params)?;
        let id = match params.get("id").and_then(Value::as_str) {
            Some(raw) if !raw.trim().is_empty() => raw.trim().to_owned(),
            _ => return Err(vault_err("id is required")),
        };
        let confirmed = match params.get("confirm") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => {
                return Err(RpcError::with_data(
                    VAULT_ERROR_CODE,
                    "UI confirmation is required to remove a vault item",
                    json!({"confirm_required": true}),
                ));
            }
            Some(Value::Bool(true)) => true,
            Some(_) => {
                return Err(RpcError::new(
                    -32602,
                    "invalid params: confirm must be a boolean",
                ));
            }
        };
        let backend = self.vault.as_deref().ok_or_else(backend_unavailable_err)?;
        let raw = backend.remove(&profile, &id, confirmed)?;
        sanitize_remove_result(raw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::{dispatch_value, dispatch_value_from};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    struct StoredFakeItem {
        id: String,
        kind: String,
        label: String,
        origin: Option<String>,
        identifier: Option<String>,
        identifier_type: Option<String>,
        has_otp: bool,
        created_at: String,
        updated_at: Option<String>,
        secret: Map<String, Value>,
    }

    struct FakeVaultBackend {
        items: Mutex<HashMap<String, Vec<StoredFakeItem>>>,
        seq: Mutex<u64>,
        fail_with_secret_echo: Mutex<bool>,
        leak_secret_in_list: Mutex<bool>,
        sources_by_profile: Mutex<HashMap<String, Vec<VaultSourceStatus>>>,
    }

    impl FakeVaultBackend {
        fn new() -> Self {
            Self {
                items: Mutex::new(HashMap::new()),
                seq: Mutex::new(0),
                fail_with_secret_echo: Mutex::new(false),
                leak_secret_in_list: Mutex::new(false),
                sources_by_profile: Mutex::new(HashMap::new()),
            }
        }

        fn next_id(&self) -> String {
            let mut seq = self.seq.lock().unwrap();
            *seq += 1;
            format!("vault_{:012x}", *seq)
        }
    }

    impl VaultRpcBackend for FakeVaultBackend {
        fn list(&self, profile: &str) -> RpcResult<Value> {
            let items = self.items.lock().unwrap();
            let leak = *self.leak_secret_in_list.lock().unwrap();
            let rows: Vec<Value> = items
                .get(profile)
                .map(|list| {
                    list.iter()
                        .map(|item| {
                            let mut row = json!({
                                "id": item.id,
                                "kind": item.kind,
                                "label": item.label,
                                "origin": item.origin,
                                "created_at": item.created_at,
                                "backend": "local",
                                "has_otp": item.has_otp,
                                "fill_available": item.origin.is_some(),
                            });
                            if item.kind == "login" {
                                row["identifier"] = json!(item.identifier);
                                row["identifier_type"] = json!(item.identifier_type);
                            }
                            if let Some(updated_at) = &item.updated_at {
                                row["updated_at"] = json!(updated_at);
                            }
                            if leak {
                                row["password"] =
                                    item.secret.get("password").cloned().unwrap_or(Value::Null);
                                row["card_number"] = item
                                    .secret
                                    .get("card_number")
                                    .cloned()
                                    .unwrap_or(Value::Null);
                            }
                            row
                        })
                        .collect()
                })
                .unwrap_or_default();
            Ok(json!({"items": rows}))
        }

        fn sources(&self, profile: &str) -> RpcResult<Value> {
            let sources = self.sources_by_profile.lock().unwrap();
            let rows = sources.get(profile).cloned().unwrap_or_else(|| {
                vec![
                    VaultSourceStatus {
                        name: "local".to_owned(),
                        display_name: "Hermes vault".to_owned(),
                        enabled: true,
                        needs_unlock: false,
                        unlocked: true,
                        installed: true,
                        available: true,
                        key_storage: Some("file".to_owned()),
                        keychain_available: Some(false),
                        keychain_error: Some("OS keychain feature unavailable".to_owned()),
                    },
                    VaultSourceStatus {
                        name: "bitwarden".to_owned(),
                        display_name: "Bitwarden".to_owned(),
                        enabled: true,
                        needs_unlock: true,
                        unlocked: false,
                        installed: true,
                        available: true,
                        key_storage: None,
                        keychain_available: None,
                        keychain_error: None,
                    },
                ]
            });
            Ok(json!({"sources": rows}))
        }

        fn add(&self, profile: &str, params: &Value) -> RpcResult<Value> {
            if *self.fail_with_secret_echo.lock().unwrap() {
                let pw = params["secret"]["password"].as_str().unwrap_or("");
                return Err(RpcError::with_data(
                    VAULT_ERROR_CODE,
                    format!("store failure involving password={pw}"),
                    json!({"detail": format!("raw:{pw}")}),
                ));
            }
            let kind = params["kind"].as_str().unwrap().to_owned();
            let label = params["label"].as_str().unwrap().to_owned();
            let origin = params["origin"].as_str().map(ToOwned::to_owned);
            let mut secret = params["secret"].as_object().unwrap().clone();
            let identifier = secret
                .remove("identifier")
                .and_then(|v| v.as_str().map(ToOwned::to_owned));
            let identifier_type = secret
                .remove("identifier_type")
                .and_then(|v| v.as_str().map(ToOwned::to_owned));
            let has_otp = secret
                .get("otp_secret")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            let id = self.next_id();
            let seq = *self.seq.lock().unwrap();
            let created_at = format!("2026-12-26T12:00:{seq:02}+00:00");
            self.items
                .lock()
                .unwrap()
                .entry(profile.to_owned())
                .or_default()
                .push(StoredFakeItem {
                    id: id.clone(),
                    kind,
                    label,
                    origin,
                    identifier,
                    identifier_type,
                    has_otp,
                    created_at,
                    updated_at: None,
                    secret,
                });
            // Intentionally include an extra secret field to prove response allowlisting strips it.
            Ok(json!({"id": id, "password": "must-not-escape"}))
        }

        fn update(&self, profile: &str, params: &Value) -> RpcResult<Value> {
            let id = params["id"].as_str().unwrap();
            let mut items = self.items.lock().unwrap();
            let Some(list) = items.get_mut(profile) else {
                return Err(vault_err("no vault item with this id"));
            };
            let Some(item) = list.iter_mut().find(|entry| entry.id == id) else {
                return Err(vault_err("no vault item with this id"));
            };
            if let Some(label) = params.get("label").and_then(Value::as_str) {
                item.label = label.to_owned();
            }
            if let Some(origin) = params.get("origin").and_then(Value::as_str) {
                if item.kind == "login" && origin.is_empty() {
                    return Err(vault_err("origin is required for login items"));
                }
                item.origin = (!origin.is_empty()).then(|| origin.to_owned());
            }
            if let Some(patch) = params.get("secret").and_then(Value::as_object) {
                for (key, value) in patch {
                    match value {
                        Value::Null => {
                            item.secret.remove(key);
                        }
                        Value::String(text) if text.trim().is_empty() => {
                            item.secret.remove(key);
                        }
                        Value::String(text) => {
                            if key == "identifier" {
                                item.identifier = Some(text.clone());
                            } else if key == "identifier_type" {
                                item.identifier_type = Some(text.clone());
                            } else {
                                item.secret.insert(key.clone(), json!(text));
                            }
                        }
                        _ => {}
                    }
                }
                item.has_otp = item
                    .secret
                    .get("otp_secret")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
            }
            item.updated_at = Some("2026-12-26T12:05:00+00:00".to_owned());
            Ok(json!({"id": id, "cvc": "must-not-escape"}))
        }

        fn remove(&self, profile: &str, id: &str, confirmed: bool) -> RpcResult<Value> {
            assert!(confirmed, "backend must never receive unconfirmed remove");
            let mut items = self.items.lock().unwrap();
            let removed = items.get_mut(profile).is_some_and(|list| {
                let before = list.len();
                list.retain(|entry| entry.id != id);
                list.len() < before
            });
            Ok(json!({"removed": removed}))
        }
    }

    #[test]
    fn vault_rpc_metadata_and_mutation_are_profile_scoped() {
        let backend = Arc::new(FakeVaultBackend::new());
        let alpha = AppState::with_echo()
            .with_profile("alpha")
            .with_vault_backend(Arc::clone(&backend) as Arc<dyn VaultRpcBackend>);
        let beta = AppState::with_echo()
            .with_profile("beta")
            .with_vault_backend(Arc::clone(&backend) as Arc<dyn VaultRpcBackend>);

        let (alpha_peer, _af) = alpha.register_peer_as(PeerKind::DesktopOperator);
        let (alpha_legacy, _alf) = alpha.register_peer_as(PeerKind::Legacy);
        let (beta_peer, _bf) = beta.register_peer_as(PeerKind::DesktopOperator);

        // Legacy (unauthenticated desktop) peer is refused.
        let legacy_err = dispatch_value_from(
            &alpha,
            Some(alpha_legacy),
            &json!({"jsonrpc": "2.0", "id": 1, "method": "vault.list", "params": {}}),
        )
        .expect("reply");
        assert_eq!(legacy_err["error"]["code"], json!(4009));

        // Add payment and address items under alpha.
        let card = ["4111", "META", "2222"].join("-");
        let add_payment = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "vault.add",
                "params": {
                    "profile": "alpha",
                    "kind": "payment",
                    "label": "Alpha Card",
                    "origin": "https://shop.example.com",
                    "secret": {
                        "card_number": card,
                        "cardholder_name": "Ada",
                        "exp_month": "12",
                        "exp_year": "2030",
                        "cvc": "321"
                    }
                }
            }),
        )
        .expect("reply");
        let payment_id = add_payment["result"]["id"]
            .as_str()
            .expect("payment id")
            .to_owned();
        assert_eq!(
            add_payment["result"].as_object().unwrap().len(),
            1,
            "add returns id only"
        );

        let add_address = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "vault.add",
                "params": {
                    "kind": "address",
                    "label": "Alpha Home",
                    "secret": {
                        "address_line1": "1 Main St",
                        "city": "Boston",
                        "postal_code": "02101",
                        "country": "US"
                    }
                }
            }),
        )
        .expect("reply");
        let address_id = add_address["result"]["id"]
            .as_str()
            .expect("address id")
            .to_owned();

        // Alpha lists both items with metadata only; beta sees neither.
        let alpha_list = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({"jsonrpc": "2.0", "id": 4, "method": "vault.list", "params": {}}),
        )
        .expect("reply");
        let items = alpha_list["result"]["items"].as_array().expect("items");
        assert_eq!(items.len(), 2);
        let listed_payment = items
            .iter()
            .find(|item| item["id"] == json!(payment_id))
            .expect("payment metadata");
        let created_at = listed_payment["created_at"]
            .as_str()
            .expect("created_at")
            .to_owned();
        assert_eq!(listed_payment["kind"], json!("payment"));
        assert_eq!(listed_payment["backend"], json!("local"));
        assert_eq!(listed_payment["fill_available"], json!(true));
        let listed_address = items
            .iter()
            .find(|item| item["id"] == json!(address_id))
            .expect("address metadata");
        assert_eq!(listed_address["kind"], json!("address"));
        assert_eq!(listed_address["origin"], Value::Null);
        assert_eq!(listed_address["fill_available"], json!(false));
        let list_text = alpha_list.to_string();
        assert!(!list_text.contains(&card));
        assert!(!list_text.contains("1 Main St"));
        assert!(!list_text.contains("321"));

        let beta_list = dispatch_value_from(
            &beta,
            Some(beta_peer),
            &json!({"jsonrpc": "2.0", "id": 5, "method": "vault.list", "params": {}}),
        )
        .expect("reply");
        assert_eq!(beta_list["result"]["items"], json!([]));

        // Foreign profile param is refused across all vault methods.
        for method in [
            "vault.list",
            "vault.sources",
            "vault.add",
            "vault.update",
            "vault.remove",
        ] {
            let reply = dispatch_value_from(
                &alpha,
                Some(alpha_peer),
                &json!({
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": method,
                    "params": {"profile": "beta"}
                }),
            )
            .expect("reply");
            assert_eq!(reply["error"]["code"], json!(-32602), "{method}");
        }

        // Foreign handle from alpha cannot be mutated or removed via beta.
        let foreign_update = dispatch_value_from(
            &beta,
            Some(beta_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "vault.update",
                "params": {"id": payment_id, "label": "Hijack"}
            }),
        )
        .expect("reply");
        assert_eq!(foreign_update["error"]["code"], json!(VAULT_ERROR_CODE));
        let foreign_remove = dispatch_value_from(
            &beta,
            Some(beta_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "vault.remove",
                "params": {"id": payment_id, "confirm": true}
            }),
        )
        .expect("reply");
        assert_eq!(foreign_remove["result"]["removed"], json!(false));

        // Update in alpha preserves created_at and returns {id} only.
        let updated = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "vault.update",
                "params": {"id": payment_id, "label": "Alpha Card Renamed"}
            }),
        )
        .expect("reply");
        assert_eq!(updated["result"], json!({"id": payment_id}));
        let after_update = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({"jsonrpc": "2.0", "id": 10, "method": "vault.list", "params": {}}),
        )
        .expect("reply");
        let after_payment = after_update["result"]["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["id"] == json!(payment_id))
            .unwrap();
        assert_eq!(after_payment["label"], json!("Alpha Card Renamed"));
        assert_eq!(after_payment["created_at"], json!(created_at));
        assert!(after_payment.get("updated_at").is_some());

        // Sources honestly report encrypted file mode + unavailable keychain + locked manager.
        let sources = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({"jsonrpc": "2.0", "id": 11, "method": "vault.sources", "params": {}}),
        )
        .expect("reply");
        let rows = sources["result"]["sources"].as_array().expect("sources");
        assert_eq!(rows[0]["name"], json!("local"));
        assert_eq!(rows[0]["key_storage"], json!("file"));
        assert_eq!(rows[0]["keychain_available"], json!(false));
        assert_eq!(
            rows[0]["keychain_error"],
            json!("OS keychain feature unavailable")
        );
        assert_eq!(rows[1]["name"], json!("bitwarden"));
        assert_eq!(rows[1]["needs_unlock"], json!(true));
        assert_eq!(rows[1]["unlocked"], json!(false));

        // Remove requires explicit UI confirm: true.
        for bad_params in [
            json!({"id": payment_id}),
            json!({"id": payment_id, "confirm": false}),
            json!({"id": payment_id, "confirm": "true"}),
        ] {
            let reply = dispatch_value_from(
                &alpha,
                Some(alpha_peer),
                &json!({
                    "jsonrpc": "2.0",
                    "id": 12,
                    "method": "vault.remove",
                    "params": bad_params
                }),
            )
            .expect("reply");
            assert!(reply.get("error").is_some(), "unconfirmed remove refused");
        }

        let removed = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "vault.remove",
                "params": {"id": payment_id, "confirm": true}
            }),
        )
        .expect("reply");
        assert_eq!(removed["result"], json!({"removed": true}));
        let removed_again = dispatch_value_from(
            &alpha,
            Some(alpha_peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "vault.remove",
                "params": {"id": payment_id, "confirm": true}
            }),
        )
        .expect("reply");
        assert_eq!(removed_again["result"], json!({"removed": false}));
    }

    #[test]
    fn vault_rpc_secret_fields_never_enter_replay() {
        let backend = Arc::new(FakeVaultBackend::new());
        let state = AppState::with_echo()
            .with_profile("alpha")
            .with_vault_backend(Arc::clone(&backend) as Arc<dyn VaultRpcBackend>);
        let (peer, mut frames) = state.register_peer_as(PeerKind::DesktopOperator);
        let session = state
            .create_session_for_peer(Some(peer), None, None, None, None, None, Vec::new())
            .expect("create session");
        state
            .submit_prompt_for_peer(Some(peer), &session.session_id, "hello", None)
            .expect("submit turn");

        let pw_sentinel = ["pw", "replay", "8811"].join("-");
        let pw_updated = ["pw", "updated", "8822"].join("-");
        let otp_sentinel = "JBSWY3DPEHPK3PXP";
        let card_sentinel = ["4242", "REPLAY", "8811"].join("-");
        let cvc_sentinel = "987";
        let addr_sentinel = "742 Evergreen Secret Ave";

        let add_login = dispatch_value_from(
            &state,
            Some(peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "vault.add",
                "params": {
                    "kind": "login",
                    "label": "Mail",
                    "origin": "https://mail.example.com",
                    "secret": {
                        "identifier_type": "email",
                        "identifier": "ada@example.com",
                        "password": pw_sentinel,
                        "otp_secret": otp_sentinel
                    }
                }
            }),
        )
        .expect("add login");
        let login_id = add_login["result"]["id"].as_str().unwrap().to_owned();

        dispatch_value_from(
            &state,
            Some(peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "vault.update",
                "params": {
                    "id": login_id,
                    "secret": {"password": pw_updated}
                }
            }),
        )
        .expect("update login");

        dispatch_value_from(
            &state,
            Some(peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "vault.add",
                "params": {
                    "kind": "payment",
                    "label": "Card",
                    "secret": {
                        "card_number": card_sentinel,
                        "exp_month": "09",
                        "exp_year": "2032",
                        "cvc": cvc_sentinel
                    }
                }
            }),
        )
        .expect("add payment");

        dispatch_value_from(
            &state,
            Some(peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "vault.add",
                "params": {
                    "kind": "address",
                    "label": "Home",
                    "secret": {
                        "address_line1": addr_sentinel,
                        "city": "Springfield",
                        "postal_code": "12345",
                        "country": "US"
                    }
                }
            }),
        )
        .expect("add address");

        // Backend leaking secrets in list output is sanitized at the gateway boundary.
        *backend.leak_secret_in_list.lock().unwrap() = true;
        let list_reply = dispatch_value_from(
            &state,
            Some(peer),
            &json!({"jsonrpc": "2.0", "id": 5, "method": "vault.list"}),
        )
        .expect("list");
        let list_text = list_reply.to_string();

        // Backend error echoing a secret is scrubbed before leaving the handler.
        *backend.fail_with_secret_echo.lock().unwrap() = true;
        let err_sentinel = ["pw", "error", "8833"].join("-");
        let err_reply = dispatch_value_from(
            &state,
            Some(peer),
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "vault.add",
                "params": {
                    "kind": "login",
                    "label": "Oops",
                    "origin": "https://oops.example.com",
                    "secret": {
                        "identifier_type": "username",
                        "identifier": "ada",
                        "password": err_sentinel
                    }
                }
            }),
        )
        .expect("error reply");
        let err_text = err_reply.to_string();
        assert!(err_text.contains("[REDACTED]"));
        assert!(!err_text.contains(&err_sentinel));

        let replay =
            serde_json::to_string(&state.events_since(&session.session_id, 0).unwrap().events)
                .unwrap();
        let history =
            serde_json::to_string(&state.get_session(&session.session_id).unwrap().messages)
                .unwrap();
        let mut outbound = String::new();
        while let Ok(frame) = frames.try_recv() {
            outbound.push_str(&frame);
        }

        for sentinel in [
            pw_sentinel.as_str(),
            pw_updated.as_str(),
            otp_sentinel,
            card_sentinel.as_str(),
            cvc_sentinel,
            addr_sentinel,
            err_sentinel.as_str(),
        ] {
            assert!(!list_text.contains(sentinel), "list leaked secret");
            assert!(!replay.contains(sentinel), "replay leaked secret");
            assert!(!history.contains(sentinel), "history leaked secret");
            assert!(!outbound.contains(sentinel), "outbound leaked secret");
        }
        assert!(outbound.is_empty(), "vault RPC must emit no peer events");
    }

    #[test]
    fn vault_rpc_validation_and_unavailable_backend() {
        let state_no_backend = AppState::with_echo().with_profile("alpha");
        let unconfigured = dispatch_value(
            &state_no_backend,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "vault.list"}),
        )
        .expect("reply");
        assert_eq!(unconfigured["error"]["code"], json!(VAULT_ERROR_CODE));
        assert_eq!(unconfigured["error"]["data"]["available"], json!(false));

        let backend = Arc::new(FakeVaultBackend::new());
        let state = AppState::with_echo()
            .with_profile("alpha")
            .with_vault_backend(backend as Arc<dyn VaultRpcBackend>);

        let cred_origin = format!("https://{}:{}@example.com", "user", "secret-pass");
        for params in [
            json!({"kind": "bogus", "label": "X", "secret": {"a": "b"}}),
            json!({"kind": "address", "label": "  ", "secret": {"address_line1": "1", "city": "B", "postal_code": "1", "country": "US"}}),
            json!({"kind": "login", "label": "X", "secret": {"identifier_type": "email", "identifier": "a@b", "password": "pw"}}),
            json!({"kind": "login", "label": "X", "origin": cred_origin, "secret": {"identifier_type": "email", "identifier": "a@b", "password": "pw"}}),
            json!({"kind": "payment", "label": "X", "secret": {"card_number": "4111"}}),
            json!({"kind": "address", "label": "X", "secret": {"address_line1": "1"}}),
        ] {
            let reply = dispatch_value(
                &state,
                &json!({"jsonrpc": "2.0", "id": 2, "method": "vault.add", "params": params}),
            )
            .expect("reply");
            assert_eq!(reply["error"]["code"], json!(VAULT_ERROR_CODE));
            assert!(!reply.to_string().contains("secret-pass"));
        }

        let extra_key = dispatch_value(
            &state,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "vault.list", "params": {"bogus": true}}),
        )
        .expect("reply");
        assert_eq!(extra_key["error"]["code"], json!(4000));

        let empty_pw_update = dispatch_value(
            &state,
            &json!({"jsonrpc": "2.0", "id": 4, "method": "vault.update", "params": {"id": "vault_1", "secret": {"password": ""}}}),
        )
        .expect("reply");
        assert_eq!(empty_pw_update["error"]["code"], json!(VAULT_ERROR_CODE));

        let unicode_scrubbed = scrub_secret_from_text("café password=hunter-val, ok", &[]);
        assert_eq!(unicode_scrubbed, "café password=[REDACTED], ok");
    }
}
