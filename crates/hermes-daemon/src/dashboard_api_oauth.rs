//! OAuth provider catalog + login status for the dashboard Keys
//! page (`GET /api/providers/oauth`).
//!
//! Mirrors Python `hermes_cli/web_routers/oauth.py:683`
//! `list_oauth_providers` field-for-field: `{providers: [{id, name,
//! flow, cli_command, docs_url, disconnect_hint, disconnect_command,
//! disconnectable, status}, …]}` (plus Python's `completion:
//! "saved_model"` marker on the discontinued Qwen card only,
//! `oauth.py:699`). The SPA contract is `OAuthProvider` /
//! `OAuthProviderStatus` in `web/src/lib/api.ts`; the card UI
//! (`web/src/components/OAuthProvidersCard.tsx`) reads `id`, `name`,
//! `flow`, `cli_command`, `docs_url` and, under `status`,
//! `logged_in`, `token_preview`, `source_label`, `expires_at` and
//! `error`. The Desktop connector surface additionally reads
//! `disconnectable` and `status.source` / `status.inherited`.
//!
//! Catalog: the seven curated Python cards
//! (`hermes_cli/web_server_oauth.py:234` `_OAUTH_PROVIDER_CATALOG`)
//! first, then any OAuth-typed profiles the `hermes-providers`
//! registry carries (Python unions `provider_catalog()` accounts-tab
//! entries the same way, `oauth.py:639`). This daemon registers no
//! bundled profiles today (same empty-registry pattern as
//! `dashboard_api.rs` model options), so the curated seven are the
//! list; plugin `account_card` extras (`oauth_pkce.py:65`) have no
//! Rust analogue yet and are not emitted.
//!
//! Status is own-profile credential *presence* only — no refresh,
//! no validation calls, no network, and never a secret value: the
//! only token material returned is Python's last-6 preview
//! (`web_server_oauth.py:26` `_truncate_token`). Legs per provider
//! mirror Python's dispatch (`oauth.py:308` `_status_card`, `:330`
//! `_PROVIDER_STATUS`, `web_server_oauth.py:40` `_token_status`):
//! the profile's own `auth.json` provider state for the device-code
//! providers, `~/.hermes/.anthropic_oauth.json` then the registry
//! env vars for Anthropic, and `~/.claude/.credentials.json` for
//! the synthetic Claude Code card. Deliberate divergences from
//! Python (this port has none of the machinery): no credential-pool
//! leg for Anthropic, no macOS Keychain leg for Claude Code, no
//! `adopt_external_logins` gate, no root-profile inheritance check
//! (`status.inherited` is never emitted), and Qwen/Desktop status
//! is presence-only rather than refresh-validated.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::extract::State;
use axum::http::Uri;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use hermes_providers::{AuthType, ProviderRegistry};
use serde_json::{Value, json};

use crate::dashboard_api::{DashboardState, iso_from_unix, parse_query, profile_home};

/// One catalog card before status/disconnect decoration (Python's
/// `_OAUTH_PROVIDER_CATALOG` / `_profile_account_row` dicts).
struct CatalogCard {
    id: String,
    name: String,
    flow: &'static str,
    cli_command: String,
    docs_url: String,
    /// Python `completion` marker; only `"saved_model"` (Qwen).
    completion: Option<&'static str>,
}

fn card(
    id: &str,
    name: &str,
    flow: &'static str,
    cli_command: &str,
    docs_url: &str,
    completion: Option<&'static str>,
) -> CatalogCard {
    CatalogCard {
        id: id.to_owned(),
        name: name.to_owned(),
        flow,
        cli_command: cli_command.to_owned(),
        docs_url: docs_url.to_owned(),
        completion,
    }
}

/// The seven curated cards, verbatim from Python
/// `web_server_oauth.py:234-263` (order is display order).
fn curated_catalog() -> Vec<CatalogCard> {
    vec![
        card(
            "nous",
            "Nous Portal",
            "device_code",
            "hermes auth add nous",
            "https://portal.nousresearch.com",
            None,
        ),
        card(
            "openai-codex",
            "ChatGPT or Codex Subscription",
            "device_code",
            "hermes auth add openai-codex",
            "https://platform.openai.com/docs",
            None,
        ),
        card(
            "qwen-oauth",
            "Qwen (legacy Qwen CLI login, discontinued)",
            "external",
            "hermes model",
            "https://github.com/QwenLM/qwen-code",
            Some("saved_model"),
        ),
        card(
            "minimax-oauth",
            "MiniMax (OAuth)",
            "device_code",
            "hermes auth add minimax-oauth",
            "https://www.minimax.io",
            None,
        ),
        card(
            "xai-oauth",
            "xAI Grok OAuth (SuperGrok / Premium+)",
            "device_code",
            "hermes auth add xai-oauth",
            "https://hermes-agent.nousresearch.com/docs/guides/xai-grok-oauth",
            None,
        ),
        card(
            "anthropic",
            "Anthropic Account",
            "external",
            "hermes auth add anthropic",
            "https://docs.claude.com/en/api/getting-started",
            None,
        ),
        card(
            "claude-code",
            "Anthropic OAuth: Required Extra Usage Credits to Use Subscription",
            "external",
            "claude setup-token",
            "https://docs.claude.com/en/docs/claude-code",
            None,
        ),
    ]
}

/// Registry-derived cards for OAuth-typed profiles not already
/// curated (Python's `provider_catalog()` union leg). The daemon's
/// registry is empty today, so this normally contributes nothing;
/// it exists so integrator-registered profiles appear here too.
fn registry_catalog() -> Vec<CatalogCard> {
    let registry = ProviderRegistry::new();
    let mut cards = Vec::new();
    for profile in registry.listed() {
        let flow = match profile.auth_type {
            AuthType::OauthDeviceCode => "device_code",
            AuthType::OauthExternal | AuthType::ExternalProcess => "external",
            _ => continue,
        };
        let cli_command = if profile.auth_type == AuthType::ExternalProcess
            && !profile.process_command.is_empty()
        {
            let mut command = profile.process_command.clone();
            for arg in &profile.process_args {
                command.push(' ');
                command.push_str(arg);
            }
            command
        } else {
            format!("hermes auth add {}", profile.name)
        };
        let name = if profile.display_name.is_empty() {
            profile.name.clone()
        } else {
            profile.display_name.clone()
        };
        cards.push(CatalogCard {
            id: profile.name.clone(),
            name,
            flow,
            cli_command,
            docs_url: profile.signup_url.clone(),
            completion: None,
        });
    }
    cards
}

// ---- status primitives (Python parity) ------------------------------------

/// Python `_truncate_token` (`web_server_oauth.py:26`), minus the
/// callable leg (JSON stores have no callables): `…XXXXXX` (last 6
/// chars), JWTs show only the tail segment, short values verbatim.
/// `None` for absent/empty (the SPA type allows null; Python emits
/// `""`, which the card UI treats identically).
fn truncate_token(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    let tail = if value.matches('.').count() >= 2 {
        value.rsplit('.').next().unwrap_or(value)
    } else {
        value
    };
    if tail.chars().count() <= 6 {
        Some(tail.to_owned())
    } else {
        let skip = tail.chars().count() - 6;
        Some(format!("…{}", tail.chars().skip(skip).collect::<String>()))
    }
}

/// Python `_status_card` (`oauth.py:308`): the uniform status shape
/// every auth-store-backed card carries.
#[allow(clippy::too_many_arguments)]
fn status_card(
    logged_in: bool,
    source: Option<String>,
    source_label: Option<String>,
    token_preview: Option<String>,
    expires_at: Value,
    has_refresh_token: bool,
) -> Value {
    json!({
        "logged_in": logged_in,
        "source": source,
        "source_label": source_label,
        "token_preview": token_preview,
        "expires_at": expires_at,
        "has_refresh_token": has_refresh_token,
    })
}

/// Python `_token_status` (`web_server_oauth.py:40`) for
/// camelCase credential dicts (Anthropic PKCE file, Claude Code).
fn token_status(source: &str, source_label: &str, creds: &Value) -> Value {
    let access = creds.get("accessToken").and_then(Value::as_str);
    let refresh = creds.get("refreshToken").and_then(Value::as_str);
    json!({
        "logged_in": true,
        "source": source,
        "source_label": source_label,
        "token_preview": truncate_token(access),
        "expires_at": creds.get("expiresAt").cloned().unwrap_or(Value::Null),
        "has_refresh_token": refresh.is_some_and(|v| !v.is_empty()),
    })
}

/// Logged-out card (`_LOGGED_OUT` plus the uniform card keys, all
/// null/false: the SPA short-circuits on `logged_in`).
fn logged_out() -> Value {
    status_card(false, None, None, None, Value::Null, false)
}

fn read_json_file(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// First non-empty string field among `names` in a state object.
fn state_str<'a>(state: &'a Value, names: &[&str]) -> Option<&'a str> {
    names
        .iter()
        .filter_map(|name| state.get(*name).and_then(Value::as_str))
        .find(|value| !value.trim().is_empty())
}

/// Provider state object from the profile's own `auth.json`
/// (`providers.<id>`; Python `get_provider_auth_state`).
fn provider_state<'a>(auth_json: Option<&'a Value>, provider_id: &str) -> Option<&'a Value> {
    let state = auth_json?.get("providers")?.get(provider_id)?;
    state.is_object().then_some(state)
}

/// Epoch milliseconds -> ISO-8601 UTC (Python `_epoch_ms_to_iso`).
fn epoch_ms_to_iso(ms: i64) -> String {
    iso_from_unix((ms.div_euclid(1000)).max(0) as u64)
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// ISO-8601 timestamp -> unix seconds, for the MiniMax expiry gate
/// (naive lexical parse of `YYYY-MM-DDTHH:MM:SS`; a trailing `Z` or
/// numeric offset is tolerated by ignoring the suffix from `T`'s
/// time part — enough for Python's "unparseable means valid" gate).
fn iso_to_unix_s(value: &str) -> Option<i64> {
    let (date, time) = value.split_once('T')?;
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: i64 = date_parts.next()?.parse().ok()?;
    let day: i64 = date_parts.next()?.trim().parse().ok()?;
    let time_digits: String = time
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == ':')
        .collect();
    let mut time_parts = time_digits.split(':');
    let hour: i64 = time_parts.next()?.parse().ok()?;
    let minute: i64 = time_parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    let second: i64 = time_parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
    // Civil-from-days inverse (Howard Hinnant).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3600 + minute * 60 + second)
}

// ---- per-provider status (own-profile presence only) -----------------------

/// Everything status resolution may read. Inputs are explicit so
/// tests can pin fakes (temp homes, fixture maps, fixed clock)
/// without touching process env or the real user home.
struct StatusInputs<'a> {
    /// Resolved profile home.
    home: &'a Path,
    /// Parsed `<home>/auth.json`, when present and valid.
    auth_json: Option<&'a Value>,
    /// Merged env lookup material (profile `.env` over process env).
    env: &'a BTreeMap<String, String>,
    /// User home (`$HOME`), for `~/.claude` / `~/.qwen` files.
    user_home: Option<&'a Path>,
    /// Clock, epoch milliseconds.
    now_ms: i64,
}

fn env_lookup<'a>(env: &'a BTreeMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name)
        .map(String::as_str)
        .filter(|value| !value.trim().is_empty())
}

/// Nous card (`oauth.py:331` over `get_nous_auth_status_local`):
/// presence of an invoke token (or a refresh token) in the profile
/// auth state. Python also applies JWT/quarantine checks; presence
/// only here (documented divergence).
fn nous_status(inputs: &StatusInputs<'_>) -> Value {
    let Some(state) = provider_state(inputs.auth_json, "nous") else {
        return nous_logged_out();
    };
    let access = state_str(state, &["access_token", "accessToken"]);
    let refresh = state_str(state, &["refresh_token", "refreshToken"]);
    if access.is_none() && refresh.is_none() {
        return nous_logged_out();
    }
    let label = state_str(state, &["portal_base_url"])
        .unwrap_or("Nous Portal")
        .to_owned();
    let mut card = status_card(
        true,
        Some("nous_portal".to_owned()),
        Some(label),
        truncate_token(access),
        state
            .get("access_expires_at")
            .cloned()
            .unwrap_or(Value::Null),
        refresh.is_some(),
    );
    card["free_tier"] = Value::Bool(
        state
            .get("free_tier")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    );
    card["account_tier"] = state.get("account_tier").cloned().unwrap_or(Value::Null);
    card
}

fn nous_logged_out() -> Value {
    let mut card = status_card(
        false,
        Some("nous_portal".to_owned()),
        Some("Nous Portal".to_owned()),
        None,
        Value::Null,
        false,
    );
    card["free_tier"] = Value::Bool(false);
    card["account_tier"] = Value::Null;
    card
}

/// OpenAI Codex card (`oauth.py:335`): `last_refresh` key always
/// present (null when the state carries none), per `_status_card`.
fn codex_status(inputs: &StatusInputs<'_>) -> Value {
    let Some(state) = provider_state(inputs.auth_json, "openai-codex") else {
        return codex_logged_out(None);
    };
    let token = state_str(state, &["api_key", "access_token", "accessToken"]);
    if token.is_none() {
        return codex_logged_out(Some(state));
    }
    let mut card = status_card(
        true,
        Some(
            state_str(state, &["source"])
                .unwrap_or("openai_codex")
                .to_owned(),
        ),
        Some(
            state_str(state, &["auth_mode"])
                .unwrap_or("OpenAI Codex")
                .to_owned(),
        ),
        truncate_token(token),
        Value::Null,
        false,
    );
    card["last_refresh"] = state.get("last_refresh").cloned().unwrap_or(Value::Null);
    card
}

fn codex_logged_out(state: Option<&Value>) -> Value {
    let mut card = status_card(
        false,
        Some("openai_codex".to_owned()),
        Some("OpenAI Codex".to_owned()),
        None,
        Value::Null,
        false,
    );
    card["last_refresh"] = state
        .and_then(|s| s.get("last_refresh"))
        .cloned()
        .unwrap_or(Value::Null);
    card
}

/// xAI card (`oauth.py:346`): like Codex, `last_refresh` always
/// present and `has_refresh_token` hardcoded true by Python's card.
fn xai_status(inputs: &StatusInputs<'_>) -> Value {
    let mut card = match provider_state(inputs.auth_json, "xai-oauth") {
        Some(state) => {
            let token = state_str(state, &["api_key", "access_token", "accessToken"]);
            match token {
                Some(token) => status_card(
                    true,
                    Some(
                        state_str(state, &["source"])
                            .unwrap_or("xai_oauth")
                            .to_owned(),
                    ),
                    Some(
                        state_str(state, &["auth_store", "source"])
                            .unwrap_or("xAI Grok OAuth")
                            .to_owned(),
                    ),
                    truncate_token(Some(token)),
                    Value::Null,
                    true,
                ),
                None => status_card(
                    false,
                    Some("xai_oauth".to_owned()),
                    Some("xAI Grok OAuth".to_owned()),
                    None,
                    Value::Null,
                    true,
                ),
            }
        }
        None => status_card(
            false,
            Some("xai_oauth".to_owned()),
            Some("xAI Grok OAuth".to_owned()),
            None,
            Value::Null,
            true,
        ),
    };
    let last_refresh = provider_state(inputs.auth_json, "xai-oauth")
        .and_then(|state| state.get("last_refresh"))
        .cloned()
        .unwrap_or(Value::Null);
    card["last_refresh"] = last_refresh;
    card
}

/// MiniMax card (`oauth.py:343` over `get_minimax_oauth_auth_status`):
/// preview is always null and `has_refresh_token` true (Python card
/// literals); logged-in requires an access token whose ISO expiry,
/// when parseable, is still in the future.
fn minimax_status(inputs: &StatusInputs<'_>) -> Value {
    let region = provider_state(inputs.auth_json, "minimax-oauth")
        .and_then(|state| state_str(state, &["region"]))
        .unwrap_or("global")
        .to_owned();
    let label = format!("MiniMax ({region})");
    let Some(state) = provider_state(inputs.auth_json, "minimax-oauth") else {
        return status_card(
            false,
            Some("minimax_oauth".to_owned()),
            Some(label),
            None,
            Value::Null,
            true,
        );
    };
    let token = state_str(state, &["access_token", "accessToken"]);
    let expires_at = state.get("expires_at").cloned().unwrap_or(Value::Null);
    let valid = match (token, expires_at.as_str()) {
        (Some(_), Some(expires)) => match iso_to_unix_s(expires) {
            Some(until_s) => until_s * 1000 > inputs.now_ms,
            None => true,
        },
        (Some(_), _) => true,
        (None, _) => false,
    };
    status_card(
        valid,
        Some("minimax_oauth".to_owned()),
        Some(label),
        None,
        if token.is_some() {
            expires_at
        } else {
            Value::Null
        },
        true,
    )
}

/// Qwen card (`oauth.py:339`): the Qwen CLI credential file under
/// the user home (`~/.qwen/oauth_creds.json`). Python
/// refresh-validates (network); presence only here.
fn qwen_status(inputs: &StatusInputs<'_>) -> Value {
    let Some(user_home) = inputs.user_home else {
        return logged_out();
    };
    let auth_path: PathBuf = user_home.join(".qwen").join("oauth_creds.json");
    let Some(creds) = read_json_file(&auth_path) else {
        return logged_out();
    };
    let access = state_str(&creds, &["access_token", "accessToken"]);
    let Some(access) = access else {
        return logged_out();
    };
    let refresh = state_str(&creds, &["refresh_token", "refreshToken"]);
    let expires_at = creds
        .get("expiry_date")
        .and_then(Value::as_i64)
        .filter(|ms| *ms > 0)
        .map(epoch_ms_to_iso);
    status_card(
        true,
        Some("qwen_cli".to_owned()),
        Some(auth_path.display().to_string()),
        truncate_token(Some(access)),
        expires_at.map_or(Value::Null, Value::String),
        refresh.is_some(),
    )
}

/// Anthropic card (`web_server_oauth.py:129`): Hermes PKCE file
/// first, then registry env vars. The credential-pool leg is a
/// documented divergence (no Rust pool store yet). Python's env
/// `source_label` appends a secret-source suffix; the bare variable
/// name is emitted here.
fn anthropic_status(inputs: &StatusInputs<'_>) -> Value {
    let pkce_path: PathBuf = inputs.home.join(".anthropic_oauth.json");
    if let Some(creds) = read_json_file(&pkce_path)
        && state_str(&creds, &["accessToken"]).is_some()
    {
        return token_status(
            "hermes_pkce",
            &format!("Hermes PKCE ({})", pkce_path.display()),
            &creds,
        );
    }
    for var in [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ] {
        if let Some(value) = env_lookup(inputs.env, var) {
            return status_card(
                true,
                Some("env_var".to_owned()),
                Some(var.to_owned()),
                truncate_token(Some(value)),
                Value::Null,
                false,
            );
        }
    }
    logged_out()
}

/// Claude Code card (`web_server_oauth.py:166`): the borrowed
/// `~/.claude/.credentials.json` login, expiry-gated like Python's
/// `is_claude_code_token_valid` (60 s buffer; no expiry counts as
/// valid). Keychain leg and adopt-external-logins gate are
/// documented divergences.
fn claude_code_status(inputs: &StatusInputs<'_>) -> Value {
    let Some(user_home) = inputs.user_home else {
        return logged_out();
    };
    let path: PathBuf = user_home.join(".claude").join(".credentials.json");
    let Some(data) = read_json_file(&path) else {
        return logged_out();
    };
    let Some(oauth) = data.get("claudeAiOauth").filter(|v| v.is_object()) else {
        return logged_out();
    };
    if state_str(oauth, &["accessToken"]).is_none() {
        return logged_out();
    }
    let expires_ms = oauth.get("expiresAt").and_then(Value::as_i64);
    let valid = match expires_ms {
        Some(expires) if expires > 0 => inputs.now_ms < expires - 60_000,
        _ => true,
    };
    if !valid {
        return logged_out();
    }
    token_status("claude_code_cli", "~/.claude/.credentials.json", oauth)
}

/// Generic status for registry-derived cards: auth-store token
/// presence (Python's slug-driven `get_auth_status` fallback shape).
fn generic_status(inputs: &StatusInputs<'_>, id: &str) -> Value {
    if let Some(state) = provider_state(inputs.auth_json, id) {
        let token = state_str(state, &["api_key", "access_token", "accessToken"]);
        let refresh = state_str(state, &["refresh_token", "refreshToken"]);
        if token.is_some() || refresh.is_some() {
            return status_card(
                true,
                Some(id.to_owned()),
                Some(id.to_owned()),
                truncate_token(token),
                state
                    .get("expires_at")
                    .or_else(|| state.get("access_expires_at"))
                    .cloned()
                    .unwrap_or(Value::Null),
                refresh.is_some(),
            );
        }
    }
    logged_out()
}

fn provider_status(inputs: &StatusInputs<'_>, card: &CatalogCard) -> Value {
    match card.id.as_str() {
        "nous" => nous_status(inputs),
        "openai-codex" => codex_status(inputs),
        "qwen-oauth" => qwen_status(inputs),
        "minimax-oauth" => minimax_status(inputs),
        "xai-oauth" => xai_status(inputs),
        "anthropic" => anthropic_status(inputs),
        "claude-code" => claude_code_status(inputs),
        other => generic_status(inputs, other),
    }
}

// ---- disconnect decoration (Python oauth.py:583-636) ------------------------

/// Host-native command removing Claude Code's borrowed credential
/// file (`_claude_code_disconnect_command`, `oauth.py:583`).
fn claude_code_disconnect_command() -> String {
    match std::env::consts::OS {
        "windows" => {
            let literal = "\"$HOME/.claude/.credentials.json\"";
            format!(
                "if (Test-Path -LiteralPath {literal}) {{ \
                 Remove-Item -LiteralPath {literal} -Force -ErrorAction Stop }}"
            )
        }
        "macos" => "security delete-generic-password -s \"Claude Code-credentials\" \
             2>/dev/null; rm -f ~/.claude/.credentials.json"
            .to_owned(),
        _ => "rm -f ~/.claude/.credentials.json".to_owned(),
    }
}

/// Shell command clearing an external provider's credentials, or
/// `None` (`_oauth_provider_disconnect_command`, `oauth.py:601`).
/// Only the Claude Code card has one; the disconnect API never
/// silently deletes files another CLI owns.
fn disconnect_command(card: &CatalogCard) -> Option<String> {
    if card.flow == "external" && card.id == "claude-code" {
        Some(claude_code_disconnect_command())
    } else {
        None
    }
}

/// Manual disconnect path when the API cannot clear this provider
/// (`_oauth_provider_disconnect_hint`, `oauth.py:618`). Python's
/// root-inheritance branch is unreachable here: every status above
/// reads the requested profile's own files only, so `inherited` is
/// never true and never emitted.
fn disconnect_hint(card: &CatalogCard, status: &Value) -> Option<String> {
    if card.flow == "external" && card.id != "anthropic" {
        return Some(
            if disconnect_command(card).is_some() {
                "Managed outside Hermes — run the disconnect command to remove it."
            } else {
                "Managed by that provider's CLI; remove it there."
            }
            .to_owned(),
        );
    }
    if status.get("source").and_then(Value::as_str) == Some("env_var") {
        return Some("Remove the API key from Settings → Keys instead.".to_owned());
    }
    None
}

// ---- catalog assembly + handler ---------------------------------------------

fn build_providers(inputs: &StatusInputs<'_>) -> Vec<Value> {
    let mut cards = curated_catalog();
    let mut seen: Vec<String> = cards.iter().map(|c| c.id.clone()).collect();
    for extra in registry_catalog() {
        if !seen.contains(&extra.id) {
            seen.push(extra.id.clone());
            cards.push(extra);
        }
    }
    cards
        .iter()
        .map(|card| {
            let status = provider_status(inputs, card);
            let hint = disconnect_hint(card, &status);
            let mut row = json!({
                "id": card.id,
                "name": card.name,
                "flow": card.flow,
                "cli_command": card.cli_command,
                "docs_url": card.docs_url,
                "disconnect_hint": hint,
                "disconnect_command": disconnect_command(card),
                "disconnectable": hint.is_none(),
                "status": status,
            });
            if let Some(completion) = card.completion {
                row["completion"] = Value::String(completion.to_owned());
            }
            row
        })
        .collect()
}

/// Merged env lookup material: process env first, profile `.env`
/// over it (Python `get_env_value(var) or os.getenv(var)`).
fn merged_env(home: &Path) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = std::env::vars().collect();
    if let Ok(text) = std::fs::read_to_string(home.join(".env"))
        && let Ok(parsed) = hermes_config::parse_dotenv_layer(&text)
    {
        env.extend(parsed);
    }
    env
}

fn user_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// `GET /api/providers/oauth` — SPA shape `{providers: [...]}`.
/// Profile-scoped like every dashboard handler (`?profile=`, the
/// daemon's own profile when absent). Read-only: mutating
/// start/submit/poll/disconnect sub-routes are out of scope.
pub async fn list_oauth_providers(State(state): State<DashboardState>, uri: Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(home) => home,
        Err(e) => return e,
    };
    let env = merged_env(&home);
    let auth_json = read_json_file(&home.join("auth.json"));
    let home_dir = user_home();
    let inputs = StatusInputs {
        home: &home,
        auth_json: auth_json.as_ref(),
        env: &env,
        user_home: home_dir.as_deref(),
        now_ms: now_unix_ms(),
    };
    Json(json!({ "providers": build_providers(&inputs) })).into_response()
}

/// OAuth provider routes (`/api/providers/oauth`).
pub fn routes() -> Router<DashboardState> {
    Router::new().route("/api/providers/oauth", get(list_oauth_providers))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::state::RuntimeState;

    const NOW_MS: i64 = 1_800_000_000_000;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        serde_json::from_slice(&bytes).expect("json body")
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    fn find<'a>(providers: &'a [Value], id: &str) -> &'a Value {
        providers
            .iter()
            .find(|p| p["id"] == id)
            .unwrap_or_else(|| panic!("provider {id} present"))
    }

    fn empty_inputs(home: &Path) -> StatusInputs<'_> {
        StatusInputs {
            home,
            auth_json: None,
            // Test-only leak: lets the helper return borrowed inputs.
            env: Box::leak(Box::new(BTreeMap::new())),
            user_home: None,
            now_ms: NOW_MS,
        }
    }

    #[test]
    fn truncate_token_matches_python() {
        assert_eq!(truncate_token(None), None);
        assert_eq!(truncate_token(Some("")), None);
        assert_eq!(truncate_token(Some("short")), Some("short".to_owned()));
        assert_eq!(truncate_token(Some("123456")), Some("123456".to_owned()));
        assert_eq!(truncate_token(Some("1234567")), Some("…234567".to_owned()));
        // JWTs show only the last segment's tail.
        assert_eq!(
            truncate_token(Some("aaa.bbb.ccccdddddd")),
            Some("…dddddd".to_owned())
        );
        assert_eq!(
            truncate_token(Some("sk-fixture-secret-abcdef")),
            Some("…abcdef".to_owned())
        );
    }

    #[test]
    fn catalog_shape_with_no_credentials() {
        let dir = tempfile::tempdir().expect("tempdir");
        let providers = build_providers(&empty_inputs(dir.path()));
        let ids: Vec<&str> = providers.iter().filter_map(|p| p["id"].as_str()).collect();
        assert_eq!(
            ids,
            [
                "nous",
                "openai-codex",
                "qwen-oauth",
                "minimax-oauth",
                "xai-oauth",
                "anthropic",
                "claude-code"
            ],
            "curated Python order: {ids:?}"
        );
        for provider in &providers {
            for key in [
                "id",
                "name",
                "flow",
                "cli_command",
                "docs_url",
                "disconnect_hint",
                "disconnect_command",
                "disconnectable",
                "status",
            ] {
                assert!(provider.get(key).is_some(), "{key} on {provider}");
            }
            assert_eq!(provider["status"]["logged_in"], false, "{provider}");
            // SPA status shape keys are always present.
            for key in [
                "logged_in",
                "source",
                "source_label",
                "token_preview",
                "expires_at",
                "has_refresh_token",
            ] {
                assert!(
                    provider["status"].get(key).is_some(),
                    "status.{key} on {}",
                    provider["id"]
                );
            }
        }
        // Disconnect decoration mirrors Python oauth.py:601-636.
        assert_eq!(find(&providers, "nous")["disconnectable"], true);
        assert_eq!(find(&providers, "nous")["disconnect_command"], Value::Null);
        let qwen = find(&providers, "qwen-oauth");
        assert_eq!(qwen["disconnectable"], false);
        assert_eq!(
            qwen["disconnect_hint"],
            "Managed by that provider's CLI; remove it there."
        );
        assert_eq!(qwen["completion"], "saved_model");
        assert!(find(&providers, "nous").get("completion").is_none());
        let claude = find(&providers, "claude-code");
        assert_eq!(claude["disconnectable"], false);
        assert_eq!(
            claude["disconnect_hint"],
            "Managed outside Hermes — run the disconnect command to remove it."
        );
        let command = claude["disconnect_command"]
            .as_str()
            .expect("claude disconnect command");
        assert!(command.contains(".claude/.credentials.json"), "{command}");
        // Anthropic is external-but-owned: disconnectable when logged out.
        assert_eq!(find(&providers, "anthropic")["disconnectable"], true);
        assert_eq!(
            find(&providers, "anthropic")["disconnect_hint"],
            Value::Null
        );
    }

    #[tokio::test]
    async fn handler_shape_and_env_fixture_never_leaks_secret() {
        let dir = tempfile::tempdir().expect("tempdir");
        let secret = "sk-fixture-secret-abcdef";
        std::fs::write(
            dir.path().join(".env"),
            format!("ANTHROPIC_API_KEY={secret}\n"),
        )
        .expect("write .env fixture");
        let state = test_state(dir.path());
        let body =
            body_json(list_oauth_providers(State(state), uri("/api/providers/oauth")).await).await;
        let providers = body["providers"].as_array().expect("providers array");
        let anthropic = find(providers, "anthropic");
        assert_eq!(anthropic["status"]["logged_in"], true);
        assert_eq!(anthropic["status"]["source"], "env_var");
        assert_eq!(anthropic["status"]["source_label"], "ANTHROPIC_API_KEY");
        assert_eq!(anthropic["status"]["token_preview"], "…abcdef");
        assert_eq!(
            anthropic["disconnect_hint"],
            "Remove the API key from Settings → Keys instead."
        );
        assert_eq!(anthropic["disconnectable"], false);
        // Other providers stay logged out (no process-env fixtures).
        assert_eq!(find(providers, "nous")["status"]["logged_in"], false);
        let serialized = serde_json::to_string(&body).expect("serialize body");
        assert!(
            !serialized.contains(secret),
            "full secret must never appear: {serialized}"
        );
        assert!(serialized.contains("…abcdef"), "preview present");
    }

    #[tokio::test]
    async fn handler_profile_scoping_reads_only_own_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let other = dir.path().join("profiles").join("coder");
        std::fs::create_dir_all(&other).expect("profile dir");
        std::fs::write(
            other.join(".env"),
            "ANTHROPIC_API_KEY=sk-other-profile-secret-xyz789\n",
        )
        .expect("write profile .env");
        // Give the default home its own distinct key so the profile
        // assertions stay deterministic regardless of the process env
        // (profile .env wins over process env in the merge).
        std::fs::write(
            dir.path().join(".env"),
            "ANTHROPIC_API_KEY=sk-default-home-secret-111222\n",
        )
        .expect("write default .env");
        let state = test_state(dir.path());

        let default_body = body_json(
            list_oauth_providers(State(state.clone()), uri("/api/providers/oauth")).await,
        )
        .await;
        let default_providers = default_body["providers"].as_array().expect("array");
        assert_eq!(
            find(default_providers, "anthropic")["status"]["token_preview"],
            "…111222",
            "default home reads its own .env"
        );

        let scoped_body = body_json(
            list_oauth_providers(State(state), uri("/api/providers/oauth?profile=coder")).await,
        )
        .await;
        let scoped = scoped_body["providers"].as_array().expect("array");
        assert_eq!(
            find(scoped, "anthropic")["status"]["logged_in"],
            true,
            "named profile reads its own .env"
        );
        assert_eq!(
            find(scoped, "anthropic")["status"]["token_preview"],
            "…xyz789"
        );
    }

    #[test]
    fn auth_json_fixture_marks_device_providers_logged_in() {
        let dir = tempfile::tempdir().expect("tempdir");
        let auth = json!({
            "providers": {
                "nous": {
                    "access_token": "head.body.sigsecret9",
                    "refresh_token": "refresh-fixture",
                    "portal_base_url": "https://portal.example.test",
                    "access_expires_at": "2030-01-01T00:00:00Z"
                },
                "openai-codex": { "api_key": "codex-fixture-token-123456" },
                "minimax-oauth": {
                    "access_token": "minimax-fixture",
                    "region": "cn",
                    "expires_at": "2030-01-01T00:00:00Z"
                },
                "xai-oauth": { "api_key": "xai-fixture-token-abcdef" }
            }
        });
        let mut inputs = empty_inputs(dir.path());
        inputs.auth_json = Some(&auth);
        let providers = build_providers(&inputs);

        let nous = &find(&providers, "nous")["status"];
        assert_eq!(nous["logged_in"], true);
        assert_eq!(nous["source"], "nous_portal");
        assert_eq!(nous["source_label"], "https://portal.example.test");
        assert_eq!(nous["token_preview"], "…ecret9");
        assert_eq!(nous["has_refresh_token"], true);
        assert_eq!(nous["free_tier"], false);
        assert_eq!(nous["account_tier"], Value::Null);

        let codex = &find(&providers, "openai-codex")["status"];
        assert_eq!(codex["logged_in"], true);
        assert_eq!(codex["token_preview"], "…123456");
        assert_eq!(codex["has_refresh_token"], false);
        assert_eq!(codex["last_refresh"], Value::Null);

        let minimax = &find(&providers, "minimax-oauth")["status"];
        assert_eq!(minimax["logged_in"], true);
        assert_eq!(minimax["source_label"], "MiniMax (cn)");
        // Python MiniMax card never previews a token.
        assert_eq!(minimax["token_preview"], Value::Null);

        let xai = &find(&providers, "xai-oauth")["status"];
        assert_eq!(xai["logged_in"], true);
        assert_eq!(xai["token_preview"], "…abcdef");

        // Expired MiniMax token reads logged out (Python expiry gate).
        let expired = json!({
            "providers": {
                "minimax-oauth": {
                    "access_token": "minimax-fixture",
                    "expires_at": "2020-01-01T00:00:00Z"
                }
            }
        });
        let mut inputs = empty_inputs(dir.path());
        inputs.auth_json = Some(&expired);
        let providers = build_providers(&inputs);
        assert_eq!(
            find(&providers, "minimax-oauth")["status"]["logged_in"],
            false
        );

        let serialized = serde_json::to_string(&providers).expect("serialize");
        for secret in [
            "sigsecret9",
            "codex-fixture-token-123456",
            "xai-fixture-token-abcdef",
            "refresh-fixture",
        ] {
            assert!(
                !serialized.contains(secret),
                "secret {secret} leaked: {serialized}"
            );
        }
    }

    #[test]
    fn pkce_and_claude_code_file_fixtures() {
        let dir = tempfile::tempdir().expect("tempdir");
        let user_home = tempfile::tempdir().expect("user home tempdir");
        std::fs::write(
            dir.path().join(".anthropic_oauth.json"),
            json!({
                "accessToken": "pkce-fixture-secret-xyz789",
                "refreshToken": "r",
                "expiresAt": 1_900_000_000_000_i64
            })
            .to_string(),
        )
        .expect("pkce fixture");

        let claude_dir = user_home.path().join(".claude");
        std::fs::create_dir_all(&claude_dir).expect("claude dir");
        // Expired Claude Code token: not a usable login.
        std::fs::write(
            claude_dir.join(".credentials.json"),
            json!({
                "claudeAiOauth": {
                    "accessToken": "claude-fixture-secret-000111",
                    "refreshToken": "r",
                    "expiresAt": 1_000_000_000_000_i64
                }
            })
            .to_string(),
        )
        .expect("claude fixture");

        let mut inputs = empty_inputs(dir.path());
        inputs.user_home = Some(user_home.path());
        let providers = build_providers(&inputs);

        let anthropic = &find(&providers, "anthropic")["status"];
        assert_eq!(anthropic["logged_in"], true);
        assert_eq!(anthropic["source"], "hermes_pkce");
        assert_eq!(anthropic["token_preview"], "…xyz789");
        assert_eq!(anthropic["has_refresh_token"], true);
        assert_eq!(anthropic["expires_at"], 1_900_000_000_000_i64);

        let claude = &find(&providers, "claude-code")["status"];
        assert_eq!(claude["logged_in"], false, "expired token: {claude}");

        // Fresh Claude Code token logs in on the same clock.
        std::fs::write(
            claude_dir.join(".credentials.json"),
            json!({
                "claudeAiOauth": {
                    "accessToken": "claude-fixture-secret-000111",
                    "refreshToken": "r",
                    "expiresAt": 1_900_000_000_000_i64
                }
            })
            .to_string(),
        )
        .expect("fresh claude fixture");
        let providers = build_providers(&inputs);
        let claude = &find(&providers, "claude-code")["status"];
        assert_eq!(claude["logged_in"], true);
        assert_eq!(claude["source"], "claude_code_cli");
        assert_eq!(claude["token_preview"], "…000111");

        let serialized = serde_json::to_string(&providers).expect("serialize");
        for secret in ["pkce-fixture-secret-xyz789", "claude-fixture-secret-000111"] {
            assert!(!serialized.contains(secret), "secret leaked: {serialized}");
        }
    }
}
