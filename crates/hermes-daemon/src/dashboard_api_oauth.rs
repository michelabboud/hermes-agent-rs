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
//!
//! The login sub-routes (`oauth.py:754` disconnect, `:828` start,
//! `:886` submit, `:926` poll, `:980` cancel) are implemented below:
//! in-memory device-code sessions with background poller workers for
//! the four `device_code` cards (Nous, OpenAI Codex, MiniMax, xAI),
//! credential state saved to the profile's own `auth.json` in
//! Python's shapes, and Python's error/status mapping (`pending` →
//! `approved`/`error`/`expired`/`cancelled`), plus the Anthropic
//! Hermes-native PKCE login (manual paste, see below). Divergences:
//! the Nous account
//! state is built from the token response without Python's
//! refresh/enrichment round-trip, free-tier guest handoff, and
//! post-sign-in model settle; xAI discovery endpoints are not
//! host-pinned beyond requiring https; provider-profile
//! (`start_device_login`) plug-ins have no Rust registry entries to
//! dispatch to (the registry is empty, as for the catalog).
//!
//! Anthropic PKCE (`agent/anthropic_credentials.py:951`
//! `run_hermes_oauth_login_pure`): Python's dashboard deliberately
//! keeps the Anthropic card `external` (`web_routers/oauth.py`
//! start-route comment: no unattended minting of Claude
//! subscription tokens), but the Hermes-native login itself is a
//! public-client PKCE flow with a *fixed* redirect
//! (`https://console.anthropic.com/oauth/code/callback`,
//! `code=true`): Anthropic registers no loopback redirect for
//! this client, so completion is the manual paste of
//! `code#state` (or the callback URL), exchanged as JSON at
//! `platform.claude.com` (console fallback) and saved to the
//! profile's own `.anthropic_oauth.json`
//! (`{accessToken, refreshToken, expiresAt}`) — the exact shape
//! [`anthropic_status`] already reads. This port exposes that
//! flow on the token-protected start/submit/poll surface (card
//! `flow: "pkce"` when the bundled Anthropic profile carries its
//! PKCE config); no loopback listener is bound for Anthropic.
//!
//! Logins started from a chat ([`ChatLogins`], `/login`) run the same
//! device flows. The chat gets a view without the code; the code is on a
//! page of this dashboard ([`DEVICE_LOGINS_PATH`]).

use std::collections::{BTreeMap, HashMap};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use axum::Json;
use axum::Router;
use axum::extract::{Path as AxumPath, State};
use axum::http::{StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use base64::Engine as _;
use hermes_providers::oauth_pkce::{
    ExposeSecret as _, PkceAuthorization, PkceConfig, begin_pkce_manual, parse_pasted_code,
};
use hermes_providers::{AuthType, ProviderProfile, ProviderRegistry};
use hermes_store::auth_store::{
    codex_refresh_token, read_for_codex_refresh, read_for_codex_save, read_for_credential_save,
    read_for_update as load_auth_store,
};
use serde_json::{Value, json};
use sha2::Digest as _;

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

/// Whether the bundled Anthropic profile carries a usable PKCE
/// config (the catalog emits `flow: "pkce"` for Anthropic only
/// once it does; without one the card stays Python's `external`).
fn anthropic_pkce_configured() -> bool {
    ProviderRegistry::new()
        .resolve_provider("anthropic")
        .and_then(|profile| profile.pkce_config().cloned())
        .is_some_and(|cfg| !cfg.client_id.trim().is_empty())
}

/// The seven curated cards, verbatim from Python
/// `web_server_oauth.py:234-263` (order is display order) —
/// except Anthropic's flow, which is `pkce` while its bundled
/// Hermes-native PKCE config is present (see module docs).
fn curated_catalog() -> Vec<CatalogCard> {
    let anthropic_flow = if anthropic_pkce_configured() {
        "pkce"
    } else {
        "external"
    };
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
            anthropic_flow,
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
    registry_catalog_from(&registry.listed())
}

/// Flow advertised for one registry profile, or `None` when the
/// profile contributes no OAuth card.
///
/// A PKCE config alone is not a wired completion path: no bundled
/// profile registers a loopback PKCE start/completion hook
/// (Python `ProviderProfile.start_pkce_login` defaults to `None`),
/// and this daemon starts no bundled loopback handler. The one
/// wired path is Anthropic's manual paste (fixed vendor redirect,
/// pasted `code#state`, saved by `save_anthropic_pkce_credentials`
/// via the start/submit handlers), so only an Anthropic profile
/// carrying that manual-paste config advertises `pkce`. Every
/// other PKCE-carrying profile — loopback-shaped or manual-shaped
/// — advertises `external` rather than a runnable start this
/// daemon would refuse. The loopback engine stays available to a
/// future provider that supplies a real start and completion hook.
fn registry_flow(profile: &ProviderProfile) -> Option<&'static str> {
    if let Some(config) = profile.pkce_config() {
        let wired_manual_pkce = profile.name == "anthropic"
            && config.is_manual_paste()
            && !config.client_id.trim().is_empty();
        return Some(if wired_manual_pkce {
            "pkce"
        } else {
            "external"
        });
    }
    match profile.auth_type {
        AuthType::OauthDeviceCode => Some("device_code"),
        AuthType::OauthExternal | AuthType::ExternalProcess => Some("external"),
        _ => None,
    }
}

fn registry_catalog_from(profiles: &[ProviderProfile]) -> Vec<CatalogCard> {
    let mut cards = Vec::new();
    for profile in profiles {
        let Some(flow) = registry_flow(profile) else {
            continue;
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

/// Access token from a provider state, top-level or nested under
/// `tokens` (the shape `_save_codex_tokens` / `_save_xai_oauth_tokens`
/// write; Python's status fns read the flattened runtime view).
fn state_token(state: &Value) -> Option<&str> {
    state_str(state, &["api_key", "access_token", "accessToken"]).or_else(|| {
        state
            .get("tokens")
            .and_then(|tokens| state_str(tokens, &["access_token", "accessToken", "api_key"]))
    })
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
    let token = state_token(state);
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
        codex_refresh_token(state).is_some(),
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
            let token = state_token(state);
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
/// daemon's own profile when absent). The mutating login
/// sub-routes live below in this module.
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

// ---- login sessions (Python `web_routers/oauth.py` device flows) -----------

/// OpenAI Codex device-code constants (`auth_codex.py`, issuer from
/// `web_routers/oauth.py:46`).
const CODEX_ISSUER: &str = "https://auth.openai.com";
const CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
const CODEX_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
/// OpenAI's effective device-code lifetime (`_CODEX_EXPIRES_IN`).
const CODEX_EXPIRES_IN_S: u64 = 15 * 60;

/// MiniMax device-code constants (`auth_constants.py`).
const MINIMAX_CLIENT_ID: &str = "78257093-7e40-4613-99e0-527b14b39113";
const MINIMAX_SCOPE: &str = "group_id profile model.completion";
const MINIMAX_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:user_code";
const MINIMAX_GLOBAL_BASE: &str = "https://api.minimax.io";
const MINIMAX_GLOBAL_INFERENCE: &str = "https://api.minimax.io/anthropic";

/// xAI device-code constants (`auth_constants.py`).
const XAI_CLIENT_ID: &str = "b1a00492-073a-47ea-816f-4c329264a828";
const XAI_SCOPE: &str = "openid profile email offline_access grok-cli:access api:access";
const XAI_ISSUER: &str = "https://auth.x.ai";

/// RFC 8628 device-code grant type (shared by Nous and xAI).
const DEVICE_CODE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:device_code";

/// Nous Portal constants (`auth_constants.py`; scope is
/// `nous_install_scope`: inference invoke plus cloud agents).
const NOUS_PORTAL_URL: &str = "https://portal.nousresearch.com";
const NOUS_CLIENT_ID: &str = "hermes-cli";
const NOUS_SCOPE: &str = "inference:invoke cloud_agents:manage";

/// Pool-entry status fields reset on a fresh Codex sync
/// (`auth.py` `_POOL_STATUS_FIELDS`, set to null by
/// `_clear_pool_entry_status`).
const POOL_STATUS_FIELDS: [&str; 7] = [
    "last_status",
    "last_status_at",
    "last_error_code",
    "last_error_reason",
    "last_error_message",
    "last_error_reset_at",
    "status_cleared_at",
];

/// One in-browser OAuth login session (Python's `_oauth_sessions`
/// dict): worker-updated status plus the profile home captured at
/// start, so a save always lands in the profile the user picked.
struct OauthSession {
    provider: String,
    /// Normalized profile name (`None` = the daemon's own profile).
    profile_name: Option<String>,
    home: PathBuf,
    /// `pending` | `approved` | `error` | `expired` | `cancelled`.
    status: String,
    error_message: Option<String>,
    /// Unix seconds (float) when the device code lapses.
    expires_at: Option<f64>,
    cancelled: Arc<AtomicBool>,
    // Nous completion extras (poll response fields, `oauth.py:926`).
    reason: Option<String>,
    account_email: Option<String>,
    model: Option<String>,
    handoff: Option<Value>,
    handoff_status: Option<Value>,
    retryable: Option<Value>,
    retry_after: Option<Value>,
    /// `device_code` | `pkce` (Python session `flow`).
    flow: String,
    /// PKCE verifier/state/challenge for manual-paste sessions
    /// (Anthropic). `Debug` on the authorization redacts secrets.
    pkce_auth: Option<PkceAuthorization>,
    /// Engine config captured at start (endpoints, client,
    /// manual redirect) so submit never re-reads the registry.
    pkce_config: Option<PkceConfig>,
    /// Single-exchange claim (Python `_CLAIM`): set by the one
    /// submit that owns the exchange; later submits observe the
    /// settled verdict instead of exchanging again.
    exchange_claimed: bool,
}

type SessionRef = Arc<Mutex<OauthSession>>;

fn oauth_sessions() -> &'static Mutex<HashMap<String, SessionRef>> {
    static SESSIONS: OnceLock<Mutex<HashMap<String, SessionRef>>> = OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn now_unix_f64() -> f64 {
    now_unix_ms() as f64 / 1000.0
}

/// ISO-8601 `...Z` for an absolute unix time (seconds).
fn iso_at(unix_s: f64) -> String {
    iso_from_unix(unix_s.max(0.0) as u64)
}

/// Random lowercase hex string from `/dev/urandom` (session ids,
/// PKCE material); falls back to time/pid mixing off-Unix.
fn random_hex(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf).map(|()| bytes))
        .unwrap_or(0);
    if filled == 0 {
        let seed =
            (now_unix_ms() as u64) ^ ((std::process::id() as u64) << 32) ^ 0x9e37_79b9_7f4a_7c15;
        let mut x = seed;
        for b in &mut buf {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = (x & 0xff) as u8;
        }
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// URL-safe base64 without padding (PKCE verifier/challenge/state).
fn random_urlsafe(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    if std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_err()
    {
        let hex = random_hex(bytes);
        return hex;
    }
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(buf)
}

/// Drop sessions whose device code has lapsed (Python
/// `_gc_oauth_sessions`, run on every start).
fn gc_oauth_sessions() {
    let now = now_unix_f64();
    oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .retain(|_, sess| {
            let session = sess.lock().expect("oauth session lock");
            // Keep workers reachable by disconnect until they settle, even
            // if an exchange or its save outlives the authorization window.
            (session.status == "pending"
                && (session.flow == "device_code" || session.exchange_claimed))
                || session.expires_at.is_none_or(|exp| exp >= now)
        });
}

/// Register a pending session and return its id + handle.
fn register_session(
    provider: &str,
    profile_name: Option<String>,
    home: PathBuf,
    expires_at: Option<f64>,
) -> (String, SessionRef) {
    let session_id = random_hex(16);
    let sess = Arc::new(Mutex::new(OauthSession {
        provider: provider.to_owned(),
        profile_name,
        home,
        status: "pending".to_owned(),
        error_message: None,
        expires_at,
        cancelled: Arc::new(AtomicBool::new(false)),
        reason: None,
        account_email: None,
        model: None,
        handoff: None,
        handoff_status: None,
        retryable: None,
        retry_after: None,
        flow: "device_code".to_owned(),
        pkce_auth: None,
        pkce_config: None,
        exchange_claimed: false,
    }));
    oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .insert(session_id.clone(), Arc::clone(&sess));
    (session_id, sess)
}

/// Register a pending manual-paste PKCE session (Anthropic) and
/// return its id + handle.
fn register_pkce_session(
    provider: &str,
    profile_name: Option<String>,
    home: PathBuf,
    expires_at: Option<f64>,
    authorization: PkceAuthorization,
    config: PkceConfig,
) -> (String, SessionRef) {
    let session_id = random_hex(16);
    let sess = Arc::new(Mutex::new(OauthSession {
        provider: provider.to_owned(),
        profile_name,
        home,
        status: "pending".to_owned(),
        error_message: None,
        expires_at,
        cancelled: Arc::new(AtomicBool::new(false)),
        reason: None,
        account_email: None,
        model: None,
        handoff: None,
        handoff_status: None,
        retryable: None,
        retry_after: None,
        flow: "pkce".to_owned(),
        pkce_auth: Some(authorization),
        pkce_config: Some(config),
        exchange_claimed: false,
    }));
    oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .insert(session_id.clone(), Arc::clone(&sess));
    (session_id, sess)
}

fn find_session(session_id: &str) -> Option<SessionRef> {
    oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .get(session_id)
        .map(Arc::clone)
}

/// Normalize a `?profile=` value the way Python's
/// `_oauth_profile_name` does for session comparison (default and
/// absent collapse to `None`); validity itself is `profile_home`'s.
fn normalized_profile_name(raw: Option<&str>) -> Option<String> {
    let name = raw?.trim();
    if name.is_empty() || name == "default" || name == "current" {
        None
    } else {
        Some(name.to_owned())
    }
}

/// House error body: `{"detail": …, "error": …, "ok": false}`.
fn oauth_error(status: StatusCode, code: &str, detail: String) -> Response {
    (
        status,
        Json(json!({ "detail": detail, "error": code, "ok": false })),
    )
        .into_response()
}

/// The full catalog (curated + registry) for provider lookups.
fn full_catalog() -> Vec<CatalogCard> {
    let mut cards = curated_catalog();
    let mut seen: Vec<String> = cards.iter().map(|c| c.id.clone()).collect();
    for extra in registry_catalog() {
        if !seen.contains(&extra.id) {
            seen.push(extra.id.clone());
            cards.push(extra);
        }
    }
    cards
}

// ---- auth store writes (the profile's own `auth.json`) -----------------------

/// Mutable object section of the auth store (`providers`,
/// `credential_pool`), created when absent.
fn section_mut<'a>(store: &'a mut Value, name: &str) -> &'a mut serde_json::Map<String, Value> {
    if store.get(name).is_none() {
        store[name] = json!({});
    }
    store
        .get_mut(name)
        .and_then(Value::as_object_mut)
        .expect("section was validated when loading the auth store")
}

fn empty_auth_store() -> Value {
    json!({ "version": 1, "providers": {}, "credential_pool": {} })
}

/// A dashboard auth writer shares the config lock with agent credential
/// pool persistence and other profile writers. All presence checks and
/// mutations use the state read inside this transaction.
struct AuthWrite<'a> {
    home: &'a Path,
    _lock: hermes_config::ConfigWriteLock,
}

impl<'a> AuthWrite<'a> {
    fn acquire(home: &'a Path) -> std::io::Result<Self> {
        let lock = hermes_config::ConfigWriteLock::acquire(home)
            .map_err(|e| std::io::Error::other(format!("auth store lock: {e}")))?;
        Ok(Self { home, _lock: lock })
    }

    fn save(&self, store: &Value) -> std::io::Result<()> {
        let text = serde_json::to_string_pretty(store)?;
        hermes_config::atomic_write_with_mode(&self.home.join("auth.json"), text.as_bytes(), 0o600)
            .map_err(|e| std::io::Error::other(format!("auth store write: {e}")))
    }

    fn load_for_credential_save(&self) -> std::io::Result<Value> {
        Ok(read_for_credential_save(self.home)?.unwrap_or_else(empty_auth_store))
    }

    fn update_credentials(&self, mutate: impl FnOnce(&mut Value)) -> std::io::Result<()> {
        let mut store = self.load_for_credential_save()?;
        mutate(&mut store);
        self.save(&store)
    }
}

/// Python `_store_provider_state`: write `providers.<id>`, optionally
/// making the provider active.
fn store_provider_state(store: &mut Value, id: &str, state: Value, set_active: bool) {
    section_mut(store, "providers").insert(id.to_owned(), state);
    if set_active {
        store["active_provider"] = Value::String(id.to_owned());
    }
}

/// Python `mark_provider_active_if_unset`.
fn mark_provider_active_if_unset(store: &mut Value, id: &str) {
    let unset = store
        .get("active_provider")
        .and_then(Value::as_str)
        .map(|v| v.trim().is_empty())
        .unwrap_or(true);
    if unset {
        store["active_provider"] = Value::String(id.to_owned());
    }
}

/// Existing `providers.<id>` object, or an empty object.
fn existing_provider_state(store: &Value, id: &str) -> Value {
    store
        .get("providers")
        .and_then(|p| p.get(id))
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}))
}

/// Python `_save_codex_tokens` (fresh-login leg): singleton state plus
/// the credential-pool sync (`_sync_codex_pool_entries`): the
/// `device_code` entry always follows; a `manual:device_code` entry
/// follows only when it previously aliased the singleton token.
fn save_codex_tokens(
    auth: &AuthWrite<'_>,
    access_token: &str,
    refresh_token: &str,
) -> std::io::Result<()> {
    let last_refresh = iso_at(now_unix_f64());
    let mut store = read_for_codex_save(auth.home)?.unwrap_or_else(empty_auth_store);
    let mut state = existing_provider_state(&store, "openai-codex");
    let prev_access = state
        .get("tokens")
        .and_then(|t| t.get("access_token"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    state["tokens"] = json!({
        "access_token": access_token,
        "refresh_token": refresh_token,
    });
    state["last_refresh"] = Value::String(last_refresh.clone());
    state["auth_mode"] = Value::String("chatgpt".to_owned());
    store_provider_state(&mut store, "openai-codex", state, true);
    let entries = store
        .get_mut("credential_pool")
        .and_then(Value::as_object_mut)
        .and_then(|pool| pool.get_mut("openai-codex"))
        .and_then(Value::as_array_mut);
    if let Some(entries) = entries {
        for entry in entries.iter_mut().filter(|e| e.is_object()) {
            let source = entry.get("source").and_then(Value::as_str).unwrap_or("");
            let is_alias = source == "manual:device_code"
                && prev_access.is_some()
                && entry.get("access_token").and_then(Value::as_str) == prev_access.as_deref();
            if source == "device_code" || is_alias {
                entry["access_token"] = Value::String(access_token.to_owned());
                if !refresh_token.is_empty() {
                    entry["refresh_token"] = Value::String(refresh_token.to_owned());
                }
                entry["last_refresh"] = Value::String(last_refresh.clone());
                for field in POOL_STATUS_FIELDS {
                    entry[field] = Value::Null;
                }
            }
        }
    }
    auth.save(&store)
}

/// Persist a provider state built by a device-flow worker
/// (`_store_provider_state` with the provider's active semantics).
fn save_provider_state_file(
    auth: &AuthWrite<'_>,
    provider_id: &str,
    state: Value,
    set_active: bool,
) -> std::io::Result<()> {
    auth.update_credentials(|store| {
        store_provider_state(store, provider_id, state, set_active);
    })
}

/// Python `_save_xai_oauth_tokens` dashboard leg (`set_active=False`,
/// then first-credential activation).
fn save_xai_tokens(auth: &AuthWrite<'_>, tokens: Value, discovery: Value) -> std::io::Result<()> {
    let last_refresh = iso_at(now_unix_f64());
    auth.update_credentials(|store| {
        let mut state = existing_provider_state(store, "xai-oauth");
        state["tokens"] = tokens;
        state["last_refresh"] = Value::String(last_refresh);
        state["auth_mode"] = Value::String("oauth_device_code".to_owned());
        state["discovery"] = discovery;
        store_provider_state(store, "xai-oauth", state, false);
        mark_provider_active_if_unset(store, "xai-oauth");
    })
}

fn clear_provider_in_store(store: &mut Value, provider_id: &str) -> bool {
    let mut cleared = false;
    for section in ["providers", "credential_pool"] {
        if let Some(obj) = store.get_mut(section).and_then(Value::as_object_mut)
            && obj.remove(provider_id).is_some()
        {
            cleared = true;
        }
    }
    if store.get("active_provider").and_then(Value::as_str) == Some(provider_id) {
        store["active_provider"] = Value::Null;
        cleared = true;
    }
    cleared
}

/// Drop only Hermes-minted Anthropic OAuth rows, keeping API keys and
/// rows managed outside Hermes. Clear the provider entry if no rows remain.
fn clear_anthropic_in_store(store: &mut Value) -> bool {
    let rows: Vec<Value> = store
        .get("credential_pool")
        .and_then(|pool| pool.get("anthropic"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let minted: Vec<String> = rows
        .iter()
        .filter(|row| row.is_object())
        .filter(|row| {
            row.get("auth_type").and_then(Value::as_str) == Some("oauth") && {
                let source = row.get("source").and_then(Value::as_str).unwrap_or("");
                source != "claude_code" && !source.starts_with("env:")
            }
        })
        .filter_map(|row| row.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    let kept: Vec<Value> = rows
        .iter()
        .filter(|row| {
            !(row.is_object()
                && row
                    .get("id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| minted.iter().any(|m| m == id)))
        })
        .cloned()
        .collect();
    if !kept.is_empty() {
        if !minted.is_empty() {
            section_mut(store, "credential_pool")
                .insert("anthropic".to_owned(), Value::Array(kept));
            true
        } else {
            false
        }
    } else {
        clear_provider_in_store(store, "anthropic")
    }
}

// ---- Anthropic Hermes-native PKCE (manual paste) -----------------------------

/// Anthropic token-endpoint User-Agent (Python
/// `anthropic_credentials.py:43`): the endpoint 429s `claude-code/`
/// and browser UAs there.
const ANTHROPIC_TOKEN_USER_AGENT: &str = "axios/1.7.9";

/// OAuth error codes marking a dead grant at every token endpoint
/// (Python `_OAUTH_GRANT_DEAD_CODES`): replaying the exchange at
/// the fallback endpoint would be wrong.
const ANTHROPIC_OAUTH_DEAD_CODES: [&str; 3] =
    ["invalid_grant", "invalid_token", "refresh_token_reused"];

/// Bundled Anthropic PKCE config as an engine config, when the
/// bundled profile carries one (it does — see `bundled.rs`).
fn anthropic_pkce_engine_config() -> Option<PkceConfig> {
    ProviderRegistry::new()
        .resolve_provider("anthropic")
        .and_then(|profile| profile.pkce_config().cloned())
        .map(PkceConfig::from)
}

/// Save exchanged Anthropic tokens to the profile's own
/// `.anthropic_oauth.json` in Python's singleton shape
/// (`_write_hermes_oauth_credentials`: `accessToken`,
/// `refreshToken`, `expiresAt` epoch-ms), written atomically with
/// owner-only permissions, then mark Anthropic active if unset
/// (Python `oauth_pkce.finish`). Token values never enter errors.
fn save_anthropic_pkce_credentials(
    auth: &AuthWrite<'_>,
    access_token: &str,
    refresh_token: Option<&str>,
    expires_at_ms: i64,
) -> std::io::Result<()> {
    let mut store = auth.load_for_credential_save()?;
    let creds = json!({
        "accessToken": access_token,
        "refreshToken": refresh_token,
        "expiresAt": expires_at_ms,
    });
    let text = serde_json::to_string_pretty(&creds)?;
    hermes_config::atomic_write_with_mode(
        &auth.home.join(".anthropic_oauth.json"),
        text.as_bytes(),
        0o600,
    )
    .map_err(|e| std::io::Error::other(format!("Anthropic OAuth credentials write: {e}")))?;
    mark_provider_active_if_unset(&mut store, "anthropic");
    auth.save(&store)
}

/// Python `_oauth_token_state` expiry leg: a finite numeric
/// `expires_in` in `[0, 10 years]` wins, anything else counts as
/// 3600s; result is epoch milliseconds.
fn anthropic_expires_at_ms(payload: &Value, now_ms: i64) -> i64 {
    const MAX_EXPIRES_IN_S: f64 = 10.0 * 365.0 * 86_400.0;
    let expires_in_s = payload
        .get("expires_in")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0 && *v <= MAX_EXPIRES_IN_S)
        .unwrap_or(3600.0);
    now_ms + (expires_in_s * 1000.0) as i64
}

/// Python `AnthropicOAuthError.relogin_required`: HTTP 400/401
/// with a dead-grant error code.
fn anthropic_relogin_required(status: u16, payload: &Value) -> bool {
    if status != 400 && status != 401 {
        return false;
    }
    let code = json_str(payload, "error").unwrap_or("");
    ANTHROPIC_OAUTH_DEAD_CODES.contains(&code)
}

/// Anthropic code exchange (`run_hermes_oauth_login_pure` +
/// `_post_oauth_token`): JSON POST `{grant_type, client_id, code,
/// state, redirect_uri, code_verifier}` to each token endpoint in
/// order, stopping at a dead grant. Error text carries the
/// provider's error code/description only — never token material.
async fn anthropic_exchange_code(
    client: &reqwest::Client,
    token_urls: &[String],
    config: &PkceConfig,
    authorization: &PkceAuthorization,
    code: &str,
) -> Result<Value, String> {
    let redirect_uri = config
        .manual_redirect_uri
        .clone()
        .ok_or_else(|| "anthropic pkce config has no manual redirect uri".to_owned())?;
    let body = json!({
        "grant_type": "authorization_code",
        "client_id": config.client_id,
        "code": code,
        "state": authorization.state,
        "redirect_uri": redirect_uri,
        "code_verifier": authorization.verifier.expose_secret(),
    });
    let bytes = serde_json::to_vec(&body).map_err(|e| e.to_string())?;
    let mut last_error: Option<String> = None;
    for url in token_urls {
        let sent = client
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::USER_AGENT, ANTHROPIC_TOKEN_USER_AGENT)
            .body(bytes.clone())
            .send()
            .await;
        match sent {
            Ok(resp) => {
                let status = resp.status().as_u16();
                let text = body_text_capped(resp, 1 << 20).await;
                if status == 200 {
                    let payload: Value = serde_json::from_str(&text).map_err(|e| {
                        format!("anthropic token exchange returned invalid JSON: {e}")
                    })?;
                    if json_str(&payload, "access_token").is_none_or(|s| s.is_empty()) {
                        return Err(
                            "anthropic token exchange did not return access_token".to_owned()
                        );
                    }
                    return Ok(payload);
                }
                let payload: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                let error_code = json_str(&payload, "error").unwrap_or("");
                let detail = http_error_detail_from_value(&payload);
                let message = match (error_code, detail.as_str()) {
                    ("", "") => format!("anthropic token exchange failed (HTTP {status})"),
                    (_, "") => format!("{error_code} (HTTP {status})"),
                    ("", _) => format!("{detail} (HTTP {status})"),
                    _ => format!("{error_code}: {detail} (HTTP {status})"),
                };
                last_error = Some(message);
                if anthropic_relogin_required(status, &payload) {
                    break;
                }
            }
            Err(e) => {
                last_error = Some(e.to_string());
            }
        }
    }
    Err(last_error.unwrap_or_else(|| "anthropic token exchange failed".to_owned()))
}

/// Verdict of one Anthropic manual-paste submit.
enum PkceSubmitVerdict {
    /// Exchanged and saved in this call; the session is approved.
    Approved,
    /// The session was already approved (repeat submit observes
    /// the settled verdict; nothing is exchanged again).
    AlreadyApproved,
    /// Refused or failed; the session is settled unless another
    /// submit owns the in-flight exchange.
    Failed(String),
}

/// Anthropic submit core (Python `oauth_pkce.submit` + `finish`
/// legs, single-exchange claim included): parse the pasted
/// `code#state` / callback URL (constant-time state), claim the
/// one exchange, exchange, and save credentials exactly once
/// under the cancel-aware saver. A settled or claimed session
/// never exchanges twice.
async fn submit_anthropic_pkce(
    sess: &SessionRef,
    raw_code: &str,
    token_urls: &[String],
    client: &reqwest::Client,
) -> PkceSubmitVerdict {
    submit_anthropic_pkce_with(sess, raw_code, async |config, authorization, code| {
        anthropic_exchange_code(client, token_urls, config, authorization, code).await
    })
    .await
}

/// Once the exchange starts, the code stays spent even if the submit
/// future is dropped before the endpoint's verdict arrives.
struct PkceExchangeClaim(SessionRef);

impl Drop for PkceExchangeClaim {
    fn drop(&mut self) {
        let mut s = self.0.lock().unwrap_or_else(|error| error.into_inner());
        if s.status == "pending" {
            if s.cancelled.load(Ordering::SeqCst) {
                s.status = "cancelled".to_owned();
            } else {
                s.status = "error".to_owned();
                s.error_message =
                    Some("OAuth exchange was interrupted. Start a new login.".to_owned());
            }
        }
    }
}

async fn submit_anthropic_pkce_with(
    sess: &SessionRef,
    raw_code: &str,
    exchange: impl AsyncFnOnce(&PkceConfig, &PkceAuthorization, &str) -> Result<Value, String>,
) -> PkceSubmitVerdict {
    let (authorization, config, home) = {
        let mut s = sess.lock().expect("oauth session lock");
        if s.cancelled.load(Ordering::SeqCst) {
            if s.status == "pending" {
                s.status = "cancelled".to_owned();
            }
            return PkceSubmitVerdict::Failed("OAuth session was cancelled.".to_owned());
        }
        if s.status == "approved" {
            return PkceSubmitVerdict::AlreadyApproved;
        }
        if s.status != "pending" {
            return PkceSubmitVerdict::Failed(
                s.error_message
                    .clone()
                    .unwrap_or_else(|| format!("OAuth session is {}", s.status)),
            );
        }
        if s.exchange_claimed {
            return PkceSubmitVerdict::Failed(
                "OAuth exchange already in progress for this session.".to_owned(),
            );
        }
        let (Some(authorization), Some(config)) = (s.pkce_auth.clone(), s.pkce_config.clone())
        else {
            return PkceSubmitVerdict::Failed(format!("submit not supported for {}", s.provider));
        };
        (authorization, config, s.home.clone())
    };
    let code = match parse_pasted_code(raw_code, &authorization.state) {
        Ok(code) => code,
        Err(e) => {
            let mut s = sess.lock().expect("oauth session lock");
            if s.cancelled.load(Ordering::SeqCst) {
                s.status = "cancelled".to_owned();
            } else if s.status == "pending" && !s.exchange_claimed {
                s.status = "error".to_owned();
                s.error_message = Some(e.to_string());
            }
            return PkceSubmitVerdict::Failed(e.to_string());
        }
    };
    {
        let mut s = sess.lock().expect("oauth session lock");
        if s.cancelled.load(Ordering::SeqCst) {
            if s.status == "pending" {
                s.status = "cancelled".to_owned();
            }
            return PkceSubmitVerdict::Failed("OAuth session was cancelled.".to_owned());
        }
        if s.status == "approved" {
            return PkceSubmitVerdict::AlreadyApproved;
        }
        if s.status != "pending" || s.exchange_claimed {
            return PkceSubmitVerdict::Failed(s.error_message.clone().unwrap_or_else(|| {
                "OAuth exchange already in progress for this session.".to_owned()
            }));
        }
        s.exchange_claimed = true;
    }
    let claim = PkceExchangeClaim(sess.clone());
    match exchange(&config, &authorization, &code).await {
        Ok(payload) => {
            let access_token = json_str(&payload, "access_token").unwrap_or("").to_owned();
            let refresh_token = json_str(&payload, "refresh_token").map(str::to_owned);
            let expires_at_ms = anthropic_expires_at_ms(&payload, now_unix_ms());
            // The exchange consumed the code. Give settlement to a task that
            // survives a dropped request while still honoring explicit cancel.
            let save_task = tokio::spawn(async move {
                let claim = claim;
                save_unless_cancelled(&claim.0, &home, move |auth| {
                    save_anthropic_pkce_credentials(
                        auth,
                        &access_token,
                        refresh_token.as_deref(),
                        expires_at_ms,
                    )
                })
                .await
            });
            let saved = match save_task.await {
                Ok(saved) => saved,
                Err(error) => {
                    finish_session_error(
                        sess,
                        format!("OAuth credential settlement failed: {error}"),
                    );
                    false
                }
            };
            if saved {
                PkceSubmitVerdict::Approved
            } else {
                let s = sess.lock().expect("oauth session lock");
                PkceSubmitVerdict::Failed(
                    s.error_message
                        .clone()
                        .unwrap_or_else(|| "OAuth session was cancelled.".to_owned()),
                )
            }
        }
        Err(message) => {
            finish_session_error(sess, message.clone());
            PkceSubmitVerdict::Failed(message)
        }
    }
}

// ---- provider HTTP (device-code endpoints) -----------------------------------

fn oauth_http_client(timeout_s: u64) -> Result<reqwest::Client, String> {
    // Redirects stay disabled: a vendor response that redirects
    // a credential-bearing request is an error, never followed.
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(timeout_s))
        .build()
        .map_err(|e| e.to_string())
}

/// Response body as lossy text, char-capped (Python's bounded error
/// reads; 1 MiB for JSON bodies mirrors `_cap_codex_response_body`).
async fn body_text_capped(resp: reqwest::Response, limit: usize) -> String {
    match resp.bytes().await {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            if text.chars().count() > limit {
                let cut: String = text.chars().take(limit).collect();
                format!("{cut}...[truncated]")
            } else {
                text
            }
        }
        Err(_) => String::new(),
    }
}

async fn resp_json_value(resp: reqwest::Response) -> Result<Value, String> {
    let text = body_text_capped(resp, 1 << 20).await;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

fn json_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn json_i64(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_f64().map(|f| f as i64))
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

/// Sleep in short ticks until `dur` elapses; cancel wins immediately
/// (Python `_cancellable_sleep` / `poll_until`).
async fn sleep_unless_cancelled(dur: Duration, cancelled: &AtomicBool) -> Result<(), PollError> {
    let deadline = Instant::now() + dur;
    loop {
        if cancelled.load(Ordering::SeqCst) {
            return Err(PollError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(());
        }
        tokio::time::sleep((deadline - now).min(Duration::from_millis(100))).await;
    }
}

/// Device-token poll failure (Python `auth_device_flow` exceptions).
enum PollError {
    /// User cancelled the session.
    Cancelled,
    /// Device code lapsed; `unavailable` is the last edge/service
    /// HTTP status when the endpoint itself was down (0 = clean lapse).
    Expired {
        /// HTTP status of the latest edge/service failure, or 0.
        unavailable: u16,
    },
    /// Terminal OAuth/transport failure with a user-facing message.
    Failed {
        /// Machine-ish reason (usually the OAuth error code).
        reason: String,
        /// User-facing message.
        message: String,
    },
}

/// RFC 8628 polling loop shared by Nous and xAI
/// (`auth_device_flow._poll_device_token_generic`): pending sleeps,
/// slow_down grows the interval (cap 30s), spelling of the deadline
/// and edge backoffs (Retry-After, capped 60s) mirror Python.
#[allow(clippy::too_many_arguments)]
async fn poll_device_token_generic(
    client: &reqwest::Client,
    url: &str,
    form: &[(&str, &str)],
    expires_in_s: u64,
    interval_s: u64,
    cancelled: &AtomicBool,
    non_json_msg: &str,
    error_prefix: &str,
) -> Result<Value, PollError> {
    let deadline = Instant::now() + Duration::from_secs(expires_in_s.max(1));
    let mut current_interval = interval_s.max(1);
    let mut edge_backoff: u64 = 0;
    let mut unavailable: u16 = 0;
    while Instant::now() < deadline {
        if cancelled.load(Ordering::SeqCst) {
            return Err(PollError::Cancelled);
        }
        let resp = client
            .post(url)
            .form(form)
            .send()
            .await
            .map_err(|e| PollError::Failed {
                reason: "transport".to_owned(),
                message: e.to_string(),
            })?;
        let status = resp.status().as_u16();
        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.trim().parse::<u64>().ok());
        let vercel_mitigated = resp.headers().contains_key("x-vercel-mitigated");
        let text = body_text_capped(resp, 1 << 20).await;
        if status == 200 {
            return serde_json::from_str(&text).map_err(|e| PollError::Failed {
                reason: "invalid_response".to_owned(),
                message: format!("token endpoint returned invalid JSON: {e}"),
            });
        }
        let Ok(payload) = serde_json::from_str::<Value>(&text) else {
            if status == 408
                || status == 429
                || status >= 500
                || (status == 403 && vercel_mitigated)
            {
                unavailable = status;
                edge_backoff = match retry_after {
                    Some(ra) => current_interval.max(ra).min(60),
                    None => (edge_backoff * 2).max(current_interval * 2).clamp(5, 60),
                };
                let remaining = deadline.saturating_duration_since(Instant::now());
                sleep_unless_cancelled(Duration::from_secs(edge_backoff).min(remaining), cancelled)
                    .await?;
                continue;
            }
            return Err(PollError::Failed {
                reason: "non_json_error".to_owned(),
                message: non_json_msg.to_owned(),
            });
        };
        edge_backoff = 0;
        unavailable = 0;
        let error_code = payload
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        match error_code.as_str() {
            "authorization_pending" => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                sleep_unless_cancelled(
                    Duration::from_secs(current_interval).min(remaining),
                    cancelled,
                )
                .await?;
            }
            "slow_down" => {
                current_interval = (current_interval + 1).min(30);
                sleep_unless_cancelled(Duration::from_secs(current_interval), cancelled).await?;
            }
            "expired_token" => return Err(PollError::Expired { unavailable: 0 }),
            _ => {
                // Known OAuth reason codes and numeric status
                // only: arbitrary vendor error payloads
                // (descriptions, bodies) never reach status or
                // error JSON.
                let code = if error_code.is_empty() {
                    "oauth_error".to_owned()
                } else {
                    error_code
                };
                let message = if error_prefix.is_empty() {
                    format!("{code} (HTTP {status})")
                } else {
                    format!("{error_prefix}{code} (HTTP {status})")
                };
                return Err(PollError::Failed {
                    reason: code,
                    message,
                });
            }
        }
    }
    Err(PollError::Expired { unavailable })
}

/// Short provider error detail from a JSON body (Python
/// `_http_response_error_detail`).
fn http_error_detail_from_value(payload: &Value) -> String {
    if let Some(error) = payload.get("error")
        && error.is_object()
    {
        let parts: Vec<&str> = ["message", "error_description", "code", "type"]
            .iter()
            .filter_map(|k| error.get(*k).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !parts.is_empty() {
            return parts.join(": ");
        }
    }
    for key in ["error", "detail", "message", "error_description"] {
        if let Some(s) = payload.get(key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            return s.trim().to_owned();
        }
    }
    String::new()
}

/// Dashboard-facing Codex start failure text
/// (`_codex_device_code_start_error`).
fn codex_start_error_text(status: u16, body_text: &str) -> String {
    let detail = serde_json::from_str::<Value>(body_text)
        .map(|v| http_error_detail_from_value(&v))
        .unwrap_or_else(|_| body_text.trim().chars().take(500).collect());
    let lower = detail.to_lowercase();
    let message =
        if lower.contains("device") && (lower.contains("authori") || lower.contains("enable")) {
            "OpenAI rejected the device-code login request. Your OpenAI \
         account may need device-code authorization enabled before Hermes \
         can start this dashboard login. Enable device-code authorization \
         in OpenAI, then return here and click Login again."
        } else {
            "OpenAI rejected the device-code login request. Please try Login \
         again from the dashboard after checking your OpenAI account settings."
        };
    if detail.is_empty() {
        format!("{message} (HTTP {status})")
    } else {
        format!("{message} (HTTP {status}: {detail})")
    }
}

/// Codex step 1 (`_codex_request_user_code`): request a device code;
/// transport blips retry twice with linear backoff (`_codex_post`).
async fn codex_request_user_code(client: &reqwest::Client) -> Result<Value, String> {
    let url = format!("{CODEX_ISSUER}/api/accounts/deviceauth/usercode");
    let mut attempt: u64 = 1;
    loop {
        let sent = client
            .post(&url)
            .json(&json!({ "client_id": CODEX_CLIENT_ID }))
            .send()
            .await;
        match sent {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if status != 200 {
                    let text = body_text_capped(resp, 16 * 1024).await;
                    return Err(codex_start_error_text(status, &text));
                }
                let mut data = resp_json_value(resp).await?;
                let interval = data.get("interval").and_then(json_i64).unwrap_or(5).max(3);
                data["interval"] = json!(interval);
                if json_str(&data, "user_code").is_none_or(|s| s.is_empty())
                    || json_str(&data, "device_auth_id").is_none_or(|s| s.is_empty())
                {
                    return Err(
                        "device-code response missing user_code or device_auth_id".to_owned()
                    );
                }
                return Ok(data);
            }
            Err(err) => {
                if attempt >= 3 {
                    return Err(err.to_string());
                }
                tokio::time::sleep(Duration::from_secs(attempt)).await;
                attempt += 1;
            }
        }
    }
}

/// Codex step 3 (`_codex_exchange_tokens`): authorization code →
/// token pair at the OAuth token URL (form-encoded, blip-retried).
async fn codex_exchange_tokens(
    client: &reqwest::Client,
    authorization_code: &str,
    code_verifier: &str,
) -> Result<(String, String), String> {
    if authorization_code.is_empty() || code_verifier.is_empty() {
        return Err("device-auth response missing authorization_code/code_verifier".to_owned());
    }
    let redirect_uri = format!("{CODEX_ISSUER}/deviceauth/callback");
    let form: [(&str, &str); 5] = [
        ("grant_type", "authorization_code"),
        ("code", authorization_code),
        ("redirect_uri", &redirect_uri),
        ("client_id", CODEX_CLIENT_ID),
        ("code_verifier", code_verifier),
    ];
    let mut attempt: u64 = 1;
    loop {
        let sent = client.post(CODEX_TOKEN_URL).form(&form).send().await;
        match sent {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if status != 200 {
                    return Err(format!("token exchange returned {status}"));
                }
                let tokens = resp_json_value(resp).await?;
                let access = json_str(&tokens, "access_token").unwrap_or("").to_owned();
                if access.is_empty() {
                    return Err("token exchange did not return access_token".to_owned());
                }
                let refresh = json_str(&tokens, "refresh_token").unwrap_or("").to_owned();
                return Ok((access, refresh));
            }
            Err(err) => {
                if attempt >= 3 {
                    return Err(err.to_string());
                }
                tokio::time::sleep(Duration::from_secs(attempt)).await;
                attempt += 1;
            }
        }
    }
}

/// MiniMax PKCE pair (`_minimax_pkce_pair`): verifier, S256
/// challenge, anti-CSRF state.
fn minimax_pkce_pair() -> (String, String, String) {
    let verifier: String = random_urlsafe(72).chars().take(96).collect();
    let digest = sha2::Sha256::digest(verifier.as_bytes());
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest);
    (verifier, challenge, random_urlsafe(16))
}

/// MiniMax expiry resolution (`_minimax_resolve_token_expiry_unix`):
/// large values are unix-ms epochs, small ones are TTL seconds.
fn minimax_expiry_unix(expired_in: i64, now_unix: f64) -> f64 {
    let now_ms = (now_unix * 1000.0) as i64;
    if expired_in > now_ms / 2 {
        expired_in as f64 / 1000.0
    } else {
        now_unix + expired_in.max(1) as f64
    }
}

/// MiniMax poll-error message (`_minimax_poll_token`): the body's
/// `base_resp.status_msg` when present, else the raw body text.
fn minimax_error_msg_from_text(text: &str) -> String {
    if let Ok(payload) = serde_json::from_str::<Value>(text)
        && let Some(msg) = payload
            .get("base_resp")
            .and_then(|b| b.get("status_msg"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
    {
        return msg.trim().to_owned();
    }
    text.trim().to_owned()
}

/// MiniMax step 1 (`_minimax_request_user_code`): form POST with a
/// PKCE challenge; the echoed state must match.
async fn minimax_request_user_code(
    client: &reqwest::Client,
    portal_base_url: &str,
    code_challenge: &str,
    state: &str,
) -> Result<Value, String> {
    let request_id = random_hex(16);
    let form: [(&str, &str); 6] = [
        ("response_type", "code"),
        ("client_id", MINIMAX_CLIENT_ID),
        ("scope", MINIMAX_SCOPE),
        ("code_challenge", code_challenge),
        ("code_challenge_method", "S256"),
        ("state", state),
    ];
    let resp = client
        .post(format!("{portal_base_url}/oauth/code"))
        .header("x-request-id", request_id)
        .form(&form)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let reason = resp.status().canonical_reason().unwrap_or("").to_owned();
    if status != 200 {
        let body = body_text_capped(resp, 16 * 1024).await;
        let shown = if body.trim().is_empty() {
            &reason
        } else {
            &body
        };
        return Err(format!(
            "MiniMax OAuth authorization failed: {}",
            shown.trim()
        ));
    }
    let payload = resp_json_value(resp).await?;
    for field in ["user_code", "verification_uri", "expired_in"] {
        if payload.get(field).is_none() {
            return Err(format!("MiniMax OAuth response missing field: {field}"));
        }
    }
    if json_str(&payload, "state") != Some(state) {
        return Err("MiniMax OAuth state mismatch (possible CSRF).".to_owned());
    }
    Ok(payload)
}

/// xAI OIDC discovery (`_xai_oauth_discovery`): endpoints must be
/// present https URLs (host pinning is a documented divergence).
/// Fixed refusal for untrusted xAI discovery endpoints (never
/// echoes the suspect URL).
const XAI_DISCOVERY_REFUSAL: &str = "xAI OIDC discovery response carried an untrusted endpoint.";

fn validate_xai_endpoint(url: &str) -> Result<(), String> {
    hermes_llm::oauth_refresh::validate_xai_endpoint(url)
        .map_err(|_| XAI_DISCOVERY_REFUSAL.to_owned())
}

/// Validate one xAI discovery document's endpoints under P2's
/// exact origin rules (pure: fixtures never touch the network).
/// Returns `(authorization_endpoint, token_endpoint)`; refusals
/// use a fixed message that never echoes the suspect URL.
fn validate_xai_discovery_doc(payload: &Value) -> Result<(String, String), String> {
    let authorization = json_str(payload, "authorization_endpoint")
        .unwrap_or("")
        .trim();
    let token = json_str(payload, "token_endpoint").unwrap_or("").trim();
    if authorization.is_empty() || token.is_empty() {
        return Err(XAI_DISCOVERY_REFUSAL.to_owned());
    }
    validate_xai_endpoint(authorization)?;
    validate_xai_endpoint(token)?;
    Ok((authorization.to_owned(), token.to_owned()))
}

async fn xai_discovery(client: &reqwest::Client) -> Result<Value, String> {
    let url = format!("{XAI_ISSUER}/.well-known/openid-configuration");
    let resp = client
        .get(&url)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .await
        .map_err(|e| format!("xAI OIDC discovery failed: {e}"))?;
    let status = resp.status().as_u16();
    if status != 200 {
        return Err(format!("xAI OIDC discovery returned status {status}."));
    }
    let payload = resp_json_value(resp).await?;
    let (authorization, token) = validate_xai_discovery_doc(&payload)?;
    Ok(json!({
        "authorization_endpoint": authorization,
        "token_endpoint": token,
    }))
}

/// xAI step 1 (`_xai_oauth_request_device_code`).
async fn xai_request_device_code(client: &reqwest::Client) -> Result<Value, String> {
    let form: [(&str, &str); 2] = [("client_id", XAI_CLIENT_ID), ("scope", XAI_SCOPE)];
    let resp = client
        .post(format!("{XAI_ISSUER}/oauth2/device/code"))
        .form(&form)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    if status != 200 {
        let text = body_text_capped(resp, 16 * 1024).await;
        let mut msg = format!("xAI device-code request failed (HTTP {status}).");
        if !text.trim().is_empty() {
            msg.push_str(&format!(" Response: {}", text.trim()));
        }
        return Err(msg);
    }
    let payload = resp_json_value(resp).await?;
    let missing: Vec<&str> = [
        "device_code",
        "user_code",
        "verification_uri",
        "verification_uri_complete",
        "expires_in",
        "interval",
    ]
    .into_iter()
    .filter(|f| payload.get(*f).is_none())
    .collect();
    if !missing.is_empty() {
        return Err(format!(
            "xAI device-code response missing fields: {}",
            missing.join(", ")
        ));
    }
    Ok(payload)
}

/// Nous Portal base URL (operator env override wins, like Python's
/// `_start_nous_device_code`).
fn nous_portal_base_url() -> String {
    let raw = std::env::var("HERMES_PORTAL_BASE_URL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("NOUS_PORTAL_BASE_URL")
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .unwrap_or_else(|| NOUS_PORTAL_URL.to_owned());
    raw.trim().trim_end_matches('/').to_owned()
}

/// Nous step 1 (`auth_device_flow._request_device_code`).
async fn nous_request_device_code(
    client: &reqwest::Client,
    portal_base_url: &str,
) -> Result<Value, String> {
    let form: [(&str, &str); 2] = [("client_id", NOUS_CLIENT_ID), ("scope", NOUS_SCOPE)];
    let resp = client
        .post(format!("{portal_base_url}/api/oauth/device/code"))
        .form(&form)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    if status != 200 {
        let text = body_text_capped(resp, 16 * 1024).await;
        let mut msg = format!("Nous device code request failed (HTTP {status})");
        if !text.trim().is_empty() {
            msg.push_str(&format!(": {}", text.trim()));
        }
        return Err(msg);
    }
    let payload = resp_json_value(resp).await?;
    let missing: Vec<&str> = [
        "device_code",
        "user_code",
        "verification_uri",
        "verification_uri_complete",
        "expires_in",
        "interval",
    ]
    .into_iter()
    .filter(|f| payload.get(*f).is_none())
    .collect();
    if !missing.is_empty() {
        return Err(format!(
            "Device code response missing fields: {}",
            missing.join(", ")
        ));
    }
    Ok(payload)
}

// ---- device-flow workers (Python `_oauth_poller` bodies) ---------------------

fn finish_session_cancelled(sess: &SessionRef) {
    sess.lock().expect("oauth session lock").status = "cancelled".to_owned();
}

fn finish_session_error(sess: &SessionRef, message: String) {
    let mut s = sess.lock().expect("oauth session lock");
    if s.cancelled.load(Ordering::SeqCst) {
        s.status = "cancelled".to_owned();
    } else {
        s.status = "error".to_owned();
        s.error_message = Some(message);
    }
}

fn finish_session_expired(sess: &SessionRef, message: &str) {
    let mut s = sess.lock().expect("oauth session lock");
    if s.cancelled.load(Ordering::SeqCst) {
        s.status = "cancelled".to_owned();
    } else {
        s.status = "expired".to_owned();
        s.error_message = Some(message.to_owned());
    }
}

/// Wait for the profile writer lock on a blocking worker while cancellation
/// can still take the session mutex. Once we own both locks, recheck
/// cancellation and keep the session mutex through the save and verdict.
async fn save_unless_cancelled(
    sess: &SessionRef,
    home: &Path,
    save: impl FnOnce(&AuthWrite<'_>) -> std::io::Result<()> + Send + 'static,
) -> bool {
    let session = sess.clone();
    let home = home.to_path_buf();
    match tokio::task::spawn_blocking(move || {
        let auth = AuthWrite::acquire(&home);
        let mut s = session.lock().expect("oauth session lock");
        if s.cancelled.load(Ordering::SeqCst) {
            s.status = "cancelled".to_owned();
            return false;
        }
        if s.status != "pending" {
            return false;
        }
        let result = match auth {
            Ok(ref auth) => save(auth),
            Err(error) => Err(error),
        };
        match result {
            Ok(()) => {
                s.status = "approved".to_owned();
                true
            }
            Err(e) => {
                s.status = "error".to_owned();
                s.error_message = Some(e.to_string());
                false
            }
        }
    })
    .await
    {
        Ok(saved) => saved,
        Err(e) => {
            finish_session_error(
                sess,
                if e.is_cancelled() {
                    "OAuth credential save task was cancelled."
                } else {
                    "OAuth credential save task panicked."
                }
                .to_owned(),
            );
            false
        }
    }
}

/// Codex worker (`_codex_full_login_worker`): poll deviceauth/token
/// until authorized (403/404 = not yet), exchange, save.
async fn codex_worker(
    sess: SessionRef,
    device_auth_id: String,
    user_code: String,
    interval_s: u64,
) {
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => {
            finish_session_error(&sess, e);
            return;
        }
    };
    let cancelled = sess.lock().expect("oauth session lock").cancelled.clone();
    let deadline = Instant::now() + Duration::from_secs(CODEX_EXPIRES_IN_S);
    let token_url = format!("{CODEX_ISSUER}/api/accounts/deviceauth/token");
    let mut blips = 0u32;
    let code_resp: Value = loop {
        if cancelled.load(Ordering::SeqCst) {
            finish_session_cancelled(&sess);
            return;
        }
        if Instant::now() >= deadline {
            finish_session_expired(&sess, "Device code expired before approval");
            return;
        }
        if sleep_unless_cancelled(Duration::from_secs(interval_s), &cancelled)
            .await
            .is_err()
        {
            finish_session_cancelled(&sess);
            return;
        }
        let sent = client
            .post(&token_url)
            .json(&json!({
                "device_auth_id": device_auth_id,
                "user_code": user_code,
            }))
            .send()
            .await;
        match sent {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if status == 200 {
                    match resp_json_value(resp).await {
                        Ok(v) => break v,
                        Err(e) => {
                            finish_session_error(&sess, e);
                            return;
                        }
                    }
                } else if status == 403 || status == 404 {
                    blips = 0;
                    continue;
                } else {
                    finish_session_error(&sess, format!("deviceauth/token poll returned {status}"));
                    return;
                }
            }
            Err(e) => {
                blips += 1;
                if blips >= 6 {
                    finish_session_error(
                        &sess,
                        format!(
                            "deviceauth/token poll failed after {blips} consecutive transport errors: {e}"
                        ),
                    );
                    return;
                }
            }
        }
    };
    let authorization_code = json_str(&code_resp, "authorization_code").unwrap_or("");
    let code_verifier = json_str(&code_resp, "code_verifier").unwrap_or("");
    match codex_exchange_tokens(&client, authorization_code, code_verifier).await {
        Ok((access, refresh)) => {
            let home = sess.lock().expect("oauth session lock").home.clone();
            save_unless_cancelled(&sess, &home, move |auth| {
                save_codex_tokens(auth, &access, &refresh)
            })
            .await;
        }
        Err(e) => finish_session_error(&sess, e),
    }
}

/// MiniMax worker (`_minimax_poller`): poll `/oauth/token` until the
/// payload reports success, then persist the CLI-identical state.
async fn minimax_worker(
    sess: SessionRef,
    home: PathBuf,
    portal_base_url: String,
    user_code: String,
    code_verifier: String,
    expired_in_raw: i64,
    interval_ms: Option<i64>,
) {
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => {
            finish_session_error(&sess, e);
            return;
        }
    };
    let cancelled = sess.lock().expect("oauth session lock").cancelled.clone();
    let deadline_unix = minimax_expiry_unix(expired_in_raw, now_unix_f64());
    let interval =
        Duration::from_secs_f64(((interval_ms.unwrap_or(2000) as f64) / 1000.0).max(2.0));
    let form: [(&str, &str); 4] = [
        ("grant_type", MINIMAX_GRANT_TYPE),
        ("client_id", MINIMAX_CLIENT_ID),
        ("user_code", &user_code),
        ("code_verifier", &code_verifier),
    ];
    loop {
        if cancelled.load(Ordering::SeqCst) {
            finish_session_cancelled(&sess);
            return;
        }
        if now_unix_f64() >= deadline_unix {
            finish_session_error(
                &sess,
                "MiniMax OAuth timed out before authorization completed.".to_owned(),
            );
            return;
        }
        let sent = client
            .post(format!("{portal_base_url}/oauth/token"))
            .form(&form)
            .send()
            .await;
        let resp = match sent {
            Ok(r) => r,
            Err(e) => {
                finish_session_error(&sess, e.to_string());
                return;
            }
        };
        let status = resp.status().as_u16();
        let text = body_text_capped(resp, 16 * 1024).await;
        if status != 200 {
            let msg = minimax_error_msg_from_text(&text);
            finish_session_error(
                &sess,
                format!(
                    "MiniMax OAuth error: {}",
                    if msg.is_empty() { "unknown" } else { &msg }
                ),
            );
            return;
        }
        let payload: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({}));
        match payload.get("status").and_then(Value::as_str) {
            Some("error") => {
                finish_session_error(
                    &sess,
                    "MiniMax OAuth reported an error. Please try again later.".to_owned(),
                );
                return;
            }
            Some("success") => {
                let access = json_str(&payload, "access_token").unwrap_or("");
                let refresh = json_str(&payload, "refresh_token").unwrap_or("");
                let token_expired_in = payload.get("expired_in").and_then(json_i64);
                if access.is_empty() || refresh.is_empty() || token_expired_in.is_none() {
                    finish_session_error(
                        &sess,
                        "MiniMax OAuth success payload missing required token fields.".to_owned(),
                    );
                    return;
                }
                let now = now_unix_f64();
                let expires_at_unix = minimax_expiry_unix(token_expired_in.unwrap(), now);
                let state = json!({
                    "provider": "minimax-oauth",
                    "region": "global",
                    "portal_base_url": portal_base_url,
                    "inference_base_url": MINIMAX_GLOBAL_INFERENCE,
                    "client_id": MINIMAX_CLIENT_ID,
                    "scope": MINIMAX_SCOPE,
                    "token_type": json_str(&payload, "token_type").unwrap_or("Bearer"),
                    "access_token": access,
                    "refresh_token": refresh,
                    "resource_url": payload.get("resource_url").cloned().unwrap_or(Value::Null),
                    "obtained_at": iso_at(now),
                    "expires_at": iso_at(expires_at_unix),
                    "expires_in": (expires_at_unix - now).max(0.0) as i64,
                });
                save_unless_cancelled(&sess, &home, move |auth| {
                    save_provider_state_file(auth, "minimax-oauth", state, true)
                })
                .await;
                return;
            }
            _ => {
                if sleep_unless_cancelled(interval, &cancelled).await.is_err() {
                    finish_session_cancelled(&sess);
                    return;
                }
            }
        }
    }
}

/// xAI worker (`_xai_device_poller`): generic RFC 8628 poll against
/// the discovered token endpoint, then persist the token set.
#[allow(clippy::too_many_arguments)]
async fn xai_worker(
    sess: SessionRef,
    home: PathBuf,
    token_endpoint: String,
    discovery: Value,
    device_code: String,
    expires_in_s: u64,
    interval_s: u64,
) {
    let client = match oauth_http_client(20) {
        Ok(c) => c,
        Err(e) => {
            finish_session_error(&sess, e);
            return;
        }
    };
    let cancelled = sess.lock().expect("oauth session lock").cancelled.clone();
    let form: [(&str, &str); 3] = [
        ("grant_type", DEVICE_CODE_GRANT_TYPE),
        ("client_id", XAI_CLIENT_ID),
        ("device_code", &device_code),
    ];
    let polled = poll_device_token_generic(
        &client,
        &token_endpoint,
        &form,
        expires_in_s,
        interval_s,
        &cancelled,
        "xAI device-code token polling returned a non-JSON error response.",
        "xAI device-code token polling failed: ",
    )
    .await;
    match polled {
        Ok(payload) => {
            let access = json_str(&payload, "access_token")
                .unwrap_or("")
                .trim()
                .to_owned();
            let refresh = json_str(&payload, "refresh_token")
                .unwrap_or("")
                .trim()
                .to_owned();
            if access.is_empty() || refresh.is_empty() {
                finish_session_error(
                    &sess,
                    "xAI device-code token response was missing required tokens.".to_owned(),
                );
                return;
            }
            let token_type = json_str(&payload, "token_type")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Bearer")
                .to_owned();
            let tokens = json!({
                "access_token": access,
                "refresh_token": refresh,
                "id_token": json_str(&payload, "id_token").unwrap_or(""),
                "expires_in": payload.get("expires_in").cloned().unwrap_or(Value::Null),
                "token_type": token_type,
            });
            save_unless_cancelled(&sess, &home, move |auth| {
                save_xai_tokens(auth, tokens, discovery)
            })
            .await;
        }
        Err(PollError::Cancelled) => finish_session_cancelled(&sess),
        Err(PollError::Expired { .. }) => finish_session_error(
            &sess,
            "Timed out waiting for xAI device authorization.".to_owned(),
        ),
        Err(PollError::Failed { message, .. }) => finish_session_error(&sess, message),
    }
}

/// Enriched Nous timeout copy (`_nous_device_auth_timeout_message`).
fn nous_timeout_message(portal_base_url: &str) -> String {
    format!(
        "Timed out waiting for device authorization.\n  \
         Portal sign-in is required before the device code can be approved.\n  \
         If the browser showed a CAPTCHA / 'You did not pass CAPTCHA' error,\n  \
         finish signing in at the Portal in a normal browser tab, then retry:\n    \
         hermes portal\n  Portal login: {portal_base_url}/login"
    )
}

/// Record a Nous failure onto the session (Python's `Failed`
/// sign-in state: error status, reason, retryable fields).
fn finish_nous_failed(sess: &SessionRef, reason: &str, message: String) {
    let mut s = sess.lock().expect("oauth session lock");
    if s.cancelled.load(Ordering::SeqCst) {
        s.status = "cancelled".to_owned();
        return;
    }
    s.status = "error".to_owned();
    s.reason = Some(reason.to_owned());
    s.error_message = Some(message);
    s.retryable = Some(Value::Bool(false));
    s.retry_after = Some(json!(0));
}

/// Nous worker (`anon_sign_in.run_sign_in` dashboard leg): generic
/// poll, then persist the account state built from the token
/// response. Python additionally refresh-enriches the state,
/// drains any free-tier guest handoff, and settles the config's
/// default model; those legs are documented divergences here.
#[allow(clippy::too_many_arguments)]
async fn nous_worker(
    sess: SessionRef,
    home: PathBuf,
    portal_base_url: String,
    device_code: String,
    expires_in_s: u64,
    interval_s: u64,
) {
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => {
            finish_session_error(&sess, e);
            return;
        }
    };
    let cancelled = sess.lock().expect("oauth session lock").cancelled.clone();
    let form: [(&str, &str); 3] = [
        ("grant_type", DEVICE_CODE_GRANT_TYPE),
        ("client_id", NOUS_CLIENT_ID),
        ("device_code", &device_code),
    ];
    // Python caps the Nous poll interval at 1s (`_poll_for_token`).
    let polled = poll_device_token_generic(
        &client,
        &format!("{portal_base_url}/api/oauth/token"),
        &form,
        expires_in_s,
        interval_s.min(1),
        &cancelled,
        "Token endpoint returned a non-JSON error response",
        "",
    )
    .await;
    let payload = match polled {
        Ok(p) => p,
        Err(PollError::Cancelled) => {
            finish_session_cancelled(&sess);
            return;
        }
        Err(PollError::Expired { unavailable }) => {
            let mut s = sess.lock().expect("oauth session lock");
            if s.cancelled.load(Ordering::SeqCst) {
                s.status = "cancelled".to_owned();
            } else if unavailable > 0 {
                s.status = "error".to_owned();
                s.reason = Some("failed".to_owned());
                s.error_message = Some(format!("token endpoint answered HTTP {unavailable}"));
                s.retryable = Some(Value::Bool(false));
                s.retry_after = Some(json!(0));
            } else {
                s.status = "error".to_owned();
                s.reason = Some("timeout".to_owned());
                s.error_message = Some(nous_timeout_message(&portal_base_url));
            }
            return;
        }
        Err(PollError::Failed { reason, message }) => {
            finish_nous_failed(&sess, &reason, message);
            return;
        }
    };
    let access = json_str(&payload, "access_token").unwrap_or("");
    if access.is_empty() {
        finish_nous_failed(
            &sess,
            "failed",
            "Token response did not include access_token".to_owned(),
        );
        return;
    }
    let now = now_unix_f64();
    let ttl = payload.get("expires_in").and_then(json_i64).unwrap_or(0);
    // Simplified allowlist (Python validates against known Nous
    // hosts): accept an https inference URL from the token response,
    // else the registry default.
    // P3's strict literal match: initial login and refresh
    // use the same two trusted inference origins; anything
    // else heals to the paid base. Operator portal config stays
    // independent of vendor response fields.
    let inference_url =
        hermes_llm::oauth_refresh::nous_inference_base(json_str(&payload, "inference_base_url"))
            .to_owned();
    let refresh_expires_at = payload
        .get("refresh_token_expires_in")
        .and_then(json_i64)
        .filter(|ttl| *ttl > 0)
        .map(|ttl| Value::String(iso_at(now + ttl as f64)))
        .unwrap_or(Value::Null);
    let state = json!({
        "portal_base_url": portal_base_url,
        "inference_base_url": inference_url,
        "client_id": NOUS_CLIENT_ID,
        "scope": json_str(&payload, "scope").unwrap_or(NOUS_SCOPE),
        "token_type": json_str(&payload, "token_type").unwrap_or("Bearer"),
        "access_token": access,
        "refresh_token": payload.get("refresh_token").cloned().unwrap_or(Value::Null),
        "obtained_at": iso_at(now),
        "expires_at": iso_at(now + ttl as f64),
        "expires_in": ttl,
        "grant_obtained_at": iso_at(now),
        "refresh_expires_at": refresh_expires_at,
        "tls": { "insecure": false, "ca_bundle": null },
        "agent_key": null,
        "agent_key_id": null,
        "agent_key_expires_at": null,
        "agent_key_expires_in": null,
        "agent_key_reused": null,
        "agent_key_obtained_at": null,
        "auth_method": "oauth_device_code",
    });
    if save_unless_cancelled(&sess, &home, move |auth| {
        save_provider_state_file(auth, "nous", state, true)
    })
    .await
    {
        let mut s = sess.lock().expect("oauth session lock");
        s.handoff = Some(json!([]));
    }
}

// ---- login handlers (`web_routers/oauth.py:754-1005`) ------------------------

fn profile_home_or_response(
    state: &DashboardState,
    raw_profile: Option<&str>,
) -> Result<PathBuf, Response> {
    profile_home(state, raw_profile)
}

/// `POST /api/providers/oauth/{provider_id}/start` — begin a
/// device-code login; the worker polls and saves credentials.
pub async fn start_oauth_login(
    State(state): State<DashboardState>,
    AxumPath(provider_id): AxumPath<String>,
    uri: Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home_or_response(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    gc_oauth_sessions();
    let profile_name = normalized_profile_name(query.profile.as_deref());
    let catalog = full_catalog();
    let Some(card) = catalog.iter().find(|c| c.id == provider_id) else {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "unknown_provider",
            format!("Unknown provider {provider_id}"),
        );
    };
    if card.flow == "external" {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "external_flow",
            format!(
                "{provider_id} uses an external CLI; run `{}` manually",
                card.cli_command
            ),
        );
    }
    if card.flow == "pkce" {
        if provider_id == "anthropic" {
            return start_anthropic(profile_name, home).await;
        }
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "pkce_unsupported",
            format!("Provider {provider_id} does not support PKCE flow"),
        );
    }
    if card.flow != "device_code" {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "unsupported_flow",
            "Unsupported flow".to_owned(),
        );
    }
    match provider_id.as_str() {
        "openai-codex" => start_codex(profile_name, home).await,
        "minimax-oauth" => start_minimax(profile_name, home).await,
        "xai-oauth" => start_xai(profile_name, home).await,
        "nous" => start_nous(profile_name, home).await,
        other => oauth_error(
            StatusCode::BAD_REQUEST,
            "device_code_unsupported",
            format!("Provider {other} does not support device-code flow"),
        ),
    }
}

async fn start_codex(profile_name: Option<String>, home: PathBuf) -> Response {
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let device = match codex_request_user_code(&client).await {
        Ok(d) => d,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let user_code = json_str(&device, "user_code").unwrap_or("").to_owned();
    let device_auth_id = json_str(&device, "device_auth_id").unwrap_or("").to_owned();
    let interval = device
        .get("interval")
        .and_then(json_i64)
        .unwrap_or(5)
        .max(3) as u64;
    let expires_at = now_unix_f64() + CODEX_EXPIRES_IN_S as f64;
    let (session_id, sess) = register_session("openai-codex", profile_name, home, Some(expires_at));
    tokio::spawn(codex_worker(
        sess,
        device_auth_id,
        user_code.clone(),
        interval,
    ));
    Json(json!({
        "session_id": session_id,
        "flow": "device_code",
        "user_code": user_code,
        "verification_url": format!("{CODEX_ISSUER}/codex/device"),
        "expires_in": CODEX_EXPIRES_IN_S,
        "poll_interval": interval,
    }))
    .into_response()
}

async fn start_minimax(profile_name: Option<String>, home: PathBuf) -> Response {
    let portal_base_url = std::env::var("MINIMAX_PORTAL_BASE_URL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| MINIMAX_GLOBAL_BASE.to_owned())
        .trim()
        .trim_end_matches('/')
        .to_owned();
    let (verifier, challenge, state_nonce) = minimax_pkce_pair();
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let device = match minimax_request_user_code(
        &client,
        &portal_base_url,
        &challenge,
        &state_nonce,
    )
    .await
    {
        Ok(d) => d,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let user_code = json_str(&device, "user_code").unwrap_or("").to_owned();
    let verification_url = json_str(&device, "verification_uri")
        .unwrap_or("")
        .to_owned();
    let expired_in_raw = device.get("expired_in").and_then(json_i64).unwrap_or(0);
    let interval_ms = device.get("interval").and_then(json_i64);
    let now = now_unix_f64();
    // Router heuristic (`oauth.py:508`): >1e12 reads as unix-ms.
    let (expires_at, expires_in_s) = if expired_in_raw > 1_000_000_000_000 {
        let ts = expired_in_raw as f64 / 1000.0;
        (ts, (ts - now).max(0.0) as u64)
    } else {
        (now + expired_in_raw as f64, expired_in_raw.max(0) as u64)
    };
    let poll_interval = (interval_ms.filter(|v| *v > 0).unwrap_or(2000) / 1000).max(2);
    let (session_id, sess) = register_session(
        "minimax-oauth",
        profile_name,
        home.clone(),
        Some(expires_at),
    );
    tokio::spawn(minimax_worker(
        sess,
        home,
        portal_base_url,
        user_code.clone(),
        verifier,
        expired_in_raw,
        interval_ms,
    ));
    Json(json!({
        "session_id": session_id,
        "flow": "device_code",
        "user_code": user_code,
        "verification_url": verification_url,
        "expires_in": expires_in_s,
        "poll_interval": poll_interval,
    }))
    .into_response()
}

async fn start_xai(profile_name: Option<String>, home: PathBuf) -> Response {
    let client = match oauth_http_client(20) {
        Ok(c) => c,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let discovery = match xai_discovery(&client).await {
        Ok(d) => d,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let device = match xai_request_device_code(&client).await {
        Ok(d) => d,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let token_endpoint = json_str(&discovery, "token_endpoint")
        .unwrap_or("")
        .to_owned();
    let device_code = json_str(&device, "device_code").unwrap_or("").to_owned();
    let user_code = json_str(&device, "user_code").unwrap_or("").to_owned();
    let verification_url = json_str(&device, "verification_uri_complete")
        .filter(|s| !s.is_empty())
        .or_else(|| json_str(&device, "verification_uri"))
        .unwrap_or("")
        .to_owned();
    let expires_in_s = device
        .get("expires_in")
        .and_then(json_i64)
        .unwrap_or(0)
        .max(0) as u64;
    let interval_s = device
        .get("interval")
        .and_then(json_i64)
        .unwrap_or(5)
        .max(1) as u64;
    let expires_at = now_unix_f64() + expires_in_s as f64;
    let (session_id, sess) =
        register_session("xai-oauth", profile_name, home.clone(), Some(expires_at));
    tokio::spawn(xai_worker(
        sess,
        home,
        token_endpoint,
        discovery,
        device_code,
        expires_in_s,
        interval_s,
    ));
    Json(json!({
        "session_id": session_id,
        "flow": "device_code",
        "user_code": user_code,
        "verification_url": verification_url,
        "expires_in": expires_in_s,
        "poll_interval": interval_s,
    }))
    .into_response()
}

async fn start_nous(profile_name: Option<String>, home: PathBuf) -> Response {
    let portal_base_url = nous_portal_base_url();
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let device = match nous_request_device_code(&client, &portal_base_url).await {
        Ok(d) => d,
        Err(e) => return oauth_error(StatusCode::BAD_REQUEST, "api_error", e),
    };
    let device_code = json_str(&device, "device_code").unwrap_or("").to_owned();
    let user_code = json_str(&device, "user_code").unwrap_or("").to_owned();
    let verification_url = json_str(&device, "verification_uri_complete")
        .filter(|s| !s.is_empty())
        .or_else(|| json_str(&device, "verification_uri"))
        .unwrap_or("")
        .to_owned();
    let expires_in_s = device
        .get("expires_in")
        .and_then(json_i64)
        .unwrap_or(0)
        .max(0) as u64;
    let interval_s = device
        .get("interval")
        .and_then(json_i64)
        .unwrap_or(5)
        .max(1) as u64;
    let expires_at = now_unix_f64() + expires_in_s as f64;
    let (session_id, sess) = register_session("nous", profile_name, home.clone(), Some(expires_at));
    tokio::spawn(nous_worker(
        sess,
        home,
        portal_base_url,
        device_code,
        expires_in_s,
        interval_s,
    ));
    Json(json!({
        "session_id": session_id,
        "flow": "device_code",
        "user_code": user_code,
        "verification_url": verification_url,
        "expires_in": expires_in_s,
        "poll_interval": interval_s,
    }))
    .into_response()
}

/// Anthropic manual-paste PKCE start (`oauth_pkce.start` shape):
/// build the authorize URL from the bundled Hermes-native config
/// and register the pending session. No network and no listener —
/// completion arrives via submit. Without a bundled PKCE config
/// this is Python's named external refusal.
async fn start_anthropic(profile_name: Option<String>, home: PathBuf) -> Response {
    let Some(config) = anthropic_pkce_engine_config() else {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "external_flow",
            "anthropic uses an external CLI; run `hermes auth add anthropic` manually".to_owned(),
        );
    };
    let authorization = match begin_pkce_manual(&config) {
        Ok(authorization) => authorization,
        Err(e) => {
            return oauth_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                e.to_string(),
            );
        }
    };
    let expires_in = config.timeout.as_secs();
    let expires_at = now_unix_f64() + expires_in as f64;
    let auth_url = authorization.authorization_url.clone();
    let (session_id, _sess) = register_pkce_session(
        "anthropic",
        profile_name,
        home,
        Some(expires_at),
        authorization,
        config,
    );
    Json(json!({
        "session_id": session_id,
        "flow": "pkce",
        "auth_url": auth_url,
        "expires_in": expires_in,
        "poll_interval": 2,
    }))
    .into_response()
}

/// `POST /api/providers/oauth/{provider_id}/submit` — PKCE code
/// submission (`oauth.py:886`): Anthropic's manual paste finishes
/// the session (exchange + save, once); every other provider gets
/// Python's `submit not supported` rejection (after profile
/// validation, as in Python).
pub async fn submit_oauth_code(
    State(state): State<DashboardState>,
    AxumPath(provider_id): AxumPath<String>,
    uri: Uri,
    Json(body): Json<Value>,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    if let Err(e) = profile_home_or_response(&state, query.profile.as_deref()) {
        return e;
    }
    if provider_id != "anthropic" {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "submit_not_supported",
            format!("submit not supported for {provider_id}"),
        );
    }
    let Some(session_id) = body.get("session_id").and_then(Value::as_str) else {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "invalid_body",
            "session_id is required".to_owned(),
        );
    };
    let Some(raw_code) = body.get("code").and_then(Value::as_str) else {
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "invalid_body",
            "code is required".to_owned(),
        );
    };
    let requested = normalized_profile_name(query.profile.as_deref());
    let Some(sess) = find_session(session_id) else {
        return oauth_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Session not found or expired".to_owned(),
        );
    };
    let token_urls = {
        let s = sess.lock().expect("oauth session lock");
        if s.provider != provider_id {
            return oauth_error(
                StatusCode::BAD_REQUEST,
                "provider_mismatch",
                "Provider mismatch for session".to_owned(),
            );
        }
        if s.profile_name != requested {
            return oauth_error(
                StatusCode::BAD_REQUEST,
                "profile_mismatch",
                "OAuth session profile mismatch".to_owned(),
            );
        }
        if s.flow != "pkce" || s.pkce_auth.is_none() || s.pkce_config.is_none() {
            return oauth_error(
                StatusCode::BAD_REQUEST,
                "submit_not_supported",
                format!("submit not supported for {provider_id}"),
            );
        }
        s.pkce_config.as_ref().expect("checked above").token_urls()
    };
    let client = match oauth_http_client(15) {
        Ok(c) => c,
        Err(e) => return oauth_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    match submit_anthropic_pkce(&sess, raw_code, &token_urls, &client).await {
        PkceSubmitVerdict::Approved | PkceSubmitVerdict::AlreadyApproved => Json(json!({
            "ok": true,
            "status": "approved",
            "session_id": session_id,
        }))
        .into_response(),
        PkceSubmitVerdict::Failed(message) => {
            oauth_error(StatusCode::BAD_REQUEST, "submit_failed", message)
        }
    }
}

/// `?wait=` long-poll seconds, capped at 25 like Python.
fn parse_wait_seconds(query: Option<&str>) -> f64 {
    let Some(q) = query else { return 0.0 };
    for part in q.split('&') {
        if let Some(v) = part.strip_prefix("wait=") {
            return v.parse::<f64>().map(|w| w.clamp(0.0, 25.0)).unwrap_or(0.0);
        }
    }
    0.0
}

/// `GET /api/providers/oauth/{provider_id}/poll/{session_id}` —
/// session status; `?wait=` long-polls until the session settles.
pub async fn poll_oauth_session(
    State(_state): State<DashboardState>,
    AxumPath((provider_id, session_id)): AxumPath<(String, String)>,
    uri: Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let requested = normalized_profile_name(query.profile.as_deref());
    let Some(sess) = find_session(&session_id) else {
        return oauth_error(
            StatusCode::NOT_FOUND,
            "not_found",
            "Session not found or expired".to_owned(),
        );
    };
    {
        let s = sess.lock().expect("oauth session lock");
        if s.provider != provider_id {
            return oauth_error(
                StatusCode::BAD_REQUEST,
                "provider_mismatch",
                "Provider mismatch for session".to_owned(),
            );
        }
        if s.profile_name != requested {
            return oauth_error(
                StatusCode::BAD_REQUEST,
                "profile_mismatch",
                "OAuth session profile mismatch".to_owned(),
            );
        }
    }
    let deadline = Instant::now() + Duration::from_secs_f64(parse_wait_seconds(uri.query()));
    loop {
        let status = sess.lock().expect("oauth session lock").status.clone();
        if status != "pending" || Instant::now() >= deadline {
            break;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let s = sess.lock().expect("oauth session lock");
    Json(json!({
        "session_id": session_id,
        "status": s.status,
        "error_message": s.error_message,
        "expires_at": s.expires_at,
        "reason": s.reason,
        "account_email": s.account_email,
        "model": s.model,
        "handoff": s.handoff,
        "handoff_status": s.handoff_status,
        "retryable": s.retryable,
        "retry_after": s.retry_after,
    }))
    .into_response()
}

/// `DELETE /api/providers/oauth/sessions/{session_id}` — cancel a
/// pending login; the worker observes the flag and stops.
pub async fn cancel_oauth_session(
    State(_state): State<DashboardState>,
    AxumPath(session_id): AxumPath<String>,
    uri: Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let requested = normalized_profile_name(query.profile.as_deref());
    let Some(sess) = find_session(&session_id) else {
        return Json(json!({ "ok": false, "message": "session not found" })).into_response();
    };
    {
        let s = sess.lock().expect("oauth session lock");
        if s.profile_name != requested {
            return oauth_error(
                StatusCode::BAD_REQUEST,
                "profile_mismatch",
                "OAuth session profile mismatch".to_owned(),
            );
        }
        s.cancelled.store(true, Ordering::SeqCst);
    }
    oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .remove(&session_id);
    Json(json!({ "ok": true, "session_id": session_id })).into_response()
}

/// `DELETE /api/providers/oauth/{provider_id}` — disconnect:
/// refuse non-disconnectable cards (Python's hint guard), clear
/// Anthropic's own files, else clear the auth-store entry.
pub async fn disconnect_oauth_provider(
    State(state): State<DashboardState>,
    AxumPath(provider_id): AxumPath<String>,
    uri: Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home_or_response(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let mut catalog = full_catalog();
    let Some(index) = catalog.iter().position(|card| card.id == provider_id) else {
        let mut ids: Vec<&str> = catalog.iter().map(|c| c.id.as_str()).collect();
        ids.sort_unstable();
        return oauth_error(
            StatusCode::BAD_REQUEST,
            "unknown_provider",
            format!(
                "Unknown provider: {provider_id}. Available: {}",
                ids.join(", ")
            ),
        );
    };
    let card = catalog.swap_remove(index);
    let name = card.name.clone();
    match tokio::task::spawn_blocking(move || disconnect_known_provider(&home, &card)).await {
        Ok(Ok(ProviderDisconnect::Cleared)) => {
            Json(json!({ "ok": true, "provider": provider_id })).into_response()
        }
        Ok(Ok(ProviderDisconnect::NotDisconnectable(detail))) => {
            oauth_error(StatusCode::BAD_REQUEST, "not_disconnectable", detail)
        }
        Ok(Ok(ProviderDisconnect::NotConnected)) => oauth_error(
            StatusCode::CONFLICT,
            "not_connected",
            format!("No stored credentials were removed for {name}."),
        ),
        Ok(Ok(ProviderDisconnect::UnknownProvider(_))) => unreachable!("catalog card is known"),
        Ok(Err(_)) | Err(_) => oauth_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            format!("Failed to remove stored credentials for {name}."),
        ),
    }
}

/// Outcome of [`disconnect_provider`] (mirrors the HTTP handler's
/// 200/400/409 mapping without the wire).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderDisconnect {
    /// Stored credentials were removed or a pending sign-in was cancelled.
    Cleared,
    /// Known provider, but nothing was stored to remove.
    NotConnected,
    /// Provider is managed externally; carries the same message the
    /// HTTP handler returns (`<name> cannot be disconnected
    /// automatically. <hint>`).
    NotDisconnectable(String),
    /// Unknown id; carries the sorted catalog ids.
    UnknownProvider(Vec<String>),
}

/// Clear one provider's stored credentials from `home`'s own
/// `auth.json` (in-process twin of `DELETE
/// /api/providers/oauth/{id}`): same catalog lookup, same
/// disconnect-hint gate, same clear helpers. Token values are never
/// read out, only removed.
pub fn disconnect_provider(home: &Path, provider_id: &str) -> Result<ProviderDisconnect, String> {
    let catalog = full_catalog();
    let Some(card) = catalog.iter().find(|c| c.id == provider_id) else {
        let mut ids: Vec<String> = catalog.iter().map(|c| c.id.clone()).collect();
        ids.sort_unstable();
        return Ok(ProviderDisconnect::UnknownProvider(ids));
    };
    disconnect_known_provider(home, card).map_err(|e| e.to_string())
}

fn disconnect_known_provider(
    home: &Path,
    card: &CatalogCard,
) -> std::io::Result<ProviderDisconnect> {
    let refused = |hint| {
        ProviderDisconnect::NotDisconnectable(format!(
            "{} cannot be disconnected automatically. {hint}",
            card.name
        ))
    };
    // Cards managed entirely outside Hermes require no profile read or write.
    if let Some(hint) = disconnect_hint(card, &Value::Null) {
        return Ok(refused(hint));
    }

    let auth = AuthWrite::acquire(home)?;
    let store = if card.id == "openai-codex" {
        read_for_codex_refresh(home)?
    } else {
        load_auth_store(home)?
    };
    let env = merged_env(home);
    let home_dir = user_home();
    let inputs = StatusInputs {
        home,
        auth_json: store.as_ref(),
        env: &env,
        user_home: home_dir.as_deref(),
        now_ms: now_unix_ms(),
    };
    let status = provider_status(&inputs, card);
    if let Some(hint) = disconnect_hint(card, &status) {
        return Ok(refused(hint));
    }
    // Save takes the profile writer lock before the session mutex. Keep
    // the same order so a save either finishes before the clear or sees
    // cancellation before it can install credentials.
    let mut cancelled = false;
    for session in oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .values()
    {
        let mut session = session.lock().expect("oauth session lock");
        if session.provider == card.id && session.home == home && session.status == "pending" {
            session.cancelled.store(true, Ordering::SeqCst);
            session.status = "cancelled".to_owned();
            cancelled = true;
        }
    }
    let anthropic = card.id == "anthropic";
    let mut cleared = false;
    if let Some(mut store) = store {
        cleared = if anthropic {
            clear_anthropic_in_store(&mut store)
        } else {
            clear_provider_in_store(&mut store, &card.id)
        };
        if cleared {
            auth.save(&store)?;
        }
    }
    if anthropic {
        match std::fs::remove_file(home.join(".anthropic_oauth.json")) {
            Ok(()) => cleared = true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    Ok(if cleared || cancelled {
        ProviderDisconnect::Cleared
    } else {
        ProviderDisconnect::NotConnected
    })
}

// ---- in-process API for the CLI/TUI (`/providers`, `/connect`) -----------

/// One provider row for CLI/TUI listings. Carries no credential
/// material: `detail` is a source label or a token-preview tail.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderInfo {
    pub id: String,
    pub name: String,
    /// `device_code` | `external`.
    pub flow: String,
    pub cli_command: String,
    pub logged_in: bool,
    pub detail: String,
}

/// List catalog providers with own-profile login presence, using
/// the same status resolution as `GET /api/providers/oauth`.
pub fn list_providers(home: &Path) -> Vec<ProviderInfo> {
    let auth_json = read_json_file(&home.join("auth.json"));
    let env = merged_env(home);
    let home_dir = user_home();
    let inputs = StatusInputs {
        home,
        auth_json: auth_json.as_ref(),
        env: &env,
        user_home: home_dir.as_deref(),
        now_ms: now_unix_ms(),
    };
    build_providers(&inputs)
        .iter()
        .map(|row| {
            let status = &row["status"];
            let detail = status
                .get("token_preview")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .or_else(|| {
                    status
                        .get("source_label")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            ProviderInfo {
                id: row["id"].as_str().unwrap_or_default().to_owned(),
                name: row["name"].as_str().unwrap_or_default().to_owned(),
                flow: row["flow"].as_str().unwrap_or_default().to_owned(),
                cli_command: row["cli_command"].as_str().unwrap_or_default().to_owned(),
                logged_in: status["logged_in"].as_bool().unwrap_or(false),
                detail,
            }
        })
        .collect()
}

/// A started device-code login (same fields as the HTTP start
/// response, minus the wire).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLoginStart {
    pub session_id: String,
    pub user_code: String,
    pub verification_url: String,
    pub expires_in: u64,
    pub poll_interval: u64,
}

/// A refused/failed login start (`code` mirrors the HTTP error
/// body's `error`, `message` its `detail`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLoginError {
    pub code: String,
    pub message: String,
}

/// Poll snapshot for one login session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLoginStatus {
    /// `pending` | `approved` | `error` | `expired` | `cancelled`.
    pub status: String,
    pub message: Option<String>,
}

async fn response_json(resp: Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

/// Start a device-code login in-process (dispatches to the same
/// per-provider starters and polling workers as the HTTP route).
/// `profile_name` follows the HTTP normalization (`None` = the
/// caller's own/default profile).
pub async fn start_device_login(
    provider_id: &str,
    profile_name: Option<String>,
    home: PathBuf,
) -> Result<DeviceLoginStart, DeviceLoginError> {
    gc_oauth_sessions();
    let catalog = full_catalog();
    let Some(card) = catalog.iter().find(|c| c.id == provider_id) else {
        return Err(DeviceLoginError {
            code: "unknown_provider".to_owned(),
            message: format!("Unknown provider {provider_id}"),
        });
    };
    if card.flow == "external" {
        return Err(DeviceLoginError {
            code: "external_flow".to_owned(),
            message: format!(
                "{provider_id} uses an external CLI; run `{}` manually",
                card.cli_command
            ),
        });
    }
    if card.flow != "device_code" {
        return Err(DeviceLoginError {
            code: "unsupported_flow".to_owned(),
            message: "Unsupported flow".to_owned(),
        });
    }
    let resp = match provider_id {
        "openai-codex" => start_codex(profile_name, home).await,
        "minimax-oauth" => start_minimax(profile_name, home).await,
        "xai-oauth" => start_xai(profile_name, home).await,
        "nous" => start_nous(profile_name, home).await,
        other => {
            return Err(DeviceLoginError {
                code: "device_code_unsupported".to_owned(),
                message: format!("Provider {other} does not support device-code flow"),
            });
        }
    };
    let body = response_json(resp).await;
    if let Some(code) = body.get("error").and_then(Value::as_str) {
        return Err(DeviceLoginError {
            code: code.to_owned(),
            message: body["detail"].as_str().unwrap_or(code).to_owned(),
        });
    }
    Ok(DeviceLoginStart {
        session_id: body["session_id"].as_str().unwrap_or_default().to_owned(),
        user_code: body["user_code"].as_str().unwrap_or_default().to_owned(),
        verification_url: body["verification_url"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        expires_in: body["expires_in"].as_u64().unwrap_or(900),
        poll_interval: body["poll_interval"].as_u64().unwrap_or(5),
    })
}

/// Snapshot one login session; `None` when unknown or collected.
pub fn poll_device_login(session_id: &str) -> Option<DeviceLoginStatus> {
    let sess = find_session(session_id)?;
    let s = sess.lock().expect("oauth session lock");
    Some(DeviceLoginStatus {
        status: s.status.clone(),
        message: s.error_message.clone(),
    })
}

/// Cancel one login session (worker observes and stops). Returns
/// false when the session was unknown.
pub fn cancel_device_login(session_id: &str) -> bool {
    let Some(sess) = find_session(session_id) else {
        return false;
    };
    sess.lock()
        .expect("oauth session lock")
        .cancelled
        .store(true, Ordering::SeqCst);
    oauth_sessions()
        .lock()
        .expect("oauth sessions lock")
        .remove(session_id);
    true
}

// ---- device logins started from a chat (`/login`) --------------------------

/// Dashboard page with the sign-in codes of logins started from a chat.
pub const DEVICE_LOGINS_PATH: &str = "/api/providers/oauth/device-logins";

/// Providers whose device flow can be started from a chat, with the sites
/// (and their subdomains) that may appear there as a verification page.
/// These are the providers [`start_device_login`] dispatches to.
const CHAT_LOGIN_SITES: [(&str, &[&str]); 4] = [
    ("openai-codex", &["auth.openai.com"]),
    ("minimax-oauth", &["minimax.io", "minimaxi.com"]),
    ("xai-oauth", &["x.ai"]),
    ("nous", &["nousresearch.com"]),
];

/// The device-login functions of this module, as [`ChatLogins`] uses them.
#[async_trait]
pub trait DeviceBackend: Send + Sync {
    /// [`list_providers`].
    fn providers(&self, home: &Path) -> Vec<ProviderInfo>;
    /// [`start_device_login`].
    async fn start(
        &self,
        provider: &str,
        profile_name: Option<String>,
        home: PathBuf,
    ) -> Result<DeviceLoginStart, DeviceLoginError>;
    /// [`poll_device_login`].
    fn poll(&self, session_id: &str) -> Option<DeviceLoginStatus>;
    /// [`cancel_device_login`].
    fn cancel(&self, session_id: &str) -> bool;
}

struct LiveDevices;

#[async_trait]
impl DeviceBackend for LiveDevices {
    fn providers(&self, home: &Path) -> Vec<ProviderInfo> {
        list_providers(home)
    }

    async fn start(
        &self,
        provider: &str,
        profile_name: Option<String>,
        home: PathBuf,
    ) -> Result<DeviceLoginStart, DeviceLoginError> {
        start_device_login(provider, profile_name, home).await
    }

    fn poll(&self, session_id: &str) -> Option<DeviceLoginStatus> {
        poll_device_login(session_id)
    }

    fn cancel(&self, session_id: &str) -> bool {
        cancel_device_login(session_id)
    }
}

/// Whose login an attempt is: one person, in one session of one chat, for
/// one profile. Only an equal owner can see or cancel it from a chat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatLoginOwner {
    /// Home of the profile that is signed in.
    pub home: PathBuf,
    /// Platform account the request arrived on.
    pub account: String,
    /// Canonical route key K.
    pub key: String,
    /// The route's session id.
    pub sid: String,
    /// The session's generation.
    pub generation: u64,
    /// Platform user id of the sender.
    pub actor: String,
}

impl ChatLoginOwner {
    /// The same person on the same account, in whatever chat or session.
    fn same_person(&self, other: &Self) -> bool {
        self.account == other.account && self.actor == other.actor
    }
}

/// Where a provider can be signed in to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatLoginRoute {
    /// From a chat, with `/login`.
    Chat,
    /// On the dashboard only.
    Dashboard,
    /// In a terminal, with this command.
    Terminal(String),
}

/// One provider as a chat may see it. The source label and the token
/// preview of [`ProviderInfo`] are left out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatProvider {
    /// Catalog id.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Whether the profile has a login for it.
    pub ready: bool,
    /// How to sign in.
    pub route: ChatLoginRoute,
}

/// How far a login started from a chat has come.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatLoginState {
    /// The provider has not answered yet.
    Starting,
    /// Waiting for the person to confirm on the provider's page.
    Pending,
    /// Signed in.
    Approved,
    /// Refused, or the credential could not be saved.
    Failed,
    /// Ran out of time, or was dropped.
    Ended,
}

/// A login started from a chat, as that chat may see it. It has no field
/// for the device code, and `page` never contains it: the code is on the
/// dashboard at [`DEVICE_LOGINS_PATH`] and nowhere else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatLogin {
    /// Display name of the provider.
    pub provider: String,
    /// Progress.
    pub state: ChatLoginState,
    /// The provider's verification page, when it is on a site known to be
    /// the provider's. Without one the page is on the dashboard too.
    pub page: Option<String>,
}

/// Why no login was started. Holds nothing a provider sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatLoginRefusal {
    /// This provider is signed in to elsewhere.
    Elsewhere(ChatProvider),
    /// This person is still signing in to another provider here.
    Busy(String),
    /// Somebody else is signing this profile in.
    BusyElsewhere,
    /// Cancelled before the provider answered.
    Cancelled,
    /// The provider did not start the login.
    Failed(String),
}

struct ChatAttempt {
    id: u64,
    owner: ChatLoginOwner,
    provider_id: String,
    provider: String,
    profile_name: Option<String>,
    /// `None` until the provider has answered.
    device: Option<DeviceLoginStart>,
}

/// Forgets an attempt that never got its answer, also when the request
/// that was waiting for it is dropped.
struct Reservation<'a> {
    logins: &'a ChatLogins,
    id: u64,
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.logins
            .attempts()
            .retain(|attempt| attempt.id != self.id || attempt.device.is_some());
    }
}

/// The device logins started from chats: at most one per profile.
pub struct ChatLogins {
    backend: Arc<dyn DeviceBackend>,
    attempts: Mutex<Vec<ChatAttempt>>,
    next_id: AtomicU64,
}

/// The logins of this daemon.
pub fn chat_logins() -> &'static ChatLogins {
    static LOGINS: OnceLock<ChatLogins> = OnceLock::new();
    LOGINS.get_or_init(|| ChatLogins::new(Arc::new(LiveDevices)))
}

impl ChatLogins {
    /// No logins yet, with `backend` to start them.
    pub fn new(backend: Arc<dyn DeviceBackend>) -> Self {
        Self {
            backend,
            attempts: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(0),
        }
    }

    /// Nothing is left half-changed under this lock, so a poisoned one is
    /// still good.
    fn attempts(&self) -> std::sync::MutexGuard<'_, Vec<ChatAttempt>> {
        self.attempts.lock().unwrap_or_else(|err| err.into_inner())
    }

    /// The providers of `home` and whether each is signed in.
    pub async fn providers(&self, home: &Path) -> Result<Vec<ChatProvider>, String> {
        let (backend, home) = (Arc::clone(&self.backend), home.to_path_buf());
        let infos = tokio::task::spawn_blocking(move || backend.providers(&home))
            .await
            .map_err(|err| format!("provider worker failed: {err}"))?;
        let provider = |info: ProviderInfo| ChatProvider {
            route: match info.flow.as_str() {
                "device_code" if chat_login_sites(&info.id).is_some() => ChatLoginRoute::Chat,
                "external" => ChatLoginRoute::Terminal(info.cli_command),
                _ => ChatLoginRoute::Dashboard,
            },
            id: info.id,
            name: info.name,
            ready: info.logged_in,
        };
        Ok(infos.into_iter().map(provider).collect())
    }

    /// Start the device login of `provider` for `owner`, or return the one
    /// they are already waiting on. Their own login from an earlier session
    /// is dropped; somebody else's is left alone and refuses this one.
    pub async fn start(
        &self,
        provider: &ChatProvider,
        profile_name: &str,
        owner: ChatLoginOwner,
    ) -> Result<ChatLogin, ChatLoginRefusal> {
        if provider.route != ChatLoginRoute::Chat {
            return Err(ChatLoginRefusal::Elsewhere(provider.clone()));
        }
        let profile_name = normalized_profile_name(Some(profile_name));
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        {
            let mut attempts = self.attempts();
            if let Some(current) = attempts.iter().find(|a| a.owner.home == owner.home) {
                let live = self.state(current) == ChatLoginState::Starting
                    || self.state(current) == ChatLoginState::Pending;
                if live && current.owner == owner {
                    return if current.provider_id == provider.id {
                        Ok(self.view(current))
                    } else {
                        Err(ChatLoginRefusal::Busy(current.provider.clone()))
                    };
                }
                if live && !current.owner.same_person(&owner) {
                    return Err(ChatLoginRefusal::BusyElsewhere);
                }
                if live && let Some(device) = &current.device {
                    self.backend.cancel(&device.session_id);
                }
            }
            attempts.retain(|attempt| attempt.owner.home != owner.home);
            attempts.push(ChatAttempt {
                id,
                owner: owner.clone(),
                provider_id: provider.id.clone(),
                provider: provider.name.clone(),
                profile_name: profile_name.clone(),
                device: None,
            });
        }
        let _reservation = Reservation { logins: self, id };
        let device = self
            .backend
            .start(&provider.id, profile_name, owner.home)
            .await
            .map_err(|err| {
                // The message can quote the provider's answer.
                eprintln!(
                    "hermes-daemon oauth: chat login to {} did not start: {}",
                    provider.id, err.code
                );
                ChatLoginRefusal::Failed(provider.name.clone())
            })?;
        if device.user_code.is_empty() || device.verification_url.is_empty() {
            self.backend.cancel(&device.session_id);
            eprintln!(
                "hermes-daemon oauth: chat login to {} did not start: no code or page in the answer",
                provider.id
            );
            return Err(ChatLoginRefusal::Failed(provider.name.clone()));
        }
        let mut attempts = self.attempts();
        let Some(attempt) = attempts.iter_mut().find(|attempt| attempt.id == id) else {
            drop(attempts);
            self.backend.cancel(&device.session_id);
            return Err(ChatLoginRefusal::Cancelled);
        };
        attempt.device = Some(device);
        Ok(self.view(attempt))
    }

    /// The login `owner` started, also after it is over.
    pub fn status(&self, owner: &ChatLoginOwner) -> Option<ChatLogin> {
        self.attempts()
            .iter()
            .find(|attempt| attempt.owner == *owner)
            .map(|attempt| self.view(attempt))
    }

    /// Drop the login `owner` started. Returns it as it was before: only
    /// one that was starting or pending has been cancelled.
    pub fn cancel(&self, owner: &ChatLoginOwner) -> Option<ChatLogin> {
        let mut attempts = self.attempts();
        let index = attempts.iter().position(|a| a.owner == *owner)?;
        let attempt = attempts.remove(index);
        let before = self.view(&attempt);
        if before.state == ChatLoginState::Pending
            && let Some(device) = &attempt.device
        {
            self.backend.cancel(&device.session_id);
        }
        Some(before)
    }

    fn state(&self, attempt: &ChatAttempt) -> ChatLoginState {
        let Some(device) = &attempt.device else {
            return ChatLoginState::Starting;
        };
        let status = self.backend.poll(&device.session_id);
        match status.as_ref().map(|status| status.status.as_str()) {
            Some("pending") => ChatLoginState::Pending,
            Some("approved") => ChatLoginState::Approved,
            Some("error") => ChatLoginState::Failed,
            _ => ChatLoginState::Ended,
        }
    }

    fn view(&self, attempt: &ChatAttempt) -> ChatLogin {
        let device = attempt.device.as_ref();
        ChatLogin {
            provider: attempt.provider.clone(),
            state: self.state(attempt),
            page: device.and_then(|device| {
                trusted_page(
                    &attempt.provider_id,
                    &device.verification_url,
                    &device.user_code,
                )
            }),
        }
    }

    /// The table rows of [`show_device_logins`]. Only a pending login still
    /// shows its code.
    fn rows(&self) -> String {
        let attempts = self.attempts();
        let rows = attempts.iter().filter_map(|attempt| {
            let device = attempt.device.as_ref()?;
            let status = self.backend.poll(&device.session_id)?;
            let (code, page) = if status.status == "pending" {
                let url = html_text(&device.verification_url);
                // Anything else could run as a script when it is clicked.
                let page = if device.verification_url.starts_with("https://") {
                    format!("<a href=\"{url}\" rel=\"noreferrer noopener\" target=\"_blank\">{url}</a>")
                } else {
                    url
                };
                (html_text(&device.user_code), page)
            } else {
                (String::new(), html_text(status.message.as_deref().unwrap_or("")))
            };
            Some(format!(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td><code>{code}</code></td><td>{page}</td></tr>",
                html_text(&attempt.provider),
                html_text(attempt.profile_name.as_deref().unwrap_or("default")),
                html_text(&status.status),
            ))
        });
        rows.collect()
    }
}

fn chat_login_sites(provider: &str) -> Option<&'static [&'static str]> {
    CHAT_LOGIN_SITES
        .iter()
        .find(|(id, _)| *id == provider)
        .map(|(_, sites)| *sites)
}

/// `url` without its query and fragment, when it is an ordinary https page
/// on a site of `provider`. `None` otherwise, and when what is left could
/// still hold `user_code`: some providers put it in the address.
fn trusted_page(provider: &str, url: &str, user_code: &str) -> Option<String> {
    let mut page = reqwest::Url::parse(url).ok()?;
    let host = page.host_str()?.to_owned();
    let ours = chat_login_sites(provider)?.iter().any(|site| {
        host.strip_suffix(site)
            .is_some_and(|rest| rest.is_empty() || rest.ends_with('.'))
    });
    let plain = page.scheme() == "https"
        && page.username().is_empty()
        && page.password().is_none()
        && page.port().is_none()
        // An escape could hide the code from the comparison below.
        && !page.path().contains('%');
    if !ours || !plain {
        return None;
    }
    page.set_query(None);
    page.set_fragment(None);
    let letters = |text: &str| -> String {
        let kept = text.chars().filter(char::is_ascii_alphanumeric);
        kept.map(|c| c.to_ascii_lowercase()).collect()
    };
    let code = letters(user_code);
    let page = page.to_string();
    (!code.is_empty() && !letters(&page).contains(&code)).then_some(page)
}

/// `text` for an HTML body or a double-quoted attribute.
fn html_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

/// A page of its own, so that it works without the dashboard's scripts.
fn device_logins_page(state: &DashboardState, body: &str) -> Response {
    let html = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>Hermes sign-in codes</title></head><body><h1>Sign-in codes</h1>\
         <p>Codes for the sign-ins started with /login in a chat. Enter a code only on the \
         provider's page, and never send one in a chat.</p>{body}\
         <form method=\"post\" action=\"{DEVICE_LOGINS_PATH}\">\
         <button type=\"submit\">Show codes</button></form></body></html>"
    );
    // The same cookie the dashboard's index sets, for who comes here first.
    let cookie = format!(
        "{}={}; HttpOnly; SameSite=Strict; Path=/",
        crate::http::DASHBOARD_TOKEN_COOKIE,
        state.dashboard_session_token()
    );
    (
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (
                header::CONTENT_SECURITY_POLICY,
                "default-src 'none'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
            ),
            (header::REFERRER_POLICY, "no-referrer"),
            (header::SET_COOKIE, cookie.as_str()),
        ],
        html,
    )
        .into_response()
}

/// `GET` [`DEVICE_LOGINS_PATH`]: the page with a button and without codes,
/// because a `GET` needs no dashboard token.
pub async fn device_logins_form(State(state): State<DashboardState>) -> Response {
    device_logins_page(&state, "")
}

/// `POST` [`DEVICE_LOGINS_PATH`]: the page with the codes. The dashboard
/// guard admits a `POST` only with the dashboard token and from this site.
pub async fn show_device_logins(State(state): State<DashboardState>) -> Response {
    let rows = chat_logins().rows();
    let body = if rows.is_empty() {
        "<p>No sign-in started from a chat is waiting.</p>".to_owned()
    } else {
        format!(
            "<table><tr><th>Provider</th><th>Profile</th><th>Status</th><th>Code</th>\
             <th>Page</th></tr>{rows}</table>"
        )
    };
    device_logins_page(&state, &body)
}

/// OAuth provider routes (`/api/providers/oauth`).
pub fn routes() -> Router<DashboardState> {
    Router::new()
        .route("/api/providers/oauth", get(list_oauth_providers))
        .route(
            DEVICE_LOGINS_PATH,
            get(device_logins_form).post(show_device_logins),
        )
        .route(
            "/api/providers/oauth/sessions/{session_id}",
            delete(cancel_oauth_session),
        )
        .route(
            "/api/providers/oauth/{provider_id}",
            delete(disconnect_oauth_provider),
        )
        .route(
            "/api/providers/oauth/{provider_id}/start",
            post(start_oauth_login),
        )
        .route(
            "/api/providers/oauth/{provider_id}/submit",
            post(submit_oauth_code),
        )
        .route(
            "/api/providers/oauth/{provider_id}/poll/{session_id}",
            get(poll_oauth_session),
        )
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

    /// One device login that stays pending.
    struct OneLogin;

    #[async_trait]
    impl DeviceBackend for OneLogin {
        fn providers(&self, _home: &Path) -> Vec<ProviderInfo> {
            Vec::new()
        }

        async fn start(
            &self,
            _provider: &str,
            _profile_name: Option<String>,
            _home: PathBuf,
        ) -> Result<DeviceLoginStart, DeviceLoginError> {
            // Lets a second request in while this one waits.
            tokio::task::yield_now().await;
            Ok(DeviceLoginStart {
                session_id: "one".to_owned(),
                user_code: "WDJB-<MJHT>".to_owned(),
                verification_url: "https://x.ai/device?a=1&user_code=WDJB-MJHT".to_owned(),
                expires_in: 900,
                poll_interval: 5,
            })
        }

        fn poll(&self, _session_id: &str) -> Option<DeviceLoginStatus> {
            Some(DeviceLoginStatus {
                status: "pending".to_owned(),
                message: None,
            })
        }

        fn cancel(&self, _session_id: &str) -> bool {
            true
        }
    }

    fn chat_owner(home: &Path, actor: &str) -> ChatLoginOwner {
        ChatLoginOwner {
            home: home.to_path_buf(),
            account: "main".to_owned(),
            key: "k".to_owned(),
            sid: "s".to_owned(),
            generation: 0,
            actor: actor.to_owned(),
        }
    }

    #[tokio::test]
    async fn operator_login_code_is_only_on_the_dashboard() {
        let logins = ChatLogins::new(Arc::new(OneLogin));
        let provider = ChatProvider {
            id: "xai-oauth".to_owned(),
            name: "xAI".to_owned(),
            ready: false,
            route: ChatLoginRoute::Chat,
        };
        let home = Path::new("/profiles/work");
        let (mine, theirs) = tokio::join!(
            logins.start(&provider, "work", chat_owner(home, "1")),
            logins.start(&provider, "work", chat_owner(home, "2")),
        );
        let mine = mine.expect("started");
        assert_eq!(mine.state, ChatLoginState::Pending);
        assert_eq!(mine.page.as_deref(), Some("https://x.ai/device"));
        assert!(!format!("{mine:?}").contains("WDJB"));
        assert_eq!(theirs, Err(ChatLoginRefusal::BusyElsewhere));
        // Another profile has its own.
        let other = chat_owner(Path::new("/profiles/home"), "2");
        logins.start(&provider, "default", other).await.unwrap();

        let rows = logins.rows();
        assert!(rows.contains("<code>WDJB-&lt;MJHT&gt;</code>"), "{rows}");
        assert!(rows.contains("a=1&amp;user_code=WDJB-MJHT"), "{rows}");
        assert!(rows.contains("<td>work</td>") && rows.contains("<td>default</td>"));
        assert!(logins.cancel(&chat_owner(home, "1")).is_some());
        assert!(!logins.rows().contains("<td>work</td>"));
    }

    #[tokio::test]
    async fn operator_login_cancelled_while_it_starts_is_dropped() {
        let logins = ChatLogins::new(Arc::new(OneLogin));
        let provider = ChatProvider {
            id: "xai-oauth".to_owned(),
            name: "xAI".to_owned(),
            ready: false,
            route: ChatLoginRoute::Chat,
        };
        let owner = chat_owner(Path::new("/p"), "1");
        let (started, cancelled) =
            tokio::join!(logins.start(&provider, "default", owner.clone()), async {
                logins.cancel(&owner)
            },);
        assert_eq!(started, Err(ChatLoginRefusal::Cancelled));
        assert_eq!(cancelled.unwrap().state, ChatLoginState::Starting);
        assert_eq!(logins.status(&owner), None);

        // A request that is dropped leaves nothing behind.
        let mut waiting = Box::pin(logins.start(&provider, "default", owner.clone()));
        assert!(futures::poll!(&mut waiting).is_pending());
        assert!(logins.status(&owner).is_some());
        drop(waiting);
        assert_eq!(logins.status(&owner), None);
    }

    /// The page without codes is open like every other `GET`; the codes
    /// need the dashboard token and a request from this site.
    #[tokio::test]
    async fn operator_login_page_needs_the_dashboard_token() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}{DEVICE_LOGINS_PATH}",
            listener.local_addr().unwrap()
        );
        let router = crate::dashboard_router(Arc::clone(&state));
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let client = reqwest::Client::new();
        let cookie = format!(
            "{}={}",
            crate::http::DASHBOARD_TOKEN_COOKIE,
            state.dashboard_session_token()
        );

        let form = client.get(&url).send().await.unwrap();
        assert_eq!(form.status(), StatusCode::OK);
        assert_eq!(form.headers()["cache-control"], "no-store");
        let set = form.headers()["set-cookie"].to_str().unwrap();
        assert!(set.starts_with(&cookie), "the form can be sent");
        let form = form.text().await.unwrap();
        assert!(form.contains("method=\"post\""), "{form}");
        assert!(!form.contains("<table>"), "{form}");

        let refused = client.post(&url).send().await.unwrap();
        assert_eq!(refused.status(), StatusCode::UNAUTHORIZED);
        let post = || client.post(&url).header("cookie", &cookie);
        let foreign = post().header("origin", "https://evil.example");
        let foreign = foreign.send().await.unwrap();
        assert_eq!(foreign.status(), StatusCode::FORBIDDEN);
        assert_eq!(post().send().await.unwrap().status(), StatusCode::OK);
        server.abort();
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
    fn list_providers_reads_own_profile_auth_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Empty profile: the seven curated cards; Nous (auth.json
        // presence only) starts logged out. Other cards may read
        // the real process env/home, like the HTTP handler does.
        let providers = list_providers(dir.path());
        assert_eq!(providers.len(), 7);
        let nous = providers
            .iter()
            .find(|p| p.id == "nous")
            .expect("nous card");
        assert!(!nous.logged_in);
        // A Nous token in auth.json flips exactly that card; the
        // detail is only the truncated preview tail, never the token.
        std::fs::write(
            dir.path().join("auth.json"),
            r#"{"providers":{"nous":{"access_token":"tok-abcdef123456"}}}"#,
        )
        .expect("auth.json");
        let providers = list_providers(dir.path());
        let nous = providers
            .iter()
            .find(|p| p.id == "nous")
            .expect("nous card");
        assert!(nous.logged_in);
        assert_eq!(nous.flow, "device_code");
        assert!(!nous.detail.is_empty(), "preview tail present");
        assert!(!nous.detail.contains("tok-abcdef123456"), "no raw token");
    }

    #[test]
    fn disconnect_provider_clears_own_auth_json_and_gates() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // Unknown id: sorted catalog ids, nothing written.
        match disconnect_provider(home, "bogus").expect("unknown is Ok") {
            ProviderDisconnect::UnknownProvider(ids) => {
                assert!(ids.contains(&"nous".to_owned()), "{ids:?}");
                assert!(ids.windows(2).all(|w| w[0] < w[1]), "sorted: {ids:?}");
            }
            other => panic!("expected UnknownProvider, got {other:?}"),
        }
        assert!(!home.join("auth.json").exists(), "no auth.json written");
        // External qwen card is not disconnectable (hint gate).
        match disconnect_provider(home, "qwen-oauth").expect("hint gate is Ok") {
            ProviderDisconnect::NotDisconnectable(msg) => {
                assert!(msg.contains("cannot be disconnected"), "{msg}");
            }
            other => panic!("expected NotDisconnectable, got {other:?}"),
        }
        // Nous with stored credentials clears providers + active_provider.
        std::fs::write(
            home.join("auth.json"),
            r#"{"providers":{"nous":{"access_token":"tok-abcdef123456"}},"active_provider":"nous"}"#,
        )
        .expect("auth.json");
        assert_eq!(
            disconnect_provider(home, "nous").expect("clear"),
            ProviderDisconnect::Cleared
        );
        let after: Value =
            serde_json::from_str(&std::fs::read_to_string(home.join("auth.json")).expect("read"))
                .expect("json");
        assert!(after["providers"].get("nous").is_none(), "{after}");
        assert_eq!(after["active_provider"], Value::Null);
        // Second clear: nothing stored anymore.
        assert_eq!(
            disconnect_provider(home, "nous").expect("clear again"),
            ProviderDisconnect::NotConnected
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
        // Anthropic carries its bundled Hermes-native PKCE config:
        // flow pkce, and disconnectable when logged out.
        assert_eq!(find(&providers, "anthropic")["flow"], "pkce");
        assert_eq!(find(&providers, "anthropic")["disconnectable"], true);
        assert_eq!(
            find(&providers, "anthropic")["disconnect_hint"],
            Value::Null
        );
    }

    #[test]
    fn bundled_oauth_never_selects_loopback_pkce() {
        use hermes_providers::{PkceProfileConfig, ProviderProfile};

        fn pkce_profile(name: &str, manual_redirect_uri: Option<&str>) -> ProviderProfile {
            let mut profile = ProviderProfile::new(name);
            profile.pkce = Some(PkceProfileConfig {
                client_id: "fixture-client".to_owned(),
                auth_url: "https://auth.example.com/authorize".to_owned(),
                token_url: "https://auth.example.com/token".to_owned(),
                manual_redirect_uri: manual_redirect_uri.map(str::to_owned),
                ..PkceProfileConfig::default()
            });
            profile
        }

        fn flow_of<'a>(cards: &'a [CatalogCard], id: &str) -> Option<&'a str> {
            cards.iter().find(|c| c.id == id).map(|c| c.flow)
        }

        // Curated cards keep their wired flows: the four device-code
        // starters, Qwen and Claude Code external, and Anthropic
        // alone on its manual-paste PKCE path.
        let curated = curated_catalog();
        assert_eq!(flow_of(&curated, "nous"), Some("device_code"));
        assert_eq!(flow_of(&curated, "openai-codex"), Some("device_code"));
        assert_eq!(flow_of(&curated, "minimax-oauth"), Some("device_code"));
        assert_eq!(flow_of(&curated, "xai-oauth"), Some("device_code"));
        assert_eq!(flow_of(&curated, "qwen-oauth"), Some("external"));
        assert_eq!(flow_of(&curated, "claude-code"), Some("external"));
        assert_eq!(flow_of(&curated, "anthropic"), Some("pkce"));
        assert_eq!(
            curated.iter().filter(|c| c.flow == "pkce").count(),
            1,
            "Anthropic alone advertises pkce"
        );

        // The real bundled registry likewise advertises no loopback
        // PKCE start: Anthropic is its only PKCE carrier.
        let real = registry_catalog();
        let pkce_ids: Vec<&str> = real
            .iter()
            .filter(|c| c.flow == "pkce")
            .map(|c| c.id.as_str())
            .collect();
        assert_eq!(pkce_ids, ["anthropic"], "registry pkce cards: {pkce_ids:?}");

        // Fixture profiles: a PKCE config alone is not a wired
        // completion path. Loopback-shaped and manual-paste-shaped
        // configs without the Anthropic writer must advertise
        // external, never a runnable generic pkce start.
        let manual_uri = Some("https://console.example.com/oauth/code/callback");
        fn card_flow(profile: &ProviderProfile) -> Option<&'static str> {
            registry_catalog_from(std::slice::from_ref(profile))
                .first()
                .map(|c| c.flow)
        }

        assert_eq!(
            card_flow(&pkce_profile("fixture-loopback", None)),
            Some("external"),
            "loopback PKCE config with no wired handler is external"
        );
        assert_eq!(
            card_flow(&pkce_profile("fixture-manual", manual_uri)),
            Some("external"),
            "manual PKCE config without a writer is external"
        );
        assert_eq!(
            card_flow(&pkce_profile("anthropic", manual_uri)),
            Some("pkce"),
            "Anthropic manual paste keeps its wired pkce flow"
        );
        assert_eq!(
            card_flow(&pkce_profile("anthropic", None)),
            Some("external"),
            "a loopback-shaped Anthropic config is never advertised as pkce"
        );
        let mut device = ProviderProfile::new("fixture-device");
        device.auth_type = AuthType::OauthDeviceCode;
        assert_eq!(card_flow(&device), Some("device_code"));
        let mut external = ProviderProfile::new("fixture-external");
        external.auth_type = AuthType::OauthExternal;
        assert_eq!(card_flow(&external), Some("external"));
        assert_eq!(
            card_flow(&ProviderProfile::new("fixture-plain")),
            None,
            "non-OAuth profile without PKCE config contributes no card"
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

    #[tokio::test]
    async fn start_unknown_external_and_anthropic_pkce() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let resp = start_oauth_login(
            State(state.clone()),
            AxumPath("bogus-provider".to_owned()),
            uri("/api/providers/oauth/bogus-provider/start"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp).await;
        assert_eq!(body["detail"], "Unknown provider bogus-provider");

        // Qwen stays Python's external card: honest named refusal.
        let resp = start_oauth_login(
            State(state.clone()),
            AxumPath("qwen-oauth".to_owned()),
            uri("/api/providers/oauth/qwen-oauth/start?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp).await;
        assert_eq!(
            body["detail"],
            "qwen-oauth uses an external CLI; run `hermes model` manually"
        );

        // Anthropic starts its Hermes-native PKCE flow: the
        // authorize URL carries the S256 challenge, state, the
        // fixed console redirect, and `code=true` (Python
        // `run_hermes_oauth_login_pure` params) — no network on
        // start, and no secret material in the response.
        let resp = start_oauth_login(
            State(state),
            AxumPath("anthropic".to_owned()),
            uri("/api/providers/oauth/anthropic/start?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["flow"], "pkce");
        assert!(!body["session_id"].as_str().unwrap_or("").is_empty());
        assert_eq!(body["expires_in"], 600);
        let auth_url = body["auth_url"].as_str().expect("auth_url");
        assert!(
            auth_url.starts_with("https://claude.ai/oauth/authorize?"),
            "{auth_url}"
        );
        assert!(auth_url.contains("code_challenge="), "{auth_url}");
        assert!(
            auth_url.contains("code_challenge_method=S256"),
            "{auth_url}"
        );
        assert!(auth_url.contains("state="), "{auth_url}");
        assert!(auth_url.contains("code=true"), "{auth_url}");
        assert!(
            auth_url.contains("client_id=9d1c250a-e61b-44d9-88ed-5944d1962f5e"),
            "{auth_url}"
        );
        assert!(
            auth_url.contains(
                "redirect_uri=https%3A%2F%2Fconsole.anthropic.com%2Foauth%2Fcode%2Fcallback"
            ),
            "{auth_url}"
        );
        assert!(auth_url.contains("user%3Ainference"), "{auth_url}");
    }

    #[tokio::test]
    async fn dashboard_device_grants_refuse_untrusted_provenance() {
        // Foreign discovery endpoints refuse with a fixed
        // message that never echoes the suspect URL.
        let foreign = serde_json::json!({
            "authorization_endpoint": "https://auth.x.ai.evil.example.com/authorize",
            "token_endpoint": "https://auth.x.ai/oauth2/token",
        });
        let err = validate_xai_discovery_doc(&foreign).expect_err("foreign auth endpoint");
        assert!(!err.contains("evil.example.com"), "{err}");
        let foreign_token = serde_json::json!({
            "authorization_endpoint": "https://auth.x.ai/oauth2/authorize",
            "token_endpoint": "https://token.evil.example.com/token",
        });
        let err = validate_xai_discovery_doc(&foreign_token).expect_err("foreign token endpoint");
        assert!(!err.contains("evil.example.com"), "{err}");
        let (auth, token) = validate_xai_discovery_doc(&serde_json::json!({
            "authorization_endpoint": "https://auth.x.ai/oauth2/authorize",
            "token_endpoint": "https://auth.x.ai/oauth2/token",
        }))
        .expect("canonical discovery validates");
        assert_eq!(auth, "https://auth.x.ai/oauth2/authorize");
        assert_eq!(token, "https://auth.x.ai/oauth2/token");
        // A foreign Nous inference URL heals to the paid base.
        assert_eq!(
            hermes_llm::oauth_refresh::nous_inference_base(Some(
                "https://inference.evil.example.com/v1"
            )),
            "https://inference-api.nousresearch.com/v1"
        );
        // A redirecting token URL never observes a second
        // request, and vendor error payloads stay out of
        // status/error JSON.
        use std::sync::atomic::AtomicUsize;
        let second_hits = Arc::new(AtomicUsize::new(0));
        let hits = second_hits.clone();
        let app = axum::Router::new()
            .route(
                "/token",
                axum::routing::post(|| async {
                    (
                        StatusCode::FOUND,
                        [(reqwest::header::LOCATION.as_str(), "/second")],
                        "",
                    )
                }),
            )
            .route(
                "/second",
                axum::routing::post(move || {
                    let hits = hits.clone();
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        axum::Json(serde_json::json!({ "access_token": "nope" }))
                    }
                }),
            )
            .route(
                "/opaque",
                axum::routing::post(|| async {
                    (
                        StatusCode::BAD_REQUEST,
                        axum::Json(serde_json::json!({
                            "error": "invalid_grant",
                            "error_description": "MARKER-opaque-vendor-detail",
                        })),
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let client = oauth_http_client(5).expect("client");
        let cancelled = AtomicBool::new(false);
        let form: [(&str, &str); 2] = [("grant_type", "refresh_token"), ("x", "y")];
        let redirect = poll_device_token_generic(
            &client,
            &format!("{base}/token"),
            &form,
            5,
            1,
            &cancelled,
            "non-json",
            "",
        )
        .await;
        assert!(
            matches!(redirect, Err(PollError::Failed { .. })),
            "redirect errors"
        );
        assert_eq!(second_hits.load(Ordering::SeqCst), 0, "never followed");
        match poll_device_token_generic(
            &client,
            &format!("{base}/opaque"),
            &form,
            5,
            1,
            &cancelled,
            "non-json",
            "",
        )
        .await
        {
            Err(PollError::Failed { reason, message }) => {
                assert_eq!(reason, "invalid_grant");
                assert!(message.contains("invalid_grant"), "{message}");
                assert!(message.contains("400"), "{message}");
                assert!(
                    !message.contains("MARKER-opaque-vendor-detail"),
                    "{message}"
                );
            }
            other => panic!("expected failed poll, got {}", other.is_ok()),
        }
        server.abort();
    }

    #[tokio::test]
    async fn anthropic_submit_handler_wrong_state_saves_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let started = start_oauth_login(
            State(state.clone()),
            AxumPath("anthropic".to_owned()),
            uri("/api/providers/oauth/anthropic/start?profile=default"),
        )
        .await;
        let started = body_json(started).await;
        let session_id = started["session_id"]
            .as_str()
            .expect("session_id")
            .to_owned();

        let resp = submit_oauth_code(
            State(state.clone()),
            AxumPath("anthropic".to_owned()),
            uri("/api/providers/oauth/anthropic/submit?profile=default"),
            Json(json!({ "session_id": session_id, "code": "some-code#wrong-state" })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp).await;
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.contains("state mismatch")),
            "{body}"
        );
        assert!(
            !dir.path().join(".anthropic_oauth.json").exists(),
            "wrong state saves nothing"
        );

        let resp = poll_oauth_session(
            State(state),
            AxumPath(("anthropic".to_owned(), session_id.clone())),
            uri(&format!(
                "/api/providers/oauth/anthropic/poll/{session_id}?profile=default"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_json(resp).await["status"], "error");
    }

    #[tokio::test]
    async fn submit_answers_not_supported_for_every_provider() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let resp = submit_oauth_code(
            State(state),
            AxumPath("openai-codex".to_owned()),
            uri("/api/providers/oauth/openai-codex/submit?profile=default"),
            Json(json!({ "session_id": "x", "code": "y" })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp).await;
        assert_eq!(body["detail"], "submit not supported for openai-codex");
    }

    #[tokio::test]
    async fn poll_and_cancel_session_lifecycle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // Missing session: poll 404s, cancel reports not found.
        let resp = poll_oauth_session(
            State(state.clone()),
            AxumPath(("openai-codex".to_owned(), "missing".to_owned())),
            uri("/api/providers/oauth/openai-codex/poll/missing"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);

        let (sid, _sess) = register_session(
            "openai-codex",
            Some("worker".to_owned()),
            dir.path().to_path_buf(),
            None,
        );
        // Provider mismatch.
        let resp = poll_oauth_session(
            State(state.clone()),
            AxumPath(("nous".to_owned(), sid.clone())),
            uri(&format!(
                "/api/providers/oauth/nous/poll/{sid}?profile=worker"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        // Profile mismatch (session is worker-scoped).
        let resp = poll_oauth_session(
            State(state.clone()),
            AxumPath(("openai-codex".to_owned(), sid.clone())),
            uri(&format!("/api/providers/oauth/openai-codex/poll/{sid}")),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        // Matching poll: pending with the full field set.
        let resp = poll_oauth_session(
            State(state.clone()),
            AxumPath(("openai-codex".to_owned(), sid.clone())),
            uri(&format!(
                "/api/providers/oauth/openai-codex/poll/{sid}?profile=worker"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["status"], "pending");
        assert_eq!(body["session_id"], sid);
        assert!(body["error_message"].is_null());
        assert!(body["expires_at"].is_null());

        // Cancel: ok once, then the session is gone for poll.
        let resp = cancel_oauth_session(
            State(state.clone()),
            AxumPath(sid.clone()),
            uri(&format!(
                "/api/providers/oauth/sessions/{sid}?profile=worker"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_json(resp).await["ok"], true);
        let resp = poll_oauth_session(
            State(state.clone()),
            AxumPath(("openai-codex".to_owned(), sid.clone())),
            uri(&format!(
                "/api/providers/oauth/openai-codex/poll/{sid}?profile=worker"
            )),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let resp = cancel_oauth_session(
            State(state),
            AxumPath(sid.clone()),
            uri(&format!(
                "/api/providers/oauth/sessions/{sid}?profile=worker"
            )),
        )
        .await;
        let body = body_json(resp).await;
        assert_eq!(body["ok"], false);
        assert_eq!(body["message"], "session not found");
    }

    fn write_auth_store(home: &Path, store: Value) {
        std::fs::write(home.join("auth.json"), store.to_string()).expect("write auth.json");
    }

    #[test]
    fn update_auth_store_serializes_on_the_shared_config_lock() {
        // A held `ConfigWriteLock` (the same flock pool persistence
        // takes) must block a dashboard auth-store update until
        // released, then the update lands on the current store.
        let dir = tempfile::tempdir().expect("tempdir");
        write_auth_store(
            dir.path(),
            json!({ "version": 1, "providers": {}, "credential_pool": {} }),
        );
        let home = dir.path().to_path_buf();
        let (tx, rx) = std::sync::mpsc::channel();
        let held = hermes_config::ConfigWriteLock::acquire(dir.path()).expect("hold lock");
        let writer = std::thread::spawn(move || {
            let result = AuthWrite::acquire(&home).and_then(|auth| {
                auth.update_credentials(|store| {
                    store["active_provider"] = Value::String("openai".to_owned());
                })
            });
            tx.send(result).expect("report update result");
        });
        // Still blocked while the lock is held (patience is 2s, so
        // 300ms proves serialization without waiting it out).
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(300))
                .is_err(),
            "update must wait for the shared config lock"
        );
        drop(held);
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("update completes after release")
            .expect("update succeeds");
        writer.join().expect("writer thread");
        let store = load_auth_store(dir.path())
            .expect("read auth store")
            .expect("auth store exists");
        assert_eq!(store["active_provider"], "openai");
    }

    #[tokio::test]
    async fn cancellation_wins_while_oauth_save_waits_for_auth_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let (session_id, sess) = register_session("openai-codex", None, home.to_path_buf(), None);
        let held = hermes_config::ConfigWriteLock::acquire(home).expect("hold lock");
        let save = save_unless_cancelled(&sess, home, |auth| {
            save_codex_tokens(auth, "access-fixture", "refresh-fixture")
        });
        tokio::pin!(save);
        tokio::select! {
            biased;
            _ = &mut save => panic!("save finished while the auth lock was held"),
            () = tokio::time::sleep(Duration::from_millis(100)) => {}
        }
        assert!(
            sess.try_lock().is_ok(),
            "waiting for the auth lock must leave the session available to cancel"
        );
        assert!(cancel_device_login(&session_id));
        drop(held);

        assert!(!save.await);
        assert_eq!(sess.lock().expect("session").status, "cancelled");
        assert!(!home.join("auth.json").exists());
    }

    #[tokio::test]
    async fn disconnect_checks_for_an_auth_store_created_while_it_waits() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let held = hermes_config::ConfigWriteLock::acquire(home).expect("hold lock");
        let disconnect = disconnect_oauth_provider(
            State(test_state(home)),
            AxumPath("openai-codex".to_owned()),
            uri("/api/providers/oauth/openai-codex?profile=default"),
        );
        tokio::pin!(disconnect);
        tokio::select! {
            biased;
            _ = &mut disconnect => panic!("disconnect took a presence decision before the lock"),
            () = tokio::time::sleep(Duration::from_millis(100)) => {}
        }
        write_auth_store(
            home,
            json!({ "providers": { "openai-codex": { "auth_mode": "chatgpt" } } }),
        );
        drop(held);

        assert_eq!(disconnect.await.status(), StatusCode::OK);
        let store = load_auth_store(home).unwrap().unwrap();
        assert!(store["providers"].get("openai-codex").is_none());
    }

    #[tokio::test]
    async fn anthropic_disconnect_checks_credential_source_under_auth_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), b"ANTHROPIC_API_KEY=fixture\n").expect("env fixture");
        let held = hermes_config::ConfigWriteLock::acquire(home).expect("hold lock");
        let disconnect = disconnect_oauth_provider(
            State(test_state(home)),
            AxumPath("anthropic".to_owned()),
            uri("/api/providers/oauth/anthropic?profile=default"),
        );
        tokio::pin!(disconnect);
        tokio::select! {
            biased;
            _ = &mut disconnect => panic!("disconnect checked the credential source before the lock"),
            () = tokio::time::sleep(Duration::from_millis(100)) => {}
        }
        let pkce_file = home.join(".anthropic_oauth.json");
        std::fs::write(&pkce_file, br#"{"accessToken":"pkce-fixture"}"#).expect("PKCE fixture");
        drop(held);

        assert_eq!(disconnect.await.status(), StatusCode::OK);
        assert!(!pkce_file.exists());
    }

    #[cfg(unix)]
    #[test]
    fn oauth_rewrite_tightens_an_existing_auth_store_to_0600() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        write_auth_store(home, empty_auth_store());
        let path = home.join("auth.json");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let auth = AuthWrite::acquire(home).expect("auth lock");
        save_codex_tokens(&auth, "access-fixture", "refresh-fixture").expect("save tokens");
        let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn oauth_login_refuses_malformed_auth_sections_without_writing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        let auth = AuthWrite::acquire(home).expect("auth lock");
        for section in ["providers", "credential_pool"] {
            let original = format!(r#"{{"{section}": ["recoverable data"], "extension": true}}"#);
            std::fs::write(&path, &original).expect("seed malformed section");

            let error = save_anthropic_pkce_credentials(&auth, "access-fixture", None, 100)
                .expect_err("refuse malformed section");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert!(error.to_string().contains(section));
            if section == "providers" {
                let error = save_codex_tokens(&auth, "access-fixture", "refresh-fixture")
                    .expect_err("Codex still requires an object for providers");
                assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
                assert!(error.to_string().contains(section));
            }
            assert_eq!(std::fs::read(&path).unwrap(), original.as_bytes());
            assert!(!home.join(".anthropic_oauth.json").exists());
        }
    }

    #[test]
    fn codex_login_preserves_a_malformed_credential_pool() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let pool = json!(["recoverable data"]);
        write_auth_store(home, json!({"credential_pool": pool}));
        let auth = AuthWrite::acquire(home).expect("auth lock");

        save_codex_tokens(&auth, "access-fixture", "refresh-fixture").expect("save tokens");

        let store: Value = serde_json::from_slice(&std::fs::read(home.join("auth.json")).unwrap())
            .expect("load saved store");
        assert_eq!(store["credential_pool"], pool);
        assert_eq!(
            store["providers"]["openai-codex"]["tokens"]["refresh_token"],
            "refresh-fixture"
        );
    }

    #[test]
    fn oauth_credential_save_preserves_malformed_bytes_before_rebuilding() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        let preserved = home.join(hermes_store::auth_store::CORRUPT_AUTH_STORE_NAME);
        let before = b"{malformed\xff";
        std::fs::write(&path, before).expect("write malformed auth store");
        let auth = AuthWrite::acquire(home).expect("auth lock");
        save_codex_tokens(&auth, "access-fixture", "refresh-fixture").expect("save tokens");
        assert_eq!(std::fs::read(&preserved).unwrap(), before);
        let store = load_auth_store(home).unwrap().unwrap();
        assert_eq!(
            store["providers"]["openai-codex"]["tokens"]["refresh_token"],
            "refresh-fixture"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&preserved).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }

        // Retry after an interruption between preserving and saving.
        std::fs::write(&path, before).unwrap();
        save_anthropic_pkce_credentials(&auth, "other-access", Some("other-refresh"), 100)
            .expect("reuse the byte-identical preserved copy");
        assert_eq!(std::fs::read(&preserved).unwrap(), before);
        assert_eq!(
            load_auth_store(home).unwrap().unwrap()["active_provider"],
            "anthropic"
        );
    }

    #[test]
    fn oauth_saves_rotated_tokens_after_two_different_corruptions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        let auth = AuthWrite::acquire(home).expect("auth lock");
        let first = b"{first-invalid-fixture";
        let second = b"{second-invalid-fixture";
        std::fs::write(&path, first).expect("first corruption");
        save_codex_tokens(&auth, "initial-access", "initial-refresh").expect("first save");
        std::fs::write(&path, second).expect("second corruption");
        save_codex_tokens(&auth, "rotated-access", "rotated-refresh").expect("second save");
        let store = load_auth_store(home).unwrap().unwrap();
        assert_eq!(
            store["providers"]["openai-codex"]["tokens"]["refresh_token"],
            "rotated-refresh"
        );
        let original = home.join("auth.json.corrupt");
        let numbered = home.join("auth.json.corrupt.1");
        assert_eq!(std::fs::read(&original).unwrap(), first);
        assert_eq!(std::fs::read(&numbered).unwrap(), second);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            for copy in [&original, &numbered] {
                assert_eq!(
                    std::fs::metadata(copy).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
        }
        std::fs::write(&path, second).expect("repeat the second corruption");
        save_codex_tokens(&auth, "retry-access", "retry-refresh").expect("reuse numbered copy");
        assert!(!home.join("auth.json.corrupt.2").exists());
        assert_eq!(std::fs::read(&original).unwrap(), first);
        assert_eq!(std::fs::read(&numbered).unwrap(), second);
    }

    #[cfg(unix)]
    #[test]
    fn oauth_save_refuses_a_preserved_copy_symlink_without_modifying_auth() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        let preserved = home.join(hermes_store::auth_store::CORRUPT_AUTH_STORE_NAME);
        let target = home.join("unrelated");
        let before = b"invalid auth data";
        // Matching bytes and private permissions would permit a normal retry.
        hermes_config::atomic_write_with_mode(&target, before, 0o600).unwrap();
        std::os::unix::fs::symlink(&target, &preserved).unwrap();
        std::fs::write(&path, before).unwrap();
        let auth = AuthWrite::acquire(home).expect("auth lock");

        let err = save_codex_tokens(&auth, "access-fixture", "refresh-fixture")
            .expect_err("refuse a symlink");
        assert!(
            err.to_string()
                .contains("cannot preserve corrupt auth.json")
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(std::fs::symlink_metadata(&preserved).unwrap().is_symlink());
        assert_eq!(std::fs::read(&target).unwrap(), before);
    }

    #[tokio::test]
    async fn disconnect_codex_clears_store_and_external_cards_refuse() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        write_auth_store(
            dir.path(),
            json!({
                "version": 1,
                "active_provider": "openai-codex",
                "providers": {
                    "openai-codex": {
                        "tokens": { "access_token": "a", "refresh_token": "r" },
                        "auth_mode": "chatgpt"
                    }
                },
                "credential_pool": { "openai-codex": [{ "source": "device_code" }] }
            }),
        );
        let resp = disconnect_oauth_provider(
            State(state.clone()),
            AxumPath("openai-codex".to_owned()),
            uri("/api/providers/oauth/openai-codex?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["ok"], true);
        assert_eq!(body["provider"], "openai-codex");
        let store = load_auth_store(dir.path())
            .expect("read auth store")
            .expect("auth store exists");
        assert!(store["providers"].get("openai-codex").is_none());
        assert!(store["credential_pool"].get("openai-codex").is_none());
        assert!(store["active_provider"].is_null());

        // Nothing left to clear: honest 409.
        let resp = disconnect_oauth_provider(
            State(state.clone()),
            AxumPath("openai-codex".to_owned()),
            uri("/api/providers/oauth/openai-codex?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // Unknown provider lists the catalog.
        let resp = disconnect_oauth_provider(
            State(state.clone()),
            AxumPath("bogus".to_owned()),
            uri("/api/providers/oauth/bogus?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp).await;
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.contains("Available:") && d.contains("openai-codex")),
            "{body}"
        );

        // External qwen card: hint guard refuses automatic disconnect.
        let resp = disconnect_oauth_provider(
            State(state),
            AxumPath("qwen-oauth".to_owned()),
            uri("/api/providers/oauth/qwen-oauth?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = body_json(resp).await;
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.contains("cannot be disconnected automatically")),
            "{body}"
        );
    }

    #[tokio::test]
    async fn disconnect_codex_preserves_malformed_pool_and_other_providers_refuse() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let pool = json!(["malformed", {"keep": true}]);
        write_auth_store(
            home,
            json!({
                "active_provider": "openai-codex",
                "providers": {"openai-codex": {"auth_mode": "chatgpt"}, "nous": {}},
                "credential_pool": pool,
            }),
        );
        let state = test_state(home);
        let response = disconnect_oauth_provider(
            State(state.clone()),
            AxumPath("nous".to_owned()),
            uri("/api/providers/oauth/nous"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let response = disconnect_oauth_provider(
            State(state),
            AxumPath("openai-codex".to_owned()),
            uri("/api/providers/oauth/openai-codex"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let remaining = read_for_codex_refresh(home).unwrap().unwrap();
        assert!(remaining["providers"].get("openai-codex").is_none());
        assert!(remaining["providers"].get("nous").is_some());
        assert!(remaining["active_provider"].is_null());
        assert_eq!(remaining["credential_pool"], pool);
    }

    #[tokio::test]
    async fn disconnect_cancels_pending_save_for_only_the_same_provider_and_profile() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let (_, pending) = register_session(
            "openai-codex",
            None,
            home.to_path_buf(),
            Some(now_unix_f64() - 1.0),
        );
        let (_, other_provider) = register_session("nous", None, home.to_path_buf(), None);
        let (_, other_profile) = register_session(
            "openai-codex",
            Some("work".to_owned()),
            home.join("profiles/work"),
            None,
        );
        // A device worker may have passed its last expiry check before
        // starting the exchange. An unrelated login can run the sweep.
        gc_oauth_sessions();
        let response = disconnect_oauth_provider(
            State(test_state(home)),
            AxumPath("openai-codex".to_owned()),
            uri("/api/providers/oauth/openai-codex?profile=default"),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let saved = save_unless_cancelled(&pending, home, |auth| {
            save_codex_tokens(auth, "access-fixture", "refresh-fixture")
        })
        .await;
        assert!(!saved);
        assert!(!home.join("auth.json").exists());
        assert_eq!(pending.lock().unwrap().status, "cancelled");
        assert_eq!(other_provider.lock().unwrap().status, "pending");
        assert_eq!(other_profile.lock().unwrap().status, "pending");
    }

    #[tokio::test]
    async fn disconnect_anthropic_removes_only_hermes_minted_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        std::fs::write(
            dir.path().join(".anthropic_oauth.json"),
            json!({ "accessToken": "pkce-fixture", "refreshToken": "r" }).to_string(),
        )
        .expect("write pkce fixture");
        write_auth_store(
            dir.path(),
            json!({
                "version": 1,
                "providers": { "anthropic": { "api_key": "k" } },
                "credential_pool": { "anthropic": [
                    { "id": "minted", "auth_type": "oauth", "source": "device_code" },
                    { "id": "keyrow", "auth_type": "api_key", "source": "manual:api_key" }
                ] }
            }),
        );
        let resp = disconnect_oauth_provider(
            State(state),
            AxumPath("anthropic".to_owned()),
            uri("/api/providers/oauth/anthropic?profile=default"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(!dir.path().join(".anthropic_oauth.json").exists());
        let store = load_auth_store(dir.path())
            .expect("read auth store")
            .expect("auth store exists");
        let pool = store["credential_pool"]["anthropic"]
            .as_array()
            .expect("pool kept");
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0]["id"], "keyrow");
        // Pool rows remain, so the provider entry stays (Python rule).
        assert!(store["providers"].get("anthropic").is_some());
    }

    #[test]
    fn save_codex_tokens_syncs_pool_by_alias_rule() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_auth_store(
            dir.path(),
            json!({
                "version": 1,
                "providers": { "openai-codex": {
                    "tokens": { "access_token": "OLD", "refresh_token": "R0" }
                } },
                "credential_pool": { "openai-codex": [
                    { "source": "device_code", "access_token": "OLD", "last_status": "dead" },
                    { "source": "manual:device_code", "access_token": "OLD" },
                    { "source": "manual:device_code", "access_token": "OTHER" },
                    { "source": "manual:api_key", "access_token": "KEY" }
                ] }
            }),
        );
        let auth = AuthWrite::acquire(dir.path()).expect("auth lock");
        save_codex_tokens(&auth, "NEW", "R1").expect("save codex tokens");
        let store = load_auth_store(dir.path())
            .expect("read auth store")
            .expect("auth store exists");
        let state = &store["providers"]["openai-codex"];
        assert_eq!(state["tokens"]["access_token"], "NEW");
        assert_eq!(state["tokens"]["refresh_token"], "R1");
        assert_eq!(state["auth_mode"], "chatgpt");
        assert!(state.get("last_refresh").and_then(Value::as_str).is_some());
        assert_eq!(store["active_provider"], "openai-codex");
        let pool = store["credential_pool"]["openai-codex"]
            .as_array()
            .expect("pool");
        assert_eq!(pool[0]["access_token"], "NEW");
        assert!(pool[0]["last_status"].is_null(), "status fields reset");
        assert_eq!(pool[1]["access_token"], "NEW", "legacy alias follows");
        assert_eq!(pool[2]["access_token"], "OTHER", "independent account kept");
        assert_eq!(pool[3]["access_token"], "KEY", "api-key row kept");
    }

    #[test]
    fn codex_and_xai_status_read_nested_token_dicts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let auth = json!({
            "providers": {
                "openai-codex": {
                    "tokens": { "access_token": "codex-fixture-secret-111222", "refresh_token": "r" },
                    "auth_mode": "chatgpt",
                    "last_refresh": "2026-01-01T00:00:00Z"
                },
                "xai-oauth": {
                    "tokens": { "access_token": "xai-fixture-secret-333444" },
                    "last_refresh": "2026-01-02T00:00:00Z"
                }
            }
        });
        let mut inputs = empty_inputs(dir.path());
        inputs.auth_json = Some(&auth);
        let providers = build_providers(&inputs);
        let codex = &find(&providers, "openai-codex")["status"];
        assert_eq!(codex["logged_in"], true);
        assert_eq!(codex["token_preview"], "…111222");
        assert_eq!(codex["last_refresh"], "2026-01-01T00:00:00Z");
        assert_eq!(codex["has_refresh_token"], true);
        let xai = &find(&providers, "xai-oauth")["status"];
        assert_eq!(xai["logged_in"], true);
        assert_eq!(xai["token_preview"], "…333444");
    }

    #[test]
    fn minimax_expiry_resolution_covers_ttl_and_epoch_ms() {
        let now = 1_800_000_000.0;
        assert_eq!(minimax_expiry_unix(3600, now), now + 3600.0);
        let epoch_ms = ((now + 7200.0) * 1000.0) as i64;
        assert_eq!(minimax_expiry_unix(epoch_ms, now), now + 7200.0);
        assert_eq!(minimax_expiry_unix(0, now), now + 1.0);
    }

    /// One-connection-at-a-time fake Anthropic token endpoint on
    /// `127.0.0.1:0`: records hits/bodies/User-Agents and replies
    /// with token JSON (Python `_oauth_token_state` shape).
    struct FakeTokenServer {
        url: String,
        hits: Arc<Mutex<usize>>,
        bodies: Arc<Mutex<Vec<String>>>,
        user_agents: Arc<Mutex<Vec<String>>>,
    }

    async fn start_fake_token_server() -> FakeTokenServer {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind fake token server");
        let port = listener.local_addr().expect("fake addr").port();
        let hits = Arc::new(Mutex::new(0usize));
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let user_agents = Arc::new(Mutex::new(Vec::new()));
        {
            let hits = Arc::clone(&hits);
            let bodies = Arc::clone(&bodies);
            let user_agents = Arc::clone(&user_agents);
            tokio::spawn(async move {
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        break;
                    };
                    let mut buf: Vec<u8> = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        match tokio::time::timeout(Duration::from_secs(5), stream.read(&mut chunk))
                            .await
                        {
                            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                            Ok(Ok(n)) => {
                                buf.extend_from_slice(&chunk[..n]);
                                let text = String::from_utf8_lossy(&buf).into_owned();
                                if let Some(end) = text.find("\r\n\r\n") {
                                    let content_length: usize = text[..end]
                                        .lines()
                                        .filter_map(|line| {
                                            let (name, value) = line.split_once(':')?;
                                            name.trim()
                                                .eq_ignore_ascii_case("content-length")
                                                .then(|| value.trim().parse().ok())?
                                        })
                                        .next()
                                        .unwrap_or(0);
                                    if buf.len() >= end + 4 + content_length {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let text = String::from_utf8_lossy(&buf).into_owned();
                    let user_agent = text
                        .lines()
                        .filter_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.trim()
                                .eq_ignore_ascii_case("user-agent")
                                .then(|| value.trim().to_owned())
                        })
                        .next()
                        .unwrap_or_default();
                    let body = text
                        .split_once("\r\n\r\n")
                        .map(|(_, b)| b.to_owned())
                        .unwrap_or_default();
                    *hits.lock().expect("hits") += 1;
                    bodies.lock().expect("bodies").push(body);
                    user_agents.lock().expect("uas").push(user_agent);
                    let payload = r#"{"access_token":"ant-fixture-access-abc123","refresh_token":"ant-fixture-refresh","expires_in":3600,"token_type":"Bearer","scope":"user:inference"}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    let _ = stream.flush().await;
                }
            });
        }
        FakeTokenServer {
            url: format!("http://127.0.0.1:{port}/v1/oauth/token"),
            hits,
            bodies,
            user_agents,
        }
    }

    fn anthropic_test_session(
        home: &Path,
        token_url: String,
    ) -> (String, SessionRef, PkceAuthorization) {
        let mut config = anthropic_pkce_engine_config().expect("bundled anthropic pkce");
        // Test-only fake on loopback: allowlist follows the fake origin
        // (host:port, since origin checks pin the effective port).
        let fake_authority = token_url
            .split("://")
            .nth(1)
            .and_then(|rest| rest.split('/').next())
            .unwrap_or("127.0.0.1")
            .to_owned();
        config.token_url = token_url;
        config.fallback_token_urls = vec![];
        config.allowed_hosts = vec![fake_authority];
        let authorization = begin_pkce_manual(&config).expect("begin manual pkce");
        let (session_id, sess) = register_pkce_session(
            "anthropic",
            None,
            home.to_path_buf(),
            None,
            authorization.clone(),
            config,
        );
        (session_id, sess, authorization)
    }

    #[tokio::test]
    async fn dropped_anthropic_pkce_submit_settles_without_reusing_code() {
        use std::future::Future as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let (_, sess, authorization) =
            anthropic_test_session(dir.path(), "https://example.invalid/token".to_owned());
        let paste = format!("paste-code#{}", authorization.state);
        let mut submit = Box::pin(submit_anthropic_pkce_with(
            &sess,
            &paste,
            async |_, _, _| std::future::pending().await,
        ));
        std::future::poll_fn(|cx| {
            assert!(submit.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        assert!(sess.lock().unwrap().exchange_claimed);

        drop(submit);

        let message = {
            let session = sess.lock().unwrap();
            assert_eq!(session.status, "error");
            assert!(session.exchange_claimed);
            session
                .error_message
                .clone()
                .expect("settled error message")
        };
        assert!(message.contains("interrupted"));
        let retry = submit_anthropic_pkce_with(&sess, &paste, async |_, _, _| {
            panic!("a spent authorization code must not be exchanged again");
        })
        .await;
        assert!(matches!(retry, PkceSubmitVerdict::Failed(detail) if detail == message));
        assert!(!dir.path().join(".anthropic_oauth.json").exists());
    }

    #[tokio::test]
    async fn dropped_anthropic_pkce_submit_after_exchange_keeps_cancel_aware_save() {
        use std::future::Future as _;
        for cancel in [false, true] {
            let dir = tempfile::tempdir().expect("tempdir");
            let home = dir.path();
            let (id, sess, authorization) =
                anthropic_test_session(home, "https://example.invalid/token".to_owned());
            let paste = format!("paste-code#{}", authorization.state);
            let held = hermes_config::ConfigWriteLock::acquire(home).expect("hold lock");
            let mut submit = Box::pin(submit_anthropic_pkce_with(
                &sess,
                &paste,
                async |_, _, _| {
                    Ok(
                        json!({"access_token": "access-fixture", "refresh_token": "refresh-fixture"}),
                    )
                },
            ));
            std::future::poll_fn(|cx| {
                assert!(submit.as_mut().poll(cx).is_pending());
                std::task::Poll::Ready(())
            })
            .await;
            drop(submit);
            assert_eq!(sess.lock().unwrap().status, "pending");
            assert!(!home.join(".anthropic_oauth.json").exists());
            if cancel {
                assert!(cancel_device_login(&id));
            }
            drop(held);

            let status = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let status = sess.lock().unwrap().status.clone();
                    if status != "pending" {
                        break status;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("detached save settles the session");
            let credential_path = home.join(".anthropic_oauth.json");
            if cancel {
                assert_eq!(status, "cancelled");
                assert!(!credential_path.exists());
                assert!(!home.join("auth.json").exists());
            } else {
                assert_eq!(status, "approved");
                let credentials: Value =
                    serde_json::from_slice(&std::fs::read(credential_path).unwrap()).unwrap();
                assert_eq!(credentials["accessToken"], "access-fixture");
            }
        }
    }

    #[tokio::test]
    async fn anthropic_submit_paste_code_saves_credentials_once() {
        let dir = tempfile::tempdir().expect("tempdir");
        let server = start_fake_token_server().await;
        let (_sid, sess, auth) = anthropic_test_session(dir.path(), server.url.clone());
        let client = oauth_http_client(15).expect("http client");
        let token_urls = vec![server.url.clone()];
        let before_ms = now_unix_ms();
        let verdict = submit_anthropic_pkce(
            &sess,
            &format!("paste-code#{}", auth.state),
            &token_urls,
            &client,
        )
        .await;
        assert!(matches!(verdict, PkceSubmitVerdict::Approved), "approved");

        // Saved singleton shape (Python `_write_hermes_oauth_credentials`).
        let creds: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join(".anthropic_oauth.json"))
                .expect("credentials file"),
        )
        .expect("credentials json");
        assert_eq!(creds["accessToken"], "ant-fixture-access-abc123");
        assert_eq!(creds["refreshToken"], "ant-fixture-refresh");
        let expires_at = creds["expiresAt"].as_i64().expect("expiresAt ms");
        assert!(
            (before_ms + 3_500_000..=before_ms + 3_700_000).contains(&expires_at),
            "expiresAt {expires_at} roughly now+3600s"
        );

        // Exchange request shape (Python JSON leg): code/state pair
        // from the paste, fixed redirect, verifier, axios UA.
        assert_eq!(*server.hits.lock().expect("hits"), 1);
        let sent: Value =
            serde_json::from_str(&server.bodies.lock().expect("bodies")[0]).expect("sent json");
        assert_eq!(sent["grant_type"], "authorization_code");
        assert_eq!(sent["code"], "paste-code");
        assert_eq!(sent["state"], auth.state.as_str());
        assert_eq!(sent["client_id"], "9d1c250a-e61b-44d9-88ed-5944d1962f5e");
        assert_eq!(
            sent["redirect_uri"],
            "https://console.anthropic.com/oauth/code/callback"
        );
        assert_eq!(sent["code_verifier"], auth.verifier.expose_secret());
        assert!(
            server.user_agents.lock().expect("uas")[0].contains("axios/1.7.9"),
            "token-endpoint UA"
        );

        // Poll/status reflect the save; secrets never serialize.
        assert_eq!(sess.lock().expect("sess").status, "approved");
        let providers = build_providers(&empty_inputs(dir.path()));
        let status = &find(&providers, "anthropic")["status"];
        assert_eq!(status["logged_in"], true);
        assert_eq!(status["source"], "hermes_pkce");
        assert_eq!(status["token_preview"], "…abc123");
        let serialized = serde_json::to_string(&providers).expect("serialize");
        assert!(
            !serialized.contains("ant-fixture-access-abc123")
                && !serialized.contains("ant-fixture-refresh"),
            "no raw token in status output"
        );

        // Repeat submit: settled verdict, no second exchange.
        let verdict = submit_anthropic_pkce(
            &sess,
            &format!("paste-code#{}", auth.state),
            &token_urls,
            &client,
        )
        .await;
        assert!(matches!(verdict, PkceSubmitVerdict::AlreadyApproved));
        assert_eq!(*server.hits.lock().expect("hits"), 1, "saved exactly once");

        // Disconnect clears the saved file (existing clear leg).
        assert_eq!(
            disconnect_provider(dir.path(), "anthropic").expect("disconnect"),
            ProviderDisconnect::Cleared
        );
        assert!(!dir.path().join(".anthropic_oauth.json").exists());
    }

    #[tokio::test]
    async fn anthropic_submit_callback_url_saves_credentials() {
        let dir = tempfile::tempdir().expect("tempdir");
        let server = start_fake_token_server().await;
        let (_sid, sess, auth) = anthropic_test_session(dir.path(), server.url.clone());
        let client = oauth_http_client(15).expect("http client");
        let verdict = submit_anthropic_pkce(
            &sess,
            &format!(
                "https://console.anthropic.com/oauth/code/callback?code=cb-code&state={}",
                auth.state
            ),
            std::slice::from_ref(&server.url),
            &client,
        )
        .await;
        assert!(matches!(verdict, PkceSubmitVerdict::Approved), "approved");
        let sent: Value =
            serde_json::from_str(&server.bodies.lock().expect("bodies")[0]).expect("sent json");
        assert_eq!(sent["code"], "cb-code");
        assert!(dir.path().join(".anthropic_oauth.json").exists());
    }

    #[tokio::test]
    async fn anthropic_submit_wrong_state_refused_without_exchange_or_save() {
        let dir = tempfile::tempdir().expect("tempdir");
        let server = start_fake_token_server().await;
        let (_sid, sess, _auth) = anthropic_test_session(dir.path(), server.url.clone());
        let client = oauth_http_client(15).expect("http client");
        let verdict = submit_anthropic_pkce(
            &sess,
            "some-code#wrong-state",
            std::slice::from_ref(&server.url),
            &client,
        )
        .await;
        match verdict {
            PkceSubmitVerdict::Failed(message) => {
                assert!(message.contains("state mismatch"), "{message}");
                assert!(!message.contains("some-code"), "code never in errors");
            }
            _ => panic!("wrong state must be refused"),
        }
        assert_eq!(
            *server.hits.lock().expect("hits"),
            0,
            "no token exchange attempted"
        );
        assert!(
            !dir.path().join(".anthropic_oauth.json").exists(),
            "wrong state saves nothing"
        );
        assert_eq!(sess.lock().expect("sess").status, "error");
    }

    #[test]
    fn clear_anthropic_auth_preserves_concurrent_pool_updates_under_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        std::fs::write(
            home.join("auth.json"),
            serde_json::to_string_pretty(&json!({
                "version": 1,
                "providers": {},
                "credential_pool": {
                    "anthropic": [
                        {"id": "minted-1", "auth_type": "oauth", "source": "pkce"},
                        {"id": "kept-env", "source": "env:ANTHROPIC_API_KEY", "request_count": 1}
                    ]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            home.join(".anthropic_oauth.json"),
            json!({ "accessToken": "pkce-fixture" }).to_string(),
        )
        .expect("seed Anthropic PKCE file");
        let auth = AuthWrite::acquire(&home).expect("hold auth lock");
        let home_for_clear = home.clone();
        let handle = std::thread::spawn(move || disconnect_provider(&home_for_clear, "anthropic"));
        // A waiting disconnect cannot remove the sidecar. The current holder
        // can still update the pool before letting disconnect proceed.
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert!(home.join(".anthropic_oauth.json").exists());
        let mut store = load_auth_store(&home)
            .expect("read auth store")
            .expect("auth store exists");
        store["credential_pool"]["anthropic"][1]["request_count"] = json!(7);
        auth.save(&store).expect("concurrent save");
        drop(auth);
        assert_eq!(
            handle.join().expect("join").expect("clear ok"),
            ProviderDisconnect::Cleared
        );
        let final_store = load_auth_store(&home)
            .expect("read auth store")
            .expect("auth store exists");
        let rows = final_store["credential_pool"]["anthropic"]
            .as_array()
            .expect("anthropic rows");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["id"], "kept-env");
        assert_eq!(
            rows[0]["request_count"], 7,
            "concurrent update must not be clobbered by pre-lock read"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(home.join("auth.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "auth.json must stay 0600");
        }
    }
}
