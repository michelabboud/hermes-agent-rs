//! Turn factory extracted from the `hermes-cli` binary: config
//! readers, provider transport construction, the core tool
//! registry builder, the unattended deny-prompt gate, cron prompt
//! assembly, and real unattended turns (cron, plus any caller
//! supplied session source via `run_unattended_turn`). The CLI calls these functions
//! directly (no forked copies); the daemon's cron ticker reaches
//! them through the same path, so attended and unattended turns
//! share one transport/registry construction.
//!
//! Dependency note: this module lives in `hermes-agent` and may
//! depend on tools/store/context/skills/security/cron crates, but
//! never on `hermes-cli` or `hermes-daemon` (the daemon depends on
//! this crate, so the reverse edge would cycle). The Codex token
//! persistence timestamp therefore uses a local ISO formatter
//! mirroring `hermes-daemon`'s `iso_from_unix` instead of calling
//! it.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_llm::{
    AnthropicConfig, AnthropicTransport, CodexConfig, CodexTransport, EventObserver,
    NormalizedEvent, NormalizedRequest, NormalizedResponse, OpenAiChatConfig, OpenAiChatTransport,
    Transport, TransportError,
};
use hermes_tools::HermesToolRegistry;

/// `agent.max_turns` from one home's `config.yaml` (positive only;
/// missing/invalid keeps the chat path unbounded).
pub fn config_max_turns_at(home: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    value
        .get("agent")?
        .get("max_turns")?
        .as_u64()
        .map(|n| n as usize)
        .filter(|n| *n > 0)
}

/// `model.base_url` from one home's `config.yaml` (trimmed,
/// non-empty). Only the OpenAI wire falls through to it (see
/// `resolve_judge_base`); Anthropic/Codex chat wires use their
/// provider defaults so a chat endpoint can never poison them.
pub fn config_base_url_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let base = value.get("model")?.get("base_url")?.as_str()?.trim();
    (!base.is_empty()).then(|| base.to_owned())
}

/// `model.provider` from one home's `config.yaml` (map form only,
/// trimmed, non-empty). This is the explicit chat-routing key:
/// when set it beats model-prefix inference in [`chat_wire_for`].
pub fn config_model_provider_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let provider = value.get("model")?.get("provider")?.as_str()?.trim();
    (!provider.is_empty()).then(|| provider.to_owned())
}

/// `terminal.backend` from one home's `config.yaml` (trimmed,
/// non-empty; `local` when unset/invalid — the only backend
/// this build's terminal tool registers for).
pub fn config_terminal_backend_at(home: &Path) -> String {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    value
        .and_then(|v| {
            v.get("terminal")?
                .get("backend")?
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "local".to_owned())
}

/// Canonical reasoning-effort words (upstream `VALID_REASONING_EFFORTS`
/// plus `none`); unknown config values read as unset.
pub const VALID_REASONING_EFFORTS: &[&str] = &[
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

pub fn config_reasoning_effort_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    match value.get("agent")?.get("reasoning_effort")? {
        serde_json::Value::Bool(false) => Some("none".to_owned()),
        serde_json::Value::String(s) => {
            let word = s.trim().to_lowercase();
            VALID_REASONING_EFFORTS
                .contains(&word.as_str())
                .then_some(word)
        }
        _ => None,
    }
}

pub fn config_service_tier_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let tier = value.get("agent")?.get("service_tier")?.as_str()?.trim();
    matches!(tier, "priority" | "ultrafast").then(|| tier.to_owned())
}

/// Load the profile's own `.env` into process env for keys that are
/// not already set, mirroring Python's startup dotenv loading. This
/// is the default-value layer for terminal launches: a key or model
/// recorded in `~/.hermes-rs/.env` (or the active profile's `.env`)
/// applies without exporting anything in the shell. Explicit shell
/// environment always wins; a missing or malformed file is ignored.
pub fn load_profile_dotenv(profile_home: &std::path::Path) {
    let Ok(text) = std::fs::read_to_string(profile_home.join(".env")) else {
        return;
    };
    let Ok(vars) = hermes_config::parse_dotenv_layer(&text) else {
        return;
    };
    for (key, value) in vars {
        if std::env::var_os(&key).is_none() {
            unsafe {
                std::env::set_var(key, value);
            }
        }
    }
}

/// `model.default` (or string-form `model`) from one home's
/// `config.yaml`; `provider/model` kept whole unless the provider
/// is OpenAI (the only wire this binary speaks).
pub fn config_model_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let model = value.get("model")?;
    match model {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        serde_json::Value::Object(map) => {
            let default = map.get("default")?.as_str()?.trim();
            if default.is_empty() {
                return None;
            }
            match map
                .get("provider")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
            {
                Some(provider) if !provider.is_empty() && provider != "openai" => {
                    Some(format!("{provider}/{default}"))
                }
                _ => Some(default.to_owned()),
            }
        }
        _ => None,
    }
}

/// Chat model resolution: `HERMES_LLM_MODEL` env, then the Rust
/// profile's `config.yaml`, then (only when diverted from the
/// Python-live home) that home's `config.yaml`, then the built-in
/// default.
pub fn resolve_chat_model(profile_home: &Path, python_root: Option<&Path>) -> String {
    if let Ok(m) = std::env::var("HERMES_LLM_MODEL") {
        let m = m.trim().to_owned();
        if !m.is_empty() {
            return m;
        }
    }
    if let Some(m) = config_model_at(profile_home) {
        return m;
    }
    if let Some(root) = python_root
        && let Some(m) = config_model_at(root)
    {
        return m;
    }
    "gpt-4o-mini".to_owned()
}

/// Default OpenAI-chat endpoint for judge transports.
pub const JUDGE_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
/// Default Anthropic Messages endpoint for judge transports
/// (the transport appends `/messages`).
pub const JUDGE_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";
/// Default Codex Responses endpoint for judge transports (the
/// transport appends `/responses`).
pub const JUDGE_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";
/// Anthropic judge key env order (upstream anthropic provider
/// profile `env_vars`).
pub const JUDGE_ANTHROPIC_KEY_ENVS: [&str; 3] = [
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
];
/// OpenAI judge key env order (existing chat resolution).
pub const JUDGE_OPENAI_KEY_ENVS: [&str; 2] = ["OPENAI_API_KEY", "HERMES_LLM_API_KEY"];

/// Wire a judge provider name routes to. `auto`/empty infers from
/// the resolved judge model (aux model else chat model): a
/// `claude*` bare name or `anthropic/` prefix routes Anthropic,
/// everything else OpenAI chat. Codex is never inferred (`gpt-*`
/// names overlap the chat wire). Unknown providers route nowhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeWire {
    OpenAi,
    Anthropic,
    Codex,
}

impl JudgeWire {
    pub fn label(self) -> &'static str {
        match self {
            JudgeWire::OpenAi => "openai",
            JudgeWire::Anthropic => "anthropic",
            JudgeWire::Codex => "openai-codex",
        }
    }
}

pub fn judge_wire_for(provider: &str, resolved_model: &str) -> Option<JudgeWire> {
    match provider.trim().to_lowercase().as_str() {
        "anthropic" | "claude" => Some(JudgeWire::Anthropic),
        "openai-codex" | "codex" => Some(JudgeWire::Codex),
        "openai" => Some(JudgeWire::OpenAi),
        "" | "auto" => {
            let lower = resolved_model.to_lowercase();
            let bare = lower.rsplit('/').next().unwrap_or(&lower);
            if lower.starts_with("anthropic/") || bare.starts_with("claude") {
                Some(JudgeWire::Anthropic)
            } else {
                Some(JudgeWire::OpenAi)
            }
        }
        _ => None,
    }
}

/// Chat wire inference from the model name alone (no configured
/// provider): `anthropic/` prefix or bare `claude*` routes
/// Anthropic, `openai-codex/` or `codex/` prefix routes Codex,
/// everything else (including the default `gpt-4o-mini`) stays on
/// the OpenAI chat wire byte-identically.
pub fn chat_wire_for_model(model: &str) -> JudgeWire {
    let lower = model.to_lowercase();
    let bare = lower.rsplit('/').next().unwrap_or(&lower);
    if lower.starts_with("anthropic/") || bare.starts_with("claude") {
        JudgeWire::Anthropic
    } else if lower.starts_with("openai-codex/") || lower.starts_with("codex/") {
        JudgeWire::Codex
    } else {
        JudgeWire::OpenAi
    }
}

/// Chat provider routing: an explicit `model.provider` config
/// value wins (named providers reuse [`judge_wire_for`]
/// semantics); `auto` and the no-config case infer from the model
/// prefix via [`chat_wire_for_model`] (which, unlike the judge
/// helper, can infer Codex). An unknown named provider is an
/// error — fail-closed, never a silent OpenAI fallback. The
/// error names the provider only (provider names are not
/// credentials).
pub fn chat_wire_for(configured_provider: Option<&str>, model: &str) -> Result<JudgeWire, String> {
    let Some(provider) = configured_provider.map(str::trim).filter(|p| !p.is_empty()) else {
        return Ok(chat_wire_for_model(model));
    };
    match provider.to_lowercase().as_str() {
        "anthropic" | "claude" => Ok(JudgeWire::Anthropic),
        "openai-codex" | "codex" => Ok(JudgeWire::Codex),
        "openai" => Ok(JudgeWire::OpenAi),
        "auto" => Ok(chat_wire_for_model(model)),
        other => Err(format!(
            "chat provider '{other}' is not available in this build \
             (supported: openai, anthropic, openai-codex)"
        )),
    }
}

pub fn judge_env_key(envs: &[&str]) -> Option<String> {
    envs.iter()
        .find_map(|name| std::env::var(name).ok())
        .filter(|k| !k.trim().is_empty())
}

/// Codex judge key: the profile's own `auth.json`
/// `providers.openai-codex` OAuth access token (the codex provider
/// profile declares no env vars). Absent or unreadable means no
/// judge — never a fake credential, and no refresh dance here.
pub fn codex_oauth_key(profile_home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(profile_home.join("auth.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let state = value.get("providers")?.get("openai-codex")?;
    for object in [state.get("tokens"), Some(state)].into_iter().flatten() {
        for field in ["access_token", "accessToken", "api_key"] {
            if let Some(token) = object
                .get(field)
                .and_then(serde_json::Value::as_str)
                .filter(|k| !k.trim().is_empty())
            {
                return Some(token.to_owned());
            }
        }
    }
    None
}

/// Judge key resolution: the aux `api_key` first (any wire), then
/// the wire's env order (names only ever surface in warnings), or
/// for Codex the profile `auth.json` OAuth token.
pub fn resolve_judge_key(wire: JudgeWire, aux_key: &str, profile_home: &Path) -> Option<String> {
    if !aux_key.trim().is_empty() {
        return Some(aux_key.trim().to_owned());
    }
    match wire {
        JudgeWire::OpenAi => judge_env_key(&JUDGE_OPENAI_KEY_ENVS),
        JudgeWire::Anthropic => judge_env_key(&JUDGE_ANTHROPIC_KEY_ENVS),
        JudgeWire::Codex => codex_oauth_key(profile_home),
    }
}

/// Judge base URL: aux `base_url` always wins. The chat
/// `HERMES_LLM_BASE_URL` / `model.base_url` fallthroughs apply
/// only to the OpenAI wire (existing semantics); Anthropic/Codex
/// fall back to their provider defaults so a chat endpoint can
/// never poison those wires.
pub fn resolve_judge_base(wire: JudgeWire, aux_base: &str, profile_home: &Path) -> String {
    if !aux_base.trim().is_empty() {
        return aux_base.trim().to_owned();
    }
    match wire {
        JudgeWire::OpenAi => std::env::var("HERMES_LLM_BASE_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| config_base_url_at(profile_home))
            .unwrap_or_else(|| JUDGE_OPENAI_BASE_URL.to_owned()),
        JudgeWire::Anthropic => JUDGE_ANTHROPIC_BASE_URL.to_owned(),
        JudgeWire::Codex => JUDGE_CODEX_BASE_URL.to_owned(),
    }
}

pub fn make_judge_transport(
    wire: JudgeWire,
    base_url: String,
    key: String,
    model: &str,
    profile_home: &Path,
) -> Arc<dyn Transport> {
    match wire {
        JudgeWire::OpenAi => Arc::new(OpenAiChatTransport::new(OpenAiChatConfig::new(
            base_url,
            Some(key.into()),
            Some(model.to_owned()),
        ))),
        JudgeWire::Anthropic => Arc::new(AnthropicTransport::new(AnthropicConfig::new(
            base_url,
            Some(key.into()),
            Some(model.to_owned()),
        ))),
        // Codex wires carry the single-refresh wrapper so an
        // expired OAuth access token self-heals once per process
        // transport (see `CodexRefreshingTransport`); the wrapper
        // needs the profile home to persist refreshed tokens.
        JudgeWire::Codex => {
            let inner: Arc<dyn Transport> = Arc::new(CodexTransport::new(CodexConfig::new(
                base_url.clone(),
                Some(key.clone().into()),
                Some(model.to_owned()),
            )));
            Arc::new(CodexRefreshingTransport::new(
                inner,
                profile_home.to_path_buf(),
                key,
                base_url,
                model.to_owned(),
            ))
        }
    }
}

/// Codex OAuth client id (mirrors `hermes-daemon`'s private
/// `CODEX_CLIENT_ID`, `dashboard_api_oauth.rs`).
pub const CODEX_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
/// Codex OAuth token endpoint (mirrors `hermes-daemon`'s private
/// `CODEX_TOKEN_URL`).
pub const CODEX_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
/// Refresh-ahead skew for Codex access tokens: a JWT expiring
/// within this many seconds counts as expiring (upstream
/// `_codex_access_token_is_expiring` skew shape).
pub const CODEX_REFRESH_SKEW_SECS: i64 = 60;
/// Pool-entry status fields reset on a fresh Codex token sync
/// (mirrors `hermes-daemon`'s `POOL_STATUS_FIELDS`).
pub const CODEX_POOL_STATUS_FIELDS: [&str; 7] = [
    "last_status",
    "last_status_at",
    "last_error_code",
    "last_error_reason",
    "last_error_message",
    "last_error_reset_at",
    "status_cleared_at",
];

/// Unix seconds now.
pub fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) from unix seconds —
/// local mirror of `hermes-daemon`'s `iso_from_unix` (this crate
/// cannot depend on the daemon; see the module doc).
pub fn iso_from_unix_local(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let tod = secs % 86_400;
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Hand-rolled base64url decoder (padding optional). `None` on an
/// invalid character or impossible length (`len % 4 == 1`).
pub fn base64url_decode(input: &str) -> Option<Vec<u8>> {
    fn value_of(byte: u8) -> Option<u32> {
        match byte {
            b'A'..=b'Z' => Some((byte - b'A') as u32),
            b'a'..=b'z' => Some((byte - b'a' + 26) as u32),
            b'0'..=b'9' => Some((byte - b'0' + 52) as u32),
            b'-' => Some(62),
            b'_' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| *b != b'=').collect();
    if bytes.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4 + 3);
    let mut acc: u32 = 0;
    let mut nbits: u32 = 0;
    for byte in bytes {
        acc = (acc << 6) | value_of(byte)?;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
        }
    }
    Some(out)
}

/// Whether a Codex access-token JWT expires at or before
/// `now_unix + skew_secs` (upstream `_codex_access_token_is_expiring`).
/// Unparseable tokens (non-JWT, no numeric `exp`) read as *not*
/// expiring — the pre-flight check only ever accelerates a refresh
/// the 401 path would attempt anyway.
pub fn codex_jwt_expiring(token: &str, skew_secs: i64, now_unix: i64) -> bool {
    let Some(payload) = token.split('.').nth(1) else {
        return false;
    };
    let Some(bytes) = base64url_decode(payload) else {
        return false;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return false;
    };
    let Some(exp) = value.get("exp").and_then(serde_json::Value::as_f64) else {
        return false;
    };
    exp <= (now_unix + skew_secs) as f64
}

/// Refresh token from the profile's own `auth.json`
/// `providers.openai-codex` state — top-level or nested under
/// `tokens` (the daemon's `state_refresh_token` shape).
pub fn read_codex_refresh_token(profile_home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(profile_home.join("auth.json")).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let state = value.get("providers")?.get("openai-codex")?;
    fn pick(o: &serde_json::Value) -> Option<String> {
        ["refresh_token", "refreshToken"]
            .iter()
            .find_map(|f| o.get(*f).and_then(serde_json::Value::as_str))
            .filter(|t| !t.trim().is_empty())
            .map(str::to_owned)
    }
    pick(state).or_else(|| state.get("tokens").and_then(pick))
}

/// Persist refreshed Codex tokens to the profile's `auth.json`,
/// mirroring the daemon's `save_codex_tokens` exactly (singleton
/// state plus credential-pool sync: the `device_code` entry
/// always follows; a `manual:device_code` entry follows only when
/// it previously aliased the singleton token). Atomic
/// tmp-file-plus-rename, same filename shape.
pub fn persist_codex_tokens(
    profile_home: &Path,
    access_token: &str,
    refresh_token: &str,
) -> std::io::Result<()> {
    use serde_json::{Map, Value, json};
    let last_refresh = iso_from_unix_local(now_unix_secs().max(0) as u64);
    let mut store: Value = std::fs::read_to_string(profile_home.join("auth.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| json!({ "version": 1, "providers": {}, "credential_pool": {} }));
    let mut state = store
        .get("providers")
        .and_then(|p| p.get("openai-codex"))
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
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
    store
        .as_object_mut()
        .expect("store object ensured")
        .entry("providers".to_owned())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .expect("providers object ensured")
        .insert("openai-codex".to_owned(), state);
    store["active_provider"] = Value::String("openai-codex".to_owned());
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
                for field in CODEX_POOL_STATUS_FIELDS {
                    entry[field] = Value::Null;
                }
            }
        }
    }
    std::fs::create_dir_all(profile_home)?;
    let tmp = profile_home.join(format!(".auth.json.tmp.{}", std::process::id()));
    let text = serde_json::to_string_pretty(&store).unwrap_or_else(|_| "{}".to_owned());
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, profile_home.join("auth.json"))
}

/// One Codex refresh attempt end to end: read the stored refresh
/// token, exchange it at the token endpoint, persist the rotated
/// pair (keeping the old refresh token when the endpoint returns
/// none). Returns the new access token. Every failure is `None`
/// (fail-closed: callers surface the original error and never
/// fabricate a credential). Token values never appear in logs or
/// errors.
pub async fn refresh_codex_judge_key(profile_home: &Path) -> Option<String> {
    let old_refresh = read_codex_refresh_token(profile_home)?;
    let tokens =
        hermes_llm::post_codex_refresh_token(CODEX_TOKEN_URL, CODEX_CLIENT_ID, &old_refresh)
            .await?;
    let refresh = tokens.refresh_token.clone().unwrap_or(old_refresh);
    persist_codex_tokens(profile_home, &tokens.access_token, &refresh).ok()?;
    Some(tokens.access_token)
}

/// One-shot Codex refresh seam: produces the replacement access
/// token (already persisted), or `None` on any failure.
pub type CodexRefreshFuture = std::pin::Pin<Box<dyn Future<Output = Option<String>> + Send>>;
pub type CodexRefreshFn = Arc<dyn Fn() -> CodexRefreshFuture + Send + Sync>;
/// Rebuild seam for [`CodexRefreshingTransport`]: fresh inner
/// transport for `(base_url, access_token, model)`.
pub type CodexRebuildFn = Arc<dyn Fn(&str, &str, &str) -> Arc<dyn Transport> + Send + Sync>;

/// Whether a transport error is a Codex auth rejection worth one
/// refresh-and-retry: the wire formats provider errors as
/// `HTTP {status}: {detail}` (`codex.rs`), so only a leading
/// `HTTP 401` counts (bounded so `HTTP 4010`-shaped text cannot
/// false-positive).
pub fn is_codex_auth_failure(error: &TransportError) -> bool {
    let TransportError::Provider(message) = error else {
        return false;
    };
    let Some(rest) = message.strip_prefix("HTTP 401") else {
        return false;
    };
    rest.is_empty() || rest.starts_with(' ') || rest.starts_with(':')
}

/// Counting observer for the stream-retry guard: a stream that
/// already delivered events is never replayed after a refresh.
struct CountingObserver<'a> {
    inner: Option<&'a dyn EventObserver>,
    delivered: Arc<std::sync::atomic::AtomicUsize>,
}

impl EventObserver for CountingObserver<'_> {
    fn on_event(&self, event: &NormalizedEvent) {
        self.delivered
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if let Some(observe) = self.inner {
            observe.on_event(event);
        }
    }
}

/// Codex transport wrapper with a single refresh attempt: when
/// the access-token JWT is expiring (pre-flight) or the provider
/// answers HTTP 401, refresh once via [`refresh_codex_judge_key`],
/// rebuild the inner transport with the new token, and retry the
/// one request. Any refresh failure surfaces the original error
/// (fail-closed — judges escalate/record, chat errors loudly;
/// never a fabricated credential or reply). The attempt latch is
/// per wrapper instance: later requests never refresh again.
pub struct CodexRefreshingTransport {
    inner: std::sync::Mutex<Arc<dyn Transport>>,
    /// Current access token (never logged; `Debug` is not derived).
    access_token: std::sync::Mutex<String>,
    base_url: String,
    model: String,
    refresh: CodexRefreshFn,
    /// Rebuild the inner wire transport with a refreshed key
    /// (production: a fresh `CodexTransport`; tests: the fake).
    rebuild: CodexRebuildFn,
    attempted: std::sync::atomic::AtomicBool,
}

impl CodexRefreshingTransport {
    fn new(
        inner: Arc<dyn Transport>,
        profile_home: PathBuf,
        access_token: String,
        base_url: String,
        model: String,
    ) -> Self {
        let refresh: CodexRefreshFn = Arc::new(move || {
            let home = profile_home.clone();
            Box::pin(async move { refresh_codex_judge_key(&home).await })
        });
        CodexRefreshingTransport {
            inner: std::sync::Mutex::new(inner),
            access_token: std::sync::Mutex::new(access_token),
            base_url,
            model,
            refresh,
            rebuild: Arc::new(|base_url, key, model| {
                Arc::new(CodexTransport::new(CodexConfig::new(
                    base_url.to_owned(),
                    Some(key.to_owned().into()),
                    Some(model.to_owned()),
                ))) as Arc<dyn Transport>
            }),
            attempted: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Constructor with injected refresh/rebuild seams (mirrors
    /// `CuratorTransport::new`'s fake-judge injection); public so
    /// downstream test suites can drive the refresh path.
    pub fn with_refresh_fn(
        inner: Arc<dyn Transport>,
        access_token: String,
        base_url: String,
        model: String,
        refresh: CodexRefreshFn,
        rebuild: CodexRebuildFn,
    ) -> Self {
        CodexRefreshingTransport {
            inner: std::sync::Mutex::new(inner),
            access_token: std::sync::Mutex::new(access_token),
            base_url,
            model,
            refresh,
            rebuild,
            attempted: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn current(&self) -> Arc<dyn Transport> {
        self.inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    /// Spend the single attempt: refresh, persist (inside the
    /// refresh seam), rebuild the inner transport. `None` when
    /// the attempt was already spent or the refresh failed.
    async fn try_refresh_once(&self) -> Option<Arc<dyn Transport>> {
        if self
            .attempted
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return None;
        }
        let new_token = (self.refresh)().await?;
        *self
            .access_token
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = new_token.clone();
        let transport = (self.rebuild)(&self.base_url, &new_token, &self.model);
        *self
            .inner
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = transport.clone();
        Some(transport)
    }

    /// Refresh ahead when the current token JWT is expiring.
    async fn preflight(&self) {
        if self.attempted.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let expiring = {
            let token = self
                .access_token
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            codex_jwt_expiring(&token, CODEX_REFRESH_SKEW_SECS, now_unix_secs())
        };
        if expiring {
            self.try_refresh_once().await;
        }
    }
}

#[async_trait::async_trait]
impl Transport for CodexRefreshingTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.preflight().await;
        match self.current().complete(req).await {
            Ok(response) => Ok(response),
            Err(error) if is_codex_auth_failure(&error) => match self.try_refresh_once().await {
                Some(transport) => transport.complete(req).await,
                None => Err(error),
            },
            Err(error) => Err(error),
        }
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.preflight().await;
        match self.current().stream(req).await {
            Ok(events) => Ok(events),
            Err(error) if is_codex_auth_failure(&error) => match self.try_refresh_once().await {
                Some(transport) => transport.stream(req).await,
                None => Err(error),
            },
            Err(error) => Err(error),
        }
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.preflight().await;
        let delivered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counting = CountingObserver {
            inner: observer,
            delivered: delivered.clone(),
        };
        let observed: Option<&dyn EventObserver> = observer.map(|_| &counting as _);
        match self.current().stream_observed(req, observed).await {
            Ok(events) => Ok(events),
            Err(error)
                if is_codex_auth_failure(&error)
                    && delivered.load(std::sync::atomic::Ordering::SeqCst) == 0 =>
            {
                match self.try_refresh_once().await {
                    Some(transport) => transport.stream_observed(req, observer).await,
                    None => Err(error),
                }
            }
            Err(error) => Err(error),
        }
    }
}

/// Real chat transport for the resolved provider wire when a
/// provider key is configured (from the shell environment or the
/// profile `.env` layering in `build_chat_context`; Codex reads
/// the profile `auth.json` OAuth token). Routing:
/// `model.provider` config wins, else model-prefix inference
/// (see [`chat_wire_for`]); key and base resolve per wire via
/// the judge helpers ([`resolve_judge_key`] /
/// [`resolve_judge_base`]), so the default OpenAI models keep
/// byte-identical requests. Without a key — or for an unknown
/// configured provider — the turn fails loudly naming only
/// env-var/file names, never values: no fake replies.
pub fn make_transport(model: &str, profile_home: &Path) -> Result<Arc<dyn Transport>, String> {
    let configured = config_model_provider_at(profile_home);
    let wire = chat_wire_for(configured.as_deref(), model)?;
    let key = match wire {
        JudgeWire::OpenAi => resolve_judge_key(wire, "", profile_home).ok_or_else(|| {
            format!(
                "no LLM API key configured: set OPENAI_API_KEY (or HERMES_LLM_API_KEY) \
                 in {} or your shell environment to chat with model {model}",
                profile_home.join(".env").display()
            )
        })?,
        JudgeWire::Anthropic => resolve_judge_key(wire, "", profile_home).ok_or_else(|| {
            format!(
                "no Anthropic API key configured: set ANTHROPIC_API_KEY \
                 (or ANTHROPIC_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) in {} \
                 or your shell environment to chat with model {model}",
                profile_home.join(".env").display()
            )
        })?,
        JudgeWire::Codex => codex_oauth_key(profile_home).ok_or_else(|| {
            format!(
                "no Codex OAuth token configured: sign in so {} holds \
                 providers.openai-codex tokens to chat with model {model}",
                profile_home.join("auth.json").display()
            )
        })?,
    };
    // Chat endpoint: the Anthropic wire honors the configured
    // `model.base_url` (a self-hosted/proxied Anthropic-compatible
    // endpoint must be reachable), passed as the aux base so the
    // judge anti-poison rule stays intact for judge wires. The
    // OpenAI chain keeps its env-over-config precedence and the
    // Codex endpoint stays fixed upstream.
    let aux_base = match wire {
        JudgeWire::Anthropic => config_base_url_at(profile_home).unwrap_or_default(),
        _ => String::new(),
    };
    let base_url = resolve_judge_base(wire, &aux_base, profile_home);
    Ok(make_judge_transport(
        wire,
        base_url,
        key,
        model,
        profile_home,
    ))
}

/// Whether a `terminal.backend` value permits registering the
/// terminal tool (local only; set `HERMES_NO_TERMINAL_TOOL=1`
/// to omit it regardless).
pub fn terminal_tool_allowed(backend: &str) -> bool {
    backend.trim().eq_ignore_ascii_case("local")
}

/// Cap on preloaded skill body characters per skill, mirroring the
/// `skill_view` tool's cap so a run prompt cannot be flooded.
pub const MAX_CRON_SKILL_CHARS: usize = 200_000;

/// Assemble a cron run's prompt (upstream
/// `cron/scheduler_prompt.py` `_build_job_prompt` reduced): every
/// skill on the job is loaded in full, in order, as a stable prefix,
/// then the job payload, then a transient `## Run Context` extra
/// prompt when given. An unknown/unreadable skill is a hard error
/// BEFORE any claim on manual surfaces (the user can fix it with
/// edit); nothing is run and nothing changes.
pub fn assemble_cron_prompt(
    job: &hermes_cron::Job,
    skills_roots: &[PathBuf],
    extra_prompt: Option<&str>,
) -> Result<String, String> {
    let mut parts: Vec<String> = Vec::new();
    for name in &job.skills {
        let path = hermes_tools::skill_file_for(skills_roots, name).ok_or_else(|| {
            format!("unknown skill '{name}' (not found in the configured skills directories)")
        })?;
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read skill '{name}' ({}): {e}", path.display()))?;
        let body = if text.chars().count() > MAX_CRON_SKILL_CHARS {
            let head: String = text.chars().take(MAX_CRON_SKILL_CHARS).collect();
            format!("{head}\n…(truncated)")
        } else {
            text
        };
        parts.push(format!("## Preloaded skill: {name}\n\n{body}"));
    }
    if !job.payload.is_empty() {
        parts.push(job.payload.clone());
    }
    if let Some(extra) = extra_prompt
        && !extra.trim().is_empty()
    {
        parts.push(format!("## Run Context\n{extra}"));
    }
    Ok(parts.join("\n\n"))
}

/// One-time stderr notice when a non-local terminal backend keeps
/// the terminal tool out of a registry (fail closed, never silent).
static TERMINAL_BACKEND_NOTICE: std::sync::Once = std::sync::Once::new();

/// The core turn registry shared by the CLI and the daemon cron
/// ticker: real file tools, search, and skill view, plus the
/// terminal tool when the profile backend allows it (local only;
/// `HERMES_NO_TERMINAL_TOOL=1` omits it, mirroring the CLI). The
/// CLI layers its `memory` and `cronjob_manage` tools on top of
/// this builder; unattended cron turns deliberately do not get
/// `cronjob_manage` (a scheduled job must not silently schedule
/// more unattended work through the daemon gate).
pub fn build_core_tool_registry(
    skills_roots: &[PathBuf],
    profile_home: &Path,
) -> Result<Arc<HermesToolRegistry>, String> {
    let registry = Arc::new(HermesToolRegistry::new());
    registry.register_file_read().map_err(|e| e.to_string())?;
    registry.register_file_tools().map_err(|e| e.to_string())?;
    registry
        .register_search_files()
        .map_err(|e| e.to_string())?;
    registry
        .register_skill_view(skills_roots.to_vec())
        .map_err(|e| e.to_string())?;
    registry
        .register_skills_list(skills_roots.to_vec())
        .map_err(|e| e.to_string())?;
    registry
        .register_skill_manage(
            skills_roots.to_vec(),
            profile_home.to_path_buf(),
            Some(Arc::new(hermes_security::RegexSecretScanner::new())),
        )
        .map_err(|e| e.to_string())?;
    let backend = config_terminal_backend_at(profile_home);
    if std::env::var("HERMES_NO_TERMINAL_TOOL").as_deref() != Ok("1") {
        if terminal_tool_allowed(&backend) {
            registry.register_terminal().map_err(|e| e.to_string())?;
        } else {
            TERMINAL_BACKEND_NOTICE.call_once(|| {
                eprintln!(
                    "notice: terminal.backend is '{backend}', not 'local'; the terminal tool is not registered in this build (fail closed)."
                );
            });
        }
    }
    Ok(registry)
}

/// BLOCKED envelope returned for a gated-out tool call (same
/// shape as the CLI approval gate's `blocked_envelope`).
fn blocked_envelope(message: String) -> serde_json::Value {
    serde_json::json!({
        "error": message,
        "content": message,
        "is_error": true,
    })
}

/// Basenames of protected instruction files an unattended turn
/// may never write (mirrors the CLI gate's protected set): these
/// files steer future agent behavior, so a cron turn writing one
/// without a human in the loop is denied outright.
const PROTECTED_WRITE_BASENAMES: [&str; 4] = ["agents.md", "claude.md", "soul.md", ".cursorrules"];

/// Unattended tool gate for cron turns: a deny-prompt decorator
/// over `hermes-security` classification. `terminal` calls are
/// classified per dispatch — hardline floors and policy denies
/// block, safe commands dispatch, and anything that would prompt
/// a human is denied (there is no human). `write_file`/`patch`
/// calls targeting protected instruction files are denied.
/// Every other tool delegates untouched. This is the daemon-grade
/// subset of the CLI's full interactive gate; the CLI keeps its
/// richer gate for attended surfaces.
pub struct DenyPromptRegistry {
    inner: Arc<dyn ToolRegistry>,
    /// Tool calls that reached this gate (all names).
    attempted: std::sync::atomic::AtomicUsize,
    /// Calls this gate blocked (terminal policy + protected writes).
    blocked: std::sync::atomic::AtomicUsize,
}

impl DenyPromptRegistry {
    pub fn new(inner: Arc<dyn ToolRegistry>) -> Self {
        Self {
            inner,
            attempted: std::sync::atomic::AtomicUsize::new(0),
            blocked: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Tool calls that reached this gate this run.
    pub fn attempted(&self) -> usize {
        self.attempted.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Calls this gate blocked this run.
    pub fn blocked(&self) -> usize {
        self.blocked.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Upstream `refused_turn_error` verdict: every tool call in
    /// the run was refused before it ran, so no work was done.
    pub fn all_refused_error(&self) -> Option<String> {
        let attempted = self.attempted();
        if attempted > 0 && self.blocked() == attempted {
            Some(
                "Every tool call in this run was refused before it ran \
                 (by a plugin, guardrail, scope, terminal guard or approval policy); no work was done."
                    .to_owned(),
            )
        } else {
            None
        }
    }

    fn gate_terminal(&self, command: &str) -> Option<serde_json::Value> {
        let policy = hermes_security::ApprovalPolicy {
            unattended: true,
            sudo_password_configured: std::env::var_os("SUDO_PASSWORD")
                .is_some_and(|v| !v.is_empty()),
            ..Default::default()
        };
        let assessment = hermes_security::classify_command(command);
        match hermes_security::decide(command, &assessment, &policy) {
            hermes_security::ApprovalDecision::Allow => None,
            hermes_security::ApprovalDecision::Deny => {
                let reasons = assessment.reasons.join("; ");
                if reasons.is_empty() {
                    Some(blocked_envelope(
                        "BLOCKED: command denied by approval policy. The command was not run."
                            .to_owned(),
                    ))
                } else {
                    Some(blocked_envelope(format!(
                        "BLOCKED: command denied by approval policy ({reasons}). The command was not run."
                    )))
                }
            }
            hermes_security::ApprovalDecision::Ask => Some(blocked_envelope(
                "BLOCKED: unattended cron turns cannot prompt for approval; denied by default. \
                 The command was not run."
                    .to_owned(),
            )),
        }
    }

    fn gate_write(&self, call: &ToolCall) -> Option<serde_json::Value> {
        let path_arg = call
            .arguments
            .get("path")
            .and_then(serde_json::Value::as_str)
            .filter(|p| !p.trim().is_empty())?;
        let base = Path::new(path_arg)
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        if PROTECTED_WRITE_BASENAMES.contains(&base.as_str()) {
            return Some(blocked_envelope(format!(
                "BLOCKED: unattended cron turns may not write protected agent-instruction file '{base}'. The write was not made."
            )));
        }
        None
    }
}

#[async_trait::async_trait]
impl ToolRegistry for DenyPromptRegistry {
    fn register(&self, spec: hermes_contracts::ToolSpec) -> hermes_contracts::ContractsResult<()> {
        self.inner.register(spec)
    }

    fn list(&self) -> Vec<hermes_contracts::ToolSpec> {
        self.inner.list()
    }

    fn describe(&self, name: &str) -> Option<hermes_contracts::ToolSpec> {
        self.inner.describe(name)
    }

    async fn dispatch(
        &self,
        call: ToolCall,
    ) -> hermes_contracts::ContractsResult<serde_json::Value> {
        self.attempted
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if call.name == hermes_tools::TERMINAL_NAME
            && let Some(command) = call
                .arguments
                .get("command")
                .and_then(serde_json::Value::as_str)
                .filter(|c| !c.trim().is_empty())
            && let Some(blocked) = self.gate_terminal(command)
        {
            self.blocked
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return Ok(blocked);
        }
        // execute_code is not registered on daemon turns today, but
        // if a caller layers it under this gate its Python source
        // gets the same unattended classification as a terminal
        // command (fail closed on anything that would prompt).
        if call.name == hermes_tools::EXECUTE_CODE_NAME
            && let Some(code) = call
                .arguments
                .get("code")
                .and_then(serde_json::Value::as_str)
                .filter(|c| !c.trim().is_empty())
            && let Some(blocked) = self.gate_terminal(code)
        {
            self.blocked
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return Ok(blocked);
        }
        if matches!(
            call.name.as_str(),
            hermes_tools::WRITE_FILE_NAME | hermes_tools::PATCH_NAME
        ) && let Some(blocked) = self.gate_write(&call)
        {
            self.blocked
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            return Ok(blocked);
        }
        self.inner.dispatch(call).await
    }
}

/// SOUL.md identity cap for seeded cron sessions (mirrors the
/// CLI chat seeding cap so a huge identity file cannot flood
/// the prompt).
const SOUL_IDENTITY_CHAR_LIMIT: usize = 4000;

/// Profile preflight for the cron ticker: resolve the chat model
/// and prove a transport can be built (provider key present)
/// without touching any database or the network. Missing keys
/// error here so the ticker can skip the profile tick without
/// burning attempts; the error names env vars/files only.
pub fn cron_preflight(profile_home: &Path, python_root: Option<&Path>) -> Result<(), String> {
    load_profile_dotenv(profile_home);
    if let Some(root) = python_root {
        load_profile_dotenv(root);
    }
    let model = resolve_chat_model(profile_home, python_root);
    make_transport(&model, profile_home).map(|_| ())
}

/// Skills index text for the seeded system prompt (profile root
/// first), mirroring the CLI chat seeding. Empty when nothing is
/// installed or discovery fails — the turn still runs.
fn build_skills_index(skills_roots: &[PathBuf], profile_home: &Path) -> String {
    use hermes_skills::{RootTier, SkillRoot, SkillsManager};
    if skills_roots.is_empty() {
        return String::new();
    }
    let roots: Vec<SkillRoot> = skills_roots
        .iter()
        .enumerate()
        .map(|(index, path)| {
            SkillRoot::new(
                path.clone(),
                if index == 0 {
                    RootTier::Profile
                } else {
                    RootTier::Bundled
                },
            )
        })
        .collect();
    let bundles_dir = skills_roots
        .get(1)
        .and_then(|path| path.parent())
        .map(|parent| parent.join("bundles"))
        .unwrap_or_else(|| profile_home.join("bundles"));
    let Ok((manager, _report)) = SkillsManager::discover(&roots, &bundles_dir, None, None) else {
        return String::new();
    };
    let entries = manager.entries();
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from("## Skills\n<available_skills>\n");
    for entry in entries {
        let desc: String = entry
            .description
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let desc: String = desc.chars().take(200).collect();
        out.push_str(&format!("  - {}: {}\n", entry.name, desc.trim_end()));
    }
    out.push_str("</available_skills>");
    out
}

fn load_seed_memory_facts(
    profile_home: &Path,
    target: hermes_context::MemoryTarget,
) -> Vec<String> {
    match hermes_context::load_profile_memory_facts(profile_home, target) {
        Ok(facts) => facts,
        Err(err) => {
            eprintln!(
                "note: could not read {} ({}); seeding without it",
                profile_home
                    .join("memories")
                    .join(target.file_name())
                    .display(),
                err
            );
            Vec::new()
        }
    }
}

/// `Weekday, Month DD, YYYY` for today (UTC), the pre-formatted
/// conversation-start date the system assembler expects.
fn utc_today_string() -> String {
    const WEEKDAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let secs = now_unix_secs().max(0) as u64;
    let days = (secs / 86_400) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    let weekday = WEEKDAYS[((days + 4) % 7) as usize];
    format!(
        "{weekday}, {} {day:02}, {year}",
        MONTHS[(month - 1) as usize]
    )
}

/// Seed the system row on a fresh unattended session (same facts
/// the CLI chat path seeds: identity, memory gates, skills index,
/// tool names). No-op once any message exists.
#[allow(clippy::too_many_arguments)]
async fn seed_cron_system_once(
    store: &hermes_store::StoreHolder,
    profile_home: &Path,
    profile_name: &str,
    model: &str,
    session_id: &str,
    skills_roots: &[PathBuf],
    tool_names: &[String],
    source: &str,
) -> Result<(), String> {
    use hermes_contracts::{
        AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionPort,
    };
    let sid = hermes_contracts::SessionId::new(session_id.to_owned());
    let needs_seed = match store.load_messages(&sid).await {
        Ok(messages) => messages.is_empty(),
        Err(_) => true,
    };
    if !needs_seed {
        return Ok(());
    }
    store
        .ensure_session(EnsureSessionRequest {
            session_id: sid.clone(),
            source: source.to_owned(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        })
        .await
        .map_err(|e| e.to_string())?;
    let identity: String = std::fs::read_to_string(profile_home.join("SOUL.md"))
        .map(|text| text.trim().chars().take(SOUL_IDENTITY_CHAR_LIMIT).collect())
        .unwrap_or_default();
    let memory_config = std::fs::read_to_string(profile_home.join("config.yaml"))
        .ok()
        .and_then(|text| hermes_yaml::parse_yaml_to_value(&text).ok())
        .and_then(|value| value.get("memory").cloned());
    let memory_enabled = memory_config
        .as_ref()
        .and_then(|m| m.get("memory_enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let user_profile_enabled = memory_config
        .as_ref()
        .and_then(|m| m.get("user_profile_enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let memory_char_limit = memory_config
        .as_ref()
        .and_then(|m| m.get("memory_char_limit"))
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n > 0)
        .map(|n| n as usize)
        .unwrap_or(hermes_context::DEFAULT_MEMORY_CHAR_LIMIT);
    let user_char_limit = memory_config
        .as_ref()
        .and_then(|m| m.get("user_char_limit"))
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n > 0)
        .map(|n| n as usize)
        .unwrap_or(hermes_context::DEFAULT_USER_CHAR_LIMIT);
    let facts = hermes_context::PromptFacts {
        identity,
        version: env!("CARGO_PKG_VERSION").to_owned(),
        home_display: profile_home.display().to_string(),
        profile_name: profile_name.to_owned(),
        date: utc_today_string(),
        model: model.to_owned(),
        session_id: session_id.to_owned(),
        skills_index_text: build_skills_index(skills_roots, profile_home),
        tool_names: tool_names.to_vec(),
        memory_enabled,
        user_profile_enabled,
        memory_facts: if memory_enabled {
            load_seed_memory_facts(profile_home, hermes_context::MemoryTarget::Memory)
        } else {
            Vec::new()
        },
        user_facts: if user_profile_enabled {
            load_seed_memory_facts(profile_home, hermes_context::MemoryTarget::User)
        } else {
            Vec::new()
        },
        memory_char_limit,
        user_char_limit,
        ..Default::default()
    };
    store
        .append_messages(AppendMessagesRequest {
            session_id: sid,
            messages: vec![MessageRecord {
                role: "system".to_owned(),
                content: Some(hermes_context::assemble_system_prompt(&facts)),
                tool_name: None,
                tool_calls: None,
                tool_call_id: None,
                timestamp: 0.0,
                message_uid: None,
            }],
        })
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Outcome of one unattended turn: the final text plus the
/// deny-prompt gate's tool evidence (calls attempted vs blocked
/// before dispatch). Callers with a completion protocol (the
/// kanban daemon worker) gate terminal booking on
/// [`Self::tools_dispatched`] — a bare text reply with no tool
/// ever dispatched is not evidence any work happened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnattendedTurnOutcome {
    pub text: String,
    /// Tool calls that reached the deny-prompt gate.
    pub tools_attempted: usize,
    /// Calls the gate blocked before dispatch.
    pub tools_blocked: usize,
}

impl UnattendedTurnOutcome {
    /// Calls the gate let through to the real registry (ran).
    pub fn tools_dispatched(&self) -> usize {
        self.tools_attempted.saturating_sub(self.tools_blocked)
    }
}

/// Run one real unattended cron turn and return the final text.
///
/// Order matters for failure honesty: profile `.env` layering,
/// model resolution, and transport construction (missing-key
/// refusal) all happen BEFORE any database is opened; the tool
/// registry is the shared core builder wrapped in the
/// deny-prompt gate; the session is seeded like a chat session
/// (source `cron`). The caller owns session naming
/// (`cron-{job}-{attempt}`), claiming, heartbeat, and settling.
pub async fn run_cron_turn(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
) -> Result<String, String> {
    run_unattended_turn(
        profile_home,
        profile_name,
        python_root,
        skills_roots,
        session_id,
        prompt,
        "cron",
    )
    .await
    .map(|outcome| outcome.text)
}

/// Run one real unattended turn under any session `source`
/// (`cron`, `kanban`, `goal`, `loop`, …) and return its text
/// plus tool evidence. Identical pipeline to [`run_cron_turn`];
/// the source only stamps the seeded session row.
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
) -> Result<UnattendedTurnOutcome, String> {
    load_profile_dotenv(profile_home);
    if let Some(root) = python_root {
        load_profile_dotenv(root);
    }
    let model = resolve_chat_model(profile_home, python_root);
    let transport = make_transport(&model, profile_home)?;
    let store = hermes_store::StoreHolder::open_own_db(&profile_home.join("state.db"))
        .map_err(|e| e.to_string())?;
    let core = build_core_tool_registry(skills_roots, profile_home)?;
    let tool_names: Vec<String> = core.list().iter().map(|s| s.name.clone()).collect();
    let gate = Arc::new(DenyPromptRegistry::new(core));
    let registry: Arc<dyn ToolRegistry> = gate.clone();
    seed_cron_system_once(
        &store,
        profile_home,
        profile_name,
        &model,
        session_id,
        skills_roots,
        &tool_names,
        source,
    )
    .await?;
    let mut config = crate::AgentConfig::new(model);
    config.source = source.to_owned();
    if let Some(max_turns) = config_max_turns_at(profile_home) {
        config.max_iterations = max_turns;
    }
    config.reasoning_effort = config_reasoning_effort_at(profile_home);
    config.service_tier = config_service_tier_at(profile_home);
    let agent = crate::Agent::new(transport, Arc::new(store), registry, config);
    let result = agent
        .run_conversation(
            &hermes_contracts::SessionId::new(session_id.to_owned()),
            prompt,
        )
        .await
        .map_err(|e| e.to_string())?;
    // A failed/interrupted turn carries its error detail in
    // `final_response` — surface it as Err so the caller settles
    // the attempt failed instead of delivering error text. When
    // every tool call was gate-refused, no work was done either
    // (upstream `refused_turn_error` parity).
    if let Some(error) = gate.all_refused_error() {
        return Err(error);
    }
    match result.final_response {
        Some(text) if !result.failed && !result.interrupted => Ok(UnattendedTurnOutcome {
            text,
            tools_attempted: gate.attempted(),
            tools_blocked: gate.blocked(),
        }),
        Some(text) => Err(text),
        None => Err(format!("turn ended: {}", result.turn_exit_reason)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_contracts::{ContractsResult, ToolSpec};
    use std::sync::Mutex as StdMutex;

    /// Inner registry double that records every dispatch it sees.
    struct RecordingRegistry {
        seen: Arc<StdMutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl ToolRegistry for RecordingRegistry {
        fn register(&self, _spec: ToolSpec) -> ContractsResult<()> {
            Ok(())
        }
        fn list(&self) -> Vec<ToolSpec> {
            Vec::new()
        }
        fn describe(&self, _name: &str) -> Option<ToolSpec> {
            None
        }
        async fn dispatch(&self, call: ToolCall) -> ContractsResult<serde_json::Value> {
            self.seen.lock().unwrap().push(call.name.clone());
            Ok(serde_json::json!({"ran": call.name}))
        }
    }

    fn gated() -> (DenyPromptRegistry, Arc<StdMutex<Vec<String>>>) {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let inner: Arc<dyn ToolRegistry> = Arc::new(RecordingRegistry { seen: seen.clone() });
        (DenyPromptRegistry::new(inner), seen)
    }

    fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            name: name.to_owned(),
            arguments,
        }
    }

    #[tokio::test]
    async fn deny_gate_allows_safe_terminal_and_delegates_other_tools() {
        let (gate, seen) = gated();
        let out = gate
            .dispatch(call("terminal", serde_json::json!({"command": "ls -la"})))
            .await
            .unwrap();
        assert_eq!(out["ran"], "terminal");
        let out = gate
            .dispatch(call("read_file", serde_json::json!({"path": "notes.md"})))
            .await
            .unwrap();
        assert_eq!(out["ran"], "read_file");
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": "notes.md", "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], "write_file");
        assert_eq!(seen.lock().unwrap().len(), 3, "all three dispatched");
    }

    #[tokio::test]
    async fn deny_gate_gates_execute_code_like_terminal() {
        let (gate, seen) = gated();
        // Safe code dispatches (inner spy records it).
        let out = gate
            .dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('hello')"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], hermes_tools::EXECUTE_CODE_NAME, "{out}");
        assert_eq!(gate.blocked(), 0);
        // Hardline code blocks before dispatch, counted as refused.
        let out = gate
            .dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "rm -rf /"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(
            out["content"].as_str().unwrap().contains("BLOCKED"),
            "{out}"
        );
        assert_eq!(seen.lock().unwrap().len(), 1, "only the safe call ran");
        assert_eq!(gate.blocked(), 1);
    }

    #[tokio::test]
    async fn deny_gate_blocks_hardline_and_prompt_class_without_dispatch() {
        let (gate, seen) = gated();
        for command in ["rm -rf /", "echo hi | sudo -S id"] {
            let out = gate
                .dispatch(call("terminal", serde_json::json!({"command": command})))
                .await
                .unwrap();
            assert_eq!(out["is_error"], true, "{command}: {out}");
            assert!(
                out["content"].as_str().unwrap().contains("BLOCKED"),
                "{command}: {out}"
            );
        }
        assert!(
            seen.lock().unwrap().is_empty(),
            "blocked calls never reach the inner registry"
        );
        assert_eq!(gate.attempted(), 2);
        assert_eq!(gate.blocked(), 2);
        let error = gate.all_refused_error().expect("all refused verdict");
        assert!(error.contains("refused before it ran"), "{error}");
    }

    #[tokio::test]
    async fn deny_gate_blocks_protected_writes_without_dispatch() {
        let (gate, seen) = gated();
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": "proj/SOUL.md", "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn core_registry_builds_with_skill_view() {
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = build_core_tool_registry(&[], dir.path()).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&"skill_view".to_owned()), "{names:?}");
        assert!(names.contains(&"skills_list".to_owned()), "{names:?}");
        assert!(names.contains(&"skill_manage".to_owned()), "{names:?}");
        assert!(!names.is_empty());
    }

    #[test]
    fn preflight_names_missing_openai_key_without_leaking_values() {
        // One sequential test owns these env vars for its scope.
        let keys = ["OPENAI_API_KEY", "HERMES_LLM_API_KEY", "HERMES_LLM_MODEL"];
        let saved: Vec<(String, Option<String>)> = keys
            .iter()
            .map(|k| ((*k).to_owned(), std::env::var(k).ok()))
            .collect();
        // SAFETY: this test solely owns these vars for its scope;
        // no other test in this binary reads them concurrently.
        unsafe {
            for k in keys {
                std::env::remove_var(k);
            }
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let err = cron_preflight(dir.path(), None).unwrap_err();
        assert!(err.contains("OPENAI_API_KEY"), "{err}");
        // With a key present (value never echoed), preflight passes.
        // SAFETY: same sole ownership as above.
        unsafe { std::env::set_var("OPENAI_API_KEY", "test-key-value-must-not-leak") };
        let ok = cron_preflight(dir.path(), None);
        assert!(ok.is_ok(), "preflight with key: {ok:?}");
        // SAFETY: same sole ownership as above.
        unsafe {
            std::env::remove_var("OPENAI_API_KEY");
            for (k, v) in saved {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    #[test]
    fn iso_local_matches_known_instants() {
        assert_eq!(iso_from_unix_local(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_from_unix_local(1_767_225_600), "2026-01-01T00:00:00Z");
        let today = utc_today_string();
        assert!(today.contains(", "), "{today}");
        assert!(
            today.ends_with(&iso_from_unix_local(now_unix_secs().max(0) as u64)[..4]),
            "{today}"
        );
    }
}
