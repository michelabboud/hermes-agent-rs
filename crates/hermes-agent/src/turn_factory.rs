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

/// `cron.catch_up_missed` from one home's `config.yaml` (nested
/// `cron:` map or flat dotted key; bool only). `None` = unset, so
/// callers keep the Python default (`true`); a per-job `catch_up`
/// override still wins over this global at claim time.
pub fn config_catch_up_missed_at(home: &Path) -> Option<bool> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    if let Some(flag) = value
        .get("cron")
        .and_then(|cron| cron.get("catch_up_missed"))
        .and_then(|v| v.as_bool())
    {
        return Some(flag);
    }
    value.get("cron.catch_up_missed").and_then(|v| v.as_bool())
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

/// Process-env keys the transport factory resolves. Only these are
/// captured into a [`ProcessEnvSnapshot`]: the daemon holds other
/// variables (tokens for unrelated surfaces) in the real process
/// env only, never copied into per-profile secret snapshots.
pub const TRANSPORT_ENV_KEYS: [&str; 7] = [
    "OPENAI_API_KEY",
    "HERMES_LLM_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "HERMES_LLM_BASE_URL",
    "HERMES_LLM_MODEL",
];

/// Real process environment, captured once. The daemon captures
/// this a single time at startup and shares the `Arc` across its
/// drivers, so a profile's `.env` values can never leak into (or
/// be shadowed by) another profile's resolution through mutated
/// process env. The CLI, a single-profile short-lived process,
/// captures once when it builds its chat context (or, on the
/// one-shot `doctor`/`model`/`setup` paths, at that call).
// No `Debug` on the snapshot types: derived formatting would
// print captured secret values.
#[derive(Clone, Default)]
pub struct ProcessEnvSnapshot {
    vars: std::collections::HashMap<String, String>,
}

impl ProcessEnvSnapshot {
    /// Capture the [`TRANSPORT_ENV_KEYS`] currently set in the
    /// process environment (UTF-8 values; a non-UTF-8 value reads
    /// as unset, exactly as `std::env::var` based resolution did).
    pub fn capture() -> Self {
        let vars = TRANSPORT_ENV_KEYS
            .iter()
            .filter_map(|key| std::env::var(key).ok().map(|v| ((*key).to_owned(), v)))
            .collect();
        Self { vars }
    }

    /// Snapshot from explicit pairs (daemon startup injection and
    /// tests that must not depend on the ambient process env).
    pub fn from_vars<I, K, V>(vars: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        Self {
            vars: vars
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
        }
    }

    /// Captured value for `key` (`Some("")` when set-but-empty: a
    /// set-but-empty shell value still blocks the `.env` layer,
    /// matching the old load-if-absent precedence byte-for-byte).
    pub fn get(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
    }
}

/// One profile's resolved secret view: the parse of its `.env`
/// (then, when diverted, the Python home's `.env` filling whatever
/// the profile file did not set), overlaid by the captured process
/// env snapshot (explicit shell environment always wins). This is
/// the old `load_profile_dotenv` layering — real env, then profile
/// file, then Python file — without ever mutating process env:
/// `set_var` from a multithreaded runtime is unsound on Unix, and
/// in the daemon (many profiles, one process) the first profile's
/// values would have won forever and could be sent to a later
/// profile's endpoint. Missing or malformed files contribute
/// nothing. Resolution reads only this struct (via `get`); nothing
/// here prints values.
#[derive(Clone, Default)]
pub struct ProfileSecrets {
    vars: std::collections::HashMap<String, String>,
}

impl ProfileSecrets {
    /// Resolve `profile_home`'s `.env` (then `python_root`'s, when
    /// given) against an already-captured process-env snapshot.
    /// The file layer is re-read on every call, so a profile whose
    /// `.env` rotates keys is picked up on the next turn; the env
    /// fallback never changes after capture.
    pub fn load(env: &ProcessEnvSnapshot, profile_home: &Path, python_root: Option<&Path>) -> Self {
        let mut vars: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for home in std::iter::once(profile_home).chain(python_root) {
            let Ok(text) = std::fs::read_to_string(home.join(".env")) else {
                continue;
            };
            let Ok(parsed) = hermes_config::parse_dotenv_layer(&text) else {
                continue;
            };
            for (key, value) in parsed {
                vars.entry(key).or_insert(value);
            }
        }
        for (key, value) in &env.vars {
            vars.insert(key.clone(), value.clone());
        }
        Self { vars }
    }

    /// Resolve against a process-env snapshot captured at this
    /// call (single-profile CLI paths).
    pub fn load_from_process_env(profile_home: &Path, python_root: Option<&Path>) -> Self {
        Self::load(&ProcessEnvSnapshot::capture(), profile_home, python_root)
    }

    /// Resolved value for `key` under the precedence above.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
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

/// Chat model resolution: `HERMES_LLM_MODEL` from the profile
/// secrets snapshot (captured process env over the profile/Python
/// `.env` layering), then the Rust profile's `config.yaml`, then
/// (only when diverted from the Python-live home) that home's
/// `config.yaml`, then the built-in default.
pub fn resolve_chat_model(
    profile_home: &Path,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
) -> String {
    if let Some(m) = secrets.get("HERMES_LLM_MODEL") {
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

pub fn judge_env_key(envs: &[&str], secrets: &ProfileSecrets) -> Option<String> {
    envs.iter()
        .find_map(|name| secrets.get(name).map(str::to_owned))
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
pub fn resolve_judge_key(
    wire: JudgeWire,
    aux_key: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> Option<String> {
    if !aux_key.trim().is_empty() {
        return Some(aux_key.trim().to_owned());
    }
    match wire {
        JudgeWire::OpenAi => judge_env_key(&JUDGE_OPENAI_KEY_ENVS, secrets),
        JudgeWire::Anthropic => judge_env_key(&JUDGE_ANTHROPIC_KEY_ENVS, secrets),
        JudgeWire::Codex => codex_oauth_key(profile_home),
    }
}

/// Judge base URL: aux `base_url` always wins. The chat
/// `HERMES_LLM_BASE_URL` / `model.base_url` fallthroughs apply
/// only to the OpenAI wire (existing semantics); Anthropic/Codex
/// fall back to their provider defaults so a chat endpoint can
/// never poison those wires.
pub fn resolve_judge_base(
    wire: JudgeWire,
    aux_base: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> String {
    if !aux_base.trim().is_empty() {
        return aux_base.trim().to_owned();
    }
    match wire {
        JudgeWire::OpenAi => secrets
            .get("HERMES_LLM_BASE_URL")
            .filter(|v| !v.trim().is_empty())
            .map(str::to_owned)
            .or_else(|| config_base_url_at(profile_home))
            .unwrap_or_else(|| JUDGE_OPENAI_BASE_URL.to_owned()),
        JudgeWire::Anthropic => JUDGE_ANTHROPIC_BASE_URL.to_owned(),
        JudgeWire::Codex => JUDGE_CODEX_BASE_URL.to_owned(),
    }
}

/// Build a judge/chat transport from an already-resolved key and
/// base URL. This constructor reads no environment and no `.env`:
/// callers resolve key/base through [`resolve_judge_key`] /
/// [`resolve_judge_base`] against a [`ProfileSecrets`] snapshot
/// and pass the results in, so the credentials on the wire are
/// always the ones belonging to the profile being driven.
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
/// provider key is configured (from the profile's
/// [`ProfileSecrets`] snapshot: captured process env over the
/// profile/Python `.env` layering; Codex reads the profile
/// `auth.json` OAuth token). Routing:
/// `model.provider` config wins, else model-prefix inference
/// (see [`chat_wire_for`]); key and base resolve per wire via
/// the judge helpers ([`resolve_judge_key`] /
/// [`resolve_judge_base`]), so the default OpenAI models keep
/// byte-identical requests. Without a key — or for an unknown
/// configured provider — the turn fails loudly naming only
/// env-var/file names, never values: no fake replies.
pub fn make_transport(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> Result<Arc<dyn Transport>, String> {
    make_transport_with_provider(model, profile_home, secrets, None)
}

/// [`make_transport`] with an explicit provider override: the
/// override wins over the profile's `model.provider` config,
/// which wins over model-prefix inference (see [`chat_wire_for`]).
/// The one constructor every surface shares (chat `--provider`,
/// doctor `--live` probe, plain chat): wire, key, base-url, and
/// missing-key errors are identical everywhere by construction.
pub fn make_transport_with_provider(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    provider_override: Option<&str>,
) -> Result<Arc<dyn Transport>, String> {
    let configured = provider_override
        .map(str::to_owned)
        .or_else(|| config_model_provider_at(profile_home));
    let wire = chat_wire_for(configured.as_deref(), model)?;
    let key = match wire {
        JudgeWire::OpenAi => {
            resolve_judge_key(wire, "", profile_home, secrets).ok_or_else(|| {
                format!(
                    "no LLM API key configured: set OPENAI_API_KEY (or HERMES_LLM_API_KEY) \
                 in {} or your shell environment to chat with model {model}",
                    profile_home.join(".env").display()
                )
            })?
        }
        JudgeWire::Anthropic => {
            resolve_judge_key(wire, "", profile_home, secrets).ok_or_else(|| {
                format!(
                    "no Anthropic API key configured: set ANTHROPIC_API_KEY \
                 (or ANTHROPIC_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) in {} \
                 or your shell environment to chat with model {model}",
                    profile_home.join(".env").display()
                )
            })?
        }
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
    let base_url = resolve_judge_base(wire, &aux_base, profile_home, secrets);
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
        // Shared canonical resolver (same as skill_view): lexically
        // invalid names and containment escapes are hard errors
        // here, never silently loaded into the prompt.
        let path = hermes_tools::resolve_skill_file_for(skills_roots, name)
            .map_err(|e| format!("refusing to preload skill '{name}': {e}"))?
            .ok_or_else(|| {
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

/// Unattended tool gate for cron/kanban/goals turns: a
/// deny-prompt decorator over the SAME shared policy snapshot
/// the CLI interactive gate builds ([`crate::policy`]), rebuilt
/// per dispatch so config edits and skill locks apply to the
/// very next call. Parity with the operator's config is the
/// point: `approvals.deny` globs deny, hardline floors deny,
/// user-locked skills hard-deny (writes and terminal writes),
/// protected instruction files (configured basenames, extra
/// patterns, and the project-`.hermes` rule) deny, and the
/// approval-required write classes (`~/.ssh/config`, shell rc
/// files) deny — there is no human to ask. Yolo/mode-off
/// auto-allow is stripped for unattended turns; an exact
/// operator allowlist entry still allows via the shared
/// decision. `execute_code` Python is classified as Python
/// (never shell) and always denied unattended. Every other
/// tool delegates untouched.
pub struct DenyPromptRegistry {
    inner: Arc<dyn ToolRegistry>,
    /// Profile home the policy snapshot is built from.
    profile_home: PathBuf,
    /// Registry base dir relative write paths resolve under.
    base_dir: PathBuf,
    /// Tool calls that reached this gate (all names).
    attempted: std::sync::atomic::AtomicUsize,
    /// Calls this gate blocked (policy, locks, protected writes).
    blocked: std::sync::atomic::AtomicUsize,
}

impl DenyPromptRegistry {
    pub fn new(inner: Arc<dyn ToolRegistry>, profile_home: PathBuf, base_dir: PathBuf) -> Self {
        Self {
            inner,
            profile_home,
            base_dir,
            attempted: std::sync::atomic::AtomicUsize::new(0),
            blocked: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Fresh unattended snapshot for one dispatch.
    fn snapshot(&self) -> crate::policy::PolicySnapshot {
        crate::policy::build_policy_snapshot(&self.profile_home, false, true)
    }

    /// Snapshot policy with yolo/mode-off auto-allow stripped:
    /// unattended turns never silently allow on that basis.
    fn unattended_policy(
        snapshot: &crate::policy::PolicySnapshot,
    ) -> hermes_security::ApprovalPolicy {
        let mut policy = snapshot.policy.clone();
        policy.yolo_or_off = false;
        policy.unattended = true;
        policy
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
        let snapshot = self.snapshot();
        // Skill-lock hard-deny before classification (same guard
        // order as the CLI gate): no allowlist entry bypasses it.
        if let Some(text) =
            crate::policy::locked_terminal_refusal(command, &self.base_dir, &snapshot)
        {
            return Some(blocked_envelope(format!("BLOCKED: {text}")));
        }
        let policy = Self::unattended_policy(&snapshot);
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
        let snapshot = self.snapshot();
        let candidates = crate::policy::write_candidates(path_arg, &self.base_dir);
        // Lock hard-deny first (CLI guard order).
        if let Some(text) = crate::policy::locked_write_refusal(&candidates, &snapshot) {
            return Some(blocked_envelope(format!("BLOCKED: {text}")));
        }
        if snapshot.protected_enabled
            && let Some(label) = crate::policy::protected_instruction_label(
                &candidates,
                &self.profile_home,
                &snapshot.protected_extra_patterns,
            )
        {
            return Some(blocked_envelope(format!(
                "BLOCKED: unattended turns may not write protected agent-instruction file '{label}'. The write was not made."
            )));
        }
        // Approval-required write classes (ssh config, shell rc)
        // would prompt a human interactively; unattended denies.
        if let Some(class) =
            crate::policy::write_approval_class(&candidates, crate::policy::user_home().as_deref())
        {
            return Some(blocked_envelope(format!(
                "BLOCKED: command denied by approval policy ({class}). The write was not made."
            )));
        }
        None
    }

    /// Gate one `execute_code` Python source unattended: lock
    /// refusal first, then Python classification — every tier
    /// (Dangerous, clean Ask-tier, ScanIncomplete) denies
    /// unattended, so this always returns a refusal envelope.
    fn gate_python(&self, code: &str) -> serde_json::Value {
        let snapshot = self.snapshot();
        if let Some(text) = crate::policy::locked_python_refusal(code, &self.base_dir, &snapshot) {
            return blocked_envelope(format!("BLOCKED: {text}"));
        }
        let policy = Self::unattended_policy(&snapshot);
        let assessment = hermes_security::classify_python_source(code);
        let reasons = assessment.reasons.join("; ");
        match hermes_security::decide_python_source(code, &assessment, &policy) {
            hermes_security::ApprovalDecision::Deny => blocked_envelope(format!(
                "BLOCKED: execute_code denied by approval policy ({reasons}). The code was not run."
            )),
            _ => blocked_envelope(
                "BLOCKED: unattended turns cannot prompt for approval; execute_code denied by default. \
                 The code was not run."
                    .to_owned(),
            ),
        }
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
        // execute_code is not registered on core daemon turns
        // today, but if a caller layers it under this gate its
        // Python source is classified as Python (never shell)
        // and always denied unattended.
        if call.name == hermes_tools::EXECUTE_CODE_NAME
            && let Some(code) = call
                .arguments
                .get("code")
                .and_then(serde_json::Value::as_str)
                .filter(|c| !c.trim().is_empty())
        {
            let blocked = self.gate_python(code);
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
pub fn cron_preflight(
    profile_home: &Path,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
) -> Result<(), String> {
    let model = resolve_chat_model(profile_home, python_root, secrets);
    make_transport(&model, profile_home, secrets).map(|_| ())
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
/// Order matters for failure honesty: model resolution and
/// transport construction from the caller's [`ProfileSecrets`]
/// snapshot (missing-key refusal) all happen BEFORE any database
/// is opened; the tool registry is the shared core builder
/// wrapped in the deny-prompt gate; the session is seeded like a
/// chat session (source `cron`). The caller owns session naming
/// (`cron-{job}-{attempt}`), claiming, heartbeat, and settling,
/// and builds the snapshot from the daemon's captured process
/// env plus this profile's `.env` layering.
pub async fn run_cron_turn(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
) -> Result<String, String> {
    run_unattended_turn(
        profile_home,
        profile_name,
        python_root,
        secrets,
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
/// the source only stamps the seeded session row. Opens the
/// profile's own `state.db` holder for the turn.
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
) -> Result<UnattendedTurnOutcome, String> {
    run_unattended_turn_inner(
        profile_home,
        profile_name,
        python_root,
        secrets,
        skills_roots,
        session_id,
        prompt,
        source,
        None,
    )
    .await
}

/// [`run_unattended_turn`] over a caller-shared [`StoreHolder`]
/// for the same profile `state.db`, instead of opening a second
/// holder. Callers that already hold the profile's writer lock
/// for the surrounding cycle (the daemon goals watcher) MUST use
/// this variant: a second `open_own_db` on the same file waits
/// out the 20 s writer-lock patience and then fails. Refuses
/// (before any transport or session work) when the holder's path
/// is not this profile's `state.db`.
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn_with_store(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
    store: Arc<hermes_store::StoreHolder>,
) -> Result<UnattendedTurnOutcome, String> {
    ensure_shared_holder_matches(&store, profile_home)?;
    run_unattended_turn_inner(
        profile_home,
        profile_name,
        python_root,
        secrets,
        skills_roots,
        session_id,
        prompt,
        source,
        Some(store),
    )
    .await
}

/// Refuse a shared holder opened for any database other than
/// `profile_home/state.db` (canonical comparison when both paths
/// resolve, lexical otherwise).
fn ensure_shared_holder_matches(
    store: &hermes_store::StoreHolder,
    profile_home: &Path,
) -> Result<(), String> {
    let expected = profile_home.join("state.db");
    let same = match (store.path().canonicalize(), expected.canonicalize()) {
        (Ok(actual), Ok(expected)) => actual == expected,
        _ => store.path() == expected,
    };
    if same {
        Ok(())
    } else {
        Err(format!(
            "shared store holder {} does not match this profile's state.db {}; refusing to run a turn against the wrong database",
            store.path().display(),
            expected.display()
        ))
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_unattended_turn_inner(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
    shared_store: Option<Arc<hermes_store::StoreHolder>>,
) -> Result<UnattendedTurnOutcome, String> {
    // Emergency stop first, before transport or any database is
    // touched (shared sentinel semantics with the CLI): an
    // engaged ESTOP refuses the turn honestly and the caller
    // settles the attempt failed; nothing runs, nothing changes.
    if crate::policy::estop_is_engaged(profile_home) {
        return Err(crate::policy::estop_paused_notice(profile_home));
    }
    let model = resolve_chat_model(profile_home, python_root, secrets);
    let transport = make_transport(&model, profile_home, secrets)?;
    // Model/transport resolve before any database is touched
    // (missing-key refusal opens nothing); only then take the
    // shared holder or open the profile's own.
    let store = match shared_store {
        Some(store) => store,
        None => Arc::new(
            hermes_store::StoreHolder::open_own_db(&profile_home.join("state.db"))
                .map_err(|e| e.to_string())?,
        ),
    };
    let core = build_core_tool_registry(skills_roots, profile_home)?;
    let tool_names: Vec<String> = core.list().iter().map(|s| s.name.clone()).collect();
    let gate = Arc::new(DenyPromptRegistry::new(
        core.clone(),
        profile_home.to_path_buf(),
        core.base_dir().to_path_buf(),
    ));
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
    let agent = crate::Agent::new(transport, store, registry, config);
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
    let text = unattended_turn_text(&result)?;
    Ok(UnattendedTurnOutcome {
        text,
        tools_attempted: gate.attempted(),
        tools_blocked: gate.blocked(),
    })
}

/// Acceptance fence for unattended turns: only a `completed` turn
/// delivers. A failed turn surfaces its error detail as the error;
/// an interrupted or merely incomplete turn (budget exhausted,
/// truncated, … — `completed == false` with partial text present)
/// is refused with an honest incomplete/interrupted error instead
/// of delivering the partial text as if the work had finished.
fn unattended_turn_text(result: &crate::TurnResult) -> Result<String, String> {
    if result.failed {
        return Err(result
            .final_response
            .clone()
            .unwrap_or_else(|| format!("turn failed: {}", result.turn_exit_reason)));
    }
    if result.interrupted {
        return Err(format!("turn interrupted ({})", result.turn_exit_reason));
    }
    if !result.completed {
        return Err(format!("incomplete turn ({})", result.turn_exit_reason));
    }
    result
        .final_response
        .clone()
        .ok_or_else(|| format!("turn ended: {}", result.turn_exit_reason))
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

    fn gated_at(profile_home: &Path) -> (DenyPromptRegistry, Arc<StdMutex<Vec<String>>>) {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let inner: Arc<dyn ToolRegistry> = Arc::new(RecordingRegistry { seen: seen.clone() });
        (
            DenyPromptRegistry::new(
                inner,
                profile_home.to_path_buf(),
                profile_home.to_path_buf(),
            ),
            seen,
        )
    }

    fn gated() -> (
        DenyPromptRegistry,
        Arc<StdMutex<Vec<String>>>,
        tempfile::TempDir,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let (gate, seen) = gated_at(dir.path());
        (gate, seen, dir)
    }

    fn call(name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            name: name.to_owned(),
            arguments,
        }
    }

    #[tokio::test]
    async fn deny_gate_allows_safe_terminal_and_delegates_other_tools() {
        let (gate, seen, _home) = gated();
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
    async fn deny_gate_denies_all_python_unattended() {
        let (gate, seen, _home) = gated();
        // Clean pure-computation Python is Ask-tier interactively,
        // which denies unattended (never a silent allow), and
        // escape-capable Python denies as Dangerous. Neither
        // reaches the inner registry.
        for code in [
            "print('hello')",
            "import subprocess\nsubprocess.run(['ls'])",
            "open('/tmp/x.txt', 'w').write('y')",
        ] {
            let out = gate
                .dispatch(call(
                    hermes_tools::EXECUTE_CODE_NAME,
                    serde_json::json!({"code": code}),
                ))
                .await
                .unwrap();
            assert_eq!(out["is_error"], true, "{code}: {out}");
            assert!(
                out["content"].as_str().unwrap().contains("BLOCKED"),
                "{code}: {out}"
            );
        }
        assert!(
            seen.lock().unwrap().is_empty(),
            "no python dispatch reached the inner registry"
        );
        assert_eq!(gate.blocked(), 3);
        // Missing code delegates untouched (tool validation error),
        // matching the CLI gate's empty-code pass-through.
        let out = gate
            .dispatch(call(hermes_tools::EXECUTE_CODE_NAME, serde_json::json!({})))
            .await
            .unwrap();
        assert_eq!(out["ran"], hermes_tools::EXECUTE_CODE_NAME, "{out}");
    }

    #[tokio::test]
    async fn deny_gate_blocks_hardline_and_prompt_class_without_dispatch() {
        let (gate, seen, _home) = gated();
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
        let (gate, seen, _home) = gated();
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

    #[tokio::test]
    async fn deny_gate_honors_configured_deny_globs() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "approvals:\n  deny:\n    - '*deploy-prod*'\n",
        )
        .unwrap();
        let (gate, seen) = gated_at(dir.path());
        // Otherwise-safe command matching the operator deny glob.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": "echo deploy-prod now"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(seen.lock().unwrap().is_empty(), "deny glob must block");
        // A non-matching safe command still dispatches.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": "echo hello now"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], "terminal", "{out}");
    }

    #[tokio::test]
    async fn deny_gate_honors_protected_extra_patterns_and_disable() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "security:\n  protected_instruction_extra_patterns:\n    - 'ops-*.md'\n",
        )
        .unwrap();
        let (gate, seen) = gated_at(dir.path());
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": "team/ops-runbook.md", "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(seen.lock().unwrap().is_empty());
        // Disabling the protected gate in config turns it off
        // (shared-snapshot parity with the CLI gate).
        std::fs::write(
            dir.path().join("config.yaml"),
            "security:\n  protected_instruction_files: false\n",
        )
        .unwrap();
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": "proj/SOUL.md", "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], "write_file", "{out}");
    }

    #[tokio::test]
    async fn deny_gate_blocks_locked_skill_writes_and_terminal_writes() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let skill_dir = home.join("skills").join("alpha");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: alpha\ndescription: test skill\n---\nbody\n",
        )
        .unwrap();
        let ledger_path = home.join("skills").join(".usage.json");
        let mut ledger = hermes_skills::UsageLedger::load(&ledger_path).unwrap();
        ledger.set_locked("alpha", true).unwrap();
        drop(ledger);
        let (gate, seen) = gated_at(home);
        let target = skill_dir.join("extra.md").display().to_string();
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": target, "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(out["content"].as_str().unwrap().contains("locked"), "{out}");
        // Terminal write into the locked skill refuses too.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": format!("cp notes.md {}", target)}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(out["content"].as_str().unwrap().contains("locked"), "{out}");
        assert!(seen.lock().unwrap().is_empty(), "locked writes never ran");
        // Writes outside the locked skill still dispatch.
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": "notes.md", "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], "write_file", "{out}");
    }

    #[test]
    fn estop_refuses_unattended_turn_before_work() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!crate::policy::estop_is_engaged(dir.path()));
        crate::policy::estop_engage(dir.path(), "test halt").expect("engage");
        assert!(crate::policy::estop_is_engaged(dir.path()));
        assert!(
            crate::policy::estop_paused_notice(dir.path()).starts_with("Hermes is paused"),
            "run_unattended_turn_inner returns this notice as its Err"
        );
        crate::policy::estop_disengage(dir.path());
        assert!(!crate::policy::estop_is_engaged(dir.path()));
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
        // Explicit empty env snapshot: no ambient-env dependence
        // and no process-env mutation anywhere in the test.
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let dir = tempfile::tempdir().expect("tempdir");
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let err = cron_preflight(dir.path(), None, &secrets).unwrap_err();
        assert!(err.contains("OPENAI_API_KEY"), "{err}");
        // With a key in the profile `.env`, preflight passes and
        // the value never appears in errors.
        std::fs::write(
            dir.path().join(".env"),
            "OPENAI_API_KEY=test-key-value-must-not-leak\n",
        )
        .expect("seed .env");
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let ok = cron_preflight(dir.path(), None, &secrets);
        assert!(ok.is_ok(), "preflight with key: {ok:?}");
        assert_eq!(
            secrets.get("OPENAI_API_KEY"),
            Some("test-key-value-must-not-leak")
        );
    }

    #[test]
    fn profile_secrets_precedence_env_over_profile_over_python() {
        let profile = tempfile::tempdir().expect("profile tempdir");
        let python = tempfile::tempdir().expect("python tempdir");
        std::fs::write(
            profile.path().join(".env"),
            "OPENAI_API_KEY=file-key\nHERMES_LLM_BASE_URL=file-base\nONLY_PROFILE=profile-val\n",
        )
        .expect("seed profile .env");
        std::fs::write(
            python.path().join(".env"),
            "OPENAI_API_KEY=python-key\nHERMES_LLM_API_KEY=python-fallback\nONLY_PROFILE=python-val\n",
        )
        .expect("seed python .env");
        std::fs::write(
            profile.path().join("config.yaml"),
            "model:\n  default: cfg-model\n",
        )
        .expect("seed config");
        // Captured shell env wins over the whole file layer.
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "shell-key")]);
        let secrets = ProfileSecrets::load(&env, profile.path(), Some(python.path()));
        assert_eq!(secrets.get("OPENAI_API_KEY"), Some("shell-key"));
        assert_eq!(secrets.get("ONLY_PROFILE"), Some("profile-val"));
        assert_eq!(secrets.get("HERMES_LLM_API_KEY"), Some("python-fallback"));
        assert_eq!(
            judge_env_key(&JUDGE_OPENAI_KEY_ENVS, &secrets).as_deref(),
            Some("shell-key")
        );
        assert_eq!(
            resolve_judge_base(JudgeWire::OpenAi, "", profile.path(), &secrets),
            "file-base"
        );
        assert_eq!(
            resolve_chat_model(profile.path(), Some(python.path()), &secrets),
            "cfg-model"
        );
        // `HERMES_LLM_MODEL` in the captured env beats config.
        let env = ProcessEnvSnapshot::from_vars([("HERMES_LLM_MODEL", "shell-model")]);
        let secrets = ProfileSecrets::load(&env, profile.path(), Some(python.path()));
        assert_eq!(
            resolve_chat_model(profile.path(), Some(python.path()), &secrets),
            "shell-model"
        );
        // Set-but-empty shell value blocks the file layer and the
        // first-hit-empty filter fails closed (old quirk, kept).
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "")]);
        let secrets = ProfileSecrets::load(&env, profile.path(), Some(python.path()));
        assert_eq!(secrets.get("OPENAI_API_KEY"), Some(""));
        assert_eq!(judge_env_key(&JUDGE_OPENAI_KEY_ENVS, &secrets), None);
        // Missing files contribute nothing.
        let empty = tempfile::tempdir().expect("empty tempdir");
        let bare = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            empty.path(),
            None,
        );
        assert_eq!(bare.get("OPENAI_API_KEY"), None);
    }

    /// Loopback fake OpenAI server: records every raw request and
    /// answers with `reply` as a plain assistant text (SSE when
    /// the client asks to stream, JSON otherwise). Bound to
    /// `127.0.0.1:0`; the thread serves until the process exits.
    fn fake_openai_server(reply: &'static str) -> (String, Arc<StdMutex<Vec<String>>>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let captured = Arc::new(StdMutex::new(Vec::<String>::new()));
        let seen = captured.clone();
        std::thread::spawn(move || {
            for _ in 0..16 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                    .ok();
                let mut buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                // Read headers, then the Content-Length body.
                let header_end = loop {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            match buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                Some(pos) => break Some(pos + 4),
                                None => continue,
                            }
                        }
                    }
                };
                let Some(header_end) = header_end else {
                    seen.lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(&buf).into_owned());
                    return;
                };
                let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                let content_length: usize = headers
                    .lines()
                    .find_map(|l| {
                        let (name, value) = l.split_once(':')?;
                        if name.trim().eq_ignore_ascii_case("content-length") {
                            value.trim().parse().ok()
                        } else {
                            None
                        }
                    })
                    .unwrap_or(0);
                while buf.len() - header_end < content_length {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                let raw = String::from_utf8_lossy(&buf).into_owned();
                let streaming = raw.contains("\"stream\":true");
                seen.lock().unwrap().push(raw);
                let (content_type, body) = if streaming {
                    let delta = serde_json::json!({
                        "choices": [{"delta": {"content": reply}}]
                    })
                    .to_string();
                    // A real stream ends with a finish_reason chunk
                    // before [DONE]; without it the turn is rightly
                    // truncated/incomplete and the unattended fence
                    // refuses the partial text.
                    let finish = serde_json::json!({
                        "choices": [{"delta": {}, "finish_reason": "stop"}]
                    })
                    .to_string();
                    (
                        "text/event-stream",
                        format!("data: {delta}\n\ndata: {finish}\n\ndata: [DONE]\n\n"),
                    )
                } else {
                    (
                        "application/json",
                        serde_json::json!({
                            "choices": [{
                                "message": {"role": "assistant", "content": reply},
                                "finish_reason": "stop"
                            }]
                        })
                        .to_string(),
                    )
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                if stream.write_all(response.as_bytes()).is_err() {
                    return;
                }
            }
        });
        (format!("http://{addr}/v1"), captured)
    }

    #[tokio::test]
    async fn two_profiles_tick_with_own_keys_and_endpoints_in_one_process() {
        // Regression for the process-env `.env` leak: profile A's
        // key/base used to be set into process env first and win
        // forever, so profile B's turn sent A's key to B's (or
        // A's) endpoint. Both snapshots resolve against one
        // captured-once env (empty here, daemon-startup shape);
        // each turn must carry its own key to its own endpoint.
        let (base_a, cap_a) = fake_openai_server("reply from A");
        let (base_b, cap_b) = fake_openai_server("reply from B");
        let dir_a = tempfile::tempdir().expect("profile A tempdir");
        let dir_b = tempfile::tempdir().expect("profile B tempdir");
        std::fs::write(
            dir_a.path().join(".env"),
            format!(
                "OPENAI_API_KEY=profile-a-key\nHERMES_LLM_BASE_URL={base_a}\nHERMES_AGENT_TEST_SECRETS_SENTINEL=from-a\n"
            ),
        )
        .expect("seed A .env");
        std::fs::write(
            dir_b.path().join(".env"),
            format!("OPENAI_API_KEY=profile-b-key\nHERMES_LLM_BASE_URL={base_b}\n"),
        )
        .expect("seed B .env");
        let env_before = std::env::var("OPENAI_API_KEY").ok();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets_a = ProfileSecrets::load(&env, dir_a.path(), None);
        let secrets_b = ProfileSecrets::load(&env, dir_b.path(), None);
        assert_eq!(secrets_a.get("OPENAI_API_KEY"), Some("profile-a-key"));
        assert_eq!(secrets_b.get("OPENAI_API_KEY"), Some("profile-b-key"));
        assert_eq!(secrets_a.get("HERMES_LLM_BASE_URL"), Some(base_a.as_str()));
        assert_eq!(secrets_b.get("HERMES_LLM_BASE_URL"), Some(base_b.as_str()));

        cron_preflight(dir_a.path(), None, &secrets_a).expect("A preflight");
        let out_a = run_cron_turn(
            dir_a.path(),
            "a",
            None,
            &secrets_a,
            &[],
            "cron-a-1",
            "hello from A job",
        )
        .await
        .expect("A turn runs");
        assert!(out_a.contains("reply from A"), "{out_a}");

        cron_preflight(dir_b.path(), None, &secrets_b).expect("B preflight");
        let out_b = run_cron_turn(
            dir_b.path(),
            "b",
            None,
            &secrets_b,
            &[],
            "cron-b-1",
            "hello from B job",
        )
        .await
        .expect("B turn runs");
        assert!(out_b.contains("reply from B"), "{out_b}");

        // Each endpoint saw only its own profile's credential.
        // (Values asserted by membership only; never printed on
        // success paths — failure output shows counts instead.)
        let reqs_a = cap_a.lock().unwrap().clone();
        let reqs_b = cap_b.lock().unwrap().clone();
        assert!(!reqs_a.is_empty(), "A server saw no request");
        assert!(!reqs_b.is_empty(), "B server saw no request");
        assert!(
            reqs_a.iter().all(|r| r
                .to_lowercase()
                .contains("authorization: bearer profile-a-key")),
            "A endpoint saw a foreign or missing credential (count {})",
            reqs_a.len()
        );
        assert!(
            reqs_b.iter().all(|r| r
                .to_lowercase()
                .contains("authorization: bearer profile-b-key")),
            "B endpoint saw a foreign or missing credential after A ticked (count {})",
            reqs_b.len()
        );
        // Snapshot resolution never mutated process env.
        assert_eq!(std::env::var("OPENAI_API_KEY").ok(), env_before);
        assert!(std::env::var("HERMES_AGENT_TEST_SECRETS_SENTINEL").is_err());
    }

    #[tokio::test]
    async fn shared_holder_for_wrong_profile_is_refused_before_any_turn() {
        // A holder opened for another profile's state.db must be
        // refused by path, never silently used for this profile's
        // session (which would write one profile's transcript into
        // another profile's database).
        let home = tempfile::tempdir().expect("tempdir");
        let other = tempfile::tempdir().expect("tempdir");
        let wrong = Arc::new(
            hermes_store::StoreHolder::open_own_db(&other.path().join("state.db"))
                .expect("holder opens"),
        );
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            home.path(),
            None,
        );
        let refused = run_unattended_turn_with_store(
            home.path(),
            "default",
            None,
            &secrets,
            &[],
            "sess1",
            "hello",
            "goal",
            wrong,
        )
        .await;
        let error = refused.expect_err("mismatched shared holder must refuse");
        assert!(
            error.contains("does not match") && error.contains("state.db"),
            "{error}"
        );
    }

    fn turn_result(
        completed: bool,
        failed: bool,
        interrupted: bool,
        final_response: Option<&str>,
        turn_exit_reason: &str,
    ) -> crate::TurnResult {
        crate::TurnResult {
            final_response: final_response.map(str::to_owned),
            api_calls: 1,
            completed,
            failed,
            interrupted,
            turn_exit_reason: turn_exit_reason.to_owned(),
            messages_len: 1,
        }
    }

    #[test]
    fn unattended_fence_requires_a_completed_turn() {
        // Completed with text delivers.
        assert_eq!(
            unattended_turn_text(&turn_result(
                true,
                false,
                false,
                Some("done"),
                "text_response"
            ))
            .unwrap(),
            "done"
        );
        // Budget-exhausted partial text (completed/failed/interrupted
        // all false) is refused as incomplete, never delivered.
        let err = unattended_turn_text(&turn_result(
            false,
            false,
            false,
            Some("partial work"),
            "budget_exhausted",
        ))
        .unwrap_err();
        assert!(err.contains("incomplete turn"), "{err}");
        assert!(err.contains("budget_exhausted"), "{err}");
        // Interrupted turns are refused as interrupted.
        let err = unattended_turn_text(&turn_result(
            false,
            false,
            true,
            Some("half typed"),
            "interrupted",
        ))
        .unwrap_err();
        assert!(err.contains("interrupted"), "{err}");
        // Failed turns surface their error detail.
        let err = unattended_turn_text(&turn_result(
            false,
            true,
            false,
            Some("transport exploded"),
            "api_error",
        ))
        .unwrap_err();
        assert_eq!(err, "transport exploded");
        // No text at all is an error naming the exit reason.
        let err =
            unattended_turn_text(&turn_result(false, false, false, None, "truncated")).unwrap_err();
        assert!(err.contains("incomplete turn"), "{err}");
    }

    #[test]
    fn catch_up_missed_config_reads_nested_flat_and_default() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(config_catch_up_missed_at(dir.path()), None);
        std::fs::write(
            dir.path().join("config.yaml"),
            "cron:\n  catch_up_missed: false\n",
        )
        .unwrap();
        assert_eq!(config_catch_up_missed_at(dir.path()), Some(false));
        std::fs::write(
            dir.path().join("config.yaml"),
            "cron:\n  catch_up_missed: true\n",
        )
        .unwrap();
        assert_eq!(config_catch_up_missed_at(dir.path()), Some(true));
        std::fs::write(
            dir.path().join("config.yaml"),
            "cron.catch_up_missed: false\n",
        )
        .unwrap();
        assert_eq!(config_catch_up_missed_at(dir.path()), Some(false));
        std::fs::write(dir.path().join("config.yaml"), "agent:\n  max_turns: 3\n").unwrap();
        assert_eq!(config_catch_up_missed_at(dir.path()), None);
        std::fs::write(dir.path().join("config.yaml"), "not: [valid\n").unwrap();
        assert_eq!(config_catch_up_missed_at(dir.path()), None);
    }

    #[cfg(unix)]
    #[test]
    fn cron_preload_refuses_symlink_escape_and_traversal_names() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("skills");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(outside.join("evil")).expect("mkdir");
        std::fs::write(outside.join("evil/SKILL.md"), "outside secret body").expect("write");
        std::fs::create_dir_all(&root).expect("mkdir");
        std::os::unix::fs::symlink(outside.join("evil"), root.join("evil")).expect("link");

        let job_with = |skills: Vec<String>| hermes_cron::Job {
            id: "job1".to_owned(),
            name: None,
            schedule: hermes_cron::Schedule::Interval { minutes: 60 },
            tz: "UTC".to_owned(),
            payload_kind: "prompt".to_owned(),
            payload: "do the thing".to_owned(),
            platform: "local".to_owned(),
            target: String::new(),
            next_due_ts: None,
            enabled: true,
            state: hermes_cron::JobState::Scheduled,
            claim_token: None,
            claim_owner: None,
            claim_expires_ts: None,
            last_run_ts: None,
            last_status: None,
            repeat_times: None,
            repeat_completed: 0,
            grace_minutes: None,
            catch_up: None,
            skills,
        };

        // Escaping symlink: hard refusal, body never enters prompt.
        let err = assemble_cron_prompt(
            &job_with(vec!["evil".to_owned()]),
            std::slice::from_ref(&root),
            None,
        )
        .expect_err("escape refused");
        assert!(err.contains("refusing to preload skill 'evil'"), "{err}");
        assert!(!err.contains("outside secret body"), "{err}");
        // Path-shaped job skill name: refused lexically by the
        // shared resolver (preload previously skipped validation).
        let err = assemble_cron_prompt(
            &job_with(vec!["../evil".to_owned()]),
            std::slice::from_ref(&root),
            None,
        )
        .expect_err("traversal refused");
        assert!(err.contains("refusing to preload skill '../evil'"), "{err}");
        // Unknown skill keeps its distinct hard error.
        let err = assemble_cron_prompt(
            &job_with(vec!["ghost".to_owned()]),
            std::slice::from_ref(&root),
            None,
        )
        .expect_err("unknown skill");
        assert!(err.contains("unknown skill 'ghost'"), "{err}");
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
