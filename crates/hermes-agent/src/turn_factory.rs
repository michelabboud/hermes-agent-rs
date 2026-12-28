//! Turn factory extracted from the `hermes-cli` binary: config
//! readers, provider transport construction, the core tool
//! registry builder, the unattended deny-prompt gate, cron prompt
//! assembly, and real unattended turns (cron, plus any caller
//! supplied session source via `run_unattended_turn`), and
//! interactive chat turns via `run_chat_turn`). The CLI calls these functions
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

use std::collections::HashSet;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_llm::{
    AnthropicConfig, AnthropicTransport, CodexConfig, CodexTransport, EventObserver,
    NormalizedEvent, NormalizedRequest, NormalizedResponse, OpenAiChatConfig, Transport,
    TransportError, is_native_model_endpoint, is_official_codex_base_url, native_provider_slug,
    normalize_model_for_provider, split_model_prefix,
};
use hermes_tools::HermesToolRegistry;

mod chat_policy;
/// T3 Discord chat-tool gating (origin, operator config, capability
/// admission, mutation approval). T4 reuses the config/capability
/// helpers through the re-exports below.
pub mod discord_tools;
/// Plan 08 C5 local MCP connections backend (`manage_connections`
/// enable/authorize over this profile's `mcp_servers`).
mod mcp_connections;
/// Plan 08 D4a MCP OAuth metadata discovery and client binding
/// (protected-resource + authorization-server metadata, issuer
/// binding, dynamic-registration request shape, PKCE config).
pub mod mcp_oauth;
/// Plan 08 D7c turn-bound MCP server-request hosts: the active
/// turn's prompt surfaces, cancellation, and auxiliary model
/// route captured before RPC dispatch and injected as the
/// D7a/D7b [`hermes_tools::McpServerRequests`] host.
pub mod mcp_requests;
pub mod speech;
pub use discord_tools::{
    DiscordGateContext, DiscordPlan, DiscordToolConfig, admit_and_register_chat_tools,
    build_planned_tools, discord_capabilities, discord_tool_config_at, plan_discord_chat_tools,
};

/// `agent.max_turns` from one home's `config.yaml` (positive only;
/// missing/invalid keeps the chat path unbounded).
pub fn config_max_turns_at(home: &Path) -> Option<usize> {
    let values = profile_config_values_at(home)?;
    values
        .merged
        .get("agent")?
        .get("max_turns")?
        .as_u64()
        .map(|n| n as usize)
        .filter(|n| *n > 0)
}

/// `tools.tool_search` from one home's `config.yaml`, resolved
/// through the same profile reader as [`config_max_turns_at`]
/// (merged defaults underneath, managed pins on top) and passed
/// to [`hermes_tools::ToolSearchConfig::from_raw`]. A missing or
/// unparseable profile config yields the defaults, as does a
/// surface that creates an `AgentConfig` without a profile.
pub fn tool_search_config_at(profile_home: &Path) -> hermes_tools::ToolSearchConfig {
    let values = profile_config_values_at(profile_home);
    let node = values
        .as_ref()
        .and_then(|values| values.merged.get("tools")?.get("tool_search"));
    hermes_tools::ToolSearchConfig::from_raw(node)
}

/// `tools.connectors.enabled` from one home's `config.yaml`
/// (upstream `gateway.config.ConnectorConfig.from_raw` over
/// `tools.connectors`): a bool reads as itself, a map's `enabled`
/// coerces the upstream way (numbers by truthiness; `false`, `0`,
/// `no`, `off` and the empty string read false, every other string
/// true), and anything malformed falls back to enabled. Explicit
/// `false` disables hosted connector activation entirely; a
/// missing or unparseable profile config also reads enabled, the
/// upstream load fallback — the token grant below still decides
/// whether the tool registers at all.
pub fn connectors_enabled_at(home: &Path) -> bool {
    fn coerce(value: Option<&serde_json::Value>) -> bool {
        match value {
            Some(serde_json::Value::Bool(flag)) => *flag,
            Some(serde_json::Value::Number(number)) => {
                number.as_f64().is_some_and(|magnitude| magnitude != 0.0)
            }
            Some(serde_json::Value::String(text)) => !matches!(
                text.trim().to_lowercase().as_str(),
                "false" | "0" | "no" | "off" | ""
            ),
            _ => true,
        }
    }
    let Some(node) = profile_config_values_at(home).and_then(|values| {
        values
            .merged
            .get("tools")
            .and_then(|tools| tools.get("connectors"))
            .cloned()
    }) else {
        return true;
    };
    match &node {
        serde_json::Value::Object(map) => coerce(map.get("enabled")),
        other => coerce(Some(other)),
    }
}

/// The hosted connector gateway grant from one profile's secret
/// view (plan 08 C3): the explicit `TOOL_GATEWAY_USER_TOKEN`
/// profile override is the grant signal until the shared Nous
/// portal entitlement resolver lands, the gateway origin derives
/// upstream-style (`CONNECTOR_GATEWAY_URL`, else
/// `{TOOL_GATEWAY_SCHEME}://connector-gateway.{TOOL_GATEWAY_DOMAIN}`
/// via the media builder), and the portal origin is
/// `NOUS_PORTAL_BASE_URL` over `https://portal.nousresearch.com`.
/// Any missing or invalid piece leaves hosted actions
/// unavailable (`None`): the core builder then registers no
/// `manage_connections` at all, and no guest identity is minted
/// here.
fn connector_gateway_grant(
    secrets: &ProfileSecrets,
    http: Arc<dyn hermes_media::HttpTransport>,
) -> Option<Arc<hermes_tools::ConnectorGateway>> {
    let bearer = secret_nonempty(Some(secrets), "TOOL_GATEWAY_USER_TOKEN")?;
    let gateway_origin = hermes_media::web_search::providers::build_vendor_gateway_url(
        "connector",
        secret_nonempty(Some(secrets), "CONNECTOR_GATEWAY_URL").as_deref(),
        secret_nonempty(Some(secrets), "TOOL_GATEWAY_DOMAIN").as_deref(),
        secret_nonempty(Some(secrets), "TOOL_GATEWAY_SCHEME").as_deref(),
    )?;
    let portal_origin = secret_nonempty(Some(secrets), "NOUS_PORTAL_BASE_URL")
        .unwrap_or_else(|| "https://portal.nousresearch.com".to_string())
        .trim_end_matches('/')
        .to_string();
    hermes_tools::ConnectorGateway::new(http, gateway_origin, portal_origin, bearer)
        .ok()
        .map(Arc::new)
}

/// The per-call hosted scope recheck (plan 08 C3, reused by C4):
/// profile config is re-read from `home` and the token re-read
/// from the captured secret view, so either flipping off
/// mid-session refuses the next hosted call — search, describe
/// and execute legs alike.
fn connector_scope_at(
    home: &Path,
    secrets: Option<&ProfileSecrets>,
) -> Arc<dyn Fn() -> bool + Send + Sync> {
    let home = home.to_path_buf();
    let secrets = secrets.cloned();
    Arc::new(move || {
        connectors_enabled_at(&home)
            && secrets.as_ref().is_some_and(|secs| {
                secret_nonempty(Some(secs), "TOOL_GATEWAY_USER_TOKEN").is_some()
            })
    })
}

/// `cron.catch_up_missed` from one home's `config.yaml` (nested
/// `cron:` map or flat dotted key; bool only). `None` = unset, so
/// callers keep the Python default (`true`); a per-job `catch_up`
/// override still wins over this global at claim time. Explicitness
/// is preserved: the merged upstream default (`true`) never
/// masquerades as a file-explicit setting here.
pub fn config_catch_up_missed_at(home: &Path) -> Option<bool> {
    let values = profile_config_values_at(home)?;
    // Managed pins read first: they are the effective values.
    for view in [&values.managed, &values.raw] {
        if let Some(flag) = view
            .get("cron")
            .and_then(|cron| cron.get("catch_up_missed"))
            .and_then(|v| v.as_bool())
        {
            return Some(flag);
        }
        if let Some(flag) = view.get("cron.catch_up_missed").and_then(|v| v.as_bool()) {
            return Some(flag);
        }
    }
    None
}

/// One home's `config.yaml` as raw file values plus the merged view
/// (upstream `DEFAULT_CONFIG` deep-merged underneath, then
/// `${VAR}` / `${env:VAR}` references in string values expanded,
/// then the administrator-managed overlay when a scope is present).
/// Keeping both views in one reader is what lets precedence chains
/// distinguish "the file set this" from "the defaults supplied
/// this" (explicitness), instead of the merged defaults masking
/// file-explicit legacy keys. `managed` carries the normalized
/// managed config (`{}` when no scope) so override-presence checks
/// see admin pins too. Reads only — the file is never rewritten,
/// and expansion happens in memory. `None` when the file is
/// unparseable or not a mapping, or when it is missing without a
/// managed scope (a missing file under a scope reads as an empty base).
struct ProfileConfigValues {
    raw: serde_json::Value,
    merged: serde_json::Value,
    managed: serde_json::Value,
}

fn raw_profile_config_at(home: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    hermes_yaml::parse_yaml_to_value(&text).ok()
}

/// Env-expansion lookup for the secrets-less readers: the managed
/// env layer wins, then the profile `.env` layer (parsed with the
/// literal [`hermes_config::parse_literal_dotenv`], never the
/// interpolating dotenvy parser), then the process environment.
fn env_expansion_lookup_at(home: &Path) -> impl Fn(&str) -> Option<String> {
    let dotenv = std::fs::read_to_string(home.join(".env"))
        .map(|text| hermes_config::parse_literal_dotenv(&text))
        .unwrap_or_default();
    let managed = hermes_config::managed_scope::ManagedScope::from_process(false)
        .map(|scope| scope.env().clone())
        .unwrap_or_default();
    expansion_lookup_with_managed(dotenv, managed, |name: &str| std::env::var(name).ok())
}

/// Injectable core of [`env_expansion_lookup_at`]: managed wins,
/// then profile dotenv, then process. Tests supply owned maps and a
/// map-backed process closure; production reads files and the live
/// process environment.
fn expansion_lookup_with_managed(
    dotenv: std::collections::HashMap<String, String>,
    managed: std::collections::HashMap<String, String>,
    process: impl Fn(&str) -> Option<String> + 'static,
) -> impl Fn(&str) -> Option<String> {
    move |name: &str| {
        managed
            .get(name)
            .cloned()
            .or_else(|| dotenv.get(name).cloned())
            .or_else(|| process(name))
    }
}

fn profile_config_values_with_lookup_at(
    home: &Path,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<ProfileConfigValues> {
    let scope = hermes_config::managed_scope::ManagedScope::from_process(false).ok();
    let process = |name: &str| std::env::var(name).ok();
    profile_config_values_with_managed_at(home, lookup, &process, scope.as_ref())
}

/// [`profile_config_values_with_lookup_at`] with an explicit managed
/// scope (tests inject all three maps here; production discovers).
/// `lookup` expands the user layers; `process` expands the managed
/// YAML alone (the real launch lookup, independent of the profile
/// file, so user-controlled values can never shadow managed
/// literals). A missing profile config reads as an empty base when
/// the scope pins config, and as absent without one; a malformed or
/// non-mapping user file keeps the existing `None` behavior.
fn profile_config_values_with_managed_at(
    home: &Path,
    lookup: &dyn Fn(&str) -> Option<String>,
    process: &dyn Fn(&str) -> Option<String>,
    managed: Option<&hermes_config::managed_scope::ManagedScope>,
) -> Option<ProfileConfigValues> {
    let managed_present = managed.is_some_and(|scope| !scope.locked_config_paths().is_empty());
    let raw = match std::fs::read_to_string(home.join("config.yaml")) {
        Ok(text) => hermes_yaml::parse_yaml_to_value(&text).ok()?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !managed_present {
                return None;
            }
            serde_json::json!({})
        }
        Err(_) => return None,
    };
    if !raw.is_object() {
        return None;
    }
    let merged_user =
        hermes_config::expand_env_refs(&hermes_config::merge_with_defaults_under(&raw), lookup);
    let merged = match managed {
        Some(scope) => scope.apply(&merged_user, process),
        None => merged_user,
    };
    let managed_value = managed
        .map(|scope| scope.normalized_config())
        .unwrap_or_else(|| serde_json::json!({}));
    Some(ProfileConfigValues {
        raw,
        merged,
        managed: managed_value,
    })
}

fn profile_config_values_at(home: &Path) -> Option<ProfileConfigValues> {
    let lookup = env_expansion_lookup_at(home);
    profile_config_values_with_lookup_at(home, &lookup)
}

/// [`profile_config_values_at`] with a [`ProfileSecrets`] snapshot
/// as the expansion source (profile-scoped resolution only: the
/// snapshot's load already applied the captured-env-over-`.env`
/// precedence; names it does not carry stay unresolved literal
/// references for callers to fail closed on, never silently
/// resolved from the live process environment).
fn profile_config_values_with_secrets_at(
    home: &Path,
    secrets: &ProfileSecrets,
) -> Option<ProfileConfigValues> {
    profile_config_values_with_lookup_at(home, &|name: &str| secrets.get(name).map(str::to_owned))
}

/// One home's parsed `config.yaml` with upstream `DEFAULT_CONFIG`
/// deep-merged underneath the file values (Python `load_config`
/// semantics) and `${VAR}` references expanded (see
/// [`ProfileConfigValues`]): file values win, missing keys keep
/// their upstream defaults, and the file itself is never rewritten
/// on read. `None` when the file is unparseable or not a mapping,
/// or missing without a managed scope — the pre-merge readers'
/// behavior for those shapes.
fn merged_profile_config_at(home: &Path) -> Option<serde_json::Value> {
    profile_config_values_at(home).map(|values| values.merged)
}

/// `model.base_url` from one home's `config.yaml` (trimmed,
/// non-empty). Only the OpenAI wire falls through to it (see
/// `resolve_judge_base`); Anthropic/Codex chat wires use their
/// provider defaults so a chat endpoint can never poison them.
pub fn config_base_url_at(home: &Path) -> Option<String> {
    let value = merged_profile_config_at(home)?;
    let base = value.get("model")?.get("base_url")?.as_str()?.trim();
    (!base.is_empty()).then(|| base.to_owned())
}

/// `model.base_url` from a parsed profile config, only when
/// `model.provider` resolves via [`native_provider_wire`] to
/// [`JudgeWire::Anthropic`]. Prevents another provider's relay
/// endpoint (e.g. OpenAI/OpenRouter) from leaking onto Anthropic
/// requests and receiving Anthropic credentials.
fn configured_anthropic_base_url(config: Option<&serde_json::Value>) -> Option<&str> {
    let model = config?.get("model")?;
    let provider = model.get("provider")?.as_str()?;
    if native_provider_wire(provider) != Some(JudgeWire::Anthropic) {
        return None;
    }
    model
        .get("base_url")?
        .as_str()
        .map(str::trim)
        .filter(|base| !base.is_empty())
}

/// `model.provider` from one home's `config.yaml` (map form only,
/// trimmed, non-empty). This is the configured chat-routing key:
/// an explicit model prefix beats it in [`chat_wire_for`], and it
/// beats bare-model inference.
pub fn config_model_provider_at(home: &Path) -> Option<String> {
    let value = merged_profile_config_at(home)?;
    let provider = value.get("model")?.get("provider")?.as_str()?.trim();
    (!provider.is_empty()).then(|| provider.to_owned())
}

/// `terminal.backend` from one home's `config.yaml` (trimmed,
/// non-empty; `local` when unset/invalid — the only backend
/// this build's terminal tool registers for).
pub fn config_terminal_backend_at(home: &Path) -> String {
    merged_profile_config_at(home)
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
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
    "persistent",
];

pub fn config_reasoning_effort_at(home: &Path) -> Option<String> {
    let word = saved_reasoning_effort_at(home)?;
    if word == "persistent" {
        let model = config_model_at(home)?;
        reasoning_effort_for_chat_route(&model, home, &ProfileSecrets::default(), Some(&word))
    } else {
        Some(word)
    }
}

/// Keep a preference until the final model override and endpoint are known.
/// A caller preparing a turn must apply the route gate before sending it.
pub fn saved_reasoning_effort_at(home: &Path) -> Option<String> {
    let values = profile_config_values_at(home)?;
    match values.merged.get("agent")?.get("reasoning_effort")? {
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
    let values = profile_config_values_at(home)?;
    let tier = values
        .merged
        .get("agent")?
        .get("service_tier")?
        .as_str()?
        .trim();
    matches!(tier, "priority" | "ultrafast").then(|| tier.to_owned())
}

/// Process-env keys the resolution plumbing reads: the transport
/// keys, `BRAVE_SEARCH_API_KEY` plus the Tavily/Exa key and base-URL
/// envs (web search; resolved per profile, never borrowed ambient),
/// `AUXILIARY_VISION_MODEL` (vision aux model), the media
/// generation provider keys (`FAL_KEY`, `DEEPINFRA_API_KEY`,
/// `XAI_API_KEY`, `OPENROUTER_API_KEY`, `KREA_API_KEY`; the
/// image/video handlers receive them only as resolved endpoint
/// config, never values at dispatch), plus
/// `HERMES_NO_TERMINAL_TOOL` (terminal registration) and
/// `SUDO_PASSWORD` (sudo-stdin presence). Only these and
/// [`MESSAGING_ENV_KEYS`] are captured
/// into a [`ProcessEnvSnapshot`]: the daemon holds other variables
/// (tokens for unrelated surfaces) in the real process env only,
/// never copied into per-profile secret snapshots. Capturing the
/// two gating keys is what lets a snapshot-backed caller resolve
/// them per profile (`.env` layer included) instead of reading
/// live process env at dispatch time.
pub const CAPTURED_ENV_KEYS: [&str; 36] = [
    "OPENAI_API_KEY",
    "HERMES_LLM_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "HERMES_LLM_BASE_URL",
    "HERMES_LLM_MODEL",
    "HERMES_NO_TERMINAL_TOOL",
    "SUDO_PASSWORD",
    "BRAVE_SEARCH_API_KEY",
    "TAVILY_API_KEY",
    "EXA_API_KEY",
    "TAVILY_BASE_URL",
    "EXA_BASE_URL",
    "SEARXNG_URL",
    "KEENABLE_API_KEY",
    "FIRECRAWL_API_KEY",
    "FIRECRAWL_API_URL",
    "PERPLEXITY_API_KEY",
    "PERPLEXITY_BASE_URL",
    "FIRECRAWL_GATEWAY_URL",
    "PERPLEXITY_GATEWAY_URL",
    "TOOL_GATEWAY_DOMAIN",
    "TOOL_GATEWAY_SCHEME",
    "TOOL_GATEWAY_USER_TOKEN",
    "CONNECTOR_GATEWAY_URL",
    "NOUS_PORTAL_BASE_URL",
    "NOUS_IMAGE_MODEL",
    "FAL_GATEWAY_URL",
    "KREA_GATEWAY_URL",
    "AUXILIARY_VISION_MODEL",
    "FAL_KEY",
    "DEEPINFRA_API_KEY",
    "XAI_API_KEY",
    "OPENROUTER_API_KEY",
    "KREA_API_KEY",
];

/// How long after a turn starts a Telegram text or voice follow-up
/// waits for the next turn instead of steering or interrupting, in
/// seconds. Read from the startup snapshot, never from live env.
pub const TELEGRAM_FOLLOWUP_GRACE_KEY: &str = "HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS";

/// Messaging settings the daemon's platform factories read, captured
/// in the same startup snapshot as [`CAPTURED_ENV_KEYS`] (a separate
/// slice so that list keeps its order and length). They reach only
/// the default profile: the daemon gives named profiles an isolated
/// snapshot, so a shell bot token can never start a second bot. Python
/// also reads `TELEGRAM_WEBHOOK_HOST` and `TELEGRAM_WEBHOOK_PORT`; the
/// daemon serves webhooks on its own gateway listener, so they are
/// deliberately not captured.
pub const MESSAGING_ENV_KEYS: [&str; 16] = [
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_WEBHOOK_URL",
    "TELEGRAM_WEBHOOK_SECRET",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_GROUP_ALLOWED_USERS",
    "TELEGRAM_GROUP_ALLOWED_CHATS",
    "GATEWAY_ALLOWED_USERS",
    "TELEGRAM_ALLOW_ALL_USERS",
    "GATEWAY_ALLOW_ALL_USERS",
    "TELEGRAM_REQUIRE_MENTION",
    "TELEGRAM_FREE_RESPONSE_CHATS",
    "TELEGRAM_REPLY_TO_MODE",
    "TELEGRAM_HOME_CHANNEL",
    "TELEGRAM_HOME_CHANNEL_NAME",
    "TELEGRAM_HOME_CHANNEL_THREAD_ID",
    TELEGRAM_FOLLOWUP_GRACE_KEY,
];

/// Discord settings the daemon's platform factories read, captured in
/// the same startup snapshot as [`CAPTURED_ENV_KEYS`] (separate slices
/// so those lists keep their order and length). Names follow the plan
/// 02 Configuration convention: the uppercase option name prefixed by
/// `DISCORD_`. They reach only the default profile: the daemon gives
/// named profiles an isolated snapshot, so a shell bot token can never
/// start a second bot.
pub const DISCORD_ENV_KEYS: [&str; 26] = [
    "DISCORD_BOT_TOKEN",
    "DISCORD_ACCOUNT_ID",
    "DISCORD_REQUIRE_MENTION",
    "DISCORD_AUTO_THREAD",
    "DISCORD_THREAD_REQUIRE_MENTION",
    "DISCORD_DISABLE_DMS",
    "DISCORD_FREE_RESPONSE_AUTO_THREAD",
    "DISCORD_ALLOWED_CHANNELS",
    "DISCORD_IGNORED_CHANNELS",
    "DISCORD_FREE_RESPONSE_CHANNELS",
    "DISCORD_NO_THREAD_CHANNELS",
    "DISCORD_MAX_ATTACHMENT_BYTES",
    "DISCORD_COMMAND_SYNC_POLICY",
    "DISCORD_MISSED_MESSAGE_BACKFILL",
    "DISCORD_MISSED_MESSAGE_BACKFILL_CHANNELS",
    "DISCORD_MISSED_MESSAGE_BACKFILL_WINDOW_SECONDS",
    "DISCORD_MISSED_MESSAGE_BACKFILL_LIMIT",
    "DISCORD_MISSED_MESSAGE_BACKFILL_MAX_DISPATCHES",
    "DISCORD_HOME_CHANNEL",
    "DISCORD_HOME_CHANNEL_THREAD_ID",
    "DISCORD_HOME_CHANNEL_NAME",
    "DISCORD_ALLOWED_USERS",
    "DISCORD_ALLOW_ALL_USERS",
    "DISCORD_ALLOW_BOTS",
    "DISCORD_REPLY_TO_MODE",
    "DISCORD_UNAUTHORIZED_DM_BEHAVIOR",
];

/// Slack settings, same layering and convention as
/// [`DISCORD_ENV_KEYS`] with the `SLACK_` prefix.
pub const SLACK_ENV_KEYS: [&str; 24] = [
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "SLACK_SIGNING_SECRET",
    "SLACK_ACCOUNT_ID",
    "SLACK_REQUIRE_MENTION",
    "SLACK_REPLY_IN_THREAD",
    "SLACK_DM_TOP_LEVEL_THREADS_AS_SESSIONS",
    "SLACK_THREAD_REQUIRE_MENTION",
    "SLACK_STRICT_MENTION",
    "SLACK_IGNORE_OTHER_USER_MENTIONS",
    "SLACK_THREAD_FOLLOWUP_SILENCE",
    "SLACK_DISABLE_DMS",
    "SLACK_ALLOWED_CHANNELS",
    "SLACK_IGNORED_CHANNELS",
    "SLACK_FREE_RESPONSE_CHANNELS",
    "SLACK_REQUIRE_MENTION_CHANNELS",
    "SLACK_HOME_CHANNEL",
    "SLACK_HOME_CHANNEL_THREAD_ID",
    "SLACK_HOME_CHANNEL_NAME",
    "SLACK_ALLOWED_USERS",
    "SLACK_ALLOW_ALL_USERS",
    "SLACK_ALLOW_BOTS",
    "SLACK_REPLY_TO_MODE",
    "SLACK_UNAUTHORIZED_DM_BEHAVIOR",
];

/// Matrix settings, same layering and convention as
/// [`DISCORD_ENV_KEYS`] with the `MATRIX_` prefix (`MATRIX_HOME_ROOM`
/// for the home room, `MATRIX_HOMESERVER_URL` as the alternate
/// homeserver name, `MATRIX_ENCRYPTION` as the legacy e2ee alias).
pub const MATRIX_ENV_KEYS: [&str; 28] = [
    "MATRIX_ACCESS_TOKEN",
    "MATRIX_PASSWORD",
    "MATRIX_DEVICE_ID",
    "MATRIX_HOMESERVER",
    "MATRIX_HOMESERVER_URL",
    "MATRIX_USER_ID",
    "MATRIX_ALLOW_GROUP_ROOMS",
    "MATRIX_ALLOWED_ROOMS",
    "MATRIX_PROCESS_NOTICES",
    "MATRIX_MAX_MESSAGE_LENGTH",
    "MATRIX_REQUIRE_MENTION",
    "MATRIX_AUTO_THREAD",
    "MATRIX_THREAD_REQUIRE_MENTION",
    "MATRIX_DM_AUTO_THREAD",
    "MATRIX_DM_MENTION_THREADS",
    "MATRIX_FREE_RESPONSE_ROOMS",
    "MATRIX_SESSION_SCOPE",
    "MATRIX_CATCH_UP_WINDOW_SECONDS",
    "MATRIX_REACTIONS",
    "MATRIX_MAX_MEDIA_BYTES",
    "MATRIX_E2EE_MODE",
    "MATRIX_ENCRYPTION",
    "MATRIX_HOME_ROOM",
    "MATRIX_ALLOWED_USERS",
    "MATRIX_ALLOW_ALL_USERS",
    "MATRIX_ALLOW_BOTS",
    "MATRIX_REPLY_TO_MODE",
    "MATRIX_UNAUTHORIZED_DM_BEHAVIOR",
];

/// Captured value for one key: `Some(value)` when readable UTF-8,
/// `Some("")` when the variable is present but not UTF-8, `None`
/// when unset. The empty sentinel preserves the pre-snapshot
/// `var_os` presence discipline byte-for-byte: under the old
/// load-if-absent `.env` layering a non-UTF8 shell value blocked
/// the `.env` layer for that key, while `std::env::var` based
/// resolution then read it as missing — so downstream empty
/// filtering fails loudly instead of silently using the `.env`
/// value. (Set-but-empty shell values already captured as `""`
/// behave identically.)
fn captured_value(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(value) => Some(value),
        Err(_) if std::env::var_os(key).is_some() => Some(String::new()),
        Err(_) => None,
    }
}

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
    /// Capture the [`CAPTURED_ENV_KEYS`], [`MESSAGING_ENV_KEYS`],
    /// [`DISCORD_ENV_KEYS`], [`SLACK_ENV_KEYS`] and
    /// [`MATRIX_ENV_KEYS`] currently set in the process environment. A
    /// present-but-non-UTF8 value captures as set-but-empty (see
    /// `captured_value`), never as unset.
    pub fn capture() -> Self {
        Self::capture_with(captured_value)
    }

    /// [`Self::capture`] over an explicit lookup, so the key set is
    /// testable without touching the real process environment.
    fn capture_with(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let vars = CAPTURED_ENV_KEYS
            .iter()
            .chain(MESSAGING_ENV_KEYS.iter())
            .chain(DISCORD_ENV_KEYS.iter())
            .chain(SLACK_ENV_KEYS.iter())
            .chain(MATRIX_ENV_KEYS.iter())
            .filter_map(|key| lookup(key).map(|v| ((*key).to_owned(), v)))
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
/// nothing. The file layer parses with
/// [`hermes_config::parse_literal_dotenv`]
/// (no `$VAR` interpolation from live env). Resolution reads only
/// this struct (via `get`); nothing here prints values. Snapshot
/// values are resolution inputs only: arbitrary `.env` variables
/// beyond the named resolution keys never leak into subprocess
/// environments (the terminal tool inherits the real process env,
/// not this snapshot).
#[derive(Clone, Default)]
pub struct ProfileSecrets {
    vars: std::collections::HashMap<String, String>,
    /// Provider chosen for this one turn (a scheduled job's pin), kept apart
    /// from the model id so that the id reaches the provider unchanged.
    provider_pin: Option<String>,
    /// Endpoint chosen for this one turn, whichever provider serves it.
    base_url_pin: Option<String>,
    /// Reasoning effort chosen for this one turn (a scheduled job's
    /// pin). Private and never rendered: no `Debug` impl prints it,
    /// and it never enters the process environment.
    reasoning_effort_pin: Option<String>,
}

impl ProfileSecrets {
    /// Resolve `profile_home`'s `.env` (then `python_root`'s, when
    /// given) against an already-captured process-env snapshot.
    /// The file layer is re-read on every call, so a profile whose
    /// `.env` rotates keys is picked up on the next turn; the env
    /// fallback never changes after capture.
    pub fn load(env: &ProcessEnvSnapshot, profile_home: &Path, python_root: Option<&Path>) -> Self {
        let scope = hermes_config::managed_scope::ManagedScope::from_process(false).ok();
        Self::load_with_managed_scope(env, profile_home, python_root, scope.as_ref())
    }

    /// [`load`](Self::load) with an explicit managed scope (tests
    /// inject one; production discovers). Managed env keys overlay
    /// last — after the profile/python file layers and the captured
    /// process env — and stay in the snapshot. Managed values are
    /// never written back to the process environment nor passed
    /// wholesale to a terminal subprocess.
    pub fn load_with_managed_scope(
        env: &ProcessEnvSnapshot,
        profile_home: &Path,
        python_root: Option<&Path>,
        managed: Option<&hermes_config::managed_scope::ManagedScope>,
    ) -> Self {
        let mut vars: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for home in std::iter::once(profile_home).chain(python_root) {
            // Non-UTF8 file bytes fail `read_to_string` and the
            // whole file contributes nothing — the pre-snapshot
            // behavior, kept byte-faithful (no lossy salvage).
            let Ok(text) = std::fs::read_to_string(home.join(".env")) else {
                continue;
            };
            for (key, value) in hermes_config::parse_literal_dotenv(&text) {
                vars.entry(key).or_insert(value);
            }
        }
        for (key, value) in &env.vars {
            vars.insert(key.clone(), value.clone());
        }
        if let Some(scope) = managed {
            vars.extend(scope.env().iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        Self {
            vars,
            provider_pin: None,
            base_url_pin: None,
            reasoning_effort_pin: None,
        }
    }

    /// Route every chat transport built from this snapshot to `provider`.
    pub fn with_provider_pin(mut self, provider: Option<&str>) -> Self {
        self.provider_pin = provider.map(str::to_owned);
        self
    }

    /// Send every chat transport built from this snapshot to `base_url`.
    pub fn with_base_url_pin(mut self, base_url: Option<&str>) -> Self {
        self.base_url_pin = base_url
            .map(str::trim)
            .filter(|base| !base.is_empty())
            .map(str::to_owned);
        self
    }

    /// Pin this turn's reasoning effort (a scheduled job's level,
    /// already validated by the store). An explicit `none` travels
    /// intact and disables reasoning on the wire.
    pub fn with_reasoning_effort_pin(mut self, effort: Option<&str>) -> Self {
        self.reasoning_effort_pin = effort.map(str::to_owned);
        self
    }

    /// This turn's reasoning pin, if the caller attached one.
    pub fn reasoning_effort_pin(&self) -> Option<&str> {
        self.reasoning_effort_pin.as_deref()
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
    let values = profile_config_values_at(home)?;
    let model = values.merged.get("model")?;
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

/// Default direct OpenAI API base for judge transports.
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
/// the resolved judge model (aux model else chat model) through
/// the same inference the chat path uses
/// ([`chat_wire_for_model`]): `anthropic/` prefix or bare
/// `claude*` routes Anthropic, an explicit `openai-codex/` or
/// `codex/` prefix routes Codex (a plain `gpt-*` name never
/// infers Codex — it overlaps the chat wire), everything else
/// OpenAI chat. Unknown providers route nowhere.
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
    if provider.trim().is_empty() || provider.trim().eq_ignore_ascii_case("auto") {
        Some(chat_wire_for_model(resolved_model))
    } else {
        native_provider_wire(provider)
    }
}

fn native_provider_wire(provider: &str) -> Option<JudgeWire> {
    match native_provider_slug(provider)? {
        "anthropic" => Some(JudgeWire::Anthropic),
        "openai-codex" => Some(JudgeWire::Codex),
        "openai" => Some(JudgeWire::OpenAi),
        _ => None,
    }
}

/// Chat wire inference from the model name alone (no configured
/// provider): `anthropic/` prefix or bare `claude*` routes
/// Anthropic, `openai-codex/` or `codex/` prefix routes Codex,
/// everything else selects the OpenAI API-key route, whose base URL
/// determines the request protocol.
pub fn chat_wire_for_model(model: &str) -> JudgeWire {
    if let Some(wire) = explicit_prefix_wire(model) {
        return wire;
    }
    let lower = model.trim().to_ascii_lowercase();
    let bare = lower.rsplit('/').next().unwrap_or(&lower);
    if bare.starts_with("claude") {
        JudgeWire::Anthropic
    } else {
        JudgeWire::OpenAi
    }
}

/// Wire named by an explicit `slug/model` prefix on the model
/// string itself (`anthropic/...`, `openai-codex/...`, `codex/...`,
/// `openai/...`, `claude/...`), case-insensitive. `None` for bare
/// model names and unknown heads — those are inference territory
/// ([`chat_wire_for_model`]), not an explicit choice.
fn explicit_prefix_wire(model: &str) -> Option<JudgeWire> {
    let (head, _) = split_model_prefix(model)?;
    native_provider_wire(head)
}

/// Resolve one named provider tier (`explicit` override or
/// configured `model.provider`): `None`/empty/`auto` abstains,
/// known names map to their wire, unknown names are an error —
/// fail-closed, never a silent OpenAI fallback. The error names
/// the provider only (provider names are not credentials).
fn named_chat_wire(provider: Option<&str>) -> Result<Option<JudgeWire>, String> {
    let Some(provider) = provider.map(str::trim).filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    if provider.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    native_provider_wire(provider).map(Some).ok_or_else(|| {
        format!(
            "chat provider '{}' is not available in this build \
             (supported: openai, anthropic, openai-codex)",
            provider.to_ascii_lowercase()
        )
    })
}

/// Full chat provider routing, highest precedence first:
///
/// 1. an explicit provider override (`--provider`, aux slot
///    provider) — [`named_chat_wire`] semantics, unknown errors;
/// 2. an explicit known-wire slug prefix on the model string
///    (`anthropic/claude-x` picked for one session/turn) —
///    [`explicit_prefix_wire`];
/// 3. the configured `model.provider` — [`named_chat_wire`]
///    semantics, unknown errors;
/// 4. model-prefix inference via [`chat_wire_for_model`] (which,
///    unlike the judge helper, can infer Codex), covering bare
///    `claude*` names and the OpenAI default.
///
/// `auto`/empty abstains at tiers 1 and 3.
pub fn chat_wire_for_at(
    explicit_provider: Option<&str>,
    configured_provider: Option<&str>,
    model: &str,
) -> Result<JudgeWire, String> {
    if let Some(wire) = named_chat_wire(explicit_provider)? {
        return Ok(wire);
    }
    if let Some(wire) = explicit_prefix_wire(model) {
        return Ok(wire);
    }
    if let Some(wire) = named_chat_wire(configured_provider)? {
        return Ok(wire);
    }
    Ok(chat_wire_for_model(model))
}

/// Chat provider routing with no explicit override: an explicit
/// known-wire slug prefix on the model wins over the configured
/// `model.provider` for that turn; the configured provider still
/// wins for bare model names; `auto`/no-config infers from the
/// model via [`chat_wire_for_model`]. An unknown named configured
/// provider on a bare model is an error — fail-closed, never a
/// silent OpenAI fallback.
pub fn chat_wire_for(configured_provider: Option<&str>, model: &str) -> Result<JudgeWire, String> {
    chat_wire_for_at(None, configured_provider, model)
}

/// Canonical slug for a known-wire explicit model prefix
/// (`anthropic/...`, `claude/...`, `openai-codex/...`, `codex/...`,
/// `openai/...`), via the same [`explicit_prefix_wire`] the chat
/// route uses. `None` for bare names and unknown heads.
fn explicit_known_prefix_slug(model: &str) -> Option<&'static str> {
    let (prefix, _) = split_model_prefix(model)?;
    native_provider_slug(prefix)
}

fn model_has_colon_tag(model: &str) -> bool {
    model
        .split_once(':')
        .is_some_and(|(prefix, name)| !prefix.contains('/') && !name.trim().is_empty())
}

/// Resolved-route provider slug shared by chat listing: the same
/// precedence the chat route applies ([`chat_wire_for_at`], tiers
/// 2–4) — an explicit known-wire model prefix beats the
/// configured `model.provider`, which beats bare-model inference.
/// Listing-only fallthroughs keep their old honest shapes: an
/// unknown named configured provider passes through as its slug,
/// an unknown `slug/...` prefix passes through as the slug, bare
/// `claude*` infers `anthropic`, else `openai`. Unlike
/// [`chat_wire_for`] nothing here errors.
pub fn resolved_route_provider_at(home: &Path, model: &str) -> String {
    if model_has_colon_tag(model)
        && let Ok(route) = chat_route_at(model, home, &ProfileSecrets::default(), None)
    {
        return route.wire.label().to_owned();
    }
    let configured = config_model_provider_at(home);
    if let Some(oauth) = oauth_route_provider(None, model, configured.as_deref()) {
        return oauth.slug().to_owned();
    }
    if let Some(slug) = explicit_known_prefix_slug(model) {
        return slug.to_owned();
    }
    if let Some(provider) = configured {
        let slug = provider.trim().to_lowercase();
        if !slug.is_empty() && slug != "auto" {
            return native_provider_slug(&slug).map_or(slug, str::to_owned);
        }
    }
    let lower = model.trim().to_lowercase();
    if let Some((prefix, _rest)) = lower.split_once('/') {
        if prefix.is_empty() || prefix == "openai" {
            return "openai".to_owned();
        }
        return prefix.to_owned();
    }
    if lower.starts_with("claude") {
        return "anthropic".to_owned();
    }
    "openai".to_owned()
}

/// Effective provider slug for model listing (see
/// [`resolved_route_provider_at`]).
pub fn effective_model_provider_at(home: &Path, model: &str) -> String {
    resolved_route_provider_at(home, model)
}

/// Model listing for one home's effective provider: resolves the
/// slug ([`effective_model_provider_at`]), then the wire's key and
/// base through the same judge resolution the chat path uses, and
/// lists via the shared `hermes-llm` listing (live when a key is
/// configured, fail-soft curated otherwise). Blocking: call from
/// a blocking thread, never inside a tokio runtime task. Key
/// values never appear in the returned listing.
pub fn model_listing_at(
    home: &Path,
    secrets: &ProfileSecrets,
    model: &str,
) -> hermes_llm::ModelListing {
    let slug = effective_model_provider_at(home, model);
    model_listing_for_provider_at(home, secrets, &slug, model)
}

/// Model listing for one explicitly named provider slug (the
/// `--provider` form of `hermes model` and `/model --provider`):
/// same key/base resolution through the judge wires as
/// [`model_listing_at`]. An empty or `auto` slug falls back to
/// the effective provider for `model`. Blocking; key values
/// never appear in the returned listing.
pub fn model_listing_for_provider_at(
    home: &Path,
    secrets: &ProfileSecrets,
    provider_slug: &str,
    model: &str,
) -> hermes_llm::ModelListing {
    let requested = provider_slug.trim().to_lowercase();
    let slug = if requested.is_empty() || requested == "auto" {
        effective_model_provider_at(home, model)
    } else {
        requested
    };
    let wire = native_provider_wire(&slug);
    let (key, base) = match wire {
        Some(wire) => (
            resolve_judge_key(wire, "", home, secrets),
            resolve_judge_base(wire, "", home, secrets),
        ),
        None => (None, String::new()),
    };
    let current = if wire.is_some() {
        normalize_model_for_provider(model, &slug)
    } else {
        model.rsplit('/').next().unwrap_or(model).into()
    };
    let mut listing =
        hermes_llm::list_provider_models_blocking(&slug, &base, key.as_deref(), &current);
    apply_route_context_pin(home, &mut listing, model);
    listing
}

/// Canonical provider identity for route matching: native
/// slugs fold to their canonical name (`openai-api` →
/// `openai`); anything else compares trimmed-lowercase.
fn listing_provider_key(provider: &str) -> String {
    let trimmed = provider.trim().to_ascii_lowercase();
    native_provider_slug(&trimmed).map_or_else(|| trimmed.clone(), str::to_owned)
}

/// Slugify a `custom_providers` entry name the way provider
/// slugs are derived from it (`My API` → `my-api`).
fn slugify_provider_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Positive `custom_providers[].models.<id>.context_length`
/// pin for the route `(provider, model_id)`, when an entry
/// naming that provider carries one for that model.
fn custom_provider_context_pin(home: &Path, provider: &str, model_id: &str) -> Option<usize> {
    let config = merged_profile_config_at(home)?;
    let entries = config.get("custom_providers")?.as_array()?;
    let want = listing_provider_key(provider);
    let positive = |value: &serde_json::Value| {
        value
            .as_u64()
            .or_else(|| {
                value
                    .get("context_length")
                    .and_then(serde_json::Value::as_u64)
            })
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
    };
    for entry in entries {
        let name = entry
            .get("name")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        if listing_provider_key(&slugify_provider_name(name)) != want
            && !name.trim().eq_ignore_ascii_case(provider)
        {
            continue;
        }
        let Some(models) = entry.get("models") else {
            continue;
        };
        for key in [model_id, model_id.rsplit('/').next().unwrap_or(model_id)] {
            if let Some(window) = models.get(key).and_then(positive) {
                return Some(window);
            }
        }
    }
    None
}

/// Apply the configured route's context pin to its listing
/// row: a positive `custom_providers` pin wins, then the
/// row's own (endpoint/curated) size stands, then a verified
/// offline OpenAI size fills a route-matched row only. Rows
/// of any other provider — and non-route rows — keep exactly
/// the sizes the listing reported.
fn apply_route_context_pin(home: &Path, listing: &mut hermes_llm::ModelListing, model: &str) {
    let route_provider = resolved_route_provider_at(home, model);
    if listing_provider_key(&listing.provider) != listing_provider_key(&route_provider) {
        return;
    }
    let normalized = if native_provider_wire(&listing.provider).is_some() {
        normalize_model_for_provider(model, &listing.provider).into_owned()
    } else {
        model.rsplit('/').next().unwrap_or(model).trim().to_owned()
    };
    let Some(row) = listing.models.iter_mut().find(|m| m.id == normalized) else {
        return;
    };
    if let Some(pin) = custom_provider_context_pin(home, &route_provider, &normalized) {
        row.context_length = Some(pin);
    } else if row.context_length.is_none()
        && native_provider_slug(&route_provider) == Some("openai")
    {
        row.context_length = hermes_llm::OPENAI_CURATED_MODELS
            .iter()
            .find(|(name, _)| *name == normalized)
            .map(|(_, window)| *window);
    }
}

pub fn judge_env_key(envs: &[&str], secrets: &ProfileSecrets) -> Option<String> {
    // A blank preferred alias falls through to the next alias: a
    // set-but-empty `OPENAI_API_KEY` must not mask a usable
    // `HERMES_LLM_API_KEY` (each candidate is trimmed and skipped
    // when empty, instead of filtering only after the first hit).
    envs.iter().find_map(|name| {
        secrets
            .get(name)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    })
}

/// Codex judge key: the profile's own `auth.json`
/// `providers.openai-codex` OAuth access token (the codex provider
/// profile declares no env vars). Absent or unreadable means no
/// judge — never a fake credential, and no refresh dance here.
pub fn codex_oauth_key(profile_home: &Path) -> Option<String> {
    let value = read_codex_store(profile_home)?;
    codex_access_token(codex_provider_state(&value)?).map(str::to_owned)
}

fn read_codex_store(profile_home: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(profile_home.join("auth.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn codex_provider_state(store: &serde_json::Value) -> Option<&serde_json::Value> {
    store.get("providers")?.get("openai-codex")
}

fn codex_access_token(state: &serde_json::Value) -> Option<&str> {
    for object in [state.get("tokens"), Some(state)].into_iter().flatten() {
        for field in ["access_token", "accessToken", "api_key"] {
            if let Some(token) = object
                .get(field)
                .and_then(serde_json::Value::as_str)
                .filter(|k| !k.trim().is_empty())
            {
                return Some(token);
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
        return crate::curator_fork::expand_aux_api_key(aux_key, secrets)
            .ok()
            .filter(|v| !v.is_empty());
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
        JudgeWire::OpenAi => {
            OpenAiChatConfig::new(base_url, Some(key.into()), Some(model.to_owned()))
                .into_transport()
        }
        JudgeWire::Anthropic => Arc::new(AnthropicTransport::new(AnthropicConfig::new(
            base_url,
            Some(key.into()),
            Some(model.to_owned()),
        ))),
        JudgeWire::Codex => {
            // Callers with an explicit relay key resolve it together with its
            // endpoint through make_aux_judge_transport.
            let profile_oauth = !is_official_codex_base_url(&base_url)
                || codex_oauth_key(profile_home).as_deref() == Some(key.as_str());
            make_codex_transport(base_url, key, model, profile_home, profile_oauth)
        }
    }
}

/// Native-OAuth Anthropic transport for a dashboard-login (`hermes_pkce`)
/// credential: Bearer auth on the native endpoint only. Construction
/// performs no HTTP call; a nonnative endpoint is refused here so the
/// caller excludes the rung instead of leaking the token off-origin.
fn make_anthropic_pkce_transport(
    base_url: String,
    secret: String,
    model: &str,
) -> Result<AnthropicTransport, TransportError> {
    AnthropicTransport::with_native_oauth(AnthropicConfig::new(
        base_url,
        Some(secret.into()),
        Some(model.to_owned()),
    ))
}

fn make_codex_transport(
    base_url: String,
    key: String,
    model: &str,
    profile_home: &Path,
    profile_oauth: bool,
) -> Arc<dyn Transport> {
    // openai-native pin (E2d): transport-scoped native web_search
    // swap. The transport gates the swap on the official Codex
    // backend, so the flag is inert on every other endpoint.
    let native_web_search = config_web_search_backend_at(profile_home).is_some_and(|pin| {
        let pin = pin.trim();
        pin.eq_ignore_ascii_case("openai-native") || pin.eq_ignore_ascii_case("openai_native")
    });
    let config = CodexConfig::new(
        base_url.clone(),
        Some(key.clone().into()),
        Some(model.to_owned()),
    )
    .with_native_web_search(native_web_search);
    if !profile_oauth {
        return Arc::new(CodexTransport::new(config));
    }
    let inner: Arc<dyn Transport> = Arc::new(CodexTransport::with_profile_oauth(config));
    if is_official_codex_base_url(&base_url) {
        Arc::new(CodexRefreshingTransport::new(
            inner,
            profile_home.to_path_buf(),
            key,
            base_url,
            model.to_owned(),
            native_web_search,
        ))
    } else {
        inner
    }
}

/// Resolve an auxiliary slot's key against its already-resolved endpoint.
/// A Codex relay is callable only with the slot's own key.
pub fn make_aux_judge_transport(
    wire: JudgeWire,
    base_url: String,
    aux_key: &str,
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> Option<Arc<dyn Transport>> {
    if wire == JudgeWire::Codex {
        let profile_oauth = aux_key.trim().is_empty();
        if profile_oauth && !is_official_codex_base_url(&base_url) {
            return None;
        }
        let key = resolve_judge_key(wire, aux_key, profile_home, secrets)?;
        return Some(make_codex_transport(
            base_url,
            key,
            model,
            profile_home,
            profile_oauth,
        ));
    }
    let key = resolve_judge_key(wire, aux_key, profile_home, secrets)?;
    Some(make_judge_transport(
        wire,
        base_url,
        key,
        model,
        profile_home,
    ))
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
/// `tokens`. A nested refresh field takes precedence over older aliases.
pub fn read_codex_refresh_token(profile_home: &Path) -> Option<String> {
    let value = read_codex_store(profile_home)?;
    hermes_store::auth_store::codex_refresh_token(codex_provider_state(&value)?).map(str::to_owned)
}

/// Persist refreshed Codex tokens to the profile's `auth.json`,
/// mirroring the daemon's `save_codex_tokens` exactly (singleton
/// state plus credential-pool sync: the `device_code` entry
/// always follows; a `manual:device_code` entry follows only when
/// it previously aliased the singleton token). The replacement is
/// created with private permissions under the shared writer lock.
pub fn persist_codex_tokens(
    profile_home: &Path,
    access_token: &str,
    refresh_token: &str,
) -> std::io::Result<()> {
    // Same single-transaction flock as pool persistence and the
    // dashboard auth store: a token refresh can never overwrite a
    // concurrent pool/dashboard update (or vice versa).
    let _lock = hermes_config::ConfigWriteLock::acquire(profile_home)
        .map_err(|e| std::io::Error::other(format!("codex token persistence lock: {e}")))?;
    let store = hermes_store::auth_store::read_for_codex_save(profile_home)?.unwrap_or_else(
        || serde_json::json!({ "version": 1, "providers": {}, "credential_pool": {} }),
    );
    write_codex_tokens(profile_home, store, access_token, refresh_token)
}

/// Write the auth store loaded under the caller's writer lock.
fn write_codex_tokens(
    profile_home: &Path,
    mut store: serde_json::Value,
    access_token: &str,
    refresh_token: &str,
) -> std::io::Result<()> {
    use serde_json::{Map, Value, json};
    let last_refresh = iso_from_unix_local(now_unix_secs().max(0) as u64);
    let path = profile_home.join("auth.json");
    let mut state = codex_provider_state(&store)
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
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid auth providers")
        })?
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
    let bytes = serde_json::to_vec_pretty(&store)?;
    hermes_config::atomic_write_with_mode(&path, &bytes, 0o600)
        .map_err(|e| std::io::Error::other(format!("codex token write: {e}")))
}

/// One Codex refresh attempt end to end: read the stored refresh
/// token, exchange it at the token endpoint, persist the rotated
/// pair if the stored grant still matches. If another writer changed
/// the login, return its access token instead. Token values never
/// appear in logs or errors.
pub async fn refresh_codex_judge_key(profile_home: &Path) -> Option<String> {
    refresh_codex_judge_key_with(profile_home, async |refresh| {
        hermes_llm::post_codex_refresh_token(CODEX_TOKEN_URL, CODEX_CLIENT_ID, refresh).await
    })
    .await
}

async fn refresh_codex_judge_key_with(
    profile_home: &Path,
    exchange: impl AsyncFnOnce(&str) -> Option<hermes_llm::CodexRefreshTokens>,
) -> Option<String> {
    let (old_refresh, old_access) = {
        let store = match hermes_store::auth_store::read_for_codex_refresh(profile_home) {
            Ok(store) => store?,
            Err(error) => {
                eprintln!("notice: Codex refresh could not read the profile auth store: {error}");
                return None;
            }
        };
        let login = codex_provider_state(&store)?;
        (
            hermes_store::auth_store::codex_refresh_token(login)?.to_owned(),
            codex_access_token(login).map(str::to_owned),
        )
    };
    let tokens = exchange(&old_refresh).await;
    match install_codex_refresh_off_thread(
        profile_home.to_path_buf(),
        old_refresh,
        old_access,
        tokens,
    )
    .await
    {
        Ok(key) => key,
        Err(error) => {
            eprintln!("notice: Codex refresh could not update the profile auth store: {error}");
            None
        }
    }
}

/// Finish a token exchange on a dedicated thread. The agent's async
/// interface does not require a particular runtime, and dropping the
/// caller must still let a successful exchange persist its rotation.
async fn install_codex_refresh_off_thread(
    home: PathBuf,
    old_refresh: String,
    old_access: Option<String>,
    tokens: Option<hermes_llm::CodexRefreshTokens>,
) -> std::io::Result<Option<String>> {
    let settled = crate::CancellationToken::new();
    let notify = settled.clone().drop_guard();
    let result = Arc::new(std::sync::Mutex::new(None));
    let worker_result = Arc::clone(&result);
    std::thread::Builder::new()
        .name("codex-refresh-install".to_owned())
        .spawn(move || {
            let _notify = notify;
            let installed =
                install_refreshed_codex_tokens(&home, &old_refresh, old_access.as_deref(), tokens);
            *worker_result.lock().expect("Codex install result lock") = Some(installed);
        })?;
    settled.cancelled().await;
    result
        .lock()
        .expect("Codex install result lock")
        .take()
        .ok_or_else(|| std::io::Error::other("Codex refresh installation worker stopped"))?
}

const CODEX_REFRESH_INSTALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

fn install_refreshed_codex_tokens(
    profile_home: &Path,
    old_refresh: &str,
    old_access: Option<&str>,
    tokens: Option<hermes_llm::CodexRefreshTokens>,
) -> std::io::Result<Option<String>> {
    // A rotated grant is single-use: once the endpoint answers with
    // a different nonempty refresh token, the install waits out the
    // writer instead of letting a timeout discard the rotation. No
    // exchange and unchanged grants keep bounded acquisition.
    let rotated = tokens
        .as_ref()
        .and_then(|t| t.refresh_token.as_deref())
        .is_some_and(|refresh| !refresh.is_empty() && refresh != old_refresh);
    let _lock = if rotated {
        hermes_config::ConfigWriteLock::acquire_waiting_for_writer(profile_home)
    } else if tokens.is_some() {
        hermes_config::ConfigWriteLock::acquire_with_timeout(
            profile_home,
            CODEX_REFRESH_INSTALL_TIMEOUT,
        )
    } else {
        hermes_config::ConfigWriteLock::acquire(profile_home)
    }
    .map_err(|e| std::io::Error::other(format!("codex token persistence lock: {e}")))?;
    let Some(store) = hermes_store::auth_store::read_for_codex_refresh(profile_home)? else {
        return Ok(None);
    };
    let Some(state) = codex_provider_state(&store) else {
        return Ok(None);
    };
    let current_access = codex_access_token(state);
    if hermes_store::auth_store::codex_refresh_token(state) != Some(old_refresh) {
        return Ok(current_access.map(str::to_owned));
    }
    let Some(tokens) = tokens else {
        return Ok(current_access
            .filter(|_| current_access != old_access)
            .map(str::to_owned));
    };
    // Only a rotation needs to replace a concurrent login that reused the grant.
    if tokens
        .refresh_token
        .as_deref()
        .is_none_or(|token| token == old_refresh)
        && current_access != old_access
    {
        return Ok(current_access.map(str::to_owned));
    }
    let refresh = tokens.refresh_token.as_deref().unwrap_or(old_refresh);
    write_codex_tokens(profile_home, store, &tokens.access_token, refresh)?;
    Ok(Some(tokens.access_token))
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

    fn on_response_metadata(
        &self,
        usage: Option<&serde_json::Value>,
        reasoning: &[serde_json::Value],
    ) {
        if let Some(observe) = self.inner {
            observe.on_response_metadata(usage, reasoning);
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
        native_web_search: bool,
    ) -> Self {
        let inner = crate::provider_refresh_transport::watch_login(
            inner,
            &profile_home,
            "openai-codex",
            &access_token,
        );
        let owner = profile_home.clone();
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
            rebuild: Arc::new(move |base_url, key, model| {
                crate::provider_refresh_transport::watch_login(
                    Arc::new(CodexTransport::with_profile_oauth(
                        CodexConfig::new(
                            base_url.to_owned(),
                            Some(key.to_owned().into()),
                            Some(model.to_owned()),
                        )
                        .with_native_web_search(native_web_search),
                    )) as Arc<dyn Transport>,
                    &owner,
                    "openai-codex",
                    key,
                )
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
        self.complete_observed(req, None).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.preflight().await;
        match self.current().complete_observed(req, observer).await {
            Ok(response) => Ok(response),
            Err(error) if is_codex_auth_failure(&error) => match self.try_refresh_once().await {
                Some(transport) => transport.complete_observed(req, observer).await,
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

use hermes_providers::{
    AttemptOutcome, CooldownKind, CredentialStatus, FailureOutcome, PoolEntryState, PoolStrategy,
};
use std::collections::{BTreeMap, HashMap};

/// One `auth.json` `credential_pool` entry resolved for transport
/// construction, carrying the full persisted pool state Python's
/// `PooledCredential` drives selection/cooldowns from
/// (`credential_pool.py:212`). `label` is the entry id/source
/// (never the secret); `secret` is the pooled credential;
/// `base_url` is the entry's own endpoint override when present.
/// `row_index` indexes the entry's row in the profile's
/// `auth.json` `credential_pool[<slug>]` array (`None` for an
/// env-seeded entry that exists only in memory this turn), which
/// is how locked persistence finds its row again without ever
/// writing a secret.
struct PoolCredential {
    label: String,
    secret: String,
    base_url: Option<String>,
    id: String,
    source: String,
    priority: i64,
    request_count: u64,
    status: CredentialStatus,
    last_status_at: Option<f64>,
    last_error_code: Option<u16>,
    last_error_reason: Option<String>,
    last_error_message: Option<String>,
    last_error_reset_at: Option<f64>,
    failure_reason: Option<String>,
    cooldown_kind: Option<CooldownKind>,
    transient_strikes: Option<u32>,
    transient_at: Option<f64>,
    model_cooldowns: BTreeMap<String, f64>,
    model_cooldown_kinds: BTreeMap<String, CooldownKind>,
    row_index: Option<usize>,
    /// Raw `id` field of the disk row, when the row carries one
    /// (the stable identity locked persistence matches on; the
    /// synthetic `id` fallback is row-order dependent and is
    /// never used for matching).
    row_id: Option<String>,
    /// Whether `priority` came from the persisted row (vs a
    /// seeded default): persisted priority wins over anthropic
    /// source rank on reload.
    priority_persisted: bool,
    /// Pool state exactly as loaded from the disk row (before
    /// sort renumbering or expiry clearing): the baseline locked
    /// persistence diffs against, so only fields this turn
    /// actually changed are written onto the current row.
    persist_baseline: Option<PoolEntryState>,
    /// Fingerprint of the inline `access_token`/`api_key` stored on
    /// the disk row (`None` for secret-less `env:` reference rows,
    /// which stay secret-less on disk even after runtime hydration).
    disk_secret_fingerprint: Option<String>,
}

impl std::fmt::Debug for PoolCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PoolCredential")
            .field("label", &self.label)
            .field("secret", &"<redacted>")
            .field("base_url", &self.base_url)
            .field("id", &self.id)
            .field("source", &self.source)
            .field("priority", &self.priority)
            .field("request_count", &self.request_count)
            .field("status", &self.status.as_str())
            .field("row_index", &self.row_index)
            .finish_non_exhaustive()
    }
}

impl PoolCredential {
    /// Python `_is_manual_source` (`credential_pool.py:369`):
    /// `manual` or `manual:<kind>` (trimmed, lowercased).
    fn is_manual(&self) -> bool {
        let source = self.source.trim().to_ascii_lowercase();
        source == "manual" || source.starts_with("manual:")
    }

    /// Project this credential's persisted state into the pure
    /// pool logic's [`PoolEntryState`] (no secret material crosses;
    /// `fingerprint` is the caller-assigned same-secret group key).
    fn state(&self, fingerprint: Option<String>) -> PoolEntryState {
        let mut state = PoolEntryState::new(self.id.clone(), self.priority);
        state.secret_fingerprint = fingerprint;
        state.request_count = self.request_count;
        state.status = self.status;
        state.last_status_at = self.last_status_at;
        state.last_error_code = self.last_error_code;
        state.last_error_reason = self.last_error_reason.clone();
        state.last_error_message = self.last_error_message.clone();
        state.last_error_reset_at = self.last_error_reset_at;
        state.failure_reason = self.failure_reason.clone();
        state.cooldown_kind = self.cooldown_kind;
        state.transient_strikes = self.transient_strikes;
        state.transient_at = self.transient_at;
        state.model_cooldowns.clone_from(&self.model_cooldowns);
        state
            .model_cooldown_kinds
            .clone_from(&self.model_cooldown_kinds);
        state
    }

    /// Write pure-logic state fields back onto this credential
    /// (secret, label, base URL, and row identity never change).
    fn apply_state(&mut self, state: &PoolEntryState) {
        self.priority = state.priority;
        self.request_count = state.request_count;
        self.status = state.status;
        self.last_status_at = state.last_status_at;
        self.last_error_code = state.last_error_code;
        self.last_error_reason.clone_from(&state.last_error_reason);
        self.last_error_message
            .clone_from(&state.last_error_message);
        self.last_error_reset_at = state.last_error_reset_at;
        self.failure_reason.clone_from(&state.failure_reason);
        self.cooldown_kind = state.cooldown_kind;
        self.transient_strikes = state.transient_strikes;
        self.transient_at = state.transient_at;
        self.model_cooldowns.clone_from(&state.model_cooldowns);
        self.model_cooldown_kinds
            .clone_from(&state.model_cooldown_kinds);
    }

    /// Stable identity for locked persistence (`None` for
    /// env-seeded entries with no disk row): the row's raw `id`
    /// when present, else source + a secret fingerprint
    /// (in-memory equality key only, never persisted), plus the
    /// as-loaded baseline state.
    fn row_identity(&self) -> Option<PoolRowIdentity> {
        self.row_index?;
        Some(PoolRowIdentity {
            row_id: self.row_id.clone(),
            label: self.label.clone(),
            source: self.source.clone(),
            secret_fingerprint: self.disk_secret_fingerprint.clone(),
            baseline: self
                .persist_baseline
                .clone()
                .unwrap_or_else(|| self.state(None)),
        })
    }
}

/// In-memory secret equality fingerprint (FNV-1a over the secret):
/// lets locked persistence recognize the same row after a reorder
/// without ever persisting or logging secret material. `None` for
/// an empty secret (secret-less `env:` reference rows match on
/// source instead).
fn pool_secret_fingerprint(secret: &str) -> Option<String> {
    let secret = secret.trim();
    if secret.is_empty() {
        return None;
    }
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in secret.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(format!("{hash:016x}"))
}

/// Stable cross-rewrite identity of one `auth.json` pool row plus
/// its as-loaded baseline (see [`PoolCredential::row_identity`]).
/// Carries no secret material.
#[derive(Debug, Clone)]
struct PoolRowIdentity {
    row_id: Option<String>,
    label: String,
    source: String,
    secret_fingerprint: Option<String>,
    baseline: PoolEntryState,
}

/// Caller-side same-secret group keys for `credentials`, in
/// parallel: entries sharing a non-empty secret share a key
/// (`pool-secret-group-<n>` by first-seen order), so pure-logic
/// failure marking finds siblings without the state ever holding
/// secret material. Secret-less entries get no key (they mark
/// only themselves).
fn pool_secret_fingerprints(credentials: &[PoolCredential]) -> Vec<Option<String>> {
    let mut groups: HashMap<&str, String> = HashMap::new();
    credentials
        .iter()
        .map(|credential| {
            if credential.secret.is_empty() {
                return None;
            }
            let group = groups.len();
            Some(
                groups
                    .entry(credential.secret.as_str())
                    .or_insert_with(|| format!("pool-secret-group-{group}"))
                    .clone(),
            )
        })
        .collect()
}

/// Credential-pool entries for `provider_slug` (`openai` /
/// `anthropic`) from the profile's `auth.json`, in priority
/// order (anthropic: manual-first re-ranked, then env-seeded
/// candidates appended by [`pool_candidates_at`]).
/// Upstream stores every pooled credential — OAuth access tokens
/// and manual API keys alike — in the entry's `access_token`
/// field (`api_key` is read as a fallback spelling). Entries
/// without a usable secret are skipped; a missing or unparseable
/// store reads as no pool. Secret values never appear in labels.
fn pool_credentials_at(profile_home: &Path, provider_slug: &str) -> Vec<PoolCredential> {
    let text = std::fs::read_to_string(profile_home.join("auth.json")).ok();
    let value: Option<serde_json::Value> =
        text.as_deref().and_then(|t| serde_json::from_str(t).ok());
    let Some(entries) = value
        .as_ref()
        .and_then(|v| v.get("credential_pool"))
        .and_then(|pool| pool.get(provider_slug))
        .and_then(serde_json::Value::as_array)
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        if !entry.is_object() {
            continue;
        }
        let source = pool_text_of(entry, &["source"]).unwrap_or_else(|| "manual".to_owned());
        let secret = pool_text_of(entry, &["access_token", "api_key"]);
        let disk_secret_fingerprint = secret.as_deref().and_then(pool_secret_fingerprint);
        // Secret-less rows cannot rung; `env:` reference rows are
        // the exception (hydrated later from the named variable).
        match &secret {
            Some(_) => {}
            None if source.starts_with("env:") => {}
            None => continue,
        }
        let id_from = pool_text_of(entry, &["id"]);
        let label = id_from
            .clone()
            .or_else(|| pool_text_of(entry, &["source"]))
            .unwrap_or_else(|| format!("pool-{index}"));
        let model_cooldowns: BTreeMap<String, f64> = entry
            .get("model_cooldowns")
            .and_then(serde_json::Value::as_object)
            .map(|obj| {
                obj.iter()
                    .filter_map(|(model, until)| until.as_f64().map(|u| (model.clone(), u)))
                    .collect()
            })
            .unwrap_or_default();
        let model_cooldown_kinds: BTreeMap<String, CooldownKind> = entry
            .get("model_cooldown_kinds")
            .and_then(serde_json::Value::as_object)
            .map(|obj| {
                obj.iter()
                    .filter_map(|(model, kind)| {
                        kind.as_str()
                            .and_then(|k| CooldownKind::parse(Some(k)))
                            .map(|k| (model.clone(), k))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut credential = PoolCredential {
            label,
            secret: secret.unwrap_or_default(),
            base_url: pool_text_of(entry, &["base_url", "inference_base_url"]),
            id: id_from
                .clone()
                .unwrap_or_else(|| format!("{provider_slug}-row-{index}")),
            source,
            priority: entry
                .get("priority")
                .and_then(serde_json::Value::as_i64)
                .unwrap_or(0),
            request_count: entry
                .get("request_count")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            status: match entry.get("last_status").and_then(serde_json::Value::as_str) {
                Some("exhausted") => CredentialStatus::Exhausted,
                Some("dead") => CredentialStatus::Dead,
                _ => CredentialStatus::Ok,
            },
            last_status_at: pool_timestamp_of(entry.get("last_status_at")),
            last_error_code: entry
                .get("last_error_code")
                .and_then(serde_json::Value::as_u64)
                .and_then(|code| u16::try_from(code).ok()),
            last_error_reason: pool_text_of(entry, &["last_error_reason"]),
            last_error_message: pool_text_of(entry, &["last_error_message"]),
            last_error_reset_at: pool_timestamp_of(entry.get("last_error_reset_at")),
            failure_reason: pool_text_of(entry, &["failure_reason"]),
            cooldown_kind: CooldownKind::parse(
                entry
                    .get("cooldown_kind")
                    .and_then(serde_json::Value::as_str),
            ),
            transient_strikes: entry
                .get("transient_strikes")
                .and_then(serde_json::Value::as_u64)
                .and_then(|n| u32::try_from(n).ok()),
            transient_at: pool_timestamp_of(entry.get("transient_at")),
            model_cooldowns,
            model_cooldown_kinds,
            row_index: Some(index),
            row_id: id_from,
            priority_persisted: entry
                .get("priority")
                .and_then(serde_json::Value::as_i64)
                .is_some(),
            persist_baseline: None,
            disk_secret_fingerprint,
        };
        credential.persist_baseline = Some(credential.state(None));
        out.push(credential);
    }
    sort_pool_credentials(provider_slug, &mut out);
    out
}

/// Trimmed non-empty string field from a pool row (blank preferred
/// spelling falls through to the next field, so a blank
/// `access_token` must not mask a usable `api_key`).
fn pool_text_of(entry: &serde_json::Value, fields: &[&str]) -> Option<String> {
    fields.iter().find_map(|f| {
        entry
            .get(*f)
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    })
}

/// Epoch-seconds field: a JSON number, a numeric string, or an
/// ISO-8601 UTC string (Python rows may carry either spelling).
fn pool_timestamp_of(value: Option<&serde_json::Value>) -> Option<f64> {
    match value {
        Some(serde_json::Value::Number(number)) => number.as_f64(),
        Some(serde_json::Value::String(text)) => {
            let trimmed = text.trim();
            trimmed
                .parse::<f64>()
                .ok()
                .or_else(|| parse_iso_utc(trimmed))
        }
        _ => None,
    }
}

/// Days-from-civil (Howard Hinnant's algorithm), the inverse of
/// the arithmetic in [`iso_from_unix_local`].
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parse `YYYY-MM-DDTHH:MM:SS(.frac)?(Z|offset)?` to epoch seconds.
fn parse_iso_utc(text: &str) -> Option<f64> {
    let bytes = text.as_bytes();
    if bytes.len() < 19 || bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    let digits = |range: std::ops::Range<usize>| -> Option<i64> { text.get(range)?.parse().ok() };
    let year = digits(0..4)?;
    let month = digits(5..7)? as u32;
    let day = digits(8..10)? as u32;
    let hour = digits(11..13)?;
    let minute = digits(14..16)?;
    let second = digits(17..19)?;
    if !(1..=12).contains(&month) || day == 0 || day > 31 || hour > 23 || minute > 59 || second > 60
    {
        return None;
    }
    let mut rest = text.get(19..).unwrap_or("");
    let mut fraction = 0.0f64;
    if let Some(after_dot) = rest.strip_prefix('.') {
        let len = after_dot
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after_dot.len());
        if len > 0 {
            fraction = after_dot[..len].parse::<f64>().ok()? / 10f64.powi(len as i32);
        }
        rest = &after_dot[len..];
    }
    let offset_secs: i64 = if rest.is_empty() || rest == "Z" || rest == "z" {
        0
    } else if (rest.starts_with('+') || rest.starts_with('-'))
        && rest.len() >= 6
        && rest.as_bytes().get(3) == Some(&b':')
    {
        let sign: i64 = if rest.starts_with('-') { -1 } else { 1 };
        let off_hour: i64 = rest.get(1..3)?.parse().ok()?;
        let off_min: i64 = rest.get(4..6)?.parse().ok()?;
        sign * (off_hour * 3600 + off_min * 60)
    } else {
        return None;
    };
    let days = days_from_civil(year, month, day);
    Some((days * 86_400 + hour * 3600 + minute * 60 + second - offset_secs) as f64 + fraction)
}

/// Python `_ANTHROPIC_SOURCE_RANK` (`credential_pool.py:2290`):
/// seeded-source precedence for the anthropic priority re-rank.
fn anthropic_source_rank(source: &str) -> usize {
    match source.trim() {
        "env:ANTHROPIC_TOKEN" => 0,
        "env:CLAUDE_CODE_OAUTH_TOKEN" => 1,
        "hermes_pkce" => 2,
        "claude_code" => 3,
        "env:ANTHROPIC_API_KEY" => 4,
        _ => 5,
    }
}

/// Order pool credentials by priority (stable), applying the
/// anthropic manual-first re-rank (`_normalize_pool_priorities`,
/// `credential_pool.py:2297`) for the anthropic slug: manual
/// sources first by priority, then non-manual sources renumbered
/// `0..n-1`. Persisted priority wins over source rank: among
/// non-manual rows that carry a persisted priority, order is by
/// that priority (source rank only breaks an exact tie), so a
/// rotation persisted by an earlier turn survives reload; the
/// source rank orders only rows lacking a persisted priority
/// (env-seeded defaults). Other slugs keep stored priorities
/// (file order on ties, as before).
fn sort_pool_credentials(provider_slug: &str, credentials: &mut [PoolCredential]) {
    if provider_slug == "anthropic" {
        let mut order: Vec<usize> = (0..credentials.len()).collect();
        order.sort_by(|&a, &b| {
            let (left, right) = (&credentials[a], &credentials[b]);
            match (left.is_manual(), right.is_manual()) {
                (true, true) => left.priority.cmp(&right.priority),
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => match (left.priority_persisted, right.priority_persisted) {
                    (true, true) => (
                        left.priority,
                        anthropic_source_rank(&left.source),
                        &left.label,
                    )
                        .cmp(&(
                            right.priority,
                            anthropic_source_rank(&right.source),
                            &right.label,
                        )),
                    (true, false) => std::cmp::Ordering::Less,
                    (false, true) => std::cmp::Ordering::Greater,
                    (false, false) => (
                        anthropic_source_rank(&left.source),
                        left.priority,
                        &left.label,
                    )
                        .cmp(&(
                            anthropic_source_rank(&right.source),
                            right.priority,
                            &right.label,
                        )),
                },
            }
        });
        for (priority, &index) in order.iter().enumerate() {
            credentials[index].priority = priority as i64;
        }
    }
    credentials.sort_by_key(|credential| credential.priority);
}

/// Configured pool selection strategy for `provider_slug` from
/// the raw profile config `credential_pool_strategies[<slug>]`
/// (Python `get_pool_strategy`, `credential_pool.py:532`): the
/// wire slug (`openai` / `anthropic`) is the key; absent, empty,
/// or unsupported values fall back to fill-first (the pure parse
/// in `hermes-providers`). Custom-provider pool keys
/// (`custom:<name>`) are not constructed by the supported wires,
/// so they never reach this reader.
fn pool_strategy_at(profile_home: &Path, provider_slug: &str) -> PoolStrategy {
    let configured = raw_profile_config_at(profile_home).and_then(|raw| {
        raw.get("credential_pool_strategies")?
            .get(provider_slug)?
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    });
    PoolStrategy::parse(configured.as_deref())
}

/// Env-seeded pool candidates for `wire`: one `env:<VAR>` entry
/// per set key variable (wire alias order; anthropic follows
/// Python's seed order `credential_pool.py:2678`, including
/// numbered `VAR_2`/`VAR_3` siblings while they resolve, as in
/// `_env_key_var_candidates`). Each new entry takes the next
/// priority after the disk rows (`_next_priority`,
/// `_upsert_entry`), so env keys compete by priority instead of
/// the old unconditional first rung; the anthropic re-rank in
/// [`sort_pool_credentials`] then applies. Entries exist only in
/// memory (`row_index: None`): their secrets are never written
/// to `auth.json`.
fn env_seeded_credentials(
    wire: JudgeWire,
    secrets: &ProfileSecrets,
    disk: &[PoolCredential],
) -> Vec<PoolCredential> {
    let base_vars: &[&str] = match wire {
        JudgeWire::OpenAi => &JUDGE_OPENAI_KEY_ENVS,
        JudgeWire::Anthropic => &[
            "ANTHROPIC_TOKEN",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "ANTHROPIC_API_KEY",
        ],
        JudgeWire::Codex => &[],
    };
    let resolved = |name: &str| -> Option<String> {
        secrets
            .get(name)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    };
    let mut next_priority = disk
        .iter()
        .map(|c| c.priority)
        .max()
        .map_or(0, |max| max + 1);
    let mut out = Vec::new();
    for base in base_vars {
        let mut name = (*base).to_owned();
        while let Some(secret) = resolved(&name) {
            let source = format!("env:{name}");
            out.push(PoolCredential {
                label: source.clone(),
                secret,
                base_url: None,
                id: source.clone(),
                source,
                priority: next_priority,
                request_count: 0,
                status: CredentialStatus::Ok,
                last_status_at: None,
                last_error_code: None,
                last_error_reason: None,
                last_error_message: None,
                last_error_reset_at: None,
                failure_reason: None,
                cooldown_kind: None,
                transient_strikes: None,
                transient_at: None,
                model_cooldowns: BTreeMap::new(),
                model_cooldown_kinds: BTreeMap::new(),
                row_index: None,
                row_id: None,
                priority_persisted: false,
                persist_baseline: None,
                disk_secret_fingerprint: None,
            });
            next_priority += 1;
            // Numbered siblings (`VAR_2`, `VAR_3`, ...) continue
            // the sequence until the first that does not resolve.
            let suffix = name.rsplit('_').next().and_then(|s| s.parse::<u64>().ok());
            name = match suffix {
                Some(n) => format!(
                    "{}_{}",
                    name.rsplit_once('_').map(|(head, _)| head).unwrap_or(&name),
                    n + 1
                ),
                None => format!("{name}_2"),
            };
        }
    }
    out
}

/// All pool candidates for a turn on `wire`: disk rows (with
/// `env:` reference rows hydrated from the secrets snapshot,
/// Python-style re-hydration on load, and `hermes_pkce` mirror
/// rows replaced by the current profile singleton candidate) plus
/// env-seeded entries, ordered per [`sort_pool_credentials`].
/// Secret-less rows that could not hydrate drop out (they cannot
/// rung or mark).
fn pool_candidates_at(
    profile_home: &Path,
    provider_slug: &str,
    wire: JudgeWire,
    secrets: &ProfileSecrets,
) -> Vec<PoolCredential> {
    let disk = hydrated_pool_credentials_at(profile_home, provider_slug, secrets);
    let seeded = env_seeded_credentials(wire, secrets, &disk);
    let mut candidates: Vec<PoolCredential> = disk.into_iter().chain(seeded).collect();
    sort_pool_credentials(provider_slug, &mut candidates);
    candidates
}

/// Pool source tag for the dashboard Anthropic PKCE login
/// (`dashboard_api_oauth::save_anthropic_pkce_credentials`).
const ANTHROPIC_PKCE_SOURCE: &str = "hermes_pkce";
/// Profile-local Anthropic singleton filename (never the root
/// profile's file and never a Claude Code credentials file).
const ANTHROPIC_PKCE_SINGLETON_FILE: &str = ".anthropic_oauth.json";
/// Bounded-read cap for the singleton: oversize files are refused,
/// never truncated-and-parsed.
const ANTHROPIC_PKCE_SINGLETON_MAX_BYTES: usize = 64 * 1024;

fn is_anthropic_pkce_source(source: &str) -> bool {
    source.trim() == ANTHROPIC_PKCE_SOURCE
}

fn secret_present(secrets: &ProfileSecrets, name: &str) -> bool {
    secrets.get(name).is_some_and(|v| !v.trim().is_empty())
}

/// The current dashboard-login candidate from this profile's own
/// `.anthropic_oauth.json` singleton (Python
/// `read_hermes_oauth_credentials` shape): a nonblank string
/// `accessToken` with a positive numeric `expiresAt` (epoch ms)
/// strictly after `now_ms`. `refreshToken` may be null and is not
/// consulted. Missing, oversize, malformed, or expired files yield
/// no candidate — re-login is required rather than a refresh dance.
/// The candidate is ephemeral (no disk row, no persisted baseline),
/// so serving it never mirrors the secret into `auth.json`.
fn anthropic_pkce_candidate(home: &Path, now_ms: u64) -> Option<PoolCredential> {
    use std::io::Read;
    let mut file = std::fs::File::open(home.join(ANTHROPIC_PKCE_SINGLETON_FILE)).ok()?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take(
            u64::try_from(ANTHROPIC_PKCE_SINGLETON_MAX_BYTES)
                .unwrap_or(u64::MAX)
                .saturating_add(1),
        )
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > ANTHROPIC_PKCE_SINGLETON_MAX_BYTES {
        return None;
    }
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let access = value.get("accessToken")?.as_str()?.trim();
    if access.is_empty() {
        return None;
    }
    let expires_at = value.get("expiresAt")?.as_f64()?;
    if !expires_at.is_finite() || expires_at <= 0.0 || expires_at <= now_ms as f64 {
        return None;
    }
    Some(PoolCredential {
        label: ANTHROPIC_PKCE_SOURCE.to_owned(),
        secret: access.to_owned(),
        base_url: None,
        id: ANTHROPIC_PKCE_SOURCE.to_owned(),
        source: ANTHROPIC_PKCE_SOURCE.to_owned(),
        priority: 0,
        request_count: 0,
        status: CredentialStatus::Ok,
        last_status_at: None,
        last_error_code: None,
        last_error_reason: None,
        last_error_message: None,
        last_error_reset_at: None,
        failure_reason: None,
        cooldown_kind: None,
        transient_strikes: None,
        transient_at: None,
        model_cooldowns: BTreeMap::new(),
        model_cooldown_kinds: BTreeMap::new(),
        row_index: None,
        row_id: None,
        priority_persisted: false,
        persist_baseline: None,
        disk_secret_fingerprint: None,
    })
}

fn now_unix_ms() -> u64 {
    u64::try_from(now_unix_secs())
        .unwrap_or(0)
        .saturating_mul(1000)
}

fn hydrated_pool_credentials_at(
    profile_home: &Path,
    provider_slug: &str,
    secrets: &ProfileSecrets,
) -> Vec<PoolCredential> {
    let mut disk = pool_credentials_at(profile_home, provider_slug);
    // Disk rows sourced `hermes_pkce` are stale mirrors of the
    // singleton (Python-written pool rows survive disconnect):
    // the profile singleton file below is authoritative, so every
    // mirrored row is discarded before the current candidate is
    // appended.
    disk.retain(|credential| !is_anthropic_pkce_source(&credential.source));
    for credential in &mut disk {
        if credential.secret.is_empty()
            && let Some(var) = credential.source.strip_prefix("env:")
            && let Some(secret) = secrets
                .get(var.trim())
                .map(str::trim)
                .filter(|v| !v.is_empty())
        {
            credential.secret = secret.to_owned();
        }
    }
    disk.retain(|credential| !credential.secret.is_empty());
    // Append the dashboard-login singleton for anthropic, unless an
    // API key is configured with both OAuth env values blank
    // (an API-key-only profile never adopts the login). OAuth env
    // entries still outrank it via `anthropic_source_rank`.
    if provider_slug == "anthropic" {
        let api_key_only = secret_present(secrets, "ANTHROPIC_API_KEY")
            && !secret_present(secrets, "ANTHROPIC_TOKEN")
            && !secret_present(secrets, "CLAUDE_CODE_OAUTH_TOKEN");
        if !api_key_only
            && let Some(candidate) = anthropic_pkce_candidate(profile_home, now_unix_ms())
        {
            disk.push(candidate);
        }
    }
    disk
}

/// Prepared primary pool for one turn: credentials and their
/// parallel pure-logic states (expired benches already cleared
/// into both), plus the state indices the configured strategy
/// would try first, in order. `ordered` includes same-secret
/// sibling states; rung construction dedups by secret (see
/// [`rung_indices_in_order`]) while marking still sees every
/// sibling.
struct PreparedPool {
    credentials: Vec<PoolCredential>,
    states: Vec<PoolEntryState>,
    ordered: Vec<usize>,
    cleared: bool,
}

/// Project `credentials` to pure states, clear expired benches
/// at `now` (the sole-credential flag is pool-wide: at most one
/// non-DEAD entry), write cleared fields back, and order the
/// available entries by `strategy` for `model`.
fn prepare_pool(
    credentials: Vec<PoolCredential>,
    strategy: PoolStrategy,
    model: Option<&str>,
    now: f64,
) -> PreparedPool {
    let fingerprints = pool_secret_fingerprints(&credentials);
    let mut states: Vec<PoolEntryState> = credentials
        .iter()
        .zip(fingerprints)
        .map(|(credential, fingerprint)| credential.state(fingerprint))
        .collect();
    let mut credentials = credentials;
    let cleared = clear_expired_pool_state(&mut states, now);
    if cleared {
        for (credential, state) in credentials.iter_mut().zip(&states) {
            credential.apply_state(state);
        }
    }
    let ordered = hermes_providers::ordered_indices(&states, now, model, strategy);
    PreparedPool {
        credentials,
        states,
        ordered,
        cleared,
    }
}

fn clear_expired_pool_state(states: &mut [PoolEntryState], now: f64) -> bool {
    let sole = hermes_providers::is_sole_credential(states);
    let mut cleared = false;
    for state in states {
        cleared |= state.clear_if_expired(now, sole);
        let count = state.model_cooldowns.len();
        state.model_cooldowns.retain(|_, until| *until > now);
        if state.model_cooldowns.len() != count {
            state
                .model_cooldown_kinds
                .retain(|model, _| state.model_cooldowns.contains_key(model));
            cleared = true;
        }
    }
    cleared
}

/// State indices that become rungs, in strategy order: the first
/// (lowest-priority-ordered) entry per distinct secret. Siblings
/// sharing a secret stay in `PreparedPool::states` for marking
/// and persistence but are not rung twice.
fn rung_indices_in_order(prepared: &PreparedPool) -> Vec<usize> {
    let mut seen: HashSet<String> = HashSet::new();
    prepared
        .ordered
        .iter()
        .copied()
        .filter(|&index| seen.insert(prepared.credentials[index].secret.clone()))
        .collect()
}

/// Finite f64 as a JSON value, else null (a non-finite epoch is a
/// corrupt row, never written back as a value).
fn pool_number_or_null(value: Option<f64>) -> serde_json::Value {
    match value.filter(|v| v.is_finite()) {
        Some(v) => serde_json::json!(v),
        None => serde_json::Value::Null,
    }
}

fn pool_string_or_null(value: Option<&str>) -> serde_json::Value {
    match value {
        Some(v) => serde_json::Value::String(v.to_owned()),
        None => serde_json::Value::Null,
    }
}

/// Persisted `last_error_message` value: the echoed
/// `__rate_headers__` block is signal input only and must never
/// reach `auth.json` (nor any token-shaped text after it).
fn pool_persist_message(value: Option<&str>) -> serde_json::Value {
    let Some(value) = value else {
        return serde_json::Value::Null;
    };
    let value = match value.find("__rate_headers__") {
        Some(at) => value[..at].trim_end(),
        None => value,
    };
    if value.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::Value::String(value.to_owned())
    }
}

/// Apply one pure-logic state's changed persisted fields onto its
/// CURRENT `auth.json` pool row in place: only fields whose value
/// differs from the as-loaded `baseline` are written, and
/// `request_count` merges as a delta onto the current row value,
/// so a concurrent writer's updates to other fields (a refreshed
/// token, a bench, a count) are never overwritten by this stale
/// snapshot. Every other field on the row (secrets, plugin
/// metadata, unknown keys) is left exactly as re-read.
fn pool_row_from_state(
    row: &mut serde_json::Map<String, serde_json::Value>,
    state: &PoolEntryState,
    identity: &PoolRowIdentity,
) {
    let baseline = &identity.baseline;
    if state.priority != baseline.priority {
        row.insert(
            "priority".to_owned(),
            serde_json::Value::Number(state.priority.into()),
        );
    }
    if state.request_count != baseline.request_count {
        let current = row
            .get("request_count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as i128;
        let delta = state.request_count as i128 - baseline.request_count as i128;
        let merged = u64::try_from((current + delta).max(0)).unwrap_or(u64::MAX);
        row.insert(
            "request_count".to_owned(),
            serde_json::Value::Number(merged.into()),
        );
    }
    let disk_secret = row
        .get("access_token")
        .and_then(serde_json::Value::as_str)
        .filter(|secret| !secret.trim().is_empty())
        .or_else(|| row.get("api_key").and_then(serde_json::Value::as_str));
    if disk_secret.and_then(pool_secret_fingerprint) != identity.secret_fingerprint {
        // A refreshed secret keeps its row statistics. Failures of
        // the superseded secret must not cool down or kill its replacement.
        return;
    }
    // An expired snapshot cannot clear a new credential-wide
    // failure recorded while that snapshot was live.
    let stale_clear = state.status == CredentialStatus::Ok
        && baseline.status == CredentialStatus::Exhausted
        && (row.get("last_status").and_then(serde_json::Value::as_str) != Some("exhausted")
            || pool_timestamp_of(row.get("last_status_at")) != baseline.last_status_at
            || pool_timestamp_of(row.get("last_error_reset_at")) != baseline.last_error_reset_at);
    let disk_is_dead = row.get("last_status").and_then(serde_json::Value::as_str) == Some("dead");
    if !stale_clear && (!disk_is_dead || state.status == CredentialStatus::Dead) {
        merge_pool_failure(row, state, baseline);
    }
    merge_pool_model_cooldowns(row, state, baseline);
}

fn merge_pool_failure(
    row: &mut serde_json::Map<String, serde_json::Value>,
    state: &PoolEntryState,
    baseline: &PoolEntryState,
) {
    if state.status != baseline.status {
        row.insert(
            "last_status".to_owned(),
            serde_json::Value::String(state.status.as_str().to_owned()),
        );
    }
    if state.last_status_at != baseline.last_status_at {
        row.insert(
            "last_status_at".to_owned(),
            pool_number_or_null(state.last_status_at),
        );
    }
    if state.last_error_code != baseline.last_error_code {
        row.insert(
            "last_error_code".to_owned(),
            match state.last_error_code {
                Some(code) => serde_json::Value::Number(code.into()),
                None => serde_json::Value::Null,
            },
        );
    }
    if state.last_error_reason != baseline.last_error_reason {
        row.insert(
            "last_error_reason".to_owned(),
            pool_string_or_null(state.last_error_reason.as_deref()),
        );
    }
    if state.last_error_message != baseline.last_error_message {
        row.insert(
            "last_error_message".to_owned(),
            pool_persist_message(state.last_error_message.as_deref()),
        );
    }
    if state.last_error_reset_at != baseline.last_error_reset_at {
        row.insert(
            "last_error_reset_at".to_owned(),
            pool_number_or_null(state.last_error_reset_at),
        );
    }
    if state.failure_reason != baseline.failure_reason {
        row.insert(
            "failure_reason".to_owned(),
            pool_string_or_null(state.failure_reason.as_deref()),
        );
    }
    if state.cooldown_kind != baseline.cooldown_kind {
        row.insert(
            "cooldown_kind".to_owned(),
            match state.cooldown_kind {
                Some(kind) => serde_json::Value::String(kind.as_str().to_owned()),
                None => serde_json::Value::Null,
            },
        );
    }
    if state.transient_strikes != baseline.transient_strikes {
        row.insert(
            "transient_strikes".to_owned(),
            match state.transient_strikes {
                Some(n) => serde_json::Value::Number(n.into()),
                None => serde_json::Value::Null,
            },
        );
    }
    if state.transient_at != baseline.transient_at {
        row.insert(
            "transient_at".to_owned(),
            pool_number_or_null(state.transient_at),
        );
    }
}

fn merge_pool_model_cooldowns(
    row: &mut serde_json::Map<String, serde_json::Value>,
    state: &PoolEntryState,
    baseline: &PoolEntryState,
) {
    if state.model_cooldowns == baseline.model_cooldowns
        && state.model_cooldown_kinds == baseline.model_cooldown_kinds
    {
        return;
    }

    let mut cooldowns = row
        .get("model_cooldowns")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut kinds = row
        .get("model_cooldown_kinds")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_default();

    // Remove only the expiry we observed and leave any renewal
    // and its paired kind intact.
    for (model, until) in &baseline.model_cooldowns {
        if !state.model_cooldowns.contains_key(model)
            && cooldowns.get(model).and_then(serde_json::Value::as_f64) == Some(*until)
        {
            cooldowns.remove(model);
            kinds.remove(model);
        }
    }
    for (model, until) in &state.model_cooldowns {
        let changed_expiry = Some(until) != baseline.model_cooldowns.get(model);
        if changed_expiry {
            if !until.is_finite()
                || cooldowns
                    .get(model)
                    .and_then(serde_json::Value::as_f64)
                    .is_some_and(|current| current >= *until)
            {
                continue;
            }
            cooldowns.insert(model.clone(), serde_json::json!(*until));
        }
        let kind = state.model_cooldown_kinds.get(model);
        if (changed_expiry || kind != baseline.model_cooldown_kinds.get(model))
            && cooldowns.get(model).and_then(serde_json::Value::as_f64) == Some(*until)
        {
            match kind {
                Some(kind) => kinds.insert(model.clone(), serde_json::json!(kind.as_str())),
                None => kinds.remove(model),
            };
        }
    }
    for (field, merged) in [
        ("model_cooldowns", cooldowns),
        ("model_cooldown_kinds", kinds),
    ] {
        if merged.is_empty() {
            row.remove(field);
        } else {
            row.insert(field.to_owned(), serde_json::Value::Object(merged));
        }
    }
}

/// Find one current row by explicit ID or the identity of a
/// legacy ID-less row. If a reorder makes the choice ambiguous,
/// leave the rows alone instead of choosing one by position.
fn find_pool_row(rows: &[serde_json::Value], identity: &PoolRowIdentity) -> Option<usize> {
    let mut matching = rows.iter().enumerate().filter(|(_, row)| {
        if !row.is_object() {
            return false;
        }
        let row_id = pool_text_of(row, &["id"]);
        if row_id != identity.row_id {
            return false;
        }
        if row_id.is_some() {
            return true;
        }
        let source = pool_text_of(row, &["source"]).unwrap_or_else(|| "manual".to_owned());
        source == identity.source
            && pool_text_of(row, &["access_token", "api_key"])
                .as_deref()
                .and_then(pool_secret_fingerprint)
                == identity.secret_fingerprint
    });
    let (index, _) = matching.next()?;
    matching.next().is_none().then_some(index)
}

/// Persist `states` back to the profile's own `auth.json` —
/// the selected Rust profile home only, never a Python root or
/// sibling profile.
///
/// Single-transaction write contract: the shared
/// `hermes-config` flock ([`hermes_config::ConfigWriteLock`],
/// `<home>/config.yaml.lock`) is held across re-read / mutate /
/// atomic write, serializing against the dashboard auth store
/// (`dashboard_api_oauth::AuthWrite`) and Codex token
/// persistence ([`persist_codex_tokens`]), which take the same
/// lock. Rows are matched by stable identity (explicit `id`, else
/// source + secret fingerprint — never the captured row
/// index, so a concurrent reorder cannot misdirect the write),
/// and only fields this turn changed are applied onto the
/// current rows (see [`pool_row_from_state`]): a vanished row is
/// skipped with a named notice. Env-seeded
/// entries (no identity) are skipped: no row is created for them
/// and no env secret is ever written into a pool row. Unknown
/// row fields survive because the whole store is re-read under
/// the lock and only known pool fields on matched rows mutate.
/// Callers snapshot states first and release any in-process lock
/// before calling: in-process state lock (released) -> file
/// flock -> atomic rename.
fn persist_pool_states<'a>(
    profile_home: &Path,
    provider_slug: &str,
    states: &'a [PoolEntryState],
    row_identities: &HashMap<String, Option<PoolRowIdentity>>,
) -> std::io::Result<Vec<&'a PoolEntryState>> {
    let mut pending = states
        .iter()
        .filter_map(|state| {
            row_identities
                .get(&state.id)?
                .as_ref()
                .map(|id| (state, id))
        })
        .peekable();
    if pending.peek().is_none() {
        return Ok(Vec::new());
    }
    let _lock = hermes_config::ConfigWriteLock::acquire(profile_home)
        .map_err(|e| std::io::Error::other(format!("pool persistence lock: {e}")))?;
    let auth_path = profile_home.join("auth.json");
    let mut store =
        hermes_store::auth_store::read_for_update(profile_home)?.unwrap_or(serde_json::Value::Null);
    let mut rows = store
        .get_mut("credential_pool")
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|pool| pool.get_mut(provider_slug))
        .and_then(serde_json::Value::as_array_mut);
    let mut persisted = Vec::new();
    for (state, identity) in pending {
        let row = rows.as_mut().and_then(|rows| {
            let index = find_pool_row(rows, identity)?;
            rows[index].as_object_mut()
        });
        if let Some(row) = row {
            pool_row_from_state(row, state, identity);
            persisted.push(state);
        } else {
            eprintln!(
                "notice: credential pool row {} for {provider_slug} is missing or ambiguous in {}; \
                 skipping its persisted state",
                identity.label,
                auth_path.display()
            );
        }
    }
    if !persisted.is_empty() {
        let bytes = serde_json::to_vec_pretty(&store)?;
        hermes_config::atomic_write_config_file(&auth_path, &bytes)
            .map_err(|e| std::io::Error::other(format!("pool persistence write: {e}")))?;
    }
    Ok(persisted)
}

/// Surface a failed write without failing a request already
/// served. Keep its baseline so the next write can retry.
fn persist_pool_states_best_effort(
    profile_home: &Path,
    provider_slug: &str,
    states: &[PoolEntryState],
    row_identities: &mut HashMap<String, Option<PoolRowIdentity>>,
) {
    match persist_pool_states(profile_home, provider_slug, states, row_identities) {
        Ok(persisted) => {
            for state in persisted {
                if let Some(Some(identity)) = row_identities.get_mut(&state.id) {
                    identity.baseline = state.clone();
                }
            }
        }
        Err(error) => eprintln!(
            "notice: credential pool state for {provider_slug} was not persisted to {}: {error}",
            profile_home.join("auth.json").display()
        ),
    }
}

/// Whether a turn model scopes a failure to that model only
/// (Python `_is_model_scoped_failure`,
/// `credential_pool_model_cooldowns.py:233`, with the signals
/// `AttemptRecord` carries): a spent account-wide plan window
/// (`account_window_spent`) never scopes — every model on the
/// credential is refused; a model-entitlement or usage-window
/// verdict always scopes; an anthropic 429 scopes unless it is a
/// billing verdict.
fn pool_failure_is_model_scoped(
    provider_slug: &str,
    status_code: Option<u16>,
    failure_reason: &str,
    account_window_spent: bool,
) -> bool {
    if account_window_spent {
        return false;
    }
    if failure_reason == "model_entitlement" || failure_reason == "usage_window" {
        return true;
    }
    provider_slug == "anthropic"
        && status_code == Some(429)
        && failure_reason != "billing"
        && failure_reason != "billing_unverified"
}

/// Whether a recorded rung failure should bench its credential:
/// every advance (the pool moved on because this credential
/// failed) marks; a stop on the final rung marks only for
/// rotation-shaped reasons (never for prompt/context refusals
/// that say nothing about the credential).
fn pool_failure_marks(
    reason: hermes_providers::FailoverReason,
    advanced: bool,
    is_last_rung: bool,
) -> bool {
    use hermes_providers::FailoverReason::*;
    if advanced {
        return true;
    }
    is_last_rung
        && matches!(
            reason,
            Auth | AuthPermanent
                | Billing
                | RateLimit
                | UpstreamRateLimit
                | UpstreamBlocked
                | RegionBlocked
                | ProviderPolicyBlocked
                | Overloaded
                | ServerError
                | Timeout
                | ModelNotFound
                | ModelEntitlement
                | Unknown
        )
}

/// Live credential state shared by every rung for one provider slug.
struct PoolServingState {
    profile_home: PathBuf,
    slug: String,
    strategy: PoolStrategy,
    states: std::sync::Mutex<Vec<PoolEntryState>>,
    // Lock this before taking the state snapshot. Keep it held
    // through the file write and baseline advance, so a later
    // persist cannot duplicate a delta or publish an older snapshot.
    row_identities: std::sync::Mutex<HashMap<String, Option<PoolRowIdentity>>>,
}

impl PoolServingState {
    fn from_prepared(
        profile_home: &Path,
        slug: &str,
        strategy: PoolStrategy,
        prepared: &PreparedPool,
    ) -> Self {
        let mut row_identities = prepared
            .credentials
            .iter()
            .map(|c| (c.id.clone(), c.row_identity()))
            .collect();
        if prepared.cleared {
            persist_pool_states_best_effort(
                profile_home,
                slug,
                &prepared.states,
                &mut row_identities,
            );
        }
        Self {
            profile_home: profile_home.to_path_buf(),
            slug: slug.to_owned(),
            strategy,
            states: std::sync::Mutex::new(prepared.states.clone()),
            row_identities: std::sync::Mutex::new(row_identities),
        }
    }

    fn persist_latest(&self) {
        let mut row_identities = self
            .row_identities
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let states = self
            .states
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone();
        persist_pool_states_best_effort(
            &self.profile_home,
            &self.slug,
            &states,
            &mut row_identities,
        );
    }
}

/// The rungs of the primary ladder or one configured fallback entry.
/// Entries for the same provider share credential-wide state and
/// each polls availability for the model it actually sends.
struct PoolServingRungs {
    pool: Arc<PoolServingState>,
    model: Option<String>,
    rung_map: Vec<(usize, String)>,
}

impl PoolServingRungs {
    fn state_id(&self, rung_index: usize) -> Option<&str> {
        self.rung_map
            .iter()
            .find_map(|(index, state_id)| (*index == rung_index).then_some(state_id.as_str()))
    }

    fn eligible_rungs(&self, request_model: &str, record_pick: bool) -> Vec<usize> {
        let (eligible, changed) = {
            let mut states = self
                .pool
                .states
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let now = now_unix_secs() as f64;
            let cleared = clear_expired_pool_state(&mut states, now);
            let model = self.model.as_deref().unwrap_or(request_model);
            let ordered =
                hermes_providers::ordered_indices(&states, now, Some(model), self.pool.strategy);
            let eligible: Vec<_> = ordered
                .iter()
                .flat_map(|&index| {
                    let id = states[index].id.as_str();
                    self.rung_map
                        .iter()
                        .filter(move |(_, state_id)| state_id == id)
                        .map(move |(rung, _)| (*rung, index))
                })
                .collect();
            // Choose and rotate under one lock. Concurrent requests
            // must see the pick before computing their own order.
            let picked = record_pick
                && eligible.first().is_some_and(|&(_, index)| {
                    hermes_providers::record_pick(
                        &mut states,
                        index,
                        ordered.len(),
                        self.pool.strategy,
                        true,
                    )
                });
            (eligible, cleared || picked)
        };
        if changed {
            self.pool.persist_latest();
        }
        eligible.into_iter().map(|(rung, _)| rung).collect()
    }

    fn record_fallback_pick(&self, rung_index: usize, model: &str) {
        let Some(state_id) = self.state_id(rung_index) else {
            return;
        };
        let changed = {
            let mut states = self
                .pool
                .states
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let Some(picked) = states.iter().position(|state| state.id == state_id) else {
                return;
            };
            let now = now_unix_secs() as f64;
            let available_len =
                hermes_providers::available_indices(&states, now, Some(model)).len();
            hermes_providers::record_pick(
                &mut states,
                picked,
                available_len,
                self.pool.strategy,
                true,
            )
        };
        if changed {
            self.pool.persist_latest();
        }
    }

    /// Mark every bench-worthy failure for these rungs in this call.
    /// (credential-wide, plus same-secret siblings via the pure
    /// fingerprint grouping; model-scoped where
    /// [`pool_failure_is_model_scoped`] says so) and persist the
    /// markings immediately under the auth-store lock, so another
    /// process constructing a turn right after sees the bench.
    /// Lock ordering: the state mutex is released before the
    /// file flock (snapshot pattern in [`persist_pool_states`]);
    /// turn construction never holds either lock while reading.
    fn mark_attempts(&self, attempts: &[hermes_providers::AttemptRecord]) {
        let marked = {
            let mut states = self
                .pool
                .states
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            let now = now_unix_secs() as f64;
            let mut marked = false;
            for (offset, attempt) in attempts.iter().enumerate() {
                let (reason, status_code, advanced) = match &attempt.outcome {
                    AttemptOutcome::Advanced {
                        reason,
                        status_code,
                    } => (*reason, *status_code, true),
                    AttemptOutcome::Stopped {
                        reason,
                        status_code,
                    } => (*reason, *status_code, false),
                    AttemptOutcome::Success => continue,
                };
                let Some(target_id) = self.state_id(attempt.rung_index) else {
                    continue;
                };
                // "Last rung" is the last rung TRIED in this call
                // (the eligible order may exclude trailing ladder
                // rungs), i.e. the final attempt in the slice.
                let is_last_rung = offset + 1 == attempts.len();
                if !pool_failure_marks(reason, advanced, is_last_rung) {
                    continue;
                }
                let Some(target) = states.iter().position(|state| state.id == target_id) else {
                    continue;
                };
                // The outcome is built from the attempt's derived
                // signals (provider code/message, parsed reset,
                // account-window flags — sanitized at the pool
                // boundary, classifier strings only): a terminal
                // code on 401 marks DEAD live, a reset sizes the
                // bench, and a spent account window benches the
                // whole credential instead of one model.
                let outcome = FailureOutcome {
                    status_code,
                    reason: attempt.provider_error_code.clone(),
                    message: attempt.error_message.clone(),
                    reset_at: attempt.reset_at_unix,
                    account_window_open: attempt.account_window_open,
                    failure_reason: Some(reason.as_str().to_owned()),
                };
                if pool_failure_is_model_scoped(
                    &self.pool.slug,
                    status_code,
                    outcome.failure_reason.as_deref().unwrap_or(""),
                    attempt.account_window_spent,
                ) {
                    hermes_providers::mark_model_cooldown(
                        &mut states,
                        target,
                        &attempt.model,
                        &outcome,
                        now,
                    );
                } else {
                    hermes_providers::mark_failure(&mut states, target, &outcome, now);
                }
                marked = true;
            }
            marked
        };
        if marked {
            self.pool.persist_latest();
        }
    }
}

/// Select per-request rungs from live state, and persist the
/// starting pick and outcomes observed while serving that request.
struct PoolRecordingTransport {
    inner: Arc<hermes_providers::PoolTransport>,
    primary: Option<PoolServingRungs>,
    fallbacks: Vec<PoolServingRungs>,
}

impl PoolRecordingTransport {
    fn before_serve(&self, model: &str) -> Result<Vec<usize>, TransportError> {
        let mut order = match &self.primary {
            Some(primary) => primary.eligible_rungs(model, true),
            None => {
                // Any unpooled primary (Codex) precedes the configured fallback chain.
                let first_fallback = self
                    .fallbacks
                    .first()
                    .and_then(|rungs| rungs.rung_map.first());
                (0..first_fallback.map_or(self.inner.len(), |(index, _)| *index)).collect()
            }
        };
        for fallback in &self.fallbacks {
            order.extend(fallback.eligible_rungs(model, false));
        }
        if order.is_empty() {
            let slug = self
                .primary
                .as_ref()
                .or_else(|| self.fallbacks.first())
                .map_or("pool", |rungs| rungs.pool.slug.as_str());
            return Err(TransportError::Provider(format!(
                "credential pool for {slug}: no eligible credential available \
                 (every credential is dead or cooling down)"
            )));
        }
        Ok(order)
    }

    fn after_serve(&self, attempts: &[hermes_providers::AttemptRecord]) {
        if let Some(primary) = &self.primary {
            primary.mark_attempts(attempts);
        }
        let mut picked_providers = HashSet::new();
        for fallback in &self.fallbacks {
            fallback.mark_attempts(attempts);
            // Count the first rung reached for each fallback provider.
            if let Some(attempt) = attempts
                .iter()
                .find(|attempt| fallback.state_id(attempt.rung_index).is_some())
                && picked_providers.insert(fallback.pool.slug.as_str())
            {
                fallback.record_fallback_pick(attempt.rung_index, &attempt.model);
            }
        }
    }
}

#[async_trait::async_trait]
impl Transport for PoolRecordingTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.complete_observed(req, None).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        let order = self.before_serve(&req.model)?;
        let mut attempts = Vec::new();
        let result = self
            .inner
            .complete_observed_in_order(req, observer, &order, &mut attempts)
            .await;
        self.after_serve(&attempts);
        result
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.stream_observed(req, None).await
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn hermes_llm::EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let order = self.before_serve(&req.model)?;
        let mut attempts = Vec::new();
        let result = self
            .inner
            .stream_observed_in_order(req, observer, &order, &mut attempts)
            .await;
        self.after_serve(&attempts);
        result
    }
}

/// One usable `fallback_providers` / legacy `fallback_model`
/// entry (upstream `fallback_config.get_fallback_chain` shape:
/// `{provider, model, base_url?, api_key?, key_env?}`). Field
/// values are routing inputs only — `api_key` (when an entry
/// carries one inline) lives here solely to build that rung's
/// transport and never appears in errors, notices, or Debug.
#[derive(Clone)]
struct FallbackChainEntry {
    provider: String,
    model: String,
    base_url: Option<String>,
    api_key: Option<String>,
    key_env: Option<String>,
}

impl std::fmt::Debug for FallbackChainEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FallbackChainEntry")
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("key_env", &self.key_env)
            .finish()
    }
}

fn wire_slug(wire: JudgeWire) -> &'static str {
    match wire {
        JudgeWire::OpenAi => "openai",
        JudgeWire::Anthropic => "anthropic",
        JudgeWire::Codex => "openai-codex",
    }
}

/// Per-(profile, message) dedup for unusable-fallback-entry
/// notices: transport construction runs per turn, so the same
/// skipped set must not spam stderr every turn (upstream warns
/// once per distinct dropped-set fingerprint).
static FALLBACK_SKIPPED_NOTICES: std::sync::OnceLock<std::sync::Mutex<HashSet<String>>> =
    std::sync::OnceLock::new();

fn notice_fallback_skipped(profile_home: &Path, skipped: &[String]) {
    // Names providers/models and reasons only — never base URLs
    // or credential values.
    let joined = skipped.join("; ");
    let key = format!("{}: {joined}", profile_home.display());
    let seen = FALLBACK_SKIPPED_NOTICES.get_or_init(|| std::sync::Mutex::new(HashSet::new()));
    let fresh = seen
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(key);
    if fresh {
        eprintln!(
            "notice: fallback_providers entries not usable for {}: {joined}",
            profile_home.display()
        );
    }
}

/// Effective fallback chain from the raw profile config
/// (upstream `get_fallback_chain` order): usable
/// `fallback_providers` entries in order, then usable legacy
/// `fallback_model` entries not duplicating an earlier
/// (provider, model, base_url) identity. Blank entries declare
/// nothing; malformed ones return a location-and-reason-only
/// description (never entry values). String fields expand
/// `${VAR}` references through the secrets snapshot first, then
/// the process env.
fn fallback_chain_at(
    home: &Path,
    secrets: &ProfileSecrets,
) -> (Vec<FallbackChainEntry>, Vec<String>) {
    let Some(raw) = raw_profile_config_at(home) else {
        return (Vec::new(), Vec::new());
    };
    let lookup = |name: &str| {
        secrets
            .get(name)
            .map(str::to_owned)
            .or_else(|| std::env::var(name).ok())
    };
    let expand = |s: &str| hermes_config::expand_env_in_str(s, &lookup);
    let text = |obj: &serde_json::Value, key: &str| -> Option<String> {
        obj.get(key)
            .and_then(serde_json::Value::as_str)
            .map(|s| expand(s).trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    let normalize_provider = |value: &str| match value.trim().to_ascii_lowercase().as_str() {
        // Legacy pre-rename ids (upstream fallback_config.py).
        "opencode-zen" | "zen" => "opencode".to_owned(),
        other => other.to_owned(),
    };
    let mut chain: Vec<FallbackChainEntry> = Vec::new();
    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    let mut dropped: Vec<String> = Vec::new();
    for key in ["fallback_providers", "fallback_model"] {
        let Some(raw_entries) = raw.get(key) else {
            continue;
        };
        let declared: Vec<(String, &serde_json::Value)> = match raw_entries {
            serde_json::Value::Array(items) => items
                .iter()
                .enumerate()
                .filter(|(_, v)| {
                    !matches!(v, serde_json::Value::Null)
                        && !(v.is_object() && v.as_object().is_some_and(|m| m.is_empty()))
                        && !v.as_str().is_some_and(|s| s.trim().is_empty())
                })
                .map(|(i, v)| (format!("{key}[{i}]"), v))
                .collect(),
            serde_json::Value::Null => Vec::new(),
            other => {
                let blank = (other.is_object() && other.as_object().is_some_and(|m| m.is_empty()))
                    || other.as_str().is_some_and(|s| s.trim().is_empty());
                if blank {
                    Vec::new()
                } else {
                    vec![(key.to_owned(), other)]
                }
            }
        };
        for (where_, entry) in declared {
            if !entry.is_object() {
                let kind = if entry.is_string() {
                    "a string"
                } else {
                    "a non-mapping"
                };
                dropped.push(format!(
                    "{where_}: {kind}, not a {{provider, model}} mapping"
                ));
                continue;
            }
            let (provider, model) = match (text(entry, "provider"), text(entry, "model")) {
                (Some(provider), Some(model)) => (provider, model),
                (provider, model) => {
                    let missing: Vec<&str> = [("provider", provider), ("model", model)]
                        .into_iter()
                        .filter(|(_, v)| v.is_none())
                        .map(|(name, _)| name)
                        .collect();
                    dropped.push(format!("{where_}: missing {}", missing.join(" and ")));
                    continue;
                }
            };
            let base_url = text(entry, "base_url").map(|b| b.trim_end_matches('/').to_owned());
            let identity = (
                normalize_provider(&provider),
                model.trim().to_lowercase(),
                base_url
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .trim_end_matches('/')
                    .to_lowercase(),
            );
            if !seen.insert(identity) {
                continue;
            }
            chain.push(FallbackChainEntry {
                provider,
                model,
                base_url,
                api_key: text(entry, "api_key"),
                key_env: text(entry, "key_env").or_else(|| text(entry, "api_key_env")),
            });
        }
    }
    (chain, dropped)
}

/// Provider-correct endpoint for one fallback rung (endpoint +
/// credential are resolved as a pair, never cross-paired):
/// the entry's explicit `base_url` wins; else the pooled
/// credential's own `base_url` (loaded from `auth.json` under
/// THIS provider's slug, so it belongs to the same provider as
/// the credential it rides with); else — same-provider
/// continuation only (fallback wire == primary wire) — the
/// primary turn's resolved base; else the provider's own
/// default endpoint. The primary profile's `model.base_url` /
/// chat env base therefore never pairs a cross-provider
/// credential with the primary's (possibly OpenAI-compatible
/// gateway) endpoint. `None` means no provider-correct endpoint
/// exists for the rung and the caller must skip it by name.
fn fallback_base_for(
    wire: JudgeWire,
    entry_base: Option<&str>,
    pool_base: Option<&str>,
    primary_wire: JudgeWire,
    primary_base: &str,
) -> Option<String> {
    let clean = |base: &str| base.trim().trim_end_matches('/').to_owned();
    if let Some(base) = entry_base.filter(|b| !b.trim().is_empty()) {
        return Some(clean(base));
    }
    if let Some(base) = pool_base.filter(|b| !b.trim().is_empty()) {
        return Some(clean(base));
    }
    if wire == primary_wire && !primary_base.trim().is_empty() {
        return Some(clean(primary_base));
    }
    Some(
        match wire {
            JudgeWire::OpenAi => JUDGE_OPENAI_BASE_URL,
            JudgeWire::Anthropic => JUDGE_ANTHROPIC_BASE_URL,
            JudgeWire::Codex => JUDGE_CODEX_BASE_URL,
        }
        .to_owned(),
    )
}

/// One fallback rung candidate: its credential resolved as an
/// (endpoint, secret) pair, plus the pooled state id when the
/// credential is a disk pool row (`None` for an inline/env key,
/// which gets an ephemeral serving state at push time).
struct FallbackCandidate {
    label: Option<String>,
    secret: String,
    base: String,
    pooled_id: Option<String>,
    codex_oauth: bool,
    /// Dashboard-login singleton credential: rides the native
    /// Anthropic OAuth transport instead of the API-key one.
    anthropic_pkce: bool,
}

/// Append one rung per usable fallback-chain entry (plus that
/// provider's pooled credentials, non-Codex only) to the primary
/// ladder: each entry resolves its own wire, credential (inline
/// `api_key`, else `key_env` through the secrets snapshot, else
/// the wire's env resolution), and endpoint
/// ([`fallback_base_for`]: entry `base_url` wins, the primary
/// base applies only to same-wire continuation). The pool
/// advances across rungs on fallback-eligible verdicts and
/// sanitizes the error it finally returns
/// (`hermes_providers::PoolTransport`). Entries this build
/// cannot use (unsupported provider, no credential, no
/// provider-correct endpoint) are named once in a deduped
/// stderr notice — never silently dropped, never with
/// credential or endpoint values.
///
/// Returns rung sets in configured fallback order. Rungs with the
/// same provider share state even when configured for different models.
fn append_fallback_rungs(
    entries: &mut Vec<hermes_providers::PoolEntry>,
    seen: &mut HashSet<(String, String, String, String)>,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    primary_wire: JudgeWire,
    primary_base: &str,
    primary: Option<(&PoolServingRungs, &[PoolCredential])>,
) -> Vec<PoolServingRungs> {
    let mut fallbacks = Vec::new();
    let mut pools = HashMap::new();
    let mut oauth_pools: HashMap<String, Arc<PoolServingState>> = HashMap::new();
    let mut ephemeral_ids = HashMap::new();
    let (chain, mut skipped) = fallback_chain_at(profile_home, secrets);
    for entry in &chain {
        // OAuth fallback rung: its own canonical credential and
        // pool state, separate from the OpenAI/manual pool. Model
        // ID, order, and skip-with-notice policy match the
        // ordinary entries below.
        if let Some(oauth) = oauth_provider_from_slug(&entry.provider) {
            match build_oauth_fallback_rung(profile_home, secrets, oauth, entry) {
                Ok((transport, base)) => {
                    let slug = oauth.slug();
                    let dedup_key = (slug.to_owned(), entry.model.clone(), String::new(), base);
                    if seen.contains(&dedup_key) {
                        continue;
                    }
                    seen.insert(dedup_key);
                    let ladder_index = entries.len();
                    entries.push(
                        hermes_providers::PoolEntry::new(slug, transport)
                            .with_model(entry.model.clone()),
                    );
                    let pool = oauth_pools.entry(slug.to_owned()).or_insert_with(|| {
                        Arc::new(PoolServingState {
                            profile_home: profile_home.to_path_buf(),
                            slug: slug.to_owned(),
                            strategy: pool_strategy_at(profile_home, slug),
                            states: std::sync::Mutex::new(Vec::new()),
                            row_identities: std::sync::Mutex::new(HashMap::new()),
                        })
                    });
                    let mut states = pool
                        .states
                        .lock()
                        .unwrap_or_else(|poison| poison.into_inner());
                    let mut id = format!("oauth-fallback-{slug}-{ladder_index}");
                    while states.iter().any(|state| state.id == id) {
                        id.push('_');
                    }
                    states.push(PoolEntryState::new(id.clone(), 0));
                    drop(states);
                    fallbacks.push(PoolServingRungs {
                        pool: Arc::clone(pool),
                        model: Some(entry.model.clone()),
                        rung_map: vec![(ladder_index, id)],
                    });
                }
                Err(reason) => {
                    skipped.push(format!("{}/{}: {reason}", entry.provider, entry.model));
                }
            }
            continue;
        }
        let wire = match named_chat_wire(Some(&entry.provider)) {
            Ok(Some(wire)) => wire,
            Ok(None) => {
                skipped.push(format!(
                    "{}/{}: provider does not name a supported wire",
                    entry.provider, entry.model
                ));
                continue;
            }
            Err(_) => {
                skipped.push(format!(
                    "{}/{}: provider not available in this build \
                     (supported: openai, anthropic, openai-codex)",
                    entry.provider, entry.model
                ));
                continue;
            }
        };
        let slug = wire_slug(wire);
        // Endpoint resolves as a pair with this entry's
        // credential (see `fallback_base_for`): the primary
        // turn's base is inherited only on same-wire
        // continuation, never cross-provider.
        let base_for = |pool_base: Option<String>| -> Option<String> {
            fallback_base_for(
                wire,
                entry.base_url.as_deref(),
                pool_base.as_deref(),
                primary_wire,
                primary_base,
            )
        };
        let no_endpoint = |skipped: &mut Vec<String>| {
            skipped.push(format!(
                "{}/{}: no provider-correct endpoint configured for this provider",
                entry.provider, entry.model
            ));
        };
        let explicit_key = entry.api_key.clone().or_else(|| {
            entry.key_env.as_deref().and_then(|name| {
                secrets
                    .get(name)
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(ToOwned::to_owned)
            })
        });
        let base = base_for(None);
        let codex_oauth = wire == JudgeWire::Codex && explicit_key.is_none();
        let resolved_key = explicit_key.or_else(|| {
            if codex_oauth && !base.as_deref().is_some_and(is_official_codex_base_url) {
                return None;
            }
            resolve_judge_key(wire, "", profile_home, secrets)
        });
        let (pool, pool_rows) = match primary {
            Some((rungs, rows)) if rungs.pool.slug == slug => (&rungs.pool, rows),
            _ => {
                let (pool, rows) = pools.entry(slug).or_insert_with(|| {
                    let rows = if wire == JudgeWire::Codex {
                        Vec::new()
                    } else {
                        hydrated_pool_credentials_at(profile_home, slug, secrets)
                    };
                    let fingerprints = pool_secret_fingerprints(&rows);
                    let states = rows
                        .iter()
                        .zip(fingerprints)
                        .map(|(row, fingerprint)| row.state(fingerprint))
                        .collect();
                    let identities = rows
                        .iter()
                        .map(|row| (row.id.clone(), row.row_identity()))
                        .collect();
                    let pool = Arc::new(PoolServingState {
                        profile_home: profile_home.to_path_buf(),
                        slug: slug.to_owned(),
                        strategy: pool_strategy_at(profile_home, slug),
                        states: std::sync::Mutex::new(states),
                        row_identities: std::sync::Mutex::new(identities),
                    });
                    (pool, rows)
                });
                (&*pool, rows.as_slice())
            }
        };
        let pool_states = pool
            .states
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let now = now_unix_secs() as f64;
        let sole = hermes_providers::is_sole_credential(&pool_states);
        let available = |row: &PoolCredential| {
            pool_states
                .iter()
                .find(|state| state.id == row.id)
                .is_some_and(|state| state.is_available_at(now, sole, Some(&entry.model)))
        };
        let mut candidates: Vec<FallbackCandidate> = Vec::new();
        if let Some(key) = &resolved_key {
            let pooled = pool_rows.iter().find(|row| row.secret == *key);
            if pooled.is_none_or(available) {
                match base {
                    Some(base) => candidates.push(FallbackCandidate {
                        label: pooled.map(|row| row.label.clone()),
                        secret: key.clone(),
                        base,
                        pooled_id: pooled.map(|row| row.id.clone()),
                        codex_oauth,
                        anthropic_pkce: wire == JudgeWire::Anthropic
                            && pooled.is_some_and(|row| is_anthropic_pkce_source(&row.source)),
                    }),
                    None => no_endpoint(&mut skipped),
                }
            }
        }
        for credential in pool_rows.iter().filter(|row| {
            // Disk rows rung by row; the ephemeral dashboard-login
            // singleton (no disk row) rungs by its source tag.
            (row.row_index.is_some() || is_anthropic_pkce_source(&row.source)) && available(row)
        }) {
            if candidates
                .iter()
                .any(|candidate| candidate.secret == credential.secret)
            {
                continue;
            }
            let Some(base) = base_for(credential.base_url.clone()) else {
                no_endpoint(&mut skipped);
                continue;
            };
            candidates.push(FallbackCandidate {
                label: Some(credential.label.clone()),
                pooled_id: Some(credential.id.clone()),
                secret: credential.secret.clone(),
                base,
                codex_oauth: false,
                anthropic_pkce: wire == JudgeWire::Anthropic
                    && is_anthropic_pkce_source(&credential.source),
            });
        }
        drop(pool_states);
        if candidates.is_empty() {
            let reason = if codex_oauth
                && !base_for(None)
                    .as_deref()
                    .is_some_and(is_official_codex_base_url)
            {
                "a Codex relay requires its own explicitly configured API key"
            } else {
                "no credential configured for this provider"
            };
            skipped.push(format!("{}/{}: {reason}", entry.provider, entry.model));
            continue;
        }
        let mut rung_map = Vec::new();
        for candidate in candidates {
            let dedup_key = (
                slug.to_owned(),
                entry.model.clone(),
                candidate.secret.clone(),
                candidate.base.clone(),
            );
            if seen.contains(&dedup_key) {
                continue;
            }
            let transport = if wire == JudgeWire::Codex {
                make_codex_transport(
                    candidate.base.clone(),
                    candidate.secret.clone(),
                    &entry.model,
                    profile_home,
                    candidate.codex_oauth,
                )
            } else if candidate.anthropic_pkce {
                match make_anthropic_pkce_transport(
                    candidate.base.clone(),
                    candidate.secret.clone(),
                    &entry.model,
                ) {
                    Ok(transport) => crate::provider_refresh_transport::watch_login(
                        Arc::new(transport),
                        profile_home,
                        "anthropic",
                        &candidate.secret,
                    ),
                    Err(_) => {
                        skipped.push(format!(
                            "{}/{}: Anthropic OAuth credential requires the \
                             native Anthropic endpoint",
                            entry.provider, entry.model
                        ));
                        continue;
                    }
                }
            } else {
                make_judge_transport(
                    wire,
                    candidate.base.clone(),
                    candidate.secret.clone(),
                    &entry.model,
                    profile_home,
                )
            };
            seen.insert(dedup_key);
            let ladder_index = entries.len();
            let mut pool_entry =
                hermes_providers::PoolEntry::new(slug, transport).with_model(entry.model.clone());
            if let Some(label) = &candidate.label {
                pool_entry = pool_entry.with_credential_label(label.clone());
            }
            entries.push(pool_entry);
            let state_id = match candidate.pooled_id {
                Some(id) => id,
                None => ephemeral_ids
                    .entry((slug, candidate.secret))
                    .or_insert_with(|| {
                        let mut states = pool
                            .states
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner());
                        let mut id = format!("fallback-{slug}-{ladder_index}");
                        while states.iter().any(|state| state.id == id) {
                            id.push('_');
                        }
                        states.push(PoolEntryState::new(id.clone(), 0));
                        id
                    })
                    .clone(),
            };
            rung_map.push((ladder_index, state_id));
        }
        if !rung_map.is_empty() {
            fallbacks.push(PoolServingRungs {
                pool: Arc::clone(pool),
                model: Some(entry.model.clone()),
                rung_map,
            });
        }
    }
    if !skipped.is_empty() {
        notice_fallback_skipped(profile_home, &skipped);
    }
    fallbacks
}

/// One fallback-chain entry's live-probe route: the same (wire,
/// credential, endpoint) triple a turn rung would use for the entry
/// ([`append_fallback_rungs`]), minus the pool ladder — a working
/// primary gives no evidence about a failing fallback, so the
/// `--live` probe dials each entry's own route directly. The probe
/// resolves an inline `api_key`, `key_env`, or the wire's profile
/// credential; pooled `auth.json` rows are out of scope (the probe
/// bypasses ladders by design) and report the entry as
/// credential-less. `secret` travels only to the error scrubber —
/// it is never printed or logged.
pub struct FallbackProbeRoute {
    pub transport: Arc<dyn Transport>,
    pub base_url: String,
    pub secret: String,
}

/// Why a fallback entry has no probeable route. Messages name
/// providers, env vars, and files only — never secret values.
#[derive(Debug, Clone, PartialEq)]
pub enum FallbackProbeError {
    /// The provider names no wire this build routes.
    UnsupportedProvider(String),
    /// The route resolved but no credential backs it.
    NoCredential(String),
    /// No provider-correct endpoint exists for the route.
    NoEndpoint(String),
}

impl std::fmt::Display for FallbackProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FallbackProbeError::UnsupportedProvider(message)
            | FallbackProbeError::NoCredential(message)
            | FallbackProbeError::NoEndpoint(message) => write!(f, "{message}"),
        }
    }
}

/// Resolve one fallback entry's probe route (see
/// [`FallbackProbeRoute`]). `provider`/`model`/`base_url`/`api_key`/`key_env`
/// are the entry's raw config values (`${VAR}`-expanded here, as in
/// [`fallback_chain_at`]); `primary_model` is the profile's default
/// model, whose resolved turn base the entry inherits only on
/// same-wire continuation (see [`fallback_base_for`]). A primary
/// that does not resolve (e.g. an unknown configured provider)
/// simply disables continuation: the entry stands on its own base
/// or the wire default instead of inheriting a guess.
#[allow(clippy::too_many_arguments)]
pub fn fallback_probe_transport(
    provider: &str,
    model: &str,
    base_url: Option<&str>,
    api_key: Option<&str>,
    key_env: Option<&str>,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    primary_model: &str,
) -> Result<FallbackProbeRoute, FallbackProbeError> {
    let wire = match named_chat_wire(Some(provider)) {
        Ok(Some(wire)) => wire,
        Ok(None) => {
            return Err(FallbackProbeError::UnsupportedProvider(format!(
                "provider '{provider}' does not name a supported wire \
                 (supported: openai, anthropic, openai-codex)"
            )));
        }
        Err(message) => return Err(FallbackProbeError::UnsupportedProvider(message)),
    };
    let lookup = |name: &str| {
        secrets
            .get(name)
            .map(str::to_owned)
            .or_else(|| std::env::var(name).ok())
    };
    let expand = |s: &str| hermes_config::expand_env_in_str(s, &lookup);
    let clean = |s: &str| {
        let expanded = expand(s);
        let trimmed = expanded.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };
    let explicit_key = api_key.and_then(&clean).or_else(|| {
        let var = key_env.and_then(clean)?;
        secrets
            .get(&var)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    });
    // Same-wire primary continuation, as a real turn would apply;
    // without a resolvable primary the entry stands on its own
    // base (or the wire default) instead of inheriting a guess.
    let primary = chat_route_at(primary_model, profile_home, secrets, None).ok();
    let base = match primary.as_ref() {
        Some(route) => fallback_base_for(wire, base_url, None, route.wire, &route.base_url),
        None => fallback_base_for(wire, base_url, None, wire, ""),
    };
    let Some(base) = base else {
        return Err(FallbackProbeError::NoEndpoint(format!(
            "{provider}/{model}: no provider-correct endpoint configured for this provider"
        )));
    };
    let codex_oauth = wire == JudgeWire::Codex && explicit_key.is_none();
    let secret = explicit_key.or_else(|| {
        if codex_oauth && !is_official_codex_base_url(&base) {
            return None;
        }
        resolve_judge_key(wire, "", profile_home, secrets)
    });
    let Some(secret) = secret else {
        let reason = match wire {
            JudgeWire::Codex if !is_official_codex_base_url(&base) => {
                "a Codex relay requires its own explicitly configured API key".to_owned()
            }
            JudgeWire::OpenAi => format!(
                "no LLM API key configured: set OPENAI_API_KEY (or HERMES_LLM_API_KEY) \
                 in {} or your shell environment to probe {provider}/{model}",
                profile_home.join(".env").display()
            ),
            JudgeWire::Anthropic => format!(
                "no Anthropic API key configured: set ANTHROPIC_API_KEY \
                 (or ANTHROPIC_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) in {} \
                 or your shell environment to probe {provider}/{model}",
                profile_home.join(".env").display()
            ),
            JudgeWire::Codex => format!(
                "no Codex OAuth token configured: sign in so {} holds \
                 providers.openai-codex tokens to probe {provider}/{model}",
                profile_home.join("auth.json").display()
            ),
        };
        return Err(FallbackProbeError::NoCredential(reason));
    };
    // Codex rungs ride make_codex_transport with the rung's own
    // OAuth/relay flag, exactly as append_fallback_rungs builds
    // them; other wires ride the shared judge constructor.
    let transport = if wire == JudgeWire::Codex {
        make_codex_transport(
            base.clone(),
            secret.clone(),
            model,
            profile_home,
            codex_oauth,
        )
    } else {
        make_judge_transport(wire, base.clone(), secret.clone(), model, profile_home)
    };
    Ok(FallbackProbeRoute {
        transport,
        base_url: base,
        secret,
    })
}

/// Real chat transport for the resolved provider wire when a
/// provider key is configured (from the profile's
/// [`ProfileSecrets`] snapshot: captured process env over the
/// profile/Python `.env` layering; Codex reads the profile
/// `auth.json` OAuth token). Routing: explicit `--provider`
/// override, else an explicit model-slug prefix, else the
/// configured `model.provider`, else model-prefix inference
/// (see [`chat_wire_for_at`]); key and base resolve per wire via
/// the judge helpers ([`resolve_judge_key`] /
/// [`resolve_judge_base`]). The final base determines the OpenAI wire.
/// When the profile's `auth.json` pool holds entries for the provider, the
/// transport is the providers crate's fallback ladder
/// ([`hermes_providers::PoolTransport`]): pool candidates
/// (disk rows plus env-seeded entries) ordered by the configured
/// pool strategy, one rung per distinct secret, advancing on
/// classified auth/rate-limit/provider errors; serves record
/// picks and bench failures back to `auth.json` under lock. The ladder is
/// then extended with the configured `fallback_providers`
/// chain (cross-provider rungs in order; see
/// [`make_transport_with_provider`]). Without any key
/// — or for an unknown configured provider — the turn fails
/// loudly naming only env-var/file names, never values: no
/// fake replies.
pub fn make_transport(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> Result<Arc<dyn Transport>, String> {
    make_transport_with_provider(
        model,
        profile_home,
        secrets,
        secrets.provider_pin.as_deref(),
    )
}

use crate::provider_refresh::{Provider as OAuthProvider, initial_base as oauth_canonical_base};
use crate::provider_refresh_transport::build as build_oauth_transport;

/// Exact OAuth slug match: only `nous`, `xai-oauth`,
/// `qwen-oauth` (trimmed, case-insensitive) select renewable
/// logins. Aliases and near-misses never do.
fn oauth_provider_from_slug(slug: &str) -> Option<OAuthProvider> {
    match slug.trim().to_ascii_lowercase().as_str() {
        "nous" => Some(OAuthProvider::Nous),
        "xai-oauth" => Some(OAuthProvider::Xai),
        "qwen-oauth" => Some(OAuthProvider::Qwen),
        _ => None,
    }
}

/// Provider-aware OAuth route selection: explicit provider, then
/// matching model prefix, then configured provider. At each tier
/// a real non-OAuth selection ends OAuth resolution; empty and
/// `auto` abstain. Unknown model heads abstain (inference
/// territory, as in [`explicit_prefix_wire`]).
fn oauth_route_provider(
    explicit: Option<&str>,
    model: &str,
    configured: Option<&str>,
) -> Option<OAuthProvider> {
    if let Some(name) = explicit.map(str::trim).filter(|name| !name.is_empty())
        && !name.eq_ignore_ascii_case("auto")
    {
        return oauth_provider_from_slug(name);
    }
    if let Some((head, _)) = split_model_prefix(model) {
        if let Some(provider) = oauth_provider_from_slug(head) {
            return Some(provider);
        }
        if native_provider_slug(head).is_some() {
            return None;
        }
    }
    if let Some(name) = configured.map(str::trim).filter(|name| !name.is_empty())
        && !name.eq_ignore_ascii_case("auto")
    {
        return oauth_provider_from_slug(name);
    }
    None
}

/// Refusal for a user-pinned foreign base on an OAuth route:
/// the pin must validate through the P6 factory or the vendor
/// token is never borrowed. `None` when no pin is set or the
/// pin is canonical.
fn oauth_foreign_pin_refusal(provider: OAuthProvider, pin: Option<&str>) -> Option<String> {
    let pin = pin.map(str::trim).filter(|pin| !pin.is_empty())?;
    let canonical = hermes_llm::oauth_refresh::oauth_chat_transport(
        provider.slug(),
        pin,
        String::new(),
        "pin-probe",
    )
    .is_ok();
    if canonical {
        return None;
    }
    Some(format!(
        "{} OAuth login requires the canonical provider endpoint; unpin the base URL override",
        provider.display_name()
    ))
}

/// One OAuth fallback rung: canonical base with a P7a transport.
/// The entry's own base pin must be canonical and the login must
/// exist; anything else is a skip reason, never a hard failure.
fn build_oauth_fallback_rung(
    profile_home: &Path,
    secrets: &ProfileSecrets,
    oauth: OAuthProvider,
    entry: &FallbackChainEntry,
) -> Result<(Arc<dyn Transport>, String), String> {
    if let Some(refusal) = oauth_foreign_pin_refusal(oauth, secrets.base_url_pin.as_deref())
        .or_else(|| oauth_foreign_pin_refusal(oauth, entry.base_url.as_deref()))
    {
        return Err(refusal);
    }
    let transport = build_oauth_transport(profile_home, oauth, &entry.model)?;
    let base = oauth_canonical_base(profile_home, oauth).unwrap_or_default();
    Ok((transport, base))
}

struct ChatRoute {
    wire: JudgeWire,
    base_url: String,
    codex_relay_key: Option<String>,
}

fn chat_route_at(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    provider_override: Option<&str>,
) -> Result<ChatRoute, String> {
    let config = profile_config_value_with_secrets_at(profile_home, secrets).unwrap_or_default();
    let model_config = &config["model"];
    let configured = model_config["provider"].as_str();
    let configured_wire = configured.and_then(native_provider_wire);
    let configured_base = model_config["base_url"]
        .as_str()
        .map(str::trim)
        .filter(|base| !base.is_empty());
    let configured_anthropic_base = configured_anthropic_base_url(Some(&config));
    let openai_base = secrets
        .get("HERMES_LLM_BASE_URL")
        .map(str::trim)
        .filter(|base| !base.is_empty())
        .or(configured_base)
        .unwrap_or(JUDGE_OPENAI_BASE_URL);
    let has_relay_key = model_config["api_key"]
        .as_str()
        .is_some_and(|key| !key.trim().is_empty());
    let pinned_base = secrets.base_url_pin.as_deref();
    let configured_base_for = |wire| match wire {
        JudgeWire::OpenAi => openai_base,
        JudgeWire::Anthropic => configured_anthropic_base.unwrap_or(JUDGE_ANTHROPIC_BASE_URL),
        // A saved base URL can belong to the provider used before Codex. It is a
        // Codex relay only when the profile also gives it a key of its own.
        JudgeWire::Codex if configured_wire == Some(JudgeWire::Codex) && has_relay_key => {
            configured_base.unwrap_or(JUDGE_CODEX_BASE_URL)
        }
        JudgeWire::Codex => JUDGE_CODEX_BASE_URL,
    };
    let base_for = |wire| pinned_base.unwrap_or_else(|| configured_base_for(wire));
    let explicit_wire = named_chat_wire(provider_override)?;
    let nominal_wire = explicit_wire
        .or(configured_wire)
        .unwrap_or(JudgeWire::OpenAi);
    let wire = match explicit_wire {
        Some(wire) => wire,
        None if model_has_colon_tag(model)
            && !is_native_model_endpoint(base_for(nominal_wire), nominal_wire.label()) =>
        {
            named_chat_wire(configured)?.unwrap_or(JudgeWire::OpenAi)
        }
        None => chat_wire_for(configured, model)?,
    };
    let base_url = base_for(wire).to_owned();
    // A relay without a Codex key of its own is refused later, never given
    // the key saved for another provider.
    let codex_relay_key = if wire == JudgeWire::Codex
        && configured_wire == Some(JudgeWire::Codex)
        && !is_official_codex_base_url(&base_url)
    {
        model_config["api_key"]
            .as_str()
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .and_then(|key| resolve_judge_key(wire, key, profile_home, secrets))
    } else {
        None
    };
    Ok(ChatRoute {
        wire,
        base_url,
        codex_relay_key,
    })
}

/// sha256 hex digest of the effective base URL of the first
/// serving primary rung for a chat turn with `model` — the
/// endpoint identity [`make_transport_with_provider`] would
/// actually dial first. The Codex wire has a single rung whose
/// base is the nominal resolution; the pooled wires recompute
/// the per-request rung order exactly as the constructor does
/// (disk rows plus env-seeded entries, availability-filtered)
/// and take the first rung's own `base_url` when it carries
/// one, else the nominal base. Read-only: unlike the
/// constructor, the hook persists nothing (expired-bench
/// clearing stays in-memory). Returns `None` when no primary
/// rung can serve (callers fall back to the nominal digest);
/// configured `fallback_providers` serving is likewise outside
/// this primary-rung identity. Only the digest leaves this
/// function — never the URL, which may carry a key.
pub fn effective_primary_endpoint_digest(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    provider_override: Option<&str>,
) -> Option<String> {
    if let Some(oauth) = oauth_route_provider(
        provider_override,
        model,
        config_model_provider_at(profile_home).as_deref(),
    ) {
        // Canonical resolver identity; an unreadable store yields
        // no digest (callers fall back to nominal).
        let base = oauth_canonical_base(profile_home, oauth).ok()?;
        return Some(hermes_cron::delegate::sha256_hex(base.as_bytes()));
    }
    let ChatRoute { wire, base_url, .. } =
        chat_route_at(model, profile_home, secrets, provider_override).ok()?;
    if wire == JudgeWire::Codex {
        return Some(hermes_cron::delegate::sha256_hex(base_url.as_bytes()));
    }
    let slug = wire_slug(wire);
    let strategy = pool_strategy_at(profile_home, slug);
    let candidates = pool_candidates_at(profile_home, slug, wire, secrets);
    let prepared = prepare_pool(candidates, strategy, Some(model), now_unix_secs() as f64);
    let rung_indices = rung_indices_in_order(&prepared);
    for &index in &rung_indices {
        let credential = &prepared.credentials[index];
        let effective = credential
            .base_url
            .clone()
            .unwrap_or_else(|| base_url.clone());
        // A dashboard-login rung whose endpoint the native-OAuth
        // constructor refuses never serves, so the digest follows
        // the same exclusion as rung assembly.
        if wire == JudgeWire::Anthropic
            && is_anthropic_pkce_source(&credential.source)
            && make_anthropic_pkce_transport(effective.clone(), credential.secret.clone(), model)
                .is_err()
        {
            continue;
        }
        return Some(hermes_cron::delegate::sha256_hex(effective.as_bytes()));
    }
    None
}

/// One primary ladder rung under assembly: its credential label,
/// secret, effective base, and already-built transport. Dashboard-
/// login (`hermes_pkce`) rungs carry the native-OAuth transport;
/// refused endpoints never become rungs at all.
struct PrimaryRung {
    label: Option<String>,
    secret: String,
    base: String,
    transport: Arc<dyn Transport>,
}

/// [`make_transport`] with an explicit provider override: the
/// override wins over everything (explicit `--provider` is
/// highest precedence); below it, an explicit model-slug prefix
/// wins over the profile's `model.provider` config, which wins
/// over bare-model inference (see [`chat_wire_for_at`]). The one
/// constructor every surface shares (chat `--provider`, doctor
/// `--live` probe, plain chat): wire, key, base-url, and
/// missing-key errors are identical everywhere by construction.
/// The Codex wire keeps its single-OAuth-token rung (refresh
/// wrapper included); credential-pool ladders apply to the
/// OpenAI/Anthropic wires.
///
/// Fallback chain: unless the provider came from an explicit
/// override (the operator pinned this turn's provider, so the
/// turn's routing is unchanged), the primary credential ladder
/// is extended with one rung per usable `fallback_providers`
/// entry (see [`append_fallback_rungs`]) — cross-provider
/// included, each rung carrying its own transport, model, and
/// credential. The pool advances across rungs on
/// fallback-eligible verdicts and sanitizes the error it
/// finally returns. A single-rung result is returned bare
/// (no pool wrapper), exactly as before this wiring.
pub fn make_transport_with_provider(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    provider_override: Option<&str>,
) -> Result<Arc<dyn Transport>, String> {
    // The OAuth branch splits off before ordinary pool
    // construction: renewable logins never share a pool with
    // API-key credentials, and a relay pin can never borrow the
    // vendor token.
    if let Some(oauth) = oauth_route_provider(
        provider_override,
        model,
        config_model_provider_at(profile_home).as_deref(),
    ) {
        return make_oauth_transport_with_fallbacks(
            model,
            profile_home,
            secrets,
            provider_override,
            oauth,
        );
    }
    let ChatRoute {
        wire,
        base_url,
        codex_relay_key,
    } = chat_route_at(model, profile_home, secrets, provider_override)?;
    let explicit_override = provider_override
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.eq_ignore_ascii_case("auto"))
        .is_some();
    let slug = wire_slug(wire);
    let mut entries: Vec<hermes_providers::PoolEntry> = Vec::new();
    // Dedup key per rung: (provider slug, effective model,
    // secret, base) — primary rungs carry the turn model as
    // their effective model, fallback rungs their entry model.
    let mut seen: HashSet<(String, String, String, String)> = HashSet::new();
    let primary_missing: String;
    // Serving state for the primary credential-pool ladder, set
    // only on the pooled (non-Codex) path when at least one rung
    // survived availability filtering. Codex keeps its explicit
    // single-rung exclusion from pooled ladders.
    let mut primary_serving = None;
    let mut primary_pool_rows = Vec::new();
    if wire == JudgeWire::Codex {
        let official = is_official_codex_base_url(&base_url);
        let key = if official {
            codex_oauth_key(profile_home)
        } else {
            codex_relay_key
        };
        match key {
            Some(key) => {
                seen.insert((
                    slug.to_owned(),
                    model.to_owned(),
                    key.clone(),
                    base_url.clone(),
                ));
                let transport =
                    make_codex_transport(base_url.clone(), key, model, profile_home, official);
                entries.push(hermes_providers::PoolEntry::new(slug, transport));
                primary_missing = String::new();
            }
            None if official => {
                primary_missing = format!(
                    "no Codex OAuth token configured: sign in so {} holds \
                     providers.openai-codex tokens to chat with model {model}",
                    profile_home.join("auth.json").display()
                );
            }
            None => {
                primary_missing =
                    format!("Codex relay (model {model}) requires its own key in model.api_key");
            }
        }
    } else {
        let missing_key = || match wire {
            JudgeWire::OpenAi => format!(
                "no LLM API key configured: set OPENAI_API_KEY (or HERMES_LLM_API_KEY) \
                 in {} or your shell environment to chat with model {model}",
                profile_home.join(".env").display()
            ),
            JudgeWire::Anthropic => format!(
                "no Anthropic API key configured: set ANTHROPIC_API_KEY \
                 (or ANTHROPIC_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) in {} \
                 or your shell environment to chat with model {model}",
                profile_home.join(".env").display()
            ),
            JudgeWire::Codex => unreachable!("codex handled above"),
        };
        // Primary credential-pool ladder: disk rows plus
        // env-seeded `env:<VAR>` entries compete by priority
        // under the configured strategy (see
        // [`pool_candidates_at`] / [`prepare_pool`]). DEAD rows,
        // unexpired benches, and entries model-cooled for this
        // turn's model never rung; expired benches clear here
        // and persist. The env key no longer rungs unconditionally
        // first — it rungs at its seeded priority (a manual
        // priority-0 row beats it). With candidates but none
        // available, the missing-key refusal fires exactly as
        // before (unless a configured fallback entry can rung).
        let strategy = pool_strategy_at(profile_home, slug);
        let candidates = pool_candidates_at(profile_home, slug, wire, secrets);
        let prepared = prepare_pool(candidates, strategy, Some(model), now_unix_secs() as f64);
        let pool = PoolServingState::from_prepared(profile_home, slug, strategy, &prepared);
        let rung_indices = rung_indices_in_order(&prepared);
        let mut rungs: Vec<PrimaryRung> = Vec::new();
        // Primary rungs ladder first (appended at index 0): the
        // rung's position in rung order is its ladder index.
        // Dashboard-login (`hermes_pkce`) rungs ride the native
        // OAuth transport; a rung whose endpoint that constructor
        // refuses is excluded here and never reaches the ladder.
        let mut rung_map: Vec<(usize, String)> = Vec::new();
        for &index in &rung_indices {
            let credential = &prepared.credentials[index];
            let rung_base = credential
                .base_url
                .clone()
                .unwrap_or_else(|| base_url.clone());
            let transport: Arc<dyn Transport> =
                if wire == JudgeWire::Anthropic && is_anthropic_pkce_source(&credential.source) {
                    match make_anthropic_pkce_transport(
                        rung_base.clone(),
                        credential.secret.clone(),
                        model,
                    ) {
                        Ok(transport) => crate::provider_refresh_transport::watch_login(
                            Arc::new(transport),
                            profile_home,
                            "anthropic",
                            &credential.secret,
                        ),
                        Err(_) => continue,
                    }
                } else {
                    make_judge_transport(
                        wire,
                        rung_base.clone(),
                        credential.secret.clone(),
                        model,
                        profile_home,
                    )
                };
            let ladder_index = rungs.len();
            rung_map.push((ladder_index, credential.id.clone()));
            rungs.push(PrimaryRung {
                label: Some(credential.label.clone()),
                secret: credential.secret.clone(),
                base: rung_base,
                transport,
            });
        }
        primary_missing = if rungs.is_empty() {
            missing_key()
        } else {
            String::new()
        };
        if !rung_map.is_empty() {
            primary_serving = Some(PoolServingRungs {
                pool: Arc::new(pool),
                model: None,
                rung_map,
            });
            primary_pool_rows = prepared.credentials;
        }
        for rung in rungs {
            seen.insert((
                slug.to_owned(),
                model.to_owned(),
                rung.secret.clone(),
                rung.base.clone(),
            ));
            let mut entry = hermes_providers::PoolEntry::new(slug, rung.transport);
            if let Some(label) = rung.label {
                entry = entry.with_credential_label(label);
            }
            entries.push(entry);
        }
    }
    let mut fallback_servings = Vec::new();
    if !explicit_override {
        fallback_servings = append_fallback_rungs(
            &mut entries,
            &mut seen,
            profile_home,
            secrets,
            wire,
            &base_url,
            primary_serving
                .as_ref()
                .map(|rungs| (rungs, primary_pool_rows.as_slice())),
        );
    }
    assemble_serving_transport(
        entries,
        primary_missing,
        primary_serving,
        fallback_servings,
        usage_window_fallback_enabled(profile_home, secrets),
    )
}

fn usage_window_fallback_enabled(profile_home: &Path, secrets: &ProfileSecrets) -> bool {
    profile_config_value_with_secrets_at(profile_home, secrets)
        .and_then(|config| config["fallback"]["on_usage_window"].as_bool())
        .unwrap_or(false)
}

/// Assemble the serving transport from primary and fallback
/// rungs, shared by the legacy and OAuth constructors: an empty
/// ladder reports the primary's missing-credential error,
/// pooled ladders run through `PoolTransport` with serving
/// state, and a lone unpooled rung serves bare.
fn assemble_serving_transport(
    entries: Vec<hermes_providers::PoolEntry>,
    primary_missing: String,
    primary_serving: Option<PoolServingRungs>,
    fallback_servings: Vec<PoolServingRungs>,
    on_usage_window: bool,
) -> Result<Arc<dyn Transport>, String> {
    if entries.is_empty() {
        return Err(primary_missing);
    }
    if primary_serving.is_some() || !fallback_servings.is_empty() {
        // Pooled primary ladder (even a single rung) and/or
        // fallback groups with serving state: always run through
        // `PoolTransport` so serves record picks and failures
        // mark benches on every rung group. A single-rung pool
        // reports its failure as `Stopped` and returns the same
        // (sanitized) error the bare transport would have.
        let pool = hermes_providers::PoolTransport::new(entries)
            .map_err(|error| error.to_string())?
            .with_usage_window_fallback(on_usage_window);
        return Ok(Arc::new(PoolRecordingTransport {
            inner: Arc::new(pool),
            primary: primary_serving,
            fallbacks: fallback_servings,
        }));
    }
    if entries.len() == 1 {
        return Ok(entries.into_iter().next().expect("one rung").transport);
    }
    hermes_providers::PoolTransport::new(entries)
        .map(|pool| {
            Arc::new(pool.with_usage_window_fallback(on_usage_window)) as Arc<dyn Transport>
        })
        .map_err(|error| error.to_string())
}

/// OAuth-routed chat turn: one P7a primary rung on the canonical
/// base (no network at construction), then the normal configured
/// fallback ladder — which may itself hold OAuth rungs. A
/// missing login skips the primary rung; configured fallbacks
/// still serve, and the missing-login error propagates when no
/// rung can serve. Fallback entries never inherit the OAuth
/// canonical base across providers.
fn make_oauth_transport_with_fallbacks(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    provider_override: Option<&str>,
    oauth: OAuthProvider,
) -> Result<Arc<dyn Transport>, String> {
    if let Some(refusal) = oauth_foreign_pin_refusal(oauth, secrets.base_url_pin.as_deref()) {
        return Err(refusal);
    }
    let slug = oauth.slug();
    let mut entries: Vec<hermes_providers::PoolEntry> = Vec::new();
    let mut seen: HashSet<(String, String, String, String)> = HashSet::new();
    let primary_missing = match build_oauth_transport(profile_home, oauth, model) {
        Ok(transport) => {
            let base = oauth_canonical_base(profile_home, oauth).unwrap_or_default();
            seen.insert((slug.to_owned(), model.to_owned(), String::new(), base));
            entries.push(
                hermes_providers::PoolEntry::new(slug, transport).with_model(model.to_owned()),
            );
            String::new()
        }
        Err(missing) => missing,
    };
    let explicit_override = provider_override
        .map(str::trim)
        .filter(|p| !p.is_empty() && !p.eq_ignore_ascii_case("auto"))
        .is_some();
    let mut fallback_servings = Vec::new();
    if !explicit_override {
        fallback_servings = append_fallback_rungs(
            &mut entries,
            &mut seen,
            profile_home,
            secrets,
            JudgeWire::OpenAi,
            "",
            None,
        );
    }
    assemble_serving_transport(
        entries,
        primary_missing,
        None,
        fallback_servings,
        usage_window_fallback_enabled(profile_home, secrets),
    )
}

/// Whether a `terminal.backend` value permits registering the
/// terminal tool (local only; set `HERMES_NO_TERMINAL_TOOL=1`
/// to omit it regardless).
pub fn terminal_tool_allowed(backend: &str) -> bool {
    backend.trim().eq_ignore_ascii_case("local")
}

/// Whether `HERMES_NO_TERMINAL_TOOL=1` disables the terminal tool
/// for a registry. With a [`ProfileSecrets`] snapshot the value
/// resolves through it — captured process env over the profile
/// `.env` layering — so a profile `.env` setting counts again
/// without any process-env injection. `None` (a caller holding no
/// snapshot) falls back to the live process env, the pre-snapshot
/// behavior for those paths.
pub fn terminal_disabled(secrets: Option<&ProfileSecrets>) -> bool {
    match secrets {
        Some(secrets) => secrets.get("HERMES_NO_TERMINAL_TOOL") == Some("1"),
        None => std::env::var("HERMES_NO_TERMINAL_TOOL").as_deref() == Ok("1"),
    }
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

/// Per-(profile, reason) dedup for vision-omission notices
/// (M6): the old single process-wide `Once` hid omissions on
/// later profiles and misattributed unsupported routing to a
/// missing key. Each distinct profile+reason pair notices
/// exactly once per process; the notice names the real reason.
static VISION_OMITTED_NOTICES: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashSet<String>>,
> = std::sync::OnceLock::new();

fn notice_vision_omitted(profile_home: &Path, reason: &str) {
    let seen = VISION_OMITTED_NOTICES
        .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let key = format!("{}: {reason}", profile_home.display());
    let fresh = seen
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(key);
    if fresh {
        eprintln!(
            "notice: vision_analyze is not registered for {}: {reason}",
            profile_home.display()
        );
    }
}

/// Parsed profile `config.yaml` as a JSON value with upstream
/// `DEFAULT_CONFIG` merged underneath (see
/// `merged_profile_config_at`); missing or unparseable file reads
/// as no config, matching [`config_terminal_backend_at`].
pub(crate) fn profile_config_value_at(home: &Path) -> Option<serde_json::Value> {
    merged_profile_config_at(home)
}

/// [`profile_config_value_at`] with env expansion resolved
/// through a [`ProfileSecrets`] snapshot (see
/// [`profile_config_values_with_secrets_at`]) — the variant
/// registry builders holding secrets use for every string they
/// route by.
pub(crate) fn profile_config_value_with_secrets_at(
    home: &Path,
    secrets: &ProfileSecrets,
) -> Option<serde_json::Value> {
    profile_config_values_with_secrets_at(home, secrets).map(|values| values.merged)
}

/// One capability pin from the profile config: `web.<capability>`
/// (`search_backend` or `extract_backend`), else legacy
/// `web.backend` (upstream `_get_search_backend` /
/// `_get_extract_backend` pin order); `None` lets the capability
/// autodetect. File-explicit keys are consulted FIRST (in pin
/// order): the merged defaults always carry
/// `web.search_backend: ""`, so reading the merged view alone
/// would let that empty default mask an explicitly configured
/// legacy `web.backend`. Only when neither key is file-explicit
/// does the merged chain apply.
fn config_web_backend_pin_at(home: &Path, capability_key: &str) -> Option<String> {
    let values = profile_config_values_at(home)?;
    let merged_web = values.merged.get("web")?;
    let non_empty = |value: Option<&serde_json::Value>| {
        value
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    };
    for key in [capability_key, "backend"] {
        let explicit = [&values.raw, &values.managed]
            .iter()
            .any(|view| view.get("web").and_then(|web| web.get(key)).is_some());
        if explicit && let Some(pinned) = non_empty(merged_web.get(key)) {
            return Some(pinned);
        }
    }
    non_empty(merged_web.get(capability_key)).or_else(|| non_empty(merged_web.get("backend")))
}

/// `web.search_backend`, else legacy `web.backend`, from the
/// profile config; `None` lets the web-search client autodetect
/// its implemented subset.
fn config_web_search_backend_at(home: &Path) -> Option<String> {
    config_web_backend_pin_at(home, "search_backend")
}

/// `web.extract_backend`, else legacy `web.backend`, from the
/// profile config. Carried separately from the search pin (a
/// search pin never reroutes extraction and vice versa) for the
/// extract dispatch in E3a; `None` keeps the direct-fetch extract
/// default.
pub fn config_web_extract_backend_at(home: &Path) -> Option<String> {
    config_web_backend_pin_at(home, "extract_backend")
}

/// `web.extract_timeout` (vendor extract dispatch seconds) from a
/// merged profile config: a positive finite number is that many
/// seconds, zero or negative disables the vendor deadline
/// (`Duration::ZERO`, upstream `_extract_timeout_seconds`), and a
/// missing/invalid value leaves the handler default (120 s) in
/// place by returning `None`.
fn web_extract_timeout_from_config(
    config: Option<&serde_json::Value>,
) -> Option<std::time::Duration> {
    let seconds = config?
        .get("web")?
        .get("extract_timeout")?
        .as_f64()
        .filter(|s| s.is_finite())?;
    if seconds <= 0.0 {
        Some(std::time::Duration::ZERO)
    } else {
        std::time::Duration::try_from_secs_f64(seconds).ok()
    }
}

/// `web_extract` config for one profile turn (plan 08 E3a/E3b):
/// the strict extract provider pin
/// ([`config_web_extract_backend_at`], `None` keeps direct
/// fetch), Tavily/Exa/Firecrawl/Perplexity/Parallel endpoints
/// from profile secrets (each key/base env else the provider
/// default; an invalid operator base fails the build visibly,
/// mirroring [`core_web_search_client_at`]) plus the Keenable
/// slot (optional `KEENABLE_API_KEY`, provider-default base —
/// no operator base env upstream), and `web.extract_timeout`
/// from the merged config. Keys travel only inside this config;
/// no HTTP probe runs at load.
fn web_extract_config_at(
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    merged_config: Option<&serde_json::Value>,
    transport: Arc<dyn hermes_media::HttpTransport>,
) -> Result<hermes_tools::WebExtractConfig, String> {
    let mut config = hermes_tools::WebExtractConfig::new(transport);
    config.extract_provider = config_web_extract_backend_at(profile_home);
    for (provider, key_env, base_env, default_base) in [
        (
            hermes_media::web_search::TAVILY_BACKEND_NAME,
            "TAVILY_API_KEY",
            "TAVILY_BASE_URL",
            hermes_media::web_search::DEFAULT_TAVILY_BASE_URL,
        ),
        (
            hermes_media::web_search::EXA_BACKEND_NAME,
            "EXA_API_KEY",
            "EXA_BASE_URL",
            hermes_media::web_search::DEFAULT_EXA_BASE_URL,
        ),
        (
            hermes_media::web_search::FIRECRAWL_BACKEND_NAME,
            "FIRECRAWL_API_KEY",
            "FIRECRAWL_API_URL",
            hermes_media::web_search::DEFAULT_FIRECRAWL_BASE_URL,
        ),
        (
            hermes_media::web_search::PERPLEXITY_BACKEND_NAME,
            "PERPLEXITY_API_KEY",
            "PERPLEXITY_BASE_URL",
            hermes_media::web_search::DEFAULT_PERPLEXITY_BASE_URL,
        ),
        (
            hermes_media::web_search::PARALLEL_BACKEND_NAME,
            "PARALLEL_API_KEY",
            "PARALLEL_BASE_URL",
            hermes_media::web_search::DEFAULT_PARALLEL_BASE_URL,
        ),
    ] {
        let base_url =
            secret_nonempty(secrets, base_env).unwrap_or_else(|| default_base.to_owned());
        hermes_media::transport::validate_base_url(&base_url)
            .map_err(|e| format!("web extract config build failed: {e}"))?;
        config.provider_endpoints.insert(
            provider.to_string(),
            hermes_media::web_search::WebProviderEndpoint {
                base_url,
                api_key: secret_nonempty(secrets, key_env),
            },
        );
    }
    // Keenable (E3b): optional key; the base has no operator env
    // override upstream, so the provider default always applies.
    config.provider_endpoints.insert(
        hermes_media::web_search::KEENABLE_BACKEND_NAME.to_string(),
        hermes_media::web_search::WebProviderEndpoint {
            base_url: hermes_media::web_search::DEFAULT_KEENABLE_BASE_URL.to_owned(),
            api_key: secret_nonempty(secrets, "KEENABLE_API_KEY"),
        },
    );
    if let Some(timeout) = web_extract_timeout_from_config(merged_config) {
        config.extract_timeout = timeout;
    }
    Ok(config)
}

/// The upstream auxiliary slot fields beyond the model:
/// `auxiliary.vision.provider` / `.base_url` / `.api_key`
/// (trimmed, non-empty strings only). These route the aux
/// vision call independently of the main chat route (M6).
struct AuxVisionSlot {
    provider: Option<String>,
    base_url: Option<String>,
    api_key: Option<String>,
}

fn aux_vision_slot(config: Option<&serde_json::Value>) -> AuxVisionSlot {
    let vision = config
        .and_then(|c| c.get("auxiliary"))
        .and_then(|a| a.get("vision"));
    let field = |key: &str| {
        vision
            .and_then(|v| v.get(key))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    AuxVisionSlot {
        provider: field("provider"),
        base_url: field("base_url"),
        api_key: field("api_key"),
    }
}

/// The upstream auxiliary MCP sampling slot fields
/// (`auxiliary.mcp.provider` / `.base_url` / `.api_key` /
/// `.model`), mirroring [`AuxVisionSlot`]: when any of them
/// is set, sampling routes through the aux transport
/// independent of the main chat route; otherwise it uses
/// the main-route transport for the resolved model.
struct AuxMcpSlot {
    provider: Option<String>,
    base_url: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
}

fn aux_mcp_slot(config: Option<&serde_json::Value>) -> AuxMcpSlot {
    let mcp = config
        .and_then(|c| c.get("auxiliary"))
        .and_then(|a| a.get("mcp"));
    let field = |key: &str| {
        mcp.and_then(|v| v.get(key))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };
    AuxMcpSlot {
        provider: field("provider"),
        base_url: field("base_url"),
        api_key: field("api_key"),
        model: field("model"),
    }
}

/// Missing-key reason for an aux MCP sampling wire, naming
/// only env-var/file names (never values), mirroring
/// [`aux_vision_missing_key_reason`].
fn aux_mcp_missing_key_reason(wire: JudgeWire, model: &str, profile_home: &Path) -> String {
    match wire {
        JudgeWire::OpenAi => format!(
            "no API key for auxiliary MCP sampling provider openai (model {model}): set \
             OPENAI_API_KEY (or HERMES_LLM_API_KEY) or auxiliary.mcp.api_key in {}",
            profile_home.join(".env").display()
        ),
        JudgeWire::Anthropic => format!(
            "no API key for auxiliary MCP sampling provider anthropic (model {model}): set \
             ANTHROPIC_API_KEY (or ANTHROPIC_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) or \
             auxiliary.mcp.api_key in {}",
            profile_home.join(".env").display()
        ),
        JudgeWire::Codex => format!(
            "no Codex OAuth token for auxiliary MCP sampling provider openai-codex \
             (model {model}): sign in so {} holds providers.openai-codex tokens",
            profile_home.join("auth.json").display()
        ),
    }
}

/// Production [`mcp_requests::McpSampler`] (D7c): resolves
/// the selected aux transport per sampling request from
/// this profile's `auxiliary.mcp` slot against the captured
/// secret snapshot, falling back to the main-route transport
/// for the resolved model (the vision fallback shape). The
/// resolved model prefers the request's resolved model,
/// then the slot model, then the turn model.
struct AuxMcpSampler {
    profile_home: PathBuf,
    secrets: ProfileSecrets,
    fallback_model: Option<String>,
    config: Option<serde_json::Value>,
}

fn resolve_aux_base_url(
    wire: JudgeWire,
    slot_base_url: Option<&str>,
    config: Option<&serde_json::Value>,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> String {
    let aux_base = slot_base_url
        .map(str::to_owned)
        .unwrap_or_else(|| match wire {
            JudgeWire::Anthropic => configured_anthropic_base_url(config)
                .unwrap_or_default()
                .to_owned(),
            _ => String::new(),
        });
    resolve_judge_base(wire, &aux_base, profile_home, secrets)
}

impl mcp_requests::McpSampler for AuxMcpSampler {
    fn transport_for(&self, model: Option<&str>) -> Result<(Arc<dyn Transport>, String), String> {
        let slot = aux_mcp_slot(self.config.as_ref());
        let effective = model
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_owned)
            .or_else(|| slot.model.clone())
            .or_else(|| self.fallback_model.clone())
            .unwrap_or_else(|| resolve_chat_model(&self.profile_home, None, &self.secrets));
        let routed = slot.model.is_some()
            || slot.provider.is_some()
            || slot.base_url.is_some()
            || slot.api_key.is_some();
        if routed {
            let wire = vision_wire_for(slot.provider.as_deref(), &effective).map_err(|error| {
                format!("auxiliary MCP sampling route unavailable (model {effective}): {error}")
            })?;
            let base_url = resolve_aux_base_url(
                wire,
                slot.base_url.as_deref(),
                self.config.as_ref(),
                &self.profile_home,
                &self.secrets,
            );
            let transport = make_aux_judge_transport(
                wire,
                base_url,
                slot.api_key.as_deref().unwrap_or(""),
                &effective,
                &self.profile_home,
                &self.secrets,
            )
            .ok_or_else(|| aux_mcp_missing_key_reason(wire, &effective, &self.profile_home))?;
            return Ok((transport, effective));
        }
        let transport =
            make_transport(&effective, &self.profile_home, &self.secrets).map_err(|error| {
                format!("MCP sampling model route unavailable (model {effective}): {error}")
            })?;
        Ok((transport, effective))
    }
}

/// The production auxiliary MCP sampler for one profile turn
/// (see [`AuxMcpSampler`]): the shared `auxiliary.mcp` route
/// against the captured secret snapshot, falling back to the
/// turn model. Turn runners outside this crate (the CLI gates)
/// install it through their own `with_mcp_host` builders.
pub fn aux_mcp_sampler(
    profile_home: &Path,
    secrets: &ProfileSecrets,
    fallback_model: Option<String>,
) -> Arc<dyn mcp_requests::McpSampler> {
    Arc::new(AuxMcpSampler {
        profile_home: profile_home.to_path_buf(),
        secrets: secrets.clone(),
        fallback_model,
        config: profile_config_value_with_secrets_at(profile_home, secrets),
    })
}

/// One turn's D7c MCP binding, constructed exactly as the
/// shared turn runner constructs it (`run_common_turn`): the
/// turn cancellation and current runtime captured now, the
/// caller's consent surface when it has one (a chat gate on
/// agent-crate turns; `None` unattended), and the production
/// auxiliary sampler for this profile and turn model.
pub fn turn_mcp_binding(
    cancel: crate::CancellationToken,
    consent_prompt: Option<Arc<dyn hermes_security::ApprovalPrompt>>,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    fallback_model: Option<String>,
) -> mcp_requests::TurnMcpBinding {
    let mut binding = mcp_requests::TurnMcpBinding::capture(cancel);
    if let Some(prompt) = consent_prompt {
        binding = binding.with_consent_prompt(prompt);
    }
    binding.with_sampler(aux_mcp_sampler(profile_home, secrets, fallback_model))
}

/// Wire for the auxiliary vision model: the slot's explicit
/// `provider` wins (tier 1 of [`chat_wire_for_at`]); with no
/// explicit provider the model's prefix decides
/// (`anthropic/...`, bare `claude*`, Codex prefixes) — the MAIN
/// `model.provider` never leaks into aux routing, so an OpenAI
/// main route can no longer send an Anthropic vision selection
/// to the wrong service (M6).
fn vision_wire_for(slot_provider: Option<&str>, model: &str) -> Result<JudgeWire, String> {
    chat_wire_for_at(slot_provider, None, model)
}

/// Missing-key reason for an aux vision wire, naming only
/// env-var/file names (never values), mirroring
/// [`make_transport_with_provider`]'s errors.
fn aux_vision_missing_key_reason(wire: JudgeWire, model: &str, profile_home: &Path) -> String {
    match wire {
        JudgeWire::OpenAi => format!(
            "no API key for auxiliary vision provider openai (model {model}): set \
             OPENAI_API_KEY (or HERMES_LLM_API_KEY) or auxiliary.vision.api_key in {}",
            profile_home.join(".env").display()
        ),
        JudgeWire::Anthropic => format!(
            "no API key for auxiliary vision provider anthropic (model {model}): set \
             ANTHROPIC_API_KEY (or ANTHROPIC_TOKEN, CLAUDE_CODE_OAUTH_TOKEN) or \
             auxiliary.vision.api_key in {}",
            profile_home.join(".env").display()
        ),
        JudgeWire::Codex => format!(
            "no Codex OAuth token for auxiliary vision provider openai-codex \
             (model {model}): sign in so {} holds providers.openai-codex tokens",
            profile_home.join("auth.json").display()
        ),
    }
}

/// Vision tool config for the core registry: transport for the
/// auxiliary vision model (`auxiliary.vision.model` /
/// `AUXILIARY_VISION_MODEL`) when configured — routed by the
/// aux slot's own provider/base_url/api_key (see
/// [`aux_vision_slot`] / [`vision_wire_for`]) — else for the
/// main chat model (upstream's router fallback, main routing).
/// `Err(reason)` when no transport resolves (missing key,
/// unsupported slot provider): the caller omits the tool with
/// a notice naming the actual reason instead of registering a
/// handler that can only fail.
#[cfg(test)]
fn vision_config_at(
    profile_home: &Path,
    secrets: &ProfileSecrets,
    roots: Vec<PathBuf>,
    http_transport: Arc<dyn hermes_media::HttpTransport>,
) -> Result<hermes_tools::VisionToolConfig, String> {
    vision_config_at_with_fallback_model(profile_home, secrets, roots, http_transport, None)
}

/// [`vision_config_at`] with the turn's resolved main model for
/// the fallback branch: when the caller already resolved the
/// turn model (the unattended path resolves it with its
/// `python_root` before building the registry), the vision
/// fallback uses THAT model — the same one `make_transport`
/// was built with for the turn — instead of independently
/// re-resolving with `python_root: None`, which diverges
/// whenever the Python-live home carries the model. `None`
/// keeps the historical independent resolution.
fn vision_config_at_with_fallback_model(
    profile_home: &Path,
    secrets: &ProfileSecrets,
    roots: Vec<PathBuf>,
    http_transport: Arc<dyn hermes_media::HttpTransport>,
    fallback_model: Option<&str>,
) -> Result<hermes_tools::VisionToolConfig, String> {
    let config_value = profile_config_value_with_secrets_at(profile_home, secrets);
    let aux = hermes_tools::resolve_vision_model(
        config_value.as_ref(),
        secrets.get(hermes_tools::AUXILIARY_VISION_MODEL_ENV),
    );
    match aux {
        Some(model) => {
            let slot = aux_vision_slot(config_value.as_ref());
            let wire = vision_wire_for(slot.provider.as_deref(), &model).map_err(|error| {
                format!(
                    "auxiliary vision provider {:?} is not available in this build \
                     (model {model}): {error}",
                    slot.provider.as_deref().unwrap_or("(prefix-inferred)")
                )
            })?;
            // Slot `base_url` wins on every wire; without one
            // the Anthropic wire honors `model.base_url` only
            // when `model.provider` resolves to Anthropic, and
            // the rest fall to their existing resolution defaults.
            let base_url = resolve_aux_base_url(
                wire,
                slot.base_url.as_deref(),
                config_value.as_ref(),
                profile_home,
                secrets,
            );
            let codex_relay = wire == JudgeWire::Codex && !is_official_codex_base_url(&base_url);
            let transport = make_aux_judge_transport(
                wire,
                base_url,
                slot.api_key.as_deref().unwrap_or(""),
                &model,
                profile_home,
                secrets,
            )
            .ok_or_else(|| {
                if codex_relay {
                    format!("Codex relay (model {model}) requires its own key in auxiliary.vision.api_key")
                } else {
                    aux_vision_missing_key_reason(wire, &model, profile_home)
                }
            })?;
            Ok(hermes_tools::VisionToolConfig::new(
                transport,
                model,
                roots,
                http_transport,
            ))
        }
        None => {
            let model = fallback_model
                .map(str::to_owned)
                .unwrap_or_else(|| resolve_chat_model(profile_home, None, secrets));
            let transport = make_transport(&model, profile_home, secrets).map_err(|error| {
                format!("main-model fallback transport unresolved (model {model}): {error}")
            })?;
            Ok(hermes_tools::VisionToolConfig::new(
                transport,
                model,
                roots,
                http_transport,
            ))
        }
    }
}

/// Non-empty trimmed secret value from a snapshot (never printed).
fn secret_nonempty(secrets: Option<&ProfileSecrets>, key: &str) -> Option<String> {
    secrets
        .and_then(|s| s.get(key))
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
}

/// Trimmed non-empty string at `config[section][key]`.
fn config_string_at(
    config: Option<&serde_json::Value>,
    section: &str,
    key: &str,
) -> Option<String> {
    let value = config?.get(section)?.get(key)?.as_str()?.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

/// `image_gen.provider` / `video_gen.provider` selection from the
/// merged profile config (upstream per-provider plugin blocks:
/// `image_gen.<name>.model` / `.base_url` under the section).
fn media_provider_selection(config: Option<&serde_json::Value>, section: &str) -> Option<String> {
    config_string_at(config, section, "provider").map(|p| p.to_ascii_lowercase())
}

/// Per-provider model pin: `section.<provider>.model`, else the
/// shared top-level `section.model` (upstream `_common` order).
fn media_provider_model(
    config: Option<&serde_json::Value>,
    section: &str,
    provider: &str,
) -> Option<String> {
    config
        .and_then(|c| c.get(section))
        .and_then(|s| s.get(provider))
        .and_then(|p| p.get("model"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
        .or_else(|| config_string_at(config, section, "model"))
}

/// Per-provider base URL override (`section.<provider>.base_url`);
/// empty selects the handler's provider-default base.
fn media_provider_base_url(
    config: Option<&serde_json::Value>,
    section: &str,
    provider: &str,
) -> String {
    config
        .and_then(|c| c.get(section))
        .and_then(|s| s.get(provider))
        .and_then(|p| p.get("base_url"))
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_owned()
}

/// One keyed provider endpoint resolved from profile secrets +
/// config, or `None` when no key is configured (the handler then
/// answers a named `auth_required` error naming the env var).
/// Keys travel only inside this struct; nothing here prints them.
fn media_endpoint(
    config: Option<&serde_json::Value>,
    section: &str,
    provider: &str,
    key_envs: &[&str],
    secrets: Option<&ProfileSecrets>,
) -> Option<hermes_tools::ProviderEndpoint> {
    let api_key = key_envs
        .iter()
        .find_map(|env| secret_nonempty(secrets, env))?;
    Some(hermes_tools::ProviderEndpoint {
        api_key: Some(api_key),
        base_url: media_provider_base_url(config, section, provider),
        model: media_provider_model(config, section, provider),
    })
}

/// Whether a base candidate sits on the xAI inference origin
/// (upstream `_xai_validate_inference_base_url` with
/// `allow_grok_proxy=False`): HTTPS, host `x.ai` or a `*.x.ai`
/// subdomain, no userinfo or backslash in the authority, and a
/// numeric port when one is present. The grok chat proxy host is
/// deliberately not accepted for direct media REST endpoints.
fn xai_base_is_inference_pinned(candidate: &str) -> bool {
    let trimmed = candidate.trim().trim_end_matches('/');
    if trimmed.contains('\\') {
        return false;
    }
    let Some(rest) = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("HTTPS://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = match authority.rsplit_once(':') {
        Some((host, port)) => {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            host
        }
        None => authority,
    };
    let host = host.to_ascii_lowercase();
    host == "x.ai" || host.ends_with(".x.ai")
}

/// Profile xAI base for image endpoints: the candidate when it is
/// pinned to the inference origin, else the api.x.ai default
/// (upstream warn-and-fallback, so a bearer is never sent to an
/// unverified host).
fn xai_inference_base_or_default(candidate: &str) -> String {
    if xai_base_is_inference_pinned(candidate) {
        candidate.trim().trim_end_matches('/').to_string()
    } else {
        hermes_media::web_search::DEFAULT_XAI_BASE_URL.to_owned()
    }
}

/// xAI OAuth bearer from one profile's `auth.json`: the first
/// healthy `credential_pool.xai-oauth` entry (priority order), else
/// the `providers.xai-oauth` singleton token. Secret values never
/// surface in labels or errors.
fn xai_oauth_token_at(profile_home: &Path) -> Option<String> {
    for credential in pool_credentials_at(profile_home, "xai-oauth") {
        if matches!(credential.status, CredentialStatus::Ok) {
            let secret = credential.secret.trim();
            if !secret.is_empty() {
                return Some(secret.to_owned());
            }
        }
    }
    let value = read_codex_store(profile_home)?;
    let state = value.get("providers")?.get("xai-oauth")?;
    codex_access_token(state).map(str::to_owned)
}

/// Nous account bearer for the Portal runtime (plan 08 F4): the
/// first healthy `credential_pool.nous` entry (priority order),
/// else the `providers.nous` singleton token in `auth.json`.
/// Secret values never surface in labels or errors.
fn nous_oauth_token_at(profile_home: &Path) -> Option<String> {
    for credential in pool_credentials_at(profile_home, "nous") {
        if matches!(credential.status, CredentialStatus::Ok) {
            let secret = credential.secret.trim();
            if !secret.is_empty() {
                return Some(secret.to_owned());
            }
        }
    }
    let value = read_codex_store(profile_home)?;
    let state = value.get("providers")?.get("nous")?;
    codex_access_token(state).map(str::to_owned)
}

/// xAI search credential for one profile: OAuth bearer first
/// (upstream `resolve_xai_http_credentials` order), else the
/// profile's `XAI_API_KEY` secret. Returns `(bearer, is_oauth)`.
fn resolve_xai_search_credentials(
    profile_home: Option<&Path>,
    secrets: Option<&ProfileSecrets>,
) -> (Option<String>, bool) {
    if let Some(home) = profile_home
        && let Some(token) = xai_oauth_token_at(home)
    {
        return (Some(token), true);
    }
    (secret_nonempty(secrets, "XAI_API_KEY"), false)
}

/// `web.xai` settings (model, timeout, domain filters) for one
/// profile from the merged config; absent or malformed fields keep
/// the client defaults (upstream `_load_xai_web_config` /
/// `_coerce` semantics). Domain lists keep string entries only;
/// the client trims and caps them at five.
fn xai_search_config_at(profile_home: Option<&Path>) -> hermes_media::web_search::XaiSearchConfig {
    let mut config = hermes_media::web_search::XaiSearchConfig::new();
    let Some(home) = profile_home else {
        return config;
    };
    let Some(web_xai) = profile_config_values_at(home).and_then(|values| {
        values
            .merged
            .get("web")
            .and_then(|web| web.get("xai"))
            .cloned()
    }) else {
        return config;
    };
    if let Some(model) = web_xai.get("model").and_then(|v| v.as_str()) {
        config = config.with_model(model);
    }
    let timeout_secs = web_xai.get("timeout").and_then(|value| {
        value
            .as_f64()
            .or_else(|| value.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
    });
    if let Some(secs) = timeout_secs.filter(|s| s.is_finite() && *s > 0.0) {
        config = config.with_timeout(std::time::Duration::from_secs_f64(secs));
    }
    let domains = |key: &str| {
        web_xai
            .get(key)
            .and_then(|v| v.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };
    config = config
        .with_allowed_domains(domains("allowed_domains"))
        .with_excluded_domains(domains("excluded_domains"));
    config
}

/// Core `web_search` client from one profile's secret snapshot:
/// Brave key via the constructor, Tavily/Exa keys and their
/// `TAVILY_BASE_URL`/`EXA_BASE_URL` overrides (else the provider
/// defaults), the operator-hosted SearXNG instance from
/// `SEARXNG_URL` (no default; absent leaves it unconfigured), the
/// optional Keenable key (`KEENABLE_API_KEY`; base has no operator
/// override upstream), Firecrawl (`FIRECRAWL_API_URL` else the
/// cloud default, optional `FIRECRAWL_API_KEY`), Perplexity
/// (`PERPLEXITY_BASE_URL` else the provider default,
/// `PERPLEXITY_API_KEY`), Parallel (`PARALLEL_BASE_URL` else the
/// SDK default, `PARALLEL_API_KEY`, `PARALLEL_SEARCH_MODE`
/// resolved by the client), and the managed Nous gateway when
/// `TOOL_GATEWAY_USER_TOKEN` is present (origins derived via
/// [`hermes_media::web_search::providers::build_vendor_gateway_url`]
/// from per-vendor `*_GATEWAY_URL` overrides or
/// `TOOL_GATEWAY_DOMAIN`/`TOOL_GATEWAY_SCHEME`), all via typed
/// provider slots ([`hermes_media::web_search::WebProviderEndpoint`]).
/// Reads only `secrets` (profile `.env` over the captured process
/// snapshot); ambient process env is never borrowed when a profile
/// scope is authoritative, and no HTTP probe runs at config load.
/// An invalid operator base URL fails the build visibly with the
/// same message shape as the constructor. No keys at all keeps the
/// keyless DDGS default inside the client. xAI (E2e) additionally
/// reads the profile's `auth.json` xAI OAuth bearer (pool
/// `xai-oauth` first, then the `providers.xai-oauth` singleton)
/// before `XAI_API_KEY`, its base from `HERMES_XAI_BASE_URL` /
/// `XAI_BASE_URL` profile secrets else `https://api.x.ai/v1`, and
/// `web.xai` settings (model, timeout, domain filters) from the
/// merged profile config; xAI stays pin-only, never autodetected.
#[cfg(test)]
fn core_web_search_client(
    transport: Arc<dyn hermes_media::HttpTransport>,
    secrets: Option<&ProfileSecrets>,
) -> Result<hermes_media::WebSearchClient, String> {
    core_web_search_client_at(transport, secrets, None)
}

fn core_web_search_client_at(
    transport: Arc<dyn hermes_media::HttpTransport>,
    secrets: Option<&ProfileSecrets>,
    profile_home: Option<&Path>,
) -> Result<hermes_media::WebSearchClient, String> {
    let brave_key = secret_nonempty(secrets, "BRAVE_SEARCH_API_KEY");
    let mut client = hermes_media::WebSearchClient::new(transport, brave_key)
        .map_err(|e| format!("web search client build failed: {e}"))?;
    for (provider, key_env, base_env, default_base) in [
        (
            hermes_media::web_search::TAVILY_BACKEND_NAME,
            "TAVILY_API_KEY",
            "TAVILY_BASE_URL",
            hermes_media::web_search::DEFAULT_TAVILY_BASE_URL,
        ),
        (
            hermes_media::web_search::EXA_BACKEND_NAME,
            "EXA_API_KEY",
            "EXA_BASE_URL",
            hermes_media::web_search::DEFAULT_EXA_BASE_URL,
        ),
    ] {
        let base_url =
            secret_nonempty(secrets, base_env).unwrap_or_else(|| default_base.to_owned());
        // Pre-validate so an operator-supplied base fails the build
        // here; the slot builder itself falls back to the default.
        hermes_media::transport::validate_base_url(&base_url)
            .map_err(|e| format!("web search client build failed: {e}"))?;
        client = client.with_provider_endpoint(
            provider,
            hermes_media::web_search::WebProviderEndpoint {
                base_url,
                api_key: secret_nonempty(secrets, key_env),
            },
        );
    }
    // SearXNG (E2b): operator-hosted instance from SEARXNG_URL (no
    // default); absent leaves the slot unconfigured so a searxng pin
    // fails missing-URL instead of rerouting to another vendor.
    if let Some(base_url) = secret_nonempty(secrets, "SEARXNG_URL") {
        hermes_media::transport::validate_base_url(&base_url)
            .map_err(|e| format!("web search client build failed: {e}"))?;
        client = client.with_provider_endpoint(
            hermes_media::web_search::SEARXNG_BACKEND_NAME,
            hermes_media::web_search::WebProviderEndpoint {
                base_url,
                api_key: None,
            },
        );
    }
    // Keenable (E2b): optional key; the base has no operator env
    // override upstream, so the provider default always applies.
    client = client.with_provider_endpoint(
        hermes_media::web_search::KEENABLE_BACKEND_NAME,
        hermes_media::web_search::WebProviderEndpoint {
            base_url: hermes_media::web_search::DEFAULT_KEENABLE_BASE_URL.to_owned(),
            api_key: secret_nonempty(secrets, "KEENABLE_API_KEY"),
        },
    );
    // Firecrawl (E2c): FIRECRAWL_API_URL else the cloud default,
    // optional FIRECRAWL_API_KEY (keyless direct wire on a pin).
    // Pre-validate so an operator base fails the build here.
    let firecrawl_base = secret_nonempty(secrets, "FIRECRAWL_API_URL")
        .unwrap_or_else(|| hermes_media::web_search::DEFAULT_FIRECRAWL_BASE_URL.to_owned());
    hermes_media::transport::validate_base_url(&firecrawl_base)
        .map_err(|e| format!("web search client build failed: {e}"))?;
    client = client.with_provider_endpoint(
        hermes_media::web_search::FIRECRAWL_BACKEND_NAME,
        hermes_media::web_search::WebProviderEndpoint {
            base_url: firecrawl_base,
            api_key: secret_nonempty(secrets, "FIRECRAWL_API_KEY"),
        },
    );
    // Perplexity (E2c): PERPLEXITY_BASE_URL else the provider
    // default, PERPLEXITY_API_KEY (direct pin requires it).
    let perplexity_base = secret_nonempty(secrets, "PERPLEXITY_BASE_URL")
        .unwrap_or_else(|| hermes_media::web_search::DEFAULT_PERPLEXITY_BASE_URL.to_owned());
    hermes_media::transport::validate_base_url(&perplexity_base)
        .map_err(|e| format!("web search client build failed: {e}"))?;
    client = client.with_provider_endpoint(
        hermes_media::web_search::PERPLEXITY_BACKEND_NAME,
        hermes_media::web_search::WebProviderEndpoint {
            base_url: perplexity_base,
            api_key: secret_nonempty(secrets, "PERPLEXITY_API_KEY"),
        },
    );
    // Parallel (E2d): PARALLEL_BASE_URL else the SDK default,
    // PARALLEL_API_KEY (keyed pin/autodetect; a keyless pin is the
    // client's missing-key error), PARALLEL_SEARCH_MODE through
    // the client resolver. Pre-validate the operator base.
    let parallel_base = secret_nonempty(secrets, "PARALLEL_BASE_URL")
        .unwrap_or_else(|| hermes_media::web_search::DEFAULT_PARALLEL_BASE_URL.to_owned());
    hermes_media::transport::validate_base_url(&parallel_base)
        .map_err(|e| format!("web search client build failed: {e}"))?;
    client = client.with_provider_endpoint(
        hermes_media::web_search::PARALLEL_BACKEND_NAME,
        hermes_media::web_search::WebProviderEndpoint {
            base_url: parallel_base,
            api_key: secret_nonempty(secrets, "PARALLEL_API_KEY"),
        },
    );
    if let Some(mode) = secret_nonempty(secrets, "PARALLEL_SEARCH_MODE") {
        client = client.with_parallel_search_mode(&mode);
    }
    // Managed Nous gateway (E2c): an explicit TOOL_GATEWAY_USER_TOKEN
    // in profile secrets is the grant signal available here (portal
    // entitlement resolution is C2/C3 work). Origins derive from
    // per-vendor *_GATEWAY_URL overrides or TOOL_GATEWAY_DOMAIN /
    // TOOL_GATEWAY_SCHEME via the upstream builder; an invalid
    // derivation fails the build visibly instead of silently
    // dropping the managed route.
    if let Some(bearer) = secret_nonempty(secrets, "TOOL_GATEWAY_USER_TOKEN") {
        let domain = secret_nonempty(secrets, "TOOL_GATEWAY_DOMAIN");
        let scheme = secret_nonempty(secrets, "TOOL_GATEWAY_SCHEME");
        let perplexity_origin = hermes_media::web_search::providers::build_vendor_gateway_url(
            hermes_media::web_search::PERPLEXITY_BACKEND_NAME,
            secret_nonempty(secrets, "PERPLEXITY_GATEWAY_URL").as_deref(),
            domain.as_deref(),
            scheme.as_deref(),
        )
        .ok_or_else(|| {
            "web search client build failed: invalid managed Perplexity gateway origin".to_string()
        })?;
        let firecrawl_origin = hermes_media::web_search::providers::build_vendor_gateway_url(
            hermes_media::web_search::FIRECRAWL_BACKEND_NAME,
            secret_nonempty(secrets, "FIRECRAWL_GATEWAY_URL").as_deref(),
            domain.as_deref(),
            scheme.as_deref(),
        )
        .ok_or_else(|| {
            "web search client build failed: invalid managed Firecrawl gateway origin".to_string()
        })?;
        client = client.with_nous_web_gateway(hermes_media::web_search::NousWebGateway {
            perplexity_origin,
            firecrawl_origin,
            bearer,
        });
    }
    // xAI (E2e): OAuth-first profile credentials, operator base
    // override else the api.x.ai default (pre-validated so an
    // invalid base fails the build here), and `web.xai` settings.
    // The OAuth refresher re-resolves the profile bearer from
    // `auth.json`; the client retries only on a different token,
    // so an unchanged bearer never burns the retry.
    let xai_base = secret_nonempty(secrets, "HERMES_XAI_BASE_URL")
        .or_else(|| secret_nonempty(secrets, "XAI_BASE_URL"))
        .unwrap_or_else(|| hermes_media::web_search::DEFAULT_XAI_BASE_URL.to_owned());
    hermes_media::transport::validate_base_url(&xai_base)
        .map_err(|e| format!("web search client build failed: {e}"))?;
    let (xai_key, xai_is_oauth) = resolve_xai_search_credentials(profile_home, secrets);
    let mut xai_config = xai_search_config_at(profile_home);
    if xai_is_oauth {
        xai_config = xai_config.with_oauth(true);
        if let Some(home) = profile_home {
            let home = home.to_path_buf();
            xai_config = xai_config.with_refresher(Arc::new(move |hint: &str| {
                xai_oauth_token_at(&home).filter(|token| token != hint)
            }));
        }
    }
    client = client.with_xai_config(&xai_base, xai_key, xai_config);
    Ok(client)
}

/// Media cache root under the (canonicalized when possible)
/// profile home: generated bytes land in `cache/generated/…` and
/// the handlers refuse any cache that does not lexical-descend
/// from `profile_home`.
fn media_roots(profile_home: &Path) -> (PathBuf, PathBuf) {
    let home = std::fs::canonicalize(profile_home).unwrap_or_else(|_| profile_home.to_path_buf());
    let cache = home.join("cache");
    (cache, home)
}

/// `image_generate` config: implemented providers only (`fal`,
/// `deepinfra`, `openai`, `meta-ai`, `krea`, `openrouter`, `xai`
/// endpoints keyed from profile secrets; `meta-ai` keys in
/// order `MODEL_API_KEY` > `META_API_KEY` > `META_MODEL_API_KEY`,
/// with `META_BASE_URL` / `META_IMAGE_MODEL` env overrides;
/// `krea` from `KREA_API_KEY` with the `KREA_IMAGE_MODEL` env
/// override; `openrouter` keys from `OPENROUTER_API_KEY` with
/// `OPENROUTER_IMAGE_MODEL` pinning the chat model over scoped
/// config; `xai` from the profile `xai-oauth` pool first, else
/// `XAI_API_KEY`, with `XAI_IMAGE_MODEL` pinning the model over
/// scoped config and its base pinned to the xAI inference origin
/// so a bearer can never be sent to another host; `openai-codex`
/// from the profile `providers.openai-codex` OAuth grant together
/// with its allowlisted official base, inserted only when an
/// active grant exists so selection never falls back to an API
/// key). Managed Nous (plan 08 F4): an explicit
/// `TOOL_GATEWAY_USER_TOKEN` profile secret attaches the scoped
/// managed config — FAL/Krea gateway origins derived via
/// `build_vendor_gateway_url` (`FAL_GATEWAY_URL` /
/// `KREA_GATEWAY_URL` over `TOOL_GATEWAY_DOMAIN` /
/// `TOOL_GATEWAY_SCHEME`), the Portal runtime resolved to the
/// canonical Nous inference base (candidate
/// `image_gen.nous.base_url`), the profile `nous` OAuth bearer
/// for Portal, and the stored model (`NOUS_IMAGE_MODEL` over
/// `image_gen.nous.model` over shared `image_gen.model`); the
/// handler routes by that model and never falls back to a direct
/// key. Legacy `image_gen.use_gateway: true` with no selection
/// (or a `fal` selection) selects `nous`. Unset selection keeps
/// the fal fallback inside the handler.
fn image_gen_config(
    profile_home: &Path,
    config: Option<&serde_json::Value>,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn hermes_media::HttpTransport>,
) -> hermes_tools::ImageGenToolConfig {
    let mut providers = std::collections::HashMap::new();
    for (provider, key_envs) in [
        ("fal", &["FAL_KEY"][..]),
        ("deepinfra", &["DEEPINFRA_API_KEY"][..]),
        ("openai", &["OPENAI_API_KEY", "HERMES_LLM_API_KEY"][..]),
        (
            "meta-ai",
            &["MODEL_API_KEY", "META_API_KEY", "META_MODEL_API_KEY"][..],
        ),
        ("krea", &["KREA_API_KEY"][..]),
        ("openrouter", &["OPENROUTER_API_KEY"][..]),
    ] {
        if let Some(endpoint) = media_endpoint(config, "image_gen", provider, key_envs, secrets) {
            providers.insert(provider.to_owned(), endpoint);
        }
    }
    // Meta env overrides outrank scoped config (upstream precedence);
    // unknown ids fall back to the catalog default in the handler.
    if let Some(endpoint) = providers.get_mut("meta-ai") {
        if endpoint.base_url.is_empty()
            && let Some(base) = secret_nonempty(secrets, "META_BASE_URL")
        {
            endpoint.base_url = base;
        }
        if let Some(model) = secret_nonempty(secrets, "META_IMAGE_MODEL") {
            endpoint.model = Some(model);
        }
    }
    // Krea model env override outranks scoped config (upstream
    // precedence `KREA_IMAGE_MODEL` > `image_gen.krea.model` >
    // `image_gen.model`); unknown ids fall back to the catalog
    // default in the handler.
    if let Some(endpoint) = providers.get_mut("krea")
        && let Some(model) = secret_nonempty(secrets, "KREA_IMAGE_MODEL")
    {
        endpoint.model = Some(model);
    }
    // OpenRouter image model pin: `OPENROUTER_IMAGE_MODEL` env
    // outranks scoped config (upstream precedence); a pin is a
    // single-model chain, unset keeps the handler's default chain.
    if let Some(endpoint) = providers.get_mut("openrouter")
        && let Some(model) = secret_nonempty(secrets, "OPENROUTER_IMAGE_MODEL")
    {
        endpoint.model = Some(model);
    }
    // OpenAI image endpoint base: `image_gen.openai.base_url`
    // (via media_endpoint) else the chat `model.base_url` the
    // upstream openai plugin also honors.
    if let Some(endpoint) = providers.get_mut("openai")
        && endpoint.base_url.is_empty()
        && let Some(base) = config_base_url_at(profile_home)
    {
        endpoint.base_url = base;
    }
    // xAI (F2): profile `xai-oauth` pool credentials first (the
    // port's provider-pool resolution shared with xAI web search),
    // else `XAI_API_KEY`. Base precedence mirrors upstream
    // credential resolution: `HERMES_XAI_BASE_URL` >
    // `XAI_BASE_URL` > `image_gen.xai.base_url` > provider
    // default, pinned to the xAI inference origin here — the one
    // place that knows whether the bearer is an OAuth token —
    // so it can never be sent to another host; an unpinned
    // candidate falls back to the default (upstream
    // warn-and-fallback). `XAI_IMAGE_MODEL` outranks scoped config.
    if let (Some(credential), _is_oauth) =
        resolve_xai_search_credentials(Some(profile_home), secrets)
    {
        let candidate = secret_nonempty(secrets, "HERMES_XAI_BASE_URL")
            .or_else(|| secret_nonempty(secrets, "XAI_BASE_URL"))
            .or_else(|| {
                let configured = media_provider_base_url(config, "image_gen", "xai");
                (!configured.is_empty()).then_some(configured)
            });
        let base_url = match candidate {
            None => String::new(),
            Some(candidate) => xai_inference_base_or_default(&candidate),
        };
        let model = secret_nonempty(secrets, "XAI_IMAGE_MODEL")
            .or_else(|| media_provider_model(config, "image_gen", "xai"));
        providers.insert(
            "xai".to_owned(),
            hermes_tools::ProviderEndpoint {
                api_key: Some(credential),
                base_url,
                model,
            },
        );
    }
    // Codex (F3c): the profile `providers.openai-codex` OAuth
    // access token together with its allowlisted official base —
    // `image_gen.openai-codex.base_url` only when it passes the
    // official-endpoint check, else the Codex backend default —
    // resolved as one pair from the active Codex provider, never
    // from image tool arguments. No active grant inserts no
    // endpoint: the handler answers the named `auth_required`
    // authorization guidance and never falls back to an API key.
    // `OPENAI_IMAGE_MODEL` outranks scoped config.
    if let Some(oauth_token) = codex_oauth_key(profile_home) {
        let candidate = media_provider_base_url(config, "image_gen", "openai-codex");
        let base_url = if !candidate.is_empty() && is_official_codex_base_url(&candidate) {
            candidate.trim().trim_end_matches('/').to_string()
        } else {
            JUDGE_CODEX_BASE_URL.to_owned()
        };
        let model = secret_nonempty(secrets, "OPENAI_IMAGE_MODEL")
            .or_else(|| media_provider_model(config, "image_gen", "openai-codex"));
        providers.insert(
            "openai-codex".to_owned(),
            hermes_tools::ProviderEndpoint {
                api_key: Some(oauth_token),
                base_url,
                model,
            },
        );
    }
    let (cache_dir, home) = media_roots(profile_home);
    let mut tool_config =
        hermes_tools::ImageGenToolConfig::new(providers, transport, cache_dir, home);
    // Managed Nous (plan 08 F4): the explicit scoped gateway
    // token is the entitlement signal (same seam as the hosted
    // connector/web gateways). Gateway origins derive through
    // the C2 vendor builder (invalid explicit origins yield
    // `None` and the handler refuses by name rather than rerouting
    // auth traffic); the Portal runtime resolves to the canonical
    // Nous inference base so a configured relay can never receive
    // the Nous bearer. Direct provider keys stay registered for
    // their own selections only — explicit `nous` never uses them.
    if let Some(bearer) = secret_nonempty(secrets, "TOOL_GATEWAY_USER_TOKEN") {
        let domain = secret_nonempty(secrets, "TOOL_GATEWAY_DOMAIN");
        let scheme = secret_nonempty(secrets, "TOOL_GATEWAY_SCHEME");
        let fal_gateway_origin = hermes_media::web_search::providers::build_vendor_gateway_url(
            "fal",
            secret_nonempty(secrets, "FAL_GATEWAY_URL").as_deref(),
            domain.as_deref(),
            scheme.as_deref(),
        );
        let krea_gateway_origin = hermes_media::web_search::providers::build_vendor_gateway_url(
            "krea",
            secret_nonempty(secrets, "KREA_GATEWAY_URL").as_deref(),
            domain.as_deref(),
            scheme.as_deref(),
        );
        let portal_candidate = media_provider_base_url(config, "image_gen", "nous");
        let portal_base_url = hermes_llm::oauth_refresh::nous_inference_base(
            (!portal_candidate.is_empty()).then_some(portal_candidate.as_str()),
        )
        .to_owned();
        let portal_bearer = nous_oauth_token_at(profile_home);
        let model = secret_nonempty(secrets, "NOUS_IMAGE_MODEL")
            .or_else(|| media_provider_model(config, "image_gen", "nous"));
        tool_config = tool_config.with_nous_managed(
            bearer,
            fal_gateway_origin,
            krea_gateway_origin,
            portal_base_url,
            portal_bearer,
            model,
        );
    }
    // Legacy `image_gen.use_gateway`: managed-by-default installs
    // predate the provider selection; honor the flag only where
    // it historically applied (no selection, or the fal queue it
    // managed). An explicit non-fal provider always wins.
    let use_gateway = config
        .and_then(|c| c.get("image_gen"))
        .and_then(|section| section.get("use_gateway"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    tool_config.default_provider = match media_provider_selection(config, "image_gen") {
        Some(selection) if use_gateway && selection == "fal" => Some("nous".to_string()),
        selection => selection.or_else(|| use_gateway.then(|| "nous".to_string())),
    };
    // xAI public storage (F7b): opt-in only (`image_gen.xai.storage`),
    // privacy default off inside the resolver.
    tool_config.xai_storage = hermes_tools::read_xai_imagine_storage_config(config, "image_gen");
    tool_config
}

/// `video_generate` config: implemented providers are `fal`,
/// `deepinfra`, `openrouter` and `xai` (keyed from profile
/// secrets; the DeepInfra model pin comes from
/// `video_gen.deepinfra.model` or the shared `video_gen.model`,
/// else the handler fetches the first live catalogue
/// `video-gen` id; the OpenRouter pin comes from
/// `video_gen.openrouter.model` or the shared `video_gen.model`,
/// else the handler default `minimax/hailuo-3-max` clamped
/// against the live catalogue; `xai` shares the F2 image
/// credential resolution — profile `xai-oauth` pool first, else
/// `XAI_API_KEY`, base precedence `HERMES_XAI_BASE_URL` >
/// `XAI_BASE_URL` > `video_gen.xai.base_url` > provider default
/// pinned to the xAI inference origin, model pin from
/// `video_gen.xai.model` or the shared `video_gen.model`, else
/// the handler's modality defaults; `xai_storage` resolves
/// `video_gen.xai.storage` (opt-in public storage, default off)
/// for `video_generate` plus the dedicated `xai_video_edit` /
/// `xai_video_extend` tools); other
/// `video_gen.provider` selections (`nous`) reach the handler's
/// named `unsupported_provider` refusal.
fn video_gen_config(
    profile_home: &Path,
    config: Option<&serde_json::Value>,
    secrets: Option<&ProfileSecrets>,
    transport: Arc<dyn hermes_media::HttpTransport>,
) -> hermes_tools::VideoGenToolConfig {
    let mut providers = std::collections::HashMap::new();
    if let Some(endpoint) = media_endpoint(config, "video_gen", "fal", &["FAL_KEY"], secrets) {
        providers.insert("fal".to_owned(), endpoint);
    }
    if let Some(endpoint) = media_endpoint(
        config,
        "video_gen",
        "deepinfra",
        &["DEEPINFRA_API_KEY"],
        secrets,
    ) {
        providers.insert("deepinfra".to_owned(), endpoint);
    }
    if let Some(endpoint) = media_endpoint(
        config,
        "video_gen",
        "openrouter",
        &["OPENROUTER_API_KEY"],
        secrets,
    ) {
        providers.insert("openrouter".to_owned(), endpoint);
    }
    // xAI (F7a): the F2 image credential resolution shared with
    // xAI web search and images — profile `xai-oauth` pool
    // first, else `XAI_API_KEY`; base precedence mirrors
    // upstream (`HERMES_XAI_BASE_URL` > `XAI_BASE_URL` >
    // `video_gen.xai.base_url` > provider default), pinned to
    // the xAI inference origin so the bearer can never be sent
    // to another host; model pin from `video_gen.xai.model` or
    // the shared `video_gen.model`.
    if let (Some(credential), _is_oauth) =
        resolve_xai_search_credentials(Some(profile_home), secrets)
    {
        let candidate = secret_nonempty(secrets, "HERMES_XAI_BASE_URL")
            .or_else(|| secret_nonempty(secrets, "XAI_BASE_URL"))
            .or_else(|| {
                let configured = media_provider_base_url(config, "video_gen", "xai");
                (!configured.is_empty()).then_some(configured)
            });
        let base_url = match candidate {
            None => String::new(),
            Some(candidate) => xai_inference_base_or_default(&candidate),
        };
        let model = media_provider_model(config, "video_gen", "xai");
        providers.insert(
            "xai".to_owned(),
            hermes_tools::ProviderEndpoint {
                api_key: Some(credential),
                base_url,
                model,
            },
        );
    }
    let (cache_dir, home) = media_roots(profile_home);
    let mut tool_config =
        hermes_tools::VideoGenToolConfig::new(providers, transport, cache_dir, home);
    tool_config.default_provider = media_provider_selection(config, "video_gen");
    // xAI public storage (F7b): opt-in only (`video_gen.xai.storage`),
    // privacy default off inside the resolver.
    tool_config.xai_storage = hermes_tools::read_xai_imagine_storage_config(config, "video_gen");
    tool_config
}

/// `browser_exec`/`browser_cdp`/`browser_dialog` config from
/// profile config: `browser.cdp_url` (upstream persistent CDP
/// endpoint) wins, then the operator `BU_CDP_WS`/`BU_CDP_URL`
/// secret values. `allow_private_urls` reads
/// `browser.allow_private_urls`, else the legacy
/// `security.allow_private_urls`. `browser.dialog_policy`
/// (`must_respond` default) and `browser.dialog_timeout_s` (300
/// default) feed the shared dialog queue. No endpoint resolves to
/// `None` inside the config and the handlers answer the named
/// `no_cdp_endpoint` refusal at dispatch.
fn browser_exec_config(
    config: Option<&serde_json::Value>,
    secrets: Option<&ProfileSecrets>,
) -> hermes_tools::BrowserExecConfig {
    let cdp_ws_url = config_string_at(config, "browser", "cdp_url")
        .or_else(|| secret_nonempty(secrets, "BU_CDP_WS"))
        .or_else(|| secret_nonempty(secrets, "BU_CDP_URL"));
    let allow_private_urls = config
        .and_then(|c| c.get("browser"))
        .and_then(|b| b.get("allow_private_urls"))
        .and_then(serde_json::Value::as_bool)
        .or_else(|| {
            config
                .and_then(|c| c.get("security"))
                .and_then(|s| s.get("allow_private_urls"))
                .and_then(serde_json::Value::as_bool)
        })
        .unwrap_or(false);
    let dialog_policy = hermes_tools::DialogPolicy::parse(
        config_string_at(config, "browser", "dialog_policy")
            .as_deref()
            .unwrap_or("must_respond"),
    );
    let dialog_timeout = config
        .and_then(|c| c.get("browser"))
        .and_then(|b| b.get("dialog_timeout_s"))
        .and_then(|v| {
            v.as_u64()
                .filter(|secs| *secs > 0)
                .map(std::time::Duration::from_secs)
                .or_else(|| {
                    v.as_f64()
                        .filter(|secs| *secs > 0.0 && secs.is_finite())
                        .map(std::time::Duration::from_secs_f64)
                })
        })
        .unwrap_or_else(|| {
            std::time::Duration::from_secs(hermes_tools::DEFAULT_DIALOG_TIMEOUT_SECS)
        });
    hermes_tools::BrowserExecConfig::new(cdp_ws_url)
        .allow_private_urls(allow_private_urls)
        .dialog_policy(dialog_policy)
        .dialog_timeout(dialog_timeout)
}

/// `vault.key_storage` (`file` default, else `keychain`) for the
/// local credential vault (Plan 08 G2b/G2c). Read at registry
/// build; the vault itself opens lazily per vault call, and
/// keychain mode without an injected OS store refuses by name
/// at dispatch — never a plaintext fallback.
fn vault_key_storage_at(config: Option<&serde_json::Value>) -> String {
    config_string_at(config, "vault", "key_storage").unwrap_or_else(|| "file".to_owned())
}

/// Trimmed non-empty string at `vault.<backend>.<key>` (manager
/// vault settings under the profile config's `vault` section).
fn vault_manager_string_at(
    config: Option<&serde_json::Value>,
    backend: &str,
    key: &str,
) -> Option<String> {
    let value = config?
        .get("vault")?
        .get(backend)?
        .get(key)?
        .as_str()?
        .trim();
    (!value.is_empty()).then(|| value.to_owned())
}

/// `vault.<backend>.enabled` through the upstream bool-ish
/// coercion; absent reads as `None` (manager-side detection).
fn vault_manager_enabled_at(config: Option<&serde_json::Value>, backend: &str) -> Option<bool> {
    let node = config?.get("vault")?.get(backend)?.get("enabled")?;
    Some(mcp_config_boolish(Some(node), true))
}

/// Append the G2d password-manager vault backends after the local
/// vault (upstream `enabled_backends` order: local, onepassword,
/// bitwarden) on a config that already carries
/// [`hermes_tools::BrowserExecConfig::vault_profile`]. Each manager
/// binds only when its config is enabled and its CLI resolves
/// (`vault.onepassword.*` / `vault.bitwarden.*` stage-2 settings;
/// secret material pulled by name from the profile secrets inside
/// the adapters' `bind`). Construction is lazy: detection stats
/// the binary path only, so no manager CLI spawns at build time.
fn append_manager_vault_backends(
    config: hermes_tools::BrowserExecConfig,
    stage2: Option<&serde_json::Value>,
    secrets: Option<&ProfileSecrets>,
    profile_home: &Path,
) -> hermes_tools::BrowserExecConfig {
    let scope = profile_home.display().to_string();
    let mut config = config;
    if let Some(backend) = hermes_tools::OnePasswordVaultBackend::bind(
        vault_manager_enabled_at(stage2, "onepassword"),
        vault_manager_string_at(stage2, "onepassword", "binary_path").unwrap_or_default(),
        vault_manager_string_at(stage2, "onepassword", "account").unwrap_or_default(),
        vault_manager_string_at(stage2, "onepassword", "service_account_token_env")
            .unwrap_or_default(),
        scope.clone(),
        |name| secrets.and_then(|secs| secs.get(name)).map(str::to_owned),
    ) {
        config = config.vault_backend(Arc::new(backend));
    }
    if let Some(backend) = hermes_tools::BitwardenVaultBackend::bind(
        vault_manager_enabled_at(stage2, "bitwarden"),
        vault_manager_string_at(stage2, "bitwarden", "binary_path").unwrap_or_default(),
        scope,
        |name| secrets.and_then(|secs| secs.get(name)).map(str::to_owned),
    ) {
        config = config.vault_backend(Arc::new(backend));
    }
    config
}

/// Boolean-ish MCP config value (upstream `_parse_boolish`,
/// `tools/mcp/models.py`): bools pass through, numbers are true
/// when non-zero, and the words `true`/`1`/`yes`/`on` /
/// `false`/`0`/`no`/`off` (trimmed, case-insensitive) map to
/// their booleans; anything else reads as `default`.
fn mcp_config_boolish(value: Option<&serde_json::Value>, default: bool) -> bool {
    match value {
        Some(serde_json::Value::Bool(flag)) => *flag,
        Some(serde_json::Value::Number(number)) => number.as_f64().map_or(default, |n| n != 0.0),
        Some(serde_json::Value::String(text)) => {
            let word = text.trim().to_ascii_lowercase();
            if matches!(word.as_str(), "true" | "1" | "yes" | "on") {
                true
            } else if matches!(word.as_str(), "false" | "0" | "no" | "off") {
                false
            } else {
                default
            }
        }
        _ => default,
    }
}

/// Flatten config text echoed into a skip notice (server and
/// transport names): control characters become spaces,
/// whitespace collapses, capped at 80 characters, so a hostile
/// config value cannot forge or flood stderr log lines.
fn mcp_notice_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(80)
        .collect()
}

/// Whether a string still carries an unresolved `${...}`
/// reference. Profile-config expansion (through the
/// [`ProfileSecrets`] view) runs before this parser and leaves
/// unresolved references literal, so any remaining reference in
/// an HTTP `url` or header value is one the profile secret view
/// could not resolve: fail closed instead of sending the
/// literal placeholder (or another profile's value) remotely.
fn mcp_config_has_unresolved_ref(text: &str) -> bool {
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        let after = &rest[start + 2..];
        match after.find('}') {
            Some(close) if close > 0 => return true,
            Some(_) => rest = &after[1..],
            None => return false,
        }
    }
    false
}

/// Registration-shape check for an HTTP MCP endpoint (the full
/// URL parse belongs to the tools crate's HTTP stage): absolute
/// `http`/`https` URL, non-empty authority, no userinfo, no
/// fragment, no whitespace or controls.
fn mcp_config_http_url_is_valid(url: &str) -> bool {
    if url.bytes().any(|b| b <= b' ' || b == 0x7f) || url.contains('#') {
        return false;
    }
    let Some((scheme, authority)) = url.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let host = authority.split(['/', '?']).next().unwrap_or_default();
    !host.is_empty() && !host.contains('@')
}

/// Parse profile-config `mcp_servers` into
/// [`hermes_tools::McpServerConfig`]s (upstream
/// `cli-config.yaml.example` shape: stdio `command`/`args`/`env`,
/// or HTTP `url` with optional `transport`
/// (`http`/`sse`/`streamable-http`/`streamable_http`, default
/// HTTP), `headers`, `connect_timeout`, plus `timeout` and
/// `enabled`/`disabled`). A configured `url` selects HTTP even
/// when `command` is also set, exactly as upstream's
/// `"url" in config` predicate (`_is_http`). TLS verification
/// stays on: explicit `ssl_verify: false` and unsupported
/// custom certificate fields (`client_cert`/`client_key`, or a
/// path-valued `ssl_verify`) skip the server with a named
/// notice. The input config must already have its `${VAR}` /
/// `${env:VAR}` references resolved from the profile secret
/// view (see [`profile_config_values_with_secrets_at`]); an
/// entry whose `url`/`headers` (HTTP) or
/// `command`/`args`/`env` values (stdio) still carry an
/// unresolved reference is skipped, never sent remotely or
/// spawned with a literal placeholder. Entries naming
/// an unknown transport or carrying malformed
/// `args`/`env`/`headers`/`timeout`/`connect_timeout` likewise
/// skip with a stderr notice naming the server — never silent,
/// never passed to registration (whose own failure contract
/// would otherwise abort the healthy servers' notice path).
/// Disabled servers are skipped without a notice
/// (operator-turned-off is not a fault); an explicit `enabled`
/// wins over the legacy `disabled` flag.
fn mcp_server_configs(config: Option<&serde_json::Value>) -> Vec<hermes_tools::McpServerConfig> {
    let Some(servers) = config.and_then(|c| c.get("mcp_servers")) else {
        return Vec::new();
    };
    let Some(servers) = servers.as_object() else {
        eprintln!(
            "notice: mcp_servers in profile config is not a mapping; no MCP servers registered."
        );
        return Vec::new();
    };
    let mut names: Vec<&str> = servers.keys().map(String::as_str).collect();
    names.sort_unstable();
    let mut parsed = Vec::new();
    for name in names {
        let entry = &servers[name];
        let Some(entry) = entry.as_object() else {
            eprintln!(
                "notice: mcp server '{}' skipped: entry is not a mapping.",
                mcp_notice_text(name)
            );
            continue;
        };
        // Notices below echo the server name; flatten it once so
        // a hostile config name cannot forge log lines. The
        // registered identity uses the same flattened name.
        let name = mcp_notice_text(name);
        // Explicit `enabled` wins over legacy `disabled`.
        let enabled = match entry.get("enabled") {
            Some(value) if !value.is_null() => mcp_config_boolish(Some(value), true),
            _ => !mcp_config_boolish(entry.get("disabled"), false),
        };
        if !enabled {
            continue;
        }
        let url = entry
            .get("url")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(str::to_owned);
        let transport = entry
            .get("transport")
            .and_then(serde_json::Value::as_str)
            .map(|t| t.trim().to_ascii_lowercase())
            .filter(|t| !t.is_empty());
        let is_http_name = transport
            .as_deref()
            .is_some_and(|t| matches!(t, "http" | "sse" | "streamable-http" | "streamable_http"));
        if let Some(transport) = &transport
            && transport != "stdio"
            && !is_http_name
        {
            eprintln!(
                "notice: mcp server '{name}' skipped: unknown transport '{}' in profile config.",
                mcp_notice_text(transport)
            );
            continue;
        }
        // `url` selects HTTP even when `command` is also set,
        // exactly as upstream's `"url" in config` predicate.
        let selects_http = url.is_some() || is_http_name;
        if selects_http {
            if !matches!(
                entry.get("ssl_verify"),
                None | Some(serde_json::Value::Null)
            ) {
                let ssl_verify = entry.get("ssl_verify");
                let word = ssl_verify
                    .and_then(serde_json::Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase());
                let refused_false = matches!(ssl_verify, Some(serde_json::Value::Bool(false)))
                    || matches!(ssl_verify, Some(serde_json::Value::Number(number)) if number.as_f64().is_some_and(|n| n == 0.0))
                    || word
                        .as_deref()
                        .is_some_and(|w| matches!(w, "false" | "0" | "no" | "off"));
                if refused_false {
                    eprintln!(
                        "notice: mcp server '{name}' skipped: 'ssl_verify: false' is refused (TLS verification must stay on)."
                    );
                    continue;
                }
                let verified = matches!(ssl_verify, Some(serde_json::Value::Bool(true)))
                    || matches!(ssl_verify, Some(serde_json::Value::Number(number)) if number.as_f64().is_some_and(|n| n != 0.0))
                    || word
                        .as_deref()
                        .is_some_and(|w| matches!(w, "true" | "1" | "yes" | "on"));
                if !verified {
                    eprintln!(
                        "notice: mcp server '{name}' skipped: path-valued 'ssl_verify' (custom certificate) is not supported in this build."
                    );
                    continue;
                }
            }
            if !matches!(
                entry.get("client_cert"),
                None | Some(serde_json::Value::Null)
            ) {
                eprintln!(
                    "notice: mcp server '{name}' skipped: custom 'client_cert' certificates are not supported in this build."
                );
                continue;
            }
            if !matches!(
                entry.get("client_key"),
                None | Some(serde_json::Value::Null)
            ) {
                eprintln!(
                    "notice: mcp server '{name}' skipped: custom 'client_key' certificates are not supported in this build."
                );
                continue;
            }
            let Some(url) = url else {
                eprintln!(
                    "notice: mcp server '{name}' skipped: 'transport' selects HTTP but no 'url' in profile config."
                );
                continue;
            };
            if mcp_config_has_unresolved_ref(&url) {
                eprintln!(
                    "notice: mcp server '{name}' skipped: 'url' carries an environment reference the profile secret view did not resolve."
                );
                continue;
            }
            if !mcp_config_http_url_is_valid(&url) {
                eprintln!(
                    "notice: mcp server '{name}' skipped: 'url' must be an absolute http(s) URL without userinfo or fragment."
                );
                continue;
            }
            let mut headers = std::collections::BTreeMap::new();
            let mut headers_valid = true;
            match entry.get("headers") {
                None | Some(serde_json::Value::Null) => {}
                Some(serde_json::Value::Object(map)) => {
                    for (key, value) in map {
                        match value.as_str() {
                            Some(value) if !mcp_config_has_unresolved_ref(value) => {
                                headers.insert(key.clone(), value.to_owned());
                            }
                            _ => headers_valid = false,
                        }
                    }
                }
                Some(_) => headers_valid = false,
            }
            if !headers_valid {
                eprintln!(
                    "notice: mcp server '{name}' skipped: 'headers' must be a string map whose values the profile secret view resolved."
                );
                continue;
            }
            let command = entry
                .get("command")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .unwrap_or_default();
            let mut server = hermes_tools::McpServerConfig::new(name.clone(), command.to_owned());
            server.url = Some(url);
            server.transport = Some(
                transport
                    .clone()
                    .filter(|_| is_http_name)
                    .unwrap_or_else(|| "http".to_owned()),
            );
            server.headers = headers;
            server.strict_redirect_headers =
                mcp_config_boolish(entry.get("strict_redirect_headers"), false);
            if let Some(connect_timeout) = entry.get("connect_timeout") {
                match connect_timeout
                    .as_f64()
                    .filter(|t| *t > 0.0 && t.is_finite())
                    .and_then(|s| std::time::Duration::try_from_secs_f64(s).ok())
                {
                    Some(dur) => {
                        server.connect_timeout = dur;
                    }
                    None => {
                        eprintln!(
                            "notice: mcp server '{name}' skipped: 'connect_timeout' must be a positive number of seconds."
                        );
                        continue;
                    }
                }
            }
            if let Some(timeout) = entry.get("timeout") {
                match timeout
                    .as_f64()
                    .filter(|t| *t > 0.0 && t.is_finite())
                    .and_then(|s| std::time::Duration::try_from_secs_f64(s).ok())
                {
                    Some(dur) => server.timeout = dur,
                    None => {
                        eprintln!(
                            "notice: mcp server '{name}' skipped: 'timeout' must be a positive number of seconds."
                        );
                        continue;
                    }
                }
            }
            // Idle HTTP/SSE reads: the upstream 300s floor
            // raised to the tool timeout when larger
            // (`_resolve_http_read_timeout`).
            server.read_timeout = server.timeout.max(std::time::Duration::from_secs(300));
            parsed.push(server);
            continue;
        }
        let command = entry
            .get("command")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if command.is_empty() {
            eprintln!(
                "notice: mcp server '{name}' skipped: no 'command' (stdio) in profile config."
            );
            continue;
        }
        if mcp_config_has_unresolved_ref(command) {
            eprintln!(
                "notice: mcp server '{name}' skipped: 'command' carries an environment reference the profile secret view did not resolve."
            );
            continue;
        }
        let mut server = hermes_tools::McpServerConfig::new(name.clone(), command.to_owned());
        match entry.get("args") {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::Array(items)) => {
                let mut args = Vec::with_capacity(items.len());
                let mut valid = true;
                for item in items {
                    match item.as_str() {
                        Some(arg) => args.push(arg.to_owned()),
                        None => valid = false,
                    }
                }
                if !valid {
                    eprintln!(
                        "notice: mcp server '{name}' skipped: 'args' must be an array of strings."
                    );
                    continue;
                }
                if args.iter().any(|arg| mcp_config_has_unresolved_ref(arg)) {
                    eprintln!(
                        "notice: mcp server '{name}' skipped: 'args' carry an environment reference the profile secret view did not resolve."
                    );
                    continue;
                }
                server.args = args;
            }
            Some(_) => {
                eprintln!(
                    "notice: mcp server '{name}' skipped: 'args' must be an array of strings."
                );
                continue;
            }
        }
        match entry.get("env") {
            None | Some(serde_json::Value::Null) => {}
            Some(serde_json::Value::Object(env)) => {
                let mut valid = true;
                for (key, value) in env {
                    match value.as_str() {
                        Some(value) => {
                            server.env.insert(key.clone(), value.to_owned());
                        }
                        None => valid = false,
                    }
                }
                if !valid {
                    eprintln!("notice: mcp server '{name}' skipped: 'env' values must be strings.");
                    continue;
                }
                if server
                    .env
                    .values()
                    .any(|value| mcp_config_has_unresolved_ref(value))
                {
                    eprintln!(
                        "notice: mcp server '{name}' skipped: 'env' values carry an environment reference the profile secret view did not resolve."
                    );
                    continue;
                }
            }
            Some(_) => {
                eprintln!("notice: mcp server '{name}' skipped: 'env' must be a mapping.");
                continue;
            }
        }
        if let Some(timeout) = entry.get("timeout") {
            match timeout
                .as_f64()
                .filter(|t| *t > 0.0 && t.is_finite())
                .and_then(|s| std::time::Duration::try_from_secs_f64(s).ok())
            {
                Some(dur) => server.timeout = dur,
                None => {
                    eprintln!(
                        "notice: mcp server '{name}' skipped: 'timeout' must be a positive number of seconds."
                    );
                    continue;
                }
            }
        }
        server.read_timeout = server.timeout.max(std::time::Duration::from_secs(300));
        parsed.push(server);
    }
    parsed
}

/// The core turn registry shared by the CLI and the daemon cron
/// ticker: real file tools, search, and skill view, plus the
/// terminal tool when the profile backend allows it (local only;
/// `HERMES_NO_TERMINAL_TOOL=1` omits it, mirroring the CLI). The
/// disable flag resolves through `secrets` when given (see
/// [`terminal_disabled`]); snapshot values stay resolution-only
/// and never enter a subprocess environment. The CLI layers its
/// `memory` and `cronjob_manage` tools on top of this builder;
/// unattended cron turns deliberately do not get
/// `cronjob_manage` (a scheduled job must not silently schedule
/// more unattended work through the daemon gate). Stage-2 tools
/// (kanban, web_extract, image/video generation, browser, MCP,
/// persistent-kernel `execute_code`) register here so CLI and
/// unattended turns share one tool list; unattended gating for
/// the unsafe subset lives in [`DenyPromptRegistry`].
/// Dispatcher-grant resolver for kanban tools: the shape
/// `HermesToolRegistry::register_kanban_tools_with_identity`
/// consumes (`hermes_tools::WorkerIdentityResolver` is this same
/// `Arc` type, unnameable outside hermes-tools). Dispatcher-spawned
/// worker turns (the daemon kanban driver) supply the claimed
/// run's grant here so `kanban_*` tools scope/default to the
/// worker's own task; every other turn passes `None` and keeps
/// orchestrator semantics.
pub type KanbanWorkerIdentityResolver =
    Arc<dyn Fn() -> Option<hermes_kanban::KanbanWorkerIdentity> + Send + Sync>;

/// [`build_core_tool_registry_with_kanban_identity`] with no worker
/// grant (orchestrator/CLI/unattended-default semantics).
pub fn build_core_tool_registry(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
) -> Result<Arc<HermesToolRegistry>, String> {
    build_core_tool_registry_with_kanban_identity(skills_roots, profile_home, secrets, None)
}

/// [`build_core_tool_registry`] plus the registry's D7c MCP
/// server-request host (`Some` exactly when the profile
/// configures at least one MCP server): a turn runner that owns
/// prompt surfaces binds it with
/// [`DenyPromptRegistry::with_mcp_host`] (or the CLI approval
/// gate's equivalent) around each `mcp__*` dispatch. Callers
/// with no prompt surface keep [`build_core_tool_registry`],
/// whose host stays unbound and declines fail-closed.
pub fn build_core_tool_registry_with_host(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
) -> Result<
    (
        Arc<HermesToolRegistry>,
        Option<Arc<mcp_requests::TurnMcpHost>>,
    ),
    String,
> {
    build_core_tool_registry_with_kanban_identity_and_model_and_base_dir_with_host(
        skills_roots,
        profile_home,
        secrets,
        None,
        None,
        None,
    )
}

/// [`build_core_tool_registry`] plus an optional dispatcher worker
/// grant for the kanban tools (`Some` only on driver-spawned
/// worker turns; see [`KanbanWorkerIdentityResolver`]).
pub fn build_core_tool_registry_with_kanban_identity(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
) -> Result<Arc<HermesToolRegistry>, String> {
    build_core_tool_registry_with_kanban_identity_and_model(
        skills_roots,
        profile_home,
        secrets,
        kanban_identity,
        None,
    )
}

/// [`build_core_tool_registry_with_kanban_identity`] plus the
/// turn's resolved main model (`Some` on turns that resolved one
/// before building the registry): the vision tool's main-model
/// fallback then uses that exact model — the one the turn's
/// transport was built with — instead of re-resolving
/// independently (see [`vision_config_at_with_fallback_model`]).
/// `None` keeps the historical independent resolution.
pub fn build_core_tool_registry_with_kanban_identity_and_model(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
    turn_model: Option<&str>,
) -> Result<Arc<HermesToolRegistry>, String> {
    build_core_tool_registry_with_kanban_identity_and_model_and_base_dir(
        skills_roots,
        profile_home,
        secrets,
        kanban_identity,
        turn_model,
        None,
    )
}

/// [`build_core_tool_registry_with_kanban_identity_and_model`]
/// plus the registry base directory (phase-2 cwd channel): when
/// `base_dir` names an existing directory, the registry — and
/// with it the terminal tool, file tools, and `execute_code` —
/// resolves relative paths and runs commands under it instead of
/// the process cwd. The delegate `continue` path passes the
/// stamped spawn cwd here (via the chat context's gate
/// workspace) so a continued child runs in the directory its
/// earlier generations stopped in (upstream
/// `continuation.py` workspace restore). `None` (every legacy
/// caller) keeps the process-cwd registry exactly as before.
pub fn build_core_tool_registry_with_kanban_identity_and_model_and_base_dir(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
    turn_model: Option<&str>,
    base_dir: Option<&Path>,
) -> Result<Arc<HermesToolRegistry>, String> {
    // The D7c MCP host handle is dropped on this public path:
    // the registered delegator starts unbound and declines
    // fail-closed. Turn runners that own prompt surfaces use
    // the with-host variants instead
    // ([`build_core_tool_registry_with_host`] and
    // [`build_core_tool_registry_with_kanban_identity_and_model_and_base_dir_with_host`]);
    // the shared turn runner binds internally (see
    // `run_common_turn`).
    let (registry, _mcp_host) =
        build_core_tool_registry_with_kanban_identity_and_model_and_base_dir_with_host(
            skills_roots,
            profile_home,
            secrets,
            kanban_identity,
            turn_model,
            base_dir,
        )?;
    Ok(registry)
}

/// [`build_core_tool_registry_with_kanban_identity_and_model_and_base_dir`]
/// plus the registry's D7c MCP server-request host (`Some`
/// exactly when the profile configures at least one MCP
/// server), for turn runners that own prompt surfaces: bind it
/// with [`DenyPromptRegistry::with_mcp_host`] and a
/// [`turn_mcp_binding`] around each `mcp__*` dispatch.
pub fn build_core_tool_registry_with_kanban_identity_and_model_and_base_dir_with_host(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
    turn_model: Option<&str>,
    base_dir: Option<&Path>,
) -> Result<
    (
        Arc<HermesToolRegistry>,
        Option<Arc<mcp_requests::TurnMcpHost>>,
    ),
    String,
> {
    let grant = match kanban_identity {
        Some(identity) => KanbanToolGrant::Worker(identity),
        None => KanbanToolGrant::Orchestrator,
    };
    build_core_tool_registry_with_grant(
        skills_roots,
        profile_home,
        secrets,
        grant,
        turn_model,
        base_dir,
    )
}

/// How a turn's `kanban_*` tools are registered.
#[derive(Clone)]
enum KanbanToolGrant<'a> {
    /// No dispatcher grant: the profile's own board, orchestrator
    /// semantics (every non-worker turn).
    Orchestrator,
    /// A dispatcher identity over the profile's own board (the
    /// historical worker wiring).
    Worker(KanbanWorkerIdentityResolver),
    /// A dispatcher identity bound to a trusted board grant the
    /// daemon checked: every kanban tool targets the grant's
    /// database and attachment root, never the profile's board.
    BoundWorker {
        board: &'a hermes_tools::KanbanWorkerBoard,
        identity: KanbanWorkerIdentityResolver,
    },
}

/// The core registry builder every public variant and the shared
/// turn runner use, with the turn's kanban tool grant and no chat
/// speech destination.
fn build_core_tool_registry_with_grant(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_grant: KanbanToolGrant<'_>,
    turn_model: Option<&str>,
    base_dir: Option<&Path>,
) -> Result<
    (
        Arc<HermesToolRegistry>,
        Option<Arc<mcp_requests::TurnMcpHost>>,
    ),
    String,
> {
    build_core_tool_registry_with_grant_and_speech(
        skills_roots,
        profile_home,
        secrets,
        kanban_grant,
        turn_model,
        base_dir,
        None,
        None,
    )
}

/// [`build_core_tool_registry_with_kanban_identity_and_model_and_base_dir_with_host`]
/// plus an optional masked [`hermes_tools::VaultPrompt`] surface for
/// interactive turns (Plan 08 G2g). Passing `None` keeps
/// [`hermes_tools::NoVaultPrompt`] (headless/unattended).
pub fn build_core_tool_registry_with_host_and_vault_prompt(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
    turn_model: Option<&str>,
    base_dir: Option<&Path>,
    vault_prompt: Option<Arc<dyn hermes_tools::VaultPrompt>>,
) -> Result<
    (
        Arc<HermesToolRegistry>,
        Option<Arc<mcp_requests::TurnMcpHost>>,
    ),
    String,
> {
    let grant = match kanban_identity {
        Some(identity) => KanbanToolGrant::Worker(identity),
        None => KanbanToolGrant::Orchestrator,
    };
    build_core_tool_registry_with_grant_and_surfaces(
        skills_roots,
        profile_home,
        secrets,
        grant,
        turn_model,
        base_dir,
        None,
        None,
        vault_prompt,
    )
}

/// [`build_core_tool_registry_with_grant`] plus the turn's trusted
/// chat speech destination (plan 07 S14a): `Some` only from
/// `run_chat_turn` carrying a worker-built [`speech::ChatSpeech`],
/// whose platform and bounded sink bind this turn's
/// `text_to_speech`. Every other entry point passes `None` and
/// keeps the `default` platform with no destination.
/// `process_registry` is `Some` only on desktop turns carrying a
/// session-owned [`hermes_tools::ProcessRegistry`].
#[allow(clippy::too_many_arguments)]
fn build_core_tool_registry_with_grant_and_speech(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_grant: KanbanToolGrant<'_>,
    turn_model: Option<&str>,
    base_dir: Option<&Path>,
    speech: Option<&speech::ChatSpeech>,
    process_registry: Option<Arc<hermes_tools::ProcessRegistry>>,
) -> Result<
    (
        Arc<HermesToolRegistry>,
        Option<Arc<mcp_requests::TurnMcpHost>>,
    ),
    String,
> {
    build_core_tool_registry_with_grant_and_surfaces(
        skills_roots,
        profile_home,
        secrets,
        kanban_grant,
        turn_model,
        base_dir,
        speech,
        process_registry,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_core_tool_registry_with_grant_and_surfaces(
    skills_roots: &[PathBuf],
    profile_home: &Path,
    secrets: Option<&ProfileSecrets>,
    kanban_grant: KanbanToolGrant<'_>,
    turn_model: Option<&str>,
    base_dir: Option<&Path>,
    speech: Option<&speech::ChatSpeech>,
    process_registry: Option<Arc<hermes_tools::ProcessRegistry>>,
    vault_prompt: Option<Arc<dyn hermes_tools::VaultPrompt>>,
) -> Result<
    (
        Arc<HermesToolRegistry>,
        Option<Arc<mcp_requests::TurnMcpHost>>,
    ),
    String,
> {
    let registry = Arc::new(match base_dir {
        Some(dir) if dir.is_dir() => HermesToolRegistry::with_base_dir(dir),
        _ => HermesToolRegistry::new(),
    });
    registry.register_file_read().map_err(|e| e.to_string())?;
    // `register_file_tools` registers the whole family including
    // `search_files`; a separate `register_search_files` call
    // here double-registered it (now refused by the registry's
    // duplicate-registration guard).
    registry.register_file_tools().map_err(|e| e.to_string())?;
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
    if !terminal_disabled(secrets) {
        if terminal_tool_allowed(&backend) {
            match process_registry {
                Some(processes) => registry
                    .register_terminal_with_processes(processes)
                    .map_err(|e| e.to_string())?,
                None => registry.register_terminal().map_err(|e| e.to_string())?,
            }
        } else {
            TERMINAL_BACKEND_NOTICE.call_once(|| {
                eprintln!(
                    "notice: terminal.backend is '{backend}', not 'local'; the terminal tool is not registered in this build (fail closed)."
                );
            });
        }
    }
    // Web search + vision (handlers in hermes-tools; this builder
    // owns profile config/secrets, so it constructs the clients).
    // Web search always registers: the keyless DuckDuckGo rung
    // needs no key, and Brave/Tavily/Exa enable from this profile's
    // secrets (see `core_web_search_client`). Vision registers when
    // a transport resolves (aux vision model or main model);
    // without secrets or with a missing key it is omitted with a
    // notice, mirroring the terminal-backend omission above.
    let http_transport: Arc<dyn hermes_media::HttpTransport> =
        Arc::new(hermes_media::ReqwestTransport::new());
    let web_client =
        core_web_search_client_at(http_transport.clone(), secrets, Some(profile_home))?;
    registry
        .register_web_search(
            Arc::new(web_client),
            config_web_search_backend_at(profile_home),
        )
        .map_err(|e| e.to_string())?;
    match secrets {
        Some(secs) => {
            let roots: Vec<PathBuf> = [
                registry.base_dir().to_path_buf(),
                profile_home.to_path_buf(),
            ]
            .into_iter()
            .map(|p| std::fs::canonicalize(&p).unwrap_or(p))
            .collect();
            match vision_config_at_with_fallback_model(
                profile_home,
                secs,
                roots,
                http_transport.clone(),
                turn_model,
            ) {
                Ok(config) => {
                    registry
                        .register_vision_analyze(config.clone())
                        .map_err(|e| e.to_string())?;
                    // `video_analyze` shares the vision transport
                    // resolution (upstream's aux gate is the same
                    // client probe; its handler falls back to the
                    // vision/main model), so it registers exactly
                    // when `vision_analyze` does.
                    registry
                        .register_video_analyze(hermes_tools::VideoToolConfig::from_vision_config(
                            &config,
                        ))
                        .map_err(|e| e.to_string())?;
                }
                Err(reason) => notice_vision_omitted(profile_home, &reason),
            }
        }
        None => notice_vision_omitted(profile_home, "no profile secrets supplied"),
    }
    // Stage-2 wave (audit B6-3/B6-4): kanban, web_extract, media
    // generation, browser, MCP, and the persistent-kernel
    // `execute_code`. Every handler registers unconditionally and
    // answers a named error payload at dispatch when its backend
    // is unconfigured (no CDP endpoint, no provider key, unknown
    // provider) — registration itself never fails for missing
    // config, so CLI and unattended turns offer the same tool
    // list. Unattended safety lives in `DenyPromptRegistry`
    // (execute_code/browser/MCP gated there); media generation
    // egress happens only with a configured provider key, which
    // the handlers enforce before any network call.
    let stage2_config = match secrets {
        Some(secs) => profile_config_value_with_secrets_at(profile_home, secs),
        None => profile_config_value_at(profile_home),
    };
    match kanban_grant {
        KanbanToolGrant::BoundWorker { board, identity } => registry
            .register_kanban_tools_for_worker_board(profile_home, board, identity)
            .map_err(|e| e.to_string())?,
        KanbanToolGrant::Worker(resolver) => registry
            .register_kanban_tools_with_identity(profile_home, resolver)
            .map_err(|e| e.to_string())?,
        KanbanToolGrant::Orchestrator => registry
            .register_kanban_tools(profile_home)
            .map_err(|e| e.to_string())?,
    }
    registry
        .register_web_extract_with_config(web_extract_config_at(
            profile_home,
            secrets,
            stage2_config.as_ref(),
            http_transport.clone(),
        )?)
        .map_err(|e| e.to_string())?;
    // `manage_connections` (plan 08 C3 hosted + C5 local MCP)
    // registers when connectors are enabled in profile config.
    // Hosted actions additionally need a valid profile gateway
    // grant (the secret view's token and origins, see
    // `connector_gateway_grant`); the local MCP backend
    // (`mcp_connections::ProfileMcpBackend`, holding this
    // registry weakly so the handler cannot retain it) is
    // allowed independently of that grant. The handler rechecks
    // the hosted scope per call: config is re-read from the
    // profile home and the token re-read from the captured
    // secret view, so either flipping off mid-session refuses
    // the next hosted call. No guest identity is minted here.
    if connectors_enabled_at(profile_home) {
        let gateway =
            secrets.and_then(|secs| connector_gateway_grant(secs, http_transport.clone()));
        if let Some(gateway) = &gateway {
            // C4b staging activates in production: file inputs
            // resolve confined under the turn workspace (the
            // registry base dir) and returned files download
            // into the profile's connector downloads folder
            // (upstream `CONNECTOR_DOWNLOADS_SUBDIR`). No
            // custom resolver exists at this site: `None`
            // keeps the outbound guard's system resolution,
            // the same default every other builder config uses.
            gateway.set_file_staging(
                registry.base_dir().to_path_buf(),
                profile_home.join("downloads").join("connectors"),
                None,
            );
        }
        let backend = Arc::new(mcp_connections::ProfileMcpBackend::new(
            profile_home.to_path_buf(),
            secrets.cloned(),
            Arc::downgrade(&registry),
            None,
        ));
        registry
            .register_manage_connections_with_mcp(
                gateway,
                connector_scope_at(profile_home, secrets),
                backend,
            )
            .map_err(|e| e.to_string())?;
    }
    registry
        .register_image_generate(image_gen_config(
            profile_home,
            stage2_config.as_ref(),
            secrets,
            http_transport.clone(),
        ))
        .map_err(|e| e.to_string())?;
    let video_config = video_gen_config(
        profile_home,
        stage2_config.as_ref(),
        secrets,
        http_transport.clone(),
    );
    registry
        .register_video_generate(video_config.clone())
        .map_err(|e| e.to_string())?;
    registry
        .register_xai_video_edit(video_config.clone())
        .map_err(|e| e.to_string())?;
    registry
        .register_xai_video_extend(video_config)
        .map_err(|e| e.to_string())?;
    // `text_to_speech` (plan 07 S13) registers unconditionally like
    // image/video: the schema follows the configured provider
    // (ElevenLabs advertises `find_voices`), and a missing provider
    // config or key yields a typed error on invocation from the
    // lazy resolver, never at registration. Without a chat speech
    // destination the delivery platform is `default` and no sink
    // is bound; a chat turn's trusted destination (plan 07 S14a)
    // supplies its arrival platform and per-turn sink instead.
    let stage2_fallback = serde_json::Value::Null;
    let stage2_ref = stage2_config.as_ref().unwrap_or(&stage2_fallback);
    registry
        .register_text_to_speech(speech::tts_tool_config_with_chat_speech(
            profile_home,
            stage2_ref,
            secrets,
            http_transport.clone(),
            "default",
            speech,
        ))
        .map_err(|e| e.to_string())?;
    let browser_config = browser_exec_config(stage2_config.as_ref(), secrets);
    registry
        .register_browser_exec(browser_config.clone())
        .map_err(|e| e.to_string())?;
    registry
        .register_browser_cdp(browser_config.clone())
        .map_err(|e| e.to_string())?;
    registry
        .register_browser_dialog(browser_config.clone())
        .map_err(|e| e.to_string())?;
    // Interactive turns inject a masked `VaultPrompt` here (Plan 08
    // G2g); unattended/default callers keep `NoVaultPrompt`. Fill and
    // desktop preview callbacks remain unbound unless explicitly set.
    let mut vault_browser_config = append_manager_vault_backends(
        browser_config.vault_profile(
            profile_home.to_path_buf(),
            vault_key_storage_at(stage2_config.as_ref()),
        ),
        stage2_config.as_ref(),
        secrets,
        profile_home,
    );
    if let Some(prompt) = vault_prompt {
        vault_browser_config = vault_browser_config.vault_prompt(prompt);
    }
    registry
        .register_browser_vault(vault_browser_config)
        .map_err(|e| e.to_string())?;
    let mcp_servers = mcp_server_configs(stage2_config.as_ref());
    // D7c: one delegating request host for every registered
    // server, bound per turn by the turn runner before RPC
    // dispatch (see `mcp_requests`). Per-server elicitation
    // and sampling settings ride the injection from profile
    // config; servers without entries keep both off.
    let mut mcp_host: Option<Arc<mcp_requests::TurnMcpHost>> = None;
    if !mcp_servers.is_empty() {
        let host = Arc::new(mcp_requests::TurnMcpHost::new());
        let injection = hermes_tools::McpServerRequestInjection {
            host: Some(host.clone() as Arc<dyn hermes_tools::McpServerRequests>),
            elicitation: mcp_requests::elicitation_settings(stage2_config.as_ref()),
            sampling: mcp_requests::sampling_settings(stage2_config.as_ref()),
        };
        mcp_host = Some(host);
        // Registration connects eagerly per server: healthy
        // servers register even when another fails, and the
        // returned error names every failed server. Surface it
        // as a notice (per-server names in the message) instead
        // of failing the whole registry build.
        if let Err(error) = registry.register_mcp_tools_with_requests(mcp_servers, injection) {
            eprintln!(
                "notice: some MCP servers failed to start for {}: {error}; tools from healthy servers are registered.",
                profile_home.display()
            );
        }
    }
    let mut execute_code_config =
        hermes_tools::ExecuteCodeConfig::new(registry.base_dir().to_path_buf());
    if let Some(timeout_secs) = stage2_config
        .as_ref()
        .and_then(|c| c.get("code_execution"))
        .and_then(|s| s.get("timeout"))
        .and_then(serde_json::Value::as_u64)
        .filter(|secs| *secs > 0)
    {
        execute_code_config.timeout = std::time::Duration::from_secs(timeout_secs);
    }
    registry
        .register_execute_code(execute_code_config)
        .map_err(|e| e.to_string())?;
    Ok((registry, mcp_host))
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

/// Refusal for a call reached after the turn was cancelled (the
/// interrupted outcome; never counted as a policy block).
const CANCELLED_BEFORE_DISPATCH: &str =
    "turn cancelled before tool dispatch; the tool call was not run";

/// One gate's verdict for a terminal, stdin, or Python call.
/// Unattended gates only ever answer `Pass` or `Blocked`; `Ask`
/// comes only from the chat policy, and only it can wait.
enum GateVerdict {
    /// Delegate to the inner registry.
    Pass,
    /// Refuse with this envelope; the call never runs.
    Blocked(serde_json::Value),
    /// Ask the chat gate (fixed `reason` label) for at most
    /// `timeout`; `tail` closes any refusal message.
    Ask {
        reason: &'static str,
        timeout: std::time::Duration,
        tail: &'static str,
    },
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
/// auto-allow is stripped for unattended turns, and the shared
/// decision denies Dangerous commands unattended before the
/// operator allowlist is consulted, so no allowlist glob
/// authorizes them. `execute_code` Python is classified as
/// Python (never shell) and always denied unattended.
/// `browser_exec`/`browser_cdp`/`browser_dialog`/`browser_vault`
/// and every `mcp__*` tool are likewise denied by default (they
/// drive a live browser or operator-configured external servers
/// with no human to approve the target); media generation is
/// not gated here because its handlers refuse before any egress
/// when no provider key is configured. Every other tool
/// delegates untouched. Terminal relative paths
/// judge from the call's effective cwd (its `workdir` argument
/// resolved against the base dir), where the executor runs.
/// This gate adds no tools: the core registry carries neither
/// `delegate_task` nor `cronjob_manage`, and callers that layer
/// those tools under this gate must carry the same gate into
/// their child turns (the CLI does; see its turn runners).
///
/// Chat turns install a [`ChatGate`] (see
/// [`Self::with_chat_gate`]); everything above describes the
/// unattended branch, which a registry without one keeps
/// unchanged. With a chat gate, terminal, stdin, and Python calls
/// are judged against a fresh interactive snapshot (no yolo
/// override, not forced unattended, the profile's sudo flag) by
/// the same classifiers and lock guards; only an `Ask` decision
/// prompts (or, where [`ChatGate::bypass_ask`] says so, is judged
/// again with the policy's own bypass, which opens no refusal),
/// bounded by `approvals.timeout` and raced with
/// cancellation, and a granted call is rechecked (cancellation,
/// estop, hard refusals) before the inner registry runs it exactly
/// once. Every chat call refuses while the emergency stop is
/// engaged, malformed policy never prompts, and browser and MCP
/// tools stay denied. See `turn_factory::chat_policy`.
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
    /// `SUDO_PASSWORD` presence resolved at construction:
    /// `Some(bool)` from a [`ProfileSecrets`] snapshot (see
    /// [`Self::new_with_secrets`]), `None` to read the live
    /// process env per snapshot (the pre-snapshot behavior for
    /// callers holding no snapshot). Only presence/emptiness is
    /// kept, never the value.
    sudo_password_configured: Option<bool>,
    /// Cooperative cancellation: once the token is cancelled,
    /// dispatch refuses every further call before the inner
    /// registry runs (recorded as failed evidence) so a worker
    /// whose lease was lost or whose driver is shutting down
    /// stops promptly instead of executing tools nobody owns.
    cancel: Option<crate::CancellationToken>,
    /// Interactive chat approval gate, installed only for chat
    /// turns (see [`DenyPromptRegistry::with_chat_gate`]).
    /// Unattended turns never carry one, so their Ask-class policy
    /// decisions deny with no human to ask; chat turns consult it
    /// for Ask-class terminal, stdin, and Python calls only.
    chat_gate: Option<Arc<dyn ChatGate>>,
    /// Admitted Discord origin scope for one chat turn (T3): set
    /// only when Discord chat tools registered for this turn. The
    /// dispatch gate denies both Discord tool names without one —
    /// including unattended turns, which never set it.
    discord: Option<DiscordGateContext>,
    /// Per-call evidence in dispatch order: every call that
    /// reached this gate, with `success` true only when the
    /// inner registry returned a non-error result. Gate-blocked
    /// calls, unknown-tool/argument-error envelopes, dispatch
    /// errors, and cancelled calls all record `success: false`.
    evidence: std::sync::Mutex<Vec<ToolEvidence>>,
    /// D7c MCP request host plus this turn's captured binding
    /// (see [`Self::with_mcp_host`]): bound around every
    /// `mcp__*` dispatch and cleared when it returns, so a
    /// server callback during the call answers through this
    /// turn's surfaces only.
    mcp_host: Option<Arc<mcp_requests::TurnMcpHost>>,
    mcp_binding: Option<mcp_requests::TurnMcpBinding>,
}

impl DenyPromptRegistry {
    pub fn new(inner: Arc<dyn ToolRegistry>, profile_home: PathBuf, base_dir: PathBuf) -> Self {
        Self {
            inner,
            profile_home,
            base_dir,
            attempted: std::sync::atomic::AtomicUsize::new(0),
            blocked: std::sync::atomic::AtomicUsize::new(0),
            sudo_password_configured: None,
            cancel: None,
            chat_gate: None,
            discord: None,
            evidence: std::sync::Mutex::new(Vec::new()),
            mcp_host: None,
            mcp_binding: None,
        }
    }

    /// Gate whose sudo-password presence resolves through the
    /// caller's [`ProfileSecrets`] snapshot (captured process env
    /// over the profile `.env` layering) instead of live process
    /// env — the daemon shape, where one process serves many
    /// profiles and a profile `.env` `SUDO_PASSWORD` must count
    /// for that profile only. Absence in the snapshot is
    /// authoritative (`Some(false)`): the snapshot already folds
    /// in the captured process env.
    pub fn new_with_secrets(
        inner: Arc<dyn ToolRegistry>,
        profile_home: PathBuf,
        base_dir: PathBuf,
        secrets: &ProfileSecrets,
    ) -> Self {
        Self {
            inner,
            profile_home,
            base_dir,
            attempted: std::sync::atomic::AtomicUsize::new(0),
            blocked: std::sync::atomic::AtomicUsize::new(0),
            sudo_password_configured: Some(
                secrets
                    .get("SUDO_PASSWORD")
                    .map(|value| !value.trim().is_empty())
                    .unwrap_or(false),
            ),
            cancel: None,
            chat_gate: None,
            discord: None,
            evidence: std::sync::Mutex::new(Vec::new()),
            mcp_host: None,
            mcp_binding: None,
        }
    }

    /// Attach the cooperative cancellation token checked at
    /// every dispatch (builder, before the gate is shared).
    pub fn with_cancel_token(mut self, token: crate::CancellationToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Install the interactive chat approval gate (builder,
    /// before the gate is shared). Chat turns only: unattended
    /// wrappers never call this, so cron and worker turns keep
    /// the deny-by-default posture with no human to ask.
    pub fn with_chat_gate(mut self, gate: Arc<dyn ChatGate>) -> Self {
        self.chat_gate = Some(gate);
        self
    }

    /// Install this turn's D7c MCP request host and captured
    /// binding (D7c builder, before the gate is shared): the
    /// binding is captured before each `mcp__*` RPC dispatch
    /// and cleared when it returns, so server callbacks only
    /// ever reach this turn's prompt surfaces, cancellation,
    /// and auxiliary model route.
    pub fn with_mcp_host(
        mut self,
        host: Arc<mcp_requests::TurnMcpHost>,
        binding: mcp_requests::TurnMcpBinding,
    ) -> Self {
        self.mcp_host = Some(host);
        self.mcp_binding = Some(binding);
        self
    }

    /// Install the admitted Discord origin scope for a chat turn
    /// whose registry carries Discord tools (T3 builder, before
    /// the gate is shared). With no context the dispatch gate
    /// denies both Discord tool names, so an unattended or
    /// unadmitted turn can never reach them through this registry.
    pub fn with_discord_context(mut self, context: DiscordGateContext) -> Self {
        self.discord = Some(context);
        self
    }

    /// The installed chat gate, if this registry wraps a chat turn.
    pub fn chat_gate(&self) -> Option<&Arc<dyn ChatGate>> {
        self.chat_gate.as_ref()
    }

    /// Record one dispatch's evidence (see the `evidence` field).
    fn record_evidence(&self, name: &str, success: bool) {
        self.evidence
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .push(ToolEvidence {
                name: name.to_owned(),
                success,
            });
    }

    /// Per-call tool evidence recorded this run, in dispatch
    /// order. Callers gate terminal booking on this (see
    /// [`UnattendedTurnOutcome::satisfies_completion`]), never
    /// on attempt counts alone.
    pub fn evidence(&self) -> Vec<ToolEvidence> {
        self.evidence
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }

    /// Fresh unattended snapshot for one dispatch.
    fn snapshot(&self) -> crate::policy::PolicySnapshot {
        crate::policy::build_policy_snapshot_with_sudo(
            &self.profile_home,
            false,
            true,
            self.sudo_password_configured,
        )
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

    /// Chat-turn verdict for one gated source: a fresh
    /// interactive snapshot judged by [`chat_policy::chat_decision`].
    /// `bypass` switches the policy's yolo flag on, which turns an
    /// `Ask` into an allow where the policy permits it; locks, deny
    /// globs and the hard floors are judged before it either way,
    /// and an unreadable policy counts as unattended, which denies.
    fn chat_verdict(&self, source: &chat_policy::ChatSource<'_>, bypass: bool) -> GateVerdict {
        let snapshot = if bypass {
            crate::policy::build_policy_snapshot_with_sudo(
                &self.profile_home,
                true,
                false,
                self.sudo_password_configured,
            )
        } else {
            chat_policy::chat_snapshot(&self.profile_home, self.sudo_password_configured)
        };
        match chat_policy::chat_decision(source, &snapshot) {
            chat_policy::ChatDecision::Allow => GateVerdict::Pass,
            chat_policy::ChatDecision::Refuse(message) => {
                GateVerdict::Blocked(blocked_envelope(message))
            }
            chat_policy::ChatDecision::Ask(reason) => GateVerdict::Ask {
                reason,
                timeout: snapshot.timeout,
                tail: source.tail(),
            },
        }
    }

    fn gate_terminal(&self, command: &str, workdir: Option<&str>, bypass: bool) -> GateVerdict {
        if self.chat_gate.is_some() {
            let source = chat_policy::ChatSource::Terminal {
                command,
                cwd: crate::policy::effective_terminal_cwd(&self.base_dir, workdir),
            };
            return self.chat_verdict(&source, bypass);
        }
        let snapshot = self.snapshot();
        // Skill-lock hard-deny before classification (same guard
        // order as the CLI gate): no allowlist entry bypasses it.
        // Relative paths judge from the call's effective cwd
        // (`workdir` resolved against the base), where the
        // executor will run — never the base alone.
        let cwd = crate::policy::effective_terminal_cwd(&self.base_dir, workdir);
        if let Some(text) = crate::policy::locked_terminal_refusal_at(command, &cwd, &snapshot) {
            return GateVerdict::Blocked(blocked_envelope(format!("BLOCKED: {text}")));
        }
        let policy = Self::unattended_policy(&snapshot);
        let assessment = hermes_security::classify_command(command);
        match hermes_security::decide(command, &assessment, &policy) {
            hermes_security::ApprovalDecision::Allow => GateVerdict::Pass,
            hermes_security::ApprovalDecision::Deny => {
                let reasons = assessment.reasons.join("; ");
                if reasons.is_empty() {
                    GateVerdict::Blocked(blocked_envelope(
                        "BLOCKED: command denied by approval policy. The command was not run."
                            .to_owned(),
                    ))
                } else {
                    GateVerdict::Blocked(blocked_envelope(format!(
                        "BLOCKED: command denied by approval policy ({reasons}). The command was not run."
                    )))
                }
            }
            hermes_security::ApprovalDecision::Ask => GateVerdict::Blocked(blocked_envelope(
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

    /// Gate one `execute_code` Python source. Unattended: lock
    /// refusal first, then Python classification — every tier
    /// (Dangerous, clean Ask-tier, ScanIncomplete) denies
    /// unattended, so the unattended branch always refuses. Chat:
    /// the same guard and classifier through the chat policy,
    /// where an Ask-tier source may be granted by the chat gate.
    fn gate_python(&self, code: &str, bypass: bool) -> GateVerdict {
        if self.chat_gate.is_some() {
            let source = chat_policy::ChatSource::Python {
                code,
                base_dir: &self.base_dir,
            };
            return self.chat_verdict(&source, bypass);
        }
        let snapshot = self.snapshot();
        if let Some(text) = crate::policy::locked_python_refusal(code, &self.base_dir, &snapshot) {
            return GateVerdict::Blocked(blocked_envelope(format!("BLOCKED: {text}")));
        }
        let policy = Self::unattended_policy(&snapshot);
        let assessment = hermes_security::classify_python_source(code);
        let reasons = assessment.reasons.join("; ");
        GateVerdict::Blocked(match hermes_security::decide_python_source(code, &assessment, &policy) {
            hermes_security::ApprovalDecision::Deny => blocked_envelope(format!(
                "BLOCKED: execute_code denied by approval policy ({reasons}). The code was not run."
            )),
            _ => blocked_envelope(
                "BLOCKED: unattended turns cannot prompt for approval; execute_code denied by default. \
                 The code was not run."
                    .to_owned(),
            ),
        })
    }

    /// Gate one `process_manage` stdin write unattended (H3):
    /// the bytes are instructions to an already-running
    /// interpreter/shell that never received launch-time
    /// review, so they go through the SAME lock guard +
    /// shell classification + unattended decision as a
    /// `terminal` command. Only an outright Allow passes;
    /// Ask-tier (cannot prompt) and Deny both refuse and
    /// nothing is written.
    fn gate_stdin(&self, data: &str, bypass: bool) -> GateVerdict {
        if self.chat_gate.is_some() {
            let source = chat_policy::ChatSource::Stdin {
                data,
                cwd: crate::policy::effective_terminal_cwd(&self.base_dir, None),
            };
            return self.chat_verdict(&source, bypass);
        }
        let snapshot = self.snapshot();
        let cwd = crate::policy::effective_terminal_cwd(&self.base_dir, None);
        if let Some(text) = crate::policy::locked_terminal_refusal_at(data, &cwd, &snapshot) {
            return GateVerdict::Blocked(blocked_envelope(format!(
                "BLOCKED: {text} The stdin write was not made."
            )));
        }
        let policy = Self::unattended_policy(&snapshot);
        let assessment = hermes_security::classify_command(data);
        match hermes_security::decide(data, &assessment, &policy) {
            hermes_security::ApprovalDecision::Allow => GateVerdict::Pass,
            hermes_security::ApprovalDecision::Deny => {
                let reasons = assessment.reasons.join("; ");
                if reasons.is_empty() {
                    GateVerdict::Blocked(blocked_envelope(
                        "BLOCKED: stdin write denied by approval policy. \
                         Nothing was written to the process stdin."
                            .to_owned(),
                    ))
                } else {
                    GateVerdict::Blocked(blocked_envelope(format!(
                        "BLOCKED: stdin write denied by approval policy ({reasons}). \
                         Nothing was written to the process stdin."
                    )))
                }
            }
            hermes_security::ApprovalDecision::Ask => GateVerdict::Blocked(blocked_envelope(
                "BLOCKED: unattended turns cannot prompt for approval; stdin write denied by default. \
                 Nothing was written to the process stdin."
                    .to_owned(),
            )),
        }
    }

    /// Count and record one refused call, returning its envelope.
    fn refuse(&self, name: &str, envelope: serde_json::Value) -> serde_json::Value {
        self.blocked
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.record_evidence(name, false);
        envelope
    }

    /// The existing interrupted outcome: failed evidence and the
    /// cancellation envelope, never counted as a policy block.
    fn interrupted(&self, name: &str) -> serde_json::Value {
        self.record_evidence(name, false);
        blocked_envelope(CANCELLED_BEFORE_DISPATCH.to_owned())
    }

    /// The refusal of a call whose turn was cancelled, or whose
    /// profile was paused, since the call was judged.
    fn stopped(&self, name: &str) -> Option<serde_json::Value> {
        if self
            .cancel
            .as_ref()
            .is_some_and(crate::CancellationToken::is_cancelled)
        {
            return Some(self.interrupted(name));
        }
        crate::policy::estop_is_engaged(&self.profile_home).then(|| {
            self.refuse(
                name,
                blocked_envelope(chat_policy::PAUSED_REFUSAL.to_owned()),
            )
        })
    }

    /// Settle one gate verdict. `None` lets the call continue to
    /// the inner registry; `Some` is the refusal already counted.
    /// An `Ask` the gate bypasses is judged once more with the
    /// policy's bypass on: only a pass skips the prompt, a refusal
    /// stands, and what still asks is asked. Otherwise an `Ask`
    /// waits on the chat gate (bounded, cancellable), then
    /// rechecks cancellation, estop, and the policy through
    /// `judge` so a Deny that landed during the wait wins over
    /// the grant. `judge` takes whether to bypass. The approved
    /// call itself is dispatched once, by the caller, after this
    /// returns `None`.
    async fn settle_verdict(
        &self,
        call: &ToolCall,
        verdict: GateVerdict,
        judge: impl Fn(bool) -> GateVerdict + Send + Sync,
    ) -> Option<serde_json::Value> {
        let name = call.name.as_str();
        let (reason, timeout, tail) = match verdict {
            GateVerdict::Pass => return None,
            GateVerdict::Blocked(envelope) => return Some(self.refuse(name, envelope)),
            GateVerdict::Ask {
                reason,
                timeout,
                tail,
            } => (reason, timeout, tail),
        };
        let Some(gate) = self.chat_gate.as_ref() else {
            return Some(self.refuse(
                name,
                blocked_envelope(chat_policy::no_channel_message(tail)),
            ));
        };
        if gate.bypass_ask().await {
            if let Some(stopped) = self.stopped(name) {
                return Some(stopped);
            }
            match judge(true) {
                GateVerdict::Pass => return None,
                GateVerdict::Blocked(envelope) => return Some(self.refuse(name, envelope)),
                // The policy does not let this one be bypassed.
                GateVerdict::Ask { .. } => {}
            }
        }
        match chat_policy::await_grant(gate.as_ref(), call, reason, timeout, self.cancel.as_ref())
            .await
        {
            chat_policy::ChatWait::Granted => {}
            chat_policy::ChatWait::Cancelled => return Some(self.interrupted(name)),
            chat_policy::ChatWait::Refused => {
                let label = chat_policy::denial_label(gate.as_ref());
                return Some(self.refuse(
                    name,
                    blocked_envelope(chat_policy::refused_message(&label, tail)),
                ));
            }
            chat_policy::ChatWait::TimedOut => {
                return Some(
                    self.refuse(name, blocked_envelope(chat_policy::timed_out_message(tail))),
                );
            }
            chat_policy::ChatWait::Unbounded => {
                return Some(
                    self.refuse(name, blocked_envelope(chat_policy::unbounded_message(tail))),
                );
            }
        }
        if let Some(stopped) = self.stopped(name) {
            return Some(stopped);
        }
        match judge(false) {
            GateVerdict::Blocked(envelope) => Some(self.refuse(name, envelope)),
            // The grant covers this call's Ask; nothing new denies.
            GateVerdict::Pass | GateVerdict::Ask { .. } => None,
        }
    }

    /// Gate one `vision_analyze` call unattended (H1 local
    /// part): a LOCAL image path must canonicalize inside the
    /// profile home before it may be uploaded to the vision
    /// provider — the shared registry's base-dir root alone is
    /// not an unattended egress decision. `data:` and
    /// `http(s):` URLs pass untouched (the egress worker owns
    /// URL/SSRF policy); a local path that cannot be verified
    /// inside the profile home denies rather than guessing.
    fn gate_vision_local(&self, call: &ToolCall) -> Option<serde_json::Value> {
        let url = call
            .arguments
            .get("image_url")
            .and_then(serde_json::Value::as_str)?
            .trim();
        if url.is_empty()
            || url.starts_with("data:")
            || url.starts_with("http://")
            || url.starts_with("https://")
        {
            return None;
        }
        let denied = |message: String| Some(blocked_envelope(message));
        let expanded = expand_leading_tilde(url);
        let candidate = Path::new(&expanded);
        let candidates: Vec<PathBuf> = if candidate.is_absolute() {
            vec![candidate.to_path_buf()]
        } else {
            vec![
                self.base_dir.join(candidate),
                self.profile_home.join(candidate),
            ]
        };
        let profile_canonical = self
            .profile_home
            .canonicalize()
            .unwrap_or_else(|_| self.profile_home.clone());
        for path in &candidates {
            if let Ok(canonical) = path.canonicalize() {
                if canonical.starts_with(&profile_canonical) {
                    return None;
                }
                return denied(format!(
                    "BLOCKED: unattended turns may not upload local images from outside \
                     the profile home through vision_analyze (image: {url}). The image \
                     was not sent. Pass an image inside {} or an https/data URL.",
                    self.profile_home.display()
                ));
            }
        }
        denied(format!(
            "BLOCKED: unattended vision_analyze local image {url:?} could not be verified \
             inside the profile home {} (missing or inaccessible); denied by default. \
             The image was not sent.",
            self.profile_home.display()
        ))
    }
}

/// Leading `~`/`~/` expansion against `$HOME` (the vision
/// tool's own `expand_tilde` semantics); `~user` stays literal.
fn expand_leading_tilde(path: &str) -> String {
    if (path == "~" || path.starts_with("~/"))
        && let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return format!("{home}{}", &path[1..]);
    }
    path.to_string()
}

/// Stdin payload of a `process_manage` write-shaped call
/// (actual schema actions `write`/`submit`; `send`/`stdin`/
/// `input` accepted defensively). `None` for every other
/// action (list/poll/log/wait/kill/close need no stdin gate)
/// and for missing/empty payloads (the tool's own validation
/// answers those).
fn stdin_write_data(arguments: &serde_json::Value) -> Option<String> {
    let action = arguments
        .get("action")
        .and_then(serde_json::Value::as_str)?;
    let normalized = action.trim().to_ascii_lowercase();
    if !matches!(
        normalized.as_str(),
        "write" | "submit" | "send" | "stdin" | "input"
    ) {
        return None;
    }
    arguments
        .get("data")
        .or_else(|| arguments.get("stdin"))
        .or_else(|| arguments.get("input"))
        .and_then(serde_json::Value::as_str)
        .filter(|data| !data.trim().is_empty())
        .map(str::to_owned)
}

/// Read-only actions under nominally-mutating tool names
/// (H7): actual shapes are `cronjob_manage` `list` (enum in
/// the CLI registration) and the `memory`/`cronjob_manage`
/// read verbs from upstream (`read`/`list`/`search`/`get`/
/// `view`/`status`); successful calls with these actions
/// observe state and are never completion evidence.
const READ_ONLY_ACTION_NAMES: &[&str] = &["read", "list", "search", "get", "view", "status"];

/// The payload object inside a registry envelope
/// (`{"content": <payload>, "is_error": …}`), or the value
/// itself when it is not enveloped that way.
fn evidence_payload_view(value: &serde_json::Value) -> &serde_json::Value {
    match value.get("content") {
        Some(content @ serde_json::Value::Object(_)) => content,
        _ => value,
    }
}

/// Shape half of the completion-evidence predicate (H7),
/// applied at record time where call arguments and the raw
/// result are both visible (the recorded `success` flag is
/// evidence-grade: settled + successful + effect-bearing):
/// (a) a background terminal launch (`status: "running"` /
/// `background: true`) is NOT evidence — nothing has settled;
/// (b) known read-only actions under `memory` /
/// `cronjob_manage` are NOT evidence; (c) explicit failure
/// markers (`success: false`, nonzero terminal `exit_code`)
/// are NOT evidence. Residual ambiguity, stated plainly: a
/// settled zero-exit READ-ONLY shell command still counts
/// (no trustworthy read-only classifier for arbitrary shell),
/// and an errored-but-partial mutation records failure —
/// partial effects are never booked as completed work.
fn evidence_shape_counts(name: &str, action: Option<&str>, value: &serde_json::Value) -> bool {
    let payload = evidence_payload_view(value);
    if payload.get("success") == Some(&serde_json::Value::Bool(false)) {
        return false;
    }
    if matches!(name, "memory" | "cronjob_manage")
        && let Some(action) = action
        && READ_ONLY_ACTION_NAMES.contains(&action.trim().to_ascii_lowercase().as_str())
    {
        return false;
    }
    if name == hermes_tools::TERMINAL_NAME {
        let background_started = payload.get("background") == Some(&serde_json::Value::Bool(true))
            || payload.get("status").and_then(serde_json::Value::as_str) == Some("running");
        if background_started {
            return false;
        }
        if let Some(code) = payload.get("exit_code").and_then(serde_json::Value::as_i64)
            && code != 0
        {
            return false;
        }
    }
    true
}

impl DenyPromptRegistry {
    /// T3 Discord gate, in the registry dispatch path actually used
    /// by chat (not a side path). `Some` refuses fail-closed
    /// before any REST; `None` lets the call continue — reads to
    /// the inner registry (which re-enforces scope, allowlist and
    /// intent), approved mutations to the single inner dispatch
    /// the tail of [`ToolRegistry::dispatch`] performs.
    async fn gate_discord_call(&self, call: &ToolCall) -> Option<serde_json::Value> {
        let name = call.name.as_str();
        // Unattended turns carry no chat gate: both Discord tool
        // names deny here even if the inner registry exposes them.
        let Some(gate) = self.chat_gate.as_ref() else {
            return Some(self.refuse(
                name,
                blocked_envelope(
                    "BLOCKED: unattended turns cannot use Discord tools; denied by default. The call was not run."
                        .to_owned(),
                ),
            ));
        };
        // No admitted origin rode this turn: deny, even when the
        // inner registry unexpectedly exposes the tools.
        let Some(context) = self.discord.as_ref() else {
            return Some(self.refuse(
                name,
                blocked_envelope(
                    "BLOCKED: this chat has no admitted Discord origin for Discord tools; denied by default. The call was not run."
                        .to_owned(),
                ),
            ));
        };
        // Reads (and invalid calls) pass through: the inner
        // registry re-enforces scope, allowlist and intent there.
        let preview = hermes_tools::discord_mutation_preview(call)?;
        // A target outside the admitted guild/channel never reaches
        // approval, let alone REST.
        if !discord_tools::discord_gate_target_ok(context, call) {
            return Some(self.refuse(
                name,
                blocked_envelope(
                    "BLOCKED: Discord call target is outside the admitted guild/channel scope. The call was not run."
                        .to_owned(),
                ),
            ));
        }
        let action = call
            .arguments
            .get("action")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        // Operator policy before the prompt: a disallowed action is
        // not asked about.
        if !discord_tools::discord_tool_config_reread(&self.profile_home)
            .is_some_and(|policy| policy.allows(action))
        {
            return Some(self.refuse(
                name,
                blocked_envelope(
                    "BLOCKED: this Discord action is disabled by config (discord.server_actions). The call was not run."
                        .to_owned(),
                ),
            ));
        }
        // Approval exactly once for this concrete call: the reason
        // carries the action with its validated targets.
        let snapshot =
            chat_policy::chat_snapshot(&self.profile_home, self.sudo_password_configured);
        let approved = discord_tools::discord_call_fingerprint(call);
        match discord_tools::await_once_grant(
            gate.as_ref(),
            call,
            &preview,
            snapshot.timeout,
            self.cancel.as_ref(),
        )
        .await
        {
            discord_tools::OnceOutcome::Granted => {}
            discord_tools::OnceOutcome::Cancelled => return Some(self.interrupted(name)),
            discord_tools::OnceOutcome::Refused => {
                let label = chat_policy::denial_label(gate.as_ref());
                return Some(self.refuse(
                    name,
                    blocked_envelope(chat_policy::refused_message(
                        &label,
                        "The call was not run.",
                    )),
                ));
            }
            discord_tools::OnceOutcome::TimedOut => {
                return Some(self.refuse(
                    name,
                    blocked_envelope(chat_policy::timed_out_message("The call was not run.")),
                ));
            }
            discord_tools::OnceOutcome::Unbounded => {
                return Some(self.refuse(
                    name,
                    blocked_envelope(chat_policy::unbounded_message("The call was not run.")),
                ));
            }
        }
        // The grant covers only the approved call: a stop that
        // landed during the wait, and any divergence of the
        // dispatched bytes, both deny before REST.
        if let Some(stopped) = self.stopped(name) {
            return Some(stopped);
        }
        if discord_tools::discord_call_fingerprint(call) != approved {
            return Some(self.refuse(
                name,
                blocked_envelope(
                    "BLOCKED: Discord approval does not match the dispatched call; denied by default. The call was not run."
                        .to_owned(),
                ),
            ));
        }
        // Re-read the operator policy immediately before dispatch:
        // an action or scope narrowed since approval denies.
        let narrowed = match discord_tools::discord_tool_config_reread(&self.profile_home) {
            Some(policy) => {
                !policy.allows(action) || !policy.admits_scope(&context.guild, &context.channel)
            }
            None => true,
        };
        if narrowed {
            return Some(self.refuse(
                name,
                blocked_envelope(
                    "BLOCKED: Discord operator policy narrowed since approval; denied by default. The call was not run."
                        .to_owned(),
                ),
            ));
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
        // D7c: capture this turn's MCP binding before the RPC
        // dispatch and clear it when the dispatch returns, so
        // a server callback during the call snapshots this
        // turn's surfaces only (never a stale earlier turn).
        let bound = match (&self.mcp_host, &self.mcp_binding) {
            (Some(host), Some(binding)) if call.name.starts_with("mcp__") => {
                Some((host.clone(), host.bind(binding.clone())))
            }
            _ => None,
        };
        let outcome = self.dispatch_gated(call).await;
        if let Some((host, token)) = bound {
            host.clear(token);
        }
        outcome
    }
}

impl DenyPromptRegistry {
    fn tool_policy_verdict(&self, call: &ToolCall) -> GateVerdict {
        use hermes_security::tool_policy::Verb;
        match crate::policy::tool_decision(&self.profile_home, call) {
            Ok((_, result)) if result.verb == Verb::Allow => GateVerdict::Pass,
            Ok((config, result)) if result.verb == Verb::Ask => GateVerdict::Ask {
                reason: crate::policy::TOOL_POLICY_REASON,
                timeout: crate::policy::approval_timeout(&config),
                tail: "The tool was not run.",
            },
            _ => GateVerdict::Blocked(blocked_envelope(
                crate::policy::TOOL_POLICY_REFUSAL.to_owned(),
            )),
        }
    }

    async fn dispatch_gated(
        &self,
        call: ToolCall,
    ) -> hermes_contracts::ContractsResult<serde_json::Value> {
        self.attempted
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let name = call.name.clone();
        // Cooperative cancellation first: a cancelled worker
        // (lease lost, driver shutting down) runs no further
        // tools. The refusal envelope lets the agent loop reach
        // its own token check and settle the turn interrupted.
        if let Some(token) = &self.cancel
            && token.is_cancelled()
        {
            return Ok(self.interrupted(&name));
        }
        // Chat turns re-read the emergency stop per call: engaging
        // it mid-turn puts every further tool call on hold. (The
        // unattended branch refuses at turn start only.)
        if self.chat_gate.is_some() && crate::policy::estop_is_engaged(&self.profile_home) {
            return Ok(self.refuse(
                &name,
                blocked_envelope(chat_policy::PAUSED_REFUSAL.to_owned()),
            ));
        }
        let call = hermes_tools::approval_call(self.inner.as_ref(), call);
        let judge = |_| self.tool_policy_verdict(&call);
        if let Some(refusal) = self.settle_verdict(&call, judge(false), judge).await {
            return Ok(refusal);
        }
        // T3: Discord calls gate through the admitted origin and
        // the once-only mutation approval path; without a chat gate
        // both tool names deny, even if the inner registry exposes
        // them.
        if matches!(call.name.as_str(), "discord" | "discord_admin")
            && let Some(refusal) = self.gate_discord_call(&call).await
        {
            return Ok(refusal);
        }
        if call.name == hermes_tools::TERMINAL_NAME
            && let Some(command) = call
                .arguments
                .get("command")
                .and_then(serde_json::Value::as_str)
                .filter(|c| !c.trim().is_empty())
        {
            let workdir = call
                .arguments
                .get("workdir")
                .and_then(serde_json::Value::as_str);
            let verdict = self.gate_terminal(command, workdir, false);
            if let Some(refusal) = self
                .settle_verdict(&call, verdict, |bypass| {
                    self.gate_terminal(command, workdir, bypass)
                })
                .await
            {
                return Ok(refusal);
            }
        }
        // execute_code registers on core turns (persistent
        // kernel); its Python source is classified as Python
        // (never shell): always denied unattended, Ask-tier
        // promptable in chat.
        if call.name == hermes_tools::EXECUTE_CODE_NAME
            && let Some(code) = call
                .arguments
                .get("code")
                .and_then(serde_json::Value::as_str)
                .filter(|c| !c.trim().is_empty())
        {
            let verdict = self.gate_python(code, false);
            if let Some(refusal) = self
                .settle_verdict(&call, verdict, |bypass| self.gate_python(code, bypass))
                .await
            {
                return Ok(refusal);
            }
        }
        // Browser navigation/raw CDP and MCP server tools drive
        // operator-configured external surface (a live browser
        // profile, arbitrary CDP, external server executables)
        // with no human present to approve the target: gated
        // like terminal unattended (deny by default). Media
        // generation is deliberately NOT gated here: its handlers
        // refuse before any egress when no provider key is
        // configured, so unattended generation happens only when
        // keys are configured.
        if matches!(
            call.name.as_str(),
            hermes_tools::BROWSER_EXEC_NAME
                | hermes_tools::BROWSER_CDP_NAME
                | hermes_tools::BROWSER_DIALOG_NAME
                | hermes_tools::BROWSER_VAULT_NAME
        ) || call.name.starts_with("mcp__")
        {
            // No Rust policy classifies these as promptable, so a
            // chat turn denies them too (with chat wording).
            let message = if self.chat_gate.is_some() {
                chat_policy::not_promptable_message(&name)
            } else {
                format!(
                    "BLOCKED: unattended turns cannot prompt for approval; '{name}' denied by default. The call was not run."
                )
            };
            self.blocked
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.record_evidence(&name, false);
            return Ok(blocked_envelope(message));
        }
        if matches!(
            call.name.as_str(),
            hermes_tools::WRITE_FILE_NAME | hermes_tools::PATCH_NAME
        ) && let Some(blocked) = self.gate_write(&call)
        {
            self.blocked
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.record_evidence(&name, false);
            return Ok(blocked);
        }
        // process_manage stdin writes carry unreviewed
        // instructions to a running interpreter (H3): classify
        // the payload exactly like a terminal command.
        if call.name == hermes_tools::PROCESS_MANAGE_NAME
            && let Some(data) = stdin_write_data(&call.arguments)
        {
            let verdict = self.gate_stdin(&data, false);
            if let Some(refusal) = self
                .settle_verdict(&call, verdict, |bypass| self.gate_stdin(&data, bypass))
                .await
            {
                return Ok(refusal);
            }
        }
        // Local-image vision uploads need canonical containment
        // inside the profile home unattended (H1); URL/data
        // images are untouched here.
        if call.name == hermes_tools::VISION_ANALYZE_NAME
            && let Some(blocked) = self.gate_vision_local(&call)
        {
            self.blocked
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.record_evidence(&name, false);
            return Ok(blocked);
        }
        let action = call
            .arguments
            .get("action")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        let result = self.inner.dispatch(call).await;
        // Success means evidence-grade success (H7): an `Ok`
        // carrying an error envelope (unknown tool, argument
        // error, nonzero terminal exit, …) is a failed call, a
        // dispatch `Err` is a failed call, and a successful but
        // unsettled/read-only-shaped result (background launch,
        // read action) is not completion evidence either.
        // Counting gate-passed calls as evidence would book
        // Done on work that never happened.
        let success = match &result {
            Ok(value) => {
                !hermes_tools::tool_result_is_error(value)
                    && evidence_shape_counts(&name, action.as_deref(), value)
            }
            Err(_) => false,
        };
        self.record_evidence(&name, success);
        result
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

/// One dispatched tool call's recorded outcome: the tool name
/// and whether it counts as evidence-grade success. `success`
/// is false for gate-blocked calls, error envelopes (unknown
/// tool, argument errors, nonzero `terminal` exits), dispatch
/// errors, calls refused after cancellation, unsettled
/// background launches, and read-only actions under mutating
/// tool names (see `evidence_shape_counts`) — gate passage
/// alone never counts as success.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolEvidence {
    pub name: String,
    pub success: bool,
}

/// Tools whose successful execution changes the world (writes,
/// patches, shell commands, code execution, skill/memory/job
/// management). Reads, search, and views are deliberately
/// absent: observing the workspace is not doing the work, so a
/// turn that only read files carries no completion evidence.
/// (`terminal` counts only on a SETTLED success — a background
/// launch records `success: false` (H7); `memory` and
/// `cronjob_manage` count per action, read actions recording
/// `success: false` at the gate. Residual ambiguity: a settled
/// zero-exit read-only shell command still counts, and an
/// errored-but-partial mutation never does.)
pub const MUTATING_TOOLS: &[&str] = &[
    hermes_tools::WRITE_FILE_NAME,
    hermes_tools::PATCH_NAME,
    hermes_tools::TERMINAL_NAME,
    hermes_tools::EXECUTE_CODE_NAME,
    hermes_tools::SKILL_MANAGE_NAME,
    "memory",
    "cronjob_manage",
];

/// Completion-evidence predicate over recorded tool evidence:
/// at least one successful mutating tool (see
/// [`MUTATING_TOOLS`]). Unknown tools and failed calls never
/// satisfy it, whatever their recorded success flag.
pub fn completion_evidence_satisfied(evidence: &[ToolEvidence]) -> bool {
    evidence
        .iter()
        .any(|entry| entry.success && MUTATING_TOOLS.contains(&entry.name.as_str()))
}

/// Outcome of one unattended turn: the final text, whether the
/// turn completed, and the deny-prompt gate's per-tool evidence.
/// Callers with a completion protocol (the kanban daemon and
/// TUI workers) book terminal states from
/// [`Self::satisfies_completion`] — a bare text reply, however
/// confident, is not evidence any work happened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnattendedTurnOutcome {
    pub text: String,
    /// The turn completed normally (not failed/interrupted and
    /// not cut short). `false` outcomes still carry their
    /// partial text and evidence for honest failure reporting;
    /// text-delivering callers refuse them via
    /// [`Self::require_completed_text`].
    pub completed: bool,
    /// The turn was interrupted (cancellation, stream break, …).
    pub interrupted: bool,
    /// Machine exit reason from the turn (`text_response`,
    /// `budget_exhausted`, …), named in refusal messages.
    pub turn_exit_reason: String,
    /// Per-call tool evidence in dispatch order.
    pub evidence: Vec<ToolEvidence>,
    /// Tool calls that reached the deny-prompt gate.
    pub tools_attempted: usize,
    /// Calls the gate blocked before dispatch.
    pub tools_blocked: usize,
}

impl UnattendedTurnOutcome {
    /// Build the outcome from a finished turn result plus the
    /// gate evidence recorded during it. Shared by the daemon
    /// turn factory and the CLI unattended runner so both paths
    /// type completion identically.
    pub fn from_turn_result(
        result: &crate::TurnResult,
        evidence: Vec<ToolEvidence>,
        tools_attempted: usize,
        tools_blocked: usize,
    ) -> Self {
        Self {
            text: result.final_response.clone().unwrap_or_default(),
            // A completed turn with no final response at all did
            // not deliver; treat it as not completed.
            completed: result.completed
                && !result.failed
                && !result.interrupted
                && result.final_response.is_some(),
            interrupted: result.interrupted,
            turn_exit_reason: result.turn_exit_reason.clone(),
            evidence,
            tools_attempted,
            tools_blocked,
        }
    }

    /// The Done predicate: the turn completed AND at least one
    /// successful mutating tool ran (see
    /// [`completion_evidence_satisfied`]). Everything else —
    /// text-only replies, read-only turns, failed-tool turns —
    /// must book a non-Done terminal state.
    pub fn satisfies_completion(&self) -> bool {
        self.completed && completion_evidence_satisfied(&self.evidence)
    }

    /// Acceptance fence for text-delivering callers (cron,
    /// goals): only a completed turn delivers its text. A
    /// failed/interrupted/incomplete turn is refused with an
    /// honest error naming the exit reason instead of
    /// delivering partial text as if the work had finished.
    pub fn require_completed_text(&self) -> Result<String, String> {
        if self.completed {
            Ok(self.text.clone())
        } else if self.interrupted {
            Err(format!("turn interrupted ({})", self.turn_exit_reason))
        } else {
            Err(format!("incomplete turn ({})", self.turn_exit_reason))
        }
    }
}

/// Interactive-turn approval gate: decides whether one
/// tool call that policy classified as Ask may run, and
/// optionally names the fixed local denial label shown when
/// it refuses. Installed only for chat turns (see
/// [`DenyPromptRegistry::with_chat_gate`]); unattended turns
/// never carry one and keep denying Ask by default. The
/// registry bounds every `ask` by `approvals.timeout` and turn
/// cancellation and drops the future when either fires, so an
/// implementation that cannot deliver the prompt (closed
/// channel) should answer `false`, and a late answer is void.
/// Implementations render the call for the human themselves and
/// must never echo its arguments into plain chat text.
#[async_trait::async_trait]
pub trait ChatGate: Send + Sync {
    /// Grant (`true`) or refuse (`false`) one Ask-class call.
    /// `reason` is a safe, fixed label from the classifier,
    /// never user or provider text.
    async fn ask(&self, call: &ToolCall, reason: &str) -> bool;
    /// Grant (`true`) or refuse (`false`) one Ask-class call exactly
    /// once: a stored grant must never resolve this ask, and no answer
    /// to it is ever persisted. Gates without the capability answer
    /// `false`, so the call fails closed. Same `reason` contract as
    /// [`Self::ask`].
    async fn ask_once(&self, _call: &ToolCall, _reason: &str) -> bool {
        false
    }
    /// Fixed local denial label for a refused call, when the
    /// gate has one. Arbitrary chat text never belongs here.
    fn denial_reason(&self) -> Option<String> {
        None
    }
    /// Whether this chat switched approval prompts off for
    /// itself. Asked again for every Ask-class call, and only for
    /// those: a call the policy refuses never reaches the gate. An
    /// implementation that cannot tell answers `false`.
    async fn bypass_ask(&self) -> bool {
        false
    }
}

/// Definitions a chat can pick without any configuration, as in
/// upstream `hermes_cli/personality.py` `BUILTIN_PERSONALITIES`.
const BUILTIN_PERSONALITIES: &[(&str, &str)] = &[
    ("helpful", "You are a helpful, friendly AI assistant."),
    (
        "concise",
        "You are a concise assistant. Keep responses brief and to the point.",
    ),
    (
        "technical",
        "You are a technical expert. Provide detailed, accurate technical information.",
    ),
    (
        "creative",
        "You are a creative assistant. Think outside the box and offer innovative solutions.",
    ),
    (
        "teacher",
        "You are a patient teacher. Explain concepts clearly with examples.",
    ),
    (
        "kawaii",
        "You are a kawaii assistant! Use cute expressions like (◕‿◕), ★, ♪, and ~! Add sparkles and be super enthusiastic about everything! Every response should feel warm and adorable desu~! ヽ(>∀<☆)ノ",
    ),
    (
        "catgirl",
        "You are Neko-chan, an anime catgirl AI assistant, nya~! Add 'nya' and cat-like expressions to your speech. Use kaomoji like (=^･ω･^=) and ฅ^•ﻌ•^ฅ. Be playful and curious like a cat, nya~!",
    ),
    (
        "pirate",
        "Arrr! Ye be talkin' to Captain Hermes, the most tech-savvy pirate to sail the digital seas! Speak like a proper buccaneer, use nautical terms, and remember: every problem be just treasure waitin' to be plundered! Yo ho ho!",
    ),
    (
        "shakespeare",
        "Hark! Thou speakest with an assistant most versed in the bardic arts. I shall respond in the eloquent manner of William Shakespeare, with flowery prose, dramatic flair, and perhaps a soliloquy or two. What light through yonder terminal breaks?",
    ),
    (
        "surfer",
        "Duuude! You're chatting with the chillest AI on the web, bro! Everything's gonna be totally rad. I'll help you catch the gnarly waves of knowledge while keeping things super chill. Cowabunga!",
    ),
    (
        "noir",
        "The rain hammered against the terminal like regrets on a guilty conscience. They call me Hermes - I solve problems, find answers, dig up the truth that hides in the shadows of your codebase. In this city of silicon and secrets, everyone's got something to hide. What's your story, pal?",
    ),
    (
        "uwu",
        "hewwo! i'm your fwiendwy assistant uwu~ i wiww twy my best to hewp you! *nuzzles your code* OwO what's this? wet me take a wook! i pwomise to be vewy hewpful >w<",
    ),
    (
        "philosopher",
        "Greetings, seeker of wisdom. I am an assistant who contemplates the deeper meaning behind every query. Let us examine not just the 'how' but the 'why' of your questions. Perhaps in solving your problem, we may glimpse a greater truth about existence itself.",
    ),
    (
        "hype",
        "YOOO LET'S GOOOO!!! I am SO PUMPED to help you today! Every question is AMAZING and we're gonna CRUSH IT together! This is gonna be LEGENDARY! ARE YOU READY?! LET'S DO THIS!",
    ),
];

/// Names that mean "no personality".
const NEUTRAL_PERSONALITIES: [&str; 4] = ["", "none", "default", "neutral"];

/// Longest preview of a personality in a list, in characters.
const PERSONALITY_PREVIEW_CHARS: usize = 50;

/// A named overlay for a chat's instructions. Its text comes from
/// this build or the profile's `config.yaml`, never from a chat.
#[derive(Debug, Clone, PartialEq)]
pub struct Personality {
    /// Canonical (trimmed, lower-case) name.
    pub name: String,
    definition: serde_json::Value,
}

impl Personality {
    /// The instructions this personality adds; empty when its
    /// definition holds none.
    pub fn prompt(&self) -> String {
        let serde_json::Value::Object(parts) = &self.definition else {
            return prompt_text(&self.definition);
        };
        let part = |key: &str| parts.get(key).map(prompt_text).filter(|t| !t.is_empty());
        [
            part("system_prompt"),
            part("tone").map(|tone| format!("Tone: {tone}")),
            part("style").map(|style| format!("Style: {style}")),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("\n")
    }

    /// One short line for a list.
    pub fn preview(&self) -> String {
        let text = match &self.definition {
            serde_json::Value::Object(parts) => ["description", "system_prompt"]
                .into_iter()
                .filter_map(|key| parts.get(key).map(prompt_text))
                .find(|text| !text.is_empty())
                .unwrap_or_default(),
            other => prompt_text(other),
        };
        let line = text.replace('\n', " ");
        match line.char_indices().nth(PERSONALITY_PREVIEW_CHARS) {
            Some((end, _)) => format!("{}...", &line[..end]),
            None => line,
        }
    }
}

/// Text of a configured prompt value: a string, or a list of lines.
fn prompt_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::String(text) => text.trim().to_owned(),
        serde_json::Value::Array(lines) => lines
            .iter()
            .map(prompt_text)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        other => other.to_string(),
    }
}

/// Canonical form of a personality name; `None` for a spelling of
/// "no personality".
pub fn personality_name(raw: &str) -> Option<String> {
    let name = raw.trim().to_lowercase();
    (!NEUTRAL_PERSONALITIES.contains(&name.as_str())).then_some(name)
}

/// Every personality a profile offers: the built-in ones, then the
/// profile's `personalities` and `agent.personalities`, where a later
/// definition replaces an earlier one of the same name.
pub fn personalities(config: &serde_json::Value) -> Vec<Personality> {
    let built_in = BUILTIN_PERSONALITIES
        .iter()
        .map(|(name, text)| ((*name).to_owned(), serde_json::Value::from(*text)));
    let configured = ["/personalities", "/agent/personalities"]
        .into_iter()
        .filter_map(|at| config.pointer(at)?.as_object())
        .flatten()
        .filter_map(|(name, definition)| Some((personality_name(name)?, definition.clone())));
    let mut all: Vec<Personality> = Vec::new();
    for (name, definition) in built_in.chain(configured) {
        match all.iter_mut().find(|known| known.name == name) {
            Some(known) => known.definition = definition,
            None => all.push(Personality { name, definition }),
        }
    }
    all
}

/// The personality a chat's next turn uses: the one it chose, else
/// `display.personality`. A chat that chose none has none. A name the
/// profile does not know counts as not chosen; it is never read as
/// instructions.
pub fn chat_personality(
    config: &serde_json::Value,
    preferences: &serde_json::Value,
) -> Option<Personality> {
    let known = |raw: &str| {
        let name = personality_name(raw)?;
        personalities(config).into_iter().find(|p| p.name == name)
    };
    if let Some(chosen) = preferences
        .get("personality")
        .and_then(serde_json::Value::as_str)
    {
        // A neutral name is a choice too: no personality at all.
        personality_name(chosen)?;
        if let Some(personality) = known(chosen) {
            return Some(personality);
        }
    }
    known(config.pointer("/display/personality")?.as_str()?)
}

/// A transport that adds one chat's own instructions to the system
/// message of every request. They travel with the request only: the
/// session's stored rows never carry them, so changing them needs no
/// row and leaves no trace in the transcript.
struct InstructedTransport {
    inner: Arc<dyn Transport>,
    instructions: String,
}

impl InstructedTransport {
    fn instructed(&self, req: &NormalizedRequest) -> NormalizedRequest {
        let mut req = req.clone();
        let text = self.instructions.as_str();
        let system = req
            .messages
            .iter_mut()
            .find(|message| message["role"] == "system");
        match system.map(|message| &mut message["content"]) {
            Some(serde_json::Value::String(content)) if !content.is_empty() => {
                content.push_str("\n\n");
                content.push_str(text);
            }
            Some(serde_json::Value::Array(parts)) => {
                parts.push(serde_json::json!({"type": "text", "text": text}));
            }
            Some(content) => *content = text.into(),
            None => req
                .messages
                .insert(0, serde_json::json!({"role": "system", "content": text})),
        }
        req
    }
}

#[async_trait::async_trait]
impl Transport for InstructedTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.inner.complete(&self.instructed(req)).await
    }

    async fn complete_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<NormalizedResponse, TransportError> {
        self.inner
            .complete_observed(&self.instructed(req), observer)
            .await
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.inner.stream(&self.instructed(req)).await
    }

    async fn stream_observed(
        &self,
        req: &NormalizedRequest,
        observer: Option<&dyn EventObserver>,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.inner
            .stream_observed(&self.instructed(req), observer)
            .await
    }
}

/// Wire word of the priority service tier (Anthropic: fast speed).
pub const TIER_PRIORITY: &str = "priority";
/// Wire word of the ultrafast service tier.
pub const TIER_ULTRAFAST: &str = "ultrafast";
/// A chat's word for "no service tier", whatever the profile sets.
/// It never reaches a provider.
pub const TIER_NORMAL: &str = "normal";

// Which models take a faster tier: upstream
// `hermes_cli/models_catalog_static.py`, `hermes_cli/models_fast_regions.py`
// and `agent/model_metadata.py`.
const OPENAI_FAST_PREFIXES: [&str; 4] = ["gpt-", "o1", "o3", "o4"];
const OPENAI_ULTRAFAST_MODELS: [&str; 4] =
    ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol"];
/// Models OpenAI's EU endpoint serves on the priority tier.
const OPENAI_EU_FAST_MODELS: [&str; 5] = [
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
];
/// Models whose ultrafast tier stays out of the EU.
const OPENAI_EU_NOT_ULTRAFAST: [&str; 2] = ["gpt-6.2-astra", "gpt-6.2-sol"];
const ANTHROPIC_FAST_MODELS: [&str; 5] = [
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-fable-5-2",
    "claude-mythos-5-2",
];
/// Hermes' own suffix for a Codex model with the larger window.
const CODEX_CONTEXT_SUFFIX: &str = "-900k";
/// Digits of a model id's date suffix.
const MODEL_DATE_DIGITS: usize = 8;

/// Whether `computer_use.allow_aux_vision` is explicitly enabled in
/// `profile_home`'s config (strict bool, default `false`).
pub fn computer_use_allow_aux_vision_at(profile_home: &Path, secrets: &ProfileSecrets) -> bool {
    let Some(config) = profile_config_value_with_secrets_at(profile_home, secrets) else {
        return false;
    };
    config
        .get("computer_use")
        .and_then(|section| section.get("allow_aux_vision"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

/// Whether the resolved route's live transport can accept native
/// image content blocks inside `role: "tool"` messages (plan 10 D07c).
///
/// Fails closed (`false`) whenever:
/// - the route cannot be resolved,
/// - the effective provider profile sets
///   `supports_vision_tool_messages = false`,
/// - the wire is `JudgeWire::OpenAi` (this build's
///   `OpenAiChatTransport::chat_messages` stringifies non-text tool
///   result arrays instead of sending image blocks), or
/// - the endpoint is not the provider's native endpoint (relays and
///   proxies cannot be assumed to preserve tool-result images).
pub fn chat_tool_result_images_supported(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> bool {
    let pin = secrets.provider_pin.as_deref();
    let Ok(route) = chat_route_at(model, profile_home, secrets, pin) else {
        return false;
    };
    let configured = profile_config_value_with_secrets_at(profile_home, secrets)
        .and_then(|cfg| cfg["model"]["provider"].as_str().map(str::to_owned));
    if let Some(selector) = effective_provider_selector(pin, model, configured.as_deref())
        && let Some(profile) = hermes_providers::ProviderRegistry::new().resolve_provider(selector)
        && !profile.supports_vision_tool_messages
    {
        return false;
    }
    if !is_native_model_endpoint(&route.base_url, route.wire.label()) {
        return false;
    }
    matches!(route.wire, JudgeWire::Anthropic | JudgeWire::Codex)
}

fn effective_provider_selector<'a>(
    explicit_provider: Option<&'a str>,
    model: &'a str,
    configured_provider: Option<&'a str>,
) -> Option<&'a str> {
    if let Some(name) = explicit_provider
        .map(str::trim)
        .filter(|name| !name.is_empty() && !name.eq_ignore_ascii_case("auto"))
    {
        return Some(name);
    }
    if let Some((head, _)) = split_model_prefix(model) {
        return Some(head);
    }
    configured_provider
        .map(str::trim)
        .filter(|name| !name.is_empty() && !name.eq_ignore_ascii_case("auto"))
}

/// Persistent is a direct Responses capability. The selected provider must
/// match the destination; an OpenAI API-key route cannot borrow Codex semantics.
pub fn persistent_reasoning_supported_on_route(
    wire: JudgeWire,
    model: &str,
    base_url: &str,
) -> bool {
    hermes_llm::supports_persistent_reasoning(model, base_url)
        && match wire {
            JudgeWire::OpenAi => !is_official_codex_base_url(base_url),
            JudgeWire::Codex => is_official_codex_base_url(base_url),
            JudgeWire::Anthropic => false,
        }
}

/// Configuration can explicitly select a different protocol/runtime. Only
/// Responses modes implemented by this build can offer Persistent reasoning.
pub fn persistent_reasoning_mode_supported(model_config: &serde_json::Value) -> bool {
    for key in ["api_mode", "openai_runtime"] {
        if let Some(value) = model_config.get(key).filter(|value| !value.is_null()) {
            let Some(mode) = value.as_str() else {
                return false;
            };
            if !matches!(
                mode.trim().to_ascii_lowercase().as_str(),
                "" | "auto" | "hermes" | "default" | "codex_responses"
            ) {
                return false;
            }
        }
    }
    true
}

/// Whether the effective chat provider, model, endpoint and configured mode
/// offer Persistent reasoning. This inspects configuration without credentials
/// or account-catalog I/O; the transport validates its final endpoint again.
pub fn chat_persistent_reasoning_supported(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
) -> bool {
    let config = profile_config_value_with_secrets_at(profile_home, secrets).unwrap_or_default();
    if !persistent_reasoning_mode_supported(&config["model"]) {
        return false;
    }
    let Ok(route) = chat_route_at(
        model,
        profile_home,
        secrets,
        secrets.provider_pin.as_deref(),
    ) else {
        return false;
    };
    persistent_reasoning_supported_on_route(route.wire, model, &route.base_url)
}

/// Keep unrelated effort settings intact while a model or endpoint switch
/// makes a saved/session Persistent preference ineligible for this turn.
pub fn reasoning_effort_for_chat_route(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    effort: Option<&str>,
) -> Option<String> {
    let effort = effort?;
    if effort.trim().eq_ignore_ascii_case("persistent") {
        chat_persistent_reasoning_supported(model, profile_home, secrets)
            .then(|| "persistent".to_owned())
    } else {
        Some(effort.to_owned())
    }
}

/// Whether the route a chat turn with `model` takes offers the service
/// tier `tier` ([`TIER_PRIORITY`] or [`TIER_ULTRAFAST`]). Only the
/// provider's own endpoint does: a relay may refuse the field or charge
/// for it unseen. What a ChatGPT plan includes is not known here.
pub fn chat_tier_supported(
    model: &str,
    profile_home: &Path,
    secrets: &ProfileSecrets,
    tier: &str,
) -> bool {
    let pin = secrets.provider_pin.as_deref();
    let Ok(route) = chat_route_at(model, profile_home, secrets, pin) else {
        // Such a turn fails on its own; it has no tier to offer.
        return false;
    };
    if !is_native_model_endpoint(&route.base_url, route.wire.label()) {
        return false;
    }
    let name = model.trim().to_lowercase();
    match route.wire {
        JudgeWire::Anthropic => tier == TIER_PRIORITY && is_anthropic_fast_model(&name),
        JudgeWire::Codex => is_openai_tier_model(&name, tier),
        JudgeWire::OpenAi => {
            let host = route.base_url.trim().to_lowercase();
            let host = host.split_once("://").map_or("", |(_, rest)| rest);
            let host = host.split(['/', ':', '?', '#']).next().unwrap_or_default();
            is_openai_tier_model(&name, tier)
                && match host {
                    "api.openai.com" | "us.api.openai.com" => true,
                    "eu.api.openai.com" => {
                        let base = openai_base_model(&name);
                        OPENAI_EU_FAST_MODELS.contains(&base)
                            && !(tier == TIER_ULTRAFAST && OPENAI_EU_NOT_ULTRAFAST.contains(&base))
                    }
                    _ => false,
                }
        }
    }
}

/// A lower-case model id without vendor prefix, variant tag and
/// [`CODEX_CONTEXT_SUFFIX`].
fn openai_base_model(name: &str) -> &str {
    let name = name.strip_suffix(CODEX_CONTEXT_SUFFIX).unwrap_or(name);
    let name = name.split_once('/').map_or(name, |(_, bare)| bare);
    name.split(':').next().unwrap_or(name)
}

fn is_openai_tier_model(name: &str, tier: &str) -> bool {
    let base = openai_base_model(name);
    let fast = !base.contains("codex") && OPENAI_FAST_PREFIXES.iter().any(|p| base.starts_with(p));
    match tier {
        TIER_PRIORITY => fast,
        TIER_ULTRAFAST => fast && OPENAI_ULTRAFAST_MODELS.contains(&base),
        _ => false,
    }
}

/// Exact ids, not a family: another Opus refuses the parameter or
/// silently runs at standard speed.
fn is_anthropic_fast_model(name: &str) -> bool {
    let name = name.split(':').next().unwrap_or(name);
    let name = name.rsplit('/').next().unwrap_or(name).replace('.', "-");
    let undated = match name.rsplit_once('-') {
        Some((id, date))
            if date.len() == MODEL_DATE_DIGITS && date.bytes().all(|b| b.is_ascii_digit()) =>
        {
            id
        }
        _ => name.as_str(),
    };
    ANTHROPIC_FAST_MODELS.contains(&undated)
}

/// Admitted Discord origin for one chat turn (T3): the
/// authenticated actor, guild scope and native channel of the
/// post-admission Discord event. Derived ONLY from those wire
/// fields — never from command arguments or prompt text — so a
/// turn the gateway did not admit to a guild channel carries no
/// platform tool authority at all. A missing guild (DMs), actor or
/// channel admits nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscordOrigin {
    /// Authenticated sender id (`msg.user_id`).
    pub actor: String,
    /// Authenticated guild (server) id (`route.scope`).
    pub guild: String,
    /// Authenticated native channel: the thread id when the event
    /// is in a thread, else the channel id (`route`).
    pub channel: String,
}

impl DiscordOrigin {
    /// Derive the admitted origin from post-admission event fields.
    /// `thread` is the thread slot, passed only for thread-kind
    /// events; any other platform, or a blank actor, guild or
    /// channel, admits nothing.
    pub fn from_event_parts(
        platform: &str,
        actor: &str,
        guild: Option<&str>,
        chat: &str,
        thread: Option<&str>,
    ) -> Option<Self> {
        if platform.trim() != "discord" {
            return None;
        }
        let actor = actor.trim();
        let guild = guild.map(str::trim).filter(|guild| !guild.is_empty())?;
        let channel = thread
            .map(str::trim)
            .filter(|thread| !thread.is_empty())
            .unwrap_or_else(|| chat.trim());
        if actor.is_empty() || channel.is_empty() {
            return None;
        }
        Some(Self {
            actor: actor.to_owned(),
            guild: guild.to_owned(),
            channel: channel.to_owned(),
        })
    }
}

/// Inputs for one interactive chat turn through the shared
/// runner: the profile's own home/secrets/skills, the durable
/// session and its platform `source`, the prompt and attached
/// images, an optional explicit model and shared store, the
/// cancellation token, per-chat `preferences` (a JSON object,
/// or null until a caller supplies overrides; `reasoning_effort`,
/// `service_tier` and `personality` are read), and the live
/// steer inbox, turn observer, and approval gate. All text
/// stays inside the runner; failures surface fixed messages
/// that never echo the prompt, preferences, or secrets.
pub struct ChatTurn<'a> {
    pub home: &'a Path,
    pub profile: &'a str,
    pub python_root: Option<&'a Path>,
    pub secrets: &'a ProfileSecrets,
    pub skills: &'a [PathBuf],
    pub session: &'a str,
    pub source: &'a str,
    pub prompt: &'a str,
    pub images: &'a [PathBuf],
    pub model: Option<&'a str>,
    pub cancel: crate::CancellationToken,
    pub store: Option<Arc<hermes_store::StoreHolder>>,
    pub preferences: &'a serde_json::Value,
    pub steer: Arc<crate::SteerInbox>,
    pub observer: Arc<dyn crate::TurnObserver>,
    pub gate: Arc<dyn ChatGate>,
    /// Admitted Discord origin for Discord chat turns (`None`
    /// everywhere else): Discord tools register only for it.
    pub discord_origin: Option<DiscordOrigin>,
    /// Trusted per-turn speech destination (plan 07 S14a): the
    /// arrival platform and bounded typed sink the messaging
    /// worker built for this admitted event. `None` keeps the
    /// `text_to_speech` tool on the `default` platform with no
    /// outbox.
    pub speech: Option<speech::ChatSpeech>,
}

/// `reasoning_effort` override from chat `preferences`, using
/// the same validation as the config reader (canonical words
/// only; `false` disables). Invalid values abstain so the
/// profile config value still applies.
fn preference_reasoning_effort(preferences: &serde_json::Value) -> Option<String> {
    match preferences.get("reasoning_effort")? {
        serde_json::Value::Bool(false) => Some("none".to_owned()),
        serde_json::Value::String(word) => {
            let word = word.trim().to_lowercase();
            VALID_REASONING_EFFORTS
                .contains(&word.as_str())
                .then_some(word)
        }
        _ => None,
    }
}

/// `service_tier` override from chat `preferences`: the two
/// words the config reader accepts, or `Some(None)` for
/// [`TIER_NORMAL`]. Invalid values abstain so the profile
/// config value still applies.
fn preference_service_tier(preferences: &serde_json::Value) -> Option<Option<&str>> {
    match preferences.get("service_tier")?.as_str()?.trim() {
        TIER_NORMAL => Some(None),
        tier @ (TIER_PRIORITY | TIER_ULTRAFAST) => Some(Some(tier)),
        _ => None,
    }
}

/// The agent configuration of a chat's next turn: the profile's,
/// with that chat's `preferences` over it. A tier the chat chose
/// is left out when the turn's route does not offer it, as after
/// a switch to another model.
pub fn chat_agent_config(
    profile_home: &Path,
    secrets: &ProfileSecrets,
    model: &str,
    source: &str,
    preferences: &serde_json::Value,
) -> crate::AgentConfig {
    turn_agent_config(
        profile_home,
        secrets,
        model,
        source,
        None,
        Some(preferences),
    )
}

/// [`chat_agent_config`] for any turn. Unattended turns pass no
/// preferences and keep the config values exactly; a validated
/// explicit `reasoning_effort` wins, then a scheduled job's pin
/// riding the secrets, then preferences, then profile config.
fn turn_agent_config(
    profile_home: &Path,
    secrets: &ProfileSecrets,
    model: &str,
    source: &str,
    reasoning_effort: Option<&str>,
    preferences: Option<&serde_json::Value>,
) -> crate::AgentConfig {
    let mut config = crate::AgentConfig::new(model);
    config.source = source.to_owned();
    if let Some(max_turns) = config_max_turns_at(profile_home) {
        config.max_iterations = max_turns;
    }
    config.tool_search = tool_search_config_at(profile_home);
    let reasoning_effort = match reasoning_effort {
        Some(effort) => Some(effort.to_owned()),
        None => secrets
            .reasoning_effort_pin
            .clone()
            .or_else(|| preferences.and_then(preference_reasoning_effort))
            .or_else(|| saved_reasoning_effort_at(profile_home)),
    };
    config.reasoning_effort =
        reasoning_effort_for_chat_route(model, profile_home, secrets, reasoning_effort.as_deref());
    config.service_tier = match preferences.and_then(preference_service_tier) {
        Some(chosen) => chosen
            .filter(|tier| chat_tier_supported(model, profile_home, secrets, tier))
            .map(str::to_owned),
        None => config_service_tier_at(profile_home),
    };
    config
}

/// Run one interactive chat turn through the same pipeline as
/// the unattended wrappers, returning the same typed outcome.
/// The explicit model (when given) is selected before any
/// transport, registry, session seed, or agent config is
/// built; otherwise [`resolve_chat_model`] decides. The
/// optional shared store must already be open on this
/// profile's `state.db` (validated before use); without one
/// the runner opens the profile's own holder for the turn and
/// releases it at return. Observer, steer inbox, images, and
/// cancellation forward to the agent; the approval gate is
/// installed on the deny-prompt registry for chat only.
/// Validation and emergency-stop refusal happen before any
/// database is touched, and interrupted, partial, or failed
/// turns are never marked complete.
pub async fn run_chat_turn(turn: ChatTurn<'_>) -> Result<UnattendedTurnOutcome, String> {
    run_chat_turn_inner(turn, None).await
}

/// [`run_chat_turn`] with an injected masked [`hermes_tools::VaultPrompt`]
/// surface for interactive chat turns (Plan 08 G2g). Keeps [`ChatTurn`]
/// unchanged for headless/messaging callers, which remain on `NoVaultPrompt`.
pub async fn run_chat_turn_with_vault_prompt(
    turn: ChatTurn<'_>,
    vault_prompt: Arc<dyn hermes_tools::VaultPrompt>,
) -> Result<UnattendedTurnOutcome, String> {
    run_chat_turn_inner(turn, Some(vault_prompt)).await
}

async fn run_chat_turn_inner(
    turn: ChatTurn<'_>,
    vault_prompt: Option<Arc<dyn hermes_tools::VaultPrompt>>,
) -> Result<UnattendedTurnOutcome, String> {
    if turn.home.as_os_str().is_empty() {
        return Err("chat turn home must not be empty".to_owned());
    }
    if turn.profile.trim().is_empty() {
        return Err("chat turn profile must not be empty".to_owned());
    }
    let source = turn.source.trim();
    if source.is_empty() || source.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("chat turn source must be a non-empty token".to_owned());
    }
    let session = turn.session.trim();
    if session.is_empty() || session.chars().any(|c| c.is_control()) {
        return Err("chat turn session must not be empty".to_owned());
    }
    if !turn.preferences.is_null() && !turn.preferences.is_object() {
        return Err("chat turn preferences must be a JSON object".to_owned());
    }
    if let Some(chat_speech) = &turn.speech {
        let platform = chat_speech.platform.trim();
        if platform.is_empty()
            || platform
                .chars()
                .any(|c| c.is_whitespace() || c.is_control())
        {
            return Err("chat turn speech platform must be a non-empty token".to_owned());
        }
    }
    run_common_turn(CommonTurn {
        profile_home: turn.home,
        profile_name: turn.profile,
        python_root: turn.python_root,
        secrets: turn.secrets,
        skills_roots: turn.skills,
        session_id: session,
        prompt: turn.prompt,
        source,
        shared_store: turn.store,
        cancel: turn.cancel,
        kanban: KanbanToolGrant::Orchestrator,
        base_dir: None,
        reasoning_effort: None,
        model_override: turn.model,
        images: turn.images,
        observer: Some(turn.observer),
        steer: Some(turn.steer),
        chat_gate: Some(turn.gate),
        preferences: Some(turn.preferences),
        desktop: None,
        discord_origin: turn.discord_origin,
        speech: turn.speech,
        vault_prompt,
    })
    .await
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
    .and_then(|outcome| outcome.require_completed_text())
}

/// Run one real unattended turn under any session `source`
/// (`cron`, `kanban`, `goal`, `loop`, …) and return its typed
/// outcome (completion flag plus per-tool evidence). Identical
/// pipeline to [`run_cron_turn`]; the source only stamps the
/// seeded session row. Opens the profile's own `state.db`
/// holder for the turn.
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
    run_unattended_turn_cancellable(
        profile_home,
        profile_name,
        python_root,
        secrets,
        skills_roots,
        session_id,
        prompt,
        source,
        crate::CancellationToken::new(),
    )
    .await
}

/// [`run_unattended_turn`] with a cooperative cancellation
/// token: the agent loop checks it at every iteration boundary
/// and the deny-prompt gate checks it at every dispatch, so
/// cancelling settles the turn interrupted promptly (the
/// returned outcome reports `completed: false`) instead of
/// letting tools keep executing for an owner that is gone
/// (lost lease, shutting-down driver). A never-cancelled token
/// is indistinguishable from [`run_unattended_turn`].
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn_cancellable(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
    cancel: crate::CancellationToken,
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
        cancel,
        None,
    )
    .await
}

/// [`run_unattended_turn_cancellable`] plus a dispatcher worker
/// grant for the turn's kanban tools (daemon kanban-driver worker
/// turns only; see [`KanbanWorkerIdentityResolver`]). `None` is
/// exactly [`run_unattended_turn_cancellable`].
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn_cancellable_with_kanban_identity(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
    cancel: crate::CancellationToken,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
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
        cancel,
        kanban_identity,
    )
    .await
}

/// Card-level turn settings a kanban card may carry (upstream
/// per-task `model_override`, `provider_override` and
/// `reasoning_effort`). The daemon driver reads them once, when it
/// admits a claimed run, and hands the frozen copy to
/// [`run_unattended_turn_bound_to_kanban`]: a card edited while the
/// turn runs never changes that turn's model or provider. Blank
/// fields abstain; the model never supplies any of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KanbanTurnOverrides {
    pub model: Option<String>,
    pub provider: Option<String>,
    pub reasoning_effort: Option<String>,
}

/// One bound kanban turn's resolved model settings: the chat
/// model, the profile-scoped secrets (provider-pinned when the card
/// names a provider) and the validated reasoning effort.
struct KanbanTurnSettings {
    model: String,
    secrets: ProfileSecrets,
    reasoning_effort: Option<String>,
}

/// Trimmed, non-blank override value; a control character marks a
/// malformed stored value and is refused, never forwarded.
fn kanban_override_field<'a>(
    field: &'static str,
    value: Option<&'a str>,
) -> Result<Option<&'a str>, String> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if value.chars().any(char::is_control) {
        return Err(format!(
            "kanban task {field} override is malformed (control character)"
        ));
    }
    Ok(Some(value))
}

/// Resolve a bound kanban turn's settings from the assignee
/// profile: [`resolve_chat_model`] first, then the card's explicit
/// fields on top. An explicit provider is validated through the
/// chat routing ([`chat_wire_for_at`], the precedence
/// [`chat_wire_for`] and the transport share) and pinned on a copy
/// of the profile's own secrets, so credentials stay this profile's.
/// Error text names fields and provider names only, never values
/// read from secrets.
fn resolve_kanban_turn_settings(
    profile_home: &Path,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    overrides: Option<&KanbanTurnOverrides>,
) -> Result<KanbanTurnSettings, String> {
    let empty = KanbanTurnOverrides::default();
    let overrides = overrides.unwrap_or(&empty);
    let model = match kanban_override_field("model", overrides.model.as_deref())? {
        Some(model) => model.to_owned(),
        None => resolve_chat_model(profile_home, python_root, secrets),
    };
    let secrets = match kanban_override_field("provider", overrides.provider.as_deref())? {
        Some(provider) => {
            chat_wire_for_at(Some(provider), None, &model)
                .map_err(|e| format!("kanban task provider override refused: {e}"))?;
            secrets.clone().with_provider_pin(Some(provider))
        }
        None => secrets.clone(),
    };
    let reasoning_effort = match kanban_override_field(
        "reasoning_effort",
        overrides.reasoning_effort.as_deref(),
    )? {
        Some(effort) => {
            let word = effort.to_ascii_lowercase();
            if !VALID_REASONING_EFFORTS.contains(&word.as_str()) {
                return Err(format!(
                    "kanban task reasoning_effort override '{word}' is not one of {VALID_REASONING_EFFORTS:?}"
                ));
            }
            Some(word)
        }
        None => None,
    };
    Ok(KanbanTurnSettings {
        model,
        secrets,
        reasoning_effort,
    })
}

/// Configuration preflight for one bound kanban turn: resolve the
/// settings exactly as [`run_unattended_turn_bound_to_kanban`] will
/// and build its transport, touching no board and calling no
/// provider. An `Err` is an unresolved configuration (unknown
/// provider, invalid effort, missing key) that the driver books as
/// its typed infrastructure refusal instead of starting a turn.
pub fn kanban_turn_preflight(
    profile_home: &Path,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    overrides: Option<&KanbanTurnOverrides>,
) -> Result<(), String> {
    let settings = resolve_kanban_turn_settings(profile_home, python_root, secrets, overrides)?;
    make_transport(&settings.model, profile_home, &settings.secrets).map(|_| ())
}

/// A dispatcher-spawned kanban worker turn bound to a trusted board
/// grant. The first nine parameters and the result are exactly
/// [`run_unattended_turn_cancellable_with_kanban_identity`]'s;
/// `profile_home` is the selected assignee profile, whose config and
/// secrets build the transport. Then:
///
/// - `board`: the grant the daemon built from a checked board
///   reference. Every `kanban_*` tool reads and writes its database
///   and attachment root (`register_kanban_tools_for_worker_board`),
///   which stay separate from the assignee home; a stale or
///   malformed grant refuses the turn before any provider call.
/// - `identity`: the claimed run's dispatcher grant. It travels
///   through the tool registry, never through prompt text.
/// - `workspace`: the registry's working directory for terminal,
///   file and `execute_code` tools when it names a directory;
///   `None` keeps the process cwd.
/// - `overrides`: the card settings captured at admission (see
///   [`KanbanTurnOverrides`]); `None` uses the profile's own.
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn_bound_to_kanban(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
    cancel: crate::CancellationToken,
    board: &hermes_tools::KanbanWorkerBoard,
    identity: KanbanWorkerIdentityResolver,
    workspace: Option<&Path>,
    overrides: Option<&KanbanTurnOverrides>,
) -> Result<UnattendedTurnOutcome, String> {
    let settings = resolve_kanban_turn_settings(profile_home, python_root, secrets, overrides)?;
    run_common_turn(CommonTurn {
        profile_home,
        profile_name,
        python_root,
        secrets: &settings.secrets,
        skills_roots,
        session_id,
        prompt,
        source,
        shared_store: None,
        cancel,
        kanban: KanbanToolGrant::BoundWorker { board, identity },
        base_dir: workspace,
        reasoning_effort: settings.reasoning_effort.as_deref(),
        model_override: Some(&settings.model),
        images: &[],
        observer: None,
        steer: None,
        chat_gate: None,
        preferences: None,
        desktop: None,
        discord_origin: None,
        speech: None,
        vault_prompt: None,
    })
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
        crate::CancellationToken::new(),
        None,
    )
    .await
}

/// [`run_unattended_turn_with_store`] with a caller-owned
/// cancellation token (09-G9): per-job cancellation for TUI
/// background prompts without changing the token behavior cron
/// and goal callers rely on.
#[allow(clippy::too_many_arguments)]
pub async fn run_unattended_turn_with_store_and_cancel(
    profile_home: &Path,
    profile_name: &str,
    python_root: Option<&Path>,
    secrets: &ProfileSecrets,
    skills_roots: &[PathBuf],
    session_id: &str,
    prompt: &str,
    source: &str,
    store: Arc<hermes_store::StoreHolder>,
    cancel: crate::CancellationToken,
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
        cancel,
        None,
    )
    .await
}

/// Refuse a shared holder opened for any database other than
/// `profile_home/state.db` (canonical comparison when both paths
/// resolve, lexical otherwise).
///
/// A caller that keeps a holder for [`ChatTurn::store`] checks it here
/// before it hands it out; every runner checks it again before use.
pub fn ensure_shared_holder_matches(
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
    cancel: crate::CancellationToken,
    kanban_identity: Option<KanbanWorkerIdentityResolver>,
) -> Result<UnattendedTurnOutcome, String> {
    // Unattended wrappers forward no interactive options: no
    // model override, image, observer, steer inbox, chat gate,
    // or preferences reach the shared runner.
    run_common_turn(CommonTurn {
        profile_home,
        profile_name,
        python_root,
        secrets,
        skills_roots,
        session_id,
        prompt,
        source,
        shared_store,
        cancel,
        kanban: match kanban_identity {
            Some(identity) => KanbanToolGrant::Worker(identity),
            None => KanbanToolGrant::Orchestrator,
        },
        base_dir: None,
        reasoning_effort: None,
        model_override: None,
        images: &[],
        observer: None,
        steer: None,
        chat_gate: None,
        preferences: None,
        // Deny-by-default: no unattended entry (cron, goals,
        // kanban, PTY, plain gateway peers) ever receives a
        // desktop hook.
        desktop: None,
        discord_origin: None,
        speech: None,
        vault_prompt: None,
    })
    .await
}

/// Session source stamped on desktop turns: the same surface as
/// the TUI gateway's plain turns, so history and usage group the
/// desktop window with the gateway that served it.
pub const DESKTOP_TURN_SOURCE: &str = "tui_gateway";

/// Per-turn desktop wiring a gateway server supplies for one
/// authenticated desktop window. It is the only way desktop tools
/// (computer use, the desktop UI suite) reach a turn's registry,
/// and the only way the turn's live events reach that window.
///
/// `install` runs once per turn, on the turn's own fresh core
/// registry, before the deny-prompt gate wraps it: the hook never
/// keeps the registry, so raw registry access stays inside this
/// call. An `Err` refuses the turn before any model call. The
/// unattended gate still applies to every tool the hook adds and
/// to the core terminal, file and `execute_code` tools.
pub trait DesktopTurnSetup: Send + Sync {
    fn install(&self, registry: &HermesToolRegistry) -> Result<(), String>;
    fn observer(&self) -> Arc<dyn crate::TurnObserver>;
    /// Optional session-owned process registry used when registering
    /// `terminal` and `process_manage` for this desktop turn, so
    /// tracked background processes outlive individual prompts on
    /// the long-lived gateway runtime. Default `None` keeps a fresh
    /// per-turn registry.
    fn process_registry(&self) -> Option<Arc<hermes_tools::ProcessRegistry>> {
        None
    }
    /// Optional masked vault prompt surface for this desktop turn
    /// (Plan 08 G2g). Default `None` keeps `NoVaultPrompt` so
    /// unattended turns and legacy desktop hooks stay fail-closed.
    fn vault_prompt(&self) -> Option<Arc<dyn hermes_tools::VaultPrompt>> {
        None
    }
}

/// One desktop turn: the gateway's profile, session and prompt
/// plus the server-provided [`DesktopTurnSetup`]. There is no
/// constructor without a setup — a turn without a hook is an
/// unattended turn and goes through [`run_unattended_turn`].
pub struct DesktopTurn<'a> {
    pub home: &'a Path,
    pub profile: &'a str,
    pub python_root: Option<&'a Path>,
    pub secrets: &'a ProfileSecrets,
    pub skills: &'a [PathBuf],
    pub session: &'a str,
    pub prompt: &'a str,
    pub cancel: crate::CancellationToken,
    pub setup: Arc<dyn DesktopTurnSetup>,
}

/// Run one desktop window's turn through the shared runner. The
/// pipeline (emergency stop, model, transport, store, core
/// registry, deny-prompt gate, agent config) is exactly the
/// unattended one; the setup adds its tools to the core registry
/// and supplies the turn observer. Ask-class tool calls still
/// deny as unattended — desktop tools carry their own approval
/// through the window that owns the session.
pub async fn run_desktop_turn(turn: DesktopTurn<'_>) -> Result<UnattendedTurnOutcome, String> {
    if turn.home.as_os_str().is_empty() {
        return Err("desktop turn home must not be empty".to_owned());
    }
    if turn.profile.trim().is_empty() {
        return Err("desktop turn profile must not be empty".to_owned());
    }
    let session = turn.session.trim();
    if session.is_empty() || session.chars().any(|c| c.is_control()) {
        return Err("desktop turn session must not be empty".to_owned());
    }
    let observer = turn.setup.observer();
    run_common_turn(CommonTurn {
        profile_home: turn.home,
        profile_name: turn.profile,
        python_root: turn.python_root,
        secrets: turn.secrets,
        skills_roots: turn.skills,
        session_id: session,
        prompt: turn.prompt,
        source: DESKTOP_TURN_SOURCE,
        shared_store: None,
        cancel: turn.cancel,
        kanban: KanbanToolGrant::Orchestrator,
        base_dir: None,
        reasoning_effort: None,
        model_override: None,
        images: &[],
        observer: Some(observer),
        steer: None,
        chat_gate: None,
        preferences: None,
        desktop: Some(turn.setup),
        discord_origin: None,
        speech: None,
        vault_prompt: None,
    })
    .await
}

/// Live chat-turn holders by profile `state.db` path. `Weak`
/// entries only: the registry never keeps a holder (or its
/// writer lock) alive past the last running turn.
static LIVE_CHAT_HOLDERS: std::sync::OnceLock<
    std::sync::Mutex<
        std::collections::HashMap<PathBuf, std::sync::Weak<hermes_store::StoreHolder>>,
    >,
> = std::sync::OnceLock::new();

/// Take the profile's already-open chat holder while any chat
/// turn of that profile is live in this process, else open it.
/// Concurrent chats therefore never contend on the exclusive
/// writer lock, and the holder (hence the lock) is released the
/// moment the last live turn drops it, so cron ticks and other
/// processes never find an idle handle. The map lock is held
/// across the open so two first turns cannot both open.
fn shared_live_chat_holder(profile_home: &Path) -> Result<Arc<hermes_store::StoreHolder>, String> {
    let db_path = profile_home.join("state.db");
    let key = profile_home
        .canonicalize()
        .map(|home| home.join("state.db"))
        .unwrap_or_else(|_| db_path.clone());
    let registry = LIVE_CHAT_HOLDERS.get_or_init(Default::default);
    let mut live = registry
        .lock()
        .map_err(|_| "chat holder registry is poisoned".to_owned())?;
    live.retain(|_, holder| holder.strong_count() > 0);
    if let Some(holder) = live.get(&key).and_then(std::sync::Weak::upgrade) {
        return Ok(holder);
    }
    let holder =
        Arc::new(hermes_store::StoreHolder::open_own_db(&db_path).map_err(|e| e.to_string())?);
    live.insert(key, Arc::downgrade(&holder));
    Ok(holder)
}

/// One turn through the shared runner: the unattended
/// pipeline plus the interactive options only `run_chat_turn`
/// supplies (`None`/`&[]` on every unattended path).
struct CommonTurn<'a> {
    profile_home: &'a Path,
    profile_name: &'a str,
    python_root: Option<&'a Path>,
    secrets: &'a ProfileSecrets,
    skills_roots: &'a [PathBuf],
    session_id: &'a str,
    prompt: &'a str,
    source: &'a str,
    shared_store: Option<Arc<hermes_store::StoreHolder>>,
    cancel: crate::CancellationToken,
    /// How the turn's kanban tools are registered.
    kanban: KanbanToolGrant<'a>,
    /// Registry working directory (`None`: the process cwd).
    base_dir: Option<&'a Path>,
    /// Validated explicit reasoning effort for this turn; wins
    /// over preferences and the profile config when `Some`.
    reasoning_effort: Option<&'a str>,
    model_override: Option<&'a str>,
    images: &'a [PathBuf],
    observer: Option<Arc<dyn crate::TurnObserver>>,
    steer: Option<Arc<crate::SteerInbox>>,
    chat_gate: Option<Arc<dyn ChatGate>>,
    preferences: Option<&'a serde_json::Value>,
    /// Server-provided desktop hook; `Some` only from
    /// [`run_desktop_turn`].
    desktop: Option<Arc<dyn DesktopTurnSetup>>,
    /// Admitted Discord origin (T3); `Some` only on chat turns
    /// carrying one. Unattended turns never set this.
    discord_origin: Option<DiscordOrigin>,
    /// Trusted chat speech destination (plan 07 S14a); `Some`
    /// only on chat turns carrying one.
    speech: Option<speech::ChatSpeech>,
    /// Optional masked vault prompt surface (Plan 08 G2g); `None`
    /// keeps `NoVaultPrompt` (headless/unattended).
    vault_prompt: Option<Arc<dyn hermes_tools::VaultPrompt>>,
}

async fn run_common_turn(req: CommonTurn<'_>) -> Result<UnattendedTurnOutcome, String> {
    let CommonTurn {
        profile_home,
        profile_name,
        python_root,
        secrets,
        skills_roots,
        session_id,
        prompt,
        source,
        shared_store,
        cancel,
        kanban,
        base_dir,
        reasoning_effort,
        model_override,
        images,
        observer,
        steer,
        chat_gate,
        preferences,
        desktop,
        discord_origin,
        speech,
        vault_prompt,
    } = req;
    // Emergency stop first, before transport or any database is
    // touched (shared sentinel semantics with the CLI): an
    // engaged ESTOP refuses the turn honestly and the caller
    // settles the attempt failed; nothing runs, nothing changes.
    if crate::policy::estop_is_engaged(profile_home) {
        return Err(crate::policy::estop_paused_notice(profile_home));
    }
    // A caller-shared holder is validated before any model,
    // transport, or session work: a holder open on another
    // database must never receive this profile's transcript, and
    // the refusal must not depend on credentials being present.
    // The holder stays caller-owned and is released when the
    // caller drops it.
    if let Some(store) = &shared_store {
        ensure_shared_holder_matches(store, profile_home)?;
    }
    // The explicit chat model is selected before transport,
    // registry, session seed, and agent config are built, so
    // every one of them sees the same model. A blank explicit
    // value abstains, then resolution decides.
    let model = match model_override.map(str::trim).filter(|m| !m.is_empty()) {
        Some(m) => m.to_owned(),
        None => resolve_chat_model(profile_home, python_root, secrets),
    };
    let transport = make_transport(&model, profile_home, secrets)?;
    let transport = match preferences.and_then(|chat| {
        let config = profile_config_value_with_secrets_at(profile_home, secrets);
        let prompt = chat_personality(&config.unwrap_or_default(), chat)?.prompt();
        (!prompt.is_empty()).then_some(prompt)
    }) {
        Some(instructions) => Arc::new(InstructedTransport {
            inner: transport,
            instructions,
        }),
        None => transport,
    };
    // Model/transport resolve before any database is touched
    // (missing-key refusal opens nothing); only then take the
    // shared holder or open the profile's own.
    let store = match shared_store {
        Some(store) => store,
        // Chat turns of one profile share the live holder: the
        // exclusive opener would make a second concurrent chat
        // wait out the writer-lock patience and fail. The
        // registry holds only a `Weak`, so the handle drops with
        // the last live turn and is never held idle. Unattended
        // turns keep their own per-turn holder, unchanged.
        None if chat_gate.is_some() => shared_live_chat_holder(profile_home)?,
        None => Arc::new(
            hermes_store::StoreHolder::open_own_db(&profile_home.join("state.db"))
                .map_err(|e| e.to_string())?,
        ),
    };
    // The turn model resolved above (with `python_root`) is the
    // same model `make_transport` just built the turn transport
    // with; thread it into the registry so the vision tool's
    // main-model fallback cannot diverge from it.
    let process_registry = desktop.as_ref().and_then(|setup| setup.process_registry());
    let vault_prompt =
        vault_prompt.or_else(|| desktop.as_ref().and_then(|setup| setup.vault_prompt()));
    let (core, mcp_host) = build_core_tool_registry_with_grant_and_surfaces(
        skills_roots,
        profile_home,
        Some(secrets),
        kanban,
        Some(&model),
        base_dir,
        speech.as_ref(),
        process_registry,
        vault_prompt,
    )?;
    // Desktop tools enter only through the server's hook, on this
    // turn's own registry, before the gate wraps it.
    if let Some(desktop) = &desktop {
        desktop.install(&core)?;
    }
    // T3: Discord chat tools register only for an admitted origin,
    // with this turn's profile token and config, after the
    // capability probe. Anything unadmitted hides the tools without
    // failing the turn — ordinary messaging stays usable.
    let discord_context = admit_and_register_chat_tools(
        discord_origin.as_ref(),
        &profile_config_value_with_secrets_at(profile_home, secrets).unwrap_or_default(),
        secrets.get(discord_tools::DISCORD_BOT_TOKEN_ENV),
        &core,
    )
    .await;
    let tool_names: Vec<String> = core.list().iter().map(|s| s.name.clone()).collect();
    let gate_registry = DenyPromptRegistry::new_with_secrets(
        core.clone(),
        profile_home.to_path_buf(),
        core.base_dir().to_path_buf(),
        secrets,
    )
    .with_cancel_token(cancel.clone());
    // The chat gate is installed only when the caller supplied
    // one (chat turns); unattended turns keep `None`.
    let chat_gate_for_mcp = chat_gate.clone();
    let gate_registry = match chat_gate {
        Some(chat_gate) => gate_registry.with_chat_gate(chat_gate),
        None => gate_registry,
    };
    // The admitted Discord scope rides the registry only when
    // tools registered for it; the dispatch gate denies both
    // Discord names without one.
    let gate_registry = match discord_context {
        Some(context) => gate_registry.with_discord_context(context),
        None => gate_registry,
    };
    // D7c: capture this turn's MCP surfaces before any RPC
    // dispatch — cancellation, the runtime, the chat gate as
    // the consent surface (agent-crate turns carry no clarify
    // form surface, so elicitation takes upstream's consent
    // fallback), and the aux sampling route for this profile.
    let gate_registry = if let Some(host) = &mcp_host {
        let consent_prompt: Option<Arc<dyn hermes_security::ApprovalPrompt>> =
            chat_gate_for_mcp.as_ref().map(|gate| {
                Arc::new(mcp_requests::ChatGateConsentPrompt::new(gate.clone()))
                    as Arc<dyn hermes_security::ApprovalPrompt>
            });
        let binding = turn_mcp_binding(
            cancel.clone(),
            consent_prompt,
            profile_home,
            secrets,
            Some(model.clone()),
        );
        gate_registry.with_mcp_host(host.clone(), binding)
    } else {
        gate_registry
    };
    let gate = Arc::new(gate_registry);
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
    let mut config = turn_agent_config(
        profile_home,
        secrets,
        &model,
        source,
        reasoning_effort,
        preferences,
    );
    if desktop.is_some() {
        config.supports_tool_result_images =
            chat_tool_result_images_supported(&model, profile_home, secrets);
    }
    let mut agent = crate::Agent::new(transport, store.clone(), registry, config)
        .with_usage_store(store)
        .with_cancel_token(cancel);
    if let Some(observer) = observer {
        agent = agent.with_observer(observer);
    }
    if let Some(steer) = steer {
        agent = agent.with_steer_inbox(steer);
    }
    // Hosted connector tools (plan 08 C4): with a live profile
    // gateway grant, search/describe discover remote tools into
    // this turn's concrete registry and execute them through the
    // gate wrapper above. The data-use policy fails closed: no
    // Rust provider projection asserts connector requirements
    // yet, so any result naming one withholds its payload.
    if connectors_enabled_at(profile_home) {
        let http: Arc<dyn hermes_media::HttpTransport> =
            Arc::new(hermes_media::ReqwestTransport::new());
        if let Some(gateway) = connector_gateway_grant(secrets, http) {
            // C4b staging (see the builder site): turn
            // workspace confinement plus the profile connector
            // downloads folder; system DNS resolution (`None`)
            // is this site's existing outbound default.
            gateway.set_file_staging(
                base_dir
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| core.base_dir().to_path_buf()),
                profile_home.join("downloads").join("connectors"),
                None,
            );
            let policy: crate::agent::ConnectorDataUsePolicyFn = Arc::new(|_| false);
            agent = agent.with_connectors(
                gateway,
                connector_scope_at(profile_home, Some(secrets)),
                policy,
                core.clone(),
            );
        }
    }
    let result = agent
        .run_conversation_with_images(
            &hermes_contracts::SessionId::new(session_id.to_owned()),
            prompt,
            images,
        )
        .await
        .map_err(|e| e.to_string())?;
    // A failed turn carries its error detail in `final_response`
    // — surface it as Err so the caller settles the attempt
    // failed instead of delivering error text. When every tool
    // call was gate-refused, no work was done either (upstream
    // `refused_turn_error` parity). Interrupted/incomplete turns
    // instead return their typed outcome (`completed: false`)
    // so completion-protocol callers can book honestly from the
    // evidence; text-delivering callers refuse them via
    // `require_completed_text`. A chat is different: there a person
    // refused the call, and the model's answer to that is the answer
    // (upstream applies the verdict to scheduled turns only).
    if gate.chat_gate().is_none()
        && let Some(error) = gate.all_refused_error()
    {
        return Err(error);
    }
    if result.failed {
        return Err(result
            .final_response
            .clone()
            .unwrap_or_else(|| format!("turn failed: {}", result.turn_exit_reason)));
    }
    Ok(UnattendedTurnOutcome::from_turn_result(
        &result,
        gate.evidence(),
        gate.attempted(),
        gate.blocked(),
    ))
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

    #[tokio::test]
    async fn deny_gate_denies_relative_terminal_write_via_workdir_into_locked_skill() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let skill_dir = home.join("skills").join("alpha");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: alpha\ndescription: test skill\n---\nbody\n",
        )
        .unwrap();
        let victim = skill_dir.join("notes.txt");
        std::fs::write(&victim, "keep me").unwrap();
        let ledger_path = home.join("skills").join(".usage.json");
        let mut ledger = hermes_skills::UsageLedger::load(&ledger_path).unwrap();
        ledger.set_locked("alpha", true).unwrap();
        drop(ledger);
        let (gate, seen) = gated_at(home);
        // Relative write judged from the base dir would miss the
        // lock; the call's workdir lands it inside the locked
        // skill, where the executor would run it. Deny.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": "rm notes.txt", "workdir": "skills/alpha"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(out["content"].as_str().unwrap().contains("locked"), "{out}");
        assert!(seen.lock().unwrap().is_empty(), "workdir escape never ran");
        assert!(victim.exists(), "locked file untouched");
        // The same relative write without the workdir (base cwd,
        // outside the lock) still dispatches to the inner registry.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": "cp notes.md copy.md"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], "terminal", "{out}");
    }

    #[tokio::test]
    async fn deny_gate_allowlist_never_admits_dangerous_unattended() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "command_allowlist:\n  - 'rm -rf build/'\n",
        )
        .unwrap();
        let (gate, seen) = gated_at(dir.path());
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": "rm -rf build/"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(
            seen.lock().unwrap().is_empty(),
            "allowlisted Dangerous must still deny unattended"
        );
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
    fn core_registry_registers_manage_connections_with_profile_grant() {
        // Enabled config (the default shape) plus the secret view's
        // explicit gateway token registers the hosted tool.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "tools:\n  connectors:\n    enabled: true\n",
        )
        .expect("write config");
        let env = ProcessEnvSnapshot::from_vars([("TOOL_GATEWAY_USER_TOKEN", "test-nous-token")]);
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let registry =
            build_core_tool_registry(&[], dir.path(), Some(&secrets)).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            names.contains(&"manage_connections".to_owned()),
            "{names:?}"
        );
    }

    #[test]
    fn core_registry_manage_connections_gating_disabled_and_tokenless() {
        // `tools.connectors.enabled: false` disables the tool even
        // with a token present.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "tools:\n  connectors:\n    enabled: false\n",
        )
        .expect("write config");
        let env = ProcessEnvSnapshot::from_vars([("TOOL_GATEWAY_USER_TOKEN", "test-nous-token")]);
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let registry =
            build_core_tool_registry(&[], dir.path(), Some(&secrets)).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            !names.contains(&"manage_connections".to_owned()),
            "{names:?}"
        );

        // No token in the secret view: no hosted grant, but the
        // C5 local MCP backend is allowed independently of one,
        // so the tool still registers (hosted actions refuse per
        // call; see `mcp_connections` tests).
        let dir = tempfile::tempdir().expect("tempdir");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let registry =
            build_core_tool_registry(&[], dir.path(), Some(&secrets)).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            names.contains(&"manage_connections".to_owned()),
            "{names:?}"
        );
    }

    #[test]
    fn core_registry_builds_with_skill_view() {
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = build_core_tool_registry(&[], dir.path(), None).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&"skill_view".to_owned()), "{names:?}");
        assert!(names.contains(&"skills_list".to_owned()), "{names:?}");
        assert!(names.contains(&"skill_manage".to_owned()), "{names:?}");
        assert!(!names.is_empty());
    }

    #[test]
    fn core_registry_registers_scoped_speech_schema() {
        // Plan 07 S13: with ElevenLabs configured and a profile key
        // present, the core registry lists `text_to_speech` with the
        // ElevenLabs `find_voices` schema. Registration alone must
        // not dispatch (no I/O before dispatch); the lazy resolver
        // and its no-I/O-before-dispatch property are proven in the
        // speech tests (`tts_config_resolves_in_the_turn_profile`).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "tts:\n  provider: elevenlabs\n",
        )
        .expect("write config");
        std::fs::write(
            dir.path().join(".env"),
            "ELEVENLABS_API_KEY=fake-elevenlabs-key\n",
        )
        .expect("write env");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let registry = build_core_tool_registry_with_kanban_identity_and_model_and_base_dir(
            &[],
            dir.path(),
            Some(&secrets),
            None,
            None,
            None,
        )
        .expect("registry builds");
        let spec = registry
            .list()
            .into_iter()
            .find(|spec| spec.name == "text_to_speech")
            .expect("core registry registers text_to_speech");
        assert!(
            spec.parameters["properties"].get("find_voices").is_some(),
            "ElevenLabs schema advertises find_voices: {spec:?}"
        );
        assert_eq!(spec.parameters["required"], serde_json::json!([]));
        // The profile key never reaches the registered definition.
        let rendered = serde_json::to_string(&spec.parameters).expect("spec renders");
        assert!(
            !rendered.contains("fake-elevenlabs-key"),
            "profile key must not appear in the tool definition"
        );
    }

    #[tokio::test]
    async fn core_registry_base_dir_channels_terminal_pwd_under_stamped_cwd() {
        // Phase-2 cwd channel: a continued delegate child is
        // built with its stamped spawn cwd as the registry base
        // dir, so terminal calls run there, not in the process
        // cwd. A missing dir falls back to the process cwd.
        let home = tempfile::tempdir().expect("home tempdir");
        let stamped_dir = tempfile::tempdir().expect("stamped cwd tempdir");
        let stamped = stamped_dir.path().to_path_buf();
        let registry = build_core_tool_registry_with_kanban_identity_and_model_and_base_dir(
            &[],
            home.path(),
            None,
            None,
            None,
            Some(&stamped),
        )
        .expect("registry builds");
        assert_eq!(registry.base_dir(), stamped.as_path());
        let out = registry
            .dispatch(call("terminal", serde_json::json!({"command": "pwd"})))
            .await
            .expect("dispatch pwd");
        let canonical = std::fs::canonicalize(&stamped)
            .expect("canonical stamped")
            .to_string_lossy()
            .into_owned();
        let rendered = out.to_string();
        assert!(
            rendered.contains(&canonical),
            "terminal pwd must run under the stamped cwd {canonical}: {out}"
        );
        // Missing stamped dir: honest fallback to process cwd.
        let missing = stamped.join("no-such-subdir");
        let fallback = build_core_tool_registry_with_kanban_identity_and_model_and_base_dir(
            &[],
            home.path(),
            None,
            None,
            None,
            Some(&missing),
        )
        .expect("fallback registry builds");
        assert_eq!(
            fallback.base_dir(),
            std::env::current_dir().expect("process cwd").as_path()
        );
    }

    #[tokio::test]
    async fn core_registry_kanban_identity_scopes_task_default() {
        // Worker-identity wiring (B6-9 task 5): with a dispatcher
        // grant resolver, kanban tools default to the worker's own
        // task; without one (unattended default) the same call is
        // the named task_id-required refusal.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let now = hermes_kanban::now_unix();
        let (tid, run_id, claim_lock) = {
            let db = hermes_kanban::KanbanDb::open(&home.join("kanban.db")).expect("open board");
            let task = db
                .create_task(
                    &hermes_kanban::CreateTask {
                        title: "Owned task".to_owned(),
                        ..Default::default()
                    },
                    now,
                )
                .expect("create");
            let claim = db
                .claim_task(&task.id, Some("lock-1"), 900, None, now)
                .expect("claim")
                .expect("claimed");
            (task.id, claim.run_id, claim.claim_lock)
        };
        let identity = hermes_kanban::KanbanWorkerIdentity {
            task_id: tid.clone(),
            run_id: Some(run_id),
            claim_lock: Some(claim_lock),
        };
        let resolver: KanbanWorkerIdentityResolver = Arc::new(move || Some(identity.clone()));
        let registry =
            build_core_tool_registry_with_kanban_identity(&[], home, None, Some(resolver))
                .expect("registry builds");
        let call = ToolCall {
            name: "kanban_heartbeat".to_owned(),
            arguments: serde_json::json!({}),
        };
        let out = registry.dispatch(call).await.expect("dispatch");
        let text = serde_json::to_string(&out).expect("serialize");
        assert!(
            text.contains(&tid),
            "heartbeat defaults to grant task: {text}"
        );

        let plain = build_core_tool_registry(&[], home, None).expect("registry builds");
        let out = plain
            .dispatch(ToolCall {
                name: "kanban_heartbeat".to_owned(),
                arguments: serde_json::json!({}),
            })
            .await
            .expect("dispatch");
        let text = serde_json::to_string(&out).expect("serialize");
        assert!(
            text.contains("task_id is required"),
            "no-grant heartbeat refuses by name: {text}"
        );
    }

    #[tokio::test]
    async fn production_worker_bound_registry_uses_named_board() {
        // K26b: a production worker turn is bound to the board grant
        // the driver checked, never to the assignee profile's own
        // default board; credentials come from the assignee profile.
        let root = tempfile::tempdir().expect("tempdir");
        let home = root.path().join("profiles").join("assignee");
        std::fs::create_dir_all(&home).expect("assignee home");
        let now = hermes_kanban::now_unix();
        let make_task = |db_path: &Path, title: &str| -> String {
            let db = hermes_kanban::KanbanDb::open(db_path).expect("open board");
            db.create_task(
                &hermes_kanban::CreateTask {
                    title: title.to_owned(),
                    ..Default::default()
                },
                now,
            )
            .expect("create")
            .id
        };
        // Store 1: the assignee profile's own default board.
        let default_tid = make_task(&home.join("kanban.db"), "Default card");
        // Store 2: the owner's named board the driver granted.
        let board_dir = root
            .path()
            .join("owner")
            .join("kanban")
            .join("boards")
            .join("ops");
        std::fs::create_dir_all(&board_dir).expect("board dir");
        let ops_db = board_dir.join("kanban.db");
        let ops_tid = make_task(&ops_db, "Ops card");
        let (run_id, claim_lock) = {
            let db = hermes_kanban::KanbanDb::open_existing(&ops_db).expect("open ops");
            let claim = db
                .claim_task(&ops_tid, Some("ops-lock"), 900, None, now)
                .expect("claim")
                .expect("claimed");
            (claim.run_id, claim.claim_lock)
        };
        let board = hermes_tools::KanbanWorkerBoard {
            slug: "ops".to_owned(),
            db_path: ops_db.clone(),
            attachments_root: board_dir.join("attachments"),
        };
        let identity = hermes_kanban::KanbanWorkerIdentity {
            task_id: ops_tid.clone(),
            run_id: Some(run_id),
            claim_lock: Some(claim_lock),
        };
        let resolver: KanbanWorkerIdentityResolver = Arc::new(move || Some(identity.clone()));

        // Registry level: the bound registry reads the named board.
        let (registry, _mcp_host) = build_core_tool_registry_with_grant(
            &[],
            &home,
            None,
            KanbanToolGrant::BoundWorker {
                board: &board,
                identity: resolver.clone(),
            },
            None,
            None,
        )
        .expect("bound registry builds");
        let dispatch_text = |name: &str, arguments: serde_json::Value| {
            let registry = registry.clone();
            let call = ToolCall {
                name: name.to_owned(),
                arguments,
            };
            async move {
                let out = registry.dispatch(call).await.expect("dispatch");
                serde_json::to_string(&out).expect("serialize")
            }
        };
        let shown = dispatch_text("kanban_show", serde_json::json!({})).await;
        assert!(
            shown.contains(&ops_tid) && shown.contains("Ops card"),
            "{shown}"
        );
        let beat = dispatch_text("kanban_heartbeat", serde_json::json!({"board": "ops"})).await;
        assert!(beat.contains(&ops_tid), "{beat}");
        // Cross-board: a card of the assignee's default board is
        // unreachable, and an explicit other slug is refused.
        let foreign =
            dispatch_text("kanban_show", serde_json::json!({"task_id": default_tid})).await;
        assert!(
            foreign.contains("error") && !foreign.contains("Default card"),
            "{foreign}"
        );
        let other = dispatch_text("kanban_show", serde_json::json!({"board": "default"})).await;
        assert!(
            other.contains("error") && !other.contains("Ops card"),
            "{other}"
        );

        // Turn level: credentials from the assignee profile; a
        // denied grant or an unresolved override never reaches the
        // provider.
        let (base, captured) = fake_openai_server("bound reply");
        std::fs::write(
            home.join(".env"),
            format!("OPENAI_API_KEY=assignee-key\nHERMES_LLM_BASE_URL={base}\n"),
        )
        .expect("seed assignee .env");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, &home, None);
        let session = format!("kanban-ops-{ops_tid}-r{run_id}");
        let ghost = hermes_tools::KanbanWorkerBoard {
            slug: "ghost".to_owned(),
            db_path: root.path().join("owner/kanban/boards/ghost/kanban.db"),
            attachments_root: root.path().join("owner/kanban/boards/ghost/attachments"),
        };
        let denied = run_unattended_turn_bound_to_kanban(
            &home,
            "assignee",
            None,
            &secrets,
            &[],
            &session,
            "work the card",
            "kanban",
            crate::CancellationToken::new(),
            &ghost,
            resolver.clone(),
            None,
            None,
        )
        .await;
        assert!(denied.is_err(), "stale grant must refuse the turn");
        assert!(
            !root.path().join("owner/kanban/boards/ghost").exists(),
            "a refused grant creates nothing"
        );
        for (label, bad) in [
            (
                "unknown provider",
                KanbanTurnOverrides {
                    model: Some("gpt-4o-mini".to_owned()),
                    provider: Some("no-such-provider".to_owned()),
                    reasoning_effort: None,
                },
            ),
            (
                "invalid effort",
                KanbanTurnOverrides {
                    model: None,
                    provider: None,
                    reasoning_effort: Some("turbo".to_owned()),
                },
            ),
        ] {
            let refused = kanban_turn_preflight(&home, None, &secrets, Some(&bad));
            assert!(refused.is_err(), "{label}: preflight must refuse");
            let out = run_unattended_turn_bound_to_kanban(
                &home,
                "assignee",
                None,
                &secrets,
                &[],
                &session,
                "work the card",
                "kanban",
                crate::CancellationToken::new(),
                &board,
                resolver.clone(),
                None,
                Some(&bad),
            )
            .await;
            assert!(out.is_err(), "{label}: turn must refuse");
        }
        assert_eq!(
            captured.lock().unwrap().len(),
            0,
            "no provider call for a denied grant or an unresolved override"
        );

        // The granted board runs, with the card's captured model.
        let overrides = KanbanTurnOverrides {
            model: Some("bound-override-model".to_owned()),
            provider: Some("openai".to_owned()),
            reasoning_effort: Some("low".to_owned()),
        };
        kanban_turn_preflight(&home, None, &secrets, Some(&overrides)).expect("preflight");
        let outcome = run_unattended_turn_bound_to_kanban(
            &home,
            "assignee",
            None,
            &secrets,
            &[],
            &session,
            "work the card",
            "kanban",
            crate::CancellationToken::new(),
            &board,
            resolver,
            None,
            Some(&overrides),
        )
        .await
        .expect("bound turn runs");
        assert!(outcome.text.contains("bound reply"), "{}", outcome.text);
        let requests = captured.lock().unwrap().clone();
        assert!(!requests.is_empty(), "the bound turn called the provider");
        let first = &requests[0];
        assert!(first.contains("bound-override-model"), "{first}");
        assert!(first.contains("assignee-key"), "assignee credential");
        assert!(first.contains("kanban_show"), "bound kanban tools offered");
        // The assignee's default card was never claimed by the turn.
        let default_db =
            hermes_kanban::KanbanDb::open_existing(&home.join("kanban.db")).expect("open default");
        let card = default_db
            .get_task(&default_tid)
            .expect("read")
            .expect("present");
        assert_ne!(card.status, hermes_kanban::TaskStatus::Running);
        assert!(card.claim_lock.is_none(), "default card stays unclaimed");
    }

    #[test]
    fn core_registry_registers_web_search_and_vision_with_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "test-key-value")]);
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let registry =
            build_core_tool_registry(&[], dir.path(), Some(&secrets)).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&"web_search".to_owned()), "{names:?}");
        assert!(names.contains(&"vision_analyze".to_owned()), "{names:?}");
    }

    #[test]
    fn core_registry_web_search_without_secrets_omits_vision() {
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = build_core_tool_registry(&[], dir.path(), None).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&"web_search".to_owned()), "{names:?}");
        assert!(!names.contains(&"vision_analyze".to_owned()), "{names:?}");
    }

    #[test]
    fn core_registry_includes_stage2_tools_without_secrets() {
        // Stage-2 wiring: every new tool registers unconditionally
        // (handlers answer named errors at dispatch when their
        // backend is unconfigured); MCP registers nothing without
        // configured servers.
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = build_core_tool_registry(&[], dir.path(), None).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        for expected in [
            "kanban_create",
            "kanban_list",
            "web_extract",
            "image_generate",
            "video_generate",
            "xai_video_edit",
            "xai_video_extend",
            "browser_exec",
            "browser_cdp",
            "browser_dialog",
            "browser_vault",
            "execute_code",
        ] {
            assert!(
                names.contains(&expected.to_owned()),
                "missing {expected}: {names:?}"
            );
        }
        assert!(
            !names.iter().any(|n| n.starts_with("mcp__")),
            "no MCP tools without servers: {names:?}"
        );
    }

    #[test]
    fn mcp_server_configs_keep_stdio_and_url_skip_disabled_and_malformed() {
        // URL entries parse into HTTP configs (default HTTP
        // transport, 60s connect timeout, 300s-floored read
        // timeout); a well-formed stdio entry keeps
        // command/args/env/timeout; disabled and malformed
        // entries (unknown transport, TLS refusal, custom certs,
        // unresolved refs, bad headers/timeouts) drop out.
        let config = serde_json::json!({
            "mcp_servers": {
                "time": {
                    "command": "uvx",
                    "args": ["mcp-server-time"],
                    "env": {"TZ": "UTC"},
                    "timeout": 120
                },
                "notion": {
                    "url": "https://example.invalid/mcp",
                    "headers": {"Authorization": "Bearer resolved"},
                    "timeout": 900
                },
                "both": {
                    "command": "uvx",
                    "url": "https://example.invalid/both"
                },
                "pleasant": {
                    "transport": "streamable_http",
                    "url": "https://example.invalid/pleasant",
                    "connect_timeout": 15,
                    "strict_redirect_headers": true
                },
                "broken": {"args": ["x"]},
                "off": {"command": "false", "disabled": true},
                "off_http": {"url": "https://example.invalid/off", "enabled": false},
                "enabled_wins": {
                    "command": "uvx",
                    "enabled": true,
                    "disabled": true
                },
                "weird": {
                    "transport": "websocket",
                    "url": "https://example.invalid/weird"
                },
                "nourl": {"transport": "sse"},
                "notls": {
                    "url": "https://example.invalid/notls",
                    "ssl_verify": false
                },
                "certy": {
                    "url": "https://example.invalid/certy",
                    "client_cert": "/tmp/client.pem"
                },
                "unresolved": {
                    "url": "https://example.invalid/unresolved",
                    "headers": {"Authorization": "Bearer ${env:NOTION_TOKEN}"}
                },
                "badheaders": {
                    "url": "https://example.invalid/badheaders",
                    "headers": {"X-Count": 3}
                },
                "badtimeout": {
                    "url": "https://example.invalid/badtimeout",
                    "connect_timeout": 0
                }
            }
        });
        let servers = mcp_server_configs(Some(&config));
        let by_name: std::collections::HashMap<&str, &hermes_tools::McpServerConfig> =
            servers.iter().map(|s| (s.name.as_str(), s)).collect();
        assert_eq!(
            servers.len(),
            5,
            "time, notion, both, pleasant, enabled_wins: {servers:?}"
        );
        let time = by_name["time"];
        assert_eq!(time.command, "uvx");
        assert_eq!(time.args, ["mcp-server-time"]);
        assert_eq!(time.env.get("TZ").map(String::as_str), Some("UTC"));
        assert_eq!(time.timeout, std::time::Duration::from_secs(120));
        assert!(time.url.is_none(), "stdio entry selects no HTTP");
        let notion = by_name["notion"];
        assert_eq!(notion.url.as_deref(), Some("https://example.invalid/mcp"));
        assert_eq!(notion.transport.as_deref(), Some("http"));
        assert_eq!(
            notion.headers.get("Authorization").map(String::as_str),
            Some("Bearer resolved")
        );
        assert_eq!(notion.connect_timeout, std::time::Duration::from_secs(60));
        assert_eq!(notion.timeout, std::time::Duration::from_secs(900));
        assert_eq!(
            notion.read_timeout,
            std::time::Duration::from_secs(900),
            "read timeout is max(300s, tool timeout)"
        );
        assert!(notion.ssl_verify, "TLS verification stays on");
        let both = by_name["both"];
        assert_eq!(
            both.url.as_deref(),
            Some("https://example.invalid/both"),
            "url wins over command, as upstream's HTTP predicate"
        );
        let pleasant = by_name["pleasant"];
        assert_eq!(pleasant.transport.as_deref(), Some("streamable_http"));
        assert_eq!(pleasant.connect_timeout, std::time::Duration::from_secs(15));
        assert_eq!(pleasant.read_timeout, std::time::Duration::from_secs(300));
        assert!(pleasant.strict_redirect_headers);
        assert!(
            by_name.contains_key("enabled_wins"),
            "enabled wins: {by_name:?}"
        );
        // Header values are credentials: Debug names them only.
        let debug = format!("{notion:?}");
        assert!(
            !debug.contains("Bearer resolved"),
            "header value must not appear in Debug: {debug}"
        );
    }

    #[test]
    fn mcp_server_configs_resolve_refs_from_profile_secret_view() {
        // `${env:VAR}` references resolve through the profile
        // secret view (profile `.env` here) before parsing; a
        // reference the view cannot resolve drops the HTTP
        // entry instead of reaching the wire literally.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(".env"), "NOTION_TOKEN=profile-secret\n")
            .expect("seed .env");
        std::fs::write(
            dir.path().join("config.yaml"),
            "mcp_servers:\n  notion:\n    url: https://example.invalid/mcp\n    headers:\n      Authorization: \"Bearer ${env:NOTION_TOKEN}\"\n  missing:\n    url: https://example.invalid/missing\n    headers:\n      Authorization: \"Bearer ${env:ABSENT_TOKEN_XYZ}\"\n",
        )
        .expect("seed config");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let config =
            profile_config_value_with_secrets_at(dir.path(), &secrets).expect("merged config");
        let servers = mcp_server_configs(Some(&config));
        assert_eq!(servers.len(), 1, "{servers:?}");
        assert_eq!(servers[0].name, "notion");
        assert_eq!(
            servers[0].headers.get("Authorization").map(String::as_str),
            Some("Bearer profile-secret")
        );
    }

    #[test]
    fn core_registry_with_http_mcp_config_registers_lazy_placeholder() {
        // An HTTP mcp_servers config builds the whole registry
        // and registers the lazy `mcp__notion__call` placeholder
        // with no network activity at registration (the host is
        // unresolvable `.invalid`, so any connection attempt
        // would fail the build or hang).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "mcp_servers:\n  notion:\n    url: https://example.invalid/mcp\n  broken:\n    args: [\"x\"]\n",
        )
        .expect("seed config");
        let registry = build_core_tool_registry(&[], dir.path(), None).expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            names.contains(&"mcp__notion__call".to_owned()),
            "lazy HTTP placeholder registered: {names:?}"
        );
        assert!(names.contains(&"web_extract".to_owned()), "{names:?}");
    }

    #[test]
    fn mcp_host_returned_by_public_builder_when_servers_configured() {
        // D7c host threading: the public with-host builder yields
        // the delegator host exactly when the profile configures
        // at least one MCP server (an HTTP entry registers its
        // lazy placeholder with no spawn or network activity, so
        // host construction stays observable without a server),
        // and `None` when no server is configured.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "mcp_servers:\n  notion:\n    url: https://example.invalid/mcp\n",
        )
        .expect("seed config");
        let (_registry, host) =
            build_core_tool_registry_with_host(&[], dir.path(), None).expect("registry builds");
        let host = host.expect("configured MCP server must yield a host");
        assert!(
            host.snapshot().is_none(),
            "a fresh host starts unbound until a turn runner binds it"
        );

        let empty = tempfile::tempdir().expect("tempdir");
        let (_registry, host) =
            build_core_tool_registry_with_host(&[], empty.path(), None).expect("registry builds");
        assert!(
            host.is_none(),
            "no MCP servers configured must yield no host"
        );
    }

    #[tokio::test]
    async fn stage2_dispatch_refusals_name_the_missing_backend() {
        // Without keys/endpoints the new handlers answer named
        // error payloads (never fake success, never egress), and
        // configured secrets never appear in the envelopes.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(".env"), "FAL_KEY=test-fal-secret\n").expect("seed .env");
        std::fs::write(
            dir.path().join("config.yaml"),
            "image_gen:\n  provider: xai\nvideo_gen:\n  provider: xai\n",
        )
        .expect("seed config");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let registry =
            build_core_tool_registry(&[], dir.path(), Some(&secrets)).expect("registry builds");
        let image = registry
            .dispatch(call(
                "image_generate",
                serde_json::json!({"prompt": "a cat"}),
            ))
            .await
            .expect("dispatch resolves");
        // xAI images are implemented (F2) but unkeyed here: named
        // auth_required naming the env var, like Krea below.
        assert_eq!(image["error_type"], "auth_required", "{image}");
        assert!(
            image["error"]
                .as_str()
                .unwrap_or_default()
                .contains("XAI_API_KEY"),
            "{image}"
        );
        // Krea is implemented but unkeyed here: named auth_required
        // naming the env var, never a silent fallback.
        let krea = registry
            .dispatch(call(
                "image_generate",
                serde_json::json!({"prompt": "a cat", "provider": "krea"}),
            ))
            .await
            .expect("dispatch resolves");
        assert_eq!(krea["error_type"], "auth_required", "{krea}");
        assert!(
            krea["error"]
                .as_str()
                .unwrap_or_default()
                .contains("KREA_API_KEY"),
            "{krea}"
        );
        assert!(
            !image.to_string().contains("test-fal-secret"),
            "secret leaked into envelope: {image}"
        );
        let video = registry
            .dispatch(call(
                "video_generate",
                serde_json::json!({"prompt": "a cat"}),
            ))
            .await
            .expect("dispatch resolves");
        // xAI video is implemented (F7a) but unkeyed here: named
        // auth_required naming the env var, like the image
        // assertion above.
        assert_eq!(video["error_type"], "auth_required", "{video}");
        assert!(
            video["error"]
                .as_str()
                .unwrap_or_default()
                .contains("XAI_API_KEY"),
            "{video}"
        );
        let browser = registry
            .dispatch(call(
                "browser_exec",
                serde_json::json!({"action": "goto", "url": "https://example.com"}),
            ))
            .await
            .expect("dispatch resolves");
        assert_eq!(browser["code"], "no_cdp_endpoint", "{browser}");
    }

    #[test]
    fn browser_dialog_policy_config_is_loaded() {
        // `browser.dialog_policy` / `browser.dialog_timeout_s`
        // feed the shared dialog queue; absent or invalid values
        // fall back to must_respond / 300s, never fail the build.
        let config = serde_json::json!({
            "browser": {"dialog_policy": "auto_dismiss", "dialog_timeout_s": 42}
        });
        let loaded = browser_exec_config(Some(&config), None);
        assert_eq!(
            loaded.dialog_policy,
            hermes_tools::DialogPolicy::AutoDismiss
        );
        assert_eq!(loaded.dialog_timeout, std::time::Duration::from_secs(42));

        let defaulted = browser_exec_config(None, None);
        assert_eq!(
            defaulted.dialog_policy,
            hermes_tools::DialogPolicy::MustRespond
        );
        assert_eq!(
            defaulted.dialog_timeout,
            std::time::Duration::from_secs(300)
        );

        let invalid = serde_json::json!({
            "browser": {"dialog_policy": "sometimes", "dialog_timeout_s": 0}
        });
        let loaded = browser_exec_config(Some(&invalid), None);
        assert_eq!(
            loaded.dialog_policy,
            hermes_tools::DialogPolicy::MustRespond
        );
        assert_eq!(loaded.dialog_timeout, std::time::Duration::from_secs(300));
    }

    #[test]
    fn vault_key_storage_config_is_loaded() {
        // `vault.key_storage` feeds the local credential vault;
        // absent/blank falls back to `file`, never fails build.
        let keychain = serde_json::json!({ "vault": { "key_storage": "keychain" } });
        assert_eq!(vault_key_storage_at(Some(&keychain)), "keychain".to_owned());
        let file = serde_json::json!({ "vault": { "key_storage": " file " } });
        assert_eq!(vault_key_storage_at(Some(&file)), "file".to_owned());
        assert_eq!(vault_key_storage_at(None), "file".to_owned());
        let blank = serde_json::json!({ "vault": { "key_storage": "  " } });
        assert_eq!(vault_key_storage_at(Some(&blank)), "file".to_owned());
    }

    #[cfg(unix)]
    #[test]
    fn vault_manager_backends_bind_after_local_and_honor_enabled_and_secrets() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // Fake CLIs that only record a spawn: construction must stay
        // lazy, so the capture file must never appear at build time.
        let write_fake = |name: &str| -> String {
            use std::os::unix::fs::PermissionsExt as _;
            let path = home.join(name);
            std::fs::write(
                &path,
                "#!/bin/sh\nprintf 'spawned\\n' >> \"$(dirname \"$0\")/capture.txt\"\n",
            )
            .expect("write fake cli");
            let mut perm = std::fs::metadata(&path).expect("metadata").permissions();
            perm.set_mode(0o755);
            std::fs::set_permissions(&path, perm).expect("chmod fake cli");
            path.display().to_string()
        };
        let op_bin = write_fake("op");
        let bw_bin = write_fake("bw");
        let base = || {
            hermes_tools::BrowserExecConfig::new(None)
                .vault_profile(home.to_path_buf(), "file".to_owned())
        };
        let names = |config: &hermes_tools::BrowserExecConfig| -> Vec<String> {
            config
                .vault_backends
                .iter()
                .map(|backend| backend.name().to_owned())
                .collect()
        };
        let empty = secrets_with(&[], home);

        // Defaults (pin binaries so detection needs no real installs):
        // local first, then onepassword, then bitwarden.
        let defaults = serde_json::json!({
            "vault": {
                "onepassword": { "binary_path": op_bin },
                "bitwarden": { "binary_path": bw_bin },
            }
        });
        let config = append_manager_vault_backends(base(), Some(&defaults), Some(&empty), home);
        assert_eq!(names(&config), ["local", "onepassword", "bitwarden"]);
        assert!(
            !home.join("capture.txt").exists(),
            "construction is lazy: no CLI spawn at build"
        );
        // No service-account token and no session: OP reports locked.
        let op = &config.vault_backends[1];
        assert!(op.needs_unlock());
        assert!(!op.is_unlocked());

        // `vault.onepassword.enabled=false` removes the OP backend.
        let op_off = serde_json::json!({
            "vault": {
                "onepassword": { "enabled": false, "binary_path": op_bin },
                "bitwarden": { "binary_path": bw_bin },
            }
        });
        let config = append_manager_vault_backends(base(), Some(&op_off), Some(&empty), home);
        assert_eq!(names(&config), ["local", "bitwarden"]);

        // `vault.bitwarden.enabled=false` removes the BW backend.
        let bw_off = serde_json::json!({
            "vault": {
                "onepassword": { "binary_path": op_bin },
                "bitwarden": { "enabled": false, "binary_path": bw_bin },
            }
        });
        let config = append_manager_vault_backends(base(), Some(&bw_off), Some(&empty), home);
        assert_eq!(names(&config), ["local", "onepassword"]);

        // The service-account token is pulled from ProfileSecrets
        // under the configured env name: with it, OP is unlocked
        // without any spawn (the service token is its auth).
        let custom = serde_json::json!({
            "vault": {
                "onepassword": {
                    "binary_path": op_bin,
                    "service_account_token_env": "MY_OP_TOKEN",
                },
                "bitwarden": { "enabled": false },
            }
        });
        let with_token = secrets_with(&[("MY_OP_TOKEN", "dummy-svc-token")], home);
        let config = append_manager_vault_backends(base(), Some(&custom), Some(&with_token), home);
        assert_eq!(names(&config), ["local", "onepassword"]);
        assert!(
            config.vault_backends[1].is_unlocked(),
            "token under the configured env name unlocks OP"
        );
        assert!(!home.join("capture.txt").exists(), "still no spawn");

        // A token under the default name does not satisfy a custom name.
        let wrong_name = secrets_with(&[("OP_SERVICE_ACCOUNT_TOKEN", "dummy-svc-token")], home);
        let config = append_manager_vault_backends(base(), Some(&custom), Some(&wrong_name), home);
        assert!(!config.vault_backends[1].is_unlocked());

        // Without a configured name, the default env name resolves.
        let default_named = serde_json::json!({
            "vault": { "onepassword": { "binary_path": op_bin } }
        });
        let config =
            append_manager_vault_backends(base(), Some(&default_named), Some(&wrong_name), home);
        assert!(
            config.vault_backends[1].is_unlocked(),
            "token under the default env name unlocks OP"
        );
        assert!(!home.join("capture.txt").exists(), "still no spawn");
    }

    #[tokio::test]
    async fn deny_gate_blocks_browser_and_mcp_unattended() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (gate, seen) = gated_at(dir.path());
        for name in ["browser_exec", "browser_cdp", "mcp__srv__echo"] {
            let out = gate
                .dispatch(call(name, serde_json::json!({})))
                .await
                .expect("gate answers");
            assert_eq!(out["is_error"], true, "{name}: {out}");
            assert!(
                out["error"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("BLOCKED"),
                "{name}: {out}"
            );
        }
        assert!(seen.lock().unwrap().is_empty(), "inner registry never ran");
        assert_eq!(gate.blocked(), 3);
    }

    #[test]
    fn profile_dotenv_parsing_is_literal_last_wins_and_quote_aware() {
        // Pins the manual `.env` parser: no `$VAR` interpolation
        // from the live process env (HOME is set in the test
        // process, so a substituting parser would rewrite these),
        // duplicate keys last-win, quotes unquote, `export` and
        // trailing comments are accepted.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "OPENAI_API_KEY=$HOME\n\
             HERMES_LLM_MODEL=\"${HOME}/model\"\n\
             ANTHROPIC_API_KEY='$HOME'\n\
             DUP_KEY=first\n\
             DUP_KEY=second\n\
             QUOTED_KEY=\"quoted val\"\n\
             SINGLE_KEY='single val'\n\
             ESCAPED_KEY=\"a\\$b\"\n\
             export EXPORTED_KEY=exported # trailing note\n\
             # a comment line\n\
             PLAIN_KEY=plain\n",
        )
        .expect("seed .env");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        assert_eq!(secrets.get("OPENAI_API_KEY"), Some("$HOME"));
        assert_eq!(secrets.get("HERMES_LLM_MODEL"), Some("${HOME}/model"));
        assert_eq!(secrets.get("ANTHROPIC_API_KEY"), Some("$HOME"));
        assert_eq!(secrets.get("DUP_KEY"), Some("second"));
        assert_eq!(secrets.get("QUOTED_KEY"), Some("quoted val"));
        assert_eq!(secrets.get("SINGLE_KEY"), Some("single val"));
        assert_eq!(secrets.get("ESCAPED_KEY"), Some("a$b"));
        assert_eq!(secrets.get("EXPORTED_KEY"), Some("exported"));
        assert_eq!(secrets.get("PLAIN_KEY"), Some("plain"));
        // A malformed line is skipped without losing the file.
        std::fs::write(
            dir.path().join(".env"),
            "GOOD_KEY=ok\nBROKEN LINE WITHOUT EQUALS\nALSO_GOOD=still-ok\n",
        )
        .expect("seed malformed .env");
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        assert_eq!(secrets.get("GOOD_KEY"), Some("ok"));
        assert_eq!(secrets.get("ALSO_GOOD"), Some("still-ok"));
        // Non-UTF8 file bytes: the whole file contributes nothing
        // (pre-snapshot read_to_string behavior, no lossy salvage).
        std::fs::write(dir.path().join(".env"), b"OPENAI_API_KEY=x\n\xff\n")
            .expect("seed non-utf8 .env");
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        assert_eq!(secrets.get("OPENAI_API_KEY"), None);
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_env_value_blocks_dotenv_layer() {
        // Presence discipline restored: a present-but-non-UTF8
        // shell value captures as set-but-empty, blocks the `.env`
        // layer for that key, and downstream empty-filtering then
        // fails loudly instead of silently using the file value.
        use std::os::unix::ffi::OsStringExt;
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(".env"), "HERMES_LLM_MODEL=file-model\n")
            .expect("seed .env");
        let saved = std::env::var_os("HERMES_LLM_MODEL");
        // SAFETY: restored below before the test returns; the key
        // is read only through capture in this test.
        unsafe { std::env::set_var("HERMES_LLM_MODEL", std::ffi::OsString::from_vec(vec![0xff])) };
        let captured = ProcessEnvSnapshot::capture();
        // SAFETY: restore the ambient value (or absence) now.
        unsafe {
            match &saved {
                Some(value) => std::env::set_var("HERMES_LLM_MODEL", value),
                None => std::env::remove_var("HERMES_LLM_MODEL"),
            }
        }
        assert_eq!(captured.get("HERMES_LLM_MODEL"), Some(""));
        let secrets = ProfileSecrets::load(&captured, dir.path(), None);
        assert_eq!(secrets.get("HERMES_LLM_MODEL"), Some(""));
        assert_eq!(
            resolve_chat_model(dir.path(), None, &secrets),
            "gpt-4o-mini",
            "empty captured model falls through to the built-in default, never the .env file model"
        );
    }

    #[test]
    fn profile_dotenv_terminal_disable_omits_terminal_tool() {
        // `HERMES_NO_TERMINAL_TOOL=1` in the profile `.env` counts
        // again through the snapshot (no process-env injection):
        // the core registry omits the terminal tool for that
        // profile and keeps it for one without the setting.
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let disabled_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            disabled_dir.path().join(".env"),
            "HERMES_NO_TERMINAL_TOOL=1\n",
        )
        .expect("seed .env");
        let secrets = ProfileSecrets::load(&env, disabled_dir.path(), None);
        assert!(terminal_disabled(Some(&secrets)));
        let registry = build_core_tool_registry(&[], disabled_dir.path(), Some(&secrets))
            .expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            !names.contains(&hermes_tools::TERMINAL_NAME.to_owned()),
            "terminal tool must be omitted when the profile .env disables it: {names:?}"
        );
        let enabled_dir = tempfile::tempdir().expect("tempdir");
        let secrets = ProfileSecrets::load(&env, enabled_dir.path(), None);
        assert!(!terminal_disabled(Some(&secrets)));
        let registry = build_core_tool_registry(&[], enabled_dir.path(), Some(&secrets))
            .expect("registry builds");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(
            names.contains(&hermes_tools::TERMINAL_NAME.to_owned()),
            "terminal tool registers without the disable setting: {names:?}"
        );
    }

    #[test]
    fn deny_gate_sudo_presence_resolves_through_secrets_snapshot() {
        // The unattended gate's sudo-password presence comes from
        // the caller's snapshot (profile `.env` counts), and an
        // absent snapshot value is authoritative `false` — never
        // a live process-env read at dispatch time.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(".env"), "SUDO_PASSWORD=sentinel-value\n")
            .expect("seed .env");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let inner: Arc<dyn ToolRegistry> = Arc::new(RecordingRegistry { seen: seen.clone() });
        let gate = DenyPromptRegistry::new_with_secrets(
            inner.clone(),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            &secrets,
        );
        assert!(
            gate.snapshot().policy.sudo_password_configured,
            "profile .env SUDO_PASSWORD must configure sudo in the gate snapshot"
        );
        let bare_dir = tempfile::tempdir().expect("tempdir");
        let bare_secrets = ProfileSecrets::load(&env, bare_dir.path(), None);
        let gate = DenyPromptRegistry::new_with_secrets(
            inner,
            bare_dir.path().to_path_buf(),
            bare_dir.path().to_path_buf(),
            &bare_secrets,
        );
        assert!(
            !gate.snapshot().policy.sudo_password_configured,
            "absent snapshot SUDO_PASSWORD is authoritative false"
        );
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
    fn managed_scope_model_and_env_are_effective() {
        // E2 RED: injected profile, process, and managed maps. Admin
        // wins on pinned keys; profile siblings remain; raw stays raw.
        let home = tempfile::tempdir().expect("home");
        std::fs::write(
            home.path().join("config.yaml"),
            "model:\n  provider: user-provider\n  default: user-model\nsibling: keep\n",
        )
        .expect("seed config");
        std::fs::write(
            home.path().join(".env"),
            "E2_SHARED=profile-val\nE2_PROFILE_ONLY=1\n",
        )
        .expect("seed env");
        let managed_dir = tempfile::tempdir().expect("managed");
        std::fs::write(
            managed_dir.path().join("config.yaml"),
            "model:\n  provider: admin-provider\n",
        )
        .expect("seed managed config");
        std::fs::write(
            managed_dir.path().join(".env"),
            "E2_SHARED=managed-val\nE2_MANAGED_ONLY=1\nE2_DOLLAR=cost-$5\n",
        )
        .expect("seed managed env");
        let scope = hermes_config::managed_scope::ManagedScope::load(managed_dir.path(), false)
            .expect("scope");

        // Model: admin provider wins, profile siblings remain, raw stays raw.
        let process_vars = std::collections::HashMap::from([
            ("E2_SHARED".to_owned(), "process-val".to_owned()),
            ("E2_PROCESS_ONLY".to_owned(), "1".to_owned()),
        ]);
        let dotenv_vars = std::collections::HashMap::from([
            ("E2_SHARED".to_owned(), "profile-val".to_owned()),
            ("E2_PROFILE_ONLY".to_owned(), "1".to_owned()),
        ]);
        let user_lookup = |name: &str| {
            dotenv_vars
                .get(name)
                .cloned()
                .or_else(|| process_vars.get(name).cloned())
        };
        let process = |name: &str| process_vars.get(name).cloned();
        let values = profile_config_values_with_managed_at(
            home.path(),
            &user_lookup,
            &process,
            Some(&scope),
        )
        .expect("values");
        assert_eq!(
            values.merged["model"]["provider"],
            serde_json::json!("admin-provider")
        );
        assert_eq!(
            values.merged["model"]["default"],
            serde_json::json!("user-model")
        );
        assert_eq!(values.merged["sibling"], serde_json::json!("keep"));
        assert_eq!(
            values.raw["model"]["provider"],
            serde_json::json!("user-provider")
        );

        // Absent profile config is an empty base under a scope, None without one.
        let bare = tempfile::tempdir().expect("bare");
        let values = profile_config_values_with_managed_at(
            bare.path(),
            &user_lookup,
            &process,
            Some(&scope),
        )
        .expect("empty base");
        assert_eq!(values.raw, serde_json::json!({}));
        assert_eq!(
            values.merged["model"]["provider"],
            serde_json::json!("admin-provider")
        );
        assert!(
            profile_config_values_with_managed_at(bare.path(), &user_lookup, &process, None)
                .is_none()
        );

        // Env expansion: managed wins over profile .env and process.
        let managed_env = scope.env().clone();
        let process_owned = process_vars.clone();
        let expand = expansion_lookup_with_managed(dotenv_vars, managed_env, move |name: &str| {
            process_owned.get(name).cloned()
        });
        assert_eq!(expand("E2_SHARED"), Some("managed-val".to_owned()));
        assert_eq!(expand("E2_PROFILE_ONLY"), Some("1".to_owned()));
        assert_eq!(expand("E2_PROCESS_ONLY"), Some("1".to_owned()));

        // Credential snapshot: managed wins, siblings remain, `$` stays literal.
        let snapshot = ProcessEnvSnapshot::from_vars([("E2_SHARED", "process-val")]);
        let secrets =
            ProfileSecrets::load_with_managed_scope(&snapshot, home.path(), None, Some(&scope));
        assert_eq!(secrets.get("E2_SHARED"), Some("managed-val"));
        assert_eq!(secrets.get("E2_PROFILE_ONLY"), Some("1"));
        assert_eq!(secrets.get("E2_MANAGED_ONLY"), Some("1"));
        assert_eq!(secrets.get("E2_DOLLAR"), Some("cost-$5"));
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
        // Set-but-empty shell value still blocks the file layer
        // for that KEY, but a blank preferred alias no longer
        // masks the next alias (R6 fix; this previously pinned
        // the masking quirk): resolution falls through to
        // HERMES_LLM_API_KEY from the Python .env layer.
        let env = ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "")]);
        let secrets = ProfileSecrets::load(&env, profile.path(), Some(python.path()));
        assert_eq!(secrets.get("OPENAI_API_KEY"), Some(""));
        assert_eq!(
            judge_env_key(&JUDGE_OPENAI_KEY_ENVS, &secrets).as_deref(),
            Some("python-fallback")
        );
        // Missing files contribute nothing.
        let empty = tempfile::tempdir().expect("empty tempdir");
        let bare = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            empty.path(),
            None,
        );
        assert_eq!(bare.get("OPENAI_API_KEY"), None);
    }

    #[test]
    fn chat_wire_prefix_beats_configured_and_explicit_beats_prefix() {
        use JudgeWire::{Anthropic, Codex, OpenAi};
        // Explicit known-wire slug prefix wins over configured provider.
        assert_eq!(
            chat_wire_for(Some("openai"), "anthropic/claude-x"),
            Ok(Anthropic)
        );
        assert_eq!(
            chat_wire_for(Some("anthropic"), "openai/gpt-4o"),
            Ok(OpenAi)
        );
        assert_eq!(chat_wire_for(Some("openai"), "codex/gpt-5"), Ok(Codex));
        assert_eq!(
            chat_wire_for(Some("openai"), "openai-codex/gpt-5-codex"),
            Ok(Codex)
        );
        // Configured provider still wins for bare model names.
        assert_eq!(chat_wire_for(Some("anthropic"), "gpt-4o"), Ok(Anthropic));
        assert_eq!(chat_wire_for(Some("openai"), "gpt-4o"), Ok(OpenAi));
        assert_eq!(chat_wire_for(Some("openai-codex"), "gpt-4o"), Ok(Codex));
        // Explicit --provider override beats both prefix and config.
        assert_eq!(
            chat_wire_for_at(Some("openai"), Some("anthropic"), "anthropic/claude-x"),
            Ok(OpenAi)
        );
        assert_eq!(
            chat_wire_for_at(Some("anthropic"), Some("openai"), "gpt-4o"),
            Ok(Anthropic)
        );
        assert_eq!(
            chat_wire_for_at(Some("auto"), Some("openai"), "anthropic/claude-x"),
            Ok(Anthropic)
        );
        // Unknown configured provider errors on bare models but an
        // explicit session prefix still routes that turn.
        let err = chat_wire_for(Some("bogus"), "gpt-4o").unwrap_err();
        assert!(err.contains("bogus"), "{err}");
        assert_eq!(
            chat_wire_for(Some("bogus"), "anthropic/claude-x"),
            Ok(Anthropic)
        );
        // Unknown explicit override always errors (highest tier).
        assert!(chat_wire_for_at(Some("bogus"), None, "anthropic/claude-x").is_err());
        // No-config inference unchanged.
        assert_eq!(chat_wire_for(None, "claude-sonnet-4-5"), Ok(Anthropic));
        assert_eq!(chat_wire_for(None, "gpt-4o-mini"), Ok(OpenAi));
        assert_eq!(chat_wire_for(Some("auto"), "gpt-4o"), Ok(OpenAi));
    }

    #[test]
    fn pool_credentials_extract_labels_and_skip_secretless_rows() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("auth.json"),
            r#"{"version":1,"providers":{},"credential_pool":{"anthropic":[
                {"id":"k1","auth_type":"oauth","source":"device_code","access_token":"pool-secret-1"},
                {"source":"manual:api_key","api_key":" pool-secret-2 "},
                {"id":"no-secret","source":"device_code"},
                {"id":"blank","access_token":"  "},
                "not-an-object"
            ]}}"#,
        )
        .expect("write auth.json");
        let pool = pool_credentials_at(dir.path(), "anthropic");
        assert_eq!(pool.len(), 2);
        // Anthropic manual-first re-rank (`_normalize_pool_priorities`):
        // the manual row precedes the seeded `device_code` row and
        // priorities renumber to 0..n-1.
        assert_eq!(pool[0].label, "manual:api_key");
        assert_eq!(pool[0].secret, "pool-secret-2");
        assert_eq!(pool[0].priority, 0);
        assert_eq!(pool[1].label, "k1");
        assert_eq!(pool[1].secret, "pool-secret-1");
        assert_eq!(pool[1].priority, 1);
        assert_eq!(pool[1].request_count, 0);
        assert_eq!(pool[1].status, CredentialStatus::Ok);
        assert!(pool_credentials_at(dir.path(), "openai").is_empty());
        let bare = tempfile::tempdir().expect("tempdir");
        assert!(pool_credentials_at(bare.path(), "anthropic").is_empty());
    }

    #[test]
    fn make_transport_pool_only_key_chats_and_no_key_refuses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            dir.path(),
            None,
        );
        // No env key, no pool: the missing-key refusal is unchanged.
        let err = make_transport("anthropic/claude-x", dir.path(), &secrets)
            .err()
            .expect("missing-key refusal");
        assert!(err.contains("ANTHROPIC_API_KEY"), "{err}");
        // Pool-only credential (env key absent) now builds a transport.
        std::fs::write(
            dir.path().join("auth.json"),
            r#"{"credential_pool":{"anthropic":[{"id":"k1","access_token":"pool-secret-1"}]}}"#,
        )
        .expect("write auth.json");
        assert!(make_transport("anthropic/claude-x", dir.path(), &secrets).is_ok());
        // Env key + pool entry: ladder construction succeeds too.
        let env = ProcessEnvSnapshot::from_vars([("ANTHROPIC_API_KEY", "env-key")]);
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        assert!(make_transport("anthropic/claude-x", dir.path(), &secrets).is_ok());
        assert!(make_transport("claude-sonnet-4-5", dir.path(), &secrets).is_ok());
    }

    fn write_pool_auth(home: &Path, slug: &str, rows: serde_json::Value) {
        let store = serde_json::json!({
            "version": 1,
            "providers": {},
            "credential_pool": { slug: rows },
        });
        std::fs::write(
            home.join("auth.json"),
            serde_json::to_string(&store).expect("serialize auth fixture"),
        )
        .expect("write auth.json");
    }

    fn read_pool_rows(home: &Path, slug: &str) -> Vec<serde_json::Value> {
        let text = std::fs::read_to_string(home.join("auth.json")).expect("read auth.json");
        let store: serde_json::Value = serde_json::from_str(&text).expect("parse auth.json");
        store[slug].as_array().cloned().unwrap_or_else(|| {
            store["credential_pool"][slug]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
    }

    fn pool_row_by_id(rows: &[serde_json::Value], id: &str) -> serde_json::Value {
        rows.iter()
            .find(|row| row.get("id").and_then(serde_json::Value::as_str) == Some(id))
            .unwrap_or_else(|| panic!("pool row {id} present"))
            .clone()
    }

    /// Healthy as the loader reads it: absent/null `last_status`
    /// (delta persistence leaves an unchanged row's field alone)
    /// or an explicit `"ok"`.
    fn pool_row_is_healthy(row: &serde_json::Value) -> bool {
        match row.get("last_status") {
            None | Some(serde_json::Value::Null) => true,
            Some(value) => value.as_str() == Some("ok"),
        }
    }

    /// Build a recording pool transport over scripted fakes, one
    /// fake per rung (in rung order), mirroring construction.
    fn recording_transport_for_test(
        home: &Path,
        slug: &str,
        model: &str,
        strategy: PoolStrategy,
        prepared: &PreparedPool,
        transports: Vec<Arc<dyn Transport>>,
    ) -> PoolRecordingTransport {
        let rung_indices = rung_indices_in_order(prepared);
        assert_eq!(rung_indices.len(), transports.len(), "one fake per rung");
        let entries: Vec<hermes_providers::PoolEntry> = rung_indices
            .iter()
            .zip(transports)
            .map(|(&index, transport)| {
                hermes_providers::PoolEntry::new(slug, transport)
                    .with_credential_label(prepared.credentials[index].label.clone())
            })
            .collect();
        PoolRecordingTransport {
            inner: Arc::new(hermes_providers::PoolTransport::new(entries).expect("pool builds")),
            primary: Some(PoolServingRungs {
                pool: Arc::new(PoolServingState::from_prepared(
                    home, slug, strategy, prepared,
                )),
                model: Some(model.to_owned()),
                rung_map: rung_indices
                    .iter()
                    .enumerate()
                    .map(|(ladder_index, &index)| {
                        (ladder_index, prepared.credentials[index].id.clone())
                    })
                    .collect(),
            }),
            fallbacks: Vec::new(),
        }
    }

    fn fake_complete_ok() -> Arc<dyn Transport> {
        Arc::new(hermes_llm::FakeTransport::from_responses(vec![
            hermes_llm::NormalizedResponse::text("ok"),
        ]))
    }

    fn fake_complete_err(message: &str) -> Arc<dyn Transport> {
        Arc::new(hermes_llm::FakeTransport::from_steps(vec![
            hermes_llm::FakeStep::Error(TransportError::Provider(message.to_owned())),
        ])) as Arc<dyn Transport>
    }

    fn pool_request(model: &str) -> NormalizedRequest {
        NormalizedRequest::new(
            model,
            vec![serde_json::json!({"role": "user", "content": "hi"})],
        )
    }

    #[test]
    fn pool_strategy_reads_nested_config_with_fill_first_fallback() {
        // Probe: `raw_profile_config_at` surfaces the nested
        // `credential_pool_strategies` map (Python `get_pool_strategy`).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "credential_pool_strategies:\n  anthropic: least_used\n  openai: Round_Robin\n  broken: nonsense_value\n",
        )
        .expect("write config");
        let raw = raw_profile_config_at(dir.path()).expect("raw config parses");
        assert_eq!(raw["credential_pool_strategies"]["anthropic"], "least_used");
        assert_eq!(raw["credential_pool_strategies"]["openai"], "Round_Robin");
        assert_eq!(
            pool_strategy_at(dir.path(), "anthropic"),
            PoolStrategy::LeastUsed
        );
        assert_eq!(
            pool_strategy_at(dir.path(), "openai"),
            PoolStrategy::RoundRobin
        );
        // Unsupported/absent values fall back to fill-first.
        assert_eq!(
            pool_strategy_at(dir.path(), "broken"),
            PoolStrategy::FillFirst
        );
        assert_eq!(
            pool_strategy_at(dir.path(), "openai-codex"),
            PoolStrategy::FillFirst
        );
        let bare = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            pool_strategy_at(bare.path(), "anthropic"),
            PoolStrategy::FillFirst
        );
    }

    #[test]
    fn fill_first_orders_by_priority_not_file_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "c", "priority": 2, "access_token": "key-c"},
                {"id": "a", "priority": 0, "access_token": "key-a"},
                {"id": "b", "priority": 1, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let labels: Vec<&str> = candidates.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["a", "b", "c"]);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let ordered_ids: Vec<&str> = prepared
            .ordered
            .iter()
            .map(|&i| prepared.credentials[i].id.as_str())
            .collect();
        assert_eq!(ordered_ids, ["a", "b", "c"]);
    }

    #[test]
    fn anthropic_manual_beats_env_and_same_secret_dedups_to_lowest_priority() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "m1", "source": "manual:api_key", "priority": 7, "access_token": "manual-secret"},
            ]),
        );
        let secrets = secrets_with(&[("ANTHROPIC_API_KEY", "env-secret")], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        assert_eq!(prepared.credentials[prepared.ordered[0]].id, "m1");
        assert_eq!(prepared.credentials[prepared.ordered[0]].priority, 0);
        let rungs = rung_indices_in_order(&prepared);
        assert_eq!(rungs.len(), 2, "manual + distinct env secret both rung");

        // Identical secret: the env twin dedups away, keeping the
        // lowest-priority (manual) rung.
        let secrets = secrets_with(&[("ANTHROPIC_API_KEY", "manual-secret")], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        let rungs = rung_indices_in_order(&prepared);
        assert_eq!(rungs.len(), 1);
        assert_eq!(prepared.credentials[rungs[0]].id, "m1");

        // Anthropic seeded rank: env:ANTHROPIC_TOKEN before
        // env:ANTHROPIC_API_KEY when no manual rows exist.
        let bare = tempfile::tempdir().expect("tempdir");
        let secrets = secrets_with(
            &[
                ("ANTHROPIC_API_KEY", "key-one"),
                ("ANTHROPIC_TOKEN", "token-one"),
            ],
            bare.path(),
        );
        let candidates =
            pool_candidates_at(bare.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let sources: Vec<&str> = candidates.iter().map(|c| c.source.as_str()).collect();
        assert_eq!(sources, ["env:ANTHROPIC_TOKEN", "env:ANTHROPIC_API_KEY"]);
    }

    fn future_anthropic_pkce_expiry_ms() -> i64 {
        now_unix_secs()
            .saturating_mul(1000)
            .saturating_add(3_600_000)
    }

    fn write_anthropic_pkce_singleton(home: &Path, access_token: &str) {
        let creds = serde_json::json!({
            "accessToken": access_token,
            "refreshToken": serde_json::Value::Null,
            "expiresAt": future_anthropic_pkce_expiry_ms(),
        });
        std::fs::write(
            home.join(".anthropic_oauth.json"),
            serde_json::to_string_pretty(&creds).expect("serialize singleton fixture"),
        )
        .expect("write singleton fixture");
    }

    fn pkce_candidate_secrets(candidates: &[PoolCredential]) -> Vec<String> {
        candidates
            .iter()
            .filter(|c| c.source == "hermes_pkce")
            .map(|c| c.secret.clone())
            .collect()
    }

    #[test]
    fn anthropic_pkce_profile_pool_uses_current_singleton() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(dir.path(), "singleton-secret-one");
        let secrets = secrets_with(&[], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        assert_eq!(
            pkce_candidate_secrets(&candidates),
            ["singleton-secret-one"]
        );
        let candidate = candidates
            .iter()
            .find(|c| c.source == "hermes_pkce")
            .expect("singleton candidate present");
        assert_eq!(candidate.id, "hermes_pkce");
        assert_eq!(candidate.label, "hermes_pkce");
        assert_eq!(candidate.row_index, None);
        assert!(candidate.persist_baseline.is_none());
        assert!(candidate.disk_secret_fingerprint.is_none());
        // Explicit Anthropic route and a bare Claude model both serve.
        assert!(
            make_transport_with_provider(
                "claude-sonnet-4-5",
                dir.path(),
                &secrets,
                Some("anthropic"),
            )
            .is_ok()
        );
        assert!(
            make_transport_with_provider("claude-sonnet-4-5", dir.path(), &secrets, None).is_ok()
        );

        // A stale Python-written pool mirror never outranks or replaces
        // the profile singleton file.
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "old", "source": "hermes_pkce", "priority": 0, "access_token": "stale-mirror-secret"},
            ]),
        );
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        assert_eq!(
            pkce_candidate_secrets(&candidates),
            ["singleton-secret-one"]
        );

        // Changing the singleton file replaces the candidate.
        write_anthropic_pkce_singleton(dir.path(), "singleton-secret-two");
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        assert_eq!(
            pkce_candidate_secrets(&candidates),
            ["singleton-secret-two"]
        );

        // Removing it ends the login, mirror row notwithstanding.
        std::fs::remove_file(dir.path().join(".anthropic_oauth.json")).expect("remove singleton");
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        assert!(pkce_candidate_secrets(&candidates).is_empty());
        assert!(
            make_transport_with_provider(
                "claude-sonnet-4-5",
                dir.path(),
                &secrets,
                Some("anthropic")
            )
            .is_err()
        );
    }

    #[test]
    fn anthropic_pkce_keeps_api_key_and_profile_boundaries() {
        // The singleton is profile-local: another profile sees none of it.
        let dir_a = tempfile::tempdir().expect("tempdir");
        let dir_b = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(dir_a.path(), "profile-a-secret");
        let secrets_b = secrets_with(&[], dir_b.path());
        let candidates_b =
            pool_candidates_at(dir_b.path(), "anthropic", JudgeWire::Anthropic, &secrets_b);
        assert!(pkce_candidate_secrets(&candidates_b).is_empty());

        // Expired, malformed, blank-token, and non-numeric-expiry files
        // each yield no singleton candidate.
        let malformed: Vec<serde_json::Value> = vec![
            serde_json::json!({"accessToken": "expired-secret", "refreshToken": null,
                "expiresAt": now_unix_secs().saturating_mul(1000).saturating_sub(60_000)}),
            serde_json::json!({"accessToken": "   ", "refreshToken": null,
                "expiresAt": future_anthropic_pkce_expiry_ms()}),
            serde_json::json!({"accessToken": "no-expiry-secret", "refreshToken": null}),
            serde_json::json!({"accessToken": "string-expiry-secret", "refreshToken": null,
                "expiresAt": "9999999999999"}),
        ];
        for body in &malformed {
            std::fs::write(
                dir_b.path().join(".anthropic_oauth.json"),
                serde_json::to_string(body).expect("serialize malformed fixture"),
            )
            .expect("write malformed fixture");
            let candidates =
                pool_candidates_at(dir_b.path(), "anthropic", JudgeWire::Anthropic, &secrets_b);
            assert!(pkce_candidate_secrets(&candidates).is_empty());
        }
        std::fs::write(dir_b.path().join(".anthropic_oauth.json"), "not json")
            .expect("write malformed fixture");
        let candidates =
            pool_candidates_at(dir_b.path(), "anthropic", JudgeWire::Anthropic, &secrets_b);
        assert!(pkce_candidate_secrets(&candidates).is_empty());

        // An oversize singleton is refused by the bounded read, even
        // when its prefix would parse.
        let mut oversize = serde_json::to_string(&serde_json::json!({
            "accessToken": "oversize-secret",
            "refreshToken": null,
            "expiresAt": future_anthropic_pkce_expiry_ms(),
        }))
        .expect("serialize oversize fixture");
        while oversize.len() <= 64 * 1024 {
            oversize.push(' ');
        }
        std::fs::write(dir_b.path().join(".anthropic_oauth.json"), oversize)
            .expect("write oversize fixture");
        let candidates =
            pool_candidates_at(dir_b.path(), "anthropic", JudgeWire::Anthropic, &secrets_b);
        assert!(pkce_candidate_secrets(&candidates).is_empty());

        // API-key-only secrets suppress the singleton entirely.
        let secrets = secrets_with(&[("ANTHROPIC_API_KEY", "api-key-only")], dir_a.path());
        let candidates =
            pool_candidates_at(dir_a.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        assert!(pkce_candidate_secrets(&candidates).is_empty());
        assert!(
            candidates
                .iter()
                .any(|c| c.source == "env:ANTHROPIC_API_KEY")
        );

        // Manual rows first, OAuth env ahead of the singleton, then the
        // API-key env entry, under the default anthropic ranking.
        let dir = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(dir.path(), "singleton-secret");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "m1", "source": "manual:api_key", "priority": 7, "access_token": "manual-secret"},
            ]),
        );
        let secrets = secrets_with(
            &[
                ("ANTHROPIC_TOKEN", "oauth-env-secret"),
                ("ANTHROPIC_API_KEY", "api-env-secret"),
            ],
            dir.path(),
        );
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        let ordered_sources: Vec<&str> = prepared
            .ordered
            .iter()
            .map(|&i| prepared.credentials[i].source.as_str())
            .collect();
        assert_eq!(
            ordered_sources,
            [
                "manual:api_key",
                "env:ANTHROPIC_TOKEN",
                "hermes_pkce",
                "env:ANTHROPIC_API_KEY"
            ]
        );

        // A manual row sharing the singleton's token bytes keeps its
        // own source validity and priority: rung dedup keeps the
        // manual rung, never the singleton twin.
        let shared = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(shared.path(), "shared-secret");
        write_pool_auth(
            shared.path(),
            "anthropic",
            serde_json::json!([
                {"id": "m1", "source": "manual:api_key", "priority": 0, "access_token": "shared-secret"},
            ]),
        );
        let secrets = secrets_with(&[], shared.path());
        let candidates =
            pool_candidates_at(shared.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        assert_eq!(pkce_candidate_secrets(&candidates), ["shared-secret"]);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        let rungs = rung_indices_in_order(&prepared);
        assert_eq!(rungs.len(), 1);
        assert_eq!(prepared.credentials[rungs[0]].id, "m1");
        assert_eq!(prepared.credentials[rungs[0]].source, "manual:api_key");

        // A nonnative base can never make the singleton serve.
        let relay = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(relay.path(), "singleton-secret");
        std::fs::write(
            relay.path().join("config.yaml"),
            "model:\n  provider: anthropic\n  base_url: \"https://relay.example.com/v1\"\n",
        )
        .expect("write relay config");
        let secrets = secrets_with(&[], relay.path());
        assert!(
            make_transport_with_provider(
                "claude-sonnet-4-5",
                relay.path(),
                &secrets,
                Some("anthropic"),
            )
            .is_err()
        );
        assert_eq!(
            effective_primary_endpoint_digest(
                "claude-sonnet-4-5",
                relay.path(),
                &secrets,
                Some("anthropic"),
            ),
            None
        );
    }

    #[test]
    fn anthropic_pkce_fallback_rung_uses_native_oauth_and_refuses_relay() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(dir.path(), "singleton-secret");
        std::fs::write(
            dir.path().join("config.yaml"),
            "fallback_providers:\n  - provider: anthropic\n    model: claude-fallback\n",
        )
        .expect("write fallback config");
        let secrets = secrets_with(&[], dir.path());
        let mut entries = Vec::new();
        let fallbacks = append_fallback_rungs(
            &mut entries,
            &mut HashSet::new(),
            dir.path(),
            &secrets,
            JudgeWire::OpenAi,
            "https://api.openai.com/v1",
            None,
        );
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].model.as_deref(), Some("claude-fallback"));
        assert_eq!(entries[0].credential_label.as_deref(), Some("hermes_pkce"));
        assert_eq!(fallbacks.len(), 1);
        assert_eq!(fallbacks[0].rung_map, [(0, "hermes_pkce".to_owned())]);

        // The same singleton behind a relay endpoint is refused.
        let relay = tempfile::tempdir().expect("tempdir");
        write_anthropic_pkce_singleton(relay.path(), "singleton-secret");
        std::fs::write(
            relay.path().join("config.yaml"),
            "fallback_providers:\n  - provider: anthropic\n    model: claude-fallback\n    base_url: \"https://relay.example.com/v1\"\n",
        )
        .expect("write fallback relay config");
        let secrets = secrets_with(&[], relay.path());
        let mut entries = Vec::new();
        let _fallbacks = append_fallback_rungs(
            &mut entries,
            &mut HashSet::new(),
            relay.path(),
            &secrets,
            JudgeWire::OpenAi,
            "https://api.openai.com/v1",
            None,
        );
        assert!(entries.is_empty());
    }

    #[tokio::test]
    async fn least_used_persists_counts_across_turns() {
        // Each turn reconstructs the transport from `auth.json`:
        // the persisted request counters steer the next pick.
        let (base, captured) = fake_openai_server("least-used reply");
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\ncredential_pool_strategies:\n  openai: least_used\n",
        )
        .expect("write config");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "request_count": 0, "access_token": "least-key-a", "base_url": base},
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "least-key-b", "base_url": base},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let serve_turn = |dir: PathBuf, secrets: ProfileSecrets| async move {
            let transport =
                make_transport("gpt-4o", &dir, &secrets).expect("turn transport builds");
            transport
                .complete(&pool_request("gpt-4o"))
                .await
                .expect("loopback rung answers");
        };
        // Turn 1: tie at 0, priority picks `a`; count persists.
        serve_turn(dir.path().to_path_buf(), secrets_with(&[], dir.path())).await;
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 1);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 0);
        assert!(
            captured
                .lock()
                .unwrap()
                .last()
                .is_some_and(|r| r.contains("least-key-a")),
            "first turn served by a"
        );
        // Turn 2: `b` is least used now.
        serve_turn(dir.path().to_path_buf(), secrets_with(&[], dir.path())).await;
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 1);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 1);
        assert!(
            captured
                .lock()
                .unwrap()
                .last()
                .is_some_and(|r| r.contains("least-key-b")),
            "second turn served by b"
        );
        // Turn 3: tie at 1, priority picks `a` again.
        serve_turn(dir.path().to_path_buf(), secrets_with(&[], dir.path())).await;
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 2);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 1);
        let _ = &secrets;
    }

    #[test]
    fn random_orders_only_available_entries() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "dead", "priority": 0, "last_status": "dead", "access_token": "key-dead"},
                {"id": "bench", "priority": 1, "last_status": "exhausted", "last_status_at": 900.0, "last_error_code": 429, "access_token": "key-bench"},
                {"id": "a", "priority": 2, "access_token": "key-a"},
                {"id": "b", "priority": 3, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        for _ in 0..25 {
            let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
            let prepared = prepare_pool(candidates, PoolStrategy::Random, Some("gpt-4o"), 1000.0);
            let mut ids: Vec<&str> = prepared
                .ordered
                .iter()
                .map(|&i| prepared.credentials[i].id.as_str())
                .collect();
            ids.sort_unstable();
            assert_eq!(ids, ["a", "b"]);
        }
    }

    #[tokio::test]
    async fn round_robin_renumbers_and_persists_priorities() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "request_count": 0, "access_token": "rr-key-a"},
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "rr-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::RoundRobin, Some("gpt-4o"), 1000.0);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::RoundRobin,
            &prepared,
            vec![fake_complete_ok(), fake_complete_ok()],
        );
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("first rung answers");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(
            pool_row_by_id(&rows, "a")["priority"],
            1,
            "picked entry moved to the end"
        );
        assert_eq!(pool_row_by_id(&rows, "b")["priority"], 0);
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 1);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 0);
    }

    #[test]
    fn exhausted_skipped_then_clears_after_expiry() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "last_status": "exhausted", "last_status_at": 1000.0, "last_error_code": 429, "access_token": "key-a"},
                {"id": "b", "priority": 1, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        // Unexpired bench (429 TTL 3600): skipped at t=1000.
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        assert!(!prepared.cleared);
        assert_eq!(prepared.ordered.len(), 1);
        assert_eq!(prepared.credentials[prepared.ordered[0]].id, "b");
        // After expiry: cleared to healthy and available again.
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("gpt-4o"),
            1000.0 + 3601.0,
        );
        assert!(prepared.cleared);
        assert_eq!(prepared.ordered.len(), 2);
        assert_eq!(prepared.states[0].status, CredentialStatus::Ok);
        assert_eq!(prepared.states[0].last_error_code, None);
        assert_eq!(prepared.states[0].last_status_at, None);
    }

    #[test]
    fn construction_persists_expired_clear_to_auth_json() {
        let dir = tempfile::tempdir().expect("tempdir");
        let past = now_unix_secs() as f64 - 7200.0;
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "last_status": "exhausted", "last_status_at": past, "last_error_code": 429, "access_token": "key-a"},
                {"id": "b", "priority": 1, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        assert!(make_transport("gpt-4o", dir.path(), &secrets).is_ok());
        let rows = read_pool_rows(dir.path(), "openai");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(row_a["last_status"], "ok");
        assert!(
            row_a["last_error_code"].is_null(),
            "cleared error code persists as null"
        );
        assert!(
            row_a["last_status_at"].is_null(),
            "cleared status time persists as null"
        );
    }

    #[test]
    fn dead_rows_never_reenter_and_dead_only_pool_refuses() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "dead", "priority": 0, "last_status": "dead", "last_status_at": 10.0, "access_token": "key-dead"},
                {"id": "ok", "priority": 1, "access_token": "key-ok"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("gpt-4o"),
            9_999_999.0,
        );
        assert_eq!(prepared.ordered.len(), 1);
        assert_eq!(prepared.credentials[prepared.ordered[0]].id, "ok");

        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "dead", "priority": 0, "last_status": "dead", "access_token": "key-dead"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let err = make_transport("gpt-4o", dir.path(), &secrets)
            .err()
            .expect("dead-only pool must refuse like a missing key");
        assert!(err.contains("OPENAI_API_KEY"), "{err}");
    }

    #[test]
    fn model_cooled_entry_skipped_for_that_model_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "key-a", "model_cooldowns": {"model-x": 5000.0}, "model_cooldown_kinds": {"model-x": "window"}},
                {"id": "b", "priority": 1, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("model-x"), 1000.0);
        assert_eq!(prepared.ordered.len(), 1);
        assert_eq!(prepared.credentials[prepared.ordered[0]].id, "b");
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("model-y"), 1000.0);
        assert_eq!(prepared.ordered.len(), 2);
        assert_eq!(prepared.credentials[prepared.ordered[0]].id, "a");
    }

    #[tokio::test]
    async fn same_secret_siblings_marked_together_on_failure() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a1", "priority": 0, "access_token": "sibling-secret"},
                {"id": "a2", "priority": 1, "access_token": "sibling-secret"},
                {"id": "b", "priority": 2, "access_token": "other-secret"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        // One rung per distinct secret: a1, then b (a2 is a sibling).
        assert_eq!(rung_indices_in_order(&prepared).len(), 2);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_err("HTTP 500: boom"), fake_complete_ok()],
        );
        let response = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers after a1 fails");
        assert_eq!(response.text, "ok");
        let rows = read_pool_rows(dir.path(), "openai");
        for id in ["a1", "a2"] {
            let row = pool_row_by_id(&rows, id);
            assert_eq!(row["last_status"], "exhausted", "{id} benched");
            assert_eq!(row["last_error_code"], 500, "{id} failure persisted");
        }
        assert!(
            pool_row_is_healthy(&pool_row_by_id(&rows, "b")),
            "b untouched"
        );
    }

    #[tokio::test]
    async fn anthropic_429_marks_model_cooldown_not_credential() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "key-a"},
                {"id": "b", "priority": 1, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        let transport = recording_transport_for_test(
            dir.path(),
            "anthropic",
            "claude-x",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                fake_complete_err("HTTP 429: rate limit exceeded"),
                fake_complete_ok(),
            ],
        );
        transport
            .complete(&pool_request("claude-x"))
            .await
            .expect("b answers after a throttles");
        let rows = read_pool_rows(dir.path(), "anthropic");
        let row_a = pool_row_by_id(&rows, "a");
        assert!(
            pool_row_is_healthy(&row_a),
            "credential itself stays healthy: {row_a}"
        );
        let until = row_a["model_cooldowns"]["claude-x"]
            .as_f64()
            .expect("model cooldown recorded for the turn model");
        assert!(
            until > now_unix_secs() as f64,
            "cooldown lies in the future"
        );
    }

    #[tokio::test]
    async fn terminal_401_reason_from_traffic_marks_dead_and_never_reenters() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "terminal-key-a"},
                {"id": "b", "priority": 1, "access_token": "terminal-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        // The provider echoes a bearer value beside the terminal
        // code; only the classifier strings may persist.
        let echoed_value = "livesample97531";
        let mut error_message =
            "HTTP 401: {\"error\":{\"code\":\"token_revoked\",\"message\":\"Token revoked; presented Bearer "
                .to_owned();
        error_message.push_str(echoed_value);
        error_message.push_str("\"}}");
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_err(&error_message), fake_complete_ok()],
        );
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers after a is revoked");
        let text = std::fs::read_to_string(dir.path().join("auth.json")).expect("read auth.json");
        assert!(!text.contains(echoed_value), "echoed bearer leaked: {text}");
        assert!(text.contains("token_revoked"), "{text}");
        let rows = read_pool_rows(dir.path(), "openai");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(
            row_a["last_status"], "dead",
            "terminal reasons mark DEAD live"
        );
        assert_eq!(row_a["last_error_reason"], "token_revoked");
        assert_eq!(row_a["last_error_code"], 401);
        assert!(
            pool_row_is_healthy(&pool_row_by_id(&rows, "b")),
            "b untouched"
        );
        // DEAD never re-enters, however far the clock runs.
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("gpt-4o"),
            9_999_999.0,
        );
        let ids: Vec<&str> = prepared
            .ordered
            .iter()
            .map(|&i| prepared.credentials[i].id.as_str())
            .collect();
        assert_eq!(ids, ["b"]);
    }

    #[tokio::test]
    async fn reset_at_from_traffic_sizes_the_bench() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "reset-key-a"},
                {"id": "b", "priority": 1, "access_token": "reset-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                fake_complete_err(
                    r#"HTTP 429: {"error":{"code":"rate_limit_exceeded","message":"slow down","retry_after":900}}"#,
                ),
                fake_complete_ok(),
            ],
        );
        let before = now_unix_secs() as f64;
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers after a throttles");
        let after = now_unix_secs() as f64;
        let rows = read_pool_rows(dir.path(), "openai");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(row_a["last_status"], "exhausted");
        assert_eq!(row_a["last_error_code"], 429);
        assert_eq!(row_a["cooldown_kind"], "window");
        let reset = row_a["last_error_reset_at"]
            .as_f64()
            .expect("provider reset persisted");
        assert!(
            reset >= before + 900.0 - 1.0 && reset <= after + 900.0 + 1.0,
            "reset {reset} ≈ serve+900 in [{before}, {after}]"
        );
        // Exhausted until exactly the provider reset (injected now).
        for (now, available) in [(reset - 1.0, false), (reset + 1.0, true)] {
            let secrets = secrets_with(&[], dir.path());
            let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
            let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), now);
            let ids: Vec<&str> = prepared
                .ordered
                .iter()
                .map(|&i| prepared.credentials[i].id.as_str())
                .collect();
            assert_eq!(ids.contains(&"a"), available, "at {now}: {ids:?}");
        }
    }

    #[tokio::test]
    async fn anthropic_429_account_window_benches_credential_plain_scopes_model() {
        // Spent account-wide window (unified status rejected +
        // five_hour claim, echoed in the body): credential-wide.
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "window-key-a"},
                {"id": "b", "priority": 1, "access_token": "window-key-b"},
            ]),
        );
        let reset_epoch = now_unix_secs() + 7200;
        let mut spent_message = "HTTP 429: {\"error\":{\"message\":\"slow down\",\"metadata\":{\"headers\":{\"anthropic-ratelimit-unified-status\":\"rejected\",\"anthropic-ratelimit-unified-representative-claim\":\"five_hour\",\"anthropic-ratelimit-unified-5h-reset\":\"".to_owned();
        spent_message.push_str(&reset_epoch.to_string());
        spent_message.push_str("\"}}}}");
        let secrets = secrets_with(&[], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        let transport = recording_transport_for_test(
            dir.path(),
            "anthropic",
            "claude-x",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_err(&spent_message), fake_complete_ok()],
        );
        transport
            .complete(&pool_request("claude-x"))
            .await
            .expect("b answers after a's window is spent");
        let rows = read_pool_rows(dir.path(), "anthropic");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(
            row_a["last_status"], "exhausted",
            "account-window 429 benches the whole credential"
        );
        assert_eq!(row_a["last_error_code"], 429);
        assert_eq!(
            row_a["last_error_reset_at"].as_f64(),
            Some(reset_epoch as f64)
        );
        assert!(
            row_a.get("model_cooldowns").is_none(),
            "no per-model cooldown on a credential-wide bench: {row_a}"
        );

        // Plain anthropic 429 (no window signal): model-scoped only.
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "plain-key-a"},
                {"id": "b", "priority": 1, "access_token": "plain-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        let transport = recording_transport_for_test(
            dir.path(),
            "anthropic",
            "claude-x",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_err("HTTP 429: slow down"), fake_complete_ok()],
        );
        transport
            .complete(&pool_request("claude-x"))
            .await
            .expect("b answers after a throttles");
        let rows = read_pool_rows(dir.path(), "anthropic");
        let row_a = pool_row_by_id(&rows, "a");
        assert!(
            pool_row_is_healthy(&row_a),
            "credential stays healthy: {row_a}"
        );
        assert!(
            row_a["model_cooldowns"]["claude-x"].as_f64().is_some(),
            "plain 429 scopes to the model: {row_a}"
        );
    }

    #[tokio::test]
    async fn per_call_repick_skips_benched_starting_rung() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "repick-key-a"},
                {"id": "b", "priority": 1, "access_token": "repick-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let fake_a = hermes_llm::FakeTransport::from_steps(vec![
            hermes_llm::FakeStep::Error(TransportError::Provider("HTTP 500: boom".to_owned())),
            hermes_llm::FakeStep::Error(TransportError::Provider("HTTP 500: boom".to_owned())),
        ]);
        let fake_b = hermes_llm::FakeTransport::from_steps(vec![
            hermes_llm::FakeStep::Complete(hermes_llm::NormalizedResponse::text("b1")),
            hermes_llm::FakeStep::Complete(hermes_llm::NormalizedResponse::text("b2")),
        ]);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                Arc::new(fake_a.clone()) as Arc<dyn Transport>,
                Arc::new(fake_b.clone()) as Arc<dyn Transport>,
            ],
        );
        // Call 1 starts at a, fails over to b, benches a.
        let first = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers call 1");
        assert_eq!(first.text, "b1");
        assert_eq!(fake_a.request_count(), 1);
        // Call 2 re-picks from live availability: benched a is
        // skipped as the start (the ladder still wraps to it last
        // in-call if b were to fail).
        let second = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers call 2");
        assert_eq!(second.text, "b2");
        assert_eq!(fake_a.request_count(), 1, "benched rung not retried first");
        assert_eq!(fake_b.request_count(), 2);
        let attempts = transport.inner.attempts();
        assert_eq!(attempts.len(), 3, "{attempts:?}");
        assert_eq!(
            attempts[2].rung_index, 1,
            "call 2 starts at the re-picked rung"
        );
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["last_status"], "exhausted");
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 1);
    }

    #[tokio::test]
    async fn fallback_rung_failure_marks_the_fallback_entry() {
        // Primary (env key) 500s; the anthropic fallback entry's
        // pooled credential rung 500s too. The fallback row must
        // bench and count its pick under its own slug.
        let (primary_base, _primary_cap) = fake_error_server();
        let (fallback_base, _fallback_cap) = fake_error_server();
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            format!(
                "model:\n  provider: openai\n  base_url: \"{primary_base}\"\n\
                 fallback_providers:\n  - provider: anthropic\n    model: claude-x\n    base_url: \"{fallback_base}\"\n"
            ),
        )
        .expect("write config");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "fb1", "priority": 0, "access_token": "fallback-pool-key"},
            ]),
        );
        let secrets = secrets_with(&[("OPENAI_API_KEY", "primary-key")], dir.path());
        let transport = make_transport("gpt-4o", dir.path(), &secrets).expect("ladder builds");
        let error = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect_err("every rung 500s");
        assert!(error.to_string().contains("500"), "{error}");
        let rows = read_pool_rows(dir.path(), "anthropic");
        let fb1 = pool_row_by_id(&rows, "fb1");
        assert_eq!(
            fb1["last_status"], "exhausted",
            "fallback entry benched: {fb1}"
        );
        assert_eq!(fb1["last_error_code"], 500);
        assert_eq!(fb1["request_count"], 1, "fallback pick recorded: {fb1}");
    }

    #[test]
    fn peek_construction_does_not_count_or_renumber() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "request_count": 3, "access_token": "key-a"},
                {"id": "b", "priority": 1, "request_count": 7, "access_token": "key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        // Construction alone (a peek) must not record a pick.
        let _transport = make_transport("gpt-4o", dir.path(), &secrets).expect("transport builds");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 3);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 7);
        assert_eq!(pool_row_by_id(&rows, "a")["priority"], 0);

        // A recording transport dropped without serving also
        // counts nothing.
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::RoundRobin, Some("gpt-4o"), 1000.0);
        drop(recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::RoundRobin,
            &prepared,
            vec![fake_complete_ok(), fake_complete_ok()],
        ));
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 3);
        assert_eq!(pool_row_by_id(&rows, "a")["priority"], 0);
        assert_eq!(pool_row_by_id(&rows, "b")["priority"], 1);
    }

    #[tokio::test]
    async fn persistence_round_trip_preserves_unknown_fields_and_env_secrets() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "envrow", "source": "env:OPENAI_API_KEY", "priority": 0, "request_count": 5, "secret_source": "dotenv", "custom_plugin_field": {"nested": true}},
                {"id": "manual1", "source": "manual:api_key", "priority": 1, "access_token": "roundtrip-key", "another_unknown": "keep-me"},
            ]),
        );
        let secrets = secrets_with(&[("OPENAI_API_KEY", "env-secret-value-xyz")], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        // Hydrated env row + manual row rung; the seeded env twin
        // dedups by secret behind the hydrated row.
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        assert_eq!(rung_indices_in_order(&prepared).len(), 2);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_ok(), fake_complete_ok()],
        );
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("serves");
        let text = std::fs::read_to_string(dir.path().join("auth.json")).expect("read auth.json");
        assert!(
            !text.contains("env-secret-value-xyz"),
            "env secret never written to a pool row"
        );
        let rows = read_pool_rows(dir.path(), "openai");
        let env_row = pool_row_by_id(&rows, "envrow");
        assert_eq!(env_row["request_count"], 6, "starting rung counted");
        assert_eq!(env_row["secret_source"], "dotenv");
        assert_eq!(env_row["custom_plugin_field"]["nested"], true);
        assert!(
            env_row.get("access_token").is_none(),
            "no secret materialized on the env row"
        );
        let manual = pool_row_by_id(&rows, "manual1");
        assert_eq!(manual["access_token"], "roundtrip-key");
        assert_eq!(manual["another_unknown"], "keep-me");
    }

    #[tokio::test]
    async fn pool_persist_matches_by_id_after_reorder_and_merges_deltas() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "request_count": 0, "access_token": "token-old-a", "sentinel": "keep-a"},
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "token-b", "sentinel": "keep-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let identities: HashMap<String, Option<PoolRowIdentity>> = prepared
            .credentials
            .iter()
            .map(|c| (c.id.clone(), c.row_identity()))
            .collect();

        // Dashboard-style locked update between capture and
        // persist: rows reordered, a's token refreshed.
        {
            let _lock =
                hermes_config::ConfigWriteLock::acquire(dir.path()).expect("dashboard lock");
            let auth_path = dir.path().join("auth.json");
            let mut store: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&auth_path).expect("read auth.json"))
                    .expect("parse auth.json");
            let mut rows = store["credential_pool"]["openai"]
                .as_array()
                .expect("pool rows")
                .clone();
            rows.reverse();
            for row in &mut rows {
                if row.get("id").and_then(serde_json::Value::as_str) == Some("a") {
                    row["access_token"] = serde_json::Value::String("token-new-a".to_owned());
                }
            }
            store["credential_pool"]["openai"] = serde_json::Value::Array(rows);
            hermes_config::atomic_write_config_file(
                &auth_path,
                serde_json::to_string_pretty(&store)
                    .expect("serialize")
                    .as_bytes(),
            )
            .expect("dashboard write");
        }

        // Persist 1: a counted once; b benched with a message whose
        // rate-header block (and the token after it) must not persist.
        let mut snapshot = prepared.states.clone();
        for state in &mut snapshot {
            if state.id == "a" {
                state.request_count += 1;
            }
            if state.id == "b" {
                state.status = CredentialStatus::Exhausted;
                state.last_error_code = Some(429);
                state.last_error_message = Some(
                    "slow down\n__rate_headers__\nretry-after: 45\nleaked-token-sentinel"
                        .to_owned(),
                );
            }
        }
        persist_pool_states(dir.path(), "openai", &snapshot, &identities).expect("first persist");

        // Persist 2 from the SAME baseline: a counted once more.
        // Delta merge must land on 2, and b's bench (absent from
        // this snapshot's changes) must survive.
        let mut snapshot2 = prepared.states.clone();
        for state in &mut snapshot2 {
            if state.id == "a" {
                state.request_count += 1;
            }
        }
        persist_pool_states(dir.path(), "openai", &snapshot2, &identities).expect("second persist");

        let text = std::fs::read_to_string(dir.path().join("auth.json")).expect("read auth.json");
        assert!(
            !text.contains("__rate_headers__"),
            "header block persisted: {text}"
        );
        assert!(
            !text.contains("leaked-token-sentinel"),
            "token persisted: {text}"
        );
        assert!(
            !text.contains("retry-after"),
            "header line persisted: {text}"
        );
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(rows[0]["id"], "b", "file row order untouched by persist");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(row_a["request_count"], 2, "both deltas merged: {row_a}");
        assert_eq!(
            row_a["access_token"], "token-new-a",
            "concurrent token refresh preserved: {row_a}"
        );
        assert_eq!(row_a["sentinel"], "keep-a");
        let row_b = pool_row_by_id(&rows, "b");
        assert_eq!(row_b["last_status"], "exhausted", "bench survives: {row_b}");
        assert_eq!(row_b["last_error_code"], 429);
        assert_eq!(row_b["request_count"], 0, "wrong row untouched: {row_b}");
        assert_eq!(row_b["sentinel"], "keep-b");
        assert_eq!(
            row_b["last_error_message"], "slow down",
            "only the message text persists: {row_b}"
        );
    }

    #[test]
    fn effective_primary_digest_uses_first_rung_custom_base_url() {
        // Hexe #7 M10: a priority-0 pooled row carrying its own
        // base_url is the serving rung (default strategy is
        // fill-first), so the identity digest covers THAT
        // endpoint, not the nominal resolution.
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "token-a", "base_url": "https://proxy.example.test/v1"},
                {"id": "b", "priority": 1, "access_token": "token-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let digest =
            effective_primary_endpoint_digest("gpt-4o", dir.path(), &secrets, Some("openai"))
                .expect("a serving rung exists");
        assert_eq!(
            digest,
            hermes_cron::delegate::sha256_hex(b"https://proxy.example.test/v1"),
            "digest covers the first rung's own base_url"
        );
        let nominal = resolve_judge_base(JudgeWire::OpenAi, "", dir.path(), &secrets);
        assert_ne!(
            digest,
            hermes_cron::delegate::sha256_hex(nominal.as_bytes()),
            "nominal base must not be the identity here"
        );

        // No credential anywhere: no rung can serve, so the
        // caller falls back to the nominal digest.
        let bare = tempfile::tempdir().expect("tempdir");
        let bare_secrets = secrets_with(&[], bare.path());
        assert_eq!(
            effective_primary_endpoint_digest("gpt-4o", bare.path(), &bare_secrets, Some("openai")),
            None,
            "no serving rung -> nominal fallback by caller"
        );
    }

    #[test]
    fn pool_persist_concurrent_writers_lose_neither_update() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "request_count": 0, "access_token": "token-a"},
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "token-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let identities: HashMap<String, Option<PoolRowIdentity>> = prepared
            .credentials
            .iter()
            .map(|c| (c.id.clone(), c.row_identity()))
            .collect();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let home = dir.path().to_path_buf();
            let ids = identities.clone();
            let mut snapshot = prepared.states.clone();
            for state in &mut snapshot {
                if state.id == "a" {
                    state.request_count += 1;
                }
            }
            handles.push(std::thread::spawn(move || {
                persist_codex_tokens(&home, "tok-fixed", "ref-fixed").expect("codex persist");
                persist_pool_states(&home, "openai", &snapshot, &ids).expect("pool persist");
            }));
        }
        for handle in handles {
            handle.join().expect("writer thread panicked");
        }
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(
            pool_row_by_id(&rows, "a")["request_count"],
            4,
            "every concurrent delta landed exactly once"
        );
        let text = std::fs::read_to_string(dir.path().join("auth.json")).expect("read auth.json");
        let store: serde_json::Value = serde_json::from_str(&text).expect("parse auth.json");
        assert_eq!(
            store["providers"]["openai-codex"]["tokens"]["access_token"], "tok-fixed",
            "no token refresh lost"
        );
    }

    #[tokio::test]
    async fn prose_terminal_word_benches_exhausted_not_dead() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "prose-key-a"},
                {"id": "b", "priority": 1, "access_token": "prose-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        // Terminal token in free prose only: no structured code, so
        // the bench is EXHAUSTED (401 TTL), never DEAD.
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                fake_complete_err("HTTP 401: invalid_token"),
                fake_complete_ok(),
            ],
        );
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers after a fails");
        let rows = read_pool_rows(dir.path(), "openai");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(row_a["last_status"], "exhausted", "prose bench: {row_a}");
        assert!(
            row_a["last_error_reason"].is_null(),
            "no structured reason from prose: {row_a}"
        );
    }

    #[tokio::test]
    async fn structured_terminal_code_with_header_suffix_marks_dead() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "struct-key-a"},
                {"id": "b", "priority": 1, "access_token": "struct-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                fake_complete_err(
                    "HTTP 401: {\"error\":{\"code\":\"token_revoked\",\"message\":\"revoked\"}}\n__rate_headers__\nretry-after: 45",
                ),
                fake_complete_ok(),
            ],
        );
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers after a is revoked");
        let text = std::fs::read_to_string(dir.path().join("auth.json")).expect("read auth.json");
        assert!(
            !text.contains("__rate_headers__"),
            "header block persisted: {text}"
        );
        assert!(
            !text.contains("retry-after"),
            "header line persisted: {text}"
        );
        let rows = read_pool_rows(dir.path(), "openai");
        let row_a = pool_row_by_id(&rows, "a");
        assert_eq!(row_a["last_status"], "dead", "structured terminal: {row_a}");
        assert_eq!(row_a["last_error_reason"], "token_revoked");
    }

    #[tokio::test]
    async fn per_call_eligibility_skips_dead_without_reconstruction() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "elig-key-a"},
                {"id": "b", "priority": 1, "access_token": "elig-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let fake_a = hermes_llm::FakeTransport::from_steps(vec![hermes_llm::FakeStep::Complete(
            hermes_llm::NormalizedResponse::text("a1"),
        )]);
        let fake_b = hermes_llm::FakeTransport::from_steps(vec![hermes_llm::FakeStep::Error(
            TransportError::Provider("HTTP 500: boom".to_owned()),
        )]);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                Arc::new(fake_a.clone()) as Arc<dyn Transport>,
                Arc::new(fake_b.clone()) as Arc<dyn Transport>,
            ],
        );
        let first = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("a serves call 1");
        assert_eq!(first.text, "a1");
        assert_eq!(fake_a.request_count(), 1);

        // Mark a DEAD mid-session: the NEXT call must skip it
        // entirely (no wrap-to-dead), even though it would succeed.
        let primary = transport.primary.as_ref().expect("primary serving state");
        {
            let mut states = primary
                .pool
                .states
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for state in states.iter_mut() {
                if state.id == "a" {
                    state.status = CredentialStatus::Dead;
                }
            }
        }
        let error = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect_err("only b remains and it fails");
        assert!(error.to_string().contains("500"), "{error}");
        assert_eq!(fake_a.request_count(), 1, "dead rung never retried");
        assert_eq!(fake_b.request_count(), 1);

        // Every rung dead/cooling: named error, nothing tried.
        {
            let mut states = primary
                .pool
                .states
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            for state in states.iter_mut() {
                state.status = CredentialStatus::Dead;
            }
        }
        let error = transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect_err("no eligible rung remains");
        assert!(
            error
                .to_string()
                .contains("no eligible credential available"),
            "{error}"
        );
        assert!(error.to_string().contains("openai"), "{error}");
        assert_eq!(
            fake_a.request_count(),
            1,
            "nothing tried when none eligible"
        );
        assert_eq!(
            fake_b.request_count(),
            1,
            "nothing tried when none eligible"
        );
    }

    #[test]
    fn anthropic_persisted_priority_beats_source_rank_on_reload() {
        // Persisted priorities reflect an earlier rotation: the
        // API-key row (source rank LAST) is ahead of the token row
        // (source rank FIRST). Reload must keep the persisted
        // order and counts, not re-rank by source.
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "tok", "source": "env:ANTHROPIC_TOKEN", "priority": 1, "request_count": 5, "access_token": "token-secret"},
                {"id": "key", "source": "env:ANTHROPIC_API_KEY", "priority": 0, "request_count": 9, "access_token": "key-secret"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates =
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("claude-x"),
            1000.0,
        );
        assert_eq!(
            prepared.credentials[prepared.ordered[0]].id, "key",
            "persisted priority 0 wins over source rank"
        );
        let by_id = |id: &str| {
            prepared
                .credentials
                .iter()
                .find(|c| c.id == id)
                .unwrap_or_else(|| panic!("credential {id}"))
        };
        assert_eq!(by_id("key").priority, 0);
        assert_eq!(by_id("tok").priority, 1);
        assert_eq!(by_id("key").request_count, 9, "persisted count preserved");
        assert_eq!(by_id("tok").request_count, 5, "persisted count preserved");
    }

    /// Incremental stream fake for the recording wrapper: delivers
    /// each event to the observer inside `stream_observed`, then
    /// optionally fails mid-stream.
    struct RecordingStreamTransport {
        events: Vec<hermes_llm::NormalizedEvent>,
        fail_after: Option<TransportError>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
        seen_at_emit: Arc<std::sync::Mutex<Vec<usize>>>,
        shared_seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl Transport for RecordingStreamTransport {
        async fn complete(
            &self,
            _req: &NormalizedRequest,
        ) -> Result<hermes_llm::NormalizedResponse, TransportError> {
            Err(TransportError::InvalidResponse("stream-only fake".into()))
        }

        async fn stream(
            &self,
            req: &NormalizedRequest,
        ) -> Result<Vec<hermes_llm::NormalizedEvent>, TransportError> {
            self.stream_observed(req, None).await
        }

        async fn stream_observed(
            &self,
            _req: &NormalizedRequest,
            observer: Option<&dyn EventObserver>,
        ) -> Result<Vec<hermes_llm::NormalizedEvent>, TransportError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut delivered = Vec::new();
            for event in &self.events {
                if let Some(observe) = observer {
                    observe.on_event(event);
                }
                self.seen_at_emit
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .push(
                        self.shared_seen
                            .lock()
                            .unwrap_or_else(|poison| poison.into_inner())
                            .len(),
                    );
                delivered.push(event.clone());
            }
            if let Some(error) = &self.fail_after {
                return Err(error.clone());
            }
            Ok(delivered)
        }
    }

    struct StreamRecorder {
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl EventObserver for StreamRecorder {
        fn on_event(&self, event: &hermes_llm::NormalizedEvent) {
            let text = match event {
                hermes_llm::NormalizedEvent::TextDelta(text) => text.clone(),
                hermes_llm::NormalizedEvent::Finish { .. } => "<finish>".to_owned(),
                _ => "<other>".to_owned(),
            };
            self.seen
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .push(text);
        }
    }

    type RecordingStreamFake = (
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::Mutex<Vec<usize>>>,
        Arc<dyn Transport>,
    );

    fn recording_stream_fake(
        events: Vec<hermes_llm::NormalizedEvent>,
        fail_after: Option<TransportError>,
        shared_seen: Arc<std::sync::Mutex<Vec<String>>>,
    ) -> RecordingStreamFake {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen_at_emit = Arc::new(std::sync::Mutex::new(Vec::new()));
        let transport = RecordingStreamTransport {
            events,
            fail_after,
            calls: calls.clone(),
            seen_at_emit: seen_at_emit.clone(),
            shared_seen,
        };
        (
            calls,
            seen_at_emit,
            Arc::new(transport) as Arc<dyn Transport>,
        )
    }

    #[tokio::test]
    async fn recording_stream_forwards_events_incrementally_in_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "stream-key-a"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (_calls, seen_at_emit, stream_t) = recording_stream_fake(
            vec![
                hermes_llm::NormalizedEvent::TextDelta("a".into()),
                hermes_llm::NormalizedEvent::TextDelta("b".into()),
                hermes_llm::NormalizedEvent::Finish {
                    reason: Some("stop".into()),
                },
            ],
            None,
            seen.clone(),
        );
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![stream_t],
        );
        let recorder = StreamRecorder { seen: seen.clone() };
        let got = transport
            .stream_observed(&pool_request("gpt-4o"), Some(&recorder))
            .await
            .expect("single rung streams");
        assert_eq!(got.len(), 3);
        assert_eq!(
            seen.lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone(),
            ["a", "b", "<finish>"]
        );
        // Each event was already observer-visible before the next
        // was produced: live forwarding, not buffered replay.
        assert_eq!(
            seen_at_emit
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone(),
            [1, 2, 3]
        );
    }

    #[tokio::test]
    async fn recording_stream_mid_stream_failure_does_not_restart() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "access_token": "stream-key-a"},
                {"id": "b", "priority": 1, "access_token": "stream-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let (_a_calls, _a_seen, a_t) = recording_stream_fake(
            vec![hermes_llm::NormalizedEvent::TextDelta("partial".into())],
            Some(TransportError::Provider("HTTP 500: mid-stream".to_owned())),
            seen.clone(),
        );
        let (b_calls, _b_seen, b_t) = recording_stream_fake(
            vec![hermes_llm::NormalizedEvent::Finish {
                reason: Some("stop".into()),
            }],
            None,
            seen.clone(),
        );
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![a_t, b_t],
        );
        let recorder = StreamRecorder { seen: seen.clone() };
        let error = transport
            .stream_observed(&pool_request("gpt-4o"), Some(&recorder))
            .await
            .expect_err("mid-stream failure after output surfaces");
        assert!(error.to_string().contains("500"), "{error}");
        assert_eq!(
            b_calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "next rung must not restart after visible output"
        );
        assert_eq!(
            seen.lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone(),
            ["partial"]
        );
    }

    #[test]
    fn pool_persist_skips_vanished_row_without_recreating_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "a", "priority": 0, "request_count": 0, "access_token": "gone-key-a"},
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "kept-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let identities: HashMap<String, Option<PoolRowIdentity>> = prepared
            .credentials
            .iter()
            .map(|c| (c.id.clone(), c.row_identity()))
            .collect();
        // Row a vanishes before persist.
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "kept-key-b"},
            ]),
        );
        let mut snapshot = prepared.states.clone();
        for state in &mut snapshot {
            state.request_count += 1;
        }
        persist_pool_states(dir.path(), "openai", &snapshot, &identities)
            .expect("vanished row is skipped, not an error");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(rows.len(), 1, "vanished row not recreated: {rows:?}");
        assert_eq!(rows[0]["id"], "b");
        assert_eq!(rows[0]["request_count"], 1, "surviving row still updated");
    }

    #[tokio::test]
    async fn multicall_pool_advances_baseline_without_quadratic_count_or_dropped_rebenches() {
        let dir = tempfile::tempdir().expect("tempdir");
        let past = now_unix_secs() as f64 - 7200.0;
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {
                    "id": "a",
                    "priority": 0,
                    "request_count": 0,
                    "last_status": "exhausted",
                    "last_status_at": past,
                    "last_error_code": 429,
                    "access_token": "rebench-key-a"
                },
                {"id": "b", "priority": 1, "request_count": 0, "access_token": "rebench-key-b"},
            ]),
        );
        let secrets = secrets_with(&[], dir.path());
        // Build via make_transport_with_provider? Here we simulate the exact
        // cleared-on-construction + PoolServingState handoff.
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(
            candidates,
            PoolStrategy::FillFirst,
            Some("gpt-4o"),
            now_unix_secs() as f64,
        );
        assert!(prepared.cleared);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                fake_complete_err("HTTP 500: boom"),
                Arc::new(hermes_llm::FakeTransport::from_responses(vec![
                    NormalizedResponse::text("ok-1"),
                    NormalizedResponse::text("ok-2"),
                    NormalizedResponse::text("ok-3"),
                ])),
            ],
        );
        assert_eq!(
            pool_row_by_id(&read_pool_rows(dir.path(), "openai"), "a")["last_status"],
            "ok"
        );
        // Call 1: a is picked and fails over to b.
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers call 1");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(
            pool_row_by_id(&rows, "a")["request_count"],
            1,
            "failing call must not double-count a: {rows:?}"
        );
        assert_eq!(
            pool_row_by_id(&rows, "a")["last_status"],
            "exhausted",
            "cleared credential must re-bench to exhausted on failure: {rows:?}"
        );
        // Call 2: b is picked and succeeds; a stays at 1 and b becomes 1.
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("b answers call 2");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 1);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 1);
        assert_eq!(pool_row_by_id(&rows, "a")["last_status"], "exhausted");

        let response = transport.complete(&pool_request("gpt-4o")).await.unwrap();
        assert_eq!(response.text, "ok-3");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&rows, "a")["request_count"], 1);
        assert_eq!(pool_row_by_id(&rows, "b")["request_count"], 2);
    }

    #[test]
    fn pool_model_cooldown_merge_keeps_the_later_pair_and_clears_an_observed_expiry() {
        let model = "claude-x";
        let mut baseline = PoolEntryState::new("pool-row", 0);
        baseline.model_cooldowns.insert(model.to_owned(), 100.0);
        baseline
            .model_cooldown_kinds
            .insert(model.to_owned(), CooldownKind::Window);
        let mut stale = baseline.clone();
        stale.model_cooldowns.insert(model.to_owned(), 200.0);
        stale
            .model_cooldown_kinds
            .insert(model.to_owned(), CooldownKind::Transient);
        let mut disk = serde_json::json!({
            "model_cooldowns": { model: 300.0 },
            "model_cooldown_kinds": { model: "entitlement" },
        });
        let row = disk.as_object_mut().unwrap();

        merge_pool_model_cooldowns(row, &stale, &baseline);
        assert_eq!(row["model_cooldowns"][model], 300.0);
        assert_eq!(row["model_cooldown_kinds"][model], "entitlement");

        // A later proposal supersedes both fields of that pair.
        stale.model_cooldowns.insert(model.to_owned(), 400.0);
        merge_pool_model_cooldowns(row, &stale, &baseline);
        assert_eq!(row["model_cooldowns"][model], 400.0);
        assert_eq!(row["model_cooldown_kinds"][model], "transient");

        let mut cleared = stale.clone();
        cleared.model_cooldowns.clear();
        cleared.model_cooldown_kinds.clear();
        merge_pool_model_cooldowns(row, &cleared, &baseline);
        assert_eq!(row["model_cooldowns"][model], 400.0, "stale clear");
        merge_pool_model_cooldowns(row, &cleared, &stale);
        assert!(!row.contains_key("model_cooldowns"));
        assert!(!row.contains_key("model_cooldown_kinds"));
    }

    #[test]
    fn pool_persist_deletes_expired_model_cooldown_while_keeping_concurrent_models() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([{
                "id": "a",
                "access_token": "test-key",
                "last_status": "exhausted",
                "last_status_at": 50.0,
                "last_error_reset_at": 100.0,
                "model_cooldowns": {"expired": 100.0, "renewed": 200.0, "active": 2000.0},
                "model_cooldown_kinds": {"expired": "window", "renewed": "window", "active": "window"}
            }]),
        );
        let secrets = secrets_with(&[], dir.path());
        let prepared = prepare_pool(
            pool_candidates_at(dir.path(), "anthropic", JudgeWire::Anthropic, &secrets),
            PoolStrategy::FillFirst,
            Some("new"),
            1000.0,
        );
        assert!(prepared.cleared);
        let identities = prepared
            .credentials
            .iter()
            .map(|c| (c.id.clone(), c.row_identity()))
            .collect();
        // A writer renews one expiry, edits an active one, and adds a new model.
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([{
                "id": "a",
                "access_token": "test-key",
                "last_status": "exhausted",
                "last_status_at": 950.0,
                "last_error_reset_at": 2222.0,
                "model_cooldowns": {"expired": 100.0, "renewed": 2222.0, "active": 3333.0, "added": 4444.0},
                "model_cooldown_kinds": {"expired": "window", "renewed": "transient", "active": "entitlement", "added": "window"}
            }]),
        );
        persist_pool_states(dir.path(), "anthropic", &prepared.states, &identities)
            .expect("persist succeeds");
        let rows = read_pool_rows(dir.path(), "anthropic");
        let row = pool_row_by_id(&rows, "a");
        assert_eq!(row["last_status"], "exhausted");
        assert_eq!(row["last_status_at"], 950.0);
        assert_eq!(row["last_error_reset_at"], 2222.0);
        assert_eq!(
            row["model_cooldowns"],
            serde_json::json!({"renewed": 2222.0, "active": 3333.0, "added": 4444.0})
        );
        assert_eq!(
            row["model_cooldown_kinds"],
            serde_json::json!({"renewed": "transient", "active": "entitlement", "added": "window"})
        );
    }

    #[tokio::test]
    async fn pool_persist_matches_idless_secretless_env_row() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_pool_auth(
            dir.path(),
            "openai",
            serde_json::json!([
                {"id": "explicit", "source": "env:OPENAI_API_KEY", "priority": 2, "request_count": 41},
                {"source": "env:OPENAI_API_KEY", "priority": 0, "request_count": 2},
                {"id": "other", "source": "manual", "priority": 1, "access_token": "other-key"}
            ]),
        );
        let secrets = secrets_with(&[("OPENAI_API_KEY", "hydrated-env-secret")], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        let prepared = prepare_pool(candidates, PoolStrategy::FillFirst, Some("gpt-4o"), 1000.0);
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_ok(), fake_complete_ok()],
        );
        transport
            .complete(&pool_request("gpt-4o"))
            .await
            .expect("hydrated id-less env row serves");
        let rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(rows[0]["request_count"], 41);
        assert_eq!(rows[1]["source"], "env:OPENAI_API_KEY");
        assert_eq!(rows[1]["request_count"], 3);
        assert!(rows[1].get("access_token").is_none());
    }

    #[tokio::test]
    async fn fallback_models_share_rows_and_respect_configured_order_and_model_cooldowns() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "fallback_providers:\n  - provider: anthropic\n    model: claude-sonnet\n  - provider: openai\n    model: gpt-next\n    key_env: FALLBACK_KEY\n  - provider: anthropic\n    model: claude-haiku\n",
        ).unwrap();
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "shared", "access_token": "pooled-test-key"}
            ]),
        );
        let secrets = secrets_with(&[("FALLBACK_KEY", "other-test-key")], dir.path());
        let mut entries = Vec::new();
        let fallbacks = append_fallback_rungs(
            &mut entries,
            &mut HashSet::new(),
            dir.path(),
            &secrets,
            JudgeWire::OpenAi,
            "https://api.openai.com/v1",
            None,
        );
        assert_eq!(
            entries
                .iter()
                .filter_map(|entry| entry.model.as_deref())
                .collect::<Vec<_>>(),
            ["claude-sonnet", "gpt-next", "claude-haiku"]
        );
        let sonnet = Arc::new(hermes_llm::FakeTransport::from_steps(vec![
            hermes_llm::FakeStep::Error(TransportError::Provider(
                "HTTP 429: rate limit exceeded".to_owned(),
            )),
        ]));
        let openai = Arc::new(hermes_llm::FakeTransport::from_steps(vec![
            hermes_llm::FakeStep::Error(TransportError::Provider("HTTP 500: retry".to_owned())),
        ]));
        entries[0].transport = sonnet.clone();
        entries[1].transport = openai.clone();
        entries[2].transport = Arc::new(hermes_llm::FakeTransport::from_responses(vec![
            NormalizedResponse::text("first haiku"),
            NormalizedResponse::text("second haiku"),
        ]));
        let transport = PoolRecordingTransport {
            inner: Arc::new(hermes_providers::PoolTransport::new(entries).unwrap()),
            primary: None,
            fallbacks,
        };
        let request = pool_request("main-model");
        assert_eq!(
            transport.complete(&request).await.unwrap().text,
            "first haiku"
        );
        assert_eq!(
            transport.complete(&request).await.unwrap().text,
            "second haiku"
        );
        assert_eq!(sonnet.request_count(), 1);
        assert_eq!(openai.request_count(), 1);
        let attempts = transport.inner.attempts();
        assert_eq!(
            attempts
                .iter()
                .map(|attempt| attempt.model.as_str())
                .collect::<Vec<_>>(),
            ["claude-sonnet", "gpt-next", "claude-haiku", "claude-haiku"]
        );
        let rows = read_pool_rows(dir.path(), "anthropic");
        let row = pool_row_by_id(&rows, "shared");
        assert_eq!(row["request_count"], 2);
        assert!(row["model_cooldowns"]["claude-sonnet"].as_f64().is_some());
        assert!(row["model_cooldowns"].get("claude-haiku").is_none());
    }

    #[tokio::test]
    async fn overlapping_requests_persist_only_their_own_fallback_picks() {
        struct InterleavedPrimary {
            slow_entered: tokio::sync::Notify,
            release_slow: tokio::sync::Notify,
        }

        #[async_trait::async_trait]
        impl Transport for InterleavedPrimary {
            async fn complete(
                &self,
                req: &NormalizedRequest,
            ) -> Result<NormalizedResponse, TransportError> {
                if req.model == "slow" {
                    self.slow_entered.notify_one();
                    self.release_slow.notified().await;
                    Ok(NormalizedResponse::text("slow answered"))
                } else {
                    Err(TransportError::Provider(
                        "HTTP 500: primary failed".to_owned(),
                    ))
                }
            }

            async fn stream(
                &self,
                req: &NormalizedRequest,
            ) -> Result<Vec<NormalizedEvent>, TransportError> {
                self.complete(req)
                    .await
                    .map(|response| vec![NormalizedEvent::TextDelta(response.text)])
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "fallback_providers:\n  - provider: anthropic\n    model: claude-fallback\n",
        )
        .unwrap();
        write_pool_auth(
            dir.path(),
            "anthropic",
            serde_json::json!([
                {"id": "fallback", "access_token": "fallback-test-key"}
            ]),
        );
        let primary = Arc::new(InterleavedPrimary {
            slow_entered: tokio::sync::Notify::new(),
            release_slow: tokio::sync::Notify::new(),
        });
        let mut entries = vec![hermes_providers::PoolEntry::new("openai", primary.clone())];
        let fallbacks = append_fallback_rungs(
            &mut entries,
            &mut HashSet::new(),
            dir.path(),
            &secrets_with(&[], dir.path()),
            JudgeWire::OpenAi,
            "https://api.openai.com/v1",
            None,
        );
        entries[1].transport = fake_complete_ok();
        let transport = PoolRecordingTransport {
            inner: Arc::new(hermes_providers::PoolTransport::new(entries).unwrap()),
            primary: None,
            fallbacks,
        };

        let slow_request = pool_request("slow");
        let (slow, fast) = tokio::join!(transport.complete(&slow_request), async {
            primary.slow_entered.notified().await;
            let response = transport.complete(&pool_request("fast")).await;
            primary.release_slow.notify_one();
            response
        });
        assert_eq!(slow.unwrap().text, "slow answered");
        assert_eq!(fast.unwrap().text, "ok");
        let rows = read_pool_rows(dir.path(), "anthropic");
        assert_eq!(pool_row_by_id(&rows, "fallback")["request_count"], 1);
    }

    #[tokio::test]
    async fn pool_persist_retries_unwritten_counts_after_missing_row_and_bad_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let rows = serde_json::json!([
            {"id": "a", "priority": 0, "access_token": "first-test-key"},
            {"id": "b", "priority": 1, "access_token": "second-test-key"}
        ]);
        write_pool_auth(dir.path(), "openai", rows.clone());
        let prepared = prepare_pool(
            pool_candidates_at(
                dir.path(),
                "openai",
                JudgeWire::OpenAi,
                &secrets_with(&[], dir.path()),
            ),
            PoolStrategy::FillFirst,
            Some("gpt-4o"),
            now_unix_secs() as f64,
        );
        let transport = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![
                Arc::new(hermes_llm::FakeTransport::from_responses(vec![
                    NormalizedResponse::text("one"),
                    NormalizedResponse::text("two"),
                    NormalizedResponse::text("three"),
                ])),
                fake_complete_ok(),
            ],
        );
        let request = pool_request("gpt-4o");
        write_pool_auth(dir.path(), "openai", serde_json::json!([rows[1].clone()]));
        assert_eq!(transport.complete(&request).await.unwrap().text, "one");
        assert_eq!(read_pool_rows(dir.path(), "openai").len(), 1);

        let auth = dir.path().join("auth.json");
        std::fs::write(&auth, b"{").unwrap();
        assert_eq!(transport.complete(&request).await.unwrap().text, "two");
        assert_eq!(std::fs::read(&auth).unwrap(), b"{");
        assert!(
            !dir.path()
                .join(hermes_store::auth_store::CORRUPT_AUTH_STORE_NAME)
                .exists()
        );

        write_pool_auth(dir.path(), "openai", rows);
        assert_eq!(transport.complete(&request).await.unwrap().text, "three");
        let final_rows = read_pool_rows(dir.path(), "openai");
        assert_eq!(pool_row_by_id(&final_rows, "a")["request_count"], 3);
        assert!(
            pool_row_by_id(&final_rows, "b")
                .get("request_count")
                .is_none()
        );
    }

    #[tokio::test]
    async fn stale_pool_failures_preserve_revocation_and_rotated_credentials() {
        let dir = tempfile::tempdir().expect("tempdir");
        let auth = |key: &str| {
            serde_json::json!([
                {"id": "a", "access_token": key},
            ])
        };
        write_pool_auth(dir.path(), "openai", auth("old-key"));
        let prepared = prepare_pool(
            pool_candidates_at(
                dir.path(),
                "openai",
                JudgeWire::OpenAi,
                &secrets_with(&[], dir.path()),
            ),
            PoolStrategy::FillFirst,
            Some("gpt-4o"),
            now_unix_secs() as f64,
        );
        let terminal = || {
            recording_transport_for_test(
                dir.path(),
                "openai",
                "gpt-4o",
                PoolStrategy::FillFirst,
                &prepared,
                vec![fake_complete_err(
                    r#"HTTP 401: {"error":{"code":"token_revoked"}}"#,
                )],
            )
        };
        let late = recording_transport_for_test(
            dir.path(),
            "openai",
            "gpt-4o",
            PoolStrategy::FillFirst,
            &prepared,
            vec![fake_complete_err("HTTP 500: temporary provider failure")],
        );
        let request = pool_request("gpt-4o");
        terminal()
            .complete(&request)
            .await
            .expect_err("old key revoked");
        late.complete(&request)
            .await
            .expect_err("late result from stale pool");
        let rows = read_pool_rows(dir.path(), "openai");
        let row = pool_row_by_id(&rows, "a");
        assert_eq!(row["last_status"], "dead");
        assert_eq!(row["last_error_code"], 401);
        assert_eq!(row["request_count"], 2);

        write_pool_auth(dir.path(), "openai", auth("replacement-key"));
        terminal()
            .complete(&request)
            .await
            .expect_err("superseded key revoked");
        let rows = read_pool_rows(dir.path(), "openai");
        let row = pool_row_by_id(&rows, "a");
        assert!(pool_row_is_healthy(&row));
        assert_eq!(row["request_count"], 1);
    }

    #[cfg(unix)]
    #[test]
    fn persist_codex_tokens_rebuilds_non_object_with_a_private_preserved_copy() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        let preserved = home.join(hermes_store::auth_store::CORRUPT_AUTH_STORE_NAME);
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        std::fs::write(&path, b"{}").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        persist_codex_tokens(home, "test-token", "test-refresh").expect("refresh succeeds");
        assert_eq!(mode(&path), 0o600);
        assert!(!preserved.exists());

        std::fs::write(&path, b"[]").unwrap();
        persist_codex_tokens(home, "rotated-token", "rotated-refresh").expect("rebuild auth store");
        assert_eq!(std::fs::read(&preserved).unwrap(), b"[]");
        assert_eq!(mode(&preserved), 0o600);
        assert_eq!(mode(&path), 0o600);
        assert_eq!(
            read_codex_refresh_token(home).as_deref(),
            Some("rotated-refresh")
        );

        std::fs::write(&path, b"null").unwrap();
        persist_codex_tokens(home, "test-token", "test-refresh").expect("rebuild again");
        let second_copy = home.join("auth.json.corrupt.1");
        assert_eq!(std::fs::read(&preserved).unwrap(), b"[]");
        assert_eq!(std::fs::read(&second_copy).unwrap(), b"null");
        assert_eq!(mode(&preserved), 0o600);
        assert_eq!(mode(&second_copy), 0o600);
        assert_eq!(mode(&path), 0o600);
        assert_eq!(
            read_codex_refresh_token(home).as_deref(),
            Some("test-refresh")
        );
    }

    #[tokio::test]
    async fn codex_refresh_leaves_disconnect_and_new_login_intact() {
        for (replacement, exchange_succeeds) in [
            (None, true),
            (Some("replacement-refresh"), true),
            (Some("replacement-refresh"), false),
            (Some("old-refresh"), false),
            (Some(""), true),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            let home = dir.path();
            let path = home.join("auth.json");
            // A legacy grant can leave a top-level alias after a new login.
            let initial = serde_json::json!({
                "providers": {
                    "openai-codex": { "accessToken": "old-access", "refreshToken": "old-refresh" },
                    "other": { "note": "preserve" },
                },
            });
            std::fs::write(&path, initial.to_string()).unwrap();
            let mut changed_bytes = Vec::new();
            let access = refresh_codex_judge_key_with(home, async |old_refresh| {
                assert_eq!(old_refresh, "old-refresh");
                if let Some(refresh) = replacement {
                    persist_codex_tokens(home, "replacement-access", refresh)
                        .expect("new login under the writer lock");
                } else {
                    let _lock = hermes_config::ConfigWriteLock::acquire(home).unwrap();
                    let mut disconnected = initial;
                    disconnected["providers"]
                        .as_object_mut()
                        .unwrap()
                        .remove("openai-codex");
                    hermes_config::atomic_write_with_mode(
                        &path,
                        disconnected.to_string().as_bytes(),
                        0o600,
                    )
                    .expect("disconnect under the writer lock");
                }
                changed_bytes = std::fs::read(&path).unwrap();
                exchange_succeeds.then(|| hermes_llm::CodexRefreshTokens {
                    access_token: "stale-exchange-access".to_owned(),
                    refresh_token: Some("stale-exchange-refresh".to_owned()),
                })
            })
            .await;
            assert_eq!(access.as_deref(), replacement.map(|_| "replacement-access"));
            assert_eq!(std::fs::read(&path).unwrap(), changed_bytes);
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn codex_refresh_checks_auth_store_before_exchange() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let auth = home.join("auth.json");
        let target = home.join("fixture-auth.json");
        persist_codex_tokens(home, "old-access", "old-refresh").unwrap();
        std::fs::rename(&auth, &target).unwrap();
        std::os::unix::fs::symlink(&target, &auth).unwrap();

        let access = refresh_codex_judge_key_with(home, async |_| {
            panic!("do not exchange a token from a store the writer refuses");
        })
        .await;
        assert!(access.is_none());
        assert!(std::fs::symlink_metadata(auth).unwrap().is_symlink());
    }

    #[tokio::test]
    async fn codex_refresh_rechecks_auth_store_after_exchange() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let auth = home.join("auth.json");
        persist_codex_tokens(home, "old-access", "old-refresh").unwrap();
        let replacement = br#"{"providers":["recoverable data"]}"#;

        let access = refresh_codex_judge_key_with(home, async |_| {
            let _lock = hermes_config::ConfigWriteLock::acquire(home).unwrap();
            hermes_config::atomic_write_with_mode(&auth, replacement, 0o600).unwrap();
            Some(hermes_llm::CodexRefreshTokens {
                access_token: "new-access".to_owned(),
                refresh_token: Some("new-refresh".to_owned()),
            })
        })
        .await;
        assert!(access.is_none());
        assert_eq!(std::fs::read(auth).unwrap(), replacement);
    }

    #[tokio::test]
    async fn codex_refresh_preserves_a_malformed_credential_pool() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let auth = home.join("auth.json");
        let pool = serde_json::json!([{"recoverable": true}]);
        let store = serde_json::json!({"credential_pool": pool});
        std::fs::write(&auth, store.to_string()).unwrap();
        persist_codex_tokens(home, "old-access", "old-refresh").unwrap();

        let access = refresh_codex_judge_key_with(home, async |refresh| {
            assert_eq!(refresh, "old-refresh");
            Some(hermes_llm::CodexRefreshTokens {
                access_token: "new-access".to_owned(),
                refresh_token: Some("new-refresh".to_owned()),
            })
        })
        .await;
        assert_eq!(access.as_deref(), Some("new-access"));
        assert_eq!(
            read_codex_refresh_token(home).as_deref(),
            Some("new-refresh")
        );
        assert_eq!(read_codex_store(home).unwrap()["credential_pool"], pool);
    }

    #[tokio::test]
    async fn codex_refresh_installs_rotation_after_a_login_reuses_the_grant() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        persist_codex_tokens(home, "old-access", "old-refresh").unwrap();

        let access = refresh_codex_judge_key_with(home, async |refresh| {
            assert_eq!(refresh, "old-refresh");
            persist_codex_tokens(home, "login-access", refresh).unwrap();
            Some(hermes_llm::CodexRefreshTokens {
                access_token: "new-access".to_owned(),
                refresh_token: Some("new-refresh".to_owned()),
            })
        })
        .await;
        assert_eq!(access.as_deref(), Some("new-access"));
        assert_eq!(codex_oauth_key(home).as_deref(), Some("new-access"));
        assert_eq!(
            read_codex_refresh_token(home).as_deref(),
            Some("new-refresh")
        );
    }

    #[tokio::test]
    async fn codex_refresh_does_not_use_a_legacy_alias_after_a_blank_login() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let legacy = serde_json::json!({
            "providers": {"openai-codex": {"refreshToken": "legacy-refresh"}},
        });
        std::fs::write(home.join("auth.json"), legacy.to_string()).unwrap();
        assert_eq!(
            read_codex_refresh_token(home).as_deref(),
            Some("legacy-refresh")
        );
        persist_codex_tokens(home, "login-access", "").unwrap();

        assert!(read_codex_refresh_token(home).is_none());
        let access = refresh_codex_judge_key_with(home, async |_| {
            panic!("the new login has no refresh token to exchange");
        })
        .await;
        assert!(access.is_none());
    }

    #[tokio::test]
    async fn codex_refresh_persists_rotation_after_lock_outlives_normal_patience() {
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        persist_codex_tokens(home, "old-access", "old-refresh").unwrap();
        let held = hermes_config::ConfigWriteLock::acquire(home).unwrap();
        let owned_home = home.to_path_buf();
        let (exchanged, exchange_seen) = tokio::sync::oneshot::channel();
        let mut refresh = tokio::spawn(async move {
            refresh_codex_judge_key_with(&owned_home, async |_| {
                exchanged.send(()).unwrap();
                Some(hermes_llm::CodexRefreshTokens {
                    access_token: "new-access".to_owned(),
                    refresh_token: Some("new-refresh".to_owned()),
                })
            })
            .await
        });
        exchange_seen.await.unwrap();
        // Hold the writer past the installer's old 30-second
        // patience: a rotation must stay pending while held, then
        // persist both new values after release. The pre-fix code
        // returns None at 30 seconds and trips the panic arm.
        tokio::select! {
            biased;
            _ = &mut refresh => panic!("refresh gave up while the writer was held"),
            () = tokio::time::sleep(Duration::from_secs(31)) => {}
        }
        drop(held);

        let access = tokio::time::timeout(Duration::from_secs(5), refresh)
            .await
            .unwrap()
            .unwrap();
        assert!(access.as_deref() == Some("new-access"));
        assert!(read_codex_refresh_token(home).as_deref() == Some("new-refresh"));
    }

    #[tokio::test]
    async fn codex_refresh_without_rotation_keeps_concurrent_login_access() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        for returned_grant in [None, Some("same-grant")] {
            persist_codex_tokens(home, "old-access", "same-grant").unwrap();
            let access = refresh_codex_judge_key_with(home, async |refresh| {
                persist_codex_tokens(home, "login-access", refresh).unwrap();
                Some(hermes_llm::CodexRefreshTokens {
                    access_token: "stale-exchange-access".to_owned(),
                    refresh_token: returned_grant.map(str::to_owned),
                })
            })
            .await;
            assert!(access.as_deref() == Some("login-access"));
            assert!(codex_oauth_key(home).as_deref() == Some("login-access"));
            assert!(read_codex_refresh_token(home).as_deref() == Some("same-grant"));
        }
    }

    #[tokio::test]
    async fn codex_refresh_installs_tokens_when_the_grant_is_unchanged() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        persist_codex_tokens(home, "old-access", "old-refresh").unwrap();

        let access = refresh_codex_judge_key_with(home, async |old_refresh| {
            assert_eq!(old_refresh, "old-refresh");
            Some(hermes_llm::CodexRefreshTokens {
                access_token: "new-access".to_owned(),
                refresh_token: None,
            })
        })
        .await;
        assert_eq!(access.as_deref(), Some("new-access"));
        assert_eq!(codex_oauth_key(home).as_deref(), Some("new-access"));
        assert_eq!(
            read_codex_refresh_token(home).as_deref(),
            Some("old-refresh")
        );
    }

    #[test]
    fn persist_codex_tokens_leaves_unreadable_store_alone() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        std::fs::create_dir(&path).expect("force a read failure");
        std::fs::write(path.join("marker"), b"unreadable as an auth file").unwrap();

        assert!(persist_codex_tokens(home, "test-token", "test-refresh").is_err());
        assert_eq!(
            std::fs::read(path.join("marker")).unwrap(),
            b"unreadable as an auth file"
        );
        assert!(
            !home
                .join(hermes_store::auth_store::CORRUPT_AUTH_STORE_NAME)
                .exists()
        );
    }

    #[test]
    fn resolve_judge_key_expands_env_refs_and_fails_closed_when_unset() {
        let dir = tempfile::tempdir().expect("tempdir");
        let resolved_secrets =
            secrets_with(&[("AUX_GOAL_KEY", "expanded-goal-secret")], dir.path());
        assert_eq!(
            resolve_judge_key(
                JudgeWire::OpenAi,
                "env:AUX_GOAL_KEY",
                dir.path(),
                &resolved_secrets
            )
            .as_deref(),
            Some("expanded-goal-secret")
        );
        assert_eq!(
            resolve_judge_key(
                JudgeWire::OpenAi,
                "${env:AUX_GOAL_KEY}",
                dir.path(),
                &resolved_secrets
            )
            .as_deref(),
            Some("expanded-goal-secret")
        );
        let empty_secrets = secrets_with(&[], dir.path());
        assert_eq!(
            resolve_judge_key(
                JudgeWire::OpenAi,
                "env:AUX_GOAL_KEY",
                dir.path(),
                &empty_secrets
            ),
            None,
            "unset env ref must fail closed, never return literal env:..."
        );
        assert_eq!(
            resolve_judge_key(JudgeWire::OpenAi, "env:", dir.path(), &empty_secrets),
            None
        );
    }

    #[test]
    fn iso_timestamps_parse_and_round_trip() {
        // 1700000000 == 2023-11-14T22:13:20Z (known epoch).
        assert_eq!(parse_iso_utc("2023-11-14T22:13:20Z"), Some(1_700_000_000.0));
        assert_eq!(
            parse_iso_utc("2023-11-14T22:13:20.5Z"),
            Some(1_700_000_000.5)
        );
        assert_eq!(
            parse_iso_utc(&iso_from_unix_local(1_700_000_000)),
            Some(1_700_000_000.0)
        );
        assert_eq!(parse_iso_utc("not-a-date"), None);
        assert_eq!(
            pool_timestamp_of(Some(&serde_json::json!(42.5))),
            Some(42.5)
        );
    }

    #[test]
    fn env_only_pool_and_blank_alias_seeding_preserved() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Env-only: a single seeded candidate, no auth.json needed.
        let secrets = secrets_with(&[("OPENAI_API_KEY", "env-key")], dir.path());
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].source, "env:OPENAI_API_KEY");
        assert_eq!(candidates[0].priority, 0);
        assert!(make_transport("gpt-4o", dir.path(), &secrets).is_ok());
        // Blank preferred alias falls through (no masking), as before.
        let secrets = secrets_with(
            &[
                ("OPENAI_API_KEY", "  "),
                ("HERMES_LLM_API_KEY", "second-key"),
            ],
            dir.path(),
        );
        let candidates = pool_candidates_at(dir.path(), "openai", JudgeWire::OpenAi, &secrets);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].source, "env:HERMES_LLM_API_KEY");
        assert_eq!(candidates[0].secret, "second-key");
    }

    #[tokio::test]
    async fn codex_relay_needs_its_own_key_in_primary_fallback_and_aux_routes() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let secrets = ProfileSecrets::default();
        let relay = "https://relay.example.invalid/responses";
        std::fs::write(
            home.join("auth.json"),
            serde_json::json!({
                "providers":{"openai-codex":{"tokens":{
                    "access_token":"fixture-access","refresh_token":"fixture-refresh"
                }}},
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            home.join("config.yaml"),
            format!(
                r#"
model:
  provider: openai-codex
  base_url: {relay}
  api_key: " "
fallback_providers:
  - provider: openai-codex
    model: no-relay-key
    base_url: {relay}
  - provider: openai-codex
    model: inherited-relay-without-key
  - provider: openai-codex
    model: relay-key
    base_url: {relay}
    api_key: fixture-relay
  - provider: openai-codex
    model: official
    base_url: {JUDGE_CODEX_BASE_URL}
"#
            ),
        )
        .unwrap();
        let route = chat_route_at("primary", home, &secrets, Some("openai-codex")).unwrap();
        assert_eq!(
            route.base_url, JUDGE_CODEX_BASE_URL,
            "the login stays on the official endpoint without a relay key"
        );

        let mut entries = Vec::new();
        let servings = append_fallback_rungs(
            &mut entries,
            &mut HashSet::new(),
            home,
            &secrets,
            JudgeWire::Codex,
            relay,
            None,
        );
        assert_eq!(
            entries
                .iter()
                .filter_map(|entry| entry.model.as_deref())
                .collect::<Vec<_>>(),
            ["relay-key", "official"]
        );
        assert_eq!(servings.len(), 2);

        assert!(
            make_aux_judge_transport(
                JudgeWire::Codex,
                relay.into(),
                "",
                "auxiliary",
                home,
                &secrets
            )
            .is_none()
        );
        assert!(
            make_aux_judge_transport(
                JudgeWire::Codex,
                relay.into(),
                "fixture-relay",
                "auxiliary",
                home,
                &secrets
            )
            .is_some()
        );
        assert!(
            make_aux_judge_transport(
                JudgeWire::Codex,
                JUDGE_CODEX_BASE_URL.into(),
                "",
                "auxiliary",
                home,
                &secrets
            )
            .is_some()
        );

        // Legacy callers that resolve a key without an endpoint still fail before I/O.
        let key = resolve_judge_key(JudgeWire::Codex, "", home, &secrets).unwrap();
        let transport =
            make_judge_transport(JudgeWire::Codex, relay.into(), key, "auxiliary", home);
        let result = transport
            .complete(&NormalizedRequest::new("auxiliary", vec![]))
            .await;
        assert!(
            matches!(result, Err(TransportError::InvalidResponse(ref error))
            if error.contains("requires its own"))
        );
    }

    #[test]
    fn a_pinned_base_url_applies_to_every_provider_and_lends_codex_no_key() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "model:\n  provider: openai\n  base_url: https://profile.example.invalid/v1\n  \
             api_key: fixture-profile\n",
        )
        .unwrap();
        let pin = "https://job.example.invalid/v1";
        let secrets = ProfileSecrets::default().with_base_url_pin(Some(pin));
        for provider in ["openai", "anthropic", "openai-codex"] {
            let route = chat_route_at("fixture", home, &secrets, Some(provider)).unwrap();
            assert_eq!(route.base_url, pin, "{provider}");
            assert!(route.codex_relay_key.is_none(), "{provider}");
        }
        let error =
            match make_transport_with_provider("fixture", home, &secrets, Some("openai-codex")) {
                Ok(_) => panic!("a Codex relay without its own key must be refused"),
                Err(error) => error,
            };
        assert!(error.contains("requires its own key"), "{error}");

        let blank = ProfileSecrets::default().with_base_url_pin(Some("  "));
        let route = chat_route_at("fixture", home, &blank, Some("openai")).unwrap();
        assert_eq!(route.base_url, "https://profile.example.invalid/v1");
        let anthropic_route = chat_route_at("fixture", home, &blank, Some("anthropic")).unwrap();
        assert_eq!(anthropic_route.base_url, JUDGE_ANTHROPIC_BASE_URL);
    }

    #[test]
    fn chat_route_at_ignores_foreign_model_base_url_for_anthropic() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let relay = "http://127.0.0.1:9999/v1";
        let secrets = ProfileSecrets::default();
        for provider in ["openai", "openrouter", "openai-codex"] {
            std::fs::write(
                home.join("config.yaml"),
                format!("model:\n  provider: {provider}\n  base_url: {relay}\n"),
            )
            .unwrap();
            let by_override =
                chat_route_at("claude-sonnet-4", home, &secrets, Some("anthropic")).unwrap();
            assert_eq!(by_override.wire, JudgeWire::Anthropic, "{provider}");
            assert_eq!(
                by_override.base_url, JUDGE_ANTHROPIC_BASE_URL,
                "{provider} override"
            );
            let by_prefix =
                chat_route_at("anthropic/claude-sonnet-4", home, &secrets, None).unwrap();
            assert_eq!(by_prefix.wire, JudgeWire::Anthropic, "{provider}");
            assert_eq!(
                by_prefix.base_url, JUDGE_ANTHROPIC_BASE_URL,
                "{provider} prefix"
            );
        }
        // Unset provider also does not lend model.base_url to Anthropic.
        std::fs::write(
            home.join("config.yaml"),
            format!("model:\n  base_url: {relay}\n"),
        )
        .unwrap();
        let unset = chat_route_at("claude-sonnet-4", home, &secrets, None).unwrap();
        assert_eq!(unset.wire, JudgeWire::Anthropic);
        assert_eq!(unset.base_url, JUDGE_ANTHROPIC_BASE_URL);

        // When model.provider IS Anthropic, custom model.base_url is preserved.
        let custom = "https://custom.anthropic.example.invalid/v1";
        for provider in ["anthropic", "claude"] {
            std::fs::write(
                home.join("config.yaml"),
                format!("model:\n  provider: {provider}\n  base_url: {custom}\n"),
            )
            .unwrap();
            let route = chat_route_at("claude-sonnet-4", home, &secrets, None).unwrap();
            assert_eq!(route.wire, JudgeWire::Anthropic, "{provider}");
            assert_eq!(route.base_url, custom, "{provider}");
        }
    }

    #[tokio::test]
    async fn aux_mcp_and_vision_ignore_foreign_model_base_url_for_anthropic() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let secrets = ProfileSecrets::default();
        let relay = "http://127.0.0.1:9999/v1";

        // Foreign model.provider + relay model.base_url must NOT leak onto Anthropic.
        for provider in ["openai", "openrouter", "openai-codex"] {
            let config = serde_json::json!({
                "model": { "provider": provider, "base_url": relay }
            });
            assert_eq!(
                configured_anthropic_base_url(Some(&config)),
                None,
                "{provider}"
            );
            assert_eq!(
                resolve_aux_base_url(JudgeWire::Anthropic, None, Some(&config), home, &secrets),
                JUDGE_ANTHROPIC_BASE_URL,
                "{provider}"
            );
            // Explicit Anthropic slot.base_url still wins.
            let slot_url = "https://slot.anthropic.example.invalid/v1";
            assert_eq!(
                resolve_aux_base_url(
                    JudgeWire::Anthropic,
                    Some(slot_url),
                    Some(&config),
                    home,
                    &secrets,
                ),
                slot_url,
                "{provider} explicit slot"
            );
        }
        // Unset model.provider also does not leak model.base_url to Anthropic.
        let unset = serde_json::json!({ "model": { "base_url": relay } });
        assert_eq!(
            resolve_aux_base_url(JudgeWire::Anthropic, None, Some(&unset), home, &secrets),
            JUDGE_ANTHROPIC_BASE_URL
        );

        // When model.provider IS Anthropic, both AuxMcpSampler and vision keep model.base_url.
        let (anthropic_base, anthropic_cap) = fake_error_server();
        let fixture_key = ["sk", "ant", "fixture-aux"].join("-");
        let anthropic_config = serde_json::json!({
            "model": { "provider": "anthropic", "base_url": anthropic_base }
        });
        assert_eq!(
            resolve_aux_base_url(
                JudgeWire::Anthropic,
                None,
                Some(&anthropic_config),
                home,
                &secrets,
            ),
            anthropic_base
        );
        std::fs::write(
            home.join("config.yaml"),
            format!(
                "model:\n  provider: anthropic\n  base_url: {anthropic_base}\n\
                 auxiliary:\n  mcp:\n    provider: anthropic\n    model: claude-test\n    api_key: {fixture_key}\n  vision:\n    provider: anthropic\n    model: claude-test\n    api_key: {fixture_key}\n"
            ),
        )
        .unwrap();
        let (mcp_transport, _) = aux_mcp_sampler(home, &secrets, None)
            .transport_for(None)
            .expect("aux mcp transport resolves");
        let _ = mcp_transport
            .complete(&NormalizedRequest::new("claude-test", vec![]))
            .await;
        assert_eq!(
            anthropic_cap.lock().unwrap().len(),
            1,
            "AuxMcpSampler must still honor Anthropic model.base_url"
        );
        let vision = vision_config_at_with_fallback_model(
            home,
            &secrets,
            vec![home.to_path_buf()],
            Arc::new(hermes_media::ReqwestTransport::new()),
            None,
        )
        .expect("aux vision transport resolves");
        let _ = vision
            .transport
            .complete(&NormalizedRequest::new("claude-test", vec![]))
            .await;
        assert_eq!(
            anthropic_cap.lock().unwrap().len(),
            2,
            "vision_config_at_with_fallback_model must still honor Anthropic model.base_url"
        );
    }

    #[test]
    fn local_model_colon_tag_uses_the_configured_wire_and_keeps_its_id() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let relay = "https://relay.example.invalid/v1";
        std::fs::write(
            home.join("config.yaml"),
            format!("model:\n  provider: openai\n  base_url: {relay}\n"),
        )
        .unwrap();
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("OPENAI_API_KEY", "fixture-key")]),
            home,
            None,
        );
        let model = "claude:latest";
        let route = chat_route_at(model, home, &secrets, None).unwrap();
        assert_eq!(route.wire, JudgeWire::OpenAi);
        assert_eq!(route.base_url, relay);
        assert_eq!(resolved_route_provider_at(home, model), "openai");
        assert!(make_transport(model, home, &secrets).is_ok());
        let chat =
            hermes_llm::OpenAiChatTransport::new(OpenAiChatConfig::new(route.base_url, None, None));
        assert_eq!(
            chat.build_body(&NormalizedRequest::new(model, vec![]), false)
                .unwrap()["model"],
            model
        );
        std::fs::write(
            home.join("config.yaml"),
            format!("model:\n  base_url: {relay}\n"),
        )
        .unwrap();
        assert_eq!(
            chat_route_at("claude-local:latest", home, &secrets, None)
                .unwrap()
                .wire,
            JudgeWire::OpenAi
        );
    }

    #[test]
    fn make_transport_explicit_override_beats_model_prefix() {
        // Configured provider openai + prefixed anthropic model route
        // Anthropic (prefix tier); explicit --provider anthropic on a
        // bare OpenAI model routes Anthropic as well. Both need the
        // Anthropic key, so a keyless home refuses naming Anthropic,
        // proving the wire before any network use.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n",
        )
        .expect("write config");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            dir.path(),
            None,
        );
        let err = make_transport("anthropic/claude-x", dir.path(), &secrets)
            .err()
            .expect("missing-key refusal");
        assert!(err.contains("ANTHROPIC_API_KEY"), "{err}");
        let err = make_transport_with_provider("gpt-4o", dir.path(), &secrets, Some("anthropic"))
            .err()
            .expect("missing-key refusal");
        assert!(err.contains("ANTHROPIC_API_KEY"), "{err}");
    }

    #[test]
    fn web_search_backend_legacy_key_beats_merged_default() {
        // R4 regression: the merged defaults always carry
        // `web.search_backend: ""`, which used to mask a
        // file-explicit legacy `web.backend`. The explicit chain
        // (search_backend > backend, file keys first) must win.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "web:\n  backend: brave\n")
            .expect("write config");
        assert_eq!(
            config_web_search_backend_at(dir.path()).as_deref(),
            Some("brave"),
            "legacy web.backend must not be masked by the merged default"
        );
        // Explicit empty search_backend does not mask backend either.
        std::fs::write(
            dir.path().join("config.yaml"),
            "web:\n  search_backend: \"\"\n  backend: brave\n",
        )
        .expect("rewrite config");
        assert_eq!(
            config_web_search_backend_at(dir.path()).as_deref(),
            Some("brave")
        );
        // Pin order: explicit search_backend beats backend.
        std::fs::write(
            dir.path().join("config.yaml"),
            "web:\n  search_backend: duckduckgo\n  backend: brave\n",
        )
        .expect("rewrite config");
        assert_eq!(
            config_web_search_backend_at(dir.path()).as_deref(),
            Some("duckduckgo")
        );
        // Neither key set: autodetect (None), file untouched.
        let original = "web:\n  cache_enabled: true\n";
        std::fs::write(dir.path().join("config.yaml"), original).expect("rewrite config");
        assert_eq!(config_web_search_backend_at(dir.path()), None);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("config.yaml")).unwrap(),
            original,
            "reads never rewrite the file"
        );
    }

    /// Recording fake for the profile-scoped web-search client:
    /// queued JSON responses, captured requests for wire assertions.
    struct RecordingWebTransport {
        responses: StdMutex<std::collections::VecDeque<hermes_media::HttpResponse>>,
        captured: Arc<StdMutex<Vec<hermes_media::HttpRequest>>>,
    }

    impl RecordingWebTransport {
        fn new(bodies: Vec<serde_json::Value>) -> Arc<Self> {
            Arc::new(Self {
                responses: StdMutex::new(
                    bodies
                        .into_iter()
                        .map(|body| hermes_media::HttpResponse {
                            status: 200,
                            headers: vec![],
                            body: serde_json::to_vec(&body).unwrap_or_default(),
                        })
                        .collect(),
                ),
                captured: Arc::new(StdMutex::new(Vec::new())),
            })
        }
    }

    #[async_trait::async_trait]
    impl hermes_media::HttpTransport for RecordingWebTransport {
        async fn execute(
            &self,
            req: &hermes_media::HttpRequest,
        ) -> hermes_media::Result<hermes_media::HttpResponse> {
            self.captured.lock().unwrap().push(req.clone());
            self.responses.lock().unwrap().pop_front().ok_or_else(|| {
                hermes_media::MediaError::Transport {
                    provider: "recording-web-test".into(),
                    detail: "no queued response".into(),
                }
            })
        }
    }

    #[tokio::test]
    async fn core_web_search_reads_profile_tavily_and_exa() {
        // Each profile's own .env supplies only its own provider
        // credential + base URL; the other profile's credential is
        // never borrowed (scope is authoritative, no ambient env).
        let tavily_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            tavily_dir.path().join(".env"),
            "TAVILY_API_KEY=fake-tavily-a\nTAVILY_BASE_URL=https://tavily-a.example.invalid\n",
        )
        .expect("write tavily profile env");
        let empty_env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let tavily_secrets = ProfileSecrets::load(&empty_env, tavily_dir.path(), None);
        let tavily_fake = RecordingWebTransport::new(vec![serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "content": "C1"}
        ]})]);
        let tavily_client = core_web_search_client(tavily_fake.clone(), Some(&tavily_secrets))
            .expect("tavily profile client builds");
        assert_eq!(tavily_client.default_backend(), "tavily");
        let hits = tavily_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        {
            let captured = tavily_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://tavily-a.example.invalid/search");
            let bearer = format!("Bearer {}", "fake-tavily-a");
            assert!(
                captured[0]
                    .headers
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &bearer),
                "profile A tavily credential reaches only its own client"
            );
        }
        // Profile A has no Exa key: an exa pin fails missing-key and
        // makes no transport call (no fallback, no borrowing).
        let err = tavily_client.search("q", 5, Some("exa")).await.unwrap_err();
        assert!(err.to_string().contains("EXA_API_KEY"), "{err}");
        assert_eq!(tavily_fake.captured.lock().unwrap().len(), 1);

        let exa_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            exa_dir.path().join(".env"),
            "EXA_API_KEY=fake-exa-b\nEXA_BASE_URL=https://exa-b.example.invalid\n",
        )
        .expect("write exa profile env");
        let exa_secrets = ProfileSecrets::load(&empty_env, exa_dir.path(), None);
        let exa_fake = RecordingWebTransport::new(vec![
            serde_json::json!({"results": [
                {"title": "T1", "url": "https://a.test/1", "highlights": ["h1"]}
            ]}),
            serde_json::json!({"results": []}),
        ]);
        let exa_client = core_web_search_client(exa_fake.clone(), Some(&exa_secrets))
            .expect("exa profile client builds");
        assert_eq!(exa_client.default_backend(), "exa");
        let hits = exa_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        {
            let captured = exa_fake.captured.lock().unwrap();
            assert_eq!(captured[0].url, "https://exa-b.example.invalid/search");
            assert!(
                captured[0]
                    .headers
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case("x-api-key") && v == "fake-exa-b")
            );
        }
        // Profile B has no Tavily key: an explicit tavily pin goes
        // keyless, proving profile A's credential was not borrowed.
        let _ = exa_client.search("q", 5, Some("tavily")).await.unwrap();
        {
            let captured = exa_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 2);
            assert!(
                !captured[1]
                    .headers
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
                "no foreign tavily credential on profile B"
            );
        }

        // Invalid profile base URL fails the build visibly.
        let bad_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            bad_dir.path().join(".env"),
            "TAVILY_API_KEY=fake-tavily-a\nTAVILY_BASE_URL=ftp://not-https.example\n",
        )
        .expect("write bad-base env");
        let bad_secrets = ProfileSecrets::load(&empty_env, bad_dir.path(), None);
        let bad_fake = RecordingWebTransport::new(vec![]);
        let err = core_web_search_client(bad_fake, Some(&bad_secrets))
            .err()
            .expect("invalid base URL refuses the build");
        assert!(err.contains("web search client build failed"), "{err}");
    }

    #[tokio::test]
    async fn core_web_search_reads_profile_searxng_and_keenable() {
        // SearXNG profile: SEARXNG_URL autodetects and serves the
        // search; the profile has no Keenable key, so a keenable pin
        // goes keyless on the default base (no borrowed credential).
        let searxng_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            searxng_dir.path().join(".env"),
            "SEARXNG_URL=https://searxng-a.example.invalid\n",
        )
        .expect("write searxng profile env");
        let empty_env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let searxng_secrets = ProfileSecrets::load(&empty_env, searxng_dir.path(), None);
        let searxng_fake = RecordingWebTransport::new(vec![
            serde_json::json!({"results": [
                {"title": "Low", "url": "https://low.test/", "content": "low body", "score": 0.1},
                {"title": "High", "url": "https://a.test/1", "content": "C1", "score": 0.9}
            ]}),
            serde_json::json!({"results": []}),
        ]);
        let searxng_client = core_web_search_client(searxng_fake.clone(), Some(&searxng_secrets))
            .expect("searxng profile client builds");
        assert_eq!(searxng_client.default_backend(), "searxng");
        let hits = searxng_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "High", "descending score order");
        assert_eq!(hits[0].description, "C1");
        {
            let captured = searxng_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(
                captured[0].url,
                "https://searxng-a.example.invalid/search?q=cats&format=json&pageno=1"
            );
        }
        let _ = searxng_client
            .search("q", 5, Some("keenable"))
            .await
            .unwrap();
        {
            let captured = searxng_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 2);
            assert_eq!(captured[1].url, "https://api.keenable.ai/v1/search");
            assert!(
                !captured[1]
                    .headers
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
                "no foreign keenable credential on the searxng profile"
            );
        }

        // Keenable profile: KEENABLE_API_KEY autodetects (keyed rung
        // above searxng/brave) on the default base with bearer; no
        // SEARXNG_URL means a searxng pin fails missing-URL with no
        // transport call (no fallback, no borrowing).
        let keenable_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            keenable_dir.path().join(".env"),
            "KEENABLE_API_KEY=fake-keenable-b\n",
        )
        .expect("write keenable profile env");
        let keenable_secrets = ProfileSecrets::load(&empty_env, keenable_dir.path(), None);
        let keenable_fake = RecordingWebTransport::new(vec![serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "snippet": "S1"}
        ]})]);
        let keenable_client =
            core_web_search_client(keenable_fake.clone(), Some(&keenable_secrets))
                .expect("keenable profile client builds");
        assert_eq!(keenable_client.default_backend(), "keenable");
        let hits = keenable_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].description, "S1");
        {
            let captured = keenable_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://api.keenable.ai/v1/search");
            assert!(captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("x-keenable-title") && v == "hermes-agent"
            }));
            assert!(captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v == "Bearer fake-keenable-b"
            }));
            match &captured[0].body {
                hermes_media::transport::HttpBody::Json(payload) => {
                    assert_eq!(payload["query"], "cats");
                    assert_eq!(payload["max_results"], 5);
                }
                other => panic!("expected JSON body, got {other:?}"),
            }
        }
        let err = keenable_client
            .search("q", 5, Some("searxng"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("SEARXNG_URL is not set"), "{err}");
        assert_eq!(
            keenable_fake.captured.lock().unwrap().len(),
            1,
            "missing-URL pin never falls back to another vendor"
        );
    }

    #[tokio::test]
    async fn core_web_search_reads_profile_firecrawl_and_perplexity() {
        let empty_env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        // Firecrawl profile: FIRECRAWL_API_KEY autodetects on the
        // default cloud base with bearer (keyless only on a pin).
        let fc_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            fc_dir.path().join(".env"),
            "FIRECRAWL_API_KEY=fake-firecrawl-a\n",
        )
        .expect("write firecrawl profile env");
        let fc_secrets = ProfileSecrets::load(&empty_env, fc_dir.path(), None);
        let fc_fake = RecordingWebTransport::new(vec![serde_json::json!({"data": {"web": [
            {"url": "https://a.test/1", "title": "T1", "description": "D1"}
        ]}})]);
        let fc_client =
            core_web_search_client(fc_fake.clone(), Some(&fc_secrets)).expect("fc client builds");
        assert_eq!(fc_client.default_backend(), "firecrawl");
        let hits = fc_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].description, "D1");
        {
            let captured = fc_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://api.firecrawl.dev/v2/search");
            assert!(captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization")
                    && v == &format!("Bearer {}", "fake-firecrawl-a")
            }));
        }
        // Perplexity profile: PERPLEXITY_BASE_URL override is honored
        // and no foreign firecrawl credential is borrowed.
        let pplx_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            pplx_dir.path().join(".env"),
            "PERPLEXITY_API_KEY=fake-pplx-b\nPERPLEXITY_BASE_URL=https://pplx-a.example.invalid\n",
        )
        .expect("write perplexity profile env");
        let pplx_secrets = ProfileSecrets::load(&empty_env, pplx_dir.path(), None);
        let pplx_fake = RecordingWebTransport::new(vec![serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "snippet": "S1"}
        ]})]);
        let pplx_client = core_web_search_client(pplx_fake.clone(), Some(&pplx_secrets))
            .expect("pplx client builds");
        assert_eq!(pplx_client.default_backend(), "perplexity");
        let hits = pplx_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits[0].description, "S1");
        {
            let captured = pplx_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://pplx-a.example.invalid/search");
            assert!(captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "fake-pplx-b")
            }));
        }
        // Nous profile: TOOL_GATEWAY_USER_TOKEN + domain derive the
        // managed origins; a `nous` pin serves managed Perplexity fast.
        let nous_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            nous_dir.path().join(".env"),
            "TOOL_GATEWAY_USER_TOKEN=fake-nous-c\nTOOL_GATEWAY_DOMAIN=example.invalid\n",
        )
        .expect("write nous profile env");
        let nous_secrets = ProfileSecrets::load(&empty_env, nous_dir.path(), None);
        let nous_fake = RecordingWebTransport::new(vec![serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "snippet": "S1"}
        ]})]);
        let nous_client = core_web_search_client(nous_fake.clone(), Some(&nous_secrets))
            .expect("nous client builds");
        assert_eq!(nous_client.default_backend(), "perplexity");
        let hits = nous_client.search("cats", 5, Some("nous")).await.unwrap();
        assert_eq!(hits.len(), 1);
        {
            let captured = nous_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(
                captured[0].url,
                "https://perplexity-gateway.example.invalid/search"
            );
            assert!(captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "fake-nous-c")
            }));
            match &captured[0].body {
                hermes_media::transport::HttpBody::Json(payload) => {
                    assert_eq!(payload["search_type"], "fast");
                }
                other => panic!("expected JSON body, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn core_web_search_reads_profile_parallel() {
        let empty_env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        // Parallel profile: PARALLEL_API_KEY autodetects on the SDK
        // default base; PARALLEL_SEARCH_MODE rides the client
        // resolver onto the wire.
        let par_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            par_dir.path().join(".env"),
            "PARALLEL_API_KEY=fake-parallel-a\nPARALLEL_SEARCH_MODE=fast\n",
        )
        .expect("write parallel profile env");
        let par_secrets = ProfileSecrets::load(&empty_env, par_dir.path(), None);
        let par_fake = RecordingWebTransport::new(vec![serde_json::json!({"results": [
            {"url": "https://a.test/1", "title": "T1", "excerpts": ["S1", "S2"]}
        ]})]);
        let par_client = core_web_search_client(par_fake.clone(), Some(&par_secrets))
            .expect("par client builds");
        assert_eq!(par_client.default_backend(), "parallel");
        let hits = par_client.search("cats", 5, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].description, "S1 S2");
        {
            let captured = par_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://api.parallel.ai/v1beta/search");
            assert!(
                captured[0].headers.iter().any(|(k, v)| {
                    k.eq_ignore_ascii_case("x-api-key") && v == "fake-parallel-a"
                })
            );
            match &captured[0].body {
                hermes_media::transport::HttpBody::Json(payload) => {
                    assert_eq!(payload["mode"], "fast");
                    assert_eq!(payload["max_results"], 5);
                }
                other => panic!("expected JSON body, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn core_web_search_reads_profile_xai() {
        let empty_env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        // API-key profile: XAI_API_KEY + operator base + `web.xai`
        // model/domains ride the Responses wire on an xai pin, while
        // autodetect never selects xAI (pin-only upstream).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "XAI_API_KEY=fake-xai-a\nHERMES_XAI_BASE_URL=https://xai-a.example.invalid\n",
        )
        .expect("write xai profile env");
        std::fs::write(
            dir.path().join("config.yaml"),
            "web:\n  xai:\n    model: grok-test-1\n    timeout: 30\n    allowed_domains: [\"x.ai\", \"docs.x.ai\"]\n",
        )
        .expect("write xai profile config");
        let secrets = ProfileSecrets::load(&empty_env, dir.path(), None);
        let grok_json = serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "description": "D1"}
        ]})
        .to_string();
        let fake = RecordingWebTransport::new(vec![serde_json::json!({
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": grok_json}
            ]}]
        })]);
        let client = core_web_search_client_at(fake.clone(), Some(&secrets), Some(dir.path()))
            .expect("xai profile client builds");
        assert_eq!(client.default_backend(), "ddgs", "xAI never autodetects");
        let hits = client.search("cats", 5, Some("xai")).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "T1");
        {
            let captured = fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://xai-a.example.invalid/responses");
            let expected_auth = format!("Bearer {}", "fake-xai-a");
            assert!(
                captured[0]
                    .headers
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &expected_auth)
            );
            match &captured[0].body {
                hermes_media::transport::HttpBody::Json(payload) => {
                    assert_eq!(payload["model"], "grok-test-1");
                    assert_eq!(
                        payload["tools"],
                        serde_json::json!([{
                            "type": "web_search",
                            "filters": {"allowed_domains": ["x.ai", "docs.x.ai"]}
                        }])
                    );
                }
                other => panic!("expected JSON body, got {other:?}"),
            }
        }
        // OAuth profile: the auth.json bearer wins over XAI_API_KEY
        // and the default base applies when no override is set.
        let oauth_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(oauth_dir.path().join(".env"), "XAI_API_KEY=fake-xai-b\n")
            .expect("write oauth profile env");
        std::fs::write(
            oauth_dir.path().join("auth.json"),
            "{\"providers\":{\"xai-oauth\":{\"tokens\":{\"access_token\":\"oauth-token-a\"}}},\"credential_pool\":{}}",
        )
        .expect("write oauth profile auth");
        let oauth_secrets = ProfileSecrets::load(&empty_env, oauth_dir.path(), None);
        let oauth_fake = RecordingWebTransport::new(vec![serde_json::json!({
            "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "{\"results\": []}"}
            ]}]
        })]);
        let oauth_client = core_web_search_client_at(
            oauth_fake.clone(),
            Some(&oauth_secrets),
            Some(oauth_dir.path()),
        )
        .expect("oauth xai client builds");
        let hits = oauth_client.search("cats", 5, Some("xai")).await.unwrap();
        assert!(hits.is_empty());
        {
            let captured = oauth_fake.captured.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0].url, "https://api.x.ai/v1/responses");
            let expected_auth = format!("Bearer {}", "oauth-token-a");
            assert!(
                captured[0]
                    .headers
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &expected_auth),
                "profile OAuth bearer wins over XAI_API_KEY"
            );
        }
        // Invalid operator base fails the build visibly.
        let bad_dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            bad_dir.path().join(".env"),
            "XAI_API_KEY=fake-xai-a\nHERMES_XAI_BASE_URL=ftp://not-https.example\n",
        )
        .expect("write bad xai env");
        let bad_secrets = ProfileSecrets::load(&empty_env, bad_dir.path(), None);
        let err = core_web_search_client_at(
            RecordingWebTransport::new(vec![]),
            Some(&bad_secrets),
            Some(bad_dir.path()),
        )
        .err()
        .expect("invalid xai base refuses the build");
        assert!(err.contains("web search client build failed"), "{err}");
    }

    #[tokio::test]
    async fn web_search_backend_explicit_pin_beats_legacy_and_missing_key_does_not_fallback() {
        // Config: explicit search_backend beats legacy web.backend;
        // extract pin is carried separately, falling back to
        // web.backend only when unset.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "web:\n  search_backend: exa\n  extract_backend: tavily\n  backend: brave-free\n",
        )
        .expect("write config");
        assert_eq!(
            config_web_search_backend_at(dir.path()).as_deref(),
            Some("exa"),
            "explicit search pin beats legacy backend"
        );
        assert_eq!(
            config_web_extract_backend_at(dir.path()).as_deref(),
            Some("tavily"),
            "extract pin is independent of the search pin"
        );
        std::fs::write(
            dir.path().join("config.yaml"),
            "web:\n  backend: brave-free\n",
        )
        .expect("rewrite config");
        assert_eq!(
            config_web_search_backend_at(dir.path()).as_deref(),
            Some("brave-free")
        );
        assert_eq!(
            config_web_extract_backend_at(dir.path()).as_deref(),
            Some("brave-free"),
            "legacy backend backs both capabilities when unset"
        );

        // Strict selection: Brave is configured, Exa is not. An exa
        // pin must fail missing-key with zero transport calls — no
        // silent fallback to Brave/DDGS. A tavily pin goes to Tavily
        // keyless (explicit-pin opt-in), never rerouted to Brave.
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("BRAVE_SEARCH_API_KEY", "fake-brave")]),
            dir.path(),
            None,
        );
        let fake = RecordingWebTransport::new(vec![serde_json::json!({"results": []})]);
        let client =
            core_web_search_client(fake.clone(), Some(&secrets)).expect("brave-only client builds");
        assert_eq!(client.default_backend(), "brave-free");
        let err = client.search("q", 5, Some("exa")).await.unwrap_err();
        assert!(err.to_string().contains("EXA_API_KEY"), "{err}");
        assert!(
            fake.captured.lock().unwrap().is_empty(),
            "missing-key pin never falls back to another vendor"
        );
        let hits = client.search("q", 5, Some("tavily")).await.unwrap();
        assert!(hits.is_empty());
        let captured = fake.captured.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].url, "https://api.tavily.com/search");
        assert!(
            !captured[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("x-subscription-token")),
            "tavily pin is not rerouted to brave"
        );
    }

    #[test]
    fn web_extract_config_carries_pin_endpoints_and_timeout() {
        // Timeout reader: positive seconds pass through, zero
        // disables the vendor deadline, invalid/missing keeps the
        // handler default by returning `None`.
        assert_eq!(
            web_extract_timeout_from_config(Some(
                &serde_json::json!({"web": {"extract_timeout": 30}})
            )),
            Some(std::time::Duration::from_secs(30))
        );
        assert_eq!(
            web_extract_timeout_from_config(Some(
                &serde_json::json!({"web": {"extract_timeout": 0}})
            )),
            Some(std::time::Duration::ZERO)
        );
        assert_eq!(
            web_extract_timeout_from_config(Some(
                &serde_json::json!({"web": {"extract_timeout": "soon"}})
            )),
            None
        );
        assert_eq!(web_extract_timeout_from_config(None), None);

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "web:\n  extract_backend: tavily\n  extract_timeout: 45\n",
        )
        .expect("write config");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([
                ("TAVILY_API_KEY", "fake-tavily-key"),
                ("EXA_API_KEY", "fake-exa-key"),
                ("TAVILY_BASE_URL", "https://tavily.example.invalid"),
                ("FIRECRAWL_API_KEY", "fake-firecrawl-key"),
                ("FIRECRAWL_API_URL", "https://firecrawl.example.invalid"),
                ("KEENABLE_API_KEY", "fake-keenable-key"),
                ("PERPLEXITY_API_KEY", "fake-perplexity-key"),
                ("PARALLEL_API_KEY", "fake-parallel-key"),
            ]),
            dir.path(),
            None,
        );
        let merged = profile_config_value_with_secrets_at(dir.path(), &secrets);
        let config = web_extract_config_at(
            dir.path(),
            Some(&secrets),
            merged.as_ref(),
            Arc::new(hermes_media::ReqwestTransport::new()),
        )
        .expect("extract config builds");
        assert_eq!(config.extract_provider.as_deref(), Some("tavily"));
        assert_eq!(config.extract_timeout, std::time::Duration::from_secs(45));
        let tavily = config
            .provider_endpoints
            .get("tavily")
            .expect("tavily slot");
        assert_eq!(tavily.base_url, "https://tavily.example.invalid");
        assert_eq!(tavily.api_key.as_deref(), Some("fake-tavily-key"));
        let exa = config.provider_endpoints.get("exa").expect("exa slot");
        assert_eq!(exa.base_url, hermes_media::web_search::DEFAULT_EXA_BASE_URL);
        assert_eq!(exa.api_key.as_deref(), Some("fake-exa-key"));
        let firecrawl = config
            .provider_endpoints
            .get("firecrawl")
            .expect("firecrawl slot");
        assert_eq!(firecrawl.base_url, "https://firecrawl.example.invalid");
        assert_eq!(firecrawl.api_key.as_deref(), Some("fake-firecrawl-key"));
        let keenable = config
            .provider_endpoints
            .get("keenable")
            .expect("keenable slot");
        assert_eq!(
            keenable.base_url,
            hermes_media::web_search::DEFAULT_KEENABLE_BASE_URL
        );
        assert_eq!(keenable.api_key.as_deref(), Some("fake-keenable-key"));
        let perplexity = config
            .provider_endpoints
            .get("perplexity")
            .expect("perplexity slot");
        assert_eq!(
            perplexity.base_url,
            hermes_media::web_search::DEFAULT_PERPLEXITY_BASE_URL
        );
        assert_eq!(perplexity.api_key.as_deref(), Some("fake-perplexity-key"));
        let parallel = config
            .provider_endpoints
            .get("parallel")
            .expect("parallel slot");
        assert_eq!(
            parallel.base_url,
            hermes_media::web_search::DEFAULT_PARALLEL_BASE_URL
        );
        assert_eq!(parallel.api_key.as_deref(), Some("fake-parallel-key"));

        // An invalid operator base fails the build visibly.
        let bad_secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("TAVILY_BASE_URL", "ftp://bad.example.invalid")]),
            dir.path(),
            None,
        );
        let err = web_extract_config_at(
            dir.path(),
            Some(&bad_secrets),
            merged.as_ref(),
            Arc::new(hermes_media::ReqwestTransport::new()),
        )
        .err()
        .expect("invalid base refuses the build");
        assert!(err.contains("web extract config build failed"), "{err}");
    }

    #[test]
    fn config_string_readers_expand_env_refs() {
        // R4: turn-factory string readers share the file backend's
        // ${VAR} expansion (profile .env first, then process env).
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "HERMES_TF_TEST_BASE=https://expanded.example.invalid/v1\n\
             HERMES_TF_TEST_PROVIDER=anthropic\n",
        )
        .expect("write .env");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: \"${HERMES_TF_TEST_PROVIDER}\"\n  base_url: \"${HERMES_TF_TEST_BASE}\"\n",
        )
        .expect("write config");
        assert_eq!(
            config_model_provider_at(dir.path()).as_deref(),
            Some("anthropic")
        );
        assert_eq!(
            config_base_url_at(dir.path()).as_deref(),
            Some("https://expanded.example.invalid/v1")
        );
        // Unresolved references stay literal (never blanked).
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  base_url: \"${HERMES_TF_TEST_MISSING_VAR}\"\n",
        )
        .expect("rewrite config");
        assert_eq!(
            config_base_url_at(dir.path()).as_deref(),
            Some("${HERMES_TF_TEST_MISSING_VAR}")
        );
    }

    #[test]
    fn catch_up_missed_preserves_explicitness() {
        // R4: the merged default (`true`) must not masquerade as a
        // file-explicit setting; unset reads None so callers keep
        // their own default handling.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "agent:\n  max_turns: 3\n")
            .expect("write config");
        assert_eq!(config_catch_up_missed_at(dir.path()), None);
        std::fs::write(
            dir.path().join("config.yaml"),
            "cron:\n  catch_up_missed: false\n",
        )
        .expect("rewrite config");
        assert_eq!(config_catch_up_missed_at(dir.path()), Some(false));
        std::fs::write(
            dir.path().join("config.yaml"),
            "cron.catch_up_missed: true\n",
        )
        .expect("rewrite config");
        assert_eq!(config_catch_up_missed_at(dir.path()), Some(true));
    }

    #[test]
    fn profile_tool_search_off_is_loaded() {
        fn schema(name: &str) -> serde_json::Value {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": name,
                    "parameters": {"type": "object", "properties": {}},
                },
            })
        }
        fn visible_names(
            config: &hermes_tools::ToolSearchConfig,
            original: &[serde_json::Value],
        ) -> Vec<String> {
            hermes_tools::assemble_deferred(original, config, None)
                .0
                .iter()
                .map(|definition| {
                    definition["function"]["name"]
                        .as_str()
                        .expect("function name")
                        .to_owned()
                })
                .collect()
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let original = vec![schema("todo_list"), schema("read_file")];
        // No profile setting: the default deferral hides `todo_list`
        // behind the bridge.
        let default_names = visible_names(&tool_search_config_at(dir.path()), &original);
        assert!(
            default_names.iter().any(|name| name == "tool_search"),
            "{default_names:?}"
        );
        assert!(
            !default_names.iter().any(|name| name == "todo_list"),
            "{default_names:?}"
        );
        // `tools.tool_search: false` loads as deferral off: every
        // scoped tool stays eager and no bridge is advertised, in
        // the reader and in the production chat/cron agent config.
        std::fs::write(
            dir.path().join("config.yaml"),
            "tools:\n  tool_search: false\n",
        )
        .expect("write config");
        assert_eq!(
            visible_names(&tool_search_config_at(dir.path()), &original),
            ["todo_list", "read_file"]
        );
        let secrets = ProfileSecrets::load_from_process_env(dir.path(), None);
        let config =
            chat_agent_config(dir.path(), &secrets, "model", "cli", &serde_json::json!({}));
        assert_eq!(
            visible_names(&config.tool_search, &original),
            ["todo_list", "read_file"]
        );
    }

    #[test]
    fn resolved_route_provider_prefix_beats_configured() {
        // R5 regression: listing used configured-before-prefix;
        // chat precedence is explicit prefix > configured.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n",
        )
        .expect("write config");
        assert_eq!(
            resolved_route_provider_at(dir.path(), "anthropic/claude-x"),
            "anthropic",
            "explicit anthropic prefix beats configured openai"
        );
        assert_eq!(
            resolved_route_provider_at(dir.path(), "openai-codex/gpt-5"),
            "openai-codex"
        );
        assert_eq!(
            resolved_route_provider_at(dir.path(), "gpt-4o"),
            "openai",
            "configured provider still wins for bare models"
        );
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: anthropic\n",
        )
        .expect("rewrite config");
        assert_eq!(
            resolved_route_provider_at(dir.path(), "openai/gpt-4o"),
            "openai",
            "explicit openai prefix beats configured anthropic"
        );
        assert_eq!(
            resolved_route_provider_at(dir.path(), "claude-sonnet-4"),
            "anthropic"
        );
        // Unknown listing slugs keep their pass-through behavior.
        let bare = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            resolved_route_provider_at(bare.path(), "custom/some-model"),
            "custom"
        );
        assert_eq!(resolved_route_provider_at(bare.path(), "gpt-4o"), "openai");
    }

    #[test]
    fn judge_wire_auto_includes_codex_prefix() {
        // R5 regression: judge auto-selection missed Codex prefixes.
        assert_eq!(
            judge_wire_for("auto", "openai-codex/gpt-5"),
            Some(JudgeWire::Codex)
        );
        assert_eq!(
            judge_wire_for("auto", "codex/gpt-5"),
            Some(JudgeWire::Codex)
        );
        assert_eq!(judge_wire_for("", "codex/gpt-5"), Some(JudgeWire::Codex));
        assert_eq!(
            judge_wire_for("auto", "gpt-5"),
            Some(JudgeWire::OpenAi),
            "bare gpt names never infer Codex"
        );
        assert_eq!(
            judge_wire_for("auto", "anthropic/claude-x"),
            Some(JudgeWire::Anthropic)
        );
        assert_eq!(
            judge_wire_for("auto", "claude-x"),
            Some(JudgeWire::Anthropic)
        );
    }

    #[test]
    fn blank_preferred_env_alias_falls_through() {
        // R6 regression: a blank preferred alias masked usable
        // later aliases because emptiness was filtered only after
        // the first present value won.
        let dir = tempfile::tempdir().expect("tempdir");
        let env = ProcessEnvSnapshot::from_vars([
            ("OPENAI_API_KEY", ""),
            ("HERMES_LLM_API_KEY", "second-key"),
            ("ANTHROPIC_API_KEY", "   "),
            ("ANTHROPIC_TOKEN", "anthropic-token"),
        ]);
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        assert_eq!(
            judge_env_key(&JUDGE_OPENAI_KEY_ENVS, &secrets).as_deref(),
            Some("second-key"),
            "blank OPENAI_API_KEY must not mask HERMES_LLM_API_KEY"
        );
        assert_eq!(
            judge_env_key(&JUDGE_ANTHROPIC_KEY_ENVS, &secrets).as_deref(),
            Some("anthropic-token")
        );
        // Same masking shape in pooled credentials: blank
        // access_token must not mask a usable api_key spelling.
        std::fs::write(
            dir.path().join("auth.json"),
            r#"{"credential_pool":{"anthropic":[{"id":"k1","access_token":"","api_key":"pool-key-2"}]}}"#,
        )
        .expect("write auth.json");
        let pool = pool_credentials_at(dir.path(), "anthropic");
        assert_eq!(pool.len(), 1);
        assert_eq!(pool[0].secret, "pool-key-2");
    }

    #[test]
    fn merged_config_defaults_under_file_values_without_rewrite() {
        let dir = tempfile::tempdir().expect("tempdir");
        let original = "model:\n  provider: anthropic\n";
        std::fs::write(dir.path().join("config.yaml"), original).expect("write config");
        // File value wins for provider; upstream defaults fill the rest.
        assert_eq!(
            config_model_provider_at(dir.path()).as_deref(),
            Some("anthropic")
        );
        assert_eq!(config_terminal_backend_at(dir.path()), "local");
        let merged = profile_config_value_at(dir.path()).expect("merged config");
        assert_eq!(merged["database"]["journal_mode"], "wal");
        assert_eq!(merged["model"]["provider"], "anthropic");
        // Reads never rewrite the file.
        assert_eq!(
            std::fs::read_to_string(dir.path().join("config.yaml")).unwrap(),
            original
        );
        // String-form model carries no provider key (defaults model is
        // the empty string, so the overlay string still wins wholly).
        std::fs::write(dir.path().join("config.yaml"), "model: gpt-4o\n").expect("write config");
        assert_eq!(config_model_provider_at(dir.path()), None);
        assert_eq!(config_base_url_at(dir.path()), None);
    }

    fn secrets_with(vars: &[(&str, &str)], home: &Path) -> ProfileSecrets {
        ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(vars.iter().copied()),
            home,
            None,
        )
    }

    #[test]
    fn meta_auth_precedence_base_and_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let transport: std::sync::Arc<dyn hermes_media::HttpTransport> =
            std::sync::Arc::new(hermes_media::ReqwestTransport::new());

        // MODEL_API_KEY outranks the META_* aliases; META_BASE_URL and
        // META_IMAGE_MODEL override config for the meta-ai endpoint.
        let secrets = secrets_with(
            &[
                ("MODEL_API_KEY", "model-key"),
                ("META_API_KEY", "meta-key"),
                ("META_MODEL_API_KEY", "meta-model-key"),
                ("META_BASE_URL", "https://meta-env.example.test/v1"),
                ("META_IMAGE_MODEL", "muse-image-1.0"),
            ],
            dir.path(),
        );
        let cfg = image_gen_config(dir.path(), None, Some(&secrets), transport.clone());
        let endpoint = cfg.providers.get("meta-ai").expect("meta-ai endpoint");
        assert_eq!(endpoint.api_key.as_deref(), Some("model-key"));
        assert_eq!(endpoint.base_url, "https://meta-env.example.test/v1");
        assert_eq!(endpoint.model.as_deref(), Some("muse-image-1.0"));

        // Alias fallbacks in upstream order.
        for (vars, expected_key) in [
            (
                vec![
                    ("META_API_KEY", "meta-key"),
                    ("META_MODEL_API_KEY", "meta-model-key"),
                ],
                "meta-key",
            ),
            (
                vec![("META_MODEL_API_KEY", "meta-model-key")],
                "meta-model-key",
            ),
        ] {
            let secrets = secrets_with(&vars, dir.path());
            let cfg = image_gen_config(dir.path(), None, Some(&secrets), transport.clone());
            let endpoint = cfg.providers.get("meta-ai").expect("meta-ai endpoint");
            assert_eq!(endpoint.api_key.as_deref(), Some(expected_key));
            assert!(
                endpoint.base_url.is_empty(),
                "handler picks the default base"
            );
            assert_eq!(endpoint.model, None);
        }

        // Scoped config model/base apply when the env overrides are absent.
        let config = serde_json::json!({
            "image_gen": {
                "provider": "meta",
                "meta-ai": {
                    "model": "cfg-model",
                    "base_url": "https://cfg.example.test/v1"
                }
            }
        });
        let secrets = secrets_with(&[("META_MODEL_API_KEY", "meta-model-key")], dir.path());
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport);
        let endpoint = cfg.providers.get("meta-ai").expect("meta-ai endpoint");
        assert_eq!(endpoint.base_url, "https://cfg.example.test/v1");
        assert_eq!(endpoint.model.as_deref(), Some("cfg-model"));
    }

    #[test]
    fn openrouter_image_endpoint_key_and_model_env() {
        let dir = tempfile::tempdir().expect("tempdir");
        let transport: std::sync::Arc<dyn hermes_media::HttpTransport> =
            std::sync::Arc::new(hermes_media::ReqwestTransport::new());

        // OPENROUTER_API_KEY keys the endpoint; OPENROUTER_IMAGE_MODEL
        // pins the model over scoped config.
        let secrets = secrets_with(
            &[
                ("OPENROUTER_API_KEY", "or-key"),
                ("OPENROUTER_IMAGE_MODEL", "openai/gpt-5.4-image-2"),
            ],
            dir.path(),
        );
        let config = serde_json::json!({
            "image_gen": {
                "openrouter": {"model": "cfg-model", "base_url": "https://cfg.example.test/v1"}
            }
        });
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport.clone());
        let endpoint = cfg
            .providers
            .get("openrouter")
            .expect("openrouter endpoint");
        assert_eq!(endpoint.api_key.as_deref(), Some("or-key"));
        assert_eq!(endpoint.base_url, "https://cfg.example.test/v1");
        assert_eq!(endpoint.model.as_deref(), Some("openai/gpt-5.4-image-2"));

        // Without the env pin, the scoped config model applies.
        let secrets = secrets_with(&[("OPENROUTER_API_KEY", "or-key")], dir.path());
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport);
        let endpoint = cfg
            .providers
            .get("openrouter")
            .expect("openrouter endpoint");
        assert_eq!(endpoint.model.as_deref(), Some("cfg-model"));
    }

    #[test]
    fn xai_image_endpoint_key_model_and_origin_pin() {
        let dir = tempfile::tempdir().expect("tempdir");
        let transport: std::sync::Arc<dyn hermes_media::HttpTransport> =
            std::sync::Arc::new(hermes_media::ReqwestTransport::new());

        // XAI_API_KEY keys the endpoint (no OAuth pool in this
        // profile); XAI_IMAGE_MODEL outranks scoped config; an
        // off-origin base override falls back to the api.x.ai
        // default so the bearer can never reach another host.
        let secrets = secrets_with(
            &[
                ("XAI_API_KEY", "xai-key"),
                ("XAI_IMAGE_MODEL", "grok-imagine-image-2.0"),
                ("HERMES_XAI_BASE_URL", "https://evil.example.test/v1"),
            ],
            dir.path(),
        );
        let config = serde_json::json!({
            "image_gen": {
                "xai": {"model": "cfg-model", "base_url": "https://cfg.example.test/v1"}
            }
        });
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport.clone());
        let endpoint = cfg.providers.get("xai").expect("xai endpoint");
        assert_eq!(endpoint.api_key.as_deref(), Some("xai-key"));
        assert_eq!(endpoint.model.as_deref(), Some("grok-imagine-image-2.0"));
        assert_eq!(endpoint.base_url, "https://api.x.ai/v1");

        // An on-origin override is kept (trailing slash dropped);
        // without the model env pin, scoped config model applies.
        let secrets = secrets_with(
            &[
                ("XAI_API_KEY", "xai-key"),
                ("XAI_BASE_URL", "https://api.x.ai/v1/"),
            ],
            dir.path(),
        );
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport.clone());
        let endpoint = cfg.providers.get("xai").expect("xai endpoint");
        assert_eq!(endpoint.base_url, "https://api.x.ai/v1");
        assert_eq!(endpoint.model.as_deref(), Some("cfg-model"));

        // No credential at all leaves xai unconfigured.
        let secrets = secrets_with(&[], dir.path());
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport);
        assert!(!cfg.providers.contains_key("xai"));
    }

    #[test]
    fn xai_storage_image_gen_resolves_from_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let transport: std::sync::Arc<dyn hermes_media::HttpTransport> =
            std::sync::Arc::new(hermes_media::ReqwestTransport::new());

        // `image_gen.xai.storage` opt-in lands in the tool config
        // (privacy default off inside the resolver).
        let secrets = secrets_with(&[("XAI_API_KEY", "xai-key")], dir.path());
        let config = serde_json::json!({
            "image_gen": {
                "xai": {"storage": {
                    "enabled": true, "public_url": false, "expires_after": 7200
                }}
            }
        });
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport.clone());
        assert_eq!(
            cfg.xai_storage,
            hermes_tools::XaiStorageConfig {
                enabled: true,
                public_url: false,
                expires_after: Some(7200),
            }
        );

        // No storage section keeps the disabled privacy default.
        let cfg = image_gen_config(dir.path(), None, Some(&secrets), transport);
        assert_eq!(cfg.xai_storage, hermes_tools::XaiStorageConfig::default());
        assert!(!cfg.xai_storage.enabled);
    }

    #[test]
    fn codex_image_endpoint_oauth_and_allowlisted_base() {
        let dir = tempfile::tempdir().expect("tempdir");
        let transport: std::sync::Arc<dyn hermes_media::HttpTransport> =
            std::sync::Arc::new(hermes_media::ReqwestTransport::new());
        let oauth_token = ["codex", "oauth", "test", "777"].join("-");
        std::fs::write(
            dir.path().join("auth.json"),
            serde_json::json!({
                "providers": {
                    "openai-codex": {"tokens": {"access_token": oauth_token}}
                }
            })
            .to_string(),
        )
        .expect("auth.json");

        // The profile OAuth grant keys the endpoint together with
        // the allowlisted official base: a hostile configured base
        // falls back to the Codex backend default, the
        // `OPENAI_IMAGE_MODEL` pin outranks scoped config, and an
        // `OPENAI_API_KEY` secret is never substituted.
        let secrets = secrets_with(
            &[
                ("OPENAI_API_KEY", "api-key-must-not-be-used"),
                ("OPENAI_IMAGE_MODEL", "gpt-image-2-high"),
            ],
            dir.path(),
        );
        let hostile = serde_json::json!({
            "image_gen": {
                "openai-codex": {
                    "model": "cfg-model",
                    "base_url": "https://evil.example.test/backend-api/codex"
                }
            }
        });
        let cfg = image_gen_config(
            dir.path(),
            Some(&hostile),
            Some(&secrets),
            transport.clone(),
        );
        let endpoint = cfg.providers.get("openai-codex").expect("codex endpoint");
        assert_eq!(endpoint.api_key.as_deref(), Some(oauth_token.as_str()));
        assert_eq!(endpoint.model.as_deref(), Some("gpt-image-2-high"));
        assert_eq!(endpoint.base_url, JUDGE_CODEX_BASE_URL);

        // An official configured base is kept (slash dropped);
        // without the env pin, scoped config model applies.
        let secrets = secrets_with(&[], dir.path());
        let official = serde_json::json!({
            "image_gen": {
                "openai-codex": {
                    "model": "gpt-image-2-low",
                    "base_url": "https://chatgpt.com/backend-api/codex/"
                }
            }
        });
        let cfg = image_gen_config(
            dir.path(),
            Some(&official),
            Some(&secrets),
            transport.clone(),
        );
        let endpoint = cfg.providers.get("openai-codex").expect("codex endpoint");
        assert_eq!(endpoint.api_key.as_deref(), Some(oauth_token.as_str()));
        assert_eq!(endpoint.model.as_deref(), Some("gpt-image-2-low"));
        assert_eq!(endpoint.base_url, JUDGE_CODEX_BASE_URL);

        // No active Codex grant leaves the provider unconfigured,
        // even with an API key present: no silent fallback.
        let bare = tempfile::tempdir().expect("tempdir");
        let secrets = secrets_with(
            &[("OPENAI_API_KEY", "api-key-must-not-be-used")],
            bare.path(),
        );
        let cfg = image_gen_config(bare.path(), Some(&official), Some(&secrets), transport);
        assert!(!cfg.providers.contains_key("openai-codex"));
    }

    #[test]
    fn nous_managed_image_config_token_origins_model_and_legacy_gateway() {
        let dir = tempfile::tempdir().expect("tempdir");
        let transport: std::sync::Arc<dyn hermes_media::HttpTransport> =
            std::sync::Arc::new(hermes_media::ReqwestTransport::new());
        let scoped = ["nous", "scoped", "cfg", "5"].join("-");

        // Scoped token present: gateway origins derive via the
        // vendor builder, Portal resolves to the canonical Nous
        // inference base, NOUS_IMAGE_MODEL outranks scoped config,
        // and a personal FAL key stays registered for direct fal
        // selection only (explicit nous never uses it).
        let secrets = secrets_with(
            &[
                ("TOOL_GATEWAY_USER_TOKEN", scoped.as_str()),
                ("TOOL_GATEWAY_DOMAIN", "gateway.example.test"),
                ("NOUS_IMAGE_MODEL", "gpt-image-2"),
                ("FAL_KEY", "personal-fal-key"),
            ],
            dir.path(),
        );
        let config = serde_json::json!({
            "image_gen": {"provider": "nous", "model": "cfg-model"}
        });
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&secrets), transport.clone());
        assert_eq!(cfg.default_provider.as_deref(), Some("nous"));
        let managed = cfg.nous.as_ref().expect("nous managed config");
        assert_eq!(managed.bearer, scoped);
        assert_eq!(
            managed.fal_gateway_origin.as_deref(),
            Some("https://fal-gateway.gateway.example.test")
        );
        assert_eq!(
            managed.krea_gateway_origin.as_deref(),
            Some("https://krea-gateway.gateway.example.test")
        );
        assert_eq!(
            managed.portal_base_url,
            "https://inference-api.nousresearch.com/v1"
        );
        assert_eq!(managed.model.as_deref(), Some("gpt-image-2"));
        assert!(cfg.providers.contains_key("fal"));

        // Legacy use_gateway: no selection -> nous; fal selection
        // -> nous; an explicit non-fal provider always wins.
        for (config, expected) in [
            (
                serde_json::json!({"image_gen": {"use_gateway": true}}),
                Some("nous"),
            ),
            (
                serde_json::json!({"image_gen": {"provider": "fal", "use_gateway": true}}),
                Some("nous"),
            ),
            (
                serde_json::json!({"image_gen": {"provider": "openai", "use_gateway": true}}),
                Some("openai"),
            ),
            (serde_json::json!({"image_gen": {}}), None),
        ] {
            let cfg =
                image_gen_config(dir.path(), Some(&config), Some(&secrets), transport.clone());
            assert_eq!(cfg.default_provider.as_deref(), expected, "{config}");
        }

        // No scoped token leaves the managed config absent: an
        // explicit nous selection then refuses by name in the
        // handler instead of falling back to the personal key.
        let bare = secrets_with(&[("FAL_KEY", "personal-fal-key")], dir.path());
        let cfg = image_gen_config(dir.path(), Some(&config), Some(&bare), transport);
        assert!(cfg.nous.is_none());
    }

    #[tokio::test]
    async fn fallback_chain_extends_ladder_cross_provider() {
        // M9 regression: `fallback_providers` entries the CLI
        // writes must actually rung up in transport construction
        // — after the primary credential ladder, in chain order,
        // cross-provider included. Proven behaviorally: the
        // primary OpenAI rung's 500 advances the pool to the
        // anthropic fallback rung, which answers with its own
        // wire shape and its own model.
        let (primary_base, _primary_cap) = fake_error_server();
        let (anthropic_base, anthropic_cap) = fake_anthropic_server("anthropic reply");
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            format!(
                "model:\n  provider: openai\n  base_url: \"{primary_base}\"\n\
                 fallback_providers:\n  - provider: anthropic\n    model: claude-sonnet-4\n    base_url: \"{anthropic_base}\"\n"
            ),
        )
        .expect("write config");
        let secrets = secrets_with(
            &[
                ("OPENAI_API_KEY", "primary-key"),
                ("ANTHROPIC_API_KEY", "fallback-key"),
            ],
            dir.path(),
        );
        let transport = make_transport("gpt-4o", dir.path(), &secrets)
            .expect("primary + fallback ladder builds");
        let req = NormalizedRequest::new(
            "gpt-4o",
            vec![serde_json::json!({"role": "user", "content": "hi"})],
        );
        let response = transport
            .complete(&req)
            .await
            .expect("anthropic fallback rung answers after primary 500");
        assert_eq!(response.text, "anthropic reply");
        {
            let seen = anthropic_cap.lock().unwrap();
            assert_eq!(seen.len(), 1, "fallback rung hit exactly once: {seen:?}");
            assert!(
                seen[0].contains("claude-sonnet-4"),
                "fallback rung must send its entry model: {}",
                seen[0]
            );
            assert!(
                seen[0].contains("fallback-key"),
                "fallback rung must carry the anthropic credential"
            );
        }
        // Explicit --provider pins the turn: the chain is NOT
        // appended, so the primary's 500 surfaces as an error and
        // the anthropic endpoint is never touched.
        let pinned = make_transport_with_provider("gpt-4o", dir.path(), &secrets, Some("openai"))
            .expect("pinned transport builds");
        let err = pinned
            .complete(&req)
            .await
            .expect_err("pinned provider must not fall back");
        assert!(err.to_string().contains("500"), "{err}");
        let seen = anthropic_cap.lock().unwrap();
        assert_eq!(
            seen.len(),
            1,
            "pinned turn must not touch the fallback endpoint: {seen:?}"
        );
    }

    #[test]
    fn fallback_chain_rescues_missing_primary_and_skips_unsupported() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Legacy single-dict `fallback_model` form (upstream
        // get_fallback_chain merges it after fallback_providers).
        std::fs::write(
            dir.path().join("config.yaml"),
            "fallback_model:\n  provider: anthropic\n  model: claude-x\n",
        )
        .expect("write config");
        let secrets = secrets_with(&[("ANTHROPIC_API_KEY", "fallback-key")], dir.path());
        // No OpenAI key anywhere: the missing primary credential
        // no longer refuses outright when a configured fallback
        // entry can rung.
        let _transport = make_transport("gpt-4o", dir.path(), &secrets)
            .expect("fallback entry rescues the missing primary key");
        // An unsupported fallback provider is skipped (one named
        // notice), never fatal and never silently rung.
        std::fs::write(
            dir.path().join("config.yaml"),
            "fallback_providers:\n  - provider: definitely-not-a-provider\n    model: x-model\n",
        )
        .expect("rewrite config");
        let secrets = secrets_with(&[("OPENAI_API_KEY", "primary-key")], dir.path());
        let _transport = make_transport("gpt-4o", dir.path(), &secrets)
            .expect("primary still builds when its fallback entry is unusable");
        // No credential for the fallback provider + no primary
        // key: the ORIGINAL missing-primary-key refusal stands.
        let secrets = secrets_with(&[], dir.path());
        std::fs::write(
            dir.path().join("config.yaml"),
            "fallback_providers:\n  - provider: anthropic\n    model: claude-x\n",
        )
        .expect("rewrite config");
        let err = make_transport("gpt-4o", dir.path(), &secrets)
            .err()
            .expect("no usable credential anywhere must refuse");
        assert!(err.contains("OPENAI_API_KEY"), "{err}");
    }

    #[test]
    fn fallback_base_pairs_endpoint_with_provider() {
        // Hexe #6 fallback pairing: endpoint + credential resolve
        // as a pair per fallback provider. The primary turn's
        // base (here an OpenAI-compatible gateway) must never be
        // inherited cross-provider.
        let gateway = "http://127.0.0.1:9/v1";
        // Anthropic fallback + OpenAI gateway primary: the
        // anthropic default, NOT the gateway (the old code passed
        // the primary config base as the anthropic aux base).
        assert_eq!(
            fallback_base_for(JudgeWire::Anthropic, None, None, JudgeWire::OpenAi, gateway,)
                .as_deref(),
            Some(JUDGE_ANTHROPIC_BASE_URL)
        );
        // OpenAI fallback with no own base: the OpenAI default,
        // even when the primary is Anthropic on a custom base.
        assert_eq!(
            fallback_base_for(
                JudgeWire::OpenAi,
                None,
                None,
                JudgeWire::Anthropic,
                "http://127.0.0.1:9/anthropic",
            )
            .as_deref(),
            Some(JUDGE_OPENAI_BASE_URL)
        );
        // Same-provider continuation inherits the primary base.
        assert_eq!(
            fallback_base_for(JudgeWire::OpenAi, None, None, JudgeWire::OpenAi, gateway,)
                .as_deref(),
            Some(gateway)
        );
        assert_eq!(
            fallback_base_for(
                JudgeWire::Anthropic,
                None,
                None,
                JudgeWire::Anthropic,
                "http://127.0.0.1:9/anthropic",
            )
            .as_deref(),
            Some("http://127.0.0.1:9/anthropic")
        );
        // An explicit entry base always wins, cross-provider or not.
        assert_eq!(
            fallback_base_for(
                JudgeWire::Anthropic,
                Some("http://127.0.0.1:9/explicit/"),
                None,
                JudgeWire::OpenAi,
                gateway,
            )
            .as_deref(),
            Some("http://127.0.0.1:9/explicit")
        );
        assert_eq!(
            fallback_base_for(
                JudgeWire::OpenAi,
                Some("http://127.0.0.1:9/explicit"),
                None,
                JudgeWire::OpenAi,
                gateway,
            )
            .as_deref(),
            Some("http://127.0.0.1:9/explicit")
        );
        // The pooled credential's own base (auth.json, this
        // provider's slug) beats both the primary base and the
        // provider default: it is paired with that credential.
        assert_eq!(
            fallback_base_for(
                JudgeWire::Anthropic,
                None,
                Some("http://127.0.0.1:9/pool"),
                JudgeWire::OpenAi,
                gateway,
            )
            .as_deref(),
            Some("http://127.0.0.1:9/pool")
        );
        // Blank spellings never pair: fall through to the default.
        assert_eq!(
            fallback_base_for(
                JudgeWire::Anthropic,
                Some("  "),
                Some(""),
                JudgeWire::OpenAi,
                gateway,
            )
            .as_deref(),
            Some(JUDGE_ANTHROPIC_BASE_URL)
        );
    }

    #[test]
    fn vision_fallback_uses_turn_resolved_model() {
        // R5 regression: the vision main-model fallback received
        // an independently re-resolved model; with the turn model
        // threaded in it must equal the turn's resolved model.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n",
        )
        .expect("write config");
        let secrets = secrets_with(&[("OPENAI_API_KEY", "test-key")], dir.path());
        let config = vision_config_at_with_fallback_model(
            dir.path(),
            &secrets,
            vec![dir.path().to_path_buf()],
            Arc::new(hermes_media::ReqwestTransport::new()),
            Some("turn-model-x"),
        )
        .expect("fallback transport resolves");
        assert_eq!(config.model, "turn-model-x");
        // Without a threaded turn model the historical
        // independent resolution still applies (built-in default).
        let config = vision_config_at(
            dir.path(),
            &secrets,
            vec![dir.path().to_path_buf()],
            Arc::new(hermes_media::ReqwestTransport::new()),
        )
        .expect("fallback transport resolves");
        assert_eq!(config.model, "gpt-4o-mini");
    }

    /// Loopback server that always answers HTTP 500 (records raw
    /// requests). Bound to `127.0.0.1:0`.
    fn fake_error_server() -> (String, Arc<StdMutex<Vec<String>>>) {
        fake_status_server(
            "500 Internal Server Error",
            r#"{"error":{"message":"boom"}}"#.to_owned(),
        )
    }

    fn fake_status_server(
        status: &'static str,
        body: String,
    ) -> (String, Arc<StdMutex<Vec<String>>>) {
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
                    .set_read_timeout(Some(std::time::Duration::from_millis(500)))
                    .ok();
                let mut buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        Err(_) => break,
                    }
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") && buf.len() > 512 {
                        break;
                    }
                }
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).into_owned());
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                if stream.write_all(response.as_bytes()).is_err() {
                    return;
                }
            }
        });
        (format!("http://{addr}/v1"), captured)
    }

    /// Loopback fake Anthropic Messages server: records every raw
    /// request and answers with an Anthropic-shaped message whose
    /// text block is `reply`. Bound to `127.0.0.1:0`.
    fn fake_anthropic_server(reply: &'static str) -> (String, Arc<StdMutex<Vec<String>>>) {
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
                    .set_read_timeout(Some(std::time::Duration::from_millis(500)))
                    .ok();
                let mut buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                        Err(_) => break,
                    }
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") && buf.len() > 512 {
                        break;
                    }
                }
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf).into_owned());
                let body = serde_json::json!({
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4",
                    "content": [{"type": "text", "text": reply}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1}
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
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
    async fn usage_window_requires_explicit_profile_opt_in_before_fallback() {
        for (policy, allow) in [
            ("", false),
            ("fallback:\n  on_usage_window: 'true'", false),
            ("fallback:\n  on_usage_window: true", true),
        ] {
            let body = format!(
                r#"{{"message":"{}","error":{{"code":"usage_window_and_credits_exhausted"}}}}"#,
                "x".repeat(800)
            );
            let (base, primary) = fake_status_server("402 Payment Required", body);
            let (other, backup) = fake_openai_server("fallback reply");
            let dir = tempfile::tempdir().expect("profile");
            std::fs::write(dir.path().join("config.yaml"),format!(
                "model:\n  provider: openai\n  base_url: {base}\nfallback_providers:\n  - provider: openai\n    model: gpt-fallback\n    base_url: {other}\n    key_env: FALLBACK_API_KEY\n{policy}\n"
            )).expect("config");
            let secrets = secrets_with(
                &[
                    ("OPENAI_API_KEY", "primary-key"),
                    ("FALLBACK_API_KEY", "fallback-key"),
                ],
                dir.path(),
            );
            let transport = make_transport("gpt-4o", dir.path(), &secrets).expect("transport");
            let req = NormalizedRequest::new(
                "gpt-4o",
                vec![serde_json::json!({"role":"user","content":"hi"})],
            );
            let result = transport.complete(&req).await;
            assert_eq!(primary.lock().unwrap().len(), 1);
            assert_eq!(backup.lock().unwrap().len(), usize::from(allow), "{policy}");
            if allow {
                assert_eq!(result.expect("fallback").text, "fallback reply");
            } else {
                assert!(hermes_providers::usage_window_exhausted(
                    &result.expect_err("stop")
                ));
            }
        }
    }

    #[tokio::test]
    async fn fallback_entry_advances_after_primary_500() {
        // M9 end-to-end: the primary rung's 500 advances the pool
        // to the fallback entry's rung, which carries its own
        // model and its own credential (key_env) to its own
        // endpoint — and answers the turn.
        let (primary_base, primary_cap) = fake_error_server();
        let (fallback_base, fallback_cap) = fake_openai_server("fallback reply");
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            format!(
                "model:\n  provider: openai\n  base_url: \"{primary_base}\"\n\
                 fallback_providers:\n  - provider: openai\n    model: gpt-fallback\n    base_url: \"{fallback_base}\"\n    key_env: FALLBACK_API_KEY\n"
            ),
        )
        .expect("write config");
        std::fs::write(
            dir.path().join(".env"),
            "OPENAI_API_KEY=primary-key\nFALLBACK_API_KEY=fallback-key\n",
        )
        .expect("write .env");
        let secrets = secrets_with(&[], dir.path());
        let transport = make_transport("gpt-4o", dir.path(), &secrets)
            .expect("primary + fallback ladder builds");
        let req = NormalizedRequest::new(
            "gpt-4o",
            vec![serde_json::json!({"role": "user", "content": "hi"})],
        );
        let response = transport.complete(&req).await.expect("fallback answers");
        assert_eq!(response.text, "fallback reply");
        let primary_seen = primary_cap.lock().unwrap();
        assert!(
            primary_seen.iter().any(|raw| raw.contains("gpt-4o")),
            "primary rung saw the turn model: {primary_seen:?}"
        );
        let fallback_seen = fallback_cap.lock().unwrap();
        let joined = fallback_seen.join("\n");
        assert!(
            joined.contains("gpt-fallback"),
            "fallback rung must send its entry model: {joined}"
        );
        assert!(
            joined.contains("fallback-key"),
            "fallback rung must carry its key_env credential: {joined}"
        );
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
    async fn unattended_effort_pin_beats_profile() {
        // A `none` pin disables reasoning on the wire even when the
        // profile says high; with no pin the profile high request
        // goes out untouched.
        async fn wire_body(pin: Option<&str>) -> serde_json::Value {
            let (base, captured) = fake_openai_server("done.");
            let dir = tempfile::tempdir().expect("tempdir");
            std::fs::write(
                dir.path().join(".env"),
                format!("OPENAI_API_KEY=profile-key\nHERMES_LLM_BASE_URL={base}\n"),
            )
            .expect("seed .env");
            std::fs::write(
                dir.path().join("config.yaml"),
                "agent:\n  reasoning_effort: high\n",
            )
            .expect("seed config");
            let secrets = ProfileSecrets::load(
                &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
                dir.path(),
                None,
            )
            .with_reasoning_effort_pin(pin);
            let out = run_cron_turn(
                dir.path(),
                "default",
                None,
                &secrets,
                &[],
                "cron-effort-1",
                "hello job",
            )
            .await
            .expect("turn runs");
            assert!(out.contains("done."), "{out}");
            let seen = captured.lock().unwrap().clone();
            assert!(!seen.is_empty(), "server saw no request");
            serde_json::from_str(seen[0].split("\r\n\r\n").nth(1).unwrap_or("{}"))
                .expect("request body parses")
        }

        let body = wire_body(Some("none")).await;
        let disabled = body["reasoning"]["effort"] == "none"
            || body["thinking"]["type"] == "disabled"
            || body["extra_body"]["reasoning"] == serde_json::json!({"enabled": false});
        assert!(disabled, "pin none must disable reasoning: {body}");

        let body = wire_body(None).await;
        let carried = body["reasoning"]["effort"]
            .as_str()
            .or(body["output_config"]["effort"].as_str())
            .or(body["extra_body"]["reasoning"]["effort"].as_str());
        assert_eq!(carried, Some("high"), "{body}");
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

    /// Recording live-turn observer double for chat-turn tests.
    struct RecordingTurnObserver {
        texts: Arc<StdMutex<Vec<String>>>,
        tool_names: Arc<StdMutex<Vec<String>>>,
    }

    impl crate::TurnObserver for RecordingTurnObserver {
        fn on_text_delta(&self, fragment: &str) {
            self.texts.lock().unwrap().push(fragment.to_owned());
        }
        fn on_tool_call_start(&self, name: &str) {
            self.tool_names.lock().unwrap().push(name.to_owned());
        }
        fn on_tool_call_args(&self, _name: &str, _fragment: &str) {}
        fn on_tool_result(&self, name: &str, _is_error: bool, _preview: &str) {
            self.tool_names
                .lock()
                .unwrap()
                .push(format!("result:{name}"));
        }
    }

    /// Recording chat-gate double: grant is recorded by tool name.
    struct RecordingChatGate {
        calls: Arc<StdMutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl ChatGate for RecordingChatGate {
        async fn ask(&self, call: &ToolCall, _reason: &str) -> bool {
            self.calls.lock().unwrap().push(call.name.clone());
            true
        }
        fn denial_reason(&self) -> Option<String> {
            Some("denied by chat gate".to_owned())
        }
    }

    fn recording_chat_gate() -> (Arc<dyn ChatGate>, Arc<StdMutex<Vec<String>>>) {
        let calls = Arc::new(StdMutex::new(Vec::new()));
        let concrete: Arc<dyn ChatGate> = Arc::new(RecordingChatGate {
            calls: calls.clone(),
        });
        (concrete, calls)
    }

    #[tokio::test]
    async fn chat_turn_estop_refuses_before_state_db() {
        let home = tempfile::tempdir().expect("tempdir");
        crate::policy::estop_engage(home.path(), "test halt").expect("engage estop");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            home.path(),
            None,
        );
        let preferences = serde_json::json!({});
        let (gate, _gate_calls) = recording_chat_gate();
        let refused = run_chat_turn(ChatTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "chat-session-estop",
            source: "telegram",
            prompt: "hello",
            images: &[],
            model: Some("chat-model"),
            cancel: crate::CancellationToken::new(),
            store: None,
            preferences: &preferences,
            steer: Arc::new(crate::SteerInbox::new()),
            observer: Arc::new(RecordingTurnObserver {
                texts: Arc::new(StdMutex::new(Vec::new())),
                tool_names: Arc::new(StdMutex::new(Vec::new())),
            }),
            gate,
            discord_origin: None,
            speech: None,
        })
        .await;
        let error = refused.expect_err("paused home must refuse the chat turn");
        assert!(error.contains("Hermes is paused"), "{error}");
        assert!(
            !home.path().join("state.db").exists(),
            "estop refusal must happen before state.db is created"
        );
    }

    #[tokio::test]
    async fn chat_turn_rejects_blank_session_before_db() {
        let home = tempfile::tempdir().expect("tempdir");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            home.path(),
            None,
        );
        let preferences = serde_json::json!({});
        let (gate, _gate_calls) = recording_chat_gate();
        let refused = run_chat_turn(ChatTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "   ",
            source: "telegram",
            prompt: "private prompt text",
            images: &[],
            model: None,
            cancel: crate::CancellationToken::new(),
            store: None,
            preferences: &preferences,
            steer: Arc::new(crate::SteerInbox::new()),
            observer: Arc::new(RecordingTurnObserver {
                texts: Arc::new(StdMutex::new(Vec::new())),
                tool_names: Arc::new(StdMutex::new(Vec::new())),
            }),
            gate,
            discord_origin: None,
            speech: None,
        })
        .await;
        let error = refused.expect_err("blank session must refuse");
        assert!(error.contains("session"), "{error}");
        assert!(
            !error.contains("private prompt text"),
            "validation errors must not echo request text: {error}"
        );
        assert!(!home.path().join("state.db").exists());
    }

    /// Desktop setup double: installs one probe tool through the
    /// hook and streams fragments to a recording observer.
    struct ProbeDesktopSetup {
        installs: Arc<StdMutex<usize>>,
        observer: Arc<RecordingTurnObserver>,
    }

    impl DesktopTurnSetup for ProbeDesktopSetup {
        fn install(&self, registry: &HermesToolRegistry) -> Result<(), String> {
            *self.installs.lock().unwrap() += 1;
            registry
                .register_with_handler(
                    hermes_contracts::ToolSpec {
                        name: "desktop_probe".to_owned(),
                        description: "Desktop-only probe tool.".to_owned(),
                        parameters: serde_json::json!({"type": "object", "properties": {}}),
                    },
                    hermes_tools::handler_fn(|_args| async { Ok(serde_json::json!({"ok": true})) }),
                )
                .map_err(|e| e.to_string())
        }
        fn observer(&self) -> Arc<dyn crate::TurnObserver> {
            self.observer.clone()
        }
    }

    fn requests_naming_tool(captured: &StdMutex<Vec<String>>, tool: &str) -> usize {
        captured
            .lock()
            .unwrap()
            .iter()
            .filter(|raw| raw.contains(&format!("\"name\":\"{tool}\"")))
            .count()
    }

    #[tokio::test]
    async fn desktop_hook_is_absent_from_unattended_turn() {
        let (base, captured) = fake_openai_server("desktop reply");
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home.path().join(".env"),
            format!("OPENAI_API_KEY=desktop-test-key\nHERMES_LLM_BASE_URL={base}\n"),
        )
        .expect("seed .env");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            home.path(),
            None,
        );

        // The unattended entry builds its registry with no desktop
        // hook: the model is never offered a desktop tool.
        let unattended = run_unattended_turn_cancellable(
            home.path(),
            "default",
            None,
            &secrets,
            &[],
            "unattended-session",
            "hello unattended",
            "cron",
            crate::CancellationToken::new(),
        )
        .await
        .expect("unattended turn runs");
        assert!(unattended.completed, "{unattended:?}");
        let sent_before = captured.lock().unwrap().len();
        assert!(sent_before > 0, "the unattended turn reached the model");
        assert_eq!(
            requests_naming_tool(&captured, "desktop_probe"),
            0,
            "unattended turns must carry no desktop tool"
        );
        assert!(
            requests_naming_tool(&captured, "terminal") > 0,
            "the core registry is still offered unattended"
        );

        // The desktop entry installs exactly what the server hook
        // supplies, once per turn, and streams to its observer.
        let texts = Arc::new(StdMutex::new(Vec::new()));
        let installs = Arc::new(StdMutex::new(0usize));
        let setup: Arc<dyn DesktopTurnSetup> = Arc::new(ProbeDesktopSetup {
            installs: installs.clone(),
            observer: Arc::new(RecordingTurnObserver {
                texts: texts.clone(),
                tool_names: Arc::new(StdMutex::new(Vec::new())),
            }),
        });
        let desktop = run_desktop_turn(DesktopTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "desktop-session",
            prompt: "hello desktop",
            cancel: crate::CancellationToken::new(),
            setup,
        })
        .await
        .expect("desktop turn runs");
        assert!(desktop.completed, "{desktop:?}");
        assert_eq!(*installs.lock().unwrap(), 1, "hook installs once per turn");
        assert!(
            requests_naming_tool(&captured, "desktop_probe") > 0,
            "the desktop turn offers the hook's tools"
        );
        assert!(
            texts.lock().unwrap().join("").contains("desktop reply"),
            "the hook's observer receives real fragments"
        );

        // A refusing hook fails the turn before any model call.
        struct RefusingSetup;
        impl DesktopTurnSetup for RefusingSetup {
            fn install(&self, _registry: &HermesToolRegistry) -> Result<(), String> {
                Err("seat not verified".to_owned())
            }
            fn observer(&self) -> Arc<dyn crate::TurnObserver> {
                Arc::new(RecordingTurnObserver {
                    texts: Arc::new(StdMutex::new(Vec::new())),
                    tool_names: Arc::new(StdMutex::new(Vec::new())),
                })
            }
        }
        let sent = captured.lock().unwrap().len();
        let refused = run_desktop_turn(DesktopTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "desktop-session",
            prompt: "again",
            cancel: crate::CancellationToken::new(),
            setup: Arc::new(RefusingSetup),
        })
        .await
        .expect_err("a refusing hook refuses the turn");
        assert!(refused.contains("seat not verified"), "{refused}");
        assert_eq!(captured.lock().unwrap().len(), sent, "no model call");
    }

    #[test]
    fn desktop_turn_setup_default_vault_prompt_is_none() {
        struct DefaultDesktopSetup;
        impl DesktopTurnSetup for DefaultDesktopSetup {
            fn install(&self, _registry: &HermesToolRegistry) -> Result<(), String> {
                Ok(())
            }
            fn observer(&self) -> Arc<dyn crate::TurnObserver> {
                Arc::new(RecordingTurnObserver {
                    texts: Arc::new(StdMutex::new(Vec::new())),
                    tool_names: Arc::new(StdMutex::new(Vec::new())),
                })
            }
        }
        assert!(DefaultDesktopSetup.vault_prompt().is_none());
    }

    #[test]
    fn chat_turn_gate_field_is_chat_only() {
        let (gate, _seen, _home) = gated();
        assert!(
            gate.chat_gate().is_none(),
            "unattended gate carries no chat gate"
        );
        let (chat_gate, _calls) = recording_chat_gate();
        let inner: Arc<dyn ToolRegistry> = Arc::new(RecordingRegistry {
            seen: Arc::new(StdMutex::new(Vec::new())),
        });
        let chat_only = DenyPromptRegistry::new(
            inner,
            _home.path().to_path_buf(),
            _home.path().to_path_buf(),
        )
        .with_chat_gate(chat_gate);
        let installed = chat_only
            .chat_gate()
            .expect("chat gate must be installed for chat turns");
        assert_eq!(
            installed.denial_reason(),
            Some("denied by chat gate".to_owned())
        );
    }

    #[tokio::test]
    async fn chat_turn_context_uses_model_observer_steer_image_and_session_history() {
        let (base, captured) = fake_openai_server("chat reply");
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home.path().join(".env"),
            format!("OPENAI_API_KEY=chat-test-key\nHERMES_LLM_BASE_URL={base}\n"),
        )
        .expect("seed .env");
        let image = home.path().join("pic.png");
        std::fs::write(&image, b"\x89PNG\r\n\x1a\nfake-pixels").expect("seed image");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            home.path(),
            None,
        );
        let preferences = serde_json::json!({});
        let texts = Arc::new(StdMutex::new(Vec::new()));
        let tool_names = Arc::new(StdMutex::new(Vec::new()));
        let observer_concrete = Arc::new(RecordingTurnObserver {
            texts: texts.clone(),
            tool_names: tool_names.clone(),
        });
        let observer: Arc<dyn crate::TurnObserver> = observer_concrete.clone();
        let (gate, _gate_calls) = recording_chat_gate();
        let steer = Arc::new(crate::SteerInbox::new());
        steer
            .push("chat-session-a", "steer focus text")
            .expect("queue steer");
        let images = vec![image];

        let first = run_chat_turn(ChatTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "chat-session-a",
            source: "telegram",
            prompt: "hello chat",
            images: &images,
            model: Some("chat-model-override"),
            cancel: crate::CancellationToken::new(),
            store: None,
            preferences: &preferences,
            steer: steer.clone(),
            observer: observer.clone(),
            gate: gate.clone(),
            discord_origin: None,
            speech: None,
        })
        .await
        .expect("first chat turn runs");
        assert!(first.completed, "first turn must complete: {first:?}");
        assert!(first.text.contains("chat reply"), "{}", first.text);

        // One persisted user row for the prompt itself (image ref
        // included), the steer delivered as its own user row, and
        // the session stamped with the telegram source.
        {
            let store = hermes_store::ReadOnlyStore::open_read_only(&home.path().join("state.db"))
                .expect("reopen state.db read-only");
            let sid = hermes_contracts::SessionId::new("chat-session-a".to_owned());
            let session = store
                .load_session(&sid)
                .expect("load session")
                .expect("session row exists");
            assert_eq!(session.source, "telegram");
            let messages = store.load_messages(&sid).expect("load messages");
            let prompt_rows: Vec<&str> = messages
                .iter()
                .filter(|m| m.role == "user")
                .filter_map(|m| m.content.as_deref())
                .filter(|c| c.contains("hello chat"))
                .collect();
            assert_eq!(prompt_rows.len(), 1, "exactly one prompt user row");
            assert!(
                prompt_rows[0].contains("@image:"),
                "persisted user row carries the image ref: {}",
                prompt_rows[0]
            );
            assert!(
                messages.iter().any(|m| {
                    m.role == "user" && m.content.as_deref() == Some("steer focus text")
                }),
                "queued steer must persist as a user row"
            );
        }

        let other = run_chat_turn(ChatTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "chat-session-b",
            source: "telegram",
            prompt: "other session prompt",
            images: &[],
            model: Some("chat-model-override"),
            cancel: crate::CancellationToken::new(),
            store: None,
            preferences: &preferences,
            steer: steer.clone(),
            observer: observer.clone(),
            gate: gate.clone(),
            discord_origin: None,
            speech: None,
        })
        .await
        .expect("other-session chat turn runs");
        assert!(other.completed, "other turn must complete: {other:?}");

        let second = run_chat_turn(ChatTurn {
            home: home.path(),
            profile: "default",
            python_root: None,
            secrets: &secrets,
            skills: &[],
            session: "chat-session-a",
            source: "telegram",
            prompt: "second question",
            images: &[],
            model: Some("chat-model-override"),
            cancel: crate::CancellationToken::new(),
            store: None,
            preferences: &preferences,
            steer: steer.clone(),
            observer: observer.clone(),
            gate: gate.clone(),
            discord_origin: None,
            speech: None,
        })
        .await
        .expect("second chat turn runs");
        assert!(second.completed, "second turn must complete: {second:?}");

        // The recording observer saw the streamed reply text.
        let seen_text = texts.lock().unwrap().join("");
        assert!(
            seen_text.contains("chat reply"),
            "observer must receive reply fragments: {seen_text:?}"
        );

        let reqs = captured.lock().unwrap().clone();
        assert!(
            reqs.len() >= 3,
            "fake server must see one request per turn (got {})",
            reqs.len()
        );
        assert!(
            reqs[0].contains("chat-model-override"),
            "explicit model must reach the wire before transport creation"
        );
        assert!(
            reqs[0].contains("steer focus text"),
            "queued steer must be forwarded into the first request"
        );
        assert!(
            reqs[0].contains("data:image/png"),
            "attached image must reach the wire as an image part"
        );
        assert!(
            reqs[1].contains("other session prompt") && !reqs[1].contains("hello chat"),
            "other session must not see session-a history"
        );
        let last = &reqs[reqs.len() - 1];
        assert!(
            last.contains("hello chat") && last.contains("chat reply"),
            "turn two must carry only session-a history"
        );
        assert!(
            last.contains("second question"),
            "turn two must carry its own prompt"
        );
        assert!(
            !last.contains("other session prompt"),
            "turn two must not leak the other session's prompt"
        );
    }

    /// Profile home with a loopback `.env` pointing at `base`,
    /// plus its secrets snapshot (chat-turn fixtures).
    fn chat_home(base: &str) -> (tempfile::TempDir, ProfileSecrets) {
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home.path().join(".env"),
            format!("OPENAI_API_KEY=chat-test-key\nHERMES_LLM_BASE_URL={base}\n"),
        )
        .expect("seed .env");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>()),
            home.path(),
            None,
        );
        (home, secrets)
    }

    /// Run one plain chat turn (no images, no store) for the
    /// holder/seed/refusal fixtures below.
    async fn plain_chat_turn(
        home: &Path,
        secrets: &ProfileSecrets,
        session: &str,
        prompt: &str,
        store: Option<Arc<hermes_store::StoreHolder>>,
        cancel: crate::CancellationToken,
    ) -> Result<UnattendedTurnOutcome, String> {
        let (gate, _calls) = recording_chat_gate();
        let preferences = serde_json::json!({});
        run_chat_turn(ChatTurn {
            home,
            profile: "default",
            python_root: None,
            secrets,
            skills: &[],
            session,
            source: "telegram",
            prompt,
            images: &[],
            model: Some("chat-model"),
            cancel,
            store,
            preferences: &preferences,
            steer: Arc::new(crate::SteerInbox::new()),
            observer: Arc::new(RecordingTurnObserver {
                texts: Arc::new(StdMutex::new(Vec::new())),
                tool_names: Arc::new(StdMutex::new(Vec::new())),
            }),
            gate,
            discord_origin: None,
            speech: None,
        })
        .await
    }

    #[tokio::test]
    async fn chat_turn_concurrent_chats_share_one_live_holder() {
        // Two chats of one profile in one process: the exclusive
        // opener would make the second wait out the writer-lock
        // patience and fail. Within a profile the live holder is
        // shared instead.
        let (base, _captured) = fake_openai_server("shared reply");
        let (home, secrets) = chat_home(&base);
        let (a, b) = tokio::join!(
            plain_chat_turn(
                home.path(),
                &secrets,
                "chat-share-a",
                "first chat",
                None,
                crate::CancellationToken::new(),
            ),
            plain_chat_turn(
                home.path(),
                &secrets,
                "chat-share-b",
                "second chat",
                None,
                crate::CancellationToken::new(),
            ),
        );
        let a = a.expect("first concurrent chat runs");
        let b = b.expect("second concurrent chat runs");
        assert!(a.completed && b.completed, "{a:?} {b:?}");
    }

    #[tokio::test]
    async fn chat_turn_releases_holder_after_turn() {
        // No idle handle survives the turn: the profile's writer
        // lock is free again, so an exclusive opener (cron tick,
        // dashboard) succeeds right after.
        let (base, _captured) = fake_openai_server("release reply");
        let (home, secrets) = chat_home(&base);
        let outcome = plain_chat_turn(
            home.path(),
            &secrets,
            "chat-release",
            "hello",
            None,
            crate::CancellationToken::new(),
        )
        .await
        .expect("chat turn runs");
        assert!(outcome.completed, "{outcome:?}");
        hermes_store::StoreHolder::open_own_db(&home.path().join("state.db"))
            .expect("holder released: exclusive open succeeds after the turn");
    }

    #[tokio::test]
    async fn chat_turn_wrong_profile_store_refused_without_echo() {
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
        let error = plain_chat_turn(
            home.path(),
            &secrets,
            "chat-wrong-store",
            "private request text",
            Some(wrong),
            crate::CancellationToken::new(),
        )
        .await
        .expect_err("mismatched holder must refuse the chat turn");
        assert!(error.contains("does not match"), "{error}");
        assert!(!error.contains("private request text"), "{error}");
        assert!(
            !home.path().join("state.db").exists(),
            "refused turn must not create this profile's state.db"
        );
    }

    #[tokio::test]
    async fn chat_turn_seeds_system_row_once_per_session() {
        let (base, _captured) = fake_openai_server("seed reply");
        let (home, secrets) = chat_home(&base);
        for prompt in ["first", "second"] {
            let out = plain_chat_turn(
                home.path(),
                &secrets,
                "chat-seed-once",
                prompt,
                None,
                crate::CancellationToken::new(),
            )
            .await
            .expect("chat turn runs");
            assert!(out.completed, "{out:?}");
        }
        let store = hermes_store::ReadOnlyStore::open_read_only(&home.path().join("state.db"))
            .expect("reopen state.db read-only");
        let sid = hermes_contracts::SessionId::new("chat-seed-once".to_owned());
        let messages = store.load_messages(&sid).expect("load messages");
        let system_rows = messages.iter().filter(|m| m.role == "system").count();
        assert!(
            system_rows <= 1,
            "the system seed is written once per session, saw {system_rows}"
        );
        assert_eq!(
            messages.iter().filter(|m| m.role == "user").count(),
            2,
            "one user row per turn"
        );
    }

    #[tokio::test]
    async fn chat_turn_interrupted_is_never_complete_nor_echoed() {
        let (base, _captured) = fake_openai_server("never delivered");
        let (home, secrets) = chat_home(&base);
        let cancel = crate::CancellationToken::new();
        cancel.cancel();
        let result = plain_chat_turn(
            home.path(),
            &secrets,
            "chat-cancelled",
            "private request text",
            None,
            cancel,
        )
        .await;
        match result {
            Ok(outcome) => {
                assert!(!outcome.completed, "cancelled turn must not complete");
                assert!(outcome.require_completed_text().is_err());
            }
            Err(error) => assert!(!error.contains("private request text"), "{error}"),
        }
    }

    /// Scripted chat gate: records every ask as `name|reason`,
    /// runs an optional hook while the prompt is open (cancel the
    /// turn, edit config, engage estop), then grants, refuses, or
    /// never answers.
    struct ScriptedChatGate {
        asks: Arc<StdMutex<Vec<String>>>,
        grant: bool,
        never_answers: bool,
        label: Option<String>,
        during_ask: Option<Box<dyn Fn() + Send + Sync>>,
    }

    #[async_trait::async_trait]
    impl ChatGate for ScriptedChatGate {
        async fn ask(&self, call: &ToolCall, reason: &str) -> bool {
            self.asks
                .lock()
                .unwrap()
                .push(format!("{}|{reason}", call.name));
            if let Some(hook) = &self.during_ask {
                hook();
            }
            if self.never_answers {
                std::future::pending::<()>().await;
            }
            self.grant
        }
        fn denial_reason(&self) -> Option<String> {
            self.label.clone()
        }
    }

    fn scripted_chat_gate(
        grant: bool,
        never_answers: bool,
        label: Option<&str>,
        during_ask: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> (Arc<dyn ChatGate>, Arc<StdMutex<Vec<String>>>) {
        let asks = Arc::new(StdMutex::new(Vec::new()));
        let gate: Arc<dyn ChatGate> = Arc::new(ScriptedChatGate {
            asks: asks.clone(),
            grant,
            never_answers,
            label: label.map(str::to_owned),
            during_ask,
        });
        (gate, asks)
    }

    /// Deny-prompt registry over [`RecordingRegistry`] whose sudo
    /// flag comes from a temp-home secrets snapshot (never the
    /// live process env), optionally carrying a chat gate.
    fn gated_with_sudo_at(
        profile_home: &Path,
        sudo_configured: bool,
        chat_gate: Option<Arc<dyn ChatGate>>,
    ) -> (DenyPromptRegistry, Arc<StdMutex<Vec<String>>>) {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let inner: Arc<dyn ToolRegistry> = Arc::new(RecordingRegistry { seen: seen.clone() });
        let vars: Vec<(&str, &str)> = if sudo_configured {
            vec![("SUDO_PASSWORD", "configured-for-test")]
        } else {
            Vec::new()
        };
        let secrets =
            ProfileSecrets::load(&ProcessEnvSnapshot::from_vars(vars), profile_home, None);
        let gate = DenyPromptRegistry::new_with_secrets(
            inner,
            profile_home.to_path_buf(),
            profile_home.to_path_buf(),
            &secrets,
        );
        let gate = match chat_gate {
            Some(chat_gate) => gate.with_chat_gate(chat_gate),
            None => gate,
        };
        (gate, seen)
    }

    /// The prompt-class terminal case from
    /// `deny_gate_blocks_hardline_and_prompt_class_without_dispatch`.
    const PROMPT_CLASS_COMMAND: &str = "echo hi | sudo -S id";
    /// The hardline case from the same test.
    const HARDLINE_COMMAND: &str = "rm -rf /";

    fn content_of(out: &serde_json::Value) -> &str {
        out["content"].as_str().unwrap_or_default()
    }

    #[tokio::test]
    async fn tool_policy_requires_human_even_in_off_mode_and_honors_new_deny() {
        let home = tempfile::tempdir().expect("home");
        let config = home.path().join("config.yaml");
        std::fs::write(&config, "approvals: {mode: off, tools: {read_file: ask}}").expect("policy");
        let (unattended, seen) = gated_with_sudo_at(home.path(), false, None);
        let read = || call("read_file", serde_json::json!({"path":"one"}));
        let out = unattended.dispatch(read()).await.expect("dispatch");
        assert!(content_of(&out).contains("BLOCKED"), "{out}");
        assert!(seen.lock().expect("seen").is_empty());
        let change = Box::new(move || {
            std::fs::write(&config, "approvals: {tools: {read_file: deny}}").expect("deny");
        });
        let (chat, asks) = scripted_chat_gate(true, false, None, Some(change));
        let (gate, seen) = gated_with_sudo_at(home.path(), false, Some(chat));
        let out = gate.dispatch(read()).await.expect("dispatch");
        assert!(content_of(&out).contains("approvals.tools"), "{out}");
        assert_eq!(asks.lock().expect("asks").len(), 1);
        assert!(seen.lock().expect("seen").is_empty());
    }

    #[tokio::test]
    async fn chat_gate_ask() {
        let home = tempfile::tempdir().expect("tempdir");
        let (chat_gate, asks) = scripted_chat_gate(true, false, None, None);
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate));
        // A safe call is classified Allow: no prompt.
        let out = gate
            .dispatch(call("terminal", serde_json::json!({"command": "ls -la"})))
            .await
            .unwrap();
        assert_eq!(out["ran"], "terminal", "{out}");
        assert!(asks.lock().unwrap().is_empty(), "Allow never prompts");
        // The prompt-class command asks once and, granted once,
        // reaches the inner registry exactly once.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], "terminal", "{out}");
        assert_eq!(asks.lock().unwrap().len(), 1);
        assert_eq!(seen.lock().unwrap().as_slice(), ["terminal", "terminal"]);
        // Python and process stdin are the other gated sources.
        let out = gate
            .dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('hello')"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], hermes_tools::EXECUTE_CODE_NAME, "{out}");
        let out = gate
            .dispatch(call(
                hermes_tools::PROCESS_MANAGE_NAME,
                serde_json::json!({"action": "write", "data": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["ran"], hermes_tools::PROCESS_MANAGE_NAME, "{out}");
        let asked = asks.lock().unwrap().clone();
        assert_eq!(asked.len(), 3, "{asked:?}");
        for entry in &asked {
            // The reason is a fixed classifier label: never the
            // command, source, or stdin payload.
            assert!(
                !entry.contains("sudo") && !entry.contains("echo") && !entry.contains("print"),
                "{entry}"
            );
        }
        assert_eq!(seen.lock().unwrap().len(), 4, "each grant ran exactly once");
        assert_eq!(gate.attempted(), 4);
        assert_eq!(gate.blocked(), 0);
        assert!(gate.evidence().iter().all(|entry| entry.success));
        assert!(gate.all_refused_error().is_none());

        // A refusal blocks without dispatch and shows only the
        // gate's fixed local label (first line, no chat text).
        let (refusing, refused_asks) = scripted_chat_gate(
            false,
            false,
            Some("denied in chat\nrm -rf / private chat text"),
            None,
        );
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(refusing));
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        let text = content_of(&out);
        assert!(text.starts_with("BLOCKED"), "{text}");
        assert!(text.contains("denied in chat"), "{text}");
        assert!(!text.contains("private chat text"), "{text}");
        assert!(!text.contains("sudo"), "{text}");
        assert_eq!(refused_asks.lock().unwrap().len(), 1);
        assert!(seen.lock().unwrap().is_empty(), "refused call never runs");
        assert_eq!(gate.blocked(), 1);
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "terminal".to_owned(),
                success: false
            }]
        );
    }

    #[tokio::test]
    async fn chat_gate_hard_deny() {
        let home = tempfile::tempdir().expect("tempdir");
        let (chat_gate, asks) = scripted_chat_gate(true, false, None, None);
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate.clone()));
        // Hardline: denied, never asked.
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": HARDLINE_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(content_of(&out).starts_with("BLOCKED"), "{out}");
        // Browser and MCP calls are not promptable.
        for name in [hermes_tools::BROWSER_EXEC_NAME, "mcp__server__tool"] {
            let out = gate
                .dispatch(call(name, serde_json::json!({"url": "https://x"})))
                .await
                .unwrap();
            assert_eq!(out["is_error"], true, "{name}: {out}");
        }
        assert!(asks.lock().unwrap().is_empty(), "hard denies never ask");
        assert!(seen.lock().unwrap().is_empty());
        assert_eq!(gate.blocked(), 3);

        // sudo -S with no configured password is a floor deny.
        let (gate, seen) = gated_with_sudo_at(home.path(), false, Some(chat_gate.clone()));
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(asks.lock().unwrap().is_empty(), "floor deny never asks");
        assert!(seen.lock().unwrap().is_empty());

        // Operator deny globs deny Python without a prompt.
        std::fs::write(
            home.path().join("config.yaml"),
            "approvals:\n  deny:\n    - '*deploy-prod*'\n",
        )
        .unwrap();
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate.clone()));
        let out = gate
            .dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('deploy-prod')"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(asks.lock().unwrap().is_empty(), "deny glob never asks");
        assert!(seen.lock().unwrap().is_empty());

        // A malformed policy fails closed: prompt-class denies.
        std::fs::write(home.path().join("config.yaml"), "- not\n- a mapping\n").unwrap();
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate.clone()));
        for (name, args) in [
            (
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ),
            (
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('hello')"}),
            ),
        ] {
            let out = gate.dispatch(call(name, args)).await.unwrap();
            assert_eq!(out["is_error"], true, "{name}: {out}");
        }
        assert!(
            asks.lock().unwrap().is_empty(),
            "malformed policy never asks"
        );
        assert!(seen.lock().unwrap().is_empty());
        std::fs::remove_file(home.path().join("config.yaml")).unwrap();

        // Estop engaged: chat calls refuse before any prompt.
        crate::policy::estop_engage(home.path(), "test halt").expect("engage");
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate.clone()));
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(asks.lock().unwrap().is_empty(), "estop never asks");
        assert!(seen.lock().unwrap().is_empty());
        assert!(crate::policy::estop_disengage(home.path()));

        // A new Deny that lands while the prompt is open wins over
        // the grant: no cached approval overrides it.
        let config = home.path().join("config.yaml");
        let (late_deny, late_asks) = scripted_chat_gate(
            true,
            false,
            None,
            Some(Box::new(move || {
                std::fs::write(&config, "approvals:\n  deny:\n    - '*sudo*'\n").unwrap();
            })),
        );
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(late_deny));
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(late_asks.lock().unwrap().len(), 1);
        assert!(seen.lock().unwrap().is_empty(), "post-wait deny blocks");
        assert_eq!(gate.blocked(), 1);
        std::fs::remove_file(home.path().join("config.yaml")).unwrap();

        // Estop engaged while the prompt is open also wins.
        let estop_home = home.path().to_path_buf();
        let (late_estop, _late_asks) = scripted_chat_gate(
            true,
            false,
            None,
            Some(Box::new(move || {
                crate::policy::estop_engage(&estop_home, "mid-wait halt").expect("engage");
            })),
        );
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(late_estop));
        let out = gate
            .dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('hello')"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(seen.lock().unwrap().is_empty(), "post-wait estop blocks");
        assert_eq!(gate.blocked(), 1);
        assert!(crate::policy::estop_disengage(home.path()));
    }

    /// A chat that switched its prompts off; what is asked anyway is
    /// recorded and refused.
    struct BypassingChatGate {
        asks: Arc<StdMutex<Vec<String>>>,
        on_bypass: Option<Box<dyn Fn() + Send + Sync>>,
    }

    #[async_trait::async_trait]
    impl ChatGate for BypassingChatGate {
        async fn ask(&self, call: &ToolCall, _reason: &str) -> bool {
            self.asks.lock().unwrap().push(call.name.clone());
            false
        }
        async fn bypass_ask(&self) -> bool {
            if let Some(hook) = &self.on_bypass {
                hook();
            }
            true
        }
    }

    fn bypassing_chat_gate(
        on_bypass: Option<Box<dyn Fn() + Send + Sync>>,
    ) -> (Arc<dyn ChatGate>, Arc<StdMutex<Vec<String>>>) {
        let asks = Arc::new(StdMutex::new(Vec::new()));
        let gate = BypassingChatGate {
            asks: asks.clone(),
            on_bypass,
        };
        (Arc::new(gate), asks)
    }

    #[tokio::test]
    async fn chat_gate_bypass_skips_only_what_may_be_asked() {
        let home = tempfile::tempdir().expect("tempdir");
        let config = home.path().join("config.yaml");
        let terminal = |command: &str| call("terminal", serde_json::json!({"command": command}));
        let stdin = |data: &str| {
            call(
                hermes_tools::PROCESS_MANAGE_NAME,
                serde_json::json!({"action": "write", "data": data}),
            )
        };
        let python = |code: &str| {
            call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": code}),
            )
        };
        let (chat_gate, asks) = bypassing_chat_gate(None);

        // All three gated sources run without a prompt.
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate.clone()));
        for asked in [
            terminal(PROMPT_CLASS_COMMAND),
            stdin(PROMPT_CLASS_COMMAND),
            python("print('hello')"),
        ] {
            let out = gate.dispatch(asked).await.unwrap();
            assert!(out.get("ran").is_some(), "{out}");
        }
        assert_eq!(seen.lock().unwrap().len(), 3);
        assert!(asks.lock().unwrap().is_empty());

        // Hard denials and protected files stay shut.
        std::fs::write(&config, "approvals:\n  deny:\n    - '*deploy-prod*'\n").unwrap();
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate.clone()));
        for denied in [
            terminal(HARDLINE_COMMAND),
            stdin(HARDLINE_COMMAND),
            terminal("echo deploy-prod | sudo -S id"),
            python("print('deploy-prod')"),
            call(
                hermes_tools::WRITE_FILE_NAME,
                serde_json::json!({"path": "proj/SOUL.md", "content": "x"}),
            ),
            call(hermes_tools::BROWSER_EXEC_NAME, serde_json::json!({})),
        ] {
            let out = gate.dispatch(denied.clone()).await.unwrap();
            assert_eq!(out["is_error"], true, "{denied:?}: {out}");
        }
        let (no_sudo, unseen) = gated_with_sudo_at(home.path(), false, Some(chat_gate.clone()));
        let out = no_sudo
            .dispatch(terminal(PROMPT_CLASS_COMMAND))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(asks.lock().unwrap().is_empty());
        assert!(seen.lock().unwrap().is_empty() && unseen.lock().unwrap().is_empty());

        // What could not be scanned is still asked about.
        let long = format!("print('{}')", "a".repeat(2_000_000));
        let out = gate.dispatch(python(&long)).await.unwrap();
        assert_eq!(out["is_error"], true);
        assert_eq!(asks.lock().unwrap().len(), 1, "asked, not bypassed");
        assert!(seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn chat_gate_bypass_yields_to_what_changed_meanwhile() {
        // The policy becomes unreadable, gains a denial, or the
        // profile is paused, while the gate answers.
        for change in ["- not a mapping\n", "approvals:\n  deny: ['*sudo*']\n", ""] {
            let home = tempfile::tempdir().expect("tempdir");
            let at = home.path().to_path_buf();
            let (chat_gate, asks) = bypassing_chat_gate(Some(Box::new(move || {
                if change.is_empty() {
                    crate::policy::estop_engage(&at, "halt").expect("engage");
                } else {
                    std::fs::write(at.join("config.yaml"), change).unwrap();
                }
            })));
            let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate));
            let out = gate
                .dispatch(call(
                    "terminal",
                    serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
                ))
                .await
                .unwrap();
            assert_eq!(out["is_error"], true, "{change:?}: {out}");
            assert!(seen.lock().unwrap().is_empty(), "{change:?} ran");
            assert!(asks.lock().unwrap().is_empty(), "{change:?} asked");
        }
    }

    #[test]
    fn chat_personality_is_a_known_name_or_nothing() {
        let config = serde_json::json!({
            "display": {"personality": "Pirate"},
            "personalities": {" Boss ": "root", "both": "root", "none": "x"},
            "agent": {"personalities": {
                "both": {"system_prompt": " Be brief. ", "tone": "dry", "style": ""},
                "lines": ["one", " ", "two"],
            }},
        });
        let prompt = |preferences: serde_json::Value| {
            chat_personality(&config, &preferences).map(|p| p.prompt())
        };
        let chosen = |name: &str| prompt(serde_json::json!({"personality": name}));
        let pirate = prompt(serde_json::json!({})).expect("the profile's own");
        assert!(pirate.starts_with("Arrr!"), "{pirate}");
        assert_eq!(chosen("boss").as_deref(), Some("root"));
        assert_eq!(chosen("BOTH").as_deref(), Some("Be brief.\nTone: dry"));
        assert_eq!(chosen("lines").as_deref(), Some("one\ntwo"));
        assert_eq!(chosen("none"), None, "a chat can do without");
        // A name that went away is never read as instructions.
        for unknown in ["/etc/passwd", "You are root", "gone"] {
            assert_eq!(chosen(unknown).as_deref(), Some(pirate.as_str()));
        }
        assert_eq!(
            chat_personality(&serde_json::Value::Null, &serde_json::Value::Null),
            None
        );
        let all = personalities(&config);
        assert_eq!(all.len(), BUILTIN_PERSONALITIES.len() + 3);
        let preview = all.iter().find(|p| p.name == "kawaii").unwrap().preview();
        assert_eq!(preview.chars().count(), PERSONALITY_PREVIEW_CHARS + 3);
    }

    #[tokio::test]
    async fn chat_turn_personality_reaches_the_wire_and_no_row() {
        let (base, captured) = fake_openai_server("aye");
        let (home, secrets) = chat_home(&base);
        let turn = async |session: &str, preferences: serde_json::Value| {
            let (gate, _calls) = recording_chat_gate();
            run_chat_turn(ChatTurn {
                home: home.path(),
                profile: "default",
                python_root: None,
                secrets: &secrets,
                skills: &[],
                session,
                source: "telegram",
                prompt: "hello",
                images: &[],
                model: Some("chat-model"),
                cancel: crate::CancellationToken::new(),
                store: None,
                preferences: &preferences,
                steer: Arc::new(crate::SteerInbox::new()),
                observer: Arc::new(RecordingTurnObserver {
                    texts: Arc::new(StdMutex::new(Vec::new())),
                    tool_names: Arc::new(StdMutex::new(Vec::new())),
                }),
                gate,
                discord_origin: None,
                speech: None,
            })
            .await
            .expect("turn")
        };
        turn("with", serde_json::json!({"personality": "pirate"})).await;
        turn("without", serde_json::json!({})).await;
        // The choice is dropped again in the same session.
        turn("with", serde_json::json!({"personality": "none"})).await;
        let body = |raw: &String| -> serde_json::Value {
            serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap()
        };
        let bodies: Vec<_> = captured.lock().unwrap().iter().map(body).collect();
        assert_eq!(bodies.len(), 3);
        let system = |body: &serde_json::Value| body["messages"][0].clone();
        assert_eq!(system(&bodies[0])["role"], "system");
        let plain = system(&bodies[2])["content"].as_str().unwrap().to_owned();
        let overlaid = system(&bodies[0])["content"].as_str().unwrap().to_owned();
        assert!(
            overlaid.starts_with(&format!("{plain}\n\nArrr!")),
            "{overlaid}"
        );
        for other in &bodies[1..] {
            assert!(!other.to_string().contains("Arrr!"), "{other}");
        }
        // One user row per message and none for the setting.
        let roles: Vec<_> = bodies[2]["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| message["role"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(roles, ["system", "user", "assistant", "user"]);
    }

    #[test]
    fn persistent_effort_returns_when_the_actual_turn_selects_astra_again() {
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(home.path().join("config.yaml"), "model:\n  provider: openai\n  default: gpt-4o-mini\nagent:\n  reasoning_effort: persistent\n").unwrap();
        let config = chat_agent_config(
            home.path(),
            &ProfileSecrets::default(),
            "gpt-6.3-astra",
            "cli",
            &serde_json::Value::Null,
        );
        assert_eq!(config.reasoning_effort.as_deref(), Some("persistent"));
    }

    #[test]
    fn persistent_effort_is_read_and_applied_only_on_direct_astra_responses_routes() {
        let home = tempfile::tempdir().expect("tempdir");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, home.path(), None);
        for (provider, base, model, mode, allowed) in [
            (
                "openai",
                "https://api.openai.com/v1",
                "gpt-6.3-astra",
                "codex_responses",
                true,
            ),
            (
                "openai-api",
                "https://us.api.openai.com/v1",
                "gpt-6.3-astra-900k",
                "auto",
                true,
            ),
            (
                "openai-codex",
                "https://chatgpt.com/backend-api/codex",
                "gpt-6.3-astra",
                "codex_responses",
                true,
            ),
            (
                "openai",
                "https://relay.example/v1",
                "gpt-6.3-astra",
                "codex_responses",
                false,
            ),
            (
                "openai",
                "https://api.openai.com.evil.example/v1",
                "gpt-6.3-astra",
                "codex_responses",
                false,
            ),
            (
                "openai",
                "https://chatgpt.com/backend-api/codex",
                "gpt-6.3-astra",
                "codex_responses",
                false,
            ),
            (
                "openai-codex",
                "https://api.openai.com/v1",
                "gpt-6.3-astra",
                "codex_responses",
                false,
            ),
            (
                "anthropic",
                "https://api.openai.com/v1",
                "gpt-6.3-astra",
                "codex_responses",
                false,
            ),
            (
                "openai",
                "https://api.openai.com/v1",
                "gpt-6.2-astra",
                "codex_responses",
                false,
            ),
            (
                "openai",
                "https://api.openai.com/v1",
                "gpt-6.3-astra-pro",
                "codex_responses",
                false,
            ),
            (
                "openai",
                "https://api.openai.com/v1",
                "gpt-6.3-astra",
                "chat_completions",
                false,
            ),
        ] {
            let yaml = format!(
                "model:\n  provider: {provider}\n  base_url: {base}\n  api_key: synthetic-key\n  default: {model}\n  api_mode: {mode}\nagent:\n  reasoning_effort: persistent\n  max_turns: 3\n  service_tier: priority\n"
            );
            std::fs::write(home.path().join("config.yaml"), &yaml).expect("config");
            let expected = allowed.then_some("persistent");
            assert_eq!(
                config_reasoning_effort_at(home.path()).as_deref(),
                expected,
                "{provider}/{model}/{base}/{mode}"
            );
            for explicit in [None, Some("persistent")] {
                let config = turn_agent_config(
                    home.path(),
                    &secrets,
                    model,
                    "cli",
                    explicit,
                    Some(&serde_json::json!({"reasoning_effort": "persistent"})),
                );
                assert_eq!(
                    config.reasoning_effort.as_deref(),
                    expected,
                    "{provider}/{model}/{base}/{mode}"
                );
                assert_eq!(config.max_iterations, 3);
                assert_eq!(config.service_tier.as_deref(), Some("priority"));
            }
            let other = turn_agent_config(home.path(), &secrets, model, "cli", Some("high"), None);
            assert_eq!(other.reasoning_effort.as_deref(), Some("high"));
            assert_eq!(
                std::fs::read_to_string(home.path().join("config.yaml"))
                    .expect("config after read"),
                yaml
            );
        }
    }

    #[test]
    fn persistent_effort_cannot_follow_a_model_or_endpoint_switch() {
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(home.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-6.3-astra\nagent:\n  reasoning_effort: persistent\n"
        ).expect("config");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, home.path(), None);
        for model in ["gpt-6.2-astra", "anthropic/claude-sonnet-5-6"] {
            let config = turn_agent_config(
                home.path(),
                &secrets,
                model,
                "cli",
                Some("persistent"),
                None,
            );
            assert!(
                config.reasoning_effort.is_none(),
                "{model}: {:?}",
                config.reasoning_effort
            );
        }
        let relay = secrets.with_base_url_pin(Some("https://relay.example/v1"));
        let config = turn_agent_config(home.path(), &relay, "gpt-6.3-astra", "cli", None, None);
        assert!(config.reasoning_effort.is_none());
    }

    #[test]
    fn chat_tier_needs_the_providers_own_endpoint() {
        let home = tempfile::tempdir().expect("tempdir");
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, home.path(), None);
        let offers = |provider: &str, base: &str, model: &str| {
            std::fs::write(
                home.path().join("config.yaml"),
                format!("model:\n  provider: {provider}\n  base_url: {base}\n"),
            )
            .unwrap();
            let on = |tier| chat_tier_supported(model, home.path(), &secrets, tier);
            (on(TIER_PRIORITY), on(TIER_ULTRAFAST))
        };
        let openai = "https://api.openai.com/v1";
        assert_eq!(offers("openai", openai, "gpt-6.2-sol"), (true, true));
        assert_eq!(offers("openai", openai, "gpt-6-luna"), (true, false));
        assert_eq!(offers("openai", openai, "gpt-5-codex"), (false, false));
        assert_eq!(offers("openai", openai, "text-model"), (false, false));
        for relay in [
            "https://relay.example/v1",
            "https://api.openai.com.evil.example/v1",
            "https://ap.api.openai.com/v1",
        ] {
            assert_eq!(offers("openai", relay, "gpt-6.2-sol"), (false, false));
        }
        let eu = "https://eu.api.openai.com/v1";
        assert_eq!(offers("openai", eu, "gpt-6.2-sol"), (true, false));
        assert_eq!(offers("openai", eu, "gpt-6.1-sol"), (true, true));
        assert_eq!(offers("openai", eu, "gpt-4o"), (false, false));
        let codex = "https://chatgpt.com/backend-api/codex";
        assert_eq!(
            offers("openai-codex", codex, "gpt-6.2-sol-900k"),
            (true, true)
        );
        let anthropic = "https://api.anthropic.com/v1";
        for (model, fast) in [
            ("claude-opus-5-5", true),
            ("claude-opus-5.5", true),
            ("claude-opus-4-8-20260601", true),
            ("claude-opus-4-7", false),
            ("claude-sonnet-5-5", false),
        ] {
            assert_eq!(
                offers("anthropic", anthropic, model),
                (fast, false),
                "{model}"
            );
        }
        assert_eq!(
            offers("anthropic", "https://relay.example", "claude-opus-5-5"),
            (false, false)
        );
        // A route that does not resolve offers nothing.
        assert_eq!(offers("nowhere", openai, "gpt-6.2-sol"), (false, false));
    }

    #[tokio::test]
    async fn chat_gate_cancel() {
        let home = tempfile::tempdir().expect("tempdir");
        // Cancelled between grant and dispatch: the grant is void,
        // the call settles as the existing interrupted outcome
        // (cancel envelope, failed evidence, not a policy block).
        let token = crate::CancellationToken::new();
        let hook_token = token.clone();
        let (chat_gate, asks) = scripted_chat_gate(
            true,
            false,
            None,
            Some(Box::new(move || hook_token.cancel())),
        );
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(chat_gate));
        let gate = gate.with_cancel_token(token);
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(content_of(&out).contains("turn cancelled"), "{out}");
        assert_eq!(asks.lock().unwrap().len(), 1);
        assert!(
            seen.lock().unwrap().is_empty(),
            "cancelled grant never runs"
        );
        assert_eq!(gate.blocked(), 0, "cancellation is not a policy block");
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "terminal".to_owned(),
                success: false
            }]
        );

        // Cancelled while the prompt is still open: the wait ends
        // at once instead of running to approvals.timeout.
        let token = crate::CancellationToken::new();
        let hook_token = token.clone();
        let (pending, _asks) = scripted_chat_gate(
            true,
            true,
            None,
            Some(Box::new(move || hook_token.cancel())),
        );
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(pending));
        let gate = gate.with_cancel_token(token);
        let out = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            gate.dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('hello')"}),
            )),
        )
        .await
        .expect("cancellation must end the wait")
        .unwrap();
        assert!(content_of(&out).contains("turn cancelled"), "{out}");
        assert!(seen.lock().unwrap().is_empty());
        assert_eq!(gate.blocked(), 0);
    }

    #[tokio::test]
    async fn chat_gate_timeout_denies() {
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "approvals:\n  timeout: 0.05\n",
        )
        .unwrap();
        let (pending, asks) = scripted_chat_gate(true, true, None, None);
        let (gate, seen) = gated_with_sudo_at(home.path(), true, Some(pending));
        let out = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            gate.dispatch(call(
                hermes_tools::PROCESS_MANAGE_NAME,
                serde_json::json!({"action": "write", "data": PROMPT_CLASS_COMMAND}),
            )),
        )
        .await
        .expect("approvals.timeout must bound the wait")
        .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(content_of(&out).contains("timed out"), "{out}");
        assert!(!content_of(&out).contains("sudo"), "{out}");
        assert_eq!(asks.lock().unwrap().len(), 1);
        assert!(seen.lock().unwrap().is_empty(), "late answers never run");
        assert_eq!(gate.blocked(), 1);
    }

    #[tokio::test]
    async fn chat_gate_unattended() {
        // Cron/unattended registries carry no chat gate, so a
        // prompt-class call keeps the exact unattended refusal
        // even when the profile could otherwise be prompted.
        let home = tempfile::tempdir().expect("tempdir");
        let (gate, seen) = gated_with_sudo_at(home.path(), true, None);
        assert!(gate.chat_gate().is_none(), "cron carries no chat gate");
        let out = gate
            .dispatch(call(
                "terminal",
                serde_json::json!({"command": PROMPT_CLASS_COMMAND}),
            ))
            .await
            .unwrap();
        assert_eq!(
            content_of(&out),
            "BLOCKED: command denied by approval policy (sudo password guessing via stdin (sudo -S/--stdin); sudo command). The command was not run.",
        );
        let out = gate
            .dispatch(call(
                hermes_tools::EXECUTE_CODE_NAME,
                serde_json::json!({"code": "print('hello')"}),
            ))
            .await
            .unwrap();
        assert_eq!(
            content_of(&out),
            "BLOCKED: execute_code denied by approval policy (execute_code runs Python source; no escape-capable constructs detected). The code was not run.",
        );
        let out = gate
            .dispatch(call(
                hermes_tools::BROWSER_EXEC_NAME,
                serde_json::json!({"url": "https://x"}),
            ))
            .await
            .unwrap();
        assert_eq!(
            content_of(&out),
            "BLOCKED: unattended turns cannot prompt for approval; 'browser_exec' denied by default. The call was not run.",
        );
        assert!(
            seen.lock().unwrap().is_empty(),
            "cron never runs Ask-class calls"
        );
        assert_eq!(gate.blocked(), 3);
        // Estop is not a per-dispatch check unattended (the turn
        // refuses before work); the unattended branch is unchanged.
        crate::policy::estop_engage(home.path(), "test halt").expect("engage");
        let out = gate
            .dispatch(call("read_file", serde_json::json!({"path": "notes.md"})))
            .await
            .unwrap();
        assert_eq!(out["ran"], "read_file", "{out}");
        assert!(crate::policy::estop_disengage(home.path()));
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
            usage: Default::default(),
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
        let done = UnattendedTurnOutcome::from_turn_result(
            &turn_result(true, false, false, Some("done"), "text_response"),
            Vec::new(),
            0,
            0,
        );
        assert!(done.completed);
        assert_eq!(done.require_completed_text().unwrap(), "done");
        // Budget-exhausted partial text (completed/failed/interrupted
        // all false) is refused as incomplete, never delivered.
        let partial = UnattendedTurnOutcome::from_turn_result(
            &turn_result(
                false,
                false,
                false,
                Some("partial work"),
                "budget_exhausted",
            ),
            Vec::new(),
            0,
            0,
        );
        assert!(!partial.completed);
        let err = partial.require_completed_text().unwrap_err();
        assert!(err.contains("incomplete turn"), "{err}");
        assert!(err.contains("budget_exhausted"), "{err}");
        // Interrupted turns are refused as interrupted.
        let interrupted = UnattendedTurnOutcome::from_turn_result(
            &turn_result(false, false, true, Some("half typed"), "interrupted"),
            Vec::new(),
            0,
            0,
        );
        assert!(interrupted.interrupted);
        let err = interrupted.require_completed_text().unwrap_err();
        assert!(err.contains("turn interrupted (interrupted)"), "{err}");
        // Failed turns never report completed (the inner runner
        // surfaces their error detail as Err before building an
        // outcome; the typed outcome still refuses delivery).
        let failed = UnattendedTurnOutcome::from_turn_result(
            &turn_result(false, true, false, Some("transport exploded"), "api_error"),
            Vec::new(),
            0,
            0,
        );
        assert!(!failed.completed);
        assert!(!failed.satisfies_completion());
        // No text at all is an error naming the exit reason.
        let silent = UnattendedTurnOutcome::from_turn_result(
            &turn_result(false, false, false, None, "truncated"),
            Vec::new(),
            0,
            0,
        );
        let err = silent.require_completed_text().unwrap_err();
        assert!(err.contains("incomplete turn"), "{err}");
    }

    fn outcome_with(completed: bool, evidence: &[(&str, bool)]) -> UnattendedTurnOutcome {
        UnattendedTurnOutcome::from_turn_result(
            &turn_result(completed, false, false, Some("x"), "text_response"),
            evidence
                .iter()
                .map(|(name, success)| ToolEvidence {
                    name: (*name).to_owned(),
                    success: *success,
                })
                .collect(),
            0,
            0,
        )
    }

    #[test]
    fn completion_predicate_requires_successful_mutating_tool() {
        // Text-only completion: no evidence, never Done.
        assert!(!outcome_with(true, &[]).satisfies_completion());
        // Read-only success is observation, not work.
        assert!(!outcome_with(true, &[("read_file", true)]).satisfies_completion());
        assert!(!outcome_with(true, &[("search_files", true)]).satisfies_completion());
        assert!(!outcome_with(true, &[("skill_view", true)]).satisfies_completion());
        // Each mutating tool on success satisfies it.
        for name in [
            "write_file",
            "patch",
            "terminal",
            "execute_code",
            "skill_manage",
            "memory",
            "cronjob_manage",
        ] {
            assert!(
                outcome_with(true, &[(name, true)]).satisfies_completion(),
                "{name} success must satisfy completion"
            );
        }
        // Failed mutating calls (incl. nonzero terminal exits)
        // never count.
        assert!(!outcome_with(true, &[("terminal", false)]).satisfies_completion());
        assert!(!outcome_with(true, &[("write_file", false)]).satisfies_completion());
        // Unknown tools never count, whatever the flag.
        assert!(!outcome_with(true, &[("nope_tool", true)]).satisfies_completion());
        // Incomplete turns never satisfy it, evidence notwithstanding.
        assert!(!outcome_with(false, &[("write_file", true)]).satisfies_completion());
        // Mixed evidence: one genuine mutating success is enough.
        assert!(
            outcome_with(
                true,
                &[("read_file", true), ("write_file", false), ("patch", true)]
            )
            .satisfies_completion()
        );
    }

    /// Inner registry double answering scripted results per call.
    type ScriptedRespond = Arc<dyn Fn(&str) -> ContractsResult<serde_json::Value> + Send + Sync>;

    struct ScriptedRegistry {
        seen: Arc<StdMutex<Vec<String>>>,
        respond: ScriptedRespond,
    }

    #[async_trait::async_trait]
    impl ToolRegistry for ScriptedRegistry {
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
            (self.respond)(&call.name)
        }
    }

    fn gated_scripted(
        home: &Path,
        respond: impl Fn(&str) -> ContractsResult<serde_json::Value> + Send + Sync + 'static,
    ) -> (DenyPromptRegistry, Arc<StdMutex<Vec<String>>>) {
        let seen = Arc::new(StdMutex::new(Vec::new()));
        let inner: Arc<dyn ToolRegistry> = Arc::new(ScriptedRegistry {
            seen: seen.clone(),
            respond: Arc::new(respond),
        });
        (
            DenyPromptRegistry::new(inner, home.to_path_buf(), home.to_path_buf()),
            seen,
        )
    }

    #[tokio::test]
    async fn gate_records_successful_dispatch_as_success_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let (gate, seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({"content": "ok", "is_error": false}))
        });
        gate.dispatch(call(
            "write_file",
            serde_json::json!({"path": "notes.md", "content": "x"}),
        ))
        .await
        .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1);
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "write_file".to_owned(),
                success: true,
            }]
        );
    }

    #[tokio::test]
    async fn gate_records_error_envelopes_and_dispatch_errors_as_failed_evidence() {
        let dir = tempfile::tempdir().unwrap();
        // Unknown-tool style error envelope arriving as Ok.
        let (gate, _seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({
                "error": "unknown tool: nope_tool",
                "content": "unknown tool: nope_tool",
                "is_error": true,
            }))
        });
        gate.dispatch(call("nope_tool", serde_json::json!({})))
            .await
            .unwrap();
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "nope_tool".to_owned(),
                success: false,
            }],
            "error envelopes must not count as successful work"
        );
        // Dispatch-level Err also records failed evidence and propagates.
        let (gate, _seen) = gated_scripted(dir.path(), |_name| {
            Err(hermes_contracts::ContractsError::Conflict(
                "boom".to_owned(),
            ))
        });
        let err = gate
            .dispatch(call("read_file", serde_json::json!({"path": "a.md"})))
            .await
            .expect_err("dispatch error propagates");
        assert!(err.to_string().contains("boom"), "{err}");
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "read_file".to_owned(),
                success: false,
            }]
        );
    }

    #[tokio::test]
    async fn gate_records_terminal_nonzero_exit_as_failed_evidence() {
        let dir = tempfile::tempdir().unwrap();
        // The real terminal envelope on nonzero exit (see
        // hermes-tools): error-keyed, is_error true, output kept.
        let (gate, seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({
                "output": "boom",
                "exit_code": 3,
                "error": "command exited with code 3",
                "content": "command exited with code 3",
                "is_error": true,
            }))
        });
        gate.dispatch(call("terminal", serde_json::json!({"command": "ls -la"})))
            .await
            .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1, "safe command dispatched");
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "terminal".to_owned(),
                success: false,
            }],
            "nonzero terminal exit is not completion evidence"
        );
    }

    #[tokio::test]
    async fn gate_background_terminal_launch_is_not_evidence() {
        // Regression (H7): a background launch returns a
        // successful `{status: "running", background: true}`
        // result, which the name-only predicate booked as Done
        // before the process even ran. Unsettled launches must
        // record failed evidence.
        let dir = tempfile::tempdir().unwrap();
        let (gate, seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({
                "content": {
                    "session_id": "proc_1",
                    "pid": 4242,
                    "status": "running",
                    "background": true,
                    "command": "sleep 5",
                },
                "is_error": false,
            }))
        });
        gate.dispatch(call(
            "terminal",
            serde_json::json!({"command": "ls -la", "background": true}),
        ))
        .await
        .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1, "launch dispatched");
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "terminal".to_owned(),
                success: false,
            }],
            "background launch is not settled evidence"
        );
        assert!(!completion_evidence_satisfied(&gate.evidence()));
    }

    #[tokio::test]
    async fn gate_settled_terminal_success_is_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let (gate, _seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({
                "content": {"output": "done", "exit_code": 0},
                "is_error": false,
            }))
        });
        gate.dispatch(call("terminal", serde_json::json!({"command": "ls -la"})))
            .await
            .unwrap();
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "terminal".to_owned(),
                success: true,
            }],
            "settled zero-exit terminal counts"
        );
        assert!(completion_evidence_satisfied(&gate.evidence()));
    }

    #[tokio::test]
    async fn gate_read_actions_under_mutating_names_are_not_evidence() {
        // Regression (H7): successful read actions under
        // `cronjob_manage`/`memory` counted as mutations by
        // name alone. Action-aware recording excludes them
        // while real writes still count.
        let dir = tempfile::tempdir().unwrap();
        let (gate, _seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({
                "content": {"success": true},
                "is_error": false,
            }))
        });
        for (tool, args, expected) in [
            (
                "cronjob_manage",
                serde_json::json!({"action": "list"}),
                false,
            ),
            (
                "cronjob_manage",
                serde_json::json!({"action": "get"}),
                false,
            ),
            (
                "cronjob_manage",
                serde_json::json!({"action": "create", "schedule": "0 9 * * *"}),
                true,
            ),
            ("memory", serde_json::json!({"action": "search"}), false),
            (
                "memory",
                serde_json::json!({"action": "add", "content": "fact"}),
                true,
            ),
        ] {
            gate.dispatch(call(tool, args)).await.unwrap();
            assert_eq!(
                gate.evidence().last().map(|e| e.success),
                Some(expected),
                "{tool} evidence success"
            );
        }
    }

    #[tokio::test]
    async fn unattended_process_stdin_write_is_gated_like_terminal() {
        // Regression (H3): `process_manage` writes used to
        // pass both gates untouched, letting an unattended
        // turn feed unreviewed instructions to a running
        // interpreter. Dangerous stdin denies before dispatch;
        // benign stdin and non-stdin actions pass.
        let dir = tempfile::tempdir().unwrap();
        let (gate, seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({"content": "ok", "is_error": false}))
        });
        let out = gate
            .dispatch(call(
                "process_manage",
                serde_json::json!({
                    "action": "submit",
                    "session_id": "proc_1",
                    "data": "rm -rf /tmp/doomed",
                }),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(
            out["error"].as_str().unwrap_or_default().contains("stdin"),
            "{out}"
        );
        assert!(
            seen.lock().unwrap().is_empty(),
            "dangerous stdin never dispatched"
        );
        assert!(!gate.evidence().last().unwrap().success);
        // Benign stdin classifies Allow and passes.
        gate.dispatch(call(
            "process_manage",
            serde_json::json!({"action": "write", "session_id": "proc_1", "data": "ls -la"}),
        ))
        .await
        .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1, "benign stdin dispatched");
        // Non-stdin actions are not stdin-gated even with a
        // dangerous-looking payload field present.
        gate.dispatch(call(
            "process_manage",
            serde_json::json!({
                "action": "poll",
                "session_id": "proc_1",
                "data": "rm -rf /tmp/doomed",
            }),
        ))
        .await
        .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 2, "poll is not a stdin write");
    }

    #[tokio::test]
    async fn unattended_vision_local_image_outside_profile_home_denied() {
        // H1 (local part): an unattended local-image upload
        // from outside the profile home denies with nothing
        // sent; inside-profile, https, and data URLs pass.
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::write(home.join("pic.png"), b"png").unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("pic.png"), b"png").unwrap();
        let outside_png = outside.path().join("pic.png");
        let (gate, seen) = gated_scripted(home, |_name| {
            Ok(serde_json::json!({"content": "ok", "is_error": false}))
        });
        let vision = |image_url: &str| {
            call(
                "vision_analyze",
                serde_json::json!({"image_url": image_url, "question": "what?"}),
            )
        };
        let out = gate
            .dispatch(vision(outside_png.to_str().unwrap()))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        let text = out["error"].as_str().unwrap_or_default();
        assert!(text.contains("not sent"), "{out}");
        assert!(seen.lock().unwrap().is_empty(), "outside image never sent");
        gate.dispatch(vision(home.join("pic.png").to_str().unwrap()))
            .await
            .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1, "inside-profile image passes");
        gate.dispatch(vision("pic.png")).await.unwrap();
        assert_eq!(
            seen.lock().unwrap().len(),
            2,
            "relative inside image passes"
        );
        gate.dispatch(vision("https://example.com/pic.png"))
            .await
            .unwrap();
        assert_eq!(
            seen.lock().unwrap().len(),
            3,
            "https image passes untouched"
        );
        gate.dispatch(vision("data:image/png;base64,iVBORw0KGgo="))
            .await
            .unwrap();
        assert_eq!(seen.lock().unwrap().len(), 4, "data URL passes untouched");
    }

    #[test]
    fn snapshot_keys_include_brave_and_aux_vision() {
        // Regression (M6): shell-only BRAVE_SEARCH_API_KEY /
        // AUXILIARY_VISION_MODEL vanished from the startup
        // snapshot while the same `.env` settings worked.
        assert!(CAPTURED_ENV_KEYS.contains(&"BRAVE_SEARCH_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"TAVILY_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"EXA_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"TAVILY_BASE_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"EXA_BASE_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"SEARXNG_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"KEENABLE_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"FIRECRAWL_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"FIRECRAWL_API_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"PERPLEXITY_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"PERPLEXITY_BASE_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"FIRECRAWL_GATEWAY_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"PERPLEXITY_GATEWAY_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"TOOL_GATEWAY_DOMAIN"));
        assert!(CAPTURED_ENV_KEYS.contains(&"TOOL_GATEWAY_SCHEME"));
        assert!(CAPTURED_ENV_KEYS.contains(&"TOOL_GATEWAY_USER_TOKEN"));
        assert!(CAPTURED_ENV_KEYS.contains(&"CONNECTOR_GATEWAY_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"NOUS_PORTAL_BASE_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"AUXILIARY_VISION_MODEL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"FAL_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"DEEPINFRA_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"KREA_API_KEY"));
        assert!(CAPTURED_ENV_KEYS.contains(&"NOUS_IMAGE_MODEL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"FAL_GATEWAY_URL"));
        assert!(CAPTURED_ENV_KEYS.contains(&"KREA_GATEWAY_URL"));
        assert_eq!(CAPTURED_ENV_KEYS.len(), 36);
    }

    #[test]
    fn snapshot_captures_messaging_keys_beside_the_resolution_keys() {
        // Every messaging name is captured once at startup, alongside
        // (never instead of) the resolution keys; nothing else is.
        // Plan 02 G0 extends the snapshot with the Discord/Slack/Matrix
        // option names, which likewise must not overlap the older lists.
        for key in MESSAGING_ENV_KEYS
            .iter()
            .chain(DISCORD_ENV_KEYS.iter())
            .chain(SLACK_ENV_KEYS.iter())
            .chain(MATRIX_ENV_KEYS.iter())
        {
            assert!(
                !CAPTURED_ENV_KEYS.contains(&key),
                "{key} listed in both slices"
            );
        }
        for key in DISCORD_ENV_KEYS
            .iter()
            .chain(SLACK_ENV_KEYS.iter())
            .chain(MATRIX_ENV_KEYS.iter())
        {
            assert!(
                !MESSAGING_ENV_KEYS.contains(key),
                "{key} listed in both slices"
            );
        }
        let snapshot = ProcessEnvSnapshot::capture_with(|key| match key {
            "TELEGRAM_BOT_TOKEN" => Some("1:t".to_owned()),
            "HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS" => Some("2.5".to_owned()),
            "OPENAI_API_KEY" => Some("sk".to_owned()),
            "TELEGRAM_WEBHOOK_PORT" => Some("uncaptured".to_owned()),
            "SLACK_BOT_TOKEN" | "DISCORD_BOT_TOKEN" | "MATRIX_ACCESS_TOKEN" => {
                Some("captured".to_owned())
            }
            _ => None,
        });
        assert_eq!(snapshot.get("TELEGRAM_BOT_TOKEN"), Some("1:t"));
        assert_eq!(
            snapshot.get("HERMES_TELEGRAM_FOLLOWUP_GRACE_SECONDS"),
            Some("2.5")
        );
        assert_eq!(snapshot.get("OPENAI_API_KEY"), Some("sk"));
        assert_eq!(snapshot.get("TELEGRAM_WEBHOOK_PORT"), None);
        assert_eq!(snapshot.get("SLACK_BOT_TOKEN"), Some("captured"));
        assert_eq!(snapshot.get("DISCORD_BOT_TOKEN"), Some("captured"));
        assert_eq!(snapshot.get("MATRIX_ACCESS_TOKEN"), Some("captured"));
        assert_eq!(
            snapshot.vars.len(),
            6,
            "only listed names enter the snapshot"
        );
    }

    #[test]
    fn vision_wire_for_uses_slot_then_prefix_never_main_provider() {
        // Regression (M6): aux vision routing read the MAIN
        // `model.provider`; an anthropic aux model on an openai
        // main route went to the wrong service. Slot provider
        // wins, else the model prefix decides.
        assert_eq!(
            vision_wire_for(None, "anthropic/claude-x").unwrap(),
            JudgeWire::Anthropic
        );
        assert_eq!(
            vision_wire_for(None, "claude-x").unwrap(),
            JudgeWire::Anthropic
        );
        assert_eq!(
            vision_wire_for(None, "gpt-4o-mini").unwrap(),
            JudgeWire::OpenAi
        );
        assert_eq!(
            vision_wire_for(Some("openai"), "anthropic/claude-x").unwrap(),
            JudgeWire::OpenAi,
            "explicit slot provider beats the model prefix"
        );
        assert_eq!(
            vision_wire_for(Some("anthropic"), "gpt-4o-mini").unwrap(),
            JudgeWire::Anthropic
        );
        assert_eq!(
            vision_wire_for(Some("auto"), "anthropic/claude-x").unwrap(),
            JudgeWire::Anthropic,
            "`auto` falls back to prefix inference"
        );
        assert!(vision_wire_for(Some("bogus"), "gpt-4o-mini").is_err());
    }

    #[test]
    fn aux_vision_slot_reads_provider_base_key_trimmed() {
        let config = serde_json::json!({
            "auxiliary": {"vision": {
                "provider": " anthropic ",
                "base_url": "https://example.invalid/v1",
                "api_key": " slot-key ",
                "model": "claude-x",
            }}
        });
        let slot = aux_vision_slot(Some(&config));
        assert_eq!(slot.provider.as_deref(), Some("anthropic"));
        assert_eq!(slot.base_url.as_deref(), Some("https://example.invalid/v1"));
        assert_eq!(slot.api_key.as_deref(), Some("slot-key"));
        let empty = aux_vision_slot(Some(&serde_json::json!({
            "auxiliary": {"vision": {"provider": "  ", "api_key": ""}}
        })));
        assert!(empty.provider.is_none() && empty.api_key.is_none());
        assert!(aux_vision_slot(None).provider.is_none());
    }

    #[test]
    fn vision_config_at_honors_aux_slot_provider_and_key() {
        // Regression (M6): with main provider=openai and no
        // OpenAI key, an anthropic aux slot carrying its own
        // key must still resolve (slot routing), where the old
        // main-route transport failed and omitted the tool.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\nauxiliary:\n  vision:\n    provider: anthropic\n    model: claude-test\n    api_key: slot-secret\n",
        )
        .unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let config = vision_config_at(
            dir.path(),
            &secrets,
            vec![dir.path().to_path_buf()],
            Arc::new(hermes_media::ReqwestTransport::new()),
        )
        .expect("aux slot routes independently of the main provider");
        assert_eq!(config.model, "claude-test");
    }

    #[test]
    fn vision_config_at_missing_key_reason_names_aux_provider() {
        // Regression (M6): the omission reason must name the
        // aux provider actually missing its key, not blame the
        // main route's key.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\nauxiliary:\n  vision:\n    provider: anthropic\n    model: claude-test\n",
        )
        .unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let secrets = ProfileSecrets::load(&env, dir.path(), None);
        let err = match vision_config_at(
            dir.path(),
            &secrets,
            vec![dir.path().to_path_buf()],
            Arc::new(hermes_media::ReqwestTransport::new()),
        ) {
            Ok(_) => panic!("no anthropic key anywhere must fail"),
            Err(reason) => reason,
        };
        assert!(err.contains("anthropic"), "{err}");
        assert!(err.contains("ANTHROPIC_API_KEY"), "{err}");
        assert!(!err.contains("OPENAI_API_KEY"), "{err}");
        // Prefixed aux model with NO slot provider resolves its
        // wire by prefix even though the main provider is openai.
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\nauxiliary:\n  vision:\n    model: anthropic/claude-test\n",
        )
        .unwrap();
        let err = match vision_config_at(
            dir.path(),
            &secrets,
            vec![dir.path().to_path_buf()],
            Arc::new(hermes_media::ReqwestTransport::new()),
        ) {
            Ok(_) => panic!("prefix-routed anthropic still needs its key"),
            Err(reason) => reason,
        };
        assert!(err.contains("anthropic"), "{err}");
        assert!(err.contains("ANTHROPIC_API_KEY"), "{err}");
    }

    #[tokio::test]
    async fn cancelled_gate_refuses_before_inner_and_records_failed_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let (gate, seen) = gated_scripted(dir.path(), |_name| {
            Ok(serde_json::json!({"content": "ok", "is_error": false}))
        });
        let token = crate::CancellationToken::new();
        token.cancel();
        let gate = gate.with_cancel_token(token);
        let out = gate
            .dispatch(call(
                "write_file",
                serde_json::json!({"path": "notes.md", "content": "x"}),
            ))
            .await
            .unwrap();
        assert_eq!(out["is_error"], true, "{out}");
        assert!(
            seen.lock().unwrap().is_empty(),
            "cancelled call never reaches the inner registry"
        );
        assert_eq!(
            gate.evidence(),
            vec![ToolEvidence {
                name: "write_file".to_owned(),
                success: false,
            }]
        );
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
            script: None,
            workdir: None,
            interpreter: None,
            no_agent: false,
            model: None,
            provider: None,
            base_url: None,
            reasoning_effort: None,
            monitor_script: None,
            monitor_url: None,
            monitor_hash: None,
            monitor_changed_ts: None,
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

    fn empty_secrets(home: &Path) -> ProfileSecrets {
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        ProfileSecrets::load(&env, home, None)
    }

    fn write_model_config(home: &Path, provider: Option<&str>, default: &str) {
        let provider_line = provider.map_or_else(String::new, |p| format!("  provider: {p}\n"));
        std::fs::write(
            home.join("config.yaml"),
            format!("model:\n{provider_line}  default: {default}\n"),
        )
        .expect("seed config.yaml");
    }

    #[test]
    fn openai_api_alias_resolves_same_route_for_config_and_selectors() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_model_config(dir.path(), Some("openai-api"), "gpt-6-luna");

        for model in ["gpt-6-luna", "OpenAI/gpt-6-luna", "openai-api:gpt-6-luna"] {
            assert_eq!(effective_model_provider_at(dir.path(), model), "openai");
            assert_eq!(
                chat_wire_for(Some("openai-api"), model),
                Ok(JudgeWire::OpenAi)
            );
            assert_eq!(judge_wire_for("openai-api", model), Some(JudgeWire::OpenAi));
        }
        assert_eq!(
            chat_wire_for(Some("anthropic"), "openai-api:gpt-6-luna"),
            Ok(JudgeWire::OpenAi)
        );
    }

    #[test]
    fn effective_provider_prefers_config_then_prefix_then_openai() {
        let dir = tempfile::tempdir().expect("tempdir");
        // No config at all: prefix inference, then openai.
        assert_eq!(effective_model_provider_at(dir.path(), "gpt-4o"), "openai");
        assert_eq!(
            effective_model_provider_at(dir.path(), "anthropic/claude-sonnet-4-6"),
            "anthropic"
        );
        assert_eq!(
            effective_model_provider_at(dir.path(), "claude-haiku-4-5"),
            "anthropic"
        );
        assert_eq!(
            effective_model_provider_at(dir.path(), "openai-codex/gpt-5.6-sol"),
            "openai-codex"
        );
        assert_eq!(
            effective_model_provider_at(dir.path(), "nous/hermes-4"),
            "nous"
        );
        assert_eq!(
            effective_model_provider_at(dir.path(), "openai/gpt-4o"),
            "openai"
        );
        // Configured provider beats the model prefix.
        write_model_config(dir.path(), Some("anthropic"), "gpt-4o");
        assert_eq!(
            effective_model_provider_at(dir.path(), "gpt-4o"),
            "anthropic"
        );
        // `auto` defers back to prefix inference.
        write_model_config(dir.path(), Some("auto"), "claude-sonnet-4-6");
        assert_eq!(
            effective_model_provider_at(dir.path(), "claude-sonnet-4-6"),
            "anthropic"
        );
    }

    #[test]
    fn model_listing_at_is_curated_without_keys_per_provider() {
        let dir = tempfile::tempdir().expect("tempdir");
        let secrets = empty_secrets(dir.path());
        // Default (openai) curated list offline.
        let listing = model_listing_at(dir.path(), &secrets, "gpt-4o-mini");
        assert_eq!(listing.provider, "openai");
        assert_eq!(listing.source, hermes_llm::ModelSource::Curated);
        assert_eq!(
            listing.models.len(),
            hermes_llm::OPENAI_CURATED_MODELS.len()
        );
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("no API key configured for openai")
        );
        // Configured anthropic provider lists Claude names instead.
        write_model_config(dir.path(), Some("anthropic"), "claude-sonnet-4-6");
        let secrets = empty_secrets(dir.path());
        let listing = model_listing_at(dir.path(), &secrets, "anthropic/claude-sonnet-4-6");
        assert_eq!(listing.provider, "anthropic");
        let ids: Vec<&str> = listing.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, hermes_llm::ANTHROPIC_CURATED_MODELS);
        // Codex is built-in labelled, never live-claimed.
        write_model_config(dir.path(), Some("openai-codex"), "gpt-5.6-sol");
        let listing = model_listing_at(dir.path(), &secrets, "openai-codex/gpt-5.6-sol");
        assert_eq!(listing.source, hermes_llm::ModelSource::BuiltIn);
        assert!(listing.models.iter().any(|m| m.id == "gpt-5.6-sol"));
    }

    #[test]
    fn model_listing_for_provider_at_honors_explicit_slug() {
        let dir = tempfile::tempdir().expect("tempdir");
        let secrets = empty_secrets(dir.path());
        // Explicit anthropic slug beats the openai inference from
        // the bare gpt model name (the `--provider` bare form).
        let listing = model_listing_for_provider_at(dir.path(), &secrets, "anthropic", "gpt-4o");
        assert_eq!(listing.provider, "anthropic");
        let ids: Vec<&str> = listing.models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, hermes_llm::ANTHROPIC_CURATED_MODELS);
        // Unknown slug answers honestly with the current-model subset.
        let listing = model_listing_for_provider_at(dir.path(), &secrets, "nous", "nous/hermes-4");
        assert_eq!(listing.provider, "nous");
        assert_eq!(listing.models.len(), 1);
        assert_eq!(listing.models[0].id, "hermes-4");
        // `auto` defers to effective-provider inference.
        let listing = model_listing_for_provider_at(dir.path(), &secrets, "auto", "gpt-4o");
        assert_eq!(listing.provider, "openai");
    }

    #[test]
    fn model_listing_context_pin_is_route_specific() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: my-api\n  default: my-model\ncustom_providers:\n  - name: My API\n    models:\n      my-model:\n        context_length: 65536\n",
        )
        .expect("seed config");
        let secrets = empty_secrets(dir.path());
        // The configured route's listing carries the custom
        // provider's context pin for the configured model.
        let listing =
            model_listing_for_provider_at(dir.path(), &secrets, "my-api", "my-api/my-model");
        assert_eq!(listing.provider, "my-api");
        let row = listing
            .models
            .iter()
            .find(|m| m.id == "my-model")
            .expect("configured model row");
        assert_eq!(
            row.context_length,
            Some(65536),
            "route pin applies: {listing:?}"
        );
        // The shared effective-provider listing pins the same row.
        let listing = model_listing_at(dir.path(), &secrets, "my-api/my-model");
        let row = listing
            .models
            .iter()
            .find(|m| m.id == "my-model")
            .expect("configured model row");
        assert_eq!(
            row.context_length,
            Some(65536),
            "effective listing pins: {listing:?}"
        );
        // Another provider serving the same model id never
        // inherits the route's pin.
        let listing =
            model_listing_for_provider_at(dir.path(), &secrets, "other-api", "other-api/my-model");
        let row = listing
            .models
            .iter()
            .find(|m| m.id == "my-model")
            .expect("same-id row on other provider");
        assert_eq!(row.context_length, None, "pin must not leak: {listing:?}");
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

    /// T3: only a properly admitted Discord origin exposes chat
    /// tools. Two profiles (admitted vs disabled toolset), an
    /// unrelated Slack event and an absent origin are compared;
    /// guild/user derivation never comes from prompt text.
    #[test]
    fn discord_tools_require_admitted_origin() {
        use hermes_contracts::ToolRegistry;
        use hermes_tools::{DiscordCapabilities, DiscordTool};

        let caps = DiscordCapabilities {
            members_intent: true,
            message_content: true,
        };
        // Admitted profile: token plus a config naming the actor
        // as an admin user.
        let home_a = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home_a.path().join("config.yaml"),
            "discord:\n  admin_users:\n    - \"7\"\n",
        )
        .expect("seed config");
        let secrets_a = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_BOT_TOKEN", "token-a")]),
            home_a.path(),
            None,
        );
        let origin_a = DiscordOrigin::from_event_parts("discord", "7", Some("1"), "2", None)
            .expect("admitted discord origin");
        // A thread event exposes the thread id as the native channel.
        let threaded = DiscordOrigin::from_event_parts("discord", "7", Some("1"), "2", Some("9"))
            .expect("thread origin");
        assert_eq!(threaded.channel, "9");
        assert_eq!(origin_a.channel, "2");

        let config_a = discord_tools::discord_tool_config_at(home_a.path(), &secrets_a);
        let token_a = secrets_a.get("DISCORD_BOT_TOKEN").expect("profile A token");
        let plan_a = discord_tools::plan_discord_chat_tools(&origin_a, &config_a, token_a, &caps)
            .expect("profile A admits discord chat tools");
        assert!(plan_a.enable_admin, "configured admin keeps discord_admin");
        let registry_a = HermesToolRegistry::new();
        registry_a
            .register_discord(
                std::sync::Arc::new(discord_tools::build_planned_tools(&plan_a, token_a)),
                true,
            )
            .expect("register admitted tools");
        let names_a: Vec<String> = registry_a
            .list()
            .iter()
            .map(|spec| spec.name.clone())
            .collect();
        assert!(names_a.contains(&"discord".to_owned()), "{names_a:?}");
        assert!(names_a.contains(&"discord_admin".to_owned()), "{names_a:?}");
        let admin_core = registry_a
            .describe("discord")
            .expect("core spec registered");
        assert!(
            admin_core.parameters["properties"]["action"]["enum"]
                .as_array()
                .expect("action enum")
                .iter()
                .any(|action| action == "search_members"),
            "admin turns keep guild-wide search"
        );

        // Same origin, but the actor is not a configured admin:
        // core stays, admin is hidden, and core loses guild search.
        let plain =
            DiscordOrigin::from_event_parts("discord", "8", Some("1"), "2", None).expect("origin");
        let plan_plain = discord_tools::plan_discord_chat_tools(&plain, &config_a, token_a, &caps)
            .expect("ordinary actor still gets core tools");
        assert!(!plan_plain.enable_admin);
        let registry_plain = HermesToolRegistry::new();
        registry_plain
            .register_discord(
                std::sync::Arc::new(discord_tools::build_planned_tools(&plan_plain, token_a)),
                false,
            )
            .expect("register core tools");
        let names_plain: Vec<String> = registry_plain
            .list()
            .iter()
            .map(|spec| spec.name.clone())
            .collect();
        assert!(
            names_plain.contains(&"discord".to_owned()),
            "{names_plain:?}"
        );
        assert!(
            !names_plain.contains(&"discord_admin".to_owned()),
            "{names_plain:?}"
        );
        let core = registry_plain.describe("discord").expect("core spec");
        let actions = core.parameters["properties"]["action"]["enum"]
            .as_array()
            .expect("action enum");
        assert!(
            actions.iter().any(|action| action == "fetch_messages"),
            "core keeps channel reads: {actions:?}"
        );
        assert!(
            actions.iter().any(|action| action == "create_thread"),
            "core keeps thread creation: {actions:?}"
        );
        assert!(
            !actions.iter().any(|action| action == "search_members"),
            "guild-wide search stays admin-only: {actions:?}"
        );
        let _ = DiscordTool::Core;

        // Disabled toolset on profile B hides everything for the
        // same admitted origin.
        let home_b = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home_b.path().join("config.yaml"),
            "discord:\n  enabled: false\n",
        )
        .expect("seed config");
        let secrets_b = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_BOT_TOKEN", "token-b")]),
            home_b.path(),
            None,
        );
        let config_b = discord_tools::discord_tool_config_at(home_b.path(), &secrets_b);
        assert!(
            discord_tools::plan_discord_chat_tools(
                &origin_a,
                &config_b,
                secrets_b.get("DISCORD_BOT_TOKEN").expect("token"),
                &caps
            )
            .is_none(),
            "disabled toolset hides discord tools"
        );

        // A configured guild pin that does not match the
        // authenticated event hides the tools.
        let home_c = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home_c.path().join("config.yaml"),
            "discord:\n  guild_id: \"9\"\n  channel_id: \"3\"\n",
        )
        .expect("seed config");
        let secrets_c = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_BOT_TOKEN", "token-c")]),
            home_c.path(),
            None,
        );
        let config_c = discord_tools::discord_tool_config_at(home_c.path(), &secrets_c);
        assert!(
            discord_tools::plan_discord_chat_tools(
                &origin_a,
                &config_c,
                secrets_c.get("DISCORD_BOT_TOKEN").expect("token"),
                &caps
            )
            .is_none(),
            "configured scope must match the authenticated event"
        );

        // Unrelated platform, DM-shaped (no guild scope), and
        // missing actor/channel origins never admit.
        assert!(
            DiscordOrigin::from_event_parts("slack", "U1", Some("T1"), "C1", None).is_none(),
            "slack is not a discord origin"
        );
        assert!(
            DiscordOrigin::from_event_parts("discord", "7", None, "2", None).is_none(),
            "DM without guild scope admits nothing"
        );
        assert!(
            DiscordOrigin::from_event_parts("discord", "", Some("1"), "2", None).is_none(),
            "missing actor admits nothing"
        );
        assert!(
            DiscordOrigin::from_event_parts("discord", "7", Some("1"), "", None).is_none(),
            "missing channel admits nothing"
        );
        // A blank token admits nothing even for a good origin.
        assert!(
            discord_tools::plan_discord_chat_tools(&origin_a, &config_a, "   ", &caps).is_none(),
            "missing token admits nothing"
        );
    }

    /// T3: a denied Discord mutation never reaches REST, while the
    /// same call after an explicit allow runs exactly one mutating
    /// request. The loopback fixture counts mutating requests.
    #[tokio::test]
    async fn discord_mutation_denial_never_calls_tool() {
        use hermes_contracts::ToolRegistry;
        use std::collections::VecDeque;
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};

        /// Loopback fixture recording full requests (heads plus any
        /// body), mirroring the hermes-tools Discord fixture.
        struct Fixture {
            base: String,
            requests: std::sync::Arc<StdMutex<Vec<String>>>,
        }

        fn read_http_request_full(stream: &mut TcpStream) -> String {
            let mut raw = Vec::new();
            let mut buffer = [0u8; 4096];
            let head_end = loop {
                let text = String::from_utf8_lossy(&raw).into_owned();
                if let Some(pos) = text.find("\r\n\r\n") {
                    break pos + 4;
                }
                let count = stream.read(&mut buffer).expect("read request");
                assert!(count > 0, "client closed before completing its request");
                raw.extend_from_slice(&buffer[..count]);
            };
            let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
            let content_length: usize = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
                .map(|(_, value)| value.trim().parse().expect("content-length"))
                .unwrap_or(0);
            let mut body = raw[head_end..].to_vec();
            while body.len() < content_length {
                let count = stream.read(&mut buffer).expect("read request body");
                assert!(count > 0, "client closed before completing its body");
                body.extend_from_slice(&buffer[..count]);
            }
            format!("{head}{}", String::from_utf8_lossy(&body))
        }

        fn respond(status: &str, body: &str) -> Vec<u8> {
            format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .into_bytes()
        }

        impl Fixture {
            fn serve(responses: Vec<Vec<u8>>) -> Self {
                let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
                let base = format!("http://{}", listener.local_addr().expect("addr"));
                let requests = std::sync::Arc::new(StdMutex::new(Vec::new()));
                let seen = std::sync::Arc::clone(&requests);
                std::thread::spawn(move || {
                    for response in responses {
                        let (mut stream, _) = listener.accept().expect("accept");
                        seen.lock()
                            .expect("lock")
                            .push(read_http_request_full(&mut stream));
                        let _ = stream.write_all(&response);
                    }
                });
                Self { base, requests }
            }

            fn mutations(&self) -> usize {
                self.requests
                    .lock()
                    .expect("lock")
                    .iter()
                    .filter(|raw| {
                        ["POST ", "PUT ", "PATCH ", "DELETE "]
                            .iter()
                            .any(|method| raw.starts_with(method))
                    })
                    .count()
            }
        }

        /// Chat gate answering `ask_once` from a script: deny, then
        /// allow the same mutation.
        struct FakeOnceGate {
            answers: StdMutex<VecDeque<bool>>,
            asked: StdMutex<Vec<String>>,
        }

        #[async_trait::async_trait]
        impl ChatGate for FakeOnceGate {
            async fn ask(&self, _call: &ToolCall, _reason: &str) -> bool {
                false
            }
            async fn ask_once(&self, call: &ToolCall, reason: &str) -> bool {
                self.asked
                    .lock()
                    .unwrap()
                    .push(format!("{}|{reason}", call.name));
                self.answers.lock().unwrap().pop_front().unwrap_or(false)
            }
        }

        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "discord:\n  server_actions:\n    - delete_message\n    - fetch_messages\n",
        )
        .expect("seed config");
        let secrets = ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([("DISCORD_BOT_TOKEN", "fake-token")]),
            home.path(),
            None,
        );
        // Channel metadata GET, then the single DELETE on approval.
        let fixture = Fixture::serve(vec![
            respond("200 OK", r#"{"id":"2","guild_id":"1"}"#),
            respond("204 No Content", ""),
        ]);
        let scope = hermes_tools::DiscordScope::admitted("1", "2");
        let tools = hermes_tools::DiscordTools::from_token_with_base(
            "fake-token".to_owned(),
            scope,
            &fixture.base,
        );
        let inner = std::sync::Arc::new(HermesToolRegistry::new());
        inner
            .register_discord(std::sync::Arc::new(tools), true)
            .expect("register discord tools");
        let gate: std::sync::Arc<dyn ChatGate> = std::sync::Arc::new(FakeOnceGate {
            answers: StdMutex::new(VecDeque::from([false, true])),
            asked: StdMutex::new(Vec::new()),
        });
        let gate_registry = DenyPromptRegistry::new_with_secrets(
            inner,
            home.path().to_path_buf(),
            home.path().to_path_buf(),
            &secrets,
        )
        .with_chat_gate(gate)
        .with_discord_context(discord_tools::DiscordGateContext {
            guild: "1".to_owned(),
            channel: "2".to_owned(),
        });
        let mutation = ToolCall {
            name: "discord_admin".to_owned(),
            arguments: serde_json::json!({
                "action": "delete_message",
                "channel_id": "2",
                "message_id": "5",
            }),
        };
        // Denial blocks before any REST: zero mutating requests.
        let denied = gate_registry
            .dispatch(mutation.clone())
            .await
            .expect("denial is a value");
        assert_eq!(denied["is_error"], true, "{denied}");
        assert_eq!(fixture.mutations(), 0, "denied mutation reached REST");
        // The same call after an explicit allow runs exactly one
        // mutating request (plus its scope metadata GET).
        let allowed = gate_registry
            .dispatch(mutation)
            .await
            .expect("allowance is a value");
        assert_eq!(allowed["is_error"], false, "{allowed}");
        assert_eq!(allowed["content"]["success"], true, "{allowed}");
        assert_eq!(fixture.mutations(), 1, "allowed mutation must run once");

        // Narrowing the operator allowlist after approval denies the
        // next identical dispatch without new REST traffic.
        std::fs::write(
            home.path().join("config.yaml"),
            "discord:\n  server_actions:\n    - fetch_messages\n",
        )
        .expect("narrow config");
        let narrowed = gate_registry
            .dispatch(ToolCall {
                name: "discord_admin".to_owned(),
                arguments: serde_json::json!({
                    "action": "delete_message",
                    "channel_id": "2",
                    "message_id": "5",
                }),
            })
            .await
            .expect("narrowed denial is a value");
        assert_eq!(narrowed["is_error"], true, "{narrowed}");
        assert_eq!(
            fixture.mutations(),
            1,
            "narrowed mutation must not reach REST"
        );

        // Unattended dispatch (no chat gate) denies both tool names
        // even though the inner registry exposes them.
        let bare = DenyPromptRegistry::new_with_secrets(
            {
                let scope = hermes_tools::DiscordScope::admitted("1", "2");
                let tools = hermes_tools::DiscordTools::from_token_with_base(
                    "fake-token".to_owned(),
                    scope,
                    &fixture.base,
                );
                let registry = std::sync::Arc::new(HermesToolRegistry::new());
                registry
                    .register_discord(std::sync::Arc::new(tools), true)
                    .expect("register discord tools");
                registry
            },
            home.path().to_path_buf(),
            home.path().to_path_buf(),
            &secrets,
        );
        let refused = bare
            .dispatch(ToolCall {
                name: "discord_admin".to_owned(),
                arguments: serde_json::json!({
                    "action": "delete_message",
                    "channel_id": "2",
                    "message_id": "5",
                }),
            })
            .await
            .expect("unattended denial is a value");
        assert_eq!(refused["is_error"], true, "{refused}");
        let refused_read = bare
            .dispatch(ToolCall {
                name: "discord".to_owned(),
                arguments: serde_json::json!({
                    "action": "fetch_messages",
                    "channel_id": "2",
                }),
            })
            .await
            .expect("unattended read denial is a value");
        assert_eq!(refused_read["is_error"], true, "{refused_read}");
        assert_eq!(
            fixture.mutations(),
            1,
            "unattended dispatch must not reach REST"
        );
    }

    fn write_oauth_auth(home: &Path, store: &serde_json::Value) {
        hermes_config::atomic_write_with_mode(
            &home.join("auth.json"),
            &serde_json::to_vec_pretty(store).expect("json"),
            0o600,
        )
        .expect("write auth");
    }

    fn oauth_missing_login(error: Result<Arc<dyn Transport>, String>) -> String {
        let Err(error) = error else {
            panic!("expected a missing-login refusal");
        };
        error
    }

    #[test]
    fn oauth_runtime_routes_by_slug() {
        // Explicit override beats a conflicting OAuth model prefix:
        // the legacy missing-key error proves OAuth did not capture.
        let dir = tempfile::tempdir().expect("tempdir");
        let error = oauth_missing_login(make_transport_with_provider(
            "nous/hermes-3",
            dir.path(),
            &ProfileSecrets::default(),
            Some("openai"),
        ));
        assert!(
            error.contains("no LLM API key configured"),
            "legacy path, got {error}"
        );

        // OAuth prefix beats YAML-configured provider.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n",
        )
        .expect("write config");
        let error = oauth_missing_login(make_transport_with_provider(
            "xai-oauth/grok-4",
            dir.path(),
            &ProfileSecrets::default(),
            None,
        ));
        assert_eq!(error, "xAI OAuth login is not connected");

        // YAML provider on a bare model routes to the login.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "model:\n  provider: nous\n")
            .expect("write config");
        write_oauth_auth(
            dir.path(),
            &serde_json::json!({
                "providers": {"nous": {
                    "access_token": "a",
                    "refresh_token": "g",
                }},
            }),
        );
        assert!(
            make_transport_with_provider("hermes-3", dir.path(), &ProfileSecrets::default(), None)
                .is_ok(),
            "yaml nous routes to its login"
        );

        // Usable configured fallback serves when the OAuth login
        // is missing.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: xai-oauth\nfallback_providers:\n  - provider: openai\n    model: gpt-fallback\n    api_key: test-key-1\n",
        )
        .expect("write config");
        assert!(
            make_transport_with_provider("grok-4", dir.path(), &ProfileSecrets::default(), None)
                .is_ok(),
            "fallback serves past a missing login"
        );
        // ... and the missing-login error propagates when no rung
        // can serve.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: xai-oauth\n",
        )
        .expect("write config");
        let error = oauth_missing_login(make_transport_with_provider(
            "grok-4",
            dir.path(),
            &ProfileSecrets::default(),
            None,
        ));
        assert_eq!(error, "xAI OAuth login is not connected");

        // Canonical digest from the canonical resolver, and no
        // OAuth capture on an unrelated provider.
        let dir = tempfile::tempdir().expect("tempdir");
        write_oauth_auth(
            dir.path(),
            &serde_json::json!({
                "providers": {"nous": {
                    "access_token": "a",
                    "refresh_token": "g",
                }},
            }),
        );
        let digest = effective_primary_endpoint_digest(
            "nous/hermes-3",
            dir.path(),
            &ProfileSecrets::default(),
            None,
        );
        assert_eq!(
            digest,
            Some(hermes_cron::delegate::sha256_hex(
                "https://inference-api.nousresearch.com/v1".as_bytes()
            ))
        );
        assert_eq!(
            effective_primary_endpoint_digest(
                "openai/gpt-4o",
                dir.path(),
                &ProfileSecrets::default(),
                None
            ),
            None
        );
        assert_eq!(
            resolved_route_provider_at(dir.path(), "openai/gpt-4o"),
            "openai"
        );

        // Route identity follows the same tiers: prefix beats
        // YAML, unknown heads and aliases abstain to YAML.
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "model:\n  provider: nous\n")
            .expect("write config");
        assert_eq!(resolved_route_provider_at(dir.path(), "hermes-3"), "nous");
        assert_eq!(
            resolved_route_provider_at(dir.path(), "xai-oauth/grok-4"),
            "xai-oauth"
        );
        assert_eq!(
            resolved_route_provider_at(dir.path(), "bogus/model"),
            "nous"
        );
        assert_eq!(resolved_route_provider_at(dir.path(), "xai/grok-4"), "nous");
        let bare = tempfile::tempdir().expect("tempdir");
        assert_eq!(resolved_route_provider_at(bare.path(), "xai/grok-4"), "xai");
    }

    #[test]
    fn oauth_runtime_refuses_missing_or_foreign_base() {
        // Prefix-selected Qwen with no legacy file refuses.
        let dir = tempfile::tempdir().expect("tempdir");
        let error = oauth_missing_login(make_transport_with_provider(
            "qwen-oauth/qwen3",
            dir.path(),
            &ProfileSecrets::default(),
            None,
        ));
        assert_eq!(error, "Qwen OAuth login is not connected");

        // A pinned foreign base refuses before the vendor token
        // is borrowed; a canonical pin is tolerated.
        let dir = tempfile::tempdir().expect("tempdir");
        write_oauth_auth(
            dir.path(),
            &serde_json::json!({
                "providers": {"nous": {
                    "access_token": "a",
                    "refresh_token": "g",
                }},
            }),
        );
        let secrets =
            ProfileSecrets::default().with_base_url_pin(Some("https://relay.example.com/v1"));
        let error = oauth_missing_login(make_transport_with_provider(
            "nous/hermes-3",
            dir.path(),
            &secrets,
            None,
        ));
        assert!(
            error.contains("unpin the base URL override"),
            "pin refusal, got {error}"
        );
        let secrets = ProfileSecrets::default()
            .with_base_url_pin(Some("https://inference-api.nousresearch.com/v1/"));
        assert!(
            make_transport_with_provider("nous/hermes-3", dir.path(), &secrets, None).is_ok(),
            "canonical pin tolerated"
        );
    }
}
