//! Declarative provider profiles and the provider registry.
//!
//! Mirrors Python `providers/base.py` (`ProviderProfile`) and
//! `providers/__init__.py` (registry) semantics in the subset this
//! crate owns:
//!
//! - Registration is by canonical name plus aliases; a later
//!   registration wins over an earlier one (name or alias collision),
//!   and a generation counter increments per registration.
//! - Lookup is case-insensitive, alias -> canonical -> registry.
//! - `hidden` profiles are excluded from [`ProviderRegistry::listed`]
//!   pickers only, never from resolution.
//! - A `custom:` selector (or bare `custom`) falls back to the
//!   registered `custom` profile, else a synthesized generic custom
//!   profile (Python's generic legacy path).
//!
//! Out of scope here (Python plugin hooks with no Rust analogue yet):
//! callable profile hooks (`create_client`, `fetch_models`,
//! `refresh_runtime_credentials`, PKCE/device login hooks), lazy
//! per-home plugin discovery, and `LazyHeaders` callable header
//! values. [`ProviderRegistry::new`] preloads the bundled upstream
//! rows ([`crate::bundled_profiles`]); per-home/plugin profiles are
//! registered explicitly on top, and transports are supplied per
//! pool rung.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::prompt_cache::PromptCacheTtl;

/// Wire family a provider speaks (Python `api_mode` strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ApiMode {
    /// OpenAI Chat Completions (`chat_completions`, the default).
    #[serde(rename = "chat_completions")]
    #[default]
    ChatCompletions,
    /// Anthropic Messages (`anthropic_messages`).
    #[serde(rename = "anthropic_messages")]
    AnthropicMessages,
    /// OpenAI Codex Responses (`codex_responses`).
    #[serde(rename = "codex_responses")]
    CodexResponses,
    /// AWS Bedrock Converse (`bedrock_converse`).
    #[serde(rename = "bedrock_converse")]
    BedrockConverse,
}

impl ApiMode {
    /// Python `api_mode` string.
    pub fn as_str(&self) -> &'static str {
        match self {
            ApiMode::ChatCompletions => "chat_completions",
            ApiMode::AnthropicMessages => "anthropic_messages",
            ApiMode::CodexResponses => "codex_responses",
            ApiMode::BedrockConverse => "bedrock_converse",
        }
    }

    /// Parse a Python `api_mode` string; unknown values map to
    /// [`ApiMode::ChatCompletions`] (the Python default).
    pub fn from_python(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "anthropic_messages" => ApiMode::AnthropicMessages,
            "codex_responses" => ApiMode::CodexResponses,
            "bedrock_converse" => ApiMode::BedrockConverse,
            _ => ApiMode::ChatCompletions,
        }
    }
}

/// How a provider authenticates (Python `auth_type` strings).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AuthType {
    /// Static API key (`api_key`, the default).
    #[serde(rename = "api_key")]
    #[default]
    ApiKey,
    /// OAuth device-code flow (`oauth_device_code`).
    #[serde(rename = "oauth_device_code")]
    OauthDeviceCode,
    /// Provider-owned external OAuth (`oauth_external`).
    #[serde(rename = "oauth_external")]
    OauthExternal,
    /// External process CLI (`external_process`).
    #[serde(rename = "external_process")]
    ExternalProcess,
    /// AWS SDK credential chain (`aws_sdk`).
    #[serde(rename = "aws_sdk")]
    AwsSdk,
    /// Plugin-defined auth type, kept verbatim.
    #[serde(untagged)]
    Other(String),
}

impl AuthType {
    /// Parse a Python `auth_type` string.
    pub fn from_python(value: &str) -> Self {
        match value.trim() {
            "api_key" => AuthType::ApiKey,
            "oauth_device_code" => AuthType::OauthDeviceCode,
            "oauth_external" => AuthType::OauthExternal,
            "external_process" => AuthType::ExternalProcess,
            "aws_sdk" => AuthType::AwsSdk,
            other => AuthType::Other(other.to_owned()),
        }
    }

    /// Python `auth_type` string.
    pub fn as_str(&self) -> &str {
        match self {
            AuthType::ApiKey => "api_key",
            AuthType::OauthDeviceCode => "oauth_device_code",
            AuthType::OauthExternal => "oauth_external",
            AuthType::ExternalProcess => "external_process",
            AuthType::AwsSdk => "aws_sdk",
            AuthType::Other(value) => value,
        }
    }
}

/// Fixed temperature policy (Python `fixed_temperature`, where the
/// `OMIT_TEMPERATURE` sentinel means "do not send temperature").
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum FixedTemperature {
    /// Use the caller's default (Python `fixed_temperature=None`).
    #[default]
    CallerDefault,
    /// Omit temperature entirely (Python `OMIT_TEMPERATURE`).
    Omit,
    /// Always this value.
    Value(f32),
}

/// Declarative provider profile (Python `providers/base.py`
/// `ProviderProfile`, data fields only; callable hooks stay with the
/// integrator's transport/client construction).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderProfile {
    /// Canonical provider name (`openai`, `anthropic`, ...).
    pub name: String,
    /// Wire family.
    #[serde(default)]
    pub api_mode: ApiMode,
    /// Alternate lookup names; later registration wins on collision.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Human-readable picker name.
    #[serde(default)]
    pub display_name: String,
    /// Picker subtitle.
    #[serde(default)]
    pub description: String,
    /// Signup URL shown during setup.
    #[serde(default)]
    pub signup_url: String,
    /// Pre-release: excluded from `listed()` pickers, never from
    /// resolution.
    #[serde(default)]
    pub hidden: bool,
    /// Env vars holding this provider's API key material.
    #[serde(default)]
    pub env_vars: Vec<String>,
    /// Default API base URL.
    #[serde(default)]
    pub base_url: String,
    /// Explicit models endpoint; empty falls back to `{base_url}/models`.
    #[serde(default)]
    pub models_url: String,
    /// Authentication kind.
    #[serde(default)]
    pub auth_type: AuthType,
    /// `None` preserves transport defaults; `Some(true)` opts a
    /// streaming-capable process client in; `Some(false)` disables
    /// streaming for this provider.
    #[serde(default)]
    pub supports_streaming: Option<bool>,
    /// Whether the provider accepts image content natively.
    #[serde(default)]
    pub supports_vision: bool,
    /// Whether list-type tool-message content is accepted.
    #[serde(default)]
    pub supports_vision_tool_messages: bool,
    /// Whether the endpoint documents `prompt_cache_key`.
    #[serde(default)]
    pub supports_prompt_cache_key: bool,
    /// Longest prompt-cache tier this route keeps (`5m` / `1h`).
    #[serde(default)]
    pub prompt_cache_max_ttl: Option<PromptCacheTtl>,
    /// Base hostname for URL -> provider reverse mapping; derived
    /// from `base_url` when empty.
    #[serde(default)]
    pub hostname: String,
    /// Static default headers (Python `LazyHeaders` callable values
    /// are resolved by the integrator before registration).
    #[serde(default)]
    pub default_headers: BTreeMap<String, String>,
    /// Fixed temperature policy.
    #[serde(default)]
    pub fixed_temperature: FixedTemperature,
    /// Profile-level max tokens when set.
    #[serde(default)]
    pub default_max_tokens: Option<u64>,
    /// Cheap model for auxiliary tasks; empty means "use main model".
    #[serde(default)]
    pub default_aux_model: String,
    /// Curated picker models shown when live fetch fails.
    #[serde(default)]
    pub fallback_models: Vec<String>,
    /// Short alias -> model id (exact ids).
    #[serde(default)]
    pub model_aliases: BTreeMap<String, String>,
    /// External-process providers: default binary.
    #[serde(default)]
    pub process_command: String,
    /// External-process default argv tail.
    #[serde(default)]
    pub process_args: Vec<String>,
    /// Env overrides for the process binary, in priority order.
    #[serde(default)]
    pub process_command_env_vars: Vec<String>,
    /// Env override for process argv.
    #[serde(default)]
    pub process_args_env_var: String,
    /// Env names holding this provider's own secrets; stripped from
    /// spawned subprocesses while registered.
    #[serde(default)]
    pub secret_env_vars: Vec<String>,
    /// Proactive OAuth refresh skew in seconds; `None` = pool default.
    #[serde(default)]
    pub proactive_refresh_margin_seconds: Option<i64>,
}

impl ProviderProfile {
    /// Minimal profile for `name` with Python defaults elsewhere.
    pub fn new(name: impl Into<String>) -> Self {
        ProviderProfile {
            name: name.into(),
            api_mode: ApiMode::default(),
            aliases: Vec::new(),
            display_name: String::new(),
            description: String::new(),
            signup_url: String::new(),
            hidden: false,
            env_vars: Vec::new(),
            base_url: String::new(),
            models_url: String::new(),
            auth_type: AuthType::default(),
            supports_streaming: None,
            supports_vision: false,
            supports_vision_tool_messages: true,
            supports_prompt_cache_key: false,
            prompt_cache_max_ttl: None,
            hostname: String::new(),
            default_headers: BTreeMap::new(),
            fixed_temperature: FixedTemperature::default(),
            default_max_tokens: None,
            default_aux_model: String::new(),
            fallback_models: Vec::new(),
            model_aliases: BTreeMap::new(),
            process_command: String::new(),
            process_args: Vec::new(),
            process_command_env_vars: Vec::new(),
            process_args_env_var: String::new(),
            secret_env_vars: Vec::new(),
            proactive_refresh_margin_seconds: None,
        }
    }

    /// Synthesized generic custom profile (Python's generic legacy
    /// path for `custom:` / named-custom selectors with no registered
    /// profile).
    pub fn generic_custom() -> Self {
        let mut profile = ProviderProfile::new("custom");
        profile.display_name = "Custom".to_owned();
        profile
    }

    /// Hostname for reverse mapping: explicit `hostname`, else the
    /// host of `base_url`, else empty.
    pub fn effective_hostname(&self) -> String {
        if !self.hostname.trim().is_empty() {
            return self.hostname.trim().to_ascii_lowercase();
        }
        let url = self.base_url.trim();
        let after_scheme = url.split("://").nth(1).unwrap_or(url);
        let host = after_scheme.split('/').next().unwrap_or("");
        let host = host.rsplit('@').next().unwrap_or(host);
        let host = host.split(':').next().unwrap_or(host);
        host.trim().to_ascii_lowercase()
    }

    /// Models endpoint: explicit `models_url`, else `{base_url}/models`.
    pub fn effective_models_url(&self) -> String {
        if !self.models_url.trim().is_empty() {
            return self.models_url.trim().to_owned();
        }
        let base = self.base_url.trim().trim_end_matches('/');
        if base.is_empty() {
            String::new()
        } else {
            format!("{base}/models")
        }
    }

    /// Resolve a model id through this profile's `model_aliases`.
    pub fn resolve_model(&self, model: &str) -> String {
        match self.model_aliases.get(model) {
            Some(resolved) => resolved.clone(),
            None => model.to_owned(),
        }
    }
}

/// One normalized fallback-chain entry (Python
/// `agent_init_fallback._fallback_entries`: a dict carrying both
/// `provider` and `model`, optionally `base_url` / `api_key` /
/// `key_env`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackEntry {
    /// Provider name or alias.
    pub provider: String,
    /// Model id on that provider.
    pub model: String,
    /// Optional endpoint override.
    #[serde(default)]
    pub base_url: String,
    /// Optional inline key env-var name (`key_env`).
    #[serde(default)]
    pub key_env: String,
}

impl FallbackEntry {
    /// Parse one JSON entry; `None` when `provider` or `model` is
    /// missing or empty (the Python filter).
    pub fn from_json(value: &serde_json::Value) -> Option<Self> {
        let obj = value.as_object()?;
        let text = |key: &str| -> String {
            obj.get(key)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned()
        };
        let provider = text("provider");
        let model = text("model");
        if provider.trim().is_empty() || model.trim().is_empty() {
            return None;
        }
        Some(FallbackEntry {
            provider,
            model,
            base_url: text("base_url"),
            key_env: text("key_env"),
        })
    }
}

/// Normalize a fallback config value (single dict or list of dicts)
/// into entries, dropping malformed items. Mirrors Python
/// `_fallback_entries`.
pub fn normalize_fallback_entries(value: &serde_json::Value) -> Vec<FallbackEntry> {
    match value {
        serde_json::Value::Array(items) => {
            items.iter().filter_map(FallbackEntry::from_json).collect()
        }
        other => FallbackEntry::from_json(other).into_iter().collect(),
    }
}

/// Result of resolving a model/provider selector.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRoute {
    /// Matched profile, when the selector named a known provider (or
    /// fell back to the generic custom profile). `None` for a bare
    /// model selector with no provider part.
    pub profile: Option<ProviderProfile>,
    /// Model id from the selector (`provider/model` keeps `model`;
    /// bare provider keeps the empty string), resolved through the
    /// profile's `model_aliases` when a profile matched.
    pub model: String,
}

/// Provider registry: canonical profiles plus an alias index.
///
/// [`ProviderRegistry::new`] preloads the bundled upstream rows
/// ([`crate::bundled_profiles`]); there is no plugin discovery in
/// this crate, so per-home/plugin profiles are still registered
/// explicitly on top. Later registration wins on name or alias
/// collision, and [`ProviderRegistry::generation`] increments per
/// registration. [`ProviderRegistry::empty`] starts from nothing.
#[derive(Debug, Default)]
pub struct ProviderRegistry {
    profiles: HashMap<String, ProviderProfile>,
    aliases: HashMap<String, String>,
    generation: u64,
}

fn normalize_key(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

impl ProviderRegistry {
    /// Registry preloaded with the bundled provider rows
    /// ([`crate::bundled_profiles`]). Unknown providers stay
    /// unknown: resolution never synthesizes a profile for a name
    /// outside the bundled rows (except the `custom:` fallback).
    pub fn new() -> Self {
        let mut registry = ProviderRegistry::default();
        for profile in crate::bundled_profiles() {
            registry.register(profile);
        }
        registry
    }

    /// Empty registry (no bundled rows); registration is explicit.
    pub fn empty() -> Self {
        ProviderRegistry::default()
    }

    /// Registration counter (increments on every `register`).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Register (or replace) a profile under its canonical name and
    /// aliases. Later wins. Returns the new generation.
    pub fn register(&mut self, profile: ProviderProfile) -> u64 {
        let canonical = normalize_key(&profile.name);
        for alias in &profile.aliases {
            self.aliases.insert(normalize_key(alias), canonical.clone());
        }
        self.aliases.insert(canonical.clone(), canonical.clone());
        self.profiles.insert(canonical, profile);
        self.generation += 1;
        self.generation
    }

    /// Resolve a provider selector (name or alias, case-insensitive)
    /// to its profile. `custom:`-prefixed and bare `custom` selectors
    /// fall back to the registered `custom` profile, else a
    /// synthesized generic custom profile. Unknown names return `None`.
    pub fn resolve_provider(&self, selector: &str) -> Option<ProviderProfile> {
        let raw = selector.trim();
        if raw.is_empty() {
            return None;
        }
        let stripped = raw
            .strip_prefix("custom:")
            .or_else(|| raw.strip_prefix("custom/"))
            .unwrap_or(raw);
        let key = normalize_key(stripped);
        if let Some(canonical) = self.aliases.get(&key)
            && let Some(profile) = self.profiles.get(canonical)
        {
            return Some(profile.clone());
        }
        if key == "custom" || normalize_key(raw).starts_with("custom:") {
            return Some(ProviderProfile::generic_custom());
        }
        None
    }

    /// Resolve a combined selector:
    ///
    /// - `provider` -> that profile, empty model;
    /// - `provider/model` -> that profile (when the head resolves)
    ///   with `model` resolved through the profile's aliases;
    /// - bare `model` (head does not resolve as a provider) -> no
    ///   profile, the whole selector as the model.
    pub fn resolve(&self, selector: &str) -> ResolvedRoute {
        let raw = selector.trim();
        if let Some((head, tail)) = raw.split_once('/') {
            if tail.contains('/') && normalize_key(head) == "accounts" {
                // `accounts/fireworks/models/<name>` ids are model ids,
                // not provider/model selectors.
                return ResolvedRoute {
                    profile: None,
                    model: raw.to_owned(),
                };
            }
            if let Some(profile) = self.resolve_provider(head) {
                let model = profile.resolve_model(tail.trim());
                return ResolvedRoute {
                    profile: Some(profile),
                    model,
                };
            }
            return ResolvedRoute {
                profile: None,
                model: raw.to_owned(),
            };
        }
        match self.resolve_provider(raw) {
            Some(profile) => ResolvedRoute {
                profile: Some(profile),
                model: String::new(),
            },
            None => ResolvedRoute {
                profile: None,
                model: raw.to_owned(),
            },
        }
    }

    /// Profiles visible in pickers (`hidden` excluded), sorted by
    /// canonical name. Resolution is unaffected by `hidden`.
    pub fn listed(&self) -> Vec<ProviderProfile> {
        let mut names: Vec<&String> = self.profiles.keys().collect();
        names.sort();
        names
            .into_iter()
            .filter_map(|name| self.profiles.get(name))
            .filter(|profile| !profile.hidden)
            .cloned()
            .collect()
    }

    /// Number of registered canonical profiles.
    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(name: &str, aliases: &[&str]) -> ProviderProfile {
        let mut p = ProviderProfile::new(name);
        p.aliases = aliases.iter().map(|a| a.to_string()).collect();
        p
    }

    #[test]
    fn register_resolve_alias_case_insensitive() {
        let mut reg = ProviderRegistry::empty();
        reg.register(profile("openai", &["openai-api"]));
        assert_eq!(reg.resolve_provider("OPENAI").unwrap().name, "openai");
        assert_eq!(reg.resolve_provider(" openai-api ").unwrap().name, "openai");
        assert!(reg.resolve_provider("nope").is_none());
        assert_eq!(reg.generation(), 1);
    }

    #[test]
    fn later_registration_wins_and_bumps_generation() {
        let mut reg = ProviderRegistry::empty();
        reg.register(profile("acme", &["ac"]));
        let mut replacement = profile("acme", &["ac"]);
        replacement.display_name = "Acme Two".to_owned();
        reg.register(replacement);
        assert_eq!(reg.resolve_provider("ac").unwrap().display_name, "Acme Two");
        assert_eq!(reg.generation(), 2);
        // Alias stolen by a later profile resolves to the later one.
        reg.register(profile("other", &["ac"]));
        assert_eq!(reg.resolve_provider("ac").unwrap().name, "other");
    }

    #[test]
    fn hidden_listed_out_but_still_resolves() {
        let mut reg = ProviderRegistry::empty();
        reg.register(profile("visible", &[]));
        let mut secret = profile("secret", &[]);
        secret.hidden = true;
        reg.register(secret);
        let listed: Vec<String> = reg.listed().iter().map(|p| p.name.clone()).collect();
        assert_eq!(listed, vec!["visible".to_string()]);
        assert!(reg.resolve_provider("secret").is_some());
    }

    #[test]
    fn custom_selector_falls_back_to_generic() {
        let reg = ProviderRegistry::empty();
        let generic = reg.resolve_provider("custom:my-endpoint").unwrap();
        assert_eq!(generic.name, "custom");
        assert_eq!(reg.resolve_provider("custom").unwrap().name, "custom");
    }

    #[test]
    fn resolve_splits_provider_and_model() {
        let mut reg = ProviderRegistry::empty();
        let mut anthropic = profile("anthropic", &[]);
        anthropic
            .model_aliases
            .insert("opus".to_owned(), "claude-opus-4-8".to_owned());
        reg.register(anthropic);
        let route = reg.resolve("anthropic/opus");
        assert_eq!(route.profile.as_ref().unwrap().name, "anthropic");
        assert_eq!(route.model, "claude-opus-4-8");
        let bare = reg.resolve("some-bare-model");
        assert!(bare.profile.is_none());
        assert_eq!(bare.model, "some-bare-model");
        let provider_only = reg.resolve("anthropic");
        assert_eq!(provider_only.model, "");
    }

    #[test]
    fn fallback_entries_filter_malformed() {
        let value = serde_json::json!([
            {"provider": "openai", "model": "gpt-x"},
            {"provider": "anthropic"},
            {"model": "claude-y"},
            "not-an-object",
            {"provider": "google", "model": "gemini-z", "key_env": "GEMINI_KEY"}
        ]);
        let entries = normalize_fallback_entries(&value);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].key_env, "GEMINI_KEY");
        let single =
            normalize_fallback_entries(&serde_json::json!({"provider": "openai", "model": "m"}));
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn hostname_and_models_url_derivation() {
        let mut p = ProviderProfile::new("x");
        p.base_url = "https://api.example.com:8443/v1/".to_owned();
        assert_eq!(p.effective_hostname(), "api.example.com");
        assert_eq!(
            p.effective_models_url(),
            "https://api.example.com:8443/v1/models"
        );
        p.models_url = "https://elsewhere.example/models".to_owned();
        assert_eq!(p.effective_models_url(), "https://elsewhere.example/models");
    }

    #[test]
    fn new_preloads_bundled_upstream_rows() {
        let reg = ProviderRegistry::new();
        assert_eq!(reg.len(), 46);
        assert_eq!(reg.generation(), 46);
        assert_eq!(reg.listed().len(), 46);
        let anthropic = reg.resolve_provider("claude").unwrap();
        assert_eq!(anthropic.name, "anthropic");
        assert_eq!(anthropic.api_mode, ApiMode::AnthropicMessages);
        assert_eq!(anthropic.base_url, "https://api.anthropic.com");
        assert_eq!(anthropic.env_vars[0], "ANTHROPIC_API_KEY");
        let codex = reg.resolve_provider("openai-codex").unwrap();
        assert_eq!(codex.api_mode, ApiMode::CodexResponses);
        assert_eq!(codex.auth_type, AuthType::OauthExternal);
        assert_eq!(
            reg.resolve_provider("nous").unwrap().auth_type,
            AuthType::OauthDeviceCode
        );
        let minimax = reg.resolve_provider("minimax-oauth").unwrap();
        assert_eq!(minimax.auth_type, AuthType::OauthExternal);
        assert_eq!(minimax.base_url, "https://api.minimax.io/anthropic");
        assert_eq!(
            reg.resolve_provider("kimi-coding")
                .unwrap()
                .fixed_temperature,
            FixedTemperature::Omit
        );
        // Unknown providers stay unknown (no synthesized rows).
        assert!(reg.resolve_provider("definitely-not-a-provider").is_none());
        assert!(reg.resolve_provider("acme-llama").is_none());
    }

    #[test]
    fn empty_registry_starts_blank() {
        let reg = ProviderRegistry::empty();
        assert!(reg.is_empty());
        assert_eq!(reg.generation(), 0);
        assert!(reg.resolve_provider("anthropic").is_none());
    }
}
