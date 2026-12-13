//! Model ids at the request boundary, following upstream
//! `hermes_cli/model_normalize.py` for the inference routes this port speaks.

use std::borrow::Cow;

const OPENAI_API_HOST: &str = "api.openai.com";

pub(crate) fn hostname_of(base_url: &str) -> String {
    reqwest::Url::parse(base_url.trim())
        .ok()
        .and_then(|url| {
            url.host_str()
                .map(|host| host.trim_end_matches('.').to_ascii_lowercase())
        })
        .unwrap_or_default()
}

pub(crate) fn host_matches(host: &str, domain: &str) -> bool {
    host == domain
        || host
            .strip_suffix(domain)
            .is_some_and(|label| label.ends_with('.'))
}

pub(crate) fn is_openai_api_host(host: &str) -> bool {
    host_matches(host, OPENAI_API_HOST)
}

/// Whether an endpoint uses the native model namespace for the selected wire.
pub fn is_native_model_endpoint(base_url: &str, provider: &str) -> bool {
    match provider {
        "openai" => is_openai_api_host(&hostname_of(base_url)),
        "anthropic" => hostname_of(base_url) == "api.anthropic.com",
        "openai-codex" => crate::codex::is_official_codex_base_url(base_url),
        _ => false,
    }
}

pub(crate) fn chat_provider_for_host(host: &str) -> &'static str {
    match host {
        "openrouter.ai" => "openrouter",
        "inference-api.nousresearch.com" => "nous",
        "ai-gateway.vercel.sh" => "ai-gateway",
        "api.kilo.ai" => "kilocode",
        _ if is_openai_api_host(host) => "openai",
        _ => "custom",
    }
}

/// Canonical identity of the native providers supported by the turn factory.
pub fn native_provider_slug(provider: &str) -> Option<&'static str> {
    match provider.trim().to_ascii_lowercase().as_str() {
        "openai" | "openai-api" => Some("openai"),
        "anthropic" | "claude" | "claude-code" | "claude-oauth" => Some("anthropic"),
        "openai-codex" | "openai_codex" | "codex" => Some("openai-codex"),
        _ => None,
    }
}

/// Split a possible provider selector at its first separator. A colon can
/// also be part of a native id (e.g. an Ollama tag or OpenAI fine-tune).
pub fn split_model_prefix(model: &str) -> Option<(&str, &str)> {
    let (prefix, name) = model.trim().split_once(['/', ':'])?;
    let (prefix, name) = (prefix.trim(), name.trim());
    (!prefix.is_empty() && !name.is_empty()).then_some((prefix, name))
}

/// Normalize a user-facing model ID for the resolved provider's namespace.
pub fn normalize_model_for_provider<'a>(model: &'a str, provider: &str) -> Cow<'a, str> {
    let model = model.trim();
    let canonical: Option<&str> = native_provider_slug(provider);
    let provider = canonical.unwrap_or(provider);
    if matches!(provider, "openrouter" | "nous" | "ai-gateway" | "kilocode") {
        return match (!model.contains('/'))
            .then(|| detect_vendor(model))
            .flatten()
        {
            Some(vendor) => Cow::Owned(format!("{vendor}/{model}")),
            None => Cow::Borrowed(model),
        };
    }
    let name = match split_model_prefix(model) {
        Some((prefix, name))
            if match provider {
                "custom" => prefix.eq_ignore_ascii_case("custom"),
                "openai-codex" => matches!(
                    native_provider_slug(prefix),
                    Some("openai-codex" | "openai")
                ),
                "openai" | "anthropic" => native_provider_slug(prefix) == Some(provider),
                _ => false,
            } =>
        {
            name
        }
        _ => model,
    };
    if matches!(provider, "openai" | "openai-codex") {
        return strip_context_variant(name).into();
    }
    if provider == "anthropic"
        && !name.contains('/')
        && name.to_ascii_lowercase().starts_with("claude-")
    {
        return Cow::Owned(name.replace('.', "-"));
    }
    name.into()
}

/// Remove Hermes' Codex context-window alias from the native request ID.
pub fn strip_context_variant(model: &str) -> &str {
    const SUFFIX: &str = "-900k";
    let cut = model.len().saturating_sub(SUFFIX.len());
    match model.get(cut..) {
        Some(suffix) if suffix.eq_ignore_ascii_case(SUFFIX) => &model[..cut],
        _ => model,
    }
}

fn detect_vendor(model: &str) -> Option<&'static str> {
    let model = model.to_ascii_lowercase();
    [
        ("claude", "anthropic"),
        ("gpt", "openai"),
        ("o1", "openai"),
        ("o3", "openai"),
        ("o4", "openai"),
        ("gemini", "google"),
        ("gemma", "google"),
        ("deepseek", "deepseek"),
        ("glm", "z-ai"),
        ("kimi", "moonshotai"),
        ("minimax", "minimax"),
        ("grok", "x-ai"),
        ("qwen", "qwen"),
        ("mimo", "xiaomi"),
        ("trinity", "arcee-ai"),
        ("nemotron", "nvidia"),
        ("llama", "meta-llama"),
        ("step", "stepfun"),
    ]
    .into_iter()
    .find_map(|(prefix, vendor)| model.starts_with(prefix).then_some(vendor))
}
