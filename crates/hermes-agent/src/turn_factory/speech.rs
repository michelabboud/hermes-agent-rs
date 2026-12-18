//! Scoped speech credential and endpoint resolution (plan 07 S09).
//!
//! [`resolve_speech_route`] turns one TTS or STT provider selection into
//! the endpoint and credential its HTTP client will use. Every secret
//! comes from the caller's [`ProfileSecrets`] snapshot — the active
//! profile's `.env` over the captured process env — and never from the
//! live process environment, so one daemon serving several profiles
//! cannot send one profile's key on another's turn. Config strings are
//! expanded through that same snapshot (`${VAR}` / `${env:VAR}`); an
//! unresolved reference fails closed naming the setting.
//!
//! Endpoint rules:
//! - An explicit `<surface>.<provider>.base_url` beats the provider's
//!   speech environment variable, which beats the built-in default.
//! - A chat endpoint (`model.base_url`, `OPENAI_BASE_URL`) and the shared
//!   raw `XAI_BASE_URL` are never speech endpoints.
//! - Every endpoint passes [`validated_speech_host`]: https, or http on
//!   loopback only; no userinfo or fragment; a query only on MiniMax's
//!   complete endpoint.
//!
//! Errors name the missing key or the offending setting and never carry
//! a key or URL value. [`SpeechRoute`] deliberately derives neither
//! `Debug` nor `Serialize`, so a key cannot reach a log by formatting.

use hermes_media::speech_config::{SpeechConfig, validated_speech_host};
use serde_json::Value;

use super::{ProfileSecrets, secret_nonempty};

/// Refusal for the managed `nous` speech alias until the shared Nous
/// Tool Gateway resolves an entitled `openai-audio` route.
pub const NOUS_GATEWAY_UNAVAILABLE: &str =
    "the Nous Tool Gateway is not available (not entitled or unreachable)";

/// OpenAI speech default (plan 07 S02: the resolver supplies it).
pub const OPENAI_SPEECH_BASE_URL: &str = "https://api.openai.com/v1";

/// Groq transcription default (plan 07 S07).
pub const GROQ_SPEECH_BASE_URL: &str = "https://api.groq.com/openai/v1";

/// DeepInfra OpenAI-compatible speech default (plan 07 S07/S09).
pub const DEEPINFRA_SPEECH_BASE_URL: &str = "https://api.deepinfra.com/v1/openai";

/// ElevenLabs transcription default (plan 07 S08). Synthesis uses
/// [`hermes_media::tts_elevenlabs::DEFAULT_BASE_URL`], which the
/// synthesis client extends with `/v1` itself.
pub const ELEVENLABS_STT_BASE_URL: &str = "https://api.elevenlabs.io/v1";

/// Registrable domain of the official global MiniMax endpoint
/// ([`hermes_media::tts_minimax::DEFAULT_ENDPOINT`]).
const MINIMAX_GLOBAL_DOMAIN: &str = "minimax.io";

/// Registrable domain of the official China MiniMax endpoint
/// ([`hermes_media::tts_minimax::DEFAULT_CN_ENDPOINT`]).
const MINIMAX_CN_DOMAIN: &str = "minimaxi.com";

/// OpenAI key chain after an explicit `<surface>.openai.api_key`.
const OPENAI_KEY_ENVS: [&str; 2] = ["VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"];

/// Which speech surface a route serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeechKind {
    Tts,
    Stt,
}

impl SpeechKind {
    /// Config section name (`tts` / `stt`).
    pub fn surface(self) -> &'static str {
        match self {
            Self::Tts => "tts",
            Self::Stt => "stt",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Tts => "TTS",
            Self::Stt => "STT",
        }
    }
}

/// One resolved speech endpoint and credential.
///
/// No `Debug`/`Serialize` on purpose: `key` is a live secret.
pub struct SpeechRoute {
    /// Canonical lowercase provider name.
    pub provider: String,
    /// Validated base URL (MiniMax: the complete endpoint), trailing
    /// slashes removed.
    pub base_url: String,
    /// Credential to send; `None` means send no auth header at all.
    pub key: Option<String>,
    /// Whether the route goes through the managed Nous gateway. Always
    /// `false` today: the managed route refuses until it exists.
    pub managed: bool,
}

/// Static description of a directly keyed provider.
struct DirectProvider {
    name: &'static str,
    /// Human-readable vendor name for errors.
    label: &'static str,
    /// Profile secrets tried in order.
    key_envs: &'static [&'static str],
    /// Speech-specific base URL variable, if the provider has one.
    base_env: Option<&'static str>,
    default_base: &'static str,
    /// Auth modes upstream supports that this build cannot use yet,
    /// named in the missing-key error.
    unavailable_auth: Option<&'static str>,
}

/// Resolve the endpoint and credential for `provider` on `kind`.
///
/// `config` is the profile's merged config; `secrets` is the active
/// profile's snapshot (`None` means no secrets at all). Reads no files,
/// no process environment, and makes no network call.
pub fn resolve_speech_route(
    kind: SpeechKind,
    provider: &str,
    config: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    let name = provider.trim().to_ascii_lowercase();
    let section = SpeechConfig::new(config).section(kind.surface(), &name);
    let direct = |spec: DirectProvider| resolve_direct(kind, &spec, section, secrets);
    match (kind, name.as_str()) {
        (_, "nous") => Err(NOUS_GATEWAY_UNAVAILABLE.to_owned()),
        (_, "openai") => resolve_openai(kind, section, secrets),
        (SpeechKind::Stt, "groq") => direct(DirectProvider {
            name: "groq",
            label: "Groq",
            key_envs: &["GROQ_API_KEY"],
            base_env: Some("GROQ_BASE_URL"),
            default_base: GROQ_SPEECH_BASE_URL,
            unavailable_auth: None,
        }),
        (_, "deepinfra") => direct(DirectProvider {
            name: "deepinfra",
            label: "DeepInfra",
            key_envs: &["DEEPINFRA_API_KEY"],
            base_env: Some("DEEPINFRA_BASE_URL"),
            default_base: DEEPINFRA_SPEECH_BASE_URL,
            unavailable_auth: None,
        }),
        (_, "mistral") => direct(DirectProvider {
            name: "mistral",
            label: "Mistral",
            key_envs: &["MISTRAL_API_KEY"],
            base_env: None,
            default_base: hermes_media::tts_cloud::DEFAULT_MISTRAL_BASE_URL,
            unavailable_auth: None,
        }),
        (_, "xai") => direct(DirectProvider {
            name: "xai",
            label: "xAI",
            key_envs: &["XAI_API_KEY"],
            base_env: match kind {
                SpeechKind::Stt => Some("XAI_STT_BASE_URL"),
                SpeechKind::Tts => None,
            },
            default_base: hermes_media::tts_cloud::DEFAULT_XAI_BASE_URL,
            unavailable_auth: Some(
                "xAI OAuth credentials are not supported for speech yet; set XAI_API_KEY",
            ),
        }),
        (_, "elevenlabs") => direct(DirectProvider {
            name: "elevenlabs",
            label: "ElevenLabs",
            key_envs: &["ELEVENLABS_API_KEY"],
            base_env: match kind {
                SpeechKind::Stt => Some("ELEVENLABS_STT_BASE_URL"),
                SpeechKind::Tts => None,
            },
            default_base: match kind {
                SpeechKind::Stt => ELEVENLABS_STT_BASE_URL,
                SpeechKind::Tts => hermes_media::tts_elevenlabs::DEFAULT_BASE_URL,
            },
            unavailable_auth: None,
        }),
        (SpeechKind::Tts, "gemini") => direct(DirectProvider {
            name: "gemini",
            label: "Gemini",
            key_envs: &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            base_env: Some("GEMINI_BASE_URL"),
            default_base: hermes_media::tts_gemini::DEFAULT_BASE_URL,
            unavailable_auth: None,
        }),
        (SpeechKind::Tts, "minimax") => resolve_minimax(section, secrets),
        _ => Err(format!(
            "{} provider '{name}' is not available",
            kind.label()
        )),
    }
}

/// OpenAI: explicit `<surface>.openai.api_key`, then (STT only) a
/// keyless operator-configured local/LAN server, then
/// `VOICE_TOOLS_OPENAI_KEY`, then `OPENAI_API_KEY`.
fn resolve_openai(
    kind: SpeechKind,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    let surface = kind.surface();
    let config_key = config_string(section, surface, "openai", "api_key", secrets)?;
    let base_env = match kind {
        SpeechKind::Stt => Some("STT_OPENAI_BASE_URL"),
        SpeechKind::Tts => None,
    };
    let base = resolve_base(
        kind,
        "openai",
        section,
        secrets,
        base_env,
        OPENAI_SPEECH_BASE_URL,
        false,
    )?;
    let key = match config_key {
        Some(key) => Some(key),
        // An operator's own local server takes no bearer: profile keys
        // are for the vendor, never for whatever listens on the LAN.
        None if kind == SpeechKind::Stt && base.operator && is_local_or_lan_host(&base.host) => {
            None
        }
        None => Some(first_secret(secrets, &OPENAI_KEY_ENVS).ok_or_else(|| {
            format!(
                "OpenAI {} requires {surface}.openai.api_key, {} or {} in the active profile",
                kind.label(),
                OPENAI_KEY_ENVS[0],
                OPENAI_KEY_ENVS[1]
            )
        })?),
    };
    Ok(SpeechRoute {
        provider: "openai".to_owned(),
        base_url: base.url,
        key,
        managed: false,
    })
}

fn resolve_direct(
    kind: SpeechKind,
    spec: &DirectProvider,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    let base = resolve_base(
        kind,
        spec.name,
        section,
        secrets,
        spec.base_env,
        spec.default_base,
        false,
    )?;
    let key = first_secret(secrets, spec.key_envs).ok_or_else(|| {
        let mut message = format!(
            "{} {} requires {} in the active profile",
            spec.label,
            kind.label(),
            spec.key_envs.join(" or ")
        );
        if let Some(note) = spec.unavailable_auth {
            message.push_str(" (");
            message.push_str(note);
            message.push(')');
        }
        message
    })?;
    Ok(SpeechRoute {
        provider: spec.name.to_owned(),
        base_url: base.url,
        key: Some(key),
        managed: false,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MiniMaxRegion {
    Global,
    China,
}

/// MiniMax TTS: the region picks the key and the endpoint together, and
/// an endpoint on the other region's official domain is refused.
fn resolve_minimax(
    section: &Value,
    secrets: Option<&ProfileSecrets>,
) -> Result<SpeechRoute, String> {
    use hermes_media::tts_minimax::{DEFAULT_CN_ENDPOINT, DEFAULT_ENDPOINT};

    let global_key = secret_nonempty(secrets, "MINIMAX_API_KEY");
    let china_key = secret_nonempty(secrets, "MINIMAX_CN_API_KEY");
    let configured = config_string(section, "tts", "minimax", "region", secrets)?
        .map(|region| region.to_ascii_lowercase());
    let region = match configured.as_deref() {
        None if global_key.is_none() && china_key.is_some() => MiniMaxRegion::China,
        None | Some("global") => MiniMaxRegion::Global,
        Some("cn") => MiniMaxRegion::China,
        Some(_) => return Err("tts.minimax.region must be 'global' or 'cn'".to_owned()),
    };
    let (key_name, key, default_endpoint, region_label, foreign_domain, foreign_label) =
        match region {
            MiniMaxRegion::Global => (
                "MINIMAX_API_KEY",
                global_key,
                DEFAULT_ENDPOINT,
                "global",
                MINIMAX_CN_DOMAIN,
                "China",
            ),
            MiniMaxRegion::China => (
                "MINIMAX_CN_API_KEY",
                china_key,
                DEFAULT_CN_ENDPOINT,
                "China",
                MINIMAX_GLOBAL_DOMAIN,
                "global",
            ),
        };
    let key = key.ok_or_else(|| {
        format!("MiniMax TTS ({region_label} region) requires {key_name} in the active profile")
    })?;
    let base = resolve_base(
        SpeechKind::Tts,
        "minimax",
        section,
        secrets,
        None,
        default_endpoint,
        true,
    )?;
    if host_in_domain(&base.host, foreign_domain) {
        return Err(format!(
            "{} points at the official MiniMax {foreign_label} endpoint, but the {region_label} \
             region uses {key_name}; set tts.minimax.region to match the endpoint",
            base.setting
        ));
    }
    Ok(SpeechRoute {
        provider: "minimax".to_owned(),
        base_url: base.url,
        key: Some(key),
        managed: false,
    })
}

/// A validated base URL and where it came from.
struct ResolvedBase {
    url: String,
    host: String,
    /// Set by the operator (config or speech env), not the built-in default.
    operator: bool,
    /// Setting name for errors (never the value).
    setting: String,
}

/// Explicit `<surface>.<provider>.base_url` > `base_env` > `default`,
/// normalized once (trimmed, trailing slashes removed) and validated.
fn resolve_base(
    kind: SpeechKind,
    provider: &str,
    section: &Value,
    secrets: Option<&ProfileSecrets>,
    base_env: Option<&str>,
    default: &str,
    allow_query: bool,
) -> Result<ResolvedBase, String> {
    let surface = kind.surface();
    let (raw, setting, operator) =
        if let Some(value) = config_string(section, surface, provider, "base_url", secrets)? {
            (value, format!("{surface}.{provider}.base_url"), true)
        } else if let Some(env) = base_env
            && let Some(value) = secret_nonempty(secrets, env)
        {
            (value, env.to_owned(), true)
        } else {
            (
                default.to_owned(),
                format!("the built-in {provider} {} endpoint", kind.label()),
                false,
            )
        };
    let url = normalize_base(&raw);
    let host = validated_speech_host(&url, allow_query)
        .map_err(|e| format!("{setting} is not a usable {} endpoint: {e}", kind.label()))?;
    Ok(ResolvedBase {
        url,
        host,
        operator,
        setting,
    })
}

/// Trim, and drop trailing slashes from the path (never from a query).
fn normalize_base(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains('?') {
        trimmed.to_owned()
    } else {
        trimmed.trim_end_matches('/').to_owned()
    }
}

/// Trimmed nonblank string at `section.field`, `${VAR}` references
/// expanded from the profile snapshot only. A reference the snapshot
/// cannot resolve is an error naming the setting and the variable.
fn config_string(
    section: &Value,
    surface: &str,
    provider: &str,
    field: &str,
    secrets: Option<&ProfileSecrets>,
) -> Result<Option<String>, String> {
    let Some(raw) = section.get(field).and_then(Value::as_str) else {
        return Ok(None);
    };
    let lookup = |name: &str| secrets.and_then(|s| s.get(name)).map(str::to_owned);
    let mut referenced = Vec::new();
    hermes_config::collect_env_refs(&Value::String(raw.to_owned()), &mut referenced);
    let missing: Vec<String> = referenced
        .into_iter()
        .filter(|name| lookup(name).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{surface}.{provider}.{field} references {} which the active profile does not set",
            missing.join(", ")
        ));
    }
    let expanded = hermes_config::expand_env_in_str(raw, &lookup);
    let trimmed = expanded.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
}

fn first_secret(secrets: Option<&ProfileSecrets>, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| secret_nonempty(secrets, name))
}

/// `host` is `domain` or one of its subdomains.
fn host_in_domain(host: &str, domain: &str) -> bool {
    host == domain
        || host
            .strip_suffix(domain)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

/// Loopback, private-LAN, link-local, or `.local` / `localhost` host:
/// a server the operator runs, which never receives a vendor key.
fn is_local_or_lan_host(host: &str) -> bool {
    use std::net::IpAddr;

    if host == "localhost" || host.ends_with(".localhost") || host.ends_with(".local") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback() || v4.is_private() || v4.is_link_local(),
        Ok(IpAddr::V6(v6)) => {
            let first = v6.segments()[0];
            v6.is_loopback()
                // fc00::/7 unique local, fe80::/10 link-local.
                || (first & 0xfe00) == 0xfc00
                || (first & 0xffc0) == 0xfe80
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_loopback() || v4.is_private() || v4.is_link_local())
        }
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::ProfileSecrets;
    use super::{
        NOUS_GATEWAY_UNAVAILABLE, OPENAI_SPEECH_BASE_URL, SpeechKind, SpeechRoute,
        resolve_speech_route,
    };

    /// One injected profile snapshot; nothing here reads the process env.
    fn profile(vars: &[(&str, &str)]) -> ProfileSecrets {
        ProfileSecrets {
            vars: vars
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            provider_pin: None,
            base_url_pin: None,
        }
    }

    fn ok(result: Result<SpeechRoute, String>) -> SpeechRoute {
        match result {
            Ok(route) => route,
            Err(e) => panic!("expected a route, got error: {e}"),
        }
    }

    fn err(result: Result<SpeechRoute, String>) -> String {
        match result {
            Ok(route) => panic!("expected an error, got route to {}", route.provider),
            Err(e) => e,
        }
    }

    #[test]
    fn speech_keys_stay_scoped_and_pinned() {
        let alpha = profile(&[
            ("OPENAI_API_KEY", "alpha-openai"),
            ("VOICE_TOOLS_OPENAI_KEY", "alpha-voice"),
            ("OPENAI_BASE_URL", "https://chat.alpha.example/v1"),
            ("MY_TTS_KEY", "alpha-expanded"),
            ("XAI_API_KEY", "alpha-xai"),
            ("XAI_BASE_URL", "https://shared.xai.example/v1"),
            ("XAI_STT_BASE_URL", "https://stt.xai.example/v1/"),
        ]);
        let beta = profile(&[("OPENAI_API_KEY", "beta-openai")]);
        let empty = serde_json::json!({});

        // Explicit config key beats both profile keys; chat endpoint is never inherited.
        let config = json!({"tts": {"openai": {"api_key": " config-key "}}});
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "OpenAI",
            &config,
            Some(&alpha),
        ));
        assert_eq!(route.provider, "openai");
        assert_eq!(route.key.as_deref(), Some("config-key"));
        assert_eq!(route.base_url, OPENAI_SPEECH_BASE_URL);
        assert!(!route.managed);

        // Without a config key each profile answers with its own secret.
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(route.key.as_deref(), Some("alpha-voice"));
        assert_eq!(route.base_url, OPENAI_SPEECH_BASE_URL);
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &empty,
            Some(&beta),
        ));
        assert_eq!(route.key.as_deref(), Some("beta-openai"));

        // Config strings expand through the active profile only, and an
        // unresolved reference fails closed naming the setting.
        let expanding = json!({"tts": {"openai": {"api_key": "${MY_TTS_KEY}"}}});
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &expanding,
            Some(&alpha),
        ));
        assert_eq!(route.key.as_deref(), Some("alpha-expanded"));
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &expanding,
            Some(&beta),
        ));
        assert!(message.contains("tts.openai.api_key"), "{message}");
        assert!(message.contains("MY_TTS_KEY"), "{message}");
        assert!(!message.contains("beta-openai"), "{message}");

        // Keyless loopback STT sends no bearer, even with profile keys present.
        let loopback = json!({"stt": {"openai": {"base_url": "http://127.0.0.1:8000/v1/"}}});
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &loopback,
            Some(&alpha),
        ));
        assert_eq!(route.key, None);
        assert_eq!(route.base_url, "http://127.0.0.1:8000/v1");
        let env_loopback = profile(&[
            ("OPENAI_API_KEY", "gamma-openai"),
            ("STT_OPENAI_BASE_URL", "http://localhost:9000/v1"),
        ]);
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &empty,
            Some(&env_loopback),
        ));
        assert_eq!(route.key, None);
        assert_eq!(route.base_url, "http://localhost:9000/v1");
        // An explicit config key still rides along to the operator's local server.
        let keyed_loopback = json!({"stt": {"openai": {
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "local-key"
        }}});
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &keyed_loopback,
            Some(&alpha),
        ));
        assert_eq!(route.key.as_deref(), Some("local-key"));
        // Config base beats the STT environment base.
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &loopback,
            Some(&env_loopback),
        ));
        assert_eq!(route.base_url, "http://127.0.0.1:8000/v1");

        // Remote plain HTTP is refused, naming the setting but not the URL.
        let remote_http = json!({"stt": {"openai": {"base_url": "http://speech.example/v1"}}});
        let message = err(resolve_speech_route(
            SpeechKind::Stt,
            "openai",
            &remote_http,
            Some(&alpha),
        ));
        assert!(message.contains("stt.openai.base_url"), "{message}");
        assert!(!message.contains("speech.example"), "{message}");

        // nous never borrows a direct key.
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            " Nous ",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(message, NOUS_GATEWAY_UNAVAILABLE);
        let message = err(resolve_speech_route(
            SpeechKind::Stt,
            "nous",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(message, NOUS_GATEWAY_UNAVAILABLE);

        // Missing keys name the settings and never leak values.
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "openai",
            &empty,
            None,
        ));
        assert!(message.contains("OPENAI_API_KEY"), "{message}");
        assert!(message.contains("VOICE_TOOLS_OPENAI_KEY"), "{message}");

        // xAI STT honors only its speech base; the shared XAI_BASE_URL is ignored.
        let route = ok(resolve_speech_route(
            SpeechKind::Stt,
            "xai",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(route.base_url, "https://stt.xai.example/v1");
        assert_eq!(route.key.as_deref(), Some("alpha-xai"));
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "xai",
            &empty,
            Some(&alpha),
        ));
        assert_eq!(
            route.base_url,
            hermes_media::tts_cloud::DEFAULT_XAI_BASE_URL
        );
        let message = err(resolve_speech_route(
            SpeechKind::Stt,
            "xai",
            &empty,
            Some(&beta),
        ));
        assert!(message.contains("XAI_API_KEY"), "{message}");
        assert!(message.contains("OAuth"), "{message}");

        // Gemini falls back to GOOGLE_API_KEY; Groq is STT only.
        let google = profile(&[("GOOGLE_API_KEY", "google-key")]);
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "gemini",
            &empty,
            Some(&google),
        ));
        assert_eq!(route.key.as_deref(), Some("google-key"));
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "groq",
            &empty,
            Some(&alpha),
        ));
        assert!(message.contains("'groq' is not available"), "{message}");
    }

    #[test]
    fn minimax_region_and_key_select_together() {
        use hermes_media::tts_minimax::{DEFAULT_CN_ENDPOINT, DEFAULT_ENDPOINT};

        let china_only = profile(&[("MINIMAX_CN_API_KEY", "cn-key")]);
        let both = profile(&[
            ("MINIMAX_API_KEY", "global-key"),
            ("MINIMAX_CN_API_KEY", "cn-key"),
        ]);
        let empty = json!({});

        // Unset region with only a China key selects the China endpoint.
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &empty,
            Some(&china_only),
        ));
        assert_eq!(route.base_url, DEFAULT_CN_ENDPOINT);
        assert_eq!(route.key.as_deref(), Some("cn-key"));

        // Unset region with both keys stays global.
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &empty,
            Some(&both),
        ));
        assert_eq!(route.base_url, DEFAULT_ENDPOINT);
        assert_eq!(route.key.as_deref(), Some("global-key"));

        // Explicit global never borrows the China key.
        let global = json!({"tts": {"minimax": {"region": " Global "}}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &global,
            Some(&china_only),
        ));
        assert!(message.contains("MINIMAX_API_KEY"), "{message}");
        assert!(!message.contains("cn-key"), "{message}");

        // Explicit CN aimed at the official global host is refused.
        let cn_global_url = json!({"tts": {"minimax": {
            "region": "CN",
            "base_url": "https://api.minimax.io/v1/t2a_v2"
        }}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &cn_global_url,
            Some(&both),
        ));
        assert!(message.contains("tts.minimax.base_url"), "{message}");
        assert!(!message.contains("api.minimax.io"), "{message}");

        // And the mirror image.
        let global_cn_url = json!({"tts": {"minimax": {
            "region": "global",
            "base_url": "https://API.MINIMAXI.COM/v1/t2a_v2"
        }}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &global_cn_url,
            Some(&both),
        ));
        assert!(message.contains("tts.minimax.base_url"), "{message}");

        // The complete MiniMax endpoint may carry a query.
        let with_query = json!({"tts": {"minimax": {
            "base_url": "https://api.minimax.io/v1/t2a_v2?GroupId=g1"
        }}});
        let route = ok(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &with_query,
            Some(&both),
        ));
        assert_eq!(
            route.base_url,
            "https://api.minimax.io/v1/t2a_v2?GroupId=g1"
        );
        assert_eq!(route.key.as_deref(), Some("global-key"));

        // An unknown region is a named configuration error.
        let bad_region = json!({"tts": {"minimax": {"region": "eu"}}});
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &bad_region,
            Some(&both),
        ));
        assert!(message.contains("tts.minimax.region"), "{message}");

        // No key at all names the region's key.
        let message = err(resolve_speech_route(
            SpeechKind::Tts,
            "minimax",
            &empty,
            None,
        ));
        assert!(message.contains("MINIMAX_API_KEY"), "{message}");
    }
}
