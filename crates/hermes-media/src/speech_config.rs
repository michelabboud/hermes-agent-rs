//! Borrowed view over merged speech configuration (`tts` / `stt` sections).

use serde_json::{Map, Value};

/// Provider used when `tts.provider` is absent, non-string, or blank.
const DEFAULT_TTS_PROVIDER: &str = "edge";

/// Provider whose section may carry `language_code` as a language hint.
const ELEVENLABS_PROVIDER: &str = "elevenlabs";

/// String values that count as true for `stt.enabled`.
const TRUTHY_STRINGS: [&str; 4] = ["1", "true", "yes", "on"];

/// Returned for missing or non-object vendor sections.
static NULL_SECTION: Value = Value::Null;

/// Borrowed view over a merged `serde_json::Value` config.
///
/// Provider names are returned trimmed (case preserved); the resolver
/// owns lowercasing. `stt_provider` distinguishes an absent or blank
/// selection (`None`, resolver falls back) from an explicit one.
pub struct SpeechConfig<'a> {
    config: &'a Value,
}

impl<'a> SpeechConfig<'a> {
    pub fn new(config: &'a Value) -> Self {
        Self { config }
    }

    /// `tts.provider`, or `edge` when absent, non-string, or blank.
    pub fn tts_provider(&self) -> &str {
        provider_name(self.config, "tts").unwrap_or(DEFAULT_TTS_PROVIDER)
    }

    /// `stt.provider`, or `None` when absent, non-string, or blank.
    pub fn stt_provider(&self) -> Option<&str> {
        provider_name(self.config, "stt")
    }

    /// `stt.enabled` under Python `is_truthy_value` semantics:
    /// missing or null is true, strings are true only for
    /// 1/true/yes/on (trimmed, case-insensitive), and every other
    /// JSON value follows Python truthiness.
    pub fn stt_enabled(&self) -> bool {
        let Some(stt) = surface_object(self.config, "stt") else {
            return true;
        };
        match get_ci(stt, "enabled") {
            None | Some(Value::Null) => true,
            Some(value) => is_truthy(value),
        }
    }

    /// The `surface.provider` object (for example `tts.openai`), or
    /// JSON null when it is missing or not an object.
    pub fn section(&self, surface: &str, provider: &str) -> &'a Value {
        let Some(surface_value) = surface_object(self.config, surface) else {
            return &NULL_SECTION;
        };
        match get_ci(surface_value, provider.trim()) {
            Some(section) if section.is_object() => section,
            _ => &NULL_SECTION,
        }
    }

    /// First nonblank language hint, trimmed with case preserved:
    /// the provider section's `language`, then ElevenLabs
    /// `language_code`, then `stt.language`, then the injected `env`
    /// hint. Reads no files and no environment.
    pub fn stt_language(&self, provider: &str, env: Option<&str>) -> Option<String> {
        let provider_section = self.section("stt", provider);
        if let Some(language) = nonblank_str(provider_section.get("language")) {
            return Some(language.to_owned());
        }
        if provider.trim().eq_ignore_ascii_case(ELEVENLABS_PROVIDER)
            && let Some(language) = nonblank_str(provider_section.get("language_code"))
        {
            return Some(language.to_owned());
        }
        if let Some(stt) = surface_object(self.config, "stt")
            && let Some(language) = nonblank_str(get_ci(stt, "language"))
        {
            return Some(language.to_owned());
        }
        env.and_then(|hint| nonblank(hint)).map(str::to_owned)
    }
}

/// Hosts a speech endpoint may never target (cloud instance metadata),
/// matching [`crate::transport::validate_base_url`]'s refusal list.
#[cfg(feature = "live-http")]
const METADATA_HOSTS: [&str; 2] = ["169.254.169.254", "metadata.google.internal"];

/// Validate a speech base URL (or MiniMax's complete endpoint) and
/// return its canonical host: lowercase, no trailing dot, IPv6 without
/// brackets. Used by the speech resolver for region and keyless-local
/// decisions; it sends nothing.
///
/// Policy: an absolute `https` URL with a host; plain `http` only for
/// loopback hosts (operator-run local servers and test fixtures); no
/// userinfo, no fragment, no whitespace or control characters, and no
/// query unless `allow_query` (MiniMax's complete endpoint). Error
/// messages never repeat the URL, so a credential pasted into it cannot
/// reach a log through this path.
#[cfg(feature = "live-http")]
pub fn validated_speech_host(base: &str, allow_query: bool) -> crate::Result<String> {
    use crate::MediaError;

    let invalid = |reason: &str| MediaError::InvalidArgument(format!("speech endpoint {reason}"));
    let trimmed = base.trim();
    if trimmed.is_empty() {
        return Err(invalid("is empty"));
    }
    // The URL parser silently drops tabs and newlines; refuse them instead
    // so the string the client joins paths onto is the string validated.
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(invalid("contains whitespace or control characters"));
    }
    let url =
        reqwest::Url::parse(trimmed).map_err(|_| invalid("is not an absolute http(s) URL"))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(invalid("must not embed credentials (userinfo)"));
    }
    if url.fragment().is_some() {
        return Err(invalid("must not carry a fragment"));
    }
    if url.query().is_some() && !allow_query {
        return Err(invalid("must not carry a query string"));
    }
    let raw_host = url.host_str().ok_or_else(|| invalid("has no host"))?;
    let host = raw_host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(raw_host)
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        return Err(invalid("has no host"));
    }
    if METADATA_HOSTS.contains(&host.as_str()) {
        return Err(invalid("targets a cloud metadata service"));
    }
    match url.scheme() {
        "https" => {}
        "http" if is_loopback_host(&host) => {}
        "http" => {
            return Err(invalid(
                "must use https (plain http is allowed only for loopback hosts)",
            ));
        }
        _ => return Err(invalid("must use https")),
    }
    Ok(host)
}

/// `localhost` (and `*.localhost`, RFC 6761) or a loopback IP literal.
#[cfg(feature = "live-http")]
fn is_loopback_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".localhost") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(std::net::IpAddr::V6(v6)) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Err(_) => false,
    }
}

fn provider_name<'a>(config: &'a Value, surface: &str) -> Option<&'a str> {
    let section = surface_object(config, surface)?;
    nonblank_str(get_ci(section, "provider"))
}

/// The object stored at `config[surface]`, if it is an object.
fn surface_object<'a>(config: &'a Value, surface: &str) -> Option<&'a Map<String, Value>> {
    config
        .as_object()
        .and_then(|root| get_ci(root, surface.trim()))
        .and_then(Value::as_object)
}

/// Exact key lookup, falling back to a trimmed ASCII case-insensitive
/// match so canonical lowercase keys serve any-case provider names.
fn get_ci<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).or_else(|| {
        object
            .iter()
            .find(|(candidate, _)| candidate.trim().eq_ignore_ascii_case(key))
            .map(|(_, value)| value)
    })
}

fn nonblank_str(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str).and_then(nonblank)
}

fn nonblank(value: &str) -> Option<&str> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Python truthiness with the config-default override for null:
/// callers handle missing separately, and null itself means true.
fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(boolean) => *boolean,
        Value::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        Value::String(string) => {
            let lowered = string.trim().to_ascii_lowercase();
            TRUTHY_STRINGS.contains(&lowered.as_str())
        }
        Value::Array(array) => !array.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::SpeechConfig;

    #[test]
    fn speech_defaults_distinguish_implicit_stt() {
        let empty = json!({});
        let config = SpeechConfig::new(&empty);
        assert_eq!(config.tts_provider(), "edge");
        assert_eq!(config.stt_provider(), None);
        assert!(config.stt_enabled());

        let blank = json!({"tts": {"provider": "  "}, "stt": {"provider": " \t\n"}});
        let config = SpeechConfig::new(&blank);
        assert_eq!(config.tts_provider(), "edge");
        assert_eq!(config.stt_provider(), None);
        assert!(config.stt_enabled());

        let non_string = json!({"tts": {"provider": 42}, "stt": {"provider": true}});
        let config = SpeechConfig::new(&non_string);
        assert_eq!(config.tts_provider(), "edge");
        assert_eq!(config.stt_provider(), None);

        let explicit_local = json!({"stt": {"provider": "local"}});
        let config = SpeechConfig::new(&explicit_local);
        assert_eq!(config.tts_provider(), "edge");
        assert_eq!(config.stt_provider(), Some("local"));

        let trimmed = json!({"tts": {"provider": " openai "}, "stt": {"provider": " groq "}});
        let config = SpeechConfig::new(&trimmed);
        assert_eq!(config.tts_provider(), "openai");
        assert_eq!(config.stt_provider(), Some("groq"));
    }

    #[test]
    fn speech_language_ignores_blank_hints() {
        let value = json!({
            "stt": {
                "language": " de ",
                "elevenlabs": {"language": "  ", "language_code": " pt "},
                "openai": {"language": ""}
            }
        });
        let config = SpeechConfig::new(&value);
        assert_eq!(
            config.stt_language("elevenlabs", Some("fr")),
            Some("pt".to_string())
        );
        assert_eq!(
            config.stt_language("ElevenLabs", None),
            Some("pt".to_string())
        );
        assert_eq!(
            config.stt_language("openai", Some("fr")),
            Some("de".to_string())
        );

        let case_value = json!({"stt": {"language": "en", "openai": {"language": " PT-BR "}}});
        let case_config = SpeechConfig::new(&case_value);
        assert_eq!(
            case_config.stt_language("openai", None),
            Some("PT-BR".to_string())
        );

        let env_value = json!({"stt": {"openai": {"language": " "}}});
        let env_config = SpeechConfig::new(&env_value);
        assert_eq!(
            env_config.stt_language("openai", Some(" IT ")),
            Some("IT".to_string())
        );
        assert_eq!(env_config.stt_language("openai", Some("  ")), None);
        assert_eq!(env_config.stt_language("openai", None), None);

        let non_string = json!({"stt": {"language": 123, "openai": {"language": 42}}});
        let non_string_config = SpeechConfig::new(&non_string);
        assert_eq!(
            non_string_config.stt_language("openai", Some("en")),
            Some("en".to_string())
        );
    }

    #[cfg(feature = "live-http")]
    #[test]
    fn speech_host_policy_and_redaction() {
        use super::validated_speech_host;

        let host = |base: &str, query: bool| validated_speech_host(base, query);
        assert_eq!(
            host(" https://API.OpenAI.com/v1/ ", false).unwrap(),
            "api.openai.com"
        );
        assert_eq!(
            host("https://api.minimax.io./v1/t2a_v2", false).unwrap(),
            "api.minimax.io"
        );
        assert_eq!(
            host("http://127.0.0.1:8000/v1", false).unwrap(),
            "127.0.0.1"
        );
        assert_eq!(host("http://localhost:9000", false).unwrap(), "localhost");
        assert_eq!(host("http://[::1]:8080/v1", false).unwrap(), "::1");
        assert_eq!(
            host("https://api.minimax.io/v1/t2a_v2?GroupId=g", true).unwrap(),
            "api.minimax.io"
        );

        for (base, query, reason) in [
            ("http://speech.example/v1", false, "https"),
            ("http://192.168.1.5/v1", false, "https"),
            ("ftp://speech.example/v1", false, "https"),
            (
                "https://user:secret-pass@speech.example/v1",
                false,
                "userinfo",
            ),
            ("https://speech.example/v1#frag", false, "fragment"),
            ("https://speech.example/v1?token=abc", false, "query"),
            ("https://speech.example/v1#frag", true, "fragment"),
            ("https://speech.example/\nv1", false, "whitespace"),
            ("https://169.254.169.254/latest", false, "metadata"),
            ("speech.example/v1", false, "absolute"),
            ("   ", false, "empty"),
        ] {
            let message = host(base, query).unwrap_err().to_string();
            assert!(message.contains(reason), "{base:?}: {message}");
            assert!(!message.contains("speech.example"), "{message}");
            assert!(!message.contains("secret-pass"), "{message}");
            assert!(!message.contains("abc"), "{message}");
        }
    }

    #[test]
    fn speech_disabled_and_null_sections() {
        let disabled = json!({"stt": {"enabled": false, "provider": "openai", "openai": null}});
        let config = SpeechConfig::new(&disabled);
        assert!(!config.stt_enabled());
        assert_eq!(config.stt_provider(), Some("openai"));
        assert_eq!(config.section("stt", "openai"), &Value::Null);
        assert_eq!(config.section("stt", "groq"), &Value::Null);
        assert_eq!(config.section("tts", "edge"), &Value::Null);

        let object = json!({
            "tts": {"edge": {"voice": "en-US-AriaNeural"}},
            "stt": {"enabled": true}
        });
        let config = SpeechConfig::new(&object);
        assert_eq!(
            config.section("tts", "edge"),
            &json!({"voice": "en-US-AriaNeural"})
        );
        assert!(config.stt_enabled());

        let weird = json!({"tts": {"edge": "nope"}, "stt": "nope"});
        let config = SpeechConfig::new(&weird);
        assert_eq!(config.section("tts", "edge"), &Value::Null);
        assert_eq!(config.section("stt", "openai"), &Value::Null);
        assert!(config.stt_enabled());

        let root = Value::Null;
        let config = SpeechConfig::new(&root);
        assert_eq!(config.tts_provider(), "edge");
        assert_eq!(config.stt_provider(), None);
        assert!(config.stt_enabled());
        assert_eq!(config.section("stt", "openai"), &Value::Null);

        let check = |enabled: Value, expected: bool| {
            let config_value = json!({"stt": {"enabled": enabled}});
            assert_eq!(SpeechConfig::new(&config_value).stt_enabled(), expected);
        };
        check(json!(null), true);
        check(json!(true), true);
        check(json!(false), false);
        check(json!("yes"), true);
        check(json!(" On "), true);
        check(json!("TRUE"), true);
        check(json!("1"), true);
        check(json!("false"), false);
        check(json!("0"), false);
        check(json!("no"), false);
        check(json!("off"), false);
        check(json!("2"), false);
        check(json!(""), false);
        check(json!(1), true);
        check(json!(0), false);
        check(json!(0.0), false);
        check(json!(-1), true);
        check(json!([]), false);
        check(json!([1]), true);
        check(json!({}), false);
    }
}
