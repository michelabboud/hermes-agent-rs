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
