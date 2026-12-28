//! Minimal YAML adapter for the Hermes Rust port.
//!
//! The engine is [`serde_saphyr`] 3.0.0 (verified on crates.io, latest
//! stable) behind this small surface so callers never depend on the engine
//! directly. `serde-saphyr` was picked for comment capture on parse; note
//! that this Wave 0 adapter converts to [`serde_json::Value`], so comments
//! do not survive the conversion and emission never reproduces them. A
//! comment-preserving round-trip editor remains a later-wave decision.
//!
//! Semantics (deviations from Python `ruamel.yaml` / `yaml.safe_load` are
//! deliberate and documented):
//! - A leading UTF-8 BOM is stripped before parsing.
//! - An empty or comments-only document parses to [`Value::Null`].
//! - Non-string mapping keys are stringified (`1: x` becomes `"1": "x"`).
//! - Duplicate mapping keys are an error (Python keeps the last value).
//! - Multiple documents in one input are an error.
//! - Non-finite floats (`.inf`, `.nan`) are an error: JSON cannot hold them.
//! - YAML 1.1 booleans (`yes`, `on`, `True`) parse as booleans, as in Python.
//! - No input can panic this crate; every failure is a [`YamlError`].

use std::fmt;

pub use serde_json::Value;

/// Error returned by [`parse_yaml_to_value`] and [`emit_yaml`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YamlError {
    /// The input text is not valid single-document YAML.
    Parse(String),
    /// A [`Value`] could not be emitted as YAML.
    Emit(String),
}

impl fmt::Display for YamlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            YamlError::Parse(msg) => write!(f, "YAML parse error: {msg}"),
            YamlError::Emit(msg) => write!(f, "YAML emit error: {msg}"),
        }
    }
}

impl std::error::Error for YamlError {}

/// Parse a typed view when callers need scalar key types before JSON conversion.
pub fn parse_typed<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, YamlError> {
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    serde_saphyr::from_str(stripped).map_err(|e| YamlError::Parse(e.to_string()))
}

/// Parse YAML text into a JSON [`Value`]. See the crate docs for semantics.
pub fn parse_yaml_to_value(text: &str) -> Result<Value, YamlError> {
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    serde_saphyr::from_str(stripped).map_err(|e| YamlError::Parse(e.to_string()))
}

/// Emit a JSON [`Value`] as YAML text. Object keys come out in sorted order
/// because [`Value`] without `preserve_order` uses a BTreeMap.
pub fn emit_yaml(value: &Value) -> Result<String, YamlError> {
    serde_saphyr::to_string(value).map_err(|e| YamlError::Emit(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_nested_mapping() {
        let v = parse_yaml_to_value("key: value\nnum: 42\nnested:\n  x: 1\n").unwrap();
        assert_eq!(v["key"], json!("value"));
        assert_eq!(v["num"], json!(42));
        assert_eq!(v["nested"]["x"], json!(1));
    }

    #[test]
    fn strips_bom() {
        let with = parse_yaml_to_value("\u{feff}key: value\n").unwrap();
        let without = parse_yaml_to_value("key: value\n").unwrap();
        assert_eq!(with, without);
        assert_eq!(with["key"], json!("value"));
    }

    #[test]
    fn empty_and_comment_only_are_null() {
        assert_eq!(parse_yaml_to_value("").unwrap(), Value::Null);
        assert_eq!(
            parse_yaml_to_value("# just a comment\n").unwrap(),
            Value::Null
        );
    }

    #[test]
    fn int_keys_are_stringified() {
        let v = parse_yaml_to_value("1: one\ntrue: yes\n").unwrap();
        assert_eq!(v["1"], json!("one"));
        // YAML 1.1: bare `yes` is a boolean value; key `true` stringifies.
        assert_eq!(v["true"], json!(true));
    }

    #[test]
    fn yaml11_booleans_and_nulls() {
        let v = parse_yaml_to_value("a: yes\nb: on\nc: True\nd: null\ne: ~\n").unwrap();
        assert_eq!(v["a"], json!(true));
        assert_eq!(v["b"], json!(true));
        assert_eq!(v["c"], json!(true));
        assert_eq!(v["d"], Value::Null);
        assert_eq!(v["e"], Value::Null);
    }

    #[test]
    fn duplicate_keys_error_instead_of_panic() {
        let err = parse_yaml_to_value("a: 1\na: 2\n").unwrap_err();
        assert!(matches!(err, YamlError::Parse(_)), "got {err:?}");
    }

    #[test]
    fn multiple_documents_error() {
        let err = parse_yaml_to_value("a: 1\n---\nb: 2\n").unwrap_err();
        assert!(matches!(err, YamlError::Parse(_)), "got {err:?}");
    }

    #[test]
    fn non_finite_float_errors() {
        let err = parse_yaml_to_value("g: .inf\n").unwrap_err();
        assert!(matches!(err, YamlError::Parse(_)), "got {err:?}");
    }

    #[test]
    fn malformed_inputs_error_not_panic() {
        for bad in ["key: [unclosed\n", ":\n- [\n", "a: *missing-anchor\n"] {
            assert!(
                parse_yaml_to_value(bad).is_err(),
                "expected Err for {bad:?}"
            );
        }
    }

    #[test]
    fn emit_round_trips_through_parse() {
        let v = json!({
            "model": "test-model",
            "agent": {"max_turns": 150, "flags": [true, false]},
            "ratio": 0.5,
            "nothing": null,
        });
        let text = emit_yaml(&v).unwrap();
        assert_eq!(parse_yaml_to_value(&text).unwrap(), v);
    }

    #[test]
    fn emit_null_and_scalars() {
        assert_eq!(
            parse_yaml_to_value(&emit_yaml(&Value::Null).unwrap()).unwrap(),
            Value::Null
        );
        assert_eq!(
            parse_yaml_to_value(&emit_yaml(&json!("hi")).unwrap()).unwrap(),
            json!("hi")
        );
    }

    #[test]
    fn crlf_input_parses() {
        let v = parse_yaml_to_value("a: 1\r\nb: 2\r\n").unwrap();
        assert_eq!(v["a"], json!(1));
        assert_eq!(v["b"], json!(2));
    }

    #[test]
    fn long_value_is_not_clipped() {
        // 4000-char clipping guard: Wave 0 Value path must not truncate.
        let long = "x".repeat(5000);
        let text = format!("k: {long}\n");
        let v = parse_yaml_to_value(&text).unwrap();
        assert_eq!(v["k"].as_str().unwrap().len(), 5000);
        let back = parse_yaml_to_value(&emit_yaml(&v).unwrap()).unwrap();
        assert_eq!(back, v);
    }

    #[test]
    fn error_display_names_operation() {
        assert!(
            YamlError::Parse("boom".into())
                .to_string()
                .contains("parse")
        );
        assert!(YamlError::Emit("boom".into()).to_string().contains("emit"));
    }
}
