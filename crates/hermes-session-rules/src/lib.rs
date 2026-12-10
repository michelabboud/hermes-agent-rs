//! Pure session-rule types and codecs ported from
//! `session_rules/automation.py` and `session_rules/hosted_rooms.py`.
//!
//! Storage-free: structs serialize to the same JSON shapes the Python
//! codecs load from `state_meta`, with Python's falsy-coercion rules on
//! decode and non-finite floats rejected on encode (Python uses
//! `allow_nan=False` for canonical forms).

pub mod automation;
pub mod hosted_rooms;
pub mod sha256;

use serde_json::{Map, Value};

/// Errors raised by the pure rule codecs and validators. Messages match
/// the Python error strings where the Python code spells them out.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RulesError {
    #[error("{message}")]
    Invalid { message: String },
    #[error("non-finite number is not allowed")]
    NonFinite,
    #[error("invalid JSON: {0}")]
    Parse(String),
    #[error("{label} is too large")]
    TooLarge { label: String },
    #[error("{label} must be JSON-serializable")]
    NotSerializable { label: String },
}

impl RulesError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid {
            message: message.into(),
        }
    }
}

pub type Result<T> = std::result::Result<T, RulesError>;

/// Python truthiness for JSON values: `null`, `false`, `0`, `""`, `[]`
/// and `{}` are falsy.
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `str(v)` for JSON scalars as Python spells them (`None`, `True`,
/// `False`); containers fall back to their JSON text.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::String(s) => s.clone(),
        Value::Number(n) => {
            if let Some(f) = n.as_f64()
                && f.fract() == 0.0
                && f.abs() < 1e16
                && !n.is_i64()
                && !n.is_u64()
            {
                // Python str(1.0) == "1.0"; serde prints "1.0" already
                // for f64-backed numbers, keep its spelling.
                return n.to_string();
            }
            n.to_string()
        }
        other => other.to_string(),
    }
}

/// Python `str(data.get(k) or "")`: falsy becomes `""`, else `str(v)`.
pub fn or_str(value: Option<&Value>) -> String {
    match value {
        Some(v) if truthy(v) => py_str(v),
        _ => String::new(),
    }
}

/// Python `int(data.get(k) or default)`: falsy (incl. `0`, `""`, missing)
/// yields `default`; floats truncate; numeric strings parse.
pub fn or_int(value: Option<&Value>, default: i64) -> Result<i64> {
    match value {
        Some(v) if truthy(v) => py_int(v),
        _ => Ok(default),
    }
}

/// Python `float(data.get(k) or default)`.
pub fn or_float(value: Option<&Value>, default: f64) -> Result<f64> {
    match value {
        Some(v) if truthy(v) => py_float(v),
        _ => Ok(default),
    }
}

/// Python `int(v)` over a JSON value.
pub fn py_int(value: &Value) -> Result<i64> {
    match value {
        Value::Bool(b) => Ok(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i)
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).map_err(|_| RulesError::Parse("integer out of range".into()))
            } else if let Some(f) = n.as_f64() {
                Ok(f as i64)
            } else {
                Err(RulesError::Parse("not an integer".into()))
            }
        }
        Value::String(s) => s
            .trim()
            .parse::<i64>()
            .or_else(|_| s.trim().parse::<f64>().map(|f| f as i64))
            .map_err(|_| RulesError::Parse(format!("invalid integer literal: {s:?}"))),
        _ => Err(RulesError::Parse("not an integer".into())),
    }
}

/// Python `float(v)` over a JSON value.
pub fn py_float(value: &Value) -> Result<f64> {
    match value {
        Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| RulesError::Parse("not a float".into())),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| RulesError::Parse(format!("invalid float literal: {s:?}"))),
        _ => Err(RulesError::Parse("not a float".into())),
    }
}

/// Python `bool(v)` over a JSON value.
pub fn py_bool(value: &Value) -> bool {
    truthy(value)
}

/// Parse JSON text, rejecting non-finite numbers (`1e999` and friends).
pub fn parse_json(raw: &str) -> Result<Value> {
    let value: Value = serde_json::from_str(raw).map_err(|e| RulesError::Parse(e.to_string()))?;
    ensure_finite(&value)?;
    Ok(value)
}

/// Reject any non-finite float anywhere inside `value`.
pub fn ensure_finite(value: &Value) -> Result<()> {
    match value {
        Value::Number(n) => {
            if n.as_f64().is_some_and(|f| !f.is_finite()) {
                Err(RulesError::NonFinite)
            } else {
                Ok(())
            }
        }
        Value::Array(items) => items.iter().try_for_each(ensure_finite),
        Value::Object(map) => map.values().try_for_each(ensure_finite),
        _ => Ok(()),
    }
}

/// Canonical JSON: object keys sorted, no whitespace, non-finite floats
/// rejected — Python's `compact_json(..., sort_keys=True)` with
/// `allow_nan=False`.
pub fn canonical_json(value: &Value) -> Result<String> {
    ensure_finite(value)?;
    let mut out = String::new();
    write_canonical(value, &mut out);
    Ok(out)
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_default());
                out.push(':');
                write_canonical(&map[*key], out);
            }
            out.push('}');
        }
    }
}

/// Serialize a struct to compact JSON, rejecting non-finite floats first
/// (serde_json would otherwise emit `null` for them, which Python's
/// `allow_nan=False` forbids).
pub fn to_json_checked<T: serde::Serialize>(value: &T) -> Result<String> {
    let json_value = serde_json::to_value(value)
        .map_err(|e| RulesError::Parse(format!("serialization failed: {e}")))?;
    ensure_finite(&json_value)?;
    serde_json::to_string(value).map_err(|e| RulesError::Parse(e.to_string()))
}

/// `value` as an object map, or an `Invalid` error naming `label`.
pub fn as_object<'a>(value: &'a Value, label: &str) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| RulesError::invalid(format!("{label} must be an object")))
}

/// SHA-256 hex digest (lowercase) of `data`, via the local implementation.
pub fn sha256_hex(data: &[u8]) -> String {
    sha256::digest_hex(data)
}
