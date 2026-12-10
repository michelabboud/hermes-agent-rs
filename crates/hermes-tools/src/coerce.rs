//! Schema-guided argument coercion, ported from Python
//! `tools/arg_coercion.py` (Wave 1 subset).
//!
//! Models emit `"42"` for integers, `"true"` for booleans, JSON-encoded
//! strings for arrays/objects, and bare scalars where an array is expected.
//! Coercion is conservative: the original value is kept whenever a repair is
//! not unambiguous. Sanitized-key unrenaming (`unrename_tool_args`) is out of
//! scope here — this skeleton serves raw registry schemas, never sanitized
//! ones, so there is nothing to unrename.

use serde_json::Value;

/// What a schema property expects the JSON type to be.
#[derive(Debug, Clone, PartialEq)]
enum Expected {
    Single(String),
    Union(Vec<String>),
}

/// Coerce `args` (must be a JSON object; other shapes are the caller's to
/// reset to `{}`) against the `properties` of `parameters`.
pub fn coerce_tool_args(parameters: &Value, args: Value) -> Value {
    let Some(properties) = parameters.get("properties").and_then(Value::as_object) else {
        return args;
    };
    let Some(mut object) = args.as_object().cloned() else {
        return args;
    };
    let keys: Vec<String> = object.keys().cloned().collect();
    for key in keys {
        let Some(prop_schema) = properties.get(&key).cloned() else {
            continue;
        };
        let resolved = resolve_local_ref(&prop_schema, parameters);
        let expected = expected_types(&resolved, parameters);
        let value = object.get(&key).cloned().unwrap_or(Value::Null);
        let is_container = value.is_array();

        // Bare non-list value for an array schema: JSON-parse strings first,
        // else wrap in a one-element list. `null` is preserved.
        if expected == Some(Expected::Single("array".to_string()))
            && !value.is_null()
            && !is_container
        {
            if let Value::String(text) = &value {
                if let Some(parsed) = coerce_value(text, &expected.unwrap(), &resolved, parameters)
                {
                    object.insert(key, parsed);
                    continue;
                }
                object.insert(key, Value::Array(vec![value]));
                continue;
            }
            object.insert(key, Value::Array(vec![value]));
            continue;
        }

        if !value.is_string() {
            // Native container: still normalize JSON-encoded elements inside.
            let wants_array = expected == Some(Expected::Single("array".to_string()));
            let wants_object = expected == Some(Expected::Single("object".to_string()));
            if (wants_array && is_container) || (wants_object && value.is_object()) {
                let normalized = normalize_json_strings(&value, &resolved, parameters);
                object.insert(key, normalized);
            }
            continue;
        }

        let text = value.as_str().unwrap_or_default();
        if expected.is_none() && !schema_allows_null(&resolved, parameters) {
            continue;
        }
        if let Some(expected) = &expected
            && let Some(coerced) = coerce_value(text, expected, &resolved, parameters)
        {
            let coerced = if coerced.is_array() || coerced.is_object() {
                normalize_json_strings(&coerced, &resolved, parameters)
            } else {
                coerced
            };
            object.insert(key, coerced);
        }
    }
    Value::Object(object)
}

/// Follow local `$ref` pointers (`#/definitions/...`) into `root`, at most
/// 16 hops. Unresolvable or cyclic refs return the schema unchanged.
fn resolve_local_ref(schema: &Value, root: &Value) -> Value {
    let mut current = schema.clone();
    for _ in 0..16 {
        let Some(reference) = current.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let Some(pointer) = reference.strip_prefix("#/") else {
            break;
        };
        let mut node = root.clone();
        let mut found = true;
        for part in pointer.split('/') {
            let key = part.replace("~1", "/").replace("~0", "~");
            match node.get(&key) {
                Some(next) => node = next.clone(),
                None => {
                    found = false;
                    break;
                }
            }
        }
        if !found {
            break;
        }
        current = node;
    }
    current
}

/// The expected type of a property: its `type`, or for a type-less
/// `anyOf`/`oneOf` the desugared branch types. Returns `None` (leave the
/// value alone) when any branch has no plain scalar type, or any branch
/// accepts `string` — the string is then already valid.
fn expected_types(schema: &Value, root: &Value) -> Option<Expected> {
    match schema.get("type") {
        Some(Value::String(single)) => return Some(Expected::Single(single.clone())),
        Some(Value::Array(items)) => {
            let types: Vec<String> = items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            if types.len() != items.len() {
                return None;
            }
            return match types.len() {
                0 => None,
                1 => Some(Expected::Single(types.into_iter().next().unwrap())),
                _ => Some(Expected::Union(types)),
            };
        }
        _ => {}
    }
    for union_key in ["anyOf", "oneOf"] {
        let Some(branches) = schema.get(union_key).and_then(Value::as_array) else {
            continue;
        };
        if branches.is_empty() {
            continue;
        }
        let mut types: Vec<String> = Vec::new();
        for branch in branches {
            let branch_type = resolve_local_ref(branch, root).get("type").cloned();
            match branch_type {
                Some(Value::String(kind)) if kind != "string" => {
                    if !types.contains(&kind) {
                        types.push(kind);
                    }
                }
                _ => return None,
            }
        }
        return Some(if types.len() == 1 {
            Expected::Single(types.into_iter().next().unwrap())
        } else {
            Expected::Union(types)
        });
    }
    None
}

/// True when the schema fragment explicitly permits null (`type: "null"`,
/// a `null` member of a type list, `nullable: true`, or a null branch).
fn schema_allows_null(schema: &Value, root: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(kind)) if kind == "null" => return true,
        Some(Value::Array(items)) if items.iter().any(|i| i.as_str() == Some("null")) => {
            return true;
        }
        _ => {}
    }
    if schema.get("nullable").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(branches) = schema.get(union_key).and_then(Value::as_array)
            && branches.iter().any(|branch| {
                resolve_local_ref(branch, root)
                    .get("type")
                    .and_then(Value::as_str)
                    == Some("null")
            })
        {
            return true;
        }
    }
    false
}

/// True when `schema` permits JSON type `kind` via `type` or any
/// `anyOf`/`oneOf`/`allOf` branch (depth-bounded like the Python recursion).
fn schema_accepts_kind(schema: &Value, kind: &str, root: &Value, depth: usize) -> bool {
    if depth > 32 || !schema.is_object() {
        return false;
    }
    let schema = resolve_local_ref(schema, root);
    match schema.get("type") {
        Some(Value::String(found)) if found == kind => return true,
        Some(Value::Array(items)) if items.iter().any(|i| i.as_str() == Some(kind)) => {
            return true;
        }
        _ => {}
    }
    for union_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(branches) = schema.get(union_key).and_then(Value::as_array)
            && branches
                .iter()
                .any(|b| schema_accepts_kind(b, kind, root, depth + 1))
        {
            return true;
        }
    }
    false
}

/// Recursively parse JSON-encoded strings where the schema expects a
/// container. Schema-guided, so legitimate JSON-looking `string` fields
/// survive untouched.
fn normalize_json_strings(value: &Value, schema: &Value, root: &Value) -> Value {
    if !schema.is_object() {
        return value.clone();
    }
    let schema = resolve_local_ref(schema, root);
    let mut current = value.clone();
    if let Value::String(text) = &current {
        let trimmed = text.trim();
        let expects_array = schema_accepts_kind(&schema, "array", root, 0);
        let expects_object = schema_accepts_kind(&schema, "object", root, 0);
        let looks_array = expects_array && trimmed.starts_with('[');
        let looks_object = expects_object && trimmed.starts_with('{');
        if (looks_array || looks_object)
            && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
            && ((looks_array && parsed.is_array()) || (looks_object && parsed.is_object()))
        {
            current = parsed;
        }
    }
    match &current {
        Value::Array(items) => {
            let Some(items_schema) = schema.get("items").filter(|s| s.is_object()) else {
                return current;
            };
            Value::Array(
                items
                    .iter()
                    .map(|item| normalize_json_strings(item, items_schema, root))
                    .collect(),
            )
        }
        Value::Object(map) => {
            let Some(props) = schema.get("properties").and_then(Value::as_object) else {
                return current;
            };
            let mut out = map.clone();
            for (key, prop_schema) in props {
                if let Some(member) = map.get(key) {
                    let normalized = normalize_json_strings(member, prop_schema, root);
                    out.insert(key.clone(), normalized);
                }
            }
            Value::Object(out)
        }
        _ => current,
    }
}

/// Coerce string `value` to `expected`; `None` keeps the original string.
fn coerce_value(value: &str, expected: &Expected, schema: &Value, root: &Value) -> Option<Value> {
    if schema_allows_null(schema, root) && value.trim().eq_ignore_ascii_case("null") {
        return Some(Value::Null);
    }
    match expected {
        Expected::Union(types) => types
            .iter()
            .find_map(|kind| coerce_value(value, &Expected::Single(kind.clone()), schema, root)),
        Expected::Single(kind) => coerce_scalar(value, kind),
    }
}

fn coerce_scalar(value: &str, kind: &str) -> Option<Value> {
    match kind {
        "integer" => coerce_number(value, true),
        "number" => coerce_number(value, false),
        "boolean" => match value.trim().to_lowercase().as_str() {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        },
        "array" => serde_json::from_str::<Value>(value.trim())
            .ok()
            .filter(Value::is_array),
        "object" => serde_json::from_str::<Value>(value.trim())
            .ok()
            .filter(Value::is_object),
        "null" => {
            if value.trim().eq_ignore_ascii_case("null") {
                Some(Value::Null)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parse `value` as a number, mirroring Python `_coerce_number`: integer
/// literals keep full precision, non-finite results are rejected, and for
/// `integer` a non-integral decimal keeps the original string.
fn coerce_number(value: &str, integer_only: bool) -> Option<Value> {
    // Python's `int`/`float` accept underscores between digits.
    let cleaned: String = value.chars().filter(|c| *c != '_').collect();
    let trimmed = cleaned.trim();
    if let Some(integer) = parse_exact_integer(trimmed) {
        return Some(integer);
    }
    let parsed: f64 = trimmed.parse().ok()?;
    if !parsed.is_finite() {
        return None;
    }
    if parsed.fract() == 0.0 {
        // Integral float whose exact integer spelling did not parse above
        // (beyond `u64`): `number` accepts the float, `integer` does not.
        if integer_only {
            return None;
        }
        return Some(number_value(parsed));
    }
    if integer_only {
        None
    } else {
        Some(number_value(parsed))
    }
}

fn number_value(parsed: f64) -> Value {
    serde_json::Number::from_f64(parsed).map_or(Value::Null, Value::Number)
}

/// The exact integer `value` spells (`"42"`, `"2.0"`, `"1e3"`), or `None`
/// when it is not one or does not fit `i64`/`u64`. Decimal-string arithmetic
/// keeps large integers exact where an `f64` round-trip would silently
/// round (`"9007199254740993e0"`), matching Python's `Decimal` check.
fn parse_exact_integer(value: &str) -> Option<Value> {
    if let Ok(unsigned) = value.parse::<u64>() {
        return Some(Value::Number(unsigned.into()));
    }
    if let Ok(signed) = value.parse::<i64>() {
        return Some(Value::Number(signed.into()));
    }
    let (negative, rest) = match value.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    let (mantissa, exponent) = match rest.find(['e', 'E']) {
        Some(index) => {
            let exp: i64 = rest[index + 1..].parse().ok()?;
            (&rest[..index], exp)
        }
        None => (rest, 0),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((left, right)) => (left, right),
        None => (mantissa, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let digits = format!("{int_part}{frac_part}");
    let shift = exponent - frac_part.len() as i64;
    let integer_digits = if shift >= 0 {
        if digits.len() as i64 + shift > 20 {
            return None;
        }
        format!("{digits}{}", "0".repeat(shift as usize))
    } else {
        let keep = digits.len() as i64 + shift;
        if keep < 0 {
            return None;
        }
        let keep = keep as usize;
        if digits[keep..].bytes().any(|b| b != b'0') {
            return None;
        }
        digits[..keep].to_string()
    };
    let normalized = integer_digits.trim_start_matches('0');
    let normalized = if normalized.is_empty() {
        "0"
    } else {
        normalized
    };
    if negative {
        if normalized == "0" {
            return Some(Value::Number(0.into()));
        }
        let magnitude: u64 = normalized.parse().ok()?;
        let signed = i64::try_from(-i128::from(magnitude)).ok()?;
        Some(Value::Number(signed.into()))
    } else {
        let unsigned: u64 = normalized.parse().ok()?;
        Some(Value::Number(unsigned.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn coerce_one(prop: Value, arg: Value) -> Value {
        let parameters = json!({"type": "object", "properties": {"v": prop}});
        coerce_tool_args(&parameters, json!({"v": arg}))["v"].clone()
    }

    #[test]
    fn integer_repairs() {
        let int = json!({"type": "integer"});
        assert_eq!(coerce_one(int.clone(), json!("42")), json!(42));
        assert_eq!(coerce_one(int.clone(), json!("2.0")), json!(2));
        assert_eq!(coerce_one(int.clone(), json!("1e3")), json!(1000));
        assert_eq!(coerce_one(int.clone(), json!("-7")), json!(-7));
        // Non-integral decimal for an integer field keeps the original.
        assert_eq!(coerce_one(int.clone(), json!("3.5")), json!("3.5"));
        assert_eq!(coerce_one(int.clone(), json!("nope")), json!("nope"));
    }

    #[test]
    fn integer_precision_preserved() {
        let int = json!({"type": "integer"});
        // Snowflake-scale ids must not round-trip through f64.
        assert_eq!(
            coerce_one(int.clone(), json!("9007199254740993")),
            json!(9007199254740993_i64)
        );
        assert_eq!(
            coerce_one(int.clone(), json!("9007199254740993e0")),
            json!(9007199254740993_i64)
        );
    }

    #[test]
    fn number_and_boolean_repairs() {
        assert_eq!(
            coerce_one(json!({"type": "number"}), json!("3.5")),
            json!(3.5)
        );
        assert_eq!(
            coerce_one(json!({"type": "number"}), json!("42")),
            json!(42)
        );
        assert_eq!(
            coerce_one(json!({"type": "boolean"}), json!("True")),
            json!(true)
        );
        assert_eq!(
            coerce_one(json!({"type": "boolean"}), json!(" FALSE ")),
            json!(false)
        );
        assert_eq!(
            coerce_one(json!({"type": "boolean"}), json!("yes")),
            json!("yes")
        );
    }

    #[test]
    fn container_repairs() {
        let array = json!({"type": "array", "items": {"type": "integer"}});
        // Bare scalar for an array schema wraps the ORIGINAL value.
        assert_eq!(coerce_one(array.clone(), json!("5")), json!(["5"]));
        assert_eq!(coerce_one(array.clone(), json!("[1, 2]")), json!([1, 2]));
        // Normalization only parses strings at container-typed positions:
        // integer-typed elements are left as strings, matching Python.
        assert_eq!(coerce_one(array, json!(["1", "2"])), json!(["1", "2"]));
        let object = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        assert_eq!(coerce_one(object, json!("{\"a\": 1}")), json!({"a": 1}));
    }

    #[test]
    fn nullable_and_union_repairs() {
        let nullable = json!({"type": ["integer", "null"]});
        assert_eq!(coerce_one(nullable.clone(), json!("null")), Value::Null);
        assert_eq!(coerce_one(nullable, json!("7")), json!(7));
        let union = json!({"anyOf": [{"type": "integer"}, {"type": "boolean"}]});
        assert_eq!(coerce_one(union.clone(), json!("true")), json!(true));
        assert_eq!(coerce_one(union, json!("9")), json!(9));
        // A union branch accepting string leaves the value alone.
        let stringy = json!({"anyOf": [{"type": "string"}, {"type": "integer"}]});
        assert_eq!(coerce_one(stringy, json!("9")), json!("9"));
    }

    #[test]
    fn no_properties_leaves_args_alone() {
        let parameters = json!({"type": "object"});
        let args = json!({"v": "42"});
        assert_eq!(coerce_tool_args(&parameters, args.clone()), args);
    }
}
