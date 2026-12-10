//! Shared TOML rendering helpers for the config builders.

/// Render a string as a TOML basic string (double-quoted, with
/// backslash escapes for quote, backslash, and control chars).
pub(crate) fn quoted(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04X}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Render a list of strings as a TOML array of quoted strings.
pub(crate) fn quoted_list(values: &[String]) -> String {
    let items: Vec<String> = values.iter().map(|v| quoted(v)).collect();
    format!("[{}]", items.join(", "))
}

/// True for a well-formed RustSec advisory id shape:
/// `RUSTSEC-<digits>-<digits>` and nothing else.
pub(crate) fn is_advisory_id(id: &str) -> bool {
    let Some(rest) = id.strip_prefix("RUSTSEC-") else {
        return false;
    };
    let mut parts = rest.split('-');
    let (Some(year), Some(number), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !year.is_empty()
        && !number.is_empty()
        && year.bytes().all(|b| b.is_ascii_digit())
        && number.bytes().all(|b| b.is_ascii_digit())
}
