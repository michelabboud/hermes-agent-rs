//! Spoken-text cleanup for TTS (plan 07 S10).
//!
//! `prepare_spoken_text` turns model-written markdown into a plain
//! one-line script a speech engine can read aloud: think blocks and
//! the verifier footer are dropped, markdown is flattened to its
//! visible labels, MEDIA tokens and bare URLs are removed, symbols
//! and units are expanded to words, emoji and dense identifier runs
//! are removed, and line breaks become spoken pauses.

use std::sync::OnceLock;

use regex::Regex;

/// Minimum length of a dense-identifier candidate (see
/// [`is_dense_identifier`]). Ordinary words and short codes such as
/// `COVID-19` stay well below it.
const DENSE_ID_MIN_LEN: usize = 20;
/// Minimum length of a bare hex/base64 run treated as one identifier.
const DENSE_RUN_MIN_LEN: usize = 32;

macro_rules! static_re {
    ($name:ident, $pat:expr) => {
        fn $name() -> &'static Regex {
            static RE: OnceLock<Regex> = OnceLock::new();
            RE.get_or_init(|| Regex::new($pat).expect("constant speech pattern must compile"))
        }
    };
}

static_re!(think_re, r"(?is)<think(?:\s[^>]*)?>.*?(?:</think\s*>|\z)");
static_re!(fence_backtick_re, r"(?s)```[^\n]*(?:\n|\z).*?(?:```|\z)");
static_re!(fence_tilde_re, r"(?s)~~~[^\n]*(?:\n|\z).*?(?:~~~|\z)");
static_re!(image_md_re, r"!\[([^\]]*)\]\([^)]*\)");
static_re!(image_ref_re, r"!\[([^\]]*)\]\[[^\]]*\]");
static_re!(link_md_re, r"\[([^\]]+)\]\([^)]*\)");
static_re!(link_ref_re, r"\[([^\]]+)\]\[[^\]]*\]");
static_re!(autolink_re, r"<(?:https?://|www\.)[^>\s]+>");
static_re!(html_tag_re, r"<[^>]+>");
static_re!(media_re, r"MEDIA:[^\s]+");
static_re!(bare_url_re, r"(?:https?://|www\.)[^\s]+");
static_re!(entity_named_re, r"&(amp|lt|gt|quot|apos|nbsp);");
static_re!(entity_dec_re, r"&#(\d+);");
static_re!(entity_hex_re, r"&#[xX]([0-9A-Fa-f]+);");
static_re!(inline_code2_re, r"``([^`]+)``");
static_re!(inline_code1_re, r"`([^`]+)`");
static_re!(
    degree_range_re,
    r"(\d+(?:\.\d+)?)\s*[–—-]\s*(\d+(?:\.\d+)?)\s*°\s*([CFcf])([^A-Za-z]|$)"
);
static_re!(
    numeric_range_re,
    r"(\d+(?:\.\d+)?)\s*[–—]\s*(\d+(?:\.\d+)?)([^0-9A-Za-z]|$)"
);
static_re!(
    degree_unit_re,
    r"(\d+(?:\.\d+)?)\s*°\s*([CFcf])([^A-Za-z]|$)"
);
static_re!(bare_degree_re, r"°([CFcf])([^A-Za-z]|$)");
static_re!(currency_us_re, r"US\$(\d+(?:\.\d+)?)");
static_re!(currency_sym_re, r"([$€£])(\d+(?:\.\d+)?)");
static_re!(currency_code_pre_re, r"\b(USD|EUR|GBP)(\d+(?:\.\d+)?)");
static_re!(currency_code_post_re, r"(\d+(?:\.\d+)?)\b(USD|EUR|GBP)");
static_re!(percent_re, r"(\d+(?:\.\d+)?)%");
static_re!(rate_re, r"(\d+(?:\.\d+)?)/([A-Za-z]{2,})");
static_re!(
    metric_re,
    r"(\d+(?:\.\d+)?)\s*(km/h|m/s|km|cm|mm|kg|mg|mL|kHz|MHz|GHz|Hz|KB|MB|GB|TB|m|g|L)([^A-Za-z]|$)"
);
static_re!(minus_digit_re, "−(\\d)");
static_re!(standalone_amp_re, r"(^|\s)&(\s|$)");

/// Clean `text` into a speakable one-line script.
///
/// Returns an empty string for an empty script. No max-length
/// truncation happens here; chunking owns length (S10b).
pub fn prepare_spoken_text(text: &str) -> String {
    if text.trim().is_empty() {
        return String::new();
    }
    let no_think = remove_think_blocks(text);
    let no_verifier = truncate_verifier_footer(&no_think);
    let no_fence = remove_fenced_code(no_verifier);

    let mut parts: Vec<String> = Vec::new();
    for line in no_fence.lines() {
        let (heading, rest) = strip_line_markers(line);
        if rest.trim().is_empty() {
            continue;
        }
        let inline = strip_inline(&rest);
        let expanded = expand_line(&inline);
        let collapsed = collapsed_spaces(&expanded);
        if collapsed.is_empty() {
            continue;
        }
        parts.push(close_line_pause(&collapsed, heading));
    }
    let joined = parts.join(" ");
    let joined = collapsed_spaces(&joined);
    close_final_pause(&joined)
}

fn remove_think_blocks(text: &str) -> String {
    think_re().replace_all(text, "").into_owned()
}

/// Cut the text at the first verifier footer line (plus every
/// continuation bullet after it, which the cut also drops).
fn truncate_verifier_footer(text: &str) -> &str {
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let body = trimmed.trim_start_matches(['✓', '✔', '✅']).trim_start();
        if body
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("verifier"))
        {
            return &text[..offset];
        }
        offset += line.len();
    }
    text
}

fn remove_fenced_code(text: &str) -> String {
    let text = fence_backtick_re().replace_all(text, "\n");
    fence_tilde_re().replace_all(&text, "\n").into_owned()
}

/// Strip one line's block markers. Returns `(is_heading, rest)`.
fn strip_line_markers(line: &str) -> (bool, String) {
    let mut rest = line.trim_start();
    // Blockquotes may nest.
    while let Some(stripped) = rest.strip_prefix('>') {
        rest = stripped.strip_prefix(' ').unwrap_or(stripped);
        rest = rest.trim_start();
    }
    if is_horizontal_rule(rest) {
        return (false, String::new());
    }
    let heading = {
        let hashes = rest.chars().take_while(|c| *c == '#').count();
        (1..=6).contains(&hashes)
            && rest[hashes..]
                .chars()
                .next()
                .is_none_or(|c| c.is_whitespace())
    };
    if heading {
        let title = rest.trim_start_matches('#').trim_start();
        return (true, strip_list_marker(title).to_string());
    }
    (false, strip_list_marker(rest).to_string())
}

fn is_horizontal_rule(rest: &str) -> bool {
    let compact: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
    compact.len() >= 3
        && (compact.bytes().all(|b| b == b'-')
            || compact.bytes().all(|b| b == b'*')
            || compact.bytes().all(|b| b == b'_'))
}

fn strip_list_marker(rest: &str) -> &str {
    for marker in ["- ", "* ", "+ "] {
        if let Some(stripped) = rest.strip_prefix(marker) {
            return stripped;
        }
    }
    let digits: usize = rest.chars().take_while(|c| c.is_ascii_digit()).count();
    if digits > 0 {
        let after = &rest[digits..];
        for marker in [". ", ") "] {
            if let Some(stripped) = after.strip_prefix(marker) {
                return stripped;
            }
        }
    }
    rest
}

fn collapsed_spaces(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Line pause rules: headings close with a comma, ordinary lines
/// close with a period unless they already end in terminal
/// punctuation or a comma pause. A trailing `:`/`;` becomes `.`.
fn close_line_pause(line: &str, heading: bool) -> String {
    let last = line.chars().next_back();
    match last {
        Some('.' | '!' | '?') => line.to_string(),
        Some(',') => line.to_string(),
        Some(':') | Some(';') => {
            let mut closed = line[..line.len() - 1].to_string();
            closed.push(if heading { ',' } else { '.' });
            closed
        }
        _ => {
            let mut closed = line.to_string();
            closed.push(if heading { ',' } else { '.' });
            closed
        }
    }
}

fn close_final_pause(text: &str) -> String {
    match text.chars().next_back() {
        Some(',') | Some(';') | Some(':') => {
            let mut closed = text[..text.len() - 1].to_string();
            closed.push('.');
            closed
        }
        _ => text.to_string(),
    }
}

fn strip_inline(line: &str) -> String {
    let step = image_md_re().replace_all(line, "$1");
    let step = image_ref_re().replace_all(&step, "$1");
    let step = link_md_re().replace_all(&step, "$1");
    let step = link_ref_re().replace_all(&step, "$1");
    let step = autolink_re().replace_all(&step, "");
    let step = html_tag_re().replace_all(&step, "");
    let step = remove_token_keep_punctuation(&step, media_re());
    let step = remove_token_keep_punctuation(&step, bare_url_re());
    let step = unescape_entities(&step);
    let step = inline_code2_re().replace_all(&step, "$1");
    let step = inline_code1_re().replace_all(&step, "$1");
    strip_emphasis(&step)
}

/// Remove each regex match but keep punctuation that trailed the
/// token (a sentence period after `MEDIA:/tmp/a.wav.` survives).
fn remove_token_keep_punctuation(text: &str, pattern: &Regex) -> String {
    pattern
        .replace_all(text, |caps: &regex::Captures<'_>| {
            let whole = caps.get(0).map_or("", |m| m.as_str());
            let keep_from = whole
                .char_indices()
                .rev()
                .take_while(|(_, c)| is_trailing_punctuation(*c))
                .last()
                .map_or(whole.len(), |(index, _)| index);
            whole[keep_from..].to_string()
        })
        .into_owned()
}

fn is_trailing_punctuation(c: char) -> bool {
    matches!(
        c,
        '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '"' | '\'' | '’' | '”' | '»'
    )
}

fn unescape_entities(text: &str) -> String {
    let step = entity_dec_re().replace_all(text, |caps: &regex::Captures<'_>| {
        decode_char_ref(
            caps.get(1).map_or("", |m| m.as_str()),
            10,
            caps.get(0).map_or("", |m| m.as_str()),
        )
    });
    let step = entity_hex_re().replace_all(&step, |caps: &regex::Captures<'_>| {
        decode_char_ref(
            caps.get(1).map_or("", |m| m.as_str()),
            16,
            caps.get(0).map_or("", |m| m.as_str()),
        )
    });
    entity_named_re()
        .replace_all(&step, |caps: &regex::Captures<'_>| {
            let name = caps.get(1).map_or("", |m| m.as_str());
            let decoded = match name {
                "amp" => "&",
                "lt" => "<",
                "gt" => ">",
                "quot" => "\"",
                "apos" => "'",
                "nbsp" => " ",
                _ => return caps.get(0).map_or("", |m| m.as_str()).to_string(),
            };
            decoded.to_string()
        })
        .into_owned()
}

fn decode_char_ref(digits: &str, radix: u32, original: &str) -> String {
    u32::from_str_radix(digits, radix)
        .ok()
        .and_then(char::from_u32)
        .map_or_else(|| original.to_string(), |c| c.to_string())
}

/// Remove emphasis markers, keeping the emphasized text. Rust regex
/// has no backreferences, so `**x**`/`__x__`/`~~x~~` pairings and
/// single `*`/`_` emphasis are matched by a bounded scan. Single
/// `_` only counts at word edges so snake_case words survive.
fn strip_emphasis(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut index = 0usize;
    while index < chars.len() {
        let pair: Option<(char, char)> = if index + 1 < chars.len() {
            match (chars[index], chars[index + 1]) {
                ('*', '*') => Some(('*', '*')),
                ('_', '_') => Some(('_', '_')),
                ('~', '~') => Some(('~', '~')),
                _ => None,
            }
        } else {
            None
        };
        if let Some((marker, _)) = pair {
            match find_double(&chars, index + 2, marker) {
                Some(end) => {
                    out.extend_from_slice(&chars[index + 2..end]);
                    index = end + 2;
                }
                None => index += 2,
            }
            continue;
        }
        let c = chars[index];
        if c == '*' {
            match find_single(&chars, index + 1, '*') {
                Some(end) if valid_emphasis_body(&chars[index + 1..end]) => {
                    out.extend_from_slice(&chars[index + 1..end]);
                    index = end + 1;
                }
                // Keep a lone `*` so the operator pass can speak
                // `2 * 3` as "2 times 3".
                _ => {
                    out.push(c);
                    index += 1;
                }
            }
            continue;
        }
        if c == '_' && at_word_edge_open(&out) {
            match find_single(&chars, index + 1, '_') {
                Some(end)
                    if valid_emphasis_body(&chars[index + 1..end])
                        && at_word_edge_close(&chars, end + 1) =>
                {
                    out.extend_from_slice(&chars[index + 1..end]);
                    index = end + 1;
                }
                _ => {
                    out.push(c);
                    index += 1;
                }
            }
            continue;
        }
        out.push(c);
        index += 1;
    }
    out.into_iter().collect()
}

fn find_double(chars: &[char], from: usize, marker: char) -> Option<usize> {
    let mut index = from;
    while index + 1 < chars.len() {
        if chars[index] == marker && chars[index + 1] == marker {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn find_single(chars: &[char], from: usize, marker: char) -> Option<usize> {
    (from..chars.len()).find(|&index| chars[index] == marker)
}

fn valid_emphasis_body(body: &[char]) -> bool {
    !body.is_empty()
        && !body.first().is_some_and(|c| c.is_whitespace())
        && !body.last().is_some_and(|c| c.is_whitespace())
}

fn at_word_edge_open(out: &[char]) -> bool {
    out.last()
        .is_none_or(|c| c.is_whitespace() || !c.is_alphanumeric())
}

fn at_word_edge_close(chars: &[char], after: usize) -> bool {
    chars
        .get(after)
        .is_none_or(|c| c.is_whitespace() || !c.is_alphanumeric())
}

/// Expand symbols and units to spoken words, strip emoji, and drop
/// dense identifier runs. Email tokens keep their `@` form: any
/// expansion whose match falls inside an email token is skipped.
fn expand_line(line: &str) -> String {
    let step = expand_operators(line);
    let step = expand_degrees(&step);
    let step = expand_currency(&step);
    let step = percent_re().replace_all(&step, "$1 percent");
    let step = expand_metric(&step);
    let step = expand_rates(&step);
    let step = strip_emoji(&step);
    remove_dense_tokens(&step)
}

fn expand_operators(line: &str) -> String {
    let step = line.replace('×', " times ");
    let step = step.replace('÷', " divided by ");
    let step = step.replace('±', " plus or minus ");
    let step = step.replace('…', "...");
    let step = minus_digit_re().replace_all(&step, "minus $1");
    let step = step.replace('−', "-");
    let step = step.replace('*', " * ");
    let step = standalone_multiply(&step);
    let step = standalone_amp_re().replace_all(&step, "${1}and${2}");
    step.replace('—', ", ")
}

fn standalone_multiply(line: &str) -> String {
    line.split_whitespace()
        .map(|token| if token == "*" { "times" } else { token })
        .collect::<Vec<_>>()
        .join(" ")
}

fn expand_degrees(line: &str) -> String {
    let step = degree_range_re().replace_all(line, |caps: &regex::Captures<'_>| {
        let from = caps.get(1).map_or("", |m| m.as_str());
        let to = caps.get(2).map_or("", |m| m.as_str());
        let unit = caps.get(3).map_or("", |m| m.as_str());
        let tail = caps.get(4).map_or("", |m| m.as_str());
        format!("{from} to {to} degrees {}{tail}", degree_word(unit))
    });
    let step = numeric_range_re().replace_all(&step, |caps: &regex::Captures<'_>| {
        let from = caps.get(1).map_or("", |m| m.as_str());
        let to = caps.get(2).map_or("", |m| m.as_str());
        let tail = caps.get(3).map_or("", |m| m.as_str());
        // Keep ISO-like year ranges (`2026–09`) untouched.
        if from.len() == 4 && from.bytes().all(|b| b.is_ascii_digit()) && to.len() <= 2 {
            return caps.get(0).map_or("", |m| m.as_str()).to_string();
        }
        format!("{from} to {to}{tail}")
    });
    let step = degree_unit_re().replace_all(&step, |caps: &regex::Captures<'_>| {
        let value = caps.get(1).map_or("", |m| m.as_str());
        let unit = caps.get(2).map_or("", |m| m.as_str());
        let tail = caps.get(3).map_or("", |m| m.as_str());
        format!("{value} degrees {}{tail}", degree_word(unit))
    });
    let step = bare_degree_re().replace_all(&step, |caps: &regex::Captures<'_>| {
        let unit = caps.get(1).map_or("", |m| m.as_str());
        let tail = caps.get(2).map_or("", |m| m.as_str());
        format!("degrees {}{tail}", degree_word(unit))
    });
    step.replace('°', " degrees").replace('–', "-")
}

fn degree_word(unit: &str) -> &'static str {
    match unit {
        "F" | "f" => "Fahrenheit",
        _ => "Celsius",
    }
}

fn expand_currency(line: &str) -> String {
    let step = currency_us_re().replace_all(line, "$1 US dollars");
    let step = currency_code_pre_re().replace_all(&step, |caps: &regex::Captures<'_>| {
        let code = caps.get(1).map_or("", |m| m.as_str());
        let amount = caps.get(2).map_or("", |m| m.as_str());
        format!("{amount} {}", currency_word(code))
    });
    let step = currency_code_post_re().replace_all(&step, |caps: &regex::Captures<'_>| {
        let amount = caps.get(1).map_or("", |m| m.as_str());
        let code = caps.get(2).map_or("", |m| m.as_str());
        format!("{amount} {}", currency_word(code))
    });
    currency_sym_re()
        .replace_all(&step, |caps: &regex::Captures<'_>| {
            let symbol = caps.get(1).map_or("", |m| m.as_str());
            let amount = caps.get(2).map_or("", |m| m.as_str());
            let word = match symbol {
                "€" => "euros",
                "£" => "pounds",
                _ => "dollars",
            };
            format!("{amount} {word}")
        })
        .into_owned()
}

fn currency_word(code: &str) -> &'static str {
    match code {
        "EUR" => "euros",
        "GBP" => "pounds",
        _ => "US dollars",
    }
}

fn expand_metric(line: &str) -> String {
    metric_re()
        .replace_all(line, |caps: &regex::Captures<'_>| {
            let whole = caps.get(0);
            if let Some(m) = whole
                && token_has_at(line, m.start(), m.end())
            {
                return m.as_str().to_string();
            }
            let value = caps.get(1).map_or("", |m| m.as_str());
            let unit = caps.get(2).map_or("", |m| m.as_str());
            let tail = caps.get(3).map_or("", |m| m.as_str());
            format!("{value} {}{tail}", metric_word(unit))
        })
        .into_owned()
}

fn expand_rates(line: &str) -> String {
    rate_re()
        .replace_all(line, |caps: &regex::Captures<'_>| {
            let whole = caps.get(0);
            if let Some(m) = whole
                && token_has_at(line, m.start(), m.end())
            {
                return m.as_str().to_string();
            }
            let value = caps.get(1).map_or("", |m| m.as_str());
            let unit = caps.get(2).map_or("", |m| m.as_str());
            format!("{value} per {unit}")
        })
        .into_owned()
}

/// Whether the whitespace token covering `start..end` is an email.
fn token_has_at(text: &str, start: usize, end: usize) -> bool {
    let token_start = text[..start]
        .rfind(|c: char| c.is_whitespace())
        .map_or(0, |i| i + 1);
    let token_end = text[end..]
        .find(|c: char| c.is_whitespace())
        .map_or(text.len(), |i| end + i);
    text[token_start..token_end].contains('@')
}

fn metric_word(unit: &str) -> &'static str {
    match unit {
        "km/h" => "kilometers per hour",
        "m/s" => "meters per second",
        "km" => "kilometers",
        "cm" => "centimeters",
        "mm" => "millimeters",
        "kg" => "kilograms",
        "mg" => "milligrams",
        "mL" => "milliliters",
        "kHz" => "kilohertz",
        "MHz" => "megahertz",
        "GHz" => "gigahertz",
        "Hz" => "hertz",
        "KB" => "kilobytes",
        "MB" => "megabytes",
        "GB" => "gigabytes",
        "TB" => "terabytes",
        "g" => "grams",
        "L" => "liters",
        _ => "meters",
    }
}

fn strip_emoji(text: &str) -> String {
    text.chars().filter(|c| !is_emoji_char(*c)).collect()
}

fn is_emoji_char(c: char) -> bool {
    let cp = c as u32;
    (0x1F000..=0x1FAFF).contains(&cp)
        || (0x2600..=0x27BF).contains(&cp)
        || (0x2300..=0x23FF).contains(&cp)
        || (0x2B00..=0x2BFF).contains(&cp)
        || cp == 0xFE0F
        || cp == 0x200D
        || cp == 0x20E3
}

fn remove_dense_tokens(text: &str) -> String {
    text.split_whitespace()
        .map(|token| {
            let (prefix, core, suffix) = split_token_punctuation(token);
            if is_dense_identifier(core) {
                format!("{prefix}{suffix}")
            } else {
                token.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn split_token_punctuation(token: &str) -> (&str, &str, &str) {
    let leading = token
        .char_indices()
        .take_while(|(_, c)| {
            matches!(
                c,
                '(' | '[' | '{' | '"' | '\'' | '«' | '“' | '‘' | '#' | '>'
            )
        })
        .last()
        .map_or(0, |(i, c)| i + c.len_utf8());
    let rest = &token[leading..];
    let trailing = rest
        .char_indices()
        .rev()
        .take_while(|(_, c)| {
            matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '’' | '”' | '»'
            )
        })
        .last()
        .map_or(rest.len(), |(i, _)| i);
    (&token[..leading], &rest[..trailing], &rest[trailing..])
}

/// Whether a token core is a machine identifier a listener cannot
/// use: file paths, UUIDs, and long digit/underscore-mixed runs.
/// Emails, ISO dates, slash dates, and short codes (`COVID-19`)
/// are ordinary prose and survive.
fn is_dense_identifier(core: &str) -> bool {
    if core.is_empty() || core.contains('@') {
        return false;
    }
    if is_iso_date(core) || is_slash_date(core) {
        return false;
    }
    if core.starts_with('/') || core.contains("://") {
        return true;
    }
    if core.contains('\\')
        && core
            .rsplit(['/', '\\'])
            .next()
            .is_some_and(|last| last.contains('.'))
    {
        return true;
    }
    if core.contains('/')
        && core
            .rsplit('/')
            .next()
            .is_some_and(|last| last.contains('.'))
    {
        return true;
    }
    if is_uuid(core) {
        return true;
    }
    if core.len() < DENSE_ID_MIN_LEN {
        return false;
    }
    if core.len() >= DENSE_RUN_MIN_LEN && core.bytes().all(|b| b.is_ascii_hexdigit()) {
        return true;
    }
    let digits = core.bytes().filter(|b| b.is_ascii_digit()).count();
    let underscores = core.bytes().filter(|b| *b == b'_').count();
    let dashes = core.bytes().filter(|b| *b == b'-').count();
    let letters = core.bytes().filter(|b| b.is_ascii_alphabetic()).count();
    letters > 0
        && core
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        && (digits >= 2 || underscores >= 2 || dashes >= 3)
}

fn is_iso_date(core: &str) -> bool {
    let bytes = core.as_bytes();
    bytes.len() >= 10
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && bytes[4] == b'-'
        && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        && bytes[7] == b'-'
        && bytes[8..10].iter().all(|b| b.is_ascii_digit())
}

fn is_slash_date(core: &str) -> bool {
    !core.contains('.')
        && core.bytes().all(|b| b.is_ascii_digit() || b == b'/')
        && core.matches('/').count() == 2
        && core.len() >= 6
}

fn is_uuid(core: &str) -> bool {
    core.len() == 36
        && matches!(core.as_bytes()[8], b'-')
        && matches!(core.as_bytes()[13], b'-')
        && matches!(core.as_bytes()[18], b'-')
        && matches!(core.as_bytes()[23], b'-')
        && core.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
}

#[cfg(test)]
mod tests {
    use super::prepare_spoken_text;

    #[test]
    fn speech_text_excludes_thinking_links_and_verifier() {
        let input = "# Big Title\n\nSee [the guide](https://example.com/guide) now.\n\n```python\nsecret_code()\n```\n\n<think>secret reasoning</think>\n\nMEDIA:/tmp/a.wav\n\n✓ Verifier: passed\n- checked links\n- checked tone";
        let out = prepare_spoken_text(input);
        assert!(out.contains("Big Title"), "title kept: {out:?}");
        assert!(out.contains("the guide"), "link label kept: {out:?}");
        assert!(!out.contains("secret"), "think/code dropped: {out:?}");
        assert!(!out.contains("example.com"), "link target dropped: {out:?}");
        assert!(!out.contains("MEDIA"), "media token dropped: {out:?}");
        assert!(!out.contains("/tmp/a.wav"), "media path dropped: {out:?}");
        assert!(
            !out.contains("Verifier"),
            "verifier footer dropped: {out:?}"
        );
        assert!(
            !out.contains("checked"),
            "verifier bullets dropped: {out:?}"
        );

        let unterminated = prepare_spoken_text("Visible start <think>hidden tail");
        assert!(unterminated.contains("Visible start"), "{unterminated:?}");
        assert!(!unterminated.contains("hidden"), "{unterminated:?}");
    }

    #[test]
    fn speech_text_speaks_units_but_keeps_normal_identifiers() {
        let input = "11–17°C, 5/month, US$50, 25%, COVID-19, 2026-09-28, /tmp/a.wav";
        let out = prepare_spoken_text(input);
        assert_eq!(
            out,
            "11 to 17 degrees Celsius, 5 per month, 50 US dollars, 25 percent, COVID-19, 2026-09-28."
        );
        assert!(!out.contains("/tmp/a.wav"), "path dropped: {out:?}");
    }

    #[test]
    fn speech_text_closes_paragraph_pauses() {
        let out = prepare_spoken_text("# Weather\n\nSunny\nRain later:");
        assert_eq!(out, "Weather, Sunny. Rain later.");
    }
}
