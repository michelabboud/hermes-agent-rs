//! Spoken-text cleanup for TTS (plan 07 S10).
//!
//! `prepare_spoken_text` turns model-written markdown into a plain
//! one-line script a speech engine can read aloud: think blocks and
//! the verifier footer are dropped, markdown is flattened to its
//! visible labels, MEDIA tokens and bare URLs are removed, symbols
//! and units are expanded to words, emoji and dense identifier runs
//! are removed, and line breaks become spoken pauses. S10b adds the
//! per-provider text caps (`tts_text_limit`) and the Unicode-safe
//! chunking (`split_tts_text`) that packs a script under a cap.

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

/// Input-character cap used when nothing recognises the provider
/// (Python `FALLBACK_MAX_TEXT_LENGTH`).
const FALLBACK_TTS_MAX_TEXT_LENGTH: usize = 4000;
/// Default cap for a configured command TTS provider
/// (Python `DEFAULT_COMMAND_TTS_MAX_TEXT_LENGTH`).
const DEFAULT_COMMAND_TTS_MAX_TEXT_LENGTH: usize = 5000;
/// ElevenLabs model id used when none is configured
/// (Python `DEFAULT_ELEVENLABS_MODEL_ID`).
const DEFAULT_ELEVENLABS_MODEL_ID: &str = "eleven_multilingual_v2";

type JsonMap<'a> = &'a serde_json::Map<String, serde_json::Value>;

/// Resolve the input-character cap for `provider` from the `tts`
/// config section (for example
/// `{"elevenlabs": {"model_id": "eleven_flash_v2_5"}}`).
///
/// Order (Python `_resolve_max_text_length`): a positive
/// `tts.<provider>.max_text_length`, the ElevenLabs model table,
/// the built-in provider table, a configured command provider's
/// own `max_text_length` or its 5000 default, else 4000.
/// Booleans, floats, strings, zero and negatives never override.
pub fn tts_text_limit(provider: &str, tts: &serde_json::Value) -> usize {
    let key = provider.trim().to_lowercase();
    if key.is_empty() {
        return FALLBACK_TTS_MAX_TEXT_LENGTH;
    }
    let empty = serde_json::Map::new();
    let tts_map = tts.as_object().unwrap_or(&empty);
    let provider_section = tts_object(tts_map.get(&key));
    if let Some(override_) =
        provider_section.and_then(|section| positive_tts_int(section.get("max_text_length")))
    {
        return override_;
    }
    if key == "elevenlabs" {
        let model_id = match provider_section.and_then(|section| section.get("model_id")) {
            Some(serde_json::Value::String(model)) if !model.is_empty() => model.trim(),
            _ => DEFAULT_ELEVENLABS_MODEL_ID,
        };
        if let Some(limit) = elevenlabs_model_text_limit(model_id) {
            return limit;
        }
    }
    if let Some(limit) = builtin_tts_text_limit(&key) {
        return limit;
    }
    if !is_builtin_tts_provider(&key)
        && let Some(named) = named_tts_provider_config(tts_map, &key)
        && is_command_tts_config(named)
    {
        return positive_tts_int(named.get("max_text_length"))
            .unwrap_or(DEFAULT_COMMAND_TTS_MAX_TEXT_LENGTH);
    }
    FALLBACK_TTS_MAX_TEXT_LENGTH
}

/// Split `text` into ordered chunks of at most `max_chars` Unicode
/// scalars (Python `_split_text_for_tts`): whitespace is normalized
/// to single spaces, text is split after sentence punctuation
/// (`. ! ? ; : ,`) followed by a space, oversized sentences are
/// split on spaces, and oversized words on scalar boundaries.
/// Pieces pack greedily in order; no non-whitespace character is
/// dropped and no chunk is empty. A zero `max_chars` maps to 4000.
pub fn split_tts_text(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = if max_chars == 0 {
        FALLBACK_TTS_MAX_TEXT_LENGTH
    } else {
        max_chars
    };
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return Vec::new();
    }
    if normalized.chars().count() <= max_chars {
        return vec![normalized];
    }
    let mut expanded: Vec<String> = Vec::new();
    for sentence in split_tts_sentences(&normalized) {
        if sentence.chars().count() <= max_chars {
            expanded.push(sentence);
        } else {
            expanded.extend(split_oversized_sentence(&sentence, max_chars));
        }
    }
    pack_tts_pieces(&expanded, max_chars, false)
}

/// Built-in per-provider input-character caps (Python
/// `PROVIDER_MAX_TEXT_LENGTH`).
fn builtin_tts_text_limit(provider: &str) -> Option<usize> {
    match provider {
        "edge" => Some(5000),
        "openai" => Some(4096),
        "xai" => Some(15000),
        "minimax" => Some(10000),
        "mistral" => Some(4000),
        "gemini" => Some(32000),
        "elevenlabs" => Some(10000),
        "neutts" => Some(2000),
        "kittentts" => Some(2000),
        "piper" => Some(5000),
        _ => None,
    }
}

/// ElevenLabs per-model caps (Python
/// `ELEVENLABS_MODEL_MAX_TEXT_LENGTH`).
fn elevenlabs_model_text_limit(model_id: &str) -> Option<usize> {
    match model_id {
        "eleven_v3" | "eleven_ttv_v3" => Some(5000),
        "eleven_multilingual_v1"
        | "eleven_multilingual_v2"
        | "eleven_english_sts_v1"
        | "eleven_english_sts_v2" => Some(10000),
        "eleven_flash_v2" => Some(30000),
        "eleven_flash_v2_5" => Some(40000),
        _ => None,
    }
}

/// Whether `provider` is a built-in name, which a command block
/// can never shadow (Python `BUILTIN_TTS_PROVIDERS`).
fn is_builtin_tts_provider(provider: &str) -> bool {
    matches!(
        provider,
        "edge"
            | "elevenlabs"
            | "openai"
            | "minimax"
            | "xai"
            | "mistral"
            | "gemini"
            | "neutts"
            | "kittentts"
            | "piper"
            | "deepinfra"
    )
}

/// `value` when it is a positive integer, else `None`
/// (Python `_positive_int`).
fn positive_tts_int(value: Option<&serde_json::Value>) -> Option<usize> {
    let number = value?.as_number()?;
    if number.is_f64() {
        return None;
    }
    number
        .as_u64()
        .filter(|limit| *limit > 0)
        .and_then(|limit| usize::try_from(limit).ok())
}

/// The object stored at an optional JSON value, when it is one.
fn tts_object(value: Option<&serde_json::Value>) -> Option<JsonMap<'_>> {
    value.and_then(serde_json::Value::as_object)
}

/// The named-provider config for `provider` (Python
/// `_named_provider_config`): `tts.providers.<provider>` when it is
/// an object, else `tts.<provider>` for non-built-in names only.
fn named_tts_provider_config<'a>(tts: JsonMap<'a>, provider: &str) -> Option<JsonMap<'a>> {
    if let Some(named) =
        tts_object(tts.get("providers")).and_then(|providers| tts_object(providers.get(provider)))
    {
        return Some(named);
    }
    if is_builtin_tts_provider(provider) {
        None
    } else {
        tts_object(tts.get(provider))
    }
}

/// Whether `section` declares a command-type provider (Python
/// `_is_command_provider_config`): its `type` is absent, blank or
/// `command`, and its `command` is a nonblank string.
fn is_command_tts_config(section: JsonMap<'_>) -> bool {
    let type_ok = match section.get("type") {
        Some(value) if json_truthy(value) => match value {
            serde_json::Value::String(declared) => {
                let declared = declared.trim().to_lowercase();
                declared.is_empty() || declared == "command"
            }
            _ => false,
        },
        _ => true,
    };
    let command_ok = section
        .get("command")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|command| !command.trim().is_empty());
    type_ok && command_ok
}

/// Python truthiness for a JSON value.
fn json_truthy(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(boolean) => *boolean,
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        serde_json::Value::String(string) => !string.is_empty(),
        serde_json::Value::Array(array) => !array.is_empty(),
        serde_json::Value::Object(object) => !object.is_empty(),
    }
}

/// Split after sentence punctuation followed by a space (Python
/// `re.split(r"(?<=[.!?;:,])\s+", ...)` on normalized text, where
/// whitespace is a single space).
fn split_tts_sentences(normalized: &str) -> Vec<String> {
    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();
    for c in normalized.chars() {
        if c == ' ' && current.ends_with(['.', '!', '?', ';', ':', ',']) {
            sentences.push(std::mem::take(&mut current));
            continue;
        }
        current.push(c);
    }
    if !current.is_empty() {
        sentences.push(current);
    }
    sentences
}

/// Split one over-limit sentence on word boundaries, then hard
/// scalar boundaries (Python `_split_oversized_sentence`).
fn split_oversized_sentence(sentence: &str, max_chars: usize) -> Vec<String> {
    let words: Vec<String> = sentence.split_whitespace().map(str::to_string).collect();
    pack_tts_pieces(&words, max_chars, true)
}

/// Greedily join pieces with single spaces, starting a new chunk
/// past `max_chars` (Python `_pack_under_cap`). With
/// `slice_oversized`, an over-long piece flushes the running chunk
/// and its hard slices are emitted as their own chunks; the tail
/// slice is not merged with following pieces.
fn pack_tts_pieces(pieces: &[String], max_chars: usize, slice_oversized: bool) -> Vec<String> {
    let max_chars = if max_chars == 0 {
        FALLBACK_TTS_MAX_TEXT_LENGTH
    } else {
        max_chars
    };
    let mut chunks: Vec<String> = Vec::new();
    let mut current = String::new();
    for piece in pieces {
        if piece.is_empty() {
            continue;
        }
        if slice_oversized && piece.chars().count() > max_chars {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
            }
            let scalars: Vec<char> = piece.chars().collect();
            for slice in scalars.chunks(max_chars) {
                chunks.push(slice.iter().collect());
            }
            continue;
        }
        let candidate = if current.is_empty() {
            piece.clone()
        } else {
            format!("{current} {piece}")
        };
        if !current.is_empty() && candidate.chars().count() > max_chars {
            chunks.push(std::mem::take(&mut current));
            current = piece.clone();
        } else {
            current = candidate;
        }
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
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
    use serde_json::json;

    use super::{prepare_spoken_text, split_tts_text, tts_text_limit};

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

    #[test]
    fn tts_caps_follow_provider_model_and_override() {
        // Flash 2.5 model cap, with no override present.
        let flash = json!({"elevenlabs": {"model_id": "eleven_flash_v2_5"}});
        assert_eq!(tts_text_limit("elevenlabs", &flash), 40000);
        // A zero override is bad and falls through to the model cap.
        let zero_override = json!({
            "elevenlabs": {"model_id": "eleven_flash_v2_5", "max_text_length": 0}
        });
        assert_eq!(tts_text_limit("elevenlabs", &zero_override), 40000);
        // A boolean override never applies.
        let bool_override = json!({
            "elevenlabs": {"model_id": "eleven_flash_v2_5", "max_text_length": true}
        });
        assert_eq!(tts_text_limit("elevenlabs", &bool_override), 40000);
        // A positive override wins over the model cap.
        let override_100 = json!({
            "elevenlabs": {"model_id": "eleven_flash_v2_5", "max_text_length": 100}
        });
        assert_eq!(tts_text_limit("elevenlabs", &override_100), 100);
        assert_eq!(
            tts_text_limit("openai", &json!({"openai": {"max_text_length": 100}})),
            100
        );
        // OpenAI built-in cap, also with a missing or non-object section.
        assert_eq!(tts_text_limit("openai", &json!({})), 4096);
        assert_eq!(tts_text_limit("openai", &json!({"openai": {}})), 4096);
        assert_eq!(tts_text_limit("openai", &json!(null)), 4096);
        assert_eq!(
            tts_text_limit("elevenlabs", &json!({"elevenlabs": "nope"})),
            10000
        );
        // Unknown providers fall back to 4000.
        assert_eq!(tts_text_limit("does-not-exist", &json!({})), 4000);
        assert_eq!(tts_text_limit("", &json!({})), 4000);
        // A built-in name with no cap row (deepinfra) also falls back, and
        // a command block cannot shadow a built-in name.
        assert_eq!(
            tts_text_limit(
                "deepinfra",
                &json!({"providers": {"deepinfra": {"command": "say x"}}})
            ),
            4000
        );
        // Provider names are trimmed and lowercased.
        assert_eq!(tts_text_limit(" OpenAI ", &json!({})), 4096);
        // The full built-in cap table.
        for (provider, cap) in [
            ("edge", 5000),
            ("xai", 15000),
            ("minimax", 10000),
            ("mistral", 4000),
            ("gemini", 32000),
            ("elevenlabs", 10000),
            ("neutts", 2000),
            ("kittentts", 2000),
            ("piper", 5000),
        ] {
            assert_eq!(tts_text_limit(provider, &json!({})), cap, "{provider}");
        }
        // The ElevenLabs model table; an unknown model uses the built-in cap.
        for (model, cap) in [
            ("eleven_v3", 5000),
            ("eleven_ttv_v3", 5000),
            ("eleven_multilingual_v1", 10000),
            ("eleven_multilingual_v2", 10000),
            ("eleven_english_sts_v1", 10000),
            ("eleven_english_sts_v2", 10000),
            ("eleven_flash_v2", 30000),
            ("eleven_flash_v2_5", 40000),
            ("eleven_unknown_model", 10000),
        ] {
            let tts = json!({"elevenlabs": {"model_id": model}});
            assert_eq!(tts_text_limit("elevenlabs", &tts), cap, "{model}");
        }
        // Command providers: their own positive override, else the 5000
        // default. A named config without a command is not a command
        // provider and falls back to 4000.
        assert_eq!(
            tts_text_limit(
                "myvoice",
                &json!({"providers": {"myvoice": {"command": "say {text}", "max_text_length": 123}}})
            ),
            123
        );
        assert_eq!(
            tts_text_limit(
                "myvoice",
                &json!({"providers": {"myvoice": {"type": "command", "command": "say {text}"}}})
            ),
            5000
        );
        assert_eq!(
            tts_text_limit(
                "myvoice",
                &json!({"providers": {"myvoice": {"command": "say {text}", "max_text_length": 0}}})
            ),
            5000
        );
        assert_eq!(
            tts_text_limit(
                "myvoice",
                &json!({"providers": {"myvoice": {"command": "say {text}", "type": "plugin"}}})
            ),
            4000
        );
        assert_eq!(
            tts_text_limit(
                "myvoice",
                &json!({"providers": {"myvoice": {"max_text_length": 123}}})
            ),
            4000
        );
        // A direct `tts.<name>` command block also counts for non-built-ins.
        assert_eq!(
            tts_text_limit("myvoice", &json!({"myvoice": {"command": "say {text}"}})),
            5000
        );
    }

    #[test]
    fn tts_chunks_unicode_without_dropped_characters() {
        let input = "Hi. 🐱🐱🐱猫猫 End.";
        let chunks = split_tts_text(input, 4);
        assert_eq!(chunks, vec!["Hi.", "🐱🐱🐱猫", "猫", "End."]);
        for chunk in &chunks {
            assert!(!chunk.is_empty(), "empty chunk in {chunks:?}");
            assert!(
                chunk.chars().count() <= 4,
                "chunk over cap in Unicode scalars: {chunk:?}"
            );
            assert_eq!(
                chunk.trim(),
                chunk,
                "chunk has surrounding whitespace: {chunk:?}"
            );
        }
        let joined: String = chunks.concat();
        let joined_non_ws: String = joined.chars().filter(|c| !c.is_whitespace()).collect();
        let input_non_ws: String = input.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(joined_non_ws, input_non_ws);

        // A zero cap maps to the 4000 fallback.
        assert_eq!(split_tts_text("Hello world.", 0), vec!["Hello world."]);
        // Empty and whitespace-only text produce no chunks (never an
        // empty chunk).
        assert!(split_tts_text("", 4).is_empty());
        assert!(split_tts_text("   ", 4).is_empty());
        // Whitespace before an oversized word (after sentence
        // punctuation) keeps the surrounding text and drops nothing.
        let padded = split_tts_text("  Hi.   abcdefgh  ", 3);
        assert_eq!(padded, vec!["Hi.", "abc", "def", "gh"]);
        assert!(
            padded
                .iter()
                .all(|chunk| !chunk.is_empty() && chunk.chars().count() <= 3),
            "{padded:?}"
        );
        // One oversized word is hard-sliced on scalar boundaries.
        let word = "A".repeat(100);
        let word_chunks = split_tts_text(&word, 30);
        assert_eq!(
            word_chunks
                .iter()
                .map(|c| c.chars().count())
                .collect::<Vec<_>>(),
            vec![30, 30, 30, 10]
        );
        assert_eq!(word_chunks.concat(), word);
        // Sentences pack greedily in order without exceeding the cap.
        let sentences = split_tts_text("First sentence. Second sentence. Third sentence.", 30);
        assert_eq!(
            sentences,
            vec!["First sentence.", "Second sentence.", "Third sentence."]
        );
    }
}
