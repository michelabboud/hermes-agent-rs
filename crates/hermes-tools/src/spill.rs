//! Result budgets and spillover persistence, ported from Python
//! `tools/results.py` (the budget / truncation / storage layers).
//!
//! Three layers, as in Python: (1) per-tool size caps resolved by
//! [`BudgetConfig::resolve_threshold`]; (2) [`maybe_spill`] — a result
//! over its threshold is written byte-verified into the caller-provided
//! spill directory and replaced by a `<persisted-output>` preview +
//! path block, falling back to bounded inline truncation when the
//! write fails; (3) [`enforce_turn_budget`] — largest results spill
//! first until the turn aggregate fits.
//!
//! Wave 2 subset deviations from Python, deliberate:
//! - The spill file holds the result's compact JSON verbatim. Python's
//!   `_pageable_text` additionally unwraps a JSON tool result's longest
//!   string field so `read_file` pagination can page through it; that
//!   rendering rides with the context/compression wave.
//! - Archive retention sweeps, pruned-archive originals and sandbox /
//!   hosted spill targets are absent: this crate writes only to the
//!   injected host spill directory (conventionally
//!   `<profile>/tool-spills`), never to a fixed home of its own.
//! - `budget_for_context_window` cannot read
//!   `tool_budget.mcp_result_size_chars` (config ownership is a sibling
//!   crate); the MCP default is compiled in, as over a `None` context.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::file_read::group_thousands;

/// Python `DEFAULT_RESULT_SIZE_CHARS`.
pub const DEFAULT_RESULT_SIZE_CHARS: usize = 100_000;
/// Python `DEFAULT_TURN_BUDGET_CHARS`.
pub const DEFAULT_TURN_BUDGET_CHARS: usize = 200_000;
/// Python `DEFAULT_PREVIEW_SIZE_CHARS`.
pub const DEFAULT_PREVIEW_SIZE_CHARS: usize = 1_500;
/// Python `DEFAULT_MCP_RESULT_SIZE_CHARS`.
pub const DEFAULT_MCP_RESULT_SIZE_CHARS: usize = 50_000;
/// Python `tool_output.max_bytes` default (terminal capture budget).
pub const DEFAULT_MAX_BYTES: usize = 50_000;
/// Same chars-per-token rule of thumb Python's estimator uses.
pub const CHARS_PER_TOKEN: u64 = 4;

/// Tool name used by [`enforce_turn_budget`] when spilling (Python
/// `_BUDGET_TOOL_NAME`).
pub const BUDGET_TOOL_NAME: &str = "__budget_enforcement__";

const PER_RESULT_WINDOW_FRACTION: f64 = 0.15;
const PER_TURN_WINDOW_FRACTION: f64 = 0.30;
const MIN_RESULT_SIZE_CHARS: usize = 8_000;
const MIN_TURN_BUDGET_CHARS: usize = 16_000;
const MCP_TOOL_PREFIX: &str = "mcp_";

/// Per-result size threshold resolution (Python `BudgetConfig`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetConfig {
    pub default_result_size: usize,
    pub turn_budget: usize,
    pub preview_size: usize,
    pub mcp_result_size: usize,
    pub tool_overrides: HashMap<String, usize>,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            default_result_size: DEFAULT_RESULT_SIZE_CHARS,
            turn_budget: DEFAULT_TURN_BUDGET_CHARS,
            preview_size: DEFAULT_PREVIEW_SIZE_CHARS,
            mcp_result_size: DEFAULT_MCP_RESULT_SIZE_CHARS,
            tool_overrides: HashMap::new(),
        }
    }
}

/// A resolved per-result threshold: finite char budget, or unbounded
/// (Python `float("inf")`, pinned for `read_file`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threshold {
    Finite(usize),
    Infinite,
}

impl BudgetConfig {
    /// Priority: pinned (`read_file` = inf) → explicit override →
    /// `mcp_` prefix → default. Python's registry per-tool rung
    /// (`max_result_size_chars`) has no counterpart yet: Wave 1 specs
    /// carry no such field (deviation noted in the module docs).
    pub fn resolve_threshold(&self, tool_name: &str) -> Threshold {
        if tool_name == "read_file" {
            return Threshold::Infinite;
        }
        if let Some(override_size) = self.tool_overrides.get(tool_name) {
            return Threshold::Finite(*override_size);
        }
        if tool_name.starts_with(MCP_TOOL_PREFIX) {
            return Threshold::Finite(self.mcp_result_size.min(self.default_result_size));
        }
        Threshold::Finite(self.default_result_size)
    }
}

/// [`BudgetConfig`] scaled to a model context window (in tokens),
/// clamped to the defaults as a cap and floored so a usable preview
/// always survives (Python `budget_for_context_window`).
pub fn budget_for_context_window(context_length: Option<u64>) -> BudgetConfig {
    let Some(tokens) = context_length.filter(|n| *n > 0) else {
        return BudgetConfig::default();
    };
    let window_chars = tokens.saturating_mul(CHARS_PER_TOKEN) as f64;
    BudgetConfig {
        default_result_size: ((window_chars * PER_RESULT_WINDOW_FRACTION) as usize)
            .clamp(MIN_RESULT_SIZE_CHARS, DEFAULT_RESULT_SIZE_CHARS),
        turn_budget: ((window_chars * PER_TURN_WINDOW_FRACTION) as usize)
            .clamp(MIN_TURN_BUDGET_CHARS, DEFAULT_TURN_BUDGET_CHARS),
        ..BudgetConfig::default()
    }
}

/// Caller-provided spill configuration: the directory oversized
/// results are written to plus the budgets that decide when. The
/// directory is created on demand; this crate never invents a home.
#[derive(Debug, Clone, PartialEq)]
pub struct SpillConfig {
    pub dir: PathBuf,
    pub budget: BudgetConfig,
}

impl SpillConfig {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            budget: BudgetConfig::default(),
        }
    }

    pub fn with_budget(mut self, budget: BudgetConfig) -> Self {
        self.budget = budget;
        self
    }
}

// --- Truncation (Python `truncate_head_tail` / `generate_preview`) ---

/// Head fraction of a head/tail split (Python `HEAD_RATIO`).
pub const HEAD_RATIO: f64 = 0.4;

/// `(head, tail)` character budgets for `budget` total.
pub fn head_tail_split(budget: usize) -> (usize, usize) {
    let head = (budget as f64 * HEAD_RATIO) as usize;
    (head, budget - head)
}

/// The single truncation notice wording (Python `truncation_notice`).
pub fn truncation_notice(omitted: usize, total: usize, label: &str, unit: &str) -> String {
    format!(
        "\n\n... [{label} TRUNCATED - {} {unit} omitted out of {} total] ...\n\n",
        group_thousands(omitted as u64),
        group_thousands(total as u64)
    )
}

/// `text` unchanged when it fits `max_chars`; otherwise head + notice +
/// tail, with the kept text exactly `max_chars` long (the notice rides
/// on top). Lengths are Unicode scalar counts, as Python `len(str)`.
pub fn truncate_head_tail(text: &str, max_chars: usize, label: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    let (head, tail) = head_tail_split(max_chars);
    let omitted = chars.len() - head - tail;
    let mut out: String = chars[..head].iter().collect();
    out.push_str(&truncation_notice(omitted, chars.len(), label, "chars"));
    out.extend(&chars[chars.len() - tail..]);
    out
}

/// Head preview truncated at the last newline within `max_chars`
/// (Python `generate_preview`); returns `(preview, has_more)`.
pub fn generate_preview(content: &str, max_chars: usize) -> (String, bool) {
    let chars: Vec<char> = content.chars().collect();
    if chars.len() <= max_chars {
        return (content.to_string(), false);
    }
    let last_newline = chars[..max_chars.min(chars.len())]
        .iter()
        .rposition(|c| *c == '\n');
    let take = match last_newline {
        Some(index) if index + 1 > max_chars / 2 => index + 1,
        _ => max_chars,
    };
    (chars[..take].iter().collect(), true)
}

// --- Spill storage (Python `_safe_result_filename` / `_write_to_spillover`
// --- / `_build_persisted_message` / `maybe_persist_tool_result`) ---

/// Outcome of [`maybe_spill`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpillOutcome {
    /// At or under threshold: content unchanged.
    Inline(String),
    /// Written byte-verified to `path`; `message` is the replacement
    /// `<persisted-output>` block.
    Spilled {
        message: String,
        path: PathBuf,
        original_chars: usize,
    },
    /// No write location succeeded: bounded inline truncation message.
    InlineTruncated(String),
}

/// Sanitize a tool-use id into one safe spill filename (Python
/// `_safe_result_filename`): unsafe runs become `_`, the stem is
/// trimmed and capped at 120 chars, and a changed or overlong stem
/// gains a 12-hex-char digest suffix so distinct ids stay distinct.
pub fn safe_result_filename(tool_use_id: &str, ext: &str) -> String {
    let raw = if tool_use_id.is_empty() {
        "tool_result"
    } else {
        tool_use_id
    };
    let mut stem = String::with_capacity(raw.len());
    let mut last_was_unsafe = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
            stem.push(ch);
            last_was_unsafe = false;
        } else if !last_was_unsafe {
            stem.push('_');
            last_was_unsafe = true;
        }
    }
    let stem = stem.trim_matches(['.', '_', '-']);
    let changed = stem != raw;
    let mut stem = stem.to_string();
    if stem.is_empty() {
        stem = "tool_result".to_string();
    }
    if changed || stem.chars().count() > 120 {
        let digest = sha256_hex(raw.as_bytes());
        let mut truncated: Vec<char> = stem.chars().take(120).collect();
        while matches!(truncated.last(), Some('.' | '_' | '-')) {
            truncated.pop();
        }
        stem = if truncated.is_empty() {
            "tool_result".to_string()
        } else {
            truncated.into_iter().collect()
        };
        stem.push('_');
        stem.push_str(&digest[..12]);
    }
    format!("{stem}.{ext}")
}

/// The `<persisted-output>` replacement block (Python
/// `_build_persisted_message`).
pub fn persisted_message(
    preview: &str,
    has_more: bool,
    original_chars: usize,
    path: &Path,
) -> String {
    let size_kb = original_chars as f64 / 1024.0;
    let size_str = if size_kb >= 1024.0 {
        format!("{:.1} MB", size_kb / 1024.0)
    } else {
        format!("{size_kb:.1} KB")
    };
    format!(
        "<persisted-output>\n\
This tool result was too large ({original} characters, {size}).\n\
Full output saved to: {path}\n\
Use the read_file tool with offset and limit to access specific sections of this output.\n\
Recovery: page through the saved file with read_file (offset/limit) — do NOT \
re-request the same data from the remote API; the archive is kept while this \
session's transcript references it. If it is missing, inspect the current \
state before retrying — the call that produced it may already have taken \
effect.\n\n\
Preview (first {preview_len} chars):\n{preview}{more}\n\
</persisted-output>",
        original = group_thousands(original_chars as u64),
        size = size_str,
        path = path.display(),
        preview_len = preview.chars().count(),
        preview = preview,
        more = if has_more { "\n..." } else { "" },
    )
}

/// Spill `content` when it exceeds `tool_name`'s resolved threshold.
/// The write is read back and compared byte-for-byte before success is
/// reported; any failure degrades to the inline truncated form.
pub fn maybe_spill(
    content: &str,
    tool_name: &str,
    tool_use_id: &str,
    config: &SpillConfig,
) -> SpillOutcome {
    let threshold = match config.budget.resolve_threshold(tool_name) {
        Threshold::Infinite => return SpillOutcome::Inline(content.to_string()),
        Threshold::Finite(n) => n,
    };
    maybe_spill_with_threshold(content, tool_use_id, config, threshold)
}

/// [`maybe_spill`] with an explicit threshold (the turn-budget path
/// passes 0, as Python does).
pub fn maybe_spill_with_threshold(
    content: &str,
    tool_use_id: &str,
    config: &SpillConfig,
    threshold: usize,
) -> SpillOutcome {
    if content.chars().count() <= threshold {
        return SpillOutcome::Inline(content.to_string());
    }
    let (preview, has_more) = generate_preview(content, config.budget.preview_size);
    match write_spill_file(content, tool_use_id, &config.dir) {
        Some(path) => SpillOutcome::Spilled {
            message: persisted_message(&preview, has_more, content.chars().count(), &path),
            path,
            original_chars: content.chars().count(),
        },
        None => SpillOutcome::InlineTruncated(format!(
            "{preview}\n\n[Truncated: tool response was {} chars. \
             Full output could not be saved to the spill directory.]",
            group_thousands(content.chars().count() as u64)
        )),
    }
}

/// Write `content` into `dir` under a safe, unused filename and verify
/// it byte-for-byte; `None` on any failure (partial files removed).
fn write_spill_file(content: &str, tool_use_id: &str, dir: &Path) -> Option<PathBuf> {
    let data = content.as_bytes();
    std::fs::create_dir_all(dir).ok()?;
    let filename = safe_result_filename(tool_use_id, "txt");
    let stem = filename.strip_suffix(".txt").unwrap_or(&filename);
    let mut candidate = dir.join(&filename);
    for n in 1..1_000 {
        if !candidate.exists() {
            break;
        }
        candidate = dir.join(format!("{stem}_{n}.txt"));
    }
    if candidate.exists() {
        return None;
    }
    if std::fs::write(&candidate, data).is_err() {
        let _ = std::fs::remove_file(&candidate);
        return None;
    }
    match std::fs::read(&candidate) {
        Ok(read_back) if read_back.as_slice() == data => Some(candidate),
        _ => {
            let _ = std::fs::remove_file(&candidate);
            None
        }
    }
}

/// Apply the spill decision to one dispatch envelope (the executor
/// commit step). Under threshold the envelope is returned untouched.
/// A spilled envelope keeps `is_error` (and any `error` key) and gains
/// `content` (the persisted block), `spill_path` and `original_chars`.
pub fn apply_spill_to_envelope(
    envelope: Value,
    tool_name: &str,
    tool_use_id: &str,
    config: &SpillConfig,
) -> Value {
    let content = serde_json::to_string(&envelope).unwrap_or_default();
    match maybe_spill(&content, tool_name, tool_use_id, config) {
        SpillOutcome::Inline(_) => envelope,
        outcome => replace_envelope_content(envelope, &outcome),
    }
}

/// Swap an envelope's `content` for a spill outcome's message while
/// preserving its error disposition and payload keys.
fn replace_envelope_content(envelope: Value, outcome: &SpillOutcome) -> Value {
    let (message, spill) = match outcome {
        SpillOutcome::Spilled {
            message,
            path,
            original_chars,
        } => (message.clone(), Some((path.clone(), *original_chars))),
        SpillOutcome::InlineTruncated(message) => (message.clone(), None),
        SpillOutcome::Inline(_) => return envelope,
    };
    let Value::Object(mut map) = envelope else {
        return envelope;
    };
    let is_error = map
        .get("is_error")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || map
            .get("error")
            .is_some_and(|e| !e.is_null() && e != &Value::Bool(false));
    map.insert("content".to_string(), Value::String(message));
    map.insert("is_error".to_string(), Value::Bool(is_error));
    if let Some((path, original_chars)) = spill {
        map.insert(
            "spill_path".to_string(),
            Value::String(path.display().to_string()),
        );
        map.insert("original_chars".to_string(), json!(original_chars));
    }
    Value::Object(map)
}

/// Layer 3 (Python `enforce_turn_budget`): while the summed serialized
/// size of `envelopes` exceeds the turn budget, spill the largest
/// not-yet-spilled result first. Sizes are compact-JSON char counts —
/// the text-cost proxy for this crate's Value envelopes.
pub fn enforce_turn_budget(mut envelopes: Vec<Value>, config: &SpillConfig) -> Vec<Value> {
    let text_of = |value: &Value| serde_json::to_string(value).unwrap_or_default();
    let sizes: Vec<usize> = envelopes
        .iter()
        .map(|v| text_of(v).chars().count())
        .collect();
    let mut total: usize = sizes.iter().sum();
    if total <= config.budget.turn_budget {
        return envelopes;
    }
    let mut candidates: Vec<(usize, usize)> = envelopes
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            let spilled = value
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("<persisted-output>"));
            (!spilled).then_some((index, sizes[index]))
        })
        .collect();
    candidates.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (index, size) in candidates {
        if total <= config.budget.turn_budget {
            break;
        }
        let text = text_of(&envelopes[index]);
        let outcome = maybe_spill_with_threshold(&text, &format!("budget_{index}"), config, 0);
        if outcome != SpillOutcome::Inline(text.clone()) {
            let replaced = replace_envelope_content(envelopes[index].clone(), &outcome);
            let replaced_size = text_of(&replaced).chars().count();
            total -= size.saturating_sub(replaced_size);
            envelopes[index] = replaced;
        }
    }
    envelopes
}

// --- SHA-256 (hand-rolled; only filename digests need it) ---

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Lowercase hex SHA-256 digest (FIPS 180-4), hand-rolled so the crate
/// needs no hash dependency for spill filename disambiguation.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
        );
        for i in 0..64 {
            let big_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(big_s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let big_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = big_s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
    let mut out = String::with_capacity(64);
    for word in state {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56-byte FIPS vector: exercises the two-block padding edge.
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn safe_filenames() {
        assert_eq!(safe_result_filename("call_123", "txt"), "call_123.txt");
        let changed = safe_result_filename("a b/c:d", "txt");
        assert!(changed.starts_with("a_b_c_d_"), "{changed}");
        assert!(changed.ends_with(".txt"));
        assert_eq!(safe_result_filename("", "txt"), "tool_result.txt");
        let long = safe_result_filename(&"x".repeat(200), "txt");
        assert_eq!(long.chars().count(), 120 + 1 + 12 + 4);
    }

    #[test]
    fn head_tail_keeps_exact_budget() {
        let text = "a".repeat(100) + &"b".repeat(100);
        let out = truncate_head_tail(&text, 50, "OUTPUT");
        assert!(out.contains("[OUTPUT TRUNCATED - 150 chars omitted out of 200 total]"));
        assert!(out.starts_with(&"a".repeat(20)));
        assert!(out.ends_with(&"b".repeat(30)));
        assert_eq!(truncate_head_tail("short", 50, "OUTPUT"), "short");
    }

    #[test]
    fn preview_breaks_at_newline() {
        let text = format!("{}\n{}", "x".repeat(80), "y".repeat(80));
        let (preview, has_more) = generate_preview(&text, 100);
        assert!(has_more);
        assert!(preview.ends_with('\n'));
        assert_eq!(preview.chars().count(), 81);
    }

    #[test]
    fn threshold_resolution_order() {
        let mut config = BudgetConfig::default();
        assert_eq!(config.resolve_threshold("read_file"), Threshold::Infinite);
        assert_eq!(
            config.resolve_threshold("mcp_github_create"),
            Threshold::Finite(50_000)
        );
        assert_eq!(
            config.resolve_threshold("terminal"),
            Threshold::Finite(100_000)
        );
        config.tool_overrides.insert("terminal".to_string(), 12_345);
        assert_eq!(
            config.resolve_threshold("terminal"),
            Threshold::Finite(12_345)
        );
        config.tool_overrides.insert("read_file".to_string(), 5);
        assert_eq!(
            config.resolve_threshold("read_file"),
            Threshold::Infinite,
            "pinned wins over overrides"
        );
    }

    #[test]
    fn context_window_scaling_clamps() {
        // 65K tokens * 4 chars = 260K window chars; 15% = 39K, inside caps.
        let scaled = budget_for_context_window(Some(65_000));
        assert_eq!(scaled.default_result_size, 39_000);
        assert_eq!(scaled.turn_budget, 78_000);
        // Huge windows clamp to the fixed defaults (byte-identical).
        assert_eq!(
            budget_for_context_window(Some(10_000_000)),
            BudgetConfig::default()
        );
        assert_eq!(budget_for_context_window(None), BudgetConfig::default());
        // Tiny windows floor so a usable preview survives.
        assert_eq!(
            budget_for_context_window(Some(10)).default_result_size,
            8_000
        );
    }
}
