//! Deferred-tool catalog: BM25 retrieval over tool definitions plus
//! the budgeted catalog listing, ported from Python
//! `tools/tool_search_catalog.py`. This module exposes plain
//! search/describe/listing *helpers* over a registry's definitions,
//! plus the `tool_search` / `tool_describe` read bridge
//! ([`bridge`]) over a caller-provided scoped catalog; `tool_call`
//! assembly lands with the agent loop's deferral wiring (B3).
//!
//! BM25 is hand-rolled with Python's exact scoring and admission
//! rules: results must carry the query's rarest (highest-IDF) token,
//! and long queries must cover at least half their answerable terms.
//! The one approximation is stemming: Python uses Snowball (English);
//! here a small suffix stemmer (`-ing`/`-ed`/`-es`/`-s` with
//! double-letter trimming) is shared by index and query paths, so
//! recall differences are limited to words Snowball treats specially.
//! Toolsets do not exist on contracts specs, so source classification
//! is name-based (`mcp__` prefix → mcp, else other) and the
//! hidden-declared-source summaries are omitted.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::Value;

use crate::registry::HermesToolRegistry;

/// Deferred-tool bridge wire results (`tool_search` / `tool_describe`
/// dispatch over a scoped catalog; Python `tools/deferral.py`).
pub mod bridge;

/// Reserved bridge names (a tool may not take them once the bridge
/// wires up; Python `BRIDGE_TOOL_NAMES`).
pub const TOOL_SEARCH_NAME: &str = "tool_search";
/// See [`TOOL_SEARCH_NAME`].
pub const TOOL_DESCRIBE_NAME: &str = "tool_describe";
/// See [`TOOL_SEARCH_NAME`].
pub const TOOL_CALL_NAME: &str = "tool_call";
/// All reserved bridge names (Python `BRIDGE_TOOL_NAMES`).
pub const BRIDGE_TOOL_NAMES: &[&str] = &[TOOL_SEARCH_NAME, TOOL_DESCRIBE_NAME, TOOL_CALL_NAME];
/// Chars-per-token rule of thumb for listing budgets (Python
/// `CHARS_PER_TOKEN = 4.0`).
pub const CHARS_PER_TOKEN: f64 = 4.0;
/// A catalog line is the tool's first sentence, clipped to this many
/// chars (Python `CATALOG_SUMMARY_MAX_CHARS`).
pub const CATALOG_SUMMARY_MAX_CHARS: usize = 80;
/// Fraction of answerable query terms a long query must match.
pub const MIN_QUERY_TERM_COVERAGE: f64 = 0.5;
/// Coverage only engages at or above this many answerable terms.
pub const MIN_ANSWERABLE_TERMS_FOR_COVERAGE: usize = 4;

const BM25_K1: f64 = 1.5;
const BM25_B: f64 = 0.75;

/// One searchable tool definition.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogEntry {
    pub name: String,
    pub description: String,
    /// The full `{"type":"function","function":{...}}` definition.
    pub schema: Value,
    /// `"mcp"` | `"plugin"` | `"other"` (name-based; see module docs).
    pub source: String,
    /// Grouping label source (`"mcp"` or `""` for other).
    pub source_name: String,
    /// Pre-tokenized search text (shared stemmer with queries).
    pub tokens: Vec<String>,
}

/// Naive suffix stemmer (see module docs for the Snowball deviation).
fn stem(token: &str) -> String {
    let mut word = token.to_string();
    let strip_suffix = |word: &mut String, suffix: &str| {
        word.truncate(word.len() - suffix.len());
        // running -> run, stopped -> stop (double-letter trim).
        let chars: Vec<char> = word.chars().collect();
        if chars.len() >= 2 {
            let last = chars[chars.len() - 1];
            if last == chars[chars.len() - 2] && !"aeiou".contains(last) {
                word.truncate(word.len() - last.len_utf8());
            }
        }
    };
    if word.len() > 4 && word.ends_with("ies") {
        word.truncate(word.len() - 3);
        word.push('y');
    } else if word.len() > 5 && word.ends_with("ing") {
        strip_suffix(&mut word, "ing");
    } else if word.len() > 6 && word.ends_with("edly") {
        strip_suffix(&mut word, "edly");
    } else if word.len() > 4 && word.ends_with("ed") {
        strip_suffix(&mut word, "ed");
    } else if word.len() > 4 && word.ends_with("es") {
        word.truncate(word.len() - 2);
    } else if word.len() > 3 && word.ends_with('s') && !word.ends_with("ss") {
        word.truncate(word.len() - 1);
    }
    word
}

/// Lowercase alphanumeric tokens, stemmed (Python `_tokenize`).
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch.to_ascii_lowercase());
        } else if !current.is_empty() {
            tokens.push(stem(&current));
            current.clear();
        }
    }
    if !current.is_empty() {
        tokens.push(stem(&current));
    }
    tokens
}

fn function_block(definition: &Value) -> &Value {
    static EMPTY: std::sync::LazyLock<Value> =
        std::sync::LazyLock::new(|| Value::Object(serde_json::Map::new()));
    definition.get("function").unwrap_or(&EMPTY)
}

/// Search-text blob: split name words + source label + description +
/// top-level parameter names (Python `_entry_search_text`).
fn entry_search_text(definition: &Value, source_label: &str) -> String {
    let function = function_block(definition);
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .strip_prefix("mcp__")
        .unwrap_or_else(|| function.get("name").and_then(Value::as_str).unwrap_or(""));
    let name_words: String = name
        .chars()
        .map(|ch| {
            if matches!(ch, '_' | '.' | ':' | '-') {
                ' '
            } else {
                ch
            }
        })
        .collect();
    let extra = if !source_label.is_empty()
        && !name_words
            .split_whitespace()
            .any(|word| word == source_label)
    {
        source_label
    } else {
        ""
    };
    let param_names = function
        .get("parameters")
        .and_then(|params| params.get("properties"))
        .and_then(Value::as_object)
        .map(|properties| properties.keys().cloned().collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    let description = function
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    format!("{name_words} {extra} {description} {param_names}")
}

/// Human-facing group label for a source name: `mcp-github` → `github`
/// (Python `_listing_group_label`); empty means `other`.
fn listing_group_label(source_name: &str) -> String {
    if source_name.is_empty() {
        "other".to_string()
    } else {
        source_name
            .strip_prefix("mcp-")
            .unwrap_or(source_name)
            .to_string()
    }
}

fn classify_source(name: &str) -> (String, String) {
    if name.starts_with("mcp__") {
        ("mcp".to_string(), "mcp".to_string())
    } else {
        ("other".to_string(), String::new())
    }
}

/// Build the searchable catalog from OpenAI-format tool definitions
/// (Python `build_catalog`).
pub fn build_catalog(definitions: &[Value]) -> Vec<CatalogEntry> {
    let mut catalog = Vec::new();
    for definition in definitions {
        let function = function_block(definition);
        let Some(name) = function.get("name").and_then(Value::as_str) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let (source, source_name) = classify_source(name);
        let label_string = listing_group_label(&source_name);
        let source_label: &str = if source_name.is_empty() {
            ""
        } else {
            &label_string
        };
        let tokens = tokenize(&entry_search_text(definition, source_label));
        catalog.push(CatalogEntry {
            name: name.to_string(),
            description: function
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            schema: definition.clone(),
            source,
            source_name,
            tokens,
        });
    }
    catalog
}

struct CorpusStats {
    doc_lengths: Vec<usize>,
    avg_dl: f64,
    doc_freq: HashMap<String, usize>,
    n_docs: usize,
}

fn corpus_stats(catalog: &[CatalogEntry]) -> CorpusStats {
    let doc_lengths: Vec<usize> = catalog.iter().map(|entry| entry.tokens.len()).collect();
    let avg_dl = doc_lengths.iter().sum::<usize>() as f64 / (doc_lengths.len().max(1) as f64);
    let mut doc_freq: HashMap<String, usize> = HashMap::new();
    for entry in catalog {
        for token in entry.tokens.iter().collect::<HashSet<_>>() {
            *doc_freq.entry(token.clone()).or_insert(0) += 1;
        }
    }
    CorpusStats {
        n_docs: catalog.len(),
        doc_lengths,
        avg_dl,
        doc_freq,
    }
}

fn idf(df: usize, n_docs: usize) -> f64 {
    let n = n_docs as f64;
    let df = df as f64;
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

fn bm25_score(
    query_tokens: &[String],
    doc_tokens: &[String],
    doc_len: usize,
    stats: &CorpusStats,
) -> f64 {
    let mut score = 0.0;
    let mut doc_tf: HashMap<&str, usize> = HashMap::new();
    for token in doc_tokens {
        *doc_tf.entry(token.as_str()).or_insert(0) += 1;
    }
    for query in query_tokens {
        let df = stats.doc_freq.get(query).copied().unwrap_or(0);
        let tf = doc_tf.get(query.as_str()).copied().unwrap_or(0);
        if df > 0 && tf > 0 {
            let tf = tf as f64;
            score += idf(df, stats.n_docs) * tf * (BM25_K1 + 1.0)
                / (tf + BM25_K1 * (1.0 - BM25_B + BM25_B * doc_len as f64 / stats.avg_dl.max(1.0)));
        }
    }
    score
}

/// The query token with the highest IDF — the word naming the intent
/// (Python `_gate_token`).
fn gate_token<'a>(query_tokens: &'a [String], stats: &CorpusStats) -> &'a str {
    let mut best = &query_tokens[0];
    let mut best_idf = idf(stats.doc_freq.get(best).copied().unwrap_or(0), stats.n_docs);
    for token in &query_tokens[1..] {
        let value = idf(
            stats.doc_freq.get(token).copied().unwrap_or(0),
            stats.n_docs,
        );
        if value > best_idf {
            best = token;
            best_idf = value;
        }
    }
    best
}

/// How many of a query's answerable terms a document must match
/// (Python `_required_term_coverage`).
pub fn required_term_coverage(answerable_term_count: usize) -> usize {
    if answerable_term_count < MIN_ANSWERABLE_TERMS_FOR_COVERAGE {
        1
    } else {
        (answerable_term_count as f64 * MIN_QUERY_TERM_COVERAGE).ceil() as usize
    }
}

/// Top-`limit` entries for `query` by BM25, exact name match first
/// (Python `search_catalog`). Admission requires the gate token plus
/// the required term coverage; a token no document carries (highest
/// IDF) admits nothing.
pub fn search_catalog(catalog: &[CatalogEntry], query: &str, limit: usize) -> Vec<CatalogEntry> {
    search_catalog_scored(catalog, query, limit)
        .into_iter()
        .map(|(entry, _)| entry)
        .collect()
}

/// [`search_catalog`] with scores attached (exact-name matches score
/// `f64::INFINITY`).
pub fn search_catalog_scored(
    catalog: &[CatalogEntry],
    query: &str,
    limit: usize,
) -> Vec<(CatalogEntry, f64)> {
    if catalog.is_empty() || limit == 0 {
        return Vec::new();
    }
    let query_tokens = tokenize(query);
    if query_tokens.is_empty() {
        return Vec::new();
    }
    let stats = corpus_stats(catalog);
    let gate = gate_token(&query_tokens, &stats).to_string();
    let answerable: HashSet<&str> = query_tokens
        .iter()
        .map(String::as_str)
        .filter(|token| stats.doc_freq.contains_key(*token))
        .collect();
    let required = required_term_coverage(answerable.len());
    let exact_name = query.trim().to_lowercase();

    let mut scored: Vec<(CatalogEntry, f64)> = Vec::new();
    for (index, entry) in catalog.iter().enumerate() {
        let is_exact = entry.name.to_lowercase() == exact_name;
        if !is_exact {
            let token_set: HashSet<&str> = entry.tokens.iter().map(String::as_str).collect();
            if !token_set.contains(gate.as_str()) {
                continue;
            }
            let covered = answerable
                .iter()
                .filter(|token| token_set.contains(**token))
                .count();
            if covered < required {
                continue;
            }
        }
        let score = if is_exact {
            f64::INFINITY
        } else {
            bm25_score(
                &query_tokens,
                &entry.tokens,
                stats.doc_lengths[index],
                &stats,
            )
        };
        scored.push((entry.clone(), score));
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(limit);
    scored
}

/// The full schema definition for `name`, if catalogued (the
/// `tool_describe` helper shape).
pub fn describe_entry(catalog: &[CatalogEntry], name: &str) -> Option<Value> {
    catalog
        .iter()
        .find(|entry| entry.name == name)
        .map(|entry| entry.schema.clone())
}

/// First sentence of a description, clipped to `max_chars` on a word
/// boundary (Python `_short_desc`). `e.g.`/`i.e.`/`etc.` do not end
/// a sentence.
pub fn short_desc(description: &str, max_chars: usize) -> String {
    let text: String = description.split_whitespace().collect::<Vec<_>>().join(" ");
    let bytes = text.as_bytes();
    let mut sentence_end = text.len();
    let mut i = 0;
    while i < bytes.len() {
        if matches!(bytes[i], b'.' | b'!' | b'?') {
            let next_is_boundary = i + 1 == bytes.len() || bytes[i + 1] == b' ';
            if next_is_boundary {
                let prefix = text[..i].to_lowercase();
                if !prefix.ends_with("e.g") && !prefix.ends_with("i.e") && !prefix.ends_with("etc")
                {
                    sentence_end = i + 1;
                    break;
                }
            }
        }
        i += 1;
    }
    let sentence = &text[..sentence_end];
    if sentence.chars().count() <= max_chars {
        return sentence.to_string();
    }
    let clipped: String = sentence.chars().take(max_chars).collect();
    let clipped = match clipped.rfind(' ') {
        Some(index) => &clipped[..index],
        None => &clipped,
    };
    format!("{}…", clipped.trim_end_matches([',', ';', ':', ' ']))
}

fn estimate_tokens(text: &str) -> usize {
    (text.chars().count() as f64 / CHARS_PER_TOKEN).ceil() as usize
}

/// Render the deferred-catalog manifest (Python
/// `build_catalog_listing_with_form`): `- name: short desc` lines
/// grouped per source, degrading per group (full → names →
/// summarized) until it fits `max_tokens`. Returns `(text, form)`
/// with form `"full" | "names" | "mixed" | "groups" | "none"`;
/// `text` is `None` only for form `"none"`.
pub fn build_catalog_listing(
    entries: &[CatalogEntry],
    max_tokens: usize,
) -> (Option<String>, String) {
    let mut groups: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for entry in entries {
        let label = listing_group_label(&entry.source_name);
        groups.entry(label).or_default().push((
            entry.name.clone(),
            short_desc(&entry.description, CATALOG_SUMMARY_MAX_CHARS),
        ));
    }
    if groups.is_empty() {
        return (None, "none".to_string());
    }
    for tools in groups.values_mut() {
        tools.sort();
    }

    fn render_group(label: &str, tools: &[(String, String)], mode: &str) -> String {
        if mode == "summary" {
            return format!(
                "{label} ({} tools — names not listed; discover via `{TOOL_SEARCH_NAME}`)",
                tools.len()
            );
        }
        let lines: Vec<String> = if mode == "full" {
            tools
                .iter()
                .map(|(name, desc)| {
                    if desc.is_empty() {
                        format!("- {name}")
                    } else {
                        format!("- {name}: {desc}")
                    }
                })
                .collect()
        } else if tools.len() > 1 {
            vec![
                tools
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
            ]
        } else {
            vec![format!("- {}", tools[0].0)]
        };
        if tools.len() == 1 {
            lines.join("\n")
        } else {
            let mut block = vec![format!("{label} tools ({}):", tools.len())];
            block.extend(lines);
            block.join("\n")
        }
    }

    let header = format!(
        "Deferred tool catalog (call schemas via `{TOOL_DESCRIBE_NAME}`, invoke via `{TOOL_CALL_NAME}`):"
    );
    let assemble = |modes: &HashMap<String, String>| -> Option<String> {
        let mut singles: Vec<String> = Vec::new();
        let mut blocks: Vec<(String, String)> = Vec::new();
        for (label, tools) in &groups {
            let mode = modes.get(label).map(String::as_str).unwrap_or("full");
            let rendered = render_group(label, tools, mode);
            if tools.len() == 1 && mode != "summary" {
                singles.push(rendered);
            } else {
                blocks.push((label.clone(), rendered));
            }
        }
        blocks.sort();
        let mut parts = vec![header.clone()];
        parts.extend(singles);
        parts.extend(blocks.into_iter().map(|(_, block)| block));
        let text = parts.join("\n");
        (estimate_tokens(&text) <= max_tokens).then_some(text)
    };

    for mode in ["full", "names"] {
        let modes: HashMap<String, String> = groups
            .keys()
            .map(|label| (label.clone(), mode.to_string()))
            .collect();
        if let Some(text) = assemble(&modes) {
            return (Some(text), mode.to_string());
        }
    }
    // Collapse the largest rendered groups first (size, then label).
    let mut largest_first: Vec<String> = groups.keys().cloned().collect();
    largest_first.sort_by(|a, b| {
        render_group(b, &groups[b], "names")
            .len()
            .cmp(&render_group(a, &groups[a], "names").len())
            .then_with(|| a.cmp(b))
    });
    let mut summarized: HashSet<String> = HashSet::new();
    for label in largest_first {
        summarized.insert(label);
        for rest in ["full", "names"] {
            let modes: HashMap<String, String> = groups
                .keys()
                .map(|label| {
                    let mode = if summarized.contains(label) {
                        "summary".to_string()
                    } else {
                        rest.to_string()
                    };
                    (label.clone(), mode)
                })
                .collect();
            if let Some(text) = assemble(&modes) {
                let form = if summarized.len() == groups.len() {
                    "groups"
                } else {
                    "mixed"
                };
                return (Some(text), form.to_string());
            }
        }
    }
    (None, "none".to_string())
}

/// Default `enabled` / `listing` mode (Python `ToolSearchConfig.from_raw`).
const DEFAULT_TRI_STATE: &str = "auto";
/// Default listing budget as a percentage of context length.
const DEFAULT_THRESHOLD_PCT: f64 = 5.0;
/// Default per-query search hits when the model omits `limit`.
const DEFAULT_SEARCH_DEFAULT_LIMIT: usize = 5;
/// Default hard upper bound for a requested search `limit`.
const DEFAULT_MAX_SEARCH_LIMIT: usize = 25;
/// Bounds for `max_search_limit` (Python `_clamped_int(..., 25, 1, 50)`).
const MAX_SEARCH_LIMIT_MIN: usize = 1;
const MAX_SEARCH_LIMIT_MAX: usize = 50;
/// Default absolute cap on the embedded listing, in tokens.
const DEFAULT_LISTING_MAX_TOKENS: usize = 4000;
/// Bounds for `listing_max_tokens` (Python `_clamped_int(..., 4000, 200, 60000)`).
const LISTING_MAX_TOKENS_MIN: usize = 200;
const LISTING_MAX_TOKENS_MAX: usize = 60_000;
/// Percentage leg used when the context length is unavailable: 5% of a
/// typical 200K window, as a token count (Python `listing_token_budget`).
const UNKNOWN_CONTEXT_PCT_LEG_TOKENS: usize = 10_000;
/// Curated default deferral list (Python
/// `hermes_cli.config_defaults.DEFAULT_CONFIG["tools"]["tool_search"]["defer"]`).
/// An explicit `defer` array in configuration replaces this wholesale.
const DEFAULT_DEFERRED_TOOL_NAMES: &[&str] = &[
    "computer_use",
    "session_search",
    "image_generate",
    "todo_list",
    "process_manage",
    "cronjob_manage",
    "browser_vault",
    "text_to_speech",
    "manage_connections",
    "drive_preview",
    "gui_tour",
    "desktop_preview",
    "annotate_preview",
    "manage_catalog",
    "show_tip",
    "desktop_project",
    "close_terminal",
    "set_theme",
    "read_terminal",
    "read_window_below",
    "focus_pane",
];

fn default_defer_tools() -> BTreeSet<String> {
    DEFAULT_DEFERRED_TOOL_NAMES
        .iter()
        .map(|name| (*name).to_string())
        .collect()
}

/// Python `str(value)` for the scalar shapes a config value can take;
/// `None` for shapes `_tri_state` / `_safe_float` would reject.
fn python_scalar_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Bool(true) => Some("true".to_string()),
        Value::Bool(false) => Some("false".to_string()),
        Value::Number(number) => Some(number.to_string()),
        Value::Null => Some("none".to_string()),
        Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python `_tri_state`: normalize an `auto`/`on`/`off` setting, accepting
/// the bool-ish aliases `true`/`1`/`yes` and `false`/`0`/`no`. Absent or
/// unrecognized values fall back to `"auto"`.
fn tri_state(value: Option<&Value>) -> String {
    let Some(text) = value.and_then(python_scalar_string) else {
        return DEFAULT_TRI_STATE.to_string();
    };
    let normalized = text.trim().to_lowercase();
    match normalized.as_str() {
        "true" | "1" | "yes" => "on".to_string(),
        "false" | "0" | "no" => "off".to_string(),
        "auto" | "on" | "off" => normalized,
        _ => DEFAULT_TRI_STATE.to_string(),
    }
}

/// Python `_safe_float`: `float(value)`, or `fallback` when unparseable.
fn safe_float(value: Option<&Value>, fallback: f64) -> f64 {
    let parsed = match value {
        Some(Value::Number(number)) => number.as_f64(),
        Some(Value::String(text)) => text.trim().parse::<f64>().ok(),
        Some(Value::Bool(true)) => Some(1.0),
        Some(Value::Bool(false)) => Some(0.0),
        _ => None,
    };
    parsed
        .filter(|candidate| !candidate.is_nan())
        .unwrap_or(fallback)
}

/// Python `_clamped_int`: `int(value)` (or `fallback` when unparseable)
/// clamped to `[lo, hi]`.
fn clamped_int(value: Option<&Value>, fallback: usize, lo: usize, hi: usize) -> usize {
    let candidate: Option<f64> = match value {
        Some(Value::Number(number)) => number.as_f64().map(|float| float.trunc()),
        Some(Value::String(text)) => text.trim().parse::<i64>().ok().map(|int| int as f64),
        Some(Value::Bool(true)) => Some(1.0),
        Some(Value::Bool(false)) => Some(0.0),
        _ => None,
    };
    let candidate = candidate.unwrap_or(fallback as f64);
    candidate.clamp(lo as f64, hi as f64) as usize
}

/// Resolved `tools.tool_search` configuration for one assembly (Python
/// `tools.deferral.ToolSearchConfig`). Every field is clamped at parse
/// time and unknown values fall back to safe defaults, so a config typo
/// cannot break the agent.
#[derive(Debug, Clone)]
pub struct ToolSearchConfig {
    enabled: String,
    threshold_pct: f64,
    search_default_limit: usize,
    max_search_limit: usize,
    listing: String,
    listing_max_tokens: usize,
    defer_tools: BTreeSet<String>,
}

impl ToolSearchConfig {
    /// Build from the raw `tools.tool_search` node: `None`, a legacy bool
    /// (only literal `false` disables), or an object whose fields are
    /// normalized and clamped exactly as Python `from_raw` does. Any
    /// other shape yields the defaults with `enabled: "auto"`.
    pub fn from_raw(raw: Option<&Value>) -> Self {
        let (enabled, object): (String, Option<&serde_json::Map<String, Value>>) = match raw {
            Some(Value::Object(map)) => (tri_state(map.get("enabled")), Some(map)),
            Some(Value::Bool(false)) => ("off".to_string(), None),
            _ => (DEFAULT_TRI_STATE.to_string(), None),
        };
        let field = |key: &str| object.and_then(|map| map.get(key));
        let max_search_limit = clamped_int(
            field("max_search_limit"),
            DEFAULT_MAX_SEARCH_LIMIT,
            MAX_SEARCH_LIMIT_MIN,
            MAX_SEARCH_LIMIT_MAX,
        );
        Self {
            enabled,
            threshold_pct: safe_float(field("threshold_pct"), DEFAULT_THRESHOLD_PCT)
                .clamp(0.0, 100.0),
            search_default_limit: clamped_int(
                field("search_default_limit"),
                DEFAULT_SEARCH_DEFAULT_LIMIT,
                1,
                max_search_limit,
            ),
            max_search_limit,
            listing: tri_state(field("listing")),
            listing_max_tokens: clamped_int(
                field("listing_max_tokens"),
                DEFAULT_LISTING_MAX_TOKENS,
                LISTING_MAX_TOKENS_MIN,
                LISTING_MAX_TOKENS_MAX,
            ),
            defer_tools: parse_defer_tools(field("defer")),
        }
    }

    /// Whether `name` is eligible for deferral behind the bridge
    /// (Python `is_deferrable_tool_name`): explicitly listed, an `mcp__`
    /// tool, or a reserved `connectors__` tool. Bridge names never defer
    /// and unrelated built-ins stay eager. Eligibility ignores the
    /// `enabled` mode; [`assemble_deferred`] handles `"off"`.
    pub fn is_deferred(&self, name: &str) -> bool {
        if BRIDGE_TOOL_NAMES.contains(&name) {
            return false;
        }
        if name.starts_with("mcp__") || name.starts_with("connectors__") {
            return true;
        }
        self.defer_tools.contains(name)
    }

    /// Per-query hits when the model omits `limit` (already clamped to
    /// at most [`Self::max_search_limit`]).
    pub fn search_default_limit(&self) -> usize {
        self.search_default_limit
    }

    /// Hard upper bound the model may request via `limit` (per query).
    pub fn max_search_limit(&self) -> usize {
        self.max_search_limit
    }
}

/// Python `from_raw`'s `defer` handling: an explicit array replaces the
/// curated default wholesale (entries stringified, trimmed, blanks
/// dropped; `[]` defers no explicitly listed tool). Absent, null, or a
/// non-array value falls back to the curated default.
fn parse_defer_tools(raw_defer: Option<&Value>) -> BTreeSet<String> {
    match raw_defer {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(text) => {
                    let trimmed = text.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_string())
                }
                Value::Number(number) => Some(number.to_string()),
                Value::Bool(true) => Some("True".to_string()),
                Value::Bool(false) => Some("False".to_string()),
                _ => None,
            })
            .collect(),
        _ => default_defer_tools(),
    }
}

/// `min(listing_max_tokens, floor(context * threshold_pct / 100))`; when
/// the context length is unavailable (or zero) the percentage leg is a
/// fixed 10,000 tokens (Python `listing_token_budget`).
fn listing_token_budget(config: &ToolSearchConfig, context_length: Option<usize>) -> usize {
    let pct_leg = match context_length {
        Some(context) if context > 0 => {
            (context as f64 * config.threshold_pct / 100.0).floor() as usize
        }
        _ => UNKNOWN_CONTEXT_PCT_LEG_TOKENS,
    };
    config.listing_max_tokens.min(pct_leg)
}

/// One OpenAI-style function schema (Python `_bridge_schema`).
fn bridge_schema(name: &str, description: String, properties: Value, required: &[&str]) -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    })
}

/// `tool_search` bridge description with the listing embedded, framing
/// per listing form (Python `_search_description`, without the hosted
/// connectors hint: no connection scope exists at this layer yet).
fn search_description(deferred_count: usize, listing: Option<&str>, listing_form: &str) -> String {
    let mut description = if deferred_count > 0 {
        format!("Search {deferred_count} additional tools that are loaded on demand. ")
    } else {
        "Search remote connector tools (email, calendars, issue trackers, and more). ".to_string()
    };
    description.push_str(
        "Send one keyword query per capability you need; returns matching tool names \
         and descriptions. Then `tool_describe` loads schemas and `tool_call` \
         invokes. Tools already in your tool list need no search.",
    );
    let Some(listing) = listing.filter(|text| !text.is_empty()) else {
        return description;
    };
    if listing_form == "groups" {
        description.push_str(
            "\n\nThe servers below are connected and their tools ARE available \
             through this bridge. For any request in these domains, search \
             here FIRST — do not claim the capability is unavailable and do \
             not substitute a generic tool (terminal/browser) without \
             searching.\n\n",
        );
        description.push_str(listing);
        return description;
    }
    description.push_str(
        "\n\nEvery tool listed below exists: never call it unavailable, and go straight to \
         `tool_describe` when you see the exact name.",
    );
    if listing_form == "mixed" {
        description.push_str(
            " For servers marked 'names not listed', the tools exist \
             too — find them with `tool_search` before \
             concluding anything is missing.",
        );
    }
    description.push('\n');
    description.push('\n');
    description.push_str(listing);
    description
}

/// The three bridge tool schemas injected in place of deferred tools, in
/// `tool_search`, `tool_describe`, `tool_call` order (Python
/// `bridge_tool_schemas`). `listing` is embedded in the `tool_search`
/// description; a `None` listing yields the bare bridge.
fn bridge_tool_schemas(
    deferred_count: usize,
    listing: Option<&str>,
    listing_form: &str,
) -> Vec<Value> {
    vec![
        bridge_schema(
            TOOL_SEARCH_NAME,
            search_description(deferred_count, listing, listing_form),
            serde_json::json!({
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One query per capability: service + action + object keywords (e.g. ['gmail send email', 'github create issue']), never a question; every word must match tool text. Searched in parallel.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max matches per query (default 5).",
                },
            }),
            &["queries"],
        ),
        bridge_schema(
            TOOL_DESCRIBE_NAME,
            format!(
                "Load the full JSON schemas for tools returned by `{TOOL_SEARCH_NAME}`. \
                 Required before `{TOOL_CALL_NAME}` if a tool's parameters are unknown. \
                 Batch every schema you need into one call."
            ),
            serde_json::json!({
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact tool names (as returned by tool_search). A single string is accepted and treated as one name.",
                },
            }),
            &["names"],
        ),
        bridge_schema(
            TOOL_CALL_NAME,
            format!(
                "Invoke deferred tools: `calls` is an array of {{name, arguments}}, one entry per \
                 invocation (batch independent calls; results come back in order). Arguments match \
                 the schema from `{TOOL_DESCRIBE_NAME}`; approvals and hooks apply as usual."
            ),
            serde_json::json!({
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Exact tool name to invoke."},
                            "arguments": {"type": "object", "description": "Arguments matching the tool schema."},
                        },
                        "required": ["name", "arguments"],
                    },
                    "description": "One or more independent deferred tool invocations.",
                },
            }),
            &["calls"],
        ),
    ]
}

/// Replace the deferred tools in `original` (the caller's scoped tool
/// definitions — the only source of callable tools) with the three
/// bridge schemas, returning the model-visible definitions plus the
/// deferred-tool catalog (Python `assemble_tool_defs`, local tools only).
///
/// Existing bridge definitions are stripped first, so assembly is
/// idempotent. With `enabled: "off"` or an empty catalog the original
/// non-bridge definitions pass through unchanged and the catalog is
/// empty. Otherwise the budgeted catalog listing is embedded in
/// `tool_search` (bare bridge when `listing: "off"` or the listing does
/// not fit the budget).
pub fn assemble_deferred(
    original: &[Value],
    config: &ToolSearchConfig,
    context_length: Option<usize>,
) -> (Vec<Value>, Vec<CatalogEntry>) {
    if config.enabled == "off" {
        // Passthrough: every non-bridge definition, in original order.
        let passthrough = original
            .iter()
            .filter(|definition| {
                let name = function_block(definition)
                    .get("name")
                    .and_then(Value::as_str);
                !matches!(name, Some(name) if BRIDGE_TOOL_NAMES.contains(&name))
            })
            .cloned()
            .collect();
        return (passthrough, Vec::new());
    }
    let mut visible: Vec<Value> = Vec::new();
    let mut deferred: Vec<Value> = Vec::new();
    for definition in original {
        let name = function_block(definition)
            .get("name")
            .and_then(Value::as_str);
        if let Some(name) = name {
            if BRIDGE_TOOL_NAMES.contains(&name) {
                continue;
            }
            if config.is_deferred(name) {
                deferred.push(definition.clone());
                continue;
            }
        }
        visible.push(definition.clone());
    }
    let catalog = build_catalog(&deferred);
    if catalog.is_empty() {
        return (visible, Vec::new());
    }
    let (listing, listing_form) = if config.listing == "off" {
        (None, "none".to_string())
    } else {
        build_catalog_listing(&catalog, listing_token_budget(config, context_length))
    };
    visible.extend(bridge_tool_schemas(
        catalog.len(),
        listing.as_deref(),
        &listing_form,
    ));
    (visible, catalog)
}

impl HermesToolRegistry {
    /// The live deferred-tool catalog over this registry's
    /// definitions (rebuilt statelessly per call, as in Python).
    pub fn tool_catalog(&self) -> Vec<CatalogEntry> {
        build_catalog(&self.definitions())
    }

    /// BM25 search over this registry's tools (the `tool_search`
    /// helper; not a registered wire tool yet).
    pub fn search_tools(&self, query: &str, limit: usize) -> Vec<CatalogEntry> {
        search_catalog(&self.tool_catalog(), query, limit)
    }

    /// [`Self::search_tools`] with BM25 scores.
    pub fn search_tools_scored(&self, query: &str, limit: usize) -> Vec<(CatalogEntry, f64)> {
        search_catalog_scored(&self.tool_catalog(), query, limit)
    }

    /// The full definition for `name` (the `tool_describe` helper).
    pub fn describe_tool(&self, name: &str) -> Option<Value> {
        describe_entry(&self.tool_catalog(), name)
    }

    /// Budgeted catalog listing over this registry's tools.
    pub fn catalog_listing(&self, max_tokens: usize) -> (Option<String>, String) {
        build_catalog_listing(&self.tool_catalog(), max_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn definition(name: &str, description: &str) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })
    }

    fn sample_catalog() -> Vec<CatalogEntry> {
        build_catalog(&[
            definition("send_gmail_email", "Send an email message via Gmail."),
            definition(
                "create_incident",
                "Create an incident record for email outages.",
            ),
            definition("incident_report", "Report on incident trends."),
            definition("read_file", "Read a text file with line numbers."),
            definition("list_issues", "List issues in the tracker."),
            definition("create_issue", "Create a new issue."),
        ])
    }

    #[test]
    fn tokenize_and_stem() {
        assert_eq!(
            tokenize("Creating issues, running"),
            ["creat", "issu", "run"].map(String::from)
        );
        assert_eq!(tokenize(""), Vec::<String>::new());
        assert_eq!(
            tokenize("read_file NOW"),
            ["read", "file", "now"].map(String::from)
        );
    }

    #[test]
    fn gate_token_prefers_rarest_term() {
        // "send gmail email": gmail is the intent word; incident tools
        // sharing only "email" must not be admitted.
        let catalog = sample_catalog();
        let hits = search_catalog(&catalog, "send gmail email", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "send_gmail_email");
    }

    #[test]
    fn exact_name_ranks_first() {
        let catalog = sample_catalog();
        let hits = search_catalog_scored(&catalog, "create_issue", 5);
        assert_eq!(hits[0].0.name, "create_issue");
        assert_eq!(hits[0].1, f64::INFINITY);
    }

    #[test]
    fn unknown_intent_token_admits_nothing() {
        let catalog = sample_catalog();
        assert!(search_catalog(&catalog, "frobnicate the widget", 5).is_empty());
    }

    #[test]
    fn describe_returns_schema() {
        let catalog = sample_catalog();
        let schema = describe_entry(&catalog, "read_file").expect("catalogued");
        assert_eq!(schema["function"]["name"], json!("read_file"));
        assert!(describe_entry(&catalog, "nope").is_none());
    }

    #[test]
    fn short_desc_first_sentence_and_clip() {
        assert_eq!(
            short_desc("Read files. More detail here.", 80),
            "Read files."
        );
        assert_eq!(
            short_desc("Use e.g. this tool daily. And more.", 80),
            "Use e.g. this tool daily."
        );
        let clipped = short_desc(&"word ".repeat(40), 20);
        assert!(clipped.ends_with('…'));
        assert!(clipped.chars().count() <= 21);
    }

    #[test]
    fn listing_forms_degrade_with_budget() {
        let catalog = sample_catalog();
        let (text, form) = build_catalog_listing(&catalog, 4000);
        assert_eq!(form, "full");
        let text = text.expect("fits");
        assert!(text.contains("- send_gmail_email: Send an email message via Gmail."));

        let (text, form) = build_catalog_listing(&catalog, 1);
        assert_eq!(form, "none");
        assert!(text.is_none());
    }

    fn definition_names(definitions: &[Value]) -> Vec<String> {
        definitions
            .iter()
            .map(|definition| {
                definition["function"]["name"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect()
    }

    fn find_definition<'a>(definitions: &'a [Value], name: &str) -> &'a Value {
        definitions
            .iter()
            .find(|definition| definition["function"]["name"] == json!(name))
            .unwrap_or_else(|| panic!("definition {name} present"))
    }

    #[test]
    fn deferral_auto_replaces_only_deferred_tools() {
        let config = ToolSearchConfig::from_raw(None);
        assert!(!config.is_deferred("read_file"));
        assert!(!config.is_deferred("clarify"));
        assert!(config.is_deferred("todo_list"));
        assert!(config.is_deferred("mcp__time__now"));
        assert!(config.is_deferred("connectors__gmail__send"));
        assert!(!config.is_deferred("tool_search"));
        assert!(!config.is_deferred("unrelated_builtin"));

        let original = vec![
            definition("read_file", "Read a text file."),
            definition(TOOL_SEARCH_NAME, "Stale bridge definition."),
            definition("clarify", "Ask the user a question."),
            definition("todo_list", "Manage the todo list."),
            definition("mcp__time__now", "Current time from the time server."),
        ];
        let (assembled, catalog) = assemble_deferred(&original, &config, Some(200_000));
        assert_eq!(
            definition_names(&assembled),
            [
                "read_file",
                "clarify",
                "tool_search",
                "tool_describe",
                "tool_call"
            ]
            .map(String::from)
        );
        let catalog_names: Vec<&str> = catalog.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(catalog_names, ["todo_list", "mcp__time__now"]);
        // The stale bridge definition was stripped, not carried through.
        let search = find_definition(&assembled, TOOL_SEARCH_NAME);
        let description = search["function"]["description"]
            .as_str()
            .expect("described");
        assert!(description.starts_with("Search 2 additional tools that are loaded on demand."));
    }

    #[test]
    fn deferral_off_and_empty_override() {
        let original = vec![
            definition("read_file", "Read a text file."),
            definition("todo_list", "Manage the todo list."),
            definition("mcp__time__now", "Current time."),
        ];

        // Legacy `false` disables deferral entirely: passthrough, no bridge.
        let off = ToolSearchConfig::from_raw(Some(&json!(false)));
        assert_eq!(off.enabled, "off");
        let (assembled, catalog) = assemble_deferred(&original, &off, Some(200_000));
        assert_eq!(
            definition_names(&assembled),
            ["read_file", "todo_list", "mcp__time__now"].map(String::from)
        );
        assert!(catalog.is_empty());

        // An explicit empty `defer` list replaces the curated default: no core
        // tool defers, but MCP tools still do (Python `is_deferrable_tool_name`).
        let empty = ToolSearchConfig::from_raw(Some(&json!({"defer": []})));
        assert!(!empty.is_deferred("todo_list"));
        assert!(empty.is_deferred("mcp__time__now"));
        let core_only = vec![
            definition("read_file", "Read a text file."),
            definition("todo_list", "Manage the todo list."),
        ];
        let (assembled, catalog) = assemble_deferred(&core_only, &empty, Some(200_000));
        assert_eq!(
            definition_names(&assembled),
            ["read_file", "todo_list"].map(String::from)
        );
        assert!(catalog.is_empty());
        let (assembled, catalog) = assemble_deferred(&original, &empty, Some(200_000));
        assert_eq!(
            definition_names(&assembled),
            [
                "read_file",
                "todo_list",
                "tool_search",
                "tool_describe",
                "tool_call"
            ]
            .map(String::from)
        );
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog[0].name, "mcp__time__now");
    }

    #[test]
    fn deferral_listing_budget() {
        let original = vec![
            definition("read_file", "Read a text file."),
            definition("todo_list", "Manage the todo list. Extra detail."),
            definition("mcp__time__now", "Current time from the time server."),
        ];

        // 0% of any window is a zero budget: bare bridge, no listing text.
        let zero = ToolSearchConfig::from_raw(Some(&json!({"threshold_pct": 0})));
        assert_eq!(listing_token_budget(&zero, Some(200_000)), 0);
        let (assembled, _catalog) = assemble_deferred(&original, &zero, Some(200_000));
        let search = find_definition(&assembled, TOOL_SEARCH_NAME);
        let description = search["function"]["description"]
            .as_str()
            .expect("described");
        assert!(description.starts_with("Search 2 additional tools that are loaded on demand."));
        assert_eq!(
            description,
            "Search 2 additional tools that are loaded on demand. \
             Send one keyword query per capability you need; returns matching tool names \
             and descriptions. Then `tool_describe` loads schemas and `tool_call` \
             invokes. Tools already in your tool list need no search."
        );
        assert!(!description.contains("Deferred tool catalog"));
        assert!(!description.contains("todo_list"));

        // A larger window admits the listing under the default 5% / 4000 cap.
        let config = ToolSearchConfig::from_raw(None);
        assert_eq!(listing_token_budget(&config, None), 4000);
        assert_eq!(listing_token_budget(&config, Some(200_000)), 4000);
        assert_eq!(listing_token_budget(&config, Some(10_000)), 500);
        let (assembled, _catalog) = assemble_deferred(&original, &config, Some(1_000_000));
        let search = find_definition(&assembled, TOOL_SEARCH_NAME);
        let description = search["function"]["description"]
            .as_str()
            .expect("described");
        assert!(description.contains("Every tool listed below exists"));
        assert!(description.contains("Deferred tool catalog"));
        assert!(description.contains("- todo_list: Manage the todo list."));
    }

    #[test]
    fn deferral_config_clamps_and_aliases() {
        let config = ToolSearchConfig::from_raw(Some(&json!({
            "enabled": "yes",
            "listing": "no",
            "threshold_pct": 250,
            "search_default_limit": 99,
            "max_search_limit": 999,
            "listing_max_tokens": 10,
        })));
        assert_eq!(config.enabled, "on");
        assert_eq!(config.listing, "off");
        assert_eq!(config.threshold_pct, 100.0);
        assert_eq!(config.max_search_limit, 50);
        assert_eq!(config.search_default_limit, 50);
        assert_eq!(config.listing_max_tokens, 200);

        let config = ToolSearchConfig::from_raw(Some(&json!({
            "enabled": "bogus",
            "threshold_pct": "not-a-number",
            "max_search_limit": 0,
            "listing_max_tokens": 999_999,
        })));
        assert_eq!(config.enabled, "auto");
        assert_eq!(config.threshold_pct, 5.0);
        assert_eq!(config.max_search_limit, 1);
        assert_eq!(config.search_default_limit, 1);
        assert_eq!(config.listing_max_tokens, 60_000);

        // Legacy true stays "auto" (only literal false disables).
        let config = ToolSearchConfig::from_raw(Some(&json!(true)));
        assert_eq!(config.enabled, "auto");
    }

    #[test]
    fn deferral_invalid_and_explicit_defer_lists() {
        // A scalar `defer` is invalid and falls back to the curated default.
        let config = ToolSearchConfig::from_raw(Some(&json!({"defer": "todo_list"})));
        assert!(config.is_deferred("todo_list"));

        // An explicit array replaces the curated default wholesale.
        let config = ToolSearchConfig::from_raw(Some(&json!({"defer": [" clarify ", ""] })));
        assert!(config.is_deferred("clarify"));
        assert!(!config.is_deferred("todo_list"));
    }
}
