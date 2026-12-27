//! Single-owner usage pricing (Wave 2).
//!
//! Ports Python `agent/usage_pricing.py`: canonical usage buckets,
//! provider usage normalization per wire shape, the official-docs
//! price snapshot, whole-request context-tier pricing, cache-write
//! TTL bucket pricing, served-tier (Anthropic fast / OpenAI
//! ultrafast+priority) selection, and cost-label formatting.
//!
//! Deliberate subset boundaries (documented, not silent):
//! - No live catalogs: OpenRouter models API, endpoint `/models`
//!   metadata, and models.dev lookups need network fetches owned by
//!   the metadata layer; [`get_pricing_entry`] consults the bundled
//!   snapshot (and the subscription-included route) only. Unknown
//!   models price as `unknown`, never fabricated — same sentinel
//!   semantics as Python when every source misses.
//! - No profile `get_usage_cost` hook (callable Python profiles); the
//!   integrator's provider layer can pre-price and skip this module.
//! - Served tier is an explicit [`ServedTier`] parameter instead of
//!   Python's `raw_usage` side channel (`service_tier` / `speed`
//!   fields folded into `CanonicalUsage.raw_usage`).
//! - `raw_usage` itself is not retained: canonical buckets plus
//!   `cache_write_by_ttl` are the accounting record.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::OnceLock;

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

use crate::pricing_data::{ANTHROPIC_FAST_ROWS, OFFICIAL_ROWS, ULTRAFAST_ROWS};
use crate::prompt_cache::CacheSplit;

const ZERO: Decimal = Decimal::ZERO;
const ONE_MILLION: i64 = 1_000_000;
/// Python `_SUBCENT_THRESHOLD`.
const SUBCENT_THRESHOLD: &str = "0.01";
/// Python `_INCLUDED_NOTE`.
pub const INCLUDED_NOTE: &str = "subscription-included; no provider invoice for usage";
/// GPT-6.2 ultrafast discount expiry: 2027-03-01T08:00:00Z.
const GPT62_ULTRAFAST_DISCOUNT_END_UNIX: i64 = 1_803_888_000;
/// Models whose served-tier pricing uses launch multipliers
/// (Python `GPT62_MODEL_IDS`).
const GPT62_MODEL_IDS: &[&str] = &["gpt-6.2-astra", "gpt-6.2-sol"];

fn dec_str(value: &str) -> Decimal {
    Decimal::from_str(value).expect("static pricing rate literal")
}

fn parse_rate(value: Option<&str>) -> Option<Decimal> {
    value.map(dec_str)
}

/// Canonical token buckets for one response (Python
/// `CanonicalUsage`). `input_tokens` excludes cache buckets on every
/// wire shape: Anthropic reports uncached input directly, Chat/Codex
/// totals include cache and are subtracted back out.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalUsage {
    /// Uncached input tokens.
    pub input_tokens: u64,
    /// Output (completion) tokens.
    pub output_tokens: u64,
    /// Tokens served from cache (separate bucket, never in `input_tokens`).
    pub cache_read_tokens: u64,
    /// Tokens written to cache (separate bucket, never in `input_tokens`).
    pub cache_write_tokens: u64,
    /// Reasoning/thinking tokens reported inside output.
    pub reasoning_tokens: u64,
    /// API calls this bucket covers (Python default 1).
    #[serde(default = "default_request_count")]
    pub request_count: u64,
    /// Per-tier granted write tokens the response proved
    /// (`(("1h", 4096),)` style); empty when not reported.
    #[serde(default)]
    pub cache_write_by_ttl: Vec<(String, u64)>,
}

fn default_request_count() -> u64 {
    1
}

impl CanonicalUsage {
    /// Prompt tokens: input + cache read + cache write (cache buckets
    /// stay separate fields; this sum is only the tier selector).
    pub fn prompt_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_write_tokens)
    }

    /// Total tokens: prompt + output.
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens().saturating_add(self.output_tokens)
    }

    /// Cache buckets split out of this usage.
    pub fn cache_split(&self) -> CacheSplit {
        CacheSplit {
            cache_read_tokens: self.cache_read_tokens,
            cache_write_tokens: self.cache_write_tokens,
            cache_write_by_ttl: self.cache_write_by_ttl.clone(),
        }
    }
}

impl std::ops::Add for CanonicalUsage {
    type Output = CanonicalUsage;

    /// Sum two buckets; per-response tier detail is dropped and
    /// `request_count` adds (Python `CanonicalUsage.__add__`).
    fn add(self, rhs: CanonicalUsage) -> CanonicalUsage {
        CanonicalUsage {
            input_tokens: self.input_tokens.saturating_add(rhs.input_tokens),
            output_tokens: self.output_tokens.saturating_add(rhs.output_tokens),
            cache_read_tokens: self.cache_read_tokens.saturating_add(rhs.cache_read_tokens),
            cache_write_tokens: self
                .cache_write_tokens
                .saturating_add(rhs.cache_write_tokens),
            reasoning_tokens: self.reasoning_tokens.saturating_add(rhs.reasoning_tokens),
            request_count: self.request_count.saturating_add(rhs.request_count),
            cache_write_by_ttl: Vec::new(),
        }
    }
}

/// Where a price came from (Python `CostSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CostSource {
    /// `provider_cost_api`
    #[serde(rename = "provider_cost_api")]
    ProviderCostApi,
    /// `provider_generation_api`
    #[serde(rename = "provider_generation_api")]
    ProviderGenerationApi,
    /// `provider_models_api`
    #[serde(rename = "provider_models_api")]
    ProviderModelsApi,
    /// `official_docs_snapshot`
    #[serde(rename = "official_docs_snapshot")]
    OfficialDocsSnapshot,
    /// `user_override`
    #[serde(rename = "user_override")]
    UserOverride,
    /// `custom_contract`
    #[serde(rename = "custom_contract")]
    CustomContract,
    /// `none`
    #[serde(rename = "none")]
    None,
}

/// Cost result status (Python `CostStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CostStatus {
    /// `actual` — provider-reported invoice cost.
    #[serde(rename = "actual")]
    Actual,
    /// `estimated` — computed from a rate table.
    #[serde(rename = "estimated")]
    Estimated,
    /// `included` — subscription covers it; no invoice.
    #[serde(rename = "included")]
    Included,
    /// `unknown` — no pricing source; amount is `None`.
    #[serde(rename = "unknown")]
    Unknown,
}

/// One price-table row (Python `PricingEntry`). Rates are USD per
/// one million tokens; `None` means "no rate published" — a bucket
/// with tokens but no rate makes the whole cost `unknown` (Python
/// semantics), never silently zero.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PricingEntry {
    /// Input rate per 1M.
    pub input_cost_per_million: Option<Decimal>,
    /// Output rate per 1M.
    pub output_cost_per_million: Option<Decimal>,
    /// Cache-read rate per 1M.
    pub cache_read_cost_per_million: Option<Decimal>,
    /// Cache-write (5m tier) rate per 1M.
    pub cache_write_cost_per_million: Option<Decimal>,
    /// Catalog's own 1-hour write rate per 1M.
    pub cache_write_1h_cost_per_million: Option<Decimal>,
    /// Flat per-request cost.
    pub request_cost: Option<Decimal>,
    /// Pricing source.
    pub source: CostSource,
    /// Source URL, when published.
    pub source_url: Option<String>,
    /// Snapshot version label.
    pub pricing_version: Option<String>,
    /// Context-tier threshold in prompt tokens; above it the
    /// `*_above` rates replace base rates for the WHOLE request.
    pub tier_threshold_tokens: Option<u64>,
    /// Input rate above the tier threshold.
    pub input_cost_per_million_above: Option<Decimal>,
    /// Output rate above the tier threshold.
    pub output_cost_per_million_above: Option<Decimal>,
    /// Cache-read rate above the tier threshold.
    pub cache_read_cost_per_million_above: Option<Decimal>,
    /// Cache-write rate above the tier threshold.
    pub cache_write_cost_per_million_above: Option<Decimal>,
}

impl Default for PricingEntry {
    fn default() -> Self {
        PricingEntry {
            input_cost_per_million: None,
            output_cost_per_million: None,
            cache_read_cost_per_million: None,
            cache_write_cost_per_million: None,
            cache_write_1h_cost_per_million: None,
            request_cost: None,
            source: CostSource::None,
            source_url: None,
            pricing_version: None,
            tier_threshold_tokens: None,
            input_cost_per_million_above: None,
            output_cost_per_million_above: None,
            cache_read_cost_per_million_above: None,
            cache_write_cost_per_million_above: None,
        }
    }
}

/// Computed cost for one usage bucket (Python `CostResult`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostResult {
    /// Amount in USD; `None` iff status is `unknown`.
    pub amount_usd: Option<Decimal>,
    /// Result status.
    pub status: CostStatus,
    /// Pricing source.
    pub source: CostSource,
    /// Display label (`format_cost_label`, `"included"`, or `"n/a"`).
    pub label: String,
    /// Snapshot version, when priced from an entry.
    pub pricing_version: Option<String>,
    /// Human notes (included-route note, OpenRouter estimate note).
    #[serde(default)]
    pub notes: Vec<String>,
}

impl CostResult {
    fn unknown(source: CostSource, notes: &[&str]) -> Self {
        CostResult {
            amount_usd: None,
            status: CostStatus::Unknown,
            source,
            label: "n/a".to_owned(),
            pricing_version: None,
            notes: notes.iter().map(|n| n.to_string()).collect(),
        }
    }

    fn included() -> Self {
        CostResult {
            amount_usd: Some(ZERO),
            status: CostStatus::Included,
            source: CostSource::None,
            label: "included".to_owned(),
            pricing_version: Some("included-route".to_owned()),
            notes: vec![INCLUDED_NOTE.to_owned()],
        }
    }
}

/// How a (provider, model, base_url) route is billed (Python
/// `BillingMode` values on `BillingRoute`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BillingMode {
    /// `subscription_included` — flat subscription, no per-token invoice.
    #[serde(rename = "subscription_included")]
    SubscriptionIncluded,
    /// `official_models_api` — priced from the provider's models API.
    #[serde(rename = "official_models_api")]
    OfficialModelsApi,
    /// `official_docs_snapshot` — priced from the bundled snapshot.
    #[serde(rename = "official_docs_snapshot")]
    OfficialDocsSnapshot,
    /// `unknown` — no bundled source knows this route.
    #[serde(rename = "unknown")]
    Unknown,
}

/// Resolved billing route (Python `BillingRoute`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BillingRoute {
    /// Snapshot provider key (`openai`, `anthropic`, ...).
    pub provider: String,
    /// Bare model id used for snapshot lookup.
    pub model: String,
    /// Base URL the route was resolved with.
    pub base_url: String,
    /// Billing mode.
    pub billing_mode: BillingMode,
}

/// Which served tier priced the response (Python reads this from
/// `raw_usage`; here it is explicit). `Standard` is the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServedTier {
    /// Billed at standard rates.
    #[default]
    Standard,
    /// Anthropic fast mode (`usage.speed == "fast"`).
    AnthropicFast,
    /// OpenAI served `ultrafast`.
    OpenAiUltrafast,
    /// OpenAI served `priority`.
    OpenAiPriority,
}

/// Wire shape of a provider usage object (Python shape tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageShape {
    /// Anthropic Messages: uncached input reported directly.
    AnthropicMessages,
    /// Codex Responses: totals include cached tokens.
    CodexResponses,
    /// OpenAI Chat Completions: totals include cached tokens.
    ChatCompletions,
}

impl UsageShape {
    /// Identify the wire from its usage fields when a fallback can switch providers.
    pub fn from_raw_usage(value: &serde_json::Value) -> Self {
        if value.get("prompt_tokens").is_some() || value.get("completion_tokens").is_some() {
            Self::ChatCompletions
        } else if value.get("cache_read_input_tokens").is_some()
            || value.get("cache_creation_input_tokens").is_some()
        {
            Self::AnthropicMessages
        } else {
            Self::CodexResponses
        }
    }

    /// Pick the shape Python picks: Anthropic mode/provider, then
    /// Codex mode, else Chat.
    pub fn from_provider_and_mode(provider: &str, api_mode: &str) -> Self {
        let provider = provider.trim().to_ascii_lowercase();
        let mode = api_mode.trim().to_ascii_lowercase();
        if mode == "anthropic_messages" || provider == "anthropic" {
            UsageShape::AnthropicMessages
        } else if mode == "codex_responses" {
            UsageShape::CodexResponses
        } else {
            UsageShape::ChatCompletions
        }
    }
}

// ---------------------------------------------------------------------------
// Snapshot tables (built once from pricing_data rows)
// ---------------------------------------------------------------------------

type SnapshotMap = HashMap<(String, String), PricingEntry>;

fn entry_from_row(row: &crate::pricing_data::SnapshotRow) -> PricingEntry {
    #[allow(clippy::too_many_lines)]
    {
        PricingEntry {
            input_cost_per_million: parse_rate(row.2),
            output_cost_per_million: parse_rate(row.3),
            cache_read_cost_per_million: parse_rate(row.4),
            cache_write_cost_per_million: parse_rate(row.5),
            cache_write_1h_cost_per_million: parse_rate(row.6),
            request_cost: parse_rate(row.7),
            source: CostSource::OfficialDocsSnapshot,
            source_url: row.8.map(|s| s.to_owned()),
            pricing_version: row.9.map(|s| s.to_owned()),
            tier_threshold_tokens: row.10,
            input_cost_per_million_above: parse_rate(row.11),
            output_cost_per_million_above: parse_rate(row.12),
            cache_read_cost_per_million_above: parse_rate(row.13),
            cache_write_cost_per_million_above: parse_rate(row.14),
        }
    }
}

fn build_map(rows: &[crate::pricing_data::SnapshotRow]) -> SnapshotMap {
    let mut map = HashMap::with_capacity(rows.len());
    for row in rows {
        map.insert((row.0.to_owned(), row.1.to_owned()), entry_from_row(row));
    }
    map
}

fn official_docs_pricing() -> &'static SnapshotMap {
    static MAP: OnceLock<SnapshotMap> = OnceLock::new();
    MAP.get_or_init(|| build_map(OFFICIAL_ROWS))
}

fn ultrafast_pricing() -> &'static SnapshotMap {
    static MAP: OnceLock<SnapshotMap> = OnceLock::new();
    MAP.get_or_init(|| build_map(ULTRAFAST_ROWS))
}

fn anthropic_fast_pricing() -> &'static SnapshotMap {
    static MAP: OnceLock<SnapshotMap> = OnceLock::new();
    MAP.get_or_init(|| build_map(ANTHROPIC_FAST_ROWS))
}

fn included_entry() -> PricingEntry {
    PricingEntry {
        input_cost_per_million: Some(ZERO),
        output_cost_per_million: Some(ZERO),
        cache_read_cost_per_million: Some(ZERO),
        cache_write_cost_per_million: Some(ZERO),
        source: CostSource::None,
        pricing_version: Some("included-route".to_owned()),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Billing route resolution (Python `resolve_billing_route` subset)
// ---------------------------------------------------------------------------

const SNAPSHOT_PROVIDER_ALIASES: &[(&str, &str)] = &[
    ("anthropic", "anthropic"),
    ("openai", "openai"),
    ("openai-api", "openai"),
    ("minimax", "minimax"),
    ("minimax-cn", "minimax-cn"),
];
const GOOGLE_PROVIDER_NAMES: &[&str] = &[
    "google",
    "gemini",
    "vertex",
    "google-gemini",
    "google-ai-studio",
    "google-vertex",
    "vertex-ai",
];
const NOUS_DEFAULT_BASE_URL: &str = "https://inference-api.nousresearch.com/v1";

fn url_hostname(url: &str) -> String {
    let after_scheme = url.split("://").nth(1).unwrap_or(url);
    let host = after_scheme.split('/').next().unwrap_or("");
    let host = host.rsplit('@').next().unwrap_or(host);
    let host = host.split(':').next().unwrap_or(host);
    host.trim().to_ascii_lowercase()
}

fn host_matches(url: &str, name: &str) -> bool {
    let host = url_hostname(url);
    host == name || host.ends_with(&format!(".{name}"))
}

/// Strip the Hermes Codex `-900k` context-variant suffix (Python
/// `strip_codex_context_variant_suffix`).
pub fn strip_codex_context_variant_suffix(model: &str) -> String {
    hermes_llm::strip_context_variant(model.trim()).to_owned()
}

/// Resolve the billing route for a model/provider/base_url triple.
/// Mirrors Python `resolve_billing_route`, including provider
/// inference from `provider/model` ids, snapshot aliases, host-based
/// Google/Fireworks matching, and the OpenAI `-900k` strip on bare
/// ids for direct (or default) routes.
pub fn resolve_billing_route(
    model_name: &str,
    provider: Option<&str>,
    base_url: Option<&str>,
) -> BillingRoute {
    let mut provider_name = provider.unwrap_or("").trim().to_ascii_lowercase();
    let url = base_url.unwrap_or("").trim().to_owned();
    let base_lower = url.to_ascii_lowercase();
    let mut model = model_name.trim().to_owned();

    if provider_name.is_empty()
        && let Some((inferred, id)) = hermes_llm::split_model_prefix(&model)
        && let Some(provider) = hermes_llm::native_provider_slug(inferred)
            .or_else(|| (inferred == "google").then_some("google"))
    {
        provider_name = provider.to_owned();
        model = id.to_owned();
    }
    if provider_name.is_empty() && host_matches(&url, "api.openai.com") {
        provider_name = "openai".to_owned();
    }
    let mut bare = model.rsplit('/').next().unwrap_or("").to_owned();

    if hermes_llm::native_provider_slug(&provider_name) == Some("openai-codex") {
        return BillingRoute {
            provider: "openai-codex".to_owned(),
            model: hermes_llm::normalize_model_for_provider(&model, "openai-codex").into_owned(),
            base_url: url,
            billing_mode: BillingMode::SubscriptionIncluded,
        };
    }
    if provider_name == "openrouter" || host_matches(&url, "openrouter.ai") {
        return BillingRoute {
            provider: "openrouter".to_owned(),
            model,
            base_url: url,
            billing_mode: BillingMode::OfficialModelsApi,
        };
    }
    if provider_name == "nous" || host_matches(&url, "inference-api.nousresearch.com") {
        return BillingRoute {
            provider: "nous".to_owned(),
            model,
            base_url: if url.is_empty() {
                NOUS_DEFAULT_BASE_URL.to_owned()
            } else {
                url
            },
            billing_mode: BillingMode::OfficialModelsApi,
        };
    }

    let mut snapshot_provider: Option<&str> = SNAPSHOT_PROVIDER_ALIASES
        .iter()
        .find(|(alias, _)| *alias == provider_name)
        .map(|(_, canonical)| *canonical);
    if snapshot_provider.is_none() {
        if GOOGLE_PROVIDER_NAMES.contains(&provider_name.as_str())
            || host_matches(&url, "aiplatform.googleapis.com")
            || host_matches(&url, "generativelanguage.googleapis.com")
        {
            snapshot_provider = Some("google");
        } else if provider_name == "fireworks" || host_matches(&url, "api.fireworks.ai") {
            snapshot_provider = Some("fireworks");
        }
    }
    if let Some(snapshot_provider) = snapshot_provider {
        if snapshot_provider == "openai" && (url.is_empty() || host_matches(&url, "api.openai.com"))
        {
            bare = hermes_llm::normalize_model_for_provider(&model, "openai").into_owned();
        }
        return BillingRoute {
            provider: snapshot_provider.to_owned(),
            model: bare,
            base_url: url,
            billing_mode: BillingMode::OfficialDocsSnapshot,
        };
    }

    let host = url_hostname(&base_lower);
    if provider_name == "custom"
        || provider_name == "local"
        || host == "localhost"
        || host == "127.0.0.1"
    {
        return BillingRoute {
            provider: if provider_name.is_empty() {
                "custom".to_owned()
            } else {
                provider_name
            },
            model,
            base_url: url,
            billing_mode: BillingMode::Unknown,
        };
    }
    BillingRoute {
        provider: if provider_name.is_empty() {
            "unknown".to_owned()
        } else {
            provider_name
        },
        model: if model.is_empty() {
            String::new()
        } else {
            bare
        },
        base_url: url,
        billing_mode: BillingMode::Unknown,
    }
}

// ---------------------------------------------------------------------------
// Model-name normalization (Python `_MODEL_NORMALIZERS`)
// ---------------------------------------------------------------------------

const BEDROCK_REGION_PREFIXES: &[&str] = &[
    "global.", "us.", "eu.", "apac.", "ap.", "au.", "jp.", "ca.", "sa.", "me.", "af.",
];

fn strip_first_prefix(name: &str, prefixes: &[&str]) -> String {
    for prefix in prefixes {
        if let Some(rest) = name.strip_prefix(prefix) {
            return rest.to_owned();
        }
    }
    name.to_owned()
}

fn map_dotted_versions(name: &str) -> String {
    // `\d+\.\d+` -> `\1-\2` (single pass; versions here are short).
    let bytes: Vec<char> = name.chars().collect();
    let mut out = String::with_capacity(name.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == '.' && bytes[i + 1].is_ascii_digit() {
                out.extend(&bytes[start..i]);
                out.push('-');
                i += 1; // skip '.'
                continue;
            }
            out.extend(&bytes[start..i]);
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn normalize_bedrock_model_name(model: &str) -> String {
    let lowered = model.trim().to_ascii_lowercase();
    let mut name = map_dotted_versions(&strip_first_prefix(&lowered, BEDROCK_REGION_PREFIXES));
    // Trailers: `:\d+$`, `-v\d+$`, `-\d{8}$` (in Python order).
    if let Some(colon) = name.rfind(':') {
        let tail = &name[colon + 1..];
        if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
            name.truncate(colon);
        }
    }
    if let Some(vpos) = name.rfind("-v") {
        let tail = &name[vpos + 2..];
        if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
            name.truncate(vpos);
        }
    }
    if name.len() >= 9 {
        let cut = name.len() - 9;
        let tail = &name[cut..];
        if tail.starts_with('-') && tail[1..].chars().all(|c| c.is_ascii_digit()) {
            name.truncate(cut);
        }
    }
    name
}

fn normalize_anthropic_model_name(model: &str) -> String {
    let lowered = model.trim().to_ascii_lowercase();
    map_dotted_versions(&strip_first_prefix(&lowered, &["anthropic/"]))
}

fn lookup_official_docs_pricing(route: &BillingRoute) -> Option<PricingEntry> {
    let table = official_docs_pricing();
    let model = route.model.to_ascii_lowercase();
    if let Some(entry) = table.get(&(route.provider.clone(), model.clone())) {
        return Some(entry.clone());
    }
    let normalized = match route.provider.as_str() {
        "anthropic" => normalize_anthropic_model_name(&model),
        "bedrock" => normalize_bedrock_model_name(&model),
        _ => model.clone(),
    };
    if normalized != model {
        return table.get(&(route.provider.clone(), normalized)).cloned();
    }
    None
}

fn anthropic_fast_mode_entry(model: &str) -> Option<PricingEntry> {
    let table = anthropic_fast_pricing();
    let name = model.to_ascii_lowercase();
    if let Some(entry) = table.get(&("anthropic".to_owned(), name.clone())) {
        return Some(entry.clone());
    }
    let normalized = normalize_anthropic_model_name(&name);
    table.get(&("anthropic".to_owned(), normalized)).cloned()
}

fn openai_served_tier_entry(model: &str, tier: ServedTier, now_unix: i64) -> Option<PricingEntry> {
    if !GPT62_MODEL_IDS.contains(&model) {
        if tier == ServedTier::OpenAiUltrafast {
            return ultrafast_pricing()
                .get(&("openai".to_owned(), model.to_owned()))
                .cloned();
        }
        return None;
    }
    let base = official_docs_pricing()
        .get(&("openai".to_owned(), model.to_owned()))?
        .clone();
    let multiplier: i64 = match tier {
        ServedTier::OpenAiPriority => 2,
        ServedTier::OpenAiUltrafast => {
            if now_unix < GPT62_ULTRAFAST_DISCOUNT_END_UNIX {
                3
            } else {
                6
            }
        }
        _ => return None,
    };
    let scale = |rate: Option<Decimal>| rate.map(|r| r * Decimal::from(multiplier));
    let tier_label = match tier {
        ServedTier::OpenAiPriority => "priority",
        _ => "ultrafast",
    };
    let version = format!(
        "{}-{tier_label}-{multiplier}x",
        base.pricing_version.as_deref().unwrap_or("")
    );
    Some(PricingEntry {
        input_cost_per_million: scale(base.input_cost_per_million),
        output_cost_per_million: scale(base.output_cost_per_million),
        cache_read_cost_per_million: scale(base.cache_read_cost_per_million),
        cache_write_cost_per_million: scale(base.cache_write_cost_per_million),
        cache_write_1h_cost_per_million: scale(base.cache_write_1h_cost_per_million),
        input_cost_per_million_above: scale(base.input_cost_per_million_above),
        output_cost_per_million_above: scale(base.output_cost_per_million_above),
        cache_read_cost_per_million_above: scale(base.cache_read_cost_per_million_above),
        cache_write_cost_per_million_above: scale(base.cache_write_cost_per_million_above),
        pricing_version: Some(version),
        ..base
    })
}

/// Look up the bundled pricing entry for a route (Python
/// `get_pricing_entry` minus the live catalog fallbacks: OpenRouter
/// models API, endpoint `/models` metadata, and models.dev).
/// Subscription-included routes return the zero entry.
pub fn get_pricing_entry(
    model_name: &str,
    provider: Option<&str>,
    base_url: Option<&str>,
) -> Option<PricingEntry> {
    let route = resolve_billing_route(model_name, provider, base_url);
    if route.billing_mode == BillingMode::SubscriptionIncluded {
        return Some(included_entry());
    }
    if route.provider == "openrouter" || route.provider == "nous" {
        // Live models-API pricing lives with the metadata layer;
        // without it these routes have no bundled entry.
        return None;
    }
    lookup_official_docs_pricing(&route)
}

/// Whether bundled pricing data exists for this route (no dummy usage).
pub fn has_known_pricing(model_name: &str, provider: Option<&str>, base_url: Option<&str>) -> bool {
    get_pricing_entry(model_name, provider, base_url).is_some()
}

// ---------------------------------------------------------------------------
// Cost computation (Python `estimate_usage_cost` core)
// ---------------------------------------------------------------------------

/// Anthropic 1-hour cache-write multiplier over base input when the
/// catalog carries no 1h write rate of its own.
const ONE_HOUR_WRITE_MULTIPLIER: i64 = 2;
const CACHE_READ_UNAVAILABLE: &str = "cache-read pricing unavailable for route";
const CACHE_WRITE_UNAVAILABLE: &str = "cache-write pricing unavailable for route";

struct Bucket {
    tokens: u64,
    rate: Option<Decimal>,
    rate_above: Option<Decimal>,
    unavailable_note: &'static str,
}

fn cache_write_buckets(
    usage: &CanonicalUsage,
    entry: &PricingEntry,
) -> Vec<(u64, Option<Decimal>, Option<Decimal>)> {
    let one_hour = usage.cache_split().one_hour_write_tokens();
    if one_hour > 0 && entry.source == CostSource::ProviderModelsApi {
        let rate_1h = entry
            .cache_write_1h_cost_per_million
            .or(entry.cache_write_cost_per_million);
        return vec![
            (
                usage.cache_write_tokens - one_hour,
                entry.cache_write_cost_per_million,
                None,
            ),
            (one_hour, rate_1h, None),
        ];
    }
    if one_hour == 0 || entry.input_cost_per_million.is_none() {
        return vec![(
            usage.cache_write_tokens,
            entry.cache_write_cost_per_million,
            entry.cache_write_cost_per_million_above,
        )];
    }
    let input = entry.input_cost_per_million.unwrap();
    let above = entry
        .input_cost_per_million_above
        .map(|rate| rate * Decimal::from(ONE_HOUR_WRITE_MULTIPLIER));
    vec![
        (
            usage.cache_write_tokens - one_hour,
            entry.cache_write_cost_per_million,
            entry.cache_write_cost_per_million_above,
        ),
        (
            one_hour,
            Some(input * Decimal::from(ONE_HOUR_WRITE_MULTIPLIER)),
            above,
        ),
    ]
}

fn now_unix_seconds() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Estimate the USD cost of `usage` on the resolved route.
/// Mirrors Python's core loop: whole-request tier selection
/// (`prompt_tokens > tier_threshold`), per-bucket rates with
/// `*_above` fallback to base, cache-write TTL buckets, optional
/// per-request cost, subscription-included short circuit, and the
/// `unknown` sentinel when a token-bearing bucket has no rate.
pub fn estimate_usage_cost(
    model_name: &str,
    usage: &CanonicalUsage,
    provider: Option<&str>,
    base_url: Option<&str>,
    served: ServedTier,
) -> CostResult {
    let route = resolve_billing_route(model_name, provider, base_url);
    if route.billing_mode == BillingMode::SubscriptionIncluded {
        return CostResult::included();
    }

    let mut entry = match get_pricing_entry(model_name, provider, base_url) {
        Some(entry) => entry,
        None => return CostResult::unknown(CostSource::None, &[]),
    };

    if route.provider == "anthropic" && served == ServedTier::AnthropicFast {
        match anthropic_fast_mode_entry(&route.model) {
            Some(fast) => entry = fast,
            None => {
                return CostResult::unknown(
                    CostSource::OfficialDocsSnapshot,
                    &["fast-mode pricing unavailable for model"],
                );
            }
        }
    }

    if route.provider == "openai"
        && (served == ServedTier::OpenAiUltrafast || served == ServedTier::OpenAiPriority)
    {
        match openai_served_tier_entry(&route.model, served, now_unix_seconds()) {
            Some(served_entry) => entry = served_entry,
            None if served == ServedTier::OpenAiUltrafast => {
                return CostResult::unknown(
                    CostSource::OfficialDocsSnapshot,
                    &["ultrafast pricing unavailable for model"],
                );
            }
            None => {}
        }
    }

    let above = entry
        .tier_threshold_tokens
        .is_some_and(|threshold| usage.prompt_tokens() > threshold);

    let mut buckets: Vec<Bucket> = vec![
        Bucket {
            tokens: usage.input_tokens,
            rate: entry.input_cost_per_million,
            rate_above: entry.input_cost_per_million_above,
            unavailable_note: "",
        },
        Bucket {
            tokens: usage.output_tokens,
            rate: entry.output_cost_per_million,
            rate_above: entry.output_cost_per_million_above,
            unavailable_note: "",
        },
        Bucket {
            tokens: usage.cache_read_tokens,
            rate: entry.cache_read_cost_per_million,
            rate_above: entry.cache_read_cost_per_million_above,
            unavailable_note: CACHE_READ_UNAVAILABLE,
        },
    ];
    for (tokens, rate, rate_above) in cache_write_buckets(usage, &entry) {
        buckets.push(Bucket {
            tokens,
            rate,
            rate_above,
            unavailable_note: CACHE_WRITE_UNAVAILABLE,
        });
    }

    let mut amount = ZERO;
    for bucket in buckets {
        let rate = if above && bucket.rate_above.is_some() {
            bucket.rate_above
        } else {
            bucket.rate
        };
        match rate {
            None => {
                if bucket.tokens > 0 {
                    let notes: &[&str] = if bucket.unavailable_note.is_empty() {
                        &[]
                    } else {
                        &[bucket.unavailable_note]
                    };
                    return CostResult::unknown(entry.source, notes);
                }
            }
            Some(rate) => {
                amount += Decimal::from(bucket.tokens) * rate / Decimal::from(ONE_MILLION);
            }
        }
    }
    if let Some(request_cost) = entry.request_cost
        && usage.request_count > 0
    {
        amount += Decimal::from(usage.request_count) * request_cost;
    }

    let mut notes: Vec<String> = Vec::new();
    let (status, label) = if entry.source == CostSource::None && amount == ZERO {
        notes.push(INCLUDED_NOTE.to_owned());
        (CostStatus::Included, "included".to_owned())
    } else {
        (CostStatus::Estimated, format_cost_label(amount))
    };
    if route.provider == "openrouter" {
        notes.push("OpenRouter cost is estimated from the models API until reconciled.".to_owned());
    }

    CostResult {
        amount_usd: Some(amount),
        status,
        source: entry.source,
        label,
        pricing_version: entry.pricing_version.clone(),
        notes,
    }
}

/// Round half-to-even at `dp` decimal places (Python `Decimal`
/// formatting uses ROUND_HALF_EVEN; `rust_decimal`'s `round_dp` is
/// half-away, so the sub-cent label needs this exact rule).
fn round_half_even(amount: Decimal, dp: u32) -> Decimal {
    if amount < ZERO {
        return -round_half_even(-amount, dp);
    }
    let scale = Decimal::from(10_i64.pow(dp));
    let scaled = amount * scale;
    let truncated = scaled.trunc();
    let remainder = scaled - truncated;
    let half = Decimal::from_str("0.5").expect("literal");
    let round_up = if remainder > half {
        true
    } else if remainder == half {
        // Tie: round to even last digit.
        truncated % Decimal::from(2) != ZERO
    } else {
        false
    };
    let quanta = if round_up {
        truncated + Decimal::ONE
    } else {
        truncated
    };
    quanta / scale
}

/// Cost display label (Python `format_cost_label`): zero -> `$0.00`;
/// sub-cent -> 4dp, never a zero-looking label; else 2dp.
pub fn format_cost_label(amount: Decimal) -> String {
    if amount == ZERO {
        return "$0.00".to_owned();
    }
    let threshold = dec_str(SUBCENT_THRESHOLD);
    if amount < threshold {
        let rounded = round_half_even(amount, 4);
        if rounded == ZERO {
            return "~$<0.0001".to_owned();
        }
        return format!("~${:.4}", round_half_even(amount, 4));
    }
    format!("~${:.2}", round_half_even(amount, 2))
}

// ---------------------------------------------------------------------------
// Provider usage normalization (Python `normalize_usage`)
// ---------------------------------------------------------------------------

type Path = &'static [&'static str];

const ANTHROPIC_SHAPE: [Path; 4] = [
    &["input_tokens"],
    &["output_tokens"],
    &["cache_read_input_tokens"],
    &["cache_creation_input_tokens"],
];
const CODEX_SHAPE: [Path; 4] = [
    &["input_tokens"],
    &["output_tokens"],
    &["input_tokens_details", "cached_tokens"],
    &["input_tokens_details", "cache_write_tokens"],
];
const CODEX_WRITE_FALLBACK: Path = &["input_tokens_details", "cache_creation_tokens"];
const CHAT_SHAPE: [Path; 4] = [
    &["prompt_tokens"],
    &["completion_tokens"],
    &["prompt_tokens_details", "cached_tokens"],
    &["prompt_tokens_details", "cache_write_tokens"],
];
const CHAT_PROMPT_FALLBACK: Path = &["input_tokens"];
const CHAT_COMPLETION_FALLBACK: Path = &["output_tokens"];
const CHAT_CACHE_READ_FALLBACKS: [Path; 3] = [
    &["cache_read_input_tokens"],
    &["prompt_cache_hit_tokens"],
    &["cached_tokens"],
];
const CHAT_CACHE_WRITE_FALLBACKS: [Path; 3] = [
    &["prompt_tokens_details", "cache_creation_input_tokens"],
    &["cache_creation_input_tokens"],
    &["cache_write_tokens"],
];
const REASONING_PATHS: [Path; 3] = [
    &["output_tokens_details", "reasoning_tokens"],
    &["completion_tokens_details", "reasoning_tokens"],
    &["output_tokens_details", "thinking_tokens"],
];
const CACHE_WRITE_TIER_PATHS: [(&str, Path); 4] = [
    ("5m", &["cache_creation", "ephemeral_5m_input_tokens"]),
    ("1h", &["cache_creation", "ephemeral_1h_input_tokens"]),
    (
        "30m",
        &[
            "input_tokens_details",
            "cache_write_tokens_details",
            "ttl_30m_tokens",
        ],
    ),
    (
        "12h",
        &[
            "input_tokens_details",
            "cache_write_tokens_details",
            "ttl_12h_tokens",
        ],
    ),
];

/// Non-negative int at a JSON path (Python `_usage_field`): any
/// missing hop, non-numeric leaf, or negative counter reads as 0.
fn usage_field(value: &serde_json::Value, path: Path) -> u64 {
    let mut current = value;
    for hop in path {
        match current.as_object().and_then(|obj| obj.get(*hop)) {
            Some(next) => current = next,
            None => return 0,
        }
    }
    _nonnegative_int(current)
}

fn _nonnegative_int(value: &serde_json::Value) -> u64 {
    match value {
        serde_json::Value::Number(number) => {
            if let Some(unsigned) = number.as_u64() {
                unsigned
            } else if let Some(signed) = number.as_i64() {
                u64::try_from(signed).unwrap_or(0)
            } else if let Some(float) = number.as_f64() {
                if float.is_finite() && float > 0.0 {
                    float as u64
                } else {
                    0
                }
            } else {
                0
            }
        }
        serde_json::Value::String(text) => text.trim().parse::<u64>().unwrap_or(0),
        _ => 0,
    }
}

/// First non-zero value across candidate paths (Python
/// `_first_nonzero`).
fn first_nonzero(value: &serde_json::Value, paths: &[Path]) -> u64 {
    for path in paths {
        let found = usage_field(value, path);
        if found > 0 {
            return found;
        }
    }
    0
}

/// Non-zero `(tier, tokens)` cache-write grants a usage object proved
/// (Python `cache_write_tiers`).
pub fn cache_write_tiers(value: &serde_json::Value) -> Vec<(String, u64)> {
    let mut tiers = Vec::new();
    for (tier, path) in CACHE_WRITE_TIER_PATHS {
        let tokens = usage_field(value, path);
        if tokens > 0 {
            tiers.push((tier.to_owned(), tokens));
        }
    }
    tiers
}

/// Normalize a raw provider usage object into canonical buckets.
/// Anthropic shape reports uncached input directly; Chat/Codex
/// totals include cache buckets, which are subtracted back out
/// (clamped at zero) so `input_tokens` never carries cache tokens.
pub fn normalize_usage(value: &serde_json::Value, shape: UsageShape) -> CanonicalUsage {
    if value.is_null() || (value.is_object() && value.as_object().is_some_and(|o| o.is_empty())) {
        return CanonicalUsage::default();
    }
    let (prompt_total, output_tokens, cache_read_tokens, cache_write_tokens) = match shape {
        UsageShape::AnthropicMessages => (
            usage_field(value, ANTHROPIC_SHAPE[0]),
            usage_field(value, ANTHROPIC_SHAPE[1]),
            usage_field(value, ANTHROPIC_SHAPE[2]),
            usage_field(value, ANTHROPIC_SHAPE[3]),
        ),
        UsageShape::CodexResponses => {
            let write = first_nonzero(value, &[CODEX_SHAPE[3], CODEX_WRITE_FALLBACK]);
            (
                usage_field(value, CODEX_SHAPE[0]),
                usage_field(value, CODEX_SHAPE[1]),
                usage_field(value, CODEX_SHAPE[2]),
                write,
            )
        }
        UsageShape::ChatCompletions => {
            let prompt = first_nonzero(value, &[CHAT_SHAPE[0], CHAT_PROMPT_FALLBACK]);
            let completion = first_nonzero(value, &[CHAT_SHAPE[1], CHAT_COMPLETION_FALLBACK]);
            let read = {
                let mut paths = vec![CHAT_SHAPE[2]];
                paths.extend(CHAT_CACHE_READ_FALLBACKS.iter().copied());
                first_nonzero(value, &paths)
            };
            let write = {
                let mut paths = vec![CHAT_SHAPE[3]];
                paths.extend(CHAT_CACHE_WRITE_FALLBACKS.iter().copied());
                first_nonzero(value, &paths)
            };
            (prompt, completion, read, write)
        }
    };
    let input_tokens = if shape == UsageShape::AnthropicMessages {
        prompt_total
    } else {
        prompt_total.saturating_sub(cache_read_tokens.saturating_add(cache_write_tokens))
    };
    CanonicalUsage {
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        reasoning_tokens: first_nonzero(value, &REASONING_PATHS),
        request_count: 1,
        cache_write_by_ttl: cache_write_tiers(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn usage(input: u64, output: u64, read: u64, write: u64) -> CanonicalUsage {
        CanonicalUsage {
            input_tokens: input,
            output_tokens: output,
            cache_read_tokens: read,
            cache_write_tokens: write,
            reasoning_tokens: 0,
            request_count: 1,
            cache_write_by_ttl: Vec::new(),
        }
    }

    fn amount(model: &str, usage: &CanonicalUsage, provider: &str) -> Option<Decimal> {
        estimate_usage_cost(model, usage, Some(provider), None, ServedTier::Standard).amount_usd
    }

    // Vectors derived from Python tests/agent/test_usage_pricing.py.

    #[test]
    fn helium_aliases_bill_uncached_output_and_cached_input_on_google_routes() {
        let tokens = usage(1_000_000, 1_000_000, 1_000_000, 0);
        for alias in ["gemini-helium", "gemini-4-helium"] {
            for (model, provider) in [
                (alias.to_owned(), "gemini"),
                (alias.to_owned(), "google-ai-studio"),
                (format!("google/{alias}"), "vertex"),
                (format!("google/{alias}"), "google-vertex"),
            ] {
                let cost = estimate_usage_cost(
                    &model,
                    &tokens,
                    Some(provider),
                    None,
                    ServedTier::Standard,
                );
                assert_eq!(cost.status, CostStatus::Estimated, "{provider}/{model}");
                assert_eq!(cost.source, CostSource::OfficialDocsSnapshot);
                assert_eq!(
                    cost.amount_usd,
                    Some(dec_str("9.075")),
                    "{provider}/{model}"
                );
                assert_eq!(
                    amount(&model, &usage(1_000_000, 0, 0, 0), provider),
                    Some(dec_str("1.50")),
                    "{provider}/{model} input"
                );
                assert_eq!(
                    amount(&model, &usage(0, 1_000_000, 0, 0), provider),
                    Some(dec_str("7.50")),
                    "{provider}/{model} output"
                );
                assert_eq!(
                    amount(&model, &usage(0, 0, 1_000_000, 0), provider),
                    Some(dec_str("0.075")),
                    "{provider}/{model} cache read"
                );
            }
        }
    }

    #[test]
    fn gemini_31_pro_tier_threshold_boundary() {
        // At threshold still base rates ("> 200k" bills higher).
        assert_eq!(
            amount("gemini-3.1-pro", &usage(100_000, 10_000, 0, 0), "google"),
            Some(dec_str("0.32"))
        );
        assert_eq!(
            amount("gemini-3.1-pro", &usage(200_000, 10_000, 0, 0), "google"),
            Some(dec_str("0.52"))
        );
        // Above: whole request at tier rates (250k*$4/M + 10k*$18/M).
        assert_eq!(
            amount("gemini-3.1-pro", &usage(250_000, 10_000, 0, 0), "google"),
            Some(dec_str("1.18"))
        );
    }

    #[test]
    fn gemini_cache_read_counts_toward_tier() {
        // prompt = 250k > 200k -> 150k*$4/M + 100k*$0.40/M.
        assert_eq!(
            amount("gemini-3.1-pro", &usage(150_000, 0, 100_000, 0), "google"),
            Some(dec_str("0.64"))
        );
    }

    #[test]
    fn gemini_25_pro_missing_tier_cache_rate_falls_back_to_base() {
        assert_eq!(
            amount("gemini-2.5-pro", &usage(250_000, 10_000, 0, 0), "google"),
            Some(dec_str("0.775"))
        );
        assert_eq!(
            amount("gemini-2.5-pro", &usage(150_000, 0, 100_000, 0), "google"),
            Some(dec_str("0.3875"))
        );
    }

    #[test]
    fn astra_whole_request_tier_includes_cache_writes() {
        let below = usage(100_000, 10_000, 10_000, 10_000);
        let above_usage = usage(100_000, 10_000, 100_000, 100_001);
        let below_cost = amount("gpt-6-astra", &below, "openai").unwrap();
        let above_cost = amount("gpt-6-astra", &above_usage, "openai").unwrap();
        // Above rates: input 20, output 75, read 2.00, write 25 per 1M.
        let expected_above = (dec_str("100000") * dec_str("20.00")
            + dec_str("10000") * dec_str("75.00")
            + dec_str("100000") * dec_str("2.00")
            + dec_str("100001") * dec_str("25.00"))
            / dec_str("1000000");
        assert_eq!(above_cost, expected_above);
        assert!(below_cost < above_cost);
    }

    #[test]
    fn anthropic_cache_write_1h_bills_at_double_input() {
        // claude-opus-4-8: input $5/M, write5m $6.25/M; 1h writes at 2x input = $10/M.
        let mut u = usage(0, 0, 0, 10_000);
        u.cache_write_by_ttl = vec![("1h".to_owned(), 4_000)];
        // 6000*$6.25/M + 4000*$10/M = 0.0375 + 0.04
        assert_eq!(
            amount("claude-opus-4-8", &u, "anthropic"),
            Some(dec_str("0.0775"))
        );
        // Without tier detail every write bills at the 5m rate.
        assert_eq!(
            amount("claude-opus-4-8", &usage(0, 0, 0, 10_000), "anthropic"),
            Some(dec_str("0.0625"))
        );
        // Cache read is its own bucket at $0.50/M, never input $5/M.
        assert_eq!(
            amount("claude-opus-4-8", &usage(0, 0, 1_000_000, 0), "anthropic"),
            Some(dec_str("0.5"))
        );
    }

    #[test]
    fn unknown_when_bucket_has_no_rate_and_included_on_subscription() {
        let result = estimate_usage_cost(
            "gpt-4o",
            &usage(1_000, 100, 0, 500),
            Some("openai"),
            None,
            ServedTier::Standard,
        );
        // gpt-4o snapshot has no cache-write rate -> unknown sentinel.
        assert_eq!(result.status, CostStatus::Unknown);
        assert_eq!(result.amount_usd, None);
        assert_eq!(result.label, "n/a");

        let included = estimate_usage_cost(
            "gpt-5.4-mini",
            &usage(1_000, 500, 0, 0),
            Some("openai-codex"),
            None,
            ServedTier::Standard,
        );
        assert_eq!(included.status, CostStatus::Included);
        assert_eq!(included.amount_usd, Some(ZERO));
        assert!(included.notes.iter().any(|n| n.contains("subscription")));
    }

    #[test]
    fn unknown_model_is_unknown_never_fabricated() {
        let result = estimate_usage_cost(
            "no-such-model-xyz",
            &usage(1_000, 100, 0, 0),
            Some("openai"),
            None,
            ServedTier::Standard,
        );
        assert_eq!(result.status, CostStatus::Unknown);
        assert_eq!(result.amount_usd, None);
    }

    #[test]
    fn openai_ultrafast_and_anthropic_fast_served_tiers() {
        // gpt-6.1-sol ultrafast table: input $12/M.
        let ultra = estimate_usage_cost(
            "gpt-6.1-sol",
            &usage(1_000_000, 0, 0, 0),
            Some("openai"),
            None,
            ServedTier::OpenAiUltrafast,
        );
        // 1M input tokens cross the 272k whole-request tier, so the
        // ultrafast above-tier input rate ($24/M) prices the request.
        assert_eq!(ultra.amount_usd, Some(dec_str("24.00")));
        let ultra_below = estimate_usage_cost(
            "gpt-6.1-sol",
            &usage(100_000, 0, 0, 0),
            Some("openai"),
            None,
            ServedTier::OpenAiUltrafast,
        );
        assert_eq!(ultra_below.amount_usd, Some(dec_str("1.20")));
        // claude-opus-4-8 fast mode: input $10/M.
        let fast = estimate_usage_cost(
            "claude-opus-4-8",
            &usage(1_000_000, 0, 0, 0),
            Some("anthropic"),
            None,
            ServedTier::AnthropicFast,
        );
        assert_eq!(fast.amount_usd, Some(dec_str("10.00")));
        // Fast mode for a model without a fast row -> unknown.
        let missing = estimate_usage_cost(
            "claude-haiku-4-5",
            &usage(1_000, 0, 0, 0),
            Some("anthropic"),
            None,
            ServedTier::AnthropicFast,
        );
        assert_eq!(missing.status, CostStatus::Unknown);
    }

    #[test]
    fn format_cost_label_vectors() {
        assert_eq!(format_cost_label(dec_str("0")), "$0.00");
        assert_eq!(format_cost_label(dec_str("0.004640")), "~$0.0046");
        assert_eq!(format_cost_label(dec_str("0.01")), "~$0.01");
        assert_eq!(format_cost_label(dec_str("1.23")), "~$1.23");
        assert_eq!(format_cost_label(dec_str("0.00004")), "~$<0.0001");
        // Half-even boundary: 0.00005 rounds to 0.0000 at 4dp.
        assert_eq!(format_cost_label(dec_str("0.00005")), "~$<0.0001");
        assert_eq!(format_cost_label(dec_str("0.00015")), "~$0.0002");
    }

    #[test]
    fn route_resolution_aliases_and_subscription() {
        let codex = resolve_billing_route("gpt-x", Some("openai-codex"), None);
        assert_eq!(codex.billing_mode, BillingMode::SubscriptionIncluded);
        let direct = resolve_billing_route(
            "gpt-4o",
            Some("openai-api"),
            Some("https://api.openai.com/v1"),
        );
        assert_eq!(direct.provider, "openai");
        assert_eq!(direct.billing_mode, BillingMode::OfficialDocsSnapshot);
        let inferred = resolve_billing_route("anthropic/claude-opus-4-8", None, None);
        assert_eq!(inferred.provider, "anthropic");
        assert_eq!(inferred.model, "claude-opus-4-8");
        let variant = resolve_billing_route("gpt-6.1-sol-900k", Some("openai"), None);
        assert_eq!(variant.model, "gpt-6.1-sol");
        let local =
            resolve_billing_route("llama", Some("custom"), Some("http://127.0.0.1:11434/v1"));
        assert_eq!(local.billing_mode, BillingMode::Unknown);
    }

    #[test]
    fn direct_openai_pricing_matches_native_and_qualified_model_ids() {
        let base = Some("https://api.openai.com/v1");
        let bare = get_pricing_entry("gpt-6.2-sol", Some("openai"), base).unwrap();
        for model in [
            "gpt-6.2-sol",
            "OpenAI/gpt-6.2-sol",
            "openai-api:gpt-6.2-sol",
        ] {
            assert_eq!(get_pricing_entry(model, None, base), Some(bare.clone()));
            assert_eq!(
                get_pricing_entry(model, Some("openai-api"), base),
                Some(bare.clone())
            );
        }
    }

    #[test]
    fn bedrock_and_dotted_anthropic_names_normalize() {
        // Bedrock region-prefixed dotted id resolves to the bare snapshot row.
        // bedrock us.anthropic.claude-opus-4.8 -> anthropic.claude-opus-4-8 snapshot $5/M.
        assert_eq!(
            amount(
                "us.anthropic.claude-opus-4-8-v1:0",
                &usage(1_000_000, 0, 0, 0),
                "bedrock"
            ),
            Some(dec_str("5.00"))
        );
        // Dotted anthropic id normalizes 4.8 -> 4-8.
        assert_eq!(
            amount("claude-opus-4.8", &usage(1_000_000, 0, 0, 0), "anthropic"),
            Some(dec_str("5.00"))
        );
    }

    #[test]
    fn normalize_chat_subtracts_cache_buckets_from_input() {
        // DeepSeek native hit/miss shape (Python test vector).
        let raw = json!({
            "prompt_tokens": 2000, "completion_tokens": 400,
            "prompt_cache_hit_tokens": 1500, "prompt_cache_miss_tokens": 500
        });
        let normalized = normalize_usage(&raw, UsageShape::ChatCompletions);
        assert_eq!(normalized.cache_read_tokens, 1500);
        assert_eq!(normalized.input_tokens, 500);
        assert_eq!(normalized.output_tokens, 400);
        assert_eq!(normalized.prompt_tokens(), 2000);
    }

    #[test]
    fn normalize_anthropic_reports_input_directly() {
        let raw = json!({
            "input_tokens": 100, "output_tokens": 50,
            "cache_read_input_tokens": 900, "cache_creation_input_tokens": 200,
            "cache_creation": {"ephemeral_1h_input_tokens": 120, "ephemeral_5m_input_tokens": 80}
        });
        let normalized = normalize_usage(&raw, UsageShape::AnthropicMessages);
        assert_eq!(
            normalized.input_tokens, 100,
            "uncached input, cache never folded in"
        );
        assert_eq!(normalized.cache_split().one_hour_write_tokens(), 120);
        assert_eq!(normalized.prompt_tokens(), 1200);
    }

    #[test]
    fn normalize_codex_reads_nested_cache_write_and_reasoning() {
        let raw = json!({
            "input_tokens": 3000, "output_tokens": 700,
            "input_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 300},
            "output_tokens_details": {"reasoning_tokens": 250}
        });
        let normalized = normalize_usage(&raw, UsageShape::CodexResponses);
        assert_eq!(normalized.input_tokens, 700);
        assert_eq!(normalized.cache_read_tokens, 2000);
        assert_eq!(normalized.cache_write_tokens, 300);
        assert_eq!(normalized.reasoning_tokens, 250);
    }

    #[test]
    fn normalize_clamps_negatives_and_inconsistent_totals() {
        let raw = json!({"prompt_tokens": -5, "completion_tokens": 10});
        let normalized = normalize_usage(&raw, UsageShape::ChatCompletions);
        assert_eq!(normalized.input_tokens, 0);
        assert_eq!(normalized.output_tokens, 10);
        let raw2 = json!({
            "prompt_tokens": 100, "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 500}
        });
        let clamped = normalize_usage(&raw2, UsageShape::ChatCompletions);
        assert_eq!(
            clamped.input_tokens, 0,
            "cache > total clamps input to 0, never negative"
        );
    }

    #[test]
    fn usage_add_drops_tier_detail_and_sums_requests() {
        let mut a = usage(1, 2, 3, 4);
        a.cache_write_by_ttl = vec![("1h".to_owned(), 4)];
        let b = usage(10, 20, 30, 40);
        let summed = a + b;
        assert_eq!(summed.input_tokens, 11);
        assert_eq!(summed.cache_read_tokens, 33);
        assert_eq!(summed.request_count, 2);
        assert!(summed.cache_write_by_ttl.is_empty());
    }

    #[test]
    fn snapshot_row_count_matches_python_tables() {
        // Guards against accidental row loss when the data file is regenerated.
        assert_eq!(official_docs_pricing().len(), 110);
        assert_eq!(ultrafast_pricing().len(), 2);
        assert_eq!(anthropic_fast_pricing().len(), 5);
        assert!(has_known_pricing("gpt-4o", Some("openai"), None));
        assert!(!has_known_pricing("nope-model", Some("openai"), None));
    }
}
