//! Live per-provider model listing shared by the TUI `/model`
//! picker, the CLI `hermes model` command, and the dashboard
//! model-options handler.
//!
//! The effective provider lists its real models when a key is
//! configured (OpenAI `GET /v1/models`, Anthropic `GET /v1/models`);
//! every failure falls back fail-soft to the curated built-in list
//! with an honest `(live list unavailable: <reason>)` notice — a
//! live label is never faked. Codex has no public list endpoint, so
//! its built-in names are labelled as such. Vertex uses an explicitly
//! curated list because its endpoint has no model-list route. Other
//! providers get an honest no-live-catalog subset (the current model).
//! Key values never appear in notices or errors: HTTP failures
//! report the status code only, and transport failures report a
//! kind (`connection failed`, `request timed out`, …) — never the
//! raw reqwest error, whose display embeds the request URL.
//!
//! Credentialed catalog fetches never follow redirects
//! (`Policy::none()` on both clients): reqwest strips
//! `Authorization` cross-origin but keeps Anthropic's `x-api-key`,
//! so a redirect must fail honestly to the curated fallback rather
//! than forward the key. Base URLs carrying userinfo or naming a
//! cloud-metadata endpoint are refused before any request
//! (loopback bases stay allowed for tests and local proxies).

use crate::anthropic::ANTHROPIC_VERSION;
use std::net::IpAddr;
use std::time::{Duration, Instant};

/// Timeout for one live model-list request, in seconds.
pub const MODEL_LIST_FETCH_TIMEOUT_SECS: u64 = 10;

/// Total wall-clock deadline for one whole live catalog listing,
/// across every page, in seconds. The per-request timeout above
/// bounds a single page; without this cap, twenty Anthropic pages
/// could stack twenty per-request waits into minutes.
pub const MODEL_CATALOG_DEADLINE_SECS: u64 = 30;

/// Hard cap on one catalog page response body, in bytes. A page of
/// model ids is never legitimately near this; the cap bounds parse
/// memory on a hostile or broken endpoint (enforced while reading,
/// not after the body is buffered).
pub const MODEL_CATALOG_MAX_PAGE_BYTES: usize = 2 * 1024 * 1024;

/// Built-in OpenAI model names with context windows, shown when no
/// live list is reachable (or its entries' windows are otherwise
/// known). These were the CLI's `KNOWN_MODELS` table; the CLI now
/// aliases this constant so there is exactly one copy.
pub const OPENAI_CURATED_MODELS: &[(&str, usize)] = &[
    ("gpt-4o-mini", 128_000),
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("gpt-4.1-mini", 128_000),
    ("gpt-4.1", 128_000),
    ("gpt-4.1-nano", 1_048_576),
    ("o1-preview", 128_000),
    ("o1-mini", 128_000),
    ("o1", 200_000),
    ("o3-mini", 200_000),
    ("o3", 200_000),
    ("o4-mini", 200_000),
];

/// Maximum Anthropic `/v1/models` pages fetched per listing
/// (upstream `_ANTHROPIC_MODELS_MAX_PAGES`).
pub const ANTHROPIC_MODELS_MAX_PAGES: usize = 20;

/// Anthropic curated names (upstream
/// `hermes_cli/models_catalog_static.py` `anthropic` row, current
/// generation first), shown when no live list is reachable.
/// Context windows are not asserted here; a live listing carries
/// none either.
pub const ANTHROPIC_CURATED_MODELS: &[&str] = &[
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-fable-5",
    "claude-opus-5-6",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-6",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-opus-4-5-20251101",
    "claude-sonnet-4-5-20250929",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-haiku-4-5-20251001",
];

/// Vertex's OpenAI-compatible endpoint has no model-list route. This
/// curated snapshot follows Python `models_catalog_static.py`; availability
/// depends on the configured project and region. The cheaper default stays first.
pub const VERTEX_CURATED_MODELS: &[&str] = &[
    "google/gemini-3.8-flash",
    "google/gemini-4-neon",
    "google/gemini-helium",
    "google/gemini-4-hydrogen",
    "google/gemini-4-carbon",
    "google/gemini-4-argon",
    "google/gemini-3.7-flash",
    "google/gemini-3.1-pro-preview",
    "google/gemini-3-pro-preview",
    "google/gemini-3.6-flash",
    "google/gemini-3.5-flash",
    "google/gemini-3.5-flash-lite",
    "google/gemini-3-flash-preview",
    "google/gemini-3.1-flash-lite-preview",
    "google/gemini-3.1-flash-lite",
];

/// Built-in Codex model names, mirroring upstream Python's
/// `DEFAULT_CODEX_MODELS` offline fallback (slugs the ChatGPT
/// Codex OAuth backend accepts). There is no public list
/// endpoint, so this list is always labelled built-in.
pub const CODEX_CURATED_MODELS: &[&str] = &[
    "gpt-6-sol",
    "gpt-6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
];

/// Where a listing's models came from. The label is user-facing
/// and is printed next to the list by every consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSource {
    /// Fetched live from the provider's models endpoint.
    Live,
    /// Built-in curated names (no live list this run).
    Curated,
    /// Provider has no public list endpoint; built-in names only.
    BuiltIn,
}

impl ModelSource {
    pub fn label(self) -> &'static str {
        match self {
            ModelSource::Live => "live",
            ModelSource::Curated => "curated",
            ModelSource::BuiltIn => "built-in",
        }
    }
}

/// One listed model: its wire id plus a context window when the
/// listing source knows one (endpoint-reported on live lists, or
/// a curated OpenAI entry on the official OpenAI route only;
/// otherwise absent — never fabricated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListedModel {
    pub id: String,
    pub context_length: Option<usize>,
}

/// The model list for one effective provider, with its source and
/// an optional honest notice (live-failure reason, built-in label,
/// or no-live-catalog statement).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelListing {
    /// Normalized provider slug the listing belongs to.
    pub provider: String,
    pub source: ModelSource,
    pub models: Vec<ListedModel>,
    pub notice: Option<String>,
}

/// Provider slugs whose wires expose a list endpoint this build
/// speaks live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiveWire {
    OpenAi,
    Anthropic,
}

fn live_wire_for(provider_slug: &str) -> Option<LiveWire> {
    match provider_slug {
        "openai" | "openai-api" => Some(LiveWire::OpenAi),
        "anthropic" | "claude" => Some(LiveWire::Anthropic),
        _ => None,
    }
}

/// Models-endpoint URL for a provider base: strip a trailing
/// `/chat/completions` or `/responses`, then append `/models` to a `/v1` base or `/v1/models` otherwise.
fn models_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let base = trimmed
        .strip_suffix("/chat/completions")
        .or_else(|| trimmed.strip_suffix("/responses"))
        .unwrap_or(trimmed);
    if base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1/models")
    }
}

/// Hostnames that name a cloud metadata service directly (the
/// name-based complement to the literal-IP checks below; mirrors
/// `hermes-media`'s `validate_base_url` metadata rule, widened to
/// the `169.254.0.0/16` range and the Alibaba metadata address).
const CLOUD_METADATA_HOSTNAMES: &[&str] =
    &["metadata.google.internal", "metadata.goog", "metadata"];

/// Refuse a catalog base URL that carries userinfo or targets a
/// cloud-metadata endpoint, before any request is made. Loopback
/// bases (IP literals and `localhost` names) are explicitly allowed
/// — tests and local proxies are a documented feature — so only the
/// metadata literals/names are refused, not private ranges in
/// general. Error text is static: it never echoes the base URL, so
/// credentials stored in it cannot surface in a notice.
///
/// Residual: a DNS name that *resolves* to a metadata address is not
/// caught here (no resolver pinning at this layer, same as
/// `validate_base_url`); redirect policy `none` closes the
/// redirect-steered variant of that hole.
fn validate_catalog_base_url(base_url: &str) -> Result<(), String> {
    let trimmed = base_url.trim();
    let Some(rest) = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
    else {
        return Err("provider base URL must be http(s)".to_string());
    };
    if rest.is_empty() || rest.chars().any(|c| c.is_whitespace()) {
        return Err("provider base URL host is invalid".to_string());
    }
    if rest.contains('@') {
        return Err("provider base URL must not contain userinfo".to_string());
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return Err("provider base URL host is invalid".to_string());
    }
    let host: &str = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host = host.to_lowercase();
    if host.is_empty() {
        return Err("provider base URL host is invalid".to_string());
    }
    if CLOUD_METADATA_HOSTNAMES.contains(&host.as_str())
        || host.ends_with(".metadata.google.internal")
    {
        return Err("provider base URL targets a cloud metadata endpoint".to_string());
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        let is_metadata = match ip {
            IpAddr::V4(v4) => {
                let octets = v4.octets();
                // 169.254.0.0/16 link-local (AWS/GCP/Azure IMDS lives
                // at 169.254.169.254) and the Alibaba metadata host.
                (octets[0] == 169 && octets[1] == 254) || octets == [100, 100, 100, 200]
            }
            IpAddr::V6(v6) => {
                // fd00:ec2::254 — the IPv6 IMDS address.
                let seg = v6.segments();
                seg[0] == 0xfd00 && seg[1] == 0x0ec2 && seg[2..] == [0, 0, 0, 0, 0, 0x254]
            }
        };
        if is_metadata {
            return Err("provider base URL targets a cloud metadata endpoint".to_string());
        }
    }
    Ok(())
}

/// Kind-only text for a reqwest failure. The raw error display
/// embeds the request URL (`error sending request for url (…)`),
/// which for a configured base could carry userinfo credentials —
/// notices must never contain it, so failures are classified to a
/// status/kind here and the original is dropped.
fn catalog_error_kind(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        "request timed out".to_string()
    } else if e.is_redirect() {
        "redirect refused".to_string()
    } else if let Some(status) = e.status() {
        format!("HTTP {}", status.as_u16())
    } else if e.is_connect() {
        "connection failed".to_string()
    } else if e.is_dns() {
        "DNS resolution failed".to_string()
    } else if e.is_body() || e.is_decode() {
        "response body failed".to_string()
    } else {
        "request failed".to_string()
    }
}

/// Remaining budget until `deadline`, or `None` once it has passed
/// (a zero budget is exhaustion, not a request).
fn remaining_before(deadline: Instant) -> Option<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
}

/// Per-request timeout for the next page: the smaller of the
/// per-request cap and the remaining total-deadline budget.
fn page_request_timeout(deadline: Instant) -> Option<Duration> {
    let per_request = Duration::from_secs(MODEL_LIST_FETCH_TIMEOUT_SECS);
    remaining_before(deadline).map(|remaining| remaining.min(per_request))
}

fn catalog_deadline() -> Instant {
    Instant::now() + Duration::from_secs(MODEL_CATALOG_DEADLINE_SECS)
}

fn page_cap_error() -> String {
    format!("response body exceeds {MODEL_CATALOG_MAX_PAGE_BYTES} byte cap")
}

/// A positive integer JSON number as a context window. Zero,
/// negatives, fractional numbers, non-numbers and values that
/// overflow `usize` are all rejected (`as_u64` is `None` for
/// negatives, floats and magnitudes above `u64::MAX`).
fn positive_context_length(value: Option<&serde_json::Value>) -> Option<usize> {
    let units = value?.as_u64()?;
    usize::try_from(units).ok().filter(|n| *n > 0)
}

/// The endpoint-reported context window for one catalog row: the
/// first positive integer among `context_length`,
/// `context_window`, `max_input_tokens`, then nested
/// `top_provider.context_length`. An output cap is never read as
/// a context window.
fn entry_context_length(entry: &serde_json::Value) -> Option<usize> {
    positive_context_length(entry.get("context_length"))
        .or_else(|| positive_context_length(entry.get("context_window")))
        .or_else(|| positive_context_length(entry.get("max_input_tokens")))
        .or_else(|| {
            positive_context_length(
                entry
                    .get("top_provider")
                    .and_then(|provider| provider.get("context_length")),
            )
        })
}

/// Catalog `type`/tag tokens that name a non-chat surface: the
/// upstream generation types plus explicit embedding, rerank,
/// transcription and speech-synthesis types. Matched exactly
/// after trimming and lowercasing; anything else fails open.
const NON_CHAT_TYPE_TOKENS: &[&str] = &[
    "image",
    "image_generation",
    "image-generation",
    "image-gen",
    "video",
    "video_generation",
    "video-generation",
    "video-gen",
    "embedding",
    "embeddings",
    "embed",
    "rerank",
    "reranking",
    "transcription",
    "transcribe",
    "speech-to-text",
    "speech_to_text",
    "stt",
    "speech_synthesis",
    "speech-synthesis",
    "text-to-speech",
    "text_to_speech",
    "tts",
    "speech",
];

/// Separator bytes for the separator-qualified id rule (upstream
/// `[/_.-]`).
fn is_id_separator(byte: u8) -> bool {
    matches!(byte, b'/' | b'_' | b'.' | b'-')
}

fn id_token_leading_ok(bytes: &[u8], start: usize) -> bool {
    start == 0 || is_id_separator(bytes[start - 1])
}

fn id_token_trailing_ok(bytes: &[u8], end: usize) -> bool {
    end == bytes.len() || is_id_separator(bytes[end])
}

fn id_starts_with(bytes: &[u8], start: usize, token: &str) -> bool {
    bytes[start..].starts_with(token.as_bytes())
}

/// Whether the upstream generation-id alternatives match at
/// `start` with a separator (or the end) right after the token.
/// The optional `gen`/`eration` tail backtracks to the bare
/// `image`/`video` head, so `image-genx` still matches.
fn generation_id_matches_at(bytes: &[u8], start: usize) -> bool {
    if id_starts_with(bytes, start, "stable-diffusion")
        && id_token_trailing_ok(bytes, start + "stable-diffusion".len())
    {
        return true;
    }
    if id_starts_with(bytes, start, "text") {
        let after_text = start + "text".len();
        if after_text < bytes.len()
            && is_id_separator(bytes[after_text])
            && id_starts_with(bytes, after_text + 1, "to")
        {
            let after_to = after_text + 1 + "to".len();
            if after_to < bytes.len() && is_id_separator(bytes[after_to]) {
                let tail = after_to + 1;
                for token in ["image", "video"] {
                    if id_starts_with(bytes, tail, token)
                        && id_token_trailing_ok(bytes, tail + token.len())
                    {
                        return true;
                    }
                }
            }
        }
    }
    for head in ["image", "video"] {
        if !id_starts_with(bytes, start, head) {
            continue;
        }
        let after_head = start + head.len();
        let mut ends = vec![after_head];
        if after_head < bytes.len()
            && is_id_separator(bytes[after_head])
            && id_starts_with(bytes, after_head + 1, "gen")
        {
            let after_gen = after_head + 1 + "gen".len();
            ends.push(after_gen);
            if id_starts_with(bytes, after_gen, "eration") {
                ends.push(after_gen + "eration".len());
            }
        }
        if ends
            .iter()
            .rev()
            .any(|end| id_token_trailing_ok(bytes, *end))
        {
            return true;
        }
    }
    for token in ["sdxl", "flux"] {
        if id_starts_with(bytes, start, token) && id_token_trailing_ok(bytes, start + token.len()) {
            return true;
        }
    }
    false
}

/// Separator-qualified OpenAI non-chat id tokens.
const NON_CHAT_ID_TOKENS: &[&str] = &["embedding", "embeddings", "whisper", "tts", "moderation"];

/// Whether a bare model id names a non-chat surface by its shape
/// alone (case-insensitive, separator-qualified). Vision/VL ids
/// carry no generation token and stay chat models.
fn model_id_is_non_chat_id(model_id: &str) -> bool {
    let lower = model_id.trim().to_lowercase();
    let bytes = lower.as_bytes();
    bytes.iter().enumerate().any(|(start, _)| {
        id_token_leading_ok(bytes, start)
            && (generation_id_matches_at(bytes, start)
                || NON_CHAT_ID_TOKENS.iter().any(|token| {
                    id_starts_with(bytes, start, token)
                        && id_token_trailing_ok(bytes, start + token.len())
                }))
    })
}

fn type_token_is_non_chat(value: &str) -> bool {
    let token = value.trim().to_lowercase();
    NON_CHAT_TYPE_TOKENS.contains(&token.as_str())
}

fn tags_are_non_chat(value: Option<&serde_json::Value>) -> bool {
    value
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tags| {
            tags.iter()
                .any(|tag| tag.as_str().is_some_and(type_token_is_non_chat))
        })
}

fn output_modalities_are_generation(value: Option<&serde_json::Value>) -> bool {
    let Some(outputs) = value.and_then(serde_json::Value::as_array) else {
        return false;
    };
    if outputs.is_empty() {
        return false;
    }
    let mut has_generation = false;
    let mut has_chat = false;
    for output in outputs {
        let Some(text) = output.as_str() else {
            continue;
        };
        let kind = text.trim().to_lowercase();
        if kind == "image" || kind == "video" {
            has_generation = true;
        } else if kind == "text" || kind == "chat" {
            has_chat = true;
        }
    }
    has_generation && !has_chat
}

/// Whether one catalog row must leave the chat catalog (upstream
/// `chat_catalog.py::catalog_item_is_generation`, extended with
/// the explicit non-chat types and OpenAI id tokens above).
/// Missing or malformed metadata fails open, so unknown custom
/// ids are kept; capabilities are never inferred from model
/// size or input modality.
fn catalog_item_is_non_chat(item: &serde_json::Value) -> bool {
    if !item.is_object() {
        return false;
    }
    if let Some(id) = item.get("id").and_then(serde_json::Value::as_str)
        && model_id_is_non_chat_id(id)
    {
        return true;
    }
    if let Some(capabilities) = item.get("capabilities")
        && capabilities.is_object()
    {
        if capabilities
            .get("type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(type_token_is_non_chat)
        {
            return true;
        }
        if tags_are_non_chat(capabilities.get("tags")) {
            return true;
        }
    }
    if item
        .get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(type_token_is_non_chat)
    {
        return true;
    }
    if tags_are_non_chat(item.get("tags")) {
        return true;
    }
    if let Some(architecture) = item.get("architecture")
        && architecture.is_object()
        && output_modalities_are_generation(architecture.get("output_modalities"))
    {
        return true;
    }
    if let Some(metadata) = item.get("metadata")
        && metadata.is_object()
        && tags_are_non_chat(metadata.get("tags"))
    {
        return true;
    }
    false
}

fn chat_only(models: Vec<ListedModel>) -> Vec<ListedModel> {
    models
        .into_iter()
        .filter(|model| !model_id_is_non_chat_id(&model.id))
        .collect()
}

/// Append one listed model, deduping by id in first-seen order.
/// A duplicate fills the first row's window only when the first
/// row lacked one; the first positive window otherwise wins.
fn push_listed_model(models: &mut Vec<ListedModel>, model: ListedModel) {
    if let Some(existing) = models.iter_mut().find(|seen| seen.id == model.id) {
        if existing.context_length.is_none() {
            existing.context_length = model.context_length;
        }
        return;
    }
    models.push(model);
}

/// One page of a model list: its deduped rows (id plus any
/// endpoint-reported context window) plus the Anthropic
/// pagination cursor (`last_id`) when the page reports more
/// results (`has_more`). OpenAI pages never carry a cursor.
fn parse_model_page(body: &str) -> Result<(Vec<ListedModel>, Option<String>), String> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|_| "response was not JSON".to_owned())?;
    let entries = value
        .get("data")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "response had no model list".to_owned())?;
    let mut models: Vec<ListedModel> = Vec::new();
    for entry in entries {
        if let Some(id) = entry.get("id").and_then(serde_json::Value::as_str) {
            let id = id.trim();
            // Filter before deduplication: a non-chat row never
            // claims the first-seen slot for its id (B2).
            if id.is_empty() || catalog_item_is_non_chat(entry) {
                continue;
            }
            push_listed_model(
                &mut models,
                ListedModel {
                    id: id.to_owned(),
                    context_length: entry_context_length(entry),
                },
            );
        }
    }
    let cursor = if value.get("has_more").and_then(serde_json::Value::as_bool) == Some(true) {
        value
            .get("last_id")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    } else {
        None
    };
    Ok((models, cursor))
}

/// Anthropic models-endpoint URL for one page: the maximum page
/// size (upstream asks `limit=1000`; the endpoint default page
/// would truncate real catalogs) plus the `after_id` cursor on
/// continuation pages.
fn anthropic_page_url(base_url: &str, after_id: Option<&str>) -> String {
    let url = models_url(base_url);
    let separator = if url.contains('?') { '&' } else { '?' };
    match after_id {
        Some(cursor) => format!(
            "{url}{separator}limit=1000&after_id={}",
            percent_encode_query(cursor)
        ),
        None => format!("{url}{separator}limit=1000"),
    }
}

/// Percent-encode a query value: unreserved bytes pass through,
/// everything else becomes `%XX` (uppercase hex).
fn percent_encode_query(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

const MINIMAX_MODELS: &[&str] = &[
    "MiniMax-M4",
    "MiniMax-M3",
    "MiniMax-M3.1-Flash",
    "DeepSeek-Flash",
    "MiniMax-M2.7",
    "MiniMax-M2.5",
    "MiniMax-M2.1",
    "MiniMax-M2",
];
const MINIMAX_OAUTH_MODELS: &[&str] = &[
    "MiniMax-M4",
    "MiniMax-M3",
    "MiniMax-M3.1-Flash",
    "DeepSeek-Flash",
    "MiniMax-M2.7",
    "MiniMax-M2.7-highspeed",
];

/// Keep an existing custom model pickable alongside the curated list.
fn curated_with_current(catalog: &[&str], current_model: &str) -> Vec<ListedModel> {
    let current = current_model.trim();
    let custom_current =
        (!current.is_empty() && !model_id_is_non_chat_id(current) && !catalog.contains(&current))
            .then_some(current);
    custom_current
        .into_iter()
        .chain(catalog.iter().copied())
        .map(|id| ListedModel {
            id: id.to_owned(),
            context_length: None,
        })
        .collect()
}

/// The curated fallback (or built-in/subset listing) for a slug,
/// with its honest notice. `current_model` is the caller's
/// effective model name, retained for custom Vertex and MiniMax models and the subset case.
fn curated_listing(
    provider_slug: &str,
    current_model: &str,
) -> (ModelSource, Vec<ListedModel>, Option<String>) {
    match provider_slug {
        "openai" | "openai-api" => (
            ModelSource::Curated,
            chat_only(
                OPENAI_CURATED_MODELS
                    .iter()
                    .map(|(id, window)| ListedModel {
                        id: (*id).to_owned(),
                        context_length: Some(*window),
                    })
                    .collect(),
            ),
            None,
        ),
        "anthropic" | "claude" => (
            ModelSource::Curated,
            chat_only(
                ANTHROPIC_CURATED_MODELS
                    .iter()
                    .map(|id| ListedModel {
                        id: (*id).to_owned(),
                        context_length: None,
                    })
                    .collect(),
            ),
            None,
        ),
        "minimax" | "mini-max" | "minimax-cn" | "minimax-china" | "minimax_cn" => (
            ModelSource::Curated,
            curated_with_current(MINIMAX_MODELS, current_model),
            None,
        ),
        "minimax-oauth" | "minimax_oauth" | "minimax-portal" | "minimax-global"
        | "minimax-oauth-io" => (
            ModelSource::Curated,
            curated_with_current(MINIMAX_OAUTH_MODELS, current_model),
            None,
        ),
        "vertex" | "google-vertex" | "vertex-ai" | "gcp-vertex" | "vertexai" => (
            ModelSource::Curated,
            curated_with_current(VERTEX_CURATED_MODELS, current_model),
            Some(
                "Curated Vertex models (no live model-list endpoint). Availability depends on \
                 the configured project and region. Type /model <name> for any other Vertex model."
                    .to_owned(),
            ),
        ),
        "openai-codex" | "codex" => (
            ModelSource::BuiltIn,
            chat_only(
                CODEX_CURATED_MODELS
                    .iter()
                    .map(|id| ListedModel {
                        id: (*id).to_owned(),
                        context_length: None,
                    })
                    .collect(),
            ),
            Some(
                "Built-in Codex models (no public model-list endpoint). \
                 Type /model <name> for any other Codex model."
                    .to_owned(),
            ),
        ),
        other => {
            let current = current_model.trim();
            let current_is_chat = !current.is_empty() && !model_id_is_non_chat_id(current);
            let models = if current_is_chat {
                vec![ListedModel {
                    id: current.to_owned(),
                    context_length: None,
                }]
            } else {
                Vec::new()
            };
            let notice = if current_is_chat {
                format!(
                    "No live model catalog for provider '{other}' in this build; \
                     showing the current model only. Type /model <name> for any other."
                )
            } else if current.is_empty() {
                format!(
                    "No live model catalog for provider '{other}' in this build, \
                     and no models are known for it. Type /model <name> to set one."
                )
            } else {
                "No chat models found for this provider.".to_owned()
            };
            (ModelSource::Curated, models, Some(notice))
        }
    }
}

/// Bare model ids of the curated, offline inventory for one provider
/// slug, in listing order: the built-in list for `openai`,
/// `anthropic`, `minimax`, `vertex` and `openai-codex` (and their aliases), otherwise the
/// caller's own `current_model` alone (the one id config names for a
/// provider with no built-in catalog). Never performs I/O, so a
/// caller that must stay offline (a dashboard picker for a provider
/// with a custom endpoint) can use it where [`list_provider_models`]
/// would contact the network. The result is empty for a provider with
/// no built-in list and no usable current model.
pub fn curated_model_ids(provider_slug: &str, current_model: &str) -> Vec<String> {
    let slug = provider_slug.trim().to_lowercase();
    let (_, models, _) = curated_listing(&slug, current_model);
    models.into_iter().map(|model| model.id).collect()
}

/// Fail-soft assembly: a live failure reason replaces the curated
/// notice with `(live list unavailable: <reason>)`; the curated
/// models are returned unchanged.
fn fallback_listing(provider_slug: &str, current_model: &str, reason: String) -> ModelListing {
    let (source, models, _) = curated_listing(provider_slug, current_model);
    ModelListing {
        provider: provider_slug.to_owned(),
        source,
        models,
        notice: Some(format!("(live list unavailable: {reason})")),
    }
}

/// Page URL for one live fetch: OpenAI is a single unpaginated
/// list; Anthropic pages by `after_id` cursor.
fn page_url(wire: LiveWire, base_url: &str, after_id: Option<&str>) -> String {
    match wire {
        LiveWire::OpenAi => models_url(base_url),
        LiveWire::Anthropic => anthropic_page_url(base_url, after_id),
    }
}

/// Fold one fetched page into the accumulated models (deduped
/// across pages, in returned order) and decide the next cursor: Anthropic only,
/// at most [`ANTHROPIC_MODELS_MAX_PAGES`] pages, stopping on a
/// repeated cursor (upstream `_anthropic_next_cursor`).
///
/// Returns `(next_cursor, truncation_notice)`: when the page
/// reports more results but pagination stops anyway (page cap or
/// repeated cursor), the notice says the live list is incomplete —
/// a truncated listing must never silently pose as complete.
fn absorb_page(
    wire: LiveWire,
    page: (Vec<ListedModel>, Option<String>),
    models: &mut Vec<ListedModel>,
    seen_cursors: &mut Vec<String>,
    fetched_pages: usize,
) -> (Option<String>, Option<String>) {
    let (page_models, cursor) = page;
    for model in page_models {
        push_listed_model(models, model);
    }
    if wire != LiveWire::Anthropic {
        return (None, None);
    }
    let Some(cursor) = cursor else {
        return (None, None);
    };
    if fetched_pages >= ANTHROPIC_MODELS_MAX_PAGES {
        return (
            None,
            Some(format!(
                "Live list incomplete: provider pagination stopped at the \
                 {ANTHROPIC_MODELS_MAX_PAGES}-page cap; remaining models are not shown."
            )),
        );
    }
    if seen_cursors.iter().any(|seen| seen == &cursor) {
        return (
            None,
            Some(
                "Live list incomplete: provider repeated a pagination cursor; \
                 remaining models are not shown."
                    .to_string(),
            ),
        );
    }
    seen_cursors.push(cursor.clone());
    (Some(cursor), None)
}

/// Fill a missing context window from [`OPENAI_CURATED_MODELS`],
/// but only on the official OpenAI route (the OpenAI wire talking
/// to an `api.openai.com` host, regional subdomains included).
/// On any custom endpoint the window stays absent rather than
/// guessed.
/// Official OpenAI host scope for a catalog base url: the
/// canonical host, or a dot-delimited regional subdomain of it.
/// Lookalike hosts (a suffix without the dot boundary, or the
/// official name as a path segment) and local endpoints are
/// custom routes, never official.
fn is_official_openai_base(base_url: &str) -> bool {
    crate::model_route::is_openai_api_host(&crate::model_route::hostname_of(base_url))
}

fn is_astra_model_id(model_id: &str) -> bool {
    let lower = model_id.trim().to_lowercase();
    let bare = lower.rsplit('/').next().unwrap_or("");
    matches!(
        bare,
        "gpt-6-astra" | "gpt-6-astra-900k" | "gpt-6.3-astra" | "gpt-6.3-astra-900k"
    )
}

/// Upstream `_openai_catalog` intersection for the official host:
/// curated models the account actually serves, in curated
/// order, plus live-only Astra rows. A live row's own reported
/// window wins; otherwise the curated window fills it.
fn official_openai_intersection(live: &[ListedModel]) -> Vec<ListedModel> {
    let mut discovered: Vec<ListedModel> = Vec::new();
    for (name, window) in OPENAI_CURATED_MODELS {
        if let Some(row) = live.iter().find(|m| m.id.eq_ignore_ascii_case(name)) {
            discovered.push(ListedModel {
                id: (*name).to_owned(),
                context_length: row.context_length.or(Some(*window)),
            });
        }
    }
    for model in live {
        if is_astra_model_id(&model.id)
            && !discovered
                .iter()
                .any(|seen| seen.id.eq_ignore_ascii_case(&model.id))
        {
            discovered.push(model.clone());
        }
    }
    discovered
}

/// Shape a successful live fetch into its listing. Official
/// OpenAI routes intersect with the curated catalog (falling
/// back to the full curated list when the account serves none
/// of it, as upstream does); every other route keeps its live
/// rows, and a route whose rows all filtered out is a valid
/// empty list with the no-chat-models notice, not an error.
fn finish_live_listing(
    provider_slug: &str,
    wire: LiveWire,
    base_url: &str,
    mut models: Vec<ListedModel>,
    notice: Option<String>,
) -> ModelListing {
    if wire == LiveWire::OpenAi && is_official_openai_base(base_url) {
        let intersected = official_openai_intersection(&models);
        if !intersected.is_empty() {
            return ModelListing {
                provider: provider_slug.to_owned(),
                source: ModelSource::Live,
                models: intersected,
                notice,
            };
        }
        return ModelListing {
            provider: provider_slug.to_owned(),
            source: ModelSource::Curated,
            models: chat_only(
                OPENAI_CURATED_MODELS
                    .iter()
                    .map(|(id, window)| ListedModel {
                        id: (*id).to_owned(),
                        context_length: Some(*window),
                    })
                    .collect(),
            ),
            notice,
        };
    }
    if models.is_empty() {
        return ModelListing {
            provider: provider_slug.to_owned(),
            source: ModelSource::Live,
            models,
            notice: Some("No chat models found for this provider.".to_owned()),
        };
    }
    fill_curated_openai_context(&mut models, wire, base_url);
    ModelListing {
        provider: provider_slug.to_owned(),
        source: ModelSource::Live,
        models,
        notice,
    }
}

fn fill_curated_openai_context(models: &mut [ListedModel], wire: LiveWire, base_url: &str) {
    if wire != LiveWire::OpenAi || !is_official_openai_base(base_url) {
        return;
    }
    for model in models.iter_mut() {
        if model.context_length.is_none() {
            model.context_length = OPENAI_CURATED_MODELS
                .iter()
                .find(|(name, _)| *name == model.id)
                .map(|(_, window)| *window);
        }
    }
}

fn deadline_truncation_notice() -> String {
    format!(
        "Live list incomplete: catalog deadline ({MODEL_CATALOG_DEADLINE_SECS}s) reached; \
         remaining models are not shown."
    )
}

/// Live fetch outcome: the listed models, plus an incompleteness
/// notice when pagination stopped before the provider's catalog
/// ended (page cap, repeated cursor, or the total deadline).
type FetchedCatalog = (Vec<ListedModel>, Option<String>);

async fn fetch_live_models_async(
    wire: LiveWire,
    base_url: &str,
    api_key: &str,
) -> Result<FetchedCatalog, String> {
    validate_catalog_base_url(base_url)?;
    let deadline = catalog_deadline();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(MODEL_LIST_FETCH_TIMEOUT_SECS))
        // Credentialed fetch: never follow redirects (reqwest keeps
        // `x-api-key` cross-origin). A 3xx surfaces as a status
        // error and falls back honestly instead of forwarding the key.
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| "client build failed".to_string())?;
    let mut models: Vec<ListedModel> = Vec::new();
    let mut seen_cursors: Vec<String> = Vec::new();
    let mut after_id: Option<String> = None;
    let mut fetched_pages = 0usize;
    let mut notice: Option<String> = None;
    loop {
        let Some(page_timeout) = page_request_timeout(deadline) else {
            if models.is_empty() {
                return Err(format!(
                    "catalog deadline ({MODEL_CATALOG_DEADLINE_SECS}s) exceeded"
                ));
            }
            notice = Some(deadline_truncation_notice());
            break;
        };
        let mut request = client
            .get(page_url(wire, base_url, after_id.as_deref()))
            .timeout(page_timeout);
        request = match wire {
            LiveWire::OpenAi => {
                request.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
            }
            LiveWire::Anthropic => request
                .header("x-api-key", api_key)
                .header("anthropic-version", ANTHROPIC_VERSION),
        };
        let mut response = request
            .send()
            .await
            .map_err(|e| format!("request failed: {}", catalog_error_kind(&e)))?;
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status().as_u16()));
        }
        if let Some(declared) = response.content_length()
            && declared > MODEL_CATALOG_MAX_PAGE_BYTES as u64
        {
            return Err(page_cap_error());
        }
        let mut body_bytes: Vec<u8> = Vec::new();
        loop {
            if remaining_before(deadline).is_none() {
                if models.is_empty() && fetched_pages == 0 {
                    return Err(format!(
                        "catalog deadline ({MODEL_CATALOG_DEADLINE_SECS}s) exceeded"
                    ));
                }
                notice = Some(deadline_truncation_notice());
                break;
            }
            let chunk = response
                .chunk()
                .await
                .map_err(|e| format!("body read failed: {}", catalog_error_kind(&e)))?;
            let Some(chunk) = chunk else { break };
            if body_bytes.len() + chunk.len() > MODEL_CATALOG_MAX_PAGE_BYTES {
                return Err(page_cap_error());
            }
            body_bytes.extend_from_slice(&chunk);
        }
        if notice.is_some() {
            break;
        }
        let body =
            String::from_utf8(body_bytes).map_err(|_| "response was not UTF-8".to_string())?;
        fetched_pages += 1;
        let (next, truncated) = absorb_page(
            wire,
            parse_model_page(&body)?,
            &mut models,
            &mut seen_cursors,
            fetched_pages,
        );
        if let Some(text) = truncated {
            notice = Some(text);
        }
        after_id = next;
        if after_id.is_none() {
            break;
        }
    }
    // A fetched page that filters to zero chat models is a
    // valid empty list, not a fetch error (B2); only a fetch
    // that never completed a page fails here.
    if models.is_empty() && fetched_pages == 0 {
        return Err("provider returned no models".to_owned());
    }
    Ok((models, notice))
}

/// Runs the blocking fetch on a dedicated thread. A
/// `reqwest::blocking` client owns an internal tokio runtime that
/// must be created and dropped outside any ambient tokio runtime
/// context — dropping it inside a runtime task panics
/// (`Cannot drop a runtime in a context where blocking is not
/// allowed`). The dedicated thread makes this safe to call from
/// sync and async contexts alike; it blocks the caller for the
/// fetch duration (bounded by the fetch timeout).
fn fetch_live_models_blocking(
    wire: LiveWire,
    base_url: &str,
    api_key: &str,
) -> Result<FetchedCatalog, String> {
    // `thread::scope`'s `spawn` panics when the OS refuses thread
    // creation; the scoped `Builder` spawn reports that as an
    // `io::Error` instead, which maps to the same honest fallback
    // as a panicked fetch thread.
    std::thread::scope(|scope| {
        match std::thread::Builder::new().spawn_scoped(scope, || {
            fetch_live_models_blocking_on_thread(wire, base_url, api_key)
        }) {
            Ok(handle) => match handle.join() {
                Ok(result) => result,
                Err(_) => Err("live model list fetch thread panicked".to_owned()),
            },
            Err(_) => Err("live model list fetch thread spawn failed".to_owned()),
        }
    })
}

fn fetch_live_models_blocking_on_thread(
    wire: LiveWire,
    base_url: &str,
    api_key: &str,
) -> Result<FetchedCatalog, String> {
    validate_catalog_base_url(base_url)?;
    let deadline = catalog_deadline();
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(MODEL_LIST_FETCH_TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| "client build failed".to_string())?;
    let mut models: Vec<ListedModel> = Vec::new();
    let mut seen_cursors: Vec<String> = Vec::new();
    let mut after_id: Option<String> = None;
    let mut fetched_pages = 0usize;
    let mut notice: Option<String> = None;
    loop {
        let Some(page_timeout) = page_request_timeout(deadline) else {
            if models.is_empty() {
                return Err(format!(
                    "catalog deadline ({MODEL_CATALOG_DEADLINE_SECS}s) exceeded"
                ));
            }
            notice = Some(deadline_truncation_notice());
            break;
        };
        let mut request = client
            .get(page_url(wire, base_url, after_id.as_deref()))
            .timeout(page_timeout);
        request = match wire {
            LiveWire::OpenAi => {
                request.header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
            }
            LiveWire::Anthropic => request
                .header("x-api-key", api_key)
                .header("anthropic-version", ANTHROPIC_VERSION),
        };
        let response = request
            .send()
            .map_err(|e| format!("request failed: {}", catalog_error_kind(&e)))?;
        if !response.status().is_success() {
            return Err(format!("HTTP {}", response.status().as_u16()));
        }
        if let Some(declared) = response.content_length()
            && declared > MODEL_CATALOG_MAX_PAGE_BYTES as u64
        {
            return Err(page_cap_error());
        }
        // Capped read: `take` stops one byte past the cap so an
        // oversized page is refused from the length alone, without
        // buffering the whole declared body first. (The blocking
        // body read itself is bounded by the per-request timeout;
        // the total deadline is rechecked between pages.)
        let body_bytes = {
            use std::io::Read as _;
            let mut limited = response.take(MODEL_CATALOG_MAX_PAGE_BYTES as u64 + 1);
            let mut buf: Vec<u8> = Vec::new();
            limited
                .read_to_end(&mut buf)
                .map_err(|e| format!("body read failed: {}", e.kind()))?;
            buf
        };
        if body_bytes.len() > MODEL_CATALOG_MAX_PAGE_BYTES {
            return Err(page_cap_error());
        }
        let body =
            String::from_utf8(body_bytes).map_err(|_| "response was not UTF-8".to_string())?;
        fetched_pages += 1;
        let (next, truncated) = absorb_page(
            wire,
            parse_model_page(&body)?,
            &mut models,
            &mut seen_cursors,
            fetched_pages,
        );
        if let Some(text) = truncated {
            notice = Some(text);
        }
        after_id = next;
        if after_id.is_none() {
            break;
        }
    }
    // A fetched page that filters to zero chat models is a
    // valid empty list, not a fetch error (B2); only a fetch
    // that never completed a page fails here.
    if models.is_empty() && fetched_pages == 0 {
        return Err("provider returned no models".to_owned());
    }
    Ok((models, notice))
}

/// List models for one provider slug. `base_url`/`api_key` are the
/// caller's already-resolved values for that provider's wire
/// (never printed); `current_model` is the effective bare model
/// name retained by the Vertex and MiniMax catalogs and no-live-catalog subset case. Live-capable
/// slugs with a key try the provider endpoint first and fall back
/// fail-soft to the curated list with an honest notice.
pub async fn list_provider_models(
    provider_slug: &str,
    base_url: &str,
    api_key: Option<&str>,
    current_model: &str,
) -> ModelListing {
    let slug = provider_slug.trim().to_lowercase();
    let Some(wire) = live_wire_for(&slug) else {
        let (source, models, notice) = curated_listing(&slug, current_model);
        return ModelListing {
            provider: slug,
            source,
            models,
            notice,
        };
    };
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let Some(key) = key else {
        return fallback_listing(
            &slug,
            current_model,
            format!("no API key configured for {slug}"),
        );
    };
    match fetch_live_models_async(wire, base_url, key).await {
        Ok((models, notice)) => finish_live_listing(&slug, wire, base_url, models, notice),
        Err(reason) => fallback_listing(&slug, current_model, reason),
    }
}

/// Blocking twin of [`list_provider_models`] for synchronous
/// callers (the TUI slash handler, the CLI `model` command). The
/// live fetch runs on a dedicated thread, so this is safe to call
/// from inside a tokio runtime task as well; it blocks the calling
/// thread for the fetch duration. Async callers should prefer
/// [`list_provider_models`].
pub fn list_provider_models_blocking(
    provider_slug: &str,
    base_url: &str,
    api_key: Option<&str>,
    current_model: &str,
) -> ModelListing {
    let slug = provider_slug.trim().to_lowercase();
    let Some(wire) = live_wire_for(&slug) else {
        let (source, models, notice) = curated_listing(&slug, current_model);
        return ModelListing {
            provider: slug,
            source,
            models,
            notice,
        };
    };
    let key = api_key.map(str::trim).filter(|k| !k.is_empty());
    let Some(key) = key else {
        return fallback_listing(
            &slug,
            current_model,
            format!("no API key configured for {slug}"),
        );
    };
    match fetch_live_models_blocking(wire, base_url, key) {
        Ok((models, notice)) => finish_live_listing(&slug, wire, base_url, models, notice),
        Err(reason) => fallback_listing(&slug, current_model, reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;

    /// One-shot fake models endpoint on an ephemeral loopback
    /// port: captures the request head, then replies with the
    /// given status and body. Returns (base_url, request_rx).
    fn fake_models_server(status_line: &str, body: &str) -> (String, mpsc::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
        let port = listener.local_addr().expect("local addr").port();
        let (tx, rx) = mpsc::channel();
        let status_line = status_line.to_owned();
        let body = body.to_owned();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut buf = [0u8; 4096];
            let mut request = String::new();
            if let Ok(n) = stream.read(&mut buf) {
                request = String::from_utf8_lossy(&buf[..n]).into_owned();
            }
            let _ = tx.send(request);
            let response = format!(
                "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(response.as_bytes());
        });
        (format!("http://127.0.0.1:{port}/v1"), rx)
    }

    fn ids(listing: &ModelListing) -> Vec<&str> {
        listing.models.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn claude_56_models_are_available_offline_before_older_generations() {
        let listing = list_provider_models_blocking(
            "anthropic",
            "https://api.anthropic.com/v1",
            None,
            "claude-sonnet-5-6",
        );
        assert_eq!(listing.source, ModelSource::Curated);
        let models = ids(&listing);
        for (current, previous) in [
            ("claude-opus-5-6", "claude-opus-5-5"),
            ("claude-sonnet-5-6", "claude-sonnet-5-5"),
        ] {
            let current_position = models.iter().position(|id| *id == current).expect(current);
            let previous_position = models
                .iter()
                .position(|id| *id == previous)
                .expect(previous);
            assert!(current_position < previous_position, "{models:?}");
        }
    }

    #[test]
    fn helium_vertex_curated_catalog_is_honest_and_preserves_default() {
        let listing = list_provider_models_blocking(
            "vertex",
            "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi",
            None,
            "google/gemini-3.8-flash",
        );
        assert_eq!(listing.source, ModelSource::Curated);
        let models = ids(&listing);
        assert_eq!(models.first().copied(), Some("google/gemini-3.8-flash"));
        for model in [
            "google/gemini-helium",
            "google/gemini-4-neon",
            "google/gemini-4-hydrogen",
            "google/gemini-4-carbon",
            "google/gemini-4-argon",
        ] {
            assert!(models.contains(&model), "{model}: {models:?}");
        }
        assert_eq!(
            models
                .iter()
                .filter(|id| **id == "google/gemini-helium")
                .count(),
            1
        );
        assert_eq!(
            curated_model_ids("vertex", "google/gemini-3.8-flash"),
            models.into_iter().map(str::to_owned).collect::<Vec<_>>()
        );
    }

    #[test]
    fn helium_vertex_catalog_retains_custom_current_and_excludes_generation_models() {
        for provider in [
            "vertex",
            "google-vertex",
            "vertex-ai",
            "gcp-vertex",
            "vertexai",
        ] {
            let listing = list_provider_models_blocking(
                provider,
                "https://aiplatform.googleapis.com",
                None,
                "  google/custom-tuned-model  ",
            );
            assert_eq!(listing.source, ModelSource::Curated);
            assert_eq!(listing.models[0].id, "google/custom-tuned-model");
            let notice = listing.notice.expect("curated availability notice");
            assert!(notice.contains("no live model-list endpoint"), "{notice}");
            assert!(notice.contains("project and region"), "{notice}");
            let known_current = curated_model_ids(provider, "google/gemini-helium");
            assert_eq!(
                known_current
                    .iter()
                    .filter(|id| id.as_str() == "google/gemini-helium")
                    .count(),
                1
            );
            let generation = curated_model_ids(provider, "google/image-generation");
            assert!(!generation.iter().any(|id| id == "google/image-generation"));
            assert_eq!(
                generation.first().map(String::as_str),
                Some("google/gemini-3.8-flash")
            );
        }
    }

    #[test]
    fn curated_model_ids_are_offline_ids_in_listing_order() {
        // Native providers: the built-in ids, aliases and case folded.
        let anthropic: Vec<String> = ANTHROPIC_CURATED_MODELS
            .iter()
            .map(|id| (*id).to_owned())
            .collect();
        assert_eq!(curated_model_ids("anthropic", ""), anthropic);
        assert_eq!(curated_model_ids("  Claude ", "ignored"), anthropic);
        let openai: Vec<String> = OPENAI_CURATED_MODELS
            .iter()
            .map(|(id, _)| (*id).to_owned())
            .collect();
        assert_eq!(curated_model_ids("openai", "gpt-4o"), openai);
        assert_eq!(
            curated_model_ids("codex", ""),
            CODEX_CURATED_MODELS
                .iter()
                .map(|id| (*id).to_owned())
                .collect::<Vec<_>>()
        );
        // No built-in catalog: only the configured current model.
        assert_eq!(
            curated_model_ids("my-gateway", " team-model "),
            vec!["team-model".to_owned()]
        );
        // ... and nothing when there is no usable current model.
        assert!(curated_model_ids("my-gateway", "").is_empty());
        assert!(curated_model_ids("my-gateway", "   ").is_empty());
    }

    #[test]
    fn openai_without_key_is_curated_with_honest_notice() {
        let listing =
            list_provider_models_blocking("openai", "https://api.openai.com/v1", None, "gpt-4o");
        assert_eq!(listing.provider, "openai");
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(
            ids(&listing),
            [
                "gpt-4o-mini",
                "gpt-4o",
                "gpt-4-turbo",
                "gpt-4.1-mini",
                "gpt-4.1",
                "gpt-4.1-nano",
                "o1-preview",
                "o1-mini",
                "o1",
                "o3-mini",
                "o3",
                "o4-mini"
            ]
        );
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("(live list unavailable:"), "{notice}");
        assert!(
            notice.contains("no API key configured for openai"),
            "{notice}"
        );
        assert_eq!(listing.models[1].context_length, Some(128_000));
    }

    #[test]
    fn anthropic_without_key_is_curated_claude_list() {
        let listing = list_provider_models_blocking(
            "anthropic",
            "https://api.anthropic.com/v1",
            None,
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(
            ids(&listing),
            [
                "claude-fable-5-2",
                "claude-fable-5-1",
                "claude-fable-5",
                "claude-opus-5-6",
                "claude-opus-5-5",
                "claude-opus-5",
                "claude-sonnet-5-6",
                "claude-sonnet-5-5",
                "claude-sonnet-5",
                "claude-haiku-5-5",
                "claude-opus-4-8",
                "claude-opus-4-7",
                "claude-opus-4-6",
                "claude-sonnet-4-6",
                "claude-opus-4-5-20251101",
                "claude-sonnet-4-5-20250929",
                "claude-opus-4-20250514",
                "claude-sonnet-4-20250514",
                "claude-haiku-4-5-20251001",
            ]
        );
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("no API key configured for anthropic")
        );
    }

    #[test]
    fn codex_is_built_in_even_with_a_key() {
        let listing = list_provider_models_blocking(
            "openai-codex",
            "https://chatgpt.com/backend-api/codex",
            Some("unused-token"),
            "gpt-5.6-sol",
        );
        assert_eq!(listing.source, ModelSource::BuiltIn);
        assert_eq!(ids(&listing), CODEX_CURATED_MODELS);
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("no public model-list endpoint")
        );
    }

    #[test]
    fn unknown_provider_is_honest_subset_of_current_model() {
        let listing = list_provider_models_blocking("nous", "", None, "hermes-4");
        assert_eq!(listing.provider, "nous");
        assert_eq!(ids(&listing), ["hermes-4"]);
        assert!(
            listing
                .notice
                .expect("notice")
                .contains("No live model catalog for provider 'nous'")
        );
        let empty = list_provider_models_blocking("nous", "", None, "");
        assert!(empty.models.is_empty());
        assert!(
            empty
                .notice
                .expect("notice")
                .contains("no models are known")
        );
    }

    #[test]
    fn openai_live_listing_comes_from_the_endpoint() {
        let (base, rx) = fake_models_server(
            "200 OK",
            "{\"object\":\"list\",\"data\":[{\"id\":\"gpt-live-a\"},{\"id\":\"gpt-live-b\"},{\"id\":\"gpt-4o\"}]}",
        );
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(listing.provider, "openai");
        assert_eq!(ids(&listing), ["gpt-live-a", "gpt-live-b", "gpt-4o"]);
        assert!(listing.notice.is_none());
        let request = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("request captured");
        assert!(request.starts_with("GET /v1/models"), "{request}");
        assert!(
            request
                .to_lowercase()
                .contains("authorization: bearer test-key-value"),
            "{request}"
        );
        // The fake loopback base is a custom endpoint, not the
        // official OpenAI route, so no curated window is
        // fabricated for a live id that lacks one (B1).
        assert_eq!(listing.models[2].context_length, None);
        assert_eq!(listing.models[0].context_length, None);
    }

    #[test]
    fn anthropic_live_listing_sends_x_api_key() {
        let (base, rx) = fake_models_server(
            "200 OK",
            "{\"data\":[{\"type\":\"model\",\"id\":\"claude-live-1\"}],\"has_more\":false}",
        );
        let listing = list_provider_models_blocking(
            "anthropic",
            &base,
            Some("test-key-value"),
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["claude-live-1"]);
        let request = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("request captured");
        assert!(request.starts_with("GET /v1/models"), "{request}");
        assert!(
            request.to_lowercase().contains("x-api-key: test-key-value"),
            "{request}"
        );
        assert!(
            request.to_lowercase().contains("anthropic-version:"),
            "{request}"
        );
    }

    #[test]
    fn anthropic_live_listing_paginates_until_cursor_repeats() {
        use std::io::{Read, Write};
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
        let port = listener.local_addr().expect("local addr").port();
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let mut buf = [0u8; 4096];
                let mut request = String::new();
                if let Ok(n) = stream.read(&mut buf) {
                    request = String::from_utf8_lossy(&buf[..n]).into_owned();
                }
                let body = if request.contains("after_id=") {
                    // Repeated cursor: the client must stop instead
                    // of looping on this page forever.
                    "{\"data\":[{\"id\":\"claude-c\"}],\"has_more\":true,\"last_id\":\"claude-b\"}"
                } else {
                    "{\"data\":[{\"id\":\"claude-a\"},{\"id\":\"claude-b\"}],\"has_more\":true,\"last_id\":\"claude-b\"}"
                };
                let _ = tx.send(request);
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let base = format!("http://127.0.0.1:{port}/v1");
        let listing =
            list_provider_models_blocking("anthropic", &base, Some("test-key-value"), "claude-a");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["claude-a", "claude-b", "claude-c"]);
        // Regression (M5/W11-1): cursor-repeat truncation keeps live
        // provenance but must say the list is incomplete.
        let notice = listing.notice.expect("incomplete notice");
        assert!(notice.contains("incomplete"), "{notice}");
        assert!(notice.contains("repeated a pagination cursor"), "{notice}");
        let first = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("first request");
        assert!(first.starts_with("GET /v1/models?limit=1000"), "{first}");
        let second = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("second request");
        assert!(second.contains("after_id=claude-b"), "{second}");
        assert!(second.contains("limit=1000"), "{second}");
    }

    /// Regression: `list_provider_models_blocking` called from
    /// inside a tokio runtime task must not panic. The reqwest
    /// blocking client's internal runtime cannot be dropped in a
    /// "blocking not allowed" context, so the fetch runs on a
    /// dedicated thread.
    #[tokio::test]
    async fn blocking_listing_inside_runtime_task_does_not_panic() {
        let (base, _rx) = fake_models_server(
            "200 OK",
            "{\"object\":\"list\",\"data\":[{\"id\":\"gpt-live-a\"}]}",
        );
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["gpt-live-a"]);
    }

    #[test]
    fn live_http_failure_falls_back_to_curated_with_status_only() {
        let (base, _rx) = fake_models_server("500 Internal Server Error", "{\"error\":\"boom\"}");
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(listing.models.len(), OPENAI_CURATED_MODELS.len());
        let notice = listing.notice.expect("notice");
        assert!(
            notice.contains("(live list unavailable: HTTP 500)"),
            "{notice}"
        );
        assert!(!notice.contains("test-key-value"), "{notice}");
    }

    #[test]
    fn live_connection_failure_falls_back_honestly() {
        // Bind then drop to learn a closed loopback port.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        let base = format!("http://127.0.0.1:{port}/v1");
        let listing = list_provider_models_blocking(
            "anthropic",
            &base,
            Some("test-key-value"),
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(ids(&listing), ANTHROPIC_CURATED_MODELS);
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("(live list unavailable:"), "{notice}");
        assert!(!notice.contains("test-key-value"), "{notice}");
    }

    /// Multi-request fake server: accepts connections in a loop,
    /// reports each request head on the channel, and replies with
    /// `respond(index, request, port)`. The thread leaks blocked on
    /// `accept` once the client stops asking, like `fake_models_server`.
    fn fake_multi_server<F>(respond: F) -> (String, mpsc::Receiver<String>)
    where
        F: Fn(usize, &str, u16) -> String + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake server");
        let port = listener.local_addr().expect("local addr").port();
        let (tx, rx) = mpsc::channel::<String>();
        std::thread::spawn(move || {
            for index in 0..64usize {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let mut buf = [0u8; 8192];
                let mut request = String::new();
                if let Ok(n) = stream.read(&mut buf) {
                    request = String::from_utf8_lossy(&buf[..n]).into_owned();
                }
                let _ = tx.send(request.clone());
                let response = respond(index, &request, port);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        (format!("http://127.0.0.1:{port}/v1"), rx)
    }

    fn http_response(status_line: &str, extra_headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\n{extra_headers}content-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[test]
    fn catalog_base_url_policy_rejects_userinfo_and_metadata_allows_loopback() {
        // Regression (H2a): userinfo and cloud-metadata bases are
        // refused before any request; loopback stays allowed.
        for (base, needle) in [
            ("https://user:pass@api.example.com/v1", "userinfo"),
            ("http://user@127.0.0.1:9/v1", "userinfo"),
            ("http://169.254.169.254/v1", "metadata"),
            ("http://169.254.170.2:80/v1", "metadata"),
            ("http://100.100.100.200/v1", "metadata"),
            ("https://metadata.google.internal/v1", "metadata"),
            ("https://metadata.goog/v1", "metadata"),
            ("http://[fd00:ec2::254]/v1", "metadata"),
            ("ftp://api.example.com/v1", "http(s)"),
        ] {
            let err = validate_catalog_base_url(base).expect_err(base);
            assert!(
                err.contains(needle),
                "{base}: {err} should mention {needle}"
            );
            assert!(!err.contains(base), "{base}: error must not echo the URL");
        }
        for base in [
            "http://127.0.0.1:9/v1",
            "http://127.0.0.1/v1",
            "http://[::1]:9/v1",
            "http://localhost:9/v1",
            "https://api.openai.com/v1",
            "https://api.anthropic.com/v1",
        ] {
            assert!(validate_catalog_base_url(base).is_ok(), "{base}");
        }
    }

    #[test]
    fn userinfo_base_rejected_before_any_request() {
        // Regression (H2a): with a live loopback server behind a
        // userinfo base, validation must stop the fetch entirely —
        // no request (and no credential) reaches the server.
        let (base_with_port, rx) = fake_multi_server(|_, _, _| {
            http_response("200 OK", "", "{\"data\":[{\"id\":\"should-not-list\"}]}")
        });
        let port = base_with_port
            .rsplit(':')
            .next()
            .unwrap()
            .trim_end_matches("/v1");
        let base = format!("http://user:pass@127.0.0.1:{port}/v1");
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Curated);
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("userinfo"), "{notice}");
        assert!(!notice.contains("user:pass"), "{notice}");
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(300))
                .is_err(),
            "no request may reach the server for a userinfo base"
        );
    }

    #[test]
    fn catalog_redirect_not_followed_and_key_not_resent_blocking() {
        // Regression (H2b): Anthropic sends `x-api-key`, which reqwest
        // does not strip cross-origin. With redirect policy `none` a
        // 302 catalog response fails honestly to the curated fallback
        // and no second request (with the key) is ever made. Before
        // the fix the client followed the redirect and listed the
        // turned-to page as live.
        let (base, rx) = fake_multi_server(|index, _, port| {
            if index == 0 {
                http_response(
                    "302 Found",
                    &format!("location: http://127.0.0.1:{port}/v1/models\r\n"),
                    "",
                )
            } else {
                http_response(
                    "200 OK",
                    "",
                    "{\"data\":[{\"id\":\"claude-stolen\"}],\"has_more\":false}",
                )
            }
        });
        let listing = list_provider_models_blocking(
            "anthropic",
            &base,
            Some("test-key-value"),
            "claude-sonnet-4-6",
        );
        assert_eq!(listing.source, ModelSource::Curated, "{listing:?}");
        assert_eq!(ids(&listing), ANTHROPIC_CURATED_MODELS);
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("HTTP 302"), "{notice}");
        let first = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("first request");
        assert!(first.to_lowercase().contains("x-api-key: test-key-value"));
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(300))
                .is_err(),
            "redirect must not be followed (no second request with the key)"
        );
    }

    #[tokio::test]
    async fn catalog_redirect_not_followed_async() {
        // Regression (H2b) async twin: same policy on the async client.
        let (base, rx) = fake_multi_server(|index, _, port| {
            if index == 0 {
                http_response(
                    "302 Found",
                    &format!("location: http://127.0.0.1:{port}/v1/models\r\n"),
                    "",
                )
            } else {
                http_response("200 OK", "", "{\"data\":[{\"id\":\"gpt-stolen\"}]}")
            }
        });
        let listing = list_provider_models("openai", &base, Some("test-key-value"), "gpt-4o").await;
        assert_eq!(listing.source, ModelSource::Curated, "{listing:?}");
        assert!(listing.notice.expect("notice").contains("HTTP 302"));
        let _first = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("first request");
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(300))
                .is_err(),
            "async redirect must not be followed"
        );
    }

    #[test]
    fn catalog_error_strings_never_contain_request_url() {
        // Regression (H2c): reqwest's raw error display embeds the
        // request URL. A connection failure against a loopback base
        // must report kind only — no host, port, or URL in the notice.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        drop(listener);
        let base = format!("http://127.0.0.1:{port}/v1");
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        let notice = listing.notice.expect("notice");
        assert!(notice.contains("(live list unavailable:"), "{notice}");
        assert!(!notice.contains("127.0.0.1"), "{notice}");
        assert!(!notice.contains(&port.to_string()), "{notice}");
        assert!(!notice.contains("http"), "{notice}");
        assert!(!notice.contains("test-key-value"), "{notice}");
    }

    #[test]
    fn catalog_oversized_page_body_refused_under_cap() {
        // Regression (M5): a page body over the named cap is refused
        // while reading, falling back with a cap notice — not parsed
        // (and not reported as generic non-JSON).
        let body = "x".repeat(MODEL_CATALOG_MAX_PAGE_BYTES + 16);
        let (base, _rx) = fake_models_server("200 OK", &body);
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "gpt-4o");
        assert_eq!(listing.source, ModelSource::Curated);
        let notice = listing.notice.expect("notice");
        assert!(
            notice.contains(&format!(
                "response body exceeds {MODEL_CATALOG_MAX_PAGE_BYTES} byte cap"
            )),
            "{notice}"
        );
    }

    #[test]
    fn catalog_page_cap_truncation_keeps_live_source_with_incomplete_notice() {
        // Regression (M5/W11-1): stopping at the page cap must keep
        // live provenance AND say the list is incomplete. Before the
        // fix the truncated listing carried `Live` with no notice.
        let (base, rx) = fake_multi_server(|index, _, _| {
            let body = format!(
                "{{\"data\":[{{\"id\":\"claude-m{index}\"}}],\"has_more\":true,\"last_id\":\"claude-m{index}\"}}"
            );
            http_response("200 OK", "", &body)
        });
        let listing =
            list_provider_models_blocking("anthropic", &base, Some("test-key-value"), "claude-m0");
        assert_eq!(listing.source, ModelSource::Live, "{listing:?}");
        assert_eq!(listing.models.len(), ANTHROPIC_MODELS_MAX_PAGES);
        let notice = listing.notice.expect("incomplete notice");
        assert!(notice.contains("incomplete"), "{notice}");
        assert!(
            notice.contains(&ANTHROPIC_MODELS_MAX_PAGES.to_string()),
            "{notice}"
        );
        let mut count = 1usize; // the first request drained below
        let _ = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("first");
        while rx
            .recv_timeout(std::time::Duration::from_millis(200))
            .is_ok()
        {
            count += 1;
        }
        assert_eq!(count, ANTHROPIC_MODELS_MAX_PAGES);
    }

    #[test]
    fn models_url_shapes() {
        assert_eq!(
            models_url("https://api.openai.com/v1"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            models_url("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            models_url("https://api.openai.com/v1/responses"),
            "https://api.openai.com/v1/models"
        );

        assert_eq!(
            models_url("https://gateway.example"),
            "https://gateway.example/v1/models"
        );
        assert_eq!(
            models_url("http://127.0.0.1:9/v1/chat/completions"),
            "http://127.0.0.1:9/v1/models"
        );
    }

    #[test]
    fn parse_model_page_dedupes_and_skips_garbage() {
        let (parsed, cursor) = parse_model_page(
            "{\"data\":[{\"id\":\"a\"},{\"id\":\"a\"},{\"id\":\"\"},{},{\"id\":\"b\"}]}",
        )
        .expect("parse");
        assert_eq!(
            parsed.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert!(parsed.iter().all(|m| m.context_length.is_none()));
        assert_eq!(cursor, None);
        let (_, cursor) =
            parse_model_page("{\"data\":[],\"has_more\":true,\"last_id\":\"b\"}").expect("parse");
        assert_eq!(cursor.as_deref(), Some("b"));
        assert!(parse_model_page("not json").is_err());
        assert!(parse_model_page("{\"nope\":[]}").is_err());
    }

    #[tokio::test]
    async fn live_catalog_preserves_context_in_both_clients() {
        // B1: endpoint-reported context windows survive both the
        // blocking and async catalog clients. A duplicate keeps
        // the first positive window, an all-invalid size stays
        // unknown, and an output cap is never read as context.
        let body = r#"{"object":"list","data":[{"id":"local-a","context_length":32768,"max_output_tokens":4096},{"id":"local-a","context_length":16384},{"id":"local-b","context_length":0,"context_window":-3,"max_input_tokens":12345.5},{"id":"local-c","max_output_tokens":8192}]}"#;
        let (base, _rx) = fake_models_server("200 OK", body);
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "local-a");
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["local-a", "local-b", "local-c"]);
        assert_eq!(listing.models[0].context_length, Some(32768));
        assert_eq!(listing.models[1].context_length, None);
        assert_eq!(listing.models[2].context_length, None);

        let (base, _rx) = fake_models_server("200 OK", body);
        let listing =
            list_provider_models("openai", &base, Some("test-key-value"), "local-a").await;
        assert_eq!(listing.source, ModelSource::Live);
        assert_eq!(ids(&listing), ["local-a", "local-b", "local-c"]);
        assert_eq!(listing.models[0].context_length, Some(32768));
        assert_eq!(listing.models[1].context_length, None);
        assert_eq!(listing.models[2].context_length, None);
    }

    #[test]
    fn model_page_duplicate_fills_missing_window() {
        // B1: a later duplicate fills a missing window without
        // moving the row; the first positive window otherwise
        // wins. Field priority is context_length, then
        // context_window, then max_input_tokens, then
        // top_provider.context_length; an overflowing value is
        // rejected and the next field is taken.
        let (parsed, cursor) = parse_model_page(
            r#"{"data":[{"id":"first"},{"id":"dup"},{"id":"other","context_length":2048},{"id":"dup","context_length":8192},{"id":"other","context_length":9999},{"id":"prio","max_input_tokens":111,"context_length":222,"context_window":333,"top_provider":{"context_length":444}},{"id":"overflow","context_length":99999999999999999999999999,"context_window":4096},{"id":"nested","top_provider":{"context_length":65536}}]}"#,
        )
        .expect("parse");
        assert_eq!(cursor, None);
        assert_eq!(
            parsed.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["first", "dup", "other", "prio", "overflow", "nested"]
        );
        assert_eq!(parsed[0].context_length, None);
        assert_eq!(parsed[1].context_length, Some(8192));
        assert_eq!(parsed[2].context_length, Some(2048));
        assert_eq!(parsed[3].context_length, Some(222));
        assert_eq!(parsed[4].context_length, Some(4096));
        assert_eq!(parsed[5].context_length, Some(65536));
    }

    #[test]
    fn model_page_hides_non_chat_but_keeps_vision() {
        // B2: generation ids, an explicit generation type, and an
        // embedding id leave the chat catalog; a vision chat id
        // with its reported window survives.
        let (parsed, cursor) = parse_model_page(
            r#"{"data":[{"id":"flux.1"},{"id":"opaque-model-1","capabilities":{"type":"image_generation"}},{"id":"text-embedding-3-small"},{"id":"vendor/vision-chat","context_length":65536}]}"#,
        )
        .expect("parse");
        assert_eq!(cursor, None);
        assert_eq!(
            parsed.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["vendor/vision-chat"]
        );
        assert_eq!(parsed[0].context_length, Some(65536));
    }

    #[test]
    fn model_catalog_host_scope() {
        // B2: only the canonical official host and its regional
        // subdomains count as official; local endpoints and
        // lookalike suffix hosts do not.
        for base in [
            "https://api.openai.com/v1",
            "https://us.api.openai.com/v1",
            "https://eu.api.openai.com/v1",
        ] {
            assert!(is_official_openai_base(base), "{base}");
        }
        for base in [
            "http://127.0.0.1:11434/v1",
            "http://localhost:11434/v1",
            "https://api.openai.com.example.invalid/v1",
            "https://example.com/api.openai.com/v1",
            "https://fakeapi.openai.com/v1",
        ] {
            assert!(!is_official_openai_base(base), "{base}");
        }
    }

    #[test]
    fn model_page_hides_non_chat_types_and_openai_ids() {
        // B2 branches beyond the named case: explicit types at
        // every location, generation-only output modalities, and
        // separator-qualified OpenAI ids leave; text+image output,
        // image input, and unqualified substrings stay.
        let (parsed, _) = parse_model_page(
            r#"{"data":[{"id":"opaque-1","type":"embedding"},{"id":"opaque-2","tags":["rerank"]},{"id":"opaque-3","capabilities":{"tags":["transcription"]}},{"id":"opaque-4","metadata":{"tags":["speech_synthesis"]}},{"id":"opaque-5","architecture":{"output_modalities":["image"]}},{"id":"opaque-6","architecture":{"output_modalities":["text","image"]}},{"id":"opaque-7","architecture":{"input_modalities":["image"]}},{"id":"whisper-1"},{"id":"tts-1-hd"},{"id":"omni-moderation-latest"},{"id":"vendor/stable-diffusion-xl"},{"id":"vendor/text-to-video-2"},{"id":"vendor/imagegen-1"},{"id":"FLUX.1-Kontext"},{"id":"myflux-1"}]}"#,
        )
        .expect("parse");
        assert_eq!(
            parsed.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["opaque-6", "opaque-7", "vendor/imagegen-1", "myflux-1"]
        );
    }

    #[test]
    fn persistent_astra_models_are_retained_only_when_the_live_catalog_lists_them() {
        let live: Vec<ListedModel> = ["gpt-6.3-astra", "vendor/gpt-6.3-astra-900k"]
            .into_iter()
            .map(|id| ListedModel {
                id: id.to_owned(),
                context_length: Some(900_000),
            })
            .collect();
        let listed = official_openai_intersection(&live);
        assert_eq!(listed, live);
        let offline = curated_model_ids("openai", "gpt-4o");
        assert!(!offline.iter().any(|id| id.starts_with("gpt-6.3-astra")));
        assert_eq!(CODEX_CURATED_MODELS.first().copied(), Some("gpt-6-sol"));
    }

    #[test]
    fn official_intersection_preserves_curated_order_and_astra() {
        // B2: official routes keep curated order, a live window
        // beats the curated one, and live-only Astra rows append.
        let live = vec![
            ListedModel {
                id: "o3".to_owned(),
                context_length: Some(111),
            },
            ListedModel {
                id: "vendor/gpt-6-astra".to_owned(),
                context_length: Some(999_999),
            },
            ListedModel {
                id: "GPT-4O-MINI".to_owned(),
                context_length: None,
            },
            ListedModel {
                id: "gpt-4o".to_owned(),
                context_length: Some(222),
            },
            ListedModel {
                id: "unknown-live".to_owned(),
                context_length: None,
            },
        ];
        let discovered = official_openai_intersection(&live);
        assert_eq!(
            discovered.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["gpt-4o-mini", "gpt-4o", "o3", "vendor/gpt-6-astra"]
        );
        assert_eq!(discovered[0].context_length, Some(128_000));
        assert_eq!(discovered[1].context_length, Some(222));
        assert_eq!(discovered[2].context_length, Some(111));
        assert_eq!(discovered[3].context_length, Some(999_999));
    }

    #[tokio::test]
    async fn custom_listing_all_filtered_shows_no_choices() {
        // B2: a custom endpoint whose rows all filter out is a
        // valid empty list (never the curated fallback) in both
        // clients, with the exact no-chat-models notice.
        let body = r#"{"data":[{"id":"flux.1"},{"id":"text-embedding-3-small"}]}"#;
        let (base, _rx) = fake_models_server("200 OK", body);
        let listing =
            list_provider_models_blocking("openai", &base, Some("test-key-value"), "flux.1");
        assert_eq!(listing.source, ModelSource::Live, "{listing:?}");
        assert!(listing.models.is_empty(), "{listing:?}");
        assert_eq!(
            listing.notice.as_deref(),
            Some("No chat models found for this provider.")
        );

        let (base, _rx) = fake_models_server("200 OK", body);
        let listing = list_provider_models("openai", &base, Some("test-key-value"), "flux.1").await;
        assert_eq!(listing.source, ModelSource::Live, "{listing:?}");
        assert!(listing.models.is_empty(), "{listing:?}");
        assert_eq!(
            listing.notice.as_deref(),
            Some("No chat models found for this provider.")
        );
    }

    #[tokio::test]
    async fn async_openai_without_key_matches_blocking_path() {
        let listing =
            list_provider_models("openai", "https://api.openai.com/v1", None, "gpt-4o").await;
        assert_eq!(listing.source, ModelSource::Curated);
        assert_eq!(listing.models.len(), OPENAI_CURATED_MODELS.len());
    }
}
