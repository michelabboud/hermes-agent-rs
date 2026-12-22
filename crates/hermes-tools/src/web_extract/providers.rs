//! Vendor extract dispatch (plan 08 E3a/E3b): Tavily, Exa,
//! Firecrawl, Keenable, Parallel and Perplexity.
//!
//! Mirrors upstream `tools/web_tools_extract.py` dispatch order for
//! the implemented vendors: every requested URL passes the public
//! HTTPS/secret guard before it is sent, vendor rows are correlated
//! back to requested URLs (per-input order and duplicates kept),
//! and every row reported under a different (redirected) URL is
//! re-gated before its text is released. Omitted URLs yield
//! [`super::NO_RESULT_ERROR`]. Whole-batch vendor failures are
//! per-URL entries, never a whole-call failure; only strict
//! provider selection (an explicit unsupported pin) refuses the
//! whole call.

use std::collections::{HashMap, HashSet, VecDeque};

use hermes_media::transport::{HttpBody, HttpRequest, join_url, validate_base_url};
use hermes_media::web_search::percent_encode;
use serde_json::{Value, json};

use super::{
    ExtractEntry, NO_RESULT_ERROR, SECRET_BLOCKED_ERROR, SSRF_BLOCKED_ERROR, WEB_EXTRACT_MAX_BYTES,
    WebExtractConfig, normalize_url_for_request, scrub_text_urls, scrub_url_for_display,
    url_carries_secret,
};
use crate::url_guard::{validate_public_https_url, validate_public_https_url_with};

const TAVILY: &str = "tavily";
const EXA: &str = "exa";
const FIRECRAWL: &str = "firecrawl";
const KEENABLE: &str = "keenable";
const PARALLEL: &str = "parallel";
const PERPLEXITY: &str = "perplexity";
/// Upstream Exa missing-key text (`plugins/web/exa/provider.py`),
/// returned verbatim per URL through the provider error channel.
const EXA_MISSING_KEY: &str =
    "EXA_API_KEY environment variable not set. Get your API key at https://exa.ai";
/// Upstream Parallel missing-key text (`plugins/web/parallel/provider.py`),
/// verbatim per URL through the provider error channel.
const PARALLEL_MISSING_KEY: &str =
    "PARALLEL_API_KEY environment variable not set. Get your API key at https://parallel.ai";
/// Upstream Perplexity missing-key text (`plugins/web/perplexity/provider.py`),
/// verbatim per URL through the provider error channel.
const PERPLEXITY_MISSING_KEY: &str =
    "PERPLEXITY_API_KEY is not set. Get a key at https://www.perplexity.ai/account/api";
/// Keenable fetch wall clock (upstream `timeout=30` on the fetch call).
const KEENABLE_EXTRACT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// Upstream extract-backend hint (`web_tools_extract.py`).
const EXTRACT_BACKENDS_HINT: &str = "firecrawl, tavily, keenable, exa, or parallel.";

/// One vendor row before correlation: `url` is the reported
/// (final) URL facing the final-URL gate. `corr_url` overrides
/// the correlation key when the vendor reports the requested URL
/// separately from the final one (Firecrawl `metadata.sourceURL`),
/// or when a per-URL call pins the row to its input (Firecrawl /
/// Keenable scrape/fetch failures). `None` correlates by `url`.
struct VendorRow {
    url: String,
    corr_url: Option<String>,
    title: String,
    content: String,
    error: Option<String>,
}

/// The pinned vendor this dispatch can execute.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProviderKind {
    Tavily,
    Exa,
    Firecrawl,
    Keenable,
    Parallel,
    Perplexity,
}

impl ProviderKind {
    fn canonical(self) -> &'static str {
        match self {
            ProviderKind::Tavily => TAVILY,
            ProviderKind::Exa => EXA,
            ProviderKind::Firecrawl => FIRECRAWL,
            ProviderKind::Keenable => KEENABLE,
            ProviderKind::Parallel => PARALLEL,
            ProviderKind::Perplexity => PERPLEXITY,
        }
    }
    fn display_name(self) -> &'static str {
        match self {
            ProviderKind::Tavily => "Tavily",
            ProviderKind::Exa => "Exa",
            ProviderKind::Firecrawl => "Firecrawl",
            ProviderKind::Keenable => "Keenable",
            ProviderKind::Parallel => "Parallel",
            ProviderKind::Perplexity => "Perplexity",
        }
    }
}

/// Upstream strict-selection error (`_strict_selection_error` over
/// `selection_error`): the stored pin names no registered extract
/// provider, and selection never silently switches backends.
fn strict_selection_error(pin: &str) -> String {
    format!(
        "web is configured to use '{pin}' (set via hermes tools), but no registered web extract provider has that name. Run 'hermes tools' to change it."
    )
}

/// Resolve the configured pin (trimmed, case-insensitive) to an
/// executable vendor, mirroring `_resolve_extract_provider`: the
/// six extract vendors dispatch, known search-only backends get
/// the search-only refusal naming their display name, and every
/// other explicit pin gets the strict-selection refusal. `None`
/// is the unpinned direct-fetch case and never reaches here.
fn resolve_pin(pin: &str) -> Result<ProviderKind, String> {
    let lowered = pin.trim().to_ascii_lowercase();
    match lowered.as_str() {
        TAVILY => Ok(ProviderKind::Tavily),
        EXA => Ok(ProviderKind::Exa),
        FIRECRAWL => Ok(ProviderKind::Firecrawl),
        KEENABLE => Ok(ProviderKind::Keenable),
        PARALLEL => Ok(ProviderKind::Parallel),
        PERPLEXITY => Ok(ProviderKind::Perplexity),
        "ddgs" | "duckduckgo" => Err(search_only_error("DuckDuckGo (ddgs)")),
        "brave-free" | "brave" => Err(search_only_error("Brave Search (Free)")),
        "searxng" => Err(search_only_error("SearXNG")),
        "xai" => Err(search_only_error("xAI Web Search (Grok)")),
        "openai-native" | "openai_native" => Err(search_only_error(
            "OpenAI Native Web Search (Codex Responses)",
        )),
        _ => Err(strict_selection_error(&lowered)),
    }
}

fn search_only_error(display_name: &str) -> String {
    format!(
        "{display_name} is a search-only backend and cannot extract URL content. Set web.extract_backend to {EXTRACT_BACKENDS_HINT}"
    )
}

/// Dispatch `urls` to the pinned vendor provider and return one
/// aligned entry per input URL (order and duplicates preserved).
/// `Err` is the whole-call strict-selection refusal text for an
/// explicit unsupported pin (upstream `_resolve_extract_provider`
/// error channel); per-URL failures ride in the entries.
pub(super) async fn provider_extract(
    config: &WebExtractConfig,
    urls: &[String],
    format: Option<&str>,
) -> Result<Vec<ExtractEntry>, String> {
    // Only Firecrawl consumes the format hint (its `formats` list);
    // every other vendor accepts and ignores it, upstream-style.
    let Some(pin) = config
        .extract_provider
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
    else {
        // Unpinned callers take the direct-fetch path; this guard
        // keeps the function total if reused without a pin.
        return Ok(no_result_entries(urls));
    };
    let kind = resolve_pin(pin)?;

    // Pre-fill every slot with the omission error, then overwrite:
    // blocked inputs, batch failures and correlations all land by
    // position, and an unmatched slot keeps the no-result entry.
    let mut slots: Vec<ExtractEntry> = no_result_entries(urls);
    let mut safe_positions: Vec<usize> = Vec::new();
    let mut safe_urls: Vec<String> = Vec::new();
    for (index, url) in urls.iter().enumerate() {
        if url_carries_secret(url) {
            slots[index] = ExtractEntry {
                url: scrub_url_for_display(url),
                title: String::new(),
                content: String::new(),
                error: Some(SECRET_BLOCKED_ERROR.to_string()),
            };
        } else if public_https_gate(config, url).await.is_err() {
            slots[index] = ExtractEntry {
                url: scrub_url_for_display(url),
                title: String::new(),
                content: String::new(),
                error: Some(SSRF_BLOCKED_ERROR.to_string()),
            };
        } else {
            safe_positions.push(index);
            safe_urls.push(url.clone());
        }
    }
    if safe_urls.is_empty() {
        return Ok(slots);
    }

    match dispatch_vendor(config, kind, &safe_urls, format).await {
        Err(batch_error) => {
            for (slot, url) in safe_positions.iter().zip(safe_urls.iter()) {
                slots[*slot] = ExtractEntry {
                    url: scrub_url_for_display(url),
                    title: String::new(),
                    content: String::new(),
                    error: Some(batch_error.clone()),
                };
            }
        }
        Ok(rows) => {
            correlate(config, &safe_urls, &safe_positions, rows, &mut slots).await;
        }
    }
    Ok(slots)
}

fn no_result_entries(urls: &[String]) -> Vec<ExtractEntry> {
    urls.iter()
        .map(|url| ExtractEntry {
            url: scrub_url_for_display(url),
            title: String::new(),
            content: String::new(),
            error: Some(NO_RESULT_ERROR.to_string()),
        })
        .collect()
}

/// Public-HTTPS gate for one URL through the config's resolver
/// seam (system DNS when unset); any refusal maps to the SSRF
/// entry text. Secret-shaped URLs are refused by the caller first
/// so the secret-specific text wins there.
async fn public_https_gate(config: &WebExtractConfig, url: &str) -> Result<(), String> {
    let checked = match &config.dns_resolver {
        Some(resolver) => validate_public_https_url_with(url, resolver.as_ref()).await,
        None => validate_public_https_url(url).await,
    };
    checked
        .map(|_| ())
        .map_err(|_| SSRF_BLOCKED_ERROR.to_string())
}

/// Correlate vendor rows back to safe input slots by requested
/// URL (normalized form), consuming rows in vendor order per URL.
/// Rows naming no requested URL (redirect targets) fill the
/// earliest still-unmatched slots in order; a duplicate input
/// whose URL was already satisfied clones that outcome, so
/// duplicates survive a deduplicating vendor reply. Slots no row
/// reaches keep their pre-filled no-result entry.
async fn correlate(
    config: &WebExtractConfig,
    safe_urls: &[String],
    safe_positions: &[usize],
    rows: Vec<VendorRow>,
    slots: &mut [ExtractEntry],
) {
    let norm_keys: Vec<String> = safe_urls
        .iter()
        .map(|u| normalize_url_for_request(u))
        .collect();
    let requested: HashSet<&str> = norm_keys.iter().map(String::as_str).collect();
    let mut queues: HashMap<String, VecDeque<VendorRow>> = HashMap::new();
    let mut leftover: VecDeque<VendorRow> = VecDeque::new();
    for row in rows {
        let corr = row.corr_url.as_deref().unwrap_or(&row.url);
        let key = normalize_url_for_request(corr);
        if !corr.is_empty() && requested.contains(key.as_str()) {
            queues.entry(key).or_default().push_back(row);
        } else {
            leftover.push_back(row);
        }
    }
    let mut satisfied: HashMap<String, ExtractEntry> = HashMap::new();
    for (order, slot) in safe_positions.iter().enumerate() {
        let key = &norm_keys[order];
        let row = queues
            .get_mut(key)
            .and_then(VecDeque::pop_front)
            .or_else(|| leftover.pop_front());
        match row {
            Some(row) => {
                let entry = row_to_entry(config, row, &safe_urls[order]).await;
                satisfied
                    .entry(key.clone())
                    .or_insert_with(|| entry.clone());
                slots[*slot] = entry;
            }
            None => {
                if let Some(done) = satisfied.get(key) {
                    slots[*slot] = done.clone();
                }
            }
        }
    }
}

/// One vendor row → model entry. Error rows pass through with
/// scrubbed text (upstream `_gate_final_urls` skips gating when
/// an error is present). Success rows reported under a URL other
/// than the requested one face the final-URL gate — secret scan,
/// then the public-HTTPS guard — and a refusal withholds the
/// text (upstream `_final_url_refusal` shape: final URL and
/// title kept, content emptied).
async fn row_to_entry(
    config: &WebExtractConfig,
    row: VendorRow,
    requested_url: &str,
) -> ExtractEntry {
    let display_url = scrub_url_for_display(&row.url);
    if let Some(error) = row.error {
        return ExtractEntry {
            url: display_url,
            title: row.title,
            content: row.content,
            error: Some(scrub_text_urls(&error)),
        };
    }
    if normalize_url_for_request(&row.url) != normalize_url_for_request(requested_url) {
        let refusal = if url_carries_secret(&row.url) {
            Some(SECRET_BLOCKED_ERROR.to_string())
        } else if public_https_gate(config, &row.url).await.is_err() {
            Some(SSRF_BLOCKED_ERROR.to_string())
        } else {
            None
        };
        if let Some(error) = refusal {
            return ExtractEntry {
                url: display_url,
                title: row.title,
                content: String::new(),
                error: Some(error),
            };
        }
    }
    ExtractEntry {
        url: display_url,
        title: row.title,
        content: row.content,
        error: None,
    }
}

/// Resolved endpoint for one canonical provider: the configured
/// slot when present, else the provider default base with no
/// key. Bases validate like the search slots (an invalid base
/// selects the default here; the registering layer pre-validates
/// operator bases and fails its build instead).
fn endpoint_for(
    config: &WebExtractConfig,
    kind: ProviderKind,
) -> hermes_media::web_search::WebProviderEndpoint {
    use hermes_media::web_search::WebProviderEndpoint;
    let default_base = match kind {
        ProviderKind::Tavily => hermes_media::web_search::DEFAULT_TAVILY_BASE_URL,
        ProviderKind::Exa => hermes_media::web_search::DEFAULT_EXA_BASE_URL,
        ProviderKind::Firecrawl => hermes_media::web_search::DEFAULT_FIRECRAWL_BASE_URL,
        ProviderKind::Keenable => hermes_media::web_search::DEFAULT_KEENABLE_BASE_URL,
        ProviderKind::Parallel => hermes_media::web_search::DEFAULT_PARALLEL_BASE_URL,
        ProviderKind::Perplexity => hermes_media::web_search::DEFAULT_PERPLEXITY_BASE_URL,
    };
    let Some(slot) = config.provider_endpoints.get(kind.canonical()) else {
        return WebProviderEndpoint {
            base_url: default_base.to_string(),
            api_key: None,
        };
    };
    WebProviderEndpoint {
        base_url: validate_base_url(slot.base_url.trim())
            .unwrap_or_else(|_| default_base.to_string()),
        api_key: slot
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(str::to_owned),
    }
}

/// One bounded vendor call returning `(status, body)` without
/// judging the status: timeout names the provider, transport
/// failures wrap the scrubbed detail. The transport never
/// follows redirects (policy `none` wiring) and the body is
/// capped by `execute_limited`. A zero deadline disables the
/// deadline. Per-URL vendors (Firecrawl, Keenable) judge typed
/// error envelopes themselves; batch vendors go through
/// [`vendor_post`].
async fn vendor_send_raw(
    config: &WebExtractConfig,
    kind: ProviderKind,
    req: HttpRequest,
    deadline: std::time::Duration,
) -> Result<(u16, Vec<u8>), String> {
    let display = kind.display_name();
    let send = config
        .transport
        .execute_limited(&req, WEB_EXTRACT_MAX_BYTES);
    let resp = if deadline.is_zero() {
        send.await
    } else {
        match tokio::time::timeout(deadline, send).await {
            Ok(resp) => resp,
            Err(_) => {
                return Err(format!(
                    "Extract timed out after {}s via {}",
                    deadline.as_secs(),
                    kind.canonical()
                ));
            }
        }
    }
    .map_err(|e| scrub_text_urls(&format!("{display} extract failed: {e}")))?;
    Ok((resp.status, resp.body))
}

/// One vendor extract POST. Returns the parsed JSON object on a
/// 2xx reply; every failure becomes the per-URL batch error text
/// (upstream `run_extract` channel): transport/parse failures
/// wrap the scrubbed detail, and a non-2xx reply surfaces its
/// scrubbed body (`http_status_detail` shape). The deadline is
/// `web.extract_timeout` (zero disables).
async fn vendor_post(
    config: &WebExtractConfig,
    kind: ProviderKind,
    req: HttpRequest,
) -> Result<Value, String> {
    let display = kind.display_name();
    let (status, body) = vendor_send_raw(config, kind, req, config.extract_timeout).await?;
    if !(200..300).contains(&status) {
        let detail = String::from_utf8_lossy(&body).trim().to_string();
        let text = if detail.is_empty() {
            format!("HTTP {status}")
        } else {
            detail
        };
        return Err(scrub_text_urls(&text));
    }
    let data: Value = serde_json::from_slice(&body)
        .map_err(|e| scrub_text_urls(&format!("{display} extract failed: not JSON: {e}")))?;
    if !data.is_object() {
        return Err(scrub_text_urls(&format!(
            "{display} extract failed: response was not a JSON object"
        )));
    }
    Ok(data)
}

async fn dispatch_vendor(
    config: &WebExtractConfig,
    kind: ProviderKind,
    urls: &[String],
    format: Option<&str>,
) -> Result<Vec<VendorRow>, String> {
    match kind {
        ProviderKind::Tavily => tavily_extract(config, urls).await,
        ProviderKind::Exa => exa_extract(config, urls).await,
        ProviderKind::Firecrawl => firecrawl_extract(config, urls, format).await,
        ProviderKind::Keenable => keenable_extract(config, urls).await,
        ProviderKind::Parallel => parallel_extract(config, urls).await,
        ProviderKind::Perplexity => perplexity_extract(config, urls).await,
    }
}

/// Tavily extract (upstream `plugins/web/tavily/provider.py`
/// `extract`): `POST {base}/extract` with
/// `{urls, include_images: false}`, `X-Client-Name: hermes-agent`,
/// and either `Authorization: Bearer <key>` (keyed) or
/// `X-Tavily-Access-Mode: keyless` (unkeyed — reachable here only
/// through the explicit pin, never autodetect). Rows parse from
/// `results[].raw_content` (falling back to `content`), plus
/// `failed_results` and `failed_urls` error rows.
async fn tavily_extract(
    config: &WebExtractConfig,
    urls: &[String],
) -> Result<Vec<VendorRow>, String> {
    let endpoint = endpoint_for(config, ProviderKind::Tavily);
    let mut headers = vec![
        ("x-client-name".into(), "hermes-agent".into()),
        ("content-type".into(), "application/json".into()),
    ];
    match &endpoint.api_key {
        Some(api_key) => {
            headers.push(("authorization".into(), format!("Bearer {api_key}")));
        }
        None => headers.push(("x-tavily-access-mode".into(), "keyless".into())),
    }
    let req = HttpRequest {
        method: "POST".into(),
        url: join_url(&endpoint.base_url, "/extract"),
        headers,
        body: HttpBody::Json(json!({
            "urls": urls,
            "include_images": false,
        })),
    };
    let data = vendor_post(config, ProviderKind::Tavily, req).await?;
    let mut rows = Vec::new();
    if let Some(results) = data.get("results").and_then(Value::as_array) {
        for r in results {
            let raw = str_field(r, "raw_content");
            let content = if raw.is_empty() {
                str_field(r, "content")
            } else {
                raw
            };
            rows.push(VendorRow {
                url: str_field(r, "url"),
                corr_url: None,
                title: str_field(r, "title"),
                content,
                error: None,
            });
        }
    }
    if let Some(failed) = data.get("failed_results").and_then(Value::as_array) {
        for f in failed {
            let error = str_field(f, "error");
            rows.push(VendorRow {
                url: str_field(f, "url"),
                corr_url: None,
                title: String::new(),
                content: String::new(),
                error: Some(if error.is_empty() {
                    "extraction failed".to_string()
                } else {
                    error
                }),
            });
        }
    }
    if let Some(failed_urls) = data.get("failed_urls").and_then(Value::as_array) {
        for u in failed_urls {
            rows.push(VendorRow {
                url: u
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| u.to_string()),
                corr_url: None,
                title: String::new(),
                content: String::new(),
                error: Some("extraction failed".to_string()),
            });
        }
    }
    Ok(rows)
}

/// Exa extract (upstream `plugins/web/exa/provider.py` `extract`
/// over REST): `POST {base}/contents` with `{urls, text: true}`,
/// the key in `x-api-key` plus upstream's
/// `x-exa-integration: hermes-agent` header. Requires the
/// configured key; without one the batch fails with upstream's
/// missing-key text (the keyless MCP failover ring is not ported
/// in this build). Rows parse from `results[].text`, plus
/// `statuses` entries with `status == "error"` as vendor error
/// rows (origin status named when the crawl error reports one).
async fn exa_extract(config: &WebExtractConfig, urls: &[String]) -> Result<Vec<VendorRow>, String> {
    let endpoint = endpoint_for(config, ProviderKind::Exa);
    let Some(api_key) = endpoint.api_key.as_deref() else {
        return Err(EXA_MISSING_KEY.to_string());
    };
    let req = HttpRequest {
        method: "POST".into(),
        url: join_url(&endpoint.base_url, "/contents"),
        headers: vec![
            ("x-api-key".into(), api_key.to_string()),
            ("x-exa-integration".into(), "hermes-agent".into()),
            ("content-type".into(), "application/json".into()),
        ],
        body: HttpBody::Json(json!({
            "urls": urls,
            "text": true,
        })),
    };
    let data = vendor_post(config, ProviderKind::Exa, req).await?;
    let mut rows = Vec::new();
    if let Some(results) = data.get("results").and_then(Value::as_array) {
        for r in results {
            let text = str_field(r, "text");
            let content = if text.is_empty() {
                str_field(r, "content")
            } else {
                text
            };
            rows.push(VendorRow {
                url: str_field(r, "url"),
                corr_url: None,
                title: str_field(r, "title"),
                content,
                error: None,
            });
        }
    }
    if let Some(statuses) = data.get("statuses").and_then(Value::as_array) {
        for s in statuses {
            if str_field(s, "status").trim() != "error" {
                continue;
            }
            let mut url = str_field(s, "id");
            if url.is_empty() {
                url = str_field(s, "url");
            }
            let (code, reason) = exa_status_error(s.get("error"));
            rows.push(VendorRow {
                url,
                corr_url: None,
                title: String::new(),
                content: String::new(),
                error: Some(vendor_error_text(code, reason.as_deref())),
            });
        }
    }
    Ok(rows)
}

/// First non-empty string field among `keys`, else empty.
fn first_str_field(row: &Value, keys: &[&str]) -> String {
    for key in keys {
        let value = str_field(row, key);
        if !value.is_empty() {
            return value;
        }
    }
    String::new()
}

/// The status code an `HTTP <code> ...` error string names.
fn parse_http_status_prefix(text: &str) -> Option<i64> {
    let rest = text.trim().strip_prefix("HTTP ")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.len() == 3 {
        digits.parse().ok()
    } else {
        None
    }
}

/// Typed vendor error text from one error object: an origin
/// status field (>= 400) wins as `HTTP <code> from origin`, else
/// the first reason field, else the generic failure (upstream
/// `_common.vendor_error_entry` shape via [`vendor_error_text`]).
fn error_text_from_object(obj: &Value) -> String {
    let code = int_field(obj, "http_status_code")
        .or_else(|| int_field(obj, "status_code"))
        .or_else(|| int_field(obj, "statusCode"))
        .or_else(|| int_field(obj, "code"));
    let reason = first_str_field(
        obj,
        &["message", "error", "tag", "error_type", "type", "detail"],
    );
    vendor_error_text(code, (!reason.is_empty()).then_some(reason.as_str()))
}

/// Typed error from one vendor JSON envelope, when the envelope
/// carries one: an `error` string or object first, then a
/// top-level origin status field. `None` means no typed error is
/// present (callers fall back to their generic handling).
fn typed_origin_error(data: &Value) -> Option<String> {
    match data.get("error") {
        Some(Value::String(text)) if !text.trim().is_empty() => {
            let reason = text.trim();
            Some(vendor_error_text(
                parse_http_status_prefix(reason),
                Some(reason),
            ))
        }
        Some(obj) if obj.is_object() => Some(error_text_from_object(obj)),
        _ => {
            let code = int_field(data, "status_code").or_else(|| int_field(data, "statusCode"));
            let code = code.filter(|c| *c >= 400)?;
            let reason = first_str_field(data, &["message", "detail"]);
            Some(vendor_error_text(
                Some(code),
                (!reason.is_empty()).then_some(reason.as_str()),
            ))
        }
    }
}

/// Firecrawl `formats` for one extract call: the format hint
/// narrows to a single format (`html`, or `markdown`/`md`/`text`);
/// the default asks for both with markdown preferred downstream.
fn firecrawl_formats(format: Option<&str>) -> Vec<&'static str> {
    match format
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("html") => vec!["html"],
        Some("markdown" | "md" | "text") => vec!["markdown"],
        _ => vec!["markdown", "html"],
    }
}

/// Upstream `_with_scrape_status`: an origin status >= 400 in
/// the scrape metadata becomes the typed origin error; the
/// scraped body stays as content beside it.
fn with_scrape_status(status_code: Option<i64>) -> Option<String> {
    status_code
        .filter(|c| *c >= 400)
        .map(|c| format!("HTTP {c} from origin"))
}

/// Firecrawl extract (upstream `plugins/web/firecrawl/provider.py`
/// `_scrape_one` over `/v2/scrape`): one POST per URL with
/// `{url, formats, timeout: 60000}`, the key in
/// `Authorization: Bearer` when configured (a keyless explicit
/// pin sends none, as on the search wire). Rows correlate by
/// `data.metadata.sourceURL` while `data.metadata.url` is the
/// reported final URL facing the gate; content prefers the
/// `markdown` field over `html`; an origin `statusCode` >= 400
/// rides as the typed origin error beside the body
/// (`_with_scrape_status`). Per-URL transport/HTTP failures are
/// error rows for that URL, never a batch failure.
async fn firecrawl_extract(
    config: &WebExtractConfig,
    urls: &[String],
    format: Option<&str>,
) -> Result<Vec<VendorRow>, String> {
    let endpoint = endpoint_for(config, ProviderKind::Firecrawl);
    let formats = firecrawl_formats(format);
    let html_only = formats == ["html"];
    let mut rows = Vec::with_capacity(urls.len());
    for url in urls {
        let mut headers = vec![("content-type".into(), "application/json".into())];
        if let Some(api_key) = endpoint.api_key.as_deref() {
            headers.push(("authorization".into(), format!("Bearer {api_key}")));
        }
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(&endpoint.base_url, "/v2/scrape"),
            headers,
            body: HttpBody::Json(json!({
                "url": url,
                "formats": formats,
                "timeout": 60000,
            })),
        };
        let sent =
            vendor_send_raw(config, ProviderKind::Firecrawl, req, config.extract_timeout).await;
        rows.push(firecrawl_row(url, html_only, sent));
    }
    Ok(rows)
}

/// One Firecrawl scrape reply → its vendor row. `metadata.url`
/// is the final URL (upstream `_final_url`), `sourceURL` the
/// correlation key; either missing falls back to the requested
/// URL so the row always lands in its own slot.
fn firecrawl_row(
    requested: &str,
    html_only: bool,
    sent: Result<(u16, Vec<u8>), String>,
) -> VendorRow {
    let err_row = |error: String| VendorRow {
        url: requested.to_string(),
        corr_url: Some(requested.to_string()),
        title: String::new(),
        content: String::new(),
        error: Some(error),
    };
    let (status, body) = match sent {
        Ok(pair) => pair,
        Err(text) => return err_row(text),
    };
    let data: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(e) => return err_row(format!("Firecrawl extract failed: not JSON: {e}")),
    };
    if !(200..300).contains(&status) {
        let detail = first_str_field(&data, &["error", "message"]);
        let text = if !detail.is_empty() {
            detail
        } else {
            let raw = String::from_utf8_lossy(&body).trim().to_string();
            if raw.is_empty() {
                format!("HTTP {status}")
            } else {
                raw
            }
        };
        return err_row(scrub_text_urls(&text));
    }
    if data.get("success") == Some(&Value::Bool(false)) {
        let detail = first_str_field(&data, &["error", "message"]);
        return err_row(if detail.is_empty() {
            "extraction failed".to_string()
        } else {
            detail
        });
    }
    let payload = data.get("data").filter(|v| v.is_object()).unwrap_or(&data);
    let metadata = payload.get("metadata").filter(|v| v.is_object());
    let meta = |key: &str| -> String {
        metadata
            .and_then(|m| m.get(key))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_default()
    };
    let source_url = meta("sourceURL");
    let final_url = meta("url");
    let status_code = metadata
        .and_then(|m| int_field(m, "statusCode"))
        .or_else(|| metadata.and_then(|m| int_field(m, "status_code")));
    let markdown = {
        let value = str_field(payload, "markdown");
        if value.is_empty() {
            str_field(&data, "markdown")
        } else {
            value
        }
    };
    let html = {
        let value = str_field(payload, "html");
        if value.is_empty() {
            str_field(&data, "html")
        } else {
            value
        }
    };
    let content = if html_only {
        html
    } else if !markdown.is_empty() {
        markdown
    } else {
        html
    };
    VendorRow {
        url: if !final_url.is_empty() {
            final_url
        } else if !source_url.is_empty() {
            source_url.clone()
        } else {
            requested.to_string()
        },
        corr_url: Some(if !source_url.is_empty() {
            source_url
        } else {
            requested.to_string()
        }),
        title: meta("title"),
        content,
        error: with_scrape_status(status_code),
    }
}

/// Keenable extract (upstream `plugins/web/keenable/provider.py`
/// fetch over `/v1/fetch`): one GET per URL with the URL
/// percent-encoded in the `url` query parameter, the search
/// headers (`x-keenable-title`, keyed `Authorization: Bearer`)
/// and a 30-second deadline. Rows parse `{url, title, content}`.
/// A typed origin error in the envelope maps before any generic
/// vendor failure text; per-URL transport failures are error
/// rows for that URL, never a batch failure.
async fn keenable_extract(
    config: &WebExtractConfig,
    urls: &[String],
) -> Result<Vec<VendorRow>, String> {
    let endpoint = endpoint_for(config, ProviderKind::Keenable);
    let mut rows = Vec::with_capacity(urls.len());
    for url in urls {
        let mut headers = vec![("x-keenable-title".into(), "hermes-agent".into())];
        if let Some(api_key) = endpoint.api_key.as_deref() {
            headers.push(("authorization".into(), format!("Bearer {api_key}")));
        }
        let req = HttpRequest {
            method: "GET".into(),
            url: format!(
                "{}?url={}",
                join_url(&endpoint.base_url, "/v1/fetch"),
                percent_encode(url)
            ),
            headers,
            body: HttpBody::Empty,
        };
        let sent = vendor_send_raw(
            config,
            ProviderKind::Keenable,
            req,
            KEENABLE_EXTRACT_TIMEOUT,
        )
        .await;
        rows.push(keenable_row(url, sent));
    }
    Ok(rows)
}

/// One Keenable fetch reply → its vendor row, pinned to the
/// requested URL for correlation. A typed origin error (status
/// code in the envelope) wins over the generic vendor failure
/// text on reply statuses and success envelopes alike.
fn keenable_row(requested: &str, sent: Result<(u16, Vec<u8>), String>) -> VendorRow {
    let row = |url: String, title: String, content: String, error: Option<String>| VendorRow {
        url,
        corr_url: Some(requested.to_string()),
        title,
        content,
        error,
    };
    let (status, body) = match sent {
        Ok(pair) => pair,
        Err(text) => {
            return row(
                requested.to_string(),
                String::new(),
                String::new(),
                Some(text),
            );
        }
    };
    let parsed: Result<Value, serde_json::Error> = serde_json::from_slice(&body);
    if !(200..300).contains(&status) {
        let text = match &parsed {
            Ok(data) => typed_origin_error(data),
            Err(_) => None,
        }
        .unwrap_or_else(|| {
            let raw = String::from_utf8_lossy(&body).trim().to_string();
            if raw.is_empty() {
                format!("HTTP {status}")
            } else {
                scrub_text_urls(&raw)
            }
        });
        return row(
            requested.to_string(),
            String::new(),
            String::new(),
            Some(text),
        );
    }
    let data = match parsed {
        Ok(value) => value,
        Err(e) => {
            return row(
                requested.to_string(),
                String::new(),
                String::new(),
                Some(format!("Keenable extract failed: not JSON: {e}")),
            );
        }
    };
    let reported_url = {
        let value = str_field(&data, "url");
        if value.is_empty() {
            requested.to_string()
        } else {
            value
        }
    };
    let content = first_str_field(&data, &["content", "markdown", "text"]);
    let error = typed_origin_error(&data);
    row(reported_url, str_field(&data, "title"), content, error)
}

/// Parallel extract (upstream `plugins/web/parallel/provider.py`
/// `beta.extract`): `POST {base}/v1beta/extract` with
/// `{urls, full_content: true}`, the SDK `x-api-key` credential
/// and `parallel-beta` headers. Requires the configured key
/// (upstream missing-key text, zero HTTP without one). Content
/// prefers a row's `full_content`, else its excerpts joined with
/// a double newline; `errors[]` rows map through the typed
/// origin-error text.
async fn parallel_extract(
    config: &WebExtractConfig,
    urls: &[String],
) -> Result<Vec<VendorRow>, String> {
    let endpoint = endpoint_for(config, ProviderKind::Parallel);
    let Some(api_key) = endpoint.api_key.as_deref() else {
        return Err(PARALLEL_MISSING_KEY.to_string());
    };
    let req = HttpRequest {
        method: "POST".into(),
        url: join_url(&endpoint.base_url, "/v1beta/extract"),
        headers: vec![
            ("x-api-key".into(), api_key.to_string()),
            ("parallel-beta".into(), "search-extract-2025-10-10".into()),
            ("content-type".into(), "application/json".into()),
        ],
        body: HttpBody::Json(json!({
            "urls": urls,
            "full_content": true,
        })),
    };
    let data = vendor_post(config, ProviderKind::Parallel, req).await?;
    let mut rows = Vec::new();
    if let Some(results) = data.get("results").and_then(Value::as_array) {
        for r in results {
            let content = parallel_row_content(r);
            let error = if content.is_empty() && r.get("error").is_some() {
                Some(parallel_error_text(r))
            } else {
                None
            };
            rows.push(VendorRow {
                url: str_field(r, "url"),
                corr_url: None,
                title: str_field(r, "title"),
                content,
                error,
            });
        }
    }
    if let Some(errors) = data.get("errors").and_then(Value::as_array) {
        for e in errors {
            rows.push(VendorRow {
                url: str_field(e, "url"),
                corr_url: None,
                title: str_field(e, "title"),
                content: String::new(),
                error: Some(parallel_error_text(e)),
            });
        }
    }
    Ok(rows)
}

/// One Parallel result row's content: `full_content` when the
/// vendor returned it, else the excerpts joined with a double
/// newline (a bare string excerpt passes through as-is).
fn parallel_row_content(row: &Value) -> String {
    let full = str_field(row, "full_content");
    if !full.is_empty() {
        return full;
    }
    match row.get("excerpts") {
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join("\n\n"),
        Some(Value::String(text)) => text.clone(),
        _ => String::new(),
    }
}

/// Typed error text for one Parallel error row: a nested `error`
/// string/object first, else the row's own status/reason fields.
fn parallel_error_text(row: &Value) -> String {
    match row.get("error") {
        Some(Value::String(text)) if !text.trim().is_empty() => {
            let reason = text.trim();
            vendor_error_text(parse_http_status_prefix(reason), Some(reason))
        }
        Some(obj) if obj.is_object() => error_text_from_object(obj),
        _ => error_text_from_object(row),
    }
}

/// Upstream `_query_for_urls`: the snippets query naming every
/// requested URL.
fn perplexity_query_for_urls(urls: &[String]) -> String {
    format!(
        "Extract the full content of each of these URLs.\n{}",
        urls.join("\n")
    )
}

/// Perplexity extract (upstream `plugins/web/perplexity/provider.py`
/// snippets over `/sdk/content/snippets`): batch POST with the
/// upstream `_query_for_urls` query, `urls`, `max_tokens: 16384`
/// and `max_tokens_per_page: 4096`, the direct-wire bearer and
/// integration headers. Requires the configured key (upstream
/// missing-key text). Rows normalize per `_normalize_snippets`:
/// content is the first non-empty of `snippet`/`content`/`text`,
/// correlated back by URL.
async fn perplexity_extract(
    config: &WebExtractConfig,
    urls: &[String],
) -> Result<Vec<VendorRow>, String> {
    let endpoint = endpoint_for(config, ProviderKind::Perplexity);
    let Some(api_key) = endpoint.api_key.as_deref() else {
        return Err(PERPLEXITY_MISSING_KEY.to_string());
    };
    let req = HttpRequest {
        method: "POST".into(),
        url: join_url(&endpoint.base_url, "/sdk/content/snippets"),
        headers: vec![
            ("authorization".into(), format!("Bearer {api_key}")),
            ("content-type".into(), "application/json".into()),
            (
                "http-referer".into(),
                "https://hermes-agent.nousresearch.com".into(),
            ),
            ("x-title".into(), "Hermes Agent".into()),
            ("x-pplx-integration".into(), "hermes-agent".into()),
        ],
        body: HttpBody::Json(json!({
            "query": perplexity_query_for_urls(urls),
            "urls": urls,
            "max_tokens": 16384,
            "max_tokens_per_page": 4096,
        })),
    };
    let data = vendor_post(config, ProviderKind::Perplexity, req).await?;
    let mut rows = Vec::new();
    let items = ["results", "snippets", "data"]
        .iter()
        .find_map(|key| data.get(*key).and_then(Value::as_array));
    if let Some(items) = items {
        for r in items {
            rows.push(VendorRow {
                url: str_field(r, "url"),
                corr_url: None,
                title: str_field(r, "title"),
                content: first_str_field(r, &["snippet", "content", "text"]),
                error: None,
            });
        }
    }
    Ok(rows)
}

/// String field of a JSON object row (missing/non-string reads
/// empty, the upstream `r.get(key, "")` shape for these vendors).
fn str_field(row: &Value, key: &str) -> String {
    row.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_default()
}

/// Upstream `_common.vendor_error_entry` text for relayed fields:
/// `HTTP <code> from origin` when the vendor reports an origin
/// status >= 400, else the reason tag, else the generic failure.
fn vendor_error_text(code: Option<i64>, reason: Option<&str>) -> String {
    if let Some(code) = code.filter(|c| *c >= 400) {
        format!("HTTP {code} from origin")
    } else {
        match reason.map(str::trim).filter(|r| !r.is_empty()) {
            Some(reason) => reason.to_string(),
            None => "extraction failed".to_string(),
        }
    }
}

/// `(origin code, reason tag)` from one Exa `statuses[].error`
/// value (SDK object serialized): `http_status_code` wins, else
/// the code a `CRAWL_HTTP_<code>` / `CRAWL_NOT_FOUND` tag names —
/// upstream `_crawl_status` over `exa_crawl_status`. A bare string
/// error reads as the tag itself.
fn exa_status_error(error: Option<&Value>) -> (Option<i64>, Option<String>) {
    match error {
        Some(Value::String(tag)) => {
            let tag = tag.trim().to_string();
            (exa_crawl_status(&tag), Some(tag))
        }
        Some(obj) => {
            let tag = str_field(obj, "tag");
            let code = int_field(obj, "http_status_code")
                .or_else(|| int_field(obj, "code"))
                .or_else(|| exa_crawl_status(&tag));
            (code, (!tag.is_empty()).then_some(tag))
        }
        _ => (None, None),
    }
}

fn int_field(row: &Value, key: &str) -> Option<i64> {
    let value = row.get(key)?;
    value
        .as_i64()
        .or_else(|| value.as_u64().and_then(|n| i64::try_from(n).ok()))
}

/// The origin status an Exa crawl tag ends with
/// (`CRAWL_HTTP_429` → 429, `CRAWL_NOT_FOUND` → 404); `None`
/// otherwise (upstream `exa_crawl_status` suffix shape).
fn exa_crawl_status(tag: &str) -> Option<i64> {
    let tag = tag.trim();
    if tag.ends_with("CRAWL_NOT_FOUND") {
        return Some(404);
    }
    let start = tag.rfind("CRAWL_HTTP_")? + "CRAWL_HTTP_".len();
    let suffix = &tag[start..];
    if suffix.len() == 3 && suffix.bytes().all(|b| b.is_ascii_digit()) {
        suffix.parse().ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::url_guard::DnsResolver;
    use hermes_media::transport::{HttpBody, HttpRequest, HttpResponse};
    use hermes_media::{HttpTransport, error::MediaError};
    use serde_json::{Value, json};
    use std::collections::VecDeque;
    use std::net::IpAddr;
    use std::sync::{Arc, Mutex};

    /// Queued-response fake transport (the `web_extract` test
    /// pattern): requests are recorded, responses replayed in
    /// order, no network.
    struct FakeHttp {
        responses: Mutex<VecDeque<HttpResponse>>,
        requests: Arc<Mutex<Vec<HttpRequest>>>,
    }

    impl FakeHttp {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(responses.into()),
                requests: Arc::new(Mutex::new(Vec::new())),
            })
        }
        fn captured(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute(&self, req: &HttpRequest) -> hermes_media::error::Result<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| MediaError::Transport {
                    provider: "fake-http".into(),
                    detail: "no queued response".into(),
                })
        }
    }

    fn public_resolver() -> Arc<DnsResolver> {
        Arc::new(|host: String| {
            Box::pin(async move {
                if host == "evil.example.test" {
                    Ok(vec!["10.0.0.5".parse::<IpAddr>().unwrap()])
                } else {
                    Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()])
                }
            })
        })
    }

    fn json_response(status: u16, body: Value) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: serde_json::to_vec(&body).unwrap(),
        }
    }

    fn endpoint(
        base_url: &str,
        api_key: Option<String>,
    ) -> hermes_media::web_search::WebProviderEndpoint {
        hermes_media::web_search::WebProviderEndpoint {
            base_url: base_url.to_string(),
            api_key,
        }
    }

    fn pinned_config(
        fake: &Arc<FakeHttp>,
        pin: &str,
        endpoint: hermes_media::web_search::WebProviderEndpoint,
    ) -> WebExtractConfig {
        let mut config = WebExtractConfig::new(fake.clone());
        config.dns_resolver = Some(public_resolver());
        config.extract_provider = Some(pin.to_string());
        config.provider_endpoints.insert(pin.to_string(), endpoint);
        config
    }

    fn results(payload: &Value) -> &Vec<Value> {
        payload["results"].as_array().expect("results array")
    }

    #[tokio::test]
    async fn vendor_extract_checks_requested_and_final_hosts() {
        // Requested gate: a private-resolving input is refused
        // before sending; final gate: a vendor row under a
        // private final URL is refused and its text withheld.
        let fake = FakeHttp::new(vec![json_response(
            200,
            json!({"results": [{
                "url": "https://evil.example.test/page",
                "title": "Evil",
                "raw_content": "must not surface"
            }]}),
        )]);
        let config = pinned_config(
            &fake,
            "tavily",
            endpoint("https://vendor.example.invalid", None),
        );
        let payload = super::super::web_extract_payload(
            &config,
            &json!({"urls": [
                "https://example.test/page",
                "https://evil.example.test/page"
            ]}),
        )
        .await;
        let rows = results(&payload);
        assert_eq!(rows.len(), 2, "{payload}");
        assert!(
            rows[1]["error"]
                .as_str()
                .unwrap()
                .contains("private or internal"),
            "{payload}"
        );
        assert_eq!(rows[1]["content"], "");
        let captured = fake.captured();
        assert_eq!(
            captured.len(),
            1,
            "blocked input must never be sent to the vendor"
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["urls"], json!(["https://example.test/page"]));
            }
            other => panic!("expected JSON vendor body, got {other:?}"),
        }
        assert!(
            rows[0]["error"]
                .as_str()
                .unwrap()
                .contains("private or internal"),
            "final URL must be re-gated: {payload}"
        );
        assert_eq!(rows[0]["content"], "", "gated text withheld: {payload}");
        assert!(
            !payload.to_string().contains("must not surface"),
            "{payload}"
        );

        // Secret-carrying final URL: refused, token never echoed.
        let secret = format!("ghp_{}", "1234567890abcdef0123");
        let fake2 = FakeHttp::new(vec![json_response(
            200,
            json!({"results": [{
                "url": format!("https://example.test/final?t={secret}"),
                "title": "T",
                "raw_content": "token page body"
            }]}),
        )]);
        let config2 = pinned_config(
            &fake2,
            "tavily",
            endpoint("https://vendor.example.invalid", None),
        );
        let payload2 = super::super::web_extract_payload(
            &config2,
            &json!({"urls": ["https://example.test/start"]}),
        )
        .await;
        let rows2 = results(&payload2);
        assert!(
            rows2[0]["error"]
                .as_str()
                .unwrap()
                .contains("API key or token"),
            "{payload2}"
        );
        assert_eq!(rows2[0]["content"], "");
        assert!(!payload2.to_string().contains(&secret), "{payload2}");
        assert!(
            !payload2.to_string().contains("token page body"),
            "{payload2}"
        );
    }

    #[tokio::test]
    async fn tavily_reorders_results_and_failed_results() {
        let key = ["tvly", "fake", "1234567890"].join("-");
        let a = "https://example.test/a";
        let b = "https://example.test/b";
        let c = "https://example.test/c";
        let fake = FakeHttp::new(vec![json_response(
            200,
            json!({
                "results": [
                    {"url": c, "title": "C", "raw_content": "gamma"},
                    {"url": a, "title": "A", "raw_content": "alpha"}
                ],
                "failed_results": [{"url": b, "error": "boom: cannot fetch"}]
            }),
        )]);
        let config = pinned_config(
            &fake,
            "tavily",
            endpoint("https://tavily.example.invalid", Some(key.clone())),
        );
        let payload = super::super::web_extract_payload(&config, &json!({"urls": [a, b, c]})).await;
        let rows = results(&payload);
        assert_eq!(rows.len(), 3, "{payload}");
        assert_eq!(rows[0]["url"], a);
        assert_eq!(rows[0]["content"], "alpha");
        assert_eq!(rows[0]["error"], Value::Null);
        assert_eq!(rows[1]["url"], b);
        assert_eq!(rows[1]["content"], "");
        assert!(
            rows[1]["error"].as_str().unwrap().contains("boom"),
            "{payload}"
        );
        assert_eq!(rows[2]["url"], c);
        assert_eq!(rows[2]["content"], "gamma");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url, "https://tavily.example.invalid/extract",
            "{captured:?}"
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["urls"], json!([a, b, c]));
                assert_eq!(body["include_images"], false);
            }
            other => panic!("expected JSON vendor body, got {other:?}"),
        }
        let expected_auth = format!("Bearer {key}");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &expected_auth),
            "keyed Tavily header missing: {:?}",
            captured[0].headers
        );

        // Explicitly selected keyless: no key sends the keyless
        // header and no authorization header.
        let fake2 = FakeHttp::new(vec![json_response(
            200,
            json!({"results": [{"url": a, "title": "A", "raw_content": "alpha"}]}),
        )]);
        let config2 = pinned_config(
            &fake2,
            "tavily",
            endpoint("https://tavily.example.invalid", None),
        );
        let payload2 = super::super::web_extract_payload(&config2, &json!({"urls": [a]})).await;
        assert_eq!(results(&payload2)[0]["content"], "alpha", "{payload2}");
        let captured2 = fake2.captured();
        assert_eq!(captured2.len(), 1);
        assert!(
            captured2[0]
                .headers
                .iter()
                .any(|(k, v)| { k.eq_ignore_ascii_case("x-tavily-access-mode") && v == "keyless" }),
            "keyless header missing: {:?}",
            captured2[0].headers
        );
        assert!(
            !captured2[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
            "keyless request must carry no authorization header"
        );

        // Duplicates: a deduplicated vendor reply still fills
        // every duplicate input slot.
        let fake3 = FakeHttp::new(vec![json_response(
            200,
            json!({"results": [{"url": a, "title": "A", "raw_content": "alpha"}]}),
        )]);
        let config3 = pinned_config(
            &fake3,
            "tavily",
            endpoint("https://tavily.example.invalid", Some(key)),
        );
        let payload3 = super::super::web_extract_payload(&config3, &json!({"urls": [a, a]})).await;
        let rows3 = results(&payload3);
        assert_eq!(rows3.len(), 2, "{payload3}");
        assert_eq!(rows3[0]["content"], "alpha", "{payload3}");
        assert_eq!(rows3[1]["content"], "alpha", "{payload3}");
    }

    #[tokio::test]
    async fn exa_includes_status_errors_for_missing_pages() {
        let key = ["exa", "fake", "1234567890"].join("_");
        let ok = "https://example.test/ok";
        let x403 = "https://example.test/gone403";
        let x404 = "https://example.test/gone404";
        let fake = FakeHttp::new(vec![json_response(
            200,
            json!({
                "results": [{"url": ok, "title": "OK", "text": "body text"}],
                "statuses": [
                    {"id": ok, "status": "success"},
                    {"id": x403, "status": "error",
                     "error": {"tag": "CRAWL_HTTP_403", "http_status_code": 403}},
                    {"id": x404, "status": "error",
                     "error": {"tag": "CRAWL_NOT_FOUND"}}
                ]
            }),
        )]);
        let config = pinned_config(
            &fake,
            "exa",
            endpoint("https://exa.example.invalid", Some(key.clone())),
        );
        let payload =
            super::super::web_extract_payload(&config, &json!({"urls": [ok, x403, x404]})).await;
        let rows = results(&payload);
        assert_eq!(rows.len(), 3, "{payload}");
        assert_eq!(rows[0]["content"], "body text", "{payload}");
        assert_eq!(rows[0]["error"], Value::Null);
        assert_eq!(rows[1]["error"], "HTTP 403 from origin", "{payload}");
        assert_eq!(rows[1]["content"], "");
        assert_eq!(rows[2]["error"], "HTTP 404 from origin", "{payload}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://exa.example.invalid/contents");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("x-api-key") && v == &key),
            "x-api-key header missing: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["urls"], json!([ok, x403, x404]));
                assert_eq!(body["text"], true);
            }
            other => panic!("expected JSON vendor body, got {other:?}"),
        }
    }

    fn expect_rows(payload: &Value) -> &Vec<Value> {
        payload["results"]
            .as_array()
            .unwrap_or_else(|| panic!("expected results array, got {payload}"))
    }

    #[tokio::test]
    async fn firecrawl_extract_checks_metadata_final_url() {
        // Correlation rides `metadata.sourceURL`; the security gate
        // rides `metadata.url` (the final URL). Response 1 reports
        // a final URL equal to the *other* requested URL but must
        // still land in slot 0 (sourceURL correlation), with its
        // markdown preferred over html. Response 2's final URL
        // resolves private and its text must be withheld.
        let key = ["fc", "fake", "1234567890"].join("-");
        let a = "https://example.test/a";
        let b = "https://example.test/b";
        let fake = FakeHttp::new(vec![
            json_response(
                200,
                json!({"success": true, "data": {
                    "markdown": "FOR-A",
                    "html": "<p>html-a</p>",
                    "metadata": {"title": "A", "url": b, "sourceURL": a, "statusCode": 200}
                }}),
            ),
            json_response(
                200,
                json!({"success": true, "data": {
                    "markdown": "FOR-B-SECRET",
                    "html": "",
                    "metadata": {"title": "B", "url": "https://evil.example.test/final", "sourceURL": b, "statusCode": 200}
                }}),
            ),
        ]);
        let config = pinned_config(
            &fake,
            "firecrawl",
            endpoint("https://firecrawl.example.invalid", Some(key.clone())),
        );
        let payload = super::super::web_extract_payload(&config, &json!({"urls": [a, b]})).await;
        let rows = expect_rows(&payload);
        assert_eq!(rows.len(), 2, "{payload}");
        assert_eq!(rows[0]["url"], b, "{payload}");
        assert_eq!(rows[0]["content"], "FOR-A", "{payload}");
        assert_eq!(rows[0]["error"], Value::Null, "{payload}");
        assert!(
            rows[1]["error"]
                .as_str()
                .unwrap()
                .contains("private or internal"),
            "{payload}"
        );
        assert_eq!(rows[1]["content"], "", "{payload}");
        assert!(!payload.to_string().contains("FOR-B-SECRET"), "{payload}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        for (req, expected_url) in captured.iter().zip([a, b]) {
            assert_eq!(req.method, "POST");
            assert_eq!(req.url, "https://firecrawl.example.invalid/v2/scrape");
            let expected_auth = format!("Bearer {key}");
            assert!(
                req.headers
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &expected_auth),
                "firecrawl auth header missing: {:?}",
                req.headers
            );
            match &req.body {
                HttpBody::Json(body) => {
                    assert_eq!(body["url"], expected_url, "{body}");
                    assert_eq!(body["timeout"], 60000, "{body}");
                    let formats = body["formats"].as_array().expect("formats array");
                    assert!(
                        formats.iter().any(|f| f == "markdown"),
                        "markdown format missing: {body}"
                    );
                    assert!(
                        formats.iter().any(|f| f == "html"),
                        "html format missing: {body}"
                    );
                }
                other => panic!("expected JSON vendor body, got {other:?}"),
            }
        }

        // Origin status from metadata rides the entry as the typed
        // origin error, body retained (upstream `_with_scrape_status`).
        let fake2 = FakeHttp::new(vec![json_response(
            200,
            json!({"success": true, "data": {
                "markdown": "gone body",
                "metadata": {"title": "Gone", "url": a, "sourceURL": a, "statusCode": 404}
            }}),
        )]);
        let config2 = pinned_config(
            &fake2,
            "firecrawl",
            endpoint("https://firecrawl.example.invalid", Some(key)),
        );
        let payload2 = super::super::web_extract_payload(&config2, &json!({"urls": [a]})).await;
        let rows2 = expect_rows(&payload2);
        assert_eq!(rows2[0]["error"], "HTTP 404 from origin", "{payload2}");
        assert_eq!(rows2[0]["content"], "gone body", "{payload2}");
    }

    #[tokio::test]
    async fn keenable_extract_keeps_origin_error() {
        // Per-URL GET /v1/fetch with the URL percent-encoded; a
        // typed origin error (status code in the error object)
        // surfaces as the origin error, never the generic vendor
        // failure text.
        let key = ["kn", "fake", "1234567890"].join("-");
        let ok_url = "https://example.test/ok?x=1&y=2";
        let gone = "https://example.test/gone";
        let fake = FakeHttp::new(vec![
            json_response(
                200,
                json!({"url": ok_url, "title": "OK", "content": "keenable body"}),
            ),
            json_response(
                200,
                json!({"url": gone, "error": {"status_code": 403, "message": "origin forbidden"}}),
            ),
        ]);
        let config = pinned_config(
            &fake,
            "keenable",
            endpoint("https://keenable.example.invalid", Some(key.clone())),
        );
        let payload =
            super::super::web_extract_payload(&config, &json!({"urls": [ok_url, gone]})).await;
        let rows = expect_rows(&payload);
        assert_eq!(rows.len(), 2, "{payload}");
        assert_eq!(rows[0]["content"], "keenable body", "{payload}");
        assert_eq!(rows[0]["error"], Value::Null, "{payload}");
        assert_eq!(rows[1]["error"], "HTTP 403 from origin", "{payload}");
        assert_eq!(rows[1]["content"], "", "{payload}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 2, "{captured:?}");
        assert_eq!(captured[0].method, "GET");
        assert!(
            captured[0]
                .url
                .starts_with("https://keenable.example.invalid/v1/fetch?url="),
            "{}",
            captured[0].url
        );
        assert!(
            captured[0].url.contains("%3D1%26y%3D2"),
            "url must be percent-encoded: {}",
            captured[0].url
        );
        assert!(
            captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("x-keenable-title") && v == "hermes-agent"
            }),
            "keenable title header missing: {:?}",
            captured[0].headers
        );
        let expected_auth = format!("Bearer {key}");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &expected_auth),
            "keenable auth header missing: {:?}",
            captured[0].headers
        );
    }

    #[tokio::test]
    async fn parallel_extract_prefers_full_content() {
        // beta.extract sends urls + full_content:true; full_content
        // wins over excerpts, excerpts join with a double newline,
        // and typed error rows keep their origin status.
        let key = ["par", "fake", "1234567890"].join("-");
        let a = "https://example.test/a";
        let b = "https://example.test/b";
        let c = "https://example.test/c";
        let fake = FakeHttp::new(vec![json_response(
            200,
            json!({
                "results": [
                    {"url": a, "title": "A", "full_content": "FULL-A", "excerpts": ["ex-a-1", "ex-a-2"]},
                    {"url": b, "title": "B", "excerpts": ["ex-b-1", "ex-b-2"]}
                ],
                "errors": [
                    {"url": c, "status_code": 429, "error_type": "rate_limited"}
                ]
            }),
        )]);
        let config = pinned_config(
            &fake,
            "parallel",
            endpoint("https://parallel.example.invalid", Some(key.clone())),
        );
        let payload = super::super::web_extract_payload(&config, &json!({"urls": [a, b, c]})).await;
        let rows = expect_rows(&payload);
        assert_eq!(rows.len(), 3, "{payload}");
        assert_eq!(rows[0]["content"], "FULL-A", "{payload}");
        assert_eq!(rows[0]["error"], Value::Null, "{payload}");
        assert_eq!(rows[1]["content"], "ex-b-1\n\nex-b-2", "{payload}");
        assert_eq!(rows[2]["error"], "HTTP 429 from origin", "{payload}");
        assert_eq!(rows[2]["content"], "", "{payload}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://parallel.example.invalid/v1beta/extract"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("x-api-key") && v == &key),
            "x-api-key header missing: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["urls"], json!([a, b, c]));
                assert_eq!(body["full_content"], true);
            }
            other => panic!("expected JSON vendor body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn perplexity_extract_correlates_urls() {
        // Snippets correlate back to requested URLs by URL (the
        // vendor replies out of order); an omitted URL keeps the
        // no-result wording.
        let key = ["pplx", "fake", "1234567890"].join("-");
        let a = "https://example.test/a";
        let b = "https://example.test/b";
        let fake = FakeHttp::new(vec![json_response(
            200,
            json!({"results": [
                {"url": b, "title": "B", "snippet": "body-b"},
                {"url": a, "title": "A", "snippet": "body-a"}
            ]}),
        )]);
        let config = pinned_config(
            &fake,
            "perplexity",
            endpoint("https://perplexity.example.invalid", Some(key.clone())),
        );
        let payload = super::super::web_extract_payload(&config, &json!({"urls": [a, b]})).await;
        let rows = expect_rows(&payload);
        assert_eq!(rows.len(), 2, "{payload}");
        assert_eq!(rows[0]["url"], a, "{payload}");
        assert_eq!(rows[0]["content"], "body-a", "{payload}");
        assert_eq!(rows[1]["url"], b, "{payload}");
        assert_eq!(rows[1]["content"], "body-b", "{payload}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://perplexity.example.invalid/sdk/content/snippets"
        );
        let expected_auth = format!("Bearer {key}");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == &expected_auth),
            "perplexity auth header missing: {:?}",
            captured[0].headers
        );
        match &captured[0].body {
            HttpBody::Json(body) => {
                assert_eq!(body["urls"], json!([a, b]), "{body}");
                assert_eq!(body["max_tokens"], 16384, "{body}");
                assert_eq!(body["max_tokens_per_page"], 4096, "{body}");
                let query = body["query"].as_str().expect("query string");
                assert!(query.contains(a), "query must name {a}: {query}");
                assert!(query.contains(b), "query must name {b}: {query}");
            }
            other => panic!("expected JSON vendor body, got {other:?}"),
        }

        // Omitted URL: the no-result entry survives.
        let fake2 = FakeHttp::new(vec![json_response(
            200,
            json!({"results": [{"url": a, "title": "A", "snippet": "body-a"}]}),
        )]);
        let config2 = pinned_config(
            &fake2,
            "perplexity",
            endpoint("https://perplexity.example.invalid", Some(key)),
        );
        let payload2 = super::super::web_extract_payload(&config2, &json!({"urls": [a, b]})).await;
        let rows2 = expect_rows(&payload2);
        assert_eq!(rows2[0]["content"], "body-a", "{payload2}");
        assert!(
            rows2[1]["error"].as_str().unwrap().contains("no result"),
            "{payload2}"
        );
    }
}
