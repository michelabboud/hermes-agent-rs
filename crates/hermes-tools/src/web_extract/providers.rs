//! Vendor extract dispatch (plan 08 E3a): Tavily and Exa.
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
use serde_json::{Value, json};

use super::{
    ExtractEntry, NO_RESULT_ERROR, SECRET_BLOCKED_ERROR, SSRF_BLOCKED_ERROR, WEB_EXTRACT_MAX_BYTES,
    WebExtractConfig, normalize_url_for_request, scrub_text_urls, scrub_url_for_display,
    url_carries_secret,
};
use crate::url_guard::{validate_public_https_url, validate_public_https_url_with};

const TAVILY: &str = "tavily";
const EXA: &str = "exa";
/// Upstream Exa missing-key text (`plugins/web/exa/provider.py`),
/// returned verbatim per URL through the provider error channel.
const EXA_MISSING_KEY: &str =
    "EXA_API_KEY environment variable not set. Get your API key at https://exa.ai";
/// Upstream extract-backend hint (`web_tools_extract.py`).
const EXTRACT_BACKENDS_HINT: &str = "firecrawl, tavily, keenable, exa, or parallel.";

/// One vendor row before correlation: `url` doubles as the
/// correlation key and the reported (final) URL — these vendors
/// return a single URL per row, so the requested form correlates
/// and the returned form faces the final-URL gate.
struct VendorRow {
    url: String,
    title: String,
    content: String,
    error: Option<String>,
}

/// The pinned vendor this dispatch can execute.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProviderKind {
    Tavily,
    Exa,
}

impl ProviderKind {
    fn canonical(self) -> &'static str {
        match self {
            ProviderKind::Tavily => TAVILY,
            ProviderKind::Exa => EXA,
        }
    }
    fn display_name(self) -> &'static str {
        match self {
            ProviderKind::Tavily => "Tavily",
            ProviderKind::Exa => "Exa",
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
/// executable vendor, mirroring `_resolve_extract_provider` for
/// the implemented subset: Tavily/Exa dispatch, known search-only
/// backends get the search-only refusal naming their display name,
/// and every other explicit pin (unknown, or an extract vendor
/// landing in E3b) gets the strict-selection refusal. `None` is
/// the unpinned direct-fetch case and never reaches here.
fn resolve_pin(pin: &str) -> Result<ProviderKind, String> {
    let lowered = pin.trim().to_ascii_lowercase();
    match lowered.as_str() {
        TAVILY => Ok(ProviderKind::Tavily),
        EXA => Ok(ProviderKind::Exa),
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
    // Tavily/Exa ignore the format hint upstream (accepted kwargs);
    // the parameter keeps the dispatch signature format-aware.
    let _ = format;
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

    match dispatch_vendor(config, kind, &safe_urls).await {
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
        let key = normalize_url_for_request(&row.url);
        if !row.url.is_empty() && requested.contains(key.as_str()) {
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

/// One vendor extract POST. Returns the parsed JSON object on a
/// 2xx reply; every failure becomes the per-URL batch error text
/// (upstream `run_extract` channel): timeout names the provider,
/// transport/parse failures wrap the scrubbed detail, and a
/// non-2xx reply surfaces its scrubbed body (`http_status_detail`
/// shape). The transport never follows redirects (policy `none`
/// wiring), the body is capped by `execute_limited`, and the
/// deadline is `web.extract_timeout` (zero disables).
async fn vendor_post(
    config: &WebExtractConfig,
    kind: ProviderKind,
    req: HttpRequest,
) -> Result<Value, String> {
    let display = kind.display_name();
    let timeout = config.extract_timeout;
    let send = config
        .transport
        .execute_limited(&req, WEB_EXTRACT_MAX_BYTES);
    let resp = if timeout.is_zero() {
        send.await
    } else {
        match tokio::time::timeout(timeout, send).await {
            Ok(resp) => resp,
            Err(_) => {
                return Err(format!(
                    "Extract timed out after {}s via {}",
                    timeout.as_secs(),
                    kind.canonical()
                ));
            }
        }
    }
    .map_err(|e| scrub_text_urls(&format!("{display} extract failed: {e}")))?;
    if !(200..300).contains(&resp.status) {
        let detail = String::from_utf8_lossy(&resp.body).trim().to_string();
        let text = if detail.is_empty() {
            format!("HTTP {}", resp.status)
        } else {
            detail
        };
        return Err(scrub_text_urls(&text));
    }
    let data: Value = serde_json::from_slice(&resp.body)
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
) -> Result<Vec<VendorRow>, String> {
    match kind {
        ProviderKind::Tavily => tavily_extract(config, urls).await,
        ProviderKind::Exa => exa_extract(config, urls).await,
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
                title: String::new(),
                content: String::new(),
                error: Some(vendor_error_text(code, reason.as_deref())),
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
}
