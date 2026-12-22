//! `web_extract` tool: fetch URL(s) directly and return readable
//! text/markdown, ported from Python `tools/web_tools.py`
//! `web_extract_tool` + `WEB_EXTRACT_SCHEMA` with the upstream
//! truncate-and-store pipeline (`tools/web_tools_truncate.py`).
//!
//! Upstream dispatches extraction to a configured vendor provider
//! (Firecrawl/Tavily/Exa/Parallel/Keenable); with an explicit
//! provider pin this build dispatches to Tavily/Exa the same way
//! (see [`providers`]), and unpinned it performs the fetch itself
//! through the injected HTTP transport under the same
//! gates upstream applies around every provider — in order: secret-
//! carrying URL refusal (`agent/redaction/url.py:166`, bounded
//! pattern subset, see [`url_carries_secret`]), SSRF guard
//! ([`crate::url_guard`], https public hosts only) before the first
//! request and re-run on every redirect hop, manual redirect
//! following (the transport must not follow redirects itself; see
//! [`WebExtractConfig`]), a named response byte cap via
//! `execute_limited`, then inline base64-image conversion and the
//! head+tail char-budget truncation with footer.
//!
//! Format notes vs upstream vendor extractors: HTML becomes
//! markdown-lite (headings, links, images, block structure;
//! hand-rolled tag scan, no new dependency). `application/pdf`
//! bodies (or PDF-magic bytes under another MIME) are decoded to
//! text through the shared Poppler extractor; its coverage
//! warnings keep page counts and gaps but drop the local shell
//! commands, which cannot run against a URL. Other non-text
//! bodies return `unsupported-format` naming the content type.
//! Origin HTTP >= 400 keeps the (converted) error body as content
//! with error `HTTP <status> from origin`, mirroring upstream
//! `_common.origin_http_error`.
//!
//! Payload mirrors upstream: `{"results": [{url, title, content,
//! error}]}` in input order (per-URL failures are entries, never a
//! whole-call failure), or `{"success": false, "error": ...}` for a
//! whole-call secret-URL refusal / empty result set.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use hermes_contracts::ToolSpec;
use hermes_media::transport::{HttpBody, HttpRequest, HttpTransport, PinnedResolutions};
use hermes_media::web_search::percent_decode;
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};
use crate::url_guard::{
    DnsResolver, is_public_ip, validate_public_https_url, validate_public_https_url_with,
};

/// Canonical (upstream) tool name.
pub const WEB_EXTRACT_NAME: &str = "web_extract";
/// Upstream per-page char budget default (`web.extract_char_limit`
/// default 15000, `tools/web_tools_truncate.py:19`).
pub const DEFAULT_EXTRACT_CHAR_LIMIT: i64 = 15_000;
/// Char-limit clamp floor (upstream `_CHAR_LIMIT_FLOOR`).
pub const EXTRACT_CHAR_LIMIT_FLOOR: i64 = 2_000;
/// Char-limit clamp ceiling (upstream `_CHAR_LIMIT_CEILING`).
pub const EXTRACT_CHAR_LIMIT_CEILING: i64 = 500_000;
/// Maximum URLs per call (upstream schema `maxItems: 5`; the
/// registry lambda slices `urls[:5]`).
pub const WEB_EXTRACT_MAX_URLS: usize = 5;
/// Hard cap on one fetched response body (bytes), enforced by the
/// transport's `execute_limited` while streaming where supported.
/// Upstream vendor extractors bound this server-side; a direct
/// fetch needs the local bound named here.
pub const WEB_EXTRACT_MAX_BYTES: usize = 5 * 1024 * 1024;
/// Whole-fetch deadline per URL (guard + hops share it), mirroring
/// the vision download pattern. Upstream bounds one provider
/// dispatch at `web.extract_timeout` (default 120 s); a single
/// direct fetch is far below that, so 30 s is the named local cap.
pub const WEB_EXTRACT_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum redirects followed manually per fetch (upstream vision
/// download parity: every hop is revalidated first).
pub const WEB_EXTRACT_MAX_REDIRECTS: usize = 5;
/// Ceiling on the stored full-text copy (upstream
/// `MAX_STORED_TEXT_CHARS`).
pub const MAX_STORED_TEXT_CHARS: usize = 2_000_000;
/// Upstream SSRF-blocked entry text (`web_tools_extract.py` /
/// `web_tools.py`: "Blocked: URL targets a private or internal
/// network address").
const SSRF_BLOCKED_ERROR: &str = "Blocked: URL targets a private or internal network address";
/// Whole-call and per-hop secret-URL refusal text (upstream
/// `url_carries_secret` gate message).
pub(crate) const SECRET_BLOCKED_ERROR: &str = "Blocked: URL contains what appears to be an API key or token. Secrets must not be sent in URLs.";
/// Browser-like UA sent on page fetches (upstream vision
/// `_DOWNLOAD_USER_AGENT`).
const FETCH_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
/// Vendor extract dispatch deadline default (upstream
/// `web.extract_timeout`, default 120 s in
/// `tools/web_tools_extract.py`). A zero duration disables the
/// vendor deadline, mirroring upstream's `0 or negative disables`.
pub const DEFAULT_VENDOR_EXTRACT_TIMEOUT: Duration = Duration::from_secs(120);
/// Per-URL error for a requested URL the extract backend omitted
/// from its reply (upstream `_NO_RESULT_ERROR`).
pub(crate) const NO_RESULT_ERROR: &str = "Extract backend returned no result for this URL";

mod providers;

/// Everything the handler needs, resolved by the registering layer.
/// Mirrors `VisionToolConfig`: the stage-2 wiring may pass only a
/// transport (system DNS, no stored full-text copies), or a full
/// config with a DNS resolver seam and a caller-owned store dir for
/// truncated pages' full text.
#[derive(Clone)]
pub struct WebExtractConfig {
    /// HTTP transport for page fetches. It must not follow redirects
    /// itself (redirect policy `none`, as
    /// `ReqwestTransport::new()`/`no_redirect()` provide): the fetch
    /// path follows 3xx responses manually and revalidates every
    /// hop, which a redirect-following transport would defeat.
    pub transport: Arc<dyn HttpTransport>,
    /// DNS resolver for the SSRF guard; `None` uses the system
    /// resolver ([`crate::url_guard::validate_public_https_url`]).
    pub dns_resolver: Option<Arc<DnsResolver>>,
    /// Caller-owned directory for stored full texts of truncated
    /// pages (upstream `cache/web`); `None` means truncated pages
    /// carry the "could not be stored" footer instead.
    pub store_dir: Option<PathBuf>,
    /// Explicit extract provider pin (`web.extract_backend`, else
    /// legacy `web.backend`, resolved by the registering layer);
    /// `None` keeps the direct-fetch path. A pin names the vendor
    /// extract dispatch in [`providers`]; selection is strict —
    /// an unsupported pin never falls back to direct fetch.
    pub extract_provider: Option<String>,
    /// Per-provider vendor endpoints keyed by canonical backend
    /// name (`tavily`, `exa`), resolved by the registering layer
    /// from profile secrets. Missing entries select the provider
    /// default base with no key.
    pub provider_endpoints:
        std::collections::HashMap<String, hermes_media::web_search::WebProviderEndpoint>,
    /// Vendor extract dispatch deadline (`web.extract_timeout`,
    /// default [`DEFAULT_VENDOR_EXTRACT_TIMEOUT`]); zero disables
    /// the vendor deadline. The direct-fetch budget
    /// ([`WEB_EXTRACT_TIMEOUT`]) is unchanged.
    pub extract_timeout: Duration,
}

impl WebExtractConfig {
    /// Production wiring over a caller-supplied transport: system
    /// DNS, no stored full-text copies, no provider pin (direct
    /// fetch), default vendor endpoints and timeout.
    pub fn new(transport: Arc<dyn HttpTransport>) -> Self {
        Self {
            transport,
            dns_resolver: None,
            store_dir: None,
            extract_provider: None,
            provider_endpoints: std::collections::HashMap::new(),
            extract_timeout: DEFAULT_VENDOR_EXTRACT_TIMEOUT,
        }
    }
}

impl HermesToolRegistry {
    /// Register `web_extract` over `transport` with production
    /// wiring (system DNS, no full-text store). Parallel-safe like
    /// upstream's read-only web tools. The registering layer needing
    /// a resolver seam or a store dir builds
    /// [`web_extract_handler`] over a [`WebExtractConfig`] instead.
    pub fn register_web_extract(
        &self,
        transport: Arc<dyn HttpTransport>,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_web_extract_with_config(WebExtractConfig::new(transport))
    }

    /// Register `web_extract` over a fully resolved
    /// [`WebExtractConfig`] (provider pin, vendor endpoints and
    /// extract timeout resolved by the registering layer).
    /// Parallel-safe like upstream's read-only web tools.
    pub fn register_web_extract_with_config(
        &self,
        config: WebExtractConfig,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            web_extract_spec(),
            web_extract_handler(config),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// The hand-written JSON schema for `web_extract`, ported from
/// upstream `WEB_EXTRACT_SCHEMA`. PDF bodies are decoded to text
/// through the shared Poppler extractor (a coverage note names
/// pages that lacked a text layer).
pub fn web_extract_spec() -> ToolSpec {
    ToolSpec {
        name: WEB_EXTRACT_NAME.to_string(),
        description: "Extract content from web page URLs. Returns clean page content in markdown/text (no LLM summarization — fast). Pages within the char budget (default 15000) return whole; larger pages return a head+tail window with a footer telling you the full text's saved file path and the read_file call to page through the omitted middle. Inline images appear as [IMAGE: alt] placeholders; real image URLs are kept as links. PDF URLs are decoded to text, with a coverage note when pages lack a text layer. If a URL fails, times out, or needs JS, login or clicks, use a browser tool instead.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of URLs to extract content from",
                    "maxItems": 5
                },
                "char_limit": {
                    "type": "integer",
                    "description": "Optional per-page character budget sent back (default 15000). Pages larger than this are head+tail truncated with the full text stored to disk. Raise it when you need more of a long page inline.",
                    "minimum": 2000
                }
            },
            "required": ["urls"]
        }),
    }
}

/// Build the `web_extract` handler over a resolved config.
pub fn web_extract_handler(config: WebExtractConfig) -> ToolHandler {
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(web_extract_payload(&config, &args).await) }
    })
}

/// One result row before truncation (upstream `_trim_results` shape).
#[derive(Clone)]
struct ExtractEntry {
    url: String,
    title: String,
    content: String,
    error: Option<String>,
}

/// Upstream `web_extract_tool` pipeline (minus cache,
/// website-policy and rescue layers, which have no local
/// counterpart here): validate items + secret gate, then either
/// dispatch safe URLs to the pinned vendor provider (E3a, see
/// [`providers`]) or fetch each safe URL directly,
/// truncate-and-store, trim to `{url, title, content, error}`.
async fn web_extract_payload(config: &WebExtractConfig, args: &Value) -> Value {
    let items: Vec<Value> = args
        .get("urls")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().take(WEB_EXTRACT_MAX_URLS).cloned().collect())
        .unwrap_or_default();
    if items.is_empty() {
        return json!({
            "success": false,
            "error": "Content was inaccessible or not found"
        });
    }
    let char_limit = crate::file_read::arg_int(args.get("char_limit"), DEFAULT_EXTRACT_CHAR_LIMIT)
        .clamp(EXTRACT_CHAR_LIMIT_FLOOR, EXTRACT_CHAR_LIMIT_CEILING) as usize;

    let mut entries: Vec<Option<ExtractEntry>> = Vec::with_capacity(items.len());
    let mut fetch_jobs: Vec<(usize, String)> = Vec::new();
    for (index, item) in items.iter().enumerate() {
        match extract_url_item(item) {
            None => entries.push(Some(ExtractEntry {
                url: String::new(),
                title: String::new(),
                content: String::new(),
                error: Some(format!(
                    "Invalid URL item at index {index}: expected a URL string or an object with a string 'url' or 'href' field"
                )),
            })),
            Some(raw) => {
                let normalized = normalize_url_for_request(&raw);
                if url_carries_secret(&raw) || url_carries_secret(&normalized) {
                    return json!({
                        "success": false,
                        "error": SECRET_BLOCKED_ERROR
                    });
                }
                fetch_jobs.push((index, normalized));
                entries.push(None);
            }
        }
    }

    let has_provider_pin = config
        .extract_provider
        .as_deref()
        .map(str::trim)
        .filter(|pin| !pin.is_empty())
        .is_some();
    if has_provider_pin {
        // Vendor dispatch (E3a): the provider module gates every
        // input URL before sending and every reported final URL
        // before releasing text, then returns entries aligned to
        // `fetch_jobs` order. A strict-selection refusal is the
        // whole-call error channel (upstream `_resolve_extract_provider`).
        let urls: Vec<String> = fetch_jobs.iter().map(|(_, url)| url.clone()).collect();
        let format = args
            .get("format")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        match providers::provider_extract(config, &urls, format.as_deref()).await {
            Ok(vendor_entries) => {
                for ((index, _), entry) in fetch_jobs.into_iter().zip(vendor_entries) {
                    entries[index] = Some(entry);
                }
            }
            Err(whole_call_error) => {
                return json!({
                    "success": false,
                    "error": scrub_text_urls(&whole_call_error)
                });
            }
        }
    } else {
        for (index, url) in fetch_jobs {
            let entry = match fetch_one(config, &url).await {
                Ok(page) => ExtractEntry {
                    url: page.final_url,
                    title: page.title,
                    content: page.content,
                    error: page.error,
                },
                Err(message) => ExtractEntry {
                    // Sensitive URL components never reach the model,
                    // even on the failure path.
                    url: scrub_url_for_display(&url),
                    title: String::new(),
                    content: String::new(),
                    error: Some(scrub_text_urls(&message)),
                },
            };
            entries[index] = Some(entry);
        }
    }

    // Truncate-and-store (upstream `_truncate_results`): base64
    // image sweep first, then the head+tail char budget. Origin
    // error entries keep a budgeted body; plain failures stay empty.
    let mut results: Vec<Value> = Vec::with_capacity(entries.len());
    for entry in entries.into_iter().map(Option::unwrap) {
        let content = if entry.content.is_empty() {
            String::new()
        } else {
            let clean = convert_base64_images_to_links(&entry.content);
            truncate_with_footer(config, &entry.url, &clean, char_limit).await
        };
        results.push(json!({
            "url": entry.url,
            "title": entry.title,
            "content": content,
            "error": entry.error,
        }));
    }
    json!({"results": results})
}

/// Model-supplied item → URL string (upstream `_web_extract_url`):
/// a string, or an object with a string `url`/`href` field; trimmed,
/// empty/unusable is `None`.
fn extract_url_item(item: &Value) -> Option<String> {
    let raw = match item {
        Value::String(_) => Some(item),
        Value::Object(_) => item
            .get("url")
            .filter(|v| v.is_string())
            .or_else(|| item.get("href").filter(|v| v.is_string())),
        _ => None,
    }?;
    let text = raw.as_str()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// ASCII-safe URL normalization subset of upstream
/// `normalize_url_for_request` (`utils/url_safety.py:38`): repairs
/// whitespace after the scheme separator and percent-encodes
/// non-ASCII path/query/fragment text (existing escapes and the
/// upstream safe set pass through). IDNA host encoding is not
/// ported (no IDNA in std): a non-ASCII host is left as-is and the
/// SSRF guard's resolver fails closed on it.
fn normalize_url_for_request(url: &str) -> String {
    let trimmed = url.trim();
    // Repair "https:// docs.example" — whitespace right after "://"
    // is never meaningful in an HTTP URL.
    let repaired;
    let url = match trimmed.find("://") {
        Some(idx)
            if trimmed[..idx]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) =>
        {
            let after = &trimmed[idx + 3..];
            let stripped = after.trim_start();
            if stripped.len() != after.len() {
                repaired = format!("{}://{}", &trimmed[..idx], stripped);
                &repaired
            } else {
                trimmed
            }
        }
        _ => trimmed,
    };
    let Some(sep) = url.find("://") else {
        return url.to_string();
    };
    let rest = &url[sep + 3..];
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (head, tail) = url.split_at(sep + 3 + authority_end);
    const SAFE: &str = "/%:@!$&'()*+,;=?#[]~.-_";
    let mut out = String::with_capacity(url.len());
    out.push_str(head);
    for ch in tail.chars() {
        if ch.is_ascii() {
            if SAFE.contains(ch) || ch.is_ascii_alphanumeric() {
                out.push(ch);
            } else {
                for byte in ch.to_string().bytes() {
                    out.push_str(&format!("%{byte:02X}"));
                }
            }
        } else {
            let mut buf = [0u8; 4];
            for byte in ch.encode_utf8(&mut buf).as_bytes() {
                out.push_str(&format!("%{byte:02X}"));
            }
        }
    }
    out
}

/// One fetched page before truncation. `error` carries the origin
/// HTTP failure for >= 400 replies (whose body stays in `content`,
/// upstream `_common.with_origin_status`); fetch-level failures
/// (SSRF, transport, cap, unsupported format) are `Err` instead.
struct FetchedPage {
    final_url: String,
    title: String,
    content: String,
    error: Option<String>,
}

/// SSRF-guarded fetch with manual, per-hop redirect handling —
/// the vision `download_image` pattern applied to text bodies:
/// one deadline computed before the first guard resolution, the
/// guard re-run on every hop (including the first), redirects
/// followed here (at most [`WEB_EXTRACT_MAX_REDIRECTS`]) rather
/// than by the transport, bodies read through `execute_limited`
/// under [`WEB_EXTRACT_MAX_BYTES`].
async fn fetch_one(config: &WebExtractConfig, url: &str) -> Result<FetchedPage, String> {
    let deadline = std::time::Instant::now() + WEB_EXTRACT_TIMEOUT;
    let timeout_message = || format!("Extract timed out after {}s", WEB_EXTRACT_TIMEOUT.as_secs());
    let remaining = |deadline: std::time::Instant| {
        deadline
            .checked_duration_since(std::time::Instant::now())
            .filter(|d| !d.is_zero())
    };
    let mut current_url = url.to_string();
    for hop in 0..=WEB_EXTRACT_MAX_REDIRECTS {
        // Per-hop secret scan: a redirect target carrying a
        // credential-shaped token is refused before it is fetched
        // or returned (the original-URL scan above cannot see it).
        if url_carries_secret(&current_url) {
            return Err(SECRET_BLOCKED_ERROR.to_string());
        }
        let budget = remaining(deadline).ok_or_else(timeout_message)?;
        let guarded: std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<String, String>> + Send>,
        > = match &config.dns_resolver {
            Some(resolver) => Box::pin(validate_public_https_url_with(
                &current_url,
                resolver.as_ref(),
            )),
            None => Box::pin(validate_public_https_url(&current_url)),
        };
        let host = tokio::time::timeout(budget, guarded)
            .await
            .map_err(|_| timeout_message())
            .and_then(|r| r.map_err(|_| SSRF_BLOCKED_ERROR.to_string()))?;
        // Pin the validated connection address: resolve through the
        // same seam the guard used and require every answer public,
        // then hand those addresses to the transport so the dial
        // cannot re-resolve the hostname to a different address
        // than the checks above saw.
        let resolutions =
            pinned_resolutions_for(&current_url, &host, config.dns_resolver.as_ref()).await?;
        let budget = remaining(deadline).ok_or_else(timeout_message)?;
        let req = HttpRequest {
            method: "GET".into(),
            url: current_url.clone(),
            headers: vec![
                ("user-agent".into(), FETCH_USER_AGENT.into()),
                (
                    "accept".into(),
                    "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5".into(),
                ),
            ],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(
            budget,
            config
                .transport
                .execute_pinned_limited(&req, resolutions, WEB_EXTRACT_MAX_BYTES),
        )
        .await
        .map_err(|_| timeout_message())?
        .map_err(|e| scrub_text_urls(&format!("web_extract fetch failed: {e}")))?;
        if is_redirect_status(resp.status) {
            if hop >= WEB_EXTRACT_MAX_REDIRECTS {
                return Err(format!(
                    "web_extract exceeded {WEB_EXTRACT_MAX_REDIRECTS} redirects"
                ));
            }
            let location = resp.header("location").ok_or_else(|| {
                format!(
                    "web_extract redirect HTTP {} had no Location header",
                    resp.status
                )
            })?;
            current_url = resolve_redirect_location(&current_url, location)?;
            continue;
        }
        let origin_error = if resp.status >= 400 {
            Some(format!("HTTP {} from origin", resp.status))
        } else {
            None
        };
        // The final URL is model-visible: strip userinfo and
        // credential-shaped query components before returning or
        // quoting it in decoder warnings.
        let display_url = scrub_url_for_display(&current_url);
        let (title, content) = convert_body(&resp, &display_url).await?;
        return Ok(FetchedPage {
            final_url: display_url,
            title,
            content,
            error: origin_error,
        });
    }
    Err(format!(
        "web_extract exceeded {WEB_EXTRACT_MAX_REDIRECTS} redirects"
    ))
}

fn is_redirect_status(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

/// Resolve a redirect `Location` against the current URL (mirror
/// of the vision download resolver): absolute URLs pass through
/// (the guard revalidates them next hop), scheme-relative and
/// path-relative references inherit from the current URL, and
/// fragments are dropped. The result is only ever a candidate —
/// it is requested solely after passing the SSRF guard.
fn resolve_redirect_location(current_url: &str, location: &str) -> Result<String, String> {
    let location = location.trim();
    if location.is_empty() {
        return Err("web_extract redirect had an empty Location".to_string());
    }
    if location.starts_with('#') {
        return Err("web_extract redirect to a fragment-only Location is refused".to_string());
    }
    let location = location.split('#').next().unwrap_or(location);
    if location.contains("://") {
        return Ok(location.to_string());
    }
    let Some((scheme, rest)) = current_url.split_once("://") else {
        return Err("web_extract redirect could not be resolved".to_string());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let current_path = rest[authority_end..].split(['?', '#']).next().unwrap_or("");
    if let Some(after_slashes) = location.strip_prefix("//") {
        return Ok(format!("{scheme}://{after_slashes}"));
    }
    if let Some(query) = location.strip_prefix('?') {
        let base_path = if current_path.is_empty() {
            "/"
        } else {
            current_path
        };
        return Ok(format!("{scheme}://{authority}{base_path}?{query}"));
    }
    let (location_path, location_suffix) = match location.find('?') {
        Some(idx) => (&location[..idx], &location[idx..]),
        None => (location, ""),
    };
    if location_path.starts_with('/') {
        return Ok(format!(
            "{scheme}://{authority}{}{location_suffix}",
            normalize_absolute_path(location_path)
        ));
    }
    let directory = match current_path.rfind('/') {
        Some(idx) => &current_path[..=idx],
        None => "/",
    };
    Ok(format!(
        "{scheme}://{authority}{}{location_suffix}",
        normalize_absolute_path(&format!("{directory}{location_path}"))
    ))
}

/// Remove `.`/`..` segments from an absolute path (RFC 3986
/// `remove_dot_segments`, stack form; `..` never climbs above root).
fn normalize_absolute_path(path: &str) -> String {
    let trailing_slash = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..");
    let mut segments: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            other => segments.push(other),
        }
    }
    let mut out = format!("/{}", segments.join("/"));
    if trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    out
}

/// Convert one fetched body to `(title, readable content)` by
/// content type. PDF bodies go through A1's shared Poppler
/// decoder (`display_url` is the scrubbed final URL quoted in
/// warnings); malformed PDFs surface as the per-URL extraction
/// error. Non-text bodies are the named `unsupported-format`
/// errors described in the module docs.
async fn convert_body(
    resp: &hermes_media::HttpResponse,
    display_url: &str,
) -> Result<(String, String), String> {
    let mime = resp
        .header("content-type")
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let is_pdf = mime == "application/pdf" || resp.body.len() >= 5 && &resp.body[..5] == b"%PDF-";
    if is_pdf {
        // Bytes are already bounded by `execute_limited` under
        // `WEB_EXTRACT_MAX_BYTES`; the decoder's own stdout cap
        // applies on top. Titles are page-only, so PDFs keep an
        // empty title.
        let text = crate::file_read::extract_pdf(&resp.body, display_url).await?;
        return Ok((String::new(), strip_pdf_shell_commands(&text)));
    }
    let text_like = mime.starts_with("text/")
        || matches!(
            mime.as_str(),
            "application/json" | "application/xhtml+xml" | "application/xml"
        )
        || mime.is_empty();
    if !text_like {
        return Err(format!(
            "unsupported-format: URL returned {mime} content, not a readable page"
        ));
    }
    if mime.is_empty() && resp.body[..resp.body.len().min(8192)].contains(&0) {
        return Err(
            "unsupported-format: URL returned binary content, not a readable page".to_string(),
        );
    }
    let text = String::from_utf8_lossy(&resp.body).into_owned();
    let looks_html =
        mime.contains("html") || (mime.is_empty() && text.trim_start().starts_with('<'));
    if looks_html {
        Ok(html_to_markdown(&text))
    } else {
        Ok((String::new(), text.trim_end().to_string()))
    }
}

/// Rewrite A1's local recovery commands for a fetched URL. The
/// rendered coverage/OCR warnings quote the display path inside a
/// backticked `pdftoppm -jpeg ...` shell command, which cannot run
/// against a URL — so the command span is replaced with a
/// downloaded-copy pointer. Page counts, gap maps and the
/// vision/OCR-skill guidance survive untouched. The match requires
/// the flag space after `pdftoppm`, so the replacement (a bare
/// tool mention) never matches again and the rewrite is idempotent.
fn strip_pdf_shell_commands(text: &str) -> String {
    const REPLACEMENT: &str = "`pdftoppm` on a downloaded copy";
    let mut out = text.to_string();
    let mut from = 0;
    while let Some(rel) = out[from..].find("`pdftoppm ") {
        let start = from + rel;
        let Some(end) = out[start + 1..].find('`').map(|p| start + 1 + p) else {
            break;
        };
        out.replace_range(start..=end, REPLACEMENT);
        from = start + REPLACEMENT.len();
    }
    out
}

/// Tags whose whole subtree is dropped (scripts, styles, document
/// head, and non-text embeds).
const SKIP_TAGS: &[&str] = &[
    "script", "style", "head", "noscript", "svg", "iframe", "object", "embed", "template", "form",
    "button", "select", "textarea",
];
/// Tags that break the paragraph flow on both open and close.
const BLOCK_TAGS: &[&str] = &[
    "p",
    "div",
    "section",
    "article",
    "header",
    "footer",
    "main",
    "nav",
    "blockquote",
    "pre",
    "figure",
    "figcaption",
    "table",
    "ul",
    "ol",
    "dl",
    "fieldset",
    "address",
];

/// Convert HTML to markdown-lite readable text with a hand-rolled
/// tag scan (the DDG lite parser in `hermes-media` web_search is
/// the shape precedent): comments/scripts/styles/head dropped,
/// headings keep their level, anchors become `[text](href)`,
/// images become `![alt](src)` (data: images become
/// `[IMAGE: alt]`, swept again later), entities decoded, inline
/// whitespace collapsed per line. `<pre>` content is flattened
/// like other blocks — a named subset limit.
fn html_to_markdown(html: &str) -> (String, String) {
    let title = extract_title(html);
    let mut out = String::with_capacity(html.len());
    let mut skipping: Option<&'static str> = None;
    // (href, byte offset in `out` where link text started)
    let mut link_stack: Vec<Option<(String, usize)>> = Vec::new();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < html.len() {
        if bytes[i] != b'<' {
            let next = html[i..].find('<').map(|p| i + p).unwrap_or(html.len());
            if skipping.is_none() {
                out.push_str(&decode_entities(&html[i..next]));
            }
            i = next;
            continue;
        }
        // Comment.
        if html[i..].starts_with("<!--") {
            i = html[i..]
                .find("-->")
                .map(|p| i + p + 3)
                .unwrap_or(html.len());
            continue;
        }
        let Some(gt_rel) = html[i..].find('>') else {
            break;
        };
        let tag_text = &html[i..=i + gt_rel];
        let inner = tag_text[1..tag_text.len() - 1].trim();
        let closing = inner.starts_with('/');
        let name_raw = inner
            .trim_start_matches('/')
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("");
        let name = name_raw.to_ascii_lowercase();
        i += gt_rel + 1;
        if let Some(skip) = skipping {
            if closing && name == skip {
                skipping = None;
            }
            continue;
        }
        if !closing && SKIP_TAGS.contains(&name.as_str()) {
            if name != "embed" {
                skipping = SKIP_TAGS.iter().find(|t| **t == name).copied();
            }
            continue;
        }
        if closing {
            match name.as_str() {
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => out.push_str("\n\n"),
                "a" => {
                    if let Some(Some((href, start))) = link_stack.pop() {
                        let text = out[start..].trim().to_string();
                        if !text.is_empty() && !text.contains('\n') {
                            out.truncate(start);
                            out.push_str(&format!("[{text}]({href})"));
                        }
                    }
                }
                "li" | "tr" => out.push('\n'),
                _ if BLOCK_TAGS.contains(&name.as_str()) => out.push_str("\n\n"),
                _ => {}
            }
            continue;
        }
        match name.as_str() {
            "br" | "hr" => out.push('\n'),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                let level: usize = name[1..].parse().unwrap_or(1);
                out.push_str(&format!("\n\n{} ", "#".repeat(level)));
            }
            "li" => out.push_str("\n- "),
            "td" | "th" | "dt" | "dd" => out.push(' '),
            "a" => {
                let href = attr_value(tag_text, "href")
                    .map(|h| decode_entities(h.trim()))
                    .filter(|h| {
                        !h.is_empty()
                            && !h.starts_with('#')
                            && !h.to_ascii_lowercase().starts_with("javascript:")
                    });
                link_stack.push(href.map(|h| (h, out.len())));
            }
            "img" => {
                let alt = attr_value(tag_text, "alt")
                    .map(|a| decode_entities(a.trim()))
                    .unwrap_or_default();
                let src = attr_value(tag_text, "src")
                    .map(|s| decode_entities(s.trim()))
                    .unwrap_or_default();
                if src.to_ascii_lowercase().starts_with("data:image/") {
                    if alt.is_empty() {
                        out.push_str("[IMAGE]");
                    } else {
                        out.push_str(&format!("[IMAGE: {alt}]"));
                    }
                } else if !src.is_empty() {
                    out.push_str(&format!("![{alt}]({src})"));
                } else if !alt.is_empty() {
                    out.push_str(&format!("[IMAGE: {alt}]"));
                }
            }
            _ if BLOCK_TAGS.contains(&name.as_str()) => out.push_str("\n\n"),
            _ => {}
        }
    }
    (title, normalize_whitespace(&out))
}

/// `<title>` text, entity-decoded and whitespace-collapsed.
fn extract_title(html: &str) -> String {
    let Some(open) = find_ascii_ci(html, "<title", 0) else {
        return String::new();
    };
    let Some(gt) = html[open..].find('>') else {
        return String::new();
    };
    let start = open + gt + 1;
    let end = find_ascii_ci(html, "</title", start).unwrap_or(html.len());
    decode_entities(&html[start..end])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Case-insensitive ASCII substring search (needle must be
/// lowercase ASCII).
fn find_ascii_ci(haystack: &str, needle: &str, from: usize) -> Option<usize> {
    let hay = &haystack[from..];
    let hbytes = hay.as_bytes();
    let nbytes = needle.as_bytes();
    if nbytes.is_empty() || hbytes.len() < nbytes.len() {
        return None;
    }
    (0..=hbytes.len() - nbytes.len())
        .find(|&i| hbytes[i..i + nbytes.len()].eq_ignore_ascii_case(nbytes))
        .map(|i| from + i)
}

/// Collapse horizontal whitespace per line, trim lines, and cap
/// blank runs at one empty line.
fn normalize_whitespace(text: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for line in text.lines() {
        let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            if lines.last().is_some_and(|l: &String| !l.is_empty()) {
                lines.push(String::new());
            }
        } else {
            lines.push(collapsed);
        }
    }
    while lines.last().is_some_and(|l: &String| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

/// Decode HTML entities. Hand-rolled mirror of the decoder in
/// `hermes-media` web_search (the DDG parser): named amp/lt/gt/
/// quot/apos/nbsp plus decimal and hex numeric references; unknown
/// entities pass through unchanged.
fn decode_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        out.push_str(&rest[..start]);
        let tail = &rest[start + 1..];
        let Some(end) = tail.find(';') else {
            out.push('&');
            rest = tail;
            continue;
        };
        if end > 10 {
            // Not an entity (entity bodies are short); keep scanning
            // after the '&' so a later real entity still decodes.
            out.push('&');
            rest = tail;
            continue;
        }
        let entity = &tail[..end];
        let replacement: Option<String> = match entity {
            "amp" => Some("&".into()),
            "lt" => Some("<".into()),
            "gt" => Some(">".into()),
            "quot" => Some("\"".into()),
            "apos" => Some("'".into()),
            "nbsp" => Some(" ".into()),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                u32::from_str_radix(&entity[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string())
            }
            _ if entity.starts_with('#') => entity[1..]
                .parse::<u32>()
                .ok()
                .and_then(char::from_u32)
                .map(|c| c.to_string()),
            _ => None,
        };
        match replacement {
            Some(text) => out.push_str(&text),
            None => {
                out.push('&');
                out.push_str(entity);
                out.push(';');
            }
        }
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Attribute value (single- or double-quoted) inside one tag's text.
fn attr_value(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=");
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &rest[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

/// Inline base64 images become `[IMAGE: alt]` / `[IMAGE]`
/// placeholders (upstream `convert_base64_images_to_links`,
/// `tools/web_tools_truncate.py:47`): markdown data-image links
/// keep their alt text, parenthesised and bare blobs collapse.
/// Real http(s) image links are left untouched.
fn convert_base64_images_to_links(text: &str) -> String {
    use regex::{Captures, Regex};
    use std::sync::OnceLock;
    static MD_IMAGE: OnceLock<Regex> = OnceLock::new();
    static PAREN_BLOB: OnceLock<Regex> = OnceLock::new();
    static BARE_BLOB: OnceLock<Regex> = OnceLock::new();
    let md_image = MD_IMAGE.get_or_init(|| {
        Regex::new(r"!\[([^\]]*)\]\(\s*data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+\)")
            .expect("static regex")
    });
    let paren_blob = PAREN_BLOB.get_or_init(|| {
        Regex::new(r"\(\s*data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+\)").expect("static regex")
    });
    let bare_blob = BARE_BLOB.get_or_init(|| {
        Regex::new(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]+").expect("static regex")
    });
    let out = md_image.replace_all(text, |caps: &Captures| {
        let alt = caps[1].trim();
        if alt.is_empty() {
            "[IMAGE]".to_string()
        } else {
            format!("[IMAGE: {alt}]")
        }
    });
    let out = paren_blob.replace_all(&out, "[IMAGE]");
    bare_blob.replace_all(&out, "[IMAGE]").into_owned()
}

/// Head+tail truncation with footer (upstream
/// `_truncate_with_footer`, `tools/web_tools_truncate.py:86`):
/// pages over `char_limit` become a ~75% head / ~25% tail window
/// cut on line boundaries plus a footer naming the shown counts
/// and, when a store dir is configured, where the full text was
/// saved and the `read_file` call that pages the omitted middle.
async fn truncate_with_footer(
    config: &WebExtractConfig,
    url: &str,
    content: &str,
    char_limit: usize,
) -> String {
    let total = content.chars().count();
    if total <= char_limit {
        return content.to_string();
    }
    let head_budget = char_limit * 3 / 4;
    let tail_budget = char_limit - head_budget;
    let mut head = take_chars(content, head_budget);
    let mut tail = take_last_chars(content, tail_budget);
    if let Some(nl) = head.rfind('\n')
        && head[..nl].chars().count() > head_budget / 2
    {
        head.truncate(nl);
    }
    if let Some(nl) = tail.find('\n')
        && tail[..nl].chars().count() < tail_budget / 2
    {
        tail = tail[nl + 1..].to_string();
    }
    let stored_path = store_full_text(config, url, content).await;
    let head_chars = head.chars().count();
    let tail_chars = tail.chars().count();
    let mut footer = String::new();
    footer.push_str("\n\n");
    footer.push_str(&"─".repeat(8));
    footer.push_str(" [TRUNCATED] ");
    footer.push_str(&"─".repeat(8));
    footer.push('\n');
    footer.push_str(&format!(
        "Showing {head_chars} chars (head) + {tail_chars} chars (tail) of {total} total clean characters.\n"
    ));
    match &stored_path {
        Some(path) => {
            let middle_start_line = head.matches('\n').count() + 2;
            footer.push_str(&format!(
                "Full text saved to: {path}\nTo read the omitted middle: read_file path=\"{path}\" offset={middle_start_line} limit=200  (the file is the complete page; raise/lower offset to page through it).\n"
            ));
        }
        None => {
            footer.push_str(
                "Full text could not be stored; re-run web_extract on a more specific URL or open it in the browser for the complete page.\n",
            );
        }
    }
    footer.push_str(&"─".repeat(29));
    format!("{head}\n\n[... middle omitted — see footer ...]\n\n{tail}{footer}")
}

/// First `n` chars of `s` (char-boundary safe).
fn take_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Last `n` chars of `s` (char-boundary safe).
fn take_last_chars(s: &str, n: usize) -> String {
    let total = s.chars().count();
    if total <= n {
        s.to_string()
    } else {
        s.chars().skip(total - n).collect()
    }
}

/// Write the full text to the configured store dir as
/// `<slug>-<sha256(url)[..10]>.md` (upstream `_store_full_text`
/// shape; upstream refuses symlinks via exclusive create — this
/// port writes plainly into the caller-owned dir and returns the
/// path, `None` on any failure so truncation still returns the
/// model-visible window). The stored copy caps at
/// [`MAX_STORED_TEXT_CHARS`] with a truncation note.
async fn store_full_text(config: &WebExtractConfig, url: &str, content: &str) -> Option<String> {
    let dir = config.store_dir.as_ref()?;
    let digest = crate::spill::sha256_hex(url.as_bytes());
    let filename = format!("{}-{}.md", host_slug(url), &digest[..10]);
    let path = dir.join(&filename);
    let stored: String = if content.chars().count() > MAX_STORED_TEXT_CHARS {
        let total = content.chars().count();
        format!(
            "{}\n\n[... stored copy truncated at {MAX_STORED_TEXT_CHARS} chars of {total}; re-extract a more specific URL for the rest ...]",
            take_chars(content, MAX_STORED_TEXT_CHARS)
        )
    } else {
        content.to_string()
    };
    if tokio::fs::create_dir_all(dir).await.is_err() {
        return None;
    }
    tokio::fs::write(&path, stored).await.ok()?;
    Some(path.display().to_string())
}

/// Filename slug for a URL: alphanumerics kept, everything else
/// becomes `-`, capped so the file name stays sane.
fn host_slug(url: &str) -> String {
    let mut slug = String::with_capacity(60);
    for ch in url.chars() {
        if slug.len() >= 60 {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
    }
    slug.trim_matches('-').to_string()
}

/// Secret-shaped URL scan (bounded subset of upstream
/// `url_carries_secret`, `agent/redaction/url.py:166`): the raw
/// URL and its percent-decoded form are scanned for the vendored
/// key-prefix patterns ported in [`SECRET_PATTERNS`] (from
/// `agent/redact.py` `_PREFIX_PATTERNS`). The one upstream excuse
/// is ported: a generic `sk-` token confined to a single path
/// segment that reads as separated lowercase words is a news slug,
/// not a key. Upstream's held-profile-secrets check is NOT ported
/// (this handler never reads profile secrets), so a word-spelled
/// held key is refused here — the fail-closed direction.
pub(crate) fn url_carries_secret(url: &str) -> bool {
    url_carries_secret_form(url) || url_carries_secret_form(&percent_decode(url))
}

/// Resolve `host` for `url` through the caller's resolver seam
/// (system DNS when `None`) and return `(host, SocketAddr)` pinning
/// pairs for [`HttpTransport::execute_pinned_limited`]. Every
/// answer must be public — the same rule the SSRF guard applies —
/// so the pinned set is validated even if a rebind flips the
/// second resolution. The socket port is the URL's explicit port
/// or 443 (these callers are https-only). Shared with the vision
/// download path (same crate).
pub(crate) async fn pinned_resolutions_for(
    url: &str,
    host: &str,
    resolver: Option<&Arc<DnsResolver>>,
) -> Result<PinnedResolutions, String> {
    let port = url_explicit_port(url).unwrap_or(443);
    let addrs: Vec<std::net::IpAddr> = match resolver {
        Some(resolver) => resolver(host.to_string()).await,
        None => match tokio::net::lookup_host((host, 443u16)).await {
            Ok(iter) => Ok(iter.map(|a| a.ip()).collect()),
            Err(e) => Err(e.to_string()),
        },
    }
    .map_err(|_| SSRF_BLOCKED_ERROR.to_string())?;
    if addrs.is_empty() || !addrs.iter().all(|ip| is_public_ip(*ip)) {
        return Err(SSRF_BLOCKED_ERROR.to_string());
    }
    Ok(addrs
        .into_iter()
        .map(|ip| (host.to_string(), std::net::SocketAddr::new(ip, port)))
        .collect())
}

/// Explicit `:port` in the URL authority, if present and parsable.
pub(crate) fn url_explicit_port(url: &str) -> Option<u16> {
    let rest = url.split_once("://").map(|(_, r)| r)?;
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("");
    if authority.starts_with('[') {
        // Bracketed IPv6: port follows the closing bracket.
        let after = authority.split(']').nth(1)?;
        return after.strip_prefix(':')?.parse().ok();
    }
    authority.split_once(':').and_then(|(_, p)| p.parse().ok())
}

/// Query parameter names (lowercase, percent-decoded) whose values
/// are dropped from model-visible URLs regardless of shape: the
/// heuristic scan cannot recognize opaque tokens, so name-based
/// omission is the display-side defense.
const SECRET_QUERY_NAMES: &[&str] = &[
    "token",
    "access_token",
    "refresh_token",
    "id_token",
    "api_key",
    "apikey",
    "api-key",
    "x-api-key",
    "key",
    "secret",
    "client_secret",
    "password",
    "passwd",
    "pwd",
    "auth",
    "authorization",
    "signature",
    "sig",
    "credential",
    "credentials",
    "session",
    "session_id",
    "sessionid",
    "jsessionid",
];

/// Whether one path segment / parameter value carries a
/// credential-shaped token. Unlike [`url_carries_secret`] there is
/// no URL context, so the generic `sk-` slug excuse reduces to
/// "the match reads as separated lowercase words".
fn segment_carries_secret(segment: &str) -> bool {
    let decoded = percent_decode(segment);
    for (idx, re) in secret_regexes().iter().enumerate() {
        for m in re.find_iter(&decoded) {
            if idx == 0 && reads_as_words(m.as_str()) {
                continue;
            }
            return true;
        }
    }
    false
}

/// Strip sensitive components from a URL before it is shown to the
/// model or embedded in an error: userinfo, the fragment,
/// credential-shaped path segments, and query parameters that are
/// secret-named or secret-shaped. Benign path/query survive.
pub(crate) fn scrub_url_for_display(url: &str) -> String {
    let no_fragment = url.split('#').next().unwrap_or(url);
    let (head, tail) = match no_fragment.split_once("://") {
        Some((scheme, rest)) => {
            let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
            let authority = &rest[..authority_end];
            // Drop userinfo: everything up to the last '@'.
            let authority = authority
                .rsplit_once('@')
                .map(|(_, h)| h)
                .unwrap_or(authority);
            (format!("{scheme}://{authority}"), &rest[authority_end..])
        }
        None => (String::new(), no_fragment),
    };
    let (path, query) = match tail.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (tail, None),
    };
    let clean_path: Vec<&str> = path
        .split('/')
        .map(|seg| {
            if segment_carries_secret(seg) {
                "REDACTED"
            } else {
                seg
            }
        })
        .collect();
    let mut out = format!("{head}{}", clean_path.join("/"));
    if let Some(query) = query {
        let kept: Vec<&str> = query
            .split('&')
            .filter(|param| {
                let (name, value) = match param.split_once('=') {
                    Some((n, v)) => (n, v),
                    None => (*param, ""),
                };
                !SECRET_QUERY_NAMES.contains(&percent_decode(name).to_ascii_lowercase().as_str())
                    && !segment_carries_secret(value)
                    && !segment_carries_secret(param)
            })
            .collect();
        if !kept.is_empty() {
            out.push('?');
            out.push_str(&kept.join("&"));
        }
    }
    out
}

/// Scrub every URL-shaped token inside a free-form error string
/// (transport errors can embed the request URL). Non-URL text is
/// untouched; trailing sentence punctuation stays outside the URL.
pub(crate) fn scrub_text_urls(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(idx) = rest.find("://") {
        // Token start: walk back over scheme characters.
        let start = rest[..idx]
            .rfind(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
            .map(|p| p + 1)
            .unwrap_or(0);
        out.push_str(&rest[..start]);
        let after = &rest[idx + 3..];
        let end_rel = after
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | ']'))
            .unwrap_or(after.len());
        let token = &rest[start..idx + 3 + end_rel];
        // Peel trailing sentence punctuation off the URL token.
        let trimmed_len = token.trim_end_matches(['.', ',', ';']).len();
        let suffix = &token[trimmed_len..];
        let token = &token[..trimmed_len];
        out.push_str(&scrub_url_for_display(token));
        out.push_str(suffix);
        rest = &rest[start + trimmed_len + suffix.len()..];
    }
    out.push_str(rest);
    out
}

/// Key-prefix patterns ported from `agent/redact.py`
/// `_PREFIX_PATTERNS` (generic `sk-` first — index 0 is the
/// excusable family). The complex SendGrid body pattern is the one
/// omission; see the module docs.
const SECRET_PATTERNS: &[&str] = &[
    r"sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){9,}", // generic sk- (excusable slug family)
    r"ctx7sk-[A-Za-z0-9_-]{10,}",
    r"ghp_[A-Za-z0-9]{10,}",
    r"github_pat_[A-Za-z0-9_]{10,}",
    r"gho_[A-Za-z0-9]{10,}",
    r"ghu_[A-Za-z0-9]{10,}",
    r"ghs_[A-Za-z0-9]{10,}",
    r"ghr_[A-Za-z0-9]{10,}",
    r"xapp-\d+-[A-Za-z0-9-]{10,}",
    r"xox[baprs]-[A-Za-z0-9-]{10,}",
    r"AIza[A-Za-z0-9_-]{30,}",
    r"GOCSPX-[A-Za-z0-9_-]{8,}",
    r"ya29\.(?:[a-z]\.)?[A-Za-z0-9_-]{20,}",
    r"AQ\.[A-Za-z0-9_-]{40,}",
    r"1//0[A-Za-z0-9_-]{20,}",
    r"pplx-[A-Za-z0-9]{10,}",
    r"fal_[A-Za-z0-9_-]{10,}",
    r"fc-[A-Za-z0-9]{10,}",
    r"bb_live_[A-Za-z0-9_-]{10,}",
    r"gAAAA[A-Za-z0-9_=-]{20,}",
    r"AKIA[A-Z0-9]{16}",
    r"sk_live_[A-Za-z0-9]{10,}",
    r"sk_test_[A-Za-z0-9]{10,}",
    r"rk_live_[A-Za-z0-9]{10,}",
    r"hf_[A-Za-z0-9]{10,}",
    r"r8_[A-Za-z0-9]{10,}",
    r"npm_[A-Za-z0-9]{10,}",
    r"pypi-[A-Za-z0-9_-]{10,}",
    r"dop_v1_[A-Za-z0-9]{10,}",
    r"doo_v1_[A-Za-z0-9]{10,}",
    r"am_(?:org_)?[A-Za-z0-9]{20,}",
    r"sk_[A-Za-z0-9_]{10,}",
    r"tvly-(?:[A-Za-z0-9]{1,8}-){0,3}[A-Za-z0-9]{10,}",
    r"exa_[A-Za-z0-9]{10,}",
    r"gsk_[A-Za-z0-9]{10,}",
    r"syt_[A-Za-z0-9]{10,}",
    r"retaindb_[A-Za-z0-9]{10,}",
    r"hsk-[A-Za-z0-9]{10,}",
    r"mem0_[A-Za-z0-9]{10,}",
    r"brv_[A-Za-z0-9]{10,}",
    r"xai-[A-Za-z0-9]{30,}",
    r"ntn_[A-Za-z0-9]{10,}",
    r"fw-[A-Za-z0-9]{30,}",
    r"fw_[A-Za-z0-9]{30,}",
    r"fpk_[A-Za-z0-9]{30,}",
    r"glpat-[A-Za-z0-9_\-]{10,}",
    r"gloas-[A-Za-z0-9_\-]{10,}",
    r"gldt-[A-Za-z0-9_\-]{10,}",
    r"glrt-[A-Za-z0-9_.\-]{10,}",
    r"glcbt-[A-Za-z0-9_\-]{10,}",
    r"glptt-[A-Za-z0-9_\-]{10,}",
    r"glft-[A-Za-z0-9_\-]{10,}",
    r"glimt-[A-Za-z0-9_\-]{10,}",
    r"glagent-[A-Za-z0-9_\-]{10,}",
    r"glsoat-[A-Za-z0-9_\-]{10,}",
    r"glffct-[A-Za-z0-9_\-]{10,}",
];

fn secret_regexes() -> &'static [regex::Regex] {
    use std::sync::OnceLock;
    static REGEXES: OnceLock<Vec<regex::Regex>> = OnceLock::new();
    REGEXES.get_or_init(|| {
        SECRET_PATTERNS
            .iter()
            .map(|p| regex::Regex::new(p).expect("static secret pattern"))
            .collect()
    })
}

fn url_carries_secret_form(url: &str) -> bool {
    let regexes = secret_regexes();
    for (idx, re) in regexes.iter().enumerate() {
        for m in re.find_iter(url) {
            if idx == 0 && generic_sk_slug_excused(url, m.start(), m.end()) {
                continue;
            }
            return true;
        }
    }
    false
}

/// The upstream slug excuse for generic `sk-` matches: the token
/// sits inside a single path segment (one optional trailing file
/// extension allowed) and its body reads as separated lowercase
/// words (`_reads_as_words` / `_slug_body`, url.py).
fn generic_sk_slug_excused(url: &str, start: usize, end: usize) -> bool {
    let Some(sep) = url.find("://") else {
        return false;
    };
    let rest = &url[sep + 3..];
    let authority_len = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let path_start = sep + 3 + authority_len;
    if start < path_start {
        return false;
    }
    let path_end = url[path_start..]
        .find(['?', '#'])
        .map(|p| path_start + p)
        .unwrap_or(url.len());
    if end > path_end {
        return false;
    }
    let token = &url[start..end];
    let after = url[end..].chars().next();
    slug_body(token, after)
}

fn slug_body(token: &str, after: Option<char>) -> bool {
    match token.rfind('.') {
        None => reads_as_words(token),
        Some(dot) => {
            let (base, ext) = (&token[..dot], &token[dot + 1..]);
            !base.contains('.')
                && matches!(after, None | Some('/') | Some('?') | Some('#'))
                && (1..=5).contains(&ext.len())
                && ext
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
                && reads_as_words(base)
        }
    }
}

fn reads_as_words(token: &str) -> bool {
    let body = token.strip_prefix("sk-").unwrap_or(token);
    let chunks: Vec<&str> = body
        .split(['-', '_', '.'])
        .filter(|c| !c.is_empty())
        .collect();
    chunks.len() >= 2
        && chunks
            .iter()
            .any(|c| c.len() >= 3 && c.chars().all(|ch| ch.is_ascii_lowercase()))
        && chunks.iter().all(|c| {
            (c.len() >= 2 && c.len() <= 20 && c.chars().all(|ch| ch.is_ascii_lowercase()))
                || (c.len() >= 2 && c.len() <= 4 && c.chars().all(|ch| ch.is_ascii_digit()))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_media::HttpResponse;
    use hermes_media::error::{MediaError, Result as MediaResult};
    use std::collections::VecDeque;
    use std::net::IpAddr;
    use std::sync::Mutex;

    /// Queued-response fake transport (vision-test pattern): the
    /// SSRF guard runs for real against the injected resolver, the
    /// transport never dials. Pinned resolutions are recorded so
    /// tests can prove the dial targets the validated addresses.
    struct FakeHttp {
        responses: Mutex<VecDeque<HttpResponse>>,
        requests: Arc<Mutex<Vec<HttpRequest>>>,
        pinned: Arc<Mutex<Vec<PinnedResolutions>>>,
    }

    impl FakeHttp {
        fn new(responses: Vec<HttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                responses: Mutex::new(responses.into()),
                requests: Arc::new(Mutex::new(Vec::new())),
                pinned: Arc::new(Mutex::new(Vec::new())),
            })
        }
        fn captured(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
        fn pinned_calls(&self) -> Vec<PinnedResolutions> {
            self.pinned.lock().unwrap().clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeHttp {
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
        ) -> MediaResult<HttpResponse> {
            self.pinned.lock().unwrap().push(resolutions);
            self.execute(req).await
        }

        async fn execute(&self, req: &HttpRequest) -> MediaResult<HttpResponse> {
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

    fn config_for(fake: &Arc<FakeHttp>) -> WebExtractConfig {
        let mut config = WebExtractConfig::new(fake.clone());
        config.dns_resolver = Some(public_resolver());
        config
    }

    fn html_response(status: u16, body: &str) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".into(), "text/html; charset=utf-8".into())],
            body: body.as_bytes().to_vec(),
        }
    }

    fn redirect_to(location: &str) -> HttpResponse {
        HttpResponse {
            status: 302,
            headers: vec![("location".into(), location.to_string())],
            body: vec![],
        }
    }

    fn results(payload: &Value) -> &Vec<Value> {
        payload["results"].as_array().expect("results array")
    }

    #[tokio::test]
    async fn happy_path_html_to_markdown() {
        let html = "<html><head><title>Cats &amp; Dogs</title><script>var x=1;</script></head>\
                    <body><h1>Hello &amp; welcome</h1><p>Read <a href=\"https://example.test/more\">the guide</a> now.</p>\
                    <img alt=\"A cat\" src=\"data:image/png;base64,iVBORw0KGgo=\">\
                    <p><img alt=\"Remote\" src=\"https://img.example.test/cat.png\"></p></body></html>";
        let fake = FakeHttp::new(vec![html_response(200, html)]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/page"]}),
        )
        .await;
        let rows = results(&payload);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["title"], "Cats & Dogs");
        assert_eq!(rows[0]["error"], Value::Null);
        let content = rows[0]["content"].as_str().unwrap();
        assert!(content.contains("# Hello & welcome"), "{content}");
        assert!(
            content.contains("[the guide](https://example.test/more)"),
            "{content}"
        );
        assert!(content.contains("[IMAGE: A cat]"), "{content}");
        assert!(
            content.contains("![Remote](https://img.example.test/cat.png)"),
            "{content}"
        );
        assert!(!content.contains("var x"), "{content}");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].url, "https://example.test/page");
        assert_eq!(captured[0].method, "GET");
    }

    #[tokio::test]
    async fn ssrf_literals_and_dns_private_refused_without_fetch() {
        let fake = FakeHttp::new(vec![]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": [
                "https://127.0.0.1/secret",
                "https://169.254.169.254/latest/meta-data",
                "http://example.test/plain",
                "https://evil.example.test/rebind"
            ]}),
        )
        .await;
        let rows = results(&payload);
        assert_eq!(rows.len(), 4);
        for row in rows {
            let err = row["error"].as_str().unwrap();
            assert!(err.contains("private or internal"), "{err}");
            assert_eq!(row["content"], "");
        }
        assert!(fake.captured().is_empty(), "refused URLs must never fetch");
    }

    #[tokio::test]
    async fn redirect_to_private_refused_per_hop_and_relative_hop_ok() {
        // Absolute redirect to a metadata literal: refused at hop 2
        // before any second request is made.
        let fake = FakeHttp::new(vec![redirect_to(
            "https://169.254.169.254/latest/meta-data",
        )]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/start"]}),
        )
        .await;
        let rows = results(&payload);
        assert!(
            rows[0]["error"]
                .as_str()
                .unwrap()
                .contains("private or internal"),
            "{payload}"
        );
        assert_eq!(fake.captured().len(), 1);

        // Redirect to a host resolving private: same refusal.
        let fake = FakeHttp::new(vec![redirect_to("https://evil.example.test/x")]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/start"]}),
        )
        .await;
        assert!(
            results(&payload)[0]["error"]
                .as_str()
                .unwrap()
                .contains("private or internal"),
            "{payload}"
        );
        assert_eq!(fake.captured().len(), 1);

        // Relative redirect on the same public host: followed.
        let fake = FakeHttp::new(vec![
            redirect_to("/final"),
            html_response(200, "<html><body><p>arrived</p></body></html>"),
        ]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/start"]}),
        )
        .await;
        let rows = results(&payload);
        assert_eq!(rows[0]["url"], "https://example.test/final");
        assert!(
            rows[0]["content"].as_str().unwrap().contains("arrived"),
            "{payload}"
        );
        assert_eq!(fake.captured().len(), 2);
        assert_eq!(fake.captured()[1].url, "https://example.test/final");
    }

    #[tokio::test]
    async fn oversized_body_capped_by_execute_limited() {
        let big = vec![b'x'; WEB_EXTRACT_MAX_BYTES + 1];
        let fake = FakeHttp::new(vec![HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "text/plain".into())],
            body: big,
        }]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/big"]}),
        )
        .await;
        let rows = results(&payload);
        let err = rows[0]["error"].as_str().unwrap();
        assert!(err.contains("byte cap"), "{err}");
        assert_eq!(rows[0]["content"], "");
    }

    #[tokio::test]
    async fn secret_bearing_url_refuses_whole_call() {
        let fake = FakeHttp::new(vec![html_response(200, "<p>ok</p>")]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": [
                "https://example.test/ok",
                "https://example.test/?t=ghp_1234567890abcdef0123"
            ]}),
        )
        .await;
        assert_eq!(payload["success"], false);
        assert!(
            payload["error"]
                .as_str()
                .unwrap()
                .contains("API key or token"),
            "{payload}"
        );
        assert!(fake.captured().is_empty());

        // Percent-encoded form is checked too.
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/?t=ghp%5F1234567890abcdef0123"]}),
        )
        .await;
        assert_eq!(payload["success"], false, "{payload}");
        assert!(fake.captured().is_empty());
        assert!(url_carries_secret(
            "https://example.test/?k=sk_live_1234567890ab"
        ));
        // A word-slug path segment is excused (upstream news-slug rule).
        assert!(!url_carries_secret(
            "https://example.test/news/sk-cats-and-dogs-today"
        ));
    }

    #[tokio::test]
    async fn truncation_footer_and_stored_full_text() {
        let line = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod\n";
        let body = line.repeat(120); // ~8.6k chars > 2000 floor budget
        let dir = tempfile::tempdir().unwrap();
        let fake = FakeHttp::new(vec![HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "text/plain".into())],
            body: body.as_bytes().to_vec(),
        }]);
        let mut config = config_for(&fake);
        config.store_dir = Some(dir.path().to_path_buf());
        let payload = web_extract_payload(
            &config,
            &json!({"urls": ["https://example.test/long"], "char_limit": 2000}),
        )
        .await;
        let rows = results(&payload);
        let content = rows[0]["content"].as_str().unwrap();
        assert!(content.contains("[TRUNCATED]"), "{content}");
        assert!(content.contains("[... middle omitted"), "{content}");
        assert!(content.contains("total clean characters"), "{content}");
        let stored_name = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .find_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.ends_with(".md").then_some(name)
            })
            .expect("full text stored");
        assert!(content.contains(&stored_name), "{content}");
        assert!(content.contains("read_file path="), "{content}");
        let stored = std::fs::read_to_string(dir.path().join(&stored_name)).unwrap();
        assert_eq!(stored, body.trim_end());
    }

    /// Minimal two-page PDF with uncompressed text (the A1
    /// `file_read` fixture shape, inlined: integration fixtures
    /// cannot be shared with unit tests). Xref byte offsets are
    /// computed from the buffer length before each object. Each text
    /// line sits in its own text block so Poppler renders line
    /// breaks deterministically.
    fn two_page_pdf() -> Vec<u8> {
        let stream_one = "BT /F1 24 Tf 72 720 Td (First page holds one single line.) Tj ET";
        let stream_two = "BT /F1 24 Tf 72 720 Td (Second page opens the passage.) Tj ET\n\
             BT /F1 24 Tf 72 690 Td (Second page closes the passage.) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 7 0 R >> >> >>"
                .to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R \
             /Resources << /Font << /F1 7 0 R >> >> >>"
                .to_string(),
            format!(
                "<< /Length {} >>\nstream\n{stream_one}\nendstream",
                stream_one.len()
            ),
            format!(
                "<< /Length {} >>\nstream\n{stream_two}\nendstream",
                stream_two.len()
            ),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        ];
        let mut buf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (index, body) in objects.iter().enumerate() {
            offsets.push(buf.len());
            buf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", index + 1).as_bytes());
        }
        let xref_pos = buf.len();
        buf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
        for offset in &offsets {
            buf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        buf.extend_from_slice(
            format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n")
                .as_bytes(),
        );
        buf
    }

    #[tokio::test]
    async fn extract_pdf_by_mime_or_magic() {
        let pdf = two_page_pdf();
        let fake = FakeHttp::new(vec![
            HttpResponse {
                status: 200,
                headers: vec![("content-type".into(), "application/pdf".into())],
                body: pdf.clone(),
            },
            // Wrong MIME but PDF magic bytes: still extracted.
            HttpResponse {
                status: 200,
                headers: vec![("content-type".into(), "application/octet-stream".into())],
                body: pdf,
            },
        ]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/paper.pdf", "https://example.test/download.bin"]}),
        )
        .await;
        let rows = results(&payload);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["url"], "https://example.test/paper.pdf");
        assert_eq!(rows[1]["url"], "https://example.test/download.bin");
        for row in rows {
            assert_eq!(row["error"], Value::Null, "{payload}");
            assert_eq!(row["title"], "", "{payload}");
            let content = row["content"].as_str().unwrap();
            assert!(
                content.contains("First page holds one single line."),
                "{content}"
            );
            assert!(
                content.contains("Second page closes the passage."),
                "{content}"
            );
        }
    }

    #[tokio::test]
    async fn binary_remains_unsupported() {
        let fake = FakeHttp::new(vec![HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "image/png".into())],
            body: vec![0x89, b'P', b'N', b'G'],
        }]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/cat.png"]}),
        )
        .await;
        let rows = results(&payload);
        assert!(
            rows[0]["error"]
                .as_str()
                .unwrap()
                .contains("unsupported-format"),
            "{payload}"
        );
        assert!(
            rows[0]["error"].as_str().unwrap().contains("image/png"),
            "{payload}"
        );
        assert_eq!(rows[0]["content"], "");
    }

    #[tokio::test]
    async fn malformed_pdf_is_per_url_extraction_error() {
        let fake = FakeHttp::new(vec![HttpResponse {
            status: 200,
            headers: vec![("content-type".into(), "application/pdf".into())],
            body: b"%PDF-1.7 not a real document".to_vec(),
        }]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/broken.pdf"]}),
        )
        .await;
        let rows = results(&payload);
        let err = rows[0]["error"].as_str().unwrap();
        assert!(err.contains("malformed or encrypted"), "{payload}");
        assert_eq!(rows[0]["content"], "");
        assert_eq!(rows[0]["url"], "https://example.test/broken.pdf");
    }

    #[test]
    fn coverage_warnings_drop_shell_commands_keep_gaps() {
        let note = "[EXTRACTION COVERAGE WARNING: 2 of 10 pages in this PDF yielded no text. \
             Those pages are likely scanned images (or blank) — their content is MISSING from the \
             extracted text below, even where section headers appear with empty bodies. Unreadable \
             gaps, each labeled with the last text extracted before it:\n\
             \x20\x20pages 3-4 (2 pages) — after \"Page 2 carries plenty\" (p2)\n\
             Decide which gaps you actually need — do NOT OCR or render everything. For the gaps \
             that matter, render just that range with `pdftoppm -jpeg -r 150 -f <first> -l <last> 'https://example.test/paper.pdf' $TMPDIR/page` \
             and inspect each image with the vision_analyze tool, or use the \
             ocr-and-documents skill (marker-pdf) for bulk OCR of large ranges.]\n";
        let stripped = strip_pdf_shell_commands(note);
        assert!(
            !stripped.contains("https://example.test/paper.pdf"),
            "{stripped}"
        );
        assert!(!stripped.contains("$TMPDIR/page"), "{stripped}");
        assert!(stripped.contains("2 of 10 pages"), "{stripped}");
        assert!(stripped.contains("pages 3-4 (2 pages)"), "{stripped}");
        assert!(stripped.contains("vision_analyze"), "{stripped}");
        // Stripped output is stable: rescanning never loops or rewrites.
        assert_eq!(strip_pdf_shell_commands(&stripped), stripped);
        // Plain page text without commands passes through unchanged.
        assert_eq!(strip_pdf_shell_commands("hello\nworld"), "hello\nworld");
    }

    #[tokio::test]
    async fn invalid_items_keep_positions_and_origin_error_keeps_body() {
        let fake = FakeHttp::new(vec![html_response(
            404,
            "<html><body><p>no such page</p></body></html>",
        )]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": [
                "",
                {"href": "https://example.test/missing"},
                42,
                {"url": "https://example.test/never-fetched-extra-needs-no-response"}
            ]}),
        )
        .await;
        let rows = results(&payload);
        // 5-item cap slices nothing here; item 4 would need a second
        // queued response, so restrict assertions to the first three
        // positions and the fetch count.
        assert_eq!(rows.len(), 4);
        assert!(
            rows[0]["error"]
                .as_str()
                .unwrap()
                .contains("Invalid URL item at index 0"),
            "{payload}"
        );
        assert_eq!(rows[1]["error"], "HTTP 404 from origin");
        assert!(
            rows[1]["content"]
                .as_str()
                .unwrap()
                .contains("no such page"),
            "{payload}"
        );
        assert!(
            rows[2]["error"]
                .as_str()
                .unwrap()
                .contains("Invalid URL item at index 2"),
            "{payload}"
        );
        assert_eq!(fake.captured().len(), 2);
    }

    /// Regression (M4/W2-2): a redirect to a credentialed URL is
    /// refused per hop — before the fix only the original URL was
    /// scanned, so the secret-bearing hop was fetched and its URL
    /// returned. The token must appear nowhere in the payload.
    #[tokio::test]
    async fn redirect_to_credentialed_url_refused_and_never_echoed() {
        let secret = "ghp_1234567890abcdef0123";
        let fake = FakeHttp::new(vec![redirect_to(&format!(
            "https://example.test/final?t={secret}"
        ))]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/start"]}),
        )
        .await;
        let rows = results(&payload);
        let err = rows[0]["error"].as_str().unwrap();
        assert!(err.contains("API key or token"), "{payload}");
        assert_eq!(
            fake.captured().len(),
            1,
            "credentialed hop must never be fetched"
        );
        assert!(
            !payload.to_string().contains(secret),
            "secret must not be echoed: {payload}"
        );
    }

    /// Regression (M4): an opaque (non-pattern-shaped) credential in
    /// a redirect target is fetched but omitted from the returned
    /// final URL, while benign query params survive.
    #[tokio::test]
    async fn redirect_final_url_scrubs_sensitive_query() {
        let opaque = "opaquevalue1234567890xyz";
        let fake = FakeHttp::new(vec![
            redirect_to(&format!("https://example.test/final?token={opaque}&page=2")),
            html_response(200, "<html><body><p>arrived</p></body></html>"),
        ]);
        let payload = web_extract_payload(
            &config_for(&fake),
            &json!({"urls": ["https://example.test/start"]}),
        )
        .await;
        let rows = results(&payload);
        assert_eq!(
            rows[0]["url"], "https://example.test/final?page=2",
            "{payload}"
        );
        assert!(
            !payload.to_string().contains(opaque),
            "opaque token must not be returned: {payload}"
        );
        assert_eq!(fake.captured().len(), 2);
    }

    /// Regression (M4): the transport is handed the guard-validated
    /// addresses (pinned), and a rebind that flips the second
    /// resolution to a private address is refused before any dial.
    #[tokio::test]
    async fn fetch_pins_validated_addresses_and_refuses_rebind() {
        // Happy pin: second (pin-source) resolution returns a
        // different but still public address; the transport must
        // receive exactly that validated set for the URL host.
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = calls.clone();
        let resolver: Arc<DnsResolver> = Arc::new(move |_host: String| {
            let counter = counter.clone();
            Box::pin(async move {
                let n = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()])
                } else {
                    Ok(vec!["8.8.8.8".parse::<IpAddr>().unwrap()])
                }
            })
        });
        let fake = FakeHttp::new(vec![html_response(200, "<p>x</p>")]);
        let mut config = WebExtractConfig::new(fake.clone());
        config.dns_resolver = Some(resolver);
        let payload =
            web_extract_payload(&config, &json!({"urls": ["https://example.test/page"]})).await;
        assert_eq!(results(&payload)[0]["error"], Value::Null, "{payload}");
        let pinned = fake.pinned_calls();
        assert_eq!(pinned.len(), 1, "one pinned call expected");
        assert_eq!(
            pinned[0],
            vec![(
                "example.test".to_string(),
                "8.8.8.8:443".parse::<std::net::SocketAddr>().unwrap()
            )],
            "transport must dial the validated address set"
        );

        // Rebind: guard sees public, pin-source resolution flips
        // private. Refused; the transport is never called.
        let calls2 = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter2 = calls2.clone();
        let rebind: Arc<DnsResolver> = Arc::new(move |_host: String| {
            let counter2 = counter2.clone();
            Box::pin(async move {
                let n = counter2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if n == 0 {
                    Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()])
                } else {
                    Ok(vec!["10.0.0.5".parse::<IpAddr>().unwrap()])
                }
            })
        });
        let fake2 = FakeHttp::new(vec![html_response(200, "<p>x</p>")]);
        let mut config2 = WebExtractConfig::new(fake2.clone());
        config2.dns_resolver = Some(rebind);
        let payload2 =
            web_extract_payload(&config2, &json!({"urls": ["https://example.test/page"]})).await;
        let err = results(&payload2)[0]["error"].as_str().unwrap();
        assert!(err.contains("private or internal"), "{payload2}");
        assert!(
            fake2.captured().is_empty() && fake2.pinned_calls().is_empty(),
            "rebound fetch must never reach the transport"
        );
    }

    #[test]
    fn scrub_url_for_display_omits_sensitive_components() {
        assert_eq!(
            scrub_url_for_display("https://user:pass@example.test/p?q=1#frag"),
            "https://example.test/p?q=1"
        );
        assert_eq!(
            scrub_url_for_display("https://example.test/p?token=abc123&page=2"),
            "https://example.test/p?page=2"
        );
        let token_url = format!("https://example.test/ghp_{}", "1234567890abcdef0123");
        assert_eq!(
            scrub_url_for_display(&token_url),
            "https://example.test/REDACTED"
        );
        let scrubbed = scrub_text_urls(
            "fetch failed: GET https://user:pass@example.test/x?api_key=zzz9&page=1 refused.",
        );
        assert!(!scrubbed.contains("pass"), "{scrubbed}");
        assert!(!scrubbed.contains("zzz9"), "{scrubbed}");
        assert!(scrubbed.contains("page=1"), "{scrubbed}");
    }

    #[tokio::test]
    async fn register_web_extract_registers_spec_parallel_safe() {
        let fake = FakeHttp::new(vec![]);
        let registry = HermesToolRegistry::new();
        registry
            .register_web_extract(fake.clone())
            .expect("registration");
        assert!(registry.is_parallel_safe(WEB_EXTRACT_NAME));
        let spec = web_extract_spec();
        assert_eq!(spec.name, "web_extract");
        assert_eq!(spec.parameters["required"], json!(["urls"]));
        assert_eq!(spec.parameters["properties"]["urls"]["maxItems"], 5);
    }
}
