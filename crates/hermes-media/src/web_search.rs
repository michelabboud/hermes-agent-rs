//! Web search providers over the injected HTTP transport.
//!
//! Ports the upstream keyless/keyed subset (`plugins/web/ddgs`,
//! `plugins/web/brave_free` in Python `tools/web_tools.py`'s backend
//! ladder): DuckDuckGo lite HTML (no API key, the default keyless rung)
//! and Brave Search free tier (`BRAVE_SEARCH_API_KEY`). Paid backends
//! (Exa/Tavily/Perplexity/Firecrawl/Parallel/Keenable/SearXNG) are not
//! implemented in this build; selecting one by name is an honest error,
//! never a silent reroute (upstream `_get_search_backend` strict-pin
//! semantics).
//!
//! Endpoint base URLs are operator-injected (validated like every media
//! base URL: http(s), no userinfo, no cloud-metadata host; loopback
//! relays allowed for tests/local proxies), never hardcoded ports. The
//! per-request timeout and the response-size cap are named consts
//! applied here, so a hung or bloated provider reply cannot stall the
//! caller unboundedly.

use crate::error::{MediaError, Result};
use crate::transport::{HttpBody, HttpRequest, HttpTransport, join_url, validate_base_url};
use std::sync::Arc;
use std::time::Duration;

/// Default DuckDuckGo lite endpoint (HTML scrape, no key; upstream
/// `ddgs` package scrapes the same lite surface).
pub const DEFAULT_DDG_BASE_URL: &str = "https://lite.duckduckgo.com";
/// Default Brave Search free-tier endpoint (upstream `_BRAVE_ENDPOINT`).
pub const DEFAULT_BRAVE_BASE_URL: &str = "https://api.search.brave.com/res/v1/web/search";
/// Per-request wall clock for a DuckDuckGo call (upstream `DDGS(timeout=10)`
/// bounds each HTTP request; the 30 s process cap there is the Python
/// child's, expressed here as the single-request timeout).
pub const DDG_TIMEOUT: Duration = Duration::from_secs(10);
/// Per-request wall clock for a Brave call (upstream `timeout=15`).
pub const BRAVE_TIMEOUT: Duration = Duration::from_secs(15);
/// Hard cap on a provider response body (bytes). A search page is never
/// legitimately near this; the cap bounds parse memory on a hostile or
/// broken endpoint.
pub const MAX_SEARCH_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
/// Brave `count` cap (upstream: Brave caps `count` at 20 server-side).
pub const BRAVE_MAX_COUNT: usize = 20;
/// Provider name reported in errors for the DuckDuckGo backend.
pub const DDG_PROVIDER_NAME: &str = "duckduckgo";
/// Provider name reported in errors for the Brave backend.
pub const BRAVE_PROVIDER_NAME: &str = "brave-free";
/// Backend name for the keyed Brave subset (upstream `NAME = "brave-free"`).
pub const BRAVE_BACKEND_NAME: &str = "brave-free";
/// Backend name for the keyless DuckDuckGo subset (upstream `NAME = "ddgs"`).
pub const DDG_BACKEND_NAME: &str = "ddgs";

/// One normalized search hit (upstream `title_hit` row shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebHit {
    /// Result title (HTML-entity-decoded, whitespace-collapsed).
    pub title: String,
    /// Result URL (DuckDuckGo `/l/?uddg=` redirect targets unwrapped).
    pub url: String,
    /// Snippet/description text, possibly empty.
    pub description: String,
    /// 1-based position within the returned result set.
    pub position: u32,
}

/// Web search client over an injected HTTP transport.
///
/// The Brave API key (when configured) travels only in the
/// `X-Subscription-Token` request header; it is never included in
/// errors, results, or logs.
pub struct WebSearchClient {
    transport: Arc<dyn HttpTransport>,
    ddg_base_url: String,
    brave_base_url: String,
    brave_api_key: Option<String>,
    ddg_timeout: Duration,
    brave_timeout: Duration,
}

impl WebSearchClient {
    /// Client with production endpoints; `brave_api_key` enables the
    /// Brave backend (empty/whitespace means unconfigured).
    pub fn new(transport: Arc<dyn HttpTransport>, brave_api_key: Option<String>) -> Result<Self> {
        Self::with_endpoints(
            transport,
            DEFAULT_DDG_BASE_URL,
            DEFAULT_BRAVE_BASE_URL,
            brave_api_key,
        )
    }

    /// Production client: default endpoints over a no-redirect live
    /// transport. Brave sends its key in `x-subscription-token`, which
    /// reqwest does not strip on cross-origin redirects — a redirect
    /// from the configured endpoint must therefore surface as an
    /// honest 3xx error, never be followed with the credential
    /// attached to whatever host the redirect names.
    ///
    /// The registering layer (`turn_factory`, not owned by this fix)
    /// should adopt this constructor for the production `web_search`
    /// registration instead of sharing a default-policy transport.
    #[cfg(feature = "live-http")]
    pub fn production(brave_api_key: Option<String>) -> Result<Self> {
        Self::new(
            Arc::new(crate::transport::ReqwestTransport::no_redirect()),
            brave_api_key,
        )
    }

    /// Client with injected endpoint bases (tests point these at a
    /// loopback fake server; production uses the defaults).
    pub fn with_endpoints(
        transport: Arc<dyn HttpTransport>,
        ddg_base_url: &str,
        brave_base_url: &str,
        brave_api_key: Option<String>,
    ) -> Result<Self> {
        Ok(Self {
            transport,
            ddg_base_url: validate_base_url(ddg_base_url)?,
            brave_base_url: validate_base_url(brave_base_url)?,
            brave_api_key: brave_api_key.filter(|k| !k.trim().is_empty()),
            ddg_timeout: DDG_TIMEOUT,
            brave_timeout: BRAVE_TIMEOUT,
        })
    }

    /// Backend that `search(..., None)` would dispatch to: Brave when
    /// its key is configured (upstream autodetect places the keyed
    /// free tier above the keyless rung), else keyless DuckDuckGo.
    pub fn default_backend(&self) -> &'static str {
        if self.brave_api_key.is_some() {
            BRAVE_BACKEND_NAME
        } else {
            DDG_BACKEND_NAME
        }
    }

    /// Search via the selected backend. `backend` is the configured
    /// `web.search_backend`/`web.backend` name (strict pin, upstream
    /// semantics): `None` autodetects the implemented subset, `"ddgs"`
    /// forces keyless DuckDuckGo, `"brave-free"`/`"brave"` force Brave,
    /// and any other name is an honest `InvalidArgument` — never a
    /// silent fallback to a different vendor.
    pub async fn search(
        &self,
        query: &str,
        limit: usize,
        backend: Option<&str>,
    ) -> Result<Vec<WebHit>> {
        let limit = limit.max(1);
        match backend.map(str::trim).filter(|b| !b.is_empty()) {
            None => match self.default_backend() {
                BRAVE_BACKEND_NAME => self.search_brave(query, limit).await,
                _ => self.search_ddg(query, limit).await,
            },
            Some(name)
                if name.eq_ignore_ascii_case(DDG_BACKEND_NAME)
                    || name.eq_ignore_ascii_case("duckduckgo") =>
            {
                self.search_ddg(query, limit).await
            }
            Some(name)
                if name.eq_ignore_ascii_case(BRAVE_BACKEND_NAME)
                    || name.eq_ignore_ascii_case("brave") =>
            {
                self.search_brave(query, limit).await
            }
            Some(name) => Err(MediaError::InvalidArgument(format!(
                "unsupported web search backend {name:?}: this build implements \
                 '{DDG_BACKEND_NAME}' (keyless DuckDuckGo) and '{BRAVE_BACKEND_NAME}' \
                 (BRAVE_SEARCH_API_KEY); configure one of those or unset \
                 web.search_backend/web.backend"
            ))),
        }
    }

    /// Keyless DuckDuckGo lite-HTML search.
    pub async fn search_ddg(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let url = format!(
            "{}?q={}",
            join_url(&self.ddg_base_url, "/lite"),
            percent_encode(query)
        );
        let req = HttpRequest {
            method: "GET".into(),
            url,
            headers: vec![(
                "user-agent".into(),
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
                    .into(),
            )],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(self.ddg_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: DDG_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.ddg_timeout.as_secs()),
            })??;
        resp.require_success(DDG_PROVIDER_NAME)?;
        check_size_cap(DDG_PROVIDER_NAME, &resp.body)?;
        let moderation = String::from_utf8_lossy(&resp.body);
        let mut hits = parse_ddg_lite_html(&moderation);
        hits.truncate(limit.max(1));
        Ok(hits)
    }

    /// Brave Search free-tier search. Requires the configured key; the
    /// missing-key error mirrors upstream's `search_fail` text.
    pub async fn search_brave(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let Some(api_key) = self.brave_api_key.as_deref() else {
            return Err(MediaError::InvalidArgument(
                "BRAVE_SEARCH_API_KEY is not set".into(),
            ));
        };
        let count = limit.clamp(1, BRAVE_MAX_COUNT);
        let url = format!(
            "{}?q={}&count={count}",
            self.brave_base_url.trim_end_matches('/'),
            percent_encode(query)
        );
        let req = HttpRequest {
            method: "GET".into(),
            url,
            headers: vec![
                ("x-subscription-token".into(), api_key.to_string()),
                ("accept".into(), "application/json".into()),
            ],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(self.brave_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: BRAVE_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.brave_timeout.as_secs()),
            })??;
        resp.require_success(BRAVE_PROVIDER_NAME)?;
        check_size_cap(BRAVE_PROVIDER_NAME, &resp.body)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(BRAVE_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let raw = data
            .get("web")
            .and_then(|w| w.get("results"))
            .and_then(|r| r.as_array())
            .cloned()
            .unwrap_or_default();
        let hits = raw
            .iter()
            .take(limit.max(1))
            .enumerate()
            .map(|(i, r)| WebHit {
                title: r
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                url: r
                    .get("url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                description: r
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }
}

fn check_size_cap(provider: &str, body: &[u8]) -> Result<()> {
    if body.len() > MAX_SEARCH_RESPONSE_BYTES {
        return Err(MediaError::invalid_response(
            provider,
            format!(
                "response body {} bytes exceeds {MAX_SEARCH_RESPONSE_BYTES} cap",
                body.len()
            ),
        ));
    }
    Ok(())
}

/// Percent-encode a query component (RFC 3986 unreserved pass-through).
pub fn percent_encode(value: &str) -> String {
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

/// Percent-decode (`%XX`, `+` kept literal — redirect targets arrive
/// fully encoded). Invalid escapes pass through unchanged.
pub fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(byte) = u8::from_str_radix(hex, 16) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decode the small HTML-entity set DuckDuckGo lite emits, then strip
/// any inner tags and collapse whitespace.
fn clean_html_text(raw: &str) -> String {
    let mut no_tags = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => no_tags.push(ch),
            _ => {}
        }
    }
    let decoded = decode_entities(&no_tags);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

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

/// Unwrap a DuckDuckGo lite result href: description
/// `//duckduckgo.com/l/?uddg=<encoded target>&rut=…` becomes the target.
fn unwrap_ddg_href(href: &str) -> String {
    let href = href.trim();
    if let Some(pos) = href.find("uddg=") {
        let encoded = href[pos + "uddg=".len()..].split('&').next().unwrap_or("");
        let decoded = percent_decode(encoded);
        if decoded.starts_with("http://") || decoded.starts_with("https://") {
            return decoded;
        }
    }
    if let Some(rest) = href.strip_prefix("//") {
        format!("https://{rest}")
    } else {
        href.to_string()
    }
}

/// Parse DuckDuckGo lite HTML: `result-link` anchors carry title+href;
/// the following `result-snippet` cell carries the description.
pub fn parse_ddg_lite_html(html: &str) -> Vec<WebHit> {
    let mut hits: Vec<WebHit> = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel) = html[search_from..].find("result-link") {
        let marker = search_from + rel;
        // Anchor start: the last `<a` before the marker on this tag.
        let Some(tag_open_rel) = html[..marker].rfind("<a") else {
            break;
        };
        let tag_close = html[marker..]
            .find('>')
            .map(|i| marker + i)
            .unwrap_or(html.len());
        let tag_text = &html[tag_open_rel..tag_close];
        let href = attr_value(tag_text, "href").unwrap_or_default();
        let title_start = (tag_close + 1).min(html.len());
        let title_end = html[title_start..]
            .find("</a>")
            .map(|i| title_start + i)
            .unwrap_or(html.len());
        let title = clean_html_text(&html[title_start..title_end]);
        // Snippet: next result-snippet cell before the next result-link.
        let after_title = &html[title_end..];
        let snippet_end_bound = after_title
            .find("result-link")
            .map(|i| title_end + i)
            .unwrap_or(html.len());
        let description = after_title[..snippet_end_bound - title_end]
            .find("result-snippet")
            .map(|rel_snip| {
                let snip_marker = title_end + rel_snip;
                let text_start = html[snip_marker..]
                    .find('>')
                    .map(|i| snip_marker + i + 1)
                    .unwrap_or(html.len());
                let text_end = html[text_start..]
                    .find("</td>")
                    .map(|i| text_start + i)
                    .unwrap_or(html.len());
                clean_html_text(&html[text_start..text_end])
            })
            .unwrap_or_default();
        let url = unwrap_ddg_href(&href);
        if !title.is_empty() || !url.is_empty() {
            let position = (hits.len() + 1) as u32;
            hits.push(WebHit {
                title,
                url,
                description,
                position,
            });
        }
        if title_end >= html.len() {
            break;
        }
        search_from = title_end + "</a>".len();
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::HttpResponse;
    use crate::transport::fake::FakeTransport;

    const LITE_HTML: &str = r#"<html><body><table>
<tr><td><a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fcats&amp;rut=abc" class='result-link'>Cats &amp; Dogs</a></td></tr>
<tr><td class='result-snippet'>All about <b>cats</b> &#8212; pets.</td></tr>
<tr><td><a rel="nofollow" href="https://direct.example.test/page" class="result-link">Direct &quot;Hit&quot;</a></td></tr>
<tr><td class="result-snippet">Second snippet.</td></tr>
</table></body></html>"#;

    #[test]
    fn percent_codec_round_trip() {
        assert_eq!(percent_encode("a b+c/d?e"), "a%20b%2Bc%2Fd%3Fe");
        assert_eq!(
            percent_decode("https%3A%2F%2Fx.test%2Fa%20b"),
            "https://x.test/a b"
        );
        assert_eq!(percent_decode("100%"), "100%");
    }

    #[test]
    fn ddg_lite_parse_unwraps_and_decodes() {
        let hits = parse_ddg_lite_html(LITE_HTML);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "Cats & Dogs");
        assert_eq!(hits[0].url, "https://example.com/cats");
        assert_eq!(hits[0].description, "All about cats — pets.");
        assert_eq!(hits[0].position, 1);
        assert_eq!(hits[1].title, "Direct \"Hit\"");
        assert_eq!(hits[1].url, "https://direct.example.test/page");
        assert_eq!(hits[1].description, "Second snippet.");
        assert_eq!(hits[1].position, 2);
        assert!(parse_ddg_lite_html("<html>no results</html>").is_empty());
    }

    fn client_with(
        responses: Vec<HttpResponse>,
        key: Option<&str>,
    ) -> (WebSearchClient, Arc<FakeTransport>) {
        let fake = Arc::new(FakeTransport::new(responses));
        let client = WebSearchClient::new(fake.clone(), key.map(str::to_string)).unwrap();
        (client, fake)
    }

    #[tokio::test]
    async fn ddg_search_happy_path_and_limit() {
        let resp = HttpResponse {
            status: 200,
            headers: vec![],
            body: LITE_HTML.as_bytes().to_vec(),
        };
        let (client, fake) = client_with(vec![resp], None);
        let hits = client.search("cats & dogs", 1, None).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].url, "https://example.com/cats");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "GET");
        assert!(
            captured[0]
                .url
                .starts_with("https://lite.duckduckgo.com/lite?q=cats%20%26%20dogs"),
            "{}",
            captured[0].url
        );
    }

    #[tokio::test]
    async fn brave_search_happy_and_missing_key_never_calls_transport() {
        let body = serde_json::json!({"web": {"results": [
            {"title": "T1", "url": "https://a.test/1", "description": "D1"},
            {"title": "T2", "url": "https://a.test/2", "description": "D2"}
        ]}});
        let (client, fake) = client_with(
            vec![FakeTransport::json_response(200, body)],
            Some("test-key-value"),
        );
        let hits = client.search("q", 5, Some("brave-free")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[1].position, 2);
        let captured = fake.captured();
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("x-subscription-token")
                    && v == "test-key-value")
        );
        assert!(captured[0].url.contains("count=5"), "{}", captured[0].url);

        let (client2, fake2) = client_with(vec![], None);
        let err = client2
            .search("q", 5, Some("brave-free"))
            .await
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid argument: BRAVE_SEARCH_API_KEY is not set"
        );
        assert!(fake2.captured().is_empty());
    }

    #[tokio::test]
    async fn autodetect_prefers_brave_only_with_key_and_unknown_pin_is_honest() {
        let (keyed, _) = client_with(vec![], Some("k"));
        assert_eq!(keyed.default_backend(), "brave-free");
        let (keyless, _) = client_with(vec![], None);
        assert_eq!(keyless.default_backend(), "ddgs");

        let err = keyless.search("q", 5, Some("exa")).await.unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("unsupported web search backend \"exa\""),
            "{text}"
        );
        assert!(text.contains("ddgs"), "{text}");
        assert!(text.contains("brave-free"), "{text}");
    }

    #[tokio::test]
    async fn http_errors_and_oversized_bodies_are_typed_errors() {
        let (client, _) = client_with(
            vec![HttpResponse {
                status: 503,
                headers: vec![],
                body: b"upstream down".to_vec(),
            }],
            None,
        );
        let err = client.search_ddg("q", 5).await.unwrap_err();
        assert!(
            matches!(err, MediaError::HttpStatus { status: 503, .. }),
            "{err:?}"
        );

        let big = vec![b'x'; MAX_SEARCH_RESPONSE_BYTES + 1];
        let (client2, _) = client_with(
            vec![HttpResponse {
                status: 200,
                headers: vec![],
                body: big,
            }],
            None,
        );
        let err2 = client2.search_ddg("q", 5).await.unwrap_err();
        assert!(err2.to_string().contains("exceeds"), "{err2}");
    }

    #[tokio::test]
    async fn brave_malformed_json_is_invalid_response() {
        let (client, _) = client_with(
            vec![HttpResponse {
                status: 200,
                headers: vec![],
                body: b"not json".to_vec(),
            }],
            Some("k"),
        );
        let err = client.search_brave("q", 5).await.unwrap_err();
        assert!(matches!(err, MediaError::InvalidResponse { .. }), "{err:?}");
        assert!(err.to_string().contains(BRAVE_PROVIDER_NAME), "{err}");
    }
}
