//! xAI web search over the Responses API (E2e).
//!
//! Ports upstream `plugins/web/xai/provider.py`
//! (`XAIWebSearchProvider.search`): Grok's server-side `web_search`
//! tool is asked for a structured JSON block, with `url_citation`
//! annotations, then the top-level `citations` list, as fallbacks.
//! Returned titles, URLs, and descriptions are model-generated and
//! steerable by the query, so callers must treat them as untrusted
//! (the normal `web_extract` independent backend revalidates any
//! URL before fetching). xAI is pin-only upstream: it never joins
//! autodetect.

use super::{WebHit, WebProviderEndpoint, WebSearchClient, check_size_cap};
use crate::error::{MediaError, Result};
use crate::transport::{HttpBody, HttpRequest, join_url, validate_base_url};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

/// Backend name for the xAI subset (upstream `NAME = "xai"`).
pub const XAI_BACKEND_NAME: &str = "xai";
/// Provider name reported in errors for the xAI backend.
pub const XAI_PROVIDER_NAME: &str = "xai";
/// Default xAI API base (upstream `resolve_xai_http_credentials`
/// fallback `https://api.x.ai/v1`; search posts to `{base}/responses`).
pub const DEFAULT_XAI_BASE_URL: &str = "https://api.x.ai/v1";
/// Default xAI search model (upstream `DEFAULT_MODEL`).
pub const DEFAULT_XAI_MODEL: &str = "grok-build-0.1";
/// Per-request wall clock for an xAI call (upstream `DEFAULT_TIMEOUT`).
pub const XAI_TIMEOUT: Duration = Duration::from_secs(90);
/// Result clamp ceiling (upstream `search` clamps limit to 1..=100).
pub const XAI_MAX_RESULTS: usize = 100;
/// Domain-filter cap (upstream `_MAX_DOMAIN_FILTERS`; xAI hard cap).
pub const XAI_MAX_DOMAIN_FILTERS: usize = 5;
/// Both domain filters set (upstream `_web_search_tool` refusal).
pub const XAI_CONFLICTING_FILTERS_MSG: &str =
    "web.xai.allowed_domains and web.xai.excluded_domains cannot both be set (xAI restriction).";
/// No OAuth bearer and no API key (upstream `search` missing-creds refusal).
pub const XAI_MISSING_CREDENTIALS_MSG: &str = "No xAI credentials found. \
    Run `hermes auth` to sign in with xAI Grok OAuth, or set XAI_API_KEY.";

/// Refresh seam for the OAuth path: given the rejected bearer,
/// returns a candidate replacement bearer. The client retries once
/// only when the candidate differs from the rejected bearer.
pub type XaiOAuthRefresher = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// xAI search settings (`web.xai` profile config plus the credential
/// kind). The bearer itself travels separately through
/// [`WebSearchClient::with_xai_config`]; nothing here derives `Debug`.
pub struct XaiSearchConfig {
    model: String,
    timeout: Duration,
    allowed_domains: Vec<String>,
    excluded_domains: Vec<String>,
    is_oauth: bool,
    refresher: Option<XaiOAuthRefresher>,
}

impl Default for XaiSearchConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl XaiSearchConfig {
    /// Defaults: `grok-build-0.1`, 90 s, no domain filters, API-key path.
    pub fn new() -> Self {
        Self {
            model: DEFAULT_XAI_MODEL.to_string(),
            timeout: XAI_TIMEOUT,
            allowed_domains: Vec::new(),
            excluded_domains: Vec::new(),
            is_oauth: false,
            refresher: None,
        }
    }

    /// Model pin (`web.xai.model`); blank selects the default at build.
    pub fn with_model(mut self, model: &str) -> Self {
        self.model = model.to_string();
        self
    }

    /// Per-request timeout (`web.xai.timeout`); zero selects the default.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Allowed domains (`web.xai.allowed_domains`), trimmed and capped
    /// at five by the client builder.
    pub fn with_allowed_domains(mut self, domains: Vec<String>) -> Self {
        self.allowed_domains = domains;
        self
    }

    /// Excluded domains (`web.xai.excluded_domains`), trimmed and capped
    /// at five by the client builder.
    pub fn with_excluded_domains(mut self, domains: Vec<String>) -> Self {
        self.excluded_domains = domains;
        self
    }

    /// Credential kind: OAuth bearers may refresh-and-retry once on a
    /// 401; API keys never retry (upstream `_post_responses`).
    pub fn with_oauth(mut self, is_oauth: bool) -> Self {
        self.is_oauth = is_oauth;
        self
    }

    /// OAuth refresh seam consulted once after a first 401.
    pub fn with_refresher(mut self, refresher: XaiOAuthRefresher) -> Self {
        self.refresher = Some(refresher);
        self
    }
}

/// Trim, drop blanks, cap at five (upstream `_coerce_domain_list`).
fn coerce_domain_list(domains: &[String]) -> Vec<String> {
    domains
        .iter()
        .map(|d| d.trim().to_string())
        .filter(|d| !d.is_empty())
        .take(XAI_MAX_DOMAIN_FILTERS)
        .collect()
}

/// Upstream `_build_prompt`: JSON-only answer, no prose or inline citations.
fn build_prompt(query: &str, limit: usize) -> String {
    format!(
        "Use the web_search tool to find current information for the query below, then respond with ONLY a single \
         JSON object \u{2014} no prose, no markdown fences, no inline citation links \u{2014} matching this exact schema:\n\n\
         {{\"results\": [{{\"title\": \"string\", \"url\": \"string\", \"description\": \"1-2 sentence summary\"}}]}}\n\n\
         Return at most {limit} results, ordered by relevance, with absolute https:// URLs. If no usable results exist, return \
         {{\"results\": []}}.\n\n\
         Query: {query}"
    )
}

/// Upstream `_web_search_tool`: `None` when both filters are set.
fn web_search_tool(allowed: &[String], excluded: &[String]) -> Option<serde_json::Value> {
    if !allowed.is_empty() && !excluded.is_empty() {
        return None;
    }
    if allowed.is_empty() && excluded.is_empty() {
        return Some(serde_json::json!({"type": "web_search"}));
    }
    if !allowed.is_empty() {
        return Some(serde_json::json!({
            "type": "web_search",
            "filters": {"allowed_domains": allowed},
        }));
    }
    Some(serde_json::json!({
        "type": "web_search",
        "filters": {"excluded_domains": excluded},
    }))
}

/// Collect `(text_blocks, annotations)` from `output` message items
/// (upstream `_collect_output_text`).
fn collect_output_text(data: &serde_json::Value) -> (Vec<String>, Vec<serde_json::Value>) {
    let mut text_blocks = Vec::new();
    let mut annotations = Vec::new();
    let Some(output) = data.get("output").and_then(|o| o.as_array()) else {
        return (text_blocks, annotations);
    };
    for item in output {
        if item.get("type").and_then(|t| t.as_str()) != Some("message") {
            continue;
        }
        let Some(content) = item.get("content").and_then(|c| c.as_array()) else {
            continue;
        };
        for chunk in content {
            if chunk.get("type").and_then(|t| t.as_str()) != Some("output_text") {
                continue;
            }
            if let Some(text) = chunk.get("text").and_then(|t| t.as_str())
                && !text.trim().is_empty()
            {
                text_blocks.push(text.to_string());
            }
            if let Some(list) = chunk.get("annotations").and_then(|a| a.as_array()) {
                annotations.extend(
                    list.iter()
                        .filter(|a| a.is_object())
                        .cloned()
                        .collect::<Vec<_>>(),
                );
            }
        }
    }
    (text_blocks, annotations)
}

/// Parse a `{"results": [...]}` object out of one text block (upstream
/// `_try_parse_json_results`): whole string first, then the greedy
/// first-brace-to-last-brace block, so leading narration is tolerated.
fn try_parse_json_results(text: &str, limit: usize) -> Option<Vec<WebHit>> {
    let mut candidates = vec![text];
    if let (Some(start), Some(end)) = (text.find('{'), text.rfind('}'))
        && start < end
    {
        let block = &text[start..=end];
        if block != text {
            candidates.push(block);
        }
    }
    for candidate in candidates {
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(candidate) else {
            continue;
        };
        let Some(results) = parsed.get("results").and_then(|r| r.as_array()) else {
            continue;
        };
        let mut normalized: Vec<WebHit> = Vec::new();
        for row in results.iter().take(limit) {
            let Some(row) = row.as_object() else {
                continue;
            };
            let url = row
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if url.is_empty() {
                continue;
            }
            normalized.push(WebHit {
                title: row
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string(),
                url,
                description: row
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string(),
                position: (normalized.len() + 1) as u32,
            });
        }
        if !normalized.is_empty() {
            return Some(normalized);
        }
    }
    None
}

/// Fallback rows from `url_citation` annotations (upstream
/// `_results_from_annotations`): deduped by URL, description is the
/// ~200 characters of text preceding the annotation span.
fn results_from_annotations(
    annotations: &[serde_json::Value],
    joined_text: &str,
    limit: usize,
) -> Vec<WebHit> {
    let chars: Vec<char> = joined_text.chars().collect();
    let mut seen: HashSet<String> = HashSet::new();
    let mut results: Vec<WebHit> = Vec::new();
    for ann in annotations {
        if ann.get("type").and_then(|t| t.as_str()) != Some("url_citation") {
            continue;
        }
        let url = ann
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if url.is_empty() || !seen.insert(url.clone()) {
            continue;
        }
        let mut description = String::new();
        if let (Some(start), Some(end)) = (
            ann.get("start_index").and_then(|v| v.as_i64()),
            ann.get("end_index").and_then(|v| v.as_i64()),
        ) && 0 <= start
            && start < end
            && (end as usize) <= chars.len()
        {
            let start = start as usize;
            let from = start.saturating_sub(200);
            let mut slice: Vec<char> = chars[from..start].to_vec();
            if slice.len() > 200 {
                slice = slice[slice.len() - 200..].to_vec();
            }
            description = slice.into_iter().collect::<String>().trim().to_string();
        }
        results.push(WebHit {
            title: String::new(),
            url,
            description,
            position: (results.len() + 1) as u32,
        });
        if results.len() >= limit {
            break;
        }
    }
    results
}

/// Rows in upstream precedence: parsed JSON blocks, then annotations
/// (only when they yield rows), then the raw `citations` list.
fn extract_results(data: &serde_json::Value, limit: usize) -> Vec<WebHit> {
    let (text_blocks, annotations) = collect_output_text(data);
    if let Some(parsed) = text_blocks
        .iter()
        .find_map(|block| try_parse_json_results(block, limit))
    {
        return parsed;
    }
    if !annotations.is_empty() {
        let from_annotations =
            results_from_annotations(&annotations, &text_blocks.join("\n"), limit);
        if !from_annotations.is_empty() {
            return from_annotations;
        }
    }
    let Some(citations) = data.get("citations").and_then(|c| c.as_array()) else {
        return Vec::new();
    };
    let mut hits: Vec<WebHit> = Vec::new();
    for citation in citations.iter().take(limit) {
        let Some(url) = citation.as_str().map(str::trim).filter(|u| !u.is_empty()) else {
            continue;
        };
        hits.push(WebHit {
            title: String::new(),
            url: url.to_string(),
            description: String::new(),
            position: (hits.len() + 1) as u32,
        });
    }
    hits
}

impl WebSearchClient {
    /// Configure the xAI backend: base URL and bearer (OAuth token or
    /// API key, trimmed; blank means unconfigured), plus `web.xai`
    /// settings from `config`. Infallible by design like
    /// [`Self::with_provider_endpoint`]: an invalid base falls back to
    /// [`DEFAULT_XAI_BASE_URL`], a blank model selects
    /// [`DEFAULT_XAI_MODEL`], and a zero timeout selects
    /// [`XAI_TIMEOUT`]. The typed provider slot alone does not enable
    /// this wire; this builder is the enabling seam. The bearer never
    /// derives `Debug` and is never included in errors.
    pub fn with_xai_config(
        mut self,
        base_url: &str,
        api_key: Option<String>,
        config: XaiSearchConfig,
    ) -> Self {
        self.xai_base_url =
            validate_base_url(base_url.trim()).unwrap_or_else(|_| DEFAULT_XAI_BASE_URL.to_string());
        self.xai_api_key = api_key
            .map(|key| key.trim().to_owned())
            .filter(|key| !key.is_empty());
        self.xai_is_oauth = config.is_oauth;
        let model = config.model.trim();
        self.xai_model = if model.is_empty() {
            DEFAULT_XAI_MODEL.to_string()
        } else {
            model.to_string()
        };
        self.xai_timeout = if config.timeout.is_zero() {
            XAI_TIMEOUT
        } else {
            config.timeout
        };
        self.xai_allowed_domains = coerce_domain_list(&config.allowed_domains);
        self.xai_excluded_domains = coerce_domain_list(&config.excluded_domains);
        self.xai_refresher = config.refresher;
        self.xai_configured = true;
        self.provider_endpoints.insert(
            XAI_BACKEND_NAME,
            WebProviderEndpoint {
                base_url: self.xai_base_url.clone(),
                api_key: self.xai_api_key.clone(),
            },
        );
        self
    }

    /// xAI search (upstream `XAIWebSearchProvider.search`):
    /// `POST {base}/responses` with the web_search tool and the
    /// JSON-only prompt, `Authorization: Bearer`, and
    /// `include: ["no_inline_citations"]`. Limit clamps to 1..=100.
    /// An HTTP 200 `error` envelope surfaces as a failure. Only an
    /// OAuth-path 401 retries, once, with a different refreshed
    /// bearer; an API-key 401 never retries. A parsed empty result
    /// stays an empty success.
    pub async fn search_xai(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let limit = limit.clamp(1, XAI_MAX_RESULTS);
        let Some(api_key) = self
            .xai_api_key
            .as_deref()
            .filter(|key| !key.trim().is_empty())
        else {
            return Err(MediaError::InvalidArgument(
                XAI_MISSING_CREDENTIALS_MSG.into(),
            ));
        };
        let allowed = coerce_domain_list(&self.xai_allowed_domains);
        let excluded = coerce_domain_list(&self.xai_excluded_domains);
        let Some(tool) = web_search_tool(&allowed, &excluded) else {
            return Err(MediaError::InvalidArgument(
                XAI_CONFLICTING_FILTERS_MSG.into(),
            ));
        };
        let payload = serde_json::json!({
            "model": self.xai_model,
            "input": [{"role": "user", "content": build_prompt(query, limit)}],
            "tools": [tool],
            "include": ["no_inline_citations"],
        });
        let mut bearer = api_key.to_string();
        let mut attempt = 0u32;
        let resp = loop {
            let resp = self.execute_xai_responses(&bearer, &payload).await?;
            if resp.status == 401 && attempt == 0 && self.xai_is_oauth {
                let refreshed = self
                    .xai_refresher
                    .as_ref()
                    .and_then(|refresh| refresh(&bearer))
                    .map(|key| key.trim().to_owned())
                    .filter(|key| !key.is_empty() && key != &bearer);
                if let Some(new_bearer) = refreshed {
                    bearer = new_bearer;
                    attempt += 1;
                    continue;
                }
            }
            break resp;
        };
        check_size_cap(XAI_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            // Status-only detail (sibling vendors' precedent):
            // the vendor body never reaches errors or logs.
            return Err(MediaError::Transport {
                provider: XAI_PROVIDER_NAME.into(),
                detail: format!("xAI web search returned HTTP {}", resp.status),
            });
        }
        resp.require_success(XAI_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(XAI_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        if let Some(error) = data.get("error").and_then(|e| e.as_object()) {
            let message = ["message", "code"]
                .iter()
                .find_map(|key| {
                    error
                        .get(*key)
                        .and_then(|v| v.as_str())
                        .filter(|text| !text.trim().is_empty())
                })
                .unwrap_or("unknown error");
            // Vendor text, flattened and bounded before it can
            // reach an error surface.
            let cleaned: String = message
                .chars()
                .map(|ch| if ch.is_control() { ' ' } else { ch })
                .collect::<String>()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(300)
                .collect();
            return Err(MediaError::Transport {
                provider: XAI_PROVIDER_NAME.into(),
                detail: format!("xAI returned an error: {cleaned}"),
            });
        }
        Ok(extract_results(&data, limit))
    }

    async fn execute_xai_responses(
        &self,
        bearer: &str,
        payload: &serde_json::Value,
    ) -> Result<crate::transport::HttpResponse> {
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.xai_base_url, "/responses"),
            headers: vec![
                ("authorization".into(), format!("Bearer {bearer}")),
                ("content-type".into(), "application/json".into()),
            ],
            body: HttpBody::Json(payload.clone()),
        };
        tokio::time::timeout(self.xai_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: XAI_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.xai_timeout.as_secs()),
            })?
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        DEFAULT_XAI_BASE_URL, WebSearchClient, XAI_BACKEND_NAME, XAI_CONFLICTING_FILTERS_MSG,
        XAI_MISSING_CREDENTIALS_MSG,
    };
    use super::{DEFAULT_XAI_MODEL, XaiSearchConfig};
    use crate::transport::{HttpBody, HttpResponse, fake::FakeTransport};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn xai_client(
        responses: Vec<HttpResponse>,
        api_key: Option<&str>,
        config: XaiSearchConfig,
    ) -> (WebSearchClient, Arc<FakeTransport>) {
        let fake = Arc::new(FakeTransport::new(responses));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_xai_config(DEFAULT_XAI_BASE_URL, api_key.map(str::to_string), config);
        (client, fake)
    }

    fn output_text_payload(
        text: &str,
        annotations: Option<serde_json::Value>,
        citations: Option<serde_json::Value>,
    ) -> serde_json::Value {
        let mut chunk = serde_json::json!({"type": "output_text", "text": text});
        if let Some(annotations) = annotations {
            chunk["annotations"] = annotations;
        }
        let mut payload = serde_json::json!({
            "output": [{"type": "message", "content": [chunk]}]
        });
        if let Some(citations) = citations {
            payload["citations"] = citations;
        }
        payload
    }

    fn expected_prompt(query: &str, limit: usize) -> String {
        format!(
            "Use the web_search tool to find current information for the query below, then respond with ONLY a single \
             JSON object \u{2014} no prose, no markdown fences, no inline citation links \u{2014} matching this exact schema:\n\n\
             {{\"results\": [{{\"title\": \"string\", \"url\": \"string\", \"description\": \"1-2 sentence summary\"}}]}}\n\n\
             Return at most {limit} results, ordered by relevance, with absolute https:// URLs. If no usable results exist, return \
             {{\"results\": []}}.\n\n\
             Query: {query}"
        )
    }

    #[tokio::test]
    async fn xai_web_search_citations_fallback_and_filtered_prompt() {
        let payload = output_text_payload(
            "Grok narration without a JSON block",
            None,
            Some(serde_json::json!([
                "https://x.ai/a",
                "https://docs.x.ai/b",
                "  ",
                42
            ])),
        );
        let config = XaiSearchConfig::new().with_allowed_domains(vec![
            " x.ai ".to_string(),
            "docs.x.ai".to_string(),
            String::new(),
            "a.com".to_string(),
            "b.com".to_string(),
            "c.com".to_string(),
            "d.com".to_string(),
        ]);
        let (client, fake) = xai_client(
            vec![FakeTransport::json_response(200, payload)],
            Some("xai-secret"),
            config,
        );
        assert_eq!(
            client.default_backend(),
            "ddgs",
            "xAI is pin-only, never autodetected"
        );
        let hits = client.search("what is xai", 5, Some("xai")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].url, "https://x.ai/a");
        assert_eq!(hits[0].title, "");
        assert_eq!(hits[0].description, "");
        assert_eq!(hits[0].position, 1);
        assert_eq!(hits[1].url, "https://docs.x.ai/b");
        assert_eq!(hits[1].position, 2);

        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://api.x.ai/v1/responses");
        assert!(captured[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "xai-secret")
        }));
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["model"], DEFAULT_XAI_MODEL);
                assert_eq!(
                    payload["include"],
                    serde_json::json!(["no_inline_citations"])
                );
                assert_eq!(
                    payload["tools"],
                    serde_json::json!([{
                        "type": "web_search",
                        "filters": {"allowed_domains": ["x.ai", "docs.x.ai", "a.com", "b.com", "c.com"]}
                    }])
                );
                assert_eq!(payload["input"][0]["role"], "user");
                assert_eq!(
                    payload["input"][0]["content"],
                    serde_json::Value::String(expected_prompt("what is xai", 5))
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
        assert_eq!(XAI_BACKEND_NAME, "xai");
    }

    #[tokio::test]
    async fn xai_web_search_rejects_conflicting_filters() {
        let config = XaiSearchConfig::new()
            .with_allowed_domains(vec!["a.com".to_string()])
            .with_excluded_domains(vec!["b.com".to_string()]);
        let (client, fake) = xai_client(vec![], Some("xai-secret"), config);
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        assert!(
            err.to_string().contains(XAI_CONFLICTING_FILTERS_MSG),
            "{err}"
        );
        assert!(
            fake.captured().is_empty(),
            "conflicting filters must not reach HTTP"
        );
    }

    #[tokio::test]
    async fn xai_web_search_annotations_fallback_when_no_json() {
        let body = "xAI is an AI company founded in 2023. They make Grok.";
        let annotations = serde_json::json!([
            {"type": "url_citation", "url": "https://x.ai/about", "title": "1", "start_index": 4, "end_index": 9},
            {"type": "url_citation", "url": "https://docs.x.ai", "title": "2", "start_index": 47, "end_index": 52},
            {"type": "url_citation", "url": "https://x.ai/about", "title": "3", "start_index": 4, "end_index": 9},
            {"type": "other", "url": "https://ignored.test/", "start_index": 0, "end_index": 1}
        ]);
        let (client, _fake) = xai_client(
            vec![FakeTransport::json_response(
                200,
                output_text_payload(body, Some(annotations), None),
            )],
            Some("xai-secret"),
            XaiSearchConfig::new(),
        );
        let hits = client.search("xai", 5, Some("xai")).await.unwrap();
        assert_eq!(hits.len(), 2, "duplicate annotation URLs deduped");
        assert_eq!(hits[0].url, "https://x.ai/about");
        assert_eq!(hits[0].description, "xAI");
        assert_eq!(hits[0].position, 1);
        assert_eq!(hits[1].url, "https://docs.x.ai");
        assert_eq!(hits[1].position, 2);
    }

    #[tokio::test]
    async fn xai_web_search_parsed_rows_take_precedence_and_renumber() {
        let json = serde_json::json!({"results": [
            {"title": "no url", "description": "skip me"},
            {"title": " good ", "url": " https://ok.test/ ", "description": " keep "}
        ]})
        .to_string();
        let text = format!("Here are the results:\n{json}");
        let payload = output_text_payload(
            &text,
            None,
            Some(serde_json::json!(["https://citation.test/"])),
        );
        let (client, _fake) = xai_client(
            vec![FakeTransport::json_response(200, payload)],
            Some("xai-secret"),
            XaiSearchConfig::new(),
        );
        let hits = client.search("q", 5, Some("xai")).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "good");
        assert_eq!(hits[0].url, "https://ok.test/");
        assert_eq!(hits[0].description, "keep");
        assert_eq!(hits[0].position, 1);
    }

    #[tokio::test]
    async fn xai_web_search_oauth_401_retries_once_with_refreshed_bearer() {
        let ok = FakeTransport::json_response(
            200,
            output_text_payload(&serde_json::json!({"results": []}).to_string(), None, None),
        );
        let config = XaiSearchConfig::new()
            .with_oauth(true)
            .with_refresher(Arc::new(|hint: &str| {
                if hint == "stale-token" {
                    Some("fresh-token".to_string())
                } else {
                    None
                }
            }));
        let (client, fake) = xai_client(
            vec![
                FakeTransport::json_response(401, serde_json::json!({"error": "Unauthorized"})),
                ok,
            ],
            Some("stale-token"),
            config,
        );
        let hits = client.search("q", 5, Some("xai")).await.unwrap();
        assert!(hits.is_empty());
        let captured = fake.captured();
        assert_eq!(captured.len(), 2);
        let auth = |i: usize| {
            captured[i]
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
                .map(|(_, v)| v.clone())
        };
        assert_eq!(
            auth(0).as_deref(),
            Some(format!("Bearer {}", "stale-token").as_str())
        );
        assert_eq!(
            auth(1).as_deref(),
            Some(format!("Bearer {}", "fresh-token").as_str())
        );
    }

    #[tokio::test]
    async fn xai_web_search_api_key_401_never_retries() {
        let called = Arc::new(AtomicBool::new(false));
        let called2 = Arc::clone(&called);
        let config = XaiSearchConfig::new()
            .with_oauth(false)
            .with_refresher(Arc::new(move |_hint: &str| {
                called2.store(true, Ordering::SeqCst);
                Some("fresh-token".to_string())
            }));
        let (client, fake) = xai_client(
            vec![FakeTransport::json_response(
                401,
                serde_json::json!({"error": "Unauthorized"}),
            )],
            Some("api-key-token"),
            config,
        );
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        assert!(err.to_string().contains("401"), "{err}");
        assert_eq!(fake.captured().len(), 1);
        assert!(
            !called.load(Ordering::SeqCst),
            "API-key path must never refresh"
        );
    }

    #[tokio::test]
    async fn xai_web_search_oauth_401_same_token_does_not_retry() {
        let config = XaiSearchConfig::new()
            .with_oauth(true)
            .with_refresher(Arc::new(|hint: &str| Some(hint.to_string())));
        let (client, fake) = xai_client(
            vec![FakeTransport::json_response(
                401,
                serde_json::json!({"error": "Unauthorized"}),
            )],
            Some("stale-token"),
            config,
        );
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        assert!(err.to_string().contains("401"), "{err}");
        assert_eq!(
            fake.captured().len(),
            1,
            "same bearer must not burn a retry"
        );
    }

    #[tokio::test]
    async fn xai_web_search_error_envelope_on_200_surfaces_failure() {
        let (client, _fake) = xai_client(
            vec![FakeTransport::json_response(
                200,
                serde_json::json!({"error": {"message": "model overloaded", "type": "server_error"}}),
            )],
            Some("xai-secret"),
            XaiSearchConfig::new(),
        );
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("xAI returned an error: model overloaded"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn xai_web_search_missing_credentials_no_http() {
        let (client, fake) = xai_client(vec![], None, XaiSearchConfig::new());
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        assert!(
            err.to_string().contains(XAI_MISSING_CREDENTIALS_MSG),
            "{err}"
        );
        assert!(fake.captured().is_empty());
    }

    #[tokio::test]
    async fn xai_web_search_errors_are_sanitized() {
        // HTTP error: status only, vendor body never echoed.
        let (client, _fake) = xai_client(
            vec![FakeTransport::json_response(
                500,
                serde_json::json!({"error": "vendor-secret-detail"}),
            )],
            Some("xai-secret"),
            XaiSearchConfig::new(),
        );
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        let text = err.to_string();
        assert!(text.contains("HTTP 500"), "{text}");
        assert!(!text.contains("vendor-secret-detail"), "{text}");

        // 200 error envelope: vendor message flattened (no
        // controls) and bounded to 300 chars.
        let long_message = format!("bad\u{1b}msg\n{}", "x".repeat(500));
        let (client, _fake) = xai_client(
            vec![FakeTransport::json_response(
                200,
                serde_json::json!({"error": {"message": long_message}}),
            )],
            Some("xai-secret"),
            XaiSearchConfig::new(),
        );
        let err = client.search("q", 5, Some("xai")).await.unwrap_err();
        let text = err.to_string();
        assert!(!text.chars().any(|c| c.is_control()), "{text:?}");
        assert!(text.contains("bad msg xxxx"), "{text}");
        assert!(text.len() < 400, "bounded detail: {}", text.len());
    }

    #[tokio::test]
    async fn xai_web_search_empty_result_is_empty_success() {
        let (client, _fake) = xai_client(
            vec![FakeTransport::json_response(
                200,
                output_text_payload("", None, Some(serde_json::json!([]))),
            )],
            Some("xai-secret"),
            XaiSearchConfig::new(),
        );
        let hits = client.search("q", 5, Some("xai")).await.unwrap();
        assert!(hits.is_empty());
    }
}
