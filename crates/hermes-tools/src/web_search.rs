//! `web_search` tool: provider-backed web search over
//! [`hermes_media::WebSearchClient`], ported from Python
//! `tools/web_tools.py` `web_search_tool` + `WEB_SEARCH_SCHEMA`.
//!
//! Implemented backends (this build): keyless DuckDuckGo lite HTML
//! (default when no key is configured) and Brave free tier
//! (`BRAVE_SEARCH_API_KEY`). Paid vendor backends upstream
//! (Exa/Tavily/Perplexity/Firecrawl/Parallel/Keenable/SearXNG) are
//! not implemented here; configuring one is an honest error payload
//! naming the supported subset, never a silent reroute. The handler
//! takes the resolved client + configured backend name from the
//! registering layer (which owns config-file/env reads), so this
//! crate stays free of profile I/O.
//!
//! Payload shape mirrors upstream exactly:
//! `{"success": true, "data": {"web": [{title, url, description,
//! position}]}}` or `{"success": false, "error": ...}`.

use std::sync::Arc;

use hermes_contracts::ToolSpec;
use hermes_media::WebSearchClient;
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

/// Canonical (upstream) tool name.
pub const WEB_SEARCH_NAME: &str = "web_search";
/// Upstream `web_search_tool` default limit.
pub const DEFAULT_WEB_SEARCH_LIMIT: i64 = 5;
/// Upstream limit clamp floor (`min(max(int(limit), 1), 100)`).
pub const MIN_WEB_SEARCH_LIMIT: i64 = 1;
/// Upstream limit clamp ceiling.
pub const MAX_WEB_SEARCH_LIMIT: i64 = 100;

/// The hand-written JSON schema for `web_search`, ported from upstream
/// `WEB_SEARCH_SCHEMA` (query + limit only — the full upstream surface).
pub fn web_search_spec() -> ToolSpec {
    ToolSpec {
        name: WEB_SEARCH_NAME.to_string(),
        description: "Search the web: returns titles, URLs and snippets. Read pages with web_extract. The query is passed through to the configured backend, so operators such as site:domain, filetype:pdf, intitle:word, -term, and \"exact phrase\" may work when the backend supports them.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up on the web. You may include backend-supported operators such as site:example.com, filetype:pdf, intitle:word, -term, or \"exact phrase\"."
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return.",
                    "minimum": MIN_WEB_SEARCH_LIMIT,
                    "maximum": MAX_WEB_SEARCH_LIMIT,
                    "default": DEFAULT_WEB_SEARCH_LIMIT
                }
            },
            "required": ["query"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register `web_search` over `client` with the configured backend
    /// pin (`web.search_backend`, else `web.backend`; `None` lets the
    /// client autodetect its implemented subset). Parallel-safe like
    /// upstream's read-only web tools.
    pub fn register_web_search(
        &self,
        client: Arc<WebSearchClient>,
        configured_backend: Option<String>,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            web_search_spec(),
            web_search_handler(client, configured_backend),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// Build the `web_search` handler over a constructed search client.
pub fn web_search_handler(
    client: Arc<WebSearchClient>,
    configured_backend: Option<String>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let client = client.clone();
        let configured_backend = configured_backend.clone();
        async move { Ok(web_search_payload(&client, configured_backend.as_deref(), &args).await) }
    })
}

/// Upstream `web_search_tool` payload: empty query refused up front
/// with upstream's exact wording; limit coerced then clamped to
/// `[1, 100]` with default 5; backend failures surface as
/// `{"success": false, "error": ...}` (provider detail via the media
/// error text, which never contains credentials).
async fn web_search_payload(
    client: &WebSearchClient,
    configured_backend: Option<&str>,
    args: &Value,
) -> Value {
    let query = args.get("query").and_then(Value::as_str).unwrap_or("");
    if query.trim().is_empty() {
        return json!({
            "success": false,
            "error": "web_search needs a non-empty 'query' string."
        });
    }
    let limit = crate::file_read::arg_int(args.get("limit"), DEFAULT_WEB_SEARCH_LIMIT)
        .clamp(MIN_WEB_SEARCH_LIMIT, MAX_WEB_SEARCH_LIMIT) as usize;
    match client.search(query, limit, configured_backend).await {
        Ok(hits) => json!({
            "success": true,
            "data": {
                "web": hits
                    .iter()
                    .map(|hit| json!({
                        "title": hit.title,
                        "url": hit.url,
                        "description": hit.description,
                        "position": hit.position,
                    }))
                    .collect::<Vec<_>>()
            }
        }),
        Err(error) => json!({"success": false, "error": error.to_string()}),
    }
}
