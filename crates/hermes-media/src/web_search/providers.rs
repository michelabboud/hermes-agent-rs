//! Typed provider slots for web search (E2a).
//!
//! A slot is one provider's resolved endpoint base URL plus optional
//! API key, filled by the registering layer from profile secrets and
//! never probed over HTTP at config load. Slots for providers whose
//! wire has not landed yet are retained verbatim so later tasks add
//! only the wire, never new plumbing; they are never autodetected
//! before their wire exists.
//!
//! Autodetect precedence follows upstream Python `_autodetect_backend`
//! (`tools/web_tools.py`): Tavily, Perplexity, Exa, Parallel,
//! Keenable, Firecrawl (keyed), managed Firecrawl (gateway-ready,
//! same backend name), SearXNG, Brave, then keyless DDGS last. Each
//! backend joins [`WebSearchClient::default_backend`] as its wire
//! lands, in this order; until then the landed subset keeps its
//! relative order (Tavily > Exa > Keenable > SearXNG > Brave > DDGS).

use super::{
    BRAVE_BACKEND_NAME, DDG_BACKEND_NAME, DEFAULT_BRAVE_BASE_URL, DEFAULT_DDG_BASE_URL,
    DEFAULT_EXA_BASE_URL, DEFAULT_KEENABLE_BASE_URL, DEFAULT_TAVILY_BASE_URL, EXA_BACKEND_NAME,
    KEENABLE_BACKEND_NAME, SEARXNG_BACKEND_NAME, TAVILY_BACKEND_NAME, WebSearchClient,
};
use crate::transport::validate_base_url;
use std::collections::HashMap;

/// Keyed autodetect precedence (upstream `_autodetect_backend` rung
/// order, with the duplicate managed-Firecrawl rung collapsed to its
/// backend name and keyless DDGS last). Rungs whose wire has not
/// landed are skipped by autodetect; the order here is the insertion
/// contract for each landing backend.
pub const KEYED_SEARCH_PRECEDENCE: [&str; 9] = [
    "tavily",
    "perplexity",
    "exa",
    "parallel",
    "keenable",
    "firecrawl",
    "searxng",
    "brave-free",
    "ddgs",
];

/// One web-search provider endpoint resolved by the registering
/// layer (stage-2 `turn_factory` reads profile secrets/config and
/// fills this in). No `Debug`: the API key must never print.
#[derive(Clone)]
pub struct WebProviderEndpoint {
    /// API base URL; empty or invalid selects the provider default
    /// base in [`WebSearchClient::with_provider_endpoint`].
    pub base_url: String,
    /// API key; `None` or blank means unkeyed (keyless where the
    /// provider offers it, otherwise the provider's missing-key
    /// error on an explicit pin).
    pub api_key: Option<String>,
}

/// Canonical backend name for a configured/alias provider name
/// (trimmed, case-insensitive): `brave` -> `brave-free`,
/// `duckduckgo` -> `ddgs`, `openai_native` -> `openai-native`.
/// Unknown names return `None`.
pub(crate) fn canonical_provider_name(name: &str) -> Option<&'static str> {
    match name.trim().to_ascii_lowercase().as_str() {
        "tavily" => Some(TAVILY_BACKEND_NAME),
        "exa" => Some(EXA_BACKEND_NAME),
        "brave-free" | "brave" => Some(BRAVE_BACKEND_NAME),
        "ddgs" | "duckduckgo" => Some(DDG_BACKEND_NAME),
        "perplexity" => Some("perplexity"),
        "parallel" => Some("parallel"),
        "keenable" => Some("keenable"),
        "firecrawl" => Some("firecrawl"),
        "searxng" => Some("searxng"),
        "xai" => Some("xai"),
        "openai-native" | "openai_native" => Some("openai-native"),
        _ => None,
    }
}

/// Production default base for an implemented backend; empty for
/// providers whose wire has not landed (their slot base is whatever
/// the registering layer configured).
fn default_base_url(canonical: &str) -> &'static str {
    match canonical {
        TAVILY_BACKEND_NAME => DEFAULT_TAVILY_BASE_URL,
        EXA_BACKEND_NAME => DEFAULT_EXA_BASE_URL,
        BRAVE_BACKEND_NAME => DEFAULT_BRAVE_BASE_URL,
        DDG_BACKEND_NAME => DEFAULT_DDG_BASE_URL,
        KEENABLE_BACKEND_NAME => DEFAULT_KEENABLE_BASE_URL,
        // SearXNG has no default instance upstream: an empty slot
        // base stays empty (unconfigured) rather than falling back.
        _ => "",
    }
}

/// Normalize a slot for `canonical`: blank keys become `None`,
/// keys are trimmed, an empty base selects the provider default,
/// and a non-http(s)/metadata base falls back to that default in
/// this infallible builder (the registering layer pre-validates
/// operator-supplied bases and fails the build visibly instead —
/// see `turn_factory::core_web_search_client`).
fn normalized_endpoint(canonical: &str, endpoint: WebProviderEndpoint) -> WebProviderEndpoint {
    let default = default_base_url(canonical);
    let base_url =
        validate_base_url(endpoint.base_url.trim()).unwrap_or_else(|_| default.to_string());
    let api_key = endpoint
        .api_key
        .map(|key| key.trim().to_owned())
        .filter(|key| !key.is_empty());
    WebProviderEndpoint { base_url, api_key }
}

impl WebSearchClient {
    /// Fill (or replace) the typed slot for provider `name` and, for
    /// providers whose wire is implemented in this build (Tavily,
    /// Exa, Brave, DDGS, Keenable, SearXNG), apply its base URL and
    /// key to the live client. Slots for not-yet-implemented
    /// providers (Perplexity, Parallel, Firecrawl, xAI,
    /// openai-native) are retained for their landing tasks and never
    /// autodetected early. Unknown names are ignored. This builder is
    /// infallible by design: an empty/invalid base falls back to the provider
    /// default and a blank key means unkeyed (see
    /// [`normalized_endpoint`]); registering layers that resolve
    /// operator-supplied bases must validate first if an invalid
    /// base should fail the build.
    pub fn with_provider_endpoint(mut self, name: &str, endpoint: WebProviderEndpoint) -> Self {
        let Some(canonical) = canonical_provider_name(name) else {
            return self;
        };
        let endpoint = normalized_endpoint(canonical, endpoint);
        match canonical {
            TAVILY_BACKEND_NAME => {
                self.tavily_base_url.clone_from(&endpoint.base_url);
                self.tavily_api_key.clone_from(&endpoint.api_key);
            }
            EXA_BACKEND_NAME => {
                self.exa_base_url.clone_from(&endpoint.base_url);
                self.exa_api_key.clone_from(&endpoint.api_key);
            }
            BRAVE_BACKEND_NAME => {
                self.brave_base_url.clone_from(&endpoint.base_url);
                self.brave_api_key.clone_from(&endpoint.api_key);
            }
            DDG_BACKEND_NAME => {
                self.ddg_base_url.clone_from(&endpoint.base_url);
            }
            KEENABLE_BACKEND_NAME => {
                self.keenable_base_url.clone_from(&endpoint.base_url);
                self.keenable_api_key.clone_from(&endpoint.api_key);
            }
            SEARXNG_BACKEND_NAME => {
                self.searxng_base_url.clone_from(&endpoint.base_url);
            }
            _ => {}
        }
        self.provider_endpoints.insert(canonical, endpoint);
        self
    }

    /// Seed slots from the constructor's effective endpoints so the
    /// slot map always reflects the live client configuration.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seeded_provider_endpoints(
        ddg_base_url: &str,
        brave_base_url: &str,
        tavily_base_url: &str,
        exa_base_url: &str,
        searxng_base_url: &str,
        keenable_base_url: &str,
        brave_api_key: &Option<String>,
        tavily_api_key: &Option<String>,
        exa_api_key: &Option<String>,
        keenable_api_key: &Option<String>,
    ) -> HashMap<&'static str, WebProviderEndpoint> {
        HashMap::from([
            (
                DDG_BACKEND_NAME,
                WebProviderEndpoint {
                    base_url: ddg_base_url.to_string(),
                    api_key: None,
                },
            ),
            (
                BRAVE_BACKEND_NAME,
                WebProviderEndpoint {
                    base_url: brave_base_url.to_string(),
                    api_key: brave_api_key.clone(),
                },
            ),
            (
                TAVILY_BACKEND_NAME,
                WebProviderEndpoint {
                    base_url: tavily_base_url.to_string(),
                    api_key: tavily_api_key.clone(),
                },
            ),
            (
                EXA_BACKEND_NAME,
                WebProviderEndpoint {
                    base_url: exa_base_url.to_string(),
                    api_key: exa_api_key.clone(),
                },
            ),
            (
                SEARXNG_BACKEND_NAME,
                WebProviderEndpoint {
                    base_url: searxng_base_url.to_string(),
                    api_key: None,
                },
            ),
            (
                KEENABLE_BACKEND_NAME,
                WebProviderEndpoint {
                    base_url: keenable_base_url.to_string(),
                    api_key: keenable_api_key.clone(),
                },
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::transport::fake::FakeTransport;
    use std::sync::Arc;

    fn endpoint(base_url: &str, api_key: Option<&str>) -> WebProviderEndpoint {
        WebProviderEndpoint {
            base_url: base_url.to_string(),
            api_key: api_key.map(str::to_string),
        }
    }

    #[tokio::test]
    async fn provider_endpoint_slot_wires_tavily_base_and_key() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": [
                {"title": "T1", "url": "https://a.test/1", "content": "C1"}
            ]}),
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "tavily",
                endpoint("https://tavily.example.invalid", Some("tavily-fake")),
            );
        let hits = client.search("cats", 5, Some("tavily")).await.unwrap();
        assert_eq!(hits.len(), 1);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].url, "https://tavily.example.invalid/search");
        assert!(captured[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == "Bearer tavily-fake"
        }));
        assert_eq!(client.default_backend(), "tavily");
    }

    #[tokio::test]
    async fn provider_endpoint_slot_wires_exa_name_normalization() {
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": [
                {"title": "T1", "url": "https://a.test/1", "highlights": ["h1"]}
            ]}),
        )]));
        let client = WebSearchClient::new(fake.clone(), Some("brave-k".into()))
            .unwrap()
            .with_provider_endpoint(
                " EXA ",
                endpoint("https://exa.example.invalid", Some("exa-fake")),
            );
        // Keyed Exa outranks keyed Brave in autodetect.
        assert_eq!(client.default_backend(), "exa");
        let hits = client.search("cats", 5, Some("exa")).await.unwrap();
        assert_eq!(hits.len(), 1);
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://exa.example.invalid/search");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("x-api-key") && v == "exa-fake")
        );
    }

    #[tokio::test]
    async fn provider_endpoint_invalid_base_and_blank_key_fall_back() {
        // Invalid base: documented infallible-builder fallback to the
        // provider default (the registering layer pre-validates and
        // fails the build visibly; see turn_factory).
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": []}),
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint("tavily", endpoint("ftp://not-https.example", Some("  ")));
        let hits = client.search("q", 5, Some("tavily")).await.unwrap();
        assert!(hits.is_empty());
        let captured = fake.captured();
        assert_eq!(captured[0].url, "https://api.tavily.com/search");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| { k.eq_ignore_ascii_case("x-tavily-access-mode") && v == "keyless" }),
            "blank key means keyless on an explicit tavily pin"
        );
        // Blank key does not make Tavily autodetectable.
        assert_eq!(client.default_backend(), "ddgs");
    }

    #[tokio::test]
    async fn provider_endpoint_unknown_ignored_and_future_slot_not_selected() {
        let fake = Arc::new(FakeTransport::new(vec![]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "bogus-provider",
                endpoint("https://x.example.invalid", Some("k")),
            )
            .with_provider_endpoint(
                "perplexity",
                endpoint("https://perplexity.example.invalid", Some("pplx-fake")),
            );
        // Future slots are retained but never autodetected before their
        // wire lands (E2c); selecting one stays an honest error.
        assert_eq!(client.default_backend(), "ddgs");
        let err = client.search("q", 5, Some("perplexity")).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("unsupported web search backend \"perplexity\""),
            "{err}"
        );
        assert!(fake.captured().is_empty());
    }
}
