//! Web search providers over the injected HTTP transport.
//!
//! Ports the upstream keyless/keyed subset (`plugins/web/ddgs`,
//! `plugins/web/brave_free`, `plugins/web/tavily`, `plugins/web/exa`,
//! `plugins/web/searxng`, `plugins/web/keenable` in Python
//! `tools/web_tools.py`'s backend ladder): DuckDuckGo lite
//! HTML (no API key, the default keyless rung), Brave Search free tier
//! (`BRAVE_SEARCH_API_KEY`), Tavily REST (`TAVILY_API_KEY`, or the
//! opt-in keyless mode when Tavily is explicitly selected), Exa
//! REST (`EXA_API_KEY`; upstream calls the same fields through the
//! `exa-py` SDK), SearXNG (`SEARXNG_URL`, an operator-hosted instance,
//! no default), Keenable REST (optional `KEENABLE_API_KEY`;
//! keyless direct wire when explicitly selected), Firecrawl REST
//! (`FIRECRAWL_API_URL` or the cloud default, optional
//! `FIRECRAWL_API_KEY`; keyless direct wire when explicitly
//! selected), and Perplexity REST (`PERPLEXITY_API_KEY`). The
//! managed Nous route (`nous` pin: Perplexity `fast` on the derived
//! vendor gateway with managed Firecrawl as per-call fallback) is
//! configured via [`providers::NousWebGateway`], Parallel
//! REST (`PARALLEL_API_KEY`, the SDK `beta.search` wire), and xAI
//! Grok Responses search (`XAI_API_KEY` or xAI OAuth, the
//! server-side `web_search` tool) are implemented here. xAI is
//! pin-only, never autodetected; selecting any backend by name is
//! a strict pin, never a silent reroute (upstream
//! `_get_search_backend` semantics).
//! The `openai-native` pin never executes client-side: it asks
//! the Codex Responses transport to declare the server-executed
//! `web_search` built-in instead (see
//! [`OPENAI_NATIVE_UNSUPPORTED_MSG`]).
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

pub mod providers;
pub mod xai;

pub use providers::{NousWebGateway, WebProviderEndpoint, build_vendor_gateway_url};
pub use xai::{
    DEFAULT_XAI_BASE_URL, DEFAULT_XAI_MODEL, XAI_BACKEND_NAME, XAI_CONFLICTING_FILTERS_MSG,
    XAI_MAX_RESULTS, XAI_MISSING_CREDENTIALS_MSG, XAI_PROVIDER_NAME, XAI_TIMEOUT,
    XaiOAuthRefresher, XaiSearchConfig,
};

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
/// Default Tavily API base (upstream `_tavily_request` default
/// `https://api.tavily.com`; search posts to `{base}/search`).
pub const DEFAULT_TAVILY_BASE_URL: &str = "https://api.tavily.com";
/// Default Exa API base. Upstream reaches Exa through the `exa-py`
/// SDK, whose REST base is `https://api.exa.ai` (`POST /search`).
pub const DEFAULT_EXA_BASE_URL: &str = "https://api.exa.ai";
/// Per-request wall clock for a Tavily call (upstream httpx `timeout=60`).
pub const TAVILY_TIMEOUT: Duration = Duration::from_secs(60);
/// Per-request wall clock for an Exa REST call.
pub const EXA_TIMEOUT: Duration = Duration::from_secs(30);
/// Tavily `max_results` cap (upstream `SEARCH_LIMIT_CAP = 20`, the
/// server-side ceiling every vendor here shares).
pub const TAVILY_MAX_RESULTS: usize = 20;
/// Provider name reported in errors for the Tavily backend.
pub const TAVILY_PROVIDER_NAME: &str = "tavily";
/// Provider name reported in errors for the Exa backend.
pub const EXA_PROVIDER_NAME: &str = "exa";
/// Backend name for the Tavily subset (upstream `NAME = "tavily"`).
pub const TAVILY_BACKEND_NAME: &str = "tavily";
/// Backend name for the Exa subset (upstream `NAME = "exa"`).
pub const EXA_BACKEND_NAME: &str = "exa";
/// Default Keenable API base (upstream `_KEENABLE_API_URL`; search
/// posts to `{base}/v1/search`).
pub const DEFAULT_KEENABLE_BASE_URL: &str = "https://api.keenable.ai";
/// Per-request wall clock for a SearXNG call (upstream `timeout=15`).
pub const SEARXNG_TIMEOUT: Duration = Duration::from_secs(15);
/// Per-request wall clock for a Keenable call (upstream `timeout=30`).
pub const KEENABLE_TIMEOUT: Duration = Duration::from_secs(30);
/// Keenable `max_results` cap (upstream `SEARCH_LIMIT_CAP = 20`, the
/// server-side ceiling every vendor here shares).
pub const KEENABLE_MAX_RESULTS: usize = 20;
/// Provider name reported in errors for the SearXNG backend.
pub const SEARXNG_PROVIDER_NAME: &str = "searxng";
/// Provider name reported in errors for the Keenable backend.
pub const KEENABLE_PROVIDER_NAME: &str = "keenable";
/// Backend name for the SearXNG subset (upstream `NAME = "searxng"`).
pub const SEARXNG_BACKEND_NAME: &str = "searxng";
/// Backend name for the Keenable subset (upstream `NAME = "keenable"`).
pub const KEENABLE_BACKEND_NAME: &str = "keenable";
/// Default Firecrawl API base (upstream `_FIRECRAWL_CLOUD_API_URL`;
/// search posts to `{base}/v2/search`).
pub const DEFAULT_FIRECRAWL_BASE_URL: &str = "https://api.firecrawl.dev";
/// Default Perplexity API base (upstream `_DEFAULT_BASE_URL`;
/// search posts to `{base}/search`).
pub const DEFAULT_PERPLEXITY_BASE_URL: &str = "https://api.perplexity.ai";
/// Per-request wall clock for a Firecrawl call (upstream keyless
/// REST client `timeout=60`).
pub const FIRECRAWL_TIMEOUT: Duration = Duration::from_secs(60);
/// Per-request wall clock for a Perplexity call (upstream
/// `_perplexity_request` httpx `timeout=60`).
pub const PERPLEXITY_TIMEOUT: Duration = Duration::from_secs(60);
/// Perplexity `max_results` cap (upstream `_MAX_SEARCH_RESULTS`).
pub const PERPLEXITY_MAX_RESULTS: usize = 20;
/// Provider name reported in errors for the Firecrawl backend.
pub const FIRECRAWL_PROVIDER_NAME: &str = "firecrawl";
/// Provider name reported in errors for the Perplexity backend.
pub const PERPLEXITY_PROVIDER_NAME: &str = "perplexity";
/// Backend name for the Firecrawl subset (upstream `NAME = "firecrawl"`).
pub const FIRECRAWL_BACKEND_NAME: &str = "firecrawl";
/// Backend name for the Perplexity subset (upstream `NAME = "perplexity"`).
pub const PERPLEXITY_BACKEND_NAME: &str = "perplexity";
/// Managed selection name (upstream `NOUS_MANAGED_PROVIDER`): the
/// `nous` pin serves search from the managed Tool Gateway
/// (Perplexity fast, Firecrawl fallback), never a direct vendor.
pub const NOUS_BACKEND_NAME: &str = "nous";
/// Default Parallel API base (pinned `parallel-web` SDK 0.6.0
/// default `https://api.parallel.ai`; `beta.search` posts to
/// `{base}/v1beta/search`).
pub const DEFAULT_PARALLEL_BASE_URL: &str = "https://api.parallel.ai";
/// Per-request wall clock for a Parallel call. Upstream sets no
/// timeout, so the SDK default (600 s) applies there; this port
/// uses the same named 60 s search budget as its sibling vendors.
pub const PARALLEL_TIMEOUT: Duration = Duration::from_secs(60);
/// Parallel `max_results` cap (upstream `SEARCH_LIMIT_CAP = 20`).
pub const PARALLEL_MAX_RESULTS: usize = 20;
/// Provider name reported in errors for the Parallel backend.
pub const PARALLEL_PROVIDER_NAME: &str = "parallel";
/// Backend name for the Parallel subset (upstream `NAME = "parallel"`).
pub const PARALLEL_BACKEND_NAME: &str = "parallel";
/// Backend name for OpenAI's server-side native search (upstream
/// `NAME = "openai-native"`).
pub const OPENAI_NATIVE_BACKEND_NAME: &str = "openai-native";
/// Client-side `openai-native` failure (upstream
/// `plugins/web/openai_native/provider.py:_UNSUPPORTED_MSG`):
/// reached only when the active transport cannot host the
/// server-executed built-in, so it fails loudly instead of
/// returning an empty result set.
pub const OPENAI_NATIVE_UNSUPPORTED_MSG: &str = "openai-native declares OpenAI's \
server-side web_search tool; it cannot run as a client-side search and requires \
the Codex Responses transport (provider openai-codex). For client-side search \
use firecrawl (default) or another backend.";

/// Upstream `_resolve_search_mode` (`plugins/web/parallel/
/// provider.py`): the configured mode word (trimmed, lowercased)
/// when it is `fast`, `one-shot`, or `agentic`; `agentic`
/// otherwise.
fn resolve_parallel_search_mode(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "fast" => "fast",
        "one-shot" => "one-shot",
        _ => "agentic",
    }
}

/// Honest unknown/slot-only backend error (strict-pin semantics):
/// names the implemented subset, never a silent reroute.
fn unsupported_web_search_backend_message(name: &str) -> String {
    format!(
        "unsupported web search backend {name:?}: this build implements \
         '{DDG_BACKEND_NAME}' (keyless DuckDuckGo), '{BRAVE_BACKEND_NAME}' \
         (BRAVE_SEARCH_API_KEY), '{TAVILY_BACKEND_NAME}' (TAVILY_API_KEY \
         or keyless when explicitly selected), '{EXA_BACKEND_NAME}' \
         (EXA_API_KEY), '{SEARXNG_BACKEND_NAME}' (SEARXNG_URL), \
         '{KEENABLE_BACKEND_NAME}' (KEENABLE_API_KEY, optional), \
         '{FIRECRAWL_BACKEND_NAME}' (FIRECRAWL_API_KEY, optional), \
         '{PERPLEXITY_BACKEND_NAME}' (PERPLEXITY_API_KEY), \
         '{PARALLEL_BACKEND_NAME}' (PARALLEL_API_KEY), \
         '{XAI_BACKEND_NAME}' (XAI_API_KEY or xAI OAuth) and \
         '{NOUS_BACKEND_NAME}' (managed Nous gateway); \
         '{OPENAI_NATIVE_BACKEND_NAME}' runs only on the Codex \
         Responses transport. Configure one of the implemented \
         names or unset web.search_backend/web.backend"
    )
}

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
    tavily_base_url: String,
    exa_base_url: String,
    /// SearXNG instance base (`SEARXNG_URL`); empty means
    /// unconfigured (no default — upstream has none either).
    searxng_base_url: String,
    keenable_base_url: String,
    firecrawl_base_url: String,
    perplexity_base_url: String,
    brave_api_key: Option<String>,
    tavily_api_key: Option<String>,
    exa_api_key: Option<String>,
    keenable_api_key: Option<String>,
    firecrawl_api_key: Option<String>,
    perplexity_api_key: Option<String>,
    parallel_base_url: String,
    parallel_api_key: Option<String>,
    /// Resolved Parallel search mode (`agentic` default; upstream
    /// `PARALLEL_SEARCH_MODE` via `_resolve_search_mode`).
    parallel_search_mode: &'static str,
    /// xAI Responses backend (E2e, see [`xai`]): dedicated fields
    /// enabled by `with_xai_config`; `xai_configured` distinguishes a
    /// configured client (missing-creds error when unkeyed) from a
    /// slot-only client (unsupported-backend error on an xai pin).
    xai_base_url: String,
    xai_api_key: Option<String>,
    xai_is_oauth: bool,
    xai_model: String,
    xai_timeout: Duration,
    xai_allowed_domains: Vec<String>,
    xai_excluded_domains: Vec<String>,
    xai_refresher: Option<xai::XaiOAuthRefresher>,
    xai_configured: bool,
    /// Managed Nous gateway (Perplexity fast + Firecrawl fallback)
    /// when configured; the bearer inside never derives `Debug`.
    managed_gateway: Option<providers::NousWebGateway>,
    ddg_timeout: Duration,
    brave_timeout: Duration,
    tavily_timeout: Duration,
    exa_timeout: Duration,
    searxng_timeout: Duration,
    keenable_timeout: Duration,
    firecrawl_timeout: Duration,
    perplexity_timeout: Duration,
    parallel_timeout: Duration,
    /// Typed provider slots by canonical backend name (see
    /// [`providers`]): implemented providers mirror the live fields
    /// above; later-landing providers retain their resolved endpoint
    /// here until their wire exists. Keys live only in this map and
    /// the per-provider fields; nothing here derives `Debug`.
    provider_endpoints: std::collections::HashMap<&'static str, WebProviderEndpoint>,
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

    /// Client with injected DuckDuckGo/Brave endpoint bases (tests
    /// point these at a loopback fake server; production uses the
    /// defaults). Tavily/Exa keep production endpoints and no keys
    /// until [`Self::with_tavily_api_key`] / [`Self::with_exa_api_key`]
    /// (or [`Self::with_all_endpoints`]) configure them.
    pub fn with_endpoints(
        transport: Arc<dyn HttpTransport>,
        ddg_base_url: &str,
        brave_base_url: &str,
        brave_api_key: Option<String>,
    ) -> Result<Self> {
        Self::with_all_endpoints(
            transport,
            ddg_base_url,
            brave_base_url,
            DEFAULT_TAVILY_BASE_URL,
            DEFAULT_EXA_BASE_URL,
            brave_api_key,
            None,
            None,
        )
    }

    /// Client with every endpoint base and key injected (the
    /// registering layer resolves keys from profile secrets/config;
    /// this crate never reads the environment).
    #[allow(clippy::too_many_arguments)]
    pub fn with_all_endpoints(
        transport: Arc<dyn HttpTransport>,
        ddg_base_url: &str,
        brave_base_url: &str,
        tavily_base_url: &str,
        exa_base_url: &str,
        brave_api_key: Option<String>,
        tavily_api_key: Option<String>,
        exa_api_key: Option<String>,
    ) -> Result<Self> {
        let ddg_base_url = validate_base_url(ddg_base_url)?;
        let brave_base_url = validate_base_url(brave_base_url)?;
        let tavily_base_url = validate_base_url(tavily_base_url)?;
        let exa_base_url = validate_base_url(exa_base_url)?;
        let brave_api_key = brave_api_key.filter(|k| !k.trim().is_empty());
        let tavily_api_key = tavily_api_key.filter(|k| !k.trim().is_empty());
        let exa_api_key = exa_api_key.filter(|k| !k.trim().is_empty());
        let searxng_base_url = String::new();
        let keenable_base_url = DEFAULT_KEENABLE_BASE_URL.to_owned();
        let keenable_api_key: Option<String> = None;
        let firecrawl_base_url = DEFAULT_FIRECRAWL_BASE_URL.to_owned();
        let perplexity_base_url = DEFAULT_PERPLEXITY_BASE_URL.to_owned();
        let firecrawl_api_key: Option<String> = None;
        let perplexity_api_key: Option<String> = None;
        let parallel_base_url = DEFAULT_PARALLEL_BASE_URL.to_owned();
        let parallel_api_key: Option<String> = None;
        let provider_endpoints = Self::seeded_provider_endpoints(
            &ddg_base_url,
            &brave_base_url,
            &tavily_base_url,
            &exa_base_url,
            &searxng_base_url,
            &keenable_base_url,
            &firecrawl_base_url,
            &perplexity_base_url,
            &parallel_base_url,
            &brave_api_key,
            &tavily_api_key,
            &exa_api_key,
            &keenable_api_key,
            &firecrawl_api_key,
            &perplexity_api_key,
            &parallel_api_key,
        );
        Ok(Self {
            transport,
            ddg_base_url,
            brave_base_url,
            tavily_base_url,
            exa_base_url,
            searxng_base_url,
            keenable_base_url,
            firecrawl_base_url,
            perplexity_base_url,
            brave_api_key,
            tavily_api_key,
            exa_api_key,
            keenable_api_key,
            firecrawl_api_key,
            perplexity_api_key,
            parallel_base_url,
            parallel_api_key,
            parallel_search_mode: "agentic",
            xai_base_url: xai::DEFAULT_XAI_BASE_URL.to_owned(),
            xai_api_key: None,
            xai_is_oauth: false,
            xai_model: xai::DEFAULT_XAI_MODEL.to_owned(),
            xai_timeout: xai::XAI_TIMEOUT,
            xai_allowed_domains: Vec::new(),
            xai_excluded_domains: Vec::new(),
            xai_refresher: None,
            xai_configured: false,
            managed_gateway: None,
            ddg_timeout: DDG_TIMEOUT,
            brave_timeout: BRAVE_TIMEOUT,
            tavily_timeout: TAVILY_TIMEOUT,
            exa_timeout: EXA_TIMEOUT,
            searxng_timeout: SEARXNG_TIMEOUT,
            keenable_timeout: KEENABLE_TIMEOUT,
            firecrawl_timeout: FIRECRAWL_TIMEOUT,
            perplexity_timeout: PERPLEXITY_TIMEOUT,
            parallel_timeout: PARALLEL_TIMEOUT,
            provider_endpoints,
        })
    }

    /// Configure the Tavily key (empty/whitespace means unconfigured,
    /// which selects Tavily's opt-in keyless mode when — and only
    /// when — the `tavily` backend is explicitly pinned; autodetect
    /// never selects keyless Tavily, mirroring upstream).
    pub fn with_tavily_api_key(mut self, api_key: Option<String>) -> Self {
        self.tavily_api_key = api_key.filter(|k| !k.trim().is_empty());
        if let Some(slot) = self.provider_endpoints.get_mut(TAVILY_BACKEND_NAME) {
            slot.api_key.clone_from(&self.tavily_api_key);
        }
        self
    }

    /// Configure the Exa key (empty/whitespace means unconfigured;
    /// a keyless Exa pin is the honest missing-key error, since
    /// upstream's keyless ring is MCP failover machinery this build
    /// does not port).
    pub fn with_exa_api_key(mut self, api_key: Option<String>) -> Self {
        self.exa_api_key = api_key.filter(|k| !k.trim().is_empty());
        if let Some(slot) = self.provider_endpoints.get_mut(EXA_BACKEND_NAME) {
            slot.api_key.clone_from(&self.exa_api_key);
        }
        self
    }

    /// Configure the Parallel search mode (upstream
    /// `PARALLEL_SEARCH_MODE` through `_resolve_search_mode`):
    /// `fast`/`one-shot`/`agentic` (trimmed, case-insensitive);
    /// anything else resolves to `agentic`.
    pub fn with_parallel_search_mode(mut self, mode: &str) -> Self {
        self.parallel_search_mode = resolve_parallel_search_mode(mode);
        self
    }

    /// Backend that `search(..., None)` would dispatch to, following
    /// upstream's autodetect ladder over the implemented subset
    /// (`tavily` (keyed), then `perplexity` (direct key), `exa`
    /// (keyed), `parallel` (keyed), `keenable` (keyed), `firecrawl`
    /// (direct key), the
    /// managed Nous route (reported as `perplexity`: upstream
    /// serves managed search from Perplexity fast), `searxng`
    /// (configured), `brave-free` (keyed), then keyless `ddgs`):
    /// the first configured
    /// backend wins, else keyless DuckDuckGo. This is the landed
    /// subset of [`providers::KEYED_SEARCH_PRECEDENCE`] in upstream
    /// relative order; each later rung joins as its wire lands.
    /// Keyless Tavily, keyless Keenable, and keyless Firecrawl are
    /// opt-in by explicit pin only and never autodetected (upstream
    /// autodetect requires their keys; the keyless Keenable MCP
    /// failover ring is not ported). Keyless Parallel is the
    /// missing-key error (its keyless tier is the same unported MCP
    /// failover ring, as with Exa).
    pub fn default_backend(&self) -> &'static str {
        if self.tavily_api_key.is_some() {
            TAVILY_BACKEND_NAME
        } else if self.perplexity_api_key.is_some() {
            PERPLEXITY_BACKEND_NAME
        } else if self.exa_api_key.is_some() {
            EXA_BACKEND_NAME
        } else if self.parallel_api_key.is_some() {
            PARALLEL_BACKEND_NAME
        } else if self.keenable_api_key.is_some() {
            KEENABLE_BACKEND_NAME
        } else if self.firecrawl_api_key.is_some() {
            FIRECRAWL_BACKEND_NAME
        } else if self.managed_gateway.is_some() {
            PERPLEXITY_BACKEND_NAME
        } else if !self.searxng_base_url.trim().is_empty() {
            SEARXNG_BACKEND_NAME
        } else if self.brave_api_key.is_some() {
            BRAVE_BACKEND_NAME
        } else {
            DDG_BACKEND_NAME
        }
    }

    /// Search via the selected backend. `backend` is the configured
    /// `web.search_backend`/`web.backend` name (strict pin, upstream
    /// semantics): `None` autodetects the implemented subset, `"ddgs"`
    /// forces keyless DuckDuckGo, `"brave-free"`/`"brave"` force Brave,
    /// `"tavily"` forces Tavily, `"exa"` forces Exa, `"searxng"`
    /// forces the operator-hosted SearXNG instance, `"keenable"`
    /// forces Keenable, `"firecrawl"` forces direct Firecrawl
    /// (keyless when no key is configured), `"perplexity"` forces
    /// direct Perplexity, `"parallel"` forces Parallel, `"xai"`
    /// forces xAI on a client configured via `with_xai_config`
    /// (pin-only, never autodetected),
    /// `"openai-native"` is the server-executed Codex built-in
    /// (client-side it is the loud unsupported error), and
    /// `"nous"` forces the managed Nous route
    /// (Perplexity fast with managed Firecrawl fallback); any other
    /// name is an honest `InvalidArgument` — never a silent fallback
    /// to a different vendor.
    pub async fn search(
        &self,
        query: &str,
        limit: usize,
        backend: Option<&str>,
    ) -> Result<Vec<WebHit>> {
        let limit = limit.max(1);
        match backend.map(str::trim).filter(|b| !b.is_empty()) {
            None => match self.default_backend() {
                TAVILY_BACKEND_NAME => self.search_tavily(query, limit).await,
                PERPLEXITY_BACKEND_NAME => {
                    if self.perplexity_api_key.is_some() {
                        self.search_perplexity(query, limit).await
                    } else {
                        self.search_managed(query, limit).await
                    }
                }
                EXA_BACKEND_NAME => self.search_exa(query, limit).await,
                PARALLEL_BACKEND_NAME => self.search_parallel(query, limit).await,
                KEENABLE_BACKEND_NAME => self.search_keenable(query, limit).await,
                FIRECRAWL_BACKEND_NAME => self.search_firecrawl(query, limit).await,
                SEARXNG_BACKEND_NAME => self.search_searxng(query, limit).await,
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
            Some(name) if name.eq_ignore_ascii_case(TAVILY_BACKEND_NAME) => {
                self.search_tavily(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(EXA_BACKEND_NAME) => {
                self.search_exa(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(SEARXNG_BACKEND_NAME) => {
                self.search_searxng(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(KEENABLE_BACKEND_NAME) => {
                self.search_keenable(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(FIRECRAWL_BACKEND_NAME) => {
                self.search_firecrawl(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(PERPLEXITY_BACKEND_NAME) => {
                self.search_perplexity(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(PARALLEL_BACKEND_NAME) => {
                self.search_parallel(query, limit).await
            }
            Some(name)
                if name.eq_ignore_ascii_case(OPENAI_NATIVE_BACKEND_NAME)
                    || name.eq_ignore_ascii_case("openai_native") =>
            {
                // Never executed client-side: the Codex Responses
                // transport swaps the tool for the server-executed
                // built-in when this pin is active. Reaching this
                // client-side search means that transport is not in
                // play, so fail loudly (upstream `_UNSUPPORTED_MSG`).
                Err(MediaError::InvalidArgument(
                    OPENAI_NATIVE_UNSUPPORTED_MSG.into(),
                ))
            }
            Some(name) if name.eq_ignore_ascii_case(NOUS_BACKEND_NAME) => {
                self.search_managed(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(XAI_BACKEND_NAME) && self.xai_configured => {
                self.search_xai(query, limit).await
            }
            Some(name) if name.eq_ignore_ascii_case(XAI_BACKEND_NAME) => {
                // Slot-only configuration never enables the xAI wire;
                // `with_xai_config` is the enabling seam (see xai.rs).
                Err(MediaError::InvalidArgument(
                    unsupported_web_search_backend_message(name),
                ))
            }
            Some(name) => Err(MediaError::InvalidArgument(
                unsupported_web_search_backend_message(name),
            )),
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

    /// Tavily search (upstream `plugins/web/tavily/provider.py`
    /// `search`): `POST {base}/search` with
    /// `{query, max_results: min(limit, 20), include_raw_content:
    /// false, include_images: false}`, `X-Client-Name: hermes-agent`
    /// and either `Authorization: Bearer <key>` (keyed) or
    /// `X-Tavily-Access-Mode: keyless` (unkeyed — upstream's opt-in
    /// keyless mode, reachable here only through an explicit
    /// `tavily` pin or a configured key, never autodetect).
    /// Response rows are `{title, url, content}`; `content` becomes
    /// the description (upstream `_normalize_tavily_search_results`).
    /// A non-2xx reply surfaces the response body text verbatim
    /// (upstream `http_status_detail`), never the key.
    pub async fn search_tavily(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let max_results = limit.clamp(1, TAVILY_MAX_RESULTS);
        let mut headers = vec![("x-client-name".into(), "hermes-agent".into())];
        match &self.tavily_api_key {
            Some(api_key) => headers.push(("authorization".into(), format!("Bearer {api_key}"))),
            None => headers.push(("x-tavily-access-mode".into(), "keyless".into())),
        }
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.tavily_base_url, "/search"),
            headers,
            body: HttpBody::Json(serde_json::json!({
                "query": query,
                "max_results": max_results,
                "include_raw_content": false,
                "include_images": false,
            })),
        };
        let resp = tokio::time::timeout(self.tavily_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: TAVILY_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.tavily_timeout.as_secs()),
            })??;
        check_size_cap(TAVILY_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            let detail = String::from_utf8_lossy(&resp.body).trim().to_string();
            return Err(MediaError::Transport {
                provider: TAVILY_PROVIDER_NAME.into(),
                detail: if detail.is_empty() {
                    format!("HTTP {}", resp.status)
                } else {
                    detail
                },
            });
        }
        resp.require_success(TAVILY_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(TAVILY_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let raw = data
            .get("results")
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
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }

    /// Exa search over REST (upstream `plugins/web/exa/provider.py`
    /// `search` calls the `exa-py` SDK as
    /// `search(query, num_results=limit, contents={"highlights":
    /// true})` and joins each result's `highlights` into the
    /// description; the REST twin is `POST {base}/search` with the
    /// same fields in wire spelling (`numResults`), the key in
    /// `x-api-key`, and upstream's `x-exa-integration: hermes-agent`
    /// header). Requires the configured key; the keyless ring is not
    /// ported, so an unkeyed call is upstream's missing-key error.
    pub async fn search_exa(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let Some(api_key) = self.exa_api_key.as_deref() else {
            return Err(MediaError::InvalidArgument(
                "EXA_API_KEY environment variable not set. Get your API key at https://exa.ai"
                    .into(),
            ));
        };
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.exa_base_url, "/search"),
            headers: vec![
                ("x-api-key".into(), api_key.to_string()),
                ("x-exa-integration".into(), "hermes-agent".into()),
                ("content-type".into(), "application/json".into()),
            ],
            body: HttpBody::Json(serde_json::json!({
                "query": query,
                "numResults": limit.max(1),
                "contents": {"highlights": true},
            })),
        };
        let resp = tokio::time::timeout(self.exa_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: EXA_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.exa_timeout.as_secs()),
            })??;
        resp.require_success(EXA_PROVIDER_NAME)?;
        check_size_cap(EXA_PROVIDER_NAME, &resp.body)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(EXA_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let raw = data
            .get("results")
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
                    .get("highlights")
                    .and_then(|v| v.as_array())
                    .map(|parts| {
                        parts
                            .iter()
                            .filter_map(|p| p.as_str())
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }

    /// SearXNG search (upstream `plugins/web/searxng/provider.py`
    /// `search`): `GET {SEARXNG_URL}/search?q=...&format=json&pageno=1`
    /// with `Accept: application/json`. Response rows are
    /// `{title, url, content, score}`; rows sort by descending score
    /// (stable, so ties keep server order) and `content` becomes the
    /// description (upstream `titled_rows`). There is no default
    /// instance: an unconfigured base is upstream's missing-URL
    /// error, and an instance that refuses JSON (non-2xx) reports
    /// its status plus the missing JSON-format support — never a
    /// fallback request to another vendor. Loopback HTTP instances
    /// are operator-configured endpoints like every other base here.
    pub async fn search_searxng(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let base_url = self.searxng_base_url.trim().trim_end_matches('/');
        if base_url.is_empty() {
            return Err(MediaError::InvalidArgument("SEARXNG_URL is not set".into()));
        }
        let url = format!(
            "{}?q={}&format=json&pageno=1",
            join_url(base_url, "/search"),
            percent_encode(query)
        );
        let req = HttpRequest {
            method: "GET".into(),
            url,
            headers: vec![("accept".into(), "application/json".into())],
            body: HttpBody::Empty,
        };
        let resp = tokio::time::timeout(self.searxng_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: SEARXNG_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.searxng_timeout.as_secs()),
            })??;
        check_size_cap(SEARXNG_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            return Err(MediaError::Transport {
                provider: SEARXNG_PROVIDER_NAME.into(),
                detail: format!(
                    "SearXNG returned HTTP {}; the instance may not have JSON \
                     format enabled (settings.search.formats includes \"json\")",
                    resp.status
                ),
            });
        }
        resp.require_success(SEARXNG_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(SEARXNG_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let Some(raw_array) = data.get("results").and_then(|r| r.as_array()) else {
            return Err(MediaError::invalid_response(
                SEARXNG_PROVIDER_NAME,
                "missing results array",
            ));
        };
        let mut raw = raw_array.clone();
        // Stable descending score sort (upstream Python `sorted` is
        // stable); a missing/non-numeric score counts as 0 upstream
        // via `r.get("score", 0)`.
        raw.sort_by(|a, b| {
            let score =
                |r: &serde_json::Value| r.get("score").and_then(|s| s.as_f64()).unwrap_or(0.0);
            score(b)
                .partial_cmp(&score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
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
                    .get("content")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }

    /// Keenable search (upstream `plugins/web/keenable/provider.py`
    /// `search` direct wire): `POST {base}/v1/search` with
    /// `{query, max_results: min(max(1, limit), SEARCH_LIMIT_CAP)}`,
    /// `X-Keenable-Title: hermes-agent`, and `Authorization: Bearer`
    /// only when a key is configured (`_keenable_headers`). Keyless
    /// is therefore the same direct wire without the bearer,
    /// reachable only through an explicit `keenable` pin — autodetect
    /// is keyed-only upstream, and the keyless MCP failover ring is
    /// not ported. Response rows are `{title, url, snippet,
    /// description}`; the description is `snippet or description`
    /// (upstream `or` semantics: an empty snippet falls through),
    /// in server order with 1-based positions. A non-2xx reply
    /// surfaces a sanitized `Keenable search failed: HTTP <code>`
    /// detail — status only, never the vendor body or the key.
    pub async fn search_keenable(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let max_results = limit.clamp(1, KEENABLE_MAX_RESULTS);
        let mut headers = vec![("x-keenable-title".into(), "hermes-agent".into())];
        if let Some(api_key) = self.keenable_api_key.as_deref() {
            headers.push(("authorization".into(), format!("Bearer {api_key}")));
        }
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.keenable_base_url, "/v1/search"),
            headers,
            body: HttpBody::Json(serde_json::json!({
                "query": query,
                "max_results": max_results,
            })),
        };
        let resp = tokio::time::timeout(self.keenable_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: KEENABLE_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.keenable_timeout.as_secs()),
            })??;
        check_size_cap(KEENABLE_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            return Err(MediaError::Transport {
                provider: KEENABLE_PROVIDER_NAME.into(),
                detail: format!("Keenable search failed: HTTP {}", resp.status),
            });
        }
        resp.require_success(KEENABLE_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(KEENABLE_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let Some(raw_array) = data.get("results").and_then(|r| r.as_array()) else {
            return Err(MediaError::invalid_response(
                KEENABLE_PROVIDER_NAME,
                "missing results array",
            ));
        };
        let raw = raw_array.clone();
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
                    .get("snippet")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| r.get("description").and_then(|v| v.as_str()))
                    .unwrap_or("")
                    .to_string(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }

    /// Direct Firecrawl search (upstream
    /// `plugins/web/firecrawl/provider.py` search + the keyless REST
    /// client): `POST {base}/v2/search` with `{query, limit}` and a
    /// 60-second timeout. `Authorization: Bearer` rides only when a
    /// key is configured — the keyless wire never sends one
    /// (`_KeylessFirecrawlClient`). Response rows are extracted
    /// across the upstream wrapper shapes by
    /// [`extract_firecrawl_web_rows`]; a successful reply with no
    /// web rows stays an empty success. A non-2xx reply surfaces a
    /// status-only detail — never the vendor body or the key.
    pub async fn search_firecrawl(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        self.search_firecrawl_wire(
            &self.firecrawl_base_url,
            self.firecrawl_api_key.as_deref(),
            query,
            limit,
        )
        .await
    }

    async fn search_firecrawl_wire(
        &self,
        base_url: &str,
        api_key: Option<&str>,
        query: &str,
        limit: usize,
    ) -> Result<Vec<WebHit>> {
        let mut headers = vec![("content-type".into(), "application/json".into())];
        if let Some(api_key) = api_key {
            headers.push(("authorization".into(), format!("Bearer {api_key}")));
        }
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(base_url, "/v2/search"),
            headers,
            body: HttpBody::Json(serde_json::json!({
                "query": query,
                "limit": limit.max(1),
            })),
        };
        let resp = tokio::time::timeout(self.firecrawl_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: FIRECRAWL_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.firecrawl_timeout.as_secs()),
            })??;
        check_size_cap(FIRECRAWL_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            return Err(MediaError::Transport {
                provider: FIRECRAWL_PROVIDER_NAME.into(),
                detail: format!("Firecrawl search failed: HTTP {}", resp.status),
            });
        }
        resp.require_success(FIRECRAWL_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(FIRECRAWL_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let Some(rows) = extract_firecrawl_web_rows(&data) else {
            return Err(MediaError::invalid_response(
                FIRECRAWL_PROVIDER_NAME,
                "response is not a JSON object",
            ));
        };
        let hits = rows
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

    /// Direct Perplexity search (upstream
    /// `plugins/web/perplexity/provider.py` `search` +
    /// `_perplexity_request`): `POST {base}/search` with
    /// `{query, max_results: min(max(1, limit), 20),
    /// search_context_size: "low"}`, `Authorization: Bearer` with
    /// `PERPLEXITY_API_KEY`, and the upstream integration headers.
    /// Response rows are `{title, url, snippet}`; `snippet` becomes
    /// the description. Requires the configured key — a keyless
    /// direct pin is upstream's missing-key error, never a managed
    /// fallback. A non-2xx reply surfaces a status-only detail.
    pub async fn search_perplexity(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let Some(api_key) = self.perplexity_api_key.as_deref() else {
            return Err(MediaError::InvalidArgument(
                "PERPLEXITY_API_KEY is not set. Get a key at \
                 https://www.perplexity.ai/account/api"
                    .into(),
            ));
        };
        self.search_perplexity_wire(&self.perplexity_base_url, api_key, false, query, limit)
            .await
    }

    async fn search_perplexity_wire(
        &self,
        base_url: &str,
        bearer: &str,
        managed: bool,
        query: &str,
        limit: usize,
    ) -> Result<Vec<WebHit>> {
        let max_results = limit.clamp(1, PERPLEXITY_MAX_RESULTS);
        let mut payload = serde_json::json!({
            "query": query,
            "max_results": max_results,
            "search_context_size": "low",
        });
        if managed {
            // Upstream managed route only: `search_type: "fast"` is
            // served by the Nous gateway, never by the direct API.
            payload["search_type"] = serde_json::json!("fast");
        }
        let mut headers = vec![
            ("authorization".into(), format!("Bearer {bearer}")),
            ("content-type".into(), "application/json".into()),
        ];
        if !managed {
            // Upstream `_headers()` identity headers ride the direct
            // wire only; the managed route sends the harness
            // identity without per-user integration headers.
            headers.push((
                "http-referer".into(),
                "https://hermes-agent.nousresearch.com".into(),
            ));
            headers.push(("x-title".into(), "Hermes Agent".into()));
            headers.push(("x-pplx-integration".into(), "hermes-agent".into()));
        }
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(base_url, "/search"),
            headers,
            body: HttpBody::Json(payload),
        };
        let resp = tokio::time::timeout(self.perplexity_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: PERPLEXITY_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.perplexity_timeout.as_secs()),
            })??;
        check_size_cap(PERPLEXITY_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            return Err(MediaError::Transport {
                provider: PERPLEXITY_PROVIDER_NAME.into(),
                detail: format!("Perplexity search failed: HTTP {}", resp.status),
            });
        }
        resp.require_success(PERPLEXITY_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(PERPLEXITY_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let Some(obj) = data.as_object() else {
            return Err(MediaError::invalid_response(
                PERPLEXITY_PROVIDER_NAME,
                "response is not a JSON object",
            ));
        };
        // Upstream `_normalize_search_results` reads `results` with
        // an `or []` default: a missing/null array is an empty
        // success; a present non-array is malformed.
        let raw: Vec<serde_json::Value> = match obj.get("results") {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(serde_json::Value::Array(rows)) => rows.clone(),
            Some(_) => {
                return Err(MediaError::invalid_response(
                    PERPLEXITY_PROVIDER_NAME,
                    "missing results array",
                ));
            }
        };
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
                    .get("snippet")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }

    /// Managed Nous search (upstream `_get_search_backend` +
    /// `_memoized_search` fallback): managed Perplexity fast on the
    /// derived gateway origin with the Nous bearer; when that call
    /// fails, this call only is served by managed Firecrawl. An
    /// empty successful fast reply stands (no fallback). Without a
    /// configured gateway this is the honest not-configured error
    /// with zero transport calls — explicit direct pins never reach
    /// here, so they never fall back.
    pub async fn search_managed(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let Some(gateway) = self.managed_gateway.as_ref() else {
            return Err(MediaError::InvalidArgument(
                "unsupported web search backend \"nous\": the managed Nous \
                 gateway is not configured (no TOOL_GATEWAY_USER_TOKEN in \
                 profile secrets)"
                    .into(),
            ));
        };
        match self
            .search_perplexity_wire(
                &gateway.perplexity_origin,
                &gateway.bearer,
                true,
                query,
                limit,
            )
            .await
        {
            Ok(hits) => Ok(hits),
            Err(primary) => {
                match self
                    .search_firecrawl_wire(
                        &gateway.firecrawl_origin,
                        Some(&gateway.bearer),
                        query,
                        limit,
                    )
                    .await
                {
                    Ok(hits) => Ok(hits),
                    Err(_) => Err(primary),
                }
            }
        }
    }
    /// Parallel search (upstream
    /// `plugins/web/parallel/provider.py` `search` through the
    /// pinned `parallel-web` SDK `beta.search` wire):
    /// `POST {base}/v1beta/search` with `{search_queries: [query],
    /// objective: query, mode, max_results: min(limit, 20)}`, the
    /// SDK `x-api-key` credential header and the
    /// `parallel-beta: search-extract-2025-10-10` header the SDK
    /// sends. Response rows are `{url, title, excerpts}`; the
    /// description joins excerpts with one space. Requires the
    /// configured key — a keyless pin is upstream's missing-key
    /// error with zero HTTP, since the keyless MCP failover ring
    /// is not ported here (as with Exa). A non-2xx reply surfaces
    /// a status-only detail.
    pub async fn search_parallel(&self, query: &str, limit: usize) -> Result<Vec<WebHit>> {
        let Some(api_key) = self.parallel_api_key.as_deref() else {
            return Err(MediaError::InvalidArgument(
                "PARALLEL_API_KEY environment variable not set. Get your API key at \
                 https://parallel.ai"
                    .into(),
            ));
        };
        let max_results = limit.clamp(1, PARALLEL_MAX_RESULTS);
        let req = HttpRequest {
            method: "POST".into(),
            url: join_url(&self.parallel_base_url, "/v1beta/search"),
            headers: vec![
                ("x-api-key".into(), api_key.to_owned()),
                ("parallel-beta".into(), "search-extract-2025-10-10".into()),
                ("content-type".into(), "application/json".into()),
            ],
            body: HttpBody::Json(serde_json::json!({
                "search_queries": [query],
                "objective": query,
                "mode": self.parallel_search_mode,
                "max_results": max_results,
            })),
        };
        let resp = tokio::time::timeout(self.parallel_timeout, self.transport.execute(&req))
            .await
            .map_err(|_| MediaError::Transport {
                provider: PARALLEL_PROVIDER_NAME.into(),
                detail: format!("timed out after {}", self.parallel_timeout.as_secs()),
            })??;
        check_size_cap(PARALLEL_PROVIDER_NAME, &resp.body)?;
        if resp.status >= 400 {
            return Err(MediaError::Transport {
                provider: PARALLEL_PROVIDER_NAME.into(),
                detail: format!("Parallel search failed: HTTP {}", resp.status),
            });
        }
        resp.require_success(PARALLEL_PROVIDER_NAME)?;
        let data: serde_json::Value = serde_json::from_slice(&resp.body).map_err(|e| {
            MediaError::invalid_response(PARALLEL_PROVIDER_NAME, format!("not JSON: {e}"))
        })?;
        let Some(obj) = data.as_object() else {
            return Err(MediaError::invalid_response(
                PARALLEL_PROVIDER_NAME,
                "response is not a JSON object",
            ));
        };
        // Upstream reads `response.results or []`: a missing/null
        // array is an empty success; a present non-array is
        // malformed.
        let raw: Vec<serde_json::Value> = match obj.get("results") {
            None | Some(serde_json::Value::Null) => Vec::new(),
            Some(serde_json::Value::Array(rows)) => rows.clone(),
            Some(_) => {
                return Err(MediaError::invalid_response(
                    PARALLEL_PROVIDER_NAME,
                    "missing results array",
                ));
            }
        };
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
                    .get("excerpts")
                    .and_then(|v| v.as_array())
                    .map(|parts| {
                        parts
                            .iter()
                            .filter_map(|p| p.as_str())
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .unwrap_or_default(),
                position: (i + 1) as u32,
            })
            .collect();
        Ok(hits)
    }
}

/// Extract Firecrawl web-search rows across the upstream wrapper
/// shapes (`_extract_web_search_results`): a top-level `data` list
/// wins verbatim; otherwise the first non-empty list among
/// `data.web`, `data.results`, `web`, `results`. Non-object rows
/// are dropped (upstream `_normalize_result_list`). Returns `None`
/// when the payload is not a JSON object at all; an object with no
/// recognized web list extracts to an empty success.
fn extract_firecrawl_web_rows(data: &serde_json::Value) -> Option<Vec<serde_json::Value>> {
    let obj = data.as_object()?;
    fn normalized(value: Option<&serde_json::Value>) -> Vec<serde_json::Value> {
        match value {
            Some(serde_json::Value::Array(rows)) => {
                rows.iter().filter(|r| r.is_object()).cloned().collect()
            }
            _ => Vec::new(),
        }
    }
    if let Some(serde_json::Value::Array(_)) = obj.get("data") {
        return Some(normalized(obj.get("data")));
    }
    let data_obj = obj.get("data").and_then(|d| d.as_object());
    for candidate in [
        data_obj.and_then(|d| d.get("web")),
        data_obj.and_then(|d| d.get("results")),
        obj.get("web"),
        obj.get("results"),
    ] {
        let rows = normalized(candidate);
        if !rows.is_empty() {
            return Some(rows);
        }
    }
    Some(Vec::new())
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
    async fn autodetect_ladder_and_unknown_pin_is_honest() {
        let (keyed, _) = client_with(vec![], Some("k"));
        assert_eq!(keyed.default_backend(), "brave-free");
        let (keyless, _) = client_with(vec![], None);
        assert_eq!(keyless.default_backend(), "ddgs");

        // Upstream autodetect order over the implemented subset:
        // tavily (keyed) > exa (keyed) > parallel (keyed) >
        // keenable (keyed) > searxng (configured) > brave-free
        // (keyed) > ddgs.
        let tavily_keyed =
            WebSearchClient::new(Arc::new(FakeTransport::new(vec![])), Some("brave-k".into()))
                .unwrap()
                .with_tavily_api_key(Some("tavily-k".into()))
                .with_exa_api_key(Some("exa-k".into()));
        assert_eq!(tavily_keyed.default_backend(), "tavily");
        let exa_keyed =
            WebSearchClient::new(Arc::new(FakeTransport::new(vec![])), Some("brave-k".into()))
                .unwrap()
                .with_exa_api_key(Some("exa-k".into()));
        assert_eq!(exa_keyed.default_backend(), "exa");

        // Unconfigured vendor names stay an honest error that
        // names the implemented subset — never a silent reroute.
        // (Firecrawl/Perplexity landed in E2c; Parallel in E2d;
        // xAI in E2e is wire-implemented but this client never
        // called `with_xai_config`, so its pin stays unsupported.)
        for name in ["xai"] {
            let err = keyless.search("q", 5, Some(name)).await.unwrap_err();
            let text = err.to_string();
            assert!(
                text.contains(&format!("unsupported web search backend \"{name}\"")),
                "{text}"
            );
            assert!(text.contains("ddgs"), "{text}");
            assert!(text.contains("brave-free"), "{text}");
            assert!(text.contains("tavily"), "{text}");
            assert!(text.contains("exa"), "{text}");
            assert!(text.contains("searxng"), "{text}");
            assert!(text.contains("keenable"), "{text}");
            assert!(text.contains("firecrawl"), "{text}");
            assert!(text.contains("perplexity"), "{text}");
            assert!(text.contains("parallel"), "{text}");
        }
        // openai-native never runs client-side: the loud upstream
        // message with zero HTTP, for either spelling.
        for name in ["openai-native", "openai_native"] {
            let err = keyless.search("q", 5, Some(name)).await.unwrap_err();
            assert_eq!(
                err.to_string(),
                format!("invalid argument: {OPENAI_NATIVE_UNSUPPORTED_MSG}")
            );
        }
    }

    #[tokio::test]
    async fn tavily_request_shape_keyed_and_keyless() {
        let body = serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "content": "C1"},
            {"title": "T2", "url": "https://a.test/2", "content": "C2"}
        ]});
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, body,
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_tavily_api_key(Some("tavily-secret".into()));
        let hits = client.search("cats", 5, Some("tavily")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].description, "C1");
        assert_eq!(hits[1].position, 2);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://api.tavily.com/search");
        assert!(captured[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == "Bearer tavily-secret"
        }));
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("x-client-name") && v == "hermes-agent")
        );
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["query"], "cats");
                assert_eq!(payload["max_results"], 5);
                assert_eq!(payload["include_raw_content"], false);
                assert_eq!(payload["include_images"], false);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Keyless: an explicit tavily pin with no key sends the
        // keyless header instead of a credential (upstream opt-in).
        let fake2 = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": []}),
        )]));
        let client2 = WebSearchClient::new(fake2.clone(), None).unwrap();
        let hits2 = client2.search("q", 99, Some("tavily")).await.unwrap();
        assert!(hits2.is_empty());
        let captured2 = fake2.captured();
        assert!(
            captured2[0]
                .headers
                .iter()
                .any(|(k, v)| { k.eq_ignore_ascii_case("x-tavily-access-mode") && v == "keyless" })
        );
        assert!(
            !captured2[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("authorization"))
        );
        match &captured2[0].body {
            HttpBody::Json(payload) => {
                // SEARCH_LIMIT_CAP clamps max_results at 20 upstream.
                assert_eq!(payload["max_results"], 20);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn exa_request_shape_and_missing_key_never_calls_transport() {
        let body = serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "highlights": ["h1", "h2"]},
            {"title": "T2", "url": "https://a.test/2", "highlights": []}
        ]});
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, body,
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_exa_api_key(Some("exa-secret".into()));
        let hits = client.search("cats", 5, Some("exa")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].description, "h1 h2");
        assert_eq!(hits[1].description, "");
        assert_eq!(hits[1].position, 2);
        let captured = fake.captured();
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://api.exa.ai/search");
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("x-api-key") && v == "exa-secret")
        );
        assert!(
            captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("x-exa-integration") && v == "hermes-agent"
            })
        );
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["query"], "cats");
                assert_eq!(payload["numResults"], 5);
                assert_eq!(payload["contents"]["highlights"], true);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        let (client2, fake2) = client_with(vec![], None);
        let err = client2.search("q", 5, Some("exa")).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("EXA_API_KEY environment variable not set"),
            "{err}"
        );
        assert!(fake2.captured().is_empty());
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

    #[tokio::test]
    async fn searxng_sorts_score_and_encodes_query() {
        let body = serde_json::json!({"results": [
            {"title": "Low", "url": "https://low.test/", "content": "low body", "score": 0.25},
            {"title": "High A", "url": "https://a.test/", "content": "a body", "score": 0.9},
            {"title": "High B", "url": "https://b.test/", "content": "b body", "score": 0.9},
            {"title": "Mid", "url": "https://mid.test/", "content": "mid body", "score": 0.5}
        ]});
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, body,
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "searxng",
                WebProviderEndpoint {
                    base_url: "https://searxng.example.invalid".into(),
                    api_key: None,
                },
            );
        // A configured SEARXNG_URL joins autodetect above Brave/DDGS.
        assert_eq!(client.default_backend(), "searxng");
        let hits = client
            .search("cats & dogs", 3, Some("searxng"))
            .await
            .unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0].title, "High A");
        assert_eq!(hits[0].description, "a body");
        assert_eq!(hits[0].position, 1);
        // Equal scores keep server order (stable descending sort).
        assert_eq!(hits[1].title, "High B");
        assert_eq!(hits[1].position, 2);
        assert_eq!(hits[2].title, "Mid");
        assert_eq!(hits[2].position, 3);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "GET");
        assert_eq!(
            captured[0].url,
            "https://searxng.example.invalid/search?q=cats%20%26%20dogs&format=json&pageno=1"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| { k.eq_ignore_ascii_case("accept") && v == "application/json" })
        );

        // Unconfigured: the strict pin is the honest missing-URL
        // error and never touches the transport.
        let (client2, fake2) = client_with(vec![], None);
        assert_eq!(client2.default_backend(), "ddgs");
        let err = client2.search("q", 5, Some("searxng")).await.unwrap_err();
        assert!(err.to_string().contains("SEARXNG_URL is not set"), "{err}");
        assert!(fake2.captured().is_empty());
    }

    #[tokio::test]
    async fn searxng_refuses_json_reports_status() {
        let fake = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 403,
            headers: vec![],
            body: b"forbidden".to_vec(),
        }]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "searxng",
                WebProviderEndpoint {
                    base_url: "https://searxng.example.invalid".into(),
                    api_key: None,
                },
            );
        let err = client.search("q", 5, Some("searxng")).await.unwrap_err();
        let text = err.to_string();
        assert!(text.contains("403"), "{text}");
        assert!(text.contains("JSON"), "{text}");
        assert_eq!(fake.captured().len(), 1, "zero fallback requests");
    }

    #[tokio::test]
    async fn keenable_search_keyed_and_keyless_wire() {
        let body = serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "snippet": "S1", "description": "ignored"},
            {"title": "T2", "url": "https://a.test/2", "description": "D2"}
        ]});
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, body,
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "keenable",
                WebProviderEndpoint {
                    base_url: "https://keenable.example.invalid".into(),
                    api_key: Some("alpha12345".into()),
                },
            );
        // Keyed Keenable autodetects above Brave/DDGS (upstream ladder).
        assert_eq!(client.default_backend(), "keenable");
        let hits = client.search("cats", 99, Some("keenable")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].description, "S1", "snippet wins over description");
        assert_eq!(hits[1].description, "D2", "description is the fallback");
        assert_eq!(hits[1].position, 2, "server order preserved");
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://keenable.example.invalid/v1/search"
        );
        assert!(
            captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("x-keenable-title") && v == "hermes-agent"
            })
        );
        assert!(
            captured[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("authorization") && v == "Bearer alpha12345"
            })
        );
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["query"], "cats");
                // Upstream SEARCH_LIMIT_CAP clamps max_results at 20.
                assert_eq!(payload["max_results"], 20);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Keyless explicit pin: no bearer, still the direct wire, and
        // never autodetected (autodetect is keyed-only upstream).
        let fake2 = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": []}),
        )]));
        let client2 = WebSearchClient::new(fake2.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "keenable",
                WebProviderEndpoint {
                    base_url: "https://keenable.example.invalid".into(),
                    api_key: None,
                },
            );
        assert_eq!(client2.default_backend(), "ddgs");
        let hits2 = client2.search("q", 5, Some("keenable")).await.unwrap();
        assert!(hits2.is_empty());
        let captured2 = fake2.captured();
        assert!(
            captured2[0].headers.iter().any(|(k, v)| {
                k.eq_ignore_ascii_case("x-keenable-title") && v == "hermes-agent"
            })
        );
        assert!(
            !captured2[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
            "keyless wire sends no bearer"
        );
    }

    #[tokio::test]
    async fn keenable_http_error_is_status_only() {
        let fake = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 500,
            headers: vec![],
            body: b"vendor-secret-detail".to_vec(),
        }]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "keenable",
                WebProviderEndpoint {
                    base_url: "https://keenable.example.invalid".into(),
                    api_key: Some("alpha12345".into()),
                },
            );
        let err = client.search("q", 5, Some("keenable")).await.unwrap_err();
        let text = err.to_string();
        assert!(text.contains("Keenable search failed: HTTP 500"), "{text}");
        assert!(!text.contains("vendor-secret-detail"), "{text}");
        assert!(!text.contains("alpha12345"), "{text}");
        assert_eq!(fake.captured().len(), 1);
    }

    #[tokio::test]
    async fn malformed_results_are_refused_not_empty() {
        let searxng_fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"nope": []}),
        )]));
        let searxng_client = WebSearchClient::new(searxng_fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "searxng",
                WebProviderEndpoint {
                    base_url: "https://searxng.example.invalid".into(),
                    api_key: None,
                },
            );
        let err = searxng_client
            .search("q", 5, Some("searxng"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("missing results array"), "{err}");

        let keenable_fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": {}}),
        )]));
        let keenable_client = WebSearchClient::new(keenable_fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "keenable",
                WebProviderEndpoint {
                    base_url: "https://keenable.example.invalid".into(),
                    api_key: None,
                },
            );
        let err = keenable_client
            .search("q", 5, Some("keenable"))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("missing results array"), "{err}");
    }

    #[tokio::test]
    async fn firecrawl_v2_accepts_nested_web_rows() {
        let body = serde_json::json!({"success": true, "data": {"web": [
            {"url": "https://a.test/1", "title": "T1", "description": "D1"},
            {"url": "https://a.test/2", "title": "T2", "description": "D2"}
        ]}});
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, body,
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "firecrawl",
                WebProviderEndpoint {
                    base_url: "https://firecrawl.example.invalid".into(),
                    api_key: Some("fc-fake".into()),
                },
            );
        // Keyed Firecrawl autodetects above searxng/brave (upstream ladder).
        assert_eq!(client.default_backend(), "firecrawl");
        let hits = client.search("cats", 5, Some("firecrawl")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "T1");
        assert_eq!(hits[0].description, "D1");
        assert_eq!(hits[0].position, 1, "nested data/web rows are one-based");
        assert_eq!(hits[1].position, 2);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://firecrawl.example.invalid/v2/search"
        );
        assert!(captured[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "fc-fake")
        }));
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["query"], "cats");
                assert_eq!(payload["limit"], 5);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Keyless explicit pin: no Authorization header (upstream
        // `_KeylessFirecrawlClient` never sends one), and a keyed-shape
        // empty web array is an empty success, never an unavailable
        // backend reinterpretation.
        let fake2 = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"success": true, "data": {"web": []}}),
        )]));
        let client2 = WebSearchClient::new(fake2.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "firecrawl",
                WebProviderEndpoint {
                    base_url: "https://firecrawl.example.invalid".into(),
                    api_key: None,
                },
            );
        assert_eq!(
            client2.default_backend(),
            "ddgs",
            "keyless never autodetects"
        );
        let hits2 = client2.search("q", 5, Some("firecrawl")).await.unwrap();
        assert!(hits2.is_empty(), "no web hits stays an empty success");
        let captured2 = fake2.captured();
        assert_eq!(captured2.len(), 1);
        assert!(
            !captured2[0]
                .headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("authorization")),
            "keyless wire sends no bearer"
        );
    }

    #[tokio::test]
    async fn perplexity_direct_and_managed_search_payloads() {
        let body = serde_json::json!({"results": [
            {"title": "T1", "url": "https://a.test/1", "snippet": "S1"},
            {"title": "T2", "url": "https://a.test/2", "snippet": "S2"}
        ]});
        // Direct: PERPLEXITY_API_KEY bearer, max_results clamped to
        // 20, search_context_size low, and no search_type (the fast
        // type is managed-only upstream).
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            body.clone(),
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "perplexity",
                WebProviderEndpoint {
                    base_url: "https://perplexity.example.invalid".into(),
                    api_key: Some("pplx-fake".into()),
                },
            );
        assert_eq!(client.default_backend(), "perplexity");
        let hits = client.search("cats", 99, Some("perplexity")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].description, "S1", "snippet maps to description");
        assert_eq!(hits[1].position, 2);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(captured[0].url, "https://perplexity.example.invalid/search");
        assert!(captured[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "pplx-fake")
        }));
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["query"], "cats");
                assert_eq!(payload["max_results"], 20, "clamped to the 20 cap");
                assert_eq!(payload["search_context_size"], "low");
                assert!(
                    payload.get("search_type").is_none(),
                    "direct payloads carry no search_type: {payload}"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Direct pin without a key: honest missing-key error, zero
        // transport calls, even when a managed gateway is configured
        // (explicit direct selection never falls back).
        let (client2, fake2) = client_with(vec![], None);
        let err = client2
            .search("q", 5, Some("perplexity"))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("PERPLEXITY_API_KEY is not set"),
            "{err}"
        );
        assert!(fake2.captured().is_empty());

        // Managed `nous` pin: Perplexity fast on the derived gateway
        // origin with the Nous bearer and search_type "fast".
        let fake3 = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            body.clone(),
        )]));
        let client3 = WebSearchClient::new(fake3.clone(), None)
            .unwrap()
            .with_nous_web_gateway(providers::NousWebGateway {
                perplexity_origin: "https://perplexity-gateway.example.invalid".into(),
                firecrawl_origin: "https://firecrawl-gateway.example.invalid".into(),
                bearer: "nous-fake".into(),
            });
        let hits3 = client3.search("cats", 5, Some("nous")).await.unwrap();
        assert_eq!(hits3.len(), 2);
        let captured3 = fake3.captured();
        assert_eq!(captured3.len(), 1);
        assert_eq!(
            captured3[0].url,
            "https://perplexity-gateway.example.invalid/search"
        );
        assert!(captured3[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "nous-fake")
        }));
        match &captured3[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["search_type"], "fast", "managed sends fast");
                assert_eq!(payload["max_results"], 5);
                assert_eq!(payload["search_context_size"], "low");
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Managed fallback: a failed fast call is served this call by
        // managed Firecrawl (upstream `_memoized_search` fallback).
        let fake4 = Arc::new(FakeTransport::new(vec![
            HttpResponse {
                status: 500,
                headers: vec![],
                body: b"gateway-secret-detail".to_vec(),
            },
            FakeTransport::json_response(
                200,
                serde_json::json!({"data": {"web": [
                    {"url": "https://a.test/9", "title": "T9", "description": "D9"}
                ]}}),
            ),
        ]));
        let client4 = WebSearchClient::new(fake4.clone(), None)
            .unwrap()
            .with_nous_web_gateway(providers::NousWebGateway {
                perplexity_origin: "https://perplexity-gateway.example.invalid".into(),
                firecrawl_origin: "https://firecrawl-gateway.example.invalid".into(),
                bearer: "nous-fake".into(),
            });
        let hits4 = client4.search("cats", 5, Some("nous")).await.unwrap();
        assert_eq!(hits4.len(), 1);
        assert_eq!(hits4[0].title, "T9");
        let captured4 = fake4.captured();
        assert_eq!(captured4.len(), 2);
        assert_eq!(
            captured4[1].url,
            "https://firecrawl-gateway.example.invalid/v2/search"
        );
        assert!(captured4[1].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("authorization") && v == &format!("Bearer {}", "nous-fake")
        }));

        // Redirects: a 307 surfaces as an error with exactly one
        // request — the bearer is never followed to the redirect host.
        let fake5 = Arc::new(FakeTransport::new(vec![HttpResponse {
            status: 307,
            headers: vec![("location".into(), "https://evil.test/".into())],
            body: vec![],
        }]));
        let client5 = WebSearchClient::new(fake5.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "perplexity",
                WebProviderEndpoint {
                    base_url: "https://perplexity.example.invalid".into(),
                    api_key: Some("pplx-fake".into()),
                },
            );
        let err5 = client5
            .search("q", 5, Some("perplexity"))
            .await
            .unwrap_err();
        assert!(err5.to_string().contains("307"), "{err5}");
        assert_eq!(
            fake5.captured().len(),
            1,
            "no follow-up request carries the bearer to another host"
        );
    }

    #[tokio::test]
    async fn parallel_search_joins_excerpts() {
        let body = serde_json::json!({"results": [
            {"url": "https://a.test/1", "title": "T1", "excerpts": ["first snippet", "second snippet"]},
            {"url": "https://a.test/2", "title": "T2", "excerpts": []}
        ], "search_id": "search_1", "session_id": "sess_1"});
        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200, body,
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "parallel",
                WebProviderEndpoint {
                    base_url: "https://parallel.example.invalid".into(),
                    api_key: Some("par-fake".into()),
                },
            );
        assert_eq!(
            client.default_backend(),
            "parallel",
            "keyed Parallel autodetects in upstream ladder order"
        );
        let hits = client.search("cats", 5, Some("parallel")).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "T1");
        assert_eq!(
            hits[0].description, "first snippet second snippet",
            "excerpts join with one space"
        );
        assert_eq!(hits[0].position, 1);
        assert_eq!(hits[1].description, "");
        assert_eq!(hits[1].position, 2);
        let captured = fake.captured();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].method, "POST");
        assert_eq!(
            captured[0].url,
            "https://parallel.example.invalid/v1beta/search"
        );
        assert!(
            captured[0]
                .headers
                .iter()
                .any(|(k, v)| { k.eq_ignore_ascii_case("x-api-key") && v == "par-fake" })
        );
        assert!(captured[0].headers.iter().any(|(k, v)| {
            k.eq_ignore_ascii_case("parallel-beta") && v == "search-extract-2025-10-10"
        }));
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["search_queries"], serde_json::json!(["cats"]));
                assert_eq!(payload["objective"], "cats");
                assert_eq!(payload["mode"], "agentic");
                assert_eq!(payload["max_results"], 5);
            }
            other => panic!("expected JSON body, got {other:?}"),
        }

        // Missing key: explicit pin is upstream's missing-key error
        // with zero HTTP (the keyless MCP ring is not ported here).
        let (keyless, fake2) = client_with(vec![], None);
        let err = keyless.search("q", 5, Some("parallel")).await.unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid argument: PARALLEL_API_KEY environment variable not set. \
             Get your API key at https://parallel.ai"
        );
        assert!(fake2.captured().is_empty());
    }

    #[tokio::test]
    async fn parallel_search_mode_resolver_and_cap() {
        // Upstream `_resolve_search_mode`: fast/one-shot/agentic
        // survive (trimmed, lowercased); anything else is agentic.
        assert_eq!(resolve_parallel_search_mode(" FAST "), "fast");
        assert_eq!(resolve_parallel_search_mode("one-shot"), "one-shot");
        assert_eq!(resolve_parallel_search_mode("agentic"), "agentic");
        assert_eq!(resolve_parallel_search_mode("bogus"), "agentic");
        assert_eq!(resolve_parallel_search_mode(""), "agentic");

        let fake = Arc::new(FakeTransport::new(vec![FakeTransport::json_response(
            200,
            serde_json::json!({"results": []}),
        )]));
        let client = WebSearchClient::new(fake.clone(), None)
            .unwrap()
            .with_provider_endpoint(
                "parallel",
                WebProviderEndpoint {
                    base_url: "https://parallel.example.invalid".into(),
                    api_key: Some("par-fake".into()),
                },
            )
            .with_parallel_search_mode("fast");
        let hits = client.search("cats", 99, Some("parallel")).await.unwrap();
        assert!(hits.is_empty());
        let captured = fake.captured();
        match &captured[0].body {
            HttpBody::Json(payload) => {
                assert_eq!(payload["mode"], "fast");
                assert_eq!(
                    payload["max_results"], 20,
                    "SEARCH_LIMIT_CAP clamps the request"
                );
            }
            other => panic!("expected JSON body, got {other:?}"),
        }
    }
}
