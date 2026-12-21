//! Trusted Nous Portal account client + Tool Gateway state
//! resolver (upstream `nous_account.py` account fetch and
//! `nous_subscription.py` feature states, restricted to the
//! `portal tools` catalog).
//!
//! Security contract: the Portal API base is trusted and
//! HTTPS-only (anything else fails closed); the bearer token
//! is attached only to same-origin requests; cross-origin
//! redirects are refused, never followed. The client sets no
//! proxy: a credentialed single-origin fetch must not transit
//! a middlebox. Bodies are capped; account JSON parses
//! fail-closed (only literal `true` counts).
//!
//! Native-routing honesty (the F12a If clause): a row reports
//! `via Nous` only when Rust natively routes that feature's
//! managed leg. Today no catalog feature has a native managed
//! consumer (evidence pointers at
//! [`native_managed_route`]), so entitled accounts resolve to
//! `not configured` rows whose entitlement proof still shows
//! the account truth — never a working route inferred from a
//! subscription flag.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use serde_json::Value;

/// Default trusted Portal API base (upstream `DEFAULT_PORTAL_URL`).
pub(crate) const DEFAULT_PORTAL_BASE_URL: &str = "https://portal.nousresearch.com";

/// Account endpoint below the base (upstream `_fetch_nous_account_info`).
const ACCOUNT_PATH: &str = "/api/oauth/account";

/// Per-request timeout, in seconds (upstream `timeout=8`).
const FETCH_TIMEOUT_SECS: u64 = 8;

/// Same-origin redirect hops followed before refusing.
const MAX_REDIRECTS: usize = 5;

/// Account bodies are small JSON; cap the read.
const MAX_BODY_BYTES: usize = 1_048_576;

// ---- stored credential ----------------------------------------------------

/// Stored Nous credential for one profile home. Never printed:
/// only presence is reported; values leave only in the
/// Authorization header to the base origin.
pub(crate) struct NousCredential {
    pub(crate) access_token: String,
    pub(crate) portal_base_url: String,
}

/// Read `providers.nous` from `<home>/auth.json`: the access
/// token plus the stored base URL (default when unset).
/// `None` when no usable token is stored.
pub(crate) fn nous_credential_at(home: &Path) -> Option<NousCredential> {
    let text = std::fs::read_to_string(home.join("auth.json")).ok()?;
    let doc: Value = serde_json::from_str(&text).ok()?;
    let state = doc.get("providers")?.get("nous")?;
    let access_token = state
        .get("access_token")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_owned();
    let portal_base_url = state
        .get("portal_base_url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_PORTAL_BASE_URL)
        .to_owned();
    Some(NousCredential {
        access_token,
        portal_base_url,
    })
}

// ---- account state --------------------------------------------------------

/// Parsed Portal account response (upstream
/// `NousPortalAccountInfo`, restricted to the fields Tool
/// Gateway routing needs). Parses fail-closed: only a literal
/// `true` counts for paid access, pool enablement, and each
/// coverage entry. Carries no secret (booleans only), so
/// `Debug` is safe — unlike [`PortalClient`].
#[derive(Clone, Debug)]
pub(crate) struct PortalAccountState {
    pub(crate) logged_in: bool,
    pub(crate) paid_access: bool,
    pub(crate) tool_access_enabled: bool,
    pub(crate) tool_coverage: BTreeMap<String, bool>,
}

impl PortalAccountState {
    /// Signed-out state: no credential, or a refused one.
    pub(crate) fn signed_out() -> Self {
        Self {
            logged_in: false,
            paid_access: false,
            tool_access_enabled: false,
            tool_coverage: BTreeMap::new(),
        }
    }

    /// Paid users are entitled everywhere; pool users only
    /// where `coverage[category]` is literally true (upstream
    /// `tool_gateway_entitled_for`).
    pub(crate) fn tool_gateway_entitled_for(&self, category: &str) -> bool {
        self.paid_access
            || (self.tool_access_enabled && self.tool_coverage.get(category).is_some_and(|v| *v))
    }

    /// Parse an `/api/oauth/account` payload. Constructing this
    /// type means the fetch accepted the credential, so
    /// `logged_in` is always true here.
    pub(crate) fn from_payload(payload: &Value) -> Self {
        let paid_access = payload
            .get("paid_service_access")
            .and_then(Value::as_object)
            .map(|access| {
                // `allowed` wins when present (even when
                // non-boolean, which reads as false); else
                // `paid_access`. A bare boolean is not the
                // documented object: closed.
                if access.contains_key("allowed") {
                    access
                        .get("allowed")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                } else {
                    access
                        .get("paid_access")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                }
            })
            .unwrap_or(false);
        let (tool_access_enabled, tool_coverage) = payload
            .get("tool_access")
            .and_then(Value::as_object)
            .map(|tool_access| {
                let enabled = tool_access
                    .get("enabled")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let coverage = tool_access
                    .get("coverage")
                    .and_then(Value::as_object)
                    .map(|map| {
                        map.iter()
                            .map(|(k, v)| (k.clone(), v.as_bool().unwrap_or(false)))
                            .collect()
                    })
                    .unwrap_or_default();
                (enabled, coverage)
            })
            .unwrap_or((false, BTreeMap::new()));
        Self {
            logged_in: true,
            paid_access,
            tool_access_enabled,
            tool_coverage,
        }
    }
}

// ---- trusted client -------------------------------------------------------

/// Trusted Portal API client: one base origin, one bearer
/// token. Redirects are followed manually and only within the
/// base origin, so the token structurally cannot leak
/// cross-origin. No proxy is configured: a credentialed
/// single-origin fetch must not transit a middlebox. TLS uses
/// the bundled roots (a custom CA is a known gap, failing
/// closed — never bypassed). No `Debug`: the token must never
/// print.
pub(crate) struct PortalClient {
    base_url: String,
    origin: (String, String, u16),
    token: String,
    allow_http: bool,
    http: reqwest::Client,
}

impl PortalClient {
    /// Build against a trusted base: must parse and be HTTPS —
    /// anything else fails closed before any network.
    pub(crate) fn new(portal_base_url: &str, access_token: &str) -> Result<Self, String> {
        Self::build(portal_base_url, access_token, false)
    }

    /// Loopback-test constructor: plain HTTP allowed so the
    /// redirect policy runs against local servers. Production
    /// always goes through [`PortalClient::new`].
    #[cfg(test)]
    pub(crate) fn new_allow_http(
        portal_base_url: &str,
        access_token: &str,
    ) -> Result<Self, String> {
        Self::build(portal_base_url, access_token, true)
    }

    fn build(portal_base_url: &str, access_token: &str, allow_http: bool) -> Result<Self, String> {
        let base = portal_base_url.trim().trim_end_matches('/');
        let url = reqwest::Url::parse(base)
            .map_err(|e| format!("portal base URL does not parse: {e}"))?;
        if url.scheme() != "https" && !(allow_http && url.scheme() == "http") {
            return Err(format!("portal base URL must be https: {base:?}"));
        }
        let host = url.host_str().unwrap_or_default().to_owned();
        if host.is_empty() {
            return Err(format!("portal base URL has no host: {base:?}"));
        }
        if access_token.trim().is_empty() {
            return Err("portal credential has no access token".to_owned());
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(FETCH_TIMEOUT_SECS))
            .redirect(reqwest::redirect::Policy::none())
            .https_only(!allow_http)
            .no_proxy()
            .build()
            .map_err(|e| format!("portal client failed to build: {e}"))?;
        Ok(Self {
            base_url: base.to_owned(),
            origin: (
                url.scheme().to_owned(),
                host,
                url.port_or_known_default().unwrap_or(443),
            ),
            token: access_token.to_owned(),
            allow_http,
            http,
        })
    }

    /// GET the parsed account response. A refused credential
    /// (401/403) reads as signed-out — the remedy is signing in
    /// again; anything else failing is a resolution error.
    pub(crate) async fn account(&self) -> Result<PortalAccountState, String> {
        match self.get_json(ACCOUNT_PATH).await? {
            Some(payload) => Ok(PortalAccountState::from_payload(&payload)),
            None => Ok(PortalAccountState::signed_out()),
        }
    }

    /// Credentialed GET below the base with the origin-pinned
    /// redirect policy. `Ok(None)` is a refused credential.
    async fn get_json(&self, path: &str) -> Result<Option<Value>, String> {
        let mut current = format!("{}{}", self.base_url, path);
        for _ in 0..=MAX_REDIRECTS {
            let mut resp = self
                .http
                .get(&current)
                .header(reqwest::header::ACCEPT, "application/json")
                .header(
                    reqwest::header::AUTHORIZATION,
                    format!("Bearer {}", self.token),
                )
                .send()
                .await
                .map_err(|e| format!("portal request failed: {e}"))?;
            let status = resp.status();
            if status.is_redirection() {
                let location = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned)
                    .ok_or_else(|| "portal redirect without a Location header".to_owned())?;
                current = self.follow_redirect(&current, &location)?;
                continue;
            }
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                return Ok(None);
            }
            if !status.is_success() {
                return Err(format!("portal request failed: HTTP {status}"));
            }
            let mut body: Vec<u8> = Vec::new();
            while body.len() <= MAX_BODY_BYTES {
                match resp.chunk().await {
                    Ok(Some(chunk)) => body.extend_from_slice(&chunk),
                    Ok(None) => break,
                    Err(e) => return Err(format!("portal request failed: {e}")),
                }
            }
            body.truncate(MAX_BODY_BYTES);
            let payload: Value = serde_json::from_slice(&body)
                .map_err(|e| format!("portal account response is not JSON: {e}"))?;
            return Ok(Some(payload));
        }
        Err(format!(
            "portal request refused: more than {MAX_REDIRECTS} redirects"
        ))
    }

    /// Pure redirect policy: resolve `location` against the
    /// current URL, then require the base origin (scheme, host,
    /// port) and HTTPS (plain HTTP only under the loopback-test
    /// constructor). Anything else refuses before contact.
    fn follow_redirect(&self, current: &str, location: &str) -> Result<String, String> {
        let next = reqwest::Url::parse(current)
            .and_then(|base| base.join(location))
            .map_err(|e| format!("portal redirect does not parse: {e}"))?;
        if next.scheme() != "https" && !(self.allow_http && next.scheme() == "http") {
            return Err("portal redirect refused: not https".to_owned());
        }
        let origin = (
            next.scheme().to_owned(),
            next.host_str().unwrap_or_default().to_owned(),
            next.port_or_known_default().unwrap_or(443),
        );
        if origin != self.origin {
            return Err("portal redirect refused: cross-origin".to_owned());
        }
        Ok(next.to_string())
    }
}

// ---- tool state -----------------------------------------------------------

/// One `portal tools` catalog entry (upstream `_CATALOG` plus
/// the resolution inputs each key needs).
pub(crate) struct PortalCatalogEntry {
    pub(crate) key: &'static str,
    pub(crate) label: &'static str,
    pub(crate) partner: &'static str,
    /// `platform_toolsets` key (`terminal` for modal, mirroring
    /// the upstream toolset check).
    pub(crate) toolset: &'static str,
    /// Config section + selection field (`browser` uses
    /// `cloud_provider`).
    pub(crate) section: &'static str,
    pub(crate) field: &'static str,
    /// Free-pool coverage category (upstream
    /// `TOOL_COVERAGE_CATEGORIES`).
    pub(crate) coverage: &'static str,
}

/// Static catalog in upstream `_CATALOG` order.
pub(crate) const PORTAL_TOOL_CATALOG: &[PortalCatalogEntry] = &[
    PortalCatalogEntry {
        key: "web",
        label: "Web search & extract",
        partner: "Nous-managed",
        toolset: "web",
        section: "web",
        field: "backend",
        coverage: "firecrawl",
    },
    PortalCatalogEntry {
        key: "image_gen",
        label: "Image generation",
        partner: "FAL",
        toolset: "image_gen",
        section: "image_gen",
        field: "provider",
        coverage: "fal",
    },
    PortalCatalogEntry {
        key: "tts",
        label: "Text-to-speech",
        partner: "OpenAI TTS",
        toolset: "tts",
        section: "tts",
        field: "provider",
        coverage: "openai-audio",
    },
    PortalCatalogEntry {
        key: "browser",
        label: "Browser automation",
        partner: "Browser Use",
        toolset: "browser",
        section: "browser",
        field: "cloud_provider",
        coverage: "browser-use",
    },
    PortalCatalogEntry {
        key: "modal",
        label: "Cloud terminal",
        partner: "Modal",
        toolset: "terminal",
        section: "terminal",
        field: "backend",
        coverage: "modal",
    },
];

/// Tool availability (upstream `NousFeatureState.available`):
/// routable through some native path if enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PortalToolAvailability {
    Available,
    Unavailable,
}

/// Routing in upstream `_feature_state` precedence: managed,
/// then active-direct, then disabled, then not configured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PortalToolRouting {
    ViaNous,
    Direct(String),
    Disabled,
    NotConfigured,
}

/// One resolved catalog row: availability, routing, and the
/// entitlement evidence behind them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PortalToolRow {
    pub(crate) availability: PortalToolAvailability,
    pub(crate) routing: PortalToolRouting,
    pub(crate) entitlement: String,
}

/// Resolved Tool Gateway state for one profile: auth presence
/// plus one row per catalog key (a missing key renders
/// `unknown`, mirroring upstream's `features.get(key)`).
pub(crate) struct PortalToolState {
    pub(crate) nous_auth_present: bool,
    pub(crate) tools: BTreeMap<String, PortalToolRow>,
}

/// Whether Rust natively routes `key`'s managed (via-Nous)
/// leg. All false today — the managed gateway legs are not
/// wired into this build, so an entitled account must never
/// render a working via-Nous route. Flip a key to true only
/// when its managed leg lands, with the new evidence pointer.
fn native_managed_route(key: &str) -> bool {
    // Evidence (all negative today):
    // - image_gen: `UNSUPPORTED_IMAGE_PROVIDERS` contains
    //   "nous" (hermes-tools image_generate.rs).
    // - web/tts/browser/modal: no "nous" selection handling in
    //   hermes-tools web_search.rs, speech_text.rs,
    //   browser_exec.rs, terminal.rs.
    let _ = key;
    false
}

/// Whether Rust natively routes `key`'s direct (own
/// credentials) leg. Browser cloud legs and Modal have no
/// Rust consumer (browser_exec.rs is local-only with no cloud
/// credential reads; terminal.rs has no modal backend); the
/// rest dispatch to vendors.
fn native_direct_route(key: &str) -> bool {
    matches!(key, "web" | "image_gen" | "tts")
}

/// `platform_toolsets.cli` membership (upstream
/// `toolset_enabled`, cli platform): an explicit list gates on
/// membership (`all` opens every toolset); no list means the
/// default set, which enables all five catalog toolsets.
fn toolset_enabled(doc: &Value, toolset: &str) -> bool {
    match doc
        .get("platform_toolsets")
        .and_then(|p| p.get("cli"))
        .and_then(Value::as_array)
    {
        Some(list) => list
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s == "all" || s == toolset)),
        None => true,
    }
}

/// Stored provider selection (upstream `_selected_provider`
/// semantics): `"nous"` for the managed pick (stored `nous`
/// or legacy `use_gateway: true`), a vendor name for BYOK,
/// `None` when never configured.
fn selected_provider(section: &Value, field: &str) -> Option<String> {
    let section = section.as_object()?;
    if section
        .get("use_gateway")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Some("nous".to_owned());
    }
    section
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
}

/// Direct-credential presence for one key and stored
/// selection. A stored vendor selection pins the check to
/// that vendor's key; an unselected key autodetects across
/// its vendors. Managed (`nous`) selections never count here
/// — the caller suppresses them.
fn direct_credentials(key: &str, selection: Option<&str>, env_has: &dyn Fn(&str) -> bool) -> bool {
    let any = |names: &[&str]| names.iter().any(|name| env_has(name));
    match key {
        "web" => match selection {
            Some("exa") => env_has("EXA_API_KEY"),
            Some("parallel") => env_has("PARALLEL_API_KEY"),
            Some("tavily") => env_has("TAVILY_API_KEY"),
            Some("perplexity") => env_has("PERPLEXITY_API_KEY"),
            Some("firecrawl") => env_has("FIRECRAWL_API_KEY") || env_has("FIRECRAWL_API_URL"),
            Some("searxng") => env_has("SEARXNG_URL"),
            // Unselected autodetect: any vendor key. (Upstream
            // also counts a keyless Tavily pick; this build has
            // no verified keyless path, so selection alone is
            // never enough.)
            _ => any(&[
                "EXA_API_KEY",
                "PARALLEL_API_KEY",
                "TAVILY_API_KEY",
                "PERPLEXITY_API_KEY",
                "FIRECRAWL_API_KEY",
                "FIRECRAWL_API_URL",
                "SEARXNG_URL",
            ]),
        },
        // Vendor key map mirrors hermes-tools
        // image_generate.rs `key_env_for`; the default backend
        // is FAL. Anything else (xai, codex, typos) has no
        // native consumer.
        "image_gen" => match selection {
            None | Some("fal") => env_has("FAL_KEY"),
            Some("deepinfra") => env_has("DEEPINFRA_API_KEY"),
            Some("openai") => env_has("OPENAI_API_KEY"),
            Some("meta-ai") => env_has("META_MODEL_API_KEY"),
            Some("krea") => env_has("KREA_API_KEY"),
            Some("openrouter") => env_has("OPENROUTER_API_KEY"),
            Some(_) => false,
        },
        "tts" => {
            let audio_key = env_has("VOICE_TOOLS_OPENAI_KEY") || env_has("OPENAI_API_KEY");
            match selection {
                None => audio_key || env_has("ELEVENLABS_API_KEY") || env_has("MISTRAL_API_KEY"),
                Some("openai") => audio_key,
                Some("elevenlabs") => env_has("ELEVENLABS_API_KEY"),
                Some("mistral") => env_has("MISTRAL_API_KEY"),
                Some("xai") => env_has("XAI_API_KEY"),
                // No native keyless path (edge/neutts are not
                // wired here); unknown vendors need the audio key.
                Some(_) => audio_key,
            }
        }
        "browser" => any(&["BROWSER_USE_API_KEY", "BROWSERBASE_API_KEY"]),
        "modal" => env_has("MODAL_TOKEN_ID") && env_has("MODAL_TOKEN_SECRET"),
        _ => false,
    }
}

/// Direct-route display label (upstream `_provider_label`
/// subsets that can render today).
fn direct_label(key: &str, selection: Option<&str>) -> String {
    match (key, selection) {
        ("image_gen", None | Some("fal")) => "FAL".to_owned(),
        ("tts", None) => "active".to_owned(),
        ("tts", Some(vendor)) => match vendor {
            "openai" => "OpenAI TTS",
            "elevenlabs" => "ElevenLabs",
            "edge" => "Edge TTS",
            "xai" => "xAI TTS",
            "mistral" => "Mistral Voxtral TTS",
            "neutts" => "NeuTTS",
            other => other,
        }
        .to_owned(),
        (_, Some(vendor)) => vendor.to_owned(),
        (_, None) => "active".to_owned(),
    }
}

/// "paid access" for paid accounts, else the covering pool.
fn entitlement_proof(account: &PortalAccountState, coverage: &str) -> String {
    if account.paid_access {
        "paid access".to_owned()
    } else {
        format!("tool pool ({coverage})")
    }
}

/// Resolve the Tool Gateway state for one profile (pure and
/// fakeable: `doc` is the profile config, `account` the Portal
/// account response, `gateway_ready` token presence,
/// `env_has` direct-credential presence).
pub(crate) fn resolve_portal_tool_state(
    doc: &Value,
    account: &PortalAccountState,
    gateway_ready: bool,
    env_has: &dyn Fn(&str) -> bool,
) -> PortalToolState {
    let mut tools = BTreeMap::new();
    for entry in PORTAL_TOOL_CATALOG {
        let section = doc.get(entry.section).cloned().unwrap_or(Value::Null);
        let selection = selected_provider(&section, entry.field);
        let managed_selected = selection.as_deref() == Some("nous");
        let enabled = toolset_enabled(doc, entry.toolset);
        let entitled = account.tool_gateway_entitled_for(entry.coverage);
        // A managed selection suppresses direct credentials:
        // the runtime routes managed or errors, never falls
        // back (image_gen parity).
        let direct =
            !managed_selected && direct_credentials(entry.key, selection.as_deref(), env_has);
        let direct_ready = direct && native_direct_route(entry.key);
        let managed_ready = entitled
            && gateway_ready
            && native_managed_route(entry.key)
            && (selection.is_none() || managed_selected);
        let availability = if direct_ready || managed_ready {
            PortalToolAvailability::Available
        } else {
            PortalToolAvailability::Unavailable
        };
        let routing = if enabled && managed_ready {
            PortalToolRouting::ViaNous
        } else if enabled && direct_ready {
            PortalToolRouting::Direct(direct_label(entry.key, selection.as_deref()))
        } else if !enabled {
            PortalToolRouting::Disabled
        } else {
            PortalToolRouting::NotConfigured
        };
        let entitlement = if matches!(routing, PortalToolRouting::ViaNous) {
            entitlement_proof(account, entry.coverage)
        } else if matches!(routing, PortalToolRouting::Direct(_)) {
            "direct credentials".to_owned()
        } else if entitled {
            entitlement_proof(account, entry.coverage)
        } else if direct {
            "direct credentials".to_owned()
        } else if account.logged_in {
            "signed in, no entitlement".to_owned()
        } else {
            "signed out".to_owned()
        };
        tools.insert(
            entry.key.to_owned(),
            PortalToolRow {
                availability,
                routing,
                entitlement,
            },
        );
    }
    PortalToolState {
        nous_auth_present: account.logged_in,
        tools,
    }
}

/// Process-environment credential presence (non-empty after trim).
fn process_env_has(name: &str) -> bool {
    std::env::var(name)
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

/// Resolve the Tool Gateway state for one profile home: stored
/// credential, Portal account fetch, then the pure resolver.
/// No credential means signed-out with no network at all; any
/// fetch failure is a resolution error.
pub(crate) fn portal_tool_state_for_home(
    home: &Path,
    doc: &Value,
) -> Result<PortalToolState, String> {
    let Some(cred) = nous_credential_at(home) else {
        return Ok(resolve_portal_tool_state(
            doc,
            &PortalAccountState::signed_out(),
            false,
            &process_env_has,
        ));
    };
    let client = PortalClient::new(&cred.portal_base_url, &cred.access_token)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("portal tools cannot start runtime: {e}"))?;
    let account = runtime.block_on(client.account())?;
    Ok(resolve_portal_tool_state(
        doc,
        &account,
        true,
        &process_env_has,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    // ---- account state -----------------------------------------------------

    #[test]
    fn portal_account_signed_out_has_no_entitlement() {
        let state = PortalAccountState::signed_out();
        assert!(!state.logged_in);
        assert!(!state.tool_gateway_entitled_for("fal"));
    }

    #[test]
    fn portal_account_payload_parses_fail_closed() {
        // Paid access: `allowed` wins over `paid_access`, and
        // only a literal `true` counts.
        let paid = PortalAccountState::from_payload(
            &serde_json::json!({"paid_service_access": {"allowed": true}}),
        );
        assert!(paid.logged_in);
        assert!(paid.tool_gateway_entitled_for("fal-video"));

        let refused = PortalAccountState::from_payload(
            &serde_json::json!({"paid_service_access": {"allowed": false, "paid_access": true}}),
        );
        assert!(!refused.tool_gateway_entitled_for("fal"));

        // A bare boolean is not the documented object: closed.
        let bare = PortalAccountState::from_payload(&serde_json::json!({
            "paid_service_access": true
        }));
        assert!(!bare.tool_gateway_entitled_for("fal"));

        // Tool pool: `enabled` and each coverage entry need a
        // literal `true`; truthy wire values stay closed.
        let pool = PortalAccountState::from_payload(
            &serde_json::json!({"tool_access": {"enabled": true, "coverage": {"fal": true, "fal-video": 1}}}),
        );
        assert!(pool.tool_gateway_entitled_for("fal"));
        assert!(!pool.tool_gateway_entitled_for("fal-video"));
        assert!(!pool.tool_gateway_entitled_for("modal"));

        let truthy_payload = serde_json::json!({
            "tool_access": {"enabled": "true", "coverage": {"fal": "yes"}}
        });
        let truthy = PortalAccountState::from_payload(&truthy_payload);
        assert!(!truthy.tool_gateway_entitled_for("fal"));

        // Non-object `tool_access` / `paid_service_access`:
        // closed, never a crash.
        let odd = PortalAccountState::from_payload(
            &serde_json::json!({"tool_access": [true], "paid_service_access": "yes"}),
        );
        assert!(!odd.tool_gateway_entitled_for("fal"));
    }

    // ---- client policy -----------------------------------------------------

    #[test]
    fn portal_client_rejects_non_https_base() {
        assert!(PortalClient::new(DEFAULT_PORTAL_BASE_URL, "tok").is_ok());
        assert!(PortalClient::new("http://portal.nousresearch.com", "tok").is_err());
        assert!(PortalClient::new("not a url", "tok").is_err());
        assert!(PortalClient::new("ftp://portal.nousresearch.com", "tok").is_err());
    }

    #[test]
    fn portal_redirect_policy_pins_origin() {
        let client = PortalClient::new("https://portal.example.com/prefix", "tok").expect("client");
        // Same origin (sub-paths, queries) follows.
        assert_eq!(
            client
                .follow_redirect("https://portal.example.com/a", "/b?x=1")
                .expect("same origin"),
            "https://portal.example.com/b?x=1"
        );
        // Cross-origin host, port, and scheme downgrade refuse.
        assert!(
            client
                .follow_redirect("https://portal.example.com/a", "https://evil.example.com/b")
                .is_err()
        );
        assert!(
            client
                .follow_redirect(
                    "https://portal.example.com/a",
                    "https://portal.example.com:8443/b"
                )
                .is_err()
        );
        assert!(
            client
                .follow_redirect(
                    "https://portal.example.com/a",
                    "http://portal.example.com/b"
                )
                .is_err()
        );
    }

    /// Minimal std-only HTTP server for the redirect tests (no
    /// `tokio::net` in this crate): records (path, authorization
    /// header) per hit and answers from a scripted responder.
    /// Recorded loopback hits: (path, authorization header).
    type SeenHits = std::sync::Arc<std::sync::Mutex<Vec<(String, Option<String>)>>>;

    struct LoopbackServer {
        addr: std::net::SocketAddr,
        seen: SeenHits,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl LoopbackServer {
        fn start(
            respond: impl Fn(&str) -> String + Send + 'static,
            max_hits: usize,
            idle: std::time::Duration,
        ) -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            let addr = listener.local_addr().expect("addr");
            listener.set_nonblocking(true).expect("nonblocking");
            let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let seen_thread = seen.clone();
            let handle = std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + idle;
                let mut hits = 0;
                while hits < max_hits && std::time::Instant::now() < deadline {
                    let (mut stream, _) = match listener.accept() {
                        Ok(accepted) => accepted,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(10));
                            continue;
                        }
                        Err(_) => break,
                    };
                    hits += 1;
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .expect("timeout");
                    let mut head = Vec::new();
                    let mut buf = vec![0u8; 4096];
                    loop {
                        match stream.read(&mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                head.extend_from_slice(&buf[..n]);
                                if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() > 16384 {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let head = String::from_utf8_lossy(&head).into_owned();
                    let mut lines = head.lines();
                    let path = lines
                        .next()
                        .unwrap_or("")
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("")
                        .to_owned();
                    let auth = lines
                        .filter_map(|line| {
                            line.strip_prefix("Authorization:")
                                .or_else(|| line.strip_prefix("authorization:"))
                        })
                        .map(|value| value.trim().to_owned())
                        .next();
                    seen_thread.lock().expect("seen").push((path.clone(), auth));
                    let _ = stream.write_all(respond(&path).as_bytes());
                    let _ = stream.flush();
                }
            });
            Self {
                addr,
                seen,
                handle: Some(handle),
            }
        }
    }

    impl Drop for LoopbackServer {
        fn drop(&mut self) {
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[tokio::test]
    async fn portal_client_follows_same_origin_redirect_with_auth() {
        let calls = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let server = LoopbackServer::start(
            move |_| {
                let mut n = calls.lock().expect("calls");
                *n += 1;
                if *n == 1 {
                    "HTTP/1.1 302 Found\r\nLocation: /api/oauth/account?retry=1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_owned()
                } else {
                    let body = r#"{"paid_service_access":{"allowed":true}}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                }
            },
            2,
            std::time::Duration::from_secs(10),
        );
        let client =
            PortalClient::new_allow_http(&format!("http://{}", server.addr), "tok-loopback")
                .expect("loopback client");
        let state = client.account().await.expect("account");
        assert!(state.logged_in);
        assert!(state.tool_gateway_entitled_for("fal"));
        let seen = server.seen.lock().expect("seen").clone();
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert!(seen[0].0.starts_with("/api/oauth/account"), "{seen:?}");
        assert_eq!(seen[1].0, "/api/oauth/account?retry=1", "{seen:?}");
        for (_, auth) in &seen {
            assert_eq!(auth.as_deref(), Some("Bearer tok-loopback"), "{seen:?}");
        }
    }

    #[tokio::test]
    async fn portal_client_refuses_cross_origin_redirect() {
        let target = LoopbackServer::start(
            |_| {
                let body = r#"{"paid_service_access":{"allowed":true}}"#;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
            4,
            std::time::Duration::from_secs(2),
        );
        let target_url = format!("http://{}/api/oauth/account", target.addr);
        let server = LoopbackServer::start(
            move |_| {
                format!(
                    "HTTP/1.1 302 Found\r\nLocation: {target_url}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
            },
            1,
            std::time::Duration::from_secs(10),
        );
        let client =
            PortalClient::new_allow_http(&format!("http://{}", server.addr), "tok-loopback")
                .expect("loopback client");
        let err = client
            .account()
            .await
            .expect_err("cross-origin must refuse");
        assert!(err.contains("cross-origin"), "{err}");
        // The foreign origin was never contacted: no token leak.
        assert!(
            target.seen.lock().expect("seen").is_empty(),
            "cross-origin target was hit"
        );
    }

    // ---- resolver ----------------------------------------------------------

    fn env_with<'s>(vars: &'s [(&str, &str)]) -> impl for<'a> Fn(&'a str) -> bool + 's {
        move |name| vars.iter().any(|(k, v)| *k == name && !v.trim().is_empty())
    }

    #[test]
    fn portal_resolve_direct_and_disabled_rows() {
        let doc = serde_json::json!({
            "platform_toolsets": {"cli": ["web", "image_gen", "tts"]},
            "web": {"backend": "tavily"},
        });
        let account = PortalAccountState::signed_out();
        let state =
            resolve_portal_tool_state(&doc, &account, false, &env_with(&[("TAVILY_API_KEY", "x")]));
        assert!(!state.nous_auth_present);
        let web = state.tools.get("web").expect("web row");
        assert_eq!(web.availability, PortalToolAvailability::Available);
        assert_eq!(web.routing, PortalToolRouting::Direct("tavily".to_owned()));
        assert_eq!(web.entitlement, "direct credentials");
        // `browser` and `terminal` (modal's toolset) are absent
        // from the configured set: disabled, not unknown.
        let browser = state.tools.get("browser").expect("browser row");
        assert_eq!(browser.routing, PortalToolRouting::Disabled);
        let modal = state.tools.get("modal").expect("modal row");
        assert_eq!(modal.routing, PortalToolRouting::Disabled);
        // No FAL key, no account: not configured, signed out.
        let image = state.tools.get("image_gen").expect("image row");
        assert_eq!(image.routing, PortalToolRouting::NotConfigured);
        assert_eq!(image.availability, PortalToolAvailability::Unavailable);
        assert_eq!(image.entitlement, "signed out");
    }

    #[test]
    fn portal_resolve_entitled_but_unwired_stays_not_configured() {
        // The If clause: a paid account with a `nous`
        // selection must NOT render a working via-Nous route
        // while Rust has no native managed consumer. The row
        // stays not-configured/unavailable; only the
        // entitlement proof shows the account truth.
        let doc = serde_json::json!({"web": {"backend": "nous"}});
        let account = PortalAccountState::from_payload(
            &serde_json::json!({"paid_service_access": {"allowed": true}}),
        );
        let state = resolve_portal_tool_state(&doc, &account, true, &env_with(&[]));
        assert!(state.nous_auth_present);
        let web = state.tools.get("web").expect("web row");
        assert_eq!(web.routing, PortalToolRouting::NotConfigured);
        assert_eq!(web.availability, PortalToolAvailability::Unavailable);
        assert_eq!(web.entitlement, "paid access");
    }

    #[test]
    fn portal_resolve_pool_coverage_is_per_category() {
        let doc = serde_json::json!({});
        let account = PortalAccountState::from_payload(
            &serde_json::json!({"tool_access": {"enabled": true, "coverage": {"fal": true}}}),
        );
        let state = resolve_portal_tool_state(&doc, &account, true, &env_with(&[]));
        let image = state.tools.get("image_gen").expect("image row");
        assert_eq!(image.entitlement, "tool pool (fal)");
        let web = state.tools.get("web").expect("web row");
        assert_eq!(web.entitlement, "signed in, no entitlement");
    }

    #[test]
    fn portal_state_for_home_signed_out_needs_no_network() {
        let dir = tempfile::TempDir::new().expect("home");
        let doc = serde_json::json!({});
        // No auth.json: signed-out state with no fetch at all.
        let state = portal_tool_state_for_home(dir.path(), &doc).expect("signed out");
        assert!(!state.nous_auth_present);
        assert_eq!(state.tools.len(), 5);
    }

    #[test]
    fn portal_state_for_home_resolution_failure_is_err() {
        let dir = tempfile::TempDir::new().expect("home");
        // Unroutable base (loopback discard port): the fetch
        // fails fast without leaving the machine.
        std::fs::write(
            dir.path().join("auth.json"),
            r#"{"providers":{"nous":{"access_token":"tok-dead","portal_base_url":"https://127.0.0.1:9"}}}"#,
        )
        .expect("seed auth");
        let doc = serde_json::json!({});
        assert!(portal_tool_state_for_home(dir.path(), &doc).is_err());
    }
}
