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

/// Origin-pinned HTTP core shared by the Portal and
/// connector-gateway clients: one base origin, one optional
/// bearer credential. Redirects are followed manually and only
/// within the base origin, so a token structurally cannot leak
/// cross-origin. No proxy is configured: a credentialed
/// single-origin fetch must not transit a middlebox. TLS uses
/// the bundled roots (a custom CA is a known gap, failing
/// closed — never bypassed). No `Debug`: the token must never
/// print.
struct OriginClient {
    base_url: String,
    origin: (String, String, u16),
    token: Option<String>,
    allow_http: bool,
    http: reqwest::Client,
}

impl OriginClient {
    /// Build against a base origin: must parse with a host.
    /// `https_only` fails closed on any other scheme; callers
    /// that take an explicit operator-configured origin may
    /// allow plain HTTP for it.
    fn new(
        base_url: &str,
        token: Option<&str>,
        https_only: bool,
        service: &str,
    ) -> Result<Self, String> {
        let base = base_url.trim().trim_end_matches('/');
        let url = reqwest::Url::parse(base)
            .map_err(|e| format!("{service} base URL does not parse: {e}"))?;
        if url.scheme() != "https" && (https_only || url.scheme() != "http") {
            return Err(format!("{service} base URL must be https: {base:?}"));
        }
        let host = url.host_str().unwrap_or_default().to_owned();
        if host.is_empty() {
            return Err(format!("{service} base URL has no host: {base:?}"));
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(FETCH_TIMEOUT_SECS))
            .redirect(reqwest::redirect::Policy::none())
            .https_only(https_only)
            .no_proxy()
            .build()
            .map_err(|e| format!("{service} client failed to build: {e}"))?;
        Ok(Self {
            base_url: base.to_owned(),
            origin: (
                url.scheme().to_owned(),
                host,
                url.port_or_known_default().unwrap_or(443),
            ),
            token: token.map(str::to_owned),
            allow_http: !https_only,
            http,
        })
    }

    /// Pure redirect policy: resolve `location` against the
    /// current URL, then require the base origin (scheme, host,
    /// port) and HTTPS (plain HTTP only when the constructor
    /// allowed it). Anything else refuses before contact.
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

    /// One request below the base with the origin-pinned
    /// redirect policy and a per-request timeout. `authed`
    /// without a token fails closed before any network. The
    /// body parses as JSON (empty reads as null); callers map
    /// statuses onto their own error types.
    async fn request_json(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        authed: bool,
        timeout: Duration,
    ) -> Result<(reqwest::StatusCode, Value), String> {
        let token = if authed {
            Some(
                self.token
                    .as_deref()
                    .filter(|t| !t.trim().is_empty())
                    .ok_or_else(|| "portal request needs a credential".to_owned())?,
            )
        } else {
            None
        };
        let mut current = format!("{}{}", self.base_url, path);
        for _ in 0..=MAX_REDIRECTS {
            let mut request = self
                .http
                .request(method.clone(), &current)
                .timeout(timeout)
                .header(reqwest::header::ACCEPT, "application/json");
            if let Some(token) = token {
                request = request.header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"));
            }
            if let Some(body) = body {
                request = request.json(body);
            }
            let mut resp = request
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
            let mut raw: Vec<u8> = Vec::new();
            while raw.len() <= MAX_BODY_BYTES {
                match resp.chunk().await {
                    Ok(Some(chunk)) => raw.extend_from_slice(&chunk),
                    Ok(None) => break,
                    Err(e) => return Err(format!("portal request failed: {e}")),
                }
            }
            raw.truncate(MAX_BODY_BYTES);
            if raw.is_empty() {
                return Ok((status, Value::Null));
            }
            let payload: Value = serde_json::from_slice(&raw)
                .map_err(|e| format!("portal response is not JSON: {e}"))?;
            return Ok((status, payload));
        }
        Err(format!(
            "portal request refused: more than {MAX_REDIRECTS} redirects"
        ))
    }
}

/// Trusted Portal API client: account state plus the
/// connector inventory surface. No `Debug`: the token must
/// never print.
pub(crate) struct PortalClient {
    inner: OriginClient,
}

impl PortalClient {
    /// Build against a trusted base: must parse and be HTTPS —
    /// anything else fails closed before any network.
    pub(crate) fn new(portal_base_url: &str, access_token: &str) -> Result<Self, String> {
        if access_token.trim().is_empty() {
            return Err("portal credential has no access token".to_owned());
        }
        Ok(Self {
            inner: OriginClient::new(portal_base_url, Some(access_token), true, "portal")?,
        })
    }

    /// Unauthenticated client: the public catalog only. Authed
    /// calls fail closed with an auth error.
    pub(crate) fn new_unauthenticated(portal_base_url: &str) -> Result<Self, String> {
        Ok(Self {
            inner: OriginClient::new(portal_base_url, None, true, "portal")?,
        })
    }

    /// Loopback-test constructor: plain HTTP allowed so the
    /// redirect policy runs against local servers. Production
    /// always goes through [`PortalClient::new`].
    #[cfg(test)]
    pub(crate) fn new_allow_http(
        portal_base_url: &str,
        access_token: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            inner: OriginClient::new(portal_base_url, Some(access_token), false, "portal")?,
        })
    }

    #[cfg(test)]
    fn follow_redirect(&self, current: &str, location: &str) -> Result<String, String> {
        self.inner.follow_redirect(current, location)
    }

    /// GET the parsed account response. A refused credential
    /// (401/403) reads as signed-out — the remedy is signing in
    /// again; anything else failing is a resolution error. The
    /// body must be a JSON object (a bare `null` never reads as
    /// a logged-in account).
    pub(crate) async fn account(&self) -> Result<PortalAccountState, String> {
        let (status, payload) = self
            .inner
            .request_json(
                reqwest::Method::GET,
                ACCOUNT_PATH,
                None,
                true,
                Duration::from_secs(FETCH_TIMEOUT_SECS),
            )
            .await?;
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Ok(PortalAccountState::signed_out());
        }
        if !status.is_success() {
            return Err(format!("portal request failed: HTTP {status}"));
        }
        if !payload.is_object() {
            return Err("portal account response is not a JSON object".to_owned());
        }
        Ok(PortalAccountState::from_payload(&payload))
    }

    /// GET the connector catalog for a signed-in caller.
    pub(crate) async fn connector_catalog(
        &self,
    ) -> Result<Vec<ConnectorCatalogRow>, ConnectorError> {
        let (status, payload) = self
            .connector_request(
                reqwest::Method::GET,
                "/api/v1/connectors/catalog",
                None,
                true,
            )
            .await?;
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        parse_connector_catalog(&payload)
            .map_err(|_| ConnectorError::Unavailable("portal catalog unavailable".to_owned()))
    }

    /// GET the public connector catalog (no credential sent;
    /// for discovery before sign-in).
    pub(crate) async fn connector_catalog_public(
        &self,
    ) -> Result<Vec<ConnectorCatalogRow>, ConnectorError> {
        let (status, payload) = self
            .connector_request(
                reqwest::Method::GET,
                "/api/v1/connectors/catalog/public",
                None,
                false,
            )
            .await?;
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        parse_connector_catalog(&payload)
            .map_err(|_| ConnectorError::Unavailable("portal catalog unavailable".to_owned()))
    }

    /// GET the caller's connector accounts.
    pub(crate) async fn connector_accounts(
        &self,
    ) -> Result<Vec<ConnectorAccountRow>, ConnectorError> {
        let (status, payload) = self
            .connector_request(
                reqwest::Method::GET,
                "/api/v1/connectors/accounts",
                None,
                true,
            )
            .await?;
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        parse_connector_accounts(&payload)
            .map_err(|_| ConnectorError::Unavailable("portal accounts unavailable".to_owned()))
    }

    /// PATCH one account's alias by opaque connection ID.
    pub(crate) async fn rename_connector_account(
        &self,
        connection_id: &str,
        alias: &str,
    ) -> Result<(), ConnectorError> {
        let path = format!(
            "/api/v1/connectors/accounts/{}",
            encode_path_segment(connection_id)
        );
        let (status, payload) = self
            .connector_request(
                reqwest::Method::PATCH,
                &path,
                Some(&serde_json::json!({"alias": alias})),
                true,
            )
            .await?;
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        if !payload.is_object() {
            return Err(ConnectorError::Unavailable(
                "portal accounts unavailable".to_owned(),
            ));
        }
        Ok(())
    }

    /// DELETE one account by opaque connection ID.
    pub(crate) async fn delete_connector_account(
        &self,
        connection_id: &str,
    ) -> Result<(), ConnectorError> {
        let path = format!(
            "/api/v1/connectors/accounts/{}",
            encode_path_segment(connection_id)
        );
        let (status, payload) = self
            .connector_request(reqwest::Method::DELETE, &path, None, true)
            .await?;
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        if !payload.is_object() {
            return Err(ConnectorError::Unavailable(
                "portal accounts unavailable".to_owned(),
            ));
        }
        Ok(())
    }

    /// One connector request: 30s timeout (upstream
    /// `DEFAULT_TIMEOUT_SECONDS`), transport failures mapped
    /// to [`ConnectorError::Unavailable`].
    async fn connector_request(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        authed: bool,
    ) -> Result<(reqwest::StatusCode, Value), ConnectorError> {
        self.inner
            .request_json(method, path, body, authed, Duration::from_secs(30))
            .await
            .map_err(ConnectorError::Unavailable)
    }
}

// ---- connector errors -------------------------------------------------------

/// Typed connector failures (upstream gateway `errors.py` +
/// the portal client's `_parse`): auth (sign in again),
/// gone, alias-taken, portal-too-old, and everything-else
/// unavailable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ConnectorError {
    Auth(String),
    Unavailable(String),
    NotFound(String),
    Conflict(String),
    Unsupported(String),
}

impl ConnectorError {
    pub(crate) fn message(&self) -> &str {
        match self {
            ConnectorError::Auth(message)
            | ConnectorError::Unavailable(message)
            | ConnectorError::NotFound(message)
            | ConnectorError::Conflict(message)
            | ConnectorError::Unsupported(message) => message,
        }
    }
}

/// Read the gateway error envelope's (code, message): nested
/// `{"error": {"code", "message"}}`, string
/// `{"error": "code"}`, or flat `{"code", "message"}`.
fn gateway_envelope(body: &Value) -> (String, String) {
    if let Some(error) = body.get("error") {
        if let Some(code) = error.as_str() {
            return (code.to_owned(), String::new());
        }
        if let Some(object) = error.as_object() {
            let code = object
                .get("code")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let message = object
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            return (code, message);
        }
        return (String::new(), String::new());
    }
    if let Some(object) = body.as_object() {
        let code = object
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let message = object
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !code.is_empty() || !message.is_empty() {
            return (code, message);
        }
    }
    (String::new(), String::new())
}

/// Map a failed connector response onto [`ConnectorError`]
/// (upstream `parse_gateway_error` + the portal client's
/// status arms): 401/403 auth, 404-with-`connection_not_found`
/// gone, 409 conflict, 405 unsupported, everything else
/// unavailable.
fn connector_error_for(status: reqwest::StatusCode, body: &Value) -> ConnectorError {
    let (code, mut message) = gateway_envelope(body);
    if message.trim().is_empty() {
        message = format!("connector request failed with status {status}");
    }
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        ConnectorError::Auth(message)
    } else if status == reqwest::StatusCode::NOT_FOUND && code == "connection_not_found" {
        ConnectorError::NotFound(message)
    } else if status == reqwest::StatusCode::CONFLICT {
        ConnectorError::Conflict(message)
    } else if status == reqwest::StatusCode::METHOD_NOT_ALLOWED {
        ConnectorError::Unsupported(message)
    } else {
        ConnectorError::Unavailable(message)
    }
}

/// Percent-encode one path segment (upstream
/// `quote(connection_id, safe='')`): unreserved bytes pass,
/// everything else (including `/`) encodes as UTF-8 `%XX`, so
/// one opaque ID stays one segment.
pub(crate) fn encode_path_segment(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    for byte in id.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

// ---- connector wire rows ----------------------------------------------------

/// One catalog row (upstream `ConnectorCatalogRow`,
/// restricted to what `connectors list` renders).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConnectorCatalogRow {
    pub(crate) slug: String,
    pub(crate) name: String,
}

/// One connector account (upstream gateway
/// `ConnectorAccount`, restricted to the CLI surface).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConnectorAccountRow {
    pub(crate) connector: String,
    pub(crate) connection_id: String,
    pub(crate) alias: Option<String>,
    pub(crate) label: String,
    pub(crate) status: String,
    pub(crate) status_reason: Option<String>,
    pub(crate) disabled: bool,
}

fn non_empty_string(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// Parse the catalog: rows without a slug are skipped (they
/// are unaddressable); a missing list fails the whole parse.
fn parse_connector_catalog(payload: &Value) -> Result<Vec<ConnectorCatalogRow>, ()> {
    let list = payload
        .get("connectors")
        .and_then(Value::as_array)
        .ok_or(())?;
    let mut rows = Vec::with_capacity(list.len());
    for entry in list {
        let Some(slug) = entry.get("slug").and_then(non_empty_string) else {
            continue;
        };
        let name = entry
            .get("name")
            .and_then(non_empty_string)
            .unwrap_or_else(|| slug.clone());
        rows.push(ConnectorCatalogRow {
            slug: slug.to_ascii_lowercase(),
            name,
        });
    }
    Ok(rows)
}

/// Parse one account row: addressing keys (`connector`,
/// `connectionId`) are required (a row without them fails the
/// whole inventory — a malformed row must not drive a
/// mutation); display fields default.
fn parse_connector_account(value: &Value) -> Option<ConnectorAccountRow> {
    let connector = value.get("connector").and_then(non_empty_string)?;
    let connection_id = value.get("connectionId").and_then(non_empty_string)?;
    Some(ConnectorAccountRow {
        connector: connector.to_ascii_lowercase(),
        connection_id,
        alias: value.get("alias").and_then(non_empty_string),
        label: value
            .get("label")
            .and_then(non_empty_string)
            .unwrap_or_default(),
        status: value
            .get("status")
            .and_then(non_empty_string)
            .unwrap_or_default(),
        status_reason: value.get("statusReason").and_then(non_empty_string),
        disabled: value
            .get("disabled")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

/// Parse the accounts inventory: any unaddressable row fails
/// the whole parse (see [`parse_connector_account`]).
fn parse_connector_accounts(payload: &Value) -> Result<Vec<ConnectorAccountRow>, ()> {
    let list = payload
        .get("accounts")
        .and_then(Value::as_array)
        .ok_or(())?;
    let mut rows = Vec::with_capacity(list.len());
    for entry in list {
        rows.push(parse_connector_account(entry).ok_or(())?);
    }
    Ok(rows)
}

// ---- connector gateway (browser links) --------------------------------------

/// Gateway origin (upstream `connector_gateway_origin`):
/// explicit `CONNECTOR_GATEWAY_URL`, else
/// `TOOL_GATEWAY_SCHEME://connector-gateway.TOOL_GATEWAY_DOMAIN`,
/// else the default. An unknown scheme fails closed. The env
/// reader is injected so tests stay hermetic.
pub(crate) fn connector_gateway_origin_from(
    get: &dyn Fn(&str) -> Option<String>,
) -> Result<String, String> {
    if let Some(explicit) = get("CONNECTOR_GATEWAY_URL")
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
    {
        return Ok(explicit);
    }
    let scheme = get("TOOL_GATEWAY_SCHEME")
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "https".to_owned());
    if scheme != "http" && scheme != "https" {
        return Err("TOOL_GATEWAY_SCHEME must be 'http' or 'https'".to_owned());
    }
    let domain = get("TOOL_GATEWAY_DOMAIN")
        .map(|v| v.trim().trim_matches('/').to_owned())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "nousresearch.com".to_owned());
    Ok(format!("{scheme}://connector-gateway.{domain}"))
}

/// Gateway origin from the process environment.
pub(crate) fn connector_gateway_origin() -> Result<String, String> {
    connector_gateway_origin_from(&|name| {
        std::env::var(name)
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    })
}

/// Connector-gateway client for browser account links: link
/// start plus per-account status reads. The origin is
/// operator-configured (explicit URL or scheme/domain
/// derivation), so plain HTTP is honored when configured —
/// mirroring upstream `TOOL_GATEWAY_SCHEME`; the auth credential
/// still never leaves the pinned origin. No `Debug`: the token
/// must never print.
pub(crate) struct ConnectorGatewayClient {
    inner: OriginClient,
}

impl ConnectorGatewayClient {
    pub(crate) fn new(origin: &str, access_token: &str) -> Result<Self, String> {
        if access_token.trim().is_empty() {
            return Err("portal credential has no access token".to_owned());
        }
        let https_only = !origin.trim().to_ascii_lowercase().starts_with("http://");
        Ok(Self {
            inner: OriginClient::new(origin, Some(access_token), https_only, "connector gateway")?,
        })
    }

    /// POST one browser link (`v1/connectors/connections`):
    /// the app, an optional alias for the new login, the
    /// opaque repair ID for a reconnect, and the reinitiate
    /// flag. Returns the raw per-connector results; callers
    /// match their own app row (never a stranger's).
    pub(crate) async fn start_link(
        &self,
        app: &str,
        alias: Option<&str>,
        repair_id: Option<&str>,
        reinitiate: bool,
    ) -> Result<Vec<ConnectorLinkResult>, ConnectorError> {
        let mut body = serde_json::json!({
            "connectors": [app],
            "reinitiate": reinitiate,
            "initiator": "agent_tool",
        });
        if let Some(alias) = alias {
            body["alias"] = Value::String(alias.to_owned());
        }
        if let Some(repair_id) = repair_id {
            body["connectionId"] = Value::String(repair_id.to_owned());
        }
        let (status, payload) = self
            .inner
            .request_json(
                reqwest::Method::POST,
                "/v1/connectors/connections",
                Some(&body),
                true,
                Duration::from_secs(30),
            )
            .await
            .map_err(ConnectorError::Unavailable)?;
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        let results = payload
            .get("results")
            .and_then(Value::as_array)
            .ok_or_else(|| ConnectorError::Unavailable("connector link unavailable".to_owned()))?;
        Ok(results.iter().filter_map(parse_link_result).collect())
    }

    /// GET one watched account (`None` on 404: the gateway may
    /// not know the minted ID yet).
    pub(crate) async fn link_account(
        &self,
        connection_id: &str,
    ) -> Result<Option<ConnectorAccountRow>, ConnectorError> {
        let path = format!(
            "/v1/connectors/accounts/{}",
            encode_path_segment(connection_id)
        );
        let (status, payload) = self
            .inner
            .request_json(
                reqwest::Method::GET,
                &path,
                None,
                true,
                Duration::from_secs(30),
            )
            .await
            .map_err(ConnectorError::Unavailable)?;
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !status.is_success() {
            return Err(connector_error_for(status, &payload));
        }
        parse_connector_account(&payload)
            .map(Some)
            .ok_or_else(|| ConnectorError::Unavailable("connector link unavailable".to_owned()))
    }
}

/// One link-start result (upstream `ConnectorConnectResult`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConnectorLinkResult {
    pub(crate) connector: String,
    pub(crate) status: String,
    pub(crate) connect_url: Option<String>,
    pub(crate) connection_id: Option<String>,
    pub(crate) instruction: Option<String>,
}

fn parse_link_result(value: &Value) -> Option<ConnectorLinkResult> {
    Some(ConnectorLinkResult {
        connector: value
            .get("connector")
            .and_then(non_empty_string)?
            .to_ascii_lowercase(),
        status: value
            .get("status")
            .and_then(non_empty_string)
            .unwrap_or_default(),
        connect_url: value.get("connectUrl").and_then(non_empty_string),
        connection_id: value.get("connectionId").and_then(non_empty_string),
        instruction: value.get("instruction").and_then(non_empty_string),
    })
}

/// The link wait's terminal vocabulary (upstream `_DONE_STATES`
/// plus the failed detail).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LinkWaitState {
    Waiting,
    Connected,
    Failed(String),
    Expired,
    Skipped,
    NotConnected,
}

/// Map a watched account read onto [`LinkWaitState`] (upstream
/// `_ACCOUNT_OUTCOME`): `None` (404) keeps waiting until the
/// deadline; unknown statuses keep waiting too.
pub(crate) fn link_wait_state(row: Option<&ConnectorAccountRow>) -> LinkWaitState {
    let Some(row) = row else {
        return LinkWaitState::Waiting;
    };
    match row.status.as_str() {
        "active" => LinkWaitState::Connected,
        "failed" | "revoked" | "inactive" => {
            LinkWaitState::Failed(row.status_reason.clone().unwrap_or_default())
        }
        "expired" => LinkWaitState::Expired,
        "skipped" => LinkWaitState::Skipped,
        "not_connected" => LinkWaitState::NotConnected,
        _ => LinkWaitState::Waiting,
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
        shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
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
            let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let shutdown_thread = shutdown.clone();
            let handle = std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + idle;
                let mut hits = 0;
                while hits < max_hits
                    && std::time::Instant::now() < deadline
                    && !shutdown_thread.load(std::sync::atomic::Ordering::Relaxed)
                {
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
                shutdown,
                handle: Some(handle),
            }
        }
    }

    impl Drop for LoopbackServer {
        fn drop(&mut self) {
            self.shutdown
                .store(true, std::sync::atomic::Ordering::Relaxed);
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

    // ---- connectors --------------------------------------------------------

    #[test]
    fn connectors_percent_encoding_escapes_segment() {
        assert_eq!(encode_path_segment("conn-abc123"), "conn-abc123");
        assert_eq!(encode_path_segment("a/b c"), "a%2Fb%20c");
        assert_eq!(encode_path_segment("~tilde_ok-_.x"), "~tilde_ok-_.x");
        // Non-ASCII encodes as UTF-8 bytes, `/` never survives
        // (one segment stays one segment).
        assert_eq!(encode_path_segment("caf\u{e9}/x"), "caf%C3%A9%2Fx");
    }

    #[test]
    fn connectors_envelope_maps_statuses() {
        use reqwest::StatusCode;
        // Nested envelope.
        let err = connector_error_for(
            StatusCode::NOT_FOUND,
            &serde_json::json!({"error": {"code": "connection_not_found", "message": "gone"}}),
        );
        assert_eq!(err, ConnectorError::NotFound("gone".to_owned()));
        // String envelope.
        let err = connector_error_for(
            StatusCode::NOT_FOUND,
            &serde_json::json!({"error": "other_code"}),
        );
        assert!(matches!(err, ConnectorError::Unavailable(_)));
        // Flat envelope.
        let err = connector_error_for(
            StatusCode::CONFLICT,
            &serde_json::json!({"code": "ALIAS_TAKEN", "message": "taken"}),
        );
        assert_eq!(err, ConnectorError::Conflict("taken".to_owned()));
        // Auth, unsupported, server, and fallback shapes.
        let err = connector_error_for(StatusCode::UNAUTHORIZED, &serde_json::json!({}));
        assert!(matches!(err, ConnectorError::Auth(_)));
        let err = connector_error_for(
            StatusCode::METHOD_NOT_ALLOWED,
            &serde_json::json!({"error": "cannot-rename-yet"}),
        );
        assert!(matches!(err, ConnectorError::Unsupported(_)));
        let err = connector_error_for(StatusCode::TOO_MANY_REQUESTS, &serde_json::json!({}));
        assert!(matches!(err, ConnectorError::Unavailable(_)));
        let err = connector_error_for(
            StatusCode::INTERNAL_SERVER_ERROR,
            &serde_json::json!({"error": {"code": "boom"}}),
        );
        assert!(matches!(err, ConnectorError::Unavailable(_)));
        let err = connector_error_for(StatusCode::BAD_REQUEST, &serde_json::json!({}));
        assert!(matches!(err, ConnectorError::Unavailable(_)));
    }

    #[test]
    fn connectors_gateway_origin_prefers_explicit() {
        let explicit = |name: &str| match name {
            "CONNECTOR_GATEWAY_URL" => Some("https://gw.example.com".to_owned()),
            _ => None,
        };
        assert_eq!(
            connector_gateway_origin_from(&explicit).expect("explicit"),
            "https://gw.example.com"
        );
        let derived = |name: &str| match name {
            "TOOL_GATEWAY_DOMAIN" => Some("example.test".to_owned()),
            _ => None,
        };
        assert_eq!(
            connector_gateway_origin_from(&derived).expect("derived"),
            "https://connector-gateway.example.test"
        );
        let all_empty = |_: &str| None;
        assert_eq!(
            connector_gateway_origin_from(&all_empty).expect("default"),
            "https://connector-gateway.nousresearch.com"
        );
        let bad_scheme = |name: &str| match name {
            "TOOL_GATEWAY_SCHEME" => Some("gopher".to_owned()),
            _ => None,
        };
        assert!(connector_gateway_origin_from(&bad_scheme).is_err());
    }

    #[test]
    fn connectors_catalog_skips_slugless_rows() {
        let rows = parse_connector_catalog(&serde_json::json!({
            "connectors": [
                {"slug": "Gmail", "name": "Gmail"},
                {"name": "no slug"},
                {"slug": ""},
            ]
        }))
        .expect("catalog");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].slug, "gmail");
        assert_eq!(rows[0].name, "Gmail");
        assert!(parse_connector_catalog(&serde_json::json!({})).is_err());
    }

    #[test]
    fn connectors_account_row_requires_addressing_keys() {
        let row = parse_connector_account(&serde_json::json!({
            "connectionId": "conn-1",
            "connector": "Gmail",
            "alias": "work",
            "label": "Work Gmail",
            "status": "active",
            "statusReason": "ok",
            "disabled": false,
        }))
        .expect("row");
        assert_eq!(row.connector, "gmail");
        assert_eq!(row.alias.as_deref(), Some("work"));
        assert_eq!(row.status_reason.as_deref(), Some("ok"));
        // Display fields default; addressing keys are required.
        let row = parse_connector_account(&serde_json::json!({
            "connectionId": "conn-2",
            "connector": "slack",
        }))
        .expect("sparse row");
        assert_eq!(row.label, "");
        assert_eq!(row.status, "");
        assert!(!row.disabled);
        assert!(row.alias.is_none());
        assert!(parse_connector_account(&serde_json::json!({"connector": "slack"})).is_none());
        assert!(parse_connector_account(&serde_json::json!({"connectionId": "conn-3"})).is_none());
    }

    #[test]
    fn connectors_link_wait_maps_terminal_states() {
        let row = |status: &str| ConnectorAccountRow {
            connector: "gmail".to_owned(),
            connection_id: "conn-1".to_owned(),
            alias: None,
            label: String::new(),
            status: status.to_owned(),
            status_reason: Some("nope".to_owned()),
            disabled: false,
        };
        assert_eq!(link_wait_state(None), LinkWaitState::Waiting);
        assert_eq!(
            link_wait_state(Some(&row("pending"))),
            LinkWaitState::Waiting
        );
        assert_eq!(
            link_wait_state(Some(&row("active"))),
            LinkWaitState::Connected
        );
        assert_eq!(
            link_wait_state(Some(&row("failed"))),
            LinkWaitState::Failed("nope".to_owned())
        );
        assert_eq!(
            link_wait_state(Some(&row("revoked"))),
            LinkWaitState::Failed("nope".to_owned())
        );
        assert_eq!(
            link_wait_state(Some(&row("expired"))),
            LinkWaitState::Expired
        );
        assert_eq!(
            link_wait_state(Some(&row("skipped"))),
            LinkWaitState::Skipped
        );
        assert_eq!(
            link_wait_state(Some(&row("not_connected"))),
            LinkWaitState::NotConnected
        );
        assert_eq!(
            link_wait_state(Some(&row(" stosuje"))),
            LinkWaitState::Waiting
        );
    }

    #[tokio::test]
    async fn connectors_portal_client_round_trip() {
        let server = LoopbackServer::start(
            move |path| match path {
                "/api/v1/connectors/catalog" => {
                    let body =
                        r#"{"connectors":[{"slug":"gmail","name":"Gmail"},{"name":"slugless"}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                }
                "/api/v1/connectors/catalog/public" => {
                    let body = r#"{"connectors":[{"slug":"slack","name":"Slack"}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                }
                _ if path == "/api/v1/connectors/accounts" => {
                    let body = r#"{"accounts":[{"connectionId":"conn 1/2","connector":"gmail","alias":"work","label":"Work","status":"active","disabled":false}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                }
                _ => {
                    let body = r#"{"error":{"code":"ALIAS_TAKEN","message":"taken"}}"#;
                    format!(
                        "HTTP/1.1 409 Conflict\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                }
            },
            4,
            std::time::Duration::from_secs(10),
        );
        let client =
            PortalClient::new_allow_http(&format!("http://{}", server.addr), "tok-loopback")
                .expect("loopback client");
        let catalog = client.connector_catalog().await.expect("catalog");
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog[0].slug, "gmail");
        let public = client.connector_catalog_public().await.expect("public");
        assert_eq!(public[0].slug, "slack");
        let accounts = client.connector_accounts().await.expect("accounts");
        assert_eq!(accounts[0].connection_id, "conn 1/2");
        // Rename maps the 409 envelope to a conflict.
        let err = client
            .rename_connector_account("conn 1/2", "taken")
            .await
            .expect_err("conflict");
        assert_eq!(err, ConnectorError::Conflict("taken".to_owned()));
        let seen = server.seen.lock().expect("seen").clone();
        assert_eq!(seen.len(), 4, "{seen:?}");
        // The opaque ID travels as one encoded segment.
        assert_eq!(
            seen[3].0, "/api/v1/connectors/accounts/conn%201%2F2",
            "{seen:?}"
        );
        for (_, auth) in [&seen[0], &seen[2], &seen[3]] {
            assert_eq!(auth.as_deref(), Some("Bearer tok-loopback"), "{seen:?}");
        }
        // The public catalog carries no credential.
        assert_eq!(seen[1].1, None, "{seen:?}");
    }
}
