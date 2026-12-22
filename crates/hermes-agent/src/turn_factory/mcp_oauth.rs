//! MCP OAuth metadata and client binding (plan 08 D4a), ported
//! from upstream `tools/mcp/auth/flows.py` (`_discover`, `_register`,
//! `_build_client_metadata`) and `tools/mcp/auth/coordinator.py`
//! (`metadata_issued_by_origin`, `bind_configured_client`,
//! `configured_client_owner_elsewhere`).
//!
//! Discovery ([`discovery`]) binds a configured MCP resource to
//! its authorization server: protected-resource metadata (RFC 9728)
//! comes from the 401 challenge's `resource_metadata` first, then
//! the standard well-known forms, and the exact resource match is
//! required before any advertised authorization server is trusted.
//! Authorization-server metadata (RFC 8414, then the OpenID
//! Configuration fallback in upstream order) is accepted only when
//! its canonical issuer matches the advertised server — checked
//! before any endpoint is acted on. Metadata fetches are capped,
//! pinned to caller-validated DNS answers, never follow redirects,
//! and carry no credential headers. HTTP failures surface as
//! operation plus status only.
//!
//! Client binding pairs a client id with the issuer it belongs
//! to: an explicitly configured client is used only at its bound
//! issuer, its secret is never sent to a different server, and a
//! missing or mis-bound client falls back to dynamic registration
//! at the validated issuer's advertised endpoint (public client
//! authentication). CIMD, device flow and vendor exceptions are
//! D5c work.

// Staged surface: D5a (flows) and the C5 registration wiring
// consume these items in production; until they land the
// callers are the storage/discovery tests.
#![allow(dead_code)]

use std::collections::HashMap;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

/// HTTP wire types re-exported for the dashboard OAuth routes
/// (plan 08 D5b): hermes-daemon has no direct hermes-media
/// dependency, so the production transport construction and
/// the dashboard test fakes build against these paths.
pub use hermes_media::transport::PinnedResolutions;
pub use hermes_media::{
    HttpBody, HttpRequest, HttpResponse, HttpTransport, MediaError, ReqwestTransport,
};
use hermes_providers::oauth_pkce::{PkceConfig, SecretString};
use serde_json::{Map, Value};

/// Byte cap for one metadata or registration JSON document.
/// Discovery documents are small; anything larger is refused
/// before parsing.
pub(crate) const MAX_METADATA_BYTES: usize = 64 * 1024;

pub(crate) mod device;
pub(crate) mod discovery;
pub mod flow;
pub(crate) mod storage;
#[allow(unused_imports)]
pub(crate) use discovery::{OAuthMetadata, discover_oauth};
#[allow(unused_imports)]
pub use flow::McpOAuthFlows;

/// DNS resolution seam for discovery pinning: host name in,
/// resolved addresses out (error text on failure). Production
/// uses [`system_host_resolver`]; tests inject fixed answers so
/// the pinning rules run fully offline.
pub type HostResolver = dyn Fn(String) -> Pin<Box<dyn Future<Output = Result<Vec<IpAddr>, String>> + Send>>
    + Send
    + Sync;

/// System-DNS resolver for [`HostResolver`] seams.
pub fn system_host_resolver() -> Arc<HostResolver> {
    Arc::new(|host: String| {
        Box::pin(async move {
            match tokio::net::lookup_host((host.as_str(), 443u16)).await {
                Ok(addrs) => Ok(addrs.map(|addr| addr.ip()).collect()),
                Err(error) => Err(error.to_string()),
            }
        }) as Pin<Box<dyn Future<Output = Result<Vec<IpAddr>, String>> + Send>>
    })
}

fn default_port(scheme: &str) -> u16 {
    if scheme == "https" { 443 } else { 80 }
}

/// One parsed absolute http(s) URL (no `url` dependency in this
/// crate; the manual shape checks mirror
/// `hermes_tools::mcp_tools::parse_http_endpoint`): lowercase
/// scheme and host, no userinfo, no fragment, no whitespace or
/// controls, optional numeric port. `None` from
/// [`parse_url`] never names a destination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedUrl {
    pub(crate) scheme: String,
    pub(crate) host: String,
    pub(crate) explicit_port: Option<u16>,
    pub(crate) effective_port: u16,
    pub(crate) path: String,
    pub(crate) query: Option<String>,
}

impl ParsedUrl {
    fn host_display(&self) -> String {
        if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        }
    }

    /// `scheme://host[:port]` with a default port spelled out
    /// removed, so `:443` and the bare host canonicalize alike.
    pub(crate) fn origin(&self) -> String {
        match self.explicit_port {
            Some(port) if port != default_port(&self.scheme) => {
                format!("{}://{}:{port}", self.scheme, self.host_display())
            }
            _ => format!("{}://{}", self.scheme, self.host_display()),
        }
    }

    /// Origin plus path with trailing slashes trimmed (the
    /// canonical resource/issuer spelling used for exact
    /// matching). Query is not part of either identifier.
    pub(crate) fn canonical(&self) -> String {
        format!("{}{}", self.origin(), self.path.trim_end_matches('/'))
    }

    pub(crate) fn has_loopback_literal_host(&self) -> bool {
        self.host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
    }

    pub(crate) fn same_origin(&self, other: &ParsedUrl) -> bool {
        self.scheme == other.scheme
            && self.host == other.host
            && self.effective_port == other.effective_port
    }
}

pub(crate) fn parse_url(raw: &str) -> Option<ParsedUrl> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|b| b <= b' ' || b == 0x7f)
        || trimmed.contains('#')
    {
        return None;
    }
    let (scheme_raw, rest) = trimmed.split_once("://")?;
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let (host_raw, explicit_port) = split_host_port(authority)?;
    let mut host = host_raw.to_ascii_lowercase();
    while let Some(stripped) = host.strip_suffix('.') {
        host = stripped.to_owned();
    }
    if host.is_empty() {
        return None;
    }
    // IP literals canonicalize through the parser; named hosts
    // keep the loose label shape (answers decide reachability).
    if let Ok(ip) = host.parse::<IpAddr>() {
        host = ip.to_string();
    } else if host.split('.').any(|label| {
        label.is_empty()
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    }) {
        return None;
    }
    let remainder = &rest[authority_end..];
    let (path, query) = match remainder.split_once('?') {
        Some((path, query)) => (path.to_owned(), Some(query.to_owned())),
        None => (remainder.to_owned(), None),
    };
    let effective_port = explicit_port.unwrap_or_else(|| default_port(&scheme));
    Some(ParsedUrl {
        scheme,
        host,
        explicit_port,
        effective_port,
        path,
        query,
    })
}

/// Host part of an authority (brackets stripped), validating an
/// optional numeric non-zero port.
fn split_host_port(authority: &str) -> Option<(&str, Option<u16>)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (inner, after) = rest.split_once(']')?;
        if inner.is_empty() {
            return None;
        }
        if after.is_empty() {
            return Some((inner, None));
        }
        let port = after.strip_prefix(':')?.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        return Some((inner, Some(port)));
    }
    if authority.matches(':').count() > 1 {
        return None;
    }
    if let Some((host, port_str)) = authority.split_once(':') {
        let port = port_str.parse::<u16>().ok()?;
        if host.is_empty() || port == 0 {
            return None;
        }
        return Some((host, Some(port)));
    }
    Some((authority, None))
}

/// The `oauth` node of a server config value: `cfg["oauth"]` when
/// it is an object, else `cfg` itself (callers may pass either the
/// `mcp_servers.<name>` entry or its already-resolved `oauth`
/// node). Secret references inside the node are the caller's
/// profile-resolved values; this module never reads profiles,
/// environment, or files.
pub(crate) fn oauth_config_node(cfg: &Value) -> &Value {
    match cfg.get("oauth") {
        Some(node @ Value::Object(_)) => node,
        _ => cfg,
    }
}

/// Trim trailing slashes from an identifier spelling. Applied
/// only to already-validated absolute URLs, so the scheme
/// separator is never at risk.
pub(crate) fn trim_trailing_slashes(text: &str) -> &str {
    text.trim_end_matches('/')
}

/// Whether two issuer spellings name the same server (upstream
/// SDK `issuers_match`): scheme, host, effective port, and path
/// equal after trailing-slash trim. Unparseable inputs fall
/// back to trimmed-string equality.
pub(crate) fn issuers_match(left: &str, right: &str) -> bool {
    match (parse_url(left), parse_url(right)) {
        (Some(a), Some(b)) => {
            a.scheme == b.scheme
                && a.host == b.host
                && a.effective_port == b.effective_port
                && a.path.trim_end_matches('/') == b.path.trim_end_matches('/')
        }
        _ => trim_trailing_slashes(left.trim()) == trim_trailing_slashes(right.trim()),
    }
}

/// The narrow origin-issued relaxation (upstream
/// `metadata_issued_by_origin`, RFC 8414 §3.3): a path-scoped
/// advertised server whose document was fetched directly from
/// the derived insertion URL
/// (`<origin>/.well-known/oauth-authorization-server<path>`)
/// and whose issuer is exactly that origin. Callers only ever
/// fetch that URL string themselves and never follow redirects,
/// so "fetched directly" holds by construction.
pub(crate) fn issuer_issued_by_origin(
    advertised: &ParsedUrl,
    document_issuer: &str,
    fetched_url: &str,
) -> bool {
    let path = advertised.path.trim_end_matches('/');
    if path.is_empty()
        || advertised.query.is_some()
        || path.split('/').any(|segment| segment == "..")
    {
        return false;
    }
    let derived = format!(
        "{}/.well-known/oauth-authorization-server{}",
        advertised.origin(),
        path
    );
    fetched_url == derived && trim_trailing_slashes(document_issuer.trim()) == advertised.origin()
}

/// How much destination trust a metadata fetch gets:
/// `PublicOnly` for server-supplied hosts (challenge URL on a
/// foreign origin, PRM-advertised authorization servers and
/// their documents, registration endpoints), `OwnerOrigin` for
/// URLs derived from the operator-configured resource itself
/// (its well-known forms, a same-origin challenge URL, the
/// no-PRM fallback on the resource origin).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DestPolicy {
    PublicOnly,
    OwnerOrigin,
}

/// Resolve and validate `parsed`'s host and return the pin set
/// for [`HttpTransport::execute_pinned_limited`]: the dial uses
/// exactly these caller-validated addresses, so a rebinding
/// second resolution cannot slip a private address past the
/// check. Rules (mirroring `hermes_tools::url_guard` ranges):
/// IP-literal hosts pin to themselves and must be public, or
/// loopback under `OwnerOrigin` (the local development IdP);
/// named hosts must resolve, every answer public under
/// `PublicOnly`, and under `OwnerOrigin` every answer public
/// (https) or every answer loopback (http). Plain HTTP is
/// refused outside `OwnerOrigin`. Error text is a fixed
/// refusal phrase — never a server-supplied host or address.
pub(crate) async fn pinned_resolutions_for(
    parsed: &ParsedUrl,
    policy: DestPolicy,
    resolver: &HostResolver,
) -> Result<PinnedResolutions, String> {
    if parsed.scheme == "http" && policy != DestPolicy::OwnerOrigin {
        return Err("destination refused (plain HTTP)".to_owned());
    }
    let pins_for = |ips: &[IpAddr]| -> PinnedResolutions {
        let mut pins: PinnedResolutions = Vec::new();
        for ip in ips {
            let pin = (
                parsed.host.clone(),
                SocketAddr::new(*ip, parsed.effective_port),
            );
            if !pins.contains(&pin) {
                pins.push(pin);
            }
        }
        pins
    };
    if let Ok(ip) = parsed.host.parse::<IpAddr>() {
        let allowed = if ip.is_loopback() {
            policy == DestPolicy::OwnerOrigin
        } else {
            parsed.scheme == "https" && hermes_tools::url_guard::is_public_ip(ip)
        };
        if !allowed {
            return Err("destination refused (non-public address)".to_owned());
        }
        return Ok(pins_for(&[ip]));
    }
    let answers = resolver(parsed.host.clone())
        .await
        .map_err(|_| "destination refused (host did not resolve)".to_owned())?;
    if answers.is_empty() {
        return Err("destination refused (host did not resolve)".to_owned());
    }
    let allowed = match policy {
        DestPolicy::PublicOnly => {
            parsed.scheme == "https"
                && answers
                    .iter()
                    .all(|ip| hermes_tools::url_guard::is_public_ip(*ip))
        }
        DestPolicy::OwnerOrigin => {
            if parsed.scheme == "http" {
                answers.iter().all(|ip| ip.is_loopback())
            } else {
                answers
                    .iter()
                    .all(|ip| hermes_tools::url_guard::is_public_ip(*ip))
            }
        }
    };
    if !allowed {
        return Err("destination refused (non-public address)".to_owned());
    }
    Ok(pins_for(&answers))
}

/// Validate one server-advertised endpoint string (the same
/// shape rules `PkceConfig::validate_config` applies):
/// absolute URL, no userinfo or fragment, HTTPS or plain HTTP
/// to a loopback-literal host. Returns the trimmed original.
pub(crate) fn validated_endpoint(raw: &str) -> Option<String> {
    let parsed = parse_url(raw)?;
    let shape_ok = parsed.scheme == "https" || parsed.has_loopback_literal_host();
    shape_ok.then(|| raw.trim().to_owned())
}

/// Configured scopes from the `oauth` node: `scopes` (array) or
/// upstream `scope` (space-separated string), trimmed,
/// non-empty blanks dropped, order preserved, duplicates
/// removed.
pub(crate) fn configured_scopes(oauth_node: &Value) -> Vec<String> {
    let mut scopes: Vec<String> = Vec::new();
    let push = |scope: &str, scopes: &mut Vec<String>| {
        let scope = scope.trim();
        if !scope.is_empty() && !scopes.contains(&scope.to_owned()) {
            scopes.push(scope.to_owned());
        }
    };
    if let Some(list) = oauth_node
        .get("scopes")
        .and_then(Value::as_array)
        .filter(|list| !list.is_empty())
    {
        for item in list {
            if let Some(scope) = item.as_str() {
                push(scope, &mut scopes);
            }
        }
        return scopes;
    }
    if let Some(scope) = oauth_node.get("scope").and_then(Value::as_str) {
        for part in scope.split_whitespace() {
            push(part, &mut scopes);
        }
    }
    scopes
}

/// How a discovered client identity binds to its issuer.
pub(crate) enum ClientBinding {
    /// Explicitly configured client (`oauth.client_id`), paired
    /// with `issuer`. The secret (when configured) may only be
    /// presented at that issuer.
    Explicit {
        client_id: String,
        client_secret: Option<SecretString>,
        issuer: String,
    },
    /// Dynamic client registration at the validated issuer's
    /// advertised endpoint; `request` is the RFC 7591 metadata
    /// (public client authentication, never a configured secret).
    /// Registration happens exactly once per missing binding and
    /// is never retried on a different origin.
    Dynamic {
        endpoint: String,
        issuer: String,
        request: Value,
    },
}

impl std::fmt::Debug for ClientBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClientBinding::Explicit {
                client_id,
                client_secret,
                issuer,
            } => f
                .debug_struct("ClientBinding::Explicit")
                .field("client_id", client_id)
                .field(
                    "client_secret",
                    &client_secret.as_ref().map(|_| "[redacted]"),
                )
                .field("issuer", issuer)
                .finish(),
            ClientBinding::Dynamic {
                endpoint,
                issuer,
                request,
            } => f
                .debug_struct("ClientBinding::Dynamic")
                .field("endpoint", endpoint)
                .field("issuer", issuer)
                .field("request", request)
                .finish(),
        }
    }
}

/// Decide the client binding for `metadata` from the configured
/// `oauth` node (`oauth.client_id`, optional profile-resolved
/// `oauth.client_secret`) and the issuer the configured client is
/// already bound to (`bound_issuer`, from the D4b store; `None`
/// when untied). A client bound to another authorization server
/// keeps its secret: binding falls back to dynamic registration.
/// `redirect_uri` is the loopback redirect the registration
/// request advertises (supplied by the flow owner, D5a).
pub(crate) fn bind_client(
    metadata: &OAuthMetadata,
    cfg: &Value,
    bound_issuer: Option<&str>,
    redirect_uri: &str,
) -> Result<ClientBinding, String> {
    let node = oauth_config_node(cfg);
    let client_id = node
        .get("client_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty());
    if let Some(client_id) = client_id {
        // Pairing rule (upstream `configured_client_owner_elsewhere`):
        // the configured client belongs to the issuer it is bound
        // to (matched against the advertised server or the
        // document issuer, the two spellings discovery accepts).
        // Bound elsewhere, its secret must never be presented to
        // this server — fall through to dynamic registration.
        let bound_elsewhere = bound_issuer.is_some_and(|bound| {
            !issuers_match(bound, &metadata.advertised_issuer)
                && !issuers_match(bound, &metadata.issuer)
        });
        if !bound_elsewhere {
            let client_secret = node
                .get("client_secret")
                .and_then(Value::as_str)
                .filter(|secret| !secret.trim().is_empty())
                .map(|secret| SecretString::new(secret.to_owned().into_boxed_str()));
            return Ok(ClientBinding::Explicit {
                client_id: client_id.to_owned(),
                client_secret,
                issuer: metadata.issuer.clone(),
            });
        }
    }
    let endpoint = metadata.registration_endpoint.clone().ok_or_else(|| {
        "no oauth.client_id is configured for this authorization server and the \
         server advertises no registration endpoint"
            .to_owned()
    })?;
    Ok(ClientBinding::Dynamic {
        endpoint,
        issuer: metadata.issuer.clone(),
        request: build_registration_request(metadata, node, redirect_uri),
    })
}

/// RFC 7591 dynamic-registration request metadata (upstream
/// `_build_client_metadata` shape): public client authentication
/// (`token_endpoint_auth_method: "none"`), authorization-code and
/// refresh grants, native application type. No configured secret
/// or client id is ever included. `cfg` is the `oauth` node (see
/// [`oauth_config_node`]).
pub(crate) fn build_registration_request(
    metadata: &OAuthMetadata,
    cfg: &Value,
    redirect_uri: &str,
) -> Value {
    let mut request = Map::new();
    let client_name = cfg
        .get("client_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or("Hermes Agent");
    request.insert(
        "client_name".to_owned(),
        Value::String(client_name.to_owned()),
    );
    if !redirect_uri.trim().is_empty() {
        request.insert(
            "redirect_uris".to_owned(),
            Value::Array(vec![Value::String(redirect_uri.to_owned())]),
        );
    }
    request.insert(
        "grant_types".to_owned(),
        serde_json::json!(["authorization_code", "refresh_token"]),
    );
    request.insert("response_types".to_owned(), serde_json::json!(["code"]));
    // Public client authentication: a dynamically registered
    // client has no pre-agreed secret (upstream `_build_client_metadata`
    // `auth_method` for a secret-less registration).
    request.insert(
        "token_endpoint_auth_method".to_owned(),
        Value::String("none".to_owned()),
    );
    request.insert(
        "application_type".to_owned(),
        Value::String("native".to_owned()),
    );
    if !metadata.scopes.is_empty() {
        request.insert("scope".to_owned(), Value::String(metadata.scopes.join(" ")));
    }
    Value::Object(request)
}

/// A dynamically registered client, paired with the issuer whose
/// validated endpoint registered it.
pub(crate) struct RegisteredClient {
    pub client_id: String,
    pub client_secret: Option<SecretString>,
    pub issuer: String,
}

impl std::fmt::Debug for RegisteredClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredClient")
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "[redacted]"),
            )
            .field("issuer", &self.issuer)
            .finish()
    }
}

/// Register a dynamic client at `metadata`'s validated
/// registration endpoint: exactly one POST, never a retry on a
/// different origin, and no guessed `/register` fallback (the
/// fabricated-registration refusal upstream applies).
pub(crate) async fn register_dynamic_client(
    http: &dyn HttpTransport,
    metadata: &OAuthMetadata,
    cfg: &Value,
    redirect_uri: &str,
) -> Result<RegisteredClient, String> {
    let resolver = system_host_resolver();
    register_dynamic_client_with_resolver(http, metadata, cfg, redirect_uri, &*resolver).await
}

/// [`register_dynamic_client`] with an injected DNS resolver
/// (the test seam for [`HostResolver`]).
pub(crate) async fn register_dynamic_client_with_resolver(
    http: &dyn HttpTransport,
    metadata: &OAuthMetadata,
    cfg: &Value,
    redirect_uri: &str,
    resolver: &HostResolver,
) -> Result<RegisteredClient, String> {
    let endpoint_raw = metadata.registration_endpoint.as_deref().ok_or_else(|| {
        "client registration failed: server advertises no registration endpoint".to_owned()
    })?;
    let endpoint = validated_endpoint(endpoint_raw)
        .ok_or_else(|| "client registration failed: invalid registration endpoint".to_owned())?;
    let parsed = parse_url(&endpoint)
        .ok_or_else(|| "client registration failed: invalid registration endpoint".to_owned())?;
    let policy = if parsed.has_loopback_literal_host() {
        DestPolicy::OwnerOrigin
    } else {
        DestPolicy::PublicOnly
    };
    let pins = pinned_resolutions_for(&parsed, policy, resolver)
        .await
        .map_err(|error| format!("client registration failed: {error}"))?;
    let request = build_registration_request(metadata, oauth_config_node(cfg), redirect_uri);
    let req = HttpRequest {
        method: "POST".to_owned(),
        url: endpoint,
        headers: vec![("accept".to_owned(), "application/json".to_owned())],
        body: HttpBody::Json(request),
    };
    // Exactly one POST to the validated endpoint. A redirect or
    // error status is terminal (operation + status only); there
    // is no guessed-endpoint fallback and no cross-origin retry.
    let resp = http
        .execute_pinned_limited(&req, pins, MAX_METADATA_BYTES)
        .await
        .map_err(|_| "client registration failed".to_owned())?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("client registration failed (HTTP {})", resp.status));
    }
    if resp.body.len() > MAX_METADATA_BYTES {
        return Err("client registration failed (response too large)".to_owned());
    }
    let doc: Value = serde_json::from_slice(&resp.body)
        .map_err(|_| "client registration failed (invalid response)".to_owned())?;
    if !doc.is_object() {
        return Err("client registration failed (invalid response)".to_owned());
    }
    let client_id = doc
        .get("client_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| "client registration failed (invalid response)".to_owned())?
        .to_owned();
    let client_secret = doc
        .get("client_secret")
        .and_then(Value::as_str)
        .filter(|secret| !secret.is_empty())
        .map(|secret| SecretString::new(secret.to_owned().into_boxed_str()));
    Ok(RegisteredClient {
        client_id,
        client_secret,
        issuer: metadata.issuer.clone(),
    })
}

/// Build a validated [`PkceConfig`] from discovered metadata and
/// a bound client identity: exact allowed-origin list (the
/// authorization and token endpoint origins), discovered scopes,
/// and the canonical `resource` on the authorization request.
pub(crate) fn pkce_config(
    metadata: &OAuthMetadata,
    client_id: &str,
    client_secret: Option<SecretString>,
) -> Result<PkceConfig, String> {
    let mut allowed_hosts: Vec<String> = Vec::new();
    for endpoint in [&metadata.authorization_endpoint, &metadata.token_endpoint] {
        let parsed = parse_url(endpoint)
            .ok_or_else(|| "OAuth endpoint configuration refused: invalid endpoint".to_owned())?;
        let origin = parsed.origin();
        if !allowed_hosts.contains(&origin) {
            allowed_hosts.push(origin);
        }
    }
    let mut config = PkceConfig::new(
        client_id.to_owned(),
        metadata.authorization_endpoint.clone(),
        metadata.token_endpoint.clone(),
    );
    config.client_secret = client_secret;
    config.scopes = metadata.scopes.clone();
    // Exact allowed-origin list: only the validated authorization
    // and token origins (deduplicated). No subdomain wildcard is
    // trusted beyond what `validate_config` derives from these
    // full-origin entries.
    config.allowed_hosts = allowed_hosts;
    // RFC 8707 audience binding on the authorization request.
    // The token-side field travels in hand-built token/refresh
    // forms via `token_resource_param` (the providers exchange
    // wrapper exposes no extra-param hook; see the D4a report).
    config.authorize_extra_params = vec![("resource".to_owned(), metadata.resource.clone())];
    config
        .validate_config()
        .map_err(|error| format!("OAuth endpoint configuration refused: {error}"))?;
    Ok(config)
}

/// The `resource` form field for hand-built token and refresh
/// requests (RFC 8707 audience binding; D4b/D5a forms).
pub(crate) fn token_resource_param(metadata: &OAuthMetadata) -> (&'static str, String) {
    ("resource", metadata.resource.clone())
}

/// Exact token binding for one MCP server (D4b): the logical
/// server name its token file stem derives from, the
/// D4a-discovered metadata (canonical resource, issuer, token
/// endpoint), and the client identity paired with that issuer
/// ([`bind_client`]'s outcome). A stored record is usable
/// only when all three match the record's own binding —
/// a changed resource origin, issuer, or client refuses the
/// old bearer instead of redirecting it.
#[derive(Clone)]
pub(crate) struct ServerBinding {
    pub(crate) server_name: String,
    pub(crate) metadata: OAuthMetadata,
    pub(crate) client_id: String,
    pub(crate) client_secret: Option<SecretString>,
}

impl ServerBinding {
    pub(crate) fn new(
        server_name: impl Into<String>,
        metadata: OAuthMetadata,
        client_id: impl Into<String>,
        client_secret: Option<SecretString>,
    ) -> Self {
        Self {
            server_name: server_name.into(),
            metadata,
            client_id: client_id.into(),
            client_secret,
        }
    }
}

impl std::fmt::Debug for ServerBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerBinding")
            .field("server_name", &self.server_name)
            .field("metadata", &self.metadata)
            .field("client_id", &self.client_id)
            .field(
                "client_secret",
                &self.client_secret.as_ref().map(|_| "[redacted]"),
            )
            .finish()
    }
}

/// Agent-side [`hermes_tools::McpHttpAuth`] implementation
/// (D4b): resolves the configured server URL to its
/// [`ServerBinding`] by exact canonical resource match and
/// asks the profile-bound [`storage::McpTokenStore`] for the
/// bearer. A URL with no binding (changed origin, unmanaged
/// server) yields no bearer — tokens are released only to
/// the validated MCP origin they were bound for. No `Debug`:
/// bindings carry a client secret.
pub(crate) struct ProfileMcpHttpAuth {
    store: storage::McpTokenStore,
    bindings: HashMap<String, Arc<ServerBinding>>,
}

impl ProfileMcpHttpAuth {
    /// Bind `bindings` against the store under `profile`,
    /// refreshing over `http` with system DNS pinning.
    pub(crate) fn new(
        profile: impl Into<PathBuf>,
        bindings: Vec<ServerBinding>,
        http: Arc<dyn HttpTransport>,
    ) -> Self {
        Self::with_resolver(profile, bindings, http, system_host_resolver())
    }

    /// [`Self::new`] with an injected DNS resolver (the test
    /// seam for [`HostResolver`]).
    pub(crate) fn with_resolver(
        profile: impl Into<PathBuf>,
        bindings: Vec<ServerBinding>,
        http: Arc<dyn HttpTransport>,
        resolver: Arc<HostResolver>,
    ) -> Self {
        Self {
            store: storage::McpTokenStore::with_resolver(profile, http, resolver),
            bindings: bindings
                .into_iter()
                .map(|binding| (binding.metadata.resource.clone(), Arc::new(binding)))
                .collect(),
        }
    }
}

#[async_trait::async_trait]
impl hermes_tools::McpHttpAuth for ProfileMcpHttpAuth {
    async fn bearer(&self, server_url: &str, after_401: bool) -> Result<Option<String>, String> {
        let Some(parsed) = parse_url(server_url) else {
            return Ok(None);
        };
        let Some(binding) = self.bindings.get(&parsed.canonical()) else {
            return Ok(None);
        };
        self.store
            .bearer_for(binding, after_401, storage::epoch_secs())
            .await
    }
}
