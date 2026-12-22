//! OAuth metadata discovery (plan 08 D4a): protected-resource
//! metadata (RFC 9728) and authorization-server metadata
//! (RFC 8414 with the OpenID Configuration fallback), ported from
//! upstream `tools/mcp/auth/flows.py` `_discover` and
//! `tools/mcp/auth/coordinator.py`
//! (`metadata_issued_by_origin`, `_hermes_prefetched_metadata_names_server`).
//!
//! Order of attempts mirrors upstream: the 401 challenge's
//! `resource_metadata` URL first, then the well-known insertion
//! form (`<origin>/.well-known/oauth-protected-resource<path>`),
//! then the append form. For each advertised authorization
//! server, the RFC 8414 insertion form
//! (`<origin>/.well-known/oauth-authorization-server<path>`),
//! the append form, and finally the appended OpenID
//! Configuration form are tried in that order. The canonical
//! issuer from the document is checked against the advertised
//! server before any endpoint is accepted; the narrow
//! origin-issued relaxation (`metadata_issued_by_origin`) applies
//! only to the derived insertion URL fetched directly, which
//! the no-redirect rule below guarantees. A redirect response
//! at any metadata URL is terminal: no second request is made
//! and the redirect target is never contacted. Every fetch uses
//! capped JSON over pinned DNS answers (no rebinding gap), and
//! metadata requests carry no credential headers.

use std::collections::HashSet;

use hermes_media::{HttpBody, HttpRequest, HttpTransport};
use serde_json::Value;

use super::{
    DestPolicy, HostResolver, MAX_METADATA_BYTES, configured_scopes, issuer_issued_by_origin,
    issuers_match, oauth_config_node, parse_url, pinned_resolutions_for, trim_trailing_slashes,
    validated_endpoint,
};

/// Discovered OAuth binding for one MCP resource: canonical
/// resource, canonical issuer (the authorization-server
/// document's), the PRM-advertised server it was validated
/// against, validated endpoints, and the effective scopes
/// (configured `oauth.scopes` when present, else the
/// protected-resource document's, else the authorization
/// server's).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OAuthMetadata {
    pub resource: String,
    pub issuer: String,
    pub advertised_issuer: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    pub registration_endpoint: Option<String>,
    pub scopes: Vec<String>,
}

/// Optional authorization-server capabilities D5c consumes,
/// carried beside [`OAuthMetadata`] so the D4a/D4b record shape
/// stays unchanged: the RFC 8628 device authorization endpoint
/// (validated), whether the server advertises Client ID Metadata
/// Document support (`client_id_metadata_document_supported`),
/// and the advertised grant types.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct OAuthCapabilities {
    pub device_authorization_endpoint: Option<String>,
    pub client_id_metadata_document_supported: bool,
    pub grant_types_supported: Vec<String>,
}

/// One discovery outcome: the bound metadata plus the optional
/// capabilities the same document advertised.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiscoveredOAuth {
    pub metadata: OAuthMetadata,
    pub capabilities: OAuthCapabilities,
}

/// Discover OAuth metadata for the configured MCP `resource`
/// URL. `challenge` is the raw `WWW-Authenticate` header value
/// from a 401 response, when one was seen. `cfg` is the server
/// config value or its `oauth` node (see
/// `super::oauth_config_node`); only its `scopes`/`scope`
/// entries are consumed here.
pub(crate) async fn discover_oauth(
    http: &dyn HttpTransport,
    resource: &str,
    challenge: Option<&str>,
    cfg: &Value,
) -> Result<OAuthMetadata, String> {
    let resolver = super::system_host_resolver();
    discover_oauth_with_resolver(http, resource, challenge, cfg, &*resolver).await
}

/// Extract the `resource_metadata` parameter from a
/// `WWW-Authenticate` challenge value (RFC 9728 §5.1): quoted
/// strings with backslash escapes and bare tokens both parse;
/// parameter names match case-insensitively. Anything malformed
/// yields `None` (the well-known forms are tried instead).
fn challenge_resource_metadata(challenge: &str) -> Option<String> {
    let bytes = challenge.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        // Skip separators and scheme/token debris up to a name.
        while pos < bytes.len() && !(bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        let name_start = pos;
        while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
            pos += 1;
        }
        if name_start == pos {
            break;
        }
        let name = &challenge[name_start..pos];
        while pos < bytes.len() && bytes[pos] == b' ' {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] != b'=' {
            continue;
        }
        pos += 1;
        while pos < bytes.len() && bytes[pos] == b' ' {
            pos += 1;
        }
        let value = if pos < bytes.len() && bytes[pos] == b'"' {
            pos += 1;
            let mut out = String::new();
            let mut closed = false;
            while pos < bytes.len() {
                match bytes[pos] {
                    b'\\' if pos + 1 < bytes.len() => {
                        out.push(bytes[pos + 1] as char);
                        pos += 2;
                    }
                    b'"' => {
                        closed = true;
                        pos += 1;
                        break;
                    }
                    byte => {
                        out.push(byte as char);
                        pos += 1;
                    }
                }
            }
            if !closed {
                return None;
            }
            out
        } else {
            let value_start = pos;
            while pos < bytes.len() && bytes[pos] != b',' && bytes[pos] != b' ' {
                pos += 1;
            }
            challenge[value_start..pos].to_owned()
        };
        if name.eq_ignore_ascii_case("resource_metadata") && !value.is_empty() {
            return Some(value);
        }
    }
    None
}

/// Protected-resource discovery URLs in upstream order: the
/// challenge URL (when present and parseable), the RFC 9728
/// insertion form, then the append form. Insertion and append
/// coincide for a root resource and deduplicate.
fn prm_discovery_urls(
    resource: &super::ParsedUrl,
    challenge_url: Option<&str>,
) -> Vec<(String, DestPolicy)> {
    let mut urls: Vec<(String, DestPolicy)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |url: String, policy: DestPolicy, urls: &mut Vec<(String, DestPolicy)>| {
        if seen.insert(url.clone()) {
            urls.push((url, policy));
        }
    };
    if let Some(raw) = challenge_url
        && let Some(parsed) = parse_url(raw)
    {
        let policy = if parsed.same_origin(resource) {
            DestPolicy::OwnerOrigin
        } else {
            DestPolicy::PublicOnly
        };
        push(raw.trim().to_owned(), policy, &mut urls);
    }
    let path = resource.path.trim_end_matches('/');
    push(
        format!(
            "{}/.well-known/oauth-protected-resource{}",
            resource.origin(),
            path
        ),
        DestPolicy::OwnerOrigin,
        &mut urls,
    );
    push(
        format!(
            "{}/.well-known/oauth-protected-resource",
            resource.canonical()
        ),
        DestPolicy::OwnerOrigin,
        &mut urls,
    );
    urls
}

/// Authorization-server discovery URLs for one advertised
/// server in upstream order: RFC 8414 insertion form, append
/// form, then the appended OpenID Configuration form (the
/// SDK's final URL, per upstream coordinator notes).
fn asm_discovery_urls(advertised: &super::ParsedUrl) -> Vec<String> {
    let mut urls: Vec<String> = Vec::new();
    let push = |url: String, urls: &mut Vec<String>| {
        if !urls.contains(&url) {
            urls.push(url);
        }
    };
    let path = advertised.path.trim_end_matches('/');
    push(
        format!(
            "{}/.well-known/oauth-authorization-server{}",
            advertised.origin(),
            path
        ),
        &mut urls,
    );
    push(
        format!(
            "{}/.well-known/oauth-authorization-server",
            advertised.canonical()
        ),
        &mut urls,
    );
    push(
        format!(
            "{}/.well-known/openid-configuration",
            advertised.canonical()
        ),
        &mut urls,
    );
    urls
}

fn doc_string(doc: &Value, key: &str) -> Option<String> {
    doc.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

/// Percent-decode one level of `%XX` escapes (invalid escapes
/// pass through verbatim) — enough to compare spellings like
/// Entra's `%7Btenantid%7D` template issuer.
fn percent_decode_once(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut pos = 0;
    while pos < bytes.len() {
        if bytes[pos] == b'%'
            && pos + 2 < bytes.len()
            && let Ok(byte) = u8::from_str_radix(
                std::str::from_utf8(&bytes[pos + 1..pos + 3]).unwrap_or(""),
                16,
            )
        {
            out.push(byte);
            pos += 3;
        } else {
            out.push(bytes[pos]);
            pos += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Entra multi-tenant template acceptance (upstream
/// `entra_issuer_template_matches`, D5c): the advertised server
/// is exactly one of the two Entra multi-tenant endpoints and
/// the document issuer is exactly the `{tenantid}` template on
/// that host. Both spellings (raw braces, percent-encoded) are
/// accepted; nothing else widens the exact issuer check.
fn entra_template_matches(document_issuer: &str, advertised_raw: &str) -> bool {
    let advertised = trim_trailing_slashes(advertised_raw.trim());
    if advertised != "https://login.microsoftonline.com/common/v2.0"
        && advertised != "https://login.microsoftonline.com/organizations/v2.0"
    {
        return false;
    }
    let issued = percent_decode_once(document_issuer.trim());
    trim_trailing_slashes(&issued) == "https://login.microsoftonline.com/{tenantid}/v2.0"
}

fn doc_string_list(doc: &Value, key: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(list) = doc.get(key).and_then(Value::as_array) {
        for item in list {
            if let Some(value) = item.as_str().map(str::trim).filter(|v| !v.is_empty())
                && !out.contains(&value.to_owned())
            {
                out.push(value.to_owned());
            }
        }
    }
    out
}

/// One metadata fetch outcome. `Terminal` (a redirect response)
/// aborts the whole discovery: no second request is made.
enum FetchError {
    Terminal(String),
    Failed(String),
}

/// Fetch one metadata URL as a capped JSON object over pinned
/// DNS. No credential headers are ever sent. Failures are
/// operation-plus-status strings only; response bodies, redirect
/// targets, and transport details never surface.
async fn fetch_metadata_json(
    http: &dyn HttpTransport,
    url: &str,
    parsed: &super::ParsedUrl,
    policy: DestPolicy,
    resolver: &HostResolver,
    operation: &str,
) -> Result<Value, FetchError> {
    let pins = pinned_resolutions_for(parsed, policy, resolver)
        .await
        .map_err(|error| FetchError::Failed(format!("{operation}: {error}")))?;
    let req = HttpRequest {
        method: "GET".to_owned(),
        url: url.to_owned(),
        headers: vec![("accept".to_owned(), "application/json".to_owned())],
        body: HttpBody::Empty,
    };
    let resp = http
        .execute_pinned_limited(&req, pins, MAX_METADATA_BYTES)
        .await
        .map_err(|_| FetchError::Failed(format!("{operation} failed")))?;
    if (300..400).contains(&resp.status) {
        return Err(FetchError::Terminal(format!(
            "{operation} failed (HTTP {})",
            resp.status
        )));
    }
    if !(200..300).contains(&resp.status) {
        return Err(FetchError::Failed(format!(
            "{operation} failed (HTTP {})",
            resp.status
        )));
    }
    if resp.body.len() > MAX_METADATA_BYTES {
        return Err(FetchError::Failed(format!(
            "{operation} failed (response too large)"
        )));
    }
    let doc: Value = serde_json::from_slice(&resp.body)
        .map_err(|_| FetchError::Failed(format!("{operation} failed (invalid JSON)")))?;
    if !doc.is_object() {
        return Err(FetchError::Failed(format!(
            "{operation} failed (invalid response)"
        )));
    }
    Ok(doc)
}

/// [`discover_oauth`] with an injected DNS resolver (the test
/// seam for [`HostResolver`]).
pub(crate) async fn discover_oauth_with_resolver(
    http: &dyn HttpTransport,
    resource: &str,
    challenge: Option<&str>,
    cfg: &Value,
    resolver: &HostResolver,
) -> Result<OAuthMetadata, String> {
    Ok(
        discover_oauth_full_with_resolver(http, resource, challenge, cfg, resolver)
            .await?
            .metadata,
    )
}

/// [`discover_oauth_with_resolver`] keeping the optional
/// capabilities (device endpoint, CIMD advertisement, grant
/// types) from the accepted document beside the metadata.
pub(crate) async fn discover_oauth_full_with_resolver(
    http: &dyn HttpTransport,
    resource: &str,
    challenge: Option<&str>,
    cfg: &Value,
    resolver: &HostResolver,
) -> Result<DiscoveredOAuth, String> {
    let resource_url = parse_url(resource)
        .filter(|parsed| parsed.query.is_none())
        .ok_or_else(|| "OAuth discovery failed: invalid resource URL".to_owned())?;
    if resource_url.scheme != "https" && !resource_url.has_loopback_literal_host() {
        return Err("OAuth discovery failed: resource URL must use HTTPS".to_owned());
    }
    let canonical_resource = resource_url.canonical();
    let config_scopes = configured_scopes(oauth_config_node(cfg));
    let challenge_url = challenge.and_then(challenge_resource_metadata);

    // Phase 1: protected-resource metadata. A document naming a
    // different resource is terminal (upstream
    // `_validate_resource_match`); ordinary fetch failures fall
    // through to the next URL form.
    let mut failures: Vec<String> = Vec::new();
    let mut protected: Option<Value> = None;
    for (url, policy) in prm_discovery_urls(&resource_url, challenge_url.as_deref()) {
        let parsed = parse_url(&url).expect("generated discovery URL parses");
        match fetch_metadata_json(
            http,
            &url,
            &parsed,
            policy,
            resolver,
            "protected resource metadata",
        )
        .await
        {
            Ok(doc) => {
                let named = doc_string(&doc, "resource")
                    .and_then(|raw| parse_url(&raw).map(|parsed| parsed.canonical()));
                match named {
                    Some(named) if named == canonical_resource => {
                        protected = Some(doc);
                        break;
                    }
                    Some(_) => {
                        return Err("protected resource metadata resource mismatch".to_owned());
                    }
                    None => failures
                        .push("protected resource metadata failed (invalid response)".to_owned()),
                }
            }
            Err(FetchError::Terminal(message)) => return Err(message),
            Err(FetchError::Failed(message)) => failures.push(message),
        }
    }

    // Advertised authorization servers: the PRM list when a
    // document was accepted, else the resource origin itself
    // (the no-PRM fallback, whose issuer must then live on the
    // resource origin — checked in phase 2).
    let (advertised_servers, prm_scopes, no_prm) = match &protected {
        Some(doc) => {
            let servers: Vec<String> = doc_string_list(doc, "authorization_servers")
                .into_iter()
                .filter(|raw| {
                    parse_url(raw).is_some_and(|parsed| {
                        parsed.scheme == "https" || parsed.has_loopback_literal_host()
                    })
                })
                .collect();
            if servers.is_empty() {
                return Err(
                    "protected resource metadata names no supported authorization server"
                        .to_owned(),
                );
            }
            (servers, doc_string_list(doc, "scopes_supported"), false)
        }
        None => (vec![resource_url.origin()], Vec::new(), true),
    };

    // Phase 2: authorization-server metadata per advertised
    // server. The canonical issuer is checked against the
    // advertised server before any endpoint is accepted; a
    // mismatched document fails that server (the next
    // advertised server is tried), never the whole discovery.
    for advertised_raw in &advertised_servers {
        let Some(advertised) = parse_url(advertised_raw) else {
            failures.push("authorization server metadata failed (invalid response)".to_owned());
            continue;
        };
        let policy = if no_prm || advertised.same_origin(&resource_url) {
            DestPolicy::OwnerOrigin
        } else {
            DestPolicy::PublicOnly
        };
        for asm_url in asm_discovery_urls(&advertised) {
            let parsed = parse_url(&asm_url).expect("generated discovery URL parses");
            let doc = match fetch_metadata_json(
                http,
                &asm_url,
                &parsed,
                policy,
                resolver,
                "authorization server metadata",
            )
            .await
            {
                Ok(doc) => doc,
                Err(FetchError::Terminal(message)) => return Err(message),
                Err(FetchError::Failed(message)) => {
                    failures.push(message);
                    continue;
                }
            };
            let Some(document_issuer) = doc_string(&doc, "issuer") else {
                failures.push("authorization server metadata failed (invalid response)".to_owned());
                break;
            };
            let issuer_ok = if no_prm {
                // No-PRM fallback binds the document to the
                // resource origin (upstream prefetch rule).
                parse_url(&document_issuer).is_some_and(|issuer| issuer.same_origin(&resource_url))
            } else {
                issuers_match(&document_issuer, advertised_raw)
                    || issuer_issued_by_origin(&advertised, &document_issuer, &asm_url)
                    || entra_template_matches(&document_issuer, advertised_raw)
            };
            if !issuer_ok {
                failures.push("authorization server metadata issuer mismatch".to_owned());
                break;
            }
            let endpoints = (
                doc_string(&doc, "authorization_endpoint").and_then(|raw| validated_endpoint(&raw)),
                doc_string(&doc, "token_endpoint").and_then(|raw| validated_endpoint(&raw)),
            );
            let (authorization_endpoint, token_endpoint) = match endpoints {
                (Some(auth), Some(token)) => (auth, token),
                _ => {
                    failures
                        .push("authorization server metadata failed (invalid endpoint)".to_owned());
                    break;
                }
            };
            let registration_endpoint =
                doc_string(&doc, "registration_endpoint").and_then(|raw| validated_endpoint(&raw));
            let scopes = if !config_scopes.is_empty() {
                config_scopes.clone()
            } else if !prm_scopes.is_empty() {
                prm_scopes.clone()
            } else {
                doc_string_list(&doc, "scopes_supported")
            };
            return Ok(DiscoveredOAuth {
                metadata: OAuthMetadata {
                    resource: canonical_resource,
                    issuer: trim_trailing_slashes(&document_issuer).to_owned(),
                    advertised_issuer: trim_trailing_slashes(advertised_raw).to_owned(),
                    authorization_endpoint,
                    token_endpoint,
                    registration_endpoint,
                    scopes,
                },
                capabilities: OAuthCapabilities {
                    device_authorization_endpoint: doc_string(
                        &doc,
                        "device_authorization_endpoint",
                    )
                    .and_then(|raw| validated_endpoint(&raw)),
                    client_id_metadata_document_supported: doc
                        .get("client_id_metadata_document_supported")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    grant_types_supported: doc_string_list(&doc, "grant_types_supported"),
                },
            });
        }
    }
    let detail = if failures.is_empty() {
        "no metadata document found".to_owned()
    } else {
        failures.join("; ")
    };
    Err(format!(
        "authorization server metadata discovery failed: {detail}"
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::net::IpAddr;
    use std::sync::{Arc, Mutex};

    use hermes_media::transport::PinnedResolutions;
    use hermes_media::{HttpRequest, HttpResponse, HttpTransport};
    use hermes_providers::oauth_pkce::ExposeSecret;
    use serde_json::{Value, json};

    use super::*;
    use crate::turn_factory::mcp_oauth::{
        ClientBinding, bind_client, pkce_config, register_dynamic_client_with_resolver,
        token_resource_param,
    };

    const RESOURCE: &str = "https://mcp.example.com/mcp";
    const PRM_URL: &str = "https://mcp.example.com/.well-known/oauth-protected-resource/mcp";
    const ISSUER: &str = "https://auth.example.com";
    const ASM_URL: &str = "https://auth.example.com/.well-known/oauth-authorization-server";

    /// Fake transport keyed by exact URL. Records every request
    /// and every pin set; unrouted URLs answer 404.
    #[derive(Default)]
    struct FakeTransport {
        routes: HashMap<String, HttpResponse>,
        requests: Mutex<Vec<HttpRequest>>,
        pinned: Mutex<Vec<PinnedResolutions>>,
    }

    impl FakeTransport {
        fn new(routes: Vec<(&str, HttpResponse)>) -> Self {
            Self {
                routes: routes
                    .into_iter()
                    .map(|(url, resp)| (url.to_owned(), resp))
                    .collect(),
                ..Self::default()
            }
        }

        fn lookup(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            Ok(self
                .routes
                .get(&req.url)
                .cloned()
                .unwrap_or_else(|| json_response(404, json!({"error": "not_found"}))))
        }

        fn urls(&self) -> Vec<String> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .map(|req| req.url.clone())
                .collect()
        }

        fn assert_no_credential_headers(&self) {
            for req in self.requests.lock().unwrap().iter() {
                for (name, _) in &req.headers {
                    let lower = name.to_ascii_lowercase();
                    assert!(
                        !matches!(
                            lower.as_str(),
                            "authorization" | "cookie" | "api-key" | "x-api-key"
                        ),
                        "metadata request to {} carried a credential header: {name}",
                        req.url
                    );
                }
            }
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeTransport {
        async fn execute(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.lookup(req)
        }

        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
        ) -> hermes_media::Result<HttpResponse> {
            self.pinned.lock().unwrap().push(resolutions);
            self.lookup(req)
        }
    }

    fn json_response(status: u16, body: Value) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: serde_json::to_vec(&body).unwrap(),
        }
    }

    fn redirect_response(location: &str) -> HttpResponse {
        HttpResponse {
            status: 302,
            headers: vec![("location".to_owned(), location.to_owned())],
            body: Vec::new(),
        }
    }

    fn prm_response(resource_field: &str) -> HttpResponse {
        json_response(
            200,
            json!({
                "resource": resource_field,
                "authorization_servers": [ISSUER],
                "scopes_supported": ["tools:read"],
            }),
        )
    }

    fn asm_response(issuer_field: &str) -> HttpResponse {
        json_response(
            200,
            json!({
                "issuer": issuer_field,
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "registration_endpoint": "https://auth.example.com/register",
                "scopes_supported": ["tools:read", "offline_access"],
                "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"],
            }),
        )
    }

    /// Fixed-answer resolver: named hosts get their configured
    /// addresses, everything else answers one public address.
    fn fake_resolver(answers: &[(&str, &str)]) -> Arc<super::super::HostResolver> {
        let map: HashMap<String, Vec<IpAddr>> = answers
            .iter()
            .map(|(host, ip)| (host.to_string(), vec![ip.parse().unwrap()]))
            .collect();
        Arc::new(move |host: String| {
            let map = map.clone();
            Box::pin(async move {
                Ok(map
                    .get(&host)
                    .cloned()
                    .unwrap_or_else(|| vec!["93.184.216.34".parse().unwrap()]))
            })
        })
    }

    #[tokio::test]
    async fn oauth_resource_and_issuer_are_bound() {
        let challenge = Some(format!(
            "Bearer resource_metadata=\"{PRM_URL}\", scope=\"tools:read\""
        ));
        let cfg =
            json!({"oauth": {"client_id": "cfg-client", "scopes": ["tools:read", "tools:write"]}});

        // Happy path: challenge PRM (trailing-slash resource
        // canonicalizes to the configured resource), matching
        // issuer, configured client bound to that issuer.
        let http = FakeTransport::new(vec![
            (PRM_URL, prm_response("https://mcp.example.com/mcp/")),
            (ASM_URL, asm_response(ISSUER)),
        ]);
        let resolver = fake_resolver(&[]);
        let metadata =
            discover_oauth_with_resolver(&http, RESOURCE, challenge.as_deref(), &cfg, &*resolver)
                .await
                .expect("discovery binds resource and issuer");
        assert_eq!(metadata.resource, RESOURCE);
        assert_eq!(metadata.issuer, ISSUER);
        assert_eq!(metadata.advertised_issuer, ISSUER);
        assert_eq!(
            metadata.authorization_endpoint,
            "https://auth.example.com/authorize"
        );
        assert_eq!(metadata.token_endpoint, "https://auth.example.com/token");
        assert_eq!(
            metadata.registration_endpoint.as_deref(),
            Some("https://auth.example.com/register")
        );
        // Configured scopes win over both documents.
        assert_eq!(metadata.scopes, ["tools:read", "tools:write"]);
        http.assert_no_credential_headers();
        // Every fetch ran pinned, including the auth host.
        {
            let pinned = http.pinned.lock().unwrap();
            assert!(
                pinned
                    .iter()
                    .flatten()
                    .any(|(host, _)| host == "auth.example.com"),
                "authorization-server fetch must be DNS-pinned: {pinned:?}"
            );
        }

        let binding = bind_client(&metadata, &cfg, None, "http://127.0.0.1:8765/callback")
            .expect("configured client binds");
        match &binding {
            ClientBinding::Explicit {
                client_id,
                client_secret,
                issuer,
            } => {
                assert_eq!(client_id, "cfg-client");
                assert!(client_secret.is_none());
                assert_eq!(issuer, ISSUER);
            }
            other => panic!("expected explicit binding, got {other:?}"),
        }

        let pkce = pkce_config(&metadata, "cfg-client", None).expect("pkce config builds");
        pkce.validate_config().expect("pkce config validates");
        assert_eq!(pkce.auth_url, metadata.authorization_endpoint);
        assert_eq!(pkce.token_url, metadata.token_endpoint);
        assert_eq!(
            pkce.authorize_extra_params,
            [("resource".to_owned(), RESOURCE.to_owned())]
        );
        assert_eq!(pkce.allowed_hosts, ["https://auth.example.com"]);
        assert_eq!(
            token_resource_param(&metadata),
            ("resource", RESOURCE.to_owned())
        );

        // Issuer mismatch: endpoints of a document naming a
        // different issuer are never accepted, and the error
        // carries the operation only (no advertised issuer echo).
        let http = FakeTransport::new(vec![
            (PRM_URL, prm_response(RESOURCE)),
            (ASM_URL, asm_response("https://evil.example.com")),
        ]);
        let err =
            discover_oauth_with_resolver(&http, RESOURCE, challenge.as_deref(), &cfg, &*resolver)
                .await
                .expect_err("issuer mismatch must fail closed");
        assert!(
            err.contains("authorization server metadata"),
            "error names the operation: {err}"
        );
        assert!(
            !err.contains("evil.example.com"),
            "error must not echo the mismatched issuer: {err}"
        );
        http.assert_no_credential_headers();

        // Resource mismatch: a PRM document for another resource
        // is terminal before any authorization-server fetch.
        let http = FakeTransport::new(vec![
            (PRM_URL, prm_response("https://mcp.example.com/other")),
            (ASM_URL, asm_response(ISSUER)),
        ]);
        let err =
            discover_oauth_with_resolver(&http, RESOURCE, challenge.as_deref(), &cfg, &*resolver)
                .await
                .expect_err("resource mismatch must fail closed");
        assert!(err.contains("resource mismatch"), "{err}");
        assert!(
            http.urls()
                .iter()
                .all(|url| url.contains("oauth-protected-resource")),
            "no authorization-server fetch after resource mismatch: {:?}",
            http.urls()
        );
    }

    #[tokio::test]
    async fn oauth_metadata_refuses_redirect_and_private_destination() {
        let cfg = json!({"oauth": {}});
        let resolver = fake_resolver(&[]);

        // Redirect: the well-known PRM URL answers 302 to an
        // unchecked origin. Discovery fails with status +
        // operation, makes no second request, and never contacts
        // the redirect target.
        let http = FakeTransport::new(vec![(
            PRM_URL,
            redirect_response("https://evil.example/steal"),
        )]);
        let err = discover_oauth_with_resolver(&http, RESOURCE, None, &cfg, &*resolver)
            .await
            .expect_err("redirect must fail closed");
        assert!(err.contains("302"), "error carries the status: {err}");
        assert!(err.contains("protected resource"), "{err}");
        assert_eq!(http.urls(), [PRM_URL]);
        http.assert_no_credential_headers();

        // Private destination: PRM advertises an authorization
        // server whose DNS answer is private. No request is made
        // to it at all.
        let http = FakeTransport::new(vec![(
            PRM_URL,
            json_response(
                200,
                json!({
                    "resource": RESOURCE,
                    "authorization_servers": ["https://internal.example.com"],
                }),
            ),
        )]);
        let resolver = fake_resolver(&[("internal.example.com", "10.0.0.5")]);
        let err = discover_oauth_with_resolver(&http, RESOURCE, None, &cfg, &*resolver)
            .await
            .expect_err("private destination must fail closed");
        assert!(err.contains("refused"), "{err}");
        assert_eq!(http.urls(), [PRM_URL]);
        http.assert_no_credential_headers();
    }

    fn literal_metadata() -> OAuthMetadata {
        OAuthMetadata {
            resource: RESOURCE.to_owned(),
            issuer: ISSUER.to_owned(),
            advertised_issuer: ISSUER.to_owned(),
            authorization_endpoint: "https://auth.example.com/authorize".to_owned(),
            token_endpoint: "https://auth.example.com/token".to_owned(),
            registration_endpoint: Some("https://auth.example.com/register".to_owned()),
            scopes: vec!["tools:read".to_owned()],
        }
    }

    #[tokio::test]
    async fn oauth_registration_uses_validated_endpoint_once() {
        let metadata = literal_metadata();
        let cfg = json!({"oauth": {}});
        let resolver = fake_resolver(&[]);

        match bind_client(&metadata, &cfg, None, "http://127.0.0.1:8765/callback")
            .expect("dynamic binding")
        {
            ClientBinding::Dynamic {
                endpoint,
                issuer,
                request,
            } => {
                assert_eq!(endpoint, "https://auth.example.com/register");
                assert_eq!(issuer, ISSUER);
                assert_eq!(request["token_endpoint_auth_method"], "none");
                assert!(request.get("client_secret").is_none());
                assert!(request.get("client_id").is_none());
                assert_eq!(
                    request["redirect_uris"],
                    json!(["http://127.0.0.1:8765/callback"])
                );
            }
            other => panic!("expected dynamic binding, got {other:?}"),
        }

        let http = FakeTransport::new(vec![(
            "https://auth.example.com/register",
            json_response(
                201,
                json!({"client_id": "dyn-1", "client_secret": "dyn-secret"}),
            ),
        )]);
        let registered = register_dynamic_client_with_resolver(
            &http,
            &metadata,
            &cfg,
            "http://127.0.0.1:8765/callback",
            &*resolver,
        )
        .await
        .expect("registration succeeds at the validated endpoint");
        assert_eq!(registered.client_id, "dyn-1");
        assert_eq!(
            registered
                .client_secret
                .as_ref()
                .map(|secret| secret.expose_secret()),
            Some("dyn-secret")
        );
        assert_eq!(registered.issuer, ISSUER);
        {
            let requests = http.requests.lock().unwrap();
            assert_eq!(requests.len(), 1, "registration posts exactly once");
            assert_eq!(requests[0].method, "POST");
            assert_eq!(requests[0].url, "https://auth.example.com/register");
        }

        // A redirect from the registration endpoint is terminal:
        // one POST, no retry anywhere else.
        let http = FakeTransport::new(vec![(
            "https://auth.example.com/register",
            redirect_response("https://evil.example/register"),
        )]);
        let err = register_dynamic_client_with_resolver(
            &http,
            &metadata,
            &cfg,
            "http://127.0.0.1:8765/callback",
            &*resolver,
        )
        .await
        .expect_err("registration redirect must fail closed");
        assert!(err.contains("302"), "{err}");
        assert_eq!(http.requests.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn oauth_configured_secret_never_sent_when_issuer_binding_differs() {
        let metadata = literal_metadata();
        let cfg = json!({"oauth": {"client_id": "cfg-1", "client_secret": "cfg-secret"}});

        // Bound to another issuer: the configured secret stays
        // home and the client re-registers dynamically instead.
        match bind_client(
            &metadata,
            &cfg,
            Some("https://other.example.com"),
            "http://127.0.0.1:8765/callback",
        )
        .expect("dynamic fallback binding")
        {
            ClientBinding::Dynamic { request, .. } => {
                let rendered = request.to_string();
                assert!(!rendered.contains("cfg-secret"), "{rendered}");
                assert!(!rendered.contains("cfg-1"), "{rendered}");
            }
            other => panic!("expected dynamic binding, got {other:?}"),
        }

        // Bound to this issuer (trailing slash tolerated): the
        // explicit client carries its secret.
        match bind_client(
            &metadata,
            &cfg,
            Some("https://auth.example.com/"),
            "http://127.0.0.1:8765/callback",
        )
        .expect("explicit binding")
        {
            ClientBinding::Explicit { client_secret, .. } => {
                assert_eq!(
                    client_secret.as_ref().map(|secret| secret.expose_secret()),
                    Some("cfg-secret")
                );
            }
            other => panic!("expected explicit binding, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn entra_tenant_template_issuer_is_accepted() {
        const ENTRA: &str = "https://login.microsoftonline.com/common/v2.0";
        const ENTRA_ASM_URL: &str =
            "https://login.microsoftonline.com/.well-known/oauth-authorization-server/common/v2.0";
        const TEMPLATE: &str = "https://login.microsoftonline.com/{tenantid}/v2.0";
        let cfg = json!({"oauth": {}});
        let resolver = fake_resolver(&[]);

        let prm = json_response(
            200,
            json!({
                "resource": RESOURCE,
                "authorization_servers": [ENTRA],
                "scopes_supported": ["tools:read"],
            }),
        );
        let asm = json_response(
            200,
            json!({
                "issuer": TEMPLATE,
                "authorization_endpoint": "https://login.microsoftonline.com/authorize",
                "token_endpoint": "https://login.microsoftonline.com/token",
                "device_authorization_endpoint":
                    "https://login.microsoftonline.com/device",
                "client_id_metadata_document_supported": true,
                "grant_types_supported": ["urn:ietf:params:oauth:grant-type:device_code"],
            }),
        );
        let http = FakeTransport::new(vec![(PRM_URL, prm), (ENTRA_ASM_URL, asm)]);
        let metadata = discover_oauth_with_resolver(&http, RESOURCE, None, &cfg, &*resolver)
            .await
            .expect("entra template issuer accepted for common endpoint");
        assert_eq!(metadata.issuer, TEMPLATE);
        assert_eq!(metadata.advertised_issuer, ENTRA);

        // The same template document under an unrelated advertised
        // server still fails the exact issuer check.
        let prm = FakeTransport::new(vec![
            (PRM_URL, prm_response(RESOURCE)),
            (
                ASM_URL,
                json_response(
                    200,
                    json!({
                        "issuer": TEMPLATE,
                        "authorization_endpoint": "https://auth.example.com/authorize",
                        "token_endpoint": "https://auth.example.com/token",
                    }),
                ),
            ),
        ]);
        let err = discover_oauth_with_resolver(&prm, RESOURCE, None, &cfg, &*resolver)
            .await
            .expect_err("template issuer under foreign advertised server must fail");
        assert!(err.contains("issuer mismatch"), "{err}");
    }
}
