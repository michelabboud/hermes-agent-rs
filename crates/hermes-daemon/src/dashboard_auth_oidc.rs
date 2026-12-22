//! Dashboard IdP exchange (06-D7a): pinned OIDC endpoints,
//! authorization URLs, and code exchange for the Nous Portal
//! and self-hosted providers. Tokens validate through D6;
//! failures are value-free [`AuthError`]s — endpoints and
//! provider responses never reach logs or errors.

// D7b calls `endpoints`/`authorize_url`/`exchange_code`; until
// then tests exercise the module.
#![allow(dead_code)]

use base64::Engine as _;
use serde_json::{Map, Value};

use crate::dashboard_auth::{AuthError, Identity, OAuthSettings};
use crate::dashboard_auth_jwt::{JwtPolicy, verify_jwt};

/// Verified IdP endpoints: same-origin HTTPS URLs plus the
/// advertised client authentication methods. No `Debug`:
/// endpoints stay out of logs.
pub(crate) struct Endpoints {
    issuer: reqwest::Url,
    authorization_endpoint: reqwest::Url,
    token_endpoint: reqwest::Url,
    jwks_uri: reqwest::Url,
    client_auth: Vec<String>,
}

/// Upstream refresh grant: private fields, no `Debug`, never logged.
#[derive(Clone, PartialEq)]
pub(crate) struct UpstreamGrant {
    provider: &'static str,
    refresh_token: String,
}

#[cfg(test)]
impl UpstreamGrant {
    /// Canned grant for renewal tests.
    pub(crate) fn for_tests(provider: &'static str, refresh_token: &str) -> Self {
        UpstreamGrant {
            provider,
            refresh_token: refresh_token.to_owned(),
        }
    }
}

/// Normalized login proof: D6 identity, unadjusted expiry, and
/// the upstream grant when the IdP issued a refresh token.
pub(crate) struct LoginProof {
    pub identity: Identity,
    pub expiry: u64,
    pub upstream: Option<UpstreamGrant>,
}

/// Nous Portal endpoint paths under the configured portal URL.
const NOUS_AUTHORIZE_PATH: &str = "/oauth/authorize";
const NOUS_TOKEN_PATH: &str = "/api/oauth/token";
const NOUS_JWKS_PATH: &str = "/.well-known/jwks.json";
/// Nous authorization scope: exactly this string.
const NOUS_SCOPE: &str = "agent_dashboard:access";
/// Self-hosted discovery document path under the issuer.
const DISCOVERY_PATH: &str = "/.well-known/openid-configuration";

/// Per-call IdP timeout, seconds.
const IDP_TIMEOUT_SECS: u64 = 10;
/// Largest accepted IdP response body, bytes.
const MAX_IDP_BYTES: usize = 64 * 1024;

/// One IdP HTTP round trip: status plus the bounded body.
#[derive(Clone)]
struct IdpResponse {
    status: u16,
    body: Vec<u8>,
}

/// Transport failure: the IdP never produced an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpError {
    /// Outage, timeout, or unreadable stream: Unavailable.
    Transport,
    /// Past the 64 KiB cap: refused payload, Invalid.
    TooLong,
}

/// Injectable IdP transport: production sends through reqwest;
/// tests capture requests and replay fixtures.
trait HttpExecutor: Send + Sync {
    async fn get(&self, url: &reqwest::Url) -> Result<IdpResponse, HttpError>;
    async fn post_form(
        &self,
        url: &reqwest::Url,
        authorization: Option<String>,
        headers: Vec<(String, String)>,
        form: Vec<(String, String)>,
    ) -> Result<IdpResponse, HttpError>;
}

/// Production executor: no redirects, 10 s per call, 64 KiB cap.
struct ReqwestExecutor {
    client: reqwest::Client,
}

impl ReqwestExecutor {
    fn shared() -> &'static Self {
        static INSTANCE: std::sync::OnceLock<ReqwestExecutor> = std::sync::OnceLock::new();
        INSTANCE.get_or_init(|| ReqwestExecutor {
            client: reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(std::time::Duration::from_secs(IDP_TIMEOUT_SECS))
                .build()
                .expect("idp client builds"),
        })
    }
}

/// Read a response body bounded at 64 KiB: a lying
/// content-length precheck plus chunked accumulation, so a
/// close-delimited flood cannot grow past the cap.
async fn read_bounded(response: reqwest::Response) -> Result<Vec<u8>, HttpError> {
    use futures::StreamExt as _;
    if response
        .content_length()
        .is_some_and(|len| len > MAX_IDP_BYTES as u64)
    {
        return Err(HttpError::TooLong);
    }
    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| HttpError::Transport)?;
        if body.len() + chunk.len() > MAX_IDP_BYTES {
            return Err(HttpError::TooLong);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

impl HttpExecutor for ReqwestExecutor {
    async fn get(&self, url: &reqwest::Url) -> Result<IdpResponse, HttpError> {
        let response = self
            .client
            .get(url.clone())
            .send()
            .await
            .map_err(|_| HttpError::Transport)?;
        let status = response.status().as_u16();
        let body = read_bounded(response).await?;
        Ok(IdpResponse { status, body })
    }

    async fn post_form(
        &self,
        url: &reqwest::Url,
        authorization: Option<String>,
        headers: Vec<(String, String)>,
        form: Vec<(String, String)>,
    ) -> Result<IdpResponse, HttpError> {
        let mut request = self.client.post(url.clone());
        if let Some(authorization) = authorization {
            request = request.header(reqwest::header::AUTHORIZATION, authorization);
        }
        for (name, value) in &headers {
            request = request.header(name.as_str(), value.as_str());
        }
        let response = request
            .form(&form)
            .send()
            .await
            .map_err(|_| HttpError::Transport)?;
        let status = response.status().as_u16();
        let body = read_bounded(response).await?;
        Ok(IdpResponse { status, body })
    }
}

/// `application/x-www-form-urlencoded` encoding: alphanumerics
/// plus `*`, `-`, `.`, `_` stay, space becomes `+`, everything
/// else percent-encodes (bytes, uppercase hex).
fn form_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'*' | b'-' | b'.' | b'_') {
            out.push(byte as char);
        } else if byte == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Resolve a provider's endpoints: fixed Nous Portal paths, or
/// fetched and pinned self-hosted discovery.
pub(crate) async fn endpoints(cfg: &OAuthSettings) -> Result<Endpoints, AuthError> {
    endpoints_with(cfg, ReqwestExecutor::shared()).await
}

async fn endpoints_with(
    cfg: &OAuthSettings,
    executor: &impl HttpExecutor,
) -> Result<Endpoints, AuthError> {
    if cfg.is_nous() {
        return nous_endpoints(cfg);
    }
    let issuer = cfg.issuer().ok_or(AuthError::Invalid)?;
    let base = issuer.trim_end_matches('/');
    let url =
        reqwest::Url::parse(&format!("{base}{DISCOVERY_PATH}")).map_err(|_| AuthError::Invalid)?;
    let response = executor.get(&url).await.map_err(map_http_fault)?;
    check_status(response.status)?;
    let doc: serde_json::Value =
        serde_json::from_slice(&response.body).map_err(|_| AuthError::Invalid)?;
    let doc = doc.as_object().ok_or(AuthError::Invalid)?;
    hosted_endpoints(issuer, doc)
}

/// Fixed Nous Portal endpoints: no discovery fetch. No client
/// secret exists, so no auth method is advertised.
fn nous_endpoints(cfg: &OAuthSettings) -> Result<Endpoints, AuthError> {
    let portal = cfg.portal_url().ok_or(AuthError::Invalid)?;
    let base = portal.as_str().trim_end_matches('/');
    let mut issuer = reqwest::Url::parse(base).map_err(|_| AuthError::Invalid)?;
    let authorization_endpoint = reqwest::Url::parse(&format!("{base}{NOUS_AUTHORIZE_PATH}"))
        .map_err(|_| AuthError::Invalid)?;
    let token_endpoint =
        reqwest::Url::parse(&format!("{base}{NOUS_TOKEN_PATH}")).map_err(|_| AuthError::Invalid)?;
    let jwks_uri =
        reqwest::Url::parse(&format!("{base}{NOUS_JWKS_PATH}")).map_err(|_| AuthError::Invalid)?;
    // The D6 issuer is the portal origin itself.
    issuer.set_path("/");
    Ok(Endpoints {
        issuer,
        authorization_endpoint,
        token_endpoint,
        jwks_uri,
        client_auth: Vec::new(),
    })
}

/// Pin a discovery document: same configured issuer and three
/// same-origin HTTPS endpoints. Cross-origin deployments refuse.
fn hosted_endpoints(issuer: &str, doc: &Map<String, Value>) -> Result<Endpoints, AuthError> {
    let advertised = doc
        .get("issuer")
        .and_then(Value::as_str)
        .ok_or(AuthError::Invalid)?;
    if advertised.trim_end_matches('/') != issuer.trim_end_matches('/') {
        return Err(AuthError::Invalid);
    }
    let base = reqwest::Url::parse(issuer).map_err(|_| AuthError::Invalid)?;
    let claim = |key: &str| {
        doc.get(key)
            .and_then(Value::as_str)
            .ok_or(AuthError::Invalid)
    };
    let authorization_endpoint = pinned_endpoint(&base, claim("authorization_endpoint")?)?;
    let token_endpoint = pinned_endpoint(&base, claim("token_endpoint")?)?;
    let jwks_uri = pinned_endpoint(&base, claim("jwks_uri")?)?;
    let client_auth = match doc.get("token_endpoint_auth_methods_supported") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(methods)) => methods
            .iter()
            .map(|method| method.as_str().ok_or(AuthError::Invalid).map(str::to_owned))
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(AuthError::Invalid),
    };
    Ok(Endpoints {
        issuer: base,
        authorization_endpoint,
        token_endpoint,
        jwks_uri,
        client_auth,
    })
}

/// One pinned endpoint: HTTPS, same origin as the issuer, no
/// userinfo, fragment, backslash, or whitespace.
fn pinned_endpoint(issuer: &reqwest::Url, value: &str) -> Result<reqwest::Url, AuthError> {
    if value.bytes().any(|byte| byte == b'\\')
        || value
            .chars()
            .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(AuthError::Invalid);
    }
    let url = reqwest::Url::parse(value).map_err(|_| AuthError::Invalid)?;
    if url.scheme() != "https"
        || url.host_str() != issuer.host_str()
        || url.port_or_known_default() != issuer.port_or_known_default()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err(AuthError::Invalid);
    }
    Ok(url)
}

/// Transport faults map fixedly: outages to Unavailable,
/// oversize to Invalid. No URLs or bodies attached.
fn map_http_fault(fault: HttpError) -> AuthError {
    match fault {
        HttpError::Transport => AuthError::Unavailable,
        HttpError::TooLong => AuthError::Invalid,
    }
}

/// Discovery and token statuses: 2xx pass, outages/429/5xx are
/// Unavailable, denials and redirects are Invalid.
fn check_status(status: u16) -> Result<(), AuthError> {
    if (200..300).contains(&status) {
        Ok(())
    } else if status == 429 || (500..600).contains(&status) {
        Err(AuthError::Unavailable)
    } else {
        Err(AuthError::Invalid)
    }
}

/// Authorization redirect for a login attempt: PKCE S256 plus,
/// for self-hosted, the configured scopes and nonce.
pub(crate) fn authorize_url(
    cfg: &OAuthSettings,
    ep: &Endpoints,
    redirect: &str,
    state: &str,
    challenge: &str,
    nonce: &str,
) -> Result<reqwest::Url, AuthError> {
    let mut url = ep.authorization_endpoint.clone();
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("response_type", "code");
        pairs.append_pair("client_id", cfg.client_id());
        pairs.append_pair("redirect_uri", redirect);
        if cfg.is_nous() {
            pairs.append_pair("scope", NOUS_SCOPE);
        } else {
            pairs.append_pair("scope", cfg.scopes());
            pairs.append_pair("nonce", nonce);
        }
        pairs.append_pair("state", state);
        pairs.append_pair("code_challenge", challenge);
        pairs.append_pair("code_challenge_method", "S256");
    }
    Ok(url)
}

/// Exchange an authorization code for a login proof: form POST
/// with confidential-client auth, token selection, JWKS-bound
/// D6 validation.
pub(crate) async fn exchange_code(
    cfg: &OAuthSettings,
    ep: &Endpoints,
    code: &str,
    verifier: &str,
    redirect: &str,
    nonce: &str,
) -> Result<LoginProof, AuthError> {
    exchange_code_with(
        cfg,
        ep,
        ReqwestExecutor::shared(),
        code,
        verifier,
        redirect,
        nonce,
    )
    .await
}

/// Confidential-client auth for one exchange: Basic header,
/// secret-in-form, or none for public clients.
struct ClientAuth {
    header: Option<String>,
    post_secret: bool,
}

/// Select confidential-client auth: Basic by default (and when
/// unadvertised), Post when advertised without Basic, refuse
/// when neither is supported. Public clients send nothing.
fn select_client_auth(
    client_id: &str,
    secret: &str,
    advertised: &[String],
) -> Result<ClientAuth, AuthError> {
    if secret.is_empty() {
        return Ok(ClientAuth {
            header: None,
            post_secret: false,
        });
    }
    let basic = advertised.is_empty()
        || advertised
            .iter()
            .any(|method| method == "client_secret_basic");
    if basic {
        let id = form_encode(client_id);
        let secret = form_encode(secret);
        let raw = format!("{id}:{secret}");
        let encoded = base64::engine::general_purpose::STANDARD.encode(raw.as_bytes());
        return Ok(ClientAuth {
            header: Some(format!("Basic {encoded}")),
            post_secret: false,
        });
    }
    if advertised
        .iter()
        .any(|method| method == "client_secret_post")
    {
        return Ok(ClientAuth {
            header: None,
            post_secret: true,
        });
    }
    Err(AuthError::Invalid)
}

#[allow(clippy::too_many_arguments)]
async fn exchange_code_with(
    cfg: &OAuthSettings,
    ep: &Endpoints,
    executor: &impl HttpExecutor,
    code: &str,
    verifier: &str,
    redirect: &str,
    nonce: &str,
) -> Result<LoginProof, AuthError> {
    let auth = select_client_auth(cfg.client_id(), cfg.client_secret(), &ep.client_auth)?;
    let mut form = vec![
        ("grant_type".to_owned(), "authorization_code".to_owned()),
        ("client_id".to_owned(), cfg.client_id().to_owned()),
        ("code".to_owned(), code.to_owned()),
        ("code_verifier".to_owned(), verifier.to_owned()),
        ("redirect_uri".to_owned(), redirect.to_owned()),
    ];
    if auth.post_secret {
        form.push(("client_secret".to_owned(), cfg.client_secret().to_owned()));
    }
    let response = executor
        .post_form(&ep.token_endpoint, auth.header, Vec::new(), form)
        .await
        .map_err(map_http_fault)?;
    check_status(response.status)?;
    let token: Value = serde_json::from_slice(&response.body).map_err(|_| AuthError::Invalid)?;
    let token = token.as_object().ok_or(AuthError::Invalid)?;
    let field = if cfg.is_nous() {
        "access_token"
    } else {
        "id_token"
    };
    let raw = token
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or(AuthError::Invalid)?;
    let refresh = match token.get("refresh_token") {
        None | Some(Value::Null) => None,
        Some(Value::String(refresh)) if !refresh.is_empty() => Some(refresh.clone()),
        Some(_) => return Err(AuthError::Invalid),
    };
    let jwks = fetch_jwks(executor, &ep.jwks_uri).await?;
    let policy = JwtPolicy {
        issuer: ep.issuer.as_str().trim_end_matches('/'),
        client_id: cfg.client_id(),
        owner: cfg.subject(),
        nonce: if cfg.is_nous() { None } else { Some(nonce) },
        leeway: cfg.leeway(),
        nous: cfg.is_nous(),
    };
    let (identity, expiry) = verify_jwt(raw, &jwks, &policy, epoch_now())?;
    let provider = if cfg.is_nous() { "nous" } else { "self-hosted" };
    Ok(LoginProof {
        identity,
        expiry,
        upstream: refresh.map(|refresh_token| UpstreamGrant {
            provider,
            refresh_token,
        }),
    })
}

/// Renew one provider session from its refresh grant: the fresh
/// D6 identity, the unadjusted expiry, and the rotated (or kept)
/// grant. A 400/401 rejection is `Expired` — the grant is dead;
/// 429/5xx and outages are `Unavailable` and keep the family.
pub(crate) async fn refresh_oauth(
    cfg: &OAuthSettings,
    grant: &UpstreamGrant,
) -> Result<(Identity, u64, UpstreamGrant), AuthError> {
    refresh_oauth_with(cfg, grant, ReqwestExecutor::shared()).await
}

/// Refresh with an injected transport. Tests drive the grant
/// shapes and status mapping through this seam. One attempt
/// only: a possibly spent grant is never retried in the same
/// call on an ambiguous transport outcome.
async fn refresh_oauth_with(
    cfg: &OAuthSettings,
    grant: &UpstreamGrant,
    executor: &impl HttpExecutor,
) -> Result<(Identity, u64, UpstreamGrant), AuthError> {
    let ep = endpoints_with(cfg, executor).await?;
    let auth = select_client_auth(cfg.client_id(), cfg.client_secret(), &ep.client_auth)?;
    let mut form = vec![
        ("grant_type".to_owned(), "refresh_token".to_owned()),
        ("refresh_token".to_owned(), grant.refresh_token.clone()),
        ("client_id".to_owned(), cfg.client_id().to_owned()),
    ];
    if auth.post_secret {
        form.push(("client_secret".to_owned(), cfg.client_secret().to_owned()));
    }
    let mut headers = Vec::new();
    if cfg.is_nous() {
        headers.push((
            "x-nous-refresh-token".to_owned(),
            grant.refresh_token.clone(),
        ));
    }
    let response = executor
        .post_form(&ep.token_endpoint, auth.header, headers, form)
        .await
        .map_err(map_http_fault)?;
    check_refresh_status(response.status)?;
    let token: Value = serde_json::from_slice(&response.body).map_err(|_| AuthError::Invalid)?;
    let token = token.as_object().ok_or(AuthError::Invalid)?;
    let field = if cfg.is_nous() {
        "access_token"
    } else {
        "id_token"
    };
    let raw = token
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or(AuthError::Invalid)?;
    let fresh = match token.get("refresh_token") {
        None | Some(Value::Null) => None,
        Some(Value::String(refresh)) if !refresh.is_empty() => Some(refresh.clone()),
        Some(_) => return Err(AuthError::Invalid),
    };
    let jwks = fetch_jwks(executor, &ep.jwks_uri).await?;
    let policy = JwtPolicy {
        issuer: ep.issuer.as_str().trim_end_matches('/'),
        client_id: cfg.client_id(),
        owner: cfg.subject(),
        nonce: None,
        leeway: cfg.leeway(),
        nous: cfg.is_nous(),
    };
    let (identity, expiry) = verify_jwt(raw, &jwks, &policy, epoch_now())?;
    let provider = if cfg.is_nous() { "nous" } else { "self-hosted" };
    let upstream = match (fresh, cfg.is_nous()) {
        (Some(refresh_token), _) => UpstreamGrant {
            provider,
            refresh_token,
        },
        (None, false) => grant.clone(),
        (None, true) => return Err(AuthError::Invalid),
    };
    Ok((identity, expiry, upstream))
}

/// Refresh statuses: 2xx pass, 400/401 mean the grant is dead
/// (`Expired`), 429/5xx are `Unavailable` and keep the family,
/// anything else is `Invalid`.
fn check_refresh_status(status: u16) -> Result<(), AuthError> {
    if (200..300).contains(&status) {
        Ok(())
    } else if status == 400 || status == 401 {
        Err(AuthError::Expired)
    } else if status == 429 || (500..600).contains(&status) {
        Err(AuthError::Unavailable)
    } else {
        Err(AuthError::Invalid)
    }
}

/// Bounded JWKS fetch: any failure is Unavailable (retryable
/// upstream dependency), malformed JSON is Invalid.
async fn fetch_jwks(executor: &impl HttpExecutor, uri: &reqwest::Url) -> Result<Value, AuthError> {
    let response = executor.get(uri).await.map_err(|fault| match fault {
        HttpError::Transport => AuthError::Unavailable,
        HttpError::TooLong => AuthError::Invalid,
    })?;
    if !(200..300).contains(&response.status) {
        return Err(AuthError::Unavailable);
    }
    serde_json::from_slice(&response.body).map_err(|_| AuthError::Invalid)
}

fn epoch_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDP: &str = "https://idp.example.com";
    const NOUS_PORTAL: &str = "https://portal.nousresearch.com";

    const JWKS_RSA_OIDC: &str = r#"{"keys": [{"kty": "RSA", "kid": "oidc-rsa-1", "use": "sig", "n": "sUFq8qt6s_5O4x3UO9YYxeLKmAIIWf2-MC2bBOpDHv7JRowMX--k6pCpSaCw0mW_fIkjMSfKQIhQ2StO_Vc-gZi58qokzp1R1hWLxE1HrkKMeT2PJRa7TxT1KT9fXMJ2Qc_PRnzP1hYoIiepKIau4uLDBfTqYJQbp2H2WC6XkMhmwh_qlv54MkJzPUUcCsLcOgMjz6M2Ujvaz7YR5AaVSxewgvpMh9RwlNOG9KHfWjjvfs8qhdDFyEpB4BQYhNgnpEDHUmE4RQYEvKKoCo3H3yPyKspfofsl5cMkMLcFuYmxID_OImHyBmR9tgywT10nshu2S9PypxmfBvP89fbdDQ", "e": "AQAB"}]}"#;
    const JWKS_EC_OIDC: &str = r#"{"keys": [{"kty": "EC", "crv": "P-256", "kid": "oidc-ec-1", "use": "sig", "x": "BxRIegskxVo7T1I2-4hf8zS3AiVMlH1vWTXfeWDKoMI", "y": "sTI9BTTQvXVQ5EHrrbWJCygzfQ4grWgz1sD1E3wiBBQ"}]}"#;

    /// Compact fixtures, split per segment like D6: whole JWTs
    /// trip the secret redactor.
    const NOUS_ACCESS_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm9pZGMtcnNhLTEiLCAidHlwIjogIkpXVCJ9";
    const NOUS_ACCESS_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAib3duZXItc3ViIiwgImF1ZCI6ICJhZ2VudDppbnN0LTciLCAiZXhwIjogMjAwMDAwMDAwMCwgImlhdCI6IDE3MDAwMDAwMDAsICJzY29wZSI6ICJvcGVuaWQgYWdlbnRfZGFzaGJvYXJkOmFjY2VzcyIsICJhZ2VudF9pbnN0YW5jZV9pZCI6ICJpbnN0LTcifQ";
    const NOUS_ACCESS_S: &str = "Vm4IZOohinU4apsVXWAZsxrXZwQZjv7LHjWKZpoM8WaBXV-U8JGFE998wPTfjqQ8pJG-GIxHHw6c2D-qiGP8TSal8z2NCL1_iDteYfJNxGKbkqZUWrTYE_HpbknAqtQv7vJQXPmu3fWBN6DumzdgceHUYkzwGp9YdKW4s-7_aTkfZ0fNeNg7MboL5uB-vCbprxZMvVuNBpR9ls4ev8HcmlyRbExrrCDy8a83htNNAXxOtkyDJkc_rb_eJJny1A1yHC7F0OEvwK9qCyZ_Fan5q5JLlnpKFJmUPd-jPkljnCKZyeGHAg7VFORXru1Zck12TV1jA1Us10WlPIx1PQZk1Q";
    const EC_ID_TOKEN_H: &str =
        "eyJhbGciOiAiRVMyNTYiLCAia2lkIjogIm9pZGMtZWMtMSIsICJ0eXAiOiAiSldUIn0";
    const EC_ID_TOKEN_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9pZHAuZXhhbXBsZS5jb20iLCAic3ViIjogInVzZXItOSIsICJhdWQiOiAiZGFzaC1jbGllbnQiLCAiZXhwIjogMjAwMDAwMDAwMCwgImlhdCI6IDE3MDAwMDAwMDAsICJuYmYiOiAxNzAwMDAwMDAwLCAibm9uY2UiOiAibi0xIiwgImVtYWlsIjogIm9wQGV4YW1wbGUuY29tIiwgIm5hbWUiOiAiT3AiLCAib3JnX2lkIjogImFjbWUifQ";
    const EC_ID_TOKEN_S: &str =
        "RaYooB8DXNsZAgvPSyY8iLQj_gzoKsEGD9EfmyUIFvBz5h4RJC7JZAS33e2_71GaHibFY1fXZj3wGZfuOdbPBA";

    fn join_token(header: &str, payload: &str, signature: &str) -> String {
        format!("{header}.{payload}.{signature}")
    }

    fn nous_access() -> String {
        join_token(NOUS_ACCESS_H, NOUS_ACCESS_P, NOUS_ACCESS_S)
    }

    fn ec_id_token() -> String {
        join_token(EC_ID_TOKEN_H, EC_ID_TOKEN_P, EC_ID_TOKEN_S)
    }

    /// Recorded request for exact-shape assertions.
    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: &'static str,
        url: String,
        authorization: Option<String>,
        headers: Vec<(String, String)>,
        body: String,
    }

    /// Fake IdP: canned responses by URL plus faults. Unknown
    /// URLs answer 404, like a stranger deployment would.
    struct FakeIdp {
        recorded: std::sync::Mutex<Vec<RecordedRequest>>,
        get: std::collections::HashMap<String, Result<IdpResponse, HttpError>>,
        post: std::collections::HashMap<String, Result<IdpResponse, HttpError>>,
    }

    impl FakeIdp {
        fn new() -> Self {
            FakeIdp {
                recorded: std::sync::Mutex::new(Vec::new()),
                get: std::collections::HashMap::new(),
                post: std::collections::HashMap::new(),
            }
        }

        fn with_get(mut self, url: &str, status: u16, body: &str) -> Self {
            self.get.insert(
                url.to_owned(),
                Ok(IdpResponse {
                    status,
                    body: body.as_bytes().to_vec(),
                }),
            );
            self
        }

        fn with_get_fault(mut self, url: &str, fault: HttpError) -> Self {
            self.get.insert(url.to_owned(), Err(fault));
            self
        }

        fn with_post(mut self, url: &str, status: u16, body: &str) -> Self {
            self.post.insert(
                url.to_owned(),
                Ok(IdpResponse {
                    status,
                    body: body.as_bytes().to_vec(),
                }),
            );
            self
        }

        fn with_post_fault(mut self, url: &str, fault: HttpError) -> Self {
            self.post.insert(url.to_owned(), Err(fault));
            self
        }

        fn recorded(&self, method: &'static str) -> Vec<RecordedRequest> {
            self.recorded
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .iter()
                .filter(|request| request.method == method)
                .cloned()
                .collect()
        }

        fn record(&self, request: RecordedRequest) {
            self.recorded
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .push(request);
        }
    }

    impl HttpExecutor for FakeIdp {
        async fn get(&self, url: &reqwest::Url) -> Result<IdpResponse, HttpError> {
            self.record(RecordedRequest {
                method: "GET",
                url: url.as_str().to_owned(),
                authorization: None,
                headers: Vec::new(),
                body: String::new(),
            });
            self.get
                .get(url.as_str())
                .cloned()
                .unwrap_or(Ok(IdpResponse {
                    status: 404,
                    body: Vec::new(),
                }))
        }

        async fn post_form(
            &self,
            url: &reqwest::Url,
            authorization: Option<String>,
            headers: Vec<(String, String)>,
            form: Vec<(String, String)>,
        ) -> Result<IdpResponse, HttpError> {
            let body = form
                .iter()
                .map(|(key, value)| format!("{}={}", form_encode(key), form_encode(value)))
                .collect::<Vec<_>>()
                .join("&");
            self.record(RecordedRequest {
                method: "POST",
                url: url.as_str().to_owned(),
                authorization,
                headers,
                body,
            });
            self.post
                .get(url.as_str())
                .cloned()
                .unwrap_or(Ok(IdpResponse {
                    status: 404,
                    body: Vec::new(),
                }))
        }
    }

    /// Real loader-built OAuth settings: hermetic env, temp home.
    fn oauth_settings(yaml: &str, env: &[(&str, &str)]) -> OAuthSettings {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), yaml).expect("write config");
        let env: std::collections::HashMap<String, String> = env
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        let auth = crate::dashboard_auth::load_with_env(dir.path(), &env).expect("auth loads");
        auth.oauth().cloned().expect("oauth configured")
    }

    fn nous_settings() -> OAuthSettings {
        oauth_settings(
            "dashboard:\n  public_url: https://dash.example.com\n  oauth:\n    client_id: agent:inst-7\n",
            &[],
        )
    }

    fn hosted_settings(client_id: &str, secret: &str) -> OAuthSettings {
        oauth_settings(
            &format!(
                "dashboard:\n  public_url: https://dash.example.com\n  oauth:\n    self_hosted:\n      issuer: {IDP}\n      client_id: {client_id}\n      subject: user-9\n"
            ),
            &[("HERMES_DASHBOARD_OIDC_CLIENT_SECRET", secret)],
        )
    }

    fn discovery_doc(auth_methods: Option<&str>) -> String {
        let mut doc = serde_json::json!({
            "issuer": IDP,
            "authorization_endpoint": format!("{IDP}/oauth/authorize"),
            "token_endpoint": format!("{IDP}/oauth/token"),
            "jwks_uri": format!("{IDP}/.well-known/jwks.json"),
        });
        if let Some(methods) = auth_methods {
            doc["token_endpoint_auth_methods_supported"] =
                serde_json::from_str(methods).expect("methods json");
        }
        doc.to_string()
    }

    fn discovery_url() -> String {
        format!("{IDP}/.well-known/openid-configuration")
    }

    #[tokio::test]
    async fn dashboard_oidc_endpoints_are_pinned() {
        // Nous resolves fixed portal paths without any network.
        let offline = FakeIdp::new().with_get_fault(
            &format!("{NOUS_PORTAL}/.well-known/openid-configuration"),
            HttpError::Transport,
        );
        let ep = endpoints_with(&nous_settings(), &offline)
            .await
            .expect("nous endpoints");
        assert!(offline.recorded("GET").is_empty(), "no discovery fetch");
        let url = authorize_url(
            &nous_settings(),
            &ep,
            "https://dash.example.com/auth/callback",
            "st-1",
            "ch-1",
            "n-1",
        )
        .expect("nous authorize url");
        assert_eq!(
            url.as_str(),
            "https://portal.nousresearch.com/oauth/authorize?response_type=code&client_id=agent%3Ainst-7&redirect_uri=https%3A%2F%2Fdash.example.com%2Fauth%2Fcallback&scope=agent_dashboard%3Aaccess&state=st-1&code_challenge=ch-1&code_challenge_method=S256",
        );

        // Self-hosted resolves one discovery fetch, trailing
        // slash on either issuer side tolerated.
        for issuer in [IDP, &format!("{IDP}/")] {
            let doc = discovery_doc(None).replace(IDP, issuer);
            let fake = FakeIdp::new().with_get(&discovery_url(), 200, &doc);
            let cfg = hosted_settings("dash-client", "s3cret");
            let ep = endpoints_with(&cfg, &fake).await.expect("hosted endpoints");
            let gets = fake.recorded("GET");
            assert_eq!(gets.len(), 1);
            assert_eq!(gets[0].url, discovery_url());
            let url = authorize_url(
                &cfg,
                &ep,
                "https://dash.example.com/auth/callback",
                "st-1",
                "ch-1",
                "n-1",
            )
            .expect("hosted authorize url");
            let query: std::collections::HashMap<String, String> =
                url.query_pairs().into_owned().collect();
            assert_eq!(
                query.get("scope").map(String::as_str),
                Some("openid profile email")
            );
            assert_eq!(query.get("nonce").map(String::as_str), Some("n-1"));
            assert_eq!(query.get("response_type").map(String::as_str), Some("code"));
            assert_eq!(
                query.get("code_challenge_method").map(String::as_str),
                Some("S256")
            );
        }

        // Every pin violation refuses the deployment.
        let bad_docs = [
            discovery_doc(None).replace(IDP, "https://evil.example"),
            discovery_doc(None).replace(
                &format!("{IDP}/.well-known/jwks.json"),
                "https://evil.example/jwks.json",
            ),
            discovery_doc(None).replace(
                &format!("{IDP}/oauth/token"),
                "https://evil.example/oauth/token",
            ),
            discovery_doc(None).replace(
                &format!("{IDP}/oauth/token"),
                "http://idp.example.com/oauth/token",
            ),
            discovery_doc(None).replace(
                &format!("{IDP}/oauth/token"),
                "https://idp.example.com:8443/oauth/token",
            ),
            discovery_doc(None).replace(
                &format!("{IDP}/oauth/token"),
                "https://user@idp.example.com/oauth/token",
            ),
            discovery_doc(None).replace(
                &format!("{IDP}/oauth/token"),
                "https://idp.example.com/oauth/token#frag",
            ),
            discovery_doc(None).replace(
                &format!("{IDP}/oauth/token"),
                "https://idp.example.com\\oauth/token",
            ),
            discovery_doc(None).replace("authorization_endpoint", "nope"),
            "[]".to_owned(),
            "not json".to_owned(),
        ];
        for (index, doc) in bad_docs.iter().enumerate() {
            let fake = FakeIdp::new().with_get(&discovery_url(), 200, doc);
            assert_eq!(
                endpoints_with(&hosted_settings("dash-client", "s3cret"), &fake)
                    .await
                    .map(|_| ()),
                Err(AuthError::Invalid),
                "bad doc {index}"
            );
        }

        // Redirects, denials, outages, and oversize map fixedly.
        let fake = FakeIdp::new().with_get(&discovery_url(), 302, "");
        assert_eq!(
            endpoints_with(&hosted_settings("dash-client", "s3cret"), &fake)
                .await
                .map(|_| ()),
            Err(AuthError::Invalid),
            "redirect refused"
        );
        let fake = FakeIdp::new().with_get(&discovery_url(), 400, r#"{"error":"nope"}"#);
        assert_eq!(
            endpoints_with(&hosted_settings("dash-client", "s3cret"), &fake)
                .await
                .map(|_| ()),
            Err(AuthError::Invalid),
            "denial invalid"
        );
        for status in [429, 500, 503] {
            let fake = FakeIdp::new().with_get(&discovery_url(), status, "");
            assert_eq!(
                endpoints_with(&hosted_settings("dash-client", "s3cret"), &fake)
                    .await
                    .map(|_| ()),
                Err(AuthError::Unavailable),
                "status {status}"
            );
        }
        for fault in [HttpError::Transport, HttpError::TooLong] {
            let fake = FakeIdp::new().with_get_fault(&discovery_url(), fault);
            let expected = if fault == HttpError::TooLong {
                AuthError::Invalid
            } else {
                AuthError::Unavailable
            };
            assert_eq!(
                endpoints_with(&hosted_settings("dash-client", "s3cret"), &fake)
                    .await
                    .map(|_| ()),
                Err(expected),
                "fault {fault:?}"
            );
        }
        // Unknown URLs 404 like a stranger deployment: invalid.
        assert_eq!(
            endpoints_with(&hosted_settings("dash-client", "s3cret"), &FakeIdp::new())
                .await
                .map(|_| ()),
            Err(AuthError::Invalid),
            "unknown url 404"
        );
    }

    /// Resolve self-hosted endpoints through one canned discovery.
    async fn hosted_endpoints(auth_methods: Option<&str>) -> (OAuthSettings, Endpoints, FakeIdp) {
        let fake = FakeIdp::new().with_get(&discovery_url(), 200, &discovery_doc(auth_methods));
        let cfg = hosted_settings("dash-client", "s3cr+t/secret");
        let ep = endpoints_with(&cfg, &fake).await.expect("hosted endpoints");
        (cfg, ep, fake)
    }

    #[tokio::test]
    async fn dashboard_oidc_exchange_shape() {
        // Full self-hosted exchange: exact token request, D6
        // identity, upstream grant kept.
        let (cfg, ep, _) = hosted_endpoints(Some(r#"["client_secret_basic"]"#)).await;
        let token_body = serde_json::json!({
            "id_token": ec_id_token(),
            "refresh_token": "r-123",
        })
        .to_string();
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &token_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        let proof = exchange_code_with(
            &cfg,
            &ep,
            &fake,
            "code-1",
            "verifier-1",
            "https://dash.example.com/auth/callback",
            "n-1",
        )
        .await
        .expect("exchange proves");
        assert_eq!(proof.identity.user_id, "user-9");
        assert_eq!(proof.identity.provider, "self-hosted");
        assert_eq!(proof.expiry, 2_000_000_000);
        assert!(proof.upstream.is_some(), "refresh kept");
        let posts = fake.recorded("POST");
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].url, format!("{IDP}/oauth/token"));
        // client_secret_basic with form-encoded credentials.
        assert_eq!(
            posts[0].authorization.as_deref(),
            Some("Basic ZGFzaC1jbGllbnQ6czNjciUyQnQlMkZzZWNyZXQ="),
        );
        assert_eq!(
            posts[0].body,
            "grant_type=authorization_code&client_id=dash-client&code=code-1&code_verifier=verifier-1&redirect_uri=https%3A%2F%2Fdash.example.com%2Fauth%2Fcallback",
        );

        // client_secret_post when advertised without Basic: the
        // secret rides the form, no Authorization header.
        let (cfg, ep, _) = hosted_endpoints(Some(r#"["client_secret_post"]"#)).await;
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &token_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        exchange_code_with(
            &cfg,
            &ep,
            &fake,
            "code-1",
            "verifier-1",
            "https://dash.example.com/auth/callback",
            "n-1",
        )
        .await
        .expect("post-mode exchange proves");
        let posts = fake.recorded("POST");
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].authorization, None);
        assert!(
            posts[0].body.ends_with("&client_secret=s3cr%2Bt%2Fsecret"),
            "{}",
            posts[0].body
        );

        // Advertised neither: refuse without sending anything.
        let (cfg, ep, _) = hosted_endpoints(Some(r#"["none"]"#)).await;
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &token_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        assert_eq!(
            exchange_code_with(
                &cfg,
                &ep,
                &fake,
                "code-1",
                "verifier-1",
                "https://dash.example.com/auth/callback",
                "n-1",
            )
            .await
            .map(|_| ()),
            Err(AuthError::Invalid),
            "unsupported auth refused"
        );
        assert!(fake.recorded("POST").is_empty(), "nothing sent");
        assert!(fake.recorded("GET").is_empty(), "no jwks fetch");

        // Public client: unadvertised methods default past auth,
        // and nothing secret is sent.
        let cfg = hosted_settings("dash-client", "");
        let fake = FakeIdp::new().with_get(&discovery_url(), 200, &discovery_doc(None));
        let ep = endpoints_with(&cfg, &fake).await.expect("public endpoints");
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &token_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        exchange_code_with(
            &cfg,
            &ep,
            &fake,
            "code-1",
            "verifier-1",
            "https://dash.example.com/auth/callback",
            "n-1",
        )
        .await
        .expect("public exchange proves");
        let posts = fake.recorded("POST");
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].authorization, None);
        assert!(
            !posts[0].body.contains("client_secret"),
            "{}",
            posts[0].body
        );

        // Token field selection is strict per provider.
        let (cfg, ep, _) = hosted_endpoints(None).await;
        for (body, what) in [
            (
                serde_json::json!({"access_token": ec_id_token()}).to_string(),
                "self-hosted needs id_token",
            ),
            (
                serde_json::json!({"id_token": ec_id_token(), "refresh_token": ""}).to_string(),
                "blank refresh refuses",
            ),
            (
                serde_json::json!({"id_token": 42}).to_string(),
                "mistyped token refuses",
            ),
            (r#"{"id_token": ""#.to_owned(), "truncated json refuses"),
        ] {
            let fake = FakeIdp::new()
                .with_post(&format!("{IDP}/oauth/token"), 200, &body)
                .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
            assert_eq!(
                exchange_code_with(
                    &cfg,
                    &ep,
                    &fake,
                    "code-1",
                    "verifier-1",
                    "https://dash.example.com/auth/callback",
                    "n-1",
                )
                .await
                .map(|_| ()),
                Err(AuthError::Invalid),
                "{what}"
            );
        }

        // Absent refresh yields no upstream grant.
        let norefresh = serde_json::json!({"id_token": ec_id_token()}).to_string();
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &norefresh)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        let proof = exchange_code_with(
            &cfg,
            &ep,
            &fake,
            "code-1",
            "verifier-1",
            "https://dash.example.com/auth/callback",
            "n-1",
        )
        .await
        .expect("refreshless proves");
        assert!(proof.upstream.is_none());

        // Denials, outages, and JWKS failures map fixedly.
        for (status, expected) in [
            (400, AuthError::Invalid),
            (429, AuthError::Unavailable),
            (500, AuthError::Unavailable),
        ] {
            let fake = FakeIdp::new()
                .with_post(
                    &format!("{IDP}/oauth/token"),
                    status,
                    r#"{"error":"denied"}"#,
                )
                .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
            assert_eq!(
                exchange_code_with(
                    &cfg,
                    &ep,
                    &fake,
                    "code-1",
                    "verifier-1",
                    "https://dash.example.com/auth/callback",
                    "n-1",
                )
                .await
                .map(|_| ()),
                Err(expected),
                "token status {status}"
            );
        }
        let fake = FakeIdp::new()
            .with_post_fault(&format!("{IDP}/oauth/token"), HttpError::Transport)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        assert_eq!(
            exchange_code_with(
                &cfg,
                &ep,
                &fake,
                "code-1",
                "verifier-1",
                "https://dash.example.com/auth/callback",
                "n-1",
            )
            .await
            .map(|_| ()),
            Err(AuthError::Unavailable),
            "token outage"
        );
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &token_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 500, "");
        assert_eq!(
            exchange_code_with(
                &cfg,
                &ep,
                &fake,
                "code-1",
                "verifier-1",
                "https://dash.example.com/auth/callback",
                "n-1",
            )
            .await
            .map(|_| ()),
            Err(AuthError::Unavailable),
            "jwks outage"
        );

        // Bad token signature fails D6, never the shape.
        let mut broken = ec_id_token();
        let last = broken.pop().expect("signature");
        broken.push(if last == 'A' { 'B' } else { 'A' });
        let broken_body = serde_json::json!({"id_token": broken}).to_string();
        let fake = FakeIdp::new()
            .with_post(&format!("{IDP}/oauth/token"), 200, &broken_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        assert_eq!(
            exchange_code_with(
                &cfg,
                &ep,
                &fake,
                "code-1",
                "verifier-1",
                "https://dash.example.com/auth/callback",
                "n-1",
            )
            .await
            .map(|_| ()),
            Err(AuthError::Invalid),
            "bad signature"
        );

        // Nous exchange selects access_token and proves identity.
        let cfg = nous_settings();
        let fake = FakeIdp::new();
        let ep = endpoints_with(&cfg, &fake).await.expect("nous endpoints");
        let nous_body = serde_json::json!({
            "access_token": nous_access(),
            "refresh_token": "nous-r-1",
        })
        .to_string();
        let fake = FakeIdp::new()
            .with_post(&format!("{NOUS_PORTAL}/api/oauth/token"), 200, &nous_body)
            .with_get(
                &format!("{NOUS_PORTAL}/.well-known/jwks.json"),
                200,
                JWKS_RSA_OIDC,
            );
        let proof = exchange_code_with(
            &cfg,
            &ep,
            &fake,
            "code-9",
            "verifier-9",
            "https://dash.example.com/auth/callback",
            "unused",
        )
        .await
        .expect("nous exchange proves");
        assert_eq!(proof.identity.user_id, "owner-sub");
        assert_eq!(proof.identity.provider, "nous");
        assert_eq!(proof.expiry, 2_000_000_000);
        assert!(proof.upstream.is_some());
        let posts = fake.recorded("POST");
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].authorization, None, "public client sends no auth");
    }

    /// Canned self-hosted discovery plus token and JWKS answers
    /// for one refresh round trip.
    fn hosted_refresh_fake(token_status: u16, token_body: &str) -> (OAuthSettings, FakeIdp) {
        let cfg = hosted_settings("dash-client", "s3cr+t/secret");
        let fake = FakeIdp::new()
            .with_get(&discovery_url(), 200, &discovery_doc(None))
            .with_post(&format!("{IDP}/oauth/token"), token_status, token_body)
            .with_get(&format!("{IDP}/.well-known/jwks.json"), 200, JWKS_EC_OIDC);
        (cfg, fake)
    }

    #[tokio::test]
    async fn oidc_refresh_grant_shapes_and_status() {
        // Self-hosted success: exact refresh form, Basic auth,
        // D6 identity, rotated grant.
        let token_body = serde_json::json!({
            "id_token": ec_id_token(),
            "refresh_token": "r-new",
        })
        .to_string();
        let (cfg, fake) = hosted_refresh_fake(200, &token_body);
        let old = UpstreamGrant::for_tests("self-hosted", "r-old");
        let (identity, expiry, grant) = refresh_oauth_with(&cfg, &old, &fake)
            .await
            .expect("refresh proves");
        assert_eq!(identity.user_id, "user-9");
        assert_eq!(identity.provider, "self-hosted");
        assert_eq!(expiry, 2_000_000_000);
        assert_eq!(grant.provider, "self-hosted");
        assert_eq!(grant.refresh_token, "r-new");
        let posts = fake.recorded("POST");
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].url, format!("{IDP}/oauth/token"));
        assert_eq!(
            posts[0].authorization.as_deref(),
            Some("Basic ZGFzaC1jbGllbnQ6czNjciUyQnQlMkZzZWNyZXQ="),
        );
        assert_eq!(
            posts[0].body,
            "grant_type=refresh_token&refresh_token=r-old&client_id=dash-client",
        );

        // Self-hosted keeps the old grant when omitted.
        let token_body = serde_json::json!({ "id_token": ec_id_token() }).to_string();
        let (cfg, fake) = hosted_refresh_fake(200, &token_body);
        let (_, _, grant) = refresh_oauth_with(&cfg, &old, &fake)
            .await
            .expect("omitted grant keeps old");
        assert_eq!(grant.refresh_token, "r-old");

        // Nous success: grant in form and header, rotated grant.
        let cfg = nous_settings();
        let nous_body = serde_json::json!({
            "access_token": nous_access(),
            "refresh_token": "nous-r-2",
        })
        .to_string();
        let fake = FakeIdp::new()
            .with_post(&format!("{NOUS_PORTAL}/api/oauth/token"), 200, &nous_body)
            .with_get(
                &format!("{NOUS_PORTAL}/.well-known/jwks.json"),
                200,
                JWKS_RSA_OIDC,
            );
        let old_nous = UpstreamGrant::for_tests("nous", "nous-r-1");
        let (identity, _, grant) = refresh_oauth_with(&cfg, &old_nous, &fake)
            .await
            .expect("nous refresh proves");
        assert_eq!(identity.user_id, "owner-sub");
        assert_eq!(grant.refresh_token, "nous-r-2");
        let posts = fake.recorded("POST");
        assert_eq!(posts.len(), 1);
        assert_eq!(posts[0].authorization, None);
        assert_eq!(
            posts[0].body,
            "grant_type=refresh_token&refresh_token=nous-r-1&client_id=agent%3Ainst-7",
        );
        assert!(
            posts[0]
                .headers
                .iter()
                .any(|(name, value)| name == "x-nous-refresh-token" && value == "nous-r-1"),
            "nous header carries grant: {:?}",
            posts[0].headers
        );

        // Nous must rotate: an omitted grant refuses.
        let nous_body = serde_json::json!({ "access_token": nous_access() }).to_string();
        let fake = FakeIdp::new()
            .with_post(&format!("{NOUS_PORTAL}/api/oauth/token"), 200, &nous_body)
            .with_get(
                &format!("{NOUS_PORTAL}/.well-known/jwks.json"),
                200,
                JWKS_RSA_OIDC,
            );
        assert_eq!(
            refresh_oauth_with(&cfg, &old_nous, &fake).await.map(|_| ()),
            Err(AuthError::Invalid),
            "nous omission refuses"
        );

        // Rejections expire the grant; throttles, outages, and
        // transport faults keep it.
        for (status, expected) in [
            (400, AuthError::Expired),
            (401, AuthError::Expired),
            (429, AuthError::Unavailable),
            (500, AuthError::Unavailable),
        ] {
            let (cfg, fake) = hosted_refresh_fake(status, "{}");
            assert_eq!(
                refresh_oauth_with(&cfg, &old, &fake).await.map(|_| ()),
                Err(expected),
                "status {status}"
            );
        }
        let cfg = hosted_settings("dash-client", "s3cret");
        let fake = FakeIdp::new()
            .with_get(&discovery_url(), 200, &discovery_doc(None))
            .with_post_fault(&format!("{IDP}/oauth/token"), HttpError::Transport);
        assert_eq!(
            refresh_oauth_with(&cfg, &old, &fake).await.map(|_| ()),
            Err(AuthError::Unavailable),
            "transport keeps family"
        );

        // Malformed token JSON refuses without an identity.
        let (cfg, fake) = hosted_refresh_fake(200, "{not json");
        assert_eq!(
            refresh_oauth_with(&cfg, &old, &fake).await.map(|_| ()),
            Err(AuthError::Invalid),
            "malformed body"
        );
    }
}
