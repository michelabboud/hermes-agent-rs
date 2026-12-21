//! Subscription-proxy listener core (`hermes proxy start`, plan-09 F13).
//!
//! An OpenAI-compatible forwarder that attaches the operator's
//! subscription credential: request/response bodies are never
//! mediated, logged, or rewritten. Loopback-only guard ported
//! from Python `proxy/server.py` (`_local_request_error`): Host,
//! Origin, and Sec-Fetch-Site are judged before any credential
//! lookup or body buffering, so a web page in the operator's
//! browser cannot drive the proxy. There is intentionally no SSE
//! `[DONE]` shim: proxied bytes are transparent, unlike Python.
//!
//! The router stays unregistered (no production bind here); F14
//! owns binds, Ctrl+C shutdown, and the real credential
//! adapters. Redirects are never followed; the upstream URL
//! comes only from adapter route data plus the allowlisted
//! relative path, so forwarded/absolute user targets are
//! ignored.

use std::sync::Arc;

use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, HeaderName, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Json, Response},
    routing::{any, get},
};
use serde_json::json;

/// Loopback bind default (`F14` owns the actual bind).
pub const DEFAULT_PROXY_HOST: &str = "127.0.0.1";
/// Loopback bind default (`F14` owns the actual bind).
pub const DEFAULT_PROXY_PORT: u16 = 8645;
/// Mirrors Python `proxy/server.py::MAX_REQUEST_BYTES` (10 MB);
/// bounds every buffered request body.
pub const MAX_REQUEST_BYTES: usize = 10_000_000;
/// Upstream connect timeout (Python `sock_connect=15`). There is
/// deliberately no total timeout: responses stream, and a slow
/// generation must not be cut off mid-SSE.
const UPSTREAM_CONNECT_TIMEOUT_SECS: u64 = 15;
/// Credential-error text stays bounded and value-free.
const MAX_AUTH_ERROR_CHARS: usize = 200;

/// Resolved upstream credential: base URL plus a token-only
/// secret, held privately with no `Debug` so a credential can
/// never print. Unless overridden, the standard authorization
/// scheme applies; extra headers default to none.
pub struct ProxyCredential {
    base_url: String,
    bearer: String,
    token_type: String,
    extra_headers: Vec<(String, String)>,
}

impl ProxyCredential {
    /// Token-only secret (no scheme prefix).
    pub fn new(base_url: String, bearer: String) -> Self {
        Self {
            base_url,
            bearer,
            token_type: "Bearer".to_owned(),
            extra_headers: Vec::new(),
        }
    }

    /// Non-default authorization scheme.
    pub fn with_token_type(mut self, token_type: String) -> Self {
        self.token_type = token_type;
        self
    }

    /// Upstream-required default headers, attached add-only (a
    /// client header of the same name wins).
    pub fn with_extra_headers(mut self, extra_headers: Vec<(String, String)>) -> Self {
        self.extra_headers = extra_headers;
        self
    }
}

/// Provider seam for one upstream (Nous today, xAI in F14).
/// `credential(None)` resolves a fresh credential;
/// `credential(Some(status))` supplies a new one for the single
/// 401/429 retry, or `Err` for no retry. Freshness is the
/// adapter's call: the router retries at most once on `Ok`.
#[async_trait::async_trait]
pub trait SubscriptionProxyPort: Send + Sync {
    /// Paths relative to the `/v1` mount (`"/chat/completions"`
    /// answers `/v1/chat/completions`); anything else 404s.
    fn allowed_paths(&self) -> &[&str];
    /// Fresh (`None`) or one-shot retry (`Some(401|429)`)
    /// credential. `Err` text must stay short and value-free.
    async fn credential(&self, retry_status: Option<u16>) -> Result<ProxyCredential, String>;
    /// Human-readable provider name for `/health`.
    fn display_name(&self) -> &str;
    /// Cheap, no-network usable-credentials check.
    fn authenticated(&self) -> bool;
}

/// Proxy router: `GET /health` plus the guarded `/v1` forward.
/// Unregistered by design — F14 owns binds and shutdown.
pub fn subscription_proxy_router(port: Arc<dyn SubscriptionProxyPort>) -> Router {
    Router::new()
        .route("/health", get(proxy_health))
        .route("/v1", any(proxy_forward))
        .route("/v1/", any(proxy_forward))
        .route("/v1/{*tail}", any(proxy_forward))
        .layer(middleware::from_fn(guard_proxy_request))
        .with_state(port)
}

// ---- loopback-only bind plus serve (F14) ------------------------------

/// Syntactic loopback rule shared by the CLI pre-bind check: a bare
/// loopback IP literal (brackets tolerated) or the `localhost`
/// name. Anything with a port, path, or foreign name fails.
pub fn proxy_bind_is_loopback(host: &str) -> bool {
    let trimmed = host.trim().trim_end_matches('.');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let bare = trimmed
        .strip_prefix('[')
        .and_then(|inside| inside.strip_suffix(']'))
        .unwrap_or(trimmed);
    bare.parse::<std::net::IpAddr>()
        .map(|ip| ip.is_loopback())
        .unwrap_or(false)
}

/// Why a proxy bind failed. The refusal carries no values; the
/// I/O text is operator-safe (loopback bind, no credentials).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyBindError {
    /// Fails closed before any socket opens.
    RefusedNonLoopback,
    /// The loopback bind itself failed (in use, denied, ...).
    BindFailed(String),
}

/// Bind a loopback proxy listener. `port 0` stays ephemeral and
/// the caller reads the assigned port back. Names resolve only
/// for `localhost`, and every resolved address must be loopback.
pub async fn bind_proxy_listener(
    host: &str,
    port: u16,
) -> Result<tokio::net::TcpListener, ProxyBindError> {
    let trimmed = host.trim().trim_end_matches('.');
    if !proxy_bind_is_loopback(trimmed) {
        return Err(ProxyBindError::RefusedNonLoopback);
    }
    let bare = trimmed
        .strip_prefix('[')
        .and_then(|inside| inside.strip_suffix(']'))
        .unwrap_or(trimmed);
    if bare.eq_ignore_ascii_case("localhost") {
        let resolved = tokio::net::lookup_host((bare, port)).await.map_err(|e| {
            ProxyBindError::BindFailed(format!("cannot resolve proxy bind host: {e}"))
        })?;
        let mut any = false;
        for addr in resolved {
            any = true;
            if !addr.ip().is_loopback() {
                return Err(ProxyBindError::RefusedNonLoopback);
            }
        }
        if !any {
            return Err(ProxyBindError::RefusedNonLoopback);
        }
    }
    tokio::net::TcpListener::bind((bare, port))
        .await
        .map_err(|e| ProxyBindError::BindFailed(e.to_string()))
}

/// Serve the proxy router until `shutdown` completes, then drain
/// gracefully. Shutdown owns cancellation (Ctrl+C in
/// production, a dropped oneshot in tests).
pub async fn serve_proxy_on_listener(
    listener: tokio::net::TcpListener,
    proxy: Arc<dyn SubscriptionProxyPort>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    axum::serve(listener, subscription_proxy_router(proxy))
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(|e| format!("proxy serve failed: {e}"))
}

// ---- local-request guard (loopback-only port of Python
// `_local_request_error`) --------------------------------------------

/// Host names a loopback bind may serve, canonicalized.
const LOOPBACK_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "::1"];
/// Fetch-site values no foreign page can forge.
const UNFORGED_FETCH_SITES: [&str; 2] = ["none", "same-origin"];
const REFUSAL_MESSAGE: &str =
    "Request refused: browser requests and foreign Host names are not accepted by this proxy.";

fn canonical_host(host: &str) -> String {
    // `localhost.` is the absolute form of `localhost`; IPs
    // compress (`[0:0::1]` is `[::1]`). A rebound name stays
    // foreign either way.
    let trimmed = host.to_ascii_lowercase();
    let trimmed = trimmed.trim_end_matches('.');
    if let Ok(addr) = trimmed.parse::<std::net::IpAddr>() {
        return addr.to_string();
    }
    trimmed.to_owned()
}

/// `(hostname, port)` of a Host header or Origin authority; `None`
/// when malformed (fails closed).
fn parse_authority(authority: &str) -> Option<(String, u16)> {
    if authority.is_empty()
        || authority
            .chars()
            .any(|c| matches!(c, '@' | '/' | '\\' | '?' | '#' | ' ' | '\t'))
    {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        let (inside, after) = rest.split_once(']')?;
        if inside.is_empty() {
            return None;
        }
        let port = if let Some(port_text) = after.strip_prefix(':') {
            match port_text.parse::<u16>() {
                Ok(0) | Err(_) => return None,
                Ok(port) => port,
            }
        } else if after.is_empty() {
            80
        } else {
            return None;
        };
        let host = canonical_host(inside);
        if host.is_empty() {
            return None;
        }
        return Some((host, port));
    }
    // Bare IPv6 without brackets is malformed: fail closed.
    if authority.chars().filter(|c| *c == ':').count() > 1 {
        return None;
    }
    let (host_text, port) = match authority.split_once(':') {
        Some((host, port_text)) => match port_text.parse::<u16>() {
            Ok(0) | Err(_) => return None,
            Ok(port) => (host, port),
        },
        None => (authority, 80),
    };
    let host = canonical_host(host_text);
    if host.is_empty() {
        return None;
    }
    Some((host, port))
}

/// Why a request must be refused (`host_not_allowed` /
/// `origin_not_allowed`), or `None`. The proxy attaches the
/// operator's subscription credential to whatever reaches it, so
/// a web page in the operator's browser must not drive it: only
/// loopback Host names pass (a DNS-rebound hostname fails), and
/// any Origin other than the proxy's own authority is a
/// cross-site browser request. Browsers omit Origin on GET but
/// always send the unforgeable `Sec-Fetch-Site`, so it is judged
/// too. Non-browser clients send neither and are unaffected.
/// Rust accepts loopback binds only, so there is no wildcard
/// branch (Python's explicit LAN opt-in has no Rust caller).
fn local_request_error(
    host_header: &str,
    origin: Option<&str>,
    fetch_site: Option<&str>,
) -> Option<&'static str> {
    let target = parse_authority(host_header);
    let Some(target) = target else {
        return Some("host_not_allowed");
    };
    if !LOOPBACK_HOSTS.contains(&target.0.as_str()) {
        return Some("host_not_allowed");
    }
    if let Some(origin) = origin {
        let Some((scheme, rest)) = origin.trim().split_once("://") else {
            return Some("origin_not_allowed");
        };
        if !scheme.eq_ignore_ascii_case("http") || parse_authority(rest) != Some(target) {
            return Some("origin_not_allowed");
        }
    }
    if let Some(site) = fetch_site
        && !UNFORGED_FETCH_SITES.contains(&site.trim().to_ascii_lowercase().as_str())
    {
        return Some("origin_not_allowed");
    }
    None
}

/// Guard middleware: judges Host/Origin/Sec-Fetch-Site before
/// any credential lookup or body buffering.
async fn guard_proxy_request(request: Request, next: Next) -> Response {
    let headers = request.headers();
    let host = headers
        .get(axum::http::header::HOST)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let origin = headers
        .get(axum::http::header::ORIGIN)
        .and_then(|value| value.to_str().ok());
    let fetch_site = headers
        .get(HeaderName::from_static("sec-fetch-site"))
        .and_then(|value| value.to_str().ok());
    if let Some(code) = local_request_error(host, origin, fetch_site) {
        return json_error(StatusCode::FORBIDDEN, REFUSAL_MESSAGE, code);
    }
    next.run(request).await
}

/// OpenAI-style error JSON: `{"error":{"message","type","code"}}`.
fn json_error(status: StatusCode, message: &str, code: &str) -> Response {
    let body = json!({"error": {"message": message, "type": code, "code": code}});
    (status, Json(body)).into_response()
}

/// Credential-owner error text, bounded. Value-freedom is the
/// adapter's contract; the bound keeps a chatty owner harmless.
fn bound_auth_error(message: &str) -> String {
    let truncated: String = message.chars().take(MAX_AUTH_ERROR_CHARS).collect();
    if message.chars().count() > MAX_AUTH_ERROR_CHARS {
        format!("{truncated}…")
    } else {
        truncated
    }
}

// ---- handlers -----------------------------------------------------------

/// Stripped when forwarding upstream: `host`/`content-length`
/// are recomputed by the client, `authorization` is replaced
/// with ours; everything else passes through. The same set
/// filters upstream response headers, except `content-encoding`
/// is kept: unlike Python (whose client auto-decodes), our
/// client passes bytes through raw, so dropping the encoding
/// marker would corrupt the body. Transparent bytes stay
/// transparent.
const STRIPPED_HEADERS: [&str; 11] = [
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "authorization",
];

/// `GET /health`: never goes upstream.
async fn proxy_health(State(port): State<Arc<dyn SubscriptionProxyPort>>) -> Response {
    let body = json!({
        "status": "ok",
        "upstream": port.display_name(),
        "authenticated": port.authenticated(),
    });
    (StatusCode::OK, Json(body)).into_response()
}

/// `/v1/{tail}` for every method: allowlist, credential, bounded
/// body, one forward, at most one 401/429 retry, then stream.
async fn proxy_forward(
    State(port): State<Arc<dyn SubscriptionProxyPort>>,
    request: Request,
) -> Response {
    let (parts, body) = request.into_parts();
    let rel_path = format!(
        "/{}",
        parts
            .uri
            .path()
            .strip_prefix("/v1")
            .unwrap_or(parts.uri.path())
            .trim_start_matches('/')
    );
    if !port.allowed_paths().contains(&rel_path.as_str()) {
        let mut allowed = port.allowed_paths().to_vec();
        allowed.sort_unstable();
        let message = format!(
            "Path /v1{rel_path} is not forwarded by this proxy. Allowed: {}",
            allowed.join(", ")
        );
        return json_error(StatusCode::NOT_FOUND, &message, "path_not_allowed");
    }
    let credential = match port.credential(None).await {
        Ok(credential) => credential,
        Err(message) => {
            return json_error(
                StatusCode::UNAUTHORIZED,
                &bound_auth_error(&message),
                "upstream_auth_failed",
            );
        }
    };
    let bytes = match axum::body::to_bytes(body, MAX_REQUEST_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body exceeds 10,000,000 bytes",
                "body_too_large",
            );
        }
    };
    let query = parts.uri.query().map(str::to_owned);
    let first = forward_once(
        &parts.method,
        &rel_path,
        query.as_deref(),
        &parts.headers,
        &bytes,
        &credential,
    )
    .await;
    let response = match first {
        Ok(response) => response,
        Err(error_response) => return error_response,
    };
    let status = response.status().as_u16();
    if status == 401 || status == 429 {
        // One-shot retry with a fresh credential, decided before
        // anything streams to the client. A refused retry
        // credential streams the original response untouched.
        if let Ok(retry) = port.credential(Some(status)).await {
            drop(response);
            return match forward_once(
                &parts.method,
                &rel_path,
                query.as_deref(),
                &parts.headers,
                &bytes,
                &retry,
            )
            .await
            {
                Ok(retry_response) => stream_back(retry_response).await,
                Err(error_response) => error_response,
            };
        }
    }
    stream_back(response).await
}

/// One upstream attempt with `credential`: method, adapter-base
/// URL plus allowlisted path plus verbatim query, filtered
/// headers, our authorization value. Redirects stay disabled;
/// error text stays fixed and value-free.
async fn forward_once(
    method: &Method,
    rel_path: &str,
    query: Option<&str>,
    headers: &HeaderMap,
    body: &axum::body::Bytes,
    credential: &ProxyCredential,
) -> Result<reqwest::Response, Response> {
    let mut url = format!("{}{rel_path}", credential.base_url.trim_end_matches('/'));
    if let Some(query) = query {
        url.push('?');
        url.push_str(query);
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(
            UPSTREAM_CONNECT_TIMEOUT_SECS,
        ))
        .build();
    let client = match client {
        Ok(client) => client,
        Err(_) => {
            return Err(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "proxy session init failed",
                "proxy_error",
            ));
        }
    };
    let reqwest_method = match reqwest::Method::from_bytes(method.as_str().as_bytes()) {
        Ok(reqwest_method) => reqwest_method,
        Err(_) => {
            return Err(json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "proxy cannot forward this method",
                "proxy_error",
            ));
        }
    };
    let mut forward = HeaderMap::new();
    for (name, value) in headers.iter() {
        if STRIPPED_HEADERS.contains(&name.as_str()) {
            continue;
        }
        forward.append(name, value.clone());
    }
    for (name, value) in &credential.extra_headers {
        let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(name.as_bytes()),
            value.parse::<axum::http::HeaderValue>(),
        ) else {
            continue;
        };
        if !forward.contains_key(&name) {
            forward.insert(name, value);
        }
    }
    let authorization = format!("{} {}", credential.token_type, credential.bearer);
    let Ok(authorization) = authorization.parse::<axum::http::HeaderValue>() else {
        return Err(json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "proxy credential unusable",
            "proxy_error",
        ));
    };
    forward.insert(axum::http::header::AUTHORIZATION, authorization);
    let mut request = client.request(reqwest_method, url).headers(forward);
    if !body.is_empty() {
        request = request.body(body.clone());
    }
    match request.send().await {
        Ok(response) => Ok(response),
        Err(error) if error.is_timeout() => Err(json_error(
            StatusCode::GATEWAY_TIMEOUT,
            "upstream request timed out",
            "upstream_timeout",
        )),
        Err(_) => Err(json_error(
            StatusCode::BAD_GATEWAY,
            "upstream connection failed",
            "upstream_unreachable",
        )),
    }
}

/// Relay status plus filtered headers, then the body
/// chunk-by-chunk, byte-transparent (no SSE shim).
async fn stream_back(response: reqwest::Response) -> Response {
    let status =
        StatusCode::from_u16(response.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);
    for (name, value) in response.headers().iter() {
        if STRIPPED_HEADERS.contains(&name.as_str()) {
            continue;
        }
        builder = builder.header(name, value);
    }
    builder
        .body(Body::from_stream(response.bytes_stream()))
        .unwrap_or_else(|_| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "proxy cannot stream upstream response",
                "proxy_error",
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Bare fixture tokens only: an Authorization value is always
    // built at runtime (`format!("Bearer {}", tok)`), never
    // spelled contiguously in source.
    const UPSTREAM_TOK: &str = "tok-fake-upstream";
    const UPSTREAM_TOK2: &str = "tok-fake-upstream-retry";
    const CLIENT_TOK: &str = "tok-fake-client";

    fn bearer_value(tok: &str) -> String {
        format!("Bearer {}", tok)
    }

    /// Counting fake port: scripted allowlist/display/auth plus a
    /// configurable retry credential.
    struct FakePort {
        allowed: Vec<&'static str>,
        display: &'static str,
        authenticated: bool,
        base_url: String,
        first_bearer: String,
        retry_bearer: Option<String>,
        credential_calls: AtomicUsize,
        retry_calls: AtomicUsize,
    }

    impl FakePort {
        fn refuses() -> Self {
            Self {
                allowed: vec!["/chat/completions"],
                display: "Fake test upstream",
                authenticated: true,
                base_url: "http://127.0.0.1:1/".to_owned(),
                first_bearer: UPSTREAM_TOK.to_owned(),
                retry_bearer: None,
                credential_calls: AtomicUsize::new(0),
                retry_calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait::async_trait]
    impl SubscriptionProxyPort for FakePort {
        fn allowed_paths(&self) -> &[&str] {
            &self.allowed
        }

        async fn credential(&self, retry_status: Option<u16>) -> Result<ProxyCredential, String> {
            match retry_status {
                None => {
                    self.credential_calls.fetch_add(1, Ordering::SeqCst);
                    Ok(ProxyCredential::new(
                        self.base_url.clone(),
                        self.first_bearer.clone(),
                    ))
                }
                Some(_) => {
                    self.retry_calls.fetch_add(1, Ordering::SeqCst);
                    self.retry_bearer.clone().map_or_else(
                        || Err("no retry credential".to_owned()),
                        |bearer| Ok(ProxyCredential::new(self.base_url.clone(), bearer)),
                    )
                }
            }
        }

        fn display_name(&self) -> &str {
            self.display
        }

        fn authenticated(&self) -> bool {
            self.authenticated
        }
    }

    /// Raw HTTP/1.1 GET with full header control (hyper never sees
    /// a forged Host from a high-level client). `Connection: close`
    /// framing keeps reads exact. Returns (status, body).
    fn raw_get(
        addr: std::net::SocketAddr,
        host: Option<&str>,
        extra: &[(&str, &str)],
        path: &str,
    ) -> (u16, String) {
        let mut stream = std::net::TcpStream::connect(addr).expect("proxy conn");
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
            .expect("proxy read timeout");
        let mut head = format!("GET {path} HTTP/1.1\r\n");
        if let Some(host) = host {
            head.push_str(&format!("Host: {host}\r\n"));
        }
        for (name, value) in extra {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("Connection: close\r\n\r\n");
        stream.write_all(head.as_bytes()).expect("proxy write");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("proxy read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let status: u16 = text
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .expect("proxy status");
        let body = text.split("\r\n\r\n").nth(1).unwrap_or("").to_owned();
        (status, body)
    }

    fn error_code(body: &str) -> String {
        serde_json::from_str::<serde_json::Value>(body)
            .expect("proxy error json")
            .pointer("/error/code")
            .and_then(serde_json::Value::as_str)
            .expect("proxy error code")
            .to_owned()
    }

    // Multi-threaded: the blocking raw socket client below
    // must not starve the served router on one thread.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn subscription_proxy_rejects_cross_origin_before_credentials() {
        let port = std::sync::Arc::new(FakePort::refuses());
        let seen = std::sync::Arc::clone(&port);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("proxy bind");
        let addr = listener.local_addr().expect("proxy addr");
        let server = tokio::spawn(async move {
            axum::serve(listener, subscription_proxy_router(port))
                .await
                .expect("proxy serve");
        });
        let host = format!("127.0.0.1:{}", addr.port());

        // Foreign Origin on a loopback Host: refused, no credential.
        let (status, body) = raw_get(
            addr,
            Some(&host),
            &[("Origin", "http://evil.example.com")],
            "/health",
        );
        assert_eq!(status, 403, "{body}");
        assert_eq!(error_code(&body), "origin_not_allowed");

        // Foreign Host: refused, no credential.
        let (status, body) = raw_get(addr, Some("evil.example.com"), &[], "/health");
        assert_eq!(status, 403, "{body}");
        assert_eq!(error_code(&body), "host_not_allowed");

        // Page-made fetch metadata: refused, no credential.
        let (status, body) = raw_get(
            addr,
            Some(&host),
            &[("Sec-Fetch-Site", "cross-site")],
            "/health",
        );
        assert_eq!(status, 403, "{body}");
        assert_eq!(error_code(&body), "origin_not_allowed");

        // Missing Host fails closed too.
        let (status, body) = raw_get(addr, None, &[], "/health");
        assert_eq!(status, 403, "{body}");
        assert_eq!(error_code(&body), "host_not_allowed");

        // Unknown relative path: 404 without a credential lookup.
        let (status, body) = raw_get(addr, Some(&host), &[], "/v1/nope");
        assert_eq!(status, 404, "{body}");
        assert_eq!(error_code(&body), "path_not_allowed");

        // Matching loopback Origin plus unforgeable fetch site pass.
        let origin = format!("http://{host}");
        let (status, body) = raw_get(
            addr,
            Some(&host),
            &[("Origin", &origin), ("Sec-Fetch-Site", "same-origin")],
            "/health",
        );
        assert_eq!(status, 200, "{body}");
        let health: serde_json::Value = serde_json::from_str(&body).expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["upstream"], "Fake test upstream");
        assert_eq!(health["authenticated"], true);

        // Plain non-browser client (neither Origin nor fetch site).
        let (status, _) = raw_get(addr, Some(&host), &[], "/health");
        assert_eq!(status, 200);

        // Nothing above may have touched the credential seam.
        assert_eq!(seen.credential_calls.load(Ordering::SeqCst), 0);
        assert_eq!(seen.retry_calls.load(Ordering::SeqCst), 0);
        server.abort();
    }

    /// One upstream hit, recorded raw: full head bytes plus body.
    struct UpstreamHit {
        head: Vec<u8>,
        body: Vec<u8>,
    }

    /// Scripted blocking upstream: the first hit gets `first_status`
    /// with a tiny JSON body; the second hit (if any) gets a
    /// two-chunk SSE stream with no terminal `[DONE]` frame, so the
    /// test proves transparent bytes rather than a Python-style shim.
    fn spawn_scripted_upstream(
        first_status: u16,
        seen: std::sync::Arc<std::sync::Mutex<Vec<UpstreamHit>>>,
    ) -> std::net::SocketAddr {
        const SSE_FIRST: &[u8] =
            b"data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n";
        const SSE_SECOND: &[u8] = b"data: {\"more\":true}\n\n";
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("upstream bind");
        let addr = listener.local_addr().expect("upstream addr");
        std::thread::spawn(move || {
            for hit_index in 0..2 {
                let (mut stream, _) = listener.accept().expect("upstream accept");
                stream
                    .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                    .expect("upstream timeout");
                let mut head = Vec::new();
                let mut buf = vec![0u8; 4096];
                loop {
                    match stream.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            head.extend_from_slice(&buf[..n]);
                            if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() > 65536 {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let head_end = head
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|i| i + 4)
                    .unwrap_or(head.len());
                let mut body = head.split_off(head_end.min(head.len()));
                let content_length = String::from_utf8_lossy(&head)
                    .lines()
                    .filter_map(|line| {
                        line.strip_prefix("Content-Length:")
                            .or_else(|| line.strip_prefix("content-length:"))
                    })
                    .filter_map(|value| value.trim().parse::<usize>().ok())
                    .next()
                    .unwrap_or(0)
                    .min(65536);
                while body.len() < content_length {
                    let mut chunk = vec![0u8; 4096];
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => body.extend_from_slice(&chunk[..n]),
                        Err(_) => break,
                    }
                }
                body.truncate(content_length);
                seen.lock().expect("upstream seen").push(UpstreamHit {
                    head: head.clone(),
                    body,
                });
                if hit_index == 0 {
                    let payload = format!(
                        "{{\"error\":{{\"message\":\"slow down\",\"type\":\"first_{first_status}\",\"code\":\"first_{first_status}\"}}}}"
                    );
                    let response = format!(
                        "HTTP/1.1 {first_status} Slow\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    stream.write_all(response.as_bytes()).expect("upstream 1st");
                } else {
                    stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        )
                        .expect("upstream sse head");
                    stream.flush().expect("upstream flush");
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    stream.write_all(SSE_FIRST).expect("upstream sse 1");
                    stream.flush().expect("upstream flush");
                    std::thread::sleep(std::time::Duration::from_millis(30));
                    stream.write_all(SSE_SECOND).expect("upstream sse 2");
                    stream.flush().expect("upstream flush");
                }
            }
        });
        addr
    }

    fn upstream_auth_of(hit: &UpstreamHit) -> Option<String> {
        String::from_utf8_lossy(&hit.head).lines().find_map(|line| {
            line.strip_prefix("Authorization:")
                .or_else(|| line.strip_prefix("authorization:"))
                .map(|value| value.trim().to_owned())
        })
    }

    /// One retry-behavior case: `first_status` on hit one, then —
    /// only for 401/429 with a fresh credential — a retried hit two
    /// whose SSE bytes must round-trip exactly.
    async fn run_retry_case(first_status: u16, expect_retry: bool) {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let upstream = spawn_scripted_upstream(first_status, std::sync::Arc::clone(&seen));
        let port = std::sync::Arc::new(FakePort {
            allowed: vec!["/chat/completions"],
            display: "Fake test upstream",
            authenticated: true,
            base_url: format!("http://{upstream}"),
            first_bearer: UPSTREAM_TOK.to_owned(),
            retry_bearer: Some(UPSTREAM_TOK2.to_owned()),
            credential_calls: AtomicUsize::new(0),
            retry_calls: AtomicUsize::new(0),
        });
        let counts = std::sync::Arc::clone(&port);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("proxy bind");
        let addr = listener.local_addr().expect("proxy addr");
        let server = tokio::spawn(async move {
            axum::serve(listener, subscription_proxy_router(port))
                .await
                .expect("proxy serve");
        });
        let client = reqwest::Client::new();
        let response = client
            .post(format!("http://{addr}/v1/chat/completions?stream=true"))
            .header("authorization", bearer_value(CLIENT_TOK))
            .header("x-test-passthrough", "yes")
            .body(r#"{"model":"fake","stream":true}"#)
            .send()
            .await
            .expect("proxy post");
        let status = response.status().as_u16();
        let body = response.bytes().await.expect("proxy body");
        server.abort();
        let hits = seen.lock().expect("upstream seen");

        assert_eq!(counts.credential_calls.load(Ordering::SeqCst), 1);
        if expect_retry {
            assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
            assert_eq!(counts.retry_calls.load(Ordering::SeqCst), 1);
            assert_eq!(hits.len(), 2, "one retry, exactly two upstream hits");
            assert_eq!(
                upstream_auth_of(&hits[0]).as_deref(),
                Some(&*bearer_value(UPSTREAM_TOK))
            );
            assert_eq!(
                upstream_auth_of(&hits[1]).as_deref(),
                Some(&*bearer_value(UPSTREAM_TOK2))
            );
            // Transparent SSE: terminal finish_reason but no
            // `[DONE]` appended by the proxy.
            assert_eq!(
                body.as_ref(),
                b"data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"finish_reason\":\"stop\"}]}\n\ndata: {\"more\":true}\n\n"
                    .as_slice()
            );
        } else {
            assert_eq!(status, first_status);
            assert_eq!(counts.retry_calls.load(Ordering::SeqCst), 0);
            assert_eq!(hits.len(), 1, "no retry on {first_status}");
            assert_eq!(
                upstream_auth_of(&hits[0]).as_deref(),
                Some(&*bearer_value(UPSTREAM_TOK))
            );
        }
        // The client's own credential never travels upstream, and
        // the request body plus query survive the forward.
        for hit in hits.iter() {
            let raw = [hit.head.as_slice(), hit.body.as_slice()].concat();
            assert!(
                !raw.windows(CLIENT_TOK.len())
                    .any(|w| w == CLIENT_TOK.as_bytes()),
                "client credential leaked upstream"
            );
        }
        assert_eq!(
            hits[0].body,
            br#"{"model":"fake","stream":true}"#.as_slice()
        );
        assert!(
            String::from_utf8_lossy(&hits[0].head).contains("/chat/completions?stream=true"),
            "query preserved verbatim"
        );
        assert!(
            String::from_utf8_lossy(&hits[0].head).contains("x-test-passthrough: yes"),
            "ordinary headers pass through"
        );
    }

    #[tokio::test]
    async fn subscription_proxy_stream_and_one_retry() {
        run_retry_case(429, true).await;
        run_retry_case(401, true).await;
        run_retry_case(500, false).await;
    }

    #[test]
    fn proxy_bind_loopback_rule() {
        for host in [
            "127.0.0.1",
            "127.0.0.2",
            "::1",
            "[::1]",
            "localhost",
            "localhost.",
            "LOCALHOST",
        ] {
            assert!(proxy_bind_is_loopback(host), "{host}");
        }
        for host in [
            "",
            "0.0.0.0",
            "::",
            "8.8.8.8",
            "evil.example.com",
            "localhost.evil.com",
            "127.0.0.1:1",
            "[::1",
            "fe80::1",
        ] {
            assert!(!proxy_bind_is_loopback(host), "{host}");
        }
    }

    #[tokio::test]
    async fn proxy_bind_listener_loopback_only() {
        let listener = bind_proxy_listener("127.0.0.1", 0)
            .await
            .expect("loopback bind");
        assert!(
            listener
                .local_addr()
                .expect("bound addr")
                .ip()
                .is_loopback()
        );
        let refused = bind_proxy_listener("0.0.0.0", 0).await;
        assert!(
            matches!(refused, Err(ProxyBindError::RefusedNonLoopback)),
            "non-loopback refused before any bind"
        );
        bind_proxy_listener("localhost", 0)
            .await
            .expect("localhost bind");
    }
}
