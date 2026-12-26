//! Injected async HTTP transport seam shared by every HTTP platform.
//!
//! Adapters never construct a concrete HTTP client themselves; they are
//! given an [`HttpTransport`] at construction. The default production
//! implementation is [`ReqwestTransport`]; tests inject [`FakeTransport`]
//! so no network is touched. Base URLs always come from adapter config
//! (itself seeded from environment variables by the caller) — this crate
//! never hardcodes a port number.

pub mod lines;
pub mod ws;

use hermes_gateway::AdapterError;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Mutex;

/// One outbound HTTP request handed to the transport.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpRequest {
    /// HTTP method, e.g. `"POST"`.
    pub method: String,
    /// Full request URL (base URL + path, built by the adapter).
    pub url: String,
    /// Ordered headers; order is preserved for byte-shape assertions.
    pub headers: Vec<(String, String)>,
    /// Raw request body bytes (empty for bodyless requests).
    pub body: Vec<u8>,
    /// Pinned dial addresses for the URL host (empty = the
    /// transport's normal DNS resolution). When non-empty, the
    /// production transport dials only these socket addresses, using
    /// a dedicated resolver with proxies disabled, while
    /// the `Host` header, TLS SNI, and certificate name stay the
    /// URL's original host. The WhatsApp adapter captures these at
    /// proof time so a DNS rebind between the credential-free proof
    /// and the authenticated follow-up cannot redirect the bearer
    /// token to a different listener (see `whatsapp.rs`).
    pub connect_addrs: Vec<std::net::SocketAddr>,
}

impl HttpRequest {
    /// Bodyless request with the given method and URL.
    pub fn new(method: &str, url: impl Into<String>) -> Self {
        Self {
            method: method.to_owned(),
            url: url.into(),
            headers: Vec::new(),
            body: Vec::new(),
            connect_addrs: Vec::new(),
        }
    }

    /// Pin the dial addresses for the URL host, returning `self`
    /// for chaining (see [`HttpRequest::connect_addrs`]).
    pub fn pinned(mut self, addrs: Vec<std::net::SocketAddr>) -> Self {
        self.connect_addrs = addrs;
        self
    }

    /// Append a header, returning `self` for chaining.
    pub fn header(mut self, name: &str, value: impl Into<String>) -> Self {
        self.headers.push((name.to_owned(), value.into()));
        self
    }

    /// First value of header `name` (case-insensitive), if present.
    pub fn header_value(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// JSON body plus `Content-Type: application/json`.
    pub fn json(mut self, value: &Value) -> Self {
        self.body = serde_json::to_vec(value).unwrap_or_default();
        self.headers
            .push(("Content-Type".to_owned(), "application/json".to_owned()));
        self
    }

    /// Raw text body with an explicit content type.
    pub fn text_body(mut self, content_type: &str, body: impl Into<Vec<u8>>) -> Self {
        self.body = body.into();
        self.headers
            .push(("Content-Type".to_owned(), content_type.to_owned()));
        self
    }

    /// Body decoded as UTF-8 lossily (for assertions and error text).
    pub fn body_text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// Body parsed as JSON, if it is valid JSON.
    pub fn body_json(&self) -> Option<Value> {
        serde_json::from_slice(&self.body).ok()
    }
}

/// One completed HTTP response from the transport.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Raw response body bytes.
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Response with a text body.
    pub fn text(status: u16, body: impl Into<String>) -> Self {
        Self {
            status,
            body: body.into().into_bytes(),
        }
    }

    /// Response with a JSON body value.
    pub fn json(status: u16, value: &Value) -> Self {
        Self {
            status,
            body: serde_json::to_vec(value).unwrap_or_default(),
        }
    }

    /// Body decoded as UTF-8 lossily.
    pub fn text_lossy(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// Body parsed as JSON.
    pub fn json_value(&self) -> Result<Value, serde_json::Error> {
        serde_json::from_slice(&self.body)
    }
}

/// Transport-level failure (DNS, connect, TLS, timeout). Adapters map
/// this to [`AdapterError::Platform`] with their platform id.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    /// The request never produced an HTTP response.
    #[error("network error: {0}")]
    Network(String),
    /// The peer answered with a redirect (3xx). The production
    /// transport refuses to follow it: a redirect could carry a
    /// bearer token (or a token-bearing URL path) to a different
    /// origin/listener than the one the adapter authenticated.
    #[error("redirect refused: HTTP {0} (redirects are never followed with credentials)")]
    Redirect(u16),
}

/// The async HTTP seam every HTTP adapter sends through.
#[async_trait::async_trait]
pub trait HttpTransport: Send + Sync {
    /// Execute one request and return the raw response.
    async fn request(&self, req: HttpRequest) -> Result<HttpResponse, TransportError>;
}

/// Production transport backed by a shared `reqwest::Client`.
/// Redirects are never followed (`Policy::none`): adapters send
/// bearer credentials, and following a 3xx could replay them to a
/// different origin or listener than the authenticated one. A 3xx
/// response surfaces as [`TransportError::Redirect`] instead.
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    /// Build with default timeouts (30s total per request).
    pub fn new() -> Result<Self, TransportError> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| TransportError::Network("transport failure".to_owned()))?;
        Ok(Self { client })
    }
}

/// Error-kind string for a `reqwest` failure. The raw `reqwest`
/// error is never interpolated: its `Display` embeds the request
/// URL, which may carry userinfo credentials or (for some
/// platforms) a token-bearing path segment.
fn reqwest_error_kind(e: &reqwest::Error) -> &'static str {
    if e.is_dns() {
        "dns failure"
    } else if e.is_timeout() {
        "timeout"
    } else if e.is_connect() {
        "connect failure"
    } else if e.is_request() {
        "request failure"
    } else {
        "transport failure"
    }
}

/// Fail-on-miss DNS resolver for pinned platform requests: serves
/// only the caller-pinned addresses for the verified canonical host
/// and refuses every other lookup without falling back to system DNS.
struct PinnedPlatformsResolver {
    host: String,
    addrs: Vec<std::net::SocketAddr>,
}

#[derive(Debug, thiserror::Error)]
#[error("pinned execution refused: host not covered by pin")]
struct PinnedHostMissing;

impl reqwest::dns::Resolve for PinnedPlatformsResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        if name
            .as_str()
            .trim_end_matches('.')
            .eq_ignore_ascii_case(&self.host)
        {
            let addrs = self.addrs.clone();
            Box::pin(async move { Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs) })
        } else {
            Box::pin(async { Err(PinnedHostMissing.into()) })
        }
    }
}

/// Verify the actual URL passed to reqwest and build its sole resolver.
fn validate_pinned_target(
    url: &str,
    connect_addrs: Vec<std::net::SocketAddr>,
) -> Result<(reqwest::Url, PinnedPlatformsResolver), TransportError> {
    let parsed = reqwest::Url::parse(url)
        .map_err(|_| TransportError::Network("pinned execution refused: invalid URL".to_owned()))?;
    let raw_host = parsed
        .host_str()
        .ok_or_else(|| TransportError::Network("pinned execution refused: no host".to_owned()))?;
    let host = raw_host.trim_end_matches('.').to_ascii_lowercase();
    if host.is_empty() {
        return Err(TransportError::Network(
            "pinned execution refused: empty host".to_owned(),
        ));
    }
    let url_port = parsed.port_or_known_default().ok_or_else(|| {
        TransportError::Network("pinned execution refused: unknown port".to_owned())
    })?;
    let ip_literal = raw_host
        .trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .ok();
    for addr in &connect_addrs {
        if addr.port() != 0 && addr.port() != url_port {
            return Err(TransportError::Network(
                "pinned execution refused: port mismatch".to_owned(),
            ));
        }
        if let Some(ip) = ip_literal
            && addr.ip() != ip
        {
            return Err(TransportError::Network(
                "pinned execution refused: IP-literal mismatch".to_owned(),
            ));
        }
    }
    Ok((
        parsed,
        PinnedPlatformsResolver {
            host,
            addrs: connect_addrs,
        },
    ))
}

fn pinned_client(resolver: PinnedPlatformsResolver) -> Result<reqwest::Client, TransportError> {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .dns_resolver(resolver)
        .build()
        .map_err(|_| TransportError::Network("transport failure".to_owned()))
}

impl Default for ReqwestTransport {
    fn default() -> Self {
        Self::new().expect("reqwest client with default config builds")
    }
}

#[async_trait::async_trait]
impl HttpTransport for ReqwestTransport {
    async fn request(&self, req: HttpRequest) -> Result<HttpResponse, TransportError> {
        use reqwest::header::{HeaderName, HeaderValue};
        let method = reqwest::Method::from_bytes(req.method.as_bytes())
            .map_err(|_| TransportError::Network("bad method".to_owned()))?;
        // Pinned requests build an ephemeral client that dials only
        // the captured addresses for this URL's host (Host header,
        // TLS SNI, and certificate name stay the URL host) and never
        // consults environment proxies. The shared client would
        // re-resolve DNS per connection, reopening the proof-to-
        // authenticated-request rebind gap the pin exists to close.
        let mut builder = if req.connect_addrs.is_empty() {
            self.client.request(method, &req.url)
        } else {
            let (url, resolver) = validate_pinned_target(&req.url, req.connect_addrs)?;
            pinned_client(resolver)?.request(method, url)
        };
        for (name, value) in &req.headers {
            if let (Ok(n), Ok(v)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(value),
            ) {
                builder = builder.header(n, v);
            }
        }
        if !req.body.is_empty() {
            builder = builder.body(req.body.clone());
        }
        let resp = builder
            .send()
            .await
            .map_err(|e| TransportError::Network(reqwest_error_kind(&e).to_owned()))?;
        if resp.status().is_redirection() {
            return Err(TransportError::Redirect(resp.status().as_u16()));
        }
        let status = resp.status().as_u16();
        let body = resp
            .bytes()
            .await
            .map_err(|e| TransportError::Network(reqwest_error_kind(&e).to_owned()))?
            .to_vec();
        Ok(HttpResponse { status, body })
    }
}

/// Handler closure type for [`FakeTransport::with_handler`].
pub type HandlerFn = dyn Fn(&HttpRequest) -> HttpResponse + Send + Sync;

/// In-memory fake transport for tests: records every request and answers
/// from a FIFO queue of canned responses (or a handler closure). Never
/// touches the network. An exhausted queue is a loud network error, not
/// a silent success.
pub struct FakeTransport {
    requests: Mutex<Vec<HttpRequest>>,
    queue: Mutex<VecDeque<Result<HttpResponse, TransportError>>>,
    handler: Option<std::sync::Arc<HandlerFn>>,
}

impl FakeTransport {
    /// Fake answering from a FIFO queue of responses.
    pub fn from_responses(responses: Vec<HttpResponse>) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            queue: Mutex::new(responses.into_iter().map(Ok).collect()),
            handler: None,
        }
    }

    /// Fake whose every response is produced by `handler`.
    pub fn with_handler<F>(handler: F) -> Self
    where
        F: Fn(&HttpRequest) -> HttpResponse + Send + Sync + 'static,
    {
        Self {
            requests: Mutex::new(Vec::new()),
            queue: Mutex::new(VecDeque::new()),
            handler: Some(std::sync::Arc::new(handler)),
        }
    }

    /// Fake that fails every request at the transport layer.
    pub fn failing(message: &str) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            queue: Mutex::new(VecDeque::from([Err(TransportError::Network(
                message.to_owned(),
            ))])),
            handler: None,
        }
    }

    /// Every request recorded so far, in order.
    pub fn requests(&self) -> Vec<HttpRequest> {
        self.requests.lock().expect("lock").clone()
    }

    /// Number of requests recorded so far.
    pub fn request_count(&self) -> usize {
        self.requests.lock().expect("lock").len()
    }
}

#[async_trait::async_trait]
impl HttpTransport for FakeTransport {
    async fn request(&self, req: HttpRequest) -> Result<HttpResponse, TransportError> {
        self.requests.lock().expect("lock").push(req.clone());
        if let Some(handler) = &self.handler {
            return Ok(handler(&req));
        }
        self.queue
            .lock()
            .expect("lock")
            .pop_front()
            .unwrap_or_else(|| {
                Err(TransportError::Network(
                    "fake transport queue exhausted".to_owned(),
                ))
            })
    }
}

/// Decode one level of `%HH`. Retain undecoded bytes across levels,
/// since escapes in one UTF-8 character can be nested to different depths.
fn percent_decode(bytes: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn has_percent_escape(bytes: &[u8]) -> bool {
    bytes
        .windows(3)
        .any(|w| w[0] == b'%' && w[1].is_ascii_hexdigit() && w[2].is_ascii_hexdigit())
}

/// Scrub one URL token (`scheme://...` up to a delimiter) whose
/// credential-shaped parts must not survive display:
///
/// - percent-encoded bytes anywhere in the URL (an encoded token
///   or encoded `@`/`:` separators survive a plain substring scrub)
///   ⇒ replace the whole token with `scheme://***`;
/// - a `user:pass@` shape inside the path (proxy credentials echoed
///   in the path, outside the authority) ⇒ `scheme://***`;
/// - userinfo in the authority ⇒ `scheme://***@host...` (host and
///   path kept);
/// - any query/fragment ⇒ dropped entirely (queries routinely carry
///   credentials and nested URLs), host and path kept.
///
/// URLs with none of these shapes (including a plain `@` in a path
/// segment) pass through unchanged. Mirrors `cli_tails_a`'s
/// send-error scrub discipline.
fn scrub_url_token(url: &str) -> String {
    let Some((scheme, rest)) = url.split_once("://") else {
        return url.to_owned();
    };
    let authority_end = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
    let (authority, after) = rest.split_at(authority_end);
    if has_percent_escape(authority.as_bytes()) || has_percent_escape(after.as_bytes()) {
        return format!("{scheme}://***");
    }
    let path_end = after.find(['?', '#']).unwrap_or(after.len());
    let (path, _query) = after.split_at(path_end);
    // `user:pass@` smuggled into a path segment (`/.../user:pass@h/...`).
    if path.split(['/', '\\']).any(|seg| {
        seg.split_once('@')
            .is_some_and(|(before_at, _)| before_at.contains(':'))
    }) {
        return format!("{scheme}://***");
    }
    let host_part = match authority.rfind('@') {
        Some(at) => format!("***{}", &authority[at..]),
        None => authority.to_owned(),
    };
    format!("{scheme}://{host_part}{path}")
}

/// Whether a URL token (the part after `scheme://`) carries
/// credential-shaped material: userinfo in the authority, a
/// `user:pass@` shape in a path segment, percent-encoded bytes in
/// authority/path/query/fragment, or any query/fragment at all
/// (queries routinely carry credentials).
fn url_token_has_credentials(url: &str) -> bool {
    let Some((_, rest)) = url.split_once("://") else {
        return false;
    };
    let authority_end = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
    let (authority, after) = rest.split_at(authority_end);
    if authority.contains('@')
        || has_percent_escape(authority.as_bytes())
        || has_percent_escape(after.as_bytes())
    {
        return true;
    }
    if after.contains(['?', '#']) {
        return true;
    }
    let path_end = after.find(['?', '#']).unwrap_or(after.len());
    let (path, _) = after.split_at(path_end);
    path.split(['/', '\\']).any(|seg| {
        seg.split_once('@')
            .is_some_and(|(before_at, _)| before_at.contains(':'))
    })
}

/// Whether `text` contains any URL-shaped credential material (see
/// [`url_token_has_credentials`]). Callers surface only a status /
/// kind when this is true, never the detail itself.
pub(crate) fn text_has_url_credentials(text: &str) -> bool {
    let mut search_from = 0;
    while search_from < text.len() {
        let Some(rel) = text[search_from..].find("://") else {
            break;
        };
        let at = search_from + rel;
        let mut scheme_start = at;
        while scheme_start > 0 {
            let prev = text[..scheme_start].chars().next_back().expect("non-empty");
            if prev.is_ascii_alphanumeric() || matches!(prev, '+' | '-' | '.') {
                scheme_start -= prev.len_utf8();
            } else {
                break;
            }
        }
        let rest_from = at + 3;
        let token_end = text[rest_from..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | '}'))
            .map(|i| rest_from + i)
            .unwrap_or(text.len());
        if url_token_has_credentials(&text[scheme_start..token_end]) {
            return true;
        }
        search_from = token_end;
    }
    false
}

/// Defense-in-depth scrub for provider/transport error text before
/// it is surfaced: remove every occurrence of `token` (substring
/// replacement; empty token scrubs nothing by itself), remove
/// percent-encoded forms of it, strip URL userinfo
/// (`scheme://userinfo@host` becomes `scheme://***@host`), and drop
/// credential-shaped URL path/query material generically (see
/// [`scrub_url_token`]). Mirrors `cli_tails_a`'s send-error scrub.
pub(crate) fn scrub_text_credentials(text: &str, token: &str) -> String {
    let mut out = if token.is_empty() {
        text.to_owned()
    } else {
        text.replace(token, "***")
    };
    // Generic URL-token scrub.
    let mut search_from = 0;
    while search_from < out.len() {
        let Some(rel) = out[search_from..].find("://") else {
            break;
        };
        let at = search_from + rel;
        let mut scheme_start = at;
        while scheme_start > 0 {
            let prev = out[..scheme_start].chars().next_back().expect("non-empty");
            if prev.is_ascii_alphanumeric() || matches!(prev, '+' | '-' | '.') {
                scheme_start -= prev.len_utf8();
            } else {
                break;
            }
        }
        let token_start = scheme_start;
        let rest_from = at + 3;
        let token_end = out[rest_from..]
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>' | ')' | '}'))
            .map(|i| rest_from + i)
            .unwrap_or(out.len());
        let url = out[token_start..token_end].to_owned();
        let replacement = scrub_url_token(&url);
        if replacement == url {
            search_from = token_end;
            continue;
        }
        out = format!(
            "{}{}{}",
            &out[..token_start],
            replacement,
            &out[token_end..]
        );
        search_from = token_start + replacement.len();
    }
    // Percent-encoded token forms: any whitespace-delimited token
    // whose decoded form contains the configured token is dropped.
    if !token.is_empty() && out.contains('%') {
        out = out
            .split_inclusive(|c: char| c.is_whitespace())
            .map(|piece| {
                let core = piece.trim_end();
                let suffix = &piece[core.len()..];
                if encoded_token_needs_redaction(core, token) {
                    format!("***{suffix}")
                } else {
                    piece.to_owned()
                }
            })
            .collect();
    }
    out
}

/// Limit the work spent decoding nested escapes. A still-encoded word
/// after this many passes is omitted because its contents are uncertain.
const MAX_ERROR_PERCENT_DECODE_PASSES: usize = 4;

fn encoded_token_needs_redaction(text: &str, token: &str) -> bool {
    if !has_percent_escape(text.as_bytes()) {
        return false;
    }
    let mut decoded = percent_decode(text.as_bytes());
    for _ in 1..MAX_ERROR_PERCENT_DECODE_PASSES {
        if String::from_utf8_lossy(&decoded).contains(token) {
            return true;
        }
        if !has_percent_escape(&decoded) {
            return false;
        }
        decoded = percent_decode(&decoded);
    }
    String::from_utf8_lossy(&decoded).contains(token) || has_percent_escape(&decoded)
}

/// Map a transport failure to the frozen adapter error type. The
/// surfaced message is kind-only for credential-shaped detail: a
/// redirect carries only its status, and a network detail that
/// contains URL-shaped credentials collapses to
/// `network error: transport failure` instead of echoing the raw
/// provider/transport text. Benign detail is kept after the generic
/// URL scrub ([`scrub_text_credentials`] with no known token;
/// adapters that hold a token scrub it again at their own layer).
pub fn transport_error(platform: &str, err: &TransportError) -> AdapterError {
    let message = match err {
        TransportError::Redirect(status) => format!(
            "redirect refused: HTTP {status} (redirects are never followed with credentials)"
        ),
        TransportError::Network(detail) => {
            if text_has_url_credentials(detail) {
                "network error: transport failure".to_owned()
            } else {
                format!("network error: {}", scrub_text_credentials(detail, ""))
            }
        }
    };
    AdapterError::Platform {
        platform: platform.to_owned(),
        message,
    }
}

/// Error body excerpt length used in provider error messages (mirrors the
/// Python adapters' 200-char truncation).
pub const ERROR_BODY_LIMIT: usize = 200;

/// Return the response unchanged when it is not an HTTP error; otherwise
/// produce a [`AdapterError::Platform`] carrying a truncated body excerpt —
/// status-only when the excerpt contains URL-shaped credentials, and
/// generically URL-scrubbed otherwise (see [`scrub_text_credentials`]).
/// A 3xx is also an error here: no platform adapter consumes a redirect
/// body as success, and a redirect reaching this layer (e.g. via a fake
/// transport in tests) must never be mistaken for the authenticated
/// peer's answer.
pub fn ensure_success(platform: &str, resp: HttpResponse) -> Result<HttpResponse, AdapterError> {
    ensure_success_with_token(platform, resp, "")
}

/// Like [`ensure_success`], additionally scrubbing `token` over the
/// full response body BEFORE truncating to [`ERROR_BODY_LIMIT`] so a
/// token or URL spanning char 200 cannot leak as a truncated prefix.
pub(crate) fn ensure_success_with_token(
    platform: &str,
    resp: HttpResponse,
    token: &str,
) -> Result<HttpResponse, AdapterError> {
    if (300..400).contains(&resp.status) {
        return Err(AdapterError::Platform {
            platform: platform.to_owned(),
            message: format!(
                "HTTP {}: redirect refused; redirects are never followed",
                resp.status
            ),
        });
    }
    if resp.status >= 400 {
        let body = resp.text_lossy();
        // Check and scrub full body BEFORE truncating to ERROR_BODY_LIMIT
        // so credentials spanning the 200-char boundary never leak as
        // truncated prefixes.
        let message = if text_has_url_credentials(&body) {
            format!("HTTP {}", resp.status)
        } else {
            let scrubbed = scrub_text_credentials(&body, token);
            let excerpt: String = scrubbed.chars().take(ERROR_BODY_LIMIT).collect();
            format!("HTTP {}: {}", resp.status, excerpt)
        };
        return Err(AdapterError::Platform {
            platform: platform.to_owned(),
            message,
        });
    }
    Ok(resp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fake_records_and_answers_in_order() {
        let fake = FakeTransport::from_responses(vec![
            HttpResponse::text(200, "one"),
            HttpResponse::json(201, &serde_json::json!({"id": 7})),
        ]);
        let r1 = fake
            .request(HttpRequest::new("POST", "http://x.test/a").json(&serde_json::json!({"k": 1})))
            .await
            .expect("first ok");
        assert_eq!(r1.text_lossy(), "one");
        let r2 = fake
            .request(HttpRequest::new("GET", "http://x.test/b"))
            .await
            .expect("second ok");
        assert_eq!(r2.json_value().expect("json")["id"], 7);
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(reqs[0].body_json().expect("sent json")["k"], 1);
        assert_eq!(
            reqs[0].header_value("content-type"),
            Some("application/json")
        );
    }

    #[tokio::test]
    async fn fake_exhausted_queue_is_error_not_silent_success() {
        let fake = FakeTransport::from_responses(vec![]);
        let err = fake
            .request(HttpRequest::new("GET", "http://x.test"))
            .await
            .expect_err("must fail");
        assert!(err.to_string().contains("queue exhausted"));
    }

    #[test]
    fn ensure_success_rejects_redirects_as_typed_platform_error() {
        let err = ensure_success("demo", HttpResponse::text(302, "see elsewhere"))
            .expect_err("302 must not pass as success");
        match err {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "demo");
                assert!(message.contains("302"), "{message}");
                assert!(message.contains("redirect refused"), "{message}");
            }
            other => panic!("expected Platform error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn reqwest_transport_refuses_redirect_and_never_follows_it() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let recorded = hits.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    continue;
                };
                recorded.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let _ = stream.read(&mut buf).await;
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{port}/secret-path\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        let transport = ReqwestTransport::new().expect("transport builds");
        let err = transport
            .request(
                HttpRequest::new("GET", format!("http://127.0.0.1:{port}/start"))
                    .header("Authorization", "Bearer must-not-redirect"),
            )
            .await
            .expect_err("redirect must be refused, not followed");
        match err {
            TransportError::Redirect(status) => assert_eq!(status, 302),
            other => panic!("expected typed Redirect error, got {other:?}"),
        }
        assert_eq!(
            hits.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the redirect target must never be requested"
        );
    }

    #[test]
    fn ensure_success_status_only_when_detail_has_url_credentials() {
        let secret = "hunter2-secret";
        for body in [
            format!("failed https://user:{secret}@api.example.com/send?token={secret}"),
            format!("dial https://api.example.com/%75ser%3A{secret}@x"),
            format!("see https://api.example.com/help?key={secret}"),
            format!("proxy http://api.example.com/a/user:{secret}@h/b"),
        ] {
            let err = ensure_success("demo", HttpResponse::text(500, body.clone()))
                .expect_err("500 fails");
            match err {
                AdapterError::Platform { message, .. } => {
                    assert_eq!(message, "HTTP 500", "body: {body}");
                    assert!(!message.contains(secret), "{message}");
                    assert!(!message.contains("user:"), "{message}");
                }
                other => panic!("expected Platform error, got {other:?}"),
            }
        }
        // Benign detail (no URL credentials) is kept, scrubbed.
        let err = ensure_success(
            "demo",
            HttpResponse::text(500, "chat not found at https://api.example.com/docs"),
        )
        .expect_err("500 fails");
        assert!(err.to_string().contains("chat not found"), "{err}");
        assert!(
            err.to_string().contains("https://api.example.com/docs"),
            "{err}"
        );
    }

    #[test]
    fn transport_error_kind_only_for_credential_detail() {
        let secret = "hunter2-secret";
        let err = transport_error(
            "demo",
            &TransportError::Network(format!(
                "error sending request for url (https://user:{secret}@api.example.com/send)"
            )),
        );
        match err {
            AdapterError::Platform { message, .. } => {
                assert_eq!(message, "network error: transport failure");
                assert!(!message.contains(secret), "{message}");
            }
            other => panic!("expected Platform error, got {other:?}"),
        }
        // Benign network detail survives the generic scrub.
        let err = transport_error(
            "demo",
            &TransportError::Network("fake transport queue exhausted".to_owned()),
        );
        assert!(err.to_string().contains("queue exhausted"), "{err}");
        // Redirects carry status only.
        let err = transport_error("demo", &TransportError::Redirect(302));
        assert!(err.to_string().contains("302"), "{err}");
    }

    #[test]
    fn scrub_text_credentials_removes_token_and_url_userinfo() {
        let token = "tok-secret-123";
        let scrubbed = scrub_text_credentials(
            &format!("failed https://user:{token}@api.example.com/bot{token}/send {token}"),
            token,
        );
        assert!(!scrubbed.contains(token), "{scrubbed}");
        assert!(!scrubbed.contains("user:"), "{scrubbed}");
        assert!(
            scrubbed.contains("https://***@api.example.com/"),
            "{scrubbed}"
        );
        // Percent-encoded token form in a bare token is dropped.
        let encoded = token.replace('-', "%2D");
        let bare = scrub_text_credentials(&format!("upstream echoed {encoded} back"), token);
        assert!(!bare.contains(&encoded), "{bare}");
        assert_eq!(bare, "upstream echoed *** back");
        // Plain @ in a path segment is not credential-shaped.
        let benign = scrub_text_credentials("https://api.example.com/path@x", token);
        assert_eq!(benign, "https://api.example.com/path@x");
    }

    #[tokio::test]
    async fn reqwest_connect_failure_is_kind_only_never_url() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        drop(listener);
        let secret = "hunter2-secret";
        let transport = ReqwestTransport::new().expect("transport builds");
        let err = transport
            .request(HttpRequest::new(
                "GET",
                format!("http://user:{secret}@127.0.0.1:{port}/send"),
            ))
            .await
            .expect_err("closed port must fail");
        match err {
            TransportError::Network(detail) => {
                assert_eq!(detail, "connect failure", "kind only, no URL echo");
                assert!(!detail.contains(secret), "{detail}");
            }
            other => panic!("expected Network error, got {other:?}"),
        }
    }

    #[test]
    fn ensure_success_passes_2xx_and_rejects_500_with_excerpt() {
        let ok = ensure_success("demo", HttpResponse::text(200, "fine")).expect("2xx passes");
        assert_eq!(ok.status, 200);
        let err = ensure_success("demo", HttpResponse::text(500, "boom happened"))
            .expect_err("500 fails");
        match err {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "demo");
                assert!(message.contains("500"));
                assert!(message.contains("boom happened"));
            }
            other => panic!("expected Platform error, got {other:?}"),
        }
    }

    #[test]
    fn scrub_handles_at_in_password_percent_encoded_authority_backslash_and_boundary_truncation() {
        // Password containing `@` must scrub up to the LAST `@`.
        let scrubbed = scrub_text_credentials("https://user:p@ssword@api.example.com/send", "");
        assert!(!scrubbed.contains("ssword"), "{scrubbed}");
        assert!(
            scrubbed.contains("https://***@api.example.com/send"),
            "{scrubbed}"
        );

        // Percent-encoded authority credentials must be detected and scrubbed.
        assert!(text_has_url_credentials(
            "https://user%3Asecret%40api.example.com/path"
        ));
        let scrubbed = scrub_text_credentials("https://user%3Asecret%40api.example.com/path", "");
        assert_eq!(scrubbed, "https://***");

        // Backslash-delimited authority with percent-encoded secret.
        assert!(text_has_url_credentials("https://bridge.example\\%73ecret"));
        let scrubbed = scrub_text_credentials("https://bridge.example\\%73ecret", "");
        assert_eq!(scrubbed, "https://***");

        // Token spanning char 200 must be scrubbed BEFORE truncation.
        let token = "very-secret-token-spanning-boundary";
        let prefix = "x".repeat(ERROR_BODY_LIMIT - 8);
        let body = format!("{prefix}{token}");
        let err = ensure_success_with_token("demo", HttpResponse::text(400, body), token)
            .expect_err("400 fails");
        let msg = err.to_string();
        assert!(
            !msg.contains("very-secret"),
            "truncated token prefix leaked: {msg}"
        );
    }

    #[tokio::test]
    async fn pinned_target_refuses_port_ip_and_url_mismatches() {
        let transport = ReqwestTransport::new().expect("transport");
        let port_err = transport
            .request(
                HttpRequest::new("GET", "https://bridge.example:8443/send")
                    .pinned(vec!["127.0.0.1:3000".parse().unwrap()]),
            )
            .await
            .expect_err("port mismatch refused");
        assert!(port_err.to_string().contains("port mismatch"), "{port_err}");

        let ip_err = transport
            .request(
                HttpRequest::new("GET", "http://127.0.0.1:3000/send")
                    .pinned(vec!["127.0.0.2:3000".parse().unwrap()]),
            )
            .await
            .expect_err("IP literal mismatch refused");
        assert!(
            ip_err.to_string().contains("IP-literal mismatch"),
            "{ip_err}"
        );

        // WHATWG parses `http:///path` as `http://path/`, with a host.
        assert_eq!(
            reqwest::Url::parse("http:///path").unwrap().host_str(),
            Some("path")
        );
        let bad_url = transport
            .request(
                HttpRequest::new("GET", "file:///path")
                    .pinned(vec!["127.0.0.1:80".parse().unwrap()]),
            )
            .await
            .expect_err("empty host refused");
        assert!(
            bad_url.to_string().contains("pinned execution refused"),
            "{bad_url}"
        );
    }

    #[test]
    fn nested_percent_encoded_bare_token_is_redacted() {
        let token = "fixture-token";
        assert_eq!(
            scrub_text_credentials("upstream fixture%252Dtoken and file%2Etxt", token),
            "upstream *** and file%2Etxt"
        );
        assert_eq!(
            scrub_text_credentials("upstream br%C3%25BCcke", "brücke"),
            "upstream ***"
        );
    }

    #[test]
    fn bracketed_ipv6_does_not_hide_query_credentials() {
        let detail = "see http://[::1]:9000/?key=fixture-value";
        assert!(text_has_url_credentials(detail));
        assert_eq!(scrub_text_credentials(detail, ""), "see http://[::1]:9000/");
    }

    #[test]
    fn url_userinfo_extending_beyond_error_excerpt_is_omitted() {
        let prefix = "x".repeat(ERROR_BODY_LIMIT - 25);
        let body = format!("{prefix} https://fixture:sample-password@example.invalid/path");
        let error = ensure_success("demo", HttpResponse::text(400, body)).unwrap_err();
        assert!(matches!(error, AdapterError::Platform { message, .. } if message == "HTTP 400"));
    }

    #[tokio::test]
    async fn pinned_resolver_refuses_uncovered_name_as_dns_failure() {
        let (_, resolver) = validate_pinned_target(
            "http://covered.invalid:3000/",
            vec!["127.0.0.1:3000".parse().unwrap()],
        )
        .expect("valid pin");
        let error = pinned_client(resolver)
            .expect("pinned client")
            .get("http://uncovered.invalid:3000/")
            .send()
            .await
            .expect_err("missing pin fails in the resolver");
        assert!(error.is_dns());
        assert!(error.is_connect());
        assert_eq!(reqwest_error_kind(&error), "dns failure");
        assert!(
            std::iter::successors(Some(&error as &dyn std::error::Error), |err| err.source(),)
                .any(|cause| cause.is::<PinnedHostMissing>())
        );
    }

    #[tokio::test]
    async fn pinned_request_dials_normalized_idn_and_keeps_http_authority() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let peer = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut header = Vec::new();
            while !header.ends_with(b"\r\n\r\n") {
                header.push(stream.read_u8().await.unwrap());
            }
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
            String::from_utf8(header).unwrap()
        });
        let transport = ReqwestTransport::new().unwrap();
        let url = format!(r"http://brücke.invalid.:{}\path", addr.port());
        let response = transport
            .request(HttpRequest::new("GET", url).pinned(vec![addr]))
            .await
            .expect("pinned normalized request");
        assert_eq!(response.body, b"ok");
        let head = peer.await.unwrap().to_ascii_lowercase();
        assert!(head.starts_with("get /path http/"));
        assert!(head.contains(&format!(
            "\r\nhost: xn--brcke-lva.invalid.:{}\r\n",
            addr.port()
        )));
    }
}
