//! Injectable HTTP transport shared by all HTTP media providers.
//!
//! Providers build a [`HttpRequest`] (JSON, raw bytes, or multipart) and a
//! transport executes it. Tests inject a fake returning recorded-shape
//! payloads, so no test touches the network. The live reqwest transport is
//! behind the `live-http` feature.
//!
//! Base URLs are always injected by the caller. This crate binds no ports
//! and hardcodes none: URL validation refuses non-HTTP schemes, userinfo,
//! and the cloud-metadata address, but otherwise trusts the operator's
//! configured endpoint (loopback/LAN relays included, mirroring the Python
//! trusted-origin rule).

use std::net::SocketAddr;

use crate::error::{MediaError, Result};

/// One file/text part of a multipart request body.
#[derive(Debug, Clone, PartialEq)]
pub struct MultipartPart {
    /// Form field name.
    pub name: String,
    /// File name for file parts (`None` for plain text fields).
    pub filename: Option<String>,
    /// MIME type for file parts.
    pub content_type: Option<String>,
    /// Part bytes (UTF-8 text for plain fields).
    pub data: Vec<u8>,
}

impl MultipartPart {
    /// Plain text form field.
    pub fn field(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            filename: None,
            content_type: None,
            data: value.into().into_bytes(),
        }
    }

    /// File form field.
    pub fn file(
        name: impl Into<String>,
        filename: impl Into<String>,
        content_type: impl Into<String>,
        data: Vec<u8>,
    ) -> Self {
        Self {
            name: name.into(),
            filename: Some(filename.into()),
            content_type: Some(content_type.into()),
            data,
        }
    }
}

/// Request body shapes used by the media providers.
#[derive(Debug, Clone, PartialEq)]
pub enum HttpBody {
    /// JSON payload (chat completions, speech, image generation).
    Json(serde_json::Value),
    /// Raw bytes with a content type.
    Bytes {
        /// Body bytes.
        data: Vec<u8>,
        /// Content-Type header value.
        content_type: String,
    },
    /// Multipart form data (STT uploads, image edits).
    Multipart(Vec<MultipartPart>),
    /// No body (GET polling).
    Empty,
}

/// A normalized HTTP request.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpRequest {
    /// HTTP method (`GET`/`POST`).
    pub method: String,
    /// Absolute URL (already resolved against the injected base URL).
    pub url: String,
    /// Headers (authorization is added by clients, never logged here).
    pub headers: Vec<(String, String)>,
    /// Request body.
    pub body: HttpBody,
}

/// A normalized HTTP response.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpResponse {
    /// HTTP status code.
    pub status: u16,
    /// Response headers (names lowercased).
    pub headers: Vec<(String, String)>,
    /// Response body bytes.
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Parse the body as JSON, mapping any failure to `InvalidResponse`.
    pub fn json(&self, provider: &str) -> Result<serde_json::Value> {
        serde_json::from_slice(&self.body)
            .map_err(|e| MediaError::invalid_response(provider, format!("not JSON: {e}")))
    }

    /// Require a 2xx status, mapping other codes to `HttpStatus`.
    pub fn require_success(&self, provider: &str) -> Result<()> {
        if (200..300).contains(&self.status) {
            Ok(())
        } else {
            Err(MediaError::HttpStatus {
                provider: provider.to_string(),
                status: self.status,
            })
        }
    }

    /// First header value (case-insensitive name), if present.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Injectable HTTP execution. Implementations must never panic on network
/// or payload errors; failures map to [`MediaError::Transport`].
///
/// Redirect policy is the transport's own business, but callers that
/// revalidate every hop themselves (vision downloads) or send
/// credentials that must never leave the intended origin (Brave's
/// `x-subscription-token`) require a transport that does NOT follow
/// redirects internally: [`ReqwestTransport::new`] defaults to
/// `Policy::none()` for exactly that reason, and callers needing
/// automatic redirects must opt in explicitly via
/// [`ReqwestTransport::with_redirect_policy`].
/// Caller-validated `(host, SocketAddr)` pinning pairs for
/// [`HttpTransport::execute_pinned`].
pub type PinnedResolutions = Vec<(String, SocketAddr)>;

/// Check a buffered response against a byte cap (shared by the
/// trait-default limited paths).
fn check_body_cap(resp: HttpResponse, max_body_bytes: usize) -> Result<HttpResponse> {
    if resp.body.len() > max_body_bytes {
        return Err(MediaError::Transport {
            provider: "http".into(),
            detail: format!(
                "response body {} bytes exceeds {max_body_bytes} byte cap",
                resp.body.len()
            ),
        });
    }
    Ok(resp)
}

#[async_trait::async_trait]
pub trait HttpTransport: Send + Sync {
    /// Execute one request and return the normalized response.
    async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse>;

    /// Execute one request pinned to caller-validated addresses:
    /// `resolutions` maps a URL host name (no port) to the socket
    /// addresses the caller already validated (e.g. through an SSRF
    /// guard), so the connection cannot be re-resolved to a different
    /// address than the one that was checked (DNS-rebinding gap).
    /// The request URL keeps its original host name, preserving the
    /// `Host` header and TLS SNI/certificate verification against
    /// that name. A transport that cannot honour the pins must
    /// refuse a non-empty `resolutions` instead of silently
    /// resolving the host itself: re-resolution defeats the guard
    /// the caller just applied.
    ///
    /// The default implementation refuses any non-empty
    /// `resolutions` with a named error and delegates only an empty
    /// pin set to [`execute`](Self::execute). Fakes that record pins
    /// override this and delegate; [`ReqwestTransport`] overrides
    /// it with a dedicated resolver on a freshly built,
    /// proxy-free client. That implementation parses the request
    /// URL once with the same parser reqwest dials with, matches
    /// pins by canonical host (lowercase, trailing dots stripped)
    /// and URL port, refuses port/IP mismatches before any dial,
    /// and refuses any resolver lookup without a matching pin.
    async fn execute_pinned(
        &self,
        req: &HttpRequest,
        resolutions: PinnedResolutions,
    ) -> Result<HttpResponse> {
        if !resolutions.is_empty() {
            return Err(MediaError::Transport {
                provider: "http".into(),
                detail: "pinned execution refused: this transport does not honour caller-validated resolutions".into(),
            });
        }
        self.execute(req).await
    }

    /// Execute one request, refusing a response body larger than
    /// `max_body_bytes`.
    ///
    /// The default implementation (for fakes and transports without a
    /// streaming body reader) runs [`execute`](Self::execute) and then
    /// checks the buffered length — the body was already fully
    /// buffered by then, so this bounds what the caller retains, not
    /// peak transport memory. [`ReqwestTransport`] overrides this with
    /// a streaming chunk loop that stops reading as soon as the cap
    /// is exceeded, so peak retained bytes stay near the cap.
    async fn execute_limited(
        &self,
        req: &HttpRequest,
        max_body_bytes: usize,
    ) -> Result<HttpResponse> {
        let resp = self.execute(req).await?;
        check_body_cap(resp, max_body_bytes)
    }

    /// Pinned variant of [`execute_limited`](Self::execute_limited):
    /// same default body-cap check over
    /// [`execute_pinned`](Self::execute_pinned); [`ReqwestTransport`]
    /// overrides it with the streaming capped read over the pinned
    /// client.
    async fn execute_pinned_limited(
        &self,
        req: &HttpRequest,
        resolutions: PinnedResolutions,
        max_body_bytes: usize,
    ) -> Result<HttpResponse> {
        let resp = self.execute_pinned(req, resolutions).await?;
        check_body_cap(resp, max_body_bytes)
    }
}

/// Validate an operator-injected base URL. Returns the de-trailed-slash form.
pub fn validate_base_url(base: &str) -> Result<String> {
    let trimmed = base.trim().trim_end_matches('/');
    let Some(rest) = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
    else {
        return Err(MediaError::InvalidArgument(format!(
            "base URL must be http(s): {base:?}"
        )));
    };
    if rest.is_empty() || rest.contains(char::is_whitespace) || rest.contains('@') {
        return Err(MediaError::InvalidArgument(format!(
            "base URL host invalid: {base:?}"
        )));
    }
    let host = rest.split('/').next().unwrap_or("");
    // Strip an optional :port suffix for the metadata check (no port policy:
    // the operator's endpoint may legitimately carry one; we just never
    // hardcode one ourselves).
    let host_no_port = host.rsplit_once(':').map_or(host, |(h, _)| h);
    if host_no_port.eq_ignore_ascii_case("169.254.169.254")
        || host_no_port.eq_ignore_ascii_case("metadata.google.internal")
    {
        return Err(MediaError::InvalidArgument(
            "base URL targets cloud metadata service".into(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Join a validated base URL with a relative path (leading `/` tolerated).
pub fn join_url(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// Build an `Authorization: Bearer …` header when a key is configured.
pub fn auth_header(api_key: &Option<String>) -> Vec<(String, String)> {
    match api_key {
        Some(key) if !key.trim().is_empty() => {
            vec![("authorization".into(), format!("Bearer {key}"))]
        }
        _ => Vec::new(),
    }
}

#[cfg(feature = "live-http")]
mod live {
    use super::*;

    /// Live reqwest transport. Base URL comes from the request URL, which
    /// clients built from the operator-injected base.
    pub struct ReqwestTransport {
        client: reqwest::Client,
    }

    impl Default for ReqwestTransport {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Canonical pin host form shared by the URL host, pin keys, and
    /// resolver names: lowercased, trailing dots stripped, IPv6
    /// brackets removed, IP literals in compressed form. Non-ASCII
    /// pin keys are IDNA-normalized through the same URL parser
    /// reqwest uses, so a raw unicode pin key aligns with the
    /// punycode host the wire request carries.
    fn canonical_host(raw: &str) -> String {
        let trimmed = raw.trim();
        let unbracketed = if trimmed.starts_with('[') {
            trimmed
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .unwrap_or(trimmed)
        } else {
            trimmed
        };
        let lowered = unbracketed.to_lowercase();
        if let Ok(ip) = lowered.parse::<std::net::IpAddr>() {
            return ip.to_string();
        }
        let stripped = lowered.trim_end_matches('.');
        if stripped.is_empty() {
            return String::new();
        }
        if !stripped.is_ascii()
            && let Ok(parsed) = reqwest::Url::parse(&format!("http://{stripped}/"))
            && let Some(host) = parsed.host_str()
        {
            let host_lower = host.to_lowercase();
            if let Ok(ip) = host_lower.parse::<std::net::IpAddr>() {
                return ip.to_string();
            }
            return host_lower.trim_end_matches('.').to_string();
        }
        stripped.to_string()
    }

    /// Fail-on-miss DNS resolver for pinned clients. Reqwest's
    /// `resolve_to_addrs` overrides fall through to the configured
    /// resolver on a miss (exact-string map lookup), so a pin miss
    /// in a case/trailing-dot variant would otherwise re-resolve
    /// through system DNS — the address the caller's guard never
    /// approved. This resolver canonicalizes the requested name the
    /// same way as the pins: hit returns the caller-validated
    /// addresses, miss is an error, never a system lookup. The
    /// pre-send coverage check in `ensure_pin_coverage` remains the
    /// primary enforcement (it refuses before any dial); this
    /// resolver is defense in depth for name forms hyper presents
    /// to the connector.
    struct PinnedResolver {
        by_host: std::collections::BTreeMap<String, Vec<SocketAddr>>,
        pin_refused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl reqwest::dns::Resolve for PinnedResolver {
        fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
            let key = canonical_host(name.as_str());
            match self.by_host.get(&key) {
                Some(addrs) => {
                    let addrs = addrs.clone();
                    Box::pin(async move { Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs) })
                }
                None => {
                    self.pin_refused
                        .store(true, std::sync::atomic::Ordering::Release);
                    Box::pin(async move {
                        Err("pinned execution refused: no caller-validated resolution for request host"
                        .to_string()
                        .into())
                    })
                }
            }
        }
    }

    impl ReqwestTransport {
        /// Build with a default client (rustls, no proxy env surprise
        /// beyond reqwest defaults) that never follows redirects
        /// automatically. Redirects are returned to the caller as the
        /// 3xx response they are, so hop-by-hop revalidation (vision
        /// downloads) and credential confinement (Brave) cannot be
        /// bypassed by the client silently re-resolving and following
        /// a `Location` the caller never approved. Callers that
        /// genuinely need automatic redirects opt in explicitly via
        /// [`Self::with_redirect_policy`].
        pub fn new() -> Self {
            Self::no_redirect()
        }

        /// Build a client with `redirect::Policy::none()`: every 3xx is
        /// surfaced as a response, never followed.
        pub fn no_redirect() -> Self {
            Self::with_redirect_policy(reqwest::redirect::Policy::none())
        }

        /// Build around a client with the given redirect policy
        /// (rustls, reqwest defaults otherwise).
        pub fn with_redirect_policy(policy: reqwest::redirect::Policy) -> Self {
            let client = reqwest::Client::builder()
                .redirect(policy)
                .build()
                .expect("reqwest client build failed");
            Self { client }
        }

        /// Build around an existing client (custom TLS/timeout by the
        /// integrator). The client's own redirect policy applies; a
        /// client that follows redirects must not be used where the
        /// caller revalidates hops itself or sends cross-origin
        /// credentials. Pinned execution on any transport builds a
        /// fresh default client with `Policy::none()` (a custom
        /// client's TLS/timeout settings cannot be replayed);
        /// integrators needing both must override the pinned
        /// methods themselves.
        pub fn with_client(client: reqwest::Client) -> Self {
            Self { client }
        }

        /// Refuse pinned execution unless the request URL's host has
        /// a caller-validated pin whose ports (and, for IP-literal
        /// hosts, addresses) match the URL reqwest will actually
        /// dial. The parsed URL goes directly to the request
        /// builder, so the host and port checked are the ones
        /// reqwest dials. Canonical host is `host_str` lowercased with
        /// trailing dots stripped, matching pin keys normalized the
        /// same way in [`Self::pinned_client`]; the URL port is
        /// `port_or_known_default()`. Every pinned address for the
        /// host must carry that port (the reqwest port-`0`
        /// sentinel, which means "use the URL port", is the sole
        /// exception), and an IP-literal URL host must be pinned to
        /// that same IP (hyper may dial a literal without consulting
        /// the resolver). An absent pin, a port/IP mismatch, an
        /// empty pin set, or an unparseable host must never fall
        /// through to a normal resolve: that would dial an address
        /// the caller's guard never approved. Errors name the
        /// canonical host and ports only — never userinfo or the
        /// raw URL.
        fn ensure_pin_coverage(
            req_url: &str,
            resolutions: &PinnedResolutions,
        ) -> Result<reqwest::Url> {
            let refuse = |detail: String| MediaError::Transport {
                provider: "http".into(),
                detail,
            };
            if resolutions.is_empty() {
                return Err(refuse(
                    "pinned execution refused: no caller-validated resolution supplied for the request host"
                        .into(),
                ));
            }
            let Ok(parsed_url) = reqwest::Url::parse(req_url) else {
                return Err(refuse(
                    "pinned execution refused: request URL has no parseable host".into(),
                ));
            };
            let Some(raw_host) = parsed_url.host_str() else {
                return Err(refuse(
                    "pinned execution refused: request URL has no parseable host".into(),
                ));
            };
            let host = canonical_host(raw_host);
            if host.is_empty() {
                return Err(refuse(
                    "pinned execution refused: request URL has no parseable host".into(),
                ));
            }
            let Some(url_port) = parsed_url.port_or_known_default() else {
                return Err(refuse(
                    "pinned execution refused: request URL has no known port".into(),
                ));
            };
            let ip_literal = raw_host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .ok();
            let mut matching = resolutions
                .iter()
                .filter(|(pinned_host, _)| canonical_host(pinned_host) == host)
                .map(|(_, addr)| addr)
                .peekable();
            if matching.peek().is_none() {
                return Err(refuse(format!(
                    "pinned execution refused: no caller-validated resolution for request host {host:?}"
                )));
            }
            for addr in matching {
                if addr.port() != 0 && addr.port() != url_port {
                    return Err(refuse(format!(
                        "pinned execution refused: pinned address port {} does not match request URL port {url_port} for host {host:?}",
                        addr.port()
                    )));
                }
                if let Some(ip) = ip_literal
                    && addr.ip() != ip
                {
                    return Err(refuse(format!(
                        "pinned execution refused: pinned address does not match IP-literal request host {host:?}"
                    )));
                }
            }
            Ok(parsed_url)
        }

        /// Fresh client resolving only the caller-validated
        /// `resolutions`, always with
        /// `Policy::none()`: pinned execution is the
        /// manual-redirect callers' path (a reqwest 0.13 `Policy`
        /// is not cloneable, and following redirects on a pinned
        /// client would defeat per-hop revalidation anyway).
        /// Reqwest's resolve semantics keep the
        /// URL's host name (and URL port) for the `Host` header and
        /// TLS SNI/verification while dialing the pinned address —
        /// the hostname is never re-resolved. Built per pinned call:
        /// overrides differ per hop, and guarded fetches are
        /// low-volume; connection pooling across hops is the cost.
        pub(super) fn pinned_client(
            &self,
            resolutions: &PinnedResolutions,
        ) -> Result<(
            reqwest::Client,
            std::sync::Arc<std::sync::atomic::AtomicBool>,
        )> {
            // Pin keys normalized exactly as the URL host in
            // `ensure_pin_coverage` (lowercase, trailing dots
            // stripped, IP literals compressed), so a pin registered
            // as `EXAMPLE.test.` matches a request to
            // `example.test` and vice versa. Empty canonical keys
            // carry no dialable host and are dropped.
            let mut by_host: std::collections::BTreeMap<String, Vec<SocketAddr>> =
                std::collections::BTreeMap::new();
            for (host, addr) in resolutions {
                let key = canonical_host(host);
                if key.is_empty() {
                    continue;
                }
                by_host.entry(key).or_default().push(*addr);
            }
            let pin_refused = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            // `no_proxy()`: guarded requests must dial the pinned
            // addresses directly. With automatic proxies enabled an
            // environment proxy would resolve the host itself,
            // defeating every pin (and the SSRF guard behind it).
            let client = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .no_proxy()
                .dns_resolver(PinnedResolver {
                    by_host,
                    pin_refused: pin_refused.clone(),
                })
                .build()
                .map_err(|e| MediaError::Transport {
                    provider: "http".into(),
                    detail: Self::error_kind(&e),
                })?;
            Ok((client, pin_refused))
        }

        /// Error text for a reqwest failure: kind/status only, never
        /// the raw error display (which embeds the request URL and
        /// could leak userinfo stored in a configured base URL).
        /// A resolver error can also be a connection error or a
        /// timeout. Report DNS first so callers can fail closed.
        pub(super) fn error_kind(e: &reqwest::Error) -> String {
            if e.is_dns() {
                "DNS resolution failed".to_string()
            } else if e.is_timeout() {
                "request timed out".to_string()
            } else if e.is_redirect() {
                "redirect refused".to_string()
            } else if let Some(status) = e.status() {
                format!("HTTP {}", status.as_u16())
            } else if e.is_connect() {
                "connection failed".to_string()
            } else if e.is_body() || e.is_decode() {
                "response body failed".to_string()
            } else {
                "request failed".to_string()
            }
        }

        fn cap_error(max_body_bytes: usize) -> MediaError {
            MediaError::Transport {
                provider: "http".into(),
                detail: format!("response body exceeds {max_body_bytes} byte cap"),
            }
        }

        fn request_builder(
            client: &reqwest::Client,
            req: &HttpRequest,
            url: impl reqwest::IntoUrl,
        ) -> Result<reqwest::RequestBuilder> {
            let provider = "http";
            let mut builder = match req.method.as_str() {
                "GET" => client.get(url),
                "POST" => client.post(url),
                "PATCH" => client.patch(url),
                other => {
                    return Err(MediaError::Transport {
                        provider: provider.into(),
                        detail: format!("unsupported method {other}"),
                    });
                }
            };
            for (k, v) in &req.headers {
                builder = builder.header(k.as_str(), v.as_str());
            }
            builder = match &req.body {
                HttpBody::Json(v) => builder.json(v),
                HttpBody::Bytes { data, content_type } => builder
                    .header("content-type", content_type.as_str())
                    .body(data.clone()),
                HttpBody::Multipart(parts) => {
                    let mut form = reqwest::multipart::Form::new();
                    for p in parts {
                        form = match (&p.filename, &p.content_type) {
                            (Some(fname), Some(ct)) => {
                                let part = reqwest::multipart::Part::bytes(p.data.clone())
                                    .file_name(fname.clone())
                                    .mime_str(ct)
                                    .map_err(|e| MediaError::Transport {
                                        provider: provider.into(),
                                        detail: format!("multipart part: {}", Self::error_kind(&e)),
                                    })?;
                                form.part(p.name.clone(), part)
                            }
                            _ => form.text(
                                p.name.clone(),
                                String::from_utf8_lossy(&p.data).into_owned(),
                            ),
                        };
                    }
                    builder.multipart(form)
                }
                HttpBody::Empty => builder,
            };
            Ok(builder)
        }

        /// Send over `client` and read the body. With `max` set, a
        /// declared `content-length` over the cap is refused before
        /// the body is read and chunks accumulate only while they
        /// fit — reading stops the moment the cap is exceeded, so a
        /// hostile or broken endpoint cannot make this transport
        /// buffer unboundedly before the caller checks the length.
        /// Residual: the cap counts the bytes reqwest hands to the
        /// chunk loop (wire bytes without a decoding feature). Either
        /// way retained memory is bounded by the cap, but
        /// decompression CPU before the cap trips is not separately
        /// bounded.
        async fn send(
            client: &reqwest::Client,
            req: &HttpRequest,
            url: impl reqwest::IntoUrl,
            max_body_bytes: Option<usize>,
        ) -> Result<HttpResponse> {
            let provider = "http";
            let builder = Self::request_builder(client, req, url)?;
            let mut resp = builder.send().await.map_err(|e| MediaError::Transport {
                provider: provider.into(),
                detail: Self::error_kind(&e),
            })?;
            let status = resp.status().as_u16();
            let headers: Vec<(String, String)> = resp
                .headers()
                .iter()
                .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
                .collect();
            if let (Some(cap), Some(declared)) = (max_body_bytes, resp.content_length())
                && declared > cap as u64
            {
                return Err(Self::cap_error(cap));
            }
            let mut body: Vec<u8> = Vec::new();
            loop {
                let chunk = resp.chunk().await.map_err(|e| MediaError::Transport {
                    provider: provider.into(),
                    detail: Self::error_kind(&e),
                })?;
                let Some(chunk) = chunk else { break };
                if let Some(cap) = max_body_bytes
                    && body.len() + chunk.len() > cap
                {
                    return Err(Self::cap_error(cap));
                }
                body.extend_from_slice(&chunk);
            }
            Ok(HttpResponse {
                status,
                headers,
                body,
            })
        }

        async fn send_pinned(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
            max_body_bytes: Option<usize>,
        ) -> Result<HttpResponse> {
            let url = Self::ensure_pin_coverage(&req.url, &resolutions)?;
            let (client, pin_refused) = self.pinned_client(&resolutions)?;
            Self::send(&client, req, url, max_body_bytes)
                .await
                .map_err(|err| {
                    if pin_refused.load(std::sync::atomic::Ordering::Acquire) {
                        MediaError::Transport {
                            provider: "http".into(),
                            detail:
                                "pinned execution refused: host not covered by caller-validated pin"
                                    .into(),
                        }
                    } else {
                        err
                    }
                })
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for ReqwestTransport {
        async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse> {
            Self::send(&self.client, req, req.url.as_str(), None).await
        }

        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
        ) -> Result<HttpResponse> {
            self.send_pinned(req, resolutions, None).await
        }

        /// Streaming capped read (see [`Self::send`]).
        async fn execute_limited(
            &self,
            req: &HttpRequest,
            max_body_bytes: usize,
        ) -> Result<HttpResponse> {
            Self::send(&self.client, req, req.url.as_str(), Some(max_body_bytes)).await
        }

        async fn execute_pinned_limited(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
            max_body_bytes: usize,
        ) -> Result<HttpResponse> {
            self.send_pinned(req, resolutions, Some(max_body_bytes))
                .await
        }
    }
}

#[cfg(feature = "live-http")]
pub use live::ReqwestTransport;

#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Fake transport returning queued recorded-shape responses and
    /// capturing every request for assertions.
    pub struct FakeTransport {
        pub requests: Arc<Mutex<Vec<HttpRequest>>>,
        /// Pinned resolutions seen per pinned call, for assertions
        /// that callers pin guard-validated addresses.
        pub pinned: Arc<Mutex<Vec<PinnedResolutions>>>,
        responses: Mutex<std::collections::VecDeque<HttpResponse>>,
    }

    impl FakeTransport {
        pub fn new(responses: Vec<HttpResponse>) -> Self {
            Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                pinned: Arc::new(Mutex::new(Vec::new())),
                responses: Mutex::new(responses.into()),
            }
        }

        pub fn json_response(status: u16, value: serde_json::Value) -> HttpResponse {
            HttpResponse {
                status,
                headers: vec![("content-type".into(), "application/json".into())],
                body: serde_json::to_vec(&value).unwrap_or_default(),
            }
        }

        pub fn bytes_response(status: u16, body: Vec<u8>) -> HttpResponse {
            HttpResponse {
                status,
                headers: Vec::new(),
                body,
            }
        }

        pub fn captured(&self) -> Vec<HttpRequest> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeTransport {
        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            resolutions: PinnedResolutions,
        ) -> Result<HttpResponse> {
            self.pinned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(resolutions);
            self.execute(req).await
        }

        async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse> {
            self.requests
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(req.clone());
            let mut q = self.responses.lock().unwrap_or_else(|e| e.into_inner());
            q.pop_front().ok_or_else(|| MediaError::Transport {
                provider: "fake".into(),
                detail: "no queued response".into(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_url_validation() {
        assert_eq!(
            validate_base_url("https://api.example.com/v1/").unwrap(),
            "https://api.example.com/v1"
        );
        assert!(validate_base_url("http://127.0.0.1/x").is_ok());
        assert!(validate_base_url("ftp://example.com").is_err());
        assert!(validate_base_url("https://user:pass@example.com").is_err());
        assert!(validate_base_url("http://169.254.169.254/latest").is_err());
        assert!(validate_base_url("http://169.254.169.254:80/").is_err());
        assert!(validate_base_url("").is_err());
        assert_eq!(join_url("https://a/b/", "/c/d"), "https://a/b/c/d");
    }

    #[test]
    fn response_helpers_never_panic() {
        let r = HttpResponse {
            status: 500,
            headers: vec![("X-Test".into(), "v".into())],
            body: b"not json".to_vec(),
        };
        assert_eq!(r.header("x-test"), Some("v"));
        assert!(r.require_success("p").is_err());
        assert!(r.json("p").is_err());
        let ok = HttpResponse {
            status: 204,
            headers: vec![],
            body: vec![],
        };
        assert!(ok.require_success("p").is_ok());
    }

    #[tokio::test]
    async fn execute_limited_default_checks_buffered_length() {
        // Regression (H1c): the trait-default limited path must refuse
        // an oversized body and pass an at-cap body unchanged.
        let fake = std::sync::Arc::new(fake::FakeTransport::new(vec![
            fake::FakeTransport::bytes_response(200, vec![7u8; 11]),
            fake::FakeTransport::bytes_response(200, vec![7u8; 10]),
        ]));
        let req = HttpRequest {
            method: "GET".into(),
            url: "https://example.test/x".into(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let err = fake.execute_limited(&req, 10).await.unwrap_err();
        assert!(err.to_string().contains("exceeds 10 byte cap"), "{err}");
        let ok = fake.execute_limited(&req, 10).await.unwrap();
        assert_eq!(ok.body.len(), 10);
    }

    /// One-shot loopback HTTP/1.0 server (close-delimited body, no
    /// content-length) on `127.0.0.1:0`; returns the base URL.
    #[cfg(feature = "live-http")]
    fn one_shot_close_delimited_server(status_line: &str, body: Vec<u8>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        let status_line = status_line.to_string();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let head = format!("HTTP/1.0 {status_line}\r\nconnection: close\r\n\r\n");
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
            let _ = stream.flush();
        });
        format!("http://127.0.0.1:{port}/x")
    }

    /// Serializes the live-http tests in this module: the proxy
    /// regression test mutates process-global proxy env vars for its
    /// window, and a concurrent test building a proxy-honouring
    /// client inside that window would dial the dead proxy instead
    /// of its loopback server.
    #[cfg(feature = "live-http")]
    static LIVE_HTTP_TEST_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
        std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_execute_limited_streams_under_cap_and_refuses_over_cap() {
        // Regression (H1c): without a declared length the live
        // transport must stop accumulating at the cap instead of
        // buffering the whole body first.
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        use super::ReqwestTransport;
        let transport = ReqwestTransport::no_redirect();
        let url = one_shot_close_delimited_server("200 OK", vec![b'a'; 10]);
        let req = HttpRequest {
            method: "GET".into(),
            url: url.clone(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let ok = transport.execute_limited(&req, 10).await.unwrap();
        assert_eq!(ok.body, vec![b'a'; 10]);

        let url = one_shot_close_delimited_server("200 OK", vec![b'b'; 64]);
        let req = HttpRequest {
            method: "GET".into(),
            url,
            headers: vec![],
            body: HttpBody::Empty,
        };
        let err = transport.execute_limited(&req, 10).await.unwrap_err();
        assert!(err.to_string().contains("exceeds 10 byte cap"), "{err}");
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_default_transport_does_not_follow_redirects() {
        // Regression (H1a/H2b/d): `ReqwestTransport::new()` must
        // surface a 302 unfollowed (no second request to the target),
        // so callers revalidate hops / confine credentials themselves.
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        use super::ReqwestTransport;
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        let requests = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let counter = requests.clone();
        std::thread::spawn(move || {
            listener.set_nonblocking(false).ok();
            for _ in 0..2 {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                *counter.lock().unwrap() += 1;
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf);
                let response = format!(
                    "HTTP/1.1 302 Found\r\nlocation: http://127.0.0.1:{port}/stolen\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let req = HttpRequest {
            method: "GET".into(),
            url: format!("http://127.0.0.1:{port}/start"),
            headers: vec![("x-api-key".into(), "must-not-leak".into())],
            body: HttpBody::Empty,
        };
        let resp = ReqwestTransport::new()
            .execute_limited(&req, 1024)
            .await
            .unwrap();
        assert_eq!(resp.status, 302);
        // Give a (hypothetical) follow-up request a moment to land;
        // the listener would accept it as request 2.
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert_eq!(
            *requests.lock().unwrap(),
            1,
            "redirect must not be followed"
        );
    }

    #[tokio::test]
    async fn fake_pinned_defaults_to_execute_and_records_resolutions() {
        // The trait-default pinned path (fakes, unpinned transports)
        // must behave exactly like execute, and the fake must record
        // the resolutions callers pinned.
        let fake = fake::FakeTransport::new(vec![fake::FakeTransport::bytes_response(
            200,
            b"ok".to_vec(),
        )]);
        let req = HttpRequest {
            method: "GET".into(),
            url: "https://example.test/x".into(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let addr: SocketAddr = "93.184.216.34:443".parse().unwrap();
        let resp = fake
            .execute_pinned_limited(&req, vec![("example.test".to_string(), addr)], 100)
            .await
            .unwrap();
        assert_eq!(resp.body, b"ok");
        assert_eq!(
            fake.pinned.lock().unwrap().clone(),
            vec![vec![("example.test".to_string(), addr)]]
        );
        assert_eq!(fake.captured().len(), 1);
    }

    /// Transport implementing only `execute`: the trait-default
    /// pinned path must refuse non-empty pins instead of silently
    /// ignoring the caller's validated resolutions.
    struct ExecuteOnlyTransport;

    #[async_trait::async_trait]
    impl HttpTransport for ExecuteOnlyTransport {
        async fn execute(&self, _req: &HttpRequest) -> Result<HttpResponse> {
            Ok(HttpResponse {
                status: 200,
                headers: vec![],
                body: b"ok".to_vec(),
            })
        }
    }

    #[tokio::test]
    async fn default_execute_pinned_refuses_nonempty_pins_and_delegates_empty() {
        let transport = ExecuteOnlyTransport;
        let req = HttpRequest {
            method: "GET".into(),
            url: "https://example.test/x".into(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let addr: SocketAddr = "93.184.216.34:443".parse().unwrap();
        let err = transport
            .execute_pinned(&req, vec![("example.test".to_string(), addr)])
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("pinned execution refused"),
            "{err}"
        );
        // The limited default inherits the refusal via execute_pinned.
        let err = transport
            .execute_pinned_limited(&req, vec![("example.test".to_string(), addr)], 100)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("pinned execution refused"),
            "{err}"
        );
        // An empty pin set carries nothing to honour: delegate.
        let ok = transport.execute_pinned(&req, vec![]).await.unwrap();
        assert_eq!(ok.body, b"ok");
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_pinned_missing_or_empty_host_pin_refused() {
        // Regression (hexe R7): a pinned call whose URL host has no
        // caller-validated pin must be refused by name, never dialed
        // via a normal resolve. The refusal precedes any send, so no
        // socket is touched (the .test host would not resolve here).
        use super::ReqwestTransport;
        let transport = ReqwestTransport::new();
        let req = HttpRequest {
            method: "GET".into(),
            url: "http://other.example.test/x".into(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let addr: SocketAddr = "127.0.0.1:9".parse().unwrap();
        let err = transport
            .execute_pinned(&req, vec![("pinned.example.test".to_string(), addr)])
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("no caller-validated resolution for request host"),
            "{err}"
        );
        assert!(err.to_string().contains("other.example.test"), "{err}");
        // Hosts-present-but-empty is the same refusal, both flavours.
        let err = transport
            .execute_pinned_limited(&req, vec![], 1024)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("no caller-validated resolution"),
            "{err}"
        );
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_pinned_client_ignores_environment_proxy() {
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        // Regression (hexe R7): the pinned client's builder must
        // disable automatic proxies, or an environment proxy resolves
        // the host itself and every caller pin is defeated. The
        // proxy env points at a closed port below: if the pinned
        // client honoured it, the request would fail to connect
        // instead of reaching the pinned loopback server.
        use super::ReqwestTransport;
        let proxy_keys = [
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ];
        let saved: Vec<(String, Option<String>)> = proxy_keys
            .iter()
            .chain(["NO_PROXY", "no_proxy"].iter())
            .map(|k| (k.to_string(), std::env::var(k).ok()))
            .collect();
        // SAFETY: this test binary's live tests use loopback URLs
        // only (kept proxy-free via NO_PROXY below) and restore the
        // environment before any assertion can panic out of the
        // window; no other thread reads these variables unsafely.
        unsafe {
            for key in proxy_keys {
                std::env::set_var(key, "http://127.0.0.1:1");
            }
            // Loopback stays proxy-free for any concurrent test
            // client built inside this window; the pinned host is
            // deliberately not listed.
            std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
            std::env::set_var("no_proxy", "127.0.0.1,localhost");
        }
        let (port, captured) = one_shot_capture_server();
        let req = HttpRequest {
            method: "GET".into(),
            url: format!("http://pinned.example.test:{port}/x"),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let outcome = ReqwestTransport::new()
            .execute_pinned_limited(
                &req,
                vec![(
                    "pinned.example.test".to_string(),
                    SocketAddr::from(([127, 0, 0, 1], port)),
                )],
                1024,
            )
            .await;
        // SAFETY: same restored-environment window as the sets above.
        unsafe {
            for (key, value) in saved {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
        let resp = outcome.expect("pinned request must bypass the environment proxy");
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, b"ok");
        let _ = captured.recv_timeout(std::time::Duration::from_secs(5));
    }

    /// One-shot loopback server capturing the request head; returns
    /// (base port, captured-head receiver).
    #[cfg(feature = "live-http")]
    fn one_shot_capture_server() -> (u16, std::sync::mpsc::Receiver<String>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let _ = tx.send(String::from_utf8_lossy(&buf[..n]).into_owned());
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok");
            let _ = stream.flush();
        });
        (port, rx)
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_pinned_resolve_dials_pinned_addr_with_original_host() {
        // Regression (M4/W2-2): execute_pinned must dial the pinned
        // loopback address for a host name that does not resolve
        // publicly, while the Host header keeps the original name.
        // Before the pinning API the URL host was re-resolved by
        // reqwest (the check/connect gap).
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        use super::ReqwestTransport;
        let (port, captured) = one_shot_capture_server();
        let req = HttpRequest {
            method: "GET".into(),
            url: format!("http://pinned.example.test:{port}/x"),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let resp = ReqwestTransport::new()
            .execute_pinned_limited(
                &req,
                vec![(
                    "pinned.example.test".to_string(),
                    SocketAddr::from(([127, 0, 0, 1], port)),
                )],
                1024,
            )
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, b"ok");
        let head = captured
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("server saw a request");
        let host_line = head
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with("host:"))
            .expect("Host header present");
        assert!(
            host_line.contains("pinned.example.test"),
            "Host header must keep the original name: {host_line:?}"
        );
        assert!(
            !host_line.contains("127.0.0.1"),
            "Host header must not become the pinned IP: {host_line:?}"
        );
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_pinned_case_trailing_dot_and_idn_hosts_match_canonically() {
        // Regression (hexe R7 parse-once): coverage must parse the
        // URL the way reqwest does and canonicalize host and pin
        // keys identically (lowercase, trailing dots stripped), so
        // a trailing-dot or uppercase URL host still matches its
        // pin and dials the pinned loopback address instead of
        // missing the override and falling through to DNS.
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        use super::ReqwestTransport;
        for (url_host, pin_host) in [
            ("pinned.example.test.", "pinned.example.test"),
            ("pinned.example.test", "PINNED.example.test."),
            ("PINNED.EXAMPLE.TEST", "pinned.example.test"),
            ("xn--brcke-lva.invalid", "brücke.invalid"),
            ("brücke.invalid", "XN--BRCKE-LVA.INVALID."),
        ] {
            let (port, captured) = one_shot_capture_server();
            let req = HttpRequest {
                method: "GET".into(),
                url: format!("http://{url_host}:{port}/x"),
                headers: vec![],
                body: HttpBody::Empty,
            };
            let resp = ReqwestTransport::new()
                .execute_pinned_limited(
                    &req,
                    vec![(
                        pin_host.to_string(),
                        SocketAddr::from(([127, 0, 0, 1], port)),
                    )],
                    1024,
                )
                .await
                .unwrap_or_else(|e| {
                    panic!("canonical pin match must dial for url={url_host} pin={pin_host}: {e}")
                });
            assert_eq!(resp.status, 200, "url={url_host} pin={pin_host}");
            assert_eq!(resp.body, b"ok", "url={url_host} pin={pin_host}");
            let head = captured
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            let expected_host = reqwest::Url::parse(&req.url)
                .unwrap()
                .host_str()
                .unwrap()
                .to_owned();
            assert!(
                head.to_ascii_lowercase()
                    .contains(&format!("\r\nhost: {expected_host}:{port}\r\n"))
            );
        }
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_pinned_port_mismatch_refused_before_any_dial() {
        // Regression (hexe R7 parse-once): a pin whose address port
        // differs from the URL port reqwest will dial must be
        // refused by the pre-send check, before any socket is
        // touched. Without the check reqwest/hyper would dial the
        // URL port with the pin's IP regardless of the pinned port.
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        use super::ReqwestTransport;
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().expect("local addr").port();
        let hits = std::sync::Arc::new(std::sync::Mutex::new(0usize));
        let counter = hits.clone();
        std::thread::spawn(move || {
            listener.set_nonblocking(true).ok();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while std::time::Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        *counter.lock().unwrap() += 1;
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(1)));
                        let mut buf = [0u8; 1024];
                        let _ = stream.read(&mut buf);
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                        );
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        let wrong_port = port.wrapping_add(1).max(1);
        let req = HttpRequest {
            method: "GET".into(),
            url: format!("http://pinned.example.test:{port}/x"),
            headers: vec![],
            body: HttpBody::Empty,
        };
        let err = ReqwestTransport::new()
            .execute_pinned_limited(
                &req,
                vec![(
                    "pinned.example.test".to_string(),
                    SocketAddr::from(([127, 0, 0, 1], wrong_port)),
                )],
                1024,
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("pinned execution refused"),
            "{err}"
        );
        assert!(
            err.to_string().contains("does not match request URL port"),
            "{err}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert_eq!(
            *hits.lock().unwrap(),
            0,
            "port-mismatched pin must be refused before any dial"
        );
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_pinned_ip_literals_reject_a_different_pinned_address() {
        let transport = ReqwestTransport::new();
        for (host, addr) in [("127.0.0.1", "127.0.0.2:3000"), ("[::1]", "[::2]:3000")] {
            let request = HttpRequest {
                method: "GET".into(),
                url: format!("http://{host}:3000/x"),
                headers: vec![],
                body: HttpBody::Empty,
            };
            let error = transport
                .execute_pinned_limited(&request, vec![(host.into(), addr.parse().unwrap())], 1024)
                .await
                .expect_err("IP-literal mismatch must fail before dial");
            assert!(
                matches!(error, MediaError::Transport { detail, .. } if detail.starts_with("pinned execution refused:"))
            );
        }
    }

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_dns_failure_is_not_shadowed_by_connect_and_pin_miss_refuses() {
        struct FailingDns(std::io::ErrorKind);
        impl reqwest::dns::Resolve for FailingDns {
            fn resolve(&self, _name: reqwest::dns::Name) -> reqwest::dns::Resolving {
                let kind = self.0;
                Box::pin(async move { Err(std::io::Error::from(kind).into()) })
            }
        }
        let _live_guard = LIVE_HTTP_TEST_LOCK.lock().await;
        use super::ReqwestTransport;
        let req = HttpRequest {
            method: "GET".into(),
            url: "http://dns-fail.example.invalid/x".into(),
            headers: vec![],
            body: HttpBody::Empty,
        };
        for kind in [std::io::ErrorKind::NotFound, std::io::ErrorKind::TimedOut] {
            let dns_client = reqwest::Client::builder()
                .no_proxy()
                .dns_resolver(FailingDns(kind))
                .build()
                .expect("client");
            let error = ReqwestTransport::with_client(dns_client)
                .execute_limited(&req, 1024)
                .await
                .expect_err("dns failure surfaces");
            assert!(
                matches!(error, MediaError::Transport { detail, .. } if detail == "DNS resolution failed"),
                "classify {kind:?} as DNS"
            );
        }
        // Also test PinnedResolver miss via pinned_client:
        let (pinned_client, pin_refused) = ReqwestTransport::new()
            .pinned_client(&vec![(
                "other.example.test".to_owned(),
                SocketAddr::from(([127, 0, 0, 1], 1)),
            )])
            .expect("pinned client");
        let err = pinned_client
            .get("http://unpinned.example.invalid/x")
            .send()
            .await
            .expect_err("unpinned host must fail");
        assert!(
            pin_refused.load(std::sync::atomic::Ordering::Acquire),
            "pin miss must trip pin_refused"
        );
        assert!(err.is_dns(), "pin miss is a DNS error: {err}");
        assert_eq!(ReqwestTransport::error_kind(&err), "DNS resolution failed");
    }
}
