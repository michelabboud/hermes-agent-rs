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
#[async_trait::async_trait]
pub trait HttpTransport: Send + Sync {
    /// Execute one request and return the normalized response.
    async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse>;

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
        /// credentials.
        pub fn with_client(client: reqwest::Client) -> Self {
            Self { client }
        }

        /// Error text for a reqwest failure: kind/status only, never
        /// the raw error display (which embeds the request URL and
        /// could leak userinfo stored in a configured base URL).
        fn error_kind(e: &reqwest::Error) -> String {
            if e.is_timeout() {
                "request timed out".to_string()
            } else if e.is_redirect() {
                "redirect refused".to_string()
            } else if let Some(status) = e.status() {
                format!("HTTP {}", status.as_u16())
            } else if e.is_connect() {
                "connection failed".to_string()
            } else if e.is_dns() {
                "DNS resolution failed".to_string()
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

        fn request_builder(&self, req: &HttpRequest) -> Result<reqwest::RequestBuilder> {
            let provider = "http";
            let mut builder = match req.method.as_str() {
                "GET" => self.client.get(&req.url),
                "POST" => self.client.post(&req.url),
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
    }

    #[async_trait::async_trait]
    impl HttpTransport for ReqwestTransport {
        async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse> {
            let provider = "http";
            let builder = self.request_builder(req)?;
            let resp = builder.send().await.map_err(|e| MediaError::Transport {
                provider: provider.into(),
                detail: Self::error_kind(&e),
            })?;
            let status = resp.status().as_u16();
            let headers: Vec<(String, String)> = resp
                .headers()
                .iter()
                .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
                .collect();
            let body = resp.bytes().await.map_err(|e| MediaError::Transport {
                provider: provider.into(),
                detail: Self::error_kind(&e),
            })?;
            Ok(HttpResponse {
                status,
                headers,
                body: body.to_vec(),
            })
        }

        /// Streaming capped read: a declared `content-length` over the
        /// cap is refused before the body is read, and otherwise
        /// chunks are accumulated only while they fit — reading stops
        /// the moment the cap is exceeded, so a hostile or broken
        /// endpoint cannot make this transport buffer unboundedly
        /// before the caller checks the length.
        ///
        /// Residual: the cap counts the bytes reqwest hands to the
        /// chunk loop. With this crate's default features reqwest
        /// does not transparently decode gzip/brotli, so wire bytes
        /// are what counts; a caller-supplied client built with a
        /// decoding feature counts decoded bytes instead. Either way
        /// retained memory is bounded by the cap, but decompression
        /// CPU before the cap trips is not separately bounded.
        async fn execute_limited(
            &self,
            req: &HttpRequest,
            max_body_bytes: usize,
        ) -> Result<HttpResponse> {
            let provider = "http";
            let builder = self.request_builder(req)?;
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
            if let Some(declared) = resp.content_length()
                && declared > max_body_bytes as u64
            {
                return Err(Self::cap_error(max_body_bytes));
            }
            let mut body: Vec<u8> = Vec::new();
            loop {
                let chunk = resp.chunk().await.map_err(|e| MediaError::Transport {
                    provider: provider.into(),
                    detail: Self::error_kind(&e),
                })?;
                let Some(chunk) = chunk else { break };
                if body.len() + chunk.len() > max_body_bytes {
                    return Err(Self::cap_error(max_body_bytes));
                }
                body.extend_from_slice(&chunk);
            }
            Ok(HttpResponse {
                status,
                headers,
                body,
            })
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
        responses: Mutex<std::collections::VecDeque<HttpResponse>>,
    }

    impl FakeTransport {
        pub fn new(responses: Vec<HttpResponse>) -> Self {
            Self {
                requests: Arc::new(Mutex::new(Vec::new())),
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

    #[cfg(feature = "live-http")]
    #[tokio::test]
    async fn live_execute_limited_streams_under_cap_and_refuses_over_cap() {
        // Regression (H1c): without a declared length the live
        // transport must stop accumulating at the cap instead of
        // buffering the whole body first.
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
}
