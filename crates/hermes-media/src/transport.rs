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
#[async_trait::async_trait]
pub trait HttpTransport: Send + Sync {
    /// Execute one request and return the normalized response.
    async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse>;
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
        /// Build with a default client (rustls, no proxy env surprise beyond reqwest defaults).
        pub fn new() -> Self {
            Self {
                client: reqwest::Client::new(),
            }
        }

        /// Build around an existing client (custom TLS/timeout by the integrator).
        pub fn with_client(client: reqwest::Client) -> Self {
            Self { client }
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for ReqwestTransport {
        async fn execute(&self, req: &HttpRequest) -> Result<HttpResponse> {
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
                                        detail: format!("multipart part: {e}"),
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
            let resp = builder.send().await.map_err(|e| MediaError::Transport {
                provider: provider.into(),
                detail: e.to_string(),
            })?;
            let status = resp.status().as_u16();
            let headers: Vec<(String, String)> = resp
                .headers()
                .iter()
                .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
                .collect();
            let body = resp.bytes().await.map_err(|e| MediaError::Transport {
                provider: provider.into(),
                detail: e.to_string(),
            })?;
            Ok(HttpResponse {
                status,
                headers,
                body: body.to_vec(),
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
}
