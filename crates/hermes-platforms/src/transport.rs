//! Injected async HTTP transport seam shared by every HTTP platform.
//!
//! Adapters never construct a concrete HTTP client themselves; they are
//! given an [`HttpTransport`] at construction. The default production
//! implementation is [`ReqwestTransport`]; tests inject [`FakeTransport`]
//! so no network is touched. Base URLs always come from adapter config
//! (itself seeded from environment variables by the caller) — this crate
//! never hardcodes a port number.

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
}

impl HttpRequest {
    /// Bodyless request with the given method and URL.
    pub fn new(method: &str, url: impl Into<String>) -> Self {
        Self {
            method: method.to_owned(),
            url: url.into(),
            headers: Vec::new(),
            body: Vec::new(),
        }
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
}

/// The async HTTP seam every HTTP adapter sends through.
#[async_trait::async_trait]
pub trait HttpTransport: Send + Sync {
    /// Execute one request and return the raw response.
    async fn request(&self, req: HttpRequest) -> Result<HttpResponse, TransportError>;
}

/// Production transport backed by a shared `reqwest::Client`.
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    /// Build with default timeouts (30s total per request).
    pub fn new() -> Result<Self, TransportError> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| TransportError::Network(e.to_string()))?;
        Ok(Self { client })
    }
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
            .map_err(|e| TransportError::Network(format!("bad method: {e}")))?;
        let mut builder = self.client.request(method, &req.url);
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
            .map_err(|e| TransportError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        let body = resp
            .bytes()
            .await
            .map_err(|e| TransportError::Network(e.to_string()))?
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

/// Map a transport failure to the frozen adapter error type.
pub fn transport_error(platform: &str, err: &TransportError) -> AdapterError {
    AdapterError::Platform {
        platform: platform.to_owned(),
        message: err.to_string(),
    }
}

/// Error body excerpt length used in provider error messages (mirrors the
/// Python adapters' 200-char truncation).
pub const ERROR_BODY_LIMIT: usize = 200;

/// Return the response unchanged when it is not an HTTP error; otherwise
/// produce a [`AdapterError::Platform`] carrying a truncated body excerpt.
pub fn ensure_success(platform: &str, resp: HttpResponse) -> Result<HttpResponse, AdapterError> {
    if resp.status >= 400 {
        let body = resp.text_lossy();
        let excerpt: String = body.chars().take(ERROR_BODY_LIMIT).collect();
        return Err(AdapterError::Platform {
            platform: platform.to_owned(),
            message: format!("HTTP {}: {}", resp.status, excerpt),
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
}
