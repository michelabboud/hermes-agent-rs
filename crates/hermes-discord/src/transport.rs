//! REST transport seam plus the paced-send loop.
//!
//! Production sends go over reqwest to Discord's REST API
//! (`Bot <token>` auth). Tests inject a scripted fake implementing
//! [`RestTransport`], so pacing/retry logic runs against real code
//! paths with no network. Reqwest is used instead of twilight-http
//! because the 429/bucket handling must observe raw rate-limit
//! headers and bodies, which reqwest exposes directly while
//! twilight-http abstracts them behind its own error types.

use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use hermes_gateway::AdapterError;
use serde_json::Value;

use crate::pacing::{BucketPacer, RetryDecision, retry_decision};

/// Default Discord REST API base (API v10), matching the Python
/// standalone sender's `api_url` fallback.
pub const DEFAULT_API_BASE: &str = "https://discord.com/api/v10";

fn platform_error(message: impl Into<String>) -> AdapterError {
    AdapterError::Platform {
        platform: "discord".to_owned(),
        message: message.into(),
    }
}

/// Seconds since the Unix epoch as `f64` (bucket-clock domain is
/// internal; only differences matter).
pub fn now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Rate-limit headers observed on one REST response.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RateLimitHeaders {
    /// `X-RateLimit-Remaining`, when present.
    pub remaining: Option<String>,
    /// `X-RateLimit-Reset-After` (delta seconds), when present.
    pub reset_after: Option<String>,
    /// `Retry-After` (delta seconds), when present.
    pub retry_after: Option<String>,
}

/// One completed REST response: status, rate-limit headers, raw body.
#[derive(Debug, Clone)]
pub struct RestOutcome {
    /// HTTP status code.
    pub status: u16,
    /// Rate-limit headers (other headers are not retained).
    pub headers: RateLimitHeaders,
    /// Raw response body (callers cap what they surface).
    pub body: Vec<u8>,
}

/// One part of a multipart/form-data request.
#[derive(Debug, Clone, PartialEq)]
pub struct MultipartPart {
    /// Form field name (e.g. `"payload_json"`, `"files[0]"`).
    pub name: String,
    /// File name when this part is a file upload.
    pub file_name: Option<String>,
    /// MIME type for file parts.
    pub content_type: Option<String>,
    /// Raw part bytes (UTF-8 JSON for text parts).
    pub data: Vec<u8>,
}

/// Synchronous-shape REST seam: one JSON request in, one outcome out.
/// Implementors must never panic on server responses; transport-level
/// failures become [`AdapterError::Platform`].
#[async_trait]
pub trait RestTransport: Send + Sync {
    /// Perform `method path` with a JSON `body` (path is relative to
    /// the API base, e.g. `channels/123/messages`).
    async fn request(
        &self,
        method: &str,
        path: &str,
        body: &Value,
    ) -> Result<RestOutcome, AdapterError>;

    /// Perform `method path` as multipart/form-data (file uploads).
    /// Default: named platform refusal — JSON-only transports cannot
    /// upload attachments.
    async fn request_multipart(
        &self,
        method: &str,
        path: &str,
        _parts: &[MultipartPart],
    ) -> Result<RestOutcome, AdapterError> {
        Err(platform_error(format!(
            "multipart transport unsupported for {method} {path}"
        )))
    }
}

/// Production transport: reqwest with `Bot <token>` authorization.
#[derive(Debug)]
pub struct ReqwestTransport {
    client: reqwest::Client,
    token: String,
    base_url: String,
}

impl ReqwestTransport {
    /// Build a transport for `token` against Discord's API v10.
    pub fn new(token: impl Into<String>) -> Self {
        Self::with_base(token, DEFAULT_API_BASE)
    }

    /// Build a transport against a custom API base (tests/proxies).
    pub fn with_base(token: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            // A bare client build cannot fail meaningfully here; if it
            // ever does, requests will surface platform errors instead
            // of panicking at construction.
            client: reqwest::Client::new(),
            token: token.into(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
        }
    }

    fn redact(&self, text: &str) -> String {
        if self.token.is_empty() {
            return text.to_owned();
        }
        text.replace(&self.token, "[redacted]")
    }
}

#[async_trait]
impl RestTransport for ReqwestTransport {
    async fn request(
        &self,
        method: &str,
        path: &str,
        body: &Value,
    ) -> Result<RestOutcome, AdapterError> {
        let url = format!("{}/{path}", self.base_url);
        let builder = match method {
            "POST" => self.client.post(&url),
            "PUT" => self.client.put(&url),
            "PATCH" => self.client.patch(&url),
            "DELETE" => self.client.delete(&url),
            "GET" => self.client.get(&url),
            other => {
                return Err(platform_error(format!("unsupported REST method {other}")));
            }
        };
        let response = builder
            .header("Authorization", format!("Bot {}", self.token))
            .header("Content-Type", "application/json")
            .json(body)
            .send()
            .await
            .map_err(|e| {
                platform_error(self.redact(&format!("REST {method} {path} failed: {e}")))
            })?;
        let headers = RateLimitHeaders {
            remaining: header_value(response.headers(), "x-ratelimit-remaining"),
            reset_after: header_value(response.headers(), "x-ratelimit-reset-after"),
            retry_after: header_value(response.headers(), "retry-after"),
        };
        let status = response.status().as_u16();
        let bytes = response
            .bytes()
            .await
            .map_err(|e| platform_error(self.redact(&format!("reading REST body failed: {e}"))))?;
        Ok(RestOutcome {
            status,
            headers,
            body: bytes.to_vec(),
        })
    }

    async fn request_multipart(
        &self,
        method: &str,
        path: &str,
        parts: &[MultipartPart],
    ) -> Result<RestOutcome, AdapterError> {
        let url = format!("{}/{path}", self.base_url);
        let mut form = reqwest::multipart::Form::new();
        for part in parts {
            match &part.file_name {
                Some(file_name) => {
                    let file_part = reqwest::multipart::Part::bytes(part.data.clone())
                        .file_name(file_name.clone());
                    let file_part = match &part.content_type {
                        Some(content_type) => {
                            file_part.mime_str(content_type).unwrap_or_else(|_| {
                                reqwest::multipart::Part::bytes(part.data.clone())
                                    .file_name(file_name.clone())
                            })
                        }
                        None => file_part,
                    };
                    form = form.part(part.name.clone(), file_part);
                }
                None => {
                    form = form.text(
                        part.name.clone(),
                        String::from_utf8_lossy(&part.data).into_owned(),
                    );
                }
            }
        }
        let builder = match method {
            "POST" => self.client.post(&url),
            "PUT" => self.client.put(&url),
            "PATCH" => self.client.patch(&url),
            "DELETE" => self.client.delete(&url),
            "GET" => self.client.get(&url),
            other => {
                return Err(platform_error(format!("unsupported REST method {other}")));
            }
        };
        let response = builder
            .header("Authorization", format!("Bot {}", self.token))
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                platform_error(self.redact(&format!("REST {method} {path} failed: {e}")))
            })?;
        let headers = RateLimitHeaders {
            remaining: header_value(response.headers(), "x-ratelimit-remaining"),
            reset_after: header_value(response.headers(), "x-ratelimit-reset-after"),
            retry_after: header_value(response.headers(), "retry-after"),
        };
        let status = response.status().as_u16();
        let bytes = response
            .bytes()
            .await
            .map_err(|e| platform_error(self.redact(&format!("reading REST body failed: {e}"))))?;
        Ok(RestOutcome {
            status,
            headers,
            body: bytes.to_vec(),
        })
    }
}

fn header_value(headers: &reqwest::header::HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
}

/// POST/PUT with pacing: wait for the bucket, send, learn from the
/// rate-limit headers, and retry 429s within the shared budget
/// (Python `post_paced`: initial try + up to 5 retries). Non-429
/// outcomes (success or error) are returned for the caller to map;
/// transport failures propagate as [`AdapterError`].
pub async fn request_paced<T: RestTransport + ?Sized>(
    transport: &T,
    pacer: &Mutex<BucketPacer>,
    method: &str,
    path: &str,
    body: &Value,
) -> Result<RestOutcome, AdapterError> {
    let mut attempt: u32 = 0;
    loop {
        let wait = {
            let guard = pacer.lock().expect("pacer lock");
            guard.wait_seconds(path, now_seconds())
        };
        if wait > 0.0 {
            tokio::time::sleep(Duration::from_secs_f64(wait)).await;
        }
        let outcome = transport.request(method, path, body).await?;
        {
            let mut guard = pacer.lock().expect("pacer lock");
            guard.observe_headers(
                path,
                now_seconds(),
                outcome.headers.remaining.as_deref(),
                outcome.headers.reset_after.as_deref(),
            );
            guard.prune(now_seconds());
        }
        if outcome.status != 429 {
            return Ok(outcome);
        }
        match retry_decision(
            attempt,
            &outcome.body,
            outcome.headers.retry_after.as_deref(),
        ) {
            RetryDecision::Retry(delay) => {
                {
                    let mut guard = pacer.lock().expect("pacer lock");
                    guard.close_until(path, now_seconds(), delay.as_secs_f64());
                }
                if delay > Duration::ZERO {
                    tokio::time::sleep(delay).await;
                }
                attempt += 1;
            }
            RetryDecision::Exhausted => return Ok(outcome),
        }
    }
}

/// Multipart twin of [`request_paced`]: same bucket pacing and 429
/// budget, file-upload body instead of JSON.
pub async fn request_paced_multipart<T: RestTransport + ?Sized>(
    transport: &T,
    pacer: &Mutex<BucketPacer>,
    method: &str,
    path: &str,
    parts: &[MultipartPart],
) -> Result<RestOutcome, AdapterError> {
    let mut attempt: u32 = 0;
    loop {
        let wait = {
            let guard = pacer.lock().expect("pacer lock");
            guard.wait_seconds(path, now_seconds())
        };
        if wait > 0.0 {
            tokio::time::sleep(Duration::from_secs_f64(wait)).await;
        }
        let outcome = transport.request_multipart(method, path, parts).await?;
        {
            let mut guard = pacer.lock().expect("pacer lock");
            guard.observe_headers(
                path,
                now_seconds(),
                outcome.headers.remaining.as_deref(),
                outcome.headers.reset_after.as_deref(),
            );
            guard.prune(now_seconds());
        }
        if outcome.status != 429 {
            return Ok(outcome);
        }
        match retry_decision(
            attempt,
            &outcome.body,
            outcome.headers.retry_after.as_deref(),
        ) {
            RetryDecision::Retry(delay) => {
                {
                    let mut guard = pacer.lock().expect("pacer lock");
                    guard.close_until(path, now_seconds(), delay.as_secs_f64());
                }
                if delay > Duration::ZERO {
                    tokio::time::sleep(delay).await;
                }
                attempt += 1;
            }
            RetryDecision::Exhausted => return Ok(outcome),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex as StdMutex;

    /// Scripted transport: pops one canned outcome per request and
    /// records every call for assertions.
    struct FakeTransport {
        scripted: StdMutex<VecDeque<RestOutcome>>,
        calls: StdMutex<Vec<(String, String, Value)>>,
    }

    impl FakeTransport {
        fn new(outcomes: Vec<RestOutcome>) -> Self {
            Self {
                scripted: StdMutex::new(outcomes.into()),
                calls: StdMutex::new(Vec::new()),
            }
        }
        fn call_count(&self) -> usize {
            self.calls.lock().expect("lock").len()
        }
    }

    #[async_trait]
    impl RestTransport for FakeTransport {
        async fn request(
            &self,
            method: &str,
            path: &str,
            body: &Value,
        ) -> Result<RestOutcome, AdapterError> {
            self.calls.lock().expect("lock").push((
                method.to_owned(),
                path.to_owned(),
                body.clone(),
            ));
            self.scripted
                .lock()
                .expect("lock")
                .pop_front()
                .ok_or_else(|| {
                    AdapterError::Unavailable("fake transport script exhausted".to_owned())
                })
        }
    }

    fn outcome(status: u16, body: &[u8]) -> RestOutcome {
        RestOutcome {
            status,
            headers: RateLimitHeaders::default(),
            body: body.to_vec(),
        }
    }

    #[tokio::test]
    async fn paced_request_passes_through_success() {
        let transport = FakeTransport::new(vec![outcome(200, br#"{"id":"1"}"#)]);
        let pacer = Mutex::new(BucketPacer::new());
        let result = request_paced(
            &transport,
            &pacer,
            "POST",
            "channels/1/messages",
            &json!({"content":"hi"}),
        )
        .await
        .expect("ok");
        assert_eq!(result.status, 200);
        assert_eq!(transport.call_count(), 1);
    }

    #[tokio::test]
    async fn paced_request_retries_429_with_zero_wait_then_succeeds() {
        let mut rate_limited = outcome(429, br#"{"retry_after":0}"#);
        rate_limited.headers.retry_after = Some("0".to_owned());
        let transport = FakeTransport::new(vec![rate_limited, outcome(200, br#"{"id":"2"}"#)]);
        let pacer = Mutex::new(BucketPacer::new());
        let result = request_paced(
            &transport,
            &pacer,
            "POST",
            "channels/1/messages",
            &json!({"content":"hi"}),
        )
        .await
        .expect("ok");
        assert_eq!(result.status, 200);
        assert_eq!(transport.call_count(), 2);
    }

    #[tokio::test]
    async fn paced_request_exhausts_budget_and_returns_last_429() {
        let outcomes: Vec<RestOutcome> = (0..10)
            .map(|_| outcome(429, br#"{"retry_after":0}"#))
            .collect();
        let transport = FakeTransport::new(outcomes);
        let pacer = Mutex::new(BucketPacer::new());
        let result = request_paced(
            &transport,
            &pacer,
            "POST",
            "channels/1/messages",
            &json!({"content":"hi"}),
        )
        .await
        .expect("ok");
        assert_eq!(result.status, 429);
        // 1 initial attempt + MAX_RATE_LIMIT_RETRIES retries.
        assert_eq!(transport.call_count(), 6);
    }

    #[tokio::test]
    async fn paced_request_does_not_retry_other_errors() {
        let transport = FakeTransport::new(vec![outcome(500, b"boom"), outcome(200, b"{}")]);
        let pacer = Mutex::new(BucketPacer::new());
        let result = request_paced(
            &transport,
            &pacer,
            "POST",
            "channels/1/messages",
            &json!({"content":"hi"}),
        )
        .await
        .expect("ok");
        assert_eq!(result.status, 500);
        assert_eq!(transport.call_count(), 1);
    }
}
