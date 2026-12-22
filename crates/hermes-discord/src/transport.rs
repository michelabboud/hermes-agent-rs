//! REST transport seam plus the paced-send loop.
//!
//! Production sends go over reqwest to Discord's REST API
//! (`Bot <token>` auth). Tests inject a scripted fake implementing
//! [`RestTransport`], so pacing/retry logic runs against real code
//! paths with no network. Reqwest is used instead of twilight-http
//! because the 429/bucket handling must observe raw rate-limit
//! headers and bodies, which reqwest exposes directly while
//! twilight-http abstracts them behind its own error types.

use std::fmt;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use hermes_gateway::AdapterError;
use serde_json::Value;

use crate::pacing::{BucketPacer, RetryDecision, retry_decision};

/// Default Discord REST API base (API v10), matching the Python
/// standalone sender's `api_url` fallback.
pub const DEFAULT_API_BASE: &str = "https://discord.com/api/v10";

/// Total time allowed for one REST exchange, connect through body
/// (Python `_discord_request` default).
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
/// Largest success (2xx) body read into memory, in bytes.
const MAX_RESPONSE_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Largest error (non-2xx) body read into memory, in bytes.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

const RESPONSE_OVERFLOW: &str = "Discord API response body exceeded 4194304 bytes.";
const ERROR_OVERFLOW: &str = "Discord API error body exceeded 65536 bytes.";
const REDIRECT_REFUSED: &str = "Discord API redirect refused.";
const CLIENT_UNAVAILABLE: &str = "Discord API HTTP client could not be initialized.";
const INVALID_AUTHORIZATION: &str =
    "Discord bot token contains characters not allowed in an HTTP header.";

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
        _path: &str,
        _parts: &[MultipartPart],
    ) -> Result<RestOutcome, AdapterError> {
        // The path stays out of the message: webhook and interaction
        // routes carry a token segment.
        Err(platform_error(format!(
            "multipart transport unsupported for {method}"
        )))
    }
}

/// Encode `pairs` as an `application/x-www-form-urlencoded` query
/// string, without a leading `?`. Names and values are escaped, so
/// neither can add a parameter or leave the query.
pub fn encode_query(pairs: &[(&str, &str)]) -> String {
    let mut url = reqwest::Url::parse(DEFAULT_API_BASE).expect("constant API base parses");
    url.query_pairs_mut().extend_pairs(pairs);
    url.query().unwrap_or_default().to_owned()
}

/// Build the HTTP client. Redirects are never followed: every request
/// carries the bot token, and a 3xx could replay it to another origin.
fn build_client(timeout: Duration) -> Result<reqwest::Client, &'static str> {
    reqwest::Client::builder()
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|_| CLIENT_UNAVAILABLE)
}

/// Fixed description of a reqwest failure. The error itself is never
/// interpolated: its `Display` embeds the request URL, which may carry
/// proxy credentials or a token-bearing path segment.
fn transport_failure(error: &reqwest::Error) -> AdapterError {
    platform_error(if error.is_timeout() {
        "Discord API request timed out."
    } else if error.is_builder() {
        "Discord API request could not be built."
    } else if error.is_connect() {
        "Discord API connection failed."
    } else if error.is_body() || error.is_decode() {
        "Discord API response body could not be read."
    } else {
        "Discord API request failed."
    })
}

/// Read a response body of at most `limit` bytes, failing with
/// `overflow` once the announced or the received size passes it. The
/// received count is checked too because a chunked response announces
/// no size.
async fn read_bounded_body(
    response: &mut reqwest::Response,
    limit: usize,
    overflow: &'static str,
) -> Result<Vec<u8>, AdapterError> {
    if response
        .content_length()
        .is_some_and(|announced| announced > limit as u64)
    {
        return Err(platform_error(overflow));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| transport_failure(&error))?
    {
        if chunk.len() > limit - body.len() {
            return Err(platform_error(overflow));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Production transport: reqwest with `Bot <token>` authorization.
pub struct ReqwestTransport {
    /// The client, or the fixed reason it could not be built; every
    /// request then fails with that reason.
    client: Result<reqwest::Client, &'static str>,
    token: String,
    base_url: String,
}

/// Omits the token, and the base URL because a proxy base may embed
/// credentials.
impl fmt::Debug for ReqwestTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReqwestTransport")
            .field("client_ready", &self.client.is_ok())
            .finish_non_exhaustive()
    }
}

impl ReqwestTransport {
    /// Build a transport for `token` against Discord's API v10.
    pub fn new(token: impl Into<String>) -> Self {
        Self::with_base(token, DEFAULT_API_BASE)
    }

    /// Build a transport against a custom API base (tests/proxies).
    pub fn with_base(token: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            client: build_client(REQUEST_TIMEOUT),
            token: token.into(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
        }
    }

    /// Start an authorized request for `method path`.
    fn builder(&self, method: &str, path: &str) -> Result<reqwest::RequestBuilder, AdapterError> {
        let method = match method {
            "POST" => reqwest::Method::POST,
            "PUT" => reqwest::Method::PUT,
            "PATCH" => reqwest::Method::PATCH,
            "DELETE" => reqwest::Method::DELETE,
            "GET" => reqwest::Method::GET,
            other => {
                return Err(platform_error(format!("unsupported REST method {other}")));
            }
        };
        let client = self
            .client
            .as_ref()
            .map_err(|reason| platform_error(*reason))?;
        let mut authorization =
            reqwest::header::HeaderValue::from_str(&format!("Bot {}", self.token))
                .map_err(|_| platform_error(INVALID_AUTHORIZATION))?;
        authorization.set_sensitive(true);
        Ok(client
            .request(method, format!("{}/{path}", self.base_url))
            .header(reqwest::header::AUTHORIZATION, authorization))
    }
}

/// Send a prepared request and collect its bounded outcome.
async fn execute(builder: reqwest::RequestBuilder) -> Result<RestOutcome, AdapterError> {
    let mut response = builder
        .send()
        .await
        .map_err(|error| transport_failure(&error))?;
    let status = response.status();
    if status.is_redirection() {
        return Err(platform_error(REDIRECT_REFUSED));
    }
    let headers = RateLimitHeaders {
        remaining: header_value(response.headers(), "x-ratelimit-remaining"),
        reset_after: header_value(response.headers(), "x-ratelimit-reset-after"),
        retry_after: header_value(response.headers(), "retry-after"),
    };
    let (limit, overflow) = if status.is_success() {
        (MAX_RESPONSE_BODY_BYTES, RESPONSE_OVERFLOW)
    } else {
        (MAX_ERROR_BODY_BYTES, ERROR_OVERFLOW)
    };
    let body = read_bounded_body(&mut response, limit, overflow).await?;
    Ok(RestOutcome {
        status: status.as_u16(),
        headers,
        body,
    })
}

#[async_trait]
impl RestTransport for ReqwestTransport {
    /// A null `body` on GET or DELETE sends no request body at all.
    async fn request(
        &self,
        method: &str,
        path: &str,
        body: &Value,
    ) -> Result<RestOutcome, AdapterError> {
        let builder = self.builder(method, path)?;
        let bodyless = body.is_null() && matches!(method, "GET" | "DELETE");
        execute(if bodyless {
            builder
        } else {
            builder.json(body)
        })
        .await
    }

    async fn request_multipart(
        &self,
        method: &str,
        path: &str,
        parts: &[MultipartPart],
    ) -> Result<RestOutcome, AdapterError> {
        let builder = self.builder(method, path)?;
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
        execute(builder.multipart(form)).await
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
    use crate::payload::parse_snowflake;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex as StdMutex};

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

    const FAKE_TOKEN: &str = "fake-bot-token";

    /// Loopback HTTP/1.1 fixture on a real socket: answers one canned
    /// raw response per connection and records each raw request.
    struct Fixture {
        base: String,
        requests: Arc<StdMutex<Vec<String>>>,
    }

    impl Fixture {
        fn serve(responses: Vec<Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let base = format!("http://{}", listener.local_addr().expect("addr"));
            let requests = Arc::new(StdMutex::new(Vec::new()));
            let seen = Arc::clone(&requests);
            std::thread::spawn(move || {
                for response in responses {
                    let (mut stream, _) = listener.accept().expect("accept");
                    let request = read_http_request(&mut stream);
                    seen.lock().expect("lock").push(request);
                    // A client that refuses the body closes early, so a
                    // failed write is an expected outcome here.
                    let _ = stream.write_all(&response);
                }
            });
            Self { base, requests }
        }

        fn hits(&self) -> usize {
            self.requests.lock().expect("lock").len()
        }

        fn transport(&self) -> ReqwestTransport {
            ReqwestTransport::with_base(FAKE_TOKEN, &self.base)
        }
    }

    /// Read one request: head, then `Content-Length` bytes, or up to
    /// the last chunk of a chunked body.
    fn read_http_request(stream: &mut TcpStream) -> String {
        let mut raw = Vec::new();
        let mut buffer = [0u8; 4096];
        loop {
            let text = String::from_utf8_lossy(&raw).into_owned();
            if let Some((head, body)) = text.split_once("\r\n\r\n") {
                let head = head.to_ascii_lowercase();
                let expected = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .map_or(0, |v| v.trim().parse::<usize>().expect("length"));
                let chunked = head.contains("transfer-encoding: chunked");
                if (chunked && body.ends_with("0\r\n\r\n")) || (!chunked && body.len() >= expected)
                {
                    return text;
                }
            }
            let count = stream.read(&mut buffer).expect("read request");
            assert!(count > 0, "client closed before completing its request");
            raw.extend_from_slice(&buffer[..count]);
        }
    }

    fn http_response(status: &str, headers: &str, body: &[u8]) -> Vec<u8> {
        let mut raw =
            format!("HTTP/1.1 {status}\r\nConnection: close\r\n{headers}\r\n").into_bytes();
        raw.extend_from_slice(body);
        raw
    }

    /// Chunked response carrying `size` body bytes and no length header.
    fn chunked_response(status: &str, size: usize) -> Vec<u8> {
        let mut body = Vec::with_capacity(size + 1024);
        let mut left = size;
        while left > 0 {
            let chunk = left.min(16 * 1024);
            body.extend_from_slice(format!("{chunk:x}\r\n").as_bytes());
            body.resize(body.len() + chunk, b'x');
            body.extend_from_slice(b"\r\n");
            left -= chunk;
        }
        body.extend_from_slice(b"0\r\n\r\n");
        http_response(status, "Transfer-Encoding: chunked\r\n", &body)
    }

    fn platform_message(error: AdapterError) -> String {
        match error {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "discord");
                message
            }
            other => panic!("expected a platform error, got {other:?}"),
        }
    }

    fn upload_part() -> MultipartPart {
        MultipartPart {
            name: "files[0]".to_owned(),
            file_name: Some("a.txt".to_owned()),
            content_type: Some("text/plain".to_owned()),
            data: b"hello".to_vec(),
        }
    }

    #[tokio::test]
    async fn discord_rest_body_cap_and_redirect() {
        const SUCCESS_CAP: usize = 4_194_304;
        const ERROR_CAP: usize = 65_536;
        const SUCCESS_OVERFLOW: &str = "Discord API response body exceeded 4194304 bytes.";
        const ERROR_OVERFLOW: &str = "Discord API error body exceeded 65536 bytes.";

        // Overflow is refused whether the size is only discovered while
        // reading chunks or is announced up front (headers, no body).
        let announced = |status: &str, size: usize| {
            http_response(status, &format!("Content-Length: {size}\r\n"), b"")
        };
        for (response, expected) in [
            (
                chunked_response("200 OK", SUCCESS_CAP + 1),
                SUCCESS_OVERFLOW,
            ),
            (announced("200 OK", SUCCESS_CAP + 1), SUCCESS_OVERFLOW),
            (
                chunked_response("403 Forbidden", ERROR_CAP + 1),
                ERROR_OVERFLOW,
            ),
            (announced("403 Forbidden", ERROR_CAP + 1), ERROR_OVERFLOW),
        ] {
            let fixture = Fixture::serve(vec![response.clone(), response]);
            let transport = fixture.transport();
            let json_error = transport
                .request("GET", "users/@me", &Value::Null)
                .await
                .map(|outcome| outcome.status)
                .expect_err("JSON overflow");
            assert_eq!(platform_message(json_error), expected);
            let multipart_error = transport
                .request_multipart("POST", "channels/1/messages", &[upload_part()])
                .await
                .map(|outcome| outcome.status)
                .expect_err("multipart overflow");
            assert_eq!(platform_message(multipart_error), expected);
        }

        // A body of exactly the cap is still delivered whole.
        for (status, code, size) in [
            ("200 OK", 200, SUCCESS_CAP),
            ("403 Forbidden", 403, ERROR_CAP),
        ] {
            let fixture = Fixture::serve(vec![chunked_response(status, size)]);
            let outcome = fixture
                .transport()
                .request("GET", "users/@me", &Value::Null)
                .await
                .expect("body at the cap");
            assert_eq!((outcome.status, outcome.body.len()), (code, size));
        }

        // Redirects fail and the target never sees a connection.
        let target = Fixture::serve(vec![
            http_response("200 OK", "Content-Length: 2\r\n", b"{}");
            10
        ]);
        for status in [
            "301 Moved Permanently",
            "302 Found",
            "303 See Other",
            "307 Temporary Redirect",
            "308 Permanent Redirect",
        ] {
            let redirect = http_response(
                status,
                &format!("Location: {}/stolen\r\nContent-Length: 0\r\n", target.base),
                b"",
            );
            let origin = Fixture::serve(vec![redirect.clone(), redirect]);
            let transport = origin.transport();
            let json_error = transport
                .request("POST", "channels/1/messages", &json!({"content": "hi"}))
                .await
                .map(|outcome| outcome.status)
                .expect_err("JSON redirect");
            let multipart_error = transport
                .request_multipart("POST", "channels/1/messages", &[upload_part()])
                .await
                .map(|outcome| outcome.status)
                .expect_err("multipart redirect");
            for error in [json_error, multipart_error] {
                assert_eq!(platform_message(error), "Discord API redirect refused.");
            }
            assert_eq!(origin.hits(), 2);
        }
        assert_eq!(target.hits(), 0, "redirect target must never be contacted");

        // 204 is a success with an empty body.
        let fixture = Fixture::serve(vec![http_response("204 No Content", "", b"")]);
        let outcome = fixture
            .transport()
            .request("DELETE", "channels/1/messages/2", &Value::Null)
            .await
            .expect("204");
        assert_eq!(outcome.status, 204);
        assert!(outcome.body.is_empty());
    }

    #[test]
    fn discord_zero_snowflake_is_rejected() {
        for raw in [
            "0",
            "00000000000000000000",
            "",
            " ",
            " 42",
            "42\n",
            "+42",
            "-42",
            "4 2",
            "0x2a",
            "１２３",
            "18446744073709551616",
            "000000000000000000042",
        ] {
            match parse_snowflake(raw, "chat_id") {
                Err(AdapterError::Malformed { platform, detail }) => {
                    assert_eq!(platform, "discord");
                    assert_eq!(detail, "chat_id is not a valid Discord snowflake");
                }
                other => panic!("{raw:?} must be refused, got {other:?}"),
            }
        }
        assert_eq!(parse_snowflake("1", "id").expect("min"), 1);
        assert_eq!(
            parse_snowflake("18446744073709551615", "id").expect("max"),
            u64::MAX
        );
    }

    #[tokio::test]
    async fn discord_transport_failures_carry_no_url_or_credential() {
        const SECRETS: [&str; 4] = [FAKE_TOKEN, "proxy-pass", "hook-token", "127.0.0.1"];
        const PATH: &str = "webhooks/1/hook-token";
        // Port 1 is outside the ephemeral range, so no parallel fixture
        // can be listening on it.
        let refused = "http://user:proxy-pass@127.0.0.1:1";
        let truncated = Fixture::serve(vec![http_response(
            "200 OK",
            "Content-Length: 10\r\n",
            b"short",
        )]);
        let mut no_client = ReqwestTransport::with_base(FAKE_TOKEN, refused);
        no_client.client = Err(CLIENT_UNAVAILABLE);
        for (transport, expected) in [
            (
                ReqwestTransport::with_base(FAKE_TOKEN, refused),
                "Discord API connection failed.",
            ),
            (
                ReqwestTransport::with_base(FAKE_TOKEN, "not a url proxy-pass"),
                "Discord API request could not be built.",
            ),
            (
                truncated.transport(),
                "Discord API response body could not be read.",
            ),
            (no_client, CLIENT_UNAVAILABLE),
            (
                ReqwestTransport::with_base(format!("{FAKE_TOKEN}\n"), refused),
                INVALID_AUTHORIZATION,
            ),
        ] {
            let debug = format!("{transport:?}");
            let message = platform_message(
                transport
                    .request("POST", PATH, &json!({}))
                    .await
                    .expect_err("transport failure"),
            );
            assert_eq!(message, expected);
            for secret in SECRETS {
                assert!(!message.contains(secret), "{message}");
                assert!(!debug.contains(secret), "{debug}");
            }
        }
    }

    #[tokio::test]
    async fn discord_client_timeout_covers_a_stalled_response() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        // Nothing accepts: the kernel completes the handshake and the
        // request then waits for a response that never comes.
        let mut transport = ReqwestTransport::with_base(FAKE_TOKEN, base);
        transport.client = build_client(Duration::from_millis(100));
        let error = transport
            .request("GET", "users/@me", &Value::Null)
            .await
            .expect_err("stalled response");
        assert_eq!(platform_message(error), "Discord API request timed out.");
    }

    #[tokio::test]
    async fn discord_null_get_and_delete_send_no_json_body() {
        let ok = http_response("200 OK", "Content-Length: 2\r\n", b"{}");
        let fixture = Fixture::serve(vec![ok; 4]);
        let transport = fixture.transport();
        for (method, body) in [
            ("GET", Value::Null),
            ("DELETE", Value::Null),
            ("DELETE", json!({"a": 1})),
            ("POST", json!({"a": 1})),
        ] {
            transport
                .request(method, "channels/1", &body)
                .await
                .expect("ok");
        }
        let requests = fixture.requests.lock().expect("lock").clone();
        for request in &requests {
            let head = request.to_ascii_lowercase();
            assert!(head.contains("authorization: bot fake-bot-token\r\n"));
        }
        for request in &requests[..2] {
            assert!(request.ends_with("\r\n\r\n"), "{request}");
            assert!(!request.to_ascii_lowercase().contains("content-type"));
        }
        for request in &requests[2..] {
            assert!(request.ends_with("\r\n\r\n{\"a\":1}"), "{request}");
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains("content-type: application/json\r\n")
            );
        }
    }

    #[tokio::test]
    async fn discord_real_transport_keeps_rate_limit_headers_and_429_retry() {
        let limited = http_response(
            "429 Too Many Requests",
            "Retry-After: 0\r\nX-RateLimit-Remaining: 0\r\n\
             X-RateLimit-Reset-After: 0\r\nContent-Length: 2\r\n",
            b"{}",
        );
        let ok = http_response("200 OK", "Content-Length: 2\r\n", b"{}");
        let direct = Fixture::serve(vec![limited.clone()]);
        let outcome = direct
            .transport()
            .request("GET", "channels/1", &Value::Null)
            .await
            .expect("429 is an outcome");
        assert_eq!(outcome.status, 429);
        assert_eq!(
            outcome.headers,
            RateLimitHeaders {
                remaining: Some("0".to_owned()),
                reset_after: Some("0".to_owned()),
                retry_after: Some("0".to_owned()),
            }
        );

        let retried = Fixture::serve(vec![limited, ok]);
        let pacer = Mutex::new(BucketPacer::new());
        let outcome = request_paced(
            &retried.transport(),
            &pacer,
            "GET",
            "channels/1",
            &Value::Null,
        )
        .await
        .expect("retried");
        assert_eq!((outcome.status, retried.hits()), (200, 2));
    }

    #[test]
    fn encode_query_escapes_names_and_values() {
        assert_eq!(encode_query(&[]), "");
        assert_eq!(
            encode_query(&[("query", "a&b=c #é"), ("limit", "5")]),
            "query=a%26b%3Dc+%23%C3%A9&limit=5"
        );
    }
}
