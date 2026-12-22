//! Bounded streaming HTTP input (newline-framed lines).
//!
//! Ports the Python `SignalAdapter._sse_listener` and
//! `NtfyAdapter._consume_stream` streaming loops to a reusable
//! transport primitive: one GET whose response body is consumed
//! line by line instead of buffered whole. Reconnect policy stays
//! with the platform worker; this module owns framing, bounds,
//! timeouts, and refusal of redirects and non-success bodies.
//!
//! [`open`] never follows a redirect and returns the HTTP status
//! via [`Lines::status`] before any body byte is read, so a caller
//! can refuse a non-success response without consuming it. Calling
//! [`Lines::next`] on a non-success response is an error and reads
//! nothing. Dropping a [`Lines`] drops the response and its socket.

use super::{HttpRequest, TransportError, reqwest_error_kind};
use std::time::Duration;

/// One streaming HTTP response being consumed as newline frames.
pub struct Lines {
    response: reqwest::Response,
    status: u16,
    idle: Duration,
    max_line: usize,
    /// Current incomplete line. Invariant: never longer than
    /// `max_line`; a line over the cap is refused before the
    /// segment that would cross it is appended.
    partial: Vec<u8>,
    /// A trailing `\r` seen at the end of the available bytes but
    /// not yet appended: it is stripped if the next byte is `\n`,
    /// is ordinary content otherwise, and is dropped at EOF. It is
    /// kept out of `partial` so a line exactly at the cap followed
    /// by CRLF stays within the cap invariant.
    pending_cr: bool,
    /// Unconsumed remainder of the most recently read chunk.
    carry: Vec<u8>,
    carry_pos: usize,
    eof: bool,
    done: bool,
    failed: Option<String>,
}

impl Lines {
    /// HTTP status of the streaming response, available before
    /// any body byte is consumed.
    pub fn status(&self) -> u16 {
        self.status
    }

    /// Next newline-terminated line without its terminator,
    /// stripping one trailing `\r`. The final EOF-terminated line
    /// (no trailing newline) is returned once, then `None`
    /// forever. A line over the cap, an idle timeout, a transport
    /// failure, or a non-success status is a terminal
    /// [`TransportError::Network`] with a sanitized category;
    /// after any error every later call repeats that error.
    pub async fn next(&mut self) -> Result<Option<Vec<u8>>, TransportError> {
        if let Some(message) = &self.failed {
            return Err(TransportError::Network(message.clone()));
        }
        if !(200..300).contains(&self.status) {
            return Err(TransportError::Network(format!(
                "streaming response HTTP {}",
                self.status
            )));
        }
        if self.done {
            return Ok(None);
        }
        loop {
            if self.carry_pos < self.carry.len() {
                let start = self.carry_pos;
                if let Some(rel) = self.carry[start..].iter().position(|byte| *byte == b'\n') {
                    let lf = start + rel;
                    let seg_len = lf - start;
                    let ends_cr = seg_len > 0 && self.carry[lf - 1] == b'\r';
                    let core_len = seg_len - usize::from(ends_cr);
                    let added = core_len + usize::from(self.pending_cr && seg_len > 0);
                    if self.partial.len() + added > self.max_line {
                        return Err(self.too_large());
                    }
                    if self.pending_cr && seg_len > 0 {
                        self.partial.push(b'\r');
                    }
                    let core_end = lf - usize::from(ends_cr);
                    self.partial.extend_from_slice(&self.carry[start..core_end]);
                    self.pending_cr = false;
                    self.carry_pos = lf + 1;
                    if self.carry_pos == self.carry.len() {
                        self.carry.clear();
                        self.carry_pos = 0;
                    }
                    return Ok(Some(std::mem::take(&mut self.partial)));
                }
                // No terminator in the buffered bytes: the whole
                // remainder extends the current line. Refuse a
                // segment that would cross the cap before
                // appending any of it.
                let seg_len = self.carry.len() - start;
                let ends_cr = self.carry[self.carry.len() - 1] == b'\r';
                let core_len = seg_len - usize::from(ends_cr);
                let added = core_len + usize::from(self.pending_cr);
                if self.partial.len() + added > self.max_line {
                    return Err(self.too_large());
                }
                if self.pending_cr {
                    self.partial.push(b'\r');
                }
                let core_end = self.carry.len() - usize::from(ends_cr);
                self.partial.extend_from_slice(&self.carry[start..core_end]);
                self.pending_cr = ends_cr;
                self.carry.clear();
                self.carry_pos = 0;
                continue;
            }
            if self.eof {
                if self.partial.is_empty() && !self.pending_cr {
                    self.done = true;
                    return Ok(None);
                }
                self.done = true;
                // A pending CR at EOF is a truncated CRLF: drop it.
                self.pending_cr = false;
                return Ok(Some(std::mem::take(&mut self.partial)));
            }
            let chunk = match tokio::time::timeout(self.idle, self.response.chunk()).await {
                Err(_) => {
                    self.failed = Some("timeout".to_owned());
                    return Err(TransportError::Network("timeout".to_owned()));
                }
                Ok(Err(err)) => {
                    let kind = reqwest_error_kind(&err);
                    self.failed = Some(kind.to_owned());
                    return Err(TransportError::Network(kind.to_owned()));
                }
                Ok(Ok(Some(bytes))) => bytes,
                Ok(Ok(None)) => {
                    self.eof = true;
                    continue;
                }
            };
            if chunk.is_empty() {
                continue;
            }
            self.carry = chunk.to_vec();
            self.carry_pos = 0;
        }
    }

    fn too_large(&mut self) -> TransportError {
        self.failed = Some("streaming line too large".to_owned());
        TransportError::Network("streaming line too large".to_owned())
    }
}

/// Open a GET-only streaming request and return its response as
/// bounded [`Lines`].
///
/// Builds a no-redirect client with a 10 s connect timeout, no
/// total timeout, and no environment proxy; `idle` bounds each
/// individual body read. Request bodies, pinned dial addresses,
/// non-GET methods, invalid headers, and URLs failing
/// [`trusted_stream_url`] are refused before any dial. A redirect
/// surfaces as [`TransportError::Redirect`] and is never followed.
/// Any other status, including errors, returns `Ok` lines carrying
/// that status; the caller checks [`Lines::status`] before calling
/// [`Lines::next`].
pub async fn open(
    request: HttpRequest,
    idle: Duration,
    max_line: usize,
) -> Result<Lines, TransportError> {
    fn refused(detail: &str) -> TransportError {
        TransportError::Network(format!("streaming request refused: {detail}"))
    }
    if !request.method.eq_ignore_ascii_case("GET") {
        return Err(refused("method not allowed"));
    }
    if !request.body.is_empty() {
        return Err(refused("body not allowed"));
    }
    if !request.connect_addrs.is_empty() {
        return Err(refused("pinned address not allowed"));
    }
    let url = trusted_stream_url(&request.url).map_err(|_| refused("untrusted url"))?;
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
        .map_err(|_| TransportError::Network("transport failure".to_owned()))?;
    use reqwest::header::{HeaderName, HeaderValue};
    let mut builder = client.get(url);
    for (name, value) in &request.headers {
        let name =
            HeaderName::from_bytes(name.as_bytes()).map_err(|_| refused("invalid header"))?;
        let value = HeaderValue::from_str(value).map_err(|_| refused("invalid header"))?;
        builder = builder.header(name, value);
    }
    // No total timeout: a stream may stay open indefinitely. The
    // connect timeout above and the per-read idle timeout in
    // `Lines::next` are the only bounds.
    let response = builder
        .send()
        .await
        .map_err(|err| TransportError::Network(reqwest_error_kind(&err).to_owned()))?;
    let status = response.status().as_u16();
    if response.status().is_redirection() {
        return Err(TransportError::Redirect(status));
    }
    Ok(Lines {
        response,
        status,
        idle,
        max_line,
        partial: Vec::new(),
        pending_cr: false,
        carry: Vec::new(),
        carry_pos: 0,
        eof: false,
        done: false,
        failed: None,
    })
}

/// Validate a configured stream URL: HTTPS anywhere, or cleartext
/// HTTP only on a literal loopback IP (`127.0.0.0/8` or `::1`).
/// Userinfo and fragments are refused; a base path and a query are
/// allowed. The refusal text is a fixed category and never echoes
/// the raw URL, which may carry credentials. Callers must build
/// provider paths and queries on the returned [`reqwest::Url`]
/// through its APIs, and must never take the origin from an event
/// body.
pub fn trusted_stream_url(raw: &str) -> Result<reqwest::Url, &'static str> {
    if raw.is_empty()
        || raw
            .bytes()
            .any(|byte| byte <= b' ' || byte == 0x7f || byte == b'\\')
    {
        return Err("invalid stream url");
    }
    let url = reqwest::Url::parse(raw).map_err(|_| "invalid stream url")?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err("stream url must not contain credentials");
    }
    if url.fragment().is_some() {
        return Err("stream url must not contain a fragment");
    }
    if url.port() == Some(0) {
        return Err("invalid stream url");
    }
    let host = url.host_str().ok_or("invalid stream url")?;
    if host.is_empty() {
        return Err("invalid stream url");
    }
    match url.scheme() {
        "https" => Ok(url),
        "http" if is_literal_loopback(host) => Ok(url),
        _ => Err("stream url must use https or literal loopback http"),
    }
}

impl std::fmt::Debug for Lines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Status and lengths only: the response URL may carry
        // credentials or a token-bearing path, and buffered bytes
        // are peer-controlled stream content.
        f.debug_struct("Lines")
            .field("status", &self.status)
            .field("partial_len", &self.partial.len())
            .field("eof", &self.eof)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

fn is_literal_loopback(host: &str) -> bool {
    host.trim_matches(['[', ']'])
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{HttpRequest, TransportError};
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    async fn read_head(stream: &mut tokio::net::TcpStream) -> Vec<u8> {
        let mut head = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match stream.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => {
                    head.extend_from_slice(&buf[..n]);
                    if head.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        head
    }

    async fn write_piece(stream: &mut tokio::net::TcpStream, piece: &[u8]) {
        stream.write_all(piece).await.expect("write piece");
        stream.flush().await.expect("flush piece");
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    const HEAD_200: &str =
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n";

    #[tokio::test]
    async fn stream_splits_chunks_and_stops_at_limit() {
        // Newline, CRLF and a UTF-8 character split across writes, a
        // blank line, and a final EOF-terminated line with no newline.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let _ = read_head(&mut stream).await;
            let _ = stream.write_all(HEAD_200.as_bytes()).await;
            for piece in [
                b"h\xc3".as_slice(),
                b"\xa9llo\r",
                b"\nsec",
                b"ond\r\n",
                b"\r\nthi",
                b"rd\ntail",
            ] {
                write_piece(&mut stream, piece).await;
            }
            let _ = stream.shutdown().await;
        });
        let mut lines = open(
            HttpRequest::new("GET", format!("http://127.0.0.1:{port}/stream")),
            Duration::from_secs(5),
            64,
        )
        .await
        .expect("open stream");
        assert_eq!(lines.status(), 200);
        assert_eq!(
            lines.next().await.expect("line 1"),
            Some("héllo".as_bytes().to_vec())
        );
        assert_eq!(
            lines.next().await.expect("line 2"),
            Some(b"second".to_vec())
        );
        assert_eq!(
            lines.next().await.expect("blank line"),
            Some(Vec::<u8>::new())
        );
        assert_eq!(lines.next().await.expect("line 4"), Some(b"third".to_vec()));
        assert_eq!(
            lines.next().await.expect("eof line"),
            Some(b"tail".to_vec())
        );
        assert_eq!(lines.next().await.expect("eof once"), None);
        assert_eq!(lines.next().await.expect("eof stays none"), None);

        // Oversize line: typed error, and the partial buffer must
        // never have grown past the cap while it was detected.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let _ = read_head(&mut stream).await;
            let _ = stream.write_all(HEAD_200.as_bytes()).await;
            write_piece(&mut stream, b"1234").await;
            write_piece(&mut stream, b"56789\nmore\n").await;
            let _ = stream.shutdown().await;
        });
        let mut lines = open(
            HttpRequest::new("GET", format!("http://127.0.0.1:{port}/stream")),
            Duration::from_secs(5),
            8,
        )
        .await
        .expect("open stream");
        let err = lines
            .next()
            .await
            .expect_err("oversize line must be refused");
        match err {
            TransportError::Network(message) => {
                assert!(message.contains("too large"), "{message}");
            }
            other => panic!("expected typed oversize network error, got {other:?}"),
        }
        assert!(
            lines.partial.len() <= 8,
            "partial buffer grew past cap: {} bytes",
            lines.partial.len()
        );

        // Redirect: typed refusal, and the redirect target socket
        // must never receive a request.
        let target = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind target");
        let target_port = target.local_addr().expect("addr").port();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = hits.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = target.accept().await else {
                    return;
                };
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = read_head(&mut stream).await;
                let _ = stream.write_all(HEAD_200.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let _ = read_head(&mut stream).await;
            let resp = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        });
        let err = open(
            HttpRequest::new("GET", format!("http://127.0.0.1:{port}/stream")),
            Duration::from_secs(5),
            64,
        )
        .await
        .expect_err("redirect must be refused, not followed");
        match err {
            TransportError::Redirect(status) => assert_eq!(status, 302),
            other => panic!("expected typed Redirect error, got {other:?}"),
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            hits.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the redirect target must never be requested"
        );
    }

    #[tokio::test]
    async fn non_success_status_returned_before_body_is_consumed() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let _ = read_head(&mut stream).await;
            let body = b"secret-error-body";
            let head = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes()).await;
            let _ = stream.write_all(body).await;
            let _ = stream.shutdown().await;
        });
        let mut lines = open(
            HttpRequest::new("GET", format!("http://127.0.0.1:{port}/stream")),
            Duration::from_secs(5),
            64,
        )
        .await
        .expect("open returns lines carrying the status");
        assert_eq!(lines.status(), 500);
        let err = lines
            .next()
            .await
            .expect_err("non-success body must not be read as lines");
        match err {
            TransportError::Network(message) => {
                assert!(message.contains("500"), "{message}");
                assert!(!message.contains("secret"), "{message}");
            }
            other => panic!("expected sanitized network error, got {other:?}"),
        }
        assert_eq!(lines.status(), 500);
    }

    #[tokio::test]
    async fn dropping_lines_closes_the_socket() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let server = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return false;
            };
            let _ = read_head(&mut stream).await;
            if stream.write_all(HEAD_200.as_bytes()).await.is_err() {
                return false;
            }
            if stream.write_all(b"hello\n").await.is_err() {
                return false;
            }
            let _ = stream.flush().await;
            // The client must close when Lines is dropped: our
            // next read then returns EOF instead of hanging.
            let mut buf = [0u8; 1024];
            loop {
                match stream.read(&mut buf).await {
                    Ok(0) => return true,
                    Ok(_) => continue,
                    Err(_) => return false,
                }
            }
        });
        let mut lines = open(
            HttpRequest::new("GET", format!("http://127.0.0.1:{port}/stream")),
            Duration::from_secs(5),
            64,
        )
        .await
        .expect("open stream");
        assert_eq!(lines.next().await.expect("line"), Some(b"hello".to_vec()));
        drop(lines);
        let closed = tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .expect("server observes close promptly")
            .expect("server task");
        assert!(closed, "server must observe EOF when Lines is dropped");
    }

    #[tokio::test]
    async fn idle_read_times_out() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let _ = read_head(&mut stream).await;
            let _ = stream.write_all(HEAD_200.as_bytes()).await;
            let _ = stream.write_all(b"first\n").await;
            let _ = stream.flush().await;
            tokio::time::sleep(Duration::from_millis(600)).await;
            let _ = stream.write_all(b"second\n").await;
            let _ = stream.shutdown().await;
        });
        let mut lines = open(
            HttpRequest::new("GET", format!("http://127.0.0.1:{port}/stream")),
            Duration::from_millis(150),
            64,
        )
        .await
        .expect("open stream");
        assert_eq!(
            lines.next().await.expect("first line"),
            Some(b"first".to_vec())
        );
        let err = lines
            .next()
            .await
            .expect_err("stalled read must hit the idle timeout");
        match err {
            TransportError::Network(message) => {
                assert_eq!(message, "timeout", "{message}");
            }
            other => panic!("expected timeout network error, got {other:?}"),
        }
    }

    #[test]
    fn trusted_stream_url_accepts_https_and_literal_loopback_http() {
        let url = trusted_stream_url("https://example.com/base").expect("https with base path");
        assert_eq!(url.scheme(), "https");
        assert_eq!(url.host_str(), Some("example.com"));
        assert_eq!(url.path(), "/base");

        let url = trusted_stream_url("https://example.com:8443/a/b?x=1")
            .expect("https with port path and query");
        assert_eq!(url.port(), Some(8443));
        assert_eq!(url.path(), "/a/b");
        assert_eq!(url.query(), Some("x=1"));

        for raw in [
            "http://127.0.0.1:8080/sidecar",
            "http://127.0.0.2/stream",
            "http://[::1]:9000/stream",
        ] {
            let url = trusted_stream_url(raw).expect(raw);
            assert_eq!(url.scheme(), "http", "{raw}");
        }

        for raw in [
            "http://example.com/stream",
            "http://localhost:8080/stream",
            "http://0.0.0.0/stream",
            "ftp://127.0.0.1/stream",
            "https://user@example.com/stream",
            "https://user:pass@example.com/stream",
            "https://:pass@example.com/stream",
            "https://example.com/stream#frag",
            "https://example.com/stream#",
            "not a url",
            "",
            "https://",
        ] {
            assert!(
                trusted_stream_url(raw).is_err(),
                "must reject {raw:?}: {:?}",
                trusted_stream_url(raw)
            );
        }
    }

    #[tokio::test]
    async fn open_refuses_body_pinned_addr_and_non_get() {
        let url = "http://127.0.0.1:9/stream";
        let cases = [
            HttpRequest::new("POST", url),
            HttpRequest::new("GET", url).text_body("text/plain", b"payload"),
            HttpRequest::new("GET", url).pinned(vec!["127.0.0.1:9".parse().expect("addr")]),
        ];
        for request in cases {
            let err = open(request, Duration::from_secs(5), 64)
                .await
                .expect_err("must be refused before any dial");
            match err {
                TransportError::Network(message) => {
                    assert!(message.contains("refused"), "{message}");
                }
                other => panic!("expected refusal network error, got {other:?}"),
            }
        }
    }
}
