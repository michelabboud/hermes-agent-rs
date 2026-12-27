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

/// Callback passed to [`HttpTransport::send_proved_pair`] that validates
/// the response to request #1 (the proof request) and builds request #2
/// (the authenticated follow-up) to send on the exact same open socket.
pub type FollowupBuilder =
    Box<dyn FnOnce(HttpResponse) -> Result<HttpRequest, AdapterError> + Send>;

/// Failure from [`HttpTransport::send_proved_pair`].
#[derive(Debug)]
pub enum PairedRequestError {
    /// Transport failed before a complete proof response was received.
    ProofTransport(TransportError),
    /// The caller's proof verifier rejected the proof response; no
    /// follow-up request was built or sent.
    VerifierRejected(AdapterError),
    /// Transport failed after the proof response was received (for
    /// example, the peer closed the connection or replied with
    /// `Connection: close`, or the follow-up exchange failed). Callers
    /// must fail closed without re-dialing.
    FollowupTransport(TransportError),
}

/// The async HTTP seam every HTTP adapter sends through.
#[async_trait::async_trait]
pub trait HttpTransport: Send + Sync {
    /// Execute one request and return the raw response.
    async fn request(&self, req: HttpRequest) -> Result<HttpResponse, TransportError>;

    /// Execute a proof request (`proof_req`), pass its response to
    /// `build_followup`, and if that returns `Ok(followup_req)`, send
    /// `followup_req` on the **exact same open connection** with zero
    /// reconnect.
    ///
    /// Implementations must opt in to this contract. The default fails
    /// closed without issuing a request or invoking `build_followup`;
    /// two ordinary [`Self::request`] calls cannot promise connection
    /// identity. [`ReqwestTransport`] uses one HTTP/1.1 socket, while
    /// [`FakeTransport`] explicitly simulates the pair for adapter tests.
    async fn send_proved_pair(
        &self,
        _proof_req: HttpRequest,
        _build_followup: FollowupBuilder,
    ) -> Result<HttpResponse, PairedRequestError> {
        Err(PairedRequestError::ProofTransport(TransportError::Network(
            "transport does not support connection-bound request pairs".to_owned(),
        )))
    }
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

const PAIRED_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_INTERIM_RESPONSES: usize = 4;

enum PinnedStream {
    Plain(tokio::net::TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<tokio::net::TcpStream>>),
}

impl tokio::io::AsyncRead for PinnedStream {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_read(cx, buf),
            Self::Tls(s) => std::pin::Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl tokio::io::AsyncWrite for PinnedStream {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_write(cx, buf),
            Self::Tls(s) => std::pin::Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_flush(cx),
            Self::Tls(s) => std::pin::Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match self.get_mut() {
            Self::Plain(s) => std::pin::Pin::new(s).poll_shutdown(cx),
            Self::Tls(s) => std::pin::Pin::new(s).poll_shutdown(cx),
        }
    }
}

impl PinnedStream {
    /// Non-blocking check that the underlying socket has not already
    /// received FIN/RST (or unsolicited trailing plaintext bytes)
    /// between request #1's response and request #2's transmission.
    async fn check_peer_alive_before_followup(
        &self,
        buffered_unread: usize,
    ) -> Result<(), TransportError> {
        if buffered_unread > 0 {
            return Err(TransportError::Network(
                "unexpected trailing bytes after proof".to_owned(),
            ));
        }
        let (tcp, is_tls) = match self {
            Self::Plain(tcp) => (tcp, false),
            Self::Tls(tls) => (tls.get_ref().0, true),
        };
        let peeked = std::future::poll_fn(|cx| {
            let mut byte = [0u8; 1];
            let mut buf = tokio::io::ReadBuf::new(&mut byte);
            match tcp.poll_peek(cx, &mut buf) {
                std::task::Poll::Pending => std::task::Poll::Ready(None),
                std::task::Poll::Ready(res) => std::task::Poll::Ready(Some(res)),
            }
        })
        .await;
        match peeked {
            None => Ok(()),
            Some(Ok(0)) | Some(Err(_)) => Err(TransportError::Network(
                "connection closed after proof".to_owned(),
            )),
            Some(Ok(_)) if is_tls => Ok(()),
            Some(Ok(_)) => Err(TransportError::Network(
                "unexpected trailing bytes after proof".to_owned(),
            )),
        }
    }
}

fn paired_tls_connector() -> Result<&'static tokio_rustls::TlsConnector, TransportError> {
    use std::sync::{Arc, OnceLock};
    use tokio_rustls::rustls::{self, ClientConfig, RootCertStore};
    static CONNECTOR: OnceLock<Result<tokio_rustls::TlsConnector, ()>> = OnceLock::new();
    CONNECTOR
        .get_or_init(|| {
            let mut roots = RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let mut config = ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .map_err(|_| ())?
            .with_root_certificates(roots)
            .with_no_client_auth();
            config.alpn_protocols = vec![b"http/1.1".to_vec()];
            Ok(tokio_rustls::TlsConnector::from(Arc::new(config)))
        })
        .as_ref()
        .map_err(|()| TransportError::Network("tls configuration failure".to_owned()))
}

fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn serialize_http1_request(
    req: &HttpRequest,
    parsed_url: &reqwest::Url,
    connection_header: &str,
) -> Result<Vec<u8>, TransportError> {
    if req.method.is_empty() || !req.method.bytes().all(is_http_tchar) {
        return Err(TransportError::Network("bad method".to_owned()));
    }
    let mut target = parsed_url.path().to_owned();
    if target.is_empty() {
        target.push('/');
    }
    if let Some(query) = parsed_url.query() {
        target.push('?');
        target.push_str(query);
    }
    if target.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(TransportError::Network("request failure".to_owned()));
    }
    let raw_host = parsed_url
        .host_str()
        .ok_or_else(|| TransportError::Network("pinned execution refused: no host".to_owned()))?;
    let host_header = match parsed_url.port() {
        Some(port) => format!("{raw_host}:{port}"),
        None => raw_host.to_owned(),
    };
    if host_header.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(TransportError::Network("request failure".to_owned()));
    }

    let mut wire = Vec::with_capacity(256 + req.body.len());
    wire.extend_from_slice(req.method.as_bytes());
    wire.push(b' ');
    wire.extend_from_slice(target.as_bytes());
    wire.extend_from_slice(b" HTTP/1.1\r\nHost: ");
    wire.extend_from_slice(host_header.as_bytes());
    wire.extend_from_slice(b"\r\nConnection: ");
    wire.extend_from_slice(connection_header.as_bytes());
    wire.extend_from_slice(b"\r\n");

    let needs_content_length =
        !req.body.is_empty() || matches!(req.method.as_str(), "POST" | "PUT" | "PATCH");
    if needs_content_length {
        wire.extend_from_slice(b"Content-Length: ");
        wire.extend_from_slice(req.body.len().to_string().as_bytes());
        wire.extend_from_slice(b"\r\n");
    }

    for (name, value) in &req.headers {
        if name.is_empty() || !name.bytes().all(is_http_tchar) {
            return Err(TransportError::Network("request failure".to_owned()));
        }
        if value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return Err(TransportError::Network("request failure".to_owned()));
        }
        if name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("connection")
            || name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding")
        {
            continue;
        }
        wire.extend_from_slice(name.as_bytes());
        wire.extend_from_slice(b": ");
        wire.extend_from_slice(value.as_bytes());
        wire.extend_from_slice(b"\r\n");
    }

    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(&req.body);
    Ok(wire)
}

struct ParsedHttp1Response {
    response: HttpResponse,
    can_keep_alive: bool,
}

async fn read_crlf_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    total_header_bytes: &mut usize,
) -> Result<String, TransportError> {
    use tokio::io::AsyncBufReadExt as _;
    let mut line = Vec::new();
    loop {
        let buf = reader
            .fill_buf()
            .await
            .map_err(|_| TransportError::Network("connection closed".to_owned()))?;
        if buf.is_empty() {
            return Err(TransportError::Network("connection closed".to_owned()));
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            *total_header_bytes = total_header_bytes
                .checked_add(take)
                .ok_or_else(|| TransportError::Network("response too large".to_owned()))?;
            if *total_header_bytes > MAX_HTTP_HEADER_BYTES {
                return Err(TransportError::Network("response too large".to_owned()));
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            break;
        }
        let len = buf.len();
        *total_header_bytes = total_header_bytes
            .checked_add(len)
            .ok_or_else(|| TransportError::Network("response too large".to_owned()))?;
        if *total_header_bytes > MAX_HTTP_HEADER_BYTES {
            return Err(TransportError::Network("response too large".to_owned()));
        }
        line.extend_from_slice(buf);
        reader.consume(len);
    }
    if !line.ends_with(b"\r\n") {
        return Err(TransportError::Network(
            "malformed http response".to_owned(),
        ));
    }
    line.truncate(line.len() - 2);
    String::from_utf8(line)
        .map_err(|_| TransportError::Network("malformed http response".to_owned()))
}

async fn read_exact_into_bounded<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    expected: usize,
) -> Result<(), TransportError> {
    use tokio::io::AsyncReadExt as _;
    let mut remaining = expected;
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let to_read = remaining.min(scratch.len());
        let n = reader
            .read(&mut scratch[..to_read])
            .await
            .map_err(|_| TransportError::Network("connection closed".to_owned()))?;
        if n == 0 {
            return Err(TransportError::Network("connection closed".to_owned()));
        }
        out.extend_from_slice(&scratch[..n]);
        remaining -= n;
    }
    Ok(())
}

async fn read_to_eof_bounded<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Vec<u8>, TransportError> {
    use tokio::io::AsyncReadExt as _;
    let mut body = Vec::new();
    let mut scratch = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut scratch)
            .await
            .map_err(|_| TransportError::Network("connection closed".to_owned()))?;
        if n == 0 {
            break;
        }
        let new_len = body
            .len()
            .checked_add(n)
            .ok_or_else(|| TransportError::Network("response too large".to_owned()))?;
        if new_len > MAX_HTTP_BODY_BYTES {
            return Err(TransportError::Network("response too large".to_owned()));
        }
        body.extend_from_slice(&scratch[..n]);
    }
    Ok(body)
}

async fn read_chunked_body<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Vec<u8>, TransportError> {
    use tokio::io::AsyncReadExt as _;
    let mut body = Vec::new();
    let mut meta_bytes = 0usize;
    loop {
        let size_line = read_crlf_line(reader, &mut meta_bytes).await?;
        let size_hex = size_line
            .split(';')
            .next()
            .unwrap_or("")
            .trim_matches([' ', '\t']);
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        }
        let chunk_size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| TransportError::Network("response too large".to_owned()))?;
        if chunk_size == 0 {
            let mut trailer_count = 0usize;
            loop {
                let trailer = read_crlf_line(reader, &mut meta_bytes).await?;
                if trailer.is_empty() {
                    break;
                }
                trailer_count += 1;
                if trailer_count > MAX_HTTP_HEADERS {
                    return Err(TransportError::Network("response too large".to_owned()));
                }
            }
            break;
        }
        let new_len = body
            .len()
            .checked_add(chunk_size)
            .ok_or_else(|| TransportError::Network("response too large".to_owned()))?;
        if new_len > MAX_HTTP_BODY_BYTES {
            return Err(TransportError::Network("response too large".to_owned()));
        }
        read_exact_into_bounded(reader, &mut body, chunk_size).await?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .await
            .map_err(|_| TransportError::Network("connection closed".to_owned()))?;
        if crlf != *b"\r\n" {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        }
    }
    Ok(body)
}

async fn read_http1_response<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    is_head_request: bool,
) -> Result<ParsedHttp1Response, TransportError> {
    let mut total_header_bytes = 0usize;
    for _ in 0..=MAX_INTERIM_RESPONSES {
        let status_line = read_crlf_line(reader, &mut total_header_bytes).await?;
        let (is_http_1_1, rest) = if let Some(r) = status_line.strip_prefix("HTTP/1.1 ") {
            (true, r)
        } else if let Some(r) = status_line.strip_prefix("HTTP/1.0 ") {
            (false, r)
        } else {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        };
        if rest.len() < 3 || !rest.as_bytes()[..3].iter().all(|b| b.is_ascii_digit()) {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        }
        if rest.len() > 3 && rest.as_bytes()[3] != b' ' {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        }
        let status: u16 = rest[..3]
            .parse()
            .map_err(|_| TransportError::Network("malformed http response".to_owned()))?;
        if !(100..=599).contains(&status) {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        }

        let mut header_count = 0usize;
        let mut connection_close = false;
        let mut connection_keep_alive = false;
        let mut content_length: Option<usize> = None;
        let mut transfer_encoding_chunked = false;
        let mut saw_transfer_encoding = false;

        loop {
            let line = read_crlf_line(reader, &mut total_header_bytes).await?;
            if line.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_HTTP_HEADERS {
                return Err(TransportError::Network("response too large".to_owned()));
            }
            if line.starts_with(' ') || line.starts_with('\t') {
                return Err(TransportError::Network(
                    "malformed http response".to_owned(),
                ));
            }
            let Some((raw_name, raw_val)) = line.split_once(':') else {
                return Err(TransportError::Network(
                    "malformed http response".to_owned(),
                ));
            };
            if raw_name.is_empty() || !raw_name.bytes().all(is_http_tchar) {
                return Err(TransportError::Network(
                    "malformed http response".to_owned(),
                ));
            }
            let val = raw_val.trim_matches([' ', '\t']);

            if raw_name.eq_ignore_ascii_case("connection") {
                for token in val.split(',') {
                    let tok = token.trim_matches([' ', '\t']);
                    if tok.eq_ignore_ascii_case("close") {
                        connection_close = true;
                    } else if tok.eq_ignore_ascii_case("keep-alive") {
                        connection_keep_alive = true;
                    }
                }
            } else if raw_name.eq_ignore_ascii_case("content-length") {
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(TransportError::Network(
                        "malformed http response".to_owned(),
                    ));
                }
                let parsed: usize = val
                    .parse()
                    .map_err(|_| TransportError::Network("response too large".to_owned()))?;
                if parsed > MAX_HTTP_BODY_BYTES {
                    return Err(TransportError::Network("response too large".to_owned()));
                }
                if let Some(prev) = content_length
                    && prev != parsed
                {
                    return Err(TransportError::Network(
                        "malformed http response".to_owned(),
                    ));
                }
                content_length = Some(parsed);
            } else if raw_name.eq_ignore_ascii_case("transfer-encoding") {
                if saw_transfer_encoding {
                    return Err(TransportError::Network(
                        "malformed http response".to_owned(),
                    ));
                }
                saw_transfer_encoding = true;
                let codings: Vec<&str> = val
                    .split(',')
                    .map(|s| s.trim_matches([' ', '\t']))
                    .filter(|s| !s.is_empty())
                    .collect();
                if codings.len() == 1 && codings[0].eq_ignore_ascii_case("chunked") {
                    transfer_encoding_chunked = true;
                } else {
                    return Err(TransportError::Network(
                        "malformed http response".to_owned(),
                    ));
                }
            }
        }

        if (100..200).contains(&status) {
            if status == 101 {
                return Err(TransportError::Network(
                    "malformed http response".to_owned(),
                ));
            }
            continue;
        }
        if (300..400).contains(&status) {
            return Err(TransportError::Redirect(status));
        }
        if saw_transfer_encoding && content_length.is_some() {
            return Err(TransportError::Network(
                "malformed http response".to_owned(),
            ));
        }

        let bodyless = is_head_request || status == 204 || status == 304;
        let proto_keep_alive = if connection_close {
            false
        } else if is_http_1_1 {
            true
        } else {
            connection_keep_alive
        };
        let framed = bodyless || transfer_encoding_chunked || content_length.is_some();
        let can_keep_alive = proto_keep_alive && framed;

        let body = if bodyless {
            Vec::new()
        } else if transfer_encoding_chunked {
            read_chunked_body(reader).await?
        } else if let Some(len) = content_length {
            let mut out = Vec::with_capacity(len.min(64 * 1024));
            read_exact_into_bounded(reader, &mut out, len).await?;
            out
        } else {
            read_to_eof_bounded(reader).await?
        };

        return Ok(ParsedHttp1Response {
            response: HttpResponse { status, body },
            can_keep_alive,
        });
    }
    Err(TransportError::Network(
        "malformed http response".to_owned(),
    ))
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

    async fn send_proved_pair(
        &self,
        proof_req: HttpRequest,
        build_followup: FollowupBuilder,
    ) -> Result<HttpResponse, PairedRequestError> {
        use tokio::io::AsyncWriteExt as _;

        if proof_req.connect_addrs.len() != 1 {
            return Err(PairedRequestError::ProofTransport(TransportError::Network(
                "pinned execution refused: paired request requires one pinned address".to_owned(),
            )));
        }
        let pinned_addr = proof_req.connect_addrs[0];
        let (proof_url, _resolver) =
            validate_pinned_target(&proof_req.url, proof_req.connect_addrs.clone())
                .map_err(PairedRequestError::ProofTransport)?;
        let is_https = match proof_url.scheme() {
            "http" => false,
            "https" => true,
            _ => {
                return Err(PairedRequestError::ProofTransport(TransportError::Network(
                    "pinned execution refused: unsupported scheme".to_owned(),
                )));
            }
        };
        let proof_wire = serialize_http1_request(&proof_req, &proof_url, "keep-alive")
            .map_err(PairedRequestError::ProofTransport)?;
        let proof_is_head = proof_req.method.eq_ignore_ascii_case("HEAD");

        // Open ONE TCP (or TLS-over-TCP) socket to the pinned address.
        let tcp = tokio::time::timeout(
            PAIRED_REQUEST_TIMEOUT,
            tokio::net::TcpStream::connect(pinned_addr),
        )
        .await
        .map_err(|_| {
            PairedRequestError::ProofTransport(TransportError::Network("timeout".to_owned()))
        })?
        .map_err(|_| {
            PairedRequestError::ProofTransport(TransportError::Network(
                "connect failure".to_owned(),
            ))
        })?;
        tcp.set_nodelay(true).map_err(|_| {
            PairedRequestError::ProofTransport(TransportError::Network(
                "socket configuration failure".to_owned(),
            ))
        })?;

        let stream = if is_https {
            let raw_host = proof_url.host_str().ok_or_else(|| {
                PairedRequestError::ProofTransport(TransportError::Network(
                    "pinned execution refused: no host".to_owned(),
                ))
            })?;
            let sni = raw_host
                .trim_matches(['[', ']'])
                .trim_end_matches('.')
                .to_owned();
            let server_name =
                tokio_rustls::rustls::pki_types::ServerName::try_from(sni).map_err(|_| {
                    PairedRequestError::ProofTransport(TransportError::Network(
                        "pinned execution refused: invalid tls server name".to_owned(),
                    ))
                })?;
            let connector = paired_tls_connector().map_err(PairedRequestError::ProofTransport)?;
            let tls =
                tokio::time::timeout(PAIRED_REQUEST_TIMEOUT, connector.connect(server_name, tcp))
                    .await
                    .map_err(|_| {
                        PairedRequestError::ProofTransport(TransportError::Network(
                            "timeout".to_owned(),
                        ))
                    })?
                    .map_err(|_| {
                        PairedRequestError::ProofTransport(TransportError::Network(
                            "tls handshake failure".to_owned(),
                        ))
                    })?;
            PinnedStream::Tls(Box::new(tls))
        } else {
            PinnedStream::Plain(tcp)
        };

        let mut buf_stream = tokio::io::BufReader::new(stream);

        // Request #1 (credential-free proof) with Connection: keep-alive.
        tokio::time::timeout(PAIRED_REQUEST_TIMEOUT, async {
            buf_stream.get_mut().write_all(&proof_wire).await?;
            buf_stream.get_mut().flush().await
        })
        .await
        .map_err(|_| {
            PairedRequestError::ProofTransport(TransportError::Network("timeout".to_owned()))
        })?
        .map_err(|_| {
            PairedRequestError::ProofTransport(TransportError::Network(
                "request failure".to_owned(),
            ))
        })?;

        let proof_parsed = tokio::time::timeout(
            PAIRED_REQUEST_TIMEOUT,
            read_http1_response(&mut buf_stream, proof_is_head),
        )
        .await
        .map_err(|_| {
            PairedRequestError::ProofTransport(TransportError::Network("timeout".to_owned()))
        })?
        .map_err(PairedRequestError::ProofTransport)?;

        // Verify the proof response before checking keep-alive so wrong-proof
        // mismatches surface cleanly even if an impostor closed the connection.
        let followup_req =
            build_followup(proof_parsed.response).map_err(PairedRequestError::VerifierRejected)?;

        // Fail closed immediately if response #1 closed or cannot keep alive;
        // never transmit the follow-up request or re-dial a fresh socket.
        if !proof_parsed.can_keep_alive {
            return Err(PairedRequestError::FollowupTransport(
                TransportError::Network("connection closed after proof".to_owned()),
            ));
        }

        // Verify the follow-up targets the exact same pinned socket & origin.
        if followup_req.connect_addrs != [pinned_addr] {
            return Err(PairedRequestError::FollowupTransport(
                TransportError::Network(
                    "pinned execution refused: follow-up address mismatch".to_owned(),
                ),
            ));
        }
        let (followup_url, _) =
            validate_pinned_target(&followup_req.url, followup_req.connect_addrs.clone())
                .map_err(PairedRequestError::FollowupTransport)?;
        if followup_url.scheme() != proof_url.scheme()
            || followup_url.host_str() != proof_url.host_str()
            || followup_url.port_or_known_default() != proof_url.port_or_known_default()
        {
            return Err(PairedRequestError::FollowupTransport(
                TransportError::Network(
                    "pinned execution refused: follow-up origin mismatch".to_owned(),
                ),
            ));
        }

        let followup_wire = serialize_http1_request(&followup_req, &followup_url, "close")
            .map_err(PairedRequestError::FollowupTransport)?;
        let followup_is_head = followup_req.method.eq_ignore_ascii_case("HEAD");

        // Fail closed before writing credentials if the peer already sent FIN/RST.
        buf_stream
            .get_ref()
            .check_peer_alive_before_followup(buf_stream.buffer().len())
            .await
            .map_err(PairedRequestError::FollowupTransport)?;

        // Request #2 (authenticated follow-up) on the EXACT SAME socket.
        tokio::time::timeout(PAIRED_REQUEST_TIMEOUT, async {
            buf_stream.get_mut().write_all(&followup_wire).await?;
            buf_stream.get_mut().flush().await
        })
        .await
        .map_err(|_| {
            PairedRequestError::FollowupTransport(TransportError::Network("timeout".to_owned()))
        })?
        .map_err(|_| {
            PairedRequestError::FollowupTransport(TransportError::Network(
                "connection closed after proof".to_owned(),
            ))
        })?;

        let followup_parsed = tokio::time::timeout(
            PAIRED_REQUEST_TIMEOUT,
            read_http1_response(&mut buf_stream, followup_is_head),
        )
        .await
        .map_err(|_| {
            PairedRequestError::FollowupTransport(TransportError::Network("timeout".to_owned()))
        })?
        .map_err(PairedRequestError::FollowupTransport)?;

        Ok(followup_parsed.response)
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

    async fn send_proved_pair(
        &self,
        proof_req: HttpRequest,
        build_followup: FollowupBuilder,
    ) -> Result<HttpResponse, PairedRequestError> {
        let proof_resp = self
            .request(proof_req)
            .await
            .map_err(PairedRequestError::ProofTransport)?;
        let followup_req =
            build_followup(proof_resp).map_err(PairedRequestError::VerifierRejected)?;
        self.request(followup_req)
            .await
            .map_err(PairedRequestError::FollowupTransport)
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

    #[tokio::test]
    async fn paired_requests_require_explicit_connection_binding_support() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct IndependentRequests(AtomicUsize);

        #[async_trait::async_trait]
        impl HttpTransport for IndependentRequests {
            async fn request(&self, _: HttpRequest) -> Result<HttpResponse, TransportError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(HttpResponse::text(200, "proof"))
            }
        }

        let transport = IndependentRequests(AtomicUsize::new(0));
        let built_followup = Arc::new(AtomicBool::new(false));
        let built = built_followup.clone();
        let result = transport
            .send_proved_pair(
                HttpRequest::new("GET", "http://localhost/proof"),
                Box::new(move |_| {
                    built.store(true, Ordering::SeqCst);
                    Ok(HttpRequest::new("GET", "http://localhost/authed")
                        .header("Authorization", "Bearer fixture-pair-secret"))
                }),
            )
            .await;

        assert!(matches!(result, Err(PairedRequestError::ProofTransport(_))));
        assert_eq!(transport.0.load(Ordering::SeqCst), 0);
        assert!(!built_followup.load(Ordering::SeqCst));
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

    async fn read_raw_head(stream: &mut tokio::net::TcpStream) -> Option<String> {
        use tokio::io::AsyncReadExt as _;
        let mut header = Vec::new();
        let mut byte = [0u8; 1];
        while !header.ends_with(b"\r\n\r\n") {
            let n = stream.read(&mut byte).await.ok()?;
            if n == 0 {
                return None;
            }
            header.push(byte[0]);
        }
        String::from_utf8(header).ok()
    }

    #[tokio::test]
    async fn send_proved_pair_handles_chunked_encoding_on_single_socket() {
        use tokio::io::AsyncWriteExt as _;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let head1 = read_raw_head(&mut stream).await.expect("req1");
            assert!(head1.starts_with("GET /proof HTTP/1.1\r\n"));
            assert!(
                head1
                    .to_ascii_lowercase()
                    .contains("connection: keep-alive\r\n")
            );
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nok\r\n0\r\n\r\n",
                )
                .await
                .unwrap();

            let head2 = read_raw_head(&mut stream).await.expect("req2 on same conn");
            assert!(head2.starts_with("GET /authed HTTP/1.1\r\n"));
            assert!(head2.to_ascii_lowercase().contains("connection: close\r\n"));
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n4\r\ndone\r\n0\r\n\r\n",
                )
                .await
                .unwrap();
            let _ = stream.shutdown().await;
        });

        let transport = ReqwestTransport::new().unwrap();
        let url1 = format!("http://127.0.0.1:{}/proof", addr.port());
        let url2 = format!("http://127.0.0.1:{}/authed", addr.port());
        let resp = transport
            .send_proved_pair(
                HttpRequest::new("GET", url1).pinned(vec![addr]),
                Box::new(move |proof_resp| {
                    assert_eq!(proof_resp.status, 200);
                    assert_eq!(proof_resp.body, b"ok");
                    Ok(HttpRequest::new("GET", url2).pinned(vec![addr]))
                }),
            )
            .await
            .expect("chunked pair ok");
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body, b"done");
        server.await.unwrap();
    }

    #[tokio::test]
    async fn send_proved_pair_refuses_connection_close_and_origin_mismatch_without_writing_followup()
     {
        use tokio::io::AsyncWriteExt as _;

        // Case 1: response #1 carries `Connection: close` -> fail closed before writing req #2.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _head1 = read_raw_head(&mut stream).await.expect("req1");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await
                .unwrap();
            // Keep socket open briefly to verify zero bytes of req #2 are ever written.
            let second = tokio::time::timeout(
                std::time::Duration::from_millis(150),
                read_raw_head(&mut stream),
            )
            .await;
            assert!(
                matches!(second, Ok(None) | Err(_)),
                "follow-up bytes must NEVER be written after Connection: close"
            );
        });
        let transport = ReqwestTransport::new().unwrap();
        let url1 = format!("http://127.0.0.1:{}/proof", addr.port());
        let url2 = format!("http://127.0.0.1:{}/authed", addr.port());
        let err = transport
            .send_proved_pair(
                HttpRequest::new("GET", url1).pinned(vec![addr]),
                Box::new(move |_| Ok(HttpRequest::new("GET", url2).pinned(vec![addr]))),
            )
            .await
            .expect_err("must fail closed on Connection: close");
        assert!(matches!(
            err,
            PairedRequestError::FollowupTransport(TransportError::Network(ref m))
                if m.contains("connection closed after proof")
        ));
        server.await.unwrap();

        // Case 2: follow-up URL origin mismatches proof URL -> fail closed before writing req #2.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _head1 = read_raw_head(&mut stream).await.expect("req1");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
            let second = tokio::time::timeout(
                std::time::Duration::from_millis(150),
                read_raw_head(&mut stream),
            )
            .await;
            assert!(
                matches!(second, Ok(None) | Err(_)),
                "mismatched follow-up must never be written"
            );
        });
        let url1 = format!("http://localhost:{}/proof", addr.port());
        let url2 = format!("http://127.0.0.1:{}/authed", addr.port());
        let err = transport
            .send_proved_pair(
                HttpRequest::new("GET", url1).pinned(vec![addr]),
                Box::new(move |_| Ok(HttpRequest::new("GET", url2).pinned(vec![addr]))),
            )
            .await
            .expect_err("origin mismatch must fail closed");
        assert!(matches!(
            err,
            PairedRequestError::FollowupTransport(TransportError::Network(ref m))
                if m.contains("follow-up origin mismatch")
        ));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn send_proved_pair_refuses_redirect_before_building_followup() {
        use tokio::io::AsyncWriteExt as _;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let _head1 = read_raw_head(&mut stream).await.expect("req1");
            stream
                .write_all(
                    b"HTTP/1.1 302 Found\r\nLocation: /elsewhere\r\nContent-Length: 0\r\n\r\n",
                )
                .await
                .unwrap();
        });
        let transport = ReqwestTransport::new().unwrap();
        let url1 = format!("http://127.0.0.1:{}/proof", addr.port());
        let err = transport
            .send_proved_pair(
                HttpRequest::new("GET", url1).pinned(vec![addr]),
                Box::new(|_| panic!("callback must not run on 302")),
            )
            .await
            .expect_err("302 must be refused");
        assert!(matches!(
            err,
            PairedRequestError::ProofTransport(TransportError::Redirect(302))
        ));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn send_proved_pair_refuses_followup_redirect_without_dialing_another_connection() {
        use tokio::io::AsyncWriteExt as _;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            read_raw_head(&mut stream).await.expect("proof request");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .unwrap();
            read_raw_head(&mut stream)
                .await
                .expect("follow-up on the proved connection");
            stream
                .write_all(
                    b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /elsewhere\r\nContent-Length: 0\r\n\r\n",
                )
                .await
                .unwrap();
            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(150), listener.accept(),)
                    .await
                    .is_err(),
                "a follow-up redirect must never cause another connection"
            );
        });
        let transport = ReqwestTransport::new().unwrap();
        let proof_url = format!("http://127.0.0.1:{}/proof", addr.port());
        let followup_url = format!("http://127.0.0.1:{}/authed", addr.port());
        let err = transport
            .send_proved_pair(
                HttpRequest::new("GET", proof_url).pinned(vec![addr]),
                Box::new(move |_| Ok(HttpRequest::new("GET", followup_url).pinned(vec![addr]))),
            )
            .await
            .expect_err("follow-up redirect must be refused");
        assert!(matches!(
            err,
            PairedRequestError::FollowupTransport(TransportError::Redirect(307))
        ));
        server.await.unwrap();
    }
}
