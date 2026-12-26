//! Verified-TLS IMAP transport for bounded, peek-only message polling.
//!
//! Only implicit TLS (`ImapSecurity::Tls`) and RFC 2595 `STARTTLS`
//! (`ImapSecurity::StartTls`) are supported; plaintext IMAP login is
//! rejected. Every command enforces a [`COMMAND_TIMEOUT`] deadline and
//! a per-command [`BoundedReader`] byte budget so a misbehaving server
//! cannot stream an unbounded literal into memory.

use super::PLATFORM;
use crate::common::platform_error;
use async_imap::imap_proto::{MailboxDatum, MessageSection, Response, SectionPath, Status};
use async_imap::{Client, Session};
use futures_util::TryStreamExt;
use hermes_gateway::AdapterError;
use std::fmt;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, ready};
use std::time::Duration;
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, ReadBuf,
};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_rustls::TlsConnector;
use tokio_rustls::client::TlsStream;
use tokio_rustls::rustls::pki_types::ServerName;
use tokio_rustls::rustls::{self, ClientConfig, RootCertStore};

/// Maximum wall-clock duration allowed for any IMAP connect, handshake, or command.
pub const COMMAND_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum number of unseen UIDs returned by a single poll.
pub const MAX_UNSEEN_PER_POLL: usize = 50;

/// Maximum accepted header payload size in bytes (64 KiB).
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Maximum accepted full message payload size in bytes (1 MiB).
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

/// Partial peek fetch specifier requesting one byte beyond [`MAX_HEADER_BYTES`]
/// so oversized headers are detected and rejected rather than silently truncated.
pub const HEADER_FIELDS_SPEC: &str = "BODY.PEEK[HEADER.FIELDS (FROM SUBJECT MESSAGE-ID IN-REPLY-TO DATE AUTHENTICATION-RESULTS)]<0.65537>";

/// Partial peek fetch specifier requesting one byte beyond [`MAX_BODY_BYTES`]
/// so oversized messages are detected and rejected rather than silently truncated.
pub const BODY_FETCH_SPEC: &str = "BODY.PEEK[]<0.1048577>";

const CONTROL_READ_BUDGET: usize = 64 * 1024;
const SEARCH_READ_BUDGET: usize = 512 * 1024;
const HEADER_READ_BUDGET: usize = MAX_HEADER_BYTES + 4 * 1024;
const BODY_READ_BUDGET: usize = MAX_BODY_BYTES + 16 * 1024;
const MAX_STARTTLS_LINE_BYTES: usize = 8 * 1024;
const MAX_STARTTLS_UNTAGGED_LINES: usize = 16;
const STARTTLS_TAG: &str = "S0001";

/// Transport security mode for IMAP connections. Plaintext is intentionally absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImapSecurity {
    /// Implicit TLS (typically port 993).
    Tls,
    /// Clear initial greeting followed by verified `STARTTLS` upgrade (typically port 143).
    StartTls,
}

/// Connection parameters for [`ImapSession`].
#[derive(Clone, PartialEq, Eq)]
pub struct ImapConfig {
    /// Server hostname or IP literal used for TCP dial and TLS hostname verification.
    pub host: String,
    /// Server TCP port.
    pub port: u16,
    /// Mandatory TLS transport mode.
    pub security: ImapSecurity,
    /// IMAP login username.
    pub username: String,
    /// IMAP login password (redacted in `Debug` output).
    pub password: String,
}

impl fmt::Debug for ImapConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImapConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("security", &self.security)
            .field("username", &self.username)
            .field("password", &"[REDACTED]")
            .finish()
    }
}

#[derive(Clone, Debug)]
struct ReadBudget {
    used: Arc<AtomicUsize>,
    limit: Arc<AtomicUsize>,
}

impl ReadBudget {
    fn new(initial_limit: usize) -> Self {
        Self {
            used: Arc::new(AtomicUsize::new(0)),
            limit: Arc::new(AtomicUsize::new(initial_limit)),
        }
    }

    fn reset(&self, limit: usize) {
        self.used.store(0, Ordering::Release);
        self.limit.store(limit, Ordering::Release);
    }
}

#[derive(Debug)]
struct BoundedReader<S> {
    inner: S,
    budget: ReadBudget,
}

impl<S> BoundedReader<S> {
    fn new(inner: S, budget: ReadBudget) -> Self {
        Self { inner, budget }
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncRead for BoundedReader<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = &mut *self;
        let limit = this.budget.limit.load(Ordering::Acquire);
        if this.budget.used.load(Ordering::Acquire) >= limit {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "imap response exceeded byte budget",
            )));
        }
        let before = buf.filled().len();
        ready!(Pin::new(&mut this.inner).poll_read(cx, buf))?;
        let read = buf.filled().len().saturating_sub(before);
        if read > 0 {
            let prev = this.budget.used.fetch_add(read, Ordering::AcqRel);
            if prev.saturating_add(read) > limit {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "imap response exceeded byte budget",
                )));
            }
        }
        Poll::Ready(Ok(()))
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for BoundedReader<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

enum FetchTarget {
    Headers,
    Body,
}

/// Authenticated IMAP session over hostname-verified TLS with bounded reads.
pub struct ImapSession {
    session: Session<BoundedReader<TlsStream<TcpStream>>>,
    budget: ReadBudget,
}

impl ImapSession {
    /// Connect using Mozilla root certificates from `webpki-roots` with strict
    /// hostname verification.
    pub async fn connect(config: &ImapConfig) -> Result<Self, AdapterError> {
        Self::connect_inner(config, None).await
    }

    /// Connect using an explicit trust store (loopback TLS fixtures in tests).
    #[cfg(test)]
    pub async fn connect_with_roots(
        config: &ImapConfig,
        roots: RootCertStore,
    ) -> Result<Self, AdapterError> {
        Self::connect_inner(config, Some(roots)).await
    }

    async fn connect_inner(
        config: &ImapConfig,
        custom_roots: Option<RootCertStore>,
    ) -> Result<Self, AdapterError> {
        let host = config.host.trim();
        if host.is_empty() || config.port == 0 {
            return Err(platform_error(PLATFORM, "imap host or port is invalid"));
        }
        if config.username.is_empty() || config.password.is_empty() {
            return Err(platform_error(PLATFORM, "imap credentials are missing"));
        }
        let server_name = ServerName::try_from(host.to_owned())
            .map_err(|_| platform_error(PLATFORM, "imap hostname is invalid"))?;
        let connector = build_tls_connector(custom_roots)?;

        let tcp = timeout(COMMAND_TIMEOUT, TcpStream::connect((host, config.port)))
            .await
            .map_err(|_| platform_error(PLATFORM, "imap connect timed out"))?
            .map_err(|_| platform_error(PLATFORM, "imap connect failed"))?;

        let budget = ReadBudget::new(CONTROL_READ_BUDGET);
        let client = match config.security {
            ImapSecurity::Tls => {
                let tls = timeout(COMMAND_TIMEOUT, connector.connect(server_name, tcp))
                    .await
                    .map_err(|_| platform_error(PLATFORM, "imap tls handshake timed out"))?
                    .map_err(|_| platform_error(PLATFORM, "imap tls handshake failed"))?;
                let mut client = Client::new(BoundedReader::new(tls, budget.clone()));
                read_greeting(&mut client).await?;
                client
            }
            ImapSecurity::StartTls => {
                let tls = upgrade_starttls(tcp, &connector, server_name).await?;
                // RFC 3501 / RFC 2595: no greeting follows STARTTLS upgrade.
                Client::new(BoundedReader::new(tls, budget.clone()))
            }
        };

        let session = timeout(
            COMMAND_TIMEOUT,
            client.login(&config.username, &config.password),
        )
        .await
        .map_err(|_| platform_error(PLATFORM, "imap login timed out"))?
        .map_err(|(err, _client)| map_imap_err(err, "imap login failed"))?;

        Ok(Self { session, budget })
    }

    /// Select `INBOX` and require a nonzero `UIDVALIDITY`.
    pub async fn select_inbox(&mut self) -> Result<u32, AdapterError> {
        self.budget.reset(CONTROL_READ_BUDGET);
        let mailbox = timeout(COMMAND_TIMEOUT, self.session.select("INBOX"))
            .await
            .map_err(|_| platform_error(PLATFORM, "imap select timed out"))?
            .map_err(|err| map_imap_err(err, "imap select inbox failed"))?;
        match mailbox.uid_validity {
            Some(validity) if validity != 0 => Ok(validity),
            _ => Err(platform_error(
                PLATFORM,
                "imap inbox missing nonzero uidvalidity",
            )),
        }
    }

    /// Run `UID SEARCH UNSEEN`, returning ascending unique UIDs capped at
    /// [`MAX_UNSEEN_PER_POLL`].
    pub async fn search_unseen(&mut self) -> Result<Vec<u32>, AdapterError> {
        self.budget.reset(SEARCH_READ_BUDGET);
        let mut uids = timeout(COMMAND_TIMEOUT, async {
            let tag = self
                .session
                .run_command("UID SEARCH UNSEEN")
                .await
                .map_err(|err| map_imap_err(err, "imap search command failed"))?;
            let mut found = Vec::new();
            loop {
                let resp = self
                    .session
                    .read_response()
                    .await
                    .map_err(|err| map_io_err(err, "imap search read failed"))?
                    .ok_or_else(|| {
                        platform_error(PLATFORM, "imap connection closed during search")
                    })?;
                match resp.parsed() {
                    Response::MailboxData(MailboxDatum::Search(ids)) => {
                        found.extend_from_slice(ids);
                    }
                    Response::Done {
                        tag: done_tag,
                        status,
                        ..
                    } if *done_tag == tag => {
                        if matches!(status, Status::Ok) {
                            return Ok(found);
                        }
                        return Err(platform_error(PLATFORM, "imap search rejected"));
                    }
                    _ => {}
                }
            }
        })
        .await
        .map_err(|_| platform_error(PLATFORM, "imap search timed out"))??;

        uids.sort_unstable();
        uids.dedup();
        uids.truncate(MAX_UNSEEN_PER_POLL);
        Ok(uids)
    }

    /// Fetch the pinned authentication/routing headers for `uid` without setting `\Seen`.
    pub async fn fetch_headers(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError> {
        if uid == 0 {
            return Err(platform_error(PLATFORM, "imap uid must be nonzero"));
        }
        self.budget.reset(HEADER_READ_BUDGET);
        let query = format!("({HEADER_FIELDS_SPEC})");
        self.fetch_single(uid, &query, MAX_HEADER_BYTES, FetchTarget::Headers)
            .await
    }

    /// Fetch the full RFC 5322 message for `uid` without setting `\Seen`.
    pub async fn fetch_body(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError> {
        if uid == 0 {
            return Err(platform_error(PLATFORM, "imap uid must be nonzero"));
        }
        self.budget.reset(BODY_READ_BUDGET);
        let query = format!("({BODY_FETCH_SPEC})");
        self.fetch_single(uid, &query, MAX_BODY_BYTES, FetchTarget::Body)
            .await
    }

    async fn fetch_single(
        &mut self,
        uid: u32,
        query: &str,
        max_bytes: usize,
        target: FetchTarget,
    ) -> Result<Vec<u8>, AdapterError> {
        timeout(COMMAND_TIMEOUT, async {
            let mut stream = self
                .session
                .uid_fetch(uid.to_string(), query)
                .await
                .map_err(|err| map_imap_err(err, "imap fetch failed"))?;
            let mut matched: Option<Vec<u8>> = None;
            while let Some(item) = stream
                .try_next()
                .await
                .map_err(|err| map_imap_err(err, "imap fetch failed"))?
            {
                if item.uid != Some(uid) {
                    continue;
                }
                if matched.is_some() {
                    return Err(platform_error(
                        PLATFORM,
                        "imap fetch returned duplicate uid",
                    ));
                }
                let bytes = match target {
                    FetchTarget::Headers => {
                        item.section(&SectionPath::Full(MessageSection::Header))
                    }
                    FetchTarget::Body => item.body(),
                }
                .ok_or_else(|| platform_error(PLATFORM, "imap fetch missing requested section"))?;
                if bytes.len() > max_bytes {
                    return Err(platform_error(PLATFORM, "imap fetch exceeded size limit"));
                }
                matched = Some(bytes.to_vec());
            }
            matched
                .ok_or_else(|| platform_error(PLATFORM, "imap fetch did not return requested uid"))
        })
        .await
        .map_err(|_| platform_error(PLATFORM, "imap fetch timed out"))?
    }

    /// Mark `uid` as `\Seen` without expunging any messages.
    pub async fn mark_seen(&mut self, uid: u32) -> Result<(), AdapterError> {
        if uid == 0 {
            return Err(platform_error(PLATFORM, "imap uid must be nonzero"));
        }
        self.budget.reset(CONTROL_READ_BUDGET);
        let cmd = format!(r"UID STORE {uid} +FLAGS.SILENT (\Seen)");
        timeout(COMMAND_TIMEOUT, self.session.run_command_and_check_ok(&cmd))
            .await
            .map_err(|_| platform_error(PLATFORM, "imap store timed out"))?
            .map_err(|err| map_imap_err(err, "imap mark seen failed"))
    }

    /// Best-effort IMAP `LOGOUT`.
    pub async fn logout(mut self) {
        self.budget.reset(CONTROL_READ_BUDGET);
        let _ = timeout(COMMAND_TIMEOUT, self.session.logout()).await;
    }
}

/// Build a rustls `TlsConnector` using the same `aws-lc-rs` crypto provider as `reqwest`.
fn build_tls_connector(custom_roots: Option<RootCertStore>) -> Result<TlsConnector, AdapterError> {
    let roots = match custom_roots {
        Some(store) => store,
        None => {
            let mut store = RootCertStore::empty();
            store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            store
        }
    };
    let config = ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|_| platform_error(PLATFORM, "imap tls configuration failed"))?
    .with_root_certificates(roots)
    .with_no_client_auth();
    Ok(TlsConnector::from(Arc::new(config)))
}

async fn read_greeting<S>(client: &mut Client<S>) -> Result<(), AdapterError>
where
    S: AsyncRead + AsyncWrite + Unpin + fmt::Debug + Send,
{
    let resp = timeout(COMMAND_TIMEOUT, client.read_response())
        .await
        .map_err(|_| platform_error(PLATFORM, "imap greeting timed out"))?
        .map_err(|err| map_io_err(err, "imap greeting failed"))?
        .ok_or_else(|| platform_error(PLATFORM, "imap connection closed before greeting"))?;
    if matches!(
        resp.parsed(),
        Response::Data {
            status: Status::Ok,
            ..
        }
    ) {
        Ok(())
    } else {
        Err(platform_error(PLATFORM, "imap greeting was not ok"))
    }
}

async fn upgrade_starttls(
    stream: TcpStream,
    connector: &TlsConnector,
    server_name: ServerName<'static>,
) -> Result<TlsStream<TcpStream>, AdapterError> {
    let mut reader = BufReader::new(stream);
    let greeting = timeout(
        COMMAND_TIMEOUT,
        read_bounded_line(&mut reader, MAX_STARTTLS_LINE_BYTES),
    )
    .await
    .map_err(|_| platform_error(PLATFORM, "imap starttls greeting timed out"))??;
    if !is_ok_greeting(&greeting) {
        return Err(platform_error(PLATFORM, "imap greeting was not ok"));
    }
    if !reader.buffer().is_empty() {
        return Err(platform_error(
            PLATFORM,
            "unexpected buffered data before starttls upgrade",
        ));
    }

    let mut tcp = reader.into_inner();
    timeout(COMMAND_TIMEOUT, async {
        tcp.write_all(format!("{STARTTLS_TAG} STARTTLS\r\n").as_bytes())
            .await
            .map_err(|_| platform_error(PLATFORM, "imap starttls write failed"))?;
        tcp.flush()
            .await
            .map_err(|_| platform_error(PLATFORM, "imap starttls flush failed"))?;
        Ok::<(), AdapterError>(())
    })
    .await
    .map_err(|_| platform_error(PLATFORM, "imap starttls write timed out"))??;

    let mut reader = BufReader::new(tcp);
    timeout(COMMAND_TIMEOUT, async {
        let mut untagged = 0usize;
        loop {
            let line = read_bounded_line(&mut reader, MAX_STARTTLS_LINE_BYTES).await?;
            if is_untagged_line(&line) {
                untagged += 1;
                if untagged > MAX_STARTTLS_UNTAGGED_LINES {
                    return Err(platform_error(
                        PLATFORM,
                        "too many untagged lines before starttls ok",
                    ));
                }
                continue;
            }
            if is_tagged_ok(&line, STARTTLS_TAG) {
                return Ok::<(), AdapterError>(());
            }
            return Err(platform_error(PLATFORM, "imap starttls rejected"));
        }
    })
    .await
    .map_err(|_| platform_error(PLATFORM, "imap starttls response timed out"))??;

    // Reject any pipelined pre-TLS bytes buffered in userspace or already queued in the socket.
    if !reader.buffer().is_empty() {
        return Err(platform_error(
            PLATFORM,
            "unexpected buffered data before starttls upgrade",
        ));
    }
    let tcp = reader.into_inner();
    match tcp.try_read(&mut [0u8; 1]) {
        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {}
        _ => {
            return Err(platform_error(
                PLATFORM,
                "unexpected buffered data before starttls upgrade",
            ));
        }
    }

    timeout(COMMAND_TIMEOUT, connector.connect(server_name, tcp))
        .await
        .map_err(|_| platform_error(PLATFORM, "imap tls handshake timed out"))?
        .map_err(|_| platform_error(PLATFORM, "imap tls handshake failed"))
}

async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_len: usize,
) -> Result<Vec<u8>, AdapterError> {
    let mut line = Vec::new();
    loop {
        let buf = reader
            .fill_buf()
            .await
            .map_err(|_| platform_error(PLATFORM, "imap starttls read failed"))?;
        if buf.is_empty() {
            return Err(platform_error(
                PLATFORM,
                "imap connection closed during starttls",
            ));
        }
        if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if line.len() + take > max_len {
                return Err(platform_error(
                    PLATFORM,
                    "imap starttls line exceeded limit",
                ));
            }
            line.extend_from_slice(&buf[..take]);
            reader.consume(take);
            return Ok(line);
        }
        if line.len() + buf.len() > max_len {
            return Err(platform_error(
                PLATFORM,
                "imap starttls line exceeded limit",
            ));
        }
        let len = buf.len();
        line.extend_from_slice(buf);
        reader.consume(len);
    }
}

fn trim_crlf(line: &[u8]) -> &[u8] {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn is_ok_greeting(raw: &[u8]) -> bool {
    let line = trim_crlf(raw);
    line.len() >= 4
        && line[..4].eq_ignore_ascii_case(b"* OK")
        && (line.len() == 4 || line[4] == b' ')
}

fn is_untagged_line(raw: &[u8]) -> bool {
    trim_crlf(raw).starts_with(b"* ")
}

fn is_tagged_ok(raw: &[u8], tag: &str) -> bool {
    let line = trim_crlf(raw);
    let Some(rest) = line.strip_prefix(tag.as_bytes()) else {
        return false;
    };
    rest.len() >= 3
        && rest[..3].eq_ignore_ascii_case(b" OK")
        && (rest.len() == 3 || rest[3] == b' ')
}

fn map_io_err(err: io::Error, fallback: &'static str) -> AdapterError {
    if err.kind() == io::ErrorKind::InvalidData {
        return platform_error(PLATFORM, "imap response exceeded byte budget");
    }
    platform_error(PLATFORM, fallback)
}

fn map_imap_err(err: async_imap::error::Error, fallback: &'static str) -> AdapterError {
    if let async_imap::error::Error::Io(io_err) = &err
        && io_err.kind() == io::ErrorKind::InvalidData
    {
        return platform_error(PLATFORM, "imap response exceeded byte budget");
    }
    platform_error(PLATFORM, fallback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;
    use tokio_rustls::TlsAcceptor;
    use tokio_rustls::rustls::ServerConfig;
    use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

    // Throwaway loopback test CA (CA:TRUE, keyCertSign) and signed server leaf
    // (CA:FALSE, digitalSignature, serverAuth, SAN=DNS:localhost,IP:127.0.0.1).
    // Valid 2026-12-26 through 2056-12-18; not a production credential.
    const TEST_CA_CERT_DER: &[u8] = &[
        0x30, 0x82, 0x01, 0xa3, 0x30, 0x82, 0x01, 0x49, 0xa0, 0x03, 0x02, 0x01, 0x02, 0x02, 0x14,
        0x3a, 0xa0, 0xa8, 0x3a, 0x99, 0xa5, 0x68, 0x39, 0xb4, 0x78, 0x7c, 0x97, 0x1a, 0x7c, 0xe5,
        0xe1, 0x95, 0xdf, 0x16, 0x93, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04,
        0x03, 0x02, 0x30, 0x1e, 0x31, 0x1c, 0x30, 0x1a, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x13,
        0x48, 0x65, 0x72, 0x6d, 0x65, 0x73, 0x20, 0x49, 0x4d, 0x41, 0x50, 0x20, 0x54, 0x65, 0x73,
        0x74, 0x20, 0x43, 0x41, 0x30, 0x20, 0x17, 0x0d, 0x32, 0x36, 0x31, 0x32, 0x32, 0x36, 0x32,
        0x30, 0x32, 0x39, 0x30, 0x35, 0x5a, 0x18, 0x0f, 0x32, 0x30, 0x35, 0x36, 0x31, 0x32, 0x31,
        0x38, 0x32, 0x30, 0x32, 0x39, 0x30, 0x35, 0x5a, 0x30, 0x1e, 0x31, 0x1c, 0x30, 0x1a, 0x06,
        0x03, 0x55, 0x04, 0x03, 0x0c, 0x13, 0x48, 0x65, 0x72, 0x6d, 0x65, 0x73, 0x20, 0x49, 0x4d,
        0x41, 0x50, 0x20, 0x54, 0x65, 0x73, 0x74, 0x20, 0x43, 0x41, 0x30, 0x59, 0x30, 0x13, 0x06,
        0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d,
        0x03, 0x01, 0x07, 0x03, 0x42, 0x00, 0x04, 0xbe, 0xd3, 0x56, 0xf8, 0xb0, 0x70, 0xd0, 0xf7,
        0x38, 0xc7, 0xa6, 0x8e, 0x88, 0xc6, 0x8a, 0x02, 0x32, 0x8e, 0x45, 0xba, 0xf4, 0x3f, 0xe0,
        0xd7, 0x52, 0x75, 0x79, 0x50, 0xa9, 0x04, 0xa2, 0xd1, 0x23, 0x64, 0x09, 0x61, 0x4f, 0x54,
        0x21, 0x20, 0xe6, 0x91, 0x70, 0x46, 0xe6, 0x61, 0x43, 0xdc, 0x3b, 0x9e, 0xe0, 0x6f, 0x67,
        0xf1, 0x6c, 0x70, 0xfe, 0xb6, 0x5f, 0xef, 0xff, 0x34, 0x28, 0x04, 0xa3, 0x63, 0x30, 0x61,
        0x30, 0x1d, 0x06, 0x03, 0x55, 0x1d, 0x0e, 0x04, 0x16, 0x04, 0x14, 0xff, 0xa4, 0x55, 0x40,
        0x19, 0x88, 0x52, 0x67, 0xed, 0x56, 0xed, 0x2f, 0xb4, 0xe5, 0xf3, 0x64, 0x9b, 0x3d, 0x21,
        0x86, 0x30, 0x1f, 0x06, 0x03, 0x55, 0x1d, 0x23, 0x04, 0x18, 0x30, 0x16, 0x80, 0x14, 0xff,
        0xa4, 0x55, 0x40, 0x19, 0x88, 0x52, 0x67, 0xed, 0x56, 0xed, 0x2f, 0xb4, 0xe5, 0xf3, 0x64,
        0x9b, 0x3d, 0x21, 0x86, 0x30, 0x0f, 0x06, 0x03, 0x55, 0x1d, 0x13, 0x01, 0x01, 0xff, 0x04,
        0x05, 0x30, 0x03, 0x01, 0x01, 0xff, 0x30, 0x0e, 0x06, 0x03, 0x55, 0x1d, 0x0f, 0x01, 0x01,
        0xff, 0x04, 0x04, 0x03, 0x02, 0x02, 0x04, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce,
        0x3d, 0x04, 0x03, 0x02, 0x03, 0x48, 0x00, 0x30, 0x45, 0x02, 0x21, 0x00, 0xa2, 0xc0, 0x0b,
        0x4c, 0x6b, 0xe2, 0x4b, 0xe9, 0x9d, 0xb3, 0x96, 0x2d, 0x5f, 0x7b, 0x67, 0x26, 0x56, 0xed,
        0x40, 0x8e, 0x6f, 0xa7, 0xe0, 0xf5, 0x57, 0x00, 0x55, 0x77, 0x56, 0xda, 0x42, 0xd2, 0x02,
        0x20, 0x20, 0x8b, 0x7e, 0xae, 0xd0, 0x79, 0x7b, 0x6e, 0x56, 0x61, 0xfa, 0x80, 0x63, 0x60,
        0xf1, 0xed, 0x24, 0x4b, 0x06, 0x69, 0x04, 0xa3, 0xc4, 0xa4, 0x45, 0x7d, 0x00, 0x77, 0x16,
        0x6b, 0x0c, 0xe2,
    ];

    const TEST_LEAF_CERT_DER: &[u8] = &[
        0x30, 0x82, 0x01, 0xc9, 0x30, 0x82, 0x01, 0x6f, 0xa0, 0x03, 0x02, 0x01, 0x02, 0x02, 0x14,
        0x47, 0x50, 0x5e, 0xef, 0x13, 0xa2, 0xbe, 0xff, 0x6b, 0xd8, 0x45, 0xd4, 0x64, 0x17, 0x70,
        0x93, 0x67, 0xa0, 0x80, 0x46, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04,
        0x03, 0x02, 0x30, 0x1e, 0x31, 0x1c, 0x30, 0x1a, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x13,
        0x48, 0x65, 0x72, 0x6d, 0x65, 0x73, 0x20, 0x49, 0x4d, 0x41, 0x50, 0x20, 0x54, 0x65, 0x73,
        0x74, 0x20, 0x43, 0x41, 0x30, 0x20, 0x17, 0x0d, 0x32, 0x36, 0x31, 0x32, 0x32, 0x36, 0x32,
        0x30, 0x32, 0x39, 0x30, 0x35, 0x5a, 0x18, 0x0f, 0x32, 0x30, 0x35, 0x36, 0x31, 0x32, 0x31,
        0x38, 0x32, 0x30, 0x32, 0x39, 0x30, 0x35, 0x5a, 0x30, 0x14, 0x31, 0x12, 0x30, 0x10, 0x06,
        0x03, 0x55, 0x04, 0x03, 0x0c, 0x09, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x68, 0x6f, 0x73, 0x74,
        0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08,
        0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00, 0x04, 0xa1, 0x70, 0x68,
        0xc6, 0xc1, 0x84, 0x29, 0x76, 0x51, 0xe1, 0x26, 0x3e, 0xc3, 0xc5, 0x47, 0x62, 0x49, 0xaa,
        0x4b, 0x76, 0x74, 0x52, 0x96, 0xdc, 0x62, 0x16, 0x35, 0xff, 0xa4, 0x07, 0x73, 0x22, 0xa1,
        0xc8, 0x2a, 0xd8, 0xe1, 0x5a, 0x76, 0xe3, 0xd7, 0xdd, 0x05, 0x74, 0x67, 0x9f, 0xa1, 0x4a,
        0x9f, 0xe9, 0xb6, 0x89, 0x17, 0x68, 0xa0, 0xe4, 0xf9, 0x51, 0x37, 0x61, 0x8a, 0x01, 0x06,
        0xf5, 0xa3, 0x81, 0x92, 0x30, 0x81, 0x8f, 0x30, 0x0c, 0x06, 0x03, 0x55, 0x1d, 0x13, 0x01,
        0x01, 0xff, 0x04, 0x02, 0x30, 0x00, 0x30, 0x0e, 0x06, 0x03, 0x55, 0x1d, 0x0f, 0x01, 0x01,
        0xff, 0x04, 0x04, 0x03, 0x02, 0x07, 0x80, 0x30, 0x13, 0x06, 0x03, 0x55, 0x1d, 0x25, 0x04,
        0x0c, 0x30, 0x0a, 0x06, 0x08, 0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01, 0x30, 0x1a,
        0x06, 0x03, 0x55, 0x1d, 0x11, 0x04, 0x13, 0x30, 0x11, 0x82, 0x09, 0x6c, 0x6f, 0x63, 0x61,
        0x6c, 0x68, 0x6f, 0x73, 0x74, 0x87, 0x04, 0x7f, 0x00, 0x00, 0x01, 0x30, 0x1d, 0x06, 0x03,
        0x55, 0x1d, 0x0e, 0x04, 0x16, 0x04, 0x14, 0xa3, 0xf5, 0xf8, 0xb6, 0xb9, 0x76, 0x89, 0x04,
        0xad, 0xae, 0x5c, 0x45, 0x97, 0xd2, 0xc0, 0x27, 0x63, 0xab, 0x02, 0x9b, 0x30, 0x1f, 0x06,
        0x03, 0x55, 0x1d, 0x23, 0x04, 0x18, 0x30, 0x16, 0x80, 0x14, 0xff, 0xa4, 0x55, 0x40, 0x19,
        0x88, 0x52, 0x67, 0xed, 0x56, 0xed, 0x2f, 0xb4, 0xe5, 0xf3, 0x64, 0x9b, 0x3d, 0x21, 0x86,
        0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02, 0x03, 0x48, 0x00,
        0x30, 0x45, 0x02, 0x21, 0x00, 0x9e, 0x42, 0x2c, 0x3b, 0x6b, 0xcc, 0x64, 0xc1, 0x67, 0xbc,
        0xc0, 0x72, 0x06, 0x41, 0xbe, 0xea, 0xad, 0x90, 0x0c, 0x90, 0x1e, 0xcf, 0x3a, 0xfa, 0x4d,
        0x3f, 0x77, 0xfb, 0xdd, 0x92, 0x65, 0xe6, 0x02, 0x20, 0x46, 0x78, 0xf6, 0x22, 0x0e, 0xd2,
        0xb8, 0x5f, 0x7f, 0xce, 0x68, 0x2f, 0x14, 0x5a, 0x19, 0x1e, 0xa1, 0x0d, 0x6e, 0x95, 0xec,
        0x7f, 0x69, 0xb8, 0x8c, 0x4f, 0x55, 0xd4, 0xc5, 0x88, 0xbd, 0x34,
    ];

    const TEST_LEAF_KEY_PKCS8_DER: &[u8] = &[
        0x30, 0x81, 0x87, 0x02, 0x01, 0x00, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d,
        0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x04, 0x6d, 0x30,
        0x6b, 0x02, 0x01, 0x01, 0x04, 0x20, 0x1c, 0x1c, 0x0c, 0x0a, 0xbc, 0x2b, 0xb2, 0xe9, 0x7e,
        0x8c, 0xdd, 0xe6, 0xcc, 0x78, 0xc9, 0x37, 0x8a, 0xe3, 0x6a, 0x53, 0x27, 0xa2, 0x2f, 0x07,
        0x08, 0x5d, 0xf2, 0xc1, 0xaf, 0x98, 0x70, 0xf4, 0xa1, 0x44, 0x03, 0x42, 0x00, 0x04, 0xa1,
        0x70, 0x68, 0xc6, 0xc1, 0x84, 0x29, 0x76, 0x51, 0xe1, 0x26, 0x3e, 0xc3, 0xc5, 0x47, 0x62,
        0x49, 0xaa, 0x4b, 0x76, 0x74, 0x52, 0x96, 0xdc, 0x62, 0x16, 0x35, 0xff, 0xa4, 0x07, 0x73,
        0x22, 0xa1, 0xc8, 0x2a, 0xd8, 0xe1, 0x5a, 0x76, 0xe3, 0xd7, 0xdd, 0x05, 0x74, 0x67, 0x9f,
        0xa1, 0x4a, 0x9f, 0xe9, 0xb6, 0x89, 0x17, 0x68, 0xa0, 0xe4, 0xf9, 0x51, 0x37, 0x61, 0x8a,
        0x01, 0x06, 0xf5,
    ];

    fn test_roots() -> RootCertStore {
        let mut store = RootCertStore::empty();
        store
            .add(CertificateDer::from(TEST_CA_CERT_DER))
            .expect("add test ca");
        store
    }

    fn test_tls_acceptor() -> TlsAcceptor {
        let server_cfg = ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .expect("versions")
        .with_no_client_auth()
        .with_single_cert(
            vec![CertificateDer::from(TEST_LEAF_CERT_DER)],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(TEST_LEAF_KEY_PKCS8_DER)),
        )
        .expect("server cert");
        TlsAcceptor::from(Arc::new(server_cfg))
    }

    fn test_config(port: u16, security: ImapSecurity) -> ImapConfig {
        ImapConfig {
            host: "127.0.0.1".to_owned(),
            port,
            security,
            username: "mailbox@example.test".to_owned(),
            password: "fixture-only-value".to_owned(),
        }
    }

    async fn serve_imap_commands<S>(
        stream: S,
        captured: Arc<Mutex<Vec<String>>>,
        uid_validity: u32,
        search_uids: Vec<u32>,
        header_payload: Vec<u8>,
        body_payload: Vec<u8>,
    ) where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            let read = match reader.read_line(&mut line).await {
                Ok(n) => n,
                Err(_) => break,
            };
            if read == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            let Some((tag, cmd)) = trimmed.split_once(' ') else {
                break;
            };
            captured.lock().expect("commands lock").push(cmd.to_owned());

            let upper = cmd.to_ascii_uppercase();
            let reply_ok = if upper.starts_with("LOGIN ") {
                reader
                    .get_mut()
                    .write_all(format!("{tag} OK Logged in\r\n").as_bytes())
                    .await
                    .is_ok()
            } else if upper == "SELECT INBOX" || upper == "SELECT \"INBOX\"" {
                reader
                    .get_mut()
                    .write_all(
                        format!(
                            "* OK [UIDVALIDITY {uid_validity}] UIDs valid\r\n\
                             {tag} OK [READ-WRITE] SELECT completed\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .is_ok()
            } else if upper == "UID SEARCH UNSEEN" {
                let ids = search_uids
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(" ");
                reader
                    .get_mut()
                    .write_all(
                        format!("* SEARCH {ids}\r\n{tag} OK SEARCH completed\r\n").as_bytes(),
                    )
                    .await
                    .is_ok()
            } else if upper.starts_with("UID FETCH 42 ") && upper.contains("HEADER.FIELDS") {
                // Emit an unrelated UID first to confirm fetch_headers matches only UID 42.
                let unsolicited = b"* 9 FETCH (UID 99 FLAGS (\\Seen))\r\n";
                let prefix = format!(
                    "* 1 FETCH (UID 42 BODY[HEADER.FIELDS (FROM SUBJECT MESSAGE-ID IN-REPLY-TO DATE AUTHENTICATION-RESULTS)]<0> {{{}}}\r\n",
                    header_payload.len()
                );
                let suffix = format!(")\r\n{tag} OK FETCH completed\r\n");
                let w = reader.get_mut();
                w.write_all(unsolicited).await.is_ok()
                    && w.write_all(prefix.as_bytes()).await.is_ok()
                    && w.write_all(&header_payload).await.is_ok()
                    && w.write_all(suffix.as_bytes()).await.is_ok()
            } else if upper.starts_with("UID FETCH 42 ") && upper.contains("BODY.PEEK[]") {
                let prefix = format!("* 1 FETCH (UID 42 BODY[]<0> {{{}}}\r\n", body_payload.len());
                let suffix = format!(")\r\n{tag} OK FETCH completed\r\n");
                let w = reader.get_mut();
                w.write_all(prefix.as_bytes()).await.is_ok()
                    && w.write_all(&body_payload).await.is_ok()
                    && w.write_all(suffix.as_bytes()).await.is_ok()
            } else if upper.starts_with("UID STORE ") {
                reader
                    .get_mut()
                    .write_all(format!("{tag} OK STORE completed\r\n").as_bytes())
                    .await
                    .is_ok()
            } else if upper == "LOGOUT" {
                let _ = reader
                    .get_mut()
                    .write_all(format!("* BYE closing\r\n{tag} OK LOGOUT completed\r\n").as_bytes())
                    .await;
                let _ = reader.get_mut().flush().await;
                break;
            } else {
                reader
                    .get_mut()
                    .write_all(format!("{tag} BAD unsupported command\r\n").as_bytes())
                    .await
                    .is_ok()
            };
            if !reply_ok || reader.get_mut().flush().await.is_err() {
                break;
            }
        }
    }

    #[tokio::test]
    async fn imap_select_and_fetch_do_not_set_seen() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let acceptor = test_tls_acceptor();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let server_captured = captured.clone();
        let headers =
            b"From: alice@example.test\r\nSubject: Hi\r\nMessage-ID: <m1@example.test>\r\n\r\n"
                .to_vec();
        let body = [headers.as_slice(), b"hello world\r\n"].concat();
        let server_headers = headers.clone();
        let server_body = body.clone();

        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.expect("accept");
            let mut tls = acceptor.accept(tcp).await.expect("tls accept");
            tls.write_all(b"* OK Mock IMAP ready\r\n")
                .await
                .expect("greeting");
            tls.flush().await.expect("flush");
            serve_imap_commands(
                tls,
                server_captured,
                9,
                vec![42],
                server_headers,
                server_body,
            )
            .await;
        });

        let cfg = test_config(port, ImapSecurity::Tls);
        let debug = format!("{cfg:?}");
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains("fixture-only-value"));

        let mut session = ImapSession::connect_with_roots(&cfg, test_roots())
            .await
            .expect("connect");
        assert_eq!(session.select_inbox().await.expect("select"), 9);
        assert_eq!(session.search_unseen().await.expect("search"), vec![42]);
        assert_eq!(session.fetch_headers(42).await.expect("headers"), headers);
        assert_eq!(session.fetch_body(42).await.expect("body"), body);

        {
            let before_store = captured.lock().expect("commands");
            assert!(
                before_store
                    .iter()
                    .any(|cmd| cmd.contains(HEADER_FIELDS_SPEC)),
                "header fetch must use PEEK: {before_store:?}"
            );
            assert!(
                before_store.iter().any(|cmd| cmd.contains(BODY_FETCH_SPEC)),
                "body fetch must use PEEK: {before_store:?}"
            );
            assert!(
                before_store.iter().all(|cmd| !cmd.contains("STORE")),
                "select/fetch must not STORE flags: {before_store:?}"
            );
            assert!(
                before_store.iter().all(|cmd| !cmd.contains("EXPUNGE")),
                "never expunge: {before_store:?}"
            );
        }

        session.mark_seen(42).await.expect("mark_seen");
        session.logout().await;
        server.await.expect("server join");

        let commands = captured.lock().expect("commands");
        assert!(
            commands
                .iter()
                .any(|cmd| cmd == r"UID STORE 42 +FLAGS.SILENT (\Seen)"),
            "mark_seen must send UID STORE +FLAGS.SILENT (\\Seen): {commands:?}"
        );
        assert!(commands.iter().all(|cmd| !cmd.contains("EXPUNGE")));
    }

    #[tokio::test]
    async fn imap_rejects_large_literal_and_invalid_certificate() {
        // Part 1: Untrusted certificate is rejected before any IMAP bytes are sent.
        let bad_cert_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let bad_cert_port = bad_cert_listener.local_addr().expect("addr").port();
        let bad_cert_acceptor = test_tls_acceptor();
        let bad_cert_server = tokio::spawn(async move {
            let (tcp, _) = bad_cert_listener.accept().await.expect("accept");
            match bad_cert_acceptor.accept(tcp).await {
                Ok(mut tls) => {
                    let mut buf = [0u8; 256];
                    match timeout(Duration::from_millis(200), tls.read(&mut buf)).await {
                        Ok(Ok(n)) => n,
                        _ => 0,
                    }
                }
                Err(_) => 0,
            }
        });
        let err = ImapSession::connect(&test_config(bad_cert_port, ImapSecurity::Tls))
            .await
            .err()
            .expect("untrusted certificate must fail");
        assert!(err.to_string().contains("imap tls handshake failed"));
        assert_eq!(bad_cert_server.await.expect("server join"), 0);

        // Part 2a: Oversized literal exceeding read budget is aborted by BoundedReader.
        let big_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let big_port = big_listener.local_addr().expect("addr").port();
        let big_acceptor = test_tls_acceptor();
        let big_server = tokio::spawn(async move {
            let (tcp, _) = big_listener.accept().await.expect("accept");
            let mut tls = big_acceptor.accept(tcp).await.expect("tls accept");
            tls.write_all(b"* OK Mock IMAP ready\r\n")
                .await
                .expect("greeting");
            tls.flush().await.expect("flush");
            serve_imap_commands(
                tls,
                Arc::new(Mutex::new(Vec::new())),
                9,
                vec![42],
                vec![b'H'; MAX_HEADER_BYTES + 16 * 1024],
                Vec::new(),
            )
            .await;
        });
        let mut big_session = ImapSession::connect_with_roots(
            &test_config(big_port, ImapSecurity::Tls),
            test_roots(),
        )
        .await
        .expect("connect");
        assert_eq!(big_session.select_inbox().await.expect("select"), 9);
        let budget_err = big_session
            .fetch_headers(42)
            .await
            .expect_err("oversized literal must be rejected");
        assert!(
            budget_err
                .to_string()
                .contains("imap response exceeded byte budget"),
            "unexpected error: {budget_err}"
        );
        drop(big_session);
        big_server.await.expect("big server join");

        // Part 2b: Header exactly one byte over MAX_HEADER_BYTES is rejected by size check.
        let edge_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let edge_port = edge_listener.local_addr().expect("addr").port();
        let edge_acceptor = test_tls_acceptor();
        let edge_server = tokio::spawn(async move {
            let (tcp, _) = edge_listener.accept().await.expect("accept");
            let mut tls = edge_acceptor.accept(tcp).await.expect("tls accept");
            tls.write_all(b"* OK Mock IMAP ready\r\n")
                .await
                .expect("greeting");
            tls.flush().await.expect("flush");
            serve_imap_commands(
                tls,
                Arc::new(Mutex::new(Vec::new())),
                9,
                vec![42],
                vec![b'H'; MAX_HEADER_BYTES + 1],
                Vec::new(),
            )
            .await;
        });
        let mut edge_session = ImapSession::connect_with_roots(
            &test_config(edge_port, ImapSecurity::Tls),
            test_roots(),
        )
        .await
        .expect("connect");
        assert_eq!(edge_session.select_inbox().await.expect("select"), 9);
        let size_err = edge_session
            .fetch_headers(42)
            .await
            .expect_err("65537-byte header must be rejected");
        assert!(
            size_err
                .to_string()
                .contains("imap fetch exceeded size limit"),
            "unexpected error: {size_err}"
        );
        drop(edge_session);
        edge_server.await.expect("edge server join");

        // Part 3: STARTTLS server injecting buffered bytes after OK is refused before TLS.
        let inj_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let inj_port = inj_listener.local_addr().expect("addr").port();
        let inj_server = tokio::spawn(async move {
            let (tcp, _) = inj_listener.accept().await.expect("accept");
            let mut reader = BufReader::new(tcp);
            reader
                .get_mut()
                .write_all(b"* OK Mock IMAP ready\r\n")
                .await
                .expect("greeting");
            reader.get_mut().flush().await.expect("flush");
            let mut cmd = String::new();
            reader.read_line(&mut cmd).await.expect("starttls cmd");
            assert_eq!(cmd, "S0001 STARTTLS\r\n");
            reader
                .get_mut()
                .write_all(b"S0001 OK Begin TLS\r\n* CAPABILITY IMAP4rev1\r\n")
                .await
                .expect("injected ok");
            reader.get_mut().flush().await.expect("flush");
            let mut extra = [0u8; 16];
            timeout(Duration::from_millis(200), reader.read(&mut extra))
                .await
                .ok()
                .and_then(Result::ok)
                .unwrap_or(0)
        });
        let inj_err = ImapSession::connect_with_roots(
            &test_config(inj_port, ImapSecurity::StartTls),
            test_roots(),
        )
        .await
        .err()
        .expect("injected starttls bytes must be rejected");
        assert!(
            inj_err
                .to_string()
                .contains("unexpected buffered data before starttls upgrade"),
            "unexpected error: {inj_err}"
        );
        assert_eq!(inj_server.await.expect("inj server join"), 0);
    }

    #[tokio::test]
    async fn imap_starttls_login_and_search_cap() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let acceptor = test_tls_acceptor();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let server_captured = captured.clone();
        let mut ids: Vec<u32> = (1..=60).rev().collect();
        ids.push(42);

        let server = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.expect("accept");
            let mut reader = BufReader::new(tcp);
            reader
                .get_mut()
                .write_all(b"* OK Mock IMAP ready\r\n")
                .await
                .expect("greeting");
            reader.get_mut().flush().await.expect("flush");
            let mut cmd = String::new();
            reader.read_line(&mut cmd).await.expect("starttls cmd");
            assert_eq!(cmd, "S0001 STARTTLS\r\n");
            reader
                .get_mut()
                .write_all(b"S0001 OK Begin TLS\r\n")
                .await
                .expect("ok");
            reader.get_mut().flush().await.expect("flush");
            let tcp = reader.into_inner();
            let tls = acceptor.accept(tcp).await.expect("tls accept");
            serve_imap_commands(tls, server_captured, 9, ids, Vec::new(), Vec::new()).await;
        });

        let mut session = ImapSession::connect_with_roots(
            &test_config(port, ImapSecurity::StartTls),
            test_roots(),
        )
        .await
        .expect("starttls connect");
        assert_eq!(session.select_inbox().await.expect("select"), 9);
        let unseen = session.search_unseen().await.expect("search");
        assert_eq!(unseen, (1..=50).collect::<Vec<u32>>());
        session.logout().await;
        server.await.expect("server join");

        let commands = captured.lock().expect("commands");
        assert!(commands.iter().any(|cmd| cmd.starts_with("LOGIN ")));
    }
}
