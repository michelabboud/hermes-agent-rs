//! IRC adapter.
//!
//! Protocol parsing/formatting is delegated to the `irc` crate
//! (v1.1.0, MPL-2.0 — weak copyleft: usable in this MIT/Apache-2.0
//! crate as a linked dependency; no `irc` source is modified or
//! redistributed here) via `irc::proto::{Message, Command}`. Message
//! *splitting* follows the Python adapter: paragraphs are chunked to
//! the 510-byte IRC line budget minus `PRIVMSG <target> :` overhead,
//! preferring space boundaries.
//!
//! The raw line transport is an injected seam ([`IrcLineTransport`]):
//! tests use [`FakeIrcTransport`]; production default is
//! [`TcpIrcTransport`] (plain TCP; server and port come from config /
//! `IRC_SERVER` + `IRC_PORT`, never hardcoded here). TLS connections
//! are not supported by the default transport (see unresolved).

use crate::common::{
    Inbox, malformed, now_millis_string, now_unix_secs, platform_error, resolve_setting,
};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use std::collections::VecDeque;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter.
pub const PLATFORM: &str = "irc";

/// Raw IRC line-count budget: a line incl. CRLF is at most 512 bytes in
/// the Python adapter's accounting (510 before CRLF).
pub const LINE_BUDGET: usize = 510;

/// One classified raw IRC line.
#[derive(Debug, Clone, PartialEq)]
pub enum IrcLine {
    /// `PING <token>` — caller should answer `PONG`.
    Ping(String),
    /// `PRIVMSG <target> :<text>` from `<nick>`.
    Privmsg {
        /// Sender nickname (prefix before `!`).
        nick: String,
        /// Channel (`#name`) or DM target nickname.
        target: String,
        /// Message text (trailing parameter).
        text: String,
    },
    /// Any other well-formed command.
    Other,
}

/// Extract the nickname from a message prefix (`nick!user@host` → `nick`).
pub fn extract_nick(prefix: &str) -> String {
    prefix.split('!').next().unwrap_or(prefix).to_owned()
}

/// Parse one raw IRC line with the `irc` crate's proto parser.
///
/// Empty lines yield `Ok(None)`; lines the proto parser rejects are
/// `Err(Malformed)` (callers in the receive loop skip them).
pub fn parse_line(raw: &str) -> Result<Option<IrcLine>, AdapterError> {
    let line = raw.trim_end_matches(['\r', '\n']);
    if line.trim().is_empty() {
        return Ok(None);
    }
    let message = irc::proto::Message::from_str(line)
        .map_err(|e| malformed(PLATFORM, format!("unparseable IRC line: {e}")))?;
    let nick = message.source_nickname().unwrap_or("").to_owned();
    Ok(Some(match message.command {
        irc::proto::Command::PRIVMSG(target, text) => IrcLine::Privmsg { nick, target, text },
        irc::proto::Command::PING(token, _) => IrcLine::Ping(token),
        _ => IrcLine::Other,
    }))
}

/// Format a `PRIVMSG` line with the `irc` crate (no trailing CRLF; the
/// transport adds it, mirroring Python `_encode_line` separation).
pub fn format_privmsg(target: &str, text: &str) -> String {
    // irc-proto Display terminates the line with CRLF; transports add
    // their own terminator, so trim it here (Python `_encode_line` split).
    irc::proto::Message::new(None, "PRIVMSG", vec![target, text])
        .map(|m| m.to_string())
        .unwrap_or_default()
        .trim_end_matches(['\r', '\n'])
        .to_owned()
}

/// Format a `PONG` reply line.
pub fn format_pong(token: &str) -> String {
    irc::proto::Message::new(None, "PONG", vec![token])
        .map(|m| m.to_string())
        .unwrap_or_default()
        .trim_end_matches(['\r', '\n'])
        .to_owned()
}

/// Payload bytes left in a 510-byte line after `PRIVMSG <target> :` + CRLF
/// (Python `_privmsg_budget`).
pub fn privmsg_budget(target: &str) -> usize {
    let overhead = format!("PRIVMSG {target} :").len() + 2;
    LINE_BUDGET.saturating_sub(overhead)
}

/// Chunk one paragraph to at most `limit` UTF-8 bytes, preferring the
/// last space past one third of the budget (Python `_chunk_paragraph`).
pub fn chunk_paragraph(paragraph: &str, limit: usize) -> Vec<String> {
    if limit == 0 {
        return vec![paragraph.to_owned()];
    }
    let byte_len = |chars: &[char]| chars.iter().map(|c| c.len_utf8()).sum::<usize>();
    let mut chunks = Vec::new();
    let mut rest: Vec<char> = paragraph.chars().collect();
    while !rest.is_empty() {
        if byte_len(&rest) <= limit {
            chunks.push(rest.iter().collect());
            break;
        }
        // Largest char prefix fitting the byte budget.
        let mut fit = 0usize;
        let mut used = 0usize;
        for (i, c) in rest.iter().enumerate() {
            used += c.len_utf8();
            if used > limit {
                break;
            }
            fit = i + 1;
        }
        if fit == 0 {
            // Single char wider than the budget: emit it anyway to progress.
            chunks.push(rest[0].to_string());
            rest.drain(..1);
            continue;
        }
        let prefix: String = rest[..fit].iter().collect();
        let last_space = prefix.rfind(' ').map(|pos| prefix[..pos].chars().count());
        let (take, skip_from) = match last_space {
            Some(space_chars) if space_chars > fit / 3 => {
                // Break at the space (Python keeps from the space, then lstrips).
                (space_chars, space_chars)
            }
            _ => (fit, fit),
        };
        let chunk: String = rest[..take]
            .iter()
            .collect::<String>()
            .trim_end()
            .to_owned();
        let mut remainder: Vec<char> = rest[skip_from..].to_vec();
        while remainder.first() == Some(&' ') {
            remainder.drain(..1);
        }
        if chunk.is_empty() {
            chunks.push(rest[..fit].iter().collect());
        } else {
            chunks.push(chunk);
        }
        rest = remainder;
    }
    chunks
}

/// Strip the basic Markdown the Python IRC adapter strips (subset:
/// bold/italic/code markers, heading hashes; links keep their label).
/// This is a documented subset of Python `_MARKDOWN_RULES`.
pub fn strip_markdown(text: &str) -> String {
    let mut out = text.to_owned();
    out = out.replace("**", "").replace("__", "").replace('`', "");
    // Single-asterisk emphasis: *word* -> word (simple paired removal).
    while let Some(start) = out.find('*') {
        match out[start + 1..].find('*') {
            Some(rel) => {
                let end = start + 1 + rel;
                let inner_start = start + 1;
                let inner: String = out[inner_start..end]
                    .chars()
                    .filter(|c| *c != '*')
                    .collect();
                out = format!("{}{}{}", &out[..start], inner, &out[end + 1..]);
            }
            None => break,
        }
    }
    let mut lines: Vec<String> = Vec::new();
    for line in out.lines() {
        let trimmed = line.trim_start();
        let stripped = trimmed
            .strip_prefix('#')
            .map(|rest| rest.trim_start_matches('#').trim_start())
            .unwrap_or(line);
        lines.push(link_label_only(stripped));
    }
    lines.join("\n")
}

fn link_label_only(text: &str) -> String {
    // [label](url) -> label
    let mut out = text.to_owned();
    while let Some(start) = out.find("](") {
        let label_start = out[..start].rfind('[');
        match (label_start, out[start..].find(')')) {
            (Some(ls), Some(rel_end)) => {
                let label = out[ls + 1..start].to_owned();
                let after = start + rel_end + 1;
                out = format!("{}{}{}", &out[..ls], label, &out[after..]);
            }
            _ => break,
        }
    }
    out
}

/// Split outbound content into IRC-safe text chunks for `target`
/// (Python `_split_message`): strip markdown, drop blank paragraphs,
/// chunk each to the PRIVMSG byte budget. Always at least one chunk.
pub fn split_message(content: &str, target: &str, max_length: usize) -> Vec<String> {
    let budget = privmsg_budget(target).min(max_length.max(1));
    let stripped = strip_markdown(content);
    let mut chunks: Vec<String> = stripped
        .split('\n')
        .filter(|p| !p.trim().is_empty())
        .flat_map(|p| chunk_paragraph(p.trim(), budget))
        .collect();
    if chunks.is_empty() {
        chunks.push(String::new());
    }
    chunks
}

/// Raw line transport seam for IRC.
#[async_trait::async_trait]
pub trait IrcLineTransport: Send + Sync {
    /// Send one protocol line (without CRLF; implementations terminate).
    async fn send_line(&self, line: &str) -> Result<(), String>;
    /// Yield the next received line (without CRLF), `None` at EOF/close.
    async fn next_line(&self) -> Option<String>;
    /// Release the connection. Default: no-op.
    async fn close(&self) {}
}

/// Test double: queued inbound lines, recorded outbound lines.
pub struct FakeIrcTransport {
    inbound: Mutex<VecDeque<String>>,
    sent: Mutex<Vec<String>>,
    fail_send: bool,
}

impl FakeIrcTransport {
    /// Fake preloaded with inbound raw lines.
    pub fn new(inbound: Vec<String>) -> Self {
        Self {
            inbound: Mutex::new(inbound.into()),
            sent: Mutex::new(Vec::new()),
            fail_send: false,
        }
    }

    /// Fake whose sends always fail.
    pub fn failing_send() -> Self {
        Self {
            inbound: Mutex::new(VecDeque::new()),
            sent: Mutex::new(Vec::new()),
            fail_send: true,
        }
    }

    /// Every sent line, in order.
    pub fn sent_lines(&self) -> Vec<String> {
        self.sent.lock().expect("lock").clone()
    }
}

#[async_trait::async_trait]
impl IrcLineTransport for FakeIrcTransport {
    async fn send_line(&self, line: &str) -> Result<(), String> {
        if self.fail_send {
            return Err("fake transport down".to_owned());
        }
        self.sent.lock().expect("lock").push(line.to_owned());
        Ok(())
    }

    async fn next_line(&self) -> Option<String> {
        self.inbound.lock().expect("lock").pop_front()
    }
}

/// Production plain-TCP line transport. Server/port are config values;
/// TLS is intentionally unsupported (returns an error at connect time
/// when `use_tls` is set — see unresolved).
pub struct TcpIrcTransport {
    server: String,
    port: u16,
    use_tls: bool,
    writer: tokio::sync::Mutex<Option<tokio::io::WriteHalf<tokio::net::TcpStream>>>,
    reader: tokio::sync::Mutex<
        Option<tokio::io::BufReader<tokio::io::ReadHalf<tokio::net::TcpStream>>>,
    >,
}

impl TcpIrcTransport {
    /// Transport to `server:port` from adapter config.
    pub fn new(server: &str, port: u16, use_tls: bool) -> Self {
        Self {
            server: server.to_owned(),
            port,
            use_tls,
            writer: tokio::sync::Mutex::new(None),
            reader: tokio::sync::Mutex::new(None),
        }
    }

    async fn ensure_connected(&self) -> Result<(), String> {
        if self.writer.lock().await.is_some() {
            return Ok(());
        }
        if self.use_tls {
            return Err("TLS IRC transport is not implemented in this crate".to_owned());
        }
        let stream = tokio::net::TcpStream::connect((self.server.as_str(), self.port))
            .await
            .map_err(|e| e.to_string())?;
        let (read, write) = tokio::io::split(stream);
        *self.reader.lock().await = Some(tokio::io::BufReader::new(read));
        *self.writer.lock().await = Some(write);
        Ok(())
    }
}

#[async_trait::async_trait]
impl IrcLineTransport for TcpIrcTransport {
    async fn send_line(&self, line: &str) -> Result<(), String> {
        use tokio::io::AsyncWriteExt;
        self.ensure_connected().await?;
        let mut guard = self.writer.lock().await;
        let writer = guard.as_mut().expect("connected above");
        writer
            .write_all(format!("{line}\r\n").as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        writer.flush().await.map_err(|e| e.to_string())
    }

    async fn next_line(&self) -> Option<String> {
        use tokio::io::AsyncBufReadExt;
        self.ensure_connected().await.ok()?;
        let mut guard = self.reader.lock().await;
        let reader = guard.as_mut()?;
        let mut buf = String::new();
        match reader.read_line(&mut buf).await {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(buf.trim_end_matches(['\r', '\n']).to_owned()),
        }
    }

    async fn close(&self) {
        self.writer.lock().await.take();
        self.reader.lock().await.take();
    }
}

/// IRC adapter configuration.
#[derive(Debug, Clone)]
pub struct IrcConfig {
    /// Server hostname (`IRC_SERVER`).
    pub server: Option<String>,
    /// Server port from config/env (`IRC_PORT`); no default is baked in.
    pub port: Option<u16>,
    /// Bot nickname (`IRC_NICKNAME`, default `hermes-bot` like Python).
    pub nickname: Option<String>,
    /// Default channel (`IRC_CHANNEL`).
    pub channel: Option<String>,
    /// Whether the connection should use TLS (default transport plain only).
    pub use_tls: bool,
    /// Outbound chunk cap in bytes/chars before PRIVMSG budgeting.
    pub max_message_length: usize,
}

impl Default for IrcConfig {
    fn default() -> Self {
        Self {
            server: None,
            port: None,
            nickname: None,
            channel: None,
            use_tls: false,
            max_message_length: LINE_BUDGET,
        }
    }
}

impl IrcConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            server: Some(resolve_setting(None, "IRC_SERVER", "")),
            port: std::env::var("IRC_PORT")
                .ok()
                .and_then(|v| v.trim().parse::<u16>().ok()),
            nickname: Some(resolve_setting(None, "IRC_NICKNAME", "hermes-bot")),
            channel: Some(resolve_setting(None, "IRC_CHANNEL", "")),
            use_tls: false,
            max_message_length: LINE_BUDGET,
        }
    }

    fn server(&self) -> String {
        resolve_setting(self.server.as_deref(), "IRC_SERVER", "")
    }

    fn port(&self) -> Option<u16> {
        self.port.or_else(|| {
            std::env::var("IRC_PORT")
                .ok()
                .and_then(|v| v.trim().parse::<u16>().ok())
        })
    }

    /// Human-readable reason no TCP connection could be opened, if any.
    /// (Injected transports do not need server/port; `send` only
    /// consults this for the TCP default via [`IrcConfig::tcp_transport`].)
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.server().is_empty() {
            Some("IRC_SERVER is not set".to_owned())
        } else if self.port().is_none() {
            Some("IRC_PORT is not set".to_owned())
        } else {
            None
        }
    }

    /// Build the default TCP transport from this config.
    pub fn tcp_transport(&self) -> Result<TcpIrcTransport, String> {
        match self.unavailable_reason() {
            Some(reason) => Err(reason),
            None => Ok(TcpIrcTransport::new(
                &self.server(),
                self.port().expect("checked above"),
                self.use_tls,
            )),
        }
    }
}

/// IRC adapter implementing the frozen F3a contract.
pub struct IrcAdapter {
    transport: Arc<dyn IrcLineTransport>,
    config: IrcConfig,
    inbox: Arc<Inbox>,
    closed: AtomicBool,
}

impl IrcAdapter {
    /// Adapter over the given line transport and config.
    pub fn new(transport: Arc<dyn IrcLineTransport>, config: IrcConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Parse one raw line and queue it when it is a PRIVMSG.
    /// `PING` lines are answered with `PONG` through the transport.
    pub async fn ingest_line(&self, raw: &str) -> Result<Option<InboundMessage>, AdapterError> {
        match parse_line(raw)? {
            Some(IrcLine::Ping(token)) => {
                let _ = self.transport.send_line(&format_pong(&token)).await;
                Ok(None)
            }
            Some(IrcLine::Privmsg { nick, target, text }) => {
                let msg = InboundMessage {
                    platform: PLATFORM.to_owned(),
                    chat_id: target,
                    user_id: nick,
                    text,
                    message_id: None,
                    timestamp: now_unix_secs(),
                };
                self.inbox.push(msg.clone());
                Ok(Some(msg))
            }
            _ => Ok(None),
        }
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for IrcAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "irc adapter shut down (not connected)".to_owned(),
            ));
        }
        let chunks = split_message(&msg.text, &msg.chat_id, self.config.max_message_length);
        for chunk in &chunks {
            let line = format_privmsg(&msg.chat_id, chunk);
            self.transport
                .send_line(&line)
                .await
                .map_err(|e| platform_error(PLATFORM, e))?;
        }
        Ok(now_millis_string())
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        if let Some(msg) = self.inbox.pop() {
            return Some(msg);
        }
        if self.closed.load(Ordering::Relaxed) {
            return None;
        }
        // Pull lines until a PRIVMSG or EOF (PINGs answered en route).
        // Parsed directly (not via ingest_line) so the message is
        // delivered exactly once: ingest_line queues for external feeders.
        for _ in 0..64 {
            let raw = self.transport.next_line().await?;
            match parse_line(&raw) {
                Ok(Some(IrcLine::Ping(token))) => {
                    let _ = self.transport.send_line(&format_pong(&token)).await;
                }
                Ok(Some(IrcLine::Privmsg { nick, target, text })) => {
                    return Some(InboundMessage {
                        platform: PLATFORM.to_owned(),
                        chat_id: target,
                        user_id: nick,
                        text,
                        message_id: None,
                        timestamp: now_unix_secs(),
                    });
                }
                Ok(_) => continue,
                Err(_) => continue, // unparseable line: skip, never panic
            }
        }
        None
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.transport.close().await;
        self.inbox.close();
        self.inbox.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> IrcConfig {
        IrcConfig {
            server: Some("irc.example.test".to_owned()),
            port: Some(6697),
            nickname: Some("hermes-bot".to_owned()),
            channel: Some("#hermes".to_owned()),
            use_tls: false,
            max_message_length: LINE_BUDGET,
        }
    }

    #[test]
    fn parse_privmsg_ping_and_other_lines() {
        let parsed = parse_line(":alice!alice@host.example PRIVMSG #chan :hello there")
            .expect("parse ok")
            .expect("line");
        assert_eq!(
            parsed,
            IrcLine::Privmsg {
                nick: "alice".to_owned(),
                target: "#chan".to_owned(),
                text: "hello there".to_owned(),
            }
        );
        // DM form: target is the bot nickname.
        let dm = parse_line(":bob!b@h PRIVMSG hermes-bot :hi bot")
            .expect("ok")
            .expect("line");
        assert_eq!(
            dm,
            IrcLine::Privmsg {
                nick: "bob".to_owned(),
                target: "hermes-bot".to_owned(),
                text: "hi bot".to_owned(),
            }
        );
        assert_eq!(
            parse_line("PING :abc123").expect("ok").expect("line"),
            IrcLine::Ping("abc123".to_owned())
        );
        assert_eq!(
            parse_line(":irc.example.test 001 hermes-bot :Welcome")
                .expect("ok")
                .expect("line"),
            IrcLine::Other
        );
        assert_eq!(parse_line("").expect("ok"), None);
        assert_eq!(parse_line("   \r\n").expect("ok"), None);
    }

    #[test]
    fn formatting_roundtrips_through_parser() {
        let line = format_privmsg("#chan", "hello world");
        assert_eq!(line, "PRIVMSG #chan :hello world");
        let parsed = parse_line(&line).expect("ok").expect("line");
        assert_eq!(
            parsed,
            IrcLine::Privmsg {
                nick: String::new(),
                target: "#chan".to_owned(),
                text: "hello world".to_owned(),
            }
        );
        assert_eq!(format_pong("tok42"), "PONG tok42");
    }

    #[test]
    fn budget_and_splitting_match_python_accounting() {
        // "PRIVMSG #chan :" is 15 chars + 2 CRLF -> 510-17 = 493.
        assert_eq!(privmsg_budget("#chan"), 493);
        let chunks = split_message("hello\n\nworld", "#chan", LINE_BUDGET);
        assert_eq!(chunks, vec!["hello".to_owned(), "world".to_owned()]);

        let long = "word ".repeat(400);
        let chunks = split_message(&long, "#chan", LINE_BUDGET);
        assert!(chunks.len() > 1);
        for c in &chunks {
            assert!(
                format_privmsg("#chan", c).len() + 2 <= 512,
                "line too long: {}",
                c.len()
            );
        }
        // Empty/whitespace content still yields the single empty chunk.
        assert_eq!(
            split_message("   \n\n  ", "#chan", LINE_BUDGET),
            vec![String::new()]
        );
        // UTF-8 safety: multibyte text splits on char boundaries.
        let unicode = "héllo🌍".repeat(200);
        for c in split_message(&unicode, "#chan", 64) {
            assert!(
                c.len() <= 64 + 4,
                "chunk over budget by more than one char: {}",
                c.len()
            );
        }
    }

    #[test]
    fn markdown_subset_stripping() {
        assert_eq!(strip_markdown("**bold** and `code`"), "bold and code");
        assert_eq!(strip_markdown("## Heading"), "Heading");
        assert_eq!(
            strip_markdown("see [docs](https://x.test) now"),
            "see docs now"
        );
    }

    #[tokio::test]
    async fn send_splits_and_privmsgs_via_transport() {
        let fake = Arc::new(FakeIrcTransport::new(vec![]));
        let adapter = IrcAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&OutboundMessage {
                chat_id: "#chan".to_owned(),
                text: "hello irc".to_owned(),
                reply_to: None,
            })
            .await
            .expect("send ok");
        assert!(
            !receipt.is_empty(),
            "receipt is the ms timestamp like Python _ms_id"
        );
        assert_eq!(
            fake.sent_lines(),
            vec!["PRIVMSG #chan :hello irc".to_owned()]
        );
    }

    #[tokio::test]
    async fn send_failure_maps_to_platform_error() {
        let fake = Arc::new(FakeIrcTransport::failing_send());
        let adapter = IrcAdapter::new(fake, cfg());
        let err = adapter
            .send(&OutboundMessage {
                chat_id: "#chan".to_owned(),
                text: "x".to_owned(),
                reply_to: None,
            })
            .await
            .expect_err("must fail");
        assert!(
            matches!(err, AdapterError::Platform { .. })
                && err.to_string().contains("fake transport down")
        );
    }

    #[tokio::test]
    async fn next_inbound_parses_skips_and_answers_ping() {
        let fake = Arc::new(FakeIrcTransport::new(vec![
            "PING :tok-1".to_owned(),
            ":irc.test 001 hermes-bot :Welcome".to_owned(),
            ":alice!a@h PRIVMSG #chan :first real".to_owned(),
            ":bob!b@h PRIVMSG #chan :second".to_owned(),
        ]));
        let adapter = IrcAdapter::new(fake.clone(), cfg());
        let first = adapter.next_inbound().await.expect("first privmsg");
        assert_eq!(first.platform, "irc");
        assert_eq!(first.chat_id, "#chan");
        assert_eq!(first.user_id, "alice");
        assert_eq!(first.text, "first real");
        assert!(
            fake.sent_lines().iter().any(|l| l == "PONG tok-1"),
            "PING must be answered: {:?}",
            fake.sent_lines()
        );
        let second = adapter.next_inbound().await.expect("second privmsg");
        assert_eq!(second.text, "second");
        assert!(
            adapter.next_inbound().await.is_none(),
            "EOF after queued lines"
        );
    }

    #[tokio::test]
    async fn shutdown_blocks_send_and_ingest_line_answers_ping() {
        let fake = Arc::new(FakeIrcTransport::new(vec![]));
        let adapter = IrcAdapter::new(fake.clone(), cfg());
        assert!(adapter.ingest_line("PING :zz").await.expect("ok").is_none());
        assert_eq!(fake.sent_lines(), vec!["PONG zz".to_owned()]);
        let msg = adapter
            .ingest_line(":carol!c@h PRIVMSG #chan :queued")
            .await
            .expect("ok")
            .expect("queued");
        assert_eq!(msg.user_id, "carol");
        adapter.shutdown().await;
        assert!(matches!(
            adapter
                .send(&OutboundMessage {
                    chat_id: "#chan".to_owned(),
                    text: "late".to_owned(),
                    reply_to: None
                })
                .await,
            Err(AdapterError::Unavailable(_))
        ));
    }

    #[test]
    fn tcp_config_requires_server_and_port_from_config() {
        let bare = IrcConfig::default();
        assert!(
            bare.unavailable_reason()
                .expect("reason")
                .contains("IRC_SERVER")
        );
        let mut no_port = cfg();
        no_port.port = None;
        // from_env may or may not carry IRC_PORT in the test env; the
        // explicit-field path must report the missing port when env is unset.
        if std::env::var("IRC_PORT").is_err() {
            assert!(
                no_port
                    .unavailable_reason()
                    .expect("reason")
                    .contains("IRC_PORT")
            );
        }
        assert!(cfg().unavailable_reason().is_none());
        assert!(cfg().tcp_transport().is_ok());
        assert!(bare.tcp_transport().is_err());
    }
}
