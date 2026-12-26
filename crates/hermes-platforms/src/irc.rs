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
//! The legacy raw line transport remains an injected seam ([`IrcLineTransport`]):
//! tests use [`FakeIrcTransport`]; [`TcpIrcTransport`] remains for legacy
//! plain-TCP callers. Production connections use [`IrcAdapter::for_client`]
//! and [`IrcAdapter::run_irc_loop`], backed by the `irc` crate with `tls-rust`
//! (rustls certificate and hostname validation enabled). Plaintext connections
//! are permitted only for literal loopback IP addresses (`127.0.0.1` / `::1`).

use crate::common::{
    Inbox, malformed, next_counter, now_millis_string, now_unix_secs, platform_error,
    resolve_setting,
};
use futures_util::StreamExt as _;
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use std::collections::VecDeque;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, watch};

/// Platform id for this adapter.
pub const PLATFORM: &str = "irc";

/// Raw IRC line-count budget: a line incl. CRLF is at most 512 bytes in
/// the Python adapter's accounting (510 before CRLF).
pub const LINE_BUDGET: usize = 510;

/// Default IRC TLS port.
pub const DEFAULT_PORT: u16 = 6697;

/// Default bot nickname.
pub const DEFAULT_NICKNAME: &str = "hermes-bot";

/// Default outbound chunk cap before the 510-byte IRC wire-line budget.
pub const DEFAULT_MAX_MESSAGE_LENGTH: usize = 450;

/// Default flood-protection pause between consecutive outbound chunks.
pub const DEFAULT_FLOOD_DELAY: Duration = Duration::from_millis(300);

/// Default deadline for connect + registration (`001` welcome).
pub const DEFAULT_REGISTER_TIMEOUT: Duration = Duration::from_secs(30);

const DEFAULT_BACKOFF_INITIAL: Duration = Duration::from_secs(2);
const DEFAULT_BACKOFF_MAX: Duration = Duration::from_secs(60);
const EVENT_QUEUE_CAPACITY: usize = 1000;
const OUTBOUND_CHANNEL_CAPACITY: usize = 64;
const SEND_TIMEOUT: Duration = Duration::from_secs(30);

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

/// Reject empty values or routing tokens containing whitespace, CR, LF, NUL,
/// or other control characters (prevents IRC command injection).
pub fn validate_routing_token(value: &str, field: &str) -> Result<(), String> {
    if value.is_empty() {
        return Err(format!("irc {field} must not be empty"));
    }
    if value
        .chars()
        .any(|c| c.is_whitespace() || matches!(c, '\r' | '\n' | '\0') || c.is_control())
    {
        return Err(format!(
            "irc {field} must not contain whitespace, CR, LF, NUL, or control characters"
        ));
    }
    Ok(())
}

/// Reject passwords containing CR, LF, or NUL (never echoes the password).
pub fn validate_password(password: &str) -> Result<(), &'static str> {
    if password.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
        return Err("irc password must not contain CR, LF, or NUL");
    }
    Ok(())
}

/// True only when `host` is a literal loopback IP address (`127.0.0.0/8` or
/// `::1`, optionally bracketed for IPv6). Hostnames like `localhost` return `false`.
pub fn is_literal_loopback(host: &str) -> bool {
    let trimmed = host.trim();
    let unwrapped = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    unwrapped
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn unbracket_ipv6_loopback(host: &str) -> &str {
    if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        && inner
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback())
    {
        return inner;
    }
    host
}

fn nonempty_password(password: Option<&str>) -> Option<String> {
    password
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn build_alt_nicks(primary: &str) -> Vec<String> {
    ["_", "__", "1", "2", "3"]
        .iter()
        .map(|suffix| format!("{primary}{suffix}"))
        .collect()
}

fn tag_value<'a>(tags: Option<&'a [irc::proto::message::Tag]>, key: &str) -> Option<&'a str> {
    tags?.iter().find_map(|tag| {
        if tag.0.eq_ignore_ascii_case(key) {
            tag.1.as_deref().map(str::trim).filter(|v| !v.is_empty())
        } else {
            None
        }
    })
}

/// Classify an inbound `irc::proto::Message` `PRIVMSG` for routing and admission.
///
/// - Self echoes (sender equals `active_nick`, case-insensitive) are dropped.
/// - Target equal to `active_nick` (case-insensitive) becomes [`Kind::Dm`] routed
///   to the **sender nickname** (preserving sender casing).
/// - Target equal to `configured_channel` (case-insensitive) becomes [`Kind::Group`]
///   routed to `configured_channel`.
/// - Any other target is dropped.
/// - When an IRCv3 `account` tag is present (and not `"*"`), `user_id` is its
///   lowercased value. Without an `account` tag, remote servers (`!is_loopback`)
///   fail closed and drop the message; controlled loopback tests fall back to the
///   lowercased sender nickname.
/// - When an IRCv3 `msgid` tag is present, it is used as the stable `event_id` and
///   `message_id`; otherwise a unique live-line `event_id` is synthesized.
pub fn parse_irc_privmsg(
    message: &irc::proto::Message,
    active_nick: &str,
    configured_channel: &str,
    is_loopback: bool,
) -> Option<Event> {
    let irc::proto::Command::PRIVMSG(target, text) = &message.command else {
        return None;
    };
    let sender_nick = message.source_nickname()?;
    if validate_routing_token(sender_nick, "sender").is_err() {
        return None;
    }
    if sender_nick.eq_ignore_ascii_case(active_nick) {
        return None;
    }
    let (kind, chat_id) = if target.eq_ignore_ascii_case(active_nick) {
        (Kind::Dm, sender_nick.to_owned())
    } else if target.eq_ignore_ascii_case(configured_channel) {
        (Kind::Group, configured_channel.to_owned())
    } else {
        return None;
    };
    let tags = message.tags.as_deref();
    let user_id = match tag_value(tags, "account")
        .filter(|v| *v != "*")
        .map(str::to_ascii_lowercase)
    {
        Some(account) => account,
        None if is_loopback => sender_nick.to_ascii_lowercase(),
        None => return None,
    };
    let msgid = tag_value(tags, "msgid");
    let (event_id, message_id) = match msgid {
        Some(id) => (id.to_owned(), Some(id.to_owned())),
        None => (
            format!("irc-live-{}-{}", now_millis_string(), next_counter()),
            None,
        ),
    };
    Some(Event {
        msg: InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: chat_id.clone(),
            user_id,
            text: text.clone(),
            message_id,
            timestamp: now_unix_secs(),
        },
        route: Route {
            chat: chat_id,
            kind,
            thread: None,
            scope: None,
        },
        event_id,
        files: Vec::new(),
        addressed: true,
        callback: None,
        bot: false,
    })
}

/// Configuration for the production `irc`-crate client worker.
#[derive(Clone)]
pub struct IrcClientConfig {
    /// Server hostname or literal IP address (`IRC_SERVER`).
    pub server: String,
    /// Server port (`IRC_PORT`, default [`DEFAULT_PORT`]).
    pub port: u16,
    /// Bot nickname (`IRC_NICKNAME`, default [`DEFAULT_NICKNAME`]).
    pub nickname: String,
    /// Channel to join and route group messages from (`IRC_CHANNEL`).
    pub channel: String,
    /// Use rustls TLS with certificate and hostname verification.
    /// Plaintext is permitted only for literal loopback IPs.
    pub use_tls: bool,
    /// Optional server password (`PASS`). Honored only when `use_tls` is `true`.
    pub server_password: Option<String>,
    /// Optional NickServ password (`NICKSERV IDENTIFY`). Honored only when `use_tls` is `true`.
    pub nickserv_password: Option<String>,
    /// Outbound chunk cap before the 510-byte IRC wire-line budget.
    pub max_message_length: usize,
}

impl fmt::Debug for IrcClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrcClientConfig")
            .field("server", &self.server)
            .field("port", &self.port)
            .field("nickname", &self.nickname)
            .field("channel", &self.channel)
            .field("use_tls", &self.use_tls)
            .field(
                "server_password",
                &self.server_password.as_ref().map(|_| "[redacted]"),
            )
            .field(
                "nickserv_password",
                &self.nickserv_password.as_ref().map(|_| "[redacted]"),
            )
            .field("max_message_length", &self.max_message_length)
            .finish()
    }
}

impl IrcClientConfig {
    /// Validate routing tokens, port, passwords, and plaintext TLS policy.
    /// Errors are fixed strings that never embed credentials.
    pub fn validate(&self) -> Result<(), &'static str> {
        if validate_routing_token(&self.server, "server").is_err() {
            return Err("irc server is empty or contains invalid characters");
        }
        if validate_routing_token(&self.channel, "channel").is_err() {
            return Err("irc channel is empty or contains invalid characters");
        }
        if validate_routing_token(&self.nickname, "nickname").is_err() {
            return Err("irc nickname is empty or contains invalid characters");
        }
        if self.port == 0 {
            return Err("irc port must be 1..65535");
        }
        if let Some(ref pw) = self.server_password {
            validate_password(pw)?;
        }
        if let Some(ref pw) = self.nickserv_password {
            validate_password(pw)?;
        }
        if !self.use_tls && !is_literal_loopback(&self.server) {
            return Err("irc plaintext connections are only permitted for literal loopback IPs");
        }
        Ok(())
    }
}

#[derive(Default)]
struct CapState {
    offered_account_tag: bool,
    offered_message_tags: bool,
    req_sent: bool,
    requested_multiple: bool,
    retried_account_only: bool,
    ended: bool,
    account_tag_acked: bool,
}

impl CapState {
    fn extract_payload<'a>(p1: Option<&'a str>, p2: Option<&'a str>) -> (bool, &'a str) {
        if p1 == Some("*")
            && let Some(caps) = p2
        {
            (true, caps)
        } else if let Some(caps) = p2 {
            (false, caps)
        } else if let Some(caps) = p1 {
            (false, caps)
        } else {
            (false, "")
        }
    }

    fn cap_name(token: &str) -> &str {
        token.split_once('=').map_or(token, |(name, _)| name)
    }

    fn handle(
        &mut self,
        sender: &irc::client::Sender,
        subcmd: &irc::proto::CapSubCommand,
        p1: Option<&str>,
        p2: Option<&str>,
        is_loopback: bool,
    ) -> Result<(), String> {
        use irc::proto::{CapSubCommand, Capability, Command};
        let (has_more, payload) = Self::extract_payload(p1, p2);
        match subcmd {
            CapSubCommand::LS => {
                for raw in payload.split_ascii_whitespace() {
                    let name = Self::cap_name(raw);
                    if name.eq_ignore_ascii_case("account-tag") {
                        self.offered_account_tag = true;
                    } else if name.eq_ignore_ascii_case("message-tags") {
                        self.offered_message_tags = true;
                    }
                }
                if !has_more && !self.req_sent {
                    let mut req: Vec<Capability> = Vec::new();
                    if self.offered_account_tag {
                        req.push(Capability::AccountTag);
                    }
                    if self.offered_message_tags {
                        req.push(Capability::Custom("message-tags"));
                    }
                    if !req.is_empty() {
                        self.requested_multiple = req.len() > 1;
                        sender
                            .send_cap_req(&req)
                            .map_err(|e| format!("irc CAP REQ send failed: {e}"))?;
                        self.req_sent = true;
                    } else if !self.ended {
                        sender
                            .send(Command::CAP(None, CapSubCommand::END, None, None))
                            .map_err(|e| format!("irc CAP END send failed: {e}"))?;
                        self.ended = true;
                        if !is_loopback {
                            eprintln!(
                                "hermes-agent gateway: irc server did not advertise account-tag capability"
                            );
                        }
                    }
                }
            }
            CapSubCommand::ACK => {
                for raw in payload.split_ascii_whitespace() {
                    if Self::cap_name(raw).eq_ignore_ascii_case("account-tag") {
                        self.account_tag_acked = true;
                    }
                }
                if !has_more && !self.ended {
                    sender
                        .send(Command::CAP(None, CapSubCommand::END, None, None))
                        .map_err(|e| format!("irc CAP END send failed: {e}"))?;
                    self.ended = true;
                }
            }
            CapSubCommand::NAK if !has_more && !self.ended => {
                if self.requested_multiple && self.offered_account_tag && !self.retried_account_only
                {
                    self.retried_account_only = true;
                    sender
                        .send_cap_req(&[Capability::AccountTag])
                        .map_err(|e| format!("irc CAP REQ retry send failed: {e}"))?;
                } else {
                    sender
                        .send(Command::CAP(None, CapSubCommand::END, None, None))
                        .map_err(|e| format!("irc CAP END send failed: {e}"))?;
                    self.ended = true;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

struct EventQueue {
    state: Mutex<EventQueueState>,
    capacity: usize,
    changed: tokio::sync::Notify,
}

struct EventQueueState {
    queue: VecDeque<Event>,
    closed: bool,
}

impl EventQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(EventQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            capacity: capacity.max(1),
            changed: tokio::sync::Notify::new(),
        }
    }

    fn push(&self, event: Event) -> bool {
        {
            let mut state = self.state.lock().expect("event queue lock");
            if state.closed {
                return false;
            }
            while state.queue.len() >= self.capacity {
                state.queue.pop_front();
            }
            state.queue.push_back(event);
        }
        self.changed.notify_one();
        true
    }

    async fn next(&self) -> Option<Event> {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            {
                let mut state = self.state.lock().expect("event queue lock");
                if let Some(event) = state.queue.pop_front() {
                    return Some(event);
                }
                if state.closed {
                    return None;
                }
            }
            notified.await;
        }
    }

    fn close(&self) {
        {
            let mut state = self.state.lock().expect("event queue lock");
            state.closed = true;
        }
        self.changed.notify_waiters();
    }

    fn clear(&self) {
        self.state.lock().expect("event queue lock").queue.clear();
    }
}

struct OutboundItem {
    command: irc::proto::Command,
    ack: oneshot::Sender<Result<(), String>>,
}

struct LiveState {
    session: Option<mpsc::Sender<OutboundItem>>,
    active_nick: String,
}

struct LiveSessionGuard<'a> {
    adapter: &'a IrcAdapter,
    installed: bool,
}

impl Drop for LiveSessionGuard<'_> {
    fn drop(&mut self) {
        if self.installed {
            self.adapter.clear_live_session();
        }
    }
}

async fn wait_for_close(close_rx: &mut watch::Receiver<bool>) {
    loop {
        if *close_rx.borrow() {
            return;
        }
        if close_rx.changed().await.is_err() {
            return;
        }
    }
}

fn backoff_delay(base: Duration, max: Duration) -> Duration {
    let clamped = base.min(max);
    let mut byte = [0u8; 1];
    let jitter_frac = if getrandom::fill(&mut byte).is_ok() {
        (f64::from(byte[0]) / 255.0) * 0.2
    } else {
        0.0
    };
    let jitter = clamped.mul_f64(jitter_frac);
    (clamped + jitter).min(max)
}

/// IRC adapter implementing the frozen F3a contract.
///
/// Supports both the legacy injected [`IrcLineTransport`] mode ([`IrcAdapter::new`])
/// and the production `irc`-crate client mode ([`IrcAdapter::for_client`] driven by
/// [`IrcAdapter::run_irc_loop`]).
pub struct IrcAdapter {
    transport: Option<Arc<dyn IrcLineTransport>>,
    config: IrcConfig,
    client_config: Option<IrcClientConfig>,
    inbox: Arc<Inbox>,
    events: Arc<EventQueue>,
    live: Mutex<LiveState>,
    closed: AtomicBool,
    close_tx: watch::Sender<bool>,
    flood_delay: Duration,
    register_timeout: Duration,
    backoff_initial: Duration,
    backoff_max: Duration,
}

impl IrcAdapter {
    /// Adapter over the given legacy line transport and config.
    pub fn new(transport: Arc<dyn IrcLineTransport>, config: IrcConfig) -> Self {
        let (close_tx, _) = watch::channel(false);
        Self {
            transport: Some(transport),
            config,
            client_config: None,
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            live: Mutex::new(LiveState {
                session: None,
                active_nick: String::new(),
            }),
            closed: AtomicBool::new(false),
            close_tx,
            flood_delay: DEFAULT_FLOOD_DELAY,
            register_timeout: DEFAULT_REGISTER_TIMEOUT,
            backoff_initial: DEFAULT_BACKOFF_INITIAL,
            backoff_max: DEFAULT_BACKOFF_MAX,
        }
    }

    /// Adapter configured for the production `irc`-crate client worker.
    /// Call [`IrcAdapter::run_irc_loop`] from a background worker task.
    pub fn for_client(config: IrcClientConfig) -> Self {
        let (close_tx, _) = watch::channel(false);
        let initial_nick = config.nickname.clone();
        let legacy = IrcConfig {
            server: Some(config.server.clone()),
            port: Some(config.port),
            nickname: Some(config.nickname.clone()),
            channel: Some(config.channel.clone()),
            use_tls: config.use_tls,
            max_message_length: config.max_message_length,
        };
        Self {
            transport: None,
            config: legacy,
            client_config: Some(config),
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            live: Mutex::new(LiveState {
                session: None,
                active_nick: initial_nick,
            }),
            closed: AtomicBool::new(false),
            close_tx,
            flood_delay: DEFAULT_FLOOD_DELAY,
            register_timeout: DEFAULT_REGISTER_TIMEOUT,
            backoff_initial: DEFAULT_BACKOFF_INITIAL,
            backoff_max: DEFAULT_BACKOFF_MAX,
        }
    }

    /// Override the flood-protection pause between outbound chunks (default 300 ms).
    pub fn with_flood_delay(mut self, delay: Duration) -> Self {
        self.flood_delay = delay;
        self
    }

    /// Override the connect + registration (`001` welcome) deadline (default 30 s).
    pub fn with_register_timeout(mut self, timeout: Duration) -> Self {
        self.register_timeout = timeout;
        self
    }

    /// Override the reconnect backoff range (default 2 s..60 s).
    pub fn with_reconnect_backoff(mut self, initial: Duration, max: Duration) -> Self {
        self.backoff_initial = initial;
        self.backoff_max = max.max(initial);
        self
    }

    /// Currently tracked IRC nickname (updated on `001`, `433` fallback, and `NICK`).
    pub fn active_nickname(&self) -> String {
        self.live.lock().expect("irc live lock").active_nick.clone()
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    fn current_sender(&self) -> Option<mpsc::Sender<OutboundItem>> {
        self.live.lock().expect("irc live lock").session.clone()
    }

    fn install_live_session(&self, tx: mpsc::Sender<OutboundItem>, nick: &str) {
        let mut state = self.live.lock().expect("irc live lock");
        state.session = Some(tx);
        state.active_nick = nick.to_owned();
    }

    fn set_active_nick(&self, nick: &str) {
        self.live.lock().expect("irc live lock").active_nick = nick.to_owned();
    }

    fn clear_live_session(&self) {
        self.live.lock().expect("irc live lock").session = None;
    }

    fn close_queues(&self) {
        self.closed.store(true, Ordering::Relaxed);
        let _ = self.close_tx.send(true);
        self.clear_live_session();
        self.inbox.close();
        self.events.close();
    }

    /// Run the production `irc`-crate client loop with automatic reconnect and
    /// bounded backoff until `quiesce` or `shutdown` is called.
    pub async fn run_irc_loop(self: &Arc<Self>) {
        let Some(config) = self.client_config.clone() else {
            eprintln!("hermes-agent gateway: irc client loop started without client config");
            self.close_queues();
            return;
        };
        if let Err(reason) = config.validate() {
            eprintln!("hermes-agent gateway: irc client refused: {reason}");
            self.close_queues();
            return;
        }
        if !config.use_tls
            && (nonempty_password(config.server_password.as_deref()).is_some()
                || nonempty_password(config.nickserv_password.as_deref()).is_some())
        {
            eprintln!(
                "hermes-agent gateway: irc ignoring server/NickServ passwords on plaintext loopback connection"
            );
        }

        let mut close_rx = self.close_tx.subscribe();
        let mut backoff = self.backoff_initial;
        let mut last_error: Option<String> = None;

        loop {
            if self.closed.load(Ordering::Relaxed) || *close_rx.borrow() {
                break;
            }
            let outcome = self.run_connection_once(&config, &mut close_rx).await;
            if self.closed.load(Ordering::Relaxed) || *close_rx.borrow() {
                break;
            }
            match outcome {
                Ok(true) => {
                    backoff = self.backoff_initial;
                    last_error = None;
                }
                Ok(false) => {
                    let text = "irc connection closed before 001 welcome".to_owned();
                    if last_error.as_deref() != Some(text.as_str()) {
                        eprintln!("hermes-agent gateway: {text}");
                        last_error = Some(text);
                    }
                }
                Err(text) => {
                    if last_error.as_deref() != Some(text.as_str()) {
                        eprintln!("hermes-agent gateway: irc error: {text}");
                        last_error = Some(text);
                    }
                }
            }
            let delay = backoff_delay(backoff, self.backoff_max);
            backoff = backoff.saturating_mul(2).min(self.backoff_max);
            tokio::select! {
                _ = wait_for_close(&mut close_rx) => break,
                _ = tokio::time::sleep(delay) => {}
            }
        }
    }

    async fn run_connection_once(
        &self,
        config: &IrcClientConfig,
        close_rx: &mut watch::Receiver<bool>,
    ) -> Result<bool, String> {
        use irc::proto::{Command, NegotiationVersion, Response};

        let is_loopback = is_literal_loopback(&config.server);
        let connect_host = unbracket_ipv6_loopback(&config.server);
        let irc_cfg = irc::client::data::Config {
            nickname: Some(config.nickname.clone()),
            alt_nicks: build_alt_nicks(&config.nickname),
            username: Some(config.nickname.clone()),
            realname: Some(config.nickname.clone()),
            server: Some(connect_host.to_owned()),
            port: Some(config.port),
            // Passwords are sent explicitly only when use_tls is true.
            password: None,
            nick_password: None,
            use_tls: Some(config.use_tls),
            dangerously_accept_invalid_certs: Some(false),
            // JOIN is sent explicitly only after 001 welcome.
            channels: Vec::new(),
            ..irc::client::data::Config::default()
        };

        let mut client = tokio::select! {
            _ = wait_for_close(close_rx) => return Ok(false),
            res = tokio::time::timeout(
                self.register_timeout,
                irc::client::Client::from_config(irc_cfg),
            ) => res
                .map_err(|_| "irc connect timed out".to_owned())?
                .map_err(|e| format!("irc connect failed: {e}"))?,
        };
        let irc_sender = client.sender();
        let mut stream = client
            .stream()
            .map_err(|e| format!("irc stream setup failed: {e}"))?;

        let server_password = config
            .use_tls
            .then(|| nonempty_password(config.server_password.as_deref()))
            .flatten();
        let nickserv_password = config
            .use_tls
            .then(|| nonempty_password(config.nickserv_password.as_deref()))
            .flatten();

        irc_sender
            .send_cap_ls(NegotiationVersion::V302)
            .map_err(|e| format!("irc CAP LS send failed: {e}"))?;
        if let Some(ref pw) = server_password {
            irc_sender
                .send(Command::PASS(pw.clone()))
                .map_err(|e| format!("irc PASS send failed: {e}"))?;
        }
        irc_sender
            .send(Command::NICK(config.nickname.clone()))
            .map_err(|e| format!("irc NICK send failed: {e}"))?;
        irc_sender
            .send(Command::USER(
                config.nickname.clone(),
                "0".to_owned(),
                config.nickname.clone(),
            ))
            .map_err(|e| format!("irc USER send failed: {e}"))?;

        let (out_tx, mut out_rx) = mpsc::channel::<OutboundItem>(OUTBOUND_CHANNEL_CAPACITY);
        let mut session_guard = LiveSessionGuard {
            adapter: self,
            installed: false,
        };
        let register_deadline = tokio::time::Instant::now() + self.register_timeout;
        let mut registered = false;
        let mut caps = CapState::default();
        let mut active_nick = config.nickname.clone();
        self.set_active_nick(&active_nick);

        loop {
            if self.closed.load(Ordering::Relaxed) || *close_rx.borrow() {
                break;
            }
            let next_item = if registered {
                tokio::select! {
                    _ = wait_for_close(close_rx) => break,
                    outbound = out_rx.recv() => {
                        match outbound {
                            Some(item) => {
                                let res = irc_sender
                                    .send(item.command)
                                    .map_err(|e| format!("irc send failed: {e}"));
                                let failed = res.is_err();
                                let _ = item.ack.send(res);
                                if failed {
                                    return Err("irc outgoing channel closed".to_owned());
                                }
                                continue;
                            }
                            None => break,
                        }
                    }
                    item = stream.next() => item,
                }
            } else {
                tokio::select! {
                    _ = wait_for_close(close_rx) => break,
                    _ = tokio::time::sleep_until(register_deadline) => {
                        return Err("irc registration timed out waiting for 001 welcome".to_owned());
                    }
                    item = stream.next() => item,
                }
            };

            let Some(result) = next_item else {
                return Ok(registered);
            };
            let message = result.map_err(|e| format!("irc read error: {e}"))?;

            // Track nick fallbacks performed automatically by the irc crate on 433/432.
            let crate_nick = client.current_nickname();
            if !registered && !crate_nick.is_empty() && crate_nick != active_nick {
                active_nick = crate_nick.to_owned();
                self.set_active_nick(&active_nick);
            }

            match &message.command {
                Command::CAP(_, subcmd, p1, p2) if !registered => {
                    caps.handle(
                        &irc_sender,
                        subcmd,
                        p1.as_deref(),
                        p2.as_deref(),
                        is_loopback,
                    )?;
                }
                Command::Response(Response::RPL_WELCOME, args) if !registered => {
                    if let Some(confirmed) = args.first().map(|s| s.trim())
                        && validate_routing_token(confirmed, "nickname").is_ok()
                    {
                        active_nick = confirmed.to_owned();
                    } else {
                        let fallback = client.current_nickname();
                        if !fallback.is_empty() {
                            active_nick = fallback.to_owned();
                        }
                    }
                    self.set_active_nick(&active_nick);
                    if !is_loopback && !caps.account_tag_acked {
                        eprintln!(
                            "hermes-agent gateway: irc server did not enable account-tag capability; \
                             remote messages without authenticated account tags will be dropped"
                        );
                    }
                    if let Some(ref pw) = nickserv_password {
                        irc_sender
                            .send(Command::NICKSERV(vec!["IDENTIFY".to_owned(), pw.clone()]))
                            .map_err(|e| format!("irc NickServ IDENTIFY send failed: {e}"))?;
                    }
                    irc_sender
                        .send(Command::JOIN(config.channel.clone(), None, None))
                        .map_err(|e| format!("irc JOIN send failed: {e}"))?;
                    if self.closed.load(Ordering::Relaxed) || *close_rx.borrow() {
                        break;
                    }
                    self.install_live_session(out_tx.clone(), &active_nick);
                    session_guard.installed = true;
                    registered = true;
                }
                Command::NICK(new_nick) => {
                    if let Some(src) = message.source_nickname()
                        && src.eq_ignore_ascii_case(&active_nick)
                        && validate_routing_token(new_nick, "nickname").is_ok()
                    {
                        active_nick = new_nick.clone();
                        self.set_active_nick(&active_nick);
                    }
                }
                Command::PRIVMSG(_, _) if registered => {
                    if let Some(event) =
                        parse_irc_privmsg(&message, &active_nick, &config.channel, is_loopback)
                        && self.inbox.push(event.msg.clone())
                    {
                        self.events.push(event);
                    }
                }
                _ => {}
            }
        }
        Ok(registered)
    }

    /// Parse one raw line and queue it when it is a PRIVMSG.
    /// `PING` lines are answered with `PONG` through the transport.
    pub async fn ingest_line(&self, raw: &str) -> Result<Option<InboundMessage>, AdapterError> {
        match parse_line(raw)? {
            Some(IrcLine::Ping(token)) => {
                if let Some(transport) = &self.transport {
                    let _ = transport.send_line(&format_pong(&token)).await;
                }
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
                if self.inbox.push(msg.clone()) {
                    self.events.push(Event::legacy(msg.clone()));
                }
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
        validate_routing_token(&msg.chat_id, "target").map_err(|e| platform_error(PLATFORM, e))?;
        let max_len = self
            .client_config
            .as_ref()
            .map_or(self.config.max_message_length, |c| c.max_message_length);
        let chunks = split_message(&msg.text, &msg.chat_id, max_len);

        if self.client_config.is_some() {
            let tx = self.current_sender().ok_or_else(|| {
                AdapterError::Unavailable("irc adapter is not connected".to_owned())
            })?;
            for (idx, chunk) in chunks.iter().enumerate() {
                if idx > 0 && !self.flood_delay.is_zero() {
                    tokio::time::sleep(self.flood_delay).await;
                    if self.closed.load(Ordering::Relaxed) {
                        return Err(AdapterError::Unavailable(
                            "irc adapter shut down (not connected)".to_owned(),
                        ));
                    }
                }
                let (ack_tx, ack_rx) = oneshot::channel();
                let item = OutboundItem {
                    command: irc::proto::Command::PRIVMSG(msg.chat_id.clone(), chunk.clone()),
                    ack: ack_tx,
                };
                tokio::time::timeout(SEND_TIMEOUT, tx.send(item))
                    .await
                    .map_err(|_| AdapterError::Unavailable("irc send timed out".to_owned()))?
                    .map_err(|_| AdapterError::Unavailable("irc connection closed".to_owned()))?;
                let result = tokio::time::timeout(SEND_TIMEOUT, ack_rx)
                    .await
                    .map_err(|_| AdapterError::Unavailable("irc send timed out".to_owned()))?
                    .map_err(|_| AdapterError::Unavailable("irc connection closed".to_owned()))?;
                result.map_err(|e| platform_error(PLATFORM, e))?;
            }
            return Ok(now_millis_string());
        }

        let transport = self
            .transport
            .as_ref()
            .ok_or_else(|| AdapterError::Unavailable("irc transport not configured".to_owned()))?;
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx > 0 && !self.flood_delay.is_zero() {
                tokio::time::sleep(self.flood_delay).await;
                if self.closed.load(Ordering::Relaxed) {
                    return Err(AdapterError::Unavailable(
                        "irc adapter shut down (not connected)".to_owned(),
                    ));
                }
            }
            let line = format_privmsg(&msg.chat_id, chunk);
            transport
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
        let transport = self.transport.as_ref()?;
        // Pull lines until a PRIVMSG or EOF (PINGs answered en route).
        // Parsed directly (not via ingest_line) so the message is
        // delivered exactly once: ingest_line queues for external feeders.
        for _ in 0..64 {
            let raw = transport.next_line().await?;
            match parse_line(&raw) {
                Ok(Some(IrcLine::Ping(token))) => {
                    let _ = transport.send_line(&format_pong(&token)).await;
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

    async fn next_event(&self) -> Option<Event> {
        while let Some(event) = self.events.next().await {
            if !event.msg.timestamp.is_finite() {
                continue;
            }
            return Some(event);
        }
        None
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.closed.store(true, Ordering::Relaxed);
        let _ = self.close_tx.send(true);
        self.inbox.close();
        self.events.close();
        Ok(())
    }

    async fn shutdown(&self) {
        self.close_queues();
        if let Some(transport) = &self.transport {
            transport.close().await;
        }
        self.inbox.clear();
        self.events.clear();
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

    #[test]
    fn routing_token_and_loopback_validation() {
        assert!(validate_routing_token("#hermes", "channel").is_ok());
        assert!(validate_routing_token("irc.libera.chat", "server").is_ok());
        assert!(validate_routing_token("hermes-bot", "nickname").is_ok());
        for bad in ["", "a b", "a\tb", "a\rb", "a\nb", "a\0b", "a\x07b"] {
            assert!(
                validate_routing_token(bad, "target").is_err(),
                "{bad:?} must be rejected"
            );
        }
        assert!(validate_password("pass word!").is_ok());
        assert!(validate_password("bad\r\nQUIT").is_err());
        assert!(validate_password("bad\0pw").is_err());

        assert!(is_literal_loopback("127.0.0.1"));
        assert!(is_literal_loopback("::1"));
        assert!(is_literal_loopback("[::1]"));
        assert!(!is_literal_loopback("localhost"));
        assert!(!is_literal_loopback("irc.example.test"));
        assert_eq!(unbracket_ipv6_loopback("[::1]"), "::1");
        assert_eq!(unbracket_ipv6_loopback("127.0.0.1"), "127.0.0.1");
    }

    #[test]
    fn client_config_refuses_plaintext_remote_and_redacts_debug() {
        let remote_plain = IrcClientConfig {
            server: "irc.example.test".to_owned(),
            port: DEFAULT_PORT,
            nickname: DEFAULT_NICKNAME.to_owned(),
            channel: "#hermes".to_owned(),
            use_tls: false,
            server_password: Some("srv-secret".to_owned()),
            nickserv_password: Some("ns-secret".to_owned()),
            max_message_length: DEFAULT_MAX_MESSAGE_LENGTH,
        };
        assert!(remote_plain.validate().is_err());
        let dbg = format!("{remote_plain:?}");
        assert!(!dbg.contains("srv-secret"));
        assert!(!dbg.contains("ns-secret"));
        assert!(dbg.contains("[redacted]"));

        let loopback_plain = IrcClientConfig {
            server: "127.0.0.1".to_owned(),
            ..remote_plain.clone()
        };
        assert!(loopback_plain.validate().is_ok());

        let remote_tls = IrcClientConfig {
            use_tls: true,
            ..remote_plain
        };
        assert!(remote_tls.validate().is_ok());
    }

    #[test]
    fn parse_irc_privmsg_routes_and_enforces_account_tag() {
        let chan_msg = irc::proto::Message::from_str(
            "@account=Alice_Auth;msgid=m-1 :Alice!a@h PRIVMSG #Test :hi group",
        )
        .expect("parse");
        let evt = parse_irc_privmsg(&chan_msg, "hermes-bot", "#test", false).expect("chan event");
        assert_eq!(evt.route.kind, Kind::Group);
        assert_eq!(evt.route.chat, "#test");
        assert_eq!(evt.msg.chat_id, "#test");
        assert_eq!(evt.msg.user_id, "alice_auth");
        assert_eq!(evt.event_id, "m-1");
        assert_eq!(evt.msg.message_id.as_deref(), Some("m-1"));

        let dm_msg =
            irc::proto::Message::from_str("@account=Bob :Bob!b@h PRIVMSG HERMES-BOT :hi dm")
                .expect("parse");
        let dm_evt = parse_irc_privmsg(&dm_msg, "hermes-bot", "#test", false).expect("dm event");
        assert_eq!(dm_evt.route.kind, Kind::Dm);
        assert_eq!(dm_evt.route.chat, "Bob");
        assert_eq!(dm_evt.msg.chat_id, "Bob");
        assert_eq!(dm_evt.msg.user_id, "bob");
        assert!(dm_evt.event_id.starts_with("irc-live-"));
        assert!(dm_evt.msg.message_id.is_none());

        // Remote server without account tag (or with '*') fails closed.
        let untagged =
            irc::proto::Message::from_str(":Mallory!m@h PRIVMSG #test :spoof").expect("parse");
        assert!(parse_irc_privmsg(&untagged, "hermes-bot", "#test", false).is_none());
        let logged_out =
            irc::proto::Message::from_str("@account=* :Mallory!m@h PRIVMSG #test :spoof")
                .expect("parse");
        assert!(parse_irc_privmsg(&logged_out, "hermes-bot", "#test", false).is_none());

        // Loopback tests may fall back to lowercased sender nick.
        let loopback_evt =
            parse_irc_privmsg(&untagged, "hermes-bot", "#test", true).expect("loopback fallback");
        assert_eq!(loopback_evt.msg.user_id, "mallory");

        // Self echoes and unrelated channels are ignored.
        let self_echo =
            irc::proto::Message::from_str("@account=bot :hermes-bot!b@h PRIVMSG #test :echo")
                .expect("parse");
        assert!(parse_irc_privmsg(&self_echo, "hermes-bot", "#test", false).is_none());
        let other_chan =
            irc::proto::Message::from_str("@account=alice :alice!a@h PRIVMSG #other :ignore")
                .expect("parse");
        assert!(parse_irc_privmsg(&other_chan, "hermes-bot", "#test", false).is_none());
    }
}
