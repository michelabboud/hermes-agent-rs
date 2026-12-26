//! Email adapter: lettre message building behind an SMTP submission
//! seam, plus inbound header normalisation.
//!
//! Outbound mirrors the Python adapter: a threaded reply (`Re:` subject
//! unless already a reply, `In-Reply-To`/`References` to the original
//! Message-ID, generated `<hermes-{12hex}@domain>` Message-ID) submitted
//! over SMTP. The submission transport is injected ([`SmtpTransport`]):
//! tests use [`FakeSmtpTransport`]; production uses
//! [`LettreSmtpTransport`]. Inbound IMAP polling is *not* implemented in
//! this crate — parsed headers/bodies are normalised and queued via
//! [`EmailAdapter::ingest_message`] (recorded in unresolved).

pub mod imap;
pub mod incoming;

use crate::common::{
    Inbox, malformed, next_counter, now_unix_secs, platform_error, resolve_setting,
};
use async_trait::async_trait;
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use lettre::message::Mailbox;
use lettre::{Address, Message};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc};

/// Platform id for this adapter.
pub const PLATFORM: &str = "email";

const EVENT_QUEUE_CAPACITY: usize = 64;
const SETTLE_CHANNEL_CAPACITY: usize = 64;
const MAX_REPLY_CONTEXTS: usize = 5000;
const MIN_POLL_INTERVAL: Duration = Duration::from_secs(1);
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(15);

/// SMTP submission seam. Implementations hand one fully-built lettre
/// message to the MTA; the adapter never opens sockets itself.
#[async_trait]
pub trait SmtpTransport: Send + Sync {
    /// Submit one built message. `Err` carries a provider-safe detail.
    async fn submit(&self, message: Message) -> Result<(), String>;
}

/// Production SMTP transport backed by lettre's async SMTP client.
pub struct LettreSmtpTransport {
    transport: lettre::AsyncSmtpTransport<lettre::Tokio1Executor>,
}

impl LettreSmtpTransport {
    /// Connect to `host` on `port` with credentials and TLS required
    /// (the lettre `relay` defaults, implicit TLS with certificate and
    /// hostname verification).
    pub fn new(host: &str, port: u16, username: &str, password: &str) -> Result<Self, String> {
        use lettre::transport::smtp::authentication::Credentials;
        let transport = lettre::AsyncSmtpTransport::<lettre::Tokio1Executor>::relay(host)
            .map_err(|e| e.to_string())?
            .port(port)
            .credentials(Credentials::new(username.to_owned(), password.to_owned()))
            .build();
        Ok(Self { transport })
    }

    /// Connect to `host` on `port` with credentials and mandatory
    /// verified `STARTTLS` upgrade (certificate and hostname
    /// verification enabled).
    pub fn starttls(host: &str, port: u16, username: &str, password: &str) -> Result<Self, String> {
        use lettre::transport::smtp::authentication::Credentials;
        let transport = lettre::AsyncSmtpTransport::<lettre::Tokio1Executor>::starttls_relay(host)
            .map_err(|e| e.to_string())?
            .port(port)
            .credentials(Credentials::new(username.to_owned(), password.to_owned()))
            .build();
        Ok(Self { transport })
    }
}

#[async_trait]
impl SmtpTransport for LettreSmtpTransport {
    async fn submit(&self, message: Message) -> Result<(), String> {
        use lettre::AsyncTransport;
        self.transport
            .send(message)
            .await
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

/// Test double recording submitted messages instead of sending them.
pub struct FakeSmtpTransport {
    sent: Mutex<Vec<Message>>,
    fail_with: Option<String>,
}

impl FakeSmtpTransport {
    /// Fake that records every submission.
    pub fn new() -> Self {
        Self {
            sent: Mutex::new(Vec::new()),
            fail_with: None,
        }
    }

    /// Fake that rejects every submission with `message`.
    pub fn failing(message: &str) -> Self {
        Self {
            sent: Mutex::new(Vec::new()),
            fail_with: Some(message.to_owned()),
        }
    }

    /// Clone of every submitted message, in order.
    pub fn sent(&self) -> Vec<Message> {
        self.sent.lock().expect("lock").clone()
    }

    /// Number of submissions attempted.
    pub fn count(&self) -> usize {
        self.sent.lock().expect("lock").len()
    }
}

impl Default for FakeSmtpTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl SmtpTransport for FakeSmtpTransport {
    async fn submit(&self, message: Message) -> Result<(), String> {
        self.sent.lock().expect("lock").push(message);
        match &self.fail_with {
            Some(m) => Err(m.clone()),
            None => Ok(()),
        }
    }
}

/// Email adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct EmailConfig {
    /// Account address the mail is sent from (`EMAIL_ADDRESS`).
    pub address: Option<String>,
    /// SMTP host (`EMAIL_SMTP_HOST`). Its port stays a config value
    /// (supplied by env/deploy config), never a literal in this crate.
    pub smtp_host: Option<String>,
    /// SMTP port supplied by config/env (`EMAIL_SMTP_PORT`).
    pub smtp_port: Option<u16>,
    /// Default subject for fresh threads (Python default `"Hermes Agent"`).
    pub default_subject: Option<String>,
}

impl EmailConfig {
    /// Resolve from explicit values and environment variables. The SMTP
    /// port is read from `EMAIL_SMTP_PORT` when present; absence simply
    /// leaves the production transport unconfigured (the adapter seam
    /// still works with any injected transport in tests).
    pub fn from_env() -> Self {
        Self {
            address: Some(resolve_setting(None, "EMAIL_ADDRESS", "")),
            smtp_host: Some(resolve_setting(None, "EMAIL_SMTP_HOST", "")),
            smtp_port: std::env::var("EMAIL_SMTP_PORT")
                .ok()
                .and_then(|v| v.trim().parse::<u16>().ok()),
            default_subject: Some(resolve_setting(
                None,
                "EMAIL_DEFAULT_SUBJECT",
                "Hermes Agent",
            )),
        }
    }

    fn address(&self) -> String {
        resolve_setting(self.address.as_deref(), "EMAIL_ADDRESS", "")
    }

    fn default_subject(&self) -> String {
        let s = resolve_setting(
            self.default_subject.as_deref(),
            "EMAIL_DEFAULT_SUBJECT",
            "Hermes Agent",
        );
        if s.is_empty() {
            "Hermes Agent".to_owned()
        } else {
            s
        }
    }

    /// Domain for generated Message-IDs (`localhost` without `@`, as in Python).
    pub fn message_id_domain(&self) -> String {
        let addr = self.address();
        match addr.rsplit_once('@') {
            Some((_, domain)) if !domain.trim().is_empty() => domain.trim().to_owned(),
            _ => "localhost".to_owned(),
        }
    }

    /// Human-readable reason the adapter cannot send, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.address().is_empty() {
            Some("EMAIL_ADDRESS is not set".to_owned())
        } else {
            None
        }
    }
}

/// One remembered inbound thread (Python `_thread_context` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadContext {
    /// Original subject (without any `Re:` prefix added by Python logic).
    pub subject: String,
    /// Original Message-ID header value, when known.
    pub message_id: Option<String>,
}

/// Generate a Python-shaped Message-ID: `<hermes-{12hex}@{domain}>`.
pub fn generate_message_id(domain: &str) -> String {
    let host = if domain.trim().is_empty() {
        "localhost"
    } else {
        domain.trim()
    };
    let seed =
        (now_unix_secs() * 1_000_000.0) as u64 ^ next_counter().wrapping_mul(0x9E37_79B97F4A7C15);
    format!("hermes-{}@{host}", hex12(seed))
}

fn hex12(seed: u64) -> String {
    let mut x = seed ^ (seed << 13);
    x ^= x >> 7;
    x ^= x << 17;
    format!("{x:016x}").chars().take(12).collect()
}

/// Reply subject following Python `_new_reply`: keep `Re:` subjects,
/// prefix others with `Re: `.
pub fn reply_subject(original: &str, default: &str) -> String {
    let subject = if original.trim().is_empty() {
        default
    } else {
        original.trim()
    };
    if subject.to_ascii_lowercase().starts_with("re:") {
        subject.to_owned()
    } else {
        format!("Re: {subject}")
    }
}

/// Threading headers for a reply (Python `_new_reply`): both fields are
/// present exactly when an original Message-ID is known.
pub fn threading_headers(original_message_id: Option<&str>) -> Vec<(&'static str, String)> {
    match original_message_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => {
            let id = id.trim_matches(['<', '>']);
            let bracketed = format!("<{id}>");
            vec![
                ("In-Reply-To", bracketed.clone()),
                ("References", bracketed),
            ]
        }
        None => Vec::new(),
    }
}

/// Parsed inbound email (the fields the Python adapter dispatches on).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedEmail {
    /// Bare sender address (chat/user id).
    pub sender_addr: String,
    /// Display name from `From:`, when present.
    pub sender_name: String,
    /// Subject header (may be empty).
    pub subject: String,
    /// Message-ID header (may be empty).
    pub message_id: String,
    /// `In-Reply-To` header (may be empty).
    pub in_reply_to: String,
    /// `Date` header (may be empty).
    pub date: String,
    /// Plain-text body.
    pub body: String,
}

/// Extract the bare address from a `From:` value (`Name <a@b>` → `a@b`).
/// Prefers the `<…>` form; otherwise the first token containing `@`.
pub fn extract_addr_spec(from_value: &str) -> String {
    let trimmed = from_value.trim();
    if let Some(start) = trimmed.find('<')
        && let Some(end) = trimmed[start..].find('>')
    {
        return trimmed[start + 1..start + end].trim().to_owned();
    }
    trimmed
        .split_whitespace()
        .find(|tok| tok.contains('@'))
        .unwrap_or(trimmed)
        .trim()
        .to_owned()
}

/// Display name from a `From:` value (`Name <a@b>` → `Name`).
pub fn extract_display_name(from_value: &str) -> String {
    let trimmed = from_value.trim();
    if let Some(start) = trimmed.find('<') {
        let name = trimmed[..start].trim().trim_matches('"');
        if !name.is_empty() {
            return name.to_owned();
        }
    }
    String::new()
}

/// Parse RFC-822 style headers plus a body into [`ParsedEmail`].
/// Header names are case-insensitive; continuation lines (leading
/// whitespace) unfold onto the previous header. Never panics: garbage
/// input yields `Err(Malformed)` only when no usable `From` exists.
pub fn parse_email(raw_headers: &str, body: &str) -> Result<ParsedEmail, AdapterError> {
    let mut headers: HashMap<String, String> = HashMap::new();
    let mut current: Option<String> = None;
    for line in raw_headers.lines() {
        if line.starts_with([' ', '\t']) {
            if let Some(key) = &current {
                let value = headers.entry(key.clone()).or_default();
                value.push(' ');
                value.push_str(line.trim());
            }
            continue;
        }
        match line.split_once(':') {
            Some((name, value)) => {
                let key = name.trim().to_ascii_lowercase();
                headers.insert(key.clone(), value.trim().to_owned());
                current = Some(key);
            }
            None => current = None,
        }
    }
    let get = |k: &str| headers.get(k).cloned().unwrap_or_default();
    let from_value = get("from");
    let sender_addr = extract_addr_spec(&from_value);
    if sender_addr.is_empty() || !sender_addr.contains('@') {
        return Err(malformed(PLATFORM, "missing or invalid From address"));
    }
    Ok(ParsedEmail {
        sender_addr,
        sender_name: extract_display_name(&from_value),
        subject: get("subject"),
        message_id: get("message-id"),
        in_reply_to: get("in-reply-to"),
        date: get("date"),
        body: body.to_owned(),
    })
}

/// Normalise a parsed email into the F3a inbound shape (Python
/// `_dispatch_message` text rule: `[Subject: …]\n\n<body>` unless the
/// subject already starts with `Re:`; `(empty email)` for empty bodies).
pub fn normalize_inbound(parsed: &ParsedEmail) -> InboundMessage {
    let body = parsed.body.trim();
    let subject = parsed.subject.trim();
    let text = if !subject.is_empty() && !subject.to_ascii_lowercase().starts_with("re:") {
        if body.is_empty() {
            format!("[Subject: {subject}]")
        } else {
            format!("[Subject: {subject}]\n\n{body}")
        }
    } else if body.is_empty() {
        "(empty email)".to_owned()
    } else {
        body.to_owned()
    };
    InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: parsed.sender_addr.clone(),
        user_id: parsed.sender_addr.clone(),
        text,
        message_id: if parsed.message_id.is_empty() {
            None
        } else {
            Some(parsed.message_id.clone())
        },
        timestamp: now_unix_secs(),
    }
}

/// Injectable IMAP mailbox operations for [`EmailAdapter::run_mail_loop`].
#[async_trait]
pub trait ImapMailClient: Send + Sync {
    /// Select `INBOX` and return its nonzero `UIDVALIDITY`.
    async fn select_inbox(&mut self) -> Result<u32, AdapterError>;
    /// Search for unseen message UIDs in `INBOX`.
    async fn search_unseen(&mut self) -> Result<Vec<u32>, AdapterError>;
    /// Fetch pinned headers for `uid` without marking `\Seen`.
    async fn fetch_headers(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError>;
    /// Fetch full message bytes for `uid` without marking `\Seen`.
    async fn fetch_body(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError>;
    /// Mark `uid` as `\Seen`.
    async fn mark_seen(&mut self, uid: u32) -> Result<(), AdapterError>;
}

/// Injectable IMAP session factory for [`EmailAdapter::run_mail_loop`].
#[async_trait]
pub trait ImapConnector: Send + Sync {
    /// Establish a verified-TLS authenticated IMAP session.
    async fn connect(&self) -> Result<Box<dyn ImapMailClient>, AdapterError>;
}

struct ProductionImapClient(AsyncMutex<imap::ImapSession>);

#[async_trait]
impl ImapMailClient for ProductionImapClient {
    async fn select_inbox(&mut self) -> Result<u32, AdapterError> {
        self.0.get_mut().select_inbox().await
    }

    async fn search_unseen(&mut self) -> Result<Vec<u32>, AdapterError> {
        self.0.get_mut().search_unseen().await
    }

    async fn fetch_headers(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError> {
        self.0.get_mut().fetch_headers(uid).await
    }

    async fn fetch_body(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError> {
        self.0.get_mut().fetch_body(uid).await
    }

    async fn mark_seen(&mut self, uid: u32) -> Result<(), AdapterError> {
        self.0.get_mut().mark_seen(uid).await
    }
}

/// Production IMAP connector wrapping [`imap::ImapSession::connect`].
pub struct ProductionImapConnector {
    config: imap::ImapConfig,
}

impl ProductionImapConnector {
    /// Build a connector for the given verified-TLS IMAP config.
    pub fn new(config: imap::ImapConfig) -> Self {
        Self { config }
    }
}

#[async_trait]
impl ImapConnector for ProductionImapConnector {
    async fn connect(&self) -> Result<Box<dyn ImapMailClient>, AdapterError> {
        let session = imap::ImapSession::connect(&self.config).await?;
        Ok(Box::new(ProductionImapClient(AsyncMutex::new(session))))
    }
}

/// Configuration for bounded, authenticated IMAP polling.
#[derive(Debug, Clone)]
pub struct MailPollOptions {
    /// Pinned receiver `authserv-id` required in the first `Authentication-Results` header.
    pub authserv_id: String,
    /// Interval between poll cycles (clamped to at least 1 second; default 15 seconds).
    pub poll_interval: Duration,
    /// Exact ASCII-lowercased sender addresses admitted before fetching body bytes.
    pub allowed_users: HashSet<String>,
    /// Allow any receiver-authenticated sender to trigger body fetch.
    pub allow_all_users: bool,
}

impl MailPollOptions {
    /// Construct default poll options with an empty allowlist and 15-second interval.
    pub fn new(authserv_id: impl Into<String>) -> Self {
        Self {
            authserv_id: authserv_id.into(),
            poll_interval: DEFAULT_POLL_INTERVAL,
            allowed_users: HashSet::new(),
            allow_all_users: false,
        }
    }
}

struct MailPollState {
    connector: Arc<dyn ImapConnector>,
    options: MailPollOptions,
    settle_tx: mpsc::Sender<(u32, u32)>,
    settle_rx: AsyncMutex<mpsc::Receiver<(u32, u32)>>,
}

#[derive(Clone)]
struct ReplyContextEntry {
    sender: String,
    context: ThreadContext,
}

#[derive(Default)]
struct ReplyContexts {
    entries: HashMap<String, ReplyContextEntry>,
    order: VecDeque<String>,
}

impl ReplyContexts {
    fn insert(&mut self, event_id: &str, sender: &str, context: ThreadContext) {
        let entry = ReplyContextEntry {
            sender: sender.to_ascii_lowercase(),
            context,
        };
        if self.entries.contains_key(event_id) {
            self.entries.insert(event_id.to_owned(), entry);
            return;
        }
        self.order.push_back(event_id.to_owned());
        self.entries.insert(event_id.to_owned(), entry);
        while self.order.len() > MAX_REPLY_CONTEXTS {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
    }

    fn get(&self, event_id: &str) -> Option<ReplyContextEntry> {
        self.entries.get(event_id).cloned()
    }

    fn remove(&mut self, event_id: &str) {
        if self.entries.remove(event_id).is_some()
            && let Some(pos) = self.order.iter().position(|id| id == event_id)
        {
            self.order.remove(pos);
        }
    }
}

struct EventQueueState {
    queue: VecDeque<Event>,
    closed: bool,
}

struct EventQueue {
    state: Mutex<EventQueueState>,
    capacity: usize,
    changed: Notify,
}

impl EventQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(EventQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            capacity: capacity.max(1),
            changed: Notify::new(),
        }
    }

    fn free_slots(&self) -> usize {
        let state = self.state.lock().expect("event queue lock");
        if state.closed {
            0
        } else {
            self.capacity.saturating_sub(state.queue.len())
        }
    }

    fn try_push(&self, event: Event) -> bool {
        {
            let mut state = self.state.lock().expect("event queue lock");
            if state.closed || state.queue.len() >= self.capacity {
                return false;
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

fn log_once(last_error: &mut Option<String>, message: &str) {
    if last_error.as_deref() != Some(message) {
        eprintln!("hermes-agent gateway: email imap poll error: {message}");
        *last_error = Some(message.to_owned());
    }
}

async fn mark_seen_or_retry(
    client: &mut dyn ImapMailClient,
    uidvalidity: u32,
    uid: u32,
    pending_acks: &mut Vec<(u32, u32)>,
    last_error: &mut Option<String>,
) {
    match client.mark_seen(uid).await {
        Ok(()) => *last_error = None,
        Err(err) => {
            log_once(last_error, &err.to_string());
            if !pending_acks.contains(&(uidvalidity, uid)) {
                pending_acks.push((uidvalidity, uid));
            }
        }
    }
}

/// Email adapter implementing the frozen F3a contract. `chat_id` is the
/// recipient address; `reply_to` carries either a polled event id
/// (`"<UIDVALIDITY>:<UID>"`, resolved via per-message reply context) or
/// an explicit original Message-ID when the caller knows it (otherwise
/// the remembered thread context wins).
pub struct EmailAdapter {
    smtp: Arc<dyn SmtpTransport>,
    config: EmailConfig,
    threads: Mutex<HashMap<String, ThreadContext>>,
    reply_contexts: Mutex<ReplyContexts>,
    pending_uids: Mutex<HashMap<String, (u32, u32)>>,
    events: EventQueue,
    inbox: Arc<Inbox>,
    mail_poll: Option<MailPollState>,
    stop_notify: Notify,
    closed: AtomicBool,
}

impl EmailAdapter {
    /// Adapter over the given SMTP transport and config.
    pub fn new(smtp: Arc<dyn SmtpTransport>, config: EmailConfig) -> Self {
        Self {
            smtp,
            config,
            threads: Mutex::new(HashMap::new()),
            reply_contexts: Mutex::new(ReplyContexts::default()),
            pending_uids: Mutex::new(HashMap::new()),
            events: EventQueue::new(EVENT_QUEUE_CAPACITY),
            inbox: Arc::new(Inbox::default()),
            mail_poll: None,
            stop_notify: Notify::new(),
            closed: AtomicBool::new(false),
        }
    }

    /// Attach bounded, receiver-authenticated IMAP polling to this adapter.
    pub fn with_mail_poll(
        mut self,
        connector: Arc<dyn ImapConnector>,
        mut options: MailPollOptions,
    ) -> Self {
        options.poll_interval = options.poll_interval.max(MIN_POLL_INTERVAL);
        options.allowed_users = options
            .allowed_users
            .into_iter()
            .map(|u| u.trim().to_ascii_lowercase())
            .filter(|u| !u.is_empty())
            .collect();
        let (settle_tx, settle_rx) = mpsc::channel(SETTLE_CHANNEL_CAPACITY);
        self.mail_poll = Some(MailPollState {
            connector,
            options,
            settle_tx,
            settle_rx: AsyncMutex::new(settle_rx),
        });
        self
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Remember an inbound thread for reply threading (Python
    /// `_thread_context[sender] = {subject, message_id}`).
    pub fn record_thread(&self, addr: &str, subject: &str, message_id: Option<&str>) {
        self.threads.lock().expect("lock").insert(
            addr.to_owned(),
            ThreadContext {
                subject: subject.to_owned(),
                message_id: message_id.map(ToOwned::to_owned),
            },
        );
    }

    fn record_reply_context(&self, event_id: &str, sender: &str, context: ThreadContext) {
        self.reply_contexts
            .lock()
            .expect("reply_contexts lock")
            .insert(event_id, sender, context);
    }

    fn remove_reply_context(&self, event_id: &str) {
        self.reply_contexts
            .lock()
            .expect("reply_contexts lock")
            .remove(event_id);
    }

    fn is_pending_uid(&self, uidvalidity: u32, uid: u32) -> bool {
        self.pending_uids
            .lock()
            .expect("pending_uids lock")
            .values()
            .any(|&pair| pair == (uidvalidity, uid))
    }

    /// Normalise one inbound email, remember its thread, and queue it.
    pub fn ingest_message(&self, parsed: &ParsedEmail) -> InboundMessage {
        self.record_thread(
            &parsed.sender_addr,
            &parsed.subject,
            if parsed.message_id.is_empty() {
                None
            } else {
                Some(parsed.message_id.as_str())
            },
        );
        let msg = normalize_inbound(parsed);
        self.inbox.push(msg.clone());
        msg
    }

    /// Poll IMAP until quiesce/shutdown, verifying receiver authentication
    /// and sender admission before any full-body fetch and marking accepted
    /// UIDs `\Seen` only after `settled(event_id, true)` with matching
    /// `UIDVALIDITY`.
    pub async fn run_mail_loop(self: &Arc<Self>) {
        let Some(poll) = self.mail_poll.as_ref() else {
            return;
        };
        let mut client: Option<Box<dyn ImapMailClient>> = None;
        let mut pending_acks: Vec<(u32, u32)> = Vec::new();
        let mut last_error: Option<String> = None;
        let mut next_poll_at = tokio::time::Instant::now();

        loop {
            if self.closed.load(Ordering::Acquire) {
                break;
            }
            {
                let mut rx = poll.settle_rx.lock().await;
                while let Ok(item) = rx.try_recv() {
                    if !pending_acks.contains(&item) {
                        pending_acks.push(item);
                    }
                }
            }

            let now = tokio::time::Instant::now();
            let free_slots = self.events.free_slots();
            let need_poll = now >= next_poll_at;
            if need_poll && free_slots == 0 && pending_acks.is_empty() {
                next_poll_at = now + poll.options.poll_interval.min(MIN_POLL_INTERVAL);
            } else if !pending_acks.is_empty() || need_poll {
                if client.is_none() {
                    match poll.connector.connect().await {
                        Ok(c) => {
                            client = Some(c);
                            last_error = None;
                        }
                        Err(err) => {
                            log_once(&mut last_error, &err.to_string());
                            next_poll_at = tokio::time::Instant::now() + poll.options.poll_interval;
                        }
                    }
                }

                if let Some(c) = client.as_mut() {
                    match c.select_inbox().await {
                        Ok(uv) => {
                            let mut remaining = Vec::new();
                            for (ack_uv, ack_uid) in std::mem::take(&mut pending_acks) {
                                if ack_uv != uv {
                                    continue;
                                }
                                if let Err(err) = c.mark_seen(ack_uid).await {
                                    log_once(&mut last_error, &err.to_string());
                                    remaining.push((ack_uv, ack_uid));
                                } else {
                                    last_error = None;
                                }
                            }
                            pending_acks = remaining;

                            if need_poll && !self.closed.load(Ordering::Acquire) {
                                let free_slots = self.events.free_slots();
                                if free_slots == 0 {
                                    next_poll_at = tokio::time::Instant::now()
                                        + poll.options.poll_interval.min(MIN_POLL_INTERVAL);
                                } else {
                                    match c.search_unseen().await {
                                        Ok(uids) => {
                                            last_error = None;
                                            let candidates: Vec<u32> = uids
                                                .into_iter()
                                                .filter(|&uid| {
                                                    !self.is_pending_uid(uv, uid)
                                                        && !pending_acks.contains(&(uv, uid))
                                                })
                                                .take(free_slots)
                                                .collect();
                                            for uid in candidates {
                                                if self.closed.load(Ordering::Acquire) {
                                                    break;
                                                }
                                                self.process_uid(
                                                    c.as_mut(),
                                                    uv,
                                                    uid,
                                                    &poll.options,
                                                    &mut pending_acks,
                                                    &mut last_error,
                                                )
                                                .await;
                                            }
                                            next_poll_at = tokio::time::Instant::now()
                                                + poll.options.poll_interval;
                                        }
                                        Err(err) => {
                                            log_once(&mut last_error, &err.to_string());
                                            client = None;
                                            next_poll_at = tokio::time::Instant::now()
                                                + poll.options.poll_interval;
                                        }
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            log_once(&mut last_error, &err.to_string());
                            client = None;
                            next_poll_at = tokio::time::Instant::now() + poll.options.poll_interval;
                        }
                    }
                }
            }

            if self.closed.load(Ordering::Acquire) {
                break;
            }

            let stopped = self.stop_notify.notified();
            tokio::pin!(stopped);
            let _ = stopped.as_mut().enable();
            if self.closed.load(Ordering::Acquire) {
                break;
            }
            let sleep = tokio::time::sleep_until(next_poll_at);
            if client.is_some() {
                let mut rx = poll.settle_rx.lock().await;
                tokio::select! {
                    _ = sleep => {}
                    maybe_ack = rx.recv() => {
                        if let Some(item) = maybe_ack && !pending_acks.contains(&item) {
                            pending_acks.push(item);
                        }
                    }
                    _ = stopped => break,
                }
            } else {
                tokio::select! {
                    _ = sleep => {}
                    _ = stopped => break,
                }
            }
        }
    }

    async fn process_uid(
        &self,
        client: &mut dyn ImapMailClient,
        uidvalidity: u32,
        uid: u32,
        options: &MailPollOptions,
        pending_acks: &mut Vec<(u32, u32)>,
        last_error: &mut Option<String>,
    ) {
        let headers = match client.fetch_headers(uid).await {
            Ok(bytes) => bytes,
            Err(AdapterError::Malformed { .. }) => {
                mark_seen_or_retry(client, uidvalidity, uid, pending_acks, last_error).await;
                return;
            }
            Err(err) => {
                log_once(last_error, &err.to_string());
                return;
            }
        };
        let sender_addr = match incoming::authenticated_sender(&headers, &options.authserv_id) {
            Ok(addr) => addr,
            Err(AdapterError::Malformed { .. }) => {
                mark_seen_or_retry(client, uidvalidity, uid, pending_acks, last_error).await;
                return;
            }
            Err(err) => {
                log_once(last_error, &err.to_string());
                return;
            }
        };
        if !options.allow_all_users && !options.allowed_users.contains(&sender_addr) {
            mark_seen_or_retry(client, uidvalidity, uid, pending_acks, last_error).await;
            return;
        }
        let raw = match client.fetch_body(uid).await {
            Ok(bytes) => bytes,
            Err(AdapterError::Malformed { .. }) => {
                mark_seen_or_retry(client, uidvalidity, uid, pending_acks, last_error).await;
                return;
            }
            Err(err) => {
                log_once(last_error, &err.to_string());
                return;
            }
        };
        let parsed = match incoming::parse_message(&raw, &sender_addr) {
            Ok(msg) => msg,
            Err(AdapterError::Malformed { .. }) => {
                mark_seen_or_retry(client, uidvalidity, uid, pending_acks, last_error).await;
                return;
            }
            Err(err) => {
                log_once(last_error, &err.to_string());
                return;
            }
        };

        let event_id = format!("{uidvalidity}:{uid}");
        let msg_id = (!parsed.message_id.is_empty()).then(|| parsed.message_id.clone());
        let msg = InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: sender_addr.clone(),
            user_id: sender_addr.clone(),
            text: parsed.body,
            message_id: msg_id.clone(),
            timestamp: now_unix_secs(),
        };
        let event = Event {
            route: Route {
                chat: sender_addr.clone(),
                kind: Kind::Dm,
                thread: None,
                scope: None,
            },
            msg,
            event_id: event_id.clone(),
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        };
        self.record_reply_context(
            &event_id,
            &sender_addr,
            ThreadContext {
                subject: parsed.subject,
                message_id: msg_id,
            },
        );
        self.pending_uids
            .lock()
            .expect("pending_uids lock")
            .insert(event_id.clone(), (uidvalidity, uid));
        if !self.events.try_push(event) {
            self.pending_uids
                .lock()
                .expect("pending_uids lock")
                .remove(&event_id);
            self.remove_reply_context(&event_id);
        }
    }

    /// Build the threaded reply message (Python `_new_reply` shape) and
    /// return it with its Message-ID. Exposed for contract tests.
    pub fn build_reply(
        &self,
        to_addr: &str,
        body: &str,
        reply_to_msg_id: Option<&str>,
    ) -> Result<(Message, String), AdapterError> {
        let from_addr: Address = self
            .config
            .address()
            .parse()
            .map_err(|e| platform_error(PLATFORM, format!("invalid EMAIL_ADDRESS: {e}")))?;
        let to_addr_trimmed = to_addr.trim();
        let to_addr_parsed: Address = to_addr_trimmed
            .parse()
            .map_err(|e| malformed(PLATFORM, format!("invalid recipient address: {e}")))?;
        let reply_entry = reply_to_msg_id.and_then(|key| {
            self.reply_contexts
                .lock()
                .expect("reply_contexts lock")
                .get(key)
        });
        let (original_subject, original_id) = match reply_entry {
            Some(entry) if entry.sender.eq_ignore_ascii_case(to_addr_trimmed) => {
                (entry.context.subject, entry.context.message_id)
            }
            Some(_) => {
                let ctx = self.threads.lock().expect("lock").get(to_addr).cloned();
                (
                    ctx.as_ref().map(|c| c.subject.clone()).unwrap_or_default(),
                    ctx.and_then(|c| c.message_id),
                )
            }
            None => {
                let ctx = self.threads.lock().expect("lock").get(to_addr).cloned();
                let subj = ctx.as_ref().map(|c| c.subject.clone()).unwrap_or_default();
                let orig_id = reply_to_msg_id
                    .map(ToOwned::to_owned)
                    .or_else(|| ctx.and_then(|c| c.message_id));
                (subj, orig_id)
            }
        };
        let subject = reply_subject(&original_subject, &self.config.default_subject());
        let domain = self.config.message_id_domain();
        let message_id_value = generate_message_id(&domain);
        let mut builder = Message::builder()
            .from(Mailbox::from(from_addr))
            .to(Mailbox::from(to_addr_parsed))
            .subject(subject)
            // lettre writes the id as-is: include the angle brackets.
            .message_id(Some(format!("<{message_id_value}>")));
        for (name, value) in threading_headers(original_id.as_deref()) {
            builder = if name == "In-Reply-To" {
                builder.in_reply_to(value)
            } else {
                builder.references(value)
            };
        }
        let message = builder
            .body(body.to_owned())
            .map_err(|e| platform_error(PLATFORM, e.to_string()))?;
        Ok((message, message_id_value))
    }
}

#[async_trait]
impl PlatformAdapter for EmailAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(AdapterError::Unavailable(
                "email adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if !msg.chat_id.contains('@') {
            return Err(malformed(
                PLATFORM,
                format!("chat_id is not an email address: {}", msg.chat_id),
            ));
        }
        let (message, message_id) =
            self.build_reply(&msg.chat_id, &msg.text, msg.reply_to.as_deref())?;
        self.smtp
            .submit(message)
            .await
            .map_err(|e| platform_error(PLATFORM, e))?;
        Ok(message_id)
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn next_event(&self) -> Option<Event> {
        if self.mail_poll.is_some() {
            return self.events.next().await;
        }
        while let Some(msg) = self.inbox.next().await {
            if msg.timestamp.is_finite() {
                return Some(Event::legacy(msg));
            }
        }
        None
    }

    async fn settled(&self, event_id: &str, accepted: bool) {
        let Some(pair) = self
            .pending_uids
            .lock()
            .expect("pending_uids lock")
            .remove(event_id)
        else {
            return;
        };
        if !accepted {
            return;
        }
        let Some(poll) = self.mail_poll.as_ref() else {
            return;
        };
        let stopped = self.stop_notify.notified();
        tokio::pin!(stopped);
        let _ = stopped.as_mut().enable();
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        tokio::select! {
            _ = poll.settle_tx.send(pair) => {}
            _ = stopped => {}
        }
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.closed.store(true, Ordering::Release);
        self.inbox.close();
        self.events.close();
        self.stop_notify.notify_waiters();
        Ok(())
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Release);
        self.inbox.close();
        self.inbox.clear();
        self.events.close();
        self.events.clear();
        self.stop_notify.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> EmailConfig {
        EmailConfig {
            address: Some("hermes@example.test".to_owned()),
            smtp_host: Some("smtp.example.test".to_owned()),
            smtp_port: None,
            default_subject: None,
        }
    }

    fn outbound(to: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: to.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    fn formatted(msg: &Message) -> String {
        String::from_utf8_lossy(&msg.formatted()).into_owned()
    }

    fn header_line(msg: &Message, name: &str) -> String {
        formatted(msg)
            .lines()
            .find(|l| l.to_ascii_lowercase().starts_with(&format!("{name}:")))
            .unwrap_or("")
            .trim()
            .to_owned()
    }

    #[tokio::test]
    async fn send_submits_threaded_reply_and_returns_message_id() {
        let fake = Arc::new(FakeSmtpTransport::new());
        let adapter = EmailAdapter::new(fake.clone(), cfg());
        adapter.record_thread(
            "peer@example.test",
            "Weekly report",
            Some("orig-1@example.test"),
        );
        let receipt = adapter
            .send(&outbound("peer@example.test", "see attached thoughts"))
            .await
            .expect("send ok");
        assert!(
            receipt.starts_with("hermes-"),
            "receipt is the Message-ID: {receipt}"
        );
        assert!(receipt.contains('@'));
        assert_eq!(fake.count(), 1);
        let sent = &fake.sent()[0];
        assert_eq!(header_line(sent, "subject"), "Subject: Re: Weekly report");
        assert_eq!(
            header_line(sent, "in-reply-to"),
            "In-Reply-To: <orig-1@example.test>"
        );
        assert_eq!(
            header_line(sent, "references"),
            "References: <orig-1@example.test>"
        );
        assert!(header_line(sent, "to").contains("peer@example.test"));
    }

    #[tokio::test]
    async fn send_without_context_uses_default_subject_no_threading() {
        let fake = Arc::new(FakeSmtpTransport::new());
        let adapter = EmailAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("fresh@example.test", "hello"))
            .await
            .expect("ok");
        assert_eq!(
            header_line(&fake.sent()[0], "subject"),
            "Subject: Re: Hermes Agent"
        );
        assert_eq!(header_line(&fake.sent()[0], "in-reply-to"), "");
    }

    #[tokio::test]
    async fn reply_to_overrides_and_re_subject_not_doubled() {
        let fake = Arc::new(FakeSmtpTransport::new());
        let adapter = EmailAdapter::new(fake.clone(), cfg());
        adapter.record_thread(
            "peer@example.test",
            "Re: Already a reply",
            Some("ctx-id@test"),
        );
        let msg = OutboundMessage {
            chat_id: "peer@example.test".to_owned(),
            text: "x".to_owned(),
            reply_to: Some("explicit-id@test".to_owned()),
        };
        adapter.send(&msg).await.expect("ok");
        assert_eq!(
            header_line(&fake.sent()[0], "subject"),
            "Subject: Re: Already a reply"
        );
        assert_eq!(
            header_line(&fake.sent()[0], "in-reply-to"),
            "In-Reply-To: <explicit-id@test>"
        );
    }

    #[tokio::test]
    async fn smtp_failure_and_bad_inputs_map_to_errors() {
        let failing = Arc::new(FakeSmtpTransport::failing("535 authentication failed"));
        let adapter = EmailAdapter::new(failing.clone(), cfg());
        let err = adapter
            .send(&outbound("peer@example.test", "hi"))
            .await
            .expect_err("must fail");
        assert!(matches!(err, AdapterError::Platform { .. }) && err.to_string().contains("535"));

        let fake = Arc::new(FakeSmtpTransport::new());
        let plain = EmailAdapter::new(fake.clone(), cfg());
        let err = plain
            .send(&outbound("not-an-address", "hi"))
            .await
            .expect_err("bad chat id");
        assert!(matches!(err, AdapterError::Malformed { .. }));
        let err = plain
            .send(&outbound("bad addr with spaces@x.test", "hi"))
            .await
            .expect_err("bad addr");
        assert!(matches!(err, AdapterError::Malformed { .. }));
        assert_eq!(fake.count(), 0);
    }

    #[tokio::test]
    async fn unconfigured_address_is_unavailable() {
        let fake = Arc::new(FakeSmtpTransport::new());
        let adapter = EmailAdapter::new(fake.clone(), EmailConfig::default());
        match adapter.send(&outbound("peer@example.test", "hi")).await {
            Err(AdapterError::Unavailable(r)) => assert!(r.contains("EMAIL_ADDRESS")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.count(), 0);
    }

    #[test]
    fn parse_headers_and_normalize() {
        let raw = "From: Alice Example <alice@example.test>\r\nSubject: Hello\r\nMessage-ID: <m1@example.test>\r\nDate: Mon, 01 Jan 2026 00:00:00 +0000\r\nX-Other: ignored";
        let parsed = parse_email(raw, "body text").expect("parse ok");
        assert_eq!(parsed.sender_addr, "alice@example.test");
        assert_eq!(parsed.sender_name, "Alice Example");
        assert_eq!(parsed.subject, "Hello");
        assert_eq!(parsed.message_id, "<m1@example.test>");
        let inbound = normalize_inbound(&parsed);
        assert_eq!(inbound.chat_id, "alice@example.test");
        assert_eq!(inbound.user_id, "alice@example.test");
        assert_eq!(inbound.text, "[Subject: Hello]\n\nbody text");
        assert_eq!(inbound.message_id.as_deref(), Some("<m1@example.test>"));

        // Re: subjects and empty bodies follow the Python rules.
        let reply = ParsedEmail {
            subject: "Re: Hello".to_owned(),
            body: "answer".to_owned(),
            ..parsed.clone()
        };
        assert_eq!(normalize_inbound(&reply).text, "answer");
        let empty = ParsedEmail {
            subject: String::new(),
            body: String::new(),
            ..parsed
        };
        assert_eq!(normalize_inbound(&empty).text, "(empty email)");
    }

    #[test]
    fn parse_email_rejects_missing_from_without_panic() {
        assert!(matches!(
            parse_email("Subject: no from here", "body"),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_email("", ""),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_email("From: not-an-address", "body"),
            Err(AdapterError::Malformed { .. })
        ));
        // Bare address without display name still parses.
        let parsed = parse_email("From: bob@example.test", "hi").expect("ok");
        assert_eq!(parsed.sender_addr, "bob@example.test");
        assert_eq!(parsed.sender_name, "");
    }

    #[tokio::test]
    async fn ingest_remembers_thread_and_queues() {
        let fake = Arc::new(FakeSmtpTransport::new());
        let adapter = EmailAdapter::new(fake.clone(), cfg());
        let parsed = ParsedEmail {
            sender_addr: "carol@example.test".to_owned(),
            sender_name: String::new(),
            subject: "Question".to_owned(),
            message_id: "<q1@example.test>".to_owned(),
            in_reply_to: String::new(),
            date: String::new(),
            body: "what is this?".to_owned(),
        };
        let queued = adapter.ingest_message(&parsed);
        assert_eq!(queued.text, "[Subject: Question]\n\nwhat is this?");
        // A reply now threads onto the ingested context.
        adapter
            .send(&outbound("carol@example.test", "answer"))
            .await
            .expect("ok");
        assert_eq!(
            header_line(&fake.sent()[0], "subject"),
            "Subject: Re: Question"
        );
        assert_eq!(
            header_line(&fake.sent()[0], "in-reply-to"),
            "In-Reply-To: <q1@example.test>"
        );
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            queued.text
        );
    }

    #[test]
    fn pure_helpers_match_python_rules() {
        assert_eq!(
            generate_message_id("example.test").len(),
            "hermes-".len() + 12 + 1 + "example.test".len()
        );
        assert!(generate_message_id("").ends_with("@localhost"));
        assert_eq!(reply_subject("Hi", "Hermes Agent"), "Re: Hi");
        assert_eq!(reply_subject("Re: Hi", "Hermes Agent"), "Re: Hi");
        assert_eq!(reply_subject("", "Hermes Agent"), "Re: Hermes Agent");
        assert_eq!(threading_headers(None).len(), 0);
        let th = threading_headers(Some("<abc@x.test>"));
        assert_eq!(th.len(), 2);
        assert_eq!(th[0].1, "<abc@x.test>");
        assert_eq!(extract_addr_spec("Bob <bob@x.test>"), "bob@x.test");
        assert_eq!(extract_addr_spec("bob@x.test"), "bob@x.test");
    }
}
