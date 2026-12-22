//! [`MatrixAdapter`]: the F3a [`PlatformAdapter`] implementation.
//!
//! Sending validates the room id, chunks the body to the configured
//! UTF-8-byte cap, builds a sanitized `formatted_body`, extracts mentions,
//! and maps the client's returned event id onto the F3a receipt.
//! Receiving is fed by the caller (the live sync loop, or tests) through
//! [`MatrixAdapter::enqueue_inbound`], which applies the Python intake
//! gates that belong to the adapter: id validation, self-sender drop,
//! msgtype gate, DM admission ([`crate::dm`]) and event-id dedup
//! (bounded, newest kept, like Python's `deque(maxlen=1000)`).

#[cfg(feature = "live")]
use crate::adapter::routing::RoutingError;
use crate::client::{MatrixClient, MatrixClientError, SendRequest};
use crate::config::MatrixConfig;
use crate::dm::classify_room;
use crate::ids::{EventId, RoomId, UserId};
use crate::sanitize::text_to_formatted_html;
use async_trait::async_trait;
#[cfg(feature = "live")]
use hermes_gateway::messaging::Choice;
#[cfg(feature = "live")]
use hermes_gateway::{AdapterCapabilities, Download, Kind, MediaMessage, RemoteFile};
use hermes_gateway::{
    AdapterError, Event, InboundMessage, Limits, OutboundMessage, PlatformAdapter, ReceiptId, Route,
};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
#[cfg(feature = "live")]
use std::time::{Duration, Instant};
use tokio::sync::{Mutex as TokioMutex, mpsc};

#[cfg(feature = "live")]
pub mod routing;

/// Platform id reported to the gateway.
pub const PLATFORM_ID: &str = "matrix";
/// Reaction-prompt lifetime when the core supplies no earlier deadline:
/// prompts expire 10 minutes after posting (M3).
#[cfg(feature = "live")]
const REACTION_PROMPT_TTL: Duration = Duration::from_secs(10 * 60);
/// Bound on tracked (room, receipt, emoji) reaction controls; oldest
/// prompt entries evict past it.
#[cfg(feature = "live")]
const REACTION_MAP_CAPACITY: usize = 1024;
/// Bound on bot seed ids awaiting redaction after an accepted decision.
#[cfg(feature = "live")]
const PENDING_REDACTION_CAPACITY: usize = 256;
/// Generic choice controls: keycap 1-5 (M3 posts at most five choices).
#[cfg(feature = "live")]
const NUMBER_EMOJI: [&str; 5] = [
    "1\u{fe0f}\u{20e3}",
    "2\u{fe0f}\u{20e3}",
    "3\u{fe0f}\u{20e3}",
    "4\u{fe0f}\u{20e3}",
    "5\u{fe0f}\u{20e3}",
];
/// Upstream approval controls by `ea:<answer>:<id>` answer word, in
/// core display order (Python `_EA_REACTIONS`).
#[cfg(feature = "live")]
const APPROVAL_EMOJI: [(&str, &str); 4] = [
    ("once", "✅"),
    ("session", "🌀"),
    ("always", "♾️"),
    ("deny", "❌"),
];
/// Inbound dedup bound (Python: `deque(maxlen=1000)`).
const DEDUP_CAPACITY: usize = 1000;
/// Bounded rich-event queue depth (cancel-safe poll via `next_event`).
const RICH_QUEUE_CAPACITY: usize = 256;
/// Bound for remembering thread roots the bot participates in.
const THREAD_SET_CAPACITY: usize = 5000;

/// How a room-level session maps onto threads when no explicit
/// `m.thread` relation exists (Python `_matrix_session_scope`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatrixScope {
    /// Follow `auto_thread` for synthetic roots.
    #[default]
    Auto,
    /// Never synthesize a thread root in non-DM rooms.
    Room,
    /// Always synthesize a thread root at the message itself in
    /// non-DM rooms.
    Thread,
}

/// Mention/thread routing policy for one Matrix adapter (Plan 02
/// Interfaces). Defaults preserve the Python adapter defaults:
/// mention required in rooms, auto-threading on, DM threading off.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixRouting {
    /// Require an explicit bot mention (or a bypass below) in
    /// non-DM rooms.
    pub require_mention: bool,
    /// Even inside a thread the bot participates in, require a
    /// mention for follow-ups.
    pub thread_require_mention: bool,
    /// Synthesize a thread root at the first admitted room message
    /// (subject to `session_scope`).
    pub auto_thread: bool,
    /// Synthesize a thread root for every admitted DM message.
    pub dm_auto_thread: bool,
    /// Synthesize a thread root for a DM message that mentions
    /// the bot.
    pub dm_mention_threads: bool,
    /// Room/thread session scope for synthetic roots.
    pub session_scope: MatrixScope,
    /// Rooms whose messages always address the bot.
    pub free_response_rooms: std::collections::HashSet<String>,
}

impl Default for MatrixRouting {
    fn default() -> Self {
        Self {
            require_mention: true,
            thread_require_mention: false,
            auto_thread: true,
            dm_auto_thread: false,
            dm_mention_threads: false,
            session_scope: MatrixScope::Auto,
            free_response_rooms: std::collections::HashSet::new(),
        }
    }
}

/// One raw inbound room event, as delivered by the sync layer to
/// [`MatrixAdapter::enqueue_inbound`].
#[derive(Debug, Clone, PartialEq)]
pub struct RawInboundMessage {
    /// Matrix room id the event arrived in.
    pub room_id: String,
    /// Matrix user id of the sender.
    pub sender: String,
    /// Plain-text body (`m.room.message` `body`).
    pub body: String,
    /// Provider event id, when known (used for dedup and `message_id`).
    pub event_id: Option<String>,
    /// `origin_server_ts` in milliseconds since the Unix epoch.
    pub origin_server_ts_ms: u64,
    /// Joined-member count of the room, when the sync layer knows it.
    /// `None` is treated as unknown (fail-closed DM rule).
    pub joined_member_count: Option<usize>,
    /// Matrix `msgtype` (`m.text`, `m.notice`, …).
    pub msgtype: String,
}

impl RawInboundMessage {
    /// A plain `m.text` event with unknown member count and timestamp 0.
    pub fn text(
        room_id: impl Into<String>,
        sender: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            room_id: room_id.into(),
            sender: sender.into(),
            body: body.into(),
            event_id: None,
            origin_server_ts_ms: 0,
            joined_member_count: None,
            msgtype: "m.text".to_owned(),
        }
    }
}

/// Why an inbound event was dropped by the adapter intake gates. Drops are
/// normal operation (self-echoes, duplicates, group rooms), not errors:
/// the sync-layer caller logs and continues.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InboundDrop {
    /// Adapter has been shut down.
    #[error("adapter is shut down")]
    Closed,
    /// Room or sender id failed validation.
    #[error("invalid matrix identifier: {0}")]
    InvalidId(String),
    /// Sender is the bot itself (fail-closed when own id is configured).
    #[error("dropped self-sent message from {0}")]
    SelfSender(String),
    /// Msgtype is not accepted (`m.text`, plus `m.notice` when configured).
    #[error("unsupported msgtype {0:?}")]
    UnsupportedMsgType(String),
    /// Group room not explicitly allowed by config (DM-only rule).
    #[error("group room {room_id} rejected by DM-only rule")]
    GroupRoomNotAllowed {
        /// The rejected room id.
        room_id: String,
    },
    /// Event id already processed within the dedup window.
    #[error("duplicate event {event_id}")]
    Duplicate {
        /// The duplicate event id.
        event_id: String,
    },
}

/// Bounded newest-kept event-id dedup (Python `_processed_events`).
#[derive(Debug)]
struct Dedup {
    order: VecDeque<String>,
    set: HashSet<String>,
    capacity: usize,
}

impl Dedup {
    fn new(capacity: usize) -> Self {
        Self {
            order: VecDeque::new(),
            set: HashSet::new(),
            capacity,
        }
    }

    /// Returns `true` if `event_id` was already seen; otherwise records it.
    fn check_and_insert(&mut self, event_id: &str) -> bool {
        if self.set.contains(event_id) {
            return true;
        }
        self.insert(event_id);
        false
    }

    /// Whether `event_id` was already recorded, without recording it.
    #[cfg(feature = "live")]
    fn contains(&self, event_id: &str) -> bool {
        self.set.contains(event_id)
    }

    /// Record `event_id`, evicting the oldest entry at capacity.
    fn insert(&mut self, event_id: &str) {
        if self.set.contains(event_id) {
            return;
        }
        if self.order.len() >= self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.set.remove(&oldest);
        }
        self.order.push_back(event_id.to_owned());
        self.set.insert(event_id.to_owned());
    }
}

/// Bounded oldest-evicted set of thread roots the bot participates
/// in (Python `_threads`).
#[derive(Debug)]
struct ThreadSet {
    order: VecDeque<String>,
    set: HashSet<String>,
    capacity: usize,
}

impl ThreadSet {
    fn new(capacity: usize) -> Self {
        Self {
            order: VecDeque::new(),
            set: HashSet::new(),
            capacity,
        }
    }

    #[cfg(feature = "live")]
    fn contains(&self, root: &str) -> bool {
        self.set.contains(root)
    }

    fn mark(&mut self, root: &str) {
        if self.set.contains(root) {
            return;
        }
        if self.order.len() >= self.capacity
            && let Some(oldest) = self.order.pop_front()
        {
            self.set.remove(&oldest);
        }
        self.order.push_back(root.to_owned());
        self.set.insert(root.to_owned());
    }
}

/// Whether the `MATRIX_REACTIONS` kill-switch disables rich choice
/// prompts (M3). Only an explicit falsy spelling (`false`/`0`/`no`/
/// `off`, case-insensitive) disables; unset or anything else leaves
/// reactions enabled and `send_choices` falls back to text.
#[cfg(feature = "live")]
fn reactions_disabled() -> bool {
    std::env::var("MATRIX_REACTIONS")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "false" | "0" | "no" | "off"
            )
        })
        .unwrap_or(false)
}

/// One seeded reaction control: the opaque core action it resolves to,
/// the bot's own seeded reaction event (retired on an accepted
/// decision), the prompt expiry, and the route the prompt was posted
/// to (the callback event reuses it so replies land in context).
#[cfg(feature = "live")]
#[derive(Debug, Clone)]
struct ReactionPromptEntry {
    action: String,
    seed_event_id: Option<String>,
    expires_at: Instant,
    route: Route,
}

/// Bounded map of `(room, prompt receipt, emoji)` to the control it
/// resolves. Entries expire at the core prompt deadline or the M3
/// 10-minute TTL, whichever the adapter knows; the oldest entries
/// evict past [`REACTION_MAP_CAPACITY`].
#[cfg(feature = "live")]
#[derive(Debug, Default)]
struct ReactionRegistry {
    entries: std::collections::HashMap<(String, String, String), ReactionPromptEntry>,
    order: VecDeque<(String, String, String)>,
}

#[cfg(feature = "live")]
impl ReactionRegistry {
    /// Drop every entry whose prompt has expired.
    fn prune_expired(&mut self, now: Instant) {
        self.entries.retain(|_, entry| entry.expires_at > now);
        self.order.retain(|key| self.entries.contains_key(key));
    }

    /// Track one control, evicting the oldest entries (and any expired
    /// ones) past the bound.
    fn insert(&mut self, key: (String, String, String), entry: ReactionPromptEntry) {
        self.prune_expired(Instant::now());
        if !self.entries.contains_key(&key) {
            while self.order.len() >= REACTION_MAP_CAPACITY {
                match self.order.pop_front() {
                    Some(oldest) => {
                        self.entries.remove(&oldest);
                    }
                    None => break,
                }
            }
            self.order.push_back(key.clone());
        }
        self.entries.insert(key, entry);
    }

    /// Record the bot's seeded reaction event for a tracked control.
    fn set_seed(&mut self, key: &(String, String, String), seed: String) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.seed_event_id = Some(seed);
        }
    }

    /// Forget every control of the prompt posted as `receipt` in
    /// `room`, returning the bot seed ids to retire (redact).
    fn remove_prompt(&mut self, room: &str, receipt: &str) -> Vec<(String, String)> {
        let mut retired = Vec::new();
        self.order.retain(|key| {
            if key.0 == room && key.1 == receipt {
                if let Some(entry) = self.entries.remove(key)
                    && let Some(seed) = entry.seed_event_id
                {
                    retired.push((room.to_owned(), seed));
                }
                false
            } else {
                true
            }
        });
        retired
    }
}

/// Emoji controls for `choices`: the upstream ✅/🌀/♾️/❌ set when
/// every action is a core approval action (`ea:<answer>:<id>` with a
/// known answer word), else keycap 1-5 in choice order.
#[cfg(feature = "live")]
fn choice_emojis(choices: &[Choice]) -> Vec<String> {
    if let Some(emojis) = approval_emojis(choices) {
        return emojis;
    }
    NUMBER_EMOJI
        .iter()
        .take(choices.len())
        .map(|emoji| (*emoji).to_owned())
        .collect()
}

/// The upstream approval emoji per choice, or `None` when the choices
/// are not all core approval actions.
#[cfg(feature = "live")]
fn approval_emojis(choices: &[Choice]) -> Option<Vec<String>> {
    let mut emojis = Vec::with_capacity(choices.len());
    for choice in choices {
        let mut parts = choice.action.split(':');
        if parts.next() != Some("ea") {
            return None;
        }
        let answer = parts.next()?;
        let id = parts.next()?;
        if id.is_empty() || parts.next().is_some() {
            return None;
        }
        let (_, emoji) = APPROVAL_EMOJI.iter().find(|(word, _)| *word == answer)?;
        emojis.push((*emoji).to_owned());
    }
    Some(emojis)
}

/// Split `text` into chunks of at most `max_bytes` UTF-8 bytes each,
/// splitting only on char boundaries. Concatenating the chunks reproduces
/// the input exactly. `max_bytes == 0` is treated as 1.
pub fn chunk_text(text: &str, max_bytes: usize) -> Vec<String> {
    let max = max_bytes.max(1);
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_bytes = 0usize;
    for ch in text.chars() {
        let len = ch.len_utf8();
        if current_bytes + len > max && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current.push(ch);
        current_bytes += len;
    }
    if !current.is_empty() || chunks.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Extract mentioned Matrix user ids (`@local:server`) from plain text,
/// outside backtick code spans/fences, in first-seen order, deduplicated.
/// Invalid candidates (e.g. the `@host` in an email address) are skipped.
pub fn extract_user_mentions(text: &str) -> Vec<String> {
    let mut mentions: Vec<String> = Vec::new();
    let mut chars = text.chars().peekable();
    let mut in_code = false;
    while let Some(ch) = chars.next() {
        if ch == '`' {
            // A run of backticks toggles code state once (``` fences count
            // as one toggle, not three).
            let mut run = 1;
            while matches!(chars.peek(), Some('`')) {
                chars.next();
                run += 1;
            }
            let _ = run;
            in_code = !in_code;
            continue;
        }
        if in_code || ch != '@' {
            continue;
        }
        let mut token = String::from("@");
        for next in chars.by_ref() {
            if next.is_ascii_alphanumeric()
                || matches!(next, '.' | '_' | '-' | '/' | '+' | '=' | ':')
            {
                token.push(next);
            } else {
                // Reprocess the terminator by pushing it back conceptually:
                // simplest correct approach is to stop here; a terminator
                // that is itself '@' or '`' would be missed. Handle those.
                if next == '@' {
                    if let Some(id) = validated_mention(&token) {
                        push_unique(&mut mentions, id);
                    }
                    token = String::from("@");
                    continue;
                }
                if next == '`' {
                    in_code = true;
                }
                break;
            }
        }
        if let Some(id) = validated_mention(&token) {
            push_unique(&mut mentions, id);
        }
    }
    mentions
}

fn push_unique(mentions: &mut Vec<String>, id: String) {
    if !mentions.contains(&id) {
        mentions.push(id);
    }
}

fn validated_mention(token: &str) -> Option<String> {
    // Trim trailing sentence punctuation that clings to the token, then
    // validate strictly as a user id.
    let mut candidate = token;
    while let Some(trimmed) = candidate.strip_suffix(['.', ':', '-']) {
        candidate = trimmed;
    }
    UserId::parse_user_id(candidate)
        .ok()
        .map(|id| id.to_string())
}

fn malformed(detail: String) -> AdapterError {
    AdapterError::Malformed {
        platform: PLATFORM_ID.to_owned(),
        detail,
    }
}

fn platform_error(error: &MatrixClientError) -> AdapterError {
    match error {
        MatrixClientError::Unavailable(message) => AdapterError::Unavailable(message.clone()),
        other => AdapterError::Platform {
            platform: PLATFORM_ID.to_owned(),
            message: truncate(&other.to_string(), 500),
        },
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

/// Matrix adapter over an injected [`MatrixClient`].
pub struct MatrixAdapter<C: MatrixClient> {
    config: MatrixConfig,
    client: Arc<C>,
    routing: MatrixRouting,
    sender: StdMutex<Option<mpsc::UnboundedSender<InboundMessage>>>,
    receiver: TokioMutex<Option<mpsc::UnboundedReceiver<InboundMessage>>>,
    rich_sender: StdMutex<Option<mpsc::Sender<Event>>>,
    rich_receiver: TokioMutex<Option<mpsc::Receiver<Event>>>,
    closed: AtomicBool,
    seen: StdMutex<Dedup>,
    threads: StdMutex<ThreadSet>,
    /// Tracked (room, prompt receipt, emoji) reaction controls (M3,
    /// `live` only; inert without the feature).
    #[cfg(feature = "live")]
    reactions: StdMutex<ReactionRegistry>,
    /// Bot seed ids retired by accepted decisions, awaiting redaction
    /// by the sync loop (M3, `live` only).
    #[cfg(feature = "live")]
    pending_redactions: StdMutex<VecDeque<(String, String)>>,
}

impl<C: MatrixClient> MatrixAdapter<C> {
    /// Create an adapter with an owned client.
    pub fn new(config: MatrixConfig, client: C) -> Self {
        Self::with_client(config, Arc::new(client))
    }

    /// Create an adapter over an already-shared client.
    pub fn with_client(config: MatrixConfig, client: Arc<C>) -> Self {
        let (sender, receiver) = mpsc::unbounded_channel();
        let (rich_sender, rich_receiver) = mpsc::channel(RICH_QUEUE_CAPACITY);
        Self {
            config,
            client,
            routing: MatrixRouting::default(),
            sender: StdMutex::new(Some(sender)),
            receiver: TokioMutex::new(Some(receiver)),
            rich_sender: StdMutex::new(Some(rich_sender)),
            rich_receiver: TokioMutex::new(Some(rich_receiver)),
            closed: AtomicBool::new(false),
            seen: StdMutex::new(Dedup::new(DEDUP_CAPACITY)),
            threads: StdMutex::new(ThreadSet::new(THREAD_SET_CAPACITY)),
            #[cfg(feature = "live")]
            reactions: StdMutex::new(ReactionRegistry::default()),
            #[cfg(feature = "live")]
            pending_redactions: StdMutex::new(VecDeque::new()),
        }
    }

    /// Set the mention/thread routing policy (Plan 02 Interfaces).
    pub fn with_routing(mut self, routing: MatrixRouting) -> Self {
        self.routing = routing;
        self
    }

    /// The routing policy this adapter runs with.
    pub fn routing(&self) -> &MatrixRouting {
        &self.routing
    }

    /// Remember that the bot participates in the thread rooted at
    /// `root` (bounded; oldest root evicted at capacity).
    fn mark_thread_participation(&self, root: &str) {
        if let Ok(mut threads) = self.threads.lock() {
            threads.mark(root);
        }
    }

    /// Whether the bot already participates in thread `root`.
    #[cfg(feature = "live")]
    fn participates_in_thread(&self, root: &str) -> bool {
        self.threads
            .lock()
            .map(|threads| threads.contains(root))
            .unwrap_or(false)
    }

    /// The configuration this adapter runs with.
    pub fn config(&self) -> &MatrixConfig {
        &self.config
    }

    /// Whether [`PlatformAdapter::shutdown`] has been called.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Feed one raw sync event through the intake gates. On admission the
    /// normalized message is queued for [`PlatformAdapter::next_inbound`]
    /// and returned; on rejection the drop reason is returned and nothing
    /// is queued.
    pub fn enqueue_inbound(&self, raw: RawInboundMessage) -> Result<InboundMessage, InboundDrop> {
        if self.is_closed() {
            return Err(InboundDrop::Closed);
        }
        let room_id = RoomId::parse_room_id(&raw.room_id)
            .map_err(|e| InboundDrop::InvalidId(format!("room_id: {e}")))?;
        let sender = UserId::parse_user_id(&raw.sender)
            .map_err(|e| InboundDrop::InvalidId(format!("sender: {e}")))?;

        if let Some(own) = &self.config.own_user_id
            && own.eq_ignore_ascii_case(sender.as_str())
        {
            return Err(InboundDrop::SelfSender(sender.to_string()));
        }

        let msgtype_ok =
            raw.msgtype == "m.text" || (raw.msgtype == "m.notice" && self.config.process_notices);
        if !msgtype_ok {
            return Err(InboundDrop::UnsupportedMsgType(raw.msgtype.clone()));
        }

        match classify_room(room_id.as_str(), raw.joined_member_count, &self.config).is_admitted() {
            true => {}
            false => {
                return Err(InboundDrop::GroupRoomNotAllowed {
                    room_id: room_id.to_string(),
                });
            }
        }

        if let Some(event_id) = &raw.event_id
            && !event_id.is_empty()
        {
            let mut seen = self.seen.lock().expect("dedup lock");
            if seen.check_and_insert(event_id) {
                return Err(InboundDrop::Duplicate {
                    event_id: event_id.clone(),
                });
            }
        }

        let message = InboundMessage {
            platform: PLATFORM_ID.to_owned(),
            chat_id: room_id.to_string(),
            user_id: sender.to_string(),
            text: raw.body.clone(),
            message_id: raw.event_id.clone().filter(|e| !e.is_empty()),
            timestamp: raw.origin_server_ts_ms as f64 / 1000.0,
        };
        let sender_slot = self.sender.lock().expect("sender lock");
        match sender_slot.as_ref() {
            Some(tx) => tx
                .send(message.clone())
                .map_err(|_| InboundDrop::Closed)
                .map(|()| message),
            None => Err(InboundDrop::Closed),
        }
    }
}

impl<C: MatrixClient> MatrixAdapter<C> {
    /// Shared send path. `thread_root` routes chunks through the
    /// client's thread send; `rich` suppresses extracted mention
    /// notices so a routed reply never re-notifies by accident.
    /// The explicit reply anchor rides only on the first chunk;
    /// later chunks fall back to the thread root at the client.
    async fn send_inner(
        &self,
        msg: &OutboundMessage,
        thread_root: Option<&str>,
        rich: bool,
    ) -> Result<ReceiptId, AdapterError> {
        if self.is_closed() {
            return Err(AdapterError::Unavailable(
                "matrix adapter is shut down".to_owned(),
            ));
        }
        let room_id = RoomId::parse_room_id(&msg.chat_id)
            .map_err(|e| malformed(format!("invalid chat_id {:?}: {e}", msg.chat_id)))?;
        if msg.text.is_empty() {
            return Err(malformed("empty outbound text".to_owned()));
        }
        if let Some(reply_to) = &msg.reply_to {
            EventId::parse(reply_to)
                .map_err(|e| malformed(format!("invalid reply_to {reply_to:?}: {e}")))?;
        }

        let chunks = chunk_text(&msg.text, self.config.max_message_length);
        let mut last_receipt: Option<ReceiptId> = None;
        for (index, chunk) in chunks.iter().enumerate() {
            let request = SendRequest {
                room_id: room_id.to_string(),
                body: chunk.clone(),
                formatted_html: Some(text_to_formatted_html(chunk)),
                reply_to_event_id: if index == 0 {
                    msg.reply_to.clone()
                } else {
                    None
                },
                mentions: if rich {
                    Vec::new()
                } else {
                    extract_user_mentions(chunk)
                },
            };
            let receipt = match thread_root {
                Some(root) => self
                    .client
                    .send_thread_message(&request, root)
                    .await
                    .map_err(|e| platform_error(&e))?,
                None => self
                    .client
                    .send_room_message(&request)
                    .await
                    .map_err(|e| platform_error(&e))?,
            };
            last_receipt = Some(receipt);
        }
        match last_receipt {
            Some(receipt) => {
                if let Some(root) = thread_root {
                    self.mark_thread_participation(root);
                }
                Ok(receipt)
            }
            None => Err(AdapterError::Unavailable(
                "no message chunks were sent".to_owned(),
            )),
        }
    }
}

/// M3 reaction dispatch (`live` only): resolve trusted non-self
/// `m.reaction` annotations against prompts seeded by
/// [`PlatformAdapter::send_choices`].
#[cfg(feature = "live")]
impl<C: MatrixClient> MatrixAdapter<C> {
    /// Normalize one sync timeline `m.reaction` event into a callback
    /// [`Event`] and offer it to the bounded rich queue.
    /// `Ok(Some(event))` means an exact known prompt resolved: the
    /// prompt's `(room, receipt, emoji)` matched, the sender is not the
    /// bot itself, and the prompt has not expired. The callback carries
    /// `(reaction event id, opaque action)`, the message id is the
    /// prompt receipt, and the actor is the reactor; the bot's seeded
    /// reaction ids retire into [`Self::take_pending_redactions`].
    /// `Ok(None)` settles anything else — wrong room, unknown emoji,
    /// expired prompts, self reactions and malformed shapes never
    /// resolve and never touch the prompt map or the redaction queue.
    /// Errors follow the [`RoutingError`] settlement mapping.
    pub fn ingest_reaction_event(
        &self,
        room_id: &str,
        event: &serde_json::Value,
    ) -> Result<Option<Event>, RoutingError> {
        if self.is_closed() {
            return Err(RoutingError::Closed);
        }
        if event.get("type").and_then(serde_json::Value::as_str) != Some("m.reaction") {
            return Ok(None);
        }
        let relates = event
            .get("content")
            .and_then(serde_json::Value::as_object)
            .and_then(|content| content.get("m.relates_to"))
            .and_then(serde_json::Value::as_object);
        let Some(relates) = relates else {
            return Ok(None);
        };
        if relates.get("rel_type").and_then(serde_json::Value::as_str) != Some("m.annotation") {
            return Ok(None);
        }
        let target = relates
            .get("event_id")
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.is_empty());
        let Some(target) = target else {
            return Ok(None);
        };
        let key = relates
            .get("key")
            .and_then(serde_json::Value::as_str)
            .filter(|key| !key.is_empty());
        let Some(key) = key else {
            return Ok(None);
        };
        let room = RoomId::parse_room_id(room_id)
            .map_err(|e| RoutingError::InvalidId(format!("room_id: {e}")))?
            .to_string();
        let sender_raw = event
            .get("sender")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| RoutingError::InvalidId("sender: missing".to_owned()))?;
        let sender = UserId::parse_user_id(sender_raw)
            .map_err(|e| RoutingError::InvalidId(format!("sender: {e}")))?;
        let own_raw = self
            .config
            .own_user_id
            .as_deref()
            .filter(|own| !own.trim().is_empty())
            .ok_or(RoutingError::MissingOwnId)?;
        let own = UserId::parse_user_id(own_raw)
            .map_err(|_| RoutingError::MissingOwnId)?
            .to_string();
        if own.eq_ignore_ascii_case(sender.as_str()) {
            return Ok(None);
        }
        let reaction_id_raw = event
            .get("event_id")
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| RoutingError::InvalidId("event_id: missing".to_owned()))?;
        let reaction_id = EventId::parse(reaction_id_raw)
            .map_err(|e| RoutingError::InvalidId(format!("event_id: {e}")))?
            .to_string();
        let target_id = EventId::parse(target)
            .map_err(|e| RoutingError::InvalidId(format!("target event_id: {e}")))?
            .to_string();

        if self.seen.lock().expect("dedup lock").contains(&reaction_id) {
            return Ok(None);
        }

        let entry = {
            let mut registry = self.reactions.lock().expect("reaction map lock");
            match registry
                .entries
                .get(&(room.clone(), target_id.clone(), key.to_owned()))
            {
                None => return Ok(None),
                Some(entry) if Instant::now() >= entry.expires_at => {
                    registry.remove_prompt(&room, &target_id);
                    return Ok(None);
                }
                Some(entry) => entry.clone(),
            }
        };

        let timestamp_ms = event
            .get("origin_server_ts")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let callback = Event {
            msg: InboundMessage {
                platform: PLATFORM_ID.to_owned(),
                chat_id: room.clone(),
                user_id: sender.to_string(),
                text: key.to_owned(),
                message_id: Some(target_id.clone()),
                timestamp: timestamp_ms as f64 / 1000.0,
            },
            route: entry.route.clone(),
            event_id: reaction_id.clone(),
            files: Vec::new(),
            addressed: true,
            callback: Some((reaction_id.clone(), entry.action.clone())),
            bot: false,
        };
        let offered = {
            let sender_slot = self.rich_sender.lock().expect("rich sender lock");
            match sender_slot.as_ref() {
                Some(tx) => tx.try_send(callback.clone()),
                None => return Err(RoutingError::Closed),
            }
        };
        match offered {
            Ok(()) => {
                self.seen.lock().expect("dedup lock").insert(&reaction_id);
                let retired = self
                    .reactions
                    .lock()
                    .expect("reaction map lock")
                    .remove_prompt(&room, &target_id);
                self.queue_redactions(retired);
                Ok(Some(callback))
            }
            Err(mpsc::error::TrySendError::Full(_)) => Err(RoutingError::QueueFull),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(RoutingError::Closed),
        }
    }

    /// Queue bot seed ids retired by accepted decisions for the sync
    /// loop to redact, keeping the bound.
    fn queue_redactions(&self, retired: Vec<(String, String)>) {
        if retired.is_empty() {
            return;
        }
        if let Ok(mut pending) = self.pending_redactions.lock() {
            for item in retired {
                if pending.len() >= PENDING_REDACTION_CAPACITY {
                    pending.pop_front();
                }
                pending.push_back(item);
            }
        }
    }

    /// Drain bot seed ids retired by accepted decisions. The sync loop
    /// redacts each; failures are requeued with
    /// [`Self::requeue_redaction`] so a transient outage retries on a
    /// later batch.
    pub(crate) fn take_pending_redactions(&self) -> Vec<(String, String)> {
        self.pending_redactions
            .lock()
            .map(|mut pending| pending.drain(..).collect())
            .unwrap_or_default()
    }

    /// Requeue one seed id whose redaction failed, keeping the bound.
    pub(crate) fn requeue_redaction(&self, room: String, event: String) {
        if let Ok(mut pending) = self.pending_redactions.lock() {
            if pending.len() >= PENDING_REDACTION_CAPACITY {
                pending.pop_front();
            }
            pending.push_back((room, event));
        }
    }
}

#[async_trait]
impl<C: MatrixClient + 'static> PlatformAdapter for MatrixAdapter<C> {
    fn platform(&self) -> &str {
        PLATFORM_ID
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        self.send_inner(msg, None, false).await
    }

    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        if route.chat.is_empty() || route.chat != msg.chat_id {
            return Err(malformed(
                "route chat does not match message chat".to_owned(),
            ));
        }
        let thread_root = match route.thread.as_deref() {
            Some(thread) if !thread.is_empty() => {
                EventId::parse(thread)
                    .map_err(|e| malformed(format!("invalid route thread {thread:?}: {e}")))?;
                Some(thread.to_owned())
            }
            _ => None,
        };
        self.send_inner(msg, thread_root.as_deref(), true).await
    }

    /// Send `text` with one emoji control per choice and track each
    /// `(room, receipt, emoji)` control for reaction dispatch (M3).
    /// Generic choices ride keycap 1-5; core approval actions ride the
    /// upstream ✅/🌀/♾️/❌ set. Controls expire 10 minutes after
    /// posting. `MATRIX_REACTIONS=false` refuses with
    /// [`AdapterError::Unsupported`] so callers fall back to text.
    /// When a seed reaction fails after the text prompt posts, the text
    /// stays as the fallback and the incomplete native map expires.
    #[cfg(feature = "live")]
    async fn send_choices(
        &self,
        route: &Route,
        text: &str,
        choices: &[Choice],
    ) -> Result<ReceiptId, AdapterError> {
        if reactions_disabled() {
            return Err(AdapterError::unsupported(PLATFORM_ID, "send_choices"));
        }
        if self.is_closed() {
            return Err(AdapterError::Unavailable(
                "matrix adapter is shut down".to_owned(),
            ));
        }
        if choices.is_empty() {
            return Err(malformed("no choices to send".to_owned()));
        }
        if choices.len() > NUMBER_EMOJI.len() {
            return Err(malformed(format!(
                "too many choices: {} exceeds {} reaction controls",
                choices.len(),
                NUMBER_EMOJI.len()
            )));
        }
        let room_id = RoomId::parse_room_id(&route.chat)
            .map_err(|e| malformed(format!("invalid route chat {:?}: {e}", route.chat)))?;
        let thread_root = match route.thread.as_deref() {
            Some(thread) if !thread.is_empty() => {
                EventId::parse(thread)
                    .map_err(|e| malformed(format!("invalid route thread {thread:?}: {e}")))?;
                Some(thread.to_owned())
            }
            _ => None,
        };
        let emojis = choice_emojis(choices);
        let mut body = String::new();
        if !text.trim().is_empty() {
            body.push_str(text);
            body.push_str("\n\n");
        }
        for (index, (emoji, choice)) in emojis.iter().zip(choices.iter()).enumerate() {
            if index > 0 {
                body.push('\n');
            }
            body.push_str(emoji);
            body.push(' ');
            body.push_str(&choice.label);
        }
        let request = SendRequest {
            room_id: room_id.to_string(),
            body: body.clone(),
            formatted_html: Some(text_to_formatted_html(&body)),
            reply_to_event_id: None,
            mentions: Vec::new(),
        };
        let receipt = match thread_root.as_deref() {
            Some(root) => self
                .client
                .send_thread_message(&request, root)
                .await
                .map_err(|e| platform_error(&e))?,
            None => self
                .client
                .send_room_message(&request)
                .await
                .map_err(|e| platform_error(&e))?,
        };
        let room = room_id.to_string();
        let expires_at = Instant::now() + REACTION_PROMPT_TTL;
        {
            let mut registry = self.reactions.lock().expect("reaction map lock");
            for (emoji, choice) in emojis.iter().zip(choices.iter()) {
                registry.insert(
                    (room.clone(), receipt.clone(), emoji.clone()),
                    ReactionPromptEntry {
                        action: choice.action.clone(),
                        seed_event_id: None,
                        expires_at,
                        route: route.clone(),
                    },
                );
            }
        }
        for emoji in &emojis {
            match self.client.send_reaction(&room, &receipt, emoji).await {
                Ok(seed) => {
                    self.reactions
                        .lock()
                        .expect("reaction map lock")
                        .set_seed(&(room.clone(), receipt.clone(), emoji.clone()), seed);
                }
                Err(_) => {
                    self.reactions
                        .lock()
                        .expect("reaction map lock")
                        .remove_prompt(&room, &receipt);
                    break;
                }
            }
        }
        Ok(receipt)
    }

    fn limits(&self) -> Limits {
        Limits {
            text: self.config.max_message_length,
            caption: self.config.max_message_length,
            utf16: false,
            max_parts: None,
        }
    }

    /// Text plus native media/voice sends (M4, `live` only); without
    /// the feature the text-only default applies.
    #[cfg(feature = "live")]
    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            text_send: true,
            media_send: true,
            voice_send: true,
            edit_message: false,
            delete_message: false,
            typing: false,
            reactions: false,
            chat_info: false,
        }
    }

    /// Send one media/file message via the client's upload-then-send
    /// path (M4). Thread-less: use [`PlatformAdapter::media_to`]
    /// when the send belongs in a thread.
    #[cfg(feature = "live")]
    async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        let route = Route {
            chat: msg.chat_id.clone(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        self.media_to(&route, msg, false).await
    }

    /// Send one voice/audio message natively via the client's
    /// upload-then-send path (M4): validated Ogg/Opus audio carries
    /// the MSC3245 voice marker, anything else rides plain `m.audio`.
    #[cfg(feature = "live")]
    async fn send_voice(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        let route = Route {
            chat: msg.chat_id.clone(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        self.media_to(&route, msg, true).await
    }

    /// Send media or voice to `route`, threads included: unlike the
    /// trait default (which refuses nonempty threads by name), the
    /// Matrix client carries M1 thread relations itself, so threaded
    /// routes forward with the thread intact.
    #[cfg(feature = "live")]
    async fn media_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
        voice: bool,
    ) -> Result<ReceiptId, AdapterError> {
        if self.is_closed() {
            return Err(AdapterError::Unavailable(
                "matrix adapter is shut down".to_owned(),
            ));
        }
        if route.chat.is_empty() || route.chat != msg.chat_id {
            return Err(malformed(
                "route chat does not match message chat".to_owned(),
            ));
        }
        if let Some(thread) = route.thread.as_deref().filter(|thread| !thread.is_empty()) {
            EventId::parse(thread)
                .map_err(|e| malformed(format!("invalid route thread {thread:?}: {e}")))?;
        }
        if let Some(reply_to) = msg.reply_to.as_deref() {
            EventId::parse(reply_to)
                .map_err(|e| malformed(format!("invalid reply_to {reply_to:?}: {e}")))?;
        }
        self.client
            .send_room_media(route, msg, voice)
            .await
            .map_err(|e| platform_error(&e))
    }

    /// Download one `RemoteFile` (a validated `mxc://` id from M4
    /// intake) through the client's homeserver media endpoint,
    /// refusing bodies over `max` bytes.
    #[cfg(feature = "live")]
    async fn download(&self, file: &RemoteFile, max: usize) -> Result<Download, AdapterError> {
        if self.is_closed() {
            return Err(AdapterError::Unavailable(
                "matrix adapter is shut down".to_owned(),
            ));
        }
        self.client
            .download_mxc(&file.id, max)
            .await
            .map_err(|e| platform_error(&e))
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        let mut receiver = self.receiver.lock().await;
        match receiver.as_mut() {
            Some(rx) => rx.recv().await,
            None => None,
        }
    }

    /// Cancel-safe poll over the rich queue and the legacy queue.
    /// One consumer must use either `next_event` or `next_inbound`
    /// for legacy messages; both share the legacy receiver. Rich
    /// messages are preferred when both are ready.
    async fn next_event(&self) -> Option<Event> {
        let mut rich_receiver = self.rich_receiver.lock().await;
        let mut legacy_receiver = self.receiver.lock().await;
        loop {
            match (rich_receiver.as_mut(), legacy_receiver.as_mut()) {
                (Some(rx), Some(lx)) => tokio::select! {
                    biased;
                    rich = rx.recv() => match rich {
                        Some(event) => return Some(event),
                        None => *rich_receiver = None,
                    },
                    legacy = lx.recv() => match legacy {
                        Some(msg) => {
                            if msg.timestamp.is_finite() {
                                return Some(Event::legacy(msg));
                            }
                        }
                        None => *legacy_receiver = None,
                    },
                },
                (Some(rx), None) => match rx.recv().await {
                    Some(event) => return Some(event),
                    None => *rich_receiver = None,
                },
                (None, Some(lx)) => match lx.recv().await {
                    Some(msg) => {
                        if msg.timestamp.is_finite() {
                            return Some(Event::legacy(msg));
                        }
                    }
                    None => *legacy_receiver = None,
                },
                (None, None) => return None,
            }
        }
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::SeqCst);
        if let Ok(mut slot) = self.sender.lock() {
            *slot = None;
        }
        if let Ok(mut slot) = self.rich_sender.lock() {
            *slot = None;
        }
    }
}

/// Serializes tests that read or write `MATRIX_REACTIONS` (every test
/// that calls `send_choices` must hold this while the env var could be
/// observed, since the crate's unit tests share one process).
#[cfg(all(test, feature = "live"))]
pub(crate) static TEST_ENV_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::FakeMatrixClient;

    fn test_config() -> MatrixConfig {
        let mut cfg = MatrixConfig::new("https://hs.example.invalid").unwrap();
        cfg.own_user_id = Some("@bot:hs.example.invalid".to_owned());
        cfg
    }

    fn outbound(chat_id: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat_id.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_returns_event_id_as_receipt_via_trait_object() {
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let adapter: Box<dyn PlatformAdapter> = Box::new(adapter);
        assert_eq!(adapter.platform(), "matrix");
        let receipt = adapter
            .send(&outbound("!room:hs.example.invalid", "hello"))
            .await
            .unwrap();
        assert_eq!(receipt, "$fake-event-1:example.invalid");
    }

    #[tokio::test]
    async fn send_records_formatted_body_and_mentions() {
        let fake = FakeMatrixClient::new();
        let adapter = MatrixAdapter::new(test_config(), fake);
        let mut msg = outbound("!room:hs.example.invalid", "hi @alice:example.org <script>");
        msg.reply_to = Some("$orig:event".to_owned());
        let receipt = adapter.send(&msg).await.unwrap();
        assert_eq!(receipt, "$fake-event-1:example.invalid");
        let sent = adapter.client.sent();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].room_id, "!room:hs.example.invalid");
        assert_eq!(sent[0].body, "hi @alice:example.org <script>");
        assert_eq!(
            sent[0].formatted_html.as_deref(),
            Some("hi @alice:example.org &lt;script&gt;")
        );
        assert_eq!(sent[0].reply_to_event_id.as_deref(), Some("$orig:event"));
        assert_eq!(sent[0].mentions, vec!["@alice:example.org".to_owned()]);
    }

    #[tokio::test]
    async fn send_chunks_long_text_reply_only_first_receipt_last() {
        let mut cfg = test_config();
        cfg.max_message_length = 500;
        let adapter = MatrixAdapter::new(cfg, FakeMatrixClient::new());
        let text = "é".repeat(300); // 600 UTF-8 bytes -> 2 chunks of 250 chars
        let mut msg = outbound("!room:hs.example.invalid", &text);
        msg.reply_to = Some("$orig:event".to_owned());
        let receipt = adapter.send(&msg).await.unwrap();
        assert_eq!(receipt, "$fake-event-2:example.invalid");
        let sent = adapter.client.sent();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[0].body.len(), 500);
        assert_eq!(sent[1].body.len(), 100);
        assert_eq!(sent[0].reply_to_event_id.as_deref(), Some("$orig:event"));
        assert_eq!(sent[1].reply_to_event_id, None);
        assert_eq!(format!("{}{}", sent[0].body, sent[1].body), text);
    }

    #[tokio::test]
    async fn send_rejects_malformed_targets_without_client_call() {
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        for bad_chat in ["", "room", "@user:hs.example", "!bad room:hs", "!room"] {
            match adapter.send(&outbound(bad_chat, "hi")).await {
                Err(AdapterError::Malformed { platform, .. }) => {
                    assert_eq!(platform, "matrix");
                }
                other => panic!("chat_id {bad_chat:?} should be Malformed, got {other:?}"),
            }
        }
        match adapter.send(&outbound("!room:hs.example", "")).await {
            Err(AdapterError::Malformed { .. }) => {}
            other => panic!("empty text should be Malformed, got {other:?}"),
        }
        let mut msg = outbound("!room:hs.example", "hi");
        msg.reply_to = Some("not-an-event".to_owned());
        match adapter.send(&msg).await {
            Err(AdapterError::Malformed { .. }) => {}
            other => panic!("bad reply_to should be Malformed, got {other:?}"),
        }
        assert!(adapter.client.sent().is_empty());
    }

    #[tokio::test]
    async fn send_maps_client_errors() {
        let fake = FakeMatrixClient::new();
        fake.fail_next(MatrixClientError::RoomNotJoined("!r:x".to_owned()));
        fake.fail_next(MatrixClientError::Transport("hs 503".to_owned()));
        fake.fail_next(MatrixClientError::Unavailable("never connected".to_owned()));
        let adapter = MatrixAdapter::new(test_config(), fake);
        let msg = outbound("!room:hs.example", "hi");
        match adapter.send(&msg).await {
            Err(AdapterError::Platform { platform, message }) => {
                assert_eq!(platform, "matrix");
                assert!(message.contains("not joined"), "{message}");
            }
            other => panic!("expected Platform, got {other:?}"),
        }
        assert!(matches!(
            adapter.send(&msg).await,
            Err(AdapterError::Platform { .. })
        ));
        match adapter.send(&msg).await {
            Err(AdapterError::Unavailable(m)) => assert!(m.contains("never connected")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn inbound_roundtrip_and_shutdown_drains_then_none() {
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let mut raw =
            RawInboundMessage::text("!dm:hs.example.invalid", "@alice:example.org", "hello");
        raw.event_id = Some("$e1".to_owned());
        raw.origin_server_ts_ms = 1_700_000_000_123;
        raw.joined_member_count = Some(2);
        let queued = adapter.enqueue_inbound(raw).unwrap();
        assert_eq!(queued.platform, "matrix");
        assert_eq!(queued.chat_id, "!dm:hs.example.invalid");
        assert_eq!(queued.user_id, "@alice:example.org");
        assert_eq!(queued.text, "hello");
        assert_eq!(queued.message_id.as_deref(), Some("$e1"));
        assert!((queued.timestamp - 1_700_000_000.123).abs() < 1e-9);

        let adapter: Box<dyn PlatformAdapter> = Box::new(adapter);
        let got = adapter.next_inbound().await.unwrap();
        assert_eq!(got.text, "hello");
        adapter.shutdown().await;
        assert!(adapter.next_inbound().await.is_none());
        match adapter
            .send(&outbound("!dm:hs.example.invalid", "hi"))
            .await
        {
            Err(AdapterError::Unavailable(_)) => {}
            other => panic!("expected Unavailable after shutdown, got {other:?}"),
        }
    }

    #[test]
    fn inbound_dm_matrix() {
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let mk = |count: Option<usize>| {
            let mut raw = RawInboundMessage::text("!r:hs.example.invalid", "@a:example.org", "x");
            raw.joined_member_count = count;
            raw
        };
        assert!(adapter.enqueue_inbound(mk(Some(1))).is_ok());
        assert!(adapter.enqueue_inbound(mk(Some(2))).is_ok());
        assert_eq!(
            adapter.enqueue_inbound(mk(Some(3))),
            Err(InboundDrop::GroupRoomNotAllowed {
                room_id: "!r:hs.example.invalid".to_owned()
            })
        );
        assert_eq!(
            adapter.enqueue_inbound(mk(None)),
            Err(InboundDrop::GroupRoomNotAllowed {
                room_id: "!r:hs.example.invalid".to_owned()
            })
        );
    }

    #[test]
    fn inbound_group_allowed_by_config_and_whitelist() {
        let mut cfg = test_config();
        cfg.allow_group_rooms = true;
        let adapter = MatrixAdapter::new(cfg, FakeMatrixClient::new());
        let mut raw = RawInboundMessage::text("!r:hs.example.invalid", "@a:example.org", "x");
        raw.joined_member_count = Some(30);
        assert!(adapter.enqueue_inbound(raw).is_ok());

        let mut cfg = test_config();
        cfg.allowed_rooms.insert("!r:hs.example.invalid".to_owned());
        let adapter = MatrixAdapter::new(cfg, FakeMatrixClient::new());
        let mut raw = RawInboundMessage::text("!r:hs.example.invalid", "@a:example.org", "x");
        raw.joined_member_count = Some(30);
        assert!(adapter.enqueue_inbound(raw).is_ok());
        let mut raw = RawInboundMessage::text("!other:hs.example.invalid", "@a:example.org", "x");
        raw.joined_member_count = Some(30);
        assert!(adapter.enqueue_inbound(raw).is_err());
    }

    #[test]
    fn inbound_gates_self_msgtype_ids_and_dedup() {
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());

        // Self-sender (case-insensitive).
        let raw =
            RawInboundMessage::text("!dm:hs.example.invalid", "@BOT:hs.example.invalid", "echo");
        let mut raw = raw;
        raw.joined_member_count = Some(2);
        assert!(matches!(
            adapter.enqueue_inbound(raw),
            Err(InboundDrop::SelfSender(_))
        ));

        // Notices skipped by default, accepted when configured.
        let mut raw = RawInboundMessage::text("!dm:hs.example.invalid", "@a:example.org", "notice");
        raw.msgtype = "m.notice".to_owned();
        raw.joined_member_count = Some(2);
        assert!(matches!(
            adapter.enqueue_inbound(raw.clone()),
            Err(InboundDrop::UnsupportedMsgType(_))
        ));
        let mut cfg = test_config();
        cfg.process_notices = true;
        let adapter2 = MatrixAdapter::new(cfg, FakeMatrixClient::new());
        assert!(adapter2.enqueue_inbound(raw).is_ok());

        // Other msgtypes never accepted.
        let mut raw =
            RawInboundMessage::text("!dm:hs.example.invalid", "@a:example.org", "redacted");
        raw.msgtype = "m.room.redaction".to_owned();
        raw.joined_member_count = Some(2);
        assert!(adapter.enqueue_inbound(raw).is_err());

        // Malformed ids.
        let bad_room = RawInboundMessage::text("not-a-room", "@a:example.org", "x");
        assert!(matches!(
            adapter.enqueue_inbound(bad_room),
            Err(InboundDrop::InvalidId(_))
        ));
        let bad_sender = RawInboundMessage::text("!dm:hs.example.invalid", "alice", "x");
        assert!(matches!(
            adapter.enqueue_inbound(bad_sender),
            Err(InboundDrop::InvalidId(_))
        ));

        // Dedup on event id.
        let mk = || {
            let mut raw = RawInboundMessage::text("!dm:hs.example.invalid", "@a:example.org", "x");
            raw.event_id = Some("$dup".to_owned());
            raw.joined_member_count = Some(2);
            raw
        };
        assert!(adapter.enqueue_inbound(mk()).is_ok());
        assert_eq!(
            adapter.enqueue_inbound(mk()),
            Err(InboundDrop::Duplicate {
                event_id: "$dup".to_owned()
            })
        );
        // Events without ids are never deduped.
        let mut raw = RawInboundMessage::text("!dm:hs.example.invalid", "@a:example.org", "x");
        raw.joined_member_count = Some(2);
        assert!(adapter.enqueue_inbound(raw.clone()).is_ok());
        assert!(adapter.enqueue_inbound(raw).is_ok());
    }

    #[test]
    fn dedup_window_evicts_oldest() {
        let mut dedup = Dedup::new(3);
        assert!(!dedup.check_and_insert("a"));
        assert!(!dedup.check_and_insert("b"));
        assert!(!dedup.check_and_insert("c"));
        assert!(dedup.check_and_insert("a"));
        assert!(!dedup.check_and_insert("d")); // evicts a
        assert!(!dedup.check_and_insert("a")); // seen as new again
    }

    #[test]
    fn routing_defaults_match_plan() {
        let routing = MatrixRouting::default();
        assert!(routing.require_mention);
        assert!(routing.auto_thread);
        assert!(!routing.thread_require_mention);
        assert!(!routing.dm_auto_thread);
        assert!(!routing.dm_mention_threads);
        assert_eq!(routing.session_scope, MatrixScope::Auto);
        assert!(routing.free_response_rooms.is_empty());

        let adapter =
            MatrixAdapter::new(test_config(), FakeMatrixClient::new()).with_routing(routing);
        assert!(adapter.routing().require_mention);
        assert_eq!(adapter.routing().session_scope, MatrixScope::Auto);
    }

    #[tokio::test]
    async fn send_to_thread_uses_thread_client_with_distinct_anchor() {
        use hermes_gateway::{Kind, Route};
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let route = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: Some("$r:hs.example.invalid".to_owned()),
            scope: None,
        };
        let mut msg = outbound("!room:hs.example.invalid", "hi @alice:example.org");
        msg.reply_to = Some("$m:hs.example.invalid".to_owned());
        let receipt = adapter.send_to(&route, &msg).await.unwrap();
        assert_eq!(receipt, "$fake-event-1:example.invalid");
        let thread_sent = adapter.client.thread_sent();
        assert_eq!(thread_sent.len(), 1);
        assert_eq!(thread_sent[0].0, "$r:hs.example.invalid");
        assert_eq!(
            thread_sent[0].1.reply_to_event_id.as_deref(),
            Some("$m:hs.example.invalid")
        );
        assert!(thread_sent[0].1.mentions.is_empty());
        assert!(adapter.client.sent().is_empty());
    }

    #[tokio::test]
    async fn send_to_without_thread_uses_room_send_and_suppresses_mentions() {
        use hermes_gateway::{Kind, Route};
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let route = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let msg = outbound("!room:hs.example.invalid", "hi @alice:example.org");
        adapter.send_to(&route, &msg).await.unwrap();
        let sent = adapter.client.sent();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].mentions.is_empty(), "rich send suppresses mentions");
        assert!(adapter.client.thread_sent().is_empty());
    }

    #[tokio::test]
    async fn send_to_rejects_mismatched_chat_and_bad_thread() {
        use hermes_gateway::{Kind, Route};
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let bad_chat = Route {
            chat: "!other:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let msg = outbound("!room:hs.example.invalid", "hi");
        assert!(matches!(
            adapter.send_to(&bad_chat, &msg).await,
            Err(AdapterError::Malformed { .. })
        ));
        let bad_thread = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: Some("not-an-event".to_owned()),
            scope: None,
        };
        assert!(matches!(
            adapter.send_to(&bad_thread, &msg).await,
            Err(AdapterError::Malformed { .. })
        ));
        assert!(adapter.client.sent().is_empty());
        assert!(adapter.client.thread_sent().is_empty());
    }

    /// M3: plain slash text reaches Plan 01's command parser verbatim,
    /// keeping its existing thread root and sender (no separate Matrix
    /// slash server; permission stays in core).
    #[cfg(feature = "live")]
    #[tokio::test]
    async fn matrix_text_slash_keeps_existing_thread() {
        use serde_json::json;
        let mut cfg = test_config();
        cfg.allow_group_rooms = true;
        let adapter = MatrixAdapter::new(cfg, FakeMatrixClient::new());
        let event = json!({
            "event_id": "$m1:hs.example.invalid",
            "sender": "@alice:example.org",
            "type": "m.room.message",
            "origin_server_ts": 1_700_000_000_000u64,
            "content": {
                "msgtype": "m.text",
                "body": "/help",
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": "$root:hs.example.invalid",
                    "is_falling_back": true,
                    "m.in_reply_to": {"event_id": "$root:hs.example.invalid"},
                },
            },
        });
        let got = adapter
            .ingest_room_event("!room:hs.example.invalid", Some(30), &event)
            .expect("ingest")
            .expect("slash admitted");
        assert_eq!(got.msg.text, "/help");
        assert_eq!(
            got.route.thread.as_deref(),
            Some("$root:hs.example.invalid")
        );
        assert_eq!(got.msg.user_id, "@alice:example.org");
        assert_eq!(
            got.msg.message_id.as_deref(),
            Some("$m1:hs.example.invalid")
        );
    }

    #[test]
    fn limits_use_configured_byte_cap() {
        let mut cfg = test_config();
        cfg.max_message_length = 4000;
        let adapter = MatrixAdapter::new(cfg, FakeMatrixClient::new());
        let limits = adapter.limits();
        assert_eq!(limits.text, 4000);
        assert!(!limits.utf16);
    }

    #[test]
    fn chunk_text_respects_utf8_cap_and_roundtrips() {
        assert_eq!(chunk_text("", 10), vec!["".to_owned()]);
        assert_eq!(chunk_text("hello", 10), vec!["hello".to_owned()]);
        assert_eq!(chunk_text("hello", 5), vec!["hello".to_owned()]);
        assert_eq!(chunk_text("abcdef", 2), vec!["ab", "cd", "ef"]);
        // Multibyte: 'é' = 2 bytes, '€' = 3 bytes, emoji = 4 bytes.
        let text = "é€😀é€😀".repeat(20);
        for cap in [1usize, 2, 3, 4, 5, 7, 15000] {
            let chunks = chunk_text(&text, cap);
            assert_eq!(chunks.concat(), text, "cap {cap} must roundtrip");
            for c in &chunks {
                assert!(
                    c.len() <= cap.max(4) || c.chars().count() == 1,
                    "cap {cap}: chunk {:?} too long",
                    c.len()
                );
            }
        }
        let chunks = chunk_text(&"é".repeat(300), 500);
        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|c| c.len() <= 500));
    }

    #[test]
    fn mention_extraction_matrix() {
        assert_eq!(extract_user_mentions("hello"), Vec::<String>::new());
        assert_eq!(
            extract_user_mentions("hi @alice:example.org!"),
            vec!["@alice:example.org".to_owned()]
        );
        assert_eq!(
            extract_user_mentions("@alice:example.org and @bob:hs.test:8448."),
            vec![
                "@alice:example.org".to_owned(),
                "@bob:hs.test:8448".to_owned()
            ]
        );
        // Duplicates collapsed, order preserved.
        assert_eq!(
            extract_user_mentions("@a:b.org @a:b.org @c:d.org"),
            vec!["@a:b.org".to_owned(), "@c:d.org".to_owned()]
        );
        // Inside inline code: skipped.
        assert_eq!(
            extract_user_mentions("`@alice:example.org` but @bob:example.org"),
            vec!["@bob:example.org".to_owned()]
        );
        // Inside fenced block: skipped.
        assert_eq!(
            extract_user_mentions("```\n@alice:example.org\n```\n@bob:example.org"),
            vec!["@bob:example.org".to_owned()]
        );
        // Email addresses and bare handles are not mentions.
        assert_eq!(
            extract_user_mentions("mail me at a@b.org or @"),
            Vec::<String>::new()
        );
        // Adjacent mentions.
        assert_eq!(
            extract_user_mentions("@a:b.org,@c:d.org"),
            vec!["@a:b.org".to_owned(), "@c:d.org".to_owned()]
        );
    }

    /// `MATRIX_REACTIONS=false` refuses rich choices so the core falls
    /// back to text; nothing is sent and nothing is tracked.
    #[cfg(feature = "live")]
    #[tokio::test]
    async fn matrix_reactions_env_disables_choices() {
        use hermes_gateway::{Kind, Route, messaging::Choice};
        let _guard = super::TEST_ENV_SERIAL.lock().expect("env lock");
        // SAFETY: TEST_ENV_SERIAL serializes env-mutating tests, and no
        // other code in this test process reads MATRIX_REACTIONS
        // without the same lock.
        let set_var = |k: &str, v: &str| unsafe { std::env::set_var(k, v) };
        let remove_var = |k: &str| unsafe { std::env::remove_var(k) };
        let saved = std::env::var("MATRIX_REACTIONS").ok();
        set_var("MATRIX_REACTIONS", "false");
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let route = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        match adapter
            .send_choices(
                &route,
                "pick one",
                &[Choice {
                    label: "Alpha".to_owned(),
                    action: "act:a".to_owned(),
                }],
            )
            .await
        {
            Err(AdapterError::Unsupported { operation, .. }) => {
                assert_eq!(operation, "send_choices")
            }
            other => panic!("expected Unsupported refusal, got {other:?}"),
        }
        assert!(adapter.client.sent().is_empty());
        assert!(adapter.client.reactions_sent().is_empty());
        match saved {
            Some(v) => set_var("MATRIX_REACTIONS", &v),
            None => remove_var("MATRIX_REACTIONS"),
        }
    }

    /// Core approval actions ride the upstream ✅/🌀/♾️/❌ set and
    /// resolve through them; the threaded prompt keeps its route.
    #[cfg(feature = "live")]
    #[tokio::test]
    async fn matrix_choices_use_approval_emoji_for_core_actions() {
        use hermes_gateway::{Kind, Route, messaging::Choice};
        use serde_json::json;
        let _guard = super::TEST_ENV_SERIAL.lock().expect("env lock");
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let route = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let choices = vec![
            Choice {
                label: "✅ Once".to_owned(),
                action: "ea:once:r1".to_owned(),
            },
            Choice {
                label: "✅ Session".to_owned(),
                action: "ea:session:r1".to_owned(),
            },
            Choice {
                label: "✅ Always".to_owned(),
                action: "ea:always:r1".to_owned(),
            },
            Choice {
                label: "❌ Deny".to_owned(),
                action: "ea:deny:r1".to_owned(),
            },
        ];
        let receipt = adapter
            .send_choices(&route, "approve?", &choices)
            .await
            .expect("choices send");
        let keys: Vec<String> = adapter
            .client
            .reactions_sent()
            .into_iter()
            .map(|(_, _, key)| key)
            .collect();
        assert_eq!(keys, vec!["✅", "🌀", "♾️", "❌"]);
        let sent = adapter.client.sent();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].body.contains("✅ ✅ Once"), "{}", sent[0].body);
        assert!(sent[0].body.contains("❌ ❌ Deny"), "{}", sent[0].body);

        let reaction = json!({
            "event_id": "$rx1:hs.example.invalid",
            "sender": "@alice:example.org",
            "type": "m.reaction",
            "origin_server_ts": 1_700_000_000_000u64,
            "content": {"m.relates_to": {
                "rel_type": "m.annotation",
                "event_id": receipt,
                "key": "🌀",
            }},
        });
        let got = adapter
            .ingest_reaction_event("!room:hs.example.invalid", &reaction)
            .expect("ingest")
            .expect("approval control resolves");
        assert_eq!(
            got.callback,
            Some((
                "$rx1:hs.example.invalid".to_owned(),
                "ea:session:r1".to_owned()
            ))
        );
        assert_eq!(got.msg.message_id.as_deref(), Some(receipt.as_str()));
        assert_eq!(got.msg.user_id, "@alice:example.org");
        assert_eq!(got.route, route);
    }

    /// A threaded choices prompt posts through the thread send and the
    /// callback route carries the thread back.
    #[cfg(feature = "live")]
    #[tokio::test]
    async fn matrix_choices_thread_route_uses_thread_send() {
        use hermes_gateway::{Kind, Route, messaging::Choice};
        let _guard = super::TEST_ENV_SERIAL.lock().expect("env lock");
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let route = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: Some("$root:hs.example.invalid".to_owned()),
            scope: None,
        };
        let receipt = adapter
            .send_choices(
                &route,
                "pick one",
                &[Choice {
                    label: "Alpha".to_owned(),
                    action: "act:a".to_owned(),
                }],
            )
            .await
            .expect("choices send");
        assert!(adapter.client.sent().is_empty());
        let thread_sent = adapter.client.thread_sent();
        assert_eq!(thread_sent.len(), 1);
        assert_eq!(thread_sent[0].0, "$root:hs.example.invalid");
        let _ = receipt;
    }

    /// When a seed reaction fails after the text prompt posts, the text
    /// stays as the fallback (Ok receipt) and the incomplete native map
    /// expires: the control never resolves and retires nothing.
    #[cfg(feature = "live")]
    #[tokio::test]
    async fn matrix_choices_seed_failure_keeps_text_and_expires_map() {
        use hermes_gateway::{Kind, Route, messaging::Choice};
        use serde_json::json;
        struct SeedFailClient;
        #[async_trait::async_trait]
        impl MatrixClient for SeedFailClient {
            async fn send_room_message(
                &self,
                _request: &SendRequest,
            ) -> Result<String, MatrixClientError> {
                Ok("$prompt1:hs.example.invalid".to_owned())
            }
            async fn send_reaction(
                &self,
                _room: &str,
                _target: &str,
                _key: &str,
            ) -> Result<String, MatrixClientError> {
                Err(MatrixClientError::Transport("seed boom".to_owned()))
            }
        }
        let _guard = super::TEST_ENV_SERIAL.lock().expect("env lock");
        let adapter = MatrixAdapter::new(test_config(), SeedFailClient);
        let route = Route {
            chat: "!room:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        let receipt = adapter
            .send_choices(
                &route,
                "pick one",
                &[Choice {
                    label: "Alpha".to_owned(),
                    action: "act:a".to_owned(),
                }],
            )
            .await
            .expect("text fallback still posts");
        assert_eq!(receipt, "$prompt1:hs.example.invalid");

        let reaction = json!({
            "event_id": "$rx1:hs.example.invalid",
            "sender": "@alice:example.org",
            "type": "m.reaction",
            "origin_server_ts": 1_700_000_000_000u64,
            "content": {"m.relates_to": {
                "rel_type": "m.annotation",
                "event_id": "$prompt1:hs.example.invalid",
                "key": "1\u{fe0f}\u{20e3}",
            }},
        });
        assert_eq!(
            adapter
                .ingest_reaction_event("!room:hs.example.invalid", &reaction)
                .expect("ingest"),
            None
        );
        assert!(adapter.take_pending_redactions().is_empty());
    }

    #[cfg(feature = "live")]
    #[tokio::test]
    async fn media_to_rejects_mismatched_route_without_client_call() {
        use hermes_gateway::{Kind, MediaMessage, MediaSource};
        let adapter = MatrixAdapter::new(test_config(), FakeMatrixClient::new());
        let msg = MediaMessage {
            chat_id: "!room:hs.example.invalid".to_owned(),
            source: MediaSource::Bytes(vec![1, 2, 3]),
            caption: None,
            file_name: None,
            reply_to: None,
        };
        let route = Route {
            chat: "!other:hs.example.invalid".to_owned(),
            kind: Kind::Group,
            thread: None,
            scope: None,
        };
        match adapter.media_to(&route, &msg, false).await {
            Err(AdapterError::Malformed { .. }) => {}
            other => panic!("expected Malformed, got {other:?}"),
        }
        assert!(adapter.client.sent().is_empty());
        assert!(adapter.capabilities().media_send);
        assert!(adapter.capabilities().voice_send);
    }
}
