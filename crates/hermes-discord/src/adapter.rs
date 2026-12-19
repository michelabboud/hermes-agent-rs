//! [`DiscordAdapter`]: the frozen F3a [`PlatformAdapter`] over
//! Discord's REST API (reqwest) and an injected inbound channel.
//!
//! Outbound sends honour Discord's 2000-character limit by chunking,
//! attach the reply reference to the first chunk only (Python
//! `reply_to_mode` default), retry once without a rejected reference
//! (error 50035/10008), and pace every request through the shared
//! 429/bucket policy. Inbound payloads are normalised defensively:
//! malformed provider JSON is an [`AdapterError::Malformed`] value,
//! never a panic, and replayed message ids are dropped by the
//! bounded dedup claim in [`PlatformAdapter::next_inbound`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::messaging::Choice;
use hermes_gateway::{
    AdapterCapabilities, AdapterError, ChatInfo, Download, Event, InboundMessage, Kind, Limits,
    MediaMessage, MediaSource, OutboundMessage, PlatformAdapter, ReceiptId, RemoteFile, Route,
};
use serde_json::{Value, json};
use tokio::sync::{Mutex, mpsc};
use twilight_model::channel::message::Message as TwilightMessage;

use crate::dedup::{DEFAULT_DEDUP_CAPACITY, DedupSet};
use crate::interactions::{
    InteractionRegistry, NoAuthTransport, choices_payload, original_message_path,
};
use crate::pacing::BucketPacer;
use crate::payload::{
    MAX_MESSAGE_LENGTH, SlashCommandSpec, application_command_payload, create_message_payload,
    create_thread_payload, parse_snowflake, split_message_text, strip_self_mentions,
};
use crate::transport::{
    MultipartPart, ReqwestTransport, RestOutcome, RestTransport, request_paced,
    request_paced_multipart,
};

/// Maximum application commands accepted in one bulk registration.
pub const MAX_APPLICATION_COMMANDS: usize = 100;
/// Bounded inbound queue between producers (live gateway / feeders)
/// and [`PlatformAdapter::next_inbound`].
pub const INBOUND_QUEUE_CAPACITY: usize = 1024;

fn malformed(detail: impl Into<String>) -> AdapterError {
    AdapterError::Malformed {
        platform: "discord".to_owned(),
        detail: detail.into(),
    }
}

fn platform_err(message: impl Into<String>) -> AdapterError {
    AdapterError::Platform {
        platform: "discord".to_owned(),
        message: message.into(),
    }
}

/// Adapter construction knobs (no token: credentials live in the
/// transport, so nothing here can leak them into logs).
#[derive(Debug, Clone)]
pub struct DiscordConfig {
    /// This bot's own user id, when known. Self-authored messages and
    /// self-mention tokens are dropped/stripped (Python admission).
    pub bot_user_id: Option<String>,
    /// Bound on remembered inbound message ids for dedup.
    pub dedup_capacity: usize,
}

impl Default for DiscordConfig {
    fn default() -> Self {
        Self {
            bot_user_id: None,
            dedup_capacity: DEFAULT_DEDUP_CAPACITY,
        }
    }
}

/// Guild/DM admission and mention routing knobs for rich ingest
/// ([`DiscordAdapter::ingest_message`]). The default requires an
/// explicit bot mention in guild channels and enables auto-threading
/// (acted on by the threading slice); every other flag is false and
/// every channel list is empty. Channel lists match a message's
/// channel id, its thread's parent id, or `"*"`; ignored channels
/// always win over allowed ones.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscordRouting {
    /// Guild messages must explicitly tag the bot (or be in a free
    /// channel or a known bot thread) to be addressed.
    pub require_mention: bool,
    /// Known bot threads additionally require an explicit tag.
    pub thread_require_mention: bool,
    /// Auto-create threads for admitted top-level guild messages.
    pub auto_thread: bool,
    /// Free-response channels also auto-thread on admission.
    pub free_response_auto_thread: bool,
    /// Refuse DM messages entirely.
    pub disable_dms: bool,
    /// Guild channel allowlist (empty admits every non-ignored guild
    /// channel); entries match channel, thread parent, or `"*"`.
    pub allowed_channels: Vec<String>,
    /// Guild channels always ignored (matches channel, thread
    /// parent, or `"*"`); wins over the allowlist.
    pub ignored_channels: Vec<String>,
    /// Guild channels that address the bot without a mention.
    pub free_response_channels: Vec<String>,
    /// Guild channels excluded from auto-threading.
    pub no_thread_channels: Vec<String>,
}

impl Default for DiscordRouting {
    fn default() -> Self {
        Self {
            require_mention: true,
            thread_require_mention: false,
            auto_thread: true,
            free_response_auto_thread: false,
            disable_dms: false,
            allowed_channels: Vec::new(),
            ignored_channels: Vec::new(),
            free_response_channels: Vec::new(),
            no_thread_channels: Vec::new(),
        }
    }
}

/// Fixed user-visible notice when auto-thread creation fails. The text
/// comes from `locales/en.yaml`
/// (`platform.discord.thread.auto_create_failed`); it is one literal
/// line so a failed turn stops with exactly this message and never
/// falls back to a parent-channel delivery.
pub const AUTO_THREAD_FAILURE_NOTICE: &str = "⚠️ Hermes could not create a Discord thread for this message, so the request was not processed. Please retry.";
/// Bound on remembered auto-thread ids (participation).
pub const MAX_KNOWN_THREADS: usize = 5000;
/// Bound on pending per-message kinds feeding
/// [`PlatformAdapter::plan_route`].
const MAX_PENDING_KINDS: usize = 1024;
/// Thread archive duration for seeded auto-threads, in minutes.
const AUTO_THREAD_ARCHIVE_MINUTES: u64 = 1440;
/// Delay before retrying a thread creation that definitely never
/// reached Discord.
const AUTO_THREAD_RETRY_DELAY: Duration = Duration::from_millis(750);

/// Gateway message kind tracked for auto-thread planning: only
/// top-level messages (type 0) may seed threads; native replies
/// (type 19) never do. Recorded at admission and consulted by
/// [`PlatformAdapter::plan_route`], which only sees the normalised
/// event where the raw type is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AutoThreadKind {
    TopLevel,
    Reply,
}

/// FIFO-bounded string-to-string map: re-inserts update the value in
/// place, and the oldest key is evicted past capacity.
#[derive(Debug)]
struct BoundedMap {
    map: HashMap<String, String>,
    order: VecDeque<String>,
    capacity: usize,
}

impl BoundedMap {
    fn new(capacity: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
        }
    }

    fn get(&self, key: &str) -> Option<&str> {
        self.map.get(key).map(String::as_str)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    fn insert(&mut self, key: String, value: String) {
        if self.map.insert(key.clone(), value).is_none() {
            self.order.push_back(key);
            while self.order.len() > self.capacity {
                if let Some(oldest) = self.order.pop_front() {
                    self.map.remove(&oldest);
                }
            }
        }
    }
}

/// Shared auto-thread state behind one lock: known thread
/// participation, seed-to-thread resolutions, in-flight seeds, and
/// pending message kinds. Cloned into the live gateway runtime so
/// dispatch filtering and route preparation observe and record under
/// the same lock.
#[derive(Debug)]
pub(crate) struct AutoThreadState {
    /// Thread id to parent channel id (admitted thread activity or a
    /// successful thread send marks participation).
    threads: BoundedMap,
    /// Projected seed (original message id) to created thread id.
    seeds: BoundedMap,
    /// Seeds with a creation in flight right now.
    inflight: HashSet<String>,
    /// Message id to gateway kind (pending until planned).
    kinds: BoundedMap,
}

impl AutoThreadState {
    pub(crate) fn new() -> Self {
        Self {
            threads: BoundedMap::new(MAX_KNOWN_THREADS),
            seeds: BoundedMap::new(MAX_KNOWN_THREADS),
            inflight: HashSet::new(),
            kinds: BoundedMap::new(MAX_PENDING_KINDS),
        }
    }

    pub(crate) fn record_kind(&mut self, message_id: &str, kind: AutoThreadKind) {
        let value = match kind {
            AutoThreadKind::TopLevel => "top",
            AutoThreadKind::Reply => "reply",
        };
        self.kinds.insert(message_id.to_owned(), value.to_owned());
    }

    pub(crate) fn message_kind(&self, message_id: &str) -> Option<AutoThreadKind> {
        match self.kinds.get(message_id) {
            Some("reply") => Some(AutoThreadKind::Reply),
            Some(_) => Some(AutoThreadKind::TopLevel),
            None => None,
        }
    }

    /// Mark thread participation (admitted thread activity or a
    /// successful thread send).
    pub(crate) fn mark_thread(&mut self, thread_id: &str, parent_id: &str) {
        if !thread_id.is_empty() && !parent_id.is_empty() {
            self.threads
                .insert(thread_id.to_owned(), parent_id.to_owned());
        }
    }

    /// Thread id to parent channel id pairs, sorted (D7 scan scope).
    /// Used only by the live-gated scanner.
    #[cfg_attr(not(feature = "live-gateway"), allow(dead_code))]
    pub(crate) fn snapshot(&self) -> Vec<(String, String)> {
        let mut pairs: Vec<(String, String)> = self
            .threads
            .map
            .iter()
            .map(|(thread, parent)| (thread.clone(), parent.clone()))
            .collect();
        pairs.sort();
        pairs
    }

    /// Parent channel for a known thread id, resolving projected
    /// seeds to the thread created for them. Used only by live-gated code.
    #[cfg_attr(not(feature = "live-gateway"), allow(dead_code))]
    pub(crate) fn thread_parent(&self, channel_id: &str) -> Option<String> {
        if let Some(parent) = self.threads.get(channel_id) {
            return Some(parent.to_owned());
        }
        let resolved = self.seeds.get(channel_id)?;
        self.threads.get(resolved).map(str::to_owned)
    }

    /// Send target for a thread slot: the created thread when the
    /// slot is a resolved seed, otherwise the slot itself.
    pub(crate) fn resolve_target(&self, thread: &str) -> String {
        self.seeds.get(thread).unwrap_or(thread).to_owned()
    }

    /// Thread already created (or verified) for a seed.
    pub(crate) fn created_for(&self, seed: &str) -> Option<String> {
        self.seeds.get(seed).map(str::to_owned)
    }

    #[cfg(test)]
    pub(crate) fn known_count(&self) -> usize {
        self.threads.len()
    }
}

/// Discord implementation of the F3a contract.
pub struct DiscordAdapter {
    config: DiscordConfig,
    // Shared with the live-gateway task so routing edits apply to
    // in-flight dispatch without restarting the shard.
    routing: Arc<StdMutex<DiscordRouting>>,
    // Shared with the live-gateway task so dispatch filtering and
    // route preparation observe and record known threads under one
    // lock.
    auto_threads: Arc<StdMutex<AutoThreadState>>,
    // Shared with the live-gateway task so interaction tokens and
    // the settlement/verdict rendezvous live in one table.
    interactions: Arc<InteractionRegistry>,
    transport: Arc<dyn RestTransport>,
    // std mutex: only ever held for synchronous bucket bookkeeping,
    // never across an await (see transport::request_paced).
    pacer: StdMutex<BucketPacer>,
    /// Per-attachment download cap in bytes (G1 configurable via
    /// [`Self::with_attachment_cap`]); zero is rejected at the
    /// builder, never treated as unlimited.
    attachment_cap: usize,
    dedup: Mutex<DedupSet>,
    closed: AtomicBool,
    // Shared with the live-gateway task so a Failed gateway can close
    // the intake it feeds.
    inbox_tx: Arc<Mutex<Option<mpsc::Sender<InboundMessage>>>>,
    inbox_rx: Mutex<Option<mpsc::Receiver<InboundMessage>>>,
    event_tx: Arc<Mutex<Option<mpsc::Sender<Event>>>>,
    event_rx: Mutex<Option<mpsc::Receiver<Event>>>,
    /// Attached live gateway, if any (`live-gateway` feature only).
    #[cfg(feature = "live-gateway")]
    live: StdMutex<Option<Arc<crate::live::GatewayRuntime>>>,
}

impl DiscordAdapter {
    /// Build an adapter over an arbitrary transport (tests, proxies).
    /// Interaction callbacks use a dedicated no-auth client pinned to
    /// the fixed Discord origin; tests replace it with
    /// [`Self::with_interaction_transport`].
    pub fn new(config: DiscordConfig, transport: Arc<dyn RestTransport>) -> Self {
        let (tx, rx) = mpsc::channel(INBOUND_QUEUE_CAPACITY);
        let (event_tx, event_rx) = mpsc::channel(INBOUND_QUEUE_CAPACITY);
        let dedup = DedupSet::new(config.dedup_capacity);
        let interactions = Arc::new(InteractionRegistry::new(
            Arc::clone(&transport),
            Arc::new(NoAuthTransport::discord()),
        ));
        Self {
            config,
            routing: Arc::new(StdMutex::new(DiscordRouting::default())),
            auto_threads: Arc::new(StdMutex::new(AutoThreadState::new())),
            interactions,
            transport,
            pacer: StdMutex::new(BucketPacer::new()),
            attachment_cap: crate::download::DEFAULT_ATTACHMENT_CAP,
            dedup: Mutex::new(dedup),
            closed: AtomicBool::new(false),
            inbox_tx: Arc::new(Mutex::new(Some(tx))),
            inbox_rx: Mutex::new(Some(rx)),
            event_tx: Arc::new(Mutex::new(Some(event_tx))),
            event_rx: Mutex::new(Some(event_rx)),
            #[cfg(feature = "live-gateway")]
            live: StdMutex::new(None),
        }
    }

    /// Replace the routing policy used by [`Self::ingest_message`].
    /// The live-gateway task shares the policy, so edits apply to
    /// in-flight dispatch without restarting the shard.
    pub fn with_routing(self, routing: DiscordRouting) -> Self {
        *self
            .routing
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = routing;
        self
    }

    /// Set the per-attachment download cap in bytes. Zero is rejected
    /// with a panic: unlike the Python port (where 0 means unlimited),
    /// this port never performs an unbounded download.
    pub fn with_attachment_cap(mut self, bytes: usize) -> Self {
        if bytes == 0 {
            panic!("Discord attachment cap must be positive (0 is not unlimited)");
        }
        self.attachment_cap = bytes;
        self
    }

    /// Replace the no-auth interaction client (tests inject a fake).
    /// Production callbacks and `@original` cleanup never carry bot
    /// credentials, so they never reuse the bot transport.
    pub fn with_interaction_transport(self, transport: Arc<dyn RestTransport>) -> Self {
        self.interactions.set_noauth(transport);
        self
    }

    /// Attach a live gateway shard and start its single reader task
    /// under the lifecycle lock. A second call while the first task
    /// still runs keeps the first task (one sender, one task). The
    /// runner waits up to 30 seconds for READY naming
    /// [`DiscordGateway::account_id`](crate::live::DiscordGateway::account_id).
    /// Attach a live gateway shard and start its single reader task
    /// under the lifecycle lock. A second call while the first task
    /// still runs keeps the first task (one sender, one task). The
    /// runner waits up to 30 seconds for READY naming
    /// [`DiscordGateway::account_id`](crate::live::DiscordGateway::account_id).
    #[cfg(feature = "live-gateway")]
    pub fn with_gateway(self, gateway: crate::live::DiscordGateway) -> Self {
        let connector = crate::live::twilight_connector(
            gateway.token.clone(),
            &gateway.allowed_users,
            &gateway.allowed_roles,
        );
        self.with_gateway_impl(
            gateway,
            connector,
            crate::live::GatewayRetryConfig::default(),
        )
    }

    /// Attach a live gateway with an injected event source connector
    /// and retry tuning (tests). Production callers use
    /// [`Self::with_gateway`].
    #[cfg(feature = "live-gateway")]
    pub(crate) fn with_gateway_impl(
        self,
        gateway: crate::live::DiscordGateway,
        connector: Arc<dyn crate::live::GatewayConnector>,
        retry: crate::live::GatewayRetryConfig,
    ) -> Self {
        use crate::live::{GatewayRuntime, run_gateway};
        use tokio::sync::watch;

        let already_running = self
            .live
            .lock()
            .map(|live| live.as_ref().is_some_and(|runtime| !runtime.task_done()))
            .unwrap_or(false);
        if already_running {
            return self;
        }
        let (state_tx, _state_rx) = watch::channel(hermes_gateway::messaging::LiveState::Starting);
        let runtime = Arc::new(GatewayRuntime::new(
            gateway,
            connector,
            retry,
            Arc::clone(&self.transport),
            self.config.bot_user_id.clone(),
            Arc::clone(&self.routing),
            Arc::clone(&self.auto_threads),
            Arc::clone(&self.interactions),
            Arc::clone(&self.inbox_tx),
            Arc::clone(&self.event_tx),
            state_tx,
        ));
        let task = tokio::spawn(run_gateway(Arc::clone(&runtime)));
        runtime.set_task(task);
        if let Ok(mut live) = self.live.lock() {
            *live = Some(runtime);
        }
        self
    }

    /// Public handle to the attached live gateway, if any.
    #[cfg(feature = "live-gateway")]
    pub fn gateway_handle(&self) -> Option<crate::live::GatewayHandle> {
        self.live.lock().ok().and_then(|live| {
            live.as_ref()
                .map(|runtime| crate::live::GatewayHandle::new(Arc::clone(runtime)))
        })
    }

    /// Stop network intake: abort the reader task and mark the
    /// gateway Closed (a Failed diagnostic survives). Receivers stay
    /// open so queued events still drain; [`PlatformAdapter::shutdown`]
    /// closes them afterwards.
    #[cfg(feature = "live-gateway")]
    pub fn quiesce(&self) {
        if let Ok(live) = self.live.lock() {
            if let Some(runtime) = live.as_ref() {
                runtime.begin_stop();
            }
        }
    }

    /// Build an adapter with the production reqwest transport for
    /// `token`. An empty token is a construction error, not a panic.
    pub fn with_reqwest_token(
        token: impl Into<String>,
        config: DiscordConfig,
    ) -> Result<Self, AdapterError> {
        let token = token.into();
        if token.trim().is_empty() {
            return Err(AdapterError::Unavailable(
                "Discord bot token is empty (set DISCORD_BOT_TOKEN)".to_owned(),
            ));
        }
        Ok(Self::new(config, Arc::new(ReqwestTransport::new(token))))
    }

    /// Build from the environment: `DISCORD_BOT_TOKEN` is required.
    pub fn from_env() -> Result<Self, AdapterError> {
        let token = std::env::var("DISCORD_BOT_TOKEN").unwrap_or_default();
        Self::with_reqwest_token(token, DiscordConfig::default())
    }

    /// Sender half for live producers (gateway websocket task, tests).
    /// Returns `None` after shutdown.
    pub async fn inbound_sender(&self) -> Option<mpsc::Sender<InboundMessage>> {
        let guard = self.inbox_tx.lock().await;
        guard.clone()
    }

    /// Enqueue an already-normalised inbound message. Returns `false`
    /// when the adapter is shut down or the queue is full (the Python
    /// adapter drops under backpressure rather than blocking reads).
    pub async fn feed_inbound(&self, msg: InboundMessage) -> bool {
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }
        let guard = self.inbox_tx.lock().await;
        match guard.as_ref() {
            Some(tx) => tx.try_send(msg).is_ok(),
            None => false,
        }
    }

    /// Sender half for rich-event producers (live gateway task,
    /// tests). Returns `None` after shutdown.
    pub async fn event_sender(&self) -> Option<mpsc::Sender<Event>> {
        let guard = self.event_tx.lock().await;
        guard.clone()
    }

    /// Enqueue one normalised rich event for
    /// [`PlatformAdapter::next_event`]. Returns `false` when shut
    /// down or the bounded queue is full. Enqueueing never claims
    /// the event id for dedup: that happens only on core settlement
    /// acceptance (see [`PlatformAdapter::settled`]).
    pub async fn feed_event(&self, event: Event) -> bool {
        if self.closed.load(Ordering::SeqCst) {
            return false;
        }
        let guard = self.event_tx.lock().await;
        match guard.as_ref() {
            Some(tx) => tx.try_send(event).is_ok(),
            None => false,
        }
    }

    /// Parse one raw gateway `MESSAGE_CREATE` payload and enqueue it.
    ///
    /// Returns `Ok(Some(msg))` when admitted to the queue, `Ok(None)`
    /// when the payload is a kind the adapter ignores (non-default
    /// message type), and `Err(Malformed)` for unparseable payloads.
    /// Dedup and self-author filtering happen in `next_inbound`.
    pub async fn feed_gateway_message_json(
        &self,
        raw: &str,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let value: Value = serde_json::from_str(raw)
            .map_err(|e| malformed(format!("invalid JSON payload: {e}")))?;
        if let Some(kind) = value.get("type").and_then(Value::as_u64)
            && kind != 0
            && kind != 19
        {
            // Python admission only accepts default/reply message types.
            return Ok(None);
        }
        let msg = normalize_inbound_value(&value, self.config.bot_user_id.as_deref())?;
        if self.feed_inbound(msg.clone()).await {
            Ok(Some(msg))
        } else {
            Ok(None)
        }
    }

    /// Normalise one raw gateway `MESSAGE_CREATE` payload into a
    /// rich [`Event`] under the configured [`DiscordRouting`]. This
    /// only normalises: it enqueues nothing and makes no HTTP calls
    /// (producers feed the result via [`Self::feed_event`]).
    ///
    /// `parent` is the validated parent channel of the message's
    /// channel when channel metadata says it is a thread; `None` for
    /// plain channels and DMs. `known_thread` marks channels the bot
    /// is known to participate in (mention-exempt unless
    /// `thread_require_mention` is set). Returns `Ok(None)` for
    /// payloads the adapter ignores: message types other than 0/19,
    /// self-authored messages (dropped even when allowlisted),
    /// non-allowlisted or ignored guild channels, disabled DMs, and
    /// guild messages that do not address the bot. Addressing reads
    /// the explicit `<@bot>`/`<@!bot>` tag from the raw content
    /// before self-mentions are stripped; a reply ping or a quoted
    /// (forwarded/referenced) tag alone never addresses the bot.
    /// A known guild thread without parent metadata is rejected
    /// with `Err(Malformed)` (the live channel lookup that would
    /// supply the parent is a later slice).
    pub async fn ingest_message(
        &self,
        value: &Value,
        parent: Option<&str>,
        known_thread: bool,
    ) -> Result<Option<Event>, AdapterError> {
        let routing = self
            .routing
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let admitted = Self::ingest_with(
            &routing,
            self.config.bot_user_id.as_deref(),
            value,
            parent,
            known_thread,
        )
        .await?;
        let Some(event) = admitted else {
            return Ok(None);
        };
        // Track the gateway kind for plan_route (the normalised event
        // no longer carries it) and mark admitted thread activity as
        // participation.
        let kind = match value.get("type").and_then(Value::as_u64) {
            Some(19) => AutoThreadKind::Reply,
            _ => AutoThreadKind::TopLevel,
        };
        {
            let mut state = self.lock_threads();
            state.record_kind(&event.event_id, kind);
            if let Some(thread) = event.route.thread.clone() {
                let chat = event.route.chat.clone();
                state.mark_thread(&thread, &chat);
            }
        }
        Ok(Some(event))
    }

    /// Lock the shared auto-thread state (poison-tolerant: a
    /// poisoned mutex still yields its guarded state).
    fn lock_threads(&self) -> std::sync::MutexGuard<'_, AutoThreadState> {
        self.auto_threads
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Threads this adapter currently participates in (tests).
    #[cfg(test)]
    fn auto_thread_known_count(&self) -> usize {
        self.lock_threads().known_count()
    }

    /// Admission and normalization core behind [`DiscordAdapter::ingest_message`],
    /// shared with the live-gateway task so shard dispatch runs the exact
    /// D1 routing (same mentions, channel lists, thread mapping). Like
    /// the method, it only normalizes: no enqueue, no HTTP calls.
    pub(crate) async fn ingest_with(
        routing: &DiscordRouting,
        bot_id: Option<&str>,
        value: &Value,
        parent: Option<&str>,
        known_thread: bool,
    ) -> Result<Option<Event>, AdapterError> {
        if let Some(kind) = value.get("type").and_then(Value::as_u64)
            && kind != 0
            && kind != 19
        {
            // Python admission only accepts default/reply types.
            return Ok(None);
        }
        let object = value
            .as_object()
            .ok_or_else(|| malformed("inbound payload is not a JSON object"))?;
        let mut msg = normalize_inbound_value(value, bot_id)?;
        // Native channel before thread re-rooting below: attachment
        // refs persist this id, never the parent.
        let native_channel = msg.chat_id.clone();
        if bot_id.is_some_and(|bot| msg.user_id == bot) {
            return Ok(None); // self-authored: dropped even if allowed
        }
        let author = object
            .get("author")
            .and_then(Value::as_object)
            .ok_or_else(|| malformed("inbound payload author is missing or not an object"))?;
        let is_bot = match author.get("bot") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err(malformed("inbound payload author.bot is not a bool")),
        };
        let guild_id = optional_id(object, "guild_id")?;
        let parent_id = match parent {
            Some(raw) => Some(parse_snowflake(raw, "parent")?.to_string()),
            None => None,
        };
        let raw_content = match object.get("content") {
            Some(Value::String(text)) => text.clone(),
            _ => String::new(),
        };

        let route = match &guild_id {
            None => {
                // Absence of guild: DM. DMs bypass the mention gate
                // unless disabled; guild channel lists do not apply.
                if routing.disable_dms {
                    return Ok(None);
                }
                Route {
                    chat: msg.chat_id.clone(),
                    kind: Kind::Dm,
                    thread: None,
                    scope: None,
                }
            }
            Some(guild) => {
                if known_thread && parent_id.is_none() {
                    // Guild thread whose channel metadata (hence
                    // parent) is missing: reject rather than guess
                    // a route. The shard lookup supplying parents
                    // is a later slice.
                    return Err(malformed(
                        "guild thread channel metadata missing: parent channel unknown",
                    ));
                }
                if parent_id.as_deref() == Some(msg.chat_id.as_str()) {
                    return Err(malformed("thread parent id equals the thread channel id"));
                }
                // Channel lists match the channel id, the thread
                // parent id, or "*".
                let mut keys = vec![msg.chat_id.clone()];
                if let Some(parent) = &parent_id {
                    keys.push(parent.clone());
                }
                let list_matches = |list: &[String]| {
                    list.iter()
                        .any(|entry| entry == "*" || keys.iter().any(|key| key == entry))
                };
                if list_matches(&routing.ignored_channels) {
                    return Ok(None);
                }
                if !routing.allowed_channels.is_empty() && !list_matches(&routing.allowed_channels)
                {
                    return Ok(None);
                }
                let free = list_matches(&routing.free_response_channels);
                let explicit_tag = bot_id.is_some_and(|bot| {
                    raw_content.contains(&format!("<@{bot}>"))
                        || raw_content.contains(&format!("<@!{bot}>"))
                });
                let addressed = if known_thread && routing.thread_require_mention {
                    !routing.require_mention || explicit_tag || free
                } else if known_thread {
                    true
                } else {
                    !routing.require_mention || explicit_tag || free
                };
                if !addressed {
                    return Ok(None);
                }
                match &parent_id {
                    Some(parent) => {
                        // Thread: route (and the legacy chat id)
                        // stay on the parent; the actual thread id
                        // rides in `route.thread` as the native
                        // send target.
                        let thread_id = msg.chat_id.clone();
                        msg.chat_id = parent.clone();
                        Route {
                            chat: parent.clone(),
                            kind: Kind::Thread,
                            thread: Some(thread_id),
                            scope: Some(guild.clone()),
                        }
                    }
                    None => Route {
                        chat: msg.chat_id.clone(),
                        kind: Kind::Channel,
                        thread: None,
                        scope: Some(guild.clone()),
                    },
                }
            }
        };

        let event_id = msg
            .message_id
            .clone()
            .ok_or_else(|| malformed("inbound payload id missing after normalisation"))?;
        Ok(Some(Event {
            msg,
            route,
            event_id: event_id.clone(),
            files: crate::download::message_files(object, &native_channel, &event_id),
            addressed: true,
            callback: None,
            bot: is_bot,
        }))
    }

    /// Create a thread in `channel_id`. With `from_message_id` the
    /// thread is seeded from that message
    /// (`POST /channels/{id}/messages/{id}/threads`); otherwise it is
    /// a standalone channel thread. Returns the new thread id.
    pub async fn create_thread(
        &self,
        channel_id: &str,
        name: &str,
        auto_archive_minutes: u64,
        from_message_id: Option<&str>,
    ) -> Result<String, AdapterError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "discord adapter is shut down".to_owned(),
            ));
        }
        let channel_id = resolve_channel_id(channel_id)?;
        let payload = create_thread_payload(name, auto_archive_minutes)?;
        let path = match from_message_id {
            Some(message_id) => {
                let message_id = parse_snowflake(message_id, "from_message_id")?;
                format!("channels/{channel_id}/messages/{message_id}/threads")
            }
            None => format!("channels/{channel_id}/threads"),
        };
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "POST",
            &path,
            &payload,
        )
        .await?;
        outcome_id(&outcome, "thread creation")
    }

    /// POST the thread-from-message seed, with one retry after a
    /// definite transient pre-send failure and a lookup for ambiguous
    /// outcomes. Never posts a seed message (unlike the upstream
    /// fallback): a failed lookup surfaces the fixed notice instead.
    async fn create_seed_thread(
        &self,
        chat: &str,
        seed: &str,
        title: &str,
    ) -> Result<(), AdapterError> {
        let payload = create_thread_payload(title, AUTO_THREAD_ARCHIVE_MINUTES)
            .map_err(|_| thread_failure())?;
        let path = format!("channels/{chat}/messages/{seed}/threads");
        match request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "POST",
            &path,
            &payload,
        )
        .await
        {
            Ok(outcome) if (200..300).contains(&outcome.status) => {
                self.record_created_thread(chat, seed, &outcome).await
            }
            Ok(_) => Err(thread_failure()),
            Err(error) => match seed_failure_kind(&error) {
                SeedFailure::Retryable => {
                    tokio::time::sleep(AUTO_THREAD_RETRY_DELAY).await;
                    match request_paced(
                        self.transport.as_ref(),
                        &self.pacer,
                        "POST",
                        &path,
                        &payload,
                    )
                    .await
                    {
                        Ok(outcome) if (200..300).contains(&outcome.status) => {
                            self.record_created_thread(chat, seed, &outcome).await
                        }
                        Ok(_) => Err(thread_failure()),
                        Err(retry_error) => match seed_failure_kind(&retry_error) {
                            SeedFailure::Ambiguous => self.verify_seed_thread(chat, seed).await,
                            _ => Err(thread_failure()),
                        },
                    }
                }
                SeedFailure::Ambiguous => self.verify_seed_thread(chat, seed).await,
                SeedFailure::Definite => Err(thread_failure()),
            },
        }
    }

    /// Record a created thread under the same lock as the filter's
    /// known-thread state. The returned thread must root in the
    /// committed chat; any other outcome stops the turn.
    async fn record_created_thread(
        &self,
        chat: &str,
        seed: &str,
        outcome: &RestOutcome,
    ) -> Result<(), AdapterError> {
        let value: Value = serde_json::from_slice(&outcome.body).map_err(|_| thread_failure())?;
        let thread = value
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(thread_failure)?;
        let thread = parse_snowflake(thread, "thread")
            .map_err(|_| thread_failure())?
            .to_string();
        if let Some(parent) = value.get("parent_id").and_then(Value::as_str)
            && parent != chat
        {
            return Err(thread_failure());
        }
        {
            let mut state = self.lock_threads();
            state.threads.insert(thread.clone(), chat.to_owned());
            state.seeds.insert(seed.to_owned(), thread.clone());
        }
        {
            let mut dedup = self.dedup.lock().await;
            dedup.claim(&thread);
        }
        Ok(())
    }

    /// Resolve an ambiguous creation: look the seed channel up and
    /// accept it only when it is a thread parented in the committed
    /// chat. A failed lookup surfaces the fixed notice (no extra seed
    /// is ever posted).
    async fn verify_seed_thread(&self, chat: &str, seed: &str) -> Result<(), AdapterError> {
        let path = format!("channels/{seed}");
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "GET",
            &path,
            &Value::Null,
        )
        .await
        .map_err(|_| thread_failure())?;
        if !(200..300).contains(&outcome.status) {
            return Err(thread_failure());
        }
        let value: Value = serde_json::from_slice(&outcome.body).map_err(|_| thread_failure())?;
        let thread = value
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(thread_failure)?;
        parse_snowflake(thread, "id").map_err(|_| thread_failure())?;
        let is_thread = matches!(value.get("type").and_then(Value::as_i64), Some(10..=12));
        let parent_ok = value
            .get("parent_id")
            .and_then(Value::as_str)
            .is_some_and(|parent| parent == chat);
        if !is_thread || !parent_ok {
            return Err(thread_failure());
        }
        {
            let mut state = self.lock_threads();
            state.threads.insert(thread.to_owned(), chat.to_owned());
            state.seeds.insert(seed.to_owned(), thread.to_owned());
        }
        {
            let mut dedup = self.dedup.lock().await;
            dedup.claim(thread);
        }
        Ok(())
    }

    /// Bounded wait for another task's creation of the same seed
    /// (normally zero iterations: callers run sequentially).
    async fn wait_seed_inflight(&self, seed: &str) {
        for _ in 0..200 {
            let pending = self.lock_threads().inflight.contains(seed);
            if !pending {
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Native REST channel for `route`: the created thread when the
    /// route's thread slot is a resolved auto-thread seed, otherwise
    /// the thread slot itself (Discord threads are channels of their
    /// own) or the route chat. Both are validated snowflakes.
    fn thread_send_target(&self, route: &Route) -> Result<String, AdapterError> {
        match route.thread.as_deref().filter(|thread| !thread.is_empty()) {
            Some(thread) => {
                let resolved = self.lock_threads().resolve_target(thread);
                Ok(parse_snowflake(&resolved, "route.thread")?.to_string())
            }
            None => resolve_channel_id(&route.chat),
        }
    }

    /// Bulk-register application (slash) commands for the bot's
    /// application id (`PUT /applications/{id}/commands`). Discord
    /// caps one bulk registration at 100 commands; beyond that the
    /// whole sync fails, so the cap is enforced up front.
    pub async fn register_application_commands(
        &self,
        application_id: &str,
        commands: &[SlashCommandSpec],
    ) -> Result<(), AdapterError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "discord adapter is shut down".to_owned(),
            ));
        }
        put_application_commands(
            self.transport.as_ref(),
            &self.pacer,
            application_id,
            commands,
        )
        .await
    }

    /// Shared legacy poll behind `next_inbound` and the legacy
    /// branch of `next_event`: self-authored messages are dropped
    /// and replayed message ids are claimed (dropped when already
    /// seen). Returns `None` only when the receiver closes.
    async fn next_legacy_inbound(
        &self,
        rx: &mut mpsc::Receiver<InboundMessage>,
    ) -> Option<InboundMessage> {
        loop {
            let msg = rx.recv().await?;
            if let Some(bot_id) = self.config.bot_user_id.as_deref()
                && msg.user_id == bot_id
            {
                continue; // self-authored: Python admission drops these
            }
            if let Some(message_id) = msg.message_id.as_deref() {
                let mut dedup = self.dedup.lock().await;
                if dedup.claim(message_id) {
                    continue; // replay/echo of an already-seen id
                }
            }
            return Some(msg);
        }
    }

    fn ensure_open(&self) -> Result<(), AdapterError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "discord adapter is shut down".to_owned(),
            ));
        }
        Ok(())
    }

    /// Shared media/voice send. URL sources post as a normal message
    /// whose content is the caption plus the URL (Discord renders
    /// image URLs inline; this matches the upstream base-adapter
    /// link semantics). `FilePath`/`Bytes` upload as a real
    /// multipart attachment (`payload_json` + `files[0]`).
    async fn send_media_inner(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        let channel_id = resolve_channel_id(&msg.chat_id)?;
        let path = format!("channels/{channel_id}/messages");
        if let MediaSource::Url(url) = &msg.source {
            if url.trim().is_empty() {
                return Err(malformed("media url must not be empty"));
            }
            let mut parts: Vec<&str> = Vec::new();
            if let Some(caption) = msg.caption.as_deref()
                && !caption.is_empty()
            {
                parts.push(caption);
            }
            parts.push(url);
            let payload = create_message_payload(&parts.join("\n"), msg.reply_to.as_deref())?;
            let outcome = request_paced(
                self.transport.as_ref(),
                &self.pacer,
                "POST",
                &path,
                &payload,
            )
            .await?;
            return outcome_id(&outcome, "media send");
        }
        let (bytes, file_name) = match &msg.source {
            MediaSource::FilePath(file_path) => {
                let file_name = msg
                    .file_name
                    .clone()
                    .unwrap_or_else(|| base_name(file_path));
                let bytes = tokio::fs::read(file_path).await.map_err(|e| {
                    platform_err(format!(
                        "cannot read media file {}: {}",
                        base_name(file_path),
                        e.kind()
                    ))
                })?;
                (bytes, file_name)
            }
            MediaSource::Bytes(bytes) => (
                bytes.clone(),
                msg.file_name
                    .clone()
                    .unwrap_or_else(|| "file.bin".to_owned()),
            ),
            MediaSource::Url(_) => unreachable!("url handled above"),
        };
        let mut payload_json = json!({
            "content": msg.caption.clone().unwrap_or_default(),
            "attachments": [{"id": "0", "filename": file_name}],
            "allowed_mentions": {"parse": ["users"], "replied_user": true},
        });
        if let Some(reply_to) = &msg.reply_to {
            let reply_id = parse_snowflake(reply_to, "reply_to")?;
            payload_json["message_reference"] = json!({ "message_id": reply_id.to_string() });
        }
        let parts = vec![
            MultipartPart {
                name: "payload_json".to_owned(),
                file_name: None,
                content_type: None,
                data: payload_json.to_string().into_bytes(),
            },
            MultipartPart {
                name: "files[0]".to_owned(),
                file_name: Some(file_name.clone()),
                content_type: Some(mime_for(&ext_lower(&file_name)).to_owned()),
                data: bytes,
            },
        ];
        let outcome =
            request_paced_multipart(self.transport.as_ref(), &self.pacer, "POST", &path, &parts)
                .await?;
        outcome_id(&outcome, "media send")
    }
}

#[async_trait]
impl PlatformAdapter for DiscordAdapter {
    fn platform(&self) -> &str {
        "discord"
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(AdapterError::Unavailable(
                "discord adapter is shut down".to_owned(),
            ));
        }
        if msg.text.is_empty() {
            return Err(malformed("outbound message text must not be empty"));
        }
        let channel_id = resolve_channel_id(&msg.chat_id)?;
        let chunks = split_message_text(&msg.text, MAX_MESSAGE_LENGTH);
        let path = format!("channels/{channel_id}/messages");
        let mut last_receipt: Option<String> = None;
        for (index, chunk) in chunks.iter().enumerate() {
            let reply_to = if index == 0 {
                msg.reply_to.as_deref()
            } else {
                None
            };
            let payload = create_message_payload(chunk, reply_to)?;
            let outcome = request_paced(
                self.transport.as_ref(),
                &self.pacer,
                "POST",
                &path,
                &payload,
            )
            .await?;
            let outcome = if reply_to.is_some() && is_rejected_reference(&outcome) {
                // Python retries once without the reply reference when
                // Discord rejects it (50035 invalid form / 10008 gone).
                let bare = create_message_payload(chunk, None)?;
                request_paced(self.transport.as_ref(), &self.pacer, "POST", &path, &bare).await?
            } else {
                outcome
            };
            last_receipt = Some(outcome_id(&outcome, "message send")?);
        }
        match last_receipt {
            Some(receipt) => Ok(receipt),
            // split_message_text yields nothing only for empty text,
            // already rejected above; stay panic-free regardless.
            None => Err(malformed("outbound message text must not be empty")),
        }
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        let mut rx_guard = self.inbox_rx.lock().await;
        let rx = rx_guard.as_mut()?;
        self.next_legacy_inbound(rx).await
    }

    /// Cancel-safe poll over the rich queue and the legacy queue.
    /// One consumer must use either `next_event` or `next_inbound`
    /// for legacy messages; both share the legacy receiver. Rich
    /// events are preferred when both are ready. Rich dedup is by
    /// settlement only: an event whose id was already claimed (via
    /// [`Self::settled`] acceptance or a legacy claim) is dropped,
    /// and polling never claims an id — enqueueing and polling
    /// record nothing.
    async fn next_event(&self) -> Option<Event> {
        let mut rich_guard = self.event_rx.lock().await;
        let mut legacy_guard = self.inbox_rx.lock().await;
        loop {
            match (rich_guard.as_mut(), legacy_guard.as_mut()) {
                (Some(rx), Some(lx)) => tokio::select! {
                    biased;
                    rich = rx.recv() => match rich {
                        Some(event) => {
                            let dedup = self.dedup.lock().await;
                            if dedup.contains(&event.event_id) {
                                continue; // settled/claimed replay
                            }
                            return Some(event);
                        }
                        None => *rich_guard = None,
                    },
                    legacy = self.next_legacy_inbound(lx) => match legacy {
                        Some(msg) => {
                            if msg.timestamp.is_finite() {
                                return Some(Event::legacy(msg));
                            }
                        }
                        None => *legacy_guard = None,
                    },
                },
                (Some(rx), None) => match rx.recv().await {
                    Some(event) => {
                        let dedup = self.dedup.lock().await;
                        if dedup.contains(&event.event_id) {
                            continue;
                        }
                        return Some(event);
                    }
                    None => *rich_guard = None,
                },
                (None, Some(lx)) => match self.next_legacy_inbound(lx).await {
                    Some(msg) => {
                        if msg.timestamp.is_finite() {
                            return Some(Event::legacy(msg));
                        }
                    }
                    None => *legacy_guard = None,
                },
                (None, None) => return None,
            }
        }
    }

    fn limits(&self) -> Limits {
        Limits {
            text: MAX_MESSAGE_LENGTH,
            caption: MAX_MESSAGE_LENGTH,
            utf16: false,
            max_parts: None,
        }
    }

    /// Choose the auto-thread for an admitted top-level eligible guild
    /// event when auto-threading is on. Only `route` may change, and
    /// of it only the thread slot and the channel/thread kind: the
    /// chat and the event identity stay exactly as admitted. Runs
    /// synchronously with no I/O; anything the choice needs from the
    /// provider belongs in [`Self::prepare_route`].
    fn plan_route(&self, event: &mut Event) -> Result<(), AdapterError> {
        let routing = self
            .routing
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if !routing.auto_thread {
            return Ok(());
        }
        // Admitted top-level guild events only: DMs have no guild
        // scope, existing threads already carry a thread slot, and
        // slash/callback events never seed threads.
        if event.route.kind != Kind::Channel {
            return Ok(());
        }
        if event
            .route
            .thread
            .as_deref()
            .is_some_and(|thread| !thread.is_empty())
        {
            return Ok(());
        }
        if event
            .route
            .scope
            .as_deref()
            .filter(|scope| !scope.is_empty())
            .is_none()
        {
            return Ok(());
        }
        if event.callback.is_some() {
            return Ok(());
        }
        // Native replies never seed threads; the raw kind lives only
        // in the bounded pending metadata (the normalised event no
        // longer carries it), so an unknown kind proves nothing and is
        // excluded too.
        if !matches!(
            self.lock_threads().message_kind(&event.event_id),
            Some(AutoThreadKind::TopLevel)
        ) {
            return Ok(());
        }
        let keys = [event.route.chat.clone()];
        if channel_list_matches(&routing.no_thread_channels, &keys) {
            return Ok(());
        }
        if channel_list_matches(&routing.free_response_channels, &keys)
            && !routing.free_response_auto_thread
        {
            return Ok(());
        }
        let seed = match event.msg.message_id.clone().filter(|id| !id.is_empty()) {
            Some(seed) => seed,
            None if !event.event_id.is_empty() => event.event_id.clone(),
            None => return Ok(()),
        };
        // Discord's thread-from-message endpoint seeds from this same
        // id; the message and its identity stay stable.
        event.route.thread = Some(seed);
        event.route.kind = Kind::Thread;
        Ok(())
    }

    /// Seed the committed auto-thread from the validated original
    /// message. The committed route already carries the projected seed
    /// and is never mutated here (the core re-checks it afterwards):
    /// creation only has side effects. Anything other than a recorded
    /// thread stops the turn with the fixed notice.
    async fn prepare_route(&self, event: &mut Event) -> Result<(), AdapterError> {
        let Some((seed, chat)) = projected_seed(event) else {
            // Existing threads bypass creation except on a projected
            // seed id; anything else is not ours to prepare.
            return Ok(());
        };
        // Idempotent: intake ready() and worker prepared() both run
        // this for one event, and a retry re-uses the recorded thread
        // without more I/O.
        if self.lock_threads().created_for(&seed).is_some() {
            return Ok(());
        }
        self.wait_seed_inflight(&seed).await;
        if self.lock_threads().created_for(&seed).is_some() {
            return Ok(());
        }
        // Mark the seed before creating: the starter echo (or a replay
        // of the original message id) then drops at poll and cannot
        // start a second turn.
        {
            let mut dedup = self.dedup.lock().await;
            dedup.claim(&seed);
        }
        {
            let mut state = self.lock_threads();
            if state.created_for(&seed).is_some() {
                return Ok(());
            }
            state.inflight.insert(seed.clone());
        }
        let title = derive_auto_thread_name(&event.msg.text);
        let outcome = self.create_seed_thread(&chat, &seed, &title).await;
        {
            let mut state = self.lock_threads();
            state.inflight.remove(&seed);
        }
        outcome
    }

    /// Send text to `route`: a threaded route posts to the native
    /// thread channel with a cloned message and skips the reply
    /// reference (which points at a parent-channel message) instead
    /// of falling back to the parent chat.
    async fn send_to(
        &self,
        route: &Route,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        if route.chat != msg.chat_id {
            return Err(malformed("route chat does not match message chat"));
        }
        let mut effective = msg.clone();
        effective.chat_id = self.thread_send_target(route)?;
        let threaded = route
            .thread
            .as_deref()
            .is_some_and(|thread| !thread.is_empty());
        if threaded {
            effective.reply_to = None;
        }
        let receipt = self.send(&effective).await?;
        if threaded {
            // A successful thread send marks participation.
            let chat = route.chat.clone();
            self.lock_threads().mark_thread(&effective.chat_id, &chat);
        }
        Ok(receipt)
    }

    /// Send media or voice to `route` with the same native thread
    /// target and parent-reply-reference skip as [`Self::send_to`].
    async fn media_to(
        &self,
        route: &Route,
        msg: &MediaMessage,
        voice: bool,
    ) -> Result<ReceiptId, AdapterError> {
        if route.chat != msg.chat_id {
            return Err(malformed("route chat does not match message chat"));
        }
        let mut effective = msg.clone();
        effective.chat_id = self.thread_send_target(route)?;
        let threaded = route
            .thread
            .as_deref()
            .is_some_and(|thread| !thread.is_empty());
        if threaded {
            effective.reply_to = None;
        }
        let receipt = if voice {
            self.send_voice(&effective).await
        } else {
            self.send_media(&effective).await
        }?;
        if threaded {
            // A successful thread send marks participation.
            let chat = route.chat.clone();
            self.lock_threads().mark_thread(&effective.chat_id, &chat);
        }
        Ok(receipt)
    }

    /// Typing in `route` targets the native thread channel when the
    /// route carries a thread.
    async fn typing_in(&self, route: &Route) -> Result<(), AdapterError> {
        let target = self.thread_send_target(route)?;
        self.send_typing(&target).await
    }

    /// Download a referenced attachment via [`crate::download::fetch`]:
    /// the ref resolves through a fresh bot-REST metadata lookup and
    /// the bytes come only from the Discord CDN under the caller's cap.
    /// Every failure is the fixed unavailable error.
    async fn download(&self, file: &RemoteFile, max: usize) -> Result<Download, AdapterError> {
        crate::download::fetch(
            self.transport.as_ref(),
            &self.pacer,
            self.attachment_cap,
            file,
            max,
        )
        .await
    }

    /// Record a rich event id only when core accepted the delivery:
    /// accepted ids join the shared bounded dedup set (replays are
    /// then dropped at poll time); unaccepted deliveries stay
    /// claimable so a redelivery can be polled again. Nothing is
    /// recorded on enqueue. Accepted ids also advance the live
    /// gateway's recovery cursor, retained across reconnects for D7.
    /// Interaction events additionally feed the ACK rendezvous: when
    /// both settlement and the verdict are present, the one callback
    /// ACK is sent from a background task (never inline, never twice).
    async fn settled(&self, event_id: &str, accepted: bool) {
        if self.interactions.note_settled(event_id, accepted) {
            spawn_interaction_ack(&self.interactions, event_id);
        }
        if accepted && !event_id.is_empty() {
            let mut dedup = self.dedup.lock().await;
            dedup.claim(event_id);
            #[cfg(feature = "live-gateway")]
            if let Ok(live) = self.live.lock() {
                if let Some(runtime) = live.as_ref() {
                    runtime.record_settled(event_id);
                }
            }
        }
    }

    /// Learn what the core decided about a slash command or button
    /// press. The verdict only records; the ACK (and, when authorized,
    /// the prompt-button retirement) runs in a background task once
    /// both signals are present, so this returns at once with no
    /// network I/O.
    fn report_verdict(&self, event: &Event, authorized: bool) {
        if self.interactions.note_verdict(&event.event_id, authorized) {
            spawn_interaction_ack(&self.interactions, &event.event_id);
        }
    }

    /// Slash interactions render privately: their replies go through
    /// [`Self::send_for`], never the public send path. Button presses
    /// answer on the prompt's own route.
    fn private_reply(&self, event: &Event) -> bool {
        event
            .callback
            .as_ref()
            .is_some_and(|(_, action)| action.is_empty())
    }

    /// Deliver one reply chunk for an interaction event. Slash replies
    /// post normally (the interaction id is not a message, so no reply
    /// anchor may reference it) and the first one cleans up the
    /// deferred `@original` indicator through the no-auth client.
    /// Button replies use the prompt's route unchanged.
    async fn send_for(
        &self,
        event: &Event,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, AdapterError> {
        if !self.private_reply(event) {
            return self.send_to(&event.route, msg).await;
        }
        let mut effective = msg.clone();
        effective.reply_to = None;
        let receipt = self.send_to(&event.route, &effective).await?;
        if let Some((application_id, token)) = self.interactions.claim_original(&event.event_id) {
            // Token-bearing path: built, used, never logged.
            let path = original_message_path(&application_id, &token);
            // Best-effort cleanup: the reply is already delivered, so
            // a failed delete must not fail the turn.
            let _ = self
                .interactions
                .noauth_request("DELETE", &path, &Value::Null)
                .await;
        }
        Ok(receipt)
    }

    /// Send `text` with one action row of `hermes:<action>` buttons;
    /// returns the prompt message id a button press arrives with.
    /// Posts through the paced bot-auth transport to the route's
    /// native thread target with all mentions suppressed.
    async fn send_choices(
        &self,
        route: &Route,
        text: &str,
        choices: &[Choice],
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        let body = choices_payload(text, choices)?;
        let target = self.thread_send_target(route)?;
        let path = format!("channels/{target}/messages");
        let outcome =
            request_paced(self.transport.as_ref(), &self.pacer, "POST", &path, &body).await?;
        outcome_id(&outcome, "choices send")
    }

    fn capabilities(&self) -> AdapterCapabilities {
        AdapterCapabilities {
            text_send: true,
            media_send: true,
            voice_send: true,
            edit_message: true,
            delete_message: true,
            typing: true,
            reactions: true,
            chat_info: true,
        }
    }

    async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        self.send_media_inner(msg).await
    }

    /// Voice rides the same attachment upload as media (Discord
    /// renders audio attachments with an inline player). The native
    /// voice-message form (`flags=8192` + waveform, Ogg/Opus only)
    /// is not produced here.
    async fn send_voice(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        self.send_media_inner(msg).await
    }

    /// Edit via `PATCH /channels/{id}/messages/{id}`. Over-limit
    /// content is a named error (no silent truncation, no splitting).
    async fn edit_message(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
    ) -> Result<ReceiptId, AdapterError> {
        self.ensure_open()?;
        if content.chars().count() > MAX_MESSAGE_LENGTH {
            return Err(malformed(format!(
                "message text exceeds {MAX_MESSAGE_LENGTH} characters; split it first"
            )));
        }
        let channel_id = resolve_channel_id(chat_id)?;
        let message_id = parse_snowflake(message_id, "message_id")?;
        let path = format!("channels/{channel_id}/messages/{message_id}");
        let payload = json!({
            "content": content,
            "allowed_mentions": {"parse": ["users"], "replied_user": true},
        });
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "PATCH",
            &path,
            &payload,
        )
        .await?;
        outcome_id(&outcome, "message edit")
    }

    async fn delete_message(&self, chat_id: &str, message_id: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let channel_id = resolve_channel_id(chat_id)?;
        let message_id = parse_snowflake(message_id, "message_id")?;
        let path = format!("channels/{channel_id}/messages/{message_id}");
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "DELETE",
            &path,
            &json!({}),
        )
        .await?;
        if (200..300).contains(&outcome.status) {
            Ok(())
        } else {
            Err(outcome_error(&outcome, "message deletion"))
        }
    }

    /// One-shot `POST /channels/{id}/typing` (the indicator lasts
    /// ~10s; upstream refreshes on a 12s loop, this adapter has no
    /// persistent typing task — callers refresh).
    async fn send_typing(&self, chat_id: &str) -> Result<(), AdapterError> {
        self.ensure_open()?;
        let channel_id = resolve_channel_id(chat_id)?;
        let path = format!("channels/{channel_id}/typing");
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "POST",
            &path,
            &json!({}),
        )
        .await?;
        if (200..300).contains(&outcome.status) {
            Ok(())
        } else {
            Err(outcome_error(&outcome, "typing indicator"))
        }
    }

    async fn add_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        if emoji.trim().is_empty() {
            return Err(malformed("reaction emoji must not be empty"));
        }
        let channel_id = resolve_channel_id(chat_id)?;
        let message_id = parse_snowflake(message_id, "message_id")?;
        let path = format!(
            "channels/{channel_id}/messages/{message_id}/reactions/{}/@me",
            percent_encode_segment(emoji)
        );
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "PUT",
            &path,
            &json!({}),
        )
        .await?;
        if (200..300).contains(&outcome.status) {
            Ok(())
        } else {
            Err(outcome_error(&outcome, "reaction add"))
        }
    }

    async fn remove_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), AdapterError> {
        self.ensure_open()?;
        if emoji.trim().is_empty() {
            return Err(malformed("reaction emoji must not be empty"));
        }
        let channel_id = resolve_channel_id(chat_id)?;
        let message_id = parse_snowflake(message_id, "message_id")?;
        let path = format!(
            "channels/{channel_id}/messages/{message_id}/reactions/{}/@me",
            percent_encode_segment(emoji)
        );
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "DELETE",
            &path,
            &json!({}),
        )
        .await?;
        if (200..300).contains(&outcome.status) {
            Ok(())
        } else {
            Err(outcome_error(&outcome, "reaction removal"))
        }
    }

    async fn get_chat_info(&self, chat_id: &str) -> Result<ChatInfo, AdapterError> {
        self.ensure_open()?;
        let channel_id = resolve_channel_id(chat_id)?;
        let path = format!("channels/{channel_id}");
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.pacer,
            "GET",
            &path,
            &json!({}),
        )
        .await?;
        if !(200..300).contains(&outcome.status) {
            return Err(outcome_error(&outcome, "channel info"));
        }
        let value: Value = serde_json::from_slice(&outcome.body)
            .map_err(|e| platform_err(format!("channel info: unreadable success body: {e}")))?;
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                value
                    .get("recipients")
                    .and_then(Value::as_array)
                    .and_then(|recipients| recipients.first())
                    .and_then(|user| {
                        user.get("global_name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .or_else(|| user.get("username").and_then(Value::as_str))
                            .map(ToOwned::to_owned)
                    })
            })
            .unwrap_or_else(|| chat_id.to_owned());
        let chat_type = match value.get("type").and_then(Value::as_i64) {
            Some(1) => "dm",
            Some(11 | 12) => "thread",
            _ => "channel",
        };
        Ok(ChatInfo {
            name,
            chat_type: chat_type.to_owned(),
            username: None,
        })
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::SeqCst);
        // Stop the live reader first so it cannot recreate intake
        // senders or tasks while receivers drain.
        #[cfg(feature = "live-gateway")]
        if let Ok(live) = self.live.lock() {
            if let Some(runtime) = live.as_ref() {
                runtime.begin_stop();
            }
        }
        // Dropping the stored senders lets next_inbound/next_event
        // drain queued messages and then observe closure as None.
        let mut guard = self.inbox_tx.lock().await;
        *guard = None;
        let mut event_guard = self.event_tx.lock().await;
        *event_guard = None;
    }
}

/// Shared bulk-PUT behind [`DiscordAdapter::register_application_commands`]
/// and the D6 Bulk sync path: validates the 100-command cap and every
/// spec, then replaces the whole remote set with one paced PUT.
pub(crate) async fn put_application_commands(
    transport: &dyn RestTransport,
    pacer: &StdMutex<BucketPacer>,
    application_id: &str,
    commands: &[SlashCommandSpec],
) -> Result<(), AdapterError> {
    let application_id = parse_snowflake(application_id, "application_id")?;
    if commands.len() > MAX_APPLICATION_COMMANDS {
        return Err(malformed(format!(
            "bulk registration with {} commands exceeds Discord's {MAX_APPLICATION_COMMANDS} cap",
            commands.len()
        )));
    }
    let mut payloads = Vec::with_capacity(commands.len());
    for spec in commands {
        payloads.push(application_command_payload(spec)?);
    }
    let body = Value::Array(payloads);
    let path = format!("applications/{application_id}/commands");
    let outcome = request_paced(transport, pacer, "PUT", &path, &body).await?;
    if (200..300).contains(&outcome.status) {
        Ok(())
    } else {
        Err(outcome_error(&outcome, "command registration"))
    }
}

/// Send the one callback ACK from a background task. `note_*` returns
/// true only for the first signal completion, and the registry claims
/// exactly-once, so at most one ACK task ever runs per id.
fn spawn_interaction_ack(registry: &Arc<InteractionRegistry>, interaction_id: &str) {
    let registry = Arc::clone(registry);
    let interaction_id = interaction_id.to_owned();
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            let _ = registry.acknowledge(&interaction_id).await;
        });
    }
}

/// Percent-encode one URL path segment (RFC 3986 unreserved bytes
/// pass through; everything else becomes `%XX` over UTF-8). Used for
/// the emoji segment of reaction routes, which Discord requires
/// URL-encoded.
fn percent_encode_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Lowercased file extension without the dot (empty when none).
fn ext_lower(name: &str) -> String {
    match name.rsplit_once('.') {
        Some((_, ext)) => ext.to_ascii_lowercase(),
        None => String::new(),
    }
}

/// Final path component of `path`, for upload filenames.
fn base_name(path: &str) -> String {
    let tail = path.rsplit(['/', '\\']).next().unwrap_or(path);
    if tail.is_empty() {
        "file.bin".to_owned()
    } else {
        tail.to_owned()
    }
}

fn mime_for(ext: &str) -> &'static str {
    match ext {
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "mp4" => "video/mp4",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "ogg" | "opus" => "audio/ogg",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        _ => "application/octet-stream",
    }
}

/// Resolve an outbound `chat_id` to the channel snowflake to post to.
/// Accepts `<channel>` and `<channel>:<thread>` (Python send-target
/// syntax); with a thread suffix, sends go to the thread.
fn resolve_channel_id(chat_id: &str) -> Result<String, AdapterError> {
    let target = chat_id.rsplit(':').next().unwrap_or(chat_id);
    let numeric = parse_snowflake(target, "chat_id")?;
    Ok(numeric.to_string())
}

/// Fixed auto-thread failure: the turn stops with this notice and no
/// parent-channel delivery.
fn thread_failure() -> AdapterError {
    AdapterError::Platform {
        platform: "discord".to_owned(),
        message: AUTO_THREAD_FAILURE_NOTICE.to_owned(),
    }
}

/// How a thread-seed creation attempt failed. Retryable means the
/// request definitely never reached Discord (safe to POST again after
/// a short backoff); ambiguous means it may have created the thread
/// (verify with a lookup instead); definite means Discord answered
/// and the turn stops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeedFailure {
    Retryable,
    Ambiguous,
    Definite,
}

/// Classify a creation failure from the transport's fixed messages
/// (see `transport::transport_failure`): a refused connection never
/// reached Discord, a timeout or an unreadable body may have, and a
/// server answer (or anything else) is definite.
fn seed_failure_kind(error: &AdapterError) -> SeedFailure {
    match error {
        AdapterError::Platform { message, .. } => {
            let haystack = message.to_lowercase();
            if haystack.contains("connection failed") {
                SeedFailure::Retryable
            } else if haystack.contains("timed out")
                || haystack.contains("timeout")
                || haystack.contains("could not be read")
            {
                SeedFailure::Ambiguous
            } else {
                SeedFailure::Definite
            }
        }
        _ => SeedFailure::Definite,
    }
}

/// The projected auto-thread seed of a planned event: Thread kind
/// with route.thread equal to the original message snowflake.
/// Anything else (existing threads, DMs, channels) bypasses creation.
fn projected_seed(event: &Event) -> Option<(String, String)> {
    if event.route.kind != Kind::Thread {
        return None;
    }
    let thread = event
        .route
        .thread
        .as_deref()
        .filter(|thread| !thread.is_empty())?;
    let message = event
        .msg
        .message_id
        .as_deref()
        .filter(|message| !message.is_empty())?;
    if thread != message {
        return None;
    }
    Some((thread.to_owned(), event.route.chat.clone()))
}

/// Whether a channel list names one of `keys` (entries match a
/// channel id or `"*"`; ignored channels always win upstream of this
/// check at admission time).
fn channel_list_matches(list: &[String], keys: &[String]) -> bool {
    list.iter()
        .any(|entry| entry == "*" || keys.iter().any(|key| key == entry))
}

/// Derive the placeholder auto-thread title from message text,
/// matching the upstream `_derive_auto_thread_name`: strip mention
/// tokens (`<@id>`, `<@!id>`, `<@&id>`, `<#id>`), collapse whitespace,
/// `Hermes` when nothing remains, truncate past 80 characters to 77
/// plus three periods.
fn derive_auto_thread_name(text: &str) -> String {
    let mut stripped = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        let is_mention = bytes[index] == b'<'
            && index + 1 < bytes.len()
            && (bytes[index + 1] == b'@' || bytes[index + 1] == b'#');
        if is_mention {
            let mut cursor = index + 2;
            if bytes[index + 1] == b'@'
                && cursor < bytes.len()
                && (bytes[cursor] == b'!' || bytes[cursor] == b'&')
            {
                cursor += 1;
            }
            let digits = cursor;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
            if cursor > digits && cursor < bytes.len() && bytes[cursor] == b'>' {
                index = cursor + 1;
                continue;
            }
        }
        let ch = text[index..]
            .chars()
            .next()
            .expect("byte index stays on a char boundary");
        stripped.push(ch);
        index += ch.len_utf8();
    }
    let collapsed = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return "Hermes".to_owned();
    }
    if collapsed.chars().count() > 80 {
        let mut title: String = collapsed.chars().take(77).collect();
        title.push_str("...");
        title
    } else {
        collapsed
    }
}

/// Extract the created object's `id` from a 2xx outcome, or map the
/// outcome to a platform error.
fn outcome_id(
    outcome: &crate::transport::RestOutcome,
    action: &str,
) -> Result<String, AdapterError> {
    if (200..300).contains(&outcome.status) {
        let value: Value = serde_json::from_slice(&outcome.body)
            .map_err(|e| platform_err(format!("{action}: unreadable success body: {e}")))?;
        value
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| platform_err(format!("{action}: success body has no id")))
    } else {
        Err(outcome_error(outcome, action))
    }
}

/// Map a non-2xx outcome to a platform error carrying Discord's own
/// message (capped) and, for exhausted 429s, the rate-limit fact.
fn outcome_error(outcome: &crate::transport::RestOutcome, action: &str) -> AdapterError {
    let detail = discord_error_detail(&outcome.body);
    if outcome.status == 429 {
        platform_err(format!(
            "{action}: rate limited (HTTP 429) after retries: {detail}"
        ))
    } else {
        platform_err(format!("{action}: HTTP {}: {detail}", outcome.status))
    }
}

/// Pull a human-readable `message` out of a Discord error body,
/// capped so a hostile/oversized body cannot flood logs. Falls back
/// to a truncated lossy rendering of the raw body.
fn discord_error_detail(body: &[u8]) -> String {
    const CAP: usize = 512;
    let rendered = match serde_json::from_slice::<Value>(body) {
        Ok(value) => value
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("no error message")
            .to_owned(),
        Err(_) => String::from_utf8_lossy(body).into_owned(),
    };
    if rendered.chars().count() > CAP {
        rendered.chars().take(CAP).collect()
    } else {
        rendered
    }
}

/// Whether the outcome is Discord rejecting the reply reference:
/// error code 50035 (invalid form body — bad reference) or 10008
/// (unknown message — the referenced message is gone).
fn is_rejected_reference(outcome: &crate::transport::RestOutcome) -> bool {
    if outcome.status != 400 {
        return false;
    }
    match serde_json::from_slice::<Value>(&outcome.body) {
        Ok(value) => matches!(
            value.get("code").and_then(Value::as_i64),
            Some(50035 | 10008)
        ),
        Err(_) => false,
    }
}

/// Parse a complete gateway message payload into twilight's typed
/// [`TwilightMessage`]. Used by the live-gateway path; partial/test
/// payloads go through [`normalize_inbound_value`] instead.
pub fn parse_twilight_message(raw: &str) -> Result<TwilightMessage, AdapterError> {
    serde_json::from_str::<TwilightMessage>(raw)
        .map_err(|e| malformed(format!("twilight message parse failed: {e}")))
}

/// Normalise a parsed gateway payload object into [`InboundMessage`].
/// Required: `id`, `channel_id`, `author.id`, and a parseable RFC3339
/// `timestamp`. `content` defaults to empty when absent (non-text
/// payloads). Any shape violation is [`AdapterError::Malformed`].
pub fn normalize_inbound_value(
    value: &Value,
    bot_user_id: Option<&str>,
) -> Result<InboundMessage, AdapterError> {
    let object = value
        .as_object()
        .ok_or_else(|| malformed("inbound payload is not a JSON object"))?;
    let message_id = required_id(object, "id")?;
    let chat_id = required_id(object, "channel_id")?;
    let author = object
        .get("author")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed("inbound payload author is missing or not an object"))?;
    let user_id = required_id(author, "id")?;
    let content = match object.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(_) => return Err(malformed("inbound payload content is not a string")),
        None => String::new(),
    };
    let timestamp_raw = object
        .get("timestamp")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed("inbound payload timestamp is missing or not a string"))?;
    let timestamp = parse_rfc3339_to_epoch(timestamp_raw)
        .ok_or_else(|| malformed(format!("unparseable message timestamp {timestamp_raw:?}")))?;
    let text = match bot_user_id {
        Some(bot_id) => strip_self_mentions(&content, bot_id),
        None => content,
    };
    Ok(InboundMessage {
        platform: "discord".to_owned(),
        chat_id,
        user_id,
        text,
        message_id: Some(message_id),
        timestamp,
    })
}

/// Like [`required_id`] but an absent or null field yields `None`
/// (used for `guild_id`, whose absence marks a DM).
fn optional_id(
    object: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<Option<String>, AdapterError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(parse_snowflake(s, field)?.to_string())),
        Some(Value::Number(n)) => Ok(Some(parse_snowflake(&n.to_string(), field)?.to_string())),
        Some(_) => Err(malformed(format!(
            "inbound payload field {field} is not an id"
        ))),
    }
}

fn required_id(
    object: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<String, AdapterError> {
    let raw = match object.get(field) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        _ => {
            return Err(malformed(format!(
                "inbound payload field {field} is missing or not an id"
            )));
        }
    };
    let numeric = parse_snowflake(&raw, field)?;
    Ok(numeric.to_string())
}

/// Parse an RFC3339 timestamp (`2024-01-01T00:00:00.123+02:00` or
/// trailing `Z`) into epoch seconds. Returns `None` on any malformed
/// input; never panics. Kept dependency-free: Discord timestamps are
/// always UTC `Z` in practice, offsets are handled for robustness.
pub fn parse_rfc3339_to_epoch(raw: &str) -> Option<f64> {
    let raw = raw.trim();
    // Split date / time.
    let (date, time) = raw.split_once('T')?;
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: u32 = date_parts.next()?.parse().ok()?;
    let day: u32 = date_parts.next()?.parse().ok()?;
    if date_parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Split time / zone.
    let (clock, offset_seconds): (&str, i64) = if let Some(stripped) = time.strip_suffix('Z') {
        (stripped, 0)
    } else {
        let pos = time.rfind(['+', '-'])?;
        let sign: i64 = if time.as_bytes()[pos] == b'-' { -1 } else { 1 };
        let zone = &time[pos + 1..];
        let (zh, zm) = zone.split_once(':')?;
        let zh: i64 = zh.parse().ok()?;
        let zm: i64 = zm.parse().ok()?;
        (&time[..pos], sign * (zh * 3600 + zm * 60))
    };
    let (hms, fraction) = match clock.split_once('.') {
        Some((h, f)) => (h, f),
        None => (clock, ""),
    };
    let mut time_parts = hms.split(':');
    let hour: i64 = time_parts.next()?.parse().ok()?;
    let minute: i64 = time_parts.next()?.parse().ok()?;
    let second: i64 = time_parts.next()?.parse().ok()?;
    if time_parts.next().is_some()
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..61).contains(&second)
    {
        return None;
    }
    let fraction_seconds: f64 = if fraction.is_empty() {
        0.0
    } else {
        if !fraction.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        format!("0.{fraction}").parse().ok()?
    };
    let days = days_from_civil(year, month, day);
    let epoch = days * 86_400 + hour * 3_600 + minute * 60 + second - offset_seconds;
    Some(epoch as f64 + fraction_seconds)
}

/// Days since 1970-01-01 for a proleptic Gregorian date
/// (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{MultipartPart, RateLimitHeaders, RestOutcome};
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex as StdMutex;

    struct FakeTransport {
        scripted: StdMutex<VecDeque<Result<RestOutcome, AdapterError>>>,
        calls: StdMutex<Vec<(String, String, Value)>>,
        multipart_calls: StdMutex<Vec<(String, String, Vec<MultipartPart>)>>,
    }

    impl FakeTransport {
        fn new(outcomes: Vec<RestOutcome>) -> Self {
            Self::new_mixed(outcomes.into_iter().map(Ok).collect())
        }
        fn new_mixed(script: Vec<Result<RestOutcome, AdapterError>>) -> Self {
            Self {
                scripted: StdMutex::new(script.into()),
                calls: StdMutex::new(Vec::new()),
                multipart_calls: StdMutex::new(Vec::new()),
            }
        }
        fn calls(&self) -> Vec<(String, String, Value)> {
            self.calls.lock().expect("lock").clone()
        }
        fn multipart_calls(&self) -> Vec<(String, String, Vec<MultipartPart>)> {
            self.multipart_calls.lock().expect("lock").clone()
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
            match self.scripted.lock().expect("lock").pop_front() {
                Some(result) => result,
                None => Err(AdapterError::Unavailable("script exhausted".to_owned())),
            }
        }

        async fn request_multipart(
            &self,
            method: &str,
            path: &str,
            parts: &[MultipartPart],
        ) -> Result<RestOutcome, AdapterError> {
            self.multipart_calls.lock().expect("lock").push((
                method.to_owned(),
                path.to_owned(),
                parts.to_vec(),
            ));
            match self.scripted.lock().expect("lock").pop_front() {
                Some(result) => result,
                None => Err(AdapterError::Unavailable("script exhausted".to_owned())),
            }
        }
    }

    fn outcome(status: u16, body: &str) -> RestOutcome {
        RestOutcome {
            status,
            headers: RateLimitHeaders::default(),
            body: body.as_bytes().to_vec(),
        }
    }

    fn adapter_with(outcomes: Vec<RestOutcome>) -> (DiscordAdapter, Arc<FakeTransport>) {
        let fake = Arc::new(FakeTransport::new(outcomes));
        let config = DiscordConfig {
            bot_user_id: Some("999".to_owned()),
            dedup_capacity: 100,
        };
        (DiscordAdapter::new(config, fake.clone()), fake)
    }

    fn message_json(id: &str, channel: &str, author: &str, content: &str) -> String {
        json!({
            "id": id,
            "channel_id": channel,
            "author": {"id": author, "username": "someone", "bot": false},
            "content": content,
            "timestamp": "2024-01-01T00:00:00+00:00",
            "type": 0,
        })
        .to_string()
    }

    #[tokio::test]
    async fn send_returns_receipt_and_posts_payload() {
        let (adapter, fake) = adapter_with(vec![outcome(200, r#"{"id":"555"}"#)]);
        let receipt = adapter
            .send(&OutboundMessage {
                chat_id: "111".to_owned(),
                text: "hello".to_owned(),
                reply_to: Some("222".to_owned()),
            })
            .await
            .expect("send ok");
        assert_eq!(receipt, "555");
        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "channels/111/messages");
        assert_eq!(calls[0].2["content"], "hello");
        assert_eq!(calls[0].2["message_reference"]["message_id"], "222");
    }

    #[tokio::test]
    async fn send_chunks_long_text_reply_only_on_first() {
        let text = "x".repeat(2500);
        let (adapter, fake) = adapter_with(vec![
            outcome(200, r#"{"id":"a1"}"#),
            outcome(200, r#"{"id":"a2"}"#),
        ]);
        let receipt = adapter
            .send(&OutboundMessage {
                chat_id: "111".to_owned(),
                text,
                reply_to: Some("222".to_owned()),
            })
            .await
            .expect("send ok");
        assert_eq!(receipt, "a2");
        let calls = fake.calls();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].2.get("message_reference").is_some());
        assert!(calls[1].2.get("message_reference").is_none());
        assert_eq!(
            calls[1].2["content"].as_str().expect("str").chars().count(),
            500
        );
    }

    #[tokio::test]
    async fn send_rejects_empty_text_and_bad_channel_without_request() {
        let (adapter, fake) = adapter_with(vec![]);
        let empty = adapter
            .send(&OutboundMessage {
                chat_id: "111".to_owned(),
                text: String::new(),
                reply_to: None,
            })
            .await;
        assert!(matches!(empty, Err(AdapterError::Malformed { .. })));
        let bad = adapter
            .send(&OutboundMessage {
                chat_id: "not-a-channel".to_owned(),
                text: "hi".to_owned(),
                reply_to: None,
            })
            .await;
        assert!(matches!(bad, Err(AdapterError::Malformed { .. })));
        assert!(fake.calls().is_empty());
    }

    #[tokio::test]
    async fn send_maps_platform_error_body() {
        let (adapter, _fake) = adapter_with(vec![outcome(
            403,
            r#"{"message":"Missing Access","code":50001}"#,
        )]);
        let err = adapter
            .send(&OutboundMessage {
                chat_id: "111".to_owned(),
                text: "hi".to_owned(),
                reply_to: None,
            })
            .await
            .expect_err("must fail");
        match err {
            AdapterError::Platform { platform, message } => {
                assert_eq!(platform, "discord");
                assert!(message.contains("403"), "{message}");
                assert!(message.contains("Missing Access"), "{message}");
            }
            other => panic!("expected Platform error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn send_retries_once_without_rejected_reference() {
        let (adapter, fake) = adapter_with(vec![
            outcome(400, r#"{"message":"Invalid Form Body","code":50035}"#),
            outcome(200, r#"{"id":"777"}"#),
        ]);
        let receipt = adapter
            .send(&OutboundMessage {
                chat_id: "111".to_owned(),
                text: "hi".to_owned(),
                reply_to: Some("222".to_owned()),
            })
            .await
            .expect("retry ok");
        assert_eq!(receipt, "777");
        let calls = fake.calls();
        assert_eq!(calls.len(), 2);
        assert!(calls[1].2.get("message_reference").is_none());
    }

    #[tokio::test]
    async fn send_after_shutdown_is_unavailable() {
        let (adapter, _fake) = adapter_with(vec![]);
        adapter.shutdown().await;
        let err = adapter
            .send(&OutboundMessage {
                chat_id: "111".to_owned(),
                text: "hi".to_owned(),
                reply_to: None,
            })
            .await
            .expect_err("must fail");
        assert!(matches!(err, AdapterError::Unavailable(_)));
    }

    #[tokio::test]
    async fn inbound_normalizes_and_strips_self_mentions() {
        let (adapter, _fake) = adapter_with(vec![]);
        let admitted = adapter
            .feed_gateway_message_json(&message_json("1001", "111", "42", "<@999> hello <@43>"))
            .await
            .expect("feed ok")
            .expect("admitted");
        assert_eq!(admitted.platform, "discord");
        assert_eq!(admitted.chat_id, "111");
        assert_eq!(admitted.user_id, "42");
        assert_eq!(admitted.text, " hello <@43>");
        assert_eq!(admitted.message_id.as_deref(), Some("1001"));
        assert_eq!(admitted.timestamp, 1_704_067_200.0);
        let next = adapter.next_inbound().await.expect("one inbound");
        assert_eq!(next.text, " hello <@43>");
    }

    #[tokio::test]
    async fn inbound_dedup_drops_replays() {
        let (adapter, _fake) = adapter_with(vec![]);
        let raw = message_json("1001", "111", "42", "hi");
        adapter
            .feed_gateway_message_json(&raw)
            .await
            .expect("feed 1");
        adapter
            .feed_gateway_message_json(&raw)
            .await
            .expect("feed 2");
        adapter.shutdown().await;
        let first = adapter.next_inbound().await.expect("first");
        assert_eq!(first.message_id.as_deref(), Some("1001"));
        assert!(
            adapter.next_inbound().await.is_none(),
            "replay dropped, then closed"
        );
    }

    #[tokio::test]
    async fn inbound_self_authored_is_dropped() {
        let (adapter, _fake) = adapter_with(vec![]);
        adapter
            .feed_gateway_message_json(&message_json("1002", "111", "999", "own echo"))
            .await
            .expect("feed");
        adapter.shutdown().await;
        assert!(adapter.next_inbound().await.is_none());
    }

    #[tokio::test]
    async fn inbound_non_default_type_is_ignored() {
        let (adapter, _fake) = adapter_with(vec![]);
        let raw = json!({
            "id": "1003", "channel_id": "111",
            "author": {"id": "42"},
            "content": "pinned", "timestamp": "2024-01-01T00:00:00Z",
            "type": 6,
        })
        .to_string();
        let admitted = adapter
            .feed_gateway_message_json(&raw)
            .await
            .expect("feed ok");
        assert!(admitted.is_none());
    }

    #[tokio::test]
    async fn inbound_malformed_payloads_are_errors_not_panics() {
        let (adapter, _fake) = adapter_with(vec![]);
        for raw in [
            "not json",
            r#"{"channel_id":"111"}"#, // missing id/author/timestamp
            r#"{"id":"1","channel_id":"111","author":{"id":"42"},"content":42,"timestamp":"2024-01-01T00:00:00Z"}"#,
            r#"{"id":"1","channel_id":"111","author":{"id":"42"},"content":"x","timestamp":"yesterday"}"#,
            r#"{"id":"abc","channel_id":"111","author":{"id":"42"},"content":"x","timestamp":"2024-01-01T00:00:00Z"}"#,
            r#"["array", "payload"]"#,
        ] {
            let err = adapter
                .feed_gateway_message_json(raw)
                .await
                .expect_err("must be malformed");
            assert!(
                matches!(err, AdapterError::Malformed { .. }),
                "{raw} -> {err:?}"
            );
        }
    }

    #[tokio::test]
    async fn thread_creation_uses_message_route_when_seeded() {
        let (adapter, fake) = adapter_with(vec![outcome(201, r#"{"id":"31337"}"#)]);
        let thread_id = adapter
            .create_thread("111", "topic", 1440, Some("222"))
            .await
            .expect("thread ok");
        assert_eq!(thread_id, "31337");
        let calls = fake.calls();
        assert_eq!(calls[0].1, "channels/111/messages/222/threads");
        assert_eq!(calls[0].2["auto_archive_duration"], 1440);
    }

    #[tokio::test]
    async fn register_commands_bulk_puts_and_enforces_cap() {
        let (adapter, fake) = adapter_with(vec![outcome(200, "[]")]);
        let spec = SlashCommandSpec {
            name: "status".to_owned(),
            description: "Show status".to_owned(),
            options: vec![],
        };
        adapter
            .register_application_commands("4242", std::slice::from_ref(&spec))
            .await
            .expect("register ok");
        let calls = fake.calls();
        assert_eq!(calls[0].0, "PUT");
        assert_eq!(calls[0].1, "applications/4242/commands");

        let many = vec![spec; MAX_APPLICATION_COMMANDS + 1];
        let err = adapter
            .register_application_commands("4242", &many)
            .await
            .expect_err("cap enforced");
        assert!(matches!(err, AdapterError::Malformed { .. }));
    }

    #[test]
    fn rfc3339_parser_handles_z_offsets_and_fraction() {
        assert_eq!(parse_rfc3339_to_epoch("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(
            parse_rfc3339_to_epoch("2024-01-01T00:00:00+00:00"),
            Some(1_704_067_200.0)
        );
        assert_eq!(
            parse_rfc3339_to_epoch("2024-01-01T02:00:00+02:00"),
            Some(1_704_067_200.0)
        );
        assert_eq!(
            parse_rfc3339_to_epoch("2024-01-01T00:00:00.5Z"),
            Some(1_704_067_200.5)
        );
        assert_eq!(
            parse_rfc3339_to_epoch("2023-12-31T19:00:00-05:00"),
            Some(1_704_067_200.0)
        );
        assert_eq!(parse_rfc3339_to_epoch("garbage"), None);
        assert_eq!(parse_rfc3339_to_epoch("2024-13-01T00:00:00Z"), None);
        assert_eq!(parse_rfc3339_to_epoch("2024-01-01 00:00:00Z"), None);
        assert_eq!(parse_rfc3339_to_epoch("2024-01-01T25:00:00Z"), None);
        assert_eq!(parse_rfc3339_to_epoch(""), None);
    }

    #[test]
    fn empty_token_is_construction_error() {
        let err = DiscordAdapter::with_reqwest_token("", DiscordConfig::default())
            .err()
            .expect("must fail");
        assert!(matches!(err, AdapterError::Unavailable(_)));
    }

    #[test]
    fn channel_resolution_supports_thread_suffix() {
        assert_eq!(resolve_channel_id("111").expect("ok"), "111");
        assert_eq!(resolve_channel_id("111:222").expect("ok"), "222");
        assert!(resolve_channel_id("111:").is_err());
        assert!(resolve_channel_id("").is_err());
    }

    fn media_msg(source: MediaSource) -> MediaMessage {
        MediaMessage {
            chat_id: "111".to_owned(),
            source,
            caption: Some("cap".to_owned()),
            file_name: None,
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn edit_patches_message_and_returns_id() {
        let (adapter, fake) = adapter_with(vec![outcome(200, r#"{"id":"222"}"#)]);
        let receipt = adapter
            .edit_message("111", "222", "edited")
            .await
            .expect("edit ok");
        assert_eq!(receipt, "222");
        let calls = fake.calls();
        assert_eq!(calls[0].0, "PATCH");
        assert_eq!(calls[0].1, "channels/111/messages/222");
        assert_eq!(calls[0].2["content"], "edited");
    }

    #[tokio::test]
    async fn edit_over_limit_is_malformed_without_request() {
        let (adapter, fake) = adapter_with(vec![]);
        let long = "x".repeat(MAX_MESSAGE_LENGTH + 1);
        let err = adapter
            .edit_message("111", "222", &long)
            .await
            .expect_err("over-limit edit rejected");
        assert!(matches!(err, AdapterError::Malformed { .. }), "{err:?}");
        assert!(fake.calls().is_empty());
    }

    #[tokio::test]
    async fn delete_and_typing_use_expected_routes() {
        let (adapter, fake) = adapter_with(vec![outcome(204, ""), outcome(204, "")]);
        adapter
            .delete_message("111", "222")
            .await
            .expect("delete ok");
        adapter.send_typing("111").await.expect("typing ok");
        let calls = fake.calls();
        assert_eq!(calls[0].0, "DELETE");
        assert_eq!(calls[0].1, "channels/111/messages/222");
        assert_eq!(calls[1].0, "POST");
        assert_eq!(calls[1].1, "channels/111/typing");
    }

    #[tokio::test]
    async fn reactions_put_and_delete_with_encoded_emoji() {
        let (adapter, fake) = adapter_with(vec![outcome(204, ""), outcome(204, "")]);
        adapter
            .add_reaction("111", "222", "👍")
            .await
            .expect("add ok");
        adapter
            .remove_reaction("111", "222", "👍")
            .await
            .expect("remove ok");
        let calls = fake.calls();
        assert_eq!(calls[0].0, "PUT");
        assert_eq!(
            calls[0].1,
            "channels/111/messages/222/reactions/%F0%9F%91%8D/@me"
        );
        assert_eq!(calls[1].0, "DELETE");
        assert_eq!(calls[1].1, calls[0].1);
    }

    #[tokio::test]
    async fn get_chat_info_parses_channel_and_dm() {
        let (adapter, fake) = adapter_with(vec![
            outcome(200, r#"{"id":"111","name":"general","type":0}"#),
            outcome(
                200,
                r#"{"id":"111","type":1,"recipients":[{"username":"peer"}]}"#,
            ),
        ]);
        let info = adapter.get_chat_info("111").await.expect("channel info");
        assert_eq!(info.name, "general");
        assert_eq!(info.chat_type, "channel");
        let dm = adapter.get_chat_info("111").await.expect("dm info");
        assert_eq!(dm.name, "peer");
        assert_eq!(dm.chat_type, "dm");
        assert_eq!(fake.calls()[0].0, "GET");
        assert_eq!(fake.calls()[0].1, "channels/111");
    }

    #[tokio::test]
    async fn send_media_bytes_uploads_multipart_attachment() {
        let (adapter, fake) = adapter_with(vec![outcome(200, r#"{"id":"555"}"#)]);
        let mut msg = media_msg(MediaSource::Bytes(b"PNGDATA".to_vec()));
        msg.file_name = Some("pic.png".to_owned());
        let receipt = adapter.send_media(&msg).await.expect("media ok");
        assert_eq!(receipt, "555");
        let calls = fake.multipart_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "POST");
        assert_eq!(calls[0].1, "channels/111/messages");
        let parts = &calls[0].2;
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].name, "payload_json");
        let payload: Value = serde_json::from_slice(&parts[0].data).expect("payload_json parses");
        assert_eq!(payload["content"], "cap");
        assert_eq!(payload["attachments"][0]["filename"], "pic.png");
        assert_eq!(parts[1].name, "files[0]");
        assert_eq!(parts[1].file_name.as_deref(), Some("pic.png"));
        assert_eq!(parts[1].content_type.as_deref(), Some("image/png"));
        assert_eq!(parts[1].data, b"PNGDATA");
    }

    #[tokio::test]
    async fn send_media_url_posts_caption_plus_url_message() {
        let (adapter, fake) = adapter_with(vec![outcome(200, r#"{"id":"556"}"#)]);
        let receipt = adapter
            .send_media(&media_msg(MediaSource::Url(
                "https://example.invalid/a.png".to_owned(),
            )))
            .await
            .expect("media ok");
        assert_eq!(receipt, "556");
        let calls = fake.calls();
        assert_eq!(calls[0].1, "channels/111/messages");
        assert_eq!(calls[0].2["content"], "cap\nhttps://example.invalid/a.png");
        assert!(fake.multipart_calls().is_empty());
    }

    #[tokio::test]
    async fn rich_verbs_refuse_after_shutdown_and_capabilities_report() {
        let (adapter, _fake) = adapter_with(vec![]);
        let caps = adapter.capabilities();
        assert!(caps.media_send && caps.voice_send && caps.edit_message);
        assert!(caps.delete_message && caps.typing && caps.reactions && caps.chat_info);
        adapter.shutdown().await;
        let err = adapter
            .delete_message("111", "222")
            .await
            .expect_err("shut down refuses");
        assert!(matches!(err, AdapterError::Unavailable(_)));
    }

    fn adapter_with_bot(
        bot: &str,
        outcomes: Vec<RestOutcome>,
    ) -> (DiscordAdapter, Arc<FakeTransport>) {
        let fake = Arc::new(FakeTransport::new(outcomes));
        let config = DiscordConfig {
            bot_user_id: Some(bot.to_owned()),
            dedup_capacity: 100,
        };
        (DiscordAdapter::new(config, fake.clone()), fake)
    }

    #[tokio::test]
    async fn rich_thread_keeps_parent_and_native_target() {
        let (adapter, fake) = adapter_with_bot("99", vec![outcome(200, r#"{"id":"555"}"#)]);
        let adapter = adapter.with_routing(DiscordRouting::default());
        let value = json!({
            "id": "40",
            "channel_id": "20",
            "guild_id": "7",
            "author": {"id": "30", "username": "someone", "bot": false},
            "content": "hello thread",
            "timestamp": "2024-01-01T00:00:00Z",
            "type": 0,
        });
        let event = adapter
            .ingest_message(&value, Some("10"), true)
            .await
            .expect("ingest ok")
            .expect("known bot thread admits");
        assert_eq!(event.msg.chat_id, "10");
        assert_eq!(event.route.chat, "10");
        assert_eq!(event.route.thread.as_deref(), Some("20"));
        assert_eq!(event.route.scope.as_deref(), Some("7"));
        assert_eq!(event.route.kind, Kind::Thread);
        assert_eq!(event.event_id, "40");
        assert_eq!(event.msg.message_id.as_deref(), Some("40"));
        assert_eq!(event.msg.user_id, "30");
        assert!(event.addressed);
        assert!(!event.bot);

        assert!(adapter.feed_event(event.clone()).await);
        let polled = adapter.next_event().await.expect("rich event polls");
        assert_eq!(polled.route.chat, "10");
        assert_eq!(polled.route.thread.as_deref(), Some("20"));

        let receipt = adapter
            .send_to(
                &event.route,
                &OutboundMessage {
                    chat_id: "10".to_owned(),
                    text: "reply".to_owned(),
                    reply_to: Some("40".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        assert_eq!(receipt, "555");
        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "channels/20/messages");
        assert!(calls[0].2.get("message_reference").is_none());
    }

    #[tokio::test]
    async fn mention_gate_uses_raw_text() {
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting::default());
        let tagged = json!({
            "id": "41",
            "channel_id": "20",
            "guild_id": "7",
            "author": {"id": "30", "username": "someone", "bot": false},
            "content": "<@!99> hi",
            "timestamp": "2024-01-01T00:00:00Z",
            "type": 0,
        });
        let event = adapter
            .ingest_message(&tagged, None, false)
            .await
            .expect("ingest ok")
            .expect("explicit tag admits");
        assert!(event.addressed);
        assert_eq!(event.msg.text, " hi");

        let reply_ping_only = json!({
            "id": "42",
            "channel_id": "20",
            "guild_id": "7",
            "author": {"id": "30", "username": "someone", "bot": false},
            "content": "hi",
            "timestamp": "2024-01-01T00:00:00Z",
            "type": 19,
            "message_reference": {"message_id": "40", "channel_id": "20", "guild_id": "7"},
            "referenced_message": {
                "id": "40",
                "author": {"id": "99", "username": "bot", "bot": true},
                "content": "<@99> earlier",
            },
        });
        let gated = adapter
            .ingest_message(&reply_ping_only, None, false)
            .await
            .expect("ingest ok");
        assert!(
            gated.is_none(),
            "reply ping / quoted tag alone must not address the bot"
        );
    }

    #[tokio::test]
    async fn disabled_mention_gate_exempts_known_threads() {
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting {
            require_mention: false,
            thread_require_mention: true,
            ..DiscordRouting::default()
        });
        let value = json!({
            "id": "43",
            "channel_id": "20",
            "guild_id": "7",
            "author": {"id": "30", "username": "someone", "bot": false},
            "content": "no tag here",
            "timestamp": "2024-01-01T00:00:00Z",
            "type": 0,
        });
        let event = adapter
            .ingest_message(&value, Some("10"), true)
            .await
            .expect("ingest ok")
            .expect("disabled mention gate still addresses known threads");
        assert!(event.addressed);
        assert_eq!(event.route.thread.as_deref(), Some("20"));
    }

    #[tokio::test]
    async fn ingest_gates_self_types_snowflakes_and_lists() {
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting {
            allowed_channels: vec!["10".to_owned()],
            ..DiscordRouting::default()
        });
        let base = |id: &str, channel: &str, guild: Option<&str>, author: &str, ty: u64| {
            let mut value = json!({
                "id": id,
                "channel_id": channel,
                "author": {"id": author, "bot": false},
                "content": "<@99> hi",
                "timestamp": "2024-01-01T00:00:00Z",
                "type": ty,
            });
            if let Some(g) = guild {
                value["guild_id"] = json!(g);
            }
            value
        };
        // Self-authored dropped even though parent 10 is allowlisted.
        assert!(
            adapter
                .ingest_message(&base("50", "20", Some("7"), "99", 0), Some("10"), false)
                .await
                .expect("ingest ok")
                .is_none()
        );
        // Thread admitted via the parent id matching the allowlist.
        assert!(
            adapter
                .ingest_message(&base("51", "20", Some("7"), "30", 0), Some("10"), false)
                .await
                .expect("ingest ok")
                .is_some()
        );
        // Non-allowlisted parent dropped.
        assert!(
            adapter
                .ingest_message(&base("52", "21", Some("7"), "30", 0), Some("11"), false)
                .await
                .expect("ingest ok")
                .is_none()
        );
        // Message types other than 0/19 refused.
        assert!(
            adapter
                .ingest_message(&base("53", "20", Some("7"), "30", 3), Some("10"), false)
                .await
                .expect("ingest ok")
                .is_none()
        );
        // Invalid snowflake is an error, not a panic.
        let err = adapter
            .ingest_message(&base("x", "20", Some("7"), "30", 0), Some("10"), false)
            .await
            .expect_err("invalid id rejected");
        assert!(matches!(err, AdapterError::Malformed { .. }), "{err:?}");
        // Known guild thread without parent metadata rejected.
        let err = adapter
            .ingest_message(&base("54", "20", Some("7"), "30", 0), None, true)
            .await
            .expect_err("missing thread metadata rejected");
        assert!(matches!(err, AdapterError::Malformed { .. }), "{err:?}");
        // DM (no guild) admitted without a mention.
        let mut dm = base("55", "60", None, "30", 0);
        dm["content"] = json!("hello");
        let event = adapter
            .ingest_message(&dm, None, false)
            .await
            .expect("ingest ok")
            .expect("dm admitted");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, "60");
    }

    #[tokio::test]
    async fn rich_dedup_claims_only_on_accepted_settlement() {
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let value = json!({
            "id": "40",
            "channel_id": "20",
            "guild_id": "7",
            "author": {"id": "30", "username": "someone", "bot": false},
            "content": "<@99> hi",
            "timestamp": "2024-01-01T00:00:00Z",
            "type": 0,
        });
        let event = adapter
            .ingest_message(&value, None, false)
            .await
            .expect("ingest ok")
            .expect("admitted");
        assert!(adapter.feed_event(event.clone()).await);
        let first = adapter.next_event().await.expect("first delivery");
        assert_eq!(first.event_id, "40");
        // Unaccepted settlement claims nothing: redelivery polls again.
        adapter.settled("40", false).await;
        assert!(adapter.feed_event(event.clone()).await);
        let second = adapter
            .next_event()
            .await
            .expect("redelivery before settlement");
        assert_eq!(second.event_id, "40");
        // Accepted settlement claims the id; replays drop at poll.
        adapter.settled("40", true).await;
        assert!(adapter.feed_event(event).await);
        adapter.shutdown().await;
        assert!(
            adapter.next_event().await.is_none(),
            "settled replay dropped, then closed"
        );
    }

    fn guild_message(id: &str, channel: &str, author: &str, content: &str, ty: u64) -> Value {
        json!({
            "id": id,
            "channel_id": channel,
            "guild_id": "7",
            "author": {"id": author, "username": "someone", "bot": false},
            "content": content,
            "timestamp": "2024-01-01T00:00:00Z",
            "type": ty,
        })
    }

    async fn admitted_and_planned(
        adapter: &DiscordAdapter,
        id: &str,
        channel: &str,
        content: &str,
        ty: u64,
    ) -> Event {
        let value = guild_message(id, channel, "30", content, ty);
        let mut event = adapter
            .ingest_message(&value, None, false)
            .await
            .expect("ingest ok")
            .expect("admitted");
        adapter.plan_route(&mut event).expect("plan ok");
        event
    }

    fn transport_timeout() -> AdapterError {
        AdapterError::Platform {
            platform: "discord".to_owned(),
            message: "Discord API request timed out.".to_owned(),
        }
    }

    fn transport_connection_failed() -> AdapterError {
        AdapterError::Platform {
            platform: "discord".to_owned(),
            message: "Discord API connection failed.".to_owned(),
        }
    }

    #[tokio::test]
    async fn auto_thread_plan_projects_seed_for_eligible_top_level() {
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
        assert_eq!(event.route.kind, Kind::Thread);
        assert_eq!(event.route.thread.as_deref(), Some("40"));
        assert_eq!(event.route.chat, "20");
        assert_eq!(event.msg.chat_id, "20");
        assert_eq!(event.msg.message_id.as_deref(), Some("40"));
        assert_eq!(event.event_id, "40");
        assert_eq!(event.route.scope.as_deref(), Some("7"));
    }

    #[tokio::test]
    async fn auto_thread_plan_excludes_ineligible() {
        // DM: no guild scope, never threaded.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let mut dm = guild_message("50", "60", "30", "hello", 0);
        dm.as_object_mut().expect("object").remove("guild_id");
        let mut event = adapter
            .ingest_message(&dm, None, false)
            .await
            .expect("ingest ok")
            .expect("dm admitted");
        adapter.plan_route(&mut event).expect("plan ok");
        assert_eq!(event.route.kind, Kind::Dm);
        assert!(event.route.thread.is_none());

        // Existing thread: route already carries a thread.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let value = guild_message("51", "20", "30", "<@99> follow up", 0);
        let mut event = adapter
            .ingest_message(&value, Some("10"), true)
            .await
            .expect("ingest ok")
            .expect("known thread admitted");
        assert_eq!(event.route.kind, Kind::Thread);
        adapter.plan_route(&mut event).expect("plan ok");
        assert_eq!(event.route.thread.as_deref(), Some("20"));

        // Native reply: admitted by mention but never seeds a thread.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let event = admitted_and_planned(&adapter, "52", "20", "<@99> replying", 19).await;
        assert_eq!(event.route.kind, Kind::Channel);
        assert!(event.route.thread.is_none());

        // Slash/callback event: never seeds a thread. The callback is set
        // before the single plan pass, matching the intake flow.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let value = guild_message("53", "20", "30", "<@99> hi", 0);
        let mut event = adapter
            .ingest_message(&value, None, false)
            .await
            .expect("ingest ok")
            .expect("admitted");
        event.callback = Some(("query".to_owned(), "action".to_owned()));
        adapter.plan_route(&mut event).expect("plan ok");
        assert_eq!(event.route.kind, Kind::Channel);
        assert!(event.route.thread.is_none());

        // No-thread channel: stays in the parent channel.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting {
            no_thread_channels: vec!["20".to_owned()],
            ..DiscordRouting::default()
        });
        let event = admitted_and_planned(&adapter, "54", "20", "<@99> hi", 0).await;
        assert_eq!(event.route.kind, Kind::Channel);
        assert!(event.route.thread.is_none());

        // Free channel without opt-in: responds inline, no thread.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting {
            free_response_channels: vec!["20".to_owned()],
            ..DiscordRouting::default()
        });
        let event = admitted_and_planned(&adapter, "55", "20", "free hello", 0).await;
        assert!(event.route.thread.is_none());

        // Free channel with opt-in: threads like a mention.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting {
            free_response_channels: vec!["20".to_owned()],
            free_response_auto_thread: true,
            ..DiscordRouting::default()
        });
        let event = admitted_and_planned(&adapter, "56", "20", "free hello", 0).await;
        assert_eq!(event.route.thread.as_deref(), Some("56"));

        // Auto-threading disabled: admission without projection.
        let (adapter, _fake) = adapter_with_bot("99", vec![]);
        let adapter = adapter.with_routing(DiscordRouting {
            auto_thread: false,
            ..DiscordRouting::default()
        });
        let event = admitted_and_planned(&adapter, "57", "20", "<@99> hi", 0).await;
        assert_eq!(event.route.kind, Kind::Channel);
        assert!(event.route.thread.is_none());
    }

    #[tokio::test]
    async fn auto_thread_prepare_creates_thread_from_seed() {
        let fake = Arc::new(FakeTransport::new(vec![outcome(
            201,
            r#"{"id":"9000","type":11,"parent_id":"20"}"#,
        )]));
        let config = DiscordConfig {
            bot_user_id: Some("99".to_owned()),
            dedup_capacity: 100,
        };
        let adapter = DiscordAdapter::new(config, fake.clone());
        let mut event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
        assert_eq!(event.route.thread.as_deref(), Some("40"));
        adapter.prepare_route(&mut event).await.expect("prepare ok");
        // The committed route is untouched: still the projected seed.
        assert_eq!(event.route.thread.as_deref(), Some("40"));
        assert_eq!(event.route.kind, Kind::Thread);
        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "POST");
        assert_eq!(calls[0].1, "channels/20/messages/40/threads");
        assert_eq!(calls[0].2["name"], "hello");
        assert_eq!(calls[0].2["auto_archive_duration"], 1440);
        // Preparing again re-uses the recorded thread: no second POST.
        adapter
            .prepare_route(&mut event)
            .await
            .expect("re-prepare ok");
        assert_eq!(fake.calls().len(), 1);
    }

    #[tokio::test]
    async fn auto_thread_failure_has_no_parent_delivery() {
        let (adapter, fake) = adapter_with_bot(
            "99",
            vec![outcome(403, r#"{"message":"Missing Access","code":50001}"#)],
        );
        let mut event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
        let err = adapter
            .prepare_route(&mut event)
            .await
            .expect_err("403 must stop the turn");
        assert!(
            err.to_string().contains(
                "⚠️ Hermes could not create a Discord thread for this message, so the request was not processed. Please retry."
            ),
            "notice: {err}"
        );
        // Only the failed thread creation ran: no parent-channel send,
        // no retry, no seed fallback.
        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "POST");
        assert_eq!(calls[0].1, "channels/20/messages/40/threads");
        // The committed route is not prepared.
        assert_eq!(event.route.thread.as_deref(), Some("40"));
        assert_eq!(event.route.kind, Kind::Thread);
    }

    #[tokio::test]
    async fn replayed_thread_seed_uses_existing_thread() {
        let fake = Arc::new(FakeTransport::new_mixed(vec![
            Err(transport_timeout()),
            Ok(RestOutcome {
                status: 200,
                headers: RateLimitHeaders::default(),
                body: br#"{"id":"40","type":11,"parent_id":"20"}"#.to_vec(),
            }),
        ]));
        let config = DiscordConfig {
            bot_user_id: Some("99".to_owned()),
            dedup_capacity: 100,
        };
        let adapter = DiscordAdapter::new(config, fake.clone());
        let mut event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
        adapter
            .prepare_route(&mut event)
            .await
            .expect("verified thread re-used");
        let calls = fake.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "POST");
        assert_eq!(calls[0].1, "channels/20/messages/40/threads");
        assert_eq!(calls[1].0, "GET");
        assert_eq!(calls[1].1, "channels/40");
        // No duplicate starter: exactly one creation attempt, no seed message.
        assert!(
            !calls
                .iter()
                .any(|(method, path, _)| method == "POST" && path == "channels/20/messages"),
            "no seed message may be posted"
        );
        // Preparing again re-uses the verified thread without more I/O.
        adapter
            .prepare_route(&mut event)
            .await
            .expect("re-prepare ok");
        assert_eq!(fake.calls().len(), 2);
    }

    #[tokio::test]
    async fn auto_thread_prepare_retries_definite_transient_once() {
        let fake = Arc::new(FakeTransport::new_mixed(vec![
            Err(transport_connection_failed()),
            Ok(RestOutcome {
                status: 201,
                headers: RateLimitHeaders::default(),
                body: br#"{"id":"9001","type":11,"parent_id":"20"}"#.to_vec(),
            }),
        ]));
        let config = DiscordConfig {
            bot_user_id: Some("99".to_owned()),
            dedup_capacity: 100,
        };
        let adapter = DiscordAdapter::new(config, fake.clone());
        let mut event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
        adapter.prepare_route(&mut event).await.expect("retry ok");
        let calls = fake.calls();
        assert_eq!(calls.len(), 2);
        assert!(
            calls
                .iter()
                .all(|(method, path, _)| method == "POST"
                    && path == "channels/20/messages/40/threads")
        );
    }

    #[test]
    fn auto_thread_name_derivation_matches_upstream() {
        assert_eq!(derive_auto_thread_name("<@123> hello"), "hello");
        assert_eq!(derive_auto_thread_name("<@!123> hey <@&456> <#789>"), "hey");
        assert_eq!(
            derive_auto_thread_name("  lots   of\nspace\t here "),
            "lots of space here"
        );
        assert_eq!(derive_auto_thread_name(""), "Hermes");
        assert_eq!(derive_auto_thread_name("   "), "Hermes");
        assert_eq!(derive_auto_thread_name("<@123>"), "Hermes");
        assert_eq!(derive_auto_thread_name("a<@1>b"), "ab");
        assert_eq!(
            derive_auto_thread_name("not a <mention> here"),
            "not a <mention> here"
        );
        let eighty = "x".repeat(80);
        assert_eq!(derive_auto_thread_name(&eighty), eighty);
        let long = "x".repeat(81);
        let derived = derive_auto_thread_name(&long);
        assert_eq!(derived, format!("{}...", "x".repeat(77)));
        assert_eq!(derived.chars().count(), 80);
        let wide = "é".repeat(81);
        assert_eq!(
            derive_auto_thread_name(&wide).chars().count(),
            80,
            "truncation counts characters, not bytes"
        );
    }

    #[tokio::test]
    async fn auto_thread_send_uses_created_thread() {
        let fake = Arc::new(FakeTransport::new(vec![
            outcome(201, r#"{"id":"9000","type":11,"parent_id":"20"}"#),
            outcome(200, r#"{"id":"9001"}"#),
        ]));
        let config = DiscordConfig {
            bot_user_id: Some("99".to_owned()),
            dedup_capacity: 100,
        };
        let adapter = DiscordAdapter::new(config, fake.clone());
        let mut event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
        adapter.prepare_route(&mut event).await.expect("prepare ok");
        let receipt = adapter
            .send_to(
                &event.route,
                &OutboundMessage {
                    chat_id: "20".to_owned(),
                    text: "reply".to_owned(),
                    reply_to: Some("40".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        assert_eq!(receipt, "9001");
        let calls = fake.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].1, "channels/9000/messages");
        assert!(
            calls[1].2.get("message_reference").is_none(),
            "no parent reply reference in the thread"
        );
    }

    #[tokio::test]
    async fn auto_thread_known_threads_bounded() {
        let script = vec![outcome(200, r#"{"id":"1"}"#); MAX_KNOWN_THREADS + 1];
        let (adapter, _fake) = adapter_with(script);
        for index in 0..=MAX_KNOWN_THREADS {
            let thread = (1000 + index).to_string();
            let route = Route {
                chat: "20".to_owned(),
                kind: Kind::Thread,
                thread: Some(thread),
                scope: Some("7".to_owned()),
            };
            adapter
                .send_to(
                    &route,
                    &OutboundMessage {
                        chat_id: "20".to_owned(),
                        text: "hi".to_owned(),
                        reply_to: None,
                    },
                )
                .await
                .expect("send ok");
        }
        assert_eq!(adapter.auto_thread_known_count(), MAX_KNOWN_THREADS);
    }

    #[tokio::test]
    async fn auto_thread_prepare_verify_rejects_wrong_parent() {
        for body in [
            br#"{"id":"40","type":11,"parent_id":"21"}"#.as_slice(),
            br#"{"id":"40","type":0}"#.as_slice(),
        ] {
            let fake = Arc::new(FakeTransport::new_mixed(vec![
                Err(transport_timeout()),
                Ok(RestOutcome {
                    status: 200,
                    headers: RateLimitHeaders::default(),
                    body: body.to_vec(),
                }),
            ]));
            let config = DiscordConfig {
                bot_user_id: Some("99".to_owned()),
                dedup_capacity: 100,
            };
            let adapter = DiscordAdapter::new(config, fake.clone());
            let mut event = admitted_and_planned(&adapter, "40", "20", "<@99> hello", 0).await;
            let err = adapter
                .prepare_route(&mut event)
                .await
                .expect_err("mismatched lookup must stop the turn");
            assert!(
                err.to_string().contains(
                    "⚠️ Hermes could not create a Discord thread for this message, so the request was not processed. Please retry."
                ),
                "notice: {err}"
            );
            assert_eq!(fake.calls().len(), 2);
        }
    }
}
