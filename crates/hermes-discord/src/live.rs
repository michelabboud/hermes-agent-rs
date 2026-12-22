//! Live Discord gateway connection (Cargo feature `live-gateway`,
//! default off).
//!
//! [`DiscordAdapter::with_gateway`](crate::adapter::DiscordAdapter::with_gateway)
//! attaches a [`DiscordGateway`] and spawns one reader task driving a
//! twilight [`Shard`](twilight_gateway::Shard) with the intents the
//! Python adapter derives — message content always, guild state (for
//! thread/channel membership), guild messages + DMs, voice states,
//! and server members only when the allowlists actually name
//! usernames/roles (an unneeded privileged intent keeps the bot
//! offline) — and dispatches `MESSAGE_CREATE` events through D1's
//! normalizer into the adapter's rich event queue.
//!
//! Twilight owns heartbeat, identify and resume inside each shard.
//! The runner observes the stream: READY gates on the configured
//! account id, thread events (plus `GUILD_CREATE` and
//! `THREAD_LIST_SYNC` state) feed the thread-parent cache, a paced
//! `GET channels/{id}` covers cache misses, and disconnects either
//! resume on the same shard or — for true shard exits and intake
//! saturation — recreate the shard with backoff. Wrong-identity
//! READY and non-retryable closes enter [`LiveState::Failed`] and
//! close the intake. Twilight errors are never rendered into strings
//! (their `Display` can embed request URLs); every diagnostic here
//! is a fixed message plus at most a numeric close code.
//!
//! The default build feeds inbound messages through the injected
//! channel (`feed_gateway_message_json` / `feed_inbound`), which is
//! what tests and embedders without a live token use. This module is
//! only compiled with `--features live-gateway`; its tests drive the
//! runner through an injected [`GatewayEventSource`] with no network.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::messaging::LiveState;
use hermes_gateway::{Event as GatewayEvent, InboundMessage};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use twilight_gateway::{
    EventTypeFlags, Intents, Shard, ShardId, ShardState, StreamExt as _,
    error::ReceiveMessageErrorType,
};
use twilight_model::application::interaction::Interaction;
use twilight_model::channel::Channel;
use twilight_model::channel::message::MessageType;
use twilight_model::gateway::CloseCode;
use twilight_model::gateway::event::Event;
use twilight_model::gateway::payload::incoming::{GuildCreate, MessageCreate, ThreadListSync};

use crate::adapter::{AutoThreadKind, AutoThreadState, DiscordAdapter, DiscordRouting};
use crate::interactions::{ACK_WAIT, InteractionRegistry, channel_and_guild, decode_interaction};
use crate::pacing::BucketPacer;
use crate::payload::{SlashCommandSpec, parse_snowflake, strip_self_mentions};
use crate::recovery::{
    PAGE_SIZE, PageFetch, PendingPage, ScanScopeError, clamp_limit, clamp_max_dispatches,
    clamp_window_seconds, fetch_history_page, is_numeric_id, load_checkpoint, parent_allowed,
    resolve_scan_channels, save_checkpoint, select_offerable,
};
use crate::transport::{RestTransport, now_seconds, request_paced};

/// Decide whether the privileged Server Members intent is needed:
/// true when any allowlist entry is a non-numeric username or any
/// role allowlist is non-empty (Python `_needs_server_members_intent`).
pub fn needs_server_members_intent(allowed_users: &[String], allowed_roles: &[String]) -> bool {
    !allowed_roles.is_empty()
        || allowed_users
            .iter()
            .any(|u| !u.is_empty() && !u.chars().all(|c| c.is_ascii_digit()) && u != "*")
}

/// Intents for the live shard (message content is always requested).
/// `GUILDS` carries the thread/channel state the thread-parent cache
/// is built from.
pub fn live_intents(want_server_members: bool) -> Intents {
    let mut intents = Intents::GUILDS
        | Intents::GUILD_MESSAGES
        | Intents::DIRECT_MESSAGES
        | Intents::MESSAGE_CONTENT
        | Intents::GUILD_VOICE_STATES;
    if want_server_members {
        intents |= Intents::GUILD_MEMBERS;
    }
    intents
}

/// Newer of two snowflake ids (numeric compare, lexical fallback).
fn snowflake_max(first: &str, second: &str) -> String {
    match (first.parse::<u64>(), second.parse::<u64>()) {
        (Ok(x), Ok(y)) => {
            if x >= y {
                first.to_owned()
            } else {
                second.to_owned()
            }
        }
        _ => {
            if first >= second {
                first.to_owned()
            } else {
                second.to_owned()
            }
        }
    }
}

/// Convert one twilight `MESSAGE_CREATE` payload into the frozen
/// inbound shape, stripping self-mention tokens when `bot_user_id`
/// is known.
pub fn inbound_from_twilight(
    message: &twilight_model::channel::message::Message,
    bot_user_id: Option<&str>,
) -> InboundMessage {
    let content = match bot_user_id {
        Some(bot_id) => strip_self_mentions(&message.content, bot_id),
        None => message.content.clone(),
    };
    InboundMessage {
        platform: "discord".to_owned(),
        chat_id: message.channel_id.to_string(),
        user_id: message.author.id.to_string(),
        text: content,
        message_id: Some(message.id.to_string()),
        timestamp: message.timestamp.as_micros() as f64 / 1_000_000.0,
    }
}

/// Events the runner subscribes to on every shard: message creates
/// and interaction creates for dispatch, READY/Resumed for lifecycle,
/// and the thread/guild state the thread-parent cache is built from.
const WANTED_EVENTS: EventTypeFlags = EventTypeFlags::MESSAGE_CREATE
    .union(EventTypeFlags::INTERACTION_CREATE)
    .union(EventTypeFlags::READY)
    .union(EventTypeFlags::RESUMED)
    .union(EventTypeFlags::THREAD_CREATE)
    .union(EventTypeFlags::THREAD_UPDATE)
    .union(EventTypeFlags::THREAD_LIST_SYNC)
    .union(EventTypeFlags::GUILD_CREATE);

/// Default backoff between shard reconnect attempts: 1, 2, 4, 8, 16
/// seconds, capped at 30.
const DEFAULT_RETRY_DELAYS: [u64; 6] = [1, 2, 4, 8, 16, 30];
/// How long a fresh connection may take to yield READY.
const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(30);
/// Upper bound on one post-READY command-sync job. Rate-limit waits
/// inside are paced by [`request_paced`](crate::transport::request_paced);
/// the timeout only caps the whole job so a saturated bucket cannot
/// pin the task forever.
const COMMAND_SYNC_TIMEOUT: Duration = Duration::from_secs(300);

/// Fixed command-sync outcome strings (paths, ids and tokens never
/// enter diagnostics).
const SYNC_STATUS_OFF: &str = "command sync is off by policy; no requests were made";
const SYNC_STATUS_OK: &str = "command sync completed";
const SYNC_STATUS_NO_IDENTITY: &str = "command sync skipped: no authenticated application id";
const SYNC_STATUS_FAILED: &str = "command sync failed; will not retry on this connection";

/// Fixed diagnostic when READY names another account.
const DIAG_WRONG_IDENTITY: &str = "Discord gateway READY reported a different bot user id than the configured account id; intake closed.";
/// Fixed diagnostic for terminal disallowed-intents closes (4014).
const DIAG_DISALLOWED_INTENTS: &str = "Discord gateway rejected the connection with close code 4014 (disallowed intents); enable the privileged intents for this bot in the Discord Developer Portal, then restart.";
/// Fixed diagnostic when no READY arrives before the startup deadline.
const DIAG_READY_TIMEOUT: &str =
    "Discord gateway did not send READY before the startup deadline; intake closed.";
/// Fixed diagnostic when the connection drops before READY.
const DIAG_LOST_BEFORE_READY: &str =
    "Discord gateway connection failed before READY; intake closed.";
/// Fixed diagnostic for non-retryable closes (numeric code only).
fn diag_fatal_close(code: Option<u16>) -> String {
    match code {
        Some(code) => format!(
            "Discord gateway closed the connection with non-retryable code {code}; intake closed."
        ),
        None => "Discord gateway closed the connection without a retryable signal; intake closed."
            .to_owned(),
    }
}

/// D7 recovery inputs for one Discord account.
#[derive(Debug, Clone)]
pub struct DiscordRecovery {
    /// Whether missed-message backfill runs after reconnects.
    pub enabled: bool,
    /// Channels covered by backfill: `None` (unset) scans the
    /// allowed/free union; `Some(vec![])` is an explicit empty that
    /// disables the scan even when the union is non-empty.
    pub channels: Option<Vec<String>>,
    /// How far back each scan looks, in seconds.
    pub window_seconds: u64,
    /// Page size per channel scan.
    pub limit: u16,
    /// Maximum dispatches per reconnect.
    pub max_dispatches: u16,
}

/// Slash-command sync mode (owned by D6; defined in
/// [`crate::interactions`] beside the sync worker and re-exported
/// here so gateway setup keeps its existing path).
pub use crate::interactions::CommandSync;

/// Live-gateway configuration for one Discord account.
pub struct DiscordGateway {
    /// Bot token used for the single shard connection.
    pub token: String,
    /// Expected bot user id; READY must name exactly this account.
    pub account_id: String,
    /// Allowed users (ids or names; names imply the members intent).
    pub allowed_users: Vec<String>,
    /// Allowed roles (non-empty implies the members intent).
    pub allowed_roles: Vec<String>,
    /// Checkpoint path for gateway resume state (owned by D7).
    pub checkpoint: PathBuf,
    /// Missed-message backfill inputs.
    pub recovery: DiscordRecovery,
    /// Slash command specs to register (owned by D6).
    pub commands: Vec<SlashCommandSpec>,
    /// Slash-command sync mode.
    pub command_sync: CommandSync,
}

// The token stays out of `Debug`: gateway state may be inspected by
// setup checks whose output must never carry credentials.
impl std::fmt::Debug for DiscordGateway {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscordGateway")
            .field("account_id", &self.account_id)
            .field("allowed_users", &self.allowed_users)
            .field("allowed_roles", &self.allowed_roles)
            .field("checkpoint", &self.checkpoint)
            .field("recovery", &self.recovery)
            .field("commands", &self.commands)
            .field("command_sync", &self.command_sync)
            .finish_non_exhaustive()
    }
}

/// One item from a [`GatewayEventSource`].
#[derive(Debug)]
pub enum SourceItem {
    /// A parsed gateway event.
    Event(Event),
    /// The transport/session dropped. Retryable losses resume on the
    /// same source; terminal ones fail the gateway without retry.
    Disconnect {
        /// Whether a retry may recover.
        retryable: bool,
        /// Terminal 4014 (disallowed intents): never retry, surface
        /// the fixed setup diagnostic instead.
        disallowed_intents: bool,
    },
}

/// Async source of gateway items. The production source wraps one
/// twilight shard; tests inject a scripted channel.
#[async_trait]
pub trait GatewayEventSource: Send {
    /// Yield the next item, or `None` when the stream truly ends.
    async fn next_item(&mut self) -> Option<SourceItem>;
}

/// Builds one [`GatewayEventSource`] per connection attempt.
pub trait GatewayConnector: Send + Sync {
    /// Create the source for a (re)connection attempt.
    fn connect(&self) -> Box<dyn GatewayEventSource>;
}

/// Retry tuning for the gateway runner.
#[derive(Debug, Clone)]
pub struct GatewayRetryConfig {
    /// Backoff per consecutive failure (`delays[min(failures-1,
    /// len-1)]`); empty means retry immediately (tests).
    pub delays: Vec<Duration>,
    /// How long a fresh connection may take to yield READY.
    pub ready_timeout: Duration,
}

impl Default for GatewayRetryConfig {
    fn default() -> Self {
        Self {
            delays: DEFAULT_RETRY_DELAYS
                .iter()
                .map(|secs| Duration::from_secs(*secs))
                .collect(),
            ready_timeout: DEFAULT_READY_TIMEOUT,
        }
    }
}

/// Classify a gateway close frame without rendering any Twilight
/// value: only the numeric code is inspected.
fn classify_close(code: Option<u16>) -> SourceItem {
    match code {
        Some(4014) => SourceItem::Disconnect {
            retryable: false,
            disallowed_intents: true,
        },
        Some(code) => {
            let retryable = CloseCode::try_from(code)
                .map(CloseCode::can_reconnect)
                .unwrap_or(true);
            SourceItem::Disconnect {
                retryable,
                disallowed_intents: false,
            }
        }
        None => SourceItem::Disconnect {
            retryable: true,
            disallowed_intents: false,
        },
    }
}

/// Production source: one twilight shard with heartbeat, identify and
/// resume handled inside Twilight.
struct ShardSource {
    shard: Shard,
}

#[async_trait]
impl GatewayEventSource for ShardSource {
    async fn next_item(&mut self) -> Option<SourceItem> {
        loop {
            match self.shard.next_event(WANTED_EVENTS).await {
                Some(Ok(Event::GatewayClose(frame))) => {
                    return Some(classify_close(frame.as_ref().map(|frame| frame.code)));
                }
                Some(Ok(event)) => return Some(SourceItem::Event(event)),
                Some(Err(error)) => {
                    // Never render the error: its Display may embed a
                    // request URL. Reconnect-class errors surface as a
                    // retryable loss; unparseable messages are skipped;
                    // a fatally closed shard ends the stream.
                    if matches!(self.shard.state(), ShardState::FatallyClosed) {
                        return Some(SourceItem::Disconnect {
                            retryable: false,
                            disallowed_intents: false,
                        });
                    }
                    if matches!(error.kind(), ReceiveMessageErrorType::Reconnect) {
                        return Some(SourceItem::Disconnect {
                            retryable: true,
                            disallowed_intents: false,
                        });
                    }
                }
                None => {
                    if matches!(self.shard.state(), ShardState::FatallyClosed) {
                        return Some(SourceItem::Disconnect {
                            retryable: false,
                            disallowed_intents: false,
                        });
                    }
                    return None;
                }
            }
        }
    }
}

/// Production connector: one fresh shard per connection attempt.
struct TwilightConnector {
    token: String,
    intents: Intents,
}

impl GatewayConnector for TwilightConnector {
    fn connect(&self) -> Box<dyn GatewayEventSource> {
        Box::new(ShardSource {
            shard: Shard::new(ShardId::ONE, self.token.clone(), self.intents),
        })
    }
}

/// How a dispatch attempt ended.
enum DispatchOutcome {
    /// Admitted (or ignored) without backpressure.
    Settled,
    /// The intake queue was full: reconnect for replay/backfill.
    Saturated,
}

/// RAII reader count: exactly one source is read at a time; the
/// gauge proves no second reader spawns across resume/reconnect.
pub(crate) struct ReaderGuard {
    runtime: Arc<GatewayRuntime>,
}

impl Drop for ReaderGuard {
    fn drop(&mut self) {
        self.runtime.readers_now.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Shard-owned gateway state behind [`DiscordAdapter::with_gateway`](crate::adapter::DiscordAdapter::with_gateway).
/// Cloneable handle: the adapter owns one `Arc` of this, the reader
/// task and every [`GatewayHandle`] share it.
pub(crate) struct GatewayRuntime {
    config: DiscordGateway,
    connector: Arc<dyn GatewayConnector>,
    retry: GatewayRetryConfig,
    transport: Arc<dyn RestTransport>,
    lookup_pacer: StdMutex<BucketPacer>,
    bot_user_id: Option<String>,
    routing: Arc<StdMutex<DiscordRouting>>,
    auto_threads: Arc<StdMutex<AutoThreadState>>,
    interactions: Arc<InteractionRegistry>,
    inbox_tx: Arc<tokio::sync::Mutex<Option<mpsc::Sender<InboundMessage>>>>,
    event_tx: Arc<tokio::sync::Mutex<Option<mpsc::Sender<GatewayEvent>>>>,
    /// The single event sender, cloned lazily on first dispatch.
    sender_slot: StdMutex<Option<mpsc::Sender<GatewayEvent>>>,
    state_tx: watch::Sender<LiveState>,
    task: StdMutex<Option<JoinHandle<()>>>,
    enabled: AtomicBool,
    /// Thread channel id -> parent channel id (`None` once validated
    /// as a plain channel, so lookups are not repeated).
    thread_parents: StdMutex<HashMap<String, Option<String>>>,
    /// Last settled rich event id, retained across reconnects for D7.
    last_settled: StdMutex<Option<String>>,
    /// D7 per-channel cursors: channel id to last settled message id.
    recovery_cursors: StdMutex<HashMap<String, String>>,
    /// D7 known thread ids retained for checkpoint persistence.
    recovery_threads: StdMutex<Vec<String>>,
    /// D7 channels with an active recovery page: live events for
    /// these wait behind the page (recovery offers first, core dedup
    /// absorbs any duplicate).
    recovery_active: StdMutex<HashSet<String>>,
    /// D7 offered-but-unsettled pages per channel; only an unbroken
    /// settled prefix advances the persisted cursor.
    recovery_pending: StdMutex<HashMap<String, PendingPage>>,
    /// D7 scanner guard: at most one bounded job per connection.
    recovery_scan_running: AtomicBool,
    /// Fixed setup diagnostic (4014, wrong identity, fatal close).
    setup_error: StdMutex<Option<String>>,
    /// READY identity and application id from the latest READY.
    ready_identity: StdMutex<Option<(String, String)>>,
    /// Latest command-sync outcome as a fixed status string (D6).
    command_sync_status: StdMutex<Option<String>>,
    /// Sync-job guard: at most one bounded job per connection.
    command_sync_running: AtomicBool,
    readers_now: AtomicUsize,
    readers_max: AtomicUsize,
}

/// Production connector for one account: intents follow the same
/// allowlist rule as the Python adapter (server members only when
/// usernames or roles are named).
pub(crate) fn twilight_connector(
    token: String,
    allowed_users: &[String],
    allowed_roles: &[String],
) -> Arc<dyn GatewayConnector> {
    Arc::new(TwilightConnector {
        token,
        intents: live_intents(needs_server_members_intent(allowed_users, allowed_roles)),
    })
}

impl GatewayRuntime {
    /// Build the shard-owned state for one attached gateway.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        config: DiscordGateway,
        connector: Arc<dyn GatewayConnector>,
        retry: GatewayRetryConfig,
        transport: Arc<dyn RestTransport>,
        bot_user_id: Option<String>,
        routing: Arc<StdMutex<DiscordRouting>>,
        auto_threads: Arc<StdMutex<AutoThreadState>>,
        interactions: Arc<InteractionRegistry>,
        inbox_tx: Arc<tokio::sync::Mutex<Option<mpsc::Sender<InboundMessage>>>>,
        event_tx: Arc<tokio::sync::Mutex<Option<mpsc::Sender<GatewayEvent>>>>,
        state_tx: watch::Sender<LiveState>,
    ) -> Self {
        Self {
            config,
            connector,
            retry,
            transport,
            lookup_pacer: StdMutex::new(BucketPacer::new()),
            bot_user_id,
            routing,
            auto_threads,
            interactions,
            inbox_tx,
            event_tx,
            sender_slot: StdMutex::new(None),
            state_tx,
            task: StdMutex::new(None),
            enabled: AtomicBool::new(true),
            thread_parents: StdMutex::new(HashMap::new()),
            last_settled: StdMutex::new(None),
            recovery_cursors: StdMutex::new(HashMap::new()),
            recovery_threads: StdMutex::new(Vec::new()),
            recovery_active: StdMutex::new(HashSet::new()),
            recovery_pending: StdMutex::new(HashMap::new()),
            recovery_scan_running: AtomicBool::new(false),
            setup_error: StdMutex::new(None),
            ready_identity: StdMutex::new(None),
            command_sync_status: StdMutex::new(None),
            command_sync_running: AtomicBool::new(false),
            readers_now: AtomicUsize::new(0),
            readers_max: AtomicUsize::new(0),
        }
    }

    /// Store the reader task handle (one sender, one task).
    pub(crate) fn set_task(&self, task: JoinHandle<()>) {
        if let Ok(mut slot) = self.task.lock() {
            *slot = Some(task);
        }
    }

    /// Backoff for the `failures`-th consecutive failure (1-based),
    /// capped at the last configured delay.
    pub(crate) fn backoff_delay(&self, failures: usize) -> Duration {
        if self.retry.delays.is_empty() {
            return Duration::ZERO;
        }
        let index = failures.saturating_sub(1).min(self.retry.delays.len() - 1);
        self.retry.delays[index]
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }

    pub(crate) fn state(&self) -> LiveState {
        *self.state_tx.borrow()
    }

    pub(crate) fn subscribe(&self) -> watch::Receiver<LiveState> {
        self.state_tx.subscribe()
    }

    /// Record a state transition; watchers see every change.
    pub(crate) fn set_state(&self, next: LiveState) {
        if *self.state_tx.borrow() == next {
            return;
        }
        let _ = self.state_tx.send(next);
    }

    /// Enter Closed unless already Failed (a Failed diagnostic must
    /// survive purposeful shutdown for setup checks).
    pub(crate) fn set_closed(&self) {
        if !matches!(self.state(), LiveState::Failed) {
            self.set_state(LiveState::Closed);
        }
    }

    /// Stop the reader task and mark the gateway closed. Synchronous:
    /// abort, stores and watch sends never block.
    pub(crate) fn begin_stop(&self) {
        self.enabled.store(false, Ordering::SeqCst);
        if let Ok(mut task) = self.task.lock() {
            if let Some(handle) = task.take() {
                handle.abort();
            }
        }
        self.set_closed();
    }

    pub(crate) fn task_done(&self) -> bool {
        self.task
            .lock()
            .map(|task| task.as_ref().is_none_or(JoinHandle::is_finished))
            .unwrap_or(true)
    }

    pub(crate) fn reader_guard(self: &Arc<Self>) -> ReaderGuard {
        let now = self.readers_now.fetch_add(1, Ordering::SeqCst) + 1;
        self.readers_max.fetch_max(now, Ordering::SeqCst);
        ReaderGuard {
            runtime: Arc::clone(self),
        }
    }

    pub(crate) fn active_readers(&self) -> usize {
        self.readers_now.load(Ordering::SeqCst)
    }

    pub(crate) fn max_readers(&self) -> usize {
        self.readers_max.load(Ordering::SeqCst)
    }

    pub(crate) fn setup_diagnostic(&self) -> Option<String> {
        self.setup_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub(crate) fn recovery_cursor(&self) -> Option<String> {
        self.last_settled
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub(crate) fn record_settled(&self, event_id: &str) {
        if event_id.is_empty() {
            return;
        }
        if let Ok(mut cursor) = self.last_settled.lock() {
            *cursor = Some(event_id.to_owned());
        }
        // D7: advance the channel cursor only over an unbroken
        // settled prefix of its offered page. Live events never sit
        // in a pending page, so they change nothing here.
        let mut advanced = false;
        if let (Ok(mut pending), Ok(mut cursors)) =
            (self.recovery_pending.lock(), self.recovery_cursors.lock())
        {
            let mut finished = Vec::new();
            for (channel, page) in pending.iter_mut() {
                if page.mark(event_id) {
                    let previous = cursors.get(channel).cloned();
                    if let Some(next) = page.cursor(previous.as_deref())
                        && previous.as_deref() != Some(next.as_str())
                    {
                        cursors.insert(channel.clone(), next);
                        advanced = true;
                    }
                    if page.complete() {
                        finished.push(channel.clone());
                    }
                }
            }
            for channel in finished {
                pending.remove(&channel);
            }
        }
        if advanced {
            self.persist_recovery();
        }
    }

    /// Whether a live event for `channel_id` (or its thread parent)
    /// must wait behind an active recovery page. Recovery offers the
    /// message first; core dedup absorbs any duplicate.
    fn is_recovering(&self, channel_id: &str, parent: Option<&str>) -> bool {
        self.recovery_active
            .lock()
            .map(|active| {
                active.contains(channel_id)
                    || parent.is_some_and(|thread_parent| active.contains(thread_parent))
            })
            .unwrap_or(false)
    }

    fn mark_recovering(&self, channel_id: &str) {
        if let Ok(mut active) = self.recovery_active.lock() {
            active.insert(channel_id.to_owned());
        }
    }

    fn unmark_recovering(&self, channel_id: &str) {
        if let Ok(mut active) = self.recovery_active.lock() {
            active.remove(channel_id);
        }
    }

    /// Best-effort checkpoint write. A failure keeps the previous
    /// file — the atomic rename never lands — and core dedup covers
    /// the replay from the older cursor.
    fn persist_recovery(&self) {
        let cursors = match self.recovery_cursors.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let threads = match self.recovery_threads.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let _ = save_checkpoint(
            &self.config.checkpoint,
            &self.config.account_id,
            &cursors,
            &threads,
        );
    }

    /// Launch one bounded D6 command-sync job after an authenticated
    /// READY. Runs in its own task, never in the frame loop. Off
    /// performs zero requests; Safe diffs with one GET when the
    /// registry is unchanged; Bulk replaces through the shared bulk
    /// PUT. Every request goes through `request_paced` (429s honored,
    /// no retry storms) and a permanent failure only records the
    /// fixed failed status for this connection.
    pub(crate) fn start_command_sync(self: &Arc<Self>) {
        if self
            .command_sync_running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let runtime = Arc::clone(self);
        tokio::spawn(async move {
            runtime.run_command_sync().await;
            runtime.command_sync_running.store(false, Ordering::SeqCst);
        });
    }

    /// One bounded sync run; records a fixed status string.
    async fn run_command_sync(&self) {
        if self.config.command_sync == CommandSync::Off {
            self.set_sync_status(SYNC_STATUS_OFF.to_owned());
            return;
        }
        let application_id = self
            .ready_identity
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .map(|(_, application)| application);
        let Some(application_id) = application_id else {
            self.set_sync_status(SYNC_STATUS_NO_IDENTITY.to_owned());
            return;
        };
        let outcome = tokio::time::timeout(
            COMMAND_SYNC_TIMEOUT,
            crate::interactions::sync_slash_commands(
                self.transport.as_ref(),
                &self.lookup_pacer,
                &application_id,
                &self.config.commands,
                self.config.command_sync,
            ),
        )
        .await;
        match outcome {
            Ok(Ok(summary)) if summary.at_capacity() => {
                self.set_sync_status(crate::interactions::COMMAND_SYNC_CAP_WARNING.to_owned())
            }
            Ok(Ok(_)) => self.set_sync_status(SYNC_STATUS_OK.to_owned()),
            _ => self.set_sync_status(SYNC_STATUS_FAILED.to_owned()),
        }
    }

    fn set_sync_status(&self, status: String) {
        if let Ok(mut slot) = self.command_sync_status.lock() {
            *slot = Some(status);
        }
    }

    /// Latest command-sync outcome, if a sync job has finished one.
    pub(crate) fn command_sync_status_text(&self) -> Option<String> {
        self.command_sync_status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Launch one bounded D7 scanner job after a fresh READY. Skipped
    /// when recovery is disabled or a scan is already running.
    pub(crate) fn start_recovery_scan(self: &Arc<Self>) {
        if !self.config.recovery.enabled {
            return;
        }
        if self
            .recovery_scan_running
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let runtime = Arc::clone(self);
        tokio::spawn(async move {
            runtime.run_recovery_scan().await;
            runtime.recovery_scan_running.store(false, Ordering::SeqCst);
        });
    }

    /// One bounded scanner job: load durable progress, resolve the
    /// channel scope, page history per target, admit through D1 with
    /// the live routing gates, offer ascending, persist cursors.
    async fn run_recovery_scan(&self) {
        let account_id = self.config.account_id.clone();
        let checkpoint = self.config.checkpoint.clone();
        let recovery = self.config.recovery.clone();
        let window_seconds = clamp_window_seconds(recovery.window_seconds);
        let limit = clamp_limit(recovery.limit);
        let max_dispatches = clamp_max_dispatches(recovery.max_dispatches);

        let loaded = load_checkpoint(&checkpoint, &account_id);
        if let Ok(mut cursors) = self.recovery_cursors.lock() {
            for (channel, id) in loaded.cursors {
                let keep = match cursors.get(&channel) {
                    Some(known) => snowflake_max(known, &id),
                    None => id,
                };
                cursors.insert(channel, keep);
            }
        }
        if let Ok(mut threads) = self.recovery_threads.lock() {
            for thread in loaded.threads {
                if !threads.iter().any(|known| known == &thread) {
                    threads.push(thread);
                }
            }
        }

        let routing = match self.routing.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let channels = match resolve_scan_channels(
            recovery.channels.as_deref(),
            &routing.allowed_channels,
            &routing.free_response_channels,
        ) {
            Ok(channels) => channels,
            Err(ScanScopeError::Wildcard) => return,
        };

        // Scan targets: configured channel ids plus known threads
        // with an allowed parent. Checkpoint threads re-learn their
        // parent over REST when live state no longer knows them.
        let mut targets: Vec<(String, Option<String>)> = Vec::new();
        for channel in channels {
            if !targets.iter().any(|(id, _)| id == &channel) {
                targets.push((channel, None));
            }
        }
        let auto_snapshot = match self.auto_threads.lock() {
            Ok(state) => state.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        };
        for (thread, parent) in auto_snapshot {
            if parent_allowed(
                &parent,
                &routing.allowed_channels,
                &routing.ignored_channels,
            ) && !targets.iter().any(|(id, _)| id == &thread)
            {
                targets.push((thread, Some(parent)));
            }
        }
        let checkpoint_threads = match self.recovery_threads.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        for thread in checkpoint_threads {
            if !is_numeric_id(&thread) || targets.iter().any(|(id, _)| id == &thread) {
                continue;
            }
            match self.resolve_parent(&thread).await {
                Ok(Some(parent))
                    if parent_allowed(
                        &parent,
                        &routing.allowed_channels,
                        &routing.ignored_channels,
                    ) =>
                {
                    targets.push((thread, Some(parent)));
                }
                _ => {}
            }
        }
        targets.sort();

        let mut examined: u16 = 0;
        let mut dispatched: u16 = 0;
        for (channel_id, parent_hint) in targets {
            if dispatched >= max_dispatches || examined >= limit {
                break;
            }
            self.mark_recovering(&channel_id);
            self.scan_one_channel(
                &channel_id,
                parent_hint,
                &routing,
                window_seconds,
                limit,
                max_dispatches,
                &mut examined,
                &mut dispatched,
            )
            .await;
            self.unmark_recovering(&channel_id);
        }

        let auto_snapshot = match self.auto_threads.lock() {
            Ok(state) => state.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        };
        if let Ok(mut threads) = self.recovery_threads.lock() {
            for (thread, _) in auto_snapshot {
                if !threads.iter().any(|known| known == &thread) {
                    threads.push(thread);
                }
            }
        }
        self.persist_recovery();
    }

    /// Channel context for one scan target: REST metadata names the
    /// guild and the thread parent (REST messages are not trusted for
    /// either). `None` skips the channel for this connection — 403
    /// and other client errors at once, transient failures after D2
    /// backoff — and always leaves its cursor untouched.
    async fn recovery_channel_context(
        &self,
        channel_id: &str,
        hint: Option<String>,
    ) -> Option<(Option<String>, Option<String>)> {
        let path = format!("channels/{channel_id}");
        let mut attempts: usize = 0;
        loop {
            let outcome = match request_paced(
                self.transport.as_ref(),
                &self.lookup_pacer,
                "GET",
                &path,
                &Value::Null,
            )
            .await
            {
                Ok(outcome) => outcome,
                Err(_) => {
                    attempts += 1;
                    if attempts > 3 {
                        return None;
                    }
                    tokio::time::sleep(self.backoff_delay(attempts)).await;
                    continue;
                }
            };
            if !(200..300).contains(&outcome.status) {
                if outcome.status == 429 || outcome.status >= 500 {
                    attempts += 1;
                    if attempts > 3 {
                        return None;
                    }
                    tokio::time::sleep(self.backoff_delay(attempts)).await;
                    continue;
                }
                return None;
            }
            let value: Value = serde_json::from_slice(&outcome.body).ok()?;
            if value.get("id").and_then(Value::as_str) != Some(channel_id) {
                return None;
            }
            let guild = value
                .get("guild_id")
                .and_then(Value::as_str)
                .filter(|guild| is_numeric_id(guild))
                .map(str::to_owned);
            let parent = match value.get("parent_id") {
                None | Some(Value::Null) => hint,
                Some(Value::String(parent)) if is_numeric_id(parent) => Some(parent.clone()),
                _ => return None,
            };
            self.cache_parent(channel_id.to_owned(), parent.clone());
            return Some((guild, parent));
        }
    }

    /// Page one channel's history, admit through D1 with the live
    /// routing gates, and offer ascending into the bounded intake.
    /// Offered ids join the channel's pending page; the cursor moves
    /// only as settlements arrive. A dispatch cap that cuts a page
    /// simply stops: the next scan resumes after the last settled id.
    #[allow(clippy::too_many_arguments)]
    async fn scan_one_channel(
        &self,
        channel_id: &str,
        parent_hint: Option<String>,
        routing: &DiscordRouting,
        window_seconds: u64,
        limit: u16,
        max_dispatches: u16,
        examined: &mut u16,
        dispatched: &mut u16,
    ) {
        let (guild_id, parent) = match self.recovery_channel_context(channel_id, parent_hint).await
        {
            Some(context) => context,
            None => return,
        };
        if let Some(ref thread_parent) = parent
            && !parent_allowed(
                thread_parent,
                &routing.allowed_channels,
                &routing.ignored_channels,
            )
        {
            return;
        }
        let known_thread = parent.is_some();
        let start_cursor: Option<String> = self
            .recovery_cursors
            .lock()
            .ok()
            .and_then(|cursors| cursors.get(channel_id).cloned());
        let cutoff = if start_cursor.is_none() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_secs_f64())
                .unwrap_or(0.0);
            Some(now - window_seconds as f64)
        } else {
            None
        };
        let mut after = start_cursor;
        let mut offered: Vec<String> = Vec::new();
        loop {
            if *dispatched >= max_dispatches {
                break;
            }
            let remaining = limit.saturating_sub(*examined);
            if remaining == 0 {
                break;
            }
            let per_request = remaining.min(PAGE_SIZE);
            let mut attempts: usize = 0;
            let messages = loop {
                match fetch_history_page(
                    self.transport.as_ref(),
                    &self.lookup_pacer,
                    channel_id,
                    per_request,
                    after.as_deref(),
                )
                .await
                {
                    PageFetch::Messages(values) => break Some(values),
                    PageFetch::Forbidden => break None,
                    PageFetch::Transient => {
                        attempts += 1;
                        if attempts > 3 {
                            break None;
                        }
                        tokio::time::sleep(self.backoff_delay(attempts)).await;
                    }
                }
            };
            let messages = match messages {
                Some(messages) => messages,
                None => break,
            };
            if messages.is_empty() {
                break;
            }
            *examined = examined.saturating_add(messages.len().min(u16::MAX as usize) as u16);
            if let Some(newest) = messages
                .iter()
                .filter_map(|message| message.get("id").and_then(Value::as_str))
                .filter(|id| is_numeric_id(id))
                .max()
            {
                after = Some(newest.to_owned());
            }
            let mut page = select_offerable(&messages, cutoff);
            let room = max_dispatches.saturating_sub(*dispatched) as usize;
            if page.len() > room {
                page.truncate(room);
            }
            let sender = self.event_sender().await;
            for (id, mut value) in page {
                if *dispatched >= max_dispatches {
                    break;
                }
                if value.get("guild_id").is_none()
                    && let Some(ref guild) = guild_id
                {
                    value["guild_id"] = Value::String(guild.clone());
                }
                let event = match DiscordAdapter::ingest_with(
                    routing,
                    self.bot_user_id.as_deref(),
                    &value,
                    parent.as_deref(),
                    known_thread,
                )
                .await
                {
                    Ok(Some(event)) => event,
                    _ => continue,
                };
                {
                    let kind = match value.get("type").and_then(Value::as_u64) {
                        Some(19) => AutoThreadKind::Reply,
                        _ => AutoThreadKind::TopLevel,
                    };
                    if let Ok(mut state) = self.auto_threads.lock() {
                        state.record_kind(&event.event_id, kind);
                        if let Some(ref thread) = event.route.thread {
                            state.mark_thread(thread, &event.route.chat);
                        }
                    }
                }
                let Some(ref sender) = sender else {
                    return;
                };
                match sender.try_send(event) {
                    Ok(()) => {
                        offered.push(id);
                        *dispatched = dispatched.saturating_add(1);
                    }
                    Err(_) => return,
                }
            }
            if messages.len() < per_request as usize {
                break;
            }
        }
        if !offered.is_empty()
            && let Ok(mut pending) = self.recovery_pending.lock()
        {
            pending
                .entry(channel_id.to_owned())
                .and_modify(|page| page.extend(offered.clone()))
                .or_insert_with(|| PendingPage::new(offered));
        }
    }

    /// Drop every intake sender so `next_event`/`next_inbound` drain
    /// then resolve to `None`.
    pub(crate) async fn close_intake(&self) {
        let mut inbox = self.inbox_tx.lock().await;
        *inbox = None;
        let mut events = self.event_tx.lock().await;
        *events = None;
    }

    async fn enter_failed(&self, diagnostic: String) {
        if let Ok(mut slot) = self.setup_error.lock() {
            *slot = Some(diagnostic);
        }
        self.set_state(LiveState::Failed);
        self.close_intake().await;
    }

    /// The one event sender, cloned once and reused for every
    /// dispatch (`try_send` only: the reader never awaits intake).
    async fn event_sender(&self) -> Option<mpsc::Sender<GatewayEvent>> {
        if let Ok(slot) = self.sender_slot.lock() {
            if let Some(sender) = slot.clone() {
                return Some(sender);
            }
        }
        let sender = self.event_tx.lock().await.clone()?;
        if let Ok(mut slot) = self.sender_slot.lock() {
            *slot = Some(sender.clone());
        }
        Some(sender)
    }

    fn cached_parent(&self, channel_id: &str) -> Option<Option<String>> {
        self.thread_parents
            .lock()
            .ok()
            .and_then(|cache| cache.get(channel_id).cloned())
    }

    /// Parent channel for a known auto-thread id from the shared
    /// state (recorded by route preparation under the same lock).
    fn auto_thread_parent(&self, channel_id: &str) -> Option<String> {
        self.auto_threads
            .lock()
            .ok()
            .and_then(|state| state.thread_parent(channel_id))
    }

    fn cache_parent(&self, channel_id: String, parent: Option<String>) {
        if let Ok(mut cache) = self.thread_parents.lock() {
            cache.insert(channel_id, parent);
        }
    }

    /// Cache one channel's thread parent when it names one. Channels
    /// without parent metadata teach nothing and are ignored.
    fn cache_channel(&self, channel: &Channel) {
        if let Some(parent) = channel.parent_id {
            self.cache_parent(channel.id.to_string(), Some(parent.to_string()));
        }
    }

    fn cache_guild_create(&self, create: &GuildCreate) {
        if let GuildCreate::Available(guild) = create {
            for thread in &guild.threads {
                self.cache_channel(thread);
            }
        }
    }

    fn cache_thread_list(&self, sync: &ThreadListSync) {
        for thread in &sync.threads {
            self.cache_channel(thread);
        }
    }

    /// Resolve a guild channel's thread parent: cache first, then a
    /// paced `GET channels/{id}` on miss. Only the response's own ids
    /// are trusted; any failure rejects the lookup.
    async fn resolve_parent(&self, channel_id: &str) -> Result<Option<String>, ()> {
        if let Some(cached) = self.cached_parent(channel_id) {
            return Ok(cached);
        }
        let path = format!("channels/{channel_id}");
        let outcome = request_paced(
            self.transport.as_ref(),
            &self.lookup_pacer,
            "GET",
            &path,
            &Value::Null,
        )
        .await
        .map_err(|_| ())?;
        if !(200..300).contains(&outcome.status) {
            return Err(());
        }
        let value: Value = serde_json::from_slice(&outcome.body).map_err(|_| ())?;
        let id = value.get("id").and_then(Value::as_str).ok_or(())?;
        parse_snowflake(id, "id").map_err(|_| ())?;
        if id != channel_id {
            return Err(());
        }
        match value.get("parent_id") {
            None | Some(Value::Null) => {
                self.cache_parent(channel_id.to_owned(), None);
                Ok(None)
            }
            Some(Value::String(parent)) => {
                let parent = parse_snowflake(parent, "parent_id")
                    .map_err(|_| ())?
                    .to_string();
                self.cache_parent(channel_id.to_owned(), Some(parent.clone()));
                Ok(Some(parent))
            }
            Some(_) => Err(()),
        }
    }

    /// Check a READY user against the configured account and retain
    /// the ready-event identity and application id.
    fn check_ready(&self, user_id: &str, application_id: &str) -> bool {
        if user_id != self.config.account_id {
            return false;
        }
        if let Ok(mut identity) = self.ready_identity.lock() {
            *identity = Some((user_id.to_owned(), application_id.to_owned()));
        }
        true
    }

    /// Dispatch one `MESSAGE_CREATE` through D1's normalizer into the
    /// bounded intake without ever awaiting it.
    async fn dispatch_message(&self, message: &MessageCreate) -> DispatchOutcome {
        let body = &message.message;
        let type_number = match body.kind {
            MessageType::Regular => 0,
            MessageType::Reply => 19,
            _ => return DispatchOutcome::Settled,
        };
        let channel_id = body.channel_id.to_string();
        let (parent, known_thread) = if body.guild_id.is_none() {
            (None, false)
        } else {
            // Auto-thread state first, under the same lock preparation
            // records created threads under (no channel lookup needed).
            if let Some(parent) = self.auto_thread_parent(&channel_id) {
                (Some(parent), true)
            } else {
                let parent = match self.resolve_parent(&channel_id).await {
                    Ok(parent) => parent,
                    Err(()) => return DispatchOutcome::Settled,
                };
                let known_thread = parent.is_some();
                (parent, known_thread)
            }
        };
        if self.is_recovering(&channel_id, parent.as_deref()) {
            return DispatchOutcome::Settled;
        }
        let routing = match self.routing.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let bot_user_id = self.bot_user_id.clone();
        let value = json!({
            "id": body.id.to_string(),
            "channel_id": body.channel_id.to_string(),
            "author": {"id": body.author.id.to_string(), "bot": body.author.bot},
            "content": body.content,
            "timestamp": body.timestamp.iso_8601().to_string(),
            "type": type_number,
            "guild_id": body.guild_id.map(|guild| guild.to_string()),
        });
        let parent_ref = parent.as_deref();
        let event = match DiscordAdapter::ingest_with(
            &routing,
            bot_user_id.as_deref(),
            &value,
            parent_ref,
            known_thread,
        )
        .await
        {
            Ok(Some(event)) => event,
            Ok(None) | Err(_) => return DispatchOutcome::Settled,
        };
        // Track the gateway kind for plan_route and mark admitted
        // thread activity as participation, under the same lock
        // preparation records created threads under.
        {
            let kind = match type_number {
                19 => AutoThreadKind::Reply,
                _ => AutoThreadKind::TopLevel,
            };
            if let Ok(mut state) = self.auto_threads.lock() {
                state.record_kind(&event.event_id, kind);
                if let Some(thread) = event.route.thread.clone() {
                    let chat = event.route.chat.clone();
                    state.mark_thread(&thread, &chat);
                }
            }
        }
        let Some(sender) = self.event_sender().await else {
            return DispatchOutcome::Settled;
        };
        match sender.try_send(event) {
            Ok(()) => DispatchOutcome::Settled,
            Err(mpsc::error::TrySendError::Full(_)) => DispatchOutcome::Saturated,
            Err(mpsc::error::TrySendError::Closed(_)) => DispatchOutcome::Settled,
        }
    }

    /// Dispatch one `INTERACTION_CREATE` through the D3 decoder into
    /// the bounded intake without ever awaiting it. Only the READY
    /// application's own commands and `hermes:` buttons are admitted;
    /// everything else settles silently with no event and no ACK. The
    /// token lands in the shared registry (memory only) and a timeout
    /// waiter guarantees the interaction is answered within the ACK
    /// window even when the core stays quiet.
    async fn dispatch_interaction(&self, interaction: &Interaction) -> DispatchOutcome {
        // The typed interaction carries the secret token: serialize
        // for the shared decoder without ever logging the value.
        let value = match serde_json::to_value(interaction) {
            Ok(value) => value,
            Err(_) => return DispatchOutcome::Settled,
        };
        let ready_application = self
            .ready_identity
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .map(|(_, application_id)| application_id);
        let Some(ready_application) = ready_application else {
            return DispatchOutcome::Settled;
        };
        let (channel_id, guild_id) = match channel_and_guild(&value) {
            Ok(pair) => pair,
            Err(_) => return DispatchOutcome::Settled,
        };
        let (parent, _known_thread) = if guild_id.is_none() {
            (None, false)
        } else if let Some(parent) = self.auto_thread_parent(&channel_id) {
            (Some(parent), true)
        } else {
            match self.resolve_parent(&channel_id).await {
                Ok(parent) => {
                    let known_thread = parent.is_some();
                    (parent, known_thread)
                }
                Err(()) => return DispatchOutcome::Settled,
            }
        };
        if self.is_recovering(&channel_id, parent.as_deref()) {
            return DispatchOutcome::Settled;
        }
        let routing = match self.routing.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let decoded = match decode_interaction(
            &value,
            &ready_application,
            &routing,
            parent.as_deref(),
            now_seconds(),
        )
        .unwrap_or(None)
        {
            Some(decoded) => {
                if self
                    .bot_user_id
                    .as_deref()
                    .is_some_and(|bot| bot == decoded.event.msg.user_id)
                {
                    return DispatchOutcome::Settled;
                }
                decoded
            }
            None => return DispatchOutcome::Settled,
        };
        // Track the gateway kind for plan_route (interactions are
        // replies for planning purposes: they never seed threads)
        // under the same lock preparation uses.
        if let Ok(mut state) = self.auto_threads.lock() {
            state.record_kind(&decoded.event.event_id, AutoThreadKind::Reply);
            if let Some(thread) = decoded.event.route.thread.clone() {
                let chat = decoded.event.route.chat.clone();
                state.mark_thread(&thread, &chat);
            }
        }
        let event_id = decoded.event.event_id.clone();
        let event = decoded.event.clone();
        self.interactions.insert(decoded);
        // Timeout waiter: if settlement and verdict have not both
        // arrived (and been answered) within the ACK window, answer
        // with the refusal so the interaction never hangs.
        let registry = Arc::clone(&self.interactions);
        tokio::spawn(async move {
            tokio::time::sleep(ACK_WAIT).await;
            let _ = registry.acknowledge(&event_id).await;
        });
        let Some(sender) = self.event_sender().await else {
            return DispatchOutcome::Settled;
        };
        match sender.try_send(event) {
            Ok(()) => DispatchOutcome::Settled,
            Err(mpsc::error::TrySendError::Full(_)) => DispatchOutcome::Saturated,
            Err(mpsc::error::TrySendError::Closed(_)) => DispatchOutcome::Settled,
        }
    }
}

/// Public handle to a running gateway: state transitions, the fixed
/// setup diagnostic, the retained recovery cursor and reader counts.
#[derive(Clone)]
pub struct GatewayHandle {
    runtime: Arc<GatewayRuntime>,
}

impl GatewayHandle {
    pub(crate) fn new(runtime: Arc<GatewayRuntime>) -> Self {
        Self { runtime }
    }

    /// Current lifecycle state.
    pub fn state(&self) -> LiveState {
        self.runtime.state()
    }

    /// Subscribe to state transitions.
    pub fn subscribe(&self) -> watch::Receiver<LiveState> {
        self.runtime.subscribe()
    }

    /// Sources currently being read (always 0 or 1).
    pub fn active_readers(&self) -> usize {
        self.runtime.active_readers()
    }

    /// Maximum concurrent sources ever read; resume must never spawn
    /// a second reader.
    pub fn max_readers(&self) -> usize {
        self.runtime.max_readers()
    }

    /// Whether the reader task has closed (quiesce/shutdown/Failed).
    pub fn task_done(&self) -> bool {
        self.runtime.task_done()
    }

    /// Fixed setup diagnostic after Failed, if any.
    pub fn setup_diagnostic(&self) -> Option<String> {
        self.runtime.setup_diagnostic()
    }

    /// Last settled rich event id, retained across reconnects.
    pub fn recovery_cursor(&self) -> Option<String> {
        self.runtime.recovery_cursor()
    }

    /// Latest command-sync outcome, if a sync job has finished one.
    pub fn command_sync_status(&self) -> Option<String> {
        self.runtime.command_sync_status_text()
    }
}

/// Outcome of waiting for the first READY on a fresh connection.
enum ReadyOutcome {
    Accepted,
    Mismatch,
    TimedOut,
    Ended,
    Lost { retryable: bool, disallowed: bool },
}

/// Wait up to the configured deadline for READY. Non-READY events
/// are ignored; a Resumed first (session resume) counts as ready.
async fn wait_for_ready(
    runtime: &GatewayRuntime,
    source: &mut dyn GatewayEventSource,
) -> ReadyOutcome {
    let deadline = runtime.retry.ready_timeout;
    let wait = async {
        loop {
            match source.next_item().await {
                Some(SourceItem::Event(Event::Ready(ready))) => {
                    if runtime.check_ready(
                        &ready.user.id.to_string(),
                        &ready.application.id.to_string(),
                    ) {
                        runtime.set_state(LiveState::Running);
                        return ReadyOutcome::Accepted;
                    }
                    return ReadyOutcome::Mismatch;
                }
                Some(SourceItem::Event(Event::Resumed)) => {
                    runtime.set_state(LiveState::Running);
                    return ReadyOutcome::Accepted;
                }
                Some(SourceItem::Event(_)) => continue,
                Some(SourceItem::Disconnect {
                    retryable,
                    disallowed_intents,
                }) => {
                    return ReadyOutcome::Lost {
                        retryable,
                        disallowed: disallowed_intents,
                    };
                }
                None => return ReadyOutcome::Ended,
            }
        }
    };
    match tokio::time::timeout(deadline, wait).await {
        Ok(outcome) => outcome,
        Err(_) => ReadyOutcome::TimedOut,
    }
}

/// How one observed event moves the runner.
enum EventAction {
    Continue,
    /// Healthy traffic again: reset the backoff counter.
    Resynced,
    /// Intake full: mark Reconnecting and reconnect for replay (or
    /// D7 backfill when enabled).
    Saturated,
    /// Terminal: enter Failed with this fixed diagnostic.
    Failed(String),
}

/// Handle one post-ready event.
async fn handle_event(runtime: &GatewayRuntime, event: Event) -> EventAction {
    match event {
        Event::Ready(ready) => {
            if runtime.check_ready(
                &ready.user.id.to_string(),
                &ready.application.id.to_string(),
            ) {
                runtime.set_state(LiveState::Running);
                EventAction::Resynced
            } else {
                EventAction::Failed(DIAG_WRONG_IDENTITY.to_owned())
            }
        }
        Event::Resumed => {
            runtime.set_state(LiveState::Running);
            EventAction::Resynced
        }
        Event::MessageCreate(message) => match runtime.dispatch_message(&message).await {
            DispatchOutcome::Settled => EventAction::Continue,
            DispatchOutcome::Saturated => {
                runtime.set_state(LiveState::Reconnecting);
                EventAction::Saturated
            }
        },
        Event::InteractionCreate(interaction) => {
            match runtime.dispatch_interaction(&interaction.0).await {
                DispatchOutcome::Settled => EventAction::Continue,
                DispatchOutcome::Saturated => {
                    runtime.set_state(LiveState::Reconnecting);
                    EventAction::Saturated
                }
            }
        }
        Event::ThreadCreate(thread) => {
            runtime.cache_channel(&thread.0);
            EventAction::Continue
        }
        Event::ThreadUpdate(thread) => {
            runtime.cache_channel(&thread.0);
            EventAction::Continue
        }
        Event::ThreadListSync(sync) => {
            runtime.cache_thread_list(&sync);
            EventAction::Continue
        }
        Event::GuildCreate(create) => {
            runtime.cache_guild_create(&create);
            EventAction::Continue
        }
        Event::GatewayClose(frame) => {
            let code = frame.as_ref().map(|frame| frame.code);
            match classify_close(code) {
                SourceItem::Disconnect {
                    retryable: true, ..
                } => {
                    runtime.set_state(LiveState::Reconnecting);
                    EventAction::Continue
                }
                SourceItem::Disconnect {
                    disallowed_intents: true,
                    ..
                } => EventAction::Failed(DIAG_DISALLOWED_INTENTS.to_owned()),
                _ => EventAction::Failed(diag_fatal_close(code)),
            }
        }
        _ => EventAction::Continue,
    }
}

/// Drive one gateway from first connect until Failed/Closed: READY
/// gate, dispatch, resume on the same source, and recreate with
/// backoff after true shard exits or intake saturation.
pub(crate) async fn run_gateway(runtime: Arc<GatewayRuntime>) {
    let mut failures: usize = 0;
    loop {
        if !runtime.is_enabled() {
            runtime.set_closed();
            break;
        }
        if failures > 0 {
            tokio::time::sleep(runtime.backoff_delay(failures)).await;
            if !runtime.is_enabled() {
                runtime.set_closed();
                break;
            }
        }
        let mut source = runtime.connector.connect();
        let _reader = runtime.reader_guard();
        match wait_for_ready(&runtime, &mut *source).await {
            ReadyOutcome::Accepted => {
                failures = 0;
                runtime.start_recovery_scan();
                runtime.start_command_sync();
            }
            ReadyOutcome::Mismatch => {
                runtime.enter_failed(DIAG_WRONG_IDENTITY.to_owned()).await;
                break;
            }
            ReadyOutcome::TimedOut => {
                runtime.enter_failed(DIAG_READY_TIMEOUT.to_owned()).await;
                break;
            }
            ReadyOutcome::Ended => {
                runtime.set_state(LiveState::Reconnecting);
                failures += 1;
                continue;
            }
            ReadyOutcome::Lost {
                retryable: false,
                disallowed: true,
            } => {
                runtime
                    .enter_failed(DIAG_DISALLOWED_INTENTS.to_owned())
                    .await;
                break;
            }
            ReadyOutcome::Lost {
                retryable: false, ..
            } => {
                runtime
                    .enter_failed(DIAG_LOST_BEFORE_READY.to_owned())
                    .await;
                break;
            }
            ReadyOutcome::Lost {
                retryable: true, ..
            } => {
                runtime.set_state(LiveState::Reconnecting);
                failures += 1;
                continue;
            }
        }
        loop {
            if !runtime.is_enabled() {
                runtime.set_closed();
                return;
            }
            match source.next_item().await {
                None => {
                    runtime.set_state(LiveState::Reconnecting);
                    failures += 1;
                    break;
                }
                Some(SourceItem::Disconnect {
                    retryable: true, ..
                }) => {
                    // Same source: Twilight resumes internally; the
                    // Resumed event marks recovery. No second reader.
                    runtime.set_state(LiveState::Reconnecting);
                }
                Some(SourceItem::Disconnect {
                    disallowed_intents: true,
                    ..
                }) => {
                    runtime
                        .enter_failed(DIAG_DISALLOWED_INTENTS.to_owned())
                        .await;
                    return;
                }
                Some(SourceItem::Disconnect { .. }) => {
                    runtime.enter_failed(diag_fatal_close(None)).await;
                    return;
                }
                Some(SourceItem::Event(event)) => match handle_event(&runtime, event).await {
                    EventAction::Continue => {}
                    EventAction::Resynced => failures = 0,
                    EventAction::Saturated => {
                        failures += 1;
                        break;
                    }
                    EventAction::Failed(diagnostic) => {
                        runtime.enter_failed(diagnostic).await;
                        return;
                    }
                },
            }
        }
    }
}

/// Spawn the live shard loop: connect, then forward every
/// `MESSAGE_CREATE` into `sink` until the shard ends or `sink`
/// closes. Returns the task handle; abort it (or drop `sink`) to stop.
pub fn spawn_live_gateway(
    token: String,
    want_server_members: bool,
    bot_user_id: Option<String>,
    sink: mpsc::Sender<InboundMessage>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut shard = Shard::new(ShardId::ONE, token, live_intents(want_server_members));
        while let Some(item) = shard.next_event(EventTypeFlags::MESSAGE_CREATE).await {
            let Ok(Event::MessageCreate(message)) = item else {
                continue;
            };
            let inbound = inbound_from_twilight(&message, bot_user_id.as_deref());
            if sink.try_send(inbound).is_err() {
                // Queue full or receiver gone: live dispatch drops
                // rather than blocking the socket reader, matching
                // the Python adapter's idle-drop posture.
                if sink.is_closed() {
                    break;
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf as TestPathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::time::Duration as StdDuration;
    use tokio::sync::mpsc as test_mpsc;
    use twilight_model::{
        id::Id as TestId,
        oauth::{ApplicationFlags as TestAppFlags, PartialApplication as TestApp},
        user::CurrentUser as TestUser,
    };

    use crate::adapter::{DiscordAdapter, DiscordConfig};
    use crate::transport::{RestOutcome as TestOutcome, RestTransport as TestTransport};
    use hermes_gateway::{AdapterError as TestError, PlatformAdapter as _};

    struct DeadTransport;

    #[async_trait::async_trait]
    impl TestTransport for DeadTransport {
        async fn request(
            &self,
            _method: &str,
            _path: &str,
            _body: &Value,
        ) -> Result<TestOutcome, TestError> {
            Err(TestError::Unavailable(
                "no network in live-gateway tests".to_owned(),
            ))
        }
    }

    struct ScriptSource {
        rx: test_mpsc::UnboundedReceiver<SourceItem>,
    }

    #[async_trait::async_trait]
    impl GatewayEventSource for ScriptSource {
        async fn next_item(&mut self) -> Option<SourceItem> {
            self.rx.recv().await
        }
    }

    struct ScriptConnector {
        slot: StdMutex<Option<test_mpsc::UnboundedReceiver<SourceItem>>>,
        connects: Arc<AtomicUsize>,
    }

    impl GatewayConnector for ScriptConnector {
        fn connect(&self) -> Box<dyn GatewayEventSource> {
            self.connects.fetch_add(1, AtomicOrdering::SeqCst);
            let rx = self.slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            match rx {
                Some(rx) => Box::new(ScriptSource { rx }),
                None => {
                    let (_tx, rx) = test_mpsc::unbounded_channel();
                    Box::new(ScriptSource { rx })
                }
            }
        }
    }

    fn test_gateway(account_id: &str) -> DiscordGateway {
        DiscordGateway {
            token: "test-token".to_owned(),
            account_id: account_id.to_owned(),
            allowed_users: Vec::new(),
            allowed_roles: Vec::new(),
            checkpoint: TestPathBuf::from("test-checkpoint.json"),
            recovery: DiscordRecovery {
                enabled: false,
                channels: None,
                window_seconds: 0,
                limit: 50,
                max_dispatches: 10,
            },
            commands: Vec::new(),
            command_sync: CommandSync::Safe,
        }
    }

    fn instant_retry() -> GatewayRetryConfig {
        GatewayRetryConfig {
            delays: Vec::new(),
            ready_timeout: StdDuration::from_secs(5),
        }
    }

    fn test_connector(
        rx: test_mpsc::UnboundedReceiver<SourceItem>,
    ) -> (Arc<ScriptConnector>, Arc<AtomicUsize>) {
        let connects = Arc::new(AtomicUsize::new(0));
        let connector = Arc::new(ScriptConnector {
            slot: StdMutex::new(Some(rx)),
            connects: Arc::clone(&connects),
        });
        (connector, connects)
    }

    fn ready_event(user_id: u64) -> Event {
        Event::Ready(twilight_model::gateway::payload::incoming::Ready {
            application: TestApp {
                flags: TestAppFlags::empty(),
                id: TestId::new(7),
            },
            guilds: Vec::new(),
            resume_gateway_url: "wss://gateway.discord.gg".to_owned(),
            session_id: "test-session".to_owned(),
            shard: None,
            user: TestUser {
                accent_color: None,
                avatar: None,
                banner: None,
                bot: true,
                discriminator: 0,
                email: None,
                flags: None,
                id: TestId::new(user_id),
                locale: None,
                mfa_enabled: false,
                name: "testbot".to_owned(),
                premium_type: None,
                public_flags: None,
                verified: None,
                global_name: None,
            },
            version: 10,
        })
    }

    async fn wait_state(
        rx: &mut watch::Receiver<LiveState>,
        want: LiveState,
        timeout: StdDuration,
    ) -> Option<LiveState> {
        let _ = tokio::time::timeout(timeout, async {
            loop {
                if *rx.borrow() == want {
                    break;
                }
                if rx.changed().await.is_err() {
                    break;
                }
            }
        })
        .await;
        let got = *rx.borrow();
        (got == want).then_some(got)
    }

    async fn wait_task_done(handle: &GatewayHandle, timeout: StdDuration) -> bool {
        let _ = tokio::time::timeout(timeout, async {
            while !handle.task_done() {
                tokio::time::sleep(StdDuration::from_millis(10)).await;
            }
        })
        .await;
        handle.task_done()
    }

    #[tokio::test]
    async fn ready_rejects_wrong_account() {
        let (tx, rx) = test_mpsc::unbounded_channel::<SourceItem>();
        let (connector, _connects) = test_connector(rx);
        let adapter = DiscordAdapter::new(
            DiscordConfig {
                bot_user_id: Some("90".to_owned()),
                dedup_capacity: 64,
            },
            Arc::new(DeadTransport),
        )
        .with_gateway_impl(test_gateway("90"), connector, instant_retry());
        let handle = adapter.gateway_handle().expect("gateway attached");
        let mut states = handle.subscribe();
        tx.send(SourceItem::Event(ready_event(91)))
            .expect("feed READY");
        assert_eq!(
            wait_state(&mut states, LiveState::Failed, StdDuration::from_secs(5)).await,
            Some(LiveState::Failed),
            "READY for another account must enter Failed"
        );
        let next = tokio::time::timeout(StdDuration::from_secs(2), adapter.next_event())
            .await
            .expect("closed intake must resolve, not hang");
        assert!(
            next.is_none(),
            "READY for another account must dispatch no event"
        );
        assert!(
            wait_task_done(&handle, StdDuration::from_secs(2)).await,
            "failed gateway task must close"
        );
    }

    #[tokio::test]
    async fn resume_does_not_spawn_second_reader() {
        let (tx, rx) = test_mpsc::unbounded_channel::<SourceItem>();
        let (connector, connects) = test_connector(rx);
        let adapter = DiscordAdapter::new(
            DiscordConfig {
                bot_user_id: Some("90".to_owned()),
                dedup_capacity: 64,
            },
            Arc::new(DeadTransport),
        )
        .with_gateway_impl(test_gateway("90"), connector, instant_retry());
        let handle = adapter.gateway_handle().expect("gateway attached");
        let mut states = handle.subscribe();
        tx.send(SourceItem::Event(ready_event(90)))
            .expect("feed Ready");
        assert_eq!(
            wait_state(&mut states, LiveState::Running, StdDuration::from_secs(5)).await,
            Some(LiveState::Running),
            "Ready must enter Running"
        );
        tx.send(SourceItem::Disconnect {
            retryable: true,
            disallowed_intents: false,
        })
        .expect("feed disconnect");
        assert_eq!(
            wait_state(
                &mut states,
                LiveState::Reconnecting,
                StdDuration::from_secs(5)
            )
            .await,
            Some(LiveState::Reconnecting),
            "disconnect must enter Reconnecting"
        );
        tx.send(SourceItem::Event(Event::Resumed))
            .expect("feed Resumed");
        assert_eq!(
            wait_state(&mut states, LiveState::Running, StdDuration::from_secs(5)).await,
            Some(LiveState::Running),
            "Resumed must return to Running"
        );
        assert_eq!(
            handle.active_readers(),
            1,
            "exactly one reader stays active"
        );
        assert_eq!(handle.max_readers(), 1, "no second reader may spawn");
        assert_eq!(
            connects.load(AtomicOrdering::SeqCst),
            1,
            "resume must reuse the reader without reconnecting"
        );
        adapter.quiesce();
        assert_eq!(
            wait_state(&mut states, LiveState::Closed, StdDuration::from_secs(5)).await,
            Some(LiveState::Closed),
            "quiesce must close the gateway"
        );
        assert!(
            wait_task_done(&handle, StdDuration::from_secs(2)).await,
            "quiesced gateway task must close"
        );
    }

    #[test]
    fn members_intent_only_when_usernames_or_roles_named() {
        assert!(!needs_server_members_intent(&[], &[]));
        assert!(!needs_server_members_intent(&["*".to_owned()], &[]));
        assert!(!needs_server_members_intent(&["12345".to_owned()], &[]));
        assert!(needs_server_members_intent(&["alice".to_owned()], &[]));
        assert!(needs_server_members_intent(&[], &["mod-role".to_owned()]));
        assert!(!needs_server_members_intent(&["".to_owned()], &[]));
    }

    #[test]
    fn intents_always_include_message_content() {
        let base = live_intents(false);
        assert!(base.contains(Intents::MESSAGE_CONTENT));
        assert!(base.contains(Intents::GUILD_MESSAGES));
        assert!(base.contains(Intents::DIRECT_MESSAGES));
        assert!(!base.contains(Intents::GUILD_MEMBERS));
        assert!(live_intents(true).contains(Intents::GUILD_MEMBERS));
    }
}
